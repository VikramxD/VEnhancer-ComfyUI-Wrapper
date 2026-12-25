"""Model adapters on the CPU: real network code where it is in this package, stubs for the rest."""

import os
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch._dynamo")

from videoserve import media  # noqa: E402
from videoserve.backends.realesrgan import upscale_tiled  # noqa: E402
from videoserve.backends.rife import RIFE, source_range  # noqa: E402
from videoserve.engine import rgb_to_yuv444  # noqa: E402
from videoserve.planner import interpolated_frame_count  # noqa: E402


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch):
    monkeypatch.setenv("VIDEOSERVE_DEVICE", "cpu")


def ramp(count, height=64, width=96, step=10):
    """Frames whose brightness is their index, so order and count are visible in the output."""
    return [np.full((height, width, 3), step * i, np.uint8) for i in range(count)]


def test_colour_conversion_matches_ffmpeg(tmp_path):
    rng = np.random.default_rng(0)
    rgb = np.repeat(np.repeat(rng.integers(0, 256, (8, 12, 3), np.uint8), 8, 0), 8, 1)
    planes = rgb_to_yuv444(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255)[0].numpy()
    fps = Fraction(24)
    writer = media.FrameWriter(tmp_path / "x.mp4", 96, 64, fps)
    writer.write(planes)
    writer.close()
    with media.FrameReader(tmp_path / "x.mp4", fps, 0, 1, 96, 64) as reader:
        back = next(iter(reader))
    assert np.abs(back.astype(int) - rgb.astype(int)).mean() < 4


@pytest.mark.parametrize("height,width", [(64, 64), (300, 520), (255, 257)])
def test_tiling_leaves_no_seams(height, width):
    def net(x):  # a filter with a small receptive field, then 4x nearest
        blurred = torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        return torch.nn.functional.interpolate(blurred, scale_factor=4)

    x = torch.rand(1, 3, height, width)
    tiled, whole = upscale_tiled(net, x, 4, batch=3), net(x)
    assert tiled.shape == whole.shape
    # The outermost pixels see replicated padding instead of a smaller average.
    assert torch.allclose(tiled[..., 12:-12, 12:-12], whole[..., 12:-12, 12:-12], atol=1e-5)


def interpolate(frames, src, dst, cuts=(), start=0, stop=None):
    from videoserve.backends._rife_v4_25 import IFNet

    model = RIFE("rife", "unused")
    torch.manual_seed(0)
    model._set_network(IFNet().state_dict())
    total = len(frames)
    stop = stop or interpolated_frame_count(total, src, dst)
    first, last = source_range(start, stop, total, src, dst)
    out = []
    with torch.inference_mode():
        model.interpolate(iter(frames[first:last]), first=first, start=start, stop=stop, total=total, src_fps=src,
                          dst_fps=dst, cuts=cuts, size=(frames[0].shape[1], frames[0].shape[0]), emit=out.append)
    return torch.cat(out)


def test_interpolation_keeps_source_frames_and_splits_cleanly():
    frames, src, dst = ramp(9), Fraction(24), Fraction(60)
    whole = interpolate(frames, src, dst)
    assert whole.shape == (22, 3, 64, 96)
    for output, source in ((0, 0), (5, 2), (10, 4), (20, 8)):
        assert torch.allclose(whole[output] * 255, torch.full((3, 64, 96), 10.0 * source), atol=0.01)
    parts = torch.cat([interpolate(frames, src, dst, start=a, stop=b) for a, b in ((0, 7), (7, 13), (13, 22))])
    assert torch.allclose(whole, parts, atol=1e-4)


def test_interpolation_does_not_blend_across_a_cut():
    frames = ramp(4)
    out = interpolate(frames, Fraction(24), Fraction(48), cuts=[2])
    assert torch.allclose(out[3] * 255, torch.full((3, 64, 96), 10.0), atol=0.01)  # held, not mixed with frame 2


@pytest.mark.skipif("VIDEOSERVE_FLASHVSR_DIR" not in os.environ, reason="needs the pinned FlashVSR+ checkout")
@pytest.mark.parametrize("count", [1, 5, 17, 130])
@pytest.mark.parametrize("motion", ["normal", "high"])
def test_flashvsr_adapter_against_the_real_stream_runner(count, motion, monkeypatch):
    """Upstream's runner with a fake network that returns its low-quality input."""
    import sys

    sys.path.insert(0, os.environ["VIDEOSERVE_FLASHVSR_DIR"])
    import inference.runners.stream as stream
    from inference.decoders.base import DecodeResult
    from inference.loading import ModelBundle
    from inference.loading.model_bundle import FlowMatchInferenceScheduler
    from inference.presets import stream_config_for_mode

    from videoserve.backends.flashvsr_plus import DECODE_EVERY, FlashVSRPlus

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.LQ_proj_in = SimpleNamespace(clear_cache=lambda: None, stream_forward=lambda clip: [clip.mean()[None, None]])

        def forward_stream(self, latents, *_, **__):
            return latents

    class Decoder:
        def eval(self):
            return self

        def reset(self):
            pass

        def decode_stream_segment(self, latents, video, *, first=False):
            return DecodeResult(video.clone())

    model = FlashVSRPlus("flashvsr-plus", "unused")
    model._stream, model._swap, model._roomy = stream, (stream._offload_dit, stream._restore_dit), True
    model._configs = {
        name: stream_config_for_mode("turbo", device="cpu", decode_every=DECODE_EVERY, temporal_compression=c)
        for name, c in (("normal", 4), ("high", 2))
    }
    model._bundle = ModelBundle(Network(), Decoder(), FlowMatchInferenceScheduler(5.0), torch.zeros(1, 4))
    frames = [np.full((60, 100, 3), i, np.uint8) for i in range(count)]
    out = []
    with torch.inference_mode():
        model.process(iter(frames), count, (100, 60), (200, 120), {"seed": 1, "motion": motion}, out.append)
    assert len(out) == count
    assert out[0].shape == (1, 3, 120, 200)
    values = torch.cat(out).mean(dim=(1, 2, 3)) * 255
    assert torch.allclose(values, torch.arange(count).float(), atol=0.6)


@pytest.mark.skipif("VIDEOSERVE_SEEDVR2_DIR" not in os.environ, reason="needs the pinned SeedVR2 checkout")
@pytest.mark.parametrize("count", [1, 21, 57, 130])
def test_seedvr2_adapter_with_upstream_arguments(count, monkeypatch):
    from videoserve.backends.seedvr2 import SeedVR2

    model = SeedVR2("seedvr2-3b", "unused")
    monkeypatch.setattr(model, "check_weights", lambda: None)
    model.load()
    assert model._args.dit_model == "seedvr2_ema_3b_fp16.safetensors"

    def core(video, args, device, debug, cache):
        assert args.batch_size % 4 == 1 and args.resolution == 1080
        return video.float()

    monkeypatch.setattr(model._cli, "_process_frames_core", core)
    frames = [np.full((36, 64, 3), i, np.uint8) for i in range(count)]
    out = []
    model.process(iter(frames), count, (64, 36), (1920, 1080), {"seed": 1}, out.append)
    values = torch.cat(out).mean(dim=(1, 2, 3)) * 255
    assert torch.allclose(values, torch.arange(count).float(), atol=0.6)


@pytest.mark.skipif("VIDEOSERVE_RELAYVSR_DIR" not in os.environ, reason="needs the pinned RelayVSR checkout")
@pytest.mark.parametrize("count", [1, 16, 40])
def test_relayvsr_adapter_against_the_real_frame_stream(count, monkeypatch):
    """Upstream's stream class with stub networks that enlarge the input by four."""
    import sys

    sys.path.insert(0, os.environ["VIDEOSERVE_RELAYVSR_DIR"])
    import refvsr_inference.models.wan.sampling as sampling

    from videoserve.backends.relayvsr import RelayVSR

    class Sampler:
        def __init__(self, **_):
            pass

        def prepare_streaming(self, **_):
            pass

        def create_streaming_state(self, _):
            return None

        def sample_streaming_latent_step(self, lq_frame, **_):
            return lq_frame

    monkeypatch.setattr(sampling, "WanVSRPipeline", Sampler)
    flash = SimpleNamespace(
        condition_mode="endpoints", training=False, prepare_streaming=lambda *_: None,
        prepare_condition=lambda x: x, begin_stream=lambda *_, **__: 0,
        decode_step=lambda x, state: (torch.nn.functional.interpolate(x.float(), scale_factor=4), state),
    )
    model = RelayVSR("relayvsr", "unused")
    model._wan = SimpleNamespace(
        training=False, config=SimpleNamespace(patch_size=(1, 2, 2)), prompt_embeds=None, temporal_context_frames=4
    )
    model._flash = flash
    out = []
    frames = ramp(count, 36, 52, step=5)
    model.process(iter(frames), count, (52, 36), (104, 72), {"seed": 1}, out.append)
    assert len(out) == count and out[0].shape == (1, 3, 144, 208)
    values = torch.cat(out).float().mean(dim=(1, 2, 3)) * 255
    assert torch.allclose(values, 5.0 * torch.arange(count), atol=1.0)


def test_kandinsky_windows_cover_every_frame():
    from videoserve.backends.kandinsky import OVERLAP, plan_windows

    for longest in (57, 121):
        for count in range(1, 700):
            windows, length = plan_windows(count, longest)
            assert length % 8 == 1 and length <= longest
            # The last window starts before the footage ends, and has more in it than the overlap.
            last_start = (windows - 1) * (length - OVERLAP)
            assert last_start + length >= count
            assert windows == 1 or count - last_start > OVERLAP


def test_kandinsky_picks_the_smallest_sufficient_factor():
    from videoserve.backends.kandinsky import pick_scale

    assert pick_scale((1920, 1080), (1920, 1080)) == 2
    assert pick_scale((1920, 1080), (3840, 2160)) == 2
    assert pick_scale((854, 480), (1920, 1080)) == 2.25
    assert pick_scale((640, 360), (1920, 1080)) == 4


@pytest.mark.parametrize("scale", [1, 2, 4])
@pytest.mark.parametrize("count", [1, 9, 121, 250])
def test_kandinsky_adapter_keeps_order_across_windows(count, scale):
    from videoserve.backends.kandinsky import KandinskyVSR

    def pipe(video, resolution_scale, seed):
        assert video.dtype == torch.uint8 and video.shape[0] % 8 == 1
        big = video.repeat_interleave(resolution_scale, 2).repeat_interleave(resolution_scale, 3)
        return SimpleNamespace(frames=big.permute(1, 0, 2, 3)[None])

    model = KandinskyVSR("kandinsky-vsr", "unused")
    model._pipe, out = pipe, []
    model.process(iter(ramp(count, 8, 12, step=1)), count, (12, 8), (12 * scale, 8 * scale), {"seed": 1}, out.append)
    values = torch.cat(out).mean(dim=(1, 2, 3)) * 255
    assert torch.allclose(values, torch.arange(count).float(), atol=0.01)


@pytest.mark.skipif("VIDEOSERVE_SEEDVR2_DIR" not in os.environ, reason="needs the pinned SeedVR2 checkout")
@pytest.mark.parametrize("key", ["seedvr2-3b-q8", "seedvr2-7b-q4"])
def test_small_seedvr2_weights_are_the_ones_upstream_publishes(key, monkeypatch):
    from videoserve.backends import seedvr2

    monkeypatch.setattr(seedvr2, "is_small_gpu", lambda device: True)
    model = seedvr2.SeedVR2(key, "unused")
    monkeypatch.setattr(model, "check_weights", lambda: None)
    model.load()
    from src.utils.model_registry import MODEL_REGISTRY

    weight = model.spec.weights[0]
    upstream = MODEL_REGISTRY[model._args.dit_model]
    assert (upstream.repo, upstream.sha256) == (weight.repo, weight.sha256)
    assert model._args.dit_offload_device == model._args.vae_offload_device == "cpu"

    def core(video, args, *_):
        assert args.batch_size == seedvr2.batch_frames(1920 * 1080, True) and args.vae_decode_tiled
        return video.float()

    monkeypatch.setattr(model._cli, "_process_frames_core", core)
    out = []
    model.process(iter(ramp(30, 36, 64, 5)), 30, (64, 36), (1920, 1080), {"seed": 1}, out.append)
    assert len(out) == 30


@pytest.mark.skipif("VIDEOSERVE_KANDINSKY_DIR" not in os.environ, reason="needs the pinned Kandinsky VSR checkout")
def test_kandinsky_keeps_the_frame_corners():
    import importlib.util

    from videoserve.backends.kandinsky import keep_corners

    path = os.path.join(os.environ["VIDEOSERVE_KANDINSKY_DIR"], "src/kandinsky_sr/core/algo/tiling_utils.py")
    spec = importlib.util.spec_from_file_location("kandinsky_tiling_utils", path)
    tiling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiling)

    grid = tiling.TileGrid(272, 480, tops=(0, 268), lefts=(0, 480))
    tiles = [torch.full((3, 1, 544, 960), 200.0)] * 4
    assert tiling.stitch_tiles_hanning(tiles, grid, 540, 960, scale=2).min() < 1  # upstream's black corners

    keep_corners(tiling)
    keep_corners(tiling)
    stitched = tiling.stitch_tiles_hanning(tiles, grid, 540, 960, scale=2)
    assert torch.allclose(stitched, torch.full_like(stitched, 200.0), atol=1e-2)


@pytest.mark.skipif("VIDEOSERVE_KANDINSKY_DIR" not in os.environ, reason="needs the pinned Kandinsky VSR checkout")
@pytest.mark.parametrize("key,small_gpu", [("kandinsky-vsr", False), ("kandinsky-vsr-q8", False),
                                           ("kandinsky-vsr-q8", True)])
@torch._dynamo.config.patch(disable=True)  # its compiled attention is written for CUDA
def test_kandinsky_loads_from_a_read_only_weights_folder(key, small_gpu, tmp_path, monkeypatch):
    """Upstream's own loading and tiling, with networks a fraction of the real size and random weights."""
    import json
    import sys

    from safetensors.torch import save_file

    sys.path.insert(0, os.path.join(os.environ["VIDEOSERVE_KANDINSKY_DIR"], "src"))
    from kandinsky_sr.pipeline import components

    from videoserve.backends import kandinsky
    from videoserve.backends.kandinsky import KandinskyVSR

    monkeypatch.setattr(kandinsky, "is_small_gpu", lambda device: small_gpu)
    torch.manual_seed(0)
    root = tmp_path / "weights" / key
    attention = {
        "512": {
            "type": "nabla", "P": 0.8, "P_warmup_start": 0.95, "P_warmup_steps": 0, "add_sta": True, "causal": False,
            "chunk": False, "glob": False, "local": False, "method": "topcdf", "wH": 7, "wT": 11, "wW": 7, "window": 3,
        },
    }
    upscaler = {
        "architecture": "multi_scale", "bare_stem": True, "in_channels": 64, "hidden_channels": 32,
        "modulated_norm": True, "modulated_output_proj": True, "num_mid_blocks": 1, "num_post_blocks": 1,
        "num_pre_blocks": 1, "stage_channels": [32, 32, 32], "upsample_mode": "pxs_v2", "upscale_factor": 4,
        "loss_weight_2x": 0.0, "loss_weight_4x": 1.0, "dims": 3, "input_skip": False, "temporal_mix": False,
        "temporal_padding": "replicate", "upsample_padding_mode": "zeros", "expand_ratio": 1,
    }
    configs = {
        "model_index.json": {"_class_name": "Kandinsky6SRPipeline"},
        "scheduler/scheduler_config.json": {
            "_class_name": "PiflowScheduler", "eps": 1e-6, "final_step_size_scale": 0.5, "n_grid": 10, "nfe": 2,
            "num_policy_substeps": 128, "num_train_timesteps": 1000, "shift": 5.0,
        },
        "transformer/config.json": {
            "attention_params": attention, "attribute_overrides": {}, "axes_dims": [16, 24, 24], "ff_dim": 64,
            "in_text_dim": 8, "in_text_dim2": 8, "in_visual_dim": 64, "instruct_type": "hybrid_anchor",
            "model_dim": 64, "num_text_blocks": 0, "num_visual_blocks": 1, "out_visual_dim": 640,
            "patch_size": [1, 1, 1], "time_dim": 32, "use_text": False, "visual_cond": True,
            "sr_params": {
                "cap_noise_timestep": False, "fps": 24, "lq_channel_noise_scale": 0.0, "lq_noise_scale": 0.7,
                "lq_noise_type": "ddpm", "scale_factor": {"512": [1.0, 2.0, 2.0]}, "scheduler_scale": 5.0,
                "visual_size": [512],
            },
        },
        "latent_upscaler/config.json": {
            "models": [{"model": upscaler, "target_scale": "4x"}], "scaling_factor": 0.91,
        },
        "vae/config.json": {
            "scaling_factor": 0.91, "spatial_factor": 16, "temporal_factor": 4, "vae_type": "video-kvae",
            "in_channels": 3, "out_channels": 3, "z_channels": 64, "ch": 128, "ch_mult": [0.125, 1, 2, 4, 8],
            "decoder_ch": 256, "decoder_ch_mult": [0.0625, 1, 2, 4, 8], "num_res_blocks": 2, "resolution": 0,
            "padding_mode": "zeros", "temporal_compress_times": 4, "temporal_compress_start_level": 1,
            "norm_type": "rms_norm", "double_z": True, "downsample_version": 2, "fix_pxs": True,
        },
    }
    for name, config in configs.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(config))
    (root / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"replaced by the stand-in below")

    from kandinsky_sr.core.components.latent_upscaler.config import MultiScaleModelConfig
    from kandinsky_sr.core.components.latent_upscaler.model.factory import build_upsampler
    from kandinsky_sr.pipeline.diffusers_bundle import training_config_from_transformer

    def save(name, state):
        tensors = {key: value.contiguous().clone() for key, value in state.items()}
        save_file(tensors, root / name / "diffusion_pytorch_model.safetensors")

    save("transformer", components.build_dit(training_config_from_transformer(root / "transformer")).state_dict())
    if key.endswith("q8"):
        pytest.importorskip("cyclopts")  # only the exporter needs it
        from kandinsky_sr.gguf.export import export_transformer_gguf

        export_transformer_gguf(root, root / "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf")
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
    bank = build_upsampler(MultiScaleModelConfig(**upscaler)).state_dict()
    save("latent_upscaler", {f"_models.1.{key}": value for key, value in bank.items()})

    class VAE(torch.nn.Module):
        """The real one checks its weights against fitted kernels, so random weights cannot be used."""

        config = SimpleNamespace(scaling_factor=0.91)

        def normalize_data(self, x):
            return x / 128 - 1

        def denormalize_data(self, x):
            return (x + 1) * 128

        def encode(self, x):
            assert x.shape[2] % 8 == 1 and x.shape[3] % 16 == x.shape[4] % 16 == 0
            small = torch.nn.functional.avg_pool3d(x[:, :1], (1, 16, 16))[:, :, ::4]
            return small.repeat(1, 64, 1, 1, 1), None

        def decode(self, z, *_, **__):
            shape = 1 + 4 * (z.shape[2] - 1), z.shape[3] * 16, z.shape[4] * 16
            return SimpleNamespace(sample=torch.nn.functional.interpolate(z[:, :3].float(), shape))

    autocast = torch.autocast  # upstream names CUDA; run the same mixed precision on the CPU
    monkeypatch.setattr(torch, "autocast", lambda device_type, **options: autocast("cpu", **options))
    monkeypatch.setattr(components, "build_vae_for_backend", lambda *_: VAE())
    monkeypatch.setattr(KandinskyVSR, "check_weights", lambda self: None)
    before = sorted(root.rglob("*"))
    model = KandinskyVSR(key, tmp_path / "weights")
    used = []
    if small_gpu:
        use = kandinsky.TakeTurns.use
        monkeypatch.setattr(kandinsky.TakeTurns, "use", lambda self, *n, **k: used.append(n) or use(self, *n, **k))
    model.load()
    assert sorted(root.rglob("*")) == before
    assert any("GGUF" in type(m).__name__ for m in model._pipe.dit.modules()) == key.endswith("q8")

    out = []
    with torch.inference_mode():
        model.process(iter(ramp(11, 70, 130)), 11, (130, 70), (520, 280), {"seed": 1}, out.append)
    assert len(out) == 11 and out[0].shape == (1, 3, 280, 520)
    assert all(frame.isfinite().all() and 0 <= frame.min() and frame.max() <= 1 for frame in out)
    assert {name for names in used for name in names} == ({"dit", "vae", "latent_upscaler"} if small_gpu else set())


def test_networks_take_turns():
    from videoserve.backends.kandinsky import TakeTurns

    class Module:
        def to(self, device):
            self.device = device
            return self

    turns, a, b = TakeTurns("cuda:0"), Module(), Module()
    turns.register("a", a)
    turns.register("b", b)
    with pytest.raises(RuntimeError), turns.use("a"):
        assert (a.device, b.device) == ("cuda:0", "cpu")
        raise RuntimeError
    assert a.device == "cpu"
    turns.release("a", "never registered")


@pytest.mark.skipif("VIDEOSERVE_RECAVSR_DIR" not in os.environ, reason="needs the pinned ReCaVSR checkout")
def test_recavsr_with_a_small_random_model(tmp_path, monkeypatch):
    """Upstream's own loading, caches and decoder. Only the transformer is smaller than the real one."""
    import json
    import shutil
    import sys

    from safetensors.torch import save_file

    code = tmp_path / "code"
    shutil.copytree(os.environ["VIDEOSERVE_RECAVSR_DIR"], code, ignore=shutil.ignore_patterns(".git", "assets"))
    config = json.loads((code / "checkpoints" / "model_config.json").read_text())
    config.update(num_layers=3, num_attention_heads=2, ffn_dim=64, text_dim=32, lq_proj_hidden_dim1=32,
                  lq_proj_hidden_dim2=48)
    config["static_kv_router"]["layer_actions"] = ["none", "recent_2", "recent_4_anchor"]
    (code / "checkpoints" / "model_config.json").write_text(json.dumps(config))
    monkeypatch.setenv("VIDEOSERVE_RECAVSR_DIR", str(code))
    sys.path.insert(0, str(code))
    from recavsr_infer.models.flashdecoder.flashdecoder_wan22 import FlashDecoder
    from recavsr_infer.weights import make_model

    from videoserve.backends.recavsr import ReCaVSR

    torch.manual_seed(0)
    root = tmp_path / "weights" / "recavsr"
    root.mkdir(parents=True)
    save_file({k: v.contiguous().clone() for k, v in make_model(config).state_dict().items()},
              root / "transformer.safetensors")
    decoder = json.loads((code / "checkpoints" / "flashdecoder_config.json").read_text())
    save_file({k: v.contiguous().clone() for k, v in FlashDecoder.from_variant(**decoder).state_dict().items()},
              root / "flashdecoder.safetensors")
    save_file({"positive": torch.randn(1, 8, 32)}, root / "prompt.safetensors")

    monkeypatch.setattr(ReCaVSR, "check_weights", lambda self: None)
    model = ReCaVSR("recavsr", tmp_path / "weights")
    model.load()

    def run(count, seed=1):
        out = []
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 256, (36, 50, 3), np.uint8) for _ in range(count)]
        with torch.inference_mode():
            model.process(iter(frames), count, (50, 36), (100, 72), {"seed": seed}, out.append)
        return torch.cat(out)

    first = run(35)
    assert first.shape == (35, 3, 72, 100) and first.isfinite().all()
    session = model._sessions[96, 128][0]
    assert torch.equal(run(35), first)  # nothing is left over from the segment before
    assert model._sessions[96, 128][0] is session
    assert not torch.equal(run(35, seed=2), first)
    assert run(1).shape[0] == 1
    # The model is causal, so the first block does not depend on how much footage follows.
    assert torch.allclose(run(21), first[:21], atol=1e-5)

    # The same weights in int8 must paint nearly the same picture.
    comfy_kitchen = pytest.importorskip("comfy_kitchen.tensor.int8")
    small = tmp_path / "weights" / "recavsr-int8"
    small.mkdir()
    for name in ("flashdecoder.safetensors", "prompt.safetensors"):
        shutil.copy(root / name, small / name)
    from safetensors.torch import load_file

    state = load_file(root / "transformer.safetensors")
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    layers = [k for k in state if k.startswith("blocks.") and k.endswith(
        ("attn1.to_q.weight", "attn1.to_k.weight", "attn1.to_v.weight", "attn1.to_out.0.weight",
         "attn2.to_q.weight", "attn2.to_out.0.weight", "ffn.net.0.proj.weight"))]
    for name in layers:  # what the published file's converter does
        weight, params = comfy_kitchen.TensorWiseINT8Layout.quantize(
            state[name], is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256)
        state[name] = weight
        state[f"{name}_scale"] = params.scale.float()
        state[name.removesuffix("weight") + "comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()),
                                                                           dtype=torch.uint8)
    save_file(state, small / "recavsr_transformer_int8_convrot.safetensors")
    model = ReCaVSR("recavsr-int8", tmp_path / "weights")
    model.load()
    from videoserve.backends.int8 import Int8Linear

    quantized = [m for m in model._model.modules() if isinstance(m, Int8Linear)]
    assert len(quantized) == len(layers) == 21
    assert all(m.weight.dtype == torch.int8 and m.weight_scale.dtype == torch.float32 for m in quantized)
    second = run(35)
    assert not torch.equal(second, first)
    assert (second - first).abs().mean() < 0.1 * (run(35, seed=2) - first).abs().mean()
