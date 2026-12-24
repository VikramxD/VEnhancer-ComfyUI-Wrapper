"""Each model's real code with small random weights: shapes, order and wiring, not picture quality."""

import json

import pytest
import torch

pytestmark = pytest.mark.usefixtures("no_download")


def save(module, path, metadata=None):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in module.state_dict().items()}, path, metadata=metadata)


def fill(module, scale=0.02):
    generator = torch.Generator().manual_seed(0)
    for name, value in [*module.named_parameters(), *module.named_buffers()]:
        if value.is_floating_point():
            value.data = torch.randn(value.shape, generator=generator) * scale + (1.0 if "norm" in name else 0.0)
    return module


def upscale(nodes, model, images, size=None, seed=1):
    upscaler = nodes["VSRLoadUpscaler"].execute(model, False).args[0]
    size = size or {"size": "scale by", "factor": 2.0}
    return nodes["VSRUpscaleFrames"].execute(upscaler, images, size, seed).args[0]


@pytest.mark.parametrize("variant, factor", [("2x", 2), ("4x", 4)])
def test_relayvsr(nodes, vsr, clip, models_dir, variant, factor):
    import comfy.ops
    from comfy.ldm.wan.model_vsr import RelayFlash, RelayVSRWanModel

    ops = comfy.ops.disable_weight_init
    dit = RelayVSRWanModel(upscale_factor=factor, operations=ops, patch_size=(1, 2, 2), in_dim=48, out_dim=48, dim=128,
                           ffn_dim=256, num_heads=1, num_layers=2, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    files = vsr.models.catalogue()["RelayVSR"].variants()[variant]
    save(fill(dit), models_dir / "diffusion_models" / files[0].name)
    save(fill(RelayFlash(factor)), models_dir / "vae" / files[1].name,
         {"config": json.dumps({"upscale_factor": factor})})
    model = {"model": "RelayVSR", "variant": variant, "detail": 0.0}
    source = clip(33, 70, 50)
    out = upscale(nodes, model, source)
    assert tuple(out.shape) == (33, 100, 140, 3)
    # Without the model's detail this is a resize, so frames must line up with the source.
    assert (out - vsr.frames.resize(source, (140, 100))).abs().max() < 0.03
    model["detail"] = 1.0
    assert not torch.allclose(upscale(nodes, model, source), out, atol=1e-3)
    assert tuple(upscale(nodes, model, source[:1]).shape) == (1, 100, 140, 3)


def test_seedvr2(nodes, vsr, clip, models_dir, monkeypatch):
    import comfy.model_detection
    import comfy.ops
    from comfy.ldm.seedvr.model import NaDiT
    from comfy.ldm.seedvr.vae import VideoAutoencoderKLWrapper

    config = dict(vid_dim=128, heads=2, num_layers=2, mm_layers=1, norm_eps=1e-5, mlp_type="swiglu", vid_out_norm=True)
    files = vsr.models.catalogue()["SeedVR2"].variants()["3B int8"]
    dit = fill(NaDiT(**config, operations=comfy.ops.disable_weight_init, device="cpu", dtype=torch.float32))
    save(dit, models_dir / "diffusion_models" / files[0].name)
    save(fill(VideoAutoencoderKLWrapper()).half(), models_dir / "vae" / files[1].name)
    # ComfyUI recognises only the released sizes by their weights.
    monkeypatch.setattr(comfy.model_detection, "detect_unet_config",
                        lambda *a, **k: {"image_model": "seedvr2", **config})
    model = {"model": "SeedVR2", "variant": "3B int8", "color_correction": "lab", "frames_per_chunk": 6}
    source = clip(11, 40, 36)
    out = upscale(nodes, model, source)
    assert tuple(out.shape) == (11, 72, 80, 3) and out.isfinite().all()
    # Whatever random weights paint, colour correction has to follow the source over time.
    assert (out.mean((1, 2)) - source.mean((1, 2))).abs().max() < 0.1


def test_image_upscaler(nodes, vsr, clip, models_dir):
    from safetensors.torch import save_file
    from spandrel.architectures.ESRGAN.__arch.RRDB import RRDBNet

    net = fill(RRDBNet(num_blocks=1, num_filters=16, scale=4, plus=False))
    name = "RealESRGAN_x4plus.safetensors"
    save_file({k: v.contiguous().clone() for k, v in net.state_dict().items()}, models_dir / "upscale_models" / name)
    model = {"model": "Image upscaler", "variant": name, "deflicker": 0.0}
    out = upscale(nodes, model, clip(3, 40, 36), {"size": "scale by", "factor": 1.5})
    assert tuple(out.shape) == (3, 54, 60, 3)
    save_file({k: v.contiguous().clone() for k, v in net.state_dict().items()}, models_dir / "upscale_models/mine.pth")
    assert list(vsr.models_per_frame.variants()) == [name, "mine.pth"]


def test_deflicker(nodes, vsr, clip, models_dir):
    from safetensors.torch import save_file
    from torchvision.models.optical_flow import raft_large

    flow = vsr.models_per_frame.FLOW
    # Zero weights see no motion, which is right for this still picture.
    save_file({k: torch.zeros_like(v).contiguous() for k, v in raft_large().state_dict().items()},
              models_dir / flow.folder / flow.name)
    engine = vsr.models_per_frame.PerFrame.__new__(vsr.models_per_frame.PerFrame)
    engine.options, engine._flow = {"deflicker": 1.0}, None
    source = torch.full((6, 128, 128, 3), 0.5)
    flicker = torch.nn.functional.interpolate(source.movedim(-1, 1), scale_factor=2).movedim(1, -1)
    # Flicker is a drift of whole areas: the node keeps fine detail on purpose.
    patches = torch.randn(6, 3, 4, 4) * 0.05
    flicker = flicker + torch.nn.functional.interpolate(patches, size=(256, 256), mode="bicubic").movedim(1, -1)
    out = engine._deflicker(flicker, source)
    assert out.shape == flicker.shape
    assert (out[1:] - out[:-1]).abs().mean() < 0.7 * (flicker[1:] - flicker[:-1]).abs().mean()


@pytest.fixture
def tiny_flashvsr(vsr, models_dir, monkeypatch):
    """FlashVSR+ with 2 of its 30 layers, each of the two kinds the turbo weights have."""
    from importlib import import_module

    vendor = f"{vsr.models.__name__.rsplit('.', 1)[0]}.vendor.flashvsr_plus"
    config = import_module(f"{vendor}.models.config")
    presets = import_module(f"{vendor}.inference.presets")
    tiny_model = import_module(f"{vendor}.inference.decoders.tiny_model")
    models = import_module(f"{vendor}.models")
    monkeypatch.setattr(config.DiTConfig.__init__, "__defaults__",
                        tuple({1536: 256, 8960: 256, 12: 2, 30: 2}.get(v, v) if isinstance(v, int) else v
                              for v in config.DiTConfig.__init__.__defaults__))
    monkeypatch.setattr(presets, "HYBRID_B25_REPLACEMENT_LAYERS", (1,))
    dit = models.build_model(models.FlashVSRModelConfig(
        attention=presets.stream_config_for_mode("turbo", device="cpu").attention_config(),
        lq_projection=models.LQProjectionConfig(enabled=True, num_injection_layers=1),
        replacement=models.BlockReplacementConfig(layers=(1,)),
    ))
    fill(dit)
    base = models_dir / "diffusion_models/flashvsr_plus"
    decoder = tiny_model.build_tcdecoder([512, 256, 128, 128], "cpu", torch.float32, 784)
    for kind in ("turbo", "base"):
        save(dit, base / kind / "dit.safetensors")
        save(dit.LQ_proj_in, base / kind / "lq_proj_in.safetensors")
    torch.save(decoder.state_dict(), base / "TCDecoder.ckpt")


@pytest.mark.parametrize("variant, motion, count", [("turbo", "normal", 41), ("turbo", "high", 6), ("base", "normal", 1)])
def test_flashvsr(nodes, clip, tiny_flashvsr, variant, motion, count):
    model = {"model": "FlashVSR+", "variant": variant, "motion": motion, "color_correction": True}
    source = clip(count, 70, 60)
    out = upscale(nodes, model, source)
    assert tuple(out.shape) == (count, 120, 140, 3) and out.isfinite().all()
    # Colour correction takes the low frequencies from the source, frame by frame.
    assert (out.mean((1, 2)) - source.mean((1, 2))).abs().max() < 0.05


def test_gathered_attention_is_exact(vsr):
    from importlib import import_module

    vendor = f"{vsr.models.__name__.rsplit('.', 1)[0]}.vendor.flashvsr_plus"
    reference = import_module(f"{vendor}.flashvsr_attn.reference").reference_block_sparse_attention
    generator = torch.Generator().manual_seed(1)
    q = torch.randn(1, 3, 6, 128, 128, generator=generator).bfloat16()
    k, v = (torch.randn(1, 3, 11, 128, 128, generator=generator).bfloat16() for _ in range(2))
    mask = torch.rand(1, 3, 6, 11, generator=generator) > 0.6
    mask[0, 1, 2] = False  # a row that may look at nothing
    expected = reference(q, k, v, mask)
    for budget in (1, 10**7, 10**9):
        out = vsr.models_sparse_attention.gathered_attention(q, k, v, mask, budget=budget)
        assert torch.allclose(out.float(), expected.float(), atol=0.03)


def test_frame_rate(nodes, vsr, models_dir):
    from comfy_extras.frame_interpolation_models.ifnet import IFNet
    from safetensors.torch import save_file

    net = IFNet(head_ch=4, channels=[192, 128, 96, 64, 32])
    file = vsr.post.INTERPOLATORS["RIFE 4.26"]
    save_file({k: torch.zeros_like(v).contiguous() for k, v in net.state_dict().items()},
              models_dir / file.folder / file.name)
    # Zero weights mean no motion and an even blend, so the result is known.
    images = (torch.arange(20).float() / 40).view(-1, 1, 1, 1).expand(-1, 80, 72, 3).clone()
    images[10:] += 0.4
    out, fps = nodes["VSRInterpolateFrames"].execute(images, 24.0, 60.0, "RIFE 4.26", 0.15, False).args
    assert fps == 60 and tuple(out.shape) == (50, 80, 72, 3)
    level = out.mean((1, 2, 3))
    assert torch.allclose(level[[0, 5, 10]], images[[0, 2, 4], 0, 0, 0], atol=1e-4)
    assert not ((level > 0.26) & (level < 0.62)).any()  # nothing blended across the cut
    assert (level[1:] >= level[:-1] - 1e-4).all()


def test_served_model(vsr, clip, monkeypatch):
    """The path that models of the serving API take, with a stand-in for the network."""
    from importlib import import_module

    serving = vsr.models_serving
    backends = import_module(serving.registry().__name__.rsplit(".", 1)[0] + ".backends")
    calls = []

    class Stub:
        low_memory, device = False, "cuda:0"

        def load(self):
            calls.append(self.device)

        def process(self, frames, count, src, dst, options, emit):
            calls.append((count, src, dst, options, self.low_memory))
            if not self.low_memory:
                raise torch.cuda.OutOfMemoryError("full")
            for frame in frames:
                emit(torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255)

    monkeypatch.setattr(backends, "create", lambda key, root: Stub())
    monkeypatch.setattr(serving, "fetch", lambda key, download: None)
    entry = serving.registry().MODELS["realesrgan"]
    upscaler = vsr.models.Upscaler(serving._spec(entry), "default", {}, True)
    source = clip(5, 40, 30)
    with upscaler.session() as run:
        out = run(source, (80, 60), 7)
    assert torch.allclose(out, vsr.frames.resize(source, (80, 60)), atol=0.02)
    assert calls == ["cpu", (5, (40, 30), (80, 60), {"seed": 7}, False), (5, (40, 30), (80, 60), {"seed": 7}, True)]
