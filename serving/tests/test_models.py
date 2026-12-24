"""Model adapters on the CPU: real network code where it is in this package, stubs for the rest."""

import os
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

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
