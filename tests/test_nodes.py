"""Sizes, segments, post-production and the picker."""

import json
from fractions import Fraction

import av
import numpy as np
import pytest
import torch


def test_picker_lists_every_model(nodes, vsr):
    names = list(vsr.models.catalogue())
    assert names[:3] == ["SeedVR2", "RelayVSR", "FlashVSR+"]
    assert {"Image upscaler", "Resize only"} <= set(names)
    schema = nodes["VSRLoadUpscaler"].GET_SCHEMA()
    assert [option.key for option in schema.inputs[0].options] == names
    for cls in nodes.values():
        json.dumps(cls.GET_NODE_INFO_V1())  # what ComfyUI sends to the browser


def test_new_serving_models_appear_by_themselves(vsr):
    from dataclasses import replace

    registry = vsr.models_serving.registry()
    entry = replace(registry.MODELS["realesrgan"], key="new", title="New model")
    spec = vsr.models_serving._spec(entry)
    assert (spec.name, spec.licence) == ("New model", entry.licence)
    shown = {s.name for s in vsr.models_serving.SPECS}
    expected = {e.title for k, e in registry.MODELS.items()
                if e.kind == "upscale" and not e.variant_of and k not in vsr.models_serving.RUN_BY_COMFYUI}
    assert shown == expected


def test_smaller_weights_are_variants_of_their_model(vsr, monkeypatch):
    specs = {s.name: s for s in vsr.models_serving.SPECS}
    assert list(specs["ReCaVSR"].variants()) == ["default", "int8"]
    assert list(specs["Kandinsky VSR 2.0"].variants()) == ["default", "Q8"]
    fetched = []
    monkeypatch.setattr(vsr.models_serving, "fetch", lambda key, download: fetched.append(key))
    for variant in ("default", "int8"):
        with vsr.models.Upscaler(specs["ReCaVSR"], variant, {}, True).session():
            pass
    assert fetched == ["recavsr", "recavsr-int8"]


@pytest.mark.parametrize("size, expected", [
    ({"size": "scale by", "factor": 2.0}, (1280, 720)),
    ({"size": "scale by", "factor": 1.33}, (852, 478)),
    ({"size": "short side", "pixels": 1080}, (1920, 1080)),
])
def test_target_size(vsr, size, expected):
    assert vsr.frames.target_size(640, 360, size) == expected


def test_portrait_uses_the_short_side(vsr):
    assert vsr.frames.target_size(360, 640, {"size": "short side", "pixels": 1080}) == (1080, 1920)


@pytest.mark.parametrize("count", [1, 5, 40, 41, 100])
@pytest.mark.parametrize("context", [0, 1, 2, 8, 15, 16])
def test_segments_keep_every_frame_in_order(vsr, count, context):
    frames = torch.arange(count).float().view(-1, 1, 1, 1).expand(-1, 2, 2, 3) / 100
    out = torch.cat(list(vsr.video.process_segments(iter(frames.split(20)), context, lambda x: x)))
    assert torch.allclose(out, frames, atol=1e-6)


def test_seams_are_blended(vsr):
    """A model whose brightness jumps between segments must not show a step."""
    calls = iter([0.2, 0.8])
    source = torch.zeros(40, 2, 2, 3)
    out = torch.cat(list(vsr.video.process_segments(iter(source.split(20)), 16, lambda x: x + next(calls))))
    steps = (out[1:, 0, 0, 0] - out[:-1, 0, 0, 0]).abs()
    assert len(out) == 40 and steps.max() < 0.1


def write_video(path, frames, rate, audio_seconds=0.0):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("h264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv444p"
        stream.options = {"crf": "1", "bf": "2"}
        sound = out.add_stream("aac", rate=48000, layout="stereo") if audio_seconds else None
        for frame in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray((frame.numpy() * 255).astype(np.uint8), format="rgb24")))
        out.mux(stream.encode())
        if sound:
            t = np.arange(int(48000 * audio_seconds)) / 48000
            wave = np.stack([np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32) * 0.3
            frame = av.AudioFrame.from_ndarray(wave, format="fltp", layout="stereo")
            frame.sample_rate = 48000
            out.mux(sound.encode(frame))
            out.mux(sound.encode())


@pytest.mark.parametrize("rate", [Fraction(24), Fraction(30000, 1001), Fraction(25)])
def test_reading_in_segments_matches_reading_at_once(vsr, clip, tmp_path, rate):
    from comfy_api.latest import InputImpl

    write_video(tmp_path / "in.mp4", clip(100, 64, 48), rate)
    video = InputImpl.VideoFromFile(str(tmp_path / "in.mp4"))
    whole = video.get_components().images
    parts = list(vsr.video.read_segments(video, 17))
    assert len(parts) == 6 and torch.equal(torch.cat(parts), whole)
    trimmed = video.as_trimmed(1.0, 2.0)
    expected = trimmed.get_components().images
    assert torch.equal(torch.cat(list(vsr.video.read_segments(trimmed, 17))), expected)


@pytest.mark.parametrize("pixels", [96])
def test_upscale_video_keeps_length_rate_and_sound(nodes, clip, tmp_path, pixels):
    from comfy_api.latest import InputImpl

    source = clip(75, 64, 48)
    write_video(tmp_path / "in.mp4", source, Fraction(25), audio_seconds=3.0)
    video = InputImpl.VideoFromFile(str(tmp_path / "in.mp4"))
    upscaler = nodes["VSRLoadUpscaler"].execute({"model": "Resize only", "variant": "bicubic"}, False).args[0]
    size = {"size": "short side", "pixels": pixels}
    result = nodes["VSRUpscaleVideo"].execute(upscaler, video, size, 0, 21, 10.0).args[0]
    result.save_to(str(tmp_path / "out.mp4"))
    saved = InputImpl.VideoFromFile(str(tmp_path / "out.mp4")).get_components()
    assert tuple(saved.images.shape) == (75, 96, 128, 3) and saved.frame_rate == 25
    # Every frame is where it belongs: its blue channel holds its time.
    assert (saved.images[..., 2].mean((1, 2)) - source[..., 2].mean((1, 2))).abs().max() < 0.02
    seconds = saved.audio["waveform"].shape[-1] / saved.audio["sample_rate"]
    assert abs(seconds - 3.0) < 0.05 and saved.audio["waveform"].abs().max() > 0.2


def test_missing_files_are_explained(nodes, models_dir):
    model = {"model": "SeedVR2", "variant": "3B int8", "color_correction": "lab", "frames_per_chunk": 0}
    with pytest.raises(FileNotFoundError) as error:
        nodes["VSRLoadUpscaler"].execute(model, False)
    text = str(error.value)
    assert "huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8" in text
    assert "models/vae/seedvr2_ema_vae_fp16.safetensors" in text


def test_download_lands_whole_or_not_at_all(vsr, models_dir, monkeypatch):
    import huggingface_hub

    def fetch(repo, path, local_dir):
        target = models_dir / local_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 10)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    file = vsr.weights.ModelFile("vae", "sub/a.safetensors", "o/r", "d/a.safetensors", 10)
    assert vsr.weights.ensure([file], True) == [str(models_dir / "vae/sub/a.safetensors")]
    short = vsr.weights.ModelFile("vae", "b.safetensors", "o/r", "b.safetensors", 99)
    with pytest.raises(RuntimeError, match="expected 99"):
        vsr.weights.ensure([short], True)
    assert [p.name for p in (models_dir / "vae").rglob("*") if p.is_file()] == ["a.safetensors"]


def test_finish(nodes, clip):
    run = nodes["VSRFinishFrames"].execute
    source = clip(6, 64, 64)
    large = torch.nn.functional.interpolate(source.movedim(-1, 1), scale_factor=4, mode="bilinear").movedim(1, -1)
    tinted = (large * 0.8 + 0.1).clamp(0, 1)
    matched = run(tinted, 1.0, 0.0, 0.0, 0, source).args[0]
    assert (matched - large).abs().mean() < 0.2 * (tinted - large).abs().mean()
    assert torch.allclose(run(large, 1.0, 0.0, 0.0, 0).args[0], large)
    sharp = run(torch.rand(2, 32, 32, 3) * 0.5 + 0.25, 0.0, 2.0, 0.0, 0).args[0]
    assert sharp.min() >= 0.25 and sharp.max() <= 0.75  # no halos
    noisy = run(large, 0.0, 0.0, 0.5, 3).args[0]
    assert torch.equal(noisy, run(large, 0.0, 0.0, 0.5, 3).args[0]) and not torch.equal(noisy[0], noisy[1])


def test_cuts(vsr, clip):
    frames = torch.cat([clip(10, 64, 48) * 0.3, 1 - clip(10, 64, 48) * 0.3])
    assert vsr.post.find_cuts(frames, 0.15) == {10}
    assert vsr.post.find_cuts(frames, 0) == set()
