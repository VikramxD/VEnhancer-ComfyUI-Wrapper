"""Post-production on decoded frames: frame rate, faces and finishing."""

from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction

import comfy.model_management as mm
import comfy.utils
import torch
import torch.nn.functional as F

from . import frames as fr
from . import kernels
from .weights import ModelFile, comfy_name, ensure

INTERPOLATION_REPO = "Comfy-Org/frame_interpolation"
INTERPOLATORS = {
    label: ModelFile("frame_interpolation", name, INTERPOLATION_REPO, f"frame_interpolation/{name}", size)
    for label, name, size in (
        ("RIFE 4.26", "rife_v4.26.safetensors", 22674688),
        ("RIFE 4.26 heavy", "rife_v4.26_heavy.safetensors", 22908216),
        ("RIFE 4.25", "rife_v4.25.safetensors", 22674688),
        ("FILM", "film_net_fp16.safetensors", 68882302),
    )
}


def find_cuts(frames: torch.Tensor, threshold: float) -> set[int]:
    """The first frame of each shot after the first. ``threshold`` is a mean change in 0..1."""
    if threshold <= 0 or len(frames) < 2:
        return set()
    small = torch.cat([F.adaptive_avg_pool2d(x, (36, 64)) for _, x in fr.batches(frames, 16)])
    change = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3))
    return {index + 1 for index, value in enumerate(change.tolist()) if value > threshold}


def interpolate(frames: torch.Tensor, fps: float, target_fps: float, model: str, cut_threshold: float, download: bool):
    """Resample to any frame rate with ComfyUI's interpolation models."""
    from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader

    frames = fr.rgb(frames)
    if len(frames) < 2 or fps == target_fps:
        return frames
    path = ensure([INTERPOLATORS[model]], download)[0]
    patcher = FrameInterpolationModelLoader.execute(comfy_name("frame_interpolation", path)).args[0]
    return resample(patcher, frames, fps, target_fps, find_cuts(frames, cut_threshold))


def resample(patcher, frames: torch.Tensor, fps: float, target_fps: float, cuts: set[int]) -> torch.Tensor:
    net, dtype, device = patcher.model, patcher.model_dtype(), patcher.load_device
    height, width = frames.shape[1:3]
    mm.load_models_gpu([patcher], memory_required=net.memory_used_forward(frames.shape, dtype))
    align = getattr(net, "pad_align", 1)
    pad = (0, -width % align, 0, -height % align)
    step = Fraction(fps).limit_denominator(100000) / Fraction(target_fps).limit_denominator(100000)
    total = max(1, round(len(frames) / step))
    out = fr.empty(total, (width, height))
    progress = comfy.utils.ProgressBar(total)
    pair, images, cache = None, None, {}

    def prepare(index):
        x = frames[index : index + 1].movedim(-1, 1).to(device, dtype)
        # Some models look at more context than a tiny frame has to reflect.
        return F.pad(x, pad, mode="reflect" if pad[1] < width and pad[3] < height else "replicate")

    for index in range(total):
        mm.throw_exception_if_processing_interrupted()
        position = min(index * step, len(frames) - 1)
        base = int(position)
        fraction = float(position - base)
        if fraction < 1e-3 or base + 1 in cuts:
            # Never blend across a cut: hold the last frame of the shot.
            out[index] = frames[base]
        elif fraction > 1 - 1e-3:
            out[index] = frames[base + 1]
        else:
            if pair != base:
                pair, images = base, (prepare(base), prepare(base + 1))
                cache = {"img0": net.extract_features(images[0]), "img1": net.extract_features(images[1])}
            time = torch.full((1, 1, *images[0].shape[-2:]), fraction, device=device, dtype=dtype)
            middle = net(*images, timestep=time, cache=cache)[:, :, :height, :width]
            fr.store(out, slice(index, index + 1), middle.float())
        progress.update_absolute(index + 1)
    return out


def restore_faces(frames: torch.Tensor, strength: float, cut_threshold: float, download: bool) -> torch.Tensor:
    """VividFace, as the serving API runs it."""
    from .models import serving

    try:
        import cv2  # noqa: F401
        import diffusers  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"Face restoration needs {error.name}. In this node pack's folder, run: "
            "python -m pip install -r requirements-faces.txt"
        ) from error

    frames = fr.rgb(frames)
    serving.fetch("vividface", download)
    size = (frames.shape[2], frames.shape[1])
    cuts = find_cuts(frames, cut_threshold)

    @contextmanager
    def read(scaled):
        def each():
            for start in range(0, len(frames), fr.BATCH):
                part = frames[start : start + fr.BATCH]
                yield from map(serving.to_bytes, fr.resize(part, scaled) if scaled else part)

        yield each()

    backend = serving.load("vividface")
    try:
        def attempt():
            collector = serving.Collector(len(frames), size)
            backend.restore(
                read, count=len(frames), size=size, cuts=sorted(cuts), options={"strength": strength}, emit=collector
            )
            return collector.result()

        return serving.with_retry(backend, attempt)
    finally:
        backend = None  # the closure above would otherwise keep it on the GPU
        mm.soft_empty_cache()


def finish(frames: torch.Tensor, source, match_color: float, sharpen: float, grain: float, seed: int) -> torch.Tensor:
    """Colour matching, then sharpening, then grain, so that grain is not sharpened."""
    frames = fr.rgb(frames)
    if source is not None and match_color:
        source = fr.rgb(source)
        if len(source) != len(frames):
            raise ValueError(f"source has {len(source)} frames but images has {len(frames)}; they must match")
    out = fr.empty(len(frames), (frames.shape[2], frames.shape[1]))
    device = mm.get_torch_device()
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed)
    fused = device.type == "cpu" and kernels.library() is not None
    for where, x in fr.batches(frames):
        height, width = x.shape[-2:]
        # Only the coarsest differences move, so the detail the upscaler added stays.
        grid = (max(2, height // 64), max(2, width // 64))
        reference = source[where].to(x.device).float() if source is not None and match_color else None
        noise = None
        if grain:
            noise = torch.randn((len(x), 1, height, width), generator=generator, device=generator.device).to(x.device)
        if fused:
            for index, image in enumerate(x.movedim(1, -1)):
                drift = None
                if reference is not None:
                    drift = kernels.area_mean(reference[index], grid) - kernels.area_mean(image, grid)
                    drift *= match_color
                out[where.start + index] = kernels.finish(
                    image, drift=drift, sharpen=sharpen, noise=None if noise is None else noise[index, 0],
                    grain=grain * 0.1,
                )
            continue
        if reference is not None:
            drift = F.interpolate(reference.movedim(-1, 1), grid, mode="area") - F.interpolate(x, grid, mode="area")
            x = x + F.interpolate(drift, (height, width), mode="bicubic", align_corners=False) * match_color
        if sharpen:
            x = _sharpen(x, sharpen)
        if grain:
            luma = x.mean(1, keepdim=True).clamp(0, 1)
            x = x + noise * (luma * (1 - luma)).sqrt() * grain * 0.1
        fr.store(out, where, x)
    return out


def _sharpen(x: torch.Tensor, amount: float) -> torch.Tensor:
    around = F.pad(x, (1, 1, 1, 1), mode="replicate")
    if x.device.type == "cpu":
        # PyTorch's CPU pooling is several times slower than comparing shifted copies.
        def over(combine):
            rows = combine(combine(around[:, :, :-2], around[:, :, 1:-1]), around[:, :, 2:])
            return combine(combine(rows[..., :-2], rows[..., 1:-1]), rows[..., 2:])

        blurred, high, low = over(torch.add) / 9, over(torch.maximum), over(torch.minimum)
    else:
        blurred = F.avg_pool2d(around, 3, stride=1)
        high, low = F.max_pool2d(around, 3, stride=1), -F.max_pool2d(-around, 3, stride=1)
    # Staying within what each pixel's neighbours span prevents bright halos.
    return torch.minimum(torch.maximum(x + (x - blurred) * amount, low), high)
