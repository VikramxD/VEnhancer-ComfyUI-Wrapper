"""Operations on ``[T, H, W, 3]`` frame tensors that every model and node shares."""

from __future__ import annotations

from typing import Iterator

import comfy.model_management as mm
import torch
import torch.nn.functional as F

BATCH = 4  # frames on the GPU at a time


def rgb(frames: torch.Tensor) -> torch.Tensor:
    if frames.ndim != 4 or frames.shape[0] < 1:
        raise ValueError(f"expected frames shaped [T, H, W, C], got {tuple(frames.shape)}")
    return frames[..., :3] if frames.shape[-1] >= 3 else frames[..., :1].expand(-1, -1, -1, 3)


def empty(count: int, size: tuple[int, int]) -> torch.Tensor:
    """Room for ``count`` frames of ``(width, height)`` where ComfyUI keeps images."""
    return torch.empty((count, size[1], size[0], 3), dtype=mm.intermediate_dtype(), device=mm.intermediate_device())


def batches(frames: torch.Tensor, size: int = BATCH) -> Iterator[tuple[slice, torch.Tensor]]:
    """``(where, [N, 3, H, W])`` pairs on the compute device, checking for a cancelled run."""
    device = mm.get_torch_device()
    for start in range(0, len(frames), size):
        mm.throw_exception_if_processing_interrupted()
        where = slice(start, min(start + size, len(frames)))
        yield where, frames[where].to(device).float().movedim(-1, 1)


def store(out: torch.Tensor, where: slice, value: torch.Tensor) -> None:
    out[where] = value.clamp(0, 1).movedim(1, -1).to(out)


def resize(frames: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    width, height = size
    if tuple(frames.shape[1:3]) == (height, width):
        return frames
    out = empty(len(frames), size)
    for where, x in batches(frames):
        store(out, where, F.interpolate(x, (height, width), mode="bicubic", antialias=True, align_corners=False))
    return out


def target_size(width: int, height: int, size: dict) -> tuple[int, int]:
    """The output size for the ``size`` input of a node. Always even, as video codecs need."""
    if size["size"] == "scale by":
        factor = size["factor"]
    else:
        factor = size["pixels"] / min(width, height)
    return max(16, round(width * factor / 2) * 2), max(16, round(height * factor / 2) * 2)


def crossfade(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """Blend two versions of the same frames, from the first to the second."""
    count = len(before)
    weight = (torch.arange(1, count + 1, device=before.device) / (count + 1)).to(before.dtype)
    return torch.lerp(before, after, weight.view(-1, 1, 1, 1))
