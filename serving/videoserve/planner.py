"""Geometry and segment planning. Pure arithmetic: no I/O, no torch."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Optional, Sequence


class PlanError(ValueError):
    """The request cannot be done as asked. The message is shown to the caller."""


def even(value: float) -> int:
    return max(2, int(round(value / 2)) * 2)


def output_size(
    width: int, height: int, *, scale: Optional[float], out_height: Optional[int],
    max_pixels: int, max_scale: float, model: str,
) -> tuple[int, int]:
    """Output size with the source aspect ratio. Raises rather than quietly shrinking the result."""
    factor = scale if scale is not None else out_height / height
    if factor > max_scale + 1e-6:
        raise PlanError(f"{model} upscales at most {max_scale:g}x; {height}p to {out_height}p is {factor:.2f}x")
    if factor < 1:
        raise PlanError(f"output height {out_height} is below the source height {height}")
    size = even(width * factor), even(height * factor)
    if size[0] * size[1] > max_pixels:
        fit = math.sqrt(max_pixels / (width * height))
        raise PlanError(
            f"{size[0]}x{size[1]} is above the {max_pixels / 1e6:.1f} megapixel limit of {model}; "
            f"the largest scale for this source is {math.floor(fit * 100) / 100:g}"
        )
    return size


@dataclass(frozen=True)
class Segment:
    """A run of output frames for one GPU call.

    The worker reads ``[read_start, read_stop)`` and discards everything before
    ``start``. When a boundary falls inside a shot, both neighbours render the
    ``blend`` frames after it and the stitcher cross-fades them.
    """

    index: int
    start: int
    stop: int
    read_start: int
    read_stop: int
    head: int  # frames at the start that are cross-faded with the previous segment
    tail: int  # extra frames after ``stop`` that the next segment also renders

    def to_dict(self) -> dict:
        return asdict(self)


def plan_segments(
    frames: int, *, target: int, cuts: Sequence[int] = (), warmup: int = 0, blend: int = 0
) -> list[Segment]:
    """Split a clip so it can be processed in parallel.

    Boundaries prefer shot cuts, where no context or cross-fade is needed. A
    shot longer than 1.25x the target is split with context and a cross-fade.
    """
    if frames < 1:
        raise PlanError("the video has no frames")
    shortest = max(target // 2, warmup + 2 * blend, 1)
    target = max(target, shortest)
    longest = target + target // 4
    cuts = sorted({c for c in cuts if 0 < c < frames})
    bounds: list[tuple[int, bool]] = [(0, True)]
    position = 0
    while frames - position > longest:
        low, high = position + shortest, min(position + longest, frames - shortest)
        inside = cuts[bisect_left(cuts, low):bisect_left(cuts, high + 1)]
        if inside:
            position = min(inside, key=lambda c: abs(c - (position + target)))
            bounds.append((position, True))
        else:
            position = min(position + target, frames - shortest)
            bounds.append((position, False))
    bounds.append((frames, True))

    segments = []
    for index, ((start, clean_start), (stop, clean_stop)) in enumerate(zip(bounds, bounds[1:], strict=False)):
        head = 0 if clean_start else blend
        tail = 0 if clean_stop else blend
        read_start = start if clean_start else max(0, start - warmup)
        segments.append(Segment(index, start, stop, read_start, stop + tail, head, tail))
    return segments


def interpolated_frame_count(frames: int, src: Fraction, dst: Fraction) -> int:
    return max(1, round(frames * dst / src))


def source_position(index: int, frames: int, src: Fraction, dst: Fraction) -> tuple[int, float]:
    """Map an output frame to (source frame, fraction towards the next one)."""
    position = index * src / dst
    base = position.numerator // position.denominator
    if base >= frames - 1:
        return frames - 1, 0.0
    return base, float(position - base)


def parse_fps(value: float) -> Fraction:
    """23.976, 29.97 and friends become exact NTSC rates."""
    for nominal in (24, 30, 48, 60, 120, 240):
        ntsc = Fraction(nominal * 1000, 1001)
        if abs(value - float(ntsc)) < 0.006:
            return ntsc
    return Fraction(value).limit_denominator(1001)
