"""Where the faces are and how a restored face goes back: tracking and geometry, no model code."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

MAX_GAP = 5  # frames a face may go undetected and still be the same track
MIN_LENGTH = 6  # shorter tracks are mostly false detections
FADE = 6  # frames over which the effect comes in where a face appears mid-shot
CROP = 1.8  # crop side relative to the detected face
MIN_CROP = 64  # below this a restorer would have to invent the person
MAX_TRACKS = 12


@dataclass(frozen=True)
class Region:
    """A square crop in one frame. It may reach past the frame's edges."""

    x: int
    y: int
    side: int
    weight: float  # 0..1, how much of the restoration to apply


@dataclass
class Track:
    start: int
    regions: list[Region]

    @property
    def stop(self) -> int:
        return self.start + len(self.regions)


@dataclass
class _Open:
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)


def track_faces(
    detections: Sequence[Iterable[Sequence[float]]], cuts: Iterable[int], size: tuple[int, int]
) -> list[Track]:
    """Join per-frame ``(x, y, w, h)`` boxes into smooth tracks.

    ``cuts`` holds the first frame of each shot; no track continues across one.
    """
    count = len(detections)
    shots = sorted({0, count, *(c for c in cuts if 0 < c < count)})
    tracks = []
    for first, last in zip(shots, shots[1:], strict=False):
        for found in _link(detections, first, last):
            # A shot can be shorter than the minimum; then the face must be there throughout.
            if len(found.frames) >= min(MIN_LENGTH, last - first):
                track = _smooth(found, first, last, size)
                if track:
                    tracks.append(track)
    tracks.sort(key=lambda t: sum(r.side for r in t.regions), reverse=True)
    return tracks[:MAX_TRACKS]


def _link(detections, first: int, last: int) -> list[_Open]:
    active: list[_Open] = []
    finished: list[_Open] = []
    for index in range(first, last):
        boxes = [np.asarray(b[:4], float) for b in detections[index]]
        pairs = sorted(
            ((_iou(t.boxes[-1], b), i, j) for i, t in enumerate(active) for j, b in enumerate(boxes)), reverse=True
        )
        used_tracks, used_boxes = set(), set()
        for overlap, i, j in pairs:
            if overlap < 0.3:
                break
            if i in used_tracks or j in used_boxes:
                continue
            active[i].frames.append(index)
            active[i].boxes.append(boxes[j])
            used_tracks.add(i)
            used_boxes.add(j)
        active += [_Open([index], [b]) for j, b in enumerate(boxes) if j not in used_boxes]
        finished += [t for t in active if index - t.frames[-1] > MAX_GAP]
        active = [t for t in active if index - t.frames[-1] <= MAX_GAP]
    return finished + active


def _iou(a, b) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def _smooth(found: _Open, first: int, last: int, size: tuple[int, int]):
    boxes = np.stack(found.boxes)
    start, stop = found.frames[0], found.frames[-1] + 1
    index = np.arange(start, stop)

    def curve(values, sigma):
        return _local_fit(np.asarray(found.frames), values, index, sigma)

    side = curve(boxes[:, 2:].max(1), 6.0) * CROP
    if np.median(side) < MIN_CROP:
        return None
    x = curve(boxes[:, 0] + boxes[:, 2] / 2, 3.0) - side / 2
    y = curve(boxes[:, 1] + boxes[:, 3] / 2, 3.0) - side / 2
    weight = np.ones(len(index))
    if start > first:  # the face appears during the shot
        weight = np.minimum(weight, (index - start + 1) / FADE)
    if stop < last:
        weight = np.minimum(weight, (stop - index) / FADE)
    regions = []
    for left, top, length, strength in zip(x, y, side, weight, strict=True):
        length = max(2, int(round(length)))
        regions.append(Region(int(round(left)), int(round(top)), length, float(strength)))
    return Track(start, regions)


def _local_fit(at: np.ndarray, values: np.ndarray, index: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth ``values`` seen at frames ``at`` and read them at ``index``.

    Fits a line around each frame with Gaussian weights. Unlike a plain average it
    does not lag behind a moving face at the ends of a track, and it bridges gaps.
    """
    offset = at[None, :] - index[:, None]
    weight = np.exp(-0.5 * (offset / sigma) ** 2)
    s0, s1, s2 = weight.sum(1), (weight * offset).sum(1), (weight * offset**2).sum(1)
    t0, t1 = (weight * values).sum(1), (weight * offset * values).sum(1)
    spread = s0 * s2 - s1 * s1
    flat = spread < 1e-9 * s0 * s0  # a single detection has no slope
    return np.where(flat, t0 / s0, (s2 * t0 - s1 * t1) / np.where(flat, 1, spread))


def windows(length: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Cover ``length`` frames with windows of at most ``size`` that share at least ``overlap``."""
    if length <= size:
        return [(0, length)]
    starts = [*range(0, length - size, size - overlap), length - size]
    return [(s, s + size) for s in starts]


def crop(image, region: Region, size: int):
    """Cut a region out of ``[3, H, W]`` and resize it to ``size``. Outside the frame, edges repeat."""
    import torch.nn.functional as F

    height, width = image.shape[-2:]
    x0, y0, x1, y1 = _inside(region, width, height)
    part = image[None, :, y0:y1, x0:x1].float()
    pad = (x0 - region.x, region.x + region.side - x1, y0 - region.y, region.y + region.side - y1)
    if any(pad):
        part = F.pad(part, pad, mode="replicate")
    return F.interpolate(part, (size, size), mode="bicubic", antialias=True, align_corners=False)[0].clamp(0, 1)


def paste(image, original, region: Region, before, after, strength: float) -> None:
    """Blend what the model changed into ``image`` in place.

    Only the change (``after - before``) is resized and added to ``original``, so
    detail finer than the model's resolution survives in large faces. Its lowest
    frequencies are dropped, which keeps the scene's own colour and light.
    """
    import torch
    import torch.nn.functional as F

    height, width = image.shape[-2:]
    x0, y0, x1, y1 = _inside(region, width, height)
    change = (after.float() - before.float())[None]
    drift = F.interpolate(change, (8, 8), mode="area")
    change = change - F.interpolate(drift, change.shape[-2:], mode="bicubic", align_corners=False)
    change = F.interpolate(change, (region.side, region.side), mode="bicubic", antialias=True, align_corners=False)[0]
    window = (slice(y0 - region.y, y1 - region.y), slice(x0 - region.x, x1 - region.x))
    mask = _mask(region.side, image.device)[window] * (strength * region.weight)
    target = (original[:, y0:y1, x0:x1].float() + change[(slice(None), *window)]).clamp(0, 1)
    place = image[:, y0:y1, x0:x1]
    # A real cross-fade, so where two faces overlap the change is not applied twice.
    place.copy_(torch.lerp(place.float(), target, mask))


def _inside(region: Region, width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0 = min(max(region.x, 0), width - 1), min(max(region.y, 0), height - 1)
    return x0, y0, max(x0 + 1, min(region.x + region.side, width)), max(y0 + 1, min(region.y + region.side, height))


def _mask(side: int, device):
    """One in the middle, falling smoothly to zero at the crop's edge."""
    import torch

    line = (torch.arange(side, device=device) + 0.5) / side
    edge = (torch.minimum(line, 1 - line) / 0.18).clamp(0, 1)
    edge = edge * edge * (3 - 2 * edge)
    return edge[:, None] * edge[None, :]
