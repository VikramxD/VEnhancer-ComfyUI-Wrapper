"""Kandinsky VSR 2.0: two diffusion steps over spatial tiles, up to 121 frames at a time."""

from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

from .base import Upscaler, code_dir, is_small_gpu, link_files

TRAINED_FRAMES = 121  # five seconds at 24 fps
OVERLAP = 8  # frames cross-faded between two windows


def plan_windows(count: int, longest: int) -> tuple[int, int]:
    """How many equal windows cover ``count`` frames, and their length, which is always 8n+1."""
    if count <= longest:
        windows = 1
    else:
        windows = math.ceil((count - OVERLAP) / (longest - OVERLAP))
    needed = math.ceil((count + (windows - 1) * OVERLAP) / windows)
    return windows, 8 * math.ceil((needed - 1) / 8) + 1


def pick_scale(src: tuple[int, int], dst: tuple[int, int]) -> float:
    """The smallest factor the model offers that reaches the output size."""
    needed = max(dst[0] / src[0], dst[1] / src[1])
    return next((scale for scale in (2, 2.25) if needed <= scale * 1.01), 4)


class TakeTurns:
    """Keeps the networks in host memory and moves one to the GPU while its stage runs.

    Upstream's stages call this through its ``OffloadHandle`` interface. The authors measured
    such a handle at about half the speed and three quarters of the memory.
    """

    strategy = "module"

    def __init__(self, device: str):
        self._device, self._modules = device, {}

    def register(self, name, module):
        self._modules[name] = module.to("cpu")

    def release(self, *names):
        for name in names:
            if name in self._modules:
                self._modules[name].to("cpu")

    @contextmanager
    def use(self, *names, prefetch=None):
        try:
            for name in names:
                self._modules[name].to(self._device)
            yield
        finally:
            self.release(*names)


def keep_corners(tiling) -> None:
    """Stop upstream from darkening the frame corners. ``tiling`` is its ``tiling_utils`` module.

    Upstream divides the blended tiles by their summed weights, but never by less than 1e-6. The
    weights in a corner are far smaller than that. Scaling them all by one factor changes nothing
    else, because it cancels out in the division.
    """
    window = tiling.hanning_window_2d
    if getattr(window, "keeps_corners", False):
        return

    def scaled(h, w, device):
        weights = window(h, w, device)
        return weights / weights.min()

    scaled.keeps_corners = True
    tiling.hanning_window_2d = scaled


class KandinskyVSR(Upscaler):
    def load(self) -> None:
        self.check_weights()
        sys.path.insert(0, str(Path(code_dir("KANDINSKY", "/opt/kandinsky-sr")) / "src"))
        from kandinsky_sr.core.algo import tiling_utils
        from kandinsky_sr.pipeline.config import SRConfig
        from kandinsky_sr.pipeline.factory import load_sr_pipeline
        from kandinsky_sr.pipeline.warmup import warmup

        keep_corners(tiling_utils)
        # Upstream writes a file next to the VAE weights, and the weights folder can be read-only.
        self._folder = link_files({w.filename: self.weights / w.filename for w in self.spec.weights})
        config = SRConfig(checkpoint_path=self._folder.name, nabla="flex", device=self.device)
        offload = TakeTurns(self.device) if is_small_gpu(self.device) else None
        self._pipe = load_sr_pipeline(config, self.device, force=True, offload=offload)
        params = self._pipe.sr_params
        with self._pipe.offload.use("dit"):
            warmup(self._pipe.dit, tuple(params.scale_factor[params.visual_size[0]]), self.device)

    def process(self, frames, count, src, dst, options, emit):
        import numpy as np
        import torch
        import torch.nn.functional as F

        scale = pick_scale(src, dst)
        # The output is computed at ``scale`` and then resized. Shrink the input only when
        # that would be more pixels than the model is offered for.
        shrink = min(1.0, math.sqrt(self.spec.max_output_pixels / (scale * scale * src[0] * src[1])))
        size = round(src[1] * shrink), round(src[0] * shrink)
        windows, length = plan_windows(count, 57 if self.low_memory else TRAINED_FRAMES)

        context: list = []  # source frames shared with the previous window
        fading = None  # that window's rendering of them
        for index in range(windows):
            new = list(islice(frames, length - len(context)))
            window = context + new
            video = torch.from_numpy(np.stack(window + window[-1:] * (length - len(window)))).permute(0, 3, 1, 2)
            if shrink < 1:
                video = F.interpolate(video.float(), size, mode="bicubic", antialias=True)
                video = video.round_().clamp_(0, 255).to(torch.uint8)
            result = self._pipe(video=video, resolution_scale=scale, seed=options["seed"]).frames[0]
            if result.shape[1] != length:
                raise RuntimeError(f"Kandinsky VSR returned {result.shape[1]} frames for {length}")

            stop = len(window) if index == windows - 1 else length - OVERLAP
            for i in range(stop):
                frame = result[:, i].to(self.device).float().div_(255)
                if i < len(context):
                    weight = (i + 1) / (OVERLAP + 1)
                    before = fading[:, i].to(self.device).float().div_(255)
                    frame = before.lerp_(frame, weight)
                emit(frame[None])
            context, fading = window[-OVERLAP:], result[:, -OVERLAP:].clone()
