"""SeedVR2 through the four-phase pipeline of ComfyUI-SeedVR2_VideoUpscaler.

``_process_frames_core`` is the function behind that project's own command line
and node. It is private, so the checkout is pinned to a commit.
"""

from __future__ import annotations

import sys
from itertools import islice

from .base import Upscaler, code_dir, is_small_gpu

OVERLAP = 3


def batch_frames(pixels: int, low_memory: bool) -> int:
    """Frames denoised together, always 4n+1. More gives steadier video and needs more memory.

    These are starting points for a 48 GB card, not measured limits. Small cards use the low-memory sizes.
    """
    frames = 45 if pixels <= 1280 * 720 else 21 if pixels <= 1920 * 1088 else 13
    return max(5, (frames // 2 - 1) // 4 * 4 + 1) if low_memory else frames


class SeedVR2(Upscaler):
    def load(self) -> None:
        self.check_weights()
        sys.path.insert(0, code_dir("SEEDVR2", "/opt/seedvr2"))
        argv, sys.argv = sys.argv, ["inference_cli.py", "unused.mp4"]
        try:
            import inference_cli as cli

            self._args = cli.parse_arguments()  # upstream's own defaults
        finally:
            sys.argv = argv
        self._cli = cli
        self._cache: dict = {}
        self._args.dit_model = self.spec.weights[0].filename
        self._args.model_dir = str(self.weights)
        # Caching needs an "offload" device. Naming the GPU itself keeps the models
        # resident, where the default would copy them to host memory after each batch.
        # A small card needs that room for the frames.
        self._args.cache_dit = self._args.cache_vae = True
        self._small = is_small_gpu(self.device)
        self._args.dit_offload_device = self._args.vae_offload_device = "cpu" if self._small else "0"
        self._args.uniform_batch_size = True
        # Decoding 21 frames of 1080p in one piece ran out of memory on an L40S, so it always goes in tiles.
        self._args.vae_encode_tiled = self._args.vae_decode_tiled = True
        self._args.temporal_overlap = OVERLAP

    def process(self, frames, count, src, dst, options, emit):
        import numpy as np
        import torch

        batch = batch_frames(dst[0] * dst[1], self.low_memory or self._small)
        args = self._args
        args.batch_size, args.seed, args.resolution = batch, options["seed"], min(dst)

        step = batch - OVERLAP
        chunk = batch + step * 2  # three overlapping batches per call bounds host memory
        context: list = []
        while new := list(islice(frames, chunk - len(context))):
            window = context + new
            video = torch.from_numpy(np.stack(window)).to(torch.float16).div_(255)
            result = self._cli._process_frames_core(video, args, "0", self._cli.debug, self._cache)
            if result.shape[0] < len(window):
                raise RuntimeError(f"SeedVR2 returned {result.shape[0]} frames for {len(window)}")
            result = result[len(context):len(window), ..., :3].permute(0, 3, 1, 2)
            for frame in result:
                emit(frame[None])
            context = new[-OVERLAP:]
