"""Real-ESRGAN, tiled and batched. Every tile has the same shape, so kernels are reused."""

from __future__ import annotations

from itertools import islice

from .base import Upscaler

TILE = 256
MARGIN = 16
BATCH = 16


class RealESRGAN(Upscaler):
    def load(self) -> None:
        self.check_weights()
        import torch
        from spandrel import ModelLoader

        descriptor = ModelLoader(device="cpu").load_from_file(self.weights / self.spec.weights[0].filename)
        self._factor = descriptor.scale
        self._dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._net = descriptor.model.eval().to(self.device, self._dtype, memory_format=torch.channels_last)
        self._batch = BATCH

    def process(self, frames, count, src, dst, options, emit):
        import torch

        if self.low_memory:
            self._batch = max(1, self._batch // 2)
        while batch := list(islice(frames, 2)):
            for frame in batch:
                x = torch.from_numpy(frame).to(self.device, non_blocking=True)
                x = x.permute(2, 0, 1)[None].to(self._dtype).div_(255)
                emit(upscale_tiled(self._net, x, self._factor, self._batch).float())


def upscale_tiled(net, x, factor: int, batch: int, tile: int = TILE, margin: int = MARGIN):
    """Upscale ``[1, 3, H, W]`` in fixed-size tiles whose margins are thrown away."""
    import torch
    import torch.nn.functional as F

    height, width = x.shape[-2:]
    rows, cols = -(-height // tile), -(-width // tile)
    padded = F.pad(x, (margin, cols * tile - width + margin, margin, rows * tile - height + margin), mode="replicate")
    size = tile + 2 * margin
    tiles = padded[0].unfold(1, size, tile).unfold(2, size, tile).permute(1, 2, 0, 3, 4).reshape(-1, 3, size, size)
    done = []
    for group in tiles.split(batch):
        y = net(group.contiguous(memory_format=torch.channels_last))
        edge = margin * factor
        done.append(y[..., edge:-edge, edge:-edge])
    side = tile * factor
    grid = torch.cat(done).reshape(rows, cols, 3, side, side).permute(2, 0, 3, 1, 4)
    return grid.reshape(1, 3, rows * side, cols * side)[..., : height * factor, : width * factor].clamp(0, 1)
