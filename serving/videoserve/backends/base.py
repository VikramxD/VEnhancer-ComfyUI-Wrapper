"""The interface between the engine and a model."""

from __future__ import annotations

import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from ..registry import MODELS, missing_weights, weights_dir


class Upscaler(ABC):
    """One loaded model. Not thread-safe: a GPU container runs one segment at a time."""

    def __init__(self, model: str, weights_root: str | Path):
        self.spec = MODELS[model]
        self.weights = weights_dir(weights_root, model)
        self._root = weights_root
        self.device = os.environ.get("VIDEOSERVE_DEVICE", "cuda:0")
        self.low_memory = False  # the engine sets this after an out-of-memory error

    def check_weights(self) -> None:
        missing = missing_weights(self._root, self.spec.key)
        if missing:
            names = ", ".join(w.filename for w in missing)
            raise RuntimeError(f"weights for {self.spec.key} are missing ({names}); run the download step first")

    @abstractmethod
    def load(self) -> None:
        """Import the model code and move the weights to the device."""

    @abstractmethod
    def process(
        self, frames: Iterator[np.ndarray], count: int, src: tuple[int, int], dst: tuple[int, int],
        options: dict, emit: Callable,
    ) -> None:
        """Consume ``count`` uint8 ``[H, W, 3]`` frames and emit as many, in order.

        ``emit`` takes a float tensor ``[N, 3, H, W]`` in 0..1 on any device. It
        resizes to ``dst`` when needed, so a fixed-factor model can emit its native size.
        """


SMALL_GPU_BYTES = 30 * 1024**3


def is_small_gpu(device: str) -> bool:
    """Whether the models of a pipeline should take turns on this GPU: true for 24 GB cards and below."""
    import torch

    if not device.startswith("cuda"):
        return False
    return torch.cuda.get_device_properties(device).total_memory < SMALL_GPU_BYTES


def code_dir(name: str, default: str) -> str:
    """Where the pinned upstream checkout lives; set VIDEOSERVE_<NAME>_DIR to override."""
    path = os.environ.get(f"VIDEOSERVE_{name}_DIR", default)
    if not Path(path).is_dir():
        raise RuntimeError(f"model code for {name} not found at {path}; set VIDEOSERVE_{name}_DIR to its checkout")
    return path


def link_files(files: dict[str, Path]) -> tempfile.TemporaryDirectory:
    """A writable folder of links, for model code that wants everything in one place. Keep the result alive."""
    folder = tempfile.TemporaryDirectory(prefix="videoserve-")
    for name, target in files.items():
        link = Path(folder.name) / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path(target).resolve())
    return folder
