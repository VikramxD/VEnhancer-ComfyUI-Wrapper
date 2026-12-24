"""What a model has to provide to appear in the picker."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import torch

from .. import frames as fr
from ..weights import ModelFile, ensure

log = logging.getLogger(__name__)


class Engine(ABC):
    """A loaded model. ``files`` are the paths of its variant's files, in order."""

    def __init__(self, files: list[str], options: dict[str, Any]):
        self.files, self.options = files, options

    @abstractmethod
    def upscale(self, frames: torch.Tensor, size: tuple[int, int], seed: int) -> torch.Tensor:
        """Turn ``[T, H, W, 3]`` in 0..1 into as many frames of ``size`` (width, height)."""

    def release(self) -> None:  # noqa: B027, most engines have nothing to do
        """Give back GPU memory that ComfyUI does not manage. Called after every run."""


@dataclass(frozen=True)
class ModelSpec:
    name: str  # shown in the picker and saved in workflows, so never rename one
    summary: str
    licence: str
    source: str
    engine: Callable[[list[str], dict[str, Any]], Engine]
    variants: Callable[[], dict[str, tuple[ModelFile, ...]]]  # choices of weights; the first is the default
    inputs: Callable[[], list] = list  # extra ComfyUI inputs, passed to the engine as options
    context: int = 0  # earlier frames a long video's next segment should see


class Upscaler:
    """The value on a VIDEO_UPSCALER wire. The model loads on first use."""

    def __init__(self, spec: ModelSpec, variant: str, options: dict[str, Any], download: bool):
        variants = spec.variants()
        if variant not in variants:
            raise ValueError(f"{spec.name} has no variant {variant!r}; choose one of {', '.join(variants)}")
        self.spec, self.variant = spec, variant
        self._options = {**options, "variant": variant, "download_missing": download}
        self._files = ensure(variants[variant], download)
        self._engine: Engine | None = None

    @contextmanager
    def session(self) -> Iterator[Callable[[torch.Tensor, tuple[int, int], int], torch.Tensor]]:
        """Yields the upscaling function; between calls the model may stay on the GPU."""
        if self._engine is None:
            self._engine = self.spec.engine(self._files, self._options)
        try:
            yield self._run
        finally:
            self._engine.release()

    def _run(self, frames: torch.Tensor, size: tuple[int, int], seed: int) -> torch.Tensor:
        frames = fr.rgb(frames)
        log.info(
            "%s (%s): %d frames, %dx%d to %dx%d",
            self.spec.name, self.variant, len(frames), frames.shape[2], frames.shape[1], *size,
        )
        out = self._engine.upscale(frames, size, seed)
        if tuple(out.shape) != (len(frames), size[1], size[0], 3):
            raise RuntimeError(f"{self.spec.name} returned {tuple(out.shape)} for {len(frames)} frames of {size}")
        return out
