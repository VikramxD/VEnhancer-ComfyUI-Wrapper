"""Shows models of the serving API (serving/videoserve) in the picker.

Every upscaler in its registry appears here by itself, except those that the modules
beside this one already run through ComfyUI. Their upstream code is not included: an
adapter's error message names the environment variable that points to a checkout.
"""

from __future__ import annotations

import gc
import logging

import comfy.model_management as mm
import comfy.utils
import folder_paths
import torch

from .. import frames as fr
from .base import Engine, ModelSpec

log = logging.getLogger(__name__)
FOLDER = "videoserve"
RUN_BY_COMFYUI = {"flashvsr-plus", "relayvsr", "seedvr2-3b", "seedvr2-7b", "realesrgan", "lanczos"}


def registry():
    from ...serving.videoserve import registry as module

    return module


def weights_root() -> str:
    """The folder that holds one subfolder of weights per model."""
    if FOLDER not in folder_paths.folder_names_and_paths:
        import os

        folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))
    return folder_paths.get_folder_paths(FOLDER)[0]


def fetch(key: str, download: bool) -> None:
    source, root = registry(), weights_root()
    missing = source.missing_weights(root, key)
    if not missing:
        return
    if not download:
        lines = [f"- https://huggingface.co/{w.repo}/resolve/main/{w.filename} goes to {root}/{key}/{w.filename}"
                 for w in missing]
        raise FileNotFoundError("Model files are missing. Turn on download_missing, or place them yourself:\n"
                                + "\n".join(lines))
    log.info("Downloading the weights of %s to %s/%s", key, root, key)
    source.download_weights(root, key)


def load(key: str):
    """A backend on the GPU. These manage their own memory, so ComfyUI's models leave first."""
    from ...serving.videoserve.backends import create

    mm.unload_all_models()
    mm.soft_empty_cache()
    backend = create(key, weights_root())
    backend.device = str(mm.get_torch_device())
    backend.load()
    return backend


def to_bytes(frame: torch.Tensor):
    return (frame.float() * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


class Collector:
    """Receives a backend's frames, resizing them where the model has a fixed factor."""

    def __init__(self, count: int, size: tuple[int, int]):
        self.out, self.done, self._size = fr.empty(count, size), 0, size
        self._progress = comfy.utils.ProgressBar(count)

    def __call__(self, frames: torch.Tensor) -> None:
        mm.throw_exception_if_processing_interrupted()
        if tuple(frames.shape[-2:]) != (self._size[1], self._size[0]):
            frames = torch.nn.functional.interpolate(
                frames.float(), (self._size[1], self._size[0]), mode="bicubic", antialias=True, align_corners=False
            )
        fr.store(self.out, slice(self.done, self.done + len(frames)), frames)
        self.done += len(frames)
        self._progress.update_absolute(self.done)

    def result(self) -> torch.Tensor:
        if self.done != len(self.out):
            raise RuntimeError(f"the model returned {self.done} frames for {len(self.out)}")
        return self.out


def with_retry(backend, attempt):
    """Run ``attempt``, once more in the backend's low-memory mode if the GPU runs out."""
    try:
        return attempt()
    except Exception as error:
        mm.raise_non_oom(error)
        if backend.low_memory:
            raise
        log.warning("Out of GPU memory; trying again in low-memory mode")
    backend.low_memory = True
    gc.collect()
    mm.soft_empty_cache()
    return attempt()


class Served(Engine):
    def __init__(self, files, options, key: str):
        super().__init__(files, options)
        self._key, self._backend = key, None
        fetch(key, options["download_missing"])

    def upscale(self, frames, size, seed):
        if self._backend is None:
            self._backend = load(self._key)
        source = (frames.shape[2], frames.shape[1])

        def attempt():
            collector = Collector(len(frames), size)
            pixels = (to_bytes(frame) for frame in frames)
            self._backend.process(pixels, len(frames), source, size, {"seed": seed}, collector)
            return collector.result()

        return with_retry(self._backend, attempt)

    def release(self):
        self._backend = None
        gc.collect()
        mm.soft_empty_cache()


def _spec(entry, smaller=()) -> ModelSpec:
    """One picker entry for a model and the versions of it that have smaller weights."""
    keys = {"default": entry.key, **{e.variant: e.key for e in smaller}}
    return ModelSpec(
        name=entry.title, summary=entry.good_for, licence=entry.licence, source=entry.source,
        engine=lambda files, options: Served(files, options, keys[options["variant"]]),
        variants=lambda: dict.fromkeys(keys, ()), context=entry.warmup,
    )


def _specs() -> list[ModelSpec]:
    models = registry().MODELS.values()
    return [
        _spec(entry, [e for e in models if e.variant_of == entry.key])
        for entry in models if entry.kind == "upscale" and not entry.variant_of and entry.key not in RUN_BY_COMFYUI
    ]


SPECS = _specs()
