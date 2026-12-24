"""Runs one segment through one model, keeping the GPU fed.

Decode, inference, colour conversion, readback and encode overlap: ffmpeg decodes
ahead on its own thread, the GPU converts RGB to YUV and copies into pinned
memory asynchronously, and a drain thread feeds the encoder. RGB to YUV on the
GPU also removes swscale, which is slow for 4K 4:4:4, from the encode path.
"""

from __future__ import annotations

import logging
import queue
import shutil
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Optional

from . import media
from .backends import create
from .planner import Segment

log = logging.getLogger(__name__)


def tune_torch() -> None:
    import torch

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def rgb_to_yuv444(rgb):
    """``[N, 3, H, W]`` RGB in 0..1 to uint8 BT.709 limited-range planes of the same shape."""
    import torch

    r, g, b = rgb.float().clamp(0, 1).unbind(1)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    planes = torch.stack(
        (16 + 219 * luma, 128 + 224 * (b - luma) / 1.8556, 128 + 224 * (r - luma) / 1.5748), dim=1
    )
    return planes.round_().clamp_(0, 255).to(torch.uint8)


class Emitter:
    """Moves finished frames from the GPU to the encoder without stalling inference."""

    def __init__(self, sink: media.SegmentSink, size: tuple[int, int], device: str, depth: int = 6):
        import torch

        self._torch, self._sink, self._size, self._device = torch, sink, size, torch.device(device)
        self._cuda = self._device.type == "cuda"
        self._free: queue.Queue = queue.Queue()
        for _ in range(depth):
            self._free.put(torch.empty((3, size[1], size[0]), dtype=torch.uint8, pin_memory=self._cuda))
        self._ready: queue.Queue = queue.Queue()
        self._failure: Optional[Exception] = None
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def __call__(self, frames) -> None:
        torch, (width, height) = self._torch, self._size
        frames = frames.to(self._device, non_blocking=True)
        if tuple(frames.shape[-2:]) != (height, width):
            frames = torch.nn.functional.interpolate(
                frames.float(), (height, width), mode="bicubic", antialias=True, align_corners=False
            )
        for planes in rgb_to_yuv444(frames):
            if self._failure:
                raise self._failure
            buffer = self._free.get()  # waits when the encoder falls behind
            buffer.copy_(planes, non_blocking=True)
            event = None
            if self._cuda:
                event = torch.cuda.Event()
                event.record()
            self._ready.put((buffer, event))

    def _drain(self) -> None:
        while (item := self._ready.get()) is not None:
            buffer, event = item
            try:
                if event is not None:
                    event.synchronize()
                if self._failure is None:
                    # The encoder queue outlives this buffer's turn, hence the copy.
                    self._sink.write(buffer.numpy().copy())
            except Exception as error:  # re-raised on the inference thread
                self._failure = error
            finally:
                self._free.put(buffer)

    def close(self) -> None:
        self._ready.put(None)
        self._thread.join()

    def finish(self) -> None:
        self.close()
        if self._failure:
            raise self._failure


class Engine:
    """Holds one loaded model and runs segment tasks on it."""

    def __init__(self, weights_root: str | Path):
        self._weights_root = weights_root
        self._backend = None
        self._model: Optional[str] = None

    def load(self, model: str) -> None:
        if model == self._model:
            return
        tune_torch()
        self._backend = self._model = None
        self._collect()
        started = time.perf_counter()
        backend = create(model, self._weights_root)
        backend.load()
        self._backend, self._model = backend, model
        log.info("loaded %s in %.1fs", model, time.perf_counter() - started)

    def run(self, task: dict) -> dict:
        """Run one task from the pipeline and return timing figures. Safe to repeat."""
        segment = Segment(**task["segment"])
        folder, fps = Path(task["folder"]), Fraction(task["fps"])
        if media.segment_done(folder, segment):
            return {"index": segment.index, "frames": 0, "seconds": 0.0, "cached": True}
        started = time.perf_counter()
        # Work on local disk; only finished files reach the shared folder.
        with tempfile.TemporaryDirectory(prefix="segment-") as scratch:
            if task["model"] == "lanczos":
                media.resize_segment(
                    Path(task["source"]), Path(scratch), segment, fps, tuple(task["src"]), tuple(task["dst"])
                )
            else:
                self._run_model(task, segment, Path(scratch))
            folder.mkdir(parents=True, exist_ok=True)
            for file in sorted(Path(scratch).glob("*.mp4")):
                partial = folder / (file.name + ".part")
                shutil.copyfile(file, partial)
                partial.replace(folder / file.name)
        seconds = time.perf_counter() - started
        frames = segment.read_stop - segment.read_start
        log.info("%s segment %d: %d frames in %.1fs", task["model"], segment.index, frames, seconds)
        return {"index": segment.index, "frames": frames, "seconds": round(seconds, 3), "cached": False}

    def _run_model(self, task: dict, segment: Segment, scratch: Path) -> None:
        import torch

        self.load(task["model"])
        try:
            self._attempt(task, segment, scratch)
            return
        except torch.cuda.OutOfMemoryError:
            if self._backend.low_memory:
                raise
            log.warning("%s ran out of GPU memory; retrying in low-memory mode", task["model"])
        # Outside the except block, so the failed attempt's tensors are no longer referenced.
        self._backend.low_memory = True
        self._collect()
        self._attempt(task, segment, scratch)

    def _attempt(self, task: dict, segment: Segment, scratch: Path) -> None:
        import torch

        for leftover in scratch.iterdir():
            leftover.unlink()
        fps, src, dst = Fraction(task["fps"]), tuple(task["src"]), tuple(task["dst"])
        source, backend = Path(task["source"]), self._backend
        with media.SegmentSink(scratch, segment, *dst, fps) as sink:
            emitter = Emitter(sink, dst, backend.device)
            try:
                with torch.inference_mode():
                    if task["kind"] == "interpolate":
                        from .backends.rife import source_range

                        source_fps, total = Fraction(task["source_fps"]), task["source_frames"]
                        first, last = source_range(segment.start, segment.stop, total, source_fps, fps)
                        with media.FrameReader(source, source_fps, first, last - first, *src) as frames:
                            backend.interpolate(
                                frames, first=first, start=segment.start, stop=segment.stop, total=total,
                                src_fps=source_fps, dst_fps=fps, cuts=task["cuts"], size=src, emit=emitter,
                            )
                    elif task["kind"] == "faces":
                        first, count = segment.read_start, segment.read_stop - segment.read_start
                        backend.restore(
                            lambda size: media.FrameReader(source, fps, first, count, *src, size=size),
                            count=count, size=src, cuts=[c - first for c in task["cuts"]], options=task["options"],
                            emit=emitter,
                        )
                    else:
                        count = segment.read_stop - segment.read_start
                        with media.FrameReader(source, fps, segment.read_start, count, *src) as frames:
                            backend.process(iter(frames), count, src, dst, task["options"], emitter)
            except BaseException:
                emitter.close()
                raise
            emitter.finish()

    @staticmethod
    def _collect() -> None:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
