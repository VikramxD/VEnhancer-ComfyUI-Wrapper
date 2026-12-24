"""Optional compiled kernels for work that runs on the CPU. Without them, PyTorch does it.

The source is Mojo. It is compiled once, on first use, if the ``mojo`` package is installed.
The result depends on nothing but the CPU it was built for, so it is loaded with ctypes and
runs on Python threads: ctypes releases the interpreter lock for the length of a call.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)
SOURCE = Path(__file__).with_name("finish.mojo")
BUILD = Path(__file__).with_name("build")
SETTING = "VSR_KERNELS"  # "0" turns the kernels off


def _compiler() -> str | None:
    # ComfyUI is often started without activating its environment, so PATH may lack it.
    return shutil.which("mojo", path=str(Path(sys.executable).parent)) or shutil.which("mojo")


def _cpu() -> str:
    """Tells CPUs apart, because the kernels use every instruction of the one they are built on."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(line for line in lines if line.lower().startswith(("flags", "features")))
    except (OSError, StopIteration):
        return f"{platform.machine()} {platform.processor()}"


def _build(compiler: str) -> Path:
    key = hashlib.sha256(SOURCE.read_bytes() + _cpu().encode()).hexdigest()[:16]
    target = BUILD / f"finish-{platform.system().lower()}-{key}.so"
    if target.is_file():
        return target
    BUILD.mkdir(exist_ok=True)
    partial = target.with_suffix(f".{os.getpid()}")
    try:
        done = subprocess.run(
            [compiler, "build", str(SOURCE), "--emit", "shared-lib", "-o", str(partial)],
            # The compiler otherwise reports each run to Modular.
            env={**os.environ, "MODULAR_TELEMETRY_ENABLED": "0"},
            capture_output=True, text=True, errors="replace", timeout=300,
        )
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL | None:
    """The compiled kernels, or None where they are off, not installed or do not build."""
    if os.environ.get(SETTING) == "0":
        return None
    compiler = _compiler()
    if compiler is None:
        return None
    try:
        found = ctypes.CDLL(str(_build(compiler)))
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        log.warning("The Mojo kernels could not be built; PyTorch is used instead. %s", error)
        return None
    pointer, size, real = ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_float
    found.vsr_area_mean.argtypes = [pointer, size, size, pointer, size, size, size, size]
    found.vsr_finish_rows.argtypes = [pointer] * 5 + [size] * 3 + [real] * 2 + [size] * 2
    found.vsr_area_mean.restype = found.vsr_finish_rows.restype = None
    return found


@lru_cache(maxsize=1)
def _pool(threads: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(threads, thread_name_prefix="vsr-kernel")


def _spread(rows: int, work) -> None:
    """Call ``work(first, last)`` on ranges that cover ``rows``, on as many threads as PyTorch uses."""
    threads = torch.get_num_threads()
    step = max(1, -(-rows // (threads * 4)))  # more ranges than threads evens out busy cores
    starts = range(0, rows, step)
    list(_pool(threads).map(lambda first: work(first, min(first + step, rows)), starts))


def _floats(x: torch.Tensor) -> torch.Tensor:
    return x.to("cpu", torch.float32).contiguous()


def area_mean(image: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """``[H, W, 3]`` averaged over a ``(rows, columns)`` grid, like ``interpolate(mode="area")``."""
    image, out = _floats(image), torch.empty((*grid, 3))
    kernel = library().vsr_area_mean
    _spread(grid[0], lambda first, last: kernel(
        image.data_ptr(), *image.shape[:2], out.data_ptr(), *grid, first, last))
    return out


def finish(image: torch.Tensor, *, drift: torch.Tensor | None, sharpen: float, noise: torch.Tensor | None,
           grain: float) -> torch.Tensor:
    """Finish one ``[H, W, 3]`` frame.

    ``drift`` is a coarse ``[rows, columns, 3]`` colour change that is enlarged and added first.
    ``noise`` is ``[H, W]``; ``grain`` is how strongly it shows in the middle tones.
    """
    image = _floats(image)
    height, width = image.shape[:2]
    out, rows = torch.empty_like(image), 0
    if drift is not None:
        # Only the width is enlarged here. The kernel does the height, one row at a time.
        rows = drift.shape[0]
        wide = F.interpolate(drift.movedim(-1, 0)[None], (rows, width), mode="bicubic", align_corners=False)
        drift = _floats(wide[0].movedim(0, -1))
    noise = _floats(noise) if noise is not None and grain else None
    kernel = library().vsr_finish_rows

    def work(first: int, last: int) -> None:
        scratch = torch.empty(6 * (width + 2) * 3, dtype=torch.float32)
        kernel(
            image.data_ptr(), out.data_ptr(), drift.data_ptr() if rows else None,
            None if noise is None else noise.data_ptr(), scratch.data_ptr(),
            height, width, rows, sharpen, 0.0 if noise is None else grain, first, last,
        )

    _spread(height, work)
    return out
