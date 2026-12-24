"""Time the kernels of the ComfyUI nodes on this machine, with random frames and no weights.

    COMFYUI_PATH=/path/to/ComfyUI python scripts/benchmark_kernels.py

Finishing runs on the GPU if there is one, and on the CPU with and without the Mojo kernel.
The attention of FlashVSR+ needs an NVIDIA GPU, and is timed with and without Triton.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from importlib import import_module, util
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "video_upscaling_nodes"


def load_nodes():
    comfyui = os.environ.get("COMFYUI_PATH")
    if not comfyui:
        sys.exit("Set COMFYUI_PATH to your ComfyUI folder.")
    sys.argv = sys.argv[:1]  # ComfyUI reads the command line too
    sys.path.insert(0, comfyui)
    import torch
    from comfy.cli_args import args

    args.cpu = not torch.cuda.is_available()
    spec = util.spec_from_file_location(PACKAGE, ROOT / "__init__.py")
    module = util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)


def measure(label: str, work, units: int, unit: str, repeats: int) -> None:
    import torch

    def once() -> float:
        started = time.perf_counter()
        work()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - started) / units * 1000

    once()  # warm-up: compiles kernels and fills caches
    times = sorted(once() for _ in range(repeats))
    print(f"  {label:<34}{times[len(times) // 2]:9.1f} ms per {unit}  (fastest {times[0]:.1f})", flush=True)


def finishing(height: int, frames: int, repeats: int) -> None:
    import comfy.model_management as mm
    import torch

    post, kernels = (import_module(f"{PACKAGE}.vsr.{name}") for name in ("post", "kernels"))
    width = height * 16 // 9
    images, source = torch.rand(frames, height, width, 3), torch.rand(frames, height // 2, width // 2, 3)

    def run():
        post.finish(images, source, match_color=1.0, sharpen=0.5, grain=0.2, seed=0)

    print(f"\nFinish Video Frames, {width}x{height}: colour matching, sharpening and grain")
    if torch.cuda.is_available():
        measure("GPU, PyTorch, with transfers", run, frames, "frame", repeats)
    with patch.object(mm, "get_torch_device", return_value=torch.device("cpu")):
        with patch.object(kernels, "library", return_value=None):
            measure("CPU, PyTorch", run, frames, "frame", repeats)
        if kernels.library() is None:
            print("  CPU, Mojo kernel: not available (pip install mojo; Linux, macOS or WSL)")
        else:
            measure("CPU, Mojo kernel", run, frames, "frame", repeats)


def attention(repeats: int) -> None:
    import torch

    print("\nFlashVSR+ attention, random blocks, a quarter of the key blocks in use")
    if not (torch.cuda.is_available() and torch.version.cuda):
        print("  skipped: needs an NVIDIA GPU")
        return
    sparse = import_module(f"{PACKAGE}.vsr.models.sparse_attention")
    shape = (1, 12, 256, 128, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    mask = torch.rand(1, 12, 256, 256, device="cuda") < 0.25
    measure("PyTorch", lambda: sparse.gathered_attention(q, k, v, mask), 1, "call", repeats)
    kernel = sparse._triton()
    if kernel is None:
        print("  Triton: not installed (on Windows: the triton-windows package)")
    else:
        measure("Triton", lambda: kernel(q, k, v, mask), 1, "call", repeats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heights", type=int, nargs="+", default=[1080, 2160])
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()
    load_nodes()
    import torch

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU"
    print(f"{platform.system()} {platform.machine()}, {torch.get_num_threads()} CPU threads, {gpu}, "
          f"PyTorch {torch.__version__}")
    with torch.inference_mode():
        for height in options.heights:
            finishing(height, options.frames, options.repeats)
        attention(options.repeats)


if __name__ == "__main__":
    main()
