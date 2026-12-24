"""Run the same pipeline on this machine: ``videoserve input.mp4 output.mp4``."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
from pathlib import Path

from . import media
from .engine import Engine
from .pipeline import Host, Limits, run_job
from .registry import MODELS, download_weights
from .schemas import JobRequest

DEFAULT_LIMITS = Limits()


def main(argv=None) -> None:
    upscalers = [k for k, m in MODELS.items() if m.kind == "upscale"]
    parser = argparse.ArgumentParser(prog="videoserve", description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="The extension is set by the codec")
    parser.add_argument("--model", choices=upscalers, default="flashvsr-plus")
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--fps", type=float, help="Interpolate to this frame rate")
    parser.add_argument("--faces", action="store_true", help="Restore faces with VividFace after upscaling")
    parser.add_argument("--request", type=Path, help="A JSON job request (its source is ignored) instead of the options above")
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("VIDEOSERVE_WEIGHTS", "weights")))
    parser.add_argument("--download", action="store_true", help="Fetch missing weights first")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    source = {"url": "https://local.invalid/"}  # the request needs one; args.input is what gets read
    if args.request:
        import json

        request = JobRequest.model_validate({**json.loads(args.request.read_text()), "source": source})
        if request.finish.lut_upload_id:
            parser.error("LUT uploads need the API")
    else:
        request = JobRequest.model_validate({
            "source": source, "upscale": {"model": args.model, "scale": args.scale},
            "faces": {} if args.faces else None,
            "interpolate": {"fps": args.fps} if args.fps else None,
        })
    if args.download:
        wanted = [request.upscale.model] if request.upscale else []
        for model in [*wanted, *(["vividface"] if request.faces else []), *(["rife"] if request.interpolate else [])]:
            download_weights(args.weights, model)

    with tempfile.TemporaryDirectory(prefix="videoserve-") as work:
        result = run_local(request, args.input, Path(work), args.weights)
        target = args.output.with_suffix(f".{media.extension(request.output)}")
        shutil.copyfile(Path(work) / "shared" / result["file"], target)
    print(f"{target}: {result['width']}x{result['height']}, {result['frames']} frames at {result['fps']} fps")


def run_local(request: JobRequest, source: Path, work: Path, weights: Path, *, lut=None, limits: Limits = DEFAULT_LIMITS) -> dict:
    """Run a job in this process, one segment after another."""
    shared, scratch = work / "shared", work / "scratch"
    shared.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(exist_ok=True)
    engine = Engine(weights)

    def report(stage: str, progress: float) -> None:
        logging.getLogger(__name__).info("%3.0f%% %s", progress * 100, stage)

    host = Host(shared, scratch, lambda _pool, tasks: map(engine.run, tasks), report, limits=limits)
    return run_job(request, source, host, lut=lut)


if __name__ == "__main__":
    main()
