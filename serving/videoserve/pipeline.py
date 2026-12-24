"""One job from upload to deliverable, independent of where the segments run.

Every step writes its result under a final name only when complete and is
skipped if that file exists, so a preempted job resumes instead of paying for
the same GPU time twice.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import media
from .planner import PlanError, interpolated_frame_count, output_size, parse_fps, plan_segments
from .registry import MODELS
from .schemas import JobRequest

SEGMENT_SECONDS = 8.0
MAX_SEGMENT_FRAMES = 240
INTERPOLATE_SEGMENT_FRAMES = 480


@dataclass(frozen=True)
class Limits:
    max_seconds: float = 1800.0
    max_output_frames: int = 200_000


@dataclass
class Host:
    """What the pipeline needs from its surroundings."""

    shared: Path  # visible to every worker
    scratch: Path  # fast, private to this process
    execute: Callable[[str, list[dict]], Iterable[dict]]  # run tasks on a pool, yield results in any order
    report: Callable[[str, float], None]  # (stage, overall progress 0..1); may raise to stop the job
    publish: Callable[[], None] = lambda: None  # make files written to ``shared`` visible to workers
    refresh: Callable[[], None] = lambda: None  # see files that workers wrote to ``shared``
    limits: Limits = Limits()


def run_job(request: JobRequest, source: Path, host: Host, *, lut: Optional[Path] = None) -> dict:
    """Run the job and return its result. The deliverable is ``shared/<result['file']>``."""
    deliverable = host.shared / f"output.{media.extension(request.output)}"
    summary = host.shared / "result.json"
    if deliverable.is_file() and summary.is_file():
        return json.loads(summary.read_text())

    host.report("preparing", 0.0)
    info = media.probe(source)
    _check_length(info, host.limits)
    plan = _prepare(request, source, info, host)
    video, fps = host.shared / "prepared.mp4", Fraction(plan["fps"])
    frames, size, cuts = plan["frames"], (plan["width"], plan["height"]), plan["cuts"]

    target = _target_size(request, size)
    out_fps = _target_fps(request, fps)
    out_frames = interpolated_frame_count(frames, fps, out_fps) if out_fps != fps else frames
    if out_frames > host.limits.max_output_frames:
        raise PlanError(f"the output would have {out_frames} frames; the limit is {host.limits.max_output_frames}")

    stages = sum([request.upscale is not None, request.faces is not None, out_fps != fps])
    spans = iter([(0.1 + 0.75 * i / stages, 0.1 + 0.75 * (i + 1) / stages) for i in range(stages)])
    if request.upscale:
        spec = MODELS[request.upscale.model]
        length = min(MAX_SEGMENT_FRAMES, max(48, round(SEGMENT_SECONDS * fps)))
        segments = plan_segments(frames, target=length, cuts=cuts, warmup=spec.warmup, blend=spec.blend)
        options = {"seed": request.upscale.seed, "motion": request.upscale.motion}
        tasks = [
            dict(kind="upscale", model=spec.key, source=str(video), folder=str(host.shared / "upscale"),
                 segment=s.to_dict(), fps=str(fps), src=size, dst=target, options=options)
            for s in segments
        ]
        video = _fan_out(host, "upscaling", spec.worker, tasks, segments, target, fps, *next(spans))
        size = target

    if request.faces:
        if not video.is_relative_to(host.shared):
            video = _share(video, host)
        spec = MODELS["vividface"]
        length = min(MAX_SEGMENT_FRAMES, max(48, round(SEGMENT_SECONDS * fps)))
        segments = plan_segments(frames, target=length, cuts=cuts, warmup=spec.warmup, blend=spec.blend)
        tasks = [
            dict(kind="faces", model=spec.key, source=str(video), folder=str(host.shared / "faces"),
                 segment=s.to_dict(), fps=str(fps), src=size, dst=size, cuts=cuts,
                 options={"strength": request.faces.strength})
            for s in segments
        ]
        video = _fan_out(host, "restoring faces", spec.worker, tasks, segments, size, fps, *next(spans))

    if out_fps != fps:
        if not video.is_relative_to(host.shared):
            video = _share(video, host)
        segments = plan_segments(out_frames, target=INTERPOLATE_SEGMENT_FRAMES)
        tasks = [
            dict(kind="interpolate", model="rife", source=str(video), folder=str(host.shared / "interpolate"),
                 segment=s.to_dict(), fps=str(out_fps), src=size, dst=size, source_fps=str(fps),
                 source_frames=frames, cuts=cuts)
            for s in segments
        ]
        video = _fan_out(host, "interpolating", MODELS["rife"].worker, tasks, segments, size, out_fps,
                         *next(spans))

    host.report("finishing", 0.88)
    if lut:
        lut = Path(shutil.copyfile(lut, host.scratch / "grade.cube"))
    final = host.scratch / deliverable.name
    media.finish(video, source, final, frames=out_frames, fps=out_fps, info=info,
                 options=request.finish, output=request.output, lut=lut)
    _place(final, deliverable)
    result = {
        "file": deliverable.name, "bytes": deliverable.stat().st_size, "width": size[0], "height": size[1],
        "fps": round(float(out_fps), 3), "frames": out_frames, "seconds": round(float(out_frames / out_fps), 3),
        "codec": request.output.codec,
    }
    summary.write_text(json.dumps(result))
    host.publish()
    return result


def _check_length(info: media.Info, limits: Limits) -> None:
    if info.duration > limits.max_seconds:
        raise PlanError(f"the video is {info.duration:.0f}s long; the limit is {limits.max_seconds:.0f}s")


def _prepare(request: JobRequest, source: Path, info: media.Info, host: Host) -> dict:
    saved = host.shared / "plan.json"
    if saved.is_file():
        return json.loads(saved.read_text())
    local = host.scratch / "prepared.mp4"
    media.prepare(source, local, info, request.prepare)
    frames, width, height = media.count_frames(local)
    # The container's duration can be missing or wrong, so check again on what was decoded.
    if frames / info.fps > host.limits.max_seconds + 1:
        raise PlanError(f"the video is longer than the {host.limits.max_seconds:.0f}s limit")
    _target_size(request, (width, height))  # fail before shot detection and any upload
    plan = {
        "fps": str(info.fps), "frames": frames, "width": width, "height": height,
        "cuts": media.detect_cuts(local, info.fps),
    }
    host.shared.mkdir(parents=True, exist_ok=True)
    _place(local, host.shared / "prepared.mp4")
    saved.write_text(json.dumps(plan))
    host.publish()
    return plan


def _target_size(request: JobRequest, size: tuple[int, int]) -> tuple[int, int]:
    if not request.upscale:
        return size
    spec = MODELS[request.upscale.model]
    return output_size(*size, scale=request.upscale.scale, out_height=request.upscale.height,
                       max_pixels=spec.max_output_pixels, max_scale=spec.max_scale, model=spec.title)


def _target_fps(request: JobRequest, fps: Fraction) -> Fraction:
    if not request.interpolate:
        return fps
    wanted = fps * request.interpolate.factor if request.interpolate.factor else parse_fps(request.interpolate.fps)
    if wanted < fps:
        raise PlanError(f"interpolate.fps must be at least the source rate of {float(fps):.3f}")
    if wanted > 240:
        raise PlanError(f"{float(wanted):.0f} fps is above the limit of 240")
    return wanted


def _fan_out(host: Host, stage: str, pool: str, tasks: list[dict], segments, size, fps,
             begin: float, end: float) -> Path:
    joined = host.scratch / f"{stage.replace(' ', '-')}.mp4"
    host.report(stage, begin)
    for done, _ in enumerate(host.execute(pool, tasks), start=1):
        host.report(stage, begin + (end - begin) * done / len(tasks))
    host.refresh()
    media.stitch(Path(tasks[0]["folder"]), segments, size, fps, joined)
    return joined


def _share(video: Path, host: Host) -> Path:
    target = host.shared / video.name
    _place(video, target)
    host.publish()
    return target


def _place(source: Path, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    shutil.copyfile(source, partial)
    partial.replace(target)
