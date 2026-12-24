"""ffmpeg plumbing: probing, frame-accurate reads, segment files and the final encode.

Between stages, video is constant-frame-rate BT.709 limited-range 4:4:4 H.264
with no B-frames and a fixed time base. That keeps seeks frame-exact and lets
segments from different machines be joined without re-encoding.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import subprocess
import threading
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from .planner import PlanError, Segment
from .schemas import Finish, Output, Prepare

log = logging.getLogger(__name__)

# Uploaded files are untrusted. A playlist posing as a video could make ffmpeg
# open local paths or internal URLs, so only plain containers and files are allowed.
SAFE_INPUT = [
    "-protocol_whitelist", "file",
    "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,mxf,flv,asf,ogg,gif,dv,"
    "h264,hevc,ivf,yuv4mpegpipe",
]
HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
_COLOR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


class MediaError(RuntimeError):
    """ffmpeg could not do the job. The message is shown to the caller."""


def run(args: Sequence[str], *, cwd: Optional[Path] = None, what: str = "ffmpeg") -> str:
    done = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    if done.returncode:
        log.error("%s failed: %s", what, done.stderr[-4000:])
        raise MediaError(f"{what} failed: {_last_error(done.stderr)}")
    return done.stdout


def _last_error(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    # The caller sees this line, so take out where files live on the server.
    return re.sub(r"(?<![\w:/])/[^\s:'\"]+", "<file>", lines[-1])[:300] if lines else "no error output"


def _ffmpeg(*args: str) -> list[str]:
    return ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args]


@dataclass(frozen=True)
class Info:
    width: int
    height: int
    fps: Fraction
    duration: float
    has_audio: bool
    hdr: bool
    matrix_known: bool
    video_delay: float  # seconds the first video frame starts after the file does

    def to_dict(self) -> dict:
        return {**asdict(self), "fps": str(self.fps)}


def probe(path: Path) -> Info:
    out = run(
        ["ffprobe", "-v", "error", *SAFE_INPUT, "-show_streams", "-show_format", "-of", "json", str(path)],
        what="reading the video",
    )
    data = json.loads(out)
    video = next(
        (s for s in data["streams"]
         if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None,
    )
    if video is None:
        raise PlanError("the file has no video stream")
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
    if not fps or fps > 240:
        raise PlanError("the video has no usable frame rate")
    origin = float(data["format"].get("start_time", 0) or 0)
    return Info(
        width=int(video["width"]), height=int(video["height"]), fps=fps,
        duration=float(video.get("duration") or data["format"].get("duration") or 0),
        has_audio=any(s["codec_type"] == "audio" for s in data["streams"]),
        hdr=video.get("color_transfer") in HDR_TRANSFERS,
        matrix_known=video.get("color_space", "unknown") not in ("unknown", "reserved"),
        video_delay=max(0.0, float(video.get("start_time", 0) or 0) - origin),
    )


def _rate(text: Optional[str]) -> Optional[Fraction]:
    try:
        value = Fraction(text or "0")
    except (ValueError, ZeroDivisionError):
        return None
    if value <= 0:
        return None
    # Averages over a whole file come out as e.g. 359/12; snap them to the real rate.
    for nominal in (24, 25, 30, 48, 50, 60, 120, 240):
        for exact in (Fraction(nominal), Fraction(nominal * 1000, 1001)):
            if abs(value - exact) < Fraction(1, 200):
                return exact
    return value.limit_denominator(1001)


def _intermediate_args(fps: Fraction) -> list[str]:
    return [
        "-an", "-sn", "-dn", "-map_metadata", "-1",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "6", "-bf", "0", "-g", "48", "-pix_fmt", "yuv444p",
        *_COLOR_TAGS, "-video_track_timescale", str(fps.numerator), "-f", "mp4",
    ]


# --- prepare -----------------------------------------------------------------

_DENOISE = {"light": "hqdn3d=1.5:1.5:4:4", "medium": "hqdn3d=3:3:6:6", "strong": "nlmeans=s=4:p=5:r=11"}


def prepare(source: Path, target: Path, info: Info, options: Prepare) -> None:
    """Decode the upload once into the intermediate format, with the requested clean-up."""
    if info.hdr and not options.tonemap:
        raise PlanError("the source is HDR; set prepare.tonemap to true to convert it to SDR")
    chain = []
    if options.deinterlace:
        chain.append("bwdif=mode=send_frame")
    chain.append(f"fps={info.fps}")
    if info.hdr:
        chain.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv444p"
        )
    if options.denoise != "none":
        chain.append(_DENOISE[options.denoise])
    guess = "" if info.matrix_known or info.height < 720 else ":in_color_matrix=bt709"
    # Square pixels, even size, BT.709.
    size = "w=max(2\\,trunc(iw*if(sar\\,sar\\,1)/2)*2):h=max(2\\,trunc(ih/2)*2)"
    normal = f"scale={size}:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd{guess},setsar=1,format=yuv444p"
    work = target.parent
    head = [*SAFE_INPUT, "-i", str(source.resolve()), "-map", "0:v:0"]
    if options.stabilize:
        motion = f"{target.stem}.trf"
        run(
            _ffmpeg(*head, "-vf", ",".join([*chain, normal, f"vidstabdetect=shakiness=6:result={motion}"]),
                    "-f", "null", "-"),
            cwd=work, what="motion analysis",
        )
        normal += f",vidstabtransform=input={motion}:smoothing=20:interpol=bicubic,format=yuv444p"
    run(
        _ffmpeg(*head, "-vf", ",".join([*chain, normal]), *_intermediate_args(info.fps), target.name),
        cwd=work, what="decoding the video",
    )


def count_frames(path: Path) -> tuple[int, int, int]:
    """(frames, width, height) of an intermediate file."""
    out = run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
         "stream=nb_read_packets,width,height", "-of", "json", str(path)], what="counting frames",
    )
    stream = json.loads(out)["streams"][0]
    return int(stream["nb_read_packets"]), stream["width"], stream["height"]


def detect_cuts(path: Path, fps: Fraction, threshold: float = 0.3) -> list[int]:
    """First frame index of every shot after the first."""
    out = run(
        _ffmpeg("-i", str(path), "-vf",
                f"scale=320:-2,select='gt(scene,{threshold})',metadata=print:file=-", "-f", "null", "-"),
        what="shot detection",
    )
    return [round(float(t) * fps) for t in re.findall(r"pts_time:([\d.]+)", out)]


# --- raw frames ----------------------------------------------------------------


class FrameReader:
    """Iterate over ``count`` frames from ``start``, decoded ahead on a background thread.

    Yields ``[H, W, 3]`` for rgb24 and ``[3, H, W]`` for yuv444p, both uint8. A
    short read is an error, because a missing frame would put audio out of sync.
    """

    def __init__(
        self, path: Path, fps: Fraction, start: int, count: int, width: int, height: int, *,
        size: Optional[tuple[int, int]] = None, pix_fmt: str = "rgb24", prefetch: int = 16,
    ):
        self.count = count
        out_w, out_h = size or (width, height)
        self.shape = (out_h, out_w, 3) if pix_fmt == "rgb24" else (3, out_h, out_w)
        # Seeking half a frame early is immune to rounding of the timestamps.
        seek = ["-ss", f"{float((Fraction(start) - Fraction(1, 2)) / fps):.6f}"] if start else []
        scale = "scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int"
        if size:
            scale += f":w={out_w}:h={out_h}"
        self._process = subprocess.Popen(
            _ffmpeg(*seek, "-i", str(path), "-map", "0:v:0", "-frames:v", str(count),
                    "-vf", scale, "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
        )
        self._queue: queue.Queue = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        result: Optional[Exception] = None
        try:
            for index in range(self.count):
                frame = np.empty(self.shape, np.uint8)
                view, filled = memoryview(frame).cast("B"), 0
                while filled < len(view):
                    got = self._process.stdout.readinto(view[filled:])
                    if not got:
                        error = self._process.stderr.read().decode(errors="replace")
                        raise MediaError(
                            f"decoding stopped after {index} of {self.count} frames: {_last_error(error)}"
                        )
                    filled += got
                if not self._put(frame):
                    return
        except Exception as error:  # handed to the consumer thread
            result = error
        self._put(result)

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._process.kill()
        self._thread.join()
        self._process.stdout.close()
        self._process.stderr.close()
        self._process.wait()


class FrameWriter:
    """Encode yuv444p frames to one intermediate file on a background thread.

    The file appears under its final name only once it is complete, so a file
    that exists can be trusted after a crash or a preemption.
    """

    def __init__(self, path: Path, width: int, height: int, fps: Fraction, *, queue_size: int = 16):
        self.path = path
        self.frames = 0
        self._bytes = width * height * 3
        self._partial = path.with_name(path.name + ".part")
        self._errors = open(path.with_name(path.name + ".log"), "w+b")
        self._process = subprocess.Popen(
            _ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv444p", "-color_range", "tv", "-s", f"{width}x{height}",
                    "-r", str(fps), "-i", "pipe:0", *_intermediate_args(fps), str(self._partial)),
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._errors, bufsize=0,
        )
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._failure: Optional[Exception] = None
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def write(self, frame: np.ndarray) -> None:
        if frame.dtype != np.uint8 or frame.nbytes != self._bytes:
            raise ValueError(f"expected {self._bytes} bytes of uint8, got {frame.nbytes} of {frame.dtype}")
        if self._failure:
            raise self._failure
        self._queue.put(np.ascontiguousarray(frame))
        self.frames += 1

    def _pump(self) -> None:
        while (frame := self._queue.get()) is not None:
            if self._failure:
                continue  # keep draining, so that write() never blocks on a dead encoder
            try:
                view = memoryview(frame).cast("B")
                while view:
                    view = view[self._process.stdin.write(view):]
            except OSError:
                self._errors.seek(0)
                self._failure = MediaError(f"encoding failed: {_last_error(self._errors.read().decode(errors='replace'))}")

    def close(self, *, abort: bool = False) -> None:
        self._queue.put(None)
        self._thread.join()
        try:
            self._process.stdin.close()
        except OSError:
            pass
        code = self._process.wait()
        self._errors.seek(0)
        message = _last_error(self._errors.read().decode(errors="replace"))
        self._errors.close()
        os.unlink(self._errors.name)
        if abort or self._failure or code:
            self._partial.unlink(missing_ok=True)
            if not abort:
                raise self._failure or MediaError(f"encoding failed: {message}")
            return
        os.replace(self._partial, self.path)


# --- segments --------------------------------------------------------------------


def part(folder: Path, index: int, name: str) -> Path:
    return folder / f"{index:05d}.{name}.mp4"


class SegmentSink:
    """Send the frames of one segment to its head, body and tail files."""

    def __init__(self, folder: Path, segment: Segment, width: int, height: int, fps: Fraction):
        self.folder, self.segment = folder, segment
        self._args = (width, height, fps)
        self._next = segment.read_start
        self._name: Optional[str] = None
        self._writer: Optional[FrameWriter] = None

    def _place(self, index: int) -> Optional[str]:
        s = self.segment
        if index < s.start:
            return None
        if index < s.start + s.head:
            return "head"
        return "body" if index < s.stop else "tail"

    def write(self, frame: np.ndarray) -> None:
        if self._next >= self.segment.read_stop:
            raise MediaError("the model returned more frames than it was given")
        name = self._place(self._next)
        self._next += 1
        if name is None:
            return
        if name != self._name:
            self._close()
            self._name, self._writer = name, FrameWriter(part(self.folder, self.segment.index, name), *self._args)
        self._writer.write(frame)

    def _close(self) -> None:
        if self._writer:
            writer, self._writer = self._writer, None
            writer.close()

    def __enter__(self) -> "SegmentSink":
        return self

    def __exit__(self, kind, *_) -> None:
        if kind:
            if self._writer:
                self._writer.close(abort=True)
            return
        self._close()
        if self._next != self.segment.read_stop:
            missing = self.segment.read_stop - self._next
            raise MediaError(f"the model returned {missing} frames too few")


def segment_done(folder: Path, segment: Segment) -> bool:
    names = ["body"] + (["head"] if segment.head else []) + (["tail"] if segment.tail else [])
    return all(part(folder, segment.index, name).is_file() for name in names)


def resize_segment(source: Path, folder: Path, segment: Segment, fps: Fraction,
                   src: tuple[int, int], dst: tuple[int, int]) -> None:
    """Lanczos resize of one segment inside ffmpeg."""
    count = segment.read_stop - segment.read_start
    with FrameReader(source, fps, segment.read_start, count, *src, size=dst, pix_fmt="yuv444p") as frames, \
            SegmentSink(folder, segment, *dst, fps) as sink:
        for frame in frames:
            sink.write(frame)


def stitch(folder: Path, segments: Sequence[Segment], size: tuple[int, int], fps: Fraction, target: Path) -> None:
    """Cross-fade the seams and join everything without re-encoding the bodies."""
    files = []
    seams = target.parent
    for segment in segments:
        if segment.head:
            seam = part(seams, segment.index, "seam")
            _crossfade(part(folder, segment.index - 1, "tail"), part(folder, segment.index, "head"),
                       seam, segment.head, size, fps)
            files.append(seam)
        files.append(part(folder, segment.index, "body"))
    listing = target.with_suffix(".txt")
    listing.write_text("".join(f"file '{f.resolve()}'\nduration {float(count_frames(f)[0] / fps):.9f}\n" for f in files))
    partial = target.with_name(target.name + ".part")
    run(
        _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                "-video_track_timescale", str(fps.numerator), "-f", "mp4", str(partial)),
        what="joining segments",
    )
    expected, got = segments[-1].stop, count_frames(partial)[0]
    if got != expected:
        raise MediaError(f"joining segments produced {got} frames, expected {expected}")
    os.replace(partial, target)


def _crossfade(old: Path, new: Path, target: Path, frames: int, size: tuple[int, int], fps: Fraction) -> None:
    options = dict(pix_fmt="yuv444p", prefetch=2)
    writer = FrameWriter(target, *size, fps)
    try:
        with FrameReader(old, fps, 0, frames, *size, **options) as a, \
                FrameReader(new, fps, 0, frames, *size, **options) as b:
            for index, (x, y) in enumerate(zip(a, b, strict=True)):
                weight = (index + 1) * 256 // (frames + 1)
                mixed = (x.astype(np.uint16) * (256 - weight) + y.astype(np.uint16) * weight + 128) >> 8
                writer.write(mixed.astype(np.uint8))
    except BaseException:
        writer.close(abort=True)
        raise
    writer.close()


# --- finish ------------------------------------------------------------------------

_CODECS = {
    "h264": {
        "draft": ["-crf", "23", "-preset", "veryfast"], "standard": ["-crf", "18", "-preset", "medium"],
        "high": ["-crf", "14", "-preset", "slow"], "args": ["-c:v", "libx264"],
    },
    "h265": {
        "draft": ["-crf", "26", "-preset", "veryfast"], "standard": ["-crf", "20", "-preset", "medium"],
        "high": ["-crf", "16", "-preset", "slow"],
        "args": ["-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", "log-level=error"],
    },
    "av1": {
        "draft": ["-crf", "38", "-preset", "10"], "standard": ["-crf", "30", "-preset", "7"],
        "high": ["-crf", "22", "-preset", "5"], "args": ["-c:v", "libsvtav1"],
    },
    "prores": {
        "draft": ["-profile:v", "1"], "standard": ["-profile:v", "2"], "high": ["-profile:v", "3"],
        "args": ["-c:v", "prores_ks", "-vendor", "apl0"],
    },
}


def extension(output: Output) -> str:
    return "mov" if output.codec == "prores" else "mp4"


def finish_filters(options: Finish, output: Output, lut: Optional[str]) -> str:
    deep = output.bit_depth == 10 or output.codec == "prores"
    working = "yuv444p10le" if deep else "yuv444p"
    chain = [f"format={working}"]
    if options.deband:
        chain.append("deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1")
    if options.sharpen:
        chain.append(f"cas=strength={options.sharpen:.3f}")
    if lut:
        # The matrix is spelled out both ways; ffmpeg's implicit conversion may pick BT.601.
        chain.append(
            "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,"
            f"format={'gbrp10le' if deep else 'gbrp'},lut3d=file={lut}:interp=tetrahedral,"
            f"scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format={working}"
        )
    if options.grain:
        chain.append(f"noise=c0s={options.grain}:c0f=t+u")
    final = "yuv422p10le" if output.codec == "prores" else ("yuv420p10le" if deep else "yuv420p")
    chain.append(f"format={final}")
    return ",".join(chain)


def finish(video: Path, source: Path, target: Path, *, frames: int, fps: Fraction, info: Info,
           options: Finish, output: Output, lut: Optional[Path] = None) -> None:
    """Apply finishing filters, bring back the audio of the upload and write the deliverable."""
    if lut and lut.parent != target.parent:
        raise ValueError("the LUT must be next to the output, so that its name needs no escaping")
    args = ["-i", str(video.resolve())]
    audio = output.audio and info.has_audio
    if audio:
        # Drop sound from before the first video frame; the intermediate starts at that frame.
        args += [*(["-ss", f"{info.video_delay:.6f}"] if info.video_delay else []), *SAFE_INPUT,
                 "-i", str(source.resolve()), "-map", "0:v:0", "-map", "1:a:0"]
        if options.loudness_lufs is not None:
            args += ["-af", f"loudnorm=I={options.loudness_lufs}:TP=-1.5:LRA=11", "-ar", "48000"]
        args += ["-c:a", "pcm_s16le"] if output.codec == "prores" else ["-c:a", "aac", "-b:a", "256k"]
    codec = _CODECS[output.codec]
    partial = target.with_name(f"partial.{extension(output)}")
    run(
        _ffmpeg(*args, "-vf", finish_filters(options, output, lut.name if lut else None),
                *codec["args"], *codec[output.quality], *_COLOR_TAGS, "-map_metadata", "-1",
                "-t", f"{float(frames / fps):.6f}", "-movflags", "+faststart", partial.name),
        cwd=target.parent, what="final encode",
    )
    got = count_frames(partial)[0]
    if got != frames:
        raise MediaError(f"the final encode has {got} frames, expected {frames}")
    os.replace(partial, target)
