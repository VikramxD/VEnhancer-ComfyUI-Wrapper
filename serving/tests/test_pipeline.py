"""The whole pipeline with real ffmpeg. The AI models are replaced by simple ones."""

import json
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from videoserve import engine as engine_module
from videoserve import media
from videoserve.cli import run_local
from videoserve.pipeline import Limits
from videoserve.planner import PlanError, Segment
from videoserve.schemas import Finish, JobRequest, Output, Prepare

FPS = Fraction(30000, 1001)


def job(**fields) -> JobRequest:
    return JobRequest.model_validate({"source": {"url": "https://example.com/in.mp4"}, **fields})


def streams(path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def read_all(path, size, fps=FPS, start=0, count=None):
    count = count or media.count_frames(path)[0] - start
    with media.FrameReader(path, fps, start, count, *size) as reader:
        return np.stack(list(reader))


@pytest.fixture
def prepared(clip, tmp_path):
    target = tmp_path / "prepared.mp4"
    media.prepare(clip, target, media.probe(clip), Prepare())
    return target


def test_seeking_is_frame_exact(prepared):
    everything = read_all(prepared, (192, 108))
    assert len(everything) == 150
    for start in (1, 47, 48, 49, 74, 75, 120, 149):
        got = read_all(prepared, (192, 108), start=start, count=1)[0]
        assert np.array_equal(got, everything[start]), start


def test_short_read_is_an_error(prepared):
    with pytest.raises(media.MediaError, match="after 10 of 20 frames"):
        read_all(prepared, (192, 108), start=140, count=20)


def test_shot_detection_finds_the_cut(prepared):
    assert media.detect_cuts(prepared, FPS) == [75]


def test_lanczos_job_keeps_frames_rate_and_sound(clip, tmp_path):
    result = run_local(job(upscale={"model": "lanczos", "scale": 2}), clip, tmp_path, tmp_path)
    assert (result["width"], result["height"], result["frames"]) == (384, 216, 150)
    found = streams(tmp_path / "shared" / result["file"])
    assert found["video"]["avg_frame_rate"] == "30000/1001"
    assert found["video"]["color_space"] == "bt709"
    assert abs(float(found["audio"]["duration"]) - float(found["video"]["duration"])) < 0.05


class Echo:
    """Stands in for a model: returns its input, and can fail once like a full GPU."""

    device = "cpu"

    def __init__(self, fail_first=False):
        self.low_memory, self.fail_first, self.calls = False, fail_first, 0

    def process(self, frames, count, src, dst, options, emit):
        import torch

        self.calls += 1
        for index, frame in enumerate(frames):
            if self.fail_first and not self.low_memory and index == 5:
                raise torch.cuda.OutOfMemoryError("full")
            emit(torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255)


@pytest.mark.parametrize("fail_first", [False, True])
def test_model_job_with_seams_reproduces_the_source(clip, tmp_path, monkeypatch, fail_first):
    pytest.importorskip("torch")
    model = Echo(fail_first)
    model.load = lambda: None
    monkeypatch.setattr(engine_module, "create", lambda *_: model)
    monkeypatch.setattr("videoserve.pipeline.MAX_SEGMENT_FRAMES", 48)
    request = job(upscale={"model": "flashvsr-plus", "scale": 1}, output={"quality": "high"})
    result = run_local(request, clip, tmp_path, tmp_path)
    shared = tmp_path / "shared"
    assert len(list((shared / "upscale").glob("*.body.mp4"))) >= 3
    assert list((shared / "upscale").glob("*.tail.mp4")), "the test must include a mid-shot seam"
    assert model.low_memory is fail_first
    before = read_all(shared / "prepared.mp4", (192, 108)).astype(int)
    after = read_all(shared / result["file"], (192, 108)).astype(int)
    assert len(after) == len(before) == 150
    error = np.abs(before - after).mean(axis=(1, 2, 3))
    assert error.max() < 6, "a frame is out of place or the colours moved"
    # Each frame must match its own source frame better than either neighbour in the moving shot.
    for i in range(1, 74):
        assert error[i] < np.abs(before[i - 1] - after[i]).mean()


def test_finished_work_is_not_repeated(clip, tmp_path, monkeypatch):
    request = job(upscale={"model": "lanczos", "scale": 2})
    first = run_local(request, clip, tmp_path, tmp_path)
    output = tmp_path / "shared" / first["file"]
    output.unlink()
    monkeypatch.setattr(media, "prepare", lambda *_: pytest.fail("prepared twice"))
    monkeypatch.setattr(media, "resize_segment", lambda *_: pytest.fail("rendered twice"))
    assert run_local(request, clip, tmp_path, tmp_path) == first
    assert output.is_file()


def test_model_that_drops_frames_is_caught(tmp_path):
    segment = Segment(0, 0, 10, 0, 10, 0, 0)
    with pytest.raises(media.MediaError, match="1 frames too few"):
        with media.SegmentSink(tmp_path, segment, 32, 32, FPS) as sink:
            for _ in range(9):
                sink.write(np.zeros((3, 32, 32), np.uint8))


@pytest.mark.parametrize("codec,depth,pix_fmt", [
    ("h264", 8, "yuv420p"), ("h265", 10, "yuv420p10le"), ("av1", 10, "yuv420p10le"), ("prores", 10, "yuv422p10le"),
])
def test_every_codec_with_every_finishing_filter(clip, prepared, tmp_path, codec, depth, pix_fmt):
    lut = tmp_path / "grade.cube"
    lut.write_text("LUT_3D_SIZE 2\n" + "\n".join(
        f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    output = Output(codec=codec, bit_depth=depth, quality="draft")
    target = tmp_path / f"out.{media.extension(output)}"
    options = Finish(deband=True, sharpen=0.3, grain=5, loudness_lufs=-14)
    media.finish(prepared, clip, target, frames=150, fps=FPS, info=media.probe(clip),
                 options=options, output=output, lut=lut)
    assert streams(target)["video"]["pix_fmt"] == pix_fmt


def test_identity_lut_does_not_move_colours(clip, prepared, tmp_path):
    lut = tmp_path / "grade.cube"
    lut.write_text("LUT_3D_SIZE 2\n" + "\n".join(
        f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    images = []
    for name, chosen in (("plain", None), ("graded", lut)):
        target = tmp_path / f"{name}.mp4"
        media.finish(prepared, clip, target, frames=150, fps=FPS, info=media.probe(clip),
                     options=Finish(), output=Output(quality="high"), lut=chosen)
        images.append(read_all(target, (192, 108), start=100, count=1).astype(int))
    assert np.abs(images[0] - images[1]).mean() < 1.0


def test_clean_up_options_run(clip, tmp_path):
    options = Prepare(deinterlace=True, denoise="medium", stabilize=True)
    media.prepare(clip, tmp_path / "p.mp4", media.probe(clip), options)
    assert media.count_frames(tmp_path / "p.mp4") == (150, 192, 108)


def test_hdr_needs_an_explicit_choice(tmp_path):
    source = tmp_path / "hdr.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=24:d=0.5",
         "-vf", "format=yuv420p10le", "-c:v", "libx265", "-x265-params",
         "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc", str(source)], check=True,
    )
    info = media.probe(source)
    assert info.hdr
    with pytest.raises(PlanError, match="HDR"):
        media.prepare(source, tmp_path / "p.mp4", info, Prepare())
    media.prepare(source, tmp_path / "p.mp4", info, Prepare(tonemap=True))
    assert media.count_frames(tmp_path / "p.mp4")[0] == 12


def test_playlists_cannot_read_other_files(tmp_path, clip):
    playlist = tmp_path / "evil.mp4"
    playlist.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\nfile://{clip}\n#EXT-X-ENDLIST\n")
    with pytest.raises(media.MediaError):
        media.probe(playlist)
    listing = tmp_path / "evil.ffconcat"
    listing.write_text(f"ffconcat version 1.0\nfile '{clip}'\n")
    with pytest.raises(media.MediaError):
        media.probe(listing)


def test_length_limit(clip, tmp_path):
    with pytest.raises(PlanError, match="the limit is 2s"):
        run_local(job(), clip, tmp_path, tmp_path, limits=Limits(max_seconds=2))


def test_command_line(clip, tmp_path):
    from videoserve.cli import main

    main([str(clip), str(tmp_path / "out.mp4"), "--model", "lanczos", "--scale", "1.5"])
    assert media.count_frames(tmp_path / "out.mp4") == (150, 288, 162)
