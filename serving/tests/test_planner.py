import random
from fractions import Fraction

import pytest

from videoserve.planner import (
    PlanError,
    interpolated_frame_count,
    output_size,
    parse_fps,
    plan_segments,
    source_position,
)


def test_segments_cover_every_frame_once_for_many_shapes():
    rng = random.Random(1)
    for _ in range(3000):
        frames = rng.randint(1, 3000)
        warmup, blend = rng.choice([(0, 0), (16, 6), (15, 6), (4, 4)])
        target = rng.randint(48, 240)
        cuts = [rng.randrange(frames + 5) for _ in range(rng.randint(0, 20))]
        segments = plan_segments(frames, target=target, cuts=cuts, warmup=warmup, blend=blend)
        assert segments[0].start == 0 and segments[-1].stop == frames
        assert segments[0].head == 0 and segments[-1].tail == 0
        for left, right in zip(segments, segments[1:], strict=False):
            assert left.stop == right.start and left.tail == right.head
        for s in segments:
            assert 0 <= s.read_start <= s.start < s.stop <= s.read_stop <= frames
            assert s.stop - s.start > s.head  # the body file always exists
            assert s.stop - s.start <= max(target, warmup + 2 * blend) * 1.25 + 1


def test_a_shot_cut_needs_no_context_or_blend():
    first, second = plan_segments(200, target=100, cuts=[90], warmup=16, blend=6)
    assert (first.stop, first.tail) == (90, 0)
    assert (second.read_start, second.head) == (90, 0)


def test_output_size_explains_limits():
    fits = dict(max_pixels=3840 * 2176, max_scale=4.0, model="M")
    assert output_size(1920, 1080, scale=2.0, out_height=None, **fits) == (3840, 2160)
    assert output_size(853, 480, scale=None, out_height=1080, **fits) == (1920, 1080)
    with pytest.raises(PlanError, match="largest scale for this source is 2"):
        output_size(1920, 1080, scale=3.0, out_height=None, **fits)
    with pytest.raises(PlanError, match="at most 4x"):
        output_size(320, 180, scale=None, out_height=1080, **fits)
    with pytest.raises(PlanError, match="below the source"):
        output_size(1920, 1080, scale=None, out_height=720, **fits)


def test_frame_rate_mapping():
    assert parse_fps(23.976) == Fraction(24000, 1001)
    assert parse_fps(60) == 60
    src, dst = Fraction(24), Fraction(60)
    assert interpolated_frame_count(240, src, dst) == 600
    assert source_position(0, 240, src, dst) == (0, 0.0)
    assert source_position(5, 240, src, dst) == (2, 0.0)
    assert source_position(1, 240, src, dst) == (0, pytest.approx(0.4))
    assert source_position(599, 240, src, dst) == (239, 0.0)
