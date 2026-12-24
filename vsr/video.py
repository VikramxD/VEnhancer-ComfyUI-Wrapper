"""Upscaling a VIDEO piece by piece, so its length is limited by disk and not by memory."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Callable, Iterator

import av
import folder_paths
import numpy as np
import torch
from comfy_api.latest import InputImpl, Types

from .frames import crossfade

log = logging.getLogger(__name__)
Transform = Callable[[torch.Tensor], torch.Tensor]


def read_segments(video, length: int) -> Iterator[torch.Tensor]:
    """The frames of ``video`` in order, about ``length`` at a time, without gaps or repeats."""
    if isinstance(video, InputImpl.VideoFromList):
        video = InputImpl.VideoFromFile(video.get_stream_source())
    if not isinstance(video, InputImpl.VideoFromFile):
        yield from video.get_components().images.split(length)
        return
    fps, count = video.get_frame_rate(), video.get_frame_count()
    duration = video.get_active_trim_window()[1]
    # Boundaries fall halfway between two frames, where rounding cannot move a frame
    # to the other side. Each window starts where the last one stopped, so a variable
    # frame rate changes how many frames a window has, but never loses one.
    edges = [0.0] + [float((index - 0.5) / fps) for index in range(length, count, length)]
    for start, stop in zip(edges, edges[1:] + [None], strict=True):
        if stop is None:
            span = max(duration - start, 1e-6) if duration else 0
        else:
            span = stop - start
        images = video.as_trimmed(start, span, strict_duration=False).get_components().images
        if len(images):
            yield images


def process_segments(segments: Iterator[torch.Tensor], context: int, transform: Transform) -> Iterator[torch.Tensor]:
    """Run ``transform`` on each segment, hiding the seams between them.

    A segment also gets the last ``context`` source frames of the one before. The first
    half only warms the model up; the second half is cross-faded with what came before.
    """
    history = held = None
    for source in segments:
        given = source if history is None else torch.cat([history, source])
        result = transform(given)
        lead = 0 if history is None else len(history)
        blend = 0 if held is None else len(held)
        ready = result[lead - blend :]
        if blend:
            ready = torch.cat([crossfade(held, ready[:blend]), ready[blend:]])
        # Copies, so that the full tensors behind these slices can be freed.
        history = given[len(given) - min(context, len(given)) :].clone() if context else None
        keep = min((context + 1) // 2, len(ready))
        held = ready[len(ready) - keep :].clone() if keep else None
        if len(ready) > keep:
            yield ready[: len(ready) - keep]
    if held is not None:
        yield held


def read_audio(video):
    """The soundtrack for the part of the video in use, or None."""
    if not isinstance(video, (InputImpl.VideoFromFile, InputImpl.VideoFromList)):
        return video.get_components().audio
    start, duration = 0.0, 0.0
    if isinstance(video, InputImpl.VideoFromFile):
        start, duration = video.get_active_trim_window()
    with av.open(video.get_stream_source()) as container:
        stream = next((s for s in container.streams.audio if s.codec_context is not None), None)
        if stream is None:
            return None
        rate = stream.sample_rate
        resampler = av.AudioResampler(format="fltp", rate=rate)
        parts, first = [], None
        for frame in container.decode(stream):
            if duration and frame.time is not None and frame.time > start + duration:
                break
            if first is None:
                first = frame.time or 0.0
            parts += [part.to_ndarray() for part in resampler.resample(frame)]
        parts += [part.to_ndarray() for part in resampler.resample(None)]
    if not parts:
        return None
    samples = np.concatenate(parts, axis=1)
    offset = round((start - first) * rate)
    # Sound that begins after the picture needs silence in front to stay in time.
    samples = samples[:, offset:] if offset >= 0 else np.pad(samples, ((0, 0), (-offset, 0)))
    if duration:
        samples = samples[:, : round(duration * rate)]
    if not samples.shape[1]:
        return None
    return {"waveform": torch.from_numpy(samples.copy()).unsqueeze(0), "sample_rate": rate}


def upscale_video(video, length: int, context: int, crf: float, transform: Transform):
    """A new VIDEO with every frame passed through ``transform`` and the sound kept."""
    fps, depth, space = video.get_frame_rate(), video.get_bit_depth(), video.get_color_space()
    folder = os.path.join(folder_paths.get_temp_directory(), f"upscaled-{uuid.uuid4().hex}")
    os.makedirs(folder)
    pieces, total = [], 0
    for images in process_segments(read_segments(video, length), context, transform):
        path = os.path.join(folder, f"{len(pieces):05}.mp4")
        InputImpl.VideoFromComponents(
            Types.VideoComponents(images=images, audio=None, frame_rate=fps),
            bit_depth=10 if depth and depth > 8 else 8, color_space=space or "sRGB",
        ).save_to(path, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264, crf=crf)
        pieces.append(InputImpl.VideoFromFile(path))
        total += len(images)
        log.info("Upscaled %d of about %d frames", total, video.get_frame_count())
    if not pieces:
        raise ValueError("the video has no frames")
    return InputImpl.VideoFromList(pieces, read_audio(video))
