"""FlashVSR+ through its own streaming runner, which is included under vsr/vendor."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import comfy.model_management as mm
import comfy.utils
import torch.nn.functional as F
from comfy_api.latest import io

from .. import frames as fr
from ..weights import ModelFile
from .base import Engine, ModelSpec

log = logging.getLogger(__name__)

REPO = "ruchangyao/FlashVSR_plus"
GRID = 128  # the attention windows need both sides to be a multiple of this
DECODE_EVERY = 28  # latent frames per decode: bounds memory whatever the clip length
CONTEXT_LENGTH = 512
VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "flashvsr_plus"


def _files(kind: str) -> tuple[ModelFile, ...]:
    def file(path: str, size: int) -> ModelFile:
        return ModelFile("diffusion_models", f"flashvsr_plus/{path}", REPO, path, size)

    return (
        file(f"{kind}/dit.safetensors", 5676070392),
        file(f"{kind}/lq_proj_in.safetensors", 1151384272),
        file("TCDecoder.ckpt", 189018333),
    )


VARIANTS = {"turbo": _files("turbo"), "base": _files("base")}


def inputs() -> list:
    return [
        io.Combo.Input(
            "motion", options=["normal", "high"], default="normal",
            tooltip="high handles fast motion better by showing the model every frame twice. Takes about twice as long.",
        ),
        io.Boolean.Input("color_correction", default=True, tooltip="Match colours to the source."),
    ]


class FlashVSR(Engine):
    def __init__(self, files, options):
        super().__init__(files, options)
        from safetensors.torch import load_file

        from ..vendor.flashvsr_plus.inference.loading import ModelPaths, build_model_bundle

        # The turbo weights use a different attention layout, so the configuration follows the file.
        self._mode = Path(files[0]).parent.name
        self._bundle = build_model_bundle(
            self._config("cpu", 0), ModelPaths(dit=files[0], lq_projection=files[1], tiny_decoder=files[2])
        )
        prompt = load_file(VENDOR / "prompt.safetensors")["prompt"]
        self._bundle.context = F.pad(prompt, (0, 0, 0, CONTEXT_LENGTH - len(prompt)))

    def _config(self, device: str, seed: int, low_memory: bool = False):
        from ..vendor.flashvsr_plus.inference.presets import stream_config_for_mode

        config = stream_config_for_mode(
            self._mode, device=device, seed=seed, decode_every=DECODE_EVERY, hardware_profile="generic",
            temporal_compression=2 if self.options["motion"] == "high" else 4,
            color_correction=self.options["color_correction"],
        )
        config = replace(config, attn_kernel="triton_block_sparse")  # see sparse_attention.py
        if low_memory:
            config = replace(config, stream_cache_offload_mode="always", stream_ffn_chunk_tokens=32768)
        return config

    def upscale(self, frames, size, seed):
        # This model manages its own memory, so everything else has to leave the GPU first.
        mm.unload_all_models()
        mm.soft_empty_cache()
        try:
            return self._attempt(frames, size, seed, low_memory=False)
        except Exception as error:
            mm.raise_non_oom(error)
            log.warning("FlashVSR+ ran out of GPU memory; trying again in low-memory mode")
        self._to("cpu")
        mm.soft_empty_cache()
        return self._attempt(frames, size, seed, low_memory=True)

    def _attempt(self, frames, size, seed, low_memory):
        from ..vendor.flashvsr_plus.inference.config import TEMPORAL_DOWNSAMPLE
        from ..vendor.flashvsr_plus.inference.preprocessing import TemporalVideoStream
        from ..vendor.flashvsr_plus.inference.runners import StreamRunner

        width, height = size
        pad = (0, -width % GRID, 0, -height % GRID)
        config = self._config(str(mm.get_torch_device()), seed, low_memory)
        out, done = fr.empty(len(frames), size), 0
        progress = comfy.utils.ProgressBar(len(frames))

        def chunks():
            for _, x in fr.batches(frames):
                if tuple(x.shape[-2:]) != (height, width):
                    x = F.interpolate(x, (height, width), mode="bicubic", antialias=True).clamp_(0, 1)
                x = F.pad(x, pad, mode="replicate").mul_(2).sub_(1)
                yield x.movedim(0, 1)[None].half().cpu()

        class Sink:
            @staticmethod
            def append(video):
                nonlocal done
                for x in video[0].movedim(1, 0).split(fr.BATCH):
                    x = x[: len(frames) - done, :, :height, :width].float().add(1).mul(0.5)
                    fr.store(out, slice(done, done + len(x)), x)
                    done += len(x)
                progress.update_absolute(done)

        self._to(config.device)
        source = TemporalVideoStream(chunks(), config.temporal_compression, TEMPORAL_DOWNSAMPLE)
        try:
            StreamRunner(config, self._bundle).run(source, None, segment_writer=Sink)
        finally:
            source.close()
        if done != len(frames):
            raise RuntimeError(f"FlashVSR+ returned {done} frames for {len(frames)}")
        return out

    def _to(self, device: str) -> None:
        self._bundle.denoiser.to(device)
        self._bundle.decoder.module.to(device)

    def release(self):
        self._to("cpu")
        mm.soft_empty_cache()


SPECS = [
    ModelSpec(
        name="FlashVSR+", engine=FlashVSR, variants=lambda: VARIANTS, inputs=inputs, context=16,
        summary="One-step streaming diffusion whose memory use does not grow with length. base is slower and finer.",
        licence="Apache-2.0", source="https://github.com/OpenImagingLab/FlashVSR_Plus",
    )
]
