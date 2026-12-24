"""Image upscalers run frame by frame, and a plain resize."""

from __future__ import annotations

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .. import frames as fr
from ..weights import ModelFile, comfy_name, ensure
from .base import Engine, ModelSpec

DEFAULT = ModelFile(
    "upscale_models", "RealESRGAN_x4plus.safetensors", "Comfy-Org/Real-ESRGAN_repackaged",
    "RealESRGAN_x4plus.safetensors", 66857836,
)
FLOW = ModelFile(
    "optical_flow", "raft_large_C_T_SKHT_V2-ff5fadd5.safetensors", "Comfy-Org/void-model",
    "optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.safetensors", 21060840,
)


def variants() -> dict[str, tuple[ModelFile, ...]]:
    names = [n for n in folder_paths.get_filename_list("upscale_models") if n != DEFAULT.name]
    return {DEFAULT.name: (DEFAULT,)} | {name: (ModelFile("upscale_models", name),) for name in names}


def inputs() -> list:
    return [
        io.Float.Input(
            "deflicker", default=0.0, min=0.0, max=10.0, step=0.1,
            tooltip="Steadies detail that flickers because each frame is upscaled alone. "
                    "1 is a good start, 0 is off. Uses the RAFT optical flow model (21 MB, downloaded if missing).",
        )
    ]


class PerFrame(Engine):
    def __init__(self, files, options):
        super().__init__(files, options)
        from comfy_extras.nodes_upscale_model import UpscaleModelLoader

        self._model = UpscaleModelLoader.execute(comfy_name("upscale_models", files[0])).args[0]
        self._flow = None

    def upscale(self, frames, size, seed):
        from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel

        out = fr.empty(len(frames), size)
        progress = comfy.utils.ProgressBar(len(frames))
        for index in range(len(frames)):
            mm.throw_exception_if_processing_interrupted()
            large = ImageUpscaleWithModel.execute(self._model, frames[index : index + 1]).args[0]
            out[index : index + 1] = fr.resize(large, size)
            progress.update_absolute(index + 1)
        if self.options["deflicker"] and len(frames) > 1:
            out = self._deflicker(out, frames)
        return out

    def _deflicker(self, images, guide):
        from comfy_extras.nodes_video_deflicker import VideoDeflicker
        from comfy_extras.nodes_void import OpticalFlowLoader

        if self._flow is None:
            path = ensure([FLOW], download=True)[0]
            self._flow = OpticalFlowLoader.execute(comfy_name("optical_flow", path)).args[0]
        strength = self.options["deflicker"]
        return VideoDeflicker.execute(self._flow, images, strength, "bidirectional", 0.1, guide=guide).args[0]


class Resize(Engine):
    def upscale(self, frames, size, seed):
        # A copy when nothing changes, so a caller may edit the result.
        out = fr.resize(frames, size)
        return out.clone() if out is frames else out


SPECS = [
    ModelSpec(
        name="Image upscaler", engine=PerFrame, variants=variants, inputs=inputs, context=2,
        summary="Real-ESRGAN, or any model in models/upscale_models, one frame at a time. Light on memory.",
        licence="BSD-3-Clause for Real-ESRGAN; check the licence of your own models",
        source="https://github.com/xinntao/Real-ESRGAN",
    ),
    ModelSpec(
        name="Resize only", engine=Resize, variants=lambda: {"bicubic": ()},
        summary="No AI. For comparisons and for trying out a workflow.", licence="none needed", source="",
    ),
]
