"""RelayVSR through ComfyUI's own implementation."""

from __future__ import annotations

from comfy_api.latest import io

from .. import frames as fr
from ..weights import ModelFile
from .base import Engine, ModelSpec
from .core import load_diffusion_model, load_vae, sample

REPO = "Comfy-Org/RelayVSR"


def _files(model: str, size: int, vae: str, vae_size: int) -> tuple[ModelFile, ...]:
    return (
        ModelFile("diffusion_models", model, REPO, f"diffusion_models/{model}", size),
        ModelFile("vae", vae, REPO, f"vae/{vae}", vae_size),
    )


VARIANTS = {
    "2x": _files(
        "relayvsr_x2_lightx2v_int8_convrot.safetensors", 5163295248,
        "relayvsr_flash_vae_x2_fp32.safetensors", 127759464,
    ),
    "4x": _files(
        "relayvsr_x4_int8_convrot.safetensors", 5164179952, "relayvsr_flash_vae_x4_fp32.safetensors", 127759784,
    ),
}


def inputs() -> list:
    return [
        io.Float.Input(
            "detail", default=1.0, min=0.0, max=1.0, step=0.05,
            tooltip="How much of the detail the model adds is kept. 0 is a plain resize.",
        )
    ]


class RelayVSR(Engine):
    def __init__(self, files, options):
        super().__init__(files, options)
        self._model, self._vae = load_diffusion_model(files[0]), load_vae(files[1])
        self._factor = self._vae.first_stage_model.upscale_factor

    def upscale(self, frames, size, seed):
        from comfy_extras.nodes_wan import RelayVSRConditioning, VSRDecode

        # The model multiplies by a fixed factor. Feeding it more pixels than the output
        # needs would only cost memory, so shrink the source in that case.
        height, width = frames.shape[1:3]
        shrink = min(1.0, size[0] / (width * self._factor), size[1] / (height * self._factor))
        source = fr.resize(frames, (max(16, round(width * shrink)), max(16, round(height * shrink))))
        positive, latent = RelayVSRConditioning.execute(self._model, source).args
        done = sample(self._model, positive, positive, latent, seed)
        return fr.resize(VSRDecode.execute(self._vae, done, source, self.options["detail"]).args[0], size)


SPECS = [
    ModelSpec(
        name="RelayVSR", engine=RelayVSR, variants=lambda: VARIANTS, inputs=inputs, context=15,
        summary="Stable texture over long shots at a fixed 2x or 4x, then resized to the size you ask for.",
        licence="Apache-2.0", source="https://github.com/kopperx/RelayVSR",
    )
]
