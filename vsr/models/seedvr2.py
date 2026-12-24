"""SeedVR2 through ComfyUI's own implementation, the way its video template wires it."""

from __future__ import annotations

from comfy_api.latest import io

from .. import frames as fr
from ..weights import ModelFile
from .base import Engine, ModelSpec
from .core import load_diffusion_model, load_vae, sample

REPO = "Comfy-Org/SeedVR2"
VAE = ModelFile(
    "vae", "seedvr2_ema_vae_fp16.safetensors", REPO, "vae/seedvr2_ema_vae_fp16.safetensors", 501324814,
    aliases=("ema_vae_fp16.safetensors",),
)
WEIGHTS = {
    "3B int8": ("seedvr2_3b_int8_convrot", 3458259704),
    "3B fp16": ("seedvr2_3b_fp16", 6784268336),
    "7B int8": ("seedvr2_7b_int8_convrot", 8334897976),
    "7B fp16": ("seedvr2_7b_fp16", 16480583960),
    "7B sharp int8": ("seedvr2_7b_sharp_int8_convrot", 8334897976),
    "7B sharp fp16": ("seedvr2_7b_sharp_fp16", 16480583960),
    # Four bits. ComfyUI has fast NVFP4 kernels only for RTX 50 and newer.
    "3B nvfp4 (RTX 50)": ("seedvr2_3b_nvfp4", 1996687726),
    "7B nvfp4 (RTX 50)": ("seedvr2_7b_nvfp4", 4759694792),
    "7B sharp nvfp4 (RTX 50)": ("seedvr2_7b_sharp_nvfp4", 4759694792),
}


def variants() -> dict[str, tuple[ModelFile, ...]]:
    return {
        label: (ModelFile("diffusion_models", f"{n}.safetensors", REPO, f"diffusion_models/{n}.safetensors", size), VAE)
        for label, (n, size) in WEIGHTS.items()
    }


def inputs() -> list:
    return [
        io.Combo.Input(
            "color_correction", options=["lab", "wavelet", "adain", "none"], default="lab",
            tooltip="How colours are matched to the source. lab is the most faithful.",
        ),
        io.Int.Input(
            "frames_per_chunk", default=0, min=0, max=1001, advanced=True,
            tooltip="Frames sampled together, rounded down to 4n+1. More is steadier and needs more VRAM. "
                    "0 picks the most that should fit.",
        ),
    ]


class SeedVR2(Engine):
    def __init__(self, files, options):
        super().__init__(files, options)
        self._model, self._vae = load_diffusion_model(files[0]), load_vae(files[1])

    def upscale(self, frames, size, seed):
        from comfy_extras import nodes_seedvr as core

        resized = fr.resize(frames, size)
        padded = core.SeedVR2Preprocess.execute(resized).args[0]
        latent = {"samples": self._vae.encode(padded)}
        del padded
        wanted = self.options["frames_per_chunk"]
        mode = {"chunking_mode": "manual", "frames_per_chunk": (wanted - 1) // 4 * 4 + 1} if wanted else {
            "chunking_mode": "auto"}
        # One latent frame (four video frames) is shared by neighbouring chunks and cross-faded.
        chunks, overlap = core.SeedVR2TemporalChunk.execute(latent, 1, mode).args
        done = []
        for chunk in chunks:
            positive, negative = core.SeedVR2Conditioning.execute(self._model, chunk).args
            done.append(sample(self._model, positive, negative, chunk, seed))
        merged = core.SeedVR2TemporalMerge.execute(done, [overlap]).args[0]
        decoded = self._vae.decode(merged["samples"])
        decoded = decoded.reshape(-1, *decoded.shape[-3:])
        return core.SeedVR2PostProcessing.execute(decoded, resized, self.options["color_correction"]).args[0]


SPECS = [
    ModelSpec(
        name="SeedVR2", engine=SeedVR2, variants=variants, inputs=inputs, context=8,
        summary="Strong restoration of damaged or compressed footage. 7B is larger and slower than 3B.",
        licence="Apache-2.0", source="https://huggingface.co/ByteDance-Seed/SeedVR2-3B",
    )
]
