"""The model catalogue: where weights come from, their licence, and what each model needs.

Upstream code is pinned to a commit. Every weight file is checked against its
published size, and against a SHA-256 where upstream publishes one.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Weight:
    repo: str
    filename: str
    size: int
    sha256: Optional[str] = None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    kind: str  # "upscale", "faces" or "interpolate"
    title: str
    good_for: str
    licence: str
    source: str
    worker: str  # which GPU pool runs it; "cpu" needs none
    weights: tuple[Weight, ...] = ()
    max_output_pixels: int = 3840 * 2176
    warmup: int = 0  # frames of context decoded before a segment and thrown away
    blend: int = 0  # frames cross-faded where two segments meet mid-shot
    max_scale: float = 4.0
    variant_of: str = ""  # key of the model whose network this one shares, with smaller weights
    variant: str = ""  # how those weights are stored, such as "int8"
    small_gpu: bool = False  # runs on the cheaper GPU type of modal_app.py by default


FLASHVSR_REPO = "https://github.com/OpenImagingLab/FlashVSR_Plus"
FLASHVSR_COMMIT = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
RELAYVSR_REPO = "https://github.com/kopperx/RelayVSR"
RELAYVSR_COMMIT = "a9c72a88f4c68c3df31f315ea8972feba640e3d0"
RECAVSR_REPO = "https://github.com/kopperx/ReCaVSR"
RECAVSR_COMMIT = "304b01ea0a02e3510e93a0f136c2be76727f437c"
KANDINSKY_REPO = "https://github.com/kandinskylab/kandinsky-video-sr"
KANDINSKY_COMMIT = "45594943c2929538392ca3bf6272621b6dc7740c"
SEEDVR2_REPO = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler"
SEEDVR2_COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"

_SEEDVR2_VAE = Weight(
    "numz/SeedVR2_comfyUI", "ema_vae_fp16.safetensors", 501324814,
    "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
)
_KANDINSKY = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
_KANDINSKY_Q8 = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF"

MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in (
        ModelSpec(
            key="flashvsr-plus", kind="upscale", title="FlashVSR+ Turbo",
            good_for="Default. One-step streaming diffusion with bounded memory up to 4K.",
            licence="Apache-2.0", source=FLASHVSR_REPO, worker="flashvsr",
            weights=(
                Weight("ruchangyao/FlashVSR_plus", "turbo/dit.safetensors", 5676070392),
                Weight("ruchangyao/FlashVSR_plus", "turbo/lq_proj_in.safetensors", 1151384272),
                Weight("ruchangyao/FlashVSR_plus", "TCDecoder.ckpt", 189018333),
            ),
            warmup=16, blend=6,
        ),
        ModelSpec(
            key="relayvsr", kind="upscale", title="RelayVSR",
            good_for="Stable texture over long shots. Always computes 4x, then resizes to the size you asked for.",
            licence="Apache-2.0", source=RELAYVSR_REPO, worker="relayvsr",
            weights=(
                Weight("kopper/RelayVSR", "wan.safetensors", 10066399024),
                Weight("kopper/RelayVSR", "flash.safetensors", 127759784),
            ),
            warmup=15, blend=6,
        ),
        ModelSpec(
            key="recavsr", kind="upscale", title="ReCaVSR",
            good_for="Fast one-step streaming at exactly the size you ask for, with a small, steady memory need.",
            licence="Apache-2.0", source=RECAVSR_REPO, worker="recavsr",
            weights=(
                Weight("kopper/ReCaVSR", "transformer.safetensors", 10603673624),
                Weight("kopper/ReCaVSR", "flashdecoder.safetensors", 228723776),
                Weight("kopper/ReCaVSR", "prompt.safetensors", 4194392),
            ),
            warmup=13, blend=6,
        ),
        ModelSpec(
            key="recavsr-int8", kind="upscale", title="ReCaVSR (int8)",
            good_for="ReCaVSR with its transformer in 8 bits, for a 16 to 24 GB GPU. Nearly the same picture.",
            licence="Apache-2.0", source=RECAVSR_REPO, worker="recavsr",
            weights=(
                Weight(
                    "paralaif/ReCaVSR-comfy-int8-convrot", "recavsr_transformer_int8_convrot.safetensors", 6266935016,
                ),
                Weight("kopper/ReCaVSR", "flashdecoder.safetensors", 228723776),
                Weight("kopper/ReCaVSR", "prompt.safetensors", 4194392),
            ),
            warmup=13, blend=6, variant_of="recavsr", variant="int8", small_gpu=True,
        ),
        ModelSpec(
            key="kandinsky-vsr", kind="upscale", title="Kandinsky VSR 2.0",
            good_for="Detailed two-step diffusion up to 4K, for finals. Slow. Trained on 24 fps footage.",
            licence="MIT", source=KANDINSKY_REPO, worker="kandinsky",
            weights=(
                Weight(_KANDINSKY, "model_index.json", 359),
                Weight(_KANDINSKY, "scheduler/scheduler_config.json", 231),
                Weight(_KANDINSKY, "transformer/config.json", 1214),
                Weight(_KANDINSKY, "transformer/diffusion_pytorch_model.safetensors", 3187645192),
                Weight(_KANDINSKY, "latent_upscaler/config.json", 2258),
                Weight(_KANDINSKY, "latent_upscaler/diffusion_pytorch_model.safetensors", 7308101968),
                Weight(_KANDINSKY, "vae/config.json", 569),
                Weight(_KANDINSKY, "vae/diffusion_pytorch_model.safetensors", 6955556660),
            ),
            warmup=8, blend=6,
        ),
        ModelSpec(
            key="kandinsky-vsr-q8", kind="upscale", title="Kandinsky VSR 2.0 (Q8)",
            good_for="Kandinsky VSR 2.0 with its transformer in 8 bits, from the same authors, for a 24 GB GPU.",
            licence="MIT", source=KANDINSKY_REPO, worker="kandinsky",
            weights=(
                Weight(_KANDINSKY_Q8, "model_index.json", 359),
                Weight(_KANDINSKY_Q8, "scheduler/scheduler_config.json", 231),
                Weight(_KANDINSKY_Q8, "transformer/config.json", 1214),
                Weight(_KANDINSKY_Q8, "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf", 1517321824),
                Weight(_KANDINSKY_Q8, "latent_upscaler/config.json", 2258),
                Weight(_KANDINSKY_Q8, "latent_upscaler/diffusion_pytorch_model.safetensors", 7308101968),
                Weight(_KANDINSKY_Q8, "vae/config.json", 569),
                Weight(_KANDINSKY_Q8, "vae/diffusion_pytorch_model.safetensors", 3477800286),
            ),
            warmup=8, blend=6, variant_of="kandinsky-vsr", variant="Q8", small_gpu=True,
        ),
        ModelSpec(
            key="seedvr2-3b", kind="upscale", title="SeedVR2 3B",
            good_for="Strong restoration of damaged or heavily compressed footage.",
            licence="Apache-2.0", source=SEEDVR2_REPO, worker="seedvr2",
            weights=(
                Weight(
                    "numz/SeedVR2_comfyUI", "seedvr2_ema_3b_fp16.safetensors", 6783018808,
                    "2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304",
                ),
                _SEEDVR2_VAE,
            ),
            max_output_pixels=2560 * 1440, warmup=4, blend=4,
        ),
        ModelSpec(
            key="seedvr2-7b", kind="upscale", title="SeedVR2 7B",
            good_for="The larger SeedVR2 model. Slowest and most expensive option.",
            licence="Apache-2.0", source=SEEDVR2_REPO, worker="seedvr2",
            weights=(
                Weight(
                    "numz/SeedVR2_comfyUI", "seedvr2_ema_7b_fp16.safetensors", 16479334424,
                    "7b8241aa957606ab6cfb66edabc96d43234f9819c5392b44d2492d9f0b0bbe4a",
                ),
                _SEEDVR2_VAE,
            ),
            max_output_pixels=2560 * 1440, warmup=4, blend=4,
        ),
        ModelSpec(
            key="seedvr2-3b-q8", kind="upscale", title="SeedVR2 3B (Q8)",
            good_for="SeedVR2 3B in 8 bits, for a 24 GB GPU.",
            licence="Apache-2.0", source=SEEDVR2_REPO, worker="seedvr2",
            weights=(
                Weight(
                    "AInVFX/SeedVR2_comfyUI", "seedvr2_ema_3b-Q8_0.gguf", 3660613984,
                    "be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96",
                ),
                _SEEDVR2_VAE,
            ),
            max_output_pixels=2560 * 1440, warmup=4, blend=4, variant_of="seedvr2-3b", variant="Q8", small_gpu=True,
        ),
        ModelSpec(
            key="seedvr2-7b-q4", kind="upscale", title="SeedVR2 7B (Q4)",
            good_for="SeedVR2 7B in 4 bits, for a 24 GB GPU. Expect some loss of quality.",
            licence="Apache-2.0", source=SEEDVR2_REPO, worker="seedvr2",
            weights=(
                Weight(
                    "AInVFX/SeedVR2_comfyUI", "seedvr2_ema_7b-Q4_K_M.gguf", 4758306592,
                    "db9cb2ad90ebd40d2e8c29da2b3fc6fd03ba87cd58cbadceccca13ad27162789",
                ),
                _SEEDVR2_VAE,
            ),
            max_output_pixels=2560 * 1440, warmup=4, blend=4, variant_of="seedvr2-7b", variant="Q4", small_gpu=True,
        ),
        ModelSpec(
            key="realesrgan", kind="upscale", title="Real-ESRGAN x4plus",
            good_for="Per-frame GAN on a small GPU. No temporal model, so fine texture can flicker.",
            licence="BSD-3-Clause", source="https://github.com/xinntao/Real-ESRGAN", worker="frames",
            weights=(Weight("Comfy-Org/Real-ESRGAN", "RealESRGAN_x4plus.safetensors", 66857836),),
        ),
        ModelSpec(
            key="lanczos", kind="upscale", title="Lanczos",
            good_for="Plain resize without AI, on CPU. For comparisons and for testing the pipeline.",
            licence="none needed", source="https://ffmpeg.org", worker="cpu",
        ),
        ModelSpec(
            key="vividface", kind="faces", title="VividFace",
            good_for="Face restoration made for video: one diffusion step over up to 81 frames at a time.",
            licence="Apache-2.0", source="https://github.com/shulianz/VividFace", worker="faces",
            weights=(
                Weight("shulianz/VividFace", "vividface.ckpt", 2838254976),
                Weight("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "vae/config.json", 724),
                Weight("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "vae/diffusion_pytorch_model.safetensors", 507591892),
                Weight(
                    "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", 232589,
                    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                ),
            ),
            warmup=8, blend=6,
        ),
        ModelSpec(
            key="rife", kind="interpolate", title="RIFE 4.25",
            good_for="Frame-rate conversion to any target rate, with shot cuts kept sharp.",
            licence="MIT", source="https://github.com/hzwer/Practical-RIFE", worker="frames",
            weights=(Weight("Upsampler/rife-4-25", "flownet.pkl", 24636301),),
        ),
    )
}


def weights_dir(root: str | Path, model: str) -> Path:
    return Path(root) / model


def missing_weights(root: str | Path, model: str) -> list[Weight]:
    base = weights_dir(root, model)
    return [
        w for w in MODELS[model].weights
        if not (base / w.filename).is_file() or (base / w.filename).stat().st_size != w.size
    ]


def download_weights(root: str | Path, model: str) -> list[str]:
    """Fetch and verify the weights of one model. Files already in place are left alone."""
    from huggingface_hub import hf_hub_download

    base = weights_dir(root, model)
    fetched = []
    for weight in missing_weights(root, model):
        path = Path(hf_hub_download(weight.repo, weight.filename, local_dir=base))
        problem = None
        if path.stat().st_size != weight.size:
            problem = f"is {path.stat().st_size} bytes, expected {weight.size}"
        elif weight.sha256 and _sha256(path) != weight.sha256:
            problem = "does not match its published SHA-256"
        if problem:
            os.unlink(path)
            raise RuntimeError(f"{weight.repo}/{weight.filename} {problem}; the file was removed")
        fetched.append(weight.filename)
    if model == "vividface":
        from .backends.vividface import PROMPT, build_prompt

        if not (base / PROMPT).is_file():
            build_prompt(base / PROMPT)
            fetched.append(PROMPT)
    return fetched


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()
