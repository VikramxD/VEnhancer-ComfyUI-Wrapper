"""Copy the inference code of FlashVSR+ into vsr/vendor/flashvsr_plus.

    git clone https://github.com/OpenImagingLab/FlashVSR_Plus && python scripts/vendor_flashvsr.py FlashVSR_Plus

Upstream's packages are called ``models`` and ``inference``, names that clash with
other custom nodes, so every absolute import becomes a relative one. Parts that need
OpenCV, or that this project does not use, are left out.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

COMMIT = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
TARGET = Path(__file__).resolve().parents[1] / "vsr" / "vendor" / "flashvsr_plus"
NOTICE = (
    "# From FlashVSR+ (https://github.com/OpenImagingLab/FlashVSR_Plus), Apache-2.0.\n"
    "# Changed by scripts/vendor_flashvsr.py: {what}.\n"
)
FILES = [
    "models/attention.py", "models/blocks.py", "models/conditioning.py", "models/config.py", "models/dit.py",
    "models/embeddings.py", "models/factory.py", "models/attention_backends/__init__.py",
    "models/attention_backends/kernels.py", "models/attention_backends/sparse.py",
    "model_io/__init__.py", "model_io/io.py",
    "inference/config.py", "inference/hardware.py", "inference/presets.py", "inference/randomness.py",
    "inference/decoders/base.py", "inference/decoders/factory.py", "inference/decoders/tiny.py",
    "inference/decoders/tiny_model.py",
    "inference/loading/__init__.py", "inference/loading/loader.py", "inference/loading/model_bundle.py",
    "inference/postprocessing/__init__.py", "inference/postprocessing/color_correction.py",
    "inference/preprocessing/padding.py", "inference/preprocessing/stream.py",
    "inference/runners/__init__.py", "inference/runners/base.py", "inference/runners/stream.py",
    "inference/streaming/__init__.py", "inference/streaming/memory_policy.py", "inference/streaming/state.py",
]
KERNEL = "operators/flashvsr_attn/flashvsr_attn"
KERNEL_FILES = ["layout.py", "reference.py", "triton_kernel.py"]
# Package files that would import the parts left out.
PACKAGES = {
    "__init__.py": "",
    "models/__init__.py": (
        "from .config import (\n    AttentionConfig,\n    BlockReplacementConfig,\n    CausalAttentionConfig,\n"
        "    FlashVSRModelConfig,\n    LQProjectionConfig,\n    SlidingAttentionConfig,\n    SparseAttentionConfig,\n)\n"
        "from .factory import build_model\n"
    ),
    "inference/__init__.py": "",
    "inference/decoders/__init__.py": (
        "from .base import DecodeResult, Decoder\nfrom .factory import build_decoder\nfrom .tiny import TinyDecoder\n"
    ),
    "inference/preprocessing/__init__.py": (
        "from .padding import repeat_last_frame, truncate_video_frames\nfrom .stream import TemporalVideoStream\n"
    ),
    "flashvsr_attn/__init__.py": "",
}
EDITS = {
    "models/attention.py": [
        # vsr/models/sparse_attention.py picks Triton, or plain PyTorch where Triton is missing.
        ("from flashvsr_attn import", "from ....models.sparse_attention import"),
    ],
    "inference/decoders/factory.py": [
        ("from .vae import VAEDecoder\n", ""),
        (
            "        return VAEDecoder(\n            module,\n            tiled=config.tiled,\n"
            "            tile_size=config.tile_size,\n            tile_stride=config.tile_stride,\n        )\n",
            '        raise NotImplementedError("only the tiny decoder is included")\n',
        ),
    ],
}


def relative(text: str, name: str) -> str:
    dots = "." * (name.count("/") + 1)
    return re.sub(r"^(\s*from )(models|inference|model_io)\b", rf"\g<1>{dots}\2", text, flags=re.M)


def write(name: str, text: str, what: str) -> None:
    path = TARGET / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(NOTICE.format(what=what) + text, encoding="utf-8")


def main(checkout: Path) -> None:
    import torch
    from safetensors.torch import save_file

    head = subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    if head.stdout.strip() != COMMIT:
        sys.exit(f"expected {COMMIT}, found {head.stdout.strip()}; check it out, or update COMMIT")
    shutil.rmtree(TARGET, ignore_errors=True)
    for name in FILES:
        source = (checkout / name).read_text(encoding="utf-8")
        text = relative(source, name)
        for old, new in EDITS.get(name, []):
            if old not in text:
                sys.exit(f"{name} no longer contains {old!r}")
            text = text.replace(old, new)
        write(name, text, "imports made relative" if text != source else "nothing but this notice")
    for name in KERNEL_FILES:
        write(f"flashvsr_attn/{name}", (checkout / KERNEL / name).read_text(encoding="utf-8"), "nothing but this notice")
    for name, text in PACKAGES.items():
        write(name, text, "shortened to what this project uses")
    shutil.copyfile(checkout / "LICENSE", TARGET / "LICENSE")

    # The prompt embedding is zero after its last token; store only the rows in use.
    prompt = torch.load(checkout / "prompt_tensor/posi_prompt.pth", map_location="cpu", weights_only=True)[0]
    used = int(prompt.float().abs().sum(-1).nonzero().max()) + 1
    save_file({"prompt": prompt[:used].clone()}, TARGET / "prompt.safetensors")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
