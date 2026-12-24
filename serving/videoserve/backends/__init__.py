"""Model adapters. Each module imports its model code only inside ``load``."""

from __future__ import annotations

from importlib import import_module

from ..registry import MODELS

_CLASSES = {
    "flashvsr-plus": ("flashvsr_plus", "FlashVSRPlus"),
    "relayvsr": ("relayvsr", "RelayVSR"),
    "recavsr": ("recavsr", "ReCaVSR"),
    "kandinsky-vsr": ("kandinsky", "KandinskyVSR"),
    "seedvr2-3b": ("seedvr2", "SeedVR2"),
    "seedvr2-7b": ("seedvr2", "SeedVR2"),
    "realesrgan": ("realesrgan", "RealESRGAN"),
    "vividface": ("vividface", "VividFace"),
    "rife": ("rife", "RIFE"),
}


def create(model: str, weights_root):
    module, name = _CLASSES[MODELS[model].variant_of or model]
    return getattr(import_module(f"{__name__}.{module}"), name)(model, weights_root)
