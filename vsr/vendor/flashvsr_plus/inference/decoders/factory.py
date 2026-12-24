# From FlashVSR+ (https://github.com/OpenImagingLab/FlashVSR_Plus), Apache-2.0.
# Changed by scripts/vendor_flashvsr.py: imports made relative.
from __future__ import annotations

from ..config import DecoderConfig

from .tiny import TinyDecoder


def build_decoder(config: DecoderConfig, module):
    config.validate()
    if config.kind == "vae":
        raise NotImplementedError("only the tiny decoder is included")
    return TinyDecoder(
        module,
        parallel=False,
        parallel_mode=config.tiny_decoder_parallel_mode,
        channels_last=config.tiny_decoder_channels_last,
    )
