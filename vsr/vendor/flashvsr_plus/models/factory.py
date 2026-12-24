# From FlashVSR+ (https://github.com/OpenImagingLab/FlashVSR_Plus), Apache-2.0.
# Changed by scripts/vendor_flashvsr.py: nothing but this notice.
from .config import FlashVSRModelConfig
from .dit import FlashVSRDiT


def build_model(config: FlashVSRModelConfig) -> FlashVSRDiT:
    config.validate()
    return FlashVSRDiT(config)
