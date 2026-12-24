# From FlashVSR+ (https://github.com/OpenImagingLab/FlashVSR_Plus), Apache-2.0.
# Changed by scripts/vendor_flashvsr.py: shortened to what this project uses.
from .config import (
    AttentionConfig,
    BlockReplacementConfig,
    CausalAttentionConfig,
    FlashVSRModelConfig,
    LQProjectionConfig,
    SlidingAttentionConfig,
    SparseAttentionConfig,
)
from .factory import build_model
