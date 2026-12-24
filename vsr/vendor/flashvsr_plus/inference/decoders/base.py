# From FlashVSR+ (https://github.com/OpenImagingLab/FlashVSR_Plus), Apache-2.0.
# Changed by scripts/vendor_flashvsr.py: nothing but this notice.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch


@dataclass
class DecodeResult:
    video: torch.Tensor
    state: Any = None


class Decoder(Protocol):
    def decode(
        self,
        latents: torch.Tensor,
        *,
        lq_video: torch.Tensor | None = None,
        state: Any = None,
        stream: bool = False,
    ) -> DecodeResult: ...

    def reset(self) -> None: ...

