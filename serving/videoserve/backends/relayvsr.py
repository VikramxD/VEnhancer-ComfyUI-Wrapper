"""RelayVSR: a large model paints keyframes, a small one carries them to the frames between."""

from __future__ import annotations

import math
import sys

from .base import Upscaler, code_dir

FACTOR = 4
WINDOW = 16


class RelayVSR(Upscaler):
    def load(self) -> None:
        self.check_weights()
        sys.path.insert(0, code_dir("RELAYVSR", "/opt/relayvsr"))
        import torch
        from refvsr_inference.checkpoints import load_checkpoints

        self._wan, self._flash = load_checkpoints(
            self.weights / "wan.safetensors", self.weights / "flash.safetensors",
            device=self.device, dtype=torch.bfloat16,
        )

    def process(self, frames, count, src, dst, options, emit):
        import torch
        import torch.nn.functional as F
        from refvsr_inference.models.wan.sampling import WanVSRPipeline
        from refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame

        device, dtype = torch.device(self.device), torch.bfloat16
        # The model always multiplies by four. Shrink the input only when that would
        # exceed what it was built for (or, after an out-of-memory error, the output size).
        limit = min(self.spec.max_output_pixels, dst[0] * dst[1]) if self.low_memory else self.spec.max_output_pixels
        shrink = min(1.0, math.sqrt(limit / (FACTOR * FACTOR * src[0] * src[1])))
        size = max(16, round(src[1] * shrink)), max(16, round(src[0] * shrink))

        sampler = WanVSRPipeline(
            scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
            sampling={
                "execution_mode": "streaming", "num_inference_steps": 1, "timesteps": [1000],
                "guidance_scale": 1.0, "seed": options["seed"],
                "kv_cache_window_size": self._wan.temporal_context_frames,
            },
        )
        sampler.prepare_streaming(
            model=self._wan, prompt_embeds=self._wan.prompt_embeds, device=device, compute_dtype=dtype
        )
        stream = CollaborativeFrameStream(
            wan_model=self._wan, flash_model=self._flash, wan_pipeline=sampler,
            prompt_embeds=self._wan.prompt_embeds, device=device, compute_dtype=dtype,
            window_size=WINDOW, seed=options["seed"],
        )

        def packets():
            for index, frame in enumerate(frames):
                x = torch.from_numpy(frame).to(device, non_blocking=True).permute(2, 0, 1)
                if size != tuple(x.shape[-2:]):
                    x = F.interpolate(x[None].float(), size, mode="bicubic", antialias=True)
                    x = x.round_().clamp_(0, 255).to(torch.uint8)[0]
                yield InputFrame(index, x)

        for result in stream.frames(packets()):
            emit(result.rgb.float().add_(1).mul_(0.5))
