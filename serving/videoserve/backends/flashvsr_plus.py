"""FlashVSR+ Turbo, driven through its streaming runner."""

from __future__ import annotations

import sys
from dataclasses import replace
from itertools import islice

from .base import Upscaler, code_dir

GRID = 128  # the attention windows need both sides to be a multiple of this
DECODE_EVERY = 28  # latent frames per decode: bounds host memory whatever the clip length
KEEP_RESIDENT_BYTES = 40 * 1024**3


class FlashVSRPlus(Upscaler):
    def load(self) -> None:
        self.check_weights()
        root = code_dir("FLASHVSR", "/opt/flashvsr_plus")
        sys.path.insert(0, root)
        import inference.runners.stream as stream
        import torch
        from inference.loading import ModelPaths, build_model_bundle
        from inference.presets import stream_config_for_mode

        self._stream = stream
        self._swap = (stream._offload_dit, stream._restore_dit)
        self._configs = {
            motion: stream_config_for_mode(
                "turbo", device=self.device, decode_every=DECODE_EVERY, temporal_compression=compression
            )
            for motion, compression in (("normal", 4), ("high", 2))
        }
        paths = ModelPaths(
            dit=str(self.weights / "turbo/dit.safetensors"),
            lq_projection=str(self.weights / "turbo/lq_proj_in.safetensors"),
            context=f"{root}/prompt_tensor/posi_prompt.pth",
            tiny_decoder=str(self.weights / "TCDecoder.ckpt"),
        )
        self._bundle = build_model_bundle(self._configs["normal"], paths)
        self._roomy = torch.cuda.get_device_properties(self.device).total_memory >= KEEP_RESIDENT_BYTES

    def process(self, frames, count, src, dst, options, emit):
        import torch
        import torch.nn.functional as F
        from inference.config import TEMPORAL_DOWNSAMPLE
        from inference.preprocessing import TemporalVideoStream

        config = replace(self._configs[options.get("motion", "normal")], seed=options["seed"])
        if self.low_memory:
            config = replace(config, stream_cache_offload_mode="always", stream_ffn_chunk_tokens=32768)

        # Upstream moves the transformer to host memory and back around every
        # decode, to fit 24 GB cards. With 40 GB or more that is wasted transfer.
        resident = self._roomy and not self.low_memory
        self._stream._offload_dit, self._stream._restore_dit = (
            ((lambda *_: torch.cuda.empty_cache()), (lambda *_: None)) if resident else self._swap
        )

        out_w, out_h = dst
        pad = (0, -out_w % GRID, 0, -out_h % GRID)

        def chunks():
            first, size = True, DECODE_EVERY * config.temporal_compression
            while batch := list(islice(frames, size + first)):
                first = False
                prepared = []
                for frame in batch:
                    x = torch.from_numpy(frame).to(self.device, non_blocking=True).permute(2, 0, 1)[None].float()
                    if (out_h, out_w) != tuple(x.shape[-2:]):
                        x = F.interpolate(x, (out_h, out_w), mode="bicubic", antialias=True).clamp_(0, 255)
                    x = F.pad(x, pad, mode="replicate").div_(127.5).sub_(1)
                    # Half precision halves the host-side frame buffer; the model runs in bf16 anyway.
                    prepared.append(x.half().cpu())
                yield torch.stack(prepared, dim=2)

        class Sink:
            @staticmethod
            def append(video):
                # One frame at a time keeps the GPU copy of a decoded 4K chunk small.
                for index in range(video.shape[2]):
                    frame = video[:, :, index, :out_h, :out_w].to(self.device, non_blocking=True)
                    emit(frame.float().add_(1).mul_(0.5))

        source = TemporalVideoStream(chunks(), config.temporal_compression, TEMPORAL_DOWNSAMPLE)
        try:
            self._stream.StreamRunner(config, self._bundle).run(source, None, segment_writer=Sink)
        finally:
            source.close()
            # An error between offload and restore would leave the transformer on the host.
            self._bundle.denoiser.to(self.device)
