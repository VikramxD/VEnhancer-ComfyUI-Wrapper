"""ReCaVSR: one diffusion step per block of eight frames, with a rolling cache of earlier frames."""

from __future__ import annotations

import math
import os
import sys
from itertools import islice
from pathlib import Path

from .base import Upscaler, code_dir, link_files


class ReCaVSR(Upscaler):
    def load(self) -> None:
        self.check_weights()
        code = Path(code_dir("RECAVSR", "/opt/recavsr"))
        sys.path.insert(0, str(code))
        from recavsr_infer.runtime.decoder import load_decoder
        from recavsr_infer.weights import load_model
        from safetensors.torch import load_file

        # Upstream reads its JSON files from the weights folder but ships them with the code.
        transformer = self.spec.weights[0].filename
        files = {w.filename: self.weights / w.filename for w in self.spec.weights}
        files.update({path.name: path for path in (code / "checkpoints").glob("*.json")})
        self._folder = link_files(files)
        folder = Path(self._folder.name)
        int8 = self.spec.variant == "int8"
        self._model = load_int8(folder, transformer, self.device) if int8 else load_model(folder, device=self.device)
        self._decoder = load_decoder(
            folder, device=self.device, decoder="flashdecoder",
            checkpoint_path=folder / "flashdecoder.safetensors",
        )
        self._prompt = load_file(folder / "prompt.safetensors")["positive"]
        # Compiling costs minutes per container and output size, so it only pays off on long jobs.
        # The int8 kernels are already compiled, and torch.compile cannot trace them.
        self._compile = not int8 and os.environ.get("VIDEOSERVE_RECAVSR_COMPILE", "0") == "1"
        self._sessions: dict = {}

    def process(self, frames, count, src, dst, options, emit):
        import cv2
        import numpy as np
        from recavsr_infer.runtime.flashdecoder import decode_block
        from recavsr_infer.video import block_schedule, prepare_block

        width, height = compute_size(src, dst, self.low_memory)
        transformer, decoder = self._start(height, width, options["seed"])
        for _, valid, block in block_schedule(count):
            chunk = np.stack([
                cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                for frame in islice(frames, valid)
            ])
            # Already at the output size: this call normalises and pads in time and space.
            lq = prepare_block(chunk, 0, valid, block, device=self.device, scale=1)
            for decoded in decode_block(decoder, transformer.step(lq), lq):
                rgb = decoded[0, :, :valid, :height, :width].transpose(0, 1)
                valid -= rgb.shape[0]
                if rgb.shape[0]:
                    emit(rgb.float().add(1).mul(0.5))
            if valid:
                raise RuntimeError(f"ReCaVSR returned {valid} frames too few")

    def _start(self, height: int, width: int, seed: int):
        """Sessions with an empty history. The last pair is reused, which keeps compiled code."""
        import torch
        from recavsr_infer.runtime.cache import FixedKVCache
        from recavsr_infer.runtime.constants import SPATIAL_TOKEN_STRIDE as STRIDE
        from recavsr_infer.runtime.decoder import create_decoder_session
        from recavsr_infer.runtime.transformer import TransformerSession

        padded = height + -height % STRIDE, width + -width % STRIDE
        if padded not in self._sessions:
            self._sessions.clear()
            self._sessions[padded] = (
                TransformerSession(self._model, self._prompt, *padded, seed=seed, compile_blocks=self._compile),
                create_decoder_session(self._decoder, compile_decoder=self._compile),
            )
        transformer, decoder = self._sessions[padded]
        router = self._model._static_kv_router
        transformer.caches = [
            FixedKVCache(
                action, initial=router.anchor_initial_index, stride=router.anchor_stride_latents,
                anchors=router.anchor_capacity_latents,
            )
            for action in router.layer_actions
        ]
        transformer.lq_state = self._model.lq_proj.create_streaming_state()
        transformer.generator = torch.Generator(device=transformer.device).manual_seed(seed)
        transformer.latent_offset, transformer.previous_latents = 0, None
        decoder.state = self._decoder.init_state()
        return transformer, decoder


def load_int8(folder: Path, transformer: str, device: str):
    """What upstream's ``load_model`` does, for a file whose large linear layers are int8."""
    import json

    import torch
    from recavsr_infer.weights import make_model
    from safetensors.torch import load_file

    from .int8 import install

    model = make_model(json.loads((folder / "model_config.json").read_text()), meta=True)
    state = load_file(folder / transformer)
    if not install(model, state):
        raise ValueError(f"{transformer} has no int8 layers")
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)


def compute_size(src: tuple[int, int], dst: tuple[int, int], low_memory: bool) -> tuple[int, int]:
    """The size the model works at: the output size, or half its pixels after an out-of-memory error."""
    if not low_memory:
        return dst
    # Never below the source, unless the output itself is that small.
    shrink = max(math.sqrt(0.5), min(1.0, src[0] / dst[0]))
    return round(dst[0] * shrink), round(dst[1] * shrink)
