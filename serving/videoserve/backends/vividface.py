"""VividFace: one-step diffusion for faces in video, on top of Wan2.1 1.3B.

The published repository lacks its model definitions, so this uses the same
Wan2.1 architecture from diffusers. The steps follow upstream's inference script
(github.com/shulianz/VividFace, Apache-2.0): encode, one prediction at timestep
400 with an empty prompt, subtract, decode, all at 512x512.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .. import faces
from .base import Upscaler

log = logging.getLogger(__name__)

SIZE = 512
TIMESTEP = 400.0
WINDOW, OVERLAP = 81, 8
PROMPT = "empty_prompt.npy"
TEXT_ENCODER = ("Wan-AI/Wan2.1-T2V-1.3B", "models_t5_umt5-xxl-enc-bf16.pth")
DETECT_SIDE = 960
CONFIDENCE = 0.7
WAN_1_3B = dict(
    patch_size=(1, 2, 2), num_attention_heads=12, attention_head_dim=128, in_channels=16, out_channels=16,
    text_dim=4096, freq_dim=256, ffn_dim=8960, num_layers=30, cross_attn_norm=True,
    qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024,
)


class VividFace(Upscaler):
    def load(self) -> None:
        self.check_weights()
        import torch
        from diffusers import AutoencoderKLWan

        dtype = torch.bfloat16
        state = torch.load(self.weights / "vividface.ckpt", map_location="cpu", weights_only=True, mmap=True)
        self._dit = build_transformer(state, WAN_1_3B).to(self.device, dtype).eval()
        self._vae = AutoencoderKLWan.from_pretrained(self.weights / "vae", torch_dtype=dtype).to(self.device).eval()
        prompt = torch.from_numpy(np.load(self.weights / PROMPT, allow_pickle=False))
        self._context = torch.zeros(1, 512, prompt.shape[-1], dtype=dtype, device=self.device)
        self._context[0, 0] = prompt.to(self.device, dtype)

    def process(self, frames, count, src, dst, options, emit):
        raise NotImplementedError("VividFace needs several passes over the frames; use restore")

    def restore(self, read, *, count: int, size: tuple[int, int], cuts, options: dict, emit) -> None:
        """Emit ``count`` frames with their faces restored.

        ``read(size)`` opens the same frames again, scaled if a size is given. Boxes
        are smoothed over time, so the crops are only known after a full pass.
        """
        import torch

        tracks = faces.track_faces(self._detect(read, size), cuts, size)
        log.info("%d face tracks in %d frames", len(tracks), count)
        crops = [np.empty((len(t.regions), 3, SIZE, SIZE), np.uint8) for t in tracks]
        if tracks:
            with read(None) as frames:
                for index, frame in enumerate(frames):
                    here = [(t, c) for t, c in zip(tracks, crops, strict=True) if t.start <= index < t.stop]
                    if here:
                        image = self._image(frame)
                        for track, store in here:
                            part = faces.crop(image, track.regions[index - track.start], SIZE)
                            store[index - track.start] = _to_bytes(part)
        for store in crops:
            self._restore_track(store)
        with read(None) as frames:
            for index, frame in enumerate(frames):
                original = self._image(frame)
                image = original.clone()
                for track, store in zip(tracks, crops, strict=True):
                    if track.start <= index < track.stop:
                        region = track.regions[index - track.start]
                        before = faces.crop(original, region, SIZE)
                        after = torch.from_numpy(store[index - track.start]).to(self.device).float() / 255
                        faces.paste(image, original, region, before, after, options["strength"])
                emit(image[None])

    def _image(self, frame: np.ndarray):
        import torch

        return torch.from_numpy(frame).to(self.device).permute(2, 0, 1).float() / 255

    def _detect(self, read, size: tuple[int, int]) -> list:
        import cv2

        scale = min(1.0, DETECT_SIDE / max(size))
        small = (max(2, round(size[0] * scale)), max(2, round(size[1] * scale)))
        detector = cv2.FaceDetectorYN.create(
            str(self.weights / "face_detection_yunet_2023mar.onnx"), "", small, score_threshold=CONFIDENCE
        )
        found = []
        with read(small if small != tuple(size) else None) as frames:
            for frame in frames:
                rows = detector.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))[1]
                back = (size[0] / small[0], size[1] / small[1]) * 2
                found.append([] if rows is None else [tuple(r[:4] * back) for r in rows])
        return found

    def _restore_track(self, store: np.ndarray) -> None:
        """Replace a track's crops with restored ones, cross-fading where windows overlap."""
        import torch

        size = 33 if self.low_memory else WINDOW
        written, tail = 0, None
        for start, stop in faces.windows(len(store), size, OVERLAP):
            shared = written - start
            # Read before writing: the overlap must be computed from the source, not the result.
            clip = np.concatenate([tail[len(tail) - shared:], store[written:stop]]) if shared else store[start:stop]
            tail = clip.copy()
            result = self._run_clip(torch.from_numpy(np.ascontiguousarray(clip)).to(self.device))
            if shared:
                ramp = (torch.arange(1, shared + 1, device=self.device) / (shared + 1)).view(-1, 1, 1, 1)
                previous = torch.from_numpy(store[start:written]).to(self.device).float() / 255
                result[:shared] = torch.lerp(previous, result[:shared], ramp)
            store[start:stop] = _to_bytes(result)
            written = stop

    def _run_clip(self, clip):
        """uint8 ``[T, 3, 512, 512]`` to restored float frames in 0..1."""
        import torch

        count = len(clip)
        video = clip.float().div_(127.5).sub_(1)
        extra = (1 - count) % 4  # the video encoder takes 4n+1 frames
        if extra:
            video = torch.cat([video, video[-1:].expand(extra, -1, -1, -1)])
        dtype = self._context.dtype
        video = video.permute(1, 0, 2, 3)[None].to(dtype)
        config = self._vae.config
        mean = torch.tensor(config.latents_mean, device=self.device, dtype=dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(config.latents_std, device=self.device, dtype=dtype).view(1, -1, 1, 1, 1)
        latents = (self._vae.encode(video).latent_dist.mode() - mean) / std
        step = torch.full((1,), TIMESTEP, device=self.device)
        change = self._dit(latents, step, self._context, return_dict=False)[0]
        restored = self._vae.decode((latents - change) * std + mean, return_dict=False)[0]
        return restored[0].permute(1, 0, 2, 3)[:count].float().add_(1).div_(2).clamp_(0, 1)


def _to_bytes(x) -> np.ndarray:
    import torch

    return (x * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


def build_transformer(state: dict, config: dict):
    """The diffusers Wan transformer with weights in Wan's original naming."""
    import torch
    from diffusers import WanTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    with torch.device("meta"):
        model = WanTransformer3DModel(**config)
    model.load_state_dict(convert_wan_transformer_to_diffusers(dict(state)), assign=True)
    # The rotary table is not in the checkpoint and has no values on the meta device.
    model.rope = type(model.rope)(config["attention_head_dim"], config["patch_size"], config["rope_max_seq_len"])
    return model


def empty_prompt(state: dict):
    """What Wan's text encoder returns for an empty prompt.

    That prompt is a single end-of-text token, which can only attend to itself, so
    attention reduces to its value and output projections. This avoids an 11 GB
    model at run time for one constant vector.
    """
    import torch
    import torch.nn.functional as F

    def weight(name):
        return state[f"{name}.weight"].float()

    def norm(x, name):
        return x * torch.rsqrt(x.pow(2).mean() + 1e-6) * weight(name)

    x = state["token_embedding.weight"][1].float()
    layer = 0
    while f"blocks.{layer}.norm1.weight" in state:
        block = f"blocks.{layer}"
        x = x + weight(f"{block}.attn.o") @ (weight(f"{block}.attn.v") @ norm(x, f"{block}.norm1"))
        y = norm(x, f"{block}.norm2")
        gate = F.gelu(weight(f"{block}.ffn.gate.0") @ y, approximate="tanh")
        x = x + weight(f"{block}.ffn.fc2") @ ((weight(f"{block}.ffn.fc1") @ y) * gate)
        layer += 1
    return norm(x, "norm")


def build_prompt(target: Path) -> None:
    """Download the text encoder to a temporary folder and keep only the empty prompt's embedding."""
    import tempfile
    import zipfile

    import torch
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix="text-encoder-") as folder:
        path = hf_hub_download(*TEXT_ENCODER, local_dir=folder)
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
        with torch.inference_mode():
            prompt = empty_prompt(state).numpy()
        del state
    if not np.isfinite(prompt).all():
        raise RuntimeError("the empty prompt embedding is not finite")
    partial = target.with_name("partial-" + target.name)
    np.save(partial, prompt)
    partial.replace(target)
