"""Build training pairs: sharp clips, and two half-size versions of each with different damage.

``codec``      shrink -> H.264                        ordinary compression
``generated``  shrink -> Wan encode/decode -> H.264   what a video generator's decoder leaves behind

Both versions of a clip use the same shrinking and the same H.264 quality, so the Wan step is the only difference.
"""

import re
import subprocess
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DATASET = "Phips/BODY-video-sr-natural"  # labelled Apache-2.0; see README.md before publishing any weights
VAE = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
FRAMES = 33  # Wan's encoder takes 4n + 1 frames
CUT = 40  # mean change between frames (0-255) that counts as a scene cut
KINDS = ("codec", "generated")
# ffmpeg's default colour conversion rounds down, which would darken every clip slightly.
EXACT = "scale=flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"


def split(scene: str) -> str:
    """The rule from the dataset card. Whole scenes go to one side."""
    return "val" if zlib.crc32(scene.encode()) % 10 == 0 else "train"


def pick(paths: list[str], train: int, val: int) -> dict[str, list[str]]:
    """Choose scenes and the middle FRAMES consecutive frames of each."""
    scenes = defaultdict(list)
    for path in paths:
        if match := re.search(r"([^/]+)_Frame(\d+)\.jpg$", path):
            scenes[match[1]].append((int(match[2]), path))
    left, chosen = {"train": train, "val": val}, {}
    for scene in sorted(scenes, key=lambda s: zlib.crc32(s[::-1].encode())):  # fixed order, mixed across the dataset
        frames = sorted(scenes[scene])
        start = (len(frames) - FRAMES) // 2
        part = frames[max(start, 0) :][:FRAMES]
        if start < 0 or part[-1][0] - part[0][0] != FRAMES - 1 or not left[split(scene)]:
            continue
        left[split(scene)] -= 1
        chosen[scene] = [path for _, path in part]
    return chosen


def fetch(path: str) -> str:
    from huggingface_hub import hf_hub_download

    for attempt in range(6):
        try:
            return hf_hub_download(DATASET, path, repo_type="dataset")
        except Exception:
            if attempt == 5:
                raise
            time.sleep(10 * 2**attempt)  # Hugging Face limits how fast anonymous users can download


def download(out: Path, train: int, val: int) -> int:
    """Save each chosen clip as out/<split>/<scene>/sharp.npy, uint8 (T, H, W, 3)."""
    from huggingface_hub import HfApi
    from PIL import Image

    files = [f.path for f in HfApi().list_repo_tree(DATASET, "hr", repo_type="dataset", recursive=True)]
    saved = 0
    with ThreadPoolExecutor(8) as pool:
        for scene, paths in pick(files, train, val).items():
            target = out / split(scene) / scene / "sharp.npy"
            if not target.exists():
                clip = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in pool.map(fetch, paths)])
                clip = crop(clip)
                if has_cut(clip):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                np.save(target, clip)
            saved += 1
    return saved


def crop(clip: np.ndarray) -> np.ndarray:
    """Trim to multiples of 16, so that the half-size clip fits Wan's 8-pixel grid."""
    h, w = (n // 16 * 16 for n in clip.shape[1:3])
    top, left = (clip.shape[1] - h) // 2, (clip.shape[2] - w) // 2
    return clip[:, top : top + h, left : left + w]


def has_cut(clip: np.ndarray) -> bool:
    small = clip[:, ::8, ::8].astype(np.float32).mean(-1)
    return bool((np.abs(np.diff(small, axis=0)).mean((1, 2)) > CUT).any())


def shrink(clip: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(clip).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, scale_factor=0.5, mode="bicubic", antialias=True, align_corners=False)
    return x.clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy()


def h264(clip: np.ndarray, crf: int) -> np.ndarray:
    """Compress and decompress a whole clip, so the damage moves the way real compression does."""
    _, h, w, _ = clip.shape
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    command = ["ffmpeg", "-v", "error", *raw, "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-vf", EXACT]
    command += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-f", "matroska", "-"]
    video = subprocess.run(command, input=clip.tobytes(), stdout=subprocess.PIPE, check=True).stdout
    command = ["ffmpeg", "-v", "error", "-i", "-", "-vf", EXACT, *raw, "-"]
    out = subprocess.run(command, input=video, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(clip.shape)


def load_vae():
    from diffusers import AutoencoderKLWan

    return AutoencoderKLWan.from_pretrained(VAE, subfolder="vae", torch_dtype=torch.float32).cuda().eval()


@torch.inference_mode()
def through_vae(vae, clip: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(clip).to(vae.device).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    with torch.autocast(vae.device.type, torch.bfloat16):
        y = vae.decode(vae.encode(x).latent_dist.mode()).sample
    return ((y[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()


def damage(folder: Path, vae) -> None:
    """Add codec.npy and generated.npy beside sharp.npy."""
    small = shrink(np.load(folder / "sharp.npy"))
    crf = 18 + zlib.crc32(folder.name.encode()) % 11  # 18 to 28, fixed per clip
    np.save(folder / "codec.npy", h264(small, crf))
    np.save(folder / "generated.npy", h264(through_vae(vae, small), crf))
