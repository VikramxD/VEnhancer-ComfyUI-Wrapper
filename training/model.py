"""T-NERVE, the 2x video upscaler this experiment starts from.

Same network and weight names as tnerve_arch.py in https://huggingface.co/Phips/T-NERVE (Apache-2.0),
reduced to what training and inference need.
"""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

REPO = "Phips/T-NERVE"
FILE = "pretrains/2x_TNERVE_natural.safetensors"  # made for lightly compressed clips, the closest to generated ones
SHA256 = "a066c08ba5d5ec28bafc4d291e3d29b2ebf101f85ecd9a5d44f354ace63bc196"
WINDOW = 13
SCALE = 2


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


class TNerve(nn.Module):
    """(B, 13, 3, H, W) in [0, 1] -> the middle frame at twice the size, (B, 3, 2H, 2W)."""

    def __init__(self, dim=64, blocks=24):
        super().__init__()
        self.stem = nn.Conv2d(3 * WINDOW, dim, 5, padding=2, bias=False)
        self.blocks = nn.Sequential(*[Block(dim) for _ in range(blocks)])
        self.upsampler = nn.Sequential(nn.Conv2d(dim, 3 * SCALE**2, 3, padding=1, bias=False), nn.PixelShuffle(SCALE))

    def forward(self, x):
        features = self.stem(x.flatten(1, 2))
        base = F.interpolate(x[:, WINDOW // 2], scale_factor=SCALE, mode="bicubic", align_corners=False)
        return base + self.upsampler(features + self.blocks(features))


def load(path) -> TNerve:
    from safetensors.torch import load_file

    net = TNerve()
    net.load_state_dict(load_file(path))
    return net


def download() -> str:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE)
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise RuntimeError(f"{REPO}/{FILE} has changed since this experiment was planned")
    return path


def windows(count: int) -> torch.Tensor:
    """Frame numbers of the window around each frame; the first and last frames repeat at the ends."""
    offsets = torch.arange(WINDOW) - WINDOW // 2
    return (torch.arange(count)[:, None] + offsets).clamp(0, count - 1)


@torch.inference_mode()
def upscale(net, frames: torch.Tensor, batch: int = 4) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 2H, 2W, 3) uint8, both on the CPU. ``net=None`` is plain bicubic resizing."""
    device = next(net.parameters()).device if net else frames.device
    out = []
    for index in windows(len(frames)).split(batch):
        x = frames[index].to(device).permute(0, 1, 4, 2, 3).float() / 255
        if net:
            with torch.autocast(device.type, torch.bfloat16):
                y = net(x)
        else:
            y = F.interpolate(x[:, WINDOW // 2], scale_factor=SCALE, mode="bicubic", align_corners=False)
        out.append((y.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(out)
