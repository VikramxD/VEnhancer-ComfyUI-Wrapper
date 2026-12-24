"""Fine-tune T-NERVE on one kind of damage, with the recipe its author used for the "natural" version."""

import copy
import os
from pathlib import Path

import model
import numpy as np
import torch

STEPS, BATCH, CROP = 40_000, 8, 64
LR, WARMUP, DROP_AT = 2e-5, 500, 0.8
LPIPS_WEIGHT = 0.5


def load_clips(root: Path, kind: str, device):
    """All training clips in GPU memory: about 6 GB for 200 clips."""
    folders = sorted(p.parent for p in root.glob("*/sharp.npy"))
    if not folders:
        raise FileNotFoundError(f"No clips in {root}")
    return [tuple(torch.from_numpy(np.load(f / f"{n}.npy")).to(device) for n in (kind, "sharp")) for f in folders]


def sample(clips, rng: np.random.Generator):
    """Random crops, flips and time reversal. The same ``rng`` gives both training runs the same crops."""
    lows, highs = [], []
    for _ in range(BATCH):
        low, high = clips[rng.integers(len(clips))]
        t = rng.integers(len(low) - model.WINDOW + 1)
        y, x = rng.integers(low.shape[1] - CROP + 1), rng.integers(low.shape[2] - CROP + 1)
        a = low[t : t + model.WINDOW, y : y + CROP, x : x + CROP]
        b = high[t + model.WINDOW // 2, 2 * y : 2 * (y + CROP), 2 * x : 2 * (x + CROP)]
        flip, turn, reverse = rng.integers(2), int(rng.integers(4)), rng.integers(2)
        if flip:
            a, b = a.flip(2), b.flip(1)
        a, b = a.rot90(turn, (1, 2)), b.rot90(turn, (0, 1))
        lows.append(a.flip(0) if reverse else a)
        highs.append(b)
    low, high = torch.stack(lows).float() / 255, torch.stack(highs).float() / 255
    return low.permute(0, 1, 4, 2, 3), high.permute(0, 3, 1, 2)


def rate(step: int, steps: int) -> float:
    return min(1.0, (step + 1) / WARMUP) * (0.5 if step >= DROP_AT * steps else 1.0)


def save(state: dict, path: Path) -> None:
    """Write, then rename, so an interrupted save never leaves a broken checkpoint."""
    part = path.with_suffix(".part")
    torch.save(state, part)
    os.replace(part, path)


def train(net, clips, perceptual, out: Path, steps: int = STEPS, seed: int = 1024, every: int = 2_000, saved=lambda: None):
    """Train, resuming from out/last.pt if it exists. Writes out/model.safetensors at the end."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    device = next(net.parameters()).device
    average = copy.deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0)
    rng, start, last = np.random.default_rng(seed), 0, out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        start = state["step"]

    for step in range(start, steps):
        for group in optimizer.param_groups:
            group["lr"] = LR * rate(step, steps)
        low, high = sample(clips, rng)
        with torch.autocast(device.type, torch.bfloat16):
            result = net(low)
        result = result.float()
        loss = ((result - high) ** 2 + 1e-12).sqrt().mean()
        loss = loss + LPIPS_WEIGHT * perceptual(result * 2 - 1, high * 2 - 1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        decay = min(0.999, 1 - (step + 2) ** -0.75)
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(net.parameters()), 1 - decay)

        done = step + 1
        if done % every == 0 or done == steps:
            value = loss.item()
            print(f"{done}/{steps} loss {value:.4f}", flush=True)
            if not np.isfinite(value):
                raise RuntimeError("Training diverged")
            state = {"net": net.state_dict(), "average": average.state_dict(), "optimizer": optimizer.state_dict()}
            save({**state, "rng": rng.bit_generator.state, "step": done}, last)
            saved()
    save_file(average.state_dict(), out / "model.safetensors")
    saved()
    return average
