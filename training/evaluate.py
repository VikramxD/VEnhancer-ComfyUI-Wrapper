"""Score the trained models on unseen clips, and prepare the blind comparison."""

import json
import math
import random
import subprocess
from pathlib import Path

import model
import numpy as np
import pairs
import torch

GAIN = 0.10  # DISTS must fall by at least this share
WINS, CHOICES = 15, 20


def flicker(result: torch.Tensor, sharp: torch.Tensor) -> float:
    """How far frame-to-frame changes are from those of the sharp clip, 0-255. Lower is steadier."""
    result, sharp = result.float(), sharp.float()
    return ((result[1:] - result[:-1]) - (sharp[1:] - sharp[:-1])).abs().mean().item()


@torch.inference_mode()
def score(result, sharp, metrics: dict, device) -> dict:
    a, b = (x.permute(0, 3, 1, 2).float() / 255 for x in (result, sharp))
    row = {"psnr": -10 * math.log10(max(((a - b) ** 2).mean().item(), 1e-10)), "flicker": flicker(result, sharp)}
    for name, metric in metrics.items():
        values = [metric(x.to(device), y.to(device)).flatten() for x, y in zip(a.split(4), b.split(4), strict=True)]
        row[name] = torch.cat(values).mean().item()
    return row


def evaluate(root: Path, nets: dict, metrics: dict, device) -> dict:
    """{damage: {model: {metric: [one value per clip]}}}"""
    table = {kind: {name: {} for name in nets} for kind in pairs.KINDS}
    for folder in sorted(p.parent for p in root.glob("*/sharp.npy")):
        sharp = torch.from_numpy(np.load(folder / "sharp.npy"))
        for kind in pairs.KINDS:
            low = torch.from_numpy(np.load(folder / f"{kind}.npy"))
            for name, net in nets.items():
                for metric, value in score(model.upscale(net, low), sharp, metrics, device).items():
                    table[kind][name].setdefault(metric, []).append(value)
    return table


def verdict(table: dict) -> dict:
    """The two measured checks: the copy trained on generated damage against the copy trained on compression."""
    new, control = (table["generated"][name] for name in ("generated", "codec"))
    gain = 1 - np.mean(new["dists"]) / np.mean(control["dists"])
    ratio = np.array([new["dists"], control["dists"]])
    picks = np.random.default_rng(0).integers(ratio.shape[1], size=(10_000, ratio.shape[1]))
    low, high = np.percentile(1 - ratio[0][picks].mean(1) / ratio[1][picks].mean(1), [2.5, 97.5])
    steady = np.mean(new["flicker"]) <= np.mean(control["flicker"])
    return {
        "clips": ratio.shape[1],
        "dists_gain": float(gain),
        "dists_gain_95": [float(low), float(high)],
        "dists_pass": bool(gain >= GAIN),
        "flicker": [float(np.mean(new["flicker"])), float(np.mean(control["flicker"]))],
        "flicker_pass": bool(steady),
    }


def read(path: Path, seconds: float = 6) -> tuple[torch.Tensor, str]:
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json"]
    probe += ["-show_entries", "stream=width,height,r_frame_rate", str(path)]
    info = json.loads(subprocess.run(probe, capture_output=True, check=True).stdout)["streams"][0]
    w, h, fps = info["width"] // 2 * 2, info["height"] // 2 * 2, info["r_frame_rate"]
    command = ["ffmpeg", "-v", "error", "-noautorotate", "-i", str(path), "-t", str(seconds)]
    command += ["-vf", f"crop={w}:{h}:0:0,{pairs.EXACT}"]
    command += ["-fps_mode", "cfr", "-r", fps, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).copy()), fps


def write(frames: torch.Tensor, fps: str, path: Path) -> None:
    _, h, w, _ = frames.shape
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps]
    command += ["-i", "-", "-vf", f"{pairs.EXACT}:out_color_matrix=bt709", "-colorspace", "bt709"]
    command += ["-color_primaries", "bt709", "-color_trc", "bt709"]
    command += ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    command += [str(path)]
    subprocess.run(command, input=frames.numpy().tobytes(), check=True)


def blind(clips: list[Path], out: Path, original, new, seed: int | None = None) -> None:
    """Write <n>_A.mp4 and <n>_B.mp4 for each clip in a random order. key.json says which is which."""
    out.mkdir(parents=True, exist_ok=True)
    rng, key = random.Random(seed), {}
    for number, clip in enumerate(clips, 1):
        frames, fps = read(clip)
        order = [("original", original), ("new", new)]
        rng.shuffle(order)
        for letter, (_, net) in zip("AB", order, strict=True):
            write(model.upscale(net, frames, batch=1), fps, out / f"{number:02d}_{letter}.mp4")
        key[number] = {"clip": clip.name, "new": "AB"[[name for name, _ in order].index("new")]}
    (out / "key.json").write_text(json.dumps(key, indent=1))


def count(choices: str, key: dict) -> dict:
    """``choices`` is one letter per clip, such as ABBA..."""
    choices = choices.upper().replace(" ", "")
    if len(choices) != len(key) or set(choices) - {"A", "B"}:
        raise ValueError(f"Give one A or B for each of the {len(key)} clips")
    wins = sum(choice == key[str(n)]["new"] for n, choice in enumerate(choices, 1))
    return {"wins": wins, "of": len(key), "pass": wins >= math.ceil(len(key) * WINS / CHOICES)}
