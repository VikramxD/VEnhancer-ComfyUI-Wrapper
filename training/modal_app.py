"""Run the experiment on Modal. See README.md.

    modal run --detach modal_app.py            build pairs, train two copies, score them
    modal run modal_app.py::compare --clips .. make the blind comparison
    modal run modal_app.py::answer --choices ..

The time limits below are also the spending limit: the GPU functions can use at most about 11 hours in total.
"""

import json
from pathlib import Path

import modal

ROOT = Path("/experiment")
GPU = {"gpu": "A10", "cpu": 4.0, "memory": 16384}
HOUR = 3600

app = modal.App("train-upscaler")
volume = modal.Volume.from_name("train-upscaler", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        "torch==2.10.0", "torchvision==0.25.0", "diffusers==0.37.1", "transformers>=4.49,<6", "accelerate>=1,<2",
        "huggingface_hub>=0.34", "safetensors>=0.5", "numpy>=1.26,<3", "pillow>=10", "lpips==0.1.4", "dists-pytorch==0.1",
    )
    .env({"HF_HOME": "/tmp/hf"})
    .add_local_python_source("model", "pairs", "train", "evaluate")
)
common = {"image": image, "volumes": {str(ROOT): volume}}


@app.function(**common, cpu=2.0, memory=8192, timeout=2 * HOUR, retries=1)
def download(train: int, val: int) -> int:
    import pairs

    try:
        return pairs.download(ROOT / "clips", train, val)
    finally:
        volume.commit()


@app.function(**common, **GPU, timeout=HOUR)
def damage() -> None:
    import pairs

    volume.reload()
    vae = pairs.load_vae()
    for sharp in sorted((ROOT / "clips").glob("*/*/sharp.npy")):
        if not (sharp.parent / "generated.npy").exists():
            pairs.damage(sharp.parent, vae)
    volume.commit()


@app.function(**common, **GPU, timeout=2 * HOUR, retries=1, single_use_containers=True)
def fit(kind: str, steps: int, run: str) -> None:
    import lpips
    import model
    import train

    volume.reload()
    out = ROOT / "runs" / run / kind
    if (out / "model.safetensors").exists():
        return
    net = model.load(model.download()).cuda()
    perceptual = lpips.LPIPS(net="alex").cuda().requires_grad_(False)
    clips = train.load_clips(ROOT / "clips" / "train", kind, "cuda")
    train.train(net, clips, perceptual, out, steps=steps, saved=volume.commit)


@app.function(**common, **GPU, timeout=HOUR)
def judge(run: str) -> dict:
    import evaluate
    import lpips
    import model
    from DISTS_pytorch import DISTS

    volume.reload()
    folder = ROOT / "runs" / run
    nets = {"resize": None, "original": model.load(model.download()).cuda()}
    nets |= {kind: model.load(folder / kind / "model.safetensors").cuda() for kind in ("codec", "generated")}
    dists, alex = DISTS().cuda(), lpips.LPIPS(net="alex").cuda()
    metrics = {"dists": lambda a, b: dists(a, b), "lpips": lambda a, b: alex(a * 2 - 1, b * 2 - 1)}
    table = evaluate.evaluate(ROOT / "clips" / "val", nets, metrics, "cuda")
    result = {"verdict": evaluate.verdict(table), "scores": table}
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


@app.function(**common, **GPU, timeout=HOUR)
def render(clips: list[tuple[str, bytes]], run: str) -> dict[str, bytes]:
    import tempfile

    import evaluate
    import model

    volume.reload()
    source, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    for number, (name, data) in enumerate(clips):
        (source / f"{number:03d}_{Path(name).name}").write_bytes(data)
    folder = ROOT / "runs" / run
    original = model.load(model.download()).cuda()
    new = model.load(folder / "generated" / "model.safetensors").cuda()
    evaluate.blind(sorted(source.iterdir()), out, original, new)
    key = out / "key.json"
    (folder / "key.json").write_text(key.read_text())  # stays on Modal, so nobody sees it before choosing
    key.unlink()
    volume.commit()
    return {p.name: p.read_bytes() for p in out.iterdir()}


@app.function(**common, timeout=60)
def tally(choices: str, run: str) -> dict:
    import evaluate

    return evaluate.count(choices, json.loads((ROOT / "runs" / run / "key.json").read_text()))


@app.function(**common, timeout=12 * HOUR)
def pipeline(run: str, clips: int, val: int, steps: int) -> dict:
    print("clips saved:", download.remote(clips, val))
    damage.remote()
    list(fit.starmap([(kind, steps, run) for kind in ("codec", "generated")]))
    return judge.remote(run)


def show(result: dict) -> None:
    for kind, models in result["scores"].items():
        print(f"\nClips with {kind} damage")
        for name, metrics in models.items():
            print(f"  {name:10}", "  ".join(f"{m} {sum(v) / len(v):.4f}" for m, v in metrics.items()))
    print("\n" + json.dumps(result["verdict"], indent=1))


@app.local_entrypoint()
def main(trial: bool = False):
    """``--trial`` runs everything on a few clips for a few minutes, to find errors cheaply."""
    settings = ("trial", 8, 2, 200) if trial else ("first", 200, 30, 40_000)
    show(pipeline.spawn(*settings).get())


@app.local_entrypoint()
def compare(clips: str, run: str = "first", out: str = "blind"):
    files = sorted(p for p in Path(clips).iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"})
    if not files:
        raise SystemExit(f"No videos in {clips}")
    Path(out).mkdir(exist_ok=True)
    for name, data in render.remote([(p.name, p.read_bytes()) for p in files], run).items():
        (Path(out) / name).write_bytes(data)
    print(f"{len(files)} pairs are in {out}. Note the better one of each, then run ::answer --choices ABBA...")


@app.local_entrypoint()
def answer(choices: str, run: str = "first"):
    print(tally.remote(choices, run))
