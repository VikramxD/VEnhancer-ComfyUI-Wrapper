"""CPU tests with small random data. They need no downloads: python -m pytest test_training.py"""

import json

import evaluate
import model
import numpy as np
import pairs
import pytest
import torch
import train

torch.set_num_threads(2)


def moving(frames=pairs.FRAMES, h=160, w=192, seed=0):
    noise = np.random.default_rng(seed).random((1, 3, h // 8 + 1, (w + 2 * frames) // 8 + 1), np.float32)
    noise = torch.from_numpy(0.8 * noise[:, :1] + 0.2 * noise)  # mostly grey, like real footage
    wide = torch.nn.functional.interpolate(noise, scale_factor=8, mode="bicubic").clamp(0, 1)[0].permute(1, 2, 0)
    return np.stack([(wide[:h, 2 * t : 2 * t + w] * 255).byte().numpy() for t in range(frames)])


def small_net():
    torch.manual_seed(0)
    return model.TNerve(dim=8, blocks=1)


def distance(a, b):
    return (a - b).abs().mean((1, 2, 3))


@pytest.fixture
def clips(tmp_path):
    for part in ("train", "val"):
        for n in range(2):
            folder = tmp_path / part / f"scene{n}"
            folder.mkdir(parents=True)
            np.save(folder / "sharp.npy", moving(seed=n))
            pairs.damage(folder, tiny_vae())
    return tmp_path


def tiny_vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    return AutoencoderKLWan(base_dim=8, z_dim=4, num_res_blocks=1, latents_mean=[0.0] * 4, latents_std=[1.0] * 4).eval()


def test_network_matches_published_size():
    assert sum(p.numel() for p in model.TNerve().parameters()) == 1_838_784  # "params" in the author's run.json
    names = set(model.TNerve().state_dict())
    assert {"stem.weight", "blocks.23.conv2.weight", "upsampler.0.weight"} <= names and len(names) == 50


def test_windows_repeat_the_ends():
    index = model.windows(20)
    assert index[0].tolist() == [0] * 7 + [1, 2, 3, 4, 5, 6]
    assert index[10].tolist() == list(range(4, 17))
    assert index[19].tolist() == [13, 14, 15, 16, 17, 18] + [19] * 7


def test_pick_keeps_scenes_apart_and_frames_together():
    paths = [f"hr/part00/bucket-0-{s}_Frame{n:04d}.jpg" for s in range(100) for n in range(1, 41)]
    paths += [f"hr/part01/short_Frame{n:04d}.jpg" for n in range(5)]
    paths += [f"hr/part01/gap_Frame{n:04d}.jpg" for n in range(80) if n != 40]
    chosen = pairs.pick(paths, 20, 4)
    assert [pairs.split(s) for s in chosen].count("train") == 20 and len(chosen) == 24
    assert not {"short", "gap"} & set(chosen)
    for frames in chosen.values():
        numbers = [int(p[-8:-4]) for p in frames]
        assert numbers == list(range(numbers[0], numbers[0] + pairs.FRAMES))


def test_cut_and_crop():
    clip = moving(h=180, w=340)
    assert pairs.crop(clip).shape == (33, 176, 336, 3)
    assert not pairs.has_cut(clip)
    cut = clip.copy()
    cut[16:] = 255 - cut[16:] // 4
    assert pairs.has_cut(cut)


def test_h264_keeps_frames_in_step():
    clip = moving()
    out = pairs.h264(clip, 18)
    error = [[np.abs(clip[i].astype(int) - out[j]).mean() for j in range(33)] for i in range(0, 33, 8)]
    assert [int(np.argmin(e)) for e in error] == list(range(0, 33, 8))
    assert 0 < error[0][0] < 5
    assert np.abs(clip.mean((0, 1, 2)) - out.mean((0, 1, 2))).max() < 1  # no colour shift


def test_damage_makes_matching_shapes(clips):
    folder = clips / "train" / "scene0"
    shapes = {n: np.load(folder / f"{n}.npy").shape for n in ("sharp", "codec", "generated")}
    assert shapes == {"sharp": (33, 160, 192, 3), "codec": (33, 80, 96, 3), "generated": (33, 80, 96, 3)}


def test_crops_line_up(clips):
    data = train.load_clips(clips / "train", "codec", "cpu")
    low, high = train.sample(data, np.random.default_rng(0))
    assert low.shape == (8, 13, 3, 64, 64) and high.shape == (8, 3, 128, 128)
    shrunk = torch.nn.functional.avg_pool2d(high, 2)
    right = distance(low[:, 6], shrunk)
    assert (right < 0.03).all()
    for wrong in (low[:, 0], low[:, 6].flip(-1), low[:, 6].roll(4, -1)):
        assert (distance(wrong, shrunk) > right).all()


def test_same_seed_gives_both_runs_the_same_crops(clips):
    sharp = [train.sample(train.load_clips(clips / "train", k, "cpu"), np.random.default_rng(1))[1] for k in pairs.KINDS]
    assert torch.equal(*sharp)


def test_interrupted_training_matches_uninterrupted(clips, tmp_path):
    data = train.load_clips(clips / "train", "codec", "cpu")
    whole = train.train(small_net(), data, distance, tmp_path / "whole", steps=8, every=4)

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    with pytest.raises(Stop):
        train.train(small_net(), data, distance, tmp_path / "parts", steps=8, every=4, saved=stop)
    parts = train.train(small_net(), data, distance, tmp_path / "parts", steps=8, every=4)
    for a, b in zip(whole.parameters(), parts.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-7)
    assert (tmp_path / "parts" / "model.safetensors").exists()


def test_training_lowers_the_error(clips, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "LR", 1e-3)
    monkeypatch.setattr(train, "WARMUP", 5)
    data = train.load_clips(clips / "train", "codec", "cpu")
    low, high = train.sample(data, np.random.default_rng(9))
    net = small_net()
    before = distance(net(low), high).mean().item()
    after = train.train(net, data, distance, tmp_path / "run", steps=60, every=60)
    assert distance(after(low), high).mean().item() < 0.8 * before


def test_evaluation(clips):
    nets = {"resize": None, "original": small_net(), "codec": small_net(), "generated": small_net()}
    table = evaluate.evaluate(clips / "val", nets, {"dists": distance}, "cpu")
    assert len(table["generated"]["resize"]["dists"]) == 2
    assert table["codec"]["resize"]["psnr"][0] > table["codec"]["original"]["psnr"][0]  # random weights
    assert evaluate.verdict(table)["dists_gain"] == 0 and not evaluate.verdict(table)["dists_pass"]


def test_verdict_and_flicker():
    def table(new, control, steady=(1.0, 1.0)):
        return {"generated": {"generated": {"dists": new, "flicker": [steady[0]]}, "codec": {"dists": control, "flicker": [steady[1]]}}}

    good = evaluate.verdict(table([0.08, 0.09], [0.10, 0.11]))
    assert good["dists_pass"] and good["flicker_pass"] and good["dists_gain_95"][0] > 0
    assert not evaluate.verdict(table([0.095], [0.10]))["dists_pass"]
    assert not evaluate.verdict(table([0.08], [0.10], (1.2, 1.0)))["flicker_pass"]
    sharp = torch.from_numpy(moving())
    shaky = sharp.clone()
    shaky[::2] = (shaky[::2].int() + 20).clamp(max=255).byte()
    assert evaluate.flicker(sharp, sharp) == 0 < evaluate.flicker(shaky, sharp)


def test_blind_comparison(tmp_path):
    clip = torch.from_numpy(moving(h=66, w=98))
    evaluate.write(clip, "24000/1001", tmp_path / "in.mp4")

    class Bright(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x.new_ones(len(x), 3, 2 * x.shape[3], 2 * x.shape[4]) * self.weight

    evaluate.blind([tmp_path / "in.mp4"] * 4, tmp_path / "out", None, Bright(), seed=1)
    key = json.loads((tmp_path / "out" / "key.json").read_text())
    assert {k["new"] for k in key.values()} == {"A", "B"}
    for number, entry in key.items():
        frames, fps = evaluate.read(tmp_path / "out" / f"{int(number):02d}_{entry['new']}.mp4")
        assert frames.shape == (33, 132, 196, 3) and fps == "24000/1001" and frames.float().mean() > 250
    right = "".join(entry["new"] for entry in key.values())
    assert evaluate.count(right, key) == {"wins": 4, "of": 4, "pass": True}
    assert not evaluate.count(right.translate(str.maketrans("AB", "BA")), key)["pass"]
    with pytest.raises(ValueError):
        evaluate.count("AB", key)


def test_spending_limit():
    """The time limits in modal_app.py must stay under the $15 in the plan, at the prices of 2026-12-23."""
    hour = 0.000275 * 3600 + 4 * 0.0000131 * 3600 + 16 * 0.00000222 * 3600
    gpu_hours = 1 + 2 * 2 * 2 + 1 + 1  # damage, two copies with one retry each, judge, render
    assert gpu_hours * hour < 15
