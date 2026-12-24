"""The compiled kernels must give what PyTorch gives, and must never be needed."""

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def compiled(vsr):
    if vsr.kernels.library() is None:
        pytest.skip("the mojo package is not installed")


@pytest.fixture
def fresh(vsr, tmp_path, monkeypatch):
    """The kernels as on a machine that has not built them yet."""
    vsr.kernels.library.cache_clear()
    monkeypatch.setattr(vsr.kernels, "BUILD", tmp_path / "build")
    yield vsr.kernels
    vsr.kernels.library.cache_clear()


def noisy_clip(count, width, height, seed=0):
    # A little outside 0..1, which some models return.
    return torch.rand((count, height, width, 3), generator=torch.Generator().manual_seed(seed)) * 1.1 - 0.05


@pytest.mark.parametrize("width, height", [(16, 16), (131, 97), (640, 360), (130, 258)])
@pytest.mark.parametrize(
    "match_color, sharpen, grain", [(0, 0, 0), (0.7, 0, 0), (0, 0.8, 0), (0, 0, 0.5), (1.0, 2.0, 1.0)]
)
def test_same_as_pytorch(vsr, compiled, monkeypatch, width, height, match_color, sharpen, grain):
    images, source = noisy_clip(5, width, height), noisy_clip(5, width // 2, height // 2, seed=1)
    settings = (images, source, match_color, sharpen, grain, 7)
    with monkeypatch.context() as patch:
        used = []
        real = vsr.kernels.finish
        patch.setattr(vsr.kernels, "finish", lambda *a, **k: used.append(1) or real(*a, **k))
        fast = vsr.post.finish(*settings)
        assert len(used) == 5
    monkeypatch.setattr(vsr.kernels, "library", lambda: None)
    assert torch.allclose(fast, vsr.post.finish(*settings), rtol=0, atol=2e-5)


def test_layouts(vsr, compiled, monkeypatch):
    """An alpha channel, one grey channel and half precision all reach the kernel as packed RGB float32."""
    full = noisy_clip(2, 40, 24)
    inputs = [torch.cat([full, full[..., :1]], -1), full[..., :1], full.half()]
    fast = [vsr.post.finish(x, None, 0, 1.0, 0, 0) for x in inputs]
    monkeypatch.setattr(vsr.kernels, "library", lambda: None)
    for x, result in zip(inputs, fast, strict=True):
        assert torch.allclose(result, vsr.post.finish(x, None, 0, 1.0, 0, 0), rtol=0, atol=2e-5)


def test_sharpen_same_as_pooling(vsr):
    x = noisy_clip(2, 53, 37).movedim(-1, 1)
    around = F.pad(x, (1, 1, 1, 1), mode="replicate")
    high, low = F.max_pool2d(around, 3, stride=1), -F.max_pool2d(-around, 3, stride=1)
    expected = (x + (x - F.avg_pool2d(around, 3, stride=1)) * 0.8).clamp(low, high)
    assert torch.allclose(vsr.post._sharpen(x, 0.8), expected, rtol=0, atol=1e-6)


def test_built_once(vsr, compiled, fresh, monkeypatch):
    assert fresh.library() is not None
    built = list(fresh.BUILD.iterdir())
    assert len(built) == 1
    fresh.library.cache_clear()
    monkeypatch.setattr(fresh.subprocess, "run", lambda *a, **k: pytest.fail("compiled again"))
    assert fresh.library() is not None


@pytest.mark.parametrize("reason", ["off", "not installed", "does not build"])
def test_falls_back(fresh, vsr, monkeypatch, tmp_path, reason):
    if reason == "off":
        monkeypatch.setenv(fresh.SETTING, "0")
        monkeypatch.setattr(fresh, "_compiler", lambda: pytest.fail("looked for a compiler"))
    elif reason == "not installed":
        monkeypatch.setattr(fresh, "_compiler", lambda: None)
    else:
        broken = tmp_path / "mojo"
        broken.write_text("#!/bin/sh\necho no >&2\nexit 1\n")
        broken.chmod(0o755)
        monkeypatch.setattr(fresh, "_compiler", lambda: str(broken))
    assert fresh.library() is None
    assert vsr.post.finish(noisy_clip(1, 32, 32), None, 0, 1.0, 0.2, 0).shape == (1, 32, 32, 3)
    assert not fresh.BUILD.exists() or not list(fresh.BUILD.iterdir())
