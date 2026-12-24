"""Runs the nodes inside a real ComfyUI checkout: COMFYUI_PATH=/path/to/ComfyUI pytest tests"""

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMFYUI = os.environ.get("COMFYUI_PATH")
PACKAGE = "video_upscaling_nodes"

if not COMFYUI:
    pytest.exit("Set COMFYUI_PATH to a ComfyUI checkout; the nodes cannot run without it.", returncode=2)
sys.path.insert(0, COMFYUI)

import torch  # noqa: E402
from comfy.cli_args import args  # noqa: E402

args.cpu = not torch.cuda.is_available()


def _load():
    """Import the repository the way ComfyUI imports a custom node folder."""
    spec = importlib.util.spec_from_file_location(PACKAGE, ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)
    return module


entry = _load()


@pytest.fixture(autouse=True)
def inference():
    with torch.inference_mode():  # as ComfyUI does
        yield


@pytest.fixture(scope="session")
def nodes():
    extension = asyncio.run(entry.comfy_entrypoint())
    return {cls.GET_SCHEMA().node_id: cls for cls in asyncio.run(extension.get_node_list())}


@pytest.fixture
def vsr():
    from importlib import import_module

    def module(name):
        return import_module(f"{PACKAGE}.vsr.{name}")

    return SimpleNamespace(
        **{name.replace(".", "_"): module(name) for name in
           ("frames", "kernels", "video", "post", "weights", "models", "models.base", "models.serving",
            "models.sparse_attention", "models.per_frame")}
    )


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    """Empty model folders, so that no test sees or changes the user's own."""
    import folder_paths

    for name in ("diffusion_models", "vae", "upscale_models", "optical_flow", "frame_interpolation"):
        (tmp_path / name).mkdir()
        monkeypatch.setitem(
            folder_paths.folder_names_and_paths, name, ([str(tmp_path / name)], folder_paths.supported_pt_extensions)
        )
        folder_paths.filename_list_cache.pop(name, None)
    yield tmp_path
    folder_paths.filename_list_cache.clear()


@pytest.fixture
def no_download(vsr, monkeypatch):
    def refuse(file):
        raise AssertionError(f"tried to download {file.url}")

    monkeypatch.setattr(vsr.weights, "_download", refuse)


def moving_frames(count, width, height):
    """Smooth moving colour, so that an order or alignment mistake shows."""
    t = torch.arange(count).view(-1, 1, 1) / max(count, 1)
    y = torch.linspace(0, 1, height).view(1, -1, 1)
    x = torch.linspace(0, 1, width).view(1, 1, -1)
    return torch.stack([(x + t).expand(count, height, width) / 2, (y + t).expand(count, height, width) / 2,
                        t.expand(count, height, width)], dim=-1).clone()


@pytest.fixture
def clip():
    return moving_frames
