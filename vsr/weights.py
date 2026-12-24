"""Where model files live in ComfyUI's folders, and how missing ones are fetched."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import folder_paths

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelFile:
    folder: str  # a ComfyUI model folder, such as "diffusion_models"
    name: str  # path inside that folder
    repo: str = ""  # Hugging Face repository; empty for a file only the user has
    path: str = ""  # path inside the repository
    size: int = 0  # bytes, checked after a download
    aliases: tuple[str, ...] = ()  # other names the same file is known by

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.path}"


def find(file: ModelFile) -> str | None:
    for name in (file.name, *file.aliases):
        path = folder_paths.get_full_path(file.folder, name)
        if path:
            return path
    return None


def comfy_name(folder: str, path: str) -> str:
    """The name ComfyUI's loaders know a file by."""
    for name in folder_paths.get_filename_list(folder):
        if folder_paths.get_full_path(folder, name) == path:
            return name
    raise FileNotFoundError(path)


def ensure(files: Sequence[ModelFile], download: bool) -> list[str]:
    """Paths of ``files``, fetching missing ones when allowed. Raises with links otherwise."""
    missing = [file for file in files if find(file) is None]
    if missing and not download:
        raise FileNotFoundError(_explain(missing))
    for file in missing:
        _download(file)
    return [find(file) for file in files]


def _readable(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(1, round(size / 1e6))} MB"


def _explain(missing: Sequence[ModelFile]) -> str:
    lines = [f"- {f.url} ({_readable(f.size)}) goes to models/{f.folder}/{f.name}" for f in missing]
    return "Model files are missing. Turn on download_missing, or place them yourself:\n" + "\n".join(lines)


def _download(file: ModelFile) -> None:
    from huggingface_hub import hf_hub_download

    target = Path(folder_paths.get_folder_paths(file.folder)[0], file.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s (%s) to %s", file.url, _readable(file.size), target)
    # A folder beside the target keeps the final move on one disk, so a half-finished
    # download can never be mistaken for a model.
    with tempfile.TemporaryDirectory(prefix=".download-", dir=target.parent) as scratch:
        try:
            fetched = Path(hf_hub_download(file.repo, file.path, local_dir=scratch))
        except Exception as error:
            raise RuntimeError(f"Could not download {file.url}: {error}\n{_explain([file])}") from error
        if file.size and fetched.stat().st_size != file.size:
            raise RuntimeError(f"{file.url} is {fetched.stat().st_size} bytes, expected {file.size}")
        os.replace(fetched.resolve(), target)
