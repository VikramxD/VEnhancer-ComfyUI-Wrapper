"""The model catalogue.

To add a model, put a module in this folder that defines ``SPECS``, a list of
``ModelSpec``. It appears in the picker by itself. Models of the serving API appear
too, through ``serving.py``.
"""

from __future__ import annotations

import logging
from importlib import import_module
from pkgutil import iter_modules

from .base import ModelSpec, Upscaler

log = logging.getLogger(__name__)
ORDER = ("SeedVR2", "RelayVSR", "FlashVSR+")  # the rest follow by name

_catalogue: dict[str, ModelSpec] | None = None


def catalogue() -> dict[str, ModelSpec]:
    global _catalogue
    if _catalogue is None:
        found: dict[str, ModelSpec] = {}
        for module in iter_modules(__path__):
            try:
                specs = getattr(import_module(f"{__name__}.{module.name}"), "SPECS", ())
            except Exception:  # one broken model must not take the others down
                log.exception("Video upscaler %s could not be loaded", module.name)
                continue
            for spec in specs:
                if spec.name in found:
                    raise ValueError(f"two video upscalers are called {spec.name!r}")
                found[spec.name] = spec
        rank = {name: index for index, name in enumerate(ORDER)}
        _catalogue = dict(sorted(found.items(), key=lambda item: (rank.get(item[0], len(rank)), item[0])))
    return _catalogue


__all__ = ["ModelSpec", "Upscaler", "catalogue"]
