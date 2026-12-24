"""Linear layers stored as int8 in ComfyUI's ConvRot format, run by comfy-kitchen.

Each quantized layer has three tensors in the file: ``weight`` (int8, rotated in groups
to spread outliers), ``weight_scale`` (one per output row) and ``comfy_quant`` (JSON).
Inputs are rotated and quantized on the fly, so no full-precision copy is ever made.
"""

from __future__ import annotations

import json

import torch

MARKER = ".comfy_quant"


class Int8Linear(torch.nn.Module):
    def __init__(self, weight, scale, bias, group: int):
        super().__init__()
        if weight.dtype != torch.int8:
            raise ValueError(f"expected int8 weights, got {weight.dtype}")
        self.group = group
        for name, value in (("weight", weight), ("weight_scale", scale.float()), ("bias", bias)):
            self.register_buffer(name, value, persistent=False)

    def _apply(self, fn, recurse=True):
        # ``model.to(bfloat16)`` must not round the scales.
        scale = self.weight_scale
        super()._apply(fn, recurse)
        self.weight_scale = scale.to(self.weight.device)
        return self

    def forward(self, x):
        import comfy_kitchen

        return comfy_kitchen.int8_linear(
            x, self.weight, self.weight_scale, self.bias, x.dtype, convrot=self.group > 0,
            convrot_groupsize=self.group or 256,
        )


def install(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> int:
    """Swap the quantized layers of ``state`` into ``model`` and remove them from ``state``."""
    names = [key.removesuffix(MARKER) for key in state if key.endswith(MARKER)]
    for name in names:
        config = json.loads(state.pop(name + MARKER).numpy().tobytes())
        if config.get("format") != "int8_tensorwise":
            raise ValueError(f"{name} is stored as {config.get('format')!r}; only int8_tensorwise is supported")
        old = model.get_submodule(name)
        weight = state.pop(f"{name}.weight")
        if type(old) is not torch.nn.Linear or old.weight.shape != weight.shape:
            raise ValueError(f"{name} in the file does not fit the model")
        group = config.get("convrot_groupsize", 256) if config.get("convrot") else 0
        layer = Int8Linear(weight, state.pop(f"{name}.weight_scale"), state.pop(f"{name}.bias", None), group)
        if (layer.bias is None) != (old.bias is None):
            raise ValueError(f"{name} in the file does not fit the model")
        model.set_submodule(name, layer)
    return len(names)
