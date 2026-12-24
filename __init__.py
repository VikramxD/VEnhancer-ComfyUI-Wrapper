"""Video upscaling and post-production nodes for ComfyUI."""

try:
    from .vsr.nodes import comfy_entrypoint
except ImportError as error:
    raise ImportError(f"{error}. These nodes need ComfyUI 0.46 or newer; update ComfyUI and restart it.") from error

__all__ = ["comfy_entrypoint"]
