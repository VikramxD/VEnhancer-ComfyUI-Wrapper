"""ComfyUI's loaders and sampler, called the way its nodes call them."""

from __future__ import annotations


def load_diffusion_model(path: str):
    import comfy.sd

    return comfy.sd.load_diffusion_model(path)


def load_vae(path: str):
    import comfy.sd
    import comfy.utils

    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    vae = comfy.sd.VAE(sd=state, metadata=metadata)
    vae.throw_exception_if_invalid()
    return vae


def sample(model, positive, negative, latent: dict, seed: int) -> dict:
    """The single step at guidance 1 that one-step models are distilled for."""
    from nodes import common_ksampler

    return common_ksampler(model, seed, 1, 1.0, "euler", "simple", positive, negative, latent)[0]
