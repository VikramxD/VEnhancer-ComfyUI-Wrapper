"""The sparse attention FlashVSR+ streams with: Triton where it is installed, plain PyTorch elsewhere.

Upstream's fallback expands the block mask to one entry per token pair and refuses
anything near 1080p. Triton has no official Windows build, so this one instead gathers
the blocks each query block may look at, which needs no more memory than it is given.
"""

from __future__ import annotations

import logging
import sys

import torch
import torch.nn.functional as F

from ..vendor.flashvsr_plus.flashvsr_attn.layout import BLOCK_TOKENS, block_mask_to_packed, validate_stream_tensors

log = logging.getLogger(__name__)
GATHER_BYTES = 512 * 1024**2  # keys and values gathered per attention call

_triton_kernel = None
_triton_checked = False


def _triton():
    global _triton_kernel, _triton_checked
    if not _triton_checked:
        _triton_checked = True
        try:
            from ..vendor.flashvsr_plus.flashvsr_attn.triton_kernel import stream_block_sparse_attention as kernel

            _triton_kernel = kernel
        except Exception as error:  # Triton can also fail with OSError or RuntimeError on import
            log.info("FlashVSR+ runs without Triton, which is slower (%s)", error)
            if sys.platform == "win32":
                log.info("The triton-windows package adds it; docs/comfyui.md says which version to install")
    return _triton_kernel


def stream_block_sparse_attention(q, k, v, block_mask, *, ensure_nonempty: bool = True, block_m: int = 128):
    if q.is_cuda and torch.version.cuda and (kernel := _triton()) is not None:
        return kernel(q, k, v, block_mask, ensure_nonempty=ensure_nonempty, block_m=block_m)
    return gathered_attention(q, k, v, block_mask, ensure_nonempty=ensure_nonempty)


def gathered_attention(q, k, v, block_mask, *, ensure_nonempty: bool = True, budget: int = GATHER_BYTES):
    """Exact block-sparse attention over ``[B, H, blocks, 128, D]`` tensors."""
    batch, heads, query_blocks, key_blocks, dim = validate_stream_tensors(q, k, v, block_mask)
    counts, columns = block_mask_to_packed(block_mask.to(q.device), ensure_nonempty=ensure_nonempty)
    counts, columns = counts.flatten(), columns.reshape(-1, key_blocks).long()
    q = q.reshape(-1, BLOCK_TOKENS, dim)
    k = k.reshape(batch * heads * key_blocks, BLOCK_TOKENS, dim)
    v = v.reshape(batch * heads * key_blocks, BLOCK_TOKENS, dim)
    base = torch.arange(batch * heads, device=q.device).repeat_interleave(query_blocks) * key_blocks
    out = torch.empty_like(q)
    # Rows of similar length go together, so little of a gathered block is padding.
    order = counts.argsort(descending=True)
    lengths = counts[order].tolist()
    start = 0
    while start < len(lengths):
        width = max(1, lengths[start])
        rows = max(1, budget // (2 * width * BLOCK_TOKENS * dim * q.element_size()))
        stop = min(start + rows, len(lengths))
        pick = order[start:stop]
        valid = torch.arange(width, device=q.device)[None] < counts[pick, None]
        index = base[pick, None] + columns[pick, :width].clamp(max=key_blocks - 1)
        shape = (stop - start, 1, width * BLOCK_TOKENS, dim)
        mask = None
        if lengths[stop - 1] != width:
            mask = valid.repeat_interleave(BLOCK_TOKENS, 1)[:, None, None]
        attended = F.scaled_dot_product_attention(
            q[pick][:, None], k[index].reshape(shape), v[index].reshape(shape), attn_mask=mask
        )
        out[pick] = attended[:, 0]
        start = stop
    return out.reshape(batch, heads, query_blocks, BLOCK_TOKENS, dim)
