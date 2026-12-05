"""Shared MoE output addition preserving the original two BF16 roundings."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_moe_output(
    R,
    S,
    P,
    O,
    size,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE_INDEX: tl.constexpr = True,
):
    block_id = tl.program_id(0)
    # Large Python sizes specialize to a wider or unsigned type. Widen the
    # tile base before multiplying so it cannot wrap before masking.
    if WIDE_INDEX:
        block_id = block_id.to(tl.int64)
    offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    r = tl.load(R + offsets, mask, other=0).to(tl.float32)
    s = tl.load(S + offsets, mask, other=0).to(tl.float32)
    first = (r + s).to(tl.bfloat16).to(tl.float32)
    if HAS_RESIDUAL:
        p = tl.load(P + offsets, mask, other=0).to(tl.float32)
        first += p
    tl.store(O + offsets, first, mask)


def add_moe_output(routed, shared, residual=None):
    """Add contiguous CUDA BF16 MoE outputs, preserving both BF16 roundings."""
    if residual is not None and residual.shape != routed.shape:
        raise ValueError("MoE residual must have the output shape")
    out = torch.empty_like(routed)
    size = out.numel()
    if size:
        _add_moe_output[((size + 1023) // 1024,)](
            routed,
            shared,
            routed if residual is None else residual,
            out,
            size,
            residual is not None,
            1024,
            size > (1 << 31) - 1,
        )
    return out
