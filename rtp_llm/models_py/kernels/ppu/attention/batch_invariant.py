"""Fixed-order DSV4 sparse attention and SWA cache IO on PPU."""

from functools import lru_cache

import torch

from rtp_llm.models_py.kernels.ppu.jit.sglang_jit import load_sglang_kernel


@lru_cache(maxsize=None)
def _kernel(operation, arch):
    if operation == "forward":
        header = "compat/batch_invariant_sparse_attention.cuh"
        symbol = "invariant_sparse_attention::forward"
    else:
        header = "compat/batch_invariant_attention.cuh"
        symbol = f"InvariantAttentionKernels::{operation}"
    return load_sglang_kernel(
        f"invariant_attention_{operation}", header, symbol, arch, ("--fmad=false",)
    ).forward


def _launch(operation, tensor, *args):
    _kernel(operation, torch.cuda.get_device_capability(tensor.device))(tensor, *args)


def round_trip_swa_k(k):
    rows = k.reshape(-1, 512).contiguous()
    out = torch.empty_like(rows)
    if rows.size(0):
        _launch("round_trip", rows, out)
    return out.view_as(k)


def store_swa_k(k, pool, slots):
    _launch("store", k, pool, slots.contiguous(), pool.stride(0))


def gather_swa_k(out, pool, slots, lengths, offset):
    _launch("gather", out, pool, slots, lengths, offset, pool.stride(0), out.stride(0), out.stride(1))


def sparse_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    extra_kv: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce a flat BF16 workspace or paged FP8 pools in index order."""
    heads, dim = q.shape[-2:]
    if q.dtype != torch.bfloat16 or dim != 512 or sink.numel() != heads:
        raise ValueError("Invariant DSV4 attention requires BF16 queries and one sink per 512-wide head")
    count = q.numel() // (heads * dim)
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    if count == 0:
        return result
    page_size = kv.size(1) if kv.dtype == torch.uint8 else 0
    width = indices.size(-1)
    extra_width = extra_indices.size(-1) if extra_indices is not None else 0
    extra_page = extra_kv.size(1) if extra_kv is not None else 0
    if lengths.numel() != count or indices.numel() != count * width:
        raise ValueError("Invariant DSV4 attention requires one index row and length per query")
    if extra_page and (
        extra_indices is None or extra_lengths is None
        or extra_lengths.numel() != count or extra_indices.numel() != count * extra_width
    ):
        raise ValueError("Invariant DSV4 attention requires one extra index row and length per query")
    _launch(
        "forward", q.contiguous(), sink.float().contiguous(), kv,
        indices.contiguous().view(count, width), lengths.contiguous().view(count), result,
        extra_kv,
        extra_indices.contiguous().view(count, extra_width) if extra_page else None,
        extra_lengths.contiguous().view(count) if extra_page else None,
        heads, float(scale), page_size, kv.stride(0),
        extra_page, extra_kv.stride(0) if extra_page else 0,
    )
    return result
