"""Contiguous FP8 K workspace for SM90 DeepGEMM V4.1 prefill indexer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class PrefillFP8IndexerKeys:
    quant: torch.Tensor
    scale: torch.Tensor

    def __len__(self) -> int:
        return self.quant.shape[0]


@triton.jit
def _gather_raw_fp8_pages(pool, slots, out, PAGE_STRIDE: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    page = slot // 64
    offset = slot % 64
    byte = tl.arange(0, 256)
    source = pool + page * PAGE_STRIDE + tl.where(
        byte < 128, offset * 128 + byte, 64 * 128 + offset * 4 + byte - 128
    )
    value = tl.load(source, (slot >= 0) & (byte < 132), other=0)
    tl.store(out + token * 132 + byte, value, byte < 132)


def gather_raw_fp8_indexer(pages: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Gather `[K128|scale4]` bytes in request order, preserving CP transport."""
    if pages.dtype != torch.uint8 or pages.shape[1:] != (64, 132):
        raise ValueError("FP8 indexer pages must be uint8 [P,64,132]")
    slots = slots.contiguous().view(-1)
    raw = torch.empty((slots.numel(), 132), dtype=torch.uint8, device=pages.device)
    if slots.numel():
        _gather_raw_fp8_pages[(slots.numel(),)](
            pages, slots, raw, PAGE_STRIDE=64 * 132, num_warps=4
        )
    return raw


@triton.jit
def _gather_fp8_pages(pool, slots, quant, scales, PAGE_STRIDE: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    page = slot // 64
    offset = slot % 64
    byte = tl.arange(0, 128)
    payload = tl.load(
        pool + page * PAGE_STRIDE + offset * 128 + byte,
        slot >= 0, other=0,
    )
    scale = tl.load(
        (pool + page * PAGE_STRIDE + 64 * 128 + offset * 4).to(tl.pointer_type(tl.float32)),
        slot >= 0, other=1.0,
    )
    tl.store((quant + token * 128 + byte).to(tl.pointer_type(tl.uint8)), payload)
    tl.store(scales + token, scale)


def gather_fp8_indexer(pages: torch.Tensor, slots: torch.Tensor) -> PrefillFP8IndexerKeys:
    """Direct non-CP gather into DeepGEMM's two contiguous K operands."""
    if pages.dtype != torch.uint8 or pages.shape[1:] != (64, 132):
        raise ValueError("FP8 indexer pages must be uint8 [P,64,132]")
    slots = slots.contiguous().view(-1)
    quant = torch.empty((slots.numel(), 128), dtype=torch.float8_e4m3fn, device=pages.device)
    scale = torch.empty((slots.numel(),), dtype=torch.float32, device=pages.device)
    if slots.numel():
        _gather_fp8_pages[(slots.numel(),)](
            pages, slots, quant, scale, PAGE_STRIDE=64 * 132, num_warps=4
        )
    return PrefillFP8IndexerKeys(quant, scale)


def unpack_raw_fp8_indexer(raw: torch.Tensor) -> PrefillFP8IndexerKeys:
    if raw.dtype != torch.uint8 or raw.ndim != 2 or raw.shape[1] != 132:
        raise ValueError("raw FP8 indexer keys must be uint8 [N,132]")
    quant = raw[:, :128].contiguous().view(torch.float8_e4m3fn)
    scale = raw[:, 128:].contiguous().view(torch.float32).view(-1)
    return PrefillFP8IndexerKeys(quant, scale)


@triton.jit(do_not_specialize=["N"])
def _quantize_contiguous_k_kernel(keys, quant, scales, N):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, 128)
    x = tl.load(keys + row * 128 + d, row < N, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1e-12)
    packed = (x / scale).to(tl.float8e4nv)
    tl.store(
        (quant + row * 128 + d).to(tl.pointer_type(tl.uint8)),
        packed.to(tl.uint8, bitcast=True), row < N,
    )
    tl.store(scales + row, scale, row < N)


def quantize_contiguous_fp8_indexer(keys: torch.Tensor) -> PrefillFP8IndexerKeys:
    """Warm/no-cache path with the same per-key FP8 codec as the cache writer."""
    if keys.ndim != 2 or keys.shape[1] != 128 or keys.dtype != torch.bfloat16:
        raise ValueError("contiguous indexer K must be BF16 [N,128]")
    keys = keys.contiguous()
    count = keys.shape[0]
    quant = torch.empty((count, 128), dtype=torch.float8_e4m3fn, device=keys.device)
    scale = torch.empty((count,), dtype=torch.float32, device=keys.device)
    if count:
        _quantize_contiguous_k_kernel[(count,)](
            keys, quant, scale, count, num_warps=4
        )
    return PrefillFP8IndexerKeys(quant, scale)


def score_fp8_prefill_chunk(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    keys: PrefillFP8IndexerKeys,
    visible: torch.Tensor,
) -> torch.Tensor:
    import deep_gemm

    starts = torch.zeros_like(visible, dtype=torch.int32)
    ends = visible.to(torch.int32).contiguous()
    return deep_gemm.fp8_fp4_mqa_logits(
        (q_fp8.contiguous(), None),
        (keys.quant, keys.scale),
        w_fold.float().contiguous(), starts, ends,
        len(keys),
    )


def score_fp8_prefill_grouped(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    import deep_gemm

    return deep_gemm.fp8_fp4_mqa_logits(
        (q_fp8.contiguous(), None),
        (k_quant, k_scale),
        w_fold.float().contiguous(),
        starts.contiguous(),
        ends.contiguous(),
        max_seqlen_k,
    )


@triton.jit(
    do_not_specialize=[
        "K_SPAN",
        "Q_STRIDE",
        "W_STRIDE",
        "IDX_STRIDE",
        "OUT_STRIDE",
        "SPARSE_COLS",
    ]
)
def _score_fp8_prefill_sparse_kernel(
    q_ptr,
    w_ptr,
    k_quant_ptr,
    k_scale_ptr,
    sparse_indices_ptr,
    sparse_end_ptr,
    out_ptr,
    K_SPAN,
    Q_STRIDE,
    W_STRIDE,
    IDX_STRIDE,
    OUT_STRIDE,
    SPARSE_COLS,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n_tile = tl.program_id(1)
    sparse_end = tl.load(sparse_end_ptr + row)
    cols = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    in_cols = cols < SPARSE_COLS
    if n_tile * BLOCK_N >= sparse_end:
        tl.store(out_ptr + row * OUT_STRIDE + cols, -float("inf"), mask=in_cols)
        return

    valid = cols < sparse_end
    blk = tl.load(
        sparse_indices_ptr + row * IDX_STRIDE + (cols >> 3),
        mask=valid,
        other=0,
    ).to(tl.int64)
    key_pos = blk * 8 + (cols & 7)
    valid_k = valid & (key_pos >= 0) & (key_pos < K_SPAN)

    h_offs = tl.arange(0, 32)
    d_offs = tl.arange(0, 128)
    q = tl.load(
        q_ptr + row * Q_STRIDE + h_offs[:, None] * 128 + d_offs[None, :]
    )
    k = tl.load(
        k_quant_ptr + key_pos[:, None] * 128 + d_offs[None, :],
        mask=valid_k[:, None],
        other=0.0,
    )
    ks = tl.load(k_scale_ptr + key_pos, mask=valid_k, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + row * W_STRIDE + h_offs).to(tl.float32)

    dots = tl.dot(k, tl.trans(q), out_dtype=tl.float32)
    scores = tl.sum(tl.maximum(dots, 0.0) * w[None, :], axis=1) * ks
    scores = tl.where(valid_k, scores, -float("inf"))
    tl.store(out_ptr + row * OUT_STRIDE + cols, scores, mask=in_cols)


def score_fp8_prefill_sparse(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    plan,
) -> torch.Tensor:
    """Score only candidate 8-token K blocks on SM90 using Hopper FP8 WGMMA."""
    q_c = q_fp8.contiguous()
    w_c = w_fold.float().contiguous()
    rows = q_c.shape[0]
    sparse_cols = plan.sparse_columns
    out = torch.empty((rows, sparse_cols), dtype=torch.float32, device=q_c.device)
    if rows == 0 or sparse_cols == 0:
        return out
    block_n = 64
    _score_fp8_prefill_sparse_kernel[(rows, triton.cdiv(sparse_cols, block_n))](
        q_c,
        w_c,
        k_quant,
        k_scale,
        plan.sparse_indices,
        plan.end,
        out,
        K_SPAN=int(k_scale.numel()),
        Q_STRIDE=q_c.stride(0),
        W_STRIDE=w_c.stride(0),
        IDX_STRIDE=plan.sparse_indices.stride(0),
        OUT_STRIDE=out.stride(0),
        SPARSE_COLS=sparse_cols,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
