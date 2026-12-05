"""V4 Indexer score Triton kernel — fused einsum + ReLU + weighted-sum."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["q_b", "kv_b", "w_b", "qpos_b", "out_b", "out_s", "S", "T"]
)
def _v4_indexer_score_fwd(
    q_ptr,
    kv_ptr,
    w_ptr,
    q_pos_ptr,
    out_ptr,
    q_b,
    q_s: tl.constexpr,
    q_h: tl.constexpr,
    kv_b,
    kv_t: tl.constexpr,
    w_b,
    w_s: tl.constexpr,
    qpos_b,
    out_b,
    out_s,
    S,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    APPLY_MASK: tl.constexpr,
):
    """Stream H heads: score[s, t] = sum_h relu(q[s,h] @ k[t]) * w[s,h]."""
    pb = tl.program_id(0).to(tl.int64)
    so = tl.program_id(1).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    to = tl.program_id(2).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    sm, tm, di = so < S, to < T, tl.arange(0, D)
    kp = kv_ptr + pb * kv_b + to[:, None] * kv_t + di[None, :]
    kt = tl.trans(tl.load(kp, mask=tm[:, None], other=0.0))
    if APPLY_MASK:
        qp = tl.load(q_pos_ptr + pb * qpos_b + so, mask=sm, other=0).to(tl.int32)
        causal = to[None, :] < ((qp + 1) // COMPRESS_RATIO)[:, None]
    else:
        causal = tl.full((BLOCK_S, BLOCK_T), True, dtype=tl.int1)
    acc = tl.zeros((BLOCK_S, BLOCK_T), dtype=tl.float32)
    for h in tl.static_range(H):
        qp_h = q_ptr + pb * q_b + so[:, None] * q_s + h * q_h + di[None, :]
        qt = tl.load(qp_h, mask=sm[:, None], other=0.0)
        sc = tl.maximum(tl.dot(qt, kt, out_dtype=tl.float32), 0.0)
        w = tl.load(w_ptr + pb * w_b + so * w_s + h, mask=sm, other=0.0).to(tl.float32)
        acc += sc * w[:, None]
    op = out_ptr + pb * out_b + so[:, None] * out_s + to[None, :]
    tl.store(op, tl.where(causal, acc, float("-inf")), mask=sm[:, None] & tm[None, :])


def v4_indexer_score(
    q: torch.Tensor,
    kv: torch.Tensor,
    weights: torch.Tensor,
    q_pos: Optional[torch.Tensor] = None,
    compress_ratio: int = 1,
) -> torch.Tensor:
    """V4 indexer fused score returning ``[B, S, T] fp32``."""
    assert (
        q.dtype == torch.bfloat16 == kv.dtype
        and q.is_contiguous()
        and kv.is_contiguous()
    )
    assert q.dim() == 4 and kv.dim() == 3
    B, S, H, D = q.shape
    Bk, T, Dk = kv.shape
    assert B == Bk and D == Dk and weights.shape == (B, S, H)
    w = weights.contiguous()
    if w.dtype != torch.float32:
        w = w.float()
    mask_on = q_pos is not None
    if mask_on:
        qp = q_pos.contiguous()
        assert qp.shape == (B, S) and qp.dtype in (torch.int32, torch.int64)
        qp = qp if qp.dtype == torch.int32 else qp.to(torch.int32)
    else:
        qp = torch.empty(1, dtype=torch.int32, device=q.device)
    out = torch.empty((B, S, T), dtype=torch.float32, device=q.device)
    if S == 0 or T == 0:
        return out
    BS, BT = 16, 256 if T >= 256 else max(16, triton.next_power_of_2(T))
    p1 = (
        q,
        kv,
        w,
        qp,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv.stride(0),
        kv.stride(1),
    )
    p2 = (
        w.stride(0),
        w.stride(1),
        qp.stride(0) if mask_on else 0,
        out.stride(0),
        out.stride(1),
    )
    p3 = (S, T, H, D, compress_ratio, BS, BT, mask_on)
    _v4_indexer_score_fwd[(B, triton.cdiv(S, BS), triton.cdiv(T, BT))](
        *p1, *p2, *p3, num_warps=4, num_stages=2
    )
    return out
