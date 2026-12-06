"""Shared Triton helpers for LongCat-2.5 DSA indexers (FP8 primary & BF16 fallback).

Provides the 3 primitives shared by :class:`LongCatFp8Indexer` and
:class:`LongCatBf16Indexer`:
  - :func:`fused_indexer_q_k_norm_rope`: RMSNorm ``k`` + interleaved RoPE on ``(q, k)``.
  - :func:`fused_indexer_weights_proj`: zero-cast BF16/FP16 x FP32 head-gate projection.
  - :func:`select_indexer_topk`: top-k selection delegating to the shared DSV4 backend.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _indexer_qk_norm_rope_kernel(
    q_ptr,
    k_ptr,
    k_norm_w_ptr,
    cos_sin_ptr,
    q_positions_ptr,
    k_positions_ptr,
    q_out_ptr,
    k_out_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_cs: tl.constexpr,
    stride_qot: tl.constexpr,
    stride_qoh: tl.constexpr,
    stride_kot: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cp: tl.constexpr,
    t_q: tl.constexpr,
    t_k: tl.constexpr,
    block_size: tl.constexpr,
    eps,
    num_heads: tl.constexpr,
    HAS_KV_CACHE: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)

    # 64 even/odd pairs cover head_dim = 128; pairs 0..31 are RoPE'd (dims 0..63),
    # pairs 32..63 correspond to identity pass-through dims 64..127.
    pair_offs = tl.arange(0, 64)
    even_offs = pair_offs * 2
    odd_offs = even_offs + 1
    rope_mask = pair_offs < 32

    if head_idx < num_heads:
        if tok_idx >= t_q:
            return
        pos = tl.load(q_positions_ptr + tok_idx).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        q_base = q_ptr + tok_idx * stride_qt + head_idx * stride_qh
        qo_base = q_out_ptr + tok_idx * stride_qot + head_idx * stride_qoh
        q_e_raw = tl.load(q_base + even_offs)
        q_o_raw = tl.load(q_base + odd_offs)
        q_e = q_e_raw.to(tl.float32)
        q_o = q_o_raw.to(tl.float32)
        out_e = (q_e * cos_v - q_o * sin_v).to(q_e_raw.dtype)
        out_o = (q_o * cos_v + q_e * sin_v).to(q_o_raw.dtype)
        tl.store(qo_base + even_offs, out_e)
        tl.store(qo_base + odd_offs, out_o)
    else:
        if tok_idx >= t_k:
            return
        pos = tl.load(k_positions_ptr + tok_idx).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        k_base = k_ptr + tok_idx * stride_kt
        ko_base = k_out_ptr + tok_idx * stride_kot
        k_e_raw = tl.load(k_base + even_offs)
        k_o_raw = tl.load(k_base + odd_offs)
        k_e = k_e_raw.to(tl.float32)
        k_o = k_o_raw.to(tl.float32)
        w_e = tl.load(k_norm_w_ptr + even_offs).to(tl.float32)
        w_o = tl.load(k_norm_w_ptr + odd_offs).to(tl.float32)

        sum_sq = tl.sum(k_e * k_e + k_o * k_o, axis=0)
        rstd = tl.rsqrt(sum_sq / 128.0 + eps)
        kn_e = (k_e * rstd * w_e).to(k_e_raw.dtype).to(tl.float32)
        kn_o = (k_o * rstd * w_o).to(k_o_raw.dtype).to(tl.float32)

        out_e = (kn_e * cos_v - kn_o * sin_v).to(k_e_raw.dtype)
        out_o = (kn_o * cos_v + kn_e * sin_v).to(k_o_raw.dtype)
        tl.store(ko_base + even_offs, out_e)
        tl.store(ko_base + odd_offs, out_o)

        if HAS_KV_CACHE:
            slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
            if slot >= 0:
                blk = slot // block_size
                blk_off = slot % block_size
                c_base = kv_cache_ptr + blk * stride_cb + blk_off * stride_cp
                tl.store(c_base + even_offs, out_e)
                tl.store(c_base + odd_offs, out_o)


def _eager_indexer_q_k_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    indexer_kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    k_positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rope_dim = cos_sin_cache.shape[-1]
    half = rope_dim // 2
    q_pos = positions.to(torch.int64)
    k_pos = (k_positions if k_positions is not None else positions).to(torch.int64)

    q_out = torch.empty_like(q)
    if q.shape[0] > 0:
        q_cs = cos_sin_cache[q_pos].float()
        q_cos, q_sin = q_cs[:, :half].unsqueeze(1), q_cs[:, half:].unsqueeze(1)
        q_rope_f = q[:, :, :rope_dim].float()
        qe, qo = q_rope_f[:, :, 0::2], q_rope_f[:, :, 1::2]
        q_rot = torch.empty_like(q_rope_f)
        q_rot[:, :, 0::2] = qe * q_cos - qo * q_sin
        q_rot[:, :, 1::2] = qo * q_cos + qe * q_sin
        q_out = torch.cat([q_rot.to(q.dtype), q[:, :, rope_dim:]], dim=-1)

    k_out = torch.empty_like(k)
    if k.shape[0] > 0:
        k_cs = cos_sin_cache[k_pos].float()
        k_cos, k_sin = k_cs[:, :half], k_cs[:, half:]
        k_f = k.float()
        rstd = torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        k_normed = (k_f * rstd * k_norm_weight.float()).to(k.dtype)
        k_rope_f = k_normed[:, :rope_dim].float()
        ke, ko = k_rope_f[:, 0::2], k_rope_f[:, 1::2]
        k_rot = torch.empty_like(k_rope_f)
        k_rot[:, 0::2] = ke * k_cos - ko * k_sin
        k_rot[:, 1::2] = ko * k_cos + ke * k_sin
        k_out = torch.cat([k_rot.to(k.dtype), k_normed[:, rope_dim:]], dim=-1)

    if indexer_kv_cache is not None and slot_mapping is not None and k.shape[0] > 0:
        valid = slot_mapping >= 0
        if valid.any():
            block_size = indexer_kv_cache.shape[1]
            slots = slot_mapping[valid].to(torch.int64)
            indexer_kv_cache[slots // block_size, slots % block_size] = k_out[valid]

    return q_out, k_out


def fused_indexer_q_k_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-5,
    indexer_kv_cache: Optional[torch.Tensor] = None,
    slot_mapping: Optional[torch.Tensor] = None,
    k_positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm ``k`` before interleaved RoPE on ``(q, k)`` and optionally scatter ``k``.

    Supports ``T_q != T_k`` when ``k_positions`` is provided (e.g., CP prefill).
    """
    t_q, num_heads, head_dim = q.shape
    t_k = k.shape[0]
    if t_q == 0 and t_k == 0:
        return torch.empty_like(q), torch.empty_like(k)

    k_pos_use = k_positions if k_positions is not None else positions
    can_triton = (
        q.is_cuda
        and k.is_cuda
        and k_norm_weight.is_cuda
        and cos_sin_cache.is_cuda
        and positions.is_cuda
        and k_pos_use.is_cuda
        and head_dim == 128
        and cos_sin_cache.shape[-1] == 64
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and k_norm_weight.shape == (128,)
        and positions.shape[0] == t_q
        and k_pos_use.shape[0] == t_k
    )
    if not can_triton:
        return _eager_indexer_q_k_norm_rope(
            q,
            k,
            k_norm_weight,
            cos_sin_cache,
            positions,
            eps,
            indexer_kv_cache,
            slot_mapping,
            k_positions=k_positions,
        )

    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    has_kv = indexer_kv_cache is not None and slot_mapping is not None and t_k > 0
    kv_ptr = indexer_kv_cache if has_kv else k_out
    slot_ptr = slot_mapping if has_kv else k_pos_use
    stride_cb = indexer_kv_cache.stride(0) if has_kv else 0
    stride_cp = indexer_kv_cache.stride(1) if has_kv else 0
    block_size = indexer_kv_cache.shape[1] if has_kv else 1

    _indexer_qk_norm_rope_kernel[(max(t_q, t_k), num_heads + 1)](
        q,
        k,
        k_norm_weight,
        cos_sin_cache,
        positions,
        k_pos_use,
        q_out,
        k_out,
        kv_ptr,
        slot_ptr,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        cos_sin_cache.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        stride_cb,
        stride_cp,
        t_q=t_q,
        t_k=t_k,
        block_size=block_size,
        eps=float(eps),
        num_heads=num_heads,
        HAS_KV_CACHE=has_kv,
    )
    return q_out, k_out


@triton.jit(do_not_specialize=["M"])
def _indexer_weights_proj_small_m_splitk_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_k * k_chunk
    k_end = tl.minimum(k_start + k_chunk, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k0 = k_start
    while k0 < k_end:
        k_idx = k0 + offs_k
        k_mask = k_idx < k_end
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        k0 += BLOCK_K

    base = partial_ptr + pid_k.to(tl.int64) * (M.to(tl.int64) * N)
    tl.store(
        base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _indexer_weights_proj_bf16_split_splitk_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    IS_X_BF16: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_k * k_chunk
    k_end = tl.minimum(k_start + k_chunk, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k0 = k_start
    while k0 < k_end:
        k_idx = k0 + offs_k
        k_mask = k_idx < k_end
        x_val = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_f32 = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w0 = w_f32.to(tl.bfloat16)
        r1 = w_f32 - w0.to(tl.float32)
        w1 = r1.to(tl.bfloat16)
        w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
        if IS_X_BF16:
            x0 = x_val.to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc_lo = tl.dot(x0, tl.trans(w1), acc=acc_lo)
            acc_lo = tl.dot(x0, tl.trans(w2), acc=acc_lo)
        else:
            x_f32 = x_val.to(tl.float32)
            x0 = x_f32.to(tl.bfloat16)
            x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc_lo = tl.dot(x0, tl.trans(w1), acc=acc_lo)
            acc_lo = tl.dot(x0, tl.trans(w2), acc=acc_lo)
            acc_lo = tl.dot(x1, tl.trans(w0), acc=acc_lo)
            acc_lo = tl.dot(x1, tl.trans(w1), acc=acc_lo)
        k0 += BLOCK_K

    acc = acc + acc_lo
    base = partial_ptr + pid_k.to(tl.int64) * (M.to(tl.int64) * N)
    tl.store(
        base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["MN"])
def _indexer_weights_proj_reduce_splitk_kernel(
    partial_ptr,
    out_ptr,
    MN,
    SPLIT_K: tl.constexpr,
    BLOCK_MN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_MN + tl.arange(0, BLOCK_MN)
    mask = offs < MN
    acc = tl.zeros((BLOCK_MN,), dtype=tl.float32)
    mn64 = tl.full((), MN, tl.int64)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + k * mn64 + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _indexer_weights_proj_bf16_split_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_X_BF16: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        k_mask = k_idx < K
        x_val = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_f32 = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w0 = w_f32.to(tl.bfloat16)
        r1 = w_f32 - w0.to(tl.float32)
        w1 = r1.to(tl.bfloat16)
        w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
        if IS_X_BF16:
            x0 = x_val.to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc_lo = tl.dot(x0, tl.trans(w1), acc=acc_lo)
            acc_lo = tl.dot(x0, tl.trans(w2), acc=acc_lo)
        else:
            x_f32 = x_val.to(tl.float32)
            x0 = x_f32.to(tl.bfloat16)
            x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc_lo = tl.dot(x0, tl.trans(w1), acc=acc_lo)
            acc_lo = tl.dot(x0, tl.trans(w2), acc=acc_lo)
            acc_lo = tl.dot(x1, tl.trans(w0), acc=acc_lo)
            acc_lo = tl.dot(x1, tl.trans(w1), acc=acc_lo)

    acc = acc + acc_lo
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _indexer_weights_proj_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    T,
    H: tl.constexpr,
    N: tl.constexpr,
    stride_xt,
    stride_wn,
    stride_ot,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < T
    offs_k = tl.arange(0, BK)
    n0 = pid_n * 4

    acc0 = tl.zeros((BM,), dtype=tl.float32)
    acc1 = tl.zeros((BM,), dtype=tl.float32)
    acc2 = tl.zeros((BM,), dtype=tl.float32)
    acc3 = tl.zeros((BM,), dtype=tl.float32)

    m0 = n0 < N
    m1 = (n0 + 1) < N
    m2 = (n0 + 2) < N
    m3 = (n0 + 3) < N

    for k0 in range(0, H, BK):
        k_offs = k0 + offs_k
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xt + k_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        w0 = tl.load(w_ptr + (n0 + 0) * stride_wn + k_offs, mask=m0, other=0.0).to(
            tl.float32
        )
        w1 = tl.load(w_ptr + (n0 + 1) * stride_wn + k_offs, mask=m1, other=0.0).to(
            tl.float32
        )
        w2 = tl.load(w_ptr + (n0 + 2) * stride_wn + k_offs, mask=m2, other=0.0).to(
            tl.float32
        )
        w3 = tl.load(w_ptr + (n0 + 3) * stride_wn + k_offs, mask=m3, other=0.0).to(
            tl.float32
        )
        acc0 += tl.sum(x_tile * w0[None, :], axis=1)
        acc1 += tl.sum(x_tile * w1[None, :], axis=1)
        acc2 += tl.sum(x_tile * w2[None, :], axis=1)
        acc3 += tl.sum(x_tile * w3[None, :], axis=1)

    tl.store(out_ptr + offs_m * stride_ot + (n0 + 0), acc0, mask=m_mask & m0)
    tl.store(out_ptr + offs_m * stride_ot + (n0 + 1), acc1, mask=m_mask & m1)
    tl.store(out_ptr + offs_m * stride_ot + (n0 + 2), acc2, mask=m_mask & m2)
    tl.store(out_ptr + offs_m * stride_ot + (n0 + 3), acc3, mask=m_mask & m3)


def _reduce_weights_proj_splitk(
    partial: torch.Tensor, t_tokens: int, num_heads: int, split_k: int
) -> torch.Tensor:
    out = torch.empty((t_tokens, num_heads), device=partial.device, dtype=torch.float32)
    mn = t_tokens * num_heads
    bmn = min(1024, max(32, triton.next_power_of_2(mn)))
    _indexer_weights_proj_reduce_splitk_kernel[(triton.cdiv(mn, bmn),)](
        partial,
        out,
        mn,
        SPLIT_K=split_k,
        BLOCK_MN=bmn,
        num_warps=4,
    )
    return out


_WP_MM_OUT_FP32_OK: Optional[bool] = None


@triton.jit
def _split_fp32_to_bf16_triplet_t_kernel(
    w_ptr,
    w_t_ptr,
    K: tl.constexpr,
    N: tl.constexpr,
    stride_wn,
    stride_tk,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pk = tl.program_id(0)
    pn = tl.program_id(1)
    offs_k = pk * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    wf = tl.load(
        w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None], mask=mask, other=0.0
    ).to(tl.float32)
    w0 = wf.to(tl.bfloat16)
    r1 = wf - w0.to(tl.float32)
    w1 = r1.to(tl.bfloat16)
    w2 = (r1 - w1.to(tl.float32)).to(tl.bfloat16)
    base = w_t_ptr + offs_k[:, None].to(tl.int64) * stride_tk + offs_n[None, :]
    tl.store(base, w0, mask=mask)
    tl.store(base + N, w1, mask=mask)
    tl.store(base + 2 * N, w2, mask=mask)


@triton.jit(do_not_specialize=["M"])
def _wp_triplet_add_fp32_kernel(
    pair_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    stride_pm,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    base = pair_ptr + offs_m[:, None].to(tl.int64) * stride_pm + offs_n[None, :]
    s = (
        tl.load(base, mask=mask, other=0.0)
        + tl.load(base + N, mask=mask, other=0.0)
        + tl.load(base + 2 * N, mask=mask, other=0.0)
    )
    tl.store(
        out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :],
        s,
        mask=mask,
    )


def split_fp32_weights_proj_triplet_t(weights_proj_w: torch.Tensor) -> torch.Tensor:
    """Pack ``[N, K]`` FP32 weights into ``[K, 3*N]`` BF16 3-term split transposed."""
    num_heads, hidden_size = int(weights_proj_w.shape[0]), int(weights_proj_w.shape[1])
    wt = torch.empty(
        (hidden_size, 3 * num_heads),
        device=weights_proj_w.device,
        dtype=torch.bfloat16,
    )
    if num_heads == 0 or hidden_size == 0:
        return wt
    bn = min(32, max(16, triton.next_power_of_2(num_heads)))
    grid = (triton.cdiv(hidden_size, 128), triton.cdiv(num_heads, bn))
    _split_fp32_to_bf16_triplet_t_kernel[grid](
        weights_proj_w,
        wt,
        K=hidden_size,
        N=num_heads,
        stride_wn=weights_proj_w.stride(0),
        stride_tk=wt.stride(0),
        BLOCK_K=128,
        BLOCK_N=bn,
        num_warps=4,
    )
    return wt


def can_use_mm_out_fp32() -> bool:
    """Return whether ``torch.mm(..., out_dtype=torch.float32)`` is supported."""
    global _WP_MM_OUT_FP32_OK
    if _WP_MM_OUT_FP32_OK is None:
        try:
            a = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            b = torch.empty((16, 16), device="cuda", dtype=torch.bfloat16)
            _ = torch.mm(a, b, out_dtype=torch.float32)
            _WP_MM_OUT_FP32_OK = True
        except (TypeError, RuntimeError):
            _WP_MM_OUT_FP32_OK = False
    return bool(_WP_MM_OUT_FP32_OK)


def _launch_weights_proj_mm_triplet(
    hidden_states: torch.Tensor,
    weights_proj_w: torch.Tensor,
    t_tokens: int,
    num_heads: int,
) -> Optional[torch.Tensor]:
    global _WP_MM_OUT_FP32_OK
    if not can_use_mm_out_fp32():
        return None
    wt = split_fp32_weights_proj_triplet_t(weights_proj_w)
    try:
        tri = torch.mm(hidden_states, wt, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        _WP_MM_OUT_FP32_OK = False
        return None
    out = torch.empty(
        (t_tokens, num_heads), device=hidden_states.device, dtype=torch.float32
    )
    bn = min(32, max(16, triton.next_power_of_2(num_heads)))
    _wp_triplet_add_fp32_kernel[
        (triton.cdiv(t_tokens, 32), triton.cdiv(num_heads, bn))
    ](
        tri,
        out,
        t_tokens,
        N=num_heads,
        stride_pm=tri.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=32,
        BLOCK_N=bn,
        num_warps=4,
    )
    return out


def _launch_weights_proj_bf16_split(
    hidden_states: torch.Tensor,
    weights_proj_w: torch.Tensor,
    t_tokens: int,
    hidden_size: int,
    num_heads: int,
) -> torch.Tensor:
    is_x_bf16 = hidden_states.dtype == torch.bfloat16
    bn = max(16, min(32, triton.next_power_of_2(num_heads)))
    if t_tokens <= 4096:
        bm, bk, target_sk = (16, 128, 16) if t_tokens <= 128 else (16, 64, 8)
        sk = min(target_sk, max(1, hidden_size // bk))
        if sk > 1:
            partial = torch.empty(
                (sk, t_tokens, num_heads),
                device=hidden_states.device,
                dtype=torch.float32,
            )
            grid_sk = (triton.cdiv(t_tokens, bm), triton.cdiv(num_heads, bn), sk)
            _indexer_weights_proj_bf16_split_splitk_kernel[grid_sk](
                hidden_states,
                weights_proj_w,
                partial,
                t_tokens,
                N=num_heads,
                K=hidden_size,
                stride_xm=hidden_states.stride(0),
                stride_wn=weights_proj_w.stride(0),
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                SPLIT_K=sk,
                IS_X_BF16=is_x_bf16,
                num_warps=4,
                num_stages=3,
            )
            return _reduce_weights_proj_splitk(partial, t_tokens, num_heads, sk)

    bm, bk = 128, 128
    out = torch.empty(
        (t_tokens, num_heads), device=hidden_states.device, dtype=torch.float32
    )
    grid = (triton.cdiv(t_tokens, bm), triton.cdiv(num_heads, bn))
    _indexer_weights_proj_bf16_split_kernel[grid](
        hidden_states,
        weights_proj_w,
        out,
        t_tokens,
        N=num_heads,
        K=hidden_size,
        stride_xm=hidden_states.stride(0),
        stride_wn=weights_proj_w.stride(0),
        stride_om=out.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        IS_X_BF16=is_x_bf16,
        num_warps=8,
        num_stages=3,
    )
    return out


def _launch_weights_proj_simt(
    hidden_states: torch.Tensor,
    weights_proj_w: torch.Tensor,
    t_tokens: int,
    hidden_size: int,
    num_heads: int,
) -> torch.Tensor:
    if t_tokens <= 8:
        bm = 1
        bk = next((c for c in (512, 256, 128, 64) if hidden_size % c == 0), 64)
    elif t_tokens <= 256:
        bm = 8
        bk = next((c for c in (256, 128, 64) if hidden_size % c == 0), 64)
    else:
        bm = 16
        bk = 128 if hidden_size % 128 == 0 else 64

    out = torch.empty(
        (t_tokens, num_heads), device=hidden_states.device, dtype=torch.float32
    )
    grid = (triton.cdiv(t_tokens, bm), triton.cdiv(num_heads, 4))
    _indexer_weights_proj_kernel[grid](
        hidden_states,
        weights_proj_w,
        out,
        t_tokens,
        H=hidden_size,
        N=num_heads,
        stride_xt=hidden_states.stride(0),
        stride_wn=weights_proj_w.stride(0),
        stride_ot=out.stride(0),
        BM=bm,
        BK=bk,
    )
    return out


def fused_indexer_weights_proj(
    hidden_states: torch.Tensor,
    weights_proj_w: torch.Tensor,
) -> torch.Tensor:
    """Project BF16/FP16 ``hidden_states`` against FP32 ``weights_proj_w`` without global FP32 cast."""
    if (
        not hidden_states.is_cuda
        or not weights_proj_w.is_cuda
        or hidden_states.dim() != 2
        or weights_proj_w.dim() != 2
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or hidden_states.stride(-1) != 1
        or weights_proj_w.stride(-1) != 1
        or hidden_states.shape[1] != weights_proj_w.shape[1]
    ):
        return F.linear(hidden_states.float(), weights_proj_w)

    t_tokens, hidden_size = hidden_states.shape
    num_heads = weights_proj_w.shape[0]
    if t_tokens == 0 or num_heads == 0:
        return torch.empty(
            (t_tokens, num_heads), device=hidden_states.device, dtype=torch.float32
        )
    if hidden_size == 0:
        return F.linear(hidden_states.float(), weights_proj_w)

    # Small decode (T <= 8): deterministic split-K FP32 accumulation saturates
    # all SMs on SM90/SM103 (~1.7-2.0x faster than single-block SIMT).
    if t_tokens <= 8 and hidden_size >= 512:
        bm = triton.next_power_of_2(t_tokens)
        bn, bk = 4, 256
        sk = min(16, max(1, hidden_size // bk))
        if sk > 1:
            partial = torch.empty(
                (sk, t_tokens, num_heads),
                device=hidden_states.device,
                dtype=torch.float32,
            )
            grid_sk = (triton.cdiv(t_tokens, bm), triton.cdiv(num_heads, bn), sk)
            _indexer_weights_proj_small_m_splitk_kernel[grid_sk](
                hidden_states,
                weights_proj_w,
                partial,
                t_tokens,
                N=num_heads,
                K=hidden_size,
                stride_xm=hidden_states.stride(0),
                stride_wn=weights_proj_w.stride(0),
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                SPLIT_K=sk,
                num_warps=4,
            )
            return _reduce_weights_proj_splitk(partial, t_tokens, num_heads, sk)

    # Large batches or CUDA Graph medium batches (BF16 x 3-term split FP32 cuBLAS GEMM).
    use_mm_triplet = (
        hidden_states.dtype == torch.bfloat16
        and weights_proj_w.dtype == torch.float32
        and hidden_size >= 128
        and (
            t_tokens >= 2048
            or (t_tokens >= 32 and torch.cuda.is_current_stream_capturing())
        )
    )
    if use_mm_triplet:
        out_mm = _launch_weights_proj_mm_triplet(
            hidden_states, weights_proj_w, t_tokens, num_heads
        )
        if out_mm is not None:
            return out_mm

    # Medium/large batches (T >= 9, K >= 128): 3-term BF16 split Tensor Core
    # GEMM (with deterministic split-K for T <= 4096) for ~1e-5 FP32 parity.
    if t_tokens >= 9 and hidden_size >= 128:
        return _launch_weights_proj_bf16_split(
            hidden_states, weights_proj_w, t_tokens, hidden_size, num_heads
        )

    if hidden_size % 64 != 0:
        return F.linear(hidden_states.float(), weights_proj_w)
    return _launch_weights_proj_simt(
        hidden_states, weights_proj_w, t_tokens, hidden_size, num_heads
    )


_FAST_TOPK_V2_FN: Any = None
_FAST_TOPK_V2_PROBED = False
_DSV4_SELECT_TOPK_FN: Any = None
_DSV4_SELECT_TOPK_PROBED = False


def _get_fast_topk_v2() -> Any:
    global _FAST_TOPK_V2_FN, _FAST_TOPK_V2_PROBED
    if not _FAST_TOPK_V2_PROBED:
        _FAST_TOPK_V2_PROBED = True
        try:
            from rtp_llm.models_py.kernels.cuda.fast_topk import fast_topk_v2

            _FAST_TOPK_V2_FN = fast_topk_v2
        except Exception:
            _FAST_TOPK_V2_FN = None
    return _FAST_TOPK_V2_FN


def _get_dsv4_select_topk() -> Any:
    global _DSV4_SELECT_TOPK_FN, _DSV4_SELECT_TOPK_PROBED
    if not _DSV4_SELECT_TOPK_PROBED:
        _DSV4_SELECT_TOPK_PROBED = True
        try:
            from rtp_llm.models_py.modules.dsv4.indexer_topk import (
                select_indexer_topk as _dsv4_select_indexer_topk,
            )

            _DSV4_SELECT_TOPK_FN = _dsv4_select_indexer_topk
        except Exception:
            _DSV4_SELECT_TOPK_FN = None
    return _DSV4_SELECT_TOPK_FN


def _can_use_direct_fast_topk_v2(
    scores: torch.Tensor,
    topk: int,
    valid_lengths: Optional[torch.Tensor],
    offset: int,
    valid_lengths_prevalidated: bool,
) -> bool:
    return (
        topk == 2048
        and valid_lengths_prevalidated
        and valid_lengths is not None
        and scores.is_cuda
        and scores.dtype == torch.float32
        and scores.dim() == 2
        and scores.is_contiguous()
        and valid_lengths.is_cuda
        and valid_lengths.dtype == torch.int32
        and valid_lengths.dim() == 1
        and valid_lengths.is_contiguous()
        and valid_lengths.shape[0] == scores.shape[0]
        and offset == 0
    )


def _torch_select_indexer_topk(
    scores: torch.Tensor,
    topk: int,
    valid_lengths: Optional[torch.Tensor],
    offset: int,
) -> torch.Tensor:
    t_q, cols = scores.shape
    k_use = min(topk, cols)
    _, idx = torch.topk(scores, k=k_use, dim=-1, largest=True, sorted=False)
    idx_i32 = idx.to(torch.int32)
    if k_use < topk:
        pad = torch.full(
            (t_q, topk - k_use), -1, device=scores.device, dtype=torch.int32
        )
        idx_i32 = torch.cat([idx_i32, pad], dim=-1)

    if valid_lengths is not None:
        lengths = valid_lengths.to(device=scores.device, dtype=torch.int32).view(-1, 1)
        idx_i32 = torch.where(idx_i32 < lengths, idx_i32, -1)
    if offset != 0:
        idx_i32 = torch.where(idx_i32 >= 0, idx_i32 + offset, idx_i32)
    return idx_i32


def select_indexer_topk(
    scores: torch.Tensor,
    topk: int,
    valid_lengths: Optional[torch.Tensor] = None,
    offset: int = 0,
    *,
    valid_lengths_prevalidated: bool = False,
) -> torch.Tensor:
    """Select top-``topk`` ``int32`` indices from indexer scores with ``-1`` padding.

    Uses ``fast_topk_v2`` directly on prevalidated CUDA ``topk=2048`` inputs to
    eliminate per-layer ``_to_copy``/``clamp_`` glue, delegating all other cases
    to the shared DSV4 backend with a clean ``torch.topk`` fallback.
    """
    t_q = scores.shape[0]
    if t_q == 0 or topk <= 0:
        return torch.empty((t_q, topk), device=scores.device, dtype=torch.int32)

    if _can_use_direct_fast_topk_v2(
        scores, topk, valid_lengths, offset, valid_lengths_prevalidated
    ):
        fast_fn = _get_fast_topk_v2()
        if fast_fn is not None:
            try:
                return fast_fn(scores, valid_lengths, 2048)
            except Exception:
                pass

    dsv4_fn = _get_dsv4_select_topk()
    if dsv4_fn is not None:
        try:
            return dsv4_fn(scores, topk, lengths=valid_lengths, offset=offset)
        except Exception:
            pass

    return _torch_select_indexer_topk(scores, topk, valid_lengths, offset)


def resolve_prefill_length_meta(
    attention_inputs: Any,
    fallback_max_input: int,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, int]:
    """Resolve and cache ``(has_prefix, max_input_len)`` once per forward step.

    Uses host CPU length tensors on ``attention_inputs`` whenever present (zero
    CUDA synchronization) and memoizes the result in the per-forward
    ``shared_cache`` so all 38 decoder layers pay at most a single lookup.
    """
    cache_key = ("prefill_len_meta", id(attention_inputs))
    if shared_cache is not None and cache_key in shared_cache:
        return shared_cache[cache_key]

    pref = attention_inputs.prefix_lengths
    has_prefix = pref is not None and pref.numel() > 0 and int(pref.max().item()) > 0

    in_lens = attention_inputs.input_lengths
    if in_lens is not None and in_lens.numel() > 0:
        max_input = int(in_lens.max().item())
    else:
        max_input = int(fallback_max_input)

    result = (has_prefix, max_input)
    if shared_cache is not None:
        shared_cache[cache_key] = result
    return result


def resolve_cp_max_kv_len(
    attention_inputs: Any,
    cp_params: Any,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    """Resolve CP prefill ``max_kv_len`` once per forward without GPU syncs.

    Prefers host CPU tensors on ``attention_inputs.context_parallel_info``
    (zero CUDA sync), falling back to a single cached reduction of
    ``cp_params.cu_kv_seqlens_global`` on layer 0.
    """
    cache_key = ("cp_max_kv_len", id(attention_inputs), id(cp_params))
    if shared_cache is not None and cache_key in shared_cache:
        return shared_cache[cache_key]

    max_kv: Optional[int] = None
    cp_info = attention_inputs.context_parallel_info
    if cp_info is not None:
        act_cpu = cp_info.prefill_actual_input_lengths_cpu
        if act_cpu is not None and act_cpu.device.type == "cpu" and act_cpu.numel() > 0:
            pref_cpu = cp_info.prefill_prefix_lengths_cpu
            if (
                pref_cpu is None
                or pref_cpu.device.type != "cpu"
                or pref_cpu.numel() != act_cpu.numel()
            ):
                pref_cand = attention_inputs.prefix_lengths
                pref_cpu = (
                    pref_cand
                    if (
                        pref_cand is not None
                        and pref_cand.device.type == "cpu"
                        and pref_cand.numel() == act_cpu.numel()
                    )
                    else None
                )
            if pref_cpu is not None:
                max_kv = int((act_cpu + pref_cpu).max().item())
            else:
                pref_raw = attention_inputs.prefix_lengths
                if pref_raw is None or pref_raw.numel() == 0:
                    max_kv = int(act_cpu.max().item())

    if max_kv is None:
        cu_k = cp_params.cu_kv_seqlens_global if cp_params is not None else None
        if cu_k is not None and cu_k.numel() > 1:
            max_kv = int((cu_k[1:] - cu_k[:-1]).max().item())

    if shared_cache is not None and max_kv is not None:
        shared_cache[cache_key] = max_kv
    return max_kv


__all__ = [
    "fused_indexer_q_k_norm_rope",
    "fused_indexer_weights_proj",
    "resolve_cp_max_kv_len",
    "resolve_prefill_length_meta",
    "select_indexer_topk",
]
