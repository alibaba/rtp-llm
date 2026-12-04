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
    """RMSNorm ``k`` before interleaved RoPE on ``(q, k)`` and optionally scatter ``k``."""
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
        raise ValueError(
            "fused_indexer_q_k_norm_rope requires contiguous CUDA inputs with head_dim=128 and rope_dim=64"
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


def _launch_weights_proj_bf16_split(
    hidden_states: torch.Tensor,
    weights_proj_w: torch.Tensor,
    t_tokens: int,
    hidden_size: int,
    num_heads: int,
) -> torch.Tensor:
    is_x_bf16 = hidden_states.dtype == torch.bfloat16
    bn = max(16, min(32, triton.next_power_of_2(num_heads)))
    bm, bk = (16, 128) if t_tokens <= 64 else (128, 128)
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
        num_warps=4 if bm <= 16 else 8,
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


__all__ = [
    "fused_indexer_q_k_norm_rope",
    "fused_indexer_weights_proj",
    "resolve_prefill_length_meta",
    "select_indexer_topk",
]
