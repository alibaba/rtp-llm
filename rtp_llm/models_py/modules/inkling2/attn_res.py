"""Fused SM103 Blackwell Triton kernels and CUDA-Graph-safe state for Inkling-2
Block Attention Residuals, Cross-Pass Message Attention Residuals, and MessageGate.

Supports both ``Inkling-2-Small`` (H=4608, 48 layers, 6 layers/block, MAX_BLOCKS=9)
and ``Inkling-2-Mini`` (H=2304, 24 layers with 3-pass recurrent loop, gate_rank=64).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from .sconv import (
    _cdiv,
    _next_pow2,
    get_cuda_launch_ctx,
    launch_triton_fast,
    stride_spec,
    triton_ptr_spec,
)

DEFAULT_MAX_BLOCKS = 9
DEFAULT_RMS_NORM_EPS = 1e-6


# ---------------------------------------------------------------------------
# Fused Block / Message AttnRes + Optional Output T5 RMSNorm Triton Kernels
# ---------------------------------------------------------------------------

_ATTN_RES_NO_SPEC = ("M", "inv_H", "inv_sqrt_H", "eps")


@triton.jit(do_not_specialize=_ATTN_RES_NO_SPEC)
def _fused_attn_res_rmsnorm_reg_kernel(
    states_ptr,  # [M, T, H] BF16/FP32
    queries_ptr,  # [Q, H] FP32/BF16
    norm_w_ptr,  # [Q, H] BF16/FP32 (unused when not HAS_NORM)
    out_ptr,  # [Q, T, H] BF16/FP32
    stride_s_m: tl.int64,
    stride_s_t: tl.int64,
    stride_q_q: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    M,  # runtime active block count (1..M_PAD)
    H,
    inv_H,
    inv_sqrt_H,
    eps,
    Q: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr,
    HAS_NORM: tl.constexpr,
    QUERIES_PRESCALED: tl.constexpr,
):
    """Single-CTA-per-token fused AttnRes (+ optional T5 RMSNorm) for H <= 8192.

    Algebraic fusion eliminates all intermediate [T, M, H] HBM traffic:
      1. Pass 1 computes sum_sq[m] = sum_h S[m,t,h]^2 AND raw_dot[q,m] = sum_h Q[q,h]*S[m,t,h]
         in a single pass over states[:, t, :], pinning S[:, t, :] in L2 via evict_last.
      2. Because inv_rms[m] is scalar per block, logit[q,m] = raw_dot[q,m] * inv_rms[m] * scale
         is algebraically identical to (Q[q] . S_norm[m]) / sqrt(H), followed by FP32 softmax
         in registers over M <= M_PAD blocks.
      3. Pass 2 synthesizes out[q] = sum_m w_eff[q,m] * S[m,t,:] from L2 (evict_first)
         directly into registers, optionally applies T5 RMSNorm in registers, and writes out.
    """
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M

    q_scale = 1.0 if QUERIES_PRESCALED else inv_sqrt_H

    # Load queries once into registers (shared across all tokens -> L2 resident).
    q0 = tl.load(
        queries_ptr + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last"
    ).to(tl.float32)
    if Q >= 2:
        q1 = tl.load(
            queries_ptr + stride_q_q + h_offs,
            mask=h_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
    if Q >= 3:
        q2 = tl.load(
            queries_ptr + 2 * stride_q_q + h_offs,
            mask=h_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
    if Q >= 4:
        q3 = tl.load(
            queries_ptr + 3 * stride_q_q + h_offs,
            mask=h_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot0 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 2:
        dot1 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 3:
        dot2 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 4:
        dot3 = tl.zeros([M_PAD], dtype=tl.float32)

    s_tok_base = states_ptr + t * stride_s_t + h_offs

    # Pass 1: accumulate per-block sum_sq and raw dot products in one HBM read pass.
    for m in range(M):
        s = tl.load(
            s_tok_base + m * stride_s_m,
            mask=h_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        m_sel = m_offs == m
        sum_sq = tl.where(m_sel, tl.sum(s * s, axis=0), sum_sq)
        dot0 = tl.where(m_sel, tl.sum(s * q0, axis=0), dot0)
        if Q >= 2:
            dot1 = tl.where(m_sel, tl.sum(s * q1, axis=0), dot1)
        if Q >= 3:
            dot2 = tl.where(m_sel, tl.sum(s * q2, axis=0), dot2)
        if Q >= 4:
            dot3 = tl.where(m_sel, tl.sum(s * q3, axis=0), dot3)

    inv_rms = tl.where(m_mask, tl.rsqrt(sum_sq * inv_H + eps), 0.0)
    logit_scale = inv_rms * q_scale

    # Numerically stable FP32 softmax across M blocks for each query.
    l0 = tl.where(m_mask, dot0 * logit_scale, -float("inf"))
    e0 = tl.where(m_mask, tl.exp(l0 - tl.max(l0, axis=0)), 0.0)
    a0 = e0 / tl.sum(e0, axis=0)
    w0 = a0 * inv_rms if NORMALIZE_VALUES else a0

    if Q >= 2:
        l1 = tl.where(m_mask, dot1 * logit_scale, -float("inf"))
        e1 = tl.where(m_mask, tl.exp(l1 - tl.max(l1, axis=0)), 0.0)
        a1 = e1 / tl.sum(e1, axis=0)
        w1 = a1 * inv_rms if NORMALIZE_VALUES else a1
    if Q >= 3:
        l2 = tl.where(m_mask, dot2 * logit_scale, -float("inf"))
        e2 = tl.where(m_mask, tl.exp(l2 - tl.max(l2, axis=0)), 0.0)
        a2 = e2 / tl.sum(e2, axis=0)
        w2 = a2 * inv_rms if NORMALIZE_VALUES else a2
    if Q >= 4:
        l3 = tl.where(m_mask, dot3 * logit_scale, -float("inf"))
        e3 = tl.where(m_mask, tl.exp(l3 - tl.max(l3, axis=0)), 0.0)
        a3 = e3 / tl.sum(e3, axis=0)
        w3 = a3 * inv_rms if NORMALIZE_VALUES else a3

    # Pass 2: weighted sum directly into registers (S hits L1/L2).
    out0 = tl.zeros([BLOCK_H], dtype=tl.float32)
    if Q >= 2:
        out1 = tl.zeros([BLOCK_H], dtype=tl.float32)
    if Q >= 3:
        out2 = tl.zeros([BLOCK_H], dtype=tl.float32)
    if Q >= 4:
        out3 = tl.zeros([BLOCK_H], dtype=tl.float32)

    for m in range(M):
        s = tl.load(
            s_tok_base + m * stride_s_m,
            mask=h_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        m_sel = m_offs == m
        out0 += tl.sum(tl.where(m_sel, w0, 0.0), axis=0) * s
        if Q >= 2:
            out1 += tl.sum(tl.where(m_sel, w1, 0.0), axis=0) * s
        if Q >= 3:
            out2 += tl.sum(tl.where(m_sel, w2, 0.0), axis=0) * s
        if Q >= 4:
            out3 += tl.sum(tl.where(m_sel, w3, 0.0), axis=0) * s

    # Optional fused T5 RMSNorm (no +1 offset) and direct store.
    o_tok_base = out_ptr + t * stride_o_t + h_offs

    if HAS_NORM:
        g0 = tl.load(
            norm_w_ptr + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        out0 = out0 * tl.rsqrt(tl.sum(out0 * out0, axis=0) * inv_H + eps) * g0
    tl.store(o_tok_base, out0.to(out_ptr.dtype.element_ty), mask=h_mask)

    if Q >= 2:
        if HAS_NORM:
            g1 = tl.load(
                norm_w_ptr + stride_nw_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            out1 = out1 * tl.rsqrt(tl.sum(out1 * out1, axis=0) * inv_H + eps) * g1
        tl.store(
            o_tok_base + stride_o_q, out1.to(out_ptr.dtype.element_ty), mask=h_mask
        )

    if Q >= 3:
        if HAS_NORM:
            g2 = tl.load(
                norm_w_ptr + 2 * stride_nw_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            out2 = out2 * tl.rsqrt(tl.sum(out2 * out2, axis=0) * inv_H + eps) * g2
        tl.store(
            o_tok_base + 2 * stride_o_q, out2.to(out_ptr.dtype.element_ty), mask=h_mask
        )

    if Q >= 4:
        if HAS_NORM:
            g3 = tl.load(
                norm_w_ptr + 3 * stride_nw_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            out3 = out3 * tl.rsqrt(tl.sum(out3 * out3, axis=0) * inv_H + eps) * g3
        tl.store(
            o_tok_base + 3 * stride_o_q, out3.to(out_ptr.dtype.element_ty), mask=h_mask
        )


@triton.jit(do_not_specialize=_ATTN_RES_NO_SPEC)
def _fused_attn_res_rmsnorm_chunked_kernel(
    states_ptr,  # [M, T, H]
    queries_ptr,  # [Q, H]
    norm_w_ptr,  # [Q, H]
    out_ptr,  # [Q, T, H]
    stride_s_m: tl.int64,
    stride_s_t: tl.int64,
    stride_q_q: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    M,
    H,
    inv_H,
    inv_sqrt_H,
    eps,
    Q: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr,
    HAS_NORM: tl.constexpr,
    QUERIES_PRESCALED: tl.constexpr,
):
    """Chunked-H fused AttnRes (+ optional T5 RMSNorm) with tiny register footprint.

    Ideal for arbitrary large H (> 8192) and high-occupancy streaming on H = 4608
    (where 4608 = 9 * 512 has zero masked lanes).
    """
    t = tl.program_id(0).to(tl.int64)
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    q_scale = 1.0 if QUERIES_PRESCALED else inv_sqrt_H

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot0 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 2:
        dot1 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 3:
        dot2 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 4:
        dot3 = tl.zeros([M_PAD], dtype=tl.float32)

    s_tok_base = states_ptr + t * stride_s_t
    o_tok_base = out_ptr + t * stride_o_t

    # Pass 1: chunked 2D [M_PAD, BLOCK_H] loads for sum_sq and raw_dot.
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mh_mask = m_mask[:, None] & h_mask[None, :]
        s_tile = tl.load(
            s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :],
            mask=mh_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        sum_sq += tl.sum(s_tile * s_tile, axis=1)

        q0_c = tl.load(
            queries_ptr + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        dot0 += tl.sum(s_tile * q0_c[None, :], axis=1)
        if Q >= 2:
            q1_c = tl.load(
                queries_ptr + stride_q_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            dot1 += tl.sum(s_tile * q1_c[None, :], axis=1)
        if Q >= 3:
            q2_c = tl.load(
                queries_ptr + 2 * stride_q_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            dot2 += tl.sum(s_tile * q2_c[None, :], axis=1)
        if Q >= 4:
            q3_c = tl.load(
                queries_ptr + 3 * stride_q_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            dot3 += tl.sum(s_tile * q3_c[None, :], axis=1)

    inv_rms = tl.where(m_mask, tl.rsqrt(sum_sq * inv_H + eps), 0.0)
    logit_scale = inv_rms * q_scale

    l0 = tl.where(m_mask, dot0 * logit_scale, -float("inf"))
    e0 = tl.where(m_mask, tl.exp(l0 - tl.max(l0, axis=0)), 0.0)
    a0 = e0 / tl.sum(e0, axis=0)
    w0 = a0 * inv_rms if NORMALIZE_VALUES else a0

    if Q >= 2:
        l1 = tl.where(m_mask, dot1 * logit_scale, -float("inf"))
        e1 = tl.where(m_mask, tl.exp(l1 - tl.max(l1, axis=0)), 0.0)
        a1 = e1 / tl.sum(e1, axis=0)
        w1 = a1 * inv_rms if NORMALIZE_VALUES else a1
    if Q >= 3:
        l2 = tl.where(m_mask, dot2 * logit_scale, -float("inf"))
        e2 = tl.where(m_mask, tl.exp(l2 - tl.max(l2, axis=0)), 0.0)
        a2 = e2 / tl.sum(e2, axis=0)
        w2 = a2 * inv_rms if NORMALIZE_VALUES else a2
    if Q >= 4:
        l3 = tl.where(m_mask, dot3 * logit_scale, -float("inf"))
        e3 = tl.where(m_mask, tl.exp(l3 - tl.max(l3, axis=0)), 0.0)
        a3 = e3 / tl.sum(e3, axis=0)
        w3 = a3 * inv_rms if NORMALIZE_VALUES else a3

    if not HAS_NORM:
        # Single L2 synthesis + store pass!
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            mh_mask = m_mask[:, None] & h_mask[None, :]
            s_tile = tl.load(
                s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :],
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            o0 = tl.sum(w0[:, None] * s_tile, axis=0)
            tl.store(o_tok_base + h_offs, o0.to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 2:
                o1 = tl.sum(w1[:, None] * s_tile, axis=0)
                tl.store(
                    o_tok_base + stride_o_q + h_offs,
                    o1.to(out_ptr.dtype.element_ty),
                    mask=h_mask,
                )
            if Q >= 3:
                o2 = tl.sum(w2[:, None] * s_tile, axis=0)
                tl.store(
                    o_tok_base + 2 * stride_o_q + h_offs,
                    o2.to(out_ptr.dtype.element_ty),
                    mask=h_mask,
                )
            if Q >= 4:
                o3 = tl.sum(w3[:, None] * s_tile, axis=0)
                tl.store(
                    o_tok_base + 3 * stride_o_q + h_offs,
                    o3.to(out_ptr.dtype.element_ty),
                    mask=h_mask,
                )
    else:
        # Pass 2: compute output sum_sq from L2-resident S.
        out_ss0 = 0.0
        if Q >= 2:
            out_ss1 = 0.0
        if Q >= 3:
            out_ss2 = 0.0
        if Q >= 4:
            out_ss3 = 0.0
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            mh_mask = m_mask[:, None] & h_mask[None, :]
            s_tile = tl.load(
                s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :],
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            o0 = tl.sum(w0[:, None] * s_tile, axis=0)
            out_ss0 += tl.sum(o0 * o0, axis=0)
            if Q >= 2:
                o1 = tl.sum(w1[:, None] * s_tile, axis=0)
                out_ss1 += tl.sum(o1 * o1, axis=0)
            if Q >= 3:
                o2 = tl.sum(w2[:, None] * s_tile, axis=0)
                out_ss2 += tl.sum(o2 * o2, axis=0)
            if Q >= 4:
                o3 = tl.sum(w3[:, None] * s_tile, axis=0)
                out_ss3 += tl.sum(o3 * o3, axis=0)

        inv_o0 = tl.rsqrt(out_ss0 * inv_H + eps)
        if Q >= 2:
            inv_o1 = tl.rsqrt(out_ss1 * inv_H + eps)
        if Q >= 3:
            inv_o2 = tl.rsqrt(out_ss2 * inv_H + eps)
        if Q >= 4:
            inv_o3 = tl.rsqrt(out_ss3 * inv_H + eps)

        # Pass 3: synthesize, scale by inv_o * gamma, and write output.
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            mh_mask = m_mask[:, None] & h_mask[None, :]
            s_tile = tl.load(
                s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :],
                mask=mh_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            g0 = tl.load(
                norm_w_ptr + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            o0 = tl.sum(w0[:, None] * s_tile, axis=0) * inv_o0 * g0
            tl.store(o_tok_base + h_offs, o0.to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 2:
                g1 = tl.load(
                    norm_w_ptr + stride_nw_q + h_offs,
                    mask=h_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                o1 = tl.sum(w1[:, None] * s_tile, axis=0) * inv_o1 * g1
                tl.store(
                    o_tok_base + stride_o_q + h_offs,
                    o1.to(out_ptr.dtype.element_ty),
                    mask=h_mask,
                )
            if Q >= 3:
                g2 = tl.load(
                    norm_w_ptr + 2 * stride_nw_q + h_offs,
                    mask=h_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                o2 = tl.sum(w2[:, None] * s_tile, axis=0) * inv_o2 * g2
                tl.store(
                    o_tok_base + 2 * stride_o_q + h_offs,
                    o2.to(out_ptr.dtype.element_ty),
                    mask=h_mask,
                )
            if Q >= 4:
                g3 = tl.load(
                    norm_w_ptr + 3 * stride_nw_q + h_offs,
                    mask=h_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                o3 = tl.sum(w3[:, None] * s_tile, axis=0) * inv_o3 * g3
                tl.store(
                    o_tok_base + 3 * stride_o_q + h_offs,
                    o3.to(out_ptr.dtype.element_ty),
                    mask=h_mask,
                )


@triton.jit(do_not_specialize=_ATTN_RES_NO_SPEC)
def _fused_attn_res_rmsnorm_2seg_kernel(
    states_ptr,  # [M, T, H] BF16/FP32
    queries_ptr,  # [Q, H] FP32/BF16
    norm_w_ptr,  # [Q, H] BF16/FP32 (unused when not HAS_NORM)
    out_ptr,  # [Q, T, H] BF16/FP32
    stride_s_m: tl.int64,
    stride_s_t: tl.int64,
    stride_q_q: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    M,
    H,
    inv_H,
    inv_sqrt_H,
    eps,
    Q: tl.constexpr,
    M_PAD: tl.constexpr,
    H_MAIN: tl.constexpr,
    H_TAIL: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr,
    HAS_NORM: tl.constexpr,
    QUERIES_PRESCALED: tl.constexpr,
):
    """Exact-fit 2-segment (H_MAIN + H_TAIL) fused AttnRes + T5 RMSNorm kernel.

    Eliminates 44% wasted register/ALU padding on Inkling-2 hidden sizes:
      - H = 2304 = 2048 + 256 (0 masked lanes!)
      - H = 4608 = 4096 + 512 (0 masked lanes!)
    Cuts register pressure nearly in half for Q=3/Q=4, avoiding local-memory spills
    and maximizing SM103 occupancy and HBM3e bandwidth.
    """
    t = tl.program_id(0).to(tl.int64)
    h1 = tl.arange(0, H_MAIN)
    h2 = H_MAIN + tl.arange(0, H_TAIL)
    h2_mask = h2 < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    q_scale = 1.0 if QUERIES_PRESCALED else inv_sqrt_H

    q0_a = tl.load(queries_ptr + h1, eviction_policy="evict_last").to(tl.float32)
    q0_b = tl.load(
        queries_ptr + h2, mask=h2_mask, other=0.0, eviction_policy="evict_last"
    ).to(tl.float32)
    if Q >= 2:
        q1_a = tl.load(queries_ptr + stride_q_q + h1, eviction_policy="evict_last").to(
            tl.float32
        )
        q1_b = tl.load(
            queries_ptr + stride_q_q + h2,
            mask=h2_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
    if Q >= 3:
        q2_a = tl.load(
            queries_ptr + 2 * stride_q_q + h1, eviction_policy="evict_last"
        ).to(tl.float32)
        q2_b = tl.load(
            queries_ptr + 2 * stride_q_q + h2,
            mask=h2_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
    if Q >= 4:
        q3_a = tl.load(
            queries_ptr + 3 * stride_q_q + h1, eviction_policy="evict_last"
        ).to(tl.float32)
        q3_b = tl.load(
            queries_ptr + 3 * stride_q_q + h2,
            mask=h2_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot0 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 2:
        dot1 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 3:
        dot2 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 4:
        dot3 = tl.zeros([M_PAD], dtype=tl.float32)

    s_tok = states_ptr + t * stride_s_t
    RATIO: tl.constexpr = H_MAIN // H_TAIL
    for m in range(M):
        sm = s_tok + m * stride_s_m
        sa = tl.load(sm + h1, eviction_policy="evict_last").to(tl.float32)
        sb = tl.load(sm + h2, mask=h2_mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
        m_sel = m_offs == m
        sum_sq = tl.where(
            m_sel,
            tl.sum(
                tl.sum(tl.reshape(sa * sa, (H_TAIL, RATIO)), axis=1) + sb * sb, axis=0
            ),
            sum_sq,
        )
        dot0 = tl.where(
            m_sel,
            tl.sum(
                tl.sum(tl.reshape(sa * q0_a, (H_TAIL, RATIO)), axis=1) + sb * q0_b,
                axis=0,
            ),
            dot0,
        )
        if Q >= 2:
            dot1 = tl.where(
                m_sel,
                tl.sum(
                    tl.sum(tl.reshape(sa * q1_a, (H_TAIL, RATIO)), axis=1) + sb * q1_b,
                    axis=0,
                ),
                dot1,
            )
        if Q >= 3:
            dot2 = tl.where(
                m_sel,
                tl.sum(
                    tl.sum(tl.reshape(sa * q2_a, (H_TAIL, RATIO)), axis=1) + sb * q2_b,
                    axis=0,
                ),
                dot2,
            )
        if Q >= 4:
            dot3 = tl.where(
                m_sel,
                tl.sum(
                    tl.sum(tl.reshape(sa * q3_a, (H_TAIL, RATIO)), axis=1) + sb * q3_b,
                    axis=0,
                ),
                dot3,
            )

    inv_rms = tl.where(m_mask, tl.rsqrt(sum_sq * inv_H + eps), 0.0)
    logit_scale = inv_rms * q_scale

    l0 = tl.where(m_mask, dot0 * logit_scale, -float("inf"))
    e0 = tl.where(m_mask, tl.exp(l0 - tl.max(l0, axis=0)), 0.0)
    a0 = e0 / tl.sum(e0, axis=0)
    w0 = a0 * inv_rms if NORMALIZE_VALUES else a0

    if Q >= 2:
        l1 = tl.where(m_mask, dot1 * logit_scale, -float("inf"))
        e1 = tl.where(m_mask, tl.exp(l1 - tl.max(l1, axis=0)), 0.0)
        a1 = e1 / tl.sum(e1, axis=0)
        w1 = a1 * inv_rms if NORMALIZE_VALUES else a1
    if Q >= 3:
        l2 = tl.where(m_mask, dot2 * logit_scale, -float("inf"))
        e2 = tl.where(m_mask, tl.exp(l2 - tl.max(l2, axis=0)), 0.0)
        a2 = e2 / tl.sum(e2, axis=0)
        w2 = a2 * inv_rms if NORMALIZE_VALUES else a2
    if Q >= 4:
        l3 = tl.where(m_mask, dot3 * logit_scale, -float("inf"))
        e3 = tl.where(m_mask, tl.exp(l3 - tl.max(l3, axis=0)), 0.0)
        a3 = e3 / tl.sum(e3, axis=0)
        w3 = a3 * inv_rms if NORMALIZE_VALUES else a3

    o0_a = tl.zeros([H_MAIN], dtype=tl.float32)
    o0_b = tl.zeros([H_TAIL], dtype=tl.float32)
    if Q >= 2:
        o1_a = tl.zeros([H_MAIN], dtype=tl.float32)
        o1_b = tl.zeros([H_TAIL], dtype=tl.float32)
    if Q >= 3:
        o2_a = tl.zeros([H_MAIN], dtype=tl.float32)
        o2_b = tl.zeros([H_TAIL], dtype=tl.float32)
    if Q >= 4:
        o3_a = tl.zeros([H_MAIN], dtype=tl.float32)
        o3_b = tl.zeros([H_TAIL], dtype=tl.float32)

    for m in range(M):
        sm = s_tok + m * stride_s_m
        sa = tl.load(sm + h1, eviction_policy="evict_first").to(tl.float32)
        sb = tl.load(
            sm + h2, mask=h2_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        m_sel = m_offs == m
        c0 = tl.sum(tl.where(m_sel, w0, 0.0), axis=0)
        o0_a += c0 * sa
        o0_b += c0 * sb
        if Q >= 2:
            c1 = tl.sum(tl.where(m_sel, w1, 0.0), axis=0)
            o1_a += c1 * sa
            o1_b += c1 * sb
        if Q >= 3:
            c2 = tl.sum(tl.where(m_sel, w2, 0.0), axis=0)
            o2_a += c2 * sa
            o2_b += c2 * sb
        if Q >= 4:
            c3 = tl.sum(tl.where(m_sel, w3, 0.0), axis=0)
            o3_a += c3 * sa
            o3_b += c3 * sb

    o_tok = out_ptr + t * stride_o_t
    out_ty = out_ptr.dtype.element_ty

    if HAS_NORM:
        inv0 = tl.rsqrt(
            tl.sum(
                tl.sum(tl.reshape(o0_a * o0_a, (H_TAIL, RATIO)), axis=1) + o0_b * o0_b,
                axis=0,
            )
            * inv_H
            + eps
        )
        o0_a = (
            o0_a
            * inv0
            * tl.load(norm_w_ptr + h1, eviction_policy="evict_last").to(tl.float32)
        )
        o0_b = (
            o0_b
            * inv0
            * tl.load(
                norm_w_ptr + h2, mask=h2_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
        )
    tl.store(o_tok + h1, o0_a.to(out_ty))
    tl.store(o_tok + h2, o0_b.to(out_ty), mask=h2_mask)

    if Q >= 2:
        if HAS_NORM:
            inv1 = tl.rsqrt(
                tl.sum(
                    tl.sum(tl.reshape(o1_a * o1_a, (H_TAIL, RATIO)), axis=1)
                    + o1_b * o1_b,
                    axis=0,
                )
                * inv_H
                + eps
            )
            o1_a = (
                o1_a
                * inv1
                * tl.load(
                    norm_w_ptr + stride_nw_q + h1, eviction_policy="evict_last"
                ).to(tl.float32)
            )
            o1_b = (
                o1_b
                * inv1
                * tl.load(
                    norm_w_ptr + stride_nw_q + h2,
                    mask=h2_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            )
        tl.store(o_tok + stride_o_q + h1, o1_a.to(out_ty))
        tl.store(o_tok + stride_o_q + h2, o1_b.to(out_ty), mask=h2_mask)

    if Q >= 3:
        if HAS_NORM:
            inv2 = tl.rsqrt(
                tl.sum(
                    tl.sum(tl.reshape(o2_a * o2_a, (H_TAIL, RATIO)), axis=1)
                    + o2_b * o2_b,
                    axis=0,
                )
                * inv_H
                + eps
            )
            o2_a = (
                o2_a
                * inv2
                * tl.load(
                    norm_w_ptr + 2 * stride_nw_q + h1, eviction_policy="evict_last"
                ).to(tl.float32)
            )
            o2_b = (
                o2_b
                * inv2
                * tl.load(
                    norm_w_ptr + 2 * stride_nw_q + h2,
                    mask=h2_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            )
        tl.store(o_tok + 2 * stride_o_q + h1, o2_a.to(out_ty))
        tl.store(o_tok + 2 * stride_o_q + h2, o2_b.to(out_ty), mask=h2_mask)

    if Q >= 4:
        if HAS_NORM:
            inv3 = tl.rsqrt(
                tl.sum(
                    tl.sum(tl.reshape(o3_a * o3_a, (H_TAIL, RATIO)), axis=1)
                    + o3_b * o3_b,
                    axis=0,
                )
                * inv_H
                + eps
            )
            o3_a = (
                o3_a
                * inv3
                * tl.load(
                    norm_w_ptr + 3 * stride_nw_q + h1, eviction_policy="evict_last"
                ).to(tl.float32)
            )
            o3_b = (
                o3_b
                * inv3
                * tl.load(
                    norm_w_ptr + 3 * stride_nw_q + h2,
                    mask=h2_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            )
        tl.store(o_tok + 3 * stride_o_q + h1, o3_a.to(out_ty))
        tl.store(o_tok + 3 * stride_o_q + h2, o3_b.to(out_ty), mask=h2_mask)


_ATTN_RES_M1_NO_SPEC = ("inv_H", "eps")


@triton.jit(do_not_specialize=_ATTN_RES_M1_NO_SPEC)
def _fused_attn_res_m1_2seg_kernel(
    states_ptr,  # [1, T, H]
    norm_w_ptr,  # [Q, H]
    out_ptr,  # [Q, T, H]
    stride_s_t: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    Q: tl.constexpr,
    H_MAIN: tl.constexpr,
    H_TAIL: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr,
    HAS_NORM: tl.constexpr,
):
    """Single-pass M == 1 fused AttnRes (+ T5 RMSNorm) without softmax/query loads."""
    t = tl.program_id(0).to(tl.int64)
    h1 = tl.arange(0, H_MAIN)
    h2 = H_MAIN + tl.arange(0, H_TAIL)
    h2_mask = h2 < H
    RATIO: tl.constexpr = H_MAIN // H_TAIL

    s_tok = states_ptr + t * stride_s_t
    sa = tl.load(s_tok + h1).to(tl.float32)
    sb = tl.load(s_tok + h2, mask=h2_mask, other=0.0).to(tl.float32)

    if NORMALIZE_VALUES:
        ss = tl.sum(
            tl.sum(tl.reshape(sa * sa, (H_TAIL, RATIO)), axis=1) + sb * sb, axis=0
        )
        inv_s = tl.rsqrt(ss * inv_H + eps)
        oa = sa * inv_s
        ob = sb * inv_s
    else:
        oa = sa
        ob = sb

    o_tok = out_ptr + t * stride_o_t
    out_ty = out_ptr.dtype.element_ty

    if HAS_NORM:
        invo = tl.rsqrt(
            tl.sum(
                tl.sum(tl.reshape(oa * oa, (H_TAIL, RATIO)), axis=1) + ob * ob,
                axis=0,
            )
            * inv_H
            + eps
        )
        for q in tl.static_range(Q):
            ga = tl.load(
                norm_w_ptr + q * stride_nw_q + h1, eviction_policy="evict_last"
            ).to(tl.float32)
            gb = tl.load(
                norm_w_ptr + q * stride_nw_q + h2,
                mask=h2_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            tl.store(o_tok + q * stride_o_q + h1, (oa * invo * ga).to(out_ty))
            tl.store(
                o_tok + q * stride_o_q + h2, (ob * invo * gb).to(out_ty), mask=h2_mask
            )
    else:
        for q in tl.static_range(Q):
            tl.store(o_tok + q * stride_o_q + h1, oa.to(out_ty))
            tl.store(o_tok + q * stride_o_q + h2, ob.to(out_ty), mask=h2_mask)


@triton.jit(do_not_specialize=_ATTN_RES_M1_NO_SPEC)
def _fused_attn_res_m1_reg_kernel(
    states_ptr,  # [1, T, H]
    norm_w_ptr,  # [Q, H]
    out_ptr,  # [Q, T, H]
    stride_s_t: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr,
    HAS_NORM: tl.constexpr,
):
    """Single-pass M == 1 general register kernel for H <= 8192."""
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    s = tl.load(states_ptr + t * stride_s_t + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )
    if NORMALIZE_VALUES:
        o = s * tl.rsqrt(tl.sum(s * s, axis=0) * inv_H + eps)
    else:
        o = s

    o_tok = out_ptr + t * stride_o_t + h_offs
    out_ty = out_ptr.dtype.element_ty
    if HAS_NORM:
        invo = tl.rsqrt(tl.sum(o * o, axis=0) * inv_H + eps)
        for q in tl.static_range(Q):
            g = tl.load(
                norm_w_ptr + q * stride_nw_q + h_offs,
                mask=h_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            tl.store(o_tok + q * stride_o_q, (o * invo * g).to(out_ty), mask=h_mask)
    else:
        for q in tl.static_range(Q):
            tl.store(o_tok + q * stride_o_q, o.to(out_ty), mask=h_mask)


def _select_attn_res_kernel_and_launch(
    states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: Optional[torch.Tensor],
    out: torch.Tensor,
    *,
    eps: float,
    normalize_values: bool,
    queries_prescaled: bool,
) -> None:
    """Launch the SM103-tuned Triton kernel for Q <= 4."""
    M, T, H = states.shape
    Q = queries.shape[0]
    assert 1 <= Q <= 4
    M_PAD = 4 if M <= 4 else (8 if M <= 8 else (16 if M <= 16 else _next_pow2(M)))
    has_norm = norm_weights is not None
    dummy_nw = norm_weights if has_norm else queries
    stride_nw_q = norm_weights.stride(0) if has_norm else 0
    inv_H = 1.0 / float(H)
    inv_sqrt_H = 1.0 / math.sqrt(float(H))
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(states.device)

    if H <= 8192:
        h_pow2 = 1 << (H.bit_length() - 1)
        tail = H - h_pow2
        use_2seg = tail > 0 and tail <= (h_pow2 // 2) and h_pow2 >= 512

        if M == 1:
            spec_m1 = (
                triton_ptr_spec(states, dummy_nw, out),
                stride_spec(
                    states.stride(1), stride_nw_q, out.stride(0), out.stride(1), H
                ),
            )
            if use_2seg:
                H_MAIN = h_pow2
                H_TAIL = max(64, _next_pow2(tail))
                launch_triton_fast(
                    _fused_attn_res_m1_2seg_kernel,
                    (T,),
                    (
                        states,
                        dummy_nw,
                        out,
                        states.stride(1),
                        stride_nw_q,
                        out.stride(0),
                        out.stride(1),
                        H,
                        inv_H,
                        eps,
                    ),
                    {
                        "Q": Q,
                        "H_MAIN": H_MAIN,
                        "H_TAIL": H_TAIL,
                        "NORMALIZE_VALUES": normalize_values,
                        "HAS_NORM": has_norm,
                    },
                    num_warps=4,
                    stream_ptr=stream_ptr,
                    dev_idx=dev_idx,
                    capturing=capturing,
                    spec_key=spec_m1,
                )
            else:
                BLOCK_H = max(64, _next_pow2(H))
                num_warps = 4 if BLOCK_H <= 1024 else 8
                launch_triton_fast(
                    _fused_attn_res_m1_reg_kernel,
                    (T,),
                    (
                        states,
                        dummy_nw,
                        out,
                        states.stride(1),
                        stride_nw_q,
                        out.stride(0),
                        out.stride(1),
                        H,
                        inv_H,
                        eps,
                    ),
                    {
                        "Q": Q,
                        "BLOCK_H": BLOCK_H,
                        "NORMALIZE_VALUES": normalize_values,
                        "HAS_NORM": has_norm,
                    },
                    num_warps=num_warps,
                    stream_ptr=stream_ptr,
                    dev_idx=dev_idx,
                    capturing=capturing,
                    spec_key=spec_m1,
                )
            return

        spec = (
            triton_ptr_spec(states, queries, dummy_nw, out),
            stride_spec(
                states.stride(0),
                states.stride(1),
                queries.stride(0),
                stride_nw_q,
                out.stride(0),
                out.stride(1),
                H,
            ),
        )
        # Exact 2-segment split when H is just above a power of 2 (e.g. 2304=2048+256, 4608=4096+512)
        if use_2seg:
            H_MAIN = h_pow2
            H_TAIL = max(64, _next_pow2(tail))
            # SM103 profiling shows nw=8 wins tiny-batch decode (T<=8) across Q=1,3,4,
            # while nw=4 maximizes SM occupancy & precision for T>8 prefill and B=32 decode.
            num_warps = 8 if (T <= 8 and H <= 4608) else 4
            launch_triton_fast(
                _fused_attn_res_rmsnorm_2seg_kernel,
                (T,),
                (
                    states,
                    queries,
                    dummy_nw,
                    out,
                    states.stride(0),
                    states.stride(1),
                    queries.stride(0),
                    stride_nw_q,
                    out.stride(0),
                    out.stride(1),
                    M,
                    H,
                    inv_H,
                    inv_sqrt_H,
                    eps,
                ),
                {
                    "Q": Q,
                    "M_PAD": M_PAD,
                    "H_MAIN": H_MAIN,
                    "H_TAIL": H_TAIL,
                    "NORMALIZE_VALUES": normalize_values,
                    "HAS_NORM": has_norm,
                    "QUERIES_PRESCALED": queries_prescaled,
                },
                num_warps=num_warps,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                spec_key=spec,
            )
        else:
            BLOCK_H = max(64, _next_pow2(H))
            if BLOCK_H <= 1024:
                num_warps = 4
            elif BLOCK_H <= 4096:
                num_warps = 8
            else:
                num_warps = 4 if Q >= 3 else 8
            launch_triton_fast(
                _fused_attn_res_rmsnorm_reg_kernel,
                (T,),
                (
                    states,
                    queries,
                    dummy_nw,
                    out,
                    states.stride(0),
                    states.stride(1),
                    queries.stride(0),
                    stride_nw_q,
                    out.stride(0),
                    out.stride(1),
                    M,
                    H,
                    inv_H,
                    inv_sqrt_H,
                    eps,
                ),
                {
                    "Q": Q,
                    "M_PAD": M_PAD,
                    "BLOCK_H": BLOCK_H,
                    "NORMALIZE_VALUES": normalize_values,
                    "HAS_NORM": has_norm,
                    "QUERIES_PRESCALED": queries_prescaled,
                },
                num_warps=num_warps,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                spec_key=spec,
            )
    else:
        BLOCK_H = 512 if H % 512 == 0 else (256 if H % 256 == 0 else 512)
        num_warps = 4
        launch_triton_fast(
            _fused_attn_res_rmsnorm_chunked_kernel,
            (T,),
            (
                states,
                queries,
                dummy_nw,
                out,
                states.stride(0),
                states.stride(1),
                queries.stride(0),
                stride_nw_q,
                out.stride(0),
                out.stride(1),
                M,
                H,
                inv_H,
                inv_sqrt_H,
                eps,
            ),
            {
                "Q": Q,
                "M_PAD": M_PAD,
                "BLOCK_H": BLOCK_H,
                "NORMALIZE_VALUES": normalize_values,
                "HAS_NORM": has_norm,
                "QUERIES_PRESCALED": queries_prescaled,
            },
            num_warps=num_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            num_stages=None,
            spec_key=(
                triton_ptr_spec(states, queries, dummy_nw, out),
                stride_spec(
                    states.stride(0),
                    states.stride(1),
                    queries.stride(0),
                    stride_nw_q,
                    out.stride(0),
                    out.stride(1),
                    H,
                ),
            ),
        )


def fused_attn_res_rmsnorm(
    states: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: Optional[torch.Tensor] = None,
    *,
    eps: float = DEFAULT_RMS_NORM_EPS,
    normalize_values: bool = True,
    queries_prescaled: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Block/Message Attention Residual + optional T5 RMSNorm.

    Args:
        states: ``[M, T, H]`` tensor (BF16 or FP32, contiguous along ``H``).
            May be a zero-copy prefix/sub-slice of a preallocated state buffer.
        queries: ``[Q, H]`` or ``[H]`` tensor (FP32 recommended, contiguous along ``H``).
        norm_weights: Optional ``[Q, H]`` or ``[H]`` T5 RMSNorm weights (no ``+1``).
            When provided, applies output T5 RMSNorm in FP32 before casting to ``out_dtype``.
        eps: Variance epsilon for both unweighted block RMSNorm and output T5 RMSNorm.
        normalize_values: If True (Inkling-2 default), sums normalized ``S_norm`` values.
        queries_prescaled: If True, ``queries`` already include the ``1 / sqrt(H)`` factor.
        out_dtype: Output dtype. Defaults to ``norm_weights.dtype`` if provided, else ``torch.float32``.
        out: Optional preallocated output buffer ``[Q, T, H]`` for zero-alloc CUDA Graphs.

    Returns:
        Tensor of shape ``[Q, T, H]`` (each ``out[q]`` is a contiguous ``[T, H]`` slice).
    """
    assert states.ndim == 3, f"Expected states [M, T, H], got {tuple(states.shape)}"
    M, T, H = states.shape
    assert M >= 1, f"states must have at least 1 block, got M={M}"
    assert states.stride(-1) == 1, "states must be contiguous in the hidden dimension"

    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    assert (
        queries.ndim == 2 and queries.shape[1] == H
    ), f"Expected queries [Q, {H}], got {tuple(queries.shape)}"
    if queries.stride(-1) != 1:
        queries = queries.contiguous()
    Q = queries.shape[0]

    if norm_weights is not None:
        if norm_weights.ndim == 1:
            norm_weights = norm_weights.unsqueeze(0)
        assert norm_weights.ndim == 2 and norm_weights.shape == (
            Q,
            H,
        ), f"Expected norm_weights [{Q}, {H}], got {tuple(norm_weights.shape)}"
        if norm_weights.stride(-1) != 1:
            norm_weights = norm_weights.contiguous()

    if out_dtype is None:
        out_dtype = norm_weights.dtype if norm_weights is not None else torch.float32

    if out is None:
        out = torch.empty((Q, T, H), dtype=out_dtype, device=states.device)
    else:
        assert tuple(out.shape) == (Q, T, H) and out.stride(-1) == 1

    if T == 0:
        return out

    if Q <= 4:
        _select_attn_res_kernel_and_launch(
            states,
            queries,
            norm_weights,
            out,
            eps=eps,
            normalize_values=normalize_values,
            queries_prescaled=queries_prescaled,
        )
    else:
        for q_start in range(0, Q, 4):
            q_end = min(q_start + 4, Q)
            _select_attn_res_kernel_and_launch(
                states,
                queries[q_start:q_end],
                norm_weights[q_start:q_end] if norm_weights is not None else None,
                out[q_start:q_end],
                eps=eps,
                normalize_values=normalize_values,
                queries_prescaled=queries_prescaled,
            )
    return out


# ---------------------------------------------------------------------------
# Preallocated CUDA-Graph-Safe Block AttnRes State
# ---------------------------------------------------------------------------


class Inkling2AttnResState:
    """Preallocated fixed-buffer Block AttnRes state (100% CUDA-Graph safe).

    Layout: ``states`` has shape ``[max_blocks, T, H]`` (default ``max_blocks=9``,
    FP32 for exact residual accumulation parity). Completed blocks occupy
    ``states[:num_blocks]`` and the running partial block occupies ``states[num_blocks]``.
    Thus ``active_states = states[:num_blocks + 1]`` is always a contiguous zero-copy
    ``[M, T, H]`` view, and committing a block at a block boundary is a zero-copy
    increment of ``num_blocks``.
    """

    def __init__(
        self,
        hidden_states: torch.Tensor,
        *,
        max_blocks: int = DEFAULT_MAX_BLOCKS,
        n_layers_per_block: int = 6,
        state_dtype: torch.dtype = torch.float32,
        enable_loop_buffers: bool = False,
        max_prev_pass_blocks: Optional[int] = None,
    ) -> None:
        assert (
            hidden_states.ndim == 2
        ), f"Expected hidden_states [T, H], got {tuple(hidden_states.shape)}"
        T, H = hidden_states.shape
        self.max_blocks = max_blocks
        self.n_layers_per_block = n_layers_per_block
        self.state_dtype = state_dtype
        self.num_tokens = T
        self.hidden_size = H

        self.states = torch.empty(
            (max_blocks, T, H), dtype=state_dtype, device=hidden_states.device
        )
        self.states[0].copy_(hidden_states)
        self.num_blocks: int = 0

        # Preallocated loop snapshot & cross-pass buffers for Inkling2Loop (Mini).
        self._snapshot_num_blocks: int = 0
        self._prev_pass_num_blocks: int = 0
        self._snapshot_partial: Optional[torch.Tensor] = None
        self._prev_pass_buf: Optional[torch.Tensor] = None
        if enable_loop_buffers:
            prev_cap = (
                max_prev_pass_blocks if max_prev_pass_blocks is not None else max_blocks
            )
            self._snapshot_partial = torch.empty(
                (T, H), dtype=state_dtype, device=hidden_states.device
            )
            self._prev_pass_buf = torch.empty(
                (prev_cap, T, H), dtype=state_dtype, device=hidden_states.device
            )

    def reset(self, hidden_states: torch.Tensor) -> None:
        """Reset state in-place for reusing preallocated buffers across CUDA Graph replays."""
        assert hidden_states.shape == (self.num_tokens, self.hidden_size)
        self.num_blocks = 0
        self._prev_pass_num_blocks = 0
        self.states[0].copy_(hidden_states)

    @property
    def partial(self) -> torch.Tensor:
        """Current partial block ``[T, H]`` (in-place writable view)."""
        return self.states[self.num_blocks]

    @property
    def active_states(self) -> torch.Tensor:
        """Contiguous ``[num_blocks + 1, T, H]`` view of completed blocks + partial."""
        return self.states[: self.num_blocks + 1]

    @property
    def prev_pass_states(self) -> torch.Tensor:
        """Contiguous ``[M_prev, T, H]`` view of previous loop pass blocks + partial."""
        assert self._prev_pass_buf is not None and self._prev_pass_num_blocks > 0
        return self._prev_pass_buf[: self._prev_pass_num_blocks]

    def is_block_boundary(self, layer_idx: int) -> bool:
        return layer_idx % self.n_layers_per_block == 0

    def commit_block(self) -> torch.Tensor:
        """Advance partial block pointer at boundaries with zero copy and return dst slot."""
        next_idx = self.num_blocks + 1
        assert (
            next_idx < self.max_blocks
        ), f"Block count exceeded max_blocks={self.max_blocks}"
        self.num_blocks = next_idx
        return self.states[next_idx]

    def add_attention_output(
        self,
        layer_idx: int,
        attn_output: torch.Tensor,
        *,
        is_block_boundary: Optional[bool] = None,
    ) -> None:
        """Commit old partial at block boundaries (zero copy!) or accumulate in-place."""
        boundary = (
            self.is_block_boundary(layer_idx)
            if is_block_boundary is None
            else is_block_boundary
        )
        if boundary:
            self.commit_block().copy_(attn_output)
        else:
            self.states[self.num_blocks].add_(attn_output)

    def add_mlp_output(self, mlp_output: torch.Tensor) -> None:
        """Accumulate post-MLP output into the active partial block in-place."""
        self.states[self.num_blocks].add_(mlp_output)

    def save_snapshot(self, *, skip_partial_copy: bool = False) -> None:
        """Snapshot pre-loop state before entering recurrent loop passes."""
        self._snapshot_num_blocks = self.num_blocks
        if skip_partial_copy:
            return
        if self._snapshot_partial is None:
            self._snapshot_partial = torch.empty_like(self.states[0])
        self._snapshot_partial.copy_(self.states[self.num_blocks])

    def restore_snapshot(
        self,
        *,
        save_prev_pass: bool = True,
        skip_first_loop_block: int = 1,
        restore_partial: bool = True,
    ) -> Optional[torch.Tensor]:
        """Extract previous pass block slice (optional) and restore pre-loop state.

        Matches ``Inkling2LoopTextModel`` lines 1398-1403:
          - ``previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]``
          - ``previous_hidden_states = hidden_states``
          - ``hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states``

        Copies the previous pass slice into the preallocated ``_prev_pass_buf`` so the
        upcoming pass cannot clobber it while updating ``self.states`` in-place.
        """
        if restore_partial:
            assert self._snapshot_partial is not None, "Call save_snapshot() first"
        prev_view: Optional[torch.Tensor] = None
        if save_prev_pass:
            start_idx = self._snapshot_num_blocks + skip_first_loop_block
            end_idx = self.num_blocks + 1
            count = end_idx - start_idx
            assert count >= 1, (
                f"Invalid previous-pass slice [{start_idx}:{end_idx}] "
                f"(snapshot_num_blocks={self._snapshot_num_blocks}, num_blocks={self.num_blocks})"
            )
            if self._prev_pass_buf is None:
                self._prev_pass_buf = torch.empty(
                    (self.max_blocks, self.num_tokens, self.hidden_size),
                    dtype=self.state_dtype,
                    device=self.states.device,
                )
            assert count <= self._prev_pass_buf.shape[0]
            self._prev_pass_buf[:count].copy_(self.states[start_idx:end_idx])
            self._prev_pass_num_blocks = count
            prev_view = self._prev_pass_buf[:count]

        self.num_blocks = self._snapshot_num_blocks
        if restore_partial:
            assert self._snapshot_partial is not None
            self.states[self.num_blocks].copy_(self._snapshot_partial)
        return prev_view


# ---------------------------------------------------------------------------
# High-Level AttnRes Modules
# ---------------------------------------------------------------------------


class BlockAttentionResidual(nn.Module):
    """Single-query (Q=1) or 3-query (Q=3) Block Attention Residual module."""

    def __init__(
        self,
        hidden_size: int,
        num_queries: int = 1,
        eps: float = DEFAULT_RMS_NORM_EPS,
        normalize_values: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_queries = num_queries
        self.eps = eps
        self.normalize_values = normalize_values
        shape = (hidden_size,) if num_queries == 1 else (num_queries, hidden_size)
        self.query = nn.Parameter(torch.zeros(shape, dtype=torch.float32))

    def forward(
        self,
        states: torch.Tensor,
        partial: Optional[torch.Tensor] = None,
        *,
        norm_weights: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute Block AttnRes (+ optional fused T5 RMSNorm).

        Args:
            states: Either pre-stacked ``[M, T, H]`` (from ``Inkling2AttnResState.active_states``)
                when ``partial is None``, or completed blocks ``[M-1, T, H]`` when ``partial``
                (``[T, H]``) is supplied separately.
        Returns:
            ``[Q, T, H]`` tensor.
        """
        if partial is not None:
            states = torch.cat([states, partial.unsqueeze(0)], dim=0)
        return fused_attn_res_rmsnorm(
            states,
            self.query,
            norm_weights=norm_weights,
            eps=self.eps,
            normalize_values=self.normalize_values,
            out_dtype=out_dtype,
            out=out,
        )


class MessageAttentionResidual(nn.Module):
    """4-query cross-pass Message Attention Residual reader for Inkling2Loop."""

    def __init__(
        self,
        num_loop_layers: int,
        hidden_size: int,
        num_messages: int = 4,
        eps: float = DEFAULT_RMS_NORM_EPS,
        normalize_values: bool = True,
    ) -> None:
        super().__init__()
        self.num_loop_layers = num_loop_layers
        self.hidden_size = hidden_size
        self.num_messages = num_messages
        self.eps = eps
        self.normalize_values = normalize_values
        self.query = nn.Parameter(
            torch.zeros(num_loop_layers, num_messages, hidden_size, dtype=torch.float32)
        )

    def forward(
        self,
        prev_states: torch.Tensor,
        loop_layer_idx: int,
        *,
        prev_partial: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Read 4 cross-pass messages (Q, K, V, MLP) from previous pass blocks.

        Returns:
            ``[4, T, H]`` FP32 tensor (unless ``out_dtype`` overrides).
        """
        if prev_partial is not None:
            prev_states = torch.cat([prev_states, prev_partial.unsqueeze(0)], dim=0)
        return fused_attn_res_rmsnorm(
            prev_states,
            self.query[loop_layer_idx],
            norm_weights=None,
            eps=self.eps,
            normalize_values=self.normalize_values,
            out_dtype=out_dtype if out_dtype is not None else torch.float32,
            out=out,
        )


# ---------------------------------------------------------------------------
# Fused MessageGate Triton Kernels & Module (Inkling2Loop)
# ---------------------------------------------------------------------------


_DUAL_NORM_NO_SPEC = ("inv_H", "eps")


@triton.jit(do_not_specialize=_DUAL_NORM_NO_SPEC)
def _fused_dual_rmsnorm_concat_reg_kernel(
    h_ptr,  # [T, H]
    m_ptr,  # [T, H]
    out_ptr,  # [T, 2*H]
    stride_h_t: tl.int64,
    stride_m_t: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Fused (rmsnorm0(h), rmsnorm0(m)) -> cat([T, 2*H]) cast to down_proj dtype.

    Grid = (T, 2): program (t, 0) normalizes h[t] -> out[t, :H];
                   program (t, 1) normalizes m[t] -> out[t, H:].
    Doubles SM parallelism for small-batch decode!
    """
    t = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    if which == 0:
        x = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        dst = out_ptr + t * stride_o_t + h_offs
    else:
        x = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        dst = out_ptr + t * stride_o_t + H + h_offs

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * inv_H + eps)
    y = x * inv_rms
    tl.store(dst, y.to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=_DUAL_NORM_NO_SPEC)
def _fused_dual_rmsnorm_concat_chunked_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    stride_h_t: tl.int64,
    stride_m_t: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    src_base = (h_ptr + t * stride_h_t) if which == 0 else (m_ptr + t * stride_m_t)
    dst_base = out_ptr + t * stride_o_t + (0 if which == 0 else H)

    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)

    inv_rms = tl.rsqrt(ss * inv_H + eps)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(
            dst_base + h_offs, (x * inv_rms).to(out_ptr.dtype.element_ty), mask=h_mask
        )


def fused_dual_rmsnorm_concat(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    *,
    eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``cat([rmsnorm0(h), rmsnorm0(m)], dim=-1).to(out_dtype)`` in 1 Triton kernel."""
    assert hidden_states.ndim == 2 and message.shape == hidden_states.shape
    T, H = hidden_states.shape
    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if message.stride(-1) != 1:
        message = message.contiguous()

    if out is None:
        out = torch.empty((T, 2 * H), dtype=out_dtype, device=hidden_states.device)
    else:
        assert tuple(out.shape) == (T, 2 * H) and out.stride(-1) == 1

    if T == 0:
        return out

    inv_H = 1.0 / float(H)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(hidden_states.device)
    spec = (
        triton_ptr_spec(hidden_states, message, out),
        stride_spec(hidden_states.stride(0), message.stride(0), out.stride(0), H),
    )
    if H <= 8192:
        BLOCK_H = max(64, _next_pow2(H))
        num_warps = 4 if BLOCK_H <= 1024 else (8 if BLOCK_H <= 4096 else 16)
        launch_triton_fast(
            _fused_dual_rmsnorm_concat_reg_kernel,
            (T, 2),
            (
                hidden_states,
                message,
                out,
                hidden_states.stride(0),
                message.stride(0),
                out.stride(0),
                H,
                inv_H,
                eps,
            ),
            {"BLOCK_H": BLOCK_H},
            num_warps=num_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=spec,
        )
    else:
        BLOCK_H = 1024
        launch_triton_fast(
            _fused_dual_rmsnorm_concat_chunked_kernel,
            (T, 2),
            (
                hidden_states,
                message,
                out,
                hidden_states.stride(0),
                message.stride(0),
                out.stride(0),
                H,
                inv_H,
                eps,
            ),
            {"BLOCK_H": BLOCK_H},
            num_warps=8,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=spec,
        )
    return out


_MG_MIX_NO_SPEC = ("inv_H", "eps")


@triton.jit(do_not_specialize=_MG_MIX_NO_SPEC)
def _fused_message_gate_mix_rmsnorm_reg_kernel(
    h_ptr,  # [T, H]
    m_ptr,  # [T, H]
    f_ptr,  # [T, H] pre-tanh forget logits
    g_ptr,  # [T, H] pre-tanh gain logits
    norm_w_ptr,  # [H] optional T5 RMSNorm weights
    out_ptr,  # [T, H]
    stride_h_t: tl.int64,
    stride_m_t: tl.int64,
    stride_f_t: tl.int64,
    stride_g_t: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    HAS_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused (1 - tanh(f)) * h + tanh(g) * m (+ optional T5 RMSNorm) for H <= 8192."""
    t = tl.program_id(0).to(tl.int64)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    f_raw = tl.load(f_ptr + t * stride_f_t + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )
    g_raw = tl.load(g_ptr + t * stride_g_t + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )

    f = tl.extra.cuda.libdevice.tanh(f_raw)
    g = tl.extra.cuda.libdevice.tanh(g_raw)
    mixed = (1.0 - f) * h + g * m

    if HAS_NORM:
        inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) * inv_H + eps)
        gamma = tl.load(
            norm_w_ptr + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        mixed = mixed * inv_rms * gamma

    tl.store(
        out_ptr + t * stride_o_t + h_offs,
        mixed.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit
def _fused_message_gate_mix_nonorm_tiled_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    out_ptr,
    stride_h_t: tl.int64,
    stride_m_t: tl.int64,
    stride_f_t: tl.int64,
    stride_g_t: tl.int64,
    stride_o_t: tl.int64,
    H,
    BLOCK_H: tl.constexpr,
):
    """High-parallelism tiled (1 - tanh(f)) * h + tanh(g) * m when no output norm."""
    t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    f_raw = tl.load(f_ptr + t * stride_f_t + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )
    g_raw = tl.load(g_ptr + t * stride_g_t + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )

    f = tl.extra.cuda.libdevice.tanh(f_raw)
    g = tl.extra.cuda.libdevice.tanh(g_raw)
    mixed = (1.0 - f) * h + g * m
    tl.store(
        out_ptr + t * stride_o_t + h_offs,
        mixed.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit(do_not_specialize=_MG_MIX_NO_SPEC)
def _fused_message_gate_mix_rmsnorm_chunked_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    norm_w_ptr,
    out_ptr,
    stride_h_t: tl.int64,
    stride_m_t: tl.int64,
    stride_f_t: tl.int64,
    stride_g_t: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    BLOCK_H: tl.constexpr,
):
    """Fallback chunked mix + T5 RMSNorm for H > 8192."""
    t = tl.program_id(0).to(tl.int64)
    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        f = tl.extra.cuda.libdevice.tanh(
            tl.load(f_ptr + t * stride_f_t + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
        )
        g = tl.extra.cuda.libdevice.tanh(
            tl.load(g_ptr + t * stride_g_t + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
        )
        mixed = (1.0 - f) * h + g * m
        ss += tl.sum(mixed * mixed, axis=0)

    inv_rms = tl.rsqrt(ss * inv_H + eps)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        f = tl.extra.cuda.libdevice.tanh(
            tl.load(f_ptr + t * stride_f_t + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
        )
        g = tl.extra.cuda.libdevice.tanh(
            tl.load(g_ptr + t * stride_g_t + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
        )
        gamma = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        mixed = ((1.0 - f) * h + g * m) * inv_rms * gamma
        tl.store(
            out_ptr + t * stride_o_t + h_offs,
            mixed.to(out_ptr.dtype.element_ty),
            mask=h_mask,
        )


@triton.jit
def _fused_message_gate_proj_mix_nonorm_kernel(
    z_ptr,  # [T, R] FP32
    fw_ptr,  # [H, R] FP32
    gw_ptr,  # [H, R] FP32
    h_ptr,  # [T, H]
    m_ptr,  # [T, H]
    out_ptr,  # [T, H]
    stride_z_t: tl.int64,
    stride_fw_h: tl.int64,
    stride_gw_h: tl.int64,
    stride_h_t: tl.int64,
    stride_m_t: tl.int64,
    stride_o_t: tl.int64,
    H,
    R,
    BLOCK_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused decode GEMV (forget_proj + gain_proj) + tanh + mix for small T (no norm)."""
    t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    r_offs = tl.arange(0, BLOCK_R)
    h_mask = h_offs < H
    r_mask = r_offs < R
    hr_mask = h_mask[:, None] & r_mask[None, :]

    z = tl.load(z_ptr + t * stride_z_t + r_offs, mask=r_mask, other=0.0).to(tl.float32)
    fw = tl.load(
        fw_ptr + h_offs[:, None] * stride_fw_h + r_offs[None, :],
        mask=hr_mask,
        other=0.0,
    ).to(tl.float32)
    gw = tl.load(
        gw_ptr + h_offs[:, None] * stride_gw_h + r_offs[None, :],
        mask=hr_mask,
        other=0.0,
    ).to(tl.float32)

    f_raw = tl.sum(fw * z[None, :], axis=1)
    g_raw = tl.sum(gw * z[None, :], axis=1)
    f = tl.extra.cuda.libdevice.tanh(f_raw)
    g = tl.extra.cuda.libdevice.tanh(g_raw)

    h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    mixed = (1.0 - f) * h + g * m
    tl.store(
        out_ptr + t * stride_o_t + h_offs,
        mixed.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


def fused_message_gate_mix_rmsnorm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    gain_logits: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    *,
    eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused ``(1 - tanh(f)) * h + tanh(g) * m`` + optional T5 RMSNorm."""
    T, H = hidden_states.shape
    if out_dtype is None:
        out_dtype = norm_weight.dtype if norm_weight is not None else torch.float32
    if out is None:
        out = torch.empty((T, H), dtype=out_dtype, device=hidden_states.device)
    if T == 0:
        return out

    has_norm = norm_weight is not None
    inv_H = 1.0 / float(H)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(hidden_states.device)
    mg_stride_key = stride_spec(
        hidden_states.stride(0),
        message.stride(0),
        forget_logits.stride(0),
        gain_logits.stride(0),
        out.stride(0),
        H,
    )
    if not has_norm:
        BLOCK_H = 256 if (T <= 32) else 512
        grid = (T, _cdiv(H, BLOCK_H))
        launch_triton_fast(
            _fused_message_gate_mix_nonorm_tiled_kernel,
            grid,
            (
                hidden_states,
                message,
                forget_logits,
                gain_logits,
                out,
                hidden_states.stride(0),
                message.stride(0),
                forget_logits.stride(0),
                gain_logits.stride(0),
                out.stride(0),
                H,
            ),
            {"BLOCK_H": BLOCK_H},
            num_warps=4,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=(
                triton_ptr_spec(
                    hidden_states, message, forget_logits, gain_logits, out
                ),
                mg_stride_key,
            ),
        )
    elif H <= 8192:
        BLOCK_H = max(64, _next_pow2(H))
        num_warps = 4 if BLOCK_H <= 1024 else (8 if BLOCK_H <= 4096 else 16)
        launch_triton_fast(
            _fused_message_gate_mix_rmsnorm_reg_kernel,
            (T,),
            (
                hidden_states,
                message,
                forget_logits,
                gain_logits,
                norm_weight,
                out,
                hidden_states.stride(0),
                message.stride(0),
                forget_logits.stride(0),
                gain_logits.stride(0),
                out.stride(0),
                H,
                inv_H,
                eps,
            ),
            {"HAS_NORM": True, "BLOCK_H": BLOCK_H},
            num_warps=num_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=(
                triton_ptr_spec(
                    hidden_states, message, forget_logits, gain_logits, norm_weight, out
                ),
                mg_stride_key,
            ),
        )
    else:
        launch_triton_fast(
            _fused_message_gate_mix_rmsnorm_chunked_kernel,
            (T,),
            (
                hidden_states,
                message,
                forget_logits,
                gain_logits,
                norm_weight,
                out,
                hidden_states.stride(0),
                message.stride(0),
                forget_logits.stride(0),
                gain_logits.stride(0),
                out.stride(0),
                H,
                inv_H,
                eps,
            ),
            {"BLOCK_H": 1024},
            num_warps=8,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=(
                triton_ptr_spec(
                    hidden_states, message, forget_logits, gain_logits, norm_weight, out
                ),
                mg_stride_key,
            ),
        )
    return out


_DUAL_NORM_BATCHED_NO_SPEC = ("inv_H", "eps")


@triton.jit(do_not_specialize=_DUAL_NORM_BATCHED_NO_SPEC)
def _dual_rmsnorm_concat_batched_reg_kernel(
    h_ptr,  # [T, H] if SHARE_H else [Q, T, H]
    m_ptr,  # [Q, T, H]
    out_ptr,  # [Q, T, 2*H]
    stride_h_q: tl.int64,
    stride_h_t: tl.int64,
    stride_m_q: tl.int64,
    stride_m_t: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    Q: tl.constexpr,
    SHARE_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Batched fused (rmsnorm0(h), rmsnorm0(m)) -> [Q, T, 2*H] for H <= 8192."""
    t = tl.program_id(0).to(tl.int64)
    pid_role = tl.program_id(1)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    out_ty = out_ptr.dtype.element_ty

    if SHARE_H:
        if pid_role == 0:
            x = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            y = (x * tl.rsqrt(tl.sum(x * x, axis=0) * inv_H + eps)).to(out_ty)
            for q in tl.static_range(Q):
                tl.store(
                    out_ptr + q * stride_o_q + t * stride_o_t + h_offs,
                    y,
                    mask=h_mask,
                )
        else:
            q = pid_role - 1
            x = tl.load(
                m_ptr + q * stride_m_q + t * stride_m_t + h_offs,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            y = (x * tl.rsqrt(tl.sum(x * x, axis=0) * inv_H + eps)).to(out_ty)
            tl.store(
                out_ptr + q * stride_o_q + t * stride_o_t + H + h_offs,
                y,
                mask=h_mask,
            )
    else:
        q = pid_role // 2
        is_m = pid_role % 2
        if is_m == 0:
            x = tl.load(
                h_ptr + q * stride_h_q + t * stride_h_t + h_offs,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            dst = out_ptr + q * stride_o_q + t * stride_o_t + h_offs
        else:
            x = tl.load(
                m_ptr + q * stride_m_q + t * stride_m_t + h_offs,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            dst = out_ptr + q * stride_o_q + t * stride_o_t + H + h_offs
        y = (x * tl.rsqrt(tl.sum(x * x, axis=0) * inv_H + eps)).to(out_ty)
        tl.store(dst, y, mask=h_mask)


@triton.jit(do_not_specialize=_DUAL_NORM_BATCHED_NO_SPEC)
def _dual_rmsnorm_concat_batched_chunked_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    stride_h_q: tl.int64,
    stride_h_t: tl.int64,
    stride_m_q: tl.int64,
    stride_m_t: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    Q: tl.constexpr,
    SHARE_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fallback batched dual RMSNorm + concat for H > 8192."""
    t = tl.program_id(0).to(tl.int64)
    pid_role = tl.program_id(1)
    out_ty = out_ptr.dtype.element_ty

    if SHARE_H:
        src_base = (
            (h_ptr + t * stride_h_t)
            if pid_role == 0
            else (m_ptr + (pid_role - 1) * stride_m_q + t * stride_m_t)
        )
    else:
        q = pid_role // 2
        is_m = pid_role % 2
        src_base = (
            (h_ptr + q * stride_h_q + t * stride_h_t)
            if is_m == 0
            else (m_ptr + q * stride_m_q + t * stride_m_t)
        )

    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(ss * inv_H + eps)

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        y = (x * inv_rms).to(out_ty)
        if SHARE_H:
            if pid_role == 0:
                for qq in tl.static_range(Q):
                    tl.store(
                        out_ptr + qq * stride_o_q + t * stride_o_t + h_offs,
                        y,
                        mask=h_mask,
                    )
            else:
                tl.store(
                    out_ptr + (pid_role - 1) * stride_o_q + t * stride_o_t + H + h_offs,
                    y,
                    mask=h_mask,
                )
        else:
            q = pid_role // 2
            h_off = 0 if (pid_role % 2 == 0) else H
            tl.store(
                out_ptr + q * stride_o_q + t * stride_o_t + h_off + h_offs,
                y,
                mask=h_mask,
            )


@triton.jit
def _fg_tanh_mix_decode_kernel(
    z_ptr,  # [Q, T, R]
    fg_w_ptr,  # [Q, 2*H, R] FP32
    h_ptr,  # [T, H] if SHARE_H else [Q, T, H]
    m_ptr,  # [Q, T, H]
    out_ptr,  # [Q, T, H]
    stride_z_q: tl.int64,
    stride_z_t: tl.int64,
    stride_w_q: tl.int64,
    stride_w_h: tl.int64,
    stride_h_q: tl.int64,
    stride_h_t: tl.int64,
    stride_m_q: tl.int64,
    stride_m_t: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    R,
    SHARE_H: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """High-SM-parallel decode fg_proj + tanh + mix kernel (eliminates gemvx & splitK)."""
    t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    q = tl.program_id(2).to(tl.int64)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    r_offs = tl.arange(0, R_PAD)
    h_mask = h_offs < H
    r_mask = r_offs < R
    hr_mask = h_mask[:, None] & r_mask[None, :]

    z = tl.load(
        z_ptr + q * stride_z_q + t * stride_z_t + r_offs, mask=r_mask, other=0.0
    ).to(tl.float32)
    fw = tl.load(
        fg_w_ptr + q * stride_w_q + h_offs[:, None] * stride_w_h + r_offs[None, :],
        mask=hr_mask,
        other=0.0,
    ).to(tl.float32)
    gw = tl.load(
        fg_w_ptr
        + q * stride_w_q
        + (H + h_offs[:, None]) * stride_w_h
        + r_offs[None, :],
        mask=hr_mask,
        other=0.0,
    ).to(tl.float32)

    f = tl.extra.cuda.libdevice.tanh(tl.sum(fw * z[None, :], axis=1))
    g = tl.extra.cuda.libdevice.tanh(tl.sum(gw * z[None, :], axis=1))

    hq_off = 0 if SHARE_H else q * stride_h_q
    h = tl.load(h_ptr + hq_off + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )
    m = tl.load(
        m_ptr + q * stride_m_q + t * stride_m_t + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    mixed = (1.0 - f) * h + g * m
    tl.store(
        out_ptr + q * stride_o_q + t * stride_o_t + h_offs,
        mixed.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit(do_not_specialize=("T",))
def _fg_tanh_mix_dot_kernel(
    z_ptr,  # [Q, T, R]
    fg_w_ptr,  # [Q, 2*H, R] BF16/FP32
    h_ptr,  # [T, H] if SHARE_H else [Q, T, H]
    m_ptr,  # [Q, T, H]
    out_ptr,  # [Q, T, H]
    stride_z_q: tl.int64,
    stride_z_t: tl.int64,
    stride_w_q: tl.int64,
    stride_w_h: tl.int64,
    stride_h_q: tl.int64,
    stride_h_t: tl.int64,
    stride_m_q: tl.int64,
    stride_m_t: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    T,
    H,
    R,
    SHARE_H: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    INPUT_PREC: tl.constexpr,
    USE_BF16_DOT: tl.constexpr = False,
):
    """Tensor-Core fused z @ [fw; gw].T + tanh + mix kernel (zero [Q,T,2H] HBM traffic)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    q = tl.program_id(2).to(tl.int64)

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    r_offs = tl.arange(0, R_PAD)

    t_mask = t_offs < T
    h_mask = h_offs < H
    r_mask = r_offs < R
    rh_mask = r_mask[:, None] & h_mask[None, :]
    z_ptrs = z_ptr + q * stride_z_q + t_offs[:, None] * stride_z_t + r_offs[None, :]
    fw_ptrs = fg_w_ptr + q * stride_w_q + h_offs[None, :] * stride_w_h + r_offs[:, None]
    gw_ptrs = (
        fg_w_ptr + q * stride_w_q + (H + h_offs[None, :]) * stride_w_h + r_offs[:, None]
    )

    if USE_BF16_DOT:
        z_tile = tl.load(z_ptrs, mask=t_mask[:, None] & r_mask[None, :], other=0.0).to(
            tl.bfloat16
        )
        fw_tile = tl.load(
            fw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.bfloat16)
        f = tl.extra.cuda.libdevice.tanh(tl.dot(z_tile, fw_tile, out_dtype=tl.float32))
        gw_tile = tl.load(
            gw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.bfloat16)
        g = tl.extra.cuda.libdevice.tanh(tl.dot(z_tile, gw_tile, out_dtype=tl.float32))
    else:
        z_tile = tl.load(z_ptrs, mask=t_mask[:, None] & r_mask[None, :], other=0.0).to(
            tl.float32
        )
        fw_tile = tl.load(
            fw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        f = tl.extra.cuda.libdevice.tanh(
            tl.dot(z_tile, fw_tile, input_precision=INPUT_PREC)
        )
        gw_tile = tl.load(
            gw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        g = tl.extra.cuda.libdevice.tanh(
            tl.dot(z_tile, gw_tile, input_precision=INPUT_PREC)
        )

    hq_off = 0 if SHARE_H else q * stride_h_q
    th_mask = t_mask[:, None] & h_mask[None, :]
    h_tile = tl.load(
        h_ptr + hq_off + t_offs[:, None] * stride_h_t + h_offs[None, :],
        mask=th_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    m_tile = tl.load(
        m_ptr + q * stride_m_q + t_offs[:, None] * stride_m_t + h_offs[None, :],
        mask=th_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)

    mixed = (1.0 - f) * h_tile + g * m_tile
    tl.store(
        out_ptr + q * stride_o_q + t_offs[:, None] * stride_o_t + h_offs[None, :],
        mixed.to(out_ptr.dtype.element_ty),
        mask=th_mask,
    )


_T5_NORM_BATCHED_NO_SPEC = ("inv_H", "eps")


@triton.jit(do_not_specialize=_T5_NORM_BATCHED_NO_SPEC)
def _batched_t5_rmsnorm_2seg_kernel(
    x_ptr,  # [Q, T, H]
    nw_ptr,  # [H] if SHARE_NW else [Q, H]
    out_ptr,  # [Q, T, H]
    stride_x_q: tl.int64,
    stride_x_t: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    SHARE_NW: tl.constexpr,
    H_MAIN: tl.constexpr,
    H_TAIL: tl.constexpr,
):
    """Exact-fit 2-segment batched T5 RMSNorm across (T, Q)."""
    t = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    h1 = tl.arange(0, H_MAIN)
    h2 = H_MAIN + tl.arange(0, H_TAIL)
    h2_mask = h2 < H
    RATIO: tl.constexpr = H_MAIN // H_TAIL

    xb = x_ptr + q * stride_x_q + t * stride_x_t
    xa = tl.load(xb + h1).to(tl.float32)
    x_b = tl.load(xb + h2, mask=h2_mask, other=0.0).to(tl.float32)
    ss = tl.sum(
        tl.sum(tl.reshape(xa * xa, (H_TAIL, RATIO)), axis=1) + x_b * x_b, axis=0
    )
    inv = tl.rsqrt(ss * inv_H + eps)

    nw_off = 0 if SHARE_NW else q * stride_nw_q
    ga = tl.load(nw_ptr + nw_off + h1, eviction_policy="evict_last").to(tl.float32)
    gb = tl.load(
        nw_ptr + nw_off + h2,
        mask=h2_mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)

    ob = out_ptr + q * stride_o_q + t * stride_o_t
    out_ty = out_ptr.dtype.element_ty
    tl.store(ob + h1, (xa * inv * ga).to(out_ty))
    tl.store(ob + h2, (x_b * inv * gb).to(out_ty), mask=h2_mask)


@triton.jit(do_not_specialize=_T5_NORM_BATCHED_NO_SPEC)
def _batched_t5_rmsnorm_reg_kernel(
    x_ptr,
    nw_ptr,
    out_ptr,
    stride_x_q: tl.int64,
    stride_x_t: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    SHARE_NW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    x = tl.load(
        x_ptr + q * stride_x_q + t * stride_x_t + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * inv_H + eps)
    nw_off = 0 if SHARE_NW else q * stride_nw_q
    g = tl.load(
        nw_ptr + nw_off + h_offs,
        mask=h_mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)
    tl.store(
        out_ptr + q * stride_o_q + t * stride_o_t + h_offs,
        (x * inv * g).to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit(do_not_specialize=_T5_NORM_BATCHED_NO_SPEC)
def _batched_t5_rmsnorm_chunked_kernel(
    x_ptr,
    nw_ptr,
    out_ptr,
    stride_x_q: tl.int64,
    stride_x_t: tl.int64,
    stride_nw_q: tl.int64,
    stride_o_q: tl.int64,
    stride_o_t: tl.int64,
    H,
    inv_H,
    eps,
    SHARE_NW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1).to(tl.int64)
    xb = x_ptr + q * stride_x_q + t * stride_x_t
    ob = out_ptr + q * stride_o_q + t * stride_o_t
    nw_off = 0 if SHARE_NW else q * stride_nw_q

    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(xb + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv = tl.rsqrt(ss * inv_H + eps)

    out_ty = out_ptr.dtype.element_ty
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(xb + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        g = tl.load(
            nw_ptr + nw_off + h_offs,
            mask=h_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        tl.store(ob + h_offs, (x * inv * g).to(out_ty), mask=h_mask)


def _launch_batched_t5_rmsnorm(
    x: torch.Tensor,
    norm_weights: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float,
    share_nw: bool,
    dev_idx: Optional[int] = None,
    stream_ptr: Optional[int] = None,
    capturing: Optional[bool] = None,
) -> None:
    Q, T, H = x.shape
    inv_H = 1.0 / float(H)
    nw_stride = 0 if share_nw else norm_weights.stride(0)
    if dev_idx is None or stream_ptr is None or capturing is None:
        dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(x.device)
    spec = (
        triton_ptr_spec(x, norm_weights, out),
        stride_spec(
            x.stride(0), x.stride(1), nw_stride, out.stride(0), out.stride(1), H
        ),
    )
    args = (
        x,
        norm_weights,
        out,
        x.stride(0),
        x.stride(1),
        nw_stride,
        out.stride(0),
        out.stride(1),
        H,
        inv_H,
        eps,
    )
    if H <= 8192:
        h_pow2 = 1 << (H.bit_length() - 1)
        tail = H - h_pow2
        if tail > 0 and tail <= (h_pow2 // 2) and h_pow2 >= 512:
            launch_triton_fast(
                _batched_t5_rmsnorm_2seg_kernel,
                (T, Q),
                args,
                {
                    "SHARE_NW": share_nw,
                    "H_MAIN": h_pow2,
                    "H_TAIL": max(64, _next_pow2(tail)),
                },
                num_warps=4,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                spec_key=spec,
            )
        else:
            BLOCK_H = max(64, _next_pow2(H))
            num_warps = 4 if BLOCK_H <= 1024 else (8 if BLOCK_H <= 4096 else 16)
            launch_triton_fast(
                _batched_t5_rmsnorm_reg_kernel,
                (T, Q),
                args,
                {"SHARE_NW": share_nw, "BLOCK_H": BLOCK_H},
                num_warps=num_warps,
                stream_ptr=stream_ptr,
                dev_idx=dev_idx,
                capturing=capturing,
                spec_key=spec,
            )
    else:
        launch_triton_fast(
            _batched_t5_rmsnorm_chunked_kernel,
            (T, Q),
            args,
            {"SHARE_NW": share_nw, "BLOCK_H": 1024},
            num_warps=8,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=spec,
        )


def _launch_fg_tanh_mix(
    z_3: torch.Tensor,
    fg_3: torch.Tensor,
    h_in: torch.Tensor,
    m_3: torch.Tensor,
    mix_dst: torch.Tensor,
    *,
    H: int,
    R: int,
    share_h: bool,
    down_dtype: torch.dtype,
    dev_idx: int,
    stream_ptr: int,
    capturing: bool,
) -> None:
    """Shared SM103 launcher for batched/single fused fg_proj + tanh + mix."""
    Q, T, _ = m_3.shape
    stride_hq = 0 if share_h else h_in.stride(0)
    stride_ht = h_in.stride(0) if share_h else h_in.stride(1)
    r_pad = max(16, _next_pow2(R))
    args = (
        z_3,
        fg_3,
        h_in,
        m_3,
        mix_dst,
        z_3.stride(0),
        z_3.stride(1),
        fg_3.stride(0),
        fg_3.stride(1),
        stride_hq,
        stride_ht,
        m_3.stride(0),
        m_3.stride(1),
        mix_dst.stride(0),
        mix_dst.stride(1),
        H,
        R,
    )
    spec = (
        triton_ptr_spec(z_3, fg_3, h_in, m_3, mix_dst),
        stride_spec(
            z_3.stride(0),
            z_3.stride(1),
            fg_3.stride(0),
            fg_3.stride(1),
            stride_hq,
            stride_ht,
            m_3.stride(0),
            m_3.stride(1),
            mix_dst.stride(0),
            mix_dst.stride(1),
            H,
            R,
        ),
    )
    if T <= 32:
        launch_triton_fast(
            _fg_tanh_mix_decode_kernel,
            (T, _cdiv(H, 64), Q),
            args,
            {"SHARE_H": share_h, "R_PAD": r_pad, "BLOCK_H": 64},
            num_warps=4,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=spec,
        )
        return

    use_bf16_dot = (down_dtype == torch.bfloat16) and (fg_3.dtype == torch.bfloat16)
    high_prec = down_dtype == torch.float32
    prec = "tf32x3" if high_prec else "tf32"
    bt = 64 if (use_bf16_dot or high_prec) else 32
    nw = 8 if use_bf16_dot else 4
    dot_args = args[:15] + (T, H, R)
    launch_triton_fast(
        _fg_tanh_mix_dot_kernel,
        (_cdiv(T, bt), _cdiv(H, 64), Q),
        dot_args,
        {
            "SHARE_H": share_h,
            "R_PAD": r_pad,
            "BLOCK_T": bt,
            "BLOCK_H": 64,
            "INPUT_PREC": prec,
            "USE_BF16_DOT": use_bf16_dot,
        },
        num_warps=nw,
        stream_ptr=stream_ptr,
        dev_idx=dev_idx,
        capturing=capturing,
        spec_key=spec,
    )


def _launch_fg_tanh_mix_and_norm(
    z_3: torch.Tensor,
    fg_3: torch.Tensor,
    h_in: torch.Tensor,
    m_3: torch.Tensor,
    out_3: torch.Tensor,
    norm_weights: Optional[torch.Tensor],
    *,
    H: int,
    R: int,
    eps: float,
    share_h: bool,
    share_nw: bool,
    down_dtype: torch.dtype,
    dev_idx: int,
    stream_ptr: int,
    capturing: bool,
) -> None:
    """Shared launcher for 2-kernel fg+tanh+mix (+ optional T5-RMSNorm)."""
    Q, T, _ = m_3.shape
    mix_dst = (
        torch.empty((Q, T, H), dtype=torch.float32, device=m_3.device)
        if norm_weights is not None
        else out_3
    )

    _launch_fg_tanh_mix(
        z_3,
        fg_3,
        h_in,
        m_3,
        mix_dst,
        H=H,
        R=R,
        share_h=share_h,
        down_dtype=down_dtype,
        dev_idx=dev_idx,
        stream_ptr=stream_ptr,
        capturing=capturing,
    )
    if norm_weights is not None:
        _launch_batched_t5_rmsnorm(
            mix_dst,
            norm_weights,
            out_3,
            eps=eps,
            share_nw=share_nw,
            dev_idx=dev_idx,
            stream_ptr=stream_ptr,
            capturing=capturing,
        )


def fused_message_gate_batched(
    hidden_states: torch.Tensor,  # [T, H] or [Q, T, H]
    messages: torch.Tensor,  # [Q, T, H]
    down_weights_t: torch.Tensor,  # [Q, 2*H, R]
    fg_weights_packed: torch.Tensor,  # [Q, 2*H, R]
    *,
    norm_weights: Optional[torch.Tensor] = None,  # [H] or [Q, H]
    eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched fused MessageGate for Q gates (e.g. Q=3 QKV or Q=1 MLP)."""
    Q, T, H = messages.shape
    R = int(down_weights_t.shape[2])
    share_h = hidden_states.ndim == 2
    if share_h:
        assert hidden_states.shape == (T, H)
    else:
        assert hidden_states.shape == (Q, T, H)
    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if messages.stride(-1) != 1:
        messages = messages.contiguous()

    if out_dtype is None:
        out_dtype = norm_weights.dtype if norm_weights is not None else torch.float32
    if out is None:
        out = torch.empty((Q, T, H), dtype=out_dtype, device=messages.device)
    else:
        assert tuple(out.shape) == (Q, T, H) and out.stride(-1) == 1

    if T == 0:
        return out

    share_nw = False
    if norm_weights is not None:
        share_nw = norm_weights.ndim == 1
        if share_nw:
            assert norm_weights.shape == (H,)
        else:
            assert norm_weights.shape == (Q, H)
        if norm_weights.stride(-1) != 1:
            norm_weights = norm_weights.contiguous()

    # 1. Dual RMSNorm + concat across Q gates in 1 kernel
    gate_in = torch.empty(
        (Q, T, 2 * H), dtype=down_weights_t.dtype, device=messages.device
    )
    inv_H = 1.0 / float(H)
    roles = (Q + 1) if share_h else (2 * Q)
    stride_hq = 0 if share_h else hidden_states.stride(0)
    stride_ht = hidden_states.stride(0) if share_h else hidden_states.stride(1)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(messages.device)
    spec_dual = (
        triton_ptr_spec(hidden_states, messages, gate_in),
        stride_spec(
            stride_hq,
            stride_ht,
            messages.stride(0),
            messages.stride(1),
            gate_in.stride(0),
            gate_in.stride(1),
            H,
        ),
    )
    dual_args = (
        hidden_states,
        messages,
        gate_in,
        stride_hq,
        stride_ht,
        messages.stride(0),
        messages.stride(1),
        gate_in.stride(0),
        gate_in.stride(1),
        H,
        inv_H,
        eps,
    )
    if H <= 8192:
        BLOCK_H = max(64, _next_pow2(H))
        num_warps = 4 if BLOCK_H <= 1024 else (8 if BLOCK_H <= 4096 else 16)
        launch_triton_fast(
            _dual_rmsnorm_concat_batched_reg_kernel,
            (T, roles),
            dual_args,
            {"Q": Q, "SHARE_H": share_h, "BLOCK_H": BLOCK_H},
            num_warps=num_warps,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=spec_dual,
        )
    else:
        launch_triton_fast(
            _dual_rmsnorm_concat_batched_chunked_kernel,
            (T, roles),
            dual_args,
            {"Q": Q, "SHARE_H": share_h, "BLOCK_H": 1024},
            num_warps=8,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=spec_dual,
        )

    # 2. Down projection [Q, T, 2*H] @ [Q, 2*H, R] -> z [Q, T, R] (no .float() copy!)
    z = torch.bmm(gate_in, down_weights_t)

    # 3. Fused fg_proj + tanh + mix (+ T5 RMSNorm)
    if R <= 128 and H >= 64 and fg_weights_packed.stride(-1) == 1:
        _launch_fg_tanh_mix_and_norm(
            z,
            fg_weights_packed,
            hidden_states,
            messages,
            out,
            norm_weights,
            H=H,
            R=R,
            eps=eps,
            share_h=share_h,
            share_nw=share_nw,
            down_dtype=down_weights_t.dtype,
            dev_idx=dev_idx,
            stream_ptr=stream_ptr,
            capturing=capturing,
        )
        return out

    # Fallback for unusual R > 128 or H < 64
    fg_logits = torch.bmm(
        z.to(fg_weights_packed.dtype), fg_weights_packed.transpose(1, 2)
    )
    for q in range(Q):
        h_q = hidden_states if share_h else hidden_states[q]
        nw_q = (
            (norm_weights if share_nw else norm_weights[q])
            if norm_weights is not None
            else None
        )
        fused_message_gate_mix_rmsnorm(
            h_q,
            messages[q],
            fg_logits[q, :, :H],
            fg_logits[q, :, H:],
            norm_weight=nw_q,
            eps=eps,
            out_dtype=out_dtype,
            out=out[q],
        )
    return out


def fused_message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: Optional[torch.dtype] = None,
    fg_weight_packed: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused ``Inkling2LoopMessageGate`` (+ optional fused output T5 RMSNorm).

    Computes:
      1. ``gate_in = cat([rmsnorm0(h), rmsnorm0(m)], dim=-1).to(down_weight.dtype)`` (1 Triton kernel)
      2. ``z = F.linear(gate_in, down_weight)``
      3. ``out = (1 - tanh(z @ forget_weight.T)) * h + tanh(z @ gain_weight.T) * m``
         (+ optional T5 RMSNorm ``norm_weight`` in the epilogue kernel).
    """
    assert hidden_states.ndim == 2 and message.shape == hidden_states.shape
    T, H = hidden_states.shape
    R = down_weight.shape[0]
    if out_dtype is None:
        out_dtype = norm_weight.dtype if norm_weight is not None else torch.float32
    if T == 0:
        return (
            out
            if out is not None
            else torch.empty((0, H), dtype=out_dtype, device=hidden_states.device)
        )

    # 1. Fused dual unweighted RMSNorm + concat + cast to down_weight.dtype.
    gate_in = fused_dual_rmsnorm_concat(
        hidden_states, message, eps=eps, out_dtype=down_weight.dtype
    )

    # 2. Down projection [T, 2*H] -> [T, R] (keep down_weight.dtype when fused kernel reads it).
    z_raw = F.linear(gate_in, down_weight)

    # 3. For small-batch decode without output norm and small rank R <= 128, fuse
    #    both [T, R] @ [R, H] GEMVs directly into the tanh+mix Triton kernel.
    device = hidden_states.device
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(device)
    if (
        norm_weight is None
        and T <= 16
        and R <= 128
        and forget_weight.stride(-1) == 1
        and gain_weight.stride(-1) == 1
    ):
        if out is None:
            out = torch.empty((T, H), dtype=out_dtype, device=device)
        z = z_raw.float()
        BLOCK_H = 64
        BLOCK_R = max(16, _next_pow2(R))
        grid = (T, _cdiv(H, BLOCK_H))
        launch_triton_fast(
            _fused_message_gate_proj_mix_nonorm_kernel,
            grid,
            (
                z,
                forget_weight,
                gain_weight,
                hidden_states,
                message,
                out,
                z.stride(0),
                forget_weight.stride(0),
                gain_weight.stride(0),
                hidden_states.stride(0),
                message.stride(0),
                out.stride(0),
                H,
                R,
            ),
            {"BLOCK_H": BLOCK_H, "BLOCK_R": BLOCK_R},
            num_warps=4,
            stream_ptr=stream_ptr,
            dev_idx=dev_idx,
            capturing=capturing,
            spec_key=(
                triton_ptr_spec(
                    z, forget_weight, gain_weight, hidden_states, message, out
                ),
                stride_spec(
                    z.stride(0),
                    forget_weight.stride(0),
                    gain_weight.stride(0),
                    hidden_states.stride(0),
                    message.stride(0),
                    out.stride(0),
                    H,
                    R,
                ),
            ),
        )
        return out

    # 4. Fast fused fg_tanh_mix (+ batched T5 RMSNorm) when fg_weight_packed is available.
    if (
        fg_weight_packed is not None
        and R <= 128
        and H >= 64
        and fg_weight_packed.stride(-1) == 1
    ):
        if out is None:
            out = torch.empty((T, H), dtype=out_dtype, device=device)
        if hidden_states.stride(-1) != 1:
            hidden_states = hidden_states.contiguous()
        if message.stride(-1) != 1:
            message = message.contiguous()
        nw_use = (
            (norm_weight if norm_weight.stride(-1) == 1 else norm_weight.contiguous())
            if norm_weight is not None
            else None
        )
        _launch_fg_tanh_mix_and_norm(
            z_raw.unsqueeze(0),
            fg_weight_packed.unsqueeze(0),
            hidden_states,
            message.unsqueeze(0),
            out.unsqueeze(0),
            nw_use,
            H=H,
            R=R,
            eps=eps,
            share_h=True,
            share_nw=True,
            down_dtype=down_weight.dtype,
            dev_idx=dev_idx,
            stream_ptr=stream_ptr,
            capturing=capturing,
        )
        return out

    # 5. General fallback
    fg_dtype = (
        fg_weight_packed.dtype if fg_weight_packed is not None else forget_weight.dtype
    )
    z = z_raw.to(fg_dtype)
    if fg_weight_packed is not None:
        fg_logits = F.linear(z, fg_weight_packed)  # [T, 2*H]
        f_logits = fg_logits[:, :H]
        g_logits = fg_logits[:, H:]
    else:
        f_logits = F.linear(z, forget_weight)
        g_logits = F.linear(z, gain_weight)

    return fused_message_gate_mix_rmsnorm(
        hidden_states,
        message,
        f_logits,
        g_logits,
        norm_weight=norm_weight,
        eps=eps,
        out_dtype=out_dtype,
        out=out,
    )


class MessageGate(nn.Module):
    """Fused cross-pass MessageGate module (``gate_rank=64``, FP32 gate projections)."""

    def __init__(
        self,
        hidden_size: int,
        gate_rank: int = 64,
        eps: float = DEFAULT_RMS_NORM_EPS,
        down_dtype: torch.dtype = torch.bfloat16,
        fg_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.gate_rank = gate_rank
        self.eps = eps
        self.down_weight = nn.Parameter(
            torch.empty(gate_rank, 2 * hidden_size, dtype=down_dtype)
        )
        self.forget_weight = nn.Parameter(
            torch.empty(hidden_size, gate_rank, dtype=fg_dtype)
        )
        self.gain_weight = nn.Parameter(
            torch.empty(hidden_size, gate_rank, dtype=fg_dtype)
        )
        self._fg_weight_packed: Optional[torch.Tensor] = None

    def pack_weights(self) -> None:
        """Pack [forget_weight; gain_weight] once after checkpoint load for single-GEMM up-proj."""
        fw = self.forget_weight.data
        gw = self.gain_weight.data
        if fw.dtype != gw.dtype:
            fw = fw.float()
            gw = gw.float()
        packed = torch.cat([fw, gw], dim=0).contiguous()
        if (
            self._fg_weight_packed is not None
            and self._fg_weight_packed.shape == packed.shape
            and self._fg_weight_packed.dtype == packed.dtype
            and self._fg_weight_packed.device == packed.device
        ):
            self._fg_weight_packed.copy_(packed)
        else:
            self._fg_weight_packed = packed

    def forward(
        self,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        *,
        norm_weight: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return fused_message_gate(
            hidden_states,
            message,
            self.down_weight,
            self.forget_weight,
            self.gain_weight,
            norm_weight=norm_weight,
            eps=self.eps,
            out_dtype=out_dtype,
            fg_weight_packed=self._fg_weight_packed,
            out=out,
        )


__all__ = [
    "DEFAULT_MAX_BLOCKS",
    "DEFAULT_RMS_NORM_EPS",
    "BlockAttentionResidual",
    "Inkling2AttnResState",
    "MessageAttentionResidual",
    "MessageGate",
    "fused_attn_res_rmsnorm",
    "fused_dual_rmsnorm_concat",
    "fused_message_gate",
    "fused_message_gate_batched",
    "fused_message_gate_mix_rmsnorm",
]
