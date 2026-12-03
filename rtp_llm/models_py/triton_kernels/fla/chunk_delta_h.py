# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import logging

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.common.offset import linear_offset_64
from rtp_llm.models_py.triton_kernels.fla.index import (
    fast_launch_triton_kernel,
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from rtp_llm.models_py.triton_kernels.fla.op import exp, exp2, safe_exp
from rtp_llm.models_py.triton_kernels.fla.utils import (
    get_multiprocessor_count,
    is_amd,
    is_amd_cdna3,
    is_amd_cdna4,
    is_nvidia_hopper,
)

logger = logging.getLogger(__name__)

# TODO(V-first migration): Gluon CDNA4 chunk-h path is disabled until the mfma
# layout is ported from K-first to V-first cache layout to match the Triton
# fallback + chunk_o + fused_recurrent paths. No CDNA4 hardware available for
# validation at the moment. Track progress alongside V-first unification work.
_GLUON_PATH_VFIRST_DONE = False
_gluon_fallback_warned = False

NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8, 16]


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
# @triton.autotune(
#     configs=[
#         triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
#         for num_warps in [2, 4]
#         for num_stages in [2, 3, 4]
#         for BV in [32, 64]
#     ],
#     key=["H", "K", "V", "BT", "USE_G"],
#     use_cuda_graph=use_cuda_graph,
# )
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_LOG2: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK] — V-first layout matches SGL main / FLA state_v_first=True so
    # the on-disk SSM cache (already declared as (..., V, K)) and the chunk
    # pipeline agree on the same byte formula `v*K + k`.
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    h += linear_offset_64(boh, H * K * V) + linear_offset_64(i_h, K * V)
    v += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    k += linear_offset_64(bos, Hg * K) + linear_offset_64(i_h // (H // Hg), K)
    w += linear_offset_64(bos, H * K) + linear_offset_64(i_h, K)
    if SAVE_NEW_VALUE:
        v_new += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    stride_v = H * V
    stride_h = H * K * V
    stride_k = Hg * K
    stride_w = H * K
    if USE_INITIAL_STATE:
        h0 += linear_offset_64(i_nh, K * V)
    if STORE_FINAL_STATE:
        ht += linear_offset_64(i_nh, K * V)

    # load initial state — V-first view: (V, K) + strides (K, 1)
    if USE_INITIAL_STATE:
        p_h0_1_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
        p_h0_1_m0 = (p_h0_1_i0 >= 0) & (p_h0_1_i0 < (V))
        p_h0_1_i1 = tl.arange(0, 64).to(tl.int64) + (0)
        p_h0_1_m1 = (p_h0_1_i1 >= 0) & (p_h0_1_i1 < (K))
        p_h0_1 = (h0) + p_h0_1_i0[:, None] * (K) + p_h0_1_i1[None, :] * (1)
        b_h1 += tl.load(
            p_h0_1, mask=p_h0_1_m0[:, None] & p_h0_1_m1[None, :], other=0
        ).to(tl.float32)
        if K > 64:
            p_h0_2_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_h0_2_m0 = (p_h0_2_i0 >= 0) & (p_h0_2_i0 < (V))
            p_h0_2_i1 = tl.arange(0, 64).to(tl.int64) + (64)
            p_h0_2_m1 = (p_h0_2_i1 >= 0) & (p_h0_2_i1 < (K))
            p_h0_2 = (h0) + p_h0_2_i0[:, None] * (K) + p_h0_2_i1[None, :] * (1)
            b_h2 += tl.load(
                p_h0_2, mask=p_h0_2_m0[:, None] & p_h0_2_m1[None, :], other=0
            ).to(tl.float32)
        if K > 128:
            p_h0_3_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_h0_3_m0 = (p_h0_3_i0 >= 0) & (p_h0_3_i0 < (V))
            p_h0_3_i1 = tl.arange(0, 64).to(tl.int64) + (128)
            p_h0_3_m1 = (p_h0_3_i1 >= 0) & (p_h0_3_i1 < (K))
            p_h0_3 = (h0) + p_h0_3_i0[:, None] * (K) + p_h0_3_i1[None, :] * (1)
            b_h3 += tl.load(
                p_h0_3, mask=p_h0_3_m0[:, None] & p_h0_3_m1[None, :], other=0
            ).to(tl.float32)
        if K > 192:
            p_h0_4_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_h0_4_m0 = (p_h0_4_i0 >= 0) & (p_h0_4_i0 < (V))
            p_h0_4_i1 = tl.arange(0, 64).to(tl.int64) + (192)
            p_h0_4_m1 = (p_h0_4_i1 >= 0) & (p_h0_4_i1 < (K))
            p_h0_4 = (h0) + p_h0_4_i0[:, None] * (K) + p_h0_4_i1[None, :] * (1)
            b_h4 += tl.load(
                p_h0_4, mask=p_h0_4_m0[:, None] & p_h0_4_m1[None, :], other=0
            ).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        h_chunk = h + linear_offset_64(i_t, stride_h)
        p_h1_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
        p_h1_m0 = (p_h1_i0 >= 0) & (p_h1_i0 < (V))
        p_h1_i1 = tl.arange(0, 64).to(tl.int64) + (0)
        p_h1_m1 = (p_h1_i1 >= 0) & (p_h1_i1 < (K))
        p_h1 = (h_chunk) + p_h1_i0[:, None] * (K) + p_h1_i1[None, :] * (1)
        tl.store(
            p_h1,
            b_h1.to(p_h1.dtype.element_ty),
            mask=p_h1_m0[:, None] & p_h1_m1[None, :],
        )
        if K > 64:
            p_h2_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_h2_m0 = (p_h2_i0 >= 0) & (p_h2_i0 < (V))
            p_h2_i1 = tl.arange(0, 64).to(tl.int64) + (64)
            p_h2_m1 = (p_h2_i1 >= 0) & (p_h2_i1 < (K))
            p_h2 = (h_chunk) + p_h2_i0[:, None] * (K) + p_h2_i1[None, :] * (1)
            tl.store(
                p_h2,
                b_h2.to(p_h2.dtype.element_ty),
                mask=p_h2_m0[:, None] & p_h2_m1[None, :],
            )
        if K > 128:
            p_h3_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_h3_m0 = (p_h3_i0 >= 0) & (p_h3_i0 < (V))
            p_h3_i1 = tl.arange(0, 64).to(tl.int64) + (128)
            p_h3_m1 = (p_h3_i1 >= 0) & (p_h3_i1 < (K))
            p_h3 = (h_chunk) + p_h3_i0[:, None] * (K) + p_h3_i1[None, :] * (1)
            tl.store(
                p_h3,
                b_h3.to(p_h3.dtype.element_ty),
                mask=p_h3_m0[:, None] & p_h3_m1[None, :],
            )
        if K > 192:
            p_h4_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_h4_m0 = (p_h4_i0 >= 0) & (p_h4_i0 < (V))
            p_h4_i1 = tl.arange(0, 64).to(tl.int64) + (192)
            p_h4_m1 = (p_h4_i1 >= 0) & (p_h4_i1 < (K))
            p_h4 = (h_chunk) + p_h4_i0[:, None] * (K) + p_h4_i1[None, :] * (1)
            tl.store(
                p_h4,
                b_h4.to(p_h4.dtype.element_ty),
                mask=p_h4_m0[:, None] & p_h4_m1[None, :],
            )

        # b_v = b_w @ b_h.T  — b_h is now (BV, 64); transpose at dot time.
        p_w_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
        p_w_m0 = (p_w_i0 >= 0) & (p_w_i0 < (T))
        p_w_i1 = tl.arange(0, 64).to(tl.int64) + (0)
        p_w_m1 = (p_w_i1 >= 0) & (p_w_i1 < (K))
        p_w = (w) + p_w_i0[:, None] * (stride_w) + p_w_i1[None, :] * (1)
        b_w = tl.load(p_w, mask=p_w_m0[:, None] & p_w_m1[None, :], other=0)
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_w_m0 = (p_w_i0 >= 0) & (p_w_i0 < (T))
            p_w_i1 = tl.arange(0, 64).to(tl.int64) + (64)
            p_w_m1 = (p_w_i1 >= 0) & (p_w_i1 < (K))
            p_w = (w) + p_w_i0[:, None] * (stride_w) + p_w_i1[None, :] * (1)
            b_w = tl.load(p_w, mask=p_w_m0[:, None] & p_w_m1[None, :], other=0)
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_w_m0 = (p_w_i0 >= 0) & (p_w_i0 < (T))
            p_w_i1 = tl.arange(0, 64).to(tl.int64) + (128)
            p_w_m1 = (p_w_i1 >= 0) & (p_w_i1 < (K))
            p_w = (w) + p_w_i0[:, None] * (stride_w) + p_w_i1[None, :] * (1)
            b_w = tl.load(p_w, mask=p_w_m0[:, None] & p_w_m1[None, :], other=0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_w_m0 = (p_w_i0 >= 0) & (p_w_i0 < (T))
            p_w_i1 = tl.arange(0, 64).to(tl.int64) + (192)
            p_w_m1 = (p_w_i1 >= 0) & (p_w_i1 < (K))
            p_w = (w) + p_w_i0[:, None] * (stride_w) + p_w_i1[None, :] * (1)
            b_w = tl.load(p_w, mask=p_w_m0[:, None] & p_w_m1[None, :], other=0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        p_v_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
        p_v_m0 = (p_v_i0 >= 0) & (p_v_i0 < (T))
        p_v_i1 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
        p_v_m1 = (p_v_i1 >= 0) & (p_v_i1 < (V))
        p_v = (v) + p_v_i0[:, None] * (stride_v) + p_v_i1[None, :] * (1)
        b_v = tl.load(p_v, mask=p_v_m0[:, None] & p_v_m1[None, :], other=0) - b_v

        if SAVE_NEW_VALUE:
            p_v_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_v_m0 = (p_v_i0 >= 0) & (p_v_i0 < (T))
            p_v_i1 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_v_m1 = (p_v_i1 >= 0) & (p_v_i1 < (V))
            p_v = (v_new) + p_v_i0[:, None] * (stride_v) + p_v_i1[None, :] * (1)
            tl.store(
                p_v,
                b_v.to(p_v.dtype.element_ty),
                mask=p_v_m0[:, None] & p_v_m1[None, :],
            )

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            g_base = g + linear_offset_64(bos, H) + i_h
            g_last = g_base + linear_offset_64(last_idx, H)
            if IS_LOG2:
                # AMD path: g is in log2 domain (RCP_LN2-scaled cumsum upstream).
                # The fp32 promotions, int64 index and m_t mask are robustness
                # tweaks added together with the log2 rewrite for MI355X/MI308X.
                m_t = (i_t * BT + tl.arange(0, BT)) < T
                b_g_last = tl.load(g_last).to(tl.float32)
                p_g_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
                p_g_m0 = (p_g_i0 >= 0) & (p_g_i0 < (T))
                p_g = (g_base) + p_g_i0 * (H)
                b_g = tl.load(p_g, mask=p_g_m0, other=0).to(tl.float32)
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
            else:
                # NVIDIA path: g is in natural-log domain. Keep the original
                # exp/safe_exp formulation and integer indexing for bit-level
                # parity with the pre-optimization implementation.
                b_g_last = tl.load(g_last)
                p_g_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
                p_g_m0 = (p_g_i0 >= 0) & (p_g_i0 < (T))
                p_g = (g_base) + p_g_i0 * (H)
                b_g = tl.load(p_g, mask=p_g_m0, other=0)
                b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
                b_g_last = exp(b_g_last)
            b_h1 = b_h1 * b_g_last
            if K > 64:
                b_h2 = b_h2 * b_g_last
            if K > 128:
                b_h3 = b_h3 * b_g_last
            if K > 192:
                b_h4 = b_h4 * b_g_last

        if USE_GK:
            gk_base = gk + linear_offset_64(bos, H * K) + linear_offset_64(i_h, K)
            gk_last = gk_base + linear_offset_64(last_idx, H * K)
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk_last + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            # b_h is (BV, 64) — broadcast K-dim weight on the trailing axis.
            if IS_LOG2:
                b_h1 *= exp2(b_gk_last1.to(tl.float32))[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk_last + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if IS_LOG2:
                    b_h2 *= exp2(b_gk_last2.to(tl.float32))[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk_last + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if IS_LOG2:
                    b_h3 *= exp2(b_gk_last3.to(tl.float32))[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk_last + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if IS_LOG2:
                    b_h4 *= exp2(b_gk_last4.to(tl.float32))[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        # b_h += (b_k @ b_v).T  — outer-product is (64, BV); transpose to (BV, 64)
        # to match the V-first b_h layout.
        p_k_i0 = tl.arange(0, 64).to(tl.int64) + (0)
        p_k_m0 = (p_k_i0 >= 0) & (p_k_i0 < (K))
        p_k_i1 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
        p_k_m1 = (p_k_i1 >= 0) & (p_k_i1 < (T))
        p_k = (k) + p_k_i0[:, None] * (1) + p_k_i1[None, :] * (stride_k)
        b_k = tl.load(p_k, mask=p_k_m0[:, None] & p_k_m1[None, :], other=0)
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            p_k_i0 = tl.arange(0, 64).to(tl.int64) + (64)
            p_k_m0 = (p_k_i0 >= 0) & (p_k_i0 < (K))
            p_k_i1 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_k_m1 = (p_k_i1 >= 0) & (p_k_i1 < (T))
            p_k = (k) + p_k_i0[:, None] * (1) + p_k_i1[None, :] * (stride_k)
            b_k = tl.load(p_k, mask=p_k_m0[:, None] & p_k_m1[None, :], other=0)
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            p_k_i0 = tl.arange(0, 64).to(tl.int64) + (128)
            p_k_m0 = (p_k_i0 >= 0) & (p_k_i0 < (K))
            p_k_i1 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_k_m1 = (p_k_i1 >= 0) & (p_k_i1 < (T))
            p_k = (k) + p_k_i0[:, None] * (1) + p_k_i1[None, :] * (stride_k)
            b_k = tl.load(p_k, mask=p_k_m0[:, None] & p_k_m1[None, :], other=0)
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k_i0 = tl.arange(0, 64).to(tl.int64) + (192)
            p_k_m0 = (p_k_i0 >= 0) & (p_k_i0 < (K))
            p_k_i1 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
            p_k_m1 = (p_k_i1 >= 0) & (p_k_i1 < (T))
            p_k = (k) + p_k_i0[:, None] * (1) + p_k_i1[None, :] * (stride_k)
            b_k = tl.load(p_k, mask=p_k_m0[:, None] & p_k_m1[None, :], other=0)
            b_h4 += tl.trans(tl.dot(b_k, b_v))

    # epilogue — V-first store
    if STORE_FINAL_STATE:
        p_ht_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
        p_ht_m0 = (p_ht_i0 >= 0) & (p_ht_i0 < (V))
        p_ht_i1 = tl.arange(0, 64).to(tl.int64) + (0)
        p_ht_m1 = (p_ht_i1 >= 0) & (p_ht_i1 < (K))
        p_ht = (ht) + p_ht_i0[:, None] * (K) + p_ht_i1[None, :] * (1)
        tl.store(
            p_ht,
            b_h1.to(p_ht.dtype.element_ty),
            mask=p_ht_m0[:, None] & p_ht_m1[None, :],
        )
        if K > 64:
            p_ht_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_ht_m0 = (p_ht_i0 >= 0) & (p_ht_i0 < (V))
            p_ht_i1 = tl.arange(0, 64).to(tl.int64) + (64)
            p_ht_m1 = (p_ht_i1 >= 0) & (p_ht_i1 < (K))
            p_ht = (ht) + p_ht_i0[:, None] * (K) + p_ht_i1[None, :] * (1)
            tl.store(
                p_ht,
                b_h2.to(p_ht.dtype.element_ty),
                mask=p_ht_m0[:, None] & p_ht_m1[None, :],
            )
        if K > 128:
            p_ht_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_ht_m0 = (p_ht_i0 >= 0) & (p_ht_i0 < (V))
            p_ht_i1 = tl.arange(0, 64).to(tl.int64) + (128)
            p_ht_m1 = (p_ht_i1 >= 0) & (p_ht_i1 < (K))
            p_ht = (ht) + p_ht_i0[:, None] * (K) + p_ht_i1[None, :] * (1)
            tl.store(
                p_ht,
                b_h3.to(p_ht.dtype.element_ty),
                mask=p_ht_m0[:, None] & p_ht_m1[None, :],
            )
        if K > 192:
            p_ht_i0 = tl.arange(0, BV).to(tl.int64) + (i_v * BV)
            p_ht_m0 = (p_ht_i0 >= 0) & (p_ht_i0 < (V))
            p_ht_i1 = tl.arange(0, 64).to(tl.int64) + (192)
            p_ht_m1 = (p_ht_i1 >= 0) & (p_ht_i1 < (K))
            p_ht = (ht) + p_ht_i0[:, None] * (K) + p_ht_i1[None, :] * (1)
            tl.store(
                p_ht,
                b_h4.to(p_ht.dtype.element_ty),
                mask=p_ht_m0[:, None] & p_ht_m1[None, :],
            )


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    state_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        state_dtype: dtype of the per-chunk hidden state buffer ``h``.
            If explicitly provided by the caller, it is honored on both the
            generic Triton fallback path and the Gluon/AMD CDNA4 path.
            If ``None``, defaults to fp32 on all backends to preserve
            precision (the kernel accumulates in fp32 internally).
    """
    # Gluon dispatch for AMD CDNA4 (MI355X): ~10-18% faster for TP2 H≤32 T≤64K
    try:
        from rtp_llm.models_py.triton_kernels.fla.chunk_delta_h_gluon import (
            _is_gluon_beneficial,
            chunk_gated_delta_rule_fwd_h_gluon,
        )

        _gluon_available = True
    except ImportError:
        _gluon_available = False

    if _gluon_available:
        H = u.shape[-2]
        T = k.shape[1]
        K = k.shape[-1]
        V = u.shape[-1]
        global _gluon_fallback_warned
        if not _GLUON_PATH_VFIRST_DONE and not _gluon_fallback_warned:
            logger.warning(
                "Gluon CDNA4 chunk-h disabled pending V-first layout port; "
                "MI355X falling back to Triton path."
            )
            _gluon_fallback_warned = True
        if (
            _GLUON_PATH_VFIRST_DONE
            and gk is None
            and _is_gluon_beneficial(
                H, T, K, k_dtype=k.dtype, v_dim=V, cu_seqlens=cu_seqlens
            )
        ):
            return chunk_gated_delta_rule_fwd_h_gluon(
                k=k,
                w=w,
                u=u,
                g=g,
                initial_state=initial_state,
                output_final_state=output_final_state,
                chunk_size=chunk_size,
                save_new_value=save_new_value,
                cu_seqlens=cu_seqlens,
                state_dtype=state_dtype,
            )
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            prepare_chunk_offsets(cu_seqlens, BT),
        )
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    # Generic Triton fallback: the kernel accumulates ``b_h*`` in fp32 and
    # only casts on store. Defaulting to fp32 here preserves precision and
    # matches upstream fla. Callers that knowingly want a narrower buffer
    # (e.g. to save memory) must opt in by passing ``state_dtype`` explicitly,
    # rather than having it silently inferred from ``k.dtype``.
    if state_dtype is None:
        h_dtype = torch.float32
    else:
        h_dtype = state_dtype
    # V-first cache layout, matches the on-disk ssm_states declaration
    # (B, blocks, H, V, K) and SGL main / FLA state_v_first=True.
    h = k.new_empty(B, NT, H, V, K, dtype=h_dtype)
    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=64 if is_amd_cdna3 else (16 if is_amd_cdna4 else 32),
        IS_LOG2=is_amd,
        num_warps=4,
        num_stages=2,
    )
    return h, v_new, final_state


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "STORE_SSM_CACHE": lambda args: args["ssm_states"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "block_map_stride_b", "ssm_state_stride_b"])
def chunk_gated_delta_rule_fwd_kernel_h_o_blockdim64(
    q, k, w, u, g, o, h0, ht, cu_seqlens, prefix_lengths, block_map, ssm_states, scale,
    T, block_map_stride_b: tl.int64, ssm_state_stride_b: tl.int64,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,
    BV: tl.constexpr, SEQ_SIZE_PER_BLOCK: tl.constexpr, USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, STORE_FINAL_STATE: tl.constexpr,
    STORE_SSM_CACHE: tl.constexpr, IS_VARLEN: tl.constexpr, IS_LOG2: tl.constexpr,
    K_FIRST_REGS: tl.constexpr = False, LOAD_SSM_INIT: tl.constexpr = False,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    i_n64 = tl.cast(i_n, tl.int64)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n64).to(tl.int32)
        T = tl.load(cu_seqlens + i_n64 + 1).to(tl.int32) - bos
    else:
        bos = i_n64 * T
    NT = tl.cdiv(T, BT)

    if K_FIRST_REGS:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    else:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)

    i_kh = i_h // (H // Hg)
    q += linear_offset_64(bos, Hg * K) + linear_offset_64(i_kh, K)
    k += linear_offset_64(bos, Hg * K) + linear_offset_64(i_kh, K)
    w += linear_offset_64(bos, H * K) + linear_offset_64(i_h, K)
    u += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    o += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    if USE_G:
        g_base = g + linear_offset_64(bos, H) + tl.cast(i_h, tl.int64)
    if USE_INITIAL_STATE:
        h0 += linear_offset_64(i_nh, K * V)
    if STORE_FINAL_STATE:
        ht += linear_offset_64(i_nh, K * V)
    if STORE_SSM_CACHE or LOAD_SSM_INIT:
        prefix = tl.load(prefix_lengths + i_n64).to(tl.int64)

    o_v = tl.arange(0, BV).to(tl.int64) + tl.cast(i_v, tl.int64) * BV
    m_v = o_v < V
    o_k1 = tl.arange(0, 64).to(tl.int64)
    m_k1 = o_k1 < K
    if K > 64:
        o_k2 = tl.arange(0, 64).to(tl.int64) + 64
        m_k2 = o_k2 < K

    if USE_INITIAL_STATE:
        b_h0_1 = tl.load(h0 + o_v[:, None] * K + o_k1[None, :], mask=m_v[:, None] & m_k1[None, :], other=0).to(tl.float32)
        b_h1 += tl.trans(b_h0_1) if K_FIRST_REGS else b_h0_1
        if K > 64:
            b_h0_2 = tl.load(h0 + o_v[:, None] * K + o_k2[None, :], mask=m_v[:, None] & m_k2[None, :], other=0).to(tl.float32)
            b_h2 += tl.trans(b_h0_2) if K_FIRST_REGS else b_h0_2
    elif LOAD_SSM_INIT:
        if prefix > 0:
            init_block_pos = (prefix - 1) // SEQ_SIZE_PER_BLOCK
            init_block_id = tl.load(block_map + i_n64 * block_map_stride_b + init_block_pos).to(tl.int64)
            tl.device_assert(init_block_id >= 0, "chunk_h_o: unmaterialized linear block_idx < 0 for prefix > 0")
            init_ptr = ssm_states + linear_offset_64(init_block_id, ssm_state_stride_b) + linear_offset_64(i_h, K * V)
            b_init1 = tl.load(init_ptr + o_v[:, None] * K + o_k1[None, :], mask=m_v[:, None] & m_k1[None, :], other=0).to(tl.float32)
            b_h1 += tl.trans(b_init1) if K_FIRST_REGS else b_init1
            if K > 64:
                b_init2 = tl.load(init_ptr + o_v[:, None] * K + o_k2[None, :], mask=m_v[:, None] & m_k2[None, :], other=0).to(tl.float32)
                b_h2 += tl.trans(b_init2) if K_FIRST_REGS else b_init2

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    q_dtype = q.dtype.element_ty
    k_dtype = k.dtype.element_ty
    w_dtype = w.dtype.element_ty
    u_dtype = u.dtype.element_ty
    o_dtype = o.dtype.element_ty

    for i_t in range(NT):
        o_t = tl.arange(0, BT).to(tl.int64) + tl.cast(i_t, tl.int64) * BT
        m_t = o_t < T

        # (a) v_new = u - w @ h^T using pre-chunk state (kept in registers, no HBM store).
        b_w = tl.load(w + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0)
        b_v_pred = tl.dot(b_w, b_h1.to(w_dtype) if K_FIRST_REGS else tl.trans(b_h1.to(w_dtype)))
        if K > 64:
            b_w = tl.load(w + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0)
            b_v_pred += tl.dot(b_w, b_h2.to(w_dtype) if K_FIRST_REGS else tl.trans(b_h2.to(w_dtype)))
        b_v_new = tl.load(u + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0) - b_v_pred

        # (b) Output chunk using pre-chunk h and in-register b_v_new.
        b_q = tl.load(q + o_t[:, None] * (Hg * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0)
        p_k1 = k + o_k1[:, None] + o_t[None, :] * (Hg * K)
        b_k1 = tl.load(p_k1, mask=m_k1[:, None] & m_t[None, :], other=0)
        b_o = tl.dot(b_q, b_h1.to(q_dtype) if K_FIRST_REGS else tl.trans(b_h1.to(q_dtype)))
        b_A = tl.dot(b_q, b_k1)
        if K > 64:
            b_q = tl.load(q + o_t[:, None] * (Hg * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0)
            p_k2 = k + o_k2[:, None] + o_t[None, :] * (Hg * K)
            b_k2 = tl.load(p_k2, mask=m_k2[:, None] & m_t[None, :], other=0)
            b_o += tl.dot(b_q, b_h2.to(q_dtype) if K_FIRST_REGS else tl.trans(b_h2.to(q_dtype)))
            b_A += tl.dot(b_q, b_k2)

        if USE_G:
            b_g = tl.load(g_base + o_t * H, mask=m_t, other=0).to(tl.float32)
            if IS_LOG2:
                b_o, b_A = b_o * exp2(b_g)[:, None], b_A * exp2(b_g[:, None] - b_g[None, :])
            else:
                b_o, b_A = b_o * exp(b_g)[:, None], b_A * safe_exp(b_g[:, None] - b_g[None, :])

        if IS_LOG2:
            o_t32 = i_t * BT + o_i
            m_t32 = o_t32 < T
            b_A = tl.where((o_t32[:, None] >= o_t32[None, :]) & (m_t32[:, None] & m_t32), b_A, 0)
        else:
            b_A = tl.where(m_A, b_A, 0)

        b_v_o = b_v_new.to(u_dtype)
        b_o = b_o * scale + tl.dot(b_A.to(b_v_o.dtype), b_v_o) * scale
        tl.store(o + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o_dtype), mask=m_t[:, None] & m_v[None, :])

        # (c) Decay gate on fp32 b_v_new and recurrent state.
        if USE_G:
            last_idx = min((i_t + 1) * BT, T) - 1
            b_g_last = tl.load(g_base + linear_offset_64(last_idx, H)).to(tl.float32)
            if IS_LOG2:
                b_v_new = b_v_new * tl.where((i_t * BT + o_i) < T, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last_exp = exp2(b_g_last)
            else:
                b_v_new = b_v_new * safe_exp(b_g_last - b_g)[:, None]
                b_g_last_exp = exp(b_g_last)
            b_h1 = b_h1 * b_g_last_exp
            if K > 64:
                b_h2 = b_h2 * b_g_last_exp

        # (d) Update state; under BV=32 V-first registers, reload b_k1/b_k2 to cut spills.
        b_v_decayed = b_v_new.to(k_dtype)
        if K_FIRST_REGS:
            b_h1 += tl.dot(b_k1, b_v_decayed)
            if K > 64:
                b_h2 += tl.dot(b_k2, b_v_decayed)
        else:
            b_h1 += tl.trans(tl.dot(tl.load(p_k1, mask=m_k1[:, None] & m_t[None, :], other=0), b_v_decayed))
            if K > 64:
                b_h2 += tl.trans(tl.dot(tl.load(p_k2, mask=m_k2[:, None] & m_t[None, :], other=0), b_v_decayed))

        # (e) Direct sparse block store matching block.py.
        if STORE_SSM_CACHE:
            is_last_chunk = (i_t + 1) * BT >= T
            if is_last_chunk or ((i_t + 1) * BT) % SEQ_SIZE_PER_BLOCK == 0:
                dest_end = tl.where(is_last_chunk, tl.cast(T, tl.int64), (tl.cast(i_t, tl.int64) + 1) * BT)
                dest_block_pos = (prefix + dest_end - 1) // SEQ_SIZE_PER_BLOCK
                dest_block_id = tl.load(block_map + i_n64 * block_map_stride_b + dest_block_pos).to(tl.int64)
                if dest_block_id > 0:
                    ssm_ptr = ssm_states + linear_offset_64(dest_block_id, ssm_state_stride_b) + linear_offset_64(i_h, K * V)
                    val_s1 = tl.trans(b_h1) if K_FIRST_REGS else b_h1
                    tl.store(ssm_ptr + o_v[:, None] * K + o_k1[None, :], val_s1.to(ssm_states.dtype.element_ty), mask=m_v[:, None] & m_k1[None, :])
                    if K > 64:
                        val_s2 = tl.trans(b_h2) if K_FIRST_REGS else b_h2
                        tl.store(ssm_ptr + o_v[:, None] * K + o_k2[None, :], val_s2.to(ssm_states.dtype.element_ty), mask=m_v[:, None] & m_k2[None, :])

    if STORE_FINAL_STATE:
        val_ht1 = tl.trans(b_h1) if K_FIRST_REGS else b_h1
        tl.store(ht + o_v[:, None] * K + o_k1[None, :], val_ht1.to(ht.dtype.element_ty), mask=m_v[:, None] & m_k1[None, :])
        if K > 64:
            val_ht2 = tl.trans(b_h2) if K_FIRST_REGS else b_h2
            tl.store(ht + o_v[:, None] * K + o_k2[None, :], val_ht2.to(ht.dtype.element_ty), mask=m_v[:, None] & m_k2[None, :])


def _prepare_ssm_cache_args(
    ssm_states: torch.Tensor | None, prefix_lengths: torch.Tensor | None, block_map: torch.Tensor | None,
    seq_size_per_block: int | None, N: int, H: int, V: int, K: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int, int]:
    """Validate and normalize sparse block-cache arguments for fused chunk_h_o."""
    if ssm_states is None:
        return None, None, 0, 0, 1
    if prefix_lengths is None or block_map is None or seq_size_per_block is None:
        raise ValueError("prefix_lengths, block_map and seq_size_per_block are required when ssm_states is provided")
    if seq_size_per_block <= 0:
        raise ValueError(f"seq_size_per_block must be positive, got {seq_size_per_block}")
    if ssm_states.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported ssm_states dtype: {ssm_states.dtype}")
    if ssm_states.ndim != 4 or ssm_states.shape[1:] != (H, V, K):
        raise ValueError(f"expected ssm_states shape (*, {H}, {V}, {K}), got {tuple(ssm_states.shape)}")
    if ssm_states.stride(1) != V * K or ssm_states.stride(2) != K or ssm_states.stride(3) != 1:
        raise ValueError("ssm_states must use contiguous per-head V-first layout [block, H, V, K]")
    if prefix_lengths.shape[0] != N or block_map.shape[0] != N:
        raise ValueError(f"prefix_lengths ({tuple(prefix_lengths.shape)}) and block_map ({tuple(block_map.shape)}) must match batch size N={N}")
    prefix_lengths = prefix_lengths if prefix_lengths.is_contiguous() else prefix_lengths.contiguous()
    block_map = block_map if block_map.stride(-1) == 1 else block_map.contiguous()
    return prefix_lengths, block_map, block_map.stride(0), ssm_states.stride(0), seq_size_per_block


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "STORE_SSM_CACHE": lambda args: args["ssm_states"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "block_map_stride_b", "ssm_state_stride_b"])
def chunk_gated_delta_rule_fwd_kernel_h_vnew_blockdim64(
    k, w, u, g, h_buf, v_new_out, h0, ht, cu_seqlens, chunk_offsets, prefix_lengths, block_map, ssm_states,
    T, block_map_stride_b: tl.int64, ssm_state_stride_b: tl.int64,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    SEQ_SIZE_PER_BLOCK: tl.constexpr, USE_G: tl.constexpr, USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr, STORE_SSM_CACHE: tl.constexpr, IS_VARLEN: tl.constexpr,
    IS_LOG2: tl.constexpr = False, LOAD_SSM_INIT: tl.constexpr = False,
):
    """Recurrent inter-chunk pass: computes v_new, exports per-chunk h_buf, and writes final states."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    i_n64 = tl.cast(i_n, tl.int64)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n64).to(tl.int64)
        T_seq = tl.load(cu_seqlens + i_n64 + 1).to(tl.int64) - bos
        NT = tl.cdiv(T_seq, BT).to(tl.int32)
        boh = tl.load(chunk_offsets + i_n64).to(tl.int64)
    else:
        T_seq = tl.cast(T, tl.int64)
        bos, NT = i_n64 * T_seq, tl.cdiv(T, BT)
        boh = i_n64 * tl.cast(NT, tl.int64)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)

    i_kh = i_h // (H // Hg)
    k += linear_offset_64(bos, Hg * K) + linear_offset_64(i_kh, K)
    w += linear_offset_64(bos, H * K) + linear_offset_64(i_h, K)
    u += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    v_new_out += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    if USE_G:
        g_base = g + linear_offset_64(bos, H) + tl.cast(i_h, tl.int64)
    if STORE_FINAL_STATE:
        ht += linear_offset_64(i_nh, K * V)
    if STORE_SSM_CACHE or LOAD_SSM_INIT:
        prefix = tl.load(prefix_lengths + i_n64).to(tl.int64)

    o_v = tl.arange(0, BV).to(tl.int64) + tl.cast(i_v, tl.int64) * BV
    m_v = o_v < V
    o_k1 = tl.arange(0, 64).to(tl.int64)
    m_k1 = o_k1 < K
    if K > 64:
        o_k2 = tl.arange(0, 64).to(tl.int64) + 64
        m_k2 = o_k2 < K

    if USE_INITIAL_STATE:
        h0_base = h0 + linear_offset_64(i_nh, K * V)
        b_h1 += tl.load(tl.make_block_ptr(h0_base, (K, V), (1, K), (0, i_v * BV), (64, BV), (0, 1)), boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            b_h2 += tl.load(tl.make_block_ptr(h0_base, (K, V), (1, K), (64, i_v * BV), (64, BV), (0, 1)), boundary_check=(0, 1)).to(tl.float32)
    elif LOAD_SSM_INIT:
        if prefix > 0:
            init_block_pos = (prefix - 1) // SEQ_SIZE_PER_BLOCK
            init_block_id = tl.load(block_map + i_n64 * block_map_stride_b + init_block_pos).to(tl.int64)
            tl.device_assert(init_block_id >= 0, "chunk_h_vnew: unmaterialized linear block_idx < 0 for prefix > 0")
            init_base = ssm_states + linear_offset_64(init_block_id, ssm_state_stride_b) + linear_offset_64(i_h, K * V)
            b_h1 += tl.load(tl.make_block_ptr(init_base, (K, V), (1, K), (0, i_v * BV), (64, BV), (0, 1)), boundary_check=(0, 1)).to(tl.float32)
            if K > 64:
                b_h2 += tl.load(tl.make_block_ptr(init_base, (K, V), (1, K), (64, i_v * BV), (64, BV), (0, 1)), boundary_check=(0, 1)).to(tl.float32)

    o_i, o_i32 = tl.arange(0, BT).to(tl.int64), tl.arange(0, BT)
    k_dtype = k.dtype.element_ty
    w_dtype = w.dtype.element_ty
    v_dtype = v_new_out.dtype.element_ty
    h_buf_dtype = h_buf.dtype.element_ty

    for i_t in range(NT):
        i_t64 = tl.cast(i_t, tl.int64)
        o_t = o_i + i_t64 * BT
        m_t = o_t < T_seq

        h_slot = h_buf + linear_offset_64((boh + i_t64) * H + i_h, K * V)
        tl.store(h_slot + o_v[:, None] * K + o_k1[None, :], tl.trans(b_h1).to(h_buf_dtype), mask=m_v[:, None] & m_k1[None, :])
        if K > 64:
            tl.store(h_slot + o_v[:, None] * K + o_k2[None, :], tl.trans(b_h2).to(h_buf_dtype), mask=m_v[:, None] & m_k2[None, :])

        b_v_pred = tl.dot(tl.load(w + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0), b_h1.to(w_dtype))
        if K > 64:
            b_v_pred += tl.dot(tl.load(w + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0), b_h2.to(w_dtype))
        b_v_new = tl.load(u + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0) - b_v_pred
        tl.store(v_new_out + o_t[:, None] * (H * V) + o_v[None, :], b_v_new.to(v_dtype), mask=m_t[:, None] & m_v[None, :])

        if USE_G:
            b_g = tl.load(g_base + o_t * H, mask=m_t, other=0).to(tl.float32)
            last_idx = tl.minimum((i_t64 + 1) * BT, T_seq) - 1
            b_g_last = tl.load(g_base + last_idx * H).to(tl.float32)
            if IS_LOG2:
                b_v_new = b_v_new * tl.where((i_t * BT + o_i32) < tl.cast(T_seq, tl.int32), exp2(b_g_last - b_g), 0)[:, None]
                b_g_last_exp = exp2(b_g_last)
            else:
                b_v_new = b_v_new * safe_exp(b_g_last - b_g)[:, None]
                b_g_last_exp = exp(b_g_last)
            b_h1 = b_h1 * b_g_last_exp
            if K > 64:
                b_h2 = b_h2 * b_g_last_exp

        b_v_decayed = b_v_new.to(k_dtype)
        b_h1 += tl.dot(tl.load(k + o_k1[:, None] + o_t[None, :] * (Hg * K), mask=m_k1[:, None] & m_t[None, :], other=0), b_v_decayed)
        if K > 64:
            b_h2 += tl.dot(tl.load(k + o_k2[:, None] + o_t[None, :] * (Hg * K), mask=m_k2[:, None] & m_t[None, :], other=0), b_v_decayed)

    if STORE_SSM_CACHE and (T_seq > 0):
        dest_block_pos = (prefix + T_seq - 1) // SEQ_SIZE_PER_BLOCK
        dest_block_id = tl.load(block_map + i_n64 * block_map_stride_b + dest_block_pos).to(tl.int64)
        if dest_block_id > 0:
            ssm_ptr = ssm_states + linear_offset_64(dest_block_id, ssm_state_stride_b) + linear_offset_64(i_h, K * V)
            tl.store(ssm_ptr + o_v[:, None] * K + o_k1[None, :], tl.trans(b_h1).to(ssm_states.dtype.element_ty), mask=m_v[:, None] & m_k1[None, :])
            if K > 64:
                tl.store(ssm_ptr + o_v[:, None] * K + o_k2[None, :], tl.trans(b_h2).to(ssm_states.dtype.element_ty), mask=m_v[:, None] & m_k2[None, :])

    if STORE_FINAL_STATE:
        tl.store(ht + o_v[:, None] * K + o_k1[None, :], tl.trans(b_h1).to(ht.dtype.element_ty), mask=m_v[:, None] & m_k1[None, :])
        if K > 64:
            tl.store(ht + o_v[:, None] * K + o_k2[None, :], tl.trans(b_h2).to(ht.dtype.element_ty), mask=m_v[:, None] & m_k2[None, :])


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "STORE_SSM_FROM_H": lambda args: args["ssm_states"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "block_map_stride_b", "ssm_state_stride_b"])
def chunk_gated_delta_rule_fwd_kernel_o_vnew(
    q, k, v_new, h_buf, g, o, cu_seqlens, chunk_indices, prefix_lengths, block_map, ssm_states, scale,
    T, block_map_stride_b: tl.int64, ssm_state_stride_b: tl.int64,
    H: tl.constexpr, Hg: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, SEQ_SIZE_PER_BLOCK: tl.constexpr,
    USE_G: tl.constexpr, STORE_SSM_FROM_H: tl.constexpr, IS_VARLEN: tl.constexpr, IS_LOG2: tl.constexpr = False,
):
    """Chunk-parallel output pass consuming pre-chunk h_buf and v_new, plus intermediate SSM block stores."""
    i_v, i_t_g, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_t_g64 = tl.cast(i_t_g, tl.int64)
    if IS_VARLEN:
        i_n64 = tl.load(chunk_indices + i_t_g64 * 2).to(tl.int64)
        i_t64 = tl.load(chunk_indices + i_t_g64 * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n64).to(tl.int64)
        T_seq = tl.load(cu_seqlens + i_n64 + 1).to(tl.int64) - bos
        i_h, boh_t = tl.cast(i_bh % H, tl.int64), i_t_g64
    else:
        i_n64, i_h, i_t64 = tl.cast(i_bh // H, tl.int64), tl.cast(i_bh % H, tl.int64), i_t_g64
        T_seq = tl.cast(T, tl.int64)
        bos, boh_t = i_n64 * T_seq, i_n64 * tl.cast(tl.num_programs(1), tl.int64) + i_t64

    i_kh = i_h // (H // Hg)
    q += linear_offset_64(bos, Hg * K) + linear_offset_64(i_kh, K)
    k += linear_offset_64(bos, Hg * K) + linear_offset_64(i_kh, K)
    v_new += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    o += linear_offset_64(bos, H * V) + linear_offset_64(i_h, V)
    h_ptr = h_buf + linear_offset_64(boh_t * H + i_h, K * V)
    if USE_G:
        g += linear_offset_64(bos, H) + i_h

    if STORE_SSM_FROM_H:
        need_ssm_store, ssm_ptr = False, ssm_states
        if (i_t64 > 0) and ((i_t64 * BT) % SEQ_SIZE_PER_BLOCK == 0):
            prefix = tl.load(prefix_lengths + i_n64).to(tl.int64)
            prev_pos_s = (prefix + i_t64 * BT - 1) // SEQ_SIZE_PER_BLOCK
            last_dest_pos_s = (prefix + T_seq - 1) // SEQ_SIZE_PER_BLOCK
            if prev_pos_s < last_dest_pos_s:
                dest_block_id = tl.load(block_map + i_n64 * block_map_stride_b + prev_pos_s).to(tl.int64)
                if dest_block_id > 0:
                    need_ssm_store = True
                    ssm_ptr = ssm_states + linear_offset_64(dest_block_id, ssm_state_stride_b) + linear_offset_64(i_h, K * V)

    o_i = tl.arange(0, BT).to(tl.int64)
    o_t = i_t64 * BT + o_i
    m_t = o_t < T_seq
    o_v = tl.arange(0, BV).to(tl.int64) + tl.cast(i_v, tl.int64) * BV
    m_v = o_v < V
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for k_off in range(0, K, BK):
        o_k = tl.arange(0, BK).to(tl.int64) + k_off
        m_k = o_k < K
        b_q = tl.load(q + o_t[:, None] * (Hg * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0)
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (Hg * K), mask=m_k[:, None] & m_t[None, :], other=0)
        b_h = tl.load(tl.make_block_ptr(h_ptr, (K, V), (1, K), (k_off, i_v * BV), (BK, BV), (0, 1)), boundary_check=(0, 1))
        if STORE_SSM_FROM_H and need_ssm_store:
            tl.store(tl.make_block_ptr(ssm_ptr, (K, V), (1, K), (k_off, i_v * BV), (BK, BV), (0, 1)), b_h.to(ssm_states.dtype.element_ty), boundary_check=(0, 1))
        b_o += tl.dot(b_q, b_h.to(b_q.dtype))
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        b_g = tl.load(g + o_t * H, mask=m_t, other=0).to(tl.float32)
        if IS_LOG2:
            b_o, b_A = b_o * exp2(b_g)[:, None], b_A * exp2(b_g[:, None] - b_g[None, :])
        else:
            b_o, b_A = b_o * exp(b_g)[:, None], b_A * safe_exp(b_g[:, None] - b_g[None, :])
    if IS_LOG2:
        o_t32 = tl.cast(i_t64, tl.int32) * BT + tl.arange(0, BT)
        m_t32 = o_t32 < tl.cast(T_seq, tl.int32)
        b_A = tl.where((o_t32[:, None] >= o_t32[None, :]) & (m_t32[:, None] & m_t32), b_A, 0)
    else:
        o_r = tl.arange(0, BT)
        b_A = tl.where(o_r[:, None] >= o_r[None, :], b_A, 0)

    b_v = tl.load(v_new + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0)
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(o + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


_SM_COUNT_CACHE, _SM90_CACHE = {}, {}
_ORIG_GET_MULTIPROCESSOR_COUNT, _ORIG_GET_DEVICE_CAPABILITY = get_multiprocessor_count, torch.cuda.get_device_capability


def _get_cached_sm_count(dev_idx: int) -> int:
    fn = get_multiprocessor_count
    if fn is not _ORIG_GET_MULTIPROCESSOR_COUNT:
        return fn(dev_idx)
    return _SM_COUNT_CACHE.setdefault(dev_idx, fn(dev_idx)) if dev_idx not in _SM_COUNT_CACHE else _SM_COUNT_CACHE[dev_idx]


def _is_sm90_device(dev_idx: int) -> bool:
    if is_amd:
        return False
    cap_fn = torch.cuda.get_device_capability
    if cap_fn is not _ORIG_GET_DEVICE_CAPABILITY:
        return cap_fn(dev_idx) == (9, 0)
    if dev_idx not in _SM90_CACHE:
        try:
            _SM90_CACHE[dev_idx] = cap_fn(dev_idx) == (9, 0)
        except Exception:
            _SM90_CACHE[dev_idx] = False
    return _SM90_CACHE[dev_idx]


def _select_cuda_h_o_plan(N: int, T: int, NT: int, H: int, V: int, K: int, BT: int, dev_idx: int, is_log2: bool) -> tuple[bool, int, bool]:
    if is_amd or is_log2:
        return False, 32, False
    num_sms = _get_cached_sm_count(dev_idx)
    grid_bv32, grid_bv16 = triton.cdiv(V, 32) * N * H, triton.cdiv(V, 16) * N * H
    low_sm_wave = num_sms > 0 and grid_bv32 < 2 * num_sms
    if low_sm_wave and grid_bv16 < 3 * num_sms and BT == 64 and 64 < K <= 128 and 64 < V <= 128 and NT > 0 and T >= 512 * max(N, 1):
        bv = 32 if (_is_sm90_device(dev_idx) and num_sms <= 132 and grid_bv32 >= num_sms) else 16
        return True, bv, True
    return (False, 16, True) if low_sm_wave else (False, 32, False)


def _select_split_intra_warps(dev_idx: int, BK_o: int, BV_o: int) -> tuple[int, int]:
    return (4, 4) if _is_sm90_device(dev_idx) else (2, 8 if (BK_o >= 128 and BV_o >= 64) else 4)


def _ptr_aligned(*tensors: torch.Tensor | None) -> bool:
    acc = 0
    for t in tensors:
        if t is not None:
            acc |= t.data_ptr()
    return (acc & 15) == 0


def chunk_gated_delta_rule_fwd_h_o_cache(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, u: torch.Tensor, g: torch.Tensor | None = None,
    scale: float | None = None, initial_state: torch.Tensor | None = None, output_final_state: bool = False,
    chunk_size: int = 64, cu_seqlens: torch.LongTensor | None = None, prefix_lengths: torch.Tensor | None = None,
    block_map: torch.Tensor | None = None, ssm_states: torch.Tensor | None = None, seq_size_per_block: int | None = None,
    is_log2: bool = False, load_ssm_init: bool = False, chunk_indices: torch.Tensor | None = None, chunk_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused chunk_h + chunk_o + sparse ssm_states cache store without materializing h/v_new."""
    B, T, Hg, K = q.shape
    H, V, BT = u.shape[-2], u.shape[-1], chunk_size
    assert BT == 64 and K <= 128 and H % Hg == 0, f"unsupported h_o_cache shape BT={BT} K={K} H={H} Hg={Hg}"
    N, scale = (B if cu_seqlens is None else len(cu_seqlens) - 1), (K**-0.5 if scale is None else scale)
    prefix_lengths, block_map, block_map_stride_b, ssm_state_stride_b, seq_block_const = _prepare_ssm_cache_args(
        ssm_states=ssm_states, prefix_lengths=prefix_lengths, block_map=block_map, seq_size_per_block=seq_size_per_block, N=N, H=H, V=V, K=K,
    )
    o, final_state = torch.empty_like(u), (k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None)
    if T == 0 or N == 0:
        if final_state is not None:
            final_state.copy_(initial_state.to(torch.float32)) if initial_state is not None else final_state.zero_()
        return o, final_state

    if initial_state is not None and not initial_state.is_contiguous():
        initial_state = initial_state.contiguous()
    is_varlen = cu_seqlens is not None
    if is_varlen:
        cu_seqlens = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
        if chunk_indices is not None and not chunk_indices.is_contiguous(): chunk_indices = chunk_indices.contiguous()
        if chunk_offsets is not None and not chunk_offsets.is_contiguous(): chunk_offsets = chunk_offsets.contiguous()

    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    NT_plan = chunk_indices.shape[0] if (is_varlen and chunk_indices is not None) else triton.cdiv(T, BT)
    use_split_intra, bv, k_first_regs = _select_cuda_h_o_plan(N=N, T=T, NT=NT_plan, H=H, V=V, K=K, BT=BT, dev_idx=dev_idx, is_log2=is_log2)
    use_g, use_init, store_final, store_ssm = g is not None, initial_state is not None, final_state is not None, ssm_states is not None
    load_ssm_init_eff = bool(load_ssm_init and not use_init and store_ssm)
    g_dt, init_dt, fin_dt, ssm_dt = (t.dtype if t is not None else None for t in (g, initial_state, final_state, ssm_states))
    pl_dt, bm_dt = (t.dtype if t is not None else None for t in (prefix_lengths, block_map))
    if not is_amd:
        stream, cu_dt = torch.cuda.current_stream(dev_idx).cuda_stream, (cu_seqlens.dtype if is_varlen else None)

    if use_split_intra:
        BK_o, BV_o = min(128, max(64, triton.next_power_of_2(K))), min(64, max(16, triton.next_power_of_2(V)))
        h1_warps, o_warps = _select_split_intra_warps(dev_idx, BK_o, BV_o)
        if is_varlen:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if chunk_indices is None else chunk_indices
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT) if chunk_offsets is None else chunk_offsets
            NT = chunk_indices.shape[0]
        else:
            chunk_indices, chunk_offsets, NT = None, None, triton.cdiv(T, BT)
        v_new, h_buf = torch.empty_like(u), k.new_empty(B * NT, H, V, K, dtype=torch.float32 if (ssm_states is not None and ssm_states.dtype == torch.float32) else q.dtype)
        if not is_amd:
            co_dt, ci_dt = (chunk_offsets.dtype if chunk_offsets is not None else None), (chunk_indices.dtype if chunk_indices is not None else None)
            hv_aligned = _ptr_aligned(k, w, u, h_buf, v_new, g, initial_state, final_state, cu_seqlens, chunk_offsets, ssm_states, prefix_lengths, block_map)
            fast_launch_triton_kernel(
                chunk_gated_delta_rule_fwd_kernel_h_vnew_blockdim64,
                ("fwd_h_vnew_64", dev_idx, k.dtype, w.dtype, u.dtype, g_dt, h_buf.dtype, v_new.dtype, init_dt, fin_dt, ssm_dt, cu_dt, co_dt, pl_dt, bm_dt, H, Hg, K, V, bv, seq_block_const, use_g, use_init, store_final, store_ssm, is_varlen, is_log2, load_ssm_init_eff, hv_aligned, h1_warps),
                triton.cdiv(V, bv), N * H, 1, stream,
                (k, w, u, g, h_buf, v_new, initial_state, final_state, cu_seqlens, chunk_offsets, prefix_lengths, block_map, ssm_states, T, block_map_stride_b, ssm_state_stride_b, H, Hg, K, V, BT, bv, seq_block_const, use_g, use_init, store_final, store_ssm, is_varlen, is_log2, load_ssm_init_eff),
                num_warps=h1_warps, num_stages=3,
            )
            if NT > 0:
                ov_aligned = _ptr_aligned(q, k, v_new, h_buf, o, g, cu_seqlens, chunk_indices, ssm_states, prefix_lengths, block_map)
                fast_launch_triton_kernel(
                    chunk_gated_delta_rule_fwd_kernel_o_vnew,
                    ("fwd_o_vnew", dev_idx, q.dtype, k.dtype, v_new.dtype, h_buf.dtype, g_dt, o.dtype, cu_dt, ci_dt, pl_dt, bm_dt, ssm_dt, H, Hg, K, V, BK_o, BV_o, scale, seq_block_const, use_g, store_ssm, is_varlen, is_log2, ov_aligned, o_warps),
                    triton.cdiv(V, BV_o), NT, B * H, stream,
                    (q, k, v_new, h_buf, g, o, cu_seqlens, chunk_indices, prefix_lengths, block_map, ssm_states, scale, T, block_map_stride_b, ssm_state_stride_b, H, Hg, K, V, BT, BK_o, BV_o, seq_block_const, use_g, store_ssm, is_varlen, is_log2),
                    num_warps=o_warps, num_stages=2,
                )
        else:
            chunk_gated_delta_rule_fwd_kernel_h_vnew_blockdim64[(triton.cdiv(V, bv), N * H)](
                k=k, w=w, u=u, g=g, h_buf=h_buf, v_new_out=v_new, h0=initial_state, ht=final_state, cu_seqlens=cu_seqlens, chunk_offsets=chunk_offsets,
                prefix_lengths=prefix_lengths, block_map=block_map, ssm_states=ssm_states, T=T, block_map_stride_b=block_map_stride_b,
                ssm_state_stride_b=ssm_state_stride_b, H=H, Hg=Hg, K=K, V=V, BT=BT, BV=bv, SEQ_SIZE_PER_BLOCK=seq_block_const, IS_LOG2=is_log2, LOAD_SSM_INIT=load_ssm_init_eff, num_warps=h1_warps, num_stages=3,
            )
            if NT > 0:
                chunk_gated_delta_rule_fwd_kernel_o_vnew[(triton.cdiv(V, BV_o), NT, B * H)](
                    q=q, k=k, v_new=v_new, h_buf=h_buf, g=g, o=o, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, prefix_lengths=prefix_lengths, block_map=block_map, ssm_states=ssm_states,
                    scale=scale, T=T, block_map_stride_b=block_map_stride_b, ssm_state_stride_b=ssm_state_stride_b, H=H, Hg=Hg, K=K, V=V, BT=BT, BK=BK_o, BV=BV_o, SEQ_SIZE_PER_BLOCK=seq_block_const, IS_LOG2=is_log2, num_warps=o_warps, num_stages=2,
                )
        return o, final_state

    if not is_amd:
        ho_aligned = _ptr_aligned(q, k, w, u, o, g, initial_state, final_state, cu_seqlens, ssm_states, prefix_lengths, block_map)
        fast_launch_triton_kernel(
            chunk_gated_delta_rule_fwd_kernel_h_o_blockdim64,
            ("fwd_h_o_64", dev_idx, q.dtype, k.dtype, w.dtype, u.dtype, g_dt, o.dtype, init_dt, fin_dt, ssm_dt, cu_dt, pl_dt, bm_dt, H, Hg, K, V, bv, scale, seq_block_const, use_g, use_init, store_final, store_ssm, is_varlen, is_log2, k_first_regs, load_ssm_init_eff, ho_aligned),
            triton.cdiv(V, bv), N * H, 1, stream,
            (q, k, w, u, g, o, initial_state, final_state, cu_seqlens, prefix_lengths, block_map, ssm_states, scale, T, block_map_stride_b, ssm_state_stride_b, H, Hg, K, V, BT, bv, seq_block_const, use_g, use_init, store_final, store_ssm, is_varlen, is_log2, k_first_regs, load_ssm_init_eff),
            num_warps=2, num_stages=2,
        )
    else:
        chunk_gated_delta_rule_fwd_kernel_h_o_blockdim64[(triton.cdiv(V, bv), N * H)](
            q=q, k=k, w=w, u=u, g=g, o=o, h0=initial_state, ht=final_state, cu_seqlens=cu_seqlens, prefix_lengths=prefix_lengths,
            block_map=block_map, ssm_states=ssm_states, scale=scale, T=T, block_map_stride_b=block_map_stride_b, ssm_state_stride_b=ssm_state_stride_b,
            H=H, Hg=Hg, K=K, V=V, BT=BT, BV=bv, SEQ_SIZE_PER_BLOCK=seq_block_const, IS_LOG2=is_log2, K_FIRST_REGS=k_first_regs, LOAD_SSM_INIT=load_ssm_init_eff, num_warps=2, num_stages=2,
        )
    return o, final_state
