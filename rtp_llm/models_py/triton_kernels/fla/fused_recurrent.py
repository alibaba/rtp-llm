# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
from typing import Optional

import torch
import triton
import triton.language as tl
from rtp_llm.models_py.triton_kernels.fla.index import fast_launch_triton_kernel
from rtp_llm.models_py.triton_kernels.fla.op import exp

_DEVICE_ARCH_CACHE: dict[int, tuple[int, int]] = {}


def _get_cuda_arch_and_sms(device: torch.device, dev_idx: Optional[int] = None) -> tuple[int, int]:
    if device.type != "cuda":
        return (0, 0)
    if dev_idx is None:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEVICE_ARCH_CACHE[dev_idx] if dev_idx in _DEVICE_ARCH_CACHE else None
    if cached is None:
        props = torch.cuda.get_device_properties(dev_idx)
        cached = _DEVICE_ARCH_CACHE[dev_idx] = (props.major, props.multi_processor_count)
    return cached


def _select_cuda_decode_config(
    N: int, T: int, HV: int, V: int, state_elem_bytes: int,
    cu_seqlens: Optional[torch.Tensor], device: torch.device, dev_idx: Optional[int] = None,
) -> tuple[int, int, int, Optional[int], int]:
    """Select (BV, num_warps, num_stages, maxnreg, STATIC_T) for CUDA decode/verify."""
    major, sm_count = _get_cuda_arch_and_sms(device, dev_idx)
    if major < 10 or cu_seqlens is not None or sm_count <= 0:
        bv = 16 if (cu_seqlens is None and T > 1 and state_elem_bytes >= 4 and 180 <= N * HV <= 208) else (8 if state_elem_bytes >= 4 else 16)
        return bv, 1, 2, None, (1 if (cu_seqlens is None and T == 1) else 0)
    cta_heads, ctas_8, ctas_16 = N * HV, N * HV * ((V + 7) // 8), N * HV * ((V + 15) // 16)
    static_unroll = T if 1 <= T <= 16 else 0
    if T == 1:
        if state_elem_bytes >= 4:
            sm32, sm25 = 32 * sm_count, 25 * sm_count
            if N >= 2 and (ctas_8 + sm32 - 1) // sm32 < (ctas_8 + sm25 - 1) // sm25:
                return 8, 1, 2, 64, 1
            return 8, 1, 2, (80 if N == 1 else None), 1
        return 16, 1, 2, None, 1
    if cta_heads <= sm_count // 2:
        return 4, 1, 2, None, static_unroll
    if state_elem_bytes >= 4:
        return 8, 1, 2, None, 0
    if cta_heads <= (sm_count * 2) // 3:
        return 8, 1, 2, None, 0
    sm12, sm16 = 12 * sm_count, 16 * sm_count
    return (16, 1, 2, 128, 0) if (ctas_16 + sm16 - 1) // sm16 < (ctas_16 + sm12 - 1) // sm12 else (16, 1, 2, None, 0)


@triton.jit
def cal_block_idx(x, seq_size_per_block):
    return (x - 1) // seq_size_per_block


@triton.jit
def _zero_sequence_output(
    o, i_k, all_tokens, bos, i_hv, o_v, T, HV: tl.constexpr, V: tl.constexpr,
    IS_V_DIVISIBLE: tl.constexpr, STATIC_T: tl.constexpr,
):
    p_zero_base = o + ((tl.cast(i_k, tl.int64) * all_tokens + bos) * HV + i_hv) * V + o_v
    if STATIC_T > 0:
        for i_t in tl.static_range(STATIC_T):
            p_zero = p_zero_base + tl.cast(i_t, tl.int64) * (HV * V)
            if IS_V_DIVISIBLE:
                tl.store(p_zero, 0.0)
            else:
                tl.store(p_zero, 0.0, mask=o_v < V)
    else:
        for i_t in range(0, T):
            p_zero = p_zero_base + tl.cast(i_t, tl.int64) * (HV * V)
            if IS_V_DIVISIBLE:
                tl.store(p_zero, 0.0)
            else:
                tl.store(p_zero, 0.0, mask=o_v < V)


@triton.jit
def _load_state_tile(
    ptr_base, i_v, i_k, BV: tl.constexpr, BK: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr, IS_V_DIVISIBLE: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr, USE_BLOCK_PTR: tl.constexpr = True,
):
    if USE_BLOCK_PTR:
        p = tl.make_block_ptr(base=ptr_base, shape=(V, K), strides=(K, 1), offsets=(i_v * BV, i_k * BK), block_shape=(BV, BK), order=(1, 0))
        if IS_K_DIVISIBLE and IS_V_DIVISIBLE:
            if USE_EVICT_FIRST:
                return tl.load(p, eviction_policy="evict_first").to(tl.float32)
            return tl.load(p).to(tl.float32)
        if USE_EVICT_FIRST:
            return tl.load(p, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
        return tl.load(p, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
    o_v, o_k = i_v * BV + tl.arange(0, BV), i_k * BK + tl.arange(0, BK)
    p = ptr_base + o_v[:, None] * K + o_k[None, :]
    if IS_K_DIVISIBLE and IS_V_DIVISIBLE:
        if USE_EVICT_FIRST:
            return tl.load(p, eviction_policy="evict_first").to(tl.float32)
        return tl.load(p).to(tl.float32)
    mask = (o_v < V)[:, None] & (o_k < K)[None, :]
    if USE_EVICT_FIRST:
        return tl.load(p, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    return tl.load(p, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _store_state_tile(
    ptr_base, b_h, i_v, i_k, BV: tl.constexpr, BK: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr, IS_V_DIVISIBLE: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr, USE_BLOCK_PTR: tl.constexpr = True,
):
    val = b_h.to(ptr_base.dtype.element_ty)
    if USE_BLOCK_PTR:
        p = tl.make_block_ptr(base=ptr_base, shape=(V, K), strides=(K, 1), offsets=(i_v * BV, i_k * BK), block_shape=(BV, BK), order=(1, 0))
        if IS_K_DIVISIBLE and IS_V_DIVISIBLE:
            if USE_EVICT_FIRST:
                tl.store(p, val, eviction_policy="evict_first")
            else:
                tl.store(p, val)
        elif USE_EVICT_FIRST:
            tl.store(p, val, boundary_check=(0, 1), eviction_policy="evict_first")
        else:
            tl.store(p, val, boundary_check=(0, 1))
    else:
        o_v, o_k = i_v * BV + tl.arange(0, BV), i_k * BK + tl.arange(0, BK)
        p = ptr_base + o_v[:, None] * K + o_k[None, :]
        if IS_K_DIVISIBLE and IS_V_DIVISIBLE:
            if USE_EVICT_FIRST:
                tl.store(p, val, eviction_policy="evict_first")
            else:
                tl.store(p, val)
        else:
            mask = (o_v < V)[:, None] & (o_k < K)[None, :]
            if USE_EVICT_FIRST:
                tl.store(p, val, mask=mask, eviction_policy="evict_first")
            else:
                tl.store(p, val, mask=mask)


@triton.jit
def _fused_recurrent_step(
    b_h, p_q, p_k, p_v, p_o, p_g, p_beta, p_a, p_b, ht_base, bm_write_ptr, step0_write_id, ht_non_cb_ptr,
    i_v, i_k, mask_k, mask_v, dt_bias_f32, neg_exp_a_log, scale, stride_final_state_token: tl.constexpr,
    V: tl.constexpr, K: tl.constexpr, BV: tl.constexpr, BK: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr, IS_V_DIVISIBLE: tl.constexpr, FUSED_GATING: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr, USE_QK_L2NORM_IN_KERNEL: tl.constexpr, STORE_CB_STATE: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr, CAST_BETA_TO_B_DTYPE: tl.constexpr, IS_STEP0: tl.constexpr,
    gating_beta: tl.constexpr, gating_threshold: tl.constexpr, USE_BLOCK_PTR: tl.constexpr = True,
):
    if STORE_CB_STATE:
        write_block_id = step0_write_id if IS_STEP0 else tl.load(bm_write_ptr).to(tl.int64)
    else:
        write_block_id = tl.cast(0, tl.int64)
    if FUSED_GATING:
        b_a, b_b_raw = tl.load(p_a).to(tl.float32), tl.load(p_b)
    else:
        b_g = tl.load(p_g).to(tl.float32)
        if IS_BETA_HEADWISE and not IS_V_DIVISIBLE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
    if IS_K_DIVISIBLE:
        b_k, b_q = tl.load(p_k).to(tl.float32), tl.load(p_q).to(tl.float32)
    else:
        b_k, b_q = tl.load(p_k, mask=mask_k, other=0).to(tl.float32), tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
    if IS_V_DIVISIBLE:
        b_v = tl.load(p_v).to(tl.float32)
    else:
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
    if FUSED_GATING:
        b_x = b_a + dt_bias_f32
        b_gx = gating_beta * b_x
        b_softplus = tl.where(b_gx <= gating_threshold, (1.0 / gating_beta) * tl.log(1.0 + tl.exp(b_gx)), b_x)
        b_g = neg_exp_a_log * b_softplus
        b_beta_f32 = tl.sigmoid(b_b_raw.to(tl.float32))
        b_beta = b_beta_f32.to(b_b_raw.dtype).to(tl.float32) if CAST_BETA_TO_B_DTYPE else b_beta_f32

    b_h *= exp(b_g)
    if USE_QK_L2NORM_IN_KERNEL:
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * (scale * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
    else:
        b_q = b_q * scale
    b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * b_beta
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    if IS_V_DIVISIBLE:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty))
    else:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
    if STORE_CB_STATE:
        if write_block_id > 0:
            _store_state_tile(ht_base + write_block_id * stride_final_state_token, b_h, i_v, i_k, BV, BK, V, K, IS_K_DIVISIBLE, IS_V_DIVISIBLE, USE_EVICT_FIRST, USE_BLOCK_PTR)
    else:
        _store_state_tile(ht_non_cb_ptr, b_h, i_v, i_k, BV, BK, V, K, IS_K_DIVISIBLE, IS_V_DIVISIBLE, USE_EVICT_FIRST, USE_BLOCK_PTR)
    return b_h


_FUSED_RECURRENT_HEURISTICS = {
    "USE_INITIAL_STATE": lambda args: ("h0" in args and args["h0"] is not None),
    "IS_VARLEN": lambda args: ("cu_seqlens" in args and args["cu_seqlens"] is not None),
    "IS_CONTINUOUS_BATCHING": lambda args: (
        "block_map" in args and args["block_map"] is not None
    ),
    "FUSED_GATING": lambda args: ("A_log" in args and args["A_log"] is not None),
}


@triton.heuristics(_FUSED_RECURRENT_HEURISTICS)
@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q, k, v, g, beta, o, h0, ht, cu_seqlens, block_map, sequence_lengths, block_map_stride_b: tl.int64,
    scale, N, T, B: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
    stride_qb: tl.constexpr, stride_qs: tl.constexpr, stride_qh: tl.constexpr,
    stride_kb: tl.constexpr, stride_ks: tl.constexpr, stride_kh: tl.constexpr,
    stride_vb: tl.constexpr, stride_vs: tl.constexpr, stride_vh: tl.constexpr,
    stride_init_state_token: tl.constexpr, stride_final_state_token: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr, INPLACE_FINAL_STATE: tl.constexpr, IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr, IS_VARLEN: tl.constexpr, IS_CONTINUOUS_BATCHING: tl.constexpr,
    SEQ_SIZE_PER_BLOCK: tl.constexpr, IS_K_DIVISIBLE: tl.constexpr = False, IS_V_DIVISIBLE: tl.constexpr = False,
    USE_EVICT_FIRST: tl.constexpr = False, A_log=None, a=None, b=None, dt_bias=None,
    stride_a_b: tl.int64 = 0, stride_a_t: tl.int64 = 0, stride_b_b: tl.int64 = 0, stride_b_t: tl.int64 = 0,
    gating_beta: tl.constexpr = 1.0, gating_threshold: tl.constexpr = 20.0,
    FUSED_GATING: tl.constexpr = False, CAST_BETA_TO_B_DTYPE: tl.constexpr = False,
    STATIC_T: tl.constexpr = 0, USE_BLOCK_PTR: tl.constexpr = True,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h, i_n64 = i_hv // (HV // H), tl.cast(i_n, tl.int64)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all, T = tl.cast(T, tl.int64), eos - bos
    else:
        t64 = tl.cast(STATIC_T, tl.int64) if STATIC_T > 0 else tl.cast(T, tl.int64)
        bos, all = i_n64 * t64, tl.cast(B, tl.int64) * t64

    o_v = i_v * BV + tl.arange(0, BV)
    if IS_CONTINUOUS_BATCHING:
        sequence_length = tl.load(sequence_lengths + i_n).to(tl.int64)
        block_map_row = block_map + i_n64 * block_map_stride_b
        if sequence_length <= 0:
            _zero_sequence_output(o, i_k, all, bos, i_hv, o_v, T, HV, V, IS_V_DIVISIBLE, STATIC_T)
            return
    else:
        sequence_length, block_map_row = tl.cast(0, tl.int64), block_map
    if STATIC_T == 0 and T <= 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    q_base_off = bos * stride_qs if IS_VARLEN else i_n64 * stride_qb
    k_base_off = bos * stride_ks if IS_VARLEN else i_n64 * stride_kb
    v_base_off = bos * stride_vs if IS_VARLEN else i_n64 * stride_vb
    p_q_base = q + q_base_off + i_h * stride_qh + o_k
    p_k_base = k + k_base_off + i_h * stride_kh + o_k
    p_v_base = v + v_base_off + i_hv * stride_vh + o_v
    if not FUSED_GATING:
        p_beta_base = beta + ((bos * HV + i_hv) * V + o_v if IS_BETA_HEADWISE else bos * HV + i_hv)
        p_g_base, p_a_base, p_b_base = g + bos * HV + i_hv, a, b
    else:
        p_beta_base, p_g_base = beta, g
        p_a_base = a + (bos * stride_a_t if IS_VARLEN else i_n64 * stride_a_b) + i_hv
        p_b_base = b + (bos * stride_b_t if IS_VARLEN else i_n64 * stride_b_b) + i_hv
    p_o_base = o + ((tl.cast(i_k, tl.int64) * all + bos) * HV + i_hv) * V + o_v

    mask_k, mask_v, hv_base = o_k < K, o_v < V, tl.cast(i_hv, tl.int64) * (K * V)
    store_cb_state: tl.constexpr = INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING
    base_write_offset = cal_block_idx(sequence_length, SEQ_SIZE_PER_BLOCK) if IS_CONTINUOUS_BATCHING else tl.cast(0, tl.int64)
    bm_write_base = (block_map_row + base_write_offset) if IS_CONTINUOUS_BATCHING else block_map

    step0_write_id, b_h = tl.cast(0, tl.int64), tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            has_init_cb_state = sequence_length >= 2
            load_block_offset = cal_block_idx(sequence_length - 1, SEQ_SIZE_PER_BLOCK) if has_init_cb_state else base_write_offset
            read_block_id = tl.load(block_map_row + load_block_offset if has_init_cb_state else bm_write_base).to(tl.int64)
            if read_block_id <= 0:
                _zero_sequence_output(o, i_k, all, bos, i_hv, o_v, T, HV, V, IS_V_DIVISIBLE, STATIC_T)
                return
            if INPLACE_FINAL_STATE:
                step0_write_id = tl.load(bm_write_base).to(tl.int64) if (has_init_cb_state and load_block_offset != base_write_offset) else read_block_id
            if has_init_cb_state:
                b_h += _load_state_tile(h0 + read_block_id * stride_init_state_token + hv_base, i_v, i_k, BV, BK, V, K, IS_K_DIVISIBLE, IS_V_DIVISIBLE, USE_EVICT_FIRST, USE_BLOCK_PTR)
        else:
            b_h += _load_state_tile(h0 + bos * HV * K * V + hv_base, i_v, i_k, BV, BK, V, K, IS_K_DIVISIBLE, IS_V_DIVISIBLE, USE_EVICT_FIRST, USE_BLOCK_PTR)
    elif store_cb_state:
        step0_write_id = tl.load(bm_write_base).to(tl.int64)

    dt_bias_f32 = tl.load(dt_bias + i_hv).to(tl.float32) if FUSED_GATING else 0.0
    neg_exp_a_log = -tl.exp(tl.load(A_log + i_hv).to(tl.float32)) if FUSED_GATING else 0.0
    ht_base = ht + hv_base
    stride_beta_t: tl.constexpr = HV * (V if IS_BETA_HEADWISE else 1)

    b_h = _fused_recurrent_step(
        b_h, p_q_base, p_k_base, p_v_base, p_o_base, p_g_base, p_beta_base, p_a_base, p_b_base,
        ht_base, bm_write_base, step0_write_id, ht_base + bos * stride_final_state_token,
        i_v, i_k, mask_k, mask_v, dt_bias_f32, neg_exp_a_log, scale, stride_final_state_token,
        V, K, BV, BK, IS_K_DIVISIBLE, IS_V_DIVISIBLE, FUSED_GATING, IS_BETA_HEADWISE,
        USE_QK_L2NORM_IN_KERNEL, store_cb_state, USE_EVICT_FIRST, CAST_BETA_TO_B_DTYPE, True,
        gating_beta, gating_threshold, USE_BLOCK_PTR,
    )
    if STATIC_T > 1:
        for i_t_m1 in tl.static_range(STATIC_T - 1):
            i_t64 = tl.cast(i_t_m1 + 1, tl.int64)
            p_g = p_g_base if FUSED_GATING else (p_g_base + i_t64 * HV)
            p_beta = p_beta_base if FUSED_GATING else (p_beta_base + i_t64 * stride_beta_t)
            p_a = (p_a_base + i_t64 * stride_a_t) if FUSED_GATING else p_a_base
            p_b = (p_b_base + i_t64 * stride_b_t) if FUSED_GATING else p_b_base
            bm_write_ptr = (bm_write_base + (i_t_m1 + 1)) if store_cb_state else bm_write_base
            ht_non_cb_ptr = (ht_base + (bos + i_t64) * stride_final_state_token) if not store_cb_state else ht_base
            b_h = _fused_recurrent_step(
                b_h, p_q_base + i_t64 * stride_qs, p_k_base + i_t64 * stride_ks, p_v_base + i_t64 * stride_vs, p_o_base + i_t64 * (HV * V),
                p_g, p_beta, p_a, p_b, ht_base, bm_write_ptr, step0_write_id, ht_non_cb_ptr,
                i_v, i_k, mask_k, mask_v, dt_bias_f32, neg_exp_a_log, scale, stride_final_state_token,
                V, K, BV, BK, IS_K_DIVISIBLE, IS_V_DIVISIBLE, FUSED_GATING, IS_BETA_HEADWISE,
                USE_QK_L2NORM_IN_KERNEL, store_cb_state, USE_EVICT_FIRST, CAST_BETA_TO_B_DTYPE, False,
                gating_beta, gating_threshold, USE_BLOCK_PTR,
            )
    elif STATIC_T == 0:
        p_q, p_k, p_v, p_o = p_q_base + stride_qs, p_k_base + stride_ks, p_v_base + stride_vs, p_o_base + (HV * V)
        p_g = p_g_base if FUSED_GATING else (p_g_base + HV)
        p_beta = p_beta_base if FUSED_GATING else (p_beta_base + stride_beta_t)
        p_a, p_b = (p_a_base + stride_a_t if FUSED_GATING else p_a_base), (p_b_base + stride_b_t if FUSED_GATING else p_b_base)
        bm_write_ptr = bm_write_base + 1 if store_cb_state else bm_write_base
        ht_non_cb_ptr = (ht_base + (bos + 1) * stride_final_state_token) if not store_cb_state else ht_base
        for _ in range(1, T):
            b_h = _fused_recurrent_step(
                b_h, p_q, p_k, p_v, p_o, p_g, p_beta, p_a, p_b, ht_base, bm_write_ptr, step0_write_id, ht_non_cb_ptr,
                i_v, i_k, mask_k, mask_v, dt_bias_f32, neg_exp_a_log, scale, stride_final_state_token,
                V, K, BV, BK, IS_K_DIVISIBLE, IS_V_DIVISIBLE, FUSED_GATING, IS_BETA_HEADWISE,
                USE_QK_L2NORM_IN_KERNEL, store_cb_state, USE_EVICT_FIRST, CAST_BETA_TO_B_DTYPE, False,
                gating_beta, gating_threshold, USE_BLOCK_PTR,
            )
            p_q, p_k, p_v, p_o = p_q + stride_qs, p_k + stride_ks, p_v + stride_vs, p_o + HV * V
            if not FUSED_GATING:
                p_g, p_beta = p_g + HV, p_beta + stride_beta_t
            else:
                p_a, p_b = p_a + stride_a_t, p_b + stride_b_t
            if store_cb_state:
                bm_write_ptr += 1
            else:
                ht_non_cb_ptr += stride_final_state_token


def _resolve_gating_strides(
    tensor: torch.Tensor, B: int, T: int, HV: int, is_varlen: bool, name: str,
) -> tuple[torch.Tensor, int, int]:
    """Validate a/b gating tensor shape and return (tensor, stride_b, stride_t)."""
    if tensor.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2D or 3D, got shape {tuple(tensor.shape)}")
    if tensor.shape[-1] != HV:
        raise ValueError(f"{name} last dim must equal HV={HV}, got {tuple(tensor.shape)}")
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 2:
        expected_rows = T if is_varlen else B * T
        if tensor.shape[0] != expected_rows:
            raise ValueError(f"2D {name} must have {expected_rows} rows, got {tuple(tensor.shape)}")
        stride_t = tensor.stride(0)
        return tensor, T * stride_t, stride_t
    if tensor.shape[0] != B or tensor.shape[1] != T:
        raise ValueError(f"3D {name} must have shape ({B}, {T}, {HV}), got {tuple(tensor.shape)}")
    return tensor, tensor.stride(0), tensor.stride(1)


def _int64_align_sig(val: int) -> int:
    return (val == 0) | ((val == 1) << 1) | (((val & 15) == 0) << 2)


def _ptr_align_mask(*tensors: Optional[torch.Tensor]) -> int:
    mask = 0
    for idx, t in enumerate(tensors):
        if t is not None and (t.data_ptr() & 15) == 0:
            mask |= 1 << idx
    return mask


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor], beta: Optional[torch.Tensor],
    scale: float, initial_state: torch.Tensor, inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None, block_map: Optional[torch.Tensor] = None,
    seq_size_per_block=1, sequence_lengths: Optional[torch.Tensor] = None, use_qk_l2norm_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None, a: Optional[torch.Tensor] = None, b: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None, gating_beta: float = 1.0, gating_threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV, N = v.shape[2], B if cu_seqlens is None else len(cu_seqlens) - 1
    state_elem_bytes = initial_state.element_size() if initial_state is not None else 4
    q_device, is_cuda = q.device, (torch.version.hip is None and q.is_cuda)
    dev_idx = q_device.index if q_device.index is not None else (torch.cuda.current_device() if is_cuda else -1)
    if is_cuda and V >= 128:
        BV, num_warps, num_stages, maxnreg, static_t = _select_cuda_decode_config(N, T, HV, V, state_elem_bytes, cu_seqlens, q_device, dev_idx)
    else:
        BV, num_warps, num_stages, maxnreg, static_t = min(1 << (V - 1).bit_length(), 8), 1, 3, None, 0
    BK = 1 << (K - 1).bit_length()
    NK, NV = (K + BK - 1) // BK, (V + BV - 1) // BV
    assert NK == 1, "NK > 1 is not supported yet"
    is_k_divisible, is_v_divisible = K % BK == 0, V % BV == 0
    total_tokens = k.shape[1] if cu_seqlens is not None else N * T
    l2_thresh = 180 * 1024 * 1024 if (cu_seqlens is None and T == 1) else 115 * 1024 * 1024
    use_evict_first = torch.version.hip is None and ((N + total_tokens) * HV * K * V * state_elem_bytes) >= l2_thresh
    use_block_ptr = torch.version.hip is None

    o = q.new_empty(v.shape)
    final_state = initial_state if inplace_final_state else q.new_empty(T, HV, V, K, dtype=initial_state.dtype)
    stride_init_state_token, stride_final_state_token = initial_state.stride(0), final_state.stride(0)
    stride_qb, stride_qs, stride_qh, stride_qd = q.stride()
    stride_kb, stride_ks, stride_kh, stride_kd = k.stride()
    stride_vb, stride_vs, stride_vh, stride_vd = v.stride()
    assert stride_qd == 1 and stride_kd == 1 and stride_vd == 1, "stride_qd, stride_kd, stride_vd must be 1"

    block_map_stride_b = 0
    if block_map is not None:
        assert block_map.ndim == 2, "block_map must be a 2D tensor"
        block_map_stride_b = block_map.stride(0)

    if A_log is not None:
        if a is None or b is None or dt_bias is None:
            raise ValueError("a, b, and dt_bias are required when A_log is provided")
        if g is not None or beta is not None:
            raise ValueError("g and beta must be None when A_log is provided")
        assert A_log.ndim == 1 and A_log.numel() == HV and A_log.stride(0) == 1
        assert dt_bias.ndim == 1 and dt_bias.numel() == HV and dt_bias.stride(0) == 1
        is_varlen = cu_seqlens is not None
        a, stride_a_b, stride_a_t = _resolve_gating_strides(a, B, T, HV, is_varlen, "a")
        b, stride_b_b, stride_b_t = _resolve_gating_strides(b, B, T, HV, is_varlen, "b")
        is_beta_headwise = False
        cast_beta_to_b_dtype = (torch.version.hip is None) and (b.dtype != torch.float32)
    else:
        if g is None or beta is None:
            raise ValueError("g and beta are required when A_log is None")
        stride_a_b = stride_a_t = stride_b_b = stride_b_t = 0
        is_beta_headwise, cast_beta_to_b_dtype = (beta.ndim == v.ndim), False

    use_initial_state, is_varlen_flag, is_continuous_batching, fused_gating = (
        initial_state is not None, cu_seqlens is not None, block_map is not None, A_log is not None,
    )
    args_tuple = (
        q, k, v, g, beta, o, initial_state, final_state, cu_seqlens, block_map, sequence_lengths, block_map_stride_b,
        scale, N, T, B, H, HV, K, V, BK, BV,
        stride_qb, stride_qs, stride_qh, stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
        stride_init_state_token, stride_final_state_token, use_initial_state, inplace_final_state, is_beta_headwise,
        use_qk_l2norm_in_kernel, is_varlen_flag, is_continuous_batching, seq_size_per_block, is_k_divisible,
        is_v_divisible, use_evict_first, A_log, a, b, dt_bias, stride_a_b, stride_a_t, stride_b_b, stride_b_t,
        gating_beta, gating_threshold, fused_gating, cast_beta_to_b_dtype, static_t, use_block_ptr,
    )
    if is_cuda:
        align_mask = _ptr_align_mask(q, k, v, o, initial_state, final_state, g, beta, cu_seqlens, block_map, sequence_lengths, A_log, a, b, dt_bias)
        int_sig = _int64_align_sig(block_map_stride_b) | (_int64_align_sig(stride_a_b) << 3) | (_int64_align_sig(stride_a_t) << 6) | (_int64_align_sig(stride_b_b) << 9) | (_int64_align_sig(stride_b_t) << 12)
        cache_key = (
            "fused_recurrent", dev_idx, align_mask, int_sig, q.dtype, k.dtype, v.dtype, o.dtype,
            initial_state.dtype, final_state.dtype, None if g is None else g.dtype, None if beta is None else beta.dtype,
            None if cu_seqlens is None else cu_seqlens.dtype, None if block_map is None else block_map.dtype,
            None if sequence_lengths is None else sequence_lengths.dtype, None if A_log is None else A_log.dtype,
            None if a is None else a.dtype, None if b is None else b.dtype, None if dt_bias is None else dt_bias.dtype,
            scale, B, H, HV, K, V, BK, BV, stride_qb, stride_qs, stride_qh, stride_kb, stride_ks, stride_kh,
            stride_vb, stride_vs, stride_vh, stride_init_state_token, stride_final_state_token,
            use_initial_state, inplace_final_state, is_beta_headwise, use_qk_l2norm_in_kernel, is_varlen_flag,
            is_continuous_batching, seq_size_per_block, is_k_divisible, is_v_divisible, use_evict_first,
            gating_beta, gating_threshold, fused_gating, cast_beta_to_b_dtype, static_t, use_block_ptr,
            num_warps, num_stages, maxnreg,
        )
        fast_launch_triton_kernel(
            fused_recurrent_gated_delta_rule_fwd_kernel, cache_key, NK, NV, N * HV,
            torch.cuda.current_stream(dev_idx).cuda_stream, args_tuple,
            num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg,
        )
    else:
        fused_recurrent_gated_delta_rule_fwd_kernel.fn[(NK, NV, N * HV)](*args_tuple, num_warps=num_warps, num_stages=num_stages)
    return o, final_state


class FusedRecurrentFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor], beta: Optional[torch.Tensor],
        scale: float, initial_state: torch.Tensor, inplace_final_state: bool = True,
        cu_seqlens: Optional[torch.LongTensor] = None, block_map: Optional[torch.Tensor] = None,
        seq_size_per_block=1, sequence_lengths: Optional[torch.Tensor] = None, use_qk_l2norm_in_kernel: bool = False,
        A_log: Optional[torch.Tensor] = None, a: Optional[torch.Tensor] = None, b: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None, gating_beta: float = 1.0, gating_threshold: float = 20.0,
    ):
        if A_log is None:
            g = g if g.is_contiguous() else g.contiguous()
            beta = beta if beta.is_contiguous() else beta.contiguous()
        return fused_recurrent_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=initial_state,
            inplace_final_state=inplace_final_state, cu_seqlens=cu_seqlens, block_map=block_map,
            seq_size_per_block=seq_size_per_block, sequence_lengths=sequence_lengths,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, A_log=A_log, a=a, b=b, dt_bias=dt_bias,
            gating_beta=gating_beta, gating_threshold=gating_threshold,
        )


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor] = None, beta: Optional[torch.Tensor] = None,
    scale: float = None, initial_state: torch.Tensor = None, inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None, block_map: Optional[torch.Tensor] = None,
    seq_size_per_block=1, sequence_lengths: Optional[torch.Tensor] = None, use_qk_l2norm_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None, a: Optional[torch.Tensor] = None, b: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None, gating_beta: float = 1.0, gating_threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused recurrent gated delta rule forward over sequence or continuous batching cache."""
    if initial_state is not None:
        V, K = v.shape[-1], k.shape[-1]
        if initial_state.shape[-2] != V or initial_state.shape[-1] != K:
            raise ValueError(
                f"initial_state must use V-first layout [N, H, V, K] but got shape "
                f"{tuple(initial_state.shape)} — expected last two dims ({V}, {K}). "
                f"If your state is [N, H, K, V] (K-first), transpose with initial_state.transpose(-1, -2)."
            )
        if V == K and initial_state.stride(-2) == 1 and initial_state.stride(-1) == V:
            import warnings

            warnings.warn(
                f"initial_state appears to be a transposed K-first view (stride(-2)=1, stride(-1)={V}) "
                f"rather than V-first layout. Calling .contiguous() to fix.",
                stacklevel=2,
            )
            initial_state = initial_state.transpose(-1, -2).contiguous()
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`.")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if A_log is not None:
        if a is None or b is None or dt_bias is None:
            raise ValueError("a, b, and dt_bias are required when A_log is provided")
        if g is not None or beta is not None:
            raise ValueError("g and beta must be None when A_log is provided")
    else:
        if g is None:
            raise ValueError("g must be provided when A_log is None")
        if beta is None:
            beta = torch.ones_like(q[..., 0])
    if not torch.is_grad_enabled():
        if A_log is None:
            g = g if g.is_contiguous() else g.contiguous()
            beta = beta if beta.is_contiguous() else beta.contiguous()
        return fused_recurrent_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=initial_state,
            inplace_final_state=inplace_final_state, cu_seqlens=cu_seqlens, block_map=block_map,
            seq_size_per_block=seq_size_per_block, sequence_lengths=sequence_lengths,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, A_log=A_log, a=a, b=b, dt_bias=dt_bias,
            gating_beta=gating_beta, gating_threshold=gating_threshold,
        )
    return FusedRecurrentFunction.apply(
        q, k, v, g, beta, scale, initial_state, inplace_final_state, cu_seqlens, block_map,
        seq_size_per_block, sequence_lengths, use_qk_l2norm_in_kernel, A_log, a, b, dt_bias,
        gating_beta, gating_threshold,
    )
