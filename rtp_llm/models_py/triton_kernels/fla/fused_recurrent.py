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
from rtp_llm.models_py.triton_kernels.fla.index import (
    _build_cached_launcher,
    can_fast_launch_triton,
)
from rtp_llm.models_py.triton_kernels.fla.op import exp

_DEVICE_ARCH_CACHE: dict[int, tuple[int, int]] = {}
_FUSED_RECURRENT_LAUNCHER_CACHE: dict[tuple, tuple] = {}


def _get_cuda_arch_and_sms(
    device: torch.device, dev_idx: Optional[int] = None
) -> tuple[int, int]:
    if device.type != "cuda":
        return (0, 0)
    if dev_idx is None:
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
    cached = _DEVICE_ARCH_CACHE.get(dev_idx)
    if cached is None:
        props = torch.cuda.get_device_properties(dev_idx)
        cached = (props.major, props.multi_processor_count)
        _DEVICE_ARCH_CACHE[dev_idx] = cached
    return cached


def _select_cuda_decode_config(
    N: int,
    T: int,
    HV: int,
    V: int,
    state_elem_bytes: int,
    cu_seqlens: Optional[torch.Tensor],
    device: torch.device,
    dev_idx: Optional[int] = None,
) -> tuple[int, int, int, Optional[int], int]:
    """Select (BV, num_warps, num_stages, maxnreg, STATIC_T) for CUDA decode/verify."""
    major, sm_count = _get_cuda_arch_and_sms(device, dev_idx)
    if major < 10 or cu_seqlens is not None or sm_count <= 0:
        if (
            cu_seqlens is None
            and T > 1
            and state_elem_bytes >= 4
            and 180 <= N * HV <= 208
        ):
            BV = 16
        else:
            BV = 8 if state_elem_bytes >= 4 else 16
        static_t = 1 if (cu_seqlens is None and T == 1) else 0
        return BV, 1, 2, None, static_t

    cta_heads = N * HV
    ctas_8 = cta_heads * ((V + 7) // 8)
    ctas_16 = cta_heads * ((V + 15) // 16)
    static_unroll = T if 1 <= T <= 16 else 0

    if T == 1:
        if state_elem_bytes >= 4:
            # BV=8 naturally fits <=70 regs (25 CTAs/SM, 0 spills). Capping at
            # maxnreg=64 reaches 32 CTAs/SM without spills for N>=2 when doing so
            # reduces wave count; N==1 keeps maxnreg=80 to avoid minor B==1 spills.
            sm32 = 32 * sm_count
            sm25 = 25 * sm_count
            if N >= 2 and (ctas_8 + sm32 - 1) // sm32 < (ctas_8 + sm25 - 1) // sm25:
                return 8, 1, 2, 64, 1
            if N == 1:
                return 8, 1, 2, 80, 1
            return 8, 1, 2, None, 1
        return 16, 1, 2, None, 1

    # Multi-token target verify (T > 1) on SM10x (65536 regs/SM, 32 threads/warp):
    # - Tiny CTA grids (N*HV <= sm_count // 2): BV=4 unrolled (64 regs, 0 spills).
    # - FP32 state, larger batches: BV=8 with the peeled dynamic loop (STATIC_T=0)
    #   naturally stays at <=80 regs with 0 spills (25 CTAs/SM), avoids unrolled
    #   I-cache bloat, and retains full 128-bit state vectorization.
    if state_elem_bytes >= 4:
        if cta_heads <= sm_count // 2:
            return 4, 1, 2, None, static_unroll
        return 8, 1, 2, None, 0

    if cta_heads <= sm_count // 2:
        return 4, 1, 2, None, static_unroll
    if cta_heads <= (sm_count * 2) // 3:
        return 8, 1, 2, None, 0
    sm12 = 12 * sm_count
    sm16 = 16 * sm_count
    w16_168 = (ctas_16 + sm12 - 1) // sm12
    w16_128 = (ctas_16 + sm16 - 1) // sm16
    if w16_128 < w16_168:
        return 16, 1, 2, 128, 0
    return 16, 1, 2, None, 0


def _launch_fused_recurrent_kernel(
    gx: int,
    gy: int,
    gz: int,
    dev_idx: int,
    args_tuple: tuple,
    cache_key: tuple,
    num_warps: int,
    num_stages: int,
    maxnreg: Optional[int],
) -> None:
    entry = _FUSED_RECURRENT_LAUNCHER_CACHE.get(cache_key)
    if entry is not None and can_fast_launch_triton():
        stream = torch.cuda.current_stream(dev_idx).cuda_stream
        runtime_knobs = triton.knobs.runtime
        enter_hook = runtime_knobs.launch_enter_hook
        exit_hook = runtime_knobs.launch_exit_hook
        has_enter = enter_hook is not None and bool(getattr(enter_hook, "calls", True))
        has_exit = exit_hook is not None and bool(getattr(exit_hook, "calls", True))
        if has_enter:
            launch_meta = entry[1].launch_metadata((gx, gy, gz), stream, *args_tuple)
            enter_arg = enter_hook
        else:
            launch_meta = None
            enter_arg = None
        exit_arg = exit_hook if has_exit else None
        if entry[0] == 0:
            entry[2](
                gx,
                gy,
                gz,
                stream,
                entry[3],
                entry[4],
                entry[5],
                None,
                None,
                entry[6],
                launch_meta,
                enter_arg,
                exit_arg,
                *args_tuple,
            )
            return
        entry[2](
            gx,
            gy,
            gz,
            stream,
            entry[3],
            entry[4],
            entry[5],
            entry[6],
            launch_meta,
            enter_arg,
            exit_arg,
            None,
            None,
            entry[7],
            entry[8],
            args_tuple,
        )
        return

    jit_fn = fused_recurrent_gated_delta_rule_fwd_kernel.fn
    launch_kwargs = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg is not None:
        launch_kwargs["maxnreg"] = maxnreg
    ck = jit_fn[(gx, gy, gz)](*args_tuple, **launch_kwargs)
    if can_fast_launch_triton() and ck is not None:
        built = _build_cached_launcher(ck)
        if built is not None:
            _FUSED_RECURRENT_LAUNCHER_CACHE[cache_key] = built


# assume x always greater than 1
@triton.jit
def cal_block_idx(x, seq_size_per_block):
    return (x - 1) // seq_size_per_block


@triton.jit
def _zero_sequence_output(
    o,
    i_k,
    all_tokens,
    bos,
    i_hv,
    o_v,
    T,
    HV: tl.constexpr,
    V: tl.constexpr,
    IS_V_DIVISIBLE: tl.constexpr,
    STATIC_T: tl.constexpr,
):
    p_zero_base = (
        o + ((tl.cast(i_k, tl.int64) * all_tokens + bos) * HV + i_hv) * V + o_v
    )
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
    ptr_base,
    i_v,
    i_k,
    BV: tl.constexpr,
    BK: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr,
    IS_V_DIVISIBLE: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr,
):
    offs_v = (i_v * BV + tl.arange(0, BV)).to(tl.int64)
    offs_k = (i_k * BK + tl.arange(0, BK)).to(tl.int64)
    p_state = ptr_base + offs_v[:, None] * K + offs_k[None, :]
    if IS_K_DIVISIBLE and IS_V_DIVISIBLE:
        if USE_EVICT_FIRST:
            return tl.load(p_state, eviction_policy="evict_first").to(tl.float32)
        return tl.load(p_state).to(tl.float32)
    if IS_V_DIVISIBLE:
        mask = offs_k[None, :] < K
    elif IS_K_DIVISIBLE:
        mask = offs_v[:, None] < V
    else:
        mask = (offs_v[:, None] < V) & (offs_k[None, :] < K)
    if USE_EVICT_FIRST:
        return tl.load(
            p_state,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    return tl.load(p_state, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _store_state_tile(
    ptr_base,
    b_h,
    i_v,
    i_k,
    BV: tl.constexpr,
    BK: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr,
    IS_V_DIVISIBLE: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr,
):
    offs_v = (i_v * BV + tl.arange(0, BV)).to(tl.int64)
    offs_k = (i_k * BK + tl.arange(0, BK)).to(tl.int64)
    p_state = ptr_base + offs_v[:, None] * K + offs_k[None, :]
    val = b_h.to(ptr_base.dtype.element_ty)
    if IS_K_DIVISIBLE and IS_V_DIVISIBLE:
        if USE_EVICT_FIRST:
            tl.store(p_state, val, eviction_policy="evict_first")
        else:
            tl.store(p_state, val)
    else:
        if IS_V_DIVISIBLE:
            mask = offs_k[None, :] < K
        elif IS_K_DIVISIBLE:
            mask = offs_v[:, None] < V
        else:
            mask = (offs_v[:, None] < V) & (offs_k[None, :] < K)
        if USE_EVICT_FIRST:
            tl.store(p_state, val, mask=mask, eviction_policy="evict_first")
        else:
            tl.store(p_state, val, mask=mask)


@triton.jit
def _fused_recurrent_step(
    b_h,
    p_q,
    p_k,
    p_v,
    p_o,
    p_g,
    p_beta,
    p_a,
    p_b,
    p_sk,
    p_sv,
    p_sg,
    p_sbeta,
    write_sk,
    write_sv,
    write_sg,
    ht_base,
    bm_write_ptr,
    step0_write_id,
    ht_non_cb_ptr,
    i_v,
    i_k,
    mask_k,
    mask_v,
    dt_bias_f32,
    neg_exp_a_log,
    inv_gating_beta,
    scale,
    stride_final_state_token: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr,
    IS_V_DIVISIBLE: tl.constexpr,
    FUSED_GATING: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    USE_EVICT_FIRST: tl.constexpr,
    CAST_BETA_TO_B_DTYPE: tl.constexpr,
    IS_STEP0: tl.constexpr,
    gating_beta: tl.constexpr,
    gating_threshold: tl.constexpr,
    b_dtype,
    DEFER_STATE_COMMIT: tl.constexpr = False,
    HAS_STASH: tl.constexpr = False,
):
    # Overlap the block_map lookup with q/k/v/gating loads so write_block_id
    # is ready before the final state store.
    if not DEFER_STATE_COMMIT and INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING:
        write_block_id = (
            step0_write_id if IS_STEP0 else tl.load(bm_write_ptr).to(tl.int64)
        )
    else:
        write_block_id = tl.cast(0, tl.int64)

    if FUSED_GATING:
        b_a = tl.load(p_a).to(tl.float32)
        b_b_raw = tl.load(p_b)
    else:
        b_g = tl.load(p_g).to(tl.float32)
        if IS_BETA_HEADWISE:
            if IS_V_DIVISIBLE:
                b_beta = tl.load(p_beta).to(tl.float32)
            else:
                b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)

    if IS_K_DIVISIBLE:
        b_k = tl.load(p_k).to(tl.float32)
        b_q = tl.load(p_q).to(tl.float32)
    else:
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
    if IS_V_DIVISIBLE:
        b_v_raw = tl.load(p_v)
    else:
        b_v_raw = tl.load(p_v, mask=mask_v, other=0)
    b_v = b_v_raw.to(tl.float32)

    if FUSED_GATING:
        b_x = b_a + dt_bias_f32
        b_gx = gating_beta * b_x
        b_softplus = tl.where(
            b_gx <= gating_threshold,
            inv_gating_beta * tl.log(1.0 + tl.exp(b_gx)),
            b_x,
        )
        b_g = neg_exp_a_log * b_softplus
        b_beta_f32 = tl.sigmoid(b_b_raw.to(tl.float32))
        if CAST_BETA_TO_B_DTYPE:
            b_beta = b_beta_f32.to(b_dtype).to(tl.float32)
        else:
            b_beta = b_beta_f32

    # Decay state early (depends only on scalar b_g, while q/k normalize).
    b_exp_g = exp(b_g)
    b_h *= b_exp_g
    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    if HAS_STASH:
        if write_sk:
            if IS_K_DIVISIBLE:
                tl.store(p_sk, b_k)
            else:
                tl.store(p_sk, b_k, mask=mask_k)
        if write_sv:
            if IS_V_DIVISIBLE:
                tl.store(p_sv, b_v_raw)
            else:
                tl.store(p_sv, b_v_raw, mask=mask_v)
        if write_sg:
            tl.store(p_sg, b_exp_g)
            tl.store(p_sbeta, b_beta)

    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= b_beta
    # [BV, BK] = outer(b_v, b_k)
    b_h += b_v[:, None] * b_k[None, :]
    # Compute b_o before state store so b_q dies immediately.
    b_o = tl.sum(b_h * b_q[None, :], 1)
    if IS_V_DIVISIBLE:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty))
    else:
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    if not DEFER_STATE_COMMIT:
        if INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING:
            if write_block_id > 0:
                _store_state_tile(
                    ht_base + write_block_id * stride_final_state_token,
                    b_h,
                    i_v,
                    i_k,
                    BV,
                    BK,
                    V,
                    K,
                    IS_K_DIVISIBLE,
                    IS_V_DIVISIBLE,
                    USE_EVICT_FIRST,
                )
        else:
            _store_state_tile(
                ht_non_cb_ptr,
                b_h,
                i_v,
                i_k,
                BV,
                BK,
                V,
                K,
                IS_K_DIVISIBLE,
                IS_V_DIVISIBLE,
                USE_EVICT_FIRST,
            )

    return b_h


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: "h0" in args and args["h0"] is not None,
        "IS_VARLEN": lambda args: "cu_seqlens" in args
        and args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: "block_map" in args
        and args["block_map"] is not None,
        "FUSED_GATING": lambda args: "A_log" in args and args["A_log"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    block_map,
    sequence_lengths,
    block_map_stride_b: tl.int64,
    scale,
    N,  # num of sequences
    T,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_qb: tl.constexpr,  # q stride for batch/token dimension
    stride_qs: tl.constexpr,  # q stride for head dimension
    stride_qh: tl.constexpr,  # q stride for K dimension
    stride_kb: tl.constexpr,  # k stride for batch/token dimension
    stride_ks: tl.constexpr,  # k stride for head dimension
    stride_kh: tl.constexpr,  # k stride for K dimension
    stride_vb: tl.constexpr,  # v stride for batch/token dimension
    stride_vs: tl.constexpr,  # v stride for head dimension
    stride_vh: tl.constexpr,  # v stride for V dimension
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    IS_BETA_HEADWISE: tl.constexpr,  # whether beta is headwise vector or scalar,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    SEQ_SIZE_PER_BLOCK: tl.constexpr,
    IS_K_DIVISIBLE: tl.constexpr = False,
    IS_V_DIVISIBLE: tl.constexpr = False,
    USE_EVICT_FIRST: tl.constexpr = False,
    A_log=None,
    a=None,
    b=None,
    dt_bias=None,
    stride_a_b: tl.int64 = 0,
    stride_a_t: tl.int64 = 0,
    stride_b_b: tl.int64 = 0,
    stride_b_t: tl.int64 = 0,
    gating_beta: tl.constexpr = 1.0,
    gating_threshold: tl.constexpr = 20.0,
    FUSED_GATING: tl.constexpr = False,
    CAST_BETA_TO_B_DTYPE: tl.constexpr = False,
    STATIC_T: tl.constexpr = 0,
    stash_k=None,
    stash_v=None,
    stash_exp_g=None,
    stash_beta=None,
    stride_sk_b: tl.int64 = 0,
    stride_sk_t: tl.int64 = 0,
    stride_sk_h: tl.int64 = 0,
    stride_sv_b: tl.int64 = 0,
    stride_sv_t: tl.int64 = 0,
    stride_sv_hv: tl.int64 = 0,
    stride_sg_b: tl.int64 = 0,
    stride_sg_t: tl.int64 = 0,
    stride_sbeta_b: tl.int64 = 0,
    stride_sbeta_t: tl.int64 = 0,
    DEFER_STATE_COMMIT: tl.constexpr = False,
    HAS_STASH: tl.constexpr = False,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    i_n64 = tl.cast(i_n, tl.int64)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int64)
        all = tl.cast(T, tl.int64)
        T = eos - bos
    else:
        t64 = tl.cast(STATIC_T, tl.int64) if STATIC_T > 0 else tl.cast(T, tl.int64)
        bos = i_n64 * t64
        all = tl.cast(B, tl.int64) * t64

    # Skipped graph rows still feed normalization, routing and MoE. Initialize
    # their output deterministically without touching any cache state.
    o_v = i_v * BV + tl.arange(0, BV)
    if IS_CONTINUOUS_BATCHING:
        sequence_length = tl.load(sequence_lengths + i_n).to(tl.int64)
        block_map_row = block_map + i_n64 * block_map_stride_b
        # Rounded-up CUDA graph buckets use zero-length tail rows.  They own no
        # cache page, so reject them before calculating or loading a block-map
        # offset.  This mirrors the variable-length T <= 0 contract below.
        if sequence_length <= 0:
            _zero_sequence_output(
                o, i_k, all, bos, i_hv, o_v, T, HV, V, IS_V_DIVISIBLE, STATIC_T
            )
            return
    else:
        # not used
        sequence_length = tl.cast(0, tl.int64)
        block_map_row = block_map

    if STATIC_T == 0:
        if T <= 0:
            # no tokens to process for this sequence
            return

    o_k = i_k * BK + tl.arange(0, BK)

    if IS_VARLEN:
        q_base_offset = bos * stride_qs
        k_base_offset = bos * stride_ks
        v_base_offset = bos * stride_vs
    else:
        q_base_offset = i_n64 * stride_qb
        k_base_offset = i_n64 * stride_kb
        v_base_offset = i_n64 * stride_vb

    p_q_base = q + q_base_offset + i_h * stride_qh + o_k
    p_k_base = k + k_base_offset + i_h * stride_kh + o_k
    p_v_base = v + v_base_offset + i_hv * stride_vh + o_v
    if not FUSED_GATING:
        if IS_BETA_HEADWISE:
            p_beta_base = beta + (bos * HV + i_hv) * V + o_v
        else:
            p_beta_base = beta + bos * HV + i_hv
        p_g_base = g + bos * HV + i_hv
        p_a_base = a
        p_b_base = b
    else:
        p_beta_base = beta
        p_g_base = g
        if IS_VARLEN:
            p_a_base = a + bos * stride_a_t + i_hv
            p_b_base = b + bos * stride_b_t + i_hv
        else:
            p_a_base = a + i_n64 * stride_a_b + i_hv
            p_b_base = b + i_n64 * stride_b_b + i_hv
    p_o_base = o + ((tl.cast(i_k, tl.int64) * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    hv_base = tl.cast(i_hv, tl.int64) * (K * V)

    if IS_CONTINUOUS_BATCHING:
        base_write_offset = cal_block_idx(sequence_length, SEQ_SIZE_PER_BLOCK)
        bm_write_base = block_map_row + base_write_offset
    else:
        base_write_offset = tl.cast(0, tl.int64)
        bm_write_base = block_map

    step0_write_id = tl.cast(0, tl.int64)
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            has_init_cb_state = sequence_length >= 2
            if has_init_cb_state:
                load_block_offset = cal_block_idx(
                    sequence_length - 1, SEQ_SIZE_PER_BLOCK
                )
                read_block_id = tl.load(block_map_row + load_block_offset).to(tl.int64)
                valid_cb_row = read_block_id > 0
            else:
                load_block_offset = base_write_offset
                read_block_id = tl.load(bm_write_base).to(tl.int64)
                valid_cb_row = read_block_id > 0
            if not valid_cb_row:
                _zero_sequence_output(
                    o, i_k, all, bos, i_hv, o_v, T, HV, V, IS_V_DIVISIBLE, STATIC_T
                )
                return
            if not DEFER_STATE_COMMIT and INPLACE_FINAL_STATE:
                if has_init_cb_state and load_block_offset != base_write_offset:
                    step0_write_id = tl.load(bm_write_base).to(tl.int64)
                else:
                    step0_write_id = read_block_id
            if has_init_cb_state:
                b_h += _load_state_tile(
                    h0 + read_block_id * stride_init_state_token + hv_base,
                    i_v,
                    i_k,
                    BV,
                    BK,
                    V,
                    K,
                    IS_K_DIVISIBLE,
                    IS_V_DIVISIBLE,
                    USE_EVICT_FIRST,
                )
        else:
            b_h += _load_state_tile(
                h0 + bos * HV * K * V + hv_base,
                i_v,
                i_k,
                BV,
                BK,
                V,
                K,
                IS_K_DIVISIBLE,
                IS_V_DIVISIBLE,
                USE_EVICT_FIRST,
            )
    elif not DEFER_STATE_COMMIT and INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING:
        step0_write_id = tl.load(bm_write_base).to(tl.int64)

    if FUSED_GATING:
        a_log_f32 = tl.load(A_log + i_hv).to(tl.float32)
        dt_bias_f32 = tl.load(dt_bias + i_hv).to(tl.float32)
        neg_exp_a_log = -tl.exp(a_log_f32)
        inv_gating_beta: tl.constexpr = 1.0 / gating_beta
        b_dtype = b.dtype.element_ty
    else:
        dt_bias_f32 = 0.0
        neg_exp_a_log = 0.0
        inv_gating_beta = 1.0
        b_dtype = tl.float32

    if HAS_STASH:
        write_sk = (i_v == 0) & (i_hv == i_h * (HV // H))
        write_sv = i_k == 0
        write_sg = (i_k == 0) & (i_v == 0)
        p_sk_base = stash_k + i_n64 * stride_sk_b + i_h * stride_sk_h + o_k
        p_sv_base = stash_v + i_n64 * stride_sv_b + i_hv * stride_sv_hv + o_v
        p_sg_base = stash_exp_g + i_n64 * stride_sg_b + i_hv
        p_sbeta_base = stash_beta + i_n64 * stride_sbeta_b + i_hv
    else:
        write_sk = False
        write_sv = False
        write_sg = False
        p_sk_base = p_k_base
        p_sv_base = p_v_base
        p_sg_base = p_g_base
        p_sbeta_base = p_beta_base

    ht_base = ht + hv_base
    stride_beta_t: tl.constexpr = HV * (V if IS_BETA_HEADWISE else 1)

    b_h = _fused_recurrent_step(
        b_h,
        p_q_base,
        p_k_base,
        p_v_base,
        p_o_base,
        p_g_base,
        p_beta_base,
        p_a_base,
        p_b_base,
        p_sk_base,
        p_sv_base,
        p_sg_base,
        p_sbeta_base,
        write_sk,
        write_sv,
        write_sg,
        ht_base,
        bm_write_base,
        step0_write_id,
        ht_base + bos * stride_final_state_token,
        i_v,
        i_k,
        mask_k,
        mask_v,
        dt_bias_f32,
        neg_exp_a_log,
        inv_gating_beta,
        scale,
        stride_final_state_token,
        V,
        K,
        BV,
        BK,
        IS_K_DIVISIBLE,
        IS_V_DIVISIBLE,
        FUSED_GATING,
        IS_BETA_HEADWISE,
        USE_QK_L2NORM_IN_KERNEL,
        INPLACE_FINAL_STATE,
        IS_CONTINUOUS_BATCHING,
        USE_EVICT_FIRST,
        CAST_BETA_TO_B_DTYPE,
        True,
        gating_beta,
        gating_threshold,
        b_dtype,
        DEFER_STATE_COMMIT,
        HAS_STASH,
    )

    if STATIC_T > 1:
        for i_t_m1 in tl.static_range(STATIC_T - 1):
            i_t64 = tl.cast(i_t_m1 + 1, tl.int64)
            p_q = p_q_base + i_t64 * stride_qs
            p_k = p_k_base + i_t64 * stride_ks
            p_v = p_v_base + i_t64 * stride_vs
            p_o = p_o_base + i_t64 * (HV * V)
            if not FUSED_GATING:
                p_g = p_g_base + i_t64 * HV
                p_beta = p_beta_base + i_t64 * stride_beta_t
                p_a = p_a_base
                p_b = p_b_base
            else:
                p_g = p_g_base
                p_beta = p_beta_base
                p_a = p_a_base + i_t64 * stride_a_t
                p_b = p_b_base + i_t64 * stride_b_t
            if HAS_STASH:
                p_sk = p_sk_base + i_t64 * stride_sk_t
                p_sv = p_sv_base + i_t64 * stride_sv_t
                p_sg = p_sg_base + i_t64 * stride_sg_t
                p_sbeta = p_sbeta_base + i_t64 * stride_sbeta_t
            else:
                p_sk = p_k
                p_sv = p_v
                p_sg = p_g
                p_sbeta = p_beta
            bm_write_ptr = (
                bm_write_base + (i_t_m1 + 1)
                if (not DEFER_STATE_COMMIT and INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING)
                else bm_write_base
            )
            ht_non_cb_ptr = (
                ht_base + (bos + i_t64) * stride_final_state_token
                if not (INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING)
                else ht_base
            )
            b_h = _fused_recurrent_step(
                b_h,
                p_q,
                p_k,
                p_v,
                p_o,
                p_g,
                p_beta,
                p_a,
                p_b,
                p_sk,
                p_sv,
                p_sg,
                p_sbeta,
                write_sk,
                write_sv,
                write_sg,
                ht_base,
                bm_write_ptr,
                step0_write_id,
                ht_non_cb_ptr,
                i_v,
                i_k,
                mask_k,
                mask_v,
                dt_bias_f32,
                neg_exp_a_log,
                inv_gating_beta,
                scale,
                stride_final_state_token,
                V,
                K,
                BV,
                BK,
                IS_K_DIVISIBLE,
                IS_V_DIVISIBLE,
                FUSED_GATING,
                IS_BETA_HEADWISE,
                USE_QK_L2NORM_IN_KERNEL,
                INPLACE_FINAL_STATE,
                IS_CONTINUOUS_BATCHING,
                USE_EVICT_FIRST,
                CAST_BETA_TO_B_DTYPE,
                False,
                gating_beta,
                gating_threshold,
                b_dtype,
                DEFER_STATE_COMMIT,
                HAS_STASH,
            )
    elif STATIC_T == 0:
        p_q = p_q_base + stride_qs
        p_k = p_k_base + stride_ks
        p_v = p_v_base + stride_vs
        p_o = p_o_base + (HV * V)
        if not FUSED_GATING:
            p_g = p_g_base + HV
            p_beta = p_beta_base + stride_beta_t
            p_a = p_a_base
            p_b = p_b_base
        else:
            p_g = p_g_base
            p_beta = p_beta_base
            p_a = p_a_base + stride_a_t
            p_b = p_b_base + stride_b_t
        if HAS_STASH:
            p_sk = p_sk_base + stride_sk_t
            p_sv = p_sv_base + stride_sv_t
            p_sg = p_sg_base + stride_sg_t
            p_sbeta = p_sbeta_base + stride_sbeta_t
        else:
            p_sk = p_k
            p_sv = p_v
            p_sg = p_g
            p_sbeta = p_beta
        bm_write_ptr = (
            bm_write_base + 1
            if (not DEFER_STATE_COMMIT and INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING)
            else bm_write_base
        )
        ht_non_cb_ptr = (
            ht_base + (bos + 1) * stride_final_state_token
            if not (INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING)
            else ht_base
        )
        for _ in range(1, T):
            b_h = _fused_recurrent_step(
                b_h,
                p_q,
                p_k,
                p_v,
                p_o,
                p_g,
                p_beta,
                p_a,
                p_b,
                p_sk,
                p_sv,
                p_sg,
                p_sbeta,
                write_sk,
                write_sv,
                write_sg,
                ht_base,
                bm_write_ptr,
                step0_write_id,
                ht_non_cb_ptr,
                i_v,
                i_k,
                mask_k,
                mask_v,
                dt_bias_f32,
                neg_exp_a_log,
                inv_gating_beta,
                scale,
                stride_final_state_token,
                V,
                K,
                BV,
                BK,
                IS_K_DIVISIBLE,
                IS_V_DIVISIBLE,
                FUSED_GATING,
                IS_BETA_HEADWISE,
                USE_QK_L2NORM_IN_KERNEL,
                INPLACE_FINAL_STATE,
                IS_CONTINUOUS_BATCHING,
                USE_EVICT_FIRST,
                CAST_BETA_TO_B_DTYPE,
                False,
                gating_beta,
                gating_threshold,
                b_dtype,
                DEFER_STATE_COMMIT,
                HAS_STASH,
            )
            p_q += stride_qs
            p_k += stride_ks
            p_v += stride_vs
            p_o += HV * V
            if not FUSED_GATING:
                p_g += HV
                p_beta += stride_beta_t
            else:
                p_a += stride_a_t
                p_b += stride_b_t
            if HAS_STASH:
                p_sk += stride_sk_t
                p_sv += stride_sv_t
                p_sg += stride_sg_t
                p_sbeta += stride_sbeta_t
            if not DEFER_STATE_COMMIT and INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING:
                bm_write_ptr += 1
            elif not (INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING):
                ht_non_cb_ptr += stride_final_state_token


def _resolve_gating_strides(
    tensor: torch.Tensor,
    B: int,
    T: int,
    HV: int,
    is_varlen: bool,
    name: str,
) -> tuple[torch.Tensor, int, int]:
    """Validate a/b gating tensor shape and return (tensor, stride_b, stride_t)."""
    if tensor.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2D or 3D, got shape {tuple(tensor.shape)}")
    if tensor.shape[-1] != HV:
        raise ValueError(
            f"{name} last dim must equal HV={HV}, got {tuple(tensor.shape)}"
        )
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 2:
        expected_rows = T if is_varlen else B * T
        if tensor.shape[0] != expected_rows:
            raise ValueError(
                f"2D {name} must have {expected_rows} rows, got {tuple(tensor.shape)}"
            )
        stride_t = tensor.stride(0)
        stride_b = T * stride_t
    else:
        if tensor.shape[0] != B or tensor.shape[1] != T:
            raise ValueError(
                f"3D {name} must have shape ({B}, {T}, {HV}), got {tuple(tensor.shape)}"
            )
        stride_b = tensor.stride(0)
        stride_t = tensor.stride(1)
    return tensor, stride_b, stride_t


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    block_map: Optional[torch.Tensor] = None,
    seq_size_per_block=1,
    sequence_lengths: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    gating_beta: float = 1.0,
    gating_threshold: float = 20.0,
    defer_state_commit: bool = False,
    stash_k: Optional[torch.Tensor] = None,
    stash_v: Optional[torch.Tensor] = None,
    stash_exp_g: Optional[torch.Tensor] = None,
    stash_beta: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    state_elem_bytes = initial_state.element_size() if initial_state is not None else 4
    q_device = q.device
    is_cuda = torch.version.hip is None and q.is_cuda
    dev_idx = (
        q_device.index
        if q_device.index is not None
        else (torch.cuda.current_device() if is_cuda else -1)
    )
    if is_cuda and V >= 128:
        BV, num_warps, num_stages, maxnreg, static_t = _select_cuda_decode_config(
            N, T, HV, V, state_elem_bytes, cu_seqlens, q_device, dev_idx
        )
    else:
        BV = min(1 << (V - 1).bit_length(), 8)
        num_warps = 1
        num_stages = 3
        maxnreg = None
        static_t = 0
    BK = 1 << (K - 1).bit_length()
    NK = (K + BK - 1) // BK
    NV = (V + BV - 1) // BV
    assert NK == 1, "NK > 1 is not supported yet"
    is_k_divisible = K % BK == 0
    is_v_divisible = V % BV == 0
    total_tokens = k.shape[1] if cu_seqlens is not None else N * T
    est_state_bytes = (N + total_tokens) * HV * K * V * state_elem_bytes
    l2_evict_threshold_bytes = (
        180 * 1024 * 1024 if (cu_seqlens is None and T == 1) else 115 * 1024 * 1024
    )
    use_evict_first = (
        torch.version.hip is None and est_state_bytes >= l2_evict_threshold_bytes
    )

    o = q.new_empty(v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(T, HV, V, K, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    # Get strides for q, k, v tensors to support non-contiguous tensors
    # Expected shape: [B, T, H, K/V]
    stride_qb, stride_qs, stride_qh, stride_qd = q.stride()
    stride_kb, stride_ks, stride_kh, stride_kd = k.stride()
    stride_vb, stride_vs, stride_vh, stride_vd = v.stride()
    assert (
        stride_qd == 1 and stride_kd == 1 and stride_vd == 1
    ), "stride_qd, stride_kd, stride_vd must be 1"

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
        cast_beta_to_b_dtype = (torch.version.hip is None) and (
            b.dtype != torch.float32
        )
    else:
        if g is None or beta is None:
            raise ValueError("g and beta are required when A_log is None")
        stride_a_b = stride_a_t = stride_b_b = stride_b_t = 0
        is_beta_headwise = beta.ndim == v.ndim
        cast_beta_to_b_dtype = False

    use_initial_state = initial_state is not None
    is_varlen_flag = cu_seqlens is not None
    is_continuous_batching = block_map is not None
    fused_gating = A_log is not None
    has_stash = any(
        t is not None for t in (stash_k, stash_v, stash_exp_g, stash_beta)
    )
    if has_stash:
        if any(t is None for t in (stash_k, stash_v, stash_exp_g, stash_beta)):
            raise ValueError(
                "stash_k, stash_v, stash_exp_g, and stash_beta must all be provided together"
            )
        if is_beta_headwise:
            raise ValueError("deferred GDN stash does not support headwise beta")
        assert (
            stash_k.ndim == 4
            and stash_k.shape[0] >= B
            and stash_k.shape[1] >= T
            and stash_k.shape[2] == H
            and stash_k.shape[3] == K
            and stash_k.stride(3) == 1
        ), f"Invalid stash_k shape/stride: {tuple(stash_k.shape)} {stash_k.stride()}"
        assert (
            stash_v.ndim == 4
            and stash_v.shape[0] >= B
            and stash_v.shape[1] >= T
            and stash_v.shape[2] == HV
            and stash_v.shape[3] == V
            and stash_v.stride(3) == 1
        ), f"Invalid stash_v shape/stride: {tuple(stash_v.shape)} {stash_v.stride()}"
        assert (
            stash_exp_g.ndim == 3
            and stash_exp_g.shape[0] >= B
            and stash_exp_g.shape[1] >= T
            and stash_exp_g.shape[2] == HV
            and stash_exp_g.stride(2) == 1
        ), f"Invalid stash_exp_g shape/stride: {tuple(stash_exp_g.shape)}"
        assert (
            stash_beta.ndim == 3
            and stash_beta.shape[0] >= B
            and stash_beta.shape[1] >= T
            and stash_beta.shape[2] == HV
            and stash_beta.stride(2) == 1
        ), f"Invalid stash_beta shape/stride: {tuple(stash_beta.shape)}"
        stride_sk_b, stride_sk_t, stride_sk_h, _ = stash_k.stride()
        stride_sv_b, stride_sv_t, stride_sv_hv, _ = stash_v.stride()
        stride_sg_b, stride_sg_t, _ = stash_exp_g.stride()
        stride_sbeta_b, stride_sbeta_t, _ = stash_beta.stride()
    else:
        stride_sk_b = stride_sk_t = stride_sk_h = 0
        stride_sv_b = stride_sv_t = stride_sv_hv = 0
        stride_sg_b = stride_sg_t = 0
        stride_sbeta_b = stride_sbeta_t = 0

    if defer_state_commit:
        if not (is_continuous_batching and inplace_final_state and not is_varlen_flag):
            raise ValueError(
                "defer_state_commit requires continuous batching (block_map != None, inplace_final_state=True, cu_seqlens=None)"
            )

    def _int64_align_sig(val: int) -> int:
        return (val == 0) | ((val == 1) << 1) | (((val & 15) == 0) << 2)

    if is_cuda:
        align_mask = (
            ((q.data_ptr() & 15) == 0)
            | (((k.data_ptr() & 15) == 0) << 1)
            | (((v.data_ptr() & 15) == 0) << 2)
            | (((o.data_ptr() & 15) == 0) << 3)
            | (((initial_state.data_ptr() & 15) == 0) << 4)
            | (((final_state.data_ptr() & 15) == 0) << 5)
            | (0 if g is None else (((g.data_ptr() & 15) == 0) << 6))
            | (0 if beta is None else (((beta.data_ptr() & 15) == 0) << 7))
            | (0 if cu_seqlens is None else (((cu_seqlens.data_ptr() & 15) == 0) << 8))
            | (0 if block_map is None else (((block_map.data_ptr() & 15) == 0) << 9))
            | (
                0
                if sequence_lengths is None
                else (((sequence_lengths.data_ptr() & 15) == 0) << 10)
            )
            | (0 if A_log is None else (((A_log.data_ptr() & 15) == 0) << 11))
            | (0 if a is None else (((a.data_ptr() & 15) == 0) << 12))
            | (0 if b is None else (((b.data_ptr() & 15) == 0) << 13))
            | (0 if dt_bias is None else (((dt_bias.data_ptr() & 15) == 0) << 14))
            | (0 if stash_k is None else (((stash_k.data_ptr() & 15) == 0) << 15))
            | (0 if stash_v is None else (((stash_v.data_ptr() & 15) == 0) << 16))
            | (
                0
                if stash_exp_g is None
                else (((stash_exp_g.data_ptr() & 15) == 0) << 17)
            )
            | (
                0
                if stash_beta is None
                else (((stash_beta.data_ptr() & 15) == 0) << 18)
            )
        )
        int_sig = (
            _int64_align_sig(block_map_stride_b)
            | (_int64_align_sig(stride_a_b) << 3)
            | (_int64_align_sig(stride_a_t) << 6)
            | (_int64_align_sig(stride_b_b) << 9)
            | (_int64_align_sig(stride_b_t) << 12)
            | (_int64_align_sig(stride_sk_b) << 15)
            | (_int64_align_sig(stride_sk_t) << 18)
            | (_int64_align_sig(stride_sk_h) << 21)
            | (_int64_align_sig(stride_sv_b) << 24)
            | (_int64_align_sig(stride_sv_t) << 27)
            | (_int64_align_sig(stride_sv_hv) << 30)
            | (_int64_align_sig(stride_sg_b) << 33)
            | (_int64_align_sig(stride_sg_t) << 36)
            | (_int64_align_sig(stride_sbeta_b) << 39)
            | (_int64_align_sig(stride_sbeta_t) << 42)
        )
        cache_key = (
            dev_idx,
            align_mask,
            int_sig,
            q.dtype,
            k.dtype,
            v.dtype,
            o.dtype,
            initial_state.dtype,
            final_state.dtype,
            None if g is None else g.dtype,
            None if beta is None else beta.dtype,
            None if cu_seqlens is None else cu_seqlens.dtype,
            None if block_map is None else block_map.dtype,
            None if sequence_lengths is None else sequence_lengths.dtype,
            None if A_log is None else A_log.dtype,
            None if a is None else a.dtype,
            None if b is None else b.dtype,
            None if dt_bias is None else dt_bias.dtype,
            None if stash_k is None else stash_k.dtype,
            None if stash_v is None else stash_v.dtype,
            None if stash_exp_g is None else stash_exp_g.dtype,
            None if stash_beta is None else stash_beta.dtype,
            scale,
            B,
            H,
            HV,
            K,
            V,
            BK,
            BV,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_init_state_token,
            stride_final_state_token,
            use_initial_state,
            inplace_final_state,
            is_beta_headwise,
            use_qk_l2norm_in_kernel,
            is_varlen_flag,
            is_continuous_batching,
            seq_size_per_block,
            is_k_divisible,
            is_v_divisible,
            use_evict_first,
            gating_beta,
            gating_threshold,
            fused_gating,
            cast_beta_to_b_dtype,
            static_t,
            defer_state_commit,
            has_stash,
            num_warps,
            num_stages,
            maxnreg,
        )
        args_tuple = (
            q,
            k,
            v,
            g,
            beta,
            o,
            initial_state,
            final_state,
            cu_seqlens,
            block_map,
            sequence_lengths,
            block_map_stride_b,
            scale,
            N,
            T,
            B,
            H,
            HV,
            K,
            V,
            BK,
            BV,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_init_state_token,
            stride_final_state_token,
            use_initial_state,
            inplace_final_state,
            is_beta_headwise,
            use_qk_l2norm_in_kernel,
            is_varlen_flag,
            is_continuous_batching,
            seq_size_per_block,
            is_k_divisible,
            is_v_divisible,
            use_evict_first,
            A_log,
            a,
            b,
            dt_bias,
            stride_a_b,
            stride_a_t,
            stride_b_b,
            stride_b_t,
            gating_beta,
            gating_threshold,
            fused_gating,
            cast_beta_to_b_dtype,
            static_t,
            stash_k,
            stash_v,
            stash_exp_g,
            stash_beta,
            stride_sk_b,
            stride_sk_t,
            stride_sk_h,
            stride_sv_b,
            stride_sv_t,
            stride_sv_hv,
            stride_sg_b,
            stride_sg_t,
            stride_sbeta_b,
            stride_sbeta_t,
            defer_state_commit,
            has_stash,
        )
        _launch_fused_recurrent_kernel(
            NK,
            NV,
            N * HV,
            dev_idx,
            args_tuple,
            cache_key,
            num_warps,
            num_stages,
            maxnreg,
        )
    else:
        grid = (NK, NV, N * HV)
        fused_recurrent_gated_delta_rule_fwd_kernel[grid](
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            o=o,
            h0=initial_state,
            ht=final_state,
            cu_seqlens=cu_seqlens,
            block_map=block_map,
            sequence_lengths=sequence_lengths,
            block_map_stride_b=block_map_stride_b,
            scale=scale,
            N=N,
            T=T,
            B=B,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            stride_qb=stride_qb,
            stride_qs=stride_qs,
            stride_qh=stride_qh,
            stride_kb=stride_kb,
            stride_ks=stride_ks,
            stride_kh=stride_kh,
            stride_vb=stride_vb,
            stride_vs=stride_vs,
            stride_vh=stride_vh,
            stride_init_state_token=stride_init_state_token,
            stride_final_state_token=stride_final_state_token,
            IS_BETA_HEADWISE=is_beta_headwise,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            INPLACE_FINAL_STATE=inplace_final_state,
            num_warps=num_warps,
            num_stages=num_stages,
            SEQ_SIZE_PER_BLOCK=seq_size_per_block,
            IS_K_DIVISIBLE=is_k_divisible,
            IS_V_DIVISIBLE=is_v_divisible,
            USE_EVICT_FIRST=use_evict_first,
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            stride_a_b=stride_a_b,
            stride_a_t=stride_a_t,
            stride_b_b=stride_b_b,
            stride_b_t=stride_b_t,
            gating_beta=gating_beta,
            gating_threshold=gating_threshold,
            CAST_BETA_TO_B_DTYPE=cast_beta_to_b_dtype,
            STATIC_T=static_t,
            stash_k=stash_k,
            stash_v=stash_v,
            stash_exp_g=stash_exp_g,
            stash_beta=stash_beta,
            stride_sk_b=stride_sk_b,
            stride_sk_t=stride_sk_t,
            stride_sk_h=stride_sk_h,
            stride_sv_b=stride_sv_b,
            stride_sv_t=stride_sv_t,
            stride_sv_hv=stride_sv_hv,
            stride_sg_b=stride_sg_b,
            stride_sg_t=stride_sg_t,
            stride_sbeta_b=stride_sbeta_b,
            stride_sbeta_t=stride_sbeta_t,
            DEFER_STATE_COMMIT=defer_state_commit,
            HAS_STASH=has_stash,
        )
    return o, final_state


class FusedRecurrentFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        scale: float,
        initial_state: torch.Tensor,
        inplace_final_state: bool = True,
        cu_seqlens: Optional[torch.LongTensor] = None,
        block_map: Optional[torch.Tensor] = None,
        seq_size_per_block=1,
        sequence_lengths: Optional[torch.Tensor] = None,
        use_qk_l2norm_in_kernel: bool = False,
        A_log: Optional[torch.Tensor] = None,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        gating_beta: float = 1.0,
        gating_threshold: float = 20.0,
        defer_state_commit: bool = False,
        stash_k: Optional[torch.Tensor] = None,
        stash_v: Optional[torch.Tensor] = None,
        stash_exp_g: Optional[torch.Tensor] = None,
        stash_beta: Optional[torch.Tensor] = None,
    ):
        if A_log is None:
            g = g if g.is_contiguous() else g.contiguous()
            beta = beta if beta.is_contiguous() else beta.contiguous()
        o, final_state = fused_recurrent_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            block_map=block_map,
            seq_size_per_block=seq_size_per_block,
            sequence_lengths=sequence_lengths,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            gating_beta=gating_beta,
            gating_threshold=gating_threshold,
            defer_state_commit=defer_state_commit,
            stash_k=stash_k,
            stash_v=stash_v,
            stash_exp_g=stash_exp_g,
            stash_beta=stash_beta,
        )

        return o, final_state


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    block_map: Optional[torch.Tensor] = None,
    seq_size_per_block=1,
    sequence_lengths: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    gating_beta: float = 1.0,
    gating_threshold: float = 20.0,
    defer_state_commit: bool = False,
    stash_k: Optional[torch.Tensor] = None,
    stash_v: Optional[torch.Tensor] = None,
    stash_exp_g: Optional[torch.Tensor] = None,
    stash_beta: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA is applied if `HV > H`.
        g (Optional[torch.Tensor]):
            g (decays) of shape `[B, T, HV]`. Optional when `A_log` is provided.
        beta (Optional[torch.Tensor]):
            betas of shape `[B, T, HV]`. Optional when `A_log` is provided.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, V, K]` for `N` input sequences.
            V-first layout: per-head state is contiguous (V, K) to match
            the on-disk ssm_states layout used by LinearCacheConverter.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        inplace_final_state: bool:
            Whether to store the final state in-place to save memory.
            Default: `True`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        A_log (Optional[torch.Tensor]):
            Optional gating log-decay parameter of shape `[HV]`. When provided alongside
            `a`, `b`, and `dt_bias`, `g` and `beta` are fused in-kernel without materializing
            intermediate tensors (`g` and `beta` must be `None`).
        a (Optional[torch.Tensor]):
            Pre-gating projection of shape `[B*T, HV]` or `[B, T, HV]` (may be strided).
        b (Optional[torch.Tensor]):
            Pre-beta projection of shape `[B*T, HV]` or `[B, T, HV]` (may be strided).
        dt_bias (Optional[torch.Tensor]):
            Optional gating bias of shape `[HV]`.
        gating_beta (float):
            Softplus beta parameter for fused gating. Default: `1.0`.
        gating_threshold (float):
            Softplus linear threshold for fused gating. Default: `20.0`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, V, K]`.
    """
    if initial_state is not None:
        V = v.shape[-1]
        K = k.shape[-1]
        if initial_state.shape[-2] != V or initial_state.shape[-1] != K:
            raise ValueError(
                f"initial_state must use V-first layout [N, H, V, K] but got shape "
                f"{tuple(initial_state.shape)} — expected last two dims ({V}, {K}). "
                f"If your state is [N, H, K, V] (K-first), transpose with "
                f"initial_state.transpose(-1, -2)."
            )
        # When V == K, shape alone cannot distinguish V-first from K-first.
        # Use strides to detect transpose-view tensors that are actually K-first:
        # a proper V-first contiguous tensor has stride(-2) == K and stride(-1) == 1.
        if V == K and initial_state.stride(-2) == 1 and initial_state.stride(-1) == V:
            import warnings

            warnings.warn(
                f"initial_state appears to be a transposed K-first view "
                f"(stride(-2)=1, stride(-1)={V}) rather than a true V-first layout. "
                f"Calling .contiguous() to fix. Please update your code to pass "
                f"V-first [N, H, V, K] tensors directly.",
                stacklevel=2,
            )
            initial_state = initial_state.transpose(-1, -2).contiguous()
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing."
        )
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
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            block_map=block_map,
            seq_size_per_block=seq_size_per_block,
            sequence_lengths=sequence_lengths,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            gating_beta=gating_beta,
            gating_threshold=gating_threshold,
            defer_state_commit=defer_state_commit,
            stash_k=stash_k,
            stash_v=stash_v,
            stash_exp_g=stash_exp_g,
            stash_beta=stash_beta,
        )
    o, final_state = FusedRecurrentFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        inplace_final_state,
        cu_seqlens,
        block_map,
        seq_size_per_block,
        sequence_lengths,
        use_qk_l2norm_in_kernel,
        A_log,
        a,
        b,
        dt_bias,
        gating_beta,
        gating_threshold,
        defer_state_commit,
        stash_k,
        stash_v,
        stash_exp_g,
        stash_beta,
    )
    return o, final_state
