# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch
import triton
import triton.language as tl
from rtp_llm.models_py.triton_kernels.fla.op import exp
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import cal_block_idx


@triton.jit
def _packed_gdn_block_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    block_map,
    lengths,
    scale,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    table_stride: tl.constexpr,
    PAGE: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    length = tl.load(lengths + i_n).to(tl.int64)
    p_o = o + (i_n * HV + i_hv) * V + o_v
    if length <= 0:
        tl.store(p_o, 0.0, mask=mask_v)
        return
    table = block_map + i_n * table_stride
    src = tl.load(table + cal_block_idx(length - 1, PAGE)).to(tl.int64)
    if src <= 0:
        tl.store(p_o, 0.0, mask=mask_v)
        return
    dst = tl.load(table + cal_block_idx(length, PAGE)).to(tl.int64)
    p_h0 = h0 + src * stride_init_state_token
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
    q_off = i_h * K + o_k
    k_off = (H * K) + i_h * K + o_k
    v_off = (2 * H * K) + i_hv * V + o_v
    b_q = tl.load(p_mixed + q_off, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_mixed + k_off, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_mixed + v_off, mask=mask_v, other=0).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    x = a_val + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_val = -tl.exp(A_log_val) * softplus_x
    beta_val = tl.sigmoid(b_val).to(b.dtype.element_ty).to(tl.float32)

    b_h *= exp(g_val)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= beta_val
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    p_ht = ht + dst * stride_final_state_token
    p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def packed_gdn_decode(mixed, a, b, alog, bias, state, table, lengths, page_size, bv=32):
    m = mixed.shape[0]
    hv, v, k = state.shape[1:]
    h = (mixed.shape[1] - hv * v) // (2 * k)
    assert (
        mixed.ndim == 2
        and mixed.stride(1)
        == a.stride(1)
        == b.stride(1)
        == table.stride(1)
        == lengths.stride(0)
        == 1
    )
    assert (
        mixed.shape[1] == 2 * h * k + hv * v
        and h > 0
        and hv % h == 0
        and a.shape == b.shape == (m, hv)
        and alog.numel() == bias.numel() == hv
    )
    assert state.stride(1) == v * k and state.stride(2) == k and state.stride(3) == 1
    out = torch.empty((m, 1, hv, v), device=mixed.device, dtype=mixed.dtype)
    _packed_gdn_block_decode[(triton.cdiv(v, bv), m * hv)](
        mixed,
        a,
        b,
        alog,
        bias,
        out,
        state,
        state,
        table,
        lengths,
        k**-0.5,
        mixed.stride(0),
        a.stride(0),
        b.stride(0),
        state.stride(0),
        state.stride(0),
        table.stride(0),
        page_size,
        h,
        hv,
        k,
        v,
        triton.next_power_of_2(k),
        bv,
        20.0,
        True,
        num_warps=1,
        num_stages=3,
    )
    return out
