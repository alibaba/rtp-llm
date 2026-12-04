"""Fused Triton kernels for ERNIE-5.5 mHC, RMSNorm, stream expand, and MultiMax."""

from __future__ import annotations

import functools
import math
import sys
import threading
import types
from typing import Any, Optional, Tuple

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import (gdc_launch_dependents as _gdc_launch_dependents, gdc_wait as _gdc_wait)

    _HAS_GDC = True
except ImportError:
    _HAS_GDC = False

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (has_deep_gemm, is_deep_gemm_e8m0_used)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (allocate_contiguous_fp8_scale,)
from rtp_llm.models_py.modules.ernie55.hc_kernels import hc_aux_ops as _hc_aux_ops
from rtp_llm.models_py.modules.ernie55.hc_kernels.hc_aux_ops import (_validate_aux_out, _flatten_streams_2d, _fmul_rn,
    _fadd_rn, _ernie_embed_stream_expand_kernel, ernie_embed_stream_expand, _ernie_multimax_1d_kernel,
    _ernie_multimax_2d_kernel, ernie_multimax, _ernie_mtp_embed_enorm_fp8_quant_kernel,
    ernie_mtp_embed_enorm_fp8_quant, _ernie_mtp_broadcast_add_kernel, ernie_mtp_broadcast_add,
    cast_f32_to_bf16_triton, _ernie_capture_aux_hidden_n4_kernel, _ernie_capture_aux_hidden_generic_kernel,
    ernie_capture_aux_hidden,
)

class _PendingAuxCapture:
    __slots__ = ("aux_buf", "aux_col_offset", "expected_next_mapping", "captured")

    def __init__(self, aux_buf: torch.Tensor, aux_col_offset: int, expected_next_mapping: torch.Tensor) -> None:
        self.aux_buf = aux_buf
        self.aux_col_offset = int(aux_col_offset)
        self.expected_next_mapping = expected_next_mapping
        self.captured = False

class _AuxCaptureLocal(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.pending: Optional[_PendingAuxCapture] = None

_AUX_CAPTURE_TLS = _AuxCaptureLocal()

class mhc_aux_capture_scope:
    """Bind an aux-hidden slot to the next matching ``ernie_mhc_post_pre_rmsnorm`` epilogue."""

    __slots__ = ("_pending", "_prev")

    def __init__(self, aux_buf: torch.Tensor, aux_col_offset: int, expected_next_mapping: torch.Tensor) -> None:
        self._pending = _PendingAuxCapture(aux_buf, aux_col_offset, expected_next_mapping)
        self._prev: Optional[_PendingAuxCapture] = None

    def __enter__(self) -> _PendingAuxCapture:
        self._prev = _AUX_CAPTURE_TLS.pending
        _AUX_CAPTURE_TLS.pending = self._pending
        return self._pending

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        _AUX_CAPTURE_TLS.pending = self._prev

@functools.cache
def _get_cuda_arch_major(device_index: int) -> int:
    return int(torch.cuda.get_device_capability(device_index)[0])

@functools.cache
def _is_sm103(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (10, 3)

@triton.jit
def _mhc_sinkhorn_n4(logits, SINKHORN_ITERS: tl.constexpr, HC_EPS: tl.constexpr):
    """Exact Sinkhorn-Knopp on [NP2, NP2] logits (hc.py:36-44 order)."""
    row_max = tl.max(logits, axis=1, keep_dims=True)
    mat = tl.exp(logits - row_max)
    row_sum = tl.sum(mat, axis=1, keep_dims=True)
    mat = mat / row_sum + HC_EPS
    col_sum = tl.sum(mat, axis=0, keep_dims=True)
    mat = mat / (col_sum + HC_EPS)
    for _ in tl.static_range(SINKHORN_ITERS - 1):
        row_sum = tl.sum(mat, axis=1, keep_dims=True)
        mat = mat / (row_sum + HC_EPS)
        col_sum = tl.sum(mat, axis=0, keep_dims=True)
        mat = mat / (col_sum + HC_EPS)
    return mat

@triton.jit
def _mhc_store_fp8_1x128(normed, fp8_out_ptr, scale_out_ptr, pid_t, c_offs, c_mask, fp8_stride_t, scale_stride_t,
    scale_stride_k, GP_BASE, QUANT_EPS: tl.constexpr, BLOCK_C: tl.constexpr, SCALE_UE8M0: tl.constexpr,
    NUM_GROUPS: tl.constexpr, NUM_PACKED: tl.constexpr, NUM_PACKED_PAD: tl.constexpr,
):
    """Quantize BF16 normed slice into 1x128 FP8 + packed UE8M0 / FP32 scales."""
    vals_f32 = tl.where(c_mask, normed.to(tl.float32), 0.0)
    vals_3d = tl.reshape(vals_f32, (NUM_PACKED_PAD, 4, 128))
    amax = tl.max(tl.abs(vals_3d), axis=2)
    raw_s = tl.maximum(amax, QUANT_EPS) * (1.0 / 448.0)
    scale_row_ptr = scale_out_ptr + pid_t * tl.cast(scale_stride_t, tl.int64)
    scale_k_st = tl.cast(scale_stride_k, tl.int64)
    if SCALE_UE8M0:
        s_bits = raw_s.to(tl.int32, bitcast=True)
        s_exp = (s_bits >> 23) & 0xFF
        s_mant = (s_bits & 0x7FFFFF) != 0
        ue8m0_exp = tl.minimum(tl.maximum(s_exp + s_mant.to(tl.int32), 1), 254)
        scale_inv = (ue8m0_exp << 23).to(tl.float32, bitcast=True)
        q_3d = tl.clamp(vals_3d / scale_inv[:, :, None], -448.0, 448.0).to(fp8_out_ptr.dtype.element_ty)
        q_1d = tl.reshape(q_3d, (BLOCK_C,))
        tl.store(fp8_out_ptr + pid_t * fp8_stride_t + c_offs, q_1d, mask=c_mask)
        gp_offs = GP_BASE + tl.arange(0, NUM_PACKED_PAD).to(tl.int64)
        g_idx = gp_offs[:, None] * 4 + tl.arange(0, 4)[None, :]
        exp_valid = tl.where(g_idx < NUM_GROUPS, ue8m0_exp, 0)
        shifts = tl.arange(0, 4)[None, :] * 8
        packed_s = tl.sum(exp_valid << shifts, axis=1).to(tl.int32)
        tl.store(scale_row_ptr + gp_offs * scale_k_st, packed_s, mask=gp_offs < NUM_PACKED)
    else:
        q_3d = tl.clamp(vals_3d / raw_s[:, :, None], -448.0, 448.0).to(fp8_out_ptr.dtype.element_ty)
        q_1d = tl.reshape(q_3d, (BLOCK_C,))
        tl.store(fp8_out_ptr + pid_t * fp8_stride_t + c_offs, q_1d, mask=c_mask)
        gp_offs = GP_BASE + tl.arange(0, NUM_PACKED_PAD).to(tl.int64)
        g_idx = gp_offs[:, None] * 4 + tl.arange(0, 4)[None, :]
        tl.store(scale_row_ptr + g_idx * scale_k_st, raw_s, mask=g_idx < NUM_GROUPS)

def pack_ernie_hc_alpha(alpha_pre: torch.Tensor, alpha_post: torch.Tensor, alpha_res: torch.Tensor, n: int = 4,
) -> torch.Tensor:
    """Pre-pack ERNIE mHC alphas into a contiguous FP32 ``[n^2 + 2*n]`` vector."""
    return torch.cat(
        [alpha_pre.to(torch.float32).reshape(-1).expand(n), alpha_post.to(torch.float32).reshape(-1).expand(n),
            alpha_res.to(torch.float32).reshape(-1).expand(n * n),
        ],
        dim=0,
    ).contiguous()

def _splitk_geometry(width: int, is_fp32_stream: bool = True) -> Tuple[int, int, int, int, int]:
    """Static Split-K tiling derived solely from model width ``n * dim`` and stream dtype (never ``T``)."""
    block_k = 128 if width >= 128 else max(16, triton.next_power_of_2(width))
    # target_k = 128 (one block_k step per split, 128 splits for width=16384):
    # measured 1.35-1.67x on the split-K + epilogue pair across T=16..1024
    # on SM103 (T=16: 16.6->10.0us, T=1024: 136.6->82.2us) — the extra
    # epilogue reduction over 128 partials is absorbed by the far better SM
    # coverage of the projection kernel (128 blocks vs 32).
    target_k = 128 if width >= 128 else max(16, triton.next_power_of_2(width))
    k_per_split = (target_k if width >= target_k else max(block_k, triton.next_power_of_2(width)))
    steps_per_split = k_per_split // block_k
    num_splits = triton.cdiv(width, k_per_split)
    num_splits_p2 = triton.next_power_of_2(num_splits)
    return block_k, k_per_split, steps_per_split, num_splits, num_splits_p2

@triton.jit(do_not_specialize=["num_tokens"])
def _mhc_proj_sumsq_splitk_kernel(x_ptr, map_ptr, partial_ptr, num_tokens, x_stride_t, map_stride_k, map_stride_m,
    K: tl.constexpr, M_OUT: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M_DOT: tl.constexpr,
    STEPS_PER_SPLIT: tl.constexpr, NUM_SPLITS: tl.constexpr, PARTIAL_STRIDE: tl.constexpr,
    X_IS_FP32: tl.constexpr = True,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < num_tokens
    m_offs = tl.arange(0, BLOCK_M_DOT)
    m_mask = m_offs < M_OUT

    k_base = pid_s * (STEPS_PER_SPLIT * BLOCK_K)
    raw_acc = tl.zeros((BLOCK_T, BLOCK_M_DOT), dtype=tl.float32)
    sq_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

    for step in tl.static_range(STEPS_PER_SPLIT):
        k_offs = k_base + step * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K

        x_ptrs = x_ptr + t_offs[:, None] * x_stride_t + k_offs[None, :]
        x_tile = tl.load(x_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

        w_ptrs = (map_ptr + k_offs[:, None] * map_stride_k + m_offs[None, :].to(tl.int64) * map_stride_m)
        w_tile = tl.load(w_ptrs, mask=k_mask[:, None] & m_mask[None, :], other=0.0).to(tl.float32)

        sq_acc += tl.sum(x_tile * x_tile, axis=1)
        raw_acc = tl.dot(x_tile, w_tile, raw_acc, input_precision="ieee")

    part_row_base = partial_ptr + (t_offs * NUM_SPLITS + pid_s) * PARTIAL_STRIDE
    tl.store(part_row_base[:, None] + m_offs[None, :], raw_acc, mask=t_mask[:, None] & m_mask[None, :])
    tl.store(part_row_base + M_OUT, sq_acc, mask=t_mask)

@triton.jit(do_not_specialize=["scale_stride_k", "aux_stride_t", "aux_col_offset"])
def _ernie_mhc_pre_epilogue_rmsnorm_kernel(x_ptr, partial_ptr, alpha_ptr, bias_ptr, gamma_ptr, normed_ptr,
    fp8_out_ptr, scale_out_ptr, h_post_ptr, h_res_ptr, aux_out_ptr, x_stride_t, normed_stride_t, fp8_stride_t,
    scale_stride_t, scale_stride_k, aux_stride_t, aux_col_offset, N: tl.constexpr, NP2: tl.constexpr,
    NNP2: tl.constexpr, DIM: tl.constexpr, M_MAP: tl.constexpr, NUM_SPLITS, NUM_SPLITS_P2: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr, SINKHORN_ITERS: tl.constexpr, INV_SQRT_K: tl.constexpr, INV_DIM: tl.constexpr,
    HC_EPS: tl.constexpr, NORM_EPS: tl.constexpr, QUANT_EPS: tl.constexpr, BLOCK_C: tl.constexpr,
    SINGLE_PASS: tl.constexpr, EMIT_FP8: tl.constexpr, SCALE_UE8M0: tl.constexpr, NUM_GROUPS: tl.constexpr,
    NUM_PACKED: tl.constexpr, NUM_PACKED_PAD: tl.constexpr, INV_N: tl.constexpr = 0.25,
    WRITE_AUX: tl.constexpr = False, WAIT_GDC: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    base_part = partial_ptr + pid * (NUM_SPLITS * PARTIAL_STRIDE)

    offs_s = tl.arange(0, NUM_SPLITS_P2)
    s_mask = offs_s < NUM_SPLITS
    offs_n = tl.arange(0, NP2)
    n_mask = offs_n < N
    sm_n_mask = s_mask[:, None] & n_mask[None, :]

    alpha_pre = tl.load(alpha_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    bias_pre = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    alpha_post = tl.load(alpha_ptr + N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    bias_post = tl.load(bias_ptr + N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    if WAIT_GDC:
        _gdc_wait()

    sq_parts = tl.load(base_part + offs_s * PARTIAL_STRIDE + M_MAP, mask=s_mask, other=0.0)
    sum_sq = tl.sum(sq_parts, axis=0)
    rms = tl.sqrt(sum_sq) * INV_SQRT_K
    r = 1.0 / (rms + HC_EPS)

    raw_pre = tl.sum(
        tl.load(base_part + offs_s[:, None] * PARTIAL_STRIDE + offs_n[None, :], mask=sm_n_mask, other=0.0),
        axis=0,
    )
    # REF/oracle pins the h_pre sigmoid offset to 1e-6 (hc.py h_eps),
    # independent of the configurable hc_eps used by sinkhorn/norm.
    h_pre = tl.sigmoid(r * raw_pre * alpha_pre + bias_pre) + 1e-6

    raw_post = tl.sum(
        tl.load(base_part + offs_s[:, None] * PARTIAL_STRIDE + (N + offs_n[None, :]), mask=sm_n_mask, other=0.0),
        axis=0,
    )
    h_post = 2.0 * tl.sigmoid(r * raw_post * alpha_post + bias_post)
    tl.store(h_post_ptr + pid * N + offs_n, h_post, mask=n_mask)

    # Sinkhorn-Knopp in registers (exact hc.py:36-44 order):
    #   matrix = logits.softmax(dim=-1) + eps
    #   matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    #   repeat (iters - 1): row_norm, col_norm
    if N == NP2:
        offs_nn = tl.arange(0, NNP2)
        raw_res_1d = tl.sum(
            tl.load(
                base_part + offs_s[:, None] * PARTIAL_STRIDE
                + (2 * N + offs_nn[None, :]), mask=s_mask[:, None], other=0.0,
            ),
            axis=0,
        )
        alpha_res_1d = tl.load(alpha_ptr + 2 * N + offs_nn).to(tl.float32)
        bias_res_1d = tl.load(bias_ptr + 2 * N + offs_nn).to(tl.float32)
        logits = tl.reshape(r * raw_res_1d * alpha_res_1d + bias_res_1d, (NP2, NP2))
        mat = _mhc_sinkhorn_n4(logits, SINKHORN_ITERS=SINKHORN_ITERS, HC_EPS=HC_EPS)
        tl.store(h_res_ptr + pid * NNP2 + offs_nn, tl.reshape(mat, (NNP2,)))
    else:
        r_idx = offs_n[:, None]
        c_idx = offs_n[None, :]
        nn_valid = (r_idx < N) & (c_idx < N)
        flat_idx = r_idx * N + c_idx
        raw_res = tl.zeros((NP2, NP2), dtype=tl.float32)
        for s in range(NUM_SPLITS):
            raw_res += tl.load(base_part + s * PARTIAL_STRIDE + 2 * N + flat_idx, mask=nn_valid, other=0.0)
        alpha_res = tl.load(alpha_ptr + 2 * N + flat_idx, mask=nn_valid, other=0.0).to(tl.float32)
        bias_res = tl.load(bias_ptr + 2 * N + flat_idx, mask=nn_valid, other=0.0).to(tl.float32)
        logits = tl.where(nn_valid, r * raw_res * alpha_res + bias_res, -float("inf"))
        row_max = tl.max(logits, axis=1, keep_dims=True)
        mat = tl.where(nn_valid, tl.exp(logits - row_max), 0.0)
        row_sum = tl.sum(mat, axis=1, keep_dims=True)
        mat = tl.where(nn_valid, mat / row_sum + HC_EPS, 0.0)
        col_sum = tl.sum(mat, axis=0, keep_dims=True)
        mat = tl.where(nn_valid, mat / (col_sum + HC_EPS), 0.0)
        for _ in tl.static_range(SINKHORN_ITERS - 1):
            row_sum = tl.sum(mat, axis=1, keep_dims=True)
            mat = tl.where(nn_valid, mat / (row_sum + HC_EPS), 0.0)
            col_sum = tl.sum(mat, axis=0, keep_dims=True)
            mat = tl.where(nn_valid, mat / (col_sum + HC_EPS), 0.0)
        tl.store(h_res_ptr + pid * (N * N) + flat_idx, mat, mask=nn_valid)

    # Stream aggregate + ErnieRMSNorm in registers (zero intermediate HBM tensor)
    x_row_ptr = x_ptr + pid * x_stride_t
    normed_row_ptr = normed_ptr + pid * normed_stride_t
    if SINGLE_PASS:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < DIM
        a = tl.zeros((BLOCK_C,), dtype=tl.float32)
        aux_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for i in tl.static_range(N):
            hp_i = tl.sum(tl.where(offs_n == i, h_pre, 0.0), axis=0)
            xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_first",
            ).to(tl.float32)
            a = _fadd_rn(a, _fmul_rn(hp_i, xi))
            if WRITE_AUX:
                aux_acc = _fadd_rn(aux_acc, xi)
        if WRITE_AUX:
            aux_val = (aux_acc * INV_N).to(aux_out_ptr.dtype.element_ty)
            tl.store(
                aux_out_ptr + pid * tl.cast(aux_stride_t, tl.int64)
                + tl.cast(aux_col_offset, tl.int64) + c_offs.to(tl.int64), aux_val, mask=c_mask,
            )
        a = tl.where(c_mask, a, 0.0)
        mean_sq = tl.sum(_fmul_rn(a, a), axis=0) * INV_DIM
        inv_rms = tl.rsqrt(mean_sq + NORM_EPS)
        gamma = tl.load(gamma_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        normed = _fmul_rn(_fmul_rn(a, inv_rms), gamma).to(normed_ptr.dtype.element_ty)
        tl.store(normed_row_ptr + c_offs, normed, mask=c_mask)
        if EMIT_FP8:
            _mhc_store_fp8_1x128(normed, fp8_out_ptr, scale_out_ptr, pid, c_offs, c_mask, fp8_stride_t,
                scale_stride_t, scale_stride_k, 0, QUANT_EPS=QUANT_EPS, BLOCK_C=BLOCK_C, SCALE_UE8M0=SCALE_UE8M0,
                NUM_GROUPS=NUM_GROUPS, NUM_PACKED=NUM_PACKED, NUM_PACKED_PAD=NUM_PACKED_PAD,
            )
    else:
        acc_sq = tl.zeros((), dtype=tl.float32)
        for c0 in range(0, DIM, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_offs < DIM
            a = tl.zeros((BLOCK_C,), dtype=tl.float32)
            aux_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for i in tl.static_range(N):
                hp_i = tl.sum(tl.where(offs_n == i, h_pre, 0.0), axis=0)
                xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                a = _fadd_rn(a, _fmul_rn(hp_i, xi))
                if WRITE_AUX:
                    aux_acc = _fadd_rn(aux_acc, xi)
            if WRITE_AUX:
                aux_val = (aux_acc * INV_N).to(aux_out_ptr.dtype.element_ty)
                tl.store(
                    aux_out_ptr + pid * tl.cast(aux_stride_t, tl.int64)
                    + tl.cast(aux_col_offset, tl.int64) + c_offs.to(tl.int64), aux_val, mask=c_mask,
                )
            acc_sq += tl.sum(_fmul_rn(a, a), axis=0)
        inv_rms = tl.rsqrt(acc_sq * INV_DIM + NORM_EPS)
        for c0 in range(0, DIM, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_offs < DIM
            a = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for i in tl.static_range(N):
                hp_i = tl.sum(tl.where(offs_n == i, h_pre, 0.0), axis=0)
                xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                a = _fadd_rn(a, _fmul_rn(hp_i, xi))
            gamma = tl.load(gamma_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            normed = _fmul_rn(_fmul_rn(a, inv_rms), gamma).to(normed_ptr.dtype.element_ty)
            tl.store(normed_row_ptr + c_offs, normed, mask=c_mask)

def _alloc_mhc_pre_outputs(device: torch.device, T: int, n: int, dim: int, ln_gamma_dtype: torch.dtype,
    emit_fp8_ue8m0: bool, dev_idx: int = -1,
) -> Tuple[bool, bool, bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    Optional[Tuple[torch.Tensor, torch.Tensor]],
]:
    """Allocate ``normed_out``, ``h_post_out``, ``h_res_out`` and optional FP8 prequant buffers."""
    single_pass = dim <= 4096 or dim == 5120
    dim_supports_fp8 = (dim >= 512 and dim % 128 == 0 and ((dim <= 4096 and (dim & (dim - 1)) == 0) or dim == 5120))
    can_emit_fp8 = False
    use_ue8m0 = False
    if (
        bool(emit_fp8_ue8m0) and single_pass and dim_supports_fp8 and ln_gamma_dtype == torch.bfloat16
        and device.type == "cuda" and torch.cuda.is_available() and has_deep_gemm()):
        resolved_idx = (
            dev_idx
            if dev_idx >= 0
            else (device.index if device.index is not None else torch.cuda.current_device())
        )
        if _get_cuda_arch_major(resolved_idx) >= 9:
            can_emit_fp8 = True
            use_ue8m0 = is_deep_gemm_e8m0_used()

    normed_out = torch.empty((T, dim), dtype=ln_gamma_dtype, device=device)
    h_post_out = torch.empty((T, n), dtype=torch.float32, device=device)
    h_res_out = torch.empty((T, n, n), dtype=torch.float32, device=device)
    if can_emit_fp8:
        fp8_out = torch.empty((T, dim), dtype=torch.float8_e4m3fn, device=device)
        scale_out = allocate_contiguous_fp8_scale(T, dim, device, 128, scale_ue8m0=use_ue8m0)
        prequant_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = (fp8_out, scale_out)
    else:
        fp8_out = normed_out
        scale_out = normed_out
        prequant_out = None
    return (single_pass, can_emit_fp8, use_ue8m0, normed_out, h_post_out, h_res_out, fp8_out, scale_out, prequant_out)

def ernie_mhc_pre_rmsnorm(x: torch.Tensor, mapping: torch.Tensor, alpha_vec: torch.Tensor, bias: torch.Tensor,
    ln_gamma: torch.Tensor, norm_eps: float = 1e-6, hc_eps: float = 1e-6, sinkhorn_iters: int = 20, n: int = 4,
    dim: int = 4096, *, emit_fp8_ue8m0: bool = False, quant_eps: float = 1e-10,
    aux_out: Optional[torch.Tensor] = None, aux_col_offset: int = 0,
):
    """Fused ERNIE mHC ``compute_mappings`` + ``aggregate`` + ``ErnieRMSNorm``."""
    width = n * dim
    m_map = n * n + 2 * n
    x_2d, lead_shape = _flatten_streams_2d(x, n, dim)
    T = x_2d.shape[0]
    if mapping.shape != (width, m_map):
        raise ValueError(f"mapping shape {tuple(mapping.shape)} != {(width, m_map)}")
    write_aux = aux_out is not None
    if write_aux:
        assert aux_out is not None
        _validate_aux_out(aux_out, T, dim, int(aux_col_offset), x.device)

    (single_pass, can_emit_fp8, use_ue8m0, normed_out, h_post_out, h_res_out, fp8_out, scale_out, prequant_out,
    ) = _alloc_mhc_pre_outputs(x.device, T, n, dim, ln_gamma.dtype, emit_fp8_ue8m0)

    if T == 0:
        base_ret = (normed_out.view(*lead_shape, dim), h_post_out.view(*lead_shape, n),
            h_res_out.view(*lead_shape, n, n),
        )
        return (*base_ret, prequant_out) if emit_fp8_ue8m0 else base_ret

    is_fp32_x = x_2d.dtype == torch.float32
    np2 = triton.next_power_of_2(n)
    block_c = max(16, triton.next_power_of_2(dim)) if single_pass else 4096
    num_warps_epilogue = 4
    num_groups = dim // 128 if can_emit_fp8 else 1
    num_packed = triton.cdiv(num_groups, 4) if can_emit_fp8 else 1
    num_packed_pad = block_c // 512 if can_emit_fp8 else 1
    aux_ptr_arg = aux_out if write_aux else normed_out
    aux_stride_arg = aux_out.stride(0) if write_aux else 0
    aux_col_arg = int(aux_col_offset) if write_aux else 0
    inv_n = 1.0 / float(n)

    block_k, _, steps_per_split, num_splits, num_splits_p2 = _splitk_geometry(width, is_fp32_stream=is_fp32_x)
    block_t = 16
    block_m_dot = max(16, triton.next_power_of_2(m_map))
    partial_stride = max(16, triton.next_power_of_2(m_map + 1))
    partial_buf = torch.empty((T, num_splits, partial_stride), dtype=torch.float32, device=x.device)

    grid_proj = (triton.cdiv(T, block_t), num_splits)
    _mhc_proj_sumsq_splitk_kernel[grid_proj](x_2d, mapping, partial_buf, T, x_2d.stride(0), mapping.stride(0),
        mapping.stride(1), K=width, M_OUT=m_map, BLOCK_T=block_t, BLOCK_K=block_k, BLOCK_M_DOT=block_m_dot,
        STEPS_PER_SPLIT=steps_per_split, NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride, X_IS_FP32=is_fp32_x,
        num_warps=4, num_stages=2,
    )

    _ernie_mhc_pre_epilogue_rmsnorm_kernel[(T,)](x_2d, partial_buf, alpha_vec, bias, ln_gamma, normed_out, fp8_out,
        scale_out, h_post_out, h_res_out, aux_ptr_arg, x_2d.stride(0), normed_out.stride(0),
        fp8_out.stride(0) if can_emit_fp8 else 0, scale_out.stride(0) if can_emit_fp8 else 0,
        scale_out.stride(1) if can_emit_fp8 else 0, aux_stride_arg, aux_col_arg, N=n, NP2=np2, NNP2=np2 * np2,
        DIM=dim, M_MAP=m_map, NUM_SPLITS=num_splits, NUM_SPLITS_P2=num_splits_p2, PARTIAL_STRIDE=partial_stride,
        SINKHORN_ITERS=sinkhorn_iters, INV_SQRT_K=1.0 / math.sqrt(width), INV_DIM=1.0 / float(dim),
        HC_EPS=float(hc_eps), NORM_EPS=float(norm_eps), QUANT_EPS=float(quant_eps), BLOCK_C=block_c,
        SINGLE_PASS=single_pass, EMIT_FP8=can_emit_fp8, SCALE_UE8M0=use_ue8m0, NUM_GROUPS=num_groups,
        NUM_PACKED=num_packed, NUM_PACKED_PAD=num_packed_pad, INV_N=inv_n, WRITE_AUX=write_aux,
        num_warps=num_warps_epilogue,
    )

    base_ret = (normed_out.view(*lead_shape, dim), h_post_out.view(*lead_shape, n), h_res_out.view(*lead_shape, n, n))
    return (*base_ret, prequant_out) if emit_fp8_ue8m0 else base_ret

@triton.jit
def _ernie_mhc_post_n4_kernel(x_ptr, h_res_ptr, h_post_ptr, y_ptr, out_ptr, x_stride_t, h_res_stride_t,
    h_post_stride_t, y_stride_t, out_stride_t, DIM: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < DIM

    x_base = x_ptr + pid_t * x_stride_t
    x0 = tl.load(x_base + 0 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + 1 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + 2 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    x3 = tl.load(x_base + 3 * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + pid_t * y_stride_t + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    hr_base = h_res_ptr + pid_t * h_res_stride_t
    hp_base = h_post_ptr + pid_t * h_post_stride_t
    out_base = out_ptr + pid_t * out_stride_t

    for j in tl.static_range(4):
        r0 = tl.load(hr_base + 0 * 4 + j).to(tl.float32)
        r1 = tl.load(hr_base + 1 * 4 + j).to(tl.float32)
        r2 = tl.load(hr_base + 2 * 4 + j).to(tl.float32)
        r3 = tl.load(hr_base + 3 * 4 + j).to(tl.float32)
        hp = tl.load(hp_base + j).to(tl.float32)
        mixed = _fadd_rn(_fadd_rn(_fadd_rn(_fmul_rn(r0, x0), _fmul_rn(r1, x1)), _fmul_rn(r2, x2)), _fmul_rn(r3, x3))
        val = _fadd_rn(_fmul_rn(hp, y), mixed)
        tl.store(out_base + j * DIM + c_offs, val.to(out_ptr.dtype.element_ty), mask=c_mask)

@triton.jit
def _ernie_mhc_post_generic_kernel(x_ptr, h_res_ptr, h_post_ptr, y_ptr, out_ptr, x_stride_t, h_res_stride_t,
    h_post_stride_t, y_stride_t, out_stride_t, N: tl.constexpr, NP2: tl.constexpr, DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < DIM
    i_offs = tl.arange(0, NP2)
    i_mask = i_offs < N

    x_base = x_ptr + pid_t * x_stride_t
    x_mat = tl.load(x_base + i_offs[:, None] * DIM + c_offs[None, :], mask=i_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    y = tl.load(y_ptr + pid_t * y_stride_t + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    hr_base = h_res_ptr + pid_t * h_res_stride_t
    hp_base = h_post_ptr + pid_t * h_post_stride_t
    out_base = out_ptr + pid_t * out_stride_t

    for j in tl.static_range(N):
        r_col = tl.load(hr_base + i_offs * N + j, mask=i_mask, other=0.0).to(tl.float32)
        hp = tl.load(hp_base + j).to(tl.float32)
        mixed = tl.sum(x_mat * r_col[:, None], axis=0)
        val = hp * y + mixed
        tl.store(out_base + j * DIM + c_offs, val.to(out_ptr.dtype.element_ty), mask=c_mask)

def ernie_mhc_post(x: torch.Tensor, h_res_f32: torch.Tensor, h_post_f32: torch.Tensor, sublayer_out: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused ERNIE mHC ``residual_update`` in 1 Triton launch (supports ``out=x``)."""
    n = h_post_f32.shape[-1]
    dim = sublayer_out.shape[-1]
    x_2d, _ = _flatten_streams_2d(x, n, dim)
    T = x_2d.shape[0]

    if out is None:
        out = torch.empty_like(x)
    elif out.shape != x.shape or (out.data_ptr() == x.data_ptr() and out.dtype != x.dtype):
        raise ValueError(f"out ({tuple(out.shape)}, {out.dtype}) incompatible with x ({tuple(x.shape)}, {x.dtype})")
    out_2d, _ = _flatten_streams_2d(out, n, dim)

    if T == 0:
        return out

    y_2d = sublayer_out.view(T, dim)
    hr_2d = h_res_f32.view(T, n * n)
    hp_2d = h_post_f32.view(T, n)

    block_c = 256 if dim >= 256 else max(16, triton.next_power_of_2(dim))
    grid = (T, triton.cdiv(dim, block_c))

    if n == 4:
        _ernie_mhc_post_n4_kernel[grid](x_2d, hr_2d, hp_2d, y_2d, out_2d, x_2d.stride(0), hr_2d.stride(0),
            hp_2d.stride(0), y_2d.stride(0), out_2d.stride(0), DIM=dim, BLOCK_C=block_c, num_warps=2,
        )
    else:
        np2 = triton.next_power_of_2(n)
        _ernie_mhc_post_generic_kernel[grid](x_2d, hr_2d, hp_2d, y_2d, out_2d, x_2d.stride(0), hr_2d.stride(0),
            hp_2d.stride(0), y_2d.stride(0), out_2d.stride(0), N=n, NP2=np2, DIM=dim, BLOCK_C=block_c, num_warps=4,
        )
    return out

@triton.jit(do_not_specialize=["num_tokens"])
def _ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel(x_ptr, h_res_ptr, h_post_ptr, y_ptr, out_ptr, map_ptr, partial_ptr,
    num_tokens, x_stride_t, h_res_stride_t, h_post_stride_t, y_stride_t, out_stride_t, map_stride_k, map_stride_m,
    DIM: tl.constexpr, M_OUT: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_M: tl.constexpr, NUM_SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr, USE_GDC: tl.constexpr = False,
):
    """SM103 Decode Stage-1 for tiny T: loads x/y once per (t, c_blk) across all 4 streams."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < DIM
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_OUT

    x_base = x_ptr + pid_t * x_stride_t + c_offs
    x0 = tl.load(x_base + 0 * DIM, mask=c_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x1 = tl.load(x_base + 1 * DIM, mask=c_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x2 = tl.load(x_base + 2 * DIM, mask=c_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    x3 = tl.load(x_base + 3 * DIM, mask=c_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    yv = tl.load(y_ptr + pid_t * y_stride_t + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )

    hr_base = h_res_ptr + pid_t * h_res_stride_t
    hp_base = h_post_ptr + pid_t * h_post_stride_t
    out_base = out_ptr + pid_t * out_stride_t + c_offs

    sq_acc = tl.zeros((), dtype=tl.float32)
    raw_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for j in tl.static_range(4):
        r0 = tl.load(hr_base + 0 * 4 + j, cache_modifier=".ca").to(tl.float32)
        r1 = tl.load(hr_base + 1 * 4 + j, cache_modifier=".ca").to(tl.float32)
        r2 = tl.load(hr_base + 2 * 4 + j, cache_modifier=".ca").to(tl.float32)
        r3 = tl.load(hr_base + 3 * 4 + j, cache_modifier=".ca").to(tl.float32)
        hp = tl.load(hp_base + j, cache_modifier=".ca").to(tl.float32)
        mixed = _fadd_rn(_fadd_rn(_fadd_rn(_fmul_rn(r0, x0), _fmul_rn(r1, x1)), _fmul_rn(r2, x2)), _fmul_rn(r3, x3))
        val_out = _fadd_rn(_fmul_rn(hp, yv), mixed).to(out_ptr.dtype.element_ty)
        tl.store(out_base + j * DIM, val_out, mask=c_mask)

        vj = tl.where(c_mask, val_out.to(tl.float32), 0.0)
        sq_acc += tl.sum(vj * vj, axis=0)
        k_offs = j * DIM + c_offs
        w_tile = tl.load(
            map_ptr + k_offs[:, None] * map_stride_k
            + m_offs[None, :].to(tl.int64) * map_stride_m, mask=c_mask[:, None] & m_mask[None, :], other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        raw_acc += tl.sum(vj[:, None] * w_tile, axis=0)

    part_row = partial_ptr + (pid_t * NUM_SPLITS + pid_c) * PARTIAL_STRIDE
    tl.store(part_row + m_offs, raw_acc, mask=m_mask)
    tl.store(part_row + M_OUT, sq_acc)
    if USE_GDC:
        _gdc_launch_dependents()

@triton.jit(do_not_specialize=["num_tokens"])
def _ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel(x_ptr, h_res_ptr, h_post_ptr, y_ptr, out_ptr, map_ptr, partial_ptr,
    num_tokens, x_stride_t, h_res_stride_t, h_post_stride_t, y_stride_t, out_stride_t, map_stride_k, map_stride_m,
    DIM: tl.constexpr, M_OUT: tl.constexpr, BLOCK_T: tl.constexpr, STEP_C: tl.constexpr, SPLIT_C: tl.constexpr,
    BLOCK_M: tl.constexpr, NUM_SPLITS: tl.constexpr, PARTIAL_STRIDE: tl.constexpr, BF16_TERMS: tl.constexpr = 3,
    USE_GDC: tl.constexpr = False,
):
    """SM103 fused mHC residual_update + BF16-split Tensor Core Split-K projection & sum(x^2)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < num_tokens
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_OUT

    hr_base = h_res_ptr + t_offs * h_res_stride_t
    hp_base = h_post_ptr + t_offs * h_post_stride_t
    acc_hi = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_T, BLOCK_M), dtype=tl.float32)
    sq_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

    c_start = pid_s * SPLIT_C
    for c0 in range(0, SPLIT_C, STEP_C):
        c_offs = c_start + c0 + tl.arange(0, STEP_C).to(tl.int64)
        c_mask = c_offs < DIM
        tc_mask = t_mask[:, None] & c_mask[None, :]

        x_base = x_ptr + t_offs[:, None] * x_stride_t + c_offs[None, :]
        x0 = tl.load(x_base + 0 * DIM, mask=tc_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_base + 1 * DIM, mask=tc_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_base + 2 * DIM, mask=tc_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x3 = tl.load(x_base + 3 * DIM, mask=tc_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        yv = tl.load(y_ptr + t_offs[:, None] * y_stride_t + c_offs[None, :], mask=tc_mask, other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        out_base = out_ptr + t_offs[:, None] * out_stride_t + c_offs[None, :]

        for j in tl.static_range(4):
            r0 = tl.load(hr_base + 0 * 4 + j, mask=t_mask, other=0.0, cache_modifier=".ca").to(tl.float32)[:, None]
            r1 = tl.load(hr_base + 1 * 4 + j, mask=t_mask, other=0.0, cache_modifier=".ca").to(tl.float32)[:, None]
            r2 = tl.load(hr_base + 2 * 4 + j, mask=t_mask, other=0.0, cache_modifier=".ca").to(tl.float32)[:, None]
            r3 = tl.load(hr_base + 3 * 4 + j, mask=t_mask, other=0.0, cache_modifier=".ca").to(tl.float32)[:, None]
            hp = tl.load(hp_base + j, mask=t_mask, other=0.0, cache_modifier=".ca").to(tl.float32)[:, None]
            mixed = _fadd_rn(_fadd_rn(_fadd_rn(_fmul_rn(r0, x0), _fmul_rn(r1, x1)), _fmul_rn(r2, x2)),
                _fmul_rn(r3, x3),
            )
            val_out = _fadd_rn(_fmul_rn(hp, yv), mixed).to(out_ptr.dtype.element_ty)
            tl.store(out_base + j * DIM, val_out, mask=tc_mask)

            vj = tl.where(tc_mask, val_out.to(tl.float32), 0.0)
            sq_acc += tl.sum(vj * vj, axis=1)
            k_offs = j * DIM + c_offs
            w_tile = tl.load(
                map_ptr + k_offs[:, None] * map_stride_k
                + m_offs[None, :].to(tl.int64) * map_stride_m, mask=c_mask[:, None] & m_mask[None, :], other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            v0 = vj.to(tl.bfloat16)
            v1 = (vj - v0.to(tl.float32)).to(tl.bfloat16)
            w0 = w_tile.to(tl.bfloat16)
            w1 = (w_tile - w0.to(tl.float32)).to(tl.bfloat16)
            acc_hi = tl.dot(v0, w0, acc_hi)
            acc_lo = tl.dot(v0, w1, acc_lo)
            acc_lo = tl.dot(v1, w0, acc_lo)
            if BF16_TERMS >= 3:
                v2 = (vj - v0.to(tl.float32) - v1.to(tl.float32)).to(tl.bfloat16)
                w2 = (w_tile - w0.to(tl.float32) - w1.to(tl.float32)).to(tl.bfloat16)
                acc_lo = tl.dot(v1, w1, acc_lo)
                acc_lo = tl.dot(v2, w0, acc_lo)
                acc_lo = tl.dot(v0, w2, acc_lo)

    raw_acc = acc_hi + acc_lo
    part_row = partial_ptr + (t_offs * NUM_SPLITS + pid_s) * PARTIAL_STRIDE
    tl.store(part_row[:, None] + m_offs[None, :], raw_acc, mask=t_mask[:, None] & m_mask[None, :])
    tl.store(part_row + M_OUT, sq_acc, mask=t_mask)
    if USE_GDC:
        _gdc_launch_dependents()

_PREFILL_STREAM_BLOCK_T = 16

_PREFILL_STREAM_BLOCK_C = 128

_PREFILL_STREAM_WARPS = 4

_PREFILL_STREAM_STAGES = 3

_PREFILL_TWOPASS_FP32_MIN_T = 16384

def pack_ernie_hc_mapping_bmm(mapping: torch.Tensor) -> torch.Tensor:
    """Pre-pack an fp32 mHC mapping ``[K, M_OUT]`` into a BF16 bmm operand."""
    if mapping.ndim != 2 or not mapping.is_cuda:
        raise ValueError(f"mapping must be 2D CUDA tensor, got shape={tuple(mapping.shape)} on {mapping.device}")
    w0 = mapping.to(torch.bfloat16)
    w1 = (mapping - w0.to(torch.float32)).to(torch.bfloat16)
    return torch.cat([w0, w1], dim=1).contiguous()

@triton.jit(do_not_specialize=["num_tokens"])
def _ernie_mhc_post_residual_sumsq_n4_kernel(x_ptr, h_res_ptr, h_post_ptr, y_ptr, out_ptr, sq_ptr, num_tokens,
    x_stride_t, h_res_stride_t, h_post_stride_t, y_stride_t, out_stride_t, SQ_STRIDE: tl.constexpr, DIM: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr, USE_GDC: tl.constexpr = False,
):
    """SM103 prefill Stage-1 pass A (two-pass): streaming residual update."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < num_tokens
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < DIM
    tc_mask = t_mask[:, None] & c_mask[None, :]

    x_base = x_ptr + t_offs[:, None] * x_stride_t + c_offs[None, :]
    x0 = tl.load(x_base + 0 * DIM, mask=tc_mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + 1 * DIM, mask=tc_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + 2 * DIM, mask=tc_mask, other=0.0).to(tl.float32)
    x3 = tl.load(x_base + 3 * DIM, mask=tc_mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + t_offs[:, None] * y_stride_t + c_offs[None, :], mask=tc_mask, other=0.0).to(tl.float32)

    hr_base = h_res_ptr + t_offs * h_res_stride_t
    hp_base = h_post_ptr + t_offs * h_post_stride_t
    out_base = out_ptr + t_offs[:, None] * out_stride_t + c_offs[None, :]
    sq_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

    for j in tl.static_range(4):
        r0 = tl.load(hr_base + 0 * 4 + j, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        r1 = tl.load(hr_base + 1 * 4 + j, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        r2 = tl.load(hr_base + 2 * 4 + j, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        r3 = tl.load(hr_base + 3 * 4 + j, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        hp = tl.load(hp_base + j, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        mixed = _fadd_rn(_fadd_rn(_fadd_rn(_fmul_rn(r0, x0), _fmul_rn(r1, x1)), _fmul_rn(r2, x2)), _fmul_rn(r3, x3))
        val_out = _fadd_rn(_fmul_rn(hp, yv), mixed).to(out_ptr.dtype.element_ty)
        tl.store(out_base + j * DIM, val_out, mask=tc_mask)
        vj = tl.where(tc_mask, val_out.to(tl.float32), 0.0)
        sq_acc += tl.sum(vj * vj, axis=1)

    sq_row = sq_ptr + t_offs * SQ_STRIDE + pid_c
    tl.store(sq_row, sq_acc, mask=t_mask)
    if USE_GDC:
        _gdc_launch_dependents()

@triton.jit(do_not_specialize=["scale_stride_k", "aux_stride_t", "aux_col_offset"])
def _ernie_mhc_pre_rawsq_epilogue_rmsnorm_kernel(x_ptr, raw_ptr, sq_ptr, alpha_ptr, bias_ptr, gamma_ptr, normed_ptr,
    fp8_out_ptr, scale_out_ptr, h_post_ptr, h_res_ptr, aux_out_ptr, x_stride_t, raw_stride_t, normed_stride_t,
    fp8_stride_t, scale_stride_t, scale_stride_k, aux_stride_t, aux_col_offset, N: tl.constexpr, NP2: tl.constexpr,
    NNP2: tl.constexpr, DIM: tl.constexpr, M_MAP: tl.constexpr, NUM_SQ: tl.constexpr, NUM_SQ_P2: tl.constexpr,
    PAIRED_RAW: tl.constexpr, SINKHORN_ITERS: tl.constexpr, INV_SQRT_K: tl.constexpr, INV_DIM: tl.constexpr,
    HC_EPS: tl.constexpr, NORM_EPS: tl.constexpr, QUANT_EPS: tl.constexpr, BLOCK_C: tl.constexpr,
    EMIT_FP8: tl.constexpr, SCALE_UE8M0: tl.constexpr, NUM_GROUPS: tl.constexpr, NUM_PACKED: tl.constexpr,
    NUM_PACKED_PAD: tl.constexpr, INV_N: tl.constexpr = 0.25, WRITE_AUX: tl.constexpr = False,
):
    """Two-pass epilogue: raw from the cuBLAS GEMM output + sq from the stream kernel."""
    pid = tl.program_id(0).to(tl.int64)
    raw_base = raw_ptr + pid * raw_stride_t

    offs_sq = tl.arange(0, NUM_SQ_P2)
    sq_parts = tl.load(sq_ptr + pid * NUM_SQ + offs_sq, mask=offs_sq < NUM_SQ, other=0.0)
    sum_sq = tl.sum(sq_parts, axis=0)
    rms = tl.sqrt(sum_sq) * INV_SQRT_K
    r = 1.0 / (rms + HC_EPS)

    offs_n = tl.arange(0, NP2)
    n_mask = offs_n < N

    raw_pre = tl.load(raw_base + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    raw_post = tl.load(raw_base + N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    if PAIRED_RAW:
        raw_pre += tl.load(raw_base + M_MAP + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        raw_post += tl.load(raw_base + M_MAP + N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    alpha_pre = tl.load(alpha_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    bias_pre = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    alpha_post = tl.load(alpha_ptr + N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    bias_post = tl.load(bias_ptr + N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    h_pre = tl.sigmoid(r * raw_pre * alpha_pre + bias_pre) + 1e-6
    h_post = 2.0 * tl.sigmoid(r * raw_post * alpha_post + bias_post)
    tl.store(h_post_ptr + pid * N + offs_n, h_post, mask=n_mask)

    offs_nn = tl.arange(0, NNP2)
    raw_res_1d = tl.load(raw_base + 2 * N + offs_nn).to(tl.float32)
    if PAIRED_RAW:
        raw_res_1d += tl.load(raw_base + M_MAP + 2 * N + offs_nn).to(tl.float32)
    alpha_res_1d = tl.load(alpha_ptr + 2 * N + offs_nn).to(tl.float32)
    bias_res_1d = tl.load(bias_ptr + 2 * N + offs_nn).to(tl.float32)
    logits = tl.reshape(r * raw_res_1d * alpha_res_1d + bias_res_1d, (NP2, NP2))
    mat = _mhc_sinkhorn_n4(logits, SINKHORN_ITERS=SINKHORN_ITERS, HC_EPS=HC_EPS)
    tl.store(h_res_ptr + pid * NNP2 + offs_nn, tl.reshape(mat, (NNP2,)))

    x_row_ptr = x_ptr + pid * x_stride_t
    c_offs = tl.arange(0, BLOCK_C)
    c_mask = c_offs < DIM
    a = tl.zeros((BLOCK_C,), dtype=tl.float32)
    aux_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for i in tl.static_range(N):
        hp_i = tl.sum(tl.where(offs_n == i, h_pre, 0.0), axis=0)
        xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0, cache_modifier=".ca").to(tl.float32)
        a = _fadd_rn(a, _fmul_rn(hp_i, xi))
        if WRITE_AUX:
            aux_acc = _fadd_rn(aux_acc, xi)
    if WRITE_AUX:
        aux_val = (aux_acc * INV_N).to(aux_out_ptr.dtype.element_ty)
        tl.store(
            aux_out_ptr + pid * tl.cast(aux_stride_t, tl.int64)
            + tl.cast(aux_col_offset, tl.int64) + c_offs.to(tl.int64), aux_val, mask=c_mask,
        )
    a = tl.where(c_mask, a, 0.0)
    mean_sq = tl.sum(_fmul_rn(a, a), axis=0) * INV_DIM
    inv_rms = tl.rsqrt(mean_sq + NORM_EPS)
    gamma = tl.load(gamma_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    normed = _fmul_rn(_fmul_rn(a, inv_rms), gamma).to(normed_ptr.dtype.element_ty)
    tl.store(normed_ptr + pid * normed_stride_t + c_offs, normed, mask=c_mask)
    if EMIT_FP8:
        _mhc_store_fp8_1x128(normed, fp8_out_ptr, scale_out_ptr, pid, c_offs, c_mask, fp8_stride_t, scale_stride_t,
            scale_stride_k, 0, QUANT_EPS=QUANT_EPS, BLOCK_C=BLOCK_C, SCALE_UE8M0=SCALE_UE8M0, NUM_GROUPS=NUM_GROUPS,
            NUM_PACKED=NUM_PACKED, NUM_PACKED_PAD=NUM_PACKED_PAD,
        )

def _launch_sm103_post_pre_rmsnorm(x_2d: torch.Tensor, hr_2d: torch.Tensor, hp_2d: torch.Tensor, y_2d: torch.Tensor,
    out_2d: torch.Tensor, next_mapping: torch.Tensor, next_alpha_vec: torch.Tensor, next_bias: torch.Tensor,
    next_ln_gamma: torch.Tensor, normed_out: torch.Tensor, fp8_out: torch.Tensor, scale_out: torch.Tensor,
    h_post_out: torch.Tensor, h_res_out: torch.Tensor, aux_ptr_arg: torch.Tensor, aux_stride_arg: int,
    aux_col_arg: int, *, T: int, n: int, dim: int, m_map: int, norm_eps: float, hc_eps: float, sinkhorn_iters: int,
    quant_eps: float, single_pass: bool, can_emit_fp8: bool, use_ue8m0: bool, write_aux: bool,
    next_mapping_bmm: Optional[torch.Tensor] = None, use_pdl: bool = False,
) -> None:
    """SM103 fused post+pre+rmsnorm dispatch across tiny decode, medium decode, and prefill."""
    width = n * dim
    inv_n = 1.0 / float(n)
    block_m = max(16, triton.next_power_of_2(m_map))
    partial_stride = max(16, triton.next_power_of_2(m_map + 1))
    use_pdl = bool(_HAS_GDC and use_pdl)

    bf16_terms = 3 if out_2d.dtype == torch.float32 else 2
    sq_buf: Optional[torch.Tensor] = None
    raw_buf: Optional[torch.Tensor] = None
    use_bmm = False

    if T <= 8:
        block_c_fma = 32 if dim % 32 == 0 else max(16, triton.next_power_of_2(dim))
        num_splits = triton.cdiv(dim, block_c_fma)
        partial_buf = torch.empty((T, num_splits, partial_stride), dtype=torch.float32, device=x_2d.device)
        # Stage-1 kernels read predecessor sublayer outputs before any _gdc_wait();
        # only trigger dependents for Stage-2 without enabling consumer-side launch_pdl here.
        _ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel[(T, num_splits)](x_2d, hr_2d, hp_2d, y_2d, out_2d,
            next_mapping, partial_buf, T, x_2d.stride(0), hr_2d.stride(0), hp_2d.stride(0), y_2d.stride(0),
            out_2d.stride(0), next_mapping.stride(0), next_mapping.stride(1), DIM=dim, M_OUT=m_map,
            BLOCK_C=block_c_fma, BLOCK_M=block_m, NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride,
            USE_GDC=use_pdl, num_warps=1 if block_c_fma <= 32 else 2,
        )
    elif T <= 256:
        block_t = 16
        step_c = 32
        split_c = 32
        num_splits = dim // split_c
        partial_buf = torch.empty((T, num_splits, partial_stride), dtype=torch.float32, device=x_2d.device)
        _ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel[(triton.cdiv(T, block_t), num_splits)](x_2d, hr_2d, hp_2d, y_2d,
            out_2d, next_mapping, partial_buf, T, x_2d.stride(0), hr_2d.stride(0), hp_2d.stride(0), y_2d.stride(0),
            out_2d.stride(0), next_mapping.stride(0), next_mapping.stride(1), DIM=dim, M_OUT=m_map, BLOCK_T=block_t,
            STEP_C=step_c, SPLIT_C=split_c, BLOCK_M=block_m, NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride,
            BF16_TERMS=bf16_terms, USE_GDC=use_pdl, num_warps=4, num_stages=1,
        )
    else:
        use_bmm = (
            next_mapping_bmm is not None and n == 4 and m_map == 24 and out_2d.dtype == torch.bfloat16
            and out_2d.is_contiguous() and (dim <= 4096 or dim == 5120) and dim % _PREFILL_STREAM_BLOCK_C == 0)
        use_sgemm = (
            not use_bmm and n == 4 and m_map == 24 and out_2d.dtype == torch.float32
            and out_2d.is_contiguous() and x_2d.stride(1) == 1
            and (dim <= 4096 or dim == 5120) and dim % _PREFILL_STREAM_BLOCK_C == 0
            and T >= _PREFILL_TWOPASS_FP32_MIN_T
        )
        if use_bmm or use_sgemm:
            ncb = dim // _PREFILL_STREAM_BLOCK_C
            sq_buf = torch.empty((T, ncb), dtype=torch.float32, device=x_2d.device)
            _ernie_mhc_post_residual_sumsq_n4_kernel[
                (triton.cdiv(T, _PREFILL_STREAM_BLOCK_T), ncb)
            ](x_2d, hr_2d, hp_2d, y_2d, out_2d, sq_buf, T, x_2d.stride(0), hr_2d.stride(0), hp_2d.stride(0),
                y_2d.stride(0), out_2d.stride(0), SQ_STRIDE=ncb, DIM=dim, BLOCK_T=_PREFILL_STREAM_BLOCK_T,
                BLOCK_C=_PREFILL_STREAM_BLOCK_C, USE_GDC=use_pdl, num_warps=_PREFILL_STREAM_WARPS,
                num_stages=_PREFILL_STREAM_STAGES,
            )
            if use_bmm:
                assert next_mapping_bmm is not None
                raw_buf = torch.empty((T, 2 * m_map), dtype=torch.float32, device=x_2d.device)
                torch.bmm(out_2d.view(1, T, n * dim), next_mapping_bmm.view(1, n * dim, 2 * m_map),
                    out_dtype=torch.float32, out=raw_buf.view(1, T, 2 * m_map),
                )
            else:
                raw_buf = torch.empty((T, m_map), dtype=torch.float32, device=x_2d.device)
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    torch.mm(out_2d, next_mapping, out=raw_buf)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            num_splits = ncb
        else:
            block_t = 16
            step_c = 32
            num_splits = 8 if (dim >= 1024 and dim % 256 == 0) else 4
            split_c = dim // num_splits
            partial_buf = torch.empty((T, num_splits, partial_stride), dtype=torch.float32, device=x_2d.device)
            _ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel[
                (triton.cdiv(T, block_t), num_splits)
            ](x_2d, hr_2d, hp_2d, y_2d, out_2d, next_mapping, partial_buf, T, x_2d.stride(0), hr_2d.stride(0),
                hp_2d.stride(0), y_2d.stride(0), out_2d.stride(0), next_mapping.stride(0), next_mapping.stride(1),
                DIM=dim, M_OUT=m_map, BLOCK_T=block_t, STEP_C=step_c, SPLIT_C=split_c, BLOCK_M=block_m,
                NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride, BF16_TERMS=bf16_terms, USE_GDC=use_pdl,
                num_warps=4, num_stages=1,
            )

    np2 = triton.next_power_of_2(n)
    num_splits_p2 = triton.next_power_of_2(num_splits)

    if sq_buf is not None:
        # Two-pass epilogue: raw/sq come from the cuBLAS GEMM and the
        # streaming kernel instead of the fused kernel's partial buffer.
        num_groups = dim // 128 if can_emit_fp8 else 1
        num_packed = triton.cdiv(num_groups, 4) if can_emit_fp8 else 1
        block_c_epi = max(16, triton.next_power_of_2(dim))
        num_packed_pad = block_c_epi // 512 if can_emit_fp8 else 1
        _ernie_mhc_pre_rawsq_epilogue_rmsnorm_kernel[(T,)](out_2d, raw_buf, sq_buf, next_alpha_vec, next_bias,
            next_ln_gamma, normed_out, fp8_out, scale_out, h_post_out, h_res_out, aux_ptr_arg, out_2d.stride(0),
            raw_buf.stride(0), normed_out.stride(0), fp8_out.stride(0) if can_emit_fp8 else 0,
            scale_out.stride(0) if can_emit_fp8 else 0, scale_out.stride(1) if can_emit_fp8 else 0, aux_stride_arg,
            aux_col_arg, N=n, NP2=np2, NNP2=np2 * np2, DIM=dim, M_MAP=m_map, NUM_SQ=num_splits,
            NUM_SQ_P2=num_splits_p2, PAIRED_RAW=use_bmm, SINKHORN_ITERS=sinkhorn_iters,
            INV_SQRT_K=1.0 / math.sqrt(width), INV_DIM=1.0 / float(dim), HC_EPS=float(hc_eps),
            NORM_EPS=float(norm_eps), QUANT_EPS=float(quant_eps), BLOCK_C=block_c_epi, EMIT_FP8=can_emit_fp8,
            SCALE_UE8M0=use_ue8m0, NUM_GROUPS=num_groups, NUM_PACKED=num_packed, NUM_PACKED_PAD=num_packed_pad,
            INV_N=inv_n, WRITE_AUX=write_aux, num_warps=4,
        )
        return

    num_groups = dim // 128 if can_emit_fp8 else 1
    num_packed = triton.cdiv(num_groups, 4) if can_emit_fp8 else 1

    block_c_epi = max(16, triton.next_power_of_2(dim)) if single_pass else 4096
    num_packed_pad = block_c_epi // 512 if can_emit_fp8 else 1
    epi_warps = 4
    _ernie_mhc_pre_epilogue_rmsnorm_kernel[(T,)](out_2d, partial_buf, next_alpha_vec, next_bias, next_ln_gamma,
        normed_out, fp8_out, scale_out, h_post_out, h_res_out, aux_ptr_arg, out_2d.stride(0), normed_out.stride(0),
        fp8_out.stride(0) if can_emit_fp8 else 0, scale_out.stride(0) if can_emit_fp8 else 0,
        scale_out.stride(1) if can_emit_fp8 else 0, aux_stride_arg, aux_col_arg, N=n, NP2=np2, NNP2=np2 * np2,
        DIM=dim, M_MAP=m_map, NUM_SPLITS=num_splits, NUM_SPLITS_P2=num_splits_p2, PARTIAL_STRIDE=partial_stride,
        SINKHORN_ITERS=sinkhorn_iters, INV_SQRT_K=1.0 / math.sqrt(width), INV_DIM=1.0 / float(dim),
        HC_EPS=float(hc_eps), NORM_EPS=float(norm_eps), QUANT_EPS=float(quant_eps), BLOCK_C=block_c_epi,
        SINGLE_PASS=single_pass, EMIT_FP8=can_emit_fp8, SCALE_UE8M0=use_ue8m0, NUM_GROUPS=num_groups,
        NUM_PACKED=num_packed, NUM_PACKED_PAD=num_packed_pad, INV_N=inv_n, WRITE_AUX=write_aux, WAIT_GDC=use_pdl,
        num_warps=epi_warps, launch_pdl=use_pdl,
    )

def ernie_mhc_post_pre_rmsnorm(x: torch.Tensor, h_res_f32: torch.Tensor, h_post_f32: torch.Tensor,
    sublayer_out: torch.Tensor, next_mapping: torch.Tensor, next_alpha_vec: torch.Tensor, next_bias: torch.Tensor,
    next_ln_gamma: torch.Tensor, *, out: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None,
    norm_eps: float = 1e-6, hc_eps: float = 1e-6, sinkhorn_iters: int = 20, n: int = 4, dim: int = 4096,
    emit_fp8_ue8m0: bool = False, quant_eps: float = 1e-10, next_mapping_bmm: Optional[torch.Tensor] = None,
    aux_out: Optional[torch.Tensor] = None, aux_col_offset: int = 0,
):
    """Fused ``ernie_mhc_post`` + next sublayer ``ernie_mhc_pre_rmsnorm``."""
    target_dtype = out_dtype if out_dtype is not None else x.dtype
    x_2d, lead_shape = _flatten_streams_2d(x, n, dim)
    T = x_2d.shape[0]
    width = n * dim
    m_map = n * n + 2 * n

    if aux_out is None:
        pending = _AUX_CAPTURE_TLS.pending
        if (
            pending is not None and not pending.captured
            and pending.expected_next_mapping is next_mapping and x.is_cuda
            and pending.aux_buf.is_cuda and pending.aux_buf.ndim == 2
            and pending.aux_buf.stride(1) == 1 and int(pending.aux_buf.shape[0]) >= T
            and pending.aux_col_offset >= 0 and int(pending.aux_buf.shape[1]) >= pending.aux_col_offset + dim):
            aux_out = pending.aux_buf
            aux_col_offset = pending.aux_col_offset
            pending.captured = True
    write_aux = aux_out is not None
    if write_aux:
        assert aux_out is not None
        _validate_aux_out(aux_out, T, dim, int(aux_col_offset), x.device)

    # Check if we can safely run the non-aliasing fused kernels.
    out_aliases_x = out is not None and out.data_ptr() == x.data_ptr()
    dev_idx = -1
    is_sm103_dev = False
    if x.is_cuda:
        dev_idx = (x.device.index if x.device.index is not None else torch.cuda.current_device())
        is_sm103_dev = _is_sm103(dev_idx)

    fuse_decode_max_t = 512 if x_2d.dtype == torch.float32 else 1024
    can_fuse_decode = (
        not out_aliases_x and x.is_cuda and n == 4 and dim >= 128
        and dim % 128 == 0 and 0 < T <= fuse_decode_max_t and next_mapping.shape == (width, m_map))
    can_fuse_sm103_prefill = (
        not can_fuse_decode and not out_aliases_x and x.is_cuda and n == 4
        and dim >= 128 and dim % 128 == 0 and T > fuse_decode_max_t and next_mapping.shape == (width, m_map))
    if not can_fuse_decode and not can_fuse_sm103_prefill:
        dst = (
            out
            if out is not None
            else (x if x.dtype == target_dtype else torch.empty_like(x, dtype=target_dtype))
        )
        x_new = ernie_mhc_post(x, h_res_f32, h_post_f32, sublayer_out, out=dst)
        pre_ret = ernie_mhc_pre_rmsnorm(x_new, next_mapping, next_alpha_vec, next_bias, next_ln_gamma,
            norm_eps=norm_eps, hc_eps=hc_eps, sinkhorn_iters=sinkhorn_iters, n=n, dim=dim,
            emit_fp8_ue8m0=emit_fp8_ue8m0, quant_eps=quant_eps, aux_out=aux_out, aux_col_offset=aux_col_offset,
        )
        return (x_new, *pre_ret)

    x_new = out if out is not None else torch.empty_like(x, dtype=target_dtype)
    out_2d, _ = _flatten_streams_2d(x_new, n, dim)
    y_2d = sublayer_out.view(T, dim)
    hr_2d = h_res_f32.view(T, n * n)
    hp_2d = h_post_f32.view(T, n)

    (single_pass, can_emit_fp8, use_ue8m0, normed_out, h_post_out, h_res_out, fp8_out, scale_out, prequant_out,
    ) = _alloc_mhc_pre_outputs(x.device, T, n, dim, next_ln_gamma.dtype, emit_fp8_ue8m0, dev_idx=dev_idx)
    aux_ptr_arg = aux_out if write_aux else normed_out
    aux_stride_arg = aux_out.stride(0) if write_aux else 0
    aux_col_arg = int(aux_col_offset) if write_aux else 0

    _launch_sm103_post_pre_rmsnorm(x_2d, hr_2d, hp_2d, y_2d, out_2d, next_mapping, next_alpha_vec, next_bias,
        next_ln_gamma, normed_out, fp8_out, scale_out, h_post_out, h_res_out, aux_ptr_arg, aux_stride_arg,
        aux_col_arg, T=T, n=n, dim=dim, m_map=m_map, norm_eps=norm_eps, hc_eps=hc_eps, sinkhorn_iters=sinkhorn_iters,
        quant_eps=quant_eps, single_pass=single_pass, can_emit_fp8=can_emit_fp8, use_ue8m0=use_ue8m0,
        write_aux=write_aux, next_mapping_bmm=next_mapping_bmm, use_pdl=is_sm103_dev,
    )
    base_ret = (x_new, normed_out.view(*lead_shape, dim), h_post_out.view(*lead_shape, n),
        h_res_out.view(*lead_shape, n, n),
    )
    return (*base_ret, prequant_out) if emit_fp8_ue8m0 else base_ret

@triton.jit(do_not_specialize=["aux_stride_t", "aux_col_offset"])
def _ernie_mhc_head_epilogue_rmsnorm_kernel(x_ptr, partial_ptr, base_ptr, scale_ptr, gamma_ptr, normed_ptr,
    pre_hc_ptr, aux_out_ptr, x_stride_t, normed_stride_t, pre_hc_stride_t, aux_stride_t, aux_col_offset,
    N: tl.constexpr, NP2: tl.constexpr, DIM: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_SPLITS_P2: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr, INV_K: tl.constexpr, INV_DIM: tl.constexpr, HC_EPS: tl.constexpr,
    NORM_EPS: tl.constexpr, ROUND_Y_TO_X_DTYPE: tl.constexpr, WRITE_PRE_HC: tl.constexpr, BLOCK_C: tl.constexpr,
    SINGLE_PASS: tl.constexpr, INV_N: tl.constexpr = 0.25, WRITE_AUX: tl.constexpr = False,
    APPLY_RMSNORM: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    base_part = partial_ptr + pid * (NUM_SPLITS * PARTIAL_STRIDE)

    offs_s = tl.arange(0, NUM_SPLITS_P2)
    s_mask = offs_s < NUM_SPLITS
    offs_n = tl.arange(0, NP2)
    n_mask = offs_n < N

    sq_parts = tl.load(base_part + offs_s * PARTIAL_STRIDE + N, mask=s_mask, other=0.0)
    sum_sq = tl.sum(sq_parts, axis=0)
    # ErnieHcHead (hc.py:155): hc_eps is INSIDE rsqrt(mean(x^2) + hc_eps)
    inv_rms = tl.rsqrt(sum_sq * INV_K + HC_EPS)

    raw = tl.sum(tl.load(base_part + offs_s[:, None] * PARTIAL_STRIDE + offs_n[None, :],
            mask=s_mask[:, None] & n_mask[None, :], other=0.0,
        ),
        axis=0,
    )
    scale = tl.load(scale_ptr).to(tl.float32)
    base = tl.load(base_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    mix = raw * inv_rms
    # REF/oracle pins the head sigmoid offset to 1e-6 (hc.py ErnieHcHead.eps).
    pre = tl.sigmoid(mix * scale + base) + 1e-6

    x_row_ptr = x_ptr + pid * x_stride_t
    normed_row_ptr = normed_ptr + pid * normed_stride_t
    if WRITE_PRE_HC:
        pre_hc_row_ptr = pre_hc_ptr + pid * pre_hc_stride_t

    if SINGLE_PASS:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < DIM
        y = tl.zeros((BLOCK_C,), dtype=tl.float32)
        aux_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for i in tl.static_range(N):
            pre_i = tl.sum(tl.where(offs_n == i, pre, 0.0), axis=0)
            raw_xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0)
            if WRITE_PRE_HC:
                tl.store(pre_hc_row_ptr + i * DIM + c_offs, raw_xi.to(pre_hc_ptr.dtype.element_ty), mask=c_mask)
            xi = raw_xi.to(tl.float32)
            y = _fadd_rn(y, _fmul_rn(pre_i, xi))
            if WRITE_AUX:
                aux_acc = _fadd_rn(aux_acc, xi)
        if WRITE_AUX:
            aux_val = (aux_acc * INV_N).to(aux_out_ptr.dtype.element_ty)
            tl.store(
                aux_out_ptr + pid * tl.cast(aux_stride_t, tl.int64)
                + tl.cast(aux_col_offset, tl.int64) + c_offs.to(tl.int64), aux_val, mask=c_mask,
            )
        if APPLY_RMSNORM:
            if ROUND_Y_TO_X_DTYPE:
                y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
            y_mean_sq = tl.sum(_fmul_rn(y, y), axis=0) * INV_DIM
            y_inv_rms = tl.rsqrt(y_mean_sq + NORM_EPS)
            gamma = tl.load(gamma_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            normed = _fmul_rn(_fmul_rn(y, y_inv_rms), gamma).to(normed_ptr.dtype.element_ty)
            tl.store(normed_row_ptr + c_offs, normed, mask=c_mask)
        else:
            tl.store(normed_row_ptr + c_offs, y.to(normed_ptr.dtype.element_ty), mask=c_mask)
    else:
        acc_sq = tl.zeros((), dtype=tl.float32)
        for c0 in range(0, DIM, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_offs < DIM
            y = tl.zeros((BLOCK_C,), dtype=tl.float32)
            aux_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for i in tl.static_range(N):
                pre_i = tl.sum(tl.where(offs_n == i, pre, 0.0), axis=0)
                raw_xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0)
                if WRITE_PRE_HC:
                    tl.store(pre_hc_row_ptr + i * DIM + c_offs, raw_xi.to(pre_hc_ptr.dtype.element_ty), mask=c_mask)
                xi = raw_xi.to(tl.float32)
                y = _fadd_rn(y, _fmul_rn(pre_i, xi))
                if WRITE_AUX:
                    aux_acc = _fadd_rn(aux_acc, xi)
            if WRITE_AUX:
                aux_val = (aux_acc * INV_N).to(aux_out_ptr.dtype.element_ty)
                tl.store(
                    aux_out_ptr + pid * tl.cast(aux_stride_t, tl.int64)
                    + tl.cast(aux_col_offset, tl.int64) + c_offs.to(tl.int64), aux_val, mask=c_mask,
                )
            if APPLY_RMSNORM:
                if ROUND_Y_TO_X_DTYPE:
                    y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
                acc_sq += tl.sum(_fmul_rn(y, y), axis=0)
            else:
                tl.store(normed_row_ptr + c_offs, y.to(normed_ptr.dtype.element_ty), mask=c_mask)
        if APPLY_RMSNORM:
            y_inv_rms = tl.rsqrt(acc_sq * INV_DIM + NORM_EPS)
            for c0 in range(0, DIM, BLOCK_C):
                c_offs = c0 + tl.arange(0, BLOCK_C)
                c_mask = c_offs < DIM
                y = tl.zeros((BLOCK_C,), dtype=tl.float32)
                for i in tl.static_range(N):
                    pre_i = tl.sum(tl.where(offs_n == i, pre, 0.0), axis=0)
                    xi = tl.load(x_row_ptr + i * DIM + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                    y = _fadd_rn(y, _fmul_rn(pre_i, xi))
                if ROUND_Y_TO_X_DTYPE:
                    y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
                gamma = tl.load(gamma_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                normed = _fmul_rn(_fmul_rn(y, y_inv_rms), gamma).to(normed_ptr.dtype.element_ty)
                tl.store(normed_row_ptr + c_offs, normed, mask=c_mask)

def _ernie_mhc_head_impl(x_streams: torch.Tensor, fn_f32: torch.Tensor, base_f32: torch.Tensor,
    scale_f32: torch.Tensor, ln_gamma_bf16: Optional[torch.Tensor], *, apply_rmsnorm: bool, norm_eps: float = 1e-6,
    hc_eps: float = 1e-6, n: int = 4, dim: int = 4096, pre_hc_out: Optional[torch.Tensor] = None,
    aux_out: Optional[torch.Tensor] = None, aux_col_offset: int = 0,
) -> torch.Tensor:
    """Shared implementation for fused ``ErnieHcHead`` contraction with optional RMSNorm."""
    width = n * dim
    x_2d, lead_shape = _flatten_streams_2d(x_streams, n, dim)
    T = x_2d.shape[0]
    write_aux = aux_out is not None
    if write_aux:
        assert aux_out is not None
        _validate_aux_out(aux_out, T, dim, int(aux_col_offset), x_streams.device)

    write_pre_hc = pre_hc_out is not None
    if write_pre_hc:
        assert pre_hc_out is not None
        pre_hc_2d, _ = _flatten_streams_2d(pre_hc_out, n, dim)
        if pre_hc_2d.shape != (T, width):
            raise ValueError(f"pre_hc_out flattened shape {tuple(pre_hc_2d.shape)} != {(T, width)}")
    else:
        pre_hc_2d = None

    if fn_f32.shape == (n, width):
        fn_view = fn_f32.t()
    elif fn_f32.shape == (width, n):
        fn_view = fn_f32
    else:
        raise ValueError(f"fn_f32 shape {tuple(fn_f32.shape)} != {(width, n)} or {(n, width)}")

    out_dtype = ln_gamma_bf16.dtype if apply_rmsnorm else x_streams.dtype
    normed_out = torch.empty((T, dim), dtype=out_dtype, device=x_streams.device)
    if T == 0:
        return normed_out.view(*lead_shape, dim)

    is_fp32_x = x_2d.dtype == torch.float32
    block_k, _, steps_per_split, num_splits, num_splits_p2 = _splitk_geometry(width, is_fp32_stream=is_fp32_x)
    block_t = 16
    block_m_dot = max(16, triton.next_power_of_2(n))
    partial_stride = max(16, triton.next_power_of_2(n + 1))
    partial_buf = torch.empty((T, num_splits, partial_stride), dtype=torch.float32, device=x_streams.device)

    grid_proj = (triton.cdiv(T, block_t), num_splits)
    _mhc_proj_sumsq_splitk_kernel[grid_proj](x_2d, fn_view, partial_buf, T, x_2d.stride(0), fn_view.stride(0),
        fn_view.stride(1), K=width, M_OUT=n, BLOCK_T=block_t, BLOCK_K=block_k, BLOCK_M_DOT=block_m_dot,
        STEPS_PER_SPLIT=steps_per_split, NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride, X_IS_FP32=is_fp32_x,
        num_warps=4, num_stages=2,
    )

    np2 = triton.next_power_of_2(n)
    single_pass = dim <= 4096
    block_c = max(16, triton.next_power_of_2(dim)) if single_pass else 4096
    num_warps_epilogue = 4

    pre_hc_ptr_arg = pre_hc_2d if pre_hc_2d is not None else normed_out
    pre_hc_stride_t = pre_hc_2d.stride(0) if pre_hc_2d is not None else width
    aux_ptr_arg = aux_out if write_aux else normed_out
    aux_stride_arg = aux_out.stride(0) if write_aux else 0
    aux_col_arg = int(aux_col_offset) if write_aux else 0
    gamma_ptr_arg = ln_gamma_bf16 if apply_rmsnorm else normed_out

    _ernie_mhc_head_epilogue_rmsnorm_kernel[(T,)](x_2d, partial_buf, base_f32, scale_f32, gamma_ptr_arg, normed_out,
        pre_hc_ptr_arg, aux_ptr_arg, x_2d.stride(0), normed_out.stride(0), pre_hc_stride_t, aux_stride_arg,
        aux_col_arg, N=n, NP2=np2, DIM=dim, NUM_SPLITS=num_splits, NUM_SPLITS_P2=num_splits_p2,
        PARTIAL_STRIDE=partial_stride, INV_K=1.0 / float(width), INV_DIM=1.0 / float(dim), HC_EPS=float(hc_eps),
        NORM_EPS=float(norm_eps), ROUND_Y_TO_X_DTYPE=(x_streams.dtype != torch.float32), WRITE_PRE_HC=write_pre_hc,
        BLOCK_C=block_c, SINGLE_PASS=single_pass, INV_N=1.0 / float(n), WRITE_AUX=write_aux,
        APPLY_RMSNORM=apply_rmsnorm, num_warps=num_warps_epilogue,
    )

    return normed_out.view(*lead_shape, dim)

def ernie_hc_head_contract(x_streams: torch.Tensor, fn_f32: torch.Tensor, base_f32: torch.Tensor,
    scale_f32: torch.Tensor, hc_eps: float = 1e-6, n: int = 4, dim: int = 4096,
) -> torch.Tensor:
    """Triton ``ErnieHcHead.head`` contraction -> ``[..., dim]`` in ``x_streams.dtype``."""
    return _ernie_mhc_head_impl(x_streams, fn_f32, base_f32, scale_f32, None, apply_rmsnorm=False, hc_eps=hc_eps, n=n,
        dim=dim,
    )

def ernie_mhc_head_rmsnorm(x_streams: torch.Tensor, fn_f32: torch.Tensor, base_f32: torch.Tensor,
    scale_f32: torch.Tensor, ln_gamma_bf16: torch.Tensor, norm_eps: float = 1e-6, hc_eps: float = 1e-6, n: int = 4,
    dim: int = 4096, pre_hc_out: Optional[torch.Tensor] = None, *, aux_out: Optional[torch.Tensor] = None,
    aux_col_offset: int = 0,
) -> torch.Tensor:
    """Fused ``ErnieHcHead.head`` + ``ErnieRMSNorm`` -> ``[T, dim]`` BF16."""
    return _ernie_mhc_head_impl(x_streams, fn_f32, base_f32, scale_f32, ln_gamma_bf16, apply_rmsnorm=True,
        norm_eps=norm_eps, hc_eps=hc_eps, n=n, dim=dim, pre_hc_out=pre_hc_out, aux_out=aux_out,
        aux_col_offset=aux_col_offset,
    )

class _FacadeModule(types.ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name in _hc_aux_ops.__dict__:
            _hc_aux_ops.__dict__[name] = value

sys.modules[__name__].__class__ = _FacadeModule

__all__ = ["mhc_aux_capture_scope", "pack_ernie_hc_alpha", "ernie_mhc_pre_rmsnorm", "ernie_mhc_post",
    "pack_ernie_hc_mapping_bmm", "ernie_mhc_post_pre_rmsnorm", "ernie_hc_head_contract", "ernie_mhc_head_rmsnorm",
    "_validate_aux_out", "_flatten_streams_2d", "_fmul_rn", "_fadd_rn", "_ernie_embed_stream_expand_kernel",
    "ernie_embed_stream_expand", "_ernie_multimax_1d_kernel", "_ernie_multimax_2d_kernel", "ernie_multimax",
    "_ernie_mtp_embed_enorm_fp8_quant_kernel", "ernie_mtp_embed_enorm_fp8_quant", "_ernie_mtp_broadcast_add_kernel",
    "ernie_mtp_broadcast_add", "cast_f32_to_bf16_triton", "_ernie_capture_aux_hidden_n4_kernel",
    "_ernie_capture_aux_hidden_generic_kernel", "ernie_capture_aux_hidden",
]
