# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# This file is modified and supported by the Moonshot AI Team
# Adapted for rtp-llm: forward-only, no backward.

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.autotune_cache import (
    autotune_cache_kwargs,
    cuda_cached_autotune,
)
from rtp_llm.models_py.triton_kernels.fla.index import prepare_chunk_indices
from rtp_llm.models_py.triton_kernels.fla.op import exp, softplus
from rtp_llm.models_py.triton_kernels.fla.utils import is_amd as IS_AMD

BS_LIST = [32, 64]
BT_LIST_AUTOTUNE = [32, 64, 128]
NUM_WARPS_AUTOTUNE = [2, 4, 8, 16] if IS_AMD else [4, 8, 16, 32]


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["dt_bias"] is not None,
        "HAS_BETA": lambda args: args["beta"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
    }
)
@cuda_cached_autotune(
    configs=[
        triton.Config({"BT": BT}, num_warps=num_warps, num_stages=num_stages)
        for BT in BT_LIST_AUTOTUNE
        for num_warps in NUM_WARPS_AUTOTUNE
        for num_stages in [2, 3]
    ],
    key=["H", "D"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def kda_gate_fwd_kernel(
    g,
    A_log,
    dt_bias,
    beta,
    yg,
    yb,
    lower_bound,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_BETA: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)

    b_A = tl.load(A_log + i_h).to(tl.float32)

    p_g_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
    p_g_m0 = (p_g_i0 >= 0) & (p_g_i0 < (T))
    p_g_i1 = tl.arange(0, BD).to(tl.int64) + (0)
    p_g_m1 = (p_g_i1 >= 0) & (p_g_i1 < (D))
    p_g = (g + i_h * D) + p_g_i0[:, None] * (H * D) + p_g_i1[None, :] * (1)
    p_yg_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
    p_yg_m0 = (p_yg_i0 >= 0) & (p_yg_i0 < (T))
    p_yg_i1 = tl.arange(0, BD).to(tl.int64) + (0)
    p_yg_m1 = (p_yg_i1 >= 0) & (p_yg_i1 < (D))
    p_yg = (yg + i_h * D) + p_yg_i0[:, None] * (H * D) + p_yg_i1[None, :] * (1)
    # [BT, BD]
    b_g = tl.load(p_g, mask=p_g_m0[:, None] & p_g_m1[None, :], other=0).to(tl.float32)
    if HAS_BIAS:
        p_b_i0 = tl.arange(0, BD).to(tl.int64) + (i_h * D)
        p_b_m0 = (p_b_i0 >= 0) & (p_b_i0 < (H * D))
        p_b = (dt_bias) + p_b_i0 * (1)
        b_g = b_g + tl.load(p_b, mask=p_b_m0, other=0).to(tl.float32)
    if not USE_LOWER_BOUND:
        b_yg = -exp(b_A) * softplus(b_g)
    else:
        b_yg = lower_bound * tl.sigmoid(exp(b_A) * b_g)
    tl.store(
        p_yg, b_yg.to(p_yg.dtype.element_ty), mask=p_yg_m0[:, None] & p_yg_m1[None, :]
    )

    if HAS_BETA:
        p_b_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
        p_b_m0 = (p_b_i0 >= 0) & (p_b_i0 < (T))
        p_b = (beta + i_h) + p_b_i0 * (H)
        p_yb_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
        p_yb_m0 = (p_yb_i0 >= 0) & (p_yb_i0 < (T))
        p_yb = (yb + i_h) + p_yb_i0 * (H)
        b_yb = tl.sigmoid(tl.load(p_b, mask=p_b_m0, other=0).to(tl.float32))
        tl.store(p_yb, b_yb.to(p_yb.dtype.element_ty), mask=p_yb_m0)


def kda_gate_fwd(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    H, K = g.shape[-2:]
    T = g.numel() // (H * K)

    yg = torch.empty_like(g, dtype=output_dtype)

    def grid(meta):
        return (triton.cdiv(T, meta["BT"]), H)

    kda_gate_fwd_kernel[grid](
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        beta=None,
        yg=yg,
        yb=None,
        T=T,
        H=H,
        D=K,
        BD=triton.next_power_of_2(K),
        lower_bound=lower_bound,
    )
    return yg


class KDAGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        g: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor | None = None,
        lower_bound: float | None = None,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        yg = kda_gate_fwd(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            output_dtype=output_dtype,
        )
        return yg


@torch.compiler.disable
def fused_kda_gate(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return KDAGateFunction.apply(g, A_log, dt_bias, lower_bound, output_dtype)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["dt_bias"] is not None,
        "HAS_SCALE": lambda args: args["scale"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
    }
)
@cuda_cached_autotune(
    configs=[
        triton.Config({"BS": BS}, num_warps=num_warps)
        for BS in BS_LIST
        for num_warps in [2, 4, 8]
    ],
    key=["H", "S", "BT", "IS_VARLEN", "REVERSE"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def kda_gate_chunk_cumsum_vector_kernel(
    s,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    i_s, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    p_s_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
    p_s_m0 = (p_s_i0 >= 0) & (p_s_i0 < (T))
    p_s_i1 = tl.arange(0, BS).to(tl.int64) + (i_s * BS)
    p_s_m1 = (p_s_i1 >= 0) & (p_s_i1 < (S))
    p_s = (s + (bos * H + i_h) * S) + p_s_i0[:, None] * (H * S) + p_s_i1[None, :] * (1)
    p_o_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
    p_o_m0 = (p_o_i0 >= 0) & (p_o_i0 < (T))
    p_o_i1 = tl.arange(0, BS).to(tl.int64) + (i_s * BS)
    p_o_m1 = (p_o_i1 >= 0) & (p_o_i1 < (S))
    p_o = (o + (bos * H + i_h) * S) + p_o_i0[:, None] * (H * S) + p_o_i1[None, :] * (1)
    # [BT, BS]
    b_s = tl.load(p_s, mask=p_s_m0[:, None] & p_s_m1[None, :], other=0).to(tl.float32)

    # Apply dt_bias if exists
    if HAS_BIAS:
        p_b_i0 = tl.arange(0, BS).to(tl.int64) + (i_s * BS)
        p_b_m0 = (p_b_i0 >= 0) & (p_b_i0 < (S))
        p_b = (dt_bias + i_h * S) + p_b_i0 * (1)
        b_bias = tl.load(p_b, mask=p_b_m0, other=0).to(tl.float32)
        b_s = b_s + b_bias[None, :]

    b_A = tl.load(A_log + i_h).to(tl.float32)
    if not USE_LOWER_BOUND:
        # Apply gate: -exp(A_log) * softplus(g + bias)
        b_gate = -exp(b_A) * softplus(b_s)
    else:
        b_gate = lower_bound * tl.sigmoid(exp(b_A) * b_s)

    # Apply chunk local cumsum
    if REVERSE:
        b_o = tl.cumsum(b_gate, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_gate, axis=0)

    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=p_o_m0[:, None] & p_o_m1[None, :])


def kda_gate_chunk_cumsum(
    g: torch.Tensor,
    A_log: torch.Tensor,
    chunk_size: int,
    scale: float | None = None,
    dt_bias: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    chunk_indices: torch.LongTensor | None = None,
    lower_bound: float | None = None,
    **kwargs,
) -> torch.Tensor:
    if cu_seqlens is not None:
        assert (
            g.shape[0] == 1
        ), "Only batch size 1 is supported when cu_seqlens are provided"
    assert len(g.shape) == 4
    B, T, H, S = g.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    assert chunk_size == 2 ** (
        chunk_size.bit_length() - 1
    ), "chunk_size must be a power of 2"

    g_org, g = g, torch.empty_like(g, dtype=output_dtype or g.dtype)

    def grid(meta):
        return (triton.cdiv(meta["S"], meta["BS"]), NT, B * H)

    kda_gate_chunk_cumsum_vector_kernel[grid](
        s=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        o=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        lower_bound=lower_bound,
        T=T,
        H=H,
        S=S,
        BT=BT,
        REVERSE=False,
    )
    return g


@triton.jit(do_not_specialize=["T"])
def _kda_gate_chunk_cumsum_fast_kernel(
    s,
    A_log,
    dt_bias,
    o,
    beta_in,
    beta_out,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_BETA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    """4-unrolled register-accumulator KDA gate + chunk cumsum (+ optional beta sigmoid)."""
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh % H
    i_h_i64 = i_h.to(tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        sequence_length = eos - bos
    else:
        sequence_length = tl.cast(T, tl.int64)
        bos = i_b.to(tl.int64) * sequence_length

    cols = tl.arange(0, S).to(tl.int64)
    exp_A = tl.exp(tl.load(A_log + i_h_i64).to(tl.float32))
    if HAS_BIAS:
        b_bias = tl.load(dt_bias + i_h_i64 * S + cols).to(tl.float32)

    row_stride: tl.constexpr = H * S
    base_off = (bos * H + i_h_i64) * S + cols
    s_base = s + base_off
    o_base = o + base_off

    t_base = i_t * BT
    acc = tl.zeros((S,), dtype=tl.float32)

    for step in range(0, BT, 4):
        r0 = t_base + step
        r1 = r0 + 1
        r2 = r0 + 2
        r3 = r0 + 3
        m0 = r0 < sequence_length
        m1 = r1 < sequence_length
        m2 = r2 < sequence_length
        m3 = r3 < sequence_length

        x0 = tl.load(s_base + r0 * row_stride, mask=m0, other=0.0).to(tl.float32)
        x1 = tl.load(s_base + r1 * row_stride, mask=m1, other=0.0).to(tl.float32)
        x2 = tl.load(s_base + r2 * row_stride, mask=m2, other=0.0).to(tl.float32)
        x3 = tl.load(s_base + r3 * row_stride, mask=m3, other=0.0).to(tl.float32)

        if HAS_BIAS:
            x0 = x0 + b_bias
            x1 = x1 + b_bias
            x2 = x2 + b_bias
            x3 = x3 + b_bias

        if USE_LOWER_BOUND:
            g0 = lower_bound * tl.sigmoid(exp_A * x0)
            g1 = lower_bound * tl.sigmoid(exp_A * x1)
            g2 = lower_bound * tl.sigmoid(exp_A * x2)
            g3 = lower_bound * tl.sigmoid(exp_A * x3)
        else:
            g0 = -exp_A * tl.where(x0 < 20.0, tl.math.log(1.0 + tl.math.exp(x0)), x0)
            g1 = -exp_A * tl.where(x1 < 20.0, tl.math.log(1.0 + tl.math.exp(x1)), x1)
            g2 = -exp_A * tl.where(x2 < 20.0, tl.math.log(1.0 + tl.math.exp(x2)), x2)
            g3 = -exp_A * tl.where(x3 < 20.0, tl.math.log(1.0 + tl.math.exp(x3)), x3)

        c0 = acc + g0
        c1 = c0 + g1
        c2 = c1 + g2
        c3 = c2 + g3
        acc = c3

        if HAS_SCALE:
            c0 = c0 * scale
            c1 = c1 * scale
            c2 = c2 * scale
            c3 = c3 * scale

        tl.store(o_base + r0 * row_stride, c0.to(o.dtype.element_ty), mask=m0)
        tl.store(o_base + r1 * row_stride, c1.to(o.dtype.element_ty), mask=m1)
        tl.store(o_base + r2 * row_stride, c2.to(o.dtype.element_ty), mask=m2)
        tl.store(o_base + r3 * row_stride, c3.to(o.dtype.element_ty), mask=m3)

    if HAS_BETA:
        b_rows = t_base + tl.arange(0, BT).to(tl.int64)
        b_mask = b_rows < sequence_length
        b_off = (bos + b_rows) * H + i_h_i64
        b_val = tl.load(beta_in + b_off, mask=b_mask, other=0.0).to(tl.float32)
        tl.store(beta_out + b_off, tl.sigmoid(b_val), mask=b_mask)


def kda_gate_chunk_cumsum_fast(
    g: torch.Tensor,
    A_log: torch.Tensor,
    chunk_size: int = 64,
    scale: float | None = None,
    dt_bias: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = torch.float32,
    chunk_indices: torch.Tensor | None = None,
    lower_bound: float | None = None,
    beta: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fast 4-unrolled KDA gate + chunk cumsum with optional fused FP32 beta sigmoid."""
    if g.ndim != 4 or not g.is_contiguous():
        raise ValueError("kda_gate_chunk_cumsum_fast requires contiguous 4D g=[B,T,H,S]")
    B, T, H, S = g.shape
    if chunk_size != 64 or S != 128:
        raise ValueError(
            f"kda_gate_chunk_cumsum_fast requires chunk_size=64, S=128, got ({chunk_size}, {S})"
        )
    if cu_seqlens is not None and B != 1:
        raise ValueError("Only batch size 1 is supported when cu_seqlens are provided")
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, chunk_size) if cu_seqlens is None else int(chunk_indices.shape[0])

    out_dtype = output_dtype or g.dtype
    g_out = torch.empty_like(g, dtype=out_dtype)
    has_beta = beta is not None
    if has_beta:
        assert beta is not None
        if tuple(beta.shape) != (B, T, H):
            raise ValueError(
                f"kda_gate_chunk_cumsum_fast expects beta shape {(B, T, H)}, got {tuple(beta.shape)}"
            )
        if not beta.is_contiguous():
            beta = beta.contiguous()
        beta_out = torch.empty((B, T, H), dtype=torch.float32, device=g.device)
    else:
        beta_out = None

    if NT > 0 and T > 0:
        bias_arg = dt_bias.contiguous() if dt_bias is not None else A_log
        beta_in_arg = beta if has_beta else g
        beta_out_arg = beta_out if beta_out is not None else g_out
        cu_arg = cu_seqlens if cu_seqlens is not None else g
        idx_arg = chunk_indices if chunk_indices is not None else g
        _kda_gate_chunk_cumsum_fast_kernel[(NT, B * H)](
            g,
            A_log.contiguous(),
            bias_arg,
            g_out,
            beta_in_arg,
            beta_out_arg,
            1.0 if scale is None else float(scale),
            cu_arg,
            idx_arg,
            0.0 if lower_bound is None else float(lower_bound),
            T,
            H=H,
            S=S,
            BT=chunk_size,
            HAS_BIAS=dt_bias is not None,
            HAS_SCALE=scale is not None,
            HAS_BETA=has_beta,
            IS_VARLEN=cu_seqlens is not None,
            USE_LOWER_BOUND=lower_bound is not None,
            num_warps=1,
            num_stages=2,
        )

    if has_beta:
        assert beta_out is not None
        return g_out, beta_out
    return g_out
