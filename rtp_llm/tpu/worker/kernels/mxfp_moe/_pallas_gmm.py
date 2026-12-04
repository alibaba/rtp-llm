# -*- coding: utf-8 -*-
"""Dual-core MegaCore Pallas TPU grouped W4A8 (MXFP4 x MXFP8 g32) GEMM with CPU fallback."""

from __future__ import annotations

from typing import Any, Optional

from rtp_llm.tpu.worker.kernels.gmm._pallas_gmm_common import (
    align_to as _align_to,
    pad_axis0 as _pad_axis0,
    pad_last as _pad_last,
    run_tpu_pallas_gmm,
)

from .quantize import (
    E8M0_BIAS,
    MXFP_GROUP_SIZE,
    dequant_mxfp4_g32,
    dequant_mxfp8_g32,
    has_native_e8m0,
    has_native_fp4,
)


def _pad_e8m0(arr: Any, new_m: Optional[int], new_last: int, *, pad_k_mid: int = 0) -> Any:
    """Pad E8M0 scale array safely using unit exponent 127 (never 0, which is NaN in e8m0fnu)."""
    import jax
    import jax.numpy as jnp

    is_native = has_native_e8m0() and arr.dtype == jnp.float8_e8m0fnu
    u8 = jax.lax.bitcast_convert_type(arr, jnp.uint8) if is_native else arr.astype(jnp.uint8)
    if new_m is not None:
        u8 = _pad_axis0(u8, new_m, fill_val=E8M0_BIAS)
    if pad_k_mid > 0:
        u8 = jnp.pad(u8, [(0, 0), (0, pad_k_mid)] + [(0, 0)] * (u8.ndim - 2), constant_values=E8M0_BIAS)
    u8 = _pad_last(u8, new_last, fill_val=E8M0_BIAS)
    return jax.lax.bitcast_convert_type(u8, jnp.float8_e8m0fnu) if is_native else u8


def _cpu_grouped_matmul_w4a8(
    lhs_q: Any,
    lhs_s: Any,
    rhs_q: Any,
    rhs_s: Any,
    group_sizes: Any,
    *,
    rhs_layout: str = "nk",
    out_dtype: Any = None,
) -> Any:
    """Pure-JAX grouped W4A8 reference for CPU and fallback."""
    import jax.numpy as jnp

    lhs_f32 = dequant_mxfp8_g32(lhs_q, lhs_s, out_dtype=jnp.float32)
    rhs_f32 = dequant_mxfp4_g32(rhs_q, rhs_s, transposed_kn=(rhs_layout == "kn"), out_dtype=jnp.float32)
    if rhs_layout == "nk":
        rhs_f32 = jnp.swapaxes(rhs_f32, -2, -1)
    m_total = int(lhs_f32.shape[0])
    n_dim = int(rhs_f32.shape[-1])
    e_num = int(rhs_f32.shape[0])
    gs = jnp.asarray(group_sizes, dtype=jnp.int32).reshape(e_num)
    ends = jnp.cumsum(gs)
    starts = ends - gs
    row_idx = jnp.arange(m_total, dtype=jnp.int32)
    out = jnp.zeros((m_total, n_dim), dtype=jnp.float32)
    for g in range(e_num):
        mask = (row_idx >= starts[g]) & (row_idx < ends[g])
        contrib = jnp.matmul(lhs_f32, rhs_f32[g], preferred_element_type=jnp.float32)
        out = jnp.where(mask[:, None], contrib, out)
    return out.astype(out_dtype) if out_dtype is not None else out


def _tpu_pallas_grouped_w4a8(
    lhs_q: Any,
    lhs_s: Any,
    rhs_q: Any,
    rhs_s: Any,
    group_sizes: Any,
    *,
    rhs_layout: str = "nk",
    out_dtype: Any = None,
    tile_m: int = 128,
    tile_n: Optional[int] = None,
    tile_k: Optional[int] = None,
    inner_mode: str = "dequant_bf16",
    vmem_limit_bytes: int = 64 * 1024 * 1024,
) -> Any:
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    if out_dtype is None:
        out_dtype = jnp.bfloat16
    m_orig, k_orig = int(lhs_q.shape[0]), int(lhs_q.shape[1])
    if rhs_layout == "nk":
        e_num, n_orig = int(rhs_q.shape[0]), int(rhs_q.shape[1])
        rhs_kn = jnp.swapaxes(rhs_q, 1, 2)
        rhs_s_kn = jnp.swapaxes(rhs_s, 1, 3) if rhs_s.ndim == 4 else jnp.swapaxes(rhs_s, 1, 2)
    else:
        e_num, n_orig = int(rhs_q.shape[0]), int(rhs_q.shape[2])
        rhs_kn, rhs_s_kn = rhs_q, rhs_s

    if tile_k is None:
        tile_k = 512 if (k_orig % 512 == 0) else (256 if (k_orig % 256 == 0) else 128)
    num_lanes = int(pltpu.get_tpu_info().num_lanes)
    if tile_n is None:
        tile_n = 256 if n_orig >= 512 else num_lanes
    k_pad = _align_to(k_orig, max(tile_k, MXFP_GROUP_SIZE))
    n_pad = _align_to(n_orig, max(tile_n, num_lanes))
    sublane = max(
        int(pltpu.get_tpu_info().get_sublane_tiling(jnp.float8_e4m3fn)),
        int(pltpu.get_tpu_info().get_sublane_tiling(out_dtype)),
    )
    m_pad = _align_to(max(m_orig, 1), max(tile_m, sublane))
    sublane = min(sublane, m_pad)

    lhs_qp = _pad_axis0(_pad_last(lhs_q, k_pad), m_pad)
    lhs_sp = _pad_e8m0(lhs_s, m_pad, k_pad // MXFP_GROUP_SIZE)
    rhs_qp = _pad_last(jnp.pad(rhs_kn, [(0, 0), (0, k_pad - k_orig), (0, 0)]), n_pad)
    rhs_sp = _pad_e8m0(rhs_s_kn, None, n_pad, pad_k_mid=(k_pad - k_orig) // MXFP_GROUP_SIZE)

    num_k = k_pad // tile_k
    tk_blocks = tile_k // MXFP_GROUP_SIZE
    lhs_s_tiled = jnp.swapaxes(lhs_sp.reshape(m_pad // sublane, sublane, num_k, tk_blocks), 1, 2)
    rhs_s_tiled = rhs_sp if rhs_sp.ndim == 4 else rhs_sp[:, :, None, :]
    gs_i32 = jnp.asarray(group_sizes, dtype=jnp.int32).reshape(e_num)

    def _tile_matmul(l_q: Any, l_s: Any, r_q: Any, r_s: Any) -> Any:
        lq_2d = l_q[...].reshape(tile_m, tile_k)
        ls_2d = l_s[...].reshape(tile_m, tk_blocks)
        rq_2d = r_q[...]
        if inner_mode == "e4m3_k32":
            rs_f32 = r_s[...].astype(jnp.float32).reshape(tk_blocks, 1, tile_n)
            ls_f32 = ls_2d.astype(jnp.float32)
            acc = jnp.zeros((tile_m, tile_n), dtype=jnp.float32)
            for bk in range(tk_blocks):
                k0, k1 = bk * MXFP_GROUP_SIZE, (bk + 1) * MXFP_GROUP_SIZE
                lb = lq_2d[:, k0:k1]
                rb = rq_2d[k0:k1, :].astype(jnp.float8_e4m3fn)
                blk = jnp.matmul(lb, rb, preferred_element_type=jnp.float32)
                acc = acc + blk * (ls_f32[:, bk : bk + 1] * rs_f32[bk, :, :])
            return acc
        ls_f = ls_2d.astype(jnp.float32)[:, :, None].astype(jnp.bfloat16)
        l_deq = (
            lq_2d.astype(jnp.bfloat16).reshape(tile_m, tk_blocks, MXFP_GROUP_SIZE) * ls_f
        ).reshape(tile_m, tile_k)
        rs_f = r_s[...].astype(jnp.float32).reshape(tk_blocks, 1, tile_n).astype(jnp.bfloat16)
        r_deq = (
            rq_2d.astype(jnp.bfloat16).reshape(tk_blocks, MXFP_GROUP_SIZE, tile_n) * rs_f
        ).reshape(tile_k, tile_n)
        return jnp.matmul(l_deq, r_deq, preferred_element_type=jnp.float32)

    return run_tpu_pallas_gmm(
        gs_i32=gs_i32,
        lhs_pad=lhs_qp,
        lhs_s_tiled=lhs_s_tiled,
        rhs_q_pad=rhs_qp,
        rhs_s_pad=rhs_s_tiled,
        tile_matmul_fn=_tile_matmul,
        m_orig=m_orig,
        n_orig=n_orig,
        e_num=e_num,
        k_pad=k_pad,
        n_pad=n_pad,
        m_pad=m_pad,
        tile_m=tile_m,
        tile_k=tile_k,
        tile_n=tile_n,
        sublane=sublane,
        tk_groups=tk_blocks,
        out_dtype=out_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
    )


def pallas_mxfp4_mxfp8_gmm(
    lhs_q: Any,
    lhs_s: Any,
    rhs_q: Any,
    rhs_s: Any,
    group_sizes: Any,
    *,
    rhs_layout: str = "nk",
    out_dtype: Any = None,
    tile_m: int = 128,
    tile_n: Optional[int] = None,
    tile_k: Optional[int] = None,
    inner_mode: str = "dequant_bf16",
    use_pallas: Optional[bool] = None,
) -> Any:
    """Grouped MXFP4 x MXFP8 matmul via dual-core MegaCore Pallas TPU (CPU fallback automatic)."""
    import jax

    if use_pallas is None:
        use_pallas = jax.default_backend() == "tpu" and has_native_fp4()
    if not use_pallas:
        return _cpu_grouped_matmul_w4a8(
            lhs_q, lhs_s, rhs_q, rhs_s, group_sizes, rhs_layout=rhs_layout, out_dtype=out_dtype
        )
    return _tpu_pallas_grouped_w4a8(
        lhs_q,
        lhs_s,
        rhs_q,
        rhs_s,
        group_sizes,
        rhs_layout=rhs_layout,
        out_dtype=out_dtype,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        inner_mode=inner_mode,
    )
