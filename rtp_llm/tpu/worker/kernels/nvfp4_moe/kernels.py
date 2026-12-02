# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 (group_size=16) grouped GEMM, TPU Pallas kernel (K=640-safe), and FFN."""

from __future__ import annotations

from typing import Any, Optional

from rtp_llm.tpu.worker.kernels.gmm._pallas_gmm_common import (
    align_to as _align_to,
    fill_gmm_meta as _fill_nvfp4_meta,
    gmm_lhs_slice_bounds as _nvfp4_lhs_slice_bounds,
    gmm_out_slice_bounds as _nvfp4_out_slice_bounds,
    pad_axis0 as _pad_axis0,
    pad_last as _pad_last,
    pallas_gmm_meta_cls as _nvfp4_meta_cls,
    run_tpu_pallas_gmm,
)
from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation

from .quantize import NVFP4_GROUP_SIZE, dequant_nvfp4_g16, has_native_fp4

__all__ = [
    "nvfp4_gmm",
    "nvfp4_gmm_ref",
    "nvfp4_moe_ffn",
    "pallas_nvfp4_g16_gmm",
]


def _xla_tiled_nvfp4_gmm(
    lhs: Any,
    rhs_q: Any,
    rhs_scale: Any,
    group_sizes: Any,
    *,
    rhs_scale_2: Optional[Any] = None,
    layout: str = "kn",
    out_dtype: Any = None,
) -> Any:
    """Memory-bounded per-expert XLA NVFP4 g16 GMM via ``lax.fori_loop`` (O(1) expert scratch)."""
    import jax.lax as lax
    import jax.numpy as jnp

    out_dt = out_dtype if out_dtype is not None else jnp.bfloat16
    lhs_bf16 = jnp.asarray(lhs, dtype=jnp.bfloat16)
    m_total = int(lhs_bf16.shape[0])
    e_num = int(rhs_q.shape[0])
    n_dim = int(rhs_q.shape[1]) if layout == "nk" else int(rhs_q.shape[2])
    gs = jnp.asarray(group_sizes, dtype=jnp.int32).reshape(e_num)
    ends = jnp.cumsum(gs)
    starts = ends - gs
    row_idx = jnp.arange(m_total, dtype=jnp.int32)[:, None]
    init_out = jnp.zeros((m_total, n_dim), dtype=out_dt)

    def _step(g: Any, acc: Any) -> Any:
        lo, hi = starts[g], ends[g]

        def _compute(prev: Any) -> Any:
            s2_g = None
            if rhs_scale_2 is not None:
                s2_arr = jnp.asarray(rhs_scale_2, dtype=jnp.float32)
                s2_g = s2_arr[g] if (s2_arr.ndim >= 1 and int(s2_arr.shape[0]) == e_num) else s2_arr
            w_bf16 = dequant_nvfp4_g16(
                rhs_q[g], rhs_scale[g], s2_g, layout=layout, out_dtype=jnp.bfloat16
            )
            contrib = jnp.matmul(lhs_bf16, w_bf16, preferred_element_type=jnp.float32).astype(out_dt)
            mask = (row_idx >= lo) & (row_idx < hi)
            return jnp.where(mask, contrib, prev)

        return lax.cond(hi > lo, _compute, lambda prev: prev, acc)

    return lax.fori_loop(0, e_num, _step, init_out)


def nvfp4_gmm_ref(
    lhs: Any,
    rhs_q: Any,
    rhs_scale: Any,
    group_sizes: Any,
    *,
    rhs_scale_2: Optional[Any] = None,
    layout: str = "kn",
    out_dtype: Any = None,
) -> Any:
    """Exact pure-JAX NVFP4 g16 grouped matmul reference (runs on CPU-JAX and TPU).

    Args:
        lhs: ``[M, K]`` activations (BF16/F32).
        rhs_q: ``[E, K//2, N]`` uint8 (``layout="kn"``), ``[E, K, N]`` ``float4_e2m1fn``,
            or ``[E, N, K//2]`` uint8 (``layout="nk"``).
        rhs_scale: Folded ``[E, K//16, 1, N]`` (``rhs_scale_2=None``) or ModelOpt
            ``[E, N, K//16]`` (``rhs_scale_2`` provided).
        group_sizes: ``[E]`` int32 token counts summing to ``<= M``.
    """
    import jax.numpy as jnp

    lhs_f32 = jnp.asarray(lhs, dtype=jnp.float32)
    rhs_f32 = dequant_nvfp4_g16(
        rhs_q, rhs_scale, rhs_scale_2, layout=layout, out_dtype=jnp.float32
    )
    e_num = int(rhs_f32.shape[0])
    m_total = int(lhs_f32.shape[0])
    n_dim = int(rhs_f32.shape[-1])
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


def _tpu_pallas_nvfp4_g16_impl(
    lhs: Any,
    rhs_f4: Any,
    rhs_scale_kn: Any,
    group_sizes: Any,
    *,
    out_dtype: Any,
    tile_m: int = 128,
    tile_k: int = 128,
    tile_n: int = 128,
    vmem_limit_bytes: int = 64 * 1024 * 1024,
) -> Any:
    """Mosaic TPU Pallas NVFP4 g16 grouped matmul (``tile_k=128`` supports ``K=640``)."""
    import jax.experimental.pallas.tpu as pltpu
    import jax.numpy as jnp

    m_orig, k_orig = int(lhs.shape[0]), int(lhs.shape[1])
    e_num, k_dim, n_orig = int(rhs_f4.shape[0]), int(rhs_f4.shape[1]), int(rhs_f4.shape[2])
    if (
        k_dim != k_orig
        or (k_dim % tile_k) != 0
        or (n_orig % tile_n) != 0
        or (tile_k % NVFP4_GROUP_SIZE) != 0
    ):
        raise ValueError(
            f"pallas_nvfp4_g16_gmm requires K==lhs.shape[1], K%tile_k==0 and N%tile_n==0, "
            f"got lhs={lhs.shape}, rhs={rhs_f4.shape}"
        )
    num_lanes = int(pltpu.get_tpu_info().num_lanes)
    sublane = int(pltpu.get_tpu_info().get_sublane_tiling(out_dtype))
    k_pad = _align_to(k_orig, max(tile_k, NVFP4_GROUP_SIZE))
    n_pad = _align_to(n_orig, max(tile_n, num_lanes))
    m_pad = _align_to(max(m_orig, 1), max(tile_m, sublane))
    sublane = min(sublane, m_pad)
    tk_groups = tile_k // NVFP4_GROUP_SIZE

    lhs_pad = _pad_axis0(_pad_last(jnp.asarray(lhs, dtype=jnp.bfloat16), k_pad), m_pad)
    rhs_f4_k = rhs_f4 if k_pad == k_orig else jnp.pad(rhs_f4, [(0, 0), (0, k_pad - k_orig), (0, 0)])
    rhs_f4_pad = _pad_last(rhs_f4_k, n_pad)
    rs_base = rhs_scale_kn.reshape(e_num, k_orig // NVFP4_GROUP_SIZE, 1, n_orig).astype(jnp.bfloat16)
    if k_pad != k_orig or n_pad != n_orig:
        rs_base = jnp.pad(
            rs_base,
            [(0, 0), (0, (k_pad - k_orig) // NVFP4_GROUP_SIZE), (0, 0), (0, n_pad - n_orig)],
        )
    gs_i32 = jnp.asarray(group_sizes, dtype=jnp.int32).reshape(e_num)

    def _tile_matmul(l_tile: Any, r_q: Any, r_s: Any) -> Any:
        l_2d = l_tile[...].reshape(tile_m, tile_k)
        rs_f = r_s[...].astype(jnp.bfloat16).reshape(tk_groups, 1, tile_n)
        r_deq = (
            r_q[...].astype(jnp.bfloat16).reshape(tk_groups, NVFP4_GROUP_SIZE, tile_n) * rs_f
        ).reshape(tile_k, tile_n)
        return jnp.matmul(l_2d, r_deq, preferred_element_type=jnp.float32)

    return run_tpu_pallas_gmm(
        gs_i32=gs_i32,
        lhs_pad=lhs_pad,
        rhs_q_pad=rhs_f4_pad,
        rhs_s_pad=rs_base,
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
        tk_groups=tk_groups,
        out_dtype=out_dtype,
        vmem_limit_bytes=vmem_limit_bytes,
    )


def pallas_nvfp4_g16_gmm(
    lhs: Any,
    rhs: Any,
    rhs_scale: Any,
    group_sizes: Any,
    *,
    rhs_scale_2: Optional[Any] = None,
    layout: str = "kn",
    out_dtype: Any = None,
) -> Any:
    """TPU Pallas NVFP4 g16 GMM (``tile_k=128``, ``K=640``-safe) with CPU-JAX reference fallback."""
    import jax
    import jax.numpy as jnp

    out_dt = out_dtype if out_dtype is not None else jnp.bfloat16
    if str(jax.default_backend()) == "tpu" and layout == "kn" and has_native_fp4(jnp):
        if rhs.dtype == jnp.float4_e2m1fn and rhs_scale_2 is None:
            k_dim, n_dim = int(rhs.shape[1]), int(rhs.shape[2])
            if (k_dim % 128) == 0 and (n_dim % 128) == 0 and int(lhs.shape[0]) >= 128:
                return _tpu_pallas_nvfp4_g16_impl(lhs, rhs, rhs_scale, group_sizes, out_dtype=out_dt)
    return nvfp4_gmm_ref(
        lhs, rhs, rhs_scale, group_sizes,
        rhs_scale_2=rhs_scale_2, layout=layout, out_dtype=out_dt,
    )


def nvfp4_gmm(
    lhs: Any,
    rhs: Any,
    rhs_scale: Any,
    group_sizes: Any,
    *,
    rhs_scale_2: Optional[Any] = None,
    layout: str = "kn",
    out_dtype: Any = None,
    impl: str = "auto",
) -> Any:
    """Unified NVFP4 g16 grouped GEMM entrypoint.

    On TPU with native ``float4_e2m1fn`` KN tensors and folded ``rhs_scale``
    (``[E, K//16, 1, N]``):
      - ``impl="tokamax"`` delegates to ``tokamax_gmm_call(..., rhs_quant_dtype=float4_e2m1fn)``
        (automatically falling back to O(1)-scratch XLA tiled GEMM if unsupported).
      - ``impl="pallas"`` or ``impl="auto"`` uses ``pallas_nvfp4_g16_gmm`` for large
        ``K % 128 == 0, N % 128 == 0`` batches or ``tokamax_gmm_call`` / tiled XLA for small M.
      - ``impl="xla"`` executes the O(1)-scratch per-expert XLA tiled GEMM.
    On CPU-JAX, executes ``nvfp4_gmm_ref`` (or ``_xla_tiled_nvfp4_gmm`` when ``impl="xla"``).
    """
    import jax
    import jax.numpy as jnp

    out_dt = out_dtype if out_dtype is not None else jnp.bfloat16
    if impl == "xla":
        return _xla_tiled_nvfp4_gmm(
            lhs, rhs, rhs_scale, group_sizes,
            rhs_scale_2=rhs_scale_2, layout=layout, out_dtype=out_dt,
        )
    if impl == "ref" or str(jax.default_backend()) != "tpu":
        return nvfp4_gmm_ref(
            lhs, rhs, rhs_scale, group_sizes,
            rhs_scale_2=rhs_scale_2, layout=layout, out_dtype=out_dt,
        )
    if impl == "pallas":
        return pallas_nvfp4_g16_gmm(
            lhs, rhs, rhs_scale, group_sizes,
            rhs_scale_2=rhs_scale_2, layout=layout, out_dtype=out_dt,
        )

    f4_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else None
    if f4_dt is not None and rhs.dtype == f4_dt and layout == "kn" and rhs_scale_2 is None:
        rs_4d = jnp.expand_dims(rhs_scale, 2) if rhs_scale.ndim == 3 else rhs_scale
        if (
            impl == "auto"
            and int(lhs.shape[0]) >= 128
            and (int(rhs.shape[1]) % 128) == 0
            and (int(rhs.shape[2]) % 128) == 0
        ):
            return pallas_nvfp4_g16_gmm(lhs, rhs, rs_4d, group_sizes, out_dtype=out_dt)
        try:
            from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call

            return tokamax_gmm_call(
                lhs=jnp.asarray(lhs, dtype=jnp.bfloat16),
                rhs=rhs,
                rhs_scale=rs_4d,
                rhs_bias=None,
                group_sizes=group_sizes,
                out_dtype=out_dt,
                rhs_quant_dtype=f4_dt,
                maybe_quantize_lhs=False,
                use_tokamax=True,
                multi_core=True,
            )
        except (ImportError, NotImplementedError, ValueError):
            return _xla_tiled_nvfp4_gmm(
                lhs, rhs, rs_4d, group_sizes, layout=layout, out_dtype=out_dt,
            )

    return _xla_tiled_nvfp4_gmm(
        lhs, rhs, rhs_scale, group_sizes,
        rhs_scale_2=rhs_scale_2, layout=layout, out_dtype=out_dt,
    )


def nvfp4_moe_ffn(
    lhs_sorted: Any,
    w13_q: Any,
    w13_s: Any,
    w2_q: Any,
    w2_s: Any,
    group_sizes: Any,
    *,
    activation: str = "silu",
    w13_s2: Optional[Any] = None,
    w2_s2: Optional[Any] = None,
    layout: str = "kn",
    out_dtype: Any = None,
    impl: str = "auto",
) -> Any:
    """Two-GEMM MoE FFN over sorted tokens: ``gate_up(NVFP4 g16) -> SwiGLU -> down(NVFP4 g16)``."""
    import jax.numpy as jnp

    out1 = nvfp4_gmm(
        lhs_sorted, w13_q, w13_s, group_sizes,
        rhs_scale_2=w13_s2, layout=layout, out_dtype=jnp.float32, impl=impl,
    )
    act = apply_moe_activation(out1, activation=activation)
    out2 = nvfp4_gmm(
        act, w2_q, w2_s, group_sizes,
        rhs_scale_2=w2_s2, layout=layout, out_dtype=out_dtype, impl=impl,
    )
    return out2
