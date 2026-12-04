# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 (group_size=16) grouped GEMM (``tokamax_gmm_call`` + XLA/ref) and FFN."""

from __future__ import annotations

from typing import Any, Optional

from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation

from .quantize import dequant_nvfp4_g16, has_native_fp4

__all__ = [
    "nvfp4_gmm",
    "nvfp4_gmm_ref",
    "nvfp4_moe_ffn",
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
    """Exact pure-JAX NVFP4 g16 grouped matmul reference (runs on CPU-JAX and TPU)."""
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


def _tokamax_nvfp4_gmm(
    lhs: Any,
    rhs: Any,
    rhs_scale: Any,
    group_sizes: Any,
    *,
    out_dt: Any,
    f4_dt: Any,
    fuse_act: Optional[str] = None,
) -> Any:
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    import jax.numpy as jnp

    rs_4d = jnp.expand_dims(rhs_scale, 2) if rhs_scale.ndim == 3 else rhs_scale
    return tokamax_gmm_call(
        lhs=jnp.asarray(lhs, dtype=jnp.bfloat16),
        rhs=rhs,
        rhs_scale=rs_4d.astype(jnp.bfloat16) if rs_4d.dtype == jnp.float32 else rs_4d,
        rhs_bias=None,
        group_sizes=group_sizes,
        fuse_act=fuse_act,
        out_dtype=out_dt,
        rhs_quant_dtype=f4_dt,
        maybe_quantize_lhs=False,
        use_tokamax=True,
        multi_core=True,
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
    """Unified NVFP4 g16 grouped GEMM entrypoint (``tokamax_gmm_call`` on TPU, ``nvfp4_gmm_ref`` on CPU)."""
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

    f4_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else None
    if f4_dt is not None and rhs.dtype == f4_dt and layout == "kn" and rhs_scale_2 is None:
        try:
            return _tokamax_nvfp4_gmm(lhs, rhs, rhs_scale, group_sizes, out_dt=out_dt, f4_dt=f4_dt)
        except (ImportError, NotImplementedError, ValueError):
            pass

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
    import jax
    import jax.numpy as jnp

    out_dt = out_dtype if out_dtype is not None else jnp.bfloat16
    f4_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else None
    if (
        str(jax.default_backend()) == "tpu"
        and impl in ("auto", "tokamax")
        and layout == "kn"
        and w13_s2 is None
        and w2_s2 is None
        and f4_dt is not None
        and w13_q.dtype == f4_dt
        and w2_q.dtype == f4_dt
        and int(w13_q.shape[-1]) % 256 == 0
    ):
        try:
            act = _tokamax_nvfp4_gmm(
                lhs_sorted, w13_q, w13_s, group_sizes,
                out_dt=jnp.bfloat16, f4_dt=f4_dt, fuse_act=activation,
            )
            return _tokamax_nvfp4_gmm(act, w2_q, w2_s, group_sizes, out_dt=out_dt, f4_dt=f4_dt)
        except (ImportError, NotImplementedError, ValueError):
            pass

    out1 = nvfp4_gmm(
        lhs_sorted, w13_q, w13_s, group_sizes,
        rhs_scale_2=w13_s2, layout=layout, out_dtype=jnp.float32, impl=impl,
    )
    act = apply_moe_activation(out1, activation=activation)
    return nvfp4_gmm(
        act, w2_q, w2_s, group_sizes,
        rhs_scale_2=w2_s2, layout=layout, out_dtype=out_dt, impl=impl,
    )
