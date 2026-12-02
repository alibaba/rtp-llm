"""W4A8 (MXFP4 x MXFP8 g32) MoE GEMM & FFN kernels for TPU v7x and CPU fallback."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ._pallas_gmm import _cpu_grouped_matmul_w4a8, pallas_mxfp4_mxfp8_gmm
from .quantize import (
    MXFP_GROUP_SIZE, dequant_mxfp4_g32, dequant_mxfp8_g32, e8m0_to_fp32, has_native_e8m0, has_native_fp4,
    quantize_mxfp8_g32,
)

__all__ = [
    "apply_moe_activation", "mxfp_moe_ffn", "mxfp_moe_gemm", "pallas_mxfp4_mxfp8_gmm",
    "probe_tpu_mxfp_capabilities", "scaled_matmul_moe_3d", "tokamax_w4a8_gmm",
]


def probe_tpu_mxfp_capabilities() -> Dict[str, Any]:
    """Return active JAX/TPU MXFP4 x MXFP8 hardware and primitive capabilities."""
    import jax

    devs = jax.devices()
    dev_kind = str(devs[0].device_kind) if devs else "none"
    modern_jax = tuple(jax.__version_info__[:2]) >= (0, 5)
    return {
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "device_count": len(devs),
        "device_kind": dev_kind,
        "has_e4m3fn": True,
        "has_e8m0fnu": has_native_e8m0(),
        "has_e2m1fn": has_native_fp4(),
        "has_scaled_matmul": modern_jax,
        "has_ragged_all_to_all": modern_jax,
    }


def _parse_clamp_limit(activation: str) -> Optional[float]:
    act = activation.strip().lower()
    if act == "silu_and_mul_with_clamp":
        return 10.0
    if act.startswith("silu_and_mul_with_clamp:"):
        return float(act.split(":", 1)[1])
    return None


def apply_moe_activation(gate_up: Any, activation: str = "silu") -> Any:
    """Apply gated MoE activation on concatenated ``[..., 2 * I]`` (gate | up)."""
    import jax
    import jax.numpy as jnp

    half = int(gate_up.shape[-1]) // 2
    if int(gate_up.shape[-1]) != 2 * half:
        raise ValueError(f"Expected even last dim for gated activation, got {gate_up.shape}.")
    gate = gate_up[..., :half].astype(jnp.float32)
    up = gate_up[..., half:].astype(jnp.float32)
    act = activation.strip().lower()
    clamp_limit = _parse_clamp_limit(act)
    if clamp_limit is not None:
        gate = jnp.minimum(gate, jnp.float32(clamp_limit))
        up = jnp.clip(up, -jnp.float32(clamp_limit), jnp.float32(clamp_limit))
        out = jax.nn.silu(gate) * up
    elif act in ("silu", "swiglu"):
        out = jax.nn.silu(gate) * up
    else:
        raise ValueError(f"Unsupported MoE activation: {activation!r}")
    return out.astype(gate_up.dtype)


def scaled_matmul_moe_3d(
    lhs_q: Any, lhs_s: Any, rhs_q: Any, rhs_s: Any, *, rhs_layout: str = "nk", out_dtype: Any = None,
) -> Any:
    """Batched 3D W4A8 matmul ``[E, M, K] x [E, N, K] -> [E, M, N]`` via ``jax.nn.scaled_matmul``."""
    import jax
    import jax.numpy as jnp

    if out_dtype is None:
        out_dtype = jnp.bfloat16
    squeeze_b = lhs_q.ndim == 2
    lq = lhs_q[None, ...] if squeeze_b else lhs_q
    ls = lhs_s[None, ...] if squeeze_b else lhs_s
    rq = rhs_q[None, ...] if rhs_q.ndim == 2 else rhs_q
    rs = rhs_s[None, ...] if rhs_s.ndim == 2 else rhs_s
    if rhs_layout == "kn":
        rq = jnp.swapaxes(rq, -2, -1)
        rs = jnp.swapaxes(rs, -2, -1)

    has_scaled_mm = tuple(jax.__version_info__[:2]) >= (0, 5)
    can_scaled = (
        jax.default_backend() == "tpu"
        and has_scaled_mm
        and has_native_fp4()
        and has_native_e8m0()
        and lq.dtype == jnp.float8_e4m3fn
        and rq.dtype == jnp.float4_e2m1fn
    )
    if can_scaled:
        y = jax.nn.scaled_matmul(lq, rq, ls, rs, preferred_element_type=jnp.float32)
    else:
        lf = dequant_mxfp8_g32(lq, ls, out_dtype=jnp.float32)
        rf = dequant_mxfp4_g32(rq, rs, out_dtype=jnp.float32)
        y = jnp.matmul(lf, jnp.swapaxes(rf, -2, -1), preferred_element_type=jnp.float32)
    y = y.astype(out_dtype)
    return y[0] if squeeze_b else y


def _requant_to_block_kn(rhs_q_kn: Any, rhs_s_kn: Any, block_size: int) -> Any:
    """Requantize g32 MXFP4 [E, K, N] -> per-block_size [E, K//block_size, N] for Tokamax >=256."""
    import jax.numpy as jnp

    e_num, k_dim, n_dim = int(rhs_q_kn.shape[0]), int(rhs_q_kn.shape[1]), int(rhs_q_kn.shape[2])
    wf = dequant_mxfp4_g32(rhs_q_kn, rhs_s_kn, transposed_kn=True, out_dtype=jnp.float32)
    n_blk = k_dim // block_size
    wb = wf.reshape(e_num, n_blk, block_size, n_dim)
    amax = jnp.max(jnp.abs(wb), axis=2, keepdims=True)
    scale = jnp.where(amax > 0.0, amax / jnp.float32(6.0), jnp.float32(1.0))
    wq = jnp.clip(wb / scale, -6.0, 6.0).reshape(e_num, k_dim, n_dim).astype(jnp.float4_e2m1fn)
    return wq, scale[:, :, 0, :].astype(jnp.bfloat16)


def tokamax_w4a8_gmm(
    lhs_or_q: Any, lhs_s: Optional[Any], rhs_q: Any, rhs_s: Any, group_sizes: Any, *, rhs_layout: str = "nk",
    out_dtype: Any = None, rhs_block_size: int = 32, fuse_act: Optional[str] = None,
    interleave_fused_rhs: bool = True,
) -> Any:
    """Grouped W4A8 matmul via MegaCore ``tokamax_gmm_call`` (CPU pure-JAX fallback)."""
    import jax
    import jax.numpy as jnp

    if out_dtype is None:
        out_dtype = jnp.bfloat16
    if jax.default_backend() != "tpu" or not has_native_fp4():
        if lhs_s is None:
            lq, ls = quantize_mxfp8_g32(lhs_or_q)
        else:
            lq, ls = lhs_or_q, lhs_s
        y = _cpu_grouped_matmul_w4a8(lq, ls, rhs_q, rhs_s, group_sizes, rhs_layout=rhs_layout, out_dtype=out_dtype)
        return apply_moe_activation(y, activation=fuse_act) if fuse_act is not None else y

    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call

    rhs_kn = jnp.swapaxes(rhs_q, 1, 2) if rhs_layout == "nk" else rhs_q
    rhs_s_kn = (jnp.swapaxes(rhs_s, 1, 2) if (rhs_layout == "nk" and rhs_s.ndim == 3) else rhs_s)
    k_dim = int(rhs_kn.shape[1])
    lhs_bf16 = (
        lhs_or_q.astype(jnp.bfloat16)
        if lhs_s is None
        else dequant_mxfp8_g32(lhs_or_q, lhs_s, out_dtype=jnp.bfloat16)
    )

    if rhs_block_size >= 256 and (k_dim % rhs_block_size == 0):
        expected_g32 = k_dim // MXFP_GROUP_SIZE
        if int(rhs_s_kn.shape[1]) == expected_g32:
            rhs_in, rhs_s_in = _requant_to_block_kn(rhs_kn, rhs_s_kn, rhs_block_size)
        else:
            rhs_in = rhs_kn
            rhs_s_in = (
                rhs_s_kn.astype(jnp.bfloat16)
                if rhs_s_kn.dtype in (jnp.bfloat16, jnp.float32)
                else e8m0_to_fp32(rhs_s_kn).astype(jnp.bfloat16)
            )
        maybe_qlhs = True
        lhs_qdtype = jnp.dtype(jnp.float8_e4m3fn)
    else:
        rhs_in = rhs_kn
        rhs_s_in = (
            rhs_s_kn.astype(jnp.bfloat16)
            if rhs_s_kn.dtype in (jnp.bfloat16, jnp.float32)
            else e8m0_to_fp32(rhs_s_kn).astype(jnp.bfloat16)
        )
        maybe_qlhs = False
        lhs_qdtype = None

    rhs_s_4d = rhs_s_in[:, :, None, :] if rhs_s_in.ndim == 3 else rhs_s_in
    _ = interleave_fused_rhs
    can_fuse = (fuse_act is not None) and (int(rhs_in.shape[-1]) % 256 == 0)
    y = tokamax_gmm_call(
        lhs_bf16, rhs_in, rhs_s_4d, None, jnp.asarray(group_sizes, dtype=jnp.int32),
        fuse_act=fuse_act if can_fuse else None, out_dtype=jnp.dtype(out_dtype),
        rhs_quant_dtype=jnp.dtype(jnp.float4_e2m1fn), lhs_quant_dtype=lhs_qdtype, maybe_quantize_lhs=maybe_qlhs,
        use_tokamax=True, multi_core=True,
    )
    if fuse_act is not None and not can_fuse:
        return apply_moe_activation(y, activation=fuse_act)
    return y


def mxfp_moe_gemm(
    lhs_q: Any, lhs_s: Optional[Any], rhs_q: Any, rhs_s: Any, group_sizes: Optional[Any] = None, *,
    rhs_layout: str = "nk", mode: str = "auto", out_dtype: Any = None,
) -> Any:
    """Unified W4A8 MoE GEMM selector across ``scaled_matmul``, Pallas GMM, and Tokamax."""
    import jax.numpy as jnp

    if out_dtype is None:
        out_dtype = jnp.bfloat16
    sel = mode.lower()
    if sel == "auto":
        sel = "scaled_matmul" if lhs_q.ndim == 3 else "tokamax"

    if sel == "scaled_matmul":
        if lhs_s is None:
            lhs_q, lhs_s = quantize_mxfp8_g32(lhs_q)
        return scaled_matmul_moe_3d(lhs_q, lhs_s, rhs_q, rhs_s, rhs_layout=rhs_layout, out_dtype=out_dtype)
    if group_sizes is None:
        raise ValueError(f"mode={sel!r} requires group_sizes for 2D ragged LHS [M, K].")
    if sel in ("pallas_gmm", "pallas", "pallas_dequant"):
        if lhs_s is None:
            lhs_q, lhs_s = quantize_mxfp8_g32(lhs_q)
        return pallas_mxfp4_mxfp8_gmm(
            lhs_q, lhs_s, rhs_q, rhs_s, group_sizes,
            rhs_layout=rhs_layout, out_dtype=out_dtype, inner_mode="dequant_bf16",
        )
    if sel == "pallas_e4m3":
        if lhs_s is None:
            lhs_q, lhs_s = quantize_mxfp8_g32(lhs_q)
        return pallas_mxfp4_mxfp8_gmm(
            lhs_q, lhs_s, rhs_q, rhs_s, group_sizes,
            rhs_layout=rhs_layout, out_dtype=out_dtype, inner_mode="e4m3_k32",
        )
    if sel in ("tokamax", "tokamax_g32"):
        return tokamax_w4a8_gmm(
            lhs_q, lhs_s, rhs_q, rhs_s, group_sizes, rhs_layout=rhs_layout, out_dtype=out_dtype, rhs_block_size=32,
        )
    if sel == "tokamax_b256":
        return tokamax_w4a8_gmm(
            lhs_q, lhs_s, rhs_q, rhs_s, group_sizes, rhs_layout=rhs_layout, out_dtype=out_dtype, rhs_block_size=256,
        )
    raise ValueError(f"Unknown mxfp_moe_gemm mode: {mode!r}")


def mxfp_moe_ffn(
    x_or_xq: Any, lhs_s: Optional[Any], w_gate_up_q: Any, w_gate_up_s: Any, w_down_q: Any, w_down_s: Any,
    group_sizes: Optional[Any] = None, *, activation: str = "silu", rhs_layout: str = "nk", mode: str = "auto",
    out_dtype: Any = None, interleaved_gate_up: bool = False,
) -> Any:
    """Full W4A8 MoE FFN: ``gate_up GEMM (+ fused act) -> down GEMM``."""
    import jax.numpy as jnp

    if out_dtype is None:
        out_dtype = jnp.bfloat16
    sel = mode.lower()
    if sel == "auto":
        sel = "scaled_matmul" if x_or_xq.ndim == 3 else "tokamax"

    if sel in ("tokamax_fused", "tokamax_b256_fused"):
        if group_sizes is None:
            raise ValueError(f"mode={sel!r} requires group_sizes.")
        blk = 256 if sel == "tokamax_b256_fused" else 32
        act = tokamax_w4a8_gmm(
            x_or_xq, lhs_s, w_gate_up_q, w_gate_up_s, group_sizes,
            rhs_layout=rhs_layout, out_dtype=out_dtype, rhs_block_size=blk,
            fuse_act=activation, interleave_fused_rhs=not interleaved_gate_up,
        )
        return tokamax_w4a8_gmm(
            act, None, w_down_q, w_down_s, group_sizes,
            rhs_layout=rhs_layout, out_dtype=out_dtype, rhs_block_size=blk,
        )

    is_tok = sel in ("tokamax", "tokamax_g32", "tokamax_b256")
    if lhs_s is None and not is_tok:
        xq, ls = quantize_mxfp8_g32(x_or_xq)
    else:
        xq, ls = x_or_xq, lhs_s

    gate_up = mxfp_moe_gemm(
        xq, ls, w_gate_up_q, w_gate_up_s, group_sizes, rhs_layout=rhs_layout, mode=sel, out_dtype=out_dtype,
    )
    act = apply_moe_activation(gate_up, activation=activation)
    if is_tok:
        return mxfp_moe_gemm(
            act, None, w_down_q, w_down_s, group_sizes, rhs_layout=rhs_layout, mode=sel, out_dtype=out_dtype,
        )
    act_q, act_s = quantize_mxfp8_g32(act)
    return mxfp_moe_gemm(
        act_q, act_s, w_down_q, w_down_s, group_sizes, rhs_layout=rhs_layout, mode=sel, out_dtype=out_dtype,
    )
