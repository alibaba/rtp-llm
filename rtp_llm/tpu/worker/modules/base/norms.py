# -*- coding: utf-8 -*-
"""Unified JAX normalization and activation primitives (strictly using ``lax.rsqrt``)."""
from __future__ import annotations

from typing import Any, Optional, Tuple

__all__ = [
    "gated_rms_norm", "grouped_gemma_rms_norm", "layer_norm", "pin_bf16",
    "rms_norm", "sigmoid", "silu", "silu_mul", "zero_centered_rms_norm",
]


def _resolve_jnp_lax(jnp: Any, lax: Any) -> Tuple[Any, Any]:
    if jnp is not None and lax is not None:
        return jnp, lax
    import jax, jax.numpy as _jnp
    return (_jnp if jnp is None else jnp), (jax.lax if lax is None else lax)


def pin_bf16(x: Any, parity: bool = True, *, jnp: Any = None, lax: Any = None) -> Any:
    """Round float32 tensor onto the bfloat16 grid via RNE when ``parity=True``."""
    if not parity:
        return x
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    return lax.reduce_precision(jnp.asarray(x, jnp.float32), 8, 7)


def rms_norm(
    x: Any, weight: Any, eps: float = 1e-6, *, zero_centered: bool = False, out_dtype: Any = None,
    cast_before_scale: bool = False, pin: bool = False, jnp: Any = None, lax: Any = None,
) -> Any:
    """Float32 RMSNorm (or Gemma ``1 + weight`` RMSNorm) strictly using ``lax.rsqrt``."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    f32, xf = jnp.float32, jnp.asarray(x, jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + f32(eps))
    tgt = x.dtype if out_dtype is None else out_dtype
    if zero_centered:
        y = normed * (f32(1.0) + jnp.asarray(weight, f32))
        return (lax.reduce_precision(y, 8, 7) if pin else y).astype(tgt)
    if cast_before_scale:
        if pin:
            normed = lax.reduce_precision(normed, 8, 7)
        return (normed.astype(tgt) * jnp.asarray(weight, tgt)).astype(tgt)
    y = normed * jnp.asarray(weight, f32)
    if pin:
        y = lax.reduce_precision(y, 8, 7)
        return y if out_dtype is None else y.astype(out_dtype)
    return y.astype(tgt)


def zero_centered_rms_norm(
    x: Any, weight: Any, eps: float = 1e-6, *, out_dtype: Any = None, jnp: Any = None, lax: Any = None,
) -> Any:
    """Gemma-style ``(1 + weight)`` RMSNorm strictly using ``lax.rsqrt``."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    f32, xf = jnp.float32, jnp.asarray(x, jnp.float32)
    y = (xf * lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + f32(eps))) * (f32(1.0) + jnp.asarray(weight, f32))
    return y.astype(x.dtype if out_dtype is None else out_dtype)


def grouped_gemma_rms_norm(
    x: Any, scale: Any, group: int, eps: float = 1e-6, *, out_dtype: Any = None, jnp: Any = None, lax: Any = None,
) -> Any:
    """Group-wise Gemma ``(1 + scale)`` RMSNorm over trailing groups of size ``group``."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    f32, xf = jnp.float32, jnp.asarray(x, jnp.float32)
    grouped = xf.reshape(*xf.shape[:-1], -1, int(group))
    normed = (grouped * lax.rsqrt(jnp.mean(jnp.square(grouped), axis=-1, keepdims=True) + f32(eps))).reshape(xf.shape)
    return (normed * (f32(1.0) + jnp.asarray(scale, f32))).astype(f32 if out_dtype is None else out_dtype)


def layer_norm(
    x: Any, weight: Any, bias: Optional[Any] = None, eps: float = 1e-6, *,
    pin: bool = False, out_dtype: Any = None, jnp: Any = None, lax: Any = None,
) -> Any:
    """Float32 LayerNorm strictly using ``lax.rsqrt``."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    f32, xf = jnp.float32, jnp.asarray(x, jnp.float32)
    centered = xf - jnp.mean(xf, axis=-1, keepdims=True)
    y = centered * lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + f32(eps)) * jnp.asarray(weight, f32)
    if bias is not None:
        y = y + jnp.asarray(bias, f32)
    if pin:
        y = lax.reduce_precision(y, 8, 7)
        return y if out_dtype is None else y.astype(out_dtype)
    return y.astype(x.dtype if out_dtype is None else out_dtype)


def gated_rms_norm(
    core: Any, z: Any, weight: Any, *, gate_type: str = "silu", eps: float = 1e-6,
    out_dtype: Any = None, jnp: Any = None, lax: Any = None,
) -> Any:
    """RMSNorm followed by ``sigmoid(z)`` or ``silu(z)`` elementwise gating (GDN/KDA)."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    f32, cf, zf = jnp.float32, jnp.asarray(core, jnp.float32), jnp.asarray(z, jnp.float32)
    normed = cf * lax.rsqrt(jnp.mean(jnp.square(cf), axis=-1, keepdims=True) + f32(eps)) * jnp.asarray(weight, f32)
    sig = f32(1.0) / (f32(1.0) + jnp.exp(-zf))
    return (normed * (sig if gate_type == "sigmoid" else (zf * sig))).astype(f32 if out_dtype is None else out_dtype)


def sigmoid(x: Any, *, jnp: Any = None) -> Any:
    """Float32 logistic sigmoid ``1 / (1 + exp(-x))``."""
    if jnp is None:
        import jax.numpy as jnp
    return jnp.float32(1.0) / (jnp.float32(1.0) + jnp.exp(-jnp.asarray(x, jnp.float32)))


def silu(x: Any, *, pin: bool = False, jnp: Any = None, lax: Any = None) -> Any:
    """Float32 SiLU ``x * sigmoid(x)`` with optional bfloat16 grid pinning."""
    jnp, lax = _resolve_jnp_lax(jnp, lax)
    xf = jnp.asarray(x, jnp.float32)
    y = xf * (jnp.float32(1.0) / (jnp.float32(1.0) + jnp.exp(-xf)))
    return lax.reduce_precision(y, 8, 7) if pin else y


def silu_mul(gate: Any, up: Any, *, clamp_limit: float = 0.0, jnp: Any = None) -> Any:
    """SwiGLU activation ``silu(gate) * up`` with optional symmetric clamping."""
    if jnp is None:
        import jax.numpy as jnp
    f32, gf, uf = jnp.float32, jnp.asarray(gate, jnp.float32), jnp.asarray(up, jnp.float32)
    if clamp_limit and clamp_limit > 0.0:
        lim = f32(clamp_limit)
        gf, uf = jnp.clip(gf, None, lim), jnp.clip(uf, -lim, lim)
    return (gf * (f32(1.0) / (f32(1.0) + jnp.exp(-gf)))) * uf
