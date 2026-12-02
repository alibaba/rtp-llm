# -*- coding: utf-8 -*-
"""Unified HyperConnection (Qwen3.8) and manifold-constrained mHC (DSV4.1) blocks."""
from __future__ import annotations

from typing import Any, Tuple

from rtp_llm.tpu.worker.modules.base.linear import bf16_dot, merged_linear_bf16
from rtp_llm.tpu.worker.modules.base.norms import grouped_gemma_rms_norm

__all__ = [
    "fast_mhc_post", "fast_mhc_pre_mixes", "hc_before_bf16",
    "hc_combine_bf16", "mhc_collapse", "mhc_post", "mhc_pre",
]


def hc_before_bf16(jnp: Any, lax: Any, h: Any, w: Any, hidden_size: int, hc_count: int) -> Tuple[Any, Any]:
    """Qwen3.8 HyperConnection pre-block mixing returning ``(mixed [T, H], inject [T, hc])``."""
    f32 = jnp.float32
    normed = grouped_gemma_rms_norm(h, w.hc_norm, hidden_size, jnp=jnp, lax=lax)
    down_inject = w.down_inject
    if down_inject is not None:
        down_out, inj_raw = merged_linear_bf16(normed, down_inject, (int(w.mix_down.shape[0]), int(w.block_inject.shape[0])), lax=lax, jnp=jnp)
    else:
        down_out, inj_raw = bf16_dot(normed, w.mix_down, lax=lax, jnp=jnp), bf16_dot(normed, w.block_inject, lax=lax, jnp=jnp)
    hc_f = f32(hc_count)
    w_down = down_out / hc_f
    w_down = w_down * (f32(1.0) / (f32(1.0) + jnp.exp(-w_down)))
    up_logits = bf16_dot(w_down, w.mix_up, lax=lax, jnp=jnp)
    shp = (*normed.shape[:-1], int(hc_count), int(hidden_size))
    w_up = (f32(1.0) / (f32(1.0) + jnp.exp(-up_logits))).reshape(shp)
    return jnp.mean(w_up * normed.reshape(shp), axis=-2), f32(2.0) / (f32(1.0) + jnp.exp(-(inj_raw / hc_f)))


def hc_combine_bf16(jnp: Any, h: Any, block_out: Any, inject: Any) -> Any:
    """Qwen3.8 HyperConnection residual injection ``h + inject * block_out``."""
    f32 = jnp.float32
    return (jnp.asarray(h, f32) + (jnp.asarray(block_out, f32)[:, None, :] * jnp.asarray(inject, f32)[:, :, None]).reshape(h.shape)).astype(f32)


def fast_mhc_pre_mixes(residual: Any, fn: Any, rms_eps: float) -> Tuple[Any, Any]:
    """Run TPU Pallas ``mhc_pre_mixes`` and return ``(mixes, rsqrt)`` on bf16 residuals."""
    import jax, jax.numpy as jnp
    from rtp_llm.tpu.worker.kernels.dsv4 import mhc_pre_mixes
    flat = residual.reshape(int(residual.shape[0]), -1)
    mixes_raw, sqrsum = mhc_pre_mixes(flat, fn.astype(jnp.float32), vmem_limit_bytes=48 * 1024 * 1024)
    rsqrt = jax.lax.rsqrt(sqrsum / jnp.float32(flat.shape[1]) + jnp.float32(rms_eps))
    return mixes_raw * rsqrt, rsqrt


def fast_mhc_post(x: Any, residual: Any, post: Any, comb: Any) -> Any:
    """Run TPU Pallas ``mhc_post_2d`` on bf16 residuals."""
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.kernels.dsv4 import mhc_post_2d
    t_len, hc_mult, hidden = (int(v) for v in residual.shape)
    return mhc_post_2d(
        x.astype(jnp.bfloat16), residual.reshape(t_len, hc_mult * hidden),
        post.astype(jnp.float32).reshape(t_len, hc_mult), comb.astype(jnp.float32), vmem_limit_bytes=48 * 1024 * 1024,
    ).reshape(t_len, hc_mult, hidden)


def mhc_pre(
    residual: Any, fn: Any, scale: Any, base: Any, prev_pre_mix: Any, *,
    hc_mult: int = 4, hc_sinkhorn_iters: int = 20, hc_eps: float = 1e-6, rms_eps: float = 1e-6, comb_gated: bool = False,
) -> Tuple[Any, Any, Any, Any]:
    """DSV4.1 mHC Sinkhorn pre-mix returning ``(y, post_3d, comb, pre_mix)``."""
    import jax, jax.numpy as jnp
    t_len, f32 = int(residual.shape[0]), jnp.float32
    if str(jax.default_backend()) == "tpu" and residual.dtype == jnp.bfloat16 and t_len > 16:
        mixes, _ = fast_mhc_pre_mixes(residual, fn, rms_eps)
    else:
        flat = residual.reshape(t_len, -1).astype(f32)
        mixes = (flat @ jnp.transpose(fn.astype(f32))) * jax.lax.rsqrt(jnp.mean(jnp.square(flat), axis=-1, keepdims=True) + f32(rms_eps))
    pre = jax.nn.sigmoid(mixes[..., :hc_mult] * scale[0] + base[:hc_mult]) + hc_eps
    post = 2.0 * jax.nn.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * scale[1] + base[hc_mult : 2 * hc_mult])
    comb_in = mixes[..., 2 * hc_mult :].reshape(t_len, hc_mult, hc_mult)
    comb = jax.nn.softmax(comb_in * scale[2] + base[2 * hc_mult :].reshape(1, hc_mult, hc_mult) if comb_gated else comb_in, axis=-1) + hc_eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + hc_eps)
    for _ in range(max(int(hc_sinkhorn_iters) - 1, 0)):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + hc_eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + hc_eps)
    return mhc_collapse(residual, prev_pre_mix), post[:, :, None], comb, pre


def mhc_post(x: Any, residual: Any, post: Any, comb: Any) -> Any:
    """DSV4.1 mHC post-block residual combine ``post * x + comb^T @ residual``."""
    import jax, jax.numpy as jnp
    if str(jax.default_backend()) == "tpu" and residual.dtype == jnp.bfloat16 and int(residual.shape[0]) > 16:
        return fast_mhc_post(x, residual, post, comb)
    f32 = jnp.float32
    return (post.astype(f32) * x.astype(f32)[:, None, :] + jnp.matmul(jnp.transpose(comb, (0, 2, 1)).astype(f32), residual.astype(f32))).astype(residual.dtype)


def mhc_collapse(residual: Any, prev_pre_mix: Any) -> Any:
    """Collapse multi-stream mHC residual ``[T, hc_mult, H]`` into single stream ``[T, H]``."""
    if prev_pre_mix is None:
        return residual[:, 0, :]
    import jax.numpy as jnp
    return jnp.sum(residual.astype(jnp.float32) * prev_pre_mix[:, :, None], axis=1).astype(residual.dtype)
