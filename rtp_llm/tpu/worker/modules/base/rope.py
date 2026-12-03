# -*- coding: utf-8 -*-
"""Unified JAX RoPE primitives strictly using exact ``positions / timescale`` division."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple

__all__ = [
    "ResolvedRopeParams",
    "apply_partial_rope", "apply_partial_rope_jax", "apply_rope", "apply_tail_rope",
    "mrope_cos_sin_device", "mrope_cos_sin_jax", "resolve_rope_params",
    "rope_cos_sin", "rope_cos_sin_device", "rope_cos_sin_jax", "rotary_dim_of",
    "yarn_get_mscale", "yarn_inv_freq_np", "yarn_rope_cos_sin",
]


@dataclass(frozen=True)
class ResolvedRopeParams:
    partial_rotary_factor: float = 1.0
    rope_theta: float = 1e7
    mrope_section: Tuple[int, int, int] = (0, 0, 0)
    rope_type: str = "default"
    factor: float = 1.0
    original_max_position_embeddings: int = 0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    mscale: float = 1.0
    mscale_all_dim: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "partial_rotary_factor": self.partial_rotary_factor,
            "rope_theta": self.rope_theta,
            "mrope_section": self.mrope_section,
            "rope_type": self.rope_type,
        }
        if self.rope_type == "yarn":
            out["factor"] = self.factor
            out["original_max_position_embeddings"] = self.original_max_position_embeddings
            out["beta_fast"] = self.beta_fast
            out["beta_slow"] = self.beta_slow
            out["mscale"] = self.mscale
            out["mscale_all_dim"] = self.mscale_all_dim
        return out

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        d = self.to_dict()
        return d[key] if key in d else default

    def __contains__(self, key: object) -> bool:
        return key in self.to_dict()


def _resolve_jnp(xp: Any) -> Any:
    if xp is not None:
        return xp
    import jax.numpy as jnp
    return jnp


def _expand_cs(cos: Any, sin: Any, ndim: int, xp: Any) -> Tuple[Any, Any]:
    c, s = cos.astype(xp.float32), sin.astype(xp.float32)
    while c.ndim < ndim:
        c, s = xp.expand_dims(c, axis=-2), xp.expand_dims(s, axis=-2)
    return c, s


def _rot_interleaved(x: Any, c: Any, s: Any, inverse: bool, xp: Any) -> Any:
    a, b = x[..., 0::2], x[..., 1::2]
    even, odd = (a * c + b * s, b * c - a * s) if inverse else (a * c - b * s, a * s + b * c)
    return xp.stack([even, odd], axis=-1).reshape(x.shape)


def rotary_dim_of(head_dim: int, partial_rotary_factor: float = 1.0) -> int:
    """Compute positive even rotary width ``int(head_dim * partial_rotary_factor)``."""
    rotary = int(head_dim * float(partial_rotary_factor))
    if rotary <= 0 or rotary % 2:
        raise ValueError(f"rotary_dim {rotary} must be positive even (head_dim={head_dim}, factor={partial_rotary_factor})")
    return rotary


def _yarn_correction_dim(num_rotations: float, dim: int, base: float, max_seq_len: int) -> float:
    return dim * math.log(max_seq_len / (num_rotations * 2.0 * math.pi)) / (2.0 * math.log(base))


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """Compute YaRN attention magnitude scale ``0.1 * mscale * log(scale) + 1`` for ``scale > 1``."""
    if float(scale) <= 1.0:
        return 1.0
    return 0.1 * float(mscale) * math.log(float(scale)) + 1.0


def _float_or(rp: Any, key: str, default: float) -> float:
    val = rp[key] if key in rp else None
    return float(default if val is None else val)


def _int_or(rp: Any, key: str, default: int) -> int:
    val = rp[key] if key in rp else None
    return int(default if val is None else val)


def yarn_inv_freq_np(
    dim: int, theta: float, factor: float, original_seq_len: int,
    beta_fast: float = 32.0, beta_slow: float = 1.0,
) -> Any:
    """Compute YaRN-blended float32 inverse frequencies ``[dim // 2]`` in NumPy."""
    import numpy as np
    half = int(dim) // 2
    low = max(int(math.floor(_yarn_correction_dim(float(beta_fast), int(dim), float(theta), int(original_seq_len)))), 0)
    high = min(int(math.ceil(_yarn_correction_dim(float(beta_slow), int(dim), float(theta), int(original_seq_len)))), int(dim) - 1)
    hi_f = float(high) + (0.001 if low == high else 0.0)
    idx = np.arange(half, dtype=np.float32)
    smooth = (1.0 - np.clip((idx - float(low)) / (hi_f - float(low)), 0.0, 1.0)).astype(np.float32)
    inv_extra = 1.0 / np.power(np.float32(theta), np.arange(0, int(dim), 2, dtype=np.float32) / float(dim))
    return ((inv_extra / float(factor)) * (1.0 - smooth) + inv_extra * smooth).astype(np.float32)


def _yarn_inv_freq(
    dim: int, theta: float, factor: float, original_seq_len: int, beta_fast: float, beta_slow: float, xp: Any,
) -> Any:
    return xp.asarray(yarn_inv_freq_np(dim, theta, factor, original_seq_len, beta_fast, beta_slow), xp.float32)


def _yarn_from_rope_params(rotary: int, theta: float, rope_parameters: Any, xp: Any) -> Tuple[Optional[Any], float]:
    if type(rope_parameters) is ResolvedRopeParams:
        if rope_parameters.rope_type != "yarn":
            return None, 1.0
        scale_factor = float(rope_parameters.factor)
        if scale_factor <= 1.0:
            return None, 1.0
        orig_max = int(rope_parameters.original_max_position_embeddings)
        if orig_max < 1:
            raise ValueError(f"yarn original_max_position_embeddings must be >= 1, got {orig_max}")
        beta_fast = float(rope_parameters.beta_fast)
        beta_slow = float(rope_parameters.beta_slow)
        y_mscale = float(rope_parameters.mscale)
        y_mscale_all = float(rope_parameters.mscale_all_dim)
    else:
        if not rope_parameters or str((rope_parameters["rope_type"] if "rope_type" in rope_parameters else None) or "default") != "yarn":
            return None, 1.0
        scale_factor = _float_or(rope_parameters, "factor", 1.0)
        if scale_factor <= 1.0:
            return None, 1.0
        orig_max = _int_or(rope_parameters, "original_max_position_embeddings", 0)
        if orig_max < 1:
            raise ValueError(f"yarn original_max_position_embeddings must be >= 1, got {orig_max}")
        beta_fast = _float_or(rope_parameters, "beta_fast", 32.0)
        beta_slow = _float_or(rope_parameters, "beta_slow", 1.0)
        y_mscale = _float_or(rope_parameters, "mscale", 1.0)
        y_mscale_all = _float_or(rope_parameters, "mscale_all_dim", 0.0)
    inv_freq = _yarn_inv_freq(rotary, float(theta), scale_factor, orig_max, beta_fast, beta_slow, xp)
    att_mscale = yarn_get_mscale(scale_factor, y_mscale) / yarn_get_mscale(scale_factor, y_mscale_all)
    return inv_freq, float(att_mscale)


def _apply_att_mscale(cos_t: Any, sin_t: Any, att_mscale: float, xp: Any) -> Tuple[Any, Any]:
    if att_mscale == 1.0:
        return cos_t, sin_t
    ms = xp.asarray(att_mscale, xp.float32)
    return (cos_t * ms).astype(xp.float32), (sin_t * ms).astype(xp.float32)


def resolve_rope_params(rope_parameters: Any, head_dim: int) -> ResolvedRopeParams:
    """Normalize config ``rope_parameters`` into ``ResolvedRopeParams``."""
    if type(rope_parameters) is ResolvedRopeParams:
        return rope_parameters
    rp = dict(rope_parameters or {})
    factor = _float_or(rp, "partial_rotary_factor", 1.0)
    section = rp["mrope_section"] if "mrope_section" in rp else None
    sec = (0, 0, 0) if section is None else (int(section[0]), int(section[1]), int(section[2]))
    if sum(sec) == 0:
        sec = (rotary_dim_of(head_dim, factor) // 2, 0, 0)
    rope_type = str((rp["rope_type"] if "rope_type" in rp else None) or "default")
    if rope_type not in ("default", "yarn"):
        raise ValueError(f"unsupported rope_type {rope_type!r}")
    rope_theta = _float_or(rp, "rope_theta", 1e7)
    if rope_type == "yarn":
        y_factor = _float_or(rp, "factor", 1.0)
        y_orig = _int_or(rp, "original_max_position_embeddings", 0)
        beta_fast, beta_slow = _float_or(rp, "beta_fast", 32.0), _float_or(rp, "beta_slow", 1.0)
        y_mscale, y_mscale_all = _float_or(rp, "mscale", 1.0), _float_or(rp, "mscale_all_dim", 0.0)
        if y_factor < 1.0:
            raise ValueError(f"yarn factor must be >= 1.0, got {y_factor}")
        if y_orig < 1:
            raise ValueError(f"yarn original_max_position_embeddings must be >= 1, got {y_orig}")
        if beta_slow <= 0.0 or beta_fast <= beta_slow:
            raise ValueError(f"invalid yarn beta_fast/beta_slow: {beta_fast}/{beta_slow}")
        return ResolvedRopeParams(
            partial_rotary_factor=factor,
            rope_theta=rope_theta,
            mrope_section=sec,
            rope_type=rope_type,
            factor=y_factor,
            original_max_position_embeddings=y_orig,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            mscale=y_mscale,
            mscale_all_dim=y_mscale_all,
        )
    return ResolvedRopeParams(
        partial_rotary_factor=factor,
        rope_theta=rope_theta,
        mrope_section=sec,
        rope_type=rope_type,
    )


def rope_cos_sin(
    positions: Any, rope_dim: int, theta: float = 10000.0, *, partial_rotary_factor: float = 1.0,
    duplicate_half: bool = False, out_dtype: Any = None, jnp: Any = None, rope_parameters: Any = None,
) -> Tuple[Any, Any]:
    """Compute RoPE ``(cos, sin)`` via exact ``positions / timescale`` division (with optional YaRN)."""
    xp = _resolve_jnp(jnp)
    rotary = rotary_dim_of(rope_dim, partial_rotary_factor)
    pos = xp.asarray(positions, xp.float32)
    yarn_inv, att_mscale = _yarn_from_rope_params(rotary, float(theta), rope_parameters, xp)
    if yarn_inv is not None:
        freqs = pos[:, None] * yarn_inv[None, :] if pos.ndim == 1 else pos[..., None] * yarn_inv
    else:
        timescale = xp.asarray(1.0, xp.float32) * (xp.asarray(theta, xp.float32) ** (2.0 * xp.arange(rotary // 2, dtype=xp.float32) / float(rotary)))
        freqs = pos[:, None] / timescale[None, :] if pos.ndim == 1 else pos[..., None] / timescale
    emb = xp.concatenate([freqs, freqs], axis=-1) if duplicate_half else freqs
    cos_t, sin_t = _apply_att_mscale(xp.cos(emb).astype(xp.float32), xp.sin(emb).astype(xp.float32), att_mscale, xp)
    return (cos_t.astype(out_dtype), sin_t.astype(out_dtype)) if out_dtype is not None else (cos_t, sin_t)


def rope_cos_sin_jax(
    positions: Any, rotary_dim: int, theta: float, xp: Any = None, *, rope_parameters: Any = None,
) -> Tuple[Any, Any]:
    """Compute duplicated-half partial RoPE ``(cos, sin)`` of shape ``(*positions.shape, rotary_dim)``."""
    return rope_cos_sin(
        positions, int(rotary_dim), float(theta), partial_rotary_factor=1.0,
        duplicate_half=True, jnp=xp, rope_parameters=rope_parameters,
    )


def rope_cos_sin_device(
    positions: Any, head_dim: int, partial_rotary_factor: float = 1.0, theta: float = 1e7,
    xp: Any = None, *, rope_parameters: Any = None,
) -> Tuple[Any, Any]:
    """Compute duplicated-half partial RoPE ``(cos, sin)`` of shape ``(..., rotary_dim)``."""
    return rope_cos_sin(
        positions, head_dim, theta, partial_rotary_factor=partial_rotary_factor,
        duplicate_half=True, jnp=xp, rope_parameters=rope_parameters,
    )


def mrope_cos_sin_jax(
    mrope_positions: Any, rotary_dim: int, mrope_section: Sequence[int], theta: float,
    xp: Any = None, *, is_3d: Optional[bool] = None, rope_parameters: Any = None,
) -> Tuple[Any, Any]:
    """Compute 3D interleaved MRoPE ``(cos, sin)`` matching Qwen3.5 / Qwen4Exp NeoX layout."""
    xp = _resolve_jnp(xp)
    rotary = int(rotary_dim)
    if rotary <= 0 or rotary % 2:
        raise ValueError(f"rotary_dim {rotary} must be positive even")
    half = rotary // 2
    if len(mrope_section) != 3:
        raise ValueError(f"mrope_section must have 3 elements, got {list(mrope_section)}")
    sec = (int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2]))
    if sum(sec) != 0 and sum(sec) != half:
        raise ValueError(f"mrope_section {list(mrope_section)} sum != rotary/2 ({half})")
    mpos = xp.asarray(mrope_positions, xp.float32)
    if is_3d is False or mpos.ndim <= 1:
        return rope_cos_sin_jax(mpos, rotary, theta, xp, rope_parameters=rope_parameters)
    if int(mpos.shape[0]) != 3:
        if is_3d is True:
            raise ValueError(f"expected 3-axis mrope_positions, got shape {mpos.shape}")
        return rope_cos_sin_jax(mpos, rotary, theta, xp, rope_parameters=rope_parameters)
    yarn_inv, att_mscale = _yarn_from_rope_params(rotary, float(theta), rope_parameters, xp)
    if yarn_inv is not None:
        freqs = mpos[..., None] * yarn_inv
    else:
        timescale = xp.asarray(theta, xp.float32) ** (2.0 * xp.arange(half, dtype=xp.float32) / float(rotary))
        freqs = mpos[..., None] / timescale
    if sum(sec) == 0:
        interleaved = freqs[0]
    else:
        axis_map = [0] * half
        for dim_idx, offset in ((1, 1), (2, 2)):
            for k in range(offset, min(half, sec[dim_idx] * 3), 3):
                axis_map[k] = dim_idx
        pad_shape = (1,) * (mpos.ndim - 1) + (half,)
        m1 = xp.asarray([v == 1 for v in axis_map], dtype=xp.bool_).reshape(pad_shape)
        m2 = xp.asarray([v == 2 for v in axis_map], dtype=xp.bool_).reshape(pad_shape)
        interleaved = xp.where(m1, freqs[1], xp.where(m2, freqs[2], freqs[0]))
    emb = xp.concatenate([interleaved, interleaved], axis=-1)
    return _apply_att_mscale(xp.cos(emb).astype(xp.float32), xp.sin(emb).astype(xp.float32), att_mscale, xp)


def mrope_cos_sin_device(
    mrope_positions: Any, head_dim: int, partial_rotary_factor: float, theta: float,
    mrope_section: Tuple[int, int, int], xp: Any = None, *, is_3d: Optional[bool] = None,
    rope_parameters: Any = None,
) -> Tuple[Any, Any]:
    """Compute 3D interleaved MRoPE ``(cos, sin)`` of shape ``(..., rotary_dim)`` via exact division."""
    return mrope_cos_sin_jax(
        mrope_positions, rotary_dim_of(head_dim, partial_rotary_factor), mrope_section, theta,
        xp, is_3d=is_3d, rope_parameters=rope_parameters,
    )


def apply_partial_rope(x: Any, cos: Any, sin: Any, *, jnp: Any = None) -> Any:
    """Apply duplicated-half partial RoPE ``(cos, sin)`` of trailing width ``rot`` to ``x [..., H, D]``."""
    xp = _resolve_jnp(jnp)
    rot = int(cos.shape[-1])
    half = rot // 2
    c1, c2, s1, s2 = cos[..., None, :half], cos[..., None, half:], sin[..., None, :half], sin[..., None, half:]
    xh = x[..., :rot]
    y1, y2 = xh[..., :half] * c1 - xh[..., half:] * s2, xh[..., half:] * c2 + xh[..., :half] * s1
    return xp.concatenate([y1, y2] if rot == int(x.shape[-1]) else [y1, y2, x[..., rot:]], axis=-1)


def apply_partial_rope_jax(jnp: Any, x: Any, cos: Any, sin: Any) -> Any:
    """Apply duplicated-half partial RoPE ``(cos, sin)`` to ``x [..., H, D]`` with explicit ``jnp`` backend."""
    return apply_partial_rope(x, cos, sin, jnp=jnp)


def apply_tail_rope(x: Any, cos: Any, sin: Any, rope_dim: int, *, inverse: bool = False, jnp: Any = None) -> Any:
    """Apply interleaved forward/inverse RoPE to the trailing ``rope_dim`` channels of ``x``."""
    if (rdim := int(rope_dim)) <= 0:
        return x
    xp, d = _resolve_jnp(jnp), int(x.shape[-1])
    tail = x[..., d - rdim :].astype(xp.float32)
    c, s = _expand_cs(cos, sin, tail.ndim, xp)
    tail_rot = _rot_interleaved(tail, c, s, inverse, xp).astype(x.dtype)
    return tail_rot if rdim == d else xp.concatenate([x[..., : d - rdim], tail_rot], axis=-1)


def apply_rope(
    x: Any, cos: Any, sin: Any, *, interleaved: bool = False, duplicated: bool = False, inverse: bool = False,
    tail_dim: int = 0, pin: bool = False, jnp: Any = None, lax: Any = None,
) -> Any:
    """Unified RoPE applicator supporting rotate-half, duplicated-half, interleaved, partial, and tail."""
    if int(tail_dim) > 0:
        return apply_tail_rope(x, cos, sin, int(tail_dim), inverse=inverse, jnp=jnp)
    if duplicated:
        return apply_partial_rope(x, cos, sin, jnp=jnp)
    xp = _resolve_jnp(jnp)
    half = int(cos.shape[-1])
    rot_dim = 2 * half
    xr = x[..., :rot_dim].astype(xp.float32)
    c, s = _expand_cs(cos, sin, xr.ndim, xp)
    if interleaved:
        y = _rot_interleaved(xr, c, s, inverse, xp)
    else:
        x1, x2 = xr[..., :half], xr[..., half:]
        y = xp.concatenate([x1 * c + x2 * s, x2 * c - x1 * s] if inverse else [x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
    if pin:
        if lax is None:
            import jax
            lax = jax.lax
        y = lax.reduce_precision(y, 8, 7)
    else:
        y = y.astype(x.dtype)
    if rot_dim == int(x.shape[-1]):
        return y
    tail = x[..., rot_dim:]
    return xp.concatenate([y, tail.astype(y.dtype) if pin else tail], axis=-1)


def yarn_rope_cos_sin(
    positions: Any, rope_dim: int, *, theta: float, factor: float, original_seq_len: int,
    beta_fast: float = 32.0, beta_slow: float = 1.0, seq_len: Optional[int] = None, jnp: Any = None,
) -> Tuple[Any, Any]:
    """Compute YaRN-scaled ``(cos, sin)`` ``[..., rope_dim // 2]`` in float32 JAX."""
    xp, dim = _resolve_jnp(jnp), int(rope_dim)
    if dim % 2:
        raise ValueError(f"rope_dim must be even, got {dim}")
    pos = xp.asarray(positions, xp.float32)
    eff_seq = int(seq_len) if seq_len is not None else int(original_seq_len) + 1
    if eff_seq > int(original_seq_len) and float(factor) != 1.0:
        inv_freq = _yarn_inv_freq(dim, float(theta), float(factor), int(original_seq_len), float(beta_fast), float(beta_slow), xp)
        freqs = pos[:, None] * inv_freq[None, :] if pos.ndim == 1 else pos[..., None] * inv_freq
    else:
        timescale = xp.asarray(theta, xp.float32) ** (2.0 * xp.arange(dim // 2, dtype=xp.float32) / float(dim))
        freqs = pos[:, None] / timescale[None, :] if pos.ndim == 1 else pos[..., None] / timescale
    return xp.cos(freqs), xp.sin(freqs)
