# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 (E2M1 nibbles + F8_E4M3 g16 weight_scale + F32 weight_scale_2/input_scale) helpers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from rtp_llm.tpu.worker.kernels.mxfp_moe.quantize import has_native_fp4
from rtp_llm.tpu.worker.quant.fp8 import decode_e4m3
from rtp_llm.tpu.worker.quant.mxfp import E2M1_CODE_VALUES_F32
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16

NVFP4_GROUP_SIZE = 16
E2M1_LUT: Tuple[float, ...] = tuple(float(v) for v in E2M1_CODE_VALUES_F32)

__all__ = [
    "E2M1_LUT",
    "NVFP4_GROUP_SIZE",
    "concat_gate_up_nvfp4",
    "dequant_nvfp4_g16",
    "dequant_nvfp4_g16_np",
    "fold_nvfp4_g16_scales",
    "fold_nvfp4_g16_scales_np",
    "has_native_fp4",
    "pack_nvfp4_kn_u8_np",
    "pack_nvfp4_to_tpu_rhs",
    "prepare_nvfp4_expert_weights",
    "quantize_activations_nvfp4",
    "unpack_u8_nibbles_jax",
    "unpack_u8_nibbles_np",
    "validate_nvfp4_scales",
]


def _scale_bytes_to_f32_np(arr: Any) -> np.ndarray:
    a = np.asarray(arr)
    if str(a.dtype) == "float8_e4m3fn":
        return decode_e4m3(a.view(np.uint8)).astype(np.float32)
    if a.dtype == np.uint8:
        return decode_e4m3(a).astype(np.float32)
    return a.astype(np.float32)


def _scale_to_f32_jax(w_scale: Any) -> Any:
    import jax
    import jax.numpy as jnp

    arr = jnp.asarray(w_scale)
    if arr.dtype == jnp.uint8:
        return jax.lax.bitcast_convert_type(arr, jnp.float8_e4m3fn).astype(jnp.float32)
    return arr.astype(jnp.float32)


def validate_nvfp4_scales(
    w_q: Any,
    w_scale: Any,
    w_scale_2: Any,
    *,
    input_scale: Optional[Any] = None,
    expected_nk: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Validate ModelOpt NVFP4 shapes and finite positive scale tensors; return ``(n, k)``."""
    wq = np.asarray(w_q)
    ws = np.asarray(w_scale)
    ws2 = np.asarray(w_scale_2, dtype=np.float32)
    if wq.dtype != np.uint8:
        raise ValueError(f"NVFP4 weight must be uint8, got {wq.dtype}")
    if wq.ndim not in (2, 3):
        raise ValueError(f"NVFP4 weight must be 2D or 3D, got shape {wq.shape}")
    n_dim, half_k = int(wq.shape[-2]), int(wq.shape[-1])
    k_dim = half_k * 2
    if k_dim % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"NVFP4 K={k_dim} must be a multiple of {NVFP4_GROUP_SIZE}")
    if expected_nk is not None and (n_dim, k_dim) != (int(expected_nk[0]), int(expected_nk[1])):
        raise ValueError(f"NVFP4 weight shape {(n_dim, k_dim)} != expected {expected_nk}")
    exp_ws_shape = wq.shape[:-1] + (k_dim // NVFP4_GROUP_SIZE,)
    if tuple(ws.shape) != exp_ws_shape:
        raise ValueError(f"NVFP4 weight_scale shape {ws.shape} != expected {exp_ws_shape}")
    if wq.ndim == 2:
        if ws2.size != 1:
            raise ValueError(f"NVFP4 weight_scale_2 must have 1 element for 2D weight, got {ws2.shape}")
    elif ws2.size not in (1, int(wq.shape[0])):
        raise ValueError(f"NVFP4 batched weight_scale_2 shape {ws2.shape} incompatible with E={wq.shape[0]}")
    if not np.all(np.isfinite(ws2)) or np.any(ws2 <= 0.0):
        raise ValueError(f"NVFP4 weight_scale_2 must be finite and > 0, got {ws2}")
    ws_f32 = _scale_bytes_to_f32_np(ws)
    if not np.all(np.isfinite(ws_f32)):
        raise ValueError("NVFP4 weight_scale contains non-finite values")
    if input_scale is not None:
        isc = np.asarray(input_scale, dtype=np.float32)
        if isc.size == 0 or not np.all(np.isfinite(isc)) or np.any(isc <= 0.0):
            raise ValueError(f"NVFP4 input_scale must be finite and > 0, got {isc}")
    return n_dim, k_dim


def unpack_u8_nibbles_np(w_u8: Any, *, k_axis: int = -1) -> np.ndarray:
    """Unpack ModelOpt ``uint8`` nibbles (low=even K, high=odd K) to float32 E2M1 values."""
    wq = np.asarray(w_u8, dtype=np.uint8)
    lo = E2M1_CODE_VALUES_F32[wq & np.uint8(0x0F)]
    hi = E2M1_CODE_VALUES_F32[(wq >> np.uint8(4)) & np.uint8(0x0F)]
    axis = k_axis if k_axis >= 0 else wq.ndim + k_axis
    stacked = np.stack((lo, hi), axis=axis + 1)
    out_shape = list(wq.shape)
    out_shape[axis] = out_shape[axis] * 2
    return stacked.reshape(tuple(out_shape))


def unpack_u8_nibbles_jax(w_u8: Any, *, k_axis: int = -1, out_dtype: Any = None) -> Any:
    """Unpack ModelOpt ``uint8`` nibbles in JAX (low=even K, high=odd K) along ``k_axis``."""
    import jax.numpy as jnp

    wq = jnp.asarray(w_u8, dtype=jnp.uint8)
    lut = jnp.asarray(E2M1_CODE_VALUES_F32, dtype=(out_dtype if out_dtype is not None else jnp.float32))
    lo = lut[(wq & jnp.uint8(0x0F)).astype(jnp.int32)]
    hi = lut[((wq >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.int32)]
    axis = k_axis if k_axis >= 0 else wq.ndim + k_axis
    stacked = jnp.stack((lo, hi), axis=axis + 1)
    out_shape = list(wq.shape)
    out_shape[axis] = out_shape[axis] * 2
    return stacked.reshape(tuple(out_shape))


def dequant_nvfp4_g16_np(w_u8: Any, w_scale: Any, w_scale_2: Any) -> np.ndarray:
    """Exact NumPy ModelOpt NVFP4 g16 dequant: ``LUT[nibble] * F8_E4M3(w_scale) * F32(w_scale_2)``.

    Args:
        w_u8: ``uint8`` packed ``(..., N, K // 2)`` (low=even K, high=odd K).
        w_scale: ``F8_E4M3`` (or ``uint8`` bit pattern / ``float32``) ``(..., N, K // 16)``.
        w_scale_2: ``float32`` scalar or ``(..., 1, 1)``.
    Returns:
        ``float32`` tensor of shape ``(..., N, K)``.
    """
    vals = unpack_u8_nibbles_np(w_u8, k_axis=-1)
    ws = _scale_bytes_to_f32_np(w_scale)
    ws2 = np.asarray(w_scale_2, dtype=np.float32)
    while ws2.ndim < ws.ndim:
        ws2 = np.expand_dims(ws2, axis=-1)
    eff = ws * ws2
    prefix = vals.shape[:-1]
    k_dim = vals.shape[-1]
    grouped = vals.reshape(*prefix, k_dim // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    return (grouped * eff[..., :, None]).reshape(*prefix, k_dim).astype(np.float32)


def fold_nvfp4_g16_scales_np(
    w_scale: Any,
    w_scale_2: Any,
    *,
    to_bf16_u16: bool = False,
) -> np.ndarray:
    """Transpose ModelOpt ``(..., N, K//16)`` scales to KN ``(..., K//16, 1, N)`` and fold ``w_scale_2``."""
    ws = _scale_bytes_to_f32_np(w_scale)
    ws2 = np.asarray(w_scale_2, dtype=np.float32)
    while ws2.ndim < ws.ndim:
        ws2 = np.expand_dims(ws2, axis=-1)
    eff_nk = (ws * ws2).astype(np.float32)
    eff_kn = np.swapaxes(eff_nk, -2, -1)
    eff_4d = np.expand_dims(eff_kn, axis=-2)
    return f32_to_bf16_u16(eff_4d) if to_bf16_u16 else eff_4d


def fold_nvfp4_g16_scales(w_scale: Any, w_scale_2: Any, *, out_dtype: Any = None) -> Any:
    """Fold ``(w_scale, w_scale_2)`` in JAX into KN layout ``(..., K//16, 1, N)``."""
    import jax.numpy as jnp

    ws = _scale_to_f32_jax(w_scale)
    ws2 = jnp.asarray(w_scale_2, dtype=jnp.float32)
    while ws2.ndim < ws.ndim:
        ws2 = jnp.expand_dims(ws2, axis=-1)
    eff_kn = jnp.swapaxes(ws * ws2, -2, -1)
    eff_4d = jnp.expand_dims(eff_kn, axis=-2)
    return eff_4d.astype(out_dtype) if out_dtype is not None else eff_4d


def pack_nvfp4_kn_u8_np(w_u8_nk: Any) -> np.ndarray:
    """Convert ModelOpt ``(..., N, K // 2)`` uint8 nibbles to KN ``(..., K // 2, N)``."""
    wq = np.asarray(w_u8_nk, dtype=np.uint8)
    return np.ascontiguousarray(np.swapaxes(wq, -2, -1))


def pack_nvfp4_to_tpu_rhs(w_u8_kn: Any, *, allow_native_fp4: bool = True) -> Any:
    """Convert KN packed ``(..., K // 2, N)`` ``uint8`` to native ``float4_e2m1fn`` ``(..., K, N)`` on TPU.

    Idempotent when given an already-converted ``float4_e2m1fn`` array; raises ``ValueError``
    on unexpected dtypes. Falls back to keeping ``uint8`` ``(..., K // 2, N)`` when
    ``allow_native_fp4=False`` or on runtimes without ``jnp.float4_e2m1fn``.
    """
    import jax.numpy as jnp

    arr = jnp.asarray(w_u8_kn)
    if arr.dtype != jnp.uint8:
        if has_native_fp4(jnp) and arr.dtype == jnp.float4_e2m1fn:
            return arr
        raise ValueError(
            f"pack_nvfp4_to_tpu_rhs expects uint8 or float4_e2m1fn, got {arr.dtype}"
        )
    if allow_native_fp4 and has_native_fp4(jnp):
        vals = unpack_u8_nibbles_jax(arr, k_axis=-2, out_dtype=jnp.float32)
        return vals.astype(jnp.float4_e2m1fn)
    return arr


def dequant_nvfp4_g16(
    w_q: Any,
    w_scale: Any,
    w_scale_2: Optional[Any] = None,
    *,
    layout: str = "kn",
    out_dtype: Any = None,
) -> Any:
    """Dequantize NVFP4 g16 weight tensor in JAX.

    Supports:
      - ``w_q`` as ``uint8`` packed nibbles: ``(..., K // 2, N)`` when ``layout="kn"``,
        or ``(..., N, K // 2)`` when ``layout="nk"``.
      - ``w_q`` as native ``float4_e2m1fn`` ``(..., K, N)`` (``layout="kn"``).
      - ``w_scale`` either folded KN ``(..., K // 16, 1, N)`` / ``(..., K // 16, N)``
        (with ``w_scale_2=None``), or unfolded ModelOpt ``(..., N, K // 16)``
        (``uint8`` E4M3 bit pattern, ``float8_e4m3fn``, or float) with ``w_scale_2``.
    """
    import jax.numpy as jnp

    if layout not in ("kn", "nk"):
        raise ValueError(f"Unsupported NVFP4 layout {layout!r}; expected 'kn' or 'nk'")
    f4_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else None

    if w_q.dtype == jnp.uint8:
        k_axis = -2 if layout == "kn" else -1
        vals = unpack_u8_nibbles_jax(w_q, k_axis=k_axis, out_dtype=jnp.float32)
    elif f4_dt is not None and w_q.dtype == f4_dt:
        vals = w_q.astype(jnp.float32)
    else:
        raise ValueError(f"Unsupported NVFP4 weight dtype {w_q.dtype} (expected uint8 or float4_e2m1fn)")

    if layout == "nk":
        vals = jnp.swapaxes(vals, -2, -1)

    prefix = vals.shape[:-2]
    k_dim, n_dim = int(vals.shape[-2]), int(vals.shape[-1])
    k_groups = k_dim // NVFP4_GROUP_SIZE

    ws = _scale_to_f32_jax(w_scale)
    if w_scale_2 is not None:
        ws2 = jnp.asarray(w_scale_2, dtype=jnp.float32)
        while ws2.ndim < ws.ndim:
            ws2 = jnp.expand_dims(ws2, axis=-1)
        ws = ws * ws2

    if (
        ws.ndim == len(prefix) + 3
        and int(ws.shape[-3]) == k_groups
        and int(ws.shape[-2]) == 1
        and int(ws.shape[-1]) == n_dim
    ):
        sc_kn = ws
    elif ws.ndim == len(prefix) + 2 and int(ws.shape[-2]) == k_groups and int(ws.shape[-1]) == n_dim:
        sc_kn = jnp.expand_dims(ws, axis=-2)
    elif ws.ndim == len(prefix) + 2 and int(ws.shape[-2]) == n_dim and int(ws.shape[-1]) == k_groups:
        sc_kn = jnp.expand_dims(jnp.swapaxes(ws, -2, -1), axis=-2)
    else:
        raise ValueError(
            f"Incompatible NVFP4 scale shape {w_scale.shape} for KN weight shape {(k_dim, n_dim)}"
        )

    grouped = vals.reshape(*prefix, k_groups, NVFP4_GROUP_SIZE, n_dim)
    deq = (grouped * sc_kn).reshape(*prefix, k_dim, n_dim)
    return deq.astype(out_dtype) if out_dtype is not None else deq


def concat_gate_up_nvfp4(
    gate_w: np.ndarray,
    gate_s: np.ndarray,
    gate_s2: np.ndarray,
    up_w: np.ndarray,
    up_s: np.ndarray,
    up_s2: np.ndarray,
    *,
    to_bf16_u16: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate gate and up NVFP4 weights & folded scales along ``N`` in KN layout.

    Folding ``weight_scale * weight_scale_2`` per projection before concatenation
    accurately handles checkpoints where ``gate_proj.weight_scale_2`` differs
    from ``up_proj.weight_scale_2``.
    """
    gw_kn = pack_nvfp4_kn_u8_np(gate_w)
    uw_kn = pack_nvfp4_kn_u8_np(up_w)
    gs_kn = fold_nvfp4_g16_scales_np(gate_s, gate_s2, to_bf16_u16=to_bf16_u16)
    us_kn = fold_nvfp4_g16_scales_np(up_s, up_s2, to_bf16_u16=to_bf16_u16)
    return (
        np.ascontiguousarray(np.concatenate((gw_kn, uw_kn), axis=-1)),
        np.ascontiguousarray(np.concatenate((gs_kn, us_kn), axis=-1)),
    )


def prepare_nvfp4_expert_weights(
    w_kn_u8: Any,
    w_scale: Any,
    w_scale_2: Optional[Any] = None,
    *,
    scale_dtype: Any = None,
    allow_native_fp4: bool = True,
) -> Tuple[Any, Any]:
    """Convert host-packed KN NVFP4 weight + scales to device GMM operands ``(rhs, rhs_scale)``."""
    import jax.numpy as jnp

    dt = scale_dtype if scale_dtype is not None else jnp.bfloat16
    rhs = pack_nvfp4_to_tpu_rhs(w_kn_u8, allow_native_fp4=allow_native_fp4)
    if w_scale_2 is not None:
        rhs_scale = fold_nvfp4_g16_scales(w_scale, w_scale_2, out_dtype=dt)
    else:
        ws = _scale_to_f32_jax(w_scale).astype(dt)
        if ws.ndim == rhs.ndim:
            ws = jnp.expand_dims(ws, axis=-2)
        rhs_scale = ws
    return rhs, rhs_scale


def quantize_activations_nvfp4(x: Any, input_scale: Optional[Any] = None) -> Tuple[Any, Any]:
    """Optional NVFP4 g16 symmetric activation quantization (used for W4A4 reference parity)."""
    import jax.numpy as jnp

    xf = jnp.asarray(x, dtype=jnp.float32)
    h_dim = int(xf.shape[-1])
    if h_dim % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"Activation dim {h_dim} must be divisible by {NVFP4_GROUP_SIZE}")
    in_s = jnp.asarray(1.0 if input_scale is None else input_scale, dtype=jnp.float32)
    x_scaled = xf / in_s
    prefix = x_scaled.shape[:-1]
    xg = x_scaled.reshape(*prefix, h_dim // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    amax = jnp.max(jnp.abs(xg), axis=-1, keepdims=True)
    grp_scale = jnp.maximum(amax / jnp.float32(6.0), jnp.float32(1e-12))
    q_norm = xg / grp_scale
    pos = jnp.asarray((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=jnp.float32)
    abs_q = jnp.abs(q_norm)[..., None]
    idx = jnp.argmin(jnp.abs(abs_q - pos), axis=-1)
    quant_val = jnp.sign(q_norm) * pos[idx]
    return (quant_val.reshape(*prefix, h_dim), (grp_scale * in_s).astype(jnp.float32))
