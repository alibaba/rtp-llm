"""OCP MXFP8 (E4M3FN + E8M0 g32) and MXFP4 (E2M1FN + E8M0 g32) quantization helpers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

MXFP_GROUP_SIZE = 32
E8M0_BIAS = 127
E8M0_MAX_CODE = 254
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _jax_mods() -> Tuple[Any, Any]:
    import jax
    import jax.numpy as jnp

    return jax, jnp


def has_native_e8m0() -> bool:
    jax, _ = _jax_mods()
    return tuple(jax.__version_info__[:2]) >= (0, 5)


def has_native_fp4(jnp_mod: Any = None) -> bool:
    del jnp_mod
    jax, _ = _jax_mods()
    return tuple(jax.__version_info__[:2]) >= (0, 5)


def _e8m0_to_u8(scale: Any) -> Any:
    jax, jnp = _jax_mods()
    if has_native_e8m0() and scale.dtype == jnp.float8_e8m0fnu:
        return jax.lax.bitcast_convert_type(scale, jnp.uint8)
    return scale.astype(jnp.uint8)


def _u8_to_e8m0(scale_u8: Any, *, force_u8: bool = False) -> Any:
    jax, jnp = _jax_mods()
    u8 = scale_u8.astype(jnp.uint8)
    if not force_u8 and has_native_e8m0():
        return jax.lax.bitcast_convert_type(u8, jnp.float8_e8m0fnu)
    return u8


def full_e8m0_unit(shape: Any, dtype: Any = None) -> Any:
    """Create a unit-scale (1.0, E8M0 code=127) tensor; never 0.0 (which is NaN in e8m0fnu)."""
    _, jnp = _jax_mods()
    u8 = jnp.full(shape, E8M0_BIAS, dtype=jnp.uint8)
    want_native = has_native_e8m0() and (dtype is None or dtype == jnp.float8_e8m0fnu)
    return _u8_to_e8m0(u8, force_u8=not want_native)


def e8m0_to_fp32(scale: Any) -> Any:
    """Decode E8M0 (``float8_e8m0fnu`` or ``uint8``) exponents to ``float32``."""
    jax, jnp = _jax_mods()
    u8 = _e8m0_to_u8(scale)
    bits = jnp.where(
        u8 == jnp.uint8(0),
        jnp.uint32(0x00400000),
        jnp.where(u8 == jnp.uint8(255), jnp.uint32(0x7FC00000), u8.astype(jnp.uint32) << jnp.uint32(23)),
    )
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _e8m0_inverse_fp32(scale_u8: Any) -> Any:
    _, jnp = _jax_mods()
    return e8m0_to_fp32(jnp.uint8(254) - jnp.minimum(scale_u8.astype(jnp.uint8), jnp.uint8(254)))


def encode_e8m0_from_absmax(absmax: Any, dtype_max: float) -> Tuple[Any, Any]:
    """Compute power-of-2 E8M0 ``uint8`` code and snapped ``float32`` scale."""
    _, jnp = _jax_mods()
    amax = jnp.asarray(absmax, dtype=jnp.float32)
    ratio = jnp.maximum(amax / jnp.float32(dtype_max), jnp.float32(2.0**-127))
    exp = jnp.ceil(jnp.log2(ratio)).astype(jnp.int32)
    code = jnp.clip(exp + E8M0_BIAS, 0, E8M0_MAX_CODE).astype(jnp.uint8)
    scale = e8m0_to_fp32(code)
    needs_bump = (amax > (scale * jnp.float32(dtype_max))) & (code < jnp.uint8(E8M0_MAX_CODE))
    code = jnp.where(needs_bump, code + jnp.uint8(1), code)
    scale = jnp.where(needs_bump, e8m0_to_fp32(code), scale)
    return code, scale


def _validate_k_dim(k: int, group_size: int = MXFP_GROUP_SIZE) -> None:
    if k % group_size != 0:
        raise ValueError(f"Last dimension K={k} must be a multiple of {group_size}.")


def quantize_mxfp8_g32(x: Any, *, return_u8_scale: bool = False) -> Tuple[Any, Any]:
    """Quantize ``x [..., K]`` to OCP MXFP8 (``float8_e4m3fn`` + E8M0 g32 along K)."""
    _, jnp = _jax_mods()
    x_arr = jnp.asarray(x)
    k = int(x_arr.shape[-1])
    _validate_k_dim(k, MXFP_GROUP_SIZE)
    lead = x_arr.shape[:-1]
    x_g = x_arr.astype(jnp.float32).reshape(*lead, k // MXFP_GROUP_SIZE, MXFP_GROUP_SIZE)
    amax = jnp.max(jnp.abs(x_g), axis=-1, keepdims=True)
    scale_u8, _ = encode_e8m0_from_absmax(amax, FP8_E4M3_MAX)
    scaled = jnp.clip(x_g * _e8m0_inverse_fp32(scale_u8), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    xq = scaled.reshape(x_arr.shape).astype(jnp.float8_e4m3fn)
    xs = _u8_to_e8m0(scale_u8[..., 0], force_u8=return_u8_scale)
    return xq, xs


def dequant_mxfp8_g32(xq: Any, xs_e8m0: Any, *, out_dtype: Any = None) -> Any:
    """Reference dequantization from MXFP8 (``e4m3fn`` + ``e8m0`` g32) to FP32/out_dtype."""
    _, jnp = _jax_mods()
    k = int(xq.shape[-1])
    _validate_k_dim(k, MXFP_GROUP_SIZE)
    x_g = xq.astype(jnp.float32).reshape(*xq.shape[:-1], k // MXFP_GROUP_SIZE, MXFP_GROUP_SIZE)
    out = (x_g * e8m0_to_fp32(xs_e8m0)[..., None]).reshape(xq.shape)
    return out.astype(out_dtype) if out_dtype is not None else out


def _quantize_scaled_to_e2m1_nibbles(scaled: Any) -> Any:
    """Round-to-nearest-even FP32 values in [-6, 6] to OCP E2M1 4-bit codes [0..15]."""
    _, jnp = _jax_mods()
    ax = jnp.abs(scaled)
    mag = (
        (ax > jnp.float32(0.25)).astype(jnp.uint8)
        + (ax >= jnp.float32(0.75)).astype(jnp.uint8)
        + (ax > jnp.float32(1.25)).astype(jnp.uint8)
        + (ax >= jnp.float32(1.75)).astype(jnp.uint8)
        + (ax > jnp.float32(2.5)).astype(jnp.uint8)
        + (ax >= jnp.float32(3.5)).astype(jnp.uint8)
        + (ax > jnp.float32(5.0)).astype(jnp.uint8)
    )
    sign = jnp.where(scaled < jnp.float32(0.0), jnp.uint8(8), jnp.uint8(0))
    return (sign | mag).astype(jnp.uint8)


def pack_e2m1_nibbles_u8(codes: Any) -> Any:
    """Pack uint8 E2M1 codes ``[..., K]`` (0..15) into OCP ``uint8 [..., K // 2]``."""
    _, jnp = _jax_mods()
    _validate_k_dim(int(codes.shape[-1]), 2)
    even = codes[..., 0::2] & jnp.uint8(0x0F)
    odd = codes[..., 1::2] & jnp.uint8(0x0F)
    return (even | (odd << jnp.uint8(4))).astype(jnp.uint8)


def unpack_e2m1_nibbles_u8(packed_u8: Any) -> Any:
    """Unpack OCP ``int8/uint8 [..., K // 2]`` (low=even, high=odd) to ``uint8 [..., K]``."""
    jax, jnp = _jax_mods()
    u8 = jax.lax.bitcast_convert_type(packed_u8, jnp.uint8) if packed_u8.dtype == jnp.int8 else packed_u8.astype(jnp.uint8)
    even = u8 & jnp.uint8(0x0F)
    odd = (u8 >> jnp.uint8(4)) & jnp.uint8(0x0F)
    return jnp.stack([even, odd], axis=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)


def codes_to_e2m1_values(codes: Any) -> Any:
    """Convert uint8 E2M1 codes ``[0..15]`` to exact FP32 values."""
    _, jnp = _jax_mods()
    return jnp.asarray(_E2M1_LUT, dtype=jnp.float32)[codes.astype(jnp.int32)]


def _quant_mxfp4_block(w_chunk: Any, *, pack_u8: bool, return_u8_scale: bool, transpose_kn: bool) -> Tuple[Any, Any]:
    _, jnp = _jax_mods()
    k = int(w_chunk.shape[-1])
    _validate_k_dim(k, MXFP_GROUP_SIZE)
    lead = w_chunk.shape[:-1]
    w_g = w_chunk.astype(jnp.float32).reshape(*lead, k // MXFP_GROUP_SIZE, MXFP_GROUP_SIZE)
    scale_u8, _ = encode_e8m0_from_absmax(jnp.max(jnp.abs(w_g), axis=-1, keepdims=True), FP4_E2M1_MAX)
    scaled = jnp.clip(w_g * _e8m0_inverse_fp32(scale_u8), -FP4_E2M1_MAX, FP4_E2M1_MAX).reshape(w_chunk.shape)
    if pack_u8 or not has_native_fp4():
        wq = pack_e2m1_nibbles_u8(_quantize_scaled_to_e2m1_nibbles(scaled))
    else:
        wq = scaled.astype(jnp.float4_e2m1fn)
    ws = _u8_to_e8m0(scale_u8[..., 0], force_u8=return_u8_scale)
    if transpose_kn:
        if pack_u8 or not has_native_fp4():
            raise ValueError("transpose_kn=True requires native float4_e2m1fn (pack_u8=False on TPU).")
        wq = jnp.swapaxes(wq, -2, -1)
        ws = jnp.swapaxes(ws, -2, -1)
    return wq, ws


def _run_chunked_experts(e_total: int, chunk_size: int, chunk_fn: Any, *arrays: Any) -> Tuple[Any, Any]:
    _, jnp = _jax_mods()
    wq_parts, ws_parts = [], []
    for start in range(0, e_total, chunk_size):
        end = min(start + chunk_size, e_total)
        wq_c, ws_c = chunk_fn(*[jnp.asarray(a[start:end]) for a in arrays])
        wq_parts.append(wq_c)
        ws_parts.append(ws_c)
    return jnp.concatenate(wq_parts, axis=0), jnp.concatenate(ws_parts, axis=0)


def quantize_weight_mxfp4_g32(
    w: Any,
    *,
    expert_chunk_size: int = 16,
    pack_u8: Optional[bool] = None,
    return_u8_scale: bool = False,
    transpose_kn: bool = False,
) -> Tuple[Any, Any]:
    """Quantize BF16/FP8/FP32 weight ``[..., N, K]`` to MXFP4 + E8M0 g32 along K."""
    jax, jnp = _jax_mods()
    if pack_u8 is None:
        pack_u8 = not has_native_fp4()
    block_fn = lambda c: _quant_mxfp4_block(
        c, pack_u8=pack_u8, return_u8_scale=return_u8_scale, transpose_kn=transpose_kn
    )
    if w.ndim < 3 or int(w.shape[0]) <= expert_chunk_size:
        return block_fn(jnp.asarray(w))
    e_total = int(w.shape[0])
    if jax.core.Tracer in type(w).__mro__:
        n_full = e_total // expert_chunk_size
        full_e = n_full * expert_chunk_size
        parts_q, parts_s = [], []
        if n_full > 0:
            folded = w[:full_e].reshape(n_full, expert_chunk_size, *w.shape[1:])
            _, (sq, ss) = jax.lax.scan(lambda _, ch: (None, block_fn(ch)), None, folded)
            parts_q.append(sq.reshape(full_e, *sq.shape[2:]))
            parts_s.append(ss.reshape(full_e, *ss.shape[2:]))
        if full_e < e_total:
            rq, rs = block_fn(w[full_e:])
            parts_q.append(rq)
            parts_s.append(rs)
        return (parts_q[0], parts_s[0]) if len(parts_q) == 1 else (jnp.concatenate(parts_q, 0), jnp.concatenate(parts_s, 0))
    return _run_chunked_experts(e_total, expert_chunk_size, jax.jit(block_fn), w)


def dequant_mxfp4_g32(
    wq: Any,
    ws_e8m0: Any,
    *,
    packed_u8: Optional[bool] = None,
    transposed_kn: bool = False,
    out_dtype: Any = None,
) -> Any:
    """Reference dequantization from MXFP4 (packed ``u8`` or ``float4_e2m1fn``) + E8M0 g32."""
    _, jnp = _jax_mods()
    wq_arr, ws_arr = jnp.asarray(wq), jnp.asarray(ws_e8m0)
    if transposed_kn:
        wq_arr, ws_arr = jnp.swapaxes(wq_arr, -2, -1), jnp.swapaxes(ws_arr, -2, -1)
    if packed_u8 is None:
        packed_u8 = wq_arr.dtype in (jnp.uint8, jnp.int8)
    w_f32 = codes_to_e2m1_values(unpack_e2m1_nibbles_u8(wq_arr)) if packed_u8 else wq_arr.astype(jnp.float32)
    k = int(w_f32.shape[-1])
    _validate_k_dim(k, MXFP_GROUP_SIZE)
    w_g = w_f32.reshape(*w_f32.shape[:-1], k // MXFP_GROUP_SIZE, MXFP_GROUP_SIZE)
    out = (w_g * e8m0_to_fp32(ws_arr)[..., None]).reshape(w_f32.shape)
    if transposed_kn:
        out = jnp.swapaxes(out, -2, -1)
    return out.astype(out_dtype) if out_dtype is not None else out


def _ingest_ocp_chunk(
    w_packed_chunk: Any, scale_u8_chunk: Any, *, unpack_to_fp4: bool, return_u8_scale: bool, transpose_kn: bool
) -> Tuple[Any, Any]:
    jax, jnp = _jax_mods()
    u8 = jax.lax.bitcast_convert_type(w_packed_chunk, jnp.uint8) if w_packed_chunk.dtype == jnp.int8 else w_packed_chunk.astype(jnp.uint8)
    if unpack_to_fp4 and has_native_fp4():
        wq = jax.lax.bitcast_convert_type(u8, jnp.float4_e2m1fn).reshape(*u8.shape[:-1], int(u8.shape[-1]) * 2)
    else:
        wq = u8
    ws = _u8_to_e8m0(scale_u8_chunk, force_u8=return_u8_scale)
    if transpose_kn:
        if not (unpack_to_fp4 and has_native_fp4()):
            raise ValueError("transpose_kn=True requires native float4_e2m1fn (unpack_to_fp4=True on TPU).")
        wq, ws = jnp.swapaxes(wq, -2, -1), jnp.swapaxes(ws, -2, -1)
    return wq, ws


def ingest_ocp_mxfp4_g32(
    w_packed: Any,
    scale_u8: Any,
    *,
    expert_chunk_size: int = 16,
    unpack_to_fp4: Optional[bool] = None,
    return_u8_scale: bool = False,
    transpose_kn: bool = False,
) -> Tuple[Any, Any]:
    """Losslessly convert glm53/dsv41 OCP checkpoint MXFP4 (i8/u8 packed + u8 E8M0 g32)."""
    jax, jnp = _jax_mods()
    if unpack_to_fp4 is None:
        unpack_to_fp4 = has_native_fp4()
    chunk_fn = lambda wc, sc: _ingest_ocp_chunk(
        wc, sc, unpack_to_fp4=unpack_to_fp4, return_u8_scale=return_u8_scale, transpose_kn=transpose_kn
    )
    if w_packed.ndim < 3 or int(w_packed.shape[0]) <= expert_chunk_size:
        return chunk_fn(jnp.asarray(w_packed), jnp.asarray(scale_u8))
    return _run_chunked_experts(int(w_packed.shape[0]), expert_chunk_size, jax.jit(chunk_fn), w_packed, scale_u8)
