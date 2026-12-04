# -*- coding: utf-8 -*-
"""Pure wire codec, dtype normalization, and linear/MHA/opaque block pack/unpack helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from . import spmd_mesh
from .bf16_wire import as_bf16_u16, bf16_u16_to_f32, f32_to_bf16_u16
from .kv_pools import dtype_itemsize

_CANON_DTYPE: Dict[str, str] = {
    "f32": "float32", "fp32": "float32", "float32": "float32", "bf16": "bfloat16", "bfloat16": "bfloat16",
    "f16": "float16", "fp16": "float16", "float16": "float16", "f64": "float64", "fp64": "float64",
    "float64": "float64", "i64": "int64", "int64": "int64", "i32": "int32", "int32": "int32",
    "i16": "int16", "int16": "int16", "u16": "uint16", "uint16": "uint16", "i8": "int8", "int8": "int8",
    "u8": "uint8", "uint8": "uint8", "fp8": "float8_e4m3fn", "float8_e4m3fn": "float8_e4m3fn",
    "float8_e5m2": "float8_e5m2", "bool": "bool",
}


def is_jax_array(arr: Any) -> bool:
    return not (type(arr) is np.ndarray or type(arr).__module__ in ("builtins", "numpy"))


def _ml_dtype(dt: str) -> Any:
    import ml_dtypes
    return np.dtype({"bfloat16": ml_dtypes.bfloat16, "float8_e4m3fn": ml_dtypes.float8_e4m3fn, "float8_e5m2": ml_dtypes.float8_e5m2}[dt])


def _norm_wire_dtype(dtype: Any) -> str:
    raw = str(dtype).strip().lower()
    raw = raw[6:] if raw.startswith("torch.") else raw
    if raw in _CANON_DTYPE:
        return _CANON_DTYPE[raw]
    raise ValueError(f"unsupported wire dtype {dtype!r}")


def _np_to_bf16_u16(arr_np: np.ndarray) -> np.ndarray:
    return (
        np.ascontiguousarray(arr_np).view(np.uint16)
        if (arr_np.dtype == np.uint16 or str(arr_np.dtype) == "bfloat16")
        else f32_to_bf16_u16(np.asarray(arr_np, dtype=np.float32))
    )


def _encode_array_bytes(arr: Any, dtype_name: str) -> bytes:
    dt = _norm_wire_dtype(dtype_name)
    if is_jax_array(arr):
        import jax
        import jax.numpy as jnp
        if arr.dtype == jnp.bfloat16 and dt == "bfloat16":
            return np.ascontiguousarray(spmd_mesh.to_host_np(jax, jax.lax.bitcast_convert_type(arr, jnp.uint16)), dtype=np.uint16).tobytes()
        if arr.dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2) and dt in ("float8_e4m3fn", "float8_e5m2", "uint8"):
            return np.ascontiguousarray(spmd_mesh.to_host_np(jax, jax.lax.bitcast_convert_type(arr, jnp.uint8)), dtype=np.uint8).tobytes()
        src = arr.astype(jnp.float32) if arr.dtype in (jnp.bfloat16, jnp.float8_e4m3fn, jnp.float8_e5m2) else arr
        host = np.asarray(spmd_mesh.to_host_np(jax, src))
    else:
        host = np.asarray(arr)
    if dt == "bfloat16":
        return as_bf16_u16(host).tobytes()
    if dt in ("float8_e4m3fn", "float8_e5m2"):
        if host.dtype == np.uint8 or str(host.dtype) == dt:
            return np.ascontiguousarray(host).view(np.uint8).tobytes()
        return np.ascontiguousarray(host, dtype=_ml_dtype(dt)).view(np.uint8).tobytes()
    if str(host.dtype) == "bfloat16":
        host = bf16_u16_to_f32(np.ascontiguousarray(host).view(np.uint16))
    return np.ascontiguousarray(host, dtype=np.dtype(dt)).tobytes()


def _decode_array_bytes(raw: Any, shape: Tuple[int, ...], dtype_name: str) -> np.ndarray:
    dt = _norm_wire_dtype(dtype_name)
    if dt in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
        try:
            return np.frombuffer(raw, dtype=_ml_dtype(dt)).reshape(shape).copy()
        except ImportError:
            return (
                bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
                if dt == "bfloat16"
                else np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
            )
    return np.frombuffer(raw, dtype=np.dtype(dt)).reshape(shape).copy()


def pack_linear_block(
    ssm_arr: Any, conv_arr: Any, *, ssm_dtype: str = "float32", conv_dtype: str = "bfloat16", block_bytes: Optional[int] = None
) -> bytes:
    """Pack LinearKVCacheSpec block: ssm [v_heads, dv, dk] at 0, conv [conv_k-1, qkv_size] after."""
    sr, cr = _encode_array_bytes(ssm_arr, ssm_dtype), _encode_array_bytes(conv_arr, conv_dtype)
    used = len(sr) + len(cr)
    if block_bytes is None or int(block_bytes) == used:
        return sr + cr
    if int(block_bytes) < used:
        raise ValueError(f"linear block_bytes={int(block_bytes)} < ssm({len(sr)}) + conv({len(cr)}) = {used}")
    return sr + cr + b"\x00" * (int(block_bytes) - used)


def unpack_linear_block(
    raw: bytes, *, ssm_shape: Sequence[int], conv_shape: Sequence[int], ssm_dtype: str = "float32", conv_dtype: str = "bfloat16"
) -> Tuple[np.ndarray, np.ndarray]:
    mv, ss, cs = memoryview(raw), tuple(int(d) for d in ssm_shape), tuple(int(d) for d in conv_shape)
    sd, cd = _norm_wire_dtype(ssm_dtype), _norm_wire_dtype(conv_dtype)
    sn, cn = math.prod(ss) * dtype_itemsize(sd), math.prod(cs) * dtype_itemsize(cd)
    if len(mv) < sn + cn:
        raise ValueError(f"linear block raw size {len(mv)} < ssm({sn}) + conv({cn}) = {sn + cn}")
    return _decode_array_bytes(mv[:sn], ss, sd), _decode_array_bytes(mv[sn : sn + cn], cs, cd)


def validate_linear_blocks(blocks: Any, *, unique: bool = False) -> list[int]:
    """Validate non-empty linear cache block id sequence (non-negative ints, optional uniqueness)."""
    if type(blocks) not in (list, tuple) or not blocks or any(type(b) is not int or b < 0 for b in blocks):
        raise ValueError(f"linear blocks invalid: {blocks!r}")
    out = [int(b) for b in blocks]
    if unique and len(set(out)) != len(out):
        raise ValueError(f"duplicate linear block ids in {out!r}")
    return out


def resolve_linear_ssm_dtype(block_bytes: int, ssm_elems: int, conv_bytes: int, ssm_dtype: str = "float32") -> str:
    """Resolve effective linear SSM wire dtype, auto-falling back to ``bfloat16`` for compact blocks."""
    full_sz = int(ssm_elems) * dtype_itemsize(ssm_dtype) + int(conv_bytes)
    bf16_sz = int(ssm_elems) * 2 + int(conv_bytes)
    return "bfloat16" if (int(block_bytes) < full_sz and int(block_bytes) >= bf16_sz) else ssm_dtype


def slice_linear_tp_shard(
    ssm: np.ndarray, conv: np.ndarray, tp_rank: int, tp_size: int, *,
    num_k_heads: int, num_v_heads: int, k_dim: int, v_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice ``(ssm[v_heads,...], conv[km1, 2*nk*dk + nv*dv])`` for ``linear@tp=r/s`` wire read."""
    tps, tpr = int(tp_size), int(tp_rank)
    if tps <= 1:
        return ssm, conv
    nk, nv, dk, dv = int(num_k_heads), int(num_v_heads), int(k_dim), int(v_dim)
    if nk % tps != 0 or nv % tps != 0:
        raise ValueError(f"linear TP={tps} incompatible with k_heads={nk}, v_heads={nv}")
    lk, lv = nk // tps, nv // tps
    qd, ql, vl = nk * dk, lk * dk, lv * dv
    ssm_s = ssm[tpr * lv : (tpr + 1) * lv]
    conv_s = np.concatenate(
        [conv[:, tpr * ql : (tpr + 1) * ql], conv[:, qd + tpr * ql : qd + (tpr + 1) * ql], conv[:, 2 * qd + tpr * vl : 2 * qd + (tpr + 1) * vl]],
        axis=-1,
    )
    return ssm_s, conv_s


def reassemble_linear_tp_shard(
    full_ssm: np.ndarray, full_conv: np.ndarray, shard_ssm: np.ndarray, shard_conv: np.ndarray,
    tp_rank: int, tp_size: int, *, num_k_heads: int, num_v_heads: int, k_dim: int, v_dim: int,
    conv_channel_first: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert a ``linear@tp=r/s`` wire shard into ``(full_ssm, full_conv)`` and return them."""
    tps, tpr = int(tp_size), int(tp_rank)
    if tps <= 1:
        return shard_ssm, shard_conv
    nk, nv, dk, dv = int(num_k_heads), int(num_v_heads), int(k_dim), int(v_dim)
    if nk % tps != 0 or nv % tps != 0:
        raise ValueError(f"linear TP={tps} incompatible with k_heads={nk}, v_heads={nv}")
    lk, lv = nk // tps, nv // tps
    qd, ql, vl = nk * dk, lk * dk, lv * dv
    full_ssm[tpr * lv : (tpr + 1) * lv] = shard_ssm
    if conv_channel_first:
        full_conv[tpr * ql : (tpr + 1) * ql] = shard_conv[:ql]
        full_conv[qd + tpr * ql : qd + (tpr + 1) * ql] = shard_conv[ql : 2 * ql]
        full_conv[2 * qd + tpr * vl : 2 * qd + (tpr + 1) * vl] = shard_conv[2 * ql :]
    else:
        full_conv[:, tpr * ql : (tpr + 1) * ql] = shard_conv[:, :ql]
        full_conv[:, qd + tpr * ql : qd + (tpr + 1) * ql] = shard_conv[:, ql : 2 * ql]
        full_conv[:, 2 * qd + tpr * vl : 2 * qd + (tpr + 1) * vl] = shard_conv[:, 2 * ql :]
    return full_ssm, full_conv


def pack_opaque_blocks(blocks_arr: Any, *, dtype: str, block_bytes: Optional[int] = None) -> bytes:
    dt = _norm_wire_dtype(dtype)
    if type(blocks_arr) in (list, tuple):
        if not blocks_arr:
            return b""
        parts = [_encode_array_bytes(b, dt) for b in blocks_arr]
        cnt, eb, raw = len(parts), len(parts[0]), b"".join(parts)
        if any(len(p) != eb for p in parts):
            raise ValueError("opaque block sequence has non-uniform block byte sizes")
    else:
        cnt = int(blocks_arr.shape[0])
        if cnt == 0:
            return b""
        raw = _encode_array_bytes(blocks_arr, dt)
        eb = len(raw) // cnt
    if block_bytes is None or int(block_bytes) == eb:
        return raw
    if int(block_bytes) < eb:
        raise ValueError(f"opaque block_bytes={int(block_bytes)} < elem_bytes={eb}")
    out = np.zeros((cnt, int(block_bytes)), dtype=np.uint8)
    out[:, :eb] = np.frombuffer(raw, dtype=np.uint8).reshape(cnt, eb)
    return out.tobytes()


def unpack_opaque_blocks(
    raw: bytes, *, count: int, elem_shape: Sequence[int], dtype: str, block_bytes: Optional[int] = None
) -> np.ndarray:
    cnt, shp, dt, mv = int(count), tuple(int(d) for d in elem_shape), _norm_wire_dtype(dtype), memoryview(raw)
    if cnt < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    eb = math.prod(shp) * dtype_itemsize(dt)
    if cnt == 0:
        if len(mv) != 0:
            raise ValueError(f"expected empty payload for count=0, got {len(mv)} bytes")
        return _decode_array_bytes(b"", (0,) + shp, dt)
    if block_bytes is None:
        if len(mv) % cnt != 0:
            raise ValueError(f"opaque payload size {len(mv)} not divisible by count={cnt}")
        bb = len(mv) // cnt
    else:
        bb = int(block_bytes)
        if len(mv) != cnt * bb:
            raise ValueError(f"opaque payload size {len(mv)} != count({cnt}) * block_bytes({bb})")
    if bb < eb:
        raise ValueError(f"opaque block stride {bb} < elem_bytes={eb} for shape {shp} dtype {dt}")
    buf: Any = mv if bb == eb else np.ascontiguousarray(np.frombuffer(mv, dtype=np.uint8).reshape(cnt, bb)[:, :eb])
    return _decode_array_bytes(buf, (cnt,) + shp, dt)


def pack_mha_rpa_bf16(k_u16: np.ndarray, v_u16: np.ndarray, tp_rank: int = 0, tp_size: int = 1) -> bytes:
    n_b, t_sz, h_tot, d_sz = k_u16.shape
    if tp_size > 1:
        if h_tot % tp_size != 0:
            raise ValueError(f"num_kv_heads={h_tot} not divisible by tp_size={tp_size}")
        lh, lo = h_tot // tp_size, tp_rank * (h_tot // tp_size)
        k_u16, v_u16 = k_u16[:, :, lo : lo + lh, :], v_u16[:, :, lo : lo + lh, :]
    else:
        lh = h_tot
    d_al, packed = ((d_sz + 127) // 128) * 128, np.stack([k_u16, v_u16], axis=3)
    if d_al != d_sz:
        pad = np.zeros((n_b, t_sz, lh, 2, d_al), dtype=np.uint16)
        pad[..., :d_sz], packed = packed, pad
    return np.ascontiguousarray(packed).tobytes()


def unpack_mha_rpa_bf16(raw: bytes, num_blocks: int, page_tokens: int, num_kv_heads: int, head_dim: int, tp_rank: int = 0, tp_size: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    del tp_rank
    if tp_size > 1 and num_kv_heads % tp_size != 0:
        raise ValueError(f"num_kv_heads={num_kv_heads} not divisible by tp_size={tp_size}")
    kv = np.frombuffer(raw, dtype=np.uint16).reshape(num_blocks, page_tokens, num_kv_heads // tp_size, 2, ((head_dim + 127) // 128) * 128)[..., :head_dim]
    return np.ascontiguousarray(kv[:, :, :, 0, :]), np.ascontiguousarray(kv[:, :, :, 1, :])
