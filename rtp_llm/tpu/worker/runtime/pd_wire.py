# -*- coding: utf-8 -*-
"""Unified PD KV wire codecs, tag parsing, SPMD/RPA/MHA block I/O, and server binding."""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from rtp_llm.tpu import protocol
from . import spmd_mesh
from .bf16_wire import as_bf16_u16, bf16_u16_to_f32, f32_to_bf16_u16
from .kv_pools import LayerReadyGroup, dtype_itemsize

__all__ = [
    "GenericPdKvWireMixin", "LayerReadyGroup", "PdKvWireAdapter", "PdKvWireMixinBase", "TagWireDesc", "WireTag",
    "arr_block_nbytes", "arr_device", "arr_sharding", "attach_fp8_scales", "bind_server_kv_wire", "get_layer_io_lock", "is_jax_array",
    "layer_ready_groups", "pack_linear_block", "pack_mha_rpa_bf16", "pack_opaque_blocks", "parse_wire_tag",
    "parse_wire_tag_modifiers", "read_device_blocks", "read_mha_pair_rpa_bf16", "read_rpa_array_tp_shard",
    "read_rpa_head_shard", "read_scale_layer", "read_slice_bf16_u16", "reassemble_linear_tp_shard",
    "resolve_linear_ssm_dtype", "sharding_mesh", "slice_linear_tp_shard", "spmd_read_blocks", "spmd_write_blocks",
    "unpack_linear_block", "unpack_mha_rpa_bf16", "unpack_opaque_blocks", "validate_block_ids",
    "validate_layer_indices", "validate_linear_blocks", "write_device_blocks", "write_mha_pair_rpa_bf16",
    "write_rpa_array_tp_shard", "write_rpa_head_shard", "write_scale_layer", "write_slice_bf16_u16",
]

_CANON_DTYPE: Dict[str, str] = {
    "f32": "float32", "fp32": "float32", "float32": "float32", "bf16": "bfloat16", "bfloat16": "bfloat16",
    "f16": "float16", "fp16": "float16", "float16": "float16", "f64": "float64", "fp64": "float64",
    "float64": "float64", "i64": "int64", "int64": "int64", "i32": "int32", "int32": "int32",
    "i16": "int16", "int16": "int16", "u16": "uint16", "uint16": "uint16", "i8": "int8", "int8": "int8",
    "u8": "uint8", "uint8": "uint8", "fp8": "float8_e4m3fn", "float8_e4m3fn": "float8_e4m3fn",
    "float8_e5m2": "float8_e5m2", "bool": "bool",
}
_BLOCK_GATHER_CACHE: Dict[Tuple[int, Any, str], Any] = {}
_BLOCK_SCATTER_CACHE: Dict[Tuple[int, Any], Any] = {}
_SPMD_SCATTER_CACHE: Dict[Tuple[int, Any, bool, int, int], Any] = {}
_SCATTER_CACHE_LOCK = threading.Lock()
_LAYER_IO_LOCKS_GUARD = threading.Lock()
_LAYER_IO_LOCKS: Dict[Tuple[Any, int], threading.Lock] = {}


def get_layer_io_lock(tag: Any, layer: int) -> threading.Lock:
    key = (tag, int(layer))
    with _LAYER_IO_LOCKS_GUARD:
        lk = _LAYER_IO_LOCKS[key] if key in _LAYER_IO_LOCKS else None
        if lk is None:
            lk = threading.Lock()
            _LAYER_IO_LOCKS[key] = lk
        return lk


_WIRE_BUCKETS: Tuple[int, ...] = (1, 4, 16, 64, 128, 256, 512)


def _wire_bucket_cap(n: int) -> int:
    cnt = max(1, int(n))
    for b in _WIRE_BUCKETS:
        if cnt <= b:
            return b
    return 1 << (cnt - 1).bit_length()


def _get_block_gather_jit(jax_mod: Any, sharding: Any, dtype: Any) -> Any:
    key = (id(jax_mod), sharding, str(dtype))
    with _SCATTER_CACHE_LOCK:
        fn = _BLOCK_GATHER_CACHE[key] if key in _BLOCK_GATHER_CACHE else None
        if fn is None:
            import jax.numpy as jnp

            def _gather(a: Any, ix: Any) -> Any:
                sub = a[ix]
                if a.dtype == jnp.bfloat16:
                    return jax_mod.lax.bitcast_convert_type(sub, jnp.uint16)
                if a.dtype == jnp.float8_e4m3fn:
                    return jax_mod.lax.bitcast_convert_type(sub, jnp.uint8)
                return sub

            fn = jax_mod.jit(_gather, out_shardings=sharding) if sharding is not None else jax_mod.jit(_gather)
            if len(_BLOCK_GATHER_CACHE) < 128:
                _BLOCK_GATHER_CACHE[key] = fn
        return fn


def _get_block_scatter_jit(jax_mod: Any, sharding: Any) -> Any:
    key = (id(jax_mod), sharding)
    with _SCATTER_CACHE_LOCK:
        fn = _BLOCK_SCATTER_CACHE[key] if key in _BLOCK_SCATTER_CACHE else None
        if fn is None:
            def _scatter(a: Any, ix: Any, v: Any) -> Any:
                val = jax_mod.lax.bitcast_convert_type(v, a.dtype) if v.dtype != a.dtype else v
                return a.at[ix].set(val, mode="drop")

            fn = jax_mod.jit(_scatter, donate_argnums=(0,)) if sharding is None else jax_mod.jit(_scatter, donate_argnums=(0,), out_shardings=sharding)
            if len(_BLOCK_SCATTER_CACHE) < 128:
                _BLOCK_SCATTER_CACHE[key] = fn
        return fn


def _get_spmd_scatter_jit(jax_mod: Any, sharding: Any, slice_heads: bool, h0: int, lh2: int) -> Any:
    key = (id(jax_mod), sharding, bool(slice_heads), int(h0), int(lh2))
    with _SCATTER_CACHE_LOCK:
        fn = _SPMD_SCATTER_CACHE[key] if key in _SPMD_SCATTER_CACHE else None
        if fn is None:
            if slice_heads:
                def _scatter(a: Any, r_i: Any, l_i: Any, v: Any) -> Any:
                    return a.at[r_i, l_i, :, h0 : h0 + lh2, :].set(v)
            else:
                def _scatter(a: Any, r_i: Any, l_i: Any, v: Any) -> Any:
                    return a.at[r_i, l_i].set(v)
            fn = jax_mod.jit(_scatter, donate_argnums=(0,)) if sharding is None else jax_mod.jit(_scatter, donate_argnums=(0,), out_shardings=sharding)
            if len(_SPMD_SCATTER_CACHE) < 128:
                _SPMD_SCATTER_CACHE[key] = fn
        return fn


def _ml_dtype(dt: str) -> Any:
    import ml_dtypes
    return np.dtype({"bfloat16": ml_dtypes.bfloat16, "float8_e4m3fn": ml_dtypes.float8_e4m3fn, "float8_e5m2": ml_dtypes.float8_e5m2}[dt])


def _norm_wire_dtype(dtype: Any) -> str:
    raw = str(dtype).strip().lower()
    raw = raw[6:] if raw.startswith("torch.") else raw
    if raw in _CANON_DTYPE:
        return _CANON_DTYPE[raw]
    raise ValueError(f"unsupported wire dtype {dtype!r}")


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
            return bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape)) if dt == "bfloat16" else np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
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


def validate_linear_blocks(blocks: Any, *, unique: bool = False) -> List[int]:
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


def read_rpa_array_tp_shard(
    kv_pages: Any, blocks: Sequence[int], num_kv_heads: int, tp_rank: int = 0, tp_size: int = 1, *, unique: bool = False
) -> bytes:
    """Read BF16 RPA KV pages ``[num_pages, ps, hg, pk, da]`` with optional ``@tp=r/s`` head slicing."""
    nb = validate_block_ids(blocks, int(kv_pages.shape[0]), unique=unique)
    raw = read_device_blocks(kv_pages, np.asarray(nb, dtype=np.int32))
    tps, tpr = int(tp_size), int(tp_rank)
    if tps <= 1:
        return raw
    if int(num_kv_heads) % tps != 0:
        raise ValueError(f"num_kv_heads={num_kv_heads} not divisible by tp_size={tps}")
    ps, hg, pk, da = (int(d) for d in kv_pages.shape[1:])
    h2l = 2 * (int(num_kv_heads) // tps)
    h2a = ((h2l + pk - 1) // pk) * pk
    sh = np.frombuffer(raw, dtype=np.uint16).reshape(len(nb), ps, hg * pk, da)[:, :, tpr * h2l : (tpr + 1) * h2l, :]
    if h2a != h2l:
        pad = np.zeros((len(nb), ps, h2a, da), dtype=np.uint16)
        pad[:, :, :h2l, :] = sh
        sh = pad
    return np.ascontiguousarray(sh).tobytes()


def write_rpa_array_tp_shard(
    kv_pages: Any, blocks: Sequence[int], payload: bytes, num_kv_heads: int, tp_rank: int = 0, tp_size: int = 1, *, unique: bool = True
) -> Any:
    """Write BF16 RPA KV pages ``[num_pages, ps, hg, pk, da]`` with optional ``@tp=r/s`` head scatter."""
    mv, nb = memoryview(payload), validate_block_ids(blocks, int(kv_pages.shape[0]), unique=unique)
    idx, tps, tpr = np.asarray(nb, dtype=np.int32), int(tp_size), int(tp_rank)
    if tps <= 1:
        exp = len(nb) * arr_block_nbytes(kv_pages)
        if len(mv) != exp:
            raise ValueError(f"rpa payload size {len(mv)} != expected {exp}")
        return write_device_blocks(kv_pages, idx, bytes(mv))
    if int(num_kv_heads) % tps != 0:
        raise ValueError(f"num_kv_heads={num_kv_heads} not divisible by tp_size={tps}")
    ps, hg, pk, da = (int(d) for d in kv_pages.shape[1:])
    h2l = 2 * (int(num_kv_heads) // tps)
    h2a = ((h2l + pk - 1) // pk) * pk
    exp = len(nb) * ps * h2a * da * 2
    if len(mv) != exp:
        raise ValueError(f"rpa TP payload size {len(mv)} != expected {exp}")
    cur = np.frombuffer(read_device_blocks(kv_pages, idx), dtype=np.uint16).copy().reshape(len(nb), ps, hg * pk, da)
    cur[:, :, tpr * h2l : (tpr + 1) * h2l, :] = np.frombuffer(mv, dtype=np.uint16).reshape(len(nb), ps, h2a, da)[:, :, :h2l, :]
    return write_device_blocks(kv_pages, idx, np.ascontiguousarray(cur).tobytes())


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


@dataclass(frozen=True)
class WireTag:
    base: str
    tp_rank: int = 0
    tp_size: int = 1
    scale_bytes: int = 0
    is_alias: bool = False


def is_jax_array(arr: Any) -> bool:
    return not (type(arr) is np.ndarray or type(arr).__module__ in ("builtins", "numpy"))


def arr_sharding(arr: Any) -> Any:
    return arr.sharding if is_jax_array(arr) else None


def sharding_mesh(sh: Any) -> Any:
    return sh.mesh if (sh is not None and spmd_mesh._is_named_sharding(sh)) else None


def arr_block_nbytes(arr: Any) -> int:
    return math.prod(int(d) for d in arr.shape[1:]) * dtype_itemsize(arr.dtype)


def layer_ready_groups(layer_arrays: Mapping[int, Sequence[Any]]) -> Dict[int, LayerReadyGroup]:
    return {int(l): LayerReadyGroup(a) for l, a in layer_arrays.items()}


def arr_device(arr: Any) -> Any:
    if not is_jax_array(arr):
        return None
    ds = arr.devices()
    return next(iter(ds)) if len(ds) == 1 else None


def parse_wire_tag_modifiers(modifiers: Sequence[str], raw_tag: str, label: str = "kv") -> Tuple[int, int, int]:
    tp_rank, tp_size, scale_bytes, seen = 0, 1, 0, set()
    for mod in modifiers:
        key, sep, val = mod.partition("=")
        if not sep or not key or not val or key in seen:
            raise ValueError(f"malformed {label} kv wire tag modifier {mod!r} in {raw_tag!r}")
        seen.add(key)
        if key == "tp":
            rs, slash, ss = val.partition("/")
            if not slash:
                raise ValueError(f"malformed tp modifier {mod!r} in {raw_tag!r}")
            tp_rank, tp_size = int(rs), int(ss)
            if tp_size < 1 or not 0 <= tp_rank < tp_size:
                raise ValueError(f"tp_rank={tp_rank} out of range [0, {tp_size}) in {raw_tag!r}")
        elif key == "scale":
            scale_bytes = int(val)
            if scale_bytes <= 0:
                raise ValueError(f"scale modifier must be positive in {raw_tag!r}")
        else:
            raise ValueError(f"unknown {label} kv wire tag modifier {key!r} in {raw_tag!r}")
    return tp_rank, tp_size, scale_bytes


def parse_wire_tag(
    tag: Optional[str], valid_tags: Iterable[str], *, aliases: Optional[Mapping[str, str]] = None,
    rejected_tags: Optional[Mapping[str, str]] = None, default_tag: Optional[str] = None, label: str = "kv",
) -> WireTag:
    valid, amap, rej = set(valid_tags), dict(aliases or {}), dict(rejected_tags or {})
    if tag is None:
        if default_tag is None:
            raise ValueError(f"{label} kv 'tag' is required")
        return WireTag(base=default_tag, is_alias=True)
    if type(tag) is not str or not tag.strip():
        raise TypeError(f"{label} kv 'tag' must be a non-empty str, got {tag!r}")
    parts = [p.strip() for p in tag.strip().split("@")]
    head = parts[0]
    if head in rej:
        raise NotImplementedError(rej[head])
    if head in amap:
        base, is_alias = amap[head], True
    elif head in valid:
        base, is_alias = head, False
    else:
        raise ValueError(f"unsupported {label} kv_wire tag {tag!r}")
    return WireTag(base, *parse_wire_tag_modifiers(parts[1:], tag, label=label), is_alias)


def validate_block_ids(ids: Any, limit: int, label: str = "block", *, unique: bool = True) -> List[int]:
    if type(ids) not in (list, tuple) or not ids:
        raise ValueError(f"{label}s must be non-empty list[int], got {ids!r}")
    out, seen = [], set()
    for item in ids:
        if type(item) is not int or not 0 <= item < limit:
            raise ValueError(f"{label} id {item!r} out of range [0, {limit})")
        if unique and item in seen:
            raise ValueError(f"duplicate {label} id {item}")
        seen.add(item)
        out.append(int(item))
    return out


def validate_layer_indices(layers: Any, known: Iterable[int], label: str = "tag", *, unique: bool = True) -> List[int]:
    kl = sorted(int(l) for l in known)
    if layers is None:
        return kl
    if type(layers) not in (list, tuple) or not layers:
        raise ValueError(f"layers must be None or non-empty list[int], got {layers!r}")
    ks, out, seen = set(kl), [], set()
    for lyr in layers:
        if type(lyr) is not int or lyr not in ks:
            raise ValueError(f"layer {lyr!r} invalid for {label!r} ({kl})")
        if unique and lyr in seen:
            raise ValueError(f"duplicate layer {lyr}")
        seen.add(lyr)
        out.append(int(lyr))
    return out


def read_device_blocks(
    arr: Any, idx_np: np.ndarray, *, tag: Optional[Any] = None, layer: Optional[int] = None
) -> bytes:
    if tag is not None and layer is not None:
        with get_layer_io_lock(tag, layer):
            return read_device_blocks(arr, idx_np)
    idx = np.asarray(idx_np, dtype=np.int32).reshape(-1)
    n_idx = int(idx.size)
    if type(arr) is np.ndarray:
        return np.ascontiguousarray(arr[idx]).tobytes()
    if n_idx == 0:
        return b""
    import jax

    cap = _wire_bucket_cap(n_idx)
    pad_idx = np.zeros((cap,), dtype=np.int32)
    pad_idx[:n_idx] = idx
    sh = arr_sharding(arr)
    mesh = sharding_mesh(sh)
    rep_sh = spmd_mesh.make_sharding(mesh, ()) if mesh is not None else sh
    idx_dev = spmd_mesh.put_replicated_for_array(jax, arr, pad_idx)
    out_dev = _get_block_gather_jit(jax, rep_sh, arr.dtype)(arr, idx_dev)
    host_np = np.asarray(spmd_mesh.to_host_np(jax, out_dev))[:n_idx]
    return np.ascontiguousarray(host_np).tobytes()


def write_device_blocks(
    arr: Any, idx_np: np.ndarray, raw: bytes, block_shape: Optional[Tuple[int, ...]] = None,
    *, count: Optional[int] = None, tag: Optional[Any] = None, layer: Optional[int] = None,
) -> Any:
    if tag is not None and layer is not None:
        with get_layer_io_lock(tag, layer):
            return write_device_blocks(arr, idx_np, raw, block_shape, count=count)
    idx = np.asarray(idx_np, dtype=np.int32)
    n_idx = int(idx.size)
    tshp = (n_idx if count is None else int(count),) + tuple(int(d) for d in (arr.shape[1:] if block_shape is None else block_shape))
    if type(arr) is np.ndarray:
        out = np.array(arr, copy=True)
        out[idx] = np.frombuffer(raw, dtype=arr.dtype).reshape(tshp)
        return out
    import jax
    import jax.numpy as jnp
    sh = arr_sharding(arr)
    dt = arr.dtype
    raw_dt = np.uint16 if dt == jnp.bfloat16 else (np.uint8 if dt == jnp.float8_e4m3fn else np.dtype(str(dt)))
    val_np = np.frombuffer(raw, dtype=raw_dt).reshape(tshp)
    can_bucket = (count is None or int(count) == n_idx) and n_idx > 0
    if can_bucket:
        cap = _wire_bucket_cap(n_idx)
        pad_idx = np.full((cap,), int(arr.shape[0]), dtype=np.int32)
        pad_idx[:n_idx] = idx
        if cap != n_idx:
            pad_val = np.zeros((cap, *tshp[1:]), dtype=raw_dt)
            pad_val[:n_idx] = val_np
            val_np, idx = pad_val, pad_idx
        else:
            idx = pad_idx
    idx_dev = spmd_mesh.put_replicated_for_array(jax, arr, idx)
    upd_raw = spmd_mesh.put_replicated_for_array(jax, arr, np.ascontiguousarray(val_np))
    if sh is not None:
        return _get_block_scatter_jit(jax, sh)(arr, idx_dev, upd_raw)
    upd = jax.lax.bitcast_convert_type(upd_raw, dt) if upd_raw.dtype != dt else upd_raw
    return arr.at[idx_dev].set(upd, mode="drop")


def prewarm_device_blocks_write(arr: Any, buckets: Sequence[int] = (1, 4, 16, 64), *, warm_read: bool = True) -> Any:
    if arr is None or type(arr) is np.ndarray or not is_jax_array(arr):
        return arr
    import jax
    import jax.numpy as jnp
    sh = arr_sharding(arr)
    if sh is None:
        return arr
    mesh = sharding_mesh(sh)
    dt, blk_shp = arr.dtype, tuple(int(d) for d in arr.shape[1:])
    raw_dt = np.uint16 if dt == jnp.bfloat16 else (np.uint8 if dt == jnp.float8_e4m3fn else np.dtype(str(dt)))
    rep_sh = spmd_mesh.make_sharding(mesh, ()) if mesh is not None else sh
    scatter = _get_block_scatter_jit(jax, sh)
    gather = _get_block_gather_jit(jax, rep_sh, dt) if warm_read else None
    cur, ready = arr, []
    for cap in sorted({max(1, int(b)) for b in buckets}):
        w_ix = spmd_mesh.put_replicated_for_array(jax, cur, np.full((cap,), int(cur.shape[0]), dtype=np.int32))
        upd = spmd_mesh.put_replicated_for_array(jax, cur, np.zeros((cap, *blk_shp), dtype=raw_dt))
        cur = scatter(cur, w_ix, upd)
        if gather is not None:
            r_ix = spmd_mesh.put_replicated_for_array(jax, cur, np.zeros((cap,), dtype=np.int32))
            ready.append(gather(cur, r_ix))
    ready.append(cur)
    jax.block_until_ready(ready)
    return cur


def read_slice_bf16_u16(arr: Any, idx_np: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx_np, dtype=np.int32)
    if type(arr) is np.ndarray:
        sub = arr[idx]
        return np.ascontiguousarray(sub).view(np.uint16) if (str(sub.dtype) == "bfloat16" or sub.dtype == np.uint16) else f32_to_bf16_u16(np.asarray(sub, dtype=np.float32))
    import jax
    import jax.numpy as jnp
    sub = arr[spmd_mesh.put_replicated_for_array(jax, arr, idx)]
    if sub.dtype == jnp.bfloat16:
        return np.ascontiguousarray(spmd_mesh.to_host_np(jax, jax.lax.bitcast_convert_type(sub, jnp.uint16)), dtype=np.uint16)
    return f32_to_bf16_u16(np.asarray(spmd_mesh.to_host_np(jax, sub.astype(jnp.float32)), dtype=np.float32))


def write_slice_bf16_u16(arr: Any, idx_np: np.ndarray, host_u16: np.ndarray) -> Any:
    idx = np.asarray(idx_np, dtype=np.int32)
    if type(arr) is np.ndarray:
        out = np.array(arr, copy=True)
        out[idx] = np.ascontiguousarray(host_u16, dtype=np.uint16).view(arr.dtype) if (str(arr.dtype) == "bfloat16" or arr.dtype == np.uint16) else bf16_u16_to_f32(host_u16).astype(arr.dtype)
        return out
    import jax
    import jax.numpy as jnp
    sh, idx_dev = arr_sharding(arr), spmd_mesh.put_replicated_for_array(jax, arr, idx)
    if arr.dtype == jnp.bfloat16:
        upd = jax.lax.bitcast_convert_type(spmd_mesh.put_replicated_for_array(jax, arr, np.ascontiguousarray(host_u16, dtype=np.uint16)), jnp.bfloat16)
    else:
        upd = spmd_mesh.put_replicated_for_array(jax, arr, bf16_u16_to_f32(host_u16))
        if upd.dtype != arr.dtype:
            upd = upd.astype(arr.dtype)
    return _get_block_scatter_jit(jax, sh)(arr, idx_dev, upd) if sh is not None else arr.at[idx_dev].set(upd)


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
        pad[..., :d_sz] = packed
        packed = pad
    return np.ascontiguousarray(packed).tobytes()


def unpack_mha_rpa_bf16(
    raw: bytes, num_blocks: int, page_tokens: int, num_kv_heads: int, head_dim: int, tp_rank: int = 0, tp_size: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    del tp_rank
    if tp_size > 1 and num_kv_heads % tp_size != 0:
        raise ValueError(f"num_kv_heads={num_kv_heads} not divisible by tp_size={tp_size}")
    kv = np.frombuffer(raw, dtype=np.uint16).reshape(num_blocks, page_tokens, num_kv_heads // tp_size, 2, ((head_dim + 127) // 128) * 128)[..., :head_dim]
    return np.ascontiguousarray(kv[:, :, :, 0, :]), np.ascontiguousarray(kv[:, :, :, 1, :])


def read_mha_pair_rpa_bf16(k: Any, v: Any, idx_np: np.ndarray, tp_rank: int = 0, tp_size: int = 1) -> bytes:
    return pack_mha_rpa_bf16(read_slice_bf16_u16(k, idx_np), read_slice_bf16_u16(v, idx_np), tp_rank, tp_size)


def write_mha_pair_rpa_bf16(k: Any, v: Any, idx_np: np.ndarray, raw: bytes, tp_rank: int = 0, tp_size: int = 1) -> Tuple[Any, Any]:
    n_b, t_sz, h_tot, d_sz = int(idx_np.size), int(k.shape[1]), int(k.shape[2]), int(k.shape[3])
    if tp_size > 1 and h_tot % tp_size != 0:
        raise ValueError(f"num_kv_heads={h_tot} not divisible by tp_size={tp_size}")
    lh = h_tot // tp_size
    ku, vu = unpack_mha_rpa_bf16(raw, n_b, t_sz, lh, d_sz)
    if tp_size > 1:
        kf, vf, lo = read_slice_bf16_u16(k, idx_np).copy(), read_slice_bf16_u16(v, idx_np).copy(), tp_rank * lh
        kf[:, :, lo : lo + lh, :], vf[:, :, lo : lo + lh, :] = ku, vu
        ku, vu = kf, vf
    return write_slice_bf16_u16(k, idx_np, ku), write_slice_bf16_u16(v, idx_np, vu)


def attach_fp8_scales(pool: Any, scale_shape_per_block: Sequence[int], dtype: str = "float32") -> List[np.ndarray]:
    pool.scale_layers = [np.zeros((int(pool.num_pages),) + tuple(int(d) for d in scale_shape_per_block), dtype=np.dtype(dtype)) for _ in range(int(pool.num_layers))]
    return pool.scale_layers


def _rpa_shard_geom(pool: Any, tp_size: int) -> Tuple[int, Any, int, int, int, int, int, int]:
    isz = 1 if pool.kv_bits == 8 else 2
    t_sz, h_g, pk, d_al = (int(x) for x in pool.block_shape())
    h2l = 2 * (int(pool.num_kv_heads) // tp_size)
    return isz, (np.uint8 if isz == 1 else np.uint16), t_sz, h_g, pk, d_al, h2l, ((h2l + pk - 1) // pk) * pk


def read_rpa_head_shard(pool: Any, norm_blocks: List[int], layer: int, tp_rank: int, tp_size: int) -> bytes:
    _, dt, t_sz, h_g, pk, d_al, h2l, h2a = _rpa_shard_geom(pool, tp_size)
    b_cnt, h0 = len(norm_blocks), tp_rank * h2l
    sh = np.frombuffer(pool.read_blocks(norm_blocks, [layer]), dtype=dt).reshape(b_cnt, t_sz, h_g * pk, d_al)[:, :, h0 : h0 + h2l, :]
    if h2a != h2l:
        pad = np.zeros((b_cnt, t_sz, h2a, d_al), dtype=dt)
        pad[:, :, :h2l, :] = sh
        sh = pad
    return np.ascontiguousarray(sh).tobytes()


def write_rpa_head_shard(pool: Any, norm_blocks: List[int], layer: int, shard_raw: bytes, tp_rank: int, tp_size: int) -> None:
    isz, dt, t_sz, h_g, pk, d_al, h2l, h2a = _rpa_shard_geom(pool, tp_size)
    b_cnt, h0, exp = len(norm_blocks), tp_rank * h2l, len(norm_blocks) * t_sz * h2a * d_al * isz
    if len(shard_raw) != exp:
        raise ValueError(f"TP shard payload size {len(shard_raw)} != {exp}")
    cur = np.frombuffer(pool.read_blocks(norm_blocks, [layer]), dtype=dt).copy().reshape(b_cnt, t_sz, h_g * pk, d_al)
    cur[:, :, h0 : h0 + h2l, :] = np.frombuffer(shard_raw, dtype=dt).reshape(b_cnt, t_sz, h2a, d_al)[:, :, :h2l, :]
    pool.write_blocks(norm_blocks, [layer], np.ascontiguousarray(cur).tobytes())


def read_scale_layer(pool: Any, norm_blocks: List[int], layer: int, scale_bytes: int, *, fp8_quant: Any = None) -> bytes:
    if (sl := pool.scale_layers) is not None:
        arr = sl[layer]
        if is_jax_array(arr):
            import jax
            idx_dev = spmd_mesh.put_replicated_for_array(jax, arr, np.asarray(norm_blocks, dtype=np.int32))
            g = np.asarray(spmd_mesh.to_host_np(jax, arr[idx_dev]))
        else:
            g = np.asarray(arr)[norm_blocks]
        raw = np.ascontiguousarray(g).view(np.uint8).tobytes()
        if len(raw) != len(norm_blocks) * scale_bytes:
            raise ValueError(f"scale_layers[{layer}] byte count {len(raw)} != {len(norm_blocks) * scale_bytes}")
        return raw
    if fp8_quant is not None and scale_bytes % 8 == 0:
        bs = np.empty((len(norm_blocks), 2, scale_bytes // 8), dtype=np.float32)
        bs[:, 0, :], bs[:, 1, :] = np.float32(fp8_quant.k_scale), np.float32(fp8_quant.v_scale)
        return bs.view(np.uint8).tobytes()
    raise ValueError(f"scale={scale_bytes}B/block requested, but pool has no scale_layers")


def write_scale_layer(pool: Any, norm_blocks: List[int], layer: int, raw: bytes, scale_bytes: int) -> None:
    if len(raw) != len(norm_blocks) * scale_bytes:
        raise ValueError(f"scale payload size {len(raw)} != {len(norm_blocks) * scale_bytes}")
    sl = pool.scale_layers
    if sl is None:
        sl = [np.zeros((int(pool.num_pages), scale_bytes), dtype=np.uint8) for _ in range(int(pool.num_layers))]
        pool.scale_layers = sl
    arr = sl[layer]
    if is_jax_array(arr):
        import jax
        upd = np.frombuffer(raw, dtype=np.dtype(str(arr.dtype))).reshape((len(norm_blocks),) + tuple(int(x) for x in arr.shape[1:]))
        idx_dev = spmd_mesh.put_replicated_for_array(jax, arr, np.asarray(norm_blocks, dtype=np.int32))
        sl[layer] = arr.at[idx_dev].set(spmd_mesh.put_replicated_for_array(jax, arr, upd))
    else:
        arr[norm_blocks] = np.frombuffer(raw, dtype=arr.dtype).reshape((len(norm_blocks),) + tuple(arr.shape[1:]))


def _spmd_wire_geom(
    pool: Any, blocks: List[int], layers: Optional[List[int]], tp_rank: int, tp_size: int, slice_heads: bool
) -> Tuple[List[int], List[int], int, int, int, int, int, int, int, int]:
    nb, nl = validate_block_ids(blocks, int(pool.num_pages)), validate_layer_indices(layers, range(int(pool.num_layers)))
    ps, h_g, pk, d_al = (int(x) for x in pool.block_shape())
    kvh, hd = int(pool.num_kv_heads), int(pool.head_dim)
    total_h = h_g * pk
    if slice_heads:
        if tp_size <= 0 or total_h % tp_size != 0 or not 0 <= tp_rank < tp_size:
            raise ValueError(f"invalid TP slice: total_h={total_h}, tp_rank={tp_rank}, tp_size={tp_size}")
        lh2 = total_h // tp_size
        h0 = tp_rank * lh2
    else:
        lh2, h0 = total_h, 0
    h_pad = ((lh2 + pk - 1) // pk) * pk if slice_heads else total_h
    return nb, nl, ps, h_g, pk, d_al, hd, lh2, h0, h_pad


def _spmd_loc_ri_li(pool: Any, norm_b: List[int], *, allocate: bool) -> Tuple[Any, Any, Any]:
    import jax
    locs = [pool.block_loc(b, allocate=True) if allocate else pool.block_loc(b) for b in norm_b]
    rep = jax.sharding.NamedSharding(pool.mesh, jax.sharding.PartitionSpec())
    return (
        rep,
        spmd_mesh.put_to_target(jax, np.asarray([r for r, _ in locs], dtype=np.int32), rep),
        spmd_mesh.put_to_target(jax, np.asarray([p for _, p in locs], dtype=np.int32), rep),
    )


def spmd_read_blocks(
    pool: Any, blocks: List[int], layers: Optional[List[int]], *, tp_rank: int = 0, tp_size: int = 1, slice_heads: bool = False
) -> bytes:
    import jax
    nb, nl, ps, h_g, pk, d_al, hd, lh2, h0, h_pad = _spmd_wire_geom(pool, blocks, layers, tp_rank, tp_size, slice_heads)
    _, ri, li = _spmd_loc_ri_li(pool, nb, allocate=False)
    parts: List[bytes] = []
    for lyr in nl:
        with get_layer_io_lock(("spmd", id(pool)), lyr):
            raw = np.asarray(spmd_mesh.to_host_np(jax, pool.layers[lyr][ri, li])).view(np.uint16)[:, :, h0 : h0 + lh2, :]
        pad = np.zeros((len(nb), ps, h_pad, d_al), dtype=np.uint16)
        pad[:, :, :lh2, :hd] = raw
        parts.append(np.ascontiguousarray(pad if slice_heads else pad.reshape(len(nb), ps, h_g, pk, d_al)).tobytes())
    return b"".join(parts)


def spmd_write_blocks(
    pool: Any, blocks: List[int], layers: Optional[List[int]], payload: bytes, *, tp_rank: int = 0, tp_size: int = 1, slice_heads: bool = False
) -> int:
    import jax
    import jax.numpy as jnp
    nb, nl, ps, _hg, _pk, d_al, hd, lh2, h0, h_pad = _spmd_wire_geom(pool, blocks, layers, tp_rank, tp_size, slice_heads)
    seg = len(nb) * ps * h_pad * d_al * 2
    exp = len(nl) * seg
    if len(payload) != exp:
        raise ValueError(f"payload size mismatch: got {len(payload)}, expected {exp}")
    rep, ri, li = _spmd_loc_ri_li(pool, nb, allocate=True)
    scatter = _get_spmd_scatter_jit(jax, pool.sharding, slice_heads, h0, lh2)
    for idx, lyr in enumerate(nl):
        sub = np.ascontiguousarray(np.frombuffer(payload[idx * seg : (idx + 1) * seg], dtype=np.uint16).reshape(len(nb), ps, h_pad, d_al)[:, :, :lh2, :hd])
        upd = jax.lax.bitcast_convert_type(spmd_mesh.put_to_target(jax, sub, rep), jnp.bfloat16)
        with get_layer_io_lock(("spmd", id(pool)), lyr):
            pool.replace_layer(lyr, scatter(pool.layers[lyr], ri, li, upd))
    return exp


@dataclass(frozen=True)
class TagWireDesc:
    tag: str
    num_blocks: Callable[[], int]
    known_layers: Callable[[], Sequence[int]]
    get_arrays: Callable[[int], Sequence[Any]]
    set_arrays: Callable[[int, Sequence[Any]], None]
    id_label: str = "block"
    mha_pair_wire: bool = False
    pre_read: Optional[Callable[[Sequence[int]], None]] = None
    pre_write: Optional[Callable[[Sequence[int]], None]] = None
    post_write: Optional[Callable[[Sequence[int], Sequence[int]], None]] = None
    write_lock: Optional[Callable[[], Any]] = None


class PdKvWireAdapter:
    def __init__(
        self, descriptors: Sequence[TagWireDesc], *, aliases: Optional[Mapping[str, str]] = None,
        rejected_tags: Optional[Mapping[str, str]] = None, default_tag: Optional[str] = None, label: str = "kv",
    ) -> None:
        self._descs = {d.tag: d for d in descriptors}
        self._aliases, self._rejected, self._default_tag, self._label = dict(aliases or {}), dict(rejected_tags or {}), default_tag, label

    def _layer_lock(self, tag: str, layer: int) -> threading.Lock:
        return get_layer_io_lock(str(tag), int(layer))

    def parse(self, tag: Optional[str]) -> Tuple[TagWireDesc, WireTag]:
        wt = parse_wire_tag(tag, self._descs.keys(), aliases=self._aliases, rejected_tags=self._rejected, default_tag=self._default_tag, label=self._label)
        return self._descs[wt.base], wt

    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
        desc, wt = self.parse(tag)
        nb, nl = validate_block_ids(blocks, int(desc.num_blocks()), desc.id_label), validate_layer_indices(layers, desc.known_layers(), desc.tag)
        idx_np, parts = np.asarray(nb, dtype=np.int32), []
        with ExitStack() as stack:
            for lyr in sorted(set(nl)):
                stack.enter_context(self._layer_lock(desc.tag, lyr))
            if desc.pre_read is not None:
                desc.pre_read(nl)
            for lyr in nl:
                arrs = desc.get_arrays(lyr)
                if desc.mha_pair_wire and wt.is_alias:
                    if wt.scale_bytes != 0:
                        raise NotImplementedError(f"{self._label} MHA full KV wire is bf16 (no scale plane)")
                    parts.append(read_mha_pair_rpa_bf16(arrs[0], arrs[1], idx_np, wt.tp_rank, wt.tp_size))
                elif len(arrs) == 1 or len(nb) <= 1:
                    parts.extend(read_device_blocks(arr, idx_np) for arr in arrs)
                else:
                    n_blk = len(nb)
                    chunks = [np.frombuffer(read_device_blocks(arr, idx_np), dtype=np.uint8).reshape(n_blk, arr_block_nbytes(arr)) for arr in arrs]
                    parts.append(np.ascontiguousarray(np.concatenate(chunks, axis=1)).tobytes())
        return b"".join(parts)

    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
        if type(payload) not in (bytes, bytearray, memoryview):
            raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
        mv, (desc, wt) = memoryview(payload), self.parse(tag)
        nb, nl = validate_block_ids(blocks, int(desc.num_blocks()), desc.id_label), validate_layer_indices(layers, desc.known_layers(), desc.tag)
        idx_np = np.asarray(nb, dtype=np.int32)
        with ExitStack() as stack:
            for lyr in sorted(set(nl)):
                stack.enter_context(self._layer_lock(desc.tag, lyr))
            w_lock = desc.write_lock
            if desc.mha_pair_wire and wt.is_alias:
                if wt.scale_bytes != 0:
                    raise NotImplementedError(f"{self._label} MHA full KV wire is bf16 (no scale plane)")
                k0 = desc.get_arrays(nl[0])[0]
                t_sz, h_tot, d_sz = int(k0.shape[1]), int(k0.shape[2]), int(k0.shape[3])
                if wt.tp_size > 1 and h_tot % wt.tp_size != 0:
                    raise ValueError(f"num_kv_heads={h_tot} not divisible by tp_size={wt.tp_size}")
                seg = len(nb) * t_sz * (h_tot // wt.tp_size) * 2 * (((d_sz + 127) // 128) * 128) * 2
                exp = seg * len(nl)
                if len(mv) != exp:
                    raise ValueError(f"payload size {len(mv)} != expected {exp}")
                if w_lock is None:
                    if desc.pre_write is not None:
                        desc.pre_write(nl)
                    for i, lyr in enumerate(nl):
                        raw_seg = bytes(mv[i * seg : (i + 1) * seg])
                        arrs = desc.get_arrays(lyr)
                        desc.set_arrays(lyr, write_mha_pair_rpa_bf16(arrs[0], arrs[1], idx_np, raw_seg, wt.tp_rank, wt.tp_size))
                    if desc.post_write is not None:
                        desc.post_write(nb, nl)
                else:
                    for i, lyr in enumerate(nl):
                        raw_seg = bytes(mv[i * seg : (i + 1) * seg])
                        with w_lock():
                            if desc.pre_write is not None:
                                desc.pre_write([lyr])
                            arrs = desc.get_arrays(lyr)
                            desc.set_arrays(lyr, write_mha_pair_rpa_bf16(arrs[0], arrs[1], idx_np, raw_seg, wt.tp_rank, wt.tp_size))
                            if desc.post_write is not None:
                                desc.post_write(nb, [lyr])
            else:
                lsegs = [(lyr, [arr_block_nbytes(a) for a in desc.get_arrays(lyr)]) for lyr in nl]
                n_blk = len(nb)
                exp = sum(sum(bszs) * n_blk for _, bszs in lsegs)
                if len(mv) != exp:
                    raise ValueError(f"payload size {len(mv)} != expected {exp}")
                if w_lock is None and desc.pre_write is not None:
                    desc.pre_write(nl)
                pos = 0
                for lyr, blk_szs in lsegs:
                    if len(blk_szs) == 1 or n_blk <= 1:
                        seg_chunks = []
                        for bsz in blk_szs:
                            sz = bsz * n_blk
                            seg_chunks.append(bytes(mv[pos : pos + sz]))
                            pos += sz
                    else:
                        tot_blk = sum(blk_szs)
                        seg_sz = tot_blk * n_blk
                        mat = np.frombuffer(mv[pos : pos + seg_sz], dtype=np.uint8).reshape(n_blk, tot_blk)
                        pos += seg_sz
                        seg_chunks, off = [], 0
                        for bsz in blk_szs:
                            seg_chunks.append(np.ascontiguousarray(mat[:, off : off + bsz]).tobytes())
                            off += bsz
                    with (nullcontext() if w_lock is None else w_lock()):
                        if w_lock is not None and desc.pre_write is not None:
                            desc.pre_write([lyr])
                        arrs = desc.get_arrays(lyr)
                        desc.set_arrays(lyr, [write_device_blocks(arr, idx_np, raw_c, arr.shape[1:]) for arr, raw_c in zip(arrs, seg_chunks)])
                        if w_lock is not None and desc.post_write is not None:
                            desc.post_write(nb, [lyr])
                if w_lock is None and desc.post_write is not None:
                    desc.post_write(nb, nl)
            return exp

    def kv_layers(self, tag: Optional[str] = None) -> Dict[int, LayerReadyGroup]:
        desc, _ = self.parse(tag)
        out: Dict[int, LayerReadyGroup] = {}
        for lyr in (int(l) for l in desc.known_layers()):
            with self._layer_lock(desc.tag, lyr):
                out[lyr] = LayerReadyGroup(desc.get_arrays(lyr))
        return out


class PdKvWireMixinBase:
    _default_kv_tag: Optional[str] = None
    supports_kv_wire: bool = True
    accepts_kv_tag: bool = True

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes: raise NotImplementedError
    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int: raise NotImplementedError
    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[int, LayerReadyGroup]: raise NotImplementedError
    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
        return self._kv_wire_read(blocks, layers, self._default_kv_tag if tag is None else tag)
    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
        return self._kv_wire_write(blocks, layers, payload, self._default_kv_tag if tag is None else tag)
    def kv_layers(self, tag: Optional[str] = None) -> Dict[int, LayerReadyGroup]:
        return self._kv_wire_layers(self._default_kv_tag if tag is None else tag)


class GenericPdKvWireMixin(PdKvWireMixinBase):
    def _pd_kv_wire_adapter(self) -> PdKvWireAdapter: raise NotImplementedError
    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        return self._pd_kv_wire_adapter().kv_read(blocks, layers, tag=tag)
    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        return self._pd_kv_wire_adapter().kv_write(blocks, layers, payload, tag=tag)
    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[int, LayerReadyGroup]:
        return self._pd_kv_wire_adapter().kv_layers(tag=tag)


def bind_server_kv_wire(server: Any) -> Any:
    from rtp_llm.tpu.worker import server_helpers as sh

    def _norm_tag(params: Dict[str, Any]) -> Optional[str]:
        tag = params["tag"] if "tag" in params else None
        if tag is None:
            return None
        if type(tag) is not str or not tag.strip():
            raise TypeError(f"kv 'tag' must be a non-empty str, got {tag!r}")
        return tag.strip()

    def handle_kv_read(params: Dict[str, Any]) -> bytes:
        r, b = server._require_runner(), sh._validate_int_list(params["blocks"] if "blocks" in params else None, "blocks")
        l = None if ("layers" not in params or params["layers"] is None) else sh._validate_int_list(params["layers"], "layers")
        t = _norm_tag(params)
        sh._preflight_kv_read_frame_size(r, b, l, tag=t)
        out = r.kv_read(b, l) if t is None else r.kv_read(b, l, tag=t)
        if type(out) not in (bytes, bytearray, memoryview):
            raise TypeError(f"runner.kv_read must return bytes, got {type(out).__name__}")
        return bytes(out)

    def handle_kv_write(params: Dict[str, Any]) -> Dict[str, Any]:
        r, b = server._require_runner(), sh._validate_int_list(params["blocks"] if "blocks" in params else None, "blocks")
        l = None if ("layers" not in params or params["layers"] is None) else sh._validate_int_list(params["layers"], "layers")
        t, p = _norm_tag(params), (params["payload"] if "payload" in params else None)
        if type(p) not in (bytes, bytearray, memoryview):
            raise TypeError(f"kv_write 'payload' must be bytes, got {type(p).__name__}")
        w = r.kv_write(b, l, bytes(p)) if t is None else r.kv_write(b, l, bytes(p), tag=t)
        res: Dict[str, Any] = {"written": int(w), "bytes": int(w)}
        if "wait_for_completion" in params and params["wait_for_completion"]:
            cl = r.kv.layers if (t is None and r.kv is not None) else r.kv_layers(t)
            if cl is None:
                raise RuntimeError("completed KV import requires explicit KV layer arrays")
            for lyr in (l if l is not None else (list(cl.keys()) if type(cl) is dict else range(len(cl)))):
                cl[lyr].block_until_ready()
            res["completed"] = True
        return res

    server.register(protocol.METHOD_KV_READ, handle_kv_read)
    server.register(protocol.METHOD_KV_WRITE, handle_kv_write)
    return server
