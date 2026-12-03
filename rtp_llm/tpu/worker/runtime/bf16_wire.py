# -*- coding: utf-8 -*-
"""Canonical IEEE-754 float32 <-> bfloat16 (RNE), wire tuple, and DeviceHiddenHandle helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

__all__ = [
    "DeviceHiddenHandle",
    "as_bf16_u16",
    "bf16_round_f32",
    "bf16_u16_to_f32",
    "encode_bf16_wire",
    "f32_to_bf16_u16",
    "hidden_to_wire",
    "jax_to_wire",
    "materialize_hidden_states",
    "materialize_wire_response",
    "to_bf16_bytes",
    "wire_to_bf16_u16",
    "wire_to_jax",
]

_BF16_DTYPE = "bfloat16"


def f32_to_bf16_u16(arr: Any, *, preserve_special: bool = False) -> np.ndarray:
    u = np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    if preserve_special:
        rnd = (
            (u.astype(np.uint64) + np.uint64(0x7FFF) + lsb.astype(np.uint64)) >> np.uint64(16)
        ).astype(np.uint16)
        return np.where(
            (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000),
            (u >> np.uint32(16)).astype(np.uint16),
            rnd,
        )
    return ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def as_bf16_u16(arr: Any, *, preserve_special: bool = False) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16 or str(a.dtype) == _BF16_DTYPE:
        return np.ascontiguousarray(a).view(np.uint16)
    return f32_to_bf16_u16(a, preserve_special=preserve_special)


def bf16_u16_to_f32(u16: Any) -> np.ndarray:
    return (
        np.ascontiguousarray(np.asarray(u16, dtype=np.uint16)).astype(np.uint32) << np.uint32(16)
    ).view(np.float32)


def bf16_round_f32(arr: Any, *, preserve_special: bool = True) -> np.ndarray:
    u = np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).view(np.uint32)
    rnd = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    if preserve_special:
        out = np.where(
            (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000),
            u & np.uint32(0xFFFF0000),
            rnd,
        )
    else:
        out = rnd
    return out.view(np.float32)


def to_bf16_bytes(arr: Any) -> bytes:
    return as_bf16_u16(arr).tobytes()


def encode_bf16_wire(arr: Any) -> Tuple[bytes, str, List[int]]:
    u16 = as_bf16_u16(arr)
    return u16.tobytes(), _BF16_DTYPE, [int(d) for d in u16.shape]


def hidden_to_wire(host_hidden: Any, total_tokens: int) -> Tuple[bytes, str, List[int]]:
    u16 = as_bf16_u16(host_hidden)
    if u16.ndim != 2:
        raise ValueError(f"host_hidden must be 2-D [rows, hidden], got shape {u16.shape}")
    c = u16[: int(total_tokens)]
    if int(c.shape[0]) != int(total_tokens):
        raise ValueError(f"crop produced {int(c.shape[0])} rows, expected {total_tokens}")
    return c.tobytes(), _BF16_DTYPE, [int(c.shape[0]), int(c.shape[1])]


def wire_to_bf16_u16(data: bytes, shape: Optional[Sequence[int]] = None) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint16)
    if shape is None:
        return arr
    shp = tuple(int(d) for d in shape)
    if arr.size != math.prod(shp):
        raise ValueError(f"wire size mismatch: {arr.size} elements vs shape {list(shp)}")
    return arr.reshape(shp)


def jax_to_wire(arr: Any, *, rows: Optional[int] = None) -> Tuple[bytes, str, List[int]]:
    sub = arr[: int(rows)] if rows is not None else arr
    if type(sub) is np.ndarray:
        return encode_bf16_wire(sub)
    import jax
    import jax.numpy as jnp
    from . import spmd_mesh

    if type(sub).__module__.startswith(("jax", "jaxlib")):
        sub.block_until_ready()
    if sub.dtype == jnp.bfloat16:
        u16 = np.ascontiguousarray(
            spmd_mesh.to_host_np(jax, jax.lax.bitcast_convert_type(sub, jnp.uint16)),
            dtype=np.uint16,
        )
        return u16.tobytes(), _BF16_DTYPE, [int(d) for d in u16.shape]
    return encode_bf16_wire(spmd_mesh.to_host_np(jax, sub))


def materialize_hidden_states(
    array: Any, rows: int, hidden_size: Optional[int] = None
) -> Tuple[bytes, str, List[int]]:
    data, dt, shape = jax_to_wire(array, rows=int(rows))
    if hidden_size is not None and (len(shape) != 2 or shape != [int(rows), int(hidden_size)]):
        raise ValueError(f"hidden_states shape {shape} != expected [{int(rows)}, {int(hidden_size)}]")
    return data, dt, shape


def wire_to_jax(hidden_in: Any, device: Any = None) -> Any:
    import jax
    import jax.numpy as jnp
    from . import spmd_mesh

    if type(hidden_in) is tuple and len(hidden_in) == 3:
        raw, dt, shape = hidden_in
        shp = tuple(int(d) for d in shape)
        if dt == _BF16_DTYPE:
            u16 = np.frombuffer(bytes(raw), dtype=np.uint16).reshape(shp)
            u16_dev = spmd_mesh.put_to_target(jax, u16, device) if device is not None else jnp.asarray(u16)
            return jax.lax.bitcast_convert_type(u16_dev, jnp.bfloat16).astype(jnp.float32)
        arr = np.frombuffer(bytes(raw), dtype=np.float32).reshape(shp)
        return spmd_mesh.put_to_target(jax, arr, device) if device is not None else jnp.asarray(arr, dtype=np.float32)
    ht = type(hidden_in)
    if jax.Array in ht.__mro__ or jax.core.Tracer in ht.__mro__ or ht.__module__.startswith(("jax", "jaxlib")):
        if device is None:
            return hidden_in.astype(jnp.float32)
        if not spmd_mesh.is_fully_addressable(hidden_in) and not spmd_mesh.is_sharding_target(device):
            hidden_in = spmd_mesh.to_host_np(jax, hidden_in)
        return spmd_mesh.put_to_target(jax, hidden_in, device).astype(jnp.float32)
    host = np.asarray(hidden_in, dtype=np.float32)
    return spmd_mesh.put_to_target(jax, host, device) if device is not None else jnp.asarray(host, dtype=np.float32)


class DeviceHiddenHandle:
    __slots__ = ("array", "total_tokens", "hidden_size")

    def __init__(self, array: Any, *, total_tokens: int, hidden_size: int) -> None:
        self.array = array
        self.total_tokens = int(total_tokens)
        self.hidden_size = int(hidden_size)

    def materialize(self, rows: Optional[int] = None) -> Tuple[bytes, str, List[int]]:
        return materialize_hidden_states(
            self.array, self.total_tokens if rows is None else int(rows), self.hidden_size
        )

    def __reduce__(self) -> Any:
        raise TypeError("DeviceHiddenHandle cannot cross RPC frames; call .materialize() in-process")


def materialize_wire_response(resp: Dict[str, Any]) -> Dict[str, Any]:
    hs = resp["hidden_states"] if "hidden_states" in resp else None
    if type(hs) is tuple and len(hs) == 3 and type(hs[0]) is DeviceHiddenHandle:
        return {**resp, "hidden_states": hs[0].materialize()}
    if type(hs) is DeviceHiddenHandle:
        return {**resp, "hidden_states": hs.materialize()}
    return resp
