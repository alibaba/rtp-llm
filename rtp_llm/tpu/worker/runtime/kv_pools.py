# -*- coding: utf-8 -*-
"""Shared KV pool protocols, generic multi-tag pool registry, and COW/zero block ops."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from .runner_base import require_worker_jax

__all__ = [
    "KvPoolLike",
    "LayerReadyGroup",
    "NULL_SLOT",
    "PoolSpec",
    "TagPoolSpec",
    "copy_spmd_blocks",
    "dtype_itemsize",
    "norm_block_indices",
    "require_worker_jax",
    "zero_spmd_blocks",
]

NULL_SLOT = 0
_DTYPE_BYTES: Dict[str, int] = {
    "bool": 1, "int8": 1, "uint8": 1, "fp8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1, "i8": 1, "u8": 1,
    "f16": 2, "fp16": 2, "float16": 2, "bf16": 2, "bfloat16": 2, "int16": 2, "uint16": 2, "i16": 2, "u16": 2,
    "f32": 4, "fp32": 4, "float32": 4, "int32": 4, "uint32": 4, "i32": 4, "u32": 4,
    "f64": 8, "fp64": 8, "float64": 8, "int64": 8, "uint64": 8, "i64": 8, "u64": 8,
}


def dtype_itemsize(dtype_name: Any) -> int:
    key = str(dtype_name).strip().lower()
    if key in _DTYPE_BYTES:
        return _DTYPE_BYTES[key]
    for width, tag in ((8, "64"), (4, "32"), (2, "16"), (1, "8")):
        if tag in key:
            return width
    raise ValueError(f"unsupported dtype {dtype_name!r}")


class LayerReadyGroup:
    """Group of device/host arrays synchronized together via ``block_until_ready()``."""

    def __init__(self, arrays: Sequence[Any]) -> None:
        self.arrays = [a for a in arrays if a is not None]

    def block_until_ready(self) -> None:
        import numpy as np

        for arr in self.arrays:
            if type(arr) is np.ndarray:
                continue
            arr.block_until_ready()


@runtime_checkable
class KvPoolLike(Protocol):
    num_layers: int
    num_pages: int
    page_size: int
    layers: List[Any]
    kv_bits: int
    scale_layers: Optional[List[Any]]

    def block_shape(self) -> Tuple[int, ...]: ...
    def block_nbytes(self) -> int: ...
    def replace_layer(self, layer: int, updated: Any) -> None: ...


@dataclass(frozen=True)
class PoolSpec:
    pool: str
    layer: int
    kind: str
    shape: Tuple[int, ...]
    dtype: str = "f32"
    _DTYPE_BYTES: ClassVar[Dict[str, int]] = dict(_DTYPE_BYTES)

    @property
    def key(self) -> Tuple[str, int, str]:
        return (self.pool, int(self.layer), self.kind)

    @property
    def nbytes(self) -> int:
        item_sz = self._DTYPE_BYTES.get(str(self.dtype).lower(), dtype_itemsize(self.dtype))
        return math.prod(int(d) for d in self.shape) * item_sz

    @property
    def block_nbytes(self) -> int:
        if not self.shape:
            return self.nbytes
        item_sz = self._DTYPE_BYTES.get(str(self.dtype).lower(), dtype_itemsize(self.dtype))
        return math.prod(int(d) for d in self.shape[1:]) * item_sz

    def as_dict(self) -> Dict[str, Any]:
        return {
            "pool": self.pool,
            "layer": int(self.layer),
            "kind": self.kind,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
        }


@dataclass(frozen=True)
class TagPoolSpec:
    tag: str
    num_blocks: int
    layers: Tuple[int, ...]
    specs: Tuple[PoolSpec, ...] = field(default_factory=tuple)
    lifetime: str = "full_history"


def norm_block_indices(values: Any, label: str) -> List[int]:
    if type(values) not in (list, tuple):
        raise ValueError(f"{label} must be a list of integers")
    out: List[int] = []
    for v in values:
        if type(v) in (bool, float):
            raise ValueError(f"{label} must contain integers, got {v!r}")
        try:
            out.append(int(v))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must contain integers, got {v!r}") from exc
    return out


def _validate_copy_args(
    pool: Any,
    source_blocks: Sequence[int],
    target_blocks: Sequence[int],
    layers: Optional[Sequence[int]],
) -> Tuple[List[int], List[int], List[int]]:
    src = norm_block_indices(list(source_blocks), "source_blocks")
    dst = norm_block_indices(list(target_blocks), "target_blocks")
    if len(src) != len(dst) or len(set(dst)) != len(dst):
        raise ValueError("source_blocks and unique target_blocks must have equal lengths")
    sel = list(range(pool.num_layers)) if layers is None else norm_block_indices(list(layers), "layers")
    if not sel or len(set(sel)) != len(sel):
        raise ValueError("layers must be non-empty and unique")
    if any(b < 0 or b >= pool.num_pages for b in src + dst):
        raise ValueError("copy block index is outside the KV pool")
    if any(l < 0 or l >= pool.num_layers for l in sel):
        raise ValueError("copy layer index is outside the KV pool")
    return src, dst, sel


def _spmd_loc_indices(spmd_pool: Any, blocks: Sequence[int], *, allocate: bool = False) -> Tuple[Any, Any]:
    import jax
    import numpy as np
    from . import spmd_mesh

    locs = [spmd_pool.block_loc(b, allocate=True) if allocate else spmd_pool.block_loc(b) for b in blocks]
    rep = jax.sharding.NamedSharding(spmd_pool.mesh, jax.sharding.PartitionSpec())
    return (
        spmd_mesh.put_to_target(jax, np.asarray([r for r, _ in locs], np.int32), rep),
        spmd_mesh.put_to_target(jax, np.asarray([p for _, p in locs], np.int32), rep),
    )


def copy_spmd_blocks(
    spmd_pool: Any,
    source_blocks: Sequence[int],
    target_blocks: Sequence[int],
    layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    import jax

    sources, targets, selected = _validate_copy_args(spmd_pool, source_blocks, target_blocks, layers)
    if not sources:
        return {"copied_blocks": 0, "completed": True}
    sr, sp = _spmd_loc_indices(spmd_pool, sources, allocate=False)
    dr, dp = _spmd_loc_indices(spmd_pool, targets, allocate=True)
    gather = jax.jit(lambda a, ri, pi: a[ri, pi])
    scatter = jax.jit(lambda a, ri, pi, v: a.at[ri, pi].set(v), out_shardings=spmd_pool.sharding)
    snaps = [gather(spmd_pool.layers[lyr], sr, sp) for lyr in selected]
    jax.block_until_ready(snaps)
    updated = [scatter(spmd_pool.layers[lyr], dr, dp, snap) for lyr, snap in zip(selected, snaps)]
    jax.block_until_ready(updated)
    for lyr, val in zip(selected, updated):
        spmd_pool.replace_layer(lyr, val)
    return {"copied_blocks": len(sources), "completed": True}


def zero_spmd_blocks(spmd_pool: Any, block_ids: Sequence[int]) -> None:
    import jax

    ids = [int(b) for b in block_ids]
    if not ids:
        return
    r_i, p_i = _spmd_loc_indices(spmd_pool, ids, allocate=False)
    zfn = jax.jit(lambda a, ri, pi: a.at[ri, pi].set(0), out_shardings=spmd_pool.sharding)
    updated = [zfn(spmd_pool.layers[lyr], r_i, p_i) for lyr in range(spmd_pool.num_layers)]
    jax.block_until_ready(updated)
    spmd_pool.replace_all(updated)
    spmd_pool.free_blocks(ids)
