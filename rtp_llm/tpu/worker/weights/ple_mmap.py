# -*- coding: utf-8 -*-
"""CPU mmap PLE n-gram table, open-addressed slab cache, and shared PLE metadata helpers."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import itertools
import math
import os
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.worker.weights import safetensors_io as stio

__all__ = [
    "PLE_PLACEMENT_CPU", "PLE_PLACEMENT_TPU", "PLE_PLACEMENT_AUTO", "PleWeightError",
    "resolve_ple_placement", "ple_pack_rows", "extract_ple_refs", "PleRowSlab",
    "gather_ple_rows_u8", "gather_ple_rows_u16", "PleTableMmap", "ple_table_from_refs",
]

PLE_PLACEMENT_CPU, PLE_PLACEMENT_TPU, PLE_PLACEMENT_AUTO = "cpu", "tpu", "auto"
_PLE_PLACEMENTS = (PLE_PLACEMENT_CPU, PLE_PLACEMENT_TPU, PLE_PLACEMENT_AUTO)
_PLE_DTYPES = ("F8_E4M3", "BF16")
_DEFAULT_LAYER_PREFIX = "model.language_model.layers"
_PLE_HASH_C = np.uint64(0x9E3779B97F4A7C15)
_PLE_HASH_BITS = 21
_PLE_HASH_MASK = np.uint64((1 << _PLE_HASH_BITS) - 1)


class PleWeightError(ValueError):
    """Fail-fast PLE table geometry, placement, dtype, or readback contract error."""


def resolve_ple_placement(cfg_map: Optional[Mapping[str, Any]]) -> str:
    if cfg_map is None:
        return PLE_PLACEMENT_CPU
    raw = cfg_map.get("ple_placement")
    if raw is None:
        val = PLE_PLACEMENT_AUTO
    elif type(raw) is not str or (val := raw.strip().lower()) not in _PLE_PLACEMENTS:
        raise ValueError(f"ple_placement must be 'cpu', 'tpu', or 'auto', got {raw!r}")
    if val == PLE_PLACEMENT_AUTO:
        rr = cfg_map.get("pd_role")
        return PLE_PLACEMENT_TPU if (type(rr) is str and rr.strip().lower() == "decode") else PLE_PLACEMENT_CPU
    return val


def ple_pack_rows(head_dim: int) -> int:
    hd = int(head_dim)
    if hd < 1:
        raise PleWeightError(f"PLE head_dim must be >= 1, got {head_dim!r}")
    return 128 // math.gcd(hd, 128)


def _split_parts(cfg_or_parts: Any) -> int:
    return int(cfg_or_parts) if type(cfg_or_parts) is int else int(cfg_or_parts.split_ngram_parts)


def _cfg_ple_dtype(cfg_or_parts: Any, ple_dtype: Optional[str]) -> Optional[str]:
    if ple_dtype is not None:
        return str(ple_dtype)
    if type(cfg_or_parts) is int:
        return None
    return str(cfg_or_parts.ple_dtype)


def _resolve_shard_dtype(
    shard_refs: Mapping[int, Any], *, expected_dtype: Optional[str] = None, label: str = "PLE"
) -> str:
    dtypes = {str(ref.dtype) for ref in shard_refs.values()}
    if len(dtypes) != 1:
        raise PleWeightError(f"{label} mixed shard dtypes: {sorted(dtypes)}")
    shard_dt = next(iter(dtypes))
    if shard_dt not in _PLE_DTYPES:
        raise PleWeightError(f"{label} unsupported shard dtype {shard_dt!r}")
    if expected_dtype is not None and shard_dt != expected_dtype:
        raise PleWeightError(f"{label} shard dtype {shard_dt!r} != expected {expected_dtype!r}")
    return shard_dt


def _ple_shard_meta(
    model_dir: str, shard_refs: Mapping[int, Any], scale_ref: Optional[Any], *, ple_dtype: Optional[str] = None
) -> Tuple[int, List[int], int, float, str]:
    shard_dt = _resolve_shard_dtype(shard_refs, expected_dtype=ple_dtype)
    dims = {int(ref.shape[1]) for ref in shard_refs.values()}
    if len(dims) != 1:
        raise PleWeightError(f"inconsistent PLE shard head_dim: {sorted(dims)}")
    bounds = list(itertools.accumulate([0] + [int(ref.shape[0]) for ref in shard_refs.values()]))
    if shard_dt == "BF16":
        scale = 1.0
    else:
        if scale_ref is None:
            raise PleWeightError("F8_E4M3 PLE table missing weight_scale ref")
        scale = float(stio.read_tensors_batch(model_dir, [scale_ref], allow_lru=False)[scale_ref.name].reshape(-1)[0])
    return dims.pop(), bounds, int(bounds[-1]), scale, shard_dt


def _norm_row_ids(row_ids: Any, num_rows: int) -> Any:
    ids = (
        row_ids
        if (type(row_ids) is np.ndarray and row_ids.ndim == 1 and row_ids.dtype == np.int64)
        else np.asarray(row_ids if type(row_ids) is np.ndarray else list(row_ids), np.int64).reshape(-1)
    )
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= num_rows):
        raise ValueError(f"PLE row id out of range [0, {num_rows})")
    return ids


def _ple_hash(ids: Any) -> Any:
    return ((ids.astype(np.uint64) * _PLE_HASH_C) >> np.uint64(32)) & _PLE_HASH_MASK


def _decode_e4m3_lut(scale: float) -> Any:
    from rtp_llm.tpu.worker.quant import fp8 as qfp8

    return qfp8.e4m3_decode_table().astype(np.float32) * np.float32(scale)


def extract_ple_refs(
    refs: Mapping[str, Any], cfg_or_parts: Any, layer_idx: int,
    *, layer_prefix: str = _DEFAULT_LAYER_PREFIX, ple_dtype: Optional[str] = None,
) -> Tuple[Dict[int, Any], Optional[Any]]:
    parts = _split_parts(cfg_or_parts)
    pfx = f"{layer_prefix}.{layer_idx}.ple.ple_embedding.ngram_embedding"
    shard_refs: Dict[int, Any] = {}
    scale_ref = None
    for name, ref in refs.items():
        if name.startswith(f"{pfx}.shard_") and name.endswith(".weight"):
            shard_refs[int(name.rsplit(".shard_", 1)[1].split(".", 1)[0])] = ref
        elif name == f"{pfx}.weight_scale":
            scale_ref = ref
    if not shard_refs:
        raise PleWeightError(f"layer {layer_idx} missing PLE shard refs")
    if set(shard_refs) != set(range(parts)):
        raise PleWeightError(f"incomplete PLE shards for layer {layer_idx}: {sorted(shard_refs)} != range({parts})")
    shard_dt = _resolve_shard_dtype(
        shard_refs, expected_dtype=_cfg_ple_dtype(cfg_or_parts, ple_dtype), label=f"layer {layer_idx} PLE"
    )
    if shard_dt == "F8_E4M3" and scale_ref is None:
        raise PleWeightError(f"layer {layer_idx} F8_E4M3 PLE missing weight_scale ref")
    return dict(sorted(shard_refs.items())), scale_ref


class _PleTableBase:
    scale: float
    ple_dtype: str
    _e4m3_lut: Optional[Any]

    def raw_rows_u8(self, row_ids: Sequence[int]) -> Any:
        raise NotImplementedError

    def raw_rows_u16(self, row_ids: Sequence[int]) -> Any:
        raise NotImplementedError

    def close(self) -> None:
        return None

    def _lut(self) -> Any:
        if self._e4m3_lut is None:
            self._e4m3_lut = _decode_e4m3_lut(self.scale)
        return self._e4m3_lut

    def dequant_rows(self, row_ids: Sequence[int]) -> Any:
        if self.ple_dtype == "BF16":
            from rtp_llm.tpu.worker.runtime import bf16_wire

            return bf16_wire.bf16_u16_to_f32(self.raw_rows_u16(row_ids))
        return self._lut()[self.raw_rows_u8(row_ids)]


class PleRowSlab:
    """Lazy open-addressed slab cache for PleTableMmap (uint8 E4M3 or uint16 BF16)."""

    def __init__(self, head_dim: int, cap: int = 1_048_576, *, elem_bytes: int = 1) -> None:
        self.head_dim, self.cap, self.elem_bytes = int(head_dim), int(cap), int(elem_bytes)
        if self.elem_bytes not in (1, 2):
            raise PleWeightError(f"PleRowSlab elem_bytes must be 1 or 2, got {elem_bytes!r}")
        self._row_dtype = np.uint8 if self.elem_bytes == 1 else np.dtype("<u2")
        self._next = 0
        self._pool: Optional[ThreadPoolExecutor] = None
        self._keys: Optional[Any] = None
        self._slots: Optional[Any] = None
        self._slab: Optional[Any] = None

    def _ensure(self) -> None:
        if self._keys is None:
            self._keys = np.full(1 << _PLE_HASH_BITS, -1, np.int64)
            self._slots = np.empty(1 << _PLE_HASH_BITS, np.int32)
            self._slab = np.empty((self.cap, self.head_dim), self._row_dtype)
            self._next = 0

    def get_many(self, ids: Any) -> Tuple[Any, Any]:
        out, rem = np.empty((ids.size, self.head_dim), self._row_dtype), np.ones(ids.size, bool)
        if self._keys is None or ids.size == 0:
            return out, rem
        h0 = _ple_hash(ids)
        pos0 = h0.astype(np.intp)
        kv0 = self._keys[pos0]
        hit0 = kv0 == ids
        slots_all = np.empty(ids.size, np.int32)
        slots_all[hit0] = self._slots[pos0[hit0]]  # type: ignore[index]
        rem = ~hit0
        if rem.any() and not (kv0[rem] == -1).all():
            for k in range(1, 8):
                idx = np.flatnonzero(rem)
                if idx.size == 0:
                    break
                pos = ((h0[idx] + np.uint64(k)) & _PLE_HASH_MASK).astype(np.intp)
                kv = self._keys[pos]
                hit = kv == ids[idx]
                if hit.any():
                    hi = idx[hit]
                    slots_all[hi] = self._slots[pos[hit]]  # type: ignore[index]
                    rem[hi] = False
                if (kv == -1).all():
                    break
        if not rem.any():
            if ids.size >= 16384:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(max_workers=4)
                step, slab = max(1, (slots_all.size + 3) // 4), self._slab
                list(self._pool.map(
                    lambda s: np.take(slab, slots_all[s : s + step], axis=0, out=out[s : s + step]),
                    range(0, slots_all.size, step),
                ))
            else:
                np.take(self._slab, slots_all, axis=0, out=out)
        else:
            hi_ok = np.flatnonzero(~rem)
            if hi_ok.size:
                out[hi_ok] = self._slab[slots_all[hi_ok]]  # type: ignore[index]
        return out, rem

    def _drop_pool(self, wait: bool) -> None:
        pool = self._pool
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=wait)

    def close(self) -> None:
        self._drop_pool(True)

    def __del__(self) -> None:
        self._drop_pool(False)

    def put_many(self, ids: Any, rows_raw: Any) -> None:
        if ids.size == 0 or self.cap <= 0:
            return
        self._ensure()
        if ids.size > self.cap:
            ids, rows_raw = ids[-self.cap :], rows_raw[-self.cap :]
        if self._next + ids.size > self.cap:
            self._keys.fill(-1)  # type: ignore[union-attr]
            self._next = 0
        mask, h0 = int(_PLE_HASH_MASK), _ple_hash(ids)
        for r_i, rid in enumerate(ids.tolist()):
            base, placed = int(h0[r_i]), False
            for k in range(8):
                pos = (base + k) & mask
                kv = int(self._keys[pos])  # type: ignore[index]
                if kv == -1 or kv == rid:
                    if kv == -1:
                        if self._next >= self.cap:
                            break
                        sl = self._next
                        self._next += 1
                        self._keys[pos], self._slots[pos] = rid, sl  # type: ignore[index]
                    else:
                        sl = int(self._slots[pos])  # type: ignore[index]
                    self._slab[sl] = rows_raw[r_i]  # type: ignore[index]
                    placed = True
                    break
            if not placed:
                if int(self._keys[base]) != -1:  # type: ignore[index]
                    sl = int(self._slots[base])  # type: ignore[index]
                elif self._next < self.cap:
                    sl = self._next
                    self._next += 1
                else:
                    continue
                self._keys[base], self._slots[base], self._slab[sl] = rid, sl, rows_raw[r_i]  # type: ignore[index]


def _gather_ple_rows_raw(table: PleTableMmap, row_ids: Any, out_dtype: Any) -> Any:
    ids = _norm_row_ids(row_ids, table.num_rows)
    if ids.size == 0:
        return np.zeros((0, table.head_dim), dtype=out_dtype)
    with table._lru_lock:
        out, miss = table._row_slab.get_many(ids)
    if not miss.any():
        return out
    miss_idx = np.flatnonzero(miss)
    uniq, inv = (np.unique(ids[miss_idx], return_inverse=True) if miss_idx.size > 1 else (ids[miss_idx], None))
    fetched = np.zeros((uniq.size, table.head_dim), out_dtype)
    shard_of = np.searchsorted(np.asarray(table._bounds), uniq, side="right") - 1
    remote_sel: Dict[int, Any] = {}
    remote_local: Dict[int, Any] = {}
    for s in (int(x) for x in np.unique(shard_of)):
        sel = np.where(shard_of == s)[0]
        local = uniq[sel] - table._bounds[s]
        if table._local_shards[s]:
            fetched[sel] = np.asarray(table._rows_view(s)[local], out_dtype)
        else:
            remote_sel[s], remote_local[s] = sel, local
    if remote_local:
        for s, rows in table._remote_rows_batch(remote_local).items():
            fetched[remote_sel[s]] = rows
    with table._lru_lock:
        table._row_slab.put_many(uniq, fetched)
    out[miss_idx] = fetched if inv is None else fetched[inv]
    return out


def gather_ple_rows_u8(table: PleTableMmap, row_ids: Any) -> Any:
    """Gather uint8 E4M3 PLE rows via ``PleRowSlab`` + lazy local/remote fill."""
    return _gather_ple_rows_raw(table, row_ids, np.uint8)


def gather_ple_rows_u16(table: PleTableMmap, row_ids: Any) -> Any:
    """Gather uint16 BF16 PLE rows via ``PleRowSlab`` + lazy local/remote fill."""
    return _gather_ple_rows_raw(table, row_ids, np.dtype("<u2"))


class PleTableMmap(_PleTableBase):
    """Lazy host-mmap PLE n-gram table (supports F8_E4M3 and BF16)."""

    placement: str = PLE_PLACEMENT_CPU

    def __init__(
        self, model_dir: str, shard_refs: Dict[int, stio.TensorRef],
        scale_ref: Optional[stio.TensorRef] = None, *, ple_dtype: Optional[str] = None,
    ) -> None:
        if not shard_refs:
            raise PleWeightError("PLE shard_refs is empty")
        self.model_dir, self._refs = model_dir, dict(sorted(shard_refs.items()))
        self.split_parts = len(self._refs)
        self._rows = [int(ref.shape[0]) for ref in self._refs.values()]
        self.head_dim, self._bounds, self.num_rows, self.scale, self.ple_dtype = _ple_shard_meta(
            model_dir, self._refs, scale_ref, ple_dtype=ple_dtype
        )
        self.elem_bytes = 2 if self.ple_dtype == "BF16" else 1
        self.scale_name = scale_ref.name if scale_ref is not None else None
        self._e4m3_lut = None
        self._local_shards = {s: os.path.isfile(os.path.join(model_dir, r.shard)) for s, r in self._refs.items()}
        self._maps: Dict[int, Any] = {}
        self._row_lru: OrderedDict[Tuple[int, int], bytes] = OrderedDict()
        self._lru_lock, self._row_lru_cap = threading.Lock(), 1_048_576
        self._row_slab = PleRowSlab(self.head_dim, self._row_lru_cap, elem_bytes=self.elem_bytes)

    @property
    def shard_names(self) -> Dict[int, str]:
        return {s: r.name for s, r in self._refs.items()}

    def mapped_shards(self) -> Tuple[int, ...]:
        return tuple(sorted(self._maps))

    def close(self) -> None:
        self._row_slab.close()

    def _rows_view(self, shard: int) -> Any:
        ref = self._refs[shard]
        if shard not in self._maps:
            self._maps[shard] = np.memmap(
                os.path.join(self.model_dir, ref.shard), dtype=np.uint8, mode="r", offset=ref.data_base
            )
        raw = self._maps[shard][ref.data_begin : ref.data_end]
        return raw.reshape(ref.shape) if self.elem_bytes == 1 else raw.view(np.dtype("<u2")).reshape(ref.shape)

    def shard_of_row(self, row: int) -> Tuple[int, int]:
        if not 0 <= row < self.num_rows:
            raise ValueError(f"PLE row {row} out of range [0, {self.num_rows})")
        s = int(np.searchsorted(self._bounds, row, side="right")) - 1
        return s, row - self._bounds[s]

    def _remote_rows_batch(self, shard_rows: Dict[int, Any]) -> Dict[int, Any]:
        from rtp_llm.tpu.worker.weights import remote_cache as rcache

        hd, row_bytes = self.head_dim, self.head_dim * self.elem_bytes
        out_dt = np.uint8 if self.elem_bytes == 1 else np.dtype("<u2")
        resolved: Dict[Tuple[int, int], bytes] = {}
        missing: Dict[int, set] = {}
        with self._lru_lock:
            for s, local in shard_rows.items():
                for r in local.tolist():
                    k = (s, int(r))
                    hit = self._row_lru.get(k)
                    if hit is None:
                        missing.setdefault(s, set()).add(k[1])
                    else:
                        self._row_lru.move_to_end(k)
                        resolved[k] = hit
        if missing:
            spans: Dict[str, List[Tuple[int, int]]] = {}
            meta: Dict[str, List[Tuple[int, int, List[int]]]] = {}
            for s, miss in missing.items():
                ref = self._refs[s]
                runs: List[Tuple[int, int, List[int]]] = []
                for r in sorted(miss):
                    if runs and (r - runs[-1][1] - 1) * row_bytes <= 65536 and (r - runs[-1][0] + 1) * row_bytes <= 4 * 1024**2:
                        runs[-1] = (runs[-1][0], r, runs[-1][2] + [r])
                    else:
                        runs.append((r, r, [r]))
                spans.setdefault(ref.shard, []).extend((ref.abs_start + a * row_bytes, (b - a + 1) * row_bytes) for a, b, _ in runs)
                meta.setdefault(ref.shard, []).extend((s, a, items) for a, _, items in runs)
            raw_by = rcache.read_remote_batch(self.model_dir, spans, allow_lru=False, error=PleWeightError)
            with self._lru_lock:
                for sn, bufs in raw_by.items():
                    for (s, a, items), buf in zip(meta[sn], bufs):
                        for r in items:
                            k, v = (s, r), buf[(r - a) * row_bytes : (r - a + 1) * row_bytes]
                            self._row_lru[k] = v
                            self._row_lru.move_to_end(k)
                            resolved[k] = v
                while len(self._row_lru) > self._row_lru_cap:
                    self._row_lru.popitem(last=False)
        return {
            s: (
                np.zeros((0, hd), out_dt)
                if local.size == 0
                else np.frombuffer(b"".join(resolved[(s, int(r))] for r in local.tolist()), out_dt).reshape(local.size, hd).copy()
            )
            for s, local in shard_rows.items()
        }

    def raw_rows_u8(self, row_ids: Sequence[int]) -> Any:
        if self.ple_dtype != "F8_E4M3":
            raise PleWeightError(f"raw_rows_u8 requires F8_E4M3 PLE, got {self.ple_dtype!r}")
        return gather_ple_rows_u8(self, row_ids)

    def raw_rows_u16(self, row_ids: Sequence[int]) -> Any:
        if self.ple_dtype != "BF16":
            raise PleWeightError(f"raw_rows_u16 requires BF16 PLE, got {self.ple_dtype!r}")
        return gather_ple_rows_u16(self, row_ids)

    def materialize(self) -> Any:
        if self.ple_dtype == "BF16":
            from rtp_llm.tpu.worker.runtime import bf16_wire

            return np.concatenate(
                [bf16_wire.bf16_u16_to_f32(np.asarray(self._rows_view(s))) for s in sorted(self._refs)], axis=0
            ).astype(np.float32)
        lut = self._lut()
        return np.concatenate([lut[np.asarray(self._rows_view(s))] for s in sorted(self._refs)], axis=0).astype(np.float32)


def ple_table_from_refs(
    model_dir: str, refs: Mapping[str, Any], cfg_or_parts: Any, layer_idx: int,
    *, layer_prefix: str = _DEFAULT_LAYER_PREFIX, ple_dtype: Optional[str] = None,
) -> PleTableMmap:
    shard_refs, scale_ref = extract_ple_refs(refs, cfg_or_parts, layer_idx, layer_prefix=layer_prefix, ple_dtype=ple_dtype)
    return PleTableMmap(model_dir, shard_refs, scale_ref, ple_dtype=_cfg_ple_dtype(cfg_or_parts, ple_dtype))
