# -*- coding: utf-8 -*-
"""128-lane packed HBM PLE streaming (F8_E4M3 & BF16) and sharded on-device PLE lookup."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd
from rtp_llm.tpu.worker.weights import safetensors_io as stio
from rtp_llm.tpu.worker.weights.ple_mmap import (
    PLE_PLACEMENT_AUTO,
    PLE_PLACEMENT_CPU,
    PLE_PLACEMENT_TPU,
    PleRowSlab,
    PleTableMmap,
    PleWeightError,
    _DEFAULT_LAYER_PREFIX,
    _PleTableBase,
    _cfg_ple_dtype,
    _norm_row_ids,
    _ple_shard_meta,
    extract_ple_refs,
    gather_ple_rows_u8,
    gather_ple_rows_u16,
    ple_pack_rows,
    ple_table_from_refs,
    resolve_ple_placement,
)

__all__ = [
    "PLE_PLACEMENT_CPU", "PLE_PLACEMENT_TPU", "PLE_PLACEMENT_AUTO", "PleWeightError",
    "resolve_ple_placement", "ple_pack_rows", "extract_ple_refs", "PleTableDevice", "PleRowSlab",
    "gather_ple_rows_u8", "gather_ple_rows_u16", "PleTableMmap", "ple_table_from_refs",
    "stream_ple_table_to_device", "prepare_ple_tables", "sharded_ple_lookup_body",
]

_MAX_PREFETCH_WORKERS = 6


def _same_devs(a: Sequence[Any], b: Sequence[Any]) -> bool:
    return len(a) == len(b) and _spmd.device_ids(a) == _spmd.device_ids(b)


class PleTableDevice(_PleTableBase):
    """PLE table sharded across TPU HBM devices (supports F8_E4M3 and BF16, single- and multi-host)."""

    placement: str = PLE_PLACEMENT_TPU

    def __init__(
        self, shards: Sequence[Any], devices: Sequence[Any], *, num_rows: int, rows_per_rank: int,
        packed_rows_per_rank: int, pack_rows: int, head_dim: int, scale: float, scale_name: str,
        split_parts: int, real_jax: bool, jax_mod: Any = None, lax_mod: Any = None, jnp_mod: Any = None,
        ple_dtype: str = "F8_E4M3",
    ) -> None:
        self.shards, self.devices = tuple(shards), tuple(devices)
        self.num_rows, self.rows_per_rank = int(num_rows), int(rows_per_rank)
        self.packed_rows_per_rank, self.pack_rows, self.head_dim = int(packed_rows_per_rank), int(pack_rows), int(head_dim)
        self.packed_cols = self.pack_rows * self.head_dim
        self.ple_dtype = str(ple_dtype)
        self.elem_bytes = 2 if self.ple_dtype == "BF16" else 1
        self.scale = 1.0 if self.ple_dtype == "BF16" else float(scale)
        self.scale_name, self.split_parts = str(scale_name), int(split_parts)
        self._real_jax, self._jax, self._lax, self._jnp = bool(real_jax), jax_mod, lax_mod, jnp_mod
        self.per_device_bytes = self.packed_rows_per_rank * self.packed_cols * self.elem_bytes
        self.total_bytes = len(self.shards) * self.per_device_bytes
        self._e4m3_lut = None
        self._gather_fns: Dict[int, Any] = {}
        self._sharded_cache: Dict[Tuple[int, int], Any] = {}

    def close(self) -> None:
        """No-op static teardown matching ``PleTableMmap.close()``."""
        return None

    def mapped_shards(self) -> Tuple[int, ...]:
        return ()

    def matches_devices(self, mesh_devices: Sequence[Any]) -> bool:
        return _same_devs(self.devices, mesh_devices)

    def sharded_for_mesh(self, jax_mod: Any, mesh: Any, sharding: Any) -> Any:
        """Zero-copy wrap local HBM shards into a single ``P(axis)`` cross-host ``jax.Array``."""
        mesh_devs = list(mesh.devices.flat)
        if not self._real_jax or not _same_devs(self.devices, mesh_devs):
            return None
        key = (id(mesh), id(sharding))
        cached = self._sharded_cache.get(key)
        if cached is None:
            addr_devs = list(sharding.addressable_devices)
            if len(addr_devs) == len(self.shards) and all(s is not None for s in self.shards):
                local_shards = list(self.shards)
            else:
                by_id: Dict[int, Any] = {}
                for idx_d, (d, sh) in enumerate(zip(self.devices, self.shards)):
                    if sh is not None:
                        by_id[_spmd.device_id(d, idx_d)] = sh
                local_shards = [by_id[_spmd.device_id(d, idx_a)] for idx_a, d in enumerate(addr_devs)]
            full_shape = (len(self.devices), self.packed_rows_per_rank, self.packed_cols)
            cached = self._sharded_cache[key] = jax_mod.make_array_from_single_device_arrays(
                full_shape, sharding, local_shards
            )
        return cached

    def _gather_rank_raw(self, rank: int, rel_rows: Any) -> Any:
        outer = (rel_rows // self.pack_rows).astype(np.int32)
        inner = (rel_rows % self.pack_rows).astype(np.int32)
        shard = self.shards[rank]
        if shard is None:
            raise PleWeightError(f"PLE rank {rank} shard is non-local on this process (use sharded_for_mesh)")
        is_bf16 = self.ple_dtype == "BF16"
        np_dt = np.dtype("<u2") if is_bf16 else np.uint8
        if not self._real_jax:
            host = np.asarray(shard, dtype=np_dt)
            tbl = host[0].reshape(self.packed_rows_per_rank, self.pack_rows, self.head_dim)
            return np.ascontiguousarray(tbl[outer, inner], dtype=np_dt)
        fn = self._gather_fns.get(rank)
        if fn is None:
            jnp, lax, pr, hd = self._jnp, self._lax, self.pack_rows, self.head_dim
            bit_dt = jnp.uint16 if is_bf16 else jnp.uint8

            def _gather(sa: Any, oi: Any, ii: Any) -> Any:
                raw = lax.bitcast_convert_type(sa[0], bit_dt)
                return raw[oi].reshape(-1, pr, hd)[jnp.arange(oi.shape[0], dtype=jnp.int32), ii]

            fn = self._gather_fns[rank] = self._jax.jit(_gather)
        dev = _spmd.ensure_local_device(self._jax, self.devices[rank])
        return np.asarray(fn(shard, self._jax.device_put(outer, dev), self._jax.device_put(inner, dev)), dtype=np_dt)

    def _raw_rows(self, row_ids: Sequence[int], out_dtype: Any) -> Any:
        ids = _norm_row_ids(row_ids, self.num_rows)
        if ids.size == 0:
            return np.zeros((0, self.head_dim), dtype=out_dtype)
        ranks, out = ids // self.rows_per_rank, np.empty((ids.size, self.head_dim), dtype=out_dtype)
        rels = ids - ranks * self.rows_per_rank
        for r in range(len(self.shards)):
            pos = np.nonzero(ranks == r)[0]
            if pos.size == 0:
                continue
            if self.shards[r] is None:
                raise PleWeightError(
                    f"PLE rank {r} shard is non-local on this process; "
                    "host row readback across remote ranks is unsupported (use sharded_for_mesh)"
                )
            out[pos] = self._gather_rank_raw(r, rels[pos])
        return out

    def raw_rows_u8(self, row_ids: Sequence[int]) -> Any:
        if self.ple_dtype != "F8_E4M3":
            raise PleWeightError(f"raw_rows_u8 requires F8_E4M3 PLE, got {self.ple_dtype!r}")
        return self._raw_rows(row_ids, np.uint8)

    def raw_rows_u16(self, row_ids: Sequence[int]) -> Any:
        if self.ple_dtype != "BF16":
            raise PleWeightError(f"raw_rows_u16 requires BF16 PLE, got {self.ple_dtype!r}")
        return self._raw_rows(row_ids, np.dtype("<u2"))

    def materialize(self) -> Any:
        return self.dequant_rows(np.arange(self.num_rows, dtype=np.int64))


def _local_rank_mask(jax_mod: Any, devices: Sequence[Any]) -> List[bool]:
    local_devs = list(jax_mod.local_devices())
    dev_ids = _spmd.device_ids(devices)
    local_ids = _spmd.device_ids(local_devs) if local_devs else dev_ids
    local_set = set(local_ids)
    mask = [did in local_set for did in dev_ids]
    return mask if any(mask) else [True] * len(devices)


def stream_ple_table_to_device(
    model_dir: str, refs: Mapping[str, Any], cfg_or_parts: Any, layer_idx: int,
    devices: Sequence[Any], put: Any, *, verify: bool = False,
    max_prefetch_workers: int = _MAX_PREFETCH_WORKERS, layer_prefix: str = _DEFAULT_LAYER_PREFIX,
    ple_dtype: Optional[str] = None, preserve_device_order: bool = False,
) -> PleTableDevice:
    if not devices:
        raise PleWeightError("devices must be non-empty for TPU PLE placement")
    shard_refs, scale_ref = extract_ple_refs(refs, cfg_or_parts, layer_idx, layer_prefix=layer_prefix, ple_dtype=ple_dtype)
    head_dim, bounds, num_rows, scale, resolved_dt = _ple_shard_meta(
        model_dir, shard_refs, scale_ref, ple_dtype=_cfg_ple_dtype(cfg_or_parts, ple_dtype)
    )
    is_bf16 = resolved_dt == "BF16"
    np_raw_dt = np.dtype("<u2") if is_bf16 else np.uint8
    n_dev, pack_rows = len(devices), ple_pack_rows(head_dim)
    packed_cols = pack_rows * head_dim
    packed_per_rank = max(1, (((num_rows + n_dev - 1) // n_dev) + pack_rows - 1) // pack_rows)
    rows_per_rank, real_jax = packed_per_rank * pack_rows, bool(put.is_real_jax)
    if real_jax and not preserve_device_order:
        devices = _spmd.order_tpu_ring_devices(devices, pp_size=1)
    sample_targets = {
        int(rid): None
        for r in range(n_dev)
        for lo, hi in [(r * rows_per_rank, min((r + 1) * rows_per_rank, num_rows))]
        if verify and lo < hi
        for rid in (lo, (lo + hi - 1) // 2, hi - 1)
    }
    captured: List[Tuple[int, Any]] = []
    shard_items, t0 = list(shard_refs.items()), time.monotonic()

    def _read_one(ref: Any) -> Any:
        return np.asarray(stio.read_tensors_batch(model_dir, [ref], bf16_as_u16=is_bf16, allow_lru=False)[ref.name], np_raw_dt)

    def _consume(idx: int, sraw: Any, on_slice: Callable[[int, int, int, Any], None]) -> None:
        lo, hi = bounds[idx], bounds[idx + 1]
        for rid in list(sample_targets):
            if lo <= rid < hi:
                captured.append((rid, np.array(sraw[rid - lo], np_raw_dt, copy=True)))
                sample_targets.pop(rid, None)
        for r in range(lo // rows_per_rank, min(n_dev - 1, (hi - 1) // rows_per_rank) + 1):
            ov0, ov1 = max(lo, r * rows_per_rank), min(hi, (r + 1) * rows_per_rank)
            if ov0 < ov1:
                on_slice(r, ov0, ov1, sraw[ov0 - lo : ov1 - lo])

    if real_jax:
        jax_m, lax_m, jnp_m = put.jax, put.lax, put.jnp
        is_local_rank = _local_rank_mask(jax_m, devices)
        all_local = all(is_local_rank)
        if verify and not all_local:
            verify = False
            sample_targets.clear()
        buf_dt = jnp_m.bfloat16 if is_bf16 else jnp_m.float8_e4m3fn
        rsh: List[Optional[Any]] = [
            jax_m.sharding.SingleDeviceSharding(devices[r]) if is_local_rank[r] else None for r in range(n_dev)
        ]
        bufs: List[Any] = [
            jax_m.jit(lambda pr=packed_per_rank, pc=packed_cols, dt=buf_dt: jnp_m.zeros((1, pr, pc), dt), out_shardings=rsh[r])()
            if is_local_rank[r] else None
            for r in range(n_dev)
        ]
        dus_cache: Dict[int, Any] = {}
        carry: List[Optional[Any]] = [None] * n_dev
        cursor, in_flight = [0] * n_dev, [None] * n_dev

        def _await(r: int) -> None:
            prev = in_flight[r]
            if prev is not None:
                prev[0].block_until_ready()
                in_flight[r] = None

        def _dus_put(r: int, blk: Any, nr: int) -> None:
            fn = dus_cache.get(r)
            if fn is None:
                fn = dus_cache[r] = jax_m.jit(
                    lambda dst, sub_raw, sr: lax_m.dynamic_update_slice(
                        dst, lax_m.bitcast_convert_type(sub_raw, buf_dt), (0, sr, 0)
                    ),
                    donate_argnums=(0,),
                    out_shardings=rsh[r],
                )
            _await(r)
            dev = _spmd.ensure_local_device(jax_m, devices[r])
            sd, od = jax_m.device_put(np.ascontiguousarray(blk), dev), jax_m.device_put(np.int32(cursor[r]), dev)
            bufs[r] = fn(bufs[r], sd, od)
            in_flight[r] = (bufs[r], sd, od)
            cursor[r] += nr

        def _push(r: int, _o0: int, _o1: int, craw: Any) -> None:
            if not is_local_rank[r]:
                return
            if carry[r] is not None:
                craw = np.concatenate([carry[r], craw], axis=0)
                carry[r] = None
            nf = int(craw.shape[0]) // pack_rows
            if nf > 0:
                _dus_put(r, craw[: nf * pack_rows].reshape(1, nf, packed_cols), nf)
                craw = craw[nf * pack_rows :]
            if craw.shape[0] > 0:
                carry[r] = np.array(craw, np_raw_dt, copy=True)

        by_rank: List[List[int]] = [[] for _ in range(n_dev)]
        interleave, needed_indices = n_dev > 1, []
        for idx in range(len(shard_items)):
            lo, hi = bounds[idx], bounds[idx + 1]
            if lo >= hi:
                continue
            r0, r1 = lo // rows_per_rank, min(n_dev - 1, (hi - 1) // rows_per_rank)
            if not all_local and not any(is_local_rank[r] for r in range(r0, r1 + 1)):
                continue
            needed_indices.append(idx)
            if r0 != r1:
                interleave = False
            elif interleave:
                by_rank[r0].append(idx)
        order = (
            [by_rank[r][st] for st in range(max((len(q) for q in by_rank), default=0)) for r in range(n_dev) if st < len(by_rank[r])]
            if interleave else needed_indices
        )
        if order:
            pw = min(max(1, int(max_prefetch_workers)), len(order))
            with ThreadPoolExecutor(max_workers=pw, thread_name_prefix="tpu-ple") as pool:
                it, pending = iter(order), deque()
                try:
                    for _, idx in zip(range(pw), it):
                        pending.append((idx, pool.submit(_read_one, shard_items[idx][1])))
                    while pending:
                        idx, fut = pending.popleft()
                        nxt = next(it, None)
                        if nxt is not None:
                            pending.append((nxt, pool.submit(_read_one, shard_items[nxt][1])))
                        _consume(idx, fut.result(), _push)
                finally:
                    for _, fut in pending:
                        fut.cancel()
        put_tag = "bf16" if is_bf16 else "e4m3"
        for r in range(n_dev):
            if not is_local_rank[r]:
                continue
            rem = carry[r]
            if rem is not None and rem.shape[0] > 0:
                pad = np.zeros((pack_rows - rem.shape[0], head_dim), np_raw_dt)
                _dus_put(r, np.concatenate([rem, pad], axis=0).reshape(1, 1, packed_cols), 1)
                carry[r] = None
            put.put_calls.append(((1, packed_per_rank, packed_cols), put_tag, r))
        for r in range(n_dev):
            _await(r)
        shards_out: Tuple[Any, ...] = tuple(bufs)
    else:
        host_ranks = [np.zeros((rows_per_rank, head_dim), np_raw_dt) for _ in range(n_dev)]
        for idx, (_s, ref) in enumerate(shard_items):
            _consume(
                idx, _read_one(ref),
                lambda r, ov0, ov1, sl: host_ranks[r].__setitem__(slice(ov0 - r * rows_per_rank, ov1 - r * rows_per_rank), sl),
            )
        shards_out = tuple(
            (
                put.put_bf16_bits(np.ascontiguousarray(host_ranks[r]).reshape(1, packed_per_rank, packed_cols), r)
                if is_bf16
                else put.put_e4m3(np.ascontiguousarray(host_ranks[r]).reshape(1, packed_per_rank, packed_cols), r)
            )
            for r in range(n_dev)
        )
    tbl = PleTableDevice(
        shards_out, devices, num_rows=num_rows, rows_per_rank=rows_per_rank, packed_rows_per_rank=packed_per_rank,
        pack_rows=pack_rows, head_dim=head_dim, scale=scale, scale_name=(scale_ref.name if scale_ref is not None else ""),
        split_parts=len(shard_items), real_jax=real_jax, jax_mod=put.jax if real_jax else None,
        lax_mod=put.lax if real_jax else None, jnp_mod=put.jnp if real_jax else None, ple_dtype=resolved_dt,
    )
    if verify and captured:
        row_ids = [r for r, _ in captured]
        got = tbl.raw_rows_u16(row_ids) if is_bf16 else tbl.raw_rows_u8(row_ids)
        for i, (rid, want) in enumerate(captured):
            if not np.array_equal(got[i], want):
                raise PleWeightError(f"layers.{layer_idx}.ple device PLE row {rid} readback mismatch")
    if len(shard_items) >= 16:
        print(
            f"[tpu-ple] done layer={layer_idx} dtype={resolved_dt} total_gib={tbl.total_bytes / 2**30:.2f} "
            f"elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )
    gc.collect()
    return tbl


def prepare_ple_tables(
    model_dir: str, refs: Mapping[str, Any], cfg_or_parts: Any, ple_layers: Sequence[int],
    devices: Sequence[Any], put: Any, *, ple_placement: str = PLE_PLACEMENT_CPU,
    defer_tpu_ple: bool = False, verify: bool = False, layer_prefix: str = _DEFAULT_LAYER_PREFIX,
    ple_dtype: Optional[str] = None, preserve_device_order: bool = False,
) -> Tuple[Dict[int, Any], Optional[Tuple[Any, ...]]]:
    place = resolve_ple_placement({"ple_placement": ple_placement})
    if not ple_layers:
        return {}, None
    if place == PLE_PLACEMENT_TPU and not defer_tpu_ple:
        return (
            {
                int(l): stream_ple_table_to_device(
                    model_dir, refs, cfg_or_parts, int(l), devices, put, verify=verify,
                    layer_prefix=layer_prefix, ple_dtype=ple_dtype, preserve_device_order=preserve_device_order,
                )
                for l in ple_layers
            },
            None,
        )
    tables = {
        int(l): ple_table_from_refs(model_dir, refs, cfg_or_parts, int(l), layer_prefix=layer_prefix, ple_dtype=ple_dtype)
        for l in ple_layers
    }
    pending = (model_dir, refs, cfg_or_parts, put, bool(verify)) if (place == PLE_PLACEMENT_TPU and defer_tpu_ple) else None
    return tables, pending


def sharded_ple_lookup_body(
    jnp: Any, lax: Any, tbl_s: Any, hids_l: Any, scale: float, *, rows_per_rank: int,
    pack_rows: int, head_dim: int, axis_name: str, n_ranks: int, ple_dtype: str = "F8_E4M3",
) -> Any:
    t_loc, n_heads, tbl_loc = int(hids_l.shape[0]), int(hids_l.shape[1]), tbl_s[0]
    flat_ids = lax.all_gather(hids_l, axis_name, axis=0, tiled=True).reshape(-1)
    k_tot = int(flat_ids.shape[0])
    rel = flat_ids - lax.axis_index(axis_name) * jnp.int32(rows_per_rank)
    in_mine = (rel >= jnp.int32(0)) & (rel < jnp.int32(rows_per_rank))
    safe_rel = jnp.where(in_mine, rel, jnp.int32(0))
    outer = jnp.minimum(safe_rel // jnp.int32(pack_rows), jnp.int32(int(tbl_loc.shape[0]) - 1))
    raw_val = (
        tbl_loc[outer]
        if pack_rows == 1
        else tbl_loc[outer].reshape(k_tot, pack_rows, head_dim)[
            jnp.arange(k_tot, dtype=jnp.int32), safe_rel % jnp.int32(pack_rows)
        ]
    )
    if raw_val.dtype == jnp.uint16:
        vals = lax.bitcast_convert_type(raw_val, jnp.bfloat16).astype(jnp.float32)
    elif raw_val.dtype == jnp.bfloat16 or ple_dtype == "BF16":
        vals = raw_val.astype(jnp.float32)
    else:
        vals = raw_val.astype(jnp.float32) * jnp.float32(scale)
    masked = jnp.where(in_mine[:, None], vals, jnp.float32(0.0))
    return lax.psum_scatter(
        masked.reshape(n_ranks * t_loc, n_heads * head_dim), axis_name, scatter_dimension=0, tiled=True
    )
