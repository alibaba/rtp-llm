# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next device pools, pool store, MRoPE slot state, and multi-host row helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import bf16_wire, kv_pools, pd_wire, runner_base, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .batch_types import _dev_kind, _np
from .config import Qwen38FlashNextConfig, TAG_GDN_STATE, TAG_INDEXER_K, TAG_PLE_CONV, TAG_QSA_KV


class SegmentStoreError(ValueError):
    """Pool adoption or slot snapshot/restore contract error."""


def _is_fake_devices(devices: Sequence[Any]) -> bool:
    return bool(devices) and _dev_kind(devices[0]) == "FAKE_CPU"


def _local_devices_for(jax_mod: Any, devices: Sequence[Any]) -> Tuple[Any, ...]:
    if not devices or jax_mod is None or _is_fake_devices(devices):
        return tuple(devices)
    ldevs = list(jax_mod.local_devices())
    if not ldevs:
        return tuple(devices)
    local_ids = {spmd_mesh.device_id(d, i) for i, d in enumerate(ldevs)}
    matched = [d for i, d in enumerate(devices) if (d in ldevs or spmd_mesh.device_id(d, i) in local_ids)]
    return tuple(matched) if matched else tuple(ldevs)


def _read_slot_row_host(arr: Any, slot: int) -> Any:
    np = _np()
    s = int(slot)
    if type(arr) is np.ndarray:
        return np.array(arr[s], copy=True)
    import jax

    row = arr[s]
    if spmd_mesh.is_fully_addressable(row):
        return np.array(np.asarray(jax.device_get(row)), copy=True)
    return np.array(spmd_mesh.to_host_np(jax, row), copy=True)


def _write_slot_row_host(
    arr: Any, slot: int, row_np: Any, *, put: Any = None, dev: Any = None,
) -> Any:
    np = _np()
    s, host_np = int(slot), np.asarray(row_np)
    if type(arr) is np.ndarray:
        out = np.array(arr, copy=True)
        out[s] = host_np.astype(out.dtype, copy=False)
        return out
    import jax
    import jax.numpy as jnp

    single_dev = sbind.arr_single_device(arr)
    is_multi = (single_dev is None and pd_wire.arr_sharding(arr) is not None) or not spmd_mesh.is_fully_addressable(arr)
    if arr.dtype == jnp.bfloat16 and str(host_np.dtype) != "bfloat16":
        u16 = np.ascontiguousarray(bf16_wire.f32_to_bf16_u16(np.asarray(host_np, dtype=np.float32)), dtype=np.uint16)
        if is_multi:
            upd = jax.lax.bitcast_convert_type(spmd_mesh.put_replicated_for_array(jax, arr, u16), jnp.bfloat16)
        else:
            upd = jax.lax.bitcast_convert_type(jnp.asarray(u16, jnp.uint16), jnp.bfloat16)
            tgt = single_dev if single_dev is not None else dev
            if tgt is not None and put is not None:
                upd = put(upd, spmd_mesh.ensure_local_device(jax, tgt))
    else:
        dt_str = str(arr.dtype)
        try:
            cast_np = np.ascontiguousarray(host_np, dtype=np.dtype(dt_str))
        except TypeError:
            cast_np = np.ascontiguousarray(host_np, dtype=np.float32)
        if is_multi:
            upd = spmd_mesh.put_replicated_for_array(jax, arr, cast_np).astype(arr.dtype)
        else:
            upd = jnp.asarray(cast_np, arr.dtype)
            tgt = single_dev if single_dev is not None else dev
            if tgt is not None and put is not None:
                upd = put(upd, spmd_mesh.ensure_local_device(jax, tgt))
    return arr.at[s].set(upd)


@dataclass(frozen=True)
class Qwen38PoolSpec(kv_pools.PoolSpec):
    pass


def qwen38_pool_specs(
    cfg: Qwen38FlashNextConfig, *, state_slots: int, ple_conv_slots: int,
    kv_num_blocks: int, page_tokens: int, qsa_fp8_kv: Any = False,
) -> Tuple[Qwen38PoolSpec, ...]:
    if (
        any(type(v) is not int or v < 1 for v in (state_slots, ple_conv_slots, kv_num_blocks, page_tokens))
        or page_tokens % cfg.indexer_compress_ratio
        or cfg.indexer_block_topk > kv_num_blocks * (page_tokens // cfg.indexer_compress_ratio)
    ):
        raise ValueError(f"invalid pool dims / page_tokens={page_tokens}")
    pb = page_tokens // cfg.indexer_compress_ratio
    kv_sh = (kv_num_blocks, page_tokens, cfg.num_key_value_heads, cfg.head_dim)
    kv_dtype = "fp8_e4m3fn" if bool(qsa_fp8_kv) else "bf16"
    gdn_s = [
        s for l in cfg.gdn_layers for s in (
            Qwen38PoolSpec(TAG_GDN_STATE, int(l), "recurrent", (state_slots, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim)),
            Qwen38PoolSpec(TAG_GDN_STATE, int(l), "conv", (state_slots, cfg.gdn_conv_dim, cfg.linear_conv_kernel_dim - 1)),
        )
    ]
    ple_s = [
        Qwen38PoolSpec(TAG_PLE_CONV, int(l), "ple_conv", (ple_conv_slots, cfg.hc_dim, cfg.ple_conv_state_len))
        for l in cfg.ple_layers
    ]
    full_s = [
        s for l in cfg.full_attn_layers for s in (
            Qwen38PoolSpec(TAG_QSA_KV, int(l), "k", kv_sh, dtype=kv_dtype),
            Qwen38PoolSpec(TAG_QSA_KV, int(l), "v", kv_sh, dtype=kv_dtype),
            Qwen38PoolSpec(TAG_INDEXER_K, int(l), "block", (kv_num_blocks, pb, cfg.indexer_head_dim), dtype="bf16"),
        )
    ]
    return tuple(gdn_s + ple_s + full_s)


class Qwen38DevicePools:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, *, state_slots: int, ple_conv_slots: int,
        kv_num_blocks: int, page_tokens: int, device: Any = None, devices: Optional[Sequence[Any]] = None,
        qsa_fp8_kv: Any = False,
    ) -> None:
        jax = runner_base.require_worker_jax("Qwen38Runner", "device pools")
        import jax.numpy as jnp

        self.cfg, self.device = cfg, device
        all_devs = list(devices) if devices else ([device] if device is not None else [])
        devs = list(_local_devices_for(jax, all_devs)) if all_devs else []
        if not devs and device is not None:
            devs = [device]
        self.devices, self.local_devices = tuple(all_devs), tuple(devs)
        self.specs = qwen38_pool_specs(
            cfg, state_slots=state_slots, ple_conv_slots=ple_conv_slots,
            kv_num_blocks=kv_num_blocks, page_tokens=page_tokens, qsa_fp8_kv=qsa_fp8_kv,
        )
        self.state_slots, self.ple_conv_slots = int(state_slots), int(ple_conv_slots)
        self.kv_num_blocks, self.page_tokens = int(kv_num_blocks), int(page_tokens)
        self._recurrent: Dict[int, Any] = {}
        self._conv: Dict[int, Any] = {}
        self._kv: Dict[int, Tuple[Any, Any]] = {}
        self._indexer: Dict[int, Any] = {}
        self._ple_conv: Dict[int, Any] = {}
        dt_map = {"f32": jnp.float32, "bf16": jnp.bfloat16, "u8": jnp.uint8, "fp8_e4m3fn": jnp.float8_e4m3fn}
        zc: Dict[Any, Any] = {}
        by_k = {"recurrent": self._recurrent, "conv": self._conv, "block": self._indexer, "ple_conv": self._ple_conv}
        for sp in self.specs:
            dt = dt_map[sp.dtype]
            td = devs[int(sp.layer) % len(devs)] if devs else None
            if td is not None:
                arr = zc.setdefault((sp.shape, sp.dtype, id(td)), jax.jit(lambda sh=sp.shape, d=dt: jnp.zeros(sh, d), device=td))()
            else:
                arr = jnp.zeros(sp.shape, dt)
            if sp.kind in ("k", "v"):
                p = list(self._kv.get(int(sp.layer)) or (None, None))
                p[0 if sp.kind == "k" else 1] = arr
                self._kv[int(sp.layer)] = (p[0], p[1])
            else:
                by_k[sp.kind][int(sp.layer)] = arr

    def _row(self, t: Dict[int, Any], l: int, w: str) -> Any:
        if int(l) not in t:
            raise ValueError(f"layer {l} missing {w}")
        return t[int(l)]

    def _rep(self, t: Dict[int, Any], l: int, u: Any, w: str) -> None:
        if tuple(u.shape) != tuple(self._row(t, l, w).shape):
            raise ValueError(f"replace {w}[{l}] shape mismatch")
        t[int(l)] = u

    def recurrent(self, l: int) -> Any: return self._row(self._recurrent, l, "gdn_state recurrent")
    def conv(self, l: int) -> Any: return self._row(self._conv, l, "gdn_state conv")
    def kv(self, l: int) -> Tuple[Any, Any]: return self._row(self._kv, l, "qsa_kv")
    def indexer(self, l: int) -> Any: return self._row(self._indexer, l, "indexer_k")
    def ple_conv(self, l: int) -> Any: return self._row(self._ple_conv, l, "ple_conv")
    def replace_recurrent(self, l: int, u: Any) -> None: self._rep(self._recurrent, l, u, "gdn_state recurrent")
    def replace_conv(self, l: int, u: Any) -> None: self._rep(self._conv, l, u, "gdn_state conv")
    def replace_ple_conv(self, l: int, u: Any) -> None: self._rep(self._ple_conv, l, u, "ple_conv")
    def replace_indexer(self, l: int, u: Any) -> None: self._rep(self._indexer, l, u, "indexer_k")

    def replace_kv(self, l: int, k: Any, v: Any) -> None:
        cur = self.kv(l)
        if tuple(k.shape) != tuple(cur[0].shape) or tuple(v.shape) != tuple(cur[1].shape):
            raise ValueError(f"replace qsa_kv[{l}] shape mismatch")
        self._kv[int(l)] = (k, v)

    def zero_gdn_slots(self, slots: Iterable[int]) -> None:
        for sl in slots:
            if type(sl) is not int or not 0 <= sl < self.state_slots:
                raise ValueError(f"slot {sl!r} out of range")
            for tbl in (self._recurrent, self._conv):
                for l in tbl:
                    tbl[l] = tbl[l].at[sl].set(0)

    def summary(self) -> Dict[str, Any]:
        bp: Dict[str, List[Qwen38PoolSpec]] = {}
        for sp in self.specs:
            bp.setdefault(sp.pool, []).append(sp)
        sh = lambda d, p=False: (list(d[next(iter(d))][0].shape) if p else list(d[next(iter(d))].shape)) if d else None
        return {
            "ready": True, "device": _dev_kind(self.device), "arrays": len(self.specs), "dtype": "f32",
            "gdn_state": {"layers": len(self._recurrent), "slots": self.state_slots, "recurrent_shape": sh(self._recurrent), "conv_shape": sh(self._conv), "bytes": sum(s.nbytes for s in bp.get(TAG_GDN_STATE, []))},
            "qsa_kv": {"layers": len(self._kv), "num_blocks": self.kv_num_blocks, "page_tokens": self.page_tokens, "kv_shape": sh(self._kv, True), "bytes": sum(s.nbytes for s in bp.get(TAG_QSA_KV, []))},
            "indexer_k": {"layers": len(self._indexer), "block_shape": sh(self._indexer), "bytes": sum(s.nbytes for s in bp.get(TAG_INDEXER_K, []))},
            "ple_conv": {"layers": len(self._ple_conv), "slots": self.ple_conv_slots, "shape": sh(self._ple_conv), "bytes": sum(s.nbytes for s in bp.get(TAG_PLE_CONV, []))},
        }


def attach_device_section(runner: Any) -> Tuple[Any, ...]:
    from rtp_llm.tpu.worker.runtime import distributed as _dist

    cfg = runner.config
    _dist.ensure_jax_distributed_initialized(cfg if type(cfg) is dict else None)
    jax = runner_base.require_worker_jax("Qwen38Runner", "device pools")
    di = int((cfg or {}).get("device_index", 0) or 0)
    devs = spmd_mesh.order_tpu_ring_devices(spmd_mesh.select_worker_devices(jax.devices(), cfg), pp_size=1)
    is_fake = _is_fake_devices(devs)
    ldevs = list(devs) if is_fake else (list(jax.local_devices()) or list(devs))
    pcount = 1 if is_fake else int(jax.process_count())
    if pcount > 1:
        if not 0 <= di < len(ldevs):
            raise ValueError(f"device_index {di} out of range for local devices ({len(ldevs)})")
        runner.device = ldevs[di]
    else:
        if not 0 <= di < len(devs):
            raise ValueError(f"device_index {di} out of range ({len(devs)})")
        runner.device = devs[di]
    runner.device_index, runner.devices = di, tuple(devs)
    fp8_kv = bool(runner.features.fp8_kv) if runner.features is not None else False
    runner.pools = Qwen38DevicePools(
        runner.qwen38_config, state_slots=runner.state_slots, ple_conv_slots=runner.ple_conv_slots,
        kv_num_blocks=runner.kv_num_blocks, page_tokens=runner.kv_page_tokens,
        device=runner.device, devices=devs, qsa_fp8_kv=fp8_kv,
    )
    return runner.devices


def adopt_device_pools(
    pools: Any, cfg: Qwen38FlashNextConfig, put: Any, device_of: Callable[[int], Any], *, jax_mod: Any = None,
) -> Dict[Tuple[str, int], Any]:
    raw: Dict[Tuple[str, int], Any] = {}
    for l in cfg.gdn_layers:
        raw[("gdn_recurrent", int(l))] = pools.recurrent(int(l))
        raw[("gdn_conv", int(l))] = pools.conv(int(l))
    for l in cfg.ple_layers:
        raw[("ple_conv", int(l))] = pools.ple_conv(int(l))
    for l in cfg.full_attn_layers:
        k_a, v_a = pools.kv(int(l))
        raw[("qsa_k", int(l))] = k_a
        raw[("qsa_v", int(l))] = v_a
        raw[("indexer", int(l))] = pools.indexer(int(l))
    if jax_mod is None and put is not None:
        import jax as jax_mod
    out: Dict[Tuple[str, int], Any] = {}
    for key, arr in raw.items():
        dev = device_of(key[1])
        if dev is None or put is None or not spmd_mesh.is_fully_addressable(arr):
            out[key] = arr
            continue
        ldev = spmd_mesh.ensure_local_device(jax_mod, dev)
        out[key] = arr if sbind.arr_single_device(arr) == ldev else put(arr, ldev)
    return out


def sync_device_pools(pools: Any, store: "Qwen38PoolStore") -> None:
    for tbl, fn in (
        (store.gdn_recurrent, pools.replace_recurrent), (store.gdn_conv, pools.replace_conv),
        (store.ple_conv, pools.replace_ple_conv), (store.indexer, pools.replace_indexer),
    ):
        for l, a in tbl.items():
            fn(int(l), a)
    for l in store.qsa_k:
        pools.replace_kv(int(l), store.qsa_k[l], store.qsa_v[l])


def zero_marked_slot_rows(store: Any, batch: Any, slots: Sequence[int], marked: Any) -> None:
    if not marked:
        return
    mset = {int(x) for x in marked}
    for s in range(len(batch.seq_lens)):
        if int(slots[s]) in mset:
            store.zero_slot(int(slots[s]))


class Qwen38PoolStore:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, xp: Any, *, state_slots: int, ple_slots: int,
        kv_num_blocks: int, page_tokens: int, arrays: Optional[Dict[Tuple[str, int], Any]],
        put: Any, device_of: Callable[[int], Any], qsa_fp8_kv: Any = False, jax_mod: Any = None,
    ) -> None:
        np = _np()
        self.cfg, self.xp, self.put = cfg, xp, put
        self.state_slots, self.ple_conv_slots = int(state_slots), int(ple_slots)
        self.qsa_fp8_kv = bool(qsa_fp8_kv)
        self.open_blk_pos0 = np.zeros((int(state_slots), 3), dtype=np.int32)
        self.mrope_delta = np.zeros((int(state_slots),), dtype=np.int32)
        self.has_mrope_delta = np.zeros((int(state_slots),), dtype=bool)
        if jax_mod is None and put is not None:
            import jax as jax_mod
        kv_dt = xp.float8_e4m3fn if (xp is not np and self.qsa_fp8_kv) else xp.float32

        def _ad(key: Tuple[str, int], sh: Tuple[int, ...], dt: Any = None) -> Any:
            if arrays is not None and key in arrays:
                if tuple(np.shape(arrays[key])) != tuple(sh):
                    raise SegmentStoreError(f"pool {key} shape mismatch")
                return arrays[key]
            arr = xp.zeros(sh, xp.float32 if dt is None else dt)
            dev = device_of(key[1])
            if dev is None or put is None:
                return arr
            return put(arr, spmd_mesh.ensure_local_device(jax_mod, dev))

        km = {"recurrent": "gdn_recurrent", "conv": "gdn_conv", "ple_conv": "ple_conv", "k": "qsa_k", "v": "qsa_v", "block": "indexer"}
        tbls: Dict[str, Dict[int, Any]] = {v: {} for v in km.values()}
        for sp in qwen38_pool_specs(
            cfg, state_slots=int(state_slots), ple_conv_slots=int(ple_slots),
            kv_num_blocks=int(kv_num_blocks), page_tokens=int(page_tokens), qsa_fp8_kv=self.qsa_fp8_kv,
        ):
            dt = kv_dt if sp.kind in ("k", "v") else xp.float32
            tbls[km[sp.kind]][int(sp.layer)] = _ad((km[sp.kind], int(sp.layer)), sp.shape, dt)
        self.gdn_recurrent, self.gdn_conv, self.ple_conv = tbls["gdn_recurrent"], tbls["gdn_conv"], tbls["ple_conv"]
        self.qsa_k, self.qsa_v, self.indexer = tbls["qsa_k"], tbls["qsa_v"], tbls["indexer"]
        self.ring = {int(l): _ad(("ring", int(l)), (int(state_slots), cfg.indexer_compress_ratio, cfg.indexer_head_dim)) for l in cfg.full_attn_layers}
        self._by_kind = {**tbls, "ring": self.ring}

    def zero_slot(self, slot: int) -> None:
        np = _np()
        s = int(slot)
        for tbl in (self.gdn_recurrent, self.gdn_conv, self.ple_conv, self.ring):
            for l in tbl:
                if type(tbl[l]) is np.ndarray:
                    tbl[l][s] = 0
                else:
                    tbl[l] = tbl[l].at[s].set(0)
        if 0 <= s < self.state_slots:
            self.open_blk_pos0[s] = 0
            self.mrope_delta[s] = 0
            self.has_mrope_delta[s] = False

    def resolve_seq_rope_positions(self, batch: Any, seq_idx: int, slot: int) -> Tuple[Any, Any]:
        """Resolve ``(3, q)`` MRoPE coords and pre-step ``(3,)`` open-block start coords."""
        np = _np()
        lo, hi = int(batch.cu_q[seq_idx]), int(batch.cu_q[seq_idx + 1])
        q_len, prev, s = hi - lo, int(batch.seq_lens[seq_idx]), int(slot)
        b_rope = batch.rope_positions
        if b_rope is not None:
            rp_s = np.asarray([row[lo:hi] for row in b_rope], dtype=np.int32)
        elif 0 <= s < self.state_slots and bool(self.has_mrope_delta[s]) and prev > 0:
            causal = np.arange(prev, prev + q_len, dtype=np.int32) + np.int32(self.mrope_delta[s])
            rp_s = np.broadcast_to(causal[None, :], (3, q_len)).copy()
        else:
            pos_s = np.asarray(batch.positions[lo:hi], dtype=np.int32) if batch.positions else np.arange(prev, prev + q_len, dtype=np.int32)
            rp_s = np.broadcast_to(pos_s[None, :], (3, q_len)).copy()
        if prev == 0 and q_len > 0:
            open_pos0 = rp_s[:, 0].copy()
        elif 0 <= s < self.state_slots:
            open_pos0 = self.open_blk_pos0[s].copy()
        else:
            open_pos0 = np.zeros((3,), dtype=np.int32)
        return rp_s, open_pos0

    def advance_seq_rope_state(
        self, batch: Any, seq_idx: int, slot: int, rp_s: Any, *, compress_ratio: int,
    ) -> None:
        """Commit open-block 3D start coord and MRoPE delta after a sequence step."""
        np = _np()
        s = int(slot)
        if not (0 <= s < self.state_slots):
            return
        q_len = int(rp_s.shape[1]) if rp_s.ndim == 2 else 0
        if q_len <= 0:
            return
        prev, c = int(batch.seq_lens[seq_idx]), int(compress_ratio)
        now = prev + q_len
        b1 = now // c
        if (now % c) != 0 and (b1 * c) >= prev:
            self.open_blk_pos0[s] = rp_s[:, b1 * c - prev]
        if batch.rope_positions is not None:
            delta = int(np.max(rp_s[:, -1])) + 1 - now
            differs_3d = not (np.array_equal(rp_s[0], rp_s[1]) and np.array_equal(rp_s[0], rp_s[2]))
            if delta != 0 or differs_3d or bool(self.has_mrope_delta[s]):
                self.mrope_delta[s] = np.int32(delta)
                self.has_mrope_delta[s] = True

    def snapshot_slot(self, slot: int) -> Dict[str, Any]:
        """Snapshot per-request recurrent and boundary metadata for ``slot`` onto host."""
        np = _np()
        s = int(slot)
        if not (0 <= s < self.state_slots):
            raise SegmentStoreError(f"snapshot_slot out of range: slot={s}, state_slots={self.state_slots}")
        return {
            "gdn_conv": {int(l): _read_slot_row_host(arr, s) for l, arr in self.gdn_conv.items()},
            "gdn_recurrent": {int(l): _read_slot_row_host(arr, s) for l, arr in self.gdn_recurrent.items()},
            "ple_conv": {int(l): _read_slot_row_host(arr, s) for l, arr in self.ple_conv.items()},
            "qsa_ring": {int(l): _read_slot_row_host(arr, s) for l, arr in self.ring.items()},
            "open_blk_pos0": np.array(self.open_blk_pos0[s], dtype=np.int32, copy=True),
            "mrope_delta": int(self.mrope_delta[s]),
            "has_mrope_delta": bool(self.has_mrope_delta[s]),
        }

    def restore_slot(
        self, slot: int, snap: Dict[str, Any], *, device_of: Optional[Callable[[int], Any]] = None,
    ) -> None:
        """Restore a host ``snapshot_slot`` dict back into device/store buffers for ``slot``."""
        np = _np()
        s = int(slot)
        if not (0 <= s < self.state_slots):
            raise SegmentStoreError(f"restore_slot out of range: slot={s}, state_slots={self.state_slots}")
        for tbl, key in (
            (self.gdn_conv, "gdn_conv"),
            (self.gdn_recurrent, "gdn_recurrent"),
            (self.ple_conv, "ple_conv"),
            (self.ring, "qsa_ring"),
        ):
            for lyr, row_np in (snap.get(key) or {}).items():
                li = int(lyr)
                if li in tbl:
                    dev = device_of(li) if device_of is not None else None
                    tbl[li] = _write_slot_row_host(tbl[li], s, row_np, put=self.put, dev=dev)
        if "open_blk_pos0" in snap:
            self.open_blk_pos0[s] = np.asarray(snap["open_blk_pos0"], dtype=np.int32).reshape(3)
        self.mrope_delta[s] = np.int32(int(snap.get("mrope_delta", 0)))
        self.has_mrope_delta[s] = bool(snap.get("has_mrope_delta", False))


SegmentStore = Qwen38PoolStore

__all__ = [
    "Qwen38DevicePools", "Qwen38PoolSpec", "Qwen38PoolStore", "SegmentStore",
    "SegmentStoreError", "_local_devices_for", "adopt_device_pools",
    "attach_device_section", "qwen38_pool_specs", "sync_device_pools",
    "zero_marked_slot_rows",
]
