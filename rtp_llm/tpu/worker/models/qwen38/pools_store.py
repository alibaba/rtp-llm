# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next device pools, pool store, MRoPE slot state, and multi-host row helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import bf16_wire, kv_pools, pd_wire, runner_base, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from . import config as qcfg, pool_sharding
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


_SLOT_READ_JIT_CACHE: Dict[Any, Any] = {}
_SLOT_WRITE_JIT_CACHE: Dict[Any, Any] = {}
_SLOT_ZERO_JIT_CACHE: Dict[Any, Any] = {}
_SLOT_COPY_JIT_CACHE: Dict[Any, Any] = {}


def _slot_sharding_info(arr: Any) -> Tuple[Any, Any, bool]:
    single_dev = sbind.arr_single_device(arr)
    arr_sh = pd_wire.arr_sharding(arr)
    is_multi = (single_dev is None and arr_sh is not None) or not spmd_mesh.is_fully_addressable(arr)
    return arr_sh, single_dev, is_multi


def _slot_idx_on_device(
    jax_mod: Any, arr: Any, slot: int, *, is_multi: bool, single_dev: Any, dev: Any, put: Any,
) -> Any:
    np = _np()
    idx_np = np.int32(int(slot))
    if is_multi:
        return spmd_mesh.put_replicated_for_array(jax_mod, arr, idx_np)
    tgt = single_dev if single_dev is not None else dev
    if tgt is not None and put is not None:
        return put(idx_np, spmd_mesh.ensure_local_device(jax_mod, tgt))
    return spmd_mesh.put_replicated_for_array(jax_mod, arr, idx_np)


def _slice_shard_row_np(jax_mod: Any, sh_data: Any, dev: Any, loc_s: int, cache: Dict[Any, Any]) -> Any:
    np = _np()
    if type(sh_data) is np.ndarray:
        return np.asarray(sh_data[loc_s])
    ck = (tuple(sh_data.shape), str(sh_data.dtype), dev)
    fn = cache[ck] if ck in cache else None
    if fn is None:
        fn = jax_mod.jit(lambda x, i: x[i], device=dev) if dev is not None else jax_mod.jit(lambda x, i: x[i])
        cache[ck] = fn
    idx_d = jax_mod.device_put(np.int32(loc_s), dev) if dev is not None else np.int32(loc_s)
    return np.asarray(jax_mod.device_get(fn(sh_data, idx_d)))


def _read_local_shards_row(jax_mod: Any, arr: Any, s: int, cache: Dict[Any, Any]) -> Tuple[Optional[Any], bool]:
    np = _np()
    seen_tail, out, dim0 = set(), None, int(arr.shape[0])
    for sh in arr.addressable_shards:
        start, stop, step = sh.index[0].indices(dim0)
        if not (start <= s < stop and (s - start) % step == 0):
            continue
        tail = sh.index[1:]
        tail_key = tuple((sl.start, sl.stop, sl.step) if type(sl) is slice else sl for sl in tail)
        if tail_key in seen_tail:
            continue
        seen_tail.add(tail_key)
        piece = _slice_shard_row_np(jax_mod, sh.data, sh.device, (s - start) // step, cache)
        if all(sl == slice(None) for sl in tail):
            return np.array(piece, copy=True), True
        if out is None:
            out = np.zeros(arr.shape[1:], dtype=piece.dtype)
        out[tail] = piece
    return out, False


def _read_slot_row_host(arr: Any, slot: int, *, jit_cache: Optional[Dict[Any, Any]] = None) -> Any:
    np = _np()
    s = int(slot)
    if type(arr) is np.ndarray:
        return np.array(arr[s], copy=True)
    if "addressable_shards" not in dir(arr) or not arr.addressable_shards:
        return np.array(np.asarray(arr[s]), copy=True)
    if s < 0:
        s += int(arr.shape[0])
    import jax

    cache = jit_cache if jit_cache is not None else _SLOT_READ_JIT_CACHE
    is_addr = ("is_fully_addressable" not in dir(arr)) or bool(arr.is_fully_addressable)
    arr_sh = pd_wire.arr_sharding(arr)
    is_repl = arr_sh is not None and spmd_mesh._is_named_sharding(arr_sh) and not any(arr_sh.spec)
    if is_addr or is_repl:
        row, _ = _read_local_shards_row(jax, arr, s, cache)
        if row is not None:
            return row
    if type(arr.addressable_shards[0].data) is np.ndarray:
        return np.array(spmd_mesh.to_host_np(jax, arr[s]), copy=True)
    local_row, _ = _read_local_shards_row(jax, arr, s, cache)
    dt_s = str(arr.dtype)
    if dt_s in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
        import ml_dtypes

        host_dt = np.dtype({"bfloat16": ml_dtypes.bfloat16, "float8_e4m3fn": ml_dtypes.float8_e4m3fn, "float8_e5m2": ml_dtypes.float8_e5m2}[dt_s])
    else:
        host_dt = np.dtype(dt_s)
    if local_row is None:
        local_row = np.zeros(arr.shape[1:], dtype=host_dt)
    local_u8 = np.ascontiguousarray(local_row).view(np.uint8).reshape(-1)
    ldev = jax.local_devices()[0]
    gathered = jax.experimental.multihost_utils.process_allgather(jax.device_put(local_u8, ldev), tiled=False)
    return np.bitwise_or.reduce(np.asarray(gathered), axis=0).view(host_dt).reshape(arr.shape[1:]).copy()


def _write_slot_row_host(
    arr: Any, slot: int, row_np: Any, *, put: Any = None, dev: Any = None,
    jit_cache: Optional[Dict[Any, Any]] = None,
) -> Any:
    np = _np()
    s, host_np = int(slot), np.asarray(row_np)
    if type(arr) is np.ndarray:
        out = np.array(arr, copy=True)
        out[s] = host_np.astype(out.dtype, copy=False)
        return out
    import jax
    import jax.numpy as jnp

    arr_sh, single_dev, is_multi = _slot_sharding_info(arr)
    tgt = single_dev if single_dev is not None else dev
    use_bitcast = bool(arr.dtype == jnp.bfloat16)
    if use_bitcast:
        if str(host_np.dtype) == "bfloat16":
            u16 = np.ascontiguousarray(host_np).view(np.uint16)
        else:
            u16 = np.ascontiguousarray(bf16_wire.f32_to_bf16_u16(np.asarray(host_np, dtype=np.float32)), dtype=np.uint16)
        if is_multi:
            upd = spmd_mesh.put_replicated_for_array(jax, arr, u16)
        else:
            upd = jnp.asarray(u16, jnp.uint16)
            if tgt is not None and put is not None:
                upd = put(upd, spmd_mesh.ensure_local_device(jax, tgt))
    else:
        dt_str = str(arr.dtype)
        try:
            cast_np = np.ascontiguousarray(host_np, dtype=np.dtype(dt_str))
        except TypeError:
            cast_np = np.ascontiguousarray(host_np, dtype=np.float32)
        if is_multi:
            upd = spmd_mesh.put_replicated_for_array(jax, arr, cast_np)
        else:
            upd = jnp.asarray(cast_np, arr.dtype)
            if tgt is not None and put is not None:
                upd = put(upd, spmd_mesh.ensure_local_device(jax, tgt))
    idx_d = _slot_idx_on_device(jax, arr, s, is_multi=is_multi, single_dev=single_dev, dev=dev, put=put)
    cache = jit_cache if jit_cache is not None else _SLOT_WRITE_JIT_CACHE
    key = (tuple(arr.shape), str(arr.dtype), arr_sh, use_bitcast)
    fn = cache[key] if key in cache else None
    if fn is None:
        def _write(a: Any, idx: Any, v: Any) -> Any:
            val = jax.lax.bitcast_convert_type(v, jnp.bfloat16) if use_bitcast else (v.astype(a.dtype) if v.dtype != a.dtype else v)
            return a.at[idx].set(val)

        fn = jax.jit(_write, out_shardings=arr_sh) if arr_sh is not None else jax.jit(_write)
        cache[key] = fn
    return fn(arr, idx_d, upd)


def _zero_slot_row_dev(arr: Any, slot: int, *, jit_cache: Optional[Dict[Any, Any]] = None) -> Any:
    import jax
    import jax.numpy as jnp

    arr_sh, single_dev, is_multi = _slot_sharding_info(arr)
    idx_d = _slot_idx_on_device(jax, arr, int(slot), is_multi=is_multi, single_dev=single_dev, dev=None, put=jax.device_put)
    cache = jit_cache if jit_cache is not None else _SLOT_ZERO_JIT_CACHE
    key = (tuple(arr.shape), str(arr.dtype), arr_sh)
    fn = cache[key] if key in cache else None
    if fn is None:
        def _zero(a: Any, idx: Any) -> Any:
            return a.at[idx].set(jnp.zeros((), a.dtype))

        fn = jax.jit(_zero, out_shardings=arr_sh) if arr_sh is not None else jax.jit(_zero)
        cache[key] = fn
    return fn(arr, idx_d)


def _copy_slot_row_dev(arr: Any, src_slot: int, dst_slot: int, *, jit_cache: Optional[Dict[Any, Any]] = None) -> Any:
    np = _np()
    s, d = int(src_slot), int(dst_slot)
    if s == d:
        return arr
    if type(arr) is np.ndarray:
        out = arr.copy()
        out[d] = arr[s]
        return out
    import jax

    arr_sh, single_dev, is_multi = _slot_sharding_info(arr)
    src_d = _slot_idx_on_device(jax, arr, s, is_multi=is_multi, single_dev=single_dev, dev=None, put=jax.device_put)
    dst_d = _slot_idx_on_device(jax, arr, d, is_multi=is_multi, single_dev=single_dev, dev=None, put=jax.device_put)
    cache = jit_cache if jit_cache is not None else _SLOT_COPY_JIT_CACHE
    key = (tuple(arr.shape), str(arr.dtype), arr_sh)
    fn = cache[key] if key in cache else None
    if fn is None:
        fn = jax.jit(lambda a, si, di: a.at[di].set(a[si]), out_shardings=arr_sh) if arr_sh is not None else jax.jit(lambda a, si, di: a.at[di].set(a[si]))
        if len(cache) < 64:
            cache[key] = fn
    return fn(arr, src_d, dst_d)


@dataclass(frozen=True)
class Qwen38PoolSpec(kv_pools.PoolSpec):
    pass


def _pool_out_sharding(jax_mod: Any, mesh: Any, pool_axis: Optional[str]) -> Tuple[Any, int]:
    if mesh is None or pool_axis is None:
        return None, 1
    from jax.sharding import NamedSharding, PartitionSpec as P

    n_sh = int(mesh.shape[pool_axis])
    return (NamedSharding(mesh, P(pool_axis)) if n_sh > 1 else NamedSharding(mesh, P())), n_sh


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
        qsa_fp8_kv: Any = False, mesh: Any = None, pool_axis: Optional[str] = None,
    ) -> None:
        jax = runner_base.require_worker_jax("Qwen38Runner", "device pools")
        import jax.numpy as jnp

        self.cfg, self.device, self.mesh, self.pool_axis = cfg, device, mesh, pool_axis
        all_devs = list(devices) if devices else ([device] if device is not None else [])
        devs = list(_local_devices_for(jax, all_devs)) if all_devs else []
        if not devs and device is not None:
            devs = [device]
        self.devices, self.local_devices = tuple(all_devs), tuple(devs)
        self.specs = qwen38_pool_specs(
            cfg, state_slots=state_slots, ple_conv_slots=ple_conv_slots,
            kv_num_blocks=kv_num_blocks, page_tokens=page_tokens, qsa_fp8_kv=qsa_fp8_kv,
        )
        out_sharding, n_sh = _pool_out_sharding(jax, mesh, pool_axis)
        if n_sh > 1:
            pool_sharding.ShardedPoolSpec(
                pool_axis=pool_axis, num_shards=n_sh, kv_num_blocks=int(kv_num_blocks),
                state_slots=int(state_slots), ple_conv_slots=int(ple_conv_slots), page_tokens=int(page_tokens),
            )
            if int(ple_conv_slots) % n_sh != 0:
                raise ValueError(f"ple_conv_slots={ple_conv_slots} must be divisible by num_shards={n_sh}")
        self.state_slots, self.ple_conv_slots = int(state_slots), int(ple_conv_slots)
        self.kv_num_blocks, self.page_tokens = int(kv_num_blocks), int(page_tokens)
        self._recurrent: Dict[int, Any] = {}
        self._conv: Dict[int, Any] = {}
        self._kv: Dict[int, Tuple[Any, Any]] = {}
        self._indexer: Dict[int, Any] = {}
        self._indexer_fp8: Dict[int, Any] = {}
        self._indexer_scale: Dict[int, Any] = {}
        self._ple_conv: Dict[int, Any] = {}
        self._ring: Dict[int, Any] = {}
        dt_map = {"f32": jnp.float32, "bf16": jnp.bfloat16, "u8": jnp.uint8, "fp8_e4m3fn": jnp.float8_e4m3fn}
        zc: Dict[Any, Any] = {}
        by_k = {"recurrent": self._recurrent, "conv": self._conv, "block": self._indexer, "ple_conv": self._ple_conv}

        def _alloc(sh: Tuple[int, ...], dt_key: str, td: Any) -> Any:
            dt = dt_map[dt_key]
            if out_sharding is not None:
                return zc.setdefault(
                    ("sharded", sh, dt_key, id(out_sharding)),
                    jax.jit(lambda s=sh, d=dt: jnp.zeros(s, d), out_shardings=out_sharding),
                )()
            if td is not None:
                return zc.setdefault((sh, dt_key, id(td)), jax.jit(lambda s=sh, d=dt: jnp.zeros(s, d), device=td))()
            return jnp.zeros(sh, dt)

        for sp in self.specs:
            td = devs[int(sp.layer) % len(devs)] if devs else None
            arr = _alloc(sp.shape, sp.dtype, td)
            if sp.kind in ("k", "v"):
                p = list((self._kv[int(sp.layer)] if int(sp.layer) in self._kv else None) or (None, None))
                p[0 if sp.kind == "k" else 1] = arr
                self._kv[int(sp.layer)] = (p[0], p[1])
            else:
                by_k[sp.kind][int(sp.layer)] = arr
        pb = int(page_tokens) // int(cfg.indexer_compress_ratio)
        for l in cfg.full_attn_layers:
            li = int(l)
            td = devs[li % len(devs)] if devs else None
            self._indexer_fp8[li] = _alloc((int(kv_num_blocks), pb, int(cfg.indexer_head_dim)), "fp8_e4m3fn", td)
            self._indexer_scale[li] = _alloc((int(kv_num_blocks), pb), "u8", td)
            self._ring[li] = _alloc((int(state_slots), int(cfg.indexer_compress_ratio), int(cfg.indexer_head_dim)), "f32", td)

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
    def indexer_fp8(self, l: int) -> Any: return self._row(self._indexer_fp8, l, "indexer_fp8")
    def indexer_scale(self, l: int) -> Any: return self._row(self._indexer_scale, l, "indexer_scale")
    def ple_conv(self, l: int) -> Any: return self._row(self._ple_conv, l, "ple_conv")
    def ring(self, l: int) -> Any: return self._row(self._ring, l, "qsa_ring")
    def replace_recurrent(self, l: int, u: Any) -> None: self._rep(self._recurrent, l, u, "gdn_state recurrent")
    def replace_conv(self, l: int, u: Any) -> None: self._rep(self._conv, l, u, "gdn_state conv")
    def replace_ple_conv(self, l: int, u: Any) -> None: self._rep(self._ple_conv, l, u, "ple_conv")
    def replace_indexer(self, l: int, u: Any) -> None: self._rep(self._indexer, l, u, "indexer_k")
    def replace_indexer_fp8(self, l: int, u: Any) -> None: self._rep(self._indexer_fp8, l, u, "indexer_fp8")
    def replace_indexer_scale(self, l: int, u: Any) -> None: self._rep(self._indexer_scale, l, u, "indexer_scale")
    def replace_ring(self, l: int, u: Any) -> None: self._rep(self._ring, l, u, "qsa_ring")

    def replace_kv(self, l: int, k: Any, v: Any) -> None:
        cur = self.kv(l)
        if tuple(k.shape) != tuple(cur[0].shape) or tuple(v.shape) != tuple(cur[1].shape):
            raise ValueError(f"replace qsa_kv[{l}] shape mismatch")
        self._kv[int(l)] = (k, v)

    def summary(self) -> Dict[str, Any]:
        bp: Dict[str, List[Qwen38PoolSpec]] = {}
        for sp in self.specs:
            bp.setdefault(sp.pool, []).append(sp)
        sh = lambda d, p=False: (list(d[next(iter(d))][0].shape) if p else list(d[next(iter(d))].shape)) if d else None
        return {
            "ready": True, "device": _dev_kind(self.device), "arrays": len(self.specs), "dtype": "f32",
            "gdn_state": {"layers": len(self._recurrent), "slots": self.state_slots, "recurrent_shape": sh(self._recurrent), "conv_shape": sh(self._conv), "bytes": sum(s.nbytes for s in (bp[TAG_GDN_STATE] if TAG_GDN_STATE in bp else ()))},
            "qsa_kv": {"layers": len(self._kv), "num_blocks": self.kv_num_blocks, "page_tokens": self.page_tokens, "kv_shape": sh(self._kv, True), "bytes": sum(s.nbytes for s in (bp[TAG_QSA_KV] if TAG_QSA_KV in bp else ()))},
            "indexer_k": {"layers": len(self._indexer), "block_shape": sh(self._indexer), "bytes": sum(s.nbytes for s in (bp[TAG_INDEXER_K] if TAG_INDEXER_K in bp else ()))},
            "ple_conv": {"layers": len(self._ple_conv), "slots": self.ple_conv_slots, "shape": sh(self._ple_conv), "bytes": sum(s.nbytes for s in (bp[TAG_PLE_CONV] if TAG_PLE_CONV in bp else ()))},
        }


def _resolve_runner_pool_mesh(jax_mod: Any, runner: Any, devs: Sequence[Any]) -> Tuple[Any, Optional[str]]:
    feats = runner.features
    if feats is None or not devs or _is_fake_devices(devs):
        return None, None
    spmd = qcfg.parse_spmd_config(
        runner.config,
        segment_rs=bool(feats.segment_rs),
        segment_rs_ep=bool(feats.segment_rs_ep),
        visible_devices=len(devs),
    )
    cp_sz, tp_sz = int(spmd.prefill_cp_size), int(spmd.prefill_tp_size)
    if spmd.spmd_prefill_active and (cp_sz * tp_sz) > 1 and len(devs) >= (cp_sz * tp_sz):
        pool_ax = "cp" if cp_sz > 1 else "tp"
        mesh_devs = _np().asarray(list(devs[: cp_sz * tp_sz]), dtype=object).reshape(cp_sz, tp_sz)
        return jax_mod.sharding.Mesh(mesh_devs, ("cp", "tp")), pool_ax
    if spmd.dp_decode_rs is not None and int(spmd.dp_decode_rs) > 1 and len(devs) >= int(spmd.dp_decode_rs):
        n_rs = int(spmd.dp_decode_rs)
        mesh_devs = _np().asarray(list(devs[:n_rs]), dtype=object).reshape(n_rs)
        return jax_mod.sharding.Mesh(mesh_devs, ("b",)), "b"
    return None, None


def attach_device_section(runner: Any) -> Tuple[Any, ...]:
    from rtp_llm.tpu.worker.runtime import distributed as _dist

    cfg = runner.config
    _dist.ensure_jax_distributed_initialized(cfg if type(cfg) is dict else None)
    jax = runner_base.require_worker_jax("Qwen38Runner", "device pools")
    di = int(((cfg or {})["device_index"] if (cfg and "device_index" in cfg) else 0) or 0)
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
    pool_mesh, pool_ax = _resolve_runner_pool_mesh(jax, runner, devs)
    runner.pools = Qwen38DevicePools(
        runner.qwen38_config, state_slots=runner.state_slots, ple_conv_slots=runner.ple_conv_slots,
        kv_num_blocks=runner.kv_num_blocks, page_tokens=runner.kv_page_tokens,
        device=runner.device, devices=devs, qsa_fp8_kv=fp8_kv,
        mesh=pool_mesh, pool_axis=pool_ax,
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
    has_fp8_idx = "indexer_fp8" in dir(pools) and "indexer_scale" in dir(pools)
    has_ring = "ring" in dir(pools)
    for l in cfg.full_attn_layers:
        li = int(l)
        k_a, v_a = pools.kv(li)
        raw[("qsa_k", li)] = k_a
        raw[("qsa_v", li)] = v_a
        raw[("indexer", li)] = pools.indexer(li)
        if has_fp8_idx:
            raw[("indexer_fp8", li)] = pools.indexer_fp8(li)
            raw[("indexer_scale", li)] = pools.indexer_scale(li)
        if has_ring:
            raw[("ring", li)] = pools.ring(li)
    if jax_mod is None and put is not None:
        import jax as jax_mod
    out: Dict[Tuple[str, int], Any] = {}
    for key, arr in raw.items():
        if sbind.arr_single_device(arr) is None and pd_wire.arr_sharding(arr) is not None:
            out[key] = arr
            continue
        dev = device_of(key[1])
        if dev is None or put is None or not spmd_mesh.is_fully_addressable(arr):
            out[key] = arr
            continue
        ldev = spmd_mesh.ensure_local_device(jax_mod, dev)
        out[key] = arr if sbind.arr_single_device(arr) == ldev else put(arr, ldev)
    return out


def sync_device_pools(pools: Any, store: "Qwen38PoolStore") -> None:
    pairs = [
        (store.gdn_recurrent, pools.replace_recurrent), (store.gdn_conv, pools.replace_conv),
        (store.ple_conv, pools.replace_ple_conv), (store.indexer, pools.replace_indexer),
    ]
    if "replace_indexer_fp8" in dir(pools):
        pairs.append((store.indexer_fp8, pools.replace_indexer_fp8))
        pairs.append((store.indexer_scale, pools.replace_indexer_scale))
    if "replace_ring" in dir(pools):
        pairs.append((store.ring, pools.replace_ring))
    for tbl, fn in pairs:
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


@dataclass(frozen=True)
class SlotStateSnapshot:
    gdn_conv: Dict[int, Any]
    gdn_recurrent: Dict[int, Any]
    ple_conv: Dict[int, Any]
    qsa_ring: Dict[int, Any]
    open_blk_pos0: Any
    mrope_delta: int = 0
    has_mrope_delta: bool = False


class Qwen38PoolStore:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, xp: Any, *, state_slots: int, ple_slots: int,
        kv_num_blocks: int, page_tokens: int, arrays: Optional[Dict[Tuple[str, int], Any]],
        put: Any, device_of: Callable[[int], Any], qsa_fp8_kv: Any = False, jax_mod: Any = None,
        mesh: Any = None, pool_axis: Optional[str] = None,
    ) -> None:
        np = _np()
        self.cfg, self.xp, self.put, self.mesh, self.pool_axis = cfg, xp, put, mesh, pool_axis
        self.state_slots, self.ple_conv_slots = int(state_slots), int(ple_slots)
        self.kv_num_blocks, self.page_tokens = int(kv_num_blocks), int(page_tokens)
        self.qsa_fp8_kv = bool(qsa_fp8_kv)
        self.open_blk_pos0 = np.zeros((int(state_slots), 3), dtype=np.int32)
        self.mrope_delta = np.zeros((int(state_slots),), dtype=np.int32)
        self.has_mrope_delta = np.zeros((int(state_slots),), dtype=bool)
        if jax_mod is None and (put is not None or mesh is not None):
            import jax as jax_mod
        out_sharding, n_sh = _pool_out_sharding(jax_mod, mesh, pool_axis) if (jax_mod is not None and xp is not np) else (None, 1)
        if n_sh > 1:
            pool_sharding.ShardedPoolSpec(
                pool_axis=pool_axis, num_shards=n_sh, kv_num_blocks=int(kv_num_blocks),
                state_slots=int(state_slots), ple_conv_slots=int(ple_slots), page_tokens=int(page_tokens),
            )
            if int(ple_slots) % n_sh != 0:
                raise ValueError(f"ple_slots={ple_slots} must be divisible by num_shards={n_sh}")
        kv_dt = xp.float8_e4m3fn if (xp is not np and self.qsa_fp8_kv) else xp.float32
        fp8_dt = xp.float8_e4m3fn if xp is not np else xp.float32
        zc: Dict[Any, Any] = {}

        def _ad(key: Tuple[str, int], sh: Tuple[int, ...], dt: Any = None) -> Any:
            if arrays is not None and key in arrays:
                if tuple(np.shape(arrays[key])) != tuple(sh):
                    raise SegmentStoreError(f"pool {key} shape mismatch")
                return arrays[key]
            tgt_dt = xp.float32 if dt is None else dt
            if out_sharding is not None and jax_mod is not None:
                return zc.setdefault(
                    (sh, str(tgt_dt), id(out_sharding)),
                    jax_mod.jit(lambda s=sh, d=tgt_dt: xp.zeros(s, d), out_shardings=out_sharding),
                )()
            arr = xp.zeros(sh, tgt_dt)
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
        pb = int(page_tokens) // int(cfg.indexer_compress_ratio)
        self.indexer_fp8 = {int(l): _ad(("indexer_fp8", int(l)), (int(kv_num_blocks), pb, cfg.indexer_head_dim), fp8_dt) for l in cfg.full_attn_layers}
        self.indexer_scale = {int(l): _ad(("indexer_scale", int(l)), (int(kv_num_blocks), pb), xp.uint8) for l in cfg.full_attn_layers}
        self.ring = {int(l): _ad(("ring", int(l)), (int(state_slots), cfg.indexer_compress_ratio, cfg.indexer_head_dim)) for l in cfg.full_attn_layers}
        self._by_kind = {**tbls, "ring": self.ring, "indexer_fp8": self.indexer_fp8, "indexer_scale": self.indexer_scale}
        self._slot_read_jits: Dict[Any, Any] = {}
        self._slot_write_jits: Dict[Any, Any] = {}
        self._slot_zero_jits: Dict[Any, Any] = {}
        self._slot_copy_jits: Dict[Any, Any] = {}
        self._slot_io_warmed: set = set()

    def warmup_slot_io(self, slot: int = 0) -> None:
        np = _np()
        s = int(slot)
        if not (0 <= s < self.state_slots):
            return
        for tbl in (self.gdn_conv, self.gdn_recurrent, self.ple_conv, self.ring):
            for l, arr in tbl.items():
                if type(arr) is np.ndarray:
                    continue
                arr_sh = pd_wire.arr_sharding(arr)
                wkey = (tuple(arr.shape), str(arr.dtype), arr_sh)
                if wkey in self._slot_io_warmed:
                    continue
                self._slot_io_warmed.add(wkey)
                warmed_local = False
                if (
                    "addressable_shards" in dir(arr)
                    and arr.addressable_shards
                    and (("is_fully_addressable" not in dir(arr)) or bool(arr.is_fully_addressable))
                ):
                    import jax

                    for sh in arr.addressable_shards:
                        if type(sh.data) is np.ndarray:
                            continue
                        ck = (tuple(sh.data.shape), str(sh.data.dtype), sh.device)
                        if ck not in self._slot_read_jits:
                            _ = _slice_shard_row_np(jax, sh.data, sh.device, 0, self._slot_read_jits)
                        warmed_local = True
                if not warmed_local:
                    _ = _read_slot_row_host(arr, s, jit_cache=self._slot_read_jits)
                zero_row = np.zeros(arr.shape[1:], dtype=np.float32)
                tbl[l] = _write_slot_row_host(arr, s, zero_row, put=self.put, jit_cache=self._slot_write_jits)
                tbl[l] = _zero_slot_row_dev(tbl[l], s, jit_cache=self._slot_zero_jits)

    def zero_slot(self, slot: int) -> None:
        np = _np()
        s = int(slot)
        for tbl in (self.gdn_recurrent, self.gdn_conv, self.ple_conv, self.ring):
            for l in tbl:
                if type(tbl[l]) is np.ndarray:
                    tbl[l][s] = 0
                else:
                    tbl[l] = _zero_slot_row_dev(tbl[l], s, jit_cache=self._slot_zero_jits)
        if 0 <= s < self.state_slots:
            self.open_blk_pos0[s] = 0
            self.mrope_delta[s] = 0
            self.has_mrope_delta[s] = False

    def copy_slot_rows(
        self, src_slot: int, dst_slot: int, *, copy_linear: bool = True, copy_ple: bool = True, copy_ring: bool = True, copy_rope: bool = True,
    ) -> bool:
        np = _np()
        s, d, copied = int(src_slot), int(dst_slot), False
        if s == d:
            return False
        tbls: List[Dict[int, Any]] = []
        if copy_linear:
            tbls.extend((self.gdn_recurrent, self.gdn_conv))
        if copy_ple:
            tbls.append(self.ple_conv)
        if copy_ring:
            tbls.append(self.ring)
        for tbl in tbls:
            for l in list(tbl):
                tbl[l] = _copy_slot_row_dev(tbl[l], s, d, jit_cache=self._slot_copy_jits)
                copied = True
        if copy_rope and 0 <= s < self.state_slots and 0 <= d < self.state_slots:
            self.open_blk_pos0[d] = np.array(self.open_blk_pos0[s], dtype=np.int32, copy=True)
            self.mrope_delta[d] = np.int32(int(self.mrope_delta[s]))
            self.has_mrope_delta[d] = bool(self.has_mrope_delta[s])
            copied = True
        return copied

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

    def snapshot_slot(self, slot: int) -> SlotStateSnapshot:
        """Snapshot per-request recurrent and boundary metadata for ``slot`` onto host."""
        np = _np()
        s = int(slot)
        if not (0 <= s < self.state_slots):
            raise SegmentStoreError(f"snapshot_slot out of range: slot={s}, state_slots={self.state_slots}")
        return SlotStateSnapshot(
            gdn_conv={int(l): _read_slot_row_host(arr, s, jit_cache=self._slot_read_jits) for l, arr in self.gdn_conv.items()},
            gdn_recurrent={int(l): _read_slot_row_host(arr, s, jit_cache=self._slot_read_jits) for l, arr in self.gdn_recurrent.items()},
            ple_conv={int(l): _read_slot_row_host(arr, s, jit_cache=self._slot_read_jits) for l, arr in self.ple_conv.items()},
            qsa_ring={int(l): _read_slot_row_host(arr, s, jit_cache=self._slot_read_jits) for l, arr in self.ring.items()},
            open_blk_pos0=np.array(self.open_blk_pos0[s], dtype=np.int32, copy=True),
            mrope_delta=int(self.mrope_delta[s]),
            has_mrope_delta=bool(self.has_mrope_delta[s]),
        )

    def restore_slot(
        self, slot: int, snap: SlotStateSnapshot, *, device_of: Optional[Callable[[int], Any]] = None,
    ) -> None:
        """Restore a host ``SlotStateSnapshot`` back into device/store buffers for ``slot``."""
        np = _np()
        s = int(slot)
        if not (0 <= s < self.state_slots):
            raise SegmentStoreError(f"restore_slot out of range: slot={s}, state_slots={self.state_slots}")
        for tbl, rows_map in (
            (self.gdn_conv, snap.gdn_conv),
            (self.gdn_recurrent, snap.gdn_recurrent),
            (self.ple_conv, snap.ple_conv),
            (self.ring, snap.qsa_ring),
        ):
            for lyr, row_np in (rows_map or {}).items():
                li = int(lyr)
                if li in tbl:
                    dev = device_of(li) if device_of is not None else None
                    tbl[li] = _write_slot_row_host(
                        tbl[li], s, row_np, put=self.put, dev=dev, jit_cache=self._slot_write_jits,
                    )
        if snap.open_blk_pos0 is not None:
            self.open_blk_pos0[s] = np.asarray(snap.open_blk_pos0, dtype=np.int32).reshape(3)
        self.mrope_delta[s] = np.int32(int(snap.mrope_delta))
        self.has_mrope_delta[s] = bool(snap.has_mrope_delta)


SegmentStore = Qwen38PoolStore

__all__ = [
    "Qwen38DevicePools", "Qwen38PoolSpec", "Qwen38PoolStore", "SegmentStore",
    "SegmentStoreError", "SlotStateSnapshot", "_local_devices_for", "adopt_device_pools",
    "attach_device_section", "qwen38_pool_specs", "sync_device_pools",
    "zero_marked_slot_rows",
]
