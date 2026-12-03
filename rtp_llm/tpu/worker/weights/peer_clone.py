# -*- coding: utf-8 -*-
"""Reusable single-host PD ICI D2D scan-pack and leaf weight cloning across disjoint chip slices."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd
from rtp_llm.tpu.worker.weights import ple_device
from rtp_llm.tpu.worker.weights import quant_bind as qbind
from rtp_llm.tpu.worker.weights import spec_bind as sbind

__all__ = [
    "PeerKey",
    "SpmdScanWeightsPack",
    "ClonedPeerBundle",
    "make_peer_key",
    "begin_peer_publish",
    "finish_peer_publish",
    "register_peer_trunk",
    "find_compatible_peer",
    "clear_peer_registry",
    "clone_leaf_map_d2d",
    "clone_scan_pack_d2d",
    "try_clone_peer_for_decode",
]

PeerKey = Tuple[str, int, bool, int, bool, str, bool, str]
_PeerRecord = Tuple[weakref.ReferenceType, weakref.ReferenceType, Tuple[int, ...]]
_LOCK = threading.Lock()
_PEER_REGISTRY: Dict[PeerKey, List[_PeerRecord]] = {}
_INFLIGHT: Dict[PeerKey, threading.Event] = {}


@dataclass
class SpmdScanWeightsPack:
    dev_key: Tuple[Any, ...]
    ep_sz: int
    tp_sz: int
    pre_stacked: bool
    c_stack: Tuple[Any, ...]
    c_ep_set: Tuple[int, ...]
    c_rb: Any
    c_specs: Tuple[Any, ...]
    g_stack: Tuple[Any, ...]
    g_rb: Any
    g_specs: Tuple[Any, ...]
    q_stack: Tuple[Any, ...]
    q_rb: Any
    q_specs: Tuple[Any, ...]
    p_stack: Tuple[Any, ...]
    p_rb: Any
    p_specs: Tuple[Any, ...]
    fp8_active: bool
    fp8_c_stack: Tuple[Any, ...]
    fp8_c_specs: Tuple[Any, ...]
    fp8_g_stack: Tuple[Any, ...]
    fp8_g_specs: Tuple[Any, ...]
    fp8_q_stack: Tuple[Any, ...]
    fp8_q_specs: Tuple[Any, ...]
    m_flat: Tuple[Any, ...]
    m_rb: Any
    m_specs: Tuple[Any, ...]
    is_gdn: Tuple[bool, ...]
    has_ple: Tuple[bool, ...]
    g_slots: Tuple[int, ...]
    q_slots: Tuple[int, ...]
    p_slots: Tuple[int, ...]
    n_gdn: int
    n_qsa: int
    n_ple: int
    embed_bf16: Any = None


@dataclass
class ClonedPeerBundle:
    main: Dict[str, Any]
    experts: Dict[int, qbind.DeviceMoeBound]
    i64: Dict[str, Any]
    ple_table: Dict[int, Any]
    devices: Tuple[Any, ...]
    plan: Any
    stats: Dict[str, Any]
    ple_placement: str
    pending_tpu_ple: Optional[Tuple[Any, ...]]
    prestacked_scan_pack: SpmdScanWeightsPack


def _dev_id(dev: Any, default: int) -> int:
    return _spmd.device_id(dev, default)


def _device_ids(devices: Sequence[Any]) -> Tuple[int, ...]:
    return _spmd.device_ids(devices)


def make_peer_key(
    model_path: str,
    num_hidden_layers: int,
    fp8_weights: bool,
    ep_sz: int,
    projection_merged: bool = False,
    *,
    quant_mode: str = "fp8",
    dense_fp8_weights: Optional[bool] = None,
    ple_dtype: str = "F8_E4M3",
) -> PeerKey:
    """Build canonical peer-registry key matching model geometry, quant mode, and PLE layout."""
    resolved_dense_fp8 = bool(fp8_weights) if dense_fp8_weights is None else bool(dense_fp8_weights)
    return (
        os.path.realpath(str(model_path)),
        int(num_hidden_layers),
        bool(fp8_weights),
        int(ep_sz),
        bool(projection_merged),
        str(quant_mode),
        resolved_dense_fp8,
        str(ple_dtype),
    )


def begin_peer_publish(key: PeerKey) -> threading.Event:
    ev = threading.Event()
    with _LOCK:
        _INFLIGHT[key] = ev
    return ev


def finish_peer_publish(key: PeerKey, ev: threading.Event) -> None:
    with _LOCK:
        if (_INFLIGHT[key] if key in _INFLIGHT else None) is ev:
            _INFLIGHT.pop(key, None)
    ev.set()


def clear_peer_registry() -> None:
    with _LOCK:
        events = list(_INFLIGHT.values())
        _PEER_REGISTRY.clear()
        _INFLIGHT.clear()
    for ev in events:
        ev.set()


def _valid_scan_pack(sc: Any, expected_ep_sz: int) -> bool:
    if type(sc) is not SpmdScanWeightsPack or not sc.pre_stacked or not sc.c_stack:
        return False
    if int(sc.tp_sz) != 1:
        return False
    ep_sz = int(sc.ep_sz)
    dev_key = sc.dev_key
    return ep_sz > 1 and ep_sz == int(expected_ep_sz) and type(dev_key) is tuple and len(dev_key) == ep_sz


def register_peer_trunk(key: PeerKey, dw: Any, pf: Any) -> bool:
    if dw is None or pf is None:
        return False
    sc = pf._scan_pack
    if not _valid_scan_pack(sc, key[3]):
        return False
    src_ids = tuple(sc.dev_key)
    try:
        dw_ref = weakref.ref(dw)
        pf_ref = weakref.ref(pf)
    except TypeError:
        return False
    with _LOCK:
        live = [
            rec
            for rec in (_PEER_REGISTRY[key] if key in _PEER_REGISTRY else ())
            if rec[0]() is not None and rec[1]() is not None and rec[2] != src_ids
        ]
        live.append((dw_ref, pf_ref, src_ids))
        _PEER_REGISTRY[key] = live
    return True


def _lookup_unlocked(key: PeerKey, dst_ids: Tuple[int, ...]) -> Optional[Tuple[Any, Any]]:
    bucket = _PEER_REGISTRY[key] if key in _PEER_REGISTRY else None
    if not bucket:
        return None
    live: List[_PeerRecord] = []
    found: Optional[Tuple[Any, Any]] = None
    dst_set = set(dst_ids)
    ep_sz = len(dst_ids)
    for rec in bucket:
        dw, pf, src_ids = rec[0](), rec[1](), rec[2]
        if dw is None or pf is None:
            continue
        live.append(rec)
        if found is not None or len(src_ids) != ep_sz or not dst_set.isdisjoint(src_ids):
            continue
        if _valid_scan_pack(pf._scan_pack, ep_sz):
            found = (dw, pf)
    if live:
        _PEER_REGISTRY[key] = live
    else:
        _PEER_REGISTRY.pop(key, None)
    return found


def find_compatible_peer(
    key: PeerKey,
    target_devs: Sequence[Any],
    *,
    wait_inflight: bool = True,
    timeout_s: float = 900.0,
) -> Optional[Tuple[Any, Any]]:
    dst_ids = _device_ids(target_devs)
    if not dst_ids or len(dst_ids) != key[3]:
        return None
    with _LOCK:
        found = _lookup_unlocked(key, dst_ids)
        if found is not None:
            return found
        inflight_ev = (_INFLIGHT[key] if key in _INFLIGHT else None) if wait_inflight else None
    if inflight_ev is None:
        return None
    inflight_ev.wait(timeout=float(timeout_s))
    with _LOCK:
        return _lookup_unlocked(key, dst_ids)


def _leaf_rank(leaf: Any, src_id_to_rank: Mapping[int, int]) -> int:
    dev = sbind.arr_single_device(leaf)
    if dev is None:
        return 0
    did = _dev_id(dev, -1)
    return src_id_to_rank[did] if did in src_id_to_rank else 0


def clone_leaf_map_d2d(
    src_leaves: Mapping[str, Any],
    src_ids: Sequence[int],
    dst_devs: Sequence[Any],
    *,
    jax: Any,
) -> Dict[str, Any]:
    from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd

    id_to_rank = {int(did): r for r, did in enumerate(src_ids)}
    return {
        k: jax.device_put(
            leaf, _spmd.ensure_local_device(jax, dst_devs[_leaf_rank(leaf, id_to_rank)])
        )
        for k, leaf in src_leaves.items()
    }


def clone_scan_pack_d2d(
    src_sc: SpmdScanWeightsPack,
    dst_devs: Sequence[Any],
    *,
    jax: Any,
    P: Any,
    rs_axis: str = "b",
) -> SpmdScanWeightsPack:
    import numpy as np

    dst_list = list(dst_devs)
    ep_sz = len(dst_list)
    src_dev_key = tuple(src_sc.dev_key)
    if len(src_dev_key) != ep_sz:
        raise ValueError(
            f"peer scan-pack dev_key len {len(src_dev_key)} != target devs {ep_sz}"
        )
    dst_mesh = jax.sharding.Mesh(np.asarray(dst_list), (rs_axis,))
    dst_repl = jax.sharding.NamedSharding(dst_mesh, P())
    dst_ep = jax.sharding.NamedSharding(dst_mesh, P(None, rs_axis, None))
    ep_set = set(src_sc.c_ep_set)
    dst_rank_by_id: Dict[int, int] = {_dev_id(d, i): i for i, d in enumerate(dst_list)}

    def _clone_arr(arr: Any, is_ep: bool) -> Any:
        target_sh = dst_ep if is_ep else dst_repl
        addr_devs = list(target_sh.addressable_devices)
        by_id = {_dev_id(s.device, k): s.data for k, s in enumerate(arr.addressable_shards)}
        dst_shards = [
            jax.device_put(by_id[src_dev_key[dst_rank_by_id[did] if (did := _dev_id(d, idx)) in dst_rank_by_id else idx]], d)
            for idx, d in enumerate(addr_devs)
        ]
        return jax.make_array_from_single_device_arrays(tuple(arr.shape), target_sh, dst_shards)

    c_stack = tuple(_clone_arr(a, k in ep_set) for k, a in enumerate(src_sc.c_stack))
    return replace(
        src_sc,
        dev_key=_device_ids(dst_list),
        c_stack=c_stack,
        c_specs=tuple(P(None, rs_axis, None) if k in ep_set else P() for k in range(len(c_stack))),
        g_stack=tuple(_clone_arr(a, False) for a in src_sc.g_stack),
        q_stack=tuple(_clone_arr(a, False) for a in src_sc.q_stack),
        p_stack=tuple(_clone_arr(a, False) for a in src_sc.p_stack),
        fp8_c_stack=tuple(_clone_arr(a, False) for a in src_sc.fp8_c_stack),
        fp8_g_stack=tuple(_clone_arr(a, False) for a in src_sc.fp8_g_stack),
        fp8_q_stack=tuple(_clone_arr(a, False) for a in src_sc.fp8_q_stack),
        m_flat=tuple(_clone_arr(a, False) for a in src_sc.m_flat),
        embed_bf16=(_clone_arr(src_sc.embed_bf16, False) if src_sc.embed_bf16 is not None else None),
    )


def _order_ring(target_devs: Sequence[Any]) -> Tuple[Any, ...]:
    return tuple(_spmd.order_tpu_ring_devices(list(target_devs), pp_size=1))


def _resolve_peer_quant_meta(
    cfg: Any,
    fp8_weights: bool,
    quant_mode: Optional[str],
    dense_fp8_weights: Optional[bool],
    ple_dtype: Optional[str],
) -> Tuple[str, bool, str]:
    qmode = str(quant_mode) if quant_mode is not None else str(cfg.quant_mode)
    dense_fp8 = bool(dense_fp8_weights) if dense_fp8_weights is not None else bool(fp8_weights and cfg.dense_fp8_default)
    ple_dt = str(ple_dtype) if ple_dtype is not None else str(cfg.ple_dtype)
    return qmode, dense_fp8, ple_dt


def try_clone_peer_for_decode(
    model_dir: str,
    cfg: Any,
    *,
    target_devs: Sequence[Any],
    fp8_weights: bool,
    ep_sz: int,
    projection_merged: bool,
    ple_placement: str,
    defer_tpu_ple: bool,
    verify: bool = False,
    quant_mode: Optional[str] = None,
    dense_fp8_weights: Optional[bool] = None,
    ple_dtype: Optional[str] = None,
    plan_fn: Optional[Callable[..., Any]] = None,
    build_weights_fn: Optional[Callable[..., Any]] = None,
    load_refs_fn: Optional[Callable[[str], Mapping[str, Any]]] = None,
    rs_axis: str = "b",
) -> Optional[Any]:
    if verify or int(ep_sz) <= 1 or len(target_devs) != int(ep_sz):
        return None
    resolved_qmode, resolved_dense_fp8, resolved_ple_dt = _resolve_peer_quant_meta(
        cfg, fp8_weights, quant_mode, dense_fp8_weights, ple_dtype
    )
    key = make_peer_key(
        model_dir,
        int(cfg.num_hidden_layers),
        fp8_weights,
        ep_sz,
        projection_merged,
        quant_mode=resolved_qmode,
        dense_fp8_weights=resolved_dense_fp8,
        ple_dtype=resolved_ple_dt,
    )
    peer = find_compatible_peer(key, target_devs)
    if peer is None:
        return None
    src_dw, src_pf = peer
    src_sc = src_pf._scan_pack
    if not _valid_scan_pack(src_sc, ep_sz):
        return None
    import numpy as np
    from jax.sharding import PartitionSpec as P

    t0 = time.monotonic()
    jax, lax, jnp = sbind.require_worker_jax()
    dst_devs = _order_ring(target_devs)
    src_ids = tuple(src_sc.dev_key)
    cloned_main = clone_leaf_map_d2d(src_dw._main, src_ids, dst_devs, jax=jax)
    cloned_i64 = dict(src_dw._i64)
    cloned_sc = clone_scan_pack_d2d(src_sc, dst_devs, jax=jax, P=P, rs_axis=rs_axis)
    sbind.block_ready_tree(list(cloned_main.values()))
    for seq in (
        cloned_sc.c_stack,
        cloned_sc.g_stack,
        cloned_sc.q_stack,
        cloned_sc.p_stack,
        cloned_sc.fp8_c_stack,
        cloned_sc.fp8_g_stack,
        cloned_sc.fp8_q_stack,
        cloned_sc.m_flat,
    ):
        sbind.block_ready_tree(seq)
    if cloned_sc.embed_bf16 is not None:
        sbind.block_ready_tree((cloned_sc.embed_bf16,))
    if plan_fn is not None:
        try:
            plan = plan_fn(
                cfg,
                len(dst_devs),
                bool(fp8_weights),
                quant_mode=resolved_qmode,
                dense_fp8=resolved_dense_fp8,
                ple_dtype=resolved_ple_dt,
            )
        except TypeError:
            plan = plan_fn(cfg, len(dst_devs), bool(fp8_weights))
    else:
        plan = None
    empty_u8 = np.empty((0,), np.uint8)
    exp_specs = (
        plan.expert_layers
        if plan is not None
        else tuple((l, l % len(dst_devs), bool(fp8_weights)) for l in range(int(cfg.num_hidden_layers)))
    )
    is_nvfp4 = resolved_qmode == "nvfp4"
    experts = {
        lyr: qbind.DeviceMoeBound(
            lyr,
            empty_u8,
            empty_u8,
            None,
            None,
            int(cfg.moe_intermediate_size),
            int(cfg.hidden_size),
            int(cfg.num_experts),
            bool(is_fp8) and not is_nvfp4,
            dst_devs[d_i],
            quant_mode=("nvfp4" if (is_nvfp4 and is_fp8) else ("fp8" if is_fp8 else "bf16")),
        )
        for lyr, d_i, is_fp8 in exp_specs
    }
    ple_place = ple_device.resolve_ple_placement({"ple_placement": ple_placement})
    ple_layers = tuple(cfg.ple_layers)
    ple_table: Dict[int, Any] = {}
    pending_tpu_ple: Optional[Tuple[Any, ...]] = None
    if ple_layers:
        refs = load_refs_fn(model_dir) if load_refs_fn is not None else sbind.load_shard_refs(model_dir)
        ple_table, pending_tpu_ple = ple_device.prepare_ple_tables(
            model_dir,
            refs,
            cfg,
            ple_layers,
            dst_devs,
            sbind.DevicePutFace(jax, lax, jnp, dst_devs),
            ple_placement=ple_place,
            defer_tpu_ple=defer_tpu_ple,
            verify=False,
            ple_dtype=resolved_ple_dt,
        )
    elapsed = time.monotonic() - t0
    print(
        f"[tpu-peer-clone] done layers={cfg.num_hidden_layers} src={list(src_ids)} "
        f"dst={list(_device_ids(dst_devs))} ple_placement={ple_place} elapsed={elapsed:.2f}s",
        flush=True,
    )
    per_dev = plan.per_device_bytes(cfg) if plan is not None else [0] * len(dst_devs)
    stats: Dict[str, Any] = {
        "device_bytes_gib": [round(b / 2**30, 2) for b in per_dev],
        "device_total_gib": round(sum(per_dev) / 2**30, 2),
        "peer_cloned": True,
        "peer_src_devices": list(src_ids),
        "verified": None,
        "seconds": round(elapsed, 2),
    }
    if build_weights_fn is not None:
        return build_weights_fn(
            cloned_main,
            experts,
            cloned_i64,
            ple_table,
            dst_devs,
            plan,
            stats,
            ple_placement=ple_place,
            pending_tpu_ple=pending_tpu_ple,
            prestacked_scan_pack=cloned_sc,
        )
    return ClonedPeerBundle(
        cloned_main,
        experts,
        cloned_i64,
        ple_table,
        dst_devs,
        plan,
        stats,
        ple_place,
        pending_tpu_ple,
        cloned_sc,
    )
