# -*- coding: utf-8 -*-
"""Kimi-Linear KDA state slot lifecycle, bounded LRU prefill eviction, and batch slot resolution."""
from __future__ import annotations

from collections import OrderedDict
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_MODE,
    INPUT_SEQ_LENS,
    MODE_DECODE,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.runtime import batch_meta, bf16_wire, pd_wire
from rtp_llm.tpu.worker.models.kimi.config import KDA_STATE_SLOTS_INPUT
from rtp_llm.tpu.worker.models.kimi.ops import validate_sharded_pool_divisibility
from rtp_llm.tpu.worker.models.kimi.weights import KimiDevicePools


def _req_pools(r: Any) -> Any:
    if r.pools is None:
        raise NotImplementedError("KimiRunner PD wire requires initialized runner.pools (call init())")
    return r.pools


def _arr_np_dt(arr: Any) -> Any:
    import numpy as np

    return np.uint16 if "bfloat16" in str(arr.dtype) else np.dtype(str(arr.dtype))


def _active_tp(r: Any, pools: Any, layer: int) -> int:
    if type(pools) is KimiDevicePools:
        return max(1, int(pools._spmd_conv_packed_tp))
    pp = r.parallel_plan
    if r._spmd_engine is None or pp is None:
        return 1
    tp = max(int(pp.mode_cfg.prefill_tp_size), int(pp.mode_cfg.decode_tp_size))
    if tp <= 1:
        return 1
    from jax.sharding import NamedSharding

    c0 = pools.conv(layer)
    if pd_wire.is_jax_array(c0) and type(c0.sharding) is NamedSharding and any(ax == "tp" for ax in tuple(c0.sharding.spec)):
        return tp
    return 1


def _conv_tp_bytes(c0: Any, raw: bytes, cnt: int, tp: int, gdn: bool, pack: bool) -> bytes:
    if tp <= 1:
        return raw
    import numpy as np
    from rtp_llm.tpu.worker.models.kimi.config import pack_conv_pool_tp_order, unpack_conv_pool_tp_order

    fn = pack_conv_pool_tp_order if pack else unpack_conv_pool_tp_order
    arr = np.frombuffer(raw, dtype=_arr_np_dt(c0)).reshape((cnt,) + tuple(c0.shape[1:]))
    return np.ascontiguousarray(fn(arr, tp, gdn, xp=np)).tobytes()


def _bind_kda_blk(runner: Any, blk: int, slot: int) -> None:
    b, s = int(blk), int(slot)
    prev = runner._kda_blk_to_slot[b] if b in runner._kda_blk_to_slot else None
    if prev is not None and prev != s and prev in runner._kda_slot_to_blks:
        runner._kda_slot_to_blks[prev].discard(b)
    runner._kda_blk_to_slot[b] = s
    runner._kda_slot_to_blks.setdefault(s, set()).add(b)


def _release_kda_request(runner: Any, request_id: Any) -> bool:
    rk = str(request_id)
    sl = runner._kda_wire_book.pop(rk, None)
    if "_kda_prefill_lru" in dir(runner):
        runner._kda_prefill_lru.pop(rk, None)
    if sl is None:
        return False
    runner._kda_wire_meta.pop(rk, None)
    runner._kda_skip_zero_slots.discard(sl)
    runner._kda_churn_zero_slots.discard(sl)
    for b in runner._kda_slot_to_blks.pop(sl, ()):
        if (runner._kda_blk_to_slot[b] if b in runner._kda_blk_to_slot else None) == sl:
            runner._kda_blk_to_slot.pop(b, None)
    return True


def _unbind_kda_slot(runner: Any, sl: int) -> None:
    runner._kda_skip_zero_slots.discard(sl)
    runner._kda_churn_zero_slots.discard(sl)
    for b in runner._kda_slot_to_blks.pop(sl, ()):
        if (runner._kda_blk_to_slot[b] if b in runner._kda_blk_to_slot else None) == sl:
            runner._kda_blk_to_slot.pop(b, None)


def _materialize_staged_kda(runner: Any, pools: Any, slot: int, tail: int, row_blks: Sequence[int]) -> bool:
    import numpy as np

    staged = runner._kda_staged_linear
    layers = sorted(int(l) for l in pools.binding.kda_state.layers)
    if not any((tail, l) in staged for l in layers):
        return False
    gdn = bool(runner.pool_gdn_layout)
    idx = np.asarray([int(slot)], np.int32)
    tp = _active_tp(runner, pools, layers[0]) if layers else 1
    for l in layers:
        pair = staged[(tail, l)] if (tail, l) in staged else None
        if pair is not None:
            rc, cc = pools.recurrent(l), pools.conv(l)
            r_bytes = np.ascontiguousarray(np.swapaxes(pair[0], 1, 2) if gdn else pair[0]).tobytes()
            pools.replace_recurrent(l, pd_wire.write_device_blocks(rc, idx, r_bytes, count=1))
            ca = np.ascontiguousarray(pair[1] if gdn else pair[1].T)
            ca_raw = (bf16_wire.f32_to_bf16_u16(ca) if "bfloat16" in str(cc.dtype) else ca.astype(_arr_np_dt(cc), copy=False)).tobytes()
            pools.replace_conv(l, pd_wire.write_device_blocks(cc, idx, _conv_tp_bytes(cc, ca_raw, 1, tp, gdn, True), count=1))
    for b in set(row_blks) | {tail}:
        for l in layers:
            staged.pop((int(b), l), None)
    return True


def _evict_lru_prefill_slot(
    runner: Any,
    book: Dict[str, int],
    protected: Set[int],
    live_rks: Set[str],
    prefer_range: Optional[Tuple[int, int]] = None,
) -> Optional[int]:
    lru = runner._kda_prefill_lru if "_kda_prefill_lru" in dir(runner) else None

    def _in_range(sl: int) -> bool:
        return True if prefer_range is None else (prefer_range[0] <= sl < prefer_range[1])

    if type(lru) is OrderedDict:
        active_non_lru = {sl for rk, sl in book.items() if rk not in lru}
        for ev_rk, ev_sl in list(lru.items()):
            if (
                ev_rk not in live_rks
                and ev_sl not in protected
                and ev_sl not in active_non_lru
                and ev_sl > 0
                and _in_range(ev_sl)
            ):
                _release_kda_request(runner, ev_rk)
                runner._kda_churn_zero_slots.add(ev_sl)
                return int(ev_sl)
    return None


def _alloc_slot(
    runner: Any,
    book: Dict[str, int],
    extra: Set[int],
    bt: Sequence[int],
    *,
    cap_pr: Optional[int] = None,
    active: Optional[Set[int]] = None,
    allow_prefill_lru: bool = False,
    live_rks: Optional[Set[str]] = None,
) -> int:
    pools = _req_pools(runner)
    cap = int(pools.binding.kda_state.num_slots)
    used = set(book.values()) | set(runner._kda_blk_to_slot.values()) | set(extra) | {0}
    bal = active if active is not None else (set(book.values()) | set(extra))
    protected = set(extra) | (set(active) if active is not None else set())
    live_set = set() if live_rks is None else set(live_rks)
    pp = runner.parallel_plan
    is_dp_sharded = pp is not None and pp.mode_cfg.uses_dp and pp.kv_layout == "page_sharded" and int(pp.mode_cfg.decode_dp_size) > 1
    if is_dp_sharded:
        dp = int(pp.mode_cfg.decode_dp_size)
        nb = int(pools.binding.mla_latent.num_blocks)
        validate_sharded_pool_divisibility(dp, nb, num_slots=cap, pool_sharded=True, context="_alloc_slot")
        ppr, spr = nb // dp, cap // dp
        cnts = [sum(1 for s in bal if s > 0 and min(dp - 1, s // spr) == r) for r in range(dp)]
        pref_r = min(dp - 1, int(bt[0]) // ppr) if bt else -1
        order = (
            ([pref_r] if (pref_r >= 0 and (cap_pr is None or cnts[pref_r] < cap_pr)) else [])
            + ([r for r in range(dp) if cnts[r] < cap_pr] if cap_pr is not None else [])
            + sorted(range(dp), key=lambda x: (cnts[x], x))
        )
        for rk in dict.fromkeys(order):
            lo_s, hi_s = max(1, rk * spr), min(cap, (rk + 1) * spr)
            hit = next((s for s in range(lo_s, hi_s) if s not in used), None)
            if hit is not None:
                return hit
    hit = next((s for s in range(1, cap) if s not in used), None)
    if hit is not None:
        return hit
    if allow_prefill_lru:
        if is_dp_sharded and bt:
            dp = int(pp.mode_cfg.decode_dp_size)
            nb = int(pools.binding.mla_latent.num_blocks)
            rk0 = min(dp - 1, int(bt[0]) // max(1, nb // dp))
            ev0 = _evict_lru_prefill_slot(runner, book, protected, live_set, prefer_range=(max(1, rk0 * (cap // dp)), min(cap, (rk0 + 1) * (cap // dp))))
            if ev0 is not None:
                return ev0
        ev = _evict_lru_prefill_slot(runner, book, protected, live_set)
        if ev is not None:
            return ev
    raise RuntimeError(f"kimi kda_state slots exhausted (state_slots={cap})")


def resolve_kda_batch_inputs(runner: Any, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    if type(inputs) not in (dict, MappingProxyType):
        return inputs
    rids = batch_meta.explicit_row_request_ids(inputs)
    seq_lens = (inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else None) or ()
    cbt = inputs[INPUT_CACHE_BLOCK_TABLES] if INPUT_CACHE_BLOCK_TABLES in inputs else None
    n = len(seq_lens)
    cbt_lin = cbt["linear"] if (type(cbt) is dict and "linear" in cbt) else None
    lin_rows = [
        [int(b) for b in cbt_lin[i] if b is not None and int(b) >= 0]
        if (type(cbt_lin) in (list, tuple) and i < len(cbt_lin) and type(cbt_lin[i]) in (list, tuple))
        else []
        for i in range(n)
    ]
    tails = [batch_meta.cache_block_tail(inputs, "linear", i) for i in range(n)]
    if (all(r is None for r in rids) and all(t is None for t in tails)) or runner.pools is None:
        return dict(inputs)
    has_sl = KDA_STATE_SLOTS_INPUT in inputs
    book = runner._kda_wire_book
    pools = runner.pools
    cu_q = (inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else None) or ()
    tables = (inputs[INPUT_BLOCK_TABLES] if INPUT_BLOCK_TABLES in inputs else None) or ()
    churn = runner._kda_churn_zero_slots
    fresh_s = set(batch_meta.fresh_request_rows(inputs))
    mode_str = str(inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE)
    is_target_verify = bool(inputs[INPUT_IS_TARGET_VERIFY] if INPUT_IS_TARGET_VERIFY in inputs else False)
    is_prefill_only = (mode_str == MODE_PREFILL) and not is_target_verify
    live_rks = {str(r) for r in rids if r is not None}
    if not has_sl and (mode_str == MODE_DECODE or is_target_verify):
        if rids and all(r is not None for r in rids):
            for rk in [k for k in book if k not in live_rks]:
                _release_kda_request(runner, rk)
        elif any(lin_rows) and all(r is None for r in rids):
            live_blks = {b for row in lin_rows for b in row}
            book_slots = set(book.values())
            for sl_u in [s for s, bs in runner._kda_slot_to_blks.items() if s not in book_slots and not (bs & live_blks)]:
                _unbind_kda_slot(runner, sl_u)
    given = list((inputs[KDA_STATE_SLOTS_INPUT] if KDA_STATE_SLOTS_INPUT in inputs else None) or ()) if has_sl else []
    pp = runner.parallel_plan
    dp = int(pp.mode_cfg.decode_dp_size) if (pp is not None and pp.mode_cfg.uses_dp) else 1
    act_r = [r for r in rids if r is not None]
    cap_pr = ((len(act_r) + dp - 1) // dp) if (dp > 1 and sum(1 for r in act_r if str(r) not in book) >= dp) else None
    act_s = {book[str(r)] for r in act_r if str(r) in book}
    slots: List[Optional[int]] = []
    used_b: Set[int] = set()
    lru = runner._kda_prefill_lru if "_kda_prefill_lru" in dir(runner) else None
    for i in range(n):
        rid = rids[i] if i < len(rids) else None
        tail = tails[i]
        lb = lin_rows[i]
        is_fr = i in fresh_s
        if rid is None and tail is None:
            slots.append(None)
            continue
        rk = str(rid) if rid is not None else None
        bt = tuple(int(b) for b in (tables[i] if i < len(tables) else ()))
        if has_sl:
            if i >= len(given) or given[i] is None:
                continue
            sl = int(given[i])
            if not is_fr and tail is not None and _materialize_staged_kda(runner, pools, sl, tail, lb):
                runner._kda_skip_zero_slots.add(sl)
                churn.discard(sl)
        else:
            has_st = (not is_fr) and tail is not None and any((tail, int(l)) in runner._kda_staged_linear for l in pools.binding.kda_state.layers)
            sl_found = (book[rk] if rk in book else None) if rk is not None else None
            if sl_found is None and not is_fr and lb:
                sl_found = next((runner._kda_blk_to_slot[b] for b in reversed(lb) if b in runner._kda_blk_to_slot), None)
            if has_st:
                sl = (
                    _alloc_slot(
                        runner, book, used_b, bt, cap_pr=cap_pr, active=act_s, allow_prefill_lru=is_prefill_only, live_rks=live_rks
                    )
                    if (sl_found is None or sl_found in used_b)
                    else sl_found
                )
                _materialize_staged_kda(runner, pools, sl, tail, lb)
                runner._kda_skip_zero_slots.add(sl)
                churn.discard(sl)
            elif sl_found is None or (is_fr and sl_found in used_b):
                sl = _alloc_slot(
                    runner, book, used_b, bt, cap_pr=cap_pr, active=act_s, allow_prefill_lru=is_prefill_only, live_rks=live_rks
                )
                runner._kda_skip_zero_slots.discard(sl)
                if not is_fr and int(seq_lens[i]) > 0:
                    churn.add(sl)
            else:
                sl = sl_found
            slots.append(sl)
        if rk is not None:
            book[rk] = sl
            if type(lru) is OrderedDict:
                if is_prefill_only:
                    lru[rk] = sl
                    lru.move_to_end(rk)
                else:
                    lru.pop(rk, None)
            q_inc = (int(cu_q[i + 1]) - int(cu_q[i])) if i + 1 < len(cu_q) else 1
            runner._kda_wire_meta[rk] = (tail, int(seq_lens[i]) + q_inc)
        if tail is not None:
            _bind_kda_blk(runner, tail, sl)
        used_b.add(sl)
        act_s.add(sl)
    return dict(inputs) if has_sl else {**inputs, KDA_STATE_SLOTS_INPUT: slots}


def fresh_assignment_slots(inputs: Mapping[str, Any]) -> List[int]:
    mode_val = inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE
    sl_in = inputs[KDA_STATE_SLOTS_INPUT] if KDA_STATE_SLOTS_INPUT in inputs else None
    if mode_val != MODE_PREFILL or sl_in is None:
        return []
    sl = (inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else None) or []
    fr = set(batch_meta.fresh_request_rows(inputs))
    return [int(s) for i, s in enumerate(sl_in) if (i in fr or i >= len(sl)) and type(s) is int and int(s) >= 1]


def release_clear_fresh_slots(runner: Any, inputs: Mapping[str, Any]) -> List[int]:
    skip = runner._kda_skip_zero_slots
    churn = runner._kda_churn_zero_slots
    fresh: List[int] = []
    for s in fresh_assignment_slots(inputs):
        if s in skip:
            skip.discard(s)
        else:
            fresh.append(s)
    if churn:
        for s in sorted(churn):
            if s >= 1 and s not in fresh and s not in skip:
                fresh.append(s)
        churn.clear()
    if fresh and runner.pools is not None:
        runner.pools.zero_state_slots(fresh)
    runner._last_slot_release_clear = fresh
    return fresh
