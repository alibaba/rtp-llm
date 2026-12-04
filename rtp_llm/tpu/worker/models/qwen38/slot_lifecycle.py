# -*- coding: utf-8 -*-
"""Host-side slot/block lifecycle & LRU eviction for Qwen3.8 prefill/decode runners."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class SlotLifecycleConfig:
    """Configuration governing recurrent state slot capacity and prefill LRU eviction."""

    state_slots: int
    enable_prefill_lru_evict: bool

    def __post_init__(self) -> None:
        if type(self.state_slots) is not int or self.state_slots < 1:
            raise ValueError(f"state_slots must be int >= 1, got {self.state_slots!r}")


@dataclass(frozen=True)
class SlotBindingDelta:
    """Summary of slot bindings produced by a batch lifecycle transition."""

    bound_slots: Tuple[int, ...]
    unbound_slots: Tuple[int, ...]
    active_slots: Tuple[int, ...]


class SlotAssignMode(NamedTuple):
    """Regime-S (rank, 1-based lane) placement for a host slot ID."""

    slot_id: int
    rank: int
    lane: int


@dataclass
class SlotBookState:
    """Host-only mutable slot/block registry extracted from runner.py:83-87."""

    rec_rid_to_slot: Dict[str, int] = field(default_factory=dict)
    rec_meta: Dict[str, Tuple[Tuple[int, ...], int]] = field(default_factory=dict)
    blk_to_slot: Dict[Tuple[str, int], int] = field(default_factory=dict)
    slot_blks: Dict[int, Dict[str, int]] = field(default_factory=dict)
    slot_bt: Dict[int, Tuple[Tuple[int, ...], int]] = field(default_factory=dict)
    slot_lru: "OrderedDict[int, bool]" = field(default_factory=OrderedDict)


def make_slot_book_state() -> SlotBookState:
    """Create an empty SlotBookState registry."""
    return SlotBookState()


def touch_slot(state: SlotBookState, slot: int, *, is_prefill: bool) -> None:
    """Mark ``slot`` as most-recently-used in ``state.slot_lru`` (ignoring scratch slot 0)."""
    sl = int(slot)
    if sl <= 0:
        return
    state.slot_lru[sl] = bool(is_prefill)
    state.slot_lru.move_to_end(sl)


def unbind_slot(
    state: SlotBookState,
    slot: int,
    *,
    ple_history: Optional[Dict[int, List[int]]] = None,
) -> None:
    """Unbind ``slot`` from block maps, rid maps, LRU, and PLE history."""
    sl = int(slot)
    for tag, blk in state.slot_blks.pop(sl, {}).items():
        if (tag, blk) in state.blk_to_slot and state.blk_to_slot[(tag, blk)] == sl:
            state.blk_to_slot.pop((tag, blk), None)
    state.slot_bt.pop(sl, None)
    state.slot_lru.pop(sl, None)
    if ple_history is not None:
        ple_history.pop(sl, None)
    stale_rks = [rk for rk, mapped_sl in state.rec_rid_to_slot.items() if int(mapped_sl) == sl]
    for rk in stale_rks:
        state.rec_rid_to_slot.pop(rk, None)
        state.rec_meta.pop(rk, None)


def bind_slot_blocks(
    state: SlotBookState,
    slot: int,
    tails: Mapping[str, int],
    *,
    fresh: bool = False,
    ple_history: Optional[Dict[int, List[int]]] = None,
) -> Tuple[int, ...]:
    """Bind tail blocks to ``slot`` and unbind any superseded slot left with zero live blocks."""
    sl = int(slot)
    if fresh and ple_history is not None:
        ple_history.pop(sl, None)
    old = state.slot_blks[sl] if sl in state.slot_blks else {}
    cur = dict(old)
    for tag, old_blk in old.items():
        if (tag not in tails or tails[tag] != old_blk) and (tag, old_blk) in state.blk_to_slot and state.blk_to_slot[(tag, old_blk)] == sl:
            state.blk_to_slot.pop((tag, old_blk), None)
    superseded: List[int] = []
    for tag, raw_blk in tails.items():
        blk = int(raw_blk)
        prev_sl = state.blk_to_slot[(tag, blk)] if (tag, blk) in state.blk_to_slot else None
        if prev_sl is not None and int(prev_sl) != sl:
            prev_blks = state.slot_blks[int(prev_sl)] if int(prev_sl) in state.slot_blks else None
            if prev_blks is not None and tag in prev_blks and prev_blks[tag] == blk:
                prev_blks.pop(tag, None)
                if not prev_blks:
                    superseded.append(int(prev_sl))
        cur[tag] = blk
        state.blk_to_slot[(tag, blk)] = sl
    if cur:
        state.slot_blks[sl] = cur
    evicted: List[int] = []
    for old_sl in superseded:
        if old_sl not in evicted:
            unbind_slot(state, old_sl, ple_history=ple_history)
            evicted.append(old_sl)
    return tuple(evicted)


def alloc_rec_slot(
    state: SlotBookState,
    cfg: SlotLifecycleConfig,
    extra_used: Set[int],
    *,
    allow_lru_evict: bool,
    ple_history: Optional[Dict[int, List[int]]] = None,
    rank_range: Optional[Tuple[int, int]] = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Allocate a free slot in ``[1, state_slots)`` (or ``rank_range``), evicting LRU if allowed and full."""
    cap = int(cfg.state_slots)
    lo, hi = (max(1, int(rank_range[0])), min(cap, int(rank_range[1]))) if rank_range is not None else (1, cap)
    if lo >= hi:
        raise RuntimeError(f"qwen38 gdn_state slots exhausted (state_slots={cfg.state_slots}, range=[{lo},{hi}))")
    extra_set = {int(x) for x in extra_used}
    used = (
        {int(v) for v in state.rec_rid_to_slot.values()}
        | {int(k) for k in state.slot_blks}
        | {int(k) for k in state.slot_bt}
        | extra_set
    )
    free_sl = next((i for i in range(lo, hi) if i not in used), None)
    if free_sl is not None:
        return free_sl, ()
    if not (bool(allow_lru_evict) and bool(cfg.enable_prefill_lru_evict)):
        raise RuntimeError(f"qwen38 gdn_state slots exhausted (state_slots={cfg.state_slots}, range=[{lo},{hi}))")
    victim = next(
        (int(sl) for sl, is_pf in state.slot_lru.items() if is_pf and lo <= int(sl) < hi and int(sl) not in extra_set),
        None,
    )
    if victim is None:
        victim = next(
            (int(sl) for sl in state.slot_lru if lo <= int(sl) < hi and int(sl) not in extra_set),
            None,
        )
    if victim is None:
        victim = next(
            (i for i in range(lo, hi) if i in used and i not in extra_set),
            None,
        )
    if victim is None:
        raise RuntimeError(f"qwen38 gdn_state slots exhausted (state_slots={cfg.state_slots}, range=[{lo},{hi}))")
    unbind_slot(state, victim, ple_history=ple_history)
    return victim, (victim,)


def gc_inactive_slots(
    state: SlotBookState,
    *,
    is_partial: bool,
    is_decode_like: bool,
    rids: Sequence[Any],
    slots: Sequence[int],
    cbt_present: bool,
    ple_history: Optional[Dict[int, List[int]]] = None,
) -> SlotBindingDelta:
    """Unbind dropped slots ONLY when ``not is_partial and is_decode_like``."""
    bound = tuple(int(s) for s in slots)
    unbound: List[int] = []
    if (not is_partial) and is_decode_like:
        if rids and all(r is not None for r in rids):
            present = {str(r) for r in rids if r is not None}
            for rk in [k for k in state.rec_rid_to_slot if k not in present]:
                sl = state.rec_rid_to_slot.pop(rk)
                state.rec_meta.pop(rk, None)
                unbind_slot(state, sl, ple_history=ple_history)
                unbound.append(int(sl))
        elif cbt_present:
            keep = set(bound)
            for sl in [int(k) for k in list(state.slot_blks) if int(k) not in keep]:
                unbind_slot(state, sl, ple_history=ple_history)
                unbound.append(sl)
    active = tuple(
        sorted(
            {int(k) for k in state.slot_blks}
            | {int(v) for v in state.rec_rid_to_slot.values()}
            | {int(k) for k in state.slot_bt}
            | {s for s in bound if s > 0}
        )
    )
    return SlotBindingDelta(bound_slots=bound, unbound_slots=tuple(unbound), active_slots=active)


def release_request(
    state: SlotBookState,
    request_id: Any,
    *,
    ple_history: Optional[Dict[int, List[int]]] = None,
) -> bool:
    """Explicitly unbind and release all state associated with ``request_id``."""
    rk = str(request_id)
    sl = state.rec_rid_to_slot.pop(rk, None)
    if sl is None:
        return False
    state.rec_meta.pop(rk, None)
    unbind_slot(state, sl, ple_history=ple_history)
    return True


def find_l1_slot_for_row(
    state: SlotBookState,
    state_tags: Sequence[str],
    cbt: Any,
    row_idx: int,
    block_table: Sequence[int],
    seq_len: int,
    used: Set[int],
    *,
    is_dec: bool,
    exclude_tags: Set[str],
    allow_used: bool,
    cbt_candidates_fn: Any,
) -> Optional[int]:
    """Find an L1 cache slot matching row block tables or CBT tags, optionally allowing in-use slots for copy-forking."""
    slot_bt = state.slot_bt
    if type(cbt) is dict:
        for pass_unused in ((True, False) if allow_used else (True,)):
            hit = next(
                (
                    s0
                    for tag in state_tags
                    if tag not in exclude_tags
                    for b in cbt_candidates_fn(cbt, tag, row_idx, reverse=(tag != "linear"))
                    if (tag, int(b)) in state.blk_to_slot
                    and (s0 := state.blk_to_slot[(tag, int(b))]) is not None
                    and ((s0 not in used) if pass_unused else (s0 in used))
                    and (is_dec or s0 not in slot_bt or slot_bt[s0][1] == seq_len)
                ),
                None,
            )
            if hit is not None:
                return hit
    cands = [
        (s0 not in used, len(obt), s0)
        for s0, (obt, okv) in slot_bt.items()
        if (allow_used or s0 not in used) and obt and len(obt) <= len(block_table)
        and block_table[: len(obt)] == obt and okv == seq_len
    ]
    return max(cands)[2] if cands else None


def copy_unstaged_from_slot(
    runner: Any,
    src_sl: int,
    dst_sl: int,
    staged_tags: Set[str],
    np_mod: Any,
) -> bool:
    """Copy unstaged recurrent/PLE/indexer/rope slot state from L1 slot ``src_sl`` into ``dst_sl``."""
    s, d, st, rs = int(src_sl), int(dst_sl), runner._store, runner._decode_rs
    if s == d:
        return False
    if rs is not None and rs._stacked is not None and rs._layout is not None:
        with runner._rs_pool_lock:
            if s in rs._layout.slot_map:
                rs.adopt_to_store()
            if d in rs._layout.slot_map:
                rs.disengage()
    copied = False
    if "ple_ngram_ctx" not in staged_tags:
        runner._ple_history[d] = list(runner._ple_history[s]) if s in runner._ple_history else []
        if s not in runner._ple_history:
            runner._ple_history.pop(d, None)
        copied = True
    if st is None:
        return copied
    if "copy_slot_rows" in dir(st):
        return st.copy_slot_rows(
            s, d, copy_linear=("linear" not in staged_tags), copy_ple=("ple_conv_state" not in staged_tags),
            copy_ring=("indexer_state" not in staged_tags), copy_rope=("indexer_rope_positions" not in staged_tags),
        ) or copied
    for tag, tbls in (("linear", (st.gdn_recurrent, st.gdn_conv)), ("ple_conv_state", (st.ple_conv,)), ("indexer_state", (st.ring,))):
        if tag not in staged_tags:
            for tbl in tbls:
                for l in list(tbl):
                    tbl[l][d] = tbl[l][s]
                    copied = True
    if "indexer_rope_positions" not in staged_tags and 0 <= s < st.state_slots and 0 <= d < st.state_slots:
        st.open_blk_pos0[d] = np_mod.array(st.open_blk_pos0[s], dtype=np_mod.int32, copy=True)
        st.mrope_delta[d], st.has_mrope_delta[d] = np_mod.int32(int(st.mrope_delta[s])), bool(st.has_mrope_delta[s])
        copied = True
    return copied


__all__ = [
    "SlotAssignMode",
    "SlotBindingDelta",
    "SlotBookState",
    "SlotLifecycleConfig",
    "alloc_rec_slot",
    "bind_slot_blocks",
    "copy_unstaged_from_slot",
    "find_l1_slot_for_row",
    "gc_inactive_slots",
    "make_slot_book_state",
    "release_request",
    "touch_slot",
    "unbind_slot",
]
