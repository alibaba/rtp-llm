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
    alloc: Any = None,
    meta: Optional[Tuple[Tuple[int, ...], int]] = None,
) -> None:
    """Unbind ``slot`` from block maps, rid maps, LRU, PLE history, and optional RsAlloc."""
    sl = int(slot)
    for tag, blk in state.slot_blks.pop(sl, {}).items():
        if (tag, blk) in state.blk_to_slot and state.blk_to_slot[(tag, blk)] == sl:
            state.blk_to_slot.pop((tag, blk), None)
    bt_meta = state.slot_bt.pop(sl, None)
    state.slot_lru.pop(sl, None)
    if ple_history is not None:
        ple_history.pop(sl, None)
    stale_rks = [rk for rk, mapped_sl in state.rec_rid_to_slot.items() if int(mapped_sl) == sl]
    rid_meta: Optional[Tuple[Tuple[int, ...], int]] = None
    for rk in stale_rks:
        state.rec_rid_to_slot.pop(rk, None)
        popped_meta = state.rec_meta.pop(rk, None)
        if rid_meta is None and popped_meta is not None:
            rid_meta = popped_meta
    eff_meta = meta if meta is not None else (rid_meta if rid_meta is not None else bt_meta)
    if alloc is not None and eff_meta is not None:
        alloc.release_imported_slot(sl, eff_meta[0], eff_meta[1])


def bind_slot_blocks(
    state: SlotBookState,
    slot: int,
    tails: Mapping[str, int],
    *,
    fresh: bool = False,
    ple_history: Optional[Dict[int, List[int]]] = None,
    alloc: Any = None,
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
            unbind_slot(state, old_sl, ple_history=ple_history, alloc=alloc)
            evicted.append(old_sl)
    return tuple(evicted)


def alloc_rec_slot(
    state: SlotBookState,
    cfg: SlotLifecycleConfig,
    extra_used: Set[int],
    *,
    allow_lru_evict: bool,
    ple_history: Optional[Dict[int, List[int]]] = None,
    alloc: Any = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Allocate a free slot in ``[1, state_slots)``, evicting LRU if allowed and full."""
    cap = int(cfg.state_slots)
    extra_set = {int(x) for x in extra_used}
    used = (
        {int(v) for v in state.rec_rid_to_slot.values()}
        | {int(k) for k in state.slot_blks}
        | {int(k) for k in state.slot_bt}
        | extra_set
    )
    free_sl = next((i for i in range(1, cap) if i not in used), None)
    if free_sl is not None:
        return free_sl, ()
    if not (bool(allow_lru_evict) and bool(cfg.enable_prefill_lru_evict)):
        raise RuntimeError(f"qwen38 gdn_state slots exhausted (state_slots={cfg.state_slots})")
    victim = next(
        (int(sl) for sl, is_pf in state.slot_lru.items() if is_pf and 1 <= int(sl) < cap and int(sl) not in extra_set),
        None,
    )
    if victim is None:
        victim = next(
            (int(sl) for sl in state.slot_lru if 1 <= int(sl) < cap and int(sl) not in extra_set),
            None,
        )
    if victim is None:
        victim = next(
            (i for i in range(1, cap) if i in used and i not in extra_set),
            None,
        )
    if victim is None:
        raise RuntimeError(f"qwen38 gdn_state slots exhausted (state_slots={cfg.state_slots})")
    unbind_slot(state, victim, ple_history=ple_history, alloc=alloc)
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
    alloc: Any = None,
) -> SlotBindingDelta:
    """Unbind dropped slots ONLY when ``not is_partial and is_decode_like``."""
    bound = tuple(int(s) for s in slots)
    unbound: List[int] = []
    if (not is_partial) and is_decode_like:
        if rids and all(r is not None for r in rids):
            present = {str(r) for r in rids if r is not None}
            for rk in [k for k in state.rec_rid_to_slot if k not in present]:
                sl = state.rec_rid_to_slot.pop(rk)
                meta = state.rec_meta.pop(rk, None)
                unbind_slot(state, sl, ple_history=ple_history, alloc=alloc, meta=meta)
                unbound.append(int(sl))
        elif cbt_present:
            keep = set(bound)
            for sl in [int(k) for k in list(state.slot_blks) if int(k) not in keep]:
                unbind_slot(state, sl, ple_history=ple_history, alloc=alloc, meta=(state.slot_bt[sl] if sl in state.slot_bt else None))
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
    alloc: Any = None,
) -> bool:
    """Explicitly unbind and release all state associated with ``request_id``."""
    rk = str(request_id)
    sl = state.rec_rid_to_slot.pop(rk, None)
    if sl is None:
        return False
    meta = state.rec_meta.pop(rk, None)
    unbind_slot(state, sl, ple_history=ple_history, alloc=alloc, meta=meta)
    return True


__all__ = [
    "SlotAssignMode",
    "SlotBindingDelta",
    "SlotBookState",
    "SlotLifecycleConfig",
    "alloc_rec_slot",
    "bind_slot_blocks",
    "gc_inactive_slots",
    "make_slot_book_state",
    "release_request",
    "touch_slot",
    "unbind_slot",
]
