# -*- coding: utf-8 -*-
"""Standalone unit tests for Qwen3.8 slot lifecycle, prefill LRU eviction, and partial-batch GC."""
from __future__ import annotations

from typing import List, Tuple

import pytest

from rtp_llm.tpu.worker.models.qwen38 import slot_lifecycle as slc


class _FakeAlloc:
    def __init__(self) -> None:
        self.released: List[Tuple[int, Tuple[int, ...], int]] = []

    def release_imported_slot(self, slot: int, bt: Tuple[int, ...], kv_len: int) -> bool:
        self.released.append((int(slot), tuple(bt), int(kv_len)))
        return True


def test_prefill_100_plus_requests_lru_eviction_and_active_protection() -> None:
    """Simulate 120 prefill-only requests with state_slots=64; verify LRU eviction & active protection."""
    cfg = slc.SlotLifecycleConfig(state_slots=64, enable_prefill_lru_evict=True)
    state = slc.make_slot_book_state()
    ple_hist: dict[int, list[int]] = {}
    alloc = _FakeAlloc()

    evicted_log: List[Tuple[int, ...]] = []
    for i in range(120):
        rid = f"prefill_req_{i}"
        extra_used: set[int] = set()
        sl, evicted = slc.alloc_rec_slot(
            state,
            cfg,
            extra_used,
            allow_lru_evict=True,
            ple_history=ple_hist,
            alloc=alloc,
        )
        evicted_log.append(evicted)
        slc.bind_slot_blocks(
            state,
            sl,
            {"linear": i, "ple_conv_state": i, "indexer_state": i},
            fresh=True,
            ple_history=ple_hist,
            alloc=alloc,
        )
        state.rec_rid_to_slot[rid] = sl
        state.rec_meta[rid] = ((i,), 128)
        state.slot_bt[sl] = ((i,), 128)
        ple_hist[sl] = [1000 + i]
        slc.touch_slot(state, sl, is_prefill=True)

        # End-of-step prefill GC must NOT unbind the slot so post-forward kv_wire_read succeeds.
        delta = slc.gc_inactive_slots(
            state,
            is_partial=False,
            is_decode_like=False,
            rids=[rid],
            slots=[sl],
            cbt_present=True,
            ple_history=ple_hist,
            alloc=alloc,
        )
        assert delta.unbound_slots == ()
        assert sl in delta.bound_slots

        # Post-forward pd_kv_wire.kv_wire_read still resolves _blk_to_slot and touches LRU.
        assert ("linear", i) in state.blk_to_slot and state.blk_to_slot[("linear", i)] == sl
        assert ("ple_conv_state", i) in state.blk_to_slot and state.blk_to_slot[("ple_conv_state", i)] == sl
        slc.touch_slot(state, sl, is_prefill=True)

    assert all(ev == () for ev in evicted_log[:63])
    assert all(len(ev) == 1 for ev in evicted_log[63:])
    assert [ev[0] for ev in evicted_log[63:70]] == [1, 2, 3, 4, 5, 6, 7]
    assert len(state.rec_rid_to_slot) == 63
    assert len(state.slot_blks) == 63
    assert len(state.slot_bt) == 63
    assert len(state.slot_lru) == 63
    assert len(state.blk_to_slot) == 63 * 3
    assert len(alloc.released) == 120 - 63

    # Touching the current oldest slot moves it to MRU so the next slot becomes the victim.
    oldest = next(iter(state.slot_lru))
    second_oldest = list(state.slot_lru.keys())[1]
    slc.touch_slot(state, oldest, is_prefill=True)
    reused_sl, evicted_after_touch = slc.alloc_rec_slot(
        state,
        cfg,
        set(),
        allow_lru_evict=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert evicted_after_touch == (second_oldest,)
    assert reused_sl == second_oldest

    # Active batch extra_used slots must NEVER be evicted.
    slc.bind_slot_blocks(state, reused_sl, {"linear": 999})
    state.rec_rid_to_slot["req_999"] = reused_sl
    state.slot_bt[reused_sl] = ((999,), 128)
    slc.touch_slot(state, reused_sl, is_prefill=True)
    with pytest.raises(RuntimeError, match="exhausted"):
        slc.alloc_rec_slot(
            state,
            cfg,
            set(range(1, 64)),
            allow_lru_evict=True,
            ple_history=ple_hist,
            alloc=alloc,
        )


def test_gc_inactive_slots_preserves_partial_batch_and_prefill() -> None:
    """Verify omitted active slots stay bound when is_partial=True or is_decode_like=False."""
    state = slc.make_slot_book_state()
    alloc = _FakeAlloc()
    ple_hist: dict[int, list[int]] = {}
    for sl in (1, 2, 3, 4):
        rk = f"dec_{sl}"
        state.rec_rid_to_slot[rk] = sl
        state.rec_meta[rk] = ((sl + 10,), 64)
        state.slot_bt[sl] = ((sl + 10,), 64)
        slc.bind_slot_blocks(state, sl, {"linear": sl + 10})
        ple_hist[sl] = [sl]
        slc.touch_slot(state, sl, is_prefill=False)

    # Partial decode batch containing only dec_1 must keep dec_2..4 intact.
    d_part = slc.gc_inactive_slots(
        state,
        is_partial=True,
        is_decode_like=True,
        rids=["dec_1"],
        slots=[1],
        cbt_present=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert d_part.unbound_slots == ()
    assert d_part.active_slots == (1, 2, 3, 4)
    assert set(state.rec_rid_to_slot) == {"dec_1", "dec_2", "dec_3", "dec_4"}
    assert alloc.released == []

    # Non-decode-like (prefill) batch must also preserve omitted slots.
    d_pre = slc.gc_inactive_slots(
        state,
        is_partial=False,
        is_decode_like=False,
        rids=["dec_1"],
        slots=[1],
        cbt_present=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert d_pre.unbound_slots == ()
    assert set(state.rec_rid_to_slot) == {"dec_1", "dec_2", "dec_3", "dec_4"}

    # Full decode batch omitting dec_3 & dec_4 cleanly unbinds only slots 3 & 4.
    d_full = slc.gc_inactive_slots(
        state,
        is_partial=False,
        is_decode_like=True,
        rids=["dec_1", "dec_2"],
        slots=[1, 2],
        cbt_present=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert set(d_full.unbound_slots) == {3, 4}
    assert d_full.active_slots == (1, 2)
    assert set(state.rec_rid_to_slot) == {"dec_1", "dec_2"}
    assert ("linear", 13) not in state.blk_to_slot
    assert ("linear", 14) not in state.blk_to_slot
    assert {item[0] for item in alloc.released} == {3, 4}

    # Fallback cbt_present without explicit rids unbinds omitted slots only on non-partial decode.
    d_cbt_partial = slc.gc_inactive_slots(
        state,
        is_partial=True,
        is_decode_like=True,
        rids=[],
        slots=[1],
        cbt_present=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert d_cbt_partial.unbound_slots == ()
    d_cbt_full = slc.gc_inactive_slots(
        state,
        is_partial=False,
        is_decode_like=True,
        rids=[],
        slots=[1],
        cbt_present=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert d_cbt_full.unbound_slots == (2,)
    assert d_cbt_full.active_slots == (1,)


def test_chunked_prefill_slot_affinity_release_and_fresh_block_reuse() -> None:
    """Verify multi-chunk affinity, explicit release_request, and fresh=True superseded slot cleanup."""
    cfg = slc.SlotLifecycleConfig(state_slots=8, enable_prefill_lru_evict=True)
    state = slc.make_slot_book_state()
    ple_hist: dict[int, list[int]] = {}
    alloc = _FakeAlloc()

    # Chunk 0 -> Chunk 1 -> Chunk 2 share one slot without allocating extra slots.
    rid = "chunk_req"
    sl0, ev0 = slc.alloc_rec_slot(state, cfg, set(), allow_lru_evict=True, ple_history=ple_hist, alloc=alloc)
    assert sl0 == 1 and ev0 == ()
    for chunk_idx, kv_len in enumerate((4096, 8192, 12288)):
        sl = state.rec_rid_to_slot[rid] if rid in state.rec_rid_to_slot else sl0
        assert sl == 1
        slc.bind_slot_blocks(state, sl, {"linear": 100 + chunk_idx}, ple_history=ple_hist, alloc=alloc)
        state.rec_rid_to_slot[rid] = sl
        state.rec_meta[rid] = ((100 + chunk_idx,), kv_len)
        state.slot_bt[sl] = ((100 + chunk_idx,), kv_len)
        ple_hist[sl] = [chunk_idx]
        slc.touch_slot(state, sl, is_prefill=True)

    assert len(state.rec_rid_to_slot) == 1
    assert slc.release_request(state, rid, ple_history=ple_hist, alloc=alloc) is True
    assert slc.release_request(state, rid, ple_history=ple_hist, alloc=alloc) is False
    assert state.rec_rid_to_slot == {}
    assert state.rec_meta == {}
    assert state.blk_to_slot == {}
    assert state.slot_blks == {}
    assert state.slot_bt == {}
    assert len(state.slot_lru) == 0
    assert 1 not in ple_hist
    assert alloc.released[-1][0] == 1

    # fresh=True block reuse on slot 2 must unbind stale slot 1 when slot 1 has no other live blocks.
    state.rec_rid_to_slot["stale"] = 1
    state.rec_meta["stale"] = ((50,), 256)
    state.slot_bt[1] = ((50,), 256)
    slc.bind_slot_blocks(state, 1, {"linear": 50, "ple_conv_state": 50})
    ple_hist[1] = [77]
    slc.touch_slot(state, 1, is_prefill=True)

    ev_superseded = slc.bind_slot_blocks(
        state,
        2,
        {"linear": 50, "ple_conv_state": 50},
        fresh=True,
        ple_history=ple_hist,
        alloc=alloc,
    )
    assert ev_superseded == (1,)
    assert "stale" not in state.rec_rid_to_slot
    assert "stale" not in state.rec_meta
    assert 1 not in state.slot_bt
    assert 1 not in state.slot_blks
    assert 1 not in state.slot_lru
    assert 1 not in ple_hist
    assert state.blk_to_slot[("linear", 50)] == 2


def test_alloc_exhaustion_without_evict_and_misc_contracts() -> None:
    """Verify exhaustion errors when eviction disabled, SlotAssignMode, and scratch slot 0 guard."""
    with pytest.raises(ValueError, match="state_slots"):
        slc.SlotLifecycleConfig(state_slots=0, enable_prefill_lru_evict=True)

    cfg_no_evict = slc.SlotLifecycleConfig(state_slots=4, enable_prefill_lru_evict=False)
    cfg_evict = slc.SlotLifecycleConfig(state_slots=4, enable_prefill_lru_evict=True)
    state = slc.make_slot_book_state()
    for s in (1, 2, 3):
        sl, _ = slc.alloc_rec_slot(state, cfg_no_evict, set(), allow_lru_evict=True)
        assert sl == s
        state.rec_rid_to_slot[f"r{s}"] = sl
        slc.touch_slot(state, sl, is_prefill=True)

    # Scratch slot 0 is ignored by touch_slot.
    slc.touch_slot(state, 0, is_prefill=True)
    assert 0 not in state.slot_lru

    with pytest.raises(RuntimeError, match="exhausted"):
        slc.alloc_rec_slot(state, cfg_no_evict, set(), allow_lru_evict=True)
    with pytest.raises(RuntimeError, match="exhausted"):
        slc.alloc_rec_slot(state, cfg_evict, set(), allow_lru_evict=False)

    assign = slc.SlotAssignMode(slot_id=5, rank=2, lane=1)
    assert (assign.slot_id, assign.rank, assign.lane) == (5, 2, 1)
