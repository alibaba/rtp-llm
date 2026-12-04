# -*- coding: utf-8 -*-
"""Standalone unit tests for Qwen3.8 slot lifecycle, prefill LRU eviction, and partial-batch GC."""
from __future__ import annotations

from typing import List, Tuple

import pytest

from rtp_llm.tpu.worker.models.qwen38 import slot_lifecycle as slc


def test_prefill_100_plus_requests_lru_eviction_and_active_protection() -> None:
    """Simulate 120 prefill-only requests with state_slots=64; verify LRU eviction & active protection."""
    cfg = slc.SlotLifecycleConfig(state_slots=64, enable_prefill_lru_evict=True)
    state = slc.make_slot_book_state()
    ple_hist: dict[int, list[int]] = {}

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
        )
        evicted_log.append(evicted)
        slc.bind_slot_blocks(
            state,
            sl,
            {"linear": i, "ple_conv_state": i, "indexer_state": i},
            fresh=True,
            ple_history=ple_hist,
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
        )


def test_gc_inactive_slots_preserves_partial_batch_and_prefill() -> None:
    """Verify omitted active slots stay bound when is_partial=True or is_decode_like=False."""
    state = slc.make_slot_book_state()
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
    )
    assert d_part.unbound_slots == ()
    assert d_part.active_slots == (1, 2, 3, 4)
    assert set(state.rec_rid_to_slot) == {"dec_1", "dec_2", "dec_3", "dec_4"}

    # Non-decode-like (prefill) batch must also preserve omitted slots.
    d_pre = slc.gc_inactive_slots(
        state,
        is_partial=False,
        is_decode_like=False,
        rids=["dec_1"],
        slots=[1],
        cbt_present=True,
        ple_history=ple_hist,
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
    )
    assert set(d_full.unbound_slots) == {3, 4}
    assert d_full.active_slots == (1, 2)
    assert set(state.rec_rid_to_slot) == {"dec_1", "dec_2"}
    assert ("linear", 13) not in state.blk_to_slot
    assert ("linear", 14) not in state.blk_to_slot

    # Fallback cbt_present without explicit rids unbinds omitted slots only on non-partial decode.
    d_cbt_partial = slc.gc_inactive_slots(
        state,
        is_partial=True,
        is_decode_like=True,
        rids=[],
        slots=[1],
        cbt_present=True,
        ple_history=ple_hist,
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
    )
    assert d_cbt_full.unbound_slots == (2,)
    assert d_cbt_full.active_slots == (1,)


def test_chunked_prefill_slot_affinity_release_and_fresh_block_reuse() -> None:
    """Verify multi-chunk affinity, explicit release_request, and fresh=True superseded slot cleanup."""
    cfg = slc.SlotLifecycleConfig(state_slots=8, enable_prefill_lru_evict=True)
    state = slc.make_slot_book_state()
    ple_hist: dict[int, list[int]] = {}

    # Chunk 0 -> Chunk 1 -> Chunk 2 share one slot without allocating extra slots.
    rid = "chunk_req"
    sl0, ev0 = slc.alloc_rec_slot(state, cfg, set(), allow_lru_evict=True, ple_history=ple_hist)
    assert sl0 == 1 and ev0 == ()
    for chunk_idx, kv_len in enumerate((4096, 8192, 12288)):
        sl = state.rec_rid_to_slot[rid] if rid in state.rec_rid_to_slot else sl0
        assert sl == 1
        slc.bind_slot_blocks(state, sl, {"linear": 100 + chunk_idx}, ple_history=ple_hist)
        state.rec_rid_to_slot[rid] = sl
        state.rec_meta[rid] = ((100 + chunk_idx,), kv_len)
        state.slot_bt[sl] = ((100 + chunk_idx,), kv_len)
        ple_hist[sl] = [chunk_idx]
        slc.touch_slot(state, sl, is_prefill=True)

    assert len(state.rec_rid_to_slot) == 1
    assert slc.release_request(state, rid, ple_history=ple_hist) is True
    assert slc.release_request(state, rid, ple_history=ple_hist) is False
    assert state.rec_rid_to_slot == {}
    assert state.rec_meta == {}
    assert state.blk_to_slot == {}
    assert state.slot_blks == {}
    assert state.slot_bt == {}
    assert len(state.slot_lru) == 0
    assert 1 not in ple_hist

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

    # Rank-scoped allocation isolates slots strictly to [max(1, r*spr), (r+1)*spr) without spillover.
    r_state = slc.make_slot_book_state()
    r_cfg = slc.SlotLifecycleConfig(state_slots=8, enable_prefill_lru_evict=True)
    sl_r0, _ = slc.alloc_rec_slot(r_state, r_cfg, set(), allow_lru_evict=False, rank_range=(1, 4))
    sl_r1, _ = slc.alloc_rec_slot(r_state, r_cfg, {sl_r0}, allow_lru_evict=False, rank_range=(4, 8))
    assert 1 <= sl_r0 < 4 and 4 <= sl_r1 < 8
    with pytest.raises(RuntimeError, match="exhausted"):
        slc.alloc_rec_slot(r_state, r_cfg, {1, 2, 3}, allow_lru_evict=True, rank_range=(1, 4))


def test_runner_verify_rb_dropped_on_gc_evict_and_release_with_alloc_none() -> None:
    """Bug #1 regression: verify_rb slots must drop on GC, LRU evict, and release."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    from rtp_llm.tpu.protocol import INPUT_CACHE_BLOCK_TABLES, INPUT_MODE, MODE_DECODE
    from rtp_llm.tpu.worker.models.qwen38 import rs_rollback, runner as q38r

    def _mk_runner(state_slots: int, *, lru_evict: bool) -> q38r.Qwen38Runner:
        r = object.__new__(q38r.Qwen38Runner)
        r._staged_lock = threading.RLock()
        r._staged = {}
        r._store = None
        r._ple_history = {}
        r._slot_cfg = slc.SlotLifecycleConfig(state_slots=state_slots, enable_prefill_lru_evict=lru_evict)
        r._slot_book = slc.make_slot_book_state()
        r._rec_rid_to_slot = r._slot_book.rec_rid_to_slot
        r._blk_to_slot = r._slot_book.blk_to_slot
        r._rec_meta = r._slot_book.rec_meta
        r._decode_rs = SimpleNamespace(_verify_rb=rs_rollback.RsVerifyRollback())
        return r

    def _seed_rb(r: q38r.Qwen38Runner, slot_ids: Tuple[int, ...]) -> None:
        per = {
            sl: rs_rollback._SlotVerifyRec(19, 4, (10, 11, 12, 13), (5,), (1,), (0, 0, 0), 0, False, None)
            for sl in slot_ids
        }
        r._decode_rs._verify_rb._snap = (SimpleNamespace(), 4, 1, per, {}, None)

    r_gc = _mk_runner(4, lru_evict=False)
    sl1 = r_gc._alloc_rec_slot(set(), allow_lru_evict=False)
    sl2 = r_gc._alloc_rec_slot({sl1}, allow_lru_evict=False)
    assert (sl1, sl2) == (1, 2)
    r_gc._bind_slot_blocks(sl1, {"linear": 10})
    r_gc._bind_slot_blocks(sl2, {"linear": 20})
    r_gc._slot_book.rec_rid_to_slot["100"] = sl1
    r_gc._slot_book.rec_rid_to_slot["200"] = sl2
    _seed_rb(r_gc, (sl1, sl2))

    cbt = {"linear": [[20]]}
    r_gc.qwen38_config = SimpleNamespace(ngram_size=3)
    batch = SimpleNamespace(seq_lens=[19], partial_batch=False, block_tables=[[1]])
    with patch.object(q38r.pd_kv_wire, "staged_specs", return_value={}):
        slots_out, _, _, fzero, _ = r_gc._resolve_slots_locked(
            {INPUT_MODE: MODE_DECODE, "request_ids": [200], INPUT_CACHE_BLOCK_TABLES: cbt, "block_tables": [[1]], "seq_lens": [19]},
            batch,
        )
    assert slots_out == [sl2] and fzero == set()
    assert r_gc._decode_rs._verify_rb.pending_slots() == (sl2,)
    assert r_gc.release_request("200") is True
    assert r_gc._decode_rs._verify_rb.pending_slots() == ()

    r_ev = _mk_runner(3, lru_evict=True)
    s_a = r_ev._alloc_rec_slot(set(), allow_lru_evict=True)
    r_ev._bind_slot_blocks(s_a, {"linear": 1})
    r_ev._slot_book.rec_rid_to_slot["r_a"] = s_a
    slc.touch_slot(r_ev._slot_book, s_a, is_prefill=True)
    s_b = r_ev._alloc_rec_slot(set(), allow_lru_evict=True)
    r_ev._bind_slot_blocks(s_b, {"linear": 2})
    r_ev._slot_book.rec_rid_to_slot["r_b"] = s_b
    slc.touch_slot(r_ev._slot_book, s_b, is_prefill=True)
    _seed_rb(r_ev, (s_a, s_b))

    s_c = r_ev._alloc_rec_slot(set(), allow_lru_evict=True)
    assert s_c == s_a
    assert r_ev._decode_rs._verify_rb.pending_slots() == (s_b,)


def test_rs_verify_rollback_tok0_slots_preserves_ple_history_across_same_and_changed_layout() -> None:
    """Bug #1 regression: rd == 1 (tok0_slots) must preserve rec.token_ids[0] in _ple_history for both same_lay and replay."""
    from types import SimpleNamespace
    import numpy as np
    from rtp_llm.tpu.worker.models.qwen38 import rs_rollback

    class _FakeRs:
        def __init__(self, lay: SimpleNamespace, *, ngram_size: int) -> None:
            self._cfg = SimpleNamespace(ngram_size=ngram_size, indexer_compress_ratio=16, ple_layers=())
            self._xp = np
            self._store = SimpleNamespace(
                state_slots=4, open_blk_pos0=np.zeros((4, 3), dtype=np.int32),
                mrope_delta=np.zeros((4,), dtype=np.int32), has_mrope_delta=np.zeros((4,), dtype=bool), _by_kind={},
            )
            self._ple_history = {1: [999, 888]}
            self._layout, self._stacked, self._ple_on_device = lay, {}, False
            self._n, self._page_tokens, self._pad_page, self._kv_num_blocks = 1, 16, 0, 8
            self._live_map = dict(lay.slot_map)

        def ensure_weights_placed(self) -> None:
            return None

        def disengage(self) -> None:
            self._stacked = None
            self._layout = None

        def _engage(self, lay: object) -> None:
            self._layout = lay
            self._stacked = {}

        def _run_whole(self, *args, **kwargs) -> None:
            return None

        def adopt_to_store(self) -> None:
            return None

    lay_a = SimpleNamespace(n=1, bucket=1, local_slots=1, p0=0, tail_pages=1, rank_pages=1, prefix_pages=1, slot_map={1: (0, 0)})
    lay_b = SimpleNamespace(n=1, bucket=2, local_slots=2, p0=0, tail_pages=1, rank_pages=1, prefix_pages=1, slot_map={1: (0, 0)})

    rb1 = rs_rollback.RsVerifyRollback()
    rec = rs_rollback._SlotVerifyRec(19, 4, (30, 31, 32, 33), (10, 20), (1,), (0, 0, 0), 0, False, None)
    rb1._snap = (lay_a, 1, 1, {1: rec}, {}, {})
    rs1 = _FakeRs(lay_a, ngram_size=3)
    rb1.before_step(rs1, SimpleNamespace(seq_lens=[20], block_tables=[[1]]), [1], enumerating=False)
    assert rs1._ple_history[1] == [20, 30]

    rb2 = rs_rollback.RsVerifyRollback()
    rb2._snap = (lay_a, 1, 1, {1: rec}, {}, None)
    rs2 = _FakeRs(lay_b, ngram_size=3)
    rb2.before_step(rs2, SimpleNamespace(seq_lens=[20], block_tables=[[1]]), [1], enumerating=False)
    assert rs2._ple_history[1] == [20, 30]


def test_qwen38_read_lock_kv_wait_ready_and_strict_lock_order() -> None:
    """Verify Qwen38Runner read_lock, kv_wait_ready under _rs_pool_lock, and deadlock-free _staged_lock -> _rs_pool_lock order."""
    import concurrent.futures
    import threading
    from types import SimpleNamespace
    import numpy as np
    from rtp_llm.tpu.worker import server_helpers as sh
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg, pd_kv_wire, runner as q38r

    r = q38r.Qwen38Runner.__new__(q38r.Qwen38Runner)
    r._staged_lock, r._rs_pool_lock = threading.RLock(), threading.RLock()
    r._pd_adapter, r._decode_rs, r._prefill_spmd, r._store = None, None, None, None
    r._mtp_device_obj = None
    r.config = {"ssm_state_dtype": "float32", "conv_state_dtype": "bfloat16"}
    r.qwen38_config = SimpleNamespace(
        gdn_layers=(0,), ple_layers=(), full_attn_layers=(1,), ngram_size=2, eos_token_id=0,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_conv_kernel_dim=3, gdn_conv_dim=24, indexer_compress_ratio=4, indexer_head_dim=8,
        ple_conv_state_len=2, hc_dim=8,
    )
    r.kv_num_blocks, r.kv_page_tokens, r.state_slots = 4, 4, 4
    r._slot_book = slc.make_slot_book_state()
    r._slot_cfg = slc.SlotLifecycleConfig(state_slots=4, enable_prefill_lru_evict=True)
    r._rec_rid_to_slot, r._rec_meta = r._slot_book.rec_rid_to_slot, r._slot_book.rec_meta
    r._blk_to_slot, r._slot_blks, r._slot_bt = r._slot_book.blk_to_slot, r._slot_book.slot_blks, r._slot_book.slot_bt
    r._staged = {t: {} for t in pd_kv_wire._STATE_TAGS}
    r._ple_history = {}

    kv_arr = [np.zeros((4, 4, 2, 4), dtype=np.float32), np.zeros((4, 4, 2, 4), dtype=np.float32)]
    idx_arr = np.zeros((4, 1, 8), dtype=np.float32)
    rec_arr = np.zeros((4, 2, 4, 4), dtype=np.float32)
    conv_arr = np.zeros((4, 24, 2), dtype=np.float32)
    ready_calls: list[int] = []

    class _ReadyArr:
        def __init__(self, inner: np.ndarray) -> None:
            self._inner = inner
            self.shape, self.dtype = inner.shape, inner.dtype
        def __getitem__(self, idx): return self._inner[idx]
        def block_until_ready(self) -> None:
            ready_calls.append(1)
            assert r._rs_pool_lock._is_owned()

    r.pools = SimpleNamespace(
        kv_num_blocks=4, _kv={1: 1}, _indexer={1: 1},
        kv=lambda _l: tuple(kv_arr), replace_kv=lambda _l, k, v: kv_arr.__setitem__(slice(None), [k, v]),
        indexer=lambda _l: _ReadyArr(idx_arr), replace_indexer=lambda _l, a: None,
        recurrent=lambda _l: rec_arr, conv=lambda _l: conv_arr,
    )
    r._sync_store_to_pools = lambda **_kw: None
    r._sync_pools_to_store = lambda *_a, **_kw: None

    adp = r._pd_kv_wire_adapter()
    for tag in (qcfg.TAG_QSA_KV, qcfg.TAG_INDEXER_K):
        assert adp._descs[tag].read_lock is not None
        assert adp._descs[tag].write_lock is not None

    sh._sync_kv_write_completion(r, [1], qcfg.TAG_INDEXER_K)
    assert len(ready_calls) == 1

    errors: list[BaseException] = []

    def _slot_side() -> None:
        try:
            for _ in range(40):
                with r._staged_lock:
                    with r._rs_pool_lock:
                        r._sync_store_to_pools()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _wire_side() -> None:
        try:
            for _ in range(40):
                raw = pd_kv_wire.kv_wire_read(r, [0], [0], "linear")
                assert len(raw) > 0
                r.kv_wait_ready([1], tag=qcfg.TAG_INDEXER_K)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for f in [ex.submit(_slot_side), ex.submit(_wire_side), ex.submit(_slot_side), ex.submit(_wire_side)]:
            f.result(timeout=10.0)
    assert not errors, errors


def test_qwen38_kv_write_after_decode_rs_engage_no_deleted_array(tmp_path: Path) -> None:
    """Regression: overlapping kv_write after decode_rs engage must not hit deleted-array RuntimeError or clobber."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import require_jax
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CU_SEQLENS,
        INPUT_MODE, INPUT_POSITIONS, INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import runner as q38r
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_kv_dis"), cfg, seed=191)
    tags = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        rcfg = qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=False, segment_rs=2, segment_rs_ep=True,
            segment_rs_pool=True, segment_rs_alloc=False, decode_buckets=[2],
        )
        rcfg["pools"] = {k: dict(v) for k, v in rcfg["pools"].items()}
        rcfg["pools"]["qsa_kv"].update({"num_blocks": 32, "page_size": 4})
        rcfg["pools"]["indexer_k"]["num_blocks"] = 32
        r = q38r.Qwen38Runner(rcfg)
        r.init()
        r._decode_rs.warmup((2,), q_ladder=(1,), capture_aux_modes=(False,))

        cbt = {t: [[1], [2]] for t in tags}
        r.forward({
            INPUT_TOKEN_IDS: [1, 2, 3, 4], INPUT_POSITIONS: [0, 1, 0, 1], INPUT_SEQ_LENS: [0, 0],
            INPUT_Q_LENS: [2, 2], INPUT_CU_SEQLENS: [0, 2, 4], INPUT_BLOCK_TABLES: [[1], [17]],
            INPUT_CACHE_BLOCK_TABLES: cbt, INPUT_REQUEST_IDS: [11, 12], INPUT_MODE: MODE_PREFILL,
        })
        r.forward({
            INPUT_TOKEN_IDS: [5, 6], INPUT_POSITIONS: [2, 2], INPUT_SEQ_LENS: [2, 2],
            INPUT_Q_LENS: [1, 1], INPUT_CU_SEQLENS: [0, 1, 2], INPUT_BLOCK_TABLES: [[1], [17]],
            INPUT_CACHE_BLOCK_TABLES: cbt, INPUT_REQUEST_IDS: [11, 12], INPUT_MODE: MODE_DECODE,
        })
        assert r._decode_rs._stacked is not None
        dis0 = r._decode_rs._disengages

        blob_qsa = r.kv_read([17], None, tag="qsa_kv")
        blob_idx = r.kv_read([17], None, tag="indexer_kv")
        assert r.kv_write([10], None, blob_qsa, tag="qsa_kv") == len(blob_qsa)
        assert r._decode_rs._disengages == dis0
        assert r.kv_write([1], None, blob_qsa, tag="qsa_kv") == len(blob_qsa)
        assert r.kv_write([1], None, blob_idx, tag="indexer_kv") == len(blob_idx)
        assert r._decode_rs._disengages == dis0 + 1
        assert r.kv_read([1], None, tag="qsa_kv") == blob_qsa
        assert r.kv_read([1], None, tag="indexer_kv") == blob_idx


def test_qwen38_pd_q1_vs_q4_target_verify_8dev_parity(tmp_path: Path) -> None:
    """8-device CPU-JAX PD prefill->wire->decode parity: Q=4 TargetVerify matches Q=1 across 4 repeats."""
    from unittest.mock import patch
    import numpy as np
    import _qwen_test_ckpt as qck
    from _test_helpers import require_jax
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_COMPUTE_LM_HEAD,
        INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE,
        INPUT_POSITIONS, INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS,
        INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL, OUTPUT_SAMPLED_TOKENS,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import runner as q38r
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    require_jax(8)
    all_tags = ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
    cfg = qck.q38_config(num_attention_heads=8, num_key_value_heads=2, linear_num_key_heads=8, linear_num_value_heads=8, shared_expert_intermediate_size=32)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_pd_q4"), cfg, seed=20261028)
    pools = {"gdn_state": {"slots": 16}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 16}, "draft_kv": {"num_blocks": 64}}

    def _dec_i32(w: object) -> np.ndarray:
        raw, _, shp = w
        return np.frombuffer(bytes(raw), dtype=np.int32).reshape(tuple(shp))

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        common = {"model_path": ckpt, "pools": pools, "prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16], "ple_placement": "tpu", "mtp_num_blocks": 64, "reuse_cache": False, "decode_buckets": [1, 8], "segment_rs": 8, "segment_rs_pool": True, "segment_rs_alloc": False}
        pf_r, dec_r = q38r.Qwen38Runner({**common, "pd_role": "prefill"}), q38r.Qwen38Runner({**common, "pd_role": "decode"})
        pf_r.init()
        dec_r.init()
        prompt = [10, 20, 30, 40, 50, 60, 70, 80]

        def _import(rid: int, blk: int, sblk: int) -> None:
            cbt = {t: [[sblk]] for t in all_tags}
            pf_r.forward({INPUT_TOKEN_IDS: prompt, INPUT_SEQ_LENS: [0], INPUT_CU_SEQLENS: [0, len(prompt)], INPUT_BLOCK_TABLES: [[blk]], INPUT_CACHE_BLOCK_TABLES: cbt, INPUT_REQUEST_IDS: [rid], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: True})
            for tag in ("qsa_kv", "indexer_kv", *all_tags):
                b_ids = [blk] if tag in ("qsa_kv", "indexer_kv") else [sblk]
                dec_r.kv_write(b_ids, None, pf_r.kv_read(b_ids, None, tag=tag), tag=tag)

        for i in range(5):
            _import(100 + i, 1 + i, 10 + i)

        q1_toks, cur = [], 5
        for step in range(4):
            res = dec_r.forward({INPUT_TOKEN_IDS: [cur], INPUT_SEQ_LENS: [len(prompt) + step], INPUT_CU_SEQLENS: [0, 1], INPUT_POSITIONS: [len(prompt) + step], INPUT_Q_LENS: [1], INPUT_BLOCK_TABLES: [[1]], INPUT_CACHE_BLOCK_TABLES: {t: [[10]] for t in all_tags}, INPUT_REQUEST_IDS: [100], INPUT_MODE: MODE_DECODE, INPUT_COMPUTE_LM_HEAD: True, INPUT_RETURN_SAMPLED_TOKENS: True})
            cur = int(_dec_i32(res[OUTPUT_SAMPLED_TOKENS]).reshape(-1)[0])
            q1_toks.append(cur)

        tv_in = [5] + q1_toks[:3]
        for i in range(1, 5):
            res = dec_r.forward({INPUT_TOKEN_IDS: tv_in, INPUT_SEQ_LENS: [len(prompt)], INPUT_CU_SEQLENS: [0, 4], INPUT_POSITIONS: [len(prompt) + k for k in range(4)], INPUT_Q_LENS: [4], INPUT_BLOCK_TABLES: [[1 + i]], INPUT_CACHE_BLOCK_TABLES: {t: [[10 + i]] for t in all_tags}, INPUT_REQUEST_IDS: [100 + i], INPUT_MODE: MODE_PREFILL, INPUT_IS_TARGET_VERIFY: True, INPUT_COMPUTE_LM_HEAD: True, INPUT_RETURN_SAMPLED_TOKENS: True})
            assert _dec_i32(res[OUTPUT_SAMPLED_TOKENS]).reshape(-1).tolist() == q1_toks

        _import(106, 7, 16)
        _import(107, 5, 17)
        assert dec_r.release_request("104") is True


def test_qwen38_staged_resolution_all_tags_and_never_pop_unmaterialized() -> None:
    """Bug #2 unit check: resolve all 5 staged_specs tags against _staged, decode continuations, and never pop unmaterialized."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    from rtp_llm.tpu.protocol import INPUT_CACHE_BLOCK_TABLES, INPUT_MODE, MODE_DECODE
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire, pool_sharding, runner as q38r

    r = q38r.Qwen38Runner.__new__(q38r.Qwen38Runner)
    r._staged_lock, r._rs_pool_lock = threading.RLock(), threading.RLock()
    r._decode_rs, r._ple_history = None, {}
    r.qwen38_config = SimpleNamespace(gdn_layers=(0, 1), ple_layers=(2,), full_attn_layers=(3,))
    r._slot_book = slc.make_slot_book_state()
    r._rec_rid_to_slot, r._blk_to_slot, r._slot_blks = r._slot_book.rec_rid_to_slot, r._slot_book.blk_to_slot, r._slot_book.slot_blks
    r._staged = {t: {} for t in pd_kv_wire._STATE_TAGS}
    r._store = SimpleNamespace(
        state_slots=8,
        gdn_recurrent={0: np.zeros((8, 2, 4, 4), np.float32), 1: np.zeros((8, 2, 4, 4), np.float32)},
        gdn_conv={0: np.zeros((8, 12, 3), np.float32), 1: np.zeros((8, 12, 3), np.float32)},
        ple_conv={2: np.zeros((8, 16, 3), np.float32)},
        ring={3: np.zeros((8, 2, 8), np.float32)},
        open_blk_pos0=np.zeros((8, 3), np.int32),
        mrope_delta=np.zeros((8,), np.int32),
        has_mrope_delta=np.zeros((8,), np.bool_),
    )

    rec_val, conv_val = np.full((2, 4, 4), 1.5, np.float32), np.full((12, 3), -2.0, np.float32)
    r._staged["linear"][(12, 0)] = (rec_val.copy(), conv_val.copy())
    r._staged["linear"][(12, 1)] = (rec_val.copy(), conv_val.copy())
    r._staged["linear"][(13, 0)] = (rec_val.copy(), conv_val.copy())
    r._staged["ple_conv_state"][(12, 2)] = np.full((16, 3), 0.75, np.float32)
    r._staged["ple_ngram_ctx"][12] = [7, 8]
    r._staged["indexer_state"][(12, 3)] = np.full((2, 8), 0.25, np.float32)
    r._staged["indexer_rope_positions"][(12, 3)] = np.asarray([[5, 5, 5], [0, 0, pd_kv_wire._MROPE_TAG_MAGIC]], np.int32)
    cbt = {
        "linear": [[10, 11, 12, 13, 14, 15]],
        "ple_conv_state": [[10, 12, 0, 0]],
        "ple_ngram_ctx": [[12, 0, 0, 0]],
        "indexer_state": [[12, 0, 0, 0]],
        "indexer_rope_positions": [[12, 0, 0, 0]],
    }
    inp = {INPUT_MODE: MODE_DECODE, INPUT_CACHE_BLOCK_TABLES: cbt}
    tails, has_staged = pd_kv_wire.resolve_row_state_blocks(r, inp, 0, {"linear": 15}, fresh=False, is_decode=True, rid_key="1")
    assert has_staged is True and all(tails[t] == 12 for t in pd_kv_wire._STATE_TAGS)

    with patch.object(pool_sharding, "batch_scatter_staged_groups", side_effect=RuntimeError("boom")):
        try:
            pd_kv_wire.materialize_staged(r, 1, {"linear": 15}, inp, 0)
        except RuntimeError:
            pass
    assert (12, 0) in r._staged["linear"] and (13, 0) in r._staged["linear"]
    assert (12, 2) in r._staged["ple_conv_state"] and 12 in r._staged["ple_ngram_ctx"]
    assert (12, 3) in r._staged["indexer_state"] and (12, 3) in r._staged["indexer_rope_positions"]

    r._store.ple_conv.clear()
    assert pd_kv_wire.materialize_staged(r, 1, {"linear": 15}, inp, 0) is True
    assert np.allclose(r._store.gdn_recurrent[0][1], 1.5) and np.allclose(r._store.gdn_conv[0][1], -2.0)
    assert np.allclose(r._store.ring[3][1], 0.25) and r._ple_history[1] == [7, 8]
    assert r._store.open_blk_pos0[1].tolist() == [5, 5, 5]
    assert (12, 0) not in r._staged["linear"] and (13, 0) not in r._staged["linear"]
    assert 12 not in r._staged["ple_ngram_ctx"] and (12, 3) not in r._staged["indexer_state"]
    assert (12, 2) in r._staged["ple_conv_state"]

    r._staged["ple_conv_state"].clear()
    slc.bind_slot_blocks(r._slot_book, 1, tails)
    r._rec_rid_to_slot["1"] = 1
    tails_cont, has_cont = pd_kv_wire.resolve_row_state_blocks(r, inp, 0, {"linear": 15}, fresh=False, is_decode=True, rid_key="1")
    assert has_cont is False and tails_cont["linear"] == 12
    tails_fb, _ = pd_kv_wire.resolve_row_state_blocks(
        r, {INPUT_MODE: MODE_DECODE, INPUT_CACHE_BLOCK_TABLES: {"linear": [[21, 22, 23, 24]]}},
        0, {"linear": 24}, fresh=False, is_decode=True, rid_key="999",
    )
    assert tails_fb["linear"] == 21


def test_qwen38_bug2_mtp_linear_replay_reuse_cache_decode_materialize(tmp_path: Path) -> None:
    """Bug #2 E2E regression: reuse_cache=1 + MTP ON (4 linear replay blocks) materializes nonzero rec/conv on DECODE."""
    from unittest.mock import patch
    import numpy as np
    import _qwen_test_ckpt as qck
    from _test_helpers import cos_sim, require_jax
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_COMPUTE_LM_HEAD,
        INPUT_CU_SEQLENS, INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_POSITIONS,
        INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS,
        MODE_DECODE, MODE_PREFILL, OUTPUT_SAMPLED_TOKENS,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire, runner as q38r
    from rtp_llm.tpu.worker.runtime import bf16_wire
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    require_jax(4)
    all_tags = pd_kv_wire._STATE_TAGS
    cfg = qck.q38_config(num_attention_heads=4, num_key_value_heads=2, linear_num_key_heads=2, linear_num_value_heads=4, shared_expert_intermediate_size=32)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_bug2"), cfg, seed=20261204)
    pools = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 32, "page_size": 16}, "indexer_k": {"num_blocks": 32}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}}
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        common = {
            "model_path": ckpt, "pools": pools, "prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16],
            "ple_placement": "tpu", "mtp_num_blocks": 32, "reuse_cache": True, "decode_buckets": [2],
            "segment_rs": 2, "segment_rs_ep": True, "segment_rs_pool": True, "segment_rs_alloc": False,
        }
        pf_r = q38r.Qwen38Runner({**common, "pd_role": "prefill", "device_indices": [0, 1]})
        dec_r = q38r.Qwen38Runner({**common, "pd_role": "decode", "device_indices": [2, 3]})
        pf_r.init()
        dec_r.init()
        prompt = [10, 20, 30, 40, 50, 60]

        def _export_to_decode(rid: int, kv_blk: int, st_blk: int) -> Dict[str, Any]:
            pf_cbt = {t: [[st_blk]] for t in all_tags}
            pf_r.forward({
                INPUT_TOKEN_IDS: prompt, INPUT_SEQ_LENS: [0], INPUT_CU_SEQLENS: [0, len(prompt)],
                INPUT_BLOCK_TABLES: [[kv_blk]], INPUT_CACHE_BLOCK_TABLES: pf_cbt,
                INPUT_REQUEST_IDS: [rid], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: True,
            })
            for tag in ("qsa_kv", "indexer_kv", *all_tags):
                b_ids = [kv_blk] if tag in ("qsa_kv", "indexer_kv") else [st_blk]
                dec_r.kv_write(b_ids, None, pf_r.kv_read(b_ids, None, tag=tag), tag=tag)
            return {t: ([[st_blk, st_blk + 1, st_blk + 2, st_blk + 3]] if t == "linear" else [[st_blk, 0, 0, 0]]) for t in all_tags}

        def _dec_hidden(resp: Dict[str, Any]) -> np.ndarray:
            raw, _, shp = resp["hidden_states"]
            return bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(bytes(raw), shp))

        dec_outs: List[Tuple[int, np.ndarray]] = []
        gdn_l0 = int(dec_r.qwen38_config.gdn_layers[0])
        for req_i, (rid, kv_blk, lin_base) in enumerate(((100, 1, 1), (101, 2, 5), (102, 3, 9))):
            dec_cbt = _export_to_decode(rid, kv_blk, lin_base)
            exp_rec, exp_conv = (np.asarray(v, np.float32).copy() for v in dec_r._staged["linear"][(lin_base, gdn_l0)])
            assert np.any(exp_rec != 0.0) and np.any(exp_conv != 0.0)
            dec_in = {
                INPUT_TOKEN_IDS: [77], INPUT_SEQ_LENS: [len(prompt)], INPUT_CU_SEQLENS: [0, 1],
                INPUT_POSITIONS: [len(prompt)], INPUT_Q_LENS: [1], INPUT_BLOCK_TABLES: [[kv_blk]],
                INPUT_CACHE_BLOCK_TABLES: dec_cbt, INPUT_REQUEST_IDS: [rid], INPUT_MODE: MODE_DECODE,
                INPUT_COMPUTE_LM_HEAD: True, INPUT_RETURN_SAMPLED_TOKENS: True,
            }
            orig_mat = pd_kv_wire.materialize_staged
            mat_snaps: List[Tuple[int, np.ndarray, np.ndarray, bool]] = []

            def _spy_mat(runner: Any, sl: int, tails: Any, inputs: Any, row_idx: int) -> bool:
                ok = orig_mat(runner, sl, tails, inputs, row_idx)
                rs = runner._decode_rs
                ds = rs is not None and rs._stacked is not None and rs._layout is not None and sl in rs._layout.slot_map
                if ds:
                    rk, j = rs._layout.slot_map[sl]
                    r_arr = np.asarray(rs._stacked[("gdn_recurrent", gdn_l0)][rk, j], np.float32)
                    c_arr = np.asarray(rs._stacked[("gdn_conv", gdn_l0)][rk, j], np.float32)
                else:
                    r_arr = np.asarray(runner._store.gdn_recurrent[gdn_l0][sl], np.float32)
                    c_arr = np.asarray(runner._store.gdn_conv[gdn_l0][sl], np.float32)
                mat_snaps.append((sl, r_arr, c_arr, ds))
                return ok

            with patch.object(pd_kv_wire, "materialize_staged", side_effect=_spy_mat):
                res = dec_r.forward(dec_in)
            assert len(mat_snaps) == 1
            sl_used, got_rec, got_conv, was_direct = mat_snaps[0]
            assert np.any(got_rec != 0.0) and np.any(got_conv != 0.0)
            assert np.allclose(got_rec, exp_rec, atol=1e-4, rtol=1e-4)
            assert np.allclose(got_conv, exp_conv, atol=1e-2, rtol=1e-2)
            assert all(not dec_r._staged[t] for t in all_tags)
            if req_i == 2:
                assert was_direct is True
            tok = int(np.frombuffer(bytes(res[OUTPUT_SAMPLED_TOKENS][0]), dtype=np.int32).reshape(-1)[0])
            dec_outs.append((tok, _dec_hidden(res)))

        assert len({t for t, _ in dec_outs}) == 1
        assert cos_sim(dec_outs[0][1], dec_outs[2][1]) >= 0.99999
        np.testing.assert_allclose(dec_outs[0][1], dec_outs[2][1], atol=1e-4, rtol=1e-4)

        cbt4 = _export_to_decode(103, 4, 13)
        exp4_rec, exp4_conv = (np.asarray(v, np.float32).copy() for v in dec_r._staged["linear"][(13, gdn_l0)])
        dec_inp4 = {
            INPUT_TOKEN_IDS: [77], INPUT_SEQ_LENS: [len(prompt)], INPUT_CU_SEQLENS: [0, 1],
            INPUT_POSITIONS: [len(prompt)], INPUT_Q_LENS: [1], INPUT_BLOCK_TABLES: [[4]],
            INPUT_CACHE_BLOCK_TABLES: cbt4, INPUT_REQUEST_IDS: [103], INPUT_MODE: MODE_DECODE,
        }
        sl4 = dec_r._resolve_slots(dec_inp4, dec_r._build_segment_batch(dec_inp4, MODE_DECODE))[0][0]
        assert dec_r._decode_rs._stacked is not None and sl4 in dec_r._decode_rs._layout.slot_map
        dec_r._decode_rs.disengage()
        assert np.allclose(np.asarray(dec_r._store.gdn_recurrent[gdn_l0][sl4], np.float32), exp4_rec, atol=1e-4, rtol=1e-4)
        assert np.allclose(np.asarray(dec_r._store.gdn_conv[gdn_l0][sl4], np.float32), exp4_conv, atol=1e-2, rtol=1e-2)


def test_qwen38_partial_l1_l2_staging_preserves_unstaged_and_matches_cold(tmp_path: Path) -> None:
    """Partial L1/L2 staging ('linear' staged, group_set=0 in L1/prefix_ckpt) preserves ple/ring/rope and matches cold."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import _qwen_test_ckpt as qck
    from _test_helpers import cos_sim, require_jax
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CU_SEQLENS,
        INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_POSITIONS, INPUT_Q_LENS,
        INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_PREFILL,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire, prefix_ckpt, runner as q38r
    from rtp_llm.tpu.worker.runtime import bf16_wire
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    r = object.__new__(q38r.Qwen38Runner)
    r._staged_lock, r._rs_pool_lock = threading.RLock(), threading.RLock()
    r._decode_rs, r._prefill_spmd, r.pools, r._seg_weights, r._ple_history = None, None, None, None, {1: [42, 43]}
    r.kv_page_tokens = 128
    r.qwen38_config = SimpleNamespace(gdn_layers=(0,), ple_layers=(1,), full_attn_layers=(2,), indexer_compress_ratio=16)
    r._slot_cfg = slc.SlotLifecycleConfig(state_slots=6, enable_prefill_lru_evict=True)
    r._slot_book = slc.make_slot_book_state()
    r._rec_rid_to_slot, r._rec_meta = r._slot_book.rec_rid_to_slot, r._slot_book.rec_meta
    r._blk_to_slot, r._slot_blks, r._slot_bt = r._slot_book.blk_to_slot, r._slot_book.slot_blks, r._slot_book.slot_bt
    r._staged = {t: {} for t in pd_kv_wire._STATE_TAGS}
    r._preserve_unstaged_slots, r._partial_unstaged_missing = set(), {}
    r._store = SimpleNamespace(
        state_slots=6, open_blk_pos0=np.zeros((6, 3), np.int32),
        mrope_delta=np.zeros((6,), np.int32), has_mrope_delta=np.zeros((6,), np.bool_),
        gdn_recurrent={0: np.zeros((6, 2, 4, 4), np.float32)}, gdn_conv={0: np.zeros((6, 12, 3), np.float32)},
        ple_conv={1: np.zeros((6, 16, 3), np.float32)}, ring={2: np.zeros((6, 2, 8), np.float32)},
        restore_slot=lambda sl_i, snap, **_kw: (
            r._store.ple_conv[1].__setitem__(sl_i, snap.ple_conv[1]) if 1 in snap.ple_conv else None,
            r._store.ring[2].__setitem__(sl_i, snap.qsa_ring[2]) if 2 in snap.qsa_ring else None,
            r._store.open_blk_pos0.__setitem__(sl_i, snap.open_blk_pos0),
            r._store.mrope_delta.__setitem__(sl_i, snap.mrope_delta),
            r._store.has_mrope_delta.__setitem__(sl_i, snap.has_mrope_delta),
        ),
        zero_slot=lambda _sl: None,
    )
    r._store.ple_conv[1][1] = np.full((16, 3), 0.75, np.float32)
    r._store.ring[2][1] = np.full((2, 8), 0.25, np.float32)
    r._store.open_blk_pos0[1], r._store.mrope_delta[1], r._store.has_mrope_delta[1] = [9, 8, 7], np.int32(3), True
    r._slot_bt[1] = ((1, 2), 128)
    slc.bind_slot_blocks(r._slot_book, 1, {t: 20 for t in pd_kv_wire._STATE_TAGS})
    r._staged["linear"][(30, 0)] = (np.full((2, 4, 4), 1.5, np.float32), np.full((12, 3), -2.0, np.float32))
    cbt_l1 = {"linear": [[30]], **{t: [[20]] for t in pd_kv_wire._STATE_TAGS if t != "linear"}}
    inp_l1 = {INPUT_MODE: MODE_PREFILL, INPUT_REQUEST_IDS: [201], INPUT_CACHE_BLOCK_TABLES: cbt_l1, "seq_lens": [128], "block_tables": [[1, 2]]}
    b_l1 = SimpleNamespace(seq_lens=[128], partial_batch=False, block_tables=[[1, 2]])
    sl_out, _, _, fz_out, _ = r._resolve_slots_locked(inp_l1, b_l1)
    assert sl_out == [1] and fz_out == set() and not r._partial_unstaged_missing
    assert np.allclose(r._store.gdn_recurrent[0][1], 1.5) and np.allclose(r._store.ple_conv[1][1], 0.75)
    assert np.allclose(r._store.ring[2][1], 0.25) and r._ple_history[1] == [42, 43]
    assert r._store.open_blk_pos0[1].tolist() == [9, 8, 7] and int(r._store.mrope_delta[1]) == 3 and bool(r._store.has_mrope_delta[1])

    r._staged["linear"][(31, 0)] = (np.full((2, 4, 4), 2.5, np.float32), np.full((12, 3), -1.0, np.float32))
    r._decode_rs = SimpleNamespace(_jax=None, _stacked=None, _verify_rb=SimpleNamespace(drop_slots=lambda *_a: None))
    inp_used = {
        INPUT_MODE: MODE_PREFILL, INPUT_REQUEST_IDS: [201, 202], "seq_lens": [128, 128],
        INPUT_CACHE_BLOCK_TABLES: {"linear": [[30], [31]], **{t: [[20], [20]] for t in pd_kv_wire._STATE_TAGS if t != "linear"}},
    }
    b_l2 = SimpleNamespace(seq_lens=[128, 128], partial_batch=False, block_tables=[[1, 2], [1, 2]])
    sl_u, _, _, _, _ = r._resolve_slots_locked(inp_used, b_l2)
    assert sl_u[0] == 1 and sl_u[1] != 1 and np.allclose(r._store.gdn_recurrent[0][sl_u[1]], 2.5) and np.allclose(r._store.ple_conv[1][sl_u[1]], 0.75)
    assert r._ple_history[sl_u[1]] == [42, 43] and r._store.open_blk_pos0[sl_u[1]].tolist() == [9, 8, 7]

    r._decode_rs = None
    r._prefix_ckpt_obj = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=8)
    r._prefix_ckpt_obj.save([1], prefix_ckpt.PrefixCheckpoint(
        gdn_conv={0: np.zeros((12, 3), np.float32)}, gdn_recurrent={0: np.zeros((2, 4, 4), np.float32)},
        ple_conv={1: np.full((16, 3), 0.5, np.float32)}, ple_history=(77, 88),
        qsa_ring={2: np.full((2, 8), 0.6, np.float32)}, open_blk_pos0=np.array([4, 5, 6], np.int32), mrope_delta=2, has_mrope_delta=True,
    ))
    r._staged["linear"][(32, 0)] = (np.full((2, 4, 4), 3.5, np.float32), np.full((12, 3), -3.0, np.float32))
    sl_ck, _, _, _, _ = r._resolve_slots_locked({INPUT_MODE: MODE_PREFILL, INPUT_REQUEST_IDS: [203], "seq_lens": [128], INPUT_CACHE_BLOCK_TABLES: {"linear": [[32]], "ple_conv_state": [[99]]}}, b_l1)
    preimp: set[int] = set()
    assert prefix_ckpt.maybe_restore_partial_prefix_checkpoints(r._prefix_ckpt_obj, r, b_l1, sl_ck, r._partial_unstaged_missing, preimp, 128) == 1
    assert np.allclose(r._store.gdn_recurrent[0][sl_ck[0]], 3.5) and np.allclose(r._store.ple_conv[1][sl_ck[0]], 0.5)
    assert np.allclose(r._store.ring[2][sl_ck[0]], 0.6) and r._ple_history[sl_ck[0]] == [77, 88]
    assert r._store.open_blk_pos0[sl_ck[0]].tolist() == [4, 5, 6]

    require_jax(8)
    cfg = qck.q38_config(_text={
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"], "full_attention_interval": 2,
        "ple_layer_ids": [1], "linear_num_key_heads": 2, "linear_num_value_heads": 8,
        "num_attention_heads": 8, "num_key_value_heads": 2, "indexer_compress_ratio": 4, "indexer_budget": 16, "max_position_embeddings": 512,
    })
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_part"), cfg, seed=20261204)
    pools = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 32, "page_size": 128}, "indexer_k": {"num_blocks": 32}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 8}}
    _dec_h = lambda resp: bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(bytes(resp["hidden_states"][0]), resp["hidden_states"][2]))
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        rn = q38r.Qwen38Runner({
            "model_path": ckpt, "pools": pools, "pd_role": "prefill", "prefill_parallel_mode": "cp_ep",
            "cp_size": 8, "ep_size": 8, "prefill_token_buckets": [64, 256], "ple_placement": "tpu",
            "reuse_cache": True, "prefix_ckpt_stride_pages": 1, "decode_jit": False, "segment_jit": False,
        })
        rn.init()
        toks = np.random.default_rng(7).integers(4, 120, size=149).tolist()
        h_cold = _dec_h(rn.forward({
            INPUT_TOKEN_IDS: toks, INPUT_POSITIONS: list(range(149)), INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [149],
            INPUT_CU_SEQLENS: [0, 149], INPUT_BLOCK_TABLES: [[1, 2]], INPUT_CACHE_BLOCK_TABLES: {t: [[10]] for t in pd_kv_wire._STATE_TAGS},
            INPUT_REQUEST_IDS: [1], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: False,
        }))[128:]
        rn.forward({
            INPUT_TOKEN_IDS: toks[:128], INPUT_POSITIONS: list(range(128)), INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [128],
            INPUT_CU_SEQLENS: [0, 128], INPUT_BLOCK_TABLES: [[3, 4]], INPUT_CACHE_BLOCK_TABLES: {t: [[20]] for t in pd_kv_wire._STATE_TAGS},
            INPUT_REQUEST_IDS: [2], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: True,
        })
        lin_bytes = rn.kv_read([20], None, tag="linear")
        rn.kv_write([5], None, rn.kv_read([3], None, tag="qsa_kv"), tag="qsa_kv")
        rn.kv_write([5], None, rn.kv_read([3], None, tag="indexer_kv"), tag="indexer_kv")
        rn.kv_write([30], None, lin_bytes, tag="linear")
        h_part_l1 = _dec_h(rn.forward({
            INPUT_TOKEN_IDS: toks[128:], INPUT_POSITIONS: list(range(128, 149)), INPUT_SEQ_LENS: [128], INPUT_Q_LENS: [21],
            INPUT_CU_SEQLENS: [0, 21], INPUT_BLOCK_TABLES: [[5, 6]],
            INPUT_CACHE_BLOCK_TABLES: {"linear": [[30]], **{t: [[20]] for t in pd_kv_wire._STATE_TAGS if t != "linear"}},
            INPUT_REQUEST_IDS: [3], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: False,
        }))
        assert cos_sim(h_part_l1, h_cold) >= 0.999
        rn.kv_write([31], None, lin_bytes, tag="linear")
        for tk in pd_kv_wire._STATE_TAGS:
            rn._blk_to_slot.pop((tk, 20), None)
        h_part_ckpt = _dec_h(rn.forward({
            INPUT_TOKEN_IDS: toks[128:], INPUT_POSITIONS: list(range(128, 149)), INPUT_SEQ_LENS: [128], INPUT_Q_LENS: [21],
            INPUT_CU_SEQLENS: [0, 21], INPUT_BLOCK_TABLES: [[3, 6]],
            INPUT_CACHE_BLOCK_TABLES: {"linear": [[31]], **{t: [[99]] for t in pd_kv_wire._STATE_TAGS if t != "linear"}},
            INPUT_REQUEST_IDS: [4], INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: False,
        }))
        assert cos_sim(h_part_ckpt, h_cold) >= 0.9999
