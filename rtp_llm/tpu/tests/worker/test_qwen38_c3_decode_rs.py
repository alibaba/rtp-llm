# -*- coding: utf-8 -*-
"""Standalone 8-device CPU-JAX tests for Track C Module C3 (decode_rs, rs_layout, config)."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import (
    batch_types,
    config as qcfg,
    decode_rs,
    pd_kv_wire,
    pool_sharding,
    pools_store,
    rs_layout,
    runner as q38r,
)
from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS


def _seed_qsa_kv(
    rng: np.random.Generator,
    store: Any,
    pt: int,
    kv_len: int,
    pages: Tuple[int, ...],
    *,
    nan_scratch: bool,
    nan_tail: bool,
) -> None:
    """Populate valid KV entries in ``store`` and optionally poison scratch/tail with NaN."""
    cfg = store.cfg
    c = int(cfg.indexer_compress_ratio)
    pb = pt // c
    kvh, d, di = int(cfg.num_key_value_heads), int(cfg.head_dim), int(cfg.indexer_head_dim)
    for lyr in cfg.full_attn_layers:
        k_np = np.zeros(tuple(int(x) for x in store.qsa_k[lyr].shape), dtype=np.float32)
        v_np = np.zeros(tuple(int(x) for x in store.qsa_v[lyr].shape), dtype=np.float32)
        i_np = np.zeros(tuple(int(x) for x in store.indexer[lyr].shape), dtype=np.float32)
        if nan_scratch:
            k_np[0, :, :, :] = np.nan
            v_np[0, :, :, :] = np.nan
            i_np[0, :, :] = np.nan
        for bi, p in enumerate(pages):
            if nan_tail:
                k_np[p, :, :, :] = np.nan
                v_np[p, :, :, :] = np.nan
                i_np[p, :, :] = np.nan
            t_lo = bi * pt
            t_hi = min(kv_len, (bi + 1) * pt)
            if t_hi > t_lo:
                cnt = t_hi - t_lo
                k_np[p, :cnt] = rng.normal(0.0, 0.25, (cnt, kvh, d)).astype(np.float32)
                v_np[p, :cnt] = rng.normal(0.0, 0.25, (cnt, kvh, d)).astype(np.float32)
                b_cnt = (cnt + c - 1) // c
                i_np[p, : min(pb, b_cnt)] = rng.normal(0.0, 0.25, (min(pb, b_cnt), di)).astype(np.float32)
        store.qsa_k[lyr] = k_np
        store.qsa_v[lyr] = v_np
        store.indexer[lyr] = i_np


def test_c3_qsa_step_nan_mask_and_padded_rank(tmp_path: Path) -> None:
    """Verify _qsa_step masks kr/vs & padded ranks against NaN in both branches, and warmup() zeroes blocks 0..31."""
    jax, jnp, devs = require_jax(1)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_nan"), cfg, seed=314)
    _, _, sw, store_clean, _, _, _ = qck.make_q38_stack(ckpt, n=1, pages=40, pt=8, slots=4, need_rs=False)
    _, _, _, store_dirty, _, rs_dirty, _ = qck.make_q38_stack(ckpt, n=1, pages=40, pt=8, slots=4, need_rs=True)

    qsa_lyr = int(cfg.full_attn_layers[0])
    wq = sw.layer(qsa_lyr).qsa
    assert wq is not None
    pt, pb = 8, 8 // int(cfg.indexer_compress_ratio)
    rng = np.random.default_rng(707)
    mixed = jnp.asarray(rng.normal(0.0, 0.3, (2, int(cfg.hidden_size))).astype(np.float32))

    # Branch 1 (nb_max <= indexer_block_topk) and Branch 2 (nb_max > indexer_block_topk).
    for nb_max, pps in ((int(cfg.indexer_block_topk), 1), (int(cfg.indexer_block_topk) + 2, 2)):
        _seed_qsa_kv(rng, store_clean, pt, kv_len=1, pages=(1,), nan_scratch=False, nan_tail=False)
        _seed_qsa_kv(rng, store_dirty, pt, kv_len=1, pages=(1,), nan_scratch=True, nan_tail=True)
        # Copy exact clean page-1 prefix entries into dirty store so valid prefix matches bit-for-bit.
        for tbl_c, tbl_d in ((store_clean.qsa_k, store_dirty.qsa_k), (store_clean.qsa_v, store_dirty.qsa_v), (store_clean.indexer, store_dirty.indexer)):
            arr_d = np.array(tbl_d[qsa_lyr], copy=True)
            arr_d[1, :1] = np.asarray(tbl_c[qsa_lyr])[1, :1]
            tbl_d[qsa_lyr] = arr_d

        # Active rank 0: kvl=1, pos=1 -> now=2, page 1; Padded rank 1: kvl=-1, pos=-1 -> now=0, scratch page 0.
        pages2 = jnp.asarray([[1] * pps, [0] * pps], dtype=jnp.int32)
        pos = jnp.asarray([1, -1], dtype=jnp.int32)
        kvl = jnp.asarray([1, -1], dtype=jnp.int32)
        tok_rows = jnp.asarray([1 * pt + 1, 0], dtype=jnp.int32)
        slots = jnp.asarray([1, 0], dtype=jnp.int32)

        def _call(st: Any) -> Any:
            return decode_rs._qsa_step(
                jax, jnp, jax.lax, cfg, wq, mixed,
                jnp.asarray(st.qsa_k[qsa_lyr]), jnp.asarray(st.qsa_v[qsa_lyr]),
                jnp.asarray(st.indexer[qsa_lyr]), jnp.asarray(st.ring[qsa_lyr]),
                pos=pos, kvl=kvl, pages2=pages2, tok_rows=tok_rows, slots=slots,
                b=2, q=1, nb_max=nb_max, pt=pt, pb=pb, f8_qi=None, f8_o=None,
            )[0]

        out_clean = np.asarray(_call(store_clean))
        out_dirty = np.asarray(_call(store_dirty))
        assert np.all(np.isfinite(out_dirty)), f"NaN/Inf leaked in nb_max={nb_max} branch"
        np.testing.assert_allclose(out_dirty[0], out_clean[0], atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(out_dirty[1], np.zeros_like(out_dirty[1]))

    # Verify warmup() explicitly zero-fills KV warmup blocks 0..31 and scratch page on exit.
    assert rs_dirty is not None
    for lyr in cfg.full_attn_layers:
        for tbl in (store_dirty.qsa_k, store_dirty.qsa_v, store_dirty.indexer):
            bad = np.full(tuple(int(d) for d in tbl[lyr].shape), np.nan, dtype=np.float32)
            tbl[lyr] = jax.device_put(jnp.asarray(bad), devs[0])
    rs_dirty.warmup(buckets=(1,))
    for lyr in cfg.full_attn_layers:
        for tbl in (store_dirty.qsa_k, store_dirty.qsa_v, store_dirty.indexer):
            arr_np = np.asarray(jax.device_get(tbl[lyr]))
            assert np.all(arr_np[:32] == 0.0)
            assert np.all(arr_np[rs_dirty._pad_page] == 0.0)


def _prefill_seed_sequence(
    pf: Any,
    store: Any,
    hist: Any,
    toks: Tuple[int, ...],
    pages: Tuple[int, ...],
    slot: int,
) -> None:
    """Seed one sequence into ``store`` via ``pf.forward`` so RS decode starts from identical KV/state."""
    q_len = len(toks)
    batch = qck.q38_batch(toks, list(range(q_len)), [0], [q_len], [0, q_len], [pages], "prefill")
    pf.forward(batch, [slot])
    hist.advance(batch, [slot])
    store.open_blk_pos0[slot] = 0
    store.mrope_delta[slot] = 0
    store.has_mrope_delta[slot] = False


def test_c3_multi_seq_c1_c2_c4_c8_parity(tmp_path: Path) -> None:
    """Verify config auto-default + c=1,2,4,8 multi-seq decode parity (join/drop/reorder) for FP8 and NVFP4."""
    # 1. config.py RsPoolPolicyConfig & resolve_rs_pool_policy auto-default & override checks.
    ic_dec = qcfg.parse_init_config({"pd_role": "decode"})
    assert ic_dec.segment_rs_pool is True
    assert qcfg.resolve_rs_pool_policy(ic_dec, "decode").segment_rs_pool is True

    ic_rs = qcfg.parse_init_config({"segment_rs": 8})
    assert ic_rs.segment_rs_pool is True
    assert qcfg.resolve_rs_pool_policy(ic_rs, "").segment_rs_pool is True

    for ov in ("0", "false", False):
        ic_ov = qcfg.parse_init_config({"pd_role": "decode", "segment_rs": 8, "segment_rs_pool": ov})
        assert ic_ov.segment_rs_pool is False
        assert qcfg.resolve_rs_pool_policy(ic_ov, "decode").segment_rs_pool is False

    ic_bare = qcfg.parse_init_config({})
    assert ic_bare.segment_rs_pool is False
    assert qcfg.resolve_rs_pool_policy(ic_bare, "decode").segment_rs_pool is True

    # 2. Multi-sequence c=1,2,4,8 parity across FP8 and NVFP4.
    jax, jnp, devs = require_jax(4)
    from rtp_llm.tpu.worker.models.qwen38 import prefill_spmd

    for tag, cfg_fn, ckpt_kind in (("fp8", qck.q38_config, "fp8"), ("nvfp4", qck.q38_nvfp4_config, "nvfp4")):
        cfg = cfg_fn()
        if ckpt_kind == "fp8":
            ckpt = qck.write_q38_ckpt(str(tmp_path / f"q38_{tag}"), cfg, seed=17 + len(tag))
        else:
            raw_nv, _ = qck.build_q38_nvfp4_raw_ckpt(cfg, seed=20261202, bf16_ple=True)
            ckpt = qck.write_q38_raw_safetensors(
                str(tmp_path / f"q38_{tag}"), raw_nv, write_index=True, cfg=cfg, quantization_config=dict(qck.NVFP4_QCFG),
            )
        n_rs, pages, pt, slots_cap = 2, 48, 16, 16
        with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
            _, _, sw_ms, store_ms, pf_ms, _, hist_ms = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=pages, pt=pt, slots=slots_cap, need_rs=False)
            rs_ms = decode_rs.Qwen38RegimeSDecode(
                cfg, store_ms, sw_ms, hist_ms.prefix, n=n_rs,
                kv_num_blocks=pages, page_tokens=pt, state_slots=slots_cap, ple_slots=slots_cap,
                gmm_fn=qck.ep_jax_gmm, ep=True, alloc=False, native_pool=True,
                buckets=(2, 4, 8), devices=devs[:n_rs], ple_history=hist_ms._ple_history,
            )

            seq_specs = [
                (
                    i + 1,
                    tuple(range(10 + i * 5, 16 + i * 5)),
                    ((1 + i, 2 + i) if i % 2 == 0 else (24 + i, 25 + i)),
                )
                for i in range(8)
            ]
            # Build independent c=1 reference runners (sharing read-only sw_ms weights, isolated stores).
            refs: Dict[int, Tuple[Any, Any, Any]] = {}
            for sid, pre_toks, pg_tup in seq_specs:
                _prefill_seed_sequence(pf_ms, store_ms, hist_ms, pre_toks, pg_tup, sid)
                hist_r = qck.PleHist(cfg.ngram_size - 1)
                st_r = pools_store.Qwen38PoolStore(
                    cfg, jnp, state_slots=slots_cap, ple_slots=slots_cap,
                    kv_num_blocks=pages, page_tokens=pt, arrays=None,
                    put=jax.device_put, device_of=sw_ms.device_of,
                )
                pf_r = prefill_spmd.Qwen38SpmdPrefill(
                    cfg, sw_ms, st_r, qcfg.parse_spmd_config({}, visible_devices=1),
                    devices=devs[:1], gmm_fn=qck.ep_jax_gmm,
                )
                rs_r = decode_rs.Qwen38RegimeSDecode(
                    cfg, st_r, sw_ms, hist_r.prefix, n=n_rs,
                    kv_num_blocks=pages, page_tokens=pt, state_slots=slots_cap, ple_slots=slots_cap,
                    gmm_fn=qck.ep_jax_gmm, ep=True, alloc=False, native_pool=True,
                    buckets=(n_rs,), devices=devs[:n_rs], ple_history=hist_r._ple_history,
                )
                _prefill_seed_sequence(pf_r, st_r, hist_r, pre_toks, pg_tup, sid)
                refs[sid] = (rs_r, hist_r, pg_tup)

            kv_cur = {sid: len(pre_toks) for sid, pre_toks, _ in seq_specs}
            # Exercise c=1 -> c=2 -> c=4 -> c=3 (drop seq 2) -> c=4 (reordered) -> c=8.
            schedule = (
                [1],
                [1, 2],
                [1, 2, 3, 4],
                [1, 3, 4],
                [4, 1, 3, 2],
                [1, 2, 3, 4, 5, 6, 7, 8],
            )
            for step_i, active in enumerate(schedule):
                toks = [30 + step_i + sid for sid in active]
                pos = [kv_cur[sid] for sid in active]
                slens = [kv_cur[sid] for sid in active]
                qlens = [1] * len(active)
                cu_q = list(range(len(active) + 1))
                bts = [refs[sid][2] for sid in active]
                batch = qck.q38_batch(toks, pos, slens, qlens, cu_q, bts, "decode")
                out_ms = rs_ms.try_forward(batch, qlens, active)
                assert out_ms is not None
                hist_ms.advance(batch, active)
                out_ms_np = np.asarray(out_ms)
                for idx, sid in enumerate(active):
                    rs_r, hist_r, pg_tup = refs[sid]
                    rb = qck.q38_batch([toks[idx]], [pos[idx]], [slens[idx]], [1], [0, 1], [pg_tup], "decode")
                    out_r = np.asarray(rs_r.try_forward(rb, [1], [sid]))
                    hist_r.advance(rb, [sid])
                    assert cos_sim(out_ms_np[idx], out_r[0]) >= 0.995, f"{tag} step={step_i} sid={sid}"
                    kv_cur[sid] += 1


def test_c3_non_mod8_blocks_and_layout_stability(tmp_path: Path) -> None:
    """Verify non-mod-8 block tables, rs_form_compatible, slot retention on drop/join, and decode parity."""
    jax, _, devs = require_jax(8)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_nonmod8"), cfg, seed=808)

    # 1. Direct rs_form_compatible unit checks across all failure & retention reasons.
    lay0 = rs_layout.build_direct_layout_bucketed(
        n=8, bucket=8, kv_num_blocks=64, page_tokens=16,
        seq_pages=[[9, 10], [17, 18], [25, 26], [1, 2]], slots=[1, 2, 3, 4], grain=8,
    )
    assert lay0 is not None
    assert rs_layout.rs_form_compatible(None, [1], 8, 8, 2) == rs_layout.RsFormCheck(False, "no_layout")
    assert rs_layout.rs_form_compatible(lay0, [1, 99], 8, 8, 2) == rs_layout.RsFormCheck(False, "missing_slot")
    assert rs_layout.rs_form_compatible(lay0, [1, 2], 16, 8, 2) == rs_layout.RsFormCheck(False, "bucket_mismatch")
    assert rs_layout.rs_form_compatible(lay0, [1, 2], 8, 8, lay0.local_pages + 1) == rs_layout.RsFormCheck(False, "pages_overflow")
    assert rs_layout.rs_form_compatible(lay0, [3, 1, 4], 8, 8, lay0.local_pages) == rs_layout.RsFormCheck(True, "ok")

    # Join retaining unchanged slots from prev_layout.
    lay1 = rs_layout.build_direct_layout_bucketed(
        n=8, bucket=8, kv_num_blocks=64, page_tokens=16,
        seq_pages=[[9, 10], [25, 26], [1, 2], [21, 22]], slots=[1, 3, 4, 5], prev_layout=lay0, grain=8,
    )
    assert lay1 is not None
    for kept in (1, 3, 4):
        assert lay1.slot_map[kept] == lay0.slot_map[kept]

    # 2. Live 8-device non-mod-8 block tables under segment_rs=8, segment_rs_pool=True.
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, sw, store, pf, _, hist = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=64, pt=16, slots=12, need_rs=False)
        rs = decode_rs.Qwen38RegimeSDecode(
            cfg, store, sw, hist.prefix, n=8,
            kv_num_blocks=64, page_tokens=16, state_slots=12, ple_slots=12,
            gmm_fn=qck.ep_jax_gmm, ep=True, alloc=False, native_pool=True,
            buckets=(8,), devices=devs[:8], ple_history=hist._ple_history,
        )
        cases = [(1, (9, 10)), (2, (17, 18)), (3, (25, 26))]
        refs: Dict[int, Tuple[Any, Any, Tuple[int, ...]]] = {}
        for sid, bt in cases:
            toks = tuple(range(1 + sid, 21 + sid))
            _prefill_seed_sequence(pf, store, hist, toks, bt, sid)
            _, _, sw_r, st_r, pf_r, _, hist_r = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=64, pt=16, slots=12, need_rs=False)
            rs_r = decode_rs.Qwen38RegimeSDecode(
                cfg, st_r, sw_r, hist_r.prefix, n=1,
                kv_num_blocks=64, page_tokens=16, state_slots=12, ple_slots=12,
                gmm_fn=qck.ep_jax_gmm, ep=False, alloc=False, native_pool=True,
                buckets=(1,), devices=devs[:1], ple_history=hist_r._ple_history,
            )
            _prefill_seed_sequence(pf_r, st_r, hist_r, toks, bt, sid)
            refs[sid] = (rs_r, hist_r, bt)

        b_all = qck.q38_batch([41, 42, 43], [20, 20, 20], [20, 20, 20], [1, 1, 1], [0, 1, 2, 3], [c[1] for c in cases], "decode")
        out_all = np.asarray(rs.try_forward(b_all, [1, 1, 1], [1, 2, 3]))
        hist.advance(b_all, [1, 2, 3])
        dis_after_first = rs._disengages
        assert rs._layout is not None
        snap_map = dict(rs._layout.slot_map)

        # Drop slot 2 and reorder [3, 1]: must NOT trigger disengage() or re-layout!
        b_drop = qck.q38_batch([53, 51], [21, 21], [21, 21], [1, 1], [0, 1, 2], [(25, 26), (9, 10)], "decode")
        out_drop = np.asarray(rs.try_forward(b_drop, [1, 1], [3, 1]))
        hist.advance(b_drop, [3, 1])
        assert rs._disengages == dis_after_first
        assert rs._layout.slot_map == snap_map

        # Verify parity against isolated b=1 references for all steps.
        for idx, (sid, bt) in enumerate(cases):
            rs_r, hist_r, _ = refs[sid]
            rb = qck.q38_batch([41 + idx], [20], [20], [1], [0, 1], [bt], "decode")
            assert cos_sim(out_all[idx], np.asarray(rs_r.try_forward(rb, [1], [sid]))[0]) >= 0.995
            hist_r.advance(rb, [sid])
        for out_row, sid, tok in ((out_drop[0], 3, 53), (out_drop[1], 1, 51)):
            rs_r, hist_r, bt = refs[sid]
            rb = qck.q38_batch([tok], [21], [21], [1], [0, 1], [bt], "decode")
            assert cos_sim(out_row, np.asarray(rs_r.try_forward(rb, [1], [sid]))[0]) >= 0.995
            hist_r.advance(rb, [sid])


def test_c3_zero_host_d2h_and_bounded_compile_rss(tmp_path: Path) -> None:
    """Verify ZERO to_host_np calls on native=True _engage/disengage, prefix-page safety, and bounded compile shapes."""
    jax, _, devs = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_nod2h"), cfg, seed=909)

    # 1. bucket_direct_local_pages collapses 20 distinct page counts to <= 5 shapes across 1..16 (and <= 6 across 1..20).
    bucketed_16 = {rs_layout.bucket_direct_local_pages(p + 1, grain=8) for p in range(1, 17)}
    bucketed_20 = {rs_layout.bucket_direct_local_pages(p, grain=8) for p in range(1, 21)}
    assert bucketed_16 == {2, 3, 5, 9, 17} and len(bucketed_16) <= 5
    assert len(bucketed_20) <= 6

    # 2. Instrument to_host_np -> MUST be called 0 times during native=True _engage / adopt_to_store / disengage.
    d2h_calls: List[Any] = []

    def _forbid_d2h(*_a: Any, **_k: Any) -> Any:
        d2h_calls.append(_a)
        raise AssertionError("spmd_mesh.to_host_np must NEVER be called when native_pool=True")

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, sw, store, pf, _, hist = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=64, pt=4, slots=8, need_rs=False)
        rs = decode_rs.Qwen38RegimeSDecode(
            cfg, store, sw, hist.prefix, n=2,
            kv_num_blocks=64, page_tokens=4, state_slots=8, ple_slots=8,
            gmm_fn=qck.ep_jax_gmm, ep=True, alloc=False, native_pool=True,
            buckets=(2,), devices=devs[:2], ple_history=hist._ple_history,
            direct_page_bucket_grain=8, max_compiled_direct_shapes=4,
        )
        # Seed 2 sequences sharing prefix page 1 (read-only shared) with distinct tail pages.
        _prefill_seed_sequence(pf, store, hist, (1, 2, 3, 4, 5), (1, 2), 1)
        _prefill_seed_sequence(pf, store, hist, (1, 2, 3, 4, 6), (33, 34), 2)
        qsa_lyr = int(cfg.full_attn_layers[0])
        pfx_before = np.asarray(jax.device_get(store.qsa_k[qsa_lyr]))[1].copy()

        with patch.object(spmd_mesh, "to_host_np", side_effect=_forbid_d2h):
            # Step 20 distinct seq_lens across 1..16 pages -> bounded compile shapes <= 5 and bounded LRU <= 4.
            seen_p_dims: set[int] = set()
            seen_shape_pairs: set[Tuple[int, int]] = set()
            for p_cnt in range(1, 21):
                # Map 20 distinct seq_lens spanning 1..16 pages (using pt=4).
                # When n_pg == 1, sequences must use disjoint tail pages (2 on rank 0 vs 33 on rank 1).
                n_pg = min(16, max(1, (p_cnt * 16 + 19) // 20))
                seq_len = (n_pg - 1) * 4 + (p_cnt % 4) + (1 if n_pg > 1 else 0)
                seq_len = max(1, min(seq_len, n_pg * 4 - 1))
                if n_pg == 1:
                    bt1: Tuple[int, ...] = (2,)
                    bt2: Tuple[int, ...] = (33,)
                else:
                    bt1 = (1, 2) + tuple(10 + k for k in range(2, n_pg))
                    bt2 = (33, 34) + tuple(42 + k for k in range(2, n_pg))
                batch = qck.q38_batch([7, 8], [seq_len, seq_len], [seq_len, seq_len], [1, 1], [0, 1, 2], [bt1, bt2], "decode")
                out = rs.try_forward(batch, [1, 1], [1, 2])
                assert out is not None
                assert rs._layout is not None
                seen_p_dims.add(rs._layout.local_pages)
                pps_cur = rs_layout._pps_g(seq_len + 1, 4)
                seen_shape_pairs.add((pps_cur, rs._layout.local_pages))
            rs.disengage()

        assert len(d2h_calls) == 0
        assert len(seen_p_dims) <= 5
        assert len(seen_shape_pairs) <= 5
        assert len(rs._direct_shape_lru) <= 4
        # Shared prefix page 1 must remain unmodified on disengage (masked to -1 in unstack_row_indices).
        pfx_after = np.asarray(jax.device_get(store.qsa_k[qsa_lyr]))[1]
        np.testing.assert_allclose(pfx_after, pfx_before, atol=1e-6)


def _attach_compile_monitor(jax_mod: Any) -> Tuple[List[bool], List[str], List[Tuple[str, float]]]:
    listening, events, dur_events = [False], [], []

    def _on_ev(name: str, **_kw: Any) -> None:
        if listening[0] and ("compile" in name or "/jax/core/" in name):
            events.append(name)

    def _on_dur(name: str, secs: float, **_kw: Any) -> None:
        if listening[0] and ("compile" in name or "/jax/core/" in name):
            dur_events.append((name, float(secs)))

    jax_mod.monitoring.register_event_listener(_on_ev)
    jax_mod.monitoring.register_event_duration_secs_listener(_on_dur)
    return listening, events, dur_events


def test_c3_zero_recompile_pps_ladder_and_pinned_p_dim(tmp_path: Path) -> None:
    """Verify bounded geometric pps ladder + pinned p_dim yield 0 runtime recompiles across kv_len 200..6000."""
    jax, _, devs = require_jax(2)
    # 1. Geometric pps bucketing above 64 while preserving _pps_g(1048576, 128) == 64 & bucket_direct_local_pages.
    assert rs_layout._pps_g(1048576, 128) == 64
    assert [rs_layout._bucket_pps(x, rs_layout._pps_g(x * 128, 128), 512) for x in (1, 2, 5, 16, 47, 65, 129, 400)] == [2, 2, 8, 32, 64, 128, 256, 512]
    assert rs_layout._bucket_pps(280, 64, 300) == 300
    assert rs_layout._bucket_pps(400, 64, 300) > 300

    cfg = qck.q38_config(_text={"max_position_embeddings": 16384})
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_c3_zero_rec"), cfg, seed=71)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, sw, store, _, _, hist = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=128, pt=128, slots=8, need_rs=False)
        rs = decode_rs.Qwen38RegimeSDecode(
            cfg, store, sw, hist.prefix, n=2, kv_num_blocks=128, page_tokens=128, state_slots=8, ple_slots=8,
            gmm_fn=qck.ep_jax_gmm, ep=True, alloc=False, native_pool=True, buckets=(2,), devices=devs[:2],
            ple_history=hist._ple_history, direct_page_bucket_grain=8,
        )
        assert rs._min_direct_local_pages >= 65
        rs.warmup((2,), q_ladder=(1,), capture_aux_modes=(False,))
        warmed_pps = {int(s[2]) for s in rs._warmed_direct_shapes}
        jit_pps = {int(k[2][2]) for k in rs._layer_exec._jitted if k[0] == "decode" and type(k[1]) is tuple and type(k[2]) is tuple}
        assert {2, 8, 32, 64}.issubset(warmed_pps) and {2, 8, 32, 64}.issubset(jit_pps)

        listening, events, dur_events = _attach_compile_monitor(jax)
        exec_before = len(rs._layer_exec._jitted) + len(rs._layer_exec._compiled)
        pinned_p_dims: set[int] = set()
        seen_pps: List[int] = []
        listening[0] = True
        try:
            for kv_len in (200, 600, 2000, 6000):
                n_pg = (kv_len + 128) // 128
                bt1 = tuple(1 + i for i in range(n_pg))
                bt2 = tuple(64 + i for i in range(n_pg))
                batch = qck.q38_batch([7, 8], [kv_len, kv_len], [kv_len, kv_len], [1, 1], [0, 1, 2], [bt1, bt2], "decode")
                out = rs.try_forward(batch, [1, 1], [1, 2])
                assert out is not None and rs._layout is not None
                pinned_p_dims.add(rs._layout.local_pages)
                seen_pps.append(rs_layout._bucket_pps(max(1, -(-(kv_len + 1) // 128)), rs_layout._pps_g(kv_len + 1, 128), 128))
        finally:
            listening[0] = False

        assert seen_pps == [2, 8, 32, 64]
        assert len(pinned_p_dims) == 1
        assert (len(rs._layer_exec._jitted) + len(rs._layer_exec._compiled)) == exec_before
        assert events == [] and dur_events == [], f"unexpected runtime compiles: {events} {dur_events}"
        assert rs._disengages == 0
        rs.disengage()


def test_c3_zero_disengage_concurrent_kv_wire_and_runner_locks(tmp_path: Path) -> None:
    """Verify 0 disengages on disjoint kv_wire_write, batched materialize_staged, slot admission, and profiler."""
    jax, _, _ = require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_c3_zero_dis"), cfg, seed=83)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        rcfg = qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=False, segment_rs=2, segment_rs_ep=True,
            segment_rs_pool=True, segment_rs_alloc=False, decode_buckets=[2],
        )
        rcfg["pools"] = {k: dict(v) for k, v in rcfg["pools"].items()}
        rcfg["pools"]["qsa_kv"]["num_blocks"] = 32
        rcfg["pools"]["qsa_kv"]["page_size"] = 4
        rcfg["pools"]["indexer_k"]["num_blocks"] = 32
        r = q38r.Qwen38Runner(rcfg)
        r.init()
        assert r.supports_concurrent_kv_io is True
        assert r._staged_lock is not None and r._rs_pool_lock is not None

        cbt_a = {t: [[1], [17]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        r.forward({
            INPUT_TOKEN_IDS: [1, 2, 3, 4], INPUT_POSITIONS: [0, 1, 0, 1], INPUT_SEQ_LENS: [0, 0],
            INPUT_Q_LENS: [2, 2], INPUT_CU_SEQLENS: [0, 2, 4], INPUT_BLOCK_TABLES: [[1], [17]],
            INPUT_CACHE_BLOCK_TABLES: cbt_a, INPUT_REQUEST_IDS: [101, 102], INPUT_MODE: MODE_PREFILL,
        })
        r._decode_rs.warmup((2,), q_ladder=(1,), capture_aux_modes=(False,))
        r.forward({
            INPUT_TOKEN_IDS: [5, 6], INPUT_POSITIONS: [2, 2], INPUT_SEQ_LENS: [2, 2],
            INPUT_Q_LENS: [1, 1], INPUT_CU_SEQLENS: [0, 1, 2], INPUT_BLOCK_TABLES: [[1], [17]],
            INPUT_CACHE_BLOCK_TABLES: cbt_a, INPUT_REQUEST_IDS: [101, 102], INPUT_MODE: MODE_DECODE,
        })
        assert r._decode_rs is not None and r._decode_rs._stacked is not None
        dis0 = r._decode_rs._disengages

        # 1. Disjoint LOADING_CACHE kv_wire_write for incoming req_c (pages [26, 27], tail 26) -> 0 disengages & on-device FP8 indexer_kv.
        blobs = {t: r.kv_read([1], None, tag=t) for t in ("qsa_kv", "indexer_kv", "linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        with patch.object(pd_kv_wire, "put_rows", side_effect=AssertionError("indexer_kv must quantize on-device")):
            assert r.kv_write([26], None, blobs["indexer_kv"], tag="indexer_kv") == len(blobs["indexer_kv"])
        for t in ("qsa_kv", "linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions"):
            assert r.kv_write([26], None, blobs[t], tag=t) == len(blobs[t])
        assert r._decode_rs._disengages == dis0

        # 2. materialize_staged issues <= 4 stacked H2Ds + 1 scatter JIT per group and 0 disengages.
        h2d_calls: List[Any] = []
        in_mat: List[bool] = [False]
        orig_put = spmd_mesh.put_host_array_to_global_sharding
        orig_mat = pd_kv_wire.materialize_staged

        def _count_put(*a: Any, **kw: Any) -> Any:
            if in_mat[0]:
                h2d_calls.append(a[2] if len(a) > 2 else None)
            return orig_put(*a, **kw)

        def _wrap_mat(*a: Any, **kw: Any) -> bool:
            in_mat[0] = True
            try:
                return orig_mat(*a, **kw)
            finally:
                in_mat[0] = False

        scatter_calls: List[int] = []
        orig_scatter = pool_sharding.batch_scatter_staged_groups

        def _count_scatter(jm: Any, groups: Any, coord: Any) -> bool:
            scatter_calls.append(len(groups))
            return orig_scatter(jm, groups, coord)

        cbt_c = {t: [[26]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        with patch.object(pd_kv_wire, "materialize_staged", side_effect=_wrap_mat), \
             patch.object(spmd_mesh, "put_host_array_to_global_sharding", side_effect=_count_put), \
             patch.object(pool_sharding, "batch_scatter_staged_groups", side_effect=_count_scatter):
            r.forward({
                INPUT_TOKEN_IDS: [9], INPUT_POSITIONS: [2], INPUT_SEQ_LENS: [2],
                INPUT_Q_LENS: [1], INPUT_CU_SEQLENS: [0, 1], INPUT_BLOCK_TABLES: [[26]],
                INPUT_CACHE_BLOCK_TABLES: cbt_c, INPUT_REQUEST_IDS: [103], INPUT_MODE: MODE_DECODE,
                "is_partial_batch": True,
            })
        assert len(scatter_calls) == 1 and scatter_calls[0] <= 4
        assert len(h2d_calls) <= 4
        assert r._decode_rs._disengages == dis0

        # 3. Concurrent disjoint KV write + decode forward + TPU_JAX_PROFILER_* phase hook.
        errs: List[BaseException] = []

        def _bg_write() -> None:
            try:
                for p in (15, 29):
                    r.kv_write([p], None, blobs["qsa_kv"], tag="qsa_kv")
                    r.kv_write([p], None, blobs["indexer_kv"], tag="indexer_kv")
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        th = threading.Thread(target=_bg_write)
        prof_dir = str(tmp_path / "jax_prof")
        traces: List[Tuple[str, str]] = []
        with patch.object(jax.profiler, "start_trace", side_effect=lambda d: traces.append(("start", str(d)))), \
             patch.object(jax.profiler, "stop_trace", side_effect=lambda: traces.append(("stop", ""))), \
             patch.dict(os.environ, {"TPU_JAX_PROFILER_DIR": prof_dir, "TPU_JAX_PROFILER_STEPS": "0:1", "TPU_JAX_PROFILER_PHASE": "decode"}):
            th.start()
            r.forward({
                INPUT_TOKEN_IDS: [11, 12], INPUT_POSITIONS: [3, 4], INPUT_SEQ_LENS: [3, 4],
                INPUT_Q_LENS: [1, 1], INPUT_CU_SEQLENS: [0, 1, 2], INPUT_BLOCK_TABLES: [[1], [26, 27]],
                INPUT_CACHE_BLOCK_TABLES: {t: [[1], [26]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")},
                INPUT_REQUEST_IDS: [101, 103], INPUT_MODE: MODE_DECODE,
            })
            r.forward({
                INPUT_TOKEN_IDS: [13, 14], INPUT_POSITIONS: [4, 5], INPUT_SEQ_LENS: [4, 5],
                INPUT_Q_LENS: [1, 1], INPUT_CU_SEQLENS: [0, 1, 2], INPUT_BLOCK_TABLES: [[1, 3], [26, 27]],
                INPUT_CACHE_BLOCK_TABLES: {t: [[1], [26]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")},
                INPUT_REQUEST_IDS: [101, 103], INPUT_MODE: MODE_DECODE,
            })
            th.join()
        assert errs == []
        assert r._decode_rs._disengages == dis0
        assert ("start", prof_dir) in traces and ("stop", "") in traces
        r.close()


def test_c3_pd_native_4stream_concurrent_kv_write_and_fp8_parity(tmp_path: Path) -> None:
    """Verify 4-stream concurrent kv_write (full/qsa_kv + indexer_kv, donate_argnums, fp8 True/False) + decode forward."""
    jax, _, _ = require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_c3_4stream"), cfg, seed=107)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        rcfg = qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=False, segment_rs=2, segment_rs_ep=True,
            segment_rs_pool=True, segment_rs_alloc=False, decode_buckets=[2],
        )
        rcfg["pools"] = {k: dict(v) for k, v in rcfg["pools"].items()}
        rcfg["pools"]["qsa_kv"]["num_blocks"] = 32
        rcfg["pools"]["qsa_kv"]["page_size"] = 4
        rcfg["pools"]["indexer_k"]["num_blocks"] = 32
        r = q38r.Qwen38Runner(rcfg)
        r.init()
        assert r.supports_concurrent_kv_io is True
        cbt_a = {t: [[1], [20]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        r.forward({
            INPUT_TOKEN_IDS: [1, 2, 3, 4, 5, 6], INPUT_POSITIONS: [0, 1, 2, 0, 1, 2], INPUT_SEQ_LENS: [0, 0],
            INPUT_Q_LENS: [3, 3], INPUT_CU_SEQLENS: [0, 3, 6], INPUT_BLOCK_TABLES: [[1], [20]],
            INPUT_CACHE_BLOCK_TABLES: cbt_a, INPUT_REQUEST_IDS: [201, 202], INPUT_MODE: MODE_PREFILL,
        })
        r._decode_rs.warmup((2,), q_ladder=(1,), capture_aux_modes=(False,))
        r.forward({
            INPUT_TOKEN_IDS: [7, 8], INPUT_POSITIONS: [3, 3], INPUT_SEQ_LENS: [3, 3],
            INPUT_Q_LENS: [1, 1], INPUT_CU_SEQLENS: [0, 1, 2], INPUT_BLOCK_TABLES: [[1], [20]],
            INPUT_CACHE_BLOCK_TABLES: cbt_a, INPUT_REQUEST_IDS: [201, 202], INPUT_MODE: MODE_DECODE,
        })
        assert r._decode_rs is not None and r._decode_rs._stacked is not None
        dis0 = r._decode_rs._disengages

        # Seed distinct non-zero source payloads into blocks 5 and 6 for both full/qsa_kv and indexer_kv.
        full_lyrs = [int(l) for l in cfg.full_attn_layers]
        assert len(full_lyrs) >= 2
        rng_wire = np.random.default_rng(20261203)
        pb = 4 // int(cfg.indexer_compress_ratio)
        n_full = len(full_lyrs)
        for src_b in (5, 6):
            k_seed = rng_wire.normal(0.0, 0.5, (n_full, 4, int(cfg.num_key_value_heads), int(cfg.head_dim))).astype(np.float32)
            v_seed = rng_wire.normal(0.0, 0.5, (n_full, 4, int(cfg.num_key_value_heads), int(cfg.head_dim))).astype(np.float32)
            raw_full = b"".join(
                pd_wire.pack_mha_rpa_bf16(
                    pd_wire.f32_to_bf16_u16(k_seed[li : li + 1]),
                    pd_wire.f32_to_bf16_u16(v_seed[li : li + 1]),
                )
                for li in range(n_full)
            )
            idx_seed = rng_wire.normal(0.0, 0.5, (n_full, 1, pb, int(cfg.indexer_head_dim))).astype(np.float32)
            raw_idx = b"".join(pd_wire.pack_opaque_blocks(idx_seed[li], dtype="bfloat16") for li in range(n_full))
            assert r.kv_write([src_b], None, raw_full, tag="full") == len(raw_full)
            assert r.kv_write([src_b], None, raw_idx, tag="indexer_kv") == len(raw_idx)

        src_full = {b: {
            "full": r.kv_read([b], None, tag="full"),
            "qsa_kv": r.kv_read([b], None, tag="qsa_kv"),
            "indexer_kv": r.kv_read([b], None, tag="indexer_kv"),
        } for b in (5, 6)}
        per_lyr_idx = {b: {l: r.kv_read([b], [l], tag="indexer_kv") for l in full_lyrs} for b in (5, 6)}
        per_lyr_full = {b: {l: r.kv_read([b], [l], tag="full") for l in full_lyrs} for b in (5, 6)}

        # Run 4 concurrent kv_write streams (has_fp8_idx=True) + concurrent decode forward.
        errs: List[BaseException] = []
        barrier = threading.Barrier(4, timeout=10.0)

        def _stream_worker(tid: int) -> None:
            try:
                barrier.wait()
                tgt = 8 + tid
                src_b = 5 if (tid % 2 == 0) else 6
                for rnd in range(4):
                    if rnd % 2 == 0:
                        assert r.kv_write([tgt], None, src_full[src_b]["full"], tag="full") == len(src_full[src_b]["full"])
                        assert r.kv_write([tgt], None, src_full[src_b]["indexer_kv"], tag="indexer_kv") == len(src_full[src_b]["indexer_kv"])
                    else:
                        order_l = full_lyrs if (tid % 2 == 0) else list(reversed(full_lyrs))
                        for l in order_l:
                            assert r.kv_write([tgt], [l], per_lyr_full[src_b][l], tag="full") == len(per_lyr_full[src_b][l])
                            assert r.kv_write([tgt], [l], per_lyr_idx[src_b][l], tag="indexer_kv") == len(per_lyr_idx[src_b][l])
                    assert r.kv_write([tgt], None, src_full[src_b]["qsa_kv"], tag="qsa_kv") == len(src_full[src_b]["qsa_kv"])
                    for t_tag in ("full", "qsa_kv", "indexer_kv"):
                        for grp in r.kv_layers(t_tag).values():
                            grp.block_until_ready()
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        with patch.object(pools_store, "adopt_device_pools", side_effect=AssertionError("global adopt_device_pools forbidden")), \
             patch.object(pools_store, "sync_device_pools", side_effect=AssertionError("global sync_device_pools forbidden")):
            workers = [threading.Thread(target=_stream_worker, args=(tid,)) for tid in range(4)]
            for th in workers:
                th.start()
            for step_i in range(4):
                r.forward({
                    INPUT_TOKEN_IDS: [20 + step_i, 30 + step_i], INPUT_POSITIONS: [4 + step_i, 4 + step_i],
                    INPUT_SEQ_LENS: [4 + step_i, 4 + step_i], INPUT_Q_LENS: [1, 1], INPUT_CU_SEQLENS: [0, 1, 2],
                    INPUT_BLOCK_TABLES: [[1, 3], [20, 21]], INPUT_CACHE_BLOCK_TABLES: cbt_a,
                    INPUT_REQUEST_IDS: [201, 202], INPUT_MODE: MODE_DECODE,
                })
            for th in workers:
                th.join(timeout=60.0)
                assert not th.is_alive()

        assert errs == []
        assert r._decode_rs._disengages == dis0
        for l in full_lyrs:
            assert r.pools.kv(l)[0] is r._store.qsa_k[l]
            assert r.pools.kv(l)[1] is r._store.qsa_v[l]
            assert r.pools.indexer(l) is r._store.indexer[l]
            assert r.pools.indexer_fp8(l) is r._store.indexer_fp8[l]
            assert r.pools.indexer_scale(l) is r._store.indexer_scale[l]
            k_np = np.asarray(jax.device_get(r._store.qsa_k[l].astype(jax.numpy.float32)))
            v_np = np.asarray(jax.device_get(r._store.qsa_v[l].astype(jax.numpy.float32)))
            idx_np = np.asarray(jax.device_get(r._store.indexer[l].astype(jax.numpy.float32)))
            fp8_np = np.asarray(jax.device_get(jax.lax.bitcast_convert_type(r._store.indexer_fp8[l], jax.numpy.uint8)))
            scl_np = np.asarray(jax.device_get(r._store.indexer_scale[l]))
            assert np.any(fp8_np[5] != 0) and np.any(scl_np[5] != 0)
            for tid in range(4):
                tgt, src_b = 8 + tid, (5 if tid % 2 == 0 else 6)
                np.testing.assert_allclose(k_np[tgt], k_np[src_b], atol=1e-5)
                np.testing.assert_allclose(v_np[tgt], v_np[src_b], atol=1e-5)
                np.testing.assert_allclose(idx_np[tgt], idx_np[src_b], atol=1e-5)
                np.testing.assert_array_equal(fp8_np[tgt], fp8_np[src_b])
                np.testing.assert_array_equal(scl_np[tgt], scl_np[src_b])
        for l in full_lyrs:
            assert r.kv_read([8], [l], tag="indexer_kv") == per_lyr_idx[5][l]
            assert r.kv_read([9], [l], tag="indexer_kv") == per_lyr_idx[6][l]

        # Verify has_fp8_idx=False path under concurrent indexer_kv writes without global pool sync.
        class _PoolsNoFp8Idx:
            def __init__(self, inner: Any) -> None:
                self._inner = inner
                self.kv_num_blocks = inner.kv_num_blocks
                self._kv = inner._kv
                self._indexer = inner._indexer
                self.kv = inner.kv
                self.replace_kv = inner.replace_kv
                self.indexer = inner.indexer
                self.replace_indexer = inner.replace_indexer
                self.recurrent = inner.recurrent
                self.replace_recurrent = inner.replace_recurrent
                self.conv = inner.conv
                self.replace_conv = inner.replace_conv
                self.ple_conv = inner.ple_conv
                self.replace_ple_conv = inner.replace_ple_conv
                self.ring = inner.ring
                self.replace_ring = inner.replace_ring

        orig_pools = r.pools
        r.pools = _PoolsNoFp8Idx(orig_pools)
        errs_nofp8: List[BaseException] = []
        bar2 = threading.Barrier(4, timeout=10.0)

        def _nofp8_worker(tid: int) -> None:
            try:
                bar2.wait()
                tgt, src_b = 16 + tid, (5 if tid % 2 == 0 else 6)
                for _ in range(3):
                    assert r.kv_write([tgt], None, src_full[src_b]["indexer_kv"], tag="indexer_kv") == len(src_full[src_b]["indexer_kv"])
            except BaseException as exc:  # noqa: BLE001
                errs_nofp8.append(exc)

        try:
            with patch.object(pools_store, "adopt_device_pools", side_effect=AssertionError("global adopt_device_pools forbidden")), \
                 patch.object(pools_store, "sync_device_pools", side_effect=AssertionError("global sync_device_pools forbidden")):
                w2 = [threading.Thread(target=_nofp8_worker, args=(tid,)) for tid in range(4)]
                for th in w2:
                    th.start()
                for th in w2:
                    th.join(timeout=60.0)
                    assert not th.is_alive()
            assert errs_nofp8 == []
            for l in full_lyrs:
                assert r.pools.indexer(l) is r._store.indexer[l]
            for l in full_lyrs:
                assert r.kv_read([16], [l], tag="indexer_kv") == per_lyr_idx[5][l]
                assert r.kv_read([17], [l], tag="indexer_kv") == per_lyr_idx[6][l]
        finally:
            r.pools = orig_pools
        r.close()


def test_pytree_rollback_post_tok0_skip_replay_and_ragged_single_call(tmp_path: Path) -> None:
    """Verify PyTree rollback JITs, post-tok0 capture skipping _replay_q1 on d==1, ragged single-call pad, _gather_pair_rows, and has_fresh=False."""
    jax, jnp, devs = require_jax(1)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_rb_rag"), cfg, seed=319)

    def _mk_rs(tag: str) -> Tuple[Any, Any, Any, Any]:
        _, _, _, st, pf, rs_obj, hi = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=48, pt=16, slots=8, need_rs=True)
        _prefill_seed_sequence(pf, st, hi, (10, 11, 12, 13, 14, 15), (1, 2), 1)
        _prefill_seed_sequence(pf, st, hi, (20, 21, 22, 23, 24, 25), (3, 4), 2)
        return rs_obj, st, pf, hi

    rs, _, _, hi0 = _mk_rs("main")
    rs_ref1, _, _, hi1 = _mk_rs("ref1")

    # 1. Verify q=3 with enumerating=True captures post_tok0 via single PyTree _copy_cache.
    v_batch = qck.q38_batch([31, 32, 33, 41, 42, 43], [6, 7, 8, 6, 7, 8], [6, 6], [3, 3], [0, 3, 6], [(1, 2), (3, 4)], "decode")
    rs.try_forward(v_batch, [3, 3], [1, 2], capture_aux=True, enumerating=True)
    hi0.advance(v_batch, [1, 2])
    assert len(rs._verify_rb._copy_cache) == 1 and rs._verify_rb._snap[-1] is not None

    # Reference runs tok 0 only (q=1) on slot 1 and full (q=3) on slot 2 (advancing ple_history like runner).
    ref1_b = qck.q38_batch([31, 41, 42, 43], [6, 6, 7, 8], [6, 6], [1, 3], [0, 1, 4], [(1, 2), (3, 4)], "decode")
    rs_ref1.try_forward(ref1_b, [1, 3], [1, 2], capture_aux=False)
    hi1.advance(ref1_b, [1, 2])

    # 2. Next step: slot 1 rejected to d=1 (seq_len=7), slot 2 accepted (seq_len=9) -> _replay_q1 MUST be skipped!
    orig_replay, rp_calls = rs._verify_rb._replay_q1, [0]

    def _spy_replay(*a: Any, **kw: Any) -> Any:
        rp_calls[0] += 1
        return orig_replay(*a, **kw)

    n_batch = qck.q38_batch([51, 61], [7, 9], [7, 9], [1, 1], [0, 1, 2], [(1, 2), (3, 4)], "decode")
    with patch.object(rs._verify_rb, "_replay_q1", side_effect=_spy_replay):
        out_d1 = rs.try_forward(n_batch, [1, 1], [1, 2], capture_aux=False)
    hi0.advance(n_batch, [1, 2])
    assert rp_calls[0] == 0 and len(rs._verify_rb._sel_cache) == 1
    ref_d1 = rs_ref1.try_forward(n_batch, [1, 1], [1, 2], capture_aux=False)
    hi1.advance(n_batch, [1, 2])
    np.testing.assert_allclose(np.asarray(jax.device_get(out_d1)), np.asarray(jax.device_get(ref_d1)), atol=1e-4)

    # 3. Verify q=3, then reject to d=2 (seq_len=10) -> _replay_q1 MUST run and match q=2 reference!
    v2_b = qck.q38_batch([71, 72, 73, 81, 82, 83], [8, 9, 10, 10, 11, 12], [8, 10], [3, 3], [0, 3, 6], [(1, 2), (3, 4)], "decode")
    rs.try_forward(v2_b, [3, 3], [1, 2], enumerating=True)
    hi0.advance(v2_b, [1, 2])
    # Advance rs_ref1 to same pre-step state: run q=2 on slot 1 and q=3 on slot 2
    ref2_b = qck.q38_batch([71, 72, 81, 82, 83], [8, 9, 10, 11, 12], [8, 10], [2, 3], [0, 2, 5], [(1, 2), (3, 4)], "decode")
    rs_ref1.try_forward(ref2_b, [2, 3], [1, 2])
    hi1.advance(ref2_b, [1, 2])
    n2_b = qck.q38_batch([91, 92], [10, 13], [10, 13], [1, 1], [0, 1, 2], [(1, 2), (3, 4)], "decode")
    with patch.object(rs._verify_rb, "_replay_q1", side_effect=_spy_replay):
        out_d2 = rs.try_forward(n2_b, [1, 1], [1, 2])
    assert rp_calls[0] == 1
    ref_d2 = rs_ref1.try_forward(n2_b, [1, 1], [1, 2])
    np.testing.assert_allclose(np.asarray(jax.device_get(out_d2)), np.asarray(jax.device_get(ref_d2)), atol=5e-3)
    assert any((len(k) >= 6 and k[-3] is False) for k in rs._layer_exec._jitted if k[0] == "decode")

    # 4. Ragged mixed q_all=[1, 3] runs in ONE _run_whole call & matches separate runs + _gather_pair_rows uses 1 JIT.
    rs_rag, _, _, _ = _mk_rs("rag")
    rs_r1, _, _, _ = _mk_rs("r1")
    rs_r2, _, _, _ = _mk_rs("r2")
    orig_rw, rw_calls = rs_rag._run_whole, [0]

    def _spy_rw(*a: Any, **kw: Any) -> Any:
        rw_calls[0] += 1
        return orig_rw(*a, **kw)

    with patch.object(rs_rag, "_run_whole", side_effect=_spy_rw):
        rag_s, rag_a = rs_rag.try_forward(ref1_b, [1, 3], [1, 2], capture_aux=True)
    assert rw_calls[0] == 1
    ref_s1, ref_a1 = rs_r1.try_forward(qck.q38_batch([31], [6], [6], [1], [0, 1], [(1, 2)], "decode"), [1], [1], capture_aux=True)
    ref_s2, ref_a2 = rs_r2.try_forward(qck.q38_batch([41, 42, 43], [6, 7, 8], [6], [3], [0, 3], [(3, 4)], "decode"), [3], [2], capture_aux=True)
    np.testing.assert_allclose(np.asarray(jax.device_get(rag_s)), np.concatenate([np.asarray(jax.device_get(ref_s1)), np.asarray(jax.device_get(ref_s2))], axis=0), atol=5e-3)
    np.testing.assert_allclose(np.asarray(jax.device_get(rag_a)), np.concatenate([np.asarray(jax.device_get(ref_a1)), np.asarray(jax.device_get(ref_a2))], axis=0), atol=5e-3)
    g0 = len(rs_rag._row_gather_cache)
    gp_s, gp_a = rs_rag._gather_pair_rows(rag_s, rag_a, (3, 1))
    assert len(rs_rag._row_gather_cache) == g0 + 1 and tuple(gp_s.shape) == (2, int(rag_s.shape[1])) and tuple(gp_a.shape) == (2, int(rag_a.shape[1]))


def test_c3_decode_rs_n8_pool_axis_b_warmup_zero_read_slot_no_allgather(tmp_path: Path) -> None:
    """Verify Qwen38RegimeSDecode (n=8, pool_axis='b') warmup -> _zero_warmup_kv_and_scratch avoids _read_slot_row_host and P() all-gather."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_n8_pool_b"), cfg, seed=113)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, sw, _, _, _, hist = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=64, pt=16, slots=16, need_rs=False)
        mesh_b = Mesh(np.asarray(devs[:8], dtype=object), ("b",))
        store = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=16, ple_slots=16, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax,
            mesh=mesh_b, pool_axis="b",
        )
        g0 = int(cfg.gdn_layers[0])
        store.gdn_conv[g0] = jax.device_put(
            jnp.ones(store.gdn_conv[g0].shape, jnp.float32), NamedSharding(mesh_b, P("b")),
        )
        rs = decode_rs.Qwen38RegimeSDecode(
            cfg, store, sw, hist.prefix, n=8, kv_num_blocks=64, page_tokens=16, state_slots=16, ple_slots=16,
            gmm_fn=qck.ep_jax_gmm, ep=True, alloc=False, native_pool=True,
            buckets=(8,), devices=devs[:8], ple_history=hist._ple_history,
        )
        read_calls, zero_out_sh = [0], []
        orig_read, orig_zero_fn, orig_jit = pools_store._read_slot_row_host, rs._zero_warmup_kv_and_scratch, jax.jit

        def _count_read(*a: Any, **kw: Any) -> Any:
            read_calls[0] += 1
            return orig_read(*a, **kw)

        def _wrap_zero() -> None:
            def _spy_jit(fn: Any, *a: Any, **kw: Any) -> Any:
                if "out_shardings" in kw and kw["out_shardings"] is not None:
                    zero_out_sh.append(kw["out_shardings"])
                return orig_jit(fn, *a, **kw)

            with patch.object(jax, "jit", side_effect=_spy_jit):
                orig_zero_fn()

        with patch.object(pools_store, "_read_slot_row_host", side_effect=_count_read), \
             patch.object(rs, "_zero_warmup_kv_and_scratch", side_effect=_wrap_zero):
            rs.warmup((8,), q_ladder=(1,), capture_aux_modes=(False,), pps_ladder=(2,))

    assert read_calls[0] == 0
    assert store._slot_read_jits == {}
    assert not any(spmd_mesh._is_named_sharding(s) and not any(s.spec) for s in zero_out_sh)
    assert len(store._slot_zero_jits) > 0
    for tbl in (store.gdn_conv, store.gdn_recurrent, store.ple_conv, store.ring):
        for arr in tbl.values():
            key = (tuple(arr.shape), str(arr.dtype), pd_wire.arr_sharding(arr))
            hlo = store._slot_zero_jits[key].lower(arr, spmd_mesh.put_replicated_for_array(jax, arr, np.int32(0))).as_text().lower()
            assert "all-gather" not in hlo and "all-to-all" not in hlo and "collective" not in hlo
            np.testing.assert_array_equal(pools_store._read_slot_row_host(arr, 0), np.zeros(arr.shape[1:], dtype=np.float32))
    q0 = int(cfg.full_attn_layers[0])
    q_arr = np.asarray(jax.device_get(store.qsa_k[q0]))
    assert np.all(q_arr[:32] == 0.0) and np.all(q_arr[rs._pad_page] == 0.0)


def test_decode_rs_capture_tok0_rw1_and_p_free_snapshot_gather(tmp_path: Path) -> None:
    """Verify capture_tok0=True warmup, rw1_no_mtp fixed-mask zeroing, copy_pool_arrays, and P()-free snapshot/gather."""
    jax, jnp, devs = require_jax(2)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_p3_dr"), cfg, seed=181)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, sw, _, _, _, hist = qck.make_q38_stack(ckpt, cfg=cfg, n=1, pages=64, pt=16, slots=16, need_rs=False)
        mesh2 = Mesh(np.asarray(devs[:2], dtype=object), ("b",))
        store = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=16, ple_slots=16, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh2, pool_axis="b",
        )
        rs = decode_rs.Qwen38RegimeSDecode(
            cfg, store, sw, hist.prefix, n=2, kv_num_blocks=64, page_tokens=16, state_slots=16, ple_slots=16,
            gmm_fn=qck.ep_jax_gmm, ep=True, alloc=True, native_pool=True, buckets=(2,), devices=devs[:2], ple_history=hist._ple_history,
        )
        rs.warmup((2,), q_ladder=(1, 4), capture_aux_modes=(False, True), pps_ladder=(2,))
        b0, sl0 = rs.prepare_batch(qck.q38_batch([11], [4], [4], [1], [0, 1], [(1, 2)], "decode"), [1])
        rs.try_forward(b0, [1], sl0, capture_aux=False)
        n_exec0 = int(rs._layer_exec.stats()["unique_executables"])
        v4 = qck.q38_batch([12, 13, 14, 15], [5, 6, 7, 8], [5], [4], [0, 4], [(1, 2)], "decode")
        b_v, sl_v = rs.prepare_batch(v4, sl0, enumerating=True)
        out_s, out_a = rs.try_forward(b_v, [4], sl_v, capture_aux=True, enumerating=True)
        assert tuple(out_s.shape) == (4, int(cfg.hidden_size)) and tuple(out_a.shape) == (4, int(cfg.hc_dim))
        assert int(rs._layer_exec.stats()["unique_executables"]) == n_exec0
        mz0 = len(rs._mask_zero_cache)
        fn_z0 = rs._get_mask_zero_fn((2, 2, 4), "float32", rs._shard_b)
        assert len(rs._mask_zero_cache) == mz0 + 1 and rs._get_mask_zero_fn((2, 2, 4), "float32", rs._shard_b) is fn_z0

        arr_b = jax.device_put(jnp.arange(4 * 6, dtype=jnp.float32).reshape(4, 6), NamedSharding(mesh2, P("b")))
        aux_b = jax.device_put(jnp.arange(4 * 8, dtype=jnp.float32).reshape(4, 8), NamedSharding(mesh2, P("b")))
        g0 = len(rs._row_gather_cache)
        gs0, ga0 = rs._gather_pair_rows(arr_b, aux_b, (3, 1))
        assert len(rs._row_gather_cache) == g0 + 1
        gs1, ga1 = rs._gather_pair_rows(arr_b, aux_b, (1, 3))
        assert len(rs._row_gather_cache) == g0 + 1
        np.testing.assert_allclose(np.asarray(jax.device_get(gs0)), np.asarray(jax.device_get(arr_b))[[3, 1]])
        np.testing.assert_allclose(np.asarray(jax.device_get(gs1)), np.asarray(jax.device_get(arr_b))[[1, 3]])
        np.testing.assert_allclose(np.asarray(jax.device_get(ga0)), np.asarray(jax.device_get(aux_b))[[3, 1]])
        np.testing.assert_allclose(np.asarray(jax.device_get(ga1)), np.asarray(jax.device_get(aux_b))[[1, 3]])

        snap_s, snap_dt = pd_kv_wire._snapshot_rows_device(arr_b, np.asarray([2, 0, 3], np.int32), cast_bf16=False)
        assert type(snap_s) is tuple and snap_s[0] == "shards"
        np.testing.assert_allclose(pd_kv_wire._snapshot_to_host_np(snap_s, snap_dt), np.asarray(jax.device_get(arr_b))[[2, 0, 3]])

        rs_layout._COPY_POOL_JITS.clear()
        rs_layout.copy_pool_arrays([arr_b], [0, 1], [2, 3], is_np=False)
        c_cnt = len(rs_layout._COPY_POOL_JITS)
        upd = rs_layout.copy_pool_arrays([arr_b], [1, 0], [3, 2], is_np=False)
        assert len(rs_layout._COPY_POOL_JITS) == c_cnt and np.allclose(np.asarray(jax.device_get(upd[0]))[[3, 2]], np.asarray(jax.device_get(arr_b))[[1, 0]])
