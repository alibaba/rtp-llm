# -*- coding: utf-8 -*-
"""Standalone CPU-JAX tests for Qwen3.8 async prefix tap checkpointing and page-boundary bypass."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from _test_helpers import require_jax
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
from rtp_llm.tpu.worker.models.qwen38 import config as qcfg, prefix_ckpt
from rtp_llm.tpu.worker.modules.attention import gdn_kda


def _run_conv_with_taps(
    jnp: Any,
    x_seq: Any,
    w_conv: Any,
    *,
    page_size: int = 128,
    init_conv: Any = None,
) -> Tuple[Any, Any, Any]:
    t_len = int(x_seq.shape[0])
    assert t_len % page_size == 0
    n_pages = t_len // page_size
    st = init_conv
    outs: List[Any] = []
    st_taps: List[Any] = []
    valid = jnp.ones((page_size,), jnp.bool_)
    starts = jnp.zeros((page_size,), jnp.bool_)
    sids = jnp.zeros((page_size,), jnp.int32)
    for pi in range(n_pages):
        lo, hi = pi * page_size, (pi + 1) * page_size
        y_p, st = gdn_kda.vectorized_conv1d_silu(
            jnp, x_seq[lo:hi], w_conv, valid, starts, init_st=st, seq_id=sids,
            has_init=jnp.bool_(st is not None),
        )
        outs.append(y_p)
        st_taps.append(st)
    return jnp.concatenate(outs, axis=0), jnp.stack(st_taps, axis=0), st


def test_should_split_at_page_boundary_spmd_bypass() -> None:
    """Verify SPMD prefill + async tap/chunked mode bypasses 128-tok micro-splitting while preserving legacy mode."""
    spmd_on = qcfg.parse_spmd_config(
        {"prefill_parallel_mode": "tp_ep", "tp_size": 8, "prefill_token_buckets": [512, 1024, 2048, 4096]},
        visible_devices=8,
    )
    spmd_off = qcfg.parse_spmd_config({}, visible_devices=1)
    inp_4096 = {
        INPUT_SEQ_LENS: [0],
        INPUT_CU_SEQLENS: [0, 4096],
        INPUT_MODE: MODE_PREFILL,
    }
    inp_short = {
        INPUT_SEQ_LENS: [0],
        INPUT_CU_SEQLENS: [0, 64],
        INPUT_MODE: MODE_PREFILL,
    }

    r_spmd_tap = SimpleNamespace(
        _plan_ready=True,
        reuse_cache=True,
        kv_page_tokens=128,
        _spmd_cfg=spmd_on,
        prefix_tap_spec=prefix_ckpt.AsyncPrefixTapSpec(enabled=True, page_size=128, stride_pages=1, chunk_size_gdn=64),
        config={"async_prefix_tap": True},
    )
    assert prefix_ckpt.should_split_at_page_boundary(r_spmd_tap, inp_4096, MODE_PREFILL) is False
    assert prefix_ckpt.should_split_at_page_boundary(r_spmd_tap, inp_4096, MODE_DECODE) is False
    assert prefix_ckpt.should_split_at_page_boundary(r_spmd_tap, inp_short, MODE_PREFILL) is False

    r_legacy = SimpleNamespace(
        _plan_ready=True,
        reuse_cache=True,
        kv_page_tokens=128,
        _spmd_cfg=spmd_off,
        config={},
    )
    assert prefix_ckpt.should_split_at_page_boundary(r_legacy, inp_4096, MODE_PREFILL) is True
    assert prefix_ckpt.should_split_at_page_boundary(r_legacy, inp_short, MODE_PREFILL) is False

    spmd_no_bkt = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "cp_size": 8}, visible_devices=8)
    r_disabled = SimpleNamespace(
        _plan_ready=True,
        reuse_cache=True,
        kv_page_tokens=128,
        _spmd_cfg=spmd_no_bkt,
        prefix_tap_spec=prefix_ckpt.AsyncPrefixTapSpec(enabled=False, page_size=128, stride_pages=1, chunk_size_gdn=64),
        config={"async_prefix_tap": False},
    )
    assert prefix_ckpt.should_split_at_page_boundary(r_disabled, inp_4096, MODE_PREFILL) is True

    r_disabled_chunked = SimpleNamespace(
        _plan_ready=True,
        reuse_cache=True,
        kv_page_tokens=128,
        _spmd_cfg=spmd_no_bkt,
        config={"async_prefix_tap": False, "prefill_chunk": 4096},
    )
    assert prefix_ckpt.should_split_at_page_boundary(r_disabled_chunked, inp_4096, MODE_PREFILL) is False


def test_prefix_ckpt_4096_tap_resume_parity() -> None:
    """Run 4096-tok chunk with h_chunk[1::2] tap -> enqueue_async_tap_save -> resume from prev=2560 vs continuous."""
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(20261202)
    t_total, page_size, chunk_sz = 4096, 128, 64
    nk, nv, dk, dv, ker = 2, 4, 8, 8, 4
    conv_dim = 2 * nk * dk + nv * dv
    hc_dim, st_len, c_rat, di = 32, 6, 16, 16

    x_conv = jnp.asarray((rng.normal(0.0, 0.15, (t_total, conv_dim))).astype(np.float32))
    w_conv = jnp.asarray((rng.normal(0.0, 0.2, (conv_dim, ker))).astype(np.float32))
    a_seq = jnp.asarray((rng.normal(0.0, 0.1, (t_total, nv))).astype(np.float32))
    b_seq = jnp.asarray((rng.normal(0.0, 0.1, (t_total, nv))).astype(np.float32))
    a_log = jnp.asarray(rng.uniform(-1.0, 0.5, (nv,)).astype(np.float32))
    dt_bias = jnp.asarray((rng.normal(0.0, 0.05, (nv,))).astype(np.float32))
    ple_x = jnp.asarray((rng.normal(0.0, 0.1, (t_total, hc_dim))).astype(np.float32))
    ple_w = jnp.asarray((rng.normal(0.0, 0.2, (hc_dim, 4))).astype(np.float32))
    qsa_r = jnp.asarray((rng.normal(0.0, 0.1, (t_total, di))).astype(np.float32))

    # 1. Full continuous 4096-tok pass + real gdn_kda.cp_gdn_forward(..., tap_stride_chunks=spec.gdn_tap_step)
    spec = prefix_ckpt.AsyncPrefixTapSpec(enabled=True, page_size=page_size, stride_pages=1, chunk_size_gdn=chunk_sz)
    assert spec.gdn_tap_step == 2
    y_conv_full, conv_taps, _ = _run_conv_with_taps(jnp, x_conv, w_conv, page_size=page_size)
    kd = nk * dk
    q_full = y_conv_full[:, :kd].reshape(t_total, nk, dk)
    k_full = y_conv_full[:, kd : 2 * kd].reshape(t_total, nk, dk)
    v_full = y_conv_full[:, 2 * kd :].reshape(t_total, nv, dv)
    valid_full = jnp.ones((t_total,), jnp.bool_)
    starts_full = jnp.zeros((t_total,), jnp.bool_)
    sids_full = jnp.zeros((t_total,), jnp.int32)
    gdn_out_full, _, h_taps = gdn_kda.cp_gdn_forward(
        jnp, jax.lax, q_full, k_full, v_full, a_seq, b_seq, a_log, dt_bias,
        valid_full, starts_full, sids_full, dk=dk, dv=dv, cp_axis="cp", cp_size=1,
        init_rec=None, has_init=jnp.bool_(False), tap_stride_chunks=spec.gdn_tap_step,
    )
    assert tuple(h_taps.shape) == (t_total // page_size, nv, dk, dv)
    assert tuple(conv_taps.shape) == (t_total // page_size, conv_dim, ker - 1)

    ple_taps = jnp.stack(
        [ple_x[(pi + 1) * page_size - st_len : (pi + 1) * page_size].T for pi in range(t_total // page_size)], axis=0
    )
    ring_taps = jnp.stack(
        [qsa_r[(pi + 1) * page_size - c_rat : (pi + 1) * page_size] for pi in range(t_total // page_size)], axis=0
    )
    tap_kv_lens = jnp.arange(page_size, t_total + 1, page_size, dtype=jnp.int32)
    payload = prefix_ckpt.AsyncTapPayload(
        gdn_h_taps=h_taps[None, ...],
        gdn_conv_taps=conv_taps[None, ...],
        ple_conv_taps=ple_taps[None, ...],
        qsa_ring_taps=ring_taps[None, ...],
        tap_kv_lens=tap_kv_lens,
    )

    store = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=64)
    block_table = tuple(100 + i for i in range(32))
    ple_tokens = tuple(range(1000, 1000 + t_total))
    fut = prefix_ckpt.enqueue_async_tap_save(
        store, block_table, 0, t_total, payload, ple_tokens,
        page_size=page_size, stride_pages=1,
        gdn_layers=(0,), ple_layers=(1,), qsa_layers=(3,), ple_keep=2,
    )
    joined = store.join_pending_commit()
    assert joined == 1 and fut.done()
    assert len(fut.result()) == 32

    # 2. Resume at prev=2560 (mid-4096-chunk page boundary: page 20) via has_init=True
    prev = 2560
    ckpt = store.lookup_prefix(block_table, prev, page_size)
    assert ckpt is not None
    assert ckpt.ple_history == (1000 + prev - 2, 1000 + prev - 1)

    y_conv_res, _, _ = _run_conv_with_taps(
        jnp, x_conv[prev:], w_conv, page_size=page_size, init_conv=jnp.asarray(ckpt.gdn_conv[0]),
    )
    rem = t_total - prev
    gdn_out_res, _ = gdn_kda.cp_gdn_forward(
        jnp, jax.lax,
        y_conv_res[:, :kd].reshape(rem, nk, dk),
        y_conv_res[:, kd : 2 * kd].reshape(rem, nk, dk),
        y_conv_res[:, 2 * kd :].reshape(rem, nv, dv),
        a_seq[prev:], b_seq[prev:], a_log, dt_bias,
        jnp.ones((rem,), jnp.bool_), jnp.zeros((rem,), jnp.bool_), jnp.zeros((rem,), jnp.int32),
        dk=dk, dv=dv, cp_axis="cp", cp_size=1,
        init_rec=jnp.asarray(ckpt.gdn_recurrent[0]), has_init=jnp.bool_(True),
    )
    np.testing.assert_allclose(np.asarray(gdn_out_res), np.asarray(gdn_out_full[prev:]), atol=1e-2, rtol=1e-4)

    # Verify padding truncation: q_len=2600 inside 4096 bucket must not commit pages beyond 2560
    store_pad = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=64)
    fut_pad = prefix_ckpt.enqueue_async_tap_save(
        store_pad, block_table, 0, 2600, payload, ple_tokens[:2600],
        page_size=page_size, stride_pages=1,
        gdn_layers=(0,), ple_layers=(1,), qsa_layers=(3,),
    )
    store_pad.join_pending_commit()
    assert len(fut_pad.result()) == 20
    assert store_pad.lookup_prefix(block_table, 2560, page_size) is not None
    assert store_pad.lookup_prefix(block_table, 2688, page_size) is None
    store.clear()
    store_pad.clear()


def test_prefix_ckpt_memory_and_disk_cache_roundtrip(tmp_path: Path) -> None:
    """Verify --enable_memory_cache 1 --enable_disk_cache 1 LRU spillover, reload, and invalidation."""
    rng = np.random.default_rng(77)
    page_size, n_pages = 128, 4
    tap_kv = np.arange(page_size, n_pages * page_size + 1, page_size, dtype=np.int32)
    gh = rng.normal(0.0, 0.2, (1, n_pages, 2, 4, 4)).astype(np.float32)
    gc = rng.normal(0.0, 0.2, (1, n_pages, 8, 3)).astype(np.float32)
    pc = rng.normal(0.0, 0.2, (1, n_pages, 16, 4)).astype(np.float32)
    qr = rng.normal(0.0, 0.2, (1, n_pages, 16, 8)).astype(np.float32)
    payload = prefix_ckpt.AsyncTapPayload(gh, gc, pc, qr, tap_kv)

    disk_dir = str(tmp_path / "disk_cache")
    store = prefix_ckpt.Qwen38PrefixCkptStore(
        max_entries=2, enable_memory_cache=True, enable_disk_cache=True, disk_cache_dir=disk_dir,
    )
    bt = (10, 11, 12, 13)
    toks = tuple(range(n_pages * page_size))
    prefix_ckpt.enqueue_async_tap_save(
        store, bt, 0, n_pages * page_size, payload, toks,
        page_size=page_size, stride_pages=1, gdn_layers=(0,), ple_layers=(1,), qsa_layers=(3,),
    )
    assert store.join_pending_commit() == 1
    assert len(store) == 4

    # Page 0 was evicted from memory LRU (max_entries=2) and must reload cleanly from disk
    hit0 = store.lookup_prefix(bt, 128, page_size)
    assert hit0 is not None
    np.testing.assert_allclose(hit0.gdn_recurrent[0], gh[0, 0], atol=1e-6)
    np.testing.assert_allclose(hit0.ple_conv[1], pc[0, 0], atol=1e-6)
    np.testing.assert_allclose(hit0.qsa_ring[3], qr[0, 0], atol=1e-6)

    # Fresh store reading the same disk cache directory recovers persisted entries
    store2 = prefix_ckpt.Qwen38PrefixCkptStore(
        max_entries=2, enable_memory_cache=True, enable_disk_cache=True, disk_cache_dir=disk_dir,
    )
    hit2 = store2.lookup_prefix(bt, 256, page_size)
    assert hit2 is not None
    np.testing.assert_allclose(hit2.gdn_conv[0], gc[0, 1], atol=1e-6)

    # Invalidation removes matching prefixes from both memory and disk
    inv = store.invalidate_blocks([11])
    assert inv == 3
    assert store.lookup_prefix(bt, 128, page_size) is not None
    assert store.lookup_prefix(bt, 256, page_size) is None
    assert store.lookup_prefix(bt, 512, page_size) is None
    store.clear()


def test_prefix_ckpt_legacy_contracts_preserved() -> None:
    """Verify existing PrefixCheckpoint, plan_sequence_chunks, and boundary split plan behavior."""
    assert prefix_ckpt.plan_sequence_chunks(0, 20, 16) == [(0, 16, 0, 16), (16, 20, 16, 20)]
    assert prefix_ckpt.has_block_boundary_crossing([0], [0, 20], 16, mode=MODE_PREFILL) is True
    assert prefix_ckpt.has_block_boundary_crossing([0], [0, 20], 16, mode=MODE_DECODE) is False

    fake_runner = SimpleNamespace(
        kv_page_tokens=16,
        kv_num_blocks=64,
        qwen38_config=SimpleNamespace(hidden_size=32),
        prefix_ckpt=prefix_ckpt.Qwen38PrefixCkptStore(max_entries=8),
    )
    cbt: Dict[str, Any] = {"linear": [[2]], "ple_conv_state": [[2]], "ple_ngram_ctx": [[2]], "indexer_state": [[2]]}
    plan = prefix_ckpt.plan_boundary_split_forward(
        fake_runner,
        {
            INPUT_TOKEN_IDS: list(range(1, 21)),
            INPUT_POSITIONS: list(range(20)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [20],
            INPUT_CU_SEQLENS: [0, 20],
            INPUT_BLOCK_TABLES: [[4, 5]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_PREFILL,
        },
        MODE_PREFILL,
    )
    assert len(plan.steps) == 2
    assert plan.steps[0][1][INPUT_Q_LENS] == [16]
    assert plan.steps[1][1][INPUT_Q_LENS] == [4]


def test_qwen38_ple_placement_default_tpu_and_explicit_cpu_override() -> None:
    """Verify qwen38 SPMD prefill defaults ple_placement='auto'/None to 'tpu' while honoring explicit 'cpu'."""
    assert qcfg.parse_init_config({"prefill_parallel_mode": "cp_ep", "cp_size": 8}).ple_placement == "tpu"
    assert qcfg.parse_init_config({"prefill_parallel_mode": "tp_ep", "tp_size": 8, "ple_placement": "auto"}).ple_placement == "tpu"
    assert qcfg.parse_init_config({"prefill_parallel_mode": "cp_ep", "cp_size": 8, "pd_role": "prefill", "ple_placement": "cpu"}).ple_placement == "cpu"
    assert qcfg.parse_init_config({"pd_role": "decode"}).ple_placement == "tpu"
    assert qcfg.parse_init_config({}).ple_placement == "cpu"


def test_qwen38_tpu_ple_sharded_lookup_parity_and_layer_exec_zero_compile(tmp_path: Path) -> None:
    """Verify ple_placement='tpu' uses sharded_ple_lookup_body via _layer_exec, matches cpu parity, and emits 0 compiles."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import cos_sim, decode_bf16_wire
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import prefill_spmd, runner as q38r
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    jax, _, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_tpu_ple"), cfg, seed=151)
    pools_16 = {
        "gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16},
        "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32},
    }
    toks = [int((i * 17 + 9) % 85) + 1 for i in range(44)]
    cbt = {t: [[1]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r_cpu = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=True, decode_jit=False, segment_jit=False,
            async_prefix_tap=True, prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4,
            prefill_token_buckets=[16, 32], ple_placement="cpu",
        ))
        r_tpu = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=True, decode_jit=False, segment_jit=False,
            async_prefix_tap=True, prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4,
            prefill_token_buckets=[16, 32],
        ))
        r_cpu.init()
        r_tpu.init()
        assert r_cpu.features.ple_placement == "cpu" and r_cpu._prefill_spmd._ple_dev_shards == ()
        assert r_tpu.features.ple_placement == "tpu" and len(r_tpu._prefill_spmd._ple_dev_shards) == len(cfg.ple_layers)
        assert ("prefill", "ple_lookup", 16) in r_tpu._prefill_spmd._layer_exec._jitted
        assert ("prefill", "ple_lookup", 32) in r_tpu._prefill_spmd._layer_exec._jitted
        n_exec0 = int(r_tpu._prefill_spmd.stats()["layer_compile"]["unique_executables"])

        req_full = {
            INPUT_TOKEN_IDS: toks, INPUT_POSITIONS: list(range(len(toks))), INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [len(toks)], INPUT_CU_SEQLENS: [0, len(toks)], INPUT_BLOCK_TABLES: [[1, 2, 3]],
            INPUT_CACHE_BLOCK_TABLES: cbt, INPUT_REQUEST_IDS: [7], INPUT_MODE: MODE_PREFILL,
        }
        h_cpu = decode_bf16_wire(r_cpu.forward(dict(req_full))["hidden_states"])
        h_tpu = decode_bf16_wire(r_tpu.forward(dict(req_full))["hidden_states"])
        assert h_cpu.shape == h_tpu.shape == (len(toks), cfg.hidden_size)
        assert cos_sim(h_tpu, h_cpu) >= 0.999
        np.testing.assert_allclose(h_tpu, h_cpu, atol=5e-2, rtol=5e-2)
        assert int(r_tpu._prefill_spmd.stats()["layer_compile"]["unique_executables"]) == n_exec0
        rg = r_tpu.state()["prefill_spmd"]["recompile_guard"]
        assert rg["armed"] is True and rg["ple_on_tpu"] is True and rg["checks"] >= 2 and rg["last_passed"] is True
        r_cpu.close()
        r_tpu.close()


def test_qwen38_spmd_warmup_unconditional_tap_mutation_guard_and_tpu_compiled_check(tmp_path: Path) -> None:
    """Verify runner.init() always warms spmd_prefill_active, post-warmup tap mutation fails until re-warmed, and TPU _compiled guard."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import prefill_spmd, runner as q38r

    jax, _, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_tap_guard"), cfg, seed=157)
    pools_16 = {
        "gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16},
        "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32},
    }
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm), patch.object(prefill_spmd, "DEFAULT_PREFILL_Q_BUCKETS", (16,)):
        rcfg = qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=False, decode_jit=False, segment_jit=False,
            prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4,
        )
        rcfg.pop("prefill_token_buckets", None)
        rcfg["aot_dispatch"] = False
        rcfg["enable_cuda_graph"] = False
        r = q38r.Qwen38Runner(rcfg)
        r.init()
        pf = r._prefill_spmd
        assert pf is not None and pf._assert_no_runtime_compile is True and pf._guard_armed is True
        assert pf._warmed_tap_sig == (None, None)

        # Mutating _prefix_ckpt_store / _tap_spec after warmup must fail until re-warmed.
        dum = qck.q38_batch(tuple(range(1, 9)), tuple(range(8)), (0,), (8,), (0, 8), ((1,),), "prefill")
        pf._prefix_ckpt_store = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=4)
        pf._tap_spec = prefix_ckpt.AsyncPrefixTapSpec(enabled=True, page_size=16, stride_pages=1, chunk_size_gdn=64)
        with pytest.raises(qcfg.SpmdPrefillError, match="tap config mutated after warmup"):
            pf.forward(dum, [1])

        pf.warmup((16,), capture_aux=(False,))
        assert pf._warmed_tap_sig == (1, 16)
        out = pf.forward(dum, [1])
        assert np.asarray(out).shape == (8, cfg.hidden_size)

        # On TPU backend, uncompiled group key in _layer_exec._compiled must raise SpmdPrefillError.
        with patch.object(jax, "default_backend", lambda: "tpu"):
            with pytest.raises(qcfg.SpmdPrefillError, match="uncompiled"):
                pf.forward(dum, [1])
        r.close()


def test_should_split_at_page_boundary_pd_decode_and_target_verify_guard() -> None:
    """Verify PD decode and INPUT_IS_TARGET_VERIFY bypass page-boundary splitting immediately."""
    from rtp_llm.tpu.protocol import INPUT_IS_TARGET_VERIFY

    spmd_dec = qcfg.parse_spmd_config({"pd_role": "decode"}, visible_devices=1)
    spmd_off = qcfg.parse_spmd_config({}, visible_devices=1)
    inp_4096 = {INPUT_SEQ_LENS: [0], INPUT_CU_SEQLENS: [0, 4096], INPUT_MODE: MODE_PREFILL}

    r_dec = SimpleNamespace(_plan_ready=True, reuse_cache=True, kv_page_tokens=128, _spmd_cfg=spmd_dec, config={})
    assert prefix_ckpt.should_split_at_page_boundary(r_dec, inp_4096, MODE_PREFILL) is False

    r_leg = SimpleNamespace(_plan_ready=True, reuse_cache=True, kv_page_tokens=128, _spmd_cfg=spmd_off, config={})
    assert prefix_ckpt.should_split_at_page_boundary(r_leg, {**inp_4096, INPUT_IS_TARGET_VERIFY: True}, MODE_PREFILL) is False
    assert prefix_ckpt.should_split_at_page_boundary(r_leg, inp_4096, MODE_PREFILL) is True


def test_fp8_dense_dot_passes_tuned_value_and_qwen38_v7_shapes() -> None:
    """Verify Qwen3.8 shapes hit V7_TUNED and fp8_dense_dot forwards TunedValue into quantized_matmul_kernel."""
    import sys
    import types
    from unittest.mock import patch
    from rtp_llm.tpu.worker.modules.base import linear as lin_mod
    from rtp_llm.tpu.worker.quant import tuned_v7

    jax, jnp, _ = require_jax(1)
    q38_shapes = ((10752, 2560), (10240, 2560), (6144, 2560), (2560, 6144), (1280, 2560), (2560, 640), (2560, 768), (1536, 2560))
    for nb in (512, 1024, 2048, 4096):
        for no, ni in q38_shapes:
            hit = tuned_v7.lookup(nb, no, ni, "float8_e4m3fn", "float8_e4m3fn")
            assert hit is not None and len(hit) >= 3, f"missing V7_TUNED for ({nb}, {no}, {ni})"

    class _FakeTunedValue:
        def __init__(self, bbs: int, obs: int, ibs: int, nlm: int = 1) -> None:
            self.bbs, self.obs, self.ibs, self.nlm = bbs, obs, ibs, nlm

    seen: List[Any] = []

    def _spy_qmm(x: Any, wq: Any, ws: Any, *, x_q_dtype: Any = None, tuned_value: Any = None) -> Any:
        seen.append((x_q_dtype, tuned_value))
        return jax.lax.dot_general(x.astype(jnp.float32), wq.astype(jnp.float32), (((1,), (1,)), ((), ()))) * ws[None, :]

    fake_tbs = types.SimpleNamespace(
        get_tpu_version=lambda: 7,
        TunedKey=lambda *a: a,
        TUNED_BLOCK_SIZES={},
        TunedValue=_FakeTunedValue,
    )
    fake_qm = types.ModuleType("rtp_llm.tpu.worker.kernels.fp8.quantized_matmul")
    fake_qm.TunedValue = _FakeTunedValue  # type: ignore[attr-defined]
    fake_qm.quantized_matmul_kernel = _spy_qmm  # type: ignore[attr-defined]
    fake_qm.tuned_block_sizes = fake_tbs  # type: ignore[attr-defined]

    rng = np.random.default_rng(701)
    x = jnp.asarray(rng.normal(0.0, 0.2, (512, 2560)).astype(np.float32), jnp.bfloat16)
    wq, ws = lin_mod.requant_2d_fp8(jnp.asarray(rng.normal(0.0, 0.1, (1280, 2560)).astype(np.float32), jnp.bfloat16), jnp=jnp)
    with patch.object(jax, "default_backend", lambda: "tpu"), patch.dict(sys.modules, {
        "rtp_llm.tpu.worker.kernels.fp8.quantized_matmul": fake_qm,
        "rtp_llm.tpu.worker.kernels.fp8.quantized_matmul.tuned_block_sizes": fake_tbs,
    }):
        out = lin_mod.fp8_dense_dot(x, wq.astype(jnp.bfloat16), (wq, ws), out_dtype=jnp.bfloat16, lax=jax.lax, jnp=jnp)
    assert len(seen) == 1 and seen[0][0] == jnp.float8_e4m3fn and type(seen[0][1]) is _FakeTunedValue
    exp = tuned_v7.lookup(512, 1280, 2560, "float8_e4m3fn", "float8_e4m3fn")
    assert (seen[0][1].bbs, seen[0][1].obs, seen[0][1].ibs) == exp[:3]
    ref = jax.lax.dot_general(x.astype(jnp.float32), wq.astype(jnp.float32), (((1,), (1,)), ((), ()))) * ws[None, :]
    np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref, np.float32), atol=2e-2, rtol=2e-2)


def test_prefill_spmd_lax_scan_groups_and_last_only_sample_parity(tmp_path: Path) -> None:
    """Verify >=3 groups collapse layer_groups[1:] into one lax.scan executable and last_only_sample parity."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import cos_sim
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg38, pools_store, prefill_spmd, weights_pools as qwl
    from jax.sharding import Mesh

    jax, jnp, devs = require_jax(4)
    lt12 = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3
    cfg = qck.q38_config(num_hidden_layers=12, layer_types=lt12)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_12l_scan"), cfg, seed=709)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs[:4], ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh4 = Mesh(np.asarray(devs[:4], dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        mk_store = lambda: pools_store.Qwen38PoolStore(cfg, jnp, state_slots=4, ple_slots=4, kv_num_blocks=32, page_tokens=16, arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp")
        spmd_cp = qcfg38.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [32]}, visible_devices=4)
        pf_scan = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, mk_store(), spmd_cp, devices=devs[:4], gmm_fn=qck.ep_jax_gmm)
        assert len(pf_scan._scan_groups) == 2 and len(pf_scan._head_groups) + len(pf_scan._tail_groups) == 4
        pf_scan.warmup((32,), capture_aux=(False, True))
        assert any(type(k) is tuple and type(k[0]) is tuple and k[0] == ("prefill_scan", 2) for k in pf_scan._layer_exec._jitted)

        b = qck.q38_batch(tuple(range(1, 21)), tuple(range(20)), (0,), (20,), (0, 20), ((1, 2),), "prefill")
        smp_full, aux_full = pf_scan.forward(b, [1], capture_aux=True, last_only=False)
        smp_lo = np.asarray(pf_scan.forward(b, [1], capture_aux=False, last_only=True))
        smp_dev, aux_dev = pf_scan.forward(b, [2], capture_aux=True, last_only=False, last_only_sample=True)
        assert tuple(smp_dev.shape) == (1, cfg.hidden_size) and tuple(aux_dev.shape) == (32, cfg.hc_dim)
        assert cos_sim(np.asarray(smp_dev), smp_lo) >= 0.9999
        assert cos_sim(np.asarray(aux_dev)[:20], aux_full) >= 0.9999

        pf_nosc = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, mk_store(), spmd_cp, devices=devs[:4], gmm_fn=qck.ep_jax_gmm)
        pf_nosc._head_groups, pf_nosc._scan_groups, pf_nosc._tail_groups = pf_nosc._layer_groups, (), ()
        pf_nosc.refresh_ple_tables()
        pf_nosc.warmup((32,), capture_aux=(False,))
        smp_ref = pf_nosc.forward(b, [1], capture_aux=False, last_only=False)
        assert cos_sim(smp_full, smp_ref) >= 0.9999


def test_pd_kv_wire_linear_vectorized_zero_cache_parity() -> None:
    """Verify batched live-slot read + global zero_blk cache matches per-block pack_linear_block byte-for-byte."""
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg38, pd_kv_wire
    from rtp_llm.tpu.worker.runtime import pd_wire

    nv, dk, dv, nk, km1 = 4, 8, 8, 2, 3
    g_dim = 2 * nk * dk + nv * dv
    rng = np.random.default_rng(719)
    rec_pool = np.zeros((4, nv, dk, dv), dtype=np.float32)
    conv_pool = np.zeros((4, g_dim, km1), dtype=np.float32)
    rec_pool[2] = rng.normal(0.0, 0.25, (nv, dk, dv)).astype(np.float32)
    conv_pool[2] = rng.normal(0.0, 0.25, (g_dim, km1)).astype(np.float32)

    cfg = SimpleNamespace(
        gdn_layers=(0, 1), linear_num_key_heads=nk, linear_num_value_heads=nv,
        linear_key_head_dim=dk, linear_value_head_dim=dv, linear_conv_kernel_dim=km1 + 1, gdn_conv_dim=g_dim,
    )
    st = SimpleNamespace(gdn_recurrent={0: rec_pool, 1: rec_pool * 0.5}, gdn_conv={0: conv_pool, 1: conv_pool * 0.5})
    runner = SimpleNamespace(
        qwen38_config=cfg, _store=st, pools=None, config={"ssm_state_dtype": "float32", "conv_state_dtype": "bfloat16"},
        _staged={"linear": {}}, _blk_to_slot={("linear", 31): 2}, _sync_store_to_pools=lambda **kw: None,
    )
    raw = pd_kv_wire.kv_wire_read(runner, list(range(32)), [0, 1], "linear")
    exp_parts: List[bytes] = []
    for lyr in (0, 1):
        for blk in range(32):
            s_a = st.gdn_recurrent[lyr][2] if blk == 31 else np.zeros((nv, dk, dv), np.float32)
            c_a = st.gdn_conv[lyr][2] if blk == 31 else np.zeros((g_dim, km1), np.float32)
            sw, cw = pd_wire.slice_linear_tp_shard(np.ascontiguousarray(s_a.swapaxes(-1, -2)), np.ascontiguousarray(c_a.T), 0, 1, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv)
            exp_parts.append(pd_wire.pack_linear_block(sw, cw, ssm_dtype="float32", conv_dtype="bfloat16"))
    assert raw == b"".join(exp_parts) and len(pd_kv_wire._ZERO_LINEAR_BLK_CACHE) >= 1


def test_pd_prefill_releases_moe_before_scan_w_and_drops_scan_pack_stacks(tmp_path: Path) -> None:
    """Verify is_pd_prefill frees dw._experts before _scan_w stacking and drops heavy _scan_pack/_layer_w stacks."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import decode_bf16_wire
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import prefill_scan_weights, runner as q38r

    require_jax(4)
    lt12 = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3
    cfg = qck.q38_config(num_hidden_layers=12, layer_types=lt12)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_12l_pd_oom"), cfg, seed=803)
    pools_16 = {
        "gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16},
        "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32},
    }
    observed_before_stack: List[Tuple[bool, bool, bool]] = []
    orig_build = prefill_scan_weights.build_prefill_layer_and_scan_weights

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        rcfg = qck.q38_runner_cfg(
            ckpt, pools=pools_16, pd_role="prefill", reuse_cache=False, decode_jit=False, segment_jit=False,
            prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[32], ple_placement="cpu",
        )
        r = q38r.Qwen38Runner(rcfg)

        def _spy_build(sc: Any, head_groups: Any, scan_groups: Any, tail_groups: Any, **kw: Any) -> Any:
            dw = r._device_weights
            experts_cleared = dw is not None and all(
                int(b.w13.size) == 0 and int(b.w2.size) == 0 and b.w13_scale is None and b.w2_scale is None
                for b in dw._experts.values()
            )
            bounds_cleared = bool(kw) and len(head_groups) >= 1 and bool(sc.c_stack)
            observed_before_stack.append((experts_cleared, bounds_cleared, bool("drop_scan_stacks" in kw and kw["drop_scan_stacks"])))
            return orig_build(sc, head_groups, scan_groups, tail_groups, **kw)

        with patch.object(prefill_scan_weights, "build_prefill_layer_and_scan_weights", side_effect=_spy_build):
            r.init()

        assert observed_before_stack == [(True, True, True)]
        pf = r._prefill_spmd
        assert pf is not None and len(pf._scan_groups) == 2 and pf._scan_w is not None
        assert all(lw.bound is None for lw in pf._layers)
        assert r._seg_weights._spmd_scan_cache is None
        assert r._device_weights._prestacked_scan_pack is None
        sc = pf._scan_pack
        assert sc.c_stack == () and sc.g_stack == () and sc.q_stack == () and sc.p_stack == ()
        assert sc.fp8_c_stack == () and sc.fp8_g_stack == () and sc.fp8_q_stack == ()
        assert sc.c_specs and sc.m_flat and sc.c_rb is not None
        scanned_ids = {i for g in pf._scan_groups for i in g.layer_indices}
        keep_ids = {i for g in (*pf._head_groups, *pf._tail_groups) for i in g.layer_indices}
        assert all(pf._layer_w[i] == () for i in scanned_ids)
        assert all(len(pf._layer_w[i]) == 5 for i in keep_ids)

        out = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: list(range(1, 21)), INPUT_POSITIONS: list(range(20)),
            INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [20], INPUT_CU_SEQLENS: [0, 20],
            INPUT_BLOCK_TABLES: [[1, 2]], INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert out.shape == (20, cfg.hidden_size) and not np.any(np.isnan(out))
        assert pf.stats()["recompile_guard"]["last_executable_delta"] == 0
        r.close()


def test_leaf_by_leaf_scan_w_matches_full_tree_stack_sharding_and_outputs(tmp_path: Path) -> None:
    """Verify leaf-by-leaf _scan_w matches full-tree jax.jit(stack) in values, shapes, dtypes, and shardings."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg38, pools_store, prefill_spmd, weights_pools as qwl
    from jax.sharding import Mesh

    jax, jnp, devs = require_jax(4)
    lt12 = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3
    cfg = qck.q38_config(num_hidden_layers=12, layer_types=lt12)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_12l_leaf_stack"), cfg, seed=809)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs[:4], ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh4 = Mesh(np.asarray(devs[:4], dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        store = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=4, ple_slots=4, kv_num_blocks=32, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp",
        )
        spmd_cp = qcfg38.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [32]}, visible_devices=4)
        pf = prefill_spmd.Qwen38SpmdPrefill(
            cfg, sw, store, spmd_cp, devices=devs[:4], gmm_fn=qck.ep_jax_gmm,
            drop_scan_cache=False, keep_scanned_layer_w=False,
        )
        sc = sw._spmd_scan_cache
        assert sc is not None
        full_lw, full_specs = qwl._slice_per_layer_scan_weights(sc, pf._P)
        base_sp = tuple(full_specs[i] for i in pf._scan_groups[0].layer_indices)
        ref_specs = jax.tree_util.tree_map(lambda sp: pf._P(None, *tuple(sp)), base_sp, is_leaf=lambda x: type(x) is type(pf._P()))
        sh_scan = jax.tree_util.tree_map(lambda sp: jax.sharding.NamedSharding(pf._mesh, sp), ref_specs, is_leaf=lambda x: type(x) is type(pf._P()))
        raw_ws = [tuple(full_lw[i] for i in g.layer_indices) for g in pf._scan_groups]
        ref_scan_w = jax.jit(lambda ws: jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *ws), out_shardings=sh_scan)(raw_ws)

        got_leaves = jax.tree_util.tree_leaves(pf._scan_w)
        ref_leaves = jax.tree_util.tree_leaves(ref_scan_w)
        assert len(got_leaves) == len(ref_leaves) and len(got_leaves) > 0
        for g_arr, r_arr in zip(got_leaves, ref_leaves):
            assert tuple(g_arr.shape) == tuple(r_arr.shape)
            assert g_arr.dtype == r_arr.dtype
            assert tuple(g_arr.sharding.spec) == tuple(r_arr.sharding.spec)
            np.testing.assert_allclose(np.asarray(g_arr), np.asarray(r_arr), atol=0.0, rtol=0.0)


def test_colocated_prefill_and_decode_rs_preserves_scan_cache_and_runs_both(tmp_path: Path) -> None:
    """Verify non-PD colocated runner preserves _spmd_scan_cache for decode_rs while keeping early MoE release."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import decode_bf16_wire
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import runner as q38r
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    require_jax(8)
    lt12 = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3
    cfg = qck.q38_config(
        num_hidden_layers=12, layer_types=lt12,
        num_attention_heads=8, num_key_value_heads=2,
        linear_num_key_heads=8, linear_num_value_heads=8, num_experts=8,
    )
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_12l_coloc"), cfg, seed=811)
    pools_16 = {
        "gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16},
        "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32},
    }
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=False, decode_jit=False, segment_jit=True,
            prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep",
            cp_size=8, dp_size=8, ep_size=8, segment_rs=8, segment_rs_pool=True,
            prefill_token_buckets=[32], decode_buckets=[8], ple_placement="cpu",
        ))
        r.init()
        pf, rs = r._prefill_spmd, r._decode_rs
        assert pf is not None and rs is not None
        assert r._seg_weights._spmd_scan_cache is not None and bool(r._seg_weights._spmd_scan_cache.c_stack)
        assert all(pf._layer_w[i] == () for g in pf._scan_groups for i in g.layer_indices)
        assert all(int(b.w13.size) == 0 and int(b.w2.size) == 0 for b in r._device_weights._experts.values())

        h_pre = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: list(range(1, 17)), INPUT_POSITIONS: list(range(16)),
            INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [16], INPUT_CU_SEQLENS: [0, 16],
            INPUT_BLOCK_TABLES: [[1]], INPUT_REQUEST_IDS: [5], INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert h_pre.shape == (16, cfg.hidden_size) and not np.any(np.isnan(h_pre))

        h_dec = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: [42], INPUT_POSITIONS: [16],
            INPUT_SEQ_LENS: [16], INPUT_Q_LENS: [1], INPUT_CU_SEQLENS: [0, 1],
            INPUT_BLOCK_TABLES: [[1, 2]], INPUT_REQUEST_IDS: [5], INPUT_MODE: MODE_DECODE,
        })["hidden_states"])
        assert rs.weights_ready() is True and rs.scan_pack() is not None and bool(rs.scan_pack().c_stack)
        assert h_dec.shape == (1, cfg.hidden_size) and not np.any(np.isnan(h_dec))
        r.close()


def test_zero_d2h_aux_prefill_single_and_multi_seq_expands_hidden_to_wire(tmp_path: Path) -> None:
    """Verify zero_d2h_aux prefill (capture_aux + cache_device_hidden + last_token_only) expands 1/n_seq rows to total_tokens."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import cos_sim, decode_bf16_wire
    from rtp_llm.tpu.protocol import (
        AUX_HIDDEN_STATES_KEY,
        DEVICE_HIDDEN_HANDLE_KEY,
        INPUT_CACHE_DEVICE_HIDDEN,
        INPUT_CAPTURE_AUX_HIDDEN,
        INPUT_LAST_TOKEN_ONLY,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge, runner as q38r
    from rtp_llm.tpu.worker.runtime import bf16_wire
    from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS

    jax, jnp, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_zero_d2h_aux"), cfg, seed=821)
    pools_16 = {
        "gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16},
        "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32},
    }
    toks_40 = [int((i * 13 + 3) % 90) + 1 for i in range(40)]

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=False, decode_jit=False, segment_jit=False,
            mtp_num_blocks=16, async_max_in_flight=2, prefill_parallel_mode="cp_ep",
            cp_size=4, ep_size=4, prefill_token_buckets=[64], ple_placement="cpu",
        ))
        r.init()

        # 1. Single-sequence 40-token prefill: capture_aux=True + last_token_only=True WITHOUT cache_device_hidden returns full rows.
        base_single = {
            INPUT_TOKEN_IDS: toks_40, INPUT_POSITIONS: list(range(40)),
            INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [40], INPUT_CU_SEQLENS: [0, 40],
            INPUT_BLOCK_TABLES: [[1, 2, 3]], INPUT_REQUEST_IDS: [1], INPUT_MODE: MODE_PREFILL,
            INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True,
        }
        res_full = r.forward(base_single)
        h_ref = decode_bf16_wire(res_full["hidden_states"])
        aux_ref = decode_bf16_wire(res_full[AUX_HIDDEN_STATES_KEY])
        assert h_ref.shape == (40, cfg.hidden_size) and aux_ref.shape == (40, cfg.hc_dim)

        res_false_cache = r.forward({**base_single, INPUT_REQUEST_IDS: [2], INPUT_CACHE_DEVICE_HIDDEN: False})
        assert decode_bf16_wire(res_false_cache["hidden_states"]).shape == (40, cfg.hidden_size)
        assert decode_bf16_wire(res_false_cache[AUX_HIDDEN_STATES_KEY]).shape == (40, cfg.hc_dim)

        # 2. zero_d2h_aux single-seq 40-token prefill: must D2H 1 row, expand to 40 rows for wire, and keep 40-row aux on device.
        inp_z1 = {**base_single, INPUT_REQUEST_IDS: [3], INPUT_CACHE_DEVICE_HIDDEN: True}
        fut1, _, meta1 = r._dispatch_step(inp_z1)
        assert type(fut1) is mtp_bridge.DeviceOnlyAuxFuture
        assert fut1._lt_idx == [39] and fut1._total_tokens == 40
        assert int(fut1._hidden_fut.array.shape[0]) == 1 and int(meta1.total_tokens) == 40
        assert bf16_wire.hidden_to_wire(fut1.device_get(), meta1.total_tokens)[2] == [40, cfg.hidden_size]

        res_z1 = r.forward({**inp_z1, INPUT_REQUEST_IDS: [4]})
        assert AUX_HIDDEN_STATES_KEY not in res_z1 and DEVICE_HIDDEN_HANDLE_KEY in res_z1
        h_z1 = decode_bf16_wire(res_z1["hidden_states"])
        assert h_z1.shape == (40, cfg.hidden_size)
        assert cos_sim(h_z1[39:40], h_ref[39:40]) >= 0.9999
        assert np.all(h_z1[:39] == 0.0)
        dev_aux1 = np.asarray(r.async_chain.spec_cache.get_device_tensor(res_z1[DEVICE_HIDDEN_HANDLE_KEY], prefer_aux=True), np.float32)
        assert dev_aux1.shape == (40, cfg.hc_dim) and cos_sim(dev_aux1, aux_ref) >= 0.9999

        # 3. zero_d2h_aux multi-sequence (n_seq=2, q_lens=[15, 25]) prefill: expands 2 rows -> [14, 39] in 40-row wire.
        base_multi = {
            INPUT_TOKEN_IDS: toks_40, INPUT_POSITIONS: list(range(15)) + list(range(25)),
            INPUT_SEQ_LENS: [0, 0], INPUT_Q_LENS: [15, 25], INPUT_CU_SEQLENS: [0, 15, 40],
            INPUT_BLOCK_TABLES: [[4], [5, 6]], INPUT_REQUEST_IDS: [5, 6], INPUT_MODE: MODE_PREFILL,
            INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True,
        }
        res_mref = r.forward(base_multi)
        h_mref = decode_bf16_wire(res_mref["hidden_states"])
        aux_mref = decode_bf16_wire(res_mref[AUX_HIDDEN_STATES_KEY])

        res_zm = r.forward({**base_multi, INPUT_REQUEST_IDS: [7, 8], INPUT_CACHE_DEVICE_HIDDEN: True})
        assert AUX_HIDDEN_STATES_KEY not in res_zm and DEVICE_HIDDEN_HANDLE_KEY in res_zm
        h_zm = decode_bf16_wire(res_zm["hidden_states"])
        assert h_zm.shape == (40, cfg.hidden_size)
        assert cos_sim(h_zm[[14, 39]], h_mref[[14, 39]]) >= 0.9999
        mask_other = np.ones((40,), dtype=bool)
        mask_other[[14, 39]] = False
        assert np.all(h_zm[mask_other] == 0.0)
        dev_auxm = np.asarray(r.async_chain.spec_cache.get_device_tensor(res_zm[DEVICE_HIDDEN_HANDLE_KEY], prefer_aux=True), np.float32)
        assert dev_auxm.shape == (40, cfg.hc_dim) and cos_sim(dev_auxm, aux_mref) >= 0.9999

        # 4. Fallback slicing when executor returns full 40 rows under zero_d2h_aux + explicit fail-loud on missing lt_idx.
        orig_pf = r._prefill_spmd
        r._prefill_spmd = SimpleNamespace(try_forward=lambda _b, _q, _s, **_kw: (
            jnp.asarray(h_ref, jnp.float32), jnp.asarray(aux_ref, jnp.float32),
        ))
        try:
            fut_fb, _, meta_fb = r._dispatch_step({**base_single, INPUT_REQUEST_IDS: [9], INPUT_CACHE_DEVICE_HIDDEN: True})
            assert type(fut_fb) is mtp_bridge.DeviceOnlyAuxFuture and fut_fb._lt_idx == [39]
            assert int(fut_fb._hidden_fut.array.shape[0]) == 1
            assert bf16_wire.hidden_to_wire(fut_fb.device_get(), meta_fb.total_tokens)[2] == [40, cfg.hidden_size]
        finally:
            r._prefill_spmd = orig_pf

        bad_fut = mtp_bridge.DeviceOnlyAuxFuture(np.zeros((1, 4), np.float32), np.zeros((40, 8), np.float32), lt_idx=None, total_tokens=40)
        with pytest.raises(ValueError, match="missing matching lt_idx"):
            bad_fut.device_get()
        r.close()


def test_mtp_bridge_runner_commit_decodes_wire_tuple_and_handles(tmp_path: Path) -> None:
    """Regression: runner_mtp_commit/commit_fast/commit_and_propose_device decode wire 3-tuples, TensorPayloads, and handles."""
    from unittest.mock import patch
    import _qwen_test_ckpt as qck
    from _test_helpers import decode_bf16_wire
    from rtp_llm.tpu.protocol import (
        MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS,
        MTP_INPUT_PAIRED_HIDDENS, ProtocolError, TensorPayload,
    )
    from rtp_llm.tpu.worker.kernels import gmm as k_gmm
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge, mtp_exec, runner as q38r
    from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
    from rtp_llm.tpu.worker.runtime import bf16_wire

    jax, jnp, _ = require_jax(1)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mtp_wire_fix"), cfg, seed=829)
    pools_16 = {
        "gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16},
        "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32},
    }
    rng = np.random.default_rng(829)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=False, decode_jit=False, segment_jit=False,
            mtp_num_blocks=32, prefill_parallel_mode="single", decode_parallel_mode="single",
        ))
        r.init()
        face = r._mtp_face()
        acc, dkl = [[5], [7, 8]], [0, 0]
        h_np = rng.normal(0.0, 0.2, (3, cfg.hc_dim)).astype(np.float32)
        h_bf_np = bf16_wire.bf16_round_f32(h_np)
        ref = face.commit(acc, h_bf_np, [[1, 2], [3, 4]], dkl, skip_greedy=True)

        wire_all = bf16_wire.encode_bf16_wire(h_bf_np)
        base_in = {
            MTP_INPUT_ACCEPTED_TOKENS: acc,
            MTP_INPUT_DRAFT_BLOCK_TABLES: [[5, 6], [7, 8]],
            MTP_INPUT_DRAFT_KV_LENS: dkl,
            MTP_INPUT_PAIRED_HIDDENS: wire_all,
            "skip_greedy": True,
        }
        out_runner = r.mtp_commit(dict(base_in))
        assert out_runner["first_proposal"] == [0, 0] and out_runner["hidden_lens"] == [1, 2]
        assert decode_bf16_wire(out_runner["hiddens"]).shape == (3, cfg.hidden_size)
        np.testing.assert_allclose(decode_bf16_wire(out_runner["last_hidden"]), ref.last_hidden, atol=2e-2, rtol=1e-2)
        np.testing.assert_allclose(decode_bf16_wire(out_runner["multi_hiddens"]), np.concatenate(ref.multi_hiddens, 0), atol=2e-2, rtol=1e-2)

        # bytearray and memoryview wire tuples, plus list of wire 3-tuples and list of TensorPayloads.
        wire_ba = (bytearray(wire_all[0]), wire_all[1], list(wire_all[2]))
        wire_mv = (memoryview(wire_all[0]), wire_all[1], list(wire_all[2]))
        w0, w1 = bf16_wire.encode_bf16_wire(h_bf_np[:1]), bf16_wire.encode_bf16_wire(h_bf_np[1:])
        for idx, variant in enumerate((
            wire_ba,
            wire_mv,
            [w0, w1],
            [TensorPayload.from_wire(w0), TensorPayload.from_wire(w1)],
        )):
            bts_v = [[9 + idx * 4, 10 + idx * 4], [11 + idx * 4, 12 + idx * 4]]
            res_v = mtp_bridge.runner_mtp_commit(r, face, {**base_in, MTP_INPUT_DRAFT_BLOCK_TABLES: bts_v, MTP_INPUT_PAIRED_HIDDENS: variant})
            np.testing.assert_allclose(decode_bf16_wire(res_v["last_hidden"]), ref.last_hidden, atol=2e-2, rtol=1e-2)

        # DevicePairedHiddens with row permutation + last_only_rows=True and DeviceOnlyAuxFuture handle.
        h_perm_dev = face._place_repl(h_bf_np[[1, 2, 0]])
        out_dev = r.mtp_commit({
            **base_in,
            MTP_INPUT_DRAFT_BLOCK_TABLES: [[25, 26], [27, 28]],
            MTP_INPUT_PAIRED_HIDDENS: mtp_mod.DevicePairedHiddens(h_perm_dev, rows=[2, 0, 1]),
            "last_only_rows": True,
        })
        assert out_dev["wire_hiddens_skipped"] is True and out_dev["last_only_rows_used"] is True
        np.testing.assert_allclose(decode_bf16_wire(out_dev["last_hidden"]), np.stack([ref.hiddens[0][-1], ref.hiddens[1][-1]], 0), atol=2e-2, rtol=1e-2)
        np.testing.assert_allclose(decode_bf16_wire(out_dev["last_multi_hidden"]), ref.last_hidden, atol=2e-2, rtol=1e-2)

        aux_fut = mtp_bridge.DeviceOnlyAuxFuture(jnp.zeros((2, cfg.hidden_size), jnp.float32), face._place_repl(h_bf_np), lt_idx=[0, 2], total_tokens=3)
        res_fut, _ = mtp_bridge.commit_fast(face, acc, aux_fut, [[1, 2], [3, 4]], dkl, skip_greedy=True)
        np.testing.assert_allclose(res_fut.last_hidden, ref.last_hidden, atol=2e-2, rtol=1e-2)

        # commit_and_propose_device accepts wire 3-tuple too and matches plain numpy input.
        rr_w, f_toks_w, _, _ = mtp_bridge.commit_and_propose_device(face, acc, wire_all, [[5, 6], [7, 8]], dkl, 3)
        rr_n, f_toks_n, _, _ = mtp_bridge.commit_and_propose_device(face, acc, h_bf_np, [[9, 10], [11, 12]], dkl, 3)
        assert tuple(rr_w.draft_ids_device.shape) == (2, 3) and tuple(f_toks_w.shape) == (2,)
        np.testing.assert_array_equal(np.asarray(rr_w.draft_ids_device), np.asarray(rr_n.draft_ids_device))
        np.testing.assert_array_equal(np.asarray(f_toks_w), np.asarray(f_toks_n))
        np.testing.assert_allclose(np.asarray(rr_w.last_hidden), np.asarray(rr_n.last_hidden), atol=0.0, rtol=0.0)

        with pytest.raises(ProtocolError):
            mtp_bridge.commit_fast(face, acc, (b"short", "bfloat16", [3, cfg.hc_dim]), [[1, 2], [3, 4]], dkl)
        with pytest.raises(mtp_exec.MtpDeviceError):
            mtp_bridge.commit_fast(face, acc, bf16_wire.encode_bf16_wire(np.zeros((3, cfg.hc_dim // 2), np.float32)), [[1, 2], [3, 4]], dkl)
        r.close()
