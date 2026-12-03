# -*- coding: utf-8 -*-
"""Qwen3.5 P3 Zero-Recompile 3-regime, Ring-Q CP=8 parity, GDN multi-seq, and Whale v11 tests."""
from __future__ import annotations

from typing import List
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _prefill_zero_recompile_harness import (
    ALL_REGIMES,
    RegimeProbeCase,
    build_standard_three_regime_cases,
    check_output_finite,
    run_three_regime_verification,
)
from _test_helpers import cos_sim, decode_bf16_wire, require_jax
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_Q_LENS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.core.prefill_contract import (
    DEFAULT_PREFILL_Q_BUCKETS,
    Q_CHUNK,
    RuntimeCompileError,
    ZeroRecompileGuard,
)
from rtp_llm.tpu.worker.models import qwen35 as q35
from rtp_llm.tpu.worker.models.qwen35 import kv_wire_io
from rtp_llm.tpu.worker.models.qwen35.cp_paged_attn import _paged_attn_jax, _paged_attn_pallas
from rtp_llm.tpu.worker.modules.attention import gqa_rpa as mod_rpa
from rtp_llm.tpu.worker.runtime import pd_wire as rt_pd


def _rcfg(ckpt: str, **kw):
    return {"model_path": ckpt, "pools": qck.q35_pools(num_blocks=64, page_size=16, slots=16), **kw}


def _single_group_cfg():
    return qck.q35_config(
        _text={
            "num_hidden_layers": 2,
            "full_attention_interval": 1,
            "layer_types": ["full_attention", "full_attention"],
            "max_position_embeddings": 8192,
            "mtp_num_hidden_layers": 0,
        }
    )


def _hybrid_fast_cfg():
    return qck.q35_config(
        _text={
            "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 8192,
            "mtp_num_hidden_layers": 0,
        }
    )


def test_qwen35_contract_defaults_and_warmup_12_executables(tmp_path) -> None:
    """Verify Q_BUCKETS/Q_CHUNK defaults, tight S_max, AOT warmup=12 executables, and RuntimeCompileError."""
    require_jax(8)
    assert q35.DEFAULT_PREFILL_Q_BUCKETS == DEFAULT_PREFILL_Q_BUCKETS == (512, 1024, 2048, 4096)
    assert q35.Q_CHUNK == Q_CHUNK == 4096
    assert q35.DEFAULT_PREFILL_TOKEN_BUCKETS == (128, 256, 512, 1024, 2048, 4096, 8192)
    assert q35.resolve_qwen35_s_max({"pd_role": "prefill"}) == 1
    assert q35.resolve_qwen35_s_max({"max_context_batch_size": 1}) == 1
    assert q35.resolve_qwen35_s_max({"max_context_batch_size": 16}, gdn_slots=64) == 8
    assert q35.resolve_qwen35_s_max({"prefill_s_max": 4}, gdn_slots=64) == 4

    ckpt = qck.write_q35_ckpt(str(tmp_path / "w12"), _single_group_cfg(), shards=1)
    runner = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=qck.q35_pools(num_blocks=128, page_size=128, slots=16),
            pd_role="prefill",
            decode_buckets=[1, 2, 4],
            prefill_parallel_mode="cp_ep",
            decode_parallel_mode="single",
            cp_size=8,
            ep_size=8,
            aot_dispatch=True,
        )
    )
    runner.init()
    ex = runner._executor
    assert ex._prefill_buckets == (512, 1024, 2048, 4096)
    assert ex.prefill_contract.q_chunk == 4096
    assert ex._s_max == 1
    assert ex.warmed_prefill_buckets == [512, 1024, 2048, 4096]
    assert ex.warmed_decode_buckets == []
    assert ex._layer_exec.executable_count("prefill") == 12
    assert ex._layer_exec.executable_count("decode") == 0
    assert ex._prefill_guard_armed is True
    aot_st = ex._aot.stats()
    assert ex._aot is not None and (aot_st["jit_calls"] + aot_st["aot_calls"]) >= 16
    with pytest.raises(RuntimeCompileError):
        ex._get_embed_fn(is_prefill=True, tb=999, stage_entry=False)


def test_qwen35_three_regime_zero_recompile_ps16_and_ps128(tmp_path) -> None:
    """Verify ZeroRecompileGuard across pure_cold, cache_reuse, and long_chunked for ps=16 and ps=128."""
    jax, _, _ = require_jax(8)
    q_bkt = (64, 128, 256, 512)
    for ps_val in (16, 128):
        ckpt = qck.write_q35_ckpt(str(tmp_path / f"zr_{ps_val}"), _hybrid_fast_cfg(), shards=1)
        runner = q35.Qwen35Runner(
            _rcfg(
                ckpt,
                pools=qck.q35_pools(num_blocks=128, page_size=ps_val, slots=16),
                prefill_token_buckets=list(q_bkt),
                decode_buckets=[1],
                prefill_parallel_mode="cp_ep",
                decode_parallel_mode="single",
                cp_size=8,
                ep_size=8,
                reuse_cache=True,
                prefill_s_max=4,
            )
        )
        runner.init()
        ex = runner._executor
        assert ex._prefill_guard_armed is True

        cases = build_standard_three_regime_cases(
            q_buckets=q_bkt,
            page_size=ps_val,
            s_max=4,
            small_t=max(1, q_bkt[0] - 9),
            hit_lens=(0, max(1, ps_val // 2), ps_val, 2 * ps_val + 5),
            long_tokens=max(q_bkt) * 2 + 19,
        )
        req_seq = [1000]
        split_calls = []
        orig_split = q35.run_boundary_split_forward
        seed_map = {}

        def _warmup_and_seed():
            for idx, case in enumerate(cases):
                if case.has_prefix and int(case.seq_lens[0]) > 0:
                    h = int(case.seq_lens[0])
                    n_p = max(1, (h + ps_val - 1) // ps_val)
                    p_blks = [30 + idx * 8 + b for b in range(n_p)]
                    seed_rid = 8000 + idx
                    s_toks = [((i * 11 + 3) % 90) + 1 for i in range(h)]
                    runner.forward(
                        qck.q35_req(
                            s_toks,
                            [0],
                            [0, h],
                            [p_blks],
                            MODE_PREFILL,
                            **{
                                INPUT_Q_LENS: [h],
                                INPUT_CACHE_BLOCK_TABLES: {"full": [p_blks], "linear": [p_blks]},
                                "request_ids": [seed_rid],
                            },
                        )
                    )
                    seed_map[case.name] = (seed_rid, p_blks)

        def _spy_split(r_arg, inp_arg, **kw):
            split_calls.append(int(inp_arg["cu_seqlens"][-1]))
            return orig_split(r_arg, inp_arg, **kw)

        def _run_case(case: RegimeProbeCase):
            req_seq[0] += 1
            rid_base = req_seq[0] * 10
            q_l = list(case.q_lens)
            s_l = list(case.seq_lens)
            cu = [0]
            for ql in q_l:
                cu.append(cu[-1] + int(ql))
            tot = cu[-1]
            if case.name in seed_map:
                seed_rid, p_blks = seed_map[case.name]
                h = int(s_l[0])
                n_tot_b = max(1, (h + int(q_l[0]) + ps_val - 1) // ps_val)
                extra_b = [50 + b for b in range(max(0, n_tot_b - len(p_blks)))]
                bts = [p_blks + extra_b]
                cbt = {"full": bts, "linear": bts}
                rids = [rid_base] if (h % ps_val == 0) else [seed_rid]
            else:
                bts = []
                for idx, (sl0, ql0) in enumerate(zip(s_l, q_l)):
                    n_blk = max(1, (int(sl0) + int(ql0) + ps_val - 1) // ps_val)
                    base_blk = 1 + idx * 12
                    bts.append([base_blk + b for b in range(n_blk)])
                cbt = None
                rids = [rid_base + i for i in range(len(s_l))]
            toks = [((i * 13 + 5) % 90) + 1 for i in range(tot)]
            req = qck.q35_req(
                toks,
                s_l,
                cu,
                bts,
                MODE_MIXED if any(s > 0 for s in s_l) and any(s == 0 for s in s_l) else MODE_PREFILL,
                **{
                    INPUT_Q_LENS: q_l,
                    INPUT_LAST_TOKEN_ONLY: case.last_only,
                    "request_ids": rids,
                    **({INPUT_CACHE_BLOCK_TABLES: cbt} if cbt is not None else {}),
                },
            )
            if case.has_mm:
                h_sz = int(runner.qwen35_config.hidden_size)
                req["multimodal_features"] = [np.ones((2, h_sz), dtype=np.float32) * 0.1]
                req["multimodal_feature_locs"] = [0]
            out = runner.forward(req)
            arr = decode_bf16_wire(out["hidden_states"])
            exp_rows = len(s_l) if case.last_only else tot
            assert arr.shape == (exp_rows, int(runner.qwen35_config.hidden_size))
            return arr

        with patch.object(q35, "run_boundary_split_forward", side_effect=_spy_split):
            summary = run_three_regime_verification(
                step_fn=_run_case,
                cases=cases,
                warmup_fn=_warmup_and_seed,
                jax_mod=jax,
                layer_exec=ex._layer_exec,
                contract=ex.prefill_contract,
                strict=True,
                require_all_regimes=True,
            )
        assert summary.regimes_covered == ALL_REGIMES
        assert summary.all_passed is True
        assert summary.total_compile_events == 0
        assert summary.total_executable_delta == 0
        assert len(split_calls) == 1 and split_calls[0] > max(q_bkt)


def test_qwen35_ring_q_cp8_and_gdn_multiseq_parity(tmp_path) -> None:
    """Verify Ring-Q cp=8 (num_kv_heads=2 < 8) parity vs cp=1 and GDN multi-seq chunked parity."""
    jax, jnp, _ = require_jax(8)
    cfg = _hybrid_fast_cfg()
    assert cfg.num_key_value_heads == 2
    ckpt = qck.write_q35_ckpt(str(tmp_path / "cp8_par"), cfg, shards=1)
    pools = qck.q35_pools(num_blocks=64, page_size=16, slots=8)
    r_ref = q35.Qwen35Runner(_rcfg(ckpt, pools=pools, prefill_token_buckets=[64, 128], decode_buckets=[1]))
    r_cp8 = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=pools,
            prefill_token_buckets=[64, 128],
            decode_buckets=[1],
            prefill_parallel_mode="cp_ep",
            decode_parallel_mode="single",
            cp_size=8,
            ep_size=8,
            reuse_cache=True,
        )
    )
    r_ref.init()
    r_cp8.init()

    om_cp = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=8)
    _, bt_stripe = q35.sync_kv_block_locs(om_cp, [[10 + i for i in range(8)]], ["stripe-check"], 8, 1, stripe_cp=True)
    ranks_used = [int(v) // 8 for v in bt_stripe[0]]
    assert sorted(ranks_used) == list(range(8)) and ranks_used == [((10 + i - 1) % 8) for i in range(8)]

    toks_a = [((i * 7 + 3) % 95) + 1 for i in range(96)]
    p_cold_ref = r_ref.forward(qck.q35_req(toks_a[:64], [0], [0, 64], [[1, 2, 3, 4]], MODE_PREFILL, **{INPUT_Q_LENS: [64], "request_ids": [1]}))
    p_cold_cp8 = r_cp8.forward(qck.q35_req(toks_a[:64], [0], [0, 64], [[1, 2, 3, 4]], MODE_PREFILL, **{INPUT_Q_LENS: [64], "request_ids": [1]}))
    assert cos_sim(p_cold_ref["hidden_states"], p_cold_cp8["hidden_states"]) >= 0.999

    p_cont_ref = r_ref.forward(qck.q35_req(toks_a[64:96], [64], [0, 32], [[1, 2, 3, 4, 5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [32], "request_ids": [1]}))
    p_cont_cp8 = r_cp8.forward(qck.q35_req(toks_a[64:96], [64], [0, 32], [[1, 2, 3, 4, 5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [32], "request_ids": [1]}))
    assert cos_sim(p_cont_ref["hidden_states"], p_cont_cp8["hidden_states"]) >= 0.999

    p_pack_ref = r_ref.forward(
        qck.q35_req(toks_a[:64], [0, 0], [0, 24, 64], [[7, 8], [9, 10, 11]], MODE_PREFILL, **{INPUT_Q_LENS: [24, 40], "request_ids": [2, 3]})
    )
    p_pack_cp8 = r_cp8.forward(
        qck.q35_req(toks_a[:64], [0, 0], [0, 24, 64], [[7, 8], [9, 10, 11]], MODE_PREFILL, **{INPUT_Q_LENS: [24, 40], "request_ids": [2, 3]})
    )
    assert cos_sim(p_pack_ref["hidden_states"], p_pack_cp8["hidden_states"]) >= 0.999

    # GDN multi-seq packed + continuing has_g + starts resets + page taps parity vs token-by-token reference
    rng = np.random.default_rng(42)
    t_tot, nk, nv, dk, dv, n_slots, k_taps = 48, 2, 4, 8, 8, 4, 3
    q_np = (rng.standard_normal((t_tot, nk, dk)) * 0.3).astype(np.float32)
    k_np = (rng.standard_normal((t_tot, nk, dk)) * 0.3).astype(np.float32)
    v_np = (rng.standard_normal((t_tot, nv, dv)) * 0.3).astype(np.float32)
    a_np = (rng.standard_normal((t_tot, nv)) * 0.2).astype(np.float32)
    b_np = (rng.standard_normal((t_tot, nv)) * 0.2).astype(np.float32)
    alog_np = rng.uniform(0.1, 1.0, (nv,)).astype(np.float32)
    dtb_np = (rng.standard_normal((nv,)) * 0.1).astype(np.float32)
    rin_np = (rng.standard_normal((n_slots, nv, dk, dv)) * 0.2).astype(np.float32)
    has_np = np.array([True, False, True, False], dtype=bool)
    val_np = np.array([True] * 40 + [False] * 8, dtype=bool)
    sid_np = np.array([0] * 14 + [1] * 16 + [2] * 10 + [0] * 8, dtype=np.int32)
    starts_np = np.zeros((t_tot,), dtype=bool)
    starts_np[0] = starts_np[14] = starts_np[30] = True
    tap_np = np.full((t_tot,), -1, dtype=np.int32)
    tap_np[7], tap_np[23], tap_np[39] = 0, 1, 2

    from rtp_llm.tpu.worker.models.qwen35.gdn_prefill import _gdn_multi_seq_recurrence

    o_ker, r_ker, taps_ker = _gdn_multi_seq_recurrence(
        jnp.asarray(q_np), jnp.asarray(k_np), jnp.asarray(v_np), jnp.asarray(a_np), jnp.asarray(b_np),
        jnp.asarray(alog_np), jnp.asarray(dtb_np), jnp.asarray(rin_np), jnp.asarray(has_np),
        jnp.asarray(val_np), jnp.asarray(starts_np), jnp.asarray(sid_np),
        n_slots, 0, True, nk, nv, dk, dv, None, 1, jnp, jax.lax, tap_slot=jnp.asarray(tap_np), tap_slots=k_taps,
    )
    o_ref = np.zeros((t_tot, nv, dv), dtype=np.float32)
    r_ref_out = np.zeros((n_slots, nv, dk, dv), dtype=np.float32)
    taps_ref = np.zeros((k_taps, nv, dk, dv), dtype=np.float32)
    h_cur, prev_s = np.zeros((nv, dk, dv), dtype=np.float32), -1
    for t in range(t_tot):
        if not val_np[t]:
            continue
        s = int(sid_np[t])
        if starts_np[t]:
            h_cur = rin_np[s].copy() if has_np[s] else np.zeros((nv, dk, dv), dtype=np.float32)
        elif s != prev_s:
            h_cur = np.zeros((nv, dk, dv), dtype=np.float32)
        qt = q_np[t] / np.sqrt(np.sum(q_np[t] ** 2, axis=-1, keepdims=True) + 1e-6) * (dk ** -0.5)
        kt = k_np[t] / np.sqrt(np.sum(k_np[t] ** 2, axis=-1, keepdims=True) + 1e-6)
        gx = a_np[t] + dtb_np
        sp = np.where(gx > 20.0, gx, np.log1p(np.exp(np.minimum(gx, 20.0))))
        gl = -np.exp(np.minimum(alog_np, 30.0)) * sp
        bt = 1.0 / (1.0 + np.exp(-b_np[t]))
        hd = h_cur * np.exp(gl)[:, None, None]
        kr = np.repeat(kt, nv // nk, axis=0)
        h_cur = hd + kr[:, :, None] * (bt[:, None] * (v_np[t] - np.einsum("hk,hkv->hv", kr, hd)))[:, None, :]
        o_ref[t] = np.einsum("hk,hkv->hv", np.repeat(qt, nv // nk, axis=0), h_cur)
        r_ref_out[s] = h_cur
        if tap_np[t] >= 0:
            taps_ref[int(tap_np[t])] = h_cur
        prev_s = s
    np.testing.assert_allclose(np.asarray(o_ker), o_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(r_ker), r_ref_out, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(taps_ker), taps_ref, atol=1e-4, rtol=1e-4)


def test_qwen35_whale_v11_blocker_guards(tmp_path) -> None:
    """Verify Whale v11 fixes: prefill host offload + S_max=1 + can_dec=False, lazy linear layers, bucketed full KV wire."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "v11"), _hybrid_fast_cfg(), shards=1)

    # 1. Blocker A: pd_role='prefill' -> S_max=1, can_dec=False, 0 device arrays in GdnRequestStateCycle, reuse preserved
    r_pre = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=qck.q35_pools(num_blocks=32, page_size=8, slots=16),
            pd_role="prefill",
            reuse_cache=True,
            prefill_token_buckets=[16, 32],
            decode_buckets=[1, 2, 4],
        )
    )
    r_pre.init()
    assert r_pre._executor._s_max == 1
    assert r_pre._executor.warmed_decode_buckets == []
    assert r_pre._gdn_cycle._offload_to_host is True

    toks = [((i * 5 + 1) % 80) + 1 for i in range(24)]
    for rid in range(1, 6):
        r_pre.forward(
            qck.q35_req(
                toks[:16], [0], [0, 16], [[1, 2]], MODE_PREFILL,
                **{INPUT_Q_LENS: [16], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2]], "linear": [[1, 2]]}, "request_ids": [rid]},
            )
        )
    assert len(r_pre._gdn_cycle._states) == 5
    for st in r_pre._gdn_cycle._states.values():
        assert all((a is None or type(a) is np.ndarray) for a in (*st.conv, *st.recurrent))
    hit_out = r_pre.forward(
        qck.q35_req(
            toks[16:24], [16], [0, 8], [[1, 2, 3]], MODE_PREFILL,
            **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 3]], "linear": [[1, 2, 3]]}, "request_ids": [99]},
        )
    )
    assert check_output_finite(decode_bf16_wire(hit_out["hidden_states"]))

    # 2. Blocker B: linear kv_layers -> 0 JAX arrays; LazyGdnRow slices 1 layer; full kv_wire_io -> 0 recompiles
    r_dec = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=qck.q35_pools(num_blocks=32, page_size=8, slots=8),
            pd_role="decode",
            reuse_cache=True,
            allow_unseen_decode_state=True,
            prefill_token_buckets=[16],
            decode_buckets=[1, 2],
        )
    )
    r_dec.init()
    assert r_dec._executor.warmed_prefill_buckets == []
    r_dec.forward(qck.q35_req([7], [0], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [501]}))
    assert len(r_dec._gdn_cycle._states) == 1
    st_dec = next(iter(r_dec._gdn_cycle._states.values()))
    assert type(st_dec) is q35.GdnStackStates
    assert all(int(a.shape[0]) == 1 for a in (*st_dec.conv, *st_dec.recurrent) if a is not None)
    lin_lg = r_dec.kv_layers(tag="linear")
    assert lin_lg and all(len(grp.arrays) == 0 for grp in lin_lg.values())

    sliced_layers: List[int] = []

    class _SpySeq:
        def __getitem__(self, li: int) -> np.ndarray:
            sliced_layers.append(int(li))
            return np.zeros((2, 4, 2, 2), dtype=np.float32)

    class _SpyStack:
        def __init__(self) -> None:
            self.num_layers = 4
            self.rows = (0,)
            self.rec_stack = _SpySeq()
            self.conv_stack = _SpySeq()

    spy = _SpyStack()
    lazy = q35.LazyGdnRow(spy, 0, 4)
    _ = lazy.recurrent[2]
    assert sliced_layers == [2]

    full_ls = list(r_dec._executor.stage_full_attn_layers)
    raw3 = r_pre.kv_read([1, 2, 3], full_ls, tag="full")
    caches_before = (len(kv_wire_io._GATHER_JIT_CACHE), len(kv_wire_io._SCATTER_JIT_CACHE))
    sizes_before = {k: int(fn._cache_size()) for k, fn in (*kv_wire_io._GATHER_JIT_CACHE.items(), *kv_wire_io._SCATTER_JIT_CACHE.items())}
    assert r_dec.kv_write([1, 2, 3], full_ls, raw3, tag="full") == len(raw3)
    assert r_dec.kv_read([1, 2, 3], full_ls, tag="full") == raw3
    raw5 = r_pre.kv_read([1, 2, 3, 4, 5], full_ls, tag="full")
    assert r_dec.kv_write([1, 2, 3, 4, 5], full_ls, raw5, tag="full") == len(raw5)
    assert (len(kv_wire_io._GATHER_JIT_CACHE), len(kv_wire_io._SCATTER_JIT_CACHE)) == caches_before
    sizes_after = {k: int(fn._cache_size()) for k, fn in (*kv_wire_io._GATHER_JIT_CACHE.items(), *kv_wire_io._SCATTER_JIT_CACHE.items())}
    assert sizes_after == sizes_before


def test_qwen35_mtp_capture_aux_and_last_only_zero_recompile(tmp_path) -> None:
    """Verify MTP warmup warms 16 prefill executables and INPUT_CAPTURE_AUX_HIDDEN=True hits 0 runtime compiles."""
    jax, _, _ = require_jax(8)
    cfg = qck.q35_config(
        _text={
            "num_hidden_layers": 2,
            "full_attention_interval": 1,
            "layer_types": ["full_attention", "full_attention"],
            "max_position_embeddings": 8192,
            "mtp_num_hidden_layers": 1,
        }
    )
    ckpt = qck.write_q35_ckpt(str(tmp_path / "mtp16"), cfg, shards=1)
    runner = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=qck.q35_pools(mtp=8, num_blocks=128, page_size=128, slots=16),
            pd_role="prefill",
            mtp_num_blocks=8,
            decode_buckets=[1, 2],
            prefill_parallel_mode="cp_ep",
            decode_parallel_mode="single",
            cp_size=8,
            ep_size=8,
            aot_dispatch=True,
        )
    )
    runner.init()
    ex = runner._executor
    assert ex._warmup_capture_aux is True
    assert ex._layer_exec.executable_count("prefill") == 16
    assert ex._prefill_guard_armed is True

    h_sz = int(runner.qwen35_config.hidden_size)
    with ZeroRecompileGuard(jax, layer_exec=ex._layer_exec, strict=True) as guard:
        for idx, last_only in enumerate((False, True)):
            toks = [((i * 5 + 3 + idx) % 80) + 1 for i in range(48)]
            out = runner.forward(
                qck.q35_req(
                    toks,
                    [0],
                    [0, 48],
                    [[1 + idx]],
                    MODE_PREFILL,
                    **{
                        INPUT_Q_LENS: [48],
                        INPUT_CAPTURE_AUX_HIDDEN: True,
                        INPUT_LAST_TOKEN_ONLY: last_only,
                        "request_ids": [900 + idx],
                    },
                )
            )
            hid = decode_bf16_wire(out["hidden_states"])
            aux = decode_bf16_wire(out[AUX_HIDDEN_STATES_KEY])
            exp_rows = 1 if last_only else 48
            assert hid.shape == (exp_rows, h_sz) and check_output_finite(hid)
            assert aux.shape == (exp_rows, h_sz) and check_output_finite(aux)
    rep = guard.report
    assert rep.passed and len(rep.compile_events) == 0 and rep.executable_delta == 0


def test_qwen35_cp_prefill_ignores_rpa_v3_module_and_pallas_interpret_parity(tmp_path) -> None:
    """Verify _cp_full_attn never calls rpa_v3 on packed CP batches and _paged_attn_pallas(interpret=True) matches JAX."""
    jax, jnp, _ = require_jax(8)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "rpa_coll"), _single_group_cfg(), shards=1)
    rpa_calls: List[int] = []

    def _dummy_rpa_v3(*args, **kwargs):
        del args, kwargs
        rpa_calls.append(1)
        raise AssertionError("rpa_v3 must not be called inside _cp_full_attn")

    _dummy_rpa_v3.__module__ = "rtp_llm.tpu.worker.kernels.rpa_v3"

    runner = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=qck.q35_pools(num_blocks=64, page_size=16, slots=16),
            prefill_token_buckets=[64],
            decode_buckets=[1],
            prefill_parallel_mode="cp_ep",
            decode_parallel_mode="single",
            cp_size=8,
            ep_size=8,
            prefill_s_max=4,
        )
    )
    with patch.object(mod_rpa, "resolve_rpa_fn", return_value=_dummy_rpa_v3):
        runner.init()
        out = runner.forward(
            qck.q35_req(
                [((i * 3 + 1) % 70) + 1 for i in range(64)],
                [0, 0],
                [0, 24, 64],
                [[1, 2], [3, 4, 5]],
                MODE_PREFILL,
                **{INPUT_Q_LENS: [24, 40], "request_ids": [11, 12]},
            )
        )
    assert rpa_calls == []
    assert check_output_finite(decode_bf16_wire(out["hidden_states"]))

    rng = np.random.default_rng(7)
    ps, hd, t_loc, ppr, p_max, s_max = 128, 256, 128, 6, 4, 2
    for nkv_l in (1, 2):
        nh_l = nkv_l * 2
        h_g = max(1, (2 * nkv_l + 1) // 2)
        q_np = (rng.standard_normal((t_loc, nh_l, hd)) * 0.2).astype(np.float32)
        kv_np = (rng.standard_normal((ppr, ps, h_g, 2, hd)) * 0.2).astype(np.float32)
        pos_np = np.concatenate([np.arange(128, 192), np.arange(0, 64)]).astype(np.int32)
        seq_np = np.concatenate([np.zeros(64, np.int32), np.ones(64, np.int32)])
        val_np = np.ones((t_loc,), dtype=bool)
        pt_np = np.full((s_max, p_max), -1, dtype=np.int32)
        pt_np[0, :2] = [8, 9]
        pt_np[1, :1] = [10]
        kvl_np = np.array([192, 64], dtype=np.int32)
        o_p, l_p = _paged_attn_pallas(
            jax,
            jnp,
            jax.lax,
            jnp.asarray(q_np, jnp.bfloat16),
            jnp.asarray(pos_np, jnp.int32),
            jnp.asarray(seq_np, jnp.int32),
            jnp.asarray(val_np),
            jnp.asarray(kv_np, jnp.bfloat16),
            jnp.asarray(pt_np, jnp.int32),
            jnp.asarray(kvl_np, jnp.int32),
            jnp.int32(1),
            blocks_per_rank=ppr,
            nkv_l=nkv_l,
            sm_scale=float(hd) ** -0.5,
            interpret=True,
        )
        o_j, l_j = _paged_attn_jax(
            jnp,
            jax.lax,
            jnp.asarray(q_np, jnp.bfloat16),
            jnp.asarray(pos_np, jnp.int32),
            jnp.asarray(seq_np, jnp.int32),
            jnp.asarray(val_np),
            jnp.asarray(kv_np, jnp.bfloat16),
            jnp.asarray(pt_np, jnp.int32),
            jnp.asarray(kvl_np, jnp.int32),
            jnp.int32(1),
            blocks_per_rank=ppr,
            nkv_l=nkv_l,
            sm_scale=float(hd) ** -0.5,
        )
        np.testing.assert_allclose(np.asarray(o_p), np.asarray(o_j), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(np.asarray(l_p), np.asarray(l_j), atol=1e-4, rtol=1e-4)


def test_qwen35_cp8_uncapped_over_ppr_mixed_unpermute_and_smax_split(tmp_path) -> None:
    """Verify cp=8 >pages_per_rank (180 tok) parity, MODE_MIXED hidden_bf16_bucket, and n_r>S_max zero-recompile."""
    jax, _, _ = require_jax(8)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "uncap_mix"), _hybrid_fast_cfg(), seed=17, shards=1)
    pools = qck.q35_pools(num_blocks=64, page_size=16, slots=16)
    r_ref = q35.Qwen35Runner(_rcfg(ckpt, pools=pools, prefill_token_buckets=[256], decode_buckets=[1], reuse_cache=True))
    r_cp8 = q35.Qwen35Runner(
        _rcfg(
            ckpt,
            pools=pools,
            prefill_token_buckets=[64, 256],
            decode_buckets=[1],
            prefill_parallel_mode="cp_ep",
            decode_parallel_mode="single",
            cp_size=8,
            ep_size=8,
            reuse_cache=True,
            prefill_s_max=3,
        )
    )
    r_ref.init()
    r_cp8.init()
    ex = r_cp8._executor
    assert ex.prefill_contract.p_max == 64 and ex.pages_per_seq == 8

    toks180 = [((i * 11 + 7) % 90) + 1 for i in range(180)]
    bts180 = [list(range(1, 13))]
    out_ref = r_ref.forward(qck.q35_req(toks180, [0], [0, 180], bts180, MODE_PREFILL, **{INPUT_Q_LENS: [180], "request_ids": [1]}))
    out_cp8 = r_cp8.forward(qck.q35_req(toks180, [0], [0, 180], bts180, MODE_PREFILL, **{INPUT_Q_LENS: [180], "request_ids": [1]}))
    assert cos_sim(out_ref["hidden_states"], out_cp8["hidden_states"]) >= 0.999

    # Seed seq 1 so MODE_MIXED has non-canonical permutation [0, 5, 0] -> canonical [1, 0, 2]
    r_cp8.forward(qck.q35_req([3, 4, 5, 6, 7], [0], [0, 5], [[20]], MODE_PREFILL, **{INPUT_Q_LENS: [5], "request_ids": [202]}))
    mix_toks = [((i * 9 + 2) % 85) + 1 for i in range(51)]
    mix_bt = [[21, 22], [20], [23, 24]]
    with ZeroRecompileGuard(jax, layer_exec=ex._layer_exec, strict=True) as guard:
        o_full = ex.forward(
            mix_toks, [0, 5, 0], [0, 20, 21, 51], mix_bt,
            seq_keys=[("k", 1), ("rid", 202), ("k", 3)], mode=MODE_MIXED, last_only=False,
        )
        # Re-seed seq 202 at sl=5 and test last_only=True hidden_bf16_bucket token order
        r_cp8._gdn_cycle._pop_state(202)
        r_cp8.forward(qck.q35_req([3, 4, 5, 6, 7], [0], [0, 5], [[20]], MODE_PREFILL, **{INPUT_Q_LENS: [5], "request_ids": [202]}))
        o_last = ex.forward(
            mix_toks, [0, 5, 0], [0, 20, 21, 51], mix_bt,
            seq_keys=[("k", 1), ("rid", 202), ("k", 3)], mode=MODE_MIXED, last_only=True,
        )
        assert o_last.hidden_bf16_bucket.shape == (64, int(ex.cfg.hidden_size))
        np.testing.assert_allclose(np.asarray(o_last.hidden_bf16_bucket[:51], np.float32), np.asarray(o_full.hidden[:51], np.float32), atol=1e-4, rtol=1e-4)

        # n_r=4 > S_max=2 split with both last_only=False and last_only=True + linear page_taps preservation
        r_cp8.forward(
            qck.q35_req(
                [((i * 5 + 1) % 80) + 1 for i in range(60)],
                [0, 0, 0, 0],
                [0, 16, 32, 48, 60],
                [[30], [31], [32], [33]],
                MODE_PREFILL,
                **{
                    INPUT_Q_LENS: [16, 16, 16, 12],
                    INPUT_CACHE_BLOCK_TABLES: {"full": [[30], [31], [32], [33]], "linear": [[30], [31], [32], [33]]},
                    "request_ids": [301, 302, 303, 304],
                },
            )
        )
        r_cp8.forward(
            qck.q35_req(
                [((i * 7 + 2) % 80) + 1 for i in range(44)],
                [0, 0, 0, 0],
                [0, 10, 21, 32, 44],
                [[34], [35], [36], [37]],
                MODE_PREFILL,
                **{INPUT_Q_LENS: [10, 11, 11, 12], INPUT_LAST_TOKEN_ONLY: True, "request_ids": [305, 306, 307, 308]},
            )
        )
    rep = guard.report
    assert rep.passed and len(rep.compile_events) == 0 and rep.executable_delta == 0
    for lb in (30, 31, 32):
        assert np.any(np.frombuffer(r_cp8.kv_read([lb], [0], tag="linear"), np.uint8) != 0)


def test_qwen35_ps16_1200tok_all_linear_ckpts_zero_gdn_and_wire_128(tmp_path) -> None:
    """Verify ps=16 1200-tok saves 74/74 linear blocks, 0-GDN-layer stage works, and kv_wire_io bucket 128 + slice_heads prewarms."""
    jax, _, _ = require_jax(8)

    # 1. ps=16, plen=1200 -> all 74/74 completed linear blocks non-zero
    ckpt_hyb = qck.write_q35_ckpt(str(tmp_path / "ps16_1200"), _hybrid_fast_cfg(), shards=1)
    r_pre = q35.Qwen35Runner(
        _rcfg(
            ckpt_hyb,
            pools=qck.q35_pools(num_blocks=96, page_size=16, slots=128),
            pd_role="prefill",
            reuse_cache=True,
            prefill_token_buckets=[512, 1024, 2048],
            decode_buckets=[1],
        )
    )
    r_pre.init()
    bts_75 = list(range(1, 76))
    toks_1200 = [((i * 17 + 3) % 90) + 1 for i in range(1200)]
    out_1200 = r_pre.forward(
        qck.q35_req(
            toks_1200, [0], [0, 1200], [bts_75], MODE_PREFILL,
            **{INPUT_Q_LENS: [1200], INPUT_CACHE_BLOCK_TABLES: {"full": [bts_75], "linear": [bts_75]}, "request_ids": [88]},
        )
    )
    assert check_output_finite(decode_bf16_wire(out_1200["hidden_states"]))
    nonzero_cnt = sum(1 for b in range(1, 75) if np.any(np.frombuffer(r_pre.kv_read([b], [0], tag="linear"), np.uint8) != 0))
    assert nonzero_cnt == 74

    # 2. 0-GDN-layer stage (all full_attention) forward + continuation with 0 IndexError
    ckpt_full = qck.write_q35_ckpt(str(tmp_path / "zero_gdn"), _single_group_cfg(), shards=1)
    r_0g = q35.Qwen35Runner(
        _rcfg(
            ckpt_full,
            pools=qck.q35_pools(num_blocks=32, page_size=16, slots=16),
            prefill_token_buckets=[64],
            decode_buckets=[1],
            reuse_cache=True,
        )
    )
    r_0g.init()
    assert r_0g._gdn_cycle.num_layers == 0
    o0 = r_0g.forward(qck.q35_req([1, 2, 3, 4] * 4, [0], [0, 16], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [1]}))
    o1 = r_0g.forward(qck.q35_req([5, 6, 7, 8], [16], [0, 4], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [4], "request_ids": [1]}))
    assert check_output_finite(decode_bf16_wire(o0["hidden_states"])) and check_output_finite(decode_bf16_wire(o1["hidden_states"]))

    # 3. kv_wire_io bucket 128 (nb=65) + tp_size=2, slice_heads=True under ZeroRecompileGuard(strict=True)
    r_tp2 = q35.Qwen35Runner(
        _rcfg(
            ckpt_full,
            pools=qck.q35_pools(num_blocks=256, page_size=16, slots=8),
            prefill_parallel_mode="tp_ep",
            decode_parallel_mode="dp_tp_ep",
            tp_size=2,
            dp_size=2,
            ep_size=4,
            kv_pool_layout="page_sharded",
            prefill_token_buckets=[64],
            decode_buckets=[2],
        )
    )
    r_tp2.init()
    full_ls = list(r_tp2._executor.stage_full_attn_layers)
    blks65 = list(range(1, 66))
    with ZeroRecompileGuard(jax, layer_exec=r_tp2._executor._layer_exec, strict=True) as wire_guard:
        raw65 = r_tp2.kv_read(blks65, full_ls, tag="full@tp=0/2")
        assert r_tp2.kv_write(blks65, full_ls, raw65, tag="full@tp=0/2") == len(raw65)
        assert r_tp2.kv_read(blks65, full_ls, tag="full@tp=0/2") == raw65
        raw65_1 = r_tp2.kv_read(blks65, full_ls, tag="full@tp=1/2")
        assert r_tp2.kv_write(blks65, full_ls, raw65_1, tag="full@tp=1/2") == len(raw65_1)
    wire_rep = wire_guard.report
    assert wire_rep.passed and len(wire_rep.compile_events) == 0 and wire_rep.executable_delta == 0

    om_ovf = q35.RequestOwnerMap(num_ranks=2, pages_per_rank=4)
    with pytest.raises(ValueError, match="capacity"):
        kv_wire_io._resolve_flat_slots(r_tp2.kv, om_ovf, list(range(1, 10)), allocate=True)
    assert all(len(om_ovf._h2l[r]) == 0 for r in range(2))


def test_qwen35_dp_decode_preferred_rank_bucket_bounds_and_skew() -> None:
    """Verify pack_dp_batch loud bounds guards, select_dp_batch_plan/bucket, skew spill, and >max(buckets) ValueError."""
    from rtp_llm.tpu.worker.models.qwen35 import batching as q35_batching

    # 1. Loud bounds guards on pack_dp_batch (r=7 & r=2<7 explicit owners=[r, r], >capacity, bad geometry, OOB rank)
    for r_bad, bad_bts, bad_keys in (
        (7, [[7], [15]], [("rid", 1), ("rid", 2)]),
        (2, [[2], [10]], [("rid", 3), ("rid", 4)]),
    ):
        om_b = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=8)
        om_b.local_page(r_bad, bad_bts[0][0], protected=(bad_bts[0][0], bad_bts[1][0]))
        om_b.local_page(r_bad, bad_bts[1][0], protected=(bad_bts[0][0], bad_bts[1][0]))
        with pytest.raises(ValueError, match="slot overflow"):
            om_b.pack_dp_batch(bad_keys, [1, 2], [4, 4], bad_bts, None, None, 8, 2, owners=[r_bad, r_bad])
        assert om_b._owners == {} and om_b._rr == 0
    om_cap = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=8)
    with pytest.raises(ValueError, match="exceeds capacity"):
        om_cap.pack_dp_batch([("rid", i) for i in range(9)], [1] * 9, [2] * 9, [[1]] * 9, None, None, 8, 2)
    assert om_cap._owners == {} and om_cap._rr == 0
    with pytest.raises(ValueError, match="multiple"):
        q35.RequestOwnerMap(num_ranks=8, pages_per_rank=8).pack_dp_batch([("rid", 5)], [1], [2], [[1]], None, None, 10, 2)
    with pytest.raises(ValueError, match="out of range"):
        q35.RequestOwnerMap(num_ranks=8, pages_per_rank=8).pack_dp_batch([("rid", 6)], [1], [2], [[1]], None, None, 8, 2, owners=[8])

    # 2. select_dp_batch_bucket/plan honors block_tables (bb=16 for r=7 collision) & least-loaded unpreferred placement
    om = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=16)
    for b in (7, 15, 23, 31, 39, 47, 55, 63, 71, 8):
        om.local_page(0 if b == 8 else 7, b, protected=(b,))
    with patch.object(q35_batching, "resolve_decode_buckets", return_value=(8, 16)):
        bb2, ow2 = q35_batching.select_dp_batch_plan(om, [("rid", 11), ("rid", 12)], 8, {"decode_buckets": [8, 16]}, block_tables=[[7], [15]])
        assert bb2 == 16 and ow2 == [7, 7]
        assert q35_batching.select_dp_batch_bucket(om, [("rid", 11), ("rid", 12)], 8, {"decode_buckets": [8, 16]}, block_tables=[[7], [15]]) == 16
        bb_ll, ow_ll = q35_batching.select_dp_batch_plan(om, [("rid", 13), ("rid", 14)], 8, {"decode_buckets": [8, 16]}, block_tables=[[8], [99]])
        assert bb_ll == 8 and ow_ll == [0, 1]
        # 3 reqs on rank 7 with buckets=(8, 16) spills 3rd req cleanly
        bb3, ow3 = q35_batching.select_dp_batch_plan(om, [("rid", 21), ("rid", 22), ("rid", 23)], 8, {"decode_buckets": [8, 16]}, block_tables=[[7], [15], [23]])
        assert bb3 == 16 and ow3.count(7) == 2 and len(set(ow3)) == 2
        pk3 = om.pack_dp_batch([("rid", 21), ("rid", 22), ("rid", 23)], [1, 2, 3], [4, 5, 6], [[7], [15], [23]], None, None, bb3, 2, owners=ow3)
        assert len(set(pk3.orig_to_slot)) == 3 and all(0 <= s < 16 for s in pk3.orig_to_slot) and om._rr == 1
        # n_s > max(buckets) raises ValueError without mutating _owners
        snap = dict(om._owners)
        with pytest.raises(ValueError):
            q35_batching.select_dp_batch_plan(om, [("rid", 100 + i) for i in range(17)], 8, {"decode_buckets": [8, 16]})
        assert om._owners == snap

    # 3. Natural buckets=(8, 16, 32, 64) for dp=8: 9 reqs preferring rank 7 exceed 64 (max_per_r=8) -> spills 9th cleanly
    om_nat = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=16)
    blks9 = [7 + 8 * i for i in range(9)]
    for b in blks9:
        om_nat.local_page(7, b, protected=blks9)
    keys9 = [("rid", 300 + i) for i in range(9)]
    bb9, ow9 = q35_batching.select_dp_batch_plan(om_nat, keys9, 8, {"decode_buckets": [8, 16]}, block_tables=[[b] for b in blks9])
    assert bb9 == 64 and ow9.count(7) == 8 and ow9[8] == 0
    pk9 = om_nat.pack_dp_batch(keys9, list(range(9)), [5] * 9, [[b] for b in blks9], None, None, bb9, 2, owners=ow9)
    assert len(set(pk9.orig_to_slot)) == 9 and all(0 <= s < 64 for s in pk9.orig_to_slot)
    with pytest.raises(ValueError):
        q35_batching.select_dp_batch_plan(om_nat, [("rid", 400 + i) for i in range(65)], 8, {"decode_buckets": [8, 16]})
    assert len(om_nat._owners) == 9

    # 4. Direct ensure_seq_blocks_on_owners shared-prefix multi-rank spill, (rd, bi) dedup, -1 pad, and rollback
    jax, jnp, _ = require_jax(8)
    from types import SimpleNamespace

    mesh_d = jax.sharding.Mesh(jax.devices()[:8], ("dp",))
    sh_d = jax.sharding.NamedSharding(mesh_d, jax.sharding.PartitionSpec("dp", None, None, None, None))
    kv_a = jax.device_put(jnp.zeros((32, 2, 1, 2, 128), jnp.bfloat16), sh_d)
    om_s = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=4)
    lp7 = om_s.local_page(7, 31, protected=(31,))
    kv_a = jax.jit(lambda a, p: a.at[7 * 4 + p].set(jnp.bfloat16(42.5)), donate_argnums=(0,), out_shardings=sh_d)(kv_a, lp7)
    pool_s = SimpleNamespace(kv_shards=8, pages_per_rank=4, decode_mesh=mesh_d, tp_size=1, local_shape=(4, 2, 1, 2, 128), _layers=[kv_a.reshape(32, 2, 1, 2, 128)])
    pool_s.replace_layer = lambda i, v: pool_s._layers.__setitem__(i, v)
    assert q35_batching.ensure_seq_blocks_on_owners(pool_s, om_s, [[31], [31], [31]], [7, 0, 1], (31,)) == 2
    arr_m = np.asarray(jax.device_get(pool_s._layers[0].reshape(8, 4, 2, 1, 2, 128)))
    assert all(np.all(arr_m[r, om_s._h2l[r][31]] == 42.5) for r in (7, 0, 1))
    om_d = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=4)
    om_d.local_page(7, 31, protected=(31,))
    assert q35_batching.ensure_seq_blocks_on_owners(pool_s, om_d, [[31], [31]], [0, 0], (31,)) == 1
    assert om_d._h2l[7] == {} and om_d._l2h[7] == {} and om_d._lru[7] == []
    pk_pad = om_s.pack_dp_batch([("rid", 99)], [1], [2], [[31, -1]], None, None, 8, 2, owners=[7])
    assert pk_pad.block_tables_local[pk_pad.orig_to_slot[0]].tolist() == [lp7, -1]
    om_e = q35.RequestOwnerMap(num_ranks=8, pages_per_rank=1)
    om_e.local_page(7, 31, protected=(31,))
    om_e.local_page(0, 8, protected=(8,))
    snap_e = ({r: dict(om_e._h2l[r]) for r in range(8)}, {r: dict(om_e._l2h[r]) for r in range(8)}, {r: list(om_e._lru[r]) for r in range(8)})
    with pytest.raises(ValueError, match="exhausted"):
        om_e.pack_dp_batch([("rid", 1), ("rid", 2), ("rid", 3)], [1, 2, 3], [2, 2, 2], [[31], [8], [31]], None, None, 16, 2, kv_pool=pool_s, owners=[1, 0, 0])
    assert om_e._owners == {} and om_e._rr == 0 and ({r: dict(om_e._h2l[r]) for r in range(8)}, {r: dict(om_e._l2h[r]) for r in range(8)}, {r: list(om_e._lru[r]) for r in range(8)}) == snap_e


def test_qwen35_8dev_dp_decode_preferred_rank_slot_isolation_and_skew_zero_recompile(tmp_path) -> None:
    """Verify [28/32] preferred_rank=7, r<7 slot isolation, rank-skew overflow, and 0 recompiles on 8-dev DP+EP."""
    jax, _, _ = require_jax(8)
    from rtp_llm.tpu.worker.models.qwen35 import batching as q35_batching, exec_decode as q35_dec

    cfg = qck.q35_config(_text={"num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"], "num_experts": 8, "mtp_num_hidden_layers": 0})
    ckpt = qck.write_q35_ckpt(str(tmp_path / "dp_skew"), cfg, shards=1)
    pools = qck.q35_pools(num_blocks=128, page_size=16, slots=32)
    r_ref = q35.Qwen35Runner(_rcfg(ckpt, pools=pools, prefill_token_buckets=[16, 32], decode_buckets=[1], reuse_cache=True, allow_unseen_decode_state=True))
    r_dp = q35.Qwen35Runner(
        _rcfg(
            ckpt, device_indices=list(range(8)), prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep",
            cp_size=8, dp_size=8, ep_size=8, kv_pool_layout="page_sharded", pools=pools,
            prefill_token_buckets=[16], enable_cuda_graph=True, reuse_cache=True, allow_unseen_decode_state=True,
        )
    )
    r_ref.init()
    r_dp.init()

    full_ls = list(r_dp._executor.stage_full_attn_layers)
    blks = [3, 4, 5, 7, 11, 15, 23]
    seq_lens_map = {3: 4, 4: 6, 5: 7, 7: 5, 11: 8, 15: 9, 23: 10}
    for b in blks:
        sl_b = seq_lens_map[b]
        toks_b = [((i * 7 + b) % 90) + 1 for i in range(sl_b)]
        r_ref.forward(qck.q35_req(toks_b, [0], [0, sl_b], [[b]], MODE_PREFILL, **{INPUT_Q_LENS: [sl_b], "request_ids": [5000 + b]}))
    raw_kv = {b: r_ref.kv_read([b], full_ls, tag="full") for b in blks}

    # Seed shared-prefix 2-page requests on rank 7: prefix block 31 (16 toks) + distinct tails 8 (sl=18) and 39 (sl=19)
    pfx_toks = [((i * 11 + 3) % 90) + 1 for i in range(19)]
    r_ref.forward(qck.q35_req(pfx_toks[:18], [0], [0, 18], [[31, 8]], MODE_PREFILL, **{INPUT_Q_LENS: [18], "request_ids": [5031]}))
    r_ref.forward(qck.q35_req(pfx_toks[:19], [0], [0, 19], [[31, 39]], MODE_PREFILL, **{INPUT_Q_LENS: [19], "request_ids": [5039]}))
    raw_pfx = {(31, 8): r_ref.kv_read([31, 8], full_ls, tag="full"), (31, 39): r_ref.kv_read([31, 39], full_ls, tag="full")}
    assert r_dp.kv_write([31, 8], full_ls, raw_pfx[(31, 8)], tag="full") == len(raw_pfx[(31, 8)])
    assert r_dp.kv_write([39], full_ls, r_ref.kv_read([39], full_ls, tag="full"), tag="full") > 0
    for b in blks:
        assert r_dp.kv_write([b], full_ls, raw_kv[b], tag="full") == len(raw_kv[b])

    ref_rid = [6000]

    def _ref_decode(items: List[tuple], toks: List[int]) -> List[np.ndarray]:
        refs = []
        for (bts_i, sl_i, raw_i), tk in zip(items, toks):
            ref_rid[0] += 1
            r_ref.kv_write(bts_i, full_ls, raw_i, tag="full")
            out_s = r_ref.forward(qck.q35_req([tk], [sl_i], [0, 1], [bts_i], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [ref_rid[0]]}))
            refs.append(decode_bf16_wire(out_s["hidden_states"])[0])
        return refs

    ex = r_dp._executor
    n_dec0, n_lex_dec0 = len(ex._decode_jitted), ex._layer_exec.executable_count("decode")
    with ZeroRecompileGuard(jax, layer_exec=ex._layer_exec, strict=False, label="decode") as guard:
        # Case A ([28/32] repro): bs=2 ([7], [15]) & bs=4 (shared prefix [31, 8], [31, 39], [4], [5]) on rank 7 -> bb=16
        assert q35_batching.select_dp_batch_bucket(ex.owner_map, [("rid", 7001), ("rid", 7002)], 8, {"decode_buckets": [8, 16, 32]}, block_tables=[[7], [15]]) == 16
        refs_2 = _ref_decode([([7], 5, raw_kv[7]), ([15], 9, raw_kv[15])], [11, 22])
        out_2 = r_dp.forward(qck.q35_req([11, 22], [5, 9], [0, 1, 2], [[7], [15]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1], "request_ids": [7001, 7002]}))
        got_2 = decode_bf16_wire(out_2["hidden_states"])
        assert check_output_finite(got_2) and cos_sim(got_2[0], refs_2[0]) >= 0.9999 and cos_sim(got_2[1], refs_2[1]) >= 0.9999

        refs_4 = _ref_decode([([31, 8], 18, raw_pfx[(31, 8)]), ([31, 39], 19, raw_pfx[(31, 39)]), ([4], 6, raw_kv[4]), ([5], 7, raw_kv[5])], [13, 17, 19, 23])
        out_4 = r_dp.forward(
            qck.q35_req([13, 17, 19, 23], [18, 19, 6, 7], [0, 1, 2, 3, 4], [[31, 8], [31, 39], [4], [5]], MODE_DECODE, **{INPUT_Q_LENS: [1] * 4, "request_ids": [7011, 7012, 7013, 7014]})
        )
        got_4 = decode_bf16_wire(out_4["hidden_states"])
        assert check_output_finite(got_4) and all(cos_sim(got_4[j], refs_4[j]) >= 0.9999 for j in range(4))

        # Case B (r < 7 silent overwrite repro): bs=4 with 2 reqs on rank 3 ([3], [11]) + rank 4 ([4]) + rank 5 ([5])
        r_dp.kv_write([4], full_ls, raw_kv[4], tag="full")
        r_dp.kv_write([5], full_ls, raw_kv[5], tag="full")
        refs_r3 = _ref_decode([([b], seq_lens_map[b], raw_kv[b]) for b in (3, 11, 4, 5)], [29, 31, 37, 41])
        out_r3 = r_dp.forward(
            qck.q35_req([29, 31, 37, 41], [4, 8, 6, 7], [0, 1, 2, 3, 4], [[3], [11], [4], [5]], MODE_DECODE, **{INPUT_Q_LENS: [1] * 4, "request_ids": [7101, 7102, 7103, 7104]})
        )
        got_r3 = decode_bf16_wire(out_r3["hidden_states"])
        assert check_output_finite(got_r3) and all(cos_sim(got_r3[j], refs_r3[j]) >= 0.9999 for j in range(4))

        # Case C (rank-skew overflow beyond max_bucket=16): 3 reqs preferring rank 7 ([7], [15], [23]) -> spills cleanly + migrates KV
        for b in (7, 15, 23):
            r_dp.kv_write([b], full_ls, raw_kv[b], tag="full")
        refs_sk = _ref_decode([([b], seq_lens_map[b], raw_kv[b]) for b in (7, 15, 23)], [43, 47, 53])
        with patch.object(q35_batching, "resolve_decode_buckets", return_value=(8, 16)), patch.object(q35_dec, "resolve_decode_buckets", return_value=(8, 16)):
            out_sk = r_dp.forward(
                qck.q35_req([43, 47, 53], [5, 9, 10], [0, 1, 2, 3], [[7], [15], [23]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1, 1], "request_ids": [7201, 7202, 7203]})
            )
        got_sk = decode_bf16_wire(out_sk["hidden_states"])
        assert check_output_finite(got_sk) and all(cos_sim(got_sk[j], refs_sk[j]) >= 0.9999 for j in range(3))
        assert ex.owner_map.rank_of_block(7) == 7 and ex.owner_map.rank_of_block(23) not in (None, 7)
        assert 23 not in ex.owner_map._h2l[7] and 23 not in ex.owner_map._lru[7]

        # Case D: shared-prefix multi-rank spill (buckets=(8,16) 4-req + unpatched default 10-req [8,16,32,64])
        tails10 = [8 * (k + 2) for k in range(10)]
        r_ref.forward(qck.q35_req(pfx_toks[:16], [0], [0, 16], [[31]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [7300]}))
        raw31 = r_ref.kv_read([31], full_ls, tag="full")
        r_dp.kv_write([31], full_ls, raw31, tag="full")
        refs_10 = []
        for k, tb in enumerate(tails10):
            r_ref.kv_write([31], full_ls, raw31, tag="full")
            r_ref.forward(qck.q35_req([20 + k], [16], [0, 1], [[31, tb]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [7400 + k]}))
            raw_tb = r_ref.kv_read([tb], full_ls, tag="full")
            r_dp.kv_write([tb], full_ls, raw_tb, tag="full")
            refs_10.append(_ref_decode([([31, tb], 17, raw31 + raw_tb)], [30 + k])[0])
        with patch.object(q35_batching, "resolve_decode_buckets", return_value=(8, 16)), patch.object(q35_dec, "resolve_decode_buckets", return_value=(8, 16)):
            out_4s = r_dp.forward(qck.q35_req([30 + k for k in range(4)], [17] * 4, list(range(5)), [[31, tb] for tb in tails10[:4]], MODE_DECODE, **{INPUT_Q_LENS: [1] * 4, "request_ids": [7350 + k for k in range(4)]}))
        got_4s = decode_bf16_wire(out_4s["hidden_states"])
        assert check_output_finite(got_4s) and all(cos_sim(got_4s[k], refs_10[k]) >= 0.9999 for k in range(4))
        ex.owner_map.release_blocks([31])
        r_dp.kv_write([31], full_ls, raw31, tag="full")
        out_10 = r_dp.forward(qck.q35_req([30 + k for k in range(10)], [17] * 10, list(range(11)), [[31, tb] for tb in tails10], MODE_DECODE, **{INPUT_Q_LENS: [1] * 10, "request_ids": [7310 + k for k in range(10)]}))
        got_10 = decode_bf16_wire(out_10["hidden_states"])
        assert check_output_finite(got_10) and all(cos_sim(got_10[k], refs_10[k]) >= 0.9999 for k in range(10))
        assert sum(1 for r in range(8) if 31 in ex.owner_map._h2l[r]) >= 3 and 31 in ex.owner_map._h2l[7]

    rep = guard.report
    assert rep.executable_delta == 0
    assert (len(ex._decode_jitted), ex._layer_exec.executable_count("decode")) == (n_dec0, n_lex_dec0)


def test_qwen35_decode_zero_post_boot_recompile_with_async_subst(tmp_path) -> None:
    """Verify pd_role='decode' [8,16,32] + async_token_subst=True hits 0 post-boot compiles across n=1,2,3,4,9."""
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import async_spec_pipeline as asp, spmd_runner as sr

    jax, _, _ = require_jax(8)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "dec_zr"), _hybrid_fast_cfg(), shards=1)
    runner = q35.Qwen35Runner(_rcfg(
        ckpt, device_indices=list(range(8)), pd_role="decode", decode_parallel_mode="dp_ep", dp_size=8, ep_size=8,
        kv_pool_layout="page_sharded", pools=qck.q35_pools(num_blocks=64, page_size=16, slots=32),
        decode_buckets=[8, 16, 32], prefill_token_buckets=[64], async_token_subst=True, allow_unseen_decode_state=True,
    ))
    runner.init()
    ex = runner._executor
    assert all(b in ex.warmed_decode_buckets for b in (8, 16, 32))
    sc0, sa0, sp0 = len(sampling._COMPILED_CACHE), len(sampling._AUX_JIT_CACHE), len(sr._PAD_1D_JIT_CACHE)
    u0 = asp._make_update_future_map_jit.cache_info().currsize
    with ZeroRecompileGuard(jax, layer_exec=ex._layer_exec, strict=True, label="decode_async") as guard:
        for step, n_s in enumerate((1, 2, 3, 4, 9)):
            toks = [-1 if (step > 0 and i == 0) else (10 + i) for i in range(n_s)]
            bts = [[1 + step * 10 + i] for i in range(n_s)]
            req = qck.q35_req(toks, [1 + step] * n_s, list(range(n_s + 1)), bts, MODE_DECODE, **{
                INPUT_Q_LENS: [1] * n_s, "request_ids": [9000 + i for i in range(n_s)], "slot_indices": list(range(n_s)),
            })
            assert check_output_finite(decode_bf16_wire(runner.forward(req)["hidden_states"]))
    rep = guard.report
    assert rep.passed and len(rep.compile_events) == 0 and rep.executable_delta == 0
    assert (len(sampling._COMPILED_CACHE), len(sampling._AUX_JIT_CACHE), len(sr._PAD_1D_JIT_CACHE)) == (sc0, sa0, sp0)
    assert asp._make_update_future_map_jit.cache_info().currsize == u0
