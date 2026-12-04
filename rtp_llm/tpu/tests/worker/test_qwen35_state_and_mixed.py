# -*- coding: utf-8 -*-
"""Qwen3.5 GDN request-state isolation, mixed P+D 4-device parity, and lax.rsqrt / exact RoPE invariants."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, decode_bf16_wire, require_jax
from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.protocol import (
    DEVICE_HIDDEN_HANDLE_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CACHE_DEVICE_HIDDEN,
    INPUT_CAPTURE_AUX_HIDDEN, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE,
    INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_SKIP_WIRE_HIDDEN, INPUT_TOKEN_IDS, MODE_DECODE, MODE_MIXED,
    MODE_PREFILL, MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDEN_ROWS, MTP_INPUT_PAIRED_HIDDENS_HANDLE,
    MTP_INPUT_REQUEST_SLOTS, MTP_INPUT_SKIP_WIRE_HIDDENS, WIRE_HIDDEN_SKIPPED_KEY,
)
from rtp_llm.tpu.worker.models import qwen35 as q35
from rtp_llm.tpu.worker.modules.base import norms as mod_norms
from rtp_llm.tpu.worker.modules.base import rope as mod_rope
from rtp_llm.tpu.worker.runtime import batch_meta as bm
from rtp_llm.tpu.worker.server import RunnerBase

_NL, _CONV_SH, _REC_SH = 2, (1, 6, 3), (1, 2, 4, 5)


def _pre(**kw):
    return qck.q35_req([11, 22, 33], [0], [0, 3], [[5]], MODE_PREFILL, **{INPUT_Q_LENS: [3], **kw})


def _dec(**kw):
    return qck.q35_req([44], [3], [0, 1], [[5, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1], **kw})


def _rcfg(ckpt: str, **kw):
    return {"model_path": ckpt, "pools": qck.q35_pools(num_blocks=32), "decode_buckets": [1, 2, 4], "prefill_token_buckets": [8, 16], **kw}


def _cbt(blks, lin_blks=None):
    return {"full": [blks], "linear": [blks if lin_blks is None else lin_blks]}


def _unpack_lin_layers(runner, raw: bytes):
    from rtp_llm.tpu.worker.runtime import pd_wire as pw
    _, _, sdt, cdt = runner._linear_geom()
    lc, gdn_ls = runner.qwen35_config, list(runner._executor.stage_gdn_layers)
    ssm_sh = (lc.linear_num_value_heads, lc.linear_value_head_dim, lc.linear_key_head_dim)
    conv_sh = (max(0, lc.linear_conv_kernel_dim - 1), lc.gdn_conv_dim)
    seg = len(raw) // len(gdn_ls)
    return [pw.unpack_linear_block(raw[i * seg : (i + 1) * seg], ssm_shape=ssm_sh, conv_shape=conv_sh, ssm_dtype=sdt, conv_dtype=cdt) for i in range(len(gdn_ls))]


def _bstate(val: float, n: int = 1, nl: int = _NL) -> q35.GdnStackStates:
    st = q35.GdnStackStates.fresh(n, nl)
    for li in range(nl):
        st.conv[li] = np.full((n,) + _CONV_SH[1:], val, np.float32)
        st.recurrent[li] = np.full((n,) + _REC_SH[1:], val, np.float32)
    return st


def _vals(st: q35.GdnStackStates):
    return [
        x
        for li in range(st.num_layers)
        for x in (
            np.asarray(st.conv[li]).ravel().tolist() if st.conv[li] is not None else None,
            np.asarray(st.recurrent[li]).ravel().tolist() if st.recurrent[li] is not None else None,
        )
    ]


class _FakeExec:
    def __init__(self) -> None:
        self.seen: list = []

    def run(self, cyc: q35.GdnRequestStateCycle, inp: dict):
        inc = cyc.incoming(inp)
        self.seen.append(inc)
        if inc is None:
            out = _bstate(1.0, len(inp[INPUT_SEQ_LENS]))
        else:
            out = q35.GdnStackStates.fresh(inc.num_seqs, inc.num_layers)
            for li in range(inc.num_layers):
                out.conv[li] = None if inc.conv[li] is None else np.asarray(inc.conv[li]) + 1.0
                out.recurrent[li] = None if inc.recurrent[li] is None else np.asarray(inc.recurrent[li]) + 1.0
        cyc.outgoing(inp, out)
        return out


def test_qwen35_gdn_state_isolation_invariants_and_4dev_mixed_pd_parity(tmp_path) -> None:
    """Verify lax.rsqrt/exact-RoPE invariants, GDN state cycle & LRU, mixed permutation, and 4-dev mixed P+D parity."""
    _, jnp, _ = require_jax(4)

    # 1. Numerical invariants: lax.rsqrt and exact positions / timescale RoPE
    for fn in (mod_norms.rms_norm, mod_norms.zero_centered_rms_norm, mod_norms.gated_rms_norm, q35._gdn_multi_seq_recurrence):
        src = inspect.getsource(fn)
        assert "lax.rsqrt" in src and "/ jnp.sqrt" not in src
    for fn in (mod_rope.rope_cos_sin, mod_rope.mrope_cos_sin_jax):
        src = inspect.getsource(fn)
        assert "/ timescale" in src and "1.0 / timescale" not in src

    big_pos, rot, theta = np.array([0, 100003, 262141], dtype=np.int32), 16, 10000000.0
    ts_j = jnp.float32(theta) ** (2.0 * jnp.arange(rot // 2, dtype=jnp.float32) / float(rot))
    exact_freqs = jnp.asarray(big_pos, jnp.float32)[:, None] / ts_j[None, :]
    c_got, s_got = mod_rope.rope_cos_sin_device(jnp.asarray(big_pos), 64, 0.25, theta, jnp)
    np.testing.assert_array_equal(np.asarray(c_got)[:, : rot // 2], np.asarray(jnp.cos(exact_freqs)))
    np.testing.assert_array_equal(np.asarray(s_got)[:, : rot // 2], np.asarray(jnp.sin(exact_freqs)))

    # 2. GDN request-state isolation, LRU eviction, async reset, and mixed batch permutation
    assert q35.fresh_request_rows(_pre()) == [0] and q35.fresh_request_rows(_dec()) == []
    assert bm.fresh_request_rows({
        INPUT_MODE: MODE_MIXED, INPUT_SEQ_LENS: [0, 5, 0, 3], INPUT_Q_LENS: [4, 1, 1, 2], INPUT_CU_SEQLENS: [0, 4, 5, 6, 8],
    }) == [0, 2]
    cyc, ex = q35.GdnRequestStateCycle(capacity=8, num_layers=_NL), _FakeExec()
    out1 = ex.run(cyc, _pre())
    first = ex.run(cyc, _dec())
    assert ex.seen[-1] is not None and _vals(ex.seen[-1]) == _vals(out1)
    ex.run(cyc, _pre())
    assert cyc.last_plan.released_keys == [5] and ex.seen[-1] is None and _vals(ex.run(cyc, _dec())) == _vals(first)

    c_lru = q35.GdnRequestStateCycle(capacity=2, num_layers=_NL)
    with pytest.raises(RuntimeError):
        c_lru.incoming(_dec())
    with pytest.raises(ValueError, match="num_seqs"):
        c_lru.outgoing(_pre(), _bstate(1.0, 2))
    _FakeExec().run(c_lru, _pre(**{INPUT_BLOCK_TABLES: [[5]]}))
    _FakeExec().run(c_lru, _pre(**{INPUT_BLOCK_TABLES: [[9]]}))
    _FakeExec().run(c_lru, _dec(**{INPUT_BLOCK_TABLES: [[5, 6]]}))
    assert c_lru.outgoing(_pre(**{INPUT_BLOCK_TABLES: [[12]]}), _bstate(1.0)) == [9]
    assert c_lru.state_summary()["keys"] == [5, 12]

    assert q35.Qwen35Runner.supports_mixed_pd_step is True
    fake_ex = SimpleNamespace(kv=SimpleNamespace(kv_shards=2, pages_per_rank=4))
    fr = SimpleNamespace(
        _gdn_cycle=q35.GdnRequestStateCycle(4, _NL),
        _last_request_state_plan=object(),
        _future_token_ids_map={0: 7},
        _executor=fake_ex,
    )
    q35.on_qwen35_async_reset(fr, [1])
    assert fr._gdn_cycle is None and fr._future_token_ids_map is None

    rev_plan = q35.resolve_mixed_batch_plan([0, 4, 0, 2], [0, 3, 4, 6, 7], [[10], [20], [30], [40]], mode=MODE_MIXED, seq_keys=[10, 20, 30, 40])
    assert rev_plan.is_mixed and rev_plan.perm == (1, 3, 0, 2) and rev_plan.inv_perm == (2, 0, 3, 1)

    # 3. 4-device mixed P+D step parity (canonical + reversed order) and zero-recompile check
    ckpt = qck.write_q35_ckpt(str(tmp_path / "mix"), qck.q35_config(), shards=2)
    kw = dict(prefill_parallel_mode="tp_ep", decode_parallel_mode="tp_ep", tp_size=2, ep_size=4)
    for rev in (False, True):
        mix_r, ref_a, ref_b = (q35.Qwen35Runner(_rcfg(ckpt, **kw)) for _ in range(3))
        for r in (mix_r, ref_a, ref_b):
            r.init()
        pa = qck.q35_req([3, 7, 11], [0], [0, 3], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [3]})
        assert cos_sim(mix_r.forward(pa)["hidden_states"], ref_a.forward(pa)["hidden_states"]) >= 0.9999
        ha = decode_bf16_wire(ref_a.forward(qck.q35_req([15], [3], [0, 1], [[1]], MODE_DECODE, **{INPUT_Q_LENS: [1]}))["hidden_states"])
        hb = decode_bf16_wire(ref_b.forward(qck.q35_req([21, 25, 29, 33], [0], [0, 4], [[2]], MODE_PREFILL, **{INPUT_Q_LENS: [4]}))["hidden_states"])
        req = (
            qck.q35_req([21, 25, 29, 33, 15], [0, 3], [0, 4, 5], [[2], [1]], MODE_MIXED, **{INPUT_Q_LENS: [4, 1]})
            if rev
            else qck.q35_req([15, 21, 25, 29, 33], [3, 0], [0, 1, 5], [[1], [2]], MODE_MIXED, **{INPUT_Q_LENS: [1, 4]})
        )
        hm = decode_bf16_wire(mix_r.forward(req)["hidden_states"])
        assert cos_sim(hm[:4] if rev else hm[1:], hb) >= 0.9999
        assert cos_sim(hm[4:] if rev else hm[:1], ha) >= 0.9999
        n_j = len(mix_r._executor._prefill_jitted)
        mix_r.forward(qck.q35_req([41, 43], [4, 4], [0, 1, 2], [[1], [2]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1]}))
        assert len(mix_r._executor._prefill_jitted) == n_j


def test_qwen35_zero_recompile_fixed_caps_warmup_reuse_and_cp_parity(tmp_path) -> None:
    """Verify P3 zero-recompile caps, >4K P_max, real warmup, --reuse_cache 1, MTP bf16, and CP/GDN parity."""
    jax, jnp, devs = require_jax(4)

    # 1. Fixed P_max exceeds legacy 256-page (4096-tok) truncation cap
    long_cfg = qck.q35_config(_text={"max_position_embeddings": 8192})
    pps_long = q35.resolve_fixed_pages_per_seq(long_cfg, pages_per_rank=600, page_tokens=16)
    assert pps_long == 512 and pps_long > 256
    bt_many = q35.pack_dp_batch_stateless(
        [1], [300 * 16 - 1], [list(range(1, 301))], 1, pps_long,
        num_ranks=1, pages_per_rank=600, page_size=16, dp_sharded=False,
    ).block_tables_local
    assert bt_many.shape == (1, 512) and int(bt_many[0, 299]) == 300 and int(bt_many[0, 300]) == -1

    # 2. Zero-recompile across varying n_r, has_mrope, is_mixed + real warmup + KV zeroing + MTP bf16
    ckpt = qck.write_q35_ckpt(str(tmp_path / "p3"), qck.q35_config(), shards=1)
    runner = q35.Qwen35Runner(_rcfg(
        ckpt, pools=qck.q35_pools(mtp=8, num_blocks=64, page_size=8, slots=8), mtp_num_blocks=8,
        prefill_token_buckets=[8, 16], decode_buckets=[1, 2], enable_cuda_graph=True, reuse_cache=True, spmd_prefill_seq_cap=4,
    ))
    runner.init()
    ex = runner._executor
    assert ex.warmed_prefill_buckets == [8, 16] and ex.warmed_decode_buckets == [1, 2]
    assert runner._cudagraph_warmed == [1, 2]
    for arr in ex.kv.layers:
        np.testing.assert_array_equal(np.asarray(jax.device_get(arr)), 0)

    n_pre0, n_dec0 = len(ex._prefill_jitted), len(ex._decode_jitted)
    n_lp0, n_ld0 = ex._layer_exec.executable_count("prefill"), ex._layer_exec.executable_count("decode")
    with patch.object(q35, "run_boundary_split_forward", side_effect=AssertionError("unexpected page split")):
        out_p1 = runner.forward(qck.q35_req(list(range(1, 11)), [0], [0, 10], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [10], "request_ids": [101]}))
    mpos = np.tile(np.arange(1, 7, dtype=np.int32)[None, :], (3, 1))
    out_p2 = runner.forward(qck.q35_req([11, 12, 13, 14, 15, 16], [0, 0], [0, 4, 6], [[3], [4]], MODE_PREFILL, **{INPUT_Q_LENS: [4, 2], "request_ids": [102, 103], "mrope_positions": mpos}))
    out_d1 = runner.forward(qck.q35_req([20], [10], [0, 1], [[1, 2]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [101]}))
    out_m2 = runner.forward(qck.q35_req([21, 22, 23], [11, 0], [0, 1, 3], [[1, 2], [5]], MODE_MIXED, **{INPUT_Q_LENS: [1, 2], "request_ids": [101, 104]}))
    for o in (out_p1, out_p2, out_d1, out_m2):
        assert np.all(np.isfinite(decode_bf16_wire(o["hidden_states"])))
    assert (len(ex._prefill_jitted), len(ex._decode_jitted)) == (n_pre0, n_dec0)
    assert (ex._layer_exec.executable_count("prefill"), ex._layer_exec.executable_count("decode")) == (n_lp0, n_ld0)

    mtp_prop = runner._mtp_proposer
    assert mtp_prop is not None
    h_pre = decode_bf16_wire(out_p1["hidden_states"])
    r_pre = mtp_prop.commit_and_propose([[1, 2, 3, 4]], [h_pre[:4]], [[1, 2]], [0], num_tokens=2, defer_ids=False)
    r_dec = mtp_prop.commit_and_propose([[6]], [h_pre[-1:]], [[1, 2]], [5], num_tokens=2, defer_ids=False)
    assert len(r_pre.first_proposal) == 1 and r_pre.kv_lens_after == [5] and len(r_dec.first_proposal) == 1 and r_dec.kv_lens_after == [7]

    # 3. --reuse_cache 1 parity, prefix checkpoint hit, and >max(Q_BUCKETS) chunking
    r_kw = dict(pools=qck.q35_pools(num_blocks=64, page_size=8, slots=8), prefill_token_buckets=[8, 16], decode_buckets=[1, 2])
    ref_runner, reuse_runner = q35.Qwen35Runner(_rcfg(ckpt, reuse_cache=False, **r_kw)), q35.Qwen35Runner(_rcfg(ckpt, reuse_cache=True, **r_kw))
    ref_runner.init()
    reuse_runner.init()
    full_toks = list(range(5, 25))
    r_p16 = ref_runner.forward(qck.q35_req(full_toks[:16], [0], [0, 16], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [201]}))
    u_p16 = reuse_runner.forward(qck.q35_req(full_toks[:16], [0], [0, 16], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [201]}))
    assert cos_sim(u_p16["hidden_states"], r_p16["hidden_states"]) >= 0.9999
    assert (1, 2) in reuse_runner._gdn_cycle._prefix_ckpts and (1,) not in reuse_runner._gdn_cycle._prefix_ckpts
    r_cont = ref_runner.forward(qck.q35_req(full_toks[16:20], [16], [0, 4], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [4], "request_ids": [201]}))
    u_hit = reuse_runner.forward(qck.q35_req(full_toks[16:20], [16], [0, 4], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [4], "request_ids": [202]}))
    assert cos_sim(u_hit["hidden_states"], r_cont["hidden_states"]) >= 0.9999
    r_20 = ref_runner.forward(qck.q35_req(full_toks, [0], [0, 20], [[4, 5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [20], "request_ids": [301]}))
    u_20 = reuse_runner.forward(qck.q35_req(full_toks, [0], [0, 20], [[4, 5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [20], "request_ids": [302]}))
    assert cos_sim(u_20["hidden_states"], r_20["hidden_states"]) >= 0.9999

    # 4. CP=4 / CP=8 single-seq cold prefill + multi-seq parity vs single-device reference
    cp_ckpt = qck.write_q35_ckpt(str(tmp_path / "cp_ref"), qck.q35_config(), seed=42, shards=1)
    cp_ref = q35.Qwen35Runner(_rcfg(cp_ckpt, **r_kw))
    cp_ref.init()
    cp_ref_s = cp_ref.forward(qck.q35_req(full_toks[:16], [0], [0, 16], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [400]}))
    cp_ref_m = cp_ref.forward(qck.q35_req(full_toks[:16], [0, 0], [0, 8, 16], [[7], [8]], MODE_PREFILL, **{INPUT_Q_LENS: [8, 8], "request_ids": [500, 501]}))
    for cp_n in ([4, 8] if len(devs) >= 8 else [4]):
        cp_runner = q35.Qwen35Runner(_rcfg(cp_ckpt, prefill_parallel_mode="cp", decode_parallel_mode="dp", cp_size=cp_n, dp_size=cp_n, **r_kw))
        cp_runner.init()
        out_cp_1 = cp_runner.forward(qck.q35_req(full_toks[:16], [0], [0, 16], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [401]}))
        cp_m = cp_runner.forward(qck.q35_req(full_toks[:16], [0, 0], [0, 8, 16], [[3], [4]], MODE_PREFILL, **{INPUT_Q_LENS: [8, 8], "request_ids": [601, 602]}))
        assert cos_sim(out_cp_1["hidden_states"], cp_ref_s["hidden_states"]) >= 0.9999 and cos_sim(cp_m["hidden_states"], cp_ref_m["hidden_states"]) >= 0.9999


def test_qwen35_copy_blocks_full_linear_and_hybrid_validation(tmp_path) -> None:
    """Verify Qwen35Runner.copy_blocks handles full, linear, both, empty, and invalid inputs."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "copy"), qck.q35_config(), shards=1)
    runner = q35.Qwen35Runner(
        _rcfg(ckpt, pools=qck.q35_pools(num_blocks=16, page_size=4, slots=8), prefill_token_buckets=[4, 8], decode_buckets=[1, 2], reuse_cache=True)
    )
    runner.init()
    assert runner.supports_copy_blocks is True
    assert type(runner).kv_copy_skip_reason is RunnerBase.kv_copy_skip_reason
    st = runner.state()
    assert st["reuse_cache"] is True
    assert st["pools"]["gdn_state"]["ssm_state_dtype"] == "float32"
    assert st["pools"]["gdn_state"]["conv_state_dtype"] == "bfloat16"

    cbt = {"full": [[1, 2]], "linear": [[1, 2]]}
    runner.forward(qck.q35_req(list(range(11, 19)), [0], [0, 8], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [71]}))
    cyc = runner._gdn_state_cycle()
    assert (1, 2) in cyc._prefix_ckpts and 1 in cyc._linear_ckpts and 2 in cyc._linear_ckpts

    full_ls = list(runner._executor.stage_full_attn_layers)
    gdn_ls = list(runner._executor.stage_gdn_layers)
    pre_lin5 = runner.kv_read([5], gdn_ls, tag="linear")
    res_f = runner.copy_blocks([1, 2], [5, 6], layers=full_ls)
    assert res_f == {"copied_blocks": 2, "completed": True}
    assert runner.kv_read([5, 6], full_ls, tag="full") == runner.kv_read([1, 2], full_ls, tag="full")
    assert runner.kv_read([5], gdn_ls, tag="linear") == pre_lin5 and 5 not in cyc._linear_ckpts

    res_l = runner.copy_blocks([1, 2], [5, 6], layers=gdn_ls)
    assert res_l == {"copied_blocks": 2, "completed": True}
    assert runner.kv_read([5, 6], gdn_ls, tag="linear") == runner.kv_read([1, 2], gdn_ls, tag="linear")
    assert 5 in cyc._linear_ckpts and 6 in cyc._linear_ckpts

    assert runner.copy_blocks([2], [7]) == {"copied_blocks": 1, "completed": True}
    assert runner.kv_read([7], full_ls, tag="full") == runner.kv_read([2], full_ls, tag="full")
    assert runner.kv_read([7], gdn_ls, tag="linear") == runner.kv_read([2], gdn_ls, tag="linear")
    assert runner.copy_blocks([], []) == {"copied_blocks": 0, "completed": True}

    for bad_fn in (
        lambda: runner.copy_blocks([1], [2, 3]),
        lambda: runner.copy_blocks([1], [2], layers=[]),
        lambda: runner.copy_blocks([1], [2], layers=gdn_ls, tag="full"),
        lambda: runner.copy_blocks([1], [999]),
    ):
        with pytest.raises(ValueError):
            bad_fn()


def test_qwen35_pd_prefix_cache_partial_prefill_l1_l2_and_invalidation(tmp_path) -> None:
    """Verify L1 HBM prefix hit, sparse L2 slot_idx restore (tail CBT), and overwrite/copy invalidation."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "l1l2"), qck.q35_config(), shards=1)
    cfg = _rcfg(ckpt, pools=qck.q35_pools(num_blocks=16, page_size=4, slots=12), prefill_token_buckets=[4, 8, 12], decode_buckets=[1, 2], reuse_cache=True, conv_state_dtype="float32")
    r1, r2 = q35.Qwen35Runner(dict(cfg)), q35.Qwen35Runner(dict(cfg))
    r1.init()
    r2.init()

    toks = list(range(3, 15))
    cbt_ref = {"full": [[1, 2, 3]], "linear": [[1, 2, 3]]}
    out_ref = r1.forward(qck.q35_req(toks, [0], [0, 12], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [12], INPUT_CACHE_BLOCK_TABLES: cbt_ref, "request_ids": [101]}))
    ref_tail = decode_bf16_wire(out_ref["hidden_states"])[8:12]
    ref_dec = r1.forward(qck.q35_req([42], [12], [0, 1], [[1, 2, 3, 4]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 3, 4]], "linear": [[1, 2, 3, 4]]}, "request_ids": [101]}))

    # L1 HBM prefix hit on fresh request seq_len=8 reusing blocks (1, 2)
    out_l1 = r1.forward(qck.q35_req(toks[8:12], [8], [0, 4], [[1, 2, 5]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 5]], "linear": [[1, 2, 5]]}, "request_ids": [102]}))
    assert cos_sim(decode_bf16_wire(out_l1["hidden_states"]), ref_tail) >= 0.9999
    dec_l1 = r1.forward(qck.q35_req([42], [12], [0, 1], [[1, 2, 5, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 5, 6]], "linear": [[1, 2, 5, 6]]}, "request_ids": [102]}))
    assert cos_sim(dec_l1["hidden_states"], ref_dec["hidden_states"]) >= 0.9999

    # L2 sparse tail-block restore via slot_idx=(8-1)//4=1 -> linear slot -1, 9 onto cold worker r2
    full_ls, gdn_ls = list(r1._executor.stage_full_attn_layers), list(r1._executor.stage_gdn_layers)
    r2.kv_write([8, 9], full_ls, r1.kv_read([1, 2], full_ls, tag="full"), tag="full")
    r2.kv_write([9], gdn_ls, r1.kv_read([2], gdn_ls, tag="linear"), tag="linear")
    out_l2 = r2.forward(qck.q35_req(toks[8:12], [8], [0, 4], [[8, 9, 10]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[8, 9, 10]], "linear": [[-1, 9, 10]]}, "request_ids": [201]}))
    assert cos_sim(decode_bf16_wire(out_l2["hidden_states"]), ref_tail) >= 0.9999

    # Partial overwrite at [4..6) clears affected full+linear ckpts for block 2 while keeping (1,) intact
    cyc1 = r1._gdn_state_cycle()
    assert (1,) in cyc1._prefix_ckpts and (1, 2) in cyc1._prefix_ckpts and 2 in cyc1._linear_ckpts
    r1.forward(qck.q35_req([50, 51], [4], [0, 2], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [2], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2]], "linear": [[1, 2]]}, "request_ids": [103]}))
    assert (1,) in cyc1._prefix_ckpts and (1, 2) not in cyc1._prefix_ckpts and 2 not in cyc1._linear_ckpts
    r1.copy_blocks([1], [3], layers=full_ls)
    assert (1, 2, 3) not in cyc1._prefix_ckpts and (1,) in cyc1._prefix_ckpts


def test_qwen35_pd_prefix_cache_cpep_dpep_rank_coherence_and_split_kv(tmp_path) -> None:
    """Verify CP+EP -> DP+EP reuse handoff via split kv_write and D2D rank migration."""
    require_jax(4)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "cpep_dpep"), qck.q35_config(), shards=2)
    base = _rcfg(ckpt, pools=qck.q35_pools(num_blocks=16, page_size=4, slots=8), prefill_token_buckets=[4, 8], decode_buckets=[2], reuse_cache=True)
    r_ref = q35.Qwen35Runner(dict(base, decode_buckets=[1, 2]))
    r_p = q35.Qwen35Runner(dict(base, device_indices=[0, 1], prefill_parallel_mode="cp_ep", decode_parallel_mode="single", cp_size=2, ep_size=2))
    r_d = q35.Qwen35Runner(dict(base, device_indices=[2, 3], prefill_parallel_mode="single", decode_parallel_mode="dp_ep", dp_size=2, ep_size=2))
    for r in (r_ref, r_p, r_d):
        r.init()

    cbt = {"full": [[1, 2]], "linear": [[1, 2]]}
    pre = qck.q35_req(list(range(2, 10)), [0], [0, 8], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [301]})
    assert cos_sim(r_p.forward(dict(pre))["hidden_states"], r_ref.forward(dict(pre))["hidden_states"]) >= 0.999

    full_ls, gdn_ls = list(r_p._executor.stage_full_attn_layers), list(r_p._executor.stage_gdn_layers)
    r_d.kv_write([1], full_ls, r_p.kv_read([1], full_ls, tag="full"), tag="full")
    r_d.kv_write([2], full_ls, r_p.kv_read([2], full_ls, tag="full"), tag="full")
    half = max(1, len(gdn_ls) // 2)
    r_d.kv_write([2], gdn_ls[:half], r_p.kv_read([2], gdn_ls[:half], tag="linear"), tag="linear")
    r_d.kv_write([2], gdn_ls[half:], r_p.kv_read([2], gdn_ls[half:], tag="linear"), tag="linear")

    dec = qck.q35_req([25], [8], [0, 1], [[1, 2, 3]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 3]], "linear": [[-1, 2, 3]]}, "request_ids": [301]})
    assert cos_sim(r_d.forward(dict(dec))["hidden_states"], r_ref.forward(dict(dec))["hidden_states"]) >= 0.999

    # Mixed-rank decode request (block 1 on rank 0, block 9 on rank 1) fails closed with Q35KvPoolExhaustedError; wire I/O stays lossless
    with pytest.raises(q35.Q35KvPoolExhaustedError, match="multiple DP ranks"):
        r_d.forward(qck.q35_req([25], [8], [0, 1], [[1, 9]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [302]}))
    raw_56 = r_d.kv_read([1, 2], full_ls, tag="full")
    r_d.kv_write([5, 6], full_ls, raw_56, tag="full")
    assert r_d.kv_read([5, 6], full_ls, tag="full") == raw_56


def test_qwen35_reuse_cache_cuda_graph_zero_recompile(tmp_path) -> None:
    """Verify reuse_cache=True + enable_cuda_graph=True executes cold, sparse, partial, and decode with 0 steady recompiles."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "cg"), qck.q35_config(), shards=1)
    runner = q35.Qwen35Runner(
        _rcfg(ckpt, pools=qck.q35_pools(num_blocks=16, page_size=4, slots=8), prefill_token_buckets=[4, 8], decode_buckets=[1], enable_cuda_graph=True, reuse_cache=True)
    )
    runner.init()
    ex = runner._executor
    # Prime both full-8 and partial-4 prefill paths + decode once, then verify 0 recompiles on repeat
    runner.forward(qck.q35_req(list(range(1, 9)), [0], [0, 8], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2]], "linear": [[1, 2]]}, "request_ids": [401]}))
    runner.forward(qck.q35_req(list(range(9, 13)), [4], [0, 4], [[1, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 3]], "linear": [[1, 3]]}, "request_ids": [402]}))
    runner.forward(qck.q35_req([15], [8], [0, 1], [[1, 2, 4]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 4]], "linear": [[1, 2, 4]]}, "request_ids": [401]}))

    n_pre0, n_dec0 = len(ex._prefill_jitted), len(ex._decode_jitted)
    n_lp0, n_ld0 = ex._layer_exec.executable_count("prefill"), ex._layer_exec.executable_count("decode")
    runner.forward(qck.q35_req(list(range(1, 9)), [0], [0, 8], [[5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: {"full": [[5, 6]], "linear": [[5, 6]]}, "request_ids": [403]}))
    runner.forward(qck.q35_req(list(range(9, 13)), [4], [0, 4], [[5, 7]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[5, 7]], "linear": [[5, 7]]}, "request_ids": [404]}))
    runner.forward(qck.q35_req(list(range(1, 9)), [0], [0, 8], [[9, 10]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: {"full": [[9, 10]], "linear": [[-1, 10]]}, "request_ids": [405]}))
    runner.forward(qck.q35_req(list(range(9, 13)), [8], [0, 4], [[9, 10, 11]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[9, 10, 11]], "linear": [[-1, 10, 11]]}, "request_ids": [406]}))
    runner.forward(qck.q35_req([16], [8], [0, 1], [[5, 6, 8]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"full": [[5, 6, 8]], "linear": [[5, 6, 8]]}, "request_ids": [403]}))
    assert (len(ex._prefill_jitted), len(ex._decode_jitted)) == (n_pre0, n_dec0)
    assert (ex._layer_exec.executable_count("prefill"), ex._layer_exec.executable_count("decode")) == (n_lp0, n_ld0)


def test_qwen35_ten_page_prefill_taps_and_l1_reuse_and_subchunk_fallback(tmp_path) -> None:
    """Verify >8 page prefill exports exact non-zero linear states for all blocks 10..19 and L1 prefix reuse."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "ten_pages"), qck.q35_config(), shards=1)
    toks = [((i * 7 + 3) % 50) + 1 for i in range(88)]
    blks = list(range(10, 20))
    cbt = {"full": [blks], "linear": [blks]}

    r_ref = q35.Qwen35Runner(
        _rcfg(ckpt, pools=qck.q35_pools(num_blocks=32, page_size=8, slots=32), prefill_token_buckets=[16, 80, 128], decode_buckets=[1], reuse_cache=False)
    )
    r_main = q35.Qwen35Runner(
        _rcfg(ckpt, pools=qck.q35_pools(num_blocks=32, page_size=8, slots=32), prefill_token_buckets=[16, 80, 128], decode_buckets=[1], reuse_cache=True)
    )
    r_cap = q35.Qwen35Runner(
        _rcfg(ckpt, pools=qck.q35_pools(num_blocks=32, page_size=8, slots=32), prefill_token_buckets=[16, 32, 80], decode_buckets=[1], reuse_cache=True, reuse_tap_slots=4)
    )
    for r in (r_ref, r_main, r_cap):
        r.init()

    gdn_ls = list(r_main._executor.stage_gdn_layers)
    with patch.object(q35, "run_boundary_split_forward", side_effect=AssertionError("unexpected split for 10-page bucket")):
        r_main.forward(qck.q35_req(toks[:80], [0], [0, 80], [blks], MODE_PREFILL, **{INPUT_Q_LENS: [80], INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [501]}))
    r_cap.forward(qck.q35_req(toks[:80], [0], [0, 80], [blks], MODE_PREFILL, **{INPUT_Q_LENS: [80], INPUT_CACHE_BLOCK_TABLES: cbt, "request_ids": [601]}))
    for b in blks:
        raw_m, raw_c = r_main.kv_read([b], gdn_ls, tag="linear"), r_cap.kv_read([b], gdn_ls, tag="linear")
        assert any(raw_m) and len(raw_m) == len(raw_c)
        for (sm, cm), (sc, cc) in zip(_unpack_lin_layers(r_main, raw_m), _unpack_lin_layers(r_cap, raw_c)):
            assert cos_sim(sm, sc) >= 0.9999 and cos_sim(cm, cc) >= 0.999

    r_ref.forward(qck.q35_req(toks[:16], [0], [0, 16], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [16], "request_ids": [701]}))
    out_ref = r_ref.forward(qck.q35_req(toks[16:24], [16], [0, 8], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [8], "request_ids": [701]}))
    out_l1_m = r_main.forward(qck.q35_req(toks[16:24], [16], [0, 8], [[10, 11, 21]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: {"full": [[10, 11, 21]], "linear": [[10, 11, 21]]}, "request_ids": [502]}))
    out_l1_c = r_cap.forward(qck.q35_req(toks[16:24], [16], [0, 8], [[10, 11, 21]], MODE_PREFILL, **{INPUT_Q_LENS: [8], INPUT_CACHE_BLOCK_TABLES: {"full": [[10, 11, 21]], "linear": [[10, 11, 21]]}, "request_ids": [602]}))
    assert cos_sim(out_l1_m["hidden_states"], out_ref["hidden_states"]) >= 0.9999
    assert cos_sim(out_l1_c["hidden_states"], out_ref["hidden_states"]) >= 0.9999


def test_qwen35_l1_reuse_after_l2_import_overwrite_and_dtype_check(tmp_path) -> None:
    """Verify L2 import -> Req 1 advance -> Req 2 L1 hit + kv_read + overwrite + linear wire dtype guard."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "l2_l1"), qck.q35_config(), shards=1)
    cfg = _rcfg(ckpt, pools=qck.q35_pools(num_blocks=16, page_size=4, slots=12), prefill_token_buckets=[4, 8, 12], decode_buckets=[1, 2], reuse_cache=True, conv_state_dtype="float32")
    r1, r2 = q35.Qwen35Runner(dict(cfg)), q35.Qwen35Runner(dict(cfg))
    r1.init()
    r2.init()
    toks = list(range(3, 15))
    full_ls, gdn_ls = list(r1._executor.stage_full_attn_layers), list(r1._executor.stage_gdn_layers)

    out_ref = r1.forward(qck.q35_req(toks, [0], [0, 12], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [12], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 3]], "linear": [[1, 2, 3]]}, "request_ids": [101]}))
    ref_tail = decode_bf16_wire(out_ref["hidden_states"])[8:12]
    exp_blk2_lin = r1.kv_read([2], gdn_ls, tag="linear")

    # Reject mismatched linear wire byte size (e.g., bf16 payload on fp32 runner)
    r_bf16 = q35.Qwen35Runner(dict(cfg, ssm_state_dtype="bfloat16"))
    r_bf16.init()
    with pytest.raises(ValueError, match="linear block byte size"):
        r2.kv_write([9], gdn_ls, r_bf16.kv_read([2], gdn_ls, tag="linear"), tag="linear")

    # Import block 9 onto cold r2, advance Req 1 to seq_len=12, then check kv_read([9]) & Req 2 L1 hit
    r2.kv_write([8, 9], full_ls, r1.kv_read([1, 2], full_ls, tag="full"), tag="full")
    r2.kv_write([9], gdn_ls, exp_blk2_lin, tag="linear")
    out_r1 = r2.forward(qck.q35_req(toks[8:12], [8], [0, 4], [[8, 9, 10]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[8, 9, 10]], "linear": [[-1, 9, 10]]}, "request_ids": [1]}))
    assert cos_sim(decode_bf16_wire(out_r1["hidden_states"]), ref_tail) >= 0.9999
    assert r2.kv_read([9], gdn_ls, tag="linear") == exp_blk2_lin

    out_r2 = r2.forward(qck.q35_req(toks[8:12], [8], [0, 4], [[8, 9, 11]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[8, 9, 11]], "linear": [[-1, 9, 11]]}, "request_ids": [2]}))
    assert cos_sim(decode_bf16_wire(out_r2["hidden_states"]), ref_tail) >= 0.9999

    # Overwrite block 9 via kv_write clears stale _linear_ckpts[9] and _blk_to_key[9]
    alt_toks = [t + 20 for t in toks]
    r1.forward(qck.q35_req(alt_toks, [0], [0, 12], [[4, 5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [12], INPUT_CACHE_BLOCK_TABLES: {"full": [[4, 5, 6]], "linear": [[4, 5, 6]]}, "request_ids": [102]}))
    alt_blk5_lin = r1.kv_read([5], gdn_ls, tag="linear")
    r2.kv_write([8, 9], full_ls, r1.kv_read([4, 5], full_ls, tag="full"), tag="full")
    r2.kv_write([9], gdn_ls, alt_blk5_lin, tag="linear")
    cyc2 = r2._gdn_state_cycle()
    assert 9 not in cyc2._linear_ckpts and 9 not in cyc2._blk_to_key
    assert r2.kv_read([9], gdn_ls, tag="linear") == alt_blk5_lin


def test_qwen35_multirank_overlapping_copy_blocks_chain_and_swap(tmp_path) -> None:
    """Verify kv_shards >= 2 overlapping copy_blocks chain [1,2]->[2,3] and swap [1,2]->[2,1] preserve payloads."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "ov_copy"), qck.q35_config(), shards=2)
    r_d = q35.Qwen35Runner(_rcfg(
        ckpt, device_indices=[0, 1], prefill_parallel_mode="single", decode_parallel_mode="dp_ep", dp_size=2, ep_size=2,
        pools=qck.q35_pools(num_blocks=8, page_size=4, slots=8), prefill_token_buckets=[4, 8], decode_buckets=[2], reuse_cache=True,
    ))
    r_d.init()
    assert r_d.kv.kv_shards == 2
    full_ls = list(r_d._executor.stage_full_attn_layers)
    # With num_blocks=8, kv_shards=2 (ppr=4): blocks 1, 2 live on rank 0; block 4 lives on rank 1

    b_sz = len(r_d.kv_read([1], full_ls, tag="full"))
    p1 = np.full((b_sz // 2,), 0x3FC0, dtype=np.uint16).tobytes()
    p2 = np.full((b_sz // 2,), 0x4010, dtype=np.uint16).tobytes()
    p3 = np.full((b_sz // 2,), 0x4070, dtype=np.uint16).tobytes()
    r_d.kv_write([1], full_ls, p1, tag="full")
    r_d.kv_write([4], full_ls, p2, tag="full")
    r_d.kv_write([2], full_ls, p3, tag="full")

    # Overlapping chain [1, 4] -> [4, 2] across distinct ranks
    assert r_d.copy_blocks([1, 4], [4, 2], layers=full_ls) == {"copied_blocks": 2, "completed": True}
    assert r_d.kv_read([4], full_ls, tag="full") == p1
    assert r_d.kv_read([2], full_ls, tag="full") == p2

    # Overlapping swap [1, 4] -> [4, 1] across distinct ranks
    r_d.kv_write([1], full_ls, p1, tag="full")
    r_d.kv_write([4], full_ls, p3, tag="full")
    assert r_d.copy_blocks([1, 4], [4, 1], layers=full_ls) == {"copied_blocks": 2, "completed": True}
    assert r_d.kv_read([4], full_ls, tag="full") == p1
    assert r_d.kv_read([1], full_ls, tag="full") == p3


def _assert_rpa_active_contract(kv_lens: np.ndarray, page_indices: np.ndarray, cu_q_lens: np.ndarray, distribution: np.ndarray) -> int:
    n_active = int(distribution[2])
    n_seqs = int(kv_lens.shape[0])
    pps = int(page_indices.shape[0]) // max(1, n_seqs)
    for i in range(n_active):
        q_len = int(cu_q_lens[i + 1] - cu_q_lens[i])
        kv_len = int(kv_lens[i])
        if not (0 < q_len <= kv_len):
            raise ValueError(f"Require 0 < q_len={q_len} <= kv_len={kv_len} at sequence {i}")
        if pps > 0 and int(page_indices[i * pps]) < 0:
            raise ValueError(f"Require valid page >= 0 at sequence {i}, got {int(page_indices[i * pps])}")
    return n_active


def test_qwen35_precompile_buckets_8dev_rpa_contract_and_sharded_gdn_zeros(tmp_path) -> None:
    """Verify 8-dev precompile_buckets enforces 0 < q_len <= kv_len on every active RPA call and shards GDN zeros."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.modules.attention import gqa_rpa as mod_rpa

    # Negative control: kv_len=0, q_len=1 (legacy decode warmup bug) must fail loudly
    with pytest.raises(ValueError, match="Require 0 < q_len=1 <= kv_len=0"):
        _assert_rpa_active_contract(np.array([0], np.int32), np.array([0], np.int32), np.array([0, 1], np.int32), np.array([1, 1, 1], np.int32))
    import importlib.util
    from rtp_llm.tpu.worker.kernels._whl_loader import import_tpu_inference

    if importlib.util.find_spec("tpu_inference") is not None:
        ref_rpa = import_tpu_inference("kernels.ragged_paged_attention.v3.kernel").ref_ragged_paged_attention
        assert ref_rpa is not None
    else:
        ref_rpa = None
    if ref_rpa is not None:
        kv_bad = jnp.zeros((8, 16, 1, 2, 128), jnp.bfloat16)
        q_bad = jnp.zeros((1, 2, 128), jnp.bfloat16)
        k_bad = jnp.zeros((1, 1, 128), jnp.bfloat16)
        with pytest.raises(ValueError, match="Require 0 <"):
            ref_rpa(q_bad, k_bad, k_bad, kv_bad, jnp.array([0], jnp.int32), jnp.array([0], jnp.int32), jnp.array([0, 1], jnp.int32), jnp.array([1, 1, 1], jnp.int32))
        ref_rpa(q_bad, k_bad, k_bad, kv_bad, jnp.array([1], jnp.int32), jnp.array([0], jnp.int32), jnp.array([0, 1], jnp.int32), jnp.array([1, 1, 1], jnp.int32))

    cfg_4l = qck.q35_config(_text={"num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"], "num_experts": 8, "mtp_num_hidden_layers": 0})
    ckpt = qck.write_q35_ckpt(str(tmp_path / "precompile_8dev"), cfg_4l, shards=1)
    active_calls, violations = [], []

    def _cb(kvl, pti, cuq, dist):
        kvl_a, pti_a, cuq_a, dist_a = np.asarray(kvl), np.asarray(pti), np.asarray(cuq), np.asarray(dist)
        try:
            n_act = _assert_rpa_active_contract(kvl_a, pti_a, cuq_a, dist_a)
        except ValueError as exc:
            violations.append(str(exc))
            return
        if n_act > 0:
            active_calls.append((int(kvl_a.shape[0]), n_act, int(cuq_a[1] - cuq_a[0]), int(kvl_a[0]), int(dist_a[0])))

    def _wrapped_rpa(*args, **kwargs):
        jax.debug.callback(_cb, args[4], args[5], args[6], args[7])
        return mod_rpa.rpa_paged_attention_jax(*args, **kwargs)

    from rtp_llm.tpu.worker.models.qwen35 import cp_attn as mod_cp_attn

    cp_calls, cp_violations = [], []
    orig_cp_attn = mod_cp_attn.cp_paged_attn_local

    def _cp_cb(q_pos, q_seq, q_val, kv_lens, bpr):
        qp_a, qs_a, qv_a, kvl_a = np.asarray(q_pos), np.asarray(q_seq), np.asarray(q_val), np.asarray(kv_lens)
        if bpr != 8:
            cp_violations.append(f"blocks_per_rank={bpr} != 8")
        if int(kvl_a[0]) < 2:
            cp_violations.append(f"kv_lens[0]={int(kvl_a[0])} < 2")
        for idx in range(int(qv_a.shape[0])):
            if bool(qv_a[idx]):
                sq, qp = int(qs_a[idx]), int(qp_a[idx])
                if not (0 <= qp < int(kvl_a[sq])):
                    cp_violations.append(f"q_pos={qp} out of [0, {int(kvl_a[sq])}) for seq={sq}")
        cp_calls.append((bpr, int(kvl_a[0]), int(np.sum(qv_a))))

    def _wrapped_cp(*args, **kwargs):
        bpr = int(kwargs["blocks_per_rank"])
        jax.debug.callback(lambda qp, qs, qv, kvl, _b=bpr: _cp_cb(qp, qs, qv, kvl, _b), args[4], args[5], args[6], args[9])
        return orig_cp_attn(*args, **kwargs)

    runner = q35.Qwen35Runner(_rcfg(
        ckpt, device_indices=list(range(8)), prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep",
        cp_size=8, dp_size=8, ep_size=8, kv_pool_layout="page_sharded", pools=qck.q35_pools(num_blocks=64, page_size=16, slots=16),
        decode_buckets=[8, 16, 32], prefill_token_buckets=[64], enable_cuda_graph=True, reuse_cache=True, aot_dispatch=True, layer_jit=True, gmm_rhs_pre=True,
    ))
    with patch.object(mod_rpa, "resolve_rpa_fn", return_value=_wrapped_rpa), patch.object(
        mod_cp_attn, "cp_paged_attn_local", side_effect=_wrapped_cp
    ):
        runner.init()
        runner.forward(
            qck.q35_req(
                list(range(1, 65)), [0], [0, 64], [[1, 2, 3, 4]], MODE_PREFILL,
                **{INPUT_Q_LENS: [64], "request_ids": [77]},
            )
        )
        runner.forward(
            qck.q35_req(
                list(range(1, 65)), [64], [0, 64], [[1, 2, 3, 4, 5, 6, 7, 8]], MODE_PREFILL,
                **{INPUT_Q_LENS: [64], "request_ids": [77]},
            )
        )

    ex = runner._executor
    assert all(b in ex.warmed_decode_buckets for b in (8, 16, 32))
    assert ex.warmed_prefill_buckets == [64]
    assert not violations, f"rpa_fn contract violations during precompile_buckets: {violations}"
    assert any(c[0] == 1 and c[4] > 0 for c in active_calls) and any(c[0] == 2 and c[4] > 0 for c in active_calls)
    assert any(c[0] == 4 and c[4] > 0 for c in active_calls)
    assert all(c[4] > 0 for c in active_calls)
    assert cp_calls and not cp_violations, f"cp_paged_attn_local contract violations: {cp_violations}"
    assert len(cp_calls) >= 8 and any(c[1] >= 2 for c in cp_calls)

    # Verify _prepare_per_layer_gdn_in allocates directly onto target sharding (no device-0 unsharded alloc)
    from rtp_llm.tpu.worker.models.qwen35 import pools as q35_pools
    c_dec, r_dec, _ = q35_pools._prepare_per_layer_gdn_in(None, 8, 3, (), ex.cfg, ex.tp_size, ex.w.decode_mesh, jax, jnp, dp_ax="dp")
    assert len(c_dec) == 3 and len(r_dec) == 3
    assert c_dec[0].sharding == NamedSharding(ex.w.decode_mesh, P("dp", None, None))
    assert r_dec[0].sharding == NamedSharding(ex.w.decode_mesh, P("dp", None, None, None))
    c_pre, r_pre, _ = q35_pools._prepare_per_layer_gdn_in(None, 8, 3, (), ex.cfg, ex.tp_size, ex.w.prefill_mesh, jax, jnp)
    assert len(c_pre) == 3 and len(r_pre) == 3
    assert c_pre[0].sharding == NamedSharding(ex.w.prefill_mesh, P(None, None, None))
    assert r_pre[0].sharding == NamedSharding(ex.w.prefill_mesh, P(None, None, None, None))
    assert len(devs) >= 8


def test_qwen35_gdn_in_zero_recompile_and_cold_prefill_cache(tmp_path) -> None:
    """Verify _prepare_per_layer_gdn_in and repeated Qwen35Runner.forward() trigger zero pools.py re-trace/re-compile."""
    import traceback
    from jax._src import compiler as jc
    from jax._src.interpreters import pxla
    from jax.sharding import NamedSharding, PartitionSpec as P
    import _fake_jax as fj
    from rtp_llm.tpu.worker.models.qwen35 import pools as q35_pools

    jax, jnp, devs = require_jax(8)
    cfg_4l = qck.q35_config(_text={"num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"], "num_experts": 8, "mtp_num_hidden_layers": 0})

    # Non-hashable sharding key and FakeJax compatibility (no isinstance/getattr/hasattr/setattr)
    unhashable_sh = {"mock_sharding": [1, 2]}
    assert q35_pools._sharding_cache_key(unhashable_sh) == id(unhashable_sh)
    assert q35_pools._sharding_cache_key(None) is None
    fake_j = fj.FakeJax(4)
    fake_z = q35_pools._cached_zero_fn(fake_j, jnp, (2, 2), jnp.float32, None)()
    assert tuple(fake_z.shape) == (2, 2)

    mesh_dec = jax.sharding.Mesh(devs[:8], ("dp",))
    mesh_pre = jax.sharding.Mesh(devs[:8], ("cp",))
    km1 = max(0, cfg_4l.linear_conv_kernel_dim - 1)
    st_cold = q35_pools.GdnStackStates.fresh(2, 3)
    st_part = q35_pools.GdnStackStates.fresh(2, 3)
    st_part.conv[0] = np.full((2, cfg_4l.gdn_conv_dim, km1), 2.5, np.float32)
    st_part.recurrent[0] = np.full(
        (2, cfg_4l.linear_num_value_heads, cfg_4l.linear_key_head_dim, cfg_4l.linear_value_head_dim), 1.5, np.float32
    )
    st_part_jax = q35_pools.GdnStackStates.fresh(2, 3)
    st_part_jax.conv[0] = jax.device_put(st_part.conv[0], NamedSharding(mesh_dec, P()))
    st_part_jax.recurrent[0] = jax.device_put(st_part.recurrent[0], NamedSharding(mesh_dec, P()))

    events = []
    zeros_calls = [0]
    bc_attr = "backend_compile_and_load" if "backend_compile_and_load" in dir(jc) else ("backend_compile" if "backend_compile" in dir(jc) else "")
    orig_l = pxla.lower_sharding_computation
    orig_bc = jc.backend_compile_and_load if bc_attr == "backend_compile_and_load" else (jc.backend_compile if bc_attr == "backend_compile" else None)
    orig_z = jnp.zeros

    def _rec(kind, fn, *a, **k):
        frames = traceback.extract_stack()
        in_prep = any(
            s.filename.endswith("qwen35/pools.py") and s.name in ("_prepare_per_layer_gdn_in", "_fill")
            for s in frames
        )
        events.append((kind, in_prep))
        return fn(*a, **k)

    try:
        pxla.lower_sharding_computation = lambda *a, **k: _rec("lower", orig_l, *a, **k)
        if bc_attr == "backend_compile_and_load":
            jc.backend_compile_and_load = lambda *a, **k: _rec("bc", orig_bc, *a, **k)
        elif bc_attr == "backend_compile":
            jc.backend_compile = lambda *a, **k: _rec("bc", orig_bc, *a, **k)
        jnp.zeros = lambda *a, **k: (zeros_calls.__setitem__(0, zeros_calls[0] + 1) or orig_z(*a, **k))

        for m, dax in ((mesh_dec, "dp"), (mesh_pre, None)):
            for mode_name, st, sls in (("none", None, ()), ("cold_fresh", st_cold, (0, 1)), ("partial_np", st_part, (0, 2)), ("partial_jax", st_part_jax, (0, 2))):
                q35_pools._prepare_per_layer_gdn_in(st, 8, 3, sls, cfg_4l, 1, m, jax, jnp, dp_ax=dax)
                e0, z0 = len(events), zeros_calls[0]
                for _ in range(5):
                    c_out, r_out, h_out = q35_pools._prepare_per_layer_gdn_in(st, 8, 3, sls, cfg_4l, 1, m, jax, jnp, dp_ax=dax)
                assert len(events) == e0, f"{mode_name} ({dax}) re-lowered/compiled: {events[e0:]}"
                assert zeros_calls[0] == z0, f"{mode_name} ({dax}) re-traced jnp.zeros"
                if mode_name.startswith("partial"):
                    np.testing.assert_array_equal(np.asarray(jax.device_get(h_out)), np.array([True, False, True, False, False, False, False, False]))
                    np.testing.assert_allclose(np.asarray(jax.device_get(c_out[0]))[2], 2.5)
                    np.testing.assert_allclose(np.asarray(jax.device_get(r_out[0]))[2], 1.5)
                    np.testing.assert_array_equal(np.asarray(jax.device_get(c_out[1])), 0.0)

        ckpt = qck.write_q35_ckpt(str(tmp_path / "zero_recomp_8dev"), cfg_4l, shards=1)
        runner = q35.Qwen35Runner(_rcfg(
            ckpt, device_indices=list(range(8)), prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep",
            cp_size=8, dp_size=8, ep_size=8, kv_pool_layout="page_sharded",
            pools=qck.q35_pools(num_blocks=64, page_size=16, slots=16), decode_buckets=[8], prefill_token_buckets=[16],
            enable_cuda_graph=True, reuse_cache=True, aot_dispatch=True, layer_jit=True, gmm_rhs_pre=True,
        ))
        runner.init()
        for idx, b in enumerate((1, 2, 3)):
            e0 = len(events)
            runner.forward(qck.q35_req(list(range(1, 17)), [0], [0, 16], [[b]], MODE_PREFILL, **{INPUT_Q_LENS: [16], INPUT_CACHE_BLOCK_TABLES: _cbt([b]), "request_ids": [100 + b]}))
            new_ev = events[e0:]
            assert not any(in_pools for _, in_pools in new_ev), f"cold prefill {idx} triggered pools.py compile: {new_ev}"
            if idx > 0:
                assert new_ev == [], f"repeated cold prefill {idx} re-lowered/compiled: {new_ev}"

        runner.forward(qck.q35_req(list(range(17, 33)), [16], [0, 16], [[1, 4]], MODE_PREFILL, **{INPUT_Q_LENS: [16], INPUT_CACHE_BLOCK_TABLES: _cbt([1, 4]), "request_ids": [201]}))
        e_r0 = len(events)
        runner.forward(qck.q35_req(list(range(17, 33)), [16], [0, 16], [[1, 5]], MODE_PREFILL, **{INPUT_Q_LENS: [16], INPUT_CACHE_BLOCK_TABLES: _cbt([1, 5]), "request_ids": [202]}))
        assert events[e_r0:] == [], f"repeated reuse prefill re-lowered/compiled: {events[e_r0:]}"

        runner.forward(qck.q35_req([40], [16], [0, 1], [[1, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: _cbt([1, 6]), "request_ids": [101]}))
        e_d0 = len(events)
        for st_len, tok in ((17, 41), (18, 42)):
            runner.forward(qck.q35_req([tok], [st_len], [0, 1], [[1, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: _cbt([1, 6]), "request_ids": [101]}))
        assert not any(in_pools for _, in_pools in events[e_d0:]), f"repeated decode triggered pools.py compile: {events[e_d0:]}"
    finally:
        pxla.lower_sharding_computation = orig_l
        if bc_attr == "backend_compile_and_load":
            jc.backend_compile_and_load = orig_bc
        elif bc_attr == "backend_compile":
            jc.backend_compile = orig_bc
        jnp.zeros = orig_z


def test_qwen35_bug1a_zero_padded_cbt_loud_read_and_tp_ep_parity(tmp_path) -> None:
    """Verify Bug 1A zero/-1 padded kv_cache_block_id PD parity, loud missing linear read, and tp_ep=8 parity."""
    require_jax(8)
    pad_inp = {INPUT_SEQ_LENS: [0, 0, 0], INPUT_CU_SEQLENS: [0, 20, 25, 29], INPUT_CACHE_BLOCK_TABLES: {"linear": [[1, 2, 3, 4], [5, 0, 0, 0], [6, -1, -1, -1]]}}
    assert [bm.cache_block_tail(pad_inp, "linear", i, page_size=8) for i in range(3)] == [3, 5, 6]
    assert [bm.cache_block_tail(pad_inp, "linear", i) for i in range(3)] == [4, 5, 6]
    assert bm.cache_block_tail({INPUT_SEQ_LENS: [0], INPUT_CU_SEQLENS: [0, 4], INPUT_CACHE_BLOCK_TABLES: {"linear": [[0, 0]]}}, "linear", 0, page_size=8) == 0

    ckpt = qck.write_q35_ckpt(str(tmp_path / "b1a"), qck.q35_config(), shards=2)
    pools = qck.q35_pools(num_blocks=32, page_size=8, slots=16)
    r_ref = q35.Qwen35Runner(_rcfg(ckpt, pools=pools, prefill_token_buckets=[8, 64], decode_buckets=[1, 4], conv_state_dtype="float32"))
    r_p = q35.Qwen35Runner(_rcfg(ckpt, device_indices=[0, 1, 2, 3], pools=pools, prefill_parallel_mode="cp_ep", decode_parallel_mode="single", cp_size=4, ep_size=4, prefill_token_buckets=[64], decode_buckets=[4], conv_state_dtype="float32"))
    r_d = q35.Qwen35Runner(_rcfg(ckpt, device_indices=[4, 5, 6, 7], pools=pools, prefill_parallel_mode="single", decode_parallel_mode="dp_ep", dp_size=4, ep_size=4, prefill_token_buckets=[8], decode_buckets=[4], conv_state_dtype="float32"))
    r_tp = q35.Qwen35Runner(_rcfg(ckpt, device_indices=[0, 1], pools=pools, prefill_parallel_mode="tp_ep", decode_parallel_mode="tp_ep", tp_size=2, ep_size=2, prefill_token_buckets=[32], decode_buckets=[1], conv_state_dtype="float32"))
    for r in (r_ref, r_p, r_d, r_tp):
        r.init()

    t_long, t_s1, t_s2 = list(range(1, 26)), [3, 7, 11, 15, 19], [2, 6, 10, 14]
    pre_bug = qck.q35_req(t_long + t_s1 + t_s2, [0, 0, 0], [0, 25, 30, 34], [[1, 2, 3, 4], [5, 0, 0, 0], [6, 0, 0, 0]], MODE_PREFILL, **{INPUT_Q_LENS: [25, 5, 4], INPUT_CACHE_BLOCK_TABLES: {"linear": [[1, 2, 3, 4], [5, 0, 0, 0], [6, -1, -1, -1]]}, "request_ids": [100, 101, 102]})
    pre_ref = qck.q35_req(t_s1, [0], [0, 5], [[7]], MODE_PREFILL, **{INPUT_Q_LENS: [5], INPUT_CACHE_BLOCK_TABLES: {"linear": [[7]]}, "request_ids": [201]})
    out_bug_p, out_ref_p = r_p.forward(dict(pre_bug)), r_ref.forward(dict(pre_ref))
    assert cos_sim(decode_bf16_wire(out_bug_p["hidden_states"])[25:30], out_ref_p["hidden_states"]) >= 0.9999
    assert cos_sim(r_tp.forward(dict(pre_ref))["hidden_states"], out_ref_p["hidden_states"]) >= 0.9999
    assert r_p._gdn_state_cycle()._blk_to_key.get(5) is not None and 0 not in r_p._gdn_state_cycle()._blk_to_key

    lin_bug, lin_ref = r_p.kv_read([5], None, tag="linear"), r_ref.kv_read([7], None, tag="linear")
    assert len(lin_bug) == len(lin_ref) and np.any(np.frombuffer(lin_bug, np.uint8) != 0)
    for (sb, cb), (sr, cr) in zip(_unpack_lin_layers(r_p, lin_bug), _unpack_lin_layers(r_ref, lin_ref)):
        assert cos_sim(sb, sr) > 0.9999 and cos_sim(cb, cr) > 0.9999
    r_d.kv_write([5], None, r_p.kv_read([5], None, tag="full"), tag="full")
    r_d.kv_write([5], None, lin_bug, tag="linear")
    dec_d = r_d.forward(qck.q35_req([23], [5], [0, 1], [[5]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"linear": [[5]]}, "request_ids": [101]}))
    dec_r = r_ref.forward(qck.q35_req([23], [5], [0, 1], [[7]], MODE_DECODE, **{INPUT_Q_LENS: [1], INPUT_CACHE_BLOCK_TABLES: {"linear": [[7]]}, "request_ids": [201]}))
    assert cos_sim(dec_d["hidden_states"], dec_r["hidden_states"]) > 0.9999

    r_p._gdn_state_cycle()._pop_state(bm.rid_key(101))
    with pytest.raises(RuntimeError, match="missing active linear/GDN state"):
        r_p.kv_read([5], None, tag="linear")


def test_qwen35_bug1b_stateless_oob_guard(tmp_path) -> None:
    """Verify stateless DP/CP block bounds fail closed with Q35KvPoolExhaustedError."""
    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "b1b"), qck.q35_config(), shards=1)
    r_reuse = q35.Qwen35Runner(_rcfg(ckpt, device_indices=[0, 1], pools=qck.q35_pools(num_blocks=4, page_size=8, slots=8), prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", cp_size=2, dp_size=2, ep_size=2, kv_pool_layout="page_sharded", reuse_cache=True))
    r_reuse.init()
    for b in (0, 1, 2, 3):
        r_reuse.forward(qck.q35_req([b + 1] * 4, [0], [0, 4], [[b]], MODE_PREFILL, **{INPUT_Q_LENS: [4], "request_ids": [b + 1]}))
    with pytest.raises(q35.Q35KvPoolExhaustedError, match="out of range"):
        r_reuse.forward(qck.q35_req([5] * 4, [0], [0, 4], [[4]], MODE_PREFILL, **{INPUT_Q_LENS: [4], "request_ids": [5]}))
    with pytest.raises(q35.Q35KvPoolExhaustedError, match="multiple DP ranks"):
        r_reuse.forward(qck.q35_req([5], [8], [0, 1], [[0, 2]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [6]}))


@pytest.mark.parametrize("draft_steps", [1, 4])
def test_qwen35_decode_async_mtp_future_map_zero_recompile_and_parity(tmp_path, draft_steps: int) -> None:
    """Verify 8-dev Decode Async (max_in_flight>=2) + MTP future_map + GDN verify rollback + 0 compiles for c=1 & c=4."""
    from rtp_llm.tpu.worker.runtime import async_chain as rt_async
    jax, _, _ = require_jax(8)
    n_tok = draft_steps + 1
    ckpt = qck.write_q35_ckpt(str(tmp_path / f"mtp_async_c{draft_steps}"), qck.q35_config(), seed=11, shards=1)
    pools = qck.q35_pools(mtp=16, num_blocks=64, page_size=8, slots=16)
    common_8 = dict(device_indices=list(range(8)), prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", cp_size=8, dp_size=8, ep_size=8, kv_pool_layout="page_sharded", pools=pools, prefill_token_buckets=[8, 16])
    ref_r = q35.Qwen35Runner(_rcfg(ckpt, **common_8, decode_buckets=[8], async_max_in_flight=None, async_token_subst=False))
    run = q35.Qwen35Runner(_rcfg(ckpt, **common_8, mtp_num_blocks=16, decode_buckets=[4, 8], gen_num_per_cycle=n_tok, async_max_in_flight=2, async_token_subst=True, enable_cuda_graph=True, reuse_cache=True))
    ref_r.init()
    run.init()
    assert run.async_enabled and run.async_chain.max_in_flight >= 2 and run.token_substitutor.enabled
    assert run.token_substitutor.layout.row_width == n_tok
    spec_pipe = rt_async.resolve_runner_spec_pipeline(run)
    assert spec_pipe.max_in_flight >= 2
    layout, lm_vh = run.token_substitutor.layout, np.asarray(jax.device_get(run._dec_lm_vh), np.float32)

    prompt = [3, 7, 11, 15, 19, 23]
    h_pre_ref = decode_bf16_wire(ref_r.forward(qck.q35_req(prompt, [0], [0, 6], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [6], "request_ids": [1]}))["hidden_states"])
    seed_tok0, a_acc = int(np.argmax(h_pre_ref[-1] @ lm_vh.T)), (1 if draft_steps == 1 else 2)

    with ZeroRecompileGuard(jax, layer_exec=run._executor._layer_exec, strict=True, label=f"mtp_async_c{draft_steps}") as guard:
        # 1. Overlapping async submit (max_in_flight >= 2) with DeviceOnlyAuxFuture (0 wire aux D2H)
        h1 = run.submit_async(qck.q35_req(prompt, [0], [0, 6], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [6], "request_ids": [101], INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True}))
        h2 = run.submit_async(qck.q35_req([4, 8, 12, 16, 20, 24], [0], [0, 6], [[3, 4]], MODE_PREFILL, **{INPUT_Q_LENS: [6], "request_ids": [102], INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True, INPUT_SKIP_WIRE_HIDDEN: True}))
        assert run.async_chain.stats()["max_observed_in_flight"] >= 2
        ack1, ack2 = run.fetch_async(h1, timeout_ms=30000), run.fetch_async(h2, timeout_ms=30000)
        assert "aux_hidden_states" not in ack1 and ack2[WIRE_HIDDEN_SKIPPED_KEY] is True
        h_p1 = decode_bf16_wire(ack1["hidden_states"])
        assert cos_sim(h_p1[-1], h_pre_ref[-1]) >= 0.9999

        # 2. Overlapping AsyncSpecPipeline rounds (>=2 in flight) using DevicePairedHiddens handles (0 D2H aux)
        dh1, dh2 = ack1[DEVICE_HIDDEN_HANDLE_KEY], ack2[DEVICE_HIDDEN_HANDLE_KEY]
        sh1 = spec_pipe.submit({MTP_INPUT_ACCEPTED_TOKENS: [prompt[1:] + [seed_tok0]], MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh1, MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(6)), MTP_INPUT_DRAFT_BLOCK_TABLES: [[1]], MTP_INPUT_DRAFT_KV_LENS: [0], MTP_INPUT_NUM_TOKENS: n_tok, MTP_INPUT_REQUEST_SLOTS: [0], MTP_INPUT_SKIP_WIRE_HIDDENS: True})
        sh2 = spec_pipe.submit({MTP_INPUT_ACCEPTED_TOKENS: [[8, 12, 16, 20, 24, 5]], MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh2, MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(6)), MTP_INPUT_DRAFT_BLOCK_TABLES: [[2]], MTP_INPUT_DRAFT_KV_LENS: [0], MTP_INPUT_NUM_TOKENS: n_tok, MTP_INPUT_REQUEST_SLOTS: [1], MTP_INPUT_SKIP_WIRE_HIDDENS: True})
        assert spec_pipe.stats()["max_observed_in_flight"] >= 2 and spec_pipe.spec_cache.stats()["hits"] >= 2
        res1 = spec_pipe.fetch(sh1)["result"]
        _ = spec_pipe.fetch(sh2)["result"]
        fmap_np = np.asarray(jax.device_get(run.ensure_future_token_map(run._executor.primary_device)), np.int32)
        exp_slots = [int(fmap_np[1 + 0 * layout.row_width + c]) for c in range(n_tok)]
        assert res1["draft_tokens"][0] == exp_slots and len(exp_slots) == n_tok

        # 3. Target Verify using negative placeholders + partial-accept GDN rollback (seq_len 6+n_tok -> 6+a_acc)
        ph_toks = layout.placeholder_row(0, n_tok)
        vh1 = run.submit_async(qck.q35_req(ph_toks, [6], [0, n_tok], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [n_tok], "request_ids": [101], INPUT_IS_TARGET_VERIFY: True, INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: False}))
        v_ack1 = run.fetch_async(vh1, timeout_ms=30000)
        vh_arr1 = decode_bf16_wire(v_ack1["hidden_states"])

        sh_rb = spec_pipe.submit({MTP_INPUT_ACCEPTED_TOKENS: [res1["draft_tokens"][0][:a_acc]], MTP_INPUT_PAIRED_HIDDENS_HANDLE: v_ack1[DEVICE_HIDDEN_HANDLE_KEY], MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(a_acc)), MTP_INPUT_DRAFT_BLOCK_TABLES: [[1]], MTP_INPUT_DRAFT_KV_LENS: [6], MTP_INPUT_NUM_TOKENS: n_tok, MTP_INPUT_REQUEST_SLOTS: [0], MTP_INPUT_SKIP_WIRE_HIDDENS: True})
        res_rb = spec_pipe.fetch(sh_rb)["result"]
        assert res_rb["kv_lens_after"] == [6 + a_acc + draft_steps]

        vh2 = run.submit_async(qck.q35_req(layout.placeholder_row(0, n_tok), [6 + a_acc], [0, n_tok], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [n_tok], "request_ids": [101], INPUT_IS_TARGET_VERIFY: True, INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: False}))
        v_ack2 = run.fetch_async(vh2, timeout_ms=30000)
        vh_arr2 = decode_bf16_wire(v_ack2["hidden_states"])

        # 4. Async decode chain with negative placeholders & zero host sync fallback
        hs0 = run.async_chain.stats()["host_sync_count"]
        dh_d1 = run.submit_async(qck.q35_req([layout.placeholder(0, 0)], [6 + a_acc + n_tok], [0, 1], [[1, 2]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [101], "slot_indices": [0], INPUT_SKIP_WIRE_HIDDEN: True}))
        dh_d2 = run.submit_async(qck.q35_req([layout.placeholder(1, 0)], [6], [0, 1], [[3, 4]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [102], "slot_indices": [1], INPUT_SKIP_WIRE_HIDDEN: True}))
        d1, d2 = run.fetch_async(dh_d1, timeout_ms=30000), run.fetch_async(dh_d2, timeout_ms=30000)
        assert d1[WIRE_HIDDEN_SKIPPED_KEY] and d2[WIRE_HIDDEN_SKIPPED_KEY] and run.async_chain.stats()["host_sync_count"] == hs0
    assert guard.report.passed and len(guard.report.compile_events) == 0 and guard.report.executable_delta == 0

    # 5. Compare hidden & greedy token parity against sync reference (including across partial-accept GDN rollback!)
    for idx_v, tk in enumerate(res1["draft_tokens"][0]):
        hd = decode_bf16_wire(ref_r.forward(qck.q35_req([tk], [6 + idx_v], [0, 1], [[1, 2]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [1]}))["hidden_states"])[0]
        assert cos_sim(vh_arr1[idx_v], hd) >= 0.9999 and int(np.argmax(vh_arr1[idx_v] @ lm_vh.T)) == int(np.argmax(hd @ lm_vh.T))
    ref_r.forward(qck.q35_req(prompt, [0], [0, 6], [[5]], MODE_PREFILL, **{INPUT_Q_LENS: [6], "request_ids": [9]}))
    for step_i, tk in enumerate(res1["draft_tokens"][0][:a_acc] + res_rb["draft_tokens"][0]):
        hd = decode_bf16_wire(ref_r.forward(qck.q35_req([tk], [6 + step_i], [0, 1], [[5, 6]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [9]}))["hidden_states"])[0]
        if step_i >= a_acc:
            got = vh_arr2[step_i - a_acc]
            assert cos_sim(got, hd) >= 0.9999 and int(np.argmax(got @ lm_vh.T)) == int(np.argmax(hd @ lm_vh.T))


def test_b11_qwen35_and_batch_meta_regressions(tmp_path) -> None:
    """Regressions for batch_meta (GYu, Kwn) and B11 (HsV, Huz, KFR, HyD, KH1, KK5, H7B, KNC, F_j)."""
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.protocol import WorkerRequestError
    from rtp_llm.tpu.worker.models.qwen35 import batching as qb, config as qc, pools as qp, state_mtp as qsm, weights as qw

    assert bm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [16]}, 16) is False
    assert bm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [32, 32]}, 16) is True
    assert bm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [32, 8]}, 16) is False
    for fn_chk in (lambda: bm.prefill_chunk_rounds([0, 32, 40], [0, 0], 16), lambda: qb.pages_per_seq_bucket_of(300, max_cap=256)):
        with pytest.raises((WorkerRequestError, ValueError)):
            fn_chk()

    # KFR/J_o: dp_sharded=False keeps global block IDs across ranks
    pk = qb.pack_dp_batch_stateless([1], [16], [[9, 10]], 4, 2, num_ranks=8, pages_per_rank=4, page_size=16, dp_sharded=False)
    assert pk.orig_to_slot == [0] and pk.owners == [2] and pk.block_tables_local[0].tolist() == [9, 10]

    # KH1: kv_shards=8 with dp=1 decode_mesh does NOT shard decode axis 0 on "dp".
    jax, jnp, _ = require_jax(8)
    devs = jax.devices()[:8]
    pre_m, dec_m, qcfg = Mesh(np.array(devs), ("cp",)), Mesh(np.array(devs).reshape(1, 8), ("dp", "tp")), qck.q35_config()
    kvp = qp.build_spmd_kv_pool(qcfg, 32, 8, [3], SimpleNamespace(prefill_mesh=pre_m, decode_mesh=dec_m, mode_cfg=SimpleNamespace(uses_dp=False, uses_cp=True, prefill_cp_size=8, decode_dp_size=1, prefill_tp_size=1, decode_tp_size=8), tp_size=8))
    assert kvp.prefill_spec == P("cp", None, "tp") and kvp.decode_spec == P(None, None, "tp")

    # KK5: Q35SpmdMtpProposer rejects mm_features on commit & commit_and_propose.
    prop = object.__new__(qsm.Q35SpmdMtpProposer)
    for fn_mm in (lambda: prop.commit([[1]], np.zeros((1, 4), np.float32), [[1]], [0], mm_features=[1]), lambda: prop.commit_and_propose([[1]], np.zeros((1, 4), np.float32), [[1]], [0], 2, mm_features=[1])):
        with pytest.raises(WorkerRequestError, match="multimodal"):
            fn_mm()

    # H7B + Huz runner release_request + free_blocks; F_j active-batch eviction guard.
    ckpt = qck.write_q35_ckpt(str(tmp_path / "b11_h7b"), qck.q35_config(), shards=1)
    run = q35.Qwen35Runner(_rcfg(ckpt, pools=qck.q35_pools(num_blocks=64, page_size=8, slots=8), prefill_token_buckets=[8], decode_buckets=[1], reuse_cache=True))
    run.init()
    assert run._gdn_cycle._max_prefix >= 256
    run.forward(qck.q35_req([1, 2], [0], [0, 2], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [2], "request_ids": [71]}))
    assert run.release_request(71) is True
    assert run.free_blocks([2, 3]) >= 0
    cyc_f = qsm.GdnRequestStateCycle(1, 1, lambda xs, axis=0: jnp.concatenate(xs, axis=axis), jnp.zeros)
    cyc_f.incoming({INPUT_MODE: MODE_PREFILL, INPUT_SEQ_LENS: [0, 0], INPUT_CU_SEQLENS: [0, 2, 4], INPUT_TOKEN_IDS: [1, 2, 3, 4], "request_ids": [1, 2]})
    with pytest.raises(RuntimeError, match="capacity=1"):
        cyc_f.outgoing({INPUT_MODE: MODE_PREFILL, INPUT_SEQ_LENS: [0, 0], INPUT_CU_SEQLENS: [0, 2, 4], INPUT_TOKEN_IDS: [1, 2, 3, 4], "request_ids": [1, 2]}, SimpleNamespace(_is_spmd_stacked=False, num_seqs=2, conv=[np.zeros((2, 4, 2))], recurrent=[np.zeros((2, 2, 4, 4))]))

    # KNC: ep=1, tp=2 per-expert BF16 + FP8 sharding along P(None, None, "tp") & P(None, "tp", None).
    tp_m, ne, hm, im = Mesh(np.array(devs[:2]), ("tp",)), int(qcfg.num_experts), int(qcfg.hidden_size), int(qcfg.moe_intermediate_size)
    buf = {f"model.layers.0.mlp.experts.{e}.{k}_proj.weight": np.ones((hm, im) if k == "down" else (im, hm), np.float32) for e in range(ne) for k in ("gate", "up", "down")}
    src_m = type("_Src", (dict,), {"tensor_spec": lambda _s, _k: SimpleNamespace(dtype="bfloat16")})(buf)
    for is_fp8 in (False, True):
        w13, s13, w2, s2 = qw._pack_experts_layer(src_m, "model.layers.0", buf, qcfg, is_fp8, 1, 2, jax, jnp, devs[0], tp_m, None)
        assert w13.sharding.spec == P(None, None, "tp") and w2.sharding.spec == P(None, "tp", None)
        assert (s13 is None and s2 is None) if not is_fp8 else (s13.sharding.spec == P(None, None, None, "tp") and s2.sharding.spec == P(None, "tp", None, None))


def test_qwen35_lock_order_spmd_write_full_layers_and_draft_copy_blocks() -> None:
    """Verify spmd_write_full_layers keeps pool._io_lock across block_until_ready and copy_blocks holds _draft_lock."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.models.qwen35 import kv_wire_io, pools, runner as q35_runner

    jax, jnp, devs = require_jax(1)
    mesh = Mesh(np.array(devs[:1]).reshape(1, 1), ("dp", "tp"))
    sh_kv, sh_rep = NamedSharding(mesh, P("dp", None, "tp")), NamedSharding(mesh, P())
    events: list[str] = []

    class _TrackLock:
        def __init__(self, label: str) -> None:
            self._label, self.held = label, False

        def __enter__(self):
            events.append(f"{self._label}:enter")
            self.held = True
            return self

        def __exit__(self, *_a):
            self.held = False
            events.append(f"{self._label}:exit")

    pool_lock = _TrackLock("pool_io")
    layer_arr = jax.device_put(jnp.zeros((4, 2, 1, 2, 16), dtype=jnp.bfloat16), sh_kv)
    pool = pools.SpmdKvPool([layer_arr], num_blocks=4, pages_per_rank=4, page_tokens=2, kv_shards=1, tp_size=1, layer_indices=(1,), layout="page_sharded", prefill_mesh=mesh, decode_mesh=mesh, prefill_spec=P("dp", None, "tp"), decode_spec=P("dp", None, "tp"), local_shape=(4, 2, 1, 2, 16), num_kv_heads=1)
    pool._io_lock = pool_lock
    raw_u16 = np.zeros((1, 2, 1, 2, 16), dtype=np.uint16).tobytes()
    with patch.object(kv_wire_io, "_get_scatter_jit", return_value=lambda arr, _ix, _u: (events.append("scatter"), arr)[1]), patch.object(jax, "block_until_ready", side_effect=lambda x: events.append(f"bur:{pool_lock.held}")):
        kv_wire_io.spmd_write_full_layers(pool, [0], [0], raw_u16, wait_for_completion=True)
    assert events == ["pool_io:enter", "scatter", "bur:True", "pool_io:exit"]

    draft_lock, copy_events = _TrackLock("draft_lock"), []
    r = q35_runner.Qwen35Runner({})
    r.qwen35_config = SimpleNamespace()
    r._executor = SimpleNamespace(stage_full_attn_layers=(0,), stage_gdn_layers=())
    r.kv = SimpleNamespace(num_blocks=4)
    r._mtp_proposer = SimpleNamespace(
        pool=SimpleNamespace(kv_pages=jax.device_put(jnp.zeros((4, 2, 2, 16), dtype=jnp.bfloat16), sh_rep), layers=[0], num_pages=4),
        _pool_lock=draft_lock,
    )
    orig_jit = jax.jit
    with patch.object(jax, "jit", side_effect=lambda fn, **kw: lambda *a, **k: (copy_events.append(("copy", draft_lock.held)), orig_jit(fn, **kw)(*a, **k))[1]):
        assert r.copy_blocks([0], [1], layers=[0], tag="draft") == {"copied_blocks": 1, "completed": True}
    assert copy_events == [("copy", True)] and events[-2:] == ["draft_lock:enter", "draft_lock:exit"]
