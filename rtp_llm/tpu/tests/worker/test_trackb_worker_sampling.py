# -*- coding: utf-8 -*-
"""Worker CPU unit tests for Track B Option 1 device lm_head, SampledOutputFuture, and Qwen38 step outputs."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rtp_llm.tpu import protocol as p
from rtp_llm.tpu.worker import server_helpers
from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge, runner as q38_runner
from rtp_llm.tpu.worker.modules.base import sampling
from rtp_llm.tpu.worker.runtime import async_chain, bf16_wire, runner_base


def test_compiled_lm_head_logits_host_parity_f32_and_bf16():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(3, 8)).astype(np.float32)
    w = rng.normal(size=(11, 8)).astype(np.float32)

    lg_f32 = sampling.compiled_lm_head_logits(x, w)
    assert lg_f32.shape == (3, 11) and lg_f32.dtype == np.float32
    np.testing.assert_allclose(lg_f32, x @ w.T, rtol=1e-5, atol=1e-5)

    # Raw uint16 bf16 weights orientation parity.
    w_u16 = bf16_wire.f32_to_bf16_u16(w)
    w_ref = bf16_wire.bf16_u16_to_f32(w_u16)
    lg_bf16 = sampling.compiled_lm_head_logits(x, w_u16)
    np.testing.assert_allclose(lg_bf16, x @ w_ref.T, rtol=1e-5, atol=1e-5)


def test_sampled_output_future_skips_aux_and_validates_result():
    hidden = np.zeros((2, 4), dtype=np.float32)
    aux = np.ones((2, 8), dtype=np.float32)
    logits = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
    toks = np.array([1, 0], dtype=np.int32)
    probs = np.array([0.9, 0.8], dtype=np.float32)

    fut = runner_base.SampledOutputFuture(
        hidden, aux, logits=logits, sampled_tokens=toks, sampled_probs=probs, skip_aux_wire=True,
    )
    assert fut.is_ready() is True
    assert fut.aux_wire(2) is None  # zero D2H of aux when skip_aux_wire=True

    extras = fut.extra_keys()
    assert p.OUTPUT_LOGITS in extras
    assert p.OUTPUT_SAMPLED_TOKENS in extras
    assert p.OUTPUT_SAMPLED_PROBS in extras

    class _DummyRunner(runner_base.TpuModelRunnerBase):
        pass

    r = _DummyRunner({})
    meta = async_chain.make_forward_meta(2, 2, 4, skip_wire_hidden=True)
    res = r.forward_materialize(fut, meta)
    assert res[p.WIRE_HIDDEN_SKIPPED_KEY] is True
    assert "hidden_states" not in res
    assert server_helpers._validate_hidden_result(res, "forward") is res

    # _forward_via_chain must handle omitted hidden_states cleanly.
    r._async_window = 1
    r.async_chain = SimpleNamespace(
        submit=lambda _in: 1,
        fetch=lambda _h, timeout_s=None: {"ready": True, "handle": 1, **res},
    )
    via_chain = r._forward_via_chain({})
    assert via_chain[p.WIRE_HIDDEN_SKIPPED_KEY] is True
    assert "hidden_states" not in via_chain


def test_qwen38_runner_caps_and_build_step_output_logits_and_sampled():
    assert q38_runner.Qwen38Runner.supports_device_lm_head is True
    assert q38_runner.Qwen38Runner.supports_device_sampling is True

    class _DummyQ38:
        qwen38_config = SimpleNamespace(hc_dim=8, tie_word_embeddings=False)
        _mtp_device_obj = None
        _decode_rs = None
        _prefill_spmd = None
        _lm_head_repl = {}
        token_substitutor = None
        _seg_weights = SimpleNamespace(
            has_lm_head=lambda: True,
            lm_head=lambda: np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0, 0.0],
                    [0.0, 0.0, 3.0, 0.0],
                ],
                dtype=np.float32,
            ),
        )

    runner = _DummyQ38()
    batch = SimpleNamespace(seq_lens=[0, 0], token_ids=[1, 2, 3, 4], cu_q=[0, 2, 4])
    meta = async_chain.make_forward_meta(4, 4, 4, mode=p.MODE_PREFILL, num_seqs=2)

    # 1. Prefill logits slices last token per sequence (rows 1 and 3).
    sample = np.array(
        [
            [9.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],  # last of seq 0 -> logits [0, 2, 0]
            [9.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],  # last of seq 1 -> logits [0, 0, 3]
        ],
        dtype=np.float32,
    )
    aux = np.zeros((4, 8), dtype=np.float32)
    fut_lg, aux_out, _ = mtp_bridge.build_qwen38_step_output(
        runner, (sample, aux),
        {p.INPUT_COMPUTE_LM_HEAD: True, p.INPUT_CACHE_DEVICE_HIDDEN: True, p.INPUT_SKIP_WIRE_HIDDEN: True},
        batch, meta, capture=True, mode=p.MODE_PREFILL,
    )
    assert aux_out is None
    assert fut_lg.aux_wire(4) is None
    ext_lg = fut_lg.extra_keys()
    got_lg = np.frombuffer(ext_lg[p.OUTPUT_LOGITS][0], dtype=np.float32).reshape(ext_lg[p.OUTPUT_LOGITS][2])
    np.testing.assert_allclose(got_lg, np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=np.float32))

    # 2. Target verify sampled_tokens computes all 4 rows without slicing to 2 seqs.
    fut_sm, _, _ = mtp_bridge.build_qwen38_step_output(
        runner, (sample, aux),
        {p.INPUT_COMPUTE_LM_HEAD: True, p.INPUT_RETURN_SAMPLED_TOKENS: True, p.INPUT_IS_TARGET_VERIFY: True},
        batch, meta, capture=True, mode=p.MODE_PREFILL,
    )
    ext_sm = fut_sm.extra_keys()
    got_sm = np.frombuffer(ext_sm[p.OUTPUT_SAMPLED_TOKENS][0], dtype=np.int32).tolist()
    assert got_sm == [0, 1, 0, 2]

    # 3. need_all_logits=True keeps all 4 logit rows (even when capture=True).
    fut_all, _, _ = mtp_bridge.build_qwen38_step_output(
        runner, (sample, aux),
        {p.INPUT_COMPUTE_LM_HEAD: True, p.INPUT_NEED_ALL_LOGITS: True},
        batch, meta, capture=True, mode=p.MODE_PREFILL,
    )
    ext_all = fut_all.extra_keys()
    got_all = np.frombuffer(ext_all[p.OUTPUT_LOGITS][0], dtype=np.float32).reshape(ext_all[p.OUTPUT_LOGITS][2])
    assert got_all.shape == (4, 3)

    # 4. capture_aux_hidden=True without INPUT_LAST_TOKEN_ONLY / INPUT_SKIP_WIRE_HIDDEN / INPUT_NEED_ALL_LOGITS
    #    (chunked prefill final chunk or non-chunked drafts=[] with prefill_last_token_only=False)
    #    slices logits to [n_seq, V] and sampled_tokens to [n_seq], while keeping full [4, 4] hidden_states!
    fut_cap_lg, _, _ = mtp_bridge.build_qwen38_step_output(
        runner, (sample, aux),
        {p.INPUT_COMPUTE_LM_HEAD: True, p.INPUT_CAPTURE_AUX_HIDDEN: True},
        batch, meta, capture=True, mode=p.MODE_PREFILL,
    )
    ext_cap_lg = fut_cap_lg.extra_keys()
    got_cap_lg = np.frombuffer(ext_cap_lg[p.OUTPUT_LOGITS][0], dtype=np.float32).reshape(ext_cap_lg[p.OUTPUT_LOGITS][2])
    np.testing.assert_allclose(got_cap_lg, np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]], dtype=np.float32))
    assert fut_cap_lg.device_get().shape == (4, 4)

    fut_cap_sm, _, _ = mtp_bridge.build_qwen38_step_output(
        runner, (sample, aux),
        {p.INPUT_COMPUTE_LM_HEAD: True, p.INPUT_RETURN_SAMPLED_TOKENS: True, p.INPUT_CAPTURE_AUX_HIDDEN: True},
        batch, meta, capture=True, mode=p.MODE_PREFILL,
    )
    ext_cap_sm = fut_cap_sm.extra_keys()
    got_cap_sm = np.frombuffer(ext_cap_sm[p.OUTPUT_SAMPLED_TOKENS][0], dtype=np.int32)
    assert got_cap_sm.shape == (2,) and got_cap_sm.tolist() == [1, 2]
    assert fut_cap_sm.device_get().shape == (4, 4)


def test_qwen38_runner_last_only_sample_gating_and_future_concurrent_d2h():
    import threading
    from unittest.mock import patch
    from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod

    # 1. Concurrent SampledOutputFuture.extra_keys() executes device_get exactly once per tensor.
    calls = {"n": 0}
    gate = threading.Barrier(2)

    class _SlowFut(async_chain.DeviceFuture):
        _future_kind = "slow"
        def is_ready(self): return True
        def block_until_ready(self): pass
        def device_get(self):
            calls["n"] += 1
            return np.array([42], dtype=np.int32)

    fut = runner_base.SampledOutputFuture(
        np.zeros((1, 4), dtype=np.float32), sampled_tokens=_SlowFut(),
    )
    results = []

    def _run():
        gate.wait(timeout=2.0)
        results.append(fut.extra_keys())

    t1, t2 = threading.Thread(target=_run), threading.Thread(target=_run)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert calls["n"] == 1
    assert len(results) == 2

    # 2. Qwen38Runner._dispatch_step does NOT set last_only_sample=True unless INPUT_LAST_TOKEN_ONLY is True;
    #    forward_materialize receives 4 rows matching total_tokens=4 even when compute_lm_head=True + capture=True,
    #    and is_target_verify=True with compute_lm_head=True keeps return_device=True.
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    seen_calls = []
    mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    repl_sharding = NamedSharding(mesh, P())

    class _FakePrefillSpmd:
        _last_tap_future = None
        _jax = jax
        _sharding_repl = repl_sharding
        def try_forward(self, batch, q_all, slots, capture_aux=False, last_only=False, last_only_sample=None, return_device=False):
            seen_calls.append({"capture_aux": capture_aux, "last_only": last_only, "last_only_sample": last_only_sample, "return_device": return_device})
            n = 1 if last_only_sample else len(batch.token_ids)
            smp = np.ones((n, 4), dtype=np.float32)
            aux = np.ones((len(batch.token_ids), 8), dtype=np.float32) if capture_aux else None
            if return_device:
                smp = jax.device_put(smp, repl_sharding)
                if aux is not None:
                    aux = jax.device_put(aux, repl_sharding)
            return (smp, aux) if capture_aux else smp

    seen_dec = []

    class _FakeDecodeRs:
        _alloc = None
        _stacked = None
        _n = 1
        _repl = repl_sharding
        def _put(self, arr, sh): return jax.device_put(arr, sh)
        def prepare_batch(self, batch, slots, **_kw): return batch, slots
        def try_forward(self, batch, q_all, slots, capture_aux=False, **_kw):
            seen_dec.append(batch.mode)
            smp = jax.device_put(np.ones((len(batch.token_ids), 4), dtype=np.float32), repl_sharding)
            aux = jax.device_put(np.ones((len(batch.token_ids), 8), dtype=np.float32), repl_sharding) if capture_aux else None
            return (smp, aux) if capture_aux else smp

    r = q38_runner.Qwen38Runner({})
    r._plan_ready = True
    r.kv_page_tokens, r.kv_num_blocks, r.state_slots, r.ple_conv_slots = 16, 4, 4, 4
    r.qwen38_config = SimpleNamespace(hidden_size=4, hc_dim=8, ple_layers=(), ngram_size=1, eos_token_id=0, tie_word_embeddings=False)
    r._prefill_spmd = _FakePrefillSpmd()
    r._decode_rs = _FakeDecodeRs()
    r._seg_weights = SimpleNamespace(
        has_lm_head=lambda: True,
        lm_head=lambda: np.eye(4, dtype=np.float32),
    )
    r._ensure_executors = lambda: None
    with patch.object(q38_runner.qbt, "validate_segment_batch", lambda *a, **kw: len(a[0].token_ids)):
        base_in = {
            p.INPUT_TOKEN_IDS: [1, 2, 3, 4],
            p.INPUT_SEQ_LENS: [0],
            p.INPUT_CU_SEQLENS: [0, 4],
            p.INPUT_Q_LENS: [4],
            p.INPUT_BLOCK_TABLES: [[0]],
            p.INPUT_MODE: p.MODE_PREFILL,
            p.INPUT_CAPTURE_AUX_HIDDEN: True,
            p.INPUT_COMPUTE_LM_HEAD: True,
        }
        hid, meta = r.forward_dispatch(base_in)
        mat = r.forward_materialize(hid, meta)
        assert seen_calls[0]["last_only_sample"] is False
        assert seen_calls[0]["return_device"] is True
        assert mat["hidden_states"][2] == [4, 4]
        assert mat[p.OUTPUT_LOGITS][2] == [1, 4]

        hid_sm, meta_sm = r.forward_dispatch({**base_in, p.INPUT_RETURN_SAMPLED_TOKENS: True})
        mat_sm = r.forward_materialize(hid_sm, meta_sm)
        assert mat_sm["hidden_states"][2] == [4, 4]
        assert mat_sm[p.OUTPUT_SAMPLED_TOKENS][2] == [1]

        hid_nl, meta_nl = r.forward_dispatch({**base_in, p.INPUT_NEED_ALL_LOGITS: True})
        mat_nl = r.forward_materialize(hid_nl, meta_nl)
        assert mat_nl["hidden_states"][2] == [4, 4]
        assert mat_nl[p.OUTPUT_LOGITS][2] == [4, 4]

        hid_tv, meta_tv = r.forward_dispatch({**base_in, p.INPUT_IS_TARGET_VERIFY: True, p.INPUT_LAST_TOKEN_ONLY: True})
        mat_tv = r.forward_materialize(hid_tv, meta_tv)
        assert seen_dec == [p.MODE_DECODE] and meta_tv.mode == p.MODE_DECODE and len(seen_calls) == 3
        assert mat_tv["hidden_states"][2] == [4, 4] and mat_tv[p.OUTPUT_LOGITS][2] == [4, 4]

    # 3. GLM-5.3 list step_hiddens [arr(2, 4)] with num_tokens=1 produces 2D [2, 4] draft_hiddens wire.
    class _FakeGlmProposer:
        pool = None
        def commit_and_propose(self, acc, paired, tables, kv_lens, num_tokens):
            del acc, paired, tables, kv_lens, num_tokens
            return mtp_mod.MtpRoundResult(
                hiddens=[np.ones((1, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float32)],
                first_proposal=[11, 12],
                last_hidden=np.ones((2, 4), dtype=np.float32),
                draft_tokens=[[11], [12]],
                step_hiddens=[np.ones((2, 4), dtype=np.float32)],
                kv_lens_after=[5, 6],
            )

    wire_2x4 = mtp_mod.mtp_hidden_to_wire(np.ones((2, 4), dtype=np.float32))
    out_glm = mtp_mod.mtp_commit_and_propose_from_payload(
        _FakeGlmProposer(),
        {
            p.MTP_INPUT_ACCEPTED_TOKENS: [[1], [2]],
            p.MTP_INPUT_PAIRED_HIDDENS: wire_2x4,
            p.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0], [1]],
            p.MTP_INPUT_DRAFT_KV_LENS: [4, 5],
            p.MTP_INPUT_NUM_TOKENS: 1,
        },
    )
    assert out_glm["draft_hiddens"][2] == [2, 4]


def test_async_forward_chain_max_in_flight2_sampled_output_future_and_mtp_round_dispatch():
    from rtp_llm.tpu.worker.modules.speculative.mtp import DevicePairedHiddens, MtpRoundResult
    from rtp_llm.tpu.worker.modules.speculative.mtp_mixin import MtpRunnerMixin
    from rtp_llm.tpu.worker.runtime.async_spec_pipeline import DeviceSpecStateCache

    cache = DeviceSpecStateCache(max_entries=8)
    step_aux = [
        np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32),
        np.array([[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0]], dtype=np.float32),
    ]
    step_sample = [
        np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        np.array([[0.5, 0.6], [0.7, 0.8]], dtype=np.float32),
    ]
    step_toks = [
        np.array([11, 22], dtype=np.int32),
        np.array([33, 44], dtype=np.int32),
    ]
    step_idx = {"n": 0}

    def _dispatch_fn(inputs):
        i = step_idx["n"]
        step_idx["n"] += 1
        assert inputs[p.INPUT_MODE] == p.MODE_DECODE
        assert inputs[p.INPUT_COMPUTE_LM_HEAD] is True
        assert inputs[p.INPUT_RETURN_SAMPLED_TOKENS] is True
        assert inputs[p.INPUT_SKIP_WIRE_HIDDEN] is True
        assert inputs[p.INPUT_CACHE_DEVICE_HIDDEN] is True
        fut = runner_base.SampledOutputFuture(
            step_sample[i],
            step_aux[i],
            sampled_tokens=step_toks[i],
            skip_aux_wire=True,
        )
        meta = async_chain.make_forward_meta(2, 2, 2, mode=p.MODE_DECODE, num_seqs=2, skip_wire_hidden=True)
        return async_chain.DispatchResult(hidden=fut, new_kv=None, meta=meta)

    chain = async_chain.AsyncForwardChain(_dispatch_fn, max_in_flight=2, spec_cache=cache)
    dec_payload = {
        p.INPUT_MODE: p.MODE_DECODE,
        p.INPUT_COMPUTE_LM_HEAD: True,
        p.INPUT_RETURN_SAMPLED_TOKENS: True,
        p.INPUT_SKIP_WIRE_HIDDEN: True,
        p.INPUT_CACHE_DEVICE_HIDDEN: True,
        p.MTP_INPUT_REQUEST_SLOTS: [0, 1],
    }

    h0 = chain.submit(dec_payload)
    h1 = chain.submit(dec_payload)
    assert h0 != h1
    assert chain.stats()["in_flight_depth"] == 2

    # Resolve both handles BEFORE fetching either: zero AttributeError, distinct aux preserved.
    resolved_0 = cache.resolve_spec_inputs({p.MTP_INPUT_PAIRED_HIDDENS_HANDLE: h0})
    resolved_1 = cache.resolve_spec_inputs({p.MTP_INPUT_PAIRED_HIDDENS_HANDLE: h1})
    ph0 = resolved_0[p.MTP_INPUT_PAIRED_HIDDENS]
    ph1 = resolved_1[p.MTP_INPUT_PAIRED_HIDDENS]
    assert type(ph0) is DevicePairedHiddens
    assert type(ph1) is DevicePairedHiddens
    np.testing.assert_allclose(ph0.tensor, step_aux[0])
    np.testing.assert_allclose(ph1.tensor, step_aux[1])
    assert not np.allclose(ph0.tensor, ph1.tensor)

    # Drive MtpRunnerMixin.mtp_round_dispatch with resolved DevicePairedHiddens & bucketed [s_b=4 > batch=2] output.
    seen_paired = []

    class _Proposer:
        pool = None

        def commit_and_propose_device(self, acc, paired, tables, kv_lens, num_tokens):
            del tables
            seen_paired.append(paired.tensor)
            bucketed_ids = np.array([[101, 102], [103, 104], [0, 0], [0, 0]], dtype=np.int32)
            res = MtpRoundResult(
                hiddens=paired.tensor,
                first_proposal=[int(r[0]) for r in bucketed_ids[: len(acc)]],
                last_hidden=paired.tensor,
                draft_tokens=bucketed_ids,
                step_hiddens=None,
                kv_lens_after=[int(kv_lens[b]) + len(acc[b]) + num_tokens - 1 for b in range(len(acc))],
                draft_ids_device=bucketed_ids,
                hidden_lens=[len(r) for r in acc],
            )
            return res, bucketed_ids[:, 0], None, None

    class _MtpRunner(MtpRunnerMixin):
        def __init__(self):
            self._mtp_proposer = _Proposer()

    mtp_runner = _MtpRunner()
    for res_in in (resolved_0, resolved_1):
        round_res = mtp_runner.mtp_round_dispatch(
            {
                p.MTP_INPUT_ACCEPTED_TOKENS: [[5], [6]],
                p.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0], [1]],
                p.MTP_INPUT_DRAFT_KV_LENS: [4, 5],
                p.MTP_INPUT_NUM_TOKENS: 2,
                p.MTP_INPUT_PAIRED_HIDDENS: res_in[p.MTP_INPUT_PAIRED_HIDDENS],
                p.MTP_INPUT_SKIP_WIRE_HIDDENS: True,
            }
        )
        mat = round_res.round_future.materialize()
        assert mat["wire_hiddens_skipped"] is True
        assert mat["draft_tokens"] == [[101, 102], [103, 104]]
    np.testing.assert_allclose(seen_paired[0], step_aux[0])
    np.testing.assert_allclose(seen_paired[1], step_aux[1])

    # Fetch FIFO: wire hidden skipped, zero host_sync_count, exact sampled_tokens per step.
    ack0 = chain.fetch(h0, timeout_s=5.0)
    ack1 = chain.fetch(h1, timeout_s=5.0)
    assert ack0["ready"] is True and ack0[p.WIRE_HIDDEN_SKIPPED_KEY] is True and "hidden_states" not in ack0
    assert ack1["ready"] is True and ack1[p.WIRE_HIDDEN_SKIPPED_KEY] is True and "hidden_states" not in ack1
    assert chain.stats()["host_sync_count"] == 0
    got_toks_0 = np.frombuffer(ack0[p.OUTPUT_SAMPLED_TOKENS][0], dtype=np.int32).tolist()
    got_toks_1 = np.frombuffer(ack1[p.OUTPUT_SAMPLED_TOKENS][0], dtype=np.int32).tolist()
    assert got_toks_0 == [11, 22]
    assert got_toks_1 == [33, 44]


def test_sampling_sharding_key_reuses_hash_equal_named_sharding() -> None:
    """Verify _sharding_key uses value equality for hashable NamedSharding so distinct instances share 1 compile."""
    from _test_helpers import require_jax

    jax, _, devs = require_jax(1)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs[:1], dtype=object), ("b",))
    sh1, sh2 = NamedSharding(mesh, P()), NamedSharding(mesh, P())
    assert sh1 is not sh2 and sampling._sharding_key(sh1) == sampling._sharding_key(sh2)
    sampling.reset_sampling_compile_cache()
    lm = jax.device_put(np.ones((8, 4), dtype=np.float32), sh1)
    x = jax.device_put(np.ones((1, 4), dtype=np.float32), sh1)
    sampling.compiled_greedy_sample_chunked(x, lm, buckets=(1,), out_sharding=sh1)
    c0 = len(sampling._COMPILED_CACHE)
    sampling.compiled_greedy_sample_chunked(x, lm, buckets=(1,), out_sharding=sh2)
    assert len(sampling._COMPILED_CACHE) == c0

    sh_p1, sh_p2 = NamedSharding(mesh, P("b", None)), NamedSharding(mesh, P("b", None))
    sh_s1, sh_s2 = jax.sharding.SingleDeviceSharding(devs[0]), jax.sharding.SingleDeviceSharding(devs[0])
    assert sampling._sharding_key(sh_p1) == sampling._sharding_key(sh_p2) != sampling._sharding_key(sh1)
    assert sampling._sharding_key(sh_s1) == sampling._sharding_key(sh_s2) != sampling._sharding_key(sh1)
    sampling.compiled_sample_tokens(x, lm, temperature=0.0, buckets=(1,), out_sharding=sh_s1)
    c1 = len(sampling._COMPILED_CACHE)
    sampling.compiled_sample_tokens(x, lm, temperature=0.0, buckets=(1,), out_sharding=sh_s2)
    assert len(sampling._COMPILED_CACHE) == c1
    sampling.compiled_lm_head_logits(x, lm, buckets=(1,), out_sharding=sh_s1)
    c2 = len(sampling._COMPILED_CACHE)
    sampling.compiled_lm_head_logits(x, lm, buckets=(1,), out_sharding=sh_s2)
    assert len(sampling._COMPILED_CACHE) == c2


@pytest.mark.parametrize(
    "case_name,extra_in,exp_key,exp_shape,exp_skip_wire,exp_aux_wire",
    [
        ("prefill_logits_skip", {p.INPUT_MODE: p.MODE_PREFILL, p.INPUT_RETURN_SAMPLED_TOKENS: False, p.INPUT_SKIP_WIRE_HIDDEN: True, p.INPUT_CACHE_DEVICE_HIDDEN: True, p.INPUT_CAPTURE_AUX_HIDDEN: True}, p.OUTPUT_LOGITS, [2, 3], True, False),
        ("prefill_sampled_last_only", {p.INPUT_MODE: p.MODE_PREFILL, p.INPUT_RETURN_SAMPLED_TOKENS: True, p.INPUT_LAST_TOKEN_ONLY: True, p.INPUT_SKIP_WIRE_HIDDEN: True}, p.OUTPUT_SAMPLED_TOKENS, [2], True, False),
        ("prefill_need_all_logits", {p.INPUT_MODE: p.MODE_PREFILL, p.INPUT_NEED_ALL_LOGITS: True, p.INPUT_CAPTURE_AUX_HIDDEN: True}, p.OUTPUT_LOGITS, [4, 3], False, True),
        ("prefill_target_verify", {p.INPUT_MODE: p.MODE_PREFILL, p.INPUT_IS_TARGET_VERIFY: True, p.INPUT_RETURN_SAMPLED_TOKENS: True, p.INPUT_SKIP_WIRE_HIDDEN: True, p.INPUT_CACHE_DEVICE_HIDDEN: True, p.INPUT_CAPTURE_AUX_HIDDEN: True}, p.OUTPUT_SAMPLED_TOKENS, [4], True, False),
        ("decode_sampled_skip", {p.INPUT_MODE: p.MODE_DECODE, p.INPUT_RETURN_SAMPLED_TOKENS: True, p.INPUT_SKIP_WIRE_HIDDEN: True, p.INPUT_CACHE_DEVICE_HIDDEN: True, p.INPUT_CAPTURE_AUX_HIDDEN: True}, p.OUTPUT_SAMPLED_TOKENS, [2], True, False),
    ],
)
def test_glm53_runner_trackb_sampled_output_and_probe(case_name, extra_in, exp_key, exp_shape, exp_skip_wire, exp_aux_wire):
    from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg, runner as g53_runner

    del case_name
    R = g53_runner.Glm53Runner
    assert R.supports_kv_wire and R.supports_concurrent_kv_io and R.supports_device_lm_head and R.supports_device_sampling and R.supports_copy_blocks and R.accepts_kv_tag
    r = g53_runner.Glm53Runner({"async_max_in_flight": 2, "mtp_enabled": True, "mtp_gen_num_per_cycle": 3})
    r._init_async_runner({"async_max_in_flight": 2}, chain_name="test_g53", capacity=8, row_width=4)
    assert r.token_substitutor is not None and r.token_substitutor.layout.row_width == 4
    r._weights_ready, r.is_last_stage = True, True
    r.num_blocks = {g53_cfg.TAG_MLA_KV: 8, g53_cfg.TAG_INDEXER_KV: 8}
    r.geometry = g53_cfg.Glm53Geometry(num_layers=1, hidden=4, vocab=3, kv_lora=4, rope=2, n_heads=1, topk=1, n_experts=1, moe_inter=4)
    lm_w = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]], dtype=np.float32)
    jw, probe_val = SimpleNamespace(lm_head=lm_w), {"ok": True}
    h_pre = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    h_dec = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    seen_fmap_updates = []
    r.update_future_map_greedy = lambda h, lm, inp, n_seq, **kw: seen_fmap_updates.append((int(n_seq), kw.get("next_token_ids")))

    class _FakePlan:
        pd_role, prefill_token_buckets, decode_buckets, q_chunk, max_prefill_seqs, is_spmd, pp_size, dp_size = "none", (4, 8), (2, 4), 8, 4, False, 1, 1
        def bucket_decode_shape(self, n_s, pps): return (4, 4, max(1, pps))
        def bucket_prefill_shape(self, tot, n_s, pps): return (4, 4, max(1, pps))
        def decode_verify_token_bucket(self, n_t, allow_raise=True): return 4
        def summary(self): return {"tp_size": 1, "pp_size": 1, "dp_size": 1, "cp_size": 1, "is_spmd": False}

    class _FakeTrunk:
        plan, _jw_by_phase, _meshes, _kv_phase = _FakePlan(), {"prefill": jw, "decode": jw}, SimpleNamespace(for_phase=lambda _ph: None), "decode"
        def state(self): return {}
        def forward_device(self, tok_ids, pos, step, *, mode="prefill", capture_aux_hidden=False, last_token_indices=None, **_kw):
            del tok_ids, pos, step
            h_out = h_dec if mode == p.MODE_DECODE else (np.concatenate([h_pre[np.asarray(last_token_indices)], np.zeros((2, 4), np.float32)], axis=0) if last_token_indices is not None else h_pre)
            return h_out, (np.ones((int(h_out.shape[0]), 4), dtype=np.float32) if capture_aux_hidden else None), None, np.asarray(probe_val["ok"], dtype=np.bool_)

    r._jax_trunk = _FakeTrunk()
    is_dec = extra_in[p.INPUT_MODE] == p.MODE_DECODE
    inp = {p.INPUT_TOKEN_IDS: ([1, 2] if is_dec else [1, 2, 3, 4]), p.INPUT_SEQ_LENS: ([5, 6] if is_dec else [0, 0]), p.INPUT_Q_LENS: ([1, 1] if is_dec else [2, 2]), p.INPUT_CU_SEQLENS: ([0, 1, 2] if is_dec else [0, 2, 4]), p.INPUT_BLOCK_TABLES: [[0], [1]], p.INPUT_COMPUTE_LM_HEAD: True, **extra_in}
    fut, meta = r.forward_dispatch(inp)
    assert (fut.aux_wire(int(meta.total_tokens)) is not None) is exp_aux_wire
    mat = r.forward_materialize(fut, meta)
    assert mat[exp_key][2] == exp_shape and (p.WIRE_HIDDEN_SKIPPED_KEY in mat) is exp_skip_wire and ("hidden_states" not in mat) is exp_skip_wire
    if is_dec: assert seen_fmap_updates and seen_fmap_updates[0][0] == 2 and seen_fmap_updates[0][1].tolist() == [1, 2]
    assert r.state()["supports_device_lm_head"] is True and r.state()["supports_device_sampling"] is True
    probe_val["ok"] = False
    with pytest.raises(ValueError): r.forward_materialize(*r.forward_dispatch(inp))


def test_glm53_bug16_kv_phase_dp_map_lock_compile_cache_and_propose_slice():
    import threading
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg, exec_spmd as g53_exec, mtp_draft as g53_mtp, runner as g53_runner
    from rtp_llm.tpu.worker.runtime import compile_cache, layer_compile

    r = g53_runner.Glm53Runner({})
    inv_calls = []
    r._spmd_kv_invalidate = lambda: inv_calls.append(1)
    r._jax_trunk = SimpleNamespace(_kv_phase="decode", plan=SimpleNamespace(primary_phase="decode"))
    r._after_kv_write([1, 2], [0], register_used=True)
    assert inv_calls == []
    r._jax_trunk._kv_phase = "prefill"
    r._after_kv_write([1], [0], register_used=False)
    assert inv_calls == [1]
    assert r.free_blocks([1]) == {"freed_blocks": 1}

    assert type(r._kv_pool_lock) is type(threading.RLock())
    r._compile_cache = compile_cache.CompileCacheManager(model_dir="/tmp/m", buckets=(1,), pages_per_seq=1, num_layers=1, enabled=False)
    ctrl_ex = layer_compile.CompiledLayerExecutor(jax=jax, compile_cache_mgr=r._compile_cache, label="test_cc")
    assert ctrl_ex.compile_cache is r._compile_cache

    mesh = Mesh(np.array(jax.devices()[:1]), ("dp",))
    rep = NamedSharding(mesh, P())
    prop = g53_mtp.Glm53MtpProposer.__new__(g53_mtp.Glm53MtpProposer)
    prop._runner = SimpleNamespace(page_size=1024)
    prop.pool = None
    prop.draft_ctrl = SimpleNamespace(
        _guard_armed=False, _guard_ctx=lambda *_a, **_k: None, _last_guard_report=None,
        _meshes=SimpleNamespace(for_phase=lambda _ph: mesh), _layer_exec=layer_compile.CompiledLayerExecutor(jax=jax, label="test_mtp_slice"),
        propose_steps=lambda *_a, **_k: (jax.device_put(np.array([[21, 22], [31, 32], [0, 0], [0, 0]], np.int32), rep), None, None),
    )
    prop._commit_device = lambda acc, *_a: (jax.device_put(np.zeros((4, 4), np.float32), rep), jax.device_put(np.array([11, 12, 0, 0], np.int32), rep), jax.device_put(np.zeros((4, 4), np.float32), rep), None, [0, 1], [1])
    res_1, fd_1, _, _ = prop.commit_and_propose_device([[5]], np.zeros((1, 4), np.float32), [[0]], [4], 3)
    assert tuple(int(d) for d in res_1.draft_ids_device.shape) == (4, 3) and tuple(int(d) for d in fd_1.shape) == (4,)

    mw = g53_runner.Glm53Runner({"async_max_in_flight": 2, "mtp_enabled": True, "mtp_gen_num_per_cycle": 2})
    mw._init_async_runner({"async_max_in_flight": 2}, chain_name="test_mw", capacity=8, row_width=3)
    mw._mtp_proposer = prop
    mw._mtp_round_future_map_sharding = lambda: rep
    rr = mw.mtp_round_dispatch({p.MTP_INPUT_ACCEPTED_TOKENS: [[5]], p.MTP_INPUT_PAIRED_HIDDENS: (np.zeros((1, 4), np.uint16).tobytes(), "bfloat16", [1, 4]), p.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]], p.MTP_INPUT_DRAFT_KV_LENS: [4], p.MTP_INPUT_NUM_TOKENS: 3, p.MTP_INPUT_REQUEST_SLOTS: [2], p.MTP_INPUT_SKIP_WIRE_HIDDENS: True})
    assert rr.round_future.materialize()["draft_tokens"] == [[11, 21, 22]]
    fmap_np = np.asarray(jax.device_get(mw._future_token_ids_map))
    assert fmap_np[1 + 2 * 3 : 1 + 3 * 3].tolist() == [11, 21, 22]
    assert "run_dp_kv_migration" not in dir(g53_exec) and g53_cfg.TAG_MLA_KV == "mla_kv"


@pytest.mark.parametrize("acc_lens,verify_width,exp_rows", [([1], 4, [0]), ([1, 3], 4, [0, 4, 5, 6])])
def test_device_paired_hiddens_partial_reject_row_selection(acc_lens, verify_width, exp_rows):
    from rtp_llm.tpu.worker.modules.speculative.mtp import DevicePairedHiddens, flatten_paired_hiddens
    from rtp_llm.tpu.worker.runtime.async_spec_pipeline import DeviceSpecStateCache

    cache = DeviceSpecStateCache(max_entries=4)
    aux = np.arange(len(acc_lens) * verify_width * 4, dtype=np.float32).reshape(len(acc_lens) * verify_width, 4)
    hdl = cache.put(1, aux=aux, meta=async_chain.make_forward_meta(len(acc_lens) * verify_width, len(acc_lens) * verify_width, 4))
    resolved = cache.resolve_spec_inputs({p.MTP_INPUT_PAIRED_HIDDENS_HANDLE: hdl, p.MTP_INPUT_PAIRED_HIDDEN_ROWS: exp_rows})
    ph = resolved[p.MTP_INPUT_PAIRED_HIDDENS]
    assert type(ph) is DevicePairedHiddens and ph.rows == exp_rows
    flat = flatten_paired_hiddens(ph)
    assert flat.shape == (sum(acc_lens), 4)
    np.testing.assert_array_equal(flat, aux[np.asarray(exp_rows, dtype=np.int64)])


def test_fix_b_bucketed_gather_future_host_slice_and_prewarm_kv() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import pd_wire, runner_base
    from rtp_llm.tpu.worker.server import RunnerBase, WorkerServer

    x = jnp.arange(15 * 4, dtype=jnp.float32).reshape(15, 4)
    idx = np.arange(15, dtype=np.int32)
    gathered, valid_n = sampling.compiled_gather_rows_bucketed(x, idx, return_count=True)
    assert valid_n == 15 and int(gathered.shape[0]) == 16
    assert np.allclose(np.asarray(jax.device_get(gathered))[:15], np.arange(60, dtype=np.float32).reshape(15, 4))
    w = jnp.eye(6, 4, dtype=jnp.float32)
    fut, sampled_dev = runner_base.build_sampled_step_output(jnp.ones((30, 4), dtype=jnp.float32), None, {p.INPUT_RETURN_SAMPLED_TOKENS: True, p.INPUT_CACHE_DEVICE_HIDDEN: True}, w, n_seq=15, total_toks=30, cu_q=list(range(0, 31, 2)), mode=p.MODE_PREFILL)
    assert sampled_dev is not None and int(sampled_dev.shape[0]) == 16
    res = runner_base.TpuModelRunnerBase({}).forward_materialize(fut, async_chain.make_forward_meta(15, 30, 4, skip_wire_hidden=True))
    assert res[p.OUTPUT_SAMPLED_TOKENS][2] == [15]
    arr = jnp.arange(20 * 4 * 8, dtype=jnp.uint8).reshape(20, 4, 8)
    pd_wire.prewarm_kv_gather([arr], caps=(1, 2, 4))
    got = np.asarray(jax.device_get(pd_wire._gather_arr_raw(arr, jnp.array([2, 5, 7], jnp.int32), jax, jnp)))
    assert got.shape == (3, 4, 8) and np.array_equal(got[1], np.asarray(arr)[5])
    r = RunnerBase({"async_max_in_flight": 4})
    r.async_chain = async_chain.AsyncForwardChain(lambda _in: (None, None, async_chain.make_forward_meta(1, 1, 4)), max_in_flight=4)
    srv = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda _c: r)
    srv._runner, srv._max_combined_in_flight = r, 5
    st = srv._m_async_stats({})
    assert "max_observed_in_flight" in st["stats"] and st["stats"]["combined_max_in_flight"] == 5


def test_section_b_sync_debug_init_and_batched_sampled_futures(caplog):
    import logging
    from unittest.mock import patch
    import jax
    import jax.numpy as jnp

    class _DummyRunner(runner_base.GenericAsyncRunnerMixin):
        def _dispatch_step(self, inputs):
            del inputs
            return np.zeros((1, 4), dtype=np.float32), None, async_chain.make_forward_meta(1, 1, 4, mode="prefill")

    # 1. Default sync_debug=False honors async_max_in_flight=2 and enables token_substitutor.
    r_async = _DummyRunner()
    r_async._init_async_runner({"async_max_in_flight": 2, "async_token_subst": True})
    assert r_async._sync_debug is False
    assert r_async.async_chain is not None and r_async.async_chain.max_in_flight == 2
    assert r_async.token_substitutor is not None and r_async.token_substitutor.enabled is True

    # 2. sync_debug=True forces max_in_flight=1, async_token_subst=False, skip_wire_hidden=False, logs [TPU-SYNC-DEBUG].
    r_dbg = _DummyRunner()
    with caplog.at_level(logging.WARNING):
        r_dbg._init_async_runner({p.CFG_SYNC_DEBUG: True, "async_max_in_flight": 4, "async_token_subst": True})
    assert r_dbg._sync_debug is True
    assert r_dbg.async_chain is not None and r_dbg.async_chain.max_in_flight == 1
    assert r_dbg.token_substitutor is not None and r_dbg.token_substitutor.enabled is False
    assert any(p.SYNC_DEBUG_LOG_PREFIX in rec.message for rec in caplog.records)
    h = r_dbg.async_chain.submit({p.INPUT_TOKEN_IDS: [1], p.INPUT_MODE: p.MODE_DECODE, p.INPUT_SKIP_WIRE_HIDDEN: True})
    ack = r_dbg.async_chain.fetch(h, timeout_s=5.0)
    assert p.WIRE_HIDDEN_SKIPPED_KEY not in ack and "hidden_states" in ack

    # 3. SampledOutputFuture batches JaxArrayFuture extras via a single async_d2h_get call.
    h_dev = jax.device_put(jnp.zeros((1, 4), dtype=jnp.bfloat16))
    lg_dev = jax.device_put(jnp.array([[0.2, 0.8]], dtype=jnp.float32))
    tok_dev = jax.device_put(jnp.array([1], dtype=jnp.int32))
    prb_dev = jax.device_put(jnp.array([0.8], dtype=jnp.float32))
    d2h_calls = []
    orig_d2h = runner_base.async_d2h_get

    def _spy_d2h(tensors):
        d2h_calls.append(len(tensors) if type(tensors) in (list, tuple) else 1)
        return orig_d2h(tensors)

    with patch.object(runner_base, "async_d2h_get", side_effect=_spy_d2h):
        fut = runner_base.SampledOutputFuture(h_dev, logits=lg_dev, sampled_tokens=tok_dev, sampled_probs=prb_dev)
        fut.block_until_ready()
        extras = fut.extra_keys()
    assert d2h_calls == [3]
    assert p.OUTPUT_LOGITS in extras and p.OUTPUT_SAMPLED_TOKENS in extras and p.OUTPUT_SAMPLED_PROBS in extras
