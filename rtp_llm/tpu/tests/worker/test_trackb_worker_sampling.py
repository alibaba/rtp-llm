# -*- coding: utf-8 -*-
"""Worker CPU unit tests for Track B Option 1 device lm_head, SampledOutputFuture, and Qwen38 step outputs."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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

    r = q38_runner.Qwen38Runner({})
    r._plan_ready = True
    r.kv_page_tokens, r.kv_num_blocks, r.state_slots, r.ple_conv_slots = 16, 4, 4, 4
    r.qwen38_config = SimpleNamespace(hidden_size=4, hc_dim=8, ple_layers=(), ngram_size=1, eos_token_id=0, tie_word_embeddings=False)
    r._prefill_spmd = _FakePrefillSpmd()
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

        r.forward_dispatch({**base_in, p.INPUT_IS_TARGET_VERIFY: True})
        assert seen_calls[3]["last_only_sample"] is False
        assert seen_calls[3]["return_device"] is True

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
