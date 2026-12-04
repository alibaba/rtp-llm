# -*- coding: utf-8 -*-
"""Critical AsyncForwardConsumer pipelining, reset-policy, and v1/decode-guard tests."""

from __future__ import annotations

import contextlib
import io
import logging
import os
from typing import Any, Dict, Tuple

import pytest

from _ast_util import load_proxy_class
from _fakes import (
    FakePdBridge,
    FakeWorkerClient,
    decode_payload as _DEC,
    fetch_ack as _fetch_ack,
    make_proxy_stub,
    patch_engine_cfg,
    rpc_methods as _methods,
    submit_ack as _submit_ack,
    v2_handlers as _v2_handlers,
)
from rtp_llm.tpu.engine.config.tpu_config import TPUConfig, get_active_tpu_config, set_active_tpu_config
from rtp_llm.tpu.engine.proxy.async_forward import (
    CFG_ASYNC_FORWARD,
    CFG_ASYNC_PIPELINE_DEPTH,
    MODE_V1,
    AsyncForwardConsumer,
    AsyncStepStats,
    is_decode_payload,
    resolve_pipeline_depth,
)
from rtp_llm.tpu.engine.proxy.parallel import resolve_proxy_transport
from rtp_llm.tpu.protocol import (
    CFG_SYNC_DEBUG,
    DEVICE_HIDDEN_HANDLE_KEY,
    METHOD_FORWARD,
    METHOD_FORWARD_FETCH,
    METHOD_FORWARD_RESET,
    METHOD_FORWARD_SUBMIT,
    METHOD_HEALTH,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
    SYNC_DEBUG_LOG_PREFIX,
    WIRE_HIDDEN_SKIPPED_KEY,
    WorkerError,
    WorkerRemoteError,
    WorkerRequestError,
)

_PROXY_CLASS = load_proxy_class()


def _cap_fwd(proxy: Any, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = proxy._client_forward(payload)
    return res, buf.getvalue()


def test_pipelined_depth2_overlap_and_dspark_async_routing() -> None:
    assert resolve_pipeline_depth({}) == 2 and resolve_pipeline_depth({CFG_ASYNC_PIPELINE_DEPTH: "3"}) == 3
    for bad in ("0", "99"):
        with pytest.raises(ValueError):
            resolve_pipeline_depth({CFG_ASYNC_PIPELINE_DEPTH: bad})

    for phase in ("propose", "commit"):
        assert is_decode_payload({"dspark_phase": phase, "mode": MODE_PREFILL, "token_ids": [1, 2]}) is True
        assert is_decode_payload({"dspark_phase": phase, "mode": MODE_DECODE, "token_ids": [1]}) is True
        c_off = FakeWorkerClient({METHOD_FORWARD: lambda _p: {"hidden_states": (b"\x00\x01", "bfloat16", [1, 1])}})
        with pytest.raises(WorkerRequestError, match="async-only"):
            AsyncForwardConsumer(lambda: c_off, cfg={CFG_ASYNC_FORWARD: "0"}).forward({"dspark_phase": phase, "mode": MODE_PREFILL, "token_ids": [1]})

    c = FakeWorkerClient(max_in_flight=3, device_handles=True)
    cons = AsyncForwardConsumer(lambda: c, cfg={CFG_ASYNC_FORWARD: "1", CFG_ASYNC_PIPELINE_DEPTH: "2"})
    ack0, ack1 = cons.submit_async(_DEC()), cons.submit_async(_DEC())
    assert ack0.handle == 1 and ack1.handle == 2 and ack0.device_hidden_handle == 1 and ack1.device_hidden_handle == 2
    assert cons.in_flight_depth == 2 and cons.in_flight_handles == [1, 2] and c.max_observed == 2
    assert _methods(c) == [METHOD_HEALTH, METHOD_FORWARD_SUBMIT, METHOD_FORWARD_SUBMIT]
    with pytest.raises(WorkerError, match="out-of-order"):
        cons.fetch_async(2)

    r0 = cons.fetch_async(1)
    assert r0["hidden_states"][0][:2] == bytes([1, 0x3F]) and r0[DEVICE_HIDDEN_HANDLE_KEY] == 1 and cons.in_flight_depth == 1
    ack2 = cons.submit_async({**_DEC(), "dspark_phase": "commit", "skip_wire_hidden": True})
    assert ack2.handle == 3 and cons.in_flight_depth == 2
    drained = cons.drain()
    assert len(drained) == 2 and drained[0]["hidden_states"][0][:2] == bytes([2, 0x3F]) and drained[1][WIRE_HIDDEN_SKIPPED_KEY] is True and "hidden_states" not in drained[1]
    st = cons.status()
    last_stats = cons.last_step_stats()
    assert st["max_in_flight_observed"] == 2 and st["pipelined_steps"] >= 2 and st["in_flight_depth"] == 0
    assert type(last_stats) is AsyncStepStats and st["last_step"] == last_stats.to_dict()

    c2 = FakeWorkerClient(max_in_flight=2, device_handles=True)
    cons2 = AsyncForwardConsumer(lambda: c2, cfg={CFG_ASYNC_FORWARD: "1", CFG_ASYNC_PIPELINE_DEPTH: "2"})
    collected = []
    for _ in range(4):
        _ack, prev = cons2.submit_and_collect_prev(_DEC())
        if prev is not None:
            collected.append(prev)
    collected.extend(cons2.drain())
    assert len(collected) == 4 and c2.max_observed == 2 and cons2.status()["pipelined_steps"] == 3


@pytest.mark.parametrize(
    "fetch_fn,exc_cls,match,expect_reset,reset_raises",
    [
        (lambda _p: (_ for _ in ()).throw(WorkerRemoteError("forward_fetch failed on worker: ChainTimeoutError: timeout")), WorkerError, "ChainTimeoutError", True, False),
        (lambda _p: (_ for _ in ()).throw(WorkerError("transport failure on 'forward_fetch': timeout")), WorkerError, "transport failure", True, False),
        (lambda _p: {"ready": False, "handle": 1, "in_flight": 1, "unconfirmed": 1}, WorkerError, "ready=False", True, False),
        (lambda _p: (_ for _ in ()).throw(WorkerRemoteError("forward_fetch failed on worker: ChainTimeoutError: timeout")), WorkerError, "ChainTimeoutError", True, True),
        (lambda _p: (_ for _ in ()).throw(WorkerRemoteError("forward_fetch failed on worker: ChainExecutionError: poisoned")), WorkerRemoteError, "ChainExecutionError", False, False),
    ],
)
def test_fetch_failure_reset_policy(fetch_fn, exc_cls, match, expect_reset, reset_raises) -> None:
    def _reset(_p):
        if not expect_reset:
            pytest.fail("poison must not auto-reset")
        if reset_raises:
            raise WorkerError("transport failure on 'forward_reset'")
        return {"dropped": [1], "stats_before": {}, "poisoned_before": False}

    client = FakeWorkerClient(_v2_handlers(**{METHOD_FORWARD_FETCH: fetch_fn, METHOD_FORWARD_RESET: _reset}))
    cons = AsyncForwardConsumer(lambda: client, cfg={CFG_ASYNC_FORWARD: "1"})
    with pytest.raises(exc_cls, match=match):
        cons.forward(_DEC())
    assert (METHOD_FORWARD_RESET in _methods(client)) is expect_reset
    if expect_reset and not reset_raises:
        client.handlers[METHOD_FORWARD_SUBMIT] = lambda _p: _submit_ack(2)
        client.handlers[METHOD_FORWARD_FETCH] = lambda _p: _fetch_ack(2)
        assert cons.forward(_DEC())["hidden_states"][2] == [1, 2560]


def test_proxy_async_consumer_v1_fallback_and_decode_guard(caplog) -> None:
    assert not any("sync_debug" in k.lower() for k in os.environ)
    c_err = FakeWorkerClient({METHOD_HEALTH: lambda _p: (_ for _ in ()).throw(WorkerError("transport failure on 'health': down"))})
    with pytest.raises(WorkerError, match="transport failure"):
        AsyncForwardConsumer(lambda: c_err, cfg={CFG_ASYNC_FORWARD: "1"}).forward(_DEC())

    # 1. Default sync_debug=False: v1 fallback is forbidden across ALL phases (prefill, decode, mixed).
    with patch_engine_cfg({CFG_ASYNC_FORWARD: "1"}):
        client = FakeWorkerClient(
            {
                METHOD_HEALTH: lambda _p: {"pid": 1, "protocol_version": 1},
                METHOD_FORWARD: lambda _p: {"hidden_states": (b"\x05", "bfloat16", [1, 1])},
            }
        )
        proxy = make_proxy_stub(_PROXY_CLASS, client=client, bridge=FakePdBridge(False))
        for pl in (
            {"token_ids": [1, 2], "mode": MODE_PREFILL},
            _DEC(),
            {"token_ids": [1, 2], "mode": MODE_MIXED},
        ):
            with pytest.raises(WorkerError, match="full-async mode forbids synchronous v1 fallback"):
                proxy._client_forward(pl)
        assert _methods(client) == [METHOD_HEALTH] and proxy._async_forward.mode == MODE_V1

        # Native PD bridge without async support must ALSO reject silent v1_bridge downgrade by default.
        proxy_bridge = make_proxy_stub(_PROXY_CLASS, client=client, bridge=FakePdBridge(True))
        with pytest.raises(WorkerError, match="forbids silent v1_bridge fallback"):
            resolve_proxy_transport(
                proxy_bridge,
                async_gate=True,
                transport_v1_direct="v1_direct",
                transport_v1_bridge="v1_bridge",
                transport_async_consumer="async_consumer",
                sync_debug=False,
            )

    # 2. Opt-in sync_debug=True via typed TPUConfig (0 env vars): logs [TPU-SYNC-DEBUG], forces window=1, allows v1 across all phases.
    from unittest.mock import patch as _patch
    from rtp_llm.tpu.engine.config.tpu_config import reset_active_tpu_config

    prev_cfg = get_active_tpu_config()
    dbg_cfg = TPUConfig()
    dbg_cfg.engine_config[CFG_SYNC_DEBUG] = True
    with _patch.dict(os.environ, clear=False):
        set_active_tpu_config(dbg_cfg)
        try:
            assert not any("sync_debug" in k.lower() for k in os.environ)
            with caplog.at_level(logging.WARNING), patch_engine_cfg({CFG_ASYNC_FORWARD: "1"}):
                c_dbg = FakeWorkerClient(
                    {
                        METHOD_HEALTH: lambda _p: {"pid": 1, "protocol_version": 1},
                        METHOD_FORWARD: lambda _p: {"hidden_states": (b"\x05", "bfloat16", [1, 1])},
                    }
                )
                cons_dbg = AsyncForwardConsumer(lambda: c_dbg, cfg={CFG_ASYNC_FORWARD: "1"})
                assert cons_dbg.pipeline_depth == 1
                assert any(SYNC_DEBUG_LOG_PREFIX in rec.message for rec in caplog.records)
                for pl in (
                    {"token_ids": [1, 2], "mode": MODE_PREFILL},
                    _DEC(),
                    {"token_ids": [1, 2], "mode": MODE_MIXED},
                ):
                    assert cons_dbg.forward(pl) == {"hidden_states": (b"\x05", "bfloat16", [1, 1])}
                assert cons_dbg.mode == MODE_V1

                proxy_bridge_dbg = make_proxy_stub(_PROXY_CLASS, client=c_dbg, bridge=FakePdBridge(True))
                tr, warn = resolve_proxy_transport(
                    proxy_bridge_dbg,
                    async_gate=True,
                    transport_v1_direct="v1_direct",
                    transport_v1_bridge="v1_bridge",
                    transport_async_consumer="async_consumer",
                    sync_debug=True,
                )
                assert tr == "v1_bridge" and warn is not None and SYNC_DEBUG_LOG_PREFIX in warn
        finally:
            reset_active_tpu_config()
            if prev_cfg.engine_config or prev_cfg.worker_init_config:
                set_active_tpu_config(prev_cfg)

    # 3. Explicit async_forward=False unit-test compat preserved (prefill allowed, decode rejected).
    c_off = FakeWorkerClient({METHOD_FORWARD: lambda _p: {"hidden_states": (b"\x07", "bfloat16", [1, 1])}})
    cons_off = AsyncForwardConsumer(lambda: c_off, cfg={CFG_ASYNC_FORWARD: "0"})
    assert cons_off.forward({"token_ids": [1], "mode": MODE_PREFILL}) == {"hidden_states": (b"\x07", "bfloat16", [1, 1])}
    with pytest.raises(WorkerRequestError, match="async-only"):
        cons_off.forward(_DEC())


def test_full_async_chunked_prefill_mixed_pipeline_and_sync_debug_gate(caplog):
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import torch
    from _ast_util import load_registry_namespace, load_torch_proxy_class
    from _fakes import FakeOutputs, FakeParallelismConfig, make_py_inputs
    from rtp_llm.tpu import protocol as p
    from rtp_llm.tpu.engine.config.tpu_config import reset_active_tpu_config

    assert not any("sync_debug" in k.lower() for k in os.environ)

    class _FakeOutputs(FakeOutputs):
        def __init__(self, hidden_states, mtp_target_hidden_states=None):
            super().__init__(hidden_states, mtp_target_hidden_states)
            self.logits = None
            self.sampled_tokens = None
            self.sampled_probs = None

    proxy_cls = load_torch_proxy_class(AsyncForwardConsumer=AsyncForwardConsumer, PyModelOutputs=_FakeOutputs)
    draft_cls = load_registry_namespace(TpuProxyModel=proxy_cls, PyModelOutputs=_FakeOutputs)["TpuMtpDraftProxyBase"]
    cfg = SimpleNamespace(
        max_seq_len=128,
        vocab_size=32,
        hidden_size=4,
        attn_config=SimpleNamespace(tokens_per_block=16, kernel_tokens_per_block=16, head_num=1, kv_head_num=1, size_per_head=4),
        hybrid_attention_config=SimpleNamespace(hybrid_attention_types=[]),
    )
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)

    def _wire_fn(inp):
        n = sum(inp[p.INPUT_Q_LENS])
        return {"hidden_states": (np.ascontiguousarray(np.ones((n, 4), dtype=np.uint16)).tobytes(), "bfloat16", [n, 4])}

    c_chunk = FakeWorkerClient(respond_fn=_wire_fn, max_in_flight=4)
    p_chunk = make_proxy_stub(
        proxy_cls,
        client=c_chunk,
        async_forward=AsyncForwardConsumer(lambda: c_chunk, cfg={"async_forward": "1"}),
        page_size=4,
    )
    p_chunk._max_prefill_tokens = 4
    p_chunk.sync_debug = False
    attn_10 = SimpleNamespace(
        is_prefill=True, is_target_verify=False,
        input_lengths=torch.tensor([10], dtype=torch.int32),
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    out_10 = p_chunk.forward(make_py_inputs(torch.arange(10, dtype=torch.int32), attn_10))
    assert out_10.hidden_states.shape == (10, 4)
    assert c_chunk.max_observed >= 2
    assert p_chunk._async_forward.status()["pipelined_steps"] >= 1

    c_mix = FakeWorkerClient(respond_fn=_wire_fn, max_in_flight=4)
    p_mix = make_proxy_stub(
        proxy_cls,
        client=c_mix,
        async_forward=AsyncForwardConsumer(lambda: c_mix, cfg={"async_forward": "1"}),
        page_size=4,
    )
    p_mix._max_prefill_tokens = 4
    p_mix.sync_debug = False
    attn_mix = SimpleNamespace(
        is_prefill=False, is_target_verify=False,
        input_lengths=torch.tensor([1, 6], dtype=torch.int32),
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.tensor([3], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    out_mix = p_mix.forward(make_py_inputs(torch.arange(7, dtype=torch.int32), attn_mix))
    assert out_mix.hidden_states.shape == (7, 4)
    assert c_mix.max_observed >= 2

    draft_async = draft_cls(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2)
    c_draft = FakeWorkerClient(max_in_flight=4)
    draft_async._native_pd_bridge = None
    draft_async._client = c_draft
    draft_async.sync_debug = False
    hdl, rctx = draft_async.mtp_round_submit_batch(
        torch.tensor([[5, 6]], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        torch.ones((2, 4), dtype=torch.bfloat16),
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        3,
    )
    sub_in = c_draft.method_inputs(p.METHOD_MTP_ROUND_SUBMIT)[0]
    assert sub_in[p.MTP_INPUT_DEFER_ROUND_IDS] is True and sub_in[p.MTP_INPUT_SKIP_WIRE_HIDDENS] is True
    toks, fb = draft_async.mtp_round_fetch_batch(hdl, rctx)
    assert fb is False and toks.shape == (1, 3)

    draft_async.sync_debug = True
    c_draft_dbg = FakeWorkerClient(max_in_flight=4)
    draft_async._client = c_draft_dbg
    draft_async.mtp_round_submit_batch(
        torch.tensor([[5, 6]], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        torch.ones((2, 4), dtype=torch.bfloat16),
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        3,
    )
    sub_dbg = c_draft_dbg.method_inputs(p.METHOD_MTP_ROUND_SUBMIT)[0]
    assert sub_dbg[p.MTP_INPUT_DEFER_ROUND_IDS] is False and sub_dbg[p.MTP_INPUT_SKIP_WIRE_HIDDENS] is False

    prev_tpu = get_active_tpu_config()
    dbg_tpu = TPUConfig()
    dbg_tpu.engine_config[p.CFG_SYNC_DEBUG] = True
    with patch.dict(os.environ, clear=False):
        set_active_tpu_config(dbg_tpu)
        try:
            with caplog.at_level(logging.WARNING):
                proxy_dbg = proxy_cls(cfg, par1, weight=None, max_generate_batch_size=4)
            assert proxy_dbg.sync_debug is True
            assert any(p.SYNC_DEBUG_LOG_PREFIX in rec.message for rec in caplog.records)
            c_dbg = FakeWorkerClient(respond_fn=_wire_fn, max_in_flight=4)
            proxy_dbg._client = c_dbg
            proxy_dbg._page_size = 4
            proxy_dbg._max_prefill_tokens = 4
            proxy_dbg._async_forward = AsyncForwardConsumer(lambda: c_dbg, cfg={"async_forward": "1"})
            proxy_dbg._forward_transport = proxy_cls.TRANSPORT_ASYNC_CONSUMER
            proxy_dbg.forward(make_py_inputs(torch.arange(10, dtype=torch.int32), attn_10))
            assert c_dbg.max_observed == 1
            assert not any("sync_debug" in k.lower() for k in os.environ)
        finally:
            reset_active_tpu_config()
            if prev_tpu.engine_config or prev_tpu.worker_init_config:
                set_active_tpu_config(prev_tpu)
