# -*- coding: utf-8 -*-
"""Critical AsyncForwardConsumer pipelining, reset-policy, and v1/decode-guard tests."""

from __future__ import annotations

import contextlib
import io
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
from rtp_llm.tpu.engine.proxy.async_forward import (
    CFG_ASYNC_FORWARD,
    CFG_ASYNC_PIPELINE_DEPTH,
    MODE_V1,
    AsyncForwardConsumer,
    AsyncStepStats,
    is_decode_payload,
    resolve_pipeline_depth,
)
from rtp_llm.tpu.protocol import (
    DEVICE_HIDDEN_HANDLE_KEY,
    METHOD_FORWARD,
    METHOD_FORWARD_FETCH,
    METHOD_FORWARD_RESET,
    METHOD_FORWARD_SUBMIT,
    METHOD_HEALTH,
    MODE_DECODE,
    MODE_PREFILL,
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


def test_proxy_async_consumer_v1_fallback_and_decode_guard() -> None:
    c_err = FakeWorkerClient({METHOD_HEALTH: lambda _p: (_ for _ in ()).throw(WorkerError("transport failure on 'health': down"))})
    with pytest.raises(WorkerError, match="transport failure"):
        AsyncForwardConsumer(lambda: c_err, cfg={CFG_ASYNC_FORWARD: "1"}).forward(_DEC())

    with patch_engine_cfg({CFG_ASYNC_FORWARD: "1"}):
        client = FakeWorkerClient(
            {
                METHOD_HEALTH: lambda _p: {"pid": 1, "protocol_version": 1},
                METHOD_FORWARD: lambda _p: {"hidden_states": (b"\x05", "bfloat16", [1, 1])},
            }
        )
        proxy = make_proxy_stub(_PROXY_CLASS, client=client, bridge=FakePdBridge(False))
        assert _cap_fwd(proxy, {"token_ids": [1, 2], "mode": MODE_PREFILL})[0] == {"hidden_states": (b"\x05", "bfloat16", [1, 1])}
        assert _methods(client) == [METHOD_HEALTH, METHOD_FORWARD] and proxy._async_forward.mode == MODE_V1
        with pytest.raises(WorkerError, match="async-only"):
            proxy._client_forward(_DEC())
