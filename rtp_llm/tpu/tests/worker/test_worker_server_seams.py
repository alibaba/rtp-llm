# -*- coding: utf-8 -*-
"""CPU seam & lifecycle tests for WorkerServer: async submit/fetch, fused MTP rounds, DSpARK sync guard, hardening."""

from __future__ import annotations

import errno
import logging
import socket
import sys
import threading
import time
import types
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pytest

from _test_helpers import ServerHandle, free_port, mtp_commit_req, mtp_propose_req, wait_connect, wire_bf16
import test_async_chain as tac

from rtp_llm.tpu import protocol
from rtp_llm.tpu.protocol import WorkerClient
from rtp_llm.tpu.worker import server as worker_server
from rtp_llm.tpu.worker.runtime import async_chain as ad
from rtp_llm.tpu.worker.server import RunnerBase

_MTP_HIDDEN, _MTP_VOCAB = 8, 97


class _FakeAsyncRunner(RunnerBase):
    name = "fake_async_runner"

    def init(self) -> None:
        self.device = tac.SimDeviceQueue(step_delay_s=float(self.config.get("device_delay_s", 0.0)))
        self.mini = tac.MiniRunner(self.device)
        self.async_chain = ad.AsyncForwardChain(
            self.mini.dispatch_fn,
            max_in_flight=int(self.config.get("async_max_in_flight", 1)),
        )

    def state(self) -> Dict[str, Any]:
        return {"async": True}

    def close(self) -> None:
        self.device.close()


class _PlainRunner(RunnerBase):
    name = "plain_runner"

    def init(self) -> None:
        pass

    def state(self) -> Dict[str, Any]:
        return {}


class _MinimalRunner(RunnerBase):
    name = "minimal_runner"

    def init(self) -> None:
        pass

    def state(self) -> Dict[str, Any]:
        return {}


class _FakeMtpRunner(RunnerBase):
    name = "fake_mtp_runner"

    def init(self) -> None:
        self.propose_calls: List[Dict[str, Any]] = []
        self.commit_calls: List[Dict[str, Any]] = []
        self.spec_cache = ad.DeviceSpecStateCache(max_entries=8)
        self.spec_cache.put(77, hidden=np.ones((3, _MTP_HIDDEN), np.float32))

    def state(self) -> Dict[str, Any]:
        return {"mtp": True}

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self.propose_calls.append(dict(inputs))
        seeds = [int(t) for t in inputs[protocol.MTP_INPUT_SEED_TOKENS]]
        p = int(inputs[protocol.MTP_INPUT_NUM_TOKENS])
        return {
            "draft_tokens": [[s] + [(i * 13 + j * 7 + 3) % _MTP_VOCAB for j in range(p - 1)] for i, s in enumerate(seeds)],
            "draft_hiddens": wire_bf16((len(seeds), p - 1, _MTP_HIDDEN)),
            "kv_lens_after": [int(x) + p - 1 for x in inputs[protocol.MTP_INPUT_DRAFT_KV_LENS]],
        }

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self.commit_calls.append(dict(inputs))
        acc = [list(t) for t in inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]]
        return {
            "hiddens": wire_bf16((sum(len(t) for t in acc), _MTP_HIDDEN)),
            "hidden_lens": [len(t) for t in acc],
            "first_proposal": [sum(t) % _MTP_VOCAB for t in acc],
            "last_hidden": wire_bf16((len(acc), _MTP_HIDDEN)),
        }


class _BadMtpRunner(RunnerBase):
    name = "bad_mtp_runner"

    def init(self) -> None:
        pass

    def state(self) -> Dict[str, Any]:
        return {}

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        del inputs
        return {"draft_tokens": "nope"}

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        del inputs
        return {
            "hiddens": wire_bf16((3, _MTP_HIDDEN)),
            "hidden_lens": [1, 1],
            "first_proposal": [1, 2],
            "last_hidden": wire_bf16((2, _MTP_HIDDEN)),
        }


class _SizedKvRunner(RunnerBase):
    name = "sized_kv_runner"

    def init(self) -> None:
        class _Kv:
            num_layers = 4

            def __init__(self) -> None:
                self.read_calls: List[Any] = []

            def block_nbytes(self) -> int:
                return 16 * 1024 * 1024

            def read_blocks(self, blocks: Any, layers: Any = None) -> bytes:
                self.read_calls.append((list(blocks), None if layers is None else list(layers)))
                return b""

        self.kv = _Kv()

    def state(self) -> Dict[str, Any]:
        return {}


_submit = lambda c, inputs, client_window=None: c.send_request(
    protocol.METHOD_FORWARD_SUBMIT,
    {"inputs": {**inputs, **({ad.INPUT_CLIENT_WINDOW: client_window} if client_window is not None else {})}},
)
_fetch = lambda c, handle, block=True, timeout_ms=ad.FETCH_TIMEOUT_MS_DEFAULT: c.send_request(
    protocol.METHOD_FORWARD_FETCH,
    {ad.FETCH_PARAM_HANDLE: handle, ad.FETCH_PARAM_BLOCK: block, ad.FETCH_PARAM_TIMEOUT_MS: timeout_ms},
)
_prefill_in = lambda: {
    "token_ids": [1, 2, 3, 4],
    "positions": [0, 1, 2, 3],
    "seq_lens": [0],
    "block_tables": [[8, 9]],
    "cu_seqlens": [0, 4],
    "q_lens": [4],
    "mode": "prefill",
}
_propose_in = lambda: mtp_propose_req([11, 12], wire_bf16((2, _MTP_HIDDEN)), [[0, 1], [2]], [5, 3], 3)
_commit_in = lambda: mtp_commit_req(
    [[21, 22], [23]],
    wire_bf16((3, _MTP_HIDDEN)),
    [[0], [2, 3]],
    [8, 4],
    **{protocol.MTP_INPUT_PAIRED_HIDDEN_LENS: [2, 1]},
)


def test_async_submit_fetch_lock_free_errors_and_poison() -> None:
    h = ServerHandle(_FakeAsyncRunner)
    try:
        ca = h.client()
        assert ca.init({"model_path": "/fake/model", "async_max_in_flight": 2, "device_delay_s": 0.25})["protocol_version"] == 2
        dec, pre = tac._decode_inputs(9, 6, tac.BLOCKS), _prefill_in()
        ack_a = ad.validate_submit_ack(_submit(ca, dec, client_window=2))
        assert ad.validate_fetch_ack(_fetch(ca, ack_a.handle, block=False)).ready is False
        ack_b = ad.validate_submit_ack(_submit(ca, pre, client_window=2))
        assert ack_b.in_flight == 2 and ack_b.queue_ahead == 1

        dev_ref = tac.SimDeviceQueue()
        try:
            mr = tac.MiniRunner(dev_ref)
            ref_dec = mr.forward_sync(dict(dec))
            ref_pre = mr.forward_sync(dict(pre))
        finally:
            dev_ref.close()
        assert _fetch(ca, ack_a.handle, timeout_ms=8000)["hidden_states"] == ref_dec
        assert _fetch(ca, ack_b.handle, timeout_ms=8000)["hidden_states"] == ref_pre

        h.runner().device.step_delay_s = 0.5
        ack_c = ad.validate_submit_ack(_submit(ca, dec, client_window=2))
        out: Dict[str, Any] = {}
        th = threading.Thread(target=lambda: out.__setitem__("res", _fetch(ca, ack_c.handle, timeout_ms=8000)), daemon=True)
        th.start()
        time.sleep(0.08)
        cb = h.client()
        t0 = time.monotonic()
        assert cb.state()["runner"] == "_FakeAsyncRunner" and time.monotonic() - t0 < 0.4
        th.join(timeout=8.0)
        assert out["res"]["ready"]

        h.runner().device.step_delay_s = 0.25
        with pytest.raises(protocol.WorkerRemoteError, match="client_window"):
            _submit(ca, {**dec, ad.INPUT_CLIENT_WINDOW: 0})
        ack_t = ad.validate_submit_ack(_submit(ca, tac._decode_inputs(5, 0, tac.BLOCKS)))
        with pytest.raises(protocol.WorkerRemoteError, match="ChainTimeoutError"):
            _fetch(ca, ack_t.handle, timeout_ms=50)
        assert _fetch(ca, ack_t.handle, timeout_ms=8000)["ready"]
        h.runner().mini.embed = None  # type: ignore[assignment]
        ack_p = ad.validate_submit_ack(_submit(ca, tac._decode_inputs(6, 0, tac.BLOCKS)))
        with pytest.raises(protocol.WorkerRemoteError, match="ChainExecutionError"):
            _fetch(ca, ack_p.handle)
        with pytest.raises(protocol.WorkerRemoteError, match="ChainPoisonedError"):
            _submit(ca, tac._decode_inputs(6, 0, tac.BLOCKS))
        cb.close()
        ca.close()
    finally:
        h.close()


def test_unified_protocol_mtp_rounds_dspark_guard_and_lifecycle_hardening() -> None:
    assert protocol.PROTOCOL_VERSION == ad.PROTOCOL_VERSION_V2 == 2
    assert set(protocol.BUILTIN_METHODS) | set(protocol.OPTIONAL_METHODS) == set(protocol.ALL_METHODS)
    assert all(not m.startswith("recurrent_") for m in protocol.ALL_METHODS)
    assert {
        protocol.METHOD_MTP_COMMIT_AND_PROPOSE,
        protocol.METHOD_MTP_ROUND_SUBMIT,
        protocol.METHOD_MTP_ROUND_FETCH,
    } <= set(protocol.ALL_METHODS)
    assert worker_server._is_sync_disallowed({"dspark_phase": "propose"}, runner_has_async=True) is True
    assert worker_server._is_sync_disallowed({"dspark_phase": "propose"}, runner_has_async=False) is False

    h = ServerHandle(_FakeMtpRunner)
    try:
        c = h.client()
        c.init({"model_path": "/fake/model"})
        with pytest.raises(protocol.WorkerRequestError):
            c.mtp_propose({**_propose_in(), protocol.MTP_INPUT_NUM_TOKENS: 0})
        with pytest.raises(protocol.WorkerRequestError):
            c.mtp_commit({**_commit_in(), protocol.MTP_INPUT_ACCEPTED_TOKENS: [[], [1]]})
        assert h.runner().propose_calls == [] and h.runner().commit_calls == []
        assert c.mtp_propose(_propose_in())["draft_tokens"] == [[11, 3, 10], [12, 16, 23]]
        assert c.mtp_commit(_commit_in())["first_proposal"] == [43, 23]
        fused_in = {**_commit_in(), protocol.MTP_INPUT_NUM_TOKENS: 3}
        fused = c.send_request(protocol.METHOD_MTP_COMMIT_AND_PROPOSE, {"inputs": fused_in})
        assert fused["first_proposal"] == [43, 23] and len(fused["draft_tokens"]) == 2
        hdl_in = {
            **{k: v for k, v in fused_in.items() if k != protocol.MTP_INPUT_PAIRED_HIDDENS},
            protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE: 77,
        }
        s1 = c.send_request(protocol.METHOD_MTP_ROUND_SUBMIT, {"inputs": hdl_in})
        s2 = c.send_request(protocol.METHOD_MTP_ROUND_SUBMIT, {"inputs": fused_in})
        f1 = c.send_request(
            protocol.METHOD_MTP_ROUND_FETCH,
            {ad.FETCH_PARAM_HANDLE: s1["handle"], ad.FETCH_PARAM_BLOCK: True, ad.FETCH_PARAM_TIMEOUT_MS: 5000},
        )
        f2 = c.send_request(
            protocol.METHOD_MTP_ROUND_FETCH,
            {ad.FETCH_PARAM_HANDLE: s2["handle"], ad.FETCH_PARAM_BLOCK: True, ad.FETCH_PARAM_TIMEOUT_MS: 5000},
        )
        assert f1["ready"] and f2["ready"] and f1["result"]["first_proposal"] == [43, 23]
        c.close()
    finally:
        h.close()

    for factory, pm, cm in (
        (_PlainRunner, "NotImplementedError", "NotImplementedError"),
        (_MinimalRunner, "does not expose mtp_propose", "does not expose mtp_commit"),
        (_BadMtpRunner, "runner.mtp_propose", "runner.mtp_commit"),
    ):
        hd = ServerHandle(factory)
        try:
            c = hd.client()
            c.init({"model_path": "/fake/model"})
            with pytest.raises(protocol.WorkerRemoteError, match=pm):
                c.mtp_propose(_propose_in())
            with pytest.raises(protocol.WorkerRemoteError, match=cm):
                c.mtp_commit(_commit_in())
            assert c.state()["runner"] == factory.__name__
            c.close()
        finally:
            hd.close()

    class _FlakySock:
        def __init__(self, sock, fails):
            self._s = sock
            self._f = list(fails)
            self.n = 0

        def accept(self):
            self.n += 1
            if self._f:
                raise self._f.pop(0)
            return self._s.accept()

        def close(self):
            self._s.close()

        def getsockname(self):
            return self._s.getsockname()

        def settimeout(self, v):
            self._s.settimeout(v)

        def fileno(self):
            return self._s.fileno()

    class _Log(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.WARNING)
            self.msgs: List[str] = []

        def emit(self, rec):
            self.msgs.append(rec.getMessage())

    srv = worker_server.WorkerServer(host="127.0.0.1", port=free_port(), runner_factory=_PlainRunner)
    srv._bind()
    flaky = _FlakySock(
        srv._listen_sock,
        [OSError(errno.EMFILE, "EMFILE"), ConnectionAbortedError(errno.ECONNABORTED, "ECONNABORTED")],
    )
    srv._listen_sock = flaky  # type: ignore[assignment]
    log_h = _Log()
    worker_server.LOGGER.addHandler(log_h)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c = WorkerClient("127.0.0.1", srv.port, timeout=30.0)
        c.connect()
        assert c.state()["runner"] is None and flaky.n >= 3
        assert len([m for m in log_h.msgs if "transient accept" in m]) == 1
        c.close()
    finally:
        worker_server.LOGGER.removeHandler(log_h)
        srv.shutdown()
        th.join(timeout=5.0)
    assert not th.is_alive()

    class _ShutOnAdd(set):
        def __init__(self, s):
            super().__init__()
            self._s = s

        def add(self, conn):
            self._s.shutdown()
            super().add(conn)

    srv2 = worker_server.WorkerServer(host="127.0.0.1", port=free_port(), runner_factory=_PlainRunner)
    srv2._conns = _ShutOnAdd(srv2)  # type: ignore[assignment]
    th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    th2.start()
    conn = wait_connect(srv2.port)
    try:
        th2.join(timeout=8.0)
        assert not th2.is_alive() and conn.recv(1) == b""
    finally:
        conn.close()
        srv2.shutdown()
        th2.join(timeout=5.0)

    h3 = ServerHandle(_SizedKvRunner)
    h3.server.register("echo_big", lambda _p: b"x" * 8192)
    h3.server.register("leak_lock", lambda _p: threading.Lock())
    try:
        c = h3.client()
        c.init({"model_path": "/fake/model"})
        with pytest.raises(protocol.WorkerRemoteError, match="frame limit"):
            c.send_request(protocol.METHOD_KV_READ, {"blocks": [1, 2, 3, 4, 5]})
        assert h3.runner().kv.read_calls == []
        assert c.send_request(protocol.METHOD_KV_READ, {"blocks": [7], "layers": [0]}) == b""
        orig = protocol.MAX_FRAME_BYTES
        protocol.MAX_FRAME_BYTES = 1024
        try:
            with pytest.raises(protocol.WorkerRemoteError, match="too large"):
                c.send_request("echo_big")
        finally:
            protocol.MAX_FRAME_BYTES = orig
        c.close()
        c2 = h3.client()
        with pytest.raises(protocol.WorkerRemoteError, match="encode failed"):
            c2.send_request("leak_lock")
        c2.close()
    finally:
        h3.close()


def test_deferred_health_probe_and_client_close_unblocks_inflight_recv() -> None:
    fake_jax = types.SimpleNamespace(
        __version__="0.4.35-test",
        device_count=lambda: (_ for _ in ()).throw(AssertionError("device_count must not run pre-init")),
    )
    srv = worker_server.WorkerServer(
        host="127.0.0.1",
        port=0,
        runner_factory=_PlainRunner,
        distributed_cli={},
    )
    try:
        with patch.dict(sys.modules, {"jax": fake_jax}):
            health = srv._m_health({})
        assert health["jax_version"] == "0.4.35-test"
        assert health["devices"] == 0
        assert health["initialized"] is False
        assert health["distributed_pending"] is False
    finally:
        srv.shutdown()

    entered_recv = threading.Event()
    release_server = threading.Event()
    listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listen_sock.bind(("127.0.0.1", 0))
    listen_sock.listen(1)
    port = int(listen_sock.getsockname()[1])
    accepted: List[socket.socket] = []

    def _accept_and_stall() -> None:
        conn, _ = listen_sock.accept()
        accepted.append(conn)
        protocol.recv_frame(conn)
        entered_recv.set()
        release_server.wait(timeout=5.0)
        try:
            conn.close()
        except OSError:
            pass

    threading.Thread(target=_accept_and_stall, daemon=True).start()
    client = protocol.WorkerClient("127.0.0.1", port, timeout=10.0)
    rpc_errors: List[Exception] = []

    def _call_rpc() -> None:
        try:
            client.send_request(protocol.METHOD_HEALTH, timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            rpc_errors.append(exc)

    rpc_thread = threading.Thread(target=_call_rpc, daemon=True)
    try:
        rpc_thread.start()
        assert entered_recv.wait(timeout=2.0)
        t0 = time.monotonic()
        client.close()
        assert time.monotonic() - t0 < 0.5
        rpc_thread.join(timeout=1.5)
        assert not rpc_thread.is_alive()
        assert len(rpc_errors) == 1
        assert protocol.WorkerError in type(rpc_errors[0]).__mro__
        client.close()
        with pytest.raises(protocol.WorkerError):
            client.connect()
        with pytest.raises(protocol.WorkerError):
            client.health()
    finally:
        release_server.set()
        listen_sock.close()
        for conn in accepted:
            try:
                conn.close()
            except OSError:
                pass
