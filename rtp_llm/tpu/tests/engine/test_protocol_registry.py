# -*- coding: utf-8 -*-
"""Critical protocol wire-dispatch, WorkerClient lock safety, error envelope, and MTP round RPC tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from _fakes import LoopbackSock
from rtp_llm.tpu import _spmd_parse, protocol
from rtp_llm.tpu.worker.server import RunnerBase, WorkerServer


def _client(sock: LoopbackSock, **kw):
    c = protocol.WorkerClient("127.0.0.1", 1, **kw)
    c._sock = sock
    return c


class _CountingRunner(RunnerBase):
    def __init__(self) -> None:
        super().__init__({})
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        if "raise" in inputs:
            raise inputs["raise"]
        return {"hidden_states": (b"\x00\x00", "bfloat16", [1, 1])}

    def copy_blocks(self, src, dst, layers=None):
        del dst, layers
        self.calls += 1
        return {"copied_blocks": len(src), "completed": True}


def _srv_client():
    srv = WorkerServer()
    srv._runner = _CountingRunner()
    return srv, _client(LoopbackSock(srv._handle_request))


def test_worker_client_lock_safe_drop_abort_omit_outputs_and_kv_params() -> None:
    class _DeadSock:
        def __init__(self) -> None:
            self.shutdown_called = False
            self.closed = False

        def settimeout(self, _t) -> None:
            raise OSError("bad fd")

        def shutdown(self, _how) -> None:
            self.shutdown_called = True

        def close(self) -> None:
            self.closed = True

    sock = _DeadSock()
    wc = protocol.WorkerClient("127.0.0.1", 19999)
    wc._sock = sock
    wc.set_timeout(5.0)
    assert wc._timeout == 5.0 and wc.is_connected is True
    wc._drop_sock(_DeadSock())
    assert wc._sock is sock and sock.closed is False
    wc.abort()
    assert sock.shutdown_called is True and sock.closed is True and wc.is_connected is False
    with pytest.raises(protocol.WorkerError, match="closed"):
        wc.health()

    # R1-P1-4: response.id mismatch drops the offending socket inside self._lock.
    bad_sock = LoopbackSock(lambda req: protocol.Response(id=req.id + 99, ok=True, result={}))
    c_mis = _client(bad_sock)
    with pytest.raises(protocol.ProtocolError, match="response id mismatch"):
        c_mis.health()
    assert bad_sock.shutdown_called is True and bad_sock.closed is True and c_mis.is_connected is False

    seen = []

    def _handler(req):
        seen.append((req.method, dict(req.params)))
        if req.method == protocol.METHOD_KV_READ:
            return protocol.Response(id=req.id, ok=True, result=b"kvdata")
        return protocol.Response(id=req.id, ok=True, result={"ok": True})

    lsock = LoopbackSock(_handler)
    c = _client(lsock)
    c.forward({"a": 1}, omit_outputs=True)
    c.forward_fetch(1, omit_outputs=True)
    c.mtp_propose({"b": 2}, omit_outputs=True)
    c.mtp_commit({"c": 3}, omit_outputs=True)
    c.mtp_commit_and_propose({"d": 4}, omit_outputs=True)
    c.mtp_round_fetch(2, omit_outputs=True)
    assert c.kv_read([1, 2], [0], tag="qsa_kv", timeout=9.0) == b"kvdata"
    assert lsock.settimeout_values[-1] == 9.0
    c.kv_write([1, 2], [0], b"abc", tag="qsa_kv", wait_for_completion=True, timeout=11.0)
    assert lsock.settimeout_values[-1] == 11.0

    for idx in range(6):
        assert seen[idx][1]["omit_outputs"] is True
    assert seen[6] == (protocol.METHOD_KV_READ, {"blocks": [1, 2], "layers": [0], "tag": "qsa_kv"})
    assert seen[7] == (
        protocol.METHOD_KV_WRITE,
        {"blocks": [1, 2], "layers": [0], "payload": b"abc", "tag": "qsa_kv", "wait_for_completion": True},
    )


def test_forward_error_envelopes_and_kv_copy_guards() -> None:
    srv, client = _srv_client()
    with pytest.raises(protocol.WorkerRequestError, match="dict param"):
        client.send_request(protocol.METHOD_FORWARD, {"inputs": []})
    assert srv._runner.calls == 0 and client.forward({})["hidden_states"][2] == [1, 1] and srv._runner.calls == 1
    for err in (ValueError("bad kernel"), protocol.WorkerRequestError("too late")):
        s, c = _srv_client()
        with pytest.raises(protocol.WorkerRemoteError) as caught:
            c.forward({"raise": err})
        assert type(caught.value) is protocol.WorkerRemoteError and s._runner.calls == 1

    resp = srv._handle_request(
        protocol.Request(id=1, method=protocol.METHOD_FORWARD, params={"inputs": {"raise": RuntimeError("x" * 9000)}})
    )
    assert resp.error_code == "EXECUTION_ERROR" and len(resp.error) <= 2048 and "Traceback" not in resp.error
    new = protocol.make_error_response(4, "bad input", error_code="REQUEST_REJECTED")
    assert protocol.decode_response(protocol.encode_response(new)) == new
    for ec, ok in ((True, False), ("REQUEST_REJECTED", True)):
        with pytest.raises(protocol.ProtocolError):
            protocol.Response.from_dict({"id": 1, "ok": ok, "result": None, "error": "bad", "error_code": ec})

    s_cp, c_cp = _srv_client()
    assert c_cp.kv_copy([1, 2], [2, 1]) == {"copied_blocks": 2, "completed": True} and s_cp._runner.calls == 1
    for src, dst, lyrs in (([1], [2, 3], None), ([1, 2], [3, 3], None), ([1], [2], []), ([1], [2], [0, 0])):
        sb, cb = _srv_client()
        with pytest.raises(protocol.WorkerRemoteError):
            cb.kv_copy(src, dst, lyrs)
        assert sb._runner.calls == 0


def test_worker_server_mtp_round_protocol_and_dspark_guard() -> None:
    class _FakeSpecRunner(RunnerBase):
        def __init__(self) -> None:
            super().__init__({})
            self.async_chain = object()

        def mtp_commit_and_propose(self, inputs):
            b = len(inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS])
            k = int(inputs[protocol.MTP_INPUT_NUM_TOKENS])
            return {
                "draft_tokens": [[5 + j for j in range(k)] for _ in range(b)],
                "first_proposal": [5 for _ in range(b)],
                "kv_lens_after": [
                    int(x) + len(inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS][i]) + k - 1
                    for i, x in enumerate(inputs[protocol.MTP_INPUT_DRAFT_KV_LENS])
                ],
                "hidden_lens": [len(r) for r in inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]],
                "wire_hiddens_skipped": True,
            }

    srv = WorkerServer()
    srv._runner = _FakeSpecRunner()
    client = _client(LoopbackSock(srv._handle_request))

    for phase in ("propose", "commit"):
        with pytest.raises(protocol.WorkerRequestError, match="async-only"):
            client.forward({"token_ids": [1, 2], "mode": "prefill", "dspark_phase": phase})

    spec_in = {
        protocol.MTP_INPUT_ACCEPTED_TOKENS: [[1, 2]],
        protocol.MTP_INPUT_PAIRED_HIDDENS: (b"\x00\x3f" * 8, "bfloat16", [2, 4]),
        protocol.MTP_INPUT_PAIRED_HIDDEN_LENS: [2],
        protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
        protocol.MTP_INPUT_DRAFT_KV_LENS: [4],
        protocol.MTP_INPUT_NUM_TOKENS: 3,
        protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: True,
    }
    cap_res = client.mtp_commit_and_propose(spec_in)
    assert cap_res["draft_tokens"] == [[5, 6, 7]] and cap_res["wire_hiddens_skipped"] is True

    r1 = protocol.validate_mtp_round_submit_ack(client.mtp_round_submit(spec_in))
    r2 = protocol.validate_mtp_round_submit_ack(client.mtp_round_submit(spec_in))
    assert r1.handle == 1 and r2.handle == 2
    f1 = protocol.validate_mtp_round_fetch_ack(client.mtp_round_fetch(r1.handle))
    f2 = protocol.validate_mtp_round_fetch_ack(client.mtp_round_fetch(r2.handle))
    assert f1.ready and f2.ready and f1.result["draft_tokens"] == [[5, 6, 7]]
    assert protocol.METHOD_MTP_ROUND_FETCH in WorkerServer._LOCK_FREE_METHODS


def test_client_timeout_precedence_and_watchdog() -> None:
    echo = lambda r: protocol.Response(id=r.id, ok=True, result={"echo": r.method})
    s1 = LoopbackSock(echo)
    c1 = _client(s1)
    for meth, kw, exp in (
        ("health", {}, protocol.METHOD_TIMEOUT_S["health"]),
        ("custom_unlisted_method", {}, protocol.DEFAULT_TIMEOUT_S),
        ("health", {"timeout": 42.0}, 42.0),
    ):
        c1.send_request(meth, **kw)
        assert s1.settimeout_values[-1] == exp
    c1.set_timeout(500.0)
    c1.send_request("kv_write")
    assert s1.settimeout_values[-1] == 500.0
    c1.send_request("kv_write", timeout=7.0)
    assert s1.settimeout_values[-1] == 7.0

    for ver, want_later in (((3, 12, 0), False), ((3, 10, 12), True)):
        calls = []
        with (
            patch.object(protocol.sys, "version_info", ver),
            patch.object(protocol.faulthandler, "enable", lambda **kw: calls.append("enable")),
            patch.object(protocol.faulthandler, "dump_traceback_later", lambda *a, **kw: calls.append("later")),
            patch.object(protocol.faulthandler, "register", lambda *a, **kw: calls.append("register")),
        ):
            protocol.install_soft_watchdog(interval_s=600)
        assert calls.count("enable") == 1 and ("later" in calls) is want_later


def test_l0_spmd_parse_helpers() -> None:
    assert _spmd_parse.parse_bool_flag(None, default=True) is True
    assert _spmd_parse.parse_bool_flag("yes") is True and _spmd_parse.parse_bool_flag("off") is False
    with pytest.raises(ValueError, match="boolean"):
        _spmd_parse.parse_bool_flag("maybe")
    assert _spmd_parse.parse_host_port("10.0.0.1:8476", "coord") == ("10.0.0.1", 8476)
    assert _spmd_parse.parse_host_port(["10.0.0.2", 9790], "peer") == ("10.0.0.2", 9790)
    assert _spmd_parse.parse_host_port({"host": "10.0.0.3", "port": 9791}, "peer") == ("10.0.0.3", 9791)
    assert _spmd_parse.parse_peer_addrs("10.0.0.1:9790, 10.0.0.2:9791") == (("10.0.0.1", 9790), ("10.0.0.2", 9791))
    assert _spmd_parse.parse_local_device_ids("0, 1, 2") == (0, 1, 2)
    assert _spmd_parse.parse_local_device_ids([], allow_empty=True) == ()
    with pytest.raises(ValueError, match="empty"):
        _spmd_parse.parse_local_device_ids([])
    for bad_hp in ("no_port", ":9790", "10.0.0.1:0", "10.0.0.1:70000", ["10.0.0.1", True]):
        with pytest.raises(ValueError):
            _spmd_parse.parse_host_port(bad_hp, "peer")


def test_b9_release_request_kv_free_and_submit_ack_rollback() -> None:
    """Regressions for B9: METHOD_RELEASE_REQUEST, METHOD_KV_FREE, TpuProxyModel RPCs, and Ktb submit-ack rollback."""
    from _ast_util import load_proxy_class

    assert protocol.METHOD_RELEASE_REQUEST in protocol.BUILTIN_METHODS
    assert protocol.METHOD_KV_FREE in protocol.BUILTIN_METHODS

    class _LifecycleRunner(RunnerBase):
        accepts_kv_tag = True

        def __init__(self) -> None:
            super().__init__({})
            self.released = []
            self.freed = []

        def release_request(self, request_id: int) -> bool:
            self.released.append(int(request_id))
            return True

        def free_blocks(self, block_ids, *, tag=None) -> int:
            self.freed.append((list(block_ids), tag))
            return len(block_ids)

    srv = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda _c: _LifecycleRunner())
    srv._runner = _LifecycleRunner()
    srv._initialized = True
    try:
        c = _client(LoopbackSock(srv._handle_request))
        assert c.release_request(42) == {"request_id": 42, "released": True}
        assert c.kv_free([3, 5], tag="full") == {"freed_blocks": 2, "completed": True}
        assert srv._runner.released == [42] and srv._runner.freed == [([3, 5], "full")]

        with pytest.raises(ValueError):
            c.release_request("")
        with pytest.raises(protocol.WorkerRequestError):
            c.send_request(protocol.METHOD_RELEASE_REQUEST, {"request_id": ""})
        with pytest.raises(protocol.WorkerRequestError):
            c.kv_free([])

        # TpuProxyModel forwarding to client release_request / kv_free (tp_rank == 0 only).
        proxy_cls = load_proxy_class()
        px = object.__new__(proxy_cls)
        px._tp_rank, px._tp_root_rank, px._client, px._native_pd_bridge = 0, 0, c, None
        assert px.release_request(99) is True and px.kv_free([7, 8], tag="linear") == 2
        assert srv._runner.released[-1] == 99 and srv._runner.freed[-1] == ([7, 8], "linear")
        assert px.kv_free([]) == 0

        # Ktb: _m_forward_submit calls chain.reset() if validate_submit_ack raises.
        from rtp_llm.tpu.worker import server as srv_mod
        ad_mod = srv_mod._async_mod()
        resets = []
        class _Chain:
            def reset(self):
                resets.append(True)
        srv._runner = RunnerBase({})
        with patch.object(ad_mod, "resolve_runner_chain", return_value=_Chain()), \
             patch.object(ad_mod, "submit_runner_forward", return_value=77), \
             patch.object(ad_mod, "build_submit_ack", return_value={"handle": 77}), \
             patch.object(ad_mod, "validate_submit_ack", side_effect=ValueError("bad ack")):
            with pytest.raises(ValueError, match="bad ack"):
                srv._m_forward_submit({"inputs": {"seq_lens": [1], "cu_seqlens": [0, 1], "token_ids": [1]}})
        assert resets == [True]
    finally:
        srv.shutdown()


def test_mtp_draft_proxy_disables_commit_and_propose_batch_on_prefill() -> None:
    """TpuMtpDraftProxyBase clears mtp_commit_and_propose_batch on PREFILL while keeping DECODE/PDFUSION/None."""
    from types import SimpleNamespace
    from _ast_util import load_registry_namespace, load_torch_proxy_class
    from _fakes import tp1_parallel_cfg

    ns = load_registry_namespace(
        __name__="mtp_draft_prefill_batch_test",
        TpuProxyModel=load_torch_proxy_class(),
    )
    proxy_cls = ns["TpuMtpDraftProxyBase"]
    mc = SimpleNamespace(attn_config=SimpleNamespace(use_mla=False, tokens_per_block=16, kernel_tokens_per_block=16), mm_model_config=SimpleNamespace(is_multimodal=False))

    p_pre = proxy_cls(mc, tp1_parallel_cfg(role_type="PREFILL"), None, max_generate_batch_size=8)
    assert p_pre.mtp_commit_and_propose_batch is None

    for role in ("DECODE", "PDFUSION"):
        p_other = proxy_cls(mc, tp1_parallel_cfg(role_type=role), None, max_generate_batch_size=8)
        assert p_other.mtp_commit_and_propose_batch is not None

    for pc in (None, tp1_parallel_cfg(role_type=None)):
        p_def = proxy_cls(mc, pc, None, max_generate_batch_size=8)
        assert p_def.mtp_commit_and_propose_batch is not None

    # base.extract_seed_hidden_shape uses MTP_INPUT_SEED_HIDDENS without NameError.
    from rtp_llm.tpu.engine.models import base as tpu_base
    assert tpu_base.extract_seed_hidden_shape({protocol.MTP_INPUT_SEED_HIDDENS: (b"", "bfloat16", [2, 64])}) == [2, 64]
    assert tpu_base.extract_seed_hidden_shape({protocol.MTP_INPUT_SEED_HIDDENS: SimpleNamespace(shape=(3, 128))}) == [3, 128]
    assert tpu_base.extract_seed_hidden_shape({}) is None


def test_native_pd_bridge_mtp_commit_forwards_timeout() -> None:
    from rtp_llm.tpu.engine.proxy.kv_sync import NativePdBridge

    assert protocol.METHOD_TIMEOUT_S[protocol.METHOD_MTP_COMMIT] == 300.0
    cli = protocol.WorkerClient("127.0.0.1", 1)
    bridge = object.__new__(NativePdBridge)
    bridge._prepare_conn = lambda: cli
    sent = []
    with patch.object(cli, "send_request", side_effect=lambda m, p=None, timeout=None: sent.append((m, dict(p or {}), timeout)) or {"ok": True}):
        bridge.mtp_commit({"k": 2}, timeout=77.0)
    assert sent == [(protocol.METHOD_MTP_COMMIT, {"inputs": {"k": 2}}, 77.0)]
