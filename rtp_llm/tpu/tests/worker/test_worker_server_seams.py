# -*- coding: utf-8 -*-
"""CPU seam & lifecycle tests for WorkerServer: async submit/fetch, fused MTP rounds, DSpARK sync guard, hardening."""

from __future__ import annotations

import errno, json, logging, os, signal, socket, subprocess, sys, threading, time, types
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from _test_helpers import ServerHandle, _REPO_ROOT, free_port, mtp_commit_req, mtp_propose_req, wait_connect, wire_bf16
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
    def init(self) -> None: pass
    def state(self) -> Dict[str, Any]: return {}

class _MinimalRunner(RunnerBase):
    name = "minimal_runner"
    def init(self) -> None: pass
    def state(self) -> Dict[str, Any]: return {}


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
    def init(self) -> None: pass
    def state(self) -> Dict[str, Any]: return {}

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


def _subproc_env(extra: Dict[str, str] | None = None) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([_REPO_ROOT, *(p for p in sys.path if p)])
    if extra:
        env.update(extra)
    return env


def _is_pid_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
        try:
            with open(stat_path, encoding="utf-8", errors="replace") as fh:
                content = fh.read()
            rparen = content.rfind(")")
            if rparen != -1 and len(content) > rparen + 2 and content[rparen + 2] == "Z":
                return True
        except OSError:
            return True
    return False


def _wait_pid_dead(pid: int, timeout_s: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _is_pid_dead(pid):
            return True
        time.sleep(0.05)
    return _is_pid_dead(pid)


def _kill_best_effort(pid: int | None) -> None:
    if pid is None or pid <= 1:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def test_bug9_prctl_pdeathsig_and_parent_watchdog_prevent_orphans(tmp_path: Path) -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("ENV-SKIP: PR_SET_PDEATHSIG orphan test requires Linux")

    # 1. Verify TpuWorkerSpawner.spawn_process PR_SET_PDEATHSIG(SIGTERM) alone (watchdog disabled).
    port_a = free_port()
    env_a = _subproc_env()
    parent_code_a = (
        "import json, os, sys, time\n"
        "from rtp_llm.tpu.engine.runtime.spawn import TpuWorkerSpawner, TpuWorkerSpec\n"
        f"spec = TpuWorkerSpec(python_path=sys.executable, host='127.0.0.1', port={port_a}, "
        f"bind='127.0.0.1', runner='qwen3', log_dir={str(tmp_path)!r}, "
        "pythonpath=os.environ.get('PYTHONPATH'), extra_env={'TPU_WORKER_PARENT_WATCHDOG': '0'})\n"
        "sp = TpuWorkerSpawner(spec, check_python_version=False)\n"
        "proc = sp.spawn_process(128)\n"
        "print(json.dumps({'parent_pid': os.getpid(), 'child_pid': proc.pid}), flush=True)\n"
        "time.sleep(60)\n"
    )
    child_a: int | None = None
    parent_a = subprocess.Popen(
        [sys.executable, "-c", parent_code_a],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_a,
    )
    try:
        assert parent_a.stdout is not None
        line_a = parent_a.stdout.readline()
        assert line_a, f"dummy parent_a exited early: {parent_a.stderr.read() if parent_a.stderr else ''}"
        info_a = json.loads(line_a)
        child_a = int(info_a["child_pid"])
        wait_connect(port_a, timeout=10.0).close()
        os.kill(int(info_a["parent_pid"]), signal.SIGKILL)
        parent_a.wait(timeout=3.0)
        assert _wait_pid_dead(child_a, timeout_s=4.0), f"child {child_a} orphaned after parent SIGKILL (PR_SET_PDEATHSIG)"
    finally:
        _kill_best_effort(child_a)
        if parent_a.poll() is None:
            parent_a.kill()
            parent_a.wait(timeout=2.0)

    # 2. Verify worker/server.py parent-PID watchdog alone (plain Popen without PR_SET_PDEATHSIG).
    port_b = free_port()
    env_b = _subproc_env({"TPU_WORKER_PARENT_WATCHDOG_POLL_S": "0.1"})
    parent_code_b = (
        "import json, os, subprocess, sys, time\n"
        "proc = subprocess.Popen([sys.executable, '-m', 'rtp_llm.tpu.worker.server', "
        f"'--host', '127.0.0.1', '--port', '{port_b}'], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(json.dumps({'parent_pid': os.getpid(), 'child_pid': proc.pid}), flush=True)\n"
        "time.sleep(60)\n"
    )
    child_b: int | None = None
    parent_b = subprocess.Popen(
        [sys.executable, "-c", parent_code_b],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_b,
    )
    try:
        assert parent_b.stdout is not None
        line_b = parent_b.stdout.readline()
        assert line_b, f"dummy parent_b exited early: {parent_b.stderr.read() if parent_b.stderr else ''}"
        info_b = json.loads(line_b)
        child_b = int(info_b["child_pid"])
        wait_connect(port_b, timeout=10.0).close()
        os.kill(int(info_b["parent_pid"]), signal.SIGKILL)
        parent_b.wait(timeout=3.0)
        assert _wait_pid_dead(child_b, timeout_s=4.0), f"child {child_b} orphaned after parent SIGKILL (watchdog)"
    finally:
        _kill_best_effort(child_b)
        if parent_b.poll() is None:
            parent_b.kill()
            parent_b.wait(timeout=2.0)

    # 3. Verify os._exit(0) fallback when SIGTERM is ignored by the worker process.
    child_code_c = (
        "import os, signal, time\n"
        "from rtp_llm.tpu.worker import server as ws\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "ws._start_parent_watchdog(poll_interval_s=0.05, exit_grace_s=0.2)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    parent_code_c = (
        "import json, os, subprocess, sys, time\n"
        f"proc = subprocess.Popen([sys.executable, '-c', {child_code_c!r}], "
        "stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)\n"
        "assert proc.stdout.readline().strip() == 'ready'\n"
        "print(json.dumps({'parent_pid': os.getpid(), 'child_pid': proc.pid}), flush=True)\n"
        "time.sleep(60)\n"
    )
    child_c: int | None = None
    parent_c = subprocess.Popen(
        [sys.executable, "-c", parent_code_c],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_subproc_env(),
    )
    try:
        assert parent_c.stdout is not None
        line_c = parent_c.stdout.readline()
        assert line_c, f"dummy parent_c exited early: {parent_c.stderr.read() if parent_c.stderr else ''}"
        info_c = json.loads(line_c)
        child_c = int(info_c["child_pid"])
        os.kill(int(info_c["parent_pid"]), signal.SIGKILL)
        parent_c.wait(timeout=3.0)
        assert _wait_pid_dead(child_c, timeout_s=4.0), f"child {child_c} ignored SIGTERM and did not os._exit(0)"
    finally:
        _kill_best_effort(child_c)
        if parent_c.poll() is None:
            parent_c.kill()
            parent_c.wait(timeout=2.0)


def test_bug9_parent_watchdog_guards(monkeypatch) -> None:
    assert worker_server._start_parent_watchdog(initial_ppid=1) is None
    assert worker_server._start_parent_watchdog(initial_ppid=0) is None
    monkeypatch.setenv(worker_server._PARENT_WATCHDOG_ENV, "0")
    assert worker_server._start_parent_watchdog(initial_ppid=os.getppid()) is None


def test_sync_forward_pre_enqueue_error_maps_to_request_rejected() -> None:
    class _PreEnqueueSyncRunner(RunnerBase):
        name = "pre_enqueue_sync_runner"

        def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            if inputs.get("bad_pre"):
                raise ad.PreEnqueueError("prefill=11692 exceeds max bucket 8192")
            if inputs.get("bad_exec"):
                raise ValueError("post-enqueue execution error")
            return {"hidden_states": wire_bf16((1, 4))}

        def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            if inputs.get("bad_pre"):
                raise ad.PreEnqueueError("stage prefill=11692 exceeds max bucket 8192")
            return {"hidden_states": wire_bf16((1, 4))}

    h = ServerHandle(_PreEnqueueSyncRunner)
    try:
        c = h.client()
        c.init({"model_path": "/fake/model"})
        with pytest.raises(protocol.WorkerRequestError, match="11692"):
            c.forward({"bad_pre": True})
        with pytest.raises(protocol.WorkerRequestError, match="11692"):
            c.send_request(protocol.METHOD_FORWARD_STAGE, {"inputs": {"bad_pre": True}})
        with pytest.raises(protocol.WorkerRemoteError) as exec_exc:
            c.forward({"bad_exec": True})
        assert type(exec_exc.value) is protocol.WorkerRemoteError
        assert c.forward({})["hidden_states"][2] == [1, 4]
        c.close()
    finally:
        h.close()


def test_concurrent_kv_io_vs_forward_submit_and_lock_free_sync() -> None:
    assert worker_server.DEFAULT_MAX_CONNECTIONS >= 32
    assert RunnerBase.supports_concurrent_kv_io is False

    class _ConcurrentKvRunner(RunnerBase):
        name, supports_concurrent_kv_io, accepts_kv_tag = "concurrent_kv_runner", True, True

        def init(self) -> None:
            self.fwd_entered, self.fwd_release = threading.Event(), threading.Event()
            self.ready_locks_free: List[bool] = []
            self.kv_writes, self.kv_reads = [], []

            def _dispatch(inp: Dict[str, Any]) -> ad.DispatchResult:
                self.fwd_entered.set()
                assert self.fwd_release.wait(timeout=5.0)
                return ad.DispatchResult(hidden=inp, meta=ad.ForwardMeta(bucket_rows=1, hidden_size=2, total_tokens=1))

            self.async_chain = ad.AsyncForwardChain(_dispatch, max_in_flight=2)
            runner_ref = self

            class _ReadyBuf:
                def block_until_ready(self) -> None:
                    res: List[bool] = []
                    def _probe() -> None:
                        c_ok = srv_ref._compute_lock.acquire(blocking=False)
                        if c_ok:
                            srv_ref._compute_lock.release()
                        l_ok = srv_ref._lifecycle_lock.acquire(blocking=False)
                        if l_ok:
                            srv_ref._lifecycle_lock.release()
                        res.append((c_ok, l_ok))
                    pt = threading.Thread(target=_probe, daemon=True)
                    pt.start()
                    pt.join(timeout=2.0)
                    runner_ref.ready_locks_free.extend(res)

            self._layer_bufs = {0: _ReadyBuf()}

        def kv_layers(self, tag: Any = None) -> Dict[int, Any]:
            del tag
            return self._layer_bufs

        def kv_write(self, blocks: List[int], layers: Any, payload: bytes, tag: Any = None) -> int:
            self.kv_writes.append((list(blocks), layers, tag))
            return len(payload)

        def kv_read(self, blocks: List[int], layers: Any = None, tag: Any = None) -> bytes:
            self.kv_reads.append((list(blocks), layers, tag))
            return b"kv"

    h = ServerHandle(_ConcurrentKvRunner, max_connections=16)
    srv_ref = h.server
    try:
        c_fwd, c_kv = h.client(), h.client()
        c_fwd.init({"model_path": "/fake/model"})
        r = h.runner()
        fwd_res: List[Dict[str, Any]] = []
        th = threading.Thread(target=lambda: fwd_res.append(_submit(c_fwd, _prefill_in())), daemon=True)
        th.start()
        assert r.fwd_entered.wait(timeout=2.0)

        t0 = time.monotonic()
        w_ack = c_kv.kv_write([1], [0], b"abcd", tag="qsa_kv", wait_for_completion=True)
        r_bytes = c_kv.kv_read([1], [0], tag="qsa_kv")
        assert time.monotonic() - t0 < 1.0 and w_ack == {"written": 4, "bytes": 4, "completed": True} and r_bytes == b"kv"
        r.fwd_release.set()
        th.join(timeout=5.0)
        assert len(fwd_res) == 1 and fwd_res[0]["handle"] == 1 and r.ready_locks_free == [(True, True)]

        r.ready_locks_free.clear()
        assert c_kv.kv_write([1], [0], b"wxyz", tag="qsa_kv", wait_for_completion=True)["completed"] is True
        assert r.ready_locks_free == [(True, True)]

        r.supports_concurrent_kv_io = False
        r.fwd_entered.clear()
        r.fwd_release.clear()
        r.ready_locks_free.clear()
        kv_done, kv_out = threading.Event(), []
        th2 = threading.Thread(target=lambda: _submit(c_fwd, _prefill_in()), daemon=True)
        th2.start()
        assert r.fwd_entered.wait(timeout=2.0)
        tkv = threading.Thread(
            target=lambda: (kv_out.append(c_kv.kv_write([2], [0], b"efgh", tag="qsa_kv", wait_for_completion=True)), kv_done.set()),
            daemon=True,
        )
        tkv.start()
        assert not kv_done.wait(timeout=0.08)
        r.fwd_release.set()
        assert kv_done.wait(timeout=3.0)
        th2.join(timeout=3.0)
        assert kv_out[0]["completed"] is True and r.ready_locks_free == [(True, True)]
        c_fwd.close()
        c_kv.close()
    finally:
        h.close()


def test_pd_wire_per_tag_layer_locks_and_lifecycle_exclusion() -> None:
    from rtp_llm.tpu.worker.runtime import pd_wire

    bufs: Dict[Tuple[str, int], np.ndarray] = {("qsa_kv", 0): np.zeros((4, 8), dtype=np.uint8), ("qsa_kv", 1): np.zeros((4, 8), dtype=np.uint8), ("gdn_conv", 0): np.zeros((4, 8), dtype=np.uint8)}
    active, max_active = {k: 0 for k in bufs}, {k: 0 for k in bufs}
    track_lock, same_entered, same_release = threading.Lock(), threading.Event(), threading.Event()
    diff_barrier = threading.Barrier(2, timeout=2.0)

    def _mk_desc(tag: str, *, use_barrier: bool = False, hold_first: bool = False) -> pd_wire.TagWireDesc:
        entered_once = [False]

        def _get(lyr: int) -> List[np.ndarray]:
            return [bufs[(tag, lyr)]]

        def _set(lyr: int, upd: Any) -> None:
            k = (tag, lyr)
            with track_lock:
                active[k] += 1
                max_active[k] = max(max_active[k], active[k])
            try:
                if hold_first and lyr == 0 and not entered_once[0]:
                    entered_once[0] = True
                    same_entered.set()
                    assert same_release.wait(timeout=2.0)
                if use_barrier:
                    diff_barrier.wait()
                bufs[k] = upd[0]
            finally:
                with track_lock:
                    active[k] -= 1

        return pd_wire.TagWireDesc(tag=tag, num_blocks=lambda: 4, known_layers=lambda: (0, 1) if tag == "qsa_kv" else (0,), get_arrays=_get, set_arrays=_set)

    adapter_same = pd_wire.PdKvWireAdapter([_mk_desc("qsa_kv", hold_first=True), _mk_desc("gdn_conv")])
    t1 = threading.Thread(target=lambda: adapter_same.kv_write([0], [0], b"\x01" * 8, tag="qsa_kv"), daemon=True)
    t1.start()
    assert same_entered.wait(timeout=2.0)
    t2_done = threading.Event()
    t2 = threading.Thread(target=lambda: (adapter_same.kv_write([1], [0], b"\x02" * 8, tag="qsa_kv"), t2_done.set()), daemon=True)
    t2.start()
    assert not t2_done.wait(timeout=0.06)
    same_release.set()
    assert t2_done.wait(timeout=2.0)
    t1.join(timeout=2.0)
    assert max_active[("qsa_kv", 0)] == 1 and bufs[("qsa_kv", 0)][0, 0] == 1 and bufs[("qsa_kv", 0)][1, 0] == 2

    adapter_diff = pd_wire.PdKvWireAdapter([_mk_desc("qsa_kv", use_barrier=True), _mk_desc("gdn_conv", use_barrier=True)])
    errs: List[Exception] = []
    def _run_diff(blk: int, val: bytes, tag: str) -> None:
        try:
            adapter_diff.kv_write([blk], [0], val, tag=tag)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)
    ta = threading.Thread(target=_run_diff, args=(2, b"\x03" * 8, "qsa_kv"), daemon=True)
    tb = threading.Thread(target=_run_diff, args=(2, b"\x04" * 8, "gdn_conv"), daemon=True)
    ta.start()
    tb.start()
    ta.join(timeout=3.0)
    tb.join(timeout=3.0)
    assert not errs and bufs[("qsa_kv", 0)][2, 0] == 3 and bufs[("gdn_conv", 0)][2, 0] == 4

    class _LifecycleRunner(RunnerBase):
        name, supports_concurrent_kv_io = "lifecycle_runner", True

        def init(self) -> None:
            self.kv_entered, self.kv_release = threading.Event(), threading.Event()
            self.load_entered, self.load_release = threading.Event(), threading.Event()
            self.events: List[str] = []
            self.async_chain = ad.AsyncForwardChain(
                lambda inp: (
                    self.events.append("fwd_submit"),
                    ad.DispatchResult(hidden=inp, meta=ad.ForwardMeta(bucket_rows=1, hidden_size=2, total_tokens=1)),
                )[1],
                max_in_flight=2,
            )

        def kv_write(self, blocks: List[int], layers: Any, payload: bytes, tag: Any = None) -> int:
            del blocks, layers, tag
            self.events.append("kv_start")
            self.kv_entered.set()
            assert self.kv_release.wait(timeout=3.0)
            self.events.append("kv_end")
            return len(payload)

        def load_weight_meta(self, names_and_shapes: List[Any]) -> None:
            del names_and_shapes
            self.events.append("load_meta")

        def load_weight_chunk(self, name: str, tensor_bytes: bytes, dtype: str, shape: List[int]) -> None:
            del name, tensor_bytes, dtype, shape
            self.events.append("load_chunk_start")
            self.load_entered.set()
            assert self.load_release.wait(timeout=3.0)
            self.events.append("load_chunk_end")

        def submit_async(self, inputs: Dict[str, Any]) -> int:
            del inputs
            self.events.append("fwd_submit")
            return 1

    h = ServerHandle(_LifecycleRunner, max_connections=16)
    try:
        c1, c2, c3 = h.client(), h.client(), h.client()
        c1.init({"model_path": "/fake/model"})
        r = h.runner()
        tkv = threading.Thread(target=lambda: c1.kv_write([0], [0], b"aa"), daemon=True)
        tkv.start()
        assert r.kv_entered.wait(timeout=2.0)
        meta_done = threading.Event()
        tmeta = threading.Thread(target=lambda: (c2.load_weight_meta([("w", [2, 2])]), meta_done.set()), daemon=True)
        tmeta.start()
        assert not meta_done.wait(timeout=0.08)
        r.kv_release.set()
        assert meta_done.wait(timeout=2.0)
        tkv.join(timeout=2.0)
        assert r.events.index("kv_end") < r.events.index("load_meta")

        tchk = threading.Thread(target=lambda: c2.load_weight_chunk("w", b"\x00" * 4, "uint8", [4]), daemon=True)
        tchk.start()
        assert r.load_entered.wait(timeout=2.0)
        fwd_done, kv2_done = threading.Event(), threading.Event()
        tfwd = threading.Thread(target=lambda: (_submit(c1, _prefill_in()), fwd_done.set()), daemon=True)
        tkv2 = threading.Thread(target=lambda: (c3.kv_write([1], [0], b"bb"), kv2_done.set()), daemon=True)
        tfwd.start()
        tkv2.start()
        assert not fwd_done.wait(timeout=0.06) and not kv2_done.wait(timeout=0.06)
        r.load_release.set()
        assert fwd_done.wait(timeout=2.0) and kv2_done.wait(timeout=2.0)
        tchk.join(timeout=2.0)
        c1.close()
        c2.close()
        c3.close()
    finally:
        h.close()


def test_method_profile_and_env_jax_profiler_hook(monkeypatch, tmp_path: Path) -> None:
    from rtp_llm.tpu.worker.runtime import runner_base as rb

    assert protocol.METHOD_PROFILE == "profile" and protocol.METHOD_PROFILE in protocol.OPTIONAL_METHODS
    assert protocol.METHOD_PROFILE in protocol.ALL_METHODS and protocol.METHOD_PROFILE not in protocol.BUILTIN_METHODS
    traces: List[Tuple[str, Any]] = []
    fake_jax = types.SimpleNamespace(profiler=types.SimpleNamespace(start_trace=lambda d: traces.append(("start", str(d))), stop_trace=lambda: traces.append(("stop", None))))

    class _ProfRunner(rb.TpuModelRunnerBase):
        name = "prof_runner"

        def _dispatch_step(self, inputs: Dict[str, Any]) -> Any:
            del inputs
            return np.zeros((1, 2), dtype=np.float32), None, rb.ForwardMeta(bucket_rows=1, hidden_size=2, total_tokens=1)

        def forward_materialize(self, hidden: Any, meta: Any) -> Dict[str, Any]:
            del hidden, meta
            return {"hidden_states": wire_bf16((1, 2))}

    rb._PROFILER_STATE.active, rb._PROFILER_STATE.logdir, rb._PROFILER_STATE.owner = False, None, None
    with patch.dict(sys.modules, {"jax": fake_jax}):
        h = ServerHandle(_ProfRunner)
        try:
            c = h.client()
            c.init({"model_path": "/fake/model"})
            pdir = str(tmp_path / "rpc_trace")
            assert c.profile("status")["active"] is False
            assert c.profile("start", pdir) == {"status": "started", "active": True, "logdir": pdir}
            assert c.profile("status")["active"] is True
            assert c.profile("stop") == {"status": "stopped", "active": False, "logdir": pdir}
            assert c.profile("stop")["status"] == "idle"
            with pytest.raises(protocol.WorkerRequestError):
                c.profile("invalid_action")
            with pytest.raises(protocol.WorkerRequestError):
                c.profile("start", "")
            c.close()
        finally:
            h.close()
        assert traces == [("start", pdir), ("stop", None)]

        traces.clear()
        env_dir = str(tmp_path / "env_trace")
        monkeypatch.setenv("TPU_JAX_PROFILER_DIR", env_dir)
        monkeypatch.setenv("TPU_JAX_PROFILER_STEPS", "1:2")
        monkeypatch.setenv("TPU_JAX_PROFILER_PHASE", "decode")
        r = _ProfRunner({})
        r.forward({"mode": "prefill"})
        r.forward({"mode": "decode"})
        assert traces == []
        r.forward({"mode": "decode"})
        assert traces == [("start", env_dir)]
        r.forward({"mode": "decode"})
        assert traces == [("start", env_dir), ("stop", None)]
        r.forward({"mode": "decode"})
        assert traces == [("start", env_dir), ("stop", None)]
        r.close()

        traces.clear()
        monkeypatch.setenv("TPU_JAX_PROFILER_STEPS", "0:5")
        monkeypatch.setenv("TPU_JAX_PROFILER_PHASE", "all")
        r2 = _ProfRunner({})
        r2.forward({"mode": "prefill"})
        assert traces == [("start", env_dir)]
        r2.close()
        assert traces == [("start", env_dir), ("stop", None)]


def test_worker_server_sync_debug_rpc_gating_all_phases(caplog) -> None:
    from rtp_llm.tpu.worker.runtime import runner_base as rb
    class _AsyncGateRunner(rb.TpuModelRunnerBase):
        name = "async_gate_runner"
        def init(self) -> None: self._init_async_runner(self.config, chain_name="gate_test")
        def _dispatch_step(self, inputs: Dict[str, Any]) -> Any:
            del inputs
            return np.zeros((1, 2), dtype=np.float32), None, rb.ForwardMeta(bucket_rows=1, hidden_size=2, total_tokens=1)
        def forward_materialize(self, hidden: Any, meta: Any) -> Dict[str, Any]:
            del hidden, meta
            return {"hidden_states": wire_bf16((1, 2))}
    phases = [
        {"mode": protocol.MODE_PREFILL, "token_ids": [1, 2]},
        {"mode": protocol.MODE_DECODE, "token_ids": [1], "seq_lens": [4]},
        {"mode": protocol.MODE_MIXED, "token_ids": [1, 2], "seq_lens": [0], "q_lens": [2]},
        {"dspark_phase": "propose", "token_ids": [1]},
    ]
    h = ServerHandle(_AsyncGateRunner)
    try:
        c = h.client()
        try:
            c.init({"model_path": "/fake/model"})
            assert h.runner()._sync_debug is False and h.runner().async_chain.max_in_flight == 2
            for pl in phases:
                with pytest.raises(protocol.WorkerRequestError, match="async-only"):
                    c.forward(pl)
        finally:
            c.close()
    finally:
        h.close()
    h_dbg = ServerHandle(_AsyncGateRunner)
    try:
        c_dbg = h_dbg.client()
        try:
            with caplog.at_level(logging.WARNING):
                c_dbg.init({protocol.CFG_SYNC_DEBUG: True, "async_max_in_flight": 4, "async_token_subst": True})
            r_dbg = h_dbg.runner()
            assert r_dbg._sync_debug is True and r_dbg.config["async_max_in_flight"] == 1 and r_dbg.config["async_token_subst"] is False and r_dbg.async_chain.max_in_flight == 1
            assert any(protocol.SYNC_DEBUG_LOG_PREFIX in rec.message for rec in caplog.records)
            for pl in phases:
                assert c_dbg.forward(pl)["hidden_states"][2] == [1, 2]
        finally:
            c_dbg.close()
    finally:
        h_dbg.close()
