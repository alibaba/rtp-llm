# -*- coding: utf-8 -*-
"""Integration tests for SpmdCoordinatorRunner init, lockstep RPCs, two-phase probe_ready, and taint recovery."""

from __future__ import annotations

import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

from _test_helpers import ServerHandle
from rtp_llm.tpu import protocol
from rtp_llm.tpu.worker.multi_node_pipeline import _load_runner_class
from rtp_llm.tpu.worker.multi_node_spmd import SpmdCoordinatorRunner
from rtp_llm.tpu.worker.runtime import async_chain as ad
from rtp_llm.tpu.worker.runtime import distributed
from rtp_llm.tpu.worker.server import RunnerBase, WorkerServer


class _SimFuture(ad.DeviceFuture):
    def __init__(self, arr: np.ndarray, ready_ev: threading.Event | None = None) -> None:
        self._arr = arr
        self._ready_ev = ready_ev
        self.device_get_calls = 0

    def is_ready(self) -> bool:
        return True if self._ready_ev is None else self._ready_ev.is_set()

    def block_until_ready(self) -> None:
        if self._ready_ev is not None:
            self._ready_ev.wait(timeout=5.0)

    def device_get(self):
        self.device_get_calls += 1
        return self._arr


def _wire_f32_zero(shape):
    n = int(np.prod(shape))
    return (b"\x00" * (n * 4), "float32", list(shape))


class _LockstepMockRunner(RunnerBase):
    """Unified static RunnerBase double for multi-host SPMD coordinator tests."""

    accepts_kv_tag: bool = True
    forwards_wait_for_completion: bool = False
    init_barrier: threading.Barrier | None = None
    events_lock = threading.Lock()
    events: list = []

    def __init__(
        self,
        config=None,
        *,
        role: str | None = None,
        fail_init: bool = False,
        fail_fetch: bool = False,
        reject_mode: str | None = None,
        on_init=None,
        ready_ev: threading.Event | None = None,
    ) -> None:
        cfg = dict(config or {})
        super().__init__(cfg)
        self.rank = int(cfg.get("jax_process_id", 0))
        self.role = role or f"rank{self.rank}"
        self.init_cfg = cfg
        self.fail_init = fail_init
        self.fail_fetch = fail_fetch
        self.reject_mode = reject_mode
        self.on_init = on_init
        self.ready_ev = ready_ev
        self.closed = False
        self.seq = 0
        self.kv_writes: list = []
        self.kv_reads: list = []
        self.kv_layers_calls: list = []
        self.kv_waits: list = []
        self.futures: list[_SimFuture] = []
        self.fetch_calls = 0
        self.reset_calls = 0

        runner = self

        class _Chain(ad.AsyncForwardChain):
            def fetch(self, handle, *args, **kwargs):
                runner.fetch_calls += 1
                if runner.fail_fetch:
                    raise RuntimeError(f"{runner.role} async fetch failed")
                return super().fetch(handle, *args, **kwargs)

            def try_fetch(self, handle, *args, **kwargs):
                if runner.fail_fetch:
                    raise RuntimeError(f"{runner.role} async try_fetch failed")
                return super().try_fetch(handle, *args, **kwargs)

            def reset(self):
                runner.reset_calls += 1
                return super().reset()

        self.async_chain = _Chain(
            name=f"mock-{self.role}",
            max_in_flight=2,
            dispatch_fn=self._dispatch_async,
        )
        self.spec_pipeline = ad.AsyncSpecPipeline(
            dispatch_fn=self._dispatch_mtp_round,
            max_in_flight=2,
            name=f"mock-spec-{self.role}",
        )

    def _dispatch_async(self, inputs):
        if self.reject_mode == "pre" or inputs.get("reject_peer_pre") and self.role == "peer1":
            raise ad.PreEnqueueError(f"{self.role} pre-enqueue reject")
        if self.reject_mode == "post":
            raise ad.PostEnqueueError(f"{self.role} post-enqueue fail")
        self.seq += 1
        fut = _SimFuture(np.full((1, 2), self.rank + 1, dtype=np.uint16), ready_ev=self.ready_ev)
        self.futures.append(fut)
        return ad.DispatchResult(
            hidden=fut,
            meta=ad.make_forward_meta(1, 1, 2, dtype="bfloat16", mode="decode"),
        )

    def _dispatch_mtp_round(self, inputs):
        with self.events_lock:
            self.events.append(("mtp_round_submit", self.rank))
        if inputs.get("fail_mtp_rank") == self.rank:
            raise ad.PreEnqueueError(f"rank {self.rank} mtp_round_submit reject")
        num_tokens = int(inputs[protocol.MTP_INPUT_NUM_TOKENS])
        acc = inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]
        batch = len(acc)
        draft_ids = np.asarray(
            [[20 + self.rank + i for i in range(num_tokens)] for _ in range(batch)],
            np.int32,
        )
        last_h = np.zeros((batch, 1), np.float32)
        rf = ad.SpecRoundFuture(
            draft_ids_device=draft_ids,
            kv_lens_after=[5] * batch,
            hidden_lens=[len(r) for r in acc],
            hiddens=np.zeros((sum(len(r) for r in acc), 1), np.float32),
            last_hidden=last_h,
            step_hiddens=np.zeros((batch, max(0, num_tokens - 1), 1), np.float32),
            skip_wire_hiddens=False,
        )
        return ad.SpecDispatchResult(
            round_future=rf,
            batch=batch,
            num_tokens=num_tokens,
            device_hidden=last_h,
            device_tokens=draft_ids,
        )

    def init(self) -> None:
        if self.on_init is not None:
            self.on_init(self.role, self.init_cfg)
        with self.events_lock:
            self.events.append(("init_enter", self.rank, dict(self.init_cfg)))
        if self.fail_init or self.init_cfg.get("fail_init_rank") == self.rank:
            raise RuntimeError(f"simulated init failure on {self.role}")
        if self.init_barrier is not None:
            self.init_barrier.wait(timeout=5.0)
        with self.events_lock:
            self.events.append(("init_done", self.rank))

    def state(self):
        return {"rank": self.rank, "role": self.role, "seq": self.seq}

    def forward(self, inputs):
        if inputs.get("fail_rank") == self.rank:
            raise RuntimeError(f"simulated forward failure on rank {self.rank}")
        with self.events_lock:
            self.events.append(("forward", self.rank, list(inputs.get("token_ids", []))))
        return {
            "hidden_states": (b"\x00\x00\x80\x3f\x00\x00\x00\x40", "float32", [1, 2]),
            "rank": self.rank,
            "role": self.role,
        }

    def mtp_propose(self, inputs):
        del inputs
        with self.events_lock:
            self.events.append(("mtp_propose", self.rank))
        return {
            "draft_tokens": [[10, 11]],
            "draft_hiddens": _wire_f32_zero([1, 1, 1]),
            "kv_lens_after": [5],
        }

    def mtp_commit(self, inputs):
        del inputs
        with self.events_lock:
            self.events.append(("mtp_commit", self.rank))
        return {
            "hidden_lens": [1],
            "hiddens": _wire_f32_zero([1, 1]),
            "first_proposal": [12],
            "last_hidden": _wire_f32_zero([1, 1]),
        }

    def mtp_commit_and_propose(self, inputs):
        num_tokens = int(inputs[protocol.MTP_INPUT_NUM_TOKENS])
        with self.events_lock:
            self.events.append(("mtp_commit_and_propose", self.rank, num_tokens))
        return {
            "hidden_lens": [1],
            "hiddens": _wire_f32_zero([1, 1]),
            "first_proposal": [15 + self.rank],
            "last_hidden": _wire_f32_zero([1, 1]),
            "draft_tokens": [[15 + self.rank + i for i in range(num_tokens)]],
            "draft_hiddens": _wire_f32_zero([1, max(0, num_tokens - 1), 1]),
            "kv_lens_after": [6],
        }

    def copy_blocks(self, source_blocks, target_blocks, layers=None):
        del layers
        with self.events_lock:
            self.events.append(("copy_blocks", self.rank, list(source_blocks), list(target_blocks)))
        return {"copied_blocks": len(source_blocks), "completed": True, "rank": self.rank}

    def kv_write(self, blocks, layers, payload, tag=None, wait_for_completion=False):
        self.kv_writes.append((list(blocks), list(layers), tag, bool(wait_for_completion)))
        with self.events_lock:
            self.events.append(("kv_write", self.rank, list(blocks), len(payload), tag))
        return len(payload)

    def kv_read(self, blocks, layers=None, tag=None):
        self.kv_reads.append((list(blocks), list(layers) if layers is not None else None, tag))
        with self.events_lock:
            self.events.append(("kv_read", self.rank, list(blocks), tag))
        return f"data-{tag}" .encode("utf-8") if tag else f"kv-r{self.rank}".encode("utf-8")

    def kv_layers(self, tag=None):
        self.kv_layers_calls.append(tag)
        return [
            types.SimpleNamespace(block_until_ready=lambda: None),
            types.SimpleNamespace(block_until_ready=lambda: None),
        ]

    def kv_wait_ready(self, handles, tag=None):
        self.kv_waits.append((list(handles), tag))
        return None

    def close(self):
        self.closed = True
        with self.events_lock:
            self.events.append(("close", self.rank))


class SpmdCoordinatorRunnerTest(unittest.TestCase):
    def setUp(self):
        _LockstepMockRunner.events = []
        _LockstepMockRunner.init_barrier = None

    def test_alias_concurrent_init_barrier_and_lockstep_rpcs_with_wave86_mtp(self):
        from rtp_llm.tpu.worker.vit.qwen4_vit_runner import Qwen4VitRunner

        self.assertIs(_load_runner_class("spmd"), SpmdCoordinatorRunner)
        self.assertIs(_load_runner_class("qwen4_vit"), Qwen4VitRunner)

        _LockstepMockRunner.init_barrier = threading.Barrier(3)
        dist_cli = {"jax_coordinator_address": "127.0.0.1:8476", "jax_num_processes": 3}
        peers = [ServerHandle(lambda cfg: _LockstepMockRunner(cfg), distributed_cli=dist_cli) for _ in range(2)]
        created_coords: list[SpmdCoordinatorRunner] = []

        def _make_coord(c):
            runner = SpmdCoordinatorRunner(c, local_runner_factory=lambda lc: _LockstepMockRunner(lc))
            created_coords.append(runner)
            return runner

        host_srv = ServerHandle(_make_coord)
        cli = host_srv.client(timeout=5.0)
        dist_calls: list[dict] = []
        try:
            cfg = {
                "inner_runner": "qwen38",
                "jax_coordinator_address": "127.0.0.1:8476",
                "jax_num_processes": 3,
                "jax_process_id": 0,
                "spmd_peer_addrs": [p.addr for p in peers],
                "spmd_coordinator_timeout_s": 10.0,
            }
            with patch.object(
                distributed,
                "ensure_jax_distributed_initialized",
                side_effect=lambda c=None, **kw: dist_calls.append(dict(c or {})),
            ):
                init_ack = cli.init(cfg)
            self.assertEqual(init_ack["runner"], "SpmdCoordinatorRunner")
            self.assertEqual(sorted(int(c["jax_process_id"]) for c in dist_calls), [0, 1, 2])
            init_enters = [e for e in _LockstepMockRunner.events if e[0] == "init_enter"]
            self.assertEqual(sorted(e[1] for e in init_enters), [0, 1, 2])
            for _, rank, peer_cfg in init_enters:
                if rank > 0:
                    self.assertNotIn("spmd_peer_addrs", peer_cfg)
                    self.assertEqual(peer_cfg["jax_process_id"], rank)

            fwd = cli.forward({"token_ids": [1, 2, 3], "mode": "prefill"})
            self.assertEqual(fwd["rank"], 0)
            self.assertEqual(sorted(e[1] for e in _LockstepMockRunner.events if e[0] == "forward"), [0, 1, 2])

            sub = cli.forward_submit({"token_ids": [9]})
            ack = cli.forward_fetch(sub["handle"], block=True, timeout_ms=2000)
            self.assertTrue(ack["ready"] and "hidden_states" in ack)
            self.assertEqual(cli.send_request(protocol.METHOD_FORWARD_RESET)["dropped"], [])

            prop = cli.mtp_propose({
                protocol.MTP_INPUT_SEED_TOKENS: [1],
                protocol.MTP_INPUT_NUM_TOKENS: 2,
                protocol.MTP_INPUT_DRAFT_KV_LENS: [1],
                protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
                protocol.MTP_INPUT_SEED_HIDDENS: _wire_f32_zero([1, 1]),
            })
            self.assertEqual(prop["draft_tokens"], [[10, 11]])
            mtp_in = {
                protocol.MTP_INPUT_ACCEPTED_TOKENS: [[1]],
                protocol.MTP_INPUT_PAIRED_HIDDEN_LENS: [1],
                protocol.MTP_INPUT_PAIRED_HIDDENS: _wire_f32_zero([1, 1]),
                protocol.MTP_INPUT_DRAFT_KV_LENS: [1],
                protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
            }
            self.assertEqual(cli.mtp_commit(mtp_in)["first_proposal"], [12])
            cap = cli.mtp_commit_and_propose({**mtp_in, protocol.MTP_INPUT_NUM_TOKENS: 3})
            self.assertEqual(cap["draft_tokens"], [[15, 16, 17]])
            rsub = cli.mtp_round_submit({**mtp_in, protocol.MTP_INPUT_NUM_TOKENS: 2})
            rfet = cli.mtp_round_fetch(rsub["handle"], block=True, timeout_ms=2000)
            self.assertTrue(rfet["ready"])
            self.assertEqual(rfet["result"]["draft_tokens"], [[20, 21]])
            for op in ("mtp_propose", "mtp_commit", "mtp_commit_and_propose", "mtp_round_submit"):
                self.assertEqual(sorted(e[1] for e in _LockstepMockRunner.events if e[0] == op), [0, 1, 2])

            cli.kv_copy([1, 2], [3, 4], [0])
            self.assertEqual(cli.kv_write([1], [0], b"abc")["written"], 3)
            self.assertEqual(cli.kv_read([1], [0]), b"kv-r0")
            self.assertEqual(cli.state()["state"]["spmd_coordinator"]["peer_count"], 2)
        finally:
            cli.close()
            host_srv.close()
            if created_coords:
                created_coords[0].close()
            for p in peers:
                p.close()
        self.assertEqual(sorted(e[1] for e in _LockstepMockRunner.events if e[0] == "close"), [0, 1, 2])

    def test_spmd_init_catch22_barrier_peer_failure_and_pre_barrier_crash_fast_cleanup(self):
        # 1. Catch-22 barrier: rank 0 and peer 1 enter distributed init concurrently without deadlock
        barrier = threading.Barrier(2, timeout=4.0)
        init_order: list = []
        dist_done = {"ok": False}

        def _fake_ensure(cfg):
            barrier.wait()
            dist_done["ok"] = True
            init_order.append(("dist", int(cfg.get("jax_process_id", 0))))

        peer_srv = ServerHandle(lambda cfg: _LockstepMockRunner(cfg, role="peer1"), distributed_cli={})
        local_ok = _LockstepMockRunner(
            role="rank0", on_init=lambda role, cfg: init_order.append(("local_init", dist_done["ok"]))
        )
        coord_srv = WorkerServer(
            host="127.0.0.1",
            port=0,
            runner_factory=lambda cfg: SpmdCoordinatorRunner(cfg, local_runner_factory=lambda lc: local_ok),
            distributed_cli={},
        )
        try:
            with patch.object(distributed, "ensure_jax_distributed_initialized", _fake_ensure), patch.object(
                distributed, "is_distributed_initialized", lambda: dist_done["ok"]
            ):
                res = coord_srv._m_init({
                    "config": {
                        "model_dir": "/tmp/m",
                        "spmd_peer_addrs": [f"127.0.0.1:{peer_srv.port}"],
                        "spmd_world_size": 2,
                        "jax_coordinator_address": "127.0.0.1:9999",
                        "jax_num_processes": 2,
                        "jax_process_id": 0,
                    }
                })
                self.assertIn("runner", res)
                self.assertTrue(dist_done["ok"] and ("local_init", True) in init_order)
        finally:
            coord_srv.shutdown()
            peer_srv.close()

        # 2. Pre-barrier peer crash fails fast even when surviving peers are blocked in barrier, closing local + peers
        dist_barrier = threading.Barrier(4, timeout=5.0)
        peer1_done = threading.Event()

        def _rank_crash(cfg):
            pid = int(cfg.get("jax_process_id", 0))
            if pid == 2:
                raise RuntimeError("peer2 immediate pre-barrier crash")
            dist_barrier.wait(timeout=5.0)

        peers = [
            ServerHandle(
                lambda cfg, r=idx: _LockstepMockRunner(
                    cfg, role=f"peer{r}", on_init=(lambda *_: peer1_done.set()) if r == 1 else None
                ),
                distributed_cli={},
            )
            for idx in range(1, 4)
        ]
        local_runners: list[_LockstepMockRunner] = []
        coord = SpmdCoordinatorRunner(
            {
                "spmd_peer_addrs": [p.addr for p in peers],
                "jax_num_processes": 4,
                "jax_coordinator_address": "127.0.0.1:8476",
                "spmd_coordinator_timeout_s": 5.0,
            },
            local_runner_factory=lambda lc: local_runners.append(_LockstepMockRunner(lc, role="rank0")) or local_runners[-1],
        )
        try:
            with patch.object(distributed, "ensure_jax_distributed_initialized", _rank_crash):
                t0 = time.monotonic()
                with self.assertRaises(Exception) as ctx:
                    coord.init()
                self.assertLess(time.monotonic() - t0, 1.5)
                self.assertIn("peer2 immediate pre-barrier crash", str(ctx.exception))
                self.assertTrue(local_runners[0].closed)
                self.assertEqual(coord._clients, [])
        finally:
            dist_barrier.abort()
            coord.close()
            for p in peers:
                p.close()

    def test_tagged_kv_rpcs_wait_for_completion_and_kv_layers_wait_ready(self):
        peer_runner = _LockstepMockRunner(role="peer1")
        local_runner = _LockstepMockRunner(role="rank0")
        peer_srv = ServerHandle(lambda cfg: peer_runner, distributed_cli={})
        coord_srv = ServerHandle(
            lambda cfg: SpmdCoordinatorRunner(cfg, local_runner_factory=lambda lc: local_runner),
            distributed_cli={},
        )
        cli = coord_srv.client(timeout=5.0)
        try:
            with patch.object(distributed, "ensure_jax_distributed_initialized", lambda cfg: None):
                cli.init({"spmd_peer_addrs": [peer_srv.addr], "jax_num_processes": 2})

                res_nowait = cli.kv_write([1], [0], b"abc", tag="gdn_state", wait_for_completion=False)
                self.assertEqual(res_nowait, {"written": 3, "bytes": 3})
                self.assertEqual(local_runner.kv_layers_calls, [])
                self.assertEqual(peer_runner.kv_layers_calls, [])

                res_wait = cli.kv_write([1, 2], [0], b"kv-bytes", tag="ple", wait_for_completion=True)
                self.assertEqual(res_wait, {"written": 8, "bytes": 8, "completed": True})
                self.assertEqual(local_runner.kv_writes[-1], ([1, 2], [0], "ple", False))
                self.assertEqual(peer_runner.kv_writes[-1], ([1, 2], [0], "ple", False))
                self.assertEqual(local_runner.kv_layers_calls, ["ple"])
                self.assertEqual(peer_runner.kv_layers_calls, ["ple"])

                r_res = cli.kv_read([1, 2], [0], tag="ple")
                self.assertEqual(r_res, b"data-ple")
                self.assertEqual(local_runner.kv_reads, [([1, 2], [0], "ple")])
                self.assertEqual(peer_runner.kv_reads, [([1, 2], [0], "ple")])

                coord = coord_srv.server._runner
                self.assertEqual(len(coord.kv_layers(tag="ple")), 2)
                self.assertIsNone(coord.kv_wait_ready(["h1"], tag="ple"))
                self.assertEqual(local_runner.kv_waits, [(["h1"], "ple")])
        finally:
            cli.close()
            coord_srv.close()
            peer_srv.close()

    def test_two_phase_probe_ready_nonblocking_try_fetch_and_spec_reset(self):
        # R1-P0-5: Phase 1 probe_ready avoids invoking collective fetch while peer is not ready
        rank0_ev = threading.Event()
        peer1_ev = threading.Event()
        rank0_ev.set()
        peer_runner = _LockstepMockRunner(role="peer1", ready_ev=peer1_ev)
        local_runner = _LockstepMockRunner(role="rank0", ready_ev=rank0_ev)
        peer_srv = ServerHandle(lambda cfg: peer_runner, distributed_cli={})
        coord = SpmdCoordinatorRunner(
            {"spmd_peer_addrs": [peer_srv.addr], "jax_num_processes": 2},
            local_runner_factory=lambda lc: local_runner,
        )
        try:
            with patch.object(distributed, "ensure_jax_distributed_initialized", lambda cfg: None):
                coord.init()
                handle = coord.forward_submit({"token_ids": [1]})
                not_ready = coord.async_chain.try_fetch(handle)
                self.assertFalse(not_ready["ready"])
                self.assertEqual(local_runner.fetch_calls, 0)
                self.assertEqual(peer_runner.fetch_calls, 0)

                peer1_ev.set()
                ready = coord.async_chain.try_fetch(handle)
                self.assertTrue(ready["ready"])
                self.assertEqual(local_runner.fetch_calls, 1)
                self.assertEqual(peer_runner.fetch_calls, 1)

                # _SpmdSpecPipelineProxy.reset() forwards METHOD_FORWARD_RESET to peers
                before_peer_resets = peer_runner.reset_calls
                coord.spec_pipeline.reset()
                self.assertEqual(peer_runner.reset_calls, before_peer_resets + 1)

                # Fetch error cleans proxy handle maps
                peer_runner.fail_fetch = True
                h_err = coord.forward_submit({"token_ids": [2]})
                with self.assertRaises(Exception):
                    coord.forward_fetch(h_err)
                proxy = coord._async_proxy
                self.assertEqual(proxy._peer_handles, {})
                self.assertEqual(proxy._ready_peers, {})
                self.assertEqual(proxy._ready_local, {})
        finally:
            coord.close()
            peer_srv.close()

    def test_partial_submit_first_exception_taint_and_server_reinit_recovery(self):
        # R1-P1-1: FIRST_EXCEPTION partial submit drains handles, taints coord, and WorkerServer re-init recovers
        for reject_mode in ("pre", "post"):
            local_r = _LockstepMockRunner(role="rank0")
            peer1_r = _LockstepMockRunner(role="peer1")
            peer2_r = _LockstepMockRunner(role="peer2", reject_mode=reject_mode)
            p1 = ServerHandle(lambda cfg: peer1_r, distributed_cli={})
            p2 = ServerHandle(lambda cfg: peer2_r, distributed_cli={})
            coord = SpmdCoordinatorRunner(
                {"spmd_peer_addrs": [p1.addr, p2.addr], "jax_num_processes": 3},
                local_runner_factory=lambda lc: local_r,
            )
            try:
                with patch.object(distributed, "ensure_jax_distributed_initialized", lambda cfg: None):
                    coord.init()
                    with self.assertRaises(protocol.WorkerRemoteError):
                        coord.forward_submit({"token_ids": [1]})
                    self.assertEqual(local_r.async_chain.pending_snapshot(), [])
                    self.assertEqual(peer1_r.async_chain.pending_snapshot(), [])
                    self.assertTrue(coord._tainted)
                    for fn in (
                        lambda: coord.forward_submit({"token_ids": [2]}),
                        lambda: coord.forward_fetch(1),
                        lambda: coord.forward({"token_ids": [2]}),
                        lambda: coord.mtp_propose({"seed_tokens": [1]}),
                        lambda: coord.mtp_commit_and_propose({"accepted_tokens": [[1]]}),
                    ):
                        with self.assertRaises(RuntimeError):
                            fn()
                    self.assertEqual(coord.forward_reset()["dropped"], [])
                    self.assertTrue(coord._tainted)
            finally:
                coord.close()
                p1.close()
                p2.close()

        # WorkerServer re-init after taint closes old rank-0 first, clears taint, and restores RPCs
        lifecycle: list[tuple[str, str]] = []

        def _make_tracked(role: str):
            r = _LockstepMockRunner(role=role)
            orig_init, orig_close = r.init, r.close

            def _ti():
                lifecycle.append((role, "init"))
                orig_init()

            def _tc():
                lifecycle.append((role, "close"))
                orig_close()

            r.init = _ti
            r.close = _tc
            return r

        peer_srv = ServerHandle(lambda cfg: _make_tracked("peer1"), distributed_cli={})
        coord_srv = ServerHandle(
            lambda cfg: SpmdCoordinatorRunner(cfg, local_runner_factory=lambda lc: _make_tracked("rank0")),
            distributed_cli={},
        )
        cfg = {
            "spmd_peer_addrs": [peer_srv.addr],
            "jax_num_processes": 2,
            "jax_coordinator_address": "127.0.0.1:8476",
            "spmd_coordinator_timeout_s": 5.0,
        }
        cli = coord_srv.client(timeout=5.0)
        try:
            with patch.object(distributed, "ensure_jax_distributed_initialized", lambda c: None):
                ack1 = cli.init(cfg)
                self.assertFalse(ack1["state"]["spmd_coordinator"]["tainted"])
                with self.assertRaises(protocol.WorkerRemoteError):
                    cli.forward_submit({"token_ids": [1], "reject_peer_pre": True})
                self.assertTrue(cli.state()["state"]["spmd_coordinator"]["tainted"])

                ack2 = cli.init(cfg)
                self.assertFalse(ack2["state"]["spmd_coordinator"]["tainted"])
                self.assertEqual(
                    [ev for ev in lifecycle if ev[0] == "rank0"],
                    [("rank0", "init"), ("rank0", "close"), ("rank0", "init")],
                )
                self.assertEqual(cli.forward({"token_ids": [1, 2], "mode": "prefill"})["role"], "rank0")
                sub = cli.forward_submit({"token_ids": [3]})
                self.assertTrue(cli.forward_fetch(sub["handle"], block=True, timeout_ms=2000)["ready"])
        finally:
            cli.close()
            coord_srv.close()
            peer_srv.close()


if __name__ == "__main__":
    unittest.main()
