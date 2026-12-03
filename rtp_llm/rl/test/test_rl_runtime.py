"""Pure-CPU unit tests for the unified ``rtp_llm.rl`` runtime package."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import grpc

from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2 as pb
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2_grpc as rpc
from rtp_llm.rl.control_client import ControlRpcClient, ControlRpcError
from rtp_llm.rl.engine_client import RlEngineClient, UpdateTxn
from rtp_llm.rl.env import build_native_environment
from rtp_llm.rl.process_manager import LaunchConfig, NodeProcessManager
from rtp_llm.rl.token_client import TokenResult, TokenSamplingParams
from rtp_llm.rl.topology import BackendTopology, replica_rank_layout, validate_manifests


def _gpu_uuid(idx: int) -> str:
    return f"GPU-{uuid.UUID(int=idx + 1)}"


def _make_manifests(
    topo: BackendTopology,
    incarnation: str,
    *,
    names: tuple[str, ...] = ("model.embed_tokens.weight", "lm_head.weight"),
) -> list[dict]:
    rows = []
    for member in topo.members:
        rows.append(
            {
                "world_rank": member.world_rank,
                "world_size": topo.world_size,
                "tp_rank": member.tp_rank,
                "tp_size": topo.tp_size,
                "dp_rank": member.dp_rank,
                "dp_size": topo.dp_size,
                "ep_rank": member.ep_rank,
                "ep_size": topo.ep_size,
                "is_request_entry": member.is_request_entry,
                "owner_ip": member.host,
                "gpu_uuid": _gpu_uuid(member.world_rank),
                "incarnation": incarnation,
                "names": list(names),
            }
        )
    return rows


class _FakeRlRankService(rpc.RpcServiceServicer):
    def __init__(
        self,
        world_rank: int,
        tp_size: int,
        dp_size: int,
        ep_size: int,
        *,
        kv_bytes: int,
        applied_multiplier: int = 1,
    ):
        self.world_rank = world_rank
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.ep_size = ep_size
        self.world_size = tp_size * dp_size
        self.kv_bytes_full = kv_bytes
        self.applied_multiplier = applied_multiplier
        self.phase = "running"
        self.model_version = "init:0"
        self.update_id = ""
        self.global_step = 0
        self.received_weights = 0
        self.applied_weights = 0
        self.kv_ready = True
        self.weights_ready = True
        self.status_calls = 0
        self.fail_next = False
        self.drift_kv_on_next_status = False
        self.profile_requests = []
        self.fail_profile = False
        self.last_trim = (0, 0, 0)

    async def StartProfile(self, request, context):
        if self.fail_profile:
            await context.abort(grpc.StatusCode.INTERNAL, "injected profile failure")
        self.profile_requests.append(
            (
                request.trace_name,
                request.start_step,
                request.num_steps,
                request.enable_all_rank,
            )
        )
        return pb.EmptyPB()

    async def RlControl(self, request, context):
        self.last_trim = (0, 0, 0)
        if self.fail_next:
            self.fail_next = False
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "injected timeout")
        if request.operation == pb.RlControlRequestPB.STATUS:
            self.status_calls += 1
            if self.drift_kv_on_next_status:
                self.drift_kv_on_next_status = False
                self.kv_bytes_full += 4096
        elif request.operation == pb.RlControlRequestPB.PAUSE:
            self.phase = "paused"
        elif request.operation == pb.RlControlRequestPB.SLEEP:
            self.phase = "paused"
            self.last_trim = (
                3 * 1024 * 1024 + self.world_rank,
                1024 * 1024,
                1000 + self.world_rank,
            )
            self.kv_ready = False
            self.weights_ready = False
        elif request.operation == pb.RlControlRequestPB.WAKE_UP:
            if "kv_cache" in request.memory_tags:
                self.kv_ready = True
        elif request.operation == pb.RlControlRequestPB.RESUME:
            self.phase = "running"
        elif request.operation == pb.RlControlRequestPB.BEGIN_UPDATE:
            self.phase = "updating"
            self.update_id = f"step:{request.global_step}"
            self.received_weights = 0
            self.applied_weights = 0
        elif request.operation == pb.RlControlRequestPB.WRITE_WEIGHT:
            self.received_weights += 1
        elif request.operation == pb.RlControlRequestPB.COMMIT_UPDATE:
            self.phase = "paused"
            self.model_version = self.update_id
            self.update_id = ""
            self.global_step += 1
            self.applied_weights = self.received_weights * self.applied_multiplier
            self.weights_ready = True

        return pb.RlControlResponsePB(
            protocol_version=3,
            phase=self.phase,
            model_version=self.model_version,
            update_id=self.update_id,
            global_step=self.global_step,
            tp_rank=self.world_rank % self.tp_size,
            tp_size=self.tp_size,
            world_rank=self.world_rank,
            world_size=self.world_size,
            dp_rank=self.world_rank // self.tp_size,
            dp_size=self.dp_size,
            ep_rank=self.world_rank % self.ep_size,
            ep_size=self.ep_size,
            received_weights=self.received_weights,
            applied_weights=self.applied_weights,
            quiescent=self.phase != "running",
            kv_cache_ready=self.kv_ready,
            kv_cache_bytes=self.kv_bytes_full if self.kv_ready else 0,
            weights_ready=self.weights_ready and self.phase != "updating",
            released_vmm_bytes=0 if self.weights_ready else 1024 * 1024,
            sleep_trim_reserved_before_bytes=self.last_trim[0],
            sleep_trim_reserved_after_bytes=self.last_trim[1],
            sleep_trim_wall_ns=self.last_trim[2],
        )


class _FakeSupervisor:
    def __init__(self, topo: BackendTopology, node_index: int):
        self.topo = topo
        self.node_index = node_index
        self.terminated_incarnations: list[str | None] = []

    async def start(self, incarnation: str) -> dict:
        manifests = [
            row
            for row in _make_manifests(self.topo, incarnation)
            if row["world_rank"]
            in self.topo.node_groups[self.node_index]["world_ranks"]
        ]
        return {
            "passed": True,
            "node_index": self.node_index,
            "incarnation": incarnation,
            "manifests": manifests,
        }

    async def terminate(self, expected_incarnation: str | None = None) -> dict:
        self.terminated_incarnations.append(expected_incarnation)
        return {
            "process_tree_terminated": True,
            "incarnation": expected_incarnation,
            "node_index": self.node_index,
        }


class _FakeTokenClient:
    def __init__(
        self, address: str, *, eos_token_ids=(), delay_s: float = 0.0, **kwargs
    ):
        self.address = address
        self.eos_token_ids = set(eos_token_ids)
        self.delay_s = delay_s
        self.calls: list[tuple[int, list[int], str | None]] = []
        self.fail_next = False
        self.active = 0
        self.max_concurrent = 0
        self.step_ref = [0]

    async def generate(
        self,
        request_id: int,
        token_ids: list[int],
        params: TokenSamplingParams,
        *,
        expected_version: str | None = None,
    ) -> TokenResult:
        self.calls.append((request_id, list(token_ids), expected_version))
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("injected token rpc failure")
            return TokenResult(
                token_ids=[42, 43],
                log_probs=[-0.1, -0.2],
                finish_reason="stop",
                logprobs_mode="raw_logprobs",
                model_version=expected_version or "init:0",
                global_step=self.step_ref[0],
                total_reuse_len=min(len(token_ids), 2),
                local_reuse_len=min(len(token_ids), 2),
                prefix_len=min(len(token_ids), 2),
                wait_time_us=1500,
                first_token_cost_time_us=12000,
                cost_time_us=22000,
                iter_count=2,
                has_raw_logprobs=True,
            )
        finally:
            self.active -= 1

    async def close(self) -> None:
        return None


class RlTopologyAndEnvTest(unittest.TestCase):
    def test_clean_import_has_no_torch_or_verl_dependency(self):
        import os

        repo_root = Path(__file__).resolve().parents[3]
        py_path = os.pathsep.join([str(repo_root), *[p for p in sys.path if p]])
        code = (
            "import sys, rtp_llm.rl as rl; "
            "assert 'torch' not in sys.modules; "
            "assert 'rtp_llm.ops' not in sys.modules; "
            "assert 'verl' not in sys.modules; "
            "assert hasattr(rl, 'RlEngineClient'); "
            "topo = rl.BackendTopology(replica_id=0, tp_size=2, dp_size=2, ep_size=4, gpu_ids=('0','1','2','3'), start_port=24000); "
            "assert [m.world_rank for m in topo.entry_members] == [0, 2]; "
            "assert 'torch' not in sys.modules; "
            "assert 'rtp_llm.ops' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": py_path},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_dp8_tp1_ep8_and_multinode_topology(self):
        dp8 = BackendTopology(
            replica_id=0,
            tp_size=1,
            dp_size=8,
            ep_size=8,
            gpu_ids=tuple(str(i) for i in range(8)),
            start_port=24000,
        )
        self.assertEqual(dp8.world_size, 8)
        self.assertEqual([m.world_rank for m in dp8.entry_members], list(range(8)))
        self.assertEqual([m.dp_rank for m in dp8.members], list(range(8)))
        self.assertEqual([m.tp_rank for m in dp8.members], [0] * 8)

        tp8 = BackendTopology(
            replica_id=1,
            tp_size=8,
            dp_size=1,
            ep_size=8,
            gpu_ids=tuple(str(i) for i in range(8)),
            start_port=25000,
        )
        self.assertEqual([m.world_rank for m in tp8.entry_members], [0])

        multinode = BackendTopology(
            replica_id=0,
            tp_size=2,
            dp_size=4,
            ep_size=8,
            gpu_ids=("0", "1", "2", "3", "0", "1", "2", "3"),
            rank_hosts=("10.0.0.1",) * 4 + ("10.0.0.2",) * 4,
            start_port=24000,
            rank_port_stride=9,
        )
        self.assertEqual([m.world_rank for m in multinode.entry_members], [0, 2, 4, 6])
        # Node 1 local_rank 0 reuses start_port + 1 (not world_rank * stride).
        self.assertEqual(multinode.members[0].control_address, "10.0.0.1:24001")
        self.assertEqual(multinode.members[4].control_address, "10.0.0.2:24001")

        layout = replica_rank_layout(
            global_rank=11, global_world_size=16, tp_size=1, dp_size=8
        )
        self.assertEqual(layout["replica_id"], 1)
        self.assertEqual(layout["replica_world_rank"], 3)
        self.assertEqual(layout["dp_rank"], 3)
        self.assertEqual(layout["tp_rank"], 0)

        # Verify BackendTopology matches canonical RankLayout + WorkerInfo math.
        from rtp_llm.distribute.rank_layout import RankLayout
        from rtp_llm.distribute.worker_info import WorkerInfo

        ref_layout = RankLayout(world_size=8, pp_size=1, dp_size=4, tp_size=2)
        ref_coord = ref_layout.coord_of(5)
        m5 = multinode.members[5]
        self.assertEqual(m5.tp_rank, ref_coord.tp)
        self.assertEqual(m5.dp_rank, ref_coord.dp)
        self.assertEqual(m5.ep_rank, ref_layout.ep_rank_of(5, 8))
        ref_worker = WorkerInfo(
            ip="10.0.0.2",
            local_rank=1,
            world_rank=5,
            name="test",
            server_port=24000,
            worker_info_port_num=9,
        )
        self.assertEqual(
            m5.control_address, f"{ref_worker.ip}:{ref_worker.rpc_server_port}"
        )
        self.assertEqual(m5.http_health_port, ref_worker.http_port)

    def test_validate_manifests_contract(self):
        topo = BackendTopology(
            replica_id=0,
            tp_size=1,
            dp_size=2,
            ep_size=2,
            gpu_ids=("0", "1"),
            start_port=24000,
        )
        manifests = _make_manifests(topo, "inc-1")
        by_rank, names, entries = validate_manifests(manifests, topo, "inc-1")
        self.assertEqual(sorted(by_rank), [0, 1])
        self.assertEqual(names, {"model.embed_tokens.weight", "lm_head.weight"})
        self.assertEqual(entries, [0, 1])

        bad_inc = _make_manifests(topo, "inc-1")
        bad_inc[1]["incarnation"] = "inc-other"
        with self.assertRaisesRegex(ValueError, "incarnation"):
            validate_manifests(bad_inc, topo, "inc-1")

        bad_gpu = _make_manifests(topo, "inc-1")
        bad_gpu[1]["gpu_uuid"] = bad_gpu[0]["gpu_uuid"]
        with self.assertRaisesRegex(ValueError, "distinct physical GPUs"):
            validate_manifests(bad_gpu, topo, "inc-1")

    def test_build_native_environment_allowlist(self):
        topo = BackendTopology(
            replica_id=0,
            tp_size=1,
            dp_size=2,
            ep_size=2,
            gpu_ids=("0", "1"),
            start_port=24000,
        )
        base = {
            "PATH": "/usr/bin",
            "RANK": "7",
            "WORLD_SIZE": "64",
            "MASTER_ADDR": "10.1.1.1",
            "PYTHONPATH": "/bad/trainer",
            "CUDNN_HOME": "/bad/cudnn",
            "NCCL_DEBUG": "WARN",
            "DG_JIT_CACHE_DIR": "/tmp/dg",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,pinned_max_round_threshold_mb:32,max_split_size_mb:512",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "UNRELATED_TRAINER_SECRET": "drop-me",
        }
        env = build_native_environment(
            base,
            topo,
            0,
            "inc-42",
            model_path="/models/qwen",
            manifest_dir="/tmp/m",
        )
        self.assertEqual(env["NCCL_DEBUG"], "WARN")
        self.assertEqual(env["DG_JIT_CACHE_DIR"], "/tmp/dg")
        # Serving keeps plain cudaMalloc segments so frozen MoE weights stay
        # exportable through CUDA IPC; other allocator settings pass through.
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "max_split_size_mb:512")
        self.assertNotIn("PYTORCH_ALLOC_CONF", env)
        self.assertEqual(env["RTP_DP_SIZE"], "2")
        self.assertEqual(env["RTP_TP_SIZE"], "1")
        self.assertEqual(env["RTP_LLM_RL_RUN_ID"], "inc-42")
        for forbidden in (
            "RANK",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "PYTHONPATH",
            "CUDNN_HOME",
            "UNRELATED_TRAINER_SECRET",
        ):
            self.assertNotIn(forbidden, env)

        # extra_env carries scheduler switches verbatim but cannot re-enable
        # expandable segments for the serving process.
        env = build_native_environment(
            {"PATH": "/usr/bin"},
            topo,
            0,
            "inc-42",
            model_path="/models/qwen",
            manifest_dir="/tmp/m",
            extra_env={
                "PDFUSION_CADENCE_ADAPTIVE": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        )
        self.assertEqual(env["PDFUSION_CADENCE_ADAPTIVE"], "1")
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", env)


class RlControlAndControllerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model_dir = Path(self.tmp.name) / "model"
        self.model_dir.mkdir()
        (self.model_dir / "config.json").write_text(
            json.dumps(
                {
                    "vocab_size": 1000,
                    "eos_token_id": [99],
                    "num_hidden_layers": 8,
                    "num_experts_per_tok": 8,
                }
            )
        )
        # TP1/DP4/EP4 replica with intentionally different per-rank kv_cache_bytes & applied_weights.
        self.services = [
            _FakeRlRankService(
                rank,
                tp_size=1,
                dp_size=4,
                ep_size=4,
                kv_bytes=1024 * (rank + 1),
                applied_multiplier=rank + 1,
            )
            for rank in range(4)
        ]
        self.servers = []
        self.addresses = []
        for svc in self.services:
            server = grpc.aio.server()
            rpc.add_RpcServiceServicer_to_server(svc, server)
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            self.servers.append(server)
            self.addresses.append(f"127.0.0.1:{port}")

        self.topo = BackendTopology(
            replica_id=0,
            tp_size=1,
            dp_size=4,
            ep_size=4,
            gpu_ids=("0", "1", "2", "3"),
            start_port=24000,
        )

    async def asyncTearDown(self):
        await asyncio.gather(*(s.stop(0) for s in self.servers))
        self.tmp.cleanup()

    async def test_control_client_per_rank_local_fields_and_drift_detection(self):
        client = ControlRpcClient(
            self.addresses,
            timeout=2.0,
            topology=self.topo.control_topology_dict(),
        )
        try:
            replies = await client.status()
            self.assertEqual(
                [r.kv_cache_bytes for r in replies], [1024, 2048, 3072, 4096]
            )

            # Different applied_weights per rank (e.g. heterogeneous EP shards) must be accepted.
            await client.pause()
            await client.begin_update(global_step=1, max_buffer_bytes=1024)
            await client.push_weight("model.embed_tokens.weight", [b"ipc"] * 4)
            committed = await client.commit_update()
            self.assertEqual([r.applied_weights for r in committed], [1, 2, 3, 4])

            # Unexpected per-rank kv_cache_bytes drift on STATUS must fail-closed.
            self.services[2].drift_kv_on_next_status = True
            with self.assertRaisesRegex(ControlRpcError, "KV capacity changed"):
                await client.status()
        finally:
            await client.close()

    async def test_controller_zero_hot_path_status_dp_routing_and_txn_guards(self):
        supervisor = _FakeSupervisor(self.topo, 0)
        token_clients: dict[str, _FakeTokenClient] = {}
        shared_step = [0]

        def make_control(_addresses, **kwargs):
            return ControlRpcClient(self.addresses, **kwargs)

        def make_token(address, **kwargs):
            client = _FakeTokenClient(address, delay_s=0.02, **kwargs)
            client.step_ref = shared_step
            token_clients[address] = client
            return client

        controller = RlEngineClient(
            self.topo,
            [supervisor],
            model_path=str(self.model_dir),
            vmm_sleep_level=2,
            control_timeout_s=2.0,
            control_client_factory=make_control,
            token_client_factory=make_token,
        )
        info = await controller.start()
        self.assertEqual(info["entry_ranks"], [0, 1, 2, 3])
        self.assertEqual([s.status_calls for s in self.services], [1, 1, 1, 1])

        # Sticky session_id routes to the same DP rank; distinct sessions spread across DP ranks.
        _, m1 = await controller.generate(
            "r1", prompt_ids=[1, 2], sampling_params={}, session_id="sess-A"
        )
        _, m2 = await controller.generate(
            "r2", prompt_ids=[1, 2], sampling_params={}, session_id="sess-A"
        )
        self.assertEqual(m1["entry_world_rank"], m2["entry_world_rank"])
        self.assertEqual(m1["global_steps"], 0)

        results = await asyncio.gather(
            *[
                controller.generate(
                    f"c{i}", prompt_ids=[1, 2], sampling_params={}, session_id=f"s-{i}"
                )
                for i in range(4)
            ]
        )
        chosen_ranks = {meta["entry_world_rank"] for _, meta in results}
        self.assertEqual(chosen_ranks, {0, 1, 2, 3})
        # Zero STATUS RPCs were issued on the hot generate() path!
        self.assertEqual([s.status_calls for s in self.services], [1, 1, 1, 1])

        # Failed generate() must still release inflight counter cleanly.
        first_client = token_clients[self.topo.members[0].control_address]
        first_client.fail_next = True
        with self.assertRaisesRegex(RuntimeError, "injected token rpc failure"):
            await controller.generate(
                "bad", prompt_ids=[1], sampling_params={}, session_id="sess-A"
            )
        self.assertTrue(all(v == 0 for v in controller._inflight.values()))

        # VMM sleep -> wake weights -> Refit txn (stale token rejected!) -> commit -> wake kv.
        await controller.sleep()
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            await controller.generate("blocked", prompt_ids=[1], sampling_params={})

        await controller.wake_up(tags=("weights",))
        txn = await controller.begin_update(global_step=1, max_buffer_bytes=1024)
        stale_txn = UpdateTxn(
            incarnation="wrong-inc", update_id=txn.update_id, global_step=1
        )
        with self.assertRaisesRegex(ControlRpcError, "stale or mismatched"):
            await controller.push_weight(stale_txn, "w", [b"x"] * 4)
        with self.assertRaisesRegex(ControlRpcError, "stale or mismatched"):
            await controller.commit_update(stale_txn)

        await controller.push_weight(txn, "model.embed_tokens.weight", [b"ipc"] * 4)
        commit_info = await controller.commit_update(txn)
        shared_step[0] = 1
        self.assertEqual(commit_info["global_step"], 1)
        self.assertEqual(commit_info["applied_weights_by_rank"], [1, 2, 3, 4])

        await controller.wake_up(
            tags=("kv_cache",),
            expected_step=1,
            expected_version=commit_info["model_version"],
        )
        _, m3 = await controller.generate(
            "after", prompt_ids=[1, 2], sampling_params={}
        )
        self.assertEqual(m3["global_steps"], 1)

        # Mismatched expected_incarnation on shutdown must NOT poison or kill a live controller.
        bad_shutdown = await controller.shutdown(expected_incarnation="wrong-inc")
        self.assertFalse(bad_shutdown["process_tree_terminated"])
        self.assertTrue(bad_shutdown["incarnation_mismatch"])
        self.assertFalse(controller.poisoned)
        self.assertEqual(supervisor.terminated_incarnations, [])

        # Partial-rank control timeout poisons controller and refuses future generate()/commit().
        self.services[3].fail_next = True
        with self.assertRaises(ControlRpcError):
            await controller.sleep()
        self.assertTrue(controller.poisoned)
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            await controller.generate("post-poison", prompt_ids=[1], sampling_params={})

        receipt = await controller.shutdown(expected_incarnation=controller.incarnation)
        self.assertTrue(receipt["process_tree_terminated"])
        self.assertEqual(supervisor.terminated_incarnations, [controller.incarnation])

    async def test_bounded_sticky_overflow_token_weighted_routing_and_step_metrics(
        self,
    ):
        supervisor = _FakeSupervisor(self.topo, 0)
        shared_step = [0]

        def make_control(_addresses, **kwargs):
            return ControlRpcClient(self.addresses, **kwargs)

        def make_token(address, **kwargs):
            client = _FakeTokenClient(address, delay_s=0.05, **kwargs)
            client.step_ref = shared_step
            return client

        controller = RlEngineClient(
            self.topo,
            [supervisor],
            model_path=str(self.model_dir),
            vmm_sleep_level=0,
            sticky_max_imbalance=1,
            control_timeout_s=2.0,
            control_client_factory=make_control,
            token_client_factory=make_token,
        )
        await controller.start()

        # 5 concurrent requests sharing ONE session_id with sticky_max_imbalance=1:
        # first 2 hit primary sticky rank (0 -> inflight 1, 1-0<=1 -> inflight 2),
        # remaining 3 must overflow to other DP ranks instead of piling on rank 0.
        burst = await asyncio.gather(
            *[
                controller.generate(
                    f"b-{i}",
                    prompt_ids=[1, 2, 3, 4],
                    sampling_params={},
                    session_id="hot-session",
                )
                for i in range(5)
            ]
        )
        ranks = [meta["entry_world_rank"] for _, meta in burst]
        self.assertGreater(len(set(ranks)), 1)
        self.assertEqual(sum(1 for _, m in burst if m["sticky_overflow"]), 3)
        self.assertTrue(all(v == 0 for v in controller._inflight.values()))
        self.assertTrue(all(v == 0 for v in controller._inflight_tokens.values()))

        # Token-weighted tie-breaking: when inflight counts tie, pick rank with fewer inflight tokens.
        controller._inflight = {0: 1, 1: 1, 2: 1, 3: 1}
        controller._inflight_tokens = {0: 4000, 1: 2000, 2: 100, 3: 3000}
        controller._rr_cursor = 0
        chosen, hit, overflow = controller._select_entry_locked("brand-new-session")
        self.assertEqual(chosen, 2)
        self.assertFalse(hit)
        self.assertFalse(overflow)
        controller._inflight = {r: 0 for r in controller._entry_ranks}
        controller._inflight_tokens = {r: 0 for r in controller._entry_ranks}

        # Step metrics aggregate prefix reuse, DP balance, sticky counters, and latency percentiles.
        metrics = controller.get_step_metrics(reset=True)
        self.assertEqual(metrics["requests"], 5)
        self.assertEqual(metrics["prompt_tokens"], 20)
        self.assertEqual(metrics["total_reuse_tokens"], 10)
        self.assertAlmostEqual(metrics["prefix_cache_hit_rate"], 0.5)
        self.assertEqual(metrics["sticky_overflows"], 3)
        self.assertAlmostEqual(metrics["wait_ms_p50"], 1.5)
        self.assertAlmostEqual(metrics["ttft_ms_p50"], 12.0)
        self.assertAlmostEqual(metrics["tpot_ms_p50"], 10.0)
        self.assertGreaterEqual(metrics["dp_request_imbalance_ratio"], 1.0)
        # After reset=True, counters start fresh.
        empty_metrics = controller.get_step_metrics(reset=False)
        self.assertEqual(empty_metrics["requests"], 0)
        self.assertEqual(empty_metrics["prefix_cache_hit_rate"], 0.0)

        await controller.shutdown(expected_incarnation=controller.incarnation)

    async def test_supervisor_terminate_checks_incarnation_before_signaling(self):
        topo = BackendTopology(
            replica_id=0,
            tp_size=1,
            dp_size=2,
            ep_size=2,
            gpu_ids=("0", "1"),
            start_port=24000,
            rank_port_stride=12,
        )
        self.assertEqual(topo.members[1].control_address, "127.0.0.1:24013")
        sup = NodeProcessManager(
            topo,
            0,
            LaunchConfig(model_path=str(self.model_dir), model_type="dummy"),
        )
        # Empty-identity supervisor must NEVER claim an expected incarnation terminated.
        empty_check = await sup.terminate(expected_incarnation="inc-old")
        self.assertFalse(empty_check["process_tree_terminated"])
        self.assertTrue(empty_check["incarnation_mismatch"])
        self.assertIsNone(empty_check["actual_incarnation"])
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        try:
            import os
            import socket
            import time

            import psutil

            from rtp_llm.rl.process_manager import ProcessIdentity

            p = psutil.Process(proc.pid)
            sup._process = proc
            sup._identity = ProcessIdentity(
                incarnation="inc-live",
                replica_id=0,
                node_index=0,
                owner_hostname=socket.gethostname(),
                owner_ip="127.0.0.1",
                pid=p.pid,
                create_time=p.create_time(),
                pgid=os.getpgid(p.pid),
                owned_world_ranks=(0,),
                started_unix=time.time(),
            )
            sup._owned_pids = {p.pid: p.create_time()}

            wrong = await sup.terminate(expected_incarnation="inc-other")
            self.assertFalse(wrong["process_tree_terminated"])
            self.assertTrue(wrong["incarnation_mismatch"])
            self.assertIsNone(proc.poll())

            right = await sup.terminate(expected_incarnation="inc-live")
            self.assertTrue(right["process_tree_terminated"])
            self.assertIsNotNone(proc.poll())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    async def test_sleep_resets_step_metrics_after_quiesce_even_on_audit_failure(self):
        supervisor = _FakeSupervisor(self.topo, 0)
        shared_step = [0]

        def make_control(_addresses, **kwargs):
            return ControlRpcClient(self.addresses, **kwargs)

        def make_token(address, **kwargs):
            client = _FakeTokenClient(address, delay_s=0.01, **kwargs)
            client.step_ref = shared_step
            return client

        # Point audit_dir to a regular file so mkdir/write raises OSError.
        bad_audit = Path(self.tmp.name) / "not_a_dir"
        bad_audit.write_text("blocker")

        controller = RlEngineClient(
            self.topo,
            [supervisor],
            model_path=str(self.model_dir),
            vmm_sleep_level=2,
            control_timeout_s=2.0,
            control_client_factory=make_control,
            token_client_factory=make_token,
        )
        await controller.start()
        try:
            await controller.generate(
                "m1", prompt_ids=[1, 2, 3], sampling_params={}, session_id="s1"
            )
            controller.audit_dir = bad_audit
            receipt = await controller.sleep(level=2)
            self.assertTrue(receipt["paused"])
            self.assertEqual(receipt["step_metrics"]["requests"], 1)
            # In-memory window must be reset even though optional audit write failed.
            after = controller.get_step_metrics(reset=False)
            self.assertEqual(after["requests"], 0)
        finally:
            await controller.shutdown()

    def _controller(self, supervisor, **kwargs):
        def make_control(_addresses, **control_kwargs):
            return ControlRpcClient(self.addresses, **control_kwargs)

        return RlEngineClient(
            self.topo,
            [supervisor],
            model_path=str(self.model_dir),
            control_timeout_s=2.0,
            control_client_factory=make_control,
            token_client_factory=lambda address, **kw: _FakeTokenClient(address, **kw),
            **kwargs,
        )

    async def test_sleep_reports_allocator_trim_per_rank(self):
        controller = self._controller(_FakeSupervisor(self.topo, 0), vmm_sleep_level=2)
        await controller.start()
        try:
            receipt = await controller.sleep(level=2)
            ranks = range(len(self.services))
            self.assertEqual(
                receipt["sleep_trim_released_bytes_by_rank"],
                [2 * 1024 * 1024 + rank for rank in ranks],
            )
            self.assertEqual(
                receipt["sleep_trim_reserved_after_bytes_by_rank"],
                [1024 * 1024] * len(self.services),
            )
            self.assertEqual(
                receipt["sleep_trim_wall_ns_by_rank"], [1000 + rank for rank in ranks]
            )
        finally:
            await controller.shutdown()

    async def test_start_profile_arms_only_the_requested_rank_subset(self):
        """``ranks`` must arm exactly those ranks and keep receipts on the real rank."""
        controller = self._controller(_FakeSupervisor(self.topo, 0))
        await controller.start()
        try:
            # Unsorted, non-contiguous subset: only 1 and 3 are armed, in rank order.
            receipt = await controller.start_profile(
                start_step=1, num_steps=2, trace_name="subset", ranks=[3, 1]
            )
            self.assertTrue(receipt["ok"])
            self.assertEqual([r["rank"] for r in receipt["ranks"]], [1, 3])
            for rank, service in enumerate(self.services):
                expected = [("subset", 1, 2, False)] if rank in (1, 3) else []
                self.assertEqual(service.profile_requests, expected)

            # A failure inside the subset is reported against its true rank.
            self.services[3].fail_profile = True
            receipt = await controller.start_profile(trace_name="subset2", ranks=[3, 1])
            self.assertFalse(receipt["ok"])
            self.assertEqual(
                {r["rank"]: r["ok"] for r in receipt["ranks"]}, {1: True, 3: False}
            )

            # Duplicates collapse; out-of-range, empty and non-int are rejected.
            receipt = await controller.start_profile(trace_name="dup", ranks=[2, 2])
            self.assertEqual([r["rank"] for r in receipt["ranks"]], [2])
            for bad in ([], [-1], [len(self.services)], [1.9], ["0"]):
                with self.assertRaises(ValueError):
                    await controller.start_profile(trace_name="bad", ranks=bad)
        finally:
            await controller.shutdown()

    async def test_standalone_actor_forwards_the_rank_subset(self):
        """The exported StandaloneEngineActor entry point must accept ``ranks``."""
        import inspect

        from rtp_llm.rl.launcher import StandaloneEngineActor

        signature = inspect.signature(StandaloneEngineActor.start_profile)
        self.assertIn("ranks", signature.parameters)

        forwarded = {}

        class _Controller:
            async def start_profile(self, **kwargs):
                forwarded.update(kwargs)
                return {"ok": True, "ranks": [{"rank": 0, "ok": True}]}

        actor = StandaloneEngineActor.__new__(StandaloneEngineActor)
        actor._controller = _Controller()
        await actor.start_profile(ranks=[0])
        self.assertEqual(forwarded["ranks"], [0])

    async def test_start_profile_reaches_every_rank_and_never_poisons(self):
        controller = self._controller(_FakeSupervisor(self.topo, 0))
        await controller.start()
        try:
            receipt = await controller.start_profile(
                start_step=2, num_steps=4, trace_name="rtp_step7"
            )
            self.assertTrue(receipt["ok"])
            for service in self.services:
                self.assertEqual(
                    service.profile_requests, [("rtp_step7", 2, 4, False)]
                )

            self.services[1].fail_profile = True
            receipt = await controller.start_profile(trace_name="rtp_step8")
            self.assertFalse(receipt["ok"])
            self.assertEqual(
                [rank["ok"] for rank in receipt["ranks"]],
                [rank != 1 for rank in range(len(self.services))],
            )
            # Control and generation keep working after a profiling failure.
            await controller.generate(
                "after-profile", prompt_ids=[1, 2, 3], sampling_params={}
            )
            await controller.pause()
            self.assertEqual(self.services[0].profile_requests[-1][0], "rtp_step8")

            for bad in (
                {"start_step": -1},
                {"num_steps": 0},
                {"num_steps": 1001},
                {"trace_name": "../escape"},
                {"trace_name": ""},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    await controller.start_profile(**bad)
        finally:
            await controller.shutdown()

    async def test_sleep_fails_closed_if_inflight_generate_never_settles(self):
        supervisor = _FakeSupervisor(self.topo, 0)
        release_event = asyncio.Event()
        entered_event = asyncio.Event()

        def make_control(_addresses, **kwargs):
            return ControlRpcClient(self.addresses, **kwargs)

        class _HangingTokenClient(_FakeTokenClient):
            async def generate(self, request_id, prompt_ids, sampling_params, expected_version=None):
                entered_event.set()
                await release_event.wait()
                return await super().generate(
                    request_id, prompt_ids, sampling_params, expected_version=expected_version
                )

        controller = RlEngineClient(
            self.topo,
            [supervisor],
            model_path=str(self.model_dir),
            vmm_sleep_level=2,
            control_timeout_s=0.15,
            control_client_factory=make_control,
            token_client_factory=lambda addr, **kw: _HangingTokenClient(addr, **kw),
        )
        await controller.start()
        gen_task = asyncio.create_task(
            controller.generate("hang1", prompt_ids=[1, 2], sampling_params={}, session_id="h")
        )
        try:
            await entered_event.wait()
            with self.assertRaises(asyncio.TimeoutError):
                await controller.sleep(level=2)
            self.assertTrue(controller.poisoned)
        finally:
            release_event.set()
            await asyncio.gather(gen_task, return_exceptions=True)
            await controller.shutdown()

    async def test_direct_begin_update_drains_and_finalizes_metrics_before_step_advance(
        self,
    ):
        supervisor = _FakeSupervisor(self.topo, 0)
        shared_step = [0]
        release_event = asyncio.Event()
        entered_event = asyncio.Event()

        def make_control(_addresses, **kwargs):
            return ControlRpcClient(self.addresses, **kwargs)

        class _DelayedTokenClient(_FakeTokenClient):
            async def generate(
                self, request_id, prompt_ids, sampling_params, expected_version=None
            ):
                entered_event.set()
                await release_event.wait()
                return await super().generate(
                    request_id,
                    prompt_ids,
                    sampling_params,
                    expected_version=expected_version,
                )

        controller = RlEngineClient(
            self.topo,
            [supervisor],
            model_path=str(self.model_dir),
            vmm_sleep_level=0,
            control_timeout_s=2.0,
            audit_dir=str(Path(self.tmp.name) / "audit_direct_refit"),
            control_client_factory=make_control,
            token_client_factory=lambda addr, **kw: _DelayedTokenClient(
                addr, step_ref=shared_step, **kw
            ),
        )
        await controller.start()
        gen_task = asyncio.create_task(
            controller.generate(
                "d1", prompt_ids=[1, 2, 3], sampling_params={}, session_id="direct"
            )
        )
        try:
            await entered_event.wait()
            # Direct begin_update() without calling sleep() must wait for the step-0 reply
            # to settle, finalize & reset step-0 metrics, and leave step-1 window clean.
            begin_task = asyncio.create_task(
                controller.begin_update(global_step=1, max_buffer_bytes=1024)
            )
            await asyncio.sleep(0.05)
            self.assertFalse(begin_task.done())
            release_event.set()
            await gen_task
            txn = await begin_task
            await controller.push_weight(txn, "model.embed_tokens.weight", [b"ipc"] * 4)
            shared_step[0] = 1
            await controller.commit_update(txn)

            # Step-1 window must start completely empty (step-0 reply was NOT counted under step 1).
            step1_metrics = controller.get_step_metrics(reset=False)
            self.assertEqual(step1_metrics["global_step"], 1)
            self.assertEqual(step1_metrics["requests"], 0)

            # Audit log captured the finalized step-0 window with requests=1 under global_step=0.
            audit_file = (
                Path(self.tmp.name) / "audit_direct_refit" / "rtp_step_metrics_0.jsonl"
            )
            records = [
                json.loads(line) for line in audit_file.read_text().splitlines() if line
            ]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["global_step"], 0)
            self.assertEqual(records[0]["requests"], 1)
        finally:
            release_event.set()
            await asyncio.gather(gen_task, return_exceptions=True)
            await controller.shutdown()

    def test_extra_args_rejects_managed_launcher_flags(self):
        from rtp_llm.rl.process_manager import _validate_extra_args

        _validate_extra_args(["--use_deepep_moe", "0", "--moe_strategy", "bf16_mega_moe"])
        for bad in (
            ["--checkpoint_path", "/tmp/evil"],
            ["--enable_return_routed_experts=0"],
            ["--enable_rl_vmm_sleep", "0"],
            ["--dp_size", "1"],
        ):
            with self.assertRaisesRegex(ValueError, "cannot override managed flag"):
                _validate_extra_args(bad)


if __name__ == "__main__":
    unittest.main()
