import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from navi_sched.adapters.sglang.SGLangConfig import SGLangConfig
from navi_sched.adapters.sglang.SGLangRuntime import SGLangRuntime, _ForwardBatch
from sglang.srt.managers.io_struct import GenerateReqInput


class _Bridge:
    def __init__(self):
        self.events = []
        self.workloads = []

    def report_workload(self, **values):
        self.workloads.append(values)
        return True

    def finish_batch(self, handle, stats):
        self.events.append(("prefill", stats))
        return True

    def release_forward_batch(self, batch):
        self.events.append(("release", batch.batch_id))

    def publish_forward_response(self, request_id, frames, terminal):
        if not frames:
            raise AssertionError("native NaviSched rejects empty output frames")
        self.events.append(("output", terminal))
        return True

    def fail_forward_response(self, request_id, error):
        self.events.append(("error", error))

    def disable_forwarding(self):
        pass

    def abort_forward_batch_requests(self, batch, request_ids):
        self.events.append(("abort", request_ids))
        batch.request_ids = [rid for rid in batch.request_ids if rid not in request_ids]
        return True


class SGLangAgentPortTest(unittest.TestCase):
    def test_default_matches_whale_vllm_start_port_offset(self):
        from navi_sched.adapters.vllm.VLLMWhaleEnvironment import build_environment

        config = SGLangConfig("worker", "master")
        for start_port in (23930, 23130, 65531):
            vllm_env = build_environment({}, start_port, "worker", lambda: "127.0.0.1")
            self.assertEqual(
                config.agent_grpc_port_for(start_port),
                int(vllm_env["VLLM_NAVI_SCHED_AGENT_GIG_PORT"]),
            )

    def test_explicit_grpc_port_overrides_default(self):
        config = SGLangConfig("worker", "master", agent_grpc_port=25000)
        self.assertEqual(config.agent_grpc_port_for(23930), 25000)

    def test_default_rejects_port_overflow(self):
        config = SGLangConfig("worker", "master")
        with self.assertRaises(ValueError):
            config.agent_grpc_port_for(65532)


class SGLangRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def test_unseen_batch_keeps_native_reservation_without_blocking_reports(self):
        with patch.object(
            SGLangConfig, "from_env", return_value=SGLangConfig("worker", "master")
        ):
            runtime = SGLangRuntime(
                SimpleNamespace(abort_request=lambda rid: None), None
            )
        runtime.bridge = _Bridge()
        runtime.snapshot["scheduler"] = {
            "request_count": 1,
            "admitted_local_batch_id": 0,
        }
        runtime.snapshot["scheduler_request_ids"] = ["navi_sched_7"]
        for batch_id, request_id in [(1, 7), (2, 8)]:
            native = SimpleNamespace(
                batch_id=batch_id,
                schedule_batch_id=batch_id,
                request_ids=[request_id],
                pending_cache_tracked=False,
            )
            runtime._batches[batch_id] = _ForwardBatch(
                native, object(), remaining={request_id}
            )
        try:
            runtime._report_workload(admitted=runtime._batches[2])
            self.assertEqual(
                runtime.bridge.workloads[0]["covered_native_batch_ids"], [1]
            )
            self.assertEqual(runtime.bridge.workloads[0]["admitted_local_batch_id"], 0)
            self.assertTrue(runtime.snapshot["agent_workload_accepted"])
        finally:
            runtime.close()

    async def test_partially_observed_batch_is_not_handed_off(self):
        with patch.object(
            SGLangConfig, "from_env", return_value=SGLangConfig("worker", "master")
        ):
            runtime = SGLangRuntime(
                SimpleNamespace(abort_request=lambda rid: None), None
            )
        runtime.bridge = _Bridge()
        runtime.snapshot["scheduler"] = {"request_count": 1}
        runtime.snapshot["scheduler_request_ids"] = ["navi_sched_7"]
        native = SimpleNamespace(batch_id=1, request_ids=[7, 8])
        runtime._batches[1] = _ForwardBatch(native, object(), remaining={7, 8})
        try:
            runtime._report_workload()
            self.assertEqual(runtime.bridge.workloads, [])
            runtime.snapshot["scheduler_request_ids"].append("navi_sched_8")
            runtime._report_workload()
            self.assertEqual(
                runtime.bridge.workloads[0]["covered_native_batch_ids"], [1]
            )
        finally:
            runtime.close()

    async def test_cancelled_seen_request_does_not_block_remaining_batch(self):
        with patch.object(
            SGLangConfig, "from_env", return_value=SGLangConfig("worker", "master")
        ):
            runtime = SGLangRuntime(
                SimpleNamespace(abort_request=lambda rid: None), None
            )
        runtime.bridge = _Bridge()
        runtime.snapshot["scheduler"] = {"request_count": 1}
        runtime.snapshot["scheduler_request_ids"] = ["navi_sched_8"]
        native = SimpleNamespace(batch_id=1, request_ids=[8])
        state = _ForwardBatch(native, object(), remaining={8}, scheduler_seen={7})
        runtime._batches[1] = state
        try:
            runtime._report_workload()
            self.assertEqual(
                runtime.bridge.workloads[0]["covered_native_batch_ids"], [1]
            )
        finally:
            runtime.close()

    async def test_first_token_finishes_prefill_and_last_frame_finishes_response(self):
        aborted = []

        async def original(manager, obj, request):
            self.assertTrue(obj.stream)
            self.assertEqual(obj.rid, "navi_sched_7")
            for finish in (None, {"type": "length"}):
                yield {
                    "text": "answer",
                    "meta_info": {
                        "id": obj.rid,
                        "prompt_tokens": 8,
                        "cached_tokens": 4,
                        "finish_reason": finish,
                    },
                }

        with patch.object(
            SGLangConfig, "from_env", return_value=SGLangConfig("worker", "master")
        ):
            runtime = SGLangRuntime(
                SimpleNamespace(abort_request=aborted.append), original
            )
        bridge = _Bridge()
        runtime.bridge = bridge
        state = _ForwardBatch(
            SimpleNamespace(batch_id=1, request_ids=[7]), object(), remaining={7}
        )
        runtime._batches[1] = state
        try:
            await runtime._execute(
                7,
                runtime.codec.encode_request(
                    GenerateReqInput(text="test", rid="external")
                ),
                state,
            )
            self.assertEqual(
                bridge.events,
                [
                    ("prefill", [(7, 8, 4)]),
                    ("release", 1),
                    ("output", False),
                    ("output", True),
                ],
            )
            self.assertEqual(aborted, ["navi_sched_7"])
            self.assertEqual(runtime._batches, {})
            self.assertEqual(runtime.snapshot["prefill_completed_request_count"], 1)
            self.assertEqual(runtime.snapshot["response_frame_count"], 2)
        finally:
            runtime.close()

    async def test_failed_item_releases_its_share_and_finishes_ready_prefill(self):
        async def original(manager, obj, request):
            raise ValueError("bad request")
            yield

        with patch.object(
            SGLangConfig, "from_env", return_value=SGLangConfig("worker", "master")
        ):
            runtime = SGLangRuntime(
                SimpleNamespace(abort_request=lambda rid: None), original
            )
        runtime.bridge = _Bridge()
        state = _ForwardBatch(
            SimpleNamespace(batch_id=1, request_ids=[7, 8]),
            object(),
            stats={8: (8, 8, 4)},
            remaining={7, 8},
        )
        runtime._batches[1] = state
        try:
            await runtime._execute(
                7, runtime.codec.encode_request(GenerateReqInput(text="test")), state
            )
            event, message = runtime.bridge.events[0]
            self.assertEqual(event, "error")
            error = runtime.codec.decode_error(message)
            self.assertIsInstance(error, ValueError)
            self.assertEqual(str(error), "bad request")
            self.assertEqual(error.status_code, 400)
            self.assertEqual(
                runtime.bridge.events[1:],
                [
                    ("abort", [7]),
                    ("prefill", [(8, 8, 4)]),
                    ("release", 1),
                ],
            )
            self.assertEqual(runtime._batches, {})
            self.assertIsNone(state.handle)
            self.assertEqual(state.remaining, {8})
        finally:
            runtime.close()

    async def test_close_releases_reporter_before_event_loop_stops(self):
        aborted = []
        with patch.object(
            SGLangConfig, "from_env", return_value=SGLangConfig("worker", "master")
        ):
            runtime = SGLangRuntime(SimpleNamespace(abort_request=aborted.append), None)
        runtime.bridge = _Bridge()
        state = _ForwardBatch(
            SimpleNamespace(batch_id=1, request_ids=[7]), object(), remaining={7}
        )
        runtime._batches[1] = state
        task = asyncio.create_task(asyncio.Event().wait())
        runtime._execution_tasks[7] = task
        runtime.close()
        self.assertEqual(runtime._batches, {})
        self.assertIsNone(state.handle)
        self.assertEqual(aborted, ["navi_sched_7"])
        self.assertEqual(runtime.bridge.events, [("release", 1)])
        await asyncio.gather(task, return_exceptions=True)


class SGLangNativeWorkloadTest(unittest.TestCase):
    def test_attention_dp_workload_is_accepted_by_native_bridge(self):
        from navi_sched import NaviSchedAgent
        from navi_sched.adapters.sglang.SGLangObserver import workload_snapshot
        from navi_sched.adapters.sglang.SGLangParallelState import SGLangParallelState
        from navi_sched.util import naviSchedModule

        agent = NaviSchedAgent(
            "sglang_native_workload_contract",
            total_blocks=128,
            block_size=64,
            linear_step=64,
            hybrid_tail_required=True,
            pd_separated=False,
            latency_prediction_mode="unified",
            enable_kmon=False,
            wait_no_query=False,
            gig={"grpc_port": 0},
        )
        try:
            agent.init()
            bridge = naviSchedModule()._VLLMAgentBridge(agent)
            scheduler = SimpleNamespace(
                running_batch=SimpleNamespace(reqs=[]),
                waiting_queue=[],
                chunked_req=None,
                max_running_requests=64,
            )
            parallel = SGLangParallelState(4)
            for rank in range(4):
                combined, _ = parallel.workload(rank, workload_snapshot(scheduler), [])
            self.assertTrue(bridge.report_workload(**combined))
        finally:
            agent.stop()


if __name__ == "__main__":
    unittest.main()
