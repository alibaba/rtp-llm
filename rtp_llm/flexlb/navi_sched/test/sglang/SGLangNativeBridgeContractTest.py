import unittest
from types import SimpleNamespace

from navi_sched import NaviSchedAgent
from navi_sched.adapters.sglang.SGLangObserver import workload_report, workload_snapshot
from navi_sched.adapters.sglang.SGLangParallelState import SGLangParallelState
from navi_sched.util import naviSchedModule


def scheduler(running, waiting, limit):
    def request(rid, generated):
        return SimpleNamespace(
            rid=rid,
            origin_input_ids=list(range(8)),
            output_ids=[1] * generated,
            prefix_len=0,
            sampling_params=SimpleNamespace(max_new_tokens=20),
            finished=lambda: False,
        )

    return SimpleNamespace(
        running_batch=SimpleNamespace(
            reqs=[request("running-" + str(i), 1) for i in range(running)]
        ),
        waiting_queue=[request("waiting-" + str(i), 0) for i in range(waiting)],
        chunked_req=None,
        max_running_requests=limit,
    )


class SGLangNativeBridgeContractTest(unittest.TestCase):
    """Exercise real workload aggregation and bindings without GPU execution."""

    def setUp(self):
        self.agent = NaviSchedAgent(
            "sglang_native_bridge_contract",
            total_blocks=128,
            block_size=64,
            linear_step=1,
            hybrid_tail_required=True,
            pd_separated=False,
            latency_prediction_mode="unified",
            enable_kmon=False,
            wait_no_query=False,
            gig={"grpc_port": 0},
        ).init()
        self.addCleanup(self.agent.stop)
        self.bridge = naviSchedModule()._VLLMAgentBridge(self.agent)

    def test_native_pp_optional_fields_do_not_become_required_for_sglang(self):
        for running, waiting, limit in [(17, 26, 64), (2, 4, 3), (4, 1, 3)]:
            with self.subTest(running=running, waiting=waiting, limit=limit):
                values = workload_snapshot(scheduler(running, waiting, limit))
                self.assertNotIn("native_pp_state", values)
                self.assertNotIn("running_elapsed_request_count", values)
                self.assertEqual(
                    values["running_capacity_slot_count"],
                    min(running + waiting, max(running, limit)),
                )
                self.assertTrue(self.bridge.report_workload(**values))

    def test_attention_dp_workload_and_queue_keep_native_binding_contract(self):
        parallel = SGLangParallelState(2)
        combined = None
        for rank, sched in enumerate([scheduler(1, 4, 2), scheduler(0, 0, 2)]):
            values, capacity = workload_report(sched)
            combined, _ = parallel.workload(rank, values, [], capacity)
        self.assertEqual(combined["running_capacity_slot_count"], 4)
        self.assertEqual(combined["running_capacity_prefill_request_count"], 3)
        self.assertEqual(combined["waiting_capacity_prefill_request_count"], 1)
        self.assertEqual(combined["remaining_prefill_token_count"], 32)
        self.assertTrue(self.bridge.report_workload(**combined))


if __name__ == "__main__":
    unittest.main()
