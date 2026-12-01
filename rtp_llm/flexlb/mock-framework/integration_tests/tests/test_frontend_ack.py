import asyncio
from collections import Counter

from mock_framework.execution.test.helpers.input import write_inputs
from mock_framework.execution.transport import invoke
from tests.support.runtime import wait_for

from ..support.engine_rpc_proxy import intercept_engine
from ..support.frontend_journal import read_frontend_request_events
from ..support.master_test_cluster import (
    batch_environment,
    replace_worker_address,
    update_master_config,
    wait_for_leader,
    wait_for_workers,
)
from ..support.request_checks import (
    read_finished_request_counts,
    read_master_inflight_status,
)


def test_frontend_fetch_completes_before_enqueue_ack_with_worker_status(
    start_master_test_cluster, rpc_protocol, tmp_path
):
    attach_timeout_ms = 300
    traffic = tmp_path / "traffic.mckidx"
    write_inputs(
        traffic,
        [(32, 0, {"max_output_tokens": 2}, 50, [])],
        chains=[(1, 0, 32)],
    )
    environment = batch_environment(max_requests=1, inflight_batches=1)
    environment["frontend"] = {"config": {"seq_size_per_block": 16}}
    update_master_config(
        environment, dispatcher={"fetchAttachTimeoutMs": attach_timeout_ms}
    )

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            (prefill_node,) = runtime.topology.list_active_endpoints("prefill")
            (frontend_node,) = runtime.topology.list_active_endpoints("frontend")
            (master_node,) = runtime.topology.list_active_endpoints("master")
            async with intercept_engine(
                rpc_protocol, prefill_node["rpc"], hold_ack=True
            ) as (prefill_proxy_address, prefill_rpc_proxy):
                replace_worker_address(runtime, prefill_node, prefill_proxy_address)
                leader = await wait_for_leader(runtime)
                await wait_for_workers(runtime, leader, "prefill")
                await wait_for_workers(runtime, leader, "decode")

                async def read_inflight_status():
                    return await read_master_inflight_status(master_node["http"])

                await wait_for(
                    read_inflight_status,
                    lambda status: (
                        len(status["prefill_endpoints"]) == 1
                        and status["prefill_endpoints"][0]["cache_indexed"]
                    ),
                    "Master to register the Prefill",
                )

                async def read_frontend_state():
                    return await invoke(frontend_node["control"], "worker/state", {}, 3)

                await runtime.frontends.start_playback(
                    {
                        "requests_file": str(traffic),
                        "qps": 10,
                        "total_concurrency": 1,
                        "queue_capacity": 8,
                        "request_timeout_ms": 10000,
                        "drain_timeout_ms": 8000,
                    },
                    5,
                )
                enqueue = await prefill_rpc_proxy.next_enqueue()
                (request_id,) = enqueue.request_ids
                await asyncio.wait_for(enqueue.admitted.wait(), timeout=8)
                assert enqueue.request.fetch_attach_timeout_ms == attach_timeout_ms
                assert [entry.request_id for entry in enqueue.response.successes] == [
                    request_id
                ]
                assert not enqueue.ack_returned.is_set()

                fetch_id = await asyncio.wait_for(
                    prefill_rpc_proxy.fetch_request_ids.get(), timeout=5
                )
                assert fetch_id == request_id
                before_ack = await wait_for(
                    read_frontend_state,
                    lambda state: state["finished"] == 1,
                    "the Frontend request to finish before the Enqueue ACK",
                )
                assert before_ack["outcomes"]["success"] == 1, before_ack
                assert not enqueue.ack_returned.is_set()

                enqueue.allow_ack.set()
                await asyncio.wait_for(enqueue.rpc_finished.wait(), timeout=8)
                assert enqueue.ack_returned.is_set() and not enqueue.rpc_cancelled
                (frontend_result,) = (
                    await runtime.frontends.stop_playback(12)
                ).values()
                issued, terminals = read_frontend_request_events(
                    runtime.records.directory / "components/frontend-0/playback"
                )
                expected = Counter({request_id: 1})
                assert frontend_result["issued"] == frontend_result["finished"] == 1
                assert frontend_result["outcomes"] == before_ack["outcomes"]
                assert issued == expected
                (terminal,) = terminals
                assert int(terminal["request_id"]) == request_id
                assert (
                    terminal["outcome"] == "success" and terminal["grpc_code"] == "OK"
                )
                assert prefill_rpc_proxy.enqueued_request_counts() == expected
                async with rpc_protocol.engine_client(prefill_node["rpc"]) as prefill:
                    assert await read_finished_request_counts(prefill) == expected

                def inflight_drained(status):
                    (prefill,) = status["prefill_endpoints"]
                    return (
                        status["scheduler_inflight"] == 0
                        and prefill["inflight_batches"] == 0
                        and prefill["inflight_requests"] == 0
                    )

                await wait_for(
                    read_inflight_status,
                    inflight_drained,
                    "Master and Prefill to drain",
                )

    asyncio.run(exercise())
