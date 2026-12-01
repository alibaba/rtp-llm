import asyncio
from collections import Counter

import pytest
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
    complete_batch_request,
    read_finished_request_counts,
    read_master_inflight_status,
    wait_for_request_state,
)


@pytest.mark.parametrize(
    "delay_fetch", [False, True], ids=["normal-fetch", "delayed-fetch"]
)
def test_frontend_records_a_single_terminal_per_fetch(
    start_master_test_cluster, rpc_protocol, tmp_path, delay_fetch
):
    request_count = 3
    traffic = tmp_path / "traffic.mckidx"
    write_inputs(
        traffic,
        [(3, 0, {"max_output_tokens": 2}, 50, [])] * request_count,
        chains=[(1, 0, 3)],
    )
    environment = batch_environment(max_requests=1, inflight_batches=3)
    environment["frontend"] = {"config": {"seq_size_per_block": 16}}
    attach_timeout_ms = 300 if delay_fetch else 3000
    update_master_config(
        environment, dispatcher={"fetchAttachTimeoutMs": attach_timeout_ms}
    )

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            (prefill_node,) = runtime.topology.list_active_endpoints("prefill")
            (frontend_node,) = runtime.topology.list_active_endpoints("frontend")
            (master_node,) = runtime.topology.list_active_endpoints("master")
            release_fetch = asyncio.Event() if delay_fetch else None
            async with intercept_engine(
                rpc_protocol, prefill_node["rpc"], hold_fetch=release_fetch
            ) as (prefill_proxy_address, prefill_rpc_proxy):
                replace_worker_address(runtime, prefill_node, prefill_proxy_address)
                leader = await wait_for_leader(runtime)
                await wait_for_workers(runtime, leader, "prefill")
                await wait_for_workers(runtime, leader, "decode")
                await runtime.frontends.start_playback(
                    {
                        "requests_file": str(traffic),
                        "qps": 10,
                        "total_concurrency": request_count,
                        "queue_capacity": 8,
                        "request_timeout_ms": 8000,
                        "drain_timeout_ms": 5000,
                    },
                    5,
                )
                fetch_ids = [
                    await asyncio.wait_for(
                        prefill_rpc_proxy.fetch_request_ids.get(), timeout=5
                    )
                    for _ in range(request_count)
                ]
                if delay_fetch:
                    # Delay forwarding the Frontend's real RPC past the attach lease.
                    await asyncio.sleep(0.6)
                    async with rpc_protocol.master_client(leader) as master:
                        await asyncio.gather(
                            *(
                                wait_for_request_state(
                                    master,
                                    request_id,
                                    rpc_protocol.schedule.REQUEST_STATE_COMPLETED,
                                    batch_id=batch.request.batch_id,
                                )
                                for batch in prefill_rpc_proxy.enqueues
                                for request_id in batch.request_ids
                            )
                        )
                    release_fetch.set()

                await wait_for(
                    lambda: invoke(frontend_node["control"], "worker/state", {}, 3),
                    lambda state: state["finished"] == request_count,
                    "all Frontend requests to report a terminal result",
                )
                (frontend_result,) = (
                    await runtime.frontends.stop_playback(10)
                ).values()
                assert (
                    frontend_result["issued"]
                    == frontend_result["finished"]
                    == request_count
                )
                assert frontend_result["outcomes"]["success"] == (
                    0 if delay_fetch else request_count
                )

                issued, terminals = read_frontend_request_events(
                    runtime.records.directory / "components/frontend-0/playback"
                )
                assert (
                    Counter(int(event["request_id"]) for event in terminals) == issued
                )
                assert len(issued) == request_count and set(issued.values()) == {1}
                assert Counter(fetch_ids) == issued
                assert {event["grpc_code"] for event in terminals} == (
                    {"NOT_FOUND"} if delay_fetch else {"OK"}
                )
                assert prefill_rpc_proxy.enqueued_request_counts() == issued
                assert all(
                    batch.request.fetch_attach_timeout_ms == attach_timeout_ms
                    for batch in prefill_rpc_proxy.enqueues
                )
                async with rpc_protocol.engine_client(prefill_node["rpc"]) as prefill:
                    assert await read_finished_request_counts(prefill) == issued
                await wait_for(
                    lambda: read_master_inflight_status(master_node["http"]),
                    lambda status: (
                        status["scheduler_inflight"] == 0
                        and len(status["prefill_endpoints"]) == 1
                        and all(
                            worker["inflight_batches"] == 0
                            and worker["inflight_requests"] == 0
                            for worker in status["prefill_endpoints"]
                        )
                    ),
                    "Master in-flight counts to drain after the Frontend finished",
                )
                if delay_fetch:
                    follow_up_id = 3101
                    assert follow_up_id not in issued
                    assert (
                        await complete_batch_request(rpc_protocol, leader, follow_up_id)
                        == prefill_proxy_address
                    )
                    assert prefill_rpc_proxy.enqueued_request_counts() == (
                        issued + Counter({follow_up_id: 1})
                    )

    asyncio.run(exercise())
