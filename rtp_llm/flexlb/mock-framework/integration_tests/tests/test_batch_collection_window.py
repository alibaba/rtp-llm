import asyncio
import os
import shlex

from tests.support.runtime import wait_for

from ..support.master_test_cluster import (
    batch_clients_with_prefill_proxy,
    batch_environment,
)
from ..support.request_checks import (
    check_output_stream,
    schedule_text_requests,
    wait_for_request_state,
)


def test_fixed_window_dispatches_when_full_or_when_window_expires(
    start_master_test_cluster, rpc_protocol, tmp_path
):
    collection_window_ms = 1500
    environment = batch_environment(
        max_requests=3, collection_wait_ms=collection_window_ms
    )
    master_app_logs = tmp_path / "master-app-logs"
    environment["master"]["config"]["JDK_JAVA_OPTIONS"] = (
        os.environ.get("JDK_JAVA_OPTIONS", "")
        + f' "-Dflexlb.log.app-path={master_app_logs}"'
    )
    states = rpc_protocol.schedule

    async def exercise():
        async with batch_clients_with_prefill_proxy(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            prefill_rpc_proxy,
            _,
        ):
            clock = asyncio.get_running_loop()

            full_window_started_at = clock.time()
            first_schedule_call = master.schedule(
                rpc_protocol.text_request(6700, [1, 2], max_new_tokens=2)
            )
            await wait_for(
                lambda: master.get_request_state(6700),
                lambda reply: (
                    reply.found and reply.lifecycle.state == states.REQUEST_STATE_QUEUED
                ),
                "the first request to wait for more batch members",
            )
            assert not first_schedule_call.done()
            remaining_full_batch_calls = schedule_text_requests(
                master, rpc_protocol, (6701, 6702), [1, 2], output_tokens=2
            )
            full_enqueue = await prefill_rpc_proxy.next_enqueue()
            assert sorted(full_enqueue.request_ids) == [6700, 6701, 6702]
            assert full_enqueue.received_at - full_window_started_at < (
                collection_window_ms / 1000
            )
            full_batch_routes = await asyncio.gather(
                first_schedule_call, *remaining_full_batch_calls
            )
            assert all(
                route.success and route.enqueued_by_master
                for route in full_batch_routes
            ), full_batch_routes
            (full_batch_id,) = {route.lifecycle.batch_id for route in full_batch_routes}
            assert full_batch_id == full_enqueue.request.batch_id

            partial_window_started_at = clock.time()
            partial_batch_schedule_call = master.schedule(
                rpc_protocol.text_request(6703, [1, 2], max_new_tokens=2)
            )
            await wait_for_request_state(master, 6703, states.REQUEST_STATE_QUEUED)
            assert not partial_batch_schedule_call.done()
            partial_enqueue = await prefill_rpc_proxy.next_enqueue()
            assert partial_enqueue.request_ids == [6703]
            elapsed_ms = (
                partial_enqueue.received_at - partial_window_started_at
            ) * 1000
            # The scheduler timestamps ingress at millisecond resolution.
            assert elapsed_ms >= collection_window_ms - 1, (
                f"underfilled batch dispatched at {elapsed_ms:.1f} ms"
            )
            partial_batch_route = await partial_batch_schedule_call
            assert (
                partial_batch_route.success and partial_batch_route.enqueued_by_master
            ), partial_batch_route
            assert partial_batch_route.lifecycle.batch_id != full_batch_id, (
                partial_batch_route
            )
            assert (
                partial_batch_route.lifecycle.batch_id
                == partial_enqueue.request.batch_id
            )
            await asyncio.gather(
                *(
                    check_output_stream(prefill, request_id, 2)
                    for request_id in range(6700, 6704)
                )
            )

        print(
            "PV diagnostic command:",
            shlex.join(
                [
                    "python",
                    "-m",
                    "integration_tests.support.batch_window_pv",
                    str(master_app_logs / "pv.log"),
                    "--request-id",
                    "6703",
                    "--batch-id",
                    str(partial_enqueue.request.batch_id),
                    "--minimum-wait-ms",
                    str(collection_window_ms - 1),
                ]
            ),
        )

    asyncio.run(exercise())
