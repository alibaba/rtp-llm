import asyncio
from collections import Counter

from tests.support.runtime import wait_for

from ..support.master_test_cluster import (
    batch_clients,
    batch_environment,
    update_master_config,
)
from ..support.request_checks import (
    check_output_stream,
    read_finished_request_counts,
    read_request_states,
    schedule_text_requests,
)


def test_cold_start_burst_drains_without_losing_requests(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=4, collection_wait_ms=400)
    request_ids = range(7300, 7312)
    states = rpc_protocol.schedule

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            _,
        ):
            calls = schedule_text_requests(
                master, rpc_protocol, request_ids, [1, 2, 3], output_tokens=2
            )
            routes = await asyncio.gather(*calls)
            for request_id, route in zip(request_ids, routes, strict=True):
                assert route.success and route.enqueued_by_master, route
                assert route.lifecycle.request_id == request_id, route
            await asyncio.gather(
                *(
                    check_output_stream(prefill, request_id, 2)
                    for request_id in request_ids
                )
            )

            await wait_for(
                lambda: read_request_states(master, request_ids),
                lambda replies: all(
                    reply.found
                    and reply.lifecycle.state == states.REQUEST_STATE_COMPLETED
                    for reply in replies
                ),
                "every request in the first burst to finish",
            )
            assert await read_finished_request_counts(prefill) == Counter(request_ids)

    asyncio.run(exercise())


def test_predicted_execution_cap_splits_queued_work_and_all_batches_finish(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(
        max_requests=8, collection_wait_ms=1200, inflight_batches=4
    )
    predicted_ms_per_request = 10
    predicted_execution_cap_ms = 31
    environment["prefill"]["config"]["mock.compute.forward.expression"] = (
        "10 * batchSize"
    )
    update_master_config(
        environment,
        scheduler={
            "decision": {
                "type": "FIXED_WINDOW",
                "maxRequests": 8,
                "maxCollectionWaitMs": 1200,
                "maxPredictedExecutionMs": predicted_execution_cap_ms,
            }
        },
        router={
            "roles": {
                "prefill": {"executionTimeEstimator": {"expression": "10 * batchSize"}}
            }
        },
    )
    request_ids = range(7350, 7361)

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            _,
        ):
            routes = await asyncio.gather(
                *schedule_text_requests(
                    master, rpc_protocol, request_ids, [1, 2, 3, 4], output_tokens=2
                )
            )
            assert all(
                route.success and route.enqueued_by_master for route in routes
            ), routes
            assert [route.lifecycle.request_id for route in routes] == list(request_ids)
            counts = Counter(route.lifecycle.batch_id for route in routes)
            assert min(counts) > 0
            assert all(
                count * predicted_ms_per_request <= predicted_execution_cap_ms
                for count in counts.values()
            ), counts
            await asyncio.gather(
                *(
                    check_output_stream(prefill, request_id, 2)
                    for request_id in request_ids
                )
            )

    asyncio.run(exercise())


def test_prefill_keeps_dispatching_until_its_backlog_drains(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(
        max_requests=4, inflight_batches=1, collection_wait_ms=250, prefill_ms=1000
    )
    states = rpc_protocol.schedule
    first_ids = range(7400, 7404)
    backlog_ids = range(7404, 7424)

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            _,
        ):

            def submit_backlog_requests(request_ids):
                return schedule_text_requests(
                    master,
                    rpc_protocol,
                    request_ids,
                    [1, 2, 3, 4],
                    output_tokens=2,
                    timeout=15,
                )

            first = await asyncio.gather(*submit_backlog_requests(first_ids))
            assert all(reply.success and reply.enqueued_by_master for reply in first), (
                first
            )
            (first_batch_id,) = {reply.lifecycle.batch_id for reply in first}
            backlog_calls = submit_backlog_requests(backlog_ids)

            await wait_for(
                lambda: read_request_states(master, backlog_ids),
                lambda replies: all(
                    reply.found and reply.lifecycle.state == states.REQUEST_STATE_QUEUED
                    for reply in replies
                ),
                "all 20 requests to queue behind the first Prefill batch",
                seconds=1,
            )
            later = await asyncio.gather(*backlog_calls)
            assert all(reply.success and reply.enqueued_by_master for reply in later), (
                later
            )
            groups = Counter(reply.lifecycle.batch_id for reply in later)
            assert first_batch_id not in groups
            assert all(
                batch_id > 0 and 1 <= size <= 4 for batch_id, size in groups.items()
            ), groups
            assert Counter(reply.lifecycle.request_id for reply in later) == Counter(
                backlog_ids
            )
            request_ids = (*first_ids, *backlog_ids)
            await asyncio.gather(
                *(
                    check_output_stream(prefill, request_id, 2)
                    for request_id in request_ids
                )
            )
            assert await read_finished_request_counts(prefill) == Counter(request_ids)

    asyncio.run(exercise())
