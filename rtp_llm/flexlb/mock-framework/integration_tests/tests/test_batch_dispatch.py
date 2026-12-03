import asyncio
from collections import Counter
from contextlib import AsyncExitStack

from tests.support.runtime import wait_for

from ..support.engine_rpc_proxy import intercept_engine
from ..support.master_test_cluster import (
    batch_clients,
    batch_environment,
    replace_worker_address,
    wait_for_leader,
    wait_for_workers,
)
from ..support.request_checks import (
    check_output_stream,
    read_finished_request_counts,
    read_request_states,
    schedule_text_requests,
)


def assert_batch_route(route, request_id, workers):
    assert route.success and route.code == 200, route
    assert route.enqueued_by_master, route
    assert route.HasField("lifecycle"), route
    assert route.lifecycle.request_id == request_id, route
    assert route.lifecycle.batch_id > 0, route
    assert {
        worker.role: f"{worker.server_ip}:{worker.grpc_port}"
        for worker in route.server_status
    } == workers, route
    return route.lifecycle.batch_id


def test_batch_request_is_enqueued_and_fetches_a_complete_stream(
    start_master_test_cluster, rpc_protocol
):
    request_id, output_tokens = 1600, 3

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, batch_environment()
        ) as (client, prefill, workers):
            request = rpc_protocol.text_request(
                request_id, [1, 2, 3, 4], max_new_tokens=output_tokens
            )
            batch_id = assert_batch_route(
                await client.schedule(request), request_id, workers
            )
            await check_output_stream(prefill, request_id, output_tokens)

            state = await wait_for(
                lambda: client.get_request_state(request_id, batch_id=batch_id),
                lambda reply: (
                    reply.found
                    and reply.lifecycle.state
                    == rpc_protocol.schedule.REQUEST_STATE_COMPLETED
                ),
                "Master to record the same batch request as completed",
            )
            assert state.lifecycle.request_id == request_id, state
            assert state.lifecycle.batch_id == batch_id, state

    asyncio.run(exercise())


def test_prefill_dispatches_fourth_batch_after_capacity_is_released(
    start_master_test_cluster, rpc_protocol
):
    batch_size, inflight_limit, output_tokens = 6, 3, 3
    environment = batch_environment(
        max_requests=batch_size,
        collection_wait_ms=1000,
        inflight_batches=inflight_limit,
        prefill_ms=4000,
    )
    request_ids = list(range(2000, 2000 + batch_size * (inflight_limit + 1)))
    admitted_ids = request_ids[: batch_size * inflight_limit]
    queued_ids = request_ids[batch_size * inflight_limit :]
    states = rpc_protocol.schedule

    async def exercise():
        async with (
            start_master_test_cluster(environment) as runtime,
            AsyncExitStack() as clients,
        ):
            (prefill_node,) = runtime.topology.list_active_endpoints("prefill")
            prefill_proxy_address, prefill_proxy = await clients.enter_async_context(
                intercept_engine(rpc_protocol, prefill_node["rpc"], hold_ack=True)
            )
            replace_worker_address(runtime, prefill_node, prefill_proxy_address)
            leader = await wait_for_leader(runtime)
            workers = {
                role.upper(): (await wait_for_workers(runtime, leader, role))[0]
                for role in ("prefill", "decode")
            }
            client = await clients.enter_async_context(
                rpc_protocol.master_client(leader)
            )
            prefill = await clients.enter_async_context(
                rpc_protocol.engine_client(prefill_node["rpc"])
            )

            def submit_dispatch_requests(request_ids):
                return schedule_text_requests(
                    client,
                    rpc_protocol,
                    request_ids,
                    [1, 2, 3, 4],
                    output_tokens=output_tokens,
                    timeout=20,
                )

            async def read_dispatch_state_names(request_ids, batch_ids=None):
                replies = await read_request_states(
                    client, request_ids, batch_ids=batch_ids
                )
                return {
                    request_id: (
                        states.RequestStatePB.Name(reply.lifecycle.state)
                        if reply.found
                        else None
                    )
                    for request_id, reply in zip(request_ids, replies, strict=True)
                }

            admitted_calls = submit_dispatch_requests(admitted_ids)
            held_enqueues = [
                await prefill_proxy.next_enqueue() for _ in range(inflight_limit)
            ]
            await asyncio.gather(
                *(
                    asyncio.wait_for(batch.admitted.wait(), timeout=5)
                    for batch in held_enqueues
                )
            )
            assert all(len(batch.request_ids) == batch_size for batch in held_enqueues)
            assert prefill_proxy.enqueued_request_counts() == Counter(admitted_ids)
            assert all(not batch.ack_returned.is_set() for batch in held_enqueues)
            proxy_batch_ids = {
                request_id: batch.request.batch_id
                for batch in held_enqueues
                for request_id in batch.request_ids
            }

            queued_calls = submit_dispatch_requests(queued_ids)
            queued_states = dict.fromkeys(queued_ids, "REQUEST_STATE_QUEUED")
            await wait_for(
                lambda: read_dispatch_state_names(queued_ids),
                lambda observed: observed == queued_states,
                "the fourth batch to queue while the first three await ACK",
                seconds=3,
            )
            assert prefill_proxy.new_enqueues.empty()
            assert all(not call.done() for call in queued_calls)

            for batch in held_enqueues:
                assert len(batch.response.successes) == batch_size, batch.response
                batch.allow_ack.set()

            admitted_batch_ids = [
                assert_batch_route(route, request_id, workers)
                for request_id, route in zip(
                    admitted_ids, await asyncio.gather(*admitted_calls), strict=True
                )
            ]
            assert (
                sorted(Counter(admitted_batch_ids).values())
                == [batch_size] * inflight_limit
            ), admitted_batch_ids

            assert admitted_batch_ids == [
                proxy_batch_ids[request_id] for request_id in admitted_ids
            ]

            expected_states = dict.fromkeys(admitted_ids, "REQUEST_STATE_ACKNOWLEDGED")
            expected_states.update(queued_states)
            await wait_for(
                lambda: read_dispatch_state_names(request_ids),
                lambda observed: observed == expected_states,
                "three batches acknowledged with the fourth batch still queued",
                seconds=3,
            )
            # A newly submitted batch can briefly be queued even when capacity is free.
            queued_until = asyncio.get_running_loop().time() + 1
            while asyncio.get_running_loop().time() < queued_until:
                observed = await read_dispatch_state_names(request_ids)
                assert observed == expected_states, observed
                assert all(not call.done() for call in queued_calls)
                assert prefill_proxy.new_enqueues.empty()
                await asyncio.sleep(0.1)

            fourth_enqueue = await prefill_proxy.next_enqueue()
            assert Counter(fourth_enqueue.request_ids) == Counter(queued_ids)
            await asyncio.wait_for(fourth_enqueue.admitted.wait(), timeout=5)
            assert len(fourth_enqueue.response.successes) == batch_size, (
                fourth_enqueue.response
            )
            fourth_enqueue.allow_ack.set()
            queued_batch_ids = [
                assert_batch_route(route, request_id, workers)
                for request_id, route in zip(
                    queued_ids, await asyncio.gather(*queued_calls), strict=True
                )
            ]
            assert set(queued_batch_ids) == {fourth_enqueue.request.batch_id}, (
                queued_batch_ids
            )
            assert queued_batch_ids[0] not in admitted_batch_ids, queued_batch_ids
            batch_ids = dict(
                zip(request_ids, admitted_batch_ids + queued_batch_ids, strict=True)
            )
            await asyncio.gather(
                *(
                    check_output_stream(prefill, request_id, output_tokens, timeout=25)
                    for request_id in request_ids
                )
            )
            await wait_for(
                lambda: read_dispatch_state_names(request_ids, batch_ids),
                lambda observed: all(
                    state == "REQUEST_STATE_COMPLETED" for state in observed.values()
                ),
                "Master to record every request as completed",
            )
            assert prefill_proxy.enqueued_request_counts() == Counter(request_ids)
            assert await read_finished_request_counts(prefill) == Counter(request_ids)

    asyncio.run(exercise())
