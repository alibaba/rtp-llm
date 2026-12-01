import asyncio
from collections import Counter
from contextlib import AsyncExitStack

import grpc
import pytest
from tests.support.runtime import wait_for

from ..support.engine_rpc_proxy import intercept_engine
from ..support.master_test_cluster import (
    batch_clients_with_prefill_proxy,
    batch_environment,
    replace_worker_address,
    update_master_config,
    wait_for_leader,
    wait_for_workers,
)
from ..support.request_checks import (
    check_output_stream,
    read_finished_request_counts,
)


async def wait_for_stage(event):
    await asyncio.wait_for(event.wait(), timeout=5)


@pytest.mark.parametrize("ordering", ["PRIORITY", "FIFO"])
def test_prefill_backlog_dispatches_in_configured_order(
    start_master_test_cluster, rpc_protocol, ordering
):
    environment = batch_environment(max_requests=1, inflight_batches=1)
    update_master_config(environment, scheduler={"ordering": {"type": ordering}})
    priorities = (20, 80, 50, 20, 80, 50, 20, 80, 50, 20, 80, 50)
    queued = dict(zip(range(4001, 4013), priorities))
    high_priority = [4002, 4005, 4008, 4011]
    medium_priority = [4003, 4006, 4009, 4012]
    low_priority = [4001, 4004, 4007, 4010]
    expected_order = (
        high_priority + medium_priority + low_priority
        if ordering == "PRIORITY"
        else list(queued)
    )
    queued_state = rpc_protocol.schedule.REQUEST_STATE_QUEUED

    async def exercise():
        async with batch_clients_with_prefill_proxy(
            start_master_test_cluster, rpc_protocol, environment, hold_admission=True
        ) as (master, prefill, prefill_rpc_proxy, _):
            requests = {
                4000: master.schedule(
                    rpc_protocol.text_request(4000, [1, 2], max_new_tokens=2),
                    timeout=20,
                )
            }
            occupying = await prefill_rpc_proxy.next_enqueue()
            assert occupying.request_ids == [4000]
            for request_id, priority in queued.items():
                requests[request_id] = master.schedule(
                    rpc_protocol.text_request(
                        request_id, [1, 2], max_new_tokens=2, priority=priority
                    ),
                    timeout=20,
                )
                await wait_for(
                    lambda request_id=request_id: master.get_request_state(request_id),
                    lambda reply: reply.found and reply.lifecycle.state == queued_state,
                    f"request {request_id} to enter the queue",
                    seconds=3,
                )
            assert prefill_rpc_proxy.new_enqueues.empty()

            occupying.allow_admission.set()
            for request_id in expected_order:
                enqueue = await prefill_rpc_proxy.next_enqueue()
                assert enqueue.request_ids == [request_id]
                enqueue.allow_admission.set()
                route = await requests[request_id]
                assert route.success and route.enqueued_by_master, route
                assert route.lifecycle.batch_id == enqueue.request.batch_id, route
            route = await requests[4000]
            assert route.success and route.enqueued_by_master, route
            assert route.lifecycle.batch_id == occupying.request.batch_id, route
            await asyncio.gather(
                *(
                    check_output_stream(prefill, request_id, 2)
                    for request_id in requests
                )
            )
            assert [batch.request_ids for batch in prefill_rpc_proxy.enqueues] == [
                [request_id] for request_id in [4000, *expected_order]
            ]
            assert await read_finished_request_counts(prefill) == Counter(
                requests.keys()
            )

    asyncio.run(exercise())


def test_slow_admission_keeps_schedule_pending_until_engine_accepts(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1)

    async def exercise():
        async with batch_clients_with_prefill_proxy(
            start_master_test_cluster, rpc_protocol, environment, hold_admission=True
        ) as (master, prefill, prefill_rpc_proxy, _):
            call = master.schedule(
                rpc_protocol.text_request(4200, [1, 2], max_new_tokens=2)
            )
            enqueue = await prefill_rpc_proxy.next_enqueue()
            assert enqueue.request_ids == [4200]
            prefill_status = await prefill.worker_status()
            assert (
                not prefill_status.running_task_info
                and not prefill_status.finished_task_list
            )
            assert not enqueue.admitted.is_set()
            assert not call.done()

            enqueue.allow_admission.set()
            route = await call
            assert route.success and route.enqueued_by_master, route
            assert route.lifecycle.batch_id == enqueue.request.batch_id, route
            await check_output_stream(prefill, 4200, 2)
            assert len(prefill_rpc_proxy.enqueues) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("termination", ["cancel", "timeout"])
def test_late_ack_preserves_the_original_terminal_state(
    start_master_test_cluster, rpc_protocol, termination
):
    environment = batch_environment(max_requests=1, inflight_batches=1, prefill_ms=2800)
    states = rpc_protocol.schedule
    expected = states.REQUEST_STATE_CANCELLED
    if termination == "timeout":
        update_master_config(
            environment, requestLifecycle={"request": {"timeoutMs": 900}}
        )
        expected = states.REQUEST_STATE_TIMED_OUT

    async def exercise():
        async with batch_clients_with_prefill_proxy(
            start_master_test_cluster,
            rpc_protocol,
            environment,
            hold_ack=True,
            withhold_status_id=4300 if termination == "timeout" else None,
        ) as (master, prefill, prefill_rpc_proxy, _):
            call = master.schedule(
                rpc_protocol.text_request(4300, [1, 2], max_new_tokens=2)
            )
            enqueue = await prefill_rpc_proxy.next_enqueue()
            await wait_for_stage(enqueue.admitted)
            assert len(enqueue.response.successes) == 1, enqueue.response
            if termination == "timeout":
                await wait_for_stage(prefill_rpc_proxy.withheld_status_seen)
            else:
                reply = await master.cancel(
                    4300, reason=states.CANCEL_REASON_CLIENT_CANCELLED
                )
                assert reply.found, reply
            terminal = await wait_for(
                lambda: master.get_request_state(
                    4300, batch_id=enqueue.request.batch_id
                ),
                lambda reply: reply.found and reply.lifecycle.state == expected,
                f"the original request to reach {termination} before the ACK",
                seconds=4,
            )
            assert not enqueue.ack_returned.is_set()
            enqueue.allow_ack.set()
            await wait_for_stage(enqueue.rpc_finished)
            assert enqueue.ack_returned.is_set() and not enqueue.rpc_cancelled
            route = await call
            assert not route.success, route
            after = await master.get_request_state(
                4300, batch_id=enqueue.request.batch_id
            )
            assert after.lifecycle == terminal.lifecycle, after

            follow_up_schedule_call = master.schedule(
                rpc_protocol.text_request(4301, [1, 2], max_new_tokens=2)
            )
            next_batch = await prefill_rpc_proxy.next_enqueue()
            assert next_batch.request_ids == [4301]
            next_batch.allow_ack.set()
            assert (await follow_up_schedule_call).success
            await check_output_stream(prefill, 4301, 2, timeout=12)
            assert [batch.request_ids for batch in prefill_rpc_proxy.enqueues] == [
                [4300],
                [4301],
            ]

    asyncio.run(exercise())


def test_healthy_worker_completes_while_other_worker_has_an_unanswered_enqueue(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1, inflight_batches=1)
    environment["prefill"]["config"]["mock.compute.forward.expression"] = (
        "250 * maxInputTokens"
    )
    environment["prefill"]["deployment"] = {"replicas": 2}

    async def exercise():
        async with (
            start_master_test_cluster(environment) as runtime,
            AsyncExitStack() as proxies,
        ):
            targets = []
            for worker in runtime.topology.list_active_endpoints("prefill"):
                address, proxy = await proxies.enter_async_context(
                    intercept_engine(rpc_protocol, worker["rpc"], hold_ack=True)
                )
                targets.append((worker["rpc"], proxy))
                replace_worker_address(runtime, worker, address)
            leader = await wait_for_leader(runtime)
            await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")

            async with rpc_protocol.master_client(leader) as master:
                first = master.schedule(
                    rpc_protocol.text_request(4400, list(range(1, 9)), max_new_tokens=2)
                )
                pending = [
                    asyncio.create_task(proxy.next_enqueue()) for _, proxy in targets
                ]
                try:
                    done, _ = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    (slow,) = done
                    slow_batch = slow.result()
                    assert slow_batch.request_ids == [4400]
                    await wait_for_stage(slow_batch.admitted)
                    fast_index = 1 - pending.index(slow)
                    second = master.schedule(
                        rpc_protocol.text_request(4401, [3, 4], max_new_tokens=2)
                    )
                    fast_batch = await pending[fast_index]
                    assert fast_batch.request_ids == [4401]
                    fast_batch.allow_ack.set()
                    assert (await second).success
                    async with rpc_protocol.engine_client(
                        targets[fast_index][0]
                    ) as fast_engine:
                        await check_output_stream(fast_engine, 4401, 2)
                    assert not slow_batch.ack_returned.is_set()
                    slow_batch.allow_ack.set()
                    assert (await first).success
                    async with rpc_protocol.engine_client(
                        targets[1 - fast_index][0]
                    ) as slow_engine:
                        await check_output_stream(slow_engine, 4400, 2)
                finally:
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(exercise())


def test_execution_failure_is_reported_once_and_not_retried(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1)
    environment["prefill"]["config"]["mock.compute.forward.expression"] = (
        "totalInputTokens - 4"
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
            rejected = await master.schedule(
                rpc_protocol.text_request(4500, [1, 2], max_new_tokens=3)
            )
            enqueue = await prefill_rpc_proxy.next_enqueue()
            assert enqueue.request_ids == [4500]
            assert [item.request_id for item in enqueue.response.successes] == [4500]
            if rejected.success:
                with pytest.raises(grpc.aio.AioRpcError) as failure:
                    await prefill.fetch_response(4500).read()
                assert failure.value.code() == grpc.StatusCode.INTERNAL
            await wait_for(
                lambda: master.get_request_state(
                    4500, batch_id=enqueue.request.batch_id
                ),
                lambda reply: (
                    reply.found and reply.lifecycle.state == states.REQUEST_STATE_FAILED
                ),
                "Master to record the engine execution failure",
            )
            resolved = await master.schedule(
                rpc_protocol.text_request(4501, list(range(1, 9)), max_new_tokens=2)
            )
            assert resolved.success, resolved
            await check_output_stream(prefill, 4501, 2)
            assert [batch.request_ids for batch in prefill_rpc_proxy.enqueues] == [
                [4500],
                [4501],
            ]
            assert await read_finished_request_counts(prefill) == Counter((4500, 4501))

    asyncio.run(exercise())
