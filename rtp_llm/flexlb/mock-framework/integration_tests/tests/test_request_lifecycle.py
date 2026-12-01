import asyncio

import grpc
import pytest

from ..support.master_test_cluster import batch_clients, batch_environment
from ..support.request_checks import check_output_stream, wait_for_request_state


def test_client_deadline_cancels_a_queued_request(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1, inflight_batches=1, prefill_ms=2200)
    protocol = rpc_protocol.schedule

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            _,
        ):
            occupying = await master.schedule(
                rpc_protocol.text_request(3200, [1, 2], max_new_tokens=2)
            )
            assert occupying.success, occupying
            request = rpc_protocol.text_request(3201, [1, 2], max_new_tokens=2)
            call = master.schedule(request, timeout=1)
            queued = await wait_for_request_state(
                master, 3201, protocol.REQUEST_STATE_QUEUED
            )
            assert queued.lifecycle.batch_id == 0, queued
            with pytest.raises(grpc.aio.AioRpcError) as deadline:
                await call
            assert deadline.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            await wait_for_request_state(master, 3201, protocol.REQUEST_STATE_CANCELLED)

            await check_output_stream(prefill, 3200, 2)
            next_route = await master.schedule(
                rpc_protocol.text_request(3202, [1, 2], max_new_tokens=2)
            )
            assert next_route.success and next_route.enqueued_by_master, next_route
            await check_output_stream(prefill, 3202, 2)
            status = await prefill.worker_status()
            assert {task.request_id for task in status.finished_task_list} == {
                3200,
                3202,
            }

    asyncio.run(exercise())


def test_duplicate_request_id_does_not_take_original_request_ownership(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1, prefill_ms=1200)

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            _,
        ):
            request = rpc_protocol.text_request(3300, [1, 2], max_new_tokens=2)
            original = await master.schedule(request)
            assert original.success and original.enqueued_by_master, original
            duplicate = await master.schedule(request)
            assert not duplicate.success and duplicate.code == 8406, duplicate

            await check_output_stream(prefill, 3300, 2)
            completed = await wait_for_request_state(
                master,
                3300,
                rpc_protocol.schedule.REQUEST_STATE_COMPLETED,
                batch_id=original.lifecycle.batch_id,
            )
            assert completed.lifecycle.request_id == 3300, completed
            status = await prefill.worker_status()
            assert [task.request_id for task in status.finished_task_list] == [3300]

    asyncio.run(exercise())
