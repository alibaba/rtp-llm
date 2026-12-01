import asyncio

import pytest

from ..support.master_test_cluster import (
    batch_clients,
    batch_environment,
)
from ..support.request_checks import (
    check_generation_stream,
)


@pytest.mark.parametrize("scheduler", ["DIRECT", "QUEUE"])
def test_non_batch_route_only_executes_after_client_starts_engine_rpc(
    start_master_test_cluster, rpc_protocol, scheduler
):
    environment = batch_environment(
        max_requests=1, scheduler_type=scheduler, dispatcher_type="NON_BATCH"
    )

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            workers,
        ):
            request = rpc_protocol.text_request(5100, [1, 2], max_new_tokens=3)
            route = await master.schedule(request)
            assert route.success and not route.enqueued_by_master, route
            assert {
                worker.role: f"{worker.server_ip}:{worker.grpc_port}"
                for worker in route.server_status
            } == workers, route
            before = await prefill.worker_status()
            assert not before.running_task_info and not before.finished_task_list
            await check_generation_stream(
                prefill.generate(rpc_protocol.apply_route(request, route)), 5100, 3
            )
            after = await prefill.worker_status()
            assert [task.request_id for task in after.finished_task_list] == [5100]

    asyncio.run(exercise())
