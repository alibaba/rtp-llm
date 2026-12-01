import asyncio

import pytest
from tests.support.runtime import wait_for

from ..support.master_test_cluster import (
    batch_clients,
    batch_environment,
    update_master_config,
)
from ..support.request_checks import (
    check_output_stream,
)


@pytest.mark.parametrize("bound", ["requests", "kv"])
def test_decode_capacity_rejects_only_excess_requests_and_recovers(
    start_master_test_cluster, rpc_protocol, bound
):
    environment = batch_environment(max_requests=1, inflight_batches=4)
    environment["decode"]["config"]["mock.compute.forward.expression"] = "900"
    availability = {"maxEngineRequests": 1}
    prompt = [1, 2, 3, 4]
    if bound == "kv":
        environment["decode"]["config"]["test_block_num"] = 9
        prompt = list(range(1, 99))
        availability = {"maxKvUsagePercent": 100}
    update_master_config(
        environment,
        scheduler={"queueTimeoutMs": 1100},
        router={"roles": {"decode": {"availability": availability}}},
    )

    async def exercise():
        async with batch_clients(
            start_master_test_cluster, rpc_protocol, environment
        ) as (
            master,
            prefill,
            _,
        ):

            async def schedule_decode_capacity_probe(request_id):
                return await master.schedule(
                    rpc_protocol.text_request(request_id, prompt, max_new_tokens=6)
                )

            first = await schedule_decode_capacity_probe(6500)
            assert first.success and first.enqueued_by_master, first
            receiving = asyncio.create_task(
                check_output_stream(prefill, 6500, 6, timeout=9)
            )
            try:
                second = await schedule_decode_capacity_probe(6501)
                assert not second.success and second.code == 8431, second
                await receiving
                await wait_for(
                    lambda: master.get_request_state(
                        6500, batch_id=first.lifecycle.batch_id
                    ),
                    lambda reply: (
                        reply.found
                        and reply.lifecycle.state
                        == rpc_protocol.schedule.REQUEST_STATE_COMPLETED
                    ),
                    "the Decode slot owner to finish",
                )
                third = await schedule_decode_capacity_probe(6502)
                assert third.success and third.enqueued_by_master, third
                await check_output_stream(prefill, 6502, 6, timeout=9)
                prefill_status = await prefill.worker_status()
                assert {
                    task.request_id for task in prefill_status.finished_task_list
                } == {
                    6500,
                    6502,
                }
            finally:
                receiving.cancel()
                await asyncio.gather(receiving, return_exceptions=True)

    asyncio.run(exercise())
