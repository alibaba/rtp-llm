import asyncio
from contextlib import AsyncExitStack

from tests.support.runtime import wait_for

from ..support.master_test_cluster import (
    batch_environment,
    update_master_config,
    wait_for_leader,
    wait_for_workers,
)
from ..support.request_checks import (
    check_output_stream,
    read_master_inflight_status,
    read_request_states,
    routed_prefill_address,
    schedule_text_requests,
)


def test_light_scale_in_keeps_capacity_heavy_scale_in_rejects_and_scale_out_recovers(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1, inflight_batches=1, prefill_ms=1700)
    environment["prefill"]["deployment"] = {"replicas": 3}
    update_master_config(environment, scheduler={"queueTimeoutMs": 950})

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            leader = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            await wait_for_workers(runtime, leader, "decode")
            await wait_for_workers(runtime, leader, "prefill")

            async def wait_for_idle_prefills(count):
                await wait_for(
                    lambda: read_master_inflight_status(master_node["http"]),
                    lambda inflight_status: (
                        len(inflight_status["prefill_endpoints"]) == count
                        and all(
                            worker["inflight_batches"] == 0 and worker["cache_indexed"]
                            for worker in inflight_status["prefill_endpoints"]
                        )
                    ),
                    f"{count} idle and initialized Prefills",
                )

            async def check_requests_after_scaling(base_id, count, *, successes):
                async with (
                    rpc_protocol.master_client(leader) as master,
                    AsyncExitStack() as engines,
                ):
                    request_ids = range(base_id, base_id + count)
                    calls = schedule_text_requests(
                        master, rpc_protocol, request_ids, [1, 2], output_tokens=2
                    )
                    if successes < count:
                        states = rpc_protocol.schedule
                        await wait_for(
                            lambda: read_request_states(master, request_ids),
                            lambda replies: (
                                sorted(
                                    reply.lifecycle.state
                                    for reply in replies
                                    if reply.found
                                )
                                == [
                                    states.REQUEST_STATE_QUEUED,
                                    states.REQUEST_STATE_ACKNOWLEDGED,
                                ]
                            ),
                            "the reduced topology to queue one request while processing the other",
                        )
                    routes = await asyncio.gather(*calls)
                    assert sum(route.success for route in routes) == successes, routes
                    routed_prefill_addresses = set()
                    for request_id, route in zip(request_ids, routes, strict=True):
                        if not route.success:
                            assert route.code == 8431, route
                            continue
                        assert route.enqueued_by_master, route
                        address = routed_prefill_address(route)
                        routed_prefill_addresses.add(address)
                        prefill = await engines.enter_async_context(
                            rpc_protocol.engine_client(address)
                        )
                        await check_output_stream(prefill, request_id, 2)
                    assert len(routed_prefill_addresses) == successes, (
                        routed_prefill_addresses
                    )

            await runtime.engines.scale_in("prefill", None, 1)
            await wait_for_workers(runtime, leader, "prefill")
            await wait_for_idle_prefills(2)
            await check_requests_after_scaling(7200, 2, successes=2)
            await runtime.engines.scale_in("prefill", None, 1)
            await wait_for_workers(runtime, leader, "prefill")
            await wait_for_idle_prefills(1)
            await check_requests_after_scaling(7210, 2, successes=1)
            await wait_for_idle_prefills(1)
            await check_requests_after_scaling(7212, 1, successes=1)
            await runtime.engines.scale_out("prefill", 1)
            await wait_for_workers(runtime, leader, "prefill")
            await wait_for_idle_prefills(2)
            await check_requests_after_scaling(7220, 2, successes=2)

    asyncio.run(exercise())
