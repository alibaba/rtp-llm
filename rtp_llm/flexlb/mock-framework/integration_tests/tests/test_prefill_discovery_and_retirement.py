import asyncio
import json
from contextlib import AsyncExitStack

import pytest
from tests.support.runtime import wait_for

from ..support.engine_rpc_proxy import intercept_engine
from ..support.master_test_cluster import (
    batch_environment,
    update_master_config,
    wait_for_leader,
    wait_for_workers,
)
from ..support.request_checks import (
    check_generation_stream,
    complete_batch_request,
    fetch_routed_output,
    read_master_inflight_status,
    routed_prefill_identity,
)


def worker_environment(**settings):
    environment = batch_environment(max_requests=1, **settings)
    update_master_config(
        environment,
        workerRegistry={
            "health": {
                "statusPollIntervalMs": 50,
                "statusRpcTimeoutMs": 250,
                "statusStaleAfterMs": 750,
                "cleanupIntervalMs": 100,
            }
        },
    )
    return environment


async def registered_prefill_ids(master, *, cache_indexed=False):
    inflight_status = await read_master_inflight_status(master["http"])
    return {
        worker["ip_port"]
        for worker in inflight_status["prefill_endpoints"]
        if not cache_indexed or worker["cache_indexed"]
    }


async def master_and_prefills(runtime):
    leader = await wait_for_leader(runtime)
    (master,) = runtime.topology.list_active_endpoints("master")
    assert master["rpc"] == leader
    await wait_for_workers(runtime, leader, "prefill")
    await wait_for_workers(runtime, leader, "decode")
    return master, runtime.topology.list_active_endpoints("prefill")


@pytest.mark.parametrize("unresponsive_workers", [1, 2])
def test_unresponsive_discovered_prefills_cannot_receive_requests(
    start_master_test_cluster, rpc_protocol, unresponsive_workers
):
    async def exercise():
        async with (
            start_master_test_cluster(worker_environment()) as runtime,
            AsyncExitStack() as intercepted,
        ):
            master, (healthy,) = await master_and_prefills(runtime)
            assert (
                await complete_batch_request(rpc_protocol, master["rpc"], 6100)
                == healthy["rpc"]
            )
            poisoned = []
            for index in range(unresponsive_workers):
                address, service = await intercepted.enter_async_context(
                    intercept_engine(
                        rpc_protocol, healthy["rpc"], hold_status=asyncio.Event()
                    )
                )
                worker_id = f"prefill-unresponsive-{index}"
                runtime.topology.register(
                    worker_id,
                    "prefill",
                    healthy["control"],
                    {**healthy, "id": worker_id, "rpc": address},
                )
                poisoned.append(service)
            for service in poisoned:
                await asyncio.wait_for(service.status_requested.wait(), timeout=12)
            for request_id in range(6101, 6105):
                selected = await complete_batch_request(
                    rpc_protocol, master["rpc"], request_id
                )
                assert selected == healthy["rpc"]
            assert all(not service.enqueues for service in poisoned)

    asyncio.run(exercise())


def test_killed_prefill_keeps_discovery_entry_but_master_routes_to_survivor(
    start_master_test_cluster, rpc_protocol
):
    environment = worker_environment()

    environment["prefill"]["deployment"] = {"replicas": 2}

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            master, prefills = await master_and_prefills(runtime)
            initial_ids = await wait_for(
                lambda: registered_prefill_ids(master, cache_indexed=True),
                lambda identities: len(identities) == 2,
                "both initial Prefills to report status and initialize their cache indexes",
            )
            async with rpc_protocol.master_client(master["rpc"]) as client:
                request = rpc_protocol.text_request(6199, [1, 2], max_new_tokens=2)
                route = await client.schedule(request)
            assert route.success and route.enqueued_by_master, route
            survivor_id = routed_prefill_identity(route)
            survivor_rpc = await fetch_routed_output(rpc_protocol, route, 6199, 2)
            assert survivor_id in initial_ids
            assert survivor_rpc in {node["rpc"] for node in prefills}
            (killed,) = [node for node in prefills if node["rpc"] != survivor_rpc]
            errors = await runtime.supervisor.stop_intentionally(
                killed["id"], mode="kill"
            )
            assert not errors, errors
            assert len(runtime.topology.list_active_endpoints("prefill")) == 2
            await wait_for(
                lambda: registered_prefill_ids(master),
                lambda observed: observed == {survivor_id},
                "Master to retire the dead Prefill",
            )
            for request_id in range(6200, 6203):
                selected = await complete_batch_request(
                    rpc_protocol, master["rpc"], request_id
                )
                assert selected == survivor_rpc

    asyncio.run(exercise())


def test_two_previously_healthy_prefills_missing_status_are_retired(
    start_master_test_cluster, rpc_protocol
):
    async def exercise():
        async with (
            start_master_test_cluster(worker_environment()) as runtime,
            AsyncExitStack() as intercepted,
        ):
            master, (healthy,) = await master_and_prefills(runtime)
            responsive = asyncio.Event()
            responsive.set()
            (healthy_id,) = await wait_for(
                lambda: registered_prefill_ids(master),
                lambda identities: len(identities) == 1,
                "the healthy Prefill identity before registering proxies",
            )
            proxy_worker_ids = set()
            proxies = []
            for index in range(2):
                address, proxy = await intercepted.enter_async_context(
                    intercept_engine(
                        rpc_protocol, healthy["rpc"], hold_status=responsive
                    )
                )
                worker_id = f"prefill-status-{index}"
                runtime.topology.register(
                    worker_id,
                    "prefill",
                    healthy["control"],
                    {**healthy, "id": worker_id, "rpc": address},
                )
                await asyncio.wait_for(proxy.status_requested.wait(), timeout=12)
                prior_ids = {healthy_id} | proxy_worker_ids
                registered = await wait_for(
                    lambda: registered_prefill_ids(master),
                    lambda observed, prior_ids=prior_ids: (
                        prior_ids < observed and len(observed - prior_ids) == 1
                    ),
                    f"Prefill proxy {address} to appear beside existing workers",
                )
                proxy_worker_ids.update(registered - prior_ids)
                proxies.append(proxy)
            responsive.clear()
            await wait_for(
                lambda: registered_prefill_ids(master),
                lambda observed: observed == {healthy_id},
                "both unresponsive Prefills to be retired independently",
            )
            assert len(runtime.topology.list_active_endpoints("prefill")) == 3
            for request_id in range(6250, 6253):
                assert (
                    await complete_batch_request(
                        rpc_protocol, master["rpc"], request_id
                    )
                    == healthy["rpc"]
                )
            assert all(not proxy.enqueues for proxy in proxies)

    asyncio.run(exercise())


def test_replacement_prefill_serves_after_original_is_removed(
    start_master_test_cluster, rpc_protocol
):
    async def exercise():
        async with start_master_test_cluster(worker_environment()) as runtime:
            master, (original,) = await master_and_prefills(runtime)
            assert (
                await complete_batch_request(rpc_protocol, master["rpc"], 6300)
                == original["rpc"]
            )
            (created,) = await runtime.engines.scale_out("prefill", 1)
            await wait_for_workers(runtime, master["rpc"], "prefill")
            await runtime.engines.scale_in("prefill", [original["rpc"]], None)
            await wait_for_workers(runtime, master["rpc"], "prefill")
            assert created != original["rpc"]
            assert (
                await complete_batch_request(rpc_protocol, master["rpc"], 6301)
                == created
            )

    asyncio.run(exercise())


def test_prefill_scale_to_zero_rejects_requests_until_worker_is_restored(
    start_master_test_cluster, rpc_protocol
):
    environment = worker_environment(
        scheduler_type="DIRECT", dispatcher_type="NON_BATCH"
    )

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            master, (initial,) = await master_and_prefills(runtime)
            await wait_for(
                lambda: registered_prefill_ids(master, cache_indexed=True),
                lambda addresses: len(addresses) == 1,
                "the initial Prefill to enter the Master's routing registry",
            )
            await runtime.engines.scale_in("prefill", [initial["rpc"]], None)
            assert not runtime.topology.list_active_endpoints("prefill")
            discovery_file = (
                runtime.records.directory
                / "components"
                / master["id"]
                / "discovery.json"
            )
            assert json.loads(discovery_file.read_text())["p-domain"] == []
            await wait_for(
                lambda: registered_prefill_ids(master),
                lambda addresses: not addresses,
                "the retired Prefill to leave the Master's routing registry",
            )
            async with rpc_protocol.master_client(master["rpc"]) as client:
                rejected = await client.schedule(
                    rpc_protocol.text_request(6350, [1, 2], max_new_tokens=2),
                    timeout=3,
                )
            assert not rejected.success and rejected.code == 8402, rejected
            assert not rejected.server_status, rejected
            (restored,) = await runtime.engines.scale_out("prefill", 1)
            await wait_for_workers(runtime, master["rpc"], "prefill")
            (restored_id,) = await wait_for(
                lambda: registered_prefill_ids(master, cache_indexed=True),
                lambda observed: len(observed) == 1,
                "the replacement Prefill to enter the Master's routing registry",
            )
            request = rpc_protocol.text_request(6351, [1, 2], max_new_tokens=2)
            async with rpc_protocol.master_client(master["rpc"]) as client:
                recovered = await client.schedule(request)
            assert recovered.success, recovered
            (prefill,) = [
                worker for worker in recovered.server_status if worker.role == "PREFILL"
            ]
            assert f"{prefill.server_ip}:{prefill.grpc_port}" == restored, recovered
            assert routed_prefill_identity(recovered) == restored_id
            async with rpc_protocol.engine_client(restored) as engine:
                await check_generation_stream(
                    engine.generate(rpc_protocol.apply_route(request, recovered)),
                    6351,
                    2,
                )

    asyncio.run(exercise())
