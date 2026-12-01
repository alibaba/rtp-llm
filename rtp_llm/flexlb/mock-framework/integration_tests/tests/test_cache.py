import asyncio

import pytest
from mock_framework.execution.transport import invoke
from tests.support.runtime import wait_for

from ..support.master_test_cluster import (
    batch_environment,
    update_master_config,
    wait_for_leader,
    wait_for_workers,
)
from ..support.prometheus_checks import prometheus_recipe, wait_for_positive_metric
from ..support.request_checks import (
    check_output_stream,
    complete_batch_request,
    fetch_routed_output,
    read_master_inflight_status,
    routed_prefill_address,
    routed_prefill_identity,
)


async def read_global_cache_index(master_control):
    async with asyncio.timeout(3):
        snapshot = await invoke(master_control, "master/cache/index/get", {}, 3)
    return {
        int(block_key): set(worker_ids)
        for block_key, worker_ids in snapshot["workersByBlockKey"].items()
    }


def test_master_indexes_warm_prefix_and_removes_retired_worker_index(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1)
    environment["prefill"]["config"]["reuse_cache"] = True
    update_master_config(
        environment,
        router={
            "roles": {
                "prefill": {
                    "cacheAffinity": {"minPrefixHitPercent": 10, "maxExtraTtftMs": 500}
                }
            }
        },
    )
    prefix = list(range(1, 21))

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            leader = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            (hot,) = await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")
            assert (
                await complete_batch_request(
                    rpc_protocol, leader, 7100, tokens=prefix, reuse_cache=True
                )
                == hot
            )
            async with rpc_protocol.engine_client(hot) as engine:
                cache = await wait_for(
                    engine.cache_status,
                    lambda value: bool(value.cache_key_list or value.cache_keys),
                    "the Prefill to report cached block keys",
                )
                (key,) = cache.cache_key_list or list(cache.cache_keys)

            async def read_prefill_cache_indexes():
                snapshot = await read_master_inflight_status(master_node["http"])
                return {row["ip_port"]: row for row in snapshot["prefill_endpoints"]}

            await wait_for(
                read_prefill_cache_indexes,
                lambda indexes: (
                    len(indexes) == 1
                    and all(
                        row["cache_indexed"] and row["cache_key_size"] == 1
                        for row in indexes.values()
                    )
                ),
                "Master to index the cached block",
            )
            (cold,) = await runtime.engines.scale_out("prefill", 1)
            await wait_for_workers(runtime, leader, "prefill")
            async with rpc_protocol.master_client(leader) as master:
                warm = rpc_protocol.text_request(
                    7101, prefix, max_new_tokens=2, reuse_cache=True
                )
                warm.block_cache_keys.append(key)
                route = await master.schedule(warm)
                assert route.success and route.enqueued_by_master, route
                assert routed_prefill_address(route) == hot, route
                retired_index_id = routed_prefill_identity(route)
                indexes = await read_prefill_cache_indexes()
                assert indexes[retired_index_id]["cache_key_size"] == 1, indexes
                await wait_for(
                    lambda: read_global_cache_index(master_node["control"]),
                    lambda workers_by_key: (
                        workers_by_key.get(key) == {retired_index_id}
                    ),
                    f"cached block {key} to map to {retired_index_id}",
                )
                await fetch_routed_output(rpc_protocol, route, 7101, 2)

            await runtime.engines.scale_in("prefill", [hot], None)
            assert await wait_for_workers(runtime, leader, "prefill") == [cold]
            indexes_after_retirement = await wait_for(
                read_prefill_cache_indexes,
                lambda indexes: (
                    retired_index_id not in indexes
                    and len(indexes) == 1
                    and all(
                        row["cache_indexed"] and row["cache_key_size"] == 0
                        for row in indexes.values()
                    )
                ),
                "Master to retain only the cold worker's empty cache index",
            )
            await wait_for(
                lambda: read_global_cache_index(master_node["control"]),
                lambda workers_by_key: key not in workers_by_key,
                f"cached block {key} to disappear from the global index",
            )
            async with rpc_protocol.master_client(leader) as master:
                route = await master.schedule(
                    rpc_protocol.text_request(7102, prefix, max_new_tokens=2)
                )
                assert route.success and route.enqueued_by_master, route
                assert routed_prefill_address(route) == cold, route
                assert set(indexes_after_retirement) == {routed_prefill_identity(route)}
                await fetch_routed_output(rpc_protocol, route, 7102, 2)

    asyncio.run(exercise())


@pytest.mark.parametrize("affinity_mode", ["affinity-on", "over-cap"])
def test_affinity_controls_routing_when_cached_worker_is_busier(
    start_master_test_cluster, rpc_protocol, affinity_mode
):
    expect_cache_leader = affinity_mode == "affinity-on"
    environment = batch_environment(max_requests=1, inflight_batches=3)
    environment["prefill"]["config"]["reuse_cache"] = True
    environment["prefill"]["config"]["mock.compute.forward.expression"] = (
        "20 * maxInputTokens"
    )
    prefill_config = {
        "executionTimeEstimator": {"expression": "20 * sum(computeTokens)"},
        "cacheAffinity": {
            "minPrefixHitPercent": 20,
            "maxExtraTtftMs": 10000 if expect_cache_leader else 5,
        },
    }
    update_master_config(environment, router={"roles": {"prefill": prefill_config}})

    async def exercise():
        async with start_master_test_cluster(
            environment,
            prometheus=prometheus_recipe(),
        ) as runtime:
            leader = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            (hot,) = await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")
            prefix = list(range(1, 21))
            assert (
                await complete_batch_request(
                    rpc_protocol, leader, 7150, tokens=prefix, reuse_cache=True
                )
                == hot
            )
            (cold,) = await runtime.engines.scale_out("prefill", 1)
            await wait_for_workers(runtime, leader, "prefill")
            await wait_for(
                lambda: read_master_inflight_status(master_node["http"]),
                lambda inflight_status: (
                    len(inflight_status["prefill_endpoints"]) == 2
                    and sorted(
                        worker["cache_key_size"]
                        for worker in inflight_status["prefill_endpoints"]
                    )
                    == [0, 1]
                ),
                "both Prefills and exactly one indexed warm prefix",
            )

            async with (
                rpc_protocol.master_client(leader) as master,
                rpc_protocol.engine_client(hot) as hot_engine,
                rpc_protocol.engine_client(cold) as cold_engine,
            ):
                cache = await hot_engine.cache_status()
                (block_key,) = cache.cache_key_list or list(cache.cache_keys)

                async def schedule_cache_probe(
                    request_id, tokens, *, use_warm_prefix=True
                ):
                    request = rpc_protocol.text_request(
                        request_id, tokens, max_new_tokens=2, reuse_cache=True
                    )
                    if use_warm_prefix:
                        request.block_cache_keys.append(block_key)
                    reply = await master.schedule(request)
                    assert reply.success and reply.enqueued_by_master, reply
                    return reply

                blocker_tokens = prefix + [21] * 160
                blocker_route = await schedule_cache_probe(7151, blocker_tokens)
                assert routed_prefill_address(blocker_route) == hot
                await wait_for(
                    hot_engine.worker_status,
                    lambda worker_status: any(
                        task.request_id == 7151 and not task.is_waiting
                        for task in worker_status.running_task_info
                    ),
                    "the hot worker to start the longer Prefill request",
                )
                # A same-length request with no matching prefix establishes the
                # baseline placement before the warm-prefix probe.
                baseline_route = await schedule_cache_probe(
                    7155, list(range(201, 221)), use_warm_prefix=False
                )
                assert routed_prefill_address(baseline_route) == cold
                await check_output_stream(cold_engine, 7155, 2)
                busy_status = await hot_engine.worker_status()
                assert any(
                    task.request_id == 7151 and not task.is_waiting
                    for task in busy_status.running_task_info
                ), busy_status
                probe_route = await schedule_cache_probe(7152, prefix)
                selected = routed_prefill_address(probe_route)
                assert selected == (hot if expect_cache_leader else cold), selected
                selected_engine = hot_engine if expect_cache_leader else cold_engine
                if expect_cache_leader:
                    assert (
                        routed_prefill_address(await schedule_cache_probe(7153, prefix))
                        == hot
                    )
                    cold_tokens = list(range(101, 121))
                    cold_route = await schedule_cache_probe(
                        7154, cold_tokens, use_warm_prefix=False
                    )
                    assert routed_prefill_address(cold_route) == cold
                    await check_output_stream(cold_engine, 7154, 2)
                await asyncio.gather(
                    check_output_stream(hot_engine, 7151, 2, timeout=9),
                    check_output_stream(selected_engine, 7152, 2, timeout=9),
                )
                selected_worker_status = await selected_engine.worker_status()
                (probe,) = [
                    task
                    for task in selected_worker_status.finished_task_list
                    if task.request_id == 7152
                ]
                assert probe.prefix_length == (16 if expect_cache_leader else 0), probe
                if expect_cache_leader:
                    await check_output_stream(hot_engine, 7153, 2, timeout=9)
                    hot_worker_status = await hot_engine.worker_status()
                    prefix_hits = {
                        task.request_id: task.prefix_length
                        for task in hot_worker_status.finished_task_list
                        if task.request_id in (7152, 7153)
                    }
                    assert prefix_hits == {7152: 16, 7153: 16}, prefix_hits
                if runtime.monitoring:
                    decision = "CACHE_LEADER" if expect_cache_leader else "OVER_CAP"
                    await wait_for_positive_metric(
                        runtime.monitoring,
                        f'flexlb_app_cache_affinity_decision_qps_total{{decision="{decision}"}}',
                    )

    asyncio.run(exercise())


def test_retiring_prefill_keeps_shared_cache_key_on_surviving_worker(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=1, inflight_batches=1)
    environment["prefill"]["config"]["reuse_cache"] = True
    environment["prefill"]["config"]["mock.compute.forward.expression"] = (
        "20 * maxInputTokens"
    )
    update_master_config(
        environment,
        router={
            "roles": {
                "prefill": {
                    "executionTimeEstimator": {"expression": "20 * sum(computeTokens)"},
                    "cacheAffinity": {
                        "minPrefixHitPercent": 1,
                        "maxExtraTtftMs": 10000,
                    },
                }
            }
        },
    )
    prefix = list(range(1, 21))

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            leader = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            (retiring_address,) = await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")
            async with rpc_protocol.master_client(leader) as master:
                retiring_route = await master.schedule(
                    rpc_protocol.text_request(
                        7160, prefix, max_new_tokens=2, reuse_cache=True
                    )
                )
                assert retiring_route.success and retiring_route.enqueued_by_master
                assert (
                    await fetch_routed_output(rpc_protocol, retiring_route, 7160, 2)
                    == retiring_address
                )
                retiring_id = routed_prefill_identity(retiring_route)
                async with rpc_protocol.engine_client(
                    retiring_address
                ) as retiring_engine:
                    cache = await wait_for(
                        retiring_engine.cache_status,
                        lambda state: bool(state.cache_key_list or state.cache_keys),
                        "the original Prefill to report its cached prefix",
                    )
                    (shared_key,) = cache.cache_key_list or list(cache.cache_keys)

                (survivor_address,) = await runtime.engines.scale_out("prefill", 1)
                await wait_for_workers(runtime, leader, "prefill")
                await wait_for(
                    lambda: read_master_inflight_status(master_node["http"]),
                    lambda status: (
                        len(status["prefill_endpoints"]) == 2
                        and all(
                            worker["cache_indexed"]
                            for worker in status["prefill_endpoints"]
                        )
                    ),
                    "both Prefills to be ready for routing",
                )
                # Route a longer cache hit to the original Prefill, then send the same
                # prefix without a routing key so the idle Worker can cache it too.
                blocker_request = rpc_protocol.text_request(
                    7161, prefix + [101] * 256, max_new_tokens=2, reuse_cache=True
                )
                blocker_request.block_cache_keys.append(shared_key)
                blocker = await master.schedule(blocker_request)
                assert (
                    blocker.success
                    and routed_prefill_address(blocker) == retiring_address
                )
                async with (
                    rpc_protocol.engine_client(retiring_address) as retiring_engine,
                    asyncio.TaskGroup() as streams,
                ):
                    streams.create_task(
                        check_output_stream(retiring_engine, 7161, 2, timeout=12)
                    )
                    survivor_route = await master.schedule(
                        rpc_protocol.text_request(
                            7162, prefix, max_new_tokens=2, reuse_cache=True
                        )
                    )
                    assert survivor_route.success and survivor_route.enqueued_by_master
                    assert (
                        await fetch_routed_output(rpc_protocol, survivor_route, 7162, 2)
                        == survivor_address
                    )
                    survivor_id = routed_prefill_identity(survivor_route)
                    assert survivor_id != retiring_id

            async def read_shared_key_owners():
                index = await read_global_cache_index(master_node["control"])
                return index.get(shared_key)

            await wait_for(
                read_shared_key_owners,
                lambda owners: owners == {retiring_id, survivor_id},
                f"shared key {shared_key} to map to both Prefills",
            )
            await runtime.engines.scale_in("prefill", [retiring_address], None)
            assert await wait_for_workers(runtime, leader, "prefill") == [
                survivor_address
            ]
            await wait_for(
                read_shared_key_owners,
                lambda owners: owners == {survivor_id},
                f"shared key {shared_key} to map only to the surviving Prefill",
            )

    asyncio.run(exercise())
