import asyncio
from collections import Counter

import grpc
import pytest
from mock_framework.execution import ExecutionError
from mock_framework.execution.roles.master import master_port
from tests.support.runtime import current_leaders, wait_for

from ..support.master_test_cluster import (
    batch_environment,
    wait_for_leader,
    wait_for_workers,
)
from ..support.prometheus_checks import prometheus_recipe, wait_for_positive_metric
from ..support.request_checks import (
    check_output_stream,
    complete_batch_request,
)


@pytest.fixture
def two_master_addresses():
    try:
        master_port(2)
    except ExecutionError as error:
        if "enable loopback aliases" not in str(error):
            raise
        pytest.skip(str(error))


def test_election_and_takeover_have_separate_request_success_rates(
    start_master_test_cluster, rpc_protocol, two_master_addresses
):
    environment = batch_environment(max_requests=1)
    environment["master"]["deployment"] = {"replicas": 2}

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            leader = await wait_for_leader(runtime)
            (follower,) = [
                node["rpc"]
                for node in runtime.topology.list_active_endpoints("master")
                if node["rpc"] != leader
            ]
            (prefill_address,) = await wait_for_workers(runtime, follower, "prefill")
            await wait_for_workers(runtime, follower, "decode")
            assert (
                await complete_batch_request(rpc_protocol, follower, 65000)
                == prefill_address
            )

            async with (
                rpc_protocol.master_client(follower) as master,
                rpc_protocol.engine_client(prefill_address) as prefill,
            ):
                loop = asyncio.get_running_loop()
                requests = []

                async def request_result(request_id, schedule_call):
                    try:
                        route = await schedule_call
                        assert route.success and route.enqueued_by_master, route
                        assert route.lifecycle.request_id == request_id, route
                        await check_output_stream(prefill, request_id, 2)
                    except grpc.aio.AioRpcError as error:
                        return f"{error.code().name}: {error.details()}"
                    except AssertionError as error:
                        return str(error) or "invalid generation stream"
                    return None

                async def issue_requests():
                    while True:
                        request_id = 65001 + len(requests)
                        request = rpc_protocol.text_request(
                            request_id, [1, 2], max_new_tokens=2
                        )
                        issued_at = loop.time()
                        schedule_call = master.schedule(request)
                        requests.append(
                            (
                                request_id,
                                issued_at,
                                asyncio.create_task(
                                    request_result(request_id, schedule_call)
                                ),
                            )
                        )
                        await asyncio.sleep(0.2)

                async def follower_leadership():
                    return await runtime.masters.list_addresses(
                        [follower], True, remaining=lambda: 3
                    )

                # Start at fault injection. Observe leadership on the surviving JVM.
                fault_started = loop.time()
                stopping = asyncio.create_task(
                    runtime.masters.stop([leader], mode="kill")
                )
                issuing = asyncio.create_task(issue_requests())
                try:
                    await wait_for(
                        follower_leadership,
                        lambda leaders: leaders == [follower],
                        "the surviving Master to become leader",
                    )
                    elected = loop.time()
                    takeover_end = elected + 15
                    assert await stopping == [leader]
                    assert await current_leaders(runtime) == [follower]
                    await asyncio.sleep(max(0, takeover_end - loop.time()))
                finally:
                    issuing.cancel()
                    await asyncio.gather(issuing, return_exceptions=True)
                    try:
                        await stopping
                    finally:
                        await asyncio.gather(*(task for _, _, task in requests))

                def summarize_requests_issued_in_window(start, end):
                    issued = [
                        (request_id, task.result())
                        for request_id, at, task in requests
                        if start <= at < end
                    ]
                    assert issued, (
                        f"No requests issued in the {end - start:.3f}s window"
                    )
                    return len(issued), {
                        request_id: error
                        for request_id, error in issued
                        if error is not None
                    }

                election_total, election_failed = summarize_requests_issued_in_window(
                    fault_started, elected
                )
                takeover_total, takeover_failed = summarize_requests_issued_in_window(
                    elected, takeover_end
                )
                takeover_success = takeover_total - len(takeover_failed)
                summary = (
                    f"Election: {election_total - len(election_failed)}/{election_total} successful, "
                    f"failures={election_failed}. Takeover: {takeover_success}/{takeover_total} "
                    f"successful, failures={takeover_failed}."
                )
                print(summary)
                assert (
                    not election_failed and 10 * takeover_success >= 9 * takeover_total
                ), summary

    asyncio.run(exercise())


def test_standby_routes_then_takes_over_and_keeps_leadership(
    start_master_test_cluster, rpc_protocol, two_master_addresses
):
    environment = batch_environment(max_requests=1, prefill_ms=900)
    environment["decode"]["config"]["mock.compute.forward.expression"] = "500"
    environment["master"]["deployment"] = {"replicas": 2}

    async def exercise():
        async with start_master_test_cluster(
            environment, prometheus=prometheus_recipe()
        ) as runtime:
            leader = await wait_for_leader(runtime)
            (follower,) = [
                master["rpc"]
                for master in runtime.topology.list_active_endpoints("master")
                if master["rpc"] != leader
            ]
            (prefill,) = await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")

            assert await complete_batch_request(rpc_protocol, follower, 6400) == prefill
            async with rpc_protocol.master_client(leader) as client:
                state = await client.get_request_state(6400)
                assert state.found and state.lifecycle.request_id == 6400, state
            if runtime.monitoring:
                await wait_for_positive_metric(
                    runtime.monitoring,
                    'flexlb_app_forward_to_master_result_total{code="200"}',
                )

            async with (
                rpc_protocol.master_client(follower) as client,
                rpc_protocol.engine_client(prefill) as engine,
            ):
                inflight_id = 6403
                inflight = await client.schedule(
                    rpc_protocol.text_request(inflight_id, [1, 2], max_new_tokens=10)
                )
                assert inflight.success and inflight.enqueued_by_master, inflight
                stream = asyncio.create_task(
                    check_output_stream(engine, inflight_id, 10, timeout=15)
                )
                try:
                    assert await runtime.masters.stop([leader], mode="terminate") == [
                        leader
                    ]
                    assert await wait_for_leader(runtime, other_than=leader) == follower
                    await wait_for_workers(runtime, follower, "prefill")
                    assert (
                        await complete_batch_request(rpc_protocol, follower, 6401)
                        == prefill
                    )
                    await stream
                finally:
                    stream.cancel()
                    await asyncio.gather(stream, return_exceptions=True)
                status = await engine.worker_status()
                assert [item.request_id for item in status.finished_task_list].count(
                    inflight_id
                ) == 1

            await runtime.masters.restart([leader])
            assert await current_leaders(runtime) == [follower]
            assert await complete_batch_request(rpc_protocol, leader, 6402) == prefill
            async with rpc_protocol.master_client(follower) as client:
                state = await client.get_request_state(6402)
                assert state.found and state.lifecycle.request_id == 6402, state

    asyncio.run(exercise())


def test_standby_reuses_warm_prefill_in_local_fallback_before_election(
    start_master_test_cluster, rpc_protocol, two_master_addresses
):
    environment = batch_environment(max_requests=1)
    environment["master"]["deployment"] = {"replicas": 2}
    environment["prefill"]["config"]["reuse_cache"] = True
    tokens = list(range(1, 21))

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            leader = await wait_for_leader(runtime)
            (standby,) = [
                node["rpc"]
                for node in runtime.topology.list_active_endpoints("master")
                if node["rpc"] != leader
            ]
            (prefill,) = await wait_for_workers(runtime, standby, "prefill")
            await wait_for_workers(runtime, standby, "decode")
            assert (
                await complete_batch_request(
                    rpc_protocol, leader, 6460, tokens=tokens, reuse_cache=True
                )
                == prefill
            )
            async with (
                rpc_protocol.master_client(standby) as client,
                rpc_protocol.engine_client(prefill) as engine,
            ):
                cache = await engine.cache_status()
                (prefix_key,) = cache.cache_key_list or list(cache.cache_keys)
                request = rpc_protocol.text_request(
                    6461, tokens, max_new_tokens=2, reuse_cache=True
                )
                request.block_cache_keys.append(prefix_key)

                assert await runtime.masters.stop([leader], mode="kill") == [leader]
                assert await current_leaders(runtime) == []
                route = await client.schedule(request, timeout=3)
                assert route.success and route.enqueued_by_master, route
                assert route.lifecycle.request_id == 6461, route
                assert await current_leaders(runtime) == []
                (worker,) = [
                    item for item in route.server_status if item.role == "PREFILL"
                ]
                assert f"{worker.server_ip}:{worker.grpc_port}" == prefill, route

                await check_output_stream(engine, 6461, 2)
                status = await engine.worker_status()
                (finished,) = [
                    task
                    for task in status.finished_task_list
                    if task.request_id == 6461
                ]
                assert finished.prefix_length == 16, finished

    asyncio.run(exercise())


def test_master_takeover_preserves_warm_prefill_and_unique_execution(
    start_master_test_cluster, rpc_protocol, two_master_addresses
):
    environment = batch_environment(max_requests=1)
    environment["master"]["deployment"] = {"replicas": 2}
    environment["prefill"]["config"]["reuse_cache"] = True
    tokens = list(range(1, 21))
    warmup_id, probe_id = 6450, 6451

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            leader = await wait_for_leader(runtime)
            (prefill,) = await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")
            assert (
                await complete_batch_request(
                    rpc_protocol,
                    leader,
                    warmup_id,
                    tokens=tokens,
                    reuse_cache=True,
                )
                == prefill
            )
            async with rpc_protocol.engine_client(prefill) as engine:
                warm = await engine.cache_status()
                assert warm.cache_key_list or warm.cache_keys, warm
                assert await runtime.masters.stop([leader], mode="kill") == [leader]
                new_leader = await wait_for_leader(runtime, other_than=leader)
                await wait_for_workers(runtime, new_leader, "prefill")
                await wait_for_workers(runtime, new_leader, "decode")
                assert (
                    await complete_batch_request(
                        rpc_protocol,
                        new_leader,
                        probe_id,
                        tokens=tokens,
                        reuse_cache=True,
                    )
                    == prefill
                )
                status = await engine.worker_status()
                (finished,) = [
                    item
                    for item in status.finished_task_list
                    if item.request_id == probe_id
                ]
                assert finished.prefix_length >= 16, finished
                assert Counter(
                    item.request_id for item in status.finished_task_list
                ) == Counter((warmup_id, probe_id))

    asyncio.run(exercise())
