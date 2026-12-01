import asyncio
from contextlib import AsyncExitStack

import grpc
import pytest
from mock_framework.execution.processes import ProcessIdentity
from tests.support.runtime import wait_for

from ..support.engine_rpc_proxy import intercept_engine
from ..support.master_test_cluster import (
    batch_environment,
    replace_worker_address,
    update_master_config,
    wait_for_leader,
    wait_for_workers,
)
from ..support.request_checks import (
    check_output_stream,
    read_master_inflight_status,
)


def read_decode_preemption_events(master_log):
    if not master_log.exists():
        return []
    marker = "[eviction-manager] decode victim preempted: "
    return [
        dict(
            field.split("=", 1)
            for field in line.split(marker, 1)[1].split()
            if "=" in field
        )
        for line in master_log.read_text(encoding="utf-8").splitlines()
        if marker in line
    ]


def test_reserved_decode_capacity_serves_high_priority_then_original_request(
    start_master_test_cluster, rpc_protocol
):
    environment = batch_environment(max_requests=2, collection_wait_ms=2500)
    update_master_config(
        environment,
        scheduler={
            "ordering": {
                "type": "PRIORITY",
                "preemption": {"allowedVictimStages": ["DECODE_RESERVED"]},
            }
        },
        router={"roles": {"decode": {"availability": {"maxEngineRequests": 1}}}},
        observability={"logging": {"level": "debug"}},
    )

    async def exercise():
        async with (
            start_master_test_cluster(environment) as runtime,
            AsyncExitStack() as prefill_proxy_context,
        ):
            (prefill_node,) = runtime.topology.list_active_endpoints("prefill")
            (
                prefill_proxy_address,
                prefill_rpc_proxy,
            ) = await prefill_proxy_context.enter_async_context(
                intercept_engine(rpc_protocol, prefill_node["rpc"])
            )
            replace_worker_address(runtime, prefill_node, prefill_proxy_address)
            leader = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            master_directory = ProcessIdentity("master", 0).directory(
                runtime.records.directory
            )
            master_log = master_directory / "logs/flexlb.log"
            await wait_for_workers(runtime, leader, "prefill")
            await wait_for_workers(runtime, leader, "decode")

            async with rpc_protocol.master_client(leader) as master:
                low = master.schedule(
                    rpc_protocol.text_request(
                        6900, [1, 2], max_new_tokens=2, priority=20
                    ),
                    timeout=12,
                )

                await wait_for(
                    lambda: read_master_inflight_status(master_node["http"]),
                    lambda value: any(
                        worker["master_queued"] == 1
                        for worker in value["decode_endpoints"]
                    ),
                    "the low-priority request to own the only Decode reservation",
                )
                original = await master.get_request_state(6900)
                assert original.found and original.lifecycle.request_id == 6900, (
                    original
                )
                assert not low.done() and prefill_rpc_proxy.new_enqueues.empty()
                high = master.schedule(
                    rpc_protocol.text_request(
                        6901, [3, 4], max_new_tokens=2, priority=80
                    ),
                    timeout=12,
                )

                high_enqueue = await prefill_rpc_proxy.next_enqueue()
                assert high_enqueue.request_ids == [6901], high_enqueue.request_ids
                high_route = await high
                assert high_route.success and high_route.enqueued_by_master, high_route
                assert high_route.lifecycle.batch_id == high_enqueue.request.batch_id
                assert not low.done()
                async with rpc_protocol.engine_client(prefill_node["rpc"]) as prefill:
                    await check_output_stream(prefill, 6901, 2)
                    low_enqueue = await prefill_rpc_proxy.next_enqueue()
                    assert low_enqueue.request_ids == [6900], low_enqueue.request_ids
                    low_route = await low
                    assert low_route.success and low_route.enqueued_by_master, low_route
                    assert low_route.lifecycle.request_id == 6900, low_route
                    assert low_route.lifecycle.batch_id == low_enqueue.request.batch_id
                    assert low_route.lifecycle.batch_id != high_route.lifecycle.batch_id
                    await check_output_stream(prefill, 6900, 2)
                assert [batch.request_ids for batch in prefill_rpc_proxy.enqueues] == [
                    [6901],
                    [6900],
                ]
                expected_requeue = {
                    "victim_id": "6900",
                    "incoming_id": "6901",
                    "stage": "decode_reserved",
                    "outcome": "requeued",
                }
                await wait_for(
                    lambda: asyncio.to_thread(
                        read_decode_preemption_events, master_log
                    ),
                    lambda events: any(
                        expected_requeue.items() <= event.items() for event in events
                    ),
                    f"the Master's Decode requeue event for {expected_requeue}",
                    seconds=5,
                )

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "cancel_reaches_engine", [False, True], ids=["delayed-rpc", "accepted-cancel"]
)
def test_decode_preemption_waits_for_actual_cancel_effect(
    start_master_test_cluster, rpc_protocol, cancel_reaches_engine
):
    environment = batch_environment(max_requests=1)
    environment["decode"]["config"]["mock.compute.forward.expression"] = (
        "2500" if cancel_reaches_engine else "550"
    )
    update_master_config(
        environment,
        scheduler={
            "queueTimeoutMs": 1700,
            "ordering": {
                "type": "PRIORITY",
                "preemption": {
                    "allowedVictimStages": ["DECODE_ENGINE_OWNED"],
                    "timeoutMs": 500,
                },
            },
        },
        router={"roles": {"decode": {"availability": {"maxEngineRequests": 1}}}},
    )

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            (prefill,) = runtime.topology.list_active_endpoints("prefill")
            (decode,) = runtime.topology.list_active_endpoints("decode")
            stalled_cancel = asyncio.Event()
            async with intercept_engine(
                rpc_protocol,
                decode["rpc"],
                hold_cancel=None if cancel_reaches_engine else stalled_cancel,
                forward_decode=True,
            ) as (address, proxy):
                replace_worker_address(runtime, decode, address)
                leader = await wait_for_leader(runtime)
                (master_node,) = runtime.topology.list_active_endpoints("master")
                await wait_for_workers(runtime, leader, "prefill")
                await wait_for_workers(runtime, leader, "decode")
                async with (
                    rpc_protocol.master_client(leader) as master,
                    rpc_protocol.engine_client(prefill["rpc"]) as p_client,
                    rpc_protocol.engine_client(decode["rpc"]) as d_client,
                ):
                    if cancel_reaches_engine:
                        warmup = await d_client.cancel(6949, prefill["rpc"])
                        assert (
                            warmup.status
                            == rpc_protocol.engine.CANCEL_STATUS_TOMBSTONED
                        )
                    low = rpc_protocol.text_request(
                        6950,
                        [1, 2],
                        max_new_tokens=4 if cancel_reaches_engine else 10,
                        priority=20,
                    )
                    low_route = await master.schedule(low)
                    assert low_route.success, low_route
                    assert any(
                        server.role == "DECODE"
                        and f"{server.server_ip}:{server.grpc_port}" == address
                        for server in low_route.server_status
                    ), low_route
                    await wait_for(
                        d_client.worker_status,
                        lambda decode_status: any(
                            task.request_id == 6950
                            and task.phase == rpc_protocol.engine.TASK_PHASE_RUNNING
                            for task in decode_status.running_task_info
                        ),
                        "Decode to run the low-priority request",
                    )
                    await wait_for(
                        lambda: read_master_inflight_status(master_node["http"]),
                        lambda inflight_status: any(
                            worker["confirmed_running"] == 1
                            for worker in inflight_status["decode_endpoints"]
                        ),
                        "Master to observe the running Decode owner",
                    )
                    high = rpc_protocol.text_request(
                        6951, [3, 4], max_new_tokens=2, priority=80
                    )
                    waiting = master.schedule(high)
                    try:
                        cancel = await asyncio.wait_for(
                            proxy.cancel_requests.get(), timeout=5
                        )
                    except TimeoutError as error:
                        raise AssertionError(
                            f"No engine Cancel RPC for request 6950; incoming response: {await waiting}"
                        ) from error
                    assert (
                        cancel.request_id == 6950 and cancel.cancel_error_code == 0
                    ), cancel
                    if cancel_reaches_engine:
                        ack = await asyncio.wait_for(
                            proxy.cancel_replies.get(), timeout=3
                        )
                        assert (
                            ack.status == rpc_protocol.engine.CANCEL_STATUS_ACCEPTED
                        ), ack

                    denied = await waiting
                    assert not denied.success and denied.code == 8431, denied
                    if cancel_reaches_engine:
                        decode_status = await d_client.worker_status()
                        assert any(
                            task.request_id == 6950
                            for task in decode_status.running_task_info
                        ), decode_status
                        assert all(
                            task.request_id != 6950
                            for task in decode_status.finished_task_list
                        ), decode_status
                        with pytest.raises(grpc.aio.AioRpcError) as cancelled:
                            await check_output_stream(p_client, 6950, 10)
                        assert (
                            cancelled.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                        )
                        trailers = dict(cancelled.value.trailing_metadata())
                        details = rpc_protocol.engine.ErrorDetailsPB.FromString(
                            trailers["grpc-status-details-bin"]
                        )
                        assert details.error_code == 8429, details
                        await wait_for(
                            d_client.worker_status,
                            lambda decode_status: any(
                                task.request_id == 6950
                                for task in decode_status.finished_task_list
                            ),
                            "Decode to finish the victim's remaining work",
                        )
                    else:
                        await check_output_stream(p_client, 6950, 10, timeout=9)
                        stalled_cancel.set()
                    next_request = rpc_protocol.text_request(
                        6952, [1, 2], max_new_tokens=2
                    )
                    assert (await master.schedule(next_request)).success
                    await check_output_stream(
                        p_client, 6952, 2, timeout=10 if cancel_reaches_engine else 5
                    )
                    prefill_status = await p_client.worker_status()
                    assert {
                        task.request_id for task in prefill_status.finished_task_list
                    } == {6950, 6952}

    asyncio.run(exercise())
