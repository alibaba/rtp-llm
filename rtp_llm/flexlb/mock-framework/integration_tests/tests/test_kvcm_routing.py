import asyncio
import json
from urllib.request import Request, urlopen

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
    routed_prefill_address,
)


async def kvcm_json(metadata_url, path, body=None):
    def read():
        request = Request(
            metadata_url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=3) as response:
            return json.load(response)

    return await asyncio.to_thread(read)


def test_kvcm_match_changes_the_prefill_selected_by_master(
    start_master_test_cluster, rpc_protocol, native_kvcm
):
    metadata_service = native_kvcm()
    metadata_url = metadata_service["http"]
    environment = batch_environment(max_requests=1, inflight_batches=3)
    environment["prefill"]["config"]["mock.compute.forward.expression"] = (
        "2 + 30 * maxInputTokens"
    )
    update_master_config(
        environment,
        cacheMatching={
            "type": "KVCM",
            "medium": ["hbm"],
            "requestTimeoutMs": 3000,
            "leaderRefreshIntervalMs": 200,
        },
        router={
            "roles": {
                "prefill": {
                    "executionTimeEstimator": {"expression": "30 * sum(computeTokens)"},
                    "cacheAffinity": {
                        "minPrefixHitPercent": 20,
                        "maxExtraTtftMs": 15000,
                    },
                }
            }
        },
    )
    master_config = environment["master"]["config"]
    discovery = json.loads(master_config["MODEL_SERVICE_CONFIG"])
    discovery["kvcm"] = {
        "address": "127.0.0.1",
        "port": metadata_service["rpc_port"],
        "namespace": "mock",
    }
    master_config["MODEL_SERVICE_CONFIG"] = json.dumps(discovery)
    prefix_key = 77191

    async def exercise():
        async with start_master_test_cluster(environment) as runtime:
            master_address = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            (matched_prefill,) = await wait_for_workers(
                runtime, master_address, "prefill"
            )
            await wait_for_workers(runtime, master_address, "decode")
            async with (
                rpc_protocol.master_client(master_address) as master,
                rpc_protocol.engine_client(matched_prefill) as matched_engine,
            ):
                blocker = await master.schedule(
                    rpc_protocol.text_request(7700, [1, 2] * 160, max_new_tokens=2)
                )
                assert blocker.success and blocker.enqueued_by_master, blocker
                assert routed_prefill_address(blocker) == matched_prefill, blocker
                (worker,) = [
                    worker
                    for worker in blocker.server_status
                    if worker.role == "PREFILL"
                ]
                matched_host = f"{worker.server_ip}:{worker.http_port}"
                (idle_prefill,) = await runtime.engines.scale_out("prefill", 1)
                await wait_for_workers(runtime, master_address, "prefill")
                await wait_for(
                    lambda: read_master_inflight_status(master_node["http"]),
                    lambda snapshot: len(snapshot["prefill_endpoints"]) == 2,
                    "both Prefills to enter Master routing",
                )
                await wait_for(
                    matched_engine.worker_status,
                    lambda worker_status: any(
                        task.request_id == 7700 and not task.is_waiting
                        for task in worker_status.running_task_info
                    ),
                    "the KVCM match target to be busy before routing probes",
                )

                async def schedule_same_prefix(request_id):
                    request = rpc_protocol.text_request(
                        request_id,
                        list(range(1, 21)),
                        max_new_tokens=2,
                        reuse_cache=True,
                    )
                    request.block_cache_keys.append(prefix_key)
                    route = await master.schedule(request)
                    assert route.success and route.enqueued_by_master, route
                    return routed_prefill_address(route)

                async def put_metadata(events):
                    await kvcm_json(
                        metadata_url,
                        "/api/reportEvent",
                        {
                            "instance_id": "mock_16",
                            "host_ip_port": matched_host,
                            "events": events,
                        },
                    )

                async with rpc_protocol.engine_client(idle_prefill) as idle_engine:
                    before = await kvcm_json(metadata_url, "/stats")
                    assert await schedule_same_prefix(7701) == idle_prefill
                    await check_output_stream(idle_engine, 7701, 2)
                    miss = await kvcm_json(metadata_url, "/stats")
                    assert miss["queries"] > before["queries"]
                    assert miss["positive_queries"] == before["positive_queries"]
                    await put_metadata(
                        [
                            {
                                "event_type": "EVENT_BLOCK_ADD",
                                "block_add": {"block_key": str(prefix_key)},
                            }
                        ]
                    )
                    assert await schedule_same_prefix(7702) == matched_prefill
                    hit = await kvcm_json(metadata_url, "/stats")
                    assert hit["positive_queries"] > miss["positive_queries"]
                    await put_metadata([{"event_type": "EVENT_HOST_DOWN"}])
                    assert await schedule_same_prefix(7703) == idle_prefill
                    removed = await kvcm_json(metadata_url, "/stats")
                    assert removed["queries"] > hit["queries"]
                    assert removed["positive_queries"] == hit["positive_queries"]
                    matched_worker_status = await matched_engine.worker_status()
                    assert any(
                        task.request_id == 7700 and not task.is_waiting
                        for task in matched_worker_status.running_task_info
                    ), matched_worker_status
                    await asyncio.gather(
                        check_output_stream(idle_engine, 7703, 2),
                        check_output_stream(matched_engine, 7700, 2, timeout=15),
                        check_output_stream(matched_engine, 7702, 2, timeout=15),
                    )

    asyncio.run(exercise())
