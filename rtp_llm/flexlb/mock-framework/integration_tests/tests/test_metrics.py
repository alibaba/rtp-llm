import asyncio
import time
from contextlib import AsyncExitStack

import pytest
from tests.support.runtime import wait_for

from ..support.engine_rpc_proxy import intercept_engine
from ..support.master_test_cluster import (
    batch_environment,
    replace_worker_address,
    wait_for_leader,
    wait_for_workers,
)
from ..support.prometheus_checks import prometheus_recipe
from ..support.request_checks import (
    check_output_stream,
    read_master_inflight_status,
    read_request_states,
    schedule_text_requests,
)


def test_prometheus_scrapes_exact_worker_queue_depth(
    start_master_test_cluster, rpc_protocol
):
    recipe = prometheus_recipe()
    if recipe is None:
        pytest.skip("Prometheus is required for the scrape integration test")
    environment = batch_environment(max_requests=4, collection_wait_ms=5000)
    states = rpc_protocol.schedule
    request_ids = (6800, 6801, 6802)
    queue_metric = "flexlb_app_flexlb_batcher_queue_size"
    batch_size_metric = "flexlb_app_engine_balancing_master_batch_size"
    dispatch_count_metric = "flexlb_app_engine_balancing_master_dispatch_reason_total"
    inflight_batch_metric = "flexlb_app_flexlb_inflight_batch_count"
    inflight_request_metric = "flexlb_app_flexlb_inflight_request_count"

    async def exercise():
        async with (
            start_master_test_cluster(environment, prometheus=recipe) as runtime,
            AsyncExitStack() as proxies,
        ):
            (prefill_node,) = runtime.topology.list_active_endpoints("prefill")
            prefill_address = prefill_node["rpc"]
            proxy_address, prefill_proxy = await proxies.enter_async_context(
                intercept_engine(rpc_protocol, prefill_address, hold_admission=True)
            )
            replace_worker_address(runtime, prefill_node, proxy_address)
            leader = await wait_for_leader(runtime)
            (master_node,) = runtime.topology.list_active_endpoints("master")
            await wait_for_workers(runtime, leader, "prefill")

            async def read_prefill_metrics(expression):
                samples = await runtime.monitoring.query(expression, time.time(), 2)
                return sorted(
                    (sample.labels["__name__"], sample.value) for sample in samples
                )

            async def read_prefill_inflight():
                status = await read_master_inflight_status(master_node["http"])
                (prefill,) = status["prefill_endpoints"]
                return prefill["inflight_batches"], prefill["inflight_requests"]

            await wait_for_workers(runtime, leader, "decode")
            master_status = await wait_for(
                lambda: read_master_inflight_status(master_node["http"]),
                lambda status: (
                    len(status["prefill_endpoints"]) == 1
                    and status["prefill_endpoints"][0]["cache_indexed"]
                ),
                "the proxied Prefill to be ready",
            )
            (prefill_worker,) = master_status["prefill_endpoints"]
            # Single-engine metrics use the physical HTTP identity from the logical worker ID.
            engine_ip = prefill_worker["ip_port"].removesuffix("@0")
            prefill_labels = f'role="PREFILL",engineIp="{engine_ip}"'
            inflight_expression = (
                f"{inflight_batch_metric}{{{prefill_labels}}} or on(__name__) "
                f'{inflight_request_metric}{{{prefill_labels},scope="worker"}}'
            )
            dispatch_expression = (
                f'{batch_size_metric}{{{prefill_labels},reason="batch_full"}} or on(__name__) '
                f'{dispatch_count_metric}{{{prefill_labels},reason="batch_full"}}'
            )

            async with rpc_protocol.master_client(leader) as master:
                calls = schedule_text_requests(
                    master, rpc_protocol, request_ids, [1, 2], output_tokens=2
                )

                await wait_for(
                    lambda: read_request_states(master, request_ids),
                    lambda replies: all(
                        reply.found
                        and reply.lifecycle.state == states.REQUEST_STATE_QUEUED
                        for reply in replies
                    ),
                    "all three requests to be queued at the Master",
                )
                await wait_for(
                    lambda: read_prefill_metrics(f"{queue_metric}{{{prefill_labels}}}"),
                    lambda values: values == [(queue_metric, len(request_ids))],
                    "Prometheus to scrape a worker queue depth of three",
                    seconds=4,
                )
                inflight_status = await read_master_inflight_status(master_node["http"])
                assert inflight_status["scheduler_tracked"] == len(request_ids), (
                    inflight_status
                )
                assert all(not call.done() for call in calls)
                last_id = 6803
                calls.append(
                    master.schedule(
                        rpc_protocol.text_request(last_id, [1, 2], max_new_tokens=2)
                    )
                )
                enqueue = await prefill_proxy.next_enqueue()
                assert sorted(enqueue.request_ids) == [*request_ids, last_id]
                try:
                    await wait_for(
                        read_prefill_inflight,
                        lambda counts: counts == (1, len(enqueue.request_ids)),
                        "Master to register the observed batch and its requests as in-flight",
                    )
                    expected = sorted(
                        (
                            (batch_size_metric, len(enqueue.request_ids)),
                            (dispatch_count_metric, len(prefill_proxy.enqueues)),
                            (inflight_batch_metric, 1),
                            (inflight_request_metric, len(enqueue.request_ids)),
                        )
                    )
                    await wait_for(
                        lambda: read_prefill_metrics(
                            f"{dispatch_expression} or on(__name__) {inflight_expression}"
                        ),
                        lambda values: values == expected,
                        f"Prometheus dispatch and in-flight values to match {expected}",
                        seconds=4,
                    )
                finally:
                    enqueue.allow_admission.set()

                routes = await asyncio.gather(*calls)
                assert all(
                    route.success and route.enqueued_by_master for route in routes
                ), routes
                assert {route.lifecycle.batch_id for route in routes} == {
                    enqueue.request.batch_id
                }, routes
                assert len(prefill_proxy.enqueues) == 1
                async with rpc_protocol.engine_client(prefill_address) as prefill:
                    await asyncio.gather(
                        *(
                            check_output_stream(prefill, request_id, 2)
                            for request_id in (*request_ids, last_id)
                        )
                    )
                await wait_for(
                    read_prefill_inflight,
                    lambda counts: counts == (0, 0),
                    "Master's Prefill in-flight counts to drain",
                )
                await wait_for(
                    lambda: read_prefill_metrics(inflight_expression),
                    lambda values: (
                        values
                        == [(inflight_batch_metric, 0), (inflight_request_metric, 0)]
                    ),
                    "Prometheus Prefill in-flight counts to drain",
                )
                reported_metrics = (
                    "flexlb_app_cache_hit_ratio",
                    "flexlb_app_engine_zk_master_node",
                    "flexlb_app_flexlb_batch_actual_time_ms_seconds_count",
                    "flexlb_app_flexlb_batch_predict_gap_ms_seconds_count",
                    "flexlb_app_flexlb_batch_predicted_time_ms_seconds_count",
                    "flexlb_app_flexlb_dispatch_ack_time_ms_seconds_count",
                    "flexlb_app_flexlb_inflight_max_age_ms",
                    "flexlb_app_flexlb_route_submit_time_ms_seconds_count",
                    "flexlb_app_routing_queue_length",
                    "flexlb_app_routing_queue_wait_time_ms_seconds_count",
                )
                expression = '{__name__=~"' + "|".join(reported_metrics) + '"}'
                await wait_for(
                    lambda: runtime.monitoring.query(expression, time.time(), 2),
                    lambda samples: (
                        {sample.labels["__name__"] for sample in samples}
                        == set(reported_metrics)
                    ),
                    "the remaining diagnostic metrics to be scraped",
                )

    asyncio.run(exercise())
