import json
from contextlib import AsyncExitStack, asynccontextmanager

from mock_framework.execution.test.helpers.master import master_configuration
from tests.support.runtime import current_leaders, discovered_engines, wait_for

from .engine_rpc_proxy import intercept_engine


def batch_environment(
    *,
    max_requests=2,
    collection_wait_ms=20,
    inflight_batches=2,
    prefill_ms=None,
    scheduler_type="QUEUE",
    dispatcher_type="BATCH",
):
    master_config = master_configuration()
    scheduler = {"type": scheduler_type}
    if scheduler_type == "QUEUE":
        scheduler["decision"] = {
            "type": "FIXED_WINDOW",
            "maxRequests": max_requests,
            "maxCollectionWaitMs": collection_wait_ms,
        }
    master_config["FLEXLB_CONFIG"] = json.dumps(
        {
            "schemaVersion": 3,
            "scheduler": scheduler,
            "dispatcher": {
                "type": dispatcher_type,
                "maxInflightPerPrefillWorker": inflight_batches,
            },
            "requestLifecycle": {"request": {"timeoutMs": 60000}},
            "grpcServer": {
                "executorCoreSize": 4,
                "executorMaxSize": 8,
                "executorQueueSize": 64,
                "shutdownQuietPeriodMs": 10,
            },
        }
    )
    engine_config = {
        "engine": "rtp",
        "config": {
            "mock.scheduler.mode": "group",
            "seq_size_per_block": 16,
            "test_block_num": 128,
            "reserve_block_ratio": 0,
            "max_seq_len": 4096,
            "mock.compute.forward.expression": "1 + batchSize",
        },
    }
    prefill_config = dict(engine_config["config"])
    if prefill_ms is not None:
        prefill_config["mock.compute.forward.expression"] = str(prefill_ms)
    return {
        "master": {"config": master_config},
        "prefill": {"engine": "rtp", "config": prefill_config},
        "decode": engine_config,
    }


def update_master_config(environment, **sections):
    master = environment["master"]["config"]
    config = json.loads(master["FLEXLB_CONFIG"])
    for name, settings in sections.items():
        config.setdefault(name, {}).update(settings)
    master["FLEXLB_CONFIG"] = json.dumps(config)


@asynccontextmanager
async def batch_clients(start_master_test_cluster, rpc_protocol, environment):
    async with start_master_test_cluster(environment) as runtime:
        master_rpc = await wait_for_leader(runtime)
        workers = {
            role.upper(): (await wait_for_workers(runtime, master_rpc, role))[0]
            for role in ("prefill", "decode")
        }
        async with (
            rpc_protocol.master_client(master_rpc) as client,
            rpc_protocol.engine_client(workers["PREFILL"]) as prefill,
        ):
            yield client, prefill, workers


@asynccontextmanager
async def batch_clients_with_prefill_proxy(
    start_master_test_cluster,
    protocol,
    environment,
    *,
    withhold_status_id=None,
    **gates,
):
    async with (
        start_master_test_cluster(environment) as runtime,
        AsyncExitStack() as proxies,
    ):
        (worker,) = runtime.topology.list_active_endpoints("prefill")
        async with intercept_engine(protocol, worker["rpc"], **gates) as (
            address,
            prefill_rpc_proxy,
        ):
            replace_worker_address(runtime, worker, address)
            if withhold_status_id is not None:
                (decode,) = runtime.topology.list_active_endpoints("decode")
                decode_address, decode_rpc_proxy = await proxies.enter_async_context(
                    intercept_engine(protocol, decode["rpc"], forward_decode=True)
                )
                prefill_rpc_proxy.withheld_status_ids.add(withhold_status_id)
                decode_rpc_proxy.withheld_status_ids.add(withhold_status_id)
                replace_worker_address(runtime, decode, decode_address)
            master_address = await wait_for_leader(runtime)
            await wait_for_workers(runtime, master_address, "prefill")
            await wait_for_workers(runtime, master_address, "decode")
            async with (
                protocol.master_client(master_address) as master,
                protocol.engine_client(worker["rpc"]) as prefill,
            ):
                (master_node,) = runtime.topology.list_active_endpoints("master")
                yield master, prefill, prefill_rpc_proxy, master_node["http"]


async def wait_for_leader(runtime, *, other_than=None):
    leaders = await wait_for(
        lambda: current_leaders(runtime),
        lambda addresses: len(addresses) == 1 and addresses[0] != other_than,
        "one active Master leader",
    )
    return leaders[0]


async def wait_for_workers(runtime, master_rpc, role):
    addresses = sorted(
        worker["rpc"] for worker in runtime.topology.list_active_endpoints(role)
    )
    await wait_for(
        lambda: discovered_engines(runtime, role),
        lambda observed: observed.get(master_rpc) == addresses,
        f"Master discovery of {role} {addresses}",
    )
    return addresses


def replace_worker_address(runtime, worker, address):
    runtime.topology.replace_rpc_address(worker["id"], address)
