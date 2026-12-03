import asyncio
import json

from mock_framework.execution.test.helpers.input import write_inputs
from mock_framework.execution.test.helpers.master import master_configuration

from tests.support.runtime import current_leaders, discovered_engines, wait_for

from .runtime import frontend_states, require_master_addresses, running_components


def test_real_master_replacement_with_uninterrupted_frontend_plan(tmp_path):
    require_master_addresses(3)
    config = master_configuration()
    config["FLEXLB_CONFIG"] = json.dumps(
        {
            "scheduler": {
                "type": "QUEUE",
                "decision": {
                    "type": "FIXED_WINDOW",
                    "maxRequests": 2,
                    "maxCollectionWaitMs": 20,
                },
            },
            "dispatcher": {"type": "BATCH"},
            "requestLifecycle": {"request": {"timeoutMs": 5000}},
            "grpcServer": {
                "executorCoreSize": 4,
                "executorMaxSize": 8,
                "executorQueueSize": 64,
                "shutdownQuietPeriodMs": 10,
            },
        }
    )
    engine = {
        "engine": "rtp",
        "config": {
            "mock.scheduler.mode": "group",
            "seq_size_per_block": 16,
            "test_block_num": 256,
            "reserve_block_ratio": 0,
            "max_seq_len": 4096,
            "mock.compute.forward.expression": "1 + batchSize",
        },
    }
    source = tmp_path / "traffic.mckidx"
    write_inputs(
        source,
        ((3, 0, {"max_output_tokens": 3}, 50, []) for _ in range(800)),
        chains=[(1, 0, 3)],
    )
    environment = {
        "master": {"deployment": {"replicas": 2}, "config": config},
        "prefill": engine,
        "decode": engine,
        "frontend": {"deployment": {"replicas": 2}, "config": {}},
    }

    async def exercise():
        async with running_components(tmp_path, environment) as runtime:
            masters = runtime.topology.list_active_endpoints("master")
            (first,) = await wait_for(
                lambda: current_leaders(runtime),
                lambda values: len(values) == 1,
                "unique initial Master",
            )
            (second,) = [node["rpc"] for node in masters if node["rpc"] != first]
            await runtime.frontends.start_playback(
                {
                    "requests_file": str(source),
                    "qps": 8,
                    "total_concurrency": 32,
                    "queue_capacity": 64,
                    "request_timeout_ms": 5000,
                    "drain_timeout_ms": 5000,
                },
                5,
            )

            async def successes():
                states = await frontend_states(runtime)
                assert not any(state["errors"] for state in states), states
                return sum(state["outcomes"]["success"] for state in states)

            await wait_for(
                successes, lambda count: count > 0, "requests before failover"
            )
            assert await runtime.masters.stop([first]) == [first]
            await wait_for(
                lambda: current_leaders(runtime),
                lambda leaders: leaders == [second],
                "standby to take over",
            )
            after_takeover = await successes()
            await wait_for(
                successes,
                lambda count: count > after_takeover,
                "requests through standby",
            )

            (replacement,) = await runtime.masters.start(1)
            assert len({first, second, replacement}) == 3
            assert await runtime.masters.stop([second]) == [second]
            await wait_for(
                lambda: current_leaders(runtime),
                lambda leaders: leaders == [replacement],
                "replacement to take over",
            )
            (prefill,) = runtime.topology.list_active_endpoints("prefill")
            await wait_for(
                lambda: discovered_engines(runtime, "prefill"),
                lambda value: value == {replacement: [prefill["rpc"]]},
                "replacement to discover Prefill",
            )
            after_replacement = await successes()
            await wait_for(
                successes,
                lambda count: count > after_replacement,
                "requests through replacement",
            )

            collected = await runtime.frontends.stop_playback(10)
            assert len(collected) == 2
            assert all(
                value["done"]
                and not value["errors"]
                and value["issued"] == value["finished"]
                for value in collected.values()
            )

    asyncio.run(exercise())
