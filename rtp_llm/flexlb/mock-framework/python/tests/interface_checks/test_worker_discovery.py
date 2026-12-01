import asyncio
import json

from mock_framework.execution.test.helpers.input import write_inputs
from mock_framework.execution.test.helpers.master import master_configuration

from tests.support.runtime import discovered_engines, wait_for

from .runtime import frontend_states, running_components


def test_real_master_routes_frontend_traffic_after_engine_scale(tmp_path):
    source = tmp_path / "traffic.mckidx"
    write_inputs(
        source,
        [(3, 0, {"max_output_tokens": 3}, 50, [])] * 320,
        chains=[(1, 0, 3)],
    )
    master_config = master_configuration()
    master_config["FLEXLB_CONFIG"] = json.dumps(
        {
            "scheduler": {"type": "DIRECT"},
            "dispatcher": {"type": "NON_BATCH"},
            "requestLifecycle": {"request": {"timeoutMs": 3000}},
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
            "seq_size_per_block": 16,
            "test_block_num": 9,
            "reserve_block_ratio": 0,
            "max_seq_len": 4096,
            "mock.compute.forward.expression": "1",
        },
    }
    environment = {
        "master": {"config": master_config},
        "prefill": {**engine, "deployment": {"replicas": 2}},
        "decode": engine,
        "frontend": {},
    }

    async def exercise():
        async with running_components(tmp_path, environment) as runtime:
            (master,) = runtime.topology.list_active_endpoints("master")
            await runtime.frontends.start_playback(
                {
                    "requests_file": str(source),
                    "qps": 8,
                    "total_concurrency": 4,
                    "queue_capacity": 16,
                    "request_timeout_ms": 3000,
                    "drain_timeout_ms": 5000,
                },
                5,
            )

            async def state():
                (value,) = await frontend_states(runtime)
                assert not value["errors"], value
                return value

            before = await wait_for(
                state,
                lambda value: value["outcomes"]["success"] >= 5,
                "requests before scale",
            )
            original = [
                node["rpc"]
                for node in runtime.topology.list_active_endpoints("prefill")
            ]
            created = await runtime.engines.scale_out("prefill", 1)
            assert len(created) == 1 and created[0] not in original
            assert await runtime.engines.scale_in("prefill", original, None) == original
            await wait_for(
                lambda: discovered_engines(runtime, "prefill"),
                lambda value: value == {master["rpc"]: created},
                "Master to report only the replacement Prefill",
            )
            after = await state()
            await wait_for(
                state,
                lambda value: (
                    value["issued"] > before["issued"]
                    and value["outcomes"]["success"] >= after["outcomes"]["success"] + 5
                ),
                "new requests to complete after Master discovers the replacement",
            )
            await runtime.frontends.stop_playback(10)

    asyncio.run(exercise())
