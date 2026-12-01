"""ViT routing across the Mock Frontend, Master, and ViT/PD workers."""

import asyncio
import json

from mock_framework.execution.test.helpers.input import write_inputs
from mock_framework.execution.test.helpers.master import master_configuration

from tests.support.runtime import discovered_engines, wait_for

from .runtime import frontend_states, running_components


def test_vision_playback_through_real_master(tmp_path):
    native = master_configuration()
    route = json.loads(native["MODEL_SERVICE_CONFIG"])
    route["role_endpoints"][0]["vit_endpoint"] = {
        "address": "v-domain",
        "protocol": "grpc",
    }
    native["MODEL_SERVICE_CONFIG"] = json.dumps(route)
    native["FLEXLB_CONFIG"] = json.dumps(
        {
            "schemaVersion": 3,
            "scheduler": {"type": "DIRECT"},
            "dispatcher": {"type": "NON_BATCH", "maxInflightPerPrefillWorker": 16},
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
            "image_token_id": 1000,
            "seq_size_per_block": 2,
            "test_block_num": 128,
            "reserve_block_ratio": 0,
            "max_seq_len": 128,
            "mock.compute.forward.expression": "1",
        },
    }
    decode = {
        **engine,
        "config": {**engine["config"], "mock.compute.output.mean.tokens": 1},
    }
    vision = {
        "config": {
            "patch_size": 14,
            "downsample_ratio": 3,
            "min_pixels": 0,
            "max_image_tokens": 1024,
            "hidden_size": 4,
            "mock.vit.skip.download": True,
            "mm_cache_gpu_max_bytes": 1024,
            "mm_cache_cpu_max_bytes": 1024,
            "mock.compute.forward.expression": "2 + batchSize",
        }
    }
    environment = {
        "master": {"config": native},
        "prefill": engine,
        "decode": decode,
        "vit": vision,
        "frontend": {
            "config": {"image_token_id": 1000},
            "deployment": {"replicas": 2},
        },
    }
    lengths = [
        {"observed_output_tokens": 3, "max_output_tokens": 8},
        {"max_output_tokens": 8},
        {},
        {"observed_output_tokens": 4},
    ]
    write_inputs(
        tmp_path / "requests.mckidx",
        (
            (
                2 if i < 4 else 3,
                i * 250,
                lengths[i % 4],
                50,
                [[i % 2 + 1, 1, 924]],
            )
            for i in range(8)
        ),
        chains=[(1, 0, 2), (3, 1, 1)],
        media=[(56, 28), (56, 28)],
    )
    output = tmp_path / "result"

    async def play():
        async with running_components(tmp_path, environment) as runtime:
            (master,) = runtime.topology.list_active_endpoints("master")
            (vit,) = runtime.topology.list_active_endpoints("vit")
            await wait_for(
                lambda: discovered_engines(runtime, "vit"),
                lambda value: value == {master["rpc"]: [vit["rpc"]]},
                "ViT discovery",
            )
            await runtime.frontends.start_playback(
                {
                    "requests_file": str(tmp_path / "requests.mckidx"),
                    "replay_speed": 2,
                    "total_concurrency": 4,
                    "queue_capacity": 8,
                    "request_timeout_ms": 5000,
                    "drain_timeout_ms": 5000,
                    "fallback_max_output_tokens": 6,
                },
                5,
            )
            await wait_for(
                lambda: frontend_states(runtime),
                lambda states: all(state["finished"] == 4 for state in states),
                "four terminal ViT requests from each Frontend",
            )
            return await runtime.frontends.stop_playback(10)

    frontends = list(asyncio.run(play()).values())
    assert len(frontends) == 2
    for frontend in frontends:
        assert frontend["issued"] == frontend["finished"] == 4, frontend
        assert frontend["outcomes"]["success"] == 4, frontend
    for index in range(2):
        component = output / f"components/frontend-{index}"
        assert any(
            "ViT replay length differs" in path.read_text(errors="replace")
            for path in component.glob("*.log")
        )
