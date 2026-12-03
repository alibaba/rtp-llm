import asyncio
import json
import os
import subprocess
import time
import urllib.request

import pytest
from mock_framework.execution.test.helpers import FRAMEWORK
from mock_framework.execution.test.helpers.master import master_configuration

from tests.support.runtime import (
    current_leaders,
    discovered_engines,
    java_executable,
    wait_for,
)

from .runtime import require_master_addresses, running_components


class StalePrefillAfterScaleToZero(AssertionError):
    """Marks the diagnosed discovery regression without hiding other failures."""


@pytest.mark.parametrize(
    "replicas,batched,history_overflow,kvcm,vision,scale_to_zero",
    [
        (1, False, False, False, False, False),
        pytest.param(
            1,
            False,
            False,
            False,
            False,
            True,
            marks=pytest.mark.xfail(
                reason="Master does not consistently remove the last Prefill after scale to zero",
                raises=StalePrefillAfterScaleToZero,
                strict=True,
            ),
        ),
        (2, False, False, False, False, False),
        (1, True, False, False, False, False),
        (2, True, False, False, False, False),
        (1, False, True, False, False, False),
        (1, False, False, True, True, False),
        (1, False, False, False, True, False),
    ],
    ids=[
        "single-one-master",
        "single-master-scale-to-zero",
        "single-two-masters",
        "batch-one-master",
        "batch-two-masters",
        "late-master-after-history-overflow",
        "kvcm-vit-cold-warm",
        "vit-local-sync",
    ],
)
def test_real_master_routes_to_isolated_rtp_processes(
    tmp_path,
    batched,
    replicas,
    history_overflow,
    kvcm,
    vision,
    scale_to_zero,
    native_kvcm,
):
    require_master_addresses(replicas)
    frontend_classpath = os.pathsep.join(
        [
            str(FRAMEWORK / "java/frontend/target/test-classes"),
            str(FRAMEWORK / "java/frontend/target/classes"),
            str(
                FRAMEWORK
                / "java/engine/target/mock-engine-service-1.0-SNAPSHOT-all.jar"
            ),
        ]
    )
    native = {
        "schemaVersion": 3,
        "scheduler": {"type": "QUEUE" if batched else "DIRECT"},
        "dispatcher": {"type": "BATCH" if batched else "NON_BATCH"},
        "requestLifecycle": {"request": {"timeoutMs": 60000}},
        "grpcServer": {
            "executorCoreSize": 4,
            "executorMaxSize": 8,
            "executorQueueSize": 64,
            "shutdownQuietPeriodMs": 10,
        },
    }
    if batched:
        native["scheduler"]["decision"] = {
            "type": "FIXED_WINDOW",
            "maxRequests": 2,
            "maxCollectionWaitMs": 20,
        }
    master_config = master_configuration()
    master_config["FLEXLB_CONFIG"] = json.dumps(native)
    meta = native_kvcm() if kvcm else None
    if kvcm:
        native["cacheMatching"] = {
            "type": "KVCM",
            "medium": ["hbm"],
            "requestTimeoutMs": 3000,
        }
        master_config["FLEXLB_CONFIG"] = json.dumps(native)
        route = json.loads(master_config["MODEL_SERVICE_CONFIG"])
        route["kvcm"] = {
            "address": "127.0.0.1",
            "port": meta["rpc_port"],
            "namespace": "mock",
        }
        master_config["MODEL_SERVICE_CONFIG"] = json.dumps(route)
    engine_config = {
        "mock.scheduler.mode": "group" if batched else "fifo",
        "seq_size_per_block": 16,
        "test_block_num": 9,
        "reserve_block_ratio": 0,
        "max_seq_len": 4096,
        "mock.compute.forward.expression": "1 + batchSize",
    }
    if vision:
        engine_config["image_token_id"] = 1000
        engine_config["reuse_cache"] = True
        route = json.loads(master_config["MODEL_SERVICE_CONFIG"])
        route["role_endpoints"][0]["vit_endpoint"] = {
            "address": "v-domain",
            "protocol": "grpc",
        }
        master_config["MODEL_SERVICE_CONFIG"] = json.dumps(route)
    if kvcm:
        engine_config.update(
            reuse_cache=True,
            kv_cache_event_publisher_type="kvcm",
            kvcm_server_address=f"127.0.0.1:{meta['rpc_port']}",
            kv_cache_event_instance_id="mock_16",
            kv_cache_event_instance_group="test",
        )
    environment = {
        "master": {"deployment": {"replicas": replicas}, "config": master_config},
        "prefill": {"engine": "rtp", "config": engine_config},
        "decode": {"engine": "rtp", "config": engine_config},
    }
    if vision:
        environment["vit"] = {
            "config": {
                "patch_size": 14,
                "downsample_ratio": 3,
                "min_pixels": 0,
                "max_image_tokens": 1024,
                "hidden_size": 4,
                "mock.vit.skip.download": True,
                "mock.compute.forward.expression": "1 + batchSize",
            }
        }
    master_main = (
        "org.flexlb.mock.master.LateMasterMain"
        if history_overflow
        else "org.flexlb.MasterMain"
    )

    async def exercise():
        async with running_components(
            tmp_path, environment, master_main=master_main
        ) as runtime:
            masters = runtime.topology.list_active_endpoints("master")
            endpoint = masters[-1]
            (leader,) = await wait_for(
                lambda: current_leaders(runtime),
                lambda values: len(values) == 1,
                "unique Master",
            )
            for role in ("prefill", "decode"):
                (worker,) = runtime.topology.list_active_endpoints(role)
                expected = {node["rpc"]: [worker["rpc"]] for node in masters}
                await wait_for(
                    lambda: discovered_engines(runtime, role),
                    lambda observed: observed == expected,
                    f"{role} addresses reported by every Master",
                )
            actual = tmp_path / "frontend.json"
            probe = await asyncio.to_thread(
                subprocess.run,
                [
                    str(java_executable()),
                    "-cp",
                    frontend_classpath,
                    (
                        "org.flexlb.mock.frontend.KvcmMasterProbe"
                        if vision
                        else "org.flexlb.mock.frontend.MasterProbe"
                    ),
                    endpoint["rpc"],
                    str(batched).lower(),
                    str(actual),
                    *([meta["http"]] if kvcm else []),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert probe.returncode == 0, probe.stderr
            result = json.loads(actual.read_text())
            assert result["enqueued_by_master"] is batched
            assert result["outcome"] == "success"
            assert (
                result["tokens"] == 3 and 0 < result["ttft_ns"] <= result["elapsed_ns"]
            )
            if history_overflow:
                assert_finished_history_gap(runtime.records.directory)

            if replicas == 2:
                primary = next(node for node in masters if node["rpc"] == leader)
                (survivor,) = [node["rpc"] for node in masters if node["rpc"] != leader]
                await asyncio.to_thread(graceful_offline, primary)
                await wait_for(
                    lambda: current_leaders(runtime),
                    lambda values: values == [survivor],
                    "standby takeover after pre_stop",
                )

            await asyncio.to_thread(assert_master_metrics, endpoint["metrics"])
            if scale_to_zero:
                await check_prefill_scale_to_zero(runtime, endpoint)

    asyncio.run(exercise())


def assert_finished_history_gap(output):
    before = json.loads((output / "components/master-0/before-master.json").read_text())
    assert before == {"finished_requests": 1025, "finished_version": 1025}
    gap = (output / "components/prefill-0/stderr.log").read_text()
    assert (
        "finished_history_gap requested_version=-1 dropped_through=1 latest_version=1025 retained=1024"
        in gap
    )


def graceful_offline(primary):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(primary["http"] + "/hook/pre_stop", timeout=10) as response:
        assert response.status == 200


def assert_master_metrics(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=3) as response:
        metrics = response.read().decode("utf-8")
        assert response.status == 200
        assert "jvm_memory_used_bytes" in metrics and "flexlb_" in metrics


async def check_prefill_scale_to_zero(runtime, master):
    address = master["rpc"]
    (original,) = runtime.topology.list_active_endpoints("prefill")
    stopped = original["rpc"]
    (added,) = await runtime.engines.scale_out("prefill", 1)

    async def discover():
        return await discovered_engines(runtime, "prefill")

    await wait_for(
        discover,
        lambda value: value == {address: sorted([stopped, added])},
        "both Prefills",
    )
    assert await runtime.engines.scale_in("prefill", [added], None) == [added]
    await wait_for(
        discover,
        lambda value: value == {address: [stopped]},
        "retirement of added Prefill",
    )
    assert await runtime.engines.scale_in("prefill", [stopped], None) == [stopped]
    discovery = runtime.records.directory / "components/master-0/discovery.json"
    assert json.loads(discovery.read_text())["p-domain"] == []

    empty = {address: []}
    stale = {address: [stopped]}
    deadline = time.monotonic() + 15
    empty_since = None
    while True:
        sample = await discover()
        now = time.monotonic()
        if sample == empty:
            if empty_since is None:
                empty_since = now
            if now - empty_since >= 1:
                return
        else:
            assert sample == stale, sample
            empty_since = None
        if now >= deadline:
            raise StalePrefillAfterScaleToZero(
                f"Master did not consistently remove stopped Prefill after scale to zero: {stopped}"
            )
        await asyncio.sleep(0.1)
