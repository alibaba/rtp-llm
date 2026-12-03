import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest
from mock_framework.execution import ExecutionError
from mock_framework.execution.environment import EndpointRegistry, RunEnvironment
from mock_framework.execution.processes import ProcessIdentity, ProcessSupervisor


@pytest.mark.parametrize("role", ["prefill", "decode", "vit"])
def test_only_engine_changes_publish_discovery_with_an_isolated_snapshot(
    tmp_path, role
):
    topology = EndpointRegistry(tmp_path)
    received = []

    def publish(nodes):
        received.append(nodes)
        if nodes:
            nodes[0]["rpc"] = "corrupted"

    topology.set_discovery_publisher(publish)
    topology.publish_topology()
    assert received == []
    endpoint = {
        "id": f"{role}-0",
        "role": role,
        "rpc": "127.0.0.1:1001",
        "control": "http://127.0.0.1:1002",
        "extra": {"value": 1},
    }
    topology.register(f"{role}-0", role, endpoint["control"], endpoint)
    endpoint["extra"]["value"] = 2
    topology.list_active_endpoints()[0]["extra"]["value"] = 3
    assert topology.list_active_endpoints("master") == []
    assert topology.list_active_endpoints()[0]["extra"]["value"] == 1
    assert received[-1][0]["rpc"] == "corrupted"
    assert topology.list_active_endpoints()[0]["rpc"] == "127.0.0.1:1001"
    assert (
        json.loads((tmp_path / "topology.json").read_text())[0]["rpc"]
        == "127.0.0.1:1001"
    )
    with pytest.raises(ExecutionError, match="identity"):
        topology.register(f"{role}-0", role, endpoint["control"], endpoint)
    with pytest.raises(ExecutionError, match="RPC address"):
        duplicate = {**endpoint, "id": f"{role}-1"}
        topology.register(duplicate["id"], role, duplicate["control"], duplicate)
    topology.register(f"{role}-1", role, endpoint["control"])
    for other in ("master", "frontend"):
        control = "http://127.0.0.1:1004"
        topology.register(
            f"{other}-0",
            other,
            control,
            {
                "id": f"{other}-0",
                "role": other,
                "rpc": "127.0.0.1:1003",
                "control": control,
            },
        )
        assert json.loads((tmp_path / "topology.json").read_text())[-1]["role"] == other
        topology.retire(f"{other}-0")
    assert len(received) == 1
    topology.retire(f"{role}-0")
    assert len(received) == 2 and received[-1] == []
    assert topology.list_active_endpoints() == []
    assert json.loads((tmp_path / "topology.json").read_text()) == []
    assert not (tmp_path / "topology-history.json").exists()


def test_replacing_rpc_publishes_one_complete_engine_topology(tmp_path):
    topology = EndpointRegistry(tmp_path)
    original = {
        "id": "prefill-0",
        "role": "prefill",
        "control": "control",
        "rpc": "original",
    }
    decode = {
        "id": "decode-0",
        "role": "decode",
        "control": "decode-control",
        "rpc": "decode-rpc",
    }
    for node in (original, decode):
        topology.register(node["id"], node["role"], node["control"], node)
    published = []
    topology.set_discovery_publisher(published.append)

    with pytest.raises(ExecutionError, match="RPC address"):
        topology.replace_rpc_address(original["id"], decode["rpc"])
    topology.replace_rpc_address(original["id"], "proxy")
    expected = [{**original, "rpc": "proxy"}, decode]
    assert published == [expected]
    assert topology.list_active_endpoints() == expected


@pytest.mark.parametrize("field", ["id", "role"])
def test_topology_rejects_endpoint_without_identity_field(tmp_path, field):
    topology = EndpointRegistry(tmp_path)
    control = "http://127.0.0.1:1002"
    endpoint = {
        "id": "frontend-0",
        "role": "frontend",
        "rpc": "127.0.0.1:1001",
        "control": control,
    }
    del endpoint[field]
    with pytest.raises(ExecutionError, match="endpoints differ from assigned identity"):
        topology.register("frontend-0", "frontend", control, endpoint)
    assert topology.list_active_endpoints() == []


def test_frontend_start_fails_without_endpoints(tmp_path):
    async def exercise():
        role_config = {"deployment": {"replicas": 1}}
        ready = json.dumps({"url": "http://127.0.0.1:18080"})
        script = (
            "import os, time\n"
            "from pathlib import Path\n"
            f"Path(os.environ['MOCK_READY_FILE']).write_text({ready!r})\n"
            "time.sleep(30)\n"
        )
        runtime = RunEnvironment(
            SimpleNamespace(environment={"frontend": role_config}),
            {
                "components": {
                    "frontend": {
                        "command": [sys.executable, "-c", script],
                        "cwd": str(tmp_path),
                        "env": {},
                        "startup_timeout": "3s",
                    },
                }
            },
            SimpleNamespace(directory=tmp_path, emit=lambda **event: None),
        )
        try:
            with pytest.raises(
                ExecutionError, match=r"frontend-0: missing endpoints[.]json"
            ):
                await runtime.start()
            assert runtime.topology.list_active_endpoints("frontend") == []
        finally:
            errors = await runtime.close()
        assert errors == []
        assert runtime.supervisor.children == ()

    asyncio.run(exercise())


def test_topology_write_failure_after_launch_still_reaps_process(tmp_path, monkeypatch):
    from mock_framework.execution import environment
    from mock_framework.execution.roles.test.test_master_lifecycle import (
        assert_reaped,
        generic,
        logs,
        step,
    )
    from mock_framework.execution.runner import run_case

    write_json = environment.write_json

    def fail_on_active_topology(path, nodes):
        if nodes:
            raise OSError("topology unavailable")
        write_json(path, nodes)

    monkeypatch.setattr(environment, "write_json", fail_on_active_topology)
    case, launch = generic(
        tmp_path,
        [step("never", "master/stop", args={"targets": {"ref": "globals.masters"}})],
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "ERROR" and "topology unavailable" in result["error"]
    events = logs(output)
    assert len([e for e in events if e["event"] == "process_started"]) == 1
    assert not any(e["event"] == "step_started" for e in events)
    assert_reaped(output)
    assert json.loads((output / "topology.json").read_text()) == []
    assert not (output / "topology-history.json").exists()


@pytest.mark.parametrize(
    "failed_event", ["teardown_started", "process_stopped", "teardown_finished"]
)
def test_teardown_record_failure_still_reaps_processes(
    tmp_path, monkeypatch, failed_event
):
    from mock_framework.execution.roles.test.test_master_lifecycle import (
        assert_reaped,
        generic,
        logs,
        step,
    )
    from mock_framework.execution.runner import run_case
    from mock_framework.execution.step_trace import StepTrace

    original = StepTrace.emit

    def emit(self, stream="events", **event):
        if event.get("event") == failed_event:
            raise OSError("event write failed")
        return original(self, stream, **event)

    monkeypatch.setattr(StepTrace, "emit", emit)
    case, launch = generic(
        tmp_path,
        [step("stop", "master/stop", args={"targets": ["127.0.0.1:12000"]})],
        replicas=3,
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "ERROR"
    assert any(failed_event in error for error in result["cleanup_errors"])
    started = [event for event in logs(output) if event["event"] == "process_started"]
    assert len(started) == 3
    assert_reaped(output)
    assert json.loads((output / "result.json").read_text())["status"] == "ERROR"


def test_cancelled_spawn_remains_owned_until_final_cleanup(tmp_path, monkeypatch):
    async def exercise():
        supervisor = ProcessSupervisor(SimpleNamespace(emit=lambda **event: None))
        creating, release = asyncio.Event(), asyncio.Event()
        original = asyncio.create_subprocess_exec

        async def spawn(*args, **kwargs):
            child = await original(*args, **kwargs)
            creating.set()
            await release.wait()
            return child

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        task = asyncio.create_task(
            supervisor.spawn(
                ProcessIdentity("peer"),
                [sys.executable, "-c", "import time; time.sleep(30)"],
                str(tmp_path),
                dict(os.environ),
                tmp_path,
            )
        )
        await asyncio.wait_for(creating.wait(), 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        child = supervisor.child("peer")
        assert child.returncode is None
        assert await supervisor.close() == []
        assert supervisor.children == () and child.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child.pid, 0)

    asyncio.run(exercise())


def test_cleanup_continues_in_order_after_domain_failures(tmp_path):
    async def exercise():
        runtime = RunEnvironment(
            SimpleNamespace(environment={}),
            {"components": {}},
            SimpleNamespace(directory=tmp_path, emit=lambda **event: None),
        )
        order = []

        def operation(name, *, raises=False, errors=None):
            async def run():
                order.append(name)
                if raises:
                    raise ExecutionError(name + " failed")
                return errors

            return run

        runtime.frontends.stop_playback = operation("drain", raises=True)
        runtime.frontends.close = operation(
            "frontends", errors=["frontend cleanup failed"]
        )
        runtime.masters.close = operation("masters")
        runtime.engines.close = operation("engines")

        async def stop_election(names, grace):
            assert names == ["zookeeper"]
            order.append("election")

        runtime.supervisor.stop = stop_election
        runtime.supervisor.close = operation("fallback")
        finished = []
        runtime.monitoring = SimpleNamespace(
            wait_for_final_scrape=operation("scrape", raises=True),
            close=operation("prometheus"),
            write_collection_result=lambda errors: finished.extend(errors),
        )
        errors = await runtime.close()
        assert order == [
            "drain",
            "scrape",
            "frontends",
            "masters",
            "engines",
            "election",
            "prometheus",
            "fallback",
        ]
        assert len(errors) == 3 and finished == errors
        assert "drain failed" in errors[0] and "scrape failed" in errors[1]
        assert errors[2] == "frontend cleanup failed"

    asyncio.run(exercise())


def test_exit_before_cleanup_is_not_reclassified_as_normal_stop(tmp_path):
    async def exercise():
        supervisor = ProcessSupervisor(SimpleNamespace(emit=lambda **event: None))
        child = await supervisor.spawn(
            ProcessIdentity("peer"),
            [sys.executable, "-c", "pass"],
            str(tmp_path),
            dict(os.environ),
            tmp_path,
        )
        assert await child.wait() == 0
        errors = await supervisor.close()
        assert (
            len(errors) == 1
            and "exited unexpectedly before stop with code 0" in errors[0]
        )
        assert supervisor.children == ()

    asyncio.run(exercise())


def test_health_failure_at_teardown_still_fails_without_a_process_exit(tmp_path):
    async def exercise():
        runtime = RunEnvironment(
            SimpleNamespace(environment={}),
            {"components": {}},
            SimpleNamespace(directory=tmp_path, emit=lambda **event: None),
        )
        runtime.supervisor.report_process_failure("Engine membership differs")
        assert await runtime.close() == ["Engine membership differs"]

    asyncio.run(exercise())


def test_collection_removes_retired_target_without_retaining_a_ledger(tmp_path):
    from mock_framework.execution.roles.prometheus import PrometheusRole

    monitor = PrometheusRole(
        None,
        SimpleNamespace(directory=tmp_path),
        {"startup_timeout": "1s", "scrape_interval": "100ms"},
    )
    monitor.directory.mkdir()
    for index in range(2):
        instance_id = f"prefill-{index}"
        monitor.register_target(
            instance_id,
            {
                "id": instance_id,
                "rpc": f"127.0.0.1:{1000 + index}",
                "metrics": f"http://127.0.0.1:{2000 + index}/metrics",
            },
        )
    monitor.metadata["final_scrapes"] = {"prefill-0": "old", "prefill-1": "current"}
    monitor.retire("prefill-0")
    metadata = json.loads((monitor.directory / "collection.json").read_text())
    assert set(metadata["targets"]) == {"prefill-1"}
    assert metadata["final_scrapes"] == {"prefill-1": "current"}
    assert "retired_targets" not in metadata
    assert len(json.loads((monitor.directory / "targets.json").read_text())) == 1
