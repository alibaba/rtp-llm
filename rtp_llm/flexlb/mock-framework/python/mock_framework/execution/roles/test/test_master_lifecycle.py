import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
import yaml
from mock_framework.config import compile_case
from mock_framework.execution.launch import local_launch, prepare_launch
from mock_framework.execution.processes import ProcessIdentity, ProcessSupervisor
from mock_framework.execution.runner import run_case
from mock_framework.execution.step.step_registry import StepRegistry
from mock_framework.execution.test.helpers import FRAMEWORK
from mock_framework.execution.test.helpers.master import master_configuration


def step(name, interface, **values):
    return dict(id=name, describe=name, interface=interface, **values)


def logs(output):
    return [
        json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()
    ]


def assert_reaped(output):
    for item in logs(output):
        if item["event"] == "process_started":
            with pytest.raises(ProcessLookupError):
                os.kill(item["pid"], 0)


def generic(tmp_path, steps, replicas=2, fail_index=-1):
    peer = tmp_path / "peer.py"
    peer.write_text(
        """import os, json, pathlib, time, sys
node = os.environ['MOCK_NODE_ID']
index = int(node.split('-')[1])
if index == FAIL: sys.exit(19)
directory = pathlib.Path(os.environ['MOCK_OUTPUT_DIR'])
endpoint = {'id': node, 'role': 'master', 'rpc': f'127.0.0.1:{12000+index}', 'control': f'http://127.0.0.1:{13000+index}'}
(directory / 'endpoints.json').write_text(json.dumps(endpoint))
pathlib.Path(os.environ['MOCK_READY_FILE']).write_text(json.dumps({'url': endpoint['control']}))
time.sleep(120)
""".replace(
            "FAIL", str(fail_index)
        )
    )
    document = dict(
        id="master_lifecycle",
        describe="Master lifecycle",
        environment={"master": {"deployment": {"replicas": replicas}, "config": {}}},
        phases=[dict(id="lifecycle", describe="lifecycle", steps=steps)],
    )
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(document))
    registry = StepRegistry.standard()
    case = compile_case(path, registry)
    launch = prepare_launch(
        {"components": {"master": {"command": [sys.executable, str(peer)]}}},
        case,
        tmp_path,
    )
    return case, launch


def test_stop_selection_and_replacement_preserve_identity_and_artifacts(tmp_path):
    case, launch = generic(
        tmp_path,
        [
            step("one", "master/stop", args={"targets": ["127.0.0.1:12000"]}),
            step("added", "master/start", args={"count": 2}),
            step("all", "master/stop", args={"targets": {"ref": "globals.masters"}}),
        ],
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "PASS", result
    completed = {
        v["step_id"]: v["result"] for v in logs(output) if v["event"] == "step_finished"
    }
    assert completed == {
        "one": ["127.0.0.1:12000"],
        "added": ["127.0.0.1:12002", "127.0.0.1:12003"],
        "all": ["127.0.0.1:12001", "127.0.0.1:12002", "127.0.0.1:12003"],
    }
    endpoints = [
        json.loads(path.read_text())
        for path in sorted(output.glob("components/master-*/endpoints.json"))
    ]
    assert len(endpoints) == 4 and len({v["rpc"] for v in endpoints}) == 4
    assert json.loads((output / "topology.json").read_text()) == []
    assert len({v["pid"] for v in logs(output) if v["event"] == "process_started"}) == 4
    assert_reaped(output)


def test_stale_reference_cannot_stop_replacement(tmp_path):
    case, launch = generic(
        tmp_path,
        [
            step("old", "master/stop", args={"targets": {"ref": "globals.masters"}}),
            step("new", "master/start"),
            step("stale", "master/stop", args={"targets": {"ref": "steps.old"}}),
        ],
        replicas=1,
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "ERROR" and "active addresses" in result["error"]
    assert [v["node"] for v in logs(output) if v["event"] == "process_started"] == [
        "master-0",
        "master-1",
    ]
    assert_reaped(output)


def test_partial_start_failure_is_not_retried_and_reclaims_started_jvms(tmp_path):
    case, launch = generic(
        tmp_path,
        [step("add", "master/start", args={"count": 2})],
        replicas=1,
        fail_index=2,
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "ERROR" and "unexpectedly" in result["error"]
    assert [v["node"] for v in logs(output) if v["event"] == "process_started"] == [
        "master-0",
        "master-1",
        "master-2",
    ]
    assert_reaped(output)


def test_partial_stop_failure_aborts_and_keeps_completed_operations(
    tmp_path, monkeypatch
):
    original = ProcessSupervisor.stop_intentionally

    async def fail_second(self, node, *, mode="terminate", grace=3):
        errors = await original(self, node, mode=mode, grace=grace)
        return [*errors, "injected stop failure"] if node == "master-1" else errors

    monkeypatch.setattr(ProcessSupervisor, "stop_intentionally", fail_second)
    case, launch = generic(
        tmp_path,
        [
            step("stop", "master/stop", args={"targets": {"ref": "globals.masters"}}),
            step("never", "master/start"),
        ],
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "ERROR" and "injected stop failure" in result["error"]
    assert not any(v.get("step_id") == "never" for v in logs(output))
    assert len([v for v in logs(output) if v["event"] == "process_stopped"]) == 2
    assert_reaped(output)


def test_master_cleanup_waits_for_peer_exit_and_slow_graceful_shutdown(tmp_path):
    from mock_framework.execution.roles.master import MasterRole
    from mock_framework.execution.step_trace import StepTrace

    case, launch = generic(tmp_path, [step("masters", "master/list/addresses")])
    output = tmp_path / "run"
    peer = tmp_path / "shutdown.py"
    peer.write_text(
        """import os, pathlib, signal, sys, time
root = pathlib.Path(os.environ['MOCK_OUTPUT_DIR'])
name = os.environ['MOCK_NODE_ID']
def stop(*args):
    if name == 'master-0':
        while not (root.parent / 'master-1' / 'exited').exists(): time.sleep(.01)
    time.sleep(3.2)
    (root / 'exited').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(root / 'ready').touch()
while True: time.sleep(1)
"""
    )

    async def exercise():
        records = StepTrace(output, case, launch)
        supervisor = ProcessSupervisor(records)
        group = MasterRole(
            role_config=None,
            launch_config=None,
            election={},
            supervisor=supervisor,
            topology=None,
            records=records,
            monitoring=None,
        )
        try:
            names = ("master-0", "master-1")
            for index, name in enumerate(names):
                directory = output / name
                directory.mkdir()
                await supervisor.spawn(
                    ProcessIdentity("master", index),
                    [sys.executable, str(peer)],
                    tmp_path,
                    {
                        **os.environ,
                        "MOCK_OUTPUT_DIR": str(directory),
                        "MOCK_NODE_ID": name,
                    },
                    directory,
                )
                await supervisor.run_until_process_failure(
                    _wait_file(directory / "ready"), 5
                )
            async with asyncio.timeout(15):
                assert await group.close() == []
            assert all((output / name / "exited").exists() for name in names)
            assert not supervisor.children
        finally:
            await supervisor.close()
            records.close({"status": "PASS"})

    asyncio.run(exercise())
    assert_reaped(output)


async def _wait_file(path):
    while not path.exists():
        await asyncio.sleep(0.01)


def test_kill_and_restore_keep_addresses_and_preserve_each_launch_artifact(tmp_path):
    case, launch = generic(
        tmp_path,
        [
            step(
                "killed",
                "master/stop",
                args={"targets": ["127.0.0.1:12000"], "mode": "kill"},
            ),
            step(
                "restored", "master/restart", args={"targets": {"ref": "steps.killed"}}
            ),
            step(
                "killed_again",
                "master/stop",
                args={"targets": {"ref": "steps.restored"}, "mode": "kill"},
            ),
            step(
                "restored_again",
                "master/restart",
                args={"targets": {"ref": "steps.killed"}},
            ),
            step("all", "master/stop", args={"targets": {"ref": "globals.masters"}}),
        ],
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "PASS", result
    values = {
        v["step_id"]: v["result"] for v in logs(output) if v["event"] == "step_finished"
    }
    assert all(
        values[key] == ["127.0.0.1:12000"]
        for key in ("killed", "restored", "killed_again", "restored_again")
    )
    assert values["all"] == ["127.0.0.1:12000", "127.0.0.1:12001"]
    directory = output / "components/master-0"
    endpoints = [
        json.loads((path / "endpoints.json").read_text())
        for path in (directory, directory / "restart-1", directory / "restart-2")
    ]
    assert endpoints[0] == endpoints[1] == endpoints[2]
    assert all(
        (path / "stdout.log").is_file()
        for path in (directory, directory / "restart-1", directory / "restart-2")
    )
    started = [v for v in logs(output) if v["event"] == "process_started"]
    assert len(started) == 4 and len({v["pid"] for v in started}) == 4
    killed = [
        v for v in logs(output) if v["event"] == "process_stopped" and v["code"] == -9
    ]
    assert len(killed) == 2
    assert not (output / "topology-history.json").exists()
    assert_reaped(output)


@pytest.mark.skipif(
    not os.environ.get("JAVA_HOME") or not os.environ.get("PROMETHEUS_BIN"),
    reason="Java artifacts, JAVA_HOME and PROMETHEUS_BIN required",
)
def test_native_restart_preserves_address_and_refreshes_only_current_discovery(
    tmp_path,
):
    root = FRAMEWORK
    config = master_configuration()
    config["FLEXLB_CONFIG"] = json.dumps(
        json.loads(config["FLEXLB_CONFIG"])
        | {"grpcServer": {"shutdownQuietPeriodMs": 5000}}
    )
    engine = {
        "engine": "rtp",
        "config": {
            "seq_size_per_block": 16,
            "test_block_num": 256,
            "max_seq_len": 4096,
            "mock.compute.forward.expression": "1",
        },
    }
    document = dict(
        id="restart",
        describe="Native restart and current discovery",
        environment={"master": {"config": config}, "prefill": engine, "decode": engine},
        phases=[
            dict(
                id="lifecycle",
                describe="restart",
                steps=[
                    step(
                        "a",
                        "master/list/addresses",
                        args={"is_leader": True},
                        expect={"count": 1},
                    ),
                    step(
                        "killed",
                        "master/stop",
                        args={"targets": {"ref": "steps.a"}, "mode": "kill"},
                    ),
                    step(
                        "removed",
                        "engine/scale",
                        args={"direction": "in", "role": "prefill", "count": 1},
                        expect={"count": 1},
                    ),
                    step(
                        "added",
                        "engine/scale",
                        args={"direction": "out", "role": "prefill", "count": 1},
                        expect={"count": 1},
                    ),
                    step(
                        "restored",
                        "master/restart",
                        args={"targets": {"ref": "steps.a"}},
                        timeout="60s",
                        wait_after="2s",
                    ),
                    step(
                        "leader",
                        "master/list/addresses",
                        args={"is_leader": True},
                        expect={"eq": {"ref": "steps.a"}},
                    ),
                ],
            )
        ],
    )
    source = tmp_path / "case.yaml"
    source.write_text(yaml.safe_dump(document))
    registry = StepRegistry.standard()
    case = compile_case(source, registry)
    launch = local_launch(
        case,
        Path(os.environ["JAVA_HOME"]) / "bin/java",
        os.environ["PROMETHEUS_BIN"],
        framework=root,
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "PASS", result
    values = {
        item["step_id"]: item["result"]
        for item in logs(output)
        if item["event"] == "step_finished"
    }
    assert values["a"] == values["restored"]
    first = output / "components/master-0"
    current = first / "restart-1"
    original = json.loads((first / "endpoints.json").read_text())
    restored = json.loads((current / "endpoints.json").read_text())
    assert original["rpc"] == restored["rpc"] and original["http"] == restored["http"]
    assert (
        json.loads((first / "discovery.json").read_text())["p-domain"]
        == values["removed"]
    )
    assert (
        json.loads((current / "discovery.json").read_text())["p-domain"]
        == values["added"]
    )
    process = [
        item
        for item in logs(output)
        if item["event"] == "process_started" and item["node"].startswith("master-")
    ]
    assert len(process) == 2 and process[0]["pid"] != process[1]["pid"]
    assert [
        (item["node"], item["instance_id"], item["generation"]) for item in process
    ] == [("master-0", "master-0", 0), ("master-0-restart-1", "master-0", 1)]
    assert_reaped(output)


def test_restart_does_not_hide_unexpected_exit_of_new_process(tmp_path):
    case, launch = generic(
        tmp_path,
        [
            step(
                "killed",
                "master/stop",
                args={"targets": ["127.0.0.1:12000"], "mode": "kill"},
            ),
            step(
                "restored",
                "master/restart",
                args={"targets": {"ref": "steps.killed"}},
                wait_after="1s",
            ),
            step("never", "master/start"),
        ],
    )
    peer = tmp_path / "peer.py"
    peer.write_text(
        peer.read_text().replace(
            "time.sleep(120)",
            "time.sleep(.1) if 'restart-' in str(directory) else time.sleep(120)\nif 'restart-' in str(directory): sys.exit(19)",
        )
    )
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert (
        result["status"] == "ERROR"
        and "master-0-restart-1 exited unexpectedly with code 19" in result["error"]
    )
    assert not any(item.get("step_id") == "never" for item in logs(output))
    assert_reaped(output)


@pytest.mark.parametrize(
    "steps",
    [
        [step("bad", "master/restart", args={"targets": ["127.0.0.1:12000"]})],
        [step("bad", "master/restart", args={"targets": ["missing:1"]})],
    ],
)
def test_restart_requires_owned_stopped_masters(tmp_path, steps):
    case, launch = generic(tmp_path, steps)
    output = tmp_path / "run"
    result = asyncio.run(run_case(case, launch, output))
    assert result["status"] == "ERROR" and "stopped addresses" in result["error"]
    assert_reaped(output)
