import json
from pathlib import Path

import pytest
from mock_framework.execution import ExecutionError
from mock_framework.execution.roles.master import prepare_master_env, refresh_discovery
from mock_framework.execution.step.master import (
    MasterListAddressesArgs,
    MasterListEnginesArgs,
    master_list_addresses,
    master_list_engines,
)
from mock_framework.execution.test.helpers.master import master_configuration


def topology():
    return [
        {"id": "prefill-0", "role": "prefill", "rpc": "127.0.0.1:30001"},
        {"id": "decode-0", "role": "decode", "rpc": "127.0.0.1:40001"},
    ]


def test_binds_only_run_owned_discovery_and_preserves_business_document(tmp_path):
    config = master_configuration()
    env = prepare_master_env(config, topology(), tmp_path)
    assert env["FLEXLB_CONFIG"] == config["FLEXLB_CONFIG"]
    assert env["FLEXLB_UNICONF_ENABLE"] == "false"
    assert env["FLEXLB_NACOS_SERVER_ADDR"] == ""
    assert "old-host" in config["MODEL_SERVICE_CONFIG"]
    route = json.loads(env["MODEL_SERVICE_CONFIG"])
    assert "hosts" not in route
    assert route["role_endpoints"][0]["prefill_endpoint"]["discovery"] == {
        "type": "local-file"
    }
    assert json.loads(Path(route["discovery_file"]).read_text()) == {
        "p-domain": ["127.0.0.1:30001"],
        "d-domain": ["127.0.0.1:40001"],
    }
    refresh_discovery(config, topology()[:1], tmp_path)
    assert json.loads(Path(route["discovery_file"]).read_text()) == {
        "p-domain": ["127.0.0.1:30001"],
        "d-domain": [],
    }
    assert not (tmp_path / "native-environment.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c.update(FLEXLB_CONFIG={}),
        lambda c: c.update(MODEL_SERVICE_CONFIG="not-json"),
        lambda c: c.update(MODEL_SERVICE_CONFIG='{"role_endpoints":[]}'),
    ],
)
def test_invalid_native_settings_fail_instead_of_starting_a_different_configuration(
    tmp_path, change
):
    config = master_configuration()
    change(config)
    with pytest.raises(ExecutionError):
        prepare_master_env(config, topology(), tmp_path)


def test_missing_running_role_is_rejected(tmp_path):
    with pytest.raises(ExecutionError, match="No running Engines"):
        prepare_master_env(master_configuration(), topology()[:1], tmp_path)


def test_generic_transport_probe_does_not_require_a_native_master(tmp_path):
    assert prepare_master_env({"a": {"b": 2}}, [], tmp_path) == {}


def adapter_context():
    from types import SimpleNamespace

    topology = [
        {"id": "master-0", "rpc": "m0:1", "control": "http://m0", "role": "master"},
        {"id": "master-1", "rpc": "m1:1", "control": "http://m1", "role": "master"},
        {"id": "p0", "rpc": "p0:1", "role": "prefill"},
    ]
    from mock_framework.execution.roles.master import MasterRole

    endpoints = SimpleNamespace(
        list_active_endpoints=lambda role=None: [
            item for item in topology if role is None or item["role"] == role
        ]
    )
    masters = MasterRole(
        role_config=None,
        launch_config=None,
        election=None,
        supervisor=None,
        topology=endpoints,
        records=None,
        monitoring=None,
    )
    return SimpleNamespace(
        runtime=SimpleNamespace(masters=masters),
        query_time="2026-10-28T00:00:00Z",
        timeout=2,
    )


@pytest.mark.parametrize(
    "operation,responses,expected",
    [
        ("get", [{"instances": [{"id": "master-0"}]}, {"instances": []}], ["m0:1"]),
        (
            "engines",
            [
                {"instances": {"master-0": ["removed:1"]}},
                {"instances": {"master-1": []}},
            ],
            {"m0:1": ["removed:1"], "m1:1": []},
        ),
        (
            "engines",
            [{"instances": {"master-0": ["p0:1"]}}, {"instances": {"master-1": []}}],
            {"m0:1": ["p0:1"], "m1:1": []},
        ),
    ],
)
def test_adapter_keeps_per_master_observations(
    monkeypatch, operation, responses, expected
):
    import asyncio

    from mock_framework.execution.roles import master

    calls = []

    async def invoke(url, operation, args, timeout):
        calls.append(url)
        return responses[len(calls) - 1]

    monkeypatch.setattr(master, "invoke", invoke)
    args = (
        MasterListAddressesArgs(is_leader=True)
        if operation == "get"
        else MasterListEnginesArgs()
    )
    assert (
        asyncio.run(
            ({"get": master_list_addresses, "engines": master_list_engines}[operation])(
                adapter_context(), args
            )
        )
        == expected
    )
    assert calls == ["http://m0", "http://m1"]


def test_master_engine_check_rejects_a_stale_address_with_the_expected_count(
    monkeypatch,
):
    import asyncio
    from types import SimpleNamespace

    from mock_framework.execution.roles import master
    from mock_framework.execution.step.master import (
        MasterCheckEnginesArgs,
        master_check_engines,
    )

    async def invoke(url, operation, args, timeout):
        if url == "http://m0":
            return {"instances": {"master-0": ["d1:1", "d0:1"]}}
        return {"instances": {"master-1": ["d0:1", "retired:1"]}}

    monkeypatch.setattr(master, "invoke", invoke)
    ctx = adapter_context()
    events = []
    ctx.records = SimpleNamespace(emit=lambda **event: events.append(event))
    result = asyncio.run(
        master_check_engines(
            ctx,
            MasterCheckEnginesArgs(role="decode", expected_engines=["d0:1", "d1:1"]),
        )
    )
    assert result == ["m0:1"]
    assert events[0]["observed"]["m1:1"] == ["d0:1", "retired:1"]


@pytest.mark.parametrize(
    "operation,response",
    [
        ("get", {"instances": [{"id": "master-1"}]}),
        ("engines", {"instances": {"master-1": []}}),
        ("engines", {"instances": {"master-0": [None]}}),
        ("engines", {"instances": {"master-0": ["p0:1", "p0:1"]}}),
    ],
)
def test_adapter_rejects_wrong_identity_and_invalid_or_duplicate_engine(
    monkeypatch, operation, response
):
    import asyncio

    from mock_framework.execution.roles import master

    async def invoke(url, operation, args, timeout):
        return response

    monkeypatch.setattr(master, "invoke", invoke)
    args = (
        MasterListAddressesArgs(["m0:1"], is_leader=True)
        if operation == "get"
        else MasterListEnginesArgs(["m0:1"])
    )
    with pytest.raises(ExecutionError):
        asyncio.run(
            ({"get": master_list_addresses, "engines": master_list_engines}[operation])(
                adapter_context(), args
            )
        )


def test_explicit_master_selection_and_empty_selection_do_not_broadcast(monkeypatch):
    import asyncio

    from mock_framework.execution.roles import master

    calls = []

    async def invoke(url, operation, args, timeout):
        calls.append(url)
        return {"instances": []}

    monkeypatch.setattr(master, "invoke", invoke)
    assert (
        asyncio.run(
            master_list_addresses(
                adapter_context(), MasterListAddressesArgs(["m1:1"], is_leader=True)
            )
        )
        == []
    )
    assert calls == ["http://m1"]
    with pytest.raises(ValueError):
        MasterListAddressesArgs([])
    with pytest.raises(ExecutionError):
        asyncio.run(
            master_list_addresses(
                adapter_context(),
                MasterListAddressesArgs(["missing:1"], is_leader=True),
            )
        )
    assert calls == ["http://m1"]


def test_starting_master_catches_engine_changes_before_registration(
    tmp_path, monkeypatch
):
    import asyncio
    from types import SimpleNamespace

    from mock_framework.execution.environment import EndpointRegistry
    from mock_framework.execution.processes import ProcessIdentity
    from mock_framework.execution.roles import master

    registry = EndpointRegistry(tmp_path)
    for node in topology():
        control = "http://" + node["rpc"]
        registry.register(
            node["id"], node["role"], control, {**node, "control": control}
        )

    identity = ProcessIdentity("master", 0)
    directory = identity.directory(tmp_path)
    directory.mkdir(parents=True)
    control = "http://127.0.0.1:50001"

    async def start_instance(*args, configure):
        configure(directory)
        assert json.loads((directory / "discovery.json").read_text())["d-domain"] == [
            "127.0.0.1:40001"
        ]
        registry.retire("decode-0")
        return (
            None,
            control,
            {
                "id": identity.instance_id,
                "role": identity.role,
                "rpc": "127.0.0.1:50000",
                "control": control,
            },
        )

    monkeypatch.setattr(master, "start_instance", start_instance)
    role = master.MasterRole(
        role_config={"config": master_configuration(), "deployment": {"replicas": 1}},
        launch_config={},
        election=None,
        supervisor=None,
        topology=registry,
        records=SimpleNamespace(directory=tmp_path),
        monitoring=None,
    )
    asyncio.run(role.start())
    assert json.loads((directory / "discovery.json").read_text()) == {
        "p-domain": ["127.0.0.1:30001"],
        "d-domain": [],
    }


def test_replacement_master_can_discover_roles_scaled_to_zero(tmp_path):
    environment = prepare_master_env(
        master_configuration(), [], tmp_path, require_engines=False
    )
    route = json.loads(environment["MODEL_SERVICE_CONFIG"])
    assert json.loads(Path(route["discovery_file"]).read_text()) == {
        "p-domain": [],
        "d-domain": [],
    }


def test_restart_port_probe_still_rejects_an_active_listener():
    import socket

    from mock_framework.execution.roles.master import check_master_ports

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with pytest.raises(ExecutionError, match="Cannot bind Master"):
            check_master_ports("127.0.0.1", listener.getsockname()[1])


@pytest.mark.parametrize(
    "leaders,expected",
    [
        ([True, False], ["m1:1"]),
        ([False, True], ["m0:1"]),
        ([True, True], []),
        ([False, False], ["m0:1", "m1:1"]),
    ],
)
def test_standby_query_preserves_actual_master_claims(monkeypatch, leaders, expected):
    import asyncio

    from mock_framework.execution.roles import master

    claims = dict(zip(["http://m0", "http://m1"], leaders))

    async def invoke(url, operation, args, timeout):
        identity = "master-0" if url == "http://m0" else "master-1"
        return {"instances": [{"id": identity}] if claims[url] else []}

    monkeypatch.setattr(master, "invoke", invoke)
    assert (
        asyncio.run(
            master_list_addresses(
                adapter_context(), MasterListAddressesArgs(is_leader=False)
            )
        )
        == expected
    )


@pytest.mark.parametrize(
    "targets,expected", [(None, ["m0:1", "m1:1"]), (["m1:1"], ["m1:1"])]
)
def test_master_get_without_leadership_filter_lists_selected_active_masters(
    monkeypatch, targets, expected
):
    import asyncio

    from mock_framework.execution.roles import master

    async def unexpected_read(*args):
        raise AssertionError("An unfiltered listing does not query leadership")

    monkeypatch.setattr(master, "invoke", unexpected_read)
    assert (
        asyncio.run(
            master_list_addresses(adapter_context(), MasterListAddressesArgs(targets))
        )
        == expected
    )
