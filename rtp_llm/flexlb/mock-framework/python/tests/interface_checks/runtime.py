import asyncio

import pytest
from mock_framework.execution import ExecutionError
from mock_framework.execution.roles.master import master_port
from mock_framework.execution.transport import invoke
from tests.support.runtime import running_components as start_components


def running_components(directory, environment, *, master_main="org.flexlb.MasterMain"):
    return start_components(
        directory, environment, suite="interface_checks", master_main=master_main
    )


def require_master_addresses(count):
    try:
        master_port(count)
    except ExecutionError as error:
        if "enable loopback aliases" not in str(error):
            raise
        pytest.skip(str(error))


async def frontend_states(runtime):
    return await asyncio.gather(
        *(
            invoke(node["control"], "worker/state", {}, 3)
            for node in runtime.topology.list_active_endpoints("frontend")
        )
    )
