import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from mock_framework.config.compiler import CompiledCase, compile_environment
from mock_framework.execution.environment import RunEnvironment
from mock_framework.execution.launch import prepare_launch
from mock_framework.execution.step_trace import StepTrace
from mock_framework.execution.test.helpers import FRAMEWORK
from mock_framework.execution.test.helpers.zookeeper import command as zookeeper_command


def java_executable():
    return Path(os.environ["JAVA_HOME"]) / "bin/java"


def _native_recipe(environment, *, master_main="org.flexlb.MasterMain"):
    java = java_executable()
    master = FRAMEWORK / "java/master/target"
    classpath = [
        str(master / "classes"),
        (master / "dependencies.txt").read_text().strip(),
    ]
    if master_main != "org.flexlb.MasterMain":
        classpath.insert(0, str(master / "test-classes"))
    jvm = [str(java), "-XX:ActiveProcessorCount=2"]
    components = {
        "master": {
            "command": jvm + ["-cp", os.pathsep.join(classpath), master_main],
            "startup_timeout": "60s",
        },
    }
    for role in ("prefill", "decode", "vit"):
        if role in environment:
            components[role] = {
                "command": jvm
                + [
                    "-cp",
                    str(
                        FRAMEWORK
                        / "java/engine/target/mock-engine-service-1.0-SNAPSHOT-all.jar"
                    ),
                    "org.flexlb.mock.engine.EngineMain",
                ],
            }
    if "frontend" in environment:
        components["frontend"] = {
            "command": jvm
            + [
                "-jar",
                str(
                    FRAMEWORK
                    / "java/frontend/target/mock-frontend-1.0-SNAPSHOT-all.jar"
                ),
            ],
        }
    return {
        "components": components,
        "zookeeper": {"command": zookeeper_command(FRAMEWORK, java)},
    }


@asynccontextmanager
async def running_components(
    directory,
    environment,
    *,
    suite,
    master_main="org.flexlb.MasterMain",
    prometheus=None,
):
    """Start the requested JVMs and close them even when a pytest assertion fails."""
    configuration = CompiledCase(
        id=suite,
        describe=suite.replace("_", " "),
        name=None,
        directory=directory,
        environment=compile_environment(environment, directory=directory),
        phases=(),
        view=None,
        source=directory,
    )
    recipe = _native_recipe(environment, master_main=master_main)
    if prometheus is not None:
        recipe["prometheus"] = prometheus
    launch = prepare_launch(recipe, configuration, directory)
    records = StepTrace(directory / "result", configuration, launch)
    runtime = RunEnvironment(configuration, launch, records)
    passed = False
    try:
        await runtime.start()
        yield runtime
        passed = True
    finally:
        errors = await runtime.close()
        records.close(
            {
                "status": "PASS" if passed and not errors else "ERROR",
                "cleanup_errors": errors,
            }
        )
        assert not errors, errors


async def wait_for(observe, accepts, description, *, seconds=15):
    deadline = time.monotonic() + seconds
    while True:
        value = await observe()
        if accepts(value):
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Timed out waiting for {description}; last observation: {value!r}"
            )
        await asyncio.sleep(0.1)


async def current_leaders(runtime):
    return await runtime.masters.list_addresses(None, True, remaining=lambda: 3)


async def discovered_engines(runtime, role):
    return await runtime.masters.list_engine_addresses(None, role, remaining=lambda: 3)
