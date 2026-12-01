import json
import os
import subprocess
import time

import pytest
from mock_framework.execution.test.helpers import FRAMEWORK
from tests.support.runtime import java_executable


@pytest.fixture
def native_kvcm(tmp_path):
    """Owned native-protocol test process; never contacts a real deployment."""
    processes = []

    def start():
        ready = tmp_path / "kvcm-ready.json"
        log = (tmp_path / "kvcm.log").open("w")
        classpath = os.pathsep.join(
            [
                str(FRAMEWORK / "java/frontend/target/test-classes"),
                str(
                    FRAMEWORK
                    / "java/engine/target/mock-engine-service-1.0-SNAPSHOT-all.jar"
                ),
            ]
        )
        process = subprocess.Popen(
            [
                str(java_executable()),
                "-cp",
                classpath,
                "org.flexlb.mock.frontend.KvcmMetaProbe",
                str(ready),
            ],
            stdout=log,
            stderr=log,
        )
        processes.append((process, log))
        deadline = time.monotonic() + 10
        while not ready.exists():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise AssertionError((tmp_path / "kvcm.log").read_text())
            time.sleep(0.02)
        return json.loads(ready.read_text())

    yield start
    for process, log in processes:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        log.close()
