"""Exercise the installed console and module entry points."""

import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from urllib.request import urlopen


class InstalledEntryPointTest(unittest.TestCase):
    def test_independent_start_port_conflict_and_signal_exit(self):
        executable = Path(sys.executable).parent / "navi-sched-cache-server"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # This only supplies a bounded container-spec fixture to the test
            # interpreter; the installed server and CLI remain unchanged.
            (root / "sitecustomize.py").write_text(
                "import navi_sched.cache.memory as memory\n"
                "memory.container_memory_bytes = lambda: 64 * 1024 * 1024\n")
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]), NAVI_SCHED_CACHE_EXECUTION_RESERVE_BYTES=str(16 * 1024 * 1024),
                       NAVI_SCHED_CACHE_PORT="0")
            env.update(NAVI_SCHED_CACHE_KMON_ENABLE="1",
                       NAVI_SCHED_CACHE_KMON_SINK_ADDRESS="127.0.0.1")
            for command in ([str(executable)], [sys.executable, "-m", "navi_sched.cache.server"]):
                with socket.socket() as reservation:
                    reservation.bind(("127.0.0.1", 0))
                    http_port = reservation.getsockname()[1]
                env["NAVI_SCHED_CACHE_HTTP_PORT"] = str(http_port)
                process = subprocess.Popen(command, env=env, cwd=root,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    self.assertTrue(select.select([process.stdout], [], [], 10)[0], "server readiness timeout")
                    line = process.stdout.readline()
                    if not line:
                        _, stderr = process.communicate(timeout=10)
                        self.fail("server exited before readiness: " + stderr)
                    ready = json.loads(line)
                    self.assertTrue(ready["ready"])
                    self.assertGreater(ready["port"], 0)
                    with urlopen(f"http://127.0.0.1:{http_port}/health", timeout=5) as response:
                        self.assertEqual(200, response.status)
                        self.assertTrue(json.load(response)["accepted"])
                    conflict_env = dict(env, NAVI_SCHED_CACHE_PORT=str(ready["port"]))
                    failed = subprocess.run([str(executable)], env=conflict_env, cwd=root,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
                    self.assertNotEqual(0, failed.returncode)
                    self.assertIn("listen failed", failed.stderr)
                    process.send_signal(signal.SIGTERM)
                    stdout, stderr = process.communicate(timeout=10)
                    self.assertEqual(0, process.returncode, stderr)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
