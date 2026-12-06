import os
import signal
import subprocess
import threading
import unittest
from unittest.mock import Mock, call, patch

import rtp_llm.start_decode_with_vit as launcher


class StartDecodeWithVitTest(unittest.TestCase):
    def setUp(self):
        self.args = launcher.parse_args(
            [
                "--decode-port", "31600",
                "--vit-port", "30800",
                "--health-port", "30250",
                "--decode-args", "--tp_size", "2",
                "--vit-args", "--vit_cpp_streams", "4",
            ]
        )
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.decode = Mock(poll=Mock(return_value=None))
        self.vit = Mock(poll=Mock(return_value=None))

    def test_vit_shares_visible_devices_without_inheriting_decode_rank(self):
        with (
            patch.dict(
                os.environ,
                {"CUDA_VISIBLE_DEVICES": "5,4", "WORLD_SIZE": "2", "LOG_PATH": "/logs/d"},
                clear=True,
            ),
            patch.object(launcher.subprocess, "Popen") as popen,
        ):
            launcher._start_server("VIT", self.args.vit_port, self.args.vit_args)
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5,4")
        self.assertEqual(env["WORLD_SIZE"], "1")
        self.assertEqual(env["LOG_PATH"], "/logs/d/vit")
        self.assertTrue(
            env["RTP_VIT_CPP_PROXY_BIN"].endswith("/native_vit/vit_rpc_proxy")
        )
        self.assertEqual(env["VIT_PROXY_LOAD_BALANCE_STRATEGY"], "split_idle")

    def test_vit_follows_decode_readiness_and_drains_last(self):
        actions = Mock()
        actions.start.side_effect = [self.decode, self.vit]
        actions.decode_ready.return_value = True
        actions.vit_ready.return_value = True

        def stop_after_ready(_timeout):
            self.assertTrue(self.ready.is_set())
            self.stopping.set()

        with (
            patch.object(launcher, "_start_server", actions.start),
            patch.object(launcher, "_stop_server", actions.stop),
            patch.object(launcher.time, "sleep", side_effect=stop_after_ready),
        ):
            launcher.supervise(
                self.args,
                actions.decode_ready,
                actions.vit_ready,
                self.ready,
                self.stopping.is_set,
            )
        self.assertEqual(
            actions.mock_calls,
            [
                call.start("DECODE", 31600, ["--tp_size", "2"]),
                call.decode_ready(),
                call.start("VIT", 30800, ["--vit_cpp_streams", "4"]),
                call.vit_ready(),
                call.decode_ready(),
                call.vit_ready(),
                call.stop("DECODE", self.decode, 600),
                call.stop("VIT", self.vit, 600),
            ],
        )
        self.assertFalse(self.ready.is_set())

    def test_vit_failure_during_startup_releases_decode(self):
        self.vit.poll.return_value = 1
        with (
            patch.object(launcher, "_start_server", side_effect=[self.decode, self.vit]),
            patch.object(launcher, "_stop_server") as stop,
            self.assertRaisesRegex(RuntimeError, "VIT exited with status 1"),
        ):
            launcher.supervise(
                self.args, lambda: True, lambda: False, self.ready, self.stopping.is_set
            )
        self.assertFalse(self.ready.is_set())
        self.assertEqual(
            stop.call_args_list,
            [call("DECODE", self.decode, 600), call("VIT", self.vit, 600)],
        )

    def test_shutdown_escalates_to_the_child_process_group(self):
        process = Mock(pid=123, poll=Mock(return_value=None))
        process.wait.side_effect = [subprocess.TimeoutExpired("server", 1), -9]
        with patch.object(launcher.os, "killpg") as kill_group:
            launcher._stop_server("DECODE", process, 1)
        process.terminate.assert_called_once_with()
        kill_group.assert_called_once_with(123, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
