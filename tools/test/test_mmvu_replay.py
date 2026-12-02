"""CPU checks for MMVU replay evidence and isolation; no model requests."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "mmvu_replay.py"
spec = importlib.util.spec_from_file_location("mmvu_replay", MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ReplayEvidenceTest(unittest.TestCase):
    def test_untrusted_source_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source-mcq.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "approved"):
                m.load_cases(root)

    def test_live_process_generation_checked(self):
        identity = {
            "service_processes": [
                {"role": role, "pid": index + 100, "start_time_ticks": 123}
                for index, role in enumerate(("frontend", "prefill", "decode", "vit"))
            ]
        }
        fields = ["S"] + ["0"] * 18 + ["123"]
        stat = "100 (name with ) parens) " + " ".join(fields)
        with patch.object(Path, "read_text", return_value=stat):
            m.validate_live_identity(identity)
            identity["service_processes"][1]["start_time_ticks"] = 124
            with self.assertRaisesRegex(ValueError, "changed"):
                m.validate_live_identity(identity)
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "verifiable"):
                m.validate_live_identity(identity)

    @staticmethod
    def cross_host_identity():
        return {
            "remote_process_hosts": {
                "prefill-114": {
                    "target": "ycj@192.0.2.114",
                    "identity_file": "/tmp/test/identity_114",
                    "known_hosts_file": "/tmp/test/known_hosts_114",
                }
            },
            "service_processes": [
                {"role": "frontend", "pid": 100, "start_time_ticks": 123},
                {
                    "role": "prefill",
                    "host": "prefill-114",
                    "pid": 100,
                    "start_time_ticks": 123,
                },
                {"role": "decode", "pid": 102, "start_time_ticks": 123},
                {
                    "role": "vit",
                    "host": "prefill-114",
                    "pid": 103,
                    "start_time_ticks": 123,
                },
            ],
        }

    @staticmethod
    def process_stat(pid, start_ticks=123, state="S"):
        fields = [state] + ["0"] * 18 + [str(start_ticks)]
        return f"{pid} (name with ) parens) " + " ".join(fields)

    def ssh_result(self, **overrides):
        stats = {str(pid): self.process_stat(pid) for pid in (100, 103)}
        stats.update(overrides)
        return subprocess.CompletedProcess([], 0, json.dumps(stats), "")

    def test_cross_host_duplicate_pids_are_legal_and_ssh_is_batched(self):
        identity = self.cross_host_identity()
        with (
            patch.object(
                Path, "read_text", autospec=True, return_value=self.process_stat(100)
            ) as read,
            patch.object(m.subprocess, "run", return_value=self.ssh_result()) as ssh,
        ):
            m.validate_live_identity(identity)
        self.assertEqual(
            [str(call.args[0]) for call in read.call_args_list],
            ["/proc/100/stat", "/proc/102/stat"],
        )
        ssh.assert_called_once()
        args, kwargs = ssh.call_args
        command = args[0]
        self.assertEqual(command[-3:], ["--", "ycj@192.0.2.114", "python3 - 100 103"])
        for option in (
            "BatchMode=yes",
            "StrictHostKeyChecking=yes",
            "ClearAllForwardings=yes",
            "ConnectTimeout=5",
            "IdentitiesOnly=yes",
            "IdentityAgent=none",
            "GlobalKnownHostsFile=/dev/null",
            "UserKnownHostsFile=/tmp/test/known_hosts_114",
            "/tmp/test/identity_114",
        ):
            self.assertIn(option, command)
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["input"], m.REMOTE_PROCESS_READER)

    def test_unknown_service_host_is_rejected_before_ssh(self):
        identity = self.cross_host_identity()
        identity["service_processes"][1]["host"] = "unconfigured"
        with patch.object(m.subprocess, "run") as ssh:
            with self.assertRaisesRegex(ValueError, "unknown service process host"):
                m.validate_live_identity(identity)
            ssh.assert_not_called()

    def test_duplicate_remote_pid_on_same_host_is_rejected_before_ssh(self):
        identity = self.cross_host_identity()
        identity["service_processes"][3]["pid"] = 100
        with patch.object(m.subprocess, "run") as ssh:
            with self.assertRaisesRegex(ValueError, "duplicate service process"):
                m.validate_live_identity(identity)
            ssh.assert_not_called()

    def test_bad_remote_process_states_fail_closed(self):
        identity = self.cross_host_identity()
        for stat, message in (
            (self.process_stat(100, start_ticks=124), "changed or exited"),
            (self.process_stat(100, state="Z"), "changed or exited"),
            (None, "is no longer verifiable"),
            ("truncated", "is no longer verifiable"),
        ):
            with (
                self.subTest(stat=stat),
                patch.object(Path, "read_text", return_value=self.process_stat(100)),
                patch.object(
                    m.subprocess, "run", return_value=self.ssh_result(**{"100": stat})
                ),
            ):
                with self.assertRaisesRegex(ValueError, f"prefill-114:100 {message}"):
                    m.validate_live_identity(identity)

    def test_ssh_errors_and_missing_results_fail_closed(self):
        identity = self.cross_host_identity()
        for failure in (
            subprocess.CalledProcessError(255, ["ssh"]),
            subprocess.TimeoutExpired(["ssh"], 10),
            FileNotFoundError("ssh"),
            subprocess.CompletedProcess([], 0, "not JSON", ""),
            subprocess.CompletedProcess([], 0, "{}", ""),
        ):
            kwargs = (
                {"side_effect": failure}
                if isinstance(failure, Exception)
                else {"return_value": failure}
            )
            with (
                self.subTest(failure=failure),
                patch.object(Path, "read_text", return_value=self.process_stat(100)),
                patch.object(m.subprocess, "run", **kwargs),
            ):
                with self.assertRaisesRegex(
                    ValueError, "prefill-114 .*no longer verifiable"
                ):
                    m.validate_live_identity(identity)

    @staticmethod
    def fusion_identity():
        identity = {key: "a" * length for key, length in m.IDENTITY_FIELDS.items()}
        identity["frontend_endpoint"] = "http://127.0.0.1:21280/v1"
        identity["service_processes"] = [
            {"role": role, "pid": index + 100, "start_time_ticks": 123}
            for index, role in enumerate(
                ["frontend"] * 2 + ["pdfusion"] * 6 + ["vit"] * 2
            )
        ]
        return identity

    def test_fusion_identity_attests_all_ten_processes_and_listener(self):
        identity = self.fusion_identity()
        endpoint = "http://127.0.0.1:21280/v1/chat/completions"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity.json"
            path.write_text(json.dumps(identity))
            with patch.object(
                Path, "read_text", autospec=True, return_value=self.process_stat(100)
            ) as read:
                self.assertEqual(
                    m.runtime_identity_sha256(
                        path, check_live=True, expected_endpoint=endpoint
                    ),
                    m.sha256(path),
                )
                self.assertEqual(
                    [str(call.args[0]) for call in read.call_args_list],
                    [f"/proc/{row['pid']}/stat" for row in identity["service_processes"]],
                )
                with self.assertRaisesRegex(ValueError, "attested frontend"):
                    m.runtime_identity_sha256(
                        path,
                        check_live=True,
                        expected_endpoint="http://127.0.0.1:21281/v1/chat/completions",
                    )

            def read_changed_process(proc_stat, **kwargs):
                pid = int(proc_stat.parent.name)
                return self.process_stat(pid, start_ticks=124 if pid == 105 else 123)

            with patch.object(
                Path, "read_text", autospec=True, side_effect=read_changed_process
            ):
                with self.assertRaisesRegex(ValueError, "service process 105 changed"):
                    m.runtime_identity_sha256(
                        path, check_live=True, expected_endpoint=endpoint
                    )

            identity["runtime_sha256"] = "not-a-runtime-hash"
            path.write_text(json.dumps(identity))
            with self.assertRaisesRegex(ValueError, "64-digit hex field runtime_sha256"):
                m.runtime_identity_sha256(
                    path, check_live=True, expected_endpoint=endpoint
                )

    def test_fusion_identity_requires_vit(self):
        identity = self.fusion_identity()
        identity["service_processes"] = [
            row for row in identity["service_processes"] if row["role"] != "vit"
        ]
        with patch.object(Path, "read_text") as read:
            with self.assertRaisesRegex(ValueError, "must bind one topology"):
                m.validate_live_identity(identity)
            read.assert_not_called()

    def test_fusion_identity_rejects_mixed_split_roles(self):
        identity = self.fusion_identity()
        identity["service_processes"] += [
            {"role": "prefill", "pid": 110, "start_time_ticks": 123},
            {"role": "decode", "pid": 111, "start_time_ticks": 123},
        ]
        with patch.object(Path, "read_text") as read:
            with self.assertRaisesRegex(ValueError, "must bind one topology"):
                m.validate_live_identity(identity)
            read.assert_not_called()

    def test_runtime_identity_rejects_another_frontend(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity.json"
            identity = {key: "a" * length for key, length in m.IDENTITY_FIELDS.items()}
            identity["frontend_endpoint"] = "http://127.0.0.1:19980/v1"
            path.write_text(json.dumps(identity))
            m.runtime_identity_sha256(
                path, expected_endpoint="http://127.0.0.1:19980/v1/chat/completions"
            )
            with self.assertRaisesRegex(ValueError, "attested frontend"):
                m.runtime_identity_sha256(
                    path, expected_endpoint="http://127.0.0.1:29980/v1/chat/completions"
                )

    def http_attempt(self, body, declared_size=None, status=200):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header(
                    "Content-Length",
                    str(len(body) if declared_size is None else declared_size),
                )
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        attempt = {}
        try:
            m.complete_attempt(
                f"http://127.0.0.1:{server.server_port}/", b"{}", 3, attempt
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        return attempt

    def test_null_message_preserves_terminal_error_and_raw_body(self):
        body = b'{"choices":[{"message":null}]}'
        attempt = self.http_attempt(body)
        self.assertEqual(attempt["status"], "error")
        self.assertEqual(attempt["http_status"], 200)
        self.assertEqual(attempt["response_body"], body.decode())
        self.assertIn("ended_at", attempt)

    def test_incomplete_response_preserves_received_bytes(self):
        attempt = self.http_attempt(b'{"choices":', declared_size=100)
        self.assertEqual(attempt["status"], "error")
        self.assertEqual(attempt["http_status"], 200)
        self.assertEqual(attempt["response_body"], '{"choices":')
        self.assertTrue(attempt["response_truncated"])
        self.assertEqual(attempt["response_missing_bytes"], 89)

    def test_http_failure_preserves_body(self):
        attempt = self.http_attempt(b'{"error":"busy"}', status=503)
        self.assertEqual(attempt["status"], "error")
        self.assertEqual(attempt["http_status"], 503)
        self.assertEqual(attempt["response_body"], '{"error":"busy"}')

    def test_scoring_cannot_race_inference_or_another_scorer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (root / "run.lock").open("a+") as lock:
                m.fcntl.flock(lock, m.fcntl.LOCK_EX | m.fcntl.LOCK_NB)
                with patch.object(m, "_score_locked") as inner:
                    with self.assertRaises(BlockingIOError):
                        m.score(root, root, root / "identity.json")
                    inner.assert_not_called()

    def test_separate_runs_have_unique_identity_and_reject_foreign_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source-mcq.json").write_text("{}")
            identity = root / "identity.json"
            fields = {key: "a" * length for key, length in m.IDENTITY_FIELDS.items()}
            fields["frontend_endpoint"] = "http://127.0.0.1:1/v1"
            identity.write_text(json.dumps(fields))
            case = {
                "id": "validation_1",
                "prompt": "question",
                "video_path": "videos/Art/0.mp4",
            }
            with (
                patch.object(m, "load_cases", return_value=[case]),
                patch.object(
                    m,
                    "verify_media",
                    return_value={case["video_path"]: {"sha256": "a" * 64}},
                ),
                patch.object(m, "validate_live_identity"),
                patch.object(m, "run_case"),
            ):
                for name in ("first", "second"):
                    m.inference(
                        root,
                        root / name,
                        identity,
                        "http://127.0.0.1:1/v1",
                        "glm_5",
                        1,
                        1800,
                        False,
                    )
                before = (root / "first/run.json").read_bytes()
                m.inference(
                    root,
                    root / "first",
                    identity,
                    "http://127.0.0.1:1/v1",
                    "glm_5",
                    1,
                    1800,
                    False,
                )
                self.assertEqual(before, (root / "first/run.json").read_bytes())
            first_sha = m.sha256(root / "first/run.json")
            second_sha = m.sha256(root / "second/run.json")
            self.assertNotEqual(first_sha, second_sha)
            foreign = {"round": 1, "id": "validation_1", "run_sha256": first_sha}
            m.write_json(m.output_path(root / "second", 1, "validation_1"), foreign)
            with self.assertRaisesRegex(ValueError, "invalid persisted prediction"):
                m.load_prediction(root / "second", 1, "validation_1", second_sha)

    def test_service_change_during_request_preserves_response_but_rejects_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = {
                "id": "validation_1",
                "prompt": "question",
                "video_path": "videos/Art/0.mp4",
            }
            video = root / case["video_path"]
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video")
            (root / "round-1").mkdir()
            (root / "requests/round-1").mkdir(parents=True)
            config = {
                "endpoint": "http://127.0.0.1:1/v1/chat/completions",
                "runtime_identity_sha256": "same",
                "model": "glm_5",
                "request_timeout": 3,
            }

            def response(endpoint, body, timeout, attempt):
                attempt.update(
                    status="succeeded", response_body="original raw response"
                )

            with (
                patch.object(
                    m,
                    "runtime_identity_sha256",
                    side_effect=["same", ValueError("process changed")],
                ),
                patch.object(m, "complete_attempt", side_effect=response),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "deployment identity changed"
                ):
                    m.run_case(
                        case,
                        1,
                        root,
                        "run",
                        config,
                        root,
                        m.sha256(video),
                        False,
                        root / "identity.json",
                    )
            row = m.read_json(m.output_path(root, 1, case["id"]))
            self.assertEqual(row["attempts"][0]["status"], "error")
            self.assertEqual(
                row["attempts"][0]["response_body"], "original raw response"
            )


if __name__ == "__main__":
    unittest.main()
