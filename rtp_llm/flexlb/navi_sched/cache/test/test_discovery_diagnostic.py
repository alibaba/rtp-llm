import contextlib
import importlib.util
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("diagnostic", Path(__file__).with_name("diagnose_discovery.py"))
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


class DiagnosticTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("NAVI_SCHED_CACHE_TEST_WHEEL"), "requires packaged Linux wheel")
    def test_direct_probe_requires_all_native_servers_and_verifies_cross_client_data(self):
        from navi_sched.cache import NaviSchedCacheClientConfig
        from test_python import _server_process

        context = multiprocessing.get_context("spawn")
        servers, endpoints = [], []
        try:
            for _ in range(3):
                parent, child = context.Pipe()
                process = context.Process(target=_server_process, args=(child,))
                process.start()
                servers.append((process, parent))
                self.assertTrue(parent.poll(30), "native server not ready")
                endpoints.append(["127.0.0.1", parent.recv()])
            config = NaviSchedCacheClientConfig(diagnostic_nodes=endpoints, block_bytes=4096, timeout_ms=1000)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                diagnostic.direct_data_probe(config, endpoints)
            event = json.loads(output.getvalue())
            self.assertEqual({"event": "cache_discovery_diagnostic", "phase": "direct_data_probe",
                              "passed": True, "node_count": 3, "bytes_verified": 50176,
                              "discovery_bypassed_for_test": True}, event)
            process, parent = servers[-1]
            parent.send("stop")
            process.join(15)
            self.assertEqual(0, process.exitcode)
            with self.assertRaises((AssertionError, ConnectionError)):
                diagnostic.direct_data_probe(config, endpoints)
            for invalid in [[], endpoints * 2, [endpoints[0]] * 2,
                            [["127.0.0.1", True]], [["127.0.0.1", 65536]]]:
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    diagnostic.direct_data_probe(config, invalid)
        finally:
            for process, parent in servers:
                if process.is_alive():
                    parent.send("stop")
                    process.join(15)
                if process.is_alive():
                    process.kill()
                    process.join()
                parent.close()

    def test_curl_request_stays_out_of_argv_and_report(self):
        url = "http://jmenv.fixture:8080/vipserver/serverlist?secret=private-token"
        def run(argv, **kwargs):
            Path(argv[argv.index("--output") + 1]).write_bytes(b"private-response")
            Path(argv[argv.index("--dump-header") + 1]).write_text(
                "Server: Tengine/2.3.0\r\nContent-Type: text/html\r\nSet-Cookie: private-cookie\r\n")
            return SimpleNamespace(returncode=0, stdout="403\n11.226.7.60\n0.125", stderr="private-error")
        with tempfile.TemporaryDirectory() as directory, patch.object(diagnostic.shutil, "which", return_value="curl"), \
                patch.object(diagnostic.subprocess, "run", side_effect=run) as process:
            result = diagnostic.curl_probe(url, 1, Path(directory))
        self.assertEqual(403, result["http_status"])
        self.assertEqual(0, result["curl_exit_code"])
        self.assertEqual("11.226.7.60", result["remote_ip"])
        self.assertEqual(0.125, result["elapsed_seconds"])
        self.assertEqual(0, result["serverlist_ip_count"])
        self.assertEqual("text/html", result["response_content_type"])
        self.assertEqual(["tengine"], result["response_server_families"])
        self.assertEqual("-q", process.call_args.args[0][1])
        self.assertIn("--globoff", process.call_args.args[0])
        self.assertIn("private-token", process.call_args.kwargs["input"])
        self.assertNotIn("private-token", str(process.call_args.args))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            diagnostic.emit("bootstrap_http", **result)
        self.assertNotIn("private", output.getvalue())
        self.assertNotIn("jmenv.fixture", output.getvalue())

    def test_label_comparison_preserves_raw_value_and_other_parameters(self):
        raw = "http://jmenv.fixture:8080/vipserver/serverlist?nofix=1&labels=app:fixture,site:na61#private"
        plain, encoded = diagnostic.label_variants(raw)
        self.assertEqual("http://jmenv.fixture:8080/vipserver/serverlist?nofix=1", plain)
        self.assertEqual("http://jmenv.fixture:8080/vipserver/serverlist?nofix=1&labels=app%3Afixture%2Csite%3Ana61%23private", encoded)
        self.assertEqual((plain, plain), diagnostic.label_variants(plain))

    def test_fixed_response_features_never_echo_payload_or_headers(self):
        result = diagnostic.response_features(
            b"The plain HTTP request was sent to HTTPS port. private-secret",
            "Server: nginx/1.2.3\r\nSet-Cookie: private-cookie\r\nContent-Type: text/html;charset=utf-8\r\n")
        self.assertEqual(["plain_http_to_https"], result["response_traits"])
        self.assertEqual(["nginx"], result["response_server_families"])
        self.assertEqual("text/html", result["response_content_type"])
        self.assertNotIn("private", json.dumps(result))
        no_hosts = diagnostic.response_features(
            b"caused: no hosts for vipserver, url: http://private.fixture/?token=private", "")
        self.assertEqual(["no_hosts_for_vipserver"], no_hosts["response_traits"])
        self.assertNotIn("private", json.dumps(no_hosts))

    def test_failed_request_cannot_reuse_previous_response(self):
        paths = []
        def run(argv, **kwargs):
            path = Path(argv[argv.index("--output") + 1]);paths.append(path)
            if len(paths) == 1:
                path.write_bytes(b"11.1.2.3\n")
                return SimpleNamespace(returncode=0, stdout="200\n11.1.2.3\n0.1", stderr="")
            return SimpleNamespace(returncode=28, stdout="000\n\n5.0", stderr="private-error")
        with tempfile.TemporaryDirectory() as directory, patch.object(diagnostic.shutil, "which", return_value="curl"), \
                patch.object(diagnostic.subprocess, "run", side_effect=run) as process:
            first = diagnostic.curl_probe("http://jmenv.fixture:8080/", 5, Path(directory))
            second = diagnostic.curl_probe("http://jmenv.fixture:8080/", 5, Path(directory), pin_ip="11.1.2.3")
        self.assertEqual(1, first["serverlist_ip_count"])
        self.assertEqual(0, second["serverlist_ip_count"])
        self.assertEqual(0, second["response_bytes"])
        self.assertNotEqual(paths[0], paths[1])
        argv = process.call_args.args[0]
        self.assertEqual("jmenv.fixture:8080:11.1.2.3", argv[argv.index("--resolve") + 1])

    def test_log_report_filters_process_and_hides_request(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"VIPCLIENT_SET_LOG_PATH": directory}):
            path = Path(directory) / "vipclient-logs/vip-client"
            report, url = diagnostic.log_snapshot("jmenv.fixture")
            self.assertFalse(report["log_available"])
            self.assertIsNone(url)
            path.parent.mkdir()
            expected = "http://jmenv.fixture:8080/vipserver/serverlist?secret=private-token"
            path.write_text(f"[{os.getpid()}:7] QueryVipDomain request url: {expected}\n"
                            f"[{os.getpid() + 1}:7] QueryVipDomain request url: http://foreign:8080/\n")
            report, url = diagnostic.log_snapshot("jmenv.fixture")
            self.assertEqual(expected, url)
            self.assertEqual(1, report["own_log_records"])
            self.assertEqual(1, report["bootstrap_requests"])
            self.assertTrue(report["bootstrap_url_matches_config"])
            self.assertNotIn("private", json.dumps(report))
            for invalid in ["http://foreign:8080/", "http://secret@jmenv.fixture:8080/",
                            "https://jmenv.fixture:8080/", "http://jmenv.fixture:80/"]:
                path.write_text(f"[{os.getpid()}:7] QueryVipDomain request url: {invalid}\n")
                report, url = diagnostic.log_snapshot("jmenv.fixture")
                self.assertFalse(report["bootstrap_url_matches_config"])
                self.assertIsNone(url)


if __name__ == "__main__":
    unittest.main(verbosity=2)
