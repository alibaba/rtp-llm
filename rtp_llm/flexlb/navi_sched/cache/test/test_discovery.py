"""Verify bounded SDK log diagnostics without creating network connections."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from navi_sched.cache.discovery import vip_bootstrap_log_stats


class DiscoveryLogTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "vipclient-logs/vip-client"
        self.path.parent.mkdir()
        self.environment = patch.dict(os.environ, {"VIPCLIENT_SET_LOG_PATH": self.directory.name})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    @staticmethod
    def line(code, domain="jmenv.fixture", pid=None):
        return (f"[request_client.cpp:QueryVipDomain():1] [{os.getpid() if pid is None else pid}:7] "
                f"[ERROR] curl:http://{domain}:8080/vipserver/serverlist?secret=private, code:{code}\n")

    def test_latest_matching_process_and_environment_only(self):
        self.path.write_text(self.line(6) + self.line(7) + self.line(28, pid=os.getpid() + 1)
                             + self.line(28, domain="jmenv.other"))
        self.assertEqual({"registry_log_curl_error": 7}, vip_bootstrap_log_stats("jmenv.fixture"))

    def test_missing_and_unreadable_logs_are_optional(self):
        self.assertEqual({}, vip_bootstrap_log_stats("jmenv.fixture"))
        self.path.mkdir()
        self.assertEqual({}, vip_bootstrap_log_stats("jmenv.fixture"))

    def test_only_numeric_error_leaves_helper(self):
        self.path.write_text(self.line(28))
        self.assertEqual({"registry_log_curl_error": 28}, vip_bootstrap_log_stats("jmenv.fixture"))
        self.assertNotIn("private", str(vip_bootstrap_log_stats("jmenv.fixture")))

    def test_does_not_scan_beyond_tail(self):
        self.path.write_text(self.line(6) + "x" * (64 * 1024) + "\n")
        self.assertEqual({}, vip_bootstrap_log_stats("jmenv.fixture"))
        with self.path.open("a") as output:
            output.write(self.line(7))
        self.assertEqual({"registry_log_curl_error": 7}, vip_bootstrap_log_stats("jmenv.fixture"))

    def test_invalid_codes_and_partial_records_are_ignored(self):
        for value in [0, -1, 256, 9999, "private", "6private"]:
            with self.subTest(value=value):
                self.path.write_text(self.line(value))
                self.assertEqual({}, vip_bootstrap_log_stats("jmenv.fixture"))

    def test_domain_is_matched_literally(self):
        self.path.write_text(self.line(7, domain="jmenvXfixture"))
        self.assertEqual({}, vip_bootstrap_log_stats("jmenv.fixture"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
