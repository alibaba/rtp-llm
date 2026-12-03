"""Internal stream reads retain their semantics and never masquerade as public GETs."""
import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from navi_sched.cache import NaviSchedCacheKey
from navi_sched.cache import checkpoint as module


class InternalReadMetricsTest(unittest.TestCase):
    def setUp(self):
        self.backend = module.NaviSchedCacheCheckpointBackend.__new__(module.NaviSchedCacheCheckpointBackend)
        self.backend._tenant = "fixture-private-tenant"
        self.backend._root = "fixture-private-root"
        self.backend._block_bytes = 4096
        self.backend._read_snapshot = None
        self.backend._client = SimpleNamespace(
            _get=Mock(), _report_operation=Mock(), _report_client_read_success=Mock(),
            get_file=Mock(return_value=None), _positions={})
        self.key = self.backend._key("private-case/private-lineage/secret-file", metadata=True)

    def test_metadata_stream_counts_once_without_public_get_or_read_success(self):
        name = "case/lineage/object"
        _, frames = self.backend._frames(name, b"metadata-record")
        raw = b"".join(frames)
        self.backend._client._get.return_value = raw
        self.assertEqual(b"metadata-record", self.backend._load_objects(name, metadata=True)[name][1])
        self.backend._client._get.assert_called_once()
        args = self.backend._client._report_operation.call_args.args
        self.assertEqual((16, 0, len(raw)), args[:3])
        self.backend._client.get_file.assert_not_called()
        self.backend._client._report_client_read_success.assert_not_called()

    def test_legacy_fallback_is_distinct_and_preserves_the_single_fallback_read(self):
        name = "case/lineage/object"
        _, frames = self.backend._frames(name, b"legacy-record")
        raw = b"".join(frames)
        self.backend._client._get.return_value = raw
        with patch.object(self.backend, "_require_committed_prefix"):
            self.assertEqual(b"legacy-record", self.backend._load_objects(name)[name][1])
        self.backend._client.get_file.assert_called_once()
        self.backend._client._get.assert_called_once()
        self.assertEqual((17, 0, len(raw)), self.backend._client._report_operation.call_args.args[:3])
        self.backend._client._report_client_read_success.assert_not_called()

    def test_none_miss_and_empty_byte_hit_keep_original_distinction(self):
        for operation in (16, 17):
            for value, status in ((None, 1), (b"", 0)):
                self.backend._client._get.return_value = value
                self.assertIs(value, self.backend._read_internal(self.key, operation))
                self.assertEqual((operation, status, 0), self.backend._client._report_operation.call_args.args[:3])

    def test_read_exception_identity_is_preserved_and_reported_as_100(self):
        error = ConnectionError("fixture-secret-uri-not-for-logs")
        self.backend._client._get.side_effect = error
        with self.assertRaises(ConnectionError) as caught:
            self.backend._read_internal(self.key, 16)
        self.assertIs(error, caught.exception)
        self.assertEqual((16, 100, 0), self.backend._client._report_operation.call_args.args[:3])

    def test_reporting_failure_never_changes_payload_or_masks_the_read_error(self):
        self.backend._client._report_operation.side_effect = RuntimeError("reporter failure")
        self.backend._client._get.return_value = b"data"
        self.assertEqual(b"data", self.backend._read_internal(self.key, 16))
        error = OSError("read failure")
        self.backend._client._get.side_effect = error
        with self.assertRaises(OSError) as caught:
            self.backend._read_internal(self.key, 17)
        self.assertIs(error, caught.exception)

    def test_snapshot_reuse_does_not_fabricate_another_network_read(self):
        name = "case/lineage/object"
        _, frames = self.backend._frames(name, b"value")
        self.backend._client._get.return_value = b"".join(frames)
        self.backend._read_snapshot = {}
        self.assertEqual(self.backend._objects(name, metadata=True), self.backend._objects(name, metadata=True))
        self.backend._client._get.assert_called_once()
        self.backend._client._report_operation.assert_called_once()

    def test_large_read_log_is_bounded_shared_and_contains_only_hash_identity(self):
        self.assertEqual(32 * 1024 * 1024, module._LARGE_INTERNAL_READ_BYTES)
        second = module.NaviSchedCacheCheckpointBackend.__new__(module.NaviSchedCacheCheckpointBackend)
        second._client = self.backend._client
        payload = b"private-URI-and-payload-body-must-not-be-printed"
        self.backend._client._get.return_value = payload
        output = io.StringIO()
        with patch.object(module, "_LARGE_INTERNAL_READ_BYTES", 1), patch.object(module, "_large_read_log_period_start", 0), patch.object(module, "_large_read_log_emitted", 0), patch.object(module.time, "monotonic", return_value=100), contextlib.redirect_stdout(output):
            for index in range(20):
                backend = self.backend if index % 2 else second
                self.assertEqual(payload, backend._read_internal(self.key, 16 if index % 2 else 17))
        lines = output.getvalue().splitlines()
        self.assertEqual(8, len(lines))
        for line in lines:
            event = json.loads(line)
            self.assertEqual({"event", "purpose", "key_hash", "bytes", "elapsed_ms"}, set(event))
            self.assertEqual(self.key.hash(), event["key_hash"])
            self.assertIn(event["purpose"], ("metadata_index_read", "legacy_fallback_read"))
        for secret in ("private-case", "private-lineage", "secret-file", "fixture-private", payload.decode()):
            self.assertNotIn(secret, output.getvalue())
        self.assertEqual(20, self.backend._client._get.call_count)
        self.assertEqual(20, self.backend._client._report_operation.call_count)

    def test_invalid_raw_log_identity_or_print_failure_has_no_effect(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            module._log_large_internal_read(16, "oss://private-not-a-hash", 32 * 1024 * 1024, 1)
        self.assertEqual("", output.getvalue())
        self.backend._client._get.return_value = b"safe"
        with patch.object(module, "_LARGE_INTERNAL_READ_BYTES", 1), patch("builtins.print", side_effect=OSError("log sink")), patch.object(module, "_large_read_log_emitted", 0):
            self.assertEqual(b"safe", self.backend._read_internal(self.key, 16))


if __name__ == "__main__":
    unittest.main()
