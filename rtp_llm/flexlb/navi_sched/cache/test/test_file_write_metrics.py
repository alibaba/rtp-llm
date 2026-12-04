"""File write metrics cover caller work and metadata preparation exactly once.

Only the clock and external operations are substituted. The production Python
write methods and inventory bookkeeping run unchanged; no transport is started.
"""
from types import SimpleNamespace
import random
import unittest
from unittest.mock import Mock, patch

from navi_sched.cache import client as module


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FileWriteMetricsTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.clock_patch = patch.object(module.time, "monotonic", self.clock.monotonic)
        self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        self.root = SimpleNamespace(hash=lambda: "root-hash")
        self.leaf = SimpleNamespace(hash=lambda: "leaf-hash")
        self.client = module.NaviSchedCacheClient.__new__(module.NaviSchedCacheClient)
        self.client._config = SimpleNamespace(block_bytes=2)
        self.client._root_key = Mock(side_effect=lambda key: key)
        self.client._file_bindings = {"leaf-hash": (self.root, "state", "generation")}
        self.client._file_written = {}
        self.client._written_keys = {}
        self.client._written_bytes = 0
        self.client._report_client_keys = Mock()
        self.events = []
        self.client._report_client_operation = lambda *values: self.events.append(values)
        self.client._prepare_file = Mock(side_effect=self.prepare)
        self.client._append_payloads_impl = Mock(side_effect=self.payload)

    def prepare(self, *args, **kwargs):
        self.clock.advance(0.25)
        return self.leaf

    def payload(self, leaf, data, blocks):
        self.assertIs(self.leaf, leaf)
        self.assertEqual(data, blocks)
        self.clock.advance(0.75)
        return sum(map(len, blocks))

    def write(self, direct, data=b"abcd"):
        if direct:
            return self.client._append_file_blocks(self.root, "state", (data[:2], data[2:]))
        return self.client.append_file(self.root, "state", data)

    def test_prepare_failure_reports_one_write_failure_with_elapsed_time(self):
        for direct in (False, True):
            with self.subTest(direct_blocks=direct):
                self.clock.now = 0.0
                self.events.clear()
                error = ConnectionError("metadata preparation unavailable")
                def fail(*args, **kwargs):
                    self.clock.advance(0.5)
                    raise error
                self.client._prepare_file.side_effect = fail
                with self.assertRaises(ConnectionError) as caught:
                    self.write(direct)
                self.assertIs(error, caught.exception)
                self.assertEqual([(0, 100, 0, 500.0)], self.events)
                self.client._append_payloads_impl.assert_not_called()
                self.client._report_client_keys.assert_not_called()

    def test_direct_tensor_blocks_include_prepare_and_payload_once(self):
        self.assertEqual(4, self.write(True))
        self.assertEqual([(0, 0, 4, 1000.0)], self.events)
        self.client._prepare_file.assert_called_once_with(self.root, "state", create=True)
        self.client._append_payloads_impl.assert_called_once_with(self.leaf, (b"ab", b"cd"), (b"ab", b"cd"))
        self.assertEqual({"root-hash": ("generation", 4)}, self.client._written_keys)
        self.assertEqual(4, self.client._written_bytes)
        self.client._report_client_keys.assert_called_once_with(1, 4, 4, True)

    def test_public_file_write_includes_slicing_at_zero_start_without_double_report(self):
        clock = self.clock
        class SlowBytes(bytes):
            def __getitem__(self, item):
                clock.advance(0.125)
                return super().__getitem__(item)
        self.assertEqual(6, self.client.append_file(self.root, "state", SlowBytes(b"abcdef")))
        self.assertEqual([(0, 0, 6, 1375.0)], self.events)
        self.client._append_payloads_impl.assert_called_once_with(
            self.leaf, (b"ab", b"cd", b"ef"), (b"ab", b"cd", b"ef"))
        self.client._report_client_keys.assert_called_once_with(1, 6, 6, True)

    def test_payload_failure_keeps_prepare_time_exception_and_single_report(self):
        error = ConnectionError("payload acknowledgement unavailable")
        def fail(*args):
            self.clock.advance(0.125)
            raise error
        self.client._append_payloads_impl.side_effect = fail
        with self.assertRaises(ConnectionError) as caught:
            self.write(False)
        self.assertIs(error, caught.exception)
        self.assertEqual([(0, 100, 0, 375.0)], self.events)
        self.client._report_client_keys.assert_not_called()

    def test_slicing_failure_reports_once_before_prepare(self):
        clock = self.clock
        error = MemoryError("controlled allocation failure")
        class FailingBytes(bytes):
            def __getitem__(self, item):
                clock.advance(0.125)
                raise error
        with self.assertRaises(MemoryError) as caught:
            self.client.append_file(self.root, "state", FailingBytes(b"abcd"))
        self.assertIs(error, caught.exception)
        self.assertEqual([(0, 100, 0, 125.0)], self.events)
        self.client._prepare_file.assert_not_called()
        self.client._append_payloads_impl.assert_not_called()

    def test_invalid_data_and_blocks_keep_value_errors_without_write_samples(self):
        for data in (None, b"", "text"):
            with self.subTest(data=type(data).__name__):
                with self.assertRaisesRegex(ValueError, "append_file requires nonempty bytes"):
                    self.client.append_file(self.root, "state", data)
        for blocks in ((), (b"",), ("text",), (b"abc",)):
            with self.subTest(blocks=blocks):
                with self.assertRaisesRegex(ValueError, "file blocks must be nonempty bytes within block_bytes"):
                    self.client._append_file_blocks(self.root, "state", blocks)
        self.assertEqual([], self.events)
        self.client._append_payloads_impl.assert_not_called()

    def test_pending_file_retry_retains_direct_blocks_single_report(self):
        self.client._pending = {"leaf-hash": ((b"ab", b"cd"), "unused")}
        self.client._retry_pending(self.leaf)
        self.assertEqual([(0, 0, 4, 1000.0)], self.events)
        self.client._append_payloads_impl.assert_called_once()

    def test_best_effort_metric_error_does_not_mask_prepare_error(self):
        error = ConnectionError("prepare failure")
        self.client._prepare_file.side_effect = error
        sink = Mock(side_effect=RuntimeError("metric sink unavailable"))
        self.client._report_client_operation = self.client._best_effort(sink)
        with self.assertRaises(ConnectionError) as caught:
            self.write(True)
        self.assertIs(error, caught.exception)
        sink.assert_called_once_with(0, 100, 0, 0.0)


class FilePlacementCleanupTest(unittest.TestCase):
    class Key:
        def __init__(self, root):
            self.root = root.root if isinstance(root, FilePlacementCleanupTest.Key) else root
            self.file_path = ""

        def hash(self):
            return self.root + ("/" + self.file_path if self.file_path else "")

    def setUp(self):
        # Only key construction/transport are boundaries; placement and deletion
        # bookkeeping below execute the production methods.
        self.actions = SimpleNamespace(DELETE_FILES=7, DELETE_GENERATION=3)
        self.core_patch = patch.object(module, "core", SimpleNamespace(
            _Action=self.actions, NaviSchedCacheKey=self.Key))
        self.core_patch.start()
        self.addCleanup(self.core_patch.stop)
        self.client = module.NaviSchedCacheClient.__new__(module.NaviSchedCacheClient)
        self.client._config = SimpleNamespace(max_nodes_per_key=2, timeout_ms=5000)
        self.client._random = random.Random(12)
        self.client._root_key = lambda key: key
        self.client._placement_nodes = {}
        self.client._file_bindings = {}
        self.client._root_groups = {}
        self.client._file_written = {}
        self.client._written_keys = {}
        self.client._written_bytes = 0
        self.client._positions = {}
        self.client._pending = {}
        self.client._report_client_keys = Mock()
        self.client._report_client_operation = Mock()
        self.nodes = [SimpleNamespace(host="node-"+str(i), port=1234, available_bytes=10-i)
                      for i in range(3)]
        self.client._nodes = Mock(return_value=self.nodes)
        self.client._root_request = lambda action, root: SimpleNamespace(
            action=action, key_hash=root.hash(), data=b"")
        self.client._request = lambda action, key_hash, generation: SimpleNamespace(
            action=action, key_hash=key_hash, generation=generation)
        self.client._call = Mock(side_effect=lambda nodes, requests, deadline: [
            SimpleNamespace(status=0, key_hash=request.key_hash) for request in requests])
        self.client._directory = Mock(side_effect=lambda root: {
            "generation": {path: None for path in self.client._root_groups.get(root.hash(), {})}
        } if self.client._root_groups.get(root.hash()) else {})

    def seed(self, name, paths=("first", "second")):
        root = self.Key(name)
        for path in paths:
            leaf = self.Key(root)
            leaf.file_path = path
            self.client._file_bindings[leaf.hash()] = (root, path, "generation")
            self.client._root_groups.setdefault(root.hash(), {})[path] = "generation"
            self.client._positions[leaf.hash()] = object()
            self.client._pending[leaf.hash()] = object()
            self.client._file_written[leaf.hash()] = (root.hash(), "generation", 2)
            selected = self.client._write_nodes(leaf.hash(), self.nodes)
            self.assertEqual(2, len(selected))
            self.assertIn(root.hash(), self.client._placement_nodes)
            self.assertNotIn(leaf.hash(), self.client._placement_nodes)
        self.client._written_keys[root.hash()] = ("generation", 2*len(paths))
        self.client._written_bytes += 2*len(paths)
        return root

    def test_full_root_delete_releases_placement_after_ack_and_preserves_another_root(self):
        first, other = self.seed("root-a"), self.seed("root-b")
        other_hint = set(self.client._placement_nodes[other.hash()])
        def acknowledge(nodes, requests, deadline):
            self.assertIn(first.hash(), self.client._placement_nodes)
            return [SimpleNamespace(status=0, key_hash=request.key_hash) for request in requests]
        self.client._call.side_effect = acknowledge
        self.assertEqual(2, self.client.delete_files(first))
        self.assertNotIn(first.hash(), self.client._placement_nodes)
        self.assertEqual({other.hash(): other_hint}, self.client._placement_nodes)
        self.assertIn(other.hash(), self.client._written_keys)
        self.assertEqual(4, self.client._written_bytes)

    def test_failed_root_delete_retains_hint_and_bindings_for_retry(self):
        first, other = self.seed("root-a"), self.seed("root-b")
        hints = {key: set(value) for key, value in self.client._placement_nodes.items()}
        bindings = dict(self.client._file_bindings)
        self.client._call.return_value = None
        self.client._call.side_effect = lambda nodes, requests, deadline: [None] * len(requests)
        with self.assertRaisesRegex(ConnectionError, "root file deletion incomplete"):
            self.client.delete_files(first)
        self.assertEqual(hints, self.client._placement_nodes)
        self.assertEqual(bindings, self.client._file_bindings)
        self.client._call.side_effect = lambda nodes, requests, deadline: [
            SimpleNamespace(status=0, key_hash=request.key_hash) for request in requests]
        self.assertEqual(2, self.client.delete_files(first))
        self.assertNotIn(first.hash(), self.client._placement_nodes)
        self.assertEqual(hints[other.hash()], self.client._placement_nodes[other.hash()])

    def test_partial_file_delete_preserves_root_hint_for_surviving_file(self):
        first, other = self.seed("root-a"), self.seed("root-b")
        hints = {key: set(value) for key, value in self.client._placement_nodes.items()}
        self.assertEqual(1, self.client.delete_files(first, ["first"]))
        self.assertEqual(hints, self.client._placement_nodes)
        self.assertIn("root-a/second", self.client._file_bindings)
        self.assertNotIn("root-a/first", self.client._file_bindings)
        self.assertIn("root-b/first", self.client._file_bindings)
        self.assertEqual(1, self.client.delete_files(first))
        self.assertNotIn(first.hash(), self.client._placement_nodes)
        self.assertEqual(hints[other.hash()], self.client._placement_nodes[other.hash()])

    def test_sequential_unique_roots_do_not_accumulate_root_hints(self):
        retained_counts = []
        for number in range(32):
            root = self.seed("completed-root-" + str(number), paths=("state",))
            self.assertEqual(1, self.client.delete_files(root))
            retained_counts.append(len(self.client._placement_nodes))
        self.assertEqual([0] * 32, retained_counts)
        self.assertEqual({}, self.client._written_keys)
        self.assertEqual(0, self.client._written_bytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
