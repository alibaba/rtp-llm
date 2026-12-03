"""File append semantics through independent native storage processes."""

import unittest
import os
import signal
import time
from navi_sched.cache import _navi_sched_cache_core as core

from navi_sched.cache import NaviSchedCacheClient
from test_python import NativeClusterTest, _key, _server_process
from unittest.mock import patch


class FileClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        NativeClusterTest.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        NativeClusterTest.tearDownClass.__func__(cls)

    def config(self):
        return NativeClusterTest.config(self)

    def test_incremental_files_keep_independent_chains_and_one_logical_key(self):
        root = _key("file-append")
        with NaviSchedCacheClient(self.config()) as client:
            self.assertEqual(6, client.append_file(root, "a/data", b"abcdef"))
            self.assertEqual(5, client.append_file(root, "b/data", b"12345"))
            self.assertEqual(7, client.append_file(root, "a/data", b"g"))
            self.assertEqual(b"abcdefg", client.get_file(root, "a/data"))
            self.assertEqual(b"12345", client.get_file(root, "b/data"))
            infos = {info.file_path: info for info in client.list_files(root)}
            self.assertEqual({"a/data", "b/data"}, set(infos))
            self.assertEqual(7, infos["a/data"].size_bytes)
            self.assertEqual(5, infos["b/data"].size_bytes)
            self.assertIsNone(client.head_file(root, "missing"))
            self.assertEqual({root.hash()}, set(client._written_keys))
            self.assertEqual(12, client._written_bytes)
        with NaviSchedCacheClient(self.config()) as cold:
            self.assertEqual(b"abcdefg", cold.get_file(root, "a/data"))
            self.assertEqual(b"12345", cold.get_file(root, "b/data"))
            self.assertIsNone(cold.get_file(root, "missing"))

    def test_delete_one_file_then_recreate_preserves_other_file(self):
        root = _key("file-recreate")
        with NaviSchedCacheClient(self.config()) as client:
            client.append_file(root, "a", b"first")
            client.append_file(root, "b", b"keep")
            original = client.head_file(root, "a").generation
            self.assertEqual(1, client.delete_files(root, ["a"]))
            self.assertIsNone(client.get_file(root, "a"))
            client.append_file(root, "a", b"new")
            client.append_file(root, "b", b"-tail")
            self.assertNotEqual(original, client.head_file(root, "a").generation)
            self.assertEqual(b"new", client.get_file(root, "a"))
            self.assertEqual(b"keep-tail", client.get_file(root, "b"))
            self.assertEqual(2, client.delete_files(root))
            self.assertEqual([], client.list_files(root))
            self.assertIsNone(client.get_file(root, "a"))

    def test_reader_refreshes_deleted_recreated_file_and_gets_entire_root(self):
        root = _key("file-stale-reader")
        with NaviSchedCacheClient(self.config()) as writer, NaviSchedCacheClient(self.config()) as reader:
            writer.append_file(root, "a", b"old")
            writer.append_file(root, "b", b"keep")
            self.assertEqual(b"old", reader.get_file(root, "a"))
            writer.delete_files(root, ["a"])
            writer.append_file(root, "a", b"new")
            self.assertEqual(b"new", reader.get_file(root, "a"))
            self.assertEqual({"a": b"new", "b": b"keep"}, reader.get_files(root))
            self.assertEqual({"a": b"new", "b": b"keep"}, writer.get_files(root))
            writer.delete_files(root)

    def test_stalled_nodes_and_missing_middle_preserve_verified_prefix(self):
        root = _key("file-stalled-replicas")
        config = self.config()
        config.timeout_ms = 1500
        with NaviSchedCacheClient(config) as writer:
            writer.append_file(root, "data", b"abcdefghi")
            leaf = writer._prepare_file(root, "data")
            nodes = writer._nodes()
            replies = writer._call(nodes, [writer._request(core._Action.LIST, leaf.hash()) for _ in nodes],
                                   time.monotonic() + 2)
            holders = {index: [node.port for node, reply in zip(nodes, replies)
                               if any(c.index == index for c in reply.chunks)] for index in (0, 1)}
            processes = {port: process for (_, port), (process, _) in zip(self.nodes, self.servers)}
            for ports, expected in ((holders[1][:1], b"abcdefghi"), (holders[1], b"abc"), (holders[0], None)):
                paused = [processes[port] for port in ports]
                try:
                    for process in paused:
                        os.kill(process.pid, signal.SIGSTOP)
                    with NaviSchedCacheClient(config) as reader:
                        self.assertEqual(expected, reader.get_file(root, "data"))
                        info = reader.head_file(root, "data")
                        if expected is None:
                            self.assertIsNone(info)
                        else:
                            self.assertEqual(len(expected), info.size_bytes)
                            self.assertEqual(len(expected) // 3, info.chunk_count)
                finally:
                    for process in paused:
                        os.kill(process.pid, signal.SIGCONT)
            self.assertEqual(b"abcdefghi", writer.get_file(root, "data"))

    def test_twenty_files_ten_nodes_root_delete_is_one_batch_per_node(self):
        extra, nodes = [], list(self.nodes)
        try:
            for _ in range(7):
                parent, child = self.context.Pipe()
                process = self.context.Process(target=_server_process, args=(child,))
                process.start()
                extra.append((process, parent))
                self.assertTrue(parent.poll(30))
                nodes.append(("127.0.0.1", parent.recv()))
            config = self.config()
            config.diagnostic_nodes = nodes
            root = _key("twenty-files-ten-nodes")
            with NaviSchedCacheClient(config) as client:
                for index in range(20):
                    client.append_file(root, f"file/{index}", b"payload")
                self.assertEqual(20, len(client.get_files(root)))
                deleted_requests = []
                original = client._call
                def observe(nodes, requests, deadline):
                    deleted_requests.extend(request for request in requests if request.action == core._Action.DELETE_FILES)
                    return original(nodes, requests, deadline)
                begin = time.monotonic()
                with patch.object(client, "_call", side_effect=observe):
                    self.assertEqual(20, client.delete_files(root))
                self.assertEqual(10, len(deleted_requests))
                self.assertEqual([], client.list_files(root))
                self.assertEqual({}, client.get_files(root))
                print({"root_delete_files": 20, "nodes": 10, "delete_rpcs": len(deleted_requests),
                       "delete_seconds": time.monotonic() - begin}, flush=True)
        finally:
            for process, pipe in extra:
                if process.is_alive():
                    pipe.send("stop")
                    process.join(15)
                if process.is_alive():
                    process.kill()
                    process.join()
                pipe.close()

    def test_flat_operations_and_root_file_validation(self):
        root = _key("file-validation")
        with NaviSchedCacheClient(self.config()) as client:
            client.append(root, b"flat")
            self.assertEqual(b"flat", client.get(root))
            client.delete(root)
            for path in ("", "/absolute", "a//b", "a/../b", "a/./b"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    client.append_file(root, path, b"x")
            leaf = type(root)(root)
            leaf.file_path = "file"
            with self.assertRaises(ValueError):
                client.list_files(leaf)


if __name__ == "__main__":
    unittest.main()
