"""Bounded cache pressure and expiration through real Navi server processes."""

import multiprocessing
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey


MIB = 1024 * 1024


def _server(pipe, budget, ttl):
    from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
    with patch("navi_sched.cache.server.container_memory_bytes", return_value=budget + 16 * MIB):
        server = NaviSchedCacheServer(NaviSchedCacheServerConfig(
            execution_reserve_bytes=16 * MIB, ttl_seconds=ttl))
    pipe.send(server.port)
    try:
        pipe.recv()
    finally:
        server.close()


def _key(value):
    key = NaviSchedCacheKey()
    key.tenant_id = "pressure"
    key.namespace_name = "video-generation"
    key.key = value
    return key


def _rss(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("VmRSS absent")


class PressureTest(unittest.TestCase):
    def start_server(self, budget=8 * MIB, ttl=300):
        parent, child = multiprocessing.get_context("spawn").Pipe()
        process = multiprocessing.get_context("spawn").Process(target=_server, args=(child, budget, ttl))
        process.start()

        def cleanup():
            if process.is_alive():
                parent.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            parent.close()
            child.close()

        self.addCleanup(cleanup)
        self.assertTrue(parent.poll(30), "server readiness deadline")
        port = parent.recv()
        config = NaviSchedCacheClientConfig(
            diagnostic_nodes=[("127.0.0.1", port)], replicas=1,
            block_bytes=MIB, timeout_ms=5000)
        return process, config

    def test_eviction_churn_never_returns_wrong_prefix_or_keeps_growing(self):
        process, config = self.start_server()
        samples = []
        hits = misses = 0
        with NaviSchedCacheClient(config) as writer:
            for cycle in range(16):
                expected = {}
                for item in range(32):
                    name = f"cycle-{cycle}-value-{item}"
                    payload = bytes([cycle, item]) * (MIB // 2)
                    writer.append(_key(name), payload)
                    expected[name] = payload
                # A fresh client cannot use writer-side positions as evidence.
                with NaviSchedCacheClient(config) as reader:
                    for name, payload in expected.items():
                        actual = reader.get(_key(name))
                        if actual is None:
                            misses += 1
                        else:
                            hits += 1
                            self.assertGreater(len(actual), 0)
                            self.assertTrue(payload.startswith(actual), name)
                    newest = f"cycle-{cycle}-value-31"
                    self.assertEqual(expected[newest], reader.get(_key(newest)))
                self.assertTrue(process.is_alive())
                samples.append(_rss(process.pid))
        self.assertGreater(hits, 0)
        self.assertGreater(misses, 0, "512 MiB must cause eviction in an 8 MiB cache")
        # Warm allocator/native runtime overhead is not cache payload capacity.
        # Detect unbounded retention over churn; this is not a cgroup RSS proof.
        self.assertLessEqual(max(samples[-8:]) - min(samples[-8:]), 16 * MIB, samples)
        print({"pressure_bytes_written": 512 * MIB, "cache_budget": 8 * MIB,
               "server_rss_samples": samples, "hits": hits, "misses": misses}, flush=True)

    def test_ttl_expiration_and_new_generation(self):
        _, config = self.start_server(ttl=1)
        key = _key("ttl")
        with NaviSchedCacheClient(config) as writer, NaviSchedCacheClient(config) as reader:
            writer.append(key, b"expired-generation")
            self.assertEqual(b"expired-generation", reader.get(key))
            deadline = time.monotonic() + 5
            while reader.get(key) is not None:
                self.assertLess(time.monotonic(), deadline, "TTL did not expire")
                time.sleep(0.05)
            reader.append(key, b"fresh-generation")
            self.assertEqual(b"fresh-generation", reader.get(key))
            reader.delete(key)
            self.assertIsNone(reader.get(key))

    def test_rejected_large_write_does_not_break_small_writes(self):
        process, config = self.start_server(budget=MIB)
        with NaviSchedCacheClient(config) as writer:
            with self.assertRaises(ConnectionError):
                writer.append(_key("too-large"), b"x" * MIB)
        with NaviSchedCacheClient(config) as reader:
            self.assertIsNone(reader.get(_key("too-large")))
            self.assertEqual(5, reader.append(_key("small"), b"small"))
            self.assertEqual(b"small", reader.get(_key("small")))
            reader.delete(_key("small"))
            self.assertIsNone(reader.get(_key("small")))
        self.assertTrue(process.is_alive())


if __name__ == "__main__":
    unittest.main(verbosity=2)
