"""Run against the built native extension in an isolated development environment."""

import multiprocessing
import os
import signal
from pathlib import Path
import tempfile
import time
import struct
import json
import random
import unittest
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
from navi_sched.cache.memory import container_memory_bytes
from navi_sched.cache import _navi_sched_cache_core as core


def _server_process(pipe, config=None):
    from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
    # The build container is unlimited. This fixture represents a bounded test
    # container; it is deliberately not a production memory override option.
    with patch("navi_sched.cache.server.container_memory_bytes", return_value=64 * 1024 * 1024):
        server = NaviSchedCacheServer(config or NaviSchedCacheServerConfig(
            execution_reserve_bytes=16 * 1024 * 1024))
    pipe.send(server.port)
    try:
        pipe.recv()
    finally:
        server.close()


def _writer_process(config, pipe):
    with NaviSchedCacheClient(config) as client:
        key = _key()
        client.append(key, b"abcdefg")
        client.append(key, b"hijklmn")
        pipe.send("written")
        pipe.recv()


def _quota_then_crash_writer(config, pipe):
    with NaviSchedCacheClient(config) as client:
        key = _key()
        key.key = "failed-session-quota"
        client.append(key, b"committed-prefix")
        pipe.send("committed")
        pipe.recv()
        original = client._call
        def stop_after_quota(nodes, requests, deadline):
            replies = original(nodes, requests, deadline)
            if requests and all(r.action == core._Action.RESERVE for r in requests):
                assert all(r is not None and r.status == 0 for r in replies)
                pipe.send("reserved")
                pipe.recv()  # SIGKILL before sending any chunk payload.
            return replies
        with patch.object(client, "_call", side_effect=stop_after_quota):
            client.append(key, b"x" * (3 * 1024 * 1024))


def _generation_step(state):
    step, rng, latent = state
    rng = (6364136223846793005 * rng + 1) & ((1 << 64) - 1)
    noise = (rng >> 32) / (1 << 32)
    return step + 1, rng, [value * 0.875 + noise + i * 0.001 for i, value in enumerate(latent)]


def _generation_writer(config, pipe):
    key = _key()
    key.key = "generation-state"
    state = (0, 42, [0.0] * 16)
    with NaviSchedCacheClient(config) as client:
        for _ in range(8):
            state = _generation_step(state)
            payload = struct.pack(">QQ16d", state[0], state[1], *state[2])
            client.append(key, struct.pack(">I", len(payload)) + payload)
        pipe.send("checkpointed")
        pipe.recv()


def _key(tenant="tenant"):
    key = NaviSchedCacheKey()
    key.tenant_id = tenant
    key.namespace_name = "video-generation"
    key.key = "request-1"
    key.attributes = {"model": "fixture-v1"}
    return key


def _stress_writer(config, worker, pipe):
    try:
        with NaviSchedCacheClient(config) as client:
            for item in range(8):
                key = _key()
                key.key = f"stress-{worker}-{item}"
                expected = b""
                for step in range(8):
                    payload = bytes([worker, item, step]) * 32
                    expected += payload
                    client.append(key, payload)
                assert client.get(key) == expected
                client.delete(key)
                assert client.get(key) is None
        pipe.send("ok")
    except BaseException as error:
        pipe.send(repr(error))
        raise


def _racing_writer(config, name, payload, pipe):
    key = _key()
    key.key = name
    with NaviSchedCacheClient(config) as client:
        assert client.get(key) == b"root"
        pipe.send("ready")
        pipe.recv()
        try:
            client.append(key, payload)
            pipe.send("written")
        except ConnectionError:
            pipe.send("rejected")


class MemorySpecTest(unittest.TestCase):
    def test_server_has_no_publication_api_or_credentials(self):
        from navi_sched.cache.config import NaviSchedCacheServerConfig
        self.assertFalse(hasattr(core._Runtime, "publish"))
        for name in ("vip_token_env", "advertised_host", "diagnostic_no_publish"):
            self.assertNotIn(name, NaviSchedCacheServerConfig.__dataclass_fields__)

    def test_server_starts_and_closes_without_registry_credentials(self):
        from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
        runtime = Mock()
        with patch.dict(os.environ, {}, clear=True), \
                patch("navi_sched.cache.server.core._Runtime", return_value=runtime), \
                patch("navi_sched.cache.server.container_memory_bytes", return_value=64 * 1024 * 1024):
            server = NaviSchedCacheServer(NaviSchedCacheServerConfig(execution_reserve_bytes=16 * 1024 * 1024))
            runtime.start.assert_called_once()
            server.close()
            server.close()
            runtime.close.assert_called_once_with()

    def test_write_pool_selects_largest_capacities_before_previous_placements(self):
        client = NaviSchedCacheClient.__new__(NaviSchedCacheClient)
        client._config = SimpleNamespace(max_nodes_per_key=3)
        client._random = random.Random(19)
        client._file_bindings = {}
        client._placement_nodes = {"key": {("host", 1), ("host", 2), ("host", 3)}}
        nodes = [SimpleNamespace(host="host", port=index, available_bytes=capacity)
                 for index, capacity in enumerate([-1, 996, 997, 998, 999, 1000])]
        self.assertEqual({3, 4, 5}, {n.port for n in client._write_nodes("key", nodes)})
        nodes[1].available_bytes = 1001
        self.assertEqual({1, 4, 5}, {n.port for n in client._write_nodes("key", nodes)})
        client._config.max_nodes_per_key = 0
        self.assertEqual(nodes, client._write_nodes("key", nodes))

    def test_server_configuration_is_frozen(self):
        from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
        config = NaviSchedCacheServerConfig(execution_reserve_bytes=16 * 1024 * 1024)
        with patch("navi_sched.cache.server.container_memory_bytes", return_value=64 * 1024 * 1024):
            server = NaviSchedCacheServer(config)
        try:
            config.vip_domain = "changed-after-start"
            self.assertEqual("", server._config.vip_domain)
        finally:
            server.close()

    def test_randomized_prefix_fault_matrix(self):
        rng = random.Random(38175)
        key = _key()
        for trial in range(200):
            candidates = []
            expected = b""
            last = core._prefix_root(key.hash(), "generation")
            offset = 0
            first_bad = rng.randrange(21)
            for index in range(20):
                data = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 64)))
                chunk = core._Chunk()
                chunk.key_hash, chunk.generation, chunk.attempt_id = key.hash(), "generation", "writer"
                chunk.index, chunk.offset, chunk.length = index, offset, len(data)
                chunk.previous_hash, chunk.content_hash = last, core._sha256(data)
                chunk.chain_hash = chunk.calculate_hash()
                last, offset = chunk.chain_hash, offset + len(data)
                if index < first_bad:
                    expected += data
                if index == first_bad and trial % 2:
                    continue
                record = core._ChunkData()
                record.chunk = chunk
                record.data = bytes([data[0] ^ 1]) + data[1:] if index == first_bad else data
                candidates.extend([record, record])
            rng.shuffle(candidates)
            self.assertEqual(expected, core._assemble_prefix(key, candidates).data, trial)
    def test_container_memory_reuses_autil(self):
        with patch.object(core, "_container_memory_bytes", return_value=96 * 1024 ** 3) as read:
            self.assertEqual(96 * 1024 ** 3, container_memory_bytes())
            read.assert_called_once_with()
        expected = next(int(line.split()[1]) * 1024 for line in
                        Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:"))
        self.assertEqual(expected, core._container_memory_bytes())

    def test_only_client_subscribes_to_cache_peers(self):
        from navi_sched.cache.config import NaviSchedCacheServerConfig, runtime_config
        server = NaviSchedCacheServerConfig(vip_domain="fixture")
        config = json.loads(runtime_config(server, server=True, container_bytes=1024 * 1024 * 1024))
        self.assertNotIn("vip", config["resource_config"][0]["config"]["init_config"]["subscribe_config"])
        self.assertEqual(["navi_sched.cache.store_r"], config["biz_config"]["fixture"]["resource_list"])
        client = NaviSchedCacheClientConfig(vip_domain="fixture", jmenv_domain="fixture-env")
        config = json.loads(runtime_config(client))
        self.assertEqual(["fixture"], config["resource_config"][0]["config"]["init_config"]["subscribe_config"]["vip"]["services"])

    def test_missing_memory_spec_and_execution_reserve_fail_closed(self):
        from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
        for size in (0, -1):
            with patch.object(core, "_container_memory_bytes", return_value=size):
                with self.assertRaisesRegex(RuntimeError, "specification is unavailable"):
                    container_memory_bytes()
        reserve = 5 * 1024 ** 3
        for size in (reserve - 1, reserve):
            with patch.object(core, "_container_memory_bytes", return_value=size):
                with self.assertRaisesRegex(ValueError, "smaller than execution reserve"):
                    NaviSchedCacheServer(NaviSchedCacheServerConfig(
                        execution_reserve_bytes=reserve))

    def test_structured_key_snapshot(self):
        first = _key()
        snapshot = NaviSchedCacheKey(first)
        original = snapshot.hash()
        first.tenant_id = "other"
        self.assertEqual(original, snapshot.hash())
        self.assertNotEqual(first.hash(), snapshot.hash())
        vector = NaviSchedCacheKey()
        vector.tenant_id, vector.namespace_name, vector.key = "t", "n", "k"
        self.assertEqual("d083dd187ccfac72d369bb5922c2ceeaa78fca0b48632e9df0a2834abd25932d", vector.hash())


class NativeClusterTest(unittest.TestCase):
    def test_metric_report_failure_preserves_successful_append_read_and_delete(self):
        key = _key("metric-failure")
        def fail(*args):
            raise RuntimeError("metric sink failure")
        with NaviSchedCacheClient(self.config()) as client:
            client._report_client_operation = client._best_effort(fail)
            client._report_client_keys = client._best_effort(fail)
            client._report_client_read_success = client._best_effort(fail)
            self.assertEqual(3, client.append(key, b"abc"))
            self.assertEqual(b"abc", client.get(key))
            client.delete(key)
            self.assertIsNone(client.get(key))

    def test_append_position_lookup_does_not_report_a_successful_user_read(self):
        key = _key("append-position-metrics")
        with NaviSchedCacheClient(self.config()) as first:
            first.append(key, b"abc")
        with NaviSchedCacheClient(self.config()) as second:
            reports = []
            second._report_client_read_success = lambda *values: reports.append(values)
            second.append(key, b"def")
            self.assertEqual([], reports)
            self.assertEqual(b"abcdef", second.get(key))
            self.assertEqual([(2, 6)], reports)
            second.delete(key)

    def test_every_successful_read_reports_verified_chunk_count_and_bytes(self):
        key = _key("recovery-metrics")
        with NaviSchedCacheClient(self.config()) as writer:
            writer.append(key, b"abc")
            writer.append(key, b"de")
            with NaviSchedCacheClient(self.config()) as reader:
                restored = []
                reader._report_client_read_success = lambda *args: restored.append(args)
                self.assertEqual(b"abcde", reader.get(key))
                self.assertEqual([(2, 5)], restored)
                self.assertEqual(b"abcde", reader.get(key))
                self.assertEqual([(2, 5), (2, 5)], restored)
                self.assertIsNone(reader.get(_key("recovery-missing")))
                self.assertEqual([(2, 5), (2, 5)], restored)
                reader.delete(key)

    def test_logical_metrics_count_append_once_and_keep_key_size_through_retries_and_delete(self):
        operations, keys = [], []
        key = _key("logical-metrics")
        with NaviSchedCacheClient(self.config()) as client:
            client._report_client_operation = lambda *args: operations.append(args)
            client._report_client_keys = lambda *args: keys.append(args)
            self.assertEqual(3, client.append(key, b"abc"))
            self.assertEqual((1, 3, 3, True), keys[-1])
            self.assertEqual(5, client.append(key, b"de"))
            self.assertEqual((1, 5, 5, False), keys[-1])
            self.assertEqual([(0, 0, 3), (0, 0, 2)], [args[:3] for args in operations])
            self.assertEqual(b"abcde", client.get(key))
            self.assertEqual((2, 0, 5), operations[-1][:3])
            with patch.object(client, "_reserve_and_write", side_effect=ConnectionError("lost ack")):
                with self.assertRaises(ConnectionError):
                    client.append(key, b"f")
            self.assertEqual((0, 100, 0), operations[-1][:3])
            self.assertEqual((1, 5, 5, False), keys[-1])
            self.assertEqual(6, client.append(key, b"f"))
            self.assertEqual((1, 6, 6, False), keys[-1])
            client.delete(key)
            self.assertEqual((0, 0, 0, False), keys[-1])
            self.assertEqual((3, 0, 0), operations[-1][:3])
            client.delete(key)
            self.assertEqual((3, 1, 0), operations[-1][:3])
            self.assertIsNone(client.get(key))
            self.assertEqual((2, 1, 0), operations[-1][:3])
            self.assertTrue(all(args[3] >= 0 for args in operations))

    def test_cold_delete_does_not_fetch_payload_or_delete_another_tenant(self):
        config = self.config()
        key, other = _key("cold-delete"), _key("other-tenant")
        with NaviSchedCacheClient(config) as writer:
            writer.append(key, b"target payload")
            writer.append(other, b"preserved payload")
        with NaviSchedCacheClient(config) as cleanup:
            delegate, actions = cleanup._runtime, []

            def record(nodes, requests, timeout):
                actions.extend(request.action for request in requests)
                return delegate.call(nodes, requests, timeout)

            cleanup._runtime = SimpleNamespace(nodes=delegate.nodes, call=record, close=delegate.close)
            cleanup.delete(key)
            self.assertNotIn(core._Action.GET, actions, "cold delete fetched block payloads")
        with NaviSchedCacheClient(config) as reader:
            self.assertIsNone(reader.get(key))
            self.assertEqual(b"preserved payload", reader.get(other))
            reader.delete(other)

    def test_cold_delete_removes_tail_when_first_chunk_is_missing(self):
        config = self.config()
        config.replicas = 1
        key = _key("cold-delete-missing-root")
        with NaviSchedCacheClient(config) as writer:
            writer.append(key, b"abcdefghijklmnopqr")
            nodes = writer._nodes()
            requests = [writer._request(core._Action.LIST, key.hash()) for _ in nodes]
            listings = writer._runtime.call(nodes, requests, 3000)
            first = [(node, chunk) for node, reply in zip(nodes, listings)
                     for chunk in reply.chunks if chunk.index == 0]
            self.assertEqual(1, len(first))
            node, chunk = first[0]
            request = writer._request(core._Action.DELETE_GENERATION, key.hash(), chunk.generation)
            self.assertEqual(0, writer._runtime.call([node], [request], 3000)[0].status)
        with NaviSchedCacheClient(config) as cleanup:
            self.assertIsNone(cleanup.get(key))
            cleanup.delete(key)
            nodes = cleanup._nodes()
            requests = [cleanup._request(core._Action.LIST, key.hash()) for _ in nodes]
            replies = cleanup._runtime.call(nodes, requests, 3000)
            self.assertTrue(all(reply is not None and reply.status == 0 for reply in replies))
            self.assertEqual(0, sum(len(reply.chunks) for reply in replies),
                             "cold delete retained orphaned tail chunks")

    def test_metadata_timeout_does_not_skip_nodes_after_fanout_boundary(self):
        config = self.config()
        config.max_fanout = 1
        config.timeout_ms = 1800
        key = _key("metadata-fanout")
        payload = b"healthy replicas beyond the stalled metadata batch"
        with NaviSchedCacheClient(config) as client:
            client.append(key, payload)
            self.assertEqual(payload, client.get(key))
            nodes = client._nodes()
            paused_port = nodes[0].port
            process = next(process for (_, port), (process, _) in zip(self.nodes, self.servers)
                           if port == paused_port)
            delegate = client._runtime
            queried = set()

            class ObservedRuntime:
                def nodes(self, biz):
                    return delegate.nodes(biz)

                def call(self, targets, requests, timeout):
                    queried.update(node.port for node, request in zip(targets, requests)
                                   if request.action == core._Action.LIST)
                    return delegate.call(targets, requests, timeout)

                def close(self):
                    delegate.close()

            client._runtime = ObservedRuntime()
            os.kill(process.pid, signal.SIGSTOP)
            try:
                self.assertEqual(payload, client.get(key))
                self.assertEqual({node.port for node in nodes}, queried)
            finally:
                os.kill(process.pid, signal.SIGCONT)
                client._runtime = delegate
            client.delete(key)

    def test_timed_out_call_discards_late_reply_without_aborting_shared_graph(self):
        config = self.config()
        process = self.servers[0][0]
        with NaviSchedCacheClient(config) as client:
            client.get(_key("initialize-graphs"))
            nodes = client._nodes()
            paused = next(node for node in nodes if node.port == self.nodes[0][1])
            healthy = next(node for node in nodes if node.port != paused.port)
            before = client._runtime.connection_stats()
            old_key, new_key = _key("old-call"), _key("new-call")
            old, fresh, errors = [], [], []
            def query(node, key, timeout, destination):
                try:
                    request = client._request(core._Action.LIST, key.hash())
                    destination.extend(client._runtime.call([node], [request], timeout))
                except BaseException as error:
                    errors.append(error)
            os.kill(process.pid, signal.SIGSTOP)
            try:
                first = threading.Thread(target=query, args=(paused, old_key, 80, old))
                first.start()
                other = []
                query(healthy, new_key, 2000, other)
                first.join(3)
                self.assertFalse(first.is_alive())
                self.assertEqual([None], old)
                self.assertEqual(new_key.hash(), other[0].key_hash)
                second = threading.Thread(target=query, args=(paused, new_key, 2000, fresh))
                second.start()
                time.sleep(0.02)
            finally:
                os.kill(process.pid, signal.SIGCONT)
            second.join(3)
            self.assertFalse(second.is_alive())
            self.assertFalse(errors, repr(errors))
            self.assertEqual(new_key.hash(), fresh[0].key_hash)
            self.assertEqual(before, client._runtime.connection_stats())

    def test_shared_client_concurrent_loads_keep_each_closure_and_prefix_isolated(self):
        config = self.config()
        config.block_bytes = 1024
        with NaviSchedCacheClient(config) as client:
            values = []
            for index in range(5):
                key = _key()
                key.key = f"concurrent-load-{index}"
                payload = bytes([index + 1]) * (8192 + index * 1024)
                client.append(key, payload)
                values.append((key, payload))
            failures = []
            barrier = threading.Barrier(9)
            def load(worker):
                try:
                    barrier.wait(timeout=10)
                    for iteration in range(8):
                        # Several callers concurrently load key 0; others use
                        # different keys with overlapping chunk indices.
                        key, expected = values[0 if iteration % 2 == 0 else (worker % 4 + 1)]
                        self.assertEqual(expected, client.get(key))
                except BaseException as error:
                    failures.append(error)
            workers = [threading.Thread(target=load, args=(index,)) for index in range(8)]
            for worker in workers:
                worker.start()
            barrier.wait(timeout=10)
            for worker in workers:
                worker.join(30)
                self.assertFalse(worker.is_alive(), "concurrent load did not finish")
            self.assertFalse(failures, repr(failures))
            for key, _ in values:
                client.delete(key)

    def test_healthy_read_fetches_exactly_one_replica_per_chunk(self):
        config = self.config()
        config.block_bytes = 1024
        key = _key()
        key.key = "one-replica-per-chunk"
        payload = bytes(range(256)) * 96
        with NaviSchedCacheClient(config) as client:
            client.append(key, payload)
            observed, metadata = [], []
            original = client._call
            def record(nodes, requests, deadline):
                replies = original(nodes, requests, deadline)
                for node, request, reply in zip(nodes, requests, replies):
                    if request.action == core._Action.GET:
                        observed.append((node.port, request.record_id, request.chunk.length))
                    elif request.action == core._Action.LIST:
                        metadata.append(node.port)
                        # Duplicate catalog entries must not cause duplicate GETs.
                        reply.chunks = list(reply.chunks) * 2
                return replies
            with patch.object(client, "_call", side_effect=record):
                self.assertEqual(payload, client.get(key))
            self.assertEqual(24, len(observed))
            self.assertEqual(24, len({identity for _, identity, _ in observed}))
            self.assertEqual(len(payload), sum(size for _, _, size in observed))
            self.assertEqual(3, len({port for port, _, _ in observed}))
            self.assertEqual({port for _, port in self.nodes}, set(metadata))
            client.delete(key)

    def test_failed_or_corrupt_replica_retries_next_without_rereading_healthy_chunks(self):
        config = self.config()
        config.timeout_ms = 1200
        for failure in ["missing", "timeout", "payload", "header", "key", "all"]:
            with self.subTest(failure=failure), NaviSchedCacheClient(config) as client:
                key = _key()
                key.key = "retry-replica-" + failure
                client.append(key, b"abcdefghi")
                attempts, rounds, deadlines = {}, [], []
                original = client._call
                def fail_first(nodes, requests, deadline):
                    replies = original(nodes, requests, deadline)
                    fetched = [request for request in requests if request.action == core._Action.GET]
                    if fetched:
                        rounds.append([request.chunk.index for request in fetched])
                        deadlines.append(deadline)
                    for index, (node, request, reply) in enumerate(zip(nodes, requests, replies)):
                        if request.action != core._Action.GET:
                            continue
                        peers = attempts.setdefault(request.chunk.index, [])
                        peers.append(node.port)
                        if request.chunk.index != 1 or (len(peers) > 1 and failure != "all"):
                            continue
                        if failure == "timeout":
                            # Consume this attempt's budget. The alternative must
                            # still fit in the original overall get deadline.
                            time.sleep(max(0, deadline - time.monotonic()) + 0.005)
                            replies[index] = None
                        elif failure == "missing":
                            reply.status = 1
                        elif failure in ("payload", "all"):
                            reply.data = b"bad"
                        elif failure == "header":
                            chunk = reply.chunk
                            chunk.previous_hash = "0" * 64
                            reply.chunk = chunk
                        else:
                            reply.key_hash = "0" * 64
                    return replies
                start = time.monotonic()
                with patch.object(client, "_call", side_effect=fail_first):
                    self.assertEqual(b"abc" if failure == "all" else b"abcdefghi", client.get(key))
                self.assertLess(time.monotonic() - start, 1.5)
                self.assertEqual(2, len(rounds))
                self.assertEqual([1], rounds[1])
                self.assertEqual(1, len(attempts[0]))
                self.assertEqual(1, len(attempts[2]))
                self.assertEqual(2, len(set(attempts[1])))
                self.assertLess(deadlines[0], deadlines[1])
                client.delete(key)

    def test_failed_session_releases_unfinished_quota_but_keeps_committed_prefix(self):
        config = NaviSchedCacheClientConfig(diagnostic_nodes=self.nodes, replicas=1,
            block_bytes=1024 * 1024, timeout_ms=5000)
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_quota_then_crash_writer, args=(config, child))
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(30))
            self.assertEqual("committed", parent.recv())
            with NaviSchedCacheClient(config) as observer:
                key = _key()
                key.key = "failed-session-quota"
                self.assertEqual(b"committed-prefix", observer.get(key))
                before = sum(n.available_bytes for n in observer._nodes())
                parent.send("reserve")
                self.assertTrue(parent.poll(10))
                self.assertEqual("reserved", parent.recv())
                deadline = time.monotonic() + 5
                while before - sum(n.available_bytes for n in observer._nodes()) < 3 * 1024 * 1024:
                    self.assertLess(time.monotonic(), deadline, "quota capacity push missing")
                    time.sleep(0.01)
                process.kill()
                process.join(10)
                self.assertEqual(-9, process.exitcode)
                deadline = time.monotonic() + 5  # Must not wait for the 30s lease expiry.
                while sum(n.available_bytes for n in observer._nodes()) < before:
                    self.assertLess(time.monotonic(), deadline, "failed session retained unfinished quota")
                    time.sleep(0.01)
                self.assertEqual(b"committed-prefix", observer.get(key))
                observer.delete(key)
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)
            parent.close()

    def test_entire_append_reserves_before_data_and_spills_past_preferred_pool(self):
        from navi_sched.cache.config import NaviSchedCacheServerConfig
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_server_process, args=(child,
            NaviSchedCacheServerConfig(execution_reserve_bytes=64 * 1024 * 1024 - 16384)))
        process.start()
        try:
            self.assertTrue(parent.poll(30))
            port = parent.recv()
            config = self.config()
            config.diagnostic_nodes = self.nodes + [("127.0.0.1", port)]
            config.replicas, config.max_nodes_per_key, config.block_bytes = 1, 1, 8000
            with NaviSchedCacheClient(config) as client:
                limited = next(node for node in client._nodes() if node.port == port)
                actions, writes = [], set()
                original = client._call
                def observe(nodes, requests, deadline):
                    for node, request in zip(nodes, requests):
                        if request.action in (core._Action.RESERVE, core._Action.PUT):
                            actions.append(request.action)
                        if request.action == core._Action.PUT:
                            writes.add(node.port)
                    return original(nodes, requests, deadline)
                key = _key()
                key.key = "reserve-entire-append"
                payload = b"a" * 8000 + b"b" * 8000
                with patch.object(client, "_write_nodes", return_value=[limited]), \
                        patch.object(client, "_call", side_effect=observe):
                    self.assertEqual(len(payload), client.append(key, payload))
                first_write = actions.index(core._Action.PUT)
                self.assertNotIn(core._Action.RESERVE, actions[first_write:])
                self.assertIn(port, writes)
                self.assertGreater(len(writes), 1, "pinned quota must force overflow to another server")
                self.assertEqual(payload, client.get(key))
                client.delete(key)
        finally:
            if process.is_alive():
                parent.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            parent.close()

    def test_connection_reopens_after_restart_without_business_queries(self):
        from navi_sched.cache.config import NaviSchedCacheServerConfig
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_server_process, args=(child,))
        process.start()
        try:
            self.assertTrue(parent.poll(30))
            port = parent.recv()
            config = NaviSchedCacheClientConfig(diagnostic_nodes=[("127.0.0.1", port)],
                                                replicas=1, timeout_ms=5000, block_bytes=1048576)
            with NaviSchedCacheClient(config) as client:
                key = _key()
                key.key = "persistent-connection-restart"
                client.append(key, b"old")
                before = client._runtime.connection_stats()
                self.assertEqual(1, len(before))
                process.kill()
                process.join(10)
                parent.close()
                parent, child = self.context.Pipe()
                process = self.context.Process(target=_server_process, args=(child, NaviSchedCacheServerConfig(
                    port=port, execution_reserve_bytes=16 * 1024 * 1024)))
                process.start()
                self.assertTrue(parent.poll(30))
                self.assertEqual(port, parent.recv())
                deadline = time.monotonic() + 15
                with patch.object(client, "_call", side_effect=AssertionError("business query triggered reconnect")):
                    while True:
                        current = client._runtime.connection_stats()
                        nodes = client._nodes()
                        if (current and max(current.values()) > max(before.values())
                                and nodes and nodes[0].available_bytes >= 0):
                            break
                        self.assertLess(time.monotonic(), deadline, "channel did not reconnect itself")
                        time.sleep(0.01)
                self.assertIsNone(client.get(key))
                client.append(key, b"new")
                self.assertEqual(b"new", client.get(key))
        finally:
            if process.is_alive():
                parent.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            parent.close()

    def test_capacity_is_pushed_without_business_queries_and_graph_is_reused(self):
        config = NaviSchedCacheClientConfig(diagnostic_nodes=self.nodes, block_bytes=1024 * 1024,
                                            replicas=1, timeout_ms=5000)
        with NaviSchedCacheClient(config) as observer, NaviSchedCacheClient(config) as writer:
            deadline = time.monotonic() + 10
            with patch.object(observer, "_call", side_effect=AssertionError("observer queried business data")):
                while True:
                    nodes = observer._nodes()
                    before = {(n.host, n.port): n.available_bytes for n in nodes}
                    if all(value >= 0 for value in before.values()):
                        break
                    self.assertLess(time.monotonic(), deadline, "initial capacity push missing")
                    time.sleep(0.01)
                starts = observer._runtime.connection_stats()
                self.assertEqual(3, len(starts))
                key = _key()
                key.key = "capacity-push"
                writer.append(key, b"x" * (3 * 1024 * 1024))
                while True:
                    after = {(n.host, n.port): n.available_bytes for n in observer._nodes()}
                    if sum(before.values()) - sum(after.values()) >= 2 * 1024 * 1024:
                        break
                    self.assertLess(time.monotonic(), deadline, "capacity change was not pushed")
                    time.sleep(0.01)
                self.assertEqual(starts, observer._runtime.connection_stats())
                writer.delete(key)

    def test_soft_node_limit_falls_back_after_quota_rejection(self):
        from navi_sched.cache.config import NaviSchedCacheServerConfig
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_server_process, args=(child, NaviSchedCacheServerConfig(
            execution_reserve_bytes=64 * 1024 * 1024 - 1024)))
        process.start()
        try:
            self.assertTrue(parent.poll(30))
            limited_port = parent.recv()
            nodes = list(self.nodes) + [("127.0.0.1", limited_port)]
            config = NaviSchedCacheClientConfig(diagnostic_nodes=nodes, block_bytes=4096,
                                                replicas=1, max_nodes_per_key=1, timeout_ms=5000)
            with NaviSchedCacheClient(config) as writer:
                limited = next(n for n in writer._nodes() if n.port == limited_port)
                original = writer._call
                reservations = []
                writes = []

                def observe(targets, requests, deadline):
                    for node, request in zip(targets, requests):
                        if request.action == core._Action.RESERVE:
                            reservations.append(node.port)
                        if request.action == core._Action.PUT:
                            writes.append(node.port)
                    return original(targets, requests, deadline)

                key = _key()
                key.key = "quota-overflow"
                payload = b"q" * 8192
                with patch.object(writer, "_write_nodes", return_value=[limited]), \
                        patch.object(writer, "_call", side_effect=observe):
                    self.assertEqual(len(payload), writer.append(key, payload))
                self.assertIn(limited_port, reservations)
                self.assertNotIn(limited_port, writes, "no data may be sent after quota rejection")
                self.assertTrue(writes)
                self.assertTrue(set(writes) <= set(reservations))
                self.assertEqual(payload, writer.get(key))
                writer.delete(key)
        finally:
            if process.is_alive():
                parent.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            parent.close()

    def test_key_node_limit_keeps_global_metadata_discovery(self):
        extra = []
        nodes = list(self.nodes)
        try:
            for _ in range(2):
                parent, child = self.context.Pipe()
                process = self.context.Process(target=_server_process, args=(child,))
                process.start()
                extra.append((process, parent))
                self.assertTrue(parent.poll(30))
                nodes.append(("127.0.0.1", parent.recv()))
            config = NaviSchedCacheClientConfig(diagnostic_nodes=nodes, block_bytes=1024,
                replicas=2, timeout_ms=5000, max_nodes_per_key=3)
            key = _key()
            key.key = "five-nodes-three-writers"
            with NaviSchedCacheClient(config) as writer:
                deadline = time.monotonic() + 10
                while True:
                    all_nodes = writer._nodes()
                    if (len(writer._runtime.connection_stats()) == 5
                            and all(n.available_bytes >= 0 for n in all_nodes)):
                        break
                    self.assertLess(time.monotonic(), deadline, "not connected to all five servers")
                    time.sleep(0.01)
                payload = bytes(range(256)) * 32
                writer.append(key, payload)
                all_nodes = writer._nodes()
                self.assertEqual(5, len(all_nodes))
                pool = writer._write_nodes(key.hash(), all_nodes)
                self.assertEqual([(n.host, n.port) for n in pool],
                    [(n.host, n.port) for n in writer._write_nodes(key.hash(), list(reversed(all_nodes)))])
                requests = [writer._request(core._Action.LIST, key.hash()) for _ in all_nodes]
                replies = writer._runtime.call(all_nodes, requests, 5000)
                counts = [len(reply.chunks) for reply in replies]
                self.assertEqual(3, sum(count > 0 for count in counts))
                self.assertEqual(16, sum(counts))
            with NaviSchedCacheClient(config) as reader:
                observed = []
                original = reader._call

                def record_nodes(targets, requests, deadline):
                    if requests and all(r.action == core._Action.LIST for r in requests):
                        observed.append(len(targets))
                    return original(targets, requests, deadline)

                with patch.object(reader, "_call", side_effect=record_nodes):
                    self.assertEqual(payload, reader.get(key))
                self.assertEqual([5], observed)
                reader.delete(key)
            with self.assertRaises(ValueError):
                NaviSchedCacheClientConfig(replicas=2, max_nodes_per_key=1,
                                           diagnostic_nodes=nodes).validate()
        finally:
            for process, pipe in extra:
                if process.is_alive():
                    pipe.send("stop")
                    process.join(15)
                if process.is_alive():
                    process.kill()
                    process.join()
                pipe.close()

    def test_pending_retry_uses_current_node_view(self):
        config = self.config()
        config.replicas = 1
        key = _key()
        key.key = "pending-topology"
        with NaviSchedCacheClient(config) as client:
            delegate = client._runtime
            class DepartedNode:
                blocked_port = None
                def nodes(self, biz):
                    return [n for n in delegate.nodes(biz) if n.port != self.blocked_port]
                def close(self):
                    delegate.close()
                def call(self, nodes, requests, timeout):
                    if self.blocked_port and any(r.action == core._Action.PUT for r in requests):
                        assert all(n.port != self.blocked_port for n in nodes), "retry targeted departed node"
                    replies = delegate.call(nodes, requests, timeout)
                    if self.blocked_port is None and any(r.action == core._Action.PUT for r in requests):
                        self.blocked_port = nodes[0].port
                        replies[0] = None
                    return replies
            client._runtime = DepartedNode()
            with self.assertRaises(ConnectionError):
                client.append(key, b"abcdefghi")
            self.assertEqual(9, client.append(key, b"abcdefghi"))
            self.assertEqual(b"abcdefghi", client.get(key))

    def test_same_generation_delete_racing_with_writers(self):
        config = self.config()
        for iteration in range(8):
            key = _key()
            key.key = f"delete-race-{iteration}"
            workers = []
            try:
                with NaviSchedCacheClient(config) as owner:
                    owner.append(key, b"root")
                    for payload in [b"A" * 96, b"B" * 96]:
                        parent, child = self.context.Pipe()
                        process = self.context.Process(target=_racing_writer, args=(config, key.key, payload, child))
                        process.start()
                        workers.append((process, parent))
                    for process, pipe in workers:
                        self.assertTrue(pipe.poll(20))
                        self.assertEqual("ready", pipe.recv())
                    for process, pipe in workers:
                        pipe.send("go")
                    owner.delete(key)
                    for process, pipe in workers:
                        self.assertTrue(pipe.poll(20))
                        self.assertIn(pipe.recv(), ["written", "rejected"])
                        process.join(10)
                        self.assertEqual(0, process.exitcode)
                with NaviSchedCacheClient(config) as reader:
                    self.assertIsNone(reader.get(key), iteration)
            finally:
                for process, pipe in workers:
                    if process.is_alive():
                        process.kill()
                        process.join()
                    pipe.close()

    def test_restart_same_endpoint_does_not_invent_lost_data(self):
        from navi_sched.cache.config import NaviSchedCacheServerConfig
        config = self.config()
        key = _key()
        key.key = "restart-endpoint"
        with NaviSchedCacheClient(config) as writer:
            writer.append(key, b"abcdefghijklmnopqr")
        old, pipe = self.servers[1]
        old.kill()
        old.join(10)
        pipe.close()
        parent, child = self.context.Pipe()
        replacement = self.context.Process(target=_server_process, args=(child, NaviSchedCacheServerConfig(
            port=self.nodes[1][1], execution_reserve_bytes=16 * 1024 * 1024)))
        replacement.start()
        self.servers[1] = (replacement, parent)
        self.assertTrue(parent.poll(30))
        self.assertEqual(self.nodes[1][1], parent.recv())
        with NaviSchedCacheClient(config) as reader:
            node = next(n for n in reader._nodes() if n.port == self.nodes[1][1])
            reply = reader._runtime.call([node], [reader._request(core._Action.LIST, key.hash())], 3000)[0]
            self.assertEqual([], reply.chunks)
            self.assertEqual(b"abcdefghijklmnopqr", reader.get(key))
            reader.append(key, b"stu")
            self.assertEqual(b"abcdefghijklmnopqrstu", reader.get(key))
            reader.delete(key)

    def test_topology_subset_then_full_view(self):
        config = self.config()
        config.replicas = 1
        key = _key()
        key.key = "topology-view"
        payload = b"abcdefghijklmnopqr"
        with NaviSchedCacheClient(config) as writer:
            writer.append(key, payload)
            ordered = writer._nodes()
            start = int(key.hash()[:16], 16) % 3
            visible = {(n.host, n.port) for n in ordered[:2]}
            length = 0
            for index in range(6):
                n = ordered[(start + index) % 3]
                if (n.host, n.port) not in visible:
                    break
                length += 3
        config.diagnostic_nodes = [(n.host, n.port) for n in ordered[:2]]
        with NaviSchedCacheClient(config) as limited:
            self.assertEqual(payload[:length] if length else None, limited.get(key))
        config.diagnostic_nodes = self.nodes
        with NaviSchedCacheClient(config) as full:
            self.assertEqual(payload, full.get(key))
            full.delete(key)

    def test_parallel_clients_append_read_delete(self):
        config = self.config()
        config.block_bytes = 32
        workers = []
        try:
            for index in range(4):
                parent, child = self.context.Pipe()
                process = self.context.Process(target=_stress_writer, args=(config, index, child))
                process.start()
                workers.append((process, parent))
            for process, pipe in workers:
                self.assertTrue(pipe.poll(60), "stress worker timed out")
                self.assertEqual("ok", pipe.recv())
                process.join(10)
                self.assertEqual(0, process.exitcode)
        finally:
            for process, pipe in workers:
                if process.is_alive():
                    process.kill()
                    process.join()
                pipe.close()

    def test_read_between_lost_ack_and_retry_does_not_duplicate(self):
        config = self.config()
        config.replicas = 1
        key = _key()
        key.key = "read-during-retry"
        with NaviSchedCacheClient(config) as client:
            delegate = client._runtime
            class DropAck:
                drop = True
                def nodes(self, biz):
                    return delegate.nodes(biz)
                def close(self):
                    delegate.close()
                def call(self, nodes, requests, timeout):
                    replies = delegate.call(nodes, requests, timeout)
                    if self.drop and any(r.action == core._Action.PUT for r in requests):
                        self.drop = False
                        replies[0] = None
                    return replies
            client._runtime = DropAck()
            with self.assertRaises(ConnectionError):
                client.append(key, b"abcdef")
            self.assertEqual(b"abcdef", client.get(key))
            self.assertEqual(6, client.append(key, b"abcdef"))
            self.assertEqual(b"abcdef", client.get(key))

    def test_configuration_is_frozen_at_initialization(self):
        config = self.config()
        config.replicas = 1
        with NaviSchedCacheClient(config) as client:
            config.replicas = 0
            self.assertEqual(1, client._config.replicas)

    @classmethod
    def setUpClass(cls):
        cls.context = multiprocessing.get_context("spawn")
        cls.servers = []
        cls.nodes = []
        for _ in range(3):
            parent, child = cls.context.Pipe()
            process = cls.context.Process(target=_server_process, args=(child,))
            process.start()
            if not parent.poll(30):
                process.kill()
                process.join()
                raise RuntimeError("test cache server did not become ready")
            port = parent.recv()
            cls.servers.append((process, parent))
            cls.nodes.append(("127.0.0.1", port))

    @classmethod
    def tearDownClass(cls):
        for process, pipe in cls.servers:
            if process.is_alive():
                pipe.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            pipe.close()

    def config(self):
        return NaviSchedCacheClientConfig(diagnostic_nodes=self.nodes, block_bytes=3,
                                          replicas=2, timeout_ms=5000)

    def test_lost_ack_retry_is_idempotent_and_close_releases_pending(self):
        config = self.config()
        config.replicas = 1
        key = _key()
        key.key = "lost-ack"
        client = NaviSchedCacheClient(config)
        delegate = client._runtime

        class LostAck:
            lose_next_put = True

            def nodes(self, biz):
                return delegate.nodes(biz)

            def call(self, nodes, requests, timeout):
                replies = delegate.call(nodes, requests, timeout)
                if self.lose_next_put and any(request.action == core._Action.PUT for request in requests):
                    replies[0] = None
                    self.lose_next_put = False
                return replies

            def close(self):
                delegate.close()

        client._runtime = LostAck()
        try:
            with self.assertRaises(ConnectionError):
                client.append(key, b"abcdef")
            self.assertTrue(client._pending)
            self.assertEqual(6, client.append(key, b"abcdef"))
            self.assertEqual(b"abcdef", client.get(key))
            client._runtime.lose_next_put = True
            with self.assertRaises(ConnectionError):
                client.append(key, b"ghi")
            self.assertTrue(client._pending)
        finally:
            client.close()
        self.assertEqual({}, client._pending)
        self.assertEqual({}, client._positions)
        with NaviSchedCacheClient(config) as reader:
            self.assertEqual(b"abcdefghi", reader.get(key))
            reader.delete(key)

    def test_crash_resume_append_isolation_delete(self):
        config = self.config()
        parent, child = self.context.Pipe()
        writer = self.context.Process(target=_writer_process, args=(config, child))
        writer.start()
        try:
            self.assertTrue(parent.poll(30), "writer never acknowledged append")
            self.assertEqual("written", parent.recv())
            writer.kill()
            writer.join(10)
            self.assertNotEqual(0, writer.exitcode)
            with NaviSchedCacheClient(config) as resumed:
                self.assertEqual(b"abcdefghijklmn", resumed.get(_key()))
                self.assertIsNone(resumed.get(_key("other-tenant")))
                self.assertEqual(17, resumed.append(_key(), b"opq"))
            with NaviSchedCacheClient(config) as reader:
                self.assertEqual(b"abcdefghijklmnopq", reader.get(_key()))
                reader.delete(_key())
                self.assertIsNone(reader.get(_key()))
        finally:
            if writer.is_alive():
                writer.kill()
                writer.join()
            parent.close()

    def test_longest_prefix_after_missing_middle_chunk(self):
        config = self.config()
        config.replicas = 1
        key = _key()
        key.key = "missing-middle"
        with NaviSchedCacheClient(config) as client:
            self.assertEqual(9, client.append(key, b"abcdefghi"))
            nodes = client._nodes()
            listings = client._runtime.call(nodes, [client._request(core._Action.LIST, key.hash()) for _ in nodes], 3000)
            middle_node, = [node for node, reply in zip(nodes, listings)
                            if any(chunk.index == 1 for chunk in reply.chunks)]
        config.diagnostic_nodes = [endpoint for endpoint in self.nodes if endpoint[1] != middle_node.port]
        with NaviSchedCacheClient(config) as recovered:
            self.assertEqual(b"abc", recovered.get(key))
        with NaviSchedCacheClient(self.config()) as cleanup:
            cleanup.delete(key)

    def test_deleted_generations_are_not_restored_from_rejoined_replica(self):
        key = _key("rejoined-replica")
        config = self.config()
        with NaviSchedCacheClient(config) as writer:
            writer.append(key, b"old")
            nodes = writer._nodes()
            requests = [writer._request(core._Action.LIST, key.hash()) for _ in nodes]
            replies = writer._call(nodes, requests, time.monotonic() + 2)
            hosts = [node.port for node, reply in zip(nodes, replies) if reply.chunks]
            self.assertEqual(2, len(hosts))
        reduced = self.config()
        reduced.diagnostic_nodes = [endpoint for endpoint in self.nodes if endpoint[1] != hosts[0]]
        with NaviSchedCacheClient(reduced) as cleanup:
            cleanup.delete(key)
        with NaviSchedCacheClient(config) as rejoined:
            self.assertIsNone(rejoined.get(key))
        with NaviSchedCacheClient(reduced) as writer:
            writer.append(key, b"new")
        with NaviSchedCacheClient(config) as rejoined:
            self.assertEqual(b"new", rejoined.get(key))
            normal_call = rejoined._call

            def lose_generation_check(nodes, requests, deadline):
                if requests[0].record_id == "check_generation":
                    return [None] * len(requests)
                return normal_call(nodes, requests, deadline)

            with patch.object(rejoined, "_call", side_effect=lose_generation_check):
                self.assertIsNone(rejoined.get(key))
        with NaviSchedCacheClient(reduced) as cleaner:
            cleaner.delete(key)
        with NaviSchedCacheClient(config) as rejoined:
            # The newest marker now identifies the second generation. The first must still be rejected.
            self.assertIsNone(rejoined.get(key))
            rejoined.delete(key)
            rejoined.append(key, b"third")
            self.assertEqual(b"third", rejoined.get(key))
            rejoined.delete(key)

    def test_directory_bucket_collisions_preserve_order(self):
        config = self.config()
        config.replicas = 1
        config.block_bytes = 1
        key = _key()
        key.key = "directory-buckets"
        payload = bytes(range(128)) * 3
        with NaviSchedCacheClient(config) as client:
            self.assertEqual(len(payload), client.append(key, payload))
            nodes = client._nodes()
            replies = client._runtime.call(nodes, [client._request(core._Action.LIST, key.hash()) for _ in nodes], 3000)
            self.assertEqual(384, sum(len(reply.chunks) for reply in replies))
            self.assertEqual(payload, client.get(key))
            client.delete(key)
            self.assertIsNone(client.get(key))

    def test_corrupt_response_never_delivered(self):
        config = self.config()
        config.replicas = 1
        key = _key()
        key.key = "corrupt-tail"
        with NaviSchedCacheClient(config) as client:
            client.append(key, b"abcdef")
            delegate = client._runtime

            class CorruptTail:
                metadata_nodes = []
                def nodes(self, biz):
                    return delegate.nodes(biz)

                def call(self, nodes, requests, timeout):
                    self.metadata_nodes.extend((node.host, node.port) for node, request in zip(nodes, requests)
                                               if request.action == core._Action.LIST)
                    replies = delegate.call(nodes, requests, timeout)
                    for request, reply in zip(requests, replies):
                        if request.action == core._Action.GET and reply and reply.chunk.index == 1:
                            reply.data = b"xxx"
                    return replies

                def close(self):
                    delegate.close()

            client._runtime = CorruptTail()
            self.assertEqual(b"abc", client.get(key))
            self.assertEqual(set(self.nodes), set(client._runtime.metadata_nodes))
            self.assertEqual(3, len(client._runtime.metadata_nodes))

    def test_generation_state_resumes_to_same_result(self):
        # A CPU recurrence stands in for a denoising loop. This verifies the
        # checkpoint contract, not a particular SGLang model implementation.
        baseline = (0, 42, [0.0] * 16)
        for _ in range(20):
            baseline = _generation_step(baseline)
        config = self.config()
        config.block_bytes = 64
        parent, child = self.context.Pipe()
        writer = self.context.Process(target=_generation_writer, args=(config, child))
        writer.start()
        try:
            self.assertTrue(parent.poll(30))
            self.assertEqual("checkpointed", parent.recv())
            writer.kill()
            writer.join(10)
            key = _key()
            key.key = "generation-state"
            with NaviSchedCacheClient(config) as client:
                data = client.get(key)
                self.assertIsNotNone(data)
                cursor = 0
                recovered = None
                while cursor + 4 <= len(data):
                    length, = struct.unpack_from(">I", data, cursor)
                    if cursor + 4 + length > len(data):
                        break
                    values = struct.unpack_from(">QQ16d", data, cursor + 4)
                    recovered = (values[0], values[1], list(values[2:]))
                    cursor += 4 + length
                self.assertEqual(8, recovered[0])
                while recovered[0] < 20:
                    recovered = _generation_step(recovered)
                self.assertEqual(baseline, recovered)
                client.delete(key)
                self.assertIsNone(client.get(key))
        finally:
            if writer.is_alive():
                writer.kill()
                writer.join()
            parent.close()

    def test_single_value_is_spread_across_nodes(self):
        config = self.config()
        config.replicas = 1
        config.block_bytes = 1024 * 1024
        key = _key()
        key.key = "parallel-value"
        payload = bytes(range(256)) * (12 * 1024 * 1024 // 256)
        with NaviSchedCacheClient(config) as client:
            started = time.monotonic()
            self.assertEqual(len(payload), client.append(key, payload))
            write_seconds = time.monotonic() - started
            nodes = client._nodes()
            listings = client._runtime.call(nodes, [client._request(core._Action.LIST, key.hash()) for _ in nodes], 3000)
            self.assertEqual([4, 4, 4], [len(reply.chunks) for reply in listings])
            started = time.monotonic()
            self.assertEqual(payload, client.get(key))
            read_seconds = time.monotonic() - started
            print({"single_key_bytes": len(payload), "blocks_per_node": [4, 4, 4],
                   "write_seconds": write_seconds, "read_seconds": read_seconds}, flush=True)
            client.delete(key)

    def test_z_server_failure_preserves_replicated_prefix(self):
        config = self.config()
        key = _key()
        key.key = "server-failure"
        with NaviSchedCacheClient(config) as writer:
            writer.append(key, b"abcdefghijklmnopqr")
        process, _ = self.servers[0]
        process.kill()
        process.join(10)
        with NaviSchedCacheClient(config) as reader:
            self.assertEqual(b"abcdefghijklmnopqr", reader.get(key))


class DiscoveryErrorTest(unittest.TestCase):
    def test_empty_gig_snapshot_attaches_sdk_diagnostics(self):
        client = NaviSchedCacheClient.__new__(NaviSchedCacheClient)
        client._closed = False
        client._runtime = Mock()
        client._runtime.nodes.return_value = []
        client._runtime.discovery_stats.return_value = {
            "registry_ok": 1, "registry_error": 0, "registry_nodes": 3,
            "registry_valid": 3, "gig_nodes": 0}
        client._config = SimpleNamespace(server_biz="fixture", vip_domain="fixture", jmenv_domain="env",
                                         discovery_timeout_ms=15000)
        client._runtime.wait_nodes.return_value = []
        try:
            diagnostic_patch = patch("navi_sched.cache.client.vip_bootstrap_log_stats", return_value={})
            log_stats = diagnostic_patch.start()
            self.addCleanup(diagnostic_patch.stop)
            with self.assertRaisesRegex(ConnectionError, "GIG has no cache nodes") as caught:
                client._nodes()
            self.assertEqual(client._runtime.discovery_stats.return_value, caught.exception.cache_diagnostics)
            log_stats.assert_not_called()
            client._runtime.discovery_stats.assert_called_once_with("fixture", "env")
            client._runtime.discovery_stats.side_effect = RuntimeError("diagnostic failed")
            with self.assertRaisesRegex(ConnectionError, "GIG has no cache nodes") as caught:
                client._nodes()
            self.assertFalse(hasattr(caught.exception, "cache_diagnostics"))
            client._runtime.discovery_stats.side_effect = None
            client._runtime.discovery_stats.return_value = {"registry_ok": 0, "registry_error": -30002}
            with patch("navi_sched.cache.client.vip_bootstrap_log_stats",
                       return_value={"registry_log_curl_error": 7}):
                with self.assertRaisesRegex(ConnectionError, "GIG has no cache nodes") as caught:
                    client._nodes()
            self.assertEqual({"registry_ok": 0, "registry_error": -30002, "registry_log_curl_error": 7},
                             caught.exception.cache_diagnostics)
        finally:
            client._closed = True


if __name__ == "__main__":
    unittest.main(verbosity=2)
