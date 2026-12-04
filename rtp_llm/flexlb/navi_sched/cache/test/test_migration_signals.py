"""Independent-process migration signal tests against an installed native SDK.

Run in the existing isolated Linux native-test environment:
    python -m unittest discover -s <cache>/test -p test_migration_signals.py -v

Only test-owned processes/endpoints are used. Static diagnostic_nodes reuse Navi
and GIG; multiprocessing Pipes carry control metadata, never cache payloads.
Memory is a fixture specification patched exactly like test_python._server_process,
not a kernel-enforced cgroup or a production override. Test watchdogs are not
migration time budgets. This does not observe an exact TCP half-frame offset;
PartialFrameTest covers that byte-decoder boundary independently.
"""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import shutil
import sys
import tempfile
import time
import unittest
import uuid


MIB = 1024 * 1024
FILE_SPECS = (("state/latents", 130125), ("state/context", 70001), ("state/control", 4096))
KILL_FILE_SPECS = tuple(("state/kill-" + str(i), 8 * MIB) for i in range(4))


def _redirect(path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.dup2(descriptor, 1)
    os.dup2(descriptor, 2)
    os.close(descriptor)


def _identity():
    from navi_sched.cache import _navi_sched_cache_core as core
    digest = hashlib.sha256()
    with open(core.__file__, "rb") as stream:
        for block in iter(lambda: stream.read(MIB), b""):
            digest.update(block)
    return {"pid": os.getpid(), "native_sha256": digest.hexdigest()}


def _payload(run, path, size):
    pattern = hashlib.sha256((run + "/" + path).encode()).digest()
    return (pattern * ((size + len(pattern) - 1) // len(pattern)))[:size]


def _key(run):
    from navi_sched.cache import NaviSchedCacheKey
    key = NaviSchedCacheKey()
    key.tenant_id = "migration-signal-fixture"
    key.namespace_name = "isolated-process-test"
    key.key = run
    key.attributes = {"model": "synthetic-v1", "run": run}
    return key


def _client(nodes, block_bytes=65536):
    from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig
    return NaviSchedCacheClient(NaviSchedCacheClientConfig(
        diagnostic_nodes=nodes, replicas=1, max_nodes_per_key=1, block_bytes=block_bytes,
        max_fanout=4, timeout_ms=5000, write_timeout_ms=25000))


def _server_main(pipe, peers, enabled, log_path, single_flight):
    _redirect(log_path)
    from unittest.mock import patch
    from navi_sched.cache import server as module
    config = module.NaviSchedCacheServerConfig(
        execution_reserve_bytes=16 * MIB, migration_enabled=enabled,
        migration_rpc_timeout_ms=1000)
    if single_flight:
        config.migration_max_chunks = 1
        config.migration_per_target_chunks = 1
    # runtime_config already supports this existing test-only static discovery
    # shape. It is injected into this child only, never a production env setting.
    config.diagnostic_nodes = peers
    real_server = module.NaviSchedCacheServer

    class ObservedServer(real_server):
        def __init__(self):
            super().__init__(config)
            nodes = self._runtime.wait_nodes(config.server_biz, 5000) if peers else []
            if peers and len(nodes) != len(peers):
                raise AssertionError("fixture peers not discovered")
            pipe.send({"event": "ready", "port": self.port, "peers": len(nodes), **_identity()})

        def close(self):
            super().close()
            pipe.send({"event": "closed", "migration": self._drain_result, "pid": os.getpid()})

    try:
        # Only readiness/configuration instrumentation is replaced. Actual main
        # masks/waits for OS signals and actual close/drain/native calls run.
        with patch.object(module, "NaviSchedCacheServer", ObservedServer), \
                patch.object(module, "container_memory_bytes", return_value=128 * MIB):
            sys.argv = ["navi_sched.cache.server"]
            module.main()
    except BaseException as error:
        pipe.send({"event": "error", "error_type": type(error).__name__})
        raise
    finally:
        pipe.close()


def _writer(pipe, nodes, run, specs, log_path, single_chunk):
    _redirect(log_path)
    try:
        with _client(nodes, 8 * MIB if single_chunk else 65536) as client:
            key = _key(run)
            hashes = {}
            for path, size in specs:
                payload = _payload(run, path, size)
                if single_chunk:
                    assert client.append_file(key, path, payload) == size
                else:
                    split = max(1, size // 3)
                    assert client.append_file(key, path, payload[:split]) == split
                    assert client.append_file(key, path, payload[split:]) == size
                hashes[path] = hashlib.sha256(payload).hexdigest()
        pipe.send({"event": "written", "files": len(specs), "bytes": sum(s for _, s in specs),
                   "hashes": hashes, **_identity()})
    except BaseException as error:
        pipe.send({"event": "error", "error_type": type(error).__name__})
        raise
    finally:
        pipe.close()


def _cold_reader(pipe, nodes, run, specs, log_path, allow_miss):
    _redirect(log_path)
    try:
        with _client(nodes, 8 * MIB) as client:
            key = _key(run)
            hit = miss = read_bytes = 0
            for path, size in specs:
                payload = client.get_file(key, path)
                if payload is None:
                    assert allow_miss, "graceful migration lost acknowledged file"
                    miss += 1
                    continue
                expected = _payload(run, path, size)
                assert len(payload) == size, "visible incomplete file/chunk"
                assert hashlib.sha256(payload).digest() == hashlib.sha256(expected).digest(), "corrupt data"
                hit += 1
                read_bytes += len(payload)
            assert hit > 0, "no migrated replica survived"
            client.delete_files(key)
            assert client.list_files(key) == []
            for path, _ in specs:
                assert client.get_file(key, path) is None
        pipe.send({"event": "verified_deleted", "hit_files": hit, "miss_files": miss,
                   "read_bytes": read_bytes, "deleted_root_empty": True, **_identity()})
    except BaseException as error:
        pipe.send({"event": "error", "error_type": type(error).__name__})
        raise
    finally:
        pipe.close()


def _metadata_observer(pipe, nodes, run, expected_files, log_path):
    _redirect(log_path)
    try:
        with _client(nodes, 8 * MIB) as client:
            key = _key(run)
            pipe.send({"event": "observer_ready", **_identity()})
            assert pipe.recv() == "observe"
            deadline = time.monotonic() + 20  # Fixture watchdog, not migration budget.
            while time.monotonic() < deadline:
                files = client.list_files(key)
                if 0 < len(files) < expected_files:
                    # Each file has precisely one8MiB chunk, so a partial set of
                    # complete files establishes migration is actually underway.
                    assert all(file.chunk_count == 1 and file.size_bytes == 8 * MIB for file in files)
                    pipe.send({"event": "partial_migration_observed", "complete_files": len(files)})
                    assert pipe.recv() == "stop"
                    return
                if len(files) == expected_files:
                    pipe.send({"event": "migration_completed_before_fault"})
                    return
                time.sleep(0.001)
            pipe.send({"event": "observer_watchdog"})
    except BaseException as error:
        pipe.send({"event": "error", "error_type": type(error).__name__})
        raise
    finally:
        pipe.close()


class MigrationSignalProcessTest(unittest.TestCase):
    def setUp(self):
        from navi_sched.cache import _navi_sched_cache_core as core
        self.assertTrue(hasattr(core, "_MigrationOptions"), "new migration native extension required")
        self.context = multiprocessing.get_context("spawn")
        self.directory = Path(tempfile.mkdtemp(prefix="cache-migration-signals-"))
        self.owned = []
        self.identities = {}
        self.run = uuid.uuid4().hex

    def tearDown(self):
        for process, connection, _ in reversed(self.owned):
            if process.is_alive():
                process.terminate()
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join(5)
            connection.close()
        print(json.dumps({"migration_signal_case": self._testMethodName,
                          "process_identities": list(self.identities.values()),
                          "child_exits": [{"pid": process.pid, "role": name,
                                           "exit_code": process.exitcode}
                                          for process, _, name in self.owned]}), flush=True)
        result = self._outcome.result
        failed = any(test is self for test, _ in result.errors + result.failures)
        if failed:
            print(json.dumps({"migration_signal_private_failure_logs": str(self.directory)}), flush=True)
        else:
            shutil.rmtree(self.directory)

    def spawn(self, name, target, *args):
        parent, child = self.context.Pipe()
        log = str(self.directory / (name + ".private.log"))
        process = self.context.Process(target=target, args=(child, *args, log), name=name)
        process.start()
        child.close()
        self.owned.append((process, parent, name))
        return process, parent

    def receive(self, process, pipe, expected, timeout=30):
        self.assertTrue(pipe.poll(timeout), f"{expected} timeout; child exit={process.exitcode}")
        value = pipe.recv()
        if "native_sha256" in value:
            role = next(name for child, _, name in self.owned if child is process)
            self.identities[value["pid"]] = {"pid": value["pid"], "role": role,
                                               "native_sha256": value["native_sha256"]}
        self.assertEqual(expected, value.get("event"), f"fixture event={value.get('event')}, error={value.get('error_type')}")
        return value

    def start_server(self, name, peers=(), migration=False, single_flight=False):
        # _server_main has one additional trailing option after the log path.
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_server_main,
            args=(child, list(peers), migration, str(self.directory / (name + ".private.log")), single_flight))
        process.start()
        child.close()
        self.owned.append((process, parent, name))
        ready = self.receive(process, parent, "ready")
        return process, parent, ("127.0.0.1", ready["port"]), ready

    def write_files(self, node, specs, single_chunk=False, label="writer"):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_writer, args=(child, [node], self.run, specs,
            str(self.directory / (label + ".private.log")), single_chunk))
        process.start(); child.close(); self.owned.append((process, parent, label))
        report = self.receive(process, parent, "written")
        process.join(15)
        self.assertEqual(0, process.exitcode)
        return report

    def cold_read_and_delete(self, node, specs, allow_miss):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_cold_reader, args=(child, [node], self.run, specs,
            str(self.directory / "cold-reader.private.log"), allow_miss))
        process.start(); child.close(); self.owned.append((process, parent, "reader"))
        report = self.receive(process, parent, "verified_deleted")
        process.join(15)
        self.assertEqual(0, process.exitcode)
        return report

    def graceful(self, exit_signal):
        target, _, destination, target_identity = self.start_server("target")
        source, control, endpoint, source_identity = self.start_server("source", [destination], True)
        writer = self.write_files(endpoint, FILE_SPECS)
        began = time.monotonic()
        os.kill(source.pid, exit_signal)
        closed = self.receive(source, control, "closed")
        source.join(15)
        self.assertEqual(0, source.exitcode)
        exit_elapsed_s = time.monotonic() - began
        self.assertEqual(1, closed["migration"]["finished"])
        self.assertGreater(closed["migration"]["migrated_chunks"], 0)
        reader = self.cold_read_and_delete(destination, FILE_SPECS, False)
        self.assertNotEqual(writer["pid"], reader["pid"])
        self.assertEqual(source_identity["native_sha256"], target_identity["native_sha256"])
        self.assertEqual(source_identity["native_sha256"], reader["native_sha256"])
        print(json.dumps({"migration_signal_test": signal.Signals(exit_signal).name,
                          "source_exit": source.exitcode, "signal_to_exit_s": exit_elapsed_s,
                          "migration": closed["migration"], "cold_reader": reader,
                          "traffic": "actual Navi/GIG static diagnostic endpoints"}), flush=True)

    def test_sigusr1_exits_after_migration_and_cold_process_recovers(self):
        self.graceful(signal.SIGUSR1)

    def test_sigterm_exits_after_migration_and_cold_process_recovers(self):
        self.graceful(signal.SIGTERM)

    def test_sigkill_during_observed_migration_exposes_only_complete_verified_chunks(self):
        _, _, destination, _ = self.start_server("kill-target")
        source, _, endpoint, _ = self.start_server("kill-source", [destination], True, True)
        self.write_files(endpoint, KILL_FILE_SPECS, True)
        observer, pipe = self.spawn("observer", _metadata_observer, [destination], self.run, len(KILL_FILE_SPECS))
        self.receive(observer, pipe, "observer_ready")
        pipe.send("observe")
        os.kill(source.pid, signal.SIGUSR1)
        partial = self.receive(observer, pipe, "partial_migration_observed")
        os.kill(source.pid, signal.SIGKILL)
        source.join(15)
        self.assertEqual(-signal.SIGKILL, source.exitcode)
        pipe.send("stop")
        observer.join(15)
        self.assertEqual(0, observer.exitcode)
        reader = self.cold_read_and_delete(destination, KILL_FILE_SPECS, True)
        print(json.dumps({"migration_signal_test": "SIGKILL_DURING_OBSERVED_MIGRATION",
                          "complete_files_seen_before_kill": partial["complete_files"],
                          "cold_reader": reader, "exact_half_wire_offset_observed": False,
                          "scope": "MID-MIGRATION_PROCESS_KILL; not a measured TCP half-frame cut"}), flush=True)

    def test_multiple_sources_migrate_concurrently_to_one_destination(self):
        target, _, destination, target_identity = self.start_server("multi-target")
        sources = []
        specifications = []
        writers = []
        for index in range(3):
            source, pipe, endpoint, identity = self.start_server(
                "multi-source-" + str(index), [destination], True)
            specs = tuple((f"state/source-{index}/file-{file}", 2 * MIB) for file in range(8))
            # One logical root, distinct file paths and independent per-file
            # generations: no writers race on a single append stream.
            writers.append(self.write_files(endpoint, specs, True, "multi-writer-" + str(index)))
            specifications.extend(specs)
            sources.append((source, pipe, identity))
        self.assertEqual(24, len(specifications))
        self.assertEqual(48 * MIB, sum(size for _, size in specifications))
        began = time.monotonic()
        # All signals are sent before waiting for any source's close result.
        for source, _, _ in sources:
            os.kill(source.pid, signal.SIGUSR1)
        results = []
        for source, pipe, identity in sources:
            closed = self.receive(source, pipe, "closed")
            source.join(15)
            self.assertEqual(0, source.exitcode)
            self.assertEqual(1, closed["migration"]["finished"])
            self.assertEqual(8, closed["migration"]["migrated_chunks"])
            self.assertEqual(16 * MIB, closed["migration"]["migrated_bytes"])
            self.assertEqual(target_identity["native_sha256"], identity["native_sha256"])
            results.append({"pid": source.pid, "exit_code": source.exitcode,
                            "migration": closed["migration"]})
        source_exit_s = time.monotonic() - began
        self.assertTrue(target.is_alive())
        reader = self.cold_read_and_delete(destination, tuple(specifications), False)
        self.assertEqual(24, reader["hit_files"])
        self.assertEqual(48 * MIB, reader["read_bytes"])
        self.assertNotIn(reader["pid"], {writer["pid"] for writer in writers})
        self.assertEqual(target_identity["native_sha256"], reader["native_sha256"])
        self.assertTrue(target.is_alive())
        print(json.dumps({"migration_signal_test": "THREE_SOURCES_CONCURRENT_SIGUSR1",
                          "sources": results, "files": 24, "logical_bytes": 48 * MIB,
                          "signal_to_all_source_exit_s": source_exit_s,
                          "signal_to_verified_deleted_s": time.monotonic() - began,
                          "destination_alive": target.is_alive(), "cold_reader": reader,
                          "fixture_memory_spec_is_not_cgroup_limit": True}), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
