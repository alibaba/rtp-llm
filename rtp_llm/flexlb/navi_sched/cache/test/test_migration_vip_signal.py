"""Test-owned platform VIP publication with the installed SDK's real signal drain."""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch
from urllib.request import build_opener, ProxyHandler

from test_migration_signals import FILE_SPECS, MIB, _identity, _key, _payload, _redirect
from test_vip import HOST, _platform_publish, _vip_fixture


def _vip_client(domain):
    from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig
    config = NaviSchedCacheClientConfig(vip_domain=domain, jmenv_domain=HOST,
        replicas=1, max_nodes_per_key=1, block_bytes=65536, max_fanout=4,
        timeout_ms=5000, discovery_timeout_ms=15000, write_timeout_ms=25000)
    assert not config.diagnostic_nodes
    return NaviSchedCacheClient(config)


def _wait_nodes(runtime, biz, expected):
    deadline = time.monotonic() + 20  # Isolated test watchdog, not a migration budget.
    while time.monotonic() < deadline:
        nodes = runtime.wait_nodes(biz, 200)
        if len(nodes) == expected:
            return len(nodes)
        time.sleep(0.02)
    raise AssertionError("VIP subscriber did not observe expected node count")


def _server(pipe, domain, migration, log):
    _redirect(log)
    from navi_sched.cache import server as module
    config = module.NaviSchedCacheServerConfig(vip_domain=domain, jmenv_domain=HOST,
        execution_reserve_bytes=16 * MIB, migration_enabled=migration,
        migration_rpc_timeout_ms=1000)
    assert not getattr(config, "diagnostic_nodes", ())
    real_server = module.NaviSchedCacheServer

    class Observed(real_server):
        def __init__(self):
            super().__init__(config)
            pipe.send({"event": "ready", "port": self.port, "diagnostic_nodes": False, **_identity()})
            if migration:
                assert pipe.recv() == "discover"
                count = _wait_nodes(self._runtime, config.server_biz, 3)
                stats = self._runtime.discovery_stats(domain, HOST)
                assert stats["registry_nodes"] == stats["registry_valid"] == stats["gig_nodes"] == 3
                pipe.send({"event": "subscribed", "nodes": count, "discovery": stats, **_identity()})

        def close(self):
            super().close()
            pipe.send({"event": "closed", "migration": self._drain_result, **_identity()})

    try:
        with patch.object(module, "NaviSchedCacheServer", Observed), \
                patch.object(module, "container_memory_bytes", return_value=128 * MIB):
            sys.argv = ["navi_sched.cache.server"]
            module.main()
    except BaseException as error:
        pipe.send({"event": "error", "error_type": type(error).__name__})
        raise
    finally:
        pipe.close()


def _io(pipe, domain, run, writing, log):
    _redirect(log)
    try:
        with _vip_client(domain) as client:
            count = _wait_nodes(client._runtime, client._config.server_biz, 1 if writing else 2)
            key = _key(run)
            for path, size in FILE_SPECS:
                value = _payload(run, path, size)
                if writing:
                    split = max(1, size // 3)
                    assert client.append_file(key, path, value[:split]) == split
                    assert client.append_file(key, path, value[split:]) == size
                else:
                    actual = client.get_file(key, path)
                    assert actual is not None and len(actual) == size
                    assert hashlib.sha256(actual).digest() == hashlib.sha256(value).digest()
            if not writing:
                client.delete_files(key)
                assert client.list_files(key) == []
                assert all(client.get_file(key, path) is None for path, _ in FILE_SPECS)
            pipe.send({"event": "written" if writing else "verified_deleted", "nodes": count,
                       "files": len(FILE_SPECS), "bytes": sum(n for _, n in FILE_SPECS),
                       "all_sha_verified": not writing, "deleted_root_empty": not writing,
                       "diagnostic_nodes": False, **_identity()})
    except BaseException as error:
        pipe.send({"event": "error", "error_type": type(error).__name__})
        raise
    finally:
        pipe.close()


class MigrationVipSignalTest(unittest.TestCase):
    def test_platform_published_vip_discovers_peers_and_drains_on_sigusr1(self):
        context = multiprocessing.get_context("spawn")
        directory = Path(tempfile.mkdtemp(prefix="cache-migration-vip-signal-"))
        directory.chmod(0o700)
        owned = []
        identities = []
        parent, child = context.Pipe()
        fixture = context.Process(target=_vip_fixture, args=(child,))
        fixture.start(); child.close()
        domain = "cache-migration-vip-test-" + uuid.uuid4().hex
        run = uuid.uuid4().hex

        def receive(process, pipe, event):
            self.assertTrue(pipe.poll(30), f"test child event timeout: {event}, exit={process.exitcode}")
            result = pipe.recv()
            self.assertEqual(event, result.get("event"), result.get("error_type"))
            if "native_sha256" in result:
                identities.append({k: result[k] for k in ("pid", "native_sha256")})
            return result

        def spawn(role, target, *args):
            p, c = context.Pipe()
            process = context.Process(target=target, args=(c, *args, str(directory / (role + ".private.log"))))
            process.start(); c.close(); owned.append((process, p, role))
            return process, p

        try:
            self.assertTrue(parent.poll(10))
            fixture_port = parent.recv()
            with patch.dict(os.environ, {"NAVI_CACHE_TEST_VIP_PORT": str(fixture_port)}):
                source, control = spawn("source", _server, domain, True)
                source_ready = receive(source, control, "ready")
                _platform_publish(fixture_port, domain, source_ready["port"])
                writer, writer_pipe = spawn("writer", _io, domain, run, True)
                write = receive(writer, writer_pipe, "written")
                writer.join(15); self.assertEqual(writer.exitcode, 0)
                targets = []
                for i in range(2):
                    target, pipe = spawn("target-" + str(i), _server, domain, False)
                    ready = receive(target, pipe, "ready")
                    targets.append((target, pipe, ready))
                    _platform_publish(fixture_port, domain, ready["port"])
                control.send("discover")
                subscribed = receive(source, control, "subscribed")
                began = time.monotonic()
                os.kill(source.pid, signal.SIGUSR1)
                closed = receive(source, control, "closed")
                source.join(15); self.assertEqual(source.exitcode, 0)
                elapsed = time.monotonic() - began
                self.assertEqual(closed["migration"]["finished"], 1)
                self.assertGreater(closed["migration"]["migrated_chunks"], 0)
                _platform_publish(fixture_port, domain, source_ready["port"], remove=True)
                reader, reader_pipe = spawn("cold-reader", _io, domain, run, False)
                cold = receive(reader, reader_pipe, "verified_deleted")
                reader.join(15); self.assertEqual(reader.exitcode, 0)
                self.assertNotEqual(write["pid"], cold["pid"])
                for target, pipe, ready in targets:
                    os.kill(target.pid, signal.SIGTERM)
                    receive(target, pipe, "closed")
                    target.join(15); self.assertEqual(target.exitcode, 0)
                    _platform_publish(fixture_port, domain, ready["port"], remove=True)
                opener = build_opener(ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{fixture_port}/fixture/state", timeout=3) as response:
                    state = json.load(response)
                self.assertEqual(state["domains"][domain], {})
                self.assertEqual(state["counts"]["/vipserver/api/addIP4Dom"], 3)
                self.assertEqual(state["counts"]["/vipserver/api/remvIP4Dom"], 3)
                self.assertEqual(len({v["native_sha256"] for v in identities}), 1)
                print(json.dumps({"migration_vip_signal": "PASS", "signal": "SIGUSR1",
                    "source_exit": source.exitcode, "signal_to_exit_s": elapsed,
                    "source_discovery": subscribed["discovery"], "migration": closed["migration"],
                    "writer": write, "cold_reader": cold, "diagnostic_nodes_used": False,
                    "harness_publications": 3, "harness_withdrawals": 3,
                    "application_self_publication": False, "production_vip_used": False,
                    "fixture_memory_spec_is_not_cgroup_limit": True,
                    "process_identities": identities}), flush=True)
        finally:
            for process, pipe, _ in reversed(owned):
                if process.is_alive():
                    process.terminate(); process.join(10)
                if process.is_alive():
                    process.kill(); process.join(5)
                pipe.close()
            fixture.terminate(); fixture.join(5); parent.close()
            print(json.dumps({"migration_vip_signal_child_exits": [
                {"pid": p.pid, "role": role, "exit_code": p.exitcode} for p, _, role in owned],
                "private_test_logs": str(directory)}), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
