"""Python migration lifecycle contract; mock native runtime, no RPC/threads."""
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "python/navi_sched/cache"


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.port = 4321
        self.drain_error = None
        self.start_error = None

    def configure_migration(self, options):
        self.calls.append(("configure", options))

    def start(self, *args):
        self.calls.append(("start", args))
        if self.start_error:
            raise self.start_error

    def drain(self):
        self.calls.append(("drain",))
        if self.drain_error:
            raise self.drain_error
        return {"migrated_chunks": 3, "remaining_chunks": 0}

    def close(self):
        self.calls.append(("close",))


class MigrationServerConfigTest(unittest.TestCase):
    def setUp(self):
        name = "_cache_migration_test_package"
        package = types.ModuleType(name)
        package.__path__ = [str(PACKAGE)]
        self.runtime = FakeRuntime()
        core = types.SimpleNamespace(_Runtime=lambda: self.runtime,
                                     _MigrationOptions=types.SimpleNamespace)
        memory = types.ModuleType(name + ".memory")
        memory.container_memory_bytes = lambda: 120 * 1024**3
        modules = {name: package, name + "._navi_sched_cache_core": core,
                   name + ".memory": memory}
        self.module_patch = patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.config = self.load(name + ".config", "config.py")
        self.server = self.load(name + ".server", "server.py")
        self.Config = self.config.NaviSchedCacheServerConfig

    @staticmethod
    def load(name, file):
        spec = importlib.util.spec_from_file_location(name, PACKAGE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def test_defaults_and_json_round_trip(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = self.Config.from_env()
        cfg.validate()
        self.assertTrue(cfg.migration_enabled)
        self.assertEqual("jmenv.tbsite.net", cfg.jmenv_domain)
        expected = {"rpc_timeout_ms": 3000,
                    "max_chunks": 8, "max_bytes": 64 * 1024**2,
                    "per_target_chunks": 2, "per_target_bytes": 16 * 1024**2,
                    "max_targets": 4096, "max_pending_deletes": 32,
                    "max_delete_bytes": 16 * 1024**2}
        for field, value in expected.items():
            self.assertEqual(value, getattr(cfg, "migration_" + field))
        clone = self.Config(**json.loads(json.dumps(asdict(cfg))))
        clone.validate()
        self.assertEqual(asdict(cfg), asdict(clone))

    def test_one_environment_variable_for_each_option(self):
        values = {"RPC_TIMEOUT_MS": 25000,
                  "MAX_CHUNKS": 12, "MAX_BYTES": 128 * 1024**2,
                  "PER_TARGET_CHUNKS": 3, "PER_TARGET_BYTES": 32 * 1024**2,
                  "MAX_TARGETS": 123, "MAX_PENDING_DELETES": 64,
                  "MAX_DELETE_BYTES": 8 * 1024**2}
        env = {"NAVI_SCHED_CACHE_MIGRATION_" + k: str(v) for k, v in values.items()}
        env.update(NAVI_SCHED_CACHE_MIGRATION_ENABLED="false",
                   NAVI_SCHED_CACHE_JMENV_DOMAIN="jmenv.example.test")
        with patch.dict(os.environ, env, clear=True):
            cfg = self.Config.from_env()
        cfg.validate()
        self.assertFalse(cfg.migration_enabled)
        self.assertEqual("jmenv.example.test", cfg.jmenv_domain)
        for key, value in values.items():
            self.assertEqual(value, getattr(cfg, "migration_" + key.lower()))

    def test_legacy_positional_server_fields_keep_their_order(self):
        cfg = self.Config("cache-test", 1234, 4321, 5 * 1024**3, 300, 4096, 16384)
        cfg.validate()
        self.assertEqual(("cache-test", 1234, 4321, 300, 4096, 16384),
                         (cfg.vip_domain, cfg.port, cfg.http_port, cfg.ttl_seconds,
                          cfg.processing_size, cfg.queue_size))
        self.assertEqual("jmenv.tbsite.net", cfg.jmenv_domain)

    def test_boolean_environment_is_not_python_string_truthiness(self):
        for value, expected in [("false", False), ("0", False), ("true", True), ("1", True)]:
            with self.subTest(value=value), patch.dict(os.environ, {
                    "NAVI_SCHED_CACHE_MIGRATION_ENABLED": value}, clear=True):
                self.assertIs(expected, self.Config.from_env().migration_enabled)
        for value in ("", "yes", "2"):
            with self.subTest(value=value), patch.dict(os.environ, {
                    "NAVI_SCHED_CACHE_MIGRATION_ENABLED": value}, clear=True):
                with self.assertRaises(ValueError):
                    self.Config.from_env()

    def test_cpp_option_numeric_bounds_and_exact_integer_types(self):
        bounds = {"rpc_timeout_ms": (1, 25000),
                  "max_chunks": (1, 1024), "max_bytes": (8 * 1024**2, 256 * 1024**2),
                  "per_target_chunks": (1, 8), "per_target_bytes": (8 * 1024**2, 64 * 1024**2),
                  "max_targets": (1, 65536), "max_pending_deletes": (1, 1024),
                  "max_delete_bytes": (4 * 1024**2, 256 * 1024**2)}
        for field, (low, high) in bounds.items():
            for value in (low - 1, high + 1, True, 1.0, "8"):
                with self.subTest(field=field, invalid=value):
                    with self.assertRaises(ValueError):
                        self.Config(**{"migration_" + field: value}).validate()
            for value in (low, high):
                settings = {"migration_" + field: value}
                if field == "max_chunks":
                    settings["migration_per_target_chunks"] = min(value, 2)
                if field == "max_bytes":
                    settings["migration_per_target_bytes"] = min(value, 16 * 1024**2)
                with self.subTest(field=field, boundary=value):
                    self.Config(**settings).validate()
        for value in (0, 1, "true"):
            with self.assertRaises(ValueError):
                self.Config(migration_enabled=value).validate()

    def test_server_subscribes_through_existing_client_vip_shape(self):
        cfg = self.Config(vip_domain="cache-test-domain")
        cfg.validate()
        def subscriptions(value, server):
            return json.loads(self.config.runtime_config(value, server=server))[
                "resource_config"][0]["config"]["init_config"]["subscribe_config"]
        client = self.config.NaviSchedCacheClientConfig(vip_domain=cfg.vip_domain,
                                                        jmenv_domain=cfg.jmenv_domain)
        self.assertEqual(subscriptions(client, False), subscriptions(cfg, True))
        cfg.migration_enabled = False
        self.assertNotIn("vip", subscriptions(cfg, True))
        cfg.migration_enabled = True
        cfg.jmenv_domain = ""
        with self.assertRaises(ValueError):
            cfg.validate()
        # A directly configured server with no peers is valid; native drain
        # decides it has nothing to migrate rather than waiting in Python.
        self.Config().validate()
        self.assertNotIn("vip", subscriptions(self.Config(), True))

    def test_configured_native_options_precede_start(self):
        cfg = self.Config(migration_rpc_timeout_ms=1234)
        instance = self.server.NaviSchedCacheServer(cfg)
        names = [c[0] for c in self.runtime.calls]
        self.assertEqual(["configure", "start"], names)
        options = self.runtime.calls[0][1]
        self.assertTrue(options.enabled)
        self.assertFalse(hasattr(options, "budget_ms"))
        for field in ("rpc_timeout_ms", "max_chunks", "max_bytes", "per_target_chunks",
                      "per_target_bytes", "max_targets", "max_pending_deletes", "max_delete_bytes"):
            self.assertEqual(getattr(cfg, "migration_" + field), getattr(options, field))
        self.assertEqual(4321, instance.port)

    def test_explicit_drain_and_close_are_idempotent(self):
        instance = self.server.NaviSchedCacheServer()
        result = instance.drain()
        result["migrated_chunks"] = -1
        self.assertEqual(3, instance.drain()["migrated_chunks"])
        instance.close()
        instance.close()
        self.assertEqual(1, sum(c[0] == "drain" for c in self.runtime.calls))
        self.assertEqual(1, sum(c[0] == "close" for c in self.runtime.calls))
        self.assertEqual(("drain",), self.runtime.calls[-2])
        self.assertEqual(3, instance.drain()["migrated_chunks"])

    def test_close_drains_then_always_closes_after_failure(self):
        instance = self.server.NaviSchedCacheServer()
        self.runtime.drain_error = RuntimeError("fixture drain failed")
        with self.assertRaisesRegex(RuntimeError, "fixture drain failed"):
            instance.close()
        instance.close()
        self.assertEqual(["configure", "start", "drain", "close"],
                         [c[0] for c in self.runtime.calls])

    def test_start_failure_closes_without_starting_a_drain(self):
        self.runtime.start_error = RuntimeError("fixture start failed")
        with self.assertRaisesRegex(RuntimeError, "fixture start failed"):
            self.server.NaviSchedCacheServer()
        self.assertEqual(["configure", "start", "close"], [c[0] for c in self.runtime.calls])

    def test_migration_has_no_overall_timeout_configuration_or_argument(self):
        with patch.dict(os.environ, {"NAVI_SCHED_CACHE_MIGRATION_TIMEOUT_MS": "1"}, clear=True):
            cfg = self.Config.from_env()
        cfg.validate()
        self.assertNotIn("migration_timeout_ms", asdict(cfg))
        instance = self.server.NaviSchedCacheServer()
        with self.assertRaises(TypeError):
            instance.drain(100)
        self.assertFalse(any(c[0] == "drain" for c in self.runtime.calls))

    def test_all_catchable_exit_signals_block_before_native_start(self):
        expected = {signal.SIGUSR1, signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT}
        calls = []
        owner = self
        class FakeServer:
            def __init__(self):
                calls.append("start")
            port = 4321
            def close(self):
                calls.append("close")
        def mask(how, signals):
            calls.append(("mask", how, signals))
            return {signal.SIGTERM}
        def wait(signals):
            owner.assertEqual(expected, signals)
            calls.append("sigwait")
            return signal.SIGUSR1
        with patch.object(self.server, "NaviSchedCacheServer", FakeServer), \
                patch.object(self.server.signal, "pthread_sigmask", mask), \
                patch.object(self.server.signal, "sigwait", wait), \
                patch.object(sys, "argv", ["navi_sched.cache.server"]):
            self.server.main()
        self.assertEqual(("mask", signal.SIG_BLOCK, expected), calls[0])
        self.assertEqual(["start", "sigwait", "close"], calls[1:4])
        self.assertEqual(("mask", signal.SIG_SETMASK, {signal.SIGTERM}), calls[4])


if __name__ == "__main__":
    unittest.main()
