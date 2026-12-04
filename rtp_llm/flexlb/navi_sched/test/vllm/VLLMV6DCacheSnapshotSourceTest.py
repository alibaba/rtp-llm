import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

path = Path(__file__).parents[2] / "adapters/vllm/VLLMV6DCacheSnapshotSource.py"
spec = importlib.util.spec_from_file_location("snapshot_source", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def node(index):
    return SimpleNamespace(rpc=SimpleNamespace(base_url=f"http://127.0.0.1:{9113 + index}",
                                              session_id=f"session-{index}"))


class Bridge:
    def __init__(self):
        self.configs = []
        self.queries = []
        self.fail = False

    def create_cache_snapshot_source(self, endpoints, timeout_ms, max_bytes):
        self.configs.append((endpoints, timeout_ms, max_bytes))
        if self.fail:
            raise RuntimeError("injected creation failure")
        bridge = self

        class Source:
            def submit(self):
                query = object()
                bridge.queries.append(query)
                return query
        return Source()


class SnapshotSourceTest(unittest.TestCase):
    def test_all_pp_nodes_and_sessions_configured_once_without_python_http(self):
        bridge = Bridge()
        source = module.V6DCacheSnapshotSource(bridge)
        scheduler = SimpleNamespace(_client_context=SimpleNamespace(client=SimpleNamespace(
            _clients=[node(i) for i in range(4)])))
        first = source.submit(scheduler)
        second = source.submit(scheduler)
        self.assertIs(first, bridge.queries[0])
        self.assertIs(second, bridge.queries[1])
        self.assertEqual(1, len(bridge.configs))
        self.assertEqual(([(f"127.0.0.1:{9113+i}", f"session-{i}") for i in range(4)],
                          60_000, 64 * 1024 * 1024), bridge.configs[0])

    def test_non_pp_single_client_and_reconnect_session(self):
        bridge = Bridge()
        source = module.V6DCacheSnapshotSource(bridge)
        client = node(0)
        scheduler = SimpleNamespace(_client_context=SimpleNamespace(client=client))
        source.submit(scheduler)
        client.rpc.session_id = "reconnected"
        source.submit(scheduler)
        self.assertEqual(2, len(bridge.configs))
        self.assertEqual([("127.0.0.1:9113", "reconnected")], bridge.configs[-1][0])

    def test_waits_for_worker_handshake_without_creating_or_querying_anything(self):
        bridge = Bridge()
        source = module.V6DCacheSnapshotSource(bridge)
        scheduler = SimpleNamespace(_client_context=None)
        self.assertIsNone(source.submit(scheduler))
        scheduler._client_context = SimpleNamespace(client=SimpleNamespace(_clients=[]))
        self.assertIsNone(source.submit(scheduler))
        self.assertEqual([], bridge.configs)
        self.assertEqual([], bridge.queries)

    def test_failed_configuration_is_not_cached(self):
        bridge = Bridge()
        source = module.V6DCacheSnapshotSource(bridge)
        scheduler = SimpleNamespace(_client_context=SimpleNamespace(client=node(0)))
        bridge.fail = True
        with self.assertRaises(RuntimeError):
            source.submit(scheduler)
        self.assertIsNone(source._configuration)
        bridge.fail = False
        source.submit(scheduler)
        self.assertEqual(2, len(bridge.configs))
        self.assertEqual(1, len(bridge.queries))

    def test_invalid_endpoints_never_reach_gig(self):
        for endpoint in ["https://host:1", "http://user@host:1", "http://host:1/x",
                         "http://host:1?query", "http://host:1#fragment", "http://host:0",
                         "http://bad\nhost:1", "http://host:65536"]:
            bridge = Bridge()
            source = module.V6DCacheSnapshotSource(bridge)
            client = node(0)
            client.rpc.base_url = endpoint
            with self.assertRaises(ValueError):
                source.submit(SimpleNamespace(_client_context=SimpleNamespace(client=client)))
            self.assertEqual([], bridge.configs)
            self.assertEqual([], bridge.queries)


if __name__ == "__main__":
    unittest.main()
