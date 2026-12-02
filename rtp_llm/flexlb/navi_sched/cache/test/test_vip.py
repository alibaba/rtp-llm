"""Platform-managed VIP publication and native GIG subscription on loopback."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import multiprocessing
import os
import select
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse, urlencode
from urllib.request import build_opener, ProxyHandler

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig
from navi_sched.cache.config import NaviSchedCacheServerConfig
from test_python import _key, _server_process

HOST = "127.0.0.251"


def _vip_fixture(pipe, bootstrap_path="/vipserver/serverlist"):
    class Handler(BaseHTTPRequestHandler):
        domains = {}
        counts = {}

        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            domain = query.get("dom", [""])[0]
            self.counts[url.path] = self.counts.get(url.path, 0) + 1
            value = "ok"
            if url.path.startswith("/vipserver/serverlist"):
                if url.path != bootstrap_path:
                    self.send_error(400, "no hosts for vipserver")
                    return
                value = HOST + "\n"
            elif url.path.endswith("addIP4Dom") or url.path.endswith("remvIP4Dom"):
                hosts = self.domains.setdefault(domain, {})
                for item in query.get("ipList", [""])[0].split(","):
                    endpoint = item.split("_")[0]
                    host, port = endpoint.rsplit(":", 1)
                    if url.path.endswith("addIP4Dom"):
                        hosts[endpoint] = {"ip": host, "port": int(port), "weight": 1.0, "valid": True}
                    else:
                        hosts.pop(endpoint, None)
            elif url.path.endswith("srvAllIP") or url.path.endswith("srvIPXT"):
                value = json.dumps({"dom": domain, "hosts": list(self.domains.get(domain, {}).values()),
                                    "cacheMillis": 1000, "lastRefTime": int(time.time() * 1000),
                                    "checksum": str(time.time_ns()), "clusters": "DEFAULT"})
            elif url.path == "/fixture/state":
                value = json.dumps({"domains": self.domains, "counts": self.counts})
            elif url.path.endswith("armoryNode"):
                value = json.dumps({"msg": json.dumps({"site": "fixture"})})
            else:
                value = "{}"
            body = value.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    # The test-only connect fixture maps the SDK's fixed loopback endpoints
    # to this unprivileged port. Production artifacts never include the fixture.
    servers = [HTTPServer(("127.0.0.1", 0), Handler)]
    pipe.send(servers[0].server_port)
    while True:
        ready, _, _ = select.select(servers, [], [])
        for server in ready:
            server.handle_request()


def _platform_publish(fixture_port, domain, port, *, remove=False):
    """Test deployment controller; the storage process never publishes itself."""
    api = "remvIP4Dom" if remove else "addIP4Dom"
    query = urlencode({"dom": domain, "ipList": f"127.0.0.1:{port}_1"})
    opener = build_opener(ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{fixture_port}/vipserver/api/{api}?{query}", timeout=3) as response:
        assert response.read() == b"ok"


def _bootstrap_data_probe(pipe, config):
    # The SDK's process-global bootstrap and disk metadata cache must both be fresh.
    with tempfile.TemporaryDirectory(dir=os.environ["GET_TEMP_DATA_PATH"]) as scratch:
        os.chdir(scratch)
        try:
            with NaviSchedCacheClient(config) as writer:
                assert len(writer._nodes()) == 3
                stats = writer._runtime.discovery_stats(config.vip_domain, HOST)
                assert stats == {"registry_ok": 1, "registry_error": 0, "registry_nodes": 3,
                                 "registry_valid": 3, "gig_nodes": 3}
                assert writer.append(_key(), b"first") == 5
                assert writer.append(_key(), b"-next") == 10
            with NaviSchedCacheClient(config) as reader:
                assert reader.get(_key()) == b"first-next"
                reader.delete(_key())
                assert reader.get(_key()) is None
            pipe.send({"passed": True, "bytes_verified": 10, "diagnostics": stats})
        except Exception as error:
            pipe.send({"passed": False, "error_type": type(error).__name__,
                       "diagnostics": getattr(error, "cache_diagnostics", {})})
        finally:
            pipe.close()


def _wait_for_publication(pipe, config):
    with NaviSchedCacheClient(config) as client:
        assert not client._runtime.nodes(config.server_biz)
        started = time.monotonic()
        assert not client._runtime.wait_nodes(config.server_biz, 150)
        pipe.send(("waiting", time.monotonic() - started))
        value = client.get(_key())
        pipe.send(("read", value, len(client._nodes())))


class VipDiscoveryTest(unittest.TestCase):
    def test_cold_read_waits_for_first_usable_snapshot(self):
        ctx = multiprocessing.get_context("spawn")
        pipe, peer = ctx.Pipe()
        fixture = ctx.Process(target=_vip_fixture, args=(peer,))
        fixture.start()
        self.addCleanup(pipe.close)
        def stop(process):
            if process.is_alive():
                process.terminate()
            process.join(10)
        self.addCleanup(stop, fixture)
        self.assertTrue(pipe.poll(10))
        fixture_port = pipe.recv()
        domain = "navi-sched-cache-late-publication-" + str(os.getpid())
        with patch.dict(os.environ, {"NAVI_CACHE_TEST_VIP_PORT": str(fixture_port)}):
            parent, peer = ctx.Pipe()
            server = ctx.Process(target=_server_process, args=(peer, NaviSchedCacheServerConfig(
                vip_domain=domain, execution_reserve_bytes=16 * 1024 * 1024)))
            server.start()
            self.addCleanup(parent.close)
            self.addCleanup(stop, server)
            self.assertTrue(parent.poll(30))
            port = parent.recv()
            events, child = ctx.Pipe()
            config = NaviSchedCacheClientConfig(vip_domain=domain, jmenv_domain=HOST, discovery_timeout_ms=15000)
            reader = ctx.Process(target=_wait_for_publication, args=(child, config))
            reader.start()
            self.addCleanup(events.close)
            self.addCleanup(stop, reader)
            self.assertTrue(events.poll(20))
            label, elapsed = events.recv()
            self.assertEqual("waiting", label)
            self.assertGreaterEqual(elapsed, 0.14)
            self.assertLess(elapsed, 2)
            self.assertFalse(events.poll(0.25))
            _platform_publish(fixture_port, domain, port)
            self.assertTrue(events.poll(18))
            self.assertEqual(("read", None, 1), events.recv())
            reader.join(10)
            self.assertEqual(0, reader.exitcode)


    def test_cloud_bootstrap_original_fixed_original_fixed(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        path = "/vipserver/serverlist-ai-infra-zb"
        fixture = context.Process(target=_vip_fixture, args=(child, path))
        fixture.start()
        servers, clients = [], []
        domain = "navi-sched-cache-bootstrap-test-" + str(os.getpid())
        try:
            self.assertTrue(parent.poll(10), "VIP fixture unavailable")
            fixture_port = parent.recv()
            with patch.dict(os.environ, {"NAVI_CACHE_TEST_VIP_PORT": str(fixture_port),
                                         "VIPCLIENT_SET_SERVERLIST_PATH": path + "?nofix=1"}):
                for _ in range(3):
                    pipe, peer = context.Pipe()
                    config = NaviSchedCacheServerConfig(vip_domain=domain, execution_reserve_bytes=16 * 1024 * 1024)
                    process = context.Process(target=_server_process, args=(peer, config))
                    process.start()
                    servers.append((process, pipe))
                    self.assertTrue(pipe.poll(30), "VIP cache server failed readiness")
                    port = pipe.recv()
                    self.assertGreater(port, 0)
                    _platform_publish(fixture_port, domain, port)
                    process.cache_port = port
                config = NaviSchedCacheClientConfig(vip_domain=domain, jmenv_domain=HOST,
                                                    block_bytes=3, replicas=2, timeout_ms=5000)
                for fixed in [False, True, False, True]:
                    os.environ["VIPCLIENT_SET_SERVERLIST_PATH"] = path + "?nofix=1" if fixed else "/vipserver/serverlist"
                    pipe, peer = context.Pipe()
                    process = context.Process(target=_bootstrap_data_probe, args=(peer, config))
                    process.start()
                    clients.append((process, pipe))
                    self.assertTrue(pipe.poll(30), "bootstrap probe did not finish")
                    result = pipe.recv()
                    process.join(10)
                    self.assertEqual(0, process.exitcode)
                    self.assertEqual(fixed, result["passed"], result)
                    if fixed:
                        self.assertEqual(10, result["bytes_verified"])
                    else:
                        self.assertEqual("ConnectionError", result["error_type"])
                        self.assertEqual(-30002, result["diagnostics"]["registry_error"])
                        self.assertEqual(0, result["diagnostics"]["gig_nodes"])
        finally:
            for process, pipe in clients + servers:
                if process.is_alive():
                    process.kill()
                    process.join()
                pipe.close()
            fixture.kill()
            fixture.join()
            parent.close()

    def test_publish_subscribe_read_and_withdraw(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        fixture = context.Process(target=_vip_fixture, args=(child,))
        fixture.start()
        servers = []
        domain = "navi-sched-cache-test-" + str(os.getpid())
        try:
            self.assertTrue(parent.poll(10), "VIP fixture unavailable")
            fixture_port = parent.recv()
            os.environ["NAVI_CACHE_TEST_VIP_PORT"] = str(fixture_port)
            for _ in range(3):
                pipe, peer = context.Pipe()
                config = NaviSchedCacheServerConfig(vip_domain=domain, execution_reserve_bytes=16 * 1024 * 1024)
                process = context.Process(target=_server_process, args=(peer, config))
                process.start()
                servers.append((process, pipe))
                self.assertTrue(pipe.poll(30), "VIP cache server failed readiness")
                port = pipe.recv()
                self.assertGreater(port, 0)
                _platform_publish(fixture_port, domain, port)
                process.cache_port = port
            config = NaviSchedCacheClientConfig(vip_domain=domain, jmenv_domain=HOST,
                                                block_bytes=3, replicas=2, timeout_ms=5000)
            with NaviSchedCacheClient(config) as client:
                self.assertEqual({"registry_ok": 1, "registry_error": 0, "registry_nodes": 3,
                                  "registry_valid": 3, "gig_nodes": 3},
                                 client._runtime.discovery_stats(domain, HOST))
                self.assertEqual(3, len(client._nodes()))
                self.assertEqual(12, client.append(_key(), b"abcdefghijkl"))
            with NaviSchedCacheClient(config) as reader:
                self.assertEqual(b"abcdefghijkl", reader.get(_key()))
                reader.delete(_key())
                self.assertIsNone(reader.get(_key()))
            for process, pipe in servers:
                pipe.send("stop")
                process.join(30)
                self.assertEqual(0, process.exitcode)
                _platform_publish(fixture_port, domain, process.cache_port, remove=True)
            opener = build_opener(ProxyHandler({}))
            state = json.load(opener.open("http://127.0.0.1:" + str(fixture_port) + "/fixture/state", timeout=3))
            self.assertEqual({}, state["domains"][domain])
            self.assertEqual(3, state["counts"]["/vipserver/api/addIP4Dom"])
            self.assertEqual(3, state["counts"]["/vipserver/api/remvIP4Dom"])
            self.assertGreater(state["counts"]["/vipserver/api/srvAllIP"], 0)
        finally:
            for process, pipe in servers:
                if process.is_alive():
                    process.kill()
                    process.join()
                pipe.close()
            fixture.kill()
            fixture.join()
            parent.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
