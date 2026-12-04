"""H3's official conformance through VIP SDK publication and GIG discovery."""

import multiprocessing
import os
import unittest
from unittest.mock import patch

from whitemodel.checkpoint.conformance import run_backend_conformance_suite
from whitemodel.checkpoint.spi import resolve_checkpoint_backend
from navi_sched.cache.config import NaviSchedCacheServerConfig
from test_python import _server_process
from test_vip import HOST, _vip_fixture, _platform_publish


class CheckpointVipTest(unittest.TestCase):
    def test_official_h3_conformance_through_vip_and_gig(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        fixture = context.Process(target=_vip_fixture, args=(child,))
        fixture.start()
        servers = []
        domain = "navi-cache-h3-spi-" + str(os.getpid())
        try:
            self.assertTrue(parent.poll(15))
            port = parent.recv()
            with patch.dict(os.environ, {"NAVI_CACHE_TEST_VIP_PORT": str(port)}):
                for _ in range(3):
                    pipe, peer = context.Pipe()
                    config = NaviSchedCacheServerConfig(
                        vip_domain=domain, jmenv_domain=HOST, execution_reserve_bytes=16 * 1024 * 1024)
                    process = context.Process(target=_server_process, args=(peer, config))
                    process.start()
                    servers.append((process, pipe))
                    self.assertTrue(pipe.poll(30))
                    cache_port = pipe.recv()
                    self.assertGreater(cache_port, 0)
                    _platform_publish(port, domain, cache_port)
                    process.cache_port = cache_port

                os.environ.update({
                    "NAVI_SCHED_CACHE_SINGLE_WRITER": "1", "NAVI_SCHED_CACHE_VIP_DOMAIN": domain,
                    "NAVI_SCHED_CACHE_JMENV_DOMAIN": HOST, "NAVI_SCHED_CACHE_REPLICAS": "2",
                    "NAVI_SCHED_CACHE_BLOCK_BYTES": "4096", "NAVI_SCHED_CACHE_TIMEOUT_MS": "5000"})

                def factory():
                    return resolve_checkpoint_backend("navicache://vip-test/h3/spi")

                result = run_backend_conformance_suite(factory, reopen=True)
                self.assertEqual("PASS", result["status"])
                self.assertIn("recovery_after_client_reopen", result["checks_passed"])
                print({"h3_vip_gig_conformance": result}, flush=True)
                for process, pipe in servers:
                    pipe.send("stop")
                    process.join(30)
                    self.assertEqual(0, process.exitcode)
                    _platform_publish(port, domain, process.cache_port, remove=True)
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
