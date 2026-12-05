import io
import json
import os
import random
import time
import unittest
import urllib.error
from collections import Counter
from unittest import mock

from rtp_llm.embedding.embedding_master_client import (
    EmbeddingMasterRouter,
    EmbeddingMasterRouterConfig,
    EmbeddingWeightSnapshot,
    _default_http_fetcher,
)


class _FakeClock:
    def __init__(self, initial: float = 100.0):
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeHostService:
    def __init__(self, master_addr=None, slave_addr=None, service_available=True):
        self._master = master_addr
        self._slave = slave_addr
        self.service_available = service_available

    def get_master_addr(self):
        return self._master

    def get_slave_addr(self):
        return self._slave


class TestEmbeddingMasterClient(unittest.TestCase):
    def test_snapshot_from_dict_filters_invalid_entries(self):
        snap = EmbeddingWeightSnapshot.from_dict(
            {
                "model": "mainse_sku_relevance_llm_v2",
                "version": 7,
                "generated_at_ms": 1700000000000,
                "ttl_ms": 15000,
                "targets": [
                    {"address": "10.0.0.1:29437", "group": "mi308x", "weight": 2.21},
                    {"address": "", "weight": 1.0},
                    {"address": "10.0.0.2:29437", "weight": 0.0},
                    {"address": "10.0.0.3:29437", "weight": -1.5},
                    {"address": "10.0.0.4:29437", "weight": "bad"},
                ],
            }
        )
        self.assertEqual(snap.model, "mainse_sku_relevance_llm_v2")
        self.assertEqual(snap.version, 7)
        self.assertEqual(len(snap.targets), 1)
        self.assertEqual(snap.targets[0].address, "10.0.0.1:29437")
        self.assertAlmostEqual(snap.targets[0].weight, 2.21)

    def test_pull_304_and_last_known_good_fallback_on_master_outage(self):
        clock = _FakeClock()
        calls = []
        responses = [
            (
                200,
                {
                    "model": "m",
                    "version": 10,
                    "generated_at_ms": 1000,
                    "ttl_ms": 5000,
                    "targets": [
                        {"address": "10.0.0.1:29437", "weight": 2.0},
                        {"address": "10.0.0.2:29437", "weight": 1.0},
                    ],
                },
            ),
            (304, None),
            RuntimeError("master unreachable"),
        ]

        def fetcher(url, timeout_s):
            calls.append(url)
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        router = EmbeddingMasterRouter(
            config=EmbeddingMasterRouterConfig(
                master_addrs=("http://127.0.0.1:7001",),
                model_name="m",
            ),
            fetcher=fetcher,
            clock=clock,
            start_background=False,
        )

        # Initial 200 pull
        self.assertTrue(router.refresh_once())
        self.assertIn("model=m", calls[0])
        self.assertNotIn("since_version=", calls[0])
        self.assertEqual(router.snapshot().version, 10)

        # Second pull sends since_version=10 and accepts 304 Not Modified
        clock.advance(1.0)
        self.assertTrue(router.refresh_once())
        self.assertIn("since_version=10", calls[1])
        self.assertEqual(router.snapshot().version, 10)

        # Master outage beyond TTL retains Last-Known-Good snapshot
        clock.advance(10.0)
        self.assertFalse(router.refresh_once())
        self.assertTrue(router.has_healthy_targets())
        self.assertEqual(len(router.snapshot().targets), 2)

    def test_host_service_master_to_slave_failover(self):
        clock = _FakeClock()
        requested_urls = []

        def fetcher(url, timeout_s):
            requested_urls.append(url)
            if "10.1.0.1:7001" in url:
                raise ConnectionError("leader down")
            return (
                200,
                {
                    "model": "m",
                    "version": 2,
                    "generated_at_ms": 2000,
                    "ttl_ms": 15000,
                    "targets": [{"address": "10.0.0.9:29437", "weight": 1.5}],
                },
            )

        router = EmbeddingMasterRouter(
            config=EmbeddingMasterRouterConfig(),
            host_service=_FakeHostService(
                master_addr="10.1.0.1:7001", slave_addr="10.1.0.2:7001"
            ),
            fetcher=fetcher,
            clock=clock,
            start_background=False,
        )

        self.assertTrue(router.refresh_once())
        self.assertEqual(len(requested_urls), 2)
        self.assertIn("10.1.0.1:7001", requested_urls[0])
        self.assertIn("10.1.0.2:7001", requested_urls[1])
        self.assertEqual(router.select_target().address, "10.0.0.9:29437")

    def test_weighted_least_inflight_matches_auto_weights(self):
        clock = _FakeClock()

        def fetcher(url, timeout_s):
            return (
                200,
                {
                    "model": "mainse_sku_relevance_llm_v2",
                    "version": 1,
                    "generated_at_ms": 1000,
                    "ttl_ms": 15000,
                    "targets": [
                        {"address": "mi308x:29437", "weight": 2.21},
                        {"address": "zw810e:29437", "weight": 1.26},
                        {"address": "zw610:29437", "weight": 1.00},
                    ],
                },
            )

        router = EmbeddingMasterRouter(
            config=EmbeddingMasterRouterConfig(master_addrs=("http://127.0.0.1:7001",)),
            fetcher=fetcher,
            clock=clock,
            start_background=False,
        )
        self.assertTrue(router.refresh_once())

        # Hold concurrent requests in-flight to verify proportional allocation.
        counts = Counter()
        held = []
        for _ in range(447):
            target = router.select_target()
            router.acquire(target.address)
            held.append(target.address)
            counts[target.address] += 1
        for addr in held:
            router.release(addr)

        # Expected shares: 2.21 / 4.47 = 49.4%, 1.26 / 4.47 = 28.2%, 1.00 / 4.47 = 22.4%
        self.assertAlmostEqual(counts["mi308x:29437"] / 447.0, 2.21 / 4.47, delta=0.01)
        self.assertAlmostEqual(counts["zw810e:29437"] / 447.0, 1.26 / 4.47, delta=0.01)
        self.assertAlmostEqual(counts["zw610:29437"] / 447.0, 1.00 / 4.47, delta=0.01)

    def test_failure_cooldown_and_recovery(self):
        clock = _FakeClock()

        def fetcher(url, timeout_s):
            return (
                200,
                {
                    "model": "m",
                    "version": 1,
                    "generated_at_ms": 1000,
                    "ttl_ms": 15000,
                    "targets": [
                        {"address": "a:29437", "weight": 3.0},
                        {"address": "b:29437", "weight": 1.0},
                    ],
                },
            )

        router = EmbeddingMasterRouter(
            config=EmbeddingMasterRouterConfig(
                master_addrs=("http://127.0.0.1:7001",),
                unhealthy_cooldown_s=5.0,
            ),
            fetcher=fetcher,
            clock=clock,
            start_background=False,
        )
        router.refresh_once()

        self.assertIn(router.select_target().address, {"a:29437", "b:29437"})
        router.mark_failure("a:29437")
        # During cooldown, traffic shifts exclusively to b.
        for _ in range(20):
            self.assertEqual(router.select_target().address, "b:29437")
        # Even if both fail, selection falls back to pool instead of returning None.
        router.mark_failure("b:29437")
        self.assertIsNotNone(router.select_target())

        # After cooldown expires, a recovers and receives ~75% of idle selections.
        clock.advance(6.0)
        with mock.patch(
            "rtp_llm.embedding.embedding_master_client.random", random.Random(42)
        ):
            counts = Counter(router.select_target().address for _ in range(400))
        self.assertGreater(counts["a:29437"], counts["b:29437"])
        self.assertAlmostEqual(counts["a:29437"] / 400.0, 0.75, delta=0.06)

    def test_idle_weighted_random_avoids_low_qps_bias_and_keeps_busy_least_inflight(
        self,
    ):
        clock = _FakeClock()

        def fetcher(url, timeout_s):
            return (
                200,
                {
                    "model": "m",
                    "version": 1,
                    "generated_at_ms": 1000,
                    "ttl_ms": 15000,
                    "targets": [
                        {"address": "a:29437", "weight": 1.0431},
                        {"address": "b:29437", "weight": 0.9569},
                    ],
                },
            )

        router = EmbeddingMasterRouter(
            config=EmbeddingMasterRouterConfig(master_addrs=("http://127.0.0.1:7001",)),
            fetcher=fetcher,
            clock=clock,
            start_background=False,
        )
        self.assertTrue(router.refresh_once())

        # Low-QPS / idle pool (inflight == 0 on all targets): traffic is distributed
        # proportionally to weight instead of deterministically picking the heavier node.
        with mock.patch(
            "rtp_llm.embedding.embedding_master_client.random", random.Random(12345)
        ):
            counts = Counter(router.select_target().address for _ in range(4000))
        self.assertAlmostEqual(
            counts["a:29437"] / 4000.0, 1.0431 / 2.0, delta=0.02
        )
        self.assertAlmostEqual(
            counts["b:29437"] / 4000.0, 0.9569 / 2.0, delta=0.02
        )

        # Saturated pool (inflight >= 1 on all targets): strict weighted least-inflight.
        router.acquire("a:29437")
        router.acquire("b:29437")
        for _ in range(10):
            self.assertEqual(router.select_target().address, "a:29437")
        # Once a has higher inflight/weight score than b, b is chosen deterministically.
        router.acquire("a:29437")
        for _ in range(10):
            self.assertEqual(router.select_target().address, "b:29437")
        router.release("a:29437")
        router.release("a:29437")
        router.release("b:29437")

    def test_should_enable_env_controls(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(EmbeddingMasterRouterConfig.should_enable(None))

        with mock.patch.dict(
            os.environ, {"EMBEDDING_MASTER_ADDR": "10.0.0.1:7001"}, clear=True
        ):
            self.assertTrue(EmbeddingMasterRouterConfig.should_enable(None))
            default_cfg = EmbeddingMasterRouterConfig.from_env()
            self.assertEqual(default_cfg.master_addrs, ("http://10.0.0.1:7001",))
            self.assertEqual(default_cfg.model_name, "")
            default_router = EmbeddingMasterRouter(
                config=default_cfg, start_background=False
            )
            self.assertEqual(
                default_router._build_snapshot_url("http://10.0.0.1:7001", 0),
                "http://10.0.0.1:7001/rtp_llm/embedding/weight_snapshot",
            )
            cfg = EmbeddingMasterRouterConfig.from_env("my_model")
            self.assertEqual(cfg.model_name, "my_model")

        with mock.patch.dict(
            os.environ,
            {
                "EMBEDDING_MASTER_ADDR": "10.0.0.1:7001",
                "EMBEDDING_MASTER_MODEL_NAME": "engine_service",
            },
            clear=True,
        ):
            explicit_cfg = EmbeddingMasterRouterConfig.from_env()
            self.assertEqual(explicit_cfg.model_name, "engine_service")
            explicit_router = EmbeddingMasterRouter(
                config=explicit_cfg, start_background=False
            )
            self.assertEqual(
                explicit_router._build_snapshot_url("http://10.0.0.1:7001", 0),
                "http://10.0.0.1:7001/rtp_llm/embedding/weight_snapshot?model=engine_service",
            )

        with mock.patch.dict(
            os.environ, {"EMBEDDING_USE_MASTER_BALANCE": "1"}, clear=True
        ):
            self.assertFalse(
                EmbeddingMasterRouterConfig.should_enable(
                    _FakeHostService(service_available=False)
                )
            )
            self.assertTrue(
                EmbeddingMasterRouterConfig.should_enable(
                    _FakeHostService(
                        master_addr="10.0.0.1:7001", service_available=True
                    )
                )
            )

    def test_background_sync_200_then_304_and_default_http_fetcher(self):
        hits = []
        payload = {
            "model": "embed_v2",
            "version": 5,
            "generated_at_ms": 1700000000000,
            "ttl_ms": 15000,
            "targets": [
                {
                    "address": "10.0.0.1:29437",
                    "http_address": "10.0.0.1:29430",
                    "group": "mi308x",
                    "weight": 1.6,
                    "state": "ACTIVE",
                },
                {
                    "address": "10.0.0.2:29437",
                    "http_address": "10.0.0.2:29430",
                    "group": "zw610",
                    "weight": 0.7,
                    "state": "ACTIVE",
                },
            ],
        }

        class _FakeResp:
            def __init__(self, status: int, body: bytes):
                self.status = status
                self._body = body

            def read(self):
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=1.0):
            url = req.full_url
            hits.append(url)
            if "since_version=5" in url:
                raise urllib.error.HTTPError(
                    url, 304, "Not Modified", {}, io.BytesIO(b"")
                )
            return _FakeResp(200, json.dumps(payload).encode("utf-8"))

        router = None
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            try:
                router = EmbeddingMasterRouter(
                    config=EmbeddingMasterRouterConfig(
                        master_addrs=("http://127.0.0.1:7001",),
                        model_name="embed_v2",
                        refresh_interval_s=0.05,
                        http_timeout_s=1.0,
                    ),
                    fetcher=_default_http_fetcher,
                    start_background=True,
                )
                self.assertIsNotNone(router.snapshot())
                self.assertEqual(router.snapshot().version, 5)
                self.assertEqual(len(router.snapshot().targets), 2)
                deadline = time.monotonic() + 1.5
                while len(hits) < 2 and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertGreaterEqual(len(hits), 2)
                self.assertIn("since_version=5", hits[1])
                self.assertIn(
                    router.select_target().address,
                    {"10.0.0.1:29437", "10.0.0.2:29437"},
                )
            finally:
                if router is not None:
                    router.close()


if __name__ == "__main__":
    unittest.main()
