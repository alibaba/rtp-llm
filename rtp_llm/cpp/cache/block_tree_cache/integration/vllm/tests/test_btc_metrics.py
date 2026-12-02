from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from vllm.config import KVTransferConfig
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import TPUMultiConnector

from btc_vllm.connector import BtcTpuConnector
from btc_vllm.scheduler import BtcScheduler
from btc_vllm.torchtpu.rank_transfers import RankTransfers


class BtcMetricsTest(unittest.TestCase):
    def test_prometheus_aggregates_counters_and_replaces_gauges(self):
        registry = CollectorRegistry()
        config = SimpleNamespace(kv_transfer_config=KVTransferConfig(
            kv_connector="BtcTpuConnector", kv_role="kv_both",
            kv_connector_module_path="btc_vllm.connector",
        ))
        types = {cls: partial(cls, registry=registry) for cls in (Counter, Gauge, Histogram)}
        prom = BtcTpuConnector.build_prom_metrics(config, types, ["engine"], {0: ["0"], 1: ["1"]})
        first = BtcTpuConnector.build_kv_connector_stats()
        second = BtcTpuConnector.build_kv_connector_stats()
        first.add("matched_tokens", "host", 4)
        first.gauge("pool_free_slots", "host", 3)
        second.add("matched_tokens", "host", 5)
        second.gauge("pool_free_slots", "host", 2)
        second.add("storage_duration", "read", 250_000)
        second.gauge("pool_blocks", "HOST|0|frozen_ref", 2)
        second.add("eviction_victim_skipped", "DEVICE|full|watermark|evict|frozen", 3)
        combined = first.aggregate(second)
        prom.observe(combined.data, 1)
        self.assertEqual(registry.get_sample_value("vllm:btc_matched_tokens_total", {"engine": "1", "tier": "host"}), 9)
        self.assertEqual(registry.get_sample_value("vllm:btc_pool_free_slots", {"engine": "1", "tier": "host"}), 2)
        self.assertEqual(registry.get_sample_value("vllm:btc_storage_duration_seconds_total", {"engine": "1", "phase": "read"}), 0.25)
        self.assertIsNone(registry.get_sample_value("vllm:btc_pool_free_slots", {"engine": "0", "tier": "host"}))
        self.assertEqual(registry.get_sample_value("vllm:btc_pool_blocks", {
            "engine": "1", "tier": "HOST", "pool": "0", "state": "frozen_ref",
        }), 2)
        self.assertEqual(registry.get_sample_value("vllm:btc_eviction_victim_skipped_total", {
            "engine": "1", "tier": "DEVICE", "group_type": "full",
            "trigger": "watermark", "mode": "evict", "reason": "frozen",
        }), 3)
        combined.reset()
        self.assertTrue(combined.is_empty())

    def test_rank_dma_counts_safe_successful_spans_once(self):
        runtime = Mock()
        runtime.wait.return_value = True, True
        runtime.poll.side_effect = [(False, False), (True, True), (False, True)]
        transfers = RankTransfers(runtime, 0)
        rows = [(0, 1, 2, [(0, 0, 0, 64), (1, 0, 64, 32)])]
        self.assertIsNone(transfers.submit(1, False, rows))
        self.assertTrue(transfers.wait([1]))
        self.assertEqual(transfers.take_dma_bytes(), (96, 0))
        self.assertEqual(transfers.take_dma_bytes(), (0, 0))
        transfers.submit(2, True, rows)
        transfers.get_finished()
        self.assertEqual(transfers.take_dma_bytes(), (0, 0))
        transfers.get_finished()
        self.assertEqual(transfers.take_dma_bytes(), (0, 96))
        transfers.submit(3, True, rows)
        transfers.get_finished()
        self.assertEqual(transfers.take_dma_bytes(), (0, 0))

    def test_scheduler_accepts_an_older_cache_binding(self):
        scheduler = object.__new__(BtcScheduler)
        scheduler._metrics = BtcTpuConnector.build_kv_connector_stats()
        scheduler._native = object()
        scheduler._admissions = {}
        scheduler.pool = SimpleNamespace(num_gpu_blocks=5, get_num_free_blocks=lambda: 2)
        snapshot = scheduler.take_metrics().data
        self.assertEqual(snapshot["gauges"]["pool_slots"], {"device": 4})
        self.assertEqual(snapshot["gauges"]["pool_free_slots"], {"device": 2})

    def test_multi_connector_uses_child_exporter(self):
        registry = CollectorRegistry()
        config = SimpleNamespace(kv_transfer_config=KVTransferConfig(
            kv_connector="TPUMultiConnector", kv_role="kv_both",
            kv_connector_extra_config={"connectors": [{
                "kv_connector": "BtcTpuConnector", "kv_role": "kv_both",
                "kv_connector_module_path": "btc_vllm.connector",
            }]},
        ))
        types = {cls: partial(cls, registry=registry) for cls in (Counter, Gauge, Histogram)}
        prom = TPUMultiConnector.build_prom_metrics(config, types, ["engine"], {0: ["0"]})
        stats = BtcTpuConnector.build_kv_connector_stats()
        stats.add("worker_dma", "batches", 2)
        prom.observe({"BtcTpuConnector": stats.data}, 0)
        self.assertEqual(registry.get_sample_value("vllm:btc_worker_dma_total", {"engine": "0", "kind": "batches"}), 2)


if __name__ == "__main__":
    unittest.main()
