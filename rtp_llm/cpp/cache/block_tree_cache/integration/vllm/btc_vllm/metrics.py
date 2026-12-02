from __future__ import annotations

from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
)

_GAUGES = {
    "pool_slots": ("pool_slots", "tier", "Configured physical BTC cache slots."),
    "pool_free_slots": ("pool_free_slots", "tier", "Immediately allocatable physical BTC cache slots."),
    "pending_work": ("pending_work", "", "BTC work awaiting completion."),
    "queue_depth": ("queue_depth", "queue", "BTC tasks queued by task class."),
    "tree_nodes": ("tree_nodes", "", "Nodes in the BTC prefix tree."),
    "pending_admissions": ("pending_admissions", "", "BTC admissions awaiting a plan or binding."),
}

_COUNTERS = {
    "matched_tokens": ("matched_tokens_total", "tier", "Tokens covered by BTC match plans.", 1),
    "admissions": ("admissions_total", "outcome", "BTC admission observations by outcome.", 1),
    "transfer_batches": ("transfer_batches_total", "direction", "Completed BTC transfer attempts.", 1),
    "transfer_failures": ("transfer_failures_total", "direction", "Failed BTC transfer attempts.", 1),
    "transfer_pages": ("transfer_pages_total", "direction", "Pages in successful BTC transfers.", 1),
    "transfer_bytes": ("transfer_bytes_total", "direction", "Bytes in successful BTC transfers with known payload size.", 1),
    "transfer_duration": ("transfer_duration_seconds_total", "direction", "Time spent in completed BTC transfer attempts.", 1e-6),
    "storage_operations": ("storage_operations_total", "phase", "Completed BTC storage driver calls.", 1),
    "storage_failures": ("storage_failures_total", "phase", "Failed BTC storage driver calls.", 1),
    "storage_pages": ("storage_pages_total", "phase", "Page positions in successful BTC storage driver calls.", 1),
    "storage_duration": ("storage_duration_seconds_total", "phase", "Time spent in completed BTC storage driver calls.", 1e-6),
    "storage_unsafe_replies": ("storage_unsafe_replies_total", "", "Storage replies without proof the buffers are safe.", 1),
    "eviction_triggers": ("eviction_triggers_total", "kind", "BTC eviction triggers by source tier and reason.", 1),
    "load_joins": ("load_joins_total", "", "BTC loads that joined another in-flight load.", 1),
    "load_join_wait": ("load_join_wait_seconds_total", "", "Time spent waiting for joined BTC loads.", 1e-6),
    "insert_hard_stops": ("insert_hard_stops_total", "", "Insert attempts stopped by BTC capacity limits.", 1),
    "worker_dma": ("worker_dma_total", "kind", "BTC rank-worker jobs and DMA batches, summed across ranks.", 1),
    "worker_dma_bytes": ("worker_dma_bytes_total", "direction", "Bytes in successful BTC rank DMA jobs.", 1),
}


class BtcMetricStats(KVConnectorStats):
    def add(self, name: str, kind: str, value: int) -> None:
        kinds = self.data.setdefault("counters", {}).setdefault(name, {})
        kinds[kind] = kinds.get(kind, 0) + value

    def gauge(self, name: str, kind: str, value: int) -> None:
        self.data.setdefault("gauges", {}).setdefault(name, {})[kind] = value

    def reset(self) -> None:
        self.data.clear()

    def aggregate(self, other: BtcMetricStats) -> BtcMetricStats:
        for name, kinds in other.data.get("counters", {}).items():
            for kind, value in kinds.items():
                self.add(name, kind, value)
        for name, kinds in other.data.get("gauges", {}).items():
            for kind, value in kinds.items():
                self.gauge(name, kind, value)
        return self

    def reduce(self) -> dict[str, int | float]:
        return {
            f"{name}/{kind}" if kind else name: value * _COUNTERS[name][3]
            for name, kinds in self.data.get("counters", {}).items()
            for kind, value in kinds.items()
        }

    def is_empty(self) -> bool:
        return not self.data


class BtcPromMetrics(KVConnectorPromMetrics):
    def __init__(self, config, metric_types, labelnames, per_engine_labelvalues):
        super().__init__(config, metric_types, labelnames, per_engine_labelvalues)
        self._gauges = {
            name: (self._gauge_cls("vllm:btc_" + exported, help_text, [*labelnames, label] if label else labelnames), label)
            for name, (exported, label, help_text) in _GAUGES.items()
        }
        self._counters = {
            name: (self._counter_cls("vllm:btc_" + exported, help_text, [*labelnames, label] if label else labelnames), label, scale)
            for name, (exported, label, help_text, scale) in _COUNTERS.items()
        }

    def observe(self, transfer_stats_data, engine_idx=0):
        labels = self.per_engine_labelvalues[engine_idx]
        for name, values in transfer_stats_data.get("gauges", {}).items():
            metric, label = self._gauges[name]
            for kind, value in values.items():
                child = metric.labels(*labels, kind) if label else metric.labels(*labels)
                child.set(value)
        for name, values in transfer_stats_data.get("counters", {}).items():
            metric, label, scale = self._counters[name]
            for kind, value in values.items():
                child = metric.labels(*labels, kind) if label else metric.labels(*labels)
                child.inc(value * scale)
