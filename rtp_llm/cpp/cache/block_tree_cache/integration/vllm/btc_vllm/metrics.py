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
    "pool_blocks": ("pool_blocks", ("tier", "pool", "state"), "BTC physical pool blocks by reference or allocation state."),
    "pool_block_size_bytes": ("pool_block_size_bytes", ("tier", "pool"), "Block bytes known to the native pool."),
    "evictable_candidates": ("evictable_candidates", "tier", "Current BTC eviction heap entries."),
    "transfer_in_flight": ("transfer_in_flight", ("operation", "source_tier", "target_tier"), "Native BTC copies in flight."),
    "task_queue_depth": ("task_queue_depth", ("executor", "queue"), "BTC task backlog by executor and task class."),
    "tree_nodes": ("tree_nodes", "", "Nodes in the BTC prefix tree."),
    "pending_admissions": ("pending_admissions", "", "BTC admissions awaiting a plan or binding."),
}

_EVICTION = ("tier", "group_type", "trigger")
_VICTIM = (*_EVICTION, "mode")
_TRANSFER = ("operation", "source_tier", "target_tier")
_STAGE = ("stage", "scope", *_TRANSFER, "rank", "outcome")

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
    "disk_io_bytes": ("disk_io_bytes_total", "operation", "Known BTC disk I/O bytes.", 1),
    "transfer_descriptors": ("transfer_descriptors_total", _TRANSFER, "Native BTC transfer descriptors attempted.", 1),
    "eviction_triggers_by_group": ("eviction_triggers_by_group_total", _EVICTION, "BTC eviction triggers by cache group.", 1),
    "eviction_blocks_required": ("eviction_blocks_required_total", _EVICTION, "Blocks requested for eviction.", 1),
    "eviction_blocks_scheduled": ("eviction_blocks_scheduled_total", _EVICTION, "Blocks scheduled for eviction.", 1),
    "eviction_blocks_completed": ("eviction_blocks_completed_total", (*_EVICTION, "outcome"), "BTC eviction blocks by outcome.", 1),
    "eviction_block_lifetime_us": ("eviction_block_lifetime_seconds_total", _EVICTION, "Accumulated residence time of evicted blocks.", 1e-6),
    "eviction_block_idle_us": ("eviction_block_idle_seconds_total", _EVICTION, "Accumulated idle time of evicted blocks.", 1e-6),
    "eviction_victim_calls": ("eviction_victim_calls_total", _VICTIM, "BTC victim selection calls.", 1),
    "eviction_victim_candidates": ("eviction_victim_candidates_total", _VICTIM, "Candidate counts at BTC victim selection.", 1),
    "eviction_victim_selected": ("eviction_victim_selected_total", _VICTIM, "BTC victim candidates selected.", 1),
    "eviction_victim_scanned": ("eviction_victim_scanned_total", _VICTIM, "BTC victim candidates scanned.", 1),
    "eviction_victim_duration_ns": ("eviction_victim_duration_seconds_total", _VICTIM, "Accumulated BTC victim selection time.", 1e-9),
    "eviction_victim_skipped": ("eviction_victim_skipped_total", (*_VICTIM, "reason"), "BTC eviction victim candidates skipped.", 1),
    "load_join_dependencies": ("load_join_dependencies_total", "", "In-flight dependencies joined by BTC loads.", 1),
    "reuse_samples": ("reuse_samples_total", ("tier", "group_type", "hit_kind"), "BTC block reuse observations.", 1),
    "reuse_idle_ms": ("reuse_idle_seconds_total", ("tier", "group_type", "hit_kind"), "Idle time before BTC block reuse.", 1e-3),
    "unfrozen_blocks": ("unfrozen_blocks_total", ("tier", "pool", "backend", "forced"), "BTC blocks unfrozen after safe release.", 1),
    "invariant_violations": ("invariant_violations_total", ("group_set", "type", "reason", "status"), "BTC invariant violations.", 1),
    "copy_errors": ("copy_errors_total", ("source_tier", "target_tier", "error"), "BTC copy errors by cause.", 1),
    "transfer_stage_calls": ("transfer_stage_calls_total", _STAGE, "BTC transfer stage completions.", 1),
    "transfer_stage_duration": ("transfer_stage_duration_seconds_total", _STAGE, "Accumulated BTC transfer stage time.", 1e-6),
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


def _label_names(label: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(label, tuple):
        return label
    return (label,) if label else ()


def _label_values(kind: str, label: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(label, tuple):
        return tuple(kind.split("|"))
    return (kind,) if label else ()


class BtcPromMetrics(KVConnectorPromMetrics):
    def __init__(self, config, metric_types, labelnames, per_engine_labelvalues):
        super().__init__(config, metric_types, labelnames, per_engine_labelvalues)
        self._gauges = {
            name: (self._gauge_cls("vllm:btc_" + exported, help_text, [*labelnames, *_label_names(label)]), label)
            for name, (exported, label, help_text) in _GAUGES.items()
        }
        self._counters = {
            name: (self._counter_cls("vllm:btc_" + exported, help_text, [*labelnames, *_label_names(label)]), label, scale)
            for name, (exported, label, help_text, scale) in _COUNTERS.items()
        }

    def observe(self, transfer_stats_data, engine_idx=0):
        labels = self.per_engine_labelvalues[engine_idx]
        for name, values in transfer_stats_data.get("gauges", {}).items():
            metric, label = self._gauges[name]
            for kind, value in values.items():
                child = metric.labels(*labels, *_label_values(kind, label))
                child.set(value)
        for name, values in transfer_stats_data.get("counters", {}).items():
            metric, label, scale = self._counters[name]
            for kind, value in values.items():
                child = metric.labels(*labels, *_label_values(kind, label))
                child.inc(value * scale)
