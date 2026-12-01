import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest import mock

from rtp_llm.aios.kmonitor.python_client.kmonitor.metrics.metric_factory import (
    MetricFactory,
)
from rtp_llm.aios.kmonitor.python_client.kmonitor.report_worker import report_worker
from rtp_llm.metrics.emb_interval_metrics import (
    EmbLatencyMetric,
    EmbNativeWriteMetric,
    EmbOutcomeMetric,
)
from rtp_llm.metrics.kmonitor_metric_reporter import (
    AccMetrics,
    GaugeMetrics,
    MetricReporter,
)
from rtp_llm.metrics.mint_slo_context import parse_mint_slo_context


class MetricReporterTest(unittest.TestCase):
    def make_reporter(self):
        backend = mock.Mock()
        backend.register_acc_metric.side_effect = lambda name, tags: (
            MetricFactory.create_metric("AccMetric", name, tags)
        )
        backend.register_gauge_metric.side_effect = lambda name, tags: (
            MetricFactory.create_metric("GaugeMetric", name, tags)
        )
        backend.register_custom_metric.side_effect = lambda metric: metric
        return MetricReporter(backend), backend

    def test_default_registration_is_unchanged_and_idempotent(self):
        reporter, backend = self.make_reporter()
        reporter.init()
        reporter.init()
        self.assertEqual(
            backend.register_acc_metric.call_args_list,
            [
                mock.call(metric.value, {})
                for metric in AccMetrics
                if metric
                not in (
                    AccMetrics.VIT_REMOTE_EMB_OPERATION_QPS_METRIC,
                    AccMetrics.VIT_REMOTE_EMB_STAGE_QPS_METRIC,
                    AccMetrics.VIT_REMOTE_EMB_STAGE_ERROR_QPS_METRIC,
                )
            ],
        )
        self.assertEqual(
            backend.register_gauge_metric.call_args_list,
            [
                mock.call(metric.value, {})
                for metric in GaugeMetrics
                if metric
                not in (
                    GaugeMetrics.VIT_EMBEDDING_CACHE_TOKENS_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_STAGE_RT_METRIC,
                    GaugeMetrics.VIT_EMBEDDING_CACHE_HIT_RT_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_GDR_LOCK_HOLD_RT_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_QUEUE_WAIT_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_READ_RT_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_WRITE_RT_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_GDR_ARENA_BYTES_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_SDK_OBJECT_BYTES_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_SDK_EFFECTIVE_SPEED_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_PAYLOAD_BYTES_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_EFFECTIVE_SPEED_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_INFLIGHT_TASKS_METRIC,
                    GaugeMetrics.VIT_REMOTE_EMB_INFLIGHT_BYTES_METRIC,
                )
            ],
        )

    def test_mint_series_render_and_reuse_counter_tags_across_flushes(self):
        reporter, _ = self.make_reporter()
        arrival = AccMetrics.QPS_METRIC
        gauges = (
            GaugeMetrics.RESPONSE_FIRST_PACKET_RT_METRIC,
            GaugeMetrics.PROMPT_CACHED_TOKEN_LENGTH,
            GaugeMetrics.PROMPT_CACHE_HIT_RATIO,
        )
        reporter.init(acc_metrics=(arrival,), gauge_metrics=gauges)
        attrs = {
            "x-dashscope-inner-request-slo-context": json.dumps(
                {
                    "v": 1,
                    "traffic": "original",
                    "request_model": "glm-5.3",
                    "request_product_form": "api",
                    "request_stream_mode": "sse",
                    "request_modality": "text",
                    "ptu_overflow": "not_applicable",
                    "request_input_token_length_bucket": "128k+",
                }
            )
        }
        for _ in range(2):
            for metadata in ((), (("x-dashscope-shadow", "true"),)):
                tags = dict(parse_mint_slo_context(attrs, metadata, "alias"))
                for metric in (arrival, *gauges):
                    reporter.report(metric, 1, tags)
            for metric in (arrival, *gauges):
                points = reporter._matic_map[metric.value].fetch_reported_data()
                self.assertEqual(len(points), 2)
                traffic = set()
                for point in points:
                    fields = (
                        report_worker.render_event(metric.value, 1, point)
                        .body.decode()
                        .split()
                    )
                    self.assertEqual(fields[0], metric.value)
                    rendered = dict(field.split("=", 1) for field in fields[3:])
                    self.assertEqual(rendered, point.tags)
                    self.assertEqual(len(rendered), 7)
                    traffic.add(rendered["traffic"])
                self.assertEqual(traffic, {"original", "replica"})

    def test_cache_tokens_tracked_before_reporter_init(self):
        reporter, backend = self.make_reporter()
        metric = reporter.embedding_cache_tokens
        self.assertEqual(metric.fetch_reported_data(), [])
        shard = mock.Mock()
        shard.resident_tokens.return_value = 7
        metric.track(shard)
        reporter.init(
            gauge_metrics=(GaugeMetrics.VIT_EMBEDDING_CACHE_TOKENS_METRIC,),
            acc_metrics=(),
            tags={"role": "vit"},
        )
        backend.register_custom_metric.assert_called_once_with(metric)
        (point,) = metric.fetch_reported_data()
        self.assertEqual((point.value, point.tags), (7, {"role": "vit"}))

    def test_workers_have_distinct_inspection_series_and_no_vit_counters(self):
        success = AccMetrics.GREENNET_SUCCESS_QPS_METRIC
        error = AccMetrics.GREENNET_ERROR_QPS_METRIC
        rt = GaugeMetrics.GREENNET_RT_METRIC
        points = []
        with mock.patch(
            "rtp_llm.aios.kmonitor.python_client.kmonitor.metrics.acc_metric.time"
        ) as clock:
            clock.time.return_value = 100.0
            workers = []
            for pid in ("1", "2"):
                reporter, _ = self.make_reporter()
                reporter.init(
                    acc_metrics=(success, error),
                    gauge_metrics=(rt,),
                    tags={"source": "greennet_worker", "worker_pid": pid},
                )
                self.assertEqual(
                    set(reporter._matic_map), {success.value, error.value, rt.value}
                )
                reporter.report(success, 1)
                reporter.report(rt, 100)
                workers.append(reporter)
            clock.time.return_value = 101.0
            for reporter in workers:
                points.extend(reporter._matic_map[success.value].fetch_reported_data())
                self.assertEqual(
                    reporter._matic_map[error.value].fetch_reported_data(), []
                )
                self.assertEqual(
                    reporter._matic_map[rt.value].fetch_reported_data()[0].tags,
                    points[-1].tags,
                )
        self.assertEqual(sum(point.value for point in points), 2.0)
        self.assertEqual({point.tags["worker_pid"] for point in points}, {"1", "2"})

    def test_emb_lifecycle_and_delivery_metrics_reach_registered_backend(self):
        reporter, _ = self.make_reporter()
        counters = (
            AccMetrics.VIT_REMOTE_EMB_CLIENT_CREATE_QPS_METRIC,
            AccMetrics.VIT_REMOTE_EMB_CLIENT_CREATE_ERROR_QPS_METRIC,
            AccMetrics.VIT_REMOTE_EMB_METADATA_QPS_METRIC,
            AccMetrics.VIT_REMOTE_EMB_RESULT_ACCEPTED_QPS_METRIC,
        )
        with mock.patch(
            "rtp_llm.aios.kmonitor.python_client.kmonitor.metrics.acc_metric.time"
        ) as clock:
            clock.time.return_value = 100.0
            reporter.init()
            for metric in counters:
                reporter.report(metric, 1, {"status": "success"})
            clock.time.return_value = 101.0
            for metric in counters:
                points = reporter._matic_map[metric.value].fetch_reported_data()
                self.assertEqual(len(points), 1)
                self.assertEqual(points[0].value, 1.0)

    def test_gdr_diagnostics_emit_failure_rate_and_sampled_lock_latency(self):
        reporter, _ = self.make_reporter()
        failure = AccMetrics.VIT_REMOTE_EMB_GDR_ACQUIRE_FAILURE_QPS_METRIC
        lock_hold = GaugeMetrics.VIT_REMOTE_EMB_GDR_LOCK_HOLD_RT_METRIC
        failure_tags = {"operation": "read", "reason": "lock_timeout"}
        hold_tags = {"operation": "write", "phase": "release"}
        with mock.patch(
            "rtp_llm.aios.kmonitor.python_client.kmonitor.metrics.acc_metric.time"
        ) as clock:
            clock.time.return_value = 100.0
            reporter.init()
            reporter.report(failure, 1, failure_tags)
            reporter.report(failure, 1, failure_tags)
            clock.time.return_value = 102.0
            failures = reporter._matic_map[failure.value].fetch_reported_data()
        self.assertEqual([(p.value, p.tags) for p in failures], [(1, failure_tags)])

        reporter.report(lock_hold, 0.015625, hold_tags)
        reporter.report(lock_hold, 0.03125, hold_tags)
        samples = reporter._matic_map[lock_hold.value].fetch_reported_data()
        self.assertEqual(
            {p.metric_name or lock_hold.value: p.value for p in samples},
            {
                lock_hold.value: 0.0234375,
                lock_hold.value + "_count": 2,
                lock_hold.value + "_sum": 0.046875,
                lock_hold.value + "_max": 0.03125,
            },
        )
        self.assertTrue(all(p.tags == hold_tags for p in samples))

    def test_remote_gauges_keep_interval_means_and_arena_watermarks(self):
        reporter, _ = self.make_reporter()
        reporter.init(tags={"worker": "a"})
        size = GaugeMetrics.VIT_REMOTE_EMB_PAYLOAD_BYTES_METRIC
        arena = GaugeMetrics.VIT_REMOTE_EMB_GDR_ARENA_BYTES_METRIC
        for operation, values in (("read", (8, 12, 40)), ("write", (4, 8))):
            for value in values:
                reporter.report(size, value, {"operation": operation})
        for stage, values in (
            ("total", (96, 128, 96)),
            ("free", (100, 15, 80)),
            ("largest_free", (72, 7, 64)),
        ):
            for value in values:
                reporter.report(arena, value, {"stage": stage})

        sizes = reporter._matic_map[size.value]
        self.assertEqual(
            [(point.tags, point.value) for point in sizes.fetch_reported_data()],
            [
                ({"worker": "a", "operation": "read"}, 20),
                ({"worker": "a", "operation": "write"}, 6),
            ],
        )
        self.assertEqual(sizes.fetch_reported_data(), [])
        capacity = reporter._matic_map[arena.value]
        self.assertEqual(
            {
                point.tags["stage"]: point.value
                for point in capacity.fetch_reported_data()
            },
            {"total": 128, "free": 15, "largest_free": 7},
        )
        reporter.report(arena, 80, {"stage": "free"})
        self.assertEqual(
            [point.value for point in capacity.fetch_reported_data()], [80]
        )

    def test_emb_stage_distribution_and_qps_use_same_samples(self):
        rt = GaugeMetrics.VIT_REMOTE_EMB_STAGE_RT_METRIC.value
        with mock.patch("rtp_llm.metrics.emb_interval_metrics.time.monotonic") as clock:
            clock.return_value = 10.0
            metric = EmbLatencyMetric(rt, {"worker": "a"})
            metric.report(
                6, {"operation": "read", "stage": "metadata", "status": "success"}
            )
            clock.return_value = 12.0
            first = metric.fetch_reported_data()
            tags = {"operation": "read", "stage": "metadata", "status": "timeout"}
            for value in (1, 5, 7):
                metric.report(value, tags)
            clock.return_value = 13.0
            second = metric.fetch_reported_data()
            clock.return_value = 14.0
            idle = metric.fetch_reported_data()
            self.assertTrue(idle)
            self.assertTrue(
                all(p.metric_name.endswith("_qps") and p.value == 0 for p in idle)
            )

        self.assertEqual(
            sum(p.value for p in first + second if p.metric_name == rt + "_count"), 4
        )
        self.assertEqual(
            sum(p.value for p in first + second if p.metric_name == rt + "_sum"), 19
        )
        bucket_name = rt + "_bucket"
        self.assertEqual(
            [
                p.value
                for p in second
                if p.metric_name == bucket_name and p.tags["le"] in ("1", "5", "+Inf")
            ],
            [1, 2, 3],
        )
        qps = AccMetrics.VIT_REMOTE_EMB_STAGE_QPS_METRIC.value
        self.assertEqual(
            [
                (p.tags["status"], p.value)
                for p in first + second
                if p.metric_name == qps and p.value
            ],
            [("success", 0.5), ("timeout", 3)],
        )
        self.assertEqual(
            [
                p.value
                for p in first + second
                if p.metric_name
                == AccMetrics.VIT_REMOTE_EMB_STAGE_ERROR_QPS_METRIC.value
            ],
            [0, 3],
        )
        rates = {
            p.tags["status"]: p.value
            for p in second
            if p.metric_name == AccMetrics.VIT_REMOTE_EMB_OPERATION_QPS_METRIC.value
        }
        self.assertEqual(rates, dict(total=3, success=0, error=3, skipped=0))
        self.assertTrue(all(p.tags["worker"] == "a" for p in first + second))

    def test_emb_object_latency_counts_the_100_ms_boundary_for_successes(self):
        for name, status, excluded in (
            (GaugeMetrics.VIT_REMOTE_EMB_READ_RT_METRIC, "hit", "miss"),
            (GaugeMetrics.VIT_REMOTE_EMB_WRITE_RT_METRIC, "success", "timeout"),
        ):
            with self.subTest(metric=name):
                reporter, _ = self.make_reporter()
                reporter.init(acc_metrics=(), gauge_metrics=(name,))
                for value in (9.0, 75.0, 100.0, 100.001, 700.0):
                    reporter.report(name, value, {"status": status})
                reporter.report(name, 1.0, {"status": excluded})
                points = reporter._matic_map[name.value].fetch_reported_data()
                buckets = {
                    p.tags["le"]: p.value
                    for p in points
                    if p.metric_name == name.value + "_bucket"
                }
                self.assertEqual(buckets["100"], 3)
                self.assertEqual(buckets["+Inf"], 5)
                self.assertEqual(buckets["1000"], 5)
                self.assertTrue(
                    all(
                        p.tags["status"] == status
                        for p in points
                        if p.metric_name == name.value + "_bucket"
                    )
                )

    def test_emb_concurrent_flush_keeps_every_outcome_and_wait_sample(self):
        qps = AccMetrics.VIT_REMOTE_EMB_OPERATION_QPS_METRIC.value
        rt = GaugeMetrics.VIT_REMOTE_EMB_QUEUE_WAIT_METRIC.value
        workers = 8
        iterations = 300
        barrier = Barrier(workers + 1)
        with mock.patch("rtp_llm.metrics.emb_interval_metrics.time.monotonic") as clock:
            clock.return_value = 0.0
            counters = EmbOutcomeMetric(qps, {})
            waits = EmbLatencyMetric(rt, {})

            def produce():
                barrier.wait(timeout=10)
                for i in range(iterations):
                    status = ("success", "error", "skipped")[i % 3]
                    counters.report(
                        1, {"operation": "read", "stage": "all", "status": status}
                    )
                    waits.report(i, {"operation": "read_transfer"})

            outcomes = []
            latencies = []
            with ThreadPoolExecutor(workers) as executor:
                futures = [executor.submit(produce) for _ in range(workers)]
                barrier.wait(timeout=10)
                for tick in range(1, 5):
                    clock.return_value = float(tick)
                    outcomes.extend(counters.fetch_reported_data())
                    latencies.extend(waits.fetch_reported_data())
                for future in futures:
                    future.result(timeout=10)
            clock.return_value = 5.0
            outcomes.extend(counters.fetch_reported_data())
            latencies.extend(waits.fetch_reported_data())
            clock.return_value = 6.0
            idle = counters.fetch_reported_data()
            self.assertEqual(len(idle), 4)
            self.assertTrue(all(p.value == 0 for p in idle))
            self.assertFalse(waits.fetch_reported_data())
        for status in ("total", "success", "error", "skipped"):
            self.assertEqual(
                sum(p.value for p in outcomes if p.tags["status"] == status),
                workers * iterations // (1 if status == "total" else 3),
            )
        self.assertEqual(
            sum(p.value for p in latencies if p.metric_name == rt + "_count"),
            workers * iterations,
        )
        self.assertEqual(
            sum(p.value for p in latencies if p.metric_name == rt + "_sum"),
            workers * sum(range(iterations)),
        )
        self.assertEqual(
            sum(
                p.value
                for p in latencies
                if p.metric_name == rt + "_bucket" and p.tags["le"] == "+Inf"
            ),
            workers * iterations,
        )

    def test_empty_selection_does_not_register_all_metrics(self):
        reporter, backend = self.make_reporter()
        reporter.init(acc_metrics=(), gauge_metrics=())
        backend.register_acc_metric.assert_not_called()
        backend.register_gauge_metric.assert_not_called()

    def test_native_write_metrics_share_python_outcome_series(self):
        prefix = "py_rtp_vit_remote_embedding_cache_"
        with mock.patch(
            "rtp_llm.metrics.emb_interval_metrics.time.monotonic", return_value=0
        ) as clock:
            metric = EmbNativeWriteMetric(prefix + "operation_qps", {"role": "vit"})
            source = mock.Mock()
            source._take_native_write_metrics.return_value = (
                2,
                4096,
                1,
                (2, 1, 3),
                (2, 1, 0, 0, 0, 1),
                (
                    (2, 70.0, 60.0, (1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)),
                    (1, 100.0, 100.0, (0,) * 11),
                    (1, 200.0, 200.0, (0,) * 11),
                ),
                2048,
            )
            metric.track(source)
            metric.track(source)
            metric.report(
                1, {"operation": "write", "stage": "total", "status": "skipped"}
            )
            metric.report(
                1, {"operation": "read", "stage": "total", "status": "success"}
            )
            clock.return_value = 2
            points = metric.fetch_reported_data()
        source._take_native_write_metrics.assert_called_once_with()
        identities = [(p.metric_name, frozenset(p.tags.items())) for p in points]
        self.assertEqual(len(identities), len(set(identities)))
        values = {
            (p.metric_name, p.tags.get("status"), p.tags.get("le")): p.value
            for p in points
            if p.metric_name != prefix + "operation_qps"
        }
        self.assertEqual(values[prefix + "write_rt", "success", None], 35.0)
        self.assertEqual(values[prefix + "write_rt_bucket", "success", "+Inf"], 2)
        self.assertEqual(values[prefix + "write_error_qps", None, None], 0.5)
        self.assertEqual(values[prefix + "payload_bytes_per_second", None, None], 1024)
        write = {
            p.tags["status"]: p.value
            for p in points
            if p.metric_name == prefix + "operation_qps"
            and p.tags["operation"] == "write"
        }
        self.assertEqual(
            write, {"total": 3.5, "success": 1.0, "error": 0.5, "skipped": 2.0}
        )

    def test_native_metrics_poll_failure_is_visible_and_sources_are_weak(self):
        import gc
        import weakref

        prefix = "py_rtp_vit_remote_embedding_cache_"
        with mock.patch(
            "rtp_llm.metrics.emb_interval_metrics.time.monotonic", return_value=0
        ) as clock:
            metric = EmbNativeWriteMetric(prefix + "operation_qps", {})
            source = mock.Mock()
            source._take_native_write_metrics.side_effect = RuntimeError("unavailable")
            metric.track(source)
            clock.return_value = 1
            points = metric.fetch_reported_data()
            self.assertEqual(
                next(
                    p.value
                    for p in points
                    if p.metric_name == prefix + "native_write_poll_error_qps"
                ),
                1,
            )
            self.assertFalse(any(p.metric_name == prefix + "write_error_qps" for p in points))
            owner = weakref.ref(source)
            del source
            gc.collect()
            self.assertIsNone(owner())
            self.assertEqual(len(metric._sources), 0)


if __name__ == "__main__":
    unittest.main()
