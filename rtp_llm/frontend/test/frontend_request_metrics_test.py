import unittest
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.frontend.frontend_request_metrics import FrontendRequestMetrics
from rtp_llm.metrics import GaugeMetrics
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    FrontendBeamMetrics,
    FrontendMetricFrame,
    GenerateOutput,
    GenerateOutputs,
)


class _MetricSink:
    def __init__(self):
        self.calls = []

    def report(self, metric, value=1, tags=None):
        self.calls.append((metric, value, tags or {}))

    def values(self, metric):
        return [
            value for called_metric, value, _ in self.calls if called_metric == metric
        ]


def _response(response, **aux):
    return SimpleNamespace(response=response, aux_info=aux)


def _batch_response(*responses):
    return SimpleNamespace(response_batch=list(responses))


class FrontendRequestMetricsTest(unittest.TestCase):
    def setUp(self):
        self.sink = _MetricSink()
        self.metrics = FrontendRequestMetrics(
            self.sink, clock=lambda: 1.0, enabled=True
        )

    def begin(self, *, streaming=True, priority="0"):
        return self.metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=streaming,
            priority=priority,
        )

    def test_batch_metrics_visit_each_unit_linearly(self):
        from rtp_llm.frontend import frontend_request_metrics as module

        state = self.begin(streaming=False)
        count = 256
        with patch.object(
            module, "_tps_counters", wraps=module._tps_counters
        ) as counters:
            with patch.object(
                module, "_merge_snapshots", wraps=module._merge_snapshots
            ) as merge:
                for unit in range(count):
                    frame = {
                        "_frontend_metric_unit_id": unit,
                        "frontend_input_len": 32,
                        "frontend_output_len": 1,
                        "context_token_num": 32,
                        "context_token_num_with_cache": 32,
                        "context_execute_time_us": 100,
                        "context_execute_time_with_cache_us": 100,
                        "_frontend_output_batch_size": 1,
                    }
                    state.observe_tps(frame)
                    state.observe(frame)
                state.finish()
                # Bound total traversal work, including the final report.
                self.assertLessEqual(counters.call_count, 2 * count)
                self.assertLessEqual(merge.call_count, 2)
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_LENGTH_METRIC),
            [32 * count],
        )

    def test_stale_unit_counters_do_not_hide_another_units_progress(self):
        for raw_backend in (False, True):
            with self.subTest(raw_backend=raw_backend):
                sink = _MetricSink()
                metrics = FrontendRequestMetrics(sink, clock=lambda: 1.0, enabled=True)
                state = metrics.begin(
                    rank_id="0", server_id="1", source="test", streaming=True
                )
                observe = state.observe_tps if raw_backend else state.observe
                for unit, tokens in ((0, 100), (0, 50), (1, 60)):
                    observe(
                        {
                            "_frontend_metric_unit_id": unit,
                            "response": "tokens",
                            "aux_info": {"input_len": 10, "output_len": tokens},
                            "generate_token_num": tokens,
                            "context_token_num": tokens,
                            "context_execute_time_us": 1000,
                        }
                    )
                if raw_backend:
                    state.observe(
                        _batch_response(
                            _response("tokens", input_len=10, output_len=50),
                            _response("tokens", input_len=10, output_len=60),
                        )
                    )
                state.finish(now_ms=1100)
                self.assertEqual(
                    sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC), [160.0]
                )
                self.assertEqual(
                    sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
                    [80_000.0],
                )
                # Visible output/beam counts can shrink independently of the
                # engine's cumulative executed-token counters.
                self.assertEqual(
                    sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC), [110]
                )

    def test_request_started_during_warmup_remains_disabled_after_ready(self):
        self.sink.is_reporting_enabled = False
        self.sink.reporting_start_time = None
        warmup = self.begin()
        self.assertFalse(warmup.enabled)
        warmup.observe_tps({"generate_token_num": 100})
        self.sink.is_reporting_enabled = True
        self.sink.reporting_start_time = 1.0
        serving = self.begin()
        warmup.observe_tps(
            {"generate_token_num": 200, "frontend_sp_tpot_samples": [(1, 999_000)]}
        )
        warmup.observe(_response("warmup", input_len=100, output_len=200))
        warmup.finish(now_ms=2000)
        self.assertEqual(self.metrics._active_requests, 1)
        serving.observe_tps({"generate_token_num": 4})
        serving.finish(now_ms=2000)
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_REQUEST_RT_MS_METRIC), [1000.0]
        )
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC), [4.0]
        )
        self.assertEqual(self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC), [])
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_CONCURRENCY_METRIC), [1, 0]
        )

    def test_disabled_reporting_discards_pending_window_and_unmatched_context(self):
        for flush_window in (False, True):
            with self.subTest(flush_window=flush_window):
                sink = _MetricSink()
                sink.is_reporting_enabled = True
                sink.reporting_start_time = 1.0
                metrics = FrontendRequestMetrics(sink, clock=lambda: 1.0, enabled=True)
                state = metrics.begin(
                    rank_id="0", server_id="1", source="test", streaming=True
                )
                state.observe_tps({"generate_token_num": 100, "context_token_num": 100})
                sink.calls.clear()
                sink.is_reporting_enabled = False
                if flush_window:
                    metrics._report_tps_window()
                else:
                    state.observe_tps(
                        {"generate_token_num": 200, "context_token_num": 200}
                    )
                self.assertEqual(sink.calls, [])
                self.assertEqual(metrics._pending_tps.output_tokens, 0)
                self.assertEqual(metrics._pending_tps.input_tokens, 0)
                state.finish(now_ms=2000)
                self.assertEqual(sink.calls, [])
                self.assertEqual(metrics._active_requests, 0)

    def test_first_serving_tps_window_starts_at_readiness(self):
        clock = [0.0]
        sink = _MetricSink()
        sink.is_reporting_enabled = False
        sink.reporting_start_time = None
        metrics = FrontendRequestMetrics(sink, clock=lambda: clock[0], enabled=True)
        clock[0] = 5.0
        metrics._report_tps_window()
        clock[0] = 10.0
        sink.is_reporting_enabled = True
        sink.reporting_start_time = 9.0
        state = metrics.begin(rank_id="0", server_id="1", source="test", streaming=True)
        state.observe_tps({"generate_token_num": 10})
        clock[0] = 11.0
        metrics._report_tps_window()
        self.assertEqual(
            sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC), [5.0]
        )
        state.finish()

    def test_engine_tpot_samples_are_converted_once_per_backend_attempt(self):
        state = self.begin()
        frame = {
            "_frontend_metric_unit_id": 0,
            "_frontend_metric_attempt": 0,
            "frontend_sp_tpot_samples": [(1, 1600.0), (2, 2400.0)],
        }
        state.observe_tps(frame)
        state.observe_tps(frame)
        state.observe_tps({**frame, "frontend_sp_tpot_samples": [(2, 2400), (3, 800)]})
        # A retry or a different batch item has its own engine sample sequence.
        state.observe_tps({**frame, "_frontend_metric_attempt": 1})
        state.observe_tps({**frame, "_frontend_metric_unit_id": 1})
        state.finish(now_ms=9000)
        state.observe_tps({**frame, "frontend_sp_tpot_samples": [(4, 99000)]})
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC),
            [1.6, 2.4, 0.8, 1.6, 2.4, 1.6, 2.4],
        )
        for metric, _, tags in self.sink.calls:
            if metric == GaugeMetrics.FRONTEND_TPOT_MS_METRIC:
                self.assertEqual(tags, {"rank_id": "0", "server_id": "1"})

    def test_invalid_tpot_sample_does_not_drop_valid_samples_or_tps(self):
        state = self.begin()
        state.observe_tps(
            {
                "frontend_sp_tpot_samples": [
                    (99, float("nan")),
                    (100, float("inf")),
                    (1, -1),
                    (1, 1000),
                    ("invalid", 2000),
                    None,
                    (float("inf"), 1),
                    (2, 3000),
                ],
                "frontend_input_len": 20,
                "frontend_output_len": 3,
                "generate_token_num": 2,
            }
        )
        state.finish(now_ms=1100)
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC), [1.0, 3.0]
        )
        self.assertEqual(
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC), [2.0]
        )

    def test_request_priority_is_resolved_without_changing_container_tags(self):
        state = self.begin(priority="70")
        state.set_priority("80")
        state.finish(now_ms=1100)
        rt_tags = [
            tags
            for metric, _, tags in self.sink.calls
            if metric == GaugeMetrics.FRONTEND_REQUEST_RT_MS_METRIC
        ]
        self.assertEqual(
            rt_tags,
            [
                {
                    "rank_id": "0",
                    "server_id": "1",
                    "source": "test",
                    "streaming": "true",
                    "priority": "80",
                }
            ],
        )
        concurrency_tags = [
            tags
            for metric, _, tags in self.sink.calls
            if metric == GaugeMetrics.FRONTEND_CONCURRENCY_METRIC
        ]
        self.assertTrue(
            all(tags == {"rank_id": "0", "server_id": "1"} for tags in concurrency_tags)
        )

    def test_reports_container_tps_lengths_cache_and_latency(self):
        state = self.begin()
        state.observe(
            _response(
                "first",
                input_len=100,
                output_len=10,
                reuse_len=40,
                iter_count=4,
                # Prefill has completed before the first output frame, so its
                # cumulative token/time counters are already final here.
                context_execute_time_us=100_000,
                context_execute_time_with_cache_us=50_000,
                generate_execute_time_us=90_000,
            ),
            now_ms=1100,
        )
        state.observe(
            _response(
                "rest",
                input_len=100,
                output_len=20,
                reuse_len=40,
                iter_count=8,
                context_execute_time_us=100_000,
                context_execute_time_with_cache_us=50_000,
                generate_execute_time_us=190_000,
            ),
            now_ms=1300,
        )
        state.finish(now_ms=1500)

        self.assertEqual(
            [2000.0],
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [600.0],
            self.sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [19.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [19.0],
            self.sink.values(GaugeMetrics.FRONTEND_NONCACHE_OUTPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [40.0], self.sink.values(GaugeMetrics.FRONTEND_CACHE_HIT_RATIO_METRIC)
        )
        self.assertEqual(
            [100.0], self.sink.values(GaugeMetrics.FRONTEND_TTFT_MS_METRIC)
        )
        self.assertEqual([], self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC))
        self.assertEqual(
            [10],
            self.sink.values(
                GaugeMetrics.FRONTEND_STREAM_FIRST_OUTPUT_TOKEN_LENGTH_METRIC
            ),
        )

    def test_tool_call_buffering_counts_all_tokens_in_first_payload(self):
        state = self.begin()
        state.observe(
            _response(
                "",
                input_len=10,
                output_len=8,
                reuse_len=0,
                iter_count=3,
            ),
            now_ms=1050,
        )
        state.observe(
            _response(
                "complete tool call",
                input_len=10,
                output_len=25,
                reuse_len=0,
                iter_count=7,
            ),
            now_ms=1200,
        )
        state.finish(now_ms=1300)

        self.assertEqual(
            [25],
            self.sink.values(
                GaugeMetrics.FRONTEND_STREAM_FIRST_OUTPUT_TOKEN_LENGTH_METRIC
            ),
        )
        self.assertEqual(
            [200.0], self.sink.values(GaugeMetrics.FRONTEND_TTFT_MS_METRIC)
        )

    def test_nonstream_side_channel_reports_ttft_and_does_not_invent_tpot(self):
        state = self.begin(streaming=False)
        self.metrics._clock = lambda: 1.1
        state.observe_tps(
            FrontendMetricFrame.from_output(
                GenerateOutputs(
                    generate_outputs=[
                        GenerateOutput(
                            aux_info=AuxInfo(
                                input_len=90,
                                output_len=1,
                                reuse_len=20,
                                cost_time=100,
                                first_token_cost_time=100,
                            )
                        )
                    ],
                    frontend_input_len=100,
                    frontend_generate_token_num=0,
                ),
                attempt=0,
            )
        )
        # The only public non-streaming response arrives after generation is
        # complete. Its client-visible prompt length remains 90.
        state.observe(
            _response(
                "complete",
                input_len=90,
                output_len=11,
                reuse_len=20,
            ),
            now_ms=1400,
        )
        state.finish(now_ms=1500)

        self.assertEqual(
            [100.0], self.sink.values(GaugeMetrics.FRONTEND_TTFT_MS_METRIC)
        )
        self.assertEqual([], self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC))
        self.assertEqual(
            [100], self.sink.values(GaugeMetrics.FRONTEND_INPUT_LENGTH_METRIC)
        )

    def test_private_beam_summary_preserves_metrics_with_hidden_public_aux(self):
        state = self.begin(streaming=False)
        self.metrics._clock = lambda: 1.100
        state.observe_tps(FrontendMetricFrame.from_output(GenerateOutputs(
            frontend_input_len=500,
            frontend_output_len=12,
            frontend_generate_token_num=7,
            frontend_context_token_num=420,
            frontend_context_token_num_with_cache=500,
            frontend_context_execute_time_us=100_000,
            frontend_context_execute_time_with_cache_us=100_000,
            frontend_beam_metrics=FrontendBeamMetrics(80, 4, 90_000, 40_000, 3),
        ), attempt=0, unit_id=0))
        state.observe(_response("done"), now_ms=1190)
        state.finish(now_ms=1200)
        self.assertEqual(self.sink.values(GaugeMetrics.FRONTEND_TTFT_MS_METRIC), [50.0])
        self.assertEqual(self.sink.values(GaugeMetrics.FRONTEND_INPUT_LENGTH_METRIC), [500])
        self.assertEqual(self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC), [12])
        self.assertEqual(self.sink.values(GaugeMetrics.FRONTEND_CACHED_TOKEN_LENGTH_METRIC), [80])
        self.assertEqual(state._first_output_len, 4)
        self.assertEqual(state._last_tps_counters.output_tokens, 7)
        self.assertEqual(state._last_tps_counters.input_tokens, 420)

    def test_nonstream_final_side_channel_frame_recovers_first_token_time(self):
        for cost_ms, first_token_ms, expected_ttft in (
            (400, 100, 100.0),
            (400.25, 100.75, 100.5),
        ):
            with self.subTest(cost_ms=cost_ms):
                sink = _MetricSink()
                metrics = FrontendRequestMetrics(sink, clock=lambda: 1.0, enabled=True)
                state = metrics.begin(
                    rank_id="0", server_id="1", source="test", streaming=False
                )
                metrics._clock = lambda: 1.4
                aux = AuxInfo(
                    input_len=90,
                    output_len=11,
                    reuse_len=20,
                    cost_time=cost_ms,
                    first_token_cost_time=first_token_ms,
                )
                # An old backend only sends its terminal response. Production
                # AuxInfo stores elapsed and first-token times in milliseconds.
                state.observe_tps(
                    FrontendMetricFrame.from_output(
                        GenerateOutputs(
                            generate_outputs=[
                                GenerateOutput(aux_info=aux, finished=True)
                            ]
                        ),
                        attempt=0,
                    )
                )
                state.observe(
                    SimpleNamespace(response="complete", aux_info=aux), now_ms=1400
                )
                state.finish(now_ms=1500)
                self.assertEqual(
                    [expected_ttft], sink.values(GaugeMetrics.FRONTEND_TTFT_MS_METRIC)
                )
                self.assertEqual([], sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC))
                self.assertEqual(
                    [25.0], sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC)
                )

    def test_private_output_length_does_not_change_public_length_semantics(self):
        state = self.begin(streaming=False)
        self.metrics._clock = lambda: 1.1
        state.observe_tps(
            {
                "aux_info": [{"output_len": 1}],
                "frontend_output_len": 3,
                "_frontend_output_batch_size": 1,
            }
        )
        # The legacy public AuxInfo may count padded rows and report 4.
        state.observe(_response("complete", output_len=4), now_ms=1400)
        state.finish(now_ms=1500)

        self.assertEqual(
            [3], self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC)
        )
        self.assertEqual([], self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC))

    def test_speculative_metrics_match_backend_formula(self):
        state = self.begin()
        state.observe(
            _response(
                "tokens",
                input_len=20,
                output_len=10,
                reuse_len=0,
                speculative_verify_rounds=3,
                speculative_accepted_token_num=9,
                speculative_proposed_draft_tokens=12,
            ),
            now_ms=1100,
        )
        state.finish(now_ms=1200)

        self.assertEqual(
            [3.0],
            self.sink.values(
                GaugeMetrics.FRONTEND_SPECULATIVE_AVG_ACCEPT_LENGTH_METRIC
            ),
        )
        self.assertEqual(
            [0.5],
            self.sink.values(GaugeMetrics.FRONTEND_SPECULATIVE_ACCEPT_RATE_METRIC),
        )

    def test_speculative_tps_uses_accepted_token_counter(self):
        state = self.begin()
        state.observe(
            _response(
                "tokens",
                input_len=20,
                output_len=5,
                reuse_len=0,
                speculative_verify_rounds=2,
                speculative_accepted_token_num=6,
                speculative_proposed_draft_tokens=8,
                generate_execute_time_us=40_000,
            ),
            now_ms=1100,
        )
        state.finish(now_ms=1200)

        # Match MTP's rtp_llm_generate_tps numerator. output_len - 1 would
        # report 4 tokens in this window, while the authoritative count is 6.
        self.assertEqual(
            [6.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_repeated_sequence_aux_does_not_duplicate_stream_counters(self):
        state = self.begin()
        repeated_counters = {
            "input_len": 10,
            "reuse_len": 2,
            "context_execute_time_us": 20_000,
            "context_execute_time_with_cache_us": 10_000,
            "generate_execute_time_us": 100_000,
            "speculative_verify_rounds": 3,
            "speculative_accepted_token_num": 9,
            "speculative_proposed_draft_tokens": 12,
        }
        state.observe(
            SimpleNamespace(
                response="tokens",
                aux_info=[
                    SimpleNamespace(output_len=5, **repeated_counters),
                    SimpleNamespace(output_len=6, **repeated_counters),
                ],
            ),
            now_ms=1100,
        )
        state.finish(now_ms=1200)

        self.assertEqual(
            [1000.0],
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [400.0],
            self.sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [9.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [3.0],
            self.sink.values(
                GaugeMetrics.FRONTEND_SPECULATIVE_AVG_ACCEPT_LENGTH_METRIC
            ),
        )
        self.assertEqual(
            [0.5],
            self.sink.values(GaugeMetrics.FRONTEND_SPECULATIVE_ACCEPT_RATE_METRIC),
        )

    def test_finish_is_idempotent_and_concurrency_returns_to_zero(self):
        state = self.begin()
        state.finish(now_ms=1100)
        state.finish(now_ms=1200)

        self.assertEqual(
            [1, 0], self.sink.values(GaugeMetrics.FRONTEND_CONCURRENCY_METRIC)
        )
        self.assertEqual(
            [100.0], self.sink.values(GaugeMetrics.FRONTEND_REQUEST_RT_MS_METRIC)
        )

    def test_observer_failure_is_isolated_from_inference(self):
        class _BrokenResponse:
            @property
            def response_batch(self):
                raise RuntimeError("broken aux info")

        state = self.begin()
        with self.assertLogs(level="ERROR"):
            state.observe(_BrokenResponse())
            state.observe_tps(_BrokenResponse())
        state.finish(now_ms=1100)

        self.assertEqual(
            [100.0], self.sink.values(GaugeMetrics.FRONTEND_REQUEST_RT_MS_METRIC)
        )

    def test_batch_keeps_completed_units_and_reports_each_prompt_once(self):
        state = self.begin()
        state.observe(
            _batch_response(
                _response(
                    "first done",
                    input_len=100,
                    output_len=100,
                    reuse_len=40,
                    context_execute_time_us=100_000,
                    generate_execute_time_us=990_000,
                ),
                _response(
                    "second partial",
                    input_len=200,
                    output_len=10,
                    reuse_len=50,
                    context_execute_time_us=100_000,
                    generate_execute_time_us=90_000,
                ),
            ),
            now_ms=1100,
        )
        # FrontendWorker replaces a completed incremental batch item with an
        # empty response while the remaining item continues.
        state.observe(
            _batch_response(
                _response(""),
                _response(
                    "second done",
                    input_len=200,
                    output_len=20,
                    reuse_len=50,
                    context_execute_time_us=100_000,
                    generate_execute_time_us=190_000,
                ),
            ),
            now_ms=1200,
        )
        state.finish(now_ms=1300)

        self.assertEqual(
            [1500.0],
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [1050.0],
            self.sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [118.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [300], self.sink.values(GaugeMetrics.FRONTEND_INPUT_LENGTH_METRIC)
        )
        self.assertEqual(
            [120], self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC)
        )
        self.assertEqual(
            [90],
            self.sink.values(GaugeMetrics.FRONTEND_CACHED_TOKEN_LENGTH_METRIC),
        )
        self.assertEqual(
            [30.0], self.sink.values(GaugeMetrics.FRONTEND_CACHE_HIT_RATIO_METRIC)
        )

    def test_concurrency_heartbeat_repeats_current_value(self):
        heartbeat_seen = Event()

        class _HeartbeatSink(_MetricSink):
            def report(inner_self, metric, value=1, tags=None):
                super().report(metric, value, tags)
                if (
                    metric == GaugeMetrics.FRONTEND_CONCURRENCY_METRIC
                    and value == 1
                    and len(inner_self.values(metric)) >= 2
                ):
                    heartbeat_seen.set()

        sink = _HeartbeatSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=0.01,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        try:
            self.assertTrue(heartbeat_seen.wait(timeout=0.5))
        finally:
            state.finish(now_ms=1100)
            metrics.close()

    def test_heartbeat_is_deferred_until_start(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            concurrency_report_interval_s=0.01,
            enabled=True,
        )
        self.assertIsNone(metrics._heartbeat_thread)
        metrics.start()
        self.assertIsNotNone(metrics._heartbeat_thread)
        metrics.close()

    def test_metrics_default_to_disabled_without_starting_heartbeat(self):
        sink = _MetricSink()
        with patch.dict("os.environ", {}, clear=True):
            metrics = FrontendRequestMetrics(
                sink,
                concurrency_report_interval_s=0.01,
            )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        state.observe(_response("token", input_len=1, output_len=1))
        state.finish()
        metrics.close()

        self.assertFalse(metrics.enabled)
        self.assertIsNone(metrics._heartbeat_thread)
        self.assertEqual(sink.calls, [])

    def test_metrics_enablement_is_explicit(self):
        for enabled in (False, True):
            metrics = FrontendRequestMetrics(_MetricSink(), enabled=enabled)
            self.assertEqual(metrics.enabled, enabled)
            metrics.close()

    def test_container_tps_uses_ratio_of_window_sums(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            # Keep automatic reporting out of the deterministic test window.
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        first = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        second = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        first.observe(
            _response(
                "first",
                input_len=100,
                output_len=11,
                reuse_len=0,
                context_execute_time_us=100_000,
                context_execute_time_with_cache_us=100_000,
                generate_execute_time_us=100_000,
            )
        )
        second.observe(
            _response(
                "second",
                input_len=900,
                output_len=91,
                reuse_len=0,
                context_execute_time_us=300_000,
                context_execute_time_with_cache_us=300_000,
                generate_execute_time_us=300_000,
            )
        )
        try:
            first.finish(now_ms=1100)
            second.finish(now_ms=1100)
            metrics._report_tps_window()

            # Input TPS is a ratio of engine-time sums. Output TPS follows the
            # legacy one-second reporting window and therefore reports tokens.
            self.assertEqual(
                [2500.0],
                sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
            )
            self.assertEqual(
                [2500.0],
                sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
            )
            self.assertEqual(
                [100.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
        finally:
            metrics.close()

    def test_non_owner_prefill_frame_does_not_add_phantom_context_tokens(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        owner = metrics.begin(rank_id="0", server_id="1", source="test", streaming=True)
        non_owner = metrics.begin(
            rank_id="0", server_id="1", source="test", streaming=True
        )
        try:
            owner.observe_tps(
                {
                    "aux_info": [{"input_len": 100, "reuse_len": 20}],
                    "frontend_input_len": 100,
                    "context_token_num": 80,
                    "context_token_num_with_cache": 100,
                    "context_execute_time_us": 40_000,
                    "context_execute_time_with_cache_us": 50_000,
                    "_frontend_context_batch_size": 1,
                }
            )
            non_owner.observe_tps(
                {
                    "aux_info": [{"input_len": 200, "reuse_len": 50}],
                    "frontend_input_len": 200,
                    "_frontend_context_batch_size": 1,
                }
            )
            metrics._report_tps_window()

            # Only the owner carries the batch-level 100/80 token counters.
            # The non-owner's request length must not be paired with that time.
            self.assertEqual(
                [2000.0],
                sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
            )
            self.assertEqual(
                [2000.0],
                sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
            )
        finally:
            owner.finish(now_ms=1100)
            non_owner.finish(now_ms=1100)
            metrics.close()

    def test_typed_non_owner_decode_frames_do_not_recount_batch_tokens(self):
        for speculative in (False, True):
            with self.subTest(speculative=speculative):
                sink = _MetricSink()
                metrics = FrontendRequestMetrics(sink, clock=lambda: 1.0, enabled=True)
                states = [
                    metrics.begin(
                        rank_id="0", server_id="1", source="test", streaming=True
                    )
                    for _ in range(2)
                ]
                tokens_per_stream = 3 if speculative else 1
                for step in (1, 2):
                    for index, state in enumerate(states):
                        output_len = 1 + step * tokens_per_stream
                        output = GenerateOutputs(
                            generate_outputs=[
                                GenerateOutput(
                                    aux_info=AuxInfo(
                                        input_len=100,
                                        output_len=output_len,
                                        step_output_len=tokens_per_stream,
                                    )
                                )
                            ],
                            frontend_input_len=100,
                            frontend_output_len=output_len,
                            frontend_generate_token_num=(
                                2 * step * tokens_per_stream if index == 0 else None
                            ),
                            frontend_speculative_verify_rounds=(
                                step if speculative else None
                            ),
                            frontend_speculative_accepted_token_num=(
                                3 * step if speculative else None
                            ),
                        )
                        state.observe_tps(
                            FrontendMetricFrame.from_output(output, attempt=0)
                        )
                    metrics._report_tps_window()
                self.assertEqual(
                    [2.0 * tokens_per_stream] * 2,
                    sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
                )
                for state in states:
                    state.finish()

    def test_streaming_tps_is_accumulated_from_observe_deltas(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            # Manually cut deterministic windows while the request is active.
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        try:
            state.observe(
                _response(
                    "first",
                    input_len=100,
                    output_len=11,
                    reuse_len=0,
                    context_execute_time_us=100_000,
                    context_execute_time_with_cache_us=100_000,
                    generate_execute_time_us=100_000,
                )
            )
            metrics._report_tps_window()

            # The first TPS point is visible before finish().
            self.assertEqual(
                [10.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )

            state.observe(
                _response(
                    "rest",
                    input_len=100,
                    output_len=31,
                    reuse_len=0,
                    context_execute_time_us=100_000,
                    context_execute_time_with_cache_us=100_000,
                    generate_execute_time_us=300_000,
                )
            )
            metrics._report_tps_window()
            state.finish(now_ms=1100)

            # Each fixed-clock test window uses only its cumulative token delta.
            self.assertEqual(
                [10.0, 20.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
            self.assertEqual(
                [1000.0],
                sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
            )
        finally:
            metrics.close()

    def test_output_tps_uses_actual_reporting_window_duration(self):
        sink = _MetricSink()
        clock_s = [1.0]
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: clock_s[0],
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        try:
            state.observe_tps(
                {
                    "aux_info": {"generate_execute_time_us": 100_000},
                    "generate_token_num": 10,
                }
            )
            clock_s[0] = 3.0
            metrics._report_tps_window()

            # Ten tokens over an actual two-second reporting window.
            self.assertEqual(
                [5.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
        finally:
            state.finish(now_ms=3000)
            metrics.close()

    def test_repeated_snapshot_does_not_duplicate_tps_delta(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        response = _response(
            "tokens",
            input_len=100,
            output_len=11,
            reuse_len=0,
            context_execute_time_us=100_000,
            context_execute_time_with_cache_us=100_000,
            generate_execute_time_us=100_000,
        )
        try:
            state.observe(response)
            state.observe(response)
            state.finish(now_ms=1100)
            metrics._report_tps_window()

            self.assertEqual(
                [1000.0],
                sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
            )
            self.assertEqual(
                [10.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
        finally:
            metrics.close()

    def test_input_tps_waits_for_time_while_output_uses_window_tokens(self):
        state = self.begin()
        state.observe_tps(
            {
                "aux_info": {
                    "input_len": 100,
                    "output_len": 11,
                    "reuse_len": 0,
                    "context_execute_time_us": 0,
                    "context_execute_time_with_cache_us": 0,
                    "generate_execute_time_us": 0,
                }
            }
        )
        self.metrics._report_tps_window()
        self.assertEqual(
            [10.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )
        state.observe_tps(
            {
                "aux_info": {
                    "input_len": 100,
                    "output_len": 11,
                    "reuse_len": 0,
                    "context_execute_time_us": 100_000,
                    "context_execute_time_with_cache_us": 100_000,
                    "generate_execute_time_us": 100_000,
                }
            }
        )
        state.finish(now_ms=1100)

        self.assertEqual(
            [1000.0],
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [10.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_container_window_pairs_zero_time_stream_tokens_with_peer_time(self):
        first = self.begin()
        second = self.begin()
        first.observe_tps(
            {
                "aux_info": {"generate_execute_time_us": 0},
                "generate_token_num": 1,
            }
        )
        second.observe_tps(
            {
                "aux_info": {"generate_execute_time_us": 100},
                "generate_token_num": 9,
            }
        )
        first.finish(now_ms=1100)
        second.finish(now_ms=1100)

        # Both streams contribute to the same one-second token-count window;
        # a stream with zero engine time must not lose its executed token.
        self.assertEqual(
            [10.0, 0.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_backend_tps_observer_sums_all_return_sequences(self):
        state = self.begin()
        state.observe_tps(
            {
                "aux_info": [
                    {
                        "input_len": 100,
                        "output_len": 11,
                        "reuse_len": 0,
                        "context_execute_time_us": 100_000,
                        "context_execute_time_with_cache_us": 100_000,
                        "generate_execute_time_us": 400_000,
                    },
                    {
                        "input_len": 100,
                        "output_len": 91,
                        "reuse_len": 0,
                        "context_execute_time_us": 100_000,
                        "context_execute_time_with_cache_us": 100_000,
                        "generate_execute_time_us": 400_000,
                    },
                ]
            }
        )
        state.finish(now_ms=1100)

        # Decode tokens are summed per sequence: (11 - 1) + (91 - 1).
        self.assertEqual(
            [100.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_raw_private_tps_counters_are_not_advanced_by_outward_mtp_aux(self):
        state = self.begin()
        state.observe_tps(
            {
                "aux_info": {
                    "output_len": 4,
                    "speculative_verify_rounds": 1,
                    "speculative_accepted_token_num": 3,
                    "generate_execute_time_us": 200,
                },
                # The private envelope intentionally lags one MTP round, just
                # like rtp_llm_generate_tps.
                "generate_token_num": 3,
                "generate_execute_time_us": 100,
                "speculative_verify_rounds": 1,
                "speculative_accepted_token_num": 3,
                "speculative_proposed_draft_tokens": 4,
            }
        )
        state.observe(
            SimpleNamespace(
                response="visible",
                aux_info={
                    "output_len": 8,
                    "speculative_verify_rounds": 2,
                    "speculative_accepted_token_num": 8,
                    "speculative_proposed_draft_tokens": 8,
                    "generate_execute_time_us": 200,
                },
            )
        )
        state.finish(now_ms=1100)

        self.assertEqual(
            [3.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [3.0],
            self.sink.values(
                GaugeMetrics.FRONTEND_SPECULATIVE_AVG_ACCEPT_LENGTH_METRIC
            ),
        )
        self.assertEqual(
            [0.5],
            self.sink.values(GaugeMetrics.FRONTEND_SPECULATIVE_ACCEPT_RATE_METRIC),
        )

    def test_backend_tps_observer_matches_multi_sequence_context_batch(self):
        state = self.begin()
        repeated_aux = {
            "input_len": 100,
            "output_len": 1,
            "step_output_len": 1,
            "reuse_len": 20,
            "context_execute_time_us": 200_000,
            "context_execute_time_with_cache_us": 100_000,
        }
        state.observe_tps(
            {
                "aux_info": [repeated_aux, repeated_aux],
                "_frontend_context_batch_size": 2,
                "_frontend_output_batch_size": 2,
            }
        )
        state.finish(now_ms=1100)

        # NormalExecutor executes the prompt once per non-beam return sequence,
        # while request-level input length remains one prompt.
        self.assertEqual(
            [2000.0],
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [800.0],
            self.sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
        )

    def test_backend_tps_observer_handles_variable_beam_width(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )

        def observe_frame(batch_size, output_len, generate_time_us):
            state.observe_tps(
                {
                    "aux_info": [
                        {
                            "output_len": output_len,
                            "step_output_len": 1,
                            "generate_execute_time_us": generate_time_us,
                        }
                        for _ in range(batch_size)
                    ],
                    "_frontend_context_batch_size": 1,
                    "_frontend_output_batch_size": batch_size,
                }
            )

        try:
            # Prefill produces the first token and establishes a width of four;
            # it is not part of NormalExecutor's decode TPS numerator.
            observe_frame(4, 1, 0)
            # Decode executes previous widths 4, then 2, then 3. The current
            # output list widths deliberately shrink/grow to catch regressions.
            observe_frame(2, 2, 40_000)
            metrics._report_tps_window()
            observe_frame(3, 3, 60_000)
            metrics._report_tps_window()
            observe_frame(1, 4, 90_000)
            metrics._report_tps_window()
            state.finish(now_ms=1100)

            self.assertEqual(
                [4.0, 2.0, 3.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
        finally:
            metrics.close()

    def test_backend_tps_ignores_stale_variable_beam_width(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )

        def observe_frame(batch_size, output_len, generate_time_us):
            state.observe_tps(
                {
                    "aux_info": [
                        {
                            "output_len": output_len,
                            "step_output_len": 1,
                            "generate_execute_time_us": generate_time_us,
                        }
                        for _ in range(batch_size)
                    ],
                    "_frontend_output_batch_size": batch_size,
                }
            )

        try:
            observe_frame(4, 1, 0)
            observe_frame(2, 2, 40_000)
            metrics._report_tps_window()

            # A delayed frame from output position 1 must not restore width 4.
            observe_frame(4, 1, 0)
            observe_frame(3, 3, 60_000)
            metrics._report_tps_window()
            state.finish(now_ms=1100)

            self.assertEqual(
                [4.0, 2.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
        finally:
            metrics.close()

    def test_backend_tps_retry_attempts_have_independent_high_water_marks(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=10.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=False,
        )

        def observe_frame(attempt, output_len, generate_time_us):
            state.observe_tps(
                {
                    "aux_info": {
                        "output_len": output_len,
                        "step_output_len": 1,
                        "generate_execute_time_us": generate_time_us,
                    },
                    "_frontend_metric_unit_id": 0,
                    "_frontend_metric_attempt": attempt,
                    "_frontend_output_batch_size": 1,
                }
            )

        try:
            observe_frame(0, 1, 0)
            observe_frame(0, 2, 10_000)
            metrics._report_tps_window()

            # The retried backend restarts cumulative counters at zero, but
            # its real work must be added rather than hidden by attempt 0's
            # high-water mark.
            observe_frame(1, 1, 0)
            observe_frame(1, 2, 20_000)
            metrics._report_tps_window()
            state.finish(now_ms=1100)

            self.assertEqual(
                [1.0, 1.0],
                sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
            )
        finally:
            metrics.close()

    def test_nonstream_retry_uses_latest_attempt_for_lengths_and_ttft(self):
        state = self.begin(streaming=False)

        self.metrics._clock = lambda: 1.1
        state.observe_tps(
            {
                "aux_info": AuxInfo(
                    output_len=1,
                    cost_time=100,
                    first_token_cost_time=50,
                ),
                "frontend_input_len": 100,
                "frontend_output_len": 2,
                "_frontend_metric_unit_id": 0,
                "_frontend_metric_attempt": 0,
                "_frontend_output_batch_size": 1,
            }
        )

        self.metrics._clock = lambda: 1.4
        state.observe_tps(
            {
                "aux_info": AuxInfo(
                    output_len=1,
                    cost_time=100,
                    first_token_cost_time=50,
                ),
                "frontend_input_len": 100,
                "frontend_output_len": 3,
                "_frontend_metric_unit_id": 0,
                "_frontend_metric_attempt": 1,
                "_frontend_output_batch_size": 1,
            }
        )
        state.observe(_response("complete", input_len=90, output_len=3), now_ms=1450)
        state.finish(now_ms=1500)

        self.assertEqual(
            [350.0], self.sink.values(GaugeMetrics.FRONTEND_TTFT_MS_METRIC)
        )
        self.assertEqual(
            [100], self.sink.values(GaugeMetrics.FRONTEND_INPUT_LENGTH_METRIC)
        )
        self.assertEqual(
            [3], self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC)
        )

    def test_backend_units_supply_aggregate_cache_length(self):
        state = self.begin(streaming=False)
        for unit_id, input_len, output_len, reuse_len in (
            (0, 100, 2, 20),
            (1, 50, 3, 10),
        ):
            state.observe_tps(
                {
                    "aux_info": {
                        "input_len": input_len,
                        "output_len": output_len,
                        "reuse_len": reuse_len,
                    },
                    "frontend_input_len": input_len,
                    "frontend_output_len": output_len,
                    "_frontend_metric_unit_id": unit_id,
                    "_frontend_output_batch_size": 1,
                }
            )
        # DashSC's outward lifecycle snapshot carries the first phase's cache
        # length, while the private backend units cover both internal phases.
        state.observe(
            _response("complete", input_len=100, output_len=5, reuse_len=20),
            now_ms=1100,
        )
        state.finish(now_ms=1200)

        self.assertEqual(
            [150], self.sink.values(GaugeMetrics.FRONTEND_INPUT_LENGTH_METRIC)
        )
        self.assertEqual(
            [30], self.sink.values(GaugeMetrics.FRONTEND_CACHED_TOKEN_LENGTH_METRIC)
        )
        self.assertEqual(
            [20.0], self.sink.values(GaugeMetrics.FRONTEND_CACHE_HIT_RATIO_METRIC)
        )

    def test_old_backend_nonstream_final_frame_keeps_output_numerator(self):
        state = self.begin(streaming=False)
        state.observe_tps(
            {
                "aux_info": {
                    "output_len": 11,
                    "step_output_len": 11,
                    "generate_execute_time_us": 100_000,
                },
                # Production projectors include this metadata even when the
                # old backend does not support the internal side-channel.
                "_frontend_output_batch_size": 1,
                "generate_token_num": None,
            }
        )
        state.finish(now_ms=1100)

        self.assertEqual(
            [10.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_request_lengths_prefer_multi_choice_usage_over_single_aux(self):
        state = self.begin()

        def response(payload, aux_output_len, total_output_len):
            return SimpleNamespace(
                response=payload,
                aux_info={
                    "input_len": 100,
                    "output_len": aux_output_len,
                    "reuse_len": 40,
                },
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=total_output_len,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=40),
                ),
            )

        state.observe(response("first", 10, 20), now_ms=1100)
        state.observe(response("rest", 20, 120), now_ms=1300)
        state.finish(now_ms=1500)

        self.assertEqual(
            [120], self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC)
        )
        self.assertEqual([], self.sink.values(GaugeMetrics.FRONTEND_TPOT_MS_METRIC))

    def test_request_output_length_sums_independent_sequence_terminal_lengths(self):
        state = self.begin(streaming=False)
        state.observe(
            SimpleNamespace(
                response=["first", "second"],
                aux_info=[
                    {"input_len": 10, "output_len": 1, "reuse_len": 0},
                    {"input_len": 10, "output_len": 2, "reuse_len": 0},
                ],
            )
        )
        state.finish(now_ms=1100)

        self.assertEqual(
            [3], self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_LENGTH_METRIC)
        )

    def test_empty_backend_payload_uses_private_metric_envelope(self):
        state = self.begin()
        state.observe_tps(
            {
                "aux_info": [],
                "frontend_input_len": 100,
                "frontend_output_len": 11,
                "context_token_num": 80,
                "context_token_num_with_cache": 100,
                "context_execute_time_us": 40_000,
                "context_execute_time_with_cache_us": 50_000,
                "generate_token_num": 10,
            }
        )
        state.finish(now_ms=1100)

        self.assertEqual(
            [2000.0],
            self.sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [2000.0],
            self.sink.values(GaugeMetrics.FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [10.0],
            self.sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_close_flushes_last_tps_window_once(self):
        sink = _MetricSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=60.0,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        state.observe(
            _response(
                "tokens",
                input_len=100,
                output_len=11,
                reuse_len=0,
                context_execute_time_us=100_000,
                context_execute_time_with_cache_us=100_000,
                generate_execute_time_us=100_000,
            )
        )
        state.finish(now_ms=1100)

        self.assertEqual([], sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC))
        metrics.close()
        metrics.close()

        self.assertEqual(
            [1000.0],
            sink.values(GaugeMetrics.FRONTEND_INPUT_TOKEN_TPS_METRIC),
        )
        self.assertEqual(
            [10.0],
            sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )

    def test_close_waits_for_inflight_heartbeat_without_duplicate_tps(self):
        heartbeat_reporting = Event()
        release_heartbeat = Event()
        close_done = Event()

        class _BlockingSink(_MetricSink):
            def report(inner_self, metric, value=1, tags=None):
                super().report(metric, value, tags)
                if (
                    metric == GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC
                    and value > 0
                ):
                    heartbeat_reporting.set()
                    release_heartbeat.wait(timeout=1.0)

        sink = _BlockingSink()
        metrics = FrontendRequestMetrics(
            sink,
            clock=lambda: 1.0,
            concurrency_report_interval_s=0.01,
            enabled=True,
        )
        metrics.start()
        state = metrics.begin(
            rank_id="0",
            server_id="1",
            source="test",
            streaming=True,
        )
        state.observe(
            _response(
                "tokens",
                input_len=100,
                output_len=11,
                reuse_len=0,
                context_execute_time_us=100_000,
                context_execute_time_with_cache_us=100_000,
                generate_execute_time_us=100_000,
            )
        )

        def close_metrics():
            metrics.close()
            close_done.set()

        close_thread = Thread(target=close_metrics)
        try:
            self.assertTrue(heartbeat_reporting.wait(timeout=0.5))
            close_thread.start()
            self.assertFalse(close_done.wait(timeout=0.05))
            # The heartbeat has already swapped the first window and is
            # blocked in report(). This new delta must remain pending until
            # close() joins the heartbeat and performs its final flush.
            state.observe(
                _response(
                    "tail",
                    input_len=100,
                    output_len=21,
                    reuse_len=0,
                    context_execute_time_us=100_000,
                    context_execute_time_with_cache_us=100_000,
                    generate_execute_time_us=200_000,
                )
            )
            state.finish(now_ms=1100)
        finally:
            release_heartbeat.set()
            if close_thread.ident is not None:
                close_thread.join(timeout=1.0)
            else:
                state.finish(now_ms=1100)
                metrics.close()

        self.assertTrue(close_done.is_set())
        self.assertEqual(
            [10.0, 10.0],
            sink.values(GaugeMetrics.FRONTEND_OUTPUT_TOKEN_TPS_METRIC),
        )


if __name__ == "__main__":
    unittest.main()
