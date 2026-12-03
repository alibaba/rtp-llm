"""Shared request instrumentation contracts without Torch or serving/native dependencies."""

import asyncio
import unittest
from unittest import mock

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rtp_llm.telemetry import RequestTimeline, stage, traced_stage, tracing
from rtp_llm.telemetry.stream_timing import (
    STREAM_TIMING_EVENT_NAME,
    StreamTimeline,
)


class RequestTimelineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tracing.reset_telemetry_for_test()
        self.exporter = InMemorySpanExporter()
        self.assertTrue(tracing.init_telemetry_for_test(self.exporter))

    def tearDown(self):
        tracing.reset_telemetry_for_test()

    def spans(self):
        tracing._provider.force_flush()
        return self.exporter.get_finished_spans()

    def test_default_timeline_and_custom_stage_names_have_no_dash_dependency(self):
        timeline = RequestTimeline()
        state = tracing.start_server_span("worker", {})
        timeline.attach(state)
        with stage("worker.decode"):
            pass
        timeline.finished("OK")
        state.finish()
        (span,) = self.spans()
        self.assertEqual(
            [event.name for event in span.events],
            [
                "rtp_llm.request_received",
                "worker.decode_started",
                "worker.decode_completed",
                "rtp_llm.request_finished",
            ],
        )

    def test_ingress_replay_and_first_token_are_per_request(self):
        timeline = RequestTimeline("test")
        timeline.query_logged()
        timeline.frame_received()
        state = tracing.start_server_span("request", {}, start_time=timeline.started_at)
        timeline.attach(state)
        timeline.attach(state)
        timeline.response_yielded(has_tokens=False, finished=False, finish_reason=0)
        timeline.response_yielded(has_tokens=True, finished=False, finish_reason=0)
        timeline.response_yielded(has_tokens=True, finished=True, finish_reason=1)
        timeline.finished("OK")
        state.finish()
        (span,) = self.spans()
        self.assertEqual(
            [e.name for e in span.events],
            [
                "test.request_received",
                "test.query_log_completed",
                "test.request_frame_received",
                "test.first_response_yielded",
                "test.first_token_response_yielded",
                "test.finished_response_yielded",
                "test.request_finished",
            ],
        )
        self.assertEqual(span.events[0].timestamp, span.start_time)
        times = [e.timestamp for e in span.events]
        self.assertEqual(times, sorted(times))
        self.assertEqual(span.events[-2].attributes["finish_reason"], 1)

    def test_stream_timing_reports_3_stages_per_window_and_catches_mid_window_stalls(
        self,
    ):
        timeline = RequestTimeline("dash_sc")
        state = tracing.start_server_span(
            "request", {}, request_start_ns=timeline.started_ns
        )
        timeline.attach(state)
        now = 0.0

        with mock.patch("rtp_llm.telemetry.stream_timing.time.monotonic") as clock:
            clock.side_effect = lambda: now
            timing = state.start_stream_timeline(1000)
            self.assertIs(timing, tracing.current_stream_timing())
            yr_tot = 0.0
            for i in range(1, 2351):
                if i == 1:
                    read_s = 5.0  # Prefill / TTFT
                    timing.first_read_s = read_s
                elif i == 420:
                    read_s = 0.8
                    timing.er_cnt += 1
                    timing.er_tot += read_s
                elif i == 1542:
                    read_s = 1.2
                    timing.er_cnt += 1
                    timing.er_tot += read_s
                else:
                    read_s = 0.01
                    timing.er_cnt += 1
                    timing.er_tot += read_s

                fp_s = 0.05 if i == 700 else 0.002
                now += read_s + fp_s
                if i == 1:
                    timing.mark_first_frame(now)

                yield_s = 0.3 if i == 1800 else 0.001
                now += yield_s
                yr_tot += yield_s
                if i % 1000 == 0:
                    timing.flush(i, i * 2, yr_tot, now=now)
                    yr_tot = 0.0

            now += 0.04
            timing.end_cnt += 1
            timing.end_tot += 0.04
            timing.close(2350, 4700, yr_tot)

        self.assertIsNone(tracing.current_stream_timing())
        state.finish()

        (span,) = self.spans()
        windows = [
            e.attributes for e in span.events if e.name == STREAM_TIMING_EVENT_NAME
        ]
        self.assertEqual(len(windows), 3)

        # Window 1: TTFT separated, engine stall #420 & frontend stall #700 visible in totals!
        w1 = windows[0]
        self.assertEqual(w1["report_interval_iterations"], 1000)
        self.assertEqual(w1["window_index"], 1)
        self.assertEqual(w1["window_start_iteration"], 1)
        self.assertEqual(w1["window_end_iteration"], 1000)
        self.assertEqual(w1["window_iterations"], 1000)
        self.assertEqual(w1["total_iterations"], 1000)
        self.assertEqual(w1["window_output_tokens"], 2000)
        self.assertEqual(w1["total_output_tokens"], 2000)
        self.assertFalse(w1["is_final"])
        self.assertAlmostEqual(w1["first_engine_read_ms"], 5000.0, places=3)
        self.assertAlmostEqual(w1["first_pull_ms"], 5002.0, places=3)
        self.assertEqual(w1["engine_read.count"], 999)
        self.assertAlmostEqual(w1["engine_read.total_ms"], 998 * 10 + 800.0, places=3)
        self.assertEqual(w1["frontend_process.count"], 999)
        self.assertAlmostEqual(
            w1["frontend_process.total_ms"], 998 * 2 + 50.0, places=3
        )
        self.assertEqual(w1["yield_resume.count"], 1000)
        self.assertAlmostEqual(w1["yield_resume.total_ms"], 1000.0, places=3)

        # Window 2: engine stall #1542 & yield_resume stall #1800 visible in totals!
        w2 = windows[1]
        self.assertEqual(w2["window_index"], 2)
        self.assertEqual(w2["window_start_iteration"], 1001)
        self.assertEqual(w2["window_end_iteration"], 2000)
        self.assertEqual(w2["window_iterations"], 1000)
        self.assertFalse(w2["is_final"])
        self.assertNotIn("first_engine_read_ms", w2)
        self.assertEqual(w2["engine_read.count"], 1000)
        self.assertAlmostEqual(w2["engine_read.total_ms"], 999 * 10 + 1200.0, places=3)
        self.assertAlmostEqual(w2["yield_resume.total_ms"], 999 * 1 + 300.0, places=3)

        # Window 3: partial tail + EOF wait.
        w3 = windows[2]
        self.assertEqual(w3["window_index"], 3)
        self.assertEqual(w3["window_start_iteration"], 2001)
        self.assertEqual(w3["window_end_iteration"], 2350)
        self.assertEqual(w3["window_iterations"], 350)
        self.assertEqual(w3["total_iterations"], 2350)
        self.assertEqual(w3["window_output_tokens"], 700)
        self.assertEqual(w3["total_output_tokens"], 4700)
        self.assertEqual(w3["engine_read_end.count"], 1)
        self.assertAlmostEqual(w3["engine_read_end.total_ms"], 40.0, places=3)
        self.assertTrue(w3["is_final"])

    def test_short_stream_emits_single_final_window(self):
        state = tracing.start_server_span("request", {}, request_start_ns=0)
        now = 0.0
        with mock.patch("rtp_llm.telemetry.stream_timing.time.monotonic") as clock:
            clock.side_effect = lambda: now
            timing = state.start_stream_timeline(1000)
            now = 0.74
            timing.close(370, 370, 0.37)
        state.finish()
        (span,) = self.spans()
        (event,) = span.events
        self.assertEqual(event.name, STREAM_TIMING_EVENT_NAME)
        attrs = event.attributes
        self.assertEqual(attrs["window_index"], 1)
        self.assertEqual(attrs["window_start_iteration"], 1)
        self.assertEqual(attrs["window_end_iteration"], 370)
        self.assertEqual(attrs["window_iterations"], 370)
        self.assertEqual(attrs["total_output_tokens"], 370)
        self.assertAlmostEqual(attrs["window_elapsed_ms"], 740.0, places=3)
        self.assertAlmostEqual(attrs["iteration_avg_ms"], 2.0, places=3)
        self.assertTrue(attrs["is_final"])

    def test_exact_boundary_emits_no_empty_tail_unless_eof_wait_recorded(self):
        for with_eof_wait in (False, True):
            with self.subTest(with_eof_wait=with_eof_wait):
                self.exporter.clear()
                state = tracing.start_server_span("request", {}, request_start_ns=0)
                now = 0.0
                with mock.patch(
                    "rtp_llm.telemetry.stream_timing.time.monotonic"
                ) as clock:
                    clock.side_effect = lambda: now
                    timing = state.start_stream_timeline(3)
                    now = 0.006
                    timing.flush(3, 3, 0.003, now=now)
                    if with_eof_wait:
                        timing.end_cnt += 1
                        timing.end_tot += 0.025
                        now += 0.025
                    timing.close(3, 3, 0.0)
                state.finish()
                (span,) = self.spans()
                windows = [
                    e.attributes
                    for e in span.events
                    if e.name == STREAM_TIMING_EVENT_NAME
                ]
                if not with_eof_wait:
                    self.assertEqual(len(windows), 1)
                    self.assertEqual(windows[0]["window_iterations"], 3)
                    self.assertFalse(windows[0]["is_final"])
                else:
                    self.assertEqual(len(windows), 2)
                    self.assertEqual(windows[0]["window_iterations"], 3)
                    self.assertEqual(windows[1]["window_iterations"], 0)
                    self.assertTrue(windows[1]["is_final"])
                    self.assertAlmostEqual(
                        windows[1]["engine_read_end.total_ms"], 25.0, places=3
                    )

    def test_empty_stream_emits_no_window_event(self):
        state = tracing.start_server_span("request", {})
        state.start_stream_timeline(10).close()
        state.finish()
        (span,) = self.spans()
        self.assertEqual(span.events, ())

    def test_exit_while_suspended_in_yield_records_yield_resume_and_flushes(self):
        state = tracing.start_server_span("request", {}, request_start_ns=0)
        now = 0.0
        with mock.patch("rtp_llm.telemetry.stream_timing.time.monotonic") as clock:
            clock.side_effect = lambda: now
            timing = state.start_stream_timeline(10)
            now = 0.053
            timing.close(1, 1, 0.05)
        state.finish()
        (span,) = self.spans()
        (event,) = span.events
        self.assertEqual(event.attributes["yield_resume.count"], 1)
        self.assertAlmostEqual(event.attributes["yield_resume.total_ms"], 50.0, places=3)
        self.assertTrue(event.attributes["is_final"])

    def test_report_interval_must_be_a_positive_integer(self):
        for invalid in (0, -1, True, False, 1.5, "1000"):
            with self.subTest(interval=invalid):
                with self.assertRaises(ValueError):
                    StreamTimeline(0, report_interval_iterations=invalid)

    def test_stream_timing_disabled_without_recording_span_and_on_reentry(self):
        state = tracing.start_server_span("request", {})
        outer = state.start_stream_timeline(10)
        self.assertIsNotNone(outer)
        self.assertIsNone(state.start_stream_timeline(10))
        self.assertIs(tracing.current_stream_timing(), outer)
        outer.close()
        self.assertIsNone(tracing.current_stream_timing())
        state.finish()
        self.assertIsNone(state.start_stream_timeline(10))

        unsampled = tracing.RequestTraceState(
            server_span=mock.Mock(is_recording=mock.Mock(return_value=False)),
            server_context=None,
        )
        self.assertIsNone(unsampled.start_stream_timeline(10))

    def test_stream_timing_export_failure_is_fail_open(self):
        state = mock.Mock()
        state.add_event.side_effect = RuntimeError("exporter error")
        timeline = StreamTimeline(0, report_interval_iterations=1, state=state)
        timeline.flush(1, 1, 0.002, now=0.003)
        self.assertEqual(state.add_event.call_count, 1)

    def test_sync_stage_preserves_result_and_reports_failure_without_payload(self):
        state = tracing.start_server_span("request", {})
        error = ValueError("private prompt")

        @traced_stage("test.parse")
        def parse(value):
            if value is error:
                raise error
            return value

        value = object()
        self.assertIs(parse(value), value)
        with self.assertRaises(ValueError) as caught:
            parse(error)
        self.assertIs(caught.exception, error)
        state.finish()
        (span,) = self.spans()
        self.assertEqual(
            [e.name for e in span.events],
            [
                "test.parse_started",
                "test.parse_completed",
                "test.parse_started",
                "test.parse_failed",
            ],
        )
        self.assertEqual(span.events[-1].attributes["error.type"], "ValueError")
        self.assertNotIn("private", str(span.events))

    async def test_async_cancellation_records_failure_and_reraises_same_exception(self):
        state = tracing.start_server_span("request", {})
        error = asyncio.CancelledError()

        @traced_stage("test.grammar")
        async def validate():
            await asyncio.sleep(0)
            raise error

        with self.assertRaises(asyncio.CancelledError) as caught:
            await validate()
        self.assertIs(caught.exception, error)
        state.finish()
        (span,) = self.spans()
        self.assertEqual(
            [e.name for e in span.events],
            [
                "test.grammar_started",
                "test.grammar_failed",
            ],
        )

    async def test_concurrent_requests_keep_timeline_and_stage_events_separate(self):
        @traced_stage("test.parse")
        async def parse():
            await asyncio.sleep(0)

        async def request(name):
            timeline = RequestTimeline("test")
            state = tracing.start_server_span(name, {}, start_time=timeline.started_at)
            timeline.attach(state)
            await parse()
            timeline.response_yielded(has_tokens=True, finished=True, finish_reason=1)
            state.finish()

        await asyncio.gather(request("first"), request("second"))
        spans = self.spans()
        self.assertEqual(len(spans), 2)
        self.assertNotEqual(spans[0].context.trace_id, spans[1].context.trace_id)
        for span in spans:
            self.assertEqual(len(span.events), 6)
            self.assertEqual(
                sum(
                    e.name.endswith("first_token_response_yielded") for e in span.events
                ),
                1,
            )

    def test_disabled_or_failing_recording_does_not_change_stage(self):
        value = object()
        with mock.patch.object(tracing, "CURRENT_TRACE_STATE") as carrier:
            carrier.get.return_value.add_event.side_effect = RuntimeError("SDK failure")
            with stage("parse") as result:
                result["accepted"] = True
            self.assertIs(traced_stage("prepare")(lambda: value)(), value)
        timeline = RequestTimeline("test")
        timeline.attach(None)
        timeline.response_yielded(has_tokens=True, finished=True, finish_reason=1)
        timeline.finished("OK")

    def test_generator_decoration_is_rejected_before_it_can_span_a_yield(self):
        def generate():
            yield 1

        async def async_generate():
            yield 1

        for function in (generate, async_generate):
            with self.assertRaises(TypeError):
                traced_stage("invalid")(function)

    def test_recording_failure_does_not_interrupt_response_or_completion(self):
        state = mock.Mock()
        state.add_event.side_effect = RuntimeError("exporter unavailable")
        timeline = RequestTimeline("test")
        timeline.attach(state)
        timeline.response_yielded(has_tokens=True, finished=True, finish_reason=1)
        timeline.finished("OK")
        self.assertEqual(state.add_event.call_count, 5)

    def test_stage_records_input_and_result_attributes_on_separate_events(self):
        state = tracing.start_server_span("request", {})
        with stage("test.discovery", attempt=2) as result:
            result["found"] = False
        state.finish()
        (span,) = self.spans()
        self.assertEqual(dict(span.events[0].attributes), {"attempt": 2})
        self.assertEqual(dict(span.events[1].attributes), {"found": False})

    async def test_disabled_tracing_preserves_success_and_cancellation(self):
        tracing.reset_telemetry_for_test()
        error = asyncio.CancelledError()

        @traced_stage("test.disabled")
        async def execute(cancel):
            with tracing.internal_span("test.internal", attempt=1) as span:
                self.assertIsNone(span)
                if cancel:
                    raise error
                return 42

        self.assertEqual(await execute(False), 42)
        with self.assertRaises(asyncio.CancelledError) as caught:
            await execute(True)
        self.assertIs(caught.exception, error)


if __name__ == "__main__":
    unittest.main()
