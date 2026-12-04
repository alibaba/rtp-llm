import importlib.util
from collections import deque
from concurrent.futures import Future
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest import mock


source = Path(__file__).resolve().parents[2] / "adapters/vllm/VLLMNativePipelineState.py"
spec = importlib.util.spec_from_file_location("native_pipeline_state_under_test", source)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class NativeStepper:
    def __init__(self):
        self.stages = 4
        self.wave = SimpleNamespace(open=False)
        self.in_flight = deque()
        self.slots = []
        self.first_slot = 0
        self.last_real = -1
        self.measured = 0.125
        self.step_calls = 0
        self.dispatch_calls = 0
        self.dispatch_action = None
        self.step_result = object()
        self.step_error = None
        self.core = SimpleNamespace(
            scheduler=SimpleNamespace(num_waiting_for_streaming_input=0, running=[]),
            step_fn=self.step,
        )

    def step(self):
        self.step_calls += 1
        if self.step_error is not None:
            raise self.step_error
        return self.step_result

    def _dispatch(self):
        self.dispatch_calls += 1
        return self.dispatch_action() if self.dispatch_action else False

    def _push(self):
        raise AssertionError("this closed wave has no push")


class NativePipelineStateTest(unittest.TestCase):
    def setUp(self):
        self.stepper = NativeStepper()
        self.reader = module.NativePipelineState(self.stepper)
        self.errors = []

    def record_error(self):
        self.errors.append(sys.exc_info()[1])

    def test_failure_keeps_first_reason_without_exception_reference(self):
        error = ValueError("first failure")
        self.reader._observation_id = 197
        self.reader._burst = 2
        try:
            raise error
        except ValueError:
            module._fail_native_pp_observation(self.reader, "freeze_report")
        self.assertTrue(self.reader.failed)
        self.assertEqual({"stage": "freeze_report", "error_type": "ValueError", "message": "first failure", "observation_id": 197, "burst": 2}, self.reader._first_capture_failure)
        try:
            raise RuntimeError("later failure")
        except RuntimeError:
            module._fail_native_pp_observation(self.reader, "scheduled_span")
        self.assertEqual("first failure", self.reader._first_capture_failure["message"])
        self.assertTrue(all(isinstance(v, (str, int)) for v in self.reader._first_capture_failure.values()))

    def test_failure_message_is_bounded(self):
        try:
            raise ValueError("x" * 4096)
        except ValueError:
            module._fail_native_pp_observation(self.reader, "load_carriers")
        self.assertEqual(512, len(self.reader._first_capture_failure["message"]))

    def test_failed_native_dispatch_preserves_original_result_and_first_error(self):
        self.reader.bind(None, self.record_error)
        self.stepper.dispatch_action = lambda: True
        self.assertTrue(self.stepper._dispatch())
        self.assertTrue(self.reader.failed)
        self.assertEqual("Native dispatch has no observed SchedulerOutput", self.reader._first_capture_failure["message"])
        first = self.reader._first_capture_failure
        self.assertTrue(self.stepper._dispatch())
        self.assertIs(first, self.reader._first_capture_failure)
        self.assertEqual(1, len(self.errors))

    def test_closed_wave_keeps_completed_compute_results_until_host_consumes_them(self):
        # A non-step collective settles the Native wave without consuming the
        # LazyPushStepper's separate FIFO of scheduler outputs.
        now = time.monotonic()
        slot = SimpleNamespace(dispatched=now, expected=0.125, started_last=now)
        output = object()
        reply = Future()
        reply.set_result(object())
        self.stepper.wave.open = True
        self.stepper.slots = [slot]
        self.stepper.last_real = 0
        self.stepper.in_flight.append(SimpleNamespace(
            scheduler_output=output, slot=slot, dispatched=now,
            exec_future=reply, future=reply,
        ))
        self.reader.record_dispatch((1.0,) * 8, (module.NativePipelineSpan(7, 0, 8),))
        self.stepper.wave.open = False
        observed = self.reader.capture()
        self.assertFalse(observed.wave_open)
        self.assertEqual(1, len(observed.results))
        self.assertEqual(id(output), observed.results[0].scheduler_output_key)
        self.assertTrue(observed.results[0].execute_reply_ready)
        self.assertTrue(observed.results[0].result_ready)
        self.assertEqual(1, len(self.stepper.in_flight))

    def add_compute(self, request_id=7, completed=False, spans=None):
        now = time.monotonic()
        if not self.stepper.wave.open:
            self.stepper.slots = []
            self.stepper.first_slot = 0
            self.stepper.wave.open = True
        slot = SimpleNamespace(dispatched=now, expected=0.125, started_last=None)
        self.stepper.slots.append(slot)
        self.stepper.last_real = self.stepper.first_slot + len(self.stepper.slots) - 1
        reply = Future()
        if completed:
            reply.set_result(object())
        output = object()
        self.stepper.in_flight.append(SimpleNamespace(
            scheduler_output=output, slot=slot, dispatched=now,
            exec_future=reply, future=reply,
        ))
        self.reader.record_dispatch((1.0,) * 8,
            (module.NativePipelineSpan(request_id, 0, 8),) if spans is None else spans)
        return slot, output

    @staticmethod
    def wire_module():
        make = lambda *values: values
        return SimpleNamespace(**{name: make for name in (
            "_VLLMNativePPSpan", "_VLLMNativePPSlot", "_VLLMNativePPResult",
            "_VLLMNativePPRequest", "_VLLMNativePPDecision", "_VLLMNativePPState")})

    def test_unfinished_settle_uses_aggregate_until_native_state_is_representable(self):
        self.reader = module.NativePipelineState(self.stepper, observation_only=True)
        self.add_compute(completed=False)
        self.stepper.wave.open = False
        snapshot = self.reader.capture()
        self.assertFalse(snapshot.results[0].result_ready)
        self.assertEqual((None, 0), self.reader.make_report(None, []))
        self.assertFalse(self.reader.failed)
        self.assertEqual("wave_draining", self.reader.last_snapshot_unavailable_reason)
        self.assertEqual(1, len(self.stepper.in_flight))
        self.stepper.in_flight.clear()
        report, clock = self.reader.make_report(self.wire_module(), [])
        self.assertIsNotNone(report)
        self.assertGreater(clock, 0)
        self.assertEqual(1, self.reader.snapshot_recovery_count)
        self.assertIsNone(self.reader.last_snapshot_unavailable_reason)

    def test_previous_wave_results_survive_ordinal_reset_then_reporting_recovers(self):
        self.reader = module.NativePipelineState(self.stepper, observation_only=True)
        expected = module.NativePipelineSpan(7, 0, 8)
        old_slot, old_output = self.add_compute(spans=(v for v in [expected]))
        self.stepper.wave.open = False
        new_slot, new_output = self.add_compute(request_id=8)
        snapshot = self.reader.capture()
        self.assertTrue(snapshot.has_previous_wave_results)
        self.assertEqual([id(old_output), id(new_output)],
                         [v.scheduler_output_key for v in snapshot.results])
        self.assertEqual((expected,), self.reader._slot_records[id(old_slot)][4])
        self.assertEqual((None, 0), self.reader.make_report(None, []))
        self.assertEqual("previous_wave_results", self.reader.last_snapshot_unavailable_reason)
        self.assertFalse(self.reader.failed)
        self.stepper.in_flight.popleft()
        report, clock = self.reader.make_report(self.wire_module(), [])
        self.assertIsNotNone(report)
        self.assertGreater(clock, 0)
        self.assertEqual(1, self.reader.snapshot_recovery_count)
        self.assertNotIn(id(old_slot), self.reader._slot_records)
        self.assertIn(id(new_slot), self.reader._slot_records)

    def test_load_generations_are_tracked_during_transient_snapshot_absence(self):
        self.reader = module.NativePipelineState(self.stepper, observation_only=True)
        self.add_compute()
        self.stepper.wave.open = False
        row = SimpleNamespace(phase="kv_loading", navi_request_id=7,
                              query_generation=(7, 2))
        self.assertEqual((None, 0), self.reader.make_report(None, [row]))
        self.assertEqual({7: (7, 2)}, self.reader._loading_generations)
        self.assertEqual((None, 0), self.reader.make_report(None, []))
        self.assertEqual({}, self.reader._loading_generations)

    def test_transient_mode_does_not_hide_unrecorded_native_compute(self):
        self.reader = module.NativePipelineState(self.stepper, observation_only=True)
        self.add_compute()
        self.reader._slot_records.clear()
        with self.assertRaisesRegex(ValueError, "unrecorded slot|no retained geometry"):
            self.reader.make_report(None, [])

    def test_native_timing_policy_does_not_silently_drop_unsupported_state(self):
        self.add_compute()
        self.stepper.wave.open = False
        with self.assertRaisesRegex(ValueError, "cannot encode wave_draining"):
            self.reader.make_report(None, [])

    def test_observation_only_keeps_existing_step_hook(self):
        original_step = self.stepper.core.step_fn
        self.reader.bind(None, self.record_error)
        self.assertIs(original_step, self.stepper.core.step_fn)

    def test_observation_only_remains_available_after_native_steps(self):
        self.reader.bind(None, self.record_error)
        for _ in range(3):
            self.assertIs(self.stepper.step_result, self.stepper.core.step_fn())
        self.assertEqual(3, self.stepper.step_calls)
        self.assertFalse(self.reader.failed)
        self.assertEqual([], self.errors)
        snapshot = self.reader.capture()
        self.assertEqual(4, snapshot.stages)
        self.assertEqual((), snapshot.results)

    def test_observation_only_adds_no_per_step_capture_or_report(self):
        self.reader.bind(None, self.record_error)
        with mock.patch.object(self.reader, "capture", wraps=self.reader.capture) as capture:
            self.stepper.core.step_fn()
            self.stepper.core.step_fn()
            capture.assert_not_called()
            self.reader.capture()
            self.assertEqual(1, capture.call_count)
        self.assertFalse(self.reader.failed)

    def test_observation_only_retains_load_carrier_without_consuming_future(self):
        self.reader.bind(None, self.record_error)
        output = object()
        future = Future()

        def dispatch():
            self.reader.record_decision(id(output), (), load_request_ids=(42,))
            self.stepper.in_flight.append(SimpleNamespace(
                scheduler_output=output, exec_future=future, future=future,
                dispatched=time.monotonic(), slot=None,
            ))
            return True

        self.stepper.dispatch_action = dispatch
        with mock.patch.object(future, "result", side_effect=AssertionError("consumed Future")) as consume:
            self.assertIs(True, self.stepper._dispatch())
            snapshot = self.reader.capture()
            consume.assert_not_called()
        self.assertEqual(1, self.stepper.dispatch_calls)
        self.assertEqual((42,), snapshot.results[0].load_request_ids)
        self.assertFalse(snapshot.results[0].result_ready)
        self.assertFalse(self.reader.failed)
        self.assertEqual([], self.errors)

    def test_explicit_callback_publishes_only_changed_native_state(self):
        report = mock.Mock()
        self.reader.bind(report, self.record_error)
        self.assertIs(self.stepper.step_result, self.stepper.core.step_fn())
        self.stepper.core.step_fn()
        self.assertEqual(1, report.call_count)
        self.stepper.core.scheduler.running.append(object())
        self.stepper.core.step_fn()
        self.assertEqual(2, report.call_count)
        self.assertEqual(3, self.stepper.step_calls)
        self.assertFalse(self.reader.failed)
        self.assertEqual([], self.errors)

    def test_explicit_callback_failure_preserves_native_result_and_reports_once(self):
        report = mock.Mock(side_effect=RuntimeError("report failed"))
        self.reader.bind(report, self.record_error)
        for _ in range(2):
            self.assertIs(self.stepper.step_result, self.stepper.core.step_fn())
        self.assertTrue(self.reader.failed)
        self.assertEqual(1, report.call_count)
        self.assertEqual(1, len(self.errors))
        self.assertIsInstance(self.errors[0], RuntimeError)
        self.assertEqual(2, self.stepper.step_calls)

    def test_native_step_failure_still_propagates_in_both_modes(self):
        for callback in (None, mock.Mock()):
            with self.subTest(observation_only=callback is None):
                stepper = NativeStepper()
                reader = module.NativePipelineState(stepper)
                reader.bind(callback, self.record_error)
                error = RuntimeError("native failed")
                stepper.step_error = error
                with self.assertRaises(RuntimeError) as raised:
                    stepper.core.step_fn()
                self.assertIs(error, raised.exception)
                self.assertFalse(reader.failed)
        self.assertEqual([], self.errors)


if __name__ == "__main__":
    unittest.main()
