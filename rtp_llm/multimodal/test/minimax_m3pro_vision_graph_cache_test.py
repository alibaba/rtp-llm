import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.multimodal.multimodal_mixins.minimax_m3pro_vl import (
    minimax_m3pro_vl_mixin as mixin,
    minimax_m3pro_vl_vit as vit,
)


class MiniMaxM3ProVisionGraphCacheTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA Graph support")
    def test_capture_and_replay_without_device_synchronize(self):
        visual = Mock(side_effect=lambda pixels, grid, **kwargs: pixels.square() + 1)
        visual.vision_tower = None
        cache = mixin._MiniMaxM3ProVLVisionGraphCache(visual)
        pixels = torch.arange(48, device="cuda", dtype=torch.float32).reshape(16, 3)
        grid = torch.tensor([[1, 4, 4]])
        expected = (2 * pixels).square() + 1

        with patch.object(
            torch.cuda, "synchronize", side_effect=AssertionError("device-wide sync")
        ):
            entry = cache._capture(pixels, grid)
            actual = cache._replay(entry, 2 * pixels)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_capture_does_not_hold_cache_lock_or_duplicate_reservation(self):
        cache = mixin._MiniMaxM3ProVLVisionGraphCache(
            lambda pixels, grid: pixels, max_entries=1, capture_after=1
        )
        pixels = SimpleNamespace(
            is_cuda=True,
            device=torch.device("cuda:0"),
            dtype=torch.float32,
            shape=(16, 3),
        )
        grid = torch.tensor([[1, 4, 4]])
        other_grid = torch.tensor([[1, 2, 8]])
        captured = SimpleNamespace(users=0, has_pending_output=False)
        capture_entered = threading.Event()
        finish_capture = threading.Event()

        def capture(*_):
            capture_entered.set()
            if not finish_capture.wait(5):
                raise TimeoutError("capture was not released")
            return captured

        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(mixin, "_select_attention_backend", return_value="flashinfer"),
            patch.object(cache, "_capture", side_effect=capture) as capture_mock,
            patch.object(cache, "_replay", return_value=captured),
            ThreadPoolExecutor(max_workers=3) as threads,
        ):
            owner = threads.submit(cache.run, pixels, grid)
            try:
                self.assertTrue(capture_entered.wait(5))
                same = threads.submit(cache.run, pixels, grid)
                other = threads.submit(cache.run, pixels, other_grid)
                self.assertIs(same.result(timeout=5), pixels)
                self.assertIs(other.result(timeout=5), pixels)
                capture_mock.assert_called_once()
            finally:
                finish_capture.set()
            self.assertIs(owner.result(timeout=5), captured)
            self.assertIs(cache.run(pixels, grid), captured)
        self.assertEqual(cache.stats(), {"hit": 1, "miss": 3, "capture": 1, "fallback": 1})

    def test_replay_serializes_static_buffers_but_not_other_entries(self):
        cache = mixin._MiniMaxM3ProVLVisionGraphCache(None)
        pixels = SimpleNamespace(device=torch.device("cuda:0"))
        first_replay_entered = threading.Event()
        finish_first_replay = threading.Event()
        second_replay_started = threading.Event()
        first_output, other_output = object(), object()
        stream = Mock()

        def first_replay():
            first_replay_entered.set()
            if not finish_first_replay.wait(5):
                raise TimeoutError("replay was not released")

        def entry(replay, output):
            return SimpleNamespace(
                lock=threading.Lock(),
                has_pending_output=False,
                ready_event=Mock(),
                static_input=Mock(),
                static_output=SimpleNamespace(clone=lambda: output),
                graph=SimpleNamespace(replay=replay),
            )

        first_entry = entry(first_replay, first_output)
        other_entry = entry(lambda: None, other_output)

        def replay_again():
            second_replay_started.set()
            return cache._replay(first_entry, pixels)

        with (
            patch.object(torch.cuda, "current_stream", return_value=stream),
            ThreadPoolExecutor(max_workers=3) as threads,
        ):
            first = threads.submit(cache._replay, first_entry, pixels)
            try:
                self.assertTrue(first_replay_entered.wait(5))
                second = threads.submit(replay_again)
                self.assertTrue(second_replay_started.wait(5))
                independent = threads.submit(cache._replay, other_entry, pixels)
                self.assertIs(independent.result(timeout=5), other_output)
                first_entry.static_input.copy_.assert_called_once()
            finally:
                finish_first_replay.set()
            self.assertIs(first.result(timeout=5), first_output)
            self.assertIs(second.result(timeout=5), first_output)
        stream.wait_event.assert_called_once_with(first_entry.ready_event)
        self.assertEqual(first_entry.ready_event.record.call_count, 2)

    def test_graph_cache_evicts_only_completed_unleased_entries(self):
        cache = mixin._MiniMaxM3ProVLVisionGraphCache(
            None, max_entries=1, capture_after=1
        )
        event = Mock()
        event.query.return_value = False
        first = SimpleNamespace(users=0, has_pending_output=True, ready_event=event)
        same, new = ("cuda", "same"), ("cuda", "new")
        cache._entries[same] = first

        self.assertEqual(cache._lookup_or_reserve(same), (first, False))
        self.assertEqual(cache._lookup_or_reserve(new), (None, False))
        event.query.assert_not_called()
        first.users = 0
        self.assertEqual(cache._lookup_or_reserve(new), (None, False))
        event.query.assert_called_once_with()
        self.assertIn(same, cache._entries)
        event.query.return_value = True
        self.assertEqual(cache._lookup_or_reserve(new), (None, True))
        self.assertNotIn(same, cache._entries)
        self.assertIn(new, cache._capturing)

    def test_disabled_and_one_off_shape_metadata_is_bounded(self):
        cache = mixin._MiniMaxM3ProVLVisionGraphCache(None, max_entries=1)
        with patch.object(cache, "_capture", side_effect=RuntimeError("unsupported")):
            for shape in range(12):
                with self.assertLogs(mixin.logger, level="WARNING"):
                    self.assertEqual(cache._lookup_or_reserve(shape), (None, False))
                    self.assertEqual(cache._lookup_or_reserve(shape), (None, True))
                    self.assertIsNone(cache._capture_reserved(shape, None, None))
                self.assertEqual(cache._lookup_or_reserve(shape), (None, False))
            for shape in range(12, 24):
                self.assertEqual(cache._lookup_or_reserve(shape), (None, False))
            self.assertEqual(len(cache._observed), 8)
            self.assertFalse(cache._capturing)
            self.assertFalse(cache._entries)

    def test_sm103_sdpa_repeated_image_uses_graph_cache(self):
        cache = mixin._MiniMaxM3ProVLVisionGraphCache(lambda pixels, grid: pixels)
        pixels = SimpleNamespace(
            is_cuda=True, device=torch.device("cuda:0"), dtype=torch.bfloat16, shape=(16, 3)
        )
        grid = torch.tensor([[1, 4, 4]])
        entry = SimpleNamespace(users=0, has_pending_output=False)
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(cache, "_capture", return_value=entry) as capture,
            patch.object(cache, "_replay", return_value=entry),
        ):
            self.assertEqual(vit._select_attention_backend(pixels), "sdpa")
            self.assertIs(cache.run(pixels, grid), pixels)
            self.assertIs(cache.run(pixels, grid), entry)
            self.assertIs(cache.run(pixels, grid), entry)
            capture.assert_called_once()
        self.assertEqual(cache.stats(), {"hit": 1, "miss": 2, "capture": 1, "fallback": 0})

    def test_eager_flashinfer_plans_exclusive_and_reused_on_same_stream(self):
        device = torch.device("cuda:0")
        stream, other_stream = object(), object()
        state = SimpleNamespace(
            _eager_flashinfer_lock=threading.Lock(),
            _idle_eager_flashinfer_plans=[],
        )
        lease = vit.MiniMaxM3ProVLVisionModel._lease_eager_flashinfer_plan
        with (
            patch.object(torch.cuda, "current_stream", return_value=stream) as current,
            patch.object(torch, "empty") as empty,
            patch.object(
                vit, "_FLASHINFER_RAGGED_WRAPPER", side_effect=lambda *_, **__: object()
            ),
        ):
            with lease(state, device) as first:
                with lease(state, device) as concurrent:
                    self.assertIsNot(first, concurrent)
            with lease(state, device) as reused:
                self.assertIs(reused, first)
            self.assertEqual(empty.call_count, 2)
            current.return_value = other_stream
            with lease(state, device) as another:
                self.assertIsNot(another, first)
                self.assertIsNot(another, concurrent)
            self.assertEqual(empty.call_count, 3)

    def test_eager_flashinfer_idle_plan_evicts_least_recently_used_stream(self):
        device = torch.device("cuda:0")
        streams = [object() for _ in range(5)]
        state = SimpleNamespace(
            _eager_flashinfer_lock=threading.Lock(),
            _idle_eager_flashinfer_plans=[],
        )
        lease = vit.MiniMaxM3ProVLVisionModel._lease_eager_flashinfer_plan
        with (
            patch.object(torch.cuda, "current_stream") as current,
            patch.object(torch, "empty"),
            patch.object(
                vit, "_FLASHINFER_RAGGED_WRAPPER", side_effect=lambda *_, **__: object()
            ),
        ):
            for stream in streams:
                current.return_value = stream
                with lease(state, device):
                    pass
            self.assertEqual(
                [plan[0] for plan in state._idle_eager_flashinfer_plans], streams[1:]
            )


if __name__ == "__main__":
    unittest.main()
