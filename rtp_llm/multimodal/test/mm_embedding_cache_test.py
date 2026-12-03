import concurrent.futures
import gc
import random
import subprocess
import sys
import threading
import time
import unittest
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.metrics import GaugeMetrics
from rtp_llm.multimodal import mm_embedding_cache as cache_module
from rtp_llm.multimodal.mm_embedding_cache import (
    MMEmbeddingCache,
    MMEmbeddingCacheEntry,
    MMHashKeyCache,
    _current_cuda_streams,
    _PoolCapacityError,
    _TensorMemoryPool,
)


class TensorMemoryPoolFreeListTest(unittest.TestCase):
    def test_alignment_and_two_sided_coalescing(self):
        pool = _TensorMemoryPool(64, torch.device("cpu"))
        first, middle, last = [pool.reserve(9) for _ in range(3)]
        self.assertEqual([b.offset for b in (first, middle, last)], [0, 16, 32])
        pool.release(first, [])
        pool.release(last, [])
        self.assertEqual(pool._free, [(0, 16), (32, 32)])
        pool.release(middle, [])
        self.assertEqual(pool._free, [(0, 64)])
        self.assertEqual(pool.reserve(64).offset, 0)
        self.assertEqual(pool._free, [])

    def test_random_operations_match_full_sort_and_coalesce(self):
        # Differential check against a reference allocator that aligns the
        # allocation size and drops sub-alignment fragments. Every free block
        # must stay usable and coalesced; wasted bytes are accounted separately.
        for seed in (11, 29, 47):
            rng = random.Random(seed)
            capacity = 4096
            pool = _TensorMemoryPool(capacity, torch.device("cpu"))
            reference = [(0, capacity)]
            live = []
            wasted = [0]

            def insert(offset, size):
                if size < 8:
                    wasted[0] += size
                    return
                reference.append((offset, size))
                reference.sort()
                merged = []
                for start, count in reference:
                    if merged and sum(merged[-1]) == start:
                        merged[-1] = (merged[-1][0], merged[-1][1] + count)
                    else:
                        merged.append((start, count))
                reference[:] = merged

            def reserve(size):
                if size == 0:
                    return None
                aligned_size = (size + 7) // 8 * 8
                for index, (offset, count) in enumerate(reference):
                    aligned = (offset + 7) // 8 * 8
                    prefix = aligned - offset
                    if count - prefix >= aligned_size:
                        reference.pop(index)
                        insert(offset, prefix)
                        insert(
                            aligned + aligned_size,
                            offset + count - aligned - aligned_size,
                        )
                        return aligned, aligned_size
                raise _PoolCapacityError("reference full")

            for _ in range(3000):
                if live and rng.random() < 0.47:
                    block = live.pop(rng.randrange(len(live)))
                    insert(block.offset, block.size)
                    pool.release(block, [])
                else:
                    size = rng.randrange(0, 600)
                    try:
                        expected = reserve(size)
                    except _PoolCapacityError:
                        with self.assertRaises(_PoolCapacityError):
                            pool.reserve(size)
                    else:
                        actual = pool.reserve(size)
                        if expected is None:
                            self.assertIsNone(actual)
                        else:
                            self.assertEqual(actual.offset, expected[0])
                            self.assertEqual(actual.offset % 8, 0)
                            self.assertEqual(actual.size, expected[1])
                            live.append(actual)
                self.assertEqual(pool._free, reference)
                self.assertTrue(
                    all(offset % 8 == 0 and size >= 8 for offset, size in pool._free)
                )
                used = sum(block.size for block in live)
                self.assertEqual(pool.stats()["used_bytes"], used)
                self.assertEqual(pool.stats()["wasted_bytes"], wasted[0])
                self.assertEqual(
                    used + sum(n for _, n in pool._free) + wasted[0], capacity
                )
            rng.shuffle(live)
            for block in live:
                pool.release(block, [])
            self.assertEqual(sum(n for _, n in pool._free) + wasted[0], capacity)
            self.assertTrue(
                all(offset % 8 == 0 and size >= 8 for offset, size in pool._free)
            )
            for left, right in zip(pool._free, pool._free[1:]):
                self.assertLess(sum(left), right[0])

    def test_pending_event_delays_reuse_and_coalesces_after_wait(self):
        class Event:
            ready = False
            waits = 0

            def query(self):
                return self.ready

            def synchronize(self):
                self.waits += 1
                self.ready = True

        pool = _TensorMemoryPool(64, torch.device("cpu"))
        left, right = pool.reserve(32), pool.reserve(32)
        event = Event()
        pool.release(left, [event])
        pool.release(right, [])
        self.assertEqual(pool._free, [(32, 32)])
        self.assertEqual(pool.stats()["pending_bytes"], 32)
        whole = pool.reserve(64)
        self.assertEqual((whole.offset, whole.size), (0, 64))
        self.assertEqual(event.waits, 1)
        self.assertEqual(pool.stats()["pending_bytes"], 0)
        pool.release(whole, [])
        self.assertEqual(pool._free, [(0, 64)])

    def test_variable_size_churn_keeps_free_list_bounded(self):
        # Regression: aligning only the offset produced sub-alignment
        # fragments under churn, making every reserve() an O(n) scan. Align the
        # allocation size and drop sub-alignment fragments instead.
        pool = _TensorMemoryPool(1024 * 1024, torch.device("cpu"))
        live = []
        rng = random.Random(7)
        for _ in range(12000):
            if live and (len(live) > 64 or rng.random() < 0.35):
                block = live.pop(rng.randrange(len(live)))
                pool.release(block, [])
            else:
                try:
                    live.append(pool.reserve(rng.randrange(1, 4096)))
                except _PoolCapacityError:
                    block = live.pop(rng.randrange(len(live)))
                    pool.release(block, [])
            self.assertLessEqual(len(pool._free), len(live) + 1)
            self.assertTrue(
                all(offset % 8 == 0 and size >= 8 for offset, size in pool._free)
            )
        stats = pool.stats()
        # Aligned sizes keep every free block usable, so no bytes are wasted.
        self.assertEqual(stats["wasted_bytes"], 0)
        self.assertEqual(
            stats["used_bytes"] + stats["free_bytes"] + stats["wasted_bytes"],
            stats["capacity_bytes"],
        )


def _assert_read_copies_are_released(testcase, entry, device_type):
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        refs = []
        for _ in range(16):
            result = entry.wait()
            testcase.assertEqual(result.device.type, device_type)
            testcase.assertEqual(result.shape, (16384,))
            testcase.assertEqual(result[0].item(), 7.0)
            refs.append(weakref.ref(result))
            del result
        testcase.assertTrue(all(ref() is None for ref in refs))
    finally:
        if gc_enabled:
            gc.enable()


class HashHitEmbeddingLRUTest(unittest.TestCase):
    def check_eviction(self, device):
        for hash_hit in (False, True):
            with self.subTest(device=device, hash_hit=hash_hit):
                hashes = MMHashKeyCache(max_bytes=8192)
                cache = MMEmbeddingCache(
                    gpu_max_bytes=16 if device == "cuda" else 0,
                    cpu_max_bytes=16 if device == "cpu" else 0,
                )
                if hash_hit:
                    hashes.put("a", [torch.tensor([1, 2])])
                result = torch.ones(2, device=device)
                for key in ("a", "b"):
                    cache.try_acquire(key)[1].complete(result)

                before = cache.stats()
                entry = hashes.metadata(["a"], cache)["entries"][0]
                self.assertIs(entry["hash_hit"], hash_hit)
                self.assertTrue(entry["embedding_hit"])
                self.assertEqual(cache.stats(), before)

                cache.try_acquire("c")[1].complete(result)
                remaining = "a" if hash_hit else "b"
                tier = "gpu" if device == "cuda" else "cpu"
                self.assertEqual(cache.resident_tiers(), {"c": tier, remaining: tier})

    def test_cpu_lru(self):
        self.check_eviction("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_lru(self):
        self.check_eviction("cuda")


class UncachedEntryReadinessTest(unittest.TestCase):
    def test_completed_inspection_survives_later_compute_failure(self):
        from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
        from rtp_llm.multimodal.greennet_hook import GreenNetVerdict

        for verdict in (GreenNetVerdict(True), GreenNetVerdict(False, 2)):
            with self.subTest(verdict=verdict):
                entry = MMEmbeddingCacheEntry()
                entry.set_greennet_verdict(verdict)
                entry.set_greennet_error(
                    FtRuntimeException(
                        ExceptionType.GENERATE_TIMEOUT, "embedding timed out"
                    )
                )
                self.assertIs(entry.wait_greennet(timeout=0), verdict)

    def test_inspection_error_survives_late_verdict(self):
        from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
        from rtp_llm.multimodal.greennet_hook import GreenNetVerdict

        entry = MMEmbeddingCacheEntry()
        error = FtRuntimeException(
            ExceptionType.MM_WRONG_FORMAT_ERROR, "url ssrf check failed"
        )
        entry.set_greennet_error(error)
        for verdict in (None, GreenNetVerdict(False, 11), GreenNetVerdict(True)):
            with self.subTest(verdict=verdict):
                if verdict is not None:
                    entry.set_greennet_verdict(verdict)
                with self.assertRaises(FtRuntimeException) as raised:
                    entry.wait_greennet(timeout=0)
                self.assertIs(raised.exception, error)
                self.assertFalse(entry.greennet_passed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_wait_observes_output_from_another_stream(self):
        for stream_ordered in (False, True):
            with self.subTest(stream_ordered=stream_ordered):
                entry = MMEmbeddingCacheEntry()
                producer = torch.cuda.Stream()
                consumer = torch.cuda.Stream()
                with torch.cuda.stream(producer):
                    result = torch.full((128, 128), 7.0, device="cuda")
                    entry.producer_streams = _current_cuda_streams(result)
                entry.complete(result)
                with torch.cuda.stream(consumer):
                    actual = entry.wait(wait_on_current_stream=stream_ordered)
                    self.assertTrue(
                        torch.equal(actual.cpu(), torch.full((128, 128), 7.0))
                    )
                    self.assertTrue(
                        all(stream.query() for stream in entry.producer_streams)
                    )


class EmbeddingCacheTurnoverMetricsTest(unittest.TestCase):
    metric = GaugeMetrics.VIT_EMBEDDING_CACHE_ESTIMATED_LIFETIME_SECONDS_METRIC

    def setUp(self):
        self.now = 100.0
        clock_patch = patch.object(
            cache_module, "time", SimpleNamespace(monotonic=lambda: self.now)
        )
        clock_patch.start()
        self.addCleanup(clock_patch.stop)
        report_patch = patch.object(cache_module.kmonitor, "report")
        self.report = report_patch.start()
        self.addCleanup(report_patch.stop)

    def cache(self, gpu_bytes=0, cpu_bytes=16, **kwargs):
        kwargs.setdefault("report_metrics", True)
        cache = MMEmbeddingCache(gpu_bytes, cpu_bytes, **kwargs)
        self.addCleanup(cache.close)
        return cache

    def put(self, cache, key, *, device="cpu", count=4):
        state, entry = cache.try_acquire(key)
        self.assertEqual(state, "miss")
        self.assertTrue(cache.complete(key, entry, torch.ones(count, device=device)))
        return entry

    def samples(self):
        return [
            call.args[1]
            for call in self.report.call_args_list
            if call.args[0] == self.metric
        ]

    def test_admission_once_per_generation_not_lookup(self):
        cache = self.cache()
        _, entry = cache.try_acquire("a")
        self.assertEqual(cache.try_acquire("a")[0], "in_progress")
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 0)
        cache.complete("a", entry, torch.ones(4))
        self.assertFalse(cache.complete("a", entry, torch.ones(4)))
        self.assertEqual(cache.try_acquire("a")[0], "complete")
        self.assertTrue(torch.equal(entry.wait(), torch.ones(4)))
        self.assertIs(cache.peek("a"), entry)
        self.assertEqual(cache.resident_tiers(["a"]), {"a": "cpu"})
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 16)
        self.put(cache, "b")
        self.put(cache, "a")  # Refill after eviction is new ingress.
        cache.clear()
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 48)
        self.assertEqual(self.samples(), [])
        self.now = 160.0
        self.put(cache, "c")
        self.assertEqual(self.samples(), [16 * 60 / 64])

    def test_nonresident_entries_do_not_contribute(self):
        for operation in (
            "disabled",
            "pending",
            "failed",
            "oversized",
            "removed",
            "copy",
        ):
            with self.subTest(operation=operation):
                cache = self.cache(cpu_bytes=0 if operation == "disabled" else 16)
                _, entry = cache.try_acquire("a")
                if operation == "failed":
                    cache.fail("a", entry, ValueError("failed"))
                elif operation == "pending":
                    cache.clear()
                elif operation == "removed":
                    cache.remove("a")
                    cache.complete("a", entry, torch.ones(4))
                elif operation == "copy":
                    with patch.object(
                        cache_module, "_pool_result", side_effect=RuntimeError("copy")
                    ):
                        cache.complete("a", entry, torch.ones(4))
                    self.assertTrue(torch.equal(entry.wait(), torch.ones(4)))
                else:
                    cache.complete("a", entry, torch.ones(8))
                self.assertEqual(cache._lifetime_metrics._admitted_bytes, 0)
                self.assertIsNone(cache._lifetime_metrics._window_start)
                self.assertEqual(self.samples(), [])

    def test_uses_capacity_not_usage_and_resets_window_on_resize(self):
        cache = self.cache(cpu_bytes=64)
        self.put(cache, "a")
        self.now = 160.0
        self.put(cache, "b")
        self.assertEqual(cache.stats()["resident_bytes"], 32)
        self.assertEqual(self.samples(), [64 * 60 / 32])
        cache.resize(0, 32)
        self.assertIsNone(cache._lifetime_metrics._window_start)
        self.now = 170.0
        self.put(cache, "c")
        self.now = 230.0
        self.put(cache, "d")
        self.assertEqual(self.samples(), [120.0, 60.0])
        cache.resize(0, 0)
        self.assertEqual(cache._lifetime_metrics._capacity_bytes, 0)
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 0)

    def test_shards_share_capacity_counter_and_one_metric_sample(self):
        cache = cache_module.ShardedMMEmbeddingCache(
            0, 129, shards=4, report_metrics=True
        )
        self.addCleanup(cache.close)
        self.assertTrue(
            all(s._lifetime_metrics is cache._lifetime_metrics for s in cache._shards)
        )
        keys = {}
        for index in range(1000):
            key = str(index)
            keys.setdefault(id(cache._shard(key)), key)
            if len(keys) == 4:
                break
        self.assertEqual(len(keys), 4)
        keys = list(keys.values())
        for key in keys:
            self.put(cache, key)
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 64)
        self.now = 160.0
        cache.remove(keys[0])
        self.put(cache, keys[0])
        self.assertEqual(self.samples(), [129 * 60 / 80])
        with self.assertRaises(ValueError):
            cache.resize(0, -1)
        self.assertEqual(cache._lifetime_metrics._capacity_bytes, 129)
        cache.resize(0, 257)
        self.assertIsNone(cache._lifetime_metrics._window_start)
        self.now = 170.0
        self.put(cache, keys[0])
        self.now = 230.0
        self.put(cache, keys[1])
        self.assertEqual(self.samples(), [129 * 60 / 80, 257 * 60 / 32])

    def test_window_uses_actual_elapsed_time_and_resets_byte_count(self):
        cache = self.cache(cpu_bytes=64)
        self.put(cache, "a")
        self.now = 159.0
        self.put(cache, "b", count=8)
        self.assertEqual(self.samples(), [])
        self.now = 160.0
        self.put(cache, "c")
        self.assertEqual(self.samples(), [60.0])
        self.now = 220.0
        self.put(cache, "d")
        self.assertEqual(self.samples(), [60.0, 240.0])
        self.now = 820.0
        self.put(cache, "e")
        self.assertEqual(self.samples(), [60.0, 240.0, 2400.0])

    def test_zero_ingress_emits_no_sample(self):
        metrics = cache_module._CacheLifetimeMetrics(64)
        metrics.record_admission(0)
        self.now = 1000.0
        metrics.record_admission(0)
        self.assertIsNone(metrics._window_start)
        self.assertEqual(self.samples(), [])

    def test_concurrent_admissions_are_accumulated_once(self):
        metrics = cache_module._CacheLifetimeMetrics(256)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(metrics.record_admission, [1] * 128))
        self.assertEqual(metrics._admitted_bytes, 128)
        self.now = 160.0
        metrics.record_admission(128)
        self.assertEqual(self.samples(), [60.0])

    def test_async_publication_counts_only_successful_storage(self):
        cache = self.cache(async_publication=True, publish_queue_size=1)
        started, release = threading.Event(), threading.Event()
        publish = cache._on_complete_sync

        def blocked(*args):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test publication did not resume")
            return publish(*args)

        try:
            with patch.object(cache, "_on_complete_sync", side_effect=blocked):
                self.put(cache, "a")
                self.assertTrue(started.wait(5))
                self.put(cache, "b")  # Full publication queue: result not cached.
                self.assertEqual(cache.try_acquire("a")[0], "complete")
                self.assertIsNone(cache._lifetime_metrics._window_start)
                self.now = 150.0
                release.set()
                cache.flush()
            self.assertIsNone(cache.peek("b"))
            self.assertEqual(cache._lifetime_metrics._admitted_bytes, 16)
            self.assertEqual(cache._lifetime_metrics._window_start, 150.0)
            self.now = 210.0
            self.put(cache, "c")
            cache.flush()
            self.assertEqual(self.samples(), [30.0])
        finally:
            release.set()
            cache.flush()

    def test_storage_readmission_does_not_count_as_new_ingress(self):
        cache = self.cache(cpu_bytes=64)
        entry = self.put(cache, "a")
        # Exercise the shared tier-storage path on CPU, not an actual GPU copy.
        with cache._transfer_lock:
            with cache._lock:
                cache._uncharge_locked("a", entry)
            cache._store_cpu("a", entry, entry.result, entry.ready_events)
        self.assertIs(cache.peek("a"), entry)
        self.assertEqual(entry.charge_bytes, 16)
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 16)
        self.assertTrue(torch.equal(entry.wait(), torch.ones(4)))
        self.now = 160.0
        self.put(cache, "b")
        self.assertEqual(self.samples(), [120.0])

    def test_reporting_is_unlocked_and_failure_does_not_change_results(self):
        cache = self.cache()
        self.put(cache, "a")
        locks_available = []

        def report(metric, *_args, **_kwargs):
            if metric == self.metric:
                for lock in (
                    cache._lock,
                    cache._transfer_lock,
                    cache._lifetime_metrics._lock,
                ):
                    acquired = lock.acquire(blocking=False)
                    locks_available.append(acquired)
                    if acquired:
                        lock.release()
                raise RuntimeError("metrics unavailable")

        self.report.side_effect = report
        self.now = 160.0
        with self.assertLogs(level="ERROR"):
            entry = self.put(cache, "b")
        self.assertEqual(locks_available, [True] * 3)
        self.assertTrue(torch.equal(entry.wait(), torch.ones(4)))
        self.assertEqual(cache.stats()["resident_entries"], 1)

    def test_no_clock_or_reports_when_disabled(self):
        cache = self.cache(report_metrics=False)
        self.assertIsNone(cache._lifetime_metrics)
        with patch.object(
            cache_module.time, "monotonic", side_effect=AssertionError("clock")
        ):
            self.put(cache, "a")
            self.assertEqual(cache.try_acquire("a")[0], "complete")
            self.put(cache, "b")
        self.report.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "requires actual tier transfers")
    def test_tier_transfers_do_not_count_as_new_ingress(self):
        cache = self.cache(gpu_bytes=32, cpu_bytes=64)
        self.put(cache, "a", device="cuda", count=8)
        self.put(cache, "b", device="cuda", count=8)
        self.assertEqual(cache.peek("a").tier, "cpu")
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 64)
        _, entry = cache.try_acquire("a")
        self.assertTrue(torch.equal(entry.wait().cpu(), torch.ones(8)))
        self.assertEqual(entry.tier, "gpu")
        self.assertEqual(cache._lifetime_metrics._admitted_bytes, 64)
        self.now = 160.0
        self.put(cache, "c", device="cuda", count=8)
        self.assertEqual(self.samples(), [60.0])


class EmbeddingCapacityTest(unittest.TestCase):
    def test_entry_without_pending_waiters_uses_only_shared_ready_events(self):
        entry = MMEmbeddingCacheEntry()
        self.assertIsNone(entry._event)
        self.assertIsNone(entry._greennet_event)
        verdict = cache_module.GreenNetVerdict(True, 0, "")
        entry.set_greennet_verdict(verdict)
        self.assertTrue(entry.complete("result"))
        self.assertIs(entry._event, cache_module._SIGNALED_EVENT)
        self.assertIs(entry._greennet_event, cache_module._SIGNALED_EVENT)
        self.assertIs(entry.wait_greennet(0), verdict)
        self.assertEqual(entry.wait(0), "result")

    def test_terminal_entries_release_private_wait_events_and_callbacks(self):
        events = []

        def complete(_entry, value):
            events.append(value)

        def fail(_entry, error):
            events.append(type(error))

        entry = MMEmbeddingCacheEntry(on_complete=complete, on_fail=fail)
        with self.assertRaises(TimeoutError):
            entry.wait_ready(0)
        with self.assertRaises(TimeoutError):
            entry.wait_greennet(0)
        ready_event = weakref.ref(entry._event)
        inspection_event = weakref.ref(entry._greennet_event)
        complete_callback = weakref.ref(complete)
        fail_callback = weakref.ref(fail)
        del complete, fail
        verdict = cache_module.GreenNetVerdict(True, 0, "")
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            ready = executor.submit(entry.wait_ready, 2)
            inspection = executor.submit(entry.wait_greennet, 2)
            entry.set_greennet_verdict(verdict)
            self.assertTrue(entry.complete("result"))
            ready.result(timeout=3)
            self.assertIs(inspection.result(timeout=3), verdict)
        self.assertEqual(events, ["result"])
        self.assertIsNone(ready_event())
        self.assertIsNone(inspection_event())
        self.assertIsNone(complete_callback())
        self.assertIsNone(fail_callback())
        self.assertEqual(entry.wait(timeout=0), "result")

    def test_completed_entry_does_not_retain_its_publication_callback(self):
        class Publisher:
            def __init__(self, entry, calls):
                self.entry = entry
                self.calls = calls

            def publish(self):
                self.calls.append(self.entry.generation)

        for deferred in (False, True):
            with self.subTest(deferred=deferred):
                cache = MMEmbeddingCache(
                    gpu_max_bytes=0,
                    cpu_max_bytes=256,
                    async_publication=deferred,
                )
                try:
                    _, entry = cache.try_acquire("image")
                    calls = []
                    publisher = Publisher(entry, calls)
                    owner = weakref.ref(publisher)
                    self.assertTrue(
                        cache.complete(
                            "image",
                            entry,
                            torch.ones(4),
                            before_publish=publisher.publish,
                        )
                    )
                    del publisher
                    cache.flush()
                    self.assertEqual(calls, [entry.generation])
                    self.assertIs(cache.peek("image"), entry)
                    self.assertIsNone(owner())
                finally:
                    cache.close()

    def test_before_publish_runs_once_after_storage_before_ready(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = cache.try_acquire("a")
        called = []

        def publish():
            self.assertEqual(entry.tier, "cpu")
            self.assertFalse(entry.is_done)
            self.assertEqual(cache.try_acquire("a")[0], "in_progress")
            with self.assertRaises(TimeoutError):
                entry.wait_ready(timeout=0)
            called.append(True)

        self.assertTrue(
            cache.complete("a", entry, torch.ones(4), before_publish=publish)
        )
        self.assertFalse(
            cache.complete("a", entry, torch.zeros(4), before_publish=publish)
        )
        self.assertEqual(called, [True])
        self.assertTrue(torch.equal(entry.wait(timeout=0), torch.ones(4)))

    def test_duplicate_completion_preserves_winning_storage_layout(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = cache.try_acquire("image")
        payload = torch.ones(4)
        candidate = (torch.zeros(4), torch.ones(2))

        def duplicate():
            self.assertFalse(cache.complete("image", entry, candidate))
            self.assertEqual(entry.original_devices, torch.device("cpu"))

        self.assertTrue(
            cache.complete("image", entry, payload, before_publish=duplicate)
        )
        torch.testing.assert_close(entry.wait(timeout=0), payload)

    def test_before_publish_error_rolls_back_and_wakes_waiters(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = cache.try_acquire("a")

        def publish():
            raise RuntimeError("hash publication failed")

        with self.assertRaisesRegex(RuntimeError, "hash publication failed"):
            cache.complete("a", entry, torch.ones(4), before_publish=publish)
        with self.assertRaisesRegex(RuntimeError, "hash publication failed"):
            entry.wait(timeout=0)
        self.assertIsNone(cache.peek("a"))
        self.assertEqual(entry.pool_owners, [])
        self.assertEqual(cache.stats()["cpu_pool_used_bytes"], 0)

    def test_cache_reads_release_outputs_without_cyclic_gc(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=65536)
        _, entry = cache.try_acquire("image")
        entry.complete(torch.full((16384,), 7.0))
        _assert_read_copies_are_released(self, entry, "cpu")

    def test_completion_failure_rolls_back_before_and_after_admission(self):
        for after_admission in (False, True):
            with self.subTest(after_admission=after_admission):
                cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
                original = cache._on_complete
                refs = []

                def fail_completion(key, entry, result):
                    if after_admission:
                        original(key, entry, result)
                    raise RuntimeError("cache completion failed")

                with patch.object(cache, "_on_complete", new=fail_completion):
                    for index in range(8):
                        key = f"failed-{index}"
                        _, entry = cache.try_acquire(key)
                        result = torch.ones(4)
                        refs.append(weakref.ref(result))
                        with self.assertRaisesRegex(RuntimeError, "completion failed"):
                            entry.complete(result)
                        with self.assertRaisesRegex(RuntimeError, "completion failed"):
                            entry.wait(timeout=0)
                        self.assertTrue(entry.is_done)
                        self.assertIsNone(entry.result)
                        self.assertIsNone(cache.peek(key))
                        self.assertEqual(entry.pool_owners, [])
                        del result, entry
                gc.collect()
                self.assertTrue(all(ref() is None for ref in refs))
                stats = cache.stats()
                self.assertEqual(stats["pending_entries"], 0)
                self.assertEqual(stats["resident_bytes"], 0)
                self.assertEqual(stats["cpu_pool_used_bytes"], 0)
                state, replacement = cache.try_acquire("failed-0")
                self.assertEqual(state, "miss")
                replacement.complete(torch.ones(4))
                self.assertTrue(torch.equal(replacement.wait(), torch.ones(4)))

    def test_completion_is_not_published_while_callback_is_running(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = cache.try_acquire("pending")
        started, release = threading.Event(), threading.Event()
        original = cache._on_complete

        def slow_completion(key, current, result):
            started.set()
            self.assertTrue(release.wait(timeout=2))
            original(key, current, result)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            with patch.object(cache, "_on_complete", new=slow_completion):
                completed = pool.submit(entry.complete, torch.ones(4))
                try:
                    self.assertTrue(started.wait(timeout=2))
                    self.assertFalse(entry.is_done)
                    self.assertEqual(cache.try_acquire("pending")[0], "in_progress")
                    self.assertFalse(entry.complete(torch.zeros(4)))
                    self.assertFalse(entry.fail(RuntimeError("duplicate transition")))
                    with self.assertRaises(TimeoutError):
                        entry.wait_ready(timeout=0)
                finally:
                    release.set()
                self.assertTrue(completed.result(timeout=2))
        self.assertTrue(entry.is_done)
        self.assertTrue(torch.equal(entry.wait(), torch.ones(4)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_active_tensor_survives_demotion_eviction_and_same_key_replacement(self):
        cache = MMEmbeddingCache(gpu_max_bytes=128, cpu_max_bytes=128)
        _, entry = cache.try_acquire("image")
        expected = torch.arange(32, dtype=torch.float32, device="cuda").reshape(4, 8)
        entry.complete((expected, None))
        held = entry.wait()[0]
        cache.resize(0, 128)
        self.assertEqual(entry.result[0].device.type, "cpu")
        cache.resize(0, 0)
        cache.resize(128, 128)
        _, replacement = cache.try_acquire("image")
        replacement.complete((torch.full((4, 8), 99.0, device="cuda"), None))
        self.assertNotEqual(held.data_ptr(), replacement.wait()[0].data_ptr())
        self.assertTrue(
            torch.equal(
                held, torch.arange(32, dtype=torch.float32, device="cuda").reshape(4, 8)
            )
        )
        cache.clear()
        self.assertTrue(torch.equal(held, expected))

    def test_variable_sizes_and_lru(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        entries = {}
        for key, rows in (("a", 2), ("b", 4), ("c", 2)):
            _, entry = cache.try_acquire(key)
            entry.complete((torch.full((rows, 2), float(rows)), None))
            entries[key] = entry
        self.assertEqual(cache.stats()["resident_bytes"], 64)
        cache.try_acquire("a")
        _, latest = cache.try_acquire("d")
        latest.complete((torch.zeros(4, 2), None))
        self.assertIsNone(cache.peek("b"))
        self.assertIs(cache.peek("a"), entries["a"])
        self.assertIs(cache.peek("c"), entries["c"])
        self.assertEqual(cache.stats()["resident_bytes"], 64)

    def test_backing_storage_and_extra_outputs_are_charged(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=512)
        batch = torch.ones(100)
        position = torch.ones(2, dtype=torch.int64)
        extra = torch.ones(8)
        _, entry = cache.try_acquire("view")
        # Pool insertion compacts views instead of retaining the 400-byte batch.
        result = ([batch[:2].view(1, 2), batch[10:12].view(1, 2)], position, extra)
        entry.complete(result)
        self.assertEqual(cache.stats()["resident_bytes"], 8 + 8 + 16 + 32)
        self.assertEqual(cache.stats()["resident_tokens"], 2)
        cache.remove("view")
        self.assertEqual(cache.stats()["resident_bytes"], 0)
        # Evicting the index entry does not invalidate a waiting request.
        actual = entry.wait()
        self.assertEqual(actual[0][0].tolist(), [[1.0, 1.0]])
        self.assertEqual(actual[0][1].tolist(), [[1.0, 1.0]])

    def test_oversized_result_bypasses_cache_without_flushing_small_results(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        _, small = cache.try_acquire("small")
        small.complete(torch.ones(4))
        _, large = cache.try_acquire("large")
        result = torch.arange(100)
        large.complete(result)
        self.assertIs(cache.peek("small"), small)
        self.assertIsNone(cache.peek("large"))
        self.assertEqual(cache.stats()["resident_bytes"], 16)
        self.assertIs(large.wait(), result)

    def test_pending_dedup_survives_resize_and_disabled_completion(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=16)
        _, pending = cache.try_acquire("pending")
        self.assertIs(cache.try_acquire("pending")[1], pending)
        _, ready = cache.try_acquire("ready")
        ready.complete(torch.ones(4))
        cache.resize(0, 0)
        self.assertIsNone(cache.peek("ready"))
        self.assertEqual(cache.stats()["resident_bytes"], 0)
        pending.complete(torch.ones(2))
        self.assertIsNone(cache.peek("pending"))
        self.assertEqual(pending.wait().numel(), 2)
        cache.resize(0, 16)
        self.assertEqual(cache.try_acquire("pending")[0], "miss")

    def test_concurrent_acquire_and_completion(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=128)
        barrier = threading.Barrier(8)

        def acquire(_):
            barrier.wait(timeout=5)
            return cache.try_acquire("shared")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(pool.map(acquire, range(8)))
        self.assertEqual(sum(state == "miss" for state, _ in claims), 1)
        entry = claims[0][1]
        self.assertTrue(all(claimed is entry for _, claimed in claims))
        result = torch.ones(4)
        entry.complete(result)
        self.assertTrue(
            all(torch.equal(claimed.wait(), result) for _, claimed in claims)
        )

        def complete(i):
            _, current = cache.try_acquire(str(i))
            value = torch.full((i % 8 + 1,), i, dtype=torch.int32)
            current.complete(value)
            self.assertTrue(torch.equal(current.wait(), value))
            self.assertLessEqual(cache.stats()["resident_bytes"], 128)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(complete, range(80)))
        self.assertEqual(cache.stats()["pending_entries"], 0)

    def test_removed_pending_completion_cannot_charge_replacement(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        _, old = cache.try_acquire("key")
        cache.remove("key")
        _, new = cache.try_acquire("key")
        old.complete(torch.ones(100))
        new.complete(torch.ones(2))
        self.assertIs(cache.peek("key"), new)
        self.assertEqual(cache.stats()["resident_bytes"], 8)

    def test_cpu_pool_reuses_one_arena_without_mutating_returned_values(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        arena_ptr = cache._cpu_pool._storage.data_ptr()
        _, first = cache.try_acquire("first")
        first.complete(torch.arange(8, dtype=torch.float32))
        held = first.wait()
        cache.remove("first")

        _, second = cache.try_acquire("second")
        second.complete(torch.full((8,), 9.0))
        self.assertEqual(cache._cpu_pool._storage.data_ptr(), arena_ptr)
        self.assertEqual(held.tolist(), list(map(float, range(8))))
        self.assertEqual(second.wait().tolist(), [9.0] * 8)
        stats = cache.stats()
        self.assertEqual(stats["cpu_pool_capacity_bytes"], 32)
        self.assertEqual(stats["cpu_pool_used_bytes"], 32)

    def test_cpu_pool_evicts_lru_to_coalesce_fragmented_space(self):
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        entries = {}
        for key in ("a", "b", "c", "d"):
            _, entry = cache.try_acquire(key)
            entry.complete(torch.ones(2))
            entries[key] = entry
        cache.remove("b")
        cache.remove("d")

        _, large = cache.try_acquire("large")
        large.complete(torch.arange(4, dtype=torch.float32))
        self.assertIsNone(cache.peek("a"))
        self.assertIs(cache.peek("c"), entries["c"])
        self.assertIs(cache.peek("large"), large)
        self.assertEqual(large.wait().tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(cache.stats()["cpu_pool_used_bytes"], 24)


@unittest.skipUnless(
    torch.cuda.is_available(), "requires CUDA for actual tier transfers"
)
class EmbeddingGpuCpuTest(unittest.TestCase):
    def test_gpu_reads_release_outputs_without_cyclic_gc(self):
        for gpu_bytes, evict_gpu in ((65536, False), (0, False), (65536, True)):
            with self.subTest(gpu_bytes=gpu_bytes, evict_gpu=evict_gpu):
                cache = MMEmbeddingCache(gpu_bytes, 131072)
                _, entry = cache.try_acquire("image")
                entry.complete(torch.full((16384,), 7.0, device="cuda"))
                if evict_gpu:
                    self.add(cache, 2, count=16384)
                before = torch.cuda.memory_allocated()
                _assert_read_copies_are_released(self, entry, "cuda")
                self.assertLessEqual(torch.cuda.memory_allocated(), before)

    def add(self, cache, key, count=8):
        _, entry = cache.try_acquire(str(key))
        value = torch.full((count,), float(key), device="cuda")
        entry.complete(value)
        return entry

    def test_gpu_spill_cpu_promotion_and_cpu_lru_eviction(self):
        cache = MMEmbeddingCache(gpu_max_bytes=32, cpu_max_bytes=64)
        hashes = MMHashKeyCache(max_bytes=8192)
        a = self.add(cache, 1)
        hashes.put("1", [torch.tensor([91])], a.generation)
        b = self.add(cache, 2)
        c = self.add(cache, 3)
        self.assertEqual(a.result.device.type, "cpu")
        self.assertEqual(c.result.device.type, "cuda")
        before = cache.stats()
        self.assertTrue(hashes.metadata(["1"], cache)["entries"][0]["hit"])
        self.assertEqual(cache.stats(), before)
        self.assertEqual(cache.try_acquire("1")[0], "complete")
        restored = a.wait()
        self.assertEqual(restored.device, torch.device("cuda:0"))
        self.assertEqual(restored.tolist(), [1.0] * 8)
        self.assertEqual(c.result.device.type, "cpu")
        self.assertEqual(cache.stats()["promotion"], 1)
        self.assertEqual(hashes.get("1", a.generation)[0].tolist(), [91])
        self.add(cache, 4)
        self.assertIsNone(cache.peek("2"))
        self.assertEqual(cache.stats()["gpu_resident_bytes"], 32)
        self.assertEqual(cache.stats()["cpu_resident_bytes"], 64)
        # Both an already-returned tensor and an evicted entry remain usable.
        self.assertEqual(restored.tolist(), [1.0] * 8)
        self.assertEqual(b.wait().tolist(), [2.0] * 8)
        self.assertIsNone(cache.peek("2"))

    def test_mixed_devices_nested_outputs_views_and_dtypes_round_trip(self):
        cache = MMEmbeddingCache(gpu_max_bytes=512, cpu_max_bytes=2048)
        batch = torch.arange(128, device="cuda", dtype=torch.bfloat16)
        embedding = batch[8:16].view(2, 4)
        position = torch.arange(4, dtype=torch.int64)
        extra = torch.arange(6, device="cuda", dtype=torch.int16).reshape(2, 3).t()
        result = ([embedding, embedding], position, {"extra": extra, "none": None})
        _, entry = cache.try_acquire("mixed")
        entry.complete(result)
        generation = entry.generation
        self.add(cache, 2, count=128)
        self.assertEqual(entry.result[0][0].device.type, "cpu")
        self.assertIs(entry.result[0][0], entry.result[0][1])
        self.assertIsNot(entry.result[1], position)
        self.assertTrue(torch.equal(entry.result[1], position))
        actual = entry.wait()
        self.assertEqual(entry.generation, generation)
        for expected, got in (
            (embedding, actual[0][0]),
            (position, actual[1]),
            (extra, actual[2]["extra"]),
        ):
            self.assertEqual(got.device, expected.device)
            self.assertEqual(got.dtype, expected.dtype)
            self.assertEqual(got.shape, expected.shape)
            self.assertTrue(torch.equal(got, expected))
        self.assertIs(actual[0][0], actual[0][1])
        self.assertIsNone(actual[2]["none"])
        self.assertLessEqual(cache.stats()["gpu_resident_bytes"], 512)
        self.assertLessEqual(cache.stats()["cpu_resident_bytes"], 2048)

    def test_disable_either_tier_and_oversized_results(self):
        for gpu_bytes in (0, 16):
            cache = MMEmbeddingCache(gpu_max_bytes=gpu_bytes, cpu_max_bytes=64)
            entry = self.add(cache, 1)
            self.assertEqual(entry.tier, "cpu")
            self.assertEqual(entry.wait().device.type, "cuda")
            self.assertEqual(entry.tier, "cpu")
            self.assertEqual(cache.stats()["gpu_resident_bytes"], 0)
            huge = self.add(cache, 2, count=100)
            self.assertIsNone(cache.peek("2"))
            self.assertIs(cache.peek("1"), entry)
            self.assertEqual(huge.wait().tolist(), [2.0] * 100)
        cache = MMEmbeddingCache(gpu_max_bytes=32, cpu_max_bytes=0)
        first = self.add(cache, 1)
        self.add(cache, 2)
        self.assertIsNone(cache.peek("1"))
        self.assertEqual(cache.stats()["cpu_resident_bytes"], 0)
        self.assertEqual(first.wait().device.type, "cuda")

    def test_concurrent_cpu_hits_promote_once_and_return_independent_values(self):
        cache = MMEmbeddingCache(gpu_max_bytes=32, cpu_max_bytes=64)
        entry = self.add(cache, 1)
        self.add(cache, 2)
        barrier = threading.Barrier(8)

        def read(_):
            _, claimed = cache.try_acquire("1")
            barrier.wait(timeout=5)
            return claimed.wait(timeout=5)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read, range(8)))
        self.assertTrue(all(value.tolist() == [1.0] * 8 for value in results))
        self.assertEqual(len({value.data_ptr() for value in results}), len(results))
        self.assertEqual(cache.stats()["promotion"], 1)
        self.assertEqual(entry.tier, "gpu")
        self.assertEqual(results[0].tolist(), [1.0] * 8)

    def test_concurrent_insert_hit_evict_and_clear_preserve_each_value(self):
        cache = MMEmbeddingCache(gpu_max_bytes=128, cpu_max_bytes=256)

        def request(i):
            key = str(i % 13)
            state, entry = cache.try_acquire(key)
            if state == "miss":
                entry.complete(torch.full((8,), float(key), device="cuda"))
            value = entry.wait(timeout=10)
            self.assertEqual(value.device.type, "cuda")
            self.assertEqual(value.tolist(), [float(key)] * 8)
            stats = cache.stats()
            self.assertLessEqual(stats["gpu_resident_bytes"], 128)
            self.assertLessEqual(stats["cpu_resident_bytes"], 256)
            if i % 19 == 0:
                cache.clear()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(request, range(160)))
        cache.clear()
        self.assertEqual(cache.stats()["resident_bytes"], 0)

    def test_promotion_failure_keeps_cpu_generation_for_retry(self):
        cache = MMEmbeddingCache(gpu_max_bytes=32, cpu_max_bytes=64)
        entry = self.add(cache, 1)
        self.add(cache, 2)
        generation = entry.generation
        with patch(
            "rtp_llm.multimodal.mm_embedding_cache._copy_pooled_result_to_devices",
            side_effect=torch.OutOfMemoryError("test H2D allocation"),
        ):
            with self.assertRaises(torch.OutOfMemoryError):
                entry.wait()
        self.assertIs(cache.peek("1"), entry)
        self.assertEqual(entry.generation, generation)
        self.assertEqual(entry.result.device.type, "cpu")
        self.assertEqual(entry.wait().tolist(), [1.0] * 8)
        self.assertEqual(entry.tier, "gpu")

    def test_spill_failure_does_not_fail_completed_computation(self):
        from rtp_llm.multimodal.mm_embedding_cache import _pool_result

        cache = MMEmbeddingCache(gpu_max_bytes=32, cpu_max_bytes=64)
        a = self.add(cache, 1)

        calls = 0

        def fail_first(result, devices, gpu_pool, cpu_pool):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise MemoryError("test host allocation")
            return _pool_result(result, devices, gpu_pool, cpu_pool)

        with patch(
            "rtp_llm.multimodal.mm_embedding_cache._pool_result",
            side_effect=fail_first,
        ):
            b = self.add(cache, 2)
        self.assertIsNone(cache.peek("1"))
        self.assertIs(cache.peek("2"), b)
        self.assertEqual(b.wait().tolist(), [2.0] * 8)
        self.assertEqual(a.wait().tolist(), [1.0] * 8)
        self.assertEqual(cache.stats()["transfer_error"], 1)

    def test_metadata_and_hot_reads_do_not_wait_for_an_unrelated_spill(self):
        from rtp_llm.multimodal.mm_embedding_cache import _pool_result

        cache = MMEmbeddingCache(gpu_max_bytes=64, cpu_max_bytes=64)
        a = self.add(cache, 1)
        b = self.add(cache, 2)
        entered, release = threading.Event(), threading.Event()

        def copy(result, devices, gpu_pool, cpu_pool):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release spill")
            return _pool_result(result, devices, gpu_pool, cpu_pool)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            with patch("rtp_llm.multimodal.mm_embedding_cache._pool_result", copy):
                inserting = pool.submit(self.add, cache, 3)
                try:
                    self.assertTrue(entered.wait(timeout=5))

                    def probe():
                        self.assertIs(cache.peek("1"), a)
                        self.assertEqual(
                            cache.try_acquire("2")[1].wait().tolist(), [2.0] * 8
                        )
                        cache.stats()

                    pool.submit(probe).result(timeout=2)
                finally:
                    release.set()
                inserting.result(timeout=5)
        self.assertEqual(a.tier, "cpu")
        self.assertEqual(b.tier, "gpu")

    def test_resize_spills_and_old_waiter_cannot_replace_new_generation(self):
        cache = MMEmbeddingCache(gpu_max_bytes=64, cpu_max_bytes=64)
        a = self.add(cache, 1)
        b = self.add(cache, 2)
        cache.resize(0, 64)
        self.assertEqual(a.tier, "cpu")
        self.assertEqual(b.tier, "cpu")
        cache.resize(0, 32)
        self.assertIsNone(cache.peek("1"))
        cache.resize(32, 64)
        replacement = self.add(cache, 1)
        self.assertNotEqual(replacement.generation, a.generation)
        a.wait()
        self.assertIs(cache.peek("1"), replacement)
        cache.resize(0, 0)
        self.assertEqual(cache.stats()["resident_bytes"], 0)
        self.assertEqual(cache.stats()["resident_entries"], 0)
        self.assertEqual(b.wait().tolist(), [2.0] * 8)

    def test_wait_timeout_includes_transfer_queue(self):
        cache = MMEmbeddingCache(gpu_max_bytes=32, cpu_max_bytes=64)
        entry = self.add(cache, 1)
        self.add(cache, 2)
        with cache._transfer_lock:
            with self.assertRaises(TimeoutError):
                entry.wait(timeout=0.01)
        self.assertEqual(entry.wait().tolist(), [1.0] * 8)

    def test_gpu_only_cache_restores_glm_positions_and_layout_to_cpu(self):
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMEmbeddingCache

        embedding = torch.arange(32, dtype=torch.float32, device="cuda").reshape(4, 8)
        positions = torch.arange(12, dtype=torch.int32).reshape(4, 3)
        layout = torch.tensor([-54540054, 1, 0, 0], dtype=torch.int32)
        for cache_cls in (MMEmbeddingCache, NativeMMEmbeddingCache):
            with self.subTest(cache=cache_cls.__name__):
                cache = cache_cls(gpu_max_bytes=256, cpu_max_bytes=0)
                self.addCleanup(cache.close)
                _, entry = cache.try_acquire("image")
                entry.complete(([embedding], [positions], [layout]))
                state, hit = cache.try_acquire("image")
                self.assertEqual(state, "complete")
                self.assertEqual(cache.resident_tier("image"), "gpu")
                self.assertEqual(cache.stats()["cpu_resident_bytes"], 0)
                self.assertEqual(cache.stats()["gpu_resident_bytes"], 192)
                for actual, expected in zip(hit.wait(), (embedding, positions, layout)):
                    torch.testing.assert_close(actual[0], expected, check_device=True)

    def test_cpu_metadata_on_gpu_entries_counts_against_cpu_budget(self):
        cache = MMEmbeddingCache(gpu_max_bytes=64, cpu_max_bytes=8)
        for key in ("1", "2"):
            _, entry = cache.try_acquire(key)
            entry.complete((torch.ones(4, device="cuda"), torch.ones(2)))
        self.assertIsNone(cache.peek("1"))
        self.assertEqual(cache.stats()["gpu_resident_bytes"], 16)
        self.assertEqual(cache.stats()["cpu_resident_bytes"], 8)

    def test_non_default_producer_stream_and_storage_release(self):
        import weakref

        cache = MMEmbeddingCache(gpu_max_bytes=4096, cpu_max_bytes=8192)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            value = torch.arange(1024, device="cuda", dtype=torch.float32) * 3
            ref = weakref.ref(value)
            _, entry = cache.try_acquire("stream")
            entry.complete(value)
        del value
        self.add(cache, 2, count=1024)
        self.assertIsNone(ref())
        with torch.cuda.stream(torch.cuda.Stream()):
            actual = entry.wait()
            expected = torch.arange(1024, device="cuda", dtype=torch.float32) * 3
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(entry.tier, "gpu")


class HashCapacityTest(unittest.TestCase):
    def test_native_oversized_glm_entry_retains_only_current_routing_grid(self):
        from rtp_llm.multimodal.mm_embedding_cache import MMRoutingSegment
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMEmbeddingCache

        cache = NativeMMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=1)
        self.addCleanup(cache.close)
        hashes = MMHashKeyCache(max_bytes=8192)
        grid = (MMRoutingSegment(1, 2, (), ()),)
        rows = [torch.tensor([5, 6])]
        _, old = cache.try_acquire("image")
        old.complete(torch.ones(16))
        self.assertIsNone(cache.peek("image"))
        hashes.put_for_entry("image", rows, old, cache, routing_segments=grid)
        self.assertEqual(hashes.get_with_routing("image", old.generation)[1], grid)
        _, pending = cache.try_acquire("image")
        cache.resize(0, 0)
        self.assertIsNone(cache.peek("image"))
        _, current = cache.try_acquire("image")
        current.complete(torch.ones(16))
        hashes.put_for_entry(
            "image", rows, current, cache, routing_segments=grid, allow_uncached=True
        )
        pending.complete(torch.ones(16))
        hashes.put_for_entry("image", rows, pending, cache, routing_segments=grid)
        hashes.put_for_entry("image", rows, old, cache, routing_segments=grid)
        self.assertEqual(hashes.get_with_routing("image", current.generation)[1], grid)

    def test_disabling_cache_retires_pending_generation_from_future_claims(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, older = embeddings.try_acquire("image")
        embeddings.resize(0, 0)
        _, newer = embeddings.try_acquire("image")
        newer.complete(torch.ones(1))
        self.assertIsNone(embeddings.peek("image"))

        hashes.put_for_entry(
            "image", [torch.tensor([9])], newer, embeddings, allow_uncached=True
        )
        generation = newer.generation
        del newer
        embeddings.resize(0, 64)
        older.complete(torch.tensor([7]))
        hashes.put_for_entry("image", [torch.tensor([7])], older, embeddings)
        self.assertEqual(hashes.get("image", generation)[0].tolist(), [9])
        self.assertEqual(older.wait(timeout=1).tolist(), [7])
        state, fresh = embeddings.try_acquire("image")
        self.assertEqual(state, "miss")
        self.assertIsNot(fresh, older)
        fresh.complete(torch.ones(1))

        embeddings.remove("image")
        hashes.clear()
        self.assertIsNone(embeddings.peek("image"))
        hashes.put_for_entry("image", [torch.tensor([11])], fresh, embeddings)
        self.assertEqual(hashes.keys(), [])

    def test_capacity_eviction_is_linearized_with_generation_validation(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=1)
        for key in ("ref-a", "ref-b"):
            hashes.put(key, [torch.tensor([1])], "x" * 32)
        hashes.resize(hashes.stats()["resident_bytes"])
        _, older = embeddings.try_acquire("image")
        older.complete(torch.ones(1))
        checked, resume = threading.Event(), threading.Event()
        keys_at_check = []
        validation = embeddings._with_current_entry

        def check(key, entry, action, **kwargs):
            current = validation(key, entry, action, **kwargs)
            if current and not checked.is_set():
                # `put_for_entry` owns the hash lock in this worker, so its
                # guarded mutation has finished and no other writer can race.
                keys_at_check.extend(hashes._entries)
                checked.set()
                if not resume.wait(5):
                    raise TimeoutError("Generation check was not released")
            return current

        with (
            patch.object(embeddings, "_with_current_entry", side_effect=check),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
        ):
            write = pool.submit(
                hashes.put_for_entry, "image", [torch.tensor([7])], older, embeddings
            )
            try:
                self.assertTrue(checked.wait(5))
                _, newer = embeddings.try_acquire("image")
                newer.complete(torch.ones(1))
            finally:
                resume.set()
            write.result(timeout=5)

        self.assertEqual(keys_at_check, ["ref-b"])
        self.assertEqual(hashes.keys(), keys_at_check)
        self.assertIsNone(hashes.get("image", older.generation))

    def test_only_latest_capacity_bypass_can_publish_hashes(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=1)
        _, older = embeddings.try_acquire("image")
        older.complete(torch.ones(1))
        self.assertIsNone(embeddings.peek("image"))
        hashes.put_for_entry("image", [torch.tensor([7])], older, embeddings)
        self.assertEqual(hashes.get("image", older.generation)[0].tolist(), [7])

        _, newer = embeddings.try_acquire("image")
        newer.complete(torch.ones(1))
        self.assertIsNone(embeddings.peek("image"))
        hashes.put_for_entry("image", [torch.tensor([9])], newer, embeddings)
        generation = newer.generation
        del newer
        hashes.put_for_entry("image", [torch.tensor([11])], older, embeddings)
        self.assertEqual(hashes.get("image", generation)[0].tolist(), [9])

        _, removed = embeddings.try_acquire("image")
        removed.complete(torch.ones(1))
        embeddings.remove("image")
        hashes.put_for_entry("image", [torch.tensor([13])], removed, embeddings)
        self.assertEqual(hashes.get("image", generation)[0].tolist(), [9])

    def test_stale_generation_cannot_replace_hashes_after_a_copy(self):
        cache = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, stale = embeddings.try_acquire("image")
        stale.complete(torch.ones(1))
        copying, resume = threading.Event(), threading.Event()
        stale_hash = torch.tensor([7], dtype=torch.int32)
        original_detach = torch.Tensor.detach

        def detach(tensor):
            if tensor is stale_hash:
                copying.set()
                if not resume.wait(5):
                    raise TimeoutError("Stale hash copy was not released")
            return original_detach(tensor)

        with (
            patch.object(torch.Tensor, "detach", detach),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
        ):
            stale_write = pool.submit(
                cache.put_for_entry, "image", [stale_hash], stale, embeddings
            )
            try:
                self.assertTrue(copying.wait(5))
                embeddings.remove("image")
                _, current = embeddings.try_acquire("image")
                current.complete(torch.ones(1))
                cache.put_for_entry("image", [torch.tensor([9])], current, embeddings)
            finally:
                resume.set()
            stale_write.result(timeout=5)

        self.assertEqual(cache.get("image", current.generation)[0].tolist(), [9])
        self.assertIsNone(cache.get("image", stale.generation))
        cache.put_for_entry("image", [torch.ones(4096)], stale, embeddings)
        self.assertEqual(cache.get("image", current.generation)[0].tolist(), [9])

    def test_before_publish_error_rolls_back_and_wakes_waiters(self):
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = embeddings.try_acquire("image")

        def fail():
            self.assertFalse(entry.is_done)
            self.assertEqual(entry.tier, "cpu")
            raise RuntimeError("hash publication failed")

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            reader = pool.submit(entry.wait, 5)
            with self.assertRaisesRegex(RuntimeError, "hash publication failed"):
                embeddings.complete("image", entry, torch.ones(1), before_publish=fail)
            with self.assertRaisesRegex(RuntimeError, "hash publication failed"):
                reader.result(timeout=5)

        self.assertIsNone(embeddings.peek("image"))
        self.assertIsNone(entry.result)
        self.assertEqual(embeddings.resident_tiers(["image"]), {})
        self.assertEqual(embeddings.try_acquire("image")[0], "miss")

    def test_live_generation_publication_is_idempotent_without_tensor_copies(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = embeddings.try_acquire("a")
        entry.complete(torch.ones(4))
        value = [torch.tensor([1, 2], dtype=torch.int32)]
        hashes.put_for_entry("a", value, entry, embeddings)
        stored = hashes._entries["a"]
        before = hashes.stats()
        with patch.object(
            torch.Tensor, "clone", side_effect=AssertionError("duplicate copy")
        ):
            for _ in range(20):
                hashes.put_for_entry("a", value, entry, embeddings)
        self.assertIs(hashes._entries["a"], stored)
        self.assertEqual(hashes.stats(), before)

    def test_live_generation_approval_never_downgrades_or_crosses_generation(self):
        from rtp_llm.multimodal.greennet_hook import GreenNetVerdict

        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, old = embeddings.try_acquire("a")
        old.complete(torch.ones(4))
        value = [torch.tensor([1], dtype=torch.int32)]
        hashes.put_for_entry("a", value, old, embeddings)
        self.assertFalse(hashes.greennet_passed("a"))
        old.set_greennet_verdict(GreenNetVerdict(passed=True))
        hashes.put_for_entry("a", value, old, embeddings)
        old.set_greennet_verdict(GreenNetVerdict(passed=True), checked=False)
        hashes.put_for_entry("a", value, old, embeddings)
        self.assertTrue(hashes.greennet_passed("a"))
        embeddings.remove("a")
        _, new = embeddings.try_acquire("a")
        new.complete(torch.ones(4))
        hashes.put_for_entry("a", [torch.tensor([2])], new, embeddings)
        old.set_greennet_verdict(GreenNetVerdict(passed=True))
        hashes.put_for_entry("a", value, old, embeddings)
        hashes.put_for_entry("a", [torch.ones(8192)], old, embeddings)
        self.assertFalse(hashes.greennet_passed("a"))
        self.assertEqual(hashes.get("a", new.generation)[0].tolist(), [2])

    def test_stale_writer_during_cpu_copy_cannot_replace_new_generation(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, old = embeddings.try_acquire("a")
        old.complete(torch.ones(4))
        cloning, release = threading.Event(), threading.Event()
        original_clone = torch.Tensor.clone

        def clone(tensor, *args, **kwargs):
            if threading.current_thread().name.startswith("old-publisher"):
                cloning.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("publisher not released")
            return original_clone(tensor, *args, **kwargs)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="old-publisher"
        ) as pool:
            with patch.object(torch.Tensor, "clone", new=clone):
                future = pool.submit(
                    hashes.put_for_entry, "a", [torch.tensor([1])], old, embeddings
                )
                try:
                    self.assertTrue(cloning.wait(timeout=5))
                    embeddings.remove("a")
                    _, new = embeddings.try_acquire("a")
                    new.complete(torch.ones(4))
                    hashes.put_for_entry("a", [torch.tensor([2])], new, embeddings)
                finally:
                    release.set()
                future.result(timeout=5)
        self.assertIsNone(hashes.get("a", old.generation))
        self.assertEqual(hashes.get("a", new.generation)[0].tolist(), [2])

    def test_concurrent_publications_allocate_only_once(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=64)
        _, entry = embeddings.try_acquire("a")
        entry.complete(torch.ones(4))
        cloning, release = threading.Event(), threading.Event()
        original_clone = torch.Tensor.clone

        def clone(tensor, *args, **kwargs):
            cloning.set()
            if not release.wait(timeout=5):
                raise TimeoutError("publisher not released")
            return original_clone(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "clone", new=clone):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                args = ("a", [torch.tensor([1, 2])], entry, embeddings)
                first = pool.submit(hashes.put_for_entry, *args)
                try:
                    self.assertTrue(cloning.wait(timeout=5))
                    futures = [
                        pool.submit(hashes.put_for_entry, *args) for _ in range(7)
                    ]
                    for future in futures:
                        future.result(timeout=5)
                    self.assertGreater(hashes.stats()["building_bytes"], 0)
                finally:
                    release.set()
                first.result(timeout=5)
        self.assertEqual(hashes.get("a", entry.generation)[0].tolist(), [1, 2])

    def test_approval_follows_hash_lifetime_and_replacement(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        _, entry = embeddings.try_acquire("a")
        entry.complete(torch.ones(2))
        hashes.put("a", [torch.tensor([1, 2])], entry.generation, greennet_passed=True)
        embeddings.clear()
        item = hashes.metadata(["a"], embeddings)["entries"][0]
        self.assertTrue(item["greennet_passed"])
        self.assertFalse(item["embedding_hit"])
        self.assertTrue(hashes.greennet_passed("a"))
        hashes.put("a", [torch.tensor([3])], "new-uninspected")
        self.assertFalse(hashes.greennet_passed("a"))
        hashes.put("a", [torch.tensor([4])], "approved", greennet_passed=True)
        hashes.resize(0)
        self.assertFalse(hashes.greennet_passed("a"))
        self.assertFalse(
            hashes.metadata(["a"], embeddings)["entries"][0]["greennet_passed"]
        )

    def test_capacity_accounts_for_hash_length_and_python_metadata(self):
        cache = MMHashKeyCache(max_bytes=5120)
        for i in range(3):
            cache.put(str(i), [torch.ones(1)], "g")
        self.assertEqual(cache.stats()["resident_entries"], 3)
        self.assertGreater(cache.stats()["resident_bytes"], 3 * 4)
        cache.put("big", [torch.ones(1024)], "g")
        self.assertEqual(cache.keys(), ["big"])
        self.assertLessEqual(cache.stats()["resident_bytes"], 5120)
        self.assertGreater(cache.stats()["resident_bytes"], 1024 * 4)

    def test_replacement_resize_and_clear_balance_bytes(self):
        cache = MMHashKeyCache(max_bytes=8192)
        cache.put("a", [torch.ones(8)], "g")
        first_size = cache.stats()["resident_bytes"]
        cache.put("a", [torch.ones(32)], "g")
        self.assertEqual(cache.stats()["resident_bytes"], first_size + 24 * 4)
        cache.put("a", [torch.ones(8)], "g")
        self.assertEqual(cache.stats()["resident_bytes"], first_size)
        cache.put("b", [torch.ones(8)], "g")
        cache.resize(first_size)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.stats()["resident_bytes"], first_size)
        cache.clear()
        self.assertEqual(cache.stats()["resident_bytes"], 0)
        self.assertEqual(cache.keys(), [])

    def test_real_hits_touch_lru_but_probes_and_wrong_generation_do_not(self):
        cache = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        for key in ("a", "b"):
            _, entry = embeddings.try_acquire(key)
            entry.complete(torch.ones(1, 2))
            cache.put(key, [torch.ones(1)], entry.generation)
        limit = cache.stats()["resident_bytes"]
        cache.resize(limit)
        self.assertTrue(cache.metadata(["a"], embeddings)["entries"][0]["hit"])
        self.assertIsNone(cache.get("a", "wrong-generation"))
        self.assertEqual(cache.keys(), ["a", "b"])
        self.assertIsNotNone(cache.get("a", embeddings.peek("a").generation))
        self.assertEqual(cache.keys(), ["b", "a"])
        cache.put("c", [torch.ones(1)], embeddings.peek("a").generation)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_cpu_owned_int32_copies_and_generation(self):
        cache = MMHashKeyCache(max_bytes=8192)
        original = torch.tensor([-1, 2147483647], dtype=torch.int64)
        cache.put("a", [original], "g1")
        original.zero_()
        hashes = cache.get("a", "g1")
        self.assertEqual(hashes[0].tolist(), [-1, 2147483647])
        self.assertEqual(hashes[0].dtype, torch.int32)
        self.assertEqual(hashes[0].device.type, "cpu")
        self.assertIsNone(cache.get("a", "g2"))

    def test_hash_cache_has_no_custom_pool(self):
        cache = MMHashKeyCache(max_bytes=8192)
        self.assertFalse(hasattr(cache, "_pool"))
        cache.put("a", [torch.arange(128, dtype=torch.int32)], "g")
        self.assertEqual(cache.get("a", "g")[0].tolist(), list(range(128)))
        stats = cache.stats()
        self.assertNotIn("pool_free_bytes", stats)
        self.assertGreater(stats["resident_bytes"], 0)
        cache.resize(0)
        self.assertEqual(cache.keys(), [])
        self.assertEqual(cache.stats()["resident_bytes"], 0)

    def test_returned_hash_survives_cache_clear_and_reuse(self):
        cache = MMHashKeyCache(max_bytes=8192)
        cache.put("a", [torch.tensor([1, 2, 3])], "g1")
        held = cache.get("a", "g1")[0]
        cache.clear()
        cache.put("b", [torch.tensor([7, 8, 9])], "g2")
        self.assertEqual(held.tolist(), [1, 2, 3])
        self.assertEqual(cache.get("b", "g2")[0].tolist(), [7, 8, 9])

    def test_oversized_update_drops_stale_generation_only(self):
        cache = MMHashKeyCache(max_bytes=4096)
        cache.put("old", [torch.ones(1)], "g1")
        cache.put("keep", [torch.ones(1)], "g1")
        cache.put("old", [torch.ones(4096)], "g2")
        self.assertEqual(cache.keys(), ["keep"])
        # Keys and generation strings count even without a hash payload.
        cache.put("x" * 8192, [], "g")
        self.assertEqual(cache.keys(), ["keep"])

    def test_hash_metadata_survives_embedding_eviction(self):
        cache = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=8)
        _, entry = embeddings.try_acquire("a")
        entry.complete(torch.ones(1, 2))
        cache.put("a", [torch.ones(1)], entry.generation)
        self.assertTrue(cache.metadata(["a"], embeddings)["entries"][0]["hit"])
        embeddings.resize(0, 0)
        self.assertEqual(cache.keys(), ["a"])
        metadata = cache.metadata(["a"], embeddings)["entries"][0]
        self.assertTrue(metadata["hit"])
        self.assertTrue(metadata["hash_hit"])
        self.assertFalse(metadata["embedding_hit"])
        self.assertIsNone(metadata["embedding_tier"])
        self.assertEqual(metadata["feature_hashes"], [1])
        self.assertEqual(metadata["entry_generation"], entry.generation)

    def test_hash_and_embedding_availability_are_independent(self):
        hashes = MMHashKeyCache(max_bytes=8192)
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=32)
        _, ready = embeddings.try_acquire("ready")
        ready.complete(torch.ones(2))
        hashes.put("history", [torch.tensor([71, 72])], "old-generation")
        embeddings.try_acquire("history")
        before = embeddings.stats(), hashes.keys(), hashes.stats()
        entries = hashes.metadata(["ready", "history", "absent"], embeddings)["entries"]
        self.assertFalse(entries[0]["hash_hit"])
        self.assertTrue(entries[0]["embedding_hit"])
        self.assertEqual(entries[0]["embedding_tier"], "cpu")
        self.assertTrue(entries[1]["hash_hit"])
        self.assertFalse(entries[1]["embedding_hit"])
        self.assertEqual(entries[1]["feature_hashes"], [71, 72])
        self.assertFalse(entries[2]["hash_hit"])
        self.assertFalse(entries[2]["embedding_hit"])
        self.assertEqual(before, (embeddings.stats(), hashes.keys(), hashes.stats()))

    def test_residency_snapshot_excludes_pending_and_does_not_touch_lru(self):
        embeddings = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=16)
        for key in ("a", "b"):
            _, entry = embeddings.try_acquire(key)
            entry.complete(torch.ones(2))
        embeddings.try_acquire("pending")
        before = embeddings.stats()
        self.assertEqual(embeddings.resident_tiers(limit=1), {"b": "cpu"})
        self.assertEqual(
            embeddings.resident_tiers(["a", "pending", "absent"]), {"a": "cpu"}
        )
        self.assertEqual(embeddings.resident_tiers(limit=0), {})
        self.assertEqual(before, embeddings.stats())
        _, latest = embeddings.try_acquire("c")
        latest.complete(torch.ones(2))
        self.assertIsNone(embeddings.peek("a"))

    def test_concurrent_puts_replacements_and_resize_stay_bounded(self):
        cache = MMHashKeyCache(max_bytes=8192)

        def write(worker):
            for i in range(30):
                cache.put(str((worker + i) % 12), [torch.arange(i * 8)], str(i))
                self.assertLessEqual(cache.stats()["resident_bytes"], 8192)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write, range(8)))
        cache.resize(0)
        cache.put("disabled", [torch.ones(1)])
        self.assertEqual(cache.stats()["resident_bytes"], 0)
        self.assertEqual(cache.keys(), [])

    def test_disabled_and_negative_budgets(self):
        with self.assertRaises(ValueError):
            MMHashKeyCache(max_bytes=-1)
        cache = MMHashKeyCache(max_bytes=0)
        self.assertFalse(cache.enabled)
        with self.assertRaises(ValueError):
            cache.resize(-1)
        for gpu, cpu in ((-1, 0), (0, -1)):
            with self.assertRaises(ValueError):
                MMEmbeddingCache(gpu_max_bytes=gpu, cpu_max_bytes=cpu)
        cache = MMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=0)
        self.assertFalse(cache.enabled)
        with self.assertRaises(ValueError):
            cache.resize(0, -1)


class NativeHashIndexTest(unittest.TestCase):
    def setUp(self):
        try:
            import librtp_compute_ops
        except ImportError:
            self.skipTest("native EMB extension is unavailable")
        if not hasattr(librtp_compute_ops, "EmbLocalHashCache"):
            self.skipTest("native EMB hash index is unavailable")
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMHashKeyCache

        with patch.dict(
            "os.environ",
            {
                "MM_EMB_NATIVE_LOCAL_CACHE": "1",
                "MM_EMB_NATIVE_LOCAL_CACHE_HOSTS": cache_module.socket.gethostname(),
            },
        ):
            self.embeddings = cache_module.ShardedMMEmbeddingCache(0, 4096, shards=1)
        self.addCleanup(self.embeddings.close)
        self.hashes = NativeMMHashKeyCache(8192)

    def test_generation_bound_publish_ignores_stale_writer(self):
        key = "key"
        original = torch.arange(5)
        replacement = torch.ones(5, dtype=torch.int32)
        _, first = self.embeddings.try_acquire(key)
        self.hashes.put_for_entry(key, [original], first, self.embeddings)
        self.assertTrue(self.hashes.mark_greennet_passed(key, first.generation))

        self.embeddings.remove(key)
        self.assertTrue(self.hashes.greennet_passed(key))
        _, second = self.embeddings.try_acquire(key)
        self.hashes.put_for_entry(key, [replacement], second, self.embeddings)
        self.hashes.put_for_entry(key, [original], first, self.embeddings)
        self.hashes.put_for_entry(key, [original], second, self.embeddings)
        self.assertIsNone(self.hashes.get(key, first.generation))
        self.assertFalse(self.hashes.greennet_passed(key))
        copy = self.hashes.get(key, second.generation)[0]
        copy.zero_()
        self.assertTrue(torch.equal(self.hashes.get(key)[0], replacement))
        self.hashes.clear()
        self.assertEqual(self.hashes.stats()["resident_entries"], 0)

    def test_metadata_batch_keeps_order_and_bounds_rows_without_touching_lru(self):
        self.hashes.put("first", [torch.arange(5)])
        self.hashes.put("second", [torch.arange(9)])
        self.hashes.put("empty", [torch.arange(20), torch.empty(0)])
        self.hashes._MAX_METADATA_ROWS = 9
        response = self.hashes.metadata(
            ["empty", "missing", "second"], self.embeddings, binary_hashes=True
        )
        self.assertEqual(
            [(item["key"], item["hash_hit"]) for item in response["entries"]],
            [("empty", False), ("missing", False), ("second", True)],
        )
        self.assertEqual(response["entries"][-1]["split_size"], [9])
        self.assertEqual(self.hashes.keys(), ["first", "second", "empty"])
        with self.assertRaisesRegex(ValueError, "exceeds row limit"):
            self.hashes.metadata(["first", "second"], self.embeddings)
        self.assertEqual(self.hashes.stats()["retired_bytes"], 0)


class CacheLockIsolationTest(unittest.TestCase):
    @contextmanager
    def paused(self, target, method):
        entered, release = threading.Event(), threading.Event()
        original = getattr(target, method)

        def slow(*args, **kwargs):
            if threading.current_thread().name.startswith("cache-slow"):
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("test did not release slow operation")
            return original(*args, **kwargs)

        with (
            patch.object(target, method, new=slow),
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="cache-slow"
            ) as pool,
        ):
            try:
                yield pool, entered
            finally:
                release.set()

    def quick(self, function, *args):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(function, *args).result(timeout=2)

    def test_read_and_metadata_leases_survive_clear_and_pool_reuse(self):
        for metadata in (False, True):
            with self.subTest(metadata=metadata):
                hashes = MMHashKeyCache(8192)
                embeddings = MMEmbeddingCache(0, 64)
                hashes.put("a", [torch.tensor([1, 2, 3])], "old", True)
                hashes.put("b", [torch.tensor([4])], "other")
                with self.paused(torch.Tensor, "clone") as (pool, entered):
                    read = (
                        pool.submit(hashes.metadata, ["a"], embeddings)
                        if metadata
                        else pool.submit(hashes.get, "a")
                    )
                    self.assertTrue(entered.wait(5))
                    self.assertEqual(self.quick(hashes.get, "b")[0].tolist(), [4])
                    self.quick(hashes.clear)
                    self.assertGreater(hashes.stats()["retired_bytes"], 0)
                    self.quick(hashes.put, "a", [torch.tensor([9, 8, 7])], "new")
                    self.assertEqual(self.quick(hashes.get, "a")[0].tolist(), [9, 8, 7])
                result = read.result(5)
                if metadata:
                    row = result["entries"][0]
                    self.assertEqual(row["feature_hashes"], [1, 2, 3])
                    self.assertEqual(row["entry_generation"], "old")
                    self.assertTrue(row["greennet_passed"])
                else:
                    self.assertEqual(result[0].tolist(), [1, 2, 3])
                self.assertEqual(hashes.stats()["retired_bytes"], 0)

    def test_pinned_bytes_are_not_reallocated_after_shrink(self):
        hashes = MMHashKeyCache(8192)
        hashes.put("a", [torch.arange(256)], "g")
        limit = hashes.stats()["resident_bytes"]
        hashes.resize(limit)
        with self.paused(torch.Tensor, "clone") as (pool, entered):
            read = pool.submit(hashes.get, "a")
            self.assertTrue(entered.wait(5))
            self.quick(hashes.resize, 0)
            self.quick(hashes.resize, limit)
            blocked = [torch.ones(256)]
            for key in ("b", "c", "d"):
                self.quick(hashes.put, key, blocked, "g")
                self.assertFalse(hashes.contains(key))
            self.assertFalse(hashes._pending)
            self.assertEqual(hashes.stats()["building_bytes"], 0)
            self.assertEqual(hashes.stats()["retired_bytes"], limit)
        self.assertEqual(read.result(5)[0].tolist(), list(range(256)))
        hashes.put("b", [torch.ones(256)], "g")
        self.assertTrue(hashes.contains("b"))

    def test_resize_does_not_block_on_reader(self):
        hashes = MMHashKeyCache(4096)
        hashes.put("a", [torch.tensor([17])])
        with self.paused(torch.Tensor, "clone") as (pool, entered):
            read = pool.submit(hashes.get, "a")
            self.assertTrue(entered.wait(5))
            self.quick(hashes.resize, 16384)
        self.assertEqual(read.result(5)[0].tolist(), [17])
        self.quick(hashes.put, "b", [torch.tensor([18])])
        self.assertTrue(hashes.contains("b"))
        self.assertEqual(hashes.stats()["max_bytes"], 16384)
        self.assertEqual(hashes.stats()["retired_bytes"], 0)

    def test_hash_copy_is_unlocked_and_clear_invalidates_builder(self):
        hashes = MMHashKeyCache(8192)
        hashes.put("b", [torch.tensor([4])])
        original_clone = torch.Tensor.clone
        entered, release = threading.Event(), threading.Event()
        writer = [None]

        def clone(tensor, *args, **kwargs):
            if threading.current_thread() is writer[0]:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("publisher not released")
            return original_clone(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "clone", new=clone):
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:

                def put():
                    writer[0] = threading.current_thread()
                    hashes.put("a", [torch.tensor([1])], "old")

                write = pool.submit(put)
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.quick(hashes.get, "b")[0].tolist(), [4])
                self.assertGreater(hashes.stats()["building_bytes"], 0)
                self.quick(hashes.clear)
                self.quick(hashes.put, "a", [torch.tensor([2])], "new")
                release.set()
                write.result(5)
        self.assertEqual(hashes.get("a", "new")[0].tolist(), [2])
        self.assertEqual(hashes.stats()["building_bytes"], 0)
        self.assertEqual(hashes.stats()["retired_bytes"], 0)

    def test_resize_invalidates_builder(self):
        hashes = MMHashKeyCache(8192)
        with self.paused(torch.Tensor, "clone") as (pool, entered):
            write = pool.submit(hashes.put, "a", [torch.arange(256)])
            self.assertTrue(entered.wait(5))
            self.quick(hashes.resize, 0)
        write.result(5)
        stats = hashes.stats()
        self.assertEqual(stats["building_bytes"], 0)
        self.assertEqual(hashes.keys(), [])

    def test_copy_exceptions_release_leases_and_builder_budget(self):
        hashes = MMHashKeyCache(8192)
        hashes.put("a", [torch.tensor([1])])
        with patch.object(
            torch.Tensor, "clone", side_effect=RuntimeError("copy failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                hashes.get("a")
        hashes.clear()
        with patch.object(
            torch.Tensor, "clone", side_effect=RuntimeError("copy failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                hashes.put("a", [torch.tensor([1])])
        stats = hashes.stats()
        for key in (
            "building_bytes",
            "retired_bytes",
            "resident_bytes",
        ):
            self.assertEqual(stats[key], 0, key)
        self.assertFalse(hashes._pending)

    def test_stale_embedding_before_reserve_releases_pending_hash(self):
        hashes = MMHashKeyCache(8192)
        embeddings = MMEmbeddingCache(0, 64)
        _, entry = embeddings.try_acquire("a")
        entry.complete(torch.ones(2))
        with_current_entry = embeddings._with_current_entry

        def evict_after_begin(key, candidate, action):
            result = with_current_entry(key, candidate, action)
            if action.__name__ == "begin":
                embeddings.remove(key)
            return result

        with patch.object(
            embeddings, "_with_current_entry", side_effect=evict_after_begin
        ):
            hashes.put_for_entry("a", [torch.tensor([1])], entry, embeddings)
        self.assertFalse(hashes._pending)
        self.assertEqual(hashes.stats()["building_bytes"], 0)

        _, replacement = embeddings.try_acquire("a")
        replacement.complete(torch.ones(2))
        hashes.put_for_entry("a", [torch.tensor([2])], replacement, embeddings)
        self.assertEqual(hashes.get("a")[0].tolist(), [2])

    def test_waiting_for_embedding_index_does_not_own_hash_index(self):
        hashes = MMHashKeyCache(8192)
        embeddings = MMEmbeddingCache(0, 64)
        _, entry = embeddings.try_acquire("a")
        entry.complete(torch.ones(2))
        hashes.put("b", [torch.tensor([4])])
        attempting = threading.Event()
        original = embeddings._with_current_entry

        def publish(*args):
            attempting.set()
            return original(*args)

        with (
            patch.object(embeddings, "_with_current_entry", side_effect=publish),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
        ):
            with embeddings._lock:
                write = pool.submit(
                    hashes.put_for_entry, "a", [torch.tensor([1])], entry, embeddings
                )
                self.assertTrue(attempting.wait(5))
                self.assertEqual(self.quick(hashes.get, "b")[0].tolist(), [4])
            write.result(5)
        self.assertEqual(hashes.get("a")[0].tolist(), [1])

    def test_detach_does_not_hold_embedding_or_hash_index(self):
        hashes = MMHashKeyCache(8192)
        embeddings = MMEmbeddingCache(0, 64)
        _, old = embeddings.try_acquire("a")
        old.complete(torch.tensor([7.0, 8.0]))
        _, other = embeddings.try_acquire("b")
        other.complete(torch.ones(2))
        with self.paused(embeddings, "_detach_pool_storage") as (pool, entered):
            remove = pool.submit(embeddings.remove, "a")
            self.assertTrue(entered.wait(5))
            self.assertIsNone(self.quick(embeddings.peek, "a"))
            self.assertIs(self.quick(embeddings.peek, "b"), other)
            self.quick(
                hashes.put_for_entry, "b", [torch.tensor([9])], other, embeddings
            )
            self.assertEqual(self.quick(hashes.get, "b")[0].tolist(), [9])
            self.quick(hashes.put_for_entry, "a", [torch.tensor([7])], old, embeddings)
            self.assertFalse(hashes.contains("a"))
        remove.result(5)
        _, replacement = embeddings.try_acquire("a")
        replacement.complete(torch.zeros(2))
        self.assertEqual(old.wait(2).tolist(), [7.0, 8.0])

    def test_remote_eviction_callback_can_probe_index(self):
        seen = []
        cache = MMEmbeddingCache(
            0,
            16,
            on_cpu_evict=lambda key, entry: seen.append(
                (key, cache.peek(key), entry.result.tolist())
            ),
        )
        _, entry = cache.try_acquire("a")
        entry.complete(torch.tensor([3.0, 4.0]))
        self.quick(cache.resize, 0, 0)
        self.assertEqual(seen, [("a", None, [3.0, 4.0])])


class HashProbeResidencyTest(unittest.TestCase):
    def check_eviction(self, hashes, native):
        from rtp_llm.server.mm_cache_metadata import (
            get_mm_cache_keys,
            get_mm_cache_metadata,
        )

        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            with (
                self.subTest(device=device),
                patch.dict(
                    "os.environ",
                    {
                        "MM_EMB_NATIVE_LOCAL_CACHE": str(int(native)),
                        "MM_EMB_NATIVE_LOCAL_CACHE_HOSTS": cache_module.socket.gethostname(),
                    },
                ),
            ):
                cache = cache_module.ShardedMMEmbeddingCache(
                    2048 if device == "cuda" else 0,
                    2048 if device == "cpu" else 0,
                    shards=1,
                )
                self.addCleanup(cache.close)
                self.assertEqual(cache.uses_native_index, native)
                engine = SimpleNamespace(
                    is_proxy_mode=False, _embedding_cache=cache, _hash_key_cache=hashes
                )
                tensor = torch.ones(256, device=device)
                for key in ("a", "b"):
                    cache.try_acquire(key)[1].complete(tensor)
                cache.try_acquire("pending")
                for key in ("a", "hash-only", "pending"):
                    hashes.put(key, [torch.tensor([1])])
                before = cache.stats()
                keys = ["a", "b", "hash-only", "pending", "absent"]
                entries = get_mm_cache_metadata(engine, keys)["entries"]
                self.assertEqual(
                    [(e["hash_hit"], e["embedding_hit"]) for e in entries],
                    [
                        (True, True),
                        (False, True),
                        (True, False),
                        (True, False),
                        (False, False),
                    ],
                )
                get_mm_cache_keys(engine)
                after = cache.stats()
                for metric in (
                    "hit",
                    "miss",
                    "inflight_dedup",
                    "promotion",
                    "pending_entries",
                ):
                    self.assertEqual(after[metric], before[metric])
                cache.try_acquire("c")[1].complete(tensor)
                tier = "gpu" if device == "cuda" else "cpu"
                self.assertEqual(cache.resident_tiers(), {"a": tier, "c": tier})

    def test_python_embedding_lru(self):
        self.check_eviction(MMHashKeyCache(8192), native=False)

    def test_native_embedding_lru(self):
        try:
            from librtp_compute_ops import EmbLocalHashCache
        except ImportError:
            self.skipTest("native EMB hash index is unavailable")
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMHashKeyCache

        self.check_eviction(NativeMMHashKeyCache(8192), native=True)


class ShardedEmbeddingCacheTest(unittest.TestCase):
    def test_native_host_scope_matches_exactly_and_respects_disable(self):
        host = "node-17"
        with (
            patch.object(cache_module.socket, "gethostname", return_value=host),
            patch.dict(cache_module.os.environ, {}, clear=True),
        ):
            env = cache_module.os.environ
            self.assertFalse(cache_module._native_local_cache_enabled())
            env["MM_EMB_NATIVE_LOCAL_CACHE"] = "1"
            self.assertTrue(cache_module._native_local_cache_enabled())
            for hosts, expected in (
                ("", False),
                ("node-170", False),
                ("node-16, node-17 ", True),
            ):
                with self.subTest(hosts=hosts):
                    env["MM_EMB_NATIVE_LOCAL_CACHE_HOSTS"] = hosts
                    self.assertEqual(
                        cache_module._native_local_cache_enabled(), expected
                    )
            env["MM_EMB_NATIVE_LOCAL_CACHE"] = "0"
            self.assertFalse(cache_module._native_local_cache_enabled())

    def test_routes_keys_and_aggregates_stats(self):
        from rtp_llm.multimodal.mm_embedding_cache import ShardedMMEmbeddingCache

        cache = ShardedMMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=4096, shards=4)
        self.assertEqual(cache.shard_count, 4)
        keys = ["k%d" % i for i in range(32)]
        for key in keys:
            state, entry = cache.try_acquire(key)
            self.assertEqual(state, "miss")
            entry.complete(torch.tensor([float(len(key))]))
        stats = cache.stats()
        self.assertEqual(stats["resident_entries"], len(keys))
        self.assertEqual(stats["shards"], 4)
        self.assertEqual(stats["cpu_max_bytes"], 4096)
        tiers = cache.resident_tiers(keys)
        self.assertEqual(set(tiers), set(keys))
        for key in keys:
            entry = cache._shard(key).peek(key)
            self.assertTrue(cache.is_current(key, entry))
        cache.clear()
        self.assertEqual(cache.stats()["resident_entries"], 0)

    def test_residency_profile_counts_only_published_entries_per_shard(self):
        from rtp_llm.multimodal.mm_embedding_cache import ShardedMMEmbeddingCache

        with (
            patch("rtp_llm.multimodal.mm_embedding_cache._PROFILE_LOCAL_HITS", True),
            patch("rtp_llm.multimodal.mm_embedding_cache.kmonitor.report") as report,
        ):
            cache = ShardedMMEmbeddingCache(0, 8192, shards=2, report_metrics=True)
            self.addCleanup(cache.close)
            source = torch.arange(64, dtype=torch.bfloat16)
            keys = {}
            for number in range(100):
                key = str(number)
                keys.setdefault(hash(key) % 2, key)
                if len(keys) == 2:
                    break
            self.assertEqual(len(keys), 2)

            for index, key in keys.items():
                state, entry = cache.try_acquire(key)
                self.assertEqual(state, "miss")
                self.assertTrue(cache.complete(key, entry, source))
                report.assert_any_call(
                    GaugeMetrics.VIT_EMBEDDING_CACHE_RESIDENT_ENTRIES_METRIC,
                    1,
                    {"cache_shard": str(index)},
                )
                report.assert_any_call(
                    GaugeMetrics.VIT_EMBEDDING_CACHE_RESIDENT_BYTES_METRIC,
                    source.nbytes,
                    {"cache_shard": str(index)},
                )
            cache.clear()
            for index in keys:
                report.assert_any_call(
                    GaugeMetrics.VIT_EMBEDDING_CACHE_RESIDENT_ENTRIES_METRIC,
                    0,
                    {"cache_shard": str(index)},
                )

    def test_native_hash_commit_does_not_invert_gil_order(self):
        try:
            from librtp_compute_ops import EmbLocalCacheShard
        except ImportError:
            self.skipTest("native local cache extension unavailable")

        # An isolated process keeps a regression from wedging the test runner.
        script = """
import threading
import time
import torch
from librtp_compute_ops import EmbLocalCacheShard

operations = (
    lambda core, cell: core.claim("other"),
    lambda core, cell: core.peek("other"),
    lambda core, cell: core.is_current("live", cell),
    lambda core, cell: core.resident_tier("live", True),
    lambda core, cell: core.resident_tiers(["live"], 1),
    lambda core, cell: core.resident_tiers(None, 1),
    lambda core, cell: core.resident_charge(),
    lambda core, cell: core.stats(),
    lambda core, cell: core.erase("live", cell),
    lambda core, cell: core.clear(),
)
for operation in operations:
    core = EmbLocalCacheShard(0, 4096, -1)
    cell = core.claim("live")[0]
    entered = threading.Event()
    committed = []
    def commit():
        entered.set()
        time.sleep(.03)  # Schedule the other Python thread while the index is locked.
        committed.append(True)
    thread = threading.Thread(target=lambda: core.with_current("live", cell, commit))
    thread.start()
    assert entered.wait(1)
    operation(core, cell)
    thread.join(1)
    assert committed == [True] and not thread.is_alive()
    core.clear()
    core.with_current("live", cell, lambda: committed.append(False))
    assert committed == [True]
"""
        subprocess.run([sys.executable, "-c", script], check=True, timeout=20)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_native_deferred_publish_fences_compute_stream(self):
        try:
            from librtp_compute_ops import EmbLocalCacheShard  # noqa: F401
        except ImportError:
            self.skipTest("native local cache extension unavailable")
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMEmbeddingCache

        cache = NativeMMEmbeddingCache(4096, 0, async_publication=True)
        self.addCleanup(cache.close)
        _, entry = cache.try_acquire("key")
        self.assertTrue(entry.capture_compute_streams)
        producer = torch.cuda.Stream()
        with torch.cuda.stream(producer):
            source = torch.full((64,), 3.25, dtype=torch.bfloat16, device="cuda")
            entry.producer_streams = _current_cuda_streams(source)
        self.assertNotEqual(torch.cuda.current_stream(), producer)
        with patch.object(
            cache, "_record_native_ready", wraps=cache._record_native_ready
        ) as record:
            self.assertTrue(cache.complete("key", entry, source))
            record.assert_called_once_with(
                [(producer.cuda_stream, producer.device.index)]
            )
        cache.flush()
        state, reader = cache.try_acquire("key")
        self.assertEqual(state, "complete")
        expected = torch.full((64,), 3.25, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(reader.wait().cpu(), expected))

    def test_native_retired_extent_does_not_evict_unrelated_entries(self):
        try:
            from librtp_compute_ops import EmbLocalCacheShard  # noqa: F401
        except ImportError:
            self.skipTest("native local cache extension unavailable")
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMEmbeddingCache

        cache = NativeMMEmbeddingCache(0, 1536)
        self.addCleanup(cache.close)

        def publish(key, elements):
            state, entry = cache.try_acquire(key)
            self.assertEqual(state, "miss")
            value = torch.arange(elements, dtype=torch.bfloat16)
            self.assertTrue(cache.complete(key, entry, value))
            return entry, value

        held, held_value = publish("held", 256)
        publish("a", 256)
        publish("b", 256)
        cache.remove("held")
        self.assertEqual(cache.stats()["cpu_pool_pending_bytes"], 512)
        bypassed, bypassed_value = publish("too-large-while-held", 600)
        self.assertEqual(cache.resident_tiers(), {"a": "cpu", "b": "cpu"})
        self.assertTrue(torch.equal(bypassed.wait(), bypassed_value))
        self.assertTrue(torch.equal(held.wait(), held_value))
        del held
        self.assertEqual(cache.stats()["cpu_pool_pending_bytes"], 0)
        publish("fits-after-release", 600)
        self.assertEqual(cache.resident_tiers(), {"fits-after-release": "cpu"})

    def test_native_publication_releases_python_owners(self):
        try:
            import librtp_compute_ops
        except ImportError:
            self.skipTest("native local cache extension unavailable")
        if not hasattr(librtp_compute_ops, "EmbLocalCacheShard"):
            self.skipTest("native local cache extension unavailable")
        from rtp_llm.multimodal.mm_embedding_cache import ShardedMMEmbeddingCache

        with patch.dict("os.environ", {"MM_EMB_NATIVE_LOCAL_CACHE": "1"}):
            cache = ShardedMMEmbeddingCache(0, 8192, shards=1, async_publication=True)
        self.addCleanup(cache.close)

        def put():
            state, producer = cache.try_acquire("key")
            self.assertEqual(state, "miss")
            self.assertIs(cache.try_acquire("key")[1], producer)
            source = torch.arange(64, dtype=torch.bfloat16)

            def before_publish():
                source.numel()

            self.assertTrue(
                cache.complete(
                    "key",
                    producer,
                    (source, {"alias": source}),
                    before_publish=before_publish,
                )
            )
            return (
                weakref.ref(producer),
                weakref.ref(source),
                weakref.ref(before_publish),
            )

        owners = put()
        cache.flush()
        gc.collect()
        self.assertTrue(all(owner() is None for owner in owners))
        self.assertEqual(cache.stats()["resident_entries"], 1)
        state, reader = cache.try_acquire("key")
        self.assertEqual(state, "complete")
        result = reader.wait()
        self.assertIs(result[0], result[1]["alias"])
        cache.remove("key")
        self.assertFalse(cache.is_current("key", reader))
        self.assertEqual(cache.stats()["cpu_pool_pending_bytes"], 128)
        self.assertTrue(torch.equal(result[0], torch.arange(64, dtype=torch.bfloat16)))
        del reader
        self.assertEqual(cache.stats()["cpu_pool_pending_bytes"], 0)

    def test_budget_split_is_exact(self):
        from rtp_llm.multimodal.mm_embedding_cache import (
            ShardedMMEmbeddingCache,
            _split_budget,
        )

        self.assertEqual(_split_budget(10, 3), [4, 3, 3])
        self.assertEqual(sum(_split_budget(10, 3)), 10)
        cache = ShardedMMEmbeddingCache(gpu_max_bytes=0, cpu_max_bytes=10, shards=3)
        self.assertEqual(cache.stats()["cpu_max_bytes"], 10)


class NativeEvictionNotificationTest(unittest.TestCase):
    def cache(self, gpu, cpu, **options):
        try:
            from librtp_compute_ops import EmbLocalCacheShard  # noqa: F401
        except ImportError:
            self.skipTest("native local cache extension unavailable")
        from rtp_llm.multimodal.mm_embedding_native_cache import NativeMMEmbeddingCache

        cache = NativeMMEmbeddingCache(gpu, cpu, **options)
        self.addCleanup(cache.close)
        return cache

    def publish(
        self, cache, key, value, remote_key=None, origin="encoder", verdict=None
    ):
        state, entry = cache.try_acquire(key)
        self.assertEqual(state, "miss")
        if remote_key is not None:
            entry.remote_cache_context = {"key": remote_key}
        entry.remote_embedding_origin = origin
        entry.set_greennet_verdict(verdict, checked=verdict is not None)
        self.assertTrue(cache.complete(key, entry, (value, {"alias": value})))
        return entry.generation

    def test_capacity_writes_own_one_eligible_generation(self):
        from rtp_llm.multimodal.greennet_hook import GreenNetVerdict

        callbacks = []

        def receive(key, entry):
            self.assertIsNone(cache.peek(key))
            callbacks.append((key, entry))

        cache = self.cache(0, 64, on_cpu_evict=receive, eviction_snapshot_max_bytes=64)
        data = torch.arange(32, dtype=torch.bfloat16)
        self.publish(cache, "a", data, "stale")
        cache.remove("a")
        approval = GreenNetVerdict(True, 1, "accepted")
        generation = self.publish(cache, "a", data + 1, "fresh", verdict=approval)
        cache.peek("a").set_greennet_error(RuntimeError("after definitive approval"))
        self.publish(cache, "unbound", data + 2)
        self.publish(cache, "from-remote", data + 3, "remote", origin="remote")
        self.publish(cache, "denied", data, "denied", verdict=GreenNetVerdict(False, 2))
        self.publish(cache, "failed-check", data, "failed-check")
        cache.peek("failed-check").set_greennet_error(RuntimeError("audit unavailable"))
        self.publish(cache, "clear", data, "clear")
        cache.clear()
        self.publish(cache, "close", data, "close")
        cache.close()

        self.assertEqual(len(callbacks), 1)
        key, evicted = callbacks[0]
        self.assertEqual(
            (key, evicted.generation, evicted.tier), ("a", generation, "cpu")
        )
        self.assertEqual(evicted.remote_cache_context["key"], "fresh")
        self.assertEqual(evicted.remote_embedding_origin, "encoder")
        self.assertEqual(evicted.greennet_snapshot(), (approval, True))
        self.assertIs(evicted.result[0], evicted.result[1]["alias"])
        self.assertTrue(torch.equal(evicted.wait()[0], data + 1))

    def test_optional_notifications_share_a_mutation_byte_budget(self):
        seen = []

        def callback(key, entry):
            seen.append((key, entry))
            raise ValueError("optional remote unavailable")

        cache = self.cache(
            0, 128, on_cpu_evict=callback, eviction_snapshot_max_bytes=64
        )
        small = torch.full((32,), 1, dtype=torch.bfloat16)
        self.publish(cache, "a", small, "a")
        self.publish(cache, "b", small, "b")
        self.publish(cache, "c", torch.zeros(64, dtype=torch.bfloat16))
        self.assertEqual([row[0] for row in seen], ["a"])
        self.assertEqual(cache.resident_tiers(), {"c": "cpu"})
        self.assertEqual(cache.stats()["eviction_snapshot_dropped"], 1)
        self.assertEqual(cache.stats()["cpu_pool_pending_bytes"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_gpu_demotion_notifies_only_when_an_entry_leaves_the_cache(self):
        seen = []
        receive = lambda key, entry: seen.append((key, entry))
        cache = self.cache(128, 128, on_gpu_evict=receive, on_cpu_evict=receive)
        data = torch.arange(64, dtype=torch.bfloat16, device="cuda")
        self.publish(cache, "a", data, "a")
        self.publish(cache, "b", data + 1, "b")
        self.assertEqual(cache.resident_tiers(), {"a": "cpu", "b": "gpu"})
        self.assertEqual(seen, [])
        self.publish(cache, "c", data + 2, "c")
        self.assertEqual(cache.resident_tiers(), {"b": "cpu", "c": "gpu"})
        self.assertEqual([(k, e.tier) for k, e in seen], [("a", "cpu")])
        self.assertTrue(seen[0][1].result[0].is_cuda)
        self.assertTrue(torch.equal(seen[0][1].result[0], data))
        # Promotion has to remove c: the CPU block still belongs to b.
        self.assertTrue(torch.equal(cache.peek("b").wait()[0], data + 1))
        self.assertEqual([(k, e.tier) for k, e in seen], [("a", "cpu"), ("c", "gpu")])
        cache.close()
        self.assertTrue(torch.equal(seen[1][1].result[0], data + 2))


class AsyncPublicationTest(unittest.TestCase):
    def test_complete_publishes_result_before_insertion(self):
        cache = MMEmbeddingCache(0, 64, async_publication=True)
        try:
            state, entry = cache.try_acquire("a")
            self.assertEqual(state, "miss")
            self.assertTrue(entry.complete(torch.tensor([1.0])))
            # The result is visible immediately; insertion is deferred.
            self.assertEqual(entry.wait().tolist(), [1.0])
            cache.flush()
            self.assertIs(cache.peek("a"), entry)
            self.assertEqual(cache.stats()["resident_entries"], 1)
        finally:
            cache.close()

    def test_failed_publication_does_not_poison_result(self):
        cache = MMEmbeddingCache(0, 64, async_publication=True)
        try:
            _, entry = cache.try_acquire("a")
            with patch.object(
                cache, "_on_complete_sync", side_effect=RuntimeError("boom")
            ):
                self.assertTrue(entry.complete(torch.tensor([2.0])))
                cache.flush()
            self.assertEqual(entry.wait().tolist(), [2.0])
            self.assertIsNone(cache.peek("a"))
            self.assertIsNone(entry.error)
        finally:
            cache.close()

    def test_full_queue_drops_without_blocking(self):
        cache = MMEmbeddingCache(0, 64, async_publication=True, publish_queue_size=1)
        release = threading.Event()
        original = cache._on_complete_sync

        def blocked(*args):
            release.wait(5)
            return original(*args)

        try:
            with patch.object(cache, "_on_complete_sync", side_effect=blocked):
                _, first = cache.try_acquire("a")
                first.complete(torch.tensor([1.0]))
                deadline = time.monotonic() + 5
                while cache._publish_pending == 0 and time.monotonic() < deadline:
                    time.sleep(0.01)
                _, second = cache.try_acquire("b")
                second.complete(torch.tensor([2.0]))
                self.assertEqual(second.wait().tolist(), [2.0])
                self.assertGreaterEqual(cache.stats()["publish_drop"], 1)
                release.set()
                cache.flush()
        finally:
            release.set()
            cache.close()


if __name__ == "__main__":
    unittest.main()
