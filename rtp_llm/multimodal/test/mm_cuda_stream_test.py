import threading
import time
import unittest
from unittest import mock

import torch

from rtp_llm.multimodal.mm_cuda_stream import (
    copy_tensor_to_cpu_pinned,
    mm_cuda_scope,
    mm_cuda_stream,
    run_on_mm_stream,
)


class MMCUDAStreamWithoutCudaTest(unittest.TestCase):
    def test_unavailable_cuda_degrades_to_inline(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertIsNone(mm_cuda_stream())
            with mm_cuda_scope() as stream:
                self.assertIsNone(stream)
            self.assertEqual(run_on_mm_stream(lambda: 7), 7)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class MMCUDAStreamDeviceTest(unittest.TestCase):
    def test_stream_is_private_and_reused_per_device(self):
        stream = mm_cuda_stream()
        self.assertIsNotNone(stream)
        self.assertIs(mm_cuda_stream(), stream)
        self.assertIs(mm_cuda_stream(stream.device), stream)
        default = torch.cuda.default_stream(stream.device)
        self.assertNotEqual(stream.cuda_stream, default.cuda_stream)

    def test_scope_runs_body_on_private_stream_and_restores_caller(self):
        before = torch.cuda.current_stream().cuda_stream
        with mm_cuda_scope() as stream:
            self.assertIsNotNone(stream)
            self.assertEqual(
                torch.cuda.current_stream().cuda_stream, stream.cuda_stream
            )
        self.assertEqual(torch.cuda.current_stream().cuda_stream, before)

    def test_run_on_mm_stream_keeps_work_off_the_default_stream(self):
        inside = []

        def work():
            inside.append(torch.cuda.current_stream().cuda_stream)
            return torch.ones(4, device="cuda")

        result = run_on_mm_stream(work)
        self.assertEqual(inside, [mm_cuda_stream().cuda_stream])
        self.assertEqual(
            torch.cuda.current_stream().cuda_stream,
            torch.cuda.default_stream().cuda_stream,
        )
        self.assertTrue(torch.equal(result.cpu(), torch.ones(4)))

    def test_scope_tolerates_mocked_current_stream(self):
        # Tests replace torch.cuda.current_stream with a stand-in; the scope must
        # not hand it back to torch.cuda.set_stream on exit.
        replaced = mock.Mock()
        with mock.patch("torch.cuda.current_stream", return_value=replaced):
            with mm_cuda_scope() as stream:
                self.assertIsNotNone(stream)
        self.assertEqual(
            torch.cuda.current_stream().cuda_stream,
            torch.cuda.default_stream().cuda_stream,
        )

    def test_concurrent_work_under_legacy_stream_backlog(self):
        n = 4096
        src = torch.arange(n, dtype=torch.float32, device="cuda")
        expected = (src * 2.0).cpu()
        errors = []
        stop = threading.Event()
        iters = 80

        def worker(worker_id):
            try:
                for i in range(iters):
                    out = run_on_mm_stream(lambda: src * 2.0)
                    if not torch.equal(out.cpu(), expected):
                        raise AssertionError(f"worker {worker_id} iter {i} mismatch")
            except Exception as e:  # noqa: BLE001 - reported to the test
                errors.append(e)
                stop.set()

        def push_legacy_backlog():
            a = torch.randn(1024, 1024, device="cuda")
            while not stop.is_set():
                for _ in range(8):
                    a = torch.matmul(a, a) * 0.001

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(8)]
        backlog = threading.Thread(target=push_legacy_backlog)
        backlog.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        stop.set()
        backlog.join(120)
        torch.cuda.synchronize()

        self.assertEqual(errors, [])
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertFalse(backlog.is_alive())

    def test_scope_does_not_wait_on_legacy_default_stream(self):
        # Warm up both the add kernel and _sleep so calibration and timing exclude
        # first-use kernel loading overhead.
        x = torch.ones(16, device="cuda")
        _ = run_on_mm_stream(lambda: x + 1.0)
        torch.cuda._sleep(100_000_000)
        torch.cuda.synchronize()

        # Calibrate ~350ms sleep on legacy default stream (Stream 0).
        t0 = time.monotonic()
        torch.cuda._sleep(500_000_000)
        torch.cuda.synchronize()
        dt = max(time.monotonic() - t0, 1e-3)
        cycles = int(500_000_000 * (0.35 / dt))

        torch.cuda.synchronize()
        torch.cuda._sleep(cycles)
        t_mm = time.monotonic()
        out = run_on_mm_stream(lambda: x + 1.0)
        elapsed_mm = time.monotonic() - t_mm
        torch.cuda.synchronize()

        self.assertLess(elapsed_mm, 0.2)
        self.assertTrue(
            torch.equal(copy_tensor_to_cpu_pinned(out), torch.full((16,), 2.0))
        )

    def test_pinned_d2h_on_private_stream_does_not_block_stream0_h2d(self):
        gpu_src = torch.ones(1024, 1024, device="cuda")
        pinned_src = torch.ones(1024, dtype=torch.int32, pin_memory=True)
        gpu_dst = torch.empty(1024, dtype=torch.int32, device="cuda")
        _ = copy_tensor_to_cpu_pinned(gpu_src)
        gpu_dst.copy_(pinned_src, non_blocking=True)
        torch.cuda._sleep(100_000_000)
        torch.cuda.synchronize()

        # Calibrate ~400ms sleep on private stream (simulating slow ViT).
        t0 = time.monotonic()
        torch.cuda._sleep(500_000_000)
        torch.cuda.synchronize()
        dt = max(time.monotonic() - t0, 1e-3)
        cycles = int(500_000_000 * (0.4 / dt))

        torch.cuda.synchronize()

        with mm_cuda_scope():
            torch.cuda._sleep(cycles)

        timings = {}
        results = {}

        def d2h_worker():
            time.sleep(0.03)
            ts = time.monotonic()
            results["cpu"] = copy_tensor_to_cpu_pinned(gpu_src)
            timings["d2h"] = time.monotonic() - ts

        def engine_worker():
            time.sleep(0.10)
            ts = time.monotonic()
            gpu_dst.copy_(pinned_src, non_blocking=True)
            timings["h2d"] = time.monotonic() - ts

        tb = threading.Thread(target=d2h_worker)
        ta = threading.Thread(target=engine_worker)
        tb.start()
        ta.start()
        tb.join()
        ta.join()
        torch.cuda.synchronize()

        # True pinned D2H releases libcuda's rwlock immediately before waiting,
        # so Stream 0 async H2D must not stall behind the private stream sleep.
        self.assertGreater(timings["d2h"], 0.2)
        self.assertLess(timings["h2d"], 0.05)
        self.assertEqual(results["cpu"].device.type, "cpu")
        self.assertFalse(results["cpu"].is_pinned())
        self.assertTrue(torch.equal(results["cpu"], torch.ones(1024, 1024)))


if __name__ == "__main__":
    unittest.main()
