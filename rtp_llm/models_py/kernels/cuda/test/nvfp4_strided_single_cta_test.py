# SPDX-License-Identifier: Apache-2.0
"""Unit tests for single-CTA SM100/SM103 strided NVFP4 quantization (width=128, rows<=128)."""

import unittest

import torch

from rtp_llm.ops.compute_ops import rtp_llm_ops


class Nvfp4StridedSingleCtaTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
            (10, 0),
            (10, 3),
        ):
            self.skipTest("Requires SM100/SM103 Blackwell GPU")
        torch.manual_seed(2026)

    def _run_pair(self, x: torch.Tensor):
        rows, width = x.shape
        padded_rows = (rows + 127) // 128 * 128
        dev = x.device
        # Fast path: compute_amax=True with width=128 and padded_rows=128 -> single-CTA kernel.
        fast_out = torch.empty((rows, width // 2), dtype=torch.uint8, device=dev)
        fast_sf = torch.full((padded_rows, width // 16), 0xA5, dtype=torch.uint8, device=dev)
        fast_gs = torch.empty((1,), dtype=torch.float32, device=dev)
        fast_partials = torch.empty((1,), dtype=torch.float32, device=dev)
        rtp_llm_ops.nvfp4_quantize_strided_from_amax(
            x, fast_partials, fast_out, fast_sf, fast_gs, True
        )

        # Reference path: compute_amax=False -> multi-CTA nvfp4_quantize_strided_kernel<128>.
        ref_out = torch.empty_like(fast_out)
        ref_sf = torch.full_like(fast_sf, 0x5A)
        ref_gs = torch.empty_like(fast_gs)
        ref_partials = x.abs().amax().to(torch.float32).reshape(1)
        rtp_llm_ops.nvfp4_quantize_strided_from_amax(
            x, ref_partials, ref_out, ref_sf, ref_gs, False
        )
        return (fast_out, fast_sf, fast_gs), (ref_out, ref_sf, ref_gs)

    def test_single_cta_bit_exact_contiguous_and_strided(self):
        dev = torch.device("cuda")
        width = 128
        for rows in (1, 4, 16, 64, 128, 129, 192, 256):
            for row_stride in (128, 384, 512, 13312):
                with self.subTest(rows=rows, row_stride=row_stride):
                    backing = torch.randn((rows, row_stride), dtype=torch.bfloat16, device=dev)
                    x = backing[:, :width]
                    self.assertEqual(x.stride(0), row_stride)
                    self.assertEqual(x.stride(1), 1)
                    (f_out, f_sf, f_gs), (r_out, r_sf, r_gs) = self._run_pair(x)
                    torch.testing.assert_close(f_gs, r_gs, atol=0, rtol=0)
                    torch.testing.assert_close(f_out, r_out, atol=0, rtol=0)
                    torch.testing.assert_close(f_sf, r_sf, atol=0, rtol=0)

    def test_single_cta_all_zeros_and_cuda_graph_replay(self):
        dev = torch.device("cuda")
        # All-zero input exercises the 1e-8 amax floor cleanly.
        z = torch.zeros((16, 128), dtype=torch.bfloat16, device=dev)
        (f_out, f_sf, f_gs), (r_out, r_sf, r_gs) = self._run_pair(z)
        torch.testing.assert_close(f_gs, r_gs, atol=0, rtol=0)
        torch.testing.assert_close(f_out, r_out, atol=0, rtol=0)
        torch.testing.assert_close(f_sf, r_sf, atol=0, rtol=0)

        # CUDA Graph capture & replay on strided input.
        backing = torch.randn((32, 256), dtype=torch.bfloat16, device=dev)
        x = backing[:, :128]
        out = torch.empty((32, 64), dtype=torch.uint8, device=dev)
        sf = torch.empty((128, 8), dtype=torch.uint8, device=dev)
        gs = torch.empty((1,), dtype=torch.float32, device=dev)
        partials = torch.empty((1,), dtype=torch.float32, device=dev)
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            rtp_llm_ops.nvfp4_quantize_strided_from_amax(x, partials, out, sf, gs, True)
        new_backing = torch.randn((32, 256), dtype=torch.bfloat16, device=dev) * 3.0
        backing.copy_(new_backing)
        g.replay()
        torch.cuda.synchronize()
        (_, _, _), (r_out, r_sf, r_gs) = self._run_pair(new_backing[:, :128])
        torch.testing.assert_close(gs, r_gs, atol=0, rtol=0)
        torch.testing.assert_close(out, r_out, atol=0, rtol=0)
        torch.testing.assert_close(sf, r_sf, atol=0, rtol=0)



    def test_single_cta_m192_256_cuda_graph_and_bench(self):
        import statistics
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        print(f"GPU_INFO name={props.name} cc=({props.major}, {props.minor}) sms={props.multi_processor_count}", flush=True)

        def bench_cg(fn, reps=64, iters=30):
            for _ in range(4):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(reps):
                    fn()
            for _ in range(6):
                g.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                e.synchronize()
                ts.append(s.elapsed_time(e) * 1000.0 / reps)
            return statistics.median(ts)

        partials = torch.empty((props.multi_processor_count * 4,), dtype=torch.float32, device=dev)
        for rows, row_stride in ((128, 13312), (192, 13312), (256, 13312), (257, 13312)):
            padded_rows = (rows + 127) // 128 * 128
            backing = torch.randn((rows, row_stride), dtype=torch.bfloat16, device=dev)
            x = backing[:, :128]
            out = torch.empty((rows, 64), dtype=torch.uint8, device=dev)
            sf = torch.empty((padded_rows, 8), dtype=torch.uint8, device=dev)
            gs = torch.empty((1,), dtype=torch.float32, device=dev)
            us_true = bench_cg(lambda: rtp_llm_ops.nvfp4_quantize_strided_from_amax(x, partials, out, sf, gs, True))
            partials.fill_(1.0)
            us_false = bench_cg(lambda: rtp_llm_ops.nvfp4_quantize_strided_from_amax(x, partials[:1], out, sf, gs, False))
            print(
                f"BENCH STRIDED_QUANT M={rows:3d} (pad={padded_rows}, stride={row_stride}): "
                f"compute_amax=True={us_true:.2f}us | compute_amax=False(multiCTA)={us_false:.2f}us",
                flush=True,
            )

if __name__ == "__main__":
    unittest.main()
