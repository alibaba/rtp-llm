from unittest import TestCase, main

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
    CudaF16Linear,
)
from rtp_llm.ops.compute_ops import skinny_bf16_gemm


class SkinnyBf16GemmTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.fail("CUDA is required for skinny_bf16_gemm_test")
        cap = torch.cuda.get_device_capability()
        if cap < (8, 0):
            self.skipTest(f"skinny_bf16_gemm requires SM80+, got {cap}")
        torch.manual_seed(123)

    def _assert_gemm_close(
        self, out: torch.Tensor, x: torch.Tensor, w: torch.Tensor
    ) -> None:
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.shape, (x.shape[0], w.shape[0]))
        ref = torch.matmul(x.float(), w.float().t())
        ref_bf16 = ref.to(torch.bfloat16).float()
        out_f = out.float()
        cos = float(F.cosine_similarity(out_f.flatten(), ref.flatten(), dim=0).item())
        self.assertGreater(cos, 0.99999)
        torch.testing.assert_close(out_f, ref_bf16, rtol=1e-2, atol=1e-2)

    def test_row_and_col_major_shapes(self) -> None:
        ms = [1, 5, 6, 10, 12, 15, 18, 20, 24, 30, 36, 40, 80, 130, 160]
        shapes = [
            (16, 2048),
            (48, 5120),
            (64, 4096),
            (96, 5120),
            (128, 6144),
        ]
        for n, k in shapes:
            w_row = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.02
            # Column-major [n, k] matching CudaF16Linear (`weight_kn.T`)
            w_kn = w_row.t().contiguous()
            w_col = w_kn.t()
            for m in ms:
                with self.subTest(m=m, n=n, k=k):
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    out_row = skinny_bf16_gemm(x, w_row)
                    out_col = skinny_bf16_gemm(x, w_col)
                    self._assert_gemm_close(out_row, x, w_row)
                    self._assert_gemm_close(out_col, x, w_col)

    def test_cuda_f16_linear_opt_in_and_fallbacks(self) -> None:
        k, n = 5120, 96
        w_kn = torch.randn((k, n), device="cuda", dtype=torch.bfloat16) * 0.02

        lin_default = CudaF16Linear(w_kn)
        lin_opt = CudaF16Linear(w_kn)
        lin_opt.enable_skinny_gemm()

        # Eligible decode shape
        x_dec = torch.randn((10, k), device="cuda", dtype=torch.bfloat16)
        self._assert_gemm_close(lin_default(x_dec), x_dec, w_kn.t())
        self._assert_gemm_close(lin_opt(x_dec), x_dec, w_kn.t())

        # Large M falls back cleanly to F.linear
        x_prefill = torch.randn((512, k), device="cuda", dtype=torch.bfloat16)
        self.assertTrue(
            torch.equal(lin_opt(x_prefill), F.linear(x_prefill, lin_opt.weight, None))
        )

        # Bias-enabled linear never enables skinny GEMM
        bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)
        lin_bias = CudaF16Linear(w_kn, bias=bias)
        lin_bias.enable_skinny_gemm()
        self.assertTrue(
            torch.equal(lin_bias(x_dec), F.linear(x_dec, lin_bias.weight, bias))
        )

    def test_cuda_graph_capture_and_replay(self) -> None:
        for m, n, k in (
            (10, 48, 5120),
            (36, 48, 5120),
            (10, 96, 5120),
            (36, 96, 5120),
        ):
            with self.subTest(m=m, n=n, k=k):
                w_kn = torch.randn((k, n), device="cuda", dtype=torch.bfloat16) * 0.02
                w_row = w_kn.t().contiguous()
                lin = CudaF16Linear(w_kn)
                lin.enable_skinny_gemm()

                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                ref_col = lin(x)
                ref_row = skinny_bf16_gemm(x, w_row)

                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    _ = lin(x)
                    _ = skinny_bf16_gemm(x, w_row)
                s.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=s):
                    out_col_g = lin(x)
                    out_row_g = skinny_bf16_gemm(x, w_row)

                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_col_g, ref_col))
                self.assertTrue(torch.equal(out_row_g, ref_row))

                x2 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                ref_col2 = lin(x2)
                ref_row2 = skinny_bf16_gemm(x2, w_row)
                x.copy_(x2)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_col_g, ref_col2))
                self.assertTrue(torch.equal(out_row_g, ref_row2))


if __name__ == "__main__":
    main()
