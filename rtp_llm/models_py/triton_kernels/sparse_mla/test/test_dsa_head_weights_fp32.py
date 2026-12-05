# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DSA FP32 head-weight projection and split-K logits head gate."""

import unittest

import torch

from rtp_llm.models_py.triton_kernels.sparse_mla.dsa_head_weights_fp32 import (
    fold_head_gate_scales,
    fused_logits_head_gate,
    project_prefill_head_weights,
)


class DsaHeadWeightsFp32Test(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA GPU")
        torch.manual_seed(2026)

    def test_fused_logits_head_gate_all_dispatch_paths(self):
        dev = torch.device("cuda")
        k, n, scale_const = 7168, 32, 0.125
        # Cover small-T (T<=32, ieee), split-K (T<=128, K=7168), and large-T (T>128).
        for rows in (1, 16, 48, 128, 192):
            for bf16_dot in (False, True):
                for transposed in (False, True):
                    with self.subTest(rows=rows, bf16_dot=bf16_dot, transposed=transposed):
                        x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev) * 0.1
                        w_base = torch.randn((n, k), dtype=torch.float32, device=dev) * 0.05
                        weight = w_base.t().contiguous().t() if transposed else w_base
                        qs = torch.randn((rows, n, 1), dtype=torch.float32, device=dev)

                        actual = fused_logits_head_gate(
                            x,
                            qs,
                            weight,
                            scale_const,
                            bf16_dot=bf16_dot,
                        )
                        if bf16_dot:
                            proj = torch.mm(
                                x.bfloat16(), weight.bfloat16().t(), out_dtype=torch.float32
                            )
                            tol = dict(atol=5e-4, rtol=5e-4)
                        else:
                            proj = torch.mm(x.float(), weight.float().t())
                            tol = dict(atol=1e-4, rtol=1e-4)
                        expected = (proj.unsqueeze(-1) * qs * scale_const).float()
                        self.assertEqual(actual.shape, (rows, n, 1))
                        self.assertEqual(actual.dtype, torch.float32)
                        torch.testing.assert_close(actual, expected, **tol)

    def test_project_prefill_head_weights(self):
        dev = torch.device("cuda")
        k, n = 7168, 32
        for rows in (1, 64, 192):
            for transposed in (False, True):
                with self.subTest(rows=rows, transposed=transposed):
                    x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev) * 0.1
                    w_base = torch.randn((n, k), dtype=torch.float32, device=dev) * 0.05
                    weight = w_base.t().contiguous().t() if transposed else w_base
                    out = torch.empty((rows, n), dtype=torch.float32, device=dev)
                    project_prefill_head_weights(x, weight, out)
                    expected = torch.mm(
                        x.bfloat16(), weight.bfloat16().t(), out_dtype=torch.float32
                    )
                    torch.testing.assert_close(out, expected, atol=5e-4, rtol=5e-4)

    def test_empty_rows_and_cuda_graph_splitk(self):
        dev = torch.device("cuda")
        k, n = 7168, 32
        weight = torch.randn((n, k), dtype=torch.float32, device=dev) * 0.05
        empty = fused_logits_head_gate(
            torch.empty((0, k), dtype=torch.bfloat16, device=dev),
            torch.empty((0, n, 1), dtype=torch.float32, device=dev),
            weight,
            0.125,
            bf16_dot=True,
        )
        self.assertEqual(empty.shape, (0, n, 1))

        # Warm up split-K kernel then verify CUDA Graph capture & replay.
        x = torch.randn((64, k), dtype=torch.bfloat16, device=dev) * 0.1
        qs = torch.randn((64, n, 1), dtype=torch.float32, device=dev)
        ref = fused_logits_head_gate(x, qs, weight, 0.125, bf16_dot=True)
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            out_g = fused_logits_head_gate(x, qs, weight, 0.125, bf16_dot=True)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_g, ref, atol=0, rtol=0)


    def test_fold_head_gate_scales(self):
        dev = torch.device("cuda")
        rows, heads, scale = 16, 32, 0.125
        gate = torch.randn((rows, 3 * heads), dtype=torch.float32, device=dev)
        exps = torch.randint(120, 135, (rows * heads,), dtype=torch.int32, device=dev)
        packed_scale = exps.unsqueeze(1).contiguous()
        actual = fold_head_gate_scales(gate, packed_scale, scale, heads)
        q_scale = ((exps & 0xFF) << 23).view(torch.float32).view(rows, heads)
        expected = (
            (gate[:, :heads] + gate[:, heads : 2 * heads] + gate[:, 2 * heads :])
            * q_scale
            * scale
        ).unsqueeze(-1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
