"""Correctness test for DSV4 fused RMSNorm + FP8 UE8M0 quantization."""

from __future__ import annotations

import unittest

import flashinfer
import torch
from dsv4_test_utils import assert_fp8_scale_parity

from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_fp8_quant_triton import (
    rmsnorm_fp8_quant_ue8m0,
)


def _torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return (
        x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps) * weight.float()
    ).to(x.dtype)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedRmsnormFp8QuantTest(unittest.TestCase):
    def test_real_hidden_shapes(self):
        eps, group_size = 1.0e-6, 128
        for m, n in ((1, 7168), (384, 7168), (4096, 7168)):
            with self.subTest(m=m, n=n):
                torch.manual_seed(20260703 + m * 17 + n)
                x = (
                    torch.randn((m, n), device="cuda", dtype=torch.bfloat16) * 0.3
                ).contiguous()
                weight = (
                    (torch.randn((n,), device="cuda") * 0.1 + 1.0)
                    .abs()
                    .to(torch.bfloat16)
                    .contiguous()
                )

                ref_norm = flashinfer.norm.rmsnorm(x, weight, eps=eps)
                ref_norm_torch = _torch_rmsnorm(x, weight, eps)
                ref_q, ref_s = sgl_per_token_group_quant_fp8(
                    ref_norm,
                    group_size=group_size,
                    eps=1.0e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
                got_norm, got_q, got_s = rmsnorm_fp8_quant_ue8m0(
                    x, weight, eps=eps, group_size=group_size, clamp_eps=1.0e-4
                )
                torch.cuda.synchronize()

                for anchor, min_exact in ((ref_norm, 0.9999), (ref_norm_torch, 0.999)):
                    self.assertLessEqual(
                        float((anchor.float() - got_norm.float()).abs().max()), 0.03125
                    )
                    exact = (
                        1.0
                        - int(
                            (
                                anchor.contiguous().view(torch.int16)
                                != got_norm.contiguous().view(torch.int16)
                            ).sum()
                        )
                        / anchor.numel()
                    )
                    self.assertGreaterEqual(exact, min_exact)

                assert_fp8_scale_parity(
                    self,
                    ref_q,
                    got_q,
                    ref_s,
                    got_s,
                    min_fp8_exact=0.99999,
                    min_scale_exact=0.99999,
                    max_fp8_ulp=1,
                    max_scale_byte=1,
                    label=f"m={m},n={n}",
                )

    def test_tail_ue8m0_groups_zeroed(self):
        eps, group_size, m, n = 1.0e-6, 128, 16, 640
        torch.manual_seed(20260709)
        x = (
            torch.randn((m, n), device="cuda", dtype=torch.bfloat16) * 0.3
        ).contiguous()
        weight = (
            (torch.randn((n,), device="cuda") * 0.1 + 1.0)
            .abs()
            .to(torch.bfloat16)
            .contiguous()
        )
        got_norm, got_q, got_s = rmsnorm_fp8_quant_ue8m0(
            x, weight, eps=eps, group_size=group_size, clamp_eps=1.0e-4
        )
        torch.cuda.synchronize()
        self.assertEqual(tuple(got_s.shape), (m, 2))
        self.assertEqual(int(((got_s[:, 1].to(torch.int64) >> 8) & 0xFFFFFF).sum()), 0)
        ref_norm = flashinfer.norm.rmsnorm(x, weight, eps=eps)
        self.assertLessEqual(
            float((ref_norm.float() - got_norm.float()).abs().max()), 0.03125
        )
        ref_q, ref_s = sgl_per_token_group_quant_fp8(
            got_norm,
            group_size=group_size,
            eps=1.0e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        self.assertEqual(tuple(got_q.shape), tuple(ref_q.shape))
        self.assertTrue(
            torch.equal(got_s[:, 0], ref_s[:, 0])
            and torch.equal(got_s[:, 1] & 0xFF, ref_s[:, 1] & 0xFF)
        )


if __name__ == "__main__":
    unittest.main()
