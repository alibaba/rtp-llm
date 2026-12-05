"""Exercise the shared RMSNorm contract consumed by natural K3.1 DSA."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_fp8_quant_triton import (
    rmsnorm_fp8_quant_ue8m0,
)
from rtp_llm.models_py.modules.kimi_k3.natural_dsa import NaturalPairedProjection


class KimiK31NormContractTest(unittest.TestCase):
    def test_row_strided_queries_support_shared_fp8_and_nvfp4(self):
        self.assertTrue(torch.cuda.is_available(), "requires the CUDA CI worker")
        torch.manual_seed(311)
        weight = torch.linspace(0.5, 1.5, 512, dtype=torch.bfloat16, device="cuda")
        projection = NaturalPairedProjection(
            SimpleNamespace(
                weight=weight.new_empty(512, 32).normal_(),
                dynamic_input_scale=False,
            ),
            SimpleNamespace(
                weight=weight.new_empty(16, 32).normal_(),
                dynamic_input_scale=False,
            ),
        )
        query, _ = projection(weight.new_empty(7, 32).normal_())
        self.assertFalse(query.is_contiguous())
        _, expected_values, expected_scales = rmsnorm_fp8_quant_ue8m0(
            query.contiguous(), weight, eps=1e-6
        )
        normalized, values, scales = rmsnorm_fp8_quant_ue8m0(
            query, weight, eps=1e-6, store_norm=False
        )
        self.assertIsNone(normalized)
        torch.testing.assert_close(
            values.view(torch.uint8), expected_values.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)

        partials = torch.full((2,), float("nan"), dtype=torch.float32, device="cuda")
        normalized, _, _ = rmsnorm_fp8_quant_ue8m0(
            query, weight, eps=1e-6, amax_partials=partials
        )
        reference = F.rms_norm(
            query.float(), (512,), weight.float(), eps=1e-6
        ).bfloat16()
        torch.testing.assert_close(normalized, reference, rtol=0.01, atol=0.02)
        expected_partials = torch.stack(
            [normalized[start : start + 4].abs().amax().float() for start in (0, 4)]
        )
        torch.testing.assert_close(partials, expected_partials, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
