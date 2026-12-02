import unittest

import torch

from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.model_desc.glm5 import Glm54ResidualRMSNorm
from rtp_llm.models_py.triton_kernels.common.activation import (
    silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd,
)
from rtp_llm.models_py.triton_kernels.common.fused_add_rmsnorm_fp8_quant import (
    fused_add_rmsnorm_fp8_quant,
    fused_add_rmsnorm_fp8_quant_with_bf16_output,
)
from rtp_llm.models_py.triton_kernels.common.fused_strided_rmsnorm import (
    fused_strided_rmsnorm,
    fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output,
)


class Glm5FusedQuantTest(unittest.TestCase):
    def test_empty_strided_norm_preserves_dtype(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for width in (1536, 16384):
                x = torch.empty((0, width * 2), device="cuda", dtype=dtype)[:, ::2]
                weight = torch.ones(width, device="cuda", dtype=dtype)
                result = fused_strided_rmsnorm(x, weight)
                self.assertEqual(result.shape, x.shape)
                self.assertEqual(result.dtype, dtype)

    def check_quant(self, actual, scales, expected, packed):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(scales.dtype, torch.int32 if packed else torch.float32)
        if not expected.numel():
            return
        reference, reference_scales = sgl_per_token_group_quant_fp8(
            expected,
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=packed,
        )
        torch.testing.assert_close(scales, reference_scales)
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0, atol=0)

    def test_add_norm_quant_single_and_dual_output(self):
        torch.manual_seed(17)
        for rows in (0, 1, 33):
            for magnitude in (0.0, 1e-6, 1.0):
                for packed in (False, True):
                    with self.subTest(rows=rows, magnitude=magnitude, packed=packed):
                        hidden = (
                            torch.randn(rows, 2048, device="cuda") * magnitude
                        ).bfloat16()[:, :1536]
                        residual = torch.randn_like(hidden) * magnitude
                        weight = torch.ones(1536, device="cuda", dtype=torch.bfloat16)
                        summed = hidden.float() + residual.float()
                        normed = (
                            summed
                            * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
                        ).bfloat16()
                        for dual in (False, True):
                            working = residual.clone()
                            pointer = working.data_ptr()
                            function = (
                                fused_add_rmsnorm_fp8_quant_with_bf16_output
                                if dual
                                else fused_add_rmsnorm_fp8_quant
                            )
                            result = function(
                                hidden, working, weight, scale_ue8m0=packed
                            )
                            self.assertEqual(working.data_ptr(), pointer)
                            torch.testing.assert_close(
                                working, summed.bfloat16(), rtol=0, atol=0
                            )
                            if dual:
                                torch.testing.assert_close(result[0], normed)
                            self.check_quant(result[-2], result[-1], normed, packed)

    def test_glm54_rounds_residual_before_fused_and_fallback_norm(self):
        for width in (6144, 12288):
            # BF16 halfway values make the retained FP32 sum observably different.
            hidden = torch.tensor(
                [0.00390625, 0.001953125, 0.0009765625, -0.001953125],
                device="cuda",
                dtype=torch.bfloat16,
            ).repeat(3, width // 4)
            residual = torch.tensor(
                [1.0, -0.5, 0.25, -0.5], device="cuda", dtype=torch.bfloat16
            ).repeat(3, width // 4)
            weight = torch.ones(width, device="cuda", dtype=torch.bfloat16)
            summed = residual.float() + hidden.float()
            rounded = summed.bfloat16()
            rounded_float = rounded.float()
            expected = (
                rounded_float
                * torch.rsqrt(rounded_float.square().mean(-1, keepdim=True) + 1e-6)
            ).bfloat16()

            norm_input, norm_residual = hidden.clone(), residual.clone()
            norm, written = Glm54ResidualRMSNorm(weight)(norm_input, norm_residual)
            self.assertIs(norm, norm_input)
            self.assertIs(written, norm_residual)
            torch.testing.assert_close(norm, expected, atol=0, rtol=0)
            torch.testing.assert_close(written, rounded, atol=0, rtol=0)

            for packed in (False, True):
                with self.subTest(width=width, packed=packed):
                    for function in (
                        fused_add_rmsnorm_fp8_quant,
                        fused_add_rmsnorm_fp8_quant_with_bf16_output,
                    ):
                        working = residual.clone()
                        result = function(
                            hidden, working, weight,
                            scale_ue8m0=packed, round_residual=True,
                        )
                        torch.testing.assert_close(working, rounded, atol=0, rtol=0)
                        if len(result) == 3:
                            torch.testing.assert_close(result[0], expected, atol=0, rtol=0)
                        self.check_quant(result[-2], result[-1], expected, packed)

            if width == 6144:
                legacy, _, _ = fused_add_rmsnorm_fp8_quant_with_bf16_output(
                    hidden, residual.clone(), weight
                )
                self.assertFalse(torch.equal(legacy, expected))

    def test_glm54_rounded_norm_replays_with_updated_cuda_graph_inputs(self):
        width = 6144
        norm_input = torch.zeros(1, width, device="cuda", dtype=torch.bfloat16)
        norm_residual = torch.zeros_like(norm_input)
        quant_input = torch.zeros_like(norm_input)
        quant_residual = torch.zeros_like(norm_residual)
        weight = torch.ones_like(norm_input[0])
        norm = Glm54ResidualRMSNorm(weight)

        def run():
            norm(norm_input, norm_residual)
            return fused_add_rmsnorm_fp8_quant_with_bf16_output(
                quant_input, quant_residual, weight,
                scale_ue8m0=True, round_residual=True,
            )

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            run()
        torch.cuda.current_stream().wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        hidden_ptr, residual_ptr = norm_input.data_ptr(), norm_residual.data_ptr()

        for scale in (1, -2):
            hidden = torch.tensor(
                [0.00390625, 0.001953125, 0.0009765625, -0.001953125],
                device="cuda",
                dtype=torch.bfloat16,
            ).repeat(1, width // 4) * scale
            residual = torch.tensor(
                [1.0, -0.5, 0.25, -0.5], device="cuda", dtype=torch.bfloat16
            ).repeat(1, width // 4) * scale
            norm_input.copy_(hidden)
            quant_input.copy_(hidden)
            norm_residual.copy_(residual)
            quant_residual.copy_(residual)
            expected_residual = (hidden.float() + residual.float()).bfloat16()
            summed = expected_residual.float()
            expected = (
                summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
            ).bfloat16()

            graph.replay()

            self.assertEqual(norm_input.data_ptr(), hidden_ptr)
            self.assertEqual(norm_residual.data_ptr(), residual_ptr)
            torch.testing.assert_close(norm_input, expected, atol=0, rtol=0)
            torch.testing.assert_close(norm_residual, expected_residual, atol=0, rtol=0)
            torch.testing.assert_close(quant_residual, expected_residual, atol=0, rtol=0)
            torch.testing.assert_close(result[0], expected, atol=0, rtol=0)
            self.check_quant(result[1], result[2], expected, True)

    def test_strided_norm_quant(self):
        torch.manual_seed(19)
        for rows in (0, 1, 33):
            for packed in (False, True):
                for column_stride in (1, 2):
                    with self.subTest(
                        rows=rows, packed=packed, column_stride=column_stride
                    ):
                        x = torch.randn(
                            rows, 3072, device="cuda", dtype=torch.bfloat16
                        )[:, : 1536 * column_stride : column_stride]
                        weight = torch.ones(1536, device="cuda", dtype=torch.bfloat16)
                        expected = (
                            x.float()
                            * torch.rsqrt(
                                x.float().square().mean(-1, keepdim=True) + 1e-6
                            )
                        ).bfloat16()
                        normed, quant, scales = (
                            fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output(
                                x, weight, scale_ue8m0=packed
                            )
                        )
                        torch.testing.assert_close(normed, expected)
                        self.check_quant(quant, scales, expected, packed)

    def test_silu_quant(self):
        torch.manual_seed(23)
        for rows in (0, 1, 33):
            for magnitude in (0.0, 1e-6, 1.0):
                for packed in (False, True):
                    with self.subTest(rows=rows, magnitude=magnitude, packed=packed):
                        x = (
                            torch.randn(rows, 3072, device="cuda") * magnitude
                        ).bfloat16()
                        gate, up = x.float().chunk(2, dim=-1)
                        expected = (torch.nn.functional.silu(gate) * up).bfloat16()
                        quant, scales = (
                            silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd(
                                x, scale_ue8m0=packed
                            )
                        )
                        self.check_quant(quant, scales, expected, packed)


if __name__ == "__main__":
    unittest.main()
