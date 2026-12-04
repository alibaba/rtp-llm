import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear import (
    _needs_int64_gemm_offsets,
    glm54_source_fp32_linear,
)


class Glm54Fp8LinearTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA is required for this target")
        self.assertEqual(torch.cuda.get_device_capability(), (10, 3))

    @staticmethod
    def inputs(rows):
        k, n = 256, 137
        x = ((torch.arange(rows * k, device="cuda") % 53) - 26).reshape(rows, k)
        x = (x.float() / 8).to(torch.bfloat16)
        # Power-of-two activation scales make the torch FP8 cast an
        # independent reference with unambiguous rounding.
        x[:, 0] = 7.0
        x[:, 128] = -3.5
        weights = ((torch.arange(n * k, device="cuda") % 71) - 35).reshape(n, k)
        weights = (weights.float() / 8).to(torch.float8_e4m3fn)
        # Deliberately non-power-of-two scales and both block axes have a stride.
        scales = torch.tensor(
            [[0.0113, 0.059], [0.0275, 0.0931]], dtype=torch.float32, device="cuda"
        ).T
        return x, weights, scales

    @staticmethod
    def reference(x, weights, scales, bias=None):
        k = x.shape[-1]
        n = weights.shape[0]
        blocks = x.float().reshape(-1, k // 128, 128)
        activation_scale = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448
        quantized = (
            (blocks / activation_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        )
        dense_x = (quantized.float() * activation_scale).reshape(-1, k)
        dense_weight_scale = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        dense_weights = weights.float() * dense_weight_scale[:n, :k]
        output = (dense_x @ dense_weights.T).to(x.dtype).reshape(*x.shape[:-1], n)
        if bias is not None:
            output.add_(bias)
        return output

    def assert_projection(self, actual, x, weights, scales, bias=None):
        expected = self.reference(x, weights, scales, bias)
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.02)

    def test_source_scales_with_output_tail(self):
        for rows in (1, 70):
            with self.subTest(rows=rows):
                x, weights, scales = self.inputs(rows)
                if rows > 1:
                    x = x.reshape(2, 35, -1)
                bias = torch.linspace(-0.5, 0.5, 137, dtype=x.dtype, device=x.device)
                out = torch.empty((*x.shape[:-1], 137), dtype=x.dtype, device=x.device)
                actual = glm54_source_fp32_linear(x, weights, scales, out=out, bias=bias)
                self.assertIs(actual, out)
                self.assert_projection(out, x, weights, scales, bias)

    def test_int64_selection_covers_weight_and_strided_scales(self):
        n, k = 65536, 32768 + 128
        x = torch.empty((1, k), device="meta")
        out = torch.empty((1, n), device="meta")
        weight = torch.empty((n, k), device="meta")
        scales = torch.empty((n // 128, k // 128), device="meta")
        self.assertTrue(_needs_int64_gemm_offsets(x, weight, out, scales))

        x = torch.empty((1, 256), device="meta")
        out = torch.empty_like(x)
        weight = torch.empty((256, 256), device="meta")
        for last_offset in (2**31 - 1, 2**31):
            with self.subTest(last_offset=last_offset):
                scales = torch.empty_strided(
                    (2, 2), (last_offset - 1, 1), device="meta"
                )
                self.assertEqual(
                    _needs_int64_gemm_offsets(x, weight, out, scales),
                    last_offset >= 2**31,
                )

    def test_wide_offsets_match_reference(self):
        x, weights, scales = self.inputs(70)
        with patch(
            "rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear._needs_int64_gemm_offsets",
            return_value=True,
        ):
            actual = glm54_source_fp32_linear(x, weights, scales)
        self.assert_projection(actual, x, weights, scales)

    def test_empty_rows_and_zero_activation(self):
        x, weights, scales = self.inputs(3)
        out = torch.empty((0, weights.shape[0]), dtype=x.dtype, device=x.device)
        actual = glm54_source_fp32_linear(x[:0], weights, scales, out=out)
        self.assertIs(actual, out)
        zero_output = glm54_source_fp32_linear(torch.zeros_like(x), weights, scales)
        torch.testing.assert_close(zero_output, torch.zeros_like(zero_output))

    def test_rejects_single_activation_group(self):
        x, weights, scales = self.inputs(1)
        with self.assertRaisesRegex(ValueError, "at least two full 128-value groups"):
            glm54_source_fp32_linear(
                x[:, :128], weights[:, :128].contiguous(), scales[:, :1]
            )

    def test_cuda_graph_replay_uses_updated_input(self):
        x, weights, scales = self.inputs(7)
        out = torch.empty((x.shape[0], weights.shape[0]), dtype=x.dtype, device=x.device)
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            glm54_source_fp32_linear(x, weights, scales, out=out)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            glm54_source_fp32_linear(x, weights, scales, out=out)
        graph.replay()
        self.assert_projection(out, x, weights, scales)
        first_output = out.clone()
        x.mul_(-0.5)
        graph.replay()
        self.assert_projection(out, x, weights, scales)
        self.assertFalse(torch.equal(first_output, out))


if __name__ == "__main__":
    unittest.main()
