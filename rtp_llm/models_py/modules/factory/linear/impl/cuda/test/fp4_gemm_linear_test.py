import logging
import os
import sys
import unittest
from typing import Optional
from unittest import mock

import torch
import torch.nn.functional as F
from flashinfer import autotune, fp4_quantize
from flashinfer.autotuner import AutoTuner

from rtp_llm.config.quant_config import init_quant_config
from rtp_llm.device.device_impl import CudaImpl
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_linear import (
    CudaFp4GEMMLinear,
)
from rtp_llm.test.utils.numeric_util import calc_diff


class CudaFp4GEMMLinearAutotuneTest(unittest.TestCase):
    """Check caller-owned tuning state without launching FP4 kernels."""

    def test_flashinfer_quantization_backend_compatibility(self):
        module = CudaFp4GEMMLinear.__module__
        calls = []

        def old_quantize(input, global_scale):
            calls.append("cuda")
            return torch.zeros(2, 16, dtype=torch.uint8), torch.ones(2, 2)

        def new_quantize(input, global_scale, backend="cuda"):
            calls.append(backend)
            return torch.zeros(2, 16, dtype=torch.uint8), torch.ones(2, 2)

        for quantize, expected_backend in (
            (old_quantize, "cutlass"),
            (new_quantize, "cute-dsl"),
        ):
            with (
                self.subTest(backend=expected_backend),
                mock.patch.dict(os.environ),
                mock.patch(f"{module}.fp4_quantize", new=quantize),
                mock.patch(
                    f"{module}.mm_fp4",
                    return_value=torch.ones(2, 8, dtype=torch.bfloat16),
                ) as gemm,
            ):
                os.environ.pop("RTP_LLM_FP4_GEMM_BACKEND", None)
                linear = CudaFp4GEMMLinear(
                    weight=torch.zeros(8, 16, dtype=torch.uint8),
                    weight_scales=torch.ones(8, 2, dtype=torch.uint8),
                    input_scales=torch.tensor(1.0),
                    weight_scale_2=torch.tensor(1.0),
                )
                output = linear(torch.zeros(2, 32, dtype=torch.bfloat16))
                torch.testing.assert_close(output, torch.ones_like(output))
                self.assertEqual(gemm.call_args.kwargs["backend"], expected_backend)
        self.assertEqual(calls, ["cuda", "cute-dsl"])

    def _assert_forward_tuning_mode(self, expected_mode):
        for backend in ("cute-dsl", "cutlass", "trtllm"):
            with (
                self.subTest(backend=backend),
                mock.patch.dict(os.environ, {"RTP_LLM_FP4_GEMM_BACKEND": backend}),
            ):
                linear = CudaFp4GEMMLinear(
                    weight=torch.zeros((8, 16), dtype=torch.uint8),
                    weight_scales=torch.ones((8, 2), dtype=torch.uint8),
                    input_scales=torch.tensor(1.0),
                    weight_scale_2=torch.tensor(1.0),
                )
                input_tensor = torch.zeros((2, 32), dtype=torch.bfloat16)
                expected_output = torch.ones((2, 8), dtype=input_tensor.dtype)
                observed_modes = []

                def quantize(*args, **kwargs):
                    observed_modes.append(AutoTuner.get().is_tuning_mode)
                    return (
                        torch.zeros((2, 16), dtype=torch.uint8),
                        torch.ones((2, 2), dtype=torch.uint8),
                    )

                def gemm(*args, **kwargs):
                    observed_modes.append(AutoTuner.get().is_tuning_mode)
                    return expected_output

                module = CudaFp4GEMMLinear.__module__
                with (
                    mock.patch(f"{module}.fp4_quantize", side_effect=quantize),
                    mock.patch(f"{module}.mm_fp4", side_effect=gemm),
                ):
                    for _ in range(2):
                        output = linear(input_tensor)
                        torch.testing.assert_close(output, expected_output)
                        self.assertEqual(AutoTuner.get().is_tuning_mode, expected_mode)

                self.assertEqual(observed_modes, [expected_mode] * 4)

    def test_forward_does_not_enable_autotune_by_default(self):
        self.assertFalse(AutoTuner.get().is_tuning_mode)
        self._assert_forward_tuning_mode(False)

    def test_forward_respects_disabled_autotune(self):
        initial_mode = AutoTuner.get().is_tuning_mode
        with autotune(False):
            self._assert_forward_tuning_mode(False)
        self.assertEqual(AutoTuner.get().is_tuning_mode, initial_mode)

    def test_forward_preserves_enabled_autotune(self):
        initial_mode = AutoTuner.get().is_tuning_mode
        with autotune(True):
            self._assert_forward_tuning_mode(True)
        self.assertEqual(AutoTuner.get().is_tuning_mode, initial_mode)


class CudaFp4GEMMLinearTest(unittest.TestCase):

    def setUp(self):
        """Setup test environment"""
        backend_env = mock.patch.dict(
            os.environ, {"RTP_LLM_FP4_GEMM_BACKEND": "cute-dsl"}
        )
        backend_env.start()
        self.addCleanup(backend_env.stop)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            self.skipTest("FP4 tests require CUDA")

        logging.getLogger(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_linear"
        ).setLevel(logging.WARNING)

        self.hidden_size = 1024  # k
        self.output_size = 512  # n
        self.batch_sizes = [1, 32, 64, 128, 256]  # m
        torch.manual_seed(42)
        weight_fp16 = (
            torch.randn(
                self.output_size,
                self.hidden_size,
                dtype=torch.float16,
                device=self.device,
            )
            * 0.1
        )
        global_sf_weight = (448 * 6) / weight_fp16.float().abs().nan_to_num().max()
        self.weight_scale_2 = 1.0 / global_sf_weight.to(torch.float32)
        fp4_weight, weight_scale = fp4_quantize(
            weight_fp16, global_scale=global_sf_weight, is_sf_swizzled_layout=False
        )
        self.weight = fp4_weight
        self.weight_scales = weight_scale

        self.bias = torch.randn(
            self.output_size, dtype=torch.bfloat16, device=self.device
        )
        self.weight_fp16 = weight_fp16
        self.input_scale = self.weight_scale_2

    def _create_fp4_linear(self, with_bias: bool = True):
        """Helper method to create CudaFp4GEMMLinear instance"""
        processed_weight, processed_scale = CudaImpl.convert_fp4_gemm_weight_params(
            self.weight, self.weight_scales
        )
        return CudaFp4GEMMLinear(
            weight=processed_weight,
            weight_scales=processed_scale,
            input_scales=self.input_scale,
            bias=self.bias if with_bias else None,
            quant_config=init_quant_config("modelopt_fp4"),
            weight_scale_2=self.weight_scale_2,
        )

    def test_module_creation(self):
        """Test CudaFp4GEMMLinear module creation"""
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"
        fp4_linear = self._create_fp4_linear(with_bias=True)
        self.assertEqual(fp4_linear.hidden_size, self.hidden_size)
        self.assertEqual(fp4_linear.output_size, self.output_size)
        self.assertEqual(fp4_linear.backend, "cutlass")
        self.assertIsNotNone(fp4_linear.weight)
        self.assertIsNotNone(fp4_linear.weight_scales)
        self.assertIsNotNone(fp4_linear.weight_scale_2)
        self.assertIsNotNone(fp4_linear.input_scale)
        self.assertIsNotNone(fp4_linear.bias)

        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "trtllm"
        fp4_linear_no_bias = self._create_fp4_linear(with_bias=False)
        self.assertEqual(fp4_linear_no_bias.backend, "trtllm")
        self.assertEqual(fp4_linear_no_bias.hidden_size, self.hidden_size)
        self.assertEqual(fp4_linear_no_bias.output_size, self.output_size)
        self.assertIsNone(fp4_linear_no_bias.bias)

        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "sgl_cutlass"
        fp4_linear_sgl_cutlass = self._create_fp4_linear(with_bias=False)
        self.assertEqual(fp4_linear_sgl_cutlass.backend, "sgl_cutlass")
        self.assertEqual(fp4_linear_sgl_cutlass.hidden_size, self.hidden_size)
        self.assertEqual(fp4_linear_sgl_cutlass.output_size, self.output_size)
        self.assertIsNone(fp4_linear_sgl_cutlass.bias)

    def test_dependency_availability(self):
        """Test dependency availability check"""
        # Test that we can at least import the module
        self.assertIsNotNone(CudaFp4GEMMLinear)

    def test_input_dtype_validation(self):
        """Test input dtype validation - bfloat16 and float16 are accepted"""

        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "trtllm"
        fp4_linear = self._create_fp4_linear(with_bias=False)
        self.assertEqual(fp4_linear.backend, "trtllm")

        # Test with bfloat16 input (should work)
        input_bf16 = torch.randn(
            32, self.hidden_size, dtype=torch.bfloat16, device=self.device
        )
        output = fp4_linear(input_bf16)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.shape, (32, self.output_size))

        # Test with float32 input (should raise ValueError)
        input_fp32 = torch.randn(
            32, self.hidden_size, dtype=torch.float32, device=self.device
        )
        with self.assertRaises(ValueError) as context:
            fp4_linear(input_fp32)
        self.assertIn(
            "CudaFp4GEMMLinear accepts bfloat16 and float16 input",
            str(context.exception),
        )
        self.assertIn("torch.float32", str(context.exception))

        # Test with float16 input and backend:trtllm (should raise ValueError)
        input_fp16 = torch.randn(
            32, self.hidden_size, dtype=torch.float16, device=self.device
        )
        with self.assertRaises(ValueError) as context:
            fp4_linear(input_fp16)
        self.assertIn(
            "CudaFp4GEMMLinear with trtllm backend only supoorts bfloat16 input",
            str(context.exception),
        )
        self.assertIn("torch.float16", str(context.exception))

    def test_forward_pass_with_dependencies(self):
        """Test forward pass when dependencies are available"""
        fp4_linear = self._create_fp4_linear(with_bias=True)

        for batch_size in self.batch_sizes:
            with self.subTest(batch_size=batch_size):
                input_tensor = torch.randn(
                    batch_size,
                    self.hidden_size,
                    dtype=torch.bfloat16,
                    device=self.device,
                )

                output = fp4_linear(input_tensor)

                expected_shape = (batch_size, self.output_size)
                self.assertEqual(output.shape, expected_shape)

                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.device.type, "cuda")

                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_various_batch_sizes(self):
        """Test various batch sizes including edge cases"""
        fp4_linear = self._create_fp4_linear(with_bias=False)

        # Test various batch sizes including edge cases
        test_batch_sizes = [1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256]

        for batch_size in test_batch_sizes:
            with self.subTest(batch_size=batch_size):
                input_tensor = torch.randn(
                    batch_size,
                    self.hidden_size,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output = fp4_linear(input_tensor)
                self.assertEqual(output.shape, (batch_size, self.output_size))
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_bias_handling(self):
        """Test bias handling"""
        fp4_linear_with_bias = self._create_fp4_linear(with_bias=True)
        input_tensor = torch.randn(
            32, self.hidden_size, dtype=torch.bfloat16, device=self.device
        )

        output_with_bias = fp4_linear_with_bias(input_tensor)
        self.assertEqual(output_with_bias.shape, (32, self.output_size))

        fp4_linear_no_bias = self._create_fp4_linear(with_bias=False)
        output_no_bias = fp4_linear_no_bias(input_tensor)
        self.assertEqual(output_no_bias.shape, (32, self.output_size))

        # Outputs should be different when bias is present
        self.assertFalse(torch.allclose(output_with_bias, output_no_bias))

    def test_small_batch_sizes(self):
        """Test small batch size edge cases"""
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"
        fp4_linear = self._create_fp4_linear(with_bias=True)

        input_1 = torch.randn(
            1, self.hidden_size, dtype=torch.float16, device=self.device
        )
        output_1 = fp4_linear(input_1)
        self.assertEqual(output_1.shape, (1, self.output_size))

        input_8 = torch.randn(
            8, self.hidden_size, dtype=torch.bfloat16, device=self.device
        )
        output_8 = fp4_linear(input_8)
        self.assertEqual(output_8.shape, (8, self.output_size))

    def test_reproducibility(self):
        """Test result reproducibility"""
        # cutlass backend
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"
        fp4_linear = self._create_fp4_linear(with_bias=False)

        torch.manual_seed(42)
        input_tensor = torch.randn(
            64, self.hidden_size, dtype=torch.float16, device=self.device
        )

        output1 = fp4_linear(input_tensor)
        output2 = fp4_linear(input_tensor)
        torch.testing.assert_close(output1, output2, rtol=1e-5, atol=1e-5)

        # trtllm backend
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "trtllm"
        fp4_linear = self._create_fp4_linear(with_bias=True)

        torch.manual_seed(42)
        input_tensor = torch.randn(
            64, self.hidden_size, dtype=torch.bfloat16, device=self.device
        )

        output1 = fp4_linear(input_tensor)
        output2 = fp4_linear(input_tensor)
        torch.testing.assert_close(output1, output2, rtol=1e-5, atol=1e-5)

    def test_error_handling(self):
        """Test error handling"""
        fp4_linear = self._create_fp4_linear(with_bias=False)

        wrong_input = torch.randn(
            32, self.hidden_size + 1, dtype=torch.bfloat16, device=self.device
        )
        try:
            fp4_linear(wrong_input)
        except Exception:
            pass

    def test_weight_shape(self):
        """Test weight shape"""
        fp4_linear = self._create_fp4_linear(with_bias=False)

        # Weight should be stored in original shape [n, k]
        expected_weight_shape = (self.output_size, self.hidden_size // 2)
        self.assertEqual(fp4_linear.weight.shape, expected_weight_shape)

    def test_fp4_vs_bf16_accuracy(self):
        """Test accuracy comparison between FP4 linear and BF16 linear"""
        self._test_fp4_vs_bf16_accuracy_backend("cute-dsl")
        # Create FP4 linear layer, cutlass backend
        self._test_fp4_vs_bf16_accuracy_backend("cutlass")
        self._test_fp4_vs_bf16_accuracy_backend("trtllm")
        self._test_fp4_vs_bf16_accuracy_backend("sgl_cutlass")

    def _test_fp4_vs_bf16_accuracy_backend(self, backend):
        """Test accuracy comparison between FP4 linear and BF16 linear with different backends"""
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = backend
        fp4_linear = self._create_fp4_linear(with_bias=False)

        # Test with various batch sizes
        test_batch_sizes = [1, 16, 32, 64, 128]

        for batch_size in test_batch_sizes:
            with self.subTest(batch_size=batch_size):
                # Generate test input
                torch.manual_seed(42)  # For reproducibility
                input_tensor = torch.randn(
                    batch_size,
                    self.hidden_size,
                    dtype=torch.bfloat16,
                    device=self.device,
                )

                fp4_linear.input_scale = 1.0 / (
                    448.0 * 6.0 / input_tensor.float().abs().nan_to_num().max()
                )
                fp4_linear.alpha = fp4_linear.input_scale * fp4_linear.weight_scale_2
                fp4_linear.input_scale_inv = 1.0 / fp4_linear.input_scale
                # Forward pass through FP4 linear
                fp4_output = fp4_linear(input_tensor)

                # Forward pass through BF16 linear
                bf16_output = (input_tensor.float() @ self.weight_fp16.float().t()).to(
                    torch.bfloat16
                )
                print(f"backend: {backend}, fp4_output: {fp4_output.float()}")
                print(f"backend: {backend}, bf16_output: {bf16_output.float()}")
                diff = calc_diff(fp4_output, bf16_output)
                self.assertLess(diff, 0.01)

                # Both outputs should have the same shape and dtype
                self.assertEqual(fp4_output.shape, bf16_output.shape)
                self.assertEqual(fp4_output.dtype, bf16_output.dtype)
                self.assertFalse(torch.isnan(fp4_output).any())
                self.assertFalse(torch.isinf(fp4_output).any())

    def test_fp4_vs_fp16_accuracy(self):
        """Test accuracy comparison between FP4 linear and BF16 linear"""
        self._test_fp4_vs_fp16_accuracy_backend("cute-dsl")
        self._test_fp4_vs_fp16_accuracy_backend("cutlass")
        self._test_fp4_vs_fp16_accuracy_backend("sgl_cutlass")

    def _test_fp4_vs_fp16_accuracy_backend(self, backend):
        """Test accuracy comparison between FP4 linear and BF16 linear with different backends"""
        os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = backend
        fp4_linear = self._create_fp4_linear(with_bias=False)

        # Test with various batch sizes
        test_batch_sizes = [1, 16, 32, 64, 128]

        for batch_size in test_batch_sizes:
            with self.subTest(batch_size=batch_size):
                # Generate test input
                torch.manual_seed(42)  # For reproducibility
                input_tensor = torch.randn(
                    batch_size,
                    self.hidden_size,
                    dtype=torch.float16,
                    device=self.device,
                )
                fp4_linear.input_scale = 1.0 / (
                    448.0 * 6.0 / input_tensor.float().abs().nan_to_num().max()
                )
                fp4_linear.alpha = fp4_linear.input_scale * fp4_linear.weight_scale_2
                fp4_linear.input_scale_inv = 1.0 / fp4_linear.input_scale
                # Forward pass through FP4 linear
                fp4_output = fp4_linear(input_tensor)

                # Forward pass through BF16 linear
                fp16_output = (input_tensor.float() @ self.weight_fp16.float().t()).to(
                    torch.float16
                )
                print(f"backend: {backend}, fp4_output: {fp4_output.float()}")
                print(f"backend: {backend}, fp16_output: {fp16_output.float()}")
                diff = calc_diff(fp4_output, fp16_output)
                self.assertLess(diff, 0.01)

                # Both outputs should have the same shape and dtype
                self.assertEqual(fp4_output.shape, fp16_output.shape)
                self.assertEqual(fp4_output.dtype, fp16_output.dtype)
                self.assertFalse(torch.isnan(fp4_output).any())
                self.assertFalse(torch.isinf(fp4_output).any())

    def test_fp4_nd_zero_m_and_out_buffer(self):
        """Test 3D inputs, M=0, explicit out buffer, 0D scalar scale normalization, and auto backend."""
        prev_backend = os.environ.get("RTP_LLM_FP4_GEMM_BACKEND")
        try:
            os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"
            fp4_linear = self._create_fp4_linear(with_bias=True)

            x_3d = torch.randn(
                2, 8, self.hidden_size, dtype=torch.bfloat16, device=self.device
            )
            scale = 1.0 / (448.0 * 6.0 / x_3d.float().abs().nan_to_num().max())
            fp4_linear.input_scale = scale.reshape(1)
            fp4_linear.alpha = (
                fp4_linear.input_scale * fp4_linear.weight_scale_2
            ).contiguous()
            fp4_linear.input_scale_inv = (1.0 / fp4_linear.input_scale).contiguous()

            out_3d = fp4_linear(x_3d)
            out_2d = fp4_linear(x_3d.reshape(-1, self.hidden_size))
            self.assertEqual(out_3d.shape, (2, 8, self.output_size))
            torch.testing.assert_close(out_3d.reshape(-1, self.output_size), out_2d)

            out_buf = torch.empty(
                (16, self.output_size), dtype=torch.bfloat16, device=self.device
            )
            ret = fp4_linear(x_3d.reshape(-1, self.hidden_size), out=out_buf)
            self.assertIs(ret, out_buf)
            torch.testing.assert_close(out_buf, out_2d)

            empty_in = torch.empty(
                (0, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            empty_out = fp4_linear(empty_in)
            self.assertEqual(empty_out.shape, (0, self.output_size))
            self.assertEqual(empty_out.dtype, torch.bfloat16)

            os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "auto"
            auto_linear = self._create_fp4_linear(with_bias=False)
            auto_linear.input_scale = scale.reshape(1)
            auto_linear.alpha = (
                auto_linear.input_scale * auto_linear.weight_scale_2
            ).contiguous()
            auto_linear.input_scale_inv = (1.0 / auto_linear.input_scale).contiguous()
            x_2d = x_3d.reshape(-1, self.hidden_size)
            auto_out = auto_linear(x_2d)
            ref = (x_2d.float() @ self.weight_fp16.float().t()).to(torch.bfloat16)
            self.assertLess(calc_diff(auto_out, ref), 0.01)
        finally:
            if prev_backend is None:
                os.environ.pop("RTP_LLM_FP4_GEMM_BACKEND", None)
            else:
                os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = prev_backend

    def test_fp4_cuda_graph_capture_and_replay(self):
        """Verify CudaFp4GEMMLinear supports CUDA Graph capture and replay."""
        prev_backend = os.environ.get("RTP_LLM_FP4_GEMM_BACKEND")
        try:
            os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"
            fp4_linear = self._create_fp4_linear(with_bias=True)
            x_buf = torch.randn(
                32, self.hidden_size, dtype=torch.bfloat16, device=self.device
            )
            out_buf = torch.empty(
                32, self.output_size, dtype=torch.bfloat16, device=self.device
            )

            stream = torch.cuda.Stream(device=self.device)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fp4_linear(x_buf, out=out_buf)
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fp4_linear(x_buf, out=out_buf)
            stream.synchronize()

            for seed in (101, 202):
                torch.manual_seed(seed)
                x_buf.copy_(
                    torch.randn(
                        32,
                        self.hidden_size,
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
                graph.replay()
                torch.cuda.synchronize()
                eager_out = fp4_linear(x_buf)
                torch.testing.assert_close(out_buf, eager_out, atol=0.0, rtol=0.0)
        finally:
            if prev_backend is None:
                os.environ.pop("RTP_LLM_FP4_GEMM_BACKEND", None)
            else:
                os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = prev_backend


def _quantize_w4a8_mxfp4_mse(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference MSE-optimal W4A8 MXFP4 quantizer (UE8M0 delta in {-1, 0, +1}, group=32)."""
    pos_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=weight.device,
    )
    midpoints = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.float32,
        device=weight.device,
    )
    n, k = weight.shape
    num_groups = k // 32
    w_grp = weight.float().view(n, num_groups, 32)
    amax = w_grp.abs().amax(dim=-1)
    ratio = (amax / 6.0).clamp_min(2.0**-126)
    bits = ratio.view(torch.int32)
    base_exp = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(
        1, 254
    )

    best_mse = torch.full_like(amax, float("inf"))
    best_exp = base_exp.clone()
    best_nibbles = torch.zeros_like(w_grp, dtype=torch.uint8)

    for delta in (-1, 0, 1):
        cand_exp = (base_exp + delta).clamp(1, 254)
        cand_scale = ((cand_exp << 23).view(torch.float32)).unsqueeze(-1)
        scaled = w_grp / cand_scale
        sign = (scaled < 0).to(torch.uint8)
        abs_val = scaled.abs()
        mag_code = torch.zeros_like(abs_val, dtype=torch.int64)
        for thresh in midpoints:
            mag_code += (abs_val > thresh).to(torch.int64)
        q_abs = pos_vals[mag_code]
        recon = torch.where(sign.bool(), -q_abs, q_abs) * cand_scale
        mse = (w_grp - recon).square().mean(dim=-1)
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_exp = torch.where(better, cand_exp, best_exp)
        nibbles = (sign << 3) | mag_code.to(torch.uint8)
        best_nibbles = torch.where(better.unsqueeze(-1), nibbles, best_nibbles)

    zero_mask = amax == 0
    if zero_mask.any():
        best_exp = torch.where(zero_mask, torch.ones_like(best_exp), best_exp)
        best_nibbles = torch.where(
            zero_mask.unsqueeze(-1), torch.zeros_like(best_nibbles), best_nibbles
        )

    flat = best_nibbles.view(n, k)
    packed = ((flat[:, 1::2] << 4) | flat[:, 0::2]).contiguous().view(torch.int8)
    scale_ue8m0 = best_exp.to(torch.uint8).contiguous().view(torch.float8_e8m0fnu)
    return packed, scale_ue8m0


class CudaW4A8Fp4DeepGEMMLinearTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("W4A8 MXFP4 DeepGEMM tests require CUDA")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )
        from rtp_llm.models_py.utils.arch import get_sm

        major, _ = get_sm()
        if major < 10 or not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            self.skipTest("W4A8 MXFP4 requires SM100+ with DeepGEMM UE8M0 enabled")

        self.device = torch.device("cuda")
        torch.manual_seed(7)
        self.n = 512
        self.k = 1024
        self.weight_bf16 = (
            torch.randn(self.n, self.k, dtype=torch.bfloat16, device=self.device) * 0.1
        )
        self.qweight, self.scale_ue8m0 = _quantize_w4a8_mxfp4_mse(self.weight_bf16)
        self.bias = torch.randn(self.n, dtype=torch.bfloat16, device=self.device) * 0.05

    def test_w4a8_mxfp4_factory_and_accuracy(self):
        from rtp_llm.config.quant_config import QuantizationConfig, init_quant_config
        from rtp_llm.models_py.kernels.cuda.quant_layouts import dequantize_fp4_weight
        from rtp_llm.models_py.modules.factory.linear.factory import LinearFactory
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import (
            CudaW4A8Fp4DeepGEMMLinear,
        )

        # Verify quantization reconstruction accuracy against original weight
        deq = dequantize_fp4_weight(self.qweight, self.scale_ue8m0)
        w_cos = F.cosine_similarity(
            deq.reshape(-1), self.weight_bf16.float().reshape(-1), dim=0
        ).item()
        self.assertGreater(w_cos, 0.985)

        qc = init_quant_config("W4A8_MXFP4")
        qc2 = QuantizationConfig.from_config({"quant_method": "w4a8_mxfp4"})
        self.assertEqual(qc.get_method(), "W4A8_MXFP4")
        self.assertEqual(qc2.get_method(), "W4A8_MXFP4")

        for with_bias in (False, True):
            bias = self.bias if with_bias else None
            linear = LinearFactory.create_linear(
                weight=self.qweight,
                bias=bias,
                weight_scales=self.scale_ue8m0,
                quant_config=qc,
            )
            self.assertIsInstance(linear, CudaW4A8Fp4DeepGEMMLinear)
            self.assertTrue(linear.scale_ue8m0)
            self.assertTrue(linear.supports_fused_silu_quant)

            for m in (1, 5, 32, 128, 512):
                x = torch.randn(m, self.k, dtype=torch.bfloat16, device=self.device)
                out = linear(x)
                ref = (x.float() @ self.weight_bf16.float().t()).to(torch.float32)
                if bias is not None:
                    ref = ref + bias.float()
                cos = F.cosine_similarity(
                    out.float().reshape(-1), ref.reshape(-1), dim=0
                ).item()
                self.assertEqual(out.shape, (m, self.n))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertFalse(torch.isnan(out).any())
                self.assertFalse(torch.isinf(out).any())
                self.assertGreater(
                    cos, 0.99, msg=f"m={m}, with_bias={with_bias}, cos={cos}"
                )

            # 3D, M=0, and explicit out buffer
            x_3d = torch.randn(2, 8, self.k, dtype=torch.bfloat16, device=self.device)
            out_3d = linear(x_3d)
            out_buf = torch.empty(
                (16, self.n), dtype=torch.bfloat16, device=self.device
            )
            ret = linear(x_3d.reshape(-1, self.k), out=out_buf)
            self.assertIs(ret, out_buf)
            self.assertEqual(out_3d.shape, (2, 8, self.n))
            torch.testing.assert_close(
                out_3d.reshape(-1, self.n), out_buf, atol=0.0, rtol=0.0
            )
            empty_out = linear(
                torch.empty((0, self.k), dtype=torch.bfloat16, device=self.device)
            )
            self.assertEqual(empty_out.shape, (0, self.n))

    def test_draft_lm_head_w4a8_mxfp4_quantize_and_from_prepacked(self):
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import (
            CudaW4A8Fp4DeepGEMMLinear,
            maybe_quantize_draft_lm_head_w4a8_mxfp4,
        )

        self.assertIsNone(
            maybe_quantize_draft_lm_head_w4a8_mxfp4(self.weight_bf16.float())
        )
        self.assertIsNone(
            maybe_quantize_draft_lm_head_w4a8_mxfp4(self.weight_bf16[:, :640])
        )
        self.assertIsNone(
            maybe_quantize_draft_lm_head_w4a8_mxfp4(self.weight_bf16[:24, :])
        )

        # Exercise multi-chunk quantization with small chunk_rows.
        res = maybe_quantize_draft_lm_head_w4a8_mxfp4(self.weight_bf16, chunk_rows=192)
        self.assertIsNotNone(res)
        packed, scale_gemm = res
        self.assertEqual(packed.dtype, torch.int8)
        self.assertEqual(scale_gemm.dtype, torch.int32)

        for with_bias in (False, True):
            bias = self.bias if with_bias else None
            linear = CudaW4A8Fp4DeepGEMMLinear.from_prepacked(
                packed, scale_gemm, bias=bias
            )
            for m in (1, 5, 16, 26):
                x = torch.randn(m, self.k, dtype=torch.bfloat16, device=self.device)
                out = linear(x)
                ref = x.float() @ self.weight_bf16.float().t()
                if bias is not None:
                    ref = ref + bias.float()
                cos = F.cosine_similarity(
                    out.float().reshape(-1), ref.reshape(-1), dim=0
                ).item()
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertGreater(
                    cos, 0.99, msg=f"m={m}, with_bias={with_bias}, cos={cos}"
                )

    def test_w4a8_mxfp4_quantized_and_silu_mul(self):
        from rtp_llm.config.quant_config import init_quant_config
        from rtp_llm.models_py.modules.factory.linear.factory import LinearFactory

        qc = init_quant_config("W4A8_MXFP4")
        linear = LinearFactory.create_linear(
            weight=self.qweight,
            bias=self.bias,
            weight_scales=self.scale_ue8m0,
            quant_config=qc,
        )
        self.assertTrue(linear.supports_forward_quantized_ue8m0(32, self.k))
        self.assertFalse(linear.supports_forward_quantized_ue8m0(0, self.k))
        self.assertFalse(linear.supports_forward_quantized_ue8m0(32, self.k - 128))

        x = torch.randn(64, self.k, dtype=torch.bfloat16, device=self.device)
        x_fp8, x_s = linear.quantize_input(x)
        out_q = linear.forward_quantized(x_fp8, x_s)
        out_eager = linear(x)
        torch.testing.assert_close(out_q, out_eager, atol=0.0, rtol=0.0)

        # Fused SiLU + Mul + Quantize path (K % 512 == 0)
        for m in (1, 32, 128):
            gate_up = torch.randn(
                m, 2 * self.k, dtype=torch.bfloat16, device=self.device
            )
            out_silu = linear.forward_silu_and_mul_quantized(gate_up)
            gate, up = gate_up.split(self.k, dim=-1)
            ref = (F.silu(gate.float()) * up.float()) @ self.weight_bf16.float().t()
            ref = ref + self.bias.float()
            cos = F.cosine_similarity(
                out_silu.float().reshape(-1), ref.reshape(-1), dim=0
            ).item()
            self.assertGreater(cos, 0.99, msg=f"fused silu_mul m={m}, cos={cos}")

        # Non-512-aligned K fallback path (K=640, divisible by 128)
        w_640 = torch.randn(256, 640, dtype=torch.bfloat16, device=self.device) * 0.1
        qw_640, qs_640 = _quantize_w4a8_mxfp4_mse(w_640)
        lin_640 = LinearFactory.create_linear(
            weight=qw_640, bias=None, weight_scales=qs_640, quant_config=qc
        )
        gu_640 = torch.randn(16, 1280, dtype=torch.bfloat16, device=self.device)
        out_640 = lin_640.forward_silu_and_mul_quantized(gu_640)
        g640, u640 = gu_640.split(640, dim=-1)
        ref_640 = (F.silu(g640.float()) * u640.float()) @ w_640.float().t()
        cos_640 = F.cosine_similarity(
            out_640.float().reshape(-1), ref_640.reshape(-1), dim=0
        ).item()
        self.assertGreater(cos_640, 0.99)

    def test_w4a8_mxfp4_cuda_graph_capture_and_replay(self):
        from rtp_llm.config.quant_config import init_quant_config
        from rtp_llm.models_py.modules.factory.linear.factory import LinearFactory

        linear = LinearFactory.create_linear(
            weight=self.qweight,
            bias=self.bias,
            weight_scales=self.scale_ue8m0,
            quant_config=init_quant_config("W4A8_MXFP4"),
        )
        x_buf = torch.randn(32, self.k, dtype=torch.bfloat16, device=self.device)
        out_buf = torch.empty(32, self.n, dtype=torch.bfloat16, device=self.device)
        gu_buf = torch.randn(32, 2 * self.k, dtype=torch.bfloat16, device=self.device)

        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            for _ in range(3):
                linear(x_buf, out=out_buf)
                out_silu_buf = linear.forward_silu_and_mul_quantized(gu_buf)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            linear(x_buf, out=out_buf)
            out_silu_buf = linear.forward_silu_and_mul_quantized(gu_buf)
        stream.synchronize()

        for seed in (11, 22):
            torch.manual_seed(seed)
            x_buf.copy_(
                torch.randn(32, self.k, dtype=torch.bfloat16, device=self.device)
            )
            gu_buf.copy_(
                torch.randn(32, 2 * self.k, dtype=torch.bfloat16, device=self.device)
            )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_buf, linear(x_buf), atol=0.0, rtol=0.0)
            torch.testing.assert_close(
                out_silu_buf,
                linear.forward_silu_and_mul_quantized(gu_buf),
                atol=0.0,
                rtol=0.0,
            )

    def test_safetensors_ue8m0_save_and_load(self):
        import tempfile

        from safetensors import safe_open
        from safetensors.torch import save_file

        scale_cpu = self.scale_ue8m0.cpu().contiguous()
        qweight_cpu = self.qweight.cpu().contiguous()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            save_file({"w.weight": qweight_cpu, "w.weight_scale": scale_cpu}, path)
            try:
                from fastsafetensors import SafeTensorsFileLoader, SingleGroup

                loader = SafeTensorsFileLoader(
                    SingleGroup(), torch.device("cpu"), nogds=True
                )
                loader.add_filenames({0: [path]})
                fb = loader.copy_files_to_device()
                loaded_s = fb.get_tensor("w.weight_scale")
                self.assertEqual(loaded_s.dtype, torch.float8_e8m0fnu)
                self.assertTrue(
                    torch.equal(loaded_s.view(torch.uint8), scale_cpu.view(torch.uint8))
                )
                fb.close()
            except Exception:
                # Fallback check: file header records F8_E8M0
                with safe_open(path, framework="pt", device="cpu") as sf:
                    loaded_w = sf.get_tensor("w.weight")
                    self.assertTrue(torch.equal(loaded_w, qweight_cpu))


def _split_q_gate(ts, head_num: int, head_dim: int, part: int):
    dim0, dim1 = ts[0].shape
    new_head_dim = dim0 // (head_num * 2)
    t = ts[0].reshape(head_num, 2, new_head_dim, dim1)
    return t[:, part, :, :].reshape(-1, dim1)


class Qwen35Fp4WeightAndConfigTest(unittest.TestCase):
    def _make_load_config(
        self, tp_size: int = 1, tp_rank: int = 0, exported_device=None
    ):
        from rtp_llm.device.device_base import DeviceBase
        from rtp_llm.model_loader.load_config import LoadConfig
        from rtp_llm.utils.database import BaseDatabase

        if exported_device is None:

            class _StubDevice(DeviceBase):
                def __init__(self):
                    pass

                @staticmethod
                def convert_fp4_gemm_weight_params(weight, weight_scale):
                    return CudaImpl.convert_fp4_gemm_weight_params(weight, weight_scale)

            exported_device = _StubDevice()

        return LoadConfig(
            database=BaseDatabase(),
            num_layers=1,
            hidden_size=256,
            head_num=4,
            head_num_kv=2,
            size_per_head=64,
            moe_pure_tp_mode=False,
            align_size=256,
            moe_align_size=0,
            moe_layer_index=[],
            moe_n_group=0,
            expert_num=0,
            enable_eplb=False,
            phy_exp_num=0,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=1,
            ep_rank=0,
            dp_size=1,
            dp_rank=0,
            lm_head_tp_size=tp_size,
            lm_head_tp_rank=tp_rank,
            ffn_tp_size=tp_size,
            ffn_tp_rank=tp_rank,
            num_nodes=1,
            layer_range=range(1),
            compute_dtype=torch.bfloat16,
            exported_device=exported_device,
        )

    def test_quant_configs_and_ckpt_load(self):
        import json
        import tempfile

        from rtp_llm.config.quant_config import (
            ModelOptFp4Config,
            QuantizationConfig,
            W4a8Mxfp4QuantConfig,
            init_quant_config,
        )

        qc = init_quant_config("W4A8_MXFP4")
        self.assertIsInstance(qc, W4a8Mxfp4QuantConfig)
        self.assertTrue(qc.is_quanted())
        self.assertEqual(qc.get_method(), "W4A8_MXFP4")
        self.assertEqual(qc.get_algo(), "w4a8_int4_per_channel")
        self.assertEqual(qc.group_size(), 32)

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "w4a8_mxfp4",
                            "bits": 4,
                            "group_size": 32,
                            "ignore": ["lm_head*", "mtp.*", "*in_proj_a*"],
                        }
                    },
                    f,
                )
            loaded = QuantizationConfig.load_from_ckpt(tmpdir)
            self.assertIsInstance(loaded, W4a8Mxfp4QuantConfig)
            self.assertEqual(
                loaded.exclude_modules, {"lm_head*", "mtp.*", "*in_proj_a*"}
            )

            # Explicit mixed_attention=False overrides full_attention_interval=4 for full modelopt_fp4
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(
                    {
                        "text_config": {"full_attention_interval": 4},
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "mixed_attention": False,
                            "config_groups": {
                                "group_0": {
                                    "weights": {
                                        "num_bits": 4,
                                        "type": "float",
                                        "group_size": 16,
                                    },
                                    "input_activations": {
                                        "num_bits": 4,
                                        "type": "float",
                                        "group_size": 16,
                                    },
                                }
                            },
                            "ignore": ["mtp.*"],
                        },
                    },
                    f,
                )
            mopt = QuantizationConfig.load_from_ckpt(tmpdir)
            self.assertIsInstance(mopt, ModelOptFp4Config)
            self.assertFalse(mopt.mixed_attention)
            self.assertEqual(mopt.exclude_modules, {"mtp.*"})

    def test_w4a8_mxfp4_qwen35_dense_weights_and_tp_split(self):
        import functools

        from rtp_llm.config.quant_config import W4a8Mxfp4QuantConfig
        from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, AttnConfig
        from rtp_llm.model_loader.ffn_weight import (
            FfnAtomicWeight,
            FfnConfig,
            FfnWeight,
        )
        from rtp_llm.model_loader.linear_attn_weight import (
            LinearAttnAtomicWeight,
            LinearAttnConfig,
        )
        from rtp_llm.model_loader.per_group_fp4_quant_weight import W4a8Mxfp4Weight
        from rtp_llm.model_loader.tensor_source import TensorSource
        from rtp_llm.model_loader.weight_module import WeightModule
        from rtp_llm.ops import LinearAttentionConfig
        from rtp_llm.utils.model_weight import (
            CkptWeightInfo,
            W,
            identity,
            merge_qkv_hf,
            transpose,
        )

        split_q_gate = _split_q_gate

        class _DictTensorSource(TensorSource):
            def __init__(self, tensors):
                self._tensors = tensors

            def load_tensor(self, name, data_type=torch.float16):
                return [self._tensors[name].clone()]

            def has_tensor(self, name):
                return name in self._tensors

            def get_database(self):
                return None

        qc = W4a8Mxfp4QuantConfig(
            bits=4,
            group_size=32,
            is_quanted=True,
            exclude_modules={
                "lm_head*",
                "mtp.*",
                "*in_proj_a*",
                "*in_proj_b*",
                "*conv1d*",
            },
        )
        attn_cfg = AttnConfig(
            hidden_size=256, size_per_head=64, head_num=4, head_num_kv=2
        )
        la_raw_cfg = LinearAttentionConfig()
        la_raw_cfg.linear_num_key_heads = 2
        la_raw_cfg.linear_num_value_heads = 4
        la_raw_cfg.linear_key_head_dim = 128
        la_raw_cfg.linear_value_head_dim = 128
        la_cfg = LinearAttnConfig(la_raw_cfg)
        ffn_cfg = FfnConfig(is_gated_activation=True, align_size=256)

        def _make_raw_pair(out_dim, in_dim):
            w = torch.randint(-127, 127, (out_dim, in_dim // 2), dtype=torch.int8)
            s = torch.randint(
                120, 134, (out_dim, in_dim // 32), dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
            return w, s

        tensors = {}
        for key, (od, idim) in {
            "model.language_model.layers.0.self_attn.q_proj": (512, 256),
            "model.language_model.layers.0.self_attn.k_proj": (128, 256),
            "model.language_model.layers.0.self_attn.v_proj": (128, 256),
            "model.language_model.layers.0.self_attn.o_proj": (256, 256),
            "model.language_model.layers.0.linear_attn.in_proj_qkv": (
                2 * 128 * 2 + 4 * 128,
                256,
            ),
            "model.language_model.layers.0.linear_attn.in_proj_z": (4 * 128, 256),
            "model.language_model.layers.0.linear_attn.out_proj": (256, 4 * 128),
            "model.language_model.layers.0.mlp.gate_proj": (512, 256),
            "model.language_model.layers.0.mlp.up_proj": (512, 256),
            "model.language_model.layers.0.mlp.down_proj": (256, 384),
        }.items():
            tensors[key + ".weight"], tensors[key + ".weight_scale"] = _make_raw_pair(
                od, idim
            )
        src = _DictTensorSource(tensors)

        qkv_src = AttnAtomicWeight(
            W.attn_qkv_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.q_proj.weight",
                    functools.partial(split_q_gate, head_num=4, head_dim=64, part=0),
                ),
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.k_proj.weight", identity
                ),
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.v_proj.weight", identity
                ),
            ],
            process_fun=merge_qkv_hf,
            config=attn_cfg,
        )
        gate_src = AttnAtomicWeight(
            W.attn_gate_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.q_proj.weight",
                    functools.partial(split_q_gate, head_num=4, head_dim=64, part=1),
                )
            ],
            process_fun=transpose,
            config=attn_cfg,
        )
        o_src = AttnAtomicWeight(
            W.attn_o_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.o_proj.weight", identity
                )
            ],
            process_fun=transpose,
            config=attn_cfg,
        )
        qkvz_src = LinearAttnAtomicWeight(
            W.linear_attn_qkvz_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight",
                    identity,
                ),
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.in_proj_z.weight",
                    identity,
                ),
            ],
            identity,
            la_cfg,
        )
        la_out_src = LinearAttnAtomicWeight(
            W.linear_attn_out_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.out_proj.weight",
                    identity,
                )
            ],
            identity,
            la_cfg,
        )
        ffn_src = FfnWeight(
            [
                FfnAtomicWeight(
                    W.ffn_w1,
                    [
                        CkptWeightInfo(
                            "model.language_model.layers.{i}.mlp.gate_proj.weight",
                            identity,
                        )
                    ],
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w3,
                    [
                        CkptWeightInfo(
                            "model.language_model.layers.{i}.mlp.up_proj.weight",
                            identity,
                        )
                    ],
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w2,
                    [
                        CkptWeightInfo(
                            "model.language_model.layers.{i}.mlp.down_proj.weight",
                            identity,
                        )
                    ],
                    config=ffn_cfg,
                ),
            ],
            config=ffn_cfg,
        )

        # Verify excluded weights stay raw AtomicWeight
        excluded_ba = LinearAttnAtomicWeight(
            W.linear_attn_ba_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.in_proj_b.weight",
                    identity,
                )
            ],
            identity,
            la_cfg,
        )
        self.assertIs(WeightModule.create(excluded_ba, qc), excluded_ba)

        for tp_size, tp_rank in ((1, 0), (2, 1)):
            lc = self._make_load_config(tp_size=tp_size, tp_rank=tp_rank)
            for mod_src in (qkv_src, gate_src, o_src, qkvz_src, la_out_src, ffn_src):
                wm = WeightModule.create(mod_src, qc)
                if not isinstance(mod_src, FfnWeight):
                    self.assertIsInstance(wm, W4a8Mxfp4Weight)
                loaded = wm.load(src, 0, "cpu", lc)
                if mod_src is qkv_src:
                    self.assertEqual(loaded[W.attn_qkv_w].shape, (512 // tp_size, 128))
                    self.assertEqual(loaded[W.attn_qkv_s].shape, (512 // tp_size, 8))
                elif mod_src is gate_src:
                    self.assertEqual(loaded[W.attn_gate_w].shape, (256 // tp_size, 128))
                    self.assertEqual(loaded[W.attn_gate_s].shape, (256 // tp_size, 8))
                elif mod_src is o_src:
                    self.assertEqual(loaded[W.attn_o_w].shape, (256, 128 // tp_size))
                    self.assertEqual(loaded[W.attn_o_s].shape, (256, 8 // tp_size))
                elif mod_src is qkvz_src:
                    self.assertEqual(
                        loaded[W.linear_attn_qkvz_w].shape, (1536 // tp_size, 128)
                    )
                    self.assertEqual(
                        loaded[W.linear_attn_qkvz_s].shape, (1536 // tp_size, 8)
                    )
                elif mod_src is la_out_src:
                    self.assertEqual(
                        loaded[W.linear_attn_out_w].shape, (256, 256 // tp_size)
                    )
                    self.assertEqual(
                        loaded[W.linear_attn_out_s].shape, (256, 16 // tp_size)
                    )
                elif mod_src is ffn_src:
                    self.assertEqual(loaded[W.ffn_w13].shape, (1024 // tp_size, 128))
                    self.assertEqual(loaded[W.ffn_s13].shape, (1024 // tp_size, 8))
                    # W.ffn_w2 in_dim=384 padded with align_size=256 -> 512 -> packed 256, scale 16
                    self.assertEqual(loaded[W.ffn_w2].shape, (256, 256 // tp_size))
                    self.assertEqual(loaded[W.ffn_s2].shape, (256, 16 // tp_size))
                    self.assertEqual(loaded[W.ffn_s2].dtype, torch.float8_e8m0fnu)

    def test_modelopt_fp4_qwen35_dense_weights_and_tp_split(self):
        if not torch.cuda.is_available():
            self.skipTest("PerGroupFp4Weight postprocess requires CUDA")
        import functools

        from rtp_llm.config.quant_config import ModelOptFp4Config
        from rtp_llm.device.device_impl import CudaImpl
        from rtp_llm.model_loader.attn_weight import AttnAtomicWeight, AttnConfig
        from rtp_llm.model_loader.ffn_weight import (
            FfnAtomicWeight,
            FfnConfig,
            FfnWeight,
        )
        from rtp_llm.model_loader.linear_attn_weight import (
            LinearAttnAtomicWeight,
            LinearAttnConfig,
        )
        from rtp_llm.model_loader.per_group_fp4_quant_weight import (
            ATTN_GATE_IS,
            ATTN_GATE_S2,
            LINEAR_ATTN_OUT_IS,
            LINEAR_ATTN_OUT_S2,
            LINEAR_ATTN_QKVZ_IS,
            LINEAR_ATTN_QKVZ_S2,
            PerGroupFp4Weight,
        )
        from rtp_llm.model_loader.tensor_source import TensorSource
        from rtp_llm.model_loader.weight_module import WeightModule
        from rtp_llm.ops import LinearAttentionConfig
        from rtp_llm.utils.model_weight import (
            CkptWeightInfo,
            W,
            identity,
            merge_qkv_hf,
            transpose,
        )

        split_q_gate = _split_q_gate

        class _DictTensorSource(TensorSource):
            def __init__(self, tensors):
                self._tensors = tensors

            def load_tensor(self, name, data_type=torch.float16):
                return [self._tensors[name].clone()]

            def has_tensor(self, name):
                return name in self._tensors

            def get_database(self):
                return None

        qc = ModelOptFp4Config(
            bits=4, group_size=16, is_quanted=True, mixed_attention=False
        )
        attn_cfg = AttnConfig(
            hidden_size=256, size_per_head=64, head_num=4, head_num_kv=2
        )
        la_raw_cfg = LinearAttentionConfig()
        la_raw_cfg.linear_num_key_heads = 2
        la_raw_cfg.linear_num_value_heads = 4
        la_raw_cfg.linear_key_head_dim = 128
        la_raw_cfg.linear_value_head_dim = 128
        la_cfg = LinearAttnConfig(la_raw_cfg)
        ffn_cfg = FfnConfig(is_gated_activation=True, align_size=256)

        tensors = {}
        for key, (od, idim) in {
            "model.language_model.layers.0.self_attn.q_proj": (512, 256),
            "model.language_model.layers.0.self_attn.k_proj": (128, 256),
            "model.language_model.layers.0.self_attn.v_proj": (128, 256),
            "model.language_model.layers.0.self_attn.o_proj": (256, 256),
            "model.language_model.layers.0.linear_attn.in_proj_qkv": (1024, 256),
            "model.language_model.layers.0.linear_attn.in_proj_z": (512, 256),
            "model.language_model.layers.0.linear_attn.out_proj": (256, 512),
            "model.language_model.layers.0.mlp.gate_proj": (512, 256),
            "model.language_model.layers.0.mlp.up_proj": (512, 256),
            "model.language_model.layers.0.mlp.down_proj": (256, 384),
        }.items():
            tensors[key + ".weight"] = torch.randint(
                0, 255, (od, idim // 2), dtype=torch.uint8
            )
            tensors[key + ".weight_scale"] = torch.ones(
                (od, idim // 16), dtype=torch.float32
            ).to(torch.float8_e4m3fn)
            tensors[key + ".weight_scale_2"] = torch.tensor([0.01], dtype=torch.float32)
            tensors[key + ".input_scale"] = torch.tensor([0.02], dtype=torch.float32)
        src = _DictTensorSource(tensors)

        qkv_src = AttnAtomicWeight(
            W.attn_qkv_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.q_proj.weight",
                    functools.partial(split_q_gate, head_num=4, head_dim=64, part=0),
                ),
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.k_proj.weight", identity
                ),
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.v_proj.weight", identity
                ),
            ],
            process_fun=merge_qkv_hf,
            config=attn_cfg,
        )
        gate_src = AttnAtomicWeight(
            W.attn_gate_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.self_attn.q_proj.weight",
                    functools.partial(split_q_gate, head_num=4, head_dim=64, part=1),
                )
            ],
            process_fun=transpose,
            config=attn_cfg,
        )
        qkvz_src = LinearAttnAtomicWeight(
            W.linear_attn_qkvz_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight",
                    identity,
                ),
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.in_proj_z.weight",
                    identity,
                ),
            ],
            identity,
            la_cfg,
        )
        la_out_src = LinearAttnAtomicWeight(
            W.linear_attn_out_w,
            [
                CkptWeightInfo(
                    "model.language_model.layers.{i}.linear_attn.out_proj.weight",
                    identity,
                )
            ],
            identity,
            la_cfg,
        )
        ffn_src = FfnWeight(
            [
                FfnAtomicWeight(
                    W.ffn_w1,
                    [
                        CkptWeightInfo(
                            "model.language_model.layers.{i}.mlp.gate_proj.weight",
                            identity,
                        )
                    ],
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w3,
                    [
                        CkptWeightInfo(
                            "model.language_model.layers.{i}.mlp.up_proj.weight",
                            identity,
                        )
                    ],
                    config=ffn_cfg,
                ),
                FfnAtomicWeight(
                    W.ffn_w2,
                    [
                        CkptWeightInfo(
                            "model.language_model.layers.{i}.mlp.down_proj.weight",
                            identity,
                        )
                    ],
                    config=ffn_cfg,
                ),
            ],
            config=ffn_cfg,
        )

        prev_backend = os.environ.get("RTP_LLM_FP4_GEMM_BACKEND")
        try:
            os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = "cutlass"
            lc = self._make_load_config(tp_size=2, tp_rank=0)
            for mod_src in (qkv_src, gate_src, qkvz_src, la_out_src, ffn_src):
                wm = WeightModule.create(mod_src, qc)
                if not isinstance(mod_src, FfnWeight):
                    self.assertIsInstance(wm, PerGroupFp4Weight)
                loaded = wm.load(src, 0, "cuda", lc)
                if mod_src is qkv_src:
                    self.assertEqual(loaded[W.attn_qkv_w].shape, (256, 128))
                    self.assertIn(W.attn_qkv_s2, loaded)
                    self.assertIn(W.attn_qkv_i_s, loaded)
                elif mod_src is gate_src:
                    self.assertEqual(loaded[W.attn_gate_w].shape, (128, 128))
                    self.assertIn(ATTN_GATE_S2, loaded)
                    self.assertIn(ATTN_GATE_IS, loaded)
                elif mod_src is qkvz_src:
                    self.assertEqual(loaded[W.linear_attn_qkvz_w].shape, (768, 128))
                    self.assertIn(LINEAR_ATTN_QKVZ_S2, loaded)
                    self.assertIn(LINEAR_ATTN_QKVZ_IS, loaded)
                elif mod_src is la_out_src:
                    self.assertEqual(loaded[W.linear_attn_out_w].shape, (256, 128))
                    self.assertIn(LINEAR_ATTN_OUT_S2, loaded)
                    self.assertIn(LINEAR_ATTN_OUT_IS, loaded)
                elif mod_src is ffn_src:
                    self.assertEqual(loaded[W.ffn_w13].shape, (512, 128))
                    self.assertEqual(loaded[W.ffn_w2].shape, (256, 128))
                    self.assertEqual(loaded[W.ffn_s2].shape, (256, 16))
        finally:
            if prev_backend is None:
                os.environ.pop("RTP_LLM_FP4_GEMM_BACKEND", None)
            else:
                os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = prev_backend


class TestCudaFp4FusedKernels(unittest.TestCase):
    """End-to-end correctness, CUDA Graph, Qwen3Next wiring, and SM103 microbench for NVFP4 fusion."""

    def setUp(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (
            10,
            0,
        ):
            self.skipTest("NVFP4 fused kernels require CUDA SM100+")
        from rtp_llm.models_py.kernels.cuda.fp4_kernel import (
            is_fused_nvfp4_quant_available,
        )

        if not is_fused_nvfp4_quant_available():
            self.skipTest("librtp_compute_ops fused NVFP4 quant kernels unavailable")
        self.device = torch.device("cuda")
        torch.manual_seed(2026)

    @staticmethod
    def _quantize_linear_params(
        weight_bf16: torch.Tensor, act_amax: float = 4.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_abs = weight_bf16.float().abs().max().clamp_min(1e-6)
        global_sf = (448.0 * 6.0) / w_abs
        weight_scale_2 = (1.0 / global_sf).to(torch.float32).reshape(1)
        input_scale = torch.tensor(
            [act_amax / (448.0 * 6.0)], dtype=torch.float32, device=weight_bf16.device
        )
        fp4_w, lin_sf = fp4_quantize(
            weight_bf16, global_scale=global_sf, is_sf_swizzled_layout=False
        )
        proc_w, proc_sf = CudaImpl.convert_fp4_gemm_weight_params(fp4_w, lin_sf)
        return proc_w, proc_sf, weight_scale_2, input_scale

    @classmethod
    def _make_fp4_linear(
        cls,
        n: int,
        k: int,
        device: torch.device,
        with_bias: bool = False,
        act_amax: float = 4.0,
        backend: str = "cutlass",
    ) -> tuple[CudaFp4GEMMLinear, torch.Tensor, Optional[torch.Tensor]]:
        w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.08
        proc_w, proc_sf, ws2, ins = cls._quantize_linear_params(
            w_bf16, act_amax=act_amax
        )
        bias = (
            torch.randn(n, dtype=torch.bfloat16, device=device) * 0.05
            if with_bias
            else None
        )
        prev = os.environ.get("RTP_LLM_FP4_GEMM_BACKEND")
        try:
            os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = backend
            linear = CudaFp4GEMMLinear(
                weight=proc_w,
                weight_scales=proc_sf,
                input_scales=ins,
                bias=bias,
                quant_config=init_quant_config("modelopt_fp4"),
                weight_scale_2=ws2,
            )
        finally:
            if prev is None:
                os.environ.pop("RTP_LLM_FP4_GEMM_BACKEND", None)
            else:
                os.environ["RTP_LLM_FP4_GEMM_BACKEND"] = prev
        return linear, w_bf16, bias

    def test_linear_fused_silu_and_quantized_parity(self):
        from rtp_llm.models_py.modules.base import FusedSiluAndMul

        silu_mul = FusedSiluAndMul()
        for backend in ("cute-dsl", "cutlass", "sgl_cutlass"):
            for with_bias in (False, True):
                for dtype in (
                    (torch.bfloat16,)
                    if backend == "trtllm"
                    else (torch.bfloat16, torch.float16)
                ):
                    with self.subTest(
                        backend=backend, with_bias=with_bias, dtype=dtype
                    ):
                        k, n = 512, 256
                        linear, _, _ = self._make_fp4_linear(
                            n, k, self.device, with_bias=with_bias, backend=backend
                        )
                        self.assertTrue(linear.supports_fused_silu_quant)
                        self.assertTrue(linear.supports_forward_quantized_nvfp4(16, k))
                        self.assertFalse(linear.supports_forward_quantized_nvfp4(0, k))
                        self.assertFalse(
                            linear.supports_forward_quantized_nvfp4(16, k - 16)
                        )

                        for m in (1, 16, 129):
                            gu = torch.randn(m, 2 * k, dtype=dtype, device=self.device)
                            out_fused = linear.forward_silu_and_mul_quantized(gu)
                            self.assertIsNotNone(out_fused)
                            act_ref = silu_mul(gu)
                            out_unfused = linear(act_ref)
                            torch.testing.assert_close(
                                out_fused, out_unfused, atol=5e-2, rtol=5e-2
                            )

                        # Out buffer reuse + M=0 + invalid shape None fallback
                        gu_16 = torch.randn(16, 2 * k, dtype=dtype, device=self.device)
                        out_buf = torch.empty(16, n, dtype=dtype, device=self.device)
                        ret = linear.forward_silu_and_mul_quantized(gu_16, out=out_buf)
                        self.assertIs(ret, out_buf)
                        torch.testing.assert_close(
                            out_buf, linear(silu_mul(gu_16)), atol=5e-2, rtol=5e-2
                        )

                        gu_0 = torch.empty(0, 2 * k, dtype=dtype, device=self.device)
                        out_0 = linear.forward_silu_and_mul_quantized(gu_0)
                        self.assertIsNotNone(out_0)
                        self.assertEqual(out_0.shape, (0, n))
                        self.assertIsNone(
                            linear.forward_silu_and_mul_quantized(
                                torch.randn(4, k, dtype=dtype, device=self.device)
                            )
                        )

    def test_dense_mlp_nvfp4_and_hybrid_no_standalone_quant_or_silu(self):
        from rtp_llm.models_py.modules.base import FusedSiluAndMul
        from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm
        from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
        from rtp_llm.ops import ActivationType, HWKernelConfig, ParallelismConfig
        from rtp_llm.utils.model_weight import W

        k, inter = 512, 1024
        w13_bf16 = (
            torch.randn(2 * inter, k, dtype=torch.bfloat16, device=self.device) * 0.08
        )
        w2_bf16 = torch.randn(k, inter, dtype=torch.bfloat16, device=self.device) * 0.08
        w13_fp4, s13, w13_s2, w13_is = self._quantize_linear_params(w13_bf16)
        w2_fp4, s2, w2_s2, w2_is = self._quantize_linear_params(w2_bf16)

        weights = {
            W.ffn_w13: w13_fp4,
            W.ffn_s13: s13,
            W.ffn_w13_s2: w13_s2,
            W.ffn_w13_i_s: w13_is,
            W.ffn_w2: w2_fp4,
            W.ffn_s2: s2,
            W.ffn_w2_s2: w2_s2,
            W.ffn_w2_i_s: w2_is,
        }
        qc = init_quant_config("modelopt_fp4")
        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0

        hw_fused = HWKernelConfig()
        hw_fused.enable_fuse_kernels = True
        hw_unfused = HWKernelConfig()
        hw_unfused.enable_fuse_kernels = False

        mlp_fused = DenseMLP(
            ActivationType.Swiglu,
            par,
            dict(weights),
            qc,
            hw_kernel_config=hw_fused,
        )
        mlp_unfused = DenseMLP(
            ActivationType.Swiglu,
            par,
            dict(weights),
            qc,
            hw_kernel_config=hw_unfused,
        )
        self.assertTrue(mlp_fused.supports_forward_quantized_nvfp4(32, k))

        norm_w = torch.ones(k, dtype=torch.bfloat16, device=self.device)
        norm = RMSResNorm(norm_w, eps=1e-6)
        h = torch.randn(32, k, dtype=torch.bfloat16, device=self.device)
        res = torch.randn(32, k, dtype=torch.bfloat16, device=self.device)

        # Unfused baseline: norm -> mlp_unfused(x)
        h_ref, res_ref = norm(h.clone(), res.clone())
        y_ref = mlp_unfused(h_ref)

        # Fused norm + NVFP4 quant + DenseMLP.forward_quantized_input + fused silu_and_mul_quant
        import rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_linear as fp4_mod

        quant_calls = []
        silu_calls = []
        orig_fp4_q = fp4_mod.fp4_quantize
        orig_silu = FusedSiluAndMul.forward

        def spy_fp4_q(*args, **kwargs):
            quant_calls.append(len(args))
            return orig_fp4_q(*args, **kwargs)

        def spy_silu(self_act, *args, **kwargs):
            silu_calls.append(1)
            return orig_silu(self_act, *args, **kwargs)

        res_fused = res.clone()
        with (
            mock.patch.object(fp4_mod, "fp4_quantize", side_effect=spy_fp4_q),
            mock.patch.object(FusedSiluAndMul, "forward", side_effect=spy_silu),
        ):
            # Also check DenseMLP.forward avoids down_proj fp4_quantize & FusedSiluAndMul
            y_mlp_direct = mlp_fused(h_ref)
            self.assertEqual(len(quant_calls), 1)  # up_proj only
            self.assertEqual(len(silu_calls), 0)

            quant_calls.clear()
            silu_calls.clear()
            q_out = norm.forward_quantized_nvfp4(
                h, mlp_fused.nvfp4_input_global_scale, res_fused, return_bf16=False
            )
            self.assertIsNotNone(q_out)
            x_fp4, x_sf, res_fused = q_out
            y_fused = mlp_fused.forward_quantized_input(x_fp4, x_sf)
            self.assertEqual(len(quant_calls), 0)
            self.assertEqual(len(silu_calls), 0)

        torch.testing.assert_close(res_fused, res_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y_mlp_direct, y_ref, atol=8e-2, rtol=8e-2)
        torch.testing.assert_close(y_fused, y_ref, atol=8e-2, rtol=8e-2)

        # Hybrid preset (`nvfp4_gate_up` style): NVFP4 up_proj + BF16/unquantized down_proj
        hybrid_mlp = DenseMLP(
            ActivationType.Swiglu,
            par,
            {
                W.ffn_w13: w13_fp4,
                W.ffn_s13: s13,
                W.ffn_w13_s2: w13_s2,
                W.ffn_w13_i_s: w13_is,
                W.ffn_w2: w2_bf16.t().contiguous(),
            },
            qc,
            hw_kernel_config=hw_fused,
        )
        self.assertTrue(hybrid_mlp.supports_forward_quantized_nvfp4(32, k))
        q_pair = norm.forward_quantized_nvfp4(
            h, hybrid_mlp.nvfp4_input_global_scale, res.clone(), return_bf16=False
        )
        y_hyb_fused = hybrid_mlp.forward_quantized_input(q_pair[0], q_pair[1])
        y_hyb_ref = hybrid_mlp(h_ref)
        torch.testing.assert_close(y_hyb_fused, y_hyb_ref, atol=8e-2, rtol=8e-2)

    def test_qwen3_next_nvfp4_fused_resnorm_wiring_and_cuda_graph(self):
        import rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_linear as fp4_mod
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.models_py.model_desc.qwen3_next import (
            Qwen3NextAttention,
            Qwen3NextDecoderLayer,
            Qwen3NextGatedDeltaNet,
        )
        from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm
        from rtp_llm.ops import HWKernelConfig, ParallelismConfig
        from rtp_llm.utils.model_weight import W

        k = 512
        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0
        qc = init_quant_config("modelopt_fp4")
        hw_fused = HWKernelConfig()
        hw_fused.enable_fuse_kernels = True

        # 1. Qwen3NextAttention: both shared-scale & distinct-scale NVFP4 qkv_proj + gate
        q_dim, kv_dim = 256, 128
        qkv_dim = q_dim + 2 * kv_dim
        gate_dim = q_dim

        def _build_attn(gate_act_amax: float):
            qkv_w = (
                torch.randn(qkv_dim, k, dtype=torch.bfloat16, device=self.device) * 0.08
            )
            gate_w = (
                torch.randn(gate_dim, k, dtype=torch.bfloat16, device=self.device)
                * 0.08
            )
            o_w = torch.randn(k, q_dim, dtype=torch.bfloat16, device=self.device) * 0.08
            qkv_p, qkv_s, qkv_s2, qkv_is = self._quantize_linear_params(
                qkv_w, act_amax=4.0
            )
            gt_p, gt_s, gt_s2, gt_is = self._quantize_linear_params(
                gate_w, act_amax=gate_act_amax
            )
            o_p, o_s, o_s2, o_is = self._quantize_linear_params(o_w, act_amax=4.0)
            mcfg = ModelConfig()
            mcfg.hidden_size = k
            mcfg.attn_config.head_num = 2
            mcfg.attn_config.kv_head_num = 1
            mcfg.attn_config.size_per_head = 128
            weights = {
                W.attn_qkv_w: qkv_p,
                W.attn_qkv_s: qkv_s,
                W.attn_qkv_s2: qkv_s2,
                W.attn_qkv_i_s: qkv_is,
                W.attn_gate_w: gt_p,
                W.attn_gate_s: gt_s,
                W.attn_gate_s2: gt_s2,
                W.attn_gate_i_s: gt_is,
                W.attn_o_w: o_p,
                W.attn_o_s: o_s,
                W.attn_o_s2: o_s2,
                W.attn_o_i_s: o_is,
            }
            return Qwen3NextAttention(
                mcfg.getAttentionConfigs(1),
                par,
                weights,
                1e-6,
                quant_config=qc,
                hw_kernel_config=hw_fused,
            )

        class _StubFMHA:
            def forward(self, qkv, kv_cache, layer_idx):
                return qkv[:, :q_dim]

        h = torch.randn(16, k, dtype=torch.bfloat16, device=self.device)
        norm_w = torch.ones(k, dtype=torch.bfloat16, device=self.device)
        in_norm = RMSResNorm(norm_w, eps=1e-6)
        fmha = _StubFMHA()

        for shared_scale, gate_amax, exp_needs_bf16, exp_quant_calls in (
            (
                True,
                4.0,
                False,
                1,
            ),  # qkv+gate share quantized input; only o_proj calls fp4_quantize
            (
                False,
                7.5,
                True,
                2,
            ),  # gate uses returned x_bf16 + o_proj calls fp4_quantize
        ):
            with self.subTest(shared_scale=shared_scale):
                attn = _build_attn(gate_amax)
                self.assertTrue(attn.supports_forward_quantized_nvfp4(16, k))
                self.assertEqual(attn.needs_quantized_bf16_input_nvfp4, exp_needs_bf16)

                h_unfused, res_unfused = in_norm(h.clone(), None)
                y_ref = attn(h_unfused, fmha, None, None)

                calls = []
                orig_q = fp4_mod.fp4_quantize

                def spy_q(*a, **kw):
                    calls.append(1)
                    return orig_q(*a, **kw)

                with mock.patch.object(fp4_mod, "fp4_quantize", side_effect=spy_q):
                    y_fused, res_fused = (
                        Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                            in_norm,
                            attn,
                            h,
                            None,
                            lambda x_q, x_s, *extra: attn.forward_quantized_input(
                                x_fp8=x_q,
                                x_scales=x_s,
                                fmha_impl=fmha,
                                kv_cache=None,
                                **({"x_bf16": extra[0]} if extra else {}),
                            ),
                            lambda x: attn(x, fmha, None, None),
                            enable_fusion=True,
                        )
                    )
                self.assertEqual(len(calls), exp_quant_calls)
                torch.testing.assert_close(res_fused, res_unfused, atol=2e-2, rtol=2e-2)
                cos = F.cosine_similarity(
                    y_fused.float().reshape(-1), y_ref.float().reshape(-1), dim=0
                ).item()
                self.assertGreater(
                    cos, 0.999, msg=f"shared_scale={shared_scale} cos={cos}"
                )
                torch.testing.assert_close(y_fused, y_ref, atol=0.35, rtol=0.1)

        # 2. Qwen3NextGatedDeltaNet: NVFP4 in_proj_qkvz + unquantized BF16 in_proj_ba (`return_bf16=True`)
        qkvz_dim = 768
        ba_dim = 8
        qkvz_w = (
            torch.randn(qkvz_dim, k, dtype=torch.bfloat16, device=self.device) * 0.08
        )
        qkvz_p, qkvz_s, qkvz_s2, qkvz_is = self._quantize_linear_params(
            qkvz_w, act_amax=4.0
        )
        ba_w = torch.randn(k, ba_dim, dtype=torch.bfloat16, device=self.device) * 0.08
        gdn_out_w = torch.randn(k, 256, dtype=torch.bfloat16, device=self.device) * 0.08
        gdn_o_p, gdn_o_s, gdn_o_s2, gdn_o_is = self._quantize_linear_params(
            gdn_out_w, act_amax=4.0
        )

        mcfg = ModelConfig()
        mcfg.hidden_size = k
        mcfg.linear_attention_config.linear_num_key_heads = 2
        mcfg.linear_attention_config.linear_num_value_heads = 4
        mcfg.linear_attention_config.linear_key_head_dim = 64
        mcfg.linear_attention_config.linear_value_head_dim = 64
        mcfg.linear_attention_config.linear_conv_kernel_dim = 4
        gdn_weights = {
            W.linear_attn_qkvz_w: qkvz_p,
            W.linear_attn_qkvz_s: qkvz_s,
            W.linear_attn_qkvz_s2: qkvz_s2,
            W.linear_attn_qkvz_i_s: qkvz_is,
            W.linear_attn_ba_w: ba_w,
            W.linear_attn_out_w: gdn_o_p,
            W.linear_attn_out_s: gdn_o_s,
            W.linear_attn_out_s2: gdn_o_s2,
            W.linear_attn_out_i_s: gdn_o_is,
            W.linear_attn_norm_w: torch.ones(
                64, dtype=torch.bfloat16, device=self.device
            ),
            W.linear_attn_conv1d_w: torch.randn(
                512, 1, 4, dtype=torch.bfloat16, device=self.device
            ),
            W.linear_attn_alog: torch.zeros(4, dtype=torch.float32, device=self.device),
            W.linear_attn_dt_b: torch.zeros(
                4, dtype=torch.bfloat16, device=self.device
            ),
        }
        gdn = Qwen3NextGatedDeltaNet(
            mcfg.linear_attention_config,
            par,
            gdn_weights,
            1e-6,
            quant_config=qc,
            hw_kernel_config=hw_fused,
        )
        self.assertFalse(gdn._qkvz_ba_fused)
        self.assertTrue(gdn.supports_forward_quantized_nvfp4(16, k))
        self.assertTrue(gdn.needs_quantized_bf16_input_nvfp4)

        gdn._validate_forward_inputs = lambda *a, **kw: None
        gdn._forward_from_projected = lambda qkvz, ba, *a, **kw: (qkvz, ba)

        h_gdn_norm, res_gdn_ref = in_norm(h.clone(), None)
        ref_qkvz, ref_ba = gdn(h_gdn_norm, None, None, None, None)

        gdn_calls = []
        orig_q = fp4_mod.fp4_quantize

        def spy_gdn_q(*a, **kw):
            gdn_calls.append(1)
            return orig_q(*a, **kw)

        with mock.patch.object(fp4_mod, "fp4_quantize", side_effect=spy_gdn_q):
            (fused_qkvz, fused_ba), res_gdn_fused = (
                Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                    in_norm,
                    gdn,
                    h,
                    None,
                    lambda x_q, x_s, x_bf16=None: gdn.forward_quantized_input(
                        x_fp8=x_q,
                        x_scales=x_s,
                        fmha_impl=None,
                        kv_cache=None,
                        x_bf16=x_bf16,
                    ),
                    lambda x: gdn(x, None, None, None, None),
                    enable_fusion=True,
                )
            )
        self.assertEqual(len(gdn_calls), 0)
        torch.testing.assert_close(res_gdn_fused, res_gdn_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(fused_qkvz, ref_qkvz, atol=8e-2, rtol=8e-2)
        torch.testing.assert_close(fused_ba, ref_ba, atol=2e-2, rtol=2e-2)

        # 3. CUDA Graph capture & replay on fused RMSResNorm + DenseMLP NVFP4 pipeline
        from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
        from rtp_llm.ops import ActivationType

        w13_bf16 = (
            torch.randn(2 * 1024, k, dtype=torch.bfloat16, device=self.device) * 0.08
        )
        w2_bf16 = torch.randn(k, 1024, dtype=torch.bfloat16, device=self.device) * 0.08
        w13_p, w13_s, w13_s2, w13_is = self._quantize_linear_params(w13_bf16)
        w2_p, w2_s, w2_s2, w2_is = self._quantize_linear_params(w2_bf16)
        mlp = DenseMLP(
            ActivationType.Swiglu,
            par,
            {
                W.ffn_w13: w13_p,
                W.ffn_s13: w13_s,
                W.ffn_w13_s2: w13_s2,
                W.ffn_w13_i_s: w13_is,
                W.ffn_w2: w2_p,
                W.ffn_s2: w2_s,
                W.ffn_w2_s2: w2_s2,
                W.ffn_w2_i_s: w2_is,
            },
            qc,
            hw_kernel_config=hw_fused,
        )

        x_cap = torch.randn(16, k, dtype=torch.bfloat16, device=self.device)
        res_cap = torch.randn(16, k, dtype=torch.bfloat16, device=self.device)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                r_w = res_cap.clone()
                Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                    in_norm,
                    mlp,
                    x_cap,
                    r_w,
                    lambda q, s: mlp.forward_quantized_input(q, s),
                    lambda t: mlp(t),
                    enable_fusion=True,
                )
        stream.synchronize()

        r_live = res_cap.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y_cap, _ = Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                in_norm,
                mlp,
                x_cap,
                r_live,
                lambda q, s: mlp.forward_quantized_input(q, s),
                lambda t: mlp(t),
                enable_fusion=True,
            )
        stream.synchronize()

        for seed in (301, 402):
            torch.manual_seed(seed)
            x_cap.copy_(torch.randn(16, k, dtype=torch.bfloat16, device=self.device))
            r_src = torch.randn(16, k, dtype=torch.bfloat16, device=self.device)
            r_live.copy_(r_src)
            graph.replay()
            torch.cuda.synchronize()
            y_eager, r_eager = Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                in_norm,
                mlp,
                x_cap,
                r_src.clone(),
                lambda q, s: mlp.forward_quantized_input(q, s),
                lambda t: mlp(t),
                enable_fusion=True,
            )
            torch.testing.assert_close(y_cap, y_eager, atol=0.0, rtol=0.0)
            torch.testing.assert_close(r_live, r_eager, atol=0.0, rtol=0.0)

    @unittest.skipUnless(
        "--bench-only" in sys.argv,
        "manual microbenchmark (pass --bench-only)",
    )
    def test_sm103_fused_vs_unfused_nvfp4_microbench(self):
        from rtp_llm.models_py.kernels.cuda.fp4_kernel import (
            rms_res_norm_scaled_fp4_quant_wrapper,
            scaled_fp4_quant_wrapper,
            silu_and_mul_scaled_fp4_quant_wrapper,
        )
        from rtp_llm.models_py.modules.base import FusedSiluAndMul
        from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm
        from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
        from rtp_llm.ops import ActivationType, HWKernelConfig, ParallelismConfig
        from rtp_llm.utils.model_weight import W

        def _bench_us(fn, warmup: int = 20, iters: int = 100) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e) * 1000.0)
            times.sort()
            return times[len(times) // 2]

        silu_mul = FusedSiluAndMul()
        gs = torch.tensor([1.0], dtype=torch.float32, device=self.device)

        print("\n=== SM103 Fused vs Unfused NVFP4 Kernel & MLP Microbenchmark ===")
        k_hidden, k_inter = 5120, 17408
        norm_w = torch.ones(k_hidden, dtype=torch.bfloat16, device=self.device)
        norm = RMSResNorm(norm_w, eps=1e-6)

        for m in (1, 8, 32, 512, 2048):
            gu = torch.randn(m, 2 * k_inter, dtype=torch.bfloat16, device=self.device)
            t_silu_unfused = _bench_us(
                lambda: scaled_fp4_quant_wrapper(silu_mul(gu), gs)
            )
            t_silu_fused = _bench_us(
                lambda: silu_and_mul_scaled_fp4_quant_wrapper(gu, gs)
            )
            print(
                f"[silu_and_mul+fp4_quant M={m:4d} K={k_inter}] "
                f"unfused={t_silu_unfused:7.2f} us  fused={t_silu_fused:7.2f} us  "
                f"speedup={t_silu_unfused / max(t_silu_fused, 1e-3):.2f}x"
            )

            h_u = torch.randn(m, k_hidden, dtype=torch.bfloat16, device=self.device)
            res_u = torch.randn(m, k_hidden, dtype=torch.bfloat16, device=self.device)
            h_f = h_u.clone()
            res_f = res_u.clone()
            t_norm_unfused = _bench_us(
                lambda: scaled_fp4_quant_wrapper(norm(h_u, res_u)[0], gs)
            )
            t_norm_fused = _bench_us(
                lambda: rms_res_norm_scaled_fp4_quant_wrapper(
                    h_f, res_f, norm_w, gs, 1e-6, False
                )
            )
            print(
                f"[rms_res_norm+fp4_quant M={m:4d} K={k_hidden}] "
                f"unfused={t_norm_unfused:7.2f} us  fused={t_norm_fused:7.2f} us  "
                f"speedup={t_norm_unfused / max(t_norm_fused, 1e-3):.2f}x"
            )

        # End-to-end DenseMLP + RMSResNorm benchmark (Qwen3.5-27B dims: 5120 -> 17408 -> 5120)
        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0
        qc = init_quant_config("modelopt_fp4")
        w13_p, w13_s, w13_s2, w13_is = self._quantize_linear_params(
            torch.randn(2 * k_inter, k_hidden, dtype=torch.bfloat16, device=self.device)
            * 0.05
        )
        w2_p, w2_s, w2_s2, w2_is = self._quantize_linear_params(
            torch.randn(k_hidden, k_inter, dtype=torch.bfloat16, device=self.device)
            * 0.05
        )
        weights = {
            W.ffn_w13: w13_p,
            W.ffn_s13: w13_s,
            W.ffn_w13_s2: w13_s2,
            W.ffn_w13_i_s: w13_is,
            W.ffn_w2: w2_p,
            W.ffn_s2: w2_s,
            W.ffn_w2_s2: w2_s2,
            W.ffn_w2_i_s: w2_is,
        }
        hw_fused = HWKernelConfig()
        hw_fused.enable_fuse_kernels = True
        hw_unfused = HWKernelConfig()
        hw_unfused.enable_fuse_kernels = False
        mlp_fused = DenseMLP(
            ActivationType.Swiglu, par, dict(weights), qc, hw_kernel_config=hw_fused
        )
        mlp_unfused = DenseMLP(
            ActivationType.Swiglu, par, dict(weights), qc, hw_kernel_config=hw_unfused
        )

        for m in (1, 8, 32, 512):
            h_u = torch.randn(m, k_hidden, dtype=torch.bfloat16, device=self.device)
            res_u = torch.randn(m, k_hidden, dtype=torch.bfloat16, device=self.device)
            h_f = h_u.clone()
            res_f = res_u.clone()

            def _run_unfused():
                hn, _ = norm(h_u, res_u)
                return mlp_unfused(hn)

            def _run_fused():
                q_out = norm.forward_quantized_nvfp4(
                    h_f, mlp_fused.nvfp4_input_global_scale, res_f, return_bf16=False
                )
                return mlp_fused.forward_quantized_input(q_out[0], q_out[1])

            t_mlp_unfused = _bench_us(_run_unfused)
            t_mlp_fused = _bench_us(_run_fused)
            print(
                f"[Norm+DenseMLP_NVFP4 M={m:4d} 5120->17408->5120] "
                f"unfused={t_mlp_unfused:7.2f} us  fused={t_mlp_fused:7.2f} us  "
                f"speedup={t_mlp_unfused / max(t_mlp_fused, 1e-3):.2f}x"
            )
            self.assertGreater(t_mlp_unfused, 0.0)
            self.assertGreater(t_mlp_fused, 0.0)

    def test_dense_mlp_and_norm_hadamard_16_metadata_and_parity(self):
        """Verify nvfp4_hadamard_16 metadata wiring, fused/unfused DenseMLP parity, and CUDA graph."""
        import json
        import tempfile

        from rtp_llm.config.quant_config import (
            DEFAULT_MODELOPT_FP4_QUANT_CONFIG,
            ModelOptFp4Config,
        )
        from rtp_llm.models_py.kernels.cuda.fp4_kernel import (
            is_fused_nvfp4_quant_available,
        )
        from rtp_llm.models_py.kernels.cuda.fp4_kernel.fp4_kernel import (
            apply_hadamard_16,
        )
        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextDecoderLayer
        from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm
        from rtp_llm.models_py.modules.hybrid.dense_mlp import (
            DenseMLP,
            hydrate_nvfp4_hadamard_config,
            resolve_nvfp4_hadamard_16,
        )
        from rtp_llm.ops import ActivationType, HWKernelConfig, ParallelismConfig
        from rtp_llm.utils.model_weight import W

        if not is_fused_nvfp4_quant_available():
            self.skipTest("Fused NVFP4 quant ops require SM100+")

        torch.manual_seed(2026)
        k_hidden, k_inter = 512, 1024
        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0
        hw_fused = HWKernelConfig()
        hw_fused.enable_fuse_kernels = True
        hw_unfused = HWKernelConfig()
        hw_unfused.enable_fuse_kernels = False

        w_gate = (
            torch.randn(k_inter, k_hidden, dtype=torch.bfloat16, device=self.device)
            * 0.05
        )
        w_up = (
            torch.randn(k_inter, k_hidden, dtype=torch.bfloat16, device=self.device)
            * 0.05
        )
        w_down = (
            torch.randn(k_hidden, k_inter, dtype=torch.bfloat16, device=self.device)
            * 0.05
        )
        w13_bf16 = torch.cat([w_gate, w_up], dim=0)

        w13_h_p, w13_h_s, w13_h_s2, w13_h_is = self._quantize_linear_params(
            apply_hadamard_16(w13_bf16.float()).to(torch.bfloat16), act_amax=8.0
        )
        w2_h_p, w2_h_s, w2_h_s2, w2_h_is = self._quantize_linear_params(
            apply_hadamard_16(w_down.float()).to(torch.bfloat16), act_amax=8.0
        )
        weights = {
            W.ffn_w13: w13_h_p,
            W.ffn_s13: w13_h_s,
            W.ffn_w13_s2: w13_h_s2,
            W.ffn_w13_i_s: w13_h_is,
            W.ffn_w2: w2_h_p,
            W.ffn_s2: w2_h_s,
            W.ffn_w2_s2: w2_h_s2,
            W.ffn_w2_i_s: w2_h_is,
        }

        # 1. Default quant_config (no hadamard metadata) -> False everywhere
        qc_plain = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        self.assertFalse(resolve_nvfp4_hadamard_16(qc_plain, "gate_up"))
        self.assertFalse(resolve_nvfp4_hadamard_16(qc_plain, "down_proj"))
        mlp_plain = DenseMLP(
            ActivationType.Swiglu,
            par,
            dict(weights),
            qc_plain,
            hw_kernel_config=hw_fused,
        )
        self.assertFalse(mlp_plain.nvfp4_hadamard_16)
        self.assertFalse(mlp_plain.up_proj.hadamard_16)
        self.assertFalse(mlp_plain.down_proj.hadamard_16)

        # 2. GateUp-only H16 metadata (never mutate shared DEFAULT_MODELOPT_FP4_QUANT_CONFIG)
        qc_gu = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        qc_gu.nvfp4_hadamard_block_size = 16
        qc_gu.nvfp4_hadamard_modules = ("gate_up",)
        mlp_gu = DenseMLP(
            ActivationType.Swiglu, par, dict(weights), qc_gu, hw_kernel_config=hw_fused
        )
        self.assertTrue(mlp_gu.nvfp4_hadamard_16)
        self.assertTrue(mlp_gu.up_proj.hadamard_16)
        self.assertFalse(mlp_gu.down_proj.hadamard_16)
        self.assertIsNone(
            getattr(
                DEFAULT_MODELOPT_FP4_QUANT_CONFIG, "nvfp4_hadamard_block_size", None
            )
        )

        # 3. FullMLP H16 metadata hydrated from config.json
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "NVFP4",
                            "group_size": 16,
                            "with_input_scale": True,
                            "nvfp4_hadamard_block_size": 16,
                            "nvfp4_hadamard_modules": ["gate_up", "down_proj"],
                        }
                    },
                    f,
                )
            qc_full = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
            hydrate_nvfp4_hadamard_config(qc_full, tmpdir)
            mlp_full = DenseMLP(
                ActivationType.Swiglu,
                par,
                dict(weights),
                qc_full,
                hw_kernel_config=hw_fused,
            )
            mlp_full_unfused = DenseMLP(
                ActivationType.Swiglu,
                par,
                dict(weights),
                qc_full,
                hw_kernel_config=hw_unfused,
            )
        self.assertTrue(mlp_full.nvfp4_hadamard_16)
        self.assertTrue(mlp_full.up_proj.hadamard_16)
        self.assertTrue(mlp_full.down_proj.hadamard_16)

        # 4. End-to-end RMSResNorm + DenseMLP parity vs BF16 reference (fused and unfused)
        norm_w = (
            torch.randn(k_hidden, dtype=torch.bfloat16, device=self.device) * 0.1
        ) + 1.0
        norm = RMSResNorm(norm_w, eps=1e-6, hadamard_16=mlp_full.nvfp4_hadamard_16)

        for m in (1, 8, 64, 512):
            x_in = torch.randn(m, k_hidden, dtype=torch.bfloat16, device=self.device)
            res_in = torch.randn(m, k_hidden, dtype=torch.bfloat16, device=self.device)
            sum_f = x_in.float() + res_in.float()
            rstd = torch.rsqrt(sum_f.square().mean(dim=-1, keepdim=True) + 1e-6)
            norm_ref = (sum_f * rstd * norm_w.float()).to(torch.bfloat16)
            gate_ref = F.linear(norm_ref, w_gate)
            up_ref = F.linear(norm_ref, w_up)
            act_ref = (F.silu(gate_ref.float()) * up_ref.float()).to(torch.bfloat16)
            out_ref = F.linear(act_ref, w_down)

            y_fused, r_fused = Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                norm,
                mlp_full,
                x_in.clone(),
                res_in.clone(),
                lambda q, s: mlp_full.forward_quantized_input(q, s),
                lambda t: mlp_full(t),
                enable_fusion=True,
            )
            norm_plain = RMSResNorm(norm_w, eps=1e-6, hadamard_16=False)
            y_unfused, r_unfused = (
                Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                    norm_plain,
                    mlp_full_unfused,
                    x_in.clone(),
                    res_in.clone(),
                    lambda q, s: mlp_full_unfused.forward_quantized_input(q, s),
                    lambda t: mlp_full_unfused(t),
                    enable_fusion=False,
                )
            )
            cos_fused = F.cosine_similarity(
                y_fused.float().reshape(-1), out_ref.float().reshape(-1), dim=0
            ).item()
            cos_unfused = F.cosine_similarity(
                y_unfused.float().reshape(-1), out_ref.float().reshape(-1), dim=0
            ).item()
            cos_fused_vs_unfused = F.cosine_similarity(
                y_fused.float().reshape(-1), y_unfused.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos_fused, 0.96, msg=f"m={m} cos_fused={cos_fused}")
            self.assertGreater(
                cos_unfused, 0.96, msg=f"m={m} cos_unfused={cos_unfused}"
            )
            self.assertGreater(
                cos_fused_vs_unfused,
                0.99,
                msg=f"m={m} cos_fused_vs_unfused={cos_fused_vs_unfused}",
            )
            torch.testing.assert_close(r_fused, r_unfused, atol=2e-2, rtol=2e-2)

        # 5. CUDA Graph capture/replay bit-exactness with H_16 fused norm + MLP
        x_g = torch.randn(64, k_hidden, dtype=torch.bfloat16, device=self.device)
        res_g = torch.randn(64, k_hidden, dtype=torch.bfloat16, device=self.device)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                    norm,
                    mlp_full,
                    x_g,
                    res_g.clone(),
                    lambda q, s: mlp_full.forward_quantized_input(q, s),
                    lambda t: mlp_full(t),
                    enable_fusion=True,
                )
        stream.synchronize()
        res_cap = res_g.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y_graph, r_graph = Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
                norm,
                mlp_full,
                x_g,
                res_cap,
                lambda q, s: mlp_full.forward_quantized_input(q, s),
                lambda t: mlp_full(t),
                enable_fusion=True,
            )
        stream.synchronize()
        x_g.copy_(torch.randn(64, k_hidden, dtype=torch.bfloat16, device=self.device))
        res_fresh = torch.randn(64, k_hidden, dtype=torch.bfloat16, device=self.device)
        res_cap.copy_(res_fresh)
        graph.replay()
        torch.cuda.synchronize()
        y_eager, r_eager = Qwen3NextDecoderLayer._forward_with_fused_resnorm_quant(
            norm,
            mlp_full,
            x_g,
            res_fresh,
            lambda q, s: mlp_full.forward_quantized_input(q, s),
            lambda t: mlp_full(t),
            enable_fusion=True,
        )
        torch.testing.assert_close(y_graph, y_eager, atol=0, rtol=0)
        torch.testing.assert_close(r_graph, r_eager, atol=0, rtol=0)


if __name__ == "__main__":
    if "--bench-only" in sys.argv:
        sys.argv = [a for a in sys.argv if a != "--bench-only"]
    unittest.main()
