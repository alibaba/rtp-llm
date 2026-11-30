import logging
import os
import shutil
import unittest
from unittest import mock

import torch

from rtp_llm.config.quant_config import init_quant_config
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    requant_weight_ue8m0,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.factory.linear import LinearFactory
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear import (
    CudaFp8FlashinferLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_lmhead_splitk import (
    is_sm90_lmhead_splitk_available,
    is_winning_lmhead_splitk_m,
    select_sm90_tail_split_config,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_smallm_splitk import (
    is_sm90_smallm_splitk_available,
    select_sm90_smallm_plan,
    should_prefer_deepgemm_over_flashinfer,
    should_use_smallm_flashinfer_out,
)
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.test.utils.bench_util import bench
from rtp_llm.test.utils.numeric_util import calc_diff, per_block_cast_to_fp8


class CudaFp8LinearTestBase:

    linear_cls = None
    cache_owner_cls = CudaFp8DeepGEMMLinear

    def setUp(self):
        """Setup test environment"""
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            self.skipTest("FP8 tests require CUDA")
        logging.getLogger(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear"
        ).setLevel(logging.WARNING)

        # Generate random weights and scales
        self.K = 12288
        self.N = 6144
        self.scale_K = (self.K + 127) // 128
        self.scale_N = (self.N + 127) // 128
        self.test_batch_sizes = [
            1,
            7,
            15,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            257,
            2049,
            2305,
            2561,
            2817,
            3073,
            3329,
            3585,
            3841,
            126543,
            126765,
            127899,
            127999,
        ]
        weight_fp32 = (
            torch.randn(
                self.K,
                self.N,
                dtype=torch.float32,
                device=self.device,
            )
            * 0.1
        )
        self.weight = weight_fp32.to(torch.float8_e4m3fn)
        self.weight_scales = (
            torch.rand(
                self.scale_K,
                self.scale_N,
                dtype=torch.float32,
                device=self.device,
            )
            * 0.01
            + 0.001
        )
        self.bias = torch.randn(self.N, dtype=torch.bfloat16, device=self.device)

    def get_linear_cls(self):
        if self.linear_cls is None:
            raise NotImplementedError("linear_cls must be set by subclasses")
        return self.linear_cls

    def get_cache_owner_cls(self):
        return self.cache_owner_cls

    def _apply_ue8m0_requant(self, weight_kn: torch.Tensor, scale_kn: torch.Tensor):
        """Apply requant_weight_ue8m0 in (N, K) orientation if is_deep_gemm_e8m0_used().

        weight_kn: (K, N) fp8 tensor (as stored by _postprocess / passed to __init__)
        scale_kn: (scale_K, scale_N) float32 scale
        Returns (weight_kn, scale) where scale is int32 if UE8M0 was applied.
        """
        if not is_deep_gemm_e8m0_used():
            return weight_kn, scale_kn
        K, N = weight_kn.shape
        scale_K, scale_N = scale_kn.shape
        # Requant expects (N, K) weight and (scale_N, scale_K) scale
        weight_nk = weight_kn.reshape(N, K)
        scale_nk = scale_kn.reshape(scale_N, scale_K)
        w_tmp, new_scale = requant_weight_ue8m0(weight_nk, scale_nk)
        return w_tmp, new_scale

    def _create_cuda_fp8_linear(
        self, with_bias: bool = False, with_bias_2d: bool = False
    ):
        """Helper method to create the configured FP8 Linear instance"""
        if with_bias_2d:
            bias = self.bias.unsqueeze(0)
        else:
            bias = self.bias
        weight, weight_scales = self._apply_ue8m0_requant(
            self.weight, self.weight_scales
        )

        return self.get_linear_cls()(
            weight=weight,
            weight_scales=weight_scales,
            input_scales=None,
            bias=bias if (with_bias or with_bias_2d) else None,
            quant_config=init_quant_config("FP8_PER_BLOCK"),
        )

    def test_dependency_availability(self):
        """Test dependency availability check - should fail if dependencies are missing"""
        # Test that we can at least import the module
        self.assertIsNotNone(self.get_linear_cls())

    def test_can_handle_availability(self):
        """Test can handle availability"""
        # Test that can handle is not None
        self.assertIsNotNone(self.get_linear_cls().can_handle)

    def test_module_creation(self):
        """Test FP8 linear module creation"""
        # Test with bias 2D
        cuda_fp8_linear_with_bias_2d = self._create_cuda_fp8_linear(with_bias_2d=True)
        self.assertEqual(cuda_fp8_linear_with_bias_2d.K, self.K)
        self.assertEqual(cuda_fp8_linear_with_bias_2d.N, self.N)
        self.assertIsNotNone(cuda_fp8_linear_with_bias_2d.weight)
        self.assertEqual(cuda_fp8_linear_with_bias_2d.weight.shape, (self.N, self.K))
        self.assertIsNotNone(cuda_fp8_linear_with_bias_2d.weight_scales)
        if is_deep_gemm_e8m0_used():
            self.assertEqual(
                cuda_fp8_linear_with_bias_2d.weight_scales.shape,
                (self.scale_N * 128, self.scale_K // 4),
            )
        else:
            self.assertEqual(
                cuda_fp8_linear_with_bias_2d.weight_scales.shape,
                (self.scale_N, self.scale_K),
            )
        self.assertIsNotNone(cuda_fp8_linear_with_bias_2d.bias)
        self.assertEqual(cuda_fp8_linear_with_bias_2d.bias.dim(), 2)
        # Test with bias 1D
        cuda_fp8_linear_with_bias_1d = self._create_cuda_fp8_linear(
            with_bias=True, with_bias_2d=False
        )
        self.assertEqual(cuda_fp8_linear_with_bias_1d.K, self.K)
        self.assertEqual(cuda_fp8_linear_with_bias_1d.N, self.N)
        self.assertIsNotNone(cuda_fp8_linear_with_bias_1d.weight)
        self.assertEqual(cuda_fp8_linear_with_bias_1d.weight.shape, (self.N, self.K))
        self.assertIsNotNone(cuda_fp8_linear_with_bias_1d.weight_scales)
        if is_deep_gemm_e8m0_used():
            self.assertEqual(
                cuda_fp8_linear_with_bias_1d.weight_scales.shape,
                (self.scale_N * 128, self.scale_K // 4),
            )
        else:
            self.assertEqual(
                cuda_fp8_linear_with_bias_1d.weight_scales.shape,
                (self.scale_N, self.scale_K),
            )
        self.assertIsNotNone(cuda_fp8_linear_with_bias_1d.bias)
        self.assertEqual(cuda_fp8_linear_with_bias_1d.bias.dim(), 1)
        # Test without bias
        cuda_fp8_linear_without_bias = self._create_cuda_fp8_linear(with_bias=False)
        self.assertEqual(cuda_fp8_linear_without_bias.K, self.K)
        self.assertEqual(cuda_fp8_linear_without_bias.N, self.N)
        self.assertIsNotNone(cuda_fp8_linear_without_bias.weight)
        self.assertEqual(cuda_fp8_linear_without_bias.weight.shape, (self.N, self.K))
        self.assertIsNotNone(cuda_fp8_linear_without_bias.weight_scales)
        if is_deep_gemm_e8m0_used():
            self.assertEqual(
                cuda_fp8_linear_without_bias.weight_scales.shape,
                (self.scale_N * 128, self.scale_K // 4),
            )
        else:
            self.assertEqual(
                cuda_fp8_linear_without_bias.weight_scales.shape,
                (self.scale_N, self.scale_K),
            )
        self.assertIsNone(cuda_fp8_linear_without_bias.bias)

    def test_weight_validation(self):
        """Test weight validation"""
        # Validate weight dimension not equal to 2
        weight = torch.randn(
            (self.K, self.N, 1), dtype=torch.float32, device=self.device
        ).to(torch.float8_e4m3fn)
        if is_deep_gemm_e8m0_used():
            self.weight_scales = self.weight_scales.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(weight, self.weight_scales)
        self.assertIn(
            f"Weight and weight scale must be 2D tensors, but ", str(context.exception)
        )
        self.assertIn(
            f"got weight dim: {weight.dim()} and weight scale dim: {self.weight_scales.dim()}",
            str(context.exception),
        )
        weight = torch.randn((self.K), dtype=torch.float32, device=self.device).to(
            torch.float8_e4m3fn
        )
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(weight, self.weight_scales)
        self.assertIn(
            f"Weight and weight scale must be 2D tensors, but ", str(context.exception)
        )
        self.assertIn(
            f"got weight dim: {weight.dim()} and weight scale dim: {self.weight_scales.dim()}",
            str(context.exception),
        )
        # Validate weight shape not equal to (N, K)
        weight = torch.randn(
            (self.K, self.N + 1), dtype=torch.float32, device=self.device
        ).to(torch.float8_e4m3fn)
        if is_deep_gemm_e8m0_used():
            weight = weight.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(weight, self.weight_scales)
        self.assertIn(f"Weight scale dimension mismatch! ", str(context.exception))
        self.assertIn(
            f"N: {self.N + 1}, scale_N: {self.scale_N}, K: {self.K}, scale_K: {self.scale_K}",
            str(context.exception),
        )
        weight = torch.randn(
            (self.K + 1, self.N), dtype=torch.float32, device=self.device
        ).to(torch.float8_e4m3fn)
        if is_deep_gemm_e8m0_used():
            weight = weight.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(weight, self.weight_scales)
        self.assertIn(f"Weight scale dimension mismatch! ", str(context.exception))
        self.assertIn(
            f"N: {self.N}, scale_N: {self.scale_N}, K: {self.K + 1}, scale_K: {self.scale_K}",
            str(context.exception),
        )
        # Validate weight dtype not equal to float8_e4m3fn
        weight = torch.randn((self.K, self.N), dtype=torch.float32, device=self.device)
        if is_deep_gemm_e8m0_used():
            weight = weight.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(weight, self.weight_scales)
        self.assertIn(
            f"Weight dtype must be float8_e4m3fn, got ", str(context.exception)
        )
        self.assertIn(f"got {weight.dtype}", str(context.exception))

    def test_weight_scales_validation(self):
        """Test weight scale validation"""
        # Validate weight scale dimension not equal to 2
        weight_scales = torch.randn(
            (self.scale_K, self.scale_N, 1), dtype=torch.float32, device=self.device
        )
        if is_deep_gemm_e8m0_used():
            self.weight = self.weight.reshape(self.N, self.K)
            weight_scales = weight_scales.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, weight_scales)
        self.assertIn(
            f"Weight and weight scale must be 2D tensors, but ", str(context.exception)
        )
        self.assertIn(
            f"got weight dim: {self.weight.dim()} and weight scale dim: {weight_scales.dim()}",
            str(context.exception),
        )
        weight_scales = torch.randn(
            (self.scale_K), dtype=torch.float32, device=self.device
        )
        if is_deep_gemm_e8m0_used():
            weight_scales = weight_scales.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, weight_scales)
        self.assertIn(
            f"Weight and weight scale must be 2D tensors, but ", str(context.exception)
        )
        self.assertIn(
            f"got weight dim: {self.weight.dim()} and weight scale dim: {weight_scales.dim()}",
            str(context.exception),
        )
        # Validate weight scale shape not equal to (scale_N, scale_K)
        weight_scales = torch.randn(
            (self.scale_K, self.scale_N + 1), dtype=torch.float32, device=self.device
        )
        if is_deep_gemm_e8m0_used():
            weight_scales = weight_scales.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, weight_scales)
        self.assertIn(f"Weight scale dimension mismatch! ", str(context.exception))
        self.assertIn(
            f"N: {self.N}, scale_N: {self.scale_N + 1}, K: {self.K}, scale_K: {self.scale_K}",
            str(context.exception),
        )
        weight_scales = torch.randn(
            (self.scale_K + 1, self.scale_N), dtype=torch.float32, device=self.device
        )
        if is_deep_gemm_e8m0_used():
            weight_scales = weight_scales.T
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, weight_scales)
        self.assertIn(f"Weight scale dimension mismatch! ", str(context.exception))
        self.assertIn(
            f"N: {self.N}, scale_N: {self.scale_N}, K: {self.K}, scale_K: {self.scale_K + 1}",
            str(context.exception),
        )
        weight = torch.randn((7168, 2112), dtype=torch.float32, device=self.device).to(
            torch.float8_e4m3fn
        )
        weight_scales = torch.randn((56, 17), dtype=torch.float32, device=self.device)
        weight, weight_scales = self._apply_ue8m0_requant(weight, weight_scales)
        cuda_fp8_linear = self.get_linear_cls()(weight, weight_scales)
        input_tensor = torch.randn(
            32,
            7168,
            dtype=torch.bfloat16,
            device=self.device,
        )
        output = cuda_fp8_linear(input_tensor)
        self.assertEqual(output.shape, (32, 2112))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.device.type, "cuda")
        # Validate weight scale dtype not equal to float32
        weight_scales = torch.randn(
            (self.scale_K, self.scale_N), dtype=torch.float16, device=self.device
        )
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, weight_scales)
        self.assertIn(
            f"Weight scale dtype must be float32 or int32, ", str(context.exception)
        )
        self.assertIn(f"got {weight_scales.dtype}", str(context.exception))

    def test_bias_validation(self):
        """Test bias validation"""
        # Validate bias dimension not equal to 1 or 2
        bias = torch.randn((1, self.N, 1), dtype=torch.bfloat16, device=self.device)
        self.weight, self.weight_scales = self._apply_ue8m0_requant(
            self.weight, self.weight_scales
        )
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, self.weight_scales, bias=bias)
        self.assertIn(f"Bias dimension must be 1 or 2, ", str(context.exception))
        self.assertIn(f"got {bias.dim()}", str(context.exception))
        # Validate bias last dimension not equal to N
        bias = torch.randn((1, self.N + 1), dtype=torch.bfloat16, device=self.device)
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, self.weight_scales, bias=bias)
        self.assertIn(f"Bias last dimension must be {self.N}, ", str(context.exception))
        self.assertIn(f"got {bias.shape[-1]}", str(context.exception))
        # Validate the last dimension of bias not equal to N
        bias = torch.randn((self.N - 1,), dtype=torch.bfloat16, device=self.device)
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, self.weight_scales, bias=bias)
        self.assertIn(f"Bias last dimension must be {self.N}, ", str(context.exception))
        self.assertIn(f"got {bias.shape[-1]}", str(context.exception))
        # Validate first dimension of 2D bias not equal to 1
        bias = torch.randn((2, self.N), dtype=torch.bfloat16, device=self.device)
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, self.weight_scales, bias=bias)
        self.assertIn(f"Bias first dimension must be 1, ", str(context.exception))
        self.assertIn(f"got {bias.shape[0]}", str(context.exception))
        # Validate bias dtype not equal to float32
        bias = torch.randn((1, self.N), dtype=torch.float32, device=self.device)
        with self.assertRaises(ValueError) as context:
            self.get_linear_cls()(self.weight, self.weight_scales, bias=bias)
        self.assertIn(f"Bias dtype must be bfloat16, ", str(context.exception))
        self.assertIn("got torch.float32", str(context.exception))

    def test_input_validation(self):
        """Test input validation"""
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)
        # Test with 1D tensor (should raise ValueError)
        input_tensor = torch.randn(self.K, dtype=torch.bfloat16, device=self.device)
        with self.assertRaises(ValueError) as context:
            cuda_fp8_linear(input_tensor)
        self.assertIn(f"Input tensor dimension must be 2", str(context.exception))
        self.assertIn(f"got {input_tensor.dim()}D tensor", str(context.exception))
        # Test with 3D tensor (should raise ValueError)
        input_tensor = torch.randn(
            32, self.K, 2, dtype=torch.bfloat16, device=self.device
        )
        with self.assertRaises(ValueError) as context:
            cuda_fp8_linear(input_tensor)
        self.assertIn(f"Input tensor dimension must be 2", str(context.exception))
        self.assertIn(f"got {input_tensor.dim()}D tensor", str(context.exception))
        # Test with input tensor inner dimension not expected to be K (should raise ValueError)
        input_tensor = torch.randn(
            32, self.K + 1, dtype=torch.bfloat16, device=self.device
        )
        with self.assertRaises(ValueError) as context:
            cuda_fp8_linear(input_tensor)
        self.assertIn(
            f"Input tensor inner dimension expected to be {self.K}",
            str(context.exception),
        )
        self.assertIn(f"got {input_tensor.shape[1]}", str(context.exception))
        # Test with bfloat16 input (should work)
        input_bf16 = torch.randn(32, self.K, dtype=torch.bfloat16, device=self.device)
        output = cuda_fp8_linear(input_bf16)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.shape, (32, self.N))
        # Test with float32 input (should raise ValueError)
        input_fp32 = torch.randn(32, self.K, dtype=torch.float32, device=self.device)
        with self.assertRaises(ValueError) as context:
            cuda_fp8_linear(input_fp32)
        self.assertIn(f"Input tensor dtype must be bfloat16", str(context.exception))
        self.assertIn("torch.float32", str(context.exception))
        # Test with float16 input (should raise ValueError)
        input_fp16 = torch.randn(32, self.K, dtype=torch.float16, device=self.device)
        with self.assertRaises(ValueError) as context:
            cuda_fp8_linear(input_fp16)
        self.assertIn(f"Input tensor dtype must be bfloat16", str(context.exception))
        self.assertIn("torch.float16", str(context.exception))
        # Test with int32 input (should raise ValueError)
        input_int32 = torch.randint(
            0, 10, (32, self.K), dtype=torch.int32, device=self.device
        )
        with self.assertRaises(ValueError) as context:
            cuda_fp8_linear(input_int32)
        self.assertIn(f"Input tensor dtype must be bfloat16", str(context.exception))
        self.assertIn("torch.int32", str(context.exception))

    def test_output_dimension(self):
        """Test output dimension"""
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)
        for test_batch_size in self.test_batch_sizes:
            with self.subTest(batch_size=test_batch_size):
                input_tensor = torch.randn(
                    test_batch_size,
                    self.K,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output = cuda_fp8_linear(input_tensor)
                expected_shape = (test_batch_size, self.N)
                self.assertEqual(output.shape, expected_shape)

    def test_output_dtype(self):
        """Test output dtype"""
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)
        for test_batch_size in self.test_batch_sizes:
            with self.subTest(batch_size=test_batch_size):
                input_tensor = torch.randn(
                    test_batch_size,
                    self.K,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output = cuda_fp8_linear(input_tensor)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.device.type, "cuda")

    def test_output_correctness(self):
        """Test output correctness"""
        # Generate random weights and scale
        weight_bf16 = torch.randn(
            (self.N, self.K),
            dtype=torch.bfloat16,
            device=self.device,
        )
        weight_fp8, weight_scales = per_block_cast_to_fp8(weight_bf16, use_ue8m0=False)
        if is_deep_gemm_e8m0_used():
            weight_fp8, weight_scales = requant_weight_ue8m0(weight_fp8, weight_scales)
        else:
            weight_fp8 = weight_fp8.reshape(self.K, self.N)
            weight_scales = weight_scales.reshape(self.scale_K, self.scale_N)

        if not is_deep_gemm_e8m0_used():
            weight_fp8 = weight_fp8.reshape(self.K, self.N)
            weight_scales = weight_scales.reshape(self.scale_K, self.scale_N)
        # Initialize FP8 linear layer
        cuda_fp8_linear = self.get_linear_cls()(weight_fp8, weight_scales)
        # Test some batch sizes
        for test_batch_size in self.test_batch_sizes:
            with self.subTest(batch_size=test_batch_size):
                input_tensor = torch.randn(
                    test_batch_size,
                    self.K,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output = cuda_fp8_linear(input_tensor)
                ref_output = (input_tensor.float() @ weight_bf16.float().t()).to(
                    torch.bfloat16
                )
                diff = calc_diff(output, ref_output)
                self.assertLess(diff, 0.0011)
                self.assertEqual(output.shape, (test_batch_size, self.N))
                self.assertEqual(output.shape, ref_output.shape)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.dtype, ref_output.dtype)
                self.assertEqual(output.device.type, "cuda")
                self.assertEqual(output.device, ref_output.device)
                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_output_reproducibility(self):
        """Test output reproducibility"""
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)
        for test_batch_size in self.test_batch_sizes:
            with self.subTest(batch_size=test_batch_size):
                input_tensor = torch.randn(
                    test_batch_size,
                    self.K,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output1 = cuda_fp8_linear(input_tensor)
                output2 = cuda_fp8_linear(input_tensor)
                self.assertEqual(output1.shape, output2.shape)
                self.assertEqual(output1.dtype, output2.dtype)
                self.assertEqual(output1.device, output2.device)
                diff = calc_diff(output1, output2)
                self.assertLess(diff, 1e-5)

    def test_bias_handling(self):
        """Test bias handling"""
        # Generate random weights and scale
        weight_bf16 = torch.randn(
            (self.N, self.K), dtype=torch.bfloat16, device=self.device
        )
        weight_fp8, weight_scales = per_block_cast_to_fp8(weight_bf16, use_ue8m0=False)
        if is_deep_gemm_e8m0_used():
            weight_fp8, weight_scales = requant_weight_ue8m0(weight_fp8, weight_scales)
        else:
            weight_fp8 = weight_fp8.reshape(self.K, self.N)
            weight_scales = weight_scales.reshape(self.scale_K, self.scale_N)
        bias_bf16 = torch.randn((self.N,), dtype=torch.bfloat16, device=self.device)
        # Initialize FP8 linear layer
        cuda_fp8_linear = self.get_linear_cls()(
            weight_fp8, weight_scales, bias=bias_bf16
        )
        # Test some batch sizes
        for test_batch_size in self.test_batch_sizes:
            with self.subTest(batch_size=test_batch_size):
                input_tensor = torch.randn(
                    test_batch_size,
                    self.K,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                output = cuda_fp8_linear(input_tensor)
                ref_output = (
                    input_tensor.float() @ weight_bf16.float().t() + bias_bf16.float()
                ).to(torch.bfloat16)
                diff = calc_diff(output, ref_output)
                self.assertLess(diff, 0.0011)
                self.assertEqual(output.shape, (test_batch_size, self.N))
                self.assertEqual(output.shape, ref_output.shape)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.dtype, ref_output.dtype)
                self.assertEqual(output.device.type, "cuda")
                self.assertEqual(output.device, ref_output.device)
                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_fp8_input_with_cached_scales(self):
        """Test FP8 input with cached scales (cache hit)"""
        if not is_deep_gemm_e8m0_used():
            self.skipTest("UE8M0 is required for FP8 input tests")

        # Create linear layer
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)

        # Cache scales with max_len=256
        max_len = 256
        cuda_fp8_linear.maybe_cache_quant_scale(max_len)

        # Verify cache was created
        self.assertIsNotNone(cuda_fp8_linear.cached_scales)
        self.assertEqual(cuda_fp8_linear.cached_scales_max_len, max_len)

        # Test with FP8 input where M <= max_len (cache hit)
        test_batch_sizes = [1, 7, 32, 64, 128, 256]
        for batch_size in test_batch_sizes:
            with self.subTest(batch_size=batch_size):
                # Create bf16 input and quantize to fp8
                input_bf16 = torch.randn(
                    batch_size, self.K, dtype=torch.bfloat16, device=self.device
                )
                input_fp8, _ = sgl_per_token_group_quant_fp8(
                    input_bf16,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )

                # Run forward with FP8 input
                output = cuda_fp8_linear(input_fp8)

                # Verify output shape and dtype
                self.assertEqual(output.shape, (batch_size, self.N))
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_fp8_input_without_cached_scales(self):
        """Test FP8 input without cached scales (cache miss - no cache created)"""
        if not is_deep_gemm_e8m0_used():
            self.skipTest("UE8M0 is required for FP8 input tests")

        # Create linear layer without caching scales
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)

        # Verify no cache exists (attribute doesn't exist or is None)
        has_cache = (
            hasattr(cuda_fp8_linear, "cached_scales")
            and cuda_fp8_linear.cached_scales is not None
        )
        self.assertFalse(has_cache)

        # Test with FP8 input (should use fallback path)
        test_batch_sizes = [1, 32, 128]
        for batch_size in test_batch_sizes:
            with self.subTest(batch_size=batch_size):
                input_bf16 = torch.randn(
                    batch_size, self.K, dtype=torch.bfloat16, device=self.device
                )
                input_fp8, _ = sgl_per_token_group_quant_fp8(
                    input_bf16,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )

                # Run forward with FP8 input
                output = cuda_fp8_linear(input_fp8)

                # Verify output shape and dtype
                self.assertEqual(output.shape, (batch_size, self.N))
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_fp8_input_cache_miss_m_exceeds_max_len(self):
        """Test FP8 input when M > cached max_len (cache miss)"""
        if not is_deep_gemm_e8m0_used():
            self.skipTest("UE8M0 is required for FP8 input tests")

        # Create linear layer
        cuda_fp8_linear = self._create_cuda_fp8_linear(with_bias=False)

        # Cache scales with small max_len
        small_max_len = 64
        cuda_fp8_linear.maybe_cache_quant_scale(small_max_len)

        # Verify cache was created
        self.assertIsNotNone(cuda_fp8_linear.cached_scales)
        self.assertEqual(cuda_fp8_linear.cached_scales_max_len, small_max_len)

        # Test with FP8 input where M > max_len (cache miss, should use fallback)
        large_batch_sizes = [128, 256, 512]
        for batch_size in large_batch_sizes:
            with self.subTest(batch_size=batch_size):
                input_bf16 = torch.randn(
                    batch_size, self.K, dtype=torch.bfloat16, device=self.device
                )
                input_fp8, _ = sgl_per_token_group_quant_fp8(
                    input_bf16,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )

                # Run forward with FP8 input (M > max_len, should fallback)
                output = cuda_fp8_linear(input_fp8)

                # Verify output shape and dtype
                self.assertEqual(output.shape, (batch_size, self.N))
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertFalse(torch.isnan(output).any())
                self.assertFalse(torch.isinf(output).any())

    def test_global_scale_cache_sharing(self):
        """Test that global scale cache is shared across Linear instances"""
        if not is_deep_gemm_e8m0_used():
            self.skipTest("UE8M0 is required for cache sharing tests")

        # Clear global cache first
        self.get_cache_owner_cls()._global_scale_cache.clear()

        # Create two linear layers with same K dimension
        linear1 = self._create_cuda_fp8_linear(with_bias=False)
        linear2 = self._create_cuda_fp8_linear(with_bias=False)

        max_len = 128

        # Cache scales on first linear
        linear1.maybe_cache_quant_scale(max_len)

        # Cache scales on second linear (should reuse same cache)
        linear2.maybe_cache_quant_scale(max_len)

        # Verify both linears share the same cached tensor
        self.assertIs(linear1.cached_scales, linear2.cached_scales)
        self.assertEqual(len(self.get_cache_owner_cls()._global_scale_cache), 1)

    def test_fp8_input_reproducibility(self):
        """Test FP8 input produces reproducible results"""
        if not is_deep_gemm_e8m0_used():
            self.skipTest("UE8M0 is required for FP8 input reproducibility tests")

        # Generate random weights and scale
        weight_bf16 = torch.randn(
            (self.N, self.K), dtype=torch.bfloat16, device=self.device
        )
        weight_fp8, weight_scales = per_block_cast_to_fp8(weight_bf16, use_ue8m0=False)
        if is_deep_gemm_e8m0_used():
            weight_fp8, weight_scales = requant_weight_ue8m0(weight_fp8, weight_scales)
        else:
            weight_fp8 = weight_fp8.reshape(self.K, self.N)
            weight_scales = weight_scales.reshape(self.scale_K, self.scale_N)

        # Create linear layer and cache scales
        cuda_fp8_linear = self.get_linear_cls()(weight_fp8, weight_scales)
        cuda_fp8_linear.maybe_cache_quant_scale(256)

        # Test with different batch sizes
        test_batch_sizes = [1, 32, 64, 128]
        for batch_size in test_batch_sizes:
            with self.subTest(batch_size=batch_size):
                # Create input
                input_bf16 = torch.randn(
                    batch_size, self.K, dtype=torch.bfloat16, device=self.device
                )

                # Get FP8 input
                input_fp8, _ = sgl_per_token_group_quant_fp8(
                    input_bf16,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )

                # Run forward twice with same FP8 input
                fp8_output1 = cuda_fp8_linear(input_fp8)
                fp8_output2 = cuda_fp8_linear(input_fp8)

                # Verify outputs are reproducible
                self.assertEqual(fp8_output1.shape, fp8_output2.shape)
                self.assertEqual(fp8_output1.dtype, fp8_output2.dtype)
                diff = calc_diff(fp8_output1, fp8_output2)
                self.assertLess(diff, 1e-5)  # Should be exactly the same
                self.assertFalse(torch.isnan(fp8_output1).any())
                self.assertFalse(torch.isinf(fp8_output1).any())

    @unittest.skip("Skip profiling tests")
    def test_profile_cuda_fp8_deepgemm_linear(self):
        """Profile CUDA FP8 DeepGEMM linear"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            raise RuntimeError(
                "CUDA FP8 DeepGEMM linear tests require CUDA, but CUDA is not available"
            )
        # Generate random weights and scales
        K, N = 12288, 6144
        batch_sizes = (
            [1, 8, 16, 32, 48, 64, 80, 96, 112, 128]
            + [256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960]
            + [2049, 2305, 2561, 2817, 3073, 3329, 3585, 3841]
        )
        weight_fp32 = (
            torch.randn(
                K,
                N,
                dtype=torch.float32,
                device=device,
            )
            * 0.1
        )
        weight = weight_fp32.to(torch.float8_e4m3fn)
        weight_scales = (
            torch.rand(
                (K + 127) // 128,
                (N + 127) // 128,
                dtype=torch.float32,
                device=device,
            )
            * 0.01
            + 0.001
        )
        # Create FP8 per block linear layer
        cuda_fp8_linear = self.get_linear_cls()(weight, weight_scales)
        # Create trace file directory if not exists
        if os.path.exists("./trace_files"):
            shutil.rmtree("./trace_files")
        os.makedirs("./trace_files", exist_ok=True)
        # Generate random input tensor
        for batch_size in batch_sizes:
            input_tensor = torch.randn(
                batch_size, K, dtype=torch.bfloat16, device=device
            )
            t_mean_new, t_min_new, t_max_new = bench(
                lambda: cuda_fp8_linear(input_tensor),
                num_warmups=20,
                num_tests=30,
                suppress_kineto_output=True,
                barrier_comm_profiling=False,
                trace_path=f"./trace_files/cuda_fp8_deepgemm_linear_{batch_size}.json",
            )
            print(f"Batch size {batch_size}: t_mean_new={t_mean_new:.6f}s")


class CudaFp8GEMMLinearTestBase(CudaFp8LinearTestBase):

    linear_cls = CudaFp8GEMMLinear
    cache_owner_cls = CudaFp8DeepGEMMLinear


class CudaFp8GEMMLinearTest(CudaFp8GEMMLinearTestBase, unittest.TestCase):
    pass


class CudaFp8GEMMDispatchTest(CudaFp8LinearTestBase, unittest.TestCase):

    linear_cls = CudaFp8GEMMLinear
    cache_owner_cls = CudaFp8DeepGEMMLinear

    def _make_small_weight_bundle(self):
        weight = self.weight[:128, :128].contiguous()
        weight_scales = self.weight_scales[:1, :1].contiguous()
        bias = self.bias[:128].contiguous()
        return weight, weight_scales, bias

    def _make_small_precision_weight_bundle(self):
        small_k = 128
        small_n = 128
        weight_bf16 = (
            torch.randn((small_n, small_k), dtype=torch.bfloat16, device=self.device)
            * 0.1
        )
        weight_fp8, weight_scales = per_block_cast_to_fp8(weight_bf16, use_ue8m0=False)
        weight_fp8 = weight_fp8.reshape(small_k, small_n).contiguous()
        weight_scales = weight_scales.reshape(1, 1).contiguous()
        return weight_bf16, weight_fp8, weight_scales

    def test_flashinfer_can_handle_only_sm90(self):
        quant_config = init_quant_config("FP8_PER_BLOCK")
        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear.is_sm90",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear._has_flashinfer_sm90_fp8_gemm",
            return_value=True,
        ):
            self.assertTrue(
                CudaFp8FlashinferLinear.can_handle(
                    quant_config, self.weight, self.weight_scales
                )
            )
            weight, weight_scales = self._apply_ue8m0_requant(
                self.weight, self.weight_scales
            )
            self.assertTrue(
                CudaFp8FlashinferLinear.can_handle(quant_config, weight, weight_scales)
            )
        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear.is_sm90",
            return_value=False,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_flashinfer_linear._has_flashinfer_sm90_fp8_gemm",
            return_value=True,
        ):
            self.assertFalse(
                CudaFp8FlashinferLinear.can_handle(
                    quant_config, self.weight, self.weight_scales
                )
            )

    def test_small_m_uses_flashinfer_path(self):
        weight, weight_scales, _ = self._make_small_weight_bundle()
        expected = torch.full((31, 128), 3.0, dtype=torch.bfloat16, device=self.device)

        class FakeFlashinferLinear(torch.nn.Module):
            def __init__(self, output):
                super().__init__()
                self.forward = mock.Mock(return_value=output)

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8GEMMLinear._create_flashinfer_backend",
            return_value=FakeFlashinferLinear(expected),
        ):
            linear = CudaFp8GEMMLinear(weight, weight_scales)

        linear._deepgemm_linear.forward = mock.Mock(
            side_effect=AssertionError("small-M path should not call DeepGEMM")
        )
        input_tensor = torch.randn(31, 128, dtype=torch.bfloat16, device=self.device)
        output = linear(input_tensor)
        linear._deepgemm_linear.forward.assert_not_called()
        linear._flashinfer_linear.forward.assert_called_once_with(input_tensor)
        self.assertTrue(torch.equal(output, expected))

    def test_large_m_uses_deepgemm_path(self):
        weight, weight_scales, _ = self._make_small_weight_bundle()

        class FakeFlashinferLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.forward = mock.Mock(
                    side_effect=AssertionError(
                        "M >= threshold should not call flashinfer"
                    )
                )

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8GEMMLinear._create_flashinfer_backend",
            return_value=FakeFlashinferLinear(),
        ):
            linear = CudaFp8GEMMLinear(weight, weight_scales)

        large_m = linear._flashinfer_m_threshold
        expected = torch.full(
            (large_m, 128), 5.0, dtype=torch.bfloat16, device=self.device
        )
        linear._deepgemm_linear.forward = mock.Mock(return_value=expected)
        input_tensor = torch.randn(
            large_m, 128, dtype=torch.bfloat16, device=self.device
        )
        output = linear(input_tensor)
        linear._deepgemm_linear.forward.assert_called_once_with(input_tensor)
        linear._flashinfer_linear.forward.assert_not_called()
        self.assertTrue(torch.equal(output, expected))

    def test_small_m_precision_uses_flashinfer_impl(self):
        weight_bf16, weight_fp8, weight_scales = (
            self._make_small_precision_weight_bundle()
        )
        quant_config = init_quant_config("FP8_PER_BLOCK")
        self.assertTrue(
            CudaFp8FlashinferLinear.can_handle(quant_config, weight_fp8, weight_scales)
        )

        wrapper = CudaFp8GEMMLinear(
            weight=weight_fp8,
            weight_scales=weight_scales,
            quant_config=quant_config,
        )
        flashinfer_linear = CudaFp8FlashinferLinear(
            weight=weight_fp8,
            weight_scales=weight_scales,
            quant_config=quant_config,
        )

        self.assertIsNotNone(wrapper._flashinfer_linear)
        wrapper._flashinfer_linear.forward = mock.Mock(
            wraps=wrapper._flashinfer_linear.forward
        )
        wrapper._deepgemm_linear.forward = mock.Mock(
            wraps=wrapper._deepgemm_linear.forward
        )

        input_tensor = torch.randn(31, 128, dtype=torch.bfloat16, device=self.device)
        wrapper_output = wrapper(input_tensor)
        flashinfer_output = flashinfer_linear(input_tensor)
        ref_output = (input_tensor.float() @ weight_bf16.float().t()).to(torch.bfloat16)

        wrapper._flashinfer_linear.forward.assert_called_once_with(input_tensor)
        wrapper._deepgemm_linear.forward.assert_not_called()
        self.assertLess(calc_diff(wrapper_output, ref_output), 0.0011)
        self.assertLess(calc_diff(wrapper_output, flashinfer_output), 1e-6)

    def test_large_m_precision_uses_deepgemm_impl(self):
        weight_bf16, weight_fp8, weight_scales = (
            self._make_small_precision_weight_bundle()
        )
        quant_config = init_quant_config("FP8_PER_BLOCK")

        wrapper = CudaFp8GEMMLinear(
            weight=weight_fp8,
            weight_scales=weight_scales,
            quant_config=quant_config,
        )
        deepgemm_linear = CudaFp8DeepGEMMLinear(
            weight=weight_fp8,
            weight_scales=weight_scales,
            quant_config=quant_config,
        )

        self.assertIsNotNone(wrapper._flashinfer_linear)
        wrapper._flashinfer_linear.forward = mock.Mock(
            wraps=wrapper._flashinfer_linear.forward
        )
        wrapper._deepgemm_linear.forward = mock.Mock(
            wraps=wrapper._deepgemm_linear.forward
        )

        large_m = wrapper._flashinfer_m_threshold
        input_tensor = torch.randn(
            large_m, 128, dtype=torch.bfloat16, device=self.device
        )
        wrapper_output = wrapper(input_tensor)
        deepgemm_output = deepgemm_linear(input_tensor)
        ref_output = (input_tensor.float() @ weight_bf16.float().t()).to(torch.bfloat16)

        wrapper._deepgemm_linear.forward.assert_called_once_with(input_tensor)
        wrapper._flashinfer_linear.forward.assert_not_called()
        self.assertLess(calc_diff(wrapper_output, ref_output), 0.0011)
        self.assertLess(calc_diff(wrapper_output, deepgemm_output), 1e-6)

    def test_sm90_m_threshold_tiers(self):
        weight, weight_scales, _ = self._make_small_weight_bundle()

        def _make_threshold_for_n(out_features: int) -> int:
            fake_deepgemm = mock.MagicMock(
                weight=weight,
                weight_scales=weight_scales,
                bias=None,
                K=128,
                N=out_features,
                scale_ue8m0=False,
                cached_scales=None,
                cached_scales_max_len=0,
            )
            with mock.patch(
                "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear",
                return_value=fake_deepgemm,
            ), mock.patch.object(
                CudaFp8GEMMLinear, "_create_flashinfer_backend", return_value=None
            ):
                return CudaFp8GEMMLinear(weight, weight_scales)._flashinfer_m_threshold

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90",
            return_value=True,
        ):
            self.assertEqual(_make_threshold_for_n(4096), 129)
            self.assertEqual(_make_threshold_for_n(8192), 65)
            self.assertEqual(_make_threshold_for_n(32768), 32)
            self.assertEqual(_make_threshold_for_n(62080), 32)

            # Verify M=25..31 route to FlashInfer and M=32 routes to DeepGEMM at LM head N=62080.
            fake_deepgemm = mock.MagicMock(
                weight=weight,
                weight_scales=weight_scales,
                bias=None,
                K=128,
                N=62080,
                scale_ue8m0=False,
                cached_scales=None,
                cached_scales_max_len=0,
            )
            with mock.patch(
                "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear",
                return_value=fake_deepgemm,
            ), mock.patch.object(
                CudaFp8GEMMLinear,
                "_create_flashinfer_backend",
                return_value=mock.MagicMock(),
            ):
                lm_head_linear = CudaFp8GEMMLinear(weight, weight_scales)
            self.assertEqual(lm_head_linear._flashinfer_m_threshold, 32)
            for m in (24, 25, 31):
                x_bf16 = torch.empty((m, 128), dtype=torch.bfloat16)
                x_fp8 = torch.empty((m, 128), dtype=torch.float8_e4m3fn)
                s_fp32 = torch.empty((m, 1), dtype=torch.float32)
                self.assertTrue(lm_head_linear._should_use_flashinfer(x_bf16))
                self.assertTrue(
                    lm_head_linear._can_use_flashinfer_quantized(
                        x_fp8, s_fp32, None
                    )
                )
            for m in (32, 33):
                x_bf16 = torch.empty((m, 128), dtype=torch.bfloat16)
                x_fp8 = torch.empty((m, 128), dtype=torch.float8_e4m3fn)
                s_fp32 = torch.empty((m, 1), dtype=torch.float32)
                self.assertFalse(lm_head_linear._should_use_flashinfer(x_bf16))
                self.assertFalse(
                    lm_head_linear._can_use_flashinfer_quantized(
                        x_fp8, s_fp32, None
                    )
                )

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90",
            return_value=False,
        ):
            self.assertEqual(
                _make_threshold_for_n(32768),
                CudaFp8GEMMLinear.FLASHINFER_M_THRESHOLD,
            )

    def test_factory_prefers_fp8_gemm_wrapper(self):
        quant_config = init_quant_config("FP8_PER_BLOCK")
        weight, weight_scales, _ = self._make_small_weight_bundle()
        linear = LinearFactory.create_linear(
            weight=weight,
            bias=None,
            weight_scales=weight_scales,
            quant_config=quant_config,
        )
        self.assertIsInstance(linear, CudaFp8GEMMLinear)
        self.assertIsInstance(linear._deepgemm_linear, CudaFp8DeepGEMMLinear)
        if CudaFp8FlashinferLinear.can_handle(quant_config, weight, weight_scales):
            self.assertIsInstance(linear._flashinfer_linear, CudaFp8FlashinferLinear)
        else:
            self.assertIsNone(linear._flashinfer_linear)


class CudaFp8SM90LmHeadSplitKTest(unittest.TestCase):
    """Tests for opt-in SM90 tall-N LM head tail-split FP8 GEMM."""

    LM_N = 62080
    LM_K = 5120

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.can_run_lmhead_cuda = bool(
            cls.device == "cuda"
            and is_sm90()
            and not is_deep_gemm_e8m0_used()
            and is_sm90_lmhead_splitk_available()
        )
        if cls.can_run_lmhead_cuda:
            torch.manual_seed(42)
            torch.cuda.manual_seed(42)
            cls.weight_bf16 = (
                torch.randn(
                    (cls.LM_N, cls.LM_K), dtype=torch.bfloat16, device=cls.device
                )
                * 0.05
            )
            weight_fp8, weight_scales = per_block_cast_to_fp8(
                cls.weight_bf16, use_ue8m0=False
            )
            cls.weight_deq = (
                (
                    weight_fp8.float().view(cls.LM_N // 128, 128, cls.LM_K // 128, 128)
                    * weight_scales[:, None, :, None]
                )
                .view(cls.LM_N, cls.LM_K)
                .to(torch.bfloat16)
            )
            cls.weight_kn = weight_fp8.reshape(cls.LM_K, cls.LM_N).contiguous()
            cls.scales_kn = weight_scales.reshape(
                cls.LM_K // 128, cls.LM_N // 128
            ).contiguous()
            cls.bias_1d = (
                torch.randn((cls.LM_N,), dtype=torch.bfloat16, device=cls.device) * 0.5
            )
            cls.bias_2d = cls.bias_1d.unsqueeze(0).contiguous()

    def test_tail_split_geometry_and_m_ranges(self):
        cfg = select_sm90_tail_split_config(62080, 5120, 78)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.main_blocks, 468)
        self.assertEqual(cfg.tail_blocks, 17)
        self.assertEqual(cfg.tail_split, 4)
        self.assertEqual(cfg.k_per_split, 10)
        self.assertEqual(cfg.tail_cols, 17 * 128)
        self.assertEqual(cfg.col_offset, 468 * 128)

        # Non-tall-N or incompatible SM count returns None.
        self.assertIsNone(select_sm90_tail_split_config(6144, 12288, 78))
        self.assertIsNone(select_sm90_tail_split_config(62080, 5120, 132))
        self.assertIsNone(select_sm90_tail_split_config(62080, 5120, 0))

        for m in (1, 8, 31, 32, 48, 56, 65, 72, 96, 120, 129, 160, 232, 240):
            self.assertTrue(is_winning_lmhead_splitk_m(m), f"expected winning M={m}")
        for m in (0, 57, 64, 121, 128, 241, 256):
            self.assertFalse(is_winning_lmhead_splitk_m(m), f"expected fallback M={m}")

    def test_opt_in_dispatch_guard_and_routing(self):
        if self.device != "cuda":
            self.skipTest("CUDA is required for dispatch guard test")
        w_dummy = torch.empty(
            (self.LM_K, self.LM_N), dtype=torch.float8_e4m3fn, device=self.device
        )
        ws_dummy = torch.empty(
            (self.LM_K // 128, self.LM_N // 128),
            dtype=torch.float32,
            device=self.device,
        )
        fake_deepgemm = mock.MagicMock(
            weight=w_dummy.view(self.LM_N, self.LM_K),
            weight_scales=ws_dummy.view(self.LM_N // 128, self.LM_K // 128),
            bias=None,
            K=self.LM_K,
            N=self.LM_N,
            scale_ue8m0=False,
            cached_scales=None,
            cached_scales_max_len=0,
        )
        fake_deepgemm._prepare_output.side_effect = lambda inp, m, out: (
            out
            if out is not None
            else torch.empty((m, self.LM_N), dtype=torch.bfloat16, device=inp.device)
        )
        fake_flashinfer = mock.MagicMock()

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear",
            return_value=fake_deepgemm,
        ), mock.patch.object(
            CudaFp8GEMMLinear,
            "_create_flashinfer_backend",
            return_value=fake_flashinfer,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90_lmhead_splitk_available",
            return_value=True,
        ), mock.patch(
            "torch.cuda.get_device_properties",
            return_value=mock.Mock(multi_processor_count=78),
        ):
            linear = CudaFp8GEMMLinear(w_dummy, ws_dummy)

        self.assertIsNotNone(linear._lmhead_splitk_config)

        # When split-K config is unavailable, falls back to DeepGEMM without invoking tail-split.
        with mock.patch.object(linear, "_lmhead_splitk_config", None), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.run_sm90_lmhead_splitk"
        ) as run_mock:
            x32 = torch.empty((32, self.LM_K), dtype=torch.bfloat16, device=self.device)
            linear(x32)
            run_mock.assert_not_called()
            fake_deepgemm.assert_called_once_with(x32)
            fake_deepgemm.reset_mock()

        # On SM90: M=31 stays on FlashInfer, winning M use tail-split, ties fall back to DeepGEMM.
        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.run_sm90_lmhead_splitk",
            side_effect=lambda **kw: kw["output"],
        ) as run_mock, mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.sgl_per_token_group_quant_fp8",
            side_effect=lambda inp, **kw: (
                torch.empty(inp.shape, dtype=torch.float8_e4m3fn, device=inp.device),
                torch.empty(
                    (inp.shape[0], self.LM_K // 128),
                    dtype=torch.float32,
                    device=inp.device,
                ),
            ),
        ):
            x31 = torch.empty((31, self.LM_K), dtype=torch.bfloat16, device=self.device)
            linear(x31)
            fake_flashinfer.assert_called_once_with(x31)
            run_mock.assert_not_called()
            fake_deepgemm.assert_not_called()
            fake_flashinfer.reset_mock()

            for m in (32, 48, 56, 72, 96, 160):
                run_mock.reset_mock()
                fake_deepgemm.reset_mock()
                xm = torch.empty(
                    (m, self.LM_K), dtype=torch.bfloat16, device=self.device
                )
                out_m = linear(xm)
                self.assertEqual(out_m.shape, (m, self.LM_N))
                run_mock.assert_called_once()
                fake_deepgemm.assert_not_called()

            for m in (64, 128, 241):
                run_mock.reset_mock()
                fake_deepgemm.reset_mock()
                xm = torch.empty(
                    (m, self.LM_K), dtype=torch.bfloat16, device=self.device
                )
                linear(xm)
                run_mock.assert_not_called()
                fake_deepgemm.assert_called_once_with(xm)

            # forward_quantized & preallocated out also dispatch at winning M.
            run_mock.reset_mock()
            fake_deepgemm.reset_mock()
            xf40 = torch.empty(
                (40, self.LM_K), dtype=torch.float8_e4m3fn, device=self.device
            )
            xs40 = torch.empty(
                (self.LM_K // 128, 40), dtype=torch.float32, device=self.device
            ).T
            pre_out = torch.empty(
                (40, self.LM_N), dtype=torch.bfloat16, device=self.device
            )
            ret = linear.forward_quantized(xf40, xs40, out=pre_out)
            self.assertIs(ret, pre_out)
            run_mock.assert_called_once()
            fake_deepgemm.forward_quantized.assert_not_called()

    def test_lmhead_splitk_parity_and_cudagraph(self):
        if not self.can_run_lmhead_cuda:
            self.skipTest("Requires SM90 CUDA with FP32 block scales and NVRTC headers")

        quant_config = init_quant_config("FP8_PER_BLOCK")
        layers = [
            (
                "no_bias",
                CudaFp8GEMMLinear(
                    weight=self.weight_kn,
                    weight_scales=self.scales_kn,
                    bias=None,
                    quant_config=quant_config,
                ),
                None,
            ),
            (
                "bias_1d",
                CudaFp8GEMMLinear(
                    weight=self.weight_kn,
                    weight_scales=self.scales_kn,
                    bias=self.bias_1d,
                    quant_config=quant_config,
                ),
                self.bias_1d,
            ),
            (
                "bias_2d",
                CudaFp8GEMMLinear(
                    weight=self.weight_kn,
                    weight_scales=self.scales_kn,
                    bias=self.bias_2d,
                    quant_config=quant_config,
                ),
                self.bias_1d,
            ),
        ]

        # 1. Parity across single-chunk (winning and fallback M), 2-chunk, bias, out=, forward_quantized.
        test_ms = [31, 32, 40, 48, 56, 64, 72, 96, 128, 129, 160, 232]
        for tag, linear, b in layers:
            ms = test_ms if tag == "no_bias" else [32, 48, 80, 144, 160]
            for m in ms:
                with self.subTest(tag=tag, m=m):
                    x = torch.randn(
                        (m, self.LM_K), dtype=torch.bfloat16, device=self.device
                    )
                    ref = x.float() @ self.weight_deq.float().t()
                    if b is not None:
                        ref = ref + b.float()
                    ref = ref.to(torch.bfloat16)

                    out = linear(x)
                    cos = torch.nn.functional.cosine_similarity(
                        out.float().reshape(-1), ref.float().reshape(-1), dim=0
                    ).item()
                    self.assertGreaterEqual(cos, 0.999)
                    self.assertLess(calc_diff(out, ref), 0.0011)
                    self.assertFalse(torch.isnan(out).any())
                    self.assertFalse(torch.isinf(out).any())

                    if tag == "no_bias" and m in (32, 48, 160):
                        xf, xs = sgl_per_token_group_quant_fp8(
                            x,
                            group_size=128,
                            eps=1e-4,
                            column_major_scales=True,
                            scale_tma_aligned=True,
                            scale_ue8m0=False,
                        )
                        out_q = linear.forward_quantized(xf, xs)
                        self.assertLess(calc_diff(out_q, out), 1e-5)

                        pre_out = torch.empty(
                            (m, self.LM_N), dtype=torch.bfloat16, device=self.device
                        )
                        ret_out = linear(x, out=pre_out)
                        self.assertIs(ret_out, pre_out)
                        self.assertLess(calc_diff(ret_out, out), 1e-5)

        # 2. CUDAGraph capture & replay parity.
        linear_b = layers[1][1]
        for m in (32, 48, 80, 160):
            with self.subTest(cudagraph_m=m):
                x = torch.randn(
                    (m, self.LM_K), dtype=torch.bfloat16, device=self.device
                )
                eager_out = linear_b(x).clone()
                # Warmup before CUDAGraph capture.
                for _ in range(3):
                    _ = linear_b(x)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    cg_out = linear_b(x)
                torch.cuda.synchronize()
                g.replay()
                torch.cuda.synchronize()
                self.assertLess(calc_diff(cg_out, eager_out), 1e-5)

    def test_128x128_fp32_scale_lmhead_e2e_and_cudagraph(self):
        if not self.can_run_lmhead_cuda:
            self.skipTest("Requires SM90 CUDA with FP32 block scales and NVRTC headers")

        vocab_n, hidden_k = 151936, 5120
        cfg = select_sm90_tail_split_config(vocab_n, hidden_k, 78)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.main_blocks, 1170)
        self.assertEqual(cfg.tail_blocks, 17)
        self.assertEqual(cfg.tail_split, 4)
        self.assertEqual(cfg.k_per_split, 10)
        self.assertEqual(cfg.tail_cols, 2176)
        self.assertEqual(cfg.col_offset, 149760)

        torch.manual_seed(123)
        weight_bf16 = (
            torch.randn((vocab_n, hidden_k), dtype=torch.bfloat16, device=self.device)
            * 0.05
        )
        weight_fp8, weight_scales = per_block_cast_to_fp8(
            weight_bf16, use_ue8m0=False
        )
        del weight_bf16
        weight_deq = (
            (
                weight_fp8.float().view(vocab_n // 128, 128, hidden_k // 128, 128)
                * weight_scales[:, None, :, None]
            )
            .view(vocab_n, hidden_k)
            .to(torch.bfloat16)
        )
        weight_kn = weight_fp8.reshape(hidden_k, vocab_n).contiguous()
        scales_kn = weight_scales.reshape(
            hidden_k // 128, vocab_n // 128
        ).contiguous()
        bias_1d = torch.randn((vocab_n,), dtype=torch.bfloat16, device=self.device) * 0.5
        linear = CudaFp8GEMMLinear(
            weight=weight_kn,
            weight_scales=scales_kn,
            bias=bias_1d,
            quant_config=init_quant_config("FP8_PER_BLOCK"),
        )
        self.assertIsNotNone(linear._lmhead_splitk_config)

        for m in (32, 48, 64, 128, 160):
            with self.subTest(m=m):
                x = torch.randn((m, hidden_k), dtype=torch.bfloat16, device=self.device)
                ref = (x.float() @ weight_deq.float().t() + bias_1d.float()).to(
                    torch.bfloat16
                )
                out = linear(x)
                cos = torch.nn.functional.cosine_similarity(
                    out.float().reshape(-1), ref.float().reshape(-1), dim=0
                ).item()
                self.assertGreaterEqual(cos, 0.999)
                self.assertLess(calc_diff(out, ref), 0.0011)
                self.assertTrue(torch.isfinite(out).all())

        for m in (32, 48):
            with self.subTest(cudagraph_m=m):
                x = torch.randn((m, hidden_k), dtype=torch.bfloat16, device=self.device)
                eager_out = linear(x).clone()
                for _ in range(3):
                    _ = linear(x)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    cg_out = linear(x)
                torch.cuda.synchronize()
                g.replay()
                torch.cuda.synchronize()
                self.assertLess(calc_diff(cg_out, eager_out), 1e-5)

        del linear, weight_deq, weight_fp8, weight_scales, weight_kn, scales_kn, bias_1d


class CudaFp8SM90SmallMSplitKTest(unittest.TestCase):
    """Tests for SM90 small-M FP8 GEMM/GEMV/Stream-K optimization."""

    _QWEN35_SHAPES = (
        (8704, 5120),
        (5120, 4352),
        (4096, 5120),
        (5120, 1536),
        (3584, 5120),
        (5120, 10240),
    )

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.can_run_smallm_cuda = bool(
            cls.device == "cuda"
            and is_sm90()
            and not is_deep_gemm_e8m0_used()
            and is_sm90_smallm_splitk_available()
        )

    @classmethod
    def _make_layer(
        cls,
        n: int,
        k: int,
        *,
        bias: torch.Tensor | None = None,
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=cls.device) * 0.05
        w_fp8, w_scales = per_block_cast_to_fp8(w_bf16, use_ue8m0=False)
        w_deq = (
            (
                w_fp8.float().view(n // 128, 128, k // 128, 128)
                * w_scales[:, None, :, None]
            )
            .view(n, k)
            .to(torch.bfloat16)
        )
        linear = CudaFp8GEMMLinear(
            weight=w_fp8.reshape(k, n).contiguous(),
            weight_scales=w_scales.reshape(k // 128, n // 128).contiguous(),
            bias=bias,
            quant_config=init_quant_config("FP8_PER_BLOCK"),
        )
        return linear, w_deq

    def _make_mock_linear(self, n: int, k: int, *, bias: torch.Tensor | None = None):
        dev = self.device if self.device == "cuda" else "cpu"
        w_dummy = torch.empty((k, n), dtype=torch.float8_e4m3fn, device=dev)
        ws_dummy = torch.empty((k // 128, n // 128), dtype=torch.float32, device=dev)
        fake_dg = mock.MagicMock(
            weight=w_dummy.view(n, k),
            weight_scales=ws_dummy.view(n // 128, k // 128),
            bias=bias,
            K=k,
            N=n,
            scale_ue8m0=False,
            cached_scales=None,
            cached_scales_max_len=0,
        )
        fake_dg._prepare_output.side_effect = self._mock_prepare_output(n)
        fake_fi = mock.MagicMock()
        fake_fi.weight = fake_dg.weight
        fake_fi.weight_scales = fake_dg.weight_scales
        fake_fi._fi_runner = mock.MagicMock()

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear",
            return_value=fake_dg,
        ), mock.patch.object(
            CudaFp8GEMMLinear,
            "_create_flashinfer_backend",
            return_value=fake_fi,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90_lmhead_splitk_available",
            return_value=False,
        ):
            linear = CudaFp8GEMMLinear(w_dummy, ws_dummy, bias=bias)
        linear._smallm_sm_count = 78
        return linear, fake_dg, fake_fi

    @staticmethod
    def _mock_prepare_output(n: int):
        def _prep(inp, m, out):
            if out is None:
                return torch.empty((m, n), dtype=torch.bfloat16, device=inp.device)
            if tuple(out.shape) != (m, n):
                raise ValueError(
                    f"Output tensor shape mismatch: expected {(m, n)}, got {tuple(out.shape)}"
                )
            if out.dtype != torch.bfloat16:
                raise ValueError(
                    f"Output tensor dtype mismatch: expected bfloat16, got {out.dtype}"
                )
            if not out.is_contiguous():
                raise ValueError("Output tensor must be contiguous")
            return out

        return _prep

    @staticmethod
    def _fake_quant_fp32(inp: torch.Tensor, **kwargs):
        k = inp.shape[1]
        m = inp.shape[0]
        aligned_m = ((m + 3) // 4) * 4
        scales_buf = torch.empty(
            (k // 128, aligned_m), dtype=torch.float32, device=inp.device
        )
        return (
            torch.empty((m, k), dtype=torch.float8_e4m3fn, device=inp.device),
            scales_buf[:, :m].T,
        )

    def _assert_parity(self, out: torch.Tensor, ref: torch.Tensor, context: str):
        self.assertFalse(torch.isnan(out).any(), f"NaN for {context}")
        self.assertFalse(torch.isinf(out).any(), f"Inf for {context}")
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        cd = calc_diff(out, ref)
        self.assertGreaterEqual(cos, 0.999, f"cos too low for {context}: {cos}")
        self.assertLess(cd, 0.0011, f"calc_diff too high for {context}: {cd}")

    def test_smallm_plan_selection_and_gates(self):
        # Unsupported geometries, SM counts, or M bounds must return None.
        self.assertIsNone(select_sm90_smallm_plan(8704, 5120, 0, 78, is_bf16=False))
        self.assertIsNone(select_sm90_smallm_plan(8704, 5120, 161, 78, is_bf16=False))
        self.assertIsNone(select_sm90_smallm_plan(8704, 5120, 8, 132, is_bf16=False))
        self.assertIsNone(select_sm90_smallm_plan(62080, 5120, 8, 78, is_bf16=False))
        self.assertIsNone(select_sm90_smallm_plan(5120, 1500, 8, 78, is_bf16=False))

        # M=1 specialization: gemv_bf16 for (5120, 1536) BF16 only; gemv_u4 elsewhere.
        self.assertEqual(
            select_sm90_smallm_plan(5120, 1536, 1, 78, is_bf16=True).kind,
            "gemv_bf16",
        )
        self.assertEqual(
            select_sm90_smallm_plan(5120, 1536, 1, 78, is_bf16=False).kind,
            "gemv_u4",
        )
        for n, k in self._QWEN35_SHAPES:
            self.assertEqual(
                select_sm90_smallm_plan(n, k, 1, 78, is_bf16=False).kind,
                "gemv_u4",
            )

        # Crossover and edge guards calibrated against H20 CUDAGraph.
        self.assertIsNone(select_sm90_smallm_plan(5120, 1536, 2, 78, is_bf16=True))
        self.assertEqual(
            select_sm90_smallm_plan(5120, 1536, 3, 78, is_bf16=True).kind, "mc1"
        )
        self.assertTrue(
            should_use_smallm_flashinfer_out(5120, 1536, 64, 129, is_bf16=False)
        )
        self.assertFalse(
            should_use_smallm_flashinfer_out(5120, 1536, 80, 129, is_bf16=False)
        )
        self.assertTrue(
            should_use_smallm_flashinfer_out(5120, 1536, 80, 129, is_bf16=True)
        )

        self.assertIsNone(
            select_sm90_smallm_plan(4096, 5120, 3, 78, is_bf16=True, has_out=False)
        )
        self.assertEqual(
            select_sm90_smallm_plan(4096, 5120, 3, 78, is_bf16=True, has_out=True).kind,
            "mc1",
        )
        self.assertEqual(
            select_sm90_smallm_plan(
                4096, 5120, 3, 78, is_bf16=False, has_out=False
            ).kind,
            "mc1",
        )

        self.assertTrue(should_prefer_deepgemm_over_flashinfer(3584, 5120, 48, 78))
        self.assertFalse(should_prefer_deepgemm_over_flashinfer(3584, 5120, 40, 78))
        self.assertFalse(should_prefer_deepgemm_over_flashinfer(3584, 5120, 48, 132))
        self.assertEqual(
            select_sm90_smallm_plan(5120, 10240, 80, 78, is_bf16=False).kind, "streamk"
        )

    def test_non_sm90_preserves_default_dispatch(self):
        if self.device != "cuda":
            self.skipTest("CUDA is required for dispatch test")
        linear, fake_dg, fake_fi = self._make_mock_linear(8704, 5120)
        x8 = torch.empty((8, 5120), dtype=torch.bfloat16, device=self.device)
        out8 = torch.empty((8, 8704), dtype=torch.bfloat16, device=self.device)
        gu8 = torch.empty((8, 2 * 5120), dtype=torch.bfloat16, device=self.device)
        fake_fi.return_value = out8
        fake_dg.return_value = out8

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90",
            return_value=False,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.run_sm90_smallm_fp8"
        ) as run_fp8_mock, mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.run_sm90_smallm_gemv_bf16"
        ) as run_gemv_mock:
            linear(x8)
            fake_fi.assert_called_once_with(x8)
            run_fp8_mock.assert_not_called()
            run_gemv_mock.assert_not_called()

            fake_fi.reset_mock()
            linear(x8, out=out8)
            fake_dg.assert_called_once_with(x8, out=out8, input_scales=None)
            fake_fi.assert_not_called()
            self.assertIsNone(linear.forward_silu_and_mul_quantized(gu8))

    def test_sm90_smallm_dispatch_routing_and_out_validation(self):
        if self.device != "cuda":
            self.skipTest("CUDA is required for dispatch test")
        lin_out, dg_out, fi_out = self._make_mock_linear(5120, 1536)
        lin_qkvg, dg_qkvg, _ = self._make_mock_linear(3584, 5120)
        lin_down, dg_down, _ = self._make_mock_linear(5120, 4352)

        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90_smallm_splitk_available",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.run_sm90_smallm_gemv_bf16",
            side_effect=lambda **kw: kw["output"],
        ) as gemv_bf16_mock, mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.run_sm90_smallm_fp8",
            side_effect=lambda **kw: kw["output"],
        ) as smallm_fp8_mock, mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.sgl_per_token_group_quant_fp8",
            side_effect=self._fake_quant_fp32,
        ):
            # 1. M=1 BF16 gemv_bf16 vs M=1 FP8 gemv_u4 + preallocated out preservation.
            x1 = torch.empty((1, 1536), dtype=torch.bfloat16, device=self.device)
            pre1 = torch.empty((1, 5120), dtype=torch.bfloat16, device=self.device)
            self.assertIs(lin_out(x1, out=pre1), pre1)
            gemv_bf16_mock.assert_called_once()
            smallm_fp8_mock.assert_not_called()

            gemv_bf16_mock.reset_mock()
            xf1, xs1 = self._fake_quant_fp32(x1)
            self.assertIs(lin_out.forward_quantized(xf1, xs1, out=pre1), pre1)
            smallm_fp8_mock.assert_called_once()
            self.assertEqual(smallm_fp8_mock.call_args.kwargs["plan"].kind, "gemv_u4")

            # 2. (5120, 1536) M=2 skips mc1: out=None -> FlashInfer; out!=None -> fi_runner directly.
            smallm_fp8_mock.reset_mock()
            x2 = torch.empty((2, 1536), dtype=torch.bfloat16, device=self.device)
            lin_out(x2)
            fi_out.assert_called_once_with(x2)
            pre2 = torch.empty((2, 5120), dtype=torch.bfloat16, device=self.device)
            with mock.patch(
                "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear._get_fi_dummy_workspace",
                return_value=torch.empty(1, dtype=torch.uint8, device=self.device),
            ):
                self.assertIs(lin_out(x2, out=pre2), pre2)
            fi_out._fi_runner.run_gemm.assert_called_once()
            dg_out.assert_not_called()

            # 3. (3584, 5120) M=48 routes to DeepGEMM (preference override).
            x48 = torch.empty((48, 5120), dtype=torch.bfloat16, device=self.device)
            lin_qkvg(x48)
            dg_qkvg.assert_called_once_with(x48, out=None, input_scales=None)

            # 4. scale_ue8m0=True bypasses smallm path.
            smallm_fp8_mock.reset_mock()
            lin_out.scale_ue8m0 = True
            lin_out(x1)
            gemv_bf16_mock.assert_not_called()
            smallm_fp8_mock.assert_not_called()
            lin_out.scale_ue8m0 = False

            # 5. forward_silu_and_mul_quantized routes M<=160 and falls back at M=161.
            gu8 = torch.empty((8, 2 * 4352), dtype=torch.bfloat16, device=self.device)
            gu161 = torch.empty(
                (161, 2 * 4352), dtype=torch.bfloat16, device=self.device
            )
            with mock.patch(
                "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear._fused_silu_mul_quant_fp8_op",
                side_effect=lambda gu, eps, u8: self._fake_quant_fp32(gu[:, :4352]),
            ) as silu_mock:
                lin_down.forward_silu_and_mul_quantized(gu8)
                silu_mock.assert_called_once()
                dg_down.forward_silu_and_mul_quantized.reset_mock()
                lin_down.forward_silu_and_mul_quantized(gu161)
                dg_down.forward_silu_and_mul_quantized.assert_called_once_with(gu161)

            # 6. Invalid out buffers raise ValueError even when smallm=1.
            with self.assertRaisesRegex(ValueError, "shape"):
                lin_out(
                    x1,
                    out=torch.empty(
                        (1, 5121), dtype=torch.bfloat16, device=self.device
                    ),
                )
            with self.assertRaisesRegex(ValueError, "dtype"):
                lin_out(
                    x1,
                    out=torch.empty((1, 5120), dtype=torch.float32, device=self.device),
                )
            bad_nc = torch.empty(
                (5120, 2), dtype=torch.bfloat16, device=self.device
            ).t()
            with self.assertRaisesRegex(ValueError, "contiguous"):
                lin_out(x2, out=bad_nc)

    def test_qwen35_shapes_parity_and_out_bias(self):
        if not self.can_run_smallm_cuda:
            self.skipTest("Requires SM90 CUDA with FP32 block scales and NVRTC headers")
        sample_ms = (1, 2, 3, 4, 8, 16, 20, 24, 32, 40, 48, 56, 64, 80, 120, 160)
        bias_ms = (1, 32, 80, 160)

        for n, k in self._QWEN35_SHAPES:
            torch.manual_seed(77)
            bias_1d = (
                torch.randn((n,), dtype=torch.bfloat16, device=self.device) * 0.25
            )
            bias_2d = bias_1d.unsqueeze(0).contiguous()
            lin_nb, w_nb = self._make_layer(n, k, bias=None, seed=101)
            lin_b1, w_b1 = self._make_layer(n, k, bias=bias_1d, seed=102)
            lin_b2, w_b2 = self._make_layer(n, k, bias=bias_2d, seed=103)

            for m in sample_ms:
                with self.subTest(n=n, k=k, m=m):
                    x = torch.randn(
                        (m, k), dtype=torch.bfloat16, device=self.device
                    )
                    xf, xs = sgl_per_token_group_quant_fp8(
                        x,
                        group_size=128,
                        eps=1e-4,
                        column_major_scales=True,
                        scale_tma_aligned=True,
                        scale_ue8m0=False,
                    )
                    ref = (x.float() @ w_nb.float().t()).to(torch.bfloat16)
                    out1 = torch.empty(
                        (m, n), dtype=torch.bfloat16, device=self.device
                    )
                    out2 = torch.empty(
                        (m, n), dtype=torch.bfloat16, device=self.device
                    )
                    ret1 = lin_nb(x, out=out1)
                    ret2 = lin_nb.forward_quantized(xf, xs, out=out2)
                    self.assertIs(ret1, out1)
                    self.assertIs(ret2, out2)
                    for got, mode in (
                        (lin_nb(x), "bf16"),
                        (lin_nb.forward_quantized(xf, xs), "fp8"),
                        (ret1, "bf16_out"),
                        (ret2, "fp8_out"),
                    ):
                        self._assert_parity(got, ref, f"{n}x{k} M={m} {mode}")

                    if m in bias_ms:
                        ref_b1 = (
                            x.float() @ w_b1.float().t() + bias_1d.float()
                        ).to(torch.bfloat16)
                        ref_b2 = (
                            x.float() @ w_b2.float().t() + bias_2d.float()
                        ).to(torch.bfloat16)
                        out_b = torch.empty(
                            (m, n), dtype=torch.bfloat16, device=self.device
                        )
                        self._assert_parity(
                            lin_b1(x), ref_b1, f"{n}x{k} M={m} b1_bf16"
                        )
                        self._assert_parity(
                            lin_b1.forward_quantized(xf, xs, out=out_b),
                            ref_b1,
                            f"{n}x{k} M={m} b1_fp8_out",
                        )
                        self._assert_parity(
                            lin_b2(x), ref_b2, f"{n}x{k} M={m} b2_bf16"
                        )
                        self._assert_parity(
                            lin_b2.forward_quantized(xf, xs),
                            ref_b2,
                            f"{n}x{k} M={m} b2_fp8",
                        )

    def test_dense_mlp_fused_silu_quant_parity(self):
        if not self.can_run_smallm_cuda:
            self.skipTest("Requires SM90 CUDA with FP32 block scales and NVRTC headers")
        n, k = 5120, 4352
        linear, w_deq = self._make_layer(n, k, bias=None, seed=55)
        gu8 = torch.randn((8, 2 * k), dtype=torch.bfloat16, device=self.device)
        with mock.patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear._fused_silu_mul_quant_fp8_op",
            None,
        ):
            self.assertIsNone(linear.forward_silu_and_mul_quantized(gu8))

        empty_gu = torch.empty((0, 2 * k), dtype=torch.bfloat16, device=self.device)
        self.assertEqual(
            tuple(linear.forward_silu_and_mul_quantized(empty_gu).shape), (0, n)
        )
        over_gu = torch.randn(
            (161, 2 * k), dtype=torch.bfloat16, device=self.device
        )
        self.assertFalse(linear._can_use_sm90_smallm_fused_silu_quant(over_gu))
        over_out = linear.forward_silu_and_mul_quantized(over_gu)
        self.assertIsNotNone(over_out)
        over_act = (
            torch.nn.functional.silu(over_gu[:, :k].float())
            * over_gu[:, k:].float()
        )
        over_ref = (over_act @ w_deq.float().t()).to(torch.bfloat16)
        self._assert_parity(over_out, over_ref, "silu_quant M=161 fallback")

        for m in (1, 8, 24, 32, 40, 80, 120, 160):
            with self.subTest(m=m):
                gu = torch.randn(
                    (m, 2 * k), dtype=torch.bfloat16, device=self.device
                )
                act_ref = (
                    torch.nn.functional.silu(gu[:, :k].float()) * gu[:, k:].float()
                )
                ref = (act_ref @ w_deq.float().t()).to(torch.bfloat16)
                self.assertTrue(linear._can_use_sm90_smallm_fused_silu_quant(gu))
                out = linear.forward_silu_and_mul_quantized(gu)
                self.assertIsNotNone(out)
                self._assert_parity(out, ref, f"silu_quant M={m}")

    def _run_cudagraph_multi_replay_case(
        self, linear, n: int, k: int, m: int, use_out: bool
    ):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=self.device)
        pre_out = (
            torch.empty((m, n), dtype=torch.bfloat16, device=self.device)
            if use_out
            else None
        )
        for _ in range(3):
            _ = linear(x, out=pre_out)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = linear(x, out=pre_out)
        torch.cuda.synchronize()
        if use_out:
            self.assertIs(cg_out, pre_out)
        for step in range(3):
            x.copy_(torch.randn((m, k), dtype=torch.bfloat16, device=self.device))
            g.replay()
            torch.cuda.synchronize()
            eager = linear(x)
            self.assertLess(
                calc_diff(cg_out, eager),
                1e-5,
                f"CG replay mismatch {n}x{k} m={m} step={step}",
            )

    def test_cudagraph_capture_and_multi_replay(self):
        if not self.can_run_smallm_cuda:
            self.skipTest("Requires SM90 CUDA with FP32 block scales and NVRTC headers")
        cases = (
            (8704, 5120, (1, 16, 32, 80, 160)),
            (5120, 4352, (1, 32, 40, 80, 160)),
            (5120, 1536, (1, 2, 16, 32, 80)),
            (3584, 5120, (1, 16, 40, 48)),
            (5120, 10240, (1, 24, 32, 80, 160)),
        )
        for n, k, ms in cases:
            bias_1d = (
                torch.randn((n,), dtype=torch.bfloat16, device=self.device)
                * 0.25
            )
            linear, _ = self._make_layer(n, k, bias=bias_1d, seed=303)
            for m in ms:
                for use_out in (False, True):
                    with self.subTest(n=n, k=k, m=m, use_out=use_out):
                        self._run_cudagraph_multi_replay_case(
                            linear, n, k, m, use_out
                        )


CudaFp8DeepGEMMLinearTestBase = CudaFp8GEMMLinearTestBase
CudaFp8DeepGEMMLinearTest = CudaFp8GEMMLinearTest


if __name__ == "__main__":
    unittest.main()
