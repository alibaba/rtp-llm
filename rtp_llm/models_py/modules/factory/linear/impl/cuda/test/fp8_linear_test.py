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
        w, ws, _ = self._make_small_weight_bundle()
        dg = mock.MagicMock(weight=w, weight_scales=ws, bias=None, K=128, N=62080, scale_ue8m0=False, cached_scales=None, cached_scales_max_len=0)
        with mock.patch("rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear", return_value=dg), mock.patch.object(
            CudaFp8GEMMLinear, "_create_flashinfer_backend", return_value=mock.MagicMock()
        ), mock.patch("rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.is_sm90", return_value=True):
            lin = CudaFp8GEMMLinear(w, ws)
            self.assertEqual(lin._flashinfer_m_threshold, 32)
            self.assertTrue(lin._should_use_flashinfer(torch.empty((31, 128), dtype=torch.bfloat16)))
            self.assertTrue(lin._can_use_flashinfer_quantized(torch.empty((31, 128), dtype=torch.float8_e4m3fn), torch.empty((31, 1), dtype=torch.float32), None))
            self.assertFalse(lin._should_use_flashinfer(torch.empty((32, 128), dtype=torch.bfloat16)))
            self.assertFalse(lin._can_use_flashinfer_quantized(torch.empty((32, 128), dtype=torch.float8_e4m3fn), torch.empty((32, 1), dtype=torch.float32), None))

    def test_factory_prefers_fp8_gemm_wrapper(self):
        qc = init_quant_config("FP8_PER_BLOCK")
        w, ws, _ = self._make_small_weight_bundle()
        lin = LinearFactory.create_linear(weight=w, bias=None, weight_scales=ws, quant_config=qc)
        self.assertIsInstance(lin, CudaFp8GEMMLinear)
        self.assertIsInstance(lin._deepgemm_linear, CudaFp8DeepGEMMLinear)


class CudaFp8SM90SplitKTest(unittest.TestCase):
    LM_N, LM_K = 62080, 5120

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.can_lmhead = bool(cls.device == "cuda" and is_sm90() and not is_deep_gemm_e8m0_used() and is_sm90_lmhead_splitk_available())
        cls.can_smallm = bool(cls.device == "cuda" and is_sm90() and not is_deep_gemm_e8m0_used() and is_sm90_smallm_splitk_available())

    @staticmethod
    def _fake_quant_fp32(inp: torch.Tensor, **kwargs):
        m, k = inp.shape
        buf = torch.empty((k // 128, ((m + 3) // 4) * 4), dtype=torch.float32, device=inp.device)
        return torch.empty((m, k), dtype=torch.float8_e4m3fn, device=inp.device), buf[:, :m].T

    def test_lmhead_and_smallm_plan_selection_and_routing(self):
        cfg = select_sm90_tail_split_config(self.LM_N, self.LM_K, 78)
        self.assertIsNotNone(cfg)
        self.assertEqual((cfg.main_blocks, cfg.tail_blocks, cfg.tail_split), (468, 17, 4))
        self.assertIsNone(select_sm90_tail_split_config(6144, 12288, 78))
        self.assertTrue(is_winning_lmhead_splitk_m(32) and not is_winning_lmhead_splitk_m(64))
        self.assertEqual(select_sm90_smallm_plan(5120, 1536, 1, 78, is_bf16=True).kind, "gemv_bf16")
        self.assertEqual(select_sm90_smallm_plan(5120, 1536, 1, 78, is_bf16=False).kind, "gemv_u4")
        self.assertEqual(select_sm90_smallm_plan(5120, 10240, 80, 78, is_bf16=False).kind, "streamk")
        self.assertTrue(should_prefer_deepgemm_over_flashinfer(3584, 5120, 48, 78))
        self.assertTrue(should_use_smallm_flashinfer_out(5120, 1536, 64, 129, is_bf16=False))

        dev = self.device if self.device == "cuda" else "cpu"
        w = torch.empty((self.LM_K, self.LM_N), dtype=torch.float8_e4m3fn, device=dev)
        ws = torch.empty((self.LM_K // 128, self.LM_N // 128), dtype=torch.float32, device=dev)
        dg = mock.MagicMock(weight=w.view(self.LM_N, self.LM_K), weight_scales=ws.view(self.LM_N // 128, self.LM_K // 128), bias=None, K=self.LM_K, N=self.LM_N, scale_ue8m0=False, cached_scales=None, cached_scales_max_len=0)
        dg._prepare_output.side_effect = lambda inp, m, out: out if out is not None else torch.empty((m, self.LM_N), dtype=torch.bfloat16, device=inp.device)
        fi = mock.MagicMock()
        lm_mod = "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_lmhead_splitk"
        sm_mod = "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_sm90_smallm_splitk"
        with mock.patch("rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear", return_value=dg), mock.patch.object(
            CudaFp8GEMMLinear, "_create_flashinfer_backend", return_value=fi
        ), mock.patch(f"{lm_mod}.is_sm90", return_value=True), mock.patch(
            f"{lm_mod}.is_sm90_lmhead_splitk_available", return_value=True
        ), mock.patch("torch.cuda.get_device_properties", return_value=mock.Mock(multi_processor_count=78)):
            lin = CudaFp8GEMMLinear(w, ws)
        with mock.patch(f"{lm_mod}.is_sm90", return_value=True), mock.patch(
            f"{lm_mod}.is_sm90_lmhead_splitk_available", return_value=True
        ), mock.patch(f"{lm_mod}.run_sm90_lmhead_splitk", side_effect=lambda **kw: kw["output"]) as lm_run, mock.patch(
            f"{lm_mod}.sgl_per_token_group_quant_fp8", side_effect=self._fake_quant_fp32
        ):
            lin(torch.empty((32, self.LM_K), dtype=torch.bfloat16, device=dev))
            lm_run.assert_called_once()
        with mock.patch(f"{sm_mod}.is_sm90", return_value=True), mock.patch(
            f"{sm_mod}.is_sm90_smallm_splitk_available", return_value=True
        ), mock.patch(f"{sm_mod}.run_sm90_smallm_gemv_bf16", side_effect=lambda **kw: kw["output"]) as gemv_run:
            w2 = torch.empty((1536, 5120), dtype=torch.float8_e4m3fn, device=dev)
            ws2 = torch.empty((1536 // 128, 5120 // 128), dtype=torch.float32, device=dev)
            dg2 = mock.MagicMock(weight=w2.view(5120, 1536), weight_scales=ws2.view(5120 // 128, 1536 // 128), bias=None, K=1536, N=5120, scale_ue8m0=False, cached_scales=None, cached_scales_max_len=0)
            dg2._prepare_output.side_effect = lambda inp, m, out: out if out is not None else torch.empty((m, 5120), dtype=torch.bfloat16, device=inp.device)
            with mock.patch("rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear.CudaFp8DeepGEMMLinear", return_value=dg2), mock.patch.object(
                CudaFp8GEMMLinear, "_create_flashinfer_backend", return_value=fi
            ):
                lin2 = CudaFp8GEMMLinear(w2, ws2)
            lin2._smallm_sm_count = 78
            lin2(torch.empty((1, 1536), dtype=torch.bfloat16, device=dev))
            gemv_run.assert_called_once()

    def test_sm90_lmhead_and_smallm_cuda_parity_and_cudagraph(self):
        if not self.can_lmhead or not self.can_smallm:
            self.skipTest("Requires SM90 CUDA with FP32 block scales and NVRTC headers")
        qc = init_quant_config("FP8_PER_BLOCK")
        for n, k, ms in ((self.LM_N, self.LM_K, (32, 48)), (5120, 4352, (1, 32, 80))):
            w_fp8, ws = per_block_cast_to_fp8(torch.randn((n, k), dtype=torch.bfloat16, device=self.device) * 0.05, use_ue8m0=False)
            w_deq = (w_fp8.float().view(n // 128, 128, k // 128, 128) * ws[:, None, :, None]).view(n, k).to(torch.bfloat16)
            bias = torch.randn((n,), dtype=torch.bfloat16, device=self.device) * 0.25
            lin = CudaFp8GEMMLinear(w_fp8.reshape(k, n).contiguous(), ws.reshape(k // 128, n // 128).contiguous(), bias=bias, quant_config=qc)
            for m in ms:
                x = torch.randn((m, k), dtype=torch.bfloat16, device=self.device)
                ref = (x.float() @ w_deq.float().t() + bias.float()).to(torch.bfloat16)
                out = lin(x)
                self.assertGreaterEqual(torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item(), 0.999)
                self.assertLess(calc_diff(out, ref), 0.0011)
            g = torch.cuda.CUDAGraph()
            xcg = torch.randn((ms[0], k), dtype=torch.bfloat16, device=self.device)
            eager = lin(xcg).clone()
            with torch.cuda.graph(g):
                cg_out = lin(xcg)
            g.replay()
            torch.cuda.synchronize()
            self.assertLess(calc_diff(cg_out, eager), 1e-5)


CudaFp8DeepGEMMLinearTestBase = CudaFp8GEMMLinearTestBase
CudaFp8DeepGEMMLinearTest = CudaFp8GEMMLinearTest


if __name__ == "__main__":
    unittest.main()
