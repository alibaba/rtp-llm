import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    per_block_cast_to_fp8,
    quant_weight_ue8m0_packed,
    requant_weight_ue8m0,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import block_quant_dequant
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.test.fp8_linear_test import (
    CudaFp8GEMMLinearTestBase,
    init_quant_config,
)
from rtp_llm.models_py.utils.arch import is_sm12x


class OnlineFp8LoaderTestBase(CudaFp8GEMMLinearTestBase):
    def test_factory_dispatch_matches_other_cuda_arches(self):
        self.assertTrue(
            CudaFp8GEMMLinear.can_handle(
                init_quant_config("FP8_PER_BLOCK"),
                self.weight,
                self.weight_scales,
            )
        )

    def test_direct_weight_quantization_avoids_second_fp8_rounding(self):
        torch.manual_seed(20260811)
        weight = torch.randn((768, 768), device="cuda", dtype=torch.float32)

        direct_weight, direct_scale = quant_weight_ue8m0_packed(weight)
        float_weight, float_scale = per_block_cast_to_fp8(weight, use_ue8m0=False)
        requant_weight, requant_scale = requant_weight_ue8m0(float_weight, float_scale)

        self.assertEqual(direct_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(direct_scale.dtype, torch.int32)
        self.assertEqual(tuple(direct_scale.shape), (768, 2))
        self.assertEqual(direct_scale.stride(-2), 1)
        self.assertEqual(requant_scale.dtype, torch.int32)

        # Reconstruct through unpacked block scales to compare the two
        # quantization histories without involving a GEMM kernel.
        direct_unpacked, direct_sf = per_block_cast_to_fp8(weight, use_ue8m0=True)
        direct_sf_dequant = block_quant_dequant(
            direct_unpacked, direct_sf, [128, 128], torch.float32
        )
        float_dequant = block_quant_dequant(
            float_weight, float_scale, [128, 128], torch.bfloat16
        )
        requant_unpacked, requant_sf = per_block_cast_to_fp8(
            float_dequant, use_ue8m0=True
        )
        requant_dequant = block_quant_dequant(
            requant_unpacked, requant_sf, [128, 128], torch.float32
        )
        direct_error = (direct_sf_dequant - weight).norm()
        requant_error = (requant_dequant - weight).norm()
        self.assertLess(direct_error, requant_error)
        self.assertTrue(torch.equal(direct_weight, direct_unpacked))

    def test_chunked_direct_quantization_matches_full_matrix(self):
        torch.manual_seed(20260811)
        weight = torch.randn((1152, 384), device="cuda", dtype=torch.float32)

        chunked_weight, _ = quant_weight_ue8m0_packed(weight)
        expected_weight, _ = per_block_cast_to_fp8(weight, use_ue8m0=True)

        # 1152 rows cross the 1024-row chunk boundary while keeping every
        # boundary aligned to the 128-row quantization block.
        self.assertTrue(torch.equal(chunked_weight, expected_weight))

    def test_direct_weight_runs_deepgemm(self):
        torch.manual_seed(20260811)
        weight = torch.randn((768, 768), device="cuda", dtype=torch.bfloat16)
        inputs = torch.randn((93, 768), device="cuda", dtype=torch.bfloat16)
        weight_fp8, weight_scale = quant_weight_ue8m0_packed(weight)
        linear = CudaFp8DeepGEMMLinear(weight_fp8, weight_scale)
        actual = linear(inputs)
        expected = (inputs.float() @ weight.float().T).bfloat16()
        relative_l2 = (
            actual.float() - expected.float()
        ).norm() / expected.float().norm()
        self.assertLess(relative_l2, 0.06)


class CudaFp8DeepGEMMLinearSM120Test(OnlineFp8LoaderTestBase, unittest.TestCase):
    def test_sm120(self):
        self.assertTrue(is_sm12x())
        self.assertTrue(has_deep_gemm())
        self.assertTrue(is_deep_gemm_e8m0_used())


class DenseSiluQuantProductionRouteSM120Test(unittest.TestCase):
    """Exercise the actual factory wrapper and DenseMLP consumer on SM120."""

    def setUp(self):
        if not torch.cuda.is_available() or not is_sm12x():
            self.skipTest("SM120 production routing test requires an SM12x GPU")
        from rtp_llm.models_py.modules.base.cuda.activation import FusedSiluAndMul
        from rtp_llm.models_py.modules.factory.linear import LinearFactory

        self.factory = LinearFactory
        self.activation = FusedSiluAndMul()
        self.quant_config = init_quant_config("FP8_PER_BLOCK")
        torch.manual_seed(20261015)

    def _linear(self, with_bias=True):
        weight = torch.randn((1024, 3072), device="cuda", dtype=torch.bfloat16) * 0.01
        weight_fp8, scales = quant_weight_ue8m0_packed(weight)
        bias = (
            torch.randn(1024, device="cuda", dtype=torch.bfloat16)
            if with_bias
            else None
        )
        linear = self.factory.create_linear(weight_fp8, bias, scales, self.quant_config)
        self.assertIsInstance(linear, CudaFp8GEMMLinear)
        self.assertIsInstance(linear._deepgemm_linear, CudaFp8DeepGEMMLinear)
        return linear

    def _activation(self, gate_up):
        return self.activation(gate_up)

    def test_output_rows_require_sm120_ue8m0_and_a_single_backend(self):
        linear = self._linear()
        self.assertEqual(
            linear.supports_output_rows,
            torch.cuda.get_device_capability(linear.weight.device) == (12, 0),
        )
        with patch.object(linear, "scale_ue8m0", False):
            self.assertFalse(linear.supports_output_rows)
        with patch.object(linear, "_flashinfer_linear", torch.nn.Identity()):
            self.assertFalse(linear.supports_output_rows)

    def test_factory_wrapper_real_gpu_forward(self):
        for with_bias in (False, True):
            linear = self._linear(with_bias=with_bias)
            for tokens in (128, 256, 500, 1000):
                gate_up = torch.randn(
                    (tokens, 6144), device="cuda", dtype=torch.bfloat16
                )
                expected = linear(self._activation(gate_up))
                with patch.object(
                    linear._deepgemm_linear,
                    "forward_silu_and_mul_quantized",
                    wraps=linear._deepgemm_linear.forward_silu_and_mul_quantized,
                ) as delegate:
                    actual = linear.forward_silu_and_mul_quantized(gate_up)
                delegate.assert_called_once_with(gate_up)
                self.assertIsNotNone(actual)
                self.assertTrue(torch.equal(actual, expected))

    def test_small_m_preserves_flashinfer_route(self):
        linear = self._linear(with_bias=False)
        # SM120 does not instantiate the SM90-only backend. A presence sentinel
        # exercises the actual dispatch predicate, without claiming a FlashInfer
        # GPU execution on this architecture. The accepted route above is real.
        linear._flashinfer_linear = torch.nn.Identity()
        gate_up = torch.randn((31, 6144), device="cuda", dtype=torch.bfloat16)
        self.assertTrue(linear._should_use_flashinfer(gate_up[:, : linear.K]))
        with patch.object(
            linear._deepgemm_linear,
            "forward_silu_and_mul_quantized",
            wraps=linear._deepgemm_linear.forward_silu_and_mul_quantized,
        ) as delegate:
            self.assertIsNone(linear.forward_silu_and_mul_quantized(gate_up))
        delegate.assert_not_called()
        # At the original threshold, retain the real DeepGEMM route.
        gate_up = torch.randn((32, 6144), device="cuda", dtype=torch.bfloat16)
        self.assertFalse(linear._should_use_flashinfer(gate_up[:, : linear.K]))
        expected = linear(self._activation(gate_up))
        actual = linear.forward_silu_and_mul_quantized(gate_up)
        self.assertIsNotNone(actual)
        self.assertTrue(torch.equal(actual, expected))

    def test_dense_mlp_automatic_fusion_and_output_bias(self):
        from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
        from rtp_llm.ops import ActivationType, ParallelismConfig
        from rtp_llm.utils.model_weight import W

        up_w, up_s = quant_weight_ue8m0_packed(
            torch.randn((6144, 1024), device="cuda", dtype=torch.bfloat16) * 0.01
        )
        down_w, down_s = quant_weight_ue8m0_packed(
            torch.randn((1024, 3072), device="cuda", dtype=torch.bfloat16) * 0.01
        )
        weights = {
            W.ffn_w13: up_w,
            W.ffn_s13: up_s,
            W.ffn_w2: down_w,
            W.ffn_s2: down_s,
            W.ffn_b2: torch.randn(1024, device="cuda", dtype=torch.bfloat16),
        }
        parallel = ParallelismConfig()
        parallel.tp_size = 1
        parallel.tp_rank = 0
        candidate = DenseMLP(
            ActivationType.Swiglu, parallel, weights, self.quant_config
        )
        self.assertIsInstance(candidate.down_proj, CudaFp8GEMMLinear)
        for tokens in (128, 256, 500, 1000):
            x = torch.randn((tokens, 1024), device="cuda", dtype=torch.bfloat16)
            expected = candidate.down_proj(candidate.act_fn(candidate.up_proj(x)))
            with patch.object(
                candidate.down_proj._deepgemm_linear,
                "forward_silu_and_mul_quantized",
                wraps=candidate.down_proj._deepgemm_linear.forward_silu_and_mul_quantized,
            ) as delegate:
                actual = candidate(x)
            self.assertEqual(delegate.call_count, 1)
            self.assertTrue(torch.equal(actual, expected))

    def test_wrapper_graph_replay_new_input(self):
        linear = self._linear()
        for tokens in (128, 256, 512, 1024):
            with self.subTest(tokens=tokens):
                gate_up = torch.randn(
                    (tokens, 6144), device="cuda", dtype=torch.bfloat16
                )
                linear.forward_silu_and_mul_quantized(gate_up)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = linear.forward_silu_and_mul_quantized(gate_up)
                for seed in (17, 73, 101):
                    generator = torch.Generator(device="cuda").manual_seed(seed)
                    replacement = torch.randn(
                        gate_up.shape,
                        device="cuda",
                        dtype=torch.bfloat16,
                        generator=generator,
                    )
                    expected = linear(self._activation(replacement))
                    gate_up.copy_(replacement)
                    graph.replay()
                    self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
