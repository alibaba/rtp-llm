import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_loader.linear_attn_weight import LinearAttnAtomicWeight
from rtp_llm.model_loader.per_block_fp8_quant_weight import LoadQuantPerBlockFp8Weight
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    per_block_cast_to_fp8,
    quant_weight_ue8m0_packed,
    requant_weight_ue8m0,
    sgl_per_token_group_quant_fp8,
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
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    merge_qkv_hf,
    sp_0,
    sp_head_gemm_a8,
    sp_head_s_gemm_a8_block,
    sp_neg1,
)


class OnlineFp8LoaderTestBase(CudaFp8GEMMLinearTestBase):
    def _split_online_weight(
        self,
        kernel,
        scale,
        kernel_split_func,
        scale_split_func,
        load_config,
        scale_name="test_dense_scale",
    ):
        def split(tensor, split_func):
            return split_func(
                t=tensor,
                tp=load_config.tp_size,
                tp_rank=load_config.tp_rank,
                ep=1,
                ep_rank=0,
                dp=1,
                dp_rank=0,
                ffn_tp_size=load_config.tp_size,
                ffn_tp_rank=load_config.tp_rank,
                head_num=getattr(load_config, "head_num", 0),
                head_num_kv=getattr(load_config, "head_num_kv", 0),
                size_per_head=getattr(load_config, "size_per_head", 0),
            ).contiguous()

        loader = object.__new__(LoadQuantPerBlockFp8Weight)
        loader.quant_config = Fp8BlockWiseQuantConfig(is_quanted=False)
        loader.group_size = 128
        loader.kernel = Mock(name="kernel")
        loader.kernel.name = "test_dense_weight"
        loader.kernel._split.side_effect = lambda tensor, _: {
            loader.kernel.name: split(tensor, kernel_split_func)
        }
        loader.scale = Mock(name="scale")
        loader.scale.name = scale_name
        loader.scale._get_split_func.return_value = scale_split_func
        loader.scale._split.side_effect = lambda tensor, _: {
            loader.scale.name: split(tensor, scale_split_func)
        }
        return loader._split(
            {loader.kernel.name: kernel, loader.scale.name: scale}, load_config
        )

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

    def test_online_loader_quantizes_non_square_weight_in_kernel_orientation(self):
        torch.manual_seed(20260811)
        source_weight = torch.randn((256, 384), dtype=torch.float32)

        loader = object.__new__(LoadQuantPerBlockFp8Weight)
        loader.quant_config = Fp8BlockWiseQuantConfig(is_quanted=False)
        loader.group_size = 128
        loader.kernel = Mock()
        loader.kernel.name = "test_dense_weight"
        loader.kernel._load_raw_tensor.return_value = {
            loader.kernel.name: source_weight
        }
        loader.scale = SimpleNamespace(name="test_dense_scale")

        loaded = loader._load_raw_tensor(
            tensor_source=Mock(),
            layer_id=0,
            device="cuda",
            load_config=Mock(),
        )
        expected_weight, expected_scale = quant_weight_ue8m0_packed(
            source_weight.T.contiguous().cuda()
        )

        self.assertEqual(tuple(loaded[loader.kernel.name].shape), (384, 256))
        self.assertTrue(torch.equal(loaded[loader.kernel.name], expected_weight))
        self.assertEqual(loaded[loader.scale.name].dtype, torch.int32)
        self.assertEqual(loaded[loader.scale.name].stride(-2), 1)
        self.assertTrue(torch.equal(loaded[loader.scale.name], expected_scale))

    def test_online_loader_rejects_non_128_group_size(self):
        loader = object.__new__(LoadQuantPerBlockFp8Weight)
        loader.quant_config = Fp8BlockWiseQuantConfig(is_quanted=False)
        loader.group_size = 64
        loader.kernel = Mock()
        loader.kernel.name = "test_dense_weight"
        loader.kernel._load_raw_tensor.return_value = {
            loader.kernel.name: torch.randn((256, 384), dtype=torch.float32)
        }
        loader.scale = SimpleNamespace(name="test_dense_scale")

        with self.assertRaisesRegex(ValueError, "requires group_size=128"):
            loader._load_raw_tensor(
                tensor_source=Mock(),
                layer_id=0,
                device="cuda",
                load_config=Mock(),
            )

    def test_online_loader_splits_unaligned_packed_scale(self):
        torch.manual_seed(20260910)
        weight = torch.randn((256, 13824), device="cuda", dtype=torch.bfloat16)
        kernel, scale = quant_weight_ue8m0_packed(weight)
        self.assertEqual(tuple(scale.shape), (256, 27))
        for rank in range(2):
            with self.subTest(rank=rank):
                k_start = rank * 6912
                actual = self._split_online_weight(
                    kernel,
                    scale,
                    sp_neg1,
                    sp_neg1,
                    SimpleNamespace(
                        tp_size=2,
                        tp_rank=rank,
                        dp_size=1,
                        ep_size=1,
                    ),
                )
                _, expected_scale = quant_weight_ue8m0_packed(
                    weight[:, k_start : k_start + 6912]
                )

                self.assertEqual(tuple(actual["test_dense_scale"].shape), (256, 14))
                self.assertEqual(
                    actual["test_dense_scale"].stride(), expected_scale.stride()
                )
                self.assertTrue(torch.equal(actual["test_dense_scale"], expected_scale))

    def test_online_loader_splits_non_block_aligned_output_rows(self):
        from deep_gemm.utils.layout import get_mn_major_tma_aligned_packed_ue8m0_tensor

        torch.manual_seed(20260910)
        weight = torch.randn((1376, 256), device="cuda", dtype=torch.bfloat16)
        kernel, scale = quant_weight_ue8m0_packed(weight)
        _, block_scale = per_block_cast_to_fp8(weight, use_ue8m0=True)
        expanded_scale = block_scale.index_select(
            0, torch.arange(weight.shape[0], device="cuda") // 128
        )

        for rank in range(2):
            with self.subTest(rank=rank):
                load_config = SimpleNamespace(
                    tp_size=2,
                    tp_rank=rank,
                    dp_size=1,
                    ep_size=1,
                )
                actual = self._split_online_weight(
                    kernel, scale, sp_0, sp_0, load_config
                )
                expected_scale = get_mn_major_tma_aligned_packed_ue8m0_tensor(
                    sp_0(expanded_scale, 2, rank).contiguous()
                )

                self.assertEqual(tuple(actual["test_dense_weight"].shape), (688, 256))
                self.assertEqual(tuple(actual["test_dense_scale"].shape), (688, 1))
                self.assertEqual(
                    actual["test_dense_scale"].stride(), expected_scale.stride()
                )
                self.assertTrue(torch.equal(actual["test_dense_scale"], expected_scale))

    def test_online_loader_splits_qkv_heads(self):
        torch.manual_seed(20260910)
        weight = torch.randn((1024, 256), device="cuda", dtype=torch.bfloat16)
        kernel, scale = quant_weight_ue8m0_packed(weight)

        def split(tensor, split_func, rank):
            return split_func(
                t=tensor,
                tp=2,
                tp_rank=rank,
                head_num=4,
                head_num_kv=2,
                size_per_head=128,
            ).contiguous()

        for rank in range(2):
            with self.subTest(rank=rank):
                load_config = SimpleNamespace(
                    tp_size=2,
                    tp_rank=rank,
                    dp_size=1,
                    ep_size=1,
                    head_num=4,
                    head_num_kv=2,
                    size_per_head=128,
                )
                actual = self._split_online_weight(
                    kernel,
                    scale,
                    sp_head_gemm_a8,
                    sp_head_s_gemm_a8_block,
                    load_config,
                    W.attn_qkv_s,
                )
                local_weight = split(weight, sp_head_gemm_a8, rank)
                expected_kernel, expected_scale = quant_weight_ue8m0_packed(
                    local_weight
                )

                self.assertTrue(
                    torch.equal(actual["test_dense_weight"], expected_kernel)
                )
                self.assertEqual(actual[W.attn_qkv_s].stride(), expected_scale.stride())
                self.assertTrue(torch.equal(actual[W.attn_qkv_s], expected_scale))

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

    def test_checkpoint_qkv_load_tp_split_and_gemm(self):
        torch.manual_seed(1427)
        # Non-square QKV and distinct head scales expose transposed-axis errors;
        # tp > kv_heads also exercises KV replication without mocking splitters.
        for head_num, kv_heads, tp in ((8, 2, 2), (8, 1, 4)):
            head_dim, hidden = 128, 384
            source = {
                name: torch.randn((heads * head_dim, hidden), dtype=torch.bfloat16)
                * torch.arange(1, heads + 1).repeat_interleave(head_dim)[:, None]
                for name, heads in (("q", head_num), ("k", kv_heads), ("v", kv_heads))
            }
            original = AtomicWeight(
                W.attn_qkv_w,
                [CkptWeightInfo(name, identity) for name in ("q", "k", "v")],
                merge_qkv_hf,
            )
            loader = LoadQuantPerBlockFp8Weight(
                original, Fp8BlockWiseQuantConfig(), name=W.attn_qkv_w
            )
            tensor_source = Mock()
            tensor_source.load_tensor.side_effect = lambda name, dtype: [
                source[name].to(dtype)
            ]
            for rank in range(tp):
                with self.subTest(kv_heads=kv_heads, tp=tp, rank=rank):
                    config = SimpleNamespace(
                        tp_size=tp,
                        tp_rank=rank,
                        dp_size=1,
                        dp_rank=0,
                        ep_size=1,
                        ep_rank=0,
                        ffn_tp_size=tp,
                        ffn_tp_rank=rank,
                        head_num=head_num,
                        head_num_kv=kv_heads,
                        size_per_head=head_dim,
                        hidden_size=hidden,
                        moe_pure_tp_mode=False,
                        bit=8,
                        compute_dtype=torch.bfloat16,
                        merge_lora=False,
                        exported_device=SimpleNamespace(
                            maybe_rewrite_weight_by_key=lambda _, t, **kw: t
                        ),
                        use_swizzleA=False,
                    )
                    actual = loader.load(tensor_source, 0, "cuda", config)
                    q = source["q"].chunk(tp, dim=0)[rank]
                    kv_rank = rank if kv_heads >= tp else rank // (tp // kv_heads)
                    k = source["k"].chunk(min(tp, kv_heads), dim=0)[kv_rank]
                    v = source["v"].chunk(min(tp, kv_heads), dim=0)[kv_rank]
                    reference = torch.cat([q, k, v]).to(
                        device="cuda", dtype=torch.bfloat16
                    )
                    weight, scale = quant_weight_ue8m0_packed(reference)
                    self.assertTrue(torch.equal(actual[W.attn_qkv_w], weight))
                    self.assertTrue(torch.equal(actual[W.attn_qkv_s], scale))
                    inputs = torch.randn(
                        (7, hidden), device="cuda", dtype=torch.bfloat16
                    )
                    output = CudaFp8DeepGEMMLinear(
                        actual[W.attn_qkv_w], actual[W.attn_qkv_s]
                    )(inputs)
                    expected = inputs.float() @ reference.float().T
                    self.assertLess(
                        (output.float() - expected).norm() / expected.norm(), 0.06
                    )


class CudaFp8DeepGEMMLinearSM120Test(OnlineFp8LoaderTestBase, unittest.TestCase):
    def test_sm120(self):
        self.assertTrue(is_sm12x())
        self.assertTrue(has_deep_gemm())
        self.assertTrue(is_deep_gemm_e8m0_used())

    def test_sm120_deepgemm_eager_out_bias_and_cuda_graph_changed_input(self):
        if not torch.cuda.is_available() or not is_sm12x():
            self.skipTest("SM120 hardware gate requires an SM12x GPU")
        if not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM E8M0 must be active for packed SM120 FP8 test")
        from rtp_llm.models_py.modules.factory.linear import LinearFactory

        quant_config = init_quant_config("FP8_PER_BLOCK")
        for n, k in ((384, 256), (576, 256)):
            with self.subTest(n=n, k=k):
                raw_w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
                w_fp8, w_scale = quant_weight_ue8m0_packed(raw_w)
                bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
                linear = LinearFactory.create_linear(w_fp8, bias, w_scale, quant_config)
                self.assertIsInstance(linear, CudaFp8GEMMLinear)
                self.assertIsInstance(linear._deepgemm_linear, CudaFp8DeepGEMMLinear)
                for rows in (1, 3, 64, 65, 256):
                    with self.subTest(rows=rows):
                        activation = torch.randn(
                            (rows, k), dtype=torch.bfloat16, device="cuda"
                        )
                        out_buf = torch.empty(
                            (rows, n), dtype=torch.bfloat16, device="cuda"
                        )
                        eager = linear(activation, out=out_buf)
                        self.assertIs(eager, out_buf)
                        reference = (
                            activation.float() @ raw_w.float().t() + bias.float()
                        )
                        rel_l2 = (
                            (eager.float() - reference).norm()
                            / reference.norm().clamp_min(1e-10)
                        ).item()
                        self.assertLess(rel_l2, 0.06)

                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured = linear(activation)
                        activation.copy_(torch.randn_like(activation))
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(captured, linear(activation))

    def test_sm120_deepgemm_rejects_unaligned_int32_n_and_k(self):
        if not torch.cuda.is_available() or not is_sm12x():
            self.skipTest("SM120 hardware gate requires an SM12x GPU")
        if not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM E8M0 must be active for packed SM120 FP8 test")
        for n, k, pattern in (
            (130, 256, "N divisible by 8"),
            (128, 192, "K divisible by 128"),
            (128, 193, "K divisible by 128"),
        ):
            with self.subTest(n=n, k=k):
                w_fp8 = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device="cuda")
                w_scale = torch.ones(
                    (n, (k + 511) // 512), dtype=torch.int32, device="cuda"
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    CudaFp8DeepGEMMLinear(w_fp8, w_scale)

    def test_sm120_offset_bf16_input_view_eager_and_cuda_graph(self):
        if not torch.cuda.is_available() or not is_sm12x():
            self.skipTest("SM120 hardware gate requires an SM12x GPU")
        if not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM E8M0 must be active for packed SM120 FP8 test")
        raw_w = torch.randn((256, 1024), dtype=torch.bfloat16, device="cuda") * 0.05
        w_fp8, w_scale = quant_weight_ue8m0_packed(raw_w)
        linear = CudaFp8DeepGEMMLinear(w_fp8, w_scale)

        raw = torch.randn((4096 * 1024 + 1,), dtype=torch.bfloat16, device="cuda")
        offset_input = raw[1:].view(4096, 1024)
        self.assertTrue(offset_input.is_contiguous())
        self.assertNotEqual(offset_input.data_ptr() % 16, 0)

        with self.assertRaisesRegex(RuntimeError, "16-byte aligned"):
            sgl_per_token_group_quant_fp8(
                offset_input,
                group_size=128,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )

        eager = linear(offset_input)
        reference = offset_input.float() @ raw_w.float().t()
        rel_l2 = (
            (eager.float() - reference).norm() / reference.norm().clamp_min(1e-10)
        ).item()
        self.assertLess(rel_l2, 0.06)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = linear(offset_input)
        offset_input.copy_(torch.randn_like(offset_input))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, linear(offset_input))


class OnlineLinearAttentionTPTest(unittest.TestCase):
    def test_tp2_linear_attention_shards_preserve_weights_scales_and_gemm(self):
        torch.manual_seed(1427)
        linear_config = SimpleNamespace(
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        )
        for name, shape in (
            (W.linear_attn_out_w, (6144, 5120)),
            (W.linear_attn_qkvz_w, (256, 16384)),
        ):
            source = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            original = LinearAttnAtomicWeight(
                name,
                [CkptWeightInfo("weight", identity)],
                identity,
                linear_config,
            )
            loader = LoadQuantPerBlockFp8Weight(
                original, Fp8BlockWiseQuantConfig(), name=name
            )
            tensor_source = Mock()
            tensor_source.load_tensor.return_value = [source]
            device = SimpleNamespace(maybe_rewrite_weight_by_key=lambda _, t, **kw: t)
            for rank in range(2):
                with self.subTest(weight=name, tp_rank=rank):
                    config = SimpleNamespace(
                        tp_size=2,
                        tp_rank=rank,
                        dp_size=1,
                        ep_size=1,
                        compute_dtype=torch.bfloat16,
                        merge_lora=False,
                        exported_device=device,
                        use_swizzleA=False,
                    )
                    actual = loader.load(tensor_source, 0, "cuda", config)
                    if name == W.linear_attn_out_w:
                        shard = source.chunk(2, dim=0)[rank]
                    else:
                        shard = torch.cat(
                            [
                                part.chunk(2, dim=1)[rank]
                                for part in source.split(
                                    [2048, 2048, 6144, 6144], dim=1
                                )
                            ],
                            dim=1,
                        )
                    expected_w, expected_s = quant_weight_ue8m0_packed(
                        shard.T.contiguous()
                    )
                    self.assertTrue(torch.equal(actual[name], expected_w))
                    scale = actual[loader.scale.name]
                    self.assertEqual(scale.dtype, torch.int32)
                    self.assertEqual(scale.stride(0), 1)
                    self.assertTrue(torch.equal(scale, expected_s))
                    inputs = torch.randn(
                        (7, shard.shape[0]), device="cuda", dtype=torch.bfloat16
                    )
                    output = CudaFp8DeepGEMMLinear(actual[name], scale)(inputs)
                    reference = inputs.float() @ shard.float()
                    relative_l2 = (output.float() - reference).norm() / reference.norm()
                    self.assertLess(relative_l2, 0.06)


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
