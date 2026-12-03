import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
from rtp_llm.ops import ActivationType, ParallelismConfig


class GeluProjection(nn.Identity):
    def forward_with_bias_gelu(self, x):
        return torch.nn.functional.gelu(x)


class DenseMLPParallelismTest(unittest.TestCase):
    def test_fused_activation_passes_supplied_scales_to_down_projection(self):
        mlp = self.make_mlp(ActivationType.Swiglu, 1)
        mlp._fuse_silu_quant = True
        mlp.down_proj = nn.Identity()
        mlp.down_proj.scale_ue8m0 = True
        mlp.down_proj.supports_fused_silu_quant = False
        output = torch.ones(1, 2)
        mlp.down_proj.forward = Mock(return_value=output)
        quant = torch.zeros(1, 2).to(torch.float8_e4m3fn)
        scales = torch.ones(1, 1, dtype=torch.int32)
        with patch(
            "rtp_llm.models_py.modules.hybrid.dense_mlp.silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd",
            return_value=(quant, scales),
            create=True,
        ):
            self.assertIs(mlp(torch.ones(1, 4)), output)
        args, kwargs = mlp.down_proj.forward.call_args
        self.assertIs(args[0], quant)
        self.assertIs(kwargs["input_scales"], scales)

    def test_ue8m0_fused_silu_quant_enabled_for_k_multiple_of_128_including_tp4(self):
        from rtp_llm.models_py.modules.hybrid import dense_mlp as dense_mlp_mod
        from rtp_llm.utils.model_weight import W

        class FakeFp8GEMMLinear(nn.Module):
            def __init__(self, k: int):
                super().__init__()
                self.K = k
                self.N = 5120
                self.scale_ue8m0 = True

        class FakeLinearFactory:
            def __init__(self, k: int):
                self._k = k

            def create_merged_linear(self, *args, **kwargs):
                return GeluProjection()

            def create_linear_from_weights(self, *args, **kwargs):
                return FakeFp8GEMMLinear(self._k)

        pc = ParallelismConfig()
        pc.tp_size = 4
        pc.ffn_tp_size = 4
        pc.ep_size = 1
        dummy_weights = {
            W.ffn_w1: torch.empty(1),
            W.ffn_w3: torch.empty(1),
            W.ffn_w2: torch.empty(1),
        }

        # K=4352 (Qwen3.5 TP=4: 17408/4), K=8704 (TP=2), K=17408 (TP=1) must fuse; 4353 must not.
        for k, expected in ((4352, True), (8704, True), (17408, True), (4353, False)):
            with (
                self.subTest(k=k),
                patch.object(dense_mlp_mod, "CudaFp8GEMMLinear", FakeFp8GEMMLinear),
                patch(
                    "rtp_llm.models_py.utils.fuse_config.fuse_kernels_enabled",
                    return_value=True,
                ),
            ):
                mlp = DenseMLP(
                    ActivationType.Swiglu,
                    pc,
                    dummy_weights,
                    quant_config=None,
                    linear_factory=FakeLinearFactory(k),
                )
                self.assertEqual(mlp._fuse_silu_quant, expected)

    def make_mlp(self, activation, tp_size):
        # Exercise the actual forward with CPU projections: only the collective
        # is mocked, so no process group or GPU is needed for this contract.
        mlp = DenseMLP.__new__(DenseMLP)
        nn.Module.__init__(mlp)
        mlp.parallelism_config = ParallelismConfig()
        mlp.parallelism_config.tp_size = tp_size
        mlp.parallelism_config.ffn_tp_size = tp_size
        mlp.parallelism_config.ep_size = 1
        mlp.activation_type = activation
        mlp.is_gated = activation == ActivationType.Swiglu
        mlp.up_proj = GeluProjection()
        down = nn.Identity()
        down.supports_fused_silu_quant = False
        mlp.down_proj = down
        mlp.act_fn = nn.SiLU()
        mlp._fuse_kernels_enabled = True
        mlp._fuse_silu_quant = False
        return mlp

    def test_sharded_outputs_use_tp_collective(self):
        x = torch.tensor([[-1.0, 0.0, 1.0, 2.0]])
        for activation in (ActivationType.Gelu, ActivationType.Swiglu):
            with self.subTest(activation=activation):
                mlp = self.make_mlp(activation, 2)
                local = mlp(x, skip_allreduce=True)
                with patch(
                    "rtp_llm.models_py.modules.hybrid.dense_mlp.all_reduce",
                    side_effect=lambda output, group: output * 2,
                ) as reduce:
                    torch.testing.assert_close(mlp(x), local * 2)
                reduce.assert_called_once()
                self.assertIs(reduce.call_args.kwargs["group"], Group.TP)

    def test_single_rank_and_deferred_reduction_do_not_communicate(self):
        x = torch.ones(1, 4)
        for activation in (ActivationType.Gelu, ActivationType.Swiglu):
            for tp_size, skip in ((1, False), (2, True)):
                with self.subTest(activation=activation, tp_size=tp_size, skip=skip):
                    mlp = self.make_mlp(activation, tp_size)
                    with patch(
                        "rtp_llm.models_py.modules.hybrid.dense_mlp.all_reduce"
                    ) as reduce:
                        output = mlp(x, skip_allreduce=skip)
                    reduce.assert_not_called()
                    self.assertEqual(output.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
