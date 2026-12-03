import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.strategy import (
    glm54_source_fp32 as source,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import (
    chunked_layer as plans,
)


class SourceScaleExecutorTest(unittest.TestCase):
    def executor(self, ep_size=1):
        executor = object.__new__(source.Glm54SourceFp32Executor)
        executor.ep_size = ep_size
        executor.is_decode = True
        executor.decode_capacity = 4
        executor.prefill_capacity = 2
        executor.kernel = mock.Mock(side_effect=lambda x, ids, weights: x * 2)
        return executor

    def payload(self, rows):
        return SimpleNamespace(
            expert_x=torch.arange(rows * 8, dtype=torch.float32).reshape(rows, 8),
            expert_topk_ids=torch.zeros((rows, 2), dtype=torch.int32),
            expert_topk_weights=torch.ones((rows, 2), dtype=torch.float32),
        )

    def run_forward(self, executor, payload):
        return executor.execute(
            payload, "swiglu", None, None, False, None
        ).fused_expert_output

    def test_decode_role_startup_prefill_chunks_beyond_decode_capacity(self):
        executor = self.executor()
        payload = self.payload(7)
        with mock.patch.object(
            plans, "moe_decode_forward", return_value=False
        ), mock.patch.object(plans, "planned_moe_tokens", return_value=None):
            output = self.run_forward(executor, payload)
        torch.testing.assert_close(output, payload.expert_x * 2)
        self.assertEqual(
            [call.args[0].shape[0] for call in executor.kernel.call_args_list],
            [2, 2, 2, 1],
        )

    def test_decode_uses_fixed_capacity_and_trims_padding(self):
        executor = self.executor()
        payload = self.payload(1)
        with mock.patch.object(plans, "moe_decode_forward", return_value=True):
            output = self.run_forward(executor, payload)
        torch.testing.assert_close(output, payload.expert_x * 2)
        x, ids, weights = executor.kernel.call_args.args
        self.assertEqual(x.shape[0], 4)
        self.assertTrue(torch.equal(ids[1:], torch.full_like(ids[1:], -1)))
        self.assertEqual(weights[1:].count_nonzero().item(), 0)

    def test_empty_rank_participates_in_every_prefill_collective(self):
        executor = self.executor(4)
        with mock.patch.object(
            plans, "moe_decode_forward", return_value=False
        ), mock.patch.object(
            plans, "planned_moe_tokens", return_value=5
        ), mock.patch.object(
            source, "all_gather", side_effect=lambda x, _: torch.cat([x] * 4)
        ) as gather, mock.patch.object(
            source, "reduce_scatter", side_effect=lambda x, _: x[: x.shape[0] // 4]
        ) as scatter:
            output = self.run_forward(executor, self.payload(0))
        self.assertEqual(tuple(output.shape), (0, 8))
        self.assertEqual(gather.call_count, 9)
        self.assertEqual(scatter.call_count, 3)
        self.assertEqual(
            [call.args[0].shape[0] for call in executor.kernel.call_args_list],
            [8, 8, 4],
        )

    def test_missing_ep_plan_fails_before_collectives(self):
        executor = self.executor(4)
        with mock.patch.object(
            plans, "moe_decode_forward", return_value=False
        ), mock.patch.object(
            plans, "planned_moe_tokens", return_value=None
        ), mock.patch.object(
            source, "all_gather"
        ) as gather:
            with self.assertRaisesRegex(RuntimeError, "synchronized token plan"):
                self.run_forward(executor, self.payload(1))
        gather.assert_not_called()

    def test_oversized_decode_fails_before_kernel(self):
        executor = self.executor()
        with mock.patch.object(plans, "moe_decode_forward", return_value=True):
            with self.assertRaisesRegex(ValueError, "fixed communication capacity"):
                self.run_forward(executor, self.payload(5))
        executor.kernel.assert_not_called()

    def test_explicit_recipe_preserves_original_quant_config(self):
        from rtp_llm.config.quant_config import (
            Fp8BlockWiseQuantConfig,
            resolve_fp8_moe_recipe,
        )

        original = Fp8BlockWiseQuantConfig(skip_moe=True)
        original.glm54_source_fp32_linear = True
        selected = resolve_fp8_moe_recipe(original, source.STRATEGY)
        self.assertIsNot(selected, original)
        self.assertFalse(selected.skip_moe)
        self.assertTrue(selected.glm54_source_fp32_linear)
        self.assertTrue(original.skip_moe)
        self.assertIs(resolve_fp8_moe_recipe(original, "auto"), original)

    def test_loader_preserves_original_expert_scales(self):
        from rtp_llm.model_loader.per_block_fp8_quant_weight import (
            CompositeWeight,
            PerBlockFp8Weight,
        )
        from rtp_llm.utils.model_weight import W

        for key, scale_key in ((W.moe_w1, W.moe_s1), (W.moe_w2, W.moe_s2)):
            with self.subTest(weight=key):
                loader = object.__new__(PerBlockFp8Weight)
                loader.kernel = SimpleNamespace(name=key)
                loader.scale = SimpleNamespace(name=scale_key)
                loader.quant_config = SimpleNamespace(glm54_source_fp32_linear=True)
                weights = torch.zeros((2, 256, 256), dtype=torch.float8_e4m3fn)
                scales = (
                    torch.tensor([1.25, 1.375, 1.625, 1.875])
                    .reshape(1, 2, 2)
                    .expand(2, -1, -1)
                    .clone()
                )
                packed = {key: weights, scale_key: scales}
                config = SimpleNamespace(moe_strategy=source.STRATEGY)
                with mock.patch.object(
                    CompositeWeight, "_postprocess", return_value=packed
                ), mock.patch(
                    "rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel.requant_weight_ue8m0",
                    side_effect=AssertionError("source scales must not be requantized"),
                ):
                    result = loader._postprocess(packed, "cpu", config)
                self.assertIs(result[key], weights)
                self.assertIs(result[scale_key], scales)
                torch.testing.assert_close(result[scale_key], scales, rtol=0, atol=0)

    def test_loader_rejects_non_original_scale_format(self):
        from rtp_llm.model_loader.per_block_fp8_quant_weight import (
            CompositeWeight,
            PerBlockFp8Weight,
        )
        from rtp_llm.utils.model_weight import W

        loader = object.__new__(PerBlockFp8Weight)
        loader.kernel = SimpleNamespace(name=W.moe_w1)
        loader.scale = SimpleNamespace(name=W.moe_s1)
        loader.quant_config = SimpleNamespace(glm54_source_fp32_linear=True)
        packed = {
            W.moe_w1: torch.zeros((2, 256, 256), dtype=torch.float8_e4m3fn),
            W.moe_s1: torch.ones((2, 2, 2), dtype=torch.int32),
        }
        with mock.patch.object(CompositeWeight, "_postprocess", return_value=packed):
            with self.assertRaisesRegex(ValueError, "original E4M3/F32"):
                loader._postprocess(
                    packed, "cpu", SimpleNamespace(moe_strategy=source.STRATEGY)
                )

    def test_candidate_selection_checks_speculation_and_cp_topology(self):
        from rtp_llm.ops import RoleType

        model = SimpleNamespace(
            model_type="glm_5", data_type="bf16", gen_num_per_cycle=0
        )
        parallel = SimpleNamespace(
            tp_size=1,
            pp_size=1,
            role_type=RoleType.DECODE,
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: False),
        )
        config = SimpleNamespace(
            model_config=model,
            parallelism_config=parallel,
            moe_strategy=source.STRATEGY,
            moe_quant_method="FP8_PER_BLOCK",
            quant_config=SimpleNamespace(glm54_source_fp32_linear=True),
            dp_size=4,
            ep_size=4,
            has_redundant_experts=False,
            swiglu_limit=0,
            moe_w1_layout="up_gate",
            enable_cuda_graph=True,
            max_generate_batch_size=4,
        )
        strategy = source.CudaGlm54SourceFp32Strategy()
        self.assertTrue(strategy.can_handle(config))
        model.gen_num_per_cycle = 5
        self.assertTrue(strategy.can_handle(config))
        model.model_type = "glm_5_mtp"
        self.assertTrue(strategy.can_handle(config))
        model.model_type = "glm_5"
        model.gen_num_per_cycle = -1
        self.assertFalse(strategy.can_handle(config))
        model.gen_num_per_cycle = 0
        config.moe_strategy = "mega_moe_fp8_se"
        self.assertFalse(strategy.can_handle(config))
        config.moe_strategy = source.STRATEGY
        config.enable_cuda_graph = False
        config.dp_size = 1
        parallel.tp_size = 4
        parallel.role_type = RoleType.PREFILL
        parallel.prefill_cp_config.is_enabled = lambda: True
        parallel.get_attn_tp_size = lambda: 1
        parallel.get_ffn_tp_size = lambda: 1
        self.assertTrue(strategy.can_handle(config))
        parallel.get_attn_tp_size = lambda: 4
        self.assertFalse(strategy.can_handle(config))
        parallel.get_attn_tp_size = lambda: 1
        parallel.get_ffn_tp_size = lambda: 4
        self.assertFalse(strategy.can_handle(config))
        parallel.get_ffn_tp_size = lambda: 1
        parallel.role_type = RoleType.DECODE
        self.assertFalse(strategy.can_handle(config))

    def test_verify_capacity_reserves_five_candidates_and_target_token(self):
        for model_type, expected in (("glm_5", 24), ("glm_5_mtp", 4)):
            config = SimpleNamespace(
                max_generate_batch_size=4,
                model_config=SimpleNamespace(
                    model_type=model_type, gen_num_per_cycle=5
                ),
            )
            self.assertEqual(source.source_decode_capacity(config), expected)
        executor = self.executor()
        executor.decode_capacity = 24
        payload = self.payload(6)
        with mock.patch.object(plans, "moe_decode_forward", return_value=True):
            output = self.run_forward(executor, payload)
        self.assertEqual(executor.kernel.call_args.args[0].shape[0], 24)
        torch.testing.assert_close(output, payload.expert_x * 2)


if __name__ == "__main__":
    unittest.main()
