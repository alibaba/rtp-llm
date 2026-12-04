import json
import os
import tempfile
import unittest
from types import SimpleNamespace

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.models.kimi_k25.kimi_k25 import KimiK25
from rtp_llm.models.qwen3_next.qwen3_next import Qwen3Next, Qwen35Moe
from rtp_llm.models.qwen_v3_moe import Qwen3Moe
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.ops import MoeConfig, ParallelismConfig, RoleType


def _deepseek_text_config(n_shared_experts: int = 2) -> dict:
    return {
        "intermediate_size": 11008,
        "num_attention_heads": 32,
        "num_hidden_layers": 4,
        "vocab_size": 32000,
        "hidden_size": 4096,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "routed_scaling_factor": 2.5,
        "num_experts_per_tok": 6,
        "n_routed_experts": 64,
        "moe_intermediate_size": 1408,
        "n_shared_experts": n_shared_experts,
        "first_k_dense_replace": 1,
    }


def _assert_moe_config_is_constructible(
    test: unittest.TestCase, config, expected_n_shared_experts: int = 2
) -> None:
    adapter = MoEConfigAdapter(
        model_config=config,
        parallelism_config=ParallelismConfig(),
        moe_config=MoeConfig(),
    )
    test.assertEqual(adapter.moe_inter_dim, 1408)
    test.assertEqual(adapter.n_shared_experts, expected_n_shared_experts)
    test.assertEqual(adapter.route_scale, 2.5)


class MoeConfigPropagationTest(unittest.TestCase):
    def test_scheduler_prefill_batch_capacity_reaches_generic_moe(self):
        for configured_cap, expected_cap in ((0, 12288), (7000, 7000)):
            with self.subTest(configured_cap=configured_cap):
                model_config = ModelConfig()
                model_config.max_seq_len = 4096
                model_config.model_name = "test-model"
                scheduler_config = SimpleNamespace(
                    max_context_batch_size=3,
                    max_batch_tokens_size=configured_cap,
                    prefill_chunk_size=0,
                )
                engine_config = SimpleNamespace(
                    runtime_config=SimpleNamespace(
                        fifo_scheduler_config=scheduler_config,
                        model_name="",
                        use_batch_decode_scheduler=False,
                    ),
                    pd_sep_config=SimpleNamespace(role_type=RoleType.PREFILL),
                    parallelism_config=ParallelismConfig(),
                )

                ModelFactory.update_engine_config_from_model_config(
                    engine_config, model_config
                )
                adapter = MoEConfigAdapter(
                    model_config=model_config,
                    parallelism_config=ParallelismConfig(),
                    moe_config=MoeConfig(),
                )

                self.assertEqual(
                    model_config.moe_prefill_max_tokens_per_rank, expected_cap
                )
                self.assertEqual(adapter.prefill_max_tokens_per_rank, expected_cap)
                self.assertEqual(adapter.max_tokens_per_rank, expected_cap)

    def test_declared_prefill_capacity_reaches_adapter(self):
        config = ModelConfig()
        self.assertIsNone(config.moe_prefill_max_tokens_per_rank)
        config.max_seq_len = 4096
        moe_config = MoeConfig()
        moe_config.ll_num_max_token = 32
        for capacity, expected in ((None, 4096), (0, 0), (7000, 7000)):
            with self.subTest(capacity=capacity):
                config.moe_prefill_max_tokens_per_rank = capacity
                adapter = MoEConfigAdapter(
                    model_config=config,
                    parallelism_config=ParallelismConfig(),
                    moe_config=moe_config,
                )
                self.assertEqual(adapter.prefill_max_tokens_per_rank, expected)
                self.assertEqual(adapter.max_tokens_per_rank, max(32, expected))

    def test_declared_moe_w1_layout_reaches_adapter(self):
        config = ModelConfig()
        self.assertEqual(config.moe_w1_layout, "up_gate")
        for layout in ("gate_up", "up_gate"):
            with self.subTest(layout=layout):
                config.moe_w1_layout = layout
                adapter = MoEConfigAdapter(
                    model_config=config,
                    parallelism_config=ParallelismConfig(),
                    moe_config=MoeConfig(),
                )
                self.assertEqual(adapter.moe_w1_layout, layout)

    def test_physical_experts_must_partition_evenly_across_ep_ranks(self):
        config = ModelConfig()
        config.expert_num = 64
        parallelism = ParallelismConfig()
        parallelism.ep_size = 8
        for redundant in (0, 5, 8):
            with self.subTest(redundant=redundant):
                config.eplb_config.redundant_expert = redundant
                if redundant == 5:
                    with self.assertRaisesRegex(ValueError, "69.*divisible.*8"):
                        MoEConfigAdapter(config, parallelism, MoeConfig())
                else:
                    ranges = []
                    for rank in range(8):
                        parallelism.ep_rank = rank
                        adapter = MoEConfigAdapter(config, parallelism, MoeConfig())
                        ranges.extend(
                            range(adapter.local_expert_start, adapter.local_expert_end)
                        )
                    self.assertEqual(ranges, list(range(64 + redundant)))

    def _assert_independently_sized_qwen_shared_expert(
        self, config, model_cls, shared_width, routed_width, *, stacked=False
    ):
        del model_cls, stacked
        config.hidden_size = 8
        parallelism_config = ParallelismConfig()
        adapter = MoEConfigAdapter(
            model_config=config,
            parallelism_config=parallelism_config,
            moe_config=MoeConfig(),
        )

        has_shared = shared_width > 0
        self.assertEqual(config.moe_style, 2 if has_shared else 1)
        self.assertEqual(config.n_shared_experts, int(has_shared))
        self.assertEqual(adapter.n_shared_experts, int(has_shared))
        self.assertEqual(config.inter_size, shared_width)
        self.assertEqual(config.moe_inter_size, routed_width)
        self.assertEqual(adapter.moe_inter_dim, routed_width)

    def test_deepseek_v2_propagates_moe_dimensions(self):
        with tempfile.TemporaryDirectory() as ckpt_path:
            with open(os.path.join(ckpt_path, "config.json"), "w") as writer:
                json.dump(_deepseek_text_config(), writer)
            config = ModelConfig()
            DeepSeekV2._from_hf(config, ckpt_path)

        self.assertEqual(config.moe_inter_size, 1408)
        self.assertEqual(config.n_shared_experts, 2)
        self.assertEqual(config.inter_size, 2816)
        _assert_moe_config_is_constructible(self, config)

    def test_kimi_k25_propagates_moe_dimensions(self):
        config = ModelConfig()
        KimiK25._populate_text_config(config, _deepseek_text_config())

        self.assertEqual(config.moe_inter_size, 1408)
        self.assertEqual(config.n_shared_experts, 2)
        self.assertEqual(config.inter_size, 2816)
        _assert_moe_config_is_constructible(self, config)

    def test_deepseek_v2_routed_only_config_is_constructible(self):
        with tempfile.TemporaryDirectory() as ckpt_path:
            with open(os.path.join(ckpt_path, "config.json"), "w") as writer:
                json.dump(_deepseek_text_config(n_shared_experts=0), writer)
            config = ModelConfig()
            DeepSeekV2._from_hf(config, ckpt_path)

        self.assertEqual(config.moe_style, 1)
        self.assertEqual(config.n_shared_experts, 0)
        self.assertEqual(config.inter_size, 0)
        self.assertEqual(config.dense_inter_size, 11008)
        _assert_moe_config_is_constructible(self, config, 0)

    def test_routed_only_param_count_keeps_preceding_dense_layers(self):
        with tempfile.TemporaryDirectory() as ckpt_path:
            with open(os.path.join(ckpt_path, "config.json"), "w") as writer:
                json.dump(_deepseek_text_config(n_shared_experts=0), writer)
            config = ModelConfig()
            DeepSeekV2._from_hf(config, ckpt_path)

        moe_layer_count = len(config.moe_layer_index)
        dense_layer_count = config.num_layers - moe_layer_count
        ffn_w_count = 3 if config.isGatedActivation() else 2
        expected_moe_weights = (
            moe_layer_count
            * config.moe_inter_size
            * config.hidden_size
            * ffn_w_count
            * config.expert_num
        )
        self.assertEqual(
            config.moe_weight_param_count(moe_layer_count), expected_moe_weights
        )

        count_with_dense_layers = config.layer_weight_param_count(
            config.num_layers, moe_layer_count
        )
        config.dense_inter_size = 0
        count_without_dense_layers = config.layer_weight_param_count(
            config.num_layers, moe_layer_count
        )
        self.assertEqual(
            count_with_dense_layers - count_without_dense_layers,
            dense_layer_count * 11008 * config.hidden_size * ffn_w_count,
        )

    def test_kimi_k25_routed_only_config_is_constructible(self):
        config = ModelConfig()
        KimiK25._populate_text_config(config, _deepseek_text_config(n_shared_experts=0))

        self.assertEqual(config.moe_style, 1)
        self.assertEqual(config.n_shared_experts, 0)
        self.assertEqual(config.inter_size, 0)
        self.assertEqual(config.dense_inter_size, 11008)
        _assert_moe_config_is_constructible(self, config, 0)

    def test_qwen3_next_propagates_independently_sized_shared_expert(self):
        config = ModelConfig()
        config.num_layers = 2
        Qwen3Next._parse_moe_config(
            {
                "num_experts_per_tok": 8,
                "num_experts": 512,
                "moe_intermediate_size": 768,
                "shared_expert_intermediate_size": 2048,
                "decoder_sparse_step": 1,
            },
            config,
        )

        self._assert_independently_sized_qwen_shared_expert(
            config, Qwen3Next, 2048, 768
        )

    def test_qwen35_propagates_independently_sized_shared_expert(self):
        config = ModelConfig()
        config.num_layers = 2
        Qwen35Moe._parse_moe_config(
            {
                "num_experts_per_tok": 8,
                "num_experts": 256,
                "moe_intermediate_size": 768,
                "shared_expert_intermediate_size": 2048,
                "decoder_sparse_step": 1,
            },
            config,
        )

        for stacked in (False, True):
            with self.subTest(stacked=stacked):
                self._assert_independently_sized_qwen_shared_expert(
                    config, Qwen35Moe, 2048, 768, stacked=stacked
                )

    def test_qwen3_moe_propagates_independently_sized_shared_expert(self):
        config = ModelConfig()
        config.num_layers = 2
        Qwen3Moe.load_moe_config(
            config,
            {
                "num_experts_per_tok": 4,
                "num_experts": 60,
                "moe_intermediate_size": 1408,
                "shared_expert_intermediate_size": 5632,
                "decoder_sparse_step": 1,
            },
        )

        self._assert_independently_sized_qwen_shared_expert(
            config, Qwen3Moe, 5632, 1408
        )

    def test_qwen_routed_only_checkpoint_has_no_shared_expert_lookups(self):
        for model_cls in (Qwen3Moe, Qwen3Next, Qwen35Moe):
            for shared_width in (None, 0):
                with self.subTest(model=model_cls.__name__, shared_width=shared_width):
                    config = ModelConfig()
                    config.num_layers = 1
                    hf_config = {
                        "num_experts_per_tok": 1,
                        "num_experts": 2,
                        "moe_intermediate_size": 16,
                        "decoder_sparse_step": 1,
                    }
                    if shared_width is not None:
                        hf_config["shared_expert_intermediate_size"] = shared_width
                    if model_cls is Qwen3Moe:
                        model_cls.load_moe_config(config, hf_config)
                    else:
                        model_cls._parse_moe_config(hf_config, config)
                    layouts = (False, True) if model_cls is Qwen35Moe else (False,)
                    for stacked in layouts:
                        self._assert_independently_sized_qwen_shared_expert(
                            config, model_cls, 0, 16, stacked=stacked
                        )


if __name__ == "__main__":
    unittest.main()
