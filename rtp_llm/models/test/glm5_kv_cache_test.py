import json
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import Mock, patch

from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig, build_model_config
from rtp_llm.models.deepseek_v2 import DeepSeekV2, DeepSeekV2Weight
from rtp_llm.models.glm5 import Glm5, Glm5Mtp, Glm5MtpWeight, Glm5Weight
from rtp_llm.ops import (
    HWKernelConfig,
    KVCacheConfig,
    KvCacheDataType,
    ParallelismConfig,
    ProfilingDebugLoggingConfig,
)
from rtp_llm.utils.model_weight import W


class Glm5KVCacheTest(TestCase):
    def config(self, model_type="glm_5", is_mtp=False):
        config = ModelConfig()
        config.model_type = model_type
        config.num_layers = 6
        config.attn_config.use_mla = True
        config.attn_config.is_sparse = True
        config.attn_config.indexer_head_dim = 128
        config.attn_config.tokens_per_block = 64
        config.index_topk_pattern = "FFSSFS"
        config.is_mtp = is_mtp
        return config

    def tags(self, config):
        model_cls = Glm5 if config.model_type == "glm_5" else DeepSeekV2
        model_cls._post_build_model_config(config)
        return [[desc.tag for desc in layer] for layer in config.kv_cache_spec_descs]

    def test_glm_model_and_mtp_use_separate_weight_loaders(self):
        self.assertIs(DeepSeekV2.get_weight_cls(), DeepSeekV2Weight)
        self.assertIs(Glm5.get_weight_cls(), Glm5Weight)
        self.assertIs(Glm5Mtp.get_weight_cls(), Glm5MtpWeight)

    def test_offline_fp8_key_and_gate_preserve_checkpoint_precisions(self):
        import torch

        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        from rtp_llm.model_loader.weight_module import AtomicWeight
        from rtp_llm.utils.model_weight import CkptWeightInfo, transpose

        loader = Glm5Weight.__new__(Glm5Weight)
        loader.model_config = self.config()
        loader.model_config.indexer_types = ["full"] * loader.model_config.num_layers
        loader._quant_config = Fp8BlockWiseQuantConfig(is_quanted=True)
        source_gate = AtomicWeight(
            W.mla_indexer_weights_proj_w,
            [CkptWeightInfo("gate")],
            transpose,
            data_type=torch.float32,
        )
        with patch.object(
            DeepSeekV2Weight, "_get_hf_layer_weight_info", return_value=[source_gate]
        ):
            weights = {w.name: w for w in loader._get_hf_layer_weight_info(0)}
        gate = torch.tensor([[1.001, -1.0], [0.25, -0.0123]])
        source = Mock()
        values = {
            "gate": gate,
            "model.layers.0.self_attn.indexer.wk.weight": torch.ones(128, 256),
            "model.layers.0.self_attn.indexer.wk.weight_scale_inv": torch.tensor(
                [[0.25, 2.0]]
            ),
        }
        source.load_tensor.side_effect = lambda name, dtype: [values[name].to(dtype)]
        for name, expected in (
            (
                W.mla_indexer_k_bf16_w,
                torch.tensor([0.25, 2.0], dtype=torch.bfloat16)
                .repeat_interleave(128)
                .expand(128, -1),
            ),
            (W.mla_indexer_weights_proj_w, gate.T),
        ):
            actual = weights[name]._load_raw_tensor(source, 0, "cpu", Mock())[name]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_mtp_shares_only_compatible_full_checkpoint_weights(self):
        shared = (W.embedding, W.lm_head)
        owner = Mock(merge_lora=True)
        load_config = owner.model_weights_loader.get_load_config.return_value
        for field, target_value, draft_value, merged_lora, expected in (
            ("output_vocab_ids", [1, 3, 5], [1, 3, 5], False, shared),
            ("output_vocab_ids", [1, 3, 5], [1, 3, 5], True, ()),
            ("output_vocab_ids", [1, 3, 5], [1, 5, 3], False, ()),
            ("model_type", "deepseek_v3", "glm_5_mtp", False, ()),
            ("mtp_layer_offset", 0, 0, False, ()),
            ("ckpt_path", "/tmp/glm5", "/tmp/other", False, ()),
            ("vocab_size", 256, 257, False, ()),
            ("hidden_size", 128, 129, False, ()),
            ("data_type", "bf16", "fp16", False, ()),
            ("tie_word_embeddings", False, True, False, ()),
            ("enable_fp32_lm_head", True, False, False, ()),
            ("enable_output_vocab_pruning", True, False, False, ()),
            ("enable_output_vocab_pruning", False, True, False, ()),
            ("normalize_lm_head_weight", True, False, False, ()),
            ("normalize_lm_head_weight", True, True, False, ()),
            ("logit_scale", 0.5, 1.0, False, ()),
            ("logit_scale", 0.5, 0.5, False, ()),
        ):
            with self.subTest(field=field, draft=draft_value, merged_lora=merged_lora):
                target = self.config()
                draft = self.config("glm_5_mtp", is_mtp=True)
                target.ckpt_path = draft.ckpt_path = "/tmp/glm5"
                draft.mtp_layer_offset = 78
                setattr(target, field, target_value)
                setattr(draft, field, draft_value)
                owner.model_config = target
                load_config.merge_lora = merged_lora
                self.assertEqual(
                    Glm5Mtp.speculative_weight_alias_names(owner, draft), expected
                )

    def test_checkpoint_architecture_controls_layer_sharing(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 78,
                        "num_nextn_predict_layers": 1,
                        "index_topk_pattern": "FFSSFS",
                        "swiglu_limit": 7.0,
                    }
                )
            )
            with patch.object(DeepSeekV2, "_create_config", return_value=self.config()):
                config = Glm5._create_config(directory)
            self.assertEqual(config.index_topk_pattern, "FFSSFS")
            self.assertEqual(config.swiglu_limit, 7.0)
            with patch.object(DeepSeekV2, "_create_config", return_value=self.config()):
                mtp = Glm5Mtp._create_config(directory)
            self.assertEqual(mtp.mtp_layer_offset, 78)
            self.assertEqual(mtp.num_layers, 1)
            self.assertTrue(mtp.is_mtp)

    def test_shared_first_layer_is_rejected(self):
        config = self.config()
        config.index_topk_pattern = "SFFFFF"
        with self.assertRaisesRegex(ValueError, "layer 0"):
            self.tags(config)

    def test_pd_topology_contains_only_written_indexer_keys(self):
        config = self.config()
        expected = [
            ["default", "indexer_kv"],
            ["default", "indexer_kv"],
            ["default"],
            ["default"],
            ["default", "indexer_kv"],
            ["default"],
        ]
        self.assertEqual(self.tags(config), expected)
        self.assertEqual(self.tags(config), expected)  # Post-build is idempotent.

    def test_loop_second_pass_owns_only_a_tail_mla_cache(self):
        from rtp_llm.ops import (
            CacheGroupType,
            CpBlockMappingMode,
            CpBlockSliceMode,
            KVCacheSpecType,
        )

        for block_tokens, tail_blocks in ((32, 5), (64, 3), (128, 2)):
            with self.subTest(block_tokens=block_tokens):
                config = self.config()
                config.num_layers = 78
                config.index_topk_pattern = None
                config.index_topk_freq = 4
                config.index_skip_topk_offset = 3
                config.moe_layer_index = list(range(3, 78))
                config._glm5_loop_layer_range = (26, 54)
                config.attn_config.tokens_per_block = block_tokens
                config.attn_config.kv_cache_dtype = KvCacheDataType.FP8

                settings = KVCacheConfig()
                self.assertEqual(settings.dsa_prefill_layout, -1)
                # ModelFactory applies runtime cache settings before building specs.
                Glm5._apply_kv_cache_config(config, settings)
                self.assertEqual(settings.dsa_prefill_layout, -1)

                tags = self.tags(config)
                self.assertEqual(config.num_layers, 106)
                self.assertEqual(config.attn_config.sliding_window, 128)
                self.assertEqual(tags[26], ["default", "indexer_kv"])
                self.assertEqual(tags[27], ["default"])
                self.assertEqual(tags[54:82], [["loop_swa_kv"]] * 28)
                self.assertEqual(tags[82], ["default", "indexer_kv"])
                self.assertEqual(sum("default" in layer for layer in tags), 78)
                self.assertEqual(sum("indexer_kv" in layer for layer in tags), 21)
                for (swa,) in config.kv_cache_spec_descs[54:82]:
                    self.assertEqual(swa.cache_type, KVCacheSpecType.MLA)
                    self.assertEqual(swa.group_type, CacheGroupType.SWA)
                    self.assertEqual(swa.cp.mapping, CpBlockMappingMode.NONE)
                    self.assertEqual(swa.cp.slice, CpBlockSliceMode.NONE)
                    self.assertFalse(swa.cp.scale_seq_size)
                    self.assertEqual(swa.tail.active_tail_blocks, tail_blocks)
                    self.assertTrue(swa.reuse.enable_prefix_reuse)
                self.assertEqual(self.tags(config), tags)

                descs = config.kv_cache_spec_descs
                descs[54] = descs[26]
                config.kv_cache_spec_descs = descs
                with self.assertRaisesRegex(ValueError, "Pass 2"):
                    self.tags(config)

    def test_loop_metadata_accepts_default_kv_for_frontend_and_vit(self):
        config = self.config()
        config.num_layers = 78
        config.index_topk_pattern = None
        config.index_topk_freq = 4
        config.index_skip_topk_offset = 3
        config.moe_layer_index = list(range(3, 78))
        config._glm5_loop_layer_range = (26, 54)
        self.assertEqual(config.attn_config.kv_cache_dtype, KvCacheDataType.BASE)

        # Frontend and standalone ViT resolve model metadata without language KV.
        Glm5._apply_kv_cache_config(config, KVCacheConfig())
        with patch.object(Glm5, "_create_config", return_value=config):
            inspected = Glm5.create_config("checkpoint-metadata-only")
        self.assertIs(inspected, config)
        self.assertEqual(config.attn_config.kv_cache_dtype, KvCacheDataType.BASE)
        self.assertEqual(config.num_layers, 106)
        self.assertEqual(self.tags(config)[54:82], [["loop_swa_kv"]] * 28)

    def test_sparse_v32_frontend_and_language_backend_share_cache_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ModelArgs()
            args.model_type = "glm_5"
            args.ckpt_path = args.tokenizer_path = directory
            for loop in (False, True):
                with self.subTest(loop=loop):
                    seeds = []
                    for fp8 in (False, True):
                        config = self.config()
                        if loop:
                            config.num_layers = 78
                            config.index_topk_pattern = None
                            config.index_topk_freq = 4
                            config.index_skip_topk_offset = 3
                            config.moe_layer_index = list(range(3, 78))
                            config._glm5_loop_layer_range = (26, 54)
                        config.attn_config.kv_lora_rank = 512
                        config.attn_config.rope_head_dim = 64
                        config.cache_key_hash_seed = 91
                        settings = KVCacheConfig()
                        settings.fp8_kv_cache = fp8
                        build_model_config(
                            config, args, settings, ProfilingDebugLoggingConfig()
                        )
                        self.assertEqual(
                            config.attn_config.kv_cache_dtype,
                            KvCacheDataType.FP8 if fp8 else KvCacheDataType.BASE,
                        )
                        self.assertTrue(config.attn_config.mla_fp8_power_of_two_scales)
                        self.assertEqual(config.cache_key_hash_seed, 91)
                        seeds.append(config.effective_cache_key_hash_seed)
                    self.assertEqual(seeds[0], seeds[1])
                    self.assertNotEqual(seeds[0], 91)

    def test_ordinary_glm5_keeps_automatic_prefill_host_placement(self):
        settings = KVCacheConfig()
        Glm5._apply_kv_cache_config(self.config(), settings)
        self.assertEqual(settings.dsa_prefill_layout, -1)

    def test_mtp_owns_indexer_even_with_shared_target_pattern(self):
        self.assertEqual(
            self.tags(self.config(is_mtp=True)),
            [["default", "indexer_kv"]] * 6,
        )

    def test_generic_sparse_mla_topology_is_preserved(self):
        self.assertEqual(
            self.tags(self.config(model_type="deepseek_v3")),
            [["default", "indexer_kv"]] * 6,
        )

    def test_weight_descriptors_follow_attention_sparse_configuration(self):
        indexer_weights = {
            W.mla_indexer_qb_w,
            W.mla_indexer_k_w,
            W.mla_indexer_k_norm_w,
            W.mla_indexer_k_norm_b,
            W.mla_indexer_weights_proj_w,
        }
        for model_type, sparse, mtp, indexer_layers in (
            ("deepseek_v3", False, False, set()),
            ("deepseek_v3", True, False, set(range(6))),
            ("glm_5", False, False, set()),
            ("glm_5", True, False, {0, 1, 4}),
            ("glm_5", True, True, set(range(6))),
        ):
            with self.subTest(model_type=model_type, sparse=sparse, mtp=mtp):
                config = self.config(model_type, mtp)
                config.hidden_size = 256
                config.inter_size = 512
                config.attn_config.head_num = 2
                config.attn_config.is_sparse = sparse
                weight_cls = Glm5Weight if model_type == "glm_5" else DeepSeekV2Weight
                weights = weight_cls(
                    config, ParallelismConfig(), HWKernelConfig(), KVCacheConfig()
                )
                for layer in range(config.num_layers):
                    names = {
                        weight.name
                        for weight in weights._get_hf_layer_weight_info(layer)
                    }
                    self.assertEqual(
                        names & indexer_weights,
                        indexer_weights if layer in indexer_layers else set(),
                    )


if __name__ == "__main__":
    main()
