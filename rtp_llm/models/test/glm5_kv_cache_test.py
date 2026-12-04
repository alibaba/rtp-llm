import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.models.glm5 import Glm5, Glm5Mtp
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

    def test_mtp_shares_only_compatible_full_checkpoint_weights(self):
        shared = (W.embedding, W.lm_head)
        # Use a real attribute object with a NewModelLoader-like placeholder
        # that does not expose legacy get_load_config().
        owner = SimpleNamespace(
            model_config=None,
            merge_lora=True,
            model_weights_loader=object(),
        )
        def config(
            *,
            draft=False,
            model_type=None,
            ckpt_path="/tmp/glm5",
            mtp_layer_offset=78,
            output_vocab_ids=(),
            lora_infos=None,
            vocab_size=256,
            hidden_size=128,
            data_type="bf16",
            tie_word_embeddings=False,
            enable_fp32_lm_head=True,
            enable_output_vocab_pruning=False,
            normalize_lm_head_weight=False,
            logit_scale=1.0
        ):
            cfg = self.config(
                model_type or ("glm_5_mtp" if draft else "glm_5"), is_mtp=draft
            )
            cfg.ckpt_path = ckpt_path
            cfg.mtp_layer_offset = mtp_layer_offset
            cfg.output_vocab_ids = list(output_vocab_ids)
            cfg.lora_infos = {} if lora_infos is None else dict(lora_infos)
            cfg.vocab_size = vocab_size
            cfg.hidden_size = hidden_size
            cfg.data_type = data_type
            cfg.tie_word_embeddings = tie_word_embeddings
            cfg.enable_fp32_lm_head = enable_fp32_lm_head
            cfg.enable_output_vocab_pruning = enable_output_vocab_pruning
            cfg.normalize_lm_head_weight = normalize_lm_head_weight
            cfg.logit_scale = logit_scale
            return cfg

        for target_opts, draft_opts, merge_lora, expected in (
            (
                dict(output_vocab_ids=[1, 3, 5]),
                dict(output_vocab_ids=[1, 3, 5]),
                True,
                shared,
            ),
            (dict(lora_infos={"a": "/tmp/lora"}), {}, True, ()),
            (dict(lora_infos={"a": "/tmp/lora"}), {}, False, shared),
            (
                dict(lora_infos={"a": "/tmp/lora1", "b": "/tmp/lora2"}),
                {},
                True,
                shared,
            ),
            (
                dict(output_vocab_ids=[1, 3, 5]),
                dict(output_vocab_ids=[1, 5, 3]),
                True,
                (),
            ),
            (dict(model_type="deepseek_v3"), {}, True, ()),
            ({}, dict(mtp_layer_offset=0), True, ()),
            ({}, dict(ckpt_path="/tmp/other"), True, ()),
            ({}, dict(vocab_size=257), True, ()),
            ({}, dict(hidden_size=129), True, ()),
            ({}, dict(data_type="fp16"), True, ()),
            ({}, dict(tie_word_embeddings=True), True, ()),
            ({}, dict(enable_fp32_lm_head=False), True, ()),
            (dict(enable_output_vocab_pruning=True), {}, True, ()),
            ({}, dict(enable_output_vocab_pruning=True), True, ()),
            (dict(normalize_lm_head_weight=True), {}, True, ()),
            (
                dict(normalize_lm_head_weight=True),
                dict(normalize_lm_head_weight=True),
                True,
                (),
            ),
            (dict(logit_scale=0.5), {}, True, ()),
            (dict(logit_scale=0.5), dict(logit_scale=0.5), True, ()),
        ):
            with self.subTest(
                target=target_opts, draft=draft_opts, merge_lora=merge_lora
            ):
                target = config(**target_opts)
                draft = config(draft=True, **draft_opts)
                owner.model_config = target
                owner.merge_lora = merge_lora
                self.assertEqual(
                    Glm5Mtp.speculative_weight_alias_names(owner, draft), expected
                )
        from rtp_llm.models_py.module_base import BorrowedParameterOwnerMixin
        from rtp_llm.models_py.new_models.glm5.language import Glm5MTPForCausalLM

        self.assertTrue(issubclass(Glm5MTPForCausalLM, BorrowedParameterOwnerMixin))
        self.assertTrue(set(shared).issubset(Glm5MTPForCausalLM.runtime_parameter_paths))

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


if __name__ == "__main__":
    main()
