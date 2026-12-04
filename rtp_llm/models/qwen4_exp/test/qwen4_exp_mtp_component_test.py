import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.config.qwen4_exp_config import Qwen4ModelConfig
from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Moe
from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models.qwen4_exp.qwen4_exp_mtp import Qwen4ExpMTP
from rtp_llm.models.qwen4_exp.test.config_fixture import qwen4_config
from rtp_llm.ops import (
    HybridAttentionType,
    KVCacheSpecType,
    ParallelismConfig,
    RopeStyle,
)
from rtp_llm.utils.model_weight import W


class Qwen4ExpMTPComponentTest(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(self._config()))
        self.config = Qwen4ExpMTP.create_config(self._temp_dir.name)

    def tearDown(self):
        self._temp_dir.cleanup()

    def test_target_and_draft_read_root_json_once_and_keep_configs_independent(self):
        configs = []
        for model in (Qwen4Exp, Qwen4ExpMTP):
            with (
                self.subTest(model=model.__name__),
                mock.patch("json.loads", wraps=json.loads) as parse,
            ):
                configs.append(model.create_config(self._temp_dir.name))
                self.assertEqual(parse.call_count, 1)
        target, draft = configs
        self.assertIs(type(target), Qwen4ModelConfig)
        self.assertIs(type(draft), Qwen4ModelConfig)
        self.assertEqual((target.num_layers, draft.num_layers), (48, 1))
        self.assertIsNot(target.attn_config, draft.attn_config)
        target.attn_config.rope_config.base = 123
        self.assertEqual(draft.attn_config.rope_config.base, 10_000_000)

    def test_shared_load_rejects_disabled_qsa_before_weight_loading(self):
        model = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
        model.model_config = self.config
        model.model_config._qwen4_indexer_head_dim = 0
        model.parallelism_config = ParallelismConfig()
        with (
            mock.patch.object(Qwen35Moe, "load") as parent_load,
            mock.patch("torch.version.hip", None),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "complete checkpoint PLE/QSA geometry"
            ):
                model.load()
        parent_load.assert_not_called()

    def test_draft_config_is_one_full_attention_layer_without_ple_or_graph(self):
        self.assertEqual(self.config.model_type, "qwen4_exp_mtp")
        self.assertEqual(self.config.num_layers, 1)
        self.assertEqual(self.config.moe_layer_index, [0])
        self.assertTrue(self.config.is_mtp)
        self.assertEqual(
            self.config.getMtpInputHiddenSize(),
            self.config.hc_mult * self.config.hidden_size,
        )
        self.assertEqual(
            self.config.hybrid_attention_config.hybrid_attention_types,
            [HybridAttentionType.NONE],
        )
        self.assertFalse(self.config.enable_qwen4_ple)
        self.assertEqual(self.config._qwen4_ple_layer_ids, [])
        self.assertTrue(self.config.enable_qwen4_qsa)
        self.assertTrue(self.config.attn_config.is_sparse)
        self.assertTrue(self.config.attn_config.use_sparse_gqa_fmha)
        self.assertFalse(self.config.mm_model_config.is_multimodal)
        self.assertEqual(self.config.attn_config.rope_config.style, RopeStyle.Base)
        self.assertEqual(self.config.attn_config.rope_config.base, 10_000_000)
        self.assertEqual(len(self.config.kv_cache_spec_descs), 1)
        self.assertEqual(len(self.config.kv_cache_spec_descs[0]), 3)
        self.assertEqual(
            self.config.kv_cache_spec_descs[0][0].cache_type,
            KVCacheSpecType.MHA,
        )
        self.assertEqual(
            [desc.tag for desc in self.config.kv_cache_spec_descs[0][1:]],
            [INDEXER_KV_TAG, INDEXER_STATE_TAG],
        )
        self.assertFalse(Qwen4ExpMTP.__new__(Qwen4ExpMTP).support_cuda_graph())

    def test_target_vocabulary_aliases_require_semantic_compatibility(self):
        draft = self.config
        target = Qwen4Exp.__new__(Qwen4Exp)
        target.parallelism_config = ParallelismConfig()
        target.model_config = SimpleNamespace(
            **{
                name: getattr(draft, name)
                for name in (
                    "vocab_size",
                    "hidden_size",
                    "data_type",
                    "enable_fp32_lm_head",
                    "enable_output_vocab_pruning",
                    "_qwen4_full_fp8_nvfp4",
                    "_qwen4_dense_storage",
                    "_qwen4_vocab_storage",
                )
            }
        )
        self.assertEqual(
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft),
            (W.embedding, W.lm_head),
        )
        target.parallelism_config.pp_size = 2
        target.parallelism_config.pp_rank = 1
        self.assertEqual(
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft),
            (W.lm_head,),
        )

        target.model_config.hidden_size += 1
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft)

        target.model_config.hidden_size = draft.hidden_size
        draft._qwen4_mtp_use_dedicated_embeddings = True
        with self.assertRaisesRegex(ValueError, "dedicated"):
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft)

        draft._qwen4_mtp_use_dedicated_embeddings = False
        target.model_config.enable_output_vocab_pruning = True
        with self.assertRaisesRegex(ValueError, "output-vocab pruning"):
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft)

        target.model_config.enable_output_vocab_pruning = False
        draft.enable_output_vocab_pruning = True
        with self.assertRaisesRegex(ValueError, "output-vocab pruning"):
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft)

    def test_source_bf16_vocabulary_aliases_do_not_request_fp8_scale(self):
        draft = self.config
        draft._qwen4_full_fp8_nvfp4 = True
        draft._qwen4_dense_storage = "source_bf16"
        target = Qwen4Exp.__new__(Qwen4Exp)
        target.parallelism_config = ParallelismConfig()
        target.model_config = SimpleNamespace(
            **{
                name: getattr(draft, name)
                for name in (
                    "vocab_size",
                    "hidden_size",
                    "data_type",
                    "enable_fp32_lm_head",
                    "enable_output_vocab_pruning",
                    "_qwen4_full_fp8_nvfp4",
                    "_qwen4_dense_storage",
                    "_qwen4_vocab_storage",
                )
            }
        )
        self.assertEqual(
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft),
            (W.embedding, W.lm_head),
        )
        draft._qwen4_dense_storage = "fp8"
        with self.assertRaisesRegex(ValueError, "matching dense storage"):
            Qwen4ExpMTP.speculative_weight_alias_names(target, draft)

    def test_rejects_nonfinal_target_hidden_source(self):
        config = self._config()
        config["text_config"]["mtp"]["mtp_use_hidden_state_from_layer"] = 17
        Path(self._temp_dir.name, "config.json").write_text(json.dumps(config))

        with self.assertRaisesRegex(ValueError, "final hidden state"):
            Qwen4ExpMTP.create_config(self._temp_dir.name)

    def test_draft_original_precision_does_not_change_target_config(self):
        for mode in ("source_bf16", "source_bf16_shared_vocab"):
            target = self._precision_config(Qwen4Exp, mode)
            draft = self._precision_config(Qwen4ExpMTP, mode)
            self.assertEqual(target._qwen4_dense_storage, "fp8")
            self.assertEqual(draft._qwen4_dense_storage, "source_bf16")
            self.assertEqual(draft._qwen4_mtp_dense_storage_mode, mode)
            self.assertEqual(
                draft._qwen4_vocab_storage,
                "fp8" if mode.endswith("shared_vocab") else "source_bf16",
            )

    def test_draft_original_vocab_loads_independently_and_shared_vocab_aliases_scales(
        self,
    ):
        from rtp_llm.utils.fp8_constants import FP8_STORAGE_SCALE_SUFFIX

        for mode in ("source_bf16", "source_bf16_shared_vocab"):
            draft = self._precision_config(Qwen4ExpMTP, mode)
            draft._qwen4_full_fp8_nvfp4 = True
            target = Qwen4Exp.__new__(Qwen4Exp)
            target.parallelism_config = ParallelismConfig()
            target.model_config = SimpleNamespace(
                **{
                    name: getattr(draft, name)
                    for name in (
                        "vocab_size",
                        "hidden_size",
                        "data_type",
                        "enable_fp32_lm_head",
                        "enable_output_vocab_pruning",
                        "_qwen4_full_fp8_nvfp4",
                    )
                },
                _qwen4_dense_storage="fp8",
                _qwen4_vocab_storage=None,
            )
            names = Qwen4ExpMTP.speculative_weight_alias_names(target, draft)
            if mode == "source_bf16":
                self.assertEqual(names, ())
            else:
                self.assertEqual(
                    names,
                    (
                        W.embedding,
                        W.lm_head,
                        W.embedding + FP8_STORAGE_SCALE_SUFFIX,
                        W.lm_head_s,
                    ),
                )
                target.parallelism_config.pp_size = 2
                target.parallelism_config.pp_rank = 1
                self.assertEqual(
                    Qwen4ExpMTP.speculative_weight_alias_names(target, draft),
                    (W.lm_head, W.lm_head_s),
                )
            target.model_config.hidden_size += 1
            with self.assertRaisesRegex(ValueError, "semantically incompatible"):
                Qwen4ExpMTP.speculative_weight_alias_names(target, draft)

    def test_invalid_draft_storage_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mtp_dense_storage"):
            self._precision_config(Qwen4ExpMTP, "dequantized_fp8")

    def _precision_config(self, model, mode):
        config = model.create_config(self._temp_dir.name)
        config._qwen4_fp8_source = True
        config.quantization = json.dumps(
            dict(
                method="modelopt_fp4",
                bits=4,
                group_size=16,
                is_quanted=False,
                model_recipe="qwen4_fp8_nvfp4",
                mtp_dense_storage=mode,
            )
        )
        model._configure_precision_recipe(config)
        return config

    @staticmethod
    def _config():
        config = qwen4_config()
        config["text_config"].update(
            mtp={
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1,
                "rope_theta": 10_000_000,
            },
            mtp_num_hidden_layers=1,
            mtp_use_dedicated_embeddings=False,
        )
        return config


if __name__ == "__main__":
    unittest.main()
