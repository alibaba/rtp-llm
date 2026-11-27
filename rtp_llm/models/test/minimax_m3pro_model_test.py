import json
import os
import tempfile
import unittest
from unittest.mock import patch

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.py_config_modules import LoraConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import (
    _hf_architecture_2_ft,
    ensure_model_registered,
    get_lazy_model_module_path,
)
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.minimax_m3pro import (
    MiniMaxM3Pro,
    _validate_checkpoint_envelope,
)
from rtp_llm.models.minimax_m3pro_weights import MiniMaxM3ProWeight
from rtp_llm.ops import ProfilingDebugLoggingConfig


def _checkpoint_config():
    layers = 6
    return {
        "model_type": "minimax_m3_vl",
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "quantization_config": {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "attention_quant_algo": "FP8",
            "kv_cache_quant_algo": "FP8",
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
            "index_k_quant_type": "nvfp4",
        },
        "text_config": {
            "architectures": ["MiniMaxM3TinyForCausalLM"],
            "num_hidden_layers": layers,
            "moe_layer_freq": [0, 0, 0, 0, 1, 1],
            "scoring_func": "sigmoid",
            "use_routing_bias": True,
            "use_gemma_norm": True,
            "rope_position": "tail",
            "num_key_value_heads": 1,
            "num_attention_heads": 128,
            "head_dim": 256,
            "hidden_size": 7168,
            "vocab_size": 200064,
            "max_position_embeddings": 1000000,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "use_qk_norm": True,
            "num_local_experts": 384,
            "num_experts_per_tok": 4,
            "intermediate_size": 1536,
            "dense_intermediate_size": 18432,
            "n_shared_experts": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0,
            "rope_theta": 10000,
            "rotary_dim": 64,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 131072,
                "beta_slow": 1.0,
                "beta_fast": 32.0,
                "attention_factor": 1.0,
            },
            "dflash_config": {"mask_token_id": 200063},
            "dspark_target_layer_ids": [3, 4, 5],
            "dspark_markov_rank": 32,
            "sparse_attention_config": {
                "sparse_attention_freq": [1] * layers,
                "use_sparse_attention": True,
                "sparse_block_size": 16,
                "sparse_topk_blocks": 128,
                "sparse_score_type": "max",
                "sparse_enable_kv_share": True,
                "sparse_index_q4k4": True,
                "sparse_num_index_heads": 16,
                "sparse_index_dim": 128,
                "value_head_dim": 192,
                "sparse_enable_vo_rope": False,
                "sparse_kvshare_value_drop_rope_dim": True,
                "sparse_indexer_lookahead_num_layers": 2,
                "sparse_indexer_lookahead_start_layer": 2,
                "sparse_indexer_lookahead_source": "pre_ffn_norm",
                "sparse_index_compress_type": "softmax_pool",
                "sparse_index_compress_centroids": 4,
                "sparse_init_block": 1,
                "sparse_local_block": 8,
            },
        },
    }


def _write_checkpoint(path):
    with open(os.path.join(path, "config.json"), "w") as writer:
        json.dump(_checkpoint_config(), writer)
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as writer:
        json.dump(
            {"weight_map": {"language_model.layers.0.weight": "model-1.safetensors"}},
            writer,
        )


class MiniMaxM3ProModelTest(unittest.TestCase):
    def test_lazy_registration_is_explicitly_text_only(self):
        self.assertTrue(ensure_model_registered("minimax_m3pro"))
        self.assertEqual(
            get_lazy_model_module_path("minimax_m3pro"),
            "rtp_llm.models.minimax_m3pro",
        )
        self.assertNotIn(
            "MiniMaxM3SparseForConditionalGeneration", _hf_architecture_2_ft
        )

    def test_checkpoint_envelope(self):
        checkpoint = {
            "model_type": "minimax_m3_vl",
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
            "text_config": {"architectures": ["MiniMaxM3TinyForCausalLM"]},
        }
        _validate_checkpoint_envelope(checkpoint)
        for key, value in (
            ("model_type", "other"),
            ("architectures", ["OtherModel"]),
            ("text_config", {"architectures": ["OtherTextModel"]}),
        ):
            invalid = dict(checkpoint)
            invalid[key] = value
            with self.assertRaises(ValueError):
                _validate_checkpoint_envelope(invalid)

    def test_create_config_from_checkpoint_manifest(self):
        with tempfile.TemporaryDirectory() as ckpt_path:
            _write_checkpoint(ckpt_path)
            config = MiniMaxM3Pro._create_config(ckpt_path)
        self.assertEqual(config.ckpt_path, ckpt_path)
        self.assertEqual(config.model_type, "minimax_m3pro")
        self.assertEqual((config.num_layers, config.hidden_size), (6, 7168))
        self.assertEqual(config.moe_layer_index, [4, 5])
        self.assertEqual(config.m3pro_sparse_config["lookahead_layers"], 2)

    def test_factory_finalizes_quantization_and_kv_cache(self):
        with tempfile.TemporaryDirectory() as ckpt_path:
            _write_checkpoint(ckpt_path)
            args = ModelArgs()
            args.ckpt_path = ckpt_path
            args.tokenizer_path = ckpt_path
            args.model_type = "minimax_m3pro"
            kv_cache = KVCacheConfig()
            kv_cache.seq_size_per_block = 16
            kv_cache.kernel_seq_size_per_block = 16
            config = ModelFactory.create_model_config(
                args,
                LoraConfig(),
                kv_cache,
                ProfilingDebugLoggingConfig(),
            )
        self.assertIsNotNone(config.quant_config)
        self.assertEqual(config.attn_config.tokens_per_block, 16)
        self.assertEqual(config.attn_config.kernel_tokens_per_block, 16)
        self.assertEqual(len(config.kv_cache_spec_descs), 6)

    def test_runtime_uses_standard_weight_loading(self):
        model = MiniMaxM3Pro.__new__(MiniMaxM3Pro)
        for skip_python_model in (False, True):
            with self.subTest(skip_python_model=skip_python_model):
                with patch.object(BaseModel, "load") as base_load:
                    result = model.load(skip_python_model=skip_python_model)
                    base_load.assert_called_once_with(skip_python_model=skip_python_model)
                    self.assertIs(result, base_load.return_value)

    def test_weight_class_remains_available(self):
        self.assertIs(MiniMaxM3Pro.get_weight_cls(), MiniMaxM3ProWeight)


if __name__ == "__main__":
    unittest.main()
