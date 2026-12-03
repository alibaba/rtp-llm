import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_loader.tensor_source import DatabaseTensorSource, TensorCollector
from rtp_llm.models.deepseek_v2 import (
    DeepSeekV2,
    DeepSeekV2Weight,
    PackedIndexerWeight,
)
from rtp_llm.ops import (
    DataType,
    HWKernelConfig,
    IndexerKvCacheFormat,
    KVCacheConfig,
    KvCacheDataType,
    ParallelismConfig,
)
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W


def _glm5_config_json() -> dict:
    return {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "attention_bias": False,
        "dtype": "bfloat16",
        "first_k_dense_replace": 3,
        "hidden_act": "silu",
        "hidden_size": 6144,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_topk": 2048,
        "indexer_rope_interleave": True,
        "intermediate_size": 12288,
        "kv_lora_rank": 512,
        "max_position_embeddings": 202752,
        "model_type": "glm_moe_dsa",
        "moe_intermediate_size": 2048,
        "moe_layer_freq": 1,
        "n_group": 1,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_attention_heads": 64,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 78,
        "num_key_value_heads": 64,
        "num_nextn_predict_layers": 0,
        "q_lora_rank": 2048,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "partial_rotary_factor": 1.0,
            "rope_theta": 8000000.0,
            "rope_type": "default",
        },
        "routed_scaling_factor": 2.5,
        "v_head_dim": 256,
        "vocab_size": 154880,
    }


class GlmIndexerWeightTest(unittest.TestCase):
    def test_glm5_indexer_layernorm_eps_and_precision_config(self):
        cfg_json = _glm5_config_json()
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_json, f)
            config = DeepSeekV2._create_config(tmpdir)
            config.model_type = "glm_5"
            self.assertAlmostEqual(config.layernorm_eps, 1e-5)
            self.assertAlmostEqual(config.indexer_layernorm_eps, 1e-6)
            self.assertEqual(config.config_dtype, "bfloat16")
            self.assertFalse(config.attn_config.rope_config.is_neox_style)
            self.assertFalse(config.attn_config.rope_config.indexer_is_neox_style)

            for quant_method in ("FP8_PER_BLOCK_NO_MOE", "MODELOPT_FP4"):
                for mxfp8_mqa in (False, True):
                    with (
                        patch("torch.cuda.is_available", return_value=True),
                        patch(
                            "rtp_llm.utils.dsa_indexing.mqa_uses_mxfp8",
                            return_value=mxfp8_mqa,
                        ),
                    ):
                        expected_idx_fmt = (
                            IndexerKvCacheFormat.MXFP8
                            if mxfp8_mqa
                            else IndexerKvCacheFormat.FP8
                        )
                        fp8_cfg = DeepSeekV2._create_config(tmpdir)
                        fp8_cfg.model_type = "glm_5"
                        fp8_cfg.quantization = quant_method
                        kv_fp8 = KVCacheConfig()
                        kv_fp8.fp8_kv_cache = 1
                        fp8_cfg.init_precision_config(kv_fp8, None)
                        self.assertEqual(
                            fp8_cfg.attn_config.kv_cache_dtype, KvCacheDataType.FP8
                        )
                        self.assertEqual(
                            fp8_cfg.attn_config.indexer_kv_cache_format,
                            expected_idx_fmt,
                        )

                        nvfp4_cfg = DeepSeekV2._create_config(tmpdir)
                        nvfp4_cfg.model_type = "glm_5"
                        nvfp4_cfg.quantization = quant_method
                        kv_nvfp4 = KVCacheConfig()
                        kv_nvfp4.nvfp4_kv_cache = 1
                        nvfp4_cfg.init_precision_config(kv_nvfp4, None)
                        self.assertEqual(nvfp4_cfg.data_type, DataType.TYPE_BF16)
                        self.assertEqual(
                            nvfp4_cfg.attn_config.kv_cache_dtype,
                            KvCacheDataType.NVFP4,
                        )
                        self.assertEqual(
                            nvfp4_cfg.attn_config.indexer_kv_cache_format,
                            expected_idx_fmt,
                        )

            # Without CUDA, mqa_uses_mxfp8() returns False so indexer_kv_cache_format defaults to FP8.
            from rtp_llm.utils.dsa_indexing import mqa_uses_mxfp8

            mqa_uses_mxfp8.cache_clear()
            try:
                with patch("torch.cuda.is_available", return_value=False):
                    cpu_cfg = DeepSeekV2._create_config(tmpdir)
                    cpu_cfg.init_precision_config(KVCacheConfig(), "bf16")
                    self.assertEqual(
                        cpu_cfg.attn_config.indexer_kv_cache_format,
                        IndexerKvCacheFormat.FP8,
                    )
            finally:
                mqa_uses_mxfp8.cache_clear()

            # Sparse models with layer_compress_ratios (e.g. DeepSeek-V4) keep FP8
            # indexer format and cannot opt into the shared NVFP4 KV cache layout.
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch(
                    "rtp_llm.utils.dsa_indexing.mqa_uses_mxfp8",
                    return_value=True,
                ),
            ):
                dsv4_like = DeepSeekV2._create_config(tmpdir)
                dsv4_like.attn_config.layer_compress_ratios = [4] * dsv4_like.num_layers
                dsv4_like.init_precision_config(KVCacheConfig(), "bf16")
                self.assertEqual(
                    dsv4_like.attn_config.indexer_kv_cache_format,
                    IndexerKvCacheFormat.FP8,
                )
                kv_nvfp4 = KVCacheConfig()
                kv_nvfp4.nvfp4_kv_cache = 1
                with self.assertRaisesRegex(ValueError, "shared-DSA sparse MLA model"):
                    dsv4_like.init_precision_config(kv_nvfp4, "bf16")

            # Conflicting KV cache flags and unsupported modes must fail fast.
            kv_fp8_nvfp4 = KVCacheConfig()
            kv_fp8_nvfp4.nvfp4_kv_cache = 1
            kv_fp8_nvfp4.fp8_kv_cache = 1
            with self.assertRaisesRegex(ValueError, "FP8_KV_CACHE"):
                DeepSeekV2._create_config(tmpdir).init_precision_config(
                    kv_fp8_nvfp4, "bf16"
                )

            kv_int8_nvfp4 = KVCacheConfig()
            kv_int8_nvfp4.nvfp4_kv_cache = 1
            kv_int8_nvfp4.int8_kv_cache = 1
            with self.assertRaisesRegex(ValueError, "INT8_KV_CACHE"):
                DeepSeekV2._create_config(tmpdir).init_precision_config(
                    kv_int8_nvfp4, "bf16"
                )

            kv_nvfp4 = KVCacheConfig()
            kv_nvfp4.nvfp4_kv_cache = 1
            mha_cfg = DeepSeekV2._create_config(tmpdir)
            mha_cfg.mla_ops_type = "MHA"
            with self.assertRaisesRegex(ValueError, "MlaOpsType.MHA"):
                mha_cfg.init_precision_config(kv_nvfp4, "bf16")

            with self.assertRaisesRegex(ValueError, "requires BF16"):
                DeepSeekV2._create_config(tmpdir).init_precision_config(kv_nvfp4, "fp16")

            non_mla = ModelConfig()
            non_mla.ckpt_path = tmpdir
            non_mla.config_dtype = "bfloat16"
            with self.assertRaisesRegex(ValueError, "shared-DSA sparse MLA model"):
                non_mla.init_precision_config(kv_nvfp4, "bf16")

        # Non-sparse DeepSeek configs must also fall back to "dtype" when "torch_dtype" is absent.
        dense_cfg_json = dict(cfg_json)
        dense_cfg_json["architectures"] = ["DeepseekV3ForCausalLM"]
        dense_cfg_json.pop("index_topk")
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(dense_cfg_json, f)
            dense_cfg = DeepSeekV2._create_config(tmpdir)
            self.assertEqual(dense_cfg.config_dtype, "bfloat16")

    def test_packed_indexer_weight_safetensors_scale_decoding(self):
        cfg_json = {
            "architectures": ["GlmMoeDsaForCausalLM"],
            "dtype": "bfloat16",
            "first_k_dense_replace": 1,
            "hidden_act": "silu",
            "hidden_size": 384,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "index_topk": 64,
            "indexer_types": ["full"],
            "intermediate_size": 512,
            "kv_lora_rank": 256,
            "max_position_embeddings": 4096,
            "model_type": "glm_moe_dsa",
            "moe_intermediate_size": 256,
            "moe_layer_freq": 1,
            "n_group": 1,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_attention_heads": 4,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 1,
            "num_key_value_heads": 4,
            "q_lora_rank": 256,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "rms_norm_eps": 1e-5,
            "routed_scaling_factor": 1.0,
            "v_head_dim": 64,
            "vocab_size": 1024,
        }
        gen = torch.Generator().manual_seed(91)
        raw_wk = torch.randn(128, 384, generator=gen).to(torch.float8_e4m3fn)
        gate = torch.randn(32, 384, generator=gen).bfloat16()
        cases = [
            (
                None,
                ".weight_scale_inv",
                torch.float32,
                torch.tensor([[0.01567, 0.02453, 0.03591]], dtype=torch.float32),
                torch.tensor([[0.01567, 0.02453, 0.03591]], dtype=torch.float64),
            ),
            (
                "ue8m0",
                ".scale",
                torch.float8_e8m0fnu,
                torch.tensor([[120, 125, 129]], dtype=torch.uint8),
                torch.tensor([[2.0**-7, 2.0**-2, 2.0**2]], dtype=torch.float64),
            ),
        ]
        for (
            scale_fmt,
            scale_suffix,
            scale_dtype,
            stored_scale,
            expected_scale_f64,
        ) in cases:
            with self.subTest(scale_fmt=scale_fmt), tempfile.TemporaryDirectory() as tmpdir:
                with open(os.path.join(tmpdir, "config.json"), "w") as f:
                    json.dump(cfg_json, f)
                model_cfg = DeepSeekV2._create_config(tmpdir)
                model_cfg.model_type = "glm_5"
                model_cfg.quant_config = Fp8BlockWiseQuantConfig(
                    bits=8, group_size=128, is_quanted=True, scale_fmt=scale_fmt
                )
                deploy_info = DeepSeekV2Weight(
                    model_cfg, ParallelismConfig(), HWKernelConfig(), KVCacheConfig()
                )
                layer0_weights = deploy_info._get_hf_layer_weight_info(0)
                packed = next(
                    w for w in layer0_weights if w.name == W.mla_indexer_k_gate_w
                )
                self.assertIsInstance(packed, PackedIndexerWeight)
                self.assertEqual(
                    [cw.data_type for cw in packed.weights],
                    [torch.float8_e4m3fn, scale_dtype, torch.float32],
                )

                tensors = {
                    "model.layers.0.self_attn.indexer.wk.weight": raw_wk,
                    f"model.layers.0.self_attn.indexer.wk{scale_suffix}": stored_scale,
                    "model.layers.0.self_attn.indexer.weights_proj.weight": gate,
                }
                save_file(tensors, os.path.join(tmpdir, "indexer.safetensors"))

                expected_wk = torch.cat(
                    [
                        block.double() * s
                        for block, s in zip(
                            raw_wk.split(128, dim=1), expected_scale_f64[0]
                        )
                    ],
                    dim=1,
                ).bfloat16()

                database = CkptDatabase(tmpdir)
                try:
                    load_cfg = deploy_info.create_load_config(torch.bfloat16, database)
                    res_file = packed._load_raw_tensor(
                        DatabaseTensorSource(database), 0, "cpu", load_cfg
                    )[W.mla_indexer_k_gate_w]

                    collector = TensorCollector(set(tensors.keys()), database=database)
                    for k, v in tensors.items():
                        collector.store_tensor(k, v)
                    res_col = packed._load_raw_tensor(collector, 0, "cpu", load_cfg)[
                        W.mla_indexer_k_gate_w
                    ]
                finally:
                    for ckpt_file in database.pretrain_file_list:
                        ckpt_file.close_safetensor_handle()

                for result in (res_file, res_col):
                    self.assertEqual(result.dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(result[:128], expected_wk))
                    self.assertTrue(torch.equal(result[128:], gate))


if __name__ == "__main__":
    unittest.main()
