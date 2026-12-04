"""ERNIE-5.5 registration, config, KV cache, and weight-descriptor tests.

Uses a synthetic mini ERNIE-5.5 config with both layer types (H=128, D=-2),
one dense layer, a latent MoE, and one ECHO MTP depth, matching the released
``baidu/ERNIE-5.5-Flash-Base`` checkpoint schema.
"""

import json
import os
import tempfile
import unittest
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models.ernie55 import Ernie55, Ernie55Mtp, Ernie55MtpWeight, Ernie55Weight
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W

def _mini_config(num_layers: int = 6) -> dict:
    ratios = [128, -2, 128, -2, 128, -2] + [-2]  # + 1 ECHO MTP depth
    return {
        "architectures": ["Ernie5_5_MoeForCausalLM"],
        "model_type": "ernie5_5_moe",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "add_full_attention_sink_bias": True,
        "bos_token_id": 1,
        "compress_ratios": ratios[:num_layers] + [-2],
        "compress_rope_theta": 160000.0,
        "csa_dense_mode": True,
        "eos_token_id": [2, 8],
        "first_k_dense_replace": 1,
        "gated_attn_act": "sigmoid",
        "gated_attn_use_q_lora": True,
        "gated_linear_unit": True,
        "hc_eps": 1e-06,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "head_dim": 512,
        "hidden_act": "situ",
        "hidden_size": 4096,
        "hybrid_mla_attention": "mqa_dsa",
        "hybrid_mla_kv_lora_rank": 512,
        "hybrid_mla_num_attention_heads": 64,
        "hybrid_mla_num_key_value_heads": 64,
        "hybrid_mla_q_lora_rank": 1024,
        "hybrid_mla_qk_nope_head_dim": 192,
        "hybrid_mla_qk_rope_head_dim": 64,
        "hybrid_mla_v_head_dim": 256,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 2048,
        "intermediate_size": 14336,
        "kv_lora_rank": 512,
        "latent_moe_use_norm": True,
        "max_position_embeddings": 1048576,
        "moe_group_experts": False,
        "moe_intermediate_size": 2048,
        "moe_latent_size": 2048,
        "moe_layer_freq": 1,
        "moe_shared_expert_gate": False,
        "moe_split_feature_routing": True,
        "moe_token_dispatcher_type": "deepep",
        "mtp_shared_last_layer": True,
        "multimax": "lm_head",
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 10,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 1,
        "num_nextn_predict_layers": 1,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "pad_token_id": 0,
        "q_lora_rank": 1024,
        "qk_nope_head_dim": 448,
        "qk_norm_type": "per_head",
        "qk_pos_emb_head_dim": 64,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-06,
        "rope_interleave": True,
        "rope_scaling": {
            "beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 65536, "type": "yarn",
        },
        "rope_theta": 8000000,
        "routed_scaling_factor": 3.0,
        "routed_scaling_factor_learnable": True,
        "scoring_func": "sigmoid",
        "sliding_window": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_attn_merger": True,
        "use_gated_attn": True,
        "use_vha_attention": True,
        "vocab_size": 201216,
    }

def _write_config(tmpdir: str, config: dict) -> str:
    path = os.path.join(tmpdir, "config.json")
    with open(path, "w") as f:
        f.write(json.dumps(config))
    return path

def _is_ernie_fp8_weight(w) -> bool:
    from rtp_llm.model_loader.per_block_fp8_quant_weight import (Ernie55PerBlockFp8Weight,)
    match w:
        case Ernie55PerBlockFp8Weight():
            return True
        case _:
            return False

class Ernie55ConfigTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.config = _mini_config()

    def test_create_config(self):
        _write_config(self._tmp.name, self.config)
        config = Ernie55._create_config(self._tmp.name)
        self.assertEqual(config.num_layers, 6)
        self.assertEqual(config.hidden_size, 4096)
        self.assertEqual(config.vocab_size, 201216)
        self.assertEqual(config.attn_config.head_num, 64)
        self.assertEqual(config.attn_config.size_per_head, 512)
        self.assertEqual(config.attn_config.rope_head_dim, 64)
        self.assertEqual(config.attn_config.o_groups, 8)
        self.assertEqual(config.attn_config.sliding_window, 128)
        self.assertEqual(config.attn_config.layer_compress_ratios, [128, -2, 128, -2, 128, -2])
        self.assertEqual(config.expert_num, 512)
        self.assertEqual(config.moe_k, 10)
        self.assertEqual(config.moe_inter_size, 2048)
        self.assertEqual(config.n_shared_experts, 1)
        self.assertEqual(config.moe_layer_index, [1, 2, 3, 4, 5])
        self.assertEqual(config.hc_mult, 4)
        self.assertEqual(config.hc_sinkhorn_iters, 20)
        ernie = config.ernie55_config
        self.assertEqual(ernie["moe_latent_size"], 2048)
        self.assertTrue(ernie["latent_moe_use_norm"])
        self.assertTrue(ernie["moe_split_feature_routing"])
        self.assertEqual(ernie["hybrid_mla_kv_lora_rank"], 512)
        self.assertEqual(ernie["hybrid_mla_qk_nope_head_dim"], 192)
        self.assertEqual(ernie["hybrid_mla_v_head_dim"], 256)
        self.assertEqual(ernie["num_nextn_predict_layers"], 1)
        self.assertTrue(ernie["mtp_shared_last_layer"])
        self.assertEqual(ernie["mtp_compress_ratios"], [-2])
        self.assertEqual(ernie["hidden_act"], "situ")
        self.assertEqual(ernie["activation_situ_beta"], 4.0)
        self.assertEqual(ernie["activation_situ_linear_beta"], 25.0)
        self.assertEqual(config.special_tokens.bos_token_id, 1)
        self.assertEqual(config.special_tokens.eos_token_id, 2)
        self.assertEqual(ernie["extra_eos_token_ids"], [8])
        self.assertEqual(config.attn_config.compress_rope_theta, 160000.0)
        self.assertEqual(config.attn_config.rope_config.base, 8000000)
        self.assertEqual(config.attn_config.rope_config.scale, 16)

    def test_mtp_config(self):
        _write_config(self._tmp.name, self.config)
        config = Ernie55Mtp._create_config(self._tmp.name)
        self.assertEqual(config.num_layers, 1)
        self.assertEqual(config.attn_config.layer_compress_ratios, [-2])
        self.assertEqual(config.moe_layer_index, [0])
        self.assertEqual(config.ernie55_config["first_k_dense_replace"], 0)
        self.assertTrue(config.is_mtp)
        self.assertEqual(config.ernie55_config["mtp_layer_prefix"], 6)
        self.assertEqual(config.hc_mult * config.hidden_size, 16384)
        dense_cfg = dict(self.config)
        dense_cfg["use_dense_mtp"] = True
        _write_config(self._tmp.name, dense_cfg)
        dense_mtp = Ernie55Mtp._create_config(self._tmp.name)
        self.assertEqual(dense_mtp.moe_layer_index, [])
        self.assertEqual(dense_mtp.ernie55_config["first_k_dense_replace"], 1)

    def test_factory_registration(self):
        # lazy registration resolves the module and finds the model class
        from rtp_llm.model_factory_register import ModelDict
        self.assertEqual(ModelDict.get_ft_model_type_by_hf_architectures("Ernie5_5_MoeForCausalLM"), "ernie5_5",)
        cls = ModelFactory.get_model_cls("ernie5_5_moe")
        self.assertIs(cls, Ernie55)
        cls = ModelFactory.get_model_cls("ernie5_5_mtp")
        self.assertIs(cls, Ernie55Mtp)

class Ernie55WeightInfoTest(unittest.TestCase):

    def _build_weight(self, config):
        weight = Ernie55Weight(config, ParallelismConfig(), HWKernelConfig(), KVCacheConfig(),)
        # Layer-0 attention set is all-H in the mini config; meta only needs
        # the (empty) ckpt key set.
        weight._process_meta({}, set())
        return weight

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config())
        self.config = Ernie55._create_config(self._tmp.name)

    def test_all_ernie_weights_have_tp_strategy(self):
        ernie_keys = (
            W.ernie_attn_q_down_w, W.ernie_attn_q_down_s, W.ernie_attn_q_up_w, W.ernie_attn_q_up_s, W.ernie_attn_kv_w,
            W.ernie_attn_kv_s, W.ernie_attn_q_norm, W.ernie_attn_kv_norm, W.ernie_attn_sink, W.ernie_compressor_wkv,
            W.ernie_compressor_wgate, W.ernie_compressor_norm, W.ernie_compressor_ape, W.ernie_attn_gate_w,
            W.ernie_attn_gate_s, W.ernie_vha_u, W.ernie_vha_v, W.ernie_attn_ogroup_w, W.ernie_attn_ogroup_s,
            W.ernie_attn_o_w, W.ernie_attn_o_s, W.ernie_attn_q_a_w, W.ernie_attn_q_a_s, W.ernie_attn_q_b_w,
            W.ernie_attn_q_b_s, W.ernie_attn_qa_norm, W.ernie_attn_kv_a_w, W.ernie_attn_kv_a_s, W.ernie_attn_kv_b_w,
            W.ernie_attn_kv_b_s, W.ernie_attn_kva_norm, W.ernie_attn_softmax_offset, W.ernie_indexer_wq_b_w,
            W.ernie_indexer_wq_b_s, W.ernie_indexer_wk, W.ernie_indexer_k_norm_w, W.ernie_indexer_k_norm_b,
            W.ernie_indexer_weights_proj_w, W.ernie_hc_attn_alpha_pre, W.ernie_hc_attn_alpha_post,
            W.ernie_hc_attn_alpha_res, W.ernie_hc_attn_bias, W.ernie_hc_attn_mapping, W.ernie_hc_ffn_alpha_pre,
            W.ernie_hc_ffn_alpha_post, W.ernie_hc_ffn_alpha_res, W.ernie_hc_ffn_bias, W.ernie_hc_ffn_mapping,
            W.ernie_router_w, W.ernie_router_w1, W.ernie_router_bias, W.ernie_router_rho, W.ernie_moe_fc1_latent_w,
            W.ernie_moe_fc1_latent_s, W.ernie_moe_fc2_latent_w, W.ernie_moe_fc2_latent_s, W.ernie_moe_latent_norm,
            W.ernie_routed_w1_w, W.ernie_routed_w1_s, W.ernie_routed_w2_w, W.ernie_routed_w2_s, W.ernie_routed_w3_w,
            W.ernie_routed_w3_s, W.ernie_shared_w1_w, W.ernie_shared_w1_s, W.ernie_shared_w2_w, W.ernie_shared_w2_s,
            W.ernie_shared_w3_w, W.ernie_shared_w3_s, W.ernie_hc_head_base, W.ernie_hc_head_fn, W.ernie_hc_head_scale,
            W.ernie_multimax_ranges, W.ernie_multimax_ts, W.ernie_ffn_w1_w, W.ernie_ffn_w1_s, W.ernie_ffn_w2_w,
            W.ernie_ffn_w2_s, W.ernie_ffn_w3_w, W.ernie_ffn_w3_s, W.ernie_mtp_enorm, W.ernie_mtp_hnorm,
            W.ernie_mtp_shared_head_norm, W.ernie_mtp_e_proj_w, W.ernie_mtp_e_proj_s, W.ernie_mtp_h_proj_w,
            W.ernie_mtp_h_proj_s, W.ernie_mtp_hc_head_base, W.ernie_mtp_hc_head_fn, W.ernie_mtp_hc_head_scale,
        )
        self.assertGreaterEqual(len(ernie_keys), 90)
        missing = [k for k in ernie_keys if k not in W.gpt_style_tp_strategy]
        self.assertEqual(missing, [], f"missing gpt_style_tp_strategy entries: {missing}")

    def test_fp8_quant_dispatch_is_unique(self):
        """Every ERNIE FP8 weight resolves to exactly one quant class
        (Ernie55PerBlockFp8Weight); the base PerBlockFp8Weight must stay out
        of contention, otherwise loading fails with "fit too many
        valid_classes" (seen on the real-engine bring-up)."""
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        quant = Fp8BlockWiseQuantConfig(is_quanted=True)
        for is_mtp, weight in (
            (False, self._build_weight(self.config)),
            (
                True,
                Ernie55MtpWeight(
                    Ernie55Mtp._create_config(self._tmp.name), ParallelismConfig(), HWKernelConfig(), KVCacheConfig(),
                ),
            ),
        ):
            if is_mtp:
                weight._process_meta({}, set())
            info = weight.get_weight_info().to_quant_weight_info(quant)
            fp8 = [w for layer in info.layer_weights for w in layer if _is_ernie_fp8_weight(w)]
            self.assertTrue(fp8, type(weight).__name__)
            names = {w.name for w in fp8}
            self.assertIn(W.ernie_attn_o_w, names)

class Ernie55KvCacheSpecTest(unittest.TestCase):
    """Pool topology for the eager paged path (M2b Step 0).

    H = [hca_kv, hca_state, swa_kv]; D = [d_kv, ernie_indexer_kv] (D has no
    compressor and its window is the last 128 rows of d_kv).
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_fp8_kv_cache_config_flows_to_target_and_mtp(self):
        from rtp_llm.config.model_args import ModelArgs
        from rtp_llm.config.model_config import build_model_config
        from rtp_llm.ops import KvCacheDataType, ProfilingDebugLoggingConfig
        _write_config(self._tmp.name, _mini_config())
        fp8_kv_cfg = KVCacheConfig()
        fp8_kv_cfg.fp8_kv_cache = 1
        model_args = ModelArgs()
        model_args.ckpt_path = self._tmp.name
        model_args.tokenizer_path = self._tmp.name
        model_args.model_type = "ernie5_5_moe"
        for cls in (Ernie55, Ernie55Mtp):
            cfg = cls._create_config(self._tmp.name)
            cfg.quantization = "FP8_PER_BLOCK"
            build_model_config(
                model_config=cfg, model_args=model_args, kv_cache_config=fp8_kv_cfg,
                profiling_debug_logging_config=ProfilingDebugLoggingConfig(),
            )
            cls._apply_kv_cache_config(cfg, fp8_kv_cfg)
            self.assertEqual(cfg.attn_config.kv_cache_dtype, KvCacheDataType.FP8)
            d_layer = 1 if cls is Ernie55 else 0
            d_map = {d.tag: d for d in cfg.kv_cache_spec_descs[d_layer]}
            self.assertEqual(d_map["d_kv"].entry_elems, 656)
            self.assertEqual(d_map["d_kv"].block_stride_bytes_alignment, 0)
            self.assertEqual(d_map["ernie_indexer_kv"].entry_elems, 132)
            if cls is Ernie55:
                h_map = {d.tag: d for d in cfg.kv_cache_spec_descs[0]}
                self.assertEqual(h_map["hca_kv"].entry_elems, 1024)
                self.assertEqual(h_map["swa_kv"].entry_elems, 1024)

if __name__ == "__main__":
    unittest.main()
