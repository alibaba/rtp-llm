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
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "type": "yarn",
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
    from rtp_llm.model_loader.per_block_fp8_quant_weight import Ernie55PerBlockFp8Weight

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
        self.assertEqual(
            config.attn_config.layer_compress_ratios, [128, -2, 128, -2, 128, -2]
        )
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

    def test_rejects_unsupported_ratio(self):
        bad = dict(self.config)
        bad["compress_ratios"] = [4] + self.config["compress_ratios"][1:]
        _write_config(self._tmp.name, bad)
        with self.assertRaises(ValueError):
            Ernie55._create_config(self._tmp.name)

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

    def test_mtp_speculative_weight_aliases(self):
        from types import SimpleNamespace

        _write_config(self._tmp.name, self.config)
        target_cfg = Ernie55.create_config(self._tmp.name)
        draft_cfg = Ernie55Mtp.create_config(self._tmp.name)

        fake_target = Ernie55.__new__(Ernie55)
        fake_target.model_config = target_cfg
        self.assertEqual(
            Ernie55Mtp.speculative_weight_alias_names(fake_target, draft_cfg),
            (W.embedding, W.lm_head),
        )
        # A non-Ernie55 owner and a semantically incompatible draft config
        # must fail loud (mirrors the DeepSeek-V4 MTP twin) instead of
        # silently returning () which makes the draft materialize its own
        # embedding/lm_head copies.
        with self.assertRaises(TypeError):
            Ernie55Mtp.speculative_weight_alias_names(SimpleNamespace(), draft_cfg)
        mismatched = Ernie55Mtp.create_config(self._tmp.name)
        mismatched.vocab_size += 1
        with self.assertRaises(ValueError):
            Ernie55Mtp.speculative_weight_alias_names(fake_target, mismatched)

    def test_mtp_python_model_wiring(self):
        try:
            from rtp_llm.models_py.model_desc.ernie55 import (
                Ernie55Model,
                Ernie55MtpModel,
            )
        except ImportError as exc:
            if "libcuda.so" in str(exc):
                self.skipTest(f"CPU worker without CUDA driver: {exc}")
            raise

        _write_config(self._tmp.name, self.config)
        draft_cfg = Ernie55Mtp.create_config(self._tmp.name)
        dummy_holder = Ernie55Mtp.__new__(Ernie55Mtp)
        dummy_holder.model_config = draft_cfg
        dummy_holder.parallelism_config = ParallelismConfig()
        dummy_holder.weight = None
        dummy_holder.moe_config = None
        dummy_holder.max_generate_batch_size = 8
        dummy_holder.fmha_config = None
        dummy_holder.hw_kernel_config = HWKernelConfig()
        try:
            dummy_holder._create_python_model()
            self.assertIsInstance(dummy_holder.py_model, Ernie55MtpModel)
            self.assertTrue(Ernie55Model._mtp_hidden_requested)
        finally:
            Ernie55Model._reset_mtp_hidden_for_test()

    def test_factory_registration(self):
        # lazy registration resolves the module and finds the model class
        from rtp_llm.model_factory_register import ModelDict

        self.assertEqual(
            ModelDict.get_ft_model_type_by_hf_architectures("Ernie5_5_MoeForCausalLM"),
            "ernie5_5",
        )
        cls = ModelFactory.get_model_cls("ernie5_5_moe")
        self.assertIs(cls, Ernie55)
        cls = ModelFactory.get_model_cls("ernie5_5_mtp")
        self.assertIs(cls, Ernie55Mtp)


class Ernie55WeightInfoTest(unittest.TestCase):
    def _build_weight(self, config):
        weight = Ernie55Weight(
            config,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        # Layer-0 attention set is all-H in the mini config; meta only needs
        # the (empty) ckpt key set.
        weight._process_meta({}, set())
        return weight

    def _layer_names(self, info, layer_id):
        return {w.name for w in info.layer_weights[layer_id]}

    def _ckpt_names(self, info, layer_id):
        names = set()
        for w in info.layer_weights[layer_id]:
            for ckpt in w.weights:
                names.add(ckpt.name.format(i=layer_id, expert_id=0))
        return names

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config())
        self.config = Ernie55._create_config(self._tmp.name)

    def test_all_ernie_weights_have_tp_strategy(self):
        ernie_keys = (
            W.ernie_attn_q_down_w,
            W.ernie_attn_q_down_s,
            W.ernie_attn_q_up_w,
            W.ernie_attn_q_up_s,
            W.ernie_attn_kv_w,
            W.ernie_attn_kv_s,
            W.ernie_attn_q_norm,
            W.ernie_attn_kv_norm,
            W.ernie_attn_sink,
            W.ernie_compressor_wkv,
            W.ernie_compressor_wgate,
            W.ernie_compressor_norm,
            W.ernie_compressor_ape,
            W.ernie_attn_gate_w,
            W.ernie_attn_gate_s,
            W.ernie_vha_u,
            W.ernie_vha_v,
            W.ernie_attn_ogroup_w,
            W.ernie_attn_ogroup_s,
            W.ernie_attn_o_w,
            W.ernie_attn_o_s,
            W.ernie_attn_q_a_w,
            W.ernie_attn_q_a_s,
            W.ernie_attn_q_b_w,
            W.ernie_attn_q_b_s,
            W.ernie_attn_qa_norm,
            W.ernie_attn_kv_a_w,
            W.ernie_attn_kv_a_s,
            W.ernie_attn_kv_b_w,
            W.ernie_attn_kv_b_s,
            W.ernie_attn_kva_norm,
            W.ernie_attn_softmax_offset,
            W.ernie_indexer_wq_b_w,
            W.ernie_indexer_wq_b_s,
            W.ernie_indexer_wk,
            W.ernie_indexer_k_norm_w,
            W.ernie_indexer_k_norm_b,
            W.ernie_indexer_weights_proj_w,
            W.ernie_hc_attn_alpha_pre,
            W.ernie_hc_attn_alpha_post,
            W.ernie_hc_attn_alpha_res,
            W.ernie_hc_attn_bias,
            W.ernie_hc_attn_mapping,
            W.ernie_hc_ffn_alpha_pre,
            W.ernie_hc_ffn_alpha_post,
            W.ernie_hc_ffn_alpha_res,
            W.ernie_hc_ffn_bias,
            W.ernie_hc_ffn_mapping,
            W.ernie_router_w,
            W.ernie_router_w1,
            W.ernie_router_bias,
            W.ernie_router_rho,
            W.ernie_moe_fc1_latent_w,
            W.ernie_moe_fc1_latent_s,
            W.ernie_moe_fc2_latent_w,
            W.ernie_moe_fc2_latent_s,
            W.ernie_moe_latent_norm,
            W.ernie_routed_w1_w,
            W.ernie_routed_w1_s,
            W.ernie_routed_w2_w,
            W.ernie_routed_w2_s,
            W.ernie_routed_w3_w,
            W.ernie_routed_w3_s,
            W.ernie_shared_w1_w,
            W.ernie_shared_w1_s,
            W.ernie_shared_w2_w,
            W.ernie_shared_w2_s,
            W.ernie_shared_w3_w,
            W.ernie_shared_w3_s,
            W.ernie_hc_head_base,
            W.ernie_hc_head_fn,
            W.ernie_hc_head_scale,
            W.ernie_multimax_ranges,
            W.ernie_multimax_ts,
            W.ernie_ffn_w1_w,
            W.ernie_ffn_w1_s,
            W.ernie_ffn_w2_w,
            W.ernie_ffn_w2_s,
            W.ernie_ffn_w3_w,
            W.ernie_ffn_w3_s,
            W.ernie_mtp_enorm,
            W.ernie_mtp_hnorm,
            W.ernie_mtp_shared_head_norm,
            W.ernie_mtp_e_proj_w,
            W.ernie_mtp_e_proj_s,
            W.ernie_mtp_h_proj_w,
            W.ernie_mtp_h_proj_s,
            W.ernie_mtp_hc_head_base,
            W.ernie_mtp_hc_head_fn,
            W.ernie_mtp_hc_head_scale,
        )
        self.assertGreaterEqual(len(ernie_keys), 90)
        missing = [k for k in ernie_keys if k not in W.gpt_style_tp_strategy]
        self.assertEqual(
            missing, [], f"missing gpt_style_tp_strategy entries: {missing}"
        )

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
                    Ernie55Mtp._create_config(self._tmp.name),
                    ParallelismConfig(),
                    HWKernelConfig(),
                    KVCacheConfig(),
                ),
            ),
        ):
            if is_mtp:
                weight._process_meta({}, set())
            info = weight.get_weight_info().to_quant_weight_info(quant)
            fp8 = [
                w
                for layer in info.layer_weights
                for w in layer
                if _is_ernie_fp8_weight(w)
            ]
            self.assertTrue(fp8, type(weight).__name__)
            names = {w.name for w in fp8}
            self.assertIn(W.ernie_attn_o_w, names)

    def test_layer_module_sets(self):
        weight = self._build_weight(self.config)
        info = weight.get_weight_info()
        h_names = self._layer_names(info, 0)
        d_names = self._layer_names(info, 1)
        # H layer (0): dense MLP + compressor + o-group, no indexer
        self.assertIn(W.ernie_compressor_wkv, h_names)
        self.assertIn(W.ernie_compressor_ape, h_names)
        self.assertIn(W.ernie_attn_ogroup_w, h_names)
        self.assertIn(W.ernie_attn_sink, h_names)
        self.assertIn(W.ernie_ffn_w1_w, h_names)
        self.assertNotIn(W.ernie_indexer_wk, h_names)
        self.assertNotIn(W.ernie_router_w, h_names)
        # D layer (1): latent MoE + indexer + kv_b, no compressor
        self.assertIn(W.ernie_indexer_wk, d_names)
        self.assertIn(W.ernie_attn_kv_b_w, d_names)
        self.assertIn(W.ernie_attn_softmax_offset, d_names)
        self.assertIn(W.ernie_router_w, d_names)
        self.assertIn(W.ernie_router_w1, d_names)
        self.assertIn(W.ernie_moe_fc1_latent_w, d_names)
        self.assertIn(W.ernie_moe_latent_norm, d_names)
        self.assertNotIn(W.ernie_compressor_wkv, d_names)
        self.assertNotIn(W.ernie_ffn_w1_w, d_names)
        # both: mHC + gate + VHA
        for names in (h_names, d_names):
            for k_map in (W.ernie_hc_attn_mapping, W.ernie_hc_ffn_mapping):
                self.assertIn(k_map, names)
            self.assertIn(W.ernie_attn_gate_w, names)
            self.assertIn(W.ernie_vha_u, names)
            self.assertIn(W.ernie_vha_v, names)

    def test_checkpoint_key_layout(self):
        weight = self._build_weight(self.config)
        info = weight.get_weight_info()
        h_ckpt = self._ckpt_names(info, 0)
        d_ckpt = self._ckpt_names(info, 1)
        self.assertIn("model.layers.0.self_attn.linear_o_group_proj", h_ckpt)
        self.assertIn("model.layers.0.self_attn.core_attention.compressor.ape", h_ckpt)
        self.assertIn("model.layers.0.mlp.gate_proj.weight", h_ckpt)
        self.assertIn(
            "model.layers.1.self_attn.core_attention.indexer.wk.weight", d_ckpt
        )
        self.assertIn(
            "model.layers.1.block_sparse_moe.experts.0.w2.weight_scale_inv", d_ckpt
        )
        self.assertIn("model.layers.1.block_sparse_moe.gate.weight_1", d_ckpt)
        self.assertIn(
            "model.layers.1.self_attention_hyper_connection.mapping_proj.weight",
            d_ckpt,
        )
        globals_ckpt = set()
        for w in info.weights:
            for ckpt in w.weights:
                globals_ckpt.add(ckpt.name)
        self.assertIn("model.embed_tokens.weight", globals_ckpt)
        self.assertIn("lm_head.weight", globals_ckpt)
        self.assertIn("model.mhc_contract.hc_head_fn", globals_ckpt)
        self.assertIn("model.lm_head.multimax_ranges", globals_ckpt)

    def test_mtp_weight_info_and_ckpt_keys(self):
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

        mtp_cfg = Ernie55Mtp._create_config(self._tmp.name)
        weight = Ernie55MtpWeight(
            mtp_cfg,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        weight._process_meta({}, set())
        info = weight.get_weight_info()
        self.assertEqual(len(info.layer_weights), 1)
        mtp_layer_names = self._layer_names(info, 0)
        # ECHO MTP layer 0 is a D + latent-MoE layer (NOT dense MLP even when
        # target first_k_dense_replace == 1).
        self.assertIn(W.ernie_indexer_wk, mtp_layer_names)
        self.assertIn(W.ernie_router_w, mtp_layer_names)
        self.assertIn(W.ernie_moe_fc1_latent_w, mtp_layer_names)
        self.assertIn(W.ernie_routed_w1_w, mtp_layer_names)
        self.assertNotIn(W.ernie_ffn_w1_w, mtp_layer_names)
        self.assertNotIn(W.ernie_compressor_wkv, mtp_layer_names)

        mtp_ckpt = self._ckpt_names(info, 0)
        self.assertIn(
            "model.layers.6.transformer_layer.self_attention_hyper_connection.mapping_proj.weight",
            mtp_ckpt,
        )
        self.assertIn(
            "model.layers.6.transformer_layer.mlp_hyper_connection.mapping_proj.weight",
            mtp_ckpt,
        )
        self.assertNotIn(
            "model.layers.6.self_attention_hyper_connection.mapping_proj.weight",
            mtp_ckpt,
        )
        self.assertIn("model.layers.6.block_sparse_moe.gate.weight_1", mtp_ckpt)

        global_names = {w.name for w in info.weights}
        for req in (
            W.embedding,
            W.lm_head,
            W.ernie_multimax_ranges,
            W.ernie_multimax_ts,
            W.ernie_mtp_enorm,
            W.ernie_mtp_hnorm,
            W.ernie_mtp_shared_head_norm,
            W.ernie_mtp_e_proj_w,
            W.ernie_mtp_h_proj_w,
            W.ernie_mtp_hc_head_base,
            W.ernie_mtp_hc_head_fn,
            W.ernie_mtp_hc_head_scale,
        ):
            self.assertIn(req, global_names)

        qinfo = info.to_quant_weight_info(Fp8BlockWiseQuantConfig(is_quanted=True))
        global_fp8 = {w.name for w in qinfo.weights if _is_ernie_fp8_weight(w)}
        self.assertIn(W.ernie_mtp_e_proj_w, global_fp8)
        self.assertIn(W.ernie_mtp_h_proj_w, global_fp8)


class Ernie55KvCacheSpecTest(unittest.TestCase):
    """Pool topology for the eager paged path (M2b Step 0).

    H = [hca_kv, hca_state, swa_kv]; D = [d_kv, ernie_indexer_kv] (D has no
    compressor and its window is the last 128 rows of d_kv).
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_layer_routing(self):
        from rtp_llm.models.ernie55.kv_cache import (
            D_KV_TAG,
            HCA_KV_TAG,
            HCA_STATE_TAG,
            INDEXER_KV_TAG,
            SWA_KV_TAG,
            build_ernie55_kv_cache_spec_descs,
        )

        # dsv4 kernels hard-code the window tag name
        self.assertEqual(SWA_KV_TAG, "swa_kv")
        ratios = [128, -2, 128, -2, -2]
        descs = build_ernie55_kv_cache_spec_descs(5, ratios, fp8_kv=False)
        tags = [[d.tag for d in layer] for layer in descs]
        h = [HCA_KV_TAG, HCA_STATE_TAG, SWA_KV_TAG]
        d = [D_KV_TAG, INDEXER_KV_TAG]
        self.assertEqual(tags, [h, d, h, d, d])

    def test_ring_and_compression_ratios(self):
        from rtp_llm.models.ernie55.kv_cache import (
            D_KV_TAG,
            HCA_KV_TAG,
            HCA_STATE_TAG,
            INDEXER_KV_TAG,
            SWA_KV_TAG,
            build_ernie55_kv_cache_spec_descs,
        )
        from rtp_llm.ops import OpaqueBlockEntryCountMode

        descs = build_ernie55_kv_cache_spec_descs(2, [128, -2], fp8_kv=False)
        h = {x.tag: x for x in descs[0]}
        d = {x.tag: x for x in descs[1]}
        # hca_state ring = one compressor block (stateRingEntries =
        # (1 + overlap) * compression_ratio); ratio 1 would be a 2-entry ring.
        self.assertEqual(h[HCA_STATE_TAG].compression_ratio, 128)
        self.assertEqual(h[HCA_STATE_TAG].state_ring_overlap, 0)
        self.assertEqual(
            h[HCA_STATE_TAG].entry_count_mode, OpaqueBlockEntryCountMode.STATE_RING
        )
        # fp32 (wkv.x | wgate.x + ape) per token
        self.assertEqual(h[HCA_STATE_TAG].entry_elems, 1024)
        self.assertEqual(h[SWA_KV_TAG].compression_ratio, 128)
        self.assertEqual(
            h[SWA_KV_TAG].entry_count_mode, OpaqueBlockEntryCountMode.STATE_RING
        )
        self.assertEqual(h[HCA_KV_TAG].compression_ratio, 128)
        self.assertEqual(d[D_KV_TAG].compression_ratio, 1)
        self.assertEqual(d[INDEXER_KV_TAG].compression_ratio, 1)
        for desc in (h[HCA_KV_TAG], d[D_KV_TAG], d[INDEXER_KV_TAG]):
            self.assertEqual(
                desc.entry_count_mode,
                OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED,
            )

    def test_entry_widths(self):
        from rtp_llm.models.ernie55.kv_cache import (
            D_KV_TAG,
            HCA_KV_TAG,
            INDEXER_KV_TAG,
            SWA_KV_TAG,
            build_ernie55_kv_cache_spec_descs,
        )

        # BF16 (the layouts the eager paged path reads)
        descs = build_ernie55_kv_cache_spec_descs(2, [128, -2], fp8_kv=False)
        h = {x.tag: x for x in descs[0]}
        d = {x.tag: x for x in descs[1]}
        self.assertEqual(h[HCA_KV_TAG].entry_elems, 1024)
        self.assertEqual(h[SWA_KV_TAG].entry_elems, 1024)
        self.assertEqual(d[D_KV_TAG].entry_elems, 1152)
        # The indexer pool always uses the FP8 container (128 B values +
        # 4 B fp32 scale) independent of the global KV dtype.
        self.assertEqual(d[INDEXER_KV_TAG].entry_elems, 132)
        self.assertEqual(d[D_KV_TAG].block_stride_bytes_alignment, 576)
        descs8 = build_ernie55_kv_cache_spec_descs(2, [128, -2], fp8_kv=True)
        h8 = {x.tag: x for x in descs8[0]}
        d8 = {x.tag: x for x in descs8[1]}
        # fp8_kv is scoped to the D-layer pool: H pools keep their BF16
        # layouts (no FP8 H read path exists).
        self.assertEqual(h8[HCA_KV_TAG].entry_elems, 1024)
        # FlashMLA kernel-exact FP8 container: 512 e4m3 NoPE + 4 fp32 scales
        # + 64 bf16 RoPE; no 576-byte stride alignment (exact eb*656 blocks).
        self.assertEqual(d8[D_KV_TAG].entry_elems, 656)
        self.assertEqual(d8[D_KV_TAG].block_stride_bytes_alignment, 0)
        self.assertEqual(d8[INDEXER_KV_TAG].entry_elems, 132)

    def test_tokens_per_block_promotion(self):
        from rtp_llm.models.ernie55.kv_cache import resolve_ernie55_tokens_per_block

        self.assertEqual(resolve_ernie55_tokens_per_block(64), 256)
        # explicit --seq_size_per_block is left alone
        self.assertIsNone(resolve_ernie55_tokens_per_block(128))

    def test_descs_flow_into_model_config(self):
        from rtp_llm.ops import HybridAttentionType, KvCacheDataType

        _write_config(self._tmp.name, _mini_config())
        config = Ernie55._create_config(self._tmp.name)
        # model_factory order: build_model_config applies the CLI block size
        # (default 64) before _apply_kv_cache_config runs.
        config.attn_config.tokens_per_block = 64
        config.attn_config.kernel_tokens_per_block = 64
        Ernie55._apply_kv_cache_config(config, None)
        self.assertNotEqual(config.attn_config.kv_cache_dtype, KvCacheDataType.FP8)
        self.assertEqual(len(config.kv_cache_spec_descs), config.num_layers)
        h_tags = [d.tag for d in config.kv_cache_spec_descs[0]]
        d_tags = [d.tag for d in config.kv_cache_spec_descs[1]]
        self.assertEqual(h_tags, ["hca_kv", "hca_state", "swa_kv"])
        self.assertEqual(d_tags, ["d_kv", "ernie_indexer_kv"])
        h_bytes = {d.tag: d.entry_elems for d in config.kv_cache_spec_descs[0]}
        self.assertEqual(h_bytes["hca_kv"], 1024)  # BF16 default
        self.assertEqual(config.attn_config.tokens_per_block, 256)
        self.assertEqual(config.attn_config.kernel_tokens_per_block, 256)
        self.assertEqual(
            list(config.hybrid_attention_config.hybrid_attention_types),
            [HybridAttentionType.NONE] * config.num_layers,
        )
        # direct create_config callers (no CLI block size) still get descs
        _write_config(self._tmp.name, _mini_config())
        direct = Ernie55.create_config(self._tmp.name)
        self.assertEqual(len(direct.kv_cache_spec_descs), direct.num_layers)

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
                model_config=cfg,
                model_args=model_args,
                kv_cache_config=fp8_kv_cfg,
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


class Ernie55PrepareFmhaImplTest(unittest.TestCase):
    """The opaque pools have no framework FMHA impl (dsv4 non-graph form)."""

    def setUp(self):
        try:
            from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model  # noqa: F401
        except ImportError as exc:
            if "libcuda.so" in str(exc):
                self.skipTest(f"CPU worker without CUDA driver: {exc}")
            raise

    def test_non_graph_returns_none(self):
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

        self.assertIsNone(Ernie55Model.prepare_fmha_impl(object(), None))

    def test_graph_paths_fail_loud(self):
        from rtp_llm.config.cuda_graph import (
            CudaGraphSelectionMode,
            GenerationPrefillCudaGraphUnsupportedBackend,
        )
        from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

        with self.assertRaises(GenerationPrefillCudaGraphUnsupportedBackend):
            Ernie55Model.prepare_fmha_impl(
                object(),
                None,
                cuda_graph_selection_mode=CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH,
            )
        with self.assertRaisesRegex(NotImplementedError, "ERNIE55_CUDA_GRAPH_PENDING"):
            Ernie55Model.prepare_fmha_impl(object(), None, is_cuda_graph=True)


class Ernie55PreviewSchemaAndSidecarTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_quantization_and_dspark_schema_guards(self):
        base = _mini_config()
        bad_q = dict(base)
        bad_q["quantization_config"] = {
            "quant_method": "gptq",
            "weight_block_size": [128, 128],
        }
        _write_config(self._tmp.name, bad_q)
        with self.assertRaisesRegex(ValueError, "quant_method"):
            Ernie55._create_config(self._tmp.name)

        bad_bs = dict(base)
        bad_bs["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [64, 64],
        }
        _write_config(self._tmp.name, bad_bs)
        with self.assertRaisesRegex(ValueError, "weight_block_size"):
            Ernie55._create_config(self._tmp.name)

        bad_ds_bs = dict(base)
        bad_ds_bs["dspark_block_size"] = 0
        _write_config(self._tmp.name, bad_ds_bs)
        with self.assertRaisesRegex(ValueError, "dspark_block_size"):
            Ernie55._create_config(self._tmp.name)

        _write_config(self._tmp.name, base)
        cfg = Ernie55._create_config(self._tmp.name)
        self.assertTrue(cfg.dspark_sample_from_anchor)
        self.assertIn([8], cfg.special_tokens.stop_words_id_list)

        false_anchor = dict(base)
        false_anchor["dspark_sample_from_anchor"] = False
        _write_config(self._tmp.name, false_anchor)
        self.assertFalse(
            Ernie55._create_config(self._tmp.name).dspark_sample_from_anchor
        )

    def test_flashindexer_sidecar_opt_out_and_fail_fast(self):
        import torch
        from safetensors.torch import save_file

        from rtp_llm.config.kv_cache_config import KVCacheConfig
        from rtp_llm.model_loader.load_config import LoadMethod
        from rtp_llm.models.ernie55 import Ernie55DSpark, Ernie55DSparkWeight
        from rtp_llm.ops import HWKernelConfig, MoeConfig, ParallelismConfig
        from rtp_llm.utils.database import CkptDatabase, CkptFileInfo
        from rtp_llm.utils.model_weight import W

        fi_dir = os.path.join(self._tmp.name, "flashindexer")
        os.makedirs(fi_dir, exist_ok=True)
        fi_path = os.path.join(fi_dir, "flashindexer.safetensors")
        t_name = "model.layers.1.self_attn.core_attention.indexer.linear_gate.weight"
        save_file({t_name: torch.zeros((64, 4096), dtype=torch.bfloat16)}, fi_path)

        # Direct CkptDatabase.add_pretrain_file populates _all_pretrain_file_list too
        save_file(
            {"model.embed_tokens.weight": torch.zeros((4, 4096), dtype=torch.bfloat16)},
            os.path.join(self._tmp.name, "model.safetensors"),
        )
        db = CkptDatabase(self._tmp.name)
        self.assertFalse(
            any(fi_path == f.file_name for f in db._all_pretrain_file_list)
        )
        db.add_pretrain_file(CkptFileInfo(file_name=fi_path))
        self.assertTrue(any(fi_path == f.file_name for f in db._all_pretrain_file_list))
        self.assertEqual(len(db.load_tensor(t_name)), 1)

        # Opt-out via enable_flashindexer=False overrides sidecar presence
        opt_out = dict(_mini_config())
        opt_out["enable_flashindexer"] = False
        _write_config(self._tmp.name, opt_out)
        cfg_off = Ernie55._create_config(self._tmp.name)
        self.assertFalse(cfg_off.ernie55_config["has_flashindexer"])

        # Enabled via config without file on disk fails fast in create_model_loader
        os.remove(fi_path)
        opt_on = dict(_mini_config())
        opt_on["enable_flashindexer"] = True
        opt_on["has_compressor"] = True
        opt_on["dspark_noise_token_id"] = 200000
        opt_on["dspark_target_layer_ids"] = [1]
        opt_on["dspark_markov_rank"] = 256
        opt_on["num_dspark_layers"] = 1
        _write_config(self._tmp.name, opt_on)
        cfg_on = Ernie55.create_config(self._tmp.name)
        cfg_on.ckpt_path = self._tmp.name
        self.assertTrue(cfg_on.ernie55_config["has_flashindexer"])

        model_obj = Ernie55.__new__(Ernie55)
        model_obj.model_config = cfg_on
        model_obj.parallelism_config = ParallelismConfig()
        model_obj.hw_kernel_config = HWKernelConfig()
        model_obj.kv_cache_config = KVCacheConfig()
        model_obj.moe_config = MoeConfig()
        model_obj.merge_lora = False
        model_obj.load_method = LoadMethod.AUTO
        model_obj.force_cpu_load_weights = False
        model_obj.loader_recycle_handles = False
        model_obj.moe_pure_tp_preshard = False
        model_obj.custom_module = None
        model_obj.weight = Ernie55Weight(
            cfg_on,
            model_obj.parallelism_config,
            model_obj.hw_kernel_config,
            model_obj.kv_cache_config,
        )
        with self.assertRaises(FileNotFoundError):
            model_obj.create_model_loader()

        # Ernie55DSparkWeight drops duplicate ernie_multimax_* and gates confidence head on weight_keys
        save_file(
            {
                "model.embed_tokens.weight": torch.zeros(
                    (4, 4096), dtype=torch.bfloat16
                ),
                "model.mtp.0.input_layernorm.weight": torch.ones(
                    4096, dtype=torch.bfloat16
                ),
            },
            os.path.join(self._tmp.name, "model.safetensors"),
        )
        ds_cfg = Ernie55DSpark._create_config(self._tmp.name)
        ds_w = Ernie55DSparkWeight(
            ds_cfg, ParallelismConfig(), HWKernelConfig(), KVCacheConfig()
        )
        ds_w._process_meta(
            {}, {"model.embed_tokens.weight", "model.mtp.0.input_layernorm.weight"}
        )
        ds_names = {w.name for w in ds_w.get_weight_info().weights}
        self.assertNotIn(W.ernie_multimax_ranges, ds_names)
        self.assertNotIn(W.ernie_multimax_ts, ds_names)
        self.assertNotIn(W.ernie_dspark_confidence_w, ds_names)
        self.assertIn(W.dspark_multimax_ranges, ds_names)
        self.assertIn(W.dspark_multimax_ts, ds_names)

    def test_dspark_fp8_kv_cache_config(self):
        from rtp_llm.config.kv_cache_config import KVCacheConfig
        from rtp_llm.models.ernie55 import Ernie55DSpark
        from rtp_llm.ops import KvCacheDataType

        ds_raw = dict(_mini_config())
        ds_raw["dspark_noise_token_id"] = 200000
        ds_raw["dspark_target_layer_ids"] = [1]
        ds_raw["dspark_markov_rank"] = 256
        ds_raw["num_dspark_layers"] = 1
        _write_config(self._tmp.name, ds_raw)
        ds_cfg = Ernie55DSpark._create_config(self._tmp.name)
        kv_cfg = KVCacheConfig()
        kv_cfg.fp8_kv_cache = True
        Ernie55DSpark._apply_kv_cache_config(ds_cfg, kv_cfg)
        self.assertEqual(ds_cfg.attn_config.kv_cache_dtype, KvCacheDataType.FP8)


if __name__ == "__main__":
    unittest.main()
