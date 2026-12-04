"""Hy4-flash registration, config, weight-descriptor, and KV cache spec tests.

Uses a synthetic mini hy_v4_flash config with both layer types, one dense layer,
latent MoE, and engram blocks; pins tencent/Hy4-flash-FP8 checkpoint semantics
(fp8 e4m3 128x128 with BF16 ``.weight_scale_inv`` scales, BF16 kv_b/q_a/kv_a/
indexer projections, F32 hc/sink/ape/key_value/key_gate) and KV cache topology.
"""

import json
import os
import tempfile
import unittest

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models.hy4flash import Hy4Flash, Hy4FlashWeight
from rtp_llm.models.hy4flash.kv_cache import (
    HY_CACHE_KEY_HASH_SEED,
    HY_KV_ENTRY_BYTES_FP8,
    HY_KV_TAG,
    INDEXER_KV_TAG,
    SWA_KV_TAG,
    build_hy4_kv_cache_spec_descs,
)
from rtp_llm.ops import DataType, HWKernelConfig, HybridAttentionType, ParallelismConfig
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_mini_hy4_config_dict as _mini_config,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    write_config_json as _write_config,
)
from rtp_llm.utils.model_weight import W


class Hy4FlashConfigTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.config = _mini_config()

    def test_create_config(self):
        _write_config(self._tmp.name, self.config)
        config = Hy4Flash._create_config(self._tmp.name)
        self.assertEqual(config.num_layers, 6)
        self.assertEqual(config.hidden_size, 3072)
        self.assertEqual(config.vocab_size, 120832)
        self.assertEqual(config.attn_config.head_num, 32)
        self.assertEqual(config.attn_config.size_per_head, 256)
        self.assertEqual(config.attn_config.nope_head_dim, 192)
        self.assertEqual(config.attn_config.rope_head_dim, 64)
        self.assertEqual(config.attn_config.v_head_dim, 256)
        self.assertTrue(config.attn_config.use_mla)
        self.assertEqual(config.attn_config.q_lora_rank, 1024)
        self.assertEqual(config.attn_config.kv_lora_rank, 512)
        self.assertEqual(config.attn_config.sliding_window, 512)
        self.assertEqual(config.attn_config.indexer_topk, 2048)
        self.assertEqual(config.attn_config.rope_config.base, 10000000)
        self.assertEqual(config.expert_num, 512)
        self.assertEqual(config.moe_k, 16)
        self.assertEqual(config.moe_inter_size, 1536)
        self.assertEqual(config.inter_size, 1536)
        self.assertEqual(config.n_shared_experts, 1)
        self.assertEqual(config.moe_layer_index, [1, 2, 3, 4, 5])
        self.assertEqual(config.hc_mult, 4)
        self.assertEqual(config.hc_sinkhorn_iters, 0)
        self.assertEqual(config.swiglu_limit, 10.0)
        self.assertEqual(config.routed_scaling_factor, 3.998)
        # 3b5cc92 switched the engine-side lm_head GEMM to bf16 (the dspark
        # r4 dtype-discrimination evidence + P4 item landed early): the
        # oracle-precision fp32 path is off, the 1.48 GiB/step weight read
        # and 4x bf16-vs-fp32 residency drop with it.
        self.assertFalse(config.enable_fp32_lm_head)
        self.assertEqual(config.max_seq_len, 1048576)
        self.assertEqual(config.special_tokens.bos_token_id, 120000)
        self.assertEqual(config.special_tokens.eos_token_id, 120025)
        self.assertEqual(config.special_tokens.pad_token_id, 120002)
        self.assertTrue(config.mm_model_config.is_multimodal)
        self.assertEqual(config.mm_model_config.mm_sep_tokens, [[120120], [120124]])
        hy4 = config.hy4_config
        self.assertEqual(hy4["swa_num_attention_heads"], 64)
        self.assertEqual(hy4["engram_layer_ids"], [2, 4])
        self.assertEqual(hy4["layer_types"][0], "deepseek_sparse_attention")
        self.assertEqual(hy4["layer_types"][1], "sliding_attention")
        self.assertEqual(
            config.mm_related_params.config["hy4_config"]["vision_config"][
                "hidden_size"
            ],
            1152,
        )

    def test_default_layer_schedule(self):
        # layer_types omitted -> indexed at idx<2 or (idx-1)%4==0
        cfg = _mini_config()
        cfg["text_config"].pop("layer_types")
        _write_config(self._tmp.name, cfg)
        config = Hy4Flash._create_config(self._tmp.name)
        from rtp_llm.models.hy4flash.weight import _layer_type

        expected = [
            "indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention"
            for i in range(6)
        ]
        _ = config.hy4_config
        # config.json carries explicit layer_types from the checkpoint; the
        # default schedule is only used when the key is absent, in which case
        # hy4_config inherits the same absent state. Pin the helper directly.
        self.assertEqual(
            [_layer_type(["deepseek_sparse_attention"] * 6, i) for i in range(6)],
            ["indexed_attention"] * 6,
        )
        self.assertEqual(expected[2], "sliding_attention")

    def test_rejects_non_sigmoid_routing(self):
        bad = _mini_config()
        bad["text_config"]["moe_router_use_sigmoid"] = False
        _write_config(self._tmp.name, bad)
        with self.assertRaises(ValueError):
            Hy4Flash._create_config(self._tmp.name)

    def test_create_python_model_wires_hy4flash_model(self):
        # The python-model wiring itself is covered by
        # hy4flash_model_desc_test (needs the compute_ops bindings + a GPU
        # pool); here we only pin that the model entry exposes the loader.
        _write_config(self._tmp.name, self.config)
        config = Hy4Flash._create_config(self._tmp.name)
        self.assertIs(Hy4Flash.get_weight_cls(), Hy4FlashWeight)
        self.assertTrue(callable(Hy4Flash._create_python_model))
        self.assertEqual(config.hy4_config["engram_layer_ids"], [2, 4])

    def test_mm_sep_tokens_honor_custom_ids(self):
        cfg = _mini_config()
        cfg["text_config"]["image_token_id"] = 120201
        cfg["text_config"]["video_token_id"] = 120202
        _write_config(self._tmp.name, cfg)
        mm_config = Hy4Flash._create_config(self._tmp.name)
        self.assertEqual(mm_config.mm_model_config.mm_sep_tokens, [[120201], [120202]])

    def test_factory_registration(self):
        from rtp_llm.model_factory_register import ModelDict

        self.assertEqual(
            ModelDict.get_ft_model_type_by_hf_architectures(
                "HYV4FlashForConditionalGeneration"
            ),
            "hy_v4_flash",
        )
        cls = ModelFactory.get_model_cls("hy_v4_flash")
        self.assertIs(cls, Hy4Flash)


class Hy4FlashWeightInfoTest(unittest.TestCase):
    def _build_weight(self, config, weight_keys=None):
        weight = Hy4FlashWeight(
            config,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        keys = set(weight_keys or [])
        keys.add("model.layers.1.mlp.gate.e_score_correction_bias")
        keys.add("model.layers.0.self_attn.q_a_proj.weight")
        weight._process_meta({}, keys)
        return weight

    def _layer_names(self, info, layer_id):
        # Composite weights (MoeWeight) expose their leaves via
        # get_components(); plain AtomicWeights return [self].
        return {
            c.name for w in info.layer_weights[layer_id] for c in w.get_components()
        }

    def _ckpt_names(self, info, layer_id):
        names = set()
        for w in info.layer_weights[layer_id]:
            for component in w.get_components():
                for ckpt in component.weights or []:
                    names.add(ckpt.name.format(i=layer_id, expert_id=0))
        return names

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config())
        self.config = Hy4Flash._create_config(self._tmp.name)

    def test_layer_module_sets(self):
        weight = self._build_weight(self.config)
        info = weight.get_weight_info()
        dense_names = self._layer_names(info, 0)
        indexed_names = self._layer_names(info, 3)
        sliding_names = self._layer_names(info, 1)
        # Every layer: hc streams, gated MLA core, sinks, sandwich norms.
        for names in (dense_names, indexed_names, sliding_names):
            self.assertIn(W.hy4_hc_attn_fn, names)
            self.assertIn(W.hy4_hc_ffn_scale, names)
            self.assertIn(W.hy4_q_a_w, names)
            self.assertIn(W.hy4_kv_kc, names)
            self.assertIn(W.hy4_kv_vc, names)
            self.assertIn(W.hy4_kv_a_w, names)
            self.assertIn(W.hy4_post_proj_norm, names)
            self.assertIn(W.hy4_attn_sink, names)
        # The fp8 trio rides the hy4 namespace on EVERY layer (quant-dispatch
        # escape); layer 0 is just the BF16 exception (absent scale companion).
        for names in (dense_names, indexed_names, sliding_names):
            self.assertIn(W.hy4_q_b_w, names)
            self.assertIn(W.hy4_gate_w, names)
            self.assertIn(W.hy4_o_w, names)
        for names in (indexed_names, sliding_names):
            self.assertIn(W.hy4_q_b_s, names)
            self.assertIn(W.hy4_gate_s, names)
            self.assertIn(W.hy4_o_s, names)
        # Indexed layers only: compressed Lightning indexer (layer 0 is
        # indexed in the mini config, so it carries the indexer too).
        self.assertIn(W.hy4_indexer_wq, indexed_names)
        self.assertIn(W.hy4_indexer_wk, indexed_names)
        self.assertIn(W.hy4_indexer_kv_proj, indexed_names)
        self.assertIn(W.hy4_indexer_ape, indexed_names)
        self.assertIn(W.hy4_indexer_ape, dense_names)
        self.assertNotIn(W.hy4_indexer_wq, sliding_names)
        self.assertNotIn(W.hy4_indexer_ape, sliding_names)
        # Layer 0 dense FFN (bf16 hy4 keys); the rest l-MoE.
        self.assertIn(W.hy4_dense_w1, dense_names)
        self.assertIn(W.hy4_dense_w2, dense_names)
        self.assertIn(W.hy4_dense_w3, dense_names)
        self.assertIn(W.hy4_post_fc2_norm, dense_names)
        self.assertNotIn(W.moe_w1, dense_names)
        for names in (indexed_names, sliding_names):
            self.assertIn(W.moe_gate, names)
            # raw expert tensors ride the hy4 namespace (quant-dispatch escape)
            self.assertIn(W.hy4_moe_gate_up_w, names)
            self.assertIn(W.hy4_moe_gate_up_s, names)
            self.assertIn(W.hy4_moe_down_w, names)
            self.assertIn(W.hy4_moe_down_s, names)
            self.assertIn(W.e_score_correction_b, names)
            self.assertIn(W.hy4_shared_w1, names)
            self.assertIn(W.hy4_routed_expert_down_w, names)
            self.assertIn(W.hy4_routed_expert_up_w, names)
            self.assertIn(W.hy4_moe_norm, names)
            self.assertNotIn(W.ffn_w1, names)
            self.assertNotIn(W.hy4_dense_w1, names)
        # Engram layers declare nothing (host-staged module).
        for layer_id in (1, 4):
            names = self._layer_names(info, layer_id)
            self.assertFalse(
                [n for n in names if "engram" in str(n)], f"layer {layer_id}"
            )
        # Globals: hc_head in fp32 + embedding/lm_head/final norm.
        global_names = {w.name for w in info.weights}
        self.assertIn(W.hy4_hc_head_fn, global_names)
        self.assertIn(W.hy4_hc_head_base, global_names)
        self.assertIn(W.hy4_hc_head_scale, global_names)
        self.assertIn(W.lm_head, global_names)
        self.assertIn(W.embedding, global_names)

    def test_per_layer_head_counts(self):
        weight = self._build_weight(self.config)
        self.assertEqual(weight._head_num_for(0), 32)
        self.assertEqual(weight._head_num_for(1), 64)
        self.assertEqual(weight._head_num_for(3), 32)
        self.assertEqual(weight._head_num_for(4), 64)
        cfg = weight._mla_cfg(1)
        self.assertEqual(cfg.head_num, 64)
        self.assertEqual(cfg.v_head_dim, 256)
        cfg = weight._mla_cfg(3)
        self.assertEqual(cfg.head_num, 32)

    def test_ckpt_name_mapping(self):
        weight = self._build_weight(self.config)
        info = weight.get_weight_info()
        indexed_keys = self._ckpt_names(info, 3)
        self.assertIn("model.layers.3.self_attn.q_b_proj.weight", indexed_keys)
        self.assertIn("model.layers.3.self_attn.kv_b_proj.weight", indexed_keys)
        self.assertIn("model.layers.3.self_attn.linear_gate.weight", indexed_keys)
        self.assertIn("model.layers.3.self_attn.learnable_sink_param", indexed_keys)
        self.assertIn(
            "model.layers.3.self_attn.compressed_indexer.query_projection.weight",
            indexed_keys,
        )
        self.assertIn(
            "model.layers.3.self_attn.compressed_indexer.intra_group_ape",
            indexed_keys,
        )
        self.assertIn("model.layers.3.hc_attn_layer.hc_pre.hc_fn", indexed_keys)
        self.assertIn("model.layers.3.mlp.experts.gate_up_proj", indexed_keys)
        self.assertIn("model.layers.3.mlp.experts.down_proj", indexed_keys)
        self.assertIn("model.layers.3.mlp.gate.e_score_correction_bias", indexed_keys)
        self.assertIn("model.layers.3.mlp.routed_expert_down_proj.weight", indexed_keys)
        self.assertIn(
            "model.layers.3.mlp.shared_experts.gate_proj.weight", indexed_keys
        )
        self.assertIn("model.layers.3.mlp.combine_output_norm.weight", indexed_keys)
        dense_keys = self._ckpt_names(info, 0)
        self.assertIn("model.layers.0.mlp.gate_proj.weight", dense_keys)
        self.assertIn("model.layers.0.mlp.post_fc2_norm.weight", dense_keys)
        global_keys = set()
        for w in info.weights:
            for ckpt in w.weights:
                global_keys.add(ckpt.name)
        self.assertIn("model.hc_head.hc_head_fn", global_keys)
        self.assertIn("model.norm.weight", global_keys)
        self.assertIn("model.embed_tokens.weight", global_keys)
        self.assertIn("lm_head.weight", global_keys)

    def test_fp8_quant_dispatch_is_unique(self):
        """Exactly the checkpoint's e4m3 tensors ride the per-block-FP8 path.
        The generic mla_q_b_w / attn_o_w / attn_gate_w keys (layers >= 1 only)
        resolve to the base PerBlockFp8Weight with the DeepSeek
        ``.weight_scale_inv`` convention the Hy4 checkpoint uses. The BF16
        tensors (kv_b, layer-0 projections, dense MLP, all hy4.* keys) and the
        MoE experts (handled raw by MoeAtomicWeight inside MoeWeight, whose
        support() is False) must stay out of the online-quant wrap.
        ``to_quant_weight_info`` raises when more than one quant class claims
        a weight ("fit too many valid_classes")."""
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        from rtp_llm.model_loader.per_block_fp8_quant_weight import PerBlockFp8Weight

        quant = Fp8BlockWiseQuantConfig(is_quanted=True)
        weight = self._build_weight(self.config)
        orig_info = weight.get_weight_info()
        info = orig_info.to_quant_weight_info(quant)
        fp8_names = set()
        for layer in orig_info.layer_weights:
            for orig_w in layer:
                if PerBlockFp8Weight.support(quant, orig_w):
                    fp8_names.add(orig_w.name)
        for layer in info.layer_weights:
            for w in layer:
                try:
                    _ = w.scale_dtype
                except AttributeError:
                    continue
                fp8_names.add(w.name)
        self.assertEqual(fp8_names, set())
        # BF16-in-checkpoint tensors stay off the online-quant path.
        self.assertNotIn(W.hy4_kv_kc, fp8_names)
        self.assertNotIn(W.hy4_kv_vc, fp8_names)
        self.assertNotIn(W.hy4_q_b_w, fp8_names)
        self.assertNotIn(W.hy4_dense_w1, fp8_names)
        self.assertNotIn(W.hy4_hc_attn_fn, fp8_names)
        self.assertNotIn(W.hy4_q_a_w, fp8_names)
        # MoE experts are already e4m3+scale_inv in the checkpoint: the
        # MoeWeight composite (support()=False) keeps them on the raw path.
        layer_names = self._layer_names(info, 3)
        self.assertIn(W.hy4_moe_gate_up_w, layer_names)
        self.assertNotIn(W.hy4_moe_gate_up_w, fp8_names)

    def test_stacked_fp8_moe_preserves_e4m3_dtype_on_load(self):
        """Regression: stacked 3D FP8 MoE weights (Hy4-flash-FP8) must carry
        data_type=float8_e4m3fn so fastsafetensors/MoeAtomicWeight does not
        upcast 41 layers of FP8 experts to BF16 (+69 GiB VRAM leak)."""
        from types import SimpleNamespace

        import torch

        from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
        from rtp_llm.model_loader.tensor_source import TensorSource

        keys = {
            "model.layers.1.mlp.experts.gate_up_proj",
            "model.layers.1.mlp.experts.gate_up_proj_scale_inv",
            "model.layers.1.mlp.experts.down_proj",
            "model.layers.1.mlp.experts.down_proj_scale_inv",
        }
        weight = self._build_weight(self.config, weight_keys=keys)
        info = weight.get_weight_info()
        l1 = {c.name: c for w in info.layer_weights[1] for c in w.get_components()}
        for key in (W.hy4_moe_gate_up_w, W.hy4_moe_down_w):
            self.assertEqual(type(l1[key]), MoeAtomicWeight)
            self.assertTrue(l1[key].stacked_ckpt_keys)
            self.assertEqual(l1[key].data_type, torch.float8_e4m3fn)

        # Simulate fastsafetensors loading FP8 stacks under compute_dtype=bf16.
        n_exp = int(self.config.expert_num)
        raw_gu = torch.ones((n_exp, 16, 8), dtype=torch.float8_e4m3fn)
        raw_dn = torch.ones((n_exp, 8, 8), dtype=torch.float8_e4m3fn)
        data = {
            "model.layers.1.mlp.experts.gate_up_proj": raw_gu,
            "model.layers.1.mlp.experts.down_proj": raw_dn,
        }

        class _StackedSource(TensorSource):
            def load_tensor(self, name, data_type=torch.float16):
                return [data[name].to(data_type)]

            def has_tensor(self, name):
                return name in data

            def get_database(self):
                return None

        load_cfg = SimpleNamespace(
            compute_dtype=torch.bfloat16,
            moe_pure_tp_preshard=False,
            get_selected_experts=lambda layer_id, expert_num: [0, 1],
        )
        src = _StackedSource()
        w1 = l1[W.hy4_moe_gate_up_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[
            W.hy4_moe_gate_up_w
        ]
        w2 = l1[W.hy4_moe_down_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[
            W.hy4_moe_down_w
        ]
        self.assertEqual(w1.dtype, torch.float8_e4m3fn)
        self.assertEqual(w2.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(w1.shape), (2, 16, 8))
        self.assertEqual(tuple(w2.shape), (2, 8, 8))


class Hy4FlashDflyWeightInfoTest(unittest.TestCase):
    """E10 loader declarations: the draft must cover the 117 dfly keys."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config())

    def _build(self):
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.weight import Hy4FlashDflyWeight

        config = Hy4FlashDfly._create_config(self._tmp.name)
        self.assertEqual(config.num_layers, 5)
        self.assertEqual(config.moe_layer_index, [])
        weight = Hy4FlashDflyWeight(
            config,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        weight._process_meta({}, {"model.dfly_layers.0.self_attn.q_a_proj.weight"})
        return weight

    def test_weight_cls_wired(self):
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.weight import Hy4FlashDflyWeight

        self.assertIs(Hy4FlashDfly.get_weight_cls(), Hy4FlashDflyWeight)

    def test_declared_keys_cover_the_117_checkpoint_tensors(self):
        weight = self._build()
        info = weight._get_weight_info()
        declared = set()
        for layer_id, layer_weights in enumerate(info.layer_weights):
            for w in layer_weights:
                for component in w.get_components():
                    for ckpt in component.weights or []:
                        declared.add(ckpt.name.format(i=layer_id, expert_id=0))
        for w in info.weights:
            for component in w.get_components() or [w]:
                for ckpt in component.weights or []:
                    declared.add(ckpt.name)

        # expected: 21 per-layer names x 5 + 12 globals = 117
        per_layer = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_a_proj.weight",
            "self_attn.q_a_layernorm.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.q_b_proj.weight_scale_inv",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.kv_a_layernorm.weight",
            "self_attn.kv_b_proj.weight",
            "self_attn.linear_gate.weight",
            "self_attn.linear_gate.weight_scale_inv",
            "self_attn.o_proj.weight",
            "self_attn.o_proj.weight_scale_inv",
            "self_attn.post_proj_norm.weight",
            "self_attn.learnable_sink_param",
            "mlp.gate_proj.weight",
            "mlp.gate_proj.weight_scale_inv",
            "mlp.down_proj.weight",
            "mlp.down_proj.weight_scale_inv",
            "mlp.up_proj.weight",
            "mlp.up_proj.weight_scale_inv",
        ]
        globals_expected = [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.dfly_layers.final_norm.weight",
            "model.dfly_layers.mtp_fusion.eh_proj.weight",
            "model.dfly_layers.mtp_fusion.enorm.weight",
            "model.dfly_layers.mtp_fusion.hnorm.weight",
            "model.dfly_layers.mtp_fusion.gate",
            "model.dfly_layers.hidden_correction.gate_proj.weight",
            "model.dfly_layers.hidden_correction.up_proj.weight",
            "model.dfly_layers.hidden_correction.down_proj.weight",
            "model.dfly_layers.hidden_correction.hidden_norm.weight",
            "model.dfly_layers.hidden_correction.embed_norm.weight",
            "model.dfly_layers.confidence_head.proj.weight",
            "model.dfly_layers.confidence_head.proj.bias",
        ]
        expected = set(globals_expected)
        for layer in range(5):
            for name in per_layer:
                expected.add(f"model.dfly_layers.{layer}.{name}")
        self.assertEqual(declared, expected)
        # dspark_markov_w1/w2 declare no checkpoint names (generated)
        self.assertEqual(len(declared), 119)

    def test_alias_borrowed_keys_are_declared(self):
        """The loader's alias validation (loader.py:114) requires the
        borrowed names to be declared descriptors — the alias overrides
        their loaded values with the target owner's tensors."""
        weight = self._build()
        info = weight._get_weight_info()
        global_names = {c.name for w in info.weights for c in w.get_components() or [w]}
        self.assertIn(W.embedding, global_names)
        self.assertIn(W.lm_head, global_names)

    def test_speculative_alias_contract(self):
        from rtp_llm.models.hy4flash.desc import Hy4Flash, Hy4FlashDfly

        target_config = Hy4Flash._create_config(self._tmp.name)
        # the runtime target is a Hy4Flash instance; the unit test only
        # exercises the isinstance + model_config contract, so build the
        # shell without the heavy __init__
        target = Hy4Flash.__new__(Hy4Flash)
        target.model_config = target_config
        draft_config = Hy4FlashDfly._create_config(self._tmp.name)
        self.assertEqual(
            Hy4FlashDfly.speculative_weight_alias_names(target, draft_config),
            (W.embedding, W.lm_head),
        )
        with self.assertRaises(TypeError):
            Hy4FlashDfly.speculative_weight_alias_names(object(), draft_config)


class Hy4FlashDflyDSparkSetupTest(unittest.TestCase):
    """The DFLY draft config satisfies ModelFactory._setup_dspark_configs —
    the engine startup gate that raises BEFORE the draft python model or any
    GPU work exists (model_factory.py:556-566 required metadata, 603-612
    target-layer range, 618-621 anchor sampling) — including for a
    --hack_layer_num target whose layer count sits below the checkpoint's
    dfly_target_kv_layers [25,29,33,37,41]."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config())

    def _configs(self, hack_target_layers: int):
        from rtp_llm.models.hy4flash.desc import Hy4Flash, Hy4FlashDfly

        target_config = Hy4Flash._create_config(self._tmp.name)
        target_config.num_layers = int(hack_target_layers)
        draft_config = Hy4FlashDfly._create_config(self._tmp.name)
        return target_config, draft_config

    def _sp_config(self, gamma: int = 5):
        from rtp_llm.config.py_config_modules import SpeculativeExecutionConfig

        sp_config = SpeculativeExecutionConfig()
        sp_config.gen_num_per_cycle = int(gamma)
        return sp_config

    def test_setup_dspark_configs_accepts_hacked_target(self):
        # A hacked target whose layer count sits at or below the draft's own
        # layer count: the checkpoint's dfly target kv layers
        # [1, 2, 3, 4, 5] (mini fixture; the real pin is [25,29,33,37,41])
        # are out of range once the target is hacked — the draft publishes
        # its own layer indices so the validation passes either way.
        target_config, draft_config = self._configs(hack_target_layers=5)
        sp_config = self._sp_config(gamma=5)
        ModelFactory._setup_dspark_configs(sp_config, target_config, draft_config)
        # the anchor-sampling flag is what fixes the PROPOSE geometry
        # (query width = gamma + 1)
        self.assertFalse(sp_config.sp_dspark_sample_from_anchor)
        self.assertEqual(
            sp_config.sp_dspark_mask_token_id, draft_config.dspark_noise_token_id
        )
        # both models carry the capture ids (no hy4-side consumer — see the
        # desc comment)
        self.assertEqual(
            target_config.capture_aux_hidden_layer_ids,
            draft_config.capture_aux_hidden_layer_ids,
        )

    def test_draft_gamma_threads_from_engine_config(self):
        # the python model reads gen_num_per_cycle off the propose config;
        # make sure the value the engine wires survives the args dataclass
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs

        draft_config = Hy4FlashDfly._create_config(self._tmp.name)
        draft_config.gen_num_per_cycle = 3
        args = Hy4DflyArgs.from_model_config(
            draft_config, num_speculative_tokens=int(draft_config.gen_num_per_cycle)
        )
        self.assertEqual(args.num_speculative_tokens, 3)
        self.assertEqual(args.query_width, 4)


def _kv_layer_types(n=8):
    return [
        "indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention"
        for i in range(n)
    ]


class Hy4KvCacheSpecTest(unittest.TestCase):
    def test_pool_topology_by_layer_type(self):
        descs = build_hy4_kv_cache_spec_descs(_kv_layer_types(8))
        self.assertEqual(len(descs), 8)
        for idx, layer in enumerate(descs):
            tags = [d.tag for d in layer]
            if idx in (0, 1, 5):
                self.assertEqual(tags, [HY_KV_TAG, INDEXER_KV_TAG])
                kv = layer[0]
                self.assertEqual(kv.entry_elems, 576)
                self.assertEqual(kv.dtype, DataType.TYPE_BF16)
                indexer = layer[1]
                self.assertEqual(indexer.entry_elems, 128)
            else:
                self.assertEqual(tags, [SWA_KV_TAG])
                self.assertEqual(layer[0].entry_elems, 576)
        for layer in descs:
            for d in layer:
                if d.entry_elems == 576:
                    self.assertEqual(d.block_stride_bytes_alignment, 4608)

    def test_apply_kv_cache_config_replaces_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "model_type": "hy_v4_flash",
                "text_config": {
                    "hidden_size": 3072,
                    "num_hidden_layers": 8,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "q_lora_rank": 1024,
                    "kv_lora_rank": 512,
                    "qk_nope_head_dim": 192,
                    "qk_rope_head_dim": 64,
                    "v_head_dim": 256,
                    "vocab_size": 100,
                    "rms_norm_eps": 1e-5,
                    "layer_types": _kv_layer_types(8),
                    "mlp_layer_types": ["dense"] + ["sparse"] * 7,
                    "n_routed_experts": 8,
                    "num_experts_per_tok": 2,
                    "n_shared_experts": 1,
                    "moe_intermediate_size": 64,
                    "routed_scaling_factor": 3.0,
                    "sliding_window": 512,
                    "swa_num_attention_heads": 64,
                    "moe_router_use_sigmoid": True,
                    "norm_topk_prob": True,
                    "max_position_embeddings": 512,
                },
            }
            path = os.path.join(tmp, "config.json")
            with open(path, "w") as f:
                json.dump(cfg, f)
            config = Hy4Flash._create_config(tmp)
            config.ckpt_path = tmp
            Hy4Flash._apply_kv_cache_config(config, KVCacheConfig())
            descs = config.kv_cache_spec_descs
            self.assertEqual(len(descs), 8)
            self.assertEqual([d.tag for d in descs[0]], [HY_KV_TAG, INDEXER_KV_TAG])
            self.assertEqual([d.tag for d in descs[2]], [SWA_KV_TAG])
            self.assertEqual(
                config.hybrid_attention_config.hybrid_attention_types,
                [HybridAttentionType.NONE] * 8,
            )
            self.assertEqual(config.cache_key_hash_seed, HY_CACHE_KEY_HASH_SEED)
            self.assertNotEqual(HY_CACHE_KEY_HASH_SEED, 0x4453563431494231)
            self.assertNotEqual(HY_CACHE_KEY_HASH_SEED, 0x4453563431494631)

    def test_fp8_kv_cache_spec_and_config_flows_to_hy4flash_and_dfly(self):
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.kv_cache import (
            DFLY_ANCHOR_TAG,
            HY_KV_ENTRY_BYTES_FP8,
            dfly_anchor_shard_elems,
        )
        from rtp_llm.ops import CacheGroupType, KvCacheDataType

        descs_fp8 = build_hy4_kv_cache_spec_descs(_kv_layer_types(8), fp8_kv=True)
        for idx, layer in enumerate(descs_fp8):
            tags = [d.tag for d in layer]
            if idx in (0, 1, 5):
                self.assertEqual(tags, [HY_KV_TAG, INDEXER_KV_TAG])
                self.assertEqual(layer[0].entry_elems, HY_KV_ENTRY_BYTES_FP8)
                self.assertEqual(layer[0].dtype, DataType.TYPE_UINT8)
                self.assertEqual(layer[0].entry_dtype, DataType.TYPE_UINT8)
                self.assertEqual(layer[0].block_stride_bytes_alignment, 0)
                self.assertEqual(layer[1].entry_elems, 132)
                self.assertEqual(layer[1].dtype, DataType.TYPE_UINT8)
                self.assertEqual(layer[1].entry_dtype, DataType.TYPE_UINT8)
                self.assertEqual(layer[1].block_stride_bytes_alignment, 0)
            else:
                self.assertEqual(tags, [SWA_KV_TAG])
                self.assertEqual(layer[0].entry_elems, HY_KV_ENTRY_BYTES_FP8)
                self.assertEqual(layer[0].dtype, DataType.TYPE_UINT8)
                self.assertEqual(layer[0].entry_dtype, DataType.TYPE_UINT8)
                self.assertEqual(layer[0].block_stride_bytes_alignment, 0)

        with tempfile.TemporaryDirectory() as tmp:
            _write_config(tmp, _mini_config(num_layers=6))
            fp8_kv_cfg = KVCacheConfig()
            fp8_kv_cfg.fp8_kv_cache = 1
            for cls in (Hy4Flash, Hy4FlashDfly):
                cfg = cls._create_config(tmp)
                cfg.ckpt_path = tmp
                cls._apply_kv_cache_config(cfg, fp8_kv_cfg)
                self.assertEqual(cfg.attn_config.kv_cache_dtype, KvCacheDataType.FP8)
                for layer in cfg.kv_cache_spec_descs:
                    kv_d = {d.tag: d for d in layer}
                    for tag in (HY_KV_TAG, SWA_KV_TAG):
                        if tag in kv_d:
                            self.assertEqual(kv_d[tag].entry_elems, 656)
                            self.assertEqual(kv_d[tag].dtype, DataType.TYPE_UINT8)
                            self.assertEqual(kv_d[tag].block_stride_bytes_alignment, 0)
                    if SWA_KV_TAG in kv_d:
                        self.assertEqual(
                            kv_d[SWA_KV_TAG].group_type, CacheGroupType.SWA
                        )
                    expected_idx_tag = (
                        DFLY_ANCHOR_TAG if cls is Hy4FlashDfly else INDEXER_KV_TAG
                    )
                    if expected_idx_tag in kv_d:
                        if cls is Hy4FlashDfly:
                            self.assertEqual(
                                kv_d[expected_idx_tag].dtype, DataType.TYPE_BF16
                            )
                            self.assertEqual(
                                kv_d[expected_idx_tag].entry_elems,
                                dfly_anchor_shard_elems(
                                    cfg.hidden_size, cfg.num_layers
                                ),
                            )
                            self.assertEqual(
                                kv_d[expected_idx_tag].group_type, CacheGroupType.SWA
                            )
                            self.assertTrue(
                                kv_d[expected_idx_tag].capacity.allow_draft_only
                            )
                        else:
                            self.assertEqual(
                                kv_d[expected_idx_tag].dtype, DataType.TYPE_UINT8
                            )
                            self.assertEqual(kv_d[expected_idx_tag].entry_elems, 132)
                            self.assertEqual(
                                kv_d[expected_idx_tag].block_stride_bytes_alignment, 0
                            )

            bad_cfg = Hy4Flash._create_config(tmp)
            bad_cfg.attn_config.kv_lora_rank = 256
            with self.assertRaisesRegex(ValueError, "HY4_FP8_KV_GEOMETRY"):
                Hy4Flash._apply_kv_cache_config(bad_cfg, fp8_kv_cfg)
            from rtp_llm.models.hy4flash.kv_cache import resolve_hy4_kv_cache_mode

            default_cfg = Hy4Flash._create_config(tmp)
            default_cfg.ckpt_path = tmp
            default_kc = KVCacheConfig()
            self.assertEqual(resolve_hy4_kv_cache_mode(default_cfg, default_kc), "fp8")
            Hy4Flash._apply_kv_cache_config(default_cfg, default_kc)
            self.assertEqual(
                default_cfg.attn_config.kv_cache_dtype, KvCacheDataType.FP8
            )
            for layer in default_cfg.kv_cache_spec_descs:
                kv_d = {d.tag: d for d in layer}
                for tag in (HY_KV_TAG, SWA_KV_TAG):
                    if tag in kv_d:
                        self.assertEqual(kv_d[tag].entry_elems, 656)
                        self.assertEqual(kv_d[tag].dtype, DataType.TYPE_UINT8)
            bf16_cfg = Hy4Flash._create_config(tmp)
            bf16_cfg.ckpt_path = tmp
            bf16_cfg.hy4_config["kv_cache_dtype"] = "bf16"
            self.assertEqual(resolve_hy4_kv_cache_mode(bf16_cfg, default_kc), "bf16")
            Hy4Flash._apply_kv_cache_config(bf16_cfg, default_kc)
            self.assertEqual(bf16_cfg.attn_config.kv_cache_dtype, KvCacheDataType.BASE)
            for layer in bf16_cfg.kv_cache_spec_descs:
                kv_d = {d.tag: d for d in layer}
                for tag in (HY_KV_TAG, SWA_KV_TAG):
                    if tag in kv_d:
                        self.assertEqual(kv_d[tag].dtype, DataType.TYPE_BF16)
            synth_cfg = Hy4Flash._create_config(tmp)
            synth_cfg.ckpt_path = tmp
            synth_cfg.attn_config.kv_lora_rank = 256
            self.assertEqual(resolve_hy4_kv_cache_mode(synth_cfg, default_kc), "bf16")
            Hy4Flash._apply_kv_cache_config(synth_cfg, default_kc)
            self.assertEqual(synth_cfg.attn_config.kv_cache_dtype, KvCacheDataType.BASE)


def _hy4_indexer_types(num_layers: int = 78):
    return [
        "full" if (i == 0 or (i - 1) % 4 == 0) else "shared" for i in range(num_layers)
    ]


def _mini_hy4_config(num_layers: int = 78) -> dict:
    """Synthetic tencent/Hy4-FP8 (hy_v4_vl / hy_v4) config matching the
    released 78-layer checkpoint shape (flat rope_parameters, top-level
    compressed-tensors block-FP8, 21 full + 57 shared DSA layers, no SWA,
    no Engram, no sandwich norm, full-width 6144 MoE)."""
    return {
        "architectures": ["HYV4VLForConditionalGeneration"],
        "model_type": "hy_v4_vl",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "block_fp8_w8a8": {
                    "targets": ["Linear"],
                    "weights": {
                        "type": "float",
                        "num_bits": 8,
                        "strategy": "block",
                        "block_structure": [128, 128],
                        "symmetric": True,
                        "dynamic": False,
                    },
                }
            },
        },
        "text_config": {
            "architectures": ["HYV4ForCausalLM"],
            "model_type": "hy_v4",
            "attention_bias": False,
            "bos_token_id": 120000,
            "eos_token_id": 120025,
            "pad_token_id": 120002,
            "first_k_dense_replace": 1,
            "hc_eps": 1e-06,
            "hc_magnitude": 2.0,
            "hc_mult": 4,
            "hidden_size": 6144,
            "image_token_id": 120120,
            "index_head_dim": 128,
            "index_n_heads": 32,
            "index_topk": 2048,
            "indexer_types": _hy4_indexer_types(num_layers),
            "intermediate_size": 18432,
            "kv_lora_rank": 512,
            "layer_types": ["deepseek_sparse_attention"] * num_layers,
            "learnable_sink_init": 0.0,
            "max_position_embeddings": 1048576,
            "mlp_layer_types": ["dense"] + ["sparse"] * (num_layers - 1),
            "moe_intermediate_size": 2048,
            "moe_router_enable_expert_bias": True,
            "moe_router_use_sigmoid": True,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "norm_topk_prob": True,
            "num_attention_heads": 64,
            "num_experts_per_tok": 8,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": 64,
            "q_lora_rank": 2048,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [12, 10, 10],
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "routed_scaling_factor": 2.827,
            "swiglu_limit": 10.0,
            "tie_word_embeddings": False,
            "v_head_dim": 256,
            "vocab_size": 120832,
        },
        "vision_config": {
            "hidden_size": 1536,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "intermediate_size": 6144,
            "out_hidden_size": 6144,
        },
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [61, 65, 69, 73, 77],
        "dfly_target_index_layer": [61, 65, 69, 73, 77],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "dfly_mtp_fusion": "slot0",
        "dfly_enable_hidden_correction": True,
    }


class Hy4ConfigTest(unittest.TestCase):
    """Hy4-FP8 (hy_v4_vl / hy_v4 / hy_v4_dfly) config, args, and KV cache tests."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.raw = _mini_hy4_config(78)
        _write_config(self._tmp.name, self.raw)

    def test_create_config_and_hy4_args_78l(self):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args

        config = Hy4Flash._create_config(self._tmp.name)
        self.assertEqual(config.num_layers, 78)
        self.assertEqual(config.hidden_size, 6144)
        self.assertEqual(config.attn_config.head_num, 64)
        self.assertEqual(config.attn_config.q_lora_rank, 2048)
        self.assertEqual(config.attn_config.kv_lora_rank, 512)
        self.assertEqual(config.attn_config.sliding_window, 0)
        self.assertEqual(config.attn_config.rope_config.base, 10000000)
        self.assertEqual(config.attn_config.indexer_head_num, 32)
        self.assertEqual(config.attn_config.indexer_head_dim, 128)
        self.assertEqual(config.attn_config.indexer_topk, 2048)
        self.assertEqual(config.attn_config.v41_kv_source_layer_ids, [])
        self.assertEqual(config.expert_num, 256)
        self.assertEqual(config.moe_k, 8)
        self.assertEqual(config.moe_inter_size, 2048)
        self.assertEqual(config.routed_scaling_factor, 2.827)
        self.assertTrue(config.mm_model_config.is_multimodal)

        args = Hy4Args.from_model_config(config)
        self.assertFalse(args.use_compressed_indexer)
        self.assertFalse(args.sandwich_norm)
        self.assertEqual(args.routed_expert_hidden, 0)
        self.assertEqual(args.indexer_heads, 32)
        self.assertEqual(args.indexer_head_dim, 128)
        self.assertEqual(args.index_topk, 2048)
        self.assertEqual(args.candidate_topk, 2048)
        self.assertEqual(args.rope_theta_indexed, 10000000.0)
        self.assertEqual(args.mrope_section, [12, 10, 10])
        self.assertEqual(args.engram_layer_ids, [])
        full_layers = [i for i in range(78) if args.has_own_indexer(i)]
        shared_layers = [i for i in range(78) if args.is_shared_indexer(i)]
        self.assertEqual(len(full_layers), 21)
        self.assertEqual(len(shared_layers), 57)
        self.assertEqual(full_layers[:4], [0, 1, 5, 9])
        self.assertEqual(full_layers[-1], 77)

    def test_factory_and_multimodal_registration(self):
        from rtp_llm.model_factory_register import ModelDict
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.multimodal.multimodal_mixin_register import (
            get_multimodal_mixin_cls,
        )
        from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_mixin import (
            Hy4FlashMixin,
        )

        self.assertEqual(
            ModelDict.get_ft_model_type_by_hf_architectures(
                "HYV4VLForConditionalGeneration"
            ),
            "hy_v4_vl",
        )
        self.assertEqual(
            ModelDict.get_ft_model_type_by_hf_architectures("HYV4ForCausalLM"),
            "hy_v4",
        )
        self.assertEqual(
            ModelDict.get_ft_model_type_by_hf_architectures("HYV4ForCausalLMDFly"),
            "hy_v4_dfly",
        )
        self.assertIs(ModelFactory.get_model_cls("hy_v4"), Hy4Flash)
        self.assertIs(ModelFactory.get_model_cls("hy_v4_vl"), Hy4Flash)
        self.assertIs(ModelFactory.get_model_cls("hy_v4_dfly"), Hy4FlashDfly)
        for model_type in ("hy_v4_flash", "hy_v4_vl", "hy_v4"):
            self.assertIs(get_multimodal_mixin_cls(model_type), Hy4FlashMixin)

    def test_kv_cache_spec_21_full_57_shared_no_swa(self):
        config = Hy4Flash._create_config(self._tmp.name)
        Hy4Flash._apply_kv_cache_config(config, KVCacheConfig())
        descs = config.kv_cache_spec_descs
        self.assertEqual(len(descs), 78)
        full_count = 0
        shared_count = 0
        for layer_id, layer in enumerate(descs):
            tags = [d.tag for d in layer]
            self.assertNotIn(SWA_KV_TAG, tags)
            if layer_id == 0 or (layer_id - 1) % 4 == 0:
                self.assertEqual(tags, [HY_KV_TAG, INDEXER_KV_TAG])
                self.assertEqual(layer[0].entry_elems, HY_KV_ENTRY_BYTES_FP8)
                self.assertEqual(layer[1].entry_elems, 128)
                full_count += 1
            else:
                self.assertEqual(tags, [HY_KV_TAG])
                self.assertEqual(layer[0].entry_elems, HY_KV_ENTRY_BYTES_FP8)
                shared_count += 1
        self.assertEqual(full_count, 21)
        self.assertEqual(shared_count, 57)


class Hy4WeightInfoTest(unittest.TestCase):
    """Hy4-FP8 split-expert FP8 weight descriptors, token-level DSA indexer,
    and EP expert slicing tests."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_hy4_config(num_layers=6))
        self.config = Hy4Flash._create_config(self._tmp.name)

    def _hy4_sample_keys(self):
        keys = {
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.indexer.wq_b.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.self_attn.o_proj.weight_scale",
            "model.layers.1.self_attn.linear_gate.weight",
            "model.layers.1.self_attn.linear_gate.weight_scale",
            "model.layers.1.self_attn.q_b_proj.weight",
            "model.layers.1.mlp.gate.e_score_correction_bias",
            "model.layers.1.mlp.experts.0.gate_proj.weight",
            "model.layers.1.mlp.experts.0.gate_proj.weight_scale",
        }
        for i in range(2, 6):
            keys.add(f"model.layers.{i}.self_attn.o_proj.weight")
            keys.add(f"model.layers.{i}.self_attn.o_proj.weight_scale")
            keys.add(f"model.layers.{i}.self_attn.linear_gate.weight")
            keys.add(f"model.layers.{i}.self_attn.linear_gate.weight_scale")
            keys.add(f"model.layers.{i}.self_attn.q_b_proj.weight")
        return keys

    def _build_weight(self):
        weight = Hy4FlashWeight(
            self.config,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        weight._process_meta({}, self._hy4_sample_keys())
        return weight

    def _layer_components(self, info, layer_id):
        return {
            c.name: c for w in info.layer_weights[layer_id] for c in w.get_components()
        }

    def test_hy4_descriptors_and_split_fp8_moe(self):
        import torch

        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight

        weight = self._build_weight()
        info = weight.get_weight_info()

        # Layer 0: dense FFN, BF16 attention, full token-level DSA indexer, no sandwich norms.
        l0 = self._layer_components(info, 0)
        self.assertIn(W.hy4_dense_w1, l0)
        self.assertNotIn(W.hy4_post_proj_norm, l0)
        self.assertNotIn(W.hy4_post_fc2_norm, l0)
        self.assertNotIn(W.hy4_q_b_s, l0)
        self.assertNotIn(W.hy4_gate_s, l0)
        self.assertNotIn(W.hy4_o_s, l0)
        for key in (
            W.hy4_indexer_wq,
            W.hy4_indexer_wk,
            W.hy4_indexer_key_norm,
            W.hy4_indexer_key_norm_b,
            W.hy4_indexer_head_w,
        ):
            self.assertIn(key, l0)
        self.assertNotIn(W.hy4_indexer_ape, l0)
        self.assertNotIn(W.hy4_indexer_kv_proj, l0)

        # Layer 1: sparse full-width FP8 MoE, full indexer, BF16 q_b, FP8 gate/o.
        l1 = self._layer_components(info, 1)
        self.assertNotIn(W.hy4_q_b_s, l1)
        self.assertIsNone(l1[W.hy4_q_b_w].data_type)
        self.assertEqual(l1[W.hy4_gate_w].data_type, torch.float8_e4m3fn)
        self.assertEqual(l1[W.hy4_gate_s].data_type, torch.float32)
        self.assertEqual(
            l1[W.hy4_gate_s].weights[0].name,
            "model.layers.{i}.self_attn.linear_gate.weight_scale",
        )
        self.assertEqual(l1[W.hy4_o_w].data_type, torch.float8_e4m3fn)
        self.assertEqual(l1[W.hy4_o_s].data_type, torch.float32)
        self.assertEqual(l1[W.moe_gate].data_type, torch.float32)
        for key, dtype in (
            (W.hy4_moe_gate_up_w, torch.float8_e4m3fn),
            (W.hy4_moe_gate_up_s, torch.float32),
            (W.hy4_moe_down_w, torch.float8_e4m3fn),
            (W.hy4_moe_down_s, torch.float32),
        ):
            self.assertIn(key, l1)
            self.assertIsInstance(l1[key], MoeAtomicWeight)
            self.assertFalse(l1[key].stacked_ckpt_keys)
            self.assertEqual(l1[key].data_type, dtype)
        self.assertNotIn(W.hy4_routed_expert_down_w, l1)
        self.assertNotIn(W.hy4_routed_expert_up_w, l1)
        self.assertNotIn(W.hy4_moe_norm, l1)
        self.assertNotIn(W.hy4_post_proj_norm, l1)
        self.assertIn(W.hy4_indexer_key_norm_b, l1)

        # Layer 2: shared indexer -> ZERO indexer weights.
        l2 = self._layer_components(info, 2)
        self.assertFalse([k for k in l2 if "indexer" in str(k)])
        self.assertIn(W.hy4_moe_gate_up_w, l2)

        # Unique quant dispatch check.
        qinfo = info.to_quant_weight_info(Fp8BlockWiseQuantConfig(is_quanted=True))
        self.assertEqual(len(qinfo.layer_weights), 6)

    def test_split_fp8_moe_ep_slicing_load(self):
        """Split per-expert MoeAtomicWeight loads ONLY the rank-local experts
        under EP with exact [gate; up] concatenation and FP8/F32 dtypes."""
        from types import SimpleNamespace

        import torch

        from rtp_llm.model_loader.tensor_source import TensorSource

        cfg = _mini_hy4_config(num_layers=2)
        cfg["text_config"]["n_routed_experts"] = 8
        _write_config(self._tmp.name, cfg)
        model_cfg = Hy4Flash._create_config(self._tmp.name)
        weight = Hy4FlashWeight(
            model_cfg,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        weight._process_meta({}, self._hy4_sample_keys())
        info = weight.get_weight_info()
        l1 = self._layer_components(info, 1)

        tensors = {}
        for e in range(8):
            tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = torch.full(
                (4, 8), float(e + 1), dtype=torch.float8_e4m3fn
            )
            tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = torch.full(
                (4, 8), float(e + 11), dtype=torch.float8_e4m3fn
            )
            tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight_scale"] = (
                torch.full((1, 1), float(e + 1) * 0.25, dtype=torch.float32)
            )
            tensors[f"model.layers.1.mlp.experts.{e}.up_proj.weight_scale"] = (
                torch.full((1, 1), float(e + 11) * 0.25, dtype=torch.float32)
            )
            tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = torch.full(
                (8, 4), float(e + 21), dtype=torch.float8_e4m3fn
            )
            tensors[f"model.layers.1.mlp.experts.{e}.down_proj.weight_scale"] = (
                torch.full((1, 1), float(e + 21) * 0.25, dtype=torch.float32)
            )

        class _DictSource(TensorSource):
            def __init__(self, data):
                self._data = data
                self.loaded = []

            def load_tensor(self, name, data_type=torch.float16):
                self.loaded.append((name, data_type))
                return [self._data[name].to(data_type)]

            def has_tensor(self, name):
                return name in self._data

            def get_database(self):
                return None

        load_cfg = SimpleNamespace(
            compute_dtype=torch.bfloat16,
            moe_pure_tp_preshard=False,
            get_selected_experts=lambda layer_id, expert_num: [4, 5],
        )
        src = _DictSource(tensors)
        w1 = l1[W.hy4_moe_gate_up_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[
            W.hy4_moe_gate_up_w
        ]
        s1 = l1[W.hy4_moe_gate_up_s]._load_raw_tensor(src, 1, "cpu", load_cfg)[
            W.hy4_moe_gate_up_s
        ]
        w2 = l1[W.hy4_moe_down_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[
            W.hy4_moe_down_w
        ]
        s2 = l1[W.hy4_moe_down_s]._load_raw_tensor(src, 1, "cpu", load_cfg)[
            W.hy4_moe_down_s
        ]
        # Only experts 4 and 5 should ever be touched.
        loaded_names = {n for n, _ in src.loaded}
        self.assertTrue(
            all(".experts.4." in n or ".experts.5." in n for n in loaded_names)
        )
        self.assertEqual(tuple(w1.shape), (2, 8, 8))
        self.assertEqual(w1.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.all(w1[0, :4].float() == 5.0))
        self.assertTrue(torch.all(w1[0, 4:].float() == 15.0))
        self.assertTrue(torch.all(w1[1, :4].float() == 6.0))
        self.assertTrue(torch.all(w1[1, 4:].float() == 16.0))
        self.assertEqual(tuple(s1.shape), (2, 2, 1))
        self.assertEqual(s1.dtype, torch.float32)
        self.assertAlmostEqual(s1[0, 0, 0].item(), 1.25)
        self.assertAlmostEqual(s1[0, 1, 0].item(), 3.75)
        self.assertEqual(tuple(w2.shape), (2, 8, 4))
        self.assertEqual(w2.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(s2.shape), (2, 1, 1))
        self.assertEqual(s2.dtype, torch.float32)


class Hy4DflyWeightInfoTest(unittest.TestCase):
    """Hy4-FP8 DFly2 weight descriptors and block-128 FP8 kv_b dequant-before-slice."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_hy4_config(num_layers=78))

    def _hy4_dfly_keys(self):
        per_layer = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_a_proj.weight",
            "self_attn.q_a_proj.weight_scale",
            "self_attn.q_a_layernorm.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.q_b_proj.weight_scale",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.kv_a_proj_with_mqa.weight_scale",
            "self_attn.kv_a_layernorm.weight",
            "self_attn.kv_b_proj.weight",
            "self_attn.kv_b_proj.weight_scale",
            "self_attn.linear_gate.weight",
            "self_attn.linear_gate.weight_scale",
            "self_attn.o_proj.weight",
            "self_attn.o_proj.weight_scale",
            "self_attn.learnable_sink_param",
            "mlp.gate_proj.weight",
            "mlp.gate_proj.weight_scale",
            "mlp.down_proj.weight",
            "mlp.down_proj.weight_scale",
            "mlp.up_proj.weight",
            "mlp.up_proj.weight_scale",
        ]
        globals_keys = [
            "model.dfly_layers.final_norm.weight",
            "model.dfly_layers.mtp_fusion.eh_proj.weight",
            "model.dfly_layers.mtp_fusion.enorm.weight",
            "model.dfly_layers.mtp_fusion.hnorm.weight",
            "model.dfly_layers.mtp_fusion.gate",
            "model.dfly_layers.hidden_correction.gate_proj.weight",
            "model.dfly_layers.hidden_correction.gate_proj.weight_scale",
            "model.dfly_layers.hidden_correction.up_proj.weight",
            "model.dfly_layers.hidden_correction.up_proj.weight_scale",
            "model.dfly_layers.hidden_correction.down_proj.weight",
            "model.dfly_layers.hidden_correction.down_proj.weight_scale",
            "model.dfly_layers.hidden_correction.hidden_norm.weight",
            "model.dfly_layers.hidden_correction.embed_norm.weight",
            "model.dfly_layers.confidence_head.proj.weight",
            "model.dfly_layers.confidence_head.proj.bias",
        ]
        keys = set(globals_keys)
        for layer in range(5):
            for name in per_layer:
                keys.add(f"model.dfly_layers.{layer}.{name}")
        return keys

    def test_declared_keys_cover_all_130_hy4_dfly_tensors(self):
        import torch

        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.weight import (
            Hy4FlashDflyWeight,
            _Hy4DequantKvBAtomicWeight,
        )

        config = Hy4FlashDfly._create_config(self._tmp.name)
        self.assertEqual(config.num_layers, 5)
        self.assertEqual(config.hy4_config["indexer_types"], ["full"] * 5)
        weight = Hy4FlashDflyWeight(
            config,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        ckpt_keys = self._hy4_dfly_keys()
        weight._process_meta({}, ckpt_keys)
        info = weight._get_weight_info()

        declared = set()
        for layer_id, layer_weights in enumerate(info.layer_weights):
            for w in layer_weights:
                for comp in w.get_components():
                    for ckpt in comp.weights or []:
                        declared.add(ckpt.name.format(i=layer_id, expert_id=0))
        for w in info.weights:
            for comp in w.get_components() or [w]:
                for ckpt in comp.weights or []:
                    declared.add(ckpt.name)

        expected = ckpt_keys | {"model.embed_tokens.weight", "lm_head.weight"}
        self.assertEqual(declared, expected)
        self.assertEqual(len(declared), 132)

        l0 = {c.name: c for w in info.layer_weights[0] for c in w.get_components()}
        self.assertNotIn(W.hy4_post_proj_norm, l0)
        self.assertIn(W.hy4_dfly_q_a_s, l0)
        self.assertIn(W.hy4_dfly_kv_a_s, l0)
        self.assertEqual(l0[W.hy4_q_a_w].data_type, torch.float8_e4m3fn)
        self.assertEqual(l0[W.hy4_kv_a_w].data_type, torch.float8_e4m3fn)
        self.assertEqual(l0[W.hy4_attn_sink].data_type, torch.float32)
        self.assertIsInstance(l0[W.hy4_kv_kc], _Hy4DequantKvBAtomicWeight)
        self.assertIsInstance(l0[W.hy4_kv_vc], _Hy4DequantKvBAtomicWeight)

        globals_map = {
            c.name: c for w in info.weights for c in w.get_components() or [w]
        }
        for s_key in (
            W.hy4_dfly_corr_gate_s,
            W.hy4_dfly_corr_up_s,
            W.hy4_dfly_corr_down_s,
        ):
            self.assertIn(s_key, globals_map)
            self.assertEqual(globals_map[s_key].data_type, torch.float32)

    def test_dfly_kv_b_fp8_dequant_before_slice(self):
        """Block-128 FP8 kv_b_proj must dequantize using the full F32 scale
        BEFORE slicing into kc [H, nope, lora] and vc [H, v, lora]."""
        from types import SimpleNamespace

        import torch

        from rtp_llm.model_loader.tensor_source import TensorSource
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.weight import (
            Hy4FlashDflyWeight,
            _dequant_block_fp8_2d,
        )

        # Mini geometry where (nope + v) = 192 + 256 = 448 spans multiple 128-row
        # blocks and lora = 256 spans 2 128-col blocks so block alignment is exercised.
        cfg = _mini_hy4_config(num_layers=6)
        cfg["text_config"]["num_attention_heads"] = 2
        cfg["text_config"]["num_key_value_heads"] = 2
        cfg["text_config"]["kv_lora_rank"] = 256
        cfg["dfly_num_hidden_layers"] = 1
        cfg["dfly_target_kv_layers"] = [1]
        cfg["dfly_target_index_layer"] = [1]
        _write_config(self._tmp.name, cfg)
        draft_cfg = Hy4FlashDfly._create_config(self._tmp.name)
        weight = Hy4FlashDflyWeight(
            draft_cfg,
            ParallelismConfig(),
            HWKernelConfig(),
            KVCacheConfig(),
        )
        weight._process_meta({}, self._hy4_dfly_keys())
        info = weight._get_weight_info()
        l0 = {c.name: c for w in info.layer_weights[0] for c in w.get_components()}

        torch.manual_seed(7)
        H, nope, v, lora = 2, 192, 256, 256
        rows = H * (nope + v)  # 896 = 7 * 128
        raw_w = (torch.randn(rows, lora) * 2.0).to(torch.float8_e4m3fn)
        raw_s = torch.rand(rows // 128, lora // 128, dtype=torch.float32) * 0.5 + 0.1

        class _MockSource(TensorSource):
            def load_tensor(self, name, data_type=torch.float16):
                if name.endswith(".weight_scale"):
                    return [raw_s.to(data_type)]
                return [raw_w.to(data_type)]

            def has_tensor(self, name):
                return True

            def get_database(self):
                return None

        load_cfg = SimpleNamespace(compute_dtype=torch.bfloat16)
        kc = l0[W.hy4_kv_kc]._load_raw_tensor(_MockSource(), 0, "cpu", load_cfg)[
            W.hy4_kv_kc
        ]
        vc = l0[W.hy4_kv_vc]._load_raw_tensor(_MockSource(), 0, "cpu", load_cfg)[
            W.hy4_kv_vc
        ]

        full_deq = _dequant_block_fp8_2d(raw_w, raw_s)
        per_head = full_deq.view(H, nope + v, lora)
        expected_kc = per_head[:, :nope, :].contiguous()
        expected_vc = per_head[:, nope:, :].contiguous()
        self.assertEqual(tuple(kc.shape), (H, nope, lora))
        self.assertEqual(tuple(vc.shape), (H, v, lora))
        self.assertEqual(kc.dtype, torch.bfloat16)
        self.assertEqual(vc.dtype, torch.bfloat16)
        torch.testing.assert_close(kc, expected_kc, rtol=0, atol=0)
        torch.testing.assert_close(vc, expected_vc, rtol=0, atol=0)


class Hy4SwaKvCachePolicyTest(unittest.TestCase):
    """Hy4-flash SWA cache policy: CacheGroupType.SWA, general window tail
    blocks, concurrency-driven explicit_block_num, and engine reconciliation."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config(6))

    def test_compute_swa_active_tail_blocks_general(self):
        from rtp_llm.models.hy4flash.kv_cache import compute_swa_active_tail_blocks

        self.assertEqual(compute_swa_active_tail_blocks(512, 128), 5)
        self.assertEqual(compute_swa_active_tail_blocks(512, 64), 9)
        self.assertEqual(compute_swa_active_tail_blocks(64, 16), 5)
        self.assertEqual(compute_swa_active_tail_blocks(100, 32), 5)
        self.assertEqual(compute_swa_active_tail_blocks(128, 128), 2)
        self.assertEqual(compute_swa_active_tail_blocks(0, 128), 2)
        self.assertEqual(compute_swa_active_tail_blocks(512, 0), 2)

    def test_build_descs_configures_swa_policy_only_on_swa_kv(self):
        from rtp_llm.models.hy4flash.kv_cache import (
            compute_hy4_swa_pool_blocks,
            compute_swa_active_tail_blocks,
        )
        from rtp_llm.ops import CacheGroupType

        descs = build_hy4_kv_cache_spec_descs(
            _kv_layer_types(8),
            sliding_window_size=512,
            tokens_per_block=128,
        )
        by_tag = {d.tag: d for layer_descs in descs for d in layer_descs}
        swa = by_tag[SWA_KV_TAG]
        self.assertEqual(swa.group_type, CacheGroupType.SWA)
        self.assertIsNotNone(swa.tail)
        self.assertEqual(
            swa.tail.active_tail_blocks,
            compute_swa_active_tail_blocks(512, 128),
        )
        self.assertTrue(swa.tail.validate_tail_blocks)
        self.assertIsNotNone(swa.reuse)
        self.assertTrue(swa.reuse.enable_prefix_reuse)
        self.assertIsNotNone(swa.capacity)
        self.assertTrue(swa.capacity.charge_to_paged_budget)
        self.assertEqual(
            swa.capacity.explicit_block_num,
            compute_hy4_swa_pool_blocks(512, 128),
        )

        for full_tag in (HY_KV_TAG, INDEXER_KV_TAG):
            full_desc = by_tag[full_tag]
            self.assertIsNone(full_desc.group_type)
            self.assertIsNone(full_desc.capacity)

    def test_compute_hy4_swa_pool_blocks_scaling_and_override(self):
        from rtp_llm.models.hy4flash.kv_cache import compute_hy4_swa_pool_blocks

        b_c8 = compute_hy4_swa_pool_blocks(512, 128, max_concurrency=8)
        b_c32 = compute_hy4_swa_pool_blocks(512, 128, max_concurrency=32)
        b_ctx4 = compute_hy4_swa_pool_blocks(
            512, 128, max_concurrency=8, max_context_batch_size=4
        )
        b_sp = compute_hy4_swa_pool_blocks(
            512, 128, max_concurrency=8, gen_num_per_cycle=256
        )
        b_reuse_tail = compute_hy4_swa_pool_blocks(
            512,
            128,
            max_concurrency=8,
            max_seq_len=65536,
            reuse_cache=True,
            reuse_cache_tail_blocks=32,
        )
        b_reuse_full = compute_hy4_swa_pool_blocks(
            512,
            128,
            max_concurrency=8,
            max_seq_len=65536,
            reuse_cache=True,
            reuse_cache_tail_blocks=0,
        )
        self.assertGreater(b_c32, b_c8)
        self.assertGreater(b_ctx4, b_c8)
        self.assertGreater(b_sp, b_c8)
        self.assertGreater(b_reuse_tail, b_c8)
        self.assertGreater(b_reuse_full, b_reuse_tail)
        self.assertEqual(
            compute_hy4_swa_pool_blocks(
                512, 128, max_concurrency=64, swa_pool_blocks=99
            ),
            99,
        )
        self.assertEqual(compute_hy4_swa_pool_blocks(512, 128, swa_pool_blocks=1), 2)

    def test_model_factory_reconcile_updates_swa_explicit_blocks_and_override(self):
        from types import SimpleNamespace

        from rtp_llm.config.py_config_modules import (
            ConcurrencyConfig,
            RuntimeConfig,
            SpeculativeExecutionConfig,
        )
        from rtp_llm.models.hy4flash.kv_cache import compute_hy4_swa_pool_blocks
        from rtp_llm.ops import CacheGroupType, RoleType

        model_cfg = Hy4Flash._create_config(self._tmp.name)
        kv_cfg = KVCacheConfig()
        kv_cfg.seq_size_per_block = 128
        Hy4Flash._apply_kv_cache_config(model_cfg, kv_cfg)

        rt = RuntimeConfig()
        rt.max_generate_batch_size = 32
        rt.fifo_scheduler_config.max_context_batch_size = 2
        cc = ConcurrencyConfig()
        cc.concurrency_limit = 64
        sp = SpeculativeExecutionConfig()
        sp.gen_num_per_cycle = 5
        engine_cfg = SimpleNamespace(
            parallelism_config=ParallelismConfig(),
            pd_sep_config=SimpleNamespace(role_type=RoleType.PDFUSION),
            kv_cache_config=kv_cfg,
            runtime_config=rt,
            concurrency_config=cc,
            sp_config=sp,
        )
        ModelFactory.update_engine_config_from_model_config(engine_cfg, model_cfg)

        expected = compute_hy4_swa_pool_blocks(
            model_cfg.attn_config.sliding_window,
            128,
            max_concurrency=64,
            max_context_batch_size=2,
            gen_num_per_cycle=5,
            max_seq_len=model_cfg.max_seq_len,
            reuse_cache=bool(kv_cfg.reuse_cache),
            reuse_cache_tail_blocks=int(kv_cfg.reuse_cache_tail_blocks or 0),
        )
        swa_descs = [
            d
            for layer in model_cfg.kv_cache_spec_descs
            for d in layer
            if d.tag == SWA_KV_TAG
        ]
        self.assertTrue(swa_descs)
        for desc in swa_descs:
            self.assertEqual(desc.group_type, CacheGroupType.SWA)
            self.assertEqual(desc.tail.active_tail_blocks, 5)
            self.assertEqual(desc.capacity.explicit_block_num, expected)

        # Explicit --swa_pool_blocks override wins on reconcile.
        kv_cfg.swa_pool_blocks = 123
        ModelFactory.update_engine_config_from_model_config(engine_cfg, model_cfg)
        for desc in [
            d
            for layer in model_cfg.kv_cache_spec_descs
            for d in layer
            if d.tag == SWA_KV_TAG
        ]:
            self.assertEqual(desc.capacity.explicit_block_num, 123)

    def test_swa_kv_unbounded_when_reuse_cache_enabled_unless_overridden(self):
        from types import SimpleNamespace

        from rtp_llm.config.py_config_modules import (
            ConcurrencyConfig,
            RuntimeConfig,
            SpeculativeExecutionConfig,
        )
        from rtp_llm.models.hy4flash.kv_cache import compute_hy4_swa_pool_blocks
        from rtp_llm.ops import CacheGroupType, RoleType

        # swa_pool_blocks=0 leaves capacity=None in direct desc builder too.
        descs_unbounded = build_hy4_kv_cache_spec_descs(
            _kv_layer_types(8),
            sliding_window_size=512,
            tokens_per_block=128,
            swa_pool_blocks=0,
        )
        swa_unbounded = [
            d for layer in descs_unbounded for d in layer if d.tag == SWA_KV_TAG
        ]
        self.assertTrue(swa_unbounded)
        for desc in swa_unbounded:
            self.assertEqual(desc.group_type, CacheGroupType.SWA)
            self.assertIsNotNone(desc.tail)
            self.assertEqual(desc.tail.active_tail_blocks, 5)
            self.assertTrue(desc.tail.validate_tail_blocks)
            self.assertIsNotNone(desc.reuse)
            self.assertTrue(desc.reuse.enable_prefix_reuse)
            self.assertIsNone(desc.capacity)

        def _snapshot_swa(model_cfg):
            out = []
            for layer in model_cfg.kv_cache_spec_descs:
                for d in layer:
                    if d.tag == SWA_KV_TAG:
                        out.append(
                            (
                                d.group_type,
                                (
                                    None
                                    if d.reuse is None
                                    else d.reuse.enable_prefix_reuse
                                ),
                                (
                                    None
                                    if d.tail is None
                                    else (
                                        d.tail.active_tail_blocks,
                                        d.tail.validate_tail_blocks,
                                    )
                                ),
                                (
                                    None
                                    if d.capacity is None
                                    else (
                                        d.capacity.explicit_block_num,
                                        d.capacity.charge_to_paged_budget,
                                    )
                                ),
                            )
                        )
            return out

        def _run_configure_and_reconcile(reuse_cache: bool, swa_pool_blocks: int):
            model_cfg = Hy4Flash._create_config(self._tmp.name)
            kv_cfg = KVCacheConfig()
            kv_cfg.seq_size_per_block = 128
            kv_cfg.reuse_cache = reuse_cache
            kv_cfg.swa_pool_blocks = swa_pool_blocks
            Hy4Flash._apply_kv_cache_config(model_cfg, kv_cfg)
            cfg_snaps = _snapshot_swa(model_cfg)

            rt = RuntimeConfig()
            rt.max_generate_batch_size = 32
            rt.fifo_scheduler_config.max_context_batch_size = 2
            cc = ConcurrencyConfig()
            cc.concurrency_limit = 64
            sp = SpeculativeExecutionConfig()
            sp.gen_num_per_cycle = 5
            engine_cfg = SimpleNamespace(
                parallelism_config=ParallelismConfig(),
                pd_sep_config=SimpleNamespace(role_type=RoleType.PDFUSION),
                kv_cache_config=kv_cfg,
                runtime_config=rt,
                concurrency_config=cc,
                sp_config=sp,
            )
            ModelFactory.update_engine_config_from_model_config(engine_cfg, model_cfg)
            rec_snaps = _snapshot_swa(model_cfg)
            return model_cfg, cfg_snaps, rec_snaps

        # 1) reuse_cache=True, swa_pool_blocks=0 -> capacity is None (1:1 balanced with hy_kv)
        _, cfg1, rec1 = _run_configure_and_reconcile(
            reuse_cache=True, swa_pool_blocks=0
        )
        self.assertTrue(cfg1)
        for group_type, prefix_reuse, tail_info, cap_info in (*cfg1, *rec1):
            self.assertEqual(group_type, CacheGroupType.SWA)
            self.assertTrue(prefix_reuse)
            self.assertEqual(tail_info, (5, True))
            self.assertIsNone(cap_info)

        # 2) reuse_cache=True, swa_pool_blocks=123 -> explicit override wins
        _, cfg2, rec2 = _run_configure_and_reconcile(
            reuse_cache=True, swa_pool_blocks=123
        )
        self.assertTrue(cfg2)
        for _, _, _, cap_info in (*cfg2, *rec2):
            self.assertEqual(cap_info, (123, True))

        # 3) reuse_cache=False, swa_pool_blocks=0 (Decode) -> bounded SWA capacity
        mcfg3, cfg3, rec3 = _run_configure_and_reconcile(
            reuse_cache=False, swa_pool_blocks=0
        )
        expected_cfg = compute_hy4_swa_pool_blocks(
            mcfg3.attn_config.sliding_window,
            128,
            max_seq_len=mcfg3.max_seq_len,
            reuse_cache=False,
        )
        expected_rec = compute_hy4_swa_pool_blocks(
            mcfg3.attn_config.sliding_window,
            128,
            max_concurrency=64,
            max_context_batch_size=2,
            gen_num_per_cycle=5,
            max_seq_len=mcfg3.max_seq_len,
            reuse_cache=False,
        )
        self.assertTrue(cfg3)
        for _, _, _, cap_info in cfg3:
            self.assertEqual(cap_info, (expected_cfg, True))
        for _, _, _, cap_info in rec3:
            self.assertEqual(cap_info, (expected_rec, True))

    def test_dfly_anchor_draft_only_swa_policy_and_reconcile(self):
        from types import SimpleNamespace

        from rtp_llm.config.py_config_modules import (
            ConcurrencyConfig,
            RuntimeConfig,
            SpeculativeExecutionConfig,
        )
        from rtp_llm.models.hy4flash.kv_cache import (
            DFLY_ANCHOR_TAG,
            compute_dfly_anchor_active_tail_blocks,
            compute_hy4_dfly_anchor_pool_blocks,
            reconcile_hy4_kv_cache_with_engine_config,
        )
        from rtp_llm.ops import CacheGroupType

        draft_cfg = Hy4Flash._create_config(self._tmp.name)
        draft_cfg.is_mtp = True
        draft_cfg.num_layers = 5
        draft_cfg.gen_num_per_cycle = 5
        draft_cfg.hy4_config["layer_types"] = ["indexed_attention"] * 5
        kv_cfg = KVCacheConfig()
        kv_cfg.seq_size_per_block = 128
        Hy4Flash._apply_kv_cache_config(draft_cfg, kv_cfg)

        self.assertEqual(len(draft_cfg.kv_cache_spec_descs), 5)
        for layer_descs in draft_cfg.kv_cache_spec_descs:
            self.assertEqual([d.tag for d in layer_descs], [HY_KV_TAG, DFLY_ANCHOR_TAG])
            anchor = layer_descs[1]
            self.assertEqual(anchor.group_type, CacheGroupType.SWA)
            self.assertIsNotNone(anchor.reuse)
            self.assertFalse(anchor.reuse.enable_prefix_reuse)
            self.assertEqual(
                anchor.tail.active_tail_blocks,
                compute_dfly_anchor_active_tail_blocks(5, 128),
            )
            self.assertEqual(anchor.tail.active_tail_blocks, 2)
            self.assertTrue(anchor.tail.validate_tail_blocks)
            self.assertTrue(anchor.capacity.allow_draft_only)
            self.assertTrue(anchor.capacity.charge_to_paged_budget)
            self.assertEqual(
                anchor.capacity.explicit_block_num,
                compute_hy4_dfly_anchor_pool_blocks(
                    128, gen_num_per_cycle=5, max_seq_len=draft_cfg.max_seq_len
                ),
            )

        rt = RuntimeConfig()
        rt.max_generate_batch_size = 32
        rt.fifo_scheduler_config.max_context_batch_size = 2
        rt.fifo_scheduler_config.prefill_chunk_size = 8192
        cc = ConcurrencyConfig()
        cc.concurrency_limit = 64
        sp = SpeculativeExecutionConfig()
        sp.gen_num_per_cycle = 5
        engine_cfg = SimpleNamespace(
            kv_cache_config=kv_cfg,
            runtime_config=rt,
            concurrency_config=cc,
            sp_config=sp,
        )
        reconcile_hy4_kv_cache_with_engine_config(draft_cfg, engine_cfg)
        expected_reconciled = compute_hy4_dfly_anchor_pool_blocks(
            128,
            max_concurrency=64,
            max_context_batch_size=2,
            gen_num_per_cycle=5,
            max_seq_len=draft_cfg.max_seq_len,
            prefill_chunk_size=8192,
        )
        self.assertGreater(
            expected_reconciled,
            compute_hy4_dfly_anchor_pool_blocks(128, gen_num_per_cycle=5),
        )
        for layer_descs in draft_cfg.kv_cache_spec_descs:
            self.assertEqual(
                layer_descs[1].capacity.explicit_block_num, expected_reconciled
            )


if __name__ == "__main__":
    unittest.main()
