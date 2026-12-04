import json
import os
import tempfile
import unittest
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.models.hy4flash import Hy4Flash, Hy4FlashWeight
from rtp_llm.models.hy4flash.kv_cache import (HY_CACHE_KEY_HASH_SEED, HY_KV_TAG, INDEXER_KV_TAG, SWA_KV_TAG,
    build_hy4_kv_cache_spec_descs)
from rtp_llm.ops import DataType, HWKernelConfig, HybridAttentionType, ParallelismConfig
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (make_mini_hy4_config_dict as _mini_config, write_config_json as _write_config)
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
        self.assertEqual(config.mm_related_params.config["hy4_config"]["vision_config"]["hidden_size"], 1152,)
    def test_factory_registration(self):
        from rtp_llm.model_factory_register import ModelDict
        self.assertEqual(
            ModelDict.get_ft_model_type_by_hf_architectures("HYV4FlashForConditionalGeneration"),
            "hy_v4_flash",
        )
        cls = ModelFactory.get_model_cls("hy_v4_flash")
        self.assertIs(cls, Hy4Flash)
class Hy4FlashWeightInfoTest(unittest.TestCase):
    def _build_weight(self, config, weight_keys=None):
        weight = Hy4FlashWeight(config, ParallelismConfig(), HWKernelConfig(), KVCacheConfig(),)
        keys = set(weight_keys or [])
        keys.add("model.layers.1.mlp.gate.e_score_correction_bias")
        keys.add("model.layers.0.self_attn.q_a_proj.weight")
        weight._process_meta({}, keys)
        return weight
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_config())
        self.config = Hy4Flash._create_config(self._tmp.name)
    def test_stacked_fp8_moe_preserves_e4m3_dtype_on_load(self):
        from types import SimpleNamespace
        import torch
        from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
        from rtp_llm.model_loader.tensor_source import TensorSource
        keys = {"model.layers.1.mlp.experts.gate_up_proj", "model.layers.1.mlp.experts.gate_up_proj_scale_inv",
            "model.layers.1.mlp.experts.down_proj", "model.layers.1.mlp.experts.down_proj_scale_inv"}
        weight = self._build_weight(self.config, weight_keys=keys)
        info = weight.get_weight_info()
        l1 = {c.name: c for w in info.layer_weights[1] for c in w.get_components()}
        for key in (W.hy4_moe_gate_up_w, W.hy4_moe_down_w):
            self.assertEqual(type(l1[key]), MoeAtomicWeight)
            self.assertTrue(l1[key].stacked_ckpt_keys)
            self.assertEqual(l1[key].data_type, torch.float8_e4m3fn)
        n_exp = int(self.config.expert_num)
        raw_gu = torch.ones((n_exp, 16, 8), dtype=torch.float8_e4m3fn)
        raw_dn = torch.ones((n_exp, 8, 8), dtype=torch.float8_e4m3fn)
        data = {"model.layers.1.mlp.experts.gate_up_proj": raw_gu, "model.layers.1.mlp.experts.down_proj": raw_dn,}
        class _StackedSource(TensorSource):
            def load_tensor(self, name, data_type=torch.float16):
                return [data[name].to(data_type)]
            def has_tensor(self, name):
                return name in data
            def get_database(self):
                return None
        load_cfg = SimpleNamespace(compute_dtype=torch.bfloat16, moe_pure_tp_preshard=False,
            get_selected_experts=lambda layer_id, expert_num: [0, 1])
        src = _StackedSource()
        w1 = l1[W.hy4_moe_gate_up_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[W.hy4_moe_gate_up_w]
        w2 = l1[W.hy4_moe_down_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[W.hy4_moe_down_w]
        self.assertEqual(w1.dtype, torch.float8_e4m3fn)
        self.assertEqual(w2.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(w1.shape), (2, 16, 8))
        self.assertEqual(tuple(w2.shape), (2, 8, 8))
def _kv_layer_types(n=8):
    return ["indexed_attention" if i < 2 or (i - 1) % 4 == 0 else "sliding_attention" for i in range(n)]
class Hy4KvCacheSpecTest(unittest.TestCase):
    def test_fp8_kv_cache_spec_and_config_flows_to_hy4flash_and_dfly(self):
        from rtp_llm.ops import CacheGroupType, KvCacheDataType
        from rtp_llm.models.hy4flash.desc import Hy4FlashDfly
        from rtp_llm.models.hy4flash.kv_cache import (DFLY_ANCHOR_TAG, HY_KV_ENTRY_BYTES_FP8,
            dfly_anchor_shard_elems)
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
                        self.assertEqual(kv_d[SWA_KV_TAG].group_type, CacheGroupType.SWA)
                    expected_idx_tag = (DFLY_ANCHOR_TAG if cls is Hy4FlashDfly else INDEXER_KV_TAG)
                    if expected_idx_tag in kv_d:
                        if cls is Hy4FlashDfly:
                            self.assertEqual(kv_d[expected_idx_tag].dtype, DataType.TYPE_BF16)
                            self.assertEqual(
                                kv_d[expected_idx_tag].entry_elems,
                                dfly_anchor_shard_elems(cfg.hidden_size, cfg.num_layers),
                            )
                            self.assertEqual(kv_d[expected_idx_tag].group_type, CacheGroupType.SWA)
                            self.assertTrue(kv_d[expected_idx_tag].capacity.allow_draft_only)
                        else:
                            self.assertEqual(kv_d[expected_idx_tag].dtype, DataType.TYPE_UINT8)
                            self.assertEqual(kv_d[expected_idx_tag].entry_elems, 132)
                            self.assertEqual(kv_d[expected_idx_tag].block_stride_bytes_alignment, 0)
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
            self.assertEqual(default_cfg.attn_config.kv_cache_dtype, KvCacheDataType.FP8)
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
    return ["full" if (i == 0 or (i - 1) % 4 == 0) else "shared" for i in range(num_layers)]
def _mini_hy4_config(num_layers: int = 78) -> dict:
    return {
        "architectures": ["HYV4VLForConditionalGeneration"],
        "model_type": "hy_v4_vl",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "block_fp8_w8a8": {
                    "targets": ["Linear"],
                    "weights": {"type": "float", "num_bits": 8, "strategy": "block", "block_structure": [128, 128],
                        "symmetric": True, "dynamic": False},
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
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_theta": 10000000,
                "rope_type": "default"},
            "routed_scaling_factor": 2.827,
            "swiglu_limit": 10.0,
            "tie_word_embeddings": False,
            "v_head_dim": 256,
            "vocab_size": 120832,
        },
        "vision_config": {"hidden_size": 1536, "num_hidden_layers": 40, "num_attention_heads": 16,
            "intermediate_size": 6144, "out_hidden_size": 6144},
        "dfly_num_hidden_layers": 5,
        "dfly_target_kv_layers": [61, 65, 69, 73, 77],
        "dfly_target_index_layer": [61, 65, 69, 73, 77],
        "dfly_target_index_topk": 2048,
        "dfly_mask_token_id": 120009,
        "dfly_mtp_fusion": "slot0",
        "dfly_enable_hidden_correction": True,
    }
class Hy4ConfigTest(unittest.TestCase):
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
class Hy4WeightInfoTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        _write_config(self._tmp.name, _mini_hy4_config(num_layers=6))
        self.config = Hy4Flash._create_config(self._tmp.name)
    def _hy4_sample_keys(self):
        keys = {"model.layers.0.self_attn.o_proj.weight", "model.layers.0.self_attn.indexer.wq_b.weight",
            "model.layers.1.self_attn.o_proj.weight", "model.layers.1.self_attn.o_proj.weight_scale",
            "model.layers.1.self_attn.linear_gate.weight", "model.layers.1.self_attn.linear_gate.weight_scale",
            "model.layers.1.self_attn.q_b_proj.weight", "model.layers.1.mlp.gate.e_score_correction_bias",
            "model.layers.1.mlp.experts.0.gate_proj.weight", "model.layers.1.mlp.experts.0.gate_proj.weight_scale"}
        for i in range(2, 6):
            keys.add(f"model.layers.{i}.self_attn.o_proj.weight")
            keys.add(f"model.layers.{i}.self_attn.o_proj.weight_scale")
            keys.add(f"model.layers.{i}.self_attn.linear_gate.weight")
            keys.add(f"model.layers.{i}.self_attn.linear_gate.weight_scale")
            keys.add(f"model.layers.{i}.self_attn.q_b_proj.weight")
        return keys
    def _build_weight(self):
        weight = Hy4FlashWeight(self.config, ParallelismConfig(), HWKernelConfig(), KVCacheConfig(),)
        weight._process_meta({}, self._hy4_sample_keys())
        return weight
    def _layer_components(self, info, layer_id):
        return {c.name: c for w in info.layer_weights[layer_id] for c in w.get_components()}
    def test_hy4_descriptors_and_split_fp8_moe(self):
        import torch
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
        weight = self._build_weight()
        info = weight.get_weight_info()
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
        l1 = self._layer_components(info, 1)
        self.assertNotIn(W.hy4_q_b_s, l1)
        self.assertIsNone(l1[W.hy4_q_b_w].data_type)
        self.assertEqual(l1[W.hy4_gate_w].data_type, torch.float8_e4m3fn)
        self.assertEqual(l1[W.hy4_gate_s].data_type, torch.float32)
        self.assertEqual(l1[W.hy4_gate_s].weights[0].name, "model.layers.{i}.self_attn.linear_gate.weight_scale",)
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
        l2 = self._layer_components(info, 2)
        self.assertFalse([k for k in l2 if "indexer" in str(k)])
        self.assertIn(W.hy4_moe_gate_up_w, l2)
        qinfo = info.to_quant_weight_info(Fp8BlockWiseQuantConfig(is_quanted=True))
        self.assertEqual(len(qinfo.layer_weights), 6)
    def test_split_fp8_moe_ep_slicing_load(self):
        from types import SimpleNamespace
        import torch
        from rtp_llm.model_loader.tensor_source import TensorSource
        cfg = _mini_hy4_config(num_layers=2)
        cfg["text_config"]["n_routed_experts"] = 8
        _write_config(self._tmp.name, cfg)
        model_cfg = Hy4Flash._create_config(self._tmp.name)
        weight = Hy4FlashWeight(model_cfg, ParallelismConfig(), HWKernelConfig(), KVCacheConfig(),)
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
        load_cfg = SimpleNamespace(compute_dtype=torch.bfloat16, moe_pure_tp_preshard=False,
            get_selected_experts=lambda layer_id, expert_num: [4, 5])
        src = _DictSource(tensors)
        w1 = l1[W.hy4_moe_gate_up_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[W.hy4_moe_gate_up_w]
        s1 = l1[W.hy4_moe_gate_up_s]._load_raw_tensor(src, 1, "cpu", load_cfg)[W.hy4_moe_gate_up_s]
        w2 = l1[W.hy4_moe_down_w]._load_raw_tensor(src, 1, "cpu", load_cfg)[W.hy4_moe_down_w]
        s2 = l1[W.hy4_moe_down_s]._load_raw_tensor(src, 1, "cpu", load_cfg)[W.hy4_moe_down_s]
        loaded_names = {n for n, _ in src.loaded}
        self.assertTrue(all(".experts.4." in n or ".experts.5." in n for n in loaded_names))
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
if __name__ == "__main__":
    unittest.main()
