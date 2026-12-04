"""Synthetic unit tests for LongCat-2.5 FP8 quantization and dual-lane KV/weight wiring."""

from __future__ import annotations

import unittest
from typing import Dict, List
from unittest import mock

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.per_block_fp8_quant_weight import LoadQuantPerBlockFp8Weight
from rtp_llm.models.longcat.longcat import LongCat25, LongCat25Mtp
from rtp_llm.models.longcat.longcat_weight import LongCat25MtpWeight, LongCat25Weight
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import INDEXER_ENTRY_BYTES, indexer_fp8_available, use_fp8_indexer
from rtp_llm.ops import HWKernelConfig, KVCacheConfig, KvCacheDataType, KVCacheSpecType, ParallelismConfig
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, stack_, transpose_stack_moe_w1


class _InMemoryTensorSource:
    supports_prequantized_scale: bool = False

    def __init__(self, tensors: Dict[str, torch.Tensor], database: BaseDatabase):
        self._tensors, self._database = tensors, database

    def load_tensor(self, name: str, data_type=torch.bfloat16) -> List[torch.Tensor]:
        t = self._tensors[name]
        if data_type is not None and t.dtype not in (torch.float8_e4m3fn, torch.float32, torch.int32):
            t = t.to(data_type)
        return [t]

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def get_database(self) -> BaseDatabase:
        return self._database


class _IdentityDevice:
    def maybe_rewrite_weight_by_key(self, key, tensor, use_swizzle_a=None):
        return tensor

    def shuffle_moe_weight(self, tensor, datatype, name):
        return tensor


def _make_longcat_model_config(
    *, num_layers: int = 1, hidden_size: int = 256, head_num: int = 4, inter_size: int = 256,
    moe_inter_size: int = 256, indexer_head_num: int = 2, use_scmoe: bool = True,
    enable_oe: bool = False, kv_cache_dtype: KvCacheDataType = KvCacheDataType.BASE, quant_config=None,
) -> ModelConfig:
    cfg = ModelConfig()
    cfg.num_layers, cfg.hidden_size, cfg.vocab_size = num_layers, hidden_size, 1024
    cfg.inter_size = cfg.dense_inter_size = inter_size
    cfg.moe_inter_size, cfg.expert_num, cfg.moe_k, cfg.moe_style = moe_inter_size, 2, 1, 2
    cfg.moe_n_group = cfg.moe_topk_group = cfg.n_shared_experts = 1
    cfg.moe_layer_index = list(range(num_layers))
    cfg.activation_type, cfg.norm_type, cfg.layernorm_eps = "SiGLU", "rmsnorm", 1e-5
    cfg.has_post_decoder_layernorm, cfg.data_type, cfg.quant_config = True, "bf16", quant_config
    if quant_config is not None:
        cfg.quant_algo.setQuantAlgo(quant_config.get_algo().lower(), quant_config.bits, quant_config.group_size())
    ac = cfg.attn_config
    ac.use_mla, ac.is_sparse = True, True
    ac.head_num = ac.kv_head_num = head_num
    ac.nope_head_dim = ac.v_head_dim = ac.indexer_head_dim = 128
    ac.rope_head_dim, ac.size_per_head, ac.q_lora_rank, ac.kv_lora_rank = 64, 192, 256, 512
    ac.indexer_head_num, ac.indexer_topk, ac.kv_cache_dtype = indexer_head_num, 64, kv_cache_dtype
    ac.tokens_per_block = ac.kernel_tokens_per_block = 64
    cfg.longcat_extra_config = {"use_scmoe": use_scmoe, "enable_over_embedding": enable_oe, "mla_scale_q_lora": False, "mla_scale_kv_lora": False, "zero_expert_num": 0}
    return cfg


def _make_parallelism_config(tp_size: int = 1, tp_rank: int = 0) -> ParallelismConfig:
    pc = ParallelismConfig()
    pc.tp_size = pc.ffn_tp_size = pc.world_size = pc.local_world_size = tp_size
    pc.tp_rank = pc.ffn_tp_rank = tp_rank
    pc.dp_size = pc.ep_size = 1
    pc.dp_rank = pc.ep_rank = 0
    return pc


def _make_load_config(db: BaseDatabase, cfg: ModelConfig, *, tp_size: int = 1, tp_rank: int = 0, align_size: int = 0, moe_align: int = 0) -> LoadConfig:
    return LoadConfig(
        database=db, num_layers=cfg.num_layers, layer_range=range(cfg.num_layers), hidden_size=cfg.hidden_size,
        head_num=cfg.attn_config.head_num, head_num_kv=cfg.attn_config.kv_head_num, size_per_head=cfg.attn_config.size_per_head,
        moe_pure_tp_mode=False, align_size=align_size, moe_align_size=moe_align, moe_layer_index=cfg.moe_layer_index,
        moe_n_group=cfg.moe_n_group, expert_num=cfg.expert_num, enable_eplb=False, phy_exp_num=cfg.expert_num,
        tp_size=tp_size, tp_rank=tp_rank, ep_size=1, ep_rank=0, dp_size=1, dp_rank=0,
        lm_head_tp_size=tp_size, lm_head_tp_rank=tp_rank, ffn_tp_size=tp_size, ffn_tp_rank=tp_rank,
        num_nodes=1, compute_dtype=torch.bfloat16, quant_algo=cfg.quant_algo, exported_device=_IdentityDevice(),
    )


def _make_synthetic_layer_tensors(cfg: ModelConfig, *, fp8_prequant: bool = False, mtp: bool = False) -> Dict[str, torch.Tensor]:
    h, ac = cfg.hidden_size, cfg.attn_config
    hn, nope, rope, v_dim = ac.head_num, ac.nope_head_dim, ac.rope_head_dim, ac.v_head_dim
    ql, kvl, inter, moe_inter = ac.q_lora_rank, ac.kv_lora_rank, cfg.inter_size, cfg.moe_inter_size
    idx_h, idx_d = ac.indexer_head_num, ac.indexer_head_dim
    tensors: Dict[str, torch.Tensor] = {}

    def _add_linear(key: str, out_dim: int, in_dim: int) -> None:
        if fp8_prequant:
            tensors[key] = torch.randn(out_dim, in_dim, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            tensors[key[: -len(".weight")] + ".weight_scale_inv"] = torch.ones((out_dim + 127) // 128, (in_dim + 127) // 128, dtype=torch.float32)
        else:
            tensors[key] = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * 0.02

    def _add_mla(prefix: str, with_idx: bool) -> None:
        _add_linear(prefix + ".q_a_proj.weight", ql, h)
        _add_linear(prefix + ".kv_a_proj_with_mqa.weight", kvl + rope, h)
        _add_linear(prefix + ".q_b_proj.weight", hn * (nope + rope), ql)
        _add_linear(prefix + ".kv_b_proj.weight", hn * (nope + v_dim), kvl)
        _add_linear(prefix + ".o_proj.weight", h, hn * v_dim)
        tensors[prefix + ".q_a_layernorm.weight"] = torch.ones(ql, dtype=torch.bfloat16)
        tensors[prefix + ".kv_a_layernorm.weight"] = torch.ones(kvl, dtype=torch.bfloat16)
        if with_idx:
            _add_linear(prefix + ".indexer.wq_b.weight", idx_h * idx_d, ql)
            _add_linear(prefix + ".indexer.wk.weight", idx_d, h)
            tensors[prefix + ".indexer.k_norm.weight"] = torch.ones(idx_d, dtype=torch.bfloat16)
            tensors[prefix + ".indexer.weights_proj.weight"] = torch.randn(idx_h, h, dtype=torch.float32)

    if mtp:
        _add_mla("model.mtp.layers.0.self_attn", True)
        for k in ("input_layernorm.weight", "post_attention_layernorm.weight", "enorm.m.weight", "hnorm.m.weight"):
            tensors[f"model.mtp.layers.0.{k}"] = torch.ones(h, dtype=torch.bfloat16)
        _add_linear("model.mtp.layers.0.transformer_layer.mlp.gate_proj.weight", inter, h)
        _add_linear("model.mtp.layers.0.transformer_layer.mlp.up_proj.weight", inter, h)
        _add_linear("model.mtp.layers.0.transformer_layer.mlp.down_proj.weight", h, inter)
        tensors["model.mtp.layers.0.eh_proj.weight"] = torch.randn(h, 2 * h, dtype=torch.bfloat16)
        return tensors

    for lane in (0, 1):
        _add_mla(f"model.layers.0.self_attn.{lane}", lane == 0)
        tensors[f"model.layers.0.input_layernorm.{lane}.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"model.layers.0.post_attention_layernorm.{lane}.weight"] = torch.ones(h, dtype=torch.bfloat16)
        _add_linear(f"model.layers.0.mlps.{lane}.gate_proj.weight", inter, h)
        _add_linear(f"model.layers.0.mlps.{lane}.up_proj.weight", inter, h)
        _add_linear(f"model.layers.0.mlps.{lane}.down_proj.weight", h, inter)
    tensors["model.layers.0.mlp.router.classifier.weight"] = torch.randn(cfg.expert_num, h, dtype=torch.float32)
    tensors["model.layers.0.mlp.router.e_score_correction_bias"] = torch.zeros(cfg.expert_num, dtype=torch.float32)
    for eid in range(cfg.expert_num):
        _add_linear(f"model.layers.0.mlp.experts.{eid}.gate_proj.weight", moe_inter, h)
        _add_linear(f"model.layers.0.mlp.experts.{eid}.up_proj.weight", moe_inter, h)
        _add_linear(f"model.layers.0.mlp.experts.{eid}.down_proj.weight", h, moe_inter)
    return tensors


def _load_layer0(weight_cls, cfg: ModelConfig, *, fp8_prequant: bool, mtp: bool = False, tp_size: int = 1, tp_rank: int = 0, device: str = "cpu") -> Dict[str, torch.Tensor]:
    w_builder = weight_cls(cfg, _make_parallelism_config(tp_size=tp_size, tp_rank=tp_rank), HWKernelConfig(), KVCacheConfig())
    tensors = _make_synthetic_layer_tensors(cfg, fp8_prequant=fp8_prequant, mtp=mtp)
    w_builder._process_meta({}, set(tensors.keys()))
    db = BaseDatabase()
    source, lc = _InMemoryTensorSource(tensors, db), _make_load_config(db, cfg, tp_size=tp_size, tp_rank=tp_rank, align_size=w_builder._align_size, moe_align=w_builder._moe_align_size_for_padding)
    loaded: Dict[str, torch.Tensor] = {}
    for wm in w_builder.get_weight_info().layer_weights[0]:
        loaded.update(wm.load(source, 0, device, lc))
    return loaded


_EXPECTED_LAYER_FP8_PAIRS = (
    (W.mla_fusedqkrope_w, W.mla_fusedqkrope_s), (W.mla_q_b_w, W.mla_q_b_s), (W.mla_kv_b_w, W.mla_kv_b_s),
    (W.attn_o_w, W.attn_o_s), (W.mla_indexer_qb_w, W.mla_indexer_qb_s), (W.mla_indexer_k_w, W.mla_indexer_k_s),
    (W.lc_attn1_fusedqkrope_w, W.lc_attn1_fusedqkrope_s), (W.lc_attn1_q_b_w, W.lc_attn1_q_b_s),
    (W.lc_attn1_kv_b_w, W.lc_attn1_kv_b_s), (W.lc_attn1_o_w, W.lc_attn1_o_s),
    (W.ffn_w13, W.ffn_s13), (W.ffn_w2, W.ffn_s2), (W.lc_ffn1_w13, W.lc_ffn1_s13), (W.lc_ffn1_w2, W.lc_ffn1_s2),
    (W.moe_w1, W.moe_s1), (W.moe_w2, W.moe_s2),
)


class LongCatFp8QuantTest(unittest.TestCase):
    def test_post_build_model_config_kv_cache_specs_bf16_and_fp8(self) -> None:
        cfg_bf16 = _make_longcat_model_config(num_layers=2, indexer_head_num=2, use_scmoe=True, enable_oe=True)
        LongCat25._post_build_model_config(cfg_bf16)
        self.assertFalse(use_fp8_indexer(cfg_bf16.attn_config))
        by_tag = {d.tag: d for d in cfg_bf16.kv_cache_spec_descs[0]}
        self.assertEqual(by_tag["default"].cache_type, KVCacheSpecType.MLA)
        self.assertEqual((by_tag["indexer_kv"].entry_elems, by_tag["attn1_kv"].entry_elems, by_tag["oe_token_kv"].entry_elems), (128 * 2, (512 + 64) * 2, 4))

        cfg_fp8 = _make_longcat_model_config(num_layers=2, indexer_head_num=32, use_scmoe=True, enable_oe=True, kv_cache_dtype=KvCacheDataType.FP8)
        LongCat25._post_build_model_config(cfg_fp8)
        expected_idx_bytes = INDEXER_ENTRY_BYTES if indexer_fp8_available() else 128 * 2
        by_tag_fp8 = {d.tag: d for d in cfg_fp8.kv_cache_spec_descs[0]}
        self.assertEqual(by_tag_fp8["default"].cache_type, KVCacheSpecType.MLA)
        self.assertEqual(by_tag_fp8["indexer_kv"].entry_elems, expected_idx_bytes)
        self.assertEqual(by_tag_fp8["attn1_kv"].entry_elems, 512 + (512 // 128) * 4 + 64 * 2)

        mtp_fp8 = _make_longcat_model_config(indexer_head_num=32, use_scmoe=False, enable_oe=False, kv_cache_dtype=KvCacheDataType.FP8)
        LongCat25Mtp._post_build_model_config(mtp_fp8)
        self.assertEqual([d.tag for d in mtp_fp8.kv_cache_spec_descs[0]], ["default", "indexer_kv"])
        self.assertEqual(mtp_fp8.kv_cache_spec_descs[0][1].entry_elems, expected_idx_bytes)

    def test_prequant_and_online_per_block_fp8_load_and_tp_split(self) -> None:
        device = "cuda" if (torch.cuda.is_available() and is_deep_gemm_e8m0_used()) else "cpu"
        for fp8_prequant in (True, False):
            cfg = _make_longcat_model_config(quant_config=Fp8BlockWiseQuantConfig(is_quanted=fp8_prequant))
            for tp_size in (1, 2):
                loaded = _load_layer0(LongCat25Weight, cfg, fp8_prequant=fp8_prequant, tp_size=tp_size, tp_rank=tp_size - 1, device=device)
                for wk, sk in _EXPECTED_LAYER_FP8_PAIRS:
                    self.assertIn(wk, loaded)
                    self.assertIn(sk, loaded)
                    self.assertEqual(loaded[wk].dtype, torch.float8_e4m3fn)
                for kc_vc in (W.mla_kc, W.mla_vc, W.lc_attn1_kc, W.lc_attn1_vc):
                    self.assertEqual((loaded[kc_vc].dtype, loaded[kc_vc].shape[0]), (torch.bfloat16, 4 // tp_size))
                for k1, k0 in ((W.lc_ffn1_w13, W.ffn_w13), (W.lc_ffn1_s13, W.ffn_s13), (W.lc_attn1_o_w, W.attn_o_w), (W.lc_attn1_o_s, W.attn_o_s)):
                    self.assertEqual(loaded[k1].shape, loaded[k0].shape)

        mtp_loaded = _load_layer0(LongCat25MtpWeight, _make_longcat_model_config(quant_config=Fp8BlockWiseQuantConfig(is_quanted=True)), fp8_prequant=True, mtp=True, device=device)
        for wk, sk in ((W.mla_fusedqkrope_w, W.mla_fusedqkrope_s), (W.mla_q_b_w, W.mla_q_b_s), (W.mla_kv_b_w, W.mla_kv_b_s),
                       (W.attn_o_w, W.attn_o_s), (W.mla_indexer_qb_w, W.mla_indexer_qb_s), (W.mla_indexer_k_w, W.mla_indexer_k_s),
                       (W.ffn_w13, W.ffn_s13), (W.ffn_w2, W.ffn_s2)):
            self.assertEqual(mtp_loaded[wk].dtype, torch.float8_e4m3fn)
            self.assertIn(sk, mtp_loaded)

    def test_online_moe_inline_quant_bit_identical_to_legacy_path(self) -> None:
        if not (torch.cuda.is_available() and is_deep_gemm_e8m0_used()):
            self.skipTest("UE8M0 requant parity requires SM100/SM120 CUDA device")
        torch.manual_seed(42)
        expert_num, moe_inter, hidden, tp_size, tp_rank = 4, 256, 256, 2, 1
        quant_config = Fp8BlockWiseQuantConfig(is_quanted=False)
        cfg = _make_longcat_model_config(hidden_size=hidden, moe_inter_size=moe_inter, quant_config=quant_config)
        cfg.expert_num, cfg.moe_layer_index = expert_num, [0]
        moe_cfg = MoeConfig(expert_num=expert_num, align_size=0)
        tensors = {
            "model.layers.0.mlp.experts.gate_up_proj": torch.randn(expert_num, 2 * moe_inter, hidden, dtype=torch.bfloat16) * 0.02,
            "model.layers.0.mlp.experts.down_proj": torch.randn(expert_num, hidden, moe_inter, dtype=torch.bfloat16) * 0.02,
        }
        db = BaseDatabase()
        source, lc = _InMemoryTensorSource(tensors, db), _make_load_config(db, cfg, tp_size=tp_size, tp_rank=tp_rank)
        lc.head_num, lc.head_num_kv, lc.size_per_head = 4, 4, 64

        def _build_moe_weights():
            return (
                LoadQuantPerBlockFp8Weight(MoeAtomicWeight(W.moe_w1, [CkptWeightInfo("model.layers.{i}.mlp.experts.gate_up_proj")], process_fun=transpose_stack_moe_w1, config=moe_cfg, stacked_ckpt_keys=True, enable_pure_tp_preshard=True), quant_config, name=W.moe_w1),
                LoadQuantPerBlockFp8Weight(MoeAtomicWeight(W.moe_w2, [CkptWeightInfo("model.layers.{i}.mlp.experts.down_proj")], process_fun=stack_, config=moe_cfg, stacked_ckpt_keys=True, enable_pure_tp_preshard=True), quant_config, name=W.moe_w2),
            )

        inline_res: Dict[str, torch.Tensor] = {}
        for mod in _build_moe_weights():
            inline_res.update(mod.load(source, 0, "cuda", lc))
        legacy_res: Dict[str, torch.Tensor] = {}
        with mock.patch.object(LoadQuantPerBlockFp8Weight, "_load_moe_inline_quant", return_value=None) as mocked_inline:
            for mod in _build_moe_weights():
                legacy_res.update(mod.load(source, 0, "cuda", lc))
        self.assertGreater(mocked_inline.call_count, 0)
        for wk, sk in ((W.moe_w1, W.moe_s1), (W.moe_w2, W.moe_s2)):
            self.assertEqual(inline_res[sk].dtype, torch.int32)
            self.assertTrue(torch.equal(inline_res[wk], legacy_res[wk]))
            self.assertTrue(torch.equal(inline_res[sk], legacy_res[sk]))


if __name__ == "__main__":
    unittest.main()
