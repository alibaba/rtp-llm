"""Synthetic unit tests for LongCat-2.5 FP8 quantization and dual-lane KV/weight wiring."""

from __future__ import annotations

import os
import subprocess
import sys
import types
import unittest
from typing import Dict, List
from unittest import mock

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import (
    Fp8BlockWiseQuantConfig,
    Fp8DynamicPerTensorQuantConfig,
)
from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight, MlaConfig
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    MoeAtomicWeight,
    MoeConfig,
)
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import ModelDeployWeightInfo, ModelWeights
from rtp_llm.model_loader.per_block_fp8_quant_weight import (
    LoadQuantPerBlockFp8Weight,
    PerBlockFp8Weight,
)
from rtp_llm.models.longcat.longcat import LongCat25, LongCat25Mtp
from rtp_llm.models.longcat.longcat_weight import LongCat25MtpWeight, LongCat25Weight
from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.model_desc.longcat.longcat_2_5 import _build_lane1_weights_view
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
    INDEXER_ENTRY_BYTES,
    indexer_fp8_available,
    use_fp8_indexer,
)
from rtp_llm.models_py.modules.longcat.mla_attention import LongCatMlaAttention
from rtp_llm.ops import (
    AttentionConfigs,
    HWKernelConfig,
    KVCacheConfig,
    KvCacheDataType,
    KVCacheSpecType,
    ParallelismConfig,
)
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    stack_,
    transpose_stack_moe_w1,
)


class _InMemoryTensorSource:
    """Minimal TensorSource backed by an in-memory tensor dict."""

    supports_prequantized_scale: bool = False

    def __init__(self, tensors: Dict[str, torch.Tensor], database: BaseDatabase):
        self._tensors = tensors
        self._database = database

    def load_tensor(self, name: str, data_type=torch.bfloat16) -> List[torch.Tensor]:
        t = self._tensors[name]
        if data_type is not None and t.dtype not in (
            torch.float8_e4m3fn,
            torch.float32,
            torch.int32,
        ):
            t = t.to(data_type)
        return [t]

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def get_database(self) -> BaseDatabase:
        return self._database


class _IdentityDevice:
    def maybe_rewrite_weight_by_key(self, key, tensor, use_swizzle_a=None):
        del key, use_swizzle_a
        return tensor

    def shuffle_moe_weight(self, tensor, datatype, name):
        del datatype, name
        return tensor


def _make_longcat_model_config(
    *,
    num_layers: int = 1,
    hidden_size: int = 256,
    head_num: int = 4,
    inter_size: int = 256,
    moe_inter_size: int = 256,
    indexer_head_num: int = 2,
    use_scmoe: bool = True,
    enable_oe: bool = False,
    kv_cache_dtype: KvCacheDataType = KvCacheDataType.BASE,
    quant_config=None,
) -> ModelConfig:
    cfg = ModelConfig()
    cfg.num_layers = num_layers
    cfg.hidden_size = hidden_size
    cfg.vocab_size = 1024
    cfg.inter_size = inter_size
    cfg.dense_inter_size = inter_size
    cfg.moe_inter_size = moe_inter_size
    cfg.expert_num = 2
    cfg.moe_k = 1
    cfg.moe_style = 2
    cfg.moe_n_group = 1
    cfg.moe_topk_group = 1
    cfg.n_shared_experts = 1
    cfg.moe_layer_index = list(range(num_layers))
    cfg.activation_type = "SiGLU"
    cfg.norm_type = "rmsnorm"
    cfg.layernorm_eps = 1e-5
    cfg.has_post_decoder_layernorm = True
    cfg.data_type = "bf16"
    cfg.quant_config = quant_config
    if quant_config is not None:
        cfg.quant_algo.setQuantAlgo(
            quant_config.get_algo().lower(),
            quant_config.bits,
            quant_config.group_size(),
        )

    ac = cfg.attn_config
    ac.use_mla = True
    ac.head_num = ac.kv_head_num = head_num
    ac.nope_head_dim = ac.v_head_dim = 128
    ac.rope_head_dim = 64
    ac.size_per_head = 192
    ac.q_lora_rank = 256
    ac.kv_lora_rank = 512
    ac.is_sparse = True
    ac.indexer_head_num = indexer_head_num
    ac.indexer_head_dim = 128
    ac.indexer_topk = 64
    ac.kv_cache_dtype = kv_cache_dtype
    ac.tokens_per_block = ac.kernel_tokens_per_block = 64
    cfg.longcat_extra_config = {
        "use_scmoe": use_scmoe,
        "enable_over_embedding": enable_oe,
        "mla_scale_q_lora": False,
        "mla_scale_kv_lora": False,
        "zero_expert_num": 0,
    }
    return cfg


def _make_parallelism_config(tp_size: int = 1, tp_rank: int = 0) -> ParallelismConfig:
    pc = ParallelismConfig()
    pc.tp_size = pc.ffn_tp_size = pc.world_size = pc.local_world_size = tp_size
    pc.tp_rank = pc.ffn_tp_rank = tp_rank
    pc.dp_size = pc.ep_size = 1
    pc.dp_rank = pc.ep_rank = 0
    return pc


def _make_synthetic_layer_tensors(
    cfg: ModelConfig, *, fp8_prequant: bool = False, mtp: bool = False
) -> Dict[str, torch.Tensor]:
    h, ac = cfg.hidden_size, cfg.attn_config
    hn, nope, rope, v_dim = (
        ac.head_num,
        ac.nope_head_dim,
        ac.rope_head_dim,
        ac.v_head_dim,
    )
    ql, kvl, inter, moe_inter = (
        ac.q_lora_rank,
        ac.kv_lora_rank,
        cfg.inter_size,
        cfg.moe_inter_size,
    )
    idx_h, idx_d = ac.indexer_head_num, ac.indexer_head_dim
    tensors: Dict[str, torch.Tensor] = {}

    def _add_linear(key: str, out_dim: int, in_dim: int) -> None:
        if fp8_prequant:
            tensors[key] = torch.randn(out_dim, in_dim, dtype=torch.bfloat16).to(
                torch.float8_e4m3fn
            )
            tensors[key[: -len(".weight")] + ".weight_scale_inv"] = torch.ones(
                (out_dim + 127) // 128, (in_dim + 127) // 128, dtype=torch.float32
            )
        else:
            tensors[key] = torch.randn(out_dim, in_dim, dtype=torch.bfloat16) * 0.02

    def _add_mla(prefix: str) -> None:
        _add_linear(prefix + ".q_a_proj.weight", ql, h)
        _add_linear(prefix + ".kv_a_proj_with_mqa.weight", kvl + rope, h)
        _add_linear(prefix + ".q_b_proj.weight", hn * (nope + rope), ql)
        _add_linear(prefix + ".kv_b_proj.weight", hn * (nope + v_dim), kvl)
        _add_linear(prefix + ".o_proj.weight", h, hn * v_dim)
        tensors[prefix + ".q_a_layernorm.weight"] = torch.ones(ql, dtype=torch.bfloat16)
        tensors[prefix + ".kv_a_layernorm.weight"] = torch.ones(
            kvl, dtype=torch.bfloat16
        )

    def _add_indexer(prefix: str) -> None:
        _add_linear(prefix + ".indexer.wq_b.weight", idx_h * idx_d, ql)
        _add_linear(prefix + ".indexer.wk.weight", idx_d, h)
        tensors[prefix + ".indexer.k_norm.weight"] = torch.ones(
            idx_d, dtype=torch.bfloat16
        )
        tensors[prefix + ".indexer.weights_proj.weight"] = torch.randn(
            idx_h, h, dtype=torch.float32
        )

    if mtp:
        _add_mla("model.mtp.layers.0.self_attn")
        _add_indexer("model.mtp.layers.0.self_attn")
        for k in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "enorm.m.weight",
            "hnorm.m.weight",
        ):
            tensors[f"model.mtp.layers.0.{k}"] = torch.ones(h, dtype=torch.bfloat16)
        _add_linear(
            "model.mtp.layers.0.transformer_layer.mlp.gate_proj.weight", inter, h
        )
        _add_linear("model.mtp.layers.0.transformer_layer.mlp.up_proj.weight", inter, h)
        _add_linear(
            "model.mtp.layers.0.transformer_layer.mlp.down_proj.weight", h, inter
        )
        tensors["model.mtp.layers.0.eh_proj.weight"] = torch.randn(
            h, 2 * h, dtype=torch.bfloat16
        )
        return tensors

    for lane in (0, 1):
        _add_mla(f"model.layers.0.self_attn.{lane}")
        if lane == 0:
            _add_indexer("model.layers.0.self_attn.0")
        tensors[f"model.layers.0.input_layernorm.{lane}.weight"] = torch.ones(
            h, dtype=torch.bfloat16
        )
        tensors[f"model.layers.0.post_attention_layernorm.{lane}.weight"] = torch.ones(
            h, dtype=torch.bfloat16
        )
        _add_linear(f"model.layers.0.mlps.{lane}.gate_proj.weight", inter, h)
        _add_linear(f"model.layers.0.mlps.{lane}.up_proj.weight", inter, h)
        _add_linear(f"model.layers.0.mlps.{lane}.down_proj.weight", h, inter)

    tensors["model.layers.0.mlp.router.classifier.weight"] = torch.randn(
        cfg.expert_num, h, dtype=torch.float32
    )
    tensors["model.layers.0.mlp.router.e_score_correction_bias"] = torch.zeros(
        cfg.expert_num, dtype=torch.float32
    )
    for eid in range(cfg.expert_num):
        _add_linear(f"model.layers.0.mlp.experts.{eid}.gate_proj.weight", moe_inter, h)
        _add_linear(f"model.layers.0.mlp.experts.{eid}.up_proj.weight", moe_inter, h)
        _add_linear(f"model.layers.0.mlp.experts.{eid}.down_proj.weight", h, moe_inter)
    return tensors


def _load_layer0(
    weight_cls,
    cfg: ModelConfig,
    *,
    fp8_prequant: bool,
    mtp: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    pc = _make_parallelism_config(tp_size=tp_size, tp_rank=tp_rank)
    w_builder = weight_cls(cfg, pc, HWKernelConfig(), KVCacheConfig())
    tensors = _make_synthetic_layer_tensors(cfg, fp8_prequant=fp8_prequant, mtp=mtp)
    w_builder._process_meta({}, set(tensors.keys()))
    weight_info = w_builder.get_weight_info()
    db = BaseDatabase()
    source = _InMemoryTensorSource(tensors, db)
    load_config = LoadConfig(
        database=db,
        num_layers=cfg.num_layers,
        layer_range=range(cfg.num_layers),
        hidden_size=cfg.hidden_size,
        head_num=cfg.attn_config.head_num,
        head_num_kv=cfg.attn_config.kv_head_num,
        size_per_head=cfg.attn_config.size_per_head,
        moe_pure_tp_mode=False,
        align_size=w_builder._align_size,
        moe_align_size=w_builder._moe_align_size_for_padding,
        moe_layer_index=cfg.moe_layer_index,
        moe_n_group=cfg.moe_n_group,
        expert_num=cfg.expert_num,
        enable_eplb=False,
        phy_exp_num=cfg.expert_num,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=1,
        ep_rank=0,
        dp_size=1,
        dp_rank=0,
        lm_head_tp_size=tp_size,
        lm_head_tp_rank=tp_rank,
        ffn_tp_size=tp_size,
        ffn_tp_rank=tp_rank,
        num_nodes=1,
        compute_dtype=torch.bfloat16,
        quant_algo=cfg.quant_algo,
        exported_device=_IdentityDevice(),
    )
    loaded: Dict[str, torch.Tensor] = {}
    for wm in weight_info.layer_weights[0]:
        loaded.update(wm.load(source, 0, device, load_config))
    return loaded


_EXPECTED_LAYER_FP8_PAIRS = (
    (W.mla_fusedqkrope_w, W.mla_fusedqkrope_s),
    (W.mla_q_b_w, W.mla_q_b_s),
    (W.mla_kv_b_w, W.mla_kv_b_s),
    (W.attn_o_w, W.attn_o_s),
    (W.mla_indexer_qb_w, W.mla_indexer_qb_s),
    (W.mla_indexer_k_w, W.mla_indexer_k_s),
    (W.lc_attn1_fusedqkrope_w, W.lc_attn1_fusedqkrope_s),
    (W.lc_attn1_q_b_w, W.lc_attn1_q_b_s),
    (W.lc_attn1_kv_b_w, W.lc_attn1_kv_b_s),
    (W.lc_attn1_o_w, W.lc_attn1_o_s),
    (W.ffn_w13, W.ffn_s13),
    (W.ffn_w2, W.ffn_s2),
    (W.lc_ffn1_w13, W.lc_ffn1_s13),
    (W.lc_ffn1_w2, W.lc_ffn1_s2),
    (W.moe_w1, W.moe_s1),
    (W.moe_w2, W.moe_s2),
)


class LongCatFp8QuantTest(unittest.TestCase):
    def test_post_build_model_config_kv_cache_specs_bf16_and_fp8(self) -> None:
        cfg_bf16 = _make_longcat_model_config(
            num_layers=2, indexer_head_num=2, use_scmoe=True, enable_oe=True
        )
        LongCat25._post_build_model_config(cfg_bf16)
        self.assertFalse(use_fp8_indexer(cfg_bf16.attn_config))
        by_tag = {d.tag: d for d in cfg_bf16.kv_cache_spec_descs[0]}
        self.assertEqual(by_tag["default"].cache_type, KVCacheSpecType.MLA)
        self.assertEqual(by_tag["indexer_kv"].entry_elems, 128 * 2)
        self.assertEqual(by_tag["attn1_kv"].entry_elems, (512 + 64) * 2)
        self.assertEqual(by_tag["oe_token_kv"].entry_elems, 4)

        cfg_fp8 = _make_longcat_model_config(
            num_layers=2,
            indexer_head_num=32,
            use_scmoe=True,
            enable_oe=True,
            kv_cache_dtype=KvCacheDataType.FP8,
        )
        LongCat25._post_build_model_config(cfg_fp8)
        expected_idx_bytes = INDEXER_ENTRY_BYTES if indexer_fp8_available() else 128 * 2
        by_tag_fp8 = {d.tag: d for d in cfg_fp8.kv_cache_spec_descs[0]}
        self.assertEqual(by_tag_fp8["default"].cache_type, KVCacheSpecType.MLA)
        self.assertEqual(by_tag_fp8["indexer_kv"].entry_elems, expected_idx_bytes)
        self.assertEqual(
            by_tag_fp8["attn1_kv"].entry_elems, 512 + (512 // 128) * 4 + 64 * 2
        )

        mtp_fp8 = _make_longcat_model_config(
            indexer_head_num=32,
            use_scmoe=False,
            enable_oe=False,
            kv_cache_dtype=KvCacheDataType.FP8,
        )
        LongCat25Mtp._post_build_model_config(mtp_fp8)
        self.assertEqual(
            [d.tag for d in mtp_fp8.kv_cache_spec_descs[0]], ["default", "indexer_kv"]
        )
        self.assertEqual(
            mtp_fp8.kv_cache_spec_descs[0][1].entry_elems, expected_idx_bytes
        )

    def test_per_block_support_and_kc_vc_exclusion(self) -> None:
        attn_cfg = MlaConfig(
            head_num=4,
            nope_head_dim=128,
            rope_head_dim=64,
            kv_lora_rank=512,
            v_head_dim=128,
            use_mla=True,
            q_use_lora=True,
        )
        pre_q, online_q = Fp8BlockWiseQuantConfig(
            is_quanted=True
        ), Fp8BlockWiseQuantConfig(is_quanted=False)

        for key in (W.mla_kc, W.mla_vc, W.lc_attn1_kc, W.lc_attn1_vc):
            wm = MlaAttnAtomicWeight(
                key, [CkptWeightInfo("dummy.weight", identity)], config=attn_cfg
            )
            self.assertTrue(PerBlockFp8Weight.support(pre_q, wm))
            self.assertFalse(LoadQuantPerBlockFp8Weight.support(online_q, wm))

        for key in (
            W.lc_attn1_o_w,
            W.lc_attn1_fusedqkrope_w,
            W.lc_attn1_q_b_w,
            W.lc_attn1_kv_b_w,
            W.mla_indexer_qb_w,
            W.mla_indexer_k_w,
        ):
            wm = MlaAttnAtomicWeight(
                key, [CkptWeightInfo("dummy.weight", identity)], config=attn_cfg
            )
            self.assertTrue(PerBlockFp8Weight.support(pre_q, wm))
            self.assertTrue(LoadQuantPerBlockFp8Weight.support(online_q, wm))

        ffn_cfg = FfnConfig(align_size=256, is_gated_activation=True, is_moe=False)
        for key in (W.lc_ffn1_w1, W.lc_ffn1_w2, W.lc_ffn1_w3, W.lc_ffn1_w13):
            wm = FfnAtomicWeight(
                key, [CkptWeightInfo("dummy.weight", identity)], config=ffn_cfg
            )
            self.assertTrue(PerBlockFp8Weight.support(pre_q, wm))
            self.assertTrue(LoadQuantPerBlockFp8Weight.support(online_q, wm))

    def test_prequant_and_online_per_block_fp8_load_and_tp_split(self) -> None:
        device = (
            "cuda"
            if (torch.cuda.is_available() and is_deep_gemm_e8m0_used())
            else "cpu"
        )
        for fp8_prequant in (True, False):
            cfg = _make_longcat_model_config(
                quant_config=Fp8BlockWiseQuantConfig(is_quanted=fp8_prequant)
            )
            for tp_size in (1, 2):
                loaded = _load_layer0(
                    LongCat25Weight,
                    cfg,
                    fp8_prequant=fp8_prequant,
                    tp_size=tp_size,
                    tp_rank=tp_size - 1,
                    device=device,
                )
                for wk, sk in _EXPECTED_LAYER_FP8_PAIRS:
                    self.assertIn(wk, loaded)
                    self.assertIn(sk, loaded)
                    self.assertEqual(loaded[wk].dtype, torch.float8_e4m3fn)
                for kc_vc in (W.mla_kc, W.mla_vc, W.lc_attn1_kc, W.lc_attn1_vc):
                    self.assertEqual(loaded[kc_vc].dtype, torch.bfloat16)
                    self.assertEqual(loaded[kc_vc].shape[0], 4 // tp_size)
                self.assertEqual(loaded[W.lc_ffn1_w13].shape, loaded[W.ffn_w13].shape)
                self.assertEqual(loaded[W.lc_ffn1_s13].shape, loaded[W.ffn_s13].shape)
                self.assertEqual(loaded[W.lc_attn1_o_w].shape, loaded[W.attn_o_w].shape)
                self.assertEqual(loaded[W.lc_attn1_o_s].shape, loaded[W.attn_o_s].shape)

        mtp_cfg = _make_longcat_model_config(
            quant_config=Fp8BlockWiseQuantConfig(is_quanted=True)
        )
        mtp_loaded = _load_layer0(
            LongCat25MtpWeight, mtp_cfg, fp8_prequant=True, mtp=True, device=device
        )
        for wk, sk in (
            (W.mla_fusedqkrope_w, W.mla_fusedqkrope_s),
            (W.mla_q_b_w, W.mla_q_b_s),
            (W.mla_kv_b_w, W.mla_kv_b_s),
            (W.attn_o_w, W.attn_o_s),
            (W.mla_indexer_qb_w, W.mla_indexer_qb_s),
            (W.mla_indexer_k_w, W.mla_indexer_k_s),
            (W.ffn_w13, W.ffn_s13),
            (W.ffn_w2, W.ffn_s2),
        ):
            self.assertEqual(mtp_loaded[wk].dtype, torch.float8_e4m3fn)
            self.assertIn(sk, mtp_loaded)

    def test_dynamic_fp8_load_and_tp_split(self) -> None:
        cfg = _make_longcat_model_config(quant_config=Fp8DynamicPerTensorQuantConfig())
        for tp_size in (1, 2):
            loaded = _load_layer0(
                LongCat25Weight,
                cfg,
                fp8_prequant=False,
                tp_size=tp_size,
                tp_rank=tp_size - 1,
            )
            for wk, sk in _EXPECTED_LAYER_FP8_PAIRS:
                self.assertIn(wk, loaded)
                self.assertIn(sk, loaded)
                self.assertEqual(loaded[wk].dtype, torch.float8_e4m3fn)
            for kc_vc in (W.mla_kc, W.mla_vc, W.lc_attn1_kc, W.lc_attn1_vc):
                self.assertEqual(loaded[kc_vc].dtype, torch.bfloat16)

        mtp_loaded = _load_layer0(LongCat25MtpWeight, cfg, fp8_prequant=False, mtp=True)
        self.assertEqual(mtp_loaded[W.mla_q_b_w].dtype, torch.float8_e4m3fn)
        self.assertEqual(mtp_loaded[W.ffn_w13].dtype, torch.float8_e4m3fn)

    def test_sm90_non_multiple_inter_padding_and_ckpt_regexes(self) -> None:
        for prequant in (True, False):
            cfg = _make_longcat_model_config(
                quant_config=Fp8BlockWiseQuantConfig(is_quanted=prequant),
                inter_size=128,
                moe_inter_size=128,
            )
            with mock.patch.object(
                deepgemm_wrapper, "is_deep_gemm_e8m0_used", return_value=False
            ):
                loaded = _load_layer0(
                    LongCat25Weight, cfg, fp8_prequant=prequant, tp_size=2, tp_rank=1
                )
            self.assertEqual(loaded[W.lc_ffn1_w13].shape, (256, 256))
            self.assertEqual(loaded[W.lc_ffn1_s13].shape, (2, 2))
            self.assertEqual(loaded[W.lc_ffn1_w2].shape, (128, 256))
            self.assertEqual(loaded[W.lc_ffn1_s2].shape, (1, 2))

        cfg = _make_longcat_model_config(
            quant_config=Fp8BlockWiseQuantConfig(is_quanted=True)
        )
        w_builder = LongCat25Weight(
            cfg, _make_parallelism_config(), HWKernelConfig(), KVCacheConfig()
        )
        w_builder._process_meta({}, {"model.layers.0.self_attn.1.q_a_proj.weight"})
        patterns = ModelDeployWeightInfo._collect_ckpt_tensor_name_regexes(
            w_builder.get_weight_info()
        )
        self.assertTrue(
            any(
                p.fullmatch("model.layers.0.mlps.1.gate_proj.weight_scale_inv")
                for p in patterns
            )
        )
        self.assertTrue(
            any(
                p.fullmatch("model.layers.0.self_attn.1.o_proj.weight_scale_inv")
                for p in patterns
            )
        )

    def test_lane1_weights_view_and_wrap_opaque_attn1_cache(self) -> None:
        mw = ModelWeights(1, torch.device("cpu"), torch.bfloat16)
        mw.weights[0] = {
            k: torch.empty(1, dtype=torch.bfloat16)
            for k in (
                W.lc_attn1_kc,
                W.lc_attn1_kc_s,
                W.lc_attn1_vc,
                W.lc_attn1_vc_s,
                W.lc_attn1_kv_b_w,
                W.lc_attn1_kv_b_s,
                W.lc_attn1_q_b_w,
                W.lc_attn1_q_b_s,
                W.lc_attn1_fusedqkrope_w,
                W.lc_attn1_fusedqkrope_s,
                W.lc_attn1_q_a_ln_gamma,
                W.lc_attn1_kv_a_ln_gamma,
                W.lc_attn1_o_w,
                W.lc_attn1_o_s,
            )
        }
        v0 = _build_lane1_weights_view(mw).weights[0]
        for dst, src in (
            (W.mla_kc_s, W.lc_attn1_kc_s),
            (W.mla_vc_s, W.lc_attn1_vc_s),
            (W.mla_kv_b_s, W.lc_attn1_kv_b_s),
            (W.mla_q_b_s, W.lc_attn1_q_b_s),
            (W.mla_fusedqkrope_s, W.lc_attn1_fusedqkrope_s),
            (W.attn_o_s, W.lc_attn1_o_s),
        ):
            self.assertIs(v0[dst], mw.weights[0][src])

        def _make_attn(kv_dtype: KvCacheDataType) -> LongCatMlaAttention:
            ac = AttentionConfigs()
            ac.head_num = ac.kv_head_num = 4
            ac.nope_head_dim = ac.v_head_dim = 128
            ac.rope_head_dim = 64
            ac.size_per_head = 192
            ac.q_lora_rank = 256
            ac.kv_lora_rank = 512
            ac.is_sparse = True
            ac.kv_cache_dtype = kv_dtype
            weights = {
                W.lc_attn1_fusedqkrope_w: torch.randn(
                    256, 256 + 576, dtype=torch.bfloat16
                ),
                W.lc_attn1_q_a_ln_gamma: torch.ones(256, dtype=torch.bfloat16),
                W.lc_attn1_q_b_w: torch.randn(256, 4 * 192, dtype=torch.bfloat16),
                W.lc_attn1_kv_a_ln_gamma: torch.ones(512, dtype=torch.bfloat16),
                W.lc_attn1_o_w: torch.randn(4 * 128, 256, dtype=torch.bfloat16),
            }
            return LongCatMlaAttention(
                attn_config=ac,
                parallelism_config=_make_parallelism_config(),
                weights=weights,
                layer_idx=0,
                hidden_size=256,
                layernorm_eps=1e-5,
                quant_config=None,
                lane=1,
            )

        blk_sz, num_blocks = 64, 2
        wrapped_bf16 = _make_attn(KvCacheDataType.BASE)._wrap_opaque_attn1_cache(
            LayerKVCache(
                torch.zeros(num_blocks, blk_sz, (512 + 64) * 2, dtype=torch.uint8),
                blk_sz,
                0,
                "attn1_kv",
                None,
            )
        )
        self.assertEqual(wrapped_bf16.kv_cache_base.dtype, torch.bfloat16)
        self.assertEqual(wrapped_bf16.kv_cache_base.shape, (num_blocks, blk_sz, 576))

        attn_fp8 = _make_attn(KvCacheDataType.FP8)
        fp8_entry = 512 + (512 // 128) * 4 + 64 * 2
        for raw_shape in (
            (num_blocks, blk_sz, fp8_entry),
            (num_blocks, blk_sz * fp8_entry),
        ):
            wrapped_fp8 = attn_fp8._wrap_opaque_attn1_cache(
                LayerKVCache(
                    torch.zeros(*raw_shape, dtype=torch.uint8),
                    blk_sz,
                    0,
                    "attn1_kv",
                    None,
                )
            )
            self.assertEqual(wrapped_fp8.kv_cache_base.dtype, torch.uint8)
            self.assertEqual(
                wrapped_fp8.kv_cache_base.shape, (num_blocks, blk_sz, fp8_entry)
            )

        if torch.cuda.is_available():
            wrapped_cuda = attn_fp8._wrap_opaque_attn1_cache(
                LayerKVCache(
                    torch.zeros(
                        num_blocks, blk_sz, fp8_entry, dtype=torch.uint8, device="cuda"
                    ),
                    blk_sz,
                    0,
                    "attn1_kv",
                    None,
                )
            )
            MlaKVCacheWriteOp(kv_cache_dtype=KvCacheDataType.FP8).forward(
                torch.randn(4, 512, dtype=torch.bfloat16, device="cuda"),
                torch.randn(4, 64, dtype=torch.bfloat16, device="cuda"),
                wrapped_cuda,
                types.SimpleNamespace(
                    slot_mapping=torch.tensor(
                        [0, 1, 64, 65], dtype=torch.int64, device="cuda"
                    )
                ),
            )
            self.assertGreater(int(wrapped_cuda.kv_cache_base.abs().sum().item()), 0)

    def test_frontend_config_build_creates_no_cuda_context(self) -> None:
        script = (
            "import json, os, shutil, subprocess, sys, tempfile, torch\n"
            "from rtp_llm.models.longcat.longcat import LongCat25\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    cfg_json = {\n"
            "        'num_attention_heads': 64,\n"
            "        'num_key_value_heads': 64,\n"
            "        'num_hidden_layers': 2,\n"
            "        'vocab_size': 163840,\n"
            "        'hidden_size': 4096,\n"
            "        'qk_nope_head_dim': 128,\n"
            "        'qk_rope_head_dim': 64,\n"
            "        'v_head_dim': 128,\n"
            "        'routed_scaling_factor': 6.0,\n"
            "        'moe_topk': 12,\n"
            "        'n_routed_experts': 512,\n"
            "        'expert_ffn_hidden_size': 1536,\n"
            "        'index_topk': 2048,\n"
            "        'index_head_dim': 128,\n"
            "        'index_n_heads': 64,\n"
            "        'use_scmoe': True,\n"
            "        'enable_over_embedding': True,\n"
            "        'oe_vocab_size_ratio': 1.0,\n"
            "    }\n"
            "    with open(os.path.join(d, 'config.json'), 'w') as f:\n"
            "        json.dump(cfg_json, f)\n"
            "    mcfg = LongCat25._create_config(d)\n"
            "    LongCat25._post_build_model_config(mcfg)\n"
            "    tags = [desc.tag for desc in mcfg.kv_cache_spec_descs[0]]\n"
            "    assert tags == ['default', 'indexer_kv', 'attn1_kv', 'oe_token_kv'], tags\n"
            "    assert 'rtp_llm.models_py.modules' not in sys.modules, [\n"
            "        k for k in sys.modules if k.startswith('rtp_llm.models_py')\n"
            "    ]\n"
            "    assert 'rtp_llm.multimodal.multimodal_mixins.longcat_vl' not in sys.modules\n"
            "    assert not torch.cuda.is_initialized(), 'CUDA context initialized'\n"
            "    if shutil.which('nvidia-smi'):\n"
            "        out = subprocess.check_output(\n"
            "            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],\n"
            "            text=True,\n"
            "        )\n"
            "        pids = {line.strip() for line in out.splitlines() if line.strip()}\n"
            "        assert str(os.getpid()) not in pids, pids\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Subprocess failed rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )

    def test_online_moe_inline_quant_bit_identical_to_legacy_path(self) -> None:
        if not (torch.cuda.is_available() and is_deep_gemm_e8m0_used()):
            self.skipTest("UE8M0 requant parity requires SM100/SM120 CUDA device")

        torch.manual_seed(42)
        expert_num, moe_inter, hidden, tp_size, tp_rank = 4, 256, 256, 2, 1
        quant_config = Fp8BlockWiseQuantConfig(is_quanted=False)
        cfg = _make_longcat_model_config(
            hidden_size=hidden, moe_inter_size=moe_inter, quant_config=quant_config
        )
        moe_cfg = MoeConfig(expert_num=expert_num, align_size=0)
        tensors = {
            "model.layers.0.mlp.experts.gate_up_proj": torch.randn(
                expert_num, 2 * moe_inter, hidden, dtype=torch.bfloat16
            )
            * 0.02,
            "model.layers.0.mlp.experts.down_proj": torch.randn(
                expert_num, hidden, moe_inter, dtype=torch.bfloat16
            )
            * 0.02,
        }
        db = BaseDatabase()
        source = _InMemoryTensorSource(tensors, db)
        load_config = LoadConfig(
            database=db,
            num_layers=1,
            layer_range=range(1),
            hidden_size=hidden,
            head_num=4,
            head_num_kv=4,
            size_per_head=64,
            moe_pure_tp_mode=False,
            align_size=0,
            moe_align_size=0,
            moe_layer_index=[0],
            moe_n_group=1,
            expert_num=expert_num,
            enable_eplb=False,
            phy_exp_num=expert_num,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=1,
            ep_rank=0,
            dp_size=1,
            dp_rank=0,
            lm_head_tp_size=tp_size,
            lm_head_tp_rank=tp_rank,
            ffn_tp_size=tp_size,
            ffn_tp_rank=tp_rank,
            num_nodes=1,
            compute_dtype=torch.bfloat16,
            quant_algo=cfg.quant_algo,
            exported_device=_IdentityDevice(),
        )

        def _build_moe_weights():
            return (
                LoadQuantPerBlockFp8Weight(
                    MoeAtomicWeight(
                        W.moe_w1,
                        [CkptWeightInfo("model.layers.{i}.mlp.experts.gate_up_proj")],
                        process_fun=transpose_stack_moe_w1,
                        config=moe_cfg,
                        stacked_ckpt_keys=True,
                        enable_pure_tp_preshard=True,
                    ),
                    quant_config,
                    name=W.moe_w1,
                ),
                LoadQuantPerBlockFp8Weight(
                    MoeAtomicWeight(
                        W.moe_w2,
                        [CkptWeightInfo("model.layers.{i}.mlp.experts.down_proj")],
                        process_fun=stack_,
                        config=moe_cfg,
                        stacked_ckpt_keys=True,
                        enable_pure_tp_preshard=True,
                    ),
                    quant_config,
                    name=W.moe_w2,
                ),
            )

        inline_res: Dict[str, torch.Tensor] = {}
        for mod in _build_moe_weights():
            inline_res.update(mod.load(source, 0, "cuda", load_config))

        legacy_res: Dict[str, torch.Tensor] = {}
        with mock.patch.object(
            LoadQuantPerBlockFp8Weight, "_load_moe_inline_quant", return_value=None
        ) as mocked_inline:
            for mod in _build_moe_weights():
                legacy_res.update(mod.load(source, 0, "cuda", load_config))
        self.assertGreater(mocked_inline.call_count, 0)

        for wk, sk in ((W.moe_w1, W.moe_s1), (W.moe_w2, W.moe_s2)):
            self.assertEqual(inline_res[sk].dtype, torch.int32)
            self.assertTrue(
                torch.equal(inline_res[wk], legacy_res[wk]),
                f"{wk} inline UE8M0 path diverged from legacy requant_weight_ue8m0",
            )
            self.assertTrue(
                torch.equal(inline_res[sk], legacy_res[sk]),
                f"{sk} inline UE8M0 path diverged from legacy requant_weight_ue8m0",
            )


class LongCatLoadOptTest(unittest.TestCase):
    def test_oversized_safe_atomic_weight_rank0_broadcast_parity(self):
        import os
        import tempfile

        import torch.distributed as dist
        from safetensors.torch import save_file

        from rtp_llm.model_loader.tensor_source import DatabaseTensorSource
        from rtp_llm.models.longcat.longcat_weight import (
            _OversizedSafeAtomicWeight,
            slice_vocab,
        )
        from rtp_llm.utils.database import CkptDatabase

        torch.manual_seed(73)
        raw = (torch.randn((128, 64), dtype=torch.float32) * 0.25).to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                {"model.embed_tokens.weight": raw},
                os.path.join(tmp, "model.safetensors"),
            )
            db = CkptDatabase(tmp)
            source = DatabaseTensorSource(db)
            load_cfg = LoadConfig(
                database=db,
                num_layers=1,
                layer_range=range(1),
                hidden_size=64,
                head_num=4,
                head_num_kv=4,
                size_per_head=64,
                moe_pure_tp_mode=False,
                align_size=0,
                moe_align_size=0,
                moe_layer_index=[],
                moe_n_group=1,
                expert_num=0,
                enable_eplb=False,
                phy_exp_num=0,
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                dp_size=1,
                dp_rank=0,
                lm_head_tp_size=1,
                lm_head_tp_rank=0,
                ffn_tp_size=1,
                ffn_tp_rank=0,
                num_nodes=1,
                exported_device=_IdentityDevice(),
                compute_dtype=torch.bfloat16,
                quant_algo=ModelConfig().quant_algo,
            )
            weight_proto = _OversizedSafeAtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.embed_tokens.weight", identity)],
                lambda ts: slice_vocab(ts, 96),
                data_type=torch.bfloat16,
                vocab_slice=96,
                allow_rank0_broadcast=True,
            )
            weight = weight_proto.create_from(
                W.embedding,
                [CkptWeightInfo("model.embed_tokens.weight", identity)],
                lambda ts: slice_vocab(ts, 96),
                data_type=torch.bfloat16,
            )
            self.assertTrue(weight._allow_rank0_broadcast)
            ref = weight.load(source, None, "cuda", load_cfg)[W.embedding]
            self.assertTrue(torch.equal(ref.cpu(), raw[:96]))

            captured = {}

            def _fake_broadcast(tensor, src=0):
                self.assertEqual(src, 0)
                if "payload" not in captured:
                    captured["payload"] = tensor.clone()
                else:
                    tensor.copy_(captured["payload"])

            with (
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(dist, "get_world_size", return_value=2),
                mock.patch.object(dist, "get_backend", return_value="nccl"),
                mock.patch.object(dist, "broadcast", side_effect=_fake_broadcast),
            ):
                with (
                    mock.patch.object(dist, "get_rank", return_value=0),
                    mock.patch.object(
                        db,
                        "note_tensor_slice_read",
                        wraps=db.note_tensor_slice_read,
                    ) as mock_note,
                ):
                    r0 = weight.load(source, None, "cuda", load_cfg)[W.embedding]
                    self.assertGreaterEqual(mock_note.call_count, 1)

                with (
                    mock.patch.object(dist, "get_rank", return_value=1),
                    mock.patch(
                        "rtp_llm.models.longcat.longcat_weight.pread_safetensors_dim0_slice",
                        side_effect=AssertionError("rank 1 must not pread"),
                    ),
                    mock.patch.object(
                        db,
                        "load_tensor_slice",
                        side_effect=AssertionError("rank 1 must not load_tensor_slice"),
                    ),
                ):
                    r1 = weight.load(source, None, "cuda", load_cfg)[W.embedding]

            self.assertTrue(torch.equal(r0, ref))
            self.assertTrue(torch.equal(r1, ref))

    def test_over_embedding_stream_sharded_tables_direct_io_parity(self):
        import errno
        import json
        import os
        import tempfile

        from safetensors.torch import save_file

        from rtp_llm.models_py.modules.longcat.over_embedding import (
            FusedOverEmbedding,
            build_oe_hash_tables,
            quantize_oe_table,
        )
        from rtp_llm.utils import ckpt_file_info

        torch.manual_seed(83)
        vocab, hidden, oe_dim, n_grams = 2048, 64, 48, 16
        cfg = ModelConfig()
        cfg.vocab_size = vocab
        cfg.hidden_size = hidden
        cfg.longcat_extra_config = {
            "oe_neighbor_num": 5,
            "oe_split_num": 4,
            "oe_vocab_size_ratio": 3.125,
            "eos_token_id": 2,
            "oe_ignore_tokens": (199, 224),
            "enable_over_embedding": True,
        }
        pc = ParallelismConfig()
        mods, _, _ = build_oe_hash_tables(
            vocab_size=vocab,
            oe_vocab_size_ratio=3.125,
            oe_n=5,
            oe_k=4,
            merged_offsets=False,
            device="cpu",
        )
        tables = [
            (torch.randn((int(mods[j]), oe_dim), dtype=torch.float32) * 0.05)
            .to(torch.bfloat16)
            .clone()
            for j in range(n_grams)
        ]
        weights = {
            W.embedding: (torch.randn((vocab, hidden), dtype=torch.float32) * 0.05)
            .to(torch.bfloat16)
            .cuda(),
            W.lc_oe_proj_stacked: (
                torch.randn((n_grams, oe_dim, hidden), dtype=torch.float32) * 0.05
            )
            .to(torch.bfloat16)
            .cuda()
            .contiguous(),
        }
        tokens = torch.randint(0, vocab, (256,), device="cuda", dtype=torch.int64)

        with (
            tempfile.TemporaryDirectory() as ckpt,
            tempfile.TemporaryDirectory() as shmdir,
        ):
            weight_map = {}
            for s in range(4):
                fname = f"oe_group_{s}.safetensors"
                shard_dict = {}
                for j in range(s * 4, (s + 1) * 4):
                    key = f"model.oe_embed_tokens{j}.weight"
                    shard_dict[key] = tables[j]
                    weight_map[key] = fname
                save_file(shard_dict, os.path.join(ckpt, fname))
            with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": weight_map}, f)
            cfg.ckpt_path = ckpt

            orig_open = os.open

            def _open_einval(path, flags, *args, **kwargs):
                if flags & ckpt_file_info._O_DIRECT:
                    raise OSError(errno.EINVAL, "simulated O_DIRECT unsupported")
                return orig_open(path, flags, *args, **kwargs)

            with (
                mock.patch.object(
                    FusedOverEmbedding,
                    "_build_sharded_tables_from_source",
                    side_effect=AssertionError("must stream OE tables from ckpt"),
                ),
                mock.patch.object(ckpt_file_info.os, "open", side_effect=_open_einval),
            ):
                oe_r1 = FusedOverEmbedding(
                    cfg,
                    pc,
                    weights,
                    oe_quant_mode="int8",
                    oe_gpu_shard=True,
                    shard_rank=1,
                    shard_world_size=2,
                    all_reduce_fn=lambda x: x,
                    shm_dir=shmdir,
                )
            try:
                expected_indices = list(range(1, n_grams, 2))
                self.assertEqual(
                    sorted(oe_r1.sharded_oe_tables.keys()), expected_indices
                )
                for j in expected_indices:
                    ref_q, ref_sc = quantize_oe_table(tables[j].cuda(), "int8")
                    self.assertTrue(torch.equal(oe_r1.sharded_oe_tables[j], ref_q))
                    self.assertTrue(torch.equal(oe_r1.sharded_oe_scales[j], ref_sc))
                out = oe_r1(tokens)
                self.assertEqual(tuple(out.shape), (256, hidden))
            finally:
                oe_r1.close()


if __name__ == "__main__":
    unittest.main()
