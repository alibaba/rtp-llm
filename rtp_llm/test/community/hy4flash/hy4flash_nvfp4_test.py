"""Unit tests for Hy4-Flash mixed-precision NVFP4 + FP8 + NVFP4-KV."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Dict, Optional

import torch
import torch.nn.functional as F

import rtp_llm.config.quant_config as qc_mod
import rtp_llm.models.hy4flash.kv_cache as hy4_kv
import rtp_llm.models.hy4flash.nvfp4_weight as nv4_w
import rtp_llm.models_py.modules.hy4flash.attention as hy4_attn
import rtp_llm.models_py.modules.hy4flash.block as hy4_blk
import rtp_llm.models_py.modules.hy4flash.dfly as hy4_dfly
import rtp_llm.models_py.modules.hy4flash.paged as hy4_paged
import rtp_llm.test.community.hy4flash.hy4flash_test_helpers as hy4_t
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.device import get_current_device
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import (
    quantize_expert_to_nvfp4,
)
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.models.hy4flash.desc import Hy4Flash, Hy4FlashDfly
from rtp_llm.models.hy4flash.weight import Hy4FlashDflyWeight, Hy4FlashWeight
from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashModel
from rtp_llm.models_py.modules.hy4flash import (
    flash_mla_decode,
    nvfp4_kv_kernels,
    paged_kernels,
)
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
from rtp_llm.models_py.modules.hy4flash.moe import Hy4LatentMoe
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.ops import HWKernelConfig, KvCacheDataType, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs
from rtp_llm.utils.database import BaseDatabase
from rtp_llm.utils.model_weight import W

_FP8_PAIRS = (
    (W.hy4_q_a_w, W.hy4_q_a_s),
    (W.hy4_kv_a_w, W.hy4_kv_a_s),
    (W.hy4_q_b_w, W.hy4_q_b_s),
    (W.hy4_gate_w, W.hy4_gate_s),
    (W.hy4_o_w, W.hy4_o_s),
    (W.hy4_dense_w1, W.hy4_dense_s1),
    (W.hy4_dense_w2, W.hy4_dense_s2),
    (W.hy4_dense_w3, W.hy4_dense_s3),
    (W.hy4_shared_w1, W.hy4_shared_s1),
    (W.hy4_shared_w2, W.hy4_shared_s2),
    (W.hy4_shared_w3, W.hy4_shared_s3),
    (W.hy4_routed_expert_down_w, W.hy4_routed_expert_down_s),
    (W.hy4_routed_expert_up_w, W.hy4_routed_expert_up_s),
)
_ATTN_FP8 = tuple(p[0] for p in _FP8_PAIRS[:5])
_DENSE_FP8 = tuple(p[0] for p in _FP8_PAIRS[5:8])
_MOE_LAT_FP8 = tuple(p[0] for p in _FP8_PAIRS[8:])
_ATTN_PROJS = (
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "linear_gate",
    "o_proj",
)
_MOE_SPECS = (
    (W.moe_w1, W.moe_s1, W.moe_w1_s2, W.moe_w1_i_s),
    (W.moe_w2, W.moe_s2, W.moe_w2_s2, W.moe_w2_i_s),
    (
        W.hy4_moe_gate_up_w,
        W.hy4_moe_gate_up_s,
        W.hy4_moe_gate_up_s2,
        W.hy4_moe_gate_up_i_s,
    ),
    (W.hy4_moe_down_w, W.hy4_moe_down_s, W.hy4_moe_down_s2, W.hy4_moe_down_i_s),
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(1, -1)
    return float(F.cosine_similarity(af, b.float().reshape(1, -1)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp(min=1e-12))


def _rand(*sh, sc: float = 0.3, dev: str = "cuda") -> torch.Tensor:
    return (torch.randn(*sh, dtype=torch.float32, device=dev) * sc).to(torch.bfloat16)


class _Sm10xCase(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.fail("HY4 NVFP4 SM103 test requires CUDA GPU")
        if torch.cuda.get_device_capability(torch.cuda.current_device())[0] < 10:
            self.fail("HY4 NVFP4 SM103 test requires SM100/SM103 CUDA GPU")


class _DictSrc(TensorSource):
    def __init__(self, t: Dict[str, torch.Tensor]):
        self._t = t

    def has_tensor(self, name: str) -> bool:
        return name in self._t

    def load_tensor(self, name: str, data_type=torch.float16):
        v = self._t[name]
        return [v.to(data_type) if data_type is not None else v]

    def get_database(self):
        return None


def _make_lc(mc, tp: int = 1, tp_r: int = 0, ep: int = 1, ep_r: int = 0):
    at = mc.attn_config
    return LoadConfig.model_construct(
        database=BaseDatabase(),
        num_layers=mc.num_layers,
        hidden_size=mc.hidden_size,
        head_num=at.head_num,
        head_num_kv=at.kv_head_num,
        size_per_head=at.size_per_head,
        moe_pure_tp_mode=False,
        ep_size=ep,
        ep_rank=ep_r,
        dp_size=ep,
        dp_rank=ep_r,
        expert_num=mc.expert_num,
        phy_exp_num=mc.expert_num,
        enable_cuda_graph=False,
        exported_device=get_current_device(),
        compute_dtype=torch.bfloat16,
        use_swizzleA=False,
        phy2log=None,
        bit=4,
        **dict.fromkeys(("tp_size", "ffn_tp_size", "lm_head_tp_size"), tp),
        **dict.fromkeys(("tp_rank", "ffn_tp_rank", "lm_head_tp_rank"), tp_r),
    )


def _mini_args(*, with_idx: bool = False, **kw) -> Hy4Args:
    base = dict(
        dim=256,
        q_lora_rank=512,
        v_head=128,
        dense_inter_dim=256,
        moe_inter_dim=128,
        routed_expert_hidden=128,
        n_routed_experts=4,
        n_activated_experts=2,
        layer_types=["indexed_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse"],
    )
    if with_idx:
        base.update(
            sliding_window=8,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=32,
            index_topk=128,
        )
    return hy4_t.make_kernel_args(**{**base, **kw})


def _amap_pair(dev: str = "cuda"):
    mk = hy4_t.build_paged_test_attention_inputs
    return mk([24], tokens_per_block=8, device=dev), mk(
        [24], tokens_per_block=8, device=dev
    )


def _init_cfg(tmp: str, cls=Hy4Flash, quant: str = "HY4_NVFP4_FP8"):
    mc, kc = cls._create_config(tmp), KVCacheConfig()
    mc.quantization = quant
    mc.init_precision_config(kc, None)
    cls._apply_kv_cache_config(mc, kc)
    return mc, kc


def _build_kv(args: Hy4Args, tpb: int = 8, n_blk: int = 16, dev: str = "cpu"):
    it = hy4_paged.INDEXER_KV_TAG
    kvt = (hy4_paged.HY_KV_TAG, hy4_paged.SWA_KV_TAG)
    try:
        fp8_i = bool(args.fp8_indexer_kv_cache)
    except AttributeError:
        fp8_i = False
    groups = []
    for lid in range(args.n_layers):
        lgs = []
        for tag in hy4_paged._layer_tags(args, lid):
            u8 = (bool(args.nvfp4_kv_cache) and tag in (*kvt, it)) or (
                bool(args.fp8_kv_cache) and (tag in kvt or (tag == it and fp8_i))
            )
            dt = torch.uint8 if u8 else torch.bfloat16
            sz = tpb * hy4_paged._entry_elems(args, tag)
            pool = torch.zeros((n_blk, sz), dtype=dt, device=dev)
            lgs.append(LayerKVCache(pool, tpb, lid, tag))
        groups.append(lgs)
    return hy4_t.TestLayeredKVCache(groups)


def _quant_lw(raw: Dict[str, torch.Tensor], iscale: float = 0.0) -> Dict:
    out = dict(raw)
    for wk, sk in _FP8_PAIRS:
        if wk in raw:
            out[wk], out[sk] = nv4_w.quantize_linear_to_fp8_ue8m0(raw[wk])
    for wk, sk, s2k, ik in _MOE_SPECS:
        if wk not in raw:
            continue
        stk = raw[wk]
        ps = [quantize_expert_to_nvfp4(stk[e]) for e in range(stk.shape[0])]
        out[wk] = torch.stack([p[0] for p in ps]).contiguous()
        out[sk] = torch.stack([p[1] for p in ps]).contiguous()
        out[s2k] = torch.stack([p[2].reshape(()) for p in ps]).contiguous()
        out[ik] = torch.full(
            (stk.shape[0],), iscale, dtype=torch.float32, device=stk.device
        )
    return out


def _set_step(amap, st: int, cnt: int, pre: bool, ver: bool, dev: str):
    up = pre or ver
    pl, sl = [st if up else 0], [] if up else [st]
    for e in amap.values():
        e.is_prefill, e.is_target_verify = pre, ver
        e.prefix_lengths = torch.tensor(pl, dtype=torch.int32, device=dev)
        e.input_lengths = torch.tensor([cnt], dtype=torch.int32, device=dev)
        e.sequence_lengths = torch.tensor(sl, dtype=torch.int32, device=dev)


def _dfly_cfg(n_dfly: int, layers, topk: int, mask_id: int) -> dict:
    return {
        "dfly_num_hidden_layers": n_dfly,
        "dfly_target_kv_layers": list(layers),
        "dfly_target_index_layer": list(layers),
        "dfly_target_index_topk": topk,
        "dfly_mask_token_id": mask_id,
        "dfly_mtp_fusion": "slot0",
        "dfly_enable_hidden_correction": True,
        "speculative_config": {"method": "dfly", "num_speculative_tokens": 3},
    }


def _spec_layers(spec_cls, mc, kc, keys):
    spec = spec_cls(mc, ParallelismConfig(), HWKernelConfig(), kc)
    spec._process_meta({}, keys)
    qw = spec.get_weight_info().to_quant_weight_info(mc.quant_config)
    return [{w.name: w for w in lw} for lw in qw.layer_weights]


class _TmpHy4Case(unittest.TestCase):
    def _init_dir(self, num_layers: int, dfly_args: tuple, **text_up):
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg_dict = hy4_t.make_mini_hy4_config_dict(num_layers=num_layers)
        if text_up:
            self.cfg_dict["text_config"].update(**text_up)
        self.cfg_dict.update(_dfly_cfg(*dfly_args))
        hy4_t.write_config_json(self._tmp.name, self.cfg_dict)

    def tearDown(self):
        self._tmp.cleanup()

    def _chk_cls(self, m: dict, keys, cls, want: bool = True):
        fn = self.assertIsInstance if want else self.assertNotIsInstance
        for k in keys:
            fn(m[k], cls)

    def _chk_kv(self, mc, hy_e: int, idx_e: Optional[int] = None):
        d0 = {d.tag: d for d in mc.kv_cache_spec_descs[0]}
        self.assertEqual(d0[hy4_paged.HY_KV_TAG].entry_elems, hy_e)
        if idx_e is not None:
            self.assertEqual(d0[hy4_paged.INDEXER_KV_TAG].entry_elems, idx_e)


class Hy4Nvfp4ConfigAndKvSpecTest(_TmpHy4Case):
    def setUp(self):
        self._init_dir(6, (2, [3, 5], 2048, 120009))

    def _chk_qcfg(self, qc, quanted: bool):
        self.assertIsInstance(qc, qc_mod.ModelOptFp4Config)
        self.assertEqual(qc.model_recipe, qc_mod.HY4_NVFP4_FP8_RECIPE)
        self.assertEqual(qc.hybrid_attn_quant_method, "FP8_PER_BLOCK")
        self.assertEqual(qc.kv_cache_quant_algo, "NVFP4")
        self.assertEqual(qc.is_quanted(), quanted)

    def test_quant_presets_and_modelopt_json_parsing(self):
        for name in ("HY4_NVFP4_FP8", "HY4_NVFP4"):
            self._chk_qcfg(qc_mod.init_quant_config(name), False)
        base = {
            "model_recipe": qc_mod.HY4_NVFP4_FP8_RECIPE,
            "hybrid_attn_quant_method": "FP8_PER_BLOCK",
            "kv_cache_quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": [r"\.indexer\."],
        }
        js = {**base, "bits": 4, "method": "modelopt_fp4", "is_quanted": True}
        self._chk_qcfg(qc_mod.QuantizationConfig.from_config(js), True)
        with tempfile.TemporaryDirectory() as d:
            qb = {**base, "quant_algo": "NVFP4", "with_input_scale": True}
            hy4_t.write_config_json(d, {"quantization": qb})
            self._chk_qcfg(qc_mod.QuantizationConfig.load_from_ckpt(d), True)

    def test_kv_cache_spec_nvfp4_and_backward_compat(self):
        hy_n = hy4_kv.HY_KV_ENTRY_BYTES_NVFP4
        idx_n = hy4_kv.HY_INDEXER_KV_ENTRY_BYTES_NVFP4
        mc, kc = _init_cfg(self._tmp.name, Hy4Flash)
        self.assertEqual(hy4_kv.resolve_hy4_kv_cache_mode(mc, kc), "nvfp4")
        self.assertEqual(len(mc.kv_cache_spec_descs), 6)
        self._chk_kv(mc, hy_n, idx_n)
        d1 = {d.tag: d for d in mc.kv_cache_spec_descs[1]}
        self.assertEqual(d1[hy4_paged.SWA_KV_TAG].entry_elems, hy_n)
        a_nv = Hy4Args.from_model_config(mc)
        self.assertTrue(a_nv.nvfp4_kv_cache and not a_nv.fp8_kv_cache)

        dmc, dkc = _init_cfg(self._tmp.name, Hy4FlashDfly)
        self.assertEqual(hy4_kv.resolve_hy4_kv_cache_mode(dmc, dkc), "nvfp4")
        self._chk_kv(dmc, hy_n)
        self.assertTrue(hy4_dfly.Hy4DflyArgs.from_model_config(dmc).nvfp4_kv_cache)

        # Hy4 defaults to the FlashMLA FP8 KV container for the 512/64 MLA geometry;
        # bf16 requires an explicit ``kv_cache_dtype`` in the Hy4 config.
        compat = (
            (
                None,
                None,
                None,
                "fp8",
                hy4_kv.HY_KV_ENTRY_BYTES_FP8,
                hy4_kv.HY_INDEXER_KV_ENTRY_BYTES_FP8,
            ),
            (
                None,
                None,
                "bf16",
                "bf16",
                hy4_kv.HY_KV_ENTRY_ELEMS,
                hy4_kv.HY_INDEXER_KV_ENTRY_ELEMS,
            ),
            (
                "fp8_e4m3",
                KvCacheDataType.FP8,
                None,
                "fp8",
                hy4_kv.HY_KV_ENTRY_BYTES_FP8,
                hy4_kv.HY_INDEXER_KV_ENTRY_BYTES_FP8,
            ),
        )
        for ds, enum, explicit, mode, hy_e, idx_e in compat:
            m, c = Hy4Flash._create_config(self._tmp.name), KVCacheConfig()
            if ds is not None:
                c.kv_cache_dtype, m.attn_config.kv_cache_dtype = ds, enum
            if explicit is not None:
                m.hy4_config = {**dict(m.hy4_config or {}), "kv_cache_dtype": explicit}
            hy4_kv.configure_hy4_kv_cache(m, c)
            self.assertEqual(hy4_kv.resolve_hy4_kv_cache_mode(m, c), mode)
            self._chk_kv(m, hy_e, idx_e)


class Hy4Nvfp4WeightSpecAndLoaderTest(_TmpHy4Case):
    def setUp(self):
        self._init_dir(
            2,
            (1, [0], 64, 12),
            hidden_size=256,
            intermediate_size=256,
            moe_intermediate_size=128,
            routed_expert_hidden_size=128,
            q_lora_rank=512,
            v_head_dim=128,
            swa_v_head_dim=128,
            n_routed_experts=4,
            num_experts_per_tok=2,
            engram_layer_ids=[],
            engram_layer_head_vocab_sizes={},
        )

    def test_qad_bf16_mixed_precision_mapping_and_loading(self):
        mc, kc = _init_cfg(self._tmp.name, Hy4Flash)
        ms = ("gate_proj", "up_proj", "down_proj", "post_fc2_norm")
        keys = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            *(f"model.hc_head.hc_head_{x}" for x in ("fn", "base", "scale")),
            *(
                f"model.layers.0.self_attn.{s}.weight"
                for s in (*_ATTN_PROJS, "post_proj_norm")
            ),
            *(f"model.layers.0.mlp.{s}.weight" for s in ms),
            "model.layers.1.self_attn.q_a_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.e_score_correction_bias",
            "model.layers.1.mlp.experts.gate_up_proj",
            "model.layers.1.mlp.experts.down_proj",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.routed_expert_down_proj.weight",
            "model.layers.1.mlp.combine_output_norm.weight",
        ]
        l0, l1 = _spec_layers(Hy4FlashWeight, mc, kc, keys)
        unq = (W.hy4_kv_kc, W.hy4_kv_vc, W.hy4_indexer_wq, W.hy4_indexer_wk)
        gw, gs, gs2 = W.hy4_moe_gate_up_w, W.hy4_moe_gate_up_s, W.hy4_moe_gate_up_s2
        self._chk_cls(l0, _ATTN_FP8 + _DENSE_FP8, nv4_w.Hy4OnlineFp8BlockWeight, True)
        self._chk_cls(
            l0, unq, (nv4_w.Hy4OnlineFp8BlockWeight, nv4_w.Hy4Nvfp4MoeWeight), False
        )
        self._chk_cls(l1, (gw, W.hy4_moe_down_w), nv4_w.Hy4Nvfp4MoeWeight, True)
        self._chk_cls(l1, _MOE_LAT_FP8, nv4_w.Hy4OnlineFp8BlockWeight, True)
        self._chk_cls(l1, (W.moe_gate,), nv4_w.Hy4Nvfp4MoeWeight, False)

        torch.manual_seed(3)
        rk_raw = _rand(576, 256, sc=0.25, dev="cpu")
        gu_raw = _rand(4, 256, 128, sc=0.25, dev="cpu")
        dn_raw = _rand(4, 128, 128, sc=0.25, dev="cpu")
        lc = _make_lc(mc)
        src = _DictSrc(
            {
                "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": rk_raw,
                "model.layers.1.mlp.experts.gate_up_proj": gu_raw,
                "model.layers.1.mlp.experts.down_proj": dn_raw,
            }
        )
        kw, ks = W.hy4_kv_a_w, W.hy4_kv_a_s
        rk = l0[kw].load(src, 0, "cpu", lc)
        self.assertEqual(rk[kw].dtype, torch.float8_e4m3fn)
        self.assertEqual(
            (tuple(rk[kw].shape), tuple(rk[ks].shape)), ((576, 256), (5, 2))
        )
        deq_k = nv4_w._dequantize_block_fp8(rk[kw], rk[ks])
        self.assertLess(_rel_l2(deq_k, rk_raw), 0.05)

        gm = l1[gw]
        pat = gm.kernel._expert_key_pattern(0)
        log = {pat.format(i="1", expert_id=str(e)): gu_raw[e] for e in range(4)}
        rr, rs = gm.load(src, 1, "cpu", lc), gm.load(_DictSrc(log), 1, "cpu", lc)
        for k in rr:
            self.assertTrue(torch.equal(rr[k], rs[k]))
        deq0 = nv4_w.dequantize_nvfp4_weight(rr[gw][0], rr[gs][0], rr[gs2][0])
        self.assertLess(_rel_l2(deq0, gu_raw[0]), 0.14)

    def test_prequant_modelopt_nvfp4_split_with_tp_ep(self):
        qc = {
            "quant_algo": "modelopt_fp4",
            "bits": 4,
            "group_size": 16,
            "is_quanted": True,
            "model_recipe": qc_mod.HY4_NVFP4_FP8_RECIPE,
            "hybrid_attn_quant_method": "FP8_PER_BLOCK",
            "kv_cache_quant_algo": "NVFP4",
        }
        mc, kc = _init_cfg(self._tmp.name, Hy4Flash, json.dumps(qc))
        ep_s = ("weight", "weight_scale", "weight_scale_2")
        keys = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            *(
                f"model.layers.{lid}.self_attn.{p}.{s}"
                for lid in (0, 1)
                for p in ("q_b_proj", "o_proj")
                for s in ("weight", "weight_scale_inv")
            ),
            *(
                f"model.layers.1.mlp.experts.0.{p}.{s}"
                for p in ("gate_proj", "up_proj", "down_proj")
                for s in ep_s
            ),
        ]
        l0, l1 = _spec_layers(Hy4FlashWeight, mc, kc, keys)
        torch.manual_seed(9)
        raw_e, ref_gu = {}, []
        for e in range(4):
            gr = _rand(128, 128, sc=0.2, dev="cpu")
            ur = _rand(128, 128, sc=0.4, dev="cpu")
            ref_gu.append(torch.cat([gr, ur], dim=0))
            for proj, mat in (("gate_proj", gr), ("up_proj", ur)):
                p, s, s2 = quantize_expert_to_nvfp4(mat)
                st = f"model.layers.1.mlp.experts.{e}.{proj}"
                raw_e[f"{st}.weight"], raw_e[f"{st}.weight_scale"] = p, s
                raw_e[f"{st}.weight_scale_2"] = s2
                raw_e[f"{st}.input_scale"] = torch.tensor(0.05)
        gw, gs, gs2 = W.hy4_moe_gate_up_w, W.hy4_moe_gate_up_s, W.hy4_moe_gate_up_s2
        lg = l1[gw].load(_DictSrc(raw_e), 1, "cpu", _make_lc(mc, ep=2, ep_r=1))
        self.assertEqual(
            (tuple(lg[gw].shape), tuple(lg[gs2].shape)), ((2, 256, 64), (2,))
        )
        deq2 = nv4_w.dequantize_nvfp4_weight(lg[gw][0], lg[gs][0], lg[gs2][0])
        self.assertLess(_rel_l2(deq2, ref_gu[2]), 0.14)

        qb_q, qb_s = nv4_w.quantize_linear_to_fp8_ue8m0(
            _rand(32 * 256, 512, sc=0.1, dev="cpu")
        )
        o_q, o_s = nv4_w.quantize_linear_to_fp8_ue8m0(
            _rand(256, 32 * 128, sc=0.1, dev="cpu")
        )
        src_a = _DictSrc(
            {
                "model.layers.0.self_attn.q_b_proj.weight": qb_q,
                "model.layers.0.self_attn.q_b_proj.weight_scale_inv": qb_s,
                "model.layers.0.self_attn.o_proj.weight": o_q,
                "model.layers.0.self_attn.o_proj.weight_scale_inv": o_s,
            }
        )
        lc_tp = _make_lc(mc, tp=2, tp_r=1)
        rq = l0[W.hy4_q_b_w].load(src_a, 0, "cpu", lc_tp)
        ro = l0[W.hy4_o_w].load(src_a, 0, "cpu", lc_tp)
        self.assertEqual(
            (tuple(rq[W.hy4_q_b_w].shape), tuple(rq[W.hy4_q_b_s].shape)),
            ((16 * 256, 512), (32, 4)),
        )
        self.assertEqual(
            (tuple(ro[W.hy4_o_w].shape), tuple(ro[W.hy4_o_s].shape)),
            ((256, 16 * 128), (2, 16)),
        )

        # Hy4OnlineFp8BlockWeight must keep/requantize FP8 block scales even when compute_dtype=bfloat16.
        torch.manual_seed(31)
        o_non_ue_w = (torch.randn(256, 32 * 128, dtype=torch.float32) * 3.0).to(
            torch.float8_e4m3fn
        )
        o_non_ue_s = torch.full((2, 32), 0.37, dtype=torch.float32)
        src_non_ue = _DictSrc(
            {
                "model.layers.1.self_attn.q_b_proj.weight": qb_q,
                "model.layers.1.self_attn.q_b_proj.weight_scale_inv": qb_s,
                "model.layers.1.self_attn.o_proj.weight": o_non_ue_w,
                "model.layers.1.self_attn.o_proj.weight_scale_inv": o_non_ue_s,
            }
        )
        rq_ue = l1[W.hy4_q_b_w].load(src_non_ue, 1, "cpu", lc_tp)
        ro_non = l1[W.hy4_o_w].load(src_non_ue, 1, "cpu", lc_tp)
        self.assertTrue(
            torch.equal(
                rq_ue[W.hy4_q_b_w].view(torch.uint8), qb_q[16 * 256 :].view(torch.uint8)
            )
        )
        torch.testing.assert_close(rq_ue[W.hy4_q_b_s], qb_s[32:], rtol=0.0, atol=0.0)
        ref_o_slice = o_non_ue_w[:, 16 * 128 :].float() * 0.37
        got_o_sc = (
            ro_non[W.hy4_o_s]
            .repeat_interleave(128, dim=0)
            .repeat_interleave(128, dim=1)
        )
        got_o_slice = ro_non[W.hy4_o_w].float() * got_o_sc
        self.assertLess(_rel_l2(got_o_slice, ref_o_slice), 0.08)

    def test_fp8_to_nvfp4_moe_stacked_and_split_preserve_scales_bf16_compute_dtype(
        self,
    ):
        qc_str = json.dumps(
            {
                "quant_algo": "modelopt_fp4",
                "bits": 4,
                "group_size": 16,
                "is_quanted": True,
                "model_recipe": qc_mod.HY4_NVFP4_FP8_RECIPE,
                "hybrid_attn_quant_method": "FP8_PER_BLOCK",
                "kv_cache_quant_algo": "NVFP4",
            }
        )
        mc, kc = _init_cfg(self._tmp.name, Hy4Flash, qc_str)
        lc = _make_lc(mc, ep=2, ep_r=1)
        torch.manual_seed(43)

        # Stacked FP8 -> NVFP4 MoE
        stk_keys = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.1.mlp.experts.gate_up_proj",
            "model.layers.1.mlp.experts.gate_up_proj_scale_inv",
            "model.layers.1.mlp.experts.down_proj",
            "model.layers.1.mlp.experts.down_proj_scale_inv",
        ]
        _, l1_stk = _spec_layers(Hy4FlashWeight, mc, kc, stk_keys)
        raw_stk_w = (torch.randn(4, 256, 128) * 3.0).to(torch.float8_e4m3fn)
        raw_stk_s = torch.full((4, 2, 1), 0.23, dtype=torch.float32)
        src_stk = _DictSrc(
            {
                "model.layers.1.mlp.experts.gate_up_proj": raw_stk_w,
                "model.layers.1.mlp.experts.gate_up_proj_scale_inv": raw_stk_s,
            }
        )
        out_stk = l1_stk[W.hy4_moe_gate_up_w].load(src_stk, 1, "cpu", lc)
        deq_stk = nv4_w.dequantize_nvfp4_weight(
            out_stk[W.hy4_moe_gate_up_w][0],
            out_stk[W.hy4_moe_gate_up_s][0],
            out_stk[W.hy4_moe_gate_up_s2][0],
        )
        self.assertLess(_rel_l2(deq_stk, raw_stk_w[2].float() * 0.23), 0.14)

        # Split-expert FP8 -> NVFP4 MoE
        spl_keys = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.1.mlp.experts.0.gate_proj.weight",
            "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv",
            "model.layers.1.mlp.experts.0.up_proj.weight",
            "model.layers.1.mlp.experts.0.up_proj.weight_scale_inv",
            "model.layers.1.mlp.experts.0.down_proj.weight",
            "model.layers.1.mlp.experts.0.down_proj.weight_scale_inv",
        ]
        _, l1_spl = _spec_layers(Hy4FlashWeight, mc, kc, spl_keys)
        raw_spl = {}
        ref_e2 = []
        for e in range(4):
            for proj, sc_v in (("gate_proj", 0.25), ("up_proj", 0.45)):
                w_e = (torch.randn(128, 128) * 3.0).to(torch.float8_e4m3fn)
                s_e = torch.full((1, 1), sc_v, dtype=torch.float32)
                raw_spl[f"model.layers.1.mlp.experts.{e}.{proj}.weight"] = w_e
                raw_spl[f"model.layers.1.mlp.experts.{e}.{proj}.weight_scale_inv"] = s_e
                if e == 2:
                    ref_e2.append(w_e.float() * sc_v)
        out_spl = l1_spl[W.hy4_moe_gate_up_w].load(_DictSrc(raw_spl), 1, "cpu", lc)
        deq_spl = nv4_w.dequantize_nvfp4_weight(
            out_spl[W.hy4_moe_gate_up_w][0],
            out_spl[W.hy4_moe_gate_up_s][0],
            out_spl[W.hy4_moe_gate_up_s2][0],
        )
        self.assertLess(_rel_l2(deq_spl, torch.cat(ref_e2, dim=0)), 0.14)

    def test_dfly_spec_and_kv_quant_mapping(self):
        tcfg = {**self.cfg_dict["text_config"], **_dfly_cfg(2, [0, 1], 128, 120009)}
        with tempfile.TemporaryDirectory() as tmp:
            hy4_t.write_config_json(tmp, {**self.cfg_dict, "text_config": tcfg})
            dmc, dkc = _init_cfg(tmp, Hy4FlashDfly)
            self._chk_kv(dmc, hy4_kv.HY_KV_ENTRY_BYTES_NVFP4)
            subs = (
                ("self_attn", _ATTN_PROJS),
                ("mlp", ("gate_proj", "up_proj", "down_proj")),
            )
            keys = [
                f"model.dfly_layers.{lid}.{sub}.{p}.weight"
                for lid in range(2)
                for sub, ps in subs
                for p in ps
            ]
            dl0 = _spec_layers(Hy4FlashDflyWeight, dmc, dkc, keys)[0]
            self._chk_cls(
                dl0, _ATTN_FP8 + _DENSE_FP8, nv4_w.Hy4OnlineFp8BlockWeight, True
            )
            self._chk_cls(
                dl0, (W.hy4_kv_kc, W.hy4_kv_vc), nv4_w.Hy4OnlineFp8BlockWeight, False
            )


class Hy4Nvfp4MoeSm103Test(_Sm10xCase):
    def test_nvfp4_cutlass_moe_decode_verify_prefill_parity(self):
        args = _mini_args(n_routed_experts=8, n_shared_experts=1, swiglu_limit=10.0)
        torch.manual_seed(17)
        e, h = args.n_routed_experts, args.dim
        lat, it = args.routed_expert_hidden, args.moe_inter_dim
        bf_lw = {
            W.moe_gate: _rand(e, h, sc=0.08),
            W.e_score_correction_b: torch.randn(e, dtype=torch.float32, device="cuda")
            * 0.05,
            W.hy4_routed_expert_down_w: _rand(lat, h, sc=0.08),
            W.hy4_routed_expert_up_w: _rand(h, lat, sc=0.08),
            W.moe_w1: _rand(e, 2 * it, lat, sc=0.08),
            W.moe_w2: _rand(e, lat, it, sc=0.08),
            W.hy4_shared_w1: _rand(it, h, sc=0.08),
            W.hy4_shared_w2: _rand(h, it, sc=0.08),
            W.hy4_shared_w3: _rand(it, h, sc=0.08),
            W.hy4_moe_norm: torch.ones(h, dtype=torch.float32, device="cuda"),
        }
        nv_lw = _quant_lw(bf_lw, iscale=0.0)
        bf_m = Hy4LatentMoe(args, bf_lw, use_fused_moe=False)
        cut_m = Hy4LatentMoe(args, nv_lw, use_fused_moe=False, use_nvfp4_cutlass=True)
        eag_m = Hy4LatentMoe(args, nv_lw, use_fused_moe=False, use_nvfp4_cutlass=False)
        self.assertTrue(cut_m._nvfp4_moe and (cut_m._nvfp4_aot or cut_m._nvfp4_trtllm))
        with torch.no_grad():
            for b, s in ((1, 1), (2, 3), (1, 32)):
                torch.manual_seed(100 + b * 10 + s)
                x = _rand(b, s, h, sc=0.4)
                yb, yc, yo = bf_m.forward(x), cut_m.forward(x), eag_m.forward(x)
                self.assertEqual(
                    (yc.dtype, tuple(yc.shape)), (torch.bfloat16, (b, s, h))
                )
                self.assertTrue(torch.isfinite(yc).all())
                self.assertGreater(_cos(yc, yb), 0.96)
                self.assertGreater(_cos(yc, yo), 0.99)
            stat_m = Hy4LatentMoe(
                args,
                _quant_lw(bf_lw, 0.01),
                use_fused_moe=False,
                use_nvfp4_cutlass=True,
            )
            xs = _rand(2, 4, h, sc=0.4)
            self.assertGreater(_cos(stat_m.forward(xs), bf_m.forward(xs)), 0.96)

    def test_nvfp4_trtllm_gate_up_swap_and_stage_ep_parity(self):
        from dataclasses import replace
        from unittest.mock import patch

        import rtp_llm.models_py.modules.hy4flash.moe as moe_mod
        from rtp_llm.device.device_impl import CudaImpl

        args = _mini_args(n_routed_experts=8, n_shared_experts=1, swiglu_limit=10.0)
        torch.manual_seed(29)
        e, h = args.n_routed_experts, args.dim
        lat, it = args.routed_expert_hidden, args.moe_inter_dim
        bf_lw = {
            W.moe_gate: _rand(e, h, sc=0.08),
            W.e_score_correction_b: torch.randn(e, dtype=torch.float32, device="cuda")
            * 0.05,
            W.hy4_routed_expert_down_w: _rand(lat, h, sc=0.08),
            W.hy4_routed_expert_up_w: _rand(h, lat, sc=0.08),
            W.moe_w1: _rand(e, 2 * it, lat, sc=0.08),
            W.moe_w2: _rand(e, lat, it, sc=0.08),
            W.hy4_shared_w1: _rand(it, h, sc=0.08),
            W.hy4_shared_w2: _rand(h, it, sc=0.08),
            W.hy4_shared_w3: _rand(it, h, sc=0.08),
            W.hy4_moe_norm: torch.ones(h, dtype=torch.float32, device="cuda"),
        }
        nv_lw = _quant_lw(bf_lw, iscale=0.0)

        # 1) Verify TRT-LLM prepares [up; gate] instead of unswapped [gate; up].
        seen_fc1 = []

        def _capture_prep(w_in, s_in, *rest):
            seen_fc1.append((w_in.clone(), s_in.clone()))
            return w_in, s_in

        with (
            patch.object(
                moe_mod,
                "_can_use_nvfp4_sm10x",
                side_effect=lambda *a, trtllm=False: bool(trtllm),
            ),
            patch.object(
                CudaImpl,
                "prepare_static_weights_for_trtllm_fp4_moe",
                side_effect=_capture_prep,
            ),
            patch(
                "flashinfer.fused_moe.core.get_trtllm_moe_sm100_module",
                return_value=None,
            ),
        ):
            trt_m = Hy4LatentMoe(
                args, nv_lw, use_fused_moe=False, use_nvfp4_cutlass=True
            )
        self.assertTrue(trt_m._nvfp4_trtllm)
        w1_gate, w1_up = nv_lw[W.moe_w1].chunk(2, dim=1)
        s1_gate, s1_up = nv_lw[W.moe_s1].chunk(2, dim=1)
        self.assertTrue(torch.equal(seen_fc1[0][0], torch.cat([w1_up, w1_gate], dim=1)))
        self.assertTrue(
            torch.equal(
                seen_fc1[0][1].view(torch.uint8),
                torch.cat([s1_up, s1_gate], dim=1).view(torch.uint8),
            )
        )

        # 2) Verify NVFP4 + stage_ep=True parity vs single-rank NVFP4 MoE, including asymmetric 0-token rank.
        # Use static input scales so activation scaling matches identically across single-rank vs DP-batched runs.
        nv_lw_stat = _quant_lw(bf_lw, iscale=0.05)
        ref_m = Hy4LatentMoe(
            args, nv_lw_stat, use_fused_moe=False, use_nvfp4_cutlass=True
        )
        ranks = []
        for ep_r in range(2):
            r_lw = dict(nv_lw_stat)
            sl = slice(ep_r * 4, (ep_r + 1) * 4)
            for k in (
                W.moe_w1,
                W.moe_s1,
                W.moe_w1_s2,
                W.moe_w1_i_s,
                W.moe_w2,
                W.moe_s2,
                W.moe_w2_s2,
                W.moe_w2_i_s,
            ):
                r_lw[k] = nv_lw_stat[k][sl].clone()
            r_args = replace(args, ep_size=2, ep_rank=ep_r, dp_size=2, dp_rank=ep_r)
            m_r = Hy4LatentMoe(
                r_args, r_lw, use_fused_moe=False, use_nvfp4_cutlass=True
            )
            self.assertTrue(m_r._nvfp4_moe and m_r.stage_ep)
            ranks.append(m_r)

        def _run_2rank_nvfp4_stage_ep(x0: torch.Tensor, x1: torch.Tensor):
            t0, t1 = int(x0.shape[0]), int(x1.shape[0])
            pad_m = max(t0, t1)
            pad_all = torch.zeros(
                (2 * pad_m, lat), dtype=torch.bfloat16, device=x0.device
            )
            pad_w = torch.zeros(
                (2 * pad_m, args.n_activated_experts),
                dtype=torch.float32,
                device=x0.device,
            )
            pad_id = torch.full(
                (2 * pad_m, args.n_activated_experts),
                -1,
                dtype=torch.int32,
                device=x0.device,
            )
            out_r = [None, None]
            for r_idx, (m_r, x_r) in enumerate(zip(ranks, (x0, x1))):
                m_r.stage_all_reduce_max = lambda _: pad_m

                def _ag(t, _r=r_idx):
                    if t.dtype == torch.bfloat16:
                        pad_all[_r * pad_m : (_r + 1) * pad_m].copy_(t)
                        return pad_all
                    if t.dtype == torch.float32:
                        pad_w[_r * pad_m : (_r + 1) * pad_m].copy_(t)
                        return pad_w
                    pad_id[_r * pad_m : (_r + 1) * pad_m].copy_(t)
                    return pad_id

                m_r.stage_all_gather = _ag
            # Compute local routed contributions via two-step hook: run first half gather across both ranks.
            prepared = []
            for r_idx, (m_r, x_r) in enumerate(zip(ranks, (x0, x1))):
                t_local = int(x_r.reshape(-1, h).shape[0])
                if t_local > 0:
                    tw, ti, _, li, sf8, so = m_r._nvfp4_prepare_local(x_r)
                    sl = torch.zeros((pad_m, lat), dtype=li.dtype, device=x_r.device)
                    sl[:t_local].copy_(li)
                    sw = torch.zeros(
                        (pad_m, args.n_activated_experts),
                        dtype=torch.float32,
                        device=x_r.device,
                    )
                    sw[:t_local].copy_(tw.float())
                    si = torch.full(
                        (pad_m, args.n_activated_experts),
                        -1,
                        dtype=torch.int32,
                        device=x_r.device,
                    )
                    si[:t_local].copy_(ti.to(torch.int32))
                else:
                    sl = torch.zeros((pad_m, lat), dtype=x_r.dtype, device=x_r.device)
                    sw = torch.zeros(
                        (pad_m, args.n_activated_experts),
                        dtype=torch.float32,
                        device=x_r.device,
                    )
                    si = torch.full(
                        (pad_m, args.n_activated_experts),
                        -1,
                        dtype=torch.int32,
                        device=x_r.device,
                    )
                    sf8, so = None, 0.0
                pad_all[r_idx * pad_m : (r_idx + 1) * pad_m].copy_(sl)
                pad_w[r_idx * pad_m : (r_idx + 1) * pad_m].copy_(sw)
                pad_id[r_idx * pad_m : (r_idx + 1) * pad_m].copy_(si)
                prepared.append((t_local, sf8, so))
            routed_sum = ranks[0]._run_local_nvfp4(pad_all, pad_w, pad_id) + ranks[
                1
            ]._run_local_nvfp4(pad_all, pad_w, pad_id)
            for r_idx, (m_r, x_r) in enumerate(zip(ranks, (x0, x1))):
                t_local = int(x_r.reshape(-1, h).shape[0])
                m_r.stage_all_reduce_max = lambda _: pad_m
                m_r.stage_all_gather = lambda t: (
                    pad_all
                    if t.dtype == torch.bfloat16
                    else (pad_w if t.dtype == torch.float32 else pad_id)
                )
                m_r.stage_reduce_scatter = lambda _all, _r=r_idx: routed_sum[
                    _r * pad_m : (_r + 1) * pad_m
                ]
                out_r[r_idx] = m_r.forward(x_r)
            return out_r[0], out_r[1]

        with torch.no_grad():
            for t0, t1 in ((0, 3), (2, 5)):
                x0 = _rand(t0, h, sc=0.4)
                x1 = _rand(t1, h, sc=0.4)
                y0, y1 = _run_2rank_nvfp4_stage_ep(x0, x1)
                self.assertEqual(tuple(y0.shape), (t0, h))
                self.assertEqual(tuple(y1.shape), (t1, h))
                if t0 > 0:
                    torch.testing.assert_close(
                        y0, ref_m.forward(x0), rtol=2e-2, atol=2e-2
                    )
                torch.testing.assert_close(y1, ref_m.forward(x1), rtol=2e-2, atol=2e-2)


class Hy4Fp8LinearBlockAndAttnSm103Test(_Sm10xCase):
    def test_fp8_dense_mlp_and_attention_qa_kva_parity(self):
        args = _mini_args()
        torch.manual_seed(29)
        hc, d = args.hc_mult, args.dim
        lw_b = {
            **hy4_t.make_attn_weights(args, layer_id=0, device="cuda", seed=29),
            **hy4_t.make_indexer_weights(args, device="cuda", seed=31),
            W.hy4_dense_w1: _rand(d, d, sc=0.05),
            W.hy4_dense_w2: _rand(d, d, sc=0.05),
            W.hy4_dense_w3: _rand(d, d, sc=0.05),
            W.hy4_post_fc2_norm: torch.ones(d, device="cuda"),
            W.pre_ln_gamma: torch.ones(d, device="cuda"),
            W.post_ln_gamma: torch.ones(d, device="cuda"),
            W.hy4_hc_attn_fn: hy4_t._r(2 * hc, hc * d).cuda(),
            W.hy4_hc_attn_base: hy4_t._r(2 * hc).cuda(),
            W.hy4_hc_attn_scale: hy4_t._r(2).cuda(),
            W.hy4_hc_ffn_fn: hy4_t._r(2 * hc, hc * d).cuda(),
            W.hy4_hc_ffn_base: hy4_t._r(2 * hc).cuda(),
            W.hy4_hc_ffn_scale: hy4_t._r(2).cuda(),
        }
        lw_f = _quant_lw(lw_b)
        mr, mf = hy4_blk.Hy4DenseMlp(args, lw_b), hy4_blk.Hy4DenseMlp(args, lw_f)
        self.assertIsNotNone(mf._w13_fp8)
        xm = _rand(2, 16, d, sc=0.4)
        rope = Hy4Rope(args)
        br = hy4_blk.Hy4DecoderBlock(args, lw_b, 0, rope)
        bf = hy4_blk.Hy4DecoderBlock(args, lw_f, 0, rope)
        self.assertIsNotNone(bf.attn._q_kv_a_fp8)
        self.assertTrue(bf._wants_gate_fp8)
        st = _rand(2, 16, hc, d, sc=0.3)
        pos = torch.arange(16, device="cuda").unsqueeze(0).expand(2, 16)
        with torch.no_grad():
            self.assertGreater(_cos(mf.forward(xm), mr.forward(xm)), 0.995)
            or_, _ = br.forward(st, pos, cache=hy4_attn.OracleKVCache())
            of, _ = bf.forward(st, pos, cache=hy4_attn.OracleKVCache())
        self.assertGreater(_cos(of, or_), 0.995)


class Hy4Nvfp4KvCacheAndAttentionSm103Test(_Sm10xCase):
    def test_nvfp4_kv_triton_pack_unpack_and_paged_pools(self):
        torch.manual_seed(41)
        lat, rope = _rand(3, 17, 512, sc=0.4), _rand(3, 17, 64, sc=0.4)
        p = nvfp4_kv_kernels.pack_mla_kv_nvfp4(lat, rope)
        self.assertEqual((p.dtype, tuple(p.shape)), (torch.uint8, (3, 17, 432)))
        u = nvfp4_kv_kernels.unpack_mla_kv_nvfp4(p)
        self.assertTrue(torch.equal(u[..., 512:], rope))
        self.assertGreater(_cos(u[..., :512], lat), 0.99)

        ik = _rand(3, 17, 128, sc=0.4)
        pi = nvfp4_kv_kernels.pack_indexer_kv_nvfp4(ik)
        self.assertEqual(tuple(pi.shape), (3, 17, 80))
        self.assertGreater(_cos(nvfp4_kv_kernels.unpack_indexer_kv_nvfp4(pi), ik), 0.99)

        tpb, n_blk, row_mla = 8, 8, 10 * 432
        pool = torch.zeros((n_blk, row_mla), dtype=torch.uint8, device="cuda")
        tbl = torch.tensor([[1, 3, 5], [2, 4, 6]], dtype=torch.int32, device="cuda")
        st = torch.zeros(2, dtype=torch.long, device="cuda")
        ed = torch.tensor([11, 11], dtype=torch.long, device="cuda")
        fl = torch.zeros(2, dtype=torch.int32, device="cuda")
        pa = (tpb, row_mla, 3, n_blk, 432, fl)
        lat2, rope2 = lat[:2, :11].contiguous(), rope[:2, :11].contiguous()
        with torch.no_grad():
            paged_kernels.paged_write(lat2, rope2, st, tbl, pool, *pa, validate=True)
            self.assertFalse(bool(fl.any()))
            rd = paged_kernels.paged_read(pool, st, ed, tbl, 11, *pa, validate=True)
        self.assertGreater(_cos(rd[..., :512], lat2), 0.99)
        self.assertTrue(torch.equal(rd[..., 512:], rope2))

    def test_direct_paged_sliding_and_indexed_nvfp4_kv_attention(self):
        args = _mini_args(
            with_idx=True, mlp_layer_types=["dense", "dense"], nvfp4_kv_cache=True
        )
        args_bf = Hy4Args(**{**vars(args), "nvfp4_kv_cache": False})
        rope = Hy4Rope(args)
        lw0 = {
            **hy4_t.make_attn_weights(args, 0, device="cuda", seed=51),
            **hy4_t.make_indexer_weights(args, device="cuda", seed=52),
        }
        lw1 = hy4_t.make_attn_weights(args, 1, device="cuda", seed=53)
        a0_b = hy4_attn.Hy4GatedMla(
            args_bf, lw0, 0, rope, indexer=Hy4CompressedIndexer(args_bf, lw0, rope)
        )
        a0_n = hy4_attn.Hy4GatedMla(
            args, lw0, 0, rope, indexer=Hy4CompressedIndexer(args, lw0, rope)
        )
        a1_b = hy4_attn.Hy4GatedMla(args_bf, lw1, 1, rope)
        a1_n = hy4_attn.Hy4GatedMla(args, lw1, 1, rope)
        kvc_b, kvc_n = _build_kv(args_bf, dev="cuda"), _build_kv(args, dev="cuda")
        am_b, am_n = _amap_pair()
        torch.manual_seed(61)
        for st, s in ((0, 16), (16, 1), (17, 4)):
            xs = _rand(1, s, args.dim, sc=0.3)
            pos = torch.arange(st, st + s, device="cuda").unsqueeze(0)
            for am in (am_b, am_n):
                _set_step(am, st, s, pre=False, ver=(s > 1), dev="cuda")
            ws = torch.tensor([st], dtype=torch.long, device="cuda")
            ed = torch.tensor([st + s], dtype=torch.long, device="cuda")
            pb = hy4_paged.PagedHy4Cache(
                args_bf, kvc_b, am_b, ws, q_len=s, device="cuda", ends=ed
            )
            pn = hy4_paged.PagedHy4Cache(
                args, kvc_n, am_n, ws, q_len=s, device="cuda", ends=ed
            )
            with torch.no_grad():
                y0b = a0_b.forward(xs, pos, cache=pb, indexer_position_ids=pos.clone())
                y0n = a0_n.forward(xs, pos, cache=pn, indexer_position_ids=pos.clone())
                y1b, y1n = a1_b.forward(xs, pos, cache=pb), a1_n.forward(
                    xs, pos, cache=pn
                )
            self.assertGreater(_cos(y0n, y0b), 0.99)
            self.assertGreater(_cos(y1n, y1b), 0.99)

        da = hy4_t.make_dfly_args(
            n_layers=1,
            dim=256,
            heads=32,
            swa_heads=32,
            q_lora_rank=512,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=128,
            dense_inter_dim=256,
            mrope_section=[12, 10, 10],
            context_local_window=4,
        )
        dlw = hy4_t.make_dfly_layer_weights(da, 0, device="cuda")
        for k in (
            W.hy4_q_a_w,
            W.hy4_q_b_w,
            W.hy4_kv_a_w,
            W.hy4_kv_kc,
            W.hy4_kv_vc,
            W.hy4_gate_w,
            W.hy4_o_w,
        ):
            dlw[k] = dlw[k].to(torch.bfloat16)
        scale = hy4_dfly.Hy4DflyAttention(
            hy4_dfly.Hy4DflyArgs(**{**vars(da), "nvfp4_kv_cache": True}),
            dlw,
            0,
            Hy4Rope(da),
        ).scale
        lh, rh = _rand(1, 16, 512, sc=0.3), _rand(1, 16, 64, sc=0.3)
        kv_b = torch.cat([lh, rh], dim=-1).view(16, 1, 576).contiguous()
        kv_n = (
            nvfp4_kv_kernels.pack_mla_kv_nvfp4(lh[0], rh[0])
            .view(16, 1, 432)
            .contiguous()
        )

        def _ti(x, dt=torch.int32):
            return torch.tensor(x, dtype=dt, device="cuda")

        kw = dict(
            q_nope=_rand(1, 3, 32, 192, sc=0.2),
            q_pe=_rand(1, 3, 32, 64, sc=0.2),
            kc=dlw[W.hy4_kv_kc].view(32, 192, 512),
            vc=dlw[W.hy4_kv_vc].view(32, 128, 512),
            gate=_rand(1, 3, 32, 128, sc=0.2),
            sink=dlw[W.hy4_attn_sink].float(),
            table=_ti([[0, 1]]),
            seq=8,
            stride_slots=8,
            n_blocks=2,
            ends=_ti([16], torch.long),
            q_len=3,
            history_indices=_ti([[0, 2, 5, 8]]),
            dfly_window=4,
            max_visible=12,
            scale=scale,
        )
        with torch.no_grad():
            ob = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(kv_3d=kv_b, **kw)
            on = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(kv_3d=kv_n, **kw)
        self.assertTrue(ob is not None and on is not None)
        self.assertGreater(_cos(on, ob), 0.99)


class Hy4Nvfp4MultiLayerE2ESm103Test(_Sm10xCase):
    def test_two_layer_hy4flash_model_prefill_decode_verify_parity_and_compat(self):
        torch.manual_seed(77)
        args = _mini_args(
            with_idx=True,
            n_routed_experts=8,
            n_shared_experts=1,
            hc_mult=2,
            nvfp4_kv_cache=False,
        )
        bf_mw = hy4_t.make_bf16_model_weights(args, device="cuda")
        nv_mw = ModelWeights(args.n_layers, "cuda", torch.bfloat16)
        nv_mw.global_weights = dict(bf_mw.global_weights)
        for lid in range(args.n_layers):
            nv_mw.weights[lid] = _quant_lw(bf_mw.weights[lid])
        cfg_b, cfg_n = (
            hy4_t.make_fake_model_config(args),
            hy4_t.make_fake_model_config(args),
        )
        cfg_n.quant_config = qc_mod.DEFAULT_HY4_NVFP4_FP8_QUANT_CONFIG
        args_nv = Hy4Args(**{**vars(args), "nvfp4_kv_cache": True})
        mb, mn = (
            Hy4FlashModel(cfg_b, ParallelismConfig(), bf_mw),
            Hy4FlashModel(cfg_n, ParallelismConfig(), nv_mw),
        )
        self.assertTrue(
            mb.initialize(SimpleNamespace(kv_cache=_build_kv(args, dev="cuda")))
        )
        self.assertTrue(
            mn.initialize(SimpleNamespace(kv_cache=_build_kv(args_nv, dev="cuda")))
        )
        self.assertTrue(mn.hy4_args.nvfp4_kv_cache and not mb.hy4_args.nvfp4_kv_cache)
        self.assertIsNotNone(mn.transformer.blocks[0].attn._q_kv_a_fp8)
        m1 = mn.transformer.blocks[1].mlp
        self.assertTrue(m1._nvfp4_moe and (m1._nvfp4_aot or m1._nvfp4_trtllm))

        am_b, am_n = _amap_pair()
        ids = torch.arange(1, 22, dtype=torch.int32, device="cuda")
        for st, cnt, pre, ver in (
            (0, 12, True, False),
            (12, 1, False, False),
            (13, 4, False, True),
        ):
            for am in (am_b, am_n):
                _set_step(am, st, cnt, pre=pre, ver=ver, dev="cuda")
            inp = ids[st : st + cnt]
            with torch.no_grad():
                ob = mb.forward(
                    PyModelInputs(input_ids=inp, attention_inputs=am_b)
                ).hidden_states
                on = mn.forward(
                    PyModelInputs(input_ids=inp, attention_inputs=am_n)
                ).hidden_states
            self.assertEqual(tuple(on.shape), (cnt, args.dim))
            self.assertTrue(torch.isfinite(on).all())
            self.assertGreater(_cos(on, ob), 0.96)


if __name__ == "__main__":
    _f = os.environ.get("TESTBRIDGE_TEST_ONLY")
    if _f:
        unittest.main(argv=[sys.argv[0], *[t for t in _f.split(":") if t]])
    else:
        unittest.main()
