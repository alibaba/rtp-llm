"""Unit tests for Inkling-2 & Inkling-2-Loop config and weights."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest import mock

import torch
from safetensors.torch import save_file

from rtp_llm.config.quant_config import Inkling2QuantConfig
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.tensor_source import TensorCollector
from rtp_llm.models.inkling2 import (
    INKLING2_W,
    Inkling2,
    Inkling2Loop,
    Inkling2WeightInfo,
    get_inkling2_config,
)
from rtp_llm.ops import (
    HWKernelConfig,
    KVCacheConfig,
    ParallelismConfig,
    RopeStyle,
)
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W


def _base_text_config(
    *,
    num_layers: int,
    hidden_size: int,
    head_num: int,
    head_num_kv: int = 8,
    head_dim: int = 128,
    d_rel: int = 16,
    rel_extent: int = 1024,
    vocab_size: int = 201024,
    expert_num: int = 384,
    moe_k: int = 8,
    inter_size: int = 2304,
    local_ids: List[int],
    n_layers_per_block: int = 6,
) -> Dict[str, Any]:
    return {
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "num_attention_heads": head_num,
        "num_key_value_heads": head_num_kv,
        "head_dim": head_dim,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": local_ids,
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": min(vocab_size, 200058),
        "final_logit_softcapping": 30.0,
        "swa_head_dim": head_dim,
        "swa_num_attention_heads": head_num,
        "swa_num_key_value_heads": head_num_kv,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": n_layers_per_block,
        "attn_res_normalize_values": True,
        "n_routed_experts": expert_num,
        "num_experts_per_tok": moe_k,
        "n_shared_experts": 0,
        "intermediate_size": inter_size,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
    }


def _small_config_dict() -> Dict[str, Any]:
    local_ids = [i for i in range(48) if (i + 1) % 6 != 0]
    return {
        "architectures": ["Inkling2ForConditionalGeneration"],
        "model_type": "inkling2",
        "eos_token_id": 200006,
        "text_config": _base_text_config(
            num_layers=48, hidden_size=4608, head_num=48, expert_num=384, inter_size=2304, local_ids=local_ids
        ),
        "mtp_config": {"num_hidden_layers": 5, "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48]},
    }


def _mini_config_dict() -> Dict[str, Any]:
    local_ids = [i for i in range(24) if (i + 1) % 6 != 0]
    tc = _base_text_config(
        num_layers=24, hidden_size=2304, head_num=24, expert_num=128, inter_size=1152, local_ids=local_ids
    )
    tc["model_type"] = "inkling2_loop_text"
    tc["loop_config"] = {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False}
    return {
        "dtype": "bfloat16",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": tc,
        "mtp_config": {"num_hidden_layers": 3, "target_layer_ids": [5, 23, 41, 48]},
    }


def _hf_quant_config_dict(nvfp4_layers: List[int], mxfp8_layers: List[int]) -> Dict[str, Any]:
    groups = []
    for dtype, layers in (("nvfp4", nvfp4_layers), ("mxfp8", mxfp8_layers)):
        if layers:
            groups.append({
                "compute_dtype": dtype,
                "tensors": [f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in layers]
                + [f"model.llm.layers.{i}.mlp.experts.w2_weight" for i in layers],
            })
    return {"quant_method": "inkling2", "model": {"parameter_groups": groups}}


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as writer:
        json.dump(payload, writer)


def _create_synthetic_ckpt(
    ckpt_dir: str, *, num_physical_layers: int, local_layer_ids: List[int],
    nvfp4_layers: List[int], mxfp8_layers: List[int], hidden_size: int = 64,
    head_num: int = 4, head_num_kv: int = 2, head_dim: int = 16, d_rel: int = 4,
    rel_extent: int = 16, sconv_kernel_size: int = 4, vocab_size: int = 32,
    expert_num: int = 4, inter_size: int = 32, n_layers_per_block: int = 6,
) -> Dict[str, torch.Tensor]:
    text_cfg = _base_text_config(
        num_layers=num_physical_layers, hidden_size=hidden_size, head_num=head_num,
        head_num_kv=head_num_kv, head_dim=head_dim, d_rel=d_rel, rel_extent=rel_extent,
        vocab_size=vocab_size, expert_num=expert_num, moe_k=2, inter_size=inter_size,
        local_ids=local_layer_ids, n_layers_per_block=n_layers_per_block,
    )
    text_cfg["model_max_length"] = 4096
    _write_json(os.path.join(ckpt_dir, "config.json"), {
        "architectures": ["Inkling2ForConditionalGeneration"],
        "model_type": "inkling2",
        "eos_token_id": 200006,
        "text_config": text_cfg,
    })
    _write_json(os.path.join(ckpt_dir, "hf_quant_config.json"), _hf_quant_config_dict(nvfp4_layers, mxfp8_layers))
    gen = torch.Generator().manual_seed(42)
    bf16 = lambda *s: torch.randn(s, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    f32 = lambda *s: torch.randn(s, generator=gen, dtype=torch.float32)
    u8 = lambda *s: torch.randint(0, 255, s, generator=gen, dtype=torch.uint8)
    fp8 = lambda *s: torch.randn(s, generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn)

    tensors: Dict[str, torch.Tensor] = {
        "model.llm.embed.weight": bf16(vocab_size, hidden_size),
        "model.llm.embed_norm.weight": bf16(hidden_size),
        "model.llm.norm.weight": bf16(hidden_size),
        "model.llm.unembed.weight": bf16(vocab_size, hidden_size),
        "model.llm.attn_res.output_query": f32(hidden_size),
    }
    local_set, mxfp8_set = set(local_layer_ids), set(mxfp8_layers)
    q_dim, kv_dim = head_num * head_dim, head_num_kv * head_dim
    for lid in range(num_physical_layers):
        p = f"model.llm.layers.{lid}"
        is_local = lid in local_set
        if lid >= 1:
            tensors[f"model.llm.attn_res.attn_queries.{lid - 1}"] = f32(hidden_size) if is_local else f32(3, hidden_size)
        tensors[f"model.llm.attn_res.mlp_queries.{lid}"] = f32(hidden_size)
        if is_local:
            tensors[f"{p}.attn_norm.weight"] = bf16(hidden_size)
            tensors[f"{p}.attn.k_sconv.weight"] = bf16(kv_dim, 1, sconv_kernel_size)
            tensors[f"{p}.attn.v_sconv.weight"] = bf16(kv_dim, 1, sconv_kernel_size)
        else:
            tensors[f"{p}.q_input_norm.weight"] = bf16(hidden_size)
            tensors[f"{p}.k_input_norm.weight"] = bf16(hidden_size)
            tensors[f"{p}.v_input_norm.weight"] = bf16(hidden_size)
            tensors[f"{p}.attn.k_sconv.static_w"] = bf16(sconv_kernel_size, kv_dim)
            tensors[f"{p}.attn.k_sconv.weight_proj"] = bf16(head_num_kv * sconv_kernel_size, hidden_size)
            tensors[f"{p}.attn.v_sconv.static_w"] = bf16(sconv_kernel_size, kv_dim)
            tensors[f"{p}.attn.v_sconv.weight_proj"] = bf16(head_num_kv * sconv_kernel_size, hidden_size)
        tensors.update({
            f"{p}.mlp_norm.weight": bf16(hidden_size),
            f"{p}.attn.wq_du.weight": bf16(q_dim, hidden_size),
            f"{p}.attn.wk_dv.weight": bf16(kv_dim, hidden_size),
            f"{p}.attn.wv_dv.weight": bf16(kv_dim, hidden_size),
            f"{p}.attn.wr_du.weight": bf16(head_num * d_rel, hidden_size),
            f"{p}.attn.gate_attn.weight": bf16(q_dim, hidden_size),
            f"{p}.attn.attn_sink_proj.weight": bf16(head_num, hidden_size),
            f"{p}.attn.wo_ud.weight": bf16(hidden_size, q_dim),
            f"{p}.attn.q_l2_clip.scale": bf16(head_num, head_dim),
            f"{p}.attn.rel_l2_clip.scale": bf16(head_num, d_rel),
            f"{p}.attn.rel_logits_proj.proj": bf16(d_rel, rel_extent),
            f"{p}.attn_sconv.weight": bf16(hidden_size, 1, sconv_kernel_size),
            f"{p}.mlp_sconv.weight": bf16(hidden_size, 1, sconv_kernel_size),
            f"{p}.mlp.gate.weight": bf16(expert_num, hidden_size),
            f"{p}.mlp.gate.bias": f32(expert_num),
        })
        if lid in mxfp8_set:
            tensors.update({
                f"{p}.mlp.experts.w13_weight": fp8(expert_num, 2 * inter_size, hidden_size),
                f"{p}.mlp.experts.w13_weight_scale": u8(expert_num, 2 * inter_size, hidden_size // 32),
                f"{p}.mlp.experts.w2_weight": fp8(expert_num, hidden_size, inter_size),
                f"{p}.mlp.experts.w2_weight_scale": u8(expert_num, hidden_size, inter_size // 32),
            })
        else:
            tensors.update({
                f"{p}.mlp.experts.w13_weight": u8(expert_num, 2 * inter_size, hidden_size // 2),
                f"{p}.mlp.experts.w13_weight_scale": fp8(expert_num, 2 * inter_size, hidden_size // 16),
                f"{p}.mlp.experts.w13_weight_amax": f32(expert_num),
                f"{p}.mlp.experts.w13_weight_outer_scale_denominator": torch.tensor([2688.0], dtype=torch.float32),
                f"{p}.mlp.experts.w2_weight": u8(expert_num, hidden_size, inter_size // 2),
                f"{p}.mlp.experts.w2_weight_scale": fp8(expert_num, hidden_size, inter_size // 16),
                f"{p}.mlp.experts.w2_weight_amax": f32(expert_num),
                f"{p}.mlp.experts.w2_weight_outer_scale_denominator": torch.tensor([2688.0], dtype=torch.float32),
            })
    save_file(tensors, os.path.join(ckpt_dir, "model-00001-of-00001.safetensors"))
    return tensors


def _make_parallelism(*, tp_size: int = 1, tp_rank: int = 0, ep_size: int = 1, ep_rank: int = 0) -> ParallelismConfig:
    pc = ParallelismConfig()
    pc.tp_size, pc.tp_rank, pc.ep_size, pc.ep_rank = tp_size, tp_rank, ep_size, ep_rank
    pc.dp_size, pc.dp_rank = 1, 0
    pc.world_size = max(tp_size, ep_size)
    pc.world_rank = max(tp_rank, ep_rank)
    pc.local_world_size, pc.local_rank = pc.world_size, pc.world_rank
    return pc


class _FakeCpuDevice:
    support_dio_load = False

    def maybe_rewrite_weight_by_key(self, key, tensor, use_swizzle_a=None):
        del key, use_swizzle_a
        return tensor

    def get_mem_info(self):
        return SimpleNamespace(free=16 * 1024**3, used=0)


class Inkling2ConfigAndWeightTest(unittest.TestCase):
    def test_small_config_parsing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_json(os.path.join(tmpdir, "config.json"), _small_config_dict())
            _write_json(os.path.join(tmpdir, "hf_quant_config.json"), _hf_quant_config_dict(list(range(40)), list(range(40, 48))))
            cfg = Inkling2.create_config(tmpdir)
            self.assertEqual((cfg.num_layers, cfg.hidden_size, cfg.vocab_size), (48, 4608, 201024))
            self.assertEqual((cfg.attn_config.head_num, cfg.attn_config.kv_head_num, cfg.attn_config.size_per_head, cfg.attn_config.sliding_window), (48, 8, 128, 1024))
            self.assertEqual(cfg.attn_config.rope_config.style, RopeStyle.No)
            self.assertEqual((cfg.expert_num, cfg.moe_k, cfg.moe_inter_size), (384, 8, 2304))
            self.assertIsInstance(cfg.quant_config, Inkling2QuantConfig)
            icfg = get_inkling2_config(cfg)
            self.assertEqual((icfg["num_physical_layers"], icfg["num_logical_layers"]), (48, 48))
            self.assertEqual(icfg["global_layer_ids"], [5, 11, 17, 23, 29, 35, 41, 47])
            self.assertEqual((icfg["nvfp4_layers"], icfg["mxfp8_layers"]), (list(range(40)), list(range(40, 48))))
            self.assertEqual(len(cfg.kv_cache_spec_descs), 48)

    def test_mini_loop_config_parsing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_json(os.path.join(tmpdir, "config.json"), _mini_config_dict())
            _write_json(os.path.join(tmpdir, "hf_quant_config.json"), _hf_quant_config_dict(list(range(20)), list(range(20, 24))))
            cfg = Inkling2Loop.create_config(tmpdir)
            self.assertEqual((cfg.num_layers, cfg.hidden_size, cfg.expert_num, cfg.moe_inter_size), (48, 2304, 128, 1152))
            icfg = get_inkling2_config(cfg)
            self.assertEqual((icfg["num_physical_layers"], icfg["num_logical_layers"]), (24, 48))
            self.assertEqual(icfg["global_layer_ids"], [5, 11, 17, 23])
            self.assertEqual(icfg["loop_config"], {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False})
            self.assertEqual(len(cfg.kv_cache_spec_descs), 48)

    def _load_synthetic(self, ckpt_dir: str, model_cls, *, tp_size: int = 1, tp_rank: int = 0, ep_size: int = 1, ep_rank: int = 0):
        cfg = model_cls.create_config(ckpt_dir)
        cfg.phy2log_path = ""
        cfg.init_precision_config(kv_cache_config=None, act_type="bf16")
        pc = _make_parallelism(tp_size=tp_size, tp_rank=tp_rank, ep_size=ep_size, ep_rank=ep_rank)
        wi = Inkling2WeightInfo(cfg, pc, HWKernelConfig(), KVCacheConfig())
        db = CkptDatabase(ckpt_dir)
        with mock.patch("rtp_llm.device.get_current_device", return_value=_FakeCpuDevice()):
            loader = ModelLoader(cfg, wi, None, db, load_method=LoadMethod.SCRATCH, force_cpu_load_weights=True)
            loaded = loader.load_weights(device="cpu")
        return cfg, wi, db, loader, loaded

    def test_small_weight_loading_exact_dtypes_and_tp_ep_sharding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = _create_synthetic_ckpt(
                tmpdir, num_physical_layers=6, local_layer_ids=[0, 1, 2, 3, 4],
                nvfp4_layers=[0, 1, 2, 3], mxfp8_layers=[4, 5],
            )
            cfg, weight_info, db, loader, mw1 = self._load_synthetic(tmpdir, Inkling2)
            self.assertEqual(len(mw1.weights), 6)
            wi = weight_info.create_model_weight_info(db)
            declared = {k for w in wi.weights for k in w.get_ckpt_tensor_names()}
            for lw in wi.layer_weights:
                for w in lw:
                    declared.update(w.get_ckpt_tensor_names())
            self.assertEqual(declared, set(raw.keys()))
            self.assertEqual(mw1.global_weights[W.embedding].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(mw1.global_weights[INKLING2_W.attn_res_output_query], raw["model.llm.attn_res.output_query"]))
            l0, l5 = mw1.weights[0], mw1.weights[5]
            self.assertEqual((l0[INKLING2_W.moe_w13_weight].dtype, l0[INKLING2_W.moe_w13_scale].dtype), (torch.uint8, torch.float8_e4m3fn))
            self.assertEqual((l5[INKLING2_W.moe_w13_weight].dtype, l5[INKLING2_W.moe_w13_scale].dtype), (torch.float8_e4m3fn, torch.uint8))
            self.assertEqual(l5[INKLING2_W.attn_res_attn_query].shape, (3, 64))

            _, _, _, _, mw_r1 = self._load_synthetic(tmpdir, Inkling2, tp_size=2, tp_rank=1, ep_size=2, ep_rank=1)
            self.assertEqual(mw_r1.global_weights[W.embedding].shape, (32, 32))
            self.assertEqual(mw_r1.weights[0][INKLING2_W.attn_wq_du].shape, (32, 64))
            self.assertTrue(torch.equal(mw_r1.weights[0][INKLING2_W.moe_w13_weight], raw["model.llm.layers.0.mlp.experts.w13_weight"][2:4]))
            self.assertTrue(torch.equal(mw_r1.weights[5][INKLING2_W.moe_w13_scale], raw["model.llm.layers.5.mlp.experts.w13_weight_scale"][2:4]))

            pc_r1 = _make_parallelism(tp_size=2, tp_rank=1, ep_size=2, ep_rank=1)
            wi_r1 = Inkling2WeightInfo(cfg, pc_r1, HWKernelConfig(), KVCacheConfig())
            mwi_r1 = wi_r1.create_model_weight_info(db)
            load_cfg_r1 = wi_r1.create_load_config(torch.bfloat16, db, exported_device=loader._load_config.exported_device, force_cpu_load_weights=True)
            ckpt_key = "model.llm.layers.0.mlp.experts.w13_weight"
            collector = TensorCollector({ckpt_key}, db)
            collector.store_tensor(ckpt_key, raw[ckpt_key])
            got = mwi_r1.get_layer_weight_info(0, INKLING2_W.moe_w13_weight).load(collector, layer_id=0, device="cpu", load_config=load_cfg_r1)
            self.assertTrue(torch.equal(got[INKLING2_W.moe_w13_weight], raw[ckpt_key][2:4]))


if __name__ == "__main__":
    unittest.main()
