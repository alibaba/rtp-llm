"""Unit tests for Inkling-2 & Inkling-2-Loop config, KV+sconv cache, and weights.

All tests are self-contained and use synthetic temporary checkpoints/configs.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest import mock

import torch
from safetensors.torch import save_file

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Inkling2QuantConfig
from rtp_llm.model_factory import ModelFactory
from rtp_llm.model_factory_register import ModelDict
from rtp_llm.model_loader.load_config import LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.tensor_source import TensorCollector
from rtp_llm.models.inkling2 import (
    FULL_KV_TAG,
    INKLING2_CACHE_KEY_HASH_SEED,
    INKLING2_W,
    SCONV_STATE_TAG,
    SWA_KV_TAG,
    Inkling2,
    Inkling2Loop,
    Inkling2WeightInfo,
    build_inkling2_kv_cache_spec_descs,
    build_inkling2_logical_schedule,
    compute_swa_active_tail_blocks,
    configure_inkling2_kv_cache,
    get_inkling2_config,
    get_inkling2_logical_schedule,
    merge_inkling2_loop_message_queries,
    sconv_state_entry_elems,
)
from rtp_llm.ops import (
    CacheGroupType,
    DataType,
    HWKernelConfig,
    HybridAttentionType,
    KVCacheConfig,
    KvCacheDataType,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
    ParallelismConfig,
    RopeStyle,
    TpCacheTransferMode,
)
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import W


def _small_config_dict() -> Dict[str, Any]:
    local_ids = [i for i in range(48) if (i + 1) % 6 != 0]
    return {
        "architectures": ["Inkling2ForConditionalGeneration"],
        "model_type": "inkling2",
        "eos_token_id": 200006,
        "text_config": {
            "model_max_length": 1048576,
            "torch_dtype": "bfloat16",
            "hidden_size": 4608,
            "num_hidden_layers": 48,
            "vocab_size": 201024,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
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
            "unpadded_vocab_size": 200058,
            "final_logit_softcapping": 30.0,
            "swa_head_dim": 128,
            "swa_num_attention_heads": 48,
            "swa_num_key_value_heads": 8,
            "sliding_window_size": 1024,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "intermediate_size": 2304,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
        },
        "vision_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 23,
            "num_attention_heads": 16,
        },
        "mtp_config": {
            "num_hidden_layers": 5,
            "target_layer_ids": [5, 11, 17, 23, 29, 35, 41, 48],
        },
    }


def _mini_config_dict() -> Dict[str, Any]:
    local_ids = [i for i in range(24) if (i + 1) % 6 != 0]
    return {
        "dtype": "bfloat16",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 1048576,
            "torch_dtype": "bfloat16",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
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
            "unpadded_vocab_size": 200058,
            "final_logit_softcapping": 30.0,
            "swa_head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "sliding_window_size": 1024,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "intermediate_size": 1152,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": False,
            },
        },
        "vision_config": {
            "model_type": "inkling2_vision",
            "text_hidden_size": 2304,
            "hidden_size": 1024,
            "num_hidden_layers": 23,
            "num_attention_heads": 16,
        },
        "mtp_config": {
            "num_hidden_layers": 3,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }


def _hf_quant_config_dict(
    nvfp4_layers: List[int], mxfp8_layers: List[int]
) -> Dict[str, Any]:
    groups = []
    if nvfp4_layers:
        groups.append(
            {
                "compute_dtype": "nvfp4",
                "tensors": [
                    f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in nvfp4_layers
                ]
                + [f"model.llm.layers.{i}.mlp.experts.w2_weight" for i in nvfp4_layers],
            }
        )
    if mxfp8_layers:
        groups.append(
            {
                "compute_dtype": "mxfp8",
                "tensors": [
                    f"model.llm.layers.{i}.mlp.experts.w13_weight" for i in mxfp8_layers
                ]
                + [f"model.llm.layers.{i}.mlp.experts.w2_weight" for i in mxfp8_layers],
            }
        )
    return {
        "quant_method": "inkling2",
        "model": {"parameter_groups": groups},
    }


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as writer:
        json.dump(payload, writer)


def _create_synthetic_ckpt(
    ckpt_dir: str,
    *,
    is_loop: bool,
    num_physical_layers: int,
    local_layer_ids: List[int],
    nvfp4_layers: List[int],
    mxfp8_layers: List[int],
    hidden_size: int = 64,
    head_num: int = 4,
    head_num_kv: int = 2,
    head_dim: int = 16,
    d_rel: int = 4,
    rel_extent: int = 16,
    sconv_kernel_size: int = 4,
    vocab_size: int = 32,
    expert_num: int = 4,
    inter_size: int = 32,
    loop_config: Optional[Dict[str, Any]] = None,
    n_layers_per_block: int = 2,
) -> Dict[str, torch.Tensor]:
    """Write a complete synthetic Inkling-2(-Loop) checkpoint and return tensors."""
    text_cfg: Dict[str, Any] = {
        "model_max_length": 4096,
        "torch_dtype": "bfloat16",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_physical_layers,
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
        "local_layer_ids": local_layer_ids,
        "sconv_kernel_size": sconv_kernel_size,
        "unpadded_vocab_size": vocab_size,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": head_dim,
        "swa_num_attention_heads": head_num,
        "swa_num_key_value_heads": head_num_kv,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": n_layers_per_block,
        "attn_res_normalize_values": True,
        "n_routed_experts": expert_num,
        "num_experts_per_tok": 2,
        "n_shared_experts": 0,
        "intermediate_size": inter_size,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
    }
    if loop_config is not None:
        text_cfg["loop_config"] = loop_config

    cfg = {
        "architectures": [
            (
                "Inkling2LoopForConditionalGeneration"
                if is_loop
                else "Inkling2ForConditionalGeneration"
            )
        ],
        "model_type": "inkling2_loop" if is_loop else "inkling2",
        "eos_token_id": 200006,
        "text_config": text_cfg,
    }
    _write_json(os.path.join(ckpt_dir, "config.json"), cfg)
    _write_json(
        os.path.join(ckpt_dir, "hf_quant_config.json"),
        _hf_quant_config_dict(nvfp4_layers, mxfp8_layers),
    )

    gen = torch.Generator().manual_seed(42)

    def _bf16(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(torch.bfloat16)

    def _f32(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32)

    def _u8(*shape: int) -> torch.Tensor:
        return torch.randint(0, 255, shape, generator=gen, dtype=torch.uint8)

    def _fp8(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(
            torch.float8_e4m3fn
        )

    tensors: Dict[str, torch.Tensor] = {
        "model.llm.embed.weight": _bf16(vocab_size, hidden_size),
        "model.llm.embed_norm.weight": _bf16(hidden_size),
        "model.llm.norm.weight": _bf16(hidden_size),
        "model.llm.unembed.weight": _bf16(vocab_size, hidden_size),
        "model.llm.attn_res.output_query": _f32(hidden_size),
    }

    core_start = -1
    core_end = -1
    gate_rank = 0
    if loop_config is not None:
        core_start = int(loop_config["core_start"])
        core_end = int(loop_config["core_end"])
        gate_rank = int(loop_config["gate_rank"])
        core_len = core_end - core_start
        tensors["model.llm.middle_cycle_cross_pass_queries"] = _f32(
            2 * core_len, hidden_size
        )
        tensors["model.llm.middle_cycle_cross_pass_kv_queries"] = _f32(
            2 * core_len, hidden_size
        )

    local_set = set(local_layer_ids)
    mxfp8_set = set(mxfp8_layers)
    q_dim = head_num * head_dim
    kv_dim = head_num_kv * head_dim

    for layer_id in range(num_physical_layers):
        prefix = f"model.llm.layers.{layer_id}"
        is_local = layer_id in local_set
        is_mxfp8 = layer_id in mxfp8_set

        if layer_id >= 1:
            tensors[f"model.llm.attn_res.attn_queries.{layer_id - 1}"] = (
                _f32(hidden_size) if is_local else _f32(3, hidden_size)
            )
        tensors[f"model.llm.attn_res.mlp_queries.{layer_id}"] = _f32(hidden_size)

        if is_local:
            tensors[f"{prefix}.attn_norm.weight"] = _bf16(hidden_size)
        else:
            tensors[f"{prefix}.q_input_norm.weight"] = _bf16(hidden_size)
            tensors[f"{prefix}.k_input_norm.weight"] = _bf16(hidden_size)
            tensors[f"{prefix}.v_input_norm.weight"] = _bf16(hidden_size)
        tensors[f"{prefix}.mlp_norm.weight"] = _bf16(hidden_size)

        tensors[f"{prefix}.attn.wq_du.weight"] = _bf16(q_dim, hidden_size)
        tensors[f"{prefix}.attn.wk_dv.weight"] = _bf16(kv_dim, hidden_size)
        tensors[f"{prefix}.attn.wv_dv.weight"] = _bf16(kv_dim, hidden_size)
        tensors[f"{prefix}.attn.wr_du.weight"] = _bf16(head_num * d_rel, hidden_size)
        tensors[f"{prefix}.attn.gate_attn.weight"] = _bf16(q_dim, hidden_size)
        tensors[f"{prefix}.attn.attn_sink_proj.weight"] = _bf16(head_num, hidden_size)
        tensors[f"{prefix}.attn.wo_ud.weight"] = _bf16(hidden_size, q_dim)
        tensors[f"{prefix}.attn.q_l2_clip.scale"] = _bf16(head_num, head_dim)
        tensors[f"{prefix}.attn.rel_l2_clip.scale"] = _bf16(head_num, d_rel)
        tensors[f"{prefix}.attn.rel_logits_proj.proj"] = _bf16(d_rel, rel_extent)

        if is_local:
            tensors[f"{prefix}.attn.k_sconv.weight"] = _bf16(
                kv_dim, 1, sconv_kernel_size
            )
            tensors[f"{prefix}.attn.v_sconv.weight"] = _bf16(
                kv_dim, 1, sconv_kernel_size
            )
        else:
            tensors[f"{prefix}.attn.k_sconv.static_w"] = _bf16(
                sconv_kernel_size, kv_dim
            )
            tensors[f"{prefix}.attn.k_sconv.weight_proj"] = _bf16(
                head_num_kv * sconv_kernel_size, hidden_size
            )
            tensors[f"{prefix}.attn.v_sconv.static_w"] = _bf16(
                sconv_kernel_size, kv_dim
            )
            tensors[f"{prefix}.attn.v_sconv.weight_proj"] = _bf16(
                head_num_kv * sconv_kernel_size, hidden_size
            )

        tensors[f"{prefix}.attn_sconv.weight"] = _bf16(
            hidden_size, 1, sconv_kernel_size
        )
        tensors[f"{prefix}.mlp_sconv.weight"] = _bf16(hidden_size, 1, sconv_kernel_size)

        if core_start <= layer_id < core_end:
            for ctrl in INKLING2_W.CONTROLLER_NAMES:
                tensors[f"{prefix}.controllers.{ctrl}.down_weight"] = _bf16(
                    gate_rank, 2 * hidden_size
                )
                tensors[f"{prefix}.controllers.{ctrl}.forget_weight"] = _bf16(
                    hidden_size, gate_rank
                )
                tensors[f"{prefix}.controllers.{ctrl}.gain_weight"] = _bf16(
                    hidden_size, gate_rank
                )

        tensors[f"{prefix}.mlp.gate.weight"] = _bf16(expert_num, hidden_size)
        tensors[f"{prefix}.mlp.gate.bias"] = _f32(expert_num)

        if is_mxfp8:
            tensors[f"{prefix}.mlp.experts.w13_weight"] = _fp8(
                expert_num, 2 * inter_size, hidden_size
            )
            tensors[f"{prefix}.mlp.experts.w13_weight_scale"] = _u8(
                expert_num, 2 * inter_size, hidden_size // 32
            )
            tensors[f"{prefix}.mlp.experts.w2_weight"] = _fp8(
                expert_num, hidden_size, inter_size
            )
            tensors[f"{prefix}.mlp.experts.w2_weight_scale"] = _u8(
                expert_num, hidden_size, inter_size // 32
            )
        else:
            tensors[f"{prefix}.mlp.experts.w13_weight"] = _u8(
                expert_num, 2 * inter_size, hidden_size // 2
            )
            tensors[f"{prefix}.mlp.experts.w13_weight_scale"] = _fp8(
                expert_num, 2 * inter_size, hidden_size // 16
            )
            tensors[f"{prefix}.mlp.experts.w13_weight_amax"] = _f32(expert_num)
            tensors[f"{prefix}.mlp.experts.w13_weight_outer_scale_denominator"] = (
                torch.tensor([2688.0], dtype=torch.float32)
            )
            tensors[f"{prefix}.mlp.experts.w2_weight"] = _u8(
                expert_num, hidden_size, inter_size // 2
            )
            tensors[f"{prefix}.mlp.experts.w2_weight_scale"] = _fp8(
                expert_num, hidden_size, inter_size // 16
            )
            tensors[f"{prefix}.mlp.experts.w2_weight_amax"] = _f32(expert_num)
            tensors[f"{prefix}.mlp.experts.w2_weight_outer_scale_denominator"] = (
                torch.tensor([2688.0], dtype=torch.float32)
            )

    save_file(tensors, os.path.join(ckpt_dir, "model-00001-of-00001.safetensors"))
    return tensors


def _make_parallelism(
    *, tp_size: int = 1, tp_rank: int = 0, ep_size: int = 1, ep_rank: int = 0
) -> ParallelismConfig:
    pc = ParallelismConfig()
    pc.tp_size = tp_size
    pc.tp_rank = tp_rank
    pc.ep_size = ep_size
    pc.ep_rank = ep_rank
    pc.dp_size = 1
    pc.dp_rank = 0
    pc.world_size = max(tp_size, ep_size)
    pc.world_rank = max(tp_rank, ep_rank)
    pc.local_world_size = pc.world_size
    pc.local_rank = pc.world_rank
    return pc


class Inkling2RegistrationAndConfigTest(unittest.TestCase):
    def test_factory_registration_and_architecture_resolution(self):
        self.assertIs(ModelFactory.get_model_cls("inkling2"), Inkling2)
        self.assertIs(ModelFactory.get_model_cls("inkling2_loop"), Inkling2Loop)
        self.assertEqual(
            ModelDict.get_ft_model_type_by_config(
                {"architectures": ["Inkling2ForConditionalGeneration"]}
            ),
            "inkling2",
        )
        self.assertEqual(
            ModelDict.get_ft_model_type_by_config(
                {"architectures": ["Inkling2LoopForConditionalGeneration"]}
            ),
            "inkling2_loop",
        )

    def test_small_config_parsing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_json(os.path.join(tmpdir, "config.json"), _small_config_dict())
            _write_json(
                os.path.join(tmpdir, "hf_quant_config.json"),
                _hf_quant_config_dict(list(range(40)), list(range(40, 48))),
            )
            cfg = Inkling2.create_config(tmpdir)
            self.assertEqual(cfg.num_layers, 48)
            self.assertEqual(cfg.hidden_size, 4608)
            self.assertEqual(cfg.vocab_size, 201024)
            self.assertEqual(cfg.special_tokens.eos_token_id, 200006)
            self.assertEqual(cfg.attn_config.head_num, 48)
            self.assertEqual(cfg.attn_config.kv_head_num, 8)
            self.assertEqual(cfg.attn_config.size_per_head, 128)
            self.assertEqual(cfg.attn_config.sliding_window, 1024)
            self.assertEqual(cfg.attn_config.rope_config.style, RopeStyle.No)
            self.assertEqual(cfg.expert_num, 384)
            self.assertEqual(cfg.moe_k, 8)
            self.assertEqual(cfg.moe_inter_size, 2304)
            self.assertEqual(cfg.moe_layer_index, list(range(48)))
            self.assertFalse(cfg.enable_fp32_lm_head)
            self.assertIsInstance(cfg.quant_config, Inkling2QuantConfig)

            icfg = get_inkling2_config(cfg)
            self.assertEqual(icfg["num_physical_layers"], 48)
            self.assertEqual(icfg["num_logical_layers"], 48)
            self.assertEqual(icfg["global_layer_ids"], [5, 11, 17, 23, 29, 35, 41, 47])
            self.assertEqual(icfg["log_scaling_n_floor"], 8192)
            self.assertAlmostEqual(icfg["log_scaling_alpha"], 0.1)
            self.assertAlmostEqual(icfg["qk_l2_clip_threshold"], 22.627416997969522)
            self.assertAlmostEqual(icfg["rel_l2_clip_threshold"], 8.0)
            self.assertEqual(icfg["d_rel"], 16)
            self.assertEqual(icfg["rel_extent"], 1024)
            self.assertEqual(icfg["sconv_kernel_size"], 4)
            self.assertEqual(icfg["n_layers_per_attn_res_block"], 6)
            self.assertTrue(icfg["attn_res_normalize_values"])
            self.assertAlmostEqual(icfg["mlp_gate_softcap"], 4.0)
            self.assertAlmostEqual(icfg["mlp_up_softcap"], 25.0)
            self.assertAlmostEqual(icfg["route_scale"], 8.0)
            self.assertEqual(icfg["unpadded_vocab_size"], 200058)
            self.assertAlmostEqual(icfg["final_logit_softcapping"], 30.0)
            self.assertEqual(icfg["nvfp4_layers"], list(range(40)))
            self.assertEqual(icfg["mxfp8_layers"], list(range(40, 48)))
            self.assertIsNotNone(icfg["vision_config"])
            self.assertIsNotNone(icfg["mtp_config"])
            self.assertEqual(cfg.mm_model_config.mm_sep_tokens, [[200054]])
            self.assertEqual(len(cfg.kv_cache_spec_descs), 48)

    def test_mini_loop_config_parsing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_json(os.path.join(tmpdir, "config.json"), _mini_config_dict())
            _write_json(
                os.path.join(tmpdir, "hf_quant_config.json"),
                _hf_quant_config_dict(list(range(20)), list(range(20, 24))),
            )
            cfg = Inkling2Loop.create_config(tmpdir)
            self.assertEqual(cfg.num_layers, 48)
            self.assertEqual(cfg.hidden_size, 2304)
            self.assertEqual(cfg.vocab_size, 201024)
            self.assertEqual(cfg.special_tokens.eos_token_id, 200006)
            self.assertEqual(cfg.attn_config.head_num, 24)
            self.assertEqual(cfg.attn_config.kv_head_num, 8)
            self.assertEqual(cfg.attn_config.size_per_head, 128)
            self.assertEqual(cfg.expert_num, 128)
            self.assertEqual(cfg.moe_k, 8)
            self.assertEqual(cfg.moe_inter_size, 1152)
            self.assertEqual(cfg.moe_layer_index, list(range(24)))
            self.assertFalse(cfg.enable_fp32_lm_head)

            icfg = get_inkling2_config(cfg)
            self.assertEqual(icfg["num_physical_layers"], 24)
            self.assertEqual(icfg["num_logical_layers"], 48)
            self.assertEqual(icfg["global_layer_ids"], [5, 11, 17, 23])
            self.assertEqual(icfg["log_scaling_n_floor"], 8192)
            self.assertEqual(icfg["nvfp4_layers"], list(range(20)))
            self.assertEqual(icfg["mxfp8_layers"], list(range(20, 24)))
            self.assertEqual(
                icfg["loop_config"],
                {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": False,
                },
            )
            self.assertEqual(len(cfg.kv_cache_spec_descs), 48)

    def test_flat_config_and_default_log_scaling_n_floor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            flat = dict(_small_config_dict()["text_config"])
            flat.pop("log_scaling_n_floor")
            flat["model_type"] = "inkling2"
            flat["eos_token_id"] = 200006
            _write_json(os.path.join(tmpdir, "config.json"), flat)
            cfg = Inkling2.create_config(tmpdir)
            # Default MUST be 8192, never 128000.
            self.assertEqual(get_inkling2_config(cfg)["log_scaling_n_floor"], 8192)

    def test_invalid_loop_configs_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = _mini_config_dict()
            bad["text_config"]["loop_config"]["is_varloop"] = True
            _write_json(os.path.join(tmpdir, "config.json"), bad)
            with self.assertRaisesRegex(ValueError, "is_varloop"):
                Inkling2Loop.create_config(tmpdir)

        with tempfile.TemporaryDirectory() as tmpdir:
            _write_json(os.path.join(tmpdir, "config.json"), _small_config_dict())
            with self.assertRaisesRegex(ValueError, "loop_config"):
                Inkling2Loop.create_config(tmpdir)


class Inkling2ScheduleAndKVCacheTest(unittest.TestCase):
    def test_small_and_mini_48_logical_schedules(self):
        small_local = [i for i in range(48) if (i + 1) % 6 != 0]
        small_sched = build_inkling2_logical_schedule(48, small_local, None)
        self.assertEqual(len(small_sched), 48)
        self.assertEqual([s.logical_idx for s in small_sched], list(range(48)))
        self.assertEqual([s.physical_idx for s in small_sched], list(range(48)))
        self.assertTrue(all(s.pass_idx == 0 for s in small_sched))
        self.assertTrue(all(s.loop_layer_idx is None for s in small_sched))
        self.assertEqual(
            [s.logical_idx for s in small_sched if not s.is_local],
            [5, 11, 17, 23, 29, 35, 41, 47],
        )
        self.assertEqual(
            [s.logical_idx for s in small_sched if s.is_block_boundary],
            [0, 6, 12, 18, 24, 30, 36, 42],
        )

        mini_local = [i for i in range(24) if (i + 1) % 6 != 0]
        loop_cfg = {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        }
        mini_sched = build_inkling2_logical_schedule(24, mini_local, loop_cfg)
        self.assertEqual(len(mini_sched), 48)
        expected_phys = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
        self.assertEqual([s.physical_idx for s in mini_sched], expected_phys)
        self.assertEqual(
            [s.pass_idx for s in mini_sched],
            [0] * 6 + [0] * 12 + [1] * 12 + [2] * 12 + [0] * 6,
        )
        self.assertEqual(
            [s.loop_layer_idx for s in mini_sched],
            [None] * 6 + list(range(12)) * 3 + [None] * 6,
        )
        self.assertEqual(
            [s.logical_idx for s in mini_sched if not s.is_local],
            [5, 11, 17, 23, 29, 35, 41, 47],
        )
        self.assertEqual(
            [s.logical_idx for s in mini_sched if s.is_block_boundary],
            [0, 6, 12, 18, 24, 30, 36, 42],
        )

    def test_kv_and_sconv_cache_spec_descs(self):
        mini_local = [i for i in range(24) if (i + 1) % 6 != 0]
        loop_cfg = {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        }
        sched = build_inkling2_logical_schedule(24, mini_local, loop_cfg)

        # TP=1 Mini: local_kv_dim = 8*128 = 1024 -> sconv entry = 2*1024 + 2*2304 = 6656
        self.assertEqual(sconv_state_entry_elems(8, 128, 2304, tp_size=1), 6656)
        # TP=8 Small: local_kv_dim = 1*128 = 128 -> sconv entry = 2*128 + 2*4608 = 9472
        self.assertEqual(sconv_state_entry_elems(8, 128, 4608, tp_size=8), 9472)
        self.assertEqual(compute_swa_active_tail_blocks(1024, 64), 17)

        descs = build_inkling2_kv_cache_spec_descs(
            schedule=sched,
            head_num_kv=8,
            head_dim=128,
            hidden_size=2304,
            kv_dtype=DataType.TYPE_FP8_E4M3,
            sliding_window_size=1024,
            sconv_kernel_size=4,
            tokens_per_block=64,
            tp_size=2,
        )
        self.assertEqual(len(descs), 48)
        swa_count = 0
        full_count = 0
        for logical_idx, layer_descs in enumerate(descs):
            self.assertEqual(len(layer_descs), 2)
            kv_desc, sconv_desc = layer_descs
            self.assertEqual(kv_desc.cache_type, KVCacheSpecType.MHA)
            self.assertEqual(kv_desc.dtype, DataType.TYPE_FP8_E4M3)
            self.assertEqual(kv_desc.tp_transfer_mode, TpCacheTransferMode.MHA_HEADS)
            self.assertTrue(kv_desc.reuse.enable_prefix_reuse)
            if sched[logical_idx].is_local:
                swa_count += 1
                self.assertEqual(kv_desc.tag, SWA_KV_TAG)
                self.assertEqual(kv_desc.group_type, CacheGroupType.SWA)
                self.assertEqual(kv_desc.tail.active_tail_blocks, 17)
            else:
                full_count += 1
                self.assertEqual(kv_desc.tag, FULL_KV_TAG)
                self.assertEqual(kv_desc.group_type, CacheGroupType.FULL)

            self.assertEqual(sconv_desc.tag, SCONV_STATE_TAG)
            self.assertEqual(sconv_desc.cache_type, KVCacheSpecType.OPAQUE_STATE)
            self.assertTrue(sconv_desc.is_state_cache)
            self.assertEqual(sconv_desc.dtype, DataType.TYPE_BF16)
            self.assertEqual(sconv_desc.entry_dtype, DataType.TYPE_BF16)
            self.assertEqual(
                sconv_desc.entry_count_mode, OpaqueBlockEntryCountMode.EXPLICIT
            )
            self.assertEqual(sconv_desc.explicit_entry_count, 3)
            # TP=2 -> local_kv_dim = 4*128 = 512 -> 2*512 + 2*2304 = 5632
            self.assertEqual(sconv_desc.entry_elems, 5632)
            self.assertEqual(sconv_desc.group_type, CacheGroupType.FULL)
            self.assertTrue(sconv_desc.reuse.enable_prefix_reuse)
            self.assertEqual(sconv_desc.tail.active_tail_blocks, 0)

        self.assertEqual(swa_count, 40)
        self.assertEqual(full_count, 8)

    def test_configure_inkling2_kv_cache_on_model_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_json(os.path.join(tmpdir, "config.json"), _mini_config_dict())
            cfg = Inkling2Loop.create_config(tmpdir)
            cfg.attn_config.kv_cache_dtype = KvCacheDataType.FP8
            kv_cfg = KVCacheConfig()
            kv_cfg.seq_size_per_block = 64
            descs = configure_inkling2_kv_cache(cfg, kv_cfg, tp_size=8)
            self.assertEqual(len(descs), 48)
            self.assertEqual(cfg.cache_key_hash_seed, INKLING2_CACHE_KEY_HASH_SEED)
            self.assertEqual(
                cfg.hybrid_attention_config.hybrid_attention_types,
                [HybridAttentionType.NONE] * 48,
            )
            self.assertEqual(descs[0][0].dtype, DataType.TYPE_FP8_E4M3)
            self.assertEqual(
                descs[0][1].entry_elems,
                sconv_state_entry_elems(8, 128, 2304, tp_size=8),
            )
            self.assertEqual(len(get_inkling2_logical_schedule(cfg)), 48)


class _FakeCpuDevice:
    support_dio_load = False

    def maybe_rewrite_weight_by_key(self, key, tensor, use_swizzle_a=None):
        del key, use_swizzle_a
        return tensor

    def get_mem_info(self):
        return SimpleNamespace(free=16 * 1024**3, used=0)


class Inkling2WeightLoadingTest(unittest.TestCase):
    def test_merge_loop_message_queries_order(self):
        # core_len = 3, hidden = 4
        # queries rows: [q0, mlp0, q1, mlp1, q2, mlp2]
        # kv_queries rows: [k0, v0, k1, v1, k2, v2]
        queries = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
        kv_queries = (torch.arange(6 * 4, dtype=torch.float32) + 100.0).reshape(6, 4)
        merged = merge_inkling2_loop_message_queries([queries, kv_queries])
        self.assertEqual(merged.shape, (3, 4, 4))
        self.assertEqual(merged.dtype, torch.float32)
        for c in range(3):
            self.assertTrue(torch.equal(merged[c, 0], queries[2 * c]))  # q
            self.assertTrue(torch.equal(merged[c, 1], kv_queries[2 * c]))  # k
            self.assertTrue(torch.equal(merged[c, 2], kv_queries[2 * c + 1]))  # v
            self.assertTrue(torch.equal(merged[c, 3], queries[2 * c + 1]))  # mlp

    def _load_synthetic(
        self,
        ckpt_dir: str,
        model_cls,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
    ):
        cfg = model_cls.create_config(ckpt_dir)
        cfg.phy2log_path = ""
        cfg.init_precision_config(kv_cache_config=None, act_type="bf16")
        pc = _make_parallelism(
            tp_size=tp_size, tp_rank=tp_rank, ep_size=ep_size, ep_rank=ep_rank
        )
        hw_cfg = HWKernelConfig()
        kv_cfg = KVCacheConfig()
        weight_info = Inkling2WeightInfo(cfg, pc, hw_cfg, kv_cfg)
        db = CkptDatabase(ckpt_dir)
        fake_device = _FakeCpuDevice()
        with mock.patch("rtp_llm.device.get_current_device", return_value=fake_device):
            loader = ModelLoader(
                model_config=cfg,
                weights_info=weight_info,
                misc_weights_info=None,
                database=db,
                load_method=LoadMethod.SCRATCH,
                force_cpu_load_weights=True,
            )
            loaded = loader.load_weights(device="cpu")
        return cfg, weight_info, db, loader, loaded

    def test_small_weight_loading_exact_dtypes_and_tp_ep_sharding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw = _create_synthetic_ckpt(
                tmpdir,
                is_loop=False,
                num_physical_layers=6,
                local_layer_ids=[0, 1, 2, 3, 4],
                nvfp4_layers=[0, 1, 2, 3],
                mxfp8_layers=[4, 5],
                hidden_size=64,
                head_num=4,
                head_num_kv=2,
                head_dim=16,
                d_rel=4,
                rel_extent=16,
                vocab_size=32,
                expert_num=4,
                inter_size=32,
                n_layers_per_block=6,
            )

            # TP=1, EP=1 full check + 100% key coverage
            cfg, weight_info, db, loader, mw1 = self._load_synthetic(
                tmpdir, Inkling2, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0
            )
            self.assertEqual(len(mw1.weights), 6)
            wi = weight_info.create_model_weight_info(db)
            declared_ckpt_keys = set()
            for w in wi.weights:
                declared_ckpt_keys.update(w.get_ckpt_tensor_names())
            for lw in wi.layer_weights:
                for w in lw:
                    declared_ckpt_keys.update(w.get_ckpt_tensor_names())
            self.assertEqual(declared_ckpt_keys, set(raw.keys()))

            # Global exact dtypes & raw values
            self.assertEqual(mw1.global_weights[W.embedding].dtype, torch.bfloat16)
            self.assertEqual(mw1.global_weights[W.lm_head].dtype, torch.bfloat16)
            self.assertEqual(
                mw1.global_weights[INKLING2_W.attn_res_output_query].dtype,
                torch.float32,
            )
            self.assertTrue(
                torch.equal(
                    mw1.global_weights[INKLING2_W.attn_res_output_query],
                    raw["model.llm.attn_res.output_query"],
                )
            )
            self.assertNotIn(INKLING2_W.loop_cross_pass_queries, mw1.global_weights)

            # Layer 0 (local + NVFP4): no attn_res_attn_query, exact dtypes & [1] denom
            l0 = mw1.weights[0]
            self.assertNotIn(INKLING2_W.attn_res_attn_query, l0)
            self.assertIn(INKLING2_W.attn_norm_weight, l0)
            self.assertIn(INKLING2_W.k_sconv_weight, l0)
            self.assertEqual(l0[INKLING2_W.moe_gate_weight].dtype, torch.bfloat16)
            self.assertEqual(l0[INKLING2_W.moe_gate_bias].dtype, torch.float32)
            self.assertEqual(l0[INKLING2_W.moe_w13_weight].dtype, torch.uint8)
            self.assertEqual(l0[INKLING2_W.moe_w13_scale].dtype, torch.float8_e4m3fn)
            self.assertEqual(l0[INKLING2_W.moe_w2_weight].dtype, torch.uint8)
            self.assertEqual(l0[INKLING2_W.moe_w2_scale].dtype, torch.float8_e4m3fn)
            self.assertEqual(l0[INKLING2_W.moe_w13_amax].dtype, torch.float32)
            self.assertEqual(l0[INKLING2_W.moe_w13_denom].dtype, torch.float32)
            self.assertEqual(l0[INKLING2_W.moe_w13_denom].shape, (1,))
            self.assertEqual(l0[INKLING2_W.moe_w2_denom].shape, (1,))
            self.assertTrue(
                torch.equal(
                    l0[INKLING2_W.moe_w13_weight],
                    raw["model.llm.layers.0.mlp.experts.w13_weight"],
                )
            )

            # Layer 5 (global + MXFP8): [3, H] attn query, q/k/v norms, dynamic sconv, MXFP8 dtypes
            l5 = mw1.weights[5]
            self.assertEqual(l5[INKLING2_W.attn_res_attn_query].shape, (3, 64))
            self.assertEqual(l5[INKLING2_W.attn_res_attn_query].dtype, torch.float32)
            self.assertIn(INKLING2_W.q_input_norm_weight, l5)
            self.assertIn(INKLING2_W.k_sconv_static_w, l5)
            self.assertIn(INKLING2_W.k_sconv_weight_proj, l5)
            self.assertEqual(l5[INKLING2_W.moe_w13_weight].dtype, torch.float8_e4m3fn)
            self.assertEqual(l5[INKLING2_W.moe_w13_scale].dtype, torch.uint8)
            self.assertEqual(l5[INKLING2_W.moe_w2_weight].dtype, torch.float8_e4m3fn)
            self.assertEqual(l5[INKLING2_W.moe_w2_scale].dtype, torch.uint8)
            self.assertNotIn(INKLING2_W.moe_w13_amax, l5)
            self.assertNotIn(INKLING2_W.moe_w13_denom, l5)
            self.assertNotIn(INKLING2_W.moe_w2_amax, l5)
            self.assertNotIn(INKLING2_W.moe_w2_denom, l5)

            # TP=2, EP=2 rank 1 sharding check (direct safetensors EP slice fast path)
            _, _, _, _, mw_r1 = self._load_synthetic(
                tmpdir, Inkling2, tp_size=2, tp_rank=1, ep_size=2, ep_rank=1
            )
            self.assertEqual(mw_r1.global_weights[W.embedding].shape, (32, 32))
            self.assertEqual(mw_r1.global_weights[W.lm_head].shape, (16, 64))
            r1_l0 = mw_r1.weights[0]
            self.assertEqual(r1_l0[INKLING2_W.attn_wq_du].shape, (32, 64))
            self.assertEqual(r1_l0[INKLING2_W.attn_wk_dv].shape, (16, 64))
            self.assertEqual(r1_l0[INKLING2_W.attn_wo_ud].shape, (64, 32))
            self.assertEqual(r1_l0[INKLING2_W.attn_q_l2_clip_scale].shape, (2, 16))
            self.assertEqual(r1_l0[INKLING2_W.attn_rel_l2_clip_scale].shape, (2, 4))
            self.assertEqual(r1_l0[INKLING2_W.attn_rel_logits_proj].shape, (4, 16))
            self.assertEqual(r1_l0[INKLING2_W.k_sconv_weight].shape, (16, 1, 4))
            self.assertEqual(r1_l0[INKLING2_W.attn_sconv_weight].shape, (64, 1, 4))
            self.assertEqual(r1_l0[INKLING2_W.moe_w13_weight].shape, (2, 64, 32))
            self.assertEqual(r1_l0[INKLING2_W.moe_w13_amax].shape, (2,))
            self.assertEqual(r1_l0[INKLING2_W.moe_w13_denom].shape, (1,))
            self.assertTrue(
                torch.equal(
                    r1_l0[INKLING2_W.moe_w13_weight],
                    raw["model.llm.layers.0.mlp.experts.w13_weight"][2:4],
                )
            )
            r1_l5 = mw_r1.weights[5]
            self.assertEqual(r1_l5[INKLING2_W.k_sconv_static_w].shape, (4, 16))
            self.assertEqual(r1_l5[INKLING2_W.k_sconv_weight_proj].shape, (4, 64))
            self.assertEqual(r1_l5[INKLING2_W.moe_w13_weight].shape, (2, 64, 64))
            self.assertEqual(r1_l5[INKLING2_W.moe_w13_scale].shape, (2, 64, 2))
            self.assertTrue(
                torch.equal(
                    r1_l5[INKLING2_W.moe_w13_scale],
                    raw["model.llm.layers.5.mlp.experts.w13_weight_scale"][2:4],
                )
            )

            # Verify TensorCollector fallback path (fastsafetensors mode) on EP=2 rank 1
            pc_r1 = _make_parallelism(tp_size=2, tp_rank=1, ep_size=2, ep_rank=1)
            wi_r1 = Inkling2WeightInfo(cfg, pc_r1, HWKernelConfig(), KVCacheConfig())
            mwi_r1 = wi_r1.create_model_weight_info(db)
            load_cfg_r1 = wi_r1.create_load_config(
                compute_dtype=torch.bfloat16,
                database=db,
                exported_device=loader._load_config.exported_device,
                force_cpu_load_weights=True,
            )
            w13_desc = mwi_r1.get_layer_weight_info(0, INKLING2_W.moe_w13_weight)
            ckpt_key = "model.llm.layers.0.mlp.experts.w13_weight"
            collector = TensorCollector({ckpt_key}, db)
            collector.store_tensor(ckpt_key, raw[ckpt_key])
            loaded_from_collector = w13_desc.load(
                collector, layer_id=0, device="cpu", load_config=load_cfg_r1
            )
            self.assertTrue(
                torch.equal(
                    loaded_from_collector[INKLING2_W.moe_w13_weight],
                    raw[ckpt_key][2:4],
                )
            )

    def test_mini_loop_weight_loading_48_logical_slot_alignment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 8 physical layers, core [2, 6) * 3 passes -> 2 + 12 + 2 = 16 logical layers
            loop_cfg = {
                "core_start": 2,
                "core_end": 6,
                "num_passes": 3,
                "gate_rank": 8,
                "is_varloop": False,
            }
            raw = _create_synthetic_ckpt(
                tmpdir,
                is_loop=True,
                num_physical_layers=8,
                local_layer_ids=[0, 2, 4, 6],
                nvfp4_layers=[0, 1, 2, 3, 4, 5],
                mxfp8_layers=[6, 7],
                hidden_size=64,
                head_num=4,
                head_num_kv=2,
                head_dim=16,
                d_rel=4,
                rel_extent=16,
                vocab_size=32,
                expert_num=4,
                inter_size=32,
                loop_config=loop_cfg,
                n_layers_per_block=2,
            )

            cfg, weight_info, db, _, mw = self._load_synthetic(
                tmpdir, Inkling2Loop, tp_size=2, tp_rank=0, ep_size=2, ep_rank=0
            )
            self.assertEqual(cfg.num_layers, 16)
            self.assertEqual(len(mw.weights), 16)

            # 100% key coverage across all synthetic checkpoint tensors
            wi = weight_info.create_model_weight_info(db)
            declared_ckpt_keys = set()
            for w in wi.weights:
                declared_ckpt_keys.update(w.get_ckpt_tensor_names())
            for lw in wi.layer_weights:
                for w in lw:
                    declared_ckpt_keys.update(w.get_ckpt_tensor_names())
            self.assertEqual(declared_ckpt_keys, set(raw.keys()))

            # Cross-pass queries merged verbatim into [4, 4, 64] F32 (q, k, v, mlp)
            merged = mw.global_weights[INKLING2_W.loop_cross_pass_queries]
            expected_merged = merge_inkling2_loop_message_queries(
                [
                    raw["model.llm.middle_cycle_cross_pass_queries"],
                    raw["model.llm.middle_cycle_cross_pass_kv_queries"],
                ]
            )
            self.assertEqual(merged.shape, (4, 4, 64))
            self.assertEqual(merged.dtype, torch.float32)
            self.assertTrue(torch.equal(merged, expected_merged))

            # Physical layers 0..7 populated; padded logical slots 8..15 empty
            for p in range(8):
                self.assertGreater(len(mw.weights[p]), 0)
                has_ctrl = INKLING2_W.controller_attn_down_weight in mw.weights[p]
                self.assertEqual(has_ctrl, 2 <= p < 6)
                if 2 <= p < 6:
                    self.assertEqual(
                        mw.weights[p][INKLING2_W.controller_attn_down_weight].shape,
                        (8, 128),
                    )
                    self.assertEqual(
                        mw.weights[p][INKLING2_W.controller_mlp_gain_weight].shape,
                        (64, 8),
                    )
            for padded_idx in range(8, 16):
                self.assertEqual(mw.weights[padded_idx], {})

    def test_oversized_expert_tensor_disables_fastsafetensors_iteration(self):
        # Small-scale MXFP8 w13_weight: 384 * 4608 * 4608 = 8.15 GB (> 4 GiB cap)
        # must disable fastsafetensors unfiltered iteration so LoadMethod.AUTO
        # falls back cleanly to EP-sliced LoadMethod.SCRATCH. Mini-scale must stay True.
        pc = _make_parallelism(tp_size=1, tp_rank=0, ep_size=2, ep_rank=0)
        for hidden_size, moe_inter_size, expert_num, expected_auto_fast in [
            (2304, 768, 128, True),
            (4608, 2304, 384, False),
        ]:
            cfg = ModelConfig()
            cfg.num_layers = 48
            cfg.hidden_size = hidden_size
            cfg.mm_related_params.config["inkling2_config"] = {
                "moe_intermediate_size": moe_inter_size,
                "num_physical_layers": 48,
                "local_layer_ids": [],
            }
            cfg.expert_num = expert_num
            wi = Inkling2WeightInfo(cfg, pc, HWKernelConfig(), KVCacheConfig())
            w13_nvfp4 = wi._expert_atomic(
                INKLING2_W.moe_w13_weight,
                "model.llm.layers.0.mlp.experts.w13_weight",
                torch.uint8,
                supports_fastsafetensors_iteration=wi._expert_tensor_supports_fastsafetensors(
                    INKLING2_W.moe_w13_weight, False, torch.uint8
                ),
            )
            w13_mxfp8 = wi._expert_atomic(
                INKLING2_W.moe_w13_weight,
                "model.llm.layers.40.mlp.experts.w13_weight",
                torch.float8_e4m3fn,
                supports_fastsafetensors_iteration=wi._expert_tensor_supports_fastsafetensors(
                    INKLING2_W.moe_w13_weight, True, torch.float8_e4m3fn
                ),
            )
            self.assertTrue(w13_nvfp4.supports_fastsafetensors_iteration)
            self.assertEqual(
                w13_mxfp8.supports_fastsafetensors_iteration, expected_auto_fast
            )


if __name__ == "__main__":
    unittest.main()
