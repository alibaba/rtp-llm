# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next model config, init config, SPMD topology config, and validation."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from rtp_llm.tpu.worker.modules.base import rope as rope_mod
from rtp_llm.tpu.worker.runtime import aot_compile, async_chain, batch_meta, spmd_mesh
from rtp_llm.tpu.worker.weights.ple_device import (
    PLE_PLACEMENT_AUTO,
    PLE_PLACEMENT_CPU,
    PLE_PLACEMENT_TPU,
    resolve_ple_placement,
)

from .weight_patterns import Qwen38WeightError

LAYER_LINEAR = "linear_attention"
LAYER_FULL = "full_attention"
NORM_EPS_DEFAULT = 1e-6
TAG_GDN_STATE = "gdn_state"
TAG_QSA_KV = "qsa_kv"
TAG_INDEXER_K = "indexer_k"
TAG_PLE_CONV = "ple_conv"

_ARCH = "Qwen4ExpForConditionalGeneration"
_MODEL_TYPE = "qwen4_exp"
_TEXT_TYPE = "qwen4_exp_text"
_SPMD_KEYS = (
    "prefill_parallel_mode", "decode_parallel_mode", "cp_size", "dp_size", "tp_size", "ep_size",
    "pp_size", "kv_pool_layout", "prefill_tp_size", "prefill_cp_size", "decode_dp_size",
    "decode_tp_size", "kv_parallel_mode",
)
_TEXT_INT_KEYS = (
    "hidden_size", "num_hidden_layers", "vocab_size", "max_position_embeddings",
    "full_attention_interval", "linear_num_key_heads", "linear_num_value_heads",
    "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
    "num_attention_heads", "num_key_value_heads", "head_dim", "indexer_n_heads",
    "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
    "hc_count", "hc_lowrank", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
    "shared_expert_intermediate_size", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size",
    "heads_per_ngram", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by",
    "split_ngram_parts", "eos_token_id", "mtp_num_hidden_layers", "bos_token_id",
)
_TEXT_STR_KEYS = ("hidden_act", "dtype", "mamba_ssm_dtype", "output_gate_type")
_TEXT_BOOL_KEYS = ("attention_bias", "mtp_use_dedicated_embeddings")


class Qwen38ConfigError(ValueError):
    pass


class SegmentExecError(ValueError):
    pass


class SpmdPrefillError(ValueError):
    pass


def _req(raw: Mapping[str, Any], key: str, types: Tuple[type, ...]) -> Any:
    if key not in raw:
        raise Qwen38ConfigError(f"config.json {key!r} missing")
    val = raw[key]
    ok = (type(val) is bool) if (bool in types) else (type(val) in types)
    if not ok:
        raise Qwen38ConfigError(f"config.json {key!r} invalid")
    return val


def _pos_int(val: Any, key: str) -> int:
    if type(val) is int and val >= 1:
        return int(val)
    raise ValueError(f"{key} must be int >= 1, got {val!r}")


@dataclass(frozen=True)
class Qwen38FlashNextConfig:
    architectures: Tuple[str, ...]
    model_type: str
    text_model_type: str
    hidden_size: int
    num_hidden_layers: int
    hidden_act: str
    rms_norm_eps: float
    vocab_size: int
    dtype: str
    max_position_embeddings: int
    tie_word_embeddings: bool
    layer_types: Tuple[str, ...]
    full_attention_interval: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    mamba_ssm_dtype: str
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attention_bias: bool
    output_gate_type: str
    rope_parameters: Dict[str, Any]
    partial_rotary_factor: float
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    hc_count: int
    hc_lowrank: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    ple_layer_ids: Tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    split_ngram_parts: int
    eos_token_id: int
    mtp_num_hidden_layers: int
    mtp_hybrid: bool
    mtp_layer_types: Tuple[str, ...]
    mtp_use_dedicated_embeddings: bool
    mtp_use_hidden_state_from_layer: Optional[int]
    bos_token_id: int
    image_token_id: int
    video_token_id: int
    vision_config: Optional[Dict[str, Any]]
    quant_method: Optional[str]
    quant_weight_block_size: Tuple[int, ...]
    quant_algo: Optional[str] = None
    quant_group_size: Optional[int] = None
    quant_with_input_scale: bool = False
    ple_dtype_override: Optional[str] = None
    extra_keys: Tuple[str, ...] = field(default=())

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Qwen38FlashNextConfig":
        text = raw.get("text_config") if type(raw) is dict else None
        quant = raw.get("quantization_config") if type(raw) is dict else None
        mtp = text.get("mtp") if type(text) is dict else None
        if type(raw) is not dict or type(text) is not dict or type(quant) is not dict or type(mtp) is not dict:
            raise Qwen38ConfigError("config.json missing nested text_config / mtp / quantization_config")
        tie = text["tie_word_embeddings"] if "tie_word_embeddings" in text else raw.get("tie_word_embeddings")
        raw_hl = mtp.get("mtp_use_hidden_state_from_layer")
        if type(tie) is not bool or (raw_hl is not None and type(raw_hl) is not int):
            raise Qwen38ConfigError("tie_word_embeddings / mtp_use_hidden_state_from_layer invalid")
        known = set(cls.__dataclass_fields__)
        block, rope = quant.get("weight_block_size"), dict(_req(text, "rope_parameters", (dict,)))
        quant_known = {"quant_method", "weight_block_size", "quant_algo", "group_size", "with_input_scale"}
        extra = sorted(
            (set(raw) - known - {"text_config", "vision_config", "quantization_config"})
            | {f"text_config.{k}" for k in set(text) - known}
            | {f"quantization_config.{k}" for k in set(quant) - quant_known}
        )
        cfg = cls(
            **{k: _req(text, k, (int,)) for k in _TEXT_INT_KEYS},
            **{k: _req(text, k, (str,)) for k in _TEXT_STR_KEYS},
            **{k: _req(text, k, (bool,)) for k in _TEXT_BOOL_KEYS},
            architectures=tuple(_req(raw, "architectures", (list,))),
            model_type=_req(raw, "model_type", (str,)),
            text_model_type=_req(text, "model_type", (str,)),
            rms_norm_eps=float(_req(text, "rms_norm_eps", (int, float))),
            tie_word_embeddings=tie,
            layer_types=tuple(_req(text, "layer_types", (list,))),
            rope_parameters=rope,
            partial_rotary_factor=float(rope["partial_rotary_factor"]),
            ple_layer_ids=tuple(_req(text, "ple_layer_ids", (list,))),
            mtp_hybrid=_req(mtp, "hybrid", (bool,)),
            mtp_layer_types=tuple(_req(mtp, "layer_types", (list,))),
            mtp_use_hidden_state_from_layer=raw_hl,
            image_token_id=_req(raw, "image_token_id", (int,)),
            video_token_id=_req(raw, "video_token_id", (int,)),
            vision_config=raw.get("vision_config") if type(raw.get("vision_config")) is dict else None,
            quant_method=str(quant.get("quant_method") or ""),
            quant_weight_block_size=tuple(block) if type(block) in (list, tuple) else (),
            quant_algo=str(quant["quant_algo"]) if quant.get("quant_algo") is not None else None,
            quant_group_size=int(quant["group_size"]) if type(quant.get("group_size")) is int else None,
            quant_with_input_scale=bool(quant.get("with_input_scale") is True),
            extra_keys=tuple(extra),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_config_json(cls, path: Any) -> "Qwen38FlashNextConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, model_dir: str) -> "Qwen38FlashNextConfig":
        return cls.from_config_json(os.path.join(model_dir, "config.json"))

    @property
    def quant_mode(self) -> str:
        if self.quant_method == "modelopt" and str(self.quant_algo or "").upper() == "NVFP4":
            return "nvfp4"
        if self.quant_method == "fp8":
            return "fp8"
        return str(self.quant_method or "")

    @property
    def is_fp8(self) -> bool:
        return self.quant_mode == "fp8"

    @property
    def is_nvfp4(self) -> bool:
        return self.quant_mode == "nvfp4"

    @property
    def ple_dtype(self) -> str:
        if self.ple_dtype_override is not None:
            return self.ple_dtype_override
        return "BF16" if self.is_nvfp4 else "F8_E4M3"

    @property
    def dense_fp8_default(self) -> bool:
        return not self.is_nvfp4

    gdn_layers = property(lambda s: tuple(i for i, t in enumerate(s.layer_types) if t == LAYER_LINEAR))
    full_attn_layers = property(lambda s: tuple(i for i, t in enumerate(s.layer_types) if t == LAYER_FULL))
    moe_layers = property(lambda s: tuple(range(s.num_hidden_layers)))
    ple_layers = property(lambda s: tuple(sorted(i - 1 for i in s.ple_layer_ids)))
    mtp_layers = property(lambda s: tuple(range(s.mtp_num_hidden_layers)))
    v_heads_per_k_head = property(lambda s: s.linear_num_value_heads // s.linear_num_key_heads)
    gdn_key_dim = property(lambda s: s.linear_num_key_heads * s.linear_key_head_dim)
    gdn_value_dim = property(lambda s: s.linear_num_value_heads * s.linear_value_head_dim)
    gdn_conv_dim = property(lambda s: 2 * s.gdn_key_dim + s.gdn_value_dim)
    gdn_gates_dim = property(lambda s: s.linear_num_value_heads)
    qsa_q_proj_size = property(lambda s: 2 * s.num_attention_heads * s.head_dim)
    qsa_kv_proj_size = property(lambda s: s.num_key_value_heads * s.head_dim)
    qsa_o_in_size = property(lambda s: s.num_attention_heads * s.head_dim)
    rotary_dim = property(lambda s: int(s.head_dim * s.partial_rotary_factor))
    indexer_block_topk = property(lambda s: s.indexer_budget // s.indexer_compress_ratio)
    indexer_qk_proj_size = property(lambda s: (s.indexer_n_heads + s.indexer_kv_heads) * s.indexer_head_dim)
    hc_dim = property(lambda s: s.hc_count * s.hidden_size)
    ple_ngram_heads = property(lambda s: (s.ngram_size - 1) * s.heads_per_ngram)
    ple_head_dim = property(lambda s: s.ple_embed_dim // s.ple_ngram_heads)
    ple_conv_dilation = property(lambda s: s.ngram_size)
    ple_conv_state_len = property(lambda s: (s.ple_conv_kernel_size - 1) * s.ple_conv_dilation)

    def state_pool_bytes(self, num_slots: int) -> int:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        rec = self.linear_num_value_heads * self.linear_key_head_dim * self.linear_value_head_dim * 4
        conv = self.gdn_conv_dim * (self.linear_conv_kernel_dim - 1) * 2
        return len(self.gdn_layers) * (rec + conv) * int(num_slots)

    def validate(self) -> None:
        validate_config(self)

    def summary(self) -> Dict[str, Any]:
        return config_summary(self)


def validate_config(cfg: Qwen38FlashNextConfig) -> None:
    rope, sec = cfg.rope_parameters, cfg.rope_parameters.get("mrope_section")
    checks = (
        (_ARCH not in cfg.architectures or cfg.model_type != _MODEL_TYPE or cfg.text_model_type != _TEXT_TYPE, "architecture/model_type mismatch"),
        (cfg.dtype != "bfloat16" or cfg.hidden_act != "silu" or cfg.mamba_ssm_dtype != "float32" or cfg.output_gate_type != "sigmoid", "dtype/act/ssm/gate invalid"),
        (len(cfg.layer_types) != cfg.num_hidden_layers or any(k != (LAYER_FULL if (i + 1) % cfg.full_attention_interval == 0 else LAYER_LINEAR) for i, k in enumerate(cfg.layer_types)), "layer_types schedule invalid"),
        (cfg.linear_num_value_heads % cfg.linear_num_key_heads != 0 or cfg.linear_conv_kernel_dim != 4, "invalid GDN head/kernel geometry"),
        (cfg.attention_bias or cfg.num_attention_heads % cfg.num_key_value_heads != 0 or cfg.indexer_kv_heads != 1 or cfg.indexer_budget < cfg.indexer_compress_ratio or cfg.indexer_budget % cfg.indexer_compress_ratio != 0, "invalid QSA/indexer geometry"),
        (cfg.partial_rotary_factor != rope.get("partial_rotary_factor") or type(sec) not in (list, tuple) or len(sec) != 3 or sum(int(s) for s in sec) != cfg.rotary_dim // 2 or rope.get("mrope_interleaved") is not True, f"invalid rope_parameters: {rope!r}"),
        (cfg.hc_count < 2 or cfg.hc_dim % cfg.hidden_size != 0 or cfg.hc_lowrank <= 0 or min(cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size) <= 0 or cfg.num_experts_per_tok > cfg.num_experts, "invalid HC/MoE geometry"),
        (len(cfg.ple_layer_ids) != 1 or not (1 <= cfg.ple_layer_ids[0] <= cfg.num_hidden_layers) or cfg.ngram_size < 2 or cfg.ple_embed_dim % cfg.ple_ngram_heads != 0 or min(cfg.heads_per_ngram, cfg.split_ngram_parts, cfg.make_ngram_vocab_size_divisible_by) <= 0 or cfg.vocab_size >= (1 << 24) or cfg.eos_token_id >= (1 << 24) or cfg.ngram_vocab_size_base >= (1 << 28), "invalid PLE geometry/u32 bound"),
        (cfg.mtp_num_hidden_layers < 0 or (cfg.mtp_num_hidden_layers > 0 and (not cfg.mtp_hybrid or tuple(cfg.mtp_layer_types) != (LAYER_FULL,) or cfg.mtp_use_dedicated_embeddings)), "invalid MTP config contract"),
    )
    for bad, msg in checks:
        if bad:
            raise Qwen38ConfigError(msg)
    try:
        resolved_rope = rope_mod.resolve_rope_params(rope, cfg.head_dim)
    except (ValueError, TypeError) as exc:
        raise Qwen38ConfigError(str(exc)) from exc
    if resolved_rope["rope_type"] == "yarn" and type(rope.get("original_max_position_embeddings")) is not int:
        raise Qwen38ConfigError(f"invalid yarn original_max_position_embeddings: {rope.get('original_max_position_embeddings')!r}")
    if cfg.quant_method == "fp8":
        if tuple(cfg.quant_weight_block_size) != (128, 128):
            raise Qwen38ConfigError(f"invalid FP8 quantization_config: {cfg.quant_method!r}/{cfg.quant_weight_block_size}")
    elif cfg.quant_method == "modelopt":
        if str(cfg.quant_algo or "").upper() != "NVFP4" or cfg.quant_group_size != 16 or not cfg.quant_with_input_scale:
            raise Qwen38ConfigError(
                f"invalid ModelOpt NVFP4 quantization_config: algo={cfg.quant_algo!r} "
                f"group_size={cfg.quant_group_size!r} with_input_scale={cfg.quant_with_input_scale!r}"
            )
    else:
        raise Qwen38ConfigError(f"unsupported quant_method: {cfg.quant_method!r}")


def config_summary(cfg: Qwen38FlashNextConfig) -> Dict[str, Any]:
    return {
        "architectures": list(cfg.architectures), "model_type": cfg.model_type,
        "hidden_size": cfg.hidden_size, "num_hidden_layers": cfg.num_hidden_layers,
        "vocab_size": cfg.vocab_size, "dtype": cfg.dtype,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "has_vision_config": cfg.vision_config is not None, "extra_keys": list(cfg.extra_keys),
        "rope": {
            "rotary_dim": cfg.rotary_dim, "partial_rotary_factor": cfg.partial_rotary_factor,
            "mrope_section": list(cfg.rope_parameters["mrope_section"]),
            "rope_type": str(cfg.rope_parameters.get("rope_type", "default")),
        },
        "qsa_geometry": {
            "num_heads": cfg.num_attention_heads, "num_kv_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim, "q_proj_size": cfg.qsa_q_proj_size,
            "kv_proj_size": cfg.qsa_kv_proj_size, "o_in_size": cfg.qsa_o_in_size,
            "rotary_dim": cfg.rotary_dim, "partial_rotary_factor": cfg.partial_rotary_factor,
            "mrope_section": list(cfg.rope_parameters["mrope_section"]),
            "rope_type": str(cfg.rope_parameters.get("rope_type", "default")),
        },
        "layer_table": {
            "gdn_layers": len(cfg.gdn_layers), "full_attn_layers": len(cfg.full_attn_layers),
            "moe_layers": len(cfg.moe_layers), "ple_layers": list(cfg.ple_layers),
            "mtp_layers": len(cfg.mtp_layers), "full_attention_interval": cfg.full_attention_interval,
        },
        "hyper_connection": {"hc_count": cfg.hc_count, "hc_lowrank": cfg.hc_lowrank, "hc_dim": cfg.hc_dim},
        "moe": {
            "num_experts": cfg.num_experts, "num_experts_per_tok": cfg.num_experts_per_tok,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
        },
        "ple": {
            "layers_0indexed": list(cfg.ple_layers), "embed_dim": cfg.ple_embed_dim,
            "ngram_size": cfg.ngram_size, "conv_state_len": cfg.ple_conv_state_len,
            "split_ngram_parts": cfg.split_ngram_parts,
        },
        "mtp": {
            "num_layers": cfg.mtp_num_hidden_layers, "hybrid": cfg.mtp_hybrid,
            "layer_types": list(cfg.mtp_layer_types),
            "use_hidden_state_from_layer": cfg.mtp_use_hidden_state_from_layer,
        },
        "quant": {
            "method": cfg.quant_method, "mode": cfg.quant_mode,
            "weight_block_size": list(cfg.quant_weight_block_size),
            "algo": cfg.quant_algo, "group_size": cfg.quant_group_size,
            "with_input_scale": cfg.quant_with_input_scale,
            "ple_dtype": cfg.ple_dtype, "dense_fp8_default": cfg.dense_fp8_default,
        },
    }


@dataclass(frozen=True)
class Qwen38InitConfig:
    decode_jit: bool
    decode_buckets: List[int]
    decode_pages_per_seq: Optional[int]
    prefill_jit: bool
    mtp_num_blocks: Optional[int]
    fp8_kv: bool
    fp8_weights: bool
    async_max_in_flight: Optional[int]
    moe_chunk: Optional[int]
    segment_jit: bool
    segment_rs: Optional[int]
    segment_rs_ep: bool
    segment_rs_alloc: bool
    segment_rs_pool: bool
    projection_merged: bool
    segment_jit_buckets: Optional[List[int]]
    ple_placement: str = PLE_PLACEMENT_CPU
    dense_fp8_weights: Optional[bool] = None
    ple_dtype: Optional[str] = None
    prefill_chunk: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_dense_fp8_weights(init_cfg: Qwen38InitConfig, cfg: Any) -> bool:
    """Resolve whether dense/shared/QSA/GDN/mHC projections quantize to FP8 on device."""
    if init_cfg.dense_fp8_weights is not None:
        return bool(init_cfg.dense_fp8_weights)
    if cfg is not None and cfg.is_nvfp4:
        return False
    return bool(init_cfg.fp8_weights)


def resolve_ple_dtype(init_cfg: Qwen38InitConfig, cfg: Any) -> str:
    """Resolve PLE table storage dtype ('F8_E4M3' or 'BF16')."""
    if init_cfg.ple_dtype is not None:
        return init_cfg.ple_dtype
    if cfg is not None:
        return str(cfg.ple_dtype)
    return "F8_E4M3"


def parse_init_config(cfg_map: Mapping[str, Any]) -> Qwen38InitConfig:
    rf = lambda k, d=False: batch_meta.resolve_flag(cfg_map, k, default=d).value
    opt_pos = lambda k: None if cfg_map.get(k) is None else _pos_int(cfg_map[k], k)
    bks = sorted({int(b) for b in (cfg_map.get("decode_buckets") or [1])})
    if not bks or any(b < 1 for b in bks):
        raise ValueError(f"decode_buckets invalid: {bks!r}")
    raw_mc, raw_rs, raw_pc = cfg_map.get("moe_chunk"), cfg_map.get("segment_rs"), cfg_map.get("prefill_chunk")
    mchunk = None if raw_mc in (None, 0, False, "", "0") else _pos_int(raw_mc, "moe_chunk")
    pchunk = None if raw_pc in (None, 0, False, "", "0") else _pos_int(raw_pc, "prefill_chunk")
    try:
        seg_rs: Optional[int] = int(str(raw_rs)) if (raw_rs is not None and str(raw_rs)) else None
    except ValueError:
        seg_rs = None
    sj_bks = None if cfg_map.get("segment_jit_buckets") is None else list(
        batch_meta.positive_buckets(cfg_map["segment_jit_buckets"], "segment_jit_buckets")
    )
    if cfg_map.get("dense_fp8_weights") is not None:
        dense_fp8: Optional[bool] = rf("dense_fp8_weights", False)
    elif cfg_map.get("use_bf16_dense") is not None:
        dense_fp8 = not rf("use_bf16_dense", False)
    else:
        dense_fp8 = None
    raw_pdt = cfg_map.get("ple_dtype")
    if raw_pdt is not None:
        ple_dt: Optional[str] = str(raw_pdt).strip().upper()
        if ple_dt not in ("F8_E4M3", "BF16"):
            raise ValueError(f"unsupported ple_dtype={raw_pdt!r}; expected 'F8_E4M3' or 'BF16'")
    else:
        ple_dt = None
    return Qwen38InitConfig(
        rf("decode_jit"), bks, opt_pos("decode_pages_per_seq"), rf("prefill_jit"),
        opt_pos("mtp_num_blocks"), rf("fp8_kv"), rf("fp8_weights", True),
        opt_pos("async_max_in_flight"), mchunk, rf("segment_jit", True),
        (seg_rs if seg_rs is not None and seg_rs >= 2 else None), rf("segment_rs_ep", True),
        rf("segment_rs_alloc"), rf("segment_rs_pool"), rf("projection_merged", True),
        sj_bks, resolve_ple_placement(cfg_map), dense_fp8, ple_dt, pchunk,
    )


@dataclass(frozen=True)
class Qwen38SpmdConfig:
    explicit_spmd: bool
    prefill_mode: str
    decode_mode: str
    prefill_cp_size: int
    prefill_tp_size: int
    prefill_ep_size: int
    decode_dp_size: int
    decode_tp_size: int
    decode_ep_size: int
    kv_pool_layout: str
    legacy_source: str
    stage_devices_count: Optional[int]
    aot_dispatch: bool
    enable_cuda_graph: bool
    async_token_subst: bool
    precompile_workers: int
    prefill_token_buckets: Tuple[int, ...]
    dp_decode_rs: Optional[int]
    dp_decode_ep: bool
    mtp_dp_ep: bool
    pd_role: str = ""
    mode_cfg: Any = None

    is_pd_decode = property(lambda s: s.pd_role == "decode")
    is_pd_prefill = property(lambda s: s.pd_role == "prefill")
    spmd_prefill_active = property(lambda s: s.prefill_mode in ("tp", "tp_ep", "cp", "cp_ep", "cp_tp", "cp_tp_ep") or s.prefill_cp_size > 1 or s.prefill_tp_size > 1)
    is_cp_ep_prefill = property(lambda s: s.prefill_cp_size > 1)
    is_tp_ep_prefill = property(lambda s: s.prefill_cp_size == 1 and s.prefill_tp_size > 1)

    def parallel_summary(self) -> Dict[str, Any]:
        return {
            "prefill_parallel_mode": self.prefill_mode, "decode_parallel_mode": self.decode_mode,
            "cp_size": self.prefill_cp_size, "dp_size": self.decode_dp_size,
            "tp_size": max(self.prefill_tp_size, self.decode_tp_size),
            "prefill_tp_size": self.prefill_tp_size, "decode_tp_size": self.decode_tp_size,
            "ep_size": max(self.prefill_ep_size, self.decode_ep_size),
            "prefill_ep_size": self.prefill_ep_size, "decode_ep_size": self.decode_ep_size,
            "kv_pool_layout": self.kv_pool_layout, "legacy_source": self.legacy_source,
            "dp_decode_rs": self.dp_decode_rs, "spmd_prefill": self.spmd_prefill_active,
            "aot_dispatch": self.aot_dispatch, "enable_cuda_graph": self.enable_cuda_graph,
            "async_token_subst": self.async_token_subst,
            "precompile_workers": self.precompile_workers, "mtp_dp_ep": self.mtp_dp_ep,
        }


def parse_spmd_config(
    cfg_map: Optional[Mapping[str, Any]], *,
    segment_rs: Optional[int] = None, segment_rs_ep: bool = True, visible_devices: Optional[int] = None,
) -> Qwen38SpmdConfig:
    raw = dict(cfg_map or {})
    if visible_devices is None and raw.get("device_indices") is not None:
        max_idx = max([int(v) for v in raw["device_indices"] if type(v) is int], default=0)
        visible_devices = len(spmd_mesh.select_worker_devices(list(range(max_idx + 1)), raw))
    if (
        visible_devices is not None and int(visible_devices) >= 8 and raw.get("device_indices") is None
        and raw.get("tp_size") is None and raw.get("stage_device_count") is None
        and raw.get("pp_size") in (None, 1) and raw.get("cp_size") == 4 and raw.get("dp_size") == 4
    ):
        raw["cp_size"] = raw["dp_size"] = 8
        raw["ep_size"] = 8 if raw.get("ep_size") in (None, 4) else raw.get("ep_size")
        segment_rs = 8 if segment_rs == 4 else segment_rs
    explicit = any(raw.get(k) is not None for k in _SPMD_KEYS)
    if explicit:
        mc = spmd_mesh.resolve_parallel_mode(raw, is_moe=True, supports_pp=False, visible_devices=visible_devices)
        vals = (
            mc.prefill_mode, mc.decode_mode, int(mc.prefill_cp_size), int(mc.prefill_tp_size),
            int(mc.prefill_ep_size), int(mc.decode_dp_size), int(mc.decode_tp_size), int(mc.decode_ep_size),
            str(mc.kv_layout), str(mc.legacy_source), mc.stage_devices_count,
        )
    else:
        mc = None
        n_rs = int(segment_rs) if segment_rs is not None and int(segment_rs) >= 2 else None
        pf_m = "rotate" if (visible_devices is not None and int(visible_devices) > 1) else "single"
        vals = (
            pf_m, ("dp_ep" if (n_rs and segment_rs_ep) else "dp") if n_rs else "single",
            1, 1, 1, n_rs or 1, 1, n_rs if (n_rs and segment_rs_ep) else 1,
            "page_sharded" if n_rs else ("rotate" if pf_m == "rotate" else "single"), "single", visible_devices,
        )
    enable_cg = batch_meta.resolve_flag(raw, "enable_cuda_graph", default=False).value
    raw_role = raw.get("pd_role")
    if segment_rs is not None and int(segment_rs) >= 2:
        dp_rs, dp_ep = int(segment_rs), bool(segment_rs_ep)
    elif vals[5] >= 2 and vals[6] == 1:
        dp_rs, dp_ep = vals[5], ("ep" in vals[1]) or (vals[7] >= 2)
    else:
        dp_rs, dp_ep = None, False
    return Qwen38SpmdConfig(
        explicit, *vals,
        bool(aot_compile.aot_dispatch_enabled(raw).value) or bool(enable_cg), bool(enable_cg),
        bool(async_chain.async_token_subst_enabled(raw).value), int(aot_compile.precompile_workers_from(raw)),
        batch_meta.positive_buckets(raw.get("prefill_token_buckets"), "prefill_token_buckets"),
        dp_rs, dp_ep, bool(batch_meta.resolve_flag(raw, "mtp_dp_ep", default=(dp_rs is not None)).value),
        raw_role.strip().lower() if type(raw_role) is str else "", mc,
    )


def runner_parallel_extras(runner: Any, out: Dict[str, Any]) -> None:
    spmd = runner._spmd_cfg
    if spmd is None or not (
        spmd.explicit_spmd
        or (runner.features is not None and runner.features.segment_rs is not None)
        or spmd.aot_dispatch
        or spmd.enable_cuda_graph
    ):
        return
    s = spmd.parallel_summary()
    out.update({
        "parallel": s,
        **{k: int(s[k]) for k in ("tp_size", "cp_size", "dp_size", "ep_size")},
        **({"aot_dispatch": True} if spmd.aot_dispatch else {}),
        **({"enable_cuda_graph": True} if spmd.enable_cuda_graph else {}),
    })
    if runner._decode_rs is not None and runner._decode_rs.whole_stats() is not None:
        out["segment_rs_whole"] = runner._decode_rs.whole_stats()


def resolve_truncated_source_config(
    model_dir: str, cfg: Qwen38FlashNextConfig, init_cfg_map: Optional[Mapping[str, Any]],
) -> Optional[Qwen38FlashNextConfig]:
    hack = init_cfg_map.get("hack_layer_num") if init_cfg_map is not None else None
    if hack is None:
        return None
    src = Qwen38FlashNextConfig.from_checkpoint(str(model_dir))
    if type(hack) is not int or hack != cfg.num_hidden_layers or not (1 <= hack <= src.num_hidden_layers):
        raise Qwen38WeightError(f"hack_layer_num={hack!r} invalid")
    return src if hack < src.num_hidden_layers else None


__all__ = [
    "LAYER_FULL", "LAYER_LINEAR", "NORM_EPS_DEFAULT", "PLE_PLACEMENT_AUTO", "PLE_PLACEMENT_CPU",
    "PLE_PLACEMENT_TPU", "Qwen38ConfigError", "Qwen38FlashNextConfig", "Qwen38InitConfig",
    "Qwen38SpmdConfig", "SegmentExecError", "SpmdPrefillError", "TAG_GDN_STATE", "TAG_INDEXER_K",
    "TAG_PLE_CONV", "TAG_QSA_KV", "_pos_int", "config_summary", "parse_init_config",
    "parse_spmd_config", "resolve_dense_fp8_weights", "resolve_ple_dtype", "resolve_ple_placement",
    "resolve_truncated_source_config", "runner_parallel_extras", "validate_config",
]
