# -*- coding: utf-8 -*-
"""Unified synthetic checkpoint, fixture, EP-GMM, and fake-JAX helpers for Qwen3.5 & Qwen3.8 tests."""
from __future__ import annotations

from pathlib import Path
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from rtp_llm.tpu.protocol import INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_MODE, INPUT_SEQ_LENS, INPUT_TOKEN_IDS
from rtp_llm.tpu.tests.worker._fake_jax import FakeDevice, FakeJax, FakeQ38Array, install_fake_jax
from rtp_llm.tpu.tests.worker._test_helpers import cfg_as_json, quant_fp8_block128, require_jax, write_ckpt_shards, write_st
from rtp_llm.tpu.worker.models import qwen35 as q35_mod, qwen38 as q38_mod
from rtp_llm.tpu.worker.modules.base.ple import compute_ple_buffers
from rtp_llm.tpu.worker.quant.fp8 import E4M3_MAX, decode_e4m3, dequant_blockwise_fp8, encode_e4m3, quantize_blockwise_fp8
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16

NVFP4_QCFG: Dict[str, Any] = {
    "quant_method": "modelopt",
    "quant_algo": "NVFP4",
    "group_size": 16,
    "with_input_scale": True,
    "exclude_modules": ["lm_head"],
}
YARN_1M_RP: Dict[str, Any] = {
    "rope_type": "yarn",
    "rope_theta": 10000000.0,
    "partial_rotary_factor": 0.5,
    "mrope_interleaved": True,
    "mrope_section": [2, 1, 1],
    "factor": 4.0,
    "original_max_position_embeddings": 262144,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 0.0,
}

_BASE_TEXT: Dict[str, Any] = {
    "hidden_act": "silu", "rms_norm_eps": 1e-6, "dtype": "bfloat16", "attention_bias": False, "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32", "full_attention_interval": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2, "tie_word_embeddings": False, "hidden_size": 64, "num_hidden_layers": 8, "vocab_size": 128,
    "max_position_embeddings": 512, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "num_experts": 8, "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
}
_Q35_TEXT: Dict[str, Any] = {**_BASE_TEXT, "model_type": "qwen3_5_moe_text", "attn_output_gate": True, "mlp_only_layers": [], "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [1, 1, 0]}, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 16}
_Q38_TEXT: Dict[str, Any] = {
    **_BASE_TEXT, "model_type": "qwen4_exp_text", "bos_token_id": 1, "eos_token_id": 3, "output_gate_type": "sigmoid", "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.5, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8, "indexer_budget": 8, "indexer_compress_ratio": 2, "hc_count": 4, "hc_lowrank": 16, "num_experts_per_tok": 3, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 32,
    "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 100, "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4,
    "mtp": {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1, "mtp_use_hidden_state_from_layer": None, "rope_theta": 1e7},
}
_Q35_KEYS, _Q38_KEYS = (*_Q35_TEXT.keys(), "intermediate_size"), tuple(k for k in _Q38_TEXT if k != "mtp") + ("partial_rotary_factor",)
_F32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")
_FP8_2D_SUFFIXES = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", ".in_proj_qkv.weight", ".in_proj_z.weight", ".out_proj.weight", ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")
Q38_POOLS = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}}
q35_pools = lambda mtp=0, *, num_blocks=16, page_size=8, slots=8: {"gdn_state": {"slots": slots}, "full_attn_kv": {"num_blocks": num_blocks, "page_size": page_size}, **({"draft_kv": {"num_blocks": mtp}} if mtp > 0 else {})}
q35_req = lambda toks, sl, cu, bt, mode, **kw: {INPUT_TOKEN_IDS: toks, INPUT_SEQ_LENS: sl, INPUT_CU_SEQLENS: cu, INPUT_BLOCK_TABLES: bt, INPUT_MODE: mode, **kw}
q38_runner_cfg = lambda mp, *, pools=None, **extra: {"model_path": str(mp), "pools": dict(Q38_POOLS if pools is None else pools), **extra}

def _fill_gdn(t: Dict[str, np.ndarray], rng: np.random.Generator, prefix: str, cfg: Any) -> None:
    nrm, g = (lambda s, sc=0.05: (rng.standard_normal(s) * sc).astype(np.float32)), f"{prefix}.linear_attn"
    for k, sh in (("in_proj_qkv", (cfg.gdn_conv_dim, cfg.hidden_size)), ("in_proj_z", (cfg.gdn_value_dim, cfg.hidden_size)), ("in_proj_a", (cfg.gdn_gates_dim, cfg.hidden_size)), ("in_proj_b", (cfg.gdn_gates_dim, cfg.hidden_size)), ("out_proj", (cfg.hidden_size, cfg.gdn_value_dim)), ("conv1d", (cfg.gdn_conv_dim, 1, cfg.linear_conv_kernel_dim))):
        t[f"{g}.{k}.weight"] = nrm(sh)
    t[f"{g}.A_log"], t[f"{g}.dt_bias"], t[f"{g}.norm.weight"] = rng.uniform(0.01, 2.0, (cfg.gdn_gates_dim,)).astype(np.float32), nrm((cfg.gdn_gates_dim,), 0.1), (1.0 + rng.standard_normal((cfg.linear_value_head_dim,)) * 0.02).astype(np.float32)

def _fill_moe(t: Dict[str, np.ndarray], rng: np.random.Generator, prefix: str, cfg: Any, *, per_expert: bool = False, fp8_roundtrip: bool = False) -> None:
    nrm, inter, hid, sh_i = (lambda s, sc=0.05: (rng.standard_normal(s) * sc).astype(np.float32)), cfg.moe_intermediate_size, cfg.hidden_size, cfg.shared_expert_intermediate_size
    t[f"{prefix}.gate.weight"], t[f"{prefix}.shared_expert_gate.weight"] = nrm((cfg.num_experts, hid), 0.2), nrm((1, hid), 0.2)
    if per_expert:
        for e in range(cfg.num_experts):
            for nm, sh in (("gate_proj", (inter, hid)), ("up_proj", (inter, hid)), ("down_proj", (hid, inter))):
                w = nrm(sh, 0.08)
                t[f"{prefix}.experts.{e}.{nm}.weight"] = dequant_blockwise_fp8(*quantize_blockwise_fp8(w)) if fp8_roundtrip else w
    else:
        t[f"{prefix}.experts.gate_up_proj"], t[f"{prefix}.experts.down_proj"] = nrm((cfg.num_experts, 2 * inter, hid), 0.08), nrm((cfg.num_experts, hid, inter), 0.08)
    for nm, sh in (("gate_proj", (sh_i, hid)), ("up_proj", (sh_i, hid)), ("down_proj", (hid, sh_i))):
        t[f"{prefix}.shared_expert.{nm}.weight"] = nrm(sh)

def _fill_attn(t: Dict[str, np.ndarray], rng: np.random.Generator, prefix: str, hid: int, q_sz: int, kv_sz: int, o_in: int, hd: int, norm_base: float, *, idx_qk: int = 0, idx_hd: int = 0) -> None:
    nrm, norm = (lambda s: (rng.standard_normal(s) * 0.05).astype(np.float32)), (lambda d: (norm_base + rng.standard_normal((d,)) * 0.02).astype(np.float32))
    a = f"{prefix}.self_attn"
    for k, sh in (("q_proj", (q_sz, hid)), ("k_proj", (kv_sz, hid)), ("v_proj", (kv_sz, hid)), ("o_proj", (hid, o_in)), *((("indexer.index_qk_proj", (idx_qk, hid)),) if idx_qk else ())):
        t[f"{a}.{k}.weight"] = nrm(sh)
    t[f"{a}.q_norm.weight"], t[f"{a}.k_norm.weight"] = norm(hd), norm(hd)
    if idx_qk:
        t[f"{a}.indexer.q_layernorm.weight"], t[f"{a}.indexer.k_layernorm.weight"] = norm(idx_hd), norm(idx_hd)

def _build_cfg(base_text: Dict[str, Any], raw_base: Dict[str, Any], cls: Any, overrides: Dict[str, Any]) -> Any:
    text = {**base_text, **overrides.pop("_text", {})}
    raw = {**raw_base, "text_config": text}
    for k, v in overrides.items():
        (text if k in text else raw)[k] = v
    return cls.from_dict(raw)

q35_config = lambda **ov: _build_cfg(_Q35_TEXT, {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "tie_word_embeddings": False}, q35_mod.Qwen35Config, ov)
_q35_cfg_json = lambda cfg, extra=None: {
    "architectures": list(cfg.architectures),
    "model_type": cfg.model_type,
    "text_config": cfg_as_json(
        cfg,
        _Q35_KEYS,
        renames={"model_type": "text_model_type"},
        extra={"rope_parameters": dict(cfg.rope_parameters)},
    ),
    "tie_word_embeddings": cfg.tie_word_embeddings,
    **(extra or {}),
}

def q35_tensors(cfg: q35_mod.Qwen35Config, seed: int = 20261031) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    nrm, scl = lambda s, sc=0.05: (rng.standard_normal(s) * sc).astype(np.float32), lambda s: (1.0 + rng.standard_normal(s) * 0.02).astype(np.float32)
    t: Dict[str, np.ndarray] = {"model.language_model.embed_tokens.weight": nrm((cfg.vocab_size, cfg.hidden_size)), "lm_head.weight": nrm((cfg.vocab_size, cfg.hidden_size)), "model.language_model.norm.weight": scl((cfg.hidden_size,))}
    put_full = lambda p: _fill_attn(t, rng, p, cfg.hidden_size, cfg.full_attn_q_proj_size, cfg.full_attn_kv_proj_size, cfg.full_attn_o_in_size, cfg.head_dim, 1.0)
    for i in range(cfg.num_hidden_layers):
        p = f"model.language_model.layers.{i}"
        t[f"{p}.input_layernorm.weight"], t[f"{p}.post_attention_layernorm.weight"] = scl((cfg.hidden_size,)), scl((cfg.hidden_size,))
        _fill_gdn(t, rng, p, cfg) if cfg.layer_types[i] == q35_mod.LAYER_LINEAR else put_full(p)
        _fill_moe(t, rng, f"{p}.mlp", cfg)
    if cfg.mtp_num_hidden_layers > 0:
        t["mtp.fc.weight"] = nrm(cfg.mtp_fc_size)
        for nm in ("mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight"):
            t[nm] = scl((cfg.hidden_size,))
        put_full("mtp.layers.0")
        _fill_moe(t, rng, "mtp.layers.0.mlp", cfg, per_expert=True)
    return t

def write_q35_ckpt(out_dir: str, cfg: Optional[q35_mod.Qwen35Config] = None, seed: int = 20261031, shards: int = 2) -> str:
    cfg = cfg or q35_config()
    raw = {k: (("F32", np.asarray(v, np.float32)) if k.endswith(_F32_SUFFIXES) else ("BF16", f32_to_bf16_u16(v))) for k, v in q35_tensors(cfg, seed).items()}
    write_ckpt_shards(out_dir, _q35_cfg_json(cfg), raw, shards=shards, write_index=shards > 1)
    return out_dir

def write_q35_fp8_ckpt(out_dir: Path | str, *, num_layers: int = 2, num_experts: int = 4, with_mtp: bool = True, seed: int = 2026) -> Tuple[str, q35_mod.Qwen35Config]:
    out, qcfg = str(out_dir), {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}
    cfg = q35_config(quantization_config=qcfg, _text={"layer_types": ["linear_attention", "full_attention"] * (num_layers // 2), "full_attention_interval": 2, "hidden_size": 128, "num_hidden_layers": num_layers, "vocab_size": 128, "max_position_embeddings": 256, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [4, 4, 8]}, "num_experts": num_experts, "num_experts_per_tok": 2, "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128, "mtp_num_hidden_layers": 1 if with_mtp else 0})
    raw: Dict[str, Tuple[str, np.ndarray]] = {}
    for k, v in q35_tensors(cfg, seed=seed).items():
        if v.ndim == 3 and "experts" in k:
            for e in range(v.shape[0]):
                for pn, mat in ((("gate_proj", v[e, : cfg.moe_intermediate_size, :]), ("up_proj", v[e, cfg.moe_intermediate_size :, :])) if k.endswith("gate_up_proj") else (("down_proj", v[e]),)):
                    u8, su = quant_fp8_block128(mat)
                    pk = k.replace("experts.gate_up_proj" if k.endswith("gate_up_proj") else "experts.down_proj", f"experts.{e}.{pn}.weight")
                    raw[pk], raw[pk + "_scale_inv"] = ("F8_E4M3", u8), ("BF16", su)
        elif v.ndim == 2 and any(k.endswith(s) for s in _FP8_2D_SUFFIXES):
            u8, su = quant_fp8_block128(v)
            raw[k], raw[k + "_scale_inv"] = ("F8_E4M3", u8), ("BF16", su)
        else:
            raw[k] = ("F32", np.asarray(v, np.float32)) if k.endswith(_F32_SUFFIXES) else ("BF16", f32_to_bf16_u16(v))
    write_ckpt_shards(out, _q35_cfg_json(cfg, {"quantization_config": qcfg}), raw, shards=1, write_index=False)
    return out, cfg

q38_config = lambda **ov: _build_cfg(_Q38_TEXT, {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "tie_word_embeddings": False, "image_token_id": 126, "video_token_id": 127, "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_per_tensor": False, "act_per_tensor": False, "weight_block_size": [128, 128], "modules_to_not_convert": ["lm_head"], "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}}, q38_mod.Qwen38FlashNextConfig, ov)

def q38_config_json(cfg: q38_mod.Qwen38FlashNextConfig) -> Dict[str, Any]:
    text = {**cfg_as_json(cfg, _Q38_KEYS, renames={"model_type": "text_model_type"}), "mtp": {"hybrid": cfg.mtp_hybrid, "layer_types": list(cfg.mtp_layer_types), "num_hidden_layers": cfg.mtp_num_hidden_layers, "mtp_use_hidden_state_from_layer": cfg.mtp_use_hidden_state_from_layer}}
    return {"architectures": list(cfg.architectures), "model_type": cfg.model_type, "image_token_id": cfg.image_token_id, "video_token_id": cfg.video_token_id, "tie_word_embeddings": cfg.tie_word_embeddings, "quantization_config": {"quant_method": cfg.quant_method, "weight_block_size": list(cfg.quant_weight_block_size)}, "text_config": text}

def q38_tensors(cfg: q38_mod.Qwen38FlashNextConfig, seed: int = 20261028) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    nrm, gem = lambda s, sc=0.05: (rng.standard_normal(s) * sc).astype(np.float32), lambda s: (rng.standard_normal(s) * 0.02).astype(np.float32)
    t: Dict[str, np.ndarray] = {"lm_head.weight": nrm((cfg.vocab_size, cfg.hidden_size)), "model.language_model.embed_tokens.weight": nrm((cfg.vocab_size, cfg.hidden_size)), "model.language_model.hyper_connection_mixer.hc_norm.weight": gem((cfg.hc_dim,)), "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": nrm((cfg.hc_lowrank, cfg.hc_dim)), "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": nrm((cfg.hc_dim, cfg.hc_lowrank))}
    put_hc = lambda pf: t.update({f"{pf}.hc_norm.weight": gem((cfg.hc_dim,)), f"{pf}.input_mix_weight_down.weight": nrm((cfg.hc_lowrank, cfg.hc_dim)), f"{pf}.input_mix_weight_up.weight": nrm((cfg.hc_dim, cfg.hc_lowrank)), f"{pf}.block_inject_weight.weight": nrm((cfg.hc_count, cfg.hc_dim))})
    put_qsa = lambda p: _fill_attn(t, rng, p, cfg.hidden_size, cfg.qsa_q_proj_size, cfg.qsa_kv_proj_size, cfg.qsa_o_in_size, cfg.head_dim, 0.0, idx_qk=cfg.indexer_qk_proj_size, idx_hd=cfg.indexer_head_dim)
    for i in range(cfg.num_hidden_layers):
        p = f"model.language_model.layers.{i}"
        put_hc(f"{p}.attn_hyper_connection")
        put_hc(f"{p}.mlp_hyper_connection")
        _fill_moe(t, rng, f"{p}.mlp", cfg, per_expert=True, fp8_roundtrip=True)
        _fill_gdn(t, rng, p, cfg) if cfg.layer_types[i] == q38_mod.LAYER_LINEAR else put_qsa(p)
        if i in cfg.ple_layers:
            g, (mults, mods, offs, padded) = f"{p}.ple", compute_ple_buffers(cfg.ngram_size, cfg.heads_per_ngram, cfg.ngram_vocab_size_base, cfg.make_ngram_vocab_size_divisible_by, cfg.vocab_size, 0)
            t[f"{g}.key_proj.weight"], t[f"{g}.value_proj.weight"], t[f"{g}.conv1d.weight"] = nrm((cfg.hc_dim, cfg.ple_embed_dim)), nrm((cfg.hidden_size, cfg.ple_embed_dim)), nrm((cfg.hc_dim, 1, cfg.ple_conv_kernel_size), 0.08)
            for nm in ("norm_key", "norm_query", "norm_conv"):
                t[f"{g}.{nm}.weight"] = gem((cfg.hc_dim,))
            t[f"{g}.ple_embedding.layer_multipliers"], t[f"{g}.ple_embedding.ngram_heads_offsets"], t[f"{g}.ple_embedding.ngram_heads_vocab_sizes"] = np.array(mults, np.int64), np.array(offs, np.int64), np.array(mods, np.int64)
            tbl = nrm((padded, cfg.ple_head_dim), 0.08)
            sc = np.float32(max(float(np.abs(tbl).max()), 1e-12) / E4M3_MAX)
            deq, rows_per = (decode_e4m3(encode_e4m3(tbl / sc)) * sc).astype(np.float32), padded // cfg.split_ngram_parts
            for s in range(cfg.split_ngram_parts):
                t[f"{g}.ple_embedding.ngram_embedding.shard_{s}.weight"] = deq[s * rows_per : (padded if s == cfg.split_ngram_parts - 1 else (s + 1) * rows_per)]
            t[f"{g}.ple_embedding.ngram_embedding.weight_scale"] = np.array([sc], np.float32)
    t["mtp.fc_embedding.weight"], t["mtp.fc_hidden.weight"], t["mtp.pre_fc_norm_embedding.weight"], t["mtp.pre_fc_norm_hidden.weight"] = nrm((cfg.hidden_size, cfg.hidden_size)), nrm((cfg.hidden_size, cfg.hidden_size)), gem((cfg.hidden_size,)), gem((cfg.hc_dim,))
    t["mtp.hyper_connection_mixer.hc_norm.weight"], t["mtp.hyper_connection_mixer.input_mix_weight_down.weight"], t["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = gem((cfg.hc_dim,)), nrm((cfg.hc_lowrank, cfg.hc_dim)), nrm((cfg.hc_dim, cfg.hc_lowrank))
    put_hc("mtp.layers.0.attn_hyper_connection")
    put_hc("mtp.layers.0.mlp_hyper_connection")
    _fill_moe(t, rng, "mtp.layers.0.mlp", cfg, per_expert=True, fp8_roundtrip=True)
    put_qsa("mtp.layers.0")
    return t

def write_q38_ckpt(out_dir: str, cfg: Optional[q38_mod.Qwen38FlashNextConfig] = None, seed: int = 20261028, shards: int = 2) -> str:
    cfg = cfg or q38_config()
    raw, ple_prefix, ple_scale, ple_shards = {}, None, None, {}
    for name, value in q38_tensors(cfg, seed).items():
        if ".experts." in name and name.endswith(".weight"):
            q, si = quantize_blockwise_fp8(value)
            raw[name], raw[name.replace(".weight", ".weight_scale_inv")] = ("F8_E4M3", q), ("BF16", f32_to_bf16_u16(si))
        elif ".ngram_embedding.shard_" in name:
            ple_prefix, ple_shards[int(name.rsplit(".shard_", 1)[1].split(".", 1)[0])] = name.rsplit(".shard_", 1)[0], np.asarray(value, np.float32)
        elif name.endswith(".ngram_embedding.weight_scale"):
            ple_scale = np.float32(np.asarray(value).reshape(-1)[0])
        elif name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            raw[name] = ("I64", np.asarray(value, np.int64))
        else:
            raw[name] = ("BF16", f32_to_bf16_u16(value))
    if ple_prefix is not None and ple_scale is not None:
        for s, val in sorted(ple_shards.items()):
            raw[f"{ple_prefix}.shard_{s}.weight"] = ("F8_E4M3", encode_e4m3(val / ple_scale))
        raw[f"{ple_prefix}.weight_scale"] = ("BF16", f32_to_bf16_u16(np.array([ple_scale], np.float32)))
    write_ckpt_shards(out_dir, q38_config_json(cfg), raw, shards=shards, pattern="model-{idx:05d}-of-{total:05d}.safetensors", write_index=False)
    return out_dir

def q38_batch(ids, pos, sl, ql, cu, tb, mode: str = "prefill") -> Any:
    from rtp_llm.tpu.worker.models.qwen38.batch_types import SegmentBatch

    return SegmentBatch(
        tuple(int(x) for x in ids),
        tuple(int(x) for x in pos),
        tuple(int(x) for x in sl),
        tuple(int(x) for x in ql),
        tuple(int(x) for x in cu),
        tuple(tuple(int(p) for p in r) for r in tb),
        mode,
    )


class PleHist:
    def __init__(self, keep: int) -> None:
        self._ple_history: Dict[int, List[int]] = {}
        self._keep = keep

    def prefix(self, sl: int, fresh: bool) -> Any:
        if fresh or not (h := self._ple_history.get(int(sl))):
            return None
        return np.asarray(h[-self._keep :], np.int64)

    def advance(self, batch: Any, slots: Any) -> None:
        for s in range(len(batch.seq_lens)):
            lo, hi, sl = int(batch.cu_q[s]), int(batch.cu_q[s + 1]), int(slots[s])
            if int(batch.seq_lens[s]) == 0:
                self._ple_history[sl] = []
            h = self._ple_history.setdefault(sl, [])
            h.extend(int(t) for t in batch.token_ids[max(lo, hi - self._keep) : hi])
            del h[:-self._keep]


def make_q38_stack(
    ckpt: str,
    n: int = 1,
    *,
    cfg: Optional[q38_mod.Qwen38FlashNextConfig] = None,
    ep: bool = False,
    alloc: bool = False,
    buckets: Optional[Sequence[int]] = None,
    pages: int = 64,
    pt: int = 16,
    slots: int = 8,
    need_rs: bool = True,
):
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg
    from rtp_llm.tpu.worker.models.qwen38 import decode_rs, pools_store, prefill_spmd, weights_pools

    jax, jnp, all_devs = require_jax(n)
    use_cfg = cfg or q38_config()
    devs = all_devs[:n]
    dw = weights_pools.load_qwen38_device_weights(ckpt, use_cfg, devices=devs, ple_placement="cpu", verify=False)
    sw = weights_pools.DeviceLeafSegmentWeights(dw, use_cfg, projection_merged=True)
    hist = PleHist(use_cfg.ngram_size - 1)
    store = pools_store.Qwen38PoolStore(
        use_cfg,
        jnp,
        state_slots=slots,
        ple_slots=slots,
        kv_num_blocks=pages,
        page_tokens=pt,
        arrays=None,
        put=jax.device_put,
        device_of=sw.device_of,
    )
    pf = prefill_spmd.Qwen38SpmdPrefill(
        use_cfg,
        sw,
        store,
        qcfg.parse_spmd_config({}, visible_devices=1),
        devices=devs[:1],
        gmm_fn=ep_jax_gmm,
    )
    rs = (
        decode_rs.Qwen38RegimeSDecode(
            use_cfg,
            store,
            sw,
            hist.prefix,
            n=n,
            kv_num_blocks=pages,
            page_tokens=pt,
            state_slots=slots,
            ple_slots=slots,
            gmm_fn=ep_jax_gmm,
            ep=ep,
            alloc=alloc,
            buckets=(list(buckets) if buckets is not None else None),
            devices=devs,
            ple_history=hist._ple_history,
        )
        if need_rs
        else None
    )
    return use_cfg, dw, sw, store, pf, rs, hist


def ep_jax_gmm(h, w13, w2, s13, s2, weights, ids, *, topk=3, activation="silu", experts_start=0):
    import jax.numpy as jnp

    del topk, activation
    e_l, inter, w13_f, w2_f = int(w13.shape[0]), int(w13.shape[2]) // 2, w13.astype(jnp.float32), w2.astype(jnp.float32)
    if s13 is not None:
        w13_f = w13_f * jnp.repeat(s13[:, :, 0, :], 128, axis=1)[:, : w13.shape[1], :]
    if s2 is not None:
        w2_f = w2_f * jnp.repeat(s2[:, :, 0, :], 128, axis=1)[:, : w2.shape[1], :]
    loc, valid = ids - experts_start, (ids >= 0) & (ids - experts_start >= 0) & (ids - experts_start < e_l)
    gu = jnp.einsum("th,tkhn->tkn", h.astype(jnp.float32), w13_f[jnp.where(valid, loc, 0)])
    act = gu[..., :inter] / (1.0 + jnp.exp(-gu[..., :inter])) * gu[..., inter:]
    return jnp.sum(jnp.einsum("tki,tkih->tkh", act, w2_f[jnp.where(valid, loc, 0)]) * jnp.where(valid, weights.astype(jnp.float32), 0.0)[..., None], axis=1)


def q38_nvfp4_config(**overrides: Any) -> q38_mod.Qwen38FlashNextConfig:
    """Build a compact synthetic Qwen3.8 ModelOpt NVFP4 g16 config."""
    text_ov = {
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        **overrides.pop("_text", {}),
    }
    qcfg = overrides.pop("quantization_config", dict(NVFP4_QCFG))
    return q38_config(_text=text_ov, quantization_config=qcfg, **overrides)


def q38_raw_tensors(cfg: q38_mod.Qwen38FlashNextConfig, seed: int = 20261028) -> Dict[str, Tuple[np.ndarray, str]]:
    """Build FP8-packed raw safetensors map ``name -> (ndarray, dtype_tag)``."""
    raw: Dict[str, Tuple[np.ndarray, str]] = {}
    ple_prefix: Optional[str] = None
    ple_scale: Optional[np.float32] = None
    ple_shards: Dict[int, np.ndarray] = {}
    for name, value in q38_tensors(cfg, seed).items():
        if ".experts." in name and name.endswith(".weight"):
            q, si = quantize_blockwise_fp8(value)
            raw[name] = (q, "F8_E4M3")
            raw[name.replace(".weight", ".weight_scale_inv")] = (f32_to_bf16_u16(si), "BF16")
        elif ".ngram_embedding.shard_" in name:
            ple_prefix = name.rsplit(".shard_", 1)[0]
            ple_shards[int(name.rsplit(".shard_", 1)[1].split(".", 1)[0])] = np.asarray(value, np.float32)
        elif name.endswith(".ngram_embedding.weight_scale"):
            ple_scale = np.float32(np.asarray(value).reshape(-1)[0])
        elif name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            raw[name] = (np.asarray(value, np.int64), "I64")
        else:
            raw[name] = (f32_to_bf16_u16(value), "BF16")
    if ple_prefix is not None and ple_scale is not None:
        for s, val in sorted(ple_shards.items()):
            raw[f"{ple_prefix}.shard_{s}.weight"] = (encode_e4m3(val / ple_scale), "F8_E4M3")
        raw[f"{ple_prefix}.weight_scale"] = (f32_to_bf16_u16(np.array([ple_scale], np.float32)), "BF16")
    return raw


def write_q38_raw_safetensors(
    out_dir: str,
    raw: Dict[str, Tuple[np.ndarray, str]],
    *,
    write_index: bool = False,
    standalone_input_scales: bool = False,
    include_standalone_in_index: bool = False,
    cfg: Optional[q38_mod.Qwen38FlashNextConfig] = None,
    quantization_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Write minimal valid safetensors shards with optional index.json, input_scales.safetensors, and config.json."""
    os.makedirs(out_dir, exist_ok=True)
    main_items: Dict[str, Tuple[str, np.ndarray]] = {}
    in_scale_items: Dict[str, Tuple[str, np.ndarray]] = {}
    for k, (arr, dt) in sorted(raw.items()):
        if standalone_input_scales and k.endswith(".input_scale"):
            in_scale_items[k] = (dt, arr)
        else:
            main_items[k] = (dt, arr)

    weight_map: Dict[str, str] = {}
    shards: List[Tuple[str, Dict[str, Tuple[str, np.ndarray]]]] = [
        ("model-00001-of-00002.safetensors", {}),
        ("model-00002-of-00002.safetensors", {}),
    ]
    for idx, (k, v) in enumerate(main_items.items()):
        shards[idx % 2][1][k] = v
        weight_map[k] = shards[idx % 2][0]

    for sname, subset in shards:
        write_st(os.path.join(out_dir, sname), subset)
    if standalone_input_scales and in_scale_items:
        write_st(os.path.join(out_dir, "input_scales.safetensors"), in_scale_items)
        if include_standalone_in_index:
            for k in in_scale_items:
                weight_map[k] = "input_scales.safetensors"
    if write_index:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f)
    if cfg is not None:
        cjson = q38_config_json(cfg)
        if quantization_config is not None:
            cjson["quantization_config"] = dict(quantization_config)
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cjson, f, indent=2)
    return out_dir


def build_q38_nvfp4_raw_ckpt(
    cfg: q38_mod.Qwen38FlashNextConfig, *, seed: int = 20261130, bf16_ple: bool = True
) -> Tuple[Dict[str, Tuple[np.ndarray, str]], Dict[str, np.ndarray]]:
    """Build synthetic ModelOpt NVFP4 + BF16 PLE raw safetensors map + float32 oracle tensors."""
    from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import dequant_nvfp4_g16_np
    from rtp_llm.tpu.worker.runtime.bf16_wire import bf16_u16_to_f32

    rng = np.random.default_rng(seed)
    base_raw = q38_raw_tensors(cfg, seed=seed)
    raw: Dict[str, Tuple[np.ndarray, str]] = {}
    oracle: Dict[str, np.ndarray] = {}

    for k, (arr, dt) in base_raw.items():
        if ".experts." in k and k.endswith(".weight_scale_inv"):
            continue
        if ".experts." in k and k.endswith(".weight"):
            n_dim, k_dim = arr.shape
            lo = rng.integers(0, 16, size=(n_dim, k_dim // 2), dtype=np.uint8)
            hi = rng.integers(0, 16, size=(n_dim, k_dim // 2), dtype=np.uint8)
            wq = (lo | (hi << np.uint8(4))).astype(np.uint8)
            ws_u8 = encode_e4m3(rng.uniform(0.1, 1.5, size=(n_dim, k_dim // 16)).astype(np.float32))
            s2_val = 0.25 if ".gate_proj." in k else (0.75 if ".up_proj." in k else 0.5)
            ws2 = np.array([s2_val], dtype=np.float32)
            ins = np.array([0.8], dtype=np.float32)
            stem = k[: -len(".weight")]
            raw[k] = (wq, "U8")
            raw[f"{stem}.weight_scale"] = (ws_u8, "F8_E4M3")
            raw[f"{stem}.weight_scale_2"] = (ws2, "F32")
            raw[f"{stem}.input_scale"] = (ins, "F32")
            oracle[k] = dequant_nvfp4_g16_np(wq, ws_u8, ws2)
            continue
        if bf16_ple and ".ngram_embedding.weight_scale" in k:
            continue
        if bf16_ple and ".ngram_embedding.shard_" in k:
            tbl_f32 = rng.normal(0.0, 0.2, size=arr.shape).astype(np.float32)
            u16 = f32_to_bf16_u16(tbl_f32)
            raw[k] = (u16, "BF16")
            oracle[k] = bf16_u16_to_f32(u16)
            continue
        raw[k] = (arr, dt)
    return raw, oracle


def make_qwen4_vit_fixture(
    *,
    depth: int = 2,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_heads: int = 4,
    out_hidden_size: int = 48,
    seed: int = 2026,
    zero_bias: bool = False,
) -> Tuple[Any, Dict[str, Any], Dict[str, np.ndarray]]:
    """Build synthetic Qwen4VitConfig, vision_config dict, and raw float32 weights mapping."""
    from rtp_llm.tpu.worker.vit.qwen4_vit_weights import Qwen4VitConfig

    cfg = Qwen4VitConfig(
        depth=depth,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
        out_hidden_size=out_hidden_size,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        in_channels=3,
    )
    rng = np.random.default_rng(seed)

    def _bias(shape: Tuple[int, ...]) -> np.ndarray:
        if zero_bias:
            return np.zeros(shape, np.float32)
        return rng.normal(0.0, 0.01, shape).astype(np.float32)

    raw: Dict[str, np.ndarray] = {
        "model.visual.patch_embed.proj.weight": rng.normal(
            0.0,
            0.05,
            (cfg.hidden_size, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
        ).astype(np.float32),
        "model.visual.patch_embed.proj.bias": _bias((cfg.hidden_size,)),
        "model.visual.pos_embed.weight": rng.normal(
            0.0, 0.05, (cfg.num_position_embeddings, cfg.hidden_size)
        ).astype(np.float32),
        "model.visual.merger.norm.weight": np.ones((cfg.hidden_size,), np.float32),
        "model.visual.merger.norm.bias": np.zeros((cfg.hidden_size,), np.float32),
        "model.visual.merger.linear_fc1.weight": rng.normal(
            0.0, 0.05, (cfg.hidden_size * 4, cfg.hidden_size * 4)
        ).astype(np.float32),
        "model.visual.merger.linear_fc1.bias": _bias((cfg.hidden_size * 4,)),
        "model.visual.merger.linear_fc2.weight": rng.normal(
            0.0, 0.05, (cfg.out_hidden_size, cfg.hidden_size * 4)
        ).astype(np.float32),
        "model.visual.merger.linear_fc2.bias": _bias((cfg.out_hidden_size,)),
    }
    for i in range(cfg.depth):
        p = f"model.visual.blocks.{i}."
        raw[p + "norm1.weight"] = np.ones((cfg.hidden_size,), np.float32)
        raw[p + "norm1.bias"] = np.zeros((cfg.hidden_size,), np.float32)
        raw[p + "norm2.weight"] = np.ones((cfg.hidden_size,), np.float32)
        raw[p + "norm2.bias"] = np.zeros((cfg.hidden_size,), np.float32)
        raw[p + "attn.qkv.weight"] = rng.normal(0.0, 0.05, (3 * cfg.hidden_size, cfg.hidden_size)).astype(np.float32)
        raw[p + "attn.qkv.bias"] = _bias((3 * cfg.hidden_size,))
        raw[p + "attn.proj.weight"] = rng.normal(0.0, 0.05, (cfg.hidden_size, cfg.hidden_size)).astype(np.float32)
        raw[p + "attn.proj.bias"] = _bias((cfg.hidden_size,))
        raw[p + "mlp.linear_fc1.weight"] = rng.normal(
            0.0, 0.05, (cfg.intermediate_size, cfg.hidden_size)
        ).astype(np.float32)
        raw[p + "mlp.linear_fc1.bias"] = _bias((cfg.intermediate_size,))
        raw[p + "mlp.linear_fc2.weight"] = rng.normal(
            0.0, 0.05, (cfg.hidden_size, cfg.intermediate_size)
        ).astype(np.float32)
        raw[p + "mlp.linear_fc2.bias"] = _bias((cfg.hidden_size,))

    vc_dict = {
        "depth": cfg.depth,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_heads": cfg.num_heads,
        "out_hidden_size": cfg.out_hidden_size,
        "patch_size": cfg.patch_size,
        "spatial_merge_size": cfg.spatial_merge_size,
        "temporal_patch_size": cfg.temporal_patch_size,
        "num_position_embeddings": cfg.num_position_embeddings,
        "in_channels": cfg.in_channels,
    }
    return cfg, vc_dict, raw
