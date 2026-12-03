# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next checkpoint weight patterns, inventory scanning, and shape tables."""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, Optional, Tuple

from rtp_llm.tpu.worker.modules.base import ple as ple_mod
from rtp_llm.tpu.worker.weights import quant_bind as qbind, safetensors_io as stio, spec_bind as sbind

SHARD_GLOB = "model-*.safetensors"
INDEX_FILE = "model.safetensors.index.json"
_DTYPE_BYTES = {
    "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "U8": 1, "I64": 8, "F32": 4,
    "bf16": 2, "fp32": 4, "e4m3": 1, "u8": 1, "i64": 8,
}
_GDN_KEYS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "conv1d", "A_log", "dt_bias", "norm")
_QSA_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
_IDX_KEYS = ("indexer.index_qk", "indexer.q_norm", "indexer.k_norm")
_PLE_KEYS = ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d")
_PLE_I64_KEYS = ("ple.ple.layer_multipliers", "ple.ple.ngram_heads_offsets", "ple.ple.ngram_heads_vocab_sizes")
_HC_KEYS = ("hc_norm", "mix_down", "mix_up", "block_inject")
_MOE_KEYS = ("moe.gate", "moe.shared.gate_proj", "moe.shared.up_proj", "moe.shared.down_proj", "moe.shared_gate")
_ROOT_MAIN_KEYS = ("model.embed_tokens", "model.mixer.hc_norm", "model.mixer.mix_down", "model.mixer.mix_up")
_TXT = r"^model\.language_model\.layers\.(?P<L>\d+)\."
_MTP = r"^mtp\.layers\.(?P<L>\d+)\."
_TRUNK_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


class Qwen38WeightError(ValueError):
    pass


class Qwen38WeightDeviceError(Qwen38WeightError):
    pass


def _blk(r: int, c: int) -> Tuple[int, int]:
    return (-(-r // qbind.FP8_BLOCK_SIZE), -(-c // qbind.FP8_BLOCK_SIZE))


def _ple_padded(c: Any) -> int:
    return ple_mod.compute_ple_buffers(
        c.ngram_size, c.heads_per_ngram, c.ngram_vocab_size_base,
        c.make_ngram_vocab_size_divisible_by, c.vocab_size, 0,
    )[3]


def _exp_up_shape(c: Any) -> Tuple[int, int]:
    return (c.moe_intermediate_size, c.hidden_size // 2) if c.is_nvfp4 else (c.moe_intermediate_size, c.hidden_size)


def _exp_down_shape(c: Any) -> Tuple[int, int]:
    return (c.hidden_size, c.moe_intermediate_size // 2) if c.is_nvfp4 else (c.hidden_size, c.moe_intermediate_size)


def _build_patterns() -> Tuple[sbind.WeightPattern, ...]:
    hc_s = (
        ("hc_norm.weight", "hc_norm", lambda c: (c.hc_dim,)),
        ("input_mix_weight_down.weight", "mix_down", lambda c: (c.hc_lowrank, c.hc_dim)),
        ("input_mix_weight_up.weight", "mix_up", lambda c: (c.hc_dim, c.hc_lowrank)),
        ("block_inject_weight.weight", "block_inject", lambda c: (c.hc_count, c.hc_dim)),
    )
    att_s = (
        ("self_attn.q_proj.weight", "attn.q_proj", lambda c: (c.qsa_q_proj_size, c.hidden_size)),
        ("self_attn.k_proj.weight", "attn.k_proj", lambda c: (c.qsa_kv_proj_size, c.hidden_size)),
        ("self_attn.v_proj.weight", "attn.v_proj", lambda c: (c.qsa_kv_proj_size, c.hidden_size)),
        ("self_attn.o_proj.weight", "attn.o_proj", lambda c: (c.hidden_size, c.qsa_o_in_size)),
        ("self_attn.q_norm.weight", "attn.q_norm", lambda c: (c.head_dim,)),
        ("self_attn.k_norm.weight", "attn.k_norm", lambda c: (c.head_dim,)),
        ("self_attn.indexer.index_qk_proj.weight", "attn.indexer.index_qk", lambda c: (c.indexer_qk_proj_size, c.hidden_size)),
        ("self_attn.indexer.q_layernorm.weight", "attn.indexer.q_norm", lambda c: (c.indexer_head_dim,)),
        ("self_attn.indexer.k_layernorm.weight", "attn.indexer.k_norm", lambda c: (c.indexer_head_dim,)),
    )
    mlp_s = (
        ("mlp.gate.weight", "moe.gate", lambda c: (c.num_experts, c.hidden_size)),
        ("mlp.shared_expert.gate_proj.weight", "moe.shared.gate_proj", lambda c: (c.shared_expert_intermediate_size, c.hidden_size)),
        ("mlp.shared_expert.up_proj.weight", "moe.shared.up_proj", lambda c: (c.shared_expert_intermediate_size, c.hidden_size)),
        ("mlp.shared_expert.down_proj.weight", "moe.shared.down_proj", lambda c: (c.hidden_size, c.shared_expert_intermediate_size)),
        ("mlp.shared_expert_gate.weight", "moe.shared_gate", lambda c: (1, c.hidden_size)),
    )
    exp_specs: Tuple[Tuple[str, Callable[[Any], Tuple[int, int]], Callable[[Any], Tuple[int, int]], Callable[[Any], Tuple[int, int]]], ...] = (
        ("gate", _exp_up_shape, lambda c: _blk(c.moe_intermediate_size, c.hidden_size), lambda c: (c.moe_intermediate_size, c.hidden_size // 16)),
        ("up", _exp_up_shape, lambda c: _blk(c.moe_intermediate_size, c.hidden_size), lambda c: (c.moe_intermediate_size, c.hidden_size // 16)),
        ("down", _exp_down_shape, lambda c: _blk(c.hidden_size, c.moe_intermediate_size), lambda c: (c.hidden_size, c.moe_intermediate_size // 16)),
    )
    exp_r = [
        t
        for nm, w_fn, fp8_s_fn, nv4_s_fn in exp_specs
        for t in (
            (rf"mlp\.experts\.(?P<E>\d+)\.{nm}_proj\.weight$", f"moe.experts.{{E}}.{nm}", w_fn, ("F8_E4M3", "U8")),
            (rf"mlp\.experts\.(?P<E>\d+)\.{nm}_proj\.weight_scale_inv$", f"moe.experts.{{E}}.{nm}_scale", fp8_s_fn, "BF16"),
            (rf"mlp\.experts\.(?P<E>\d+)\.{nm}_proj\.weight_scale$", f"moe.experts.{{E}}.{nm}_scale", nv4_s_fn, "F8_E4M3"),
            (rf"mlp\.experts\.(?P<E>\d+)\.{nm}_proj\.weight_scale_2$", f"moe.experts.{{E}}.{nm}_scale_2", None, "F32"),
            (rf"mlp\.experts\.(?P<E>\d+)\.{nm}_proj\.input_scale$", f"moe.experts.{{E}}.{nm}_input_scale", None, "F32"),
        )
    ]
    ple_r = (
        (r"ple\.key_proj\.weight$", "ple.key_proj", lambda c: (c.hc_dim, c.ple_embed_dim), "BF16"),
        (r"ple\.value_proj\.weight$", "ple.value_proj", lambda c: (c.hidden_size, c.ple_embed_dim), "BF16"),
        (r"ple\.norm_key\.weight$", "ple.norm_key", lambda c: (c.hc_dim,), "BF16"),
        (r"ple\.norm_query\.weight$", "ple.norm_query", lambda c: (c.hc_dim,), "BF16"),
        (r"ple\.norm_conv\.weight$", "ple.norm_conv", lambda c: (c.hc_dim,), "BF16"),
        (r"ple\.conv1d\.weight$", "ple.conv1d", lambda c: (c.hc_dim, 1, c.ple_conv_kernel_size), "BF16"),
        (r"ple\.ple_embedding\.layer_multipliers$", "ple.ple.layer_multipliers", lambda c: (c.ngram_size,), "I64"),
        (r"ple\.ple_embedding\.ngram_heads_offsets$", "ple.ple.ngram_heads_offsets", lambda c: (c.ple_ngram_heads,), "I64"),
        (r"ple\.ple_embedding\.ngram_heads_vocab_sizes$", "ple.ple.ngram_heads_vocab_sizes", lambda c: (c.ple_ngram_heads,), "I64"),
        (r"ple\.ple_embedding\.ngram_embedding\.shard_(?P<S>\d+)\.weight$", "ple.ple.ngram_table.shard_{S}", lambda c: (_ple_padded(c) // c.split_ngram_parts, c.ple_head_dim), ("F8_E4M3", "BF16")),
        (r"ple\.ple_embedding\.ngram_embedding\.weight_scale$", "ple.ple.ngram_table_scale", lambda c: (1,), ("BF16", "F32")),
    )
    gdn_s = (
        ("linear_attn.in_proj_qkv.weight", "gdn.in_proj_qkv", lambda c: (c.gdn_conv_dim, c.hidden_size)),
        ("linear_attn.in_proj_z.weight", "gdn.in_proj_z", lambda c: (c.gdn_value_dim, c.hidden_size)),
        ("linear_attn.in_proj_a.weight", "gdn.in_proj_a", lambda c: (c.gdn_gates_dim, c.hidden_size)),
        ("linear_attn.in_proj_b.weight", "gdn.in_proj_b", lambda c: (c.gdn_gates_dim, c.hidden_size)),
        ("linear_attn.out_proj.weight", "gdn.out_proj", lambda c: (c.hidden_size, c.gdn_value_dim)),
        ("linear_attn.conv1d.weight", "gdn.conv1d", lambda c: (c.gdn_conv_dim, 1, c.linear_conv_kernel_dim)),
        ("linear_attn.A_log", "gdn.A_log", lambda c: (c.gdn_gates_dim,)),
        ("linear_attn.dt_bias", "gdn.dt_bias", lambda c: (c.gdn_gates_dim,)),
        ("linear_attn.norm.weight", "gdn.norm", lambda c: (c.linear_value_head_dim,)),
    )
    mix_s = (
        ("hyper_connection_mixer.hc_norm.weight", "mixer.hc_norm", lambda c: (c.hc_dim,)),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "mixer.mix_down", lambda c: (c.hc_lowrank, c.hc_dim)),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "mixer.mix_up", lambda c: (c.hc_dim, c.hc_lowrank)),
    )
    base_r = (
        (r"^lm_head\.weight$", "root", "lm_head", "root", "BF16", lambda c: (c.vocab_size, c.hidden_size)),
        (r"^model\.language_model\.embed_tokens\.weight$", "root", "model.embed_tokens", "root", "BF16", lambda c: (c.vocab_size, c.hidden_size)),
        *((rf"^model\.language_model\.{re.escape(s)}$", "root", f"model.{k}", "root", "BF16", sh) for s, k, sh in mix_s),
        *(
            (rf"^mtp\.{re.escape(s)}$", "mtp", f"mtp.{k}", "mtp_root", "BF16", sh)
            for s, k, sh in (
                ("fc_embedding.weight", "fc_embedding", lambda c: (c.hidden_size, c.hidden_size)),
                ("fc_hidden.weight", "fc_hidden", lambda c: (c.hidden_size, c.hidden_size)),
                ("pre_fc_norm_embedding.weight", "pre_fc_norm_embedding", lambda c: (c.hidden_size,)),
                ("pre_fc_norm_hidden.weight", "pre_fc_norm_hidden", lambda c: (c.hc_dim,)),
                *mix_s,
            )
        ),
    )
    vis_b = [
        (f"{s}.{p}", f"{k}{'_bias' if p == 'bias' else ''}")
        for s, k in (
            ("attn.qkv", "attn.qkv"), ("attn.proj", "attn.proj"),
            ("mlp.linear_fc1", "mlp.fc1"), ("mlp.linear_fc2", "mlp.fc2"),
            ("norm1", "norm1"), ("norm2", "norm2"),
        )
        for p in ("weight", "bias")
    ]
    vis_g = [("pos_embed.weight", "pos_embed")] + [
        (f"{s}.{p}", f"{k}{'_bias' if p == 'bias' else ''}")
        for s, k in (
            ("patch_embed.proj", "patch_embed"), ("merger.linear_fc1", "merger.fc1"),
            ("merger.linear_fc2", "merger.fc2"), ("merger.norm", "merger.norm"),
        )
        for p in ("weight", "bias")
    ]
    mk_hc = lambda pfx, kp, fam, lyrs: [
        sbind.WeightPattern(pfx + re.escape(f"{st}.{s}") + "$", fam, f"{kp}.{{L}}.{st.split('_')[0]}_hc.{t}", lyrs, "BF16", sh)
        for st in ("attn_hyper_connection", "mlp_hyper_connection") for s, t, sh in hc_s
    ]
    mk_m = lambda pfx, kp, fam, lyrs, sufs: [
        sbind.WeightPattern(pfx + re.escape(s) + "$", fam, f"{kp}.{{L}}.{t}", lyrs, "BF16", sh)
        for s, t, sh in sufs
    ]
    mk_e = lambda pfx, kp, fam, lyrs: [
        sbind.WeightPattern(pfx + rx, fam, f"{kp}.{{L}}.{k}", lyrs, dt, sh, True)
        for rx, k, sh, dt in exp_r
    ]
    return tuple(
        [sbind.WeightPattern(*r) for r in base_r]
        + mk_m(_TXT, "layers", "gdn", "gdn", gdn_s)
        + mk_hc(_TXT, "layers", "hc", "all")
        + mk_m(_TXT, "layers", "moe", "all", mlp_s)
        + mk_m(_TXT, "layers", "full", "full", att_s)
        + mk_e(_TXT, "layers", "moe", "all")
        + mk_hc(_MTP, "mtp.layers", "mtp_hc", "mtp")
        + mk_m(_MTP, "mtp.layers", "mtp", "mtp", mlp_s)
        + mk_m(_MTP, "mtp.layers", "mtp_full", "mtp", att_s)
        + mk_e(_MTP, "mtp.layers", "mtp_moe", "mtp")
        + [sbind.WeightPattern(_TXT + rx, "ple", f"layers.{{L}}.{k}", "ple", dt, sh, "S" in rx) for rx, k, sh, dt in ple_r]
        + [sbind.WeightPattern(rf"^model\.visual\.blocks\.(?P<L>\d+)\.{re.escape(s)}$", "vision", f"vision.blocks.{{L}}.{k}", "vision", "BF16", None) for s, k in vis_b]
        + [sbind.WeightPattern(rf"^model\.visual\.{re.escape(s)}$", "vision", f"vision.{k}", "root", "BF16", None) for s, k in vis_g]
    )


WEIGHT_PATTERNS: Tuple[sbind.WeightPattern, ...] = _build_patterns()


def _match_ok(m: sbind.WeightMatch, cfg: Any) -> bool:
    if (m.pattern.family == "vision" and cfg.vision_config is None) or (m.pattern.layers in ("mtp_root", "mtp") and cfg.mtp_num_hidden_layers == 0):
        return False
    if m.pattern.layers in ("root", "mtp_root"):
        return True
    lyrs = (
        tuple(range(int((cfg.vision_config["depth"] if (cfg.vision_config and "depth" in cfg.vision_config) else None) or 0)))
        if m.pattern.layers == "vision"
        else {
            "gdn": cfg.gdn_layers, "full": cfg.full_attn_layers,
            "all": tuple(range(cfg.num_hidden_layers)),
            "ple": cfg.ple_layers, "mtp": cfg.mtp_layers,
        }[m.pattern.layers]
    )
    cap = cfg.split_ngram_parts if m.pattern.family == "ple" else cfg.num_experts
    return m.layer in lyrs and ((m.expert is not None and 0 <= m.expert < cap) if m.pattern.per_expert else True)


def classify_weight_name(name: str) -> Tuple[sbind.WeightMatch, ...]:
    return sbind.classify_weight_name(name, WEIGHT_PATTERNS)


def map_weight_name(name: str, cfg: Any) -> sbind.WeightMatch:
    return sbind.map_weight_name(name, WEIGHT_PATTERNS, lambda m: _match_ok(m, cfg), error=Qwen38WeightError)


def has_checkpoint_shards(model_dir: str) -> bool:
    return _has_index_file(model_dir) or stio.has_checkpoint_shards(model_dir, pattern=SHARD_GLOB)


def _has_index_file(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(str(model_dir), INDEX_FILE))


def load_inventory(model_dir: str) -> Any:
    return sbind.load_inventory(model_dir, indexed=_has_index_file(model_dir), pattern=SHARD_GLOB, error=Qwen38WeightError)


def load_shard_refs(model_dir: str) -> Dict[str, stio.TensorRef]:
    inv = load_inventory(model_dir)
    sc = (
        stio.scan_indexed(model_dir, error=Qwen38WeightError)
        if _has_index_file(model_dir)
        else stio.scan_indexless(model_dir, pattern=SHARD_GLOB, error=Qwen38WeightError)
    )
    stio.reconcile_specs(sc.refs, inv.tensors, error=Qwen38WeightError)
    return sc.refs


def is_truncated_layer_weight(
    name: str, cfg: Any, src_cfg: Optional[Any], *,
    shape: Optional[Tuple[int, ...]] = None, _map_weight_name: Any = None,
) -> bool:
    if src_cfg is None:
        return False
    m = _TRUNK_LAYER_RE.match(name)
    if m is None or int(m.group(1)) < cfg.num_hidden_layers:
        return False
    mfn = map_weight_name if _map_weight_name is None else _map_weight_name
    if shape is not None and (exp := mfn(name, src_cfg).expected_shape(src_cfg)) is not None and tuple(shape) != tuple(exp):
        raise Qwen38WeightError(f"{name!r} shape {shape} != {tuple(exp)}")
    return True


def expert_bound_shapes(cfg: Any) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
    if cfg.is_nvfp4:
        return ((e, h // 2, 2 * i), (e, i // 2, h))
    return ((e, h, 2 * i), (e, i, h))


def layer_main_keys(cfg: Any, layer: int) -> Tuple[str, ...]:
    attn_ks = [f"layers.{layer}.gdn.{k}" for k in _GDN_KEYS] if layer in cfg.gdn_layers else [f"layers.{layer}.attn.{k}" for k in _QSA_KEYS + _IDX_KEYS]
    ple_ks = [f"layers.{layer}.ple.{k}" for k in _PLE_KEYS] if layer in cfg.ple_layers else []
    return tuple(
        [f"layers.{layer}.attn_hc.{k}" for k in _HC_KEYS]
        + [f"layers.{layer}.mlp_hc.{k}" for k in _HC_KEYS]
        + attn_ks
        + [f"layers.{layer}.{k}" for k in _MOE_KEYS]
        + ple_ks
    )


def layer_i64_keys(cfg: Any, layer: int) -> Tuple[str, ...]:
    return tuple(f"layers.{layer}.{k}" for k in _PLE_I64_KEYS) if layer in cfg.ple_layers else ()


def main_shape_table(cfg: Any) -> Dict[str, Tuple[int, ...]]:
    bt = {p.key_format: p.shape(cfg) for p in WEIGHT_PATTERNS if p.shape is not None and not p.per_expert}
    out = {k: bt[f"layers.{{L}}.{k.split('.', 2)[2]}"] for l in range(cfg.num_hidden_layers) for k in layer_main_keys(cfg, l)}
    for k in _ROOT_MAIN_KEYS:
        out[k] = bt[k]
    return out
