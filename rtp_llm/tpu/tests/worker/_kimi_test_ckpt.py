# -*- coding: utf-8 -*-
"""Compact synthetic config and weight helpers for Kimi worker tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

import numpy as np

from rtp_llm.tpu.tests.worker._test_helpers import (
    cos_rel,
    decode_bf16_wire as wire_to_np,
    encode_bf16_wire as np_to_wire,
)

__all__ = ["cos_rel", "np_to_wire", "spmd_cfg", "spmd_weights", "tiny_cfg_dict", "wire_to_np"]


def tiny_cfg_dict(hidden_size: int = 256) -> Dict[str, Any]:
    return {
        "architectures": ["KimiLinearForCausalLM"],
        "model_type": "kimi_linear",
        "hidden_size": int(hidden_size),
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 72,
        "q_lora_rank": None,
        "kv_lora_rank": 6,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 2,
        "v_head_dim": 8,
        "mla_use_nope": True,
        "linear_attn_config": {
            "num_heads": 4,
            "head_dim": 4,
            "short_conv_kernel_size": 3,
            "kda_layers": [1, 3],
            "full_attn_layers": [2],
        },
        "num_experts": 8,
        "num_experts_per_token": 2,
        "num_shared_experts": 1,
        "moe_intermediate_size": 8,
        "moe_router_activation_func": "sigmoid",
        "routed_scaling_factor": 1.0,
        "moe_renormalize": True,
        "use_grouped_topk": True,
        "num_expert_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "intermediate_size": 8,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "vocab_size": 32,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
        "model_max_length": 1024,
        "num_nextn_predict_layers": 0,
        "rope_theta": 10000.0,
        "rope_scaling": None,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 1,
    }


def spmd_cfg(**overrides: Any) -> SimpleNamespace:
    base = dict(
        hidden_size=16,
        num_hidden_layers=3,
        rms_norm_eps=1e-5,
        kda_num_heads=4,
        kda_head_dim=4,
        conv_kernel=3,
        num_attention_heads=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=2,
        v_head_dim=8,
        kv_lora_rank=6,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=8,
        num_shared_experts=1,
        intermediate_size=8,
        moe_renormalize=True,
        routed_scaling_factor=1.0,
        kda_layers=(0, 2),
        full_attn_layers=(1,),
    )
    return SimpleNamespace(**{**base, **overrides})


def spmd_weights(rng: np.random.Generator, cfg: Any, vocab: int = 32) -> Dict[str, np.ndarray]:
    h, d, hd, k_sz = int(cfg.kda_num_heads), int(cfg.kda_head_dim), int(cfg.hidden_size), int(cfg.conv_kernel)
    c, mla_h, nope, rope = h * d, int(cfg.num_attention_heads), int(cfg.qk_nope_head_dim), int(cfg.qk_rope_head_dim)
    vh, lora, e = int(cfg.v_head_dim), int(cfg.kv_lora_rank), int(cfg.num_experts)
    inter, sh_i = int(cfg.moe_intermediate_size), int(cfg.moe_intermediate_size) * int(cfg.num_shared_experts)
    w: Dict[str, np.ndarray] = {}

    def _put(k: str, s: Any, sc: float = 0.08) -> None:
        w[k] = (rng.standard_normal(s) * sc).astype(np.float32)

    def _ln(k: str, n: int) -> None:
        w[k] = (1.0 + 0.05 * rng.standard_normal(n)).astype(np.float32)

    _put("model.embed_tokens", (vocab, hd), 0.5)
    _ln("model.norm", hd)
    for lyr in sorted(set(cfg.kda_layers) | set(cfg.full_attn_layers)):
        p = f"layers.{lyr}."
        _ln(p + "ln_input", hd)
        _ln(p + "ln_post", hd)
        if lyr in cfg.kda_layers:
            for nm in ("q", "k", "v"):
                _put(p + f"kda.{nm}_proj", (c, hd))
                _put(p + f"kda.{nm}_conv1d", (c, 1, k_sz), 0.3)
            for nm, sh in (
                ("f_a_proj", (4, hd)), ("f_b_proj", (c, 4)),
                ("g_a_proj", (4, hd)), ("g_b_proj", (c, 4)),
                ("b_proj", (h, hd)), ("o_proj", (hd, c)),
            ):
                _put(p + f"kda.{nm}", sh)
            w[p + "kda.A_log"] = (-1.0 + 0.3 * rng.standard_normal(h)).astype(np.float32)
            w[p + "kda.dt_bias"] = (0.2 * rng.standard_normal(c)).astype(np.float32)
            _ln(p + "kda.o_norm", d)
        else:
            for nm, sh in (
                ("q_proj", (mla_h * (nope + rope), hd)),
                ("kv_a_proj_with_mqa", (lora + rope, hd)),
                ("kv_b_proj", (mla_h * (nope + vh), lora)),
                ("o_proj", (hd, mla_h * vh)),
            ):
                _put(p + f"mla.{nm}", sh)
            _ln(p + "mla.kv_a_layernorm", lora)
        if lyr == 0:
            di = int(cfg.intermediate_size)
            for nm, sh in (("gate_proj", (di, hd)), ("up_proj", (di, hd)), ("down_proj", (hd, di))):
                _put(p + f"dense.{nm}", sh)
        else:
            _put(p + "moe.gate", (e, hd), 0.5)
            w[p + "moe.e_score_correction_bias"] = (0.01 * rng.standard_normal(e)).astype(np.float32)
            _put(p + "moe.w13", (e, hd, 2 * inter), 0.06)
            _put(p + "moe.w2", (e, inter, hd), 0.06)
            for nm, sh in (("gate_proj", (sh_i, hd)), ("up_proj", (sh_i, hd)), ("down_proj", (hd, sh_i))):
                _put(p + f"moe.shared.{nm}", sh)
    return w
