# -*- coding: utf-8 -*-
"""Shared synthetic GLM-5.3 checkpoint builder for PD handoff tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.tests.worker._test_helpers import fill_mla_dsa_layer, write_ckpt_shards
from rtp_llm.tpu.worker.models import glm53 as g53
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16 as bf16_u16

KV_GROUPS = {"mla_kv": 16, "indexer_kv": 16}


def runner_cfg(model_dir: Path, **extra: Any) -> Dict[str, Any]:
    return {
        "model_path": str(model_dir), "kv_groups": dict(KV_GROUPS), "hack_layer_num": 4,
        "mtp_enabled": False, "glm53_jax_trunk": True, "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single", "tp_size": 1, "dp_size": 1, "cp_size": 1, "ep_size": 1,
        "prefill_token_buckets": [16, 32], "decode_buckets": [1, 2], **extra,
    }


def standard_modules_to_not_convert(num_hidden_layers: int = 78) -> List[str]:
    mtp_lid = int(num_hidden_layers)
    out = [
        "lm_head", "model.embed_tokens", "model.norm",
        *(f"model.layers.{mtp_lid}.{s}" for s in (
            "eh_proj", "embed_tokens", "enorm", "hnorm", "input_layernorm", "post_attention_layernorm",
            "self_attn.kv_a_layernorm", "self_attn.kv_a_proj_with_mqa", "self_attn.q_a_layernorm",
            "shared_head.head", "shared_head.norm",
        )),
    ]
    for lid in range(mtp_lid + 1):
        if lid >= min(3, mtp_lid - 1):
            out.extend((f"model.layers.{lid}.mlp.gate.weight", f"model.layers.{lid}.mlp.gate.e_score_correction_bias"))
        out.extend((f"model.layers.{lid}.self_attn.indexer.weights_proj", f"model.layers.{lid}.self_attn.indexer.k_norm", f"model.layers.{lid}.self_attn.kv_a_proj_with_mqa"))
        if lid in (0, 2, mtp_lid):
            out.append(f"model.layers.{lid}.self_attn.q_a_proj")
    return out


def seed_distinct_pools(pools: Any) -> None:
    for l in sorted(pools.mla_nope):
        mn, mr = pools.mla_pair(l)
        pools.replace_mla(l, mn.at[0].set(10 + l).at[1].set(20 + l).at[2].set(99), mr.at[0].set(30 + l).at[1].set(40 + l).at[2].set(88))
    for l in sorted(pools.indexer_kv):
        pools.replace_indexer(l, pools.indexer_row(l).at[0].set(50 + l).at[1].set(60 + l).at[2].set(77))


def assert_pools_block_equal(jax: Any, pools_a: Any, pools_b: Any, blocks: Sequence[int]) -> None:
    for l in sorted(pools_a.mla_nope):
        for blk in blocks:
            np.testing.assert_array_equal(np.asarray(jax.device_get(pools_a.mla_pair(l)[0][blk])), np.asarray(jax.device_get(pools_b.mla_pair(l)[0][blk])))
            np.testing.assert_array_equal(np.asarray(jax.device_get(pools_a.mla_pair(l)[1][blk])), np.asarray(jax.device_get(pools_b.mla_pair(l)[1][blk])))
    for l in sorted(pools_a.indexer_kv):
        for blk in blocks:
            np.testing.assert_array_equal(np.asarray(jax.device_get(pools_a.indexer_row(l)[blk])), np.asarray(jax.device_get(pools_b.indexer_row(l)[blk])))


def make_fake_lowtok_fn(jax: Any, jnp: Any, ep_axis: str, captured: Optional[List[Dict[str, Any]]] = None) -> Any:
    def _fake_lowtok(rank: Any, h_all: Any, w13: Any, w2: Any, s13: Any, s2: Any, sw1: Any, sw1s: Any, sw2: Any, sw2s: Any, sg_w: Any, **kw: Any) -> Any:
        if captured is not None:
            captured.append({"rank": rank, "h_shape": tuple(h_all.shape), "sw1s": sw1s, "sg_w": sg_w, **kw})
        f32, lax = jnp.float32, jax.lax
        h_f = h_all.astype(f32)
        sw1_f = sw1.astype(f32) * sw1s.astype(f32).reshape(1, -1)
        i_s = int(sw2.shape[0])
        s_gu = h_f @ sw1_f
        sh_out = (jax.nn.silu(s_gu[:, :i_s]) * s_gu[:, i_s:]) @ (sw2.astype(f32) * sw2s.astype(f32).reshape(1, -1))
        e_loc, h_dim, inter = int(w13.shape[0]), int(h_all.shape[1]), int(w2.shape[1])
        estart = int(kw["expert_start"].reshape(())) if type(kw["expert_start"]) is int else kw["expert_start"].reshape(())
        tk_ids, tk_w = kw["topk_ids"], kw["topk_weights"].astype(f32) * f32(kw["routed_scale"])
        g1, g2 = int(s13.shape[1]), int(s2.shape[1])

        def _eb(e: Any, acc: Any) -> Any:
            mask = tk_ids == (estart + e)
            wt = jnp.sum(jnp.where(mask, tk_w, f32(0.0)), axis=-1, keepdims=True)
            we13 = (w13[e].astype(f32).reshape(g1, h_dim // g1, 2 * inter) * s13[e].reshape(g1, 1, 2 * inter)).reshape(h_dim, 2 * inter)
            we2 = (w2[e].astype(f32).reshape(g2, inter // g2, h_dim) * s2[e].reshape(g2, 1, h_dim)).reshape(inter, h_dim)
            gu = h_f @ we13
            return acc + ((jax.nn.silu(gu[:, :inter]) * gu[:, inter:]) @ we2) * wt

        tot = lax.fori_loop(0, e_loc, _eb, sh_out)
        return lax.psum_scatter(tot, ep_axis, scatter_dimension=0, tiled=True).astype(h_all.dtype) if kw["scatter_rows"] else tot.astype(h_all.dtype)

    return _fake_lowtok


def make_synth_glm53_ckpt(
    tmp_path: Path,
    *,
    form: str = "mixed",
    n_heads: int = 8,
    seed: Optional[int] = None,
    dir_prefix: str = "ckpt",
) -> Path:
    rng = np.random.default_rng(seed if seed is not None else (77 if form == "mixed" else 88))
    h, d_i, m_i, e_cnt, k_tok, ql, kvl, nh, nope, rope, vh, ih, idim, v = (
        512, 512, 512, 8, 2, 128, 512, n_heads, 192, 64, 256, 4, 128, 64,
    )
    idx_types = ["full", "full", "full", "shared"]
    qc = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"} if form == "standard_fp8" else dict(g53.GLM53_EXPECTED_QUANT_CONFIG)
    cfg = {
        "num_hidden_layers": 4, "first_k_dense_replace": 1, "hidden_size": h, "intermediate_size": d_i,
        "moe_intermediate_size": m_i, "n_routed_experts": e_cnt, "n_shared_experts": 1,
        "num_experts_per_tok": k_tok, "vocab_size": v, "q_lora_rank": ql, "kv_lora_rank": kvl,
        "num_attention_heads": nh, "qk_nope_head_dim": nope, "qk_rope_head_dim": rope, "v_head_dim": vh,
        "index_n_heads": ih, "index_head_dim": idim, "indexer_types": idx_types,
        "num_nextn_predict_layers": 1, "routed_scaling_factor": 2.5,
        "rope_parameters": {"rope_theta": 8_000_000.0}, "rms_norm_eps": 1e-5,
        "moe_router_dtype": "float32", "quantization_config": qc,
    }
    _bf = lambda arr: ("BF16", bf16_u16(arr))
    t: dict[str, Tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": _bf(rng.normal(scale=0.1, size=(v, h))),
        "model.norm.weight": _bf(np.ones(h, np.float32)),
        "lm_head.weight": _bf(rng.normal(scale=0.05, size=(v, h))),
    }

    def _add(name: str, ro: int, co: int) -> None:
        t[name] = ("F8_E4M3", rng.integers(0x18, 0x38, size=(ro, co), dtype=np.uint8))
        sc_shp = ((ro + 127) // 128, (co + 127) // 128)
        t[name[:-7] + (".weight_scale_inv" if form == "standard_fp8" else ".scale")] = (
            ("F32", np.full(sc_shp, 0.125, np.float32)) if form == "standard_fp8" else ("F8_E8M0", np.full(sc_shp, 124, np.uint8))
        )

    def _add_exp(name: str, ro: int, co: int) -> None:
        if form == "standard_fp8":
            _add(name, ro, co)
        else:
            t[name] = ("I8", rng.integers(-128, 127, size=(ro, co // 2), dtype=np.int8))
            t[name[:-7] + ".scale"] = ("F8_E8M0", np.full((ro, co // 32), 124, np.uint8))

    def _add_idx(ip: str, i_h: int, i_d: int, h_dim: int) -> None:
        t[f"{ip}.weights_proj.weight"] = _bf(rng.normal(scale=0.05, size=(i_h, h_dim)))
        t[f"{ip}.k_norm.weight"], t[f"{ip}.k_norm.bias"] = _bf(np.ones(i_d, np.float32)), _bf(np.zeros(i_d, np.float32))

    def _add_gate(mp: str, ne: int, h_dim: int) -> None:
        t[f"{mp}.gate.weight"] = _bf(rng.normal(scale=0.1, size=(ne, h_dim)))
        t[f"{mp}.gate.e_score_correction_bias"] = ("F32", np.zeros(ne, np.float32))

    for lid in range(5):
        is_mtp = lid == 4
        fill_mla_dsa_layer(
            t, lid, hidden=h, q_lora=ql, kv_lora=kvl, n_heads=nh, nope=nope, rope=rope, v_head=vh,
            idx_heads=ih, idx_dim=idim, dense_inter=d_i, moe_inter=m_i, n_experts=e_cnt,
            is_moe=(lid >= 1), has_idx=(is_mtp or idx_types[lid] == "full"),
            add_norm=lambda nm, dm: t.__setitem__(nm, _bf(np.ones(dm, np.float32))),
            add_mat=_add, add_idx_extra=_add_idx, add_gate=_add_gate, add_expert=_add_exp,
        )
        if is_mtp:
            t[f"model.layers.{lid}.eh_proj.weight"] = _bf(rng.normal(scale=0.05, size=(h, 2 * h)))
            for nm in ("enorm.weight", "hnorm.weight", "shared_head.norm.weight"):
                t[f"model.layers.{lid}.{nm}"] = _bf(np.ones(h, np.float32))
    return write_ckpt_shards(tmp_path / f"{dir_prefix}_{form}", cfg, t, shards=1, pattern="model-{idx:05d}-of-{total:05d}.safetensors")
