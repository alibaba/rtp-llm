# -*- coding: utf-8 -*-
"""Qwen3 dense GQA TPU worker model (per-layer compile, zero-copy KV, compiled MTP/DSpARK + PD + Async)."""
from __future__ import annotations
from dataclasses import dataclass
import contextlib, gc, json, logging, math, os
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_MODE, INPUT_POSITIONS, INPUT_Q_LENS,
    INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MTP_INPUT_REQUEST_SLOTS, MTP_INPUT_SEED_HIDDENS, TensorPayload, attach_aux_hidden_states,
)
from rtp_llm.tpu.worker.core.prefill_contract import (
    DEFAULT_PREFILL_Q_BUCKETS, DEFAULT_S_MAX, PrefillContractSpec, ZeroRecompileGuard, compute_p_max,
)
from rtp_llm.tpu.worker.models.qwen35.cp_paged_attn import cp_paged_attn_local
from rtp_llm.tpu.worker.modules.attention import gqa_rpa
from rtp_llm.tpu.worker.modules.base import norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.modules.speculative import dspark as mod_dspark, mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import aot_compile, async_chain, batch_meta, bf16_wire, kv_pools, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.runner_base import require_worker_jax
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdKvPool, SpmdPlanSpec, SpmdStepExecutor, TpuSpmdRunner, resolve_spmd_plan, update_future_map_greedy
from rtp_llm.tpu.worker.weights import safetensors_io

__all__ = ["Qwen3Config", "Qwen3LayerWeights", "Qwen3MtpProposer", "Qwen3MtpWeights", "Qwen3Runner", "Qwen3ShardedSpecs", "Qwen3ShardedWeights", "Qwen3SpmdEngine", "Qwen3StageDeviceOutput", "SpmdKvPool", "build_qwen3_dspark_proposer", "build_qwen3_mtp_proposer", "default_pages_per_seq", "interleave_gate_up_for_tp", "interleave_qkv_for_tp", "load_qwen3_tensors", "resolve_qwen3_spmd", "runner_factory", "shard_qwen3_weights"]
_LMAP: Dict[str, str] = {"q_proj": "self_attn.q_proj.weight", "k_proj": "self_attn.k_proj.weight", "v_proj": "self_attn.v_proj.weight", "o_proj": "self_attn.o_proj.weight", "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight", "gate_proj": "mlp.gate_proj.weight", "up_proj": "mlp.up_proj.weight", "down_proj": "mlp.down_proj.weight", "ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight"}
_MTP_CANDS: Dict[str, Tuple[str, ...]] = {**{k: (f"model.layers.{{L}}.{v}",) for k, v in _LMAP.items()}, "enorm": ("model.layers.{L}.enorm.weight", "model.layers.{L}.multi_tokens_predict_enorm.weight"), "hnorm": ("model.layers.{L}.hnorm.weight", "model.layers.{L}.multi_tokens_predict_hnorm.weight"), "eh_proj": ("model.layers.{L}.eh_proj.weight", "model.layers.{L}.multi_tokens_predict_eh_proj.weight"), "final_norm": ("model.layers.{L}.shared_head.norm.weight", "model.layers.{L}.norm.weight", "model.layers.{L}.multi_tokens_predict_final_layernorm.gamma")}


class Qwen3Config:
    def __init__(self, raw: Mapping[str, Any]) -> None:
        self.hidden_size, self.num_layers, self.num_heads, self.num_kv_heads = int(raw["hidden_size"]), int(raw["num_hidden_layers"]), int(raw["num_attention_heads"]), int(raw["num_key_value_heads"])
        self.head_dim, self.intermediate_size, self.vocab_size = int(raw["head_dim"] if "head_dim" in raw else self.hidden_size // self.num_heads), int(raw["intermediate_size"]), int(raw["vocab_size"])
        self.rms_norm_eps, self.rope_theta, self.tie_word_embeddings, self.max_position_embeddings = float(raw["rms_norm_eps"] if "rms_norm_eps" in raw else 1e-6), float(raw["rope_theta"] if "rope_theta" in raw else 1000000.0), bool(raw["tie_word_embeddings"] if "tie_word_embeddings" in raw else False), int(raw["max_position_embeddings"] if "max_position_embeddings" in raw else 32768)

    @classmethod
    def from_model_dir(cls, model_dir: str) -> "Qwen3Config":
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
            return cls(json.load(fh))


DEFAULT_QWEN3_Q_BUCKETS: Tuple[int, ...] = DEFAULT_PREFILL_Q_BUCKETS
default_pages_per_seq = lambda num_pages, page_size, max_pos: max(1, -(-min(int(num_pages) * int(page_size), int(max_pos)) // max(1, int(page_size))))
resolve_qwen3_spmd = lambda cfg_map, *, visible_devices=None, num_layers=0: resolve_spmd_plan(cfg_map, is_moe=False, supports_pp=True, num_layers=num_layers, visible_devices=visible_devices, require_cp_eq_dp=True, default_prefill_buckets=DEFAULT_QWEN3_Q_BUCKETS)


def _capture_indices(cfg_map: Mapping[str, Any], num_layers: int) -> Tuple[int, ...]:
    raw = (cfg_map["dspark_target_layer_ids"] if "dspark_target_layer_ids" in cfg_map else None) or (cfg_map["capture_aux_layer_ids"] if "capture_aux_layer_ids" in cfg_map else None) or (cfg_map["aux_layer_ids"] if "aux_layer_ids" in cfg_map else None)
    if raw: return tuple(int(i) for i in raw if 0 <= int(i) < max(1, int(num_layers)))
    return (1, int(num_layers) // 2, int(num_layers) - 1) if int(num_layers) >= 3 else ((int(num_layers) - 1,) if int(num_layers) >= 1 else ())


def load_qwen3_tensors(model_dir: str, keys: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    wanted, out = (set(keys) if keys is not None else None), {}
    for fname in safetensors_io.resolve_st_files(model_dir):
        with safetensors_io.SafetensorsByteReader(os.path.join(model_dir, fname)) as rd:
            for name in rd.keys():
                if wanted is None or name in wanted:
                    arr = rd.get_raw(name, copy=True)
                    out[name] = bf16_wire.bf16_u16_to_f32(arr) if str(rd.meta(name)["dtype"]) == "BF16" else arr
    return out


def interleave_qkv_for_tp(qkv_w: Any, num_heads: int, num_kv_heads: int, head_dim: int, tp: int) -> Any:
    if int(tp) <= 1:
        return qkv_w
    import numpy as np
    qo, kvo, hi = int(num_heads) * int(head_dim), int(num_kv_heads) * int(head_dim), int(qkv_w.shape[1])
    return np.concatenate([qkv_w[:qo].reshape(tp, qo // tp, hi), qkv_w[qo : qo + kvo].reshape(tp, kvo // tp, hi), qkv_w[qo + kvo :].reshape(tp, kvo // tp, hi)], axis=1).reshape(qo + 2 * kvo, hi)


def interleave_gate_up_for_tp(gate_up_w: Any, tp: int) -> Any:
    if int(tp) <= 1:
        return gate_up_w
    import numpy as np
    half, hi = int(gate_up_w.shape[0]) // 2, int(gate_up_w.shape[1])
    return np.concatenate([gate_up_w[:half].reshape(tp, half // tp, hi), gate_up_w[half:].reshape(tp, half // tp, hi)], axis=1).reshape(2 * half, hi)


class Qwen3LayerWeights(NamedTuple):
    qkv: Any
    o: Any
    gate_up: Any
    down: Any
    q_norm: Any
    k_norm: Any
    ln1: Any
    ln2: Any


class Qwen3ShardedWeights(NamedTuple):
    embed: Any
    final_norm: Any
    layers: Tuple[Qwen3LayerWeights, ...]


class Qwen3ShardedSpecs(NamedTuple):
    embed: Any
    final_norm: Any
    layer_spec: Qwen3LayerWeights


class Qwen3MtpWeights(NamedTuple):
    qkv: Any
    o: Any
    gate_up: Any
    down: Any
    q_norm: Any
    k_norm: Any
    ln1: Any
    ln2: Any
    enorm: Any
    hnorm: Any
    eh_proj: Any
    final_norm: Any
    embed: Any
    lm_head: Any


@dataclass(frozen=True)
class Qwen3StageDeviceOutput:
    hidden_states: Any
    stage_carry: Any = None
    aux_hidden_states: Any = None


def shard_qwen3_weights(raw_weights: Mapping[str, Any], *, mesh: Any, tp_size: int, num_heads: int, num_kv_heads: int, head_dim: int, layer_range: Optional[Tuple[int, int]] = None, include_embed: bool = True, include_final_norm: bool = True) -> Tuple[Qwen3ShardedWeights, Qwen3ShardedSpecs]:
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import PartitionSpec as P
    tp = max(1, int(tp_size))
    tp_col, tp_row, rep = (P(None, "tp") if tp > 1 else P()), (P("tp", None) if tp > 1 else P()), P()
    to_np = lambda a: np.asarray(jax.device_get(a)) if pd_wire.is_jax_array(a) else np.asarray(a)
    put = lambda a, ps: spmd_mesh.shard_array(jnp.asarray(to_np(a), jnp.bfloat16), mesh, tuple(ps))
    all_layers = list(raw_weights["layers"])
    s, e = layer_range if layer_range is not None else (0, len(all_layers))
    sliced = all_layers[s:e]
    emb_w = put(raw_weights["embed"], rep) if (include_embed and "embed" in raw_weights and raw_weights["embed"] is not None) else None
    fn_w = put(raw_weights["final_norm"], rep) if (include_final_norm and "final_norm" in raw_weights and raw_weights["final_norm"] is not None) else None
    layer_spec = Qwen3LayerWeights(qkv=tp_col, o=tp_row, gate_up=tp_col, down=tp_row, q_norm=rep, k_norm=rep, ln1=rep, ln2=rep)
    sharded_layers: List[Qwen3LayerWeights] = []
    for lw in sliced:
        if type(lw) is Qwen3LayerWeights:
            qkv_v, o_v, gu_v, dn_v, qn_v, kn_v, l1_v, l2_v = lw.qkv, lw.o, lw.gate_up, lw.down, lw.q_norm, lw.k_norm, lw.ln1, lw.ln2
        else:
            qkv_v, o_v, gu_v, dn_v, qn_v, kn_v, l1_v, l2_v = lw["qkv"], lw["o"], lw["gate_up"], lw["down"], lw["q_norm"], lw["k_norm"], lw["ln1"], lw["ln2"]
        sharded_layers.append(Qwen3LayerWeights(
            qkv=put(np.ascontiguousarray(interleave_qkv_for_tp(to_np(qkv_v), num_heads, num_kv_heads, head_dim, tp).T), tp_col),
            o=put(np.ascontiguousarray(to_np(o_v).T), tp_row),
            gate_up=put(np.ascontiguousarray(interleave_gate_up_for_tp(to_np(gu_v), tp).T), tp_col),
            down=put(np.ascontiguousarray(to_np(dn_v).T), tp_row),
            q_norm=put(to_np(qn_v), rep),
            k_norm=put(to_np(kn_v), rep),
            ln1=put(to_np(l1_v), rep),
            ln2=put(to_np(l2_v), rep),
        ))
    return Qwen3ShardedWeights(embed=emb_w, final_norm=fn_w, layers=tuple(sharded_layers)), Qwen3ShardedSpecs(embed=(rep if emb_w is not None else None), final_norm=(rep if fn_w is not None else None), layer_spec=layer_spec)


def _qwen3_qkv(h: Any, lw: Any, cos: Any, sin: Any, qh: int, kvh: int, hd: int, eps: float, jnp: Any, lax: Any) -> Tuple[Any, Any, Any]:
    rows, qd, kvd = int(h.shape[0]), qh * hd, kvh * hd
    rn = lambda x, w: mod_norms.rms_norm(x, w, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
    qkv = jnp.matmul(rn(h, lw.ln1), lw.qkv)
    return (
        mod_rope.apply_rope(rn(qkv[:, :qd].reshape(rows, qh, hd), lw.q_norm), cos, sin, jnp=jnp),
        mod_rope.apply_rope(rn(qkv[:, qd : qd + kvd].reshape(rows, kvh, hd), lw.k_norm), cos, sin, jnp=jnp),
        qkv[:, qd + kvd :].reshape(rows, kvh, hd),
    )


def _qwen3_post_attn(h_in: Any, ao: Any, lw: Any, eps: float, tp_s: int, jax: Any, jnp: Any, lax: Any) -> Any:
    ar = lambda x: (spmd_mesh.tp_row_allreduce(x, "tp") if tp_s > 1 else x).astype(jnp.bfloat16)
    h1 = h_in + ar(jnp.matmul(ao, lw.o))
    gu = jnp.matmul(mod_norms.rms_norm(h1, lw.ln2, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax), lw.gate_up)
    hf = int(gu.shape[-1]) // 2
    return h1 + ar(jnp.matmul((jax.nn.silu(gu[:, :hf]) * gu[:, hf:]).astype(jnp.bfloat16), lw.down))


def _q3_scatter_kv_ring(
    k: Any, v: Any, kv_l: Any, p_init: Any, s_init: Any, v_init: Any, p_pages: Any, cp_s: int, cp_idx: Any, kv_ranks: int, ppr: int, ps: int, kvh: int, hd: int, jnp: Any, lax: Any
) -> Any:
    i32 = jnp.int32
    t_l, total_slots = int(k.shape[0]), ppr * ps
    perm = [(i, (i + 1) % cp_s) for i in range(cp_s)]
    rank_start = (cp_idx * i32(ppr)) if kv_ranks > 1 else i32(0)
    rank_end = rank_start + i32(ppr)
    max_blk_idx = max(0, int(p_pages.shape[1]) - 1)
    kv_flat0 = kv_l[0].reshape(total_slots, kvh, 2, hd)

    def _step(_i: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        kc, vc, pc, sc, vc_m, kv_cur = carry
        merged = jnp.stack([kc, vc], axis=2).astype(kv_cur.dtype)
        blk_t = jnp.clip(pc // i32(ps), 0, max_blk_idx)
        off_t = jnp.clip(pc % i32(ps), 0, max(0, ps - 1))
        g_slot = p_pages[jnp.clip(sc, 0, max(0, int(p_pages.shape[0]) - 1)), blk_t]
        ok = vc_m & (pc >= 0) & (g_slot >= rank_start) & (g_slot < rank_end)
        flat_slot = jnp.where(ok, (g_slot - rank_start) * i32(ps) + off_t, i32(total_slots))
        kv_next = kv_cur.at[flat_slot].set(merged, mode="drop")
        nk, nv, np_, ns, nvm = lax.ppermute((kc, vc, pc, sc, vc_m), "cp", perm)
        return nk, nv, np_, ns, nvm, kv_next

    end_carry = lax.fori_loop(0, cp_s, _step, (k, v, p_init, s_init, v_init, kv_flat0))
    return end_carry[5].reshape(kv_l.shape)


def _q3_cp_paged_attn(
    q: Any, k: Any, v: Any, kv_l: Any, pos_l: Any, sid_l: Any, val_l: Any, p_lens: Any, q_s: Any, q_e: Any, n_real: Any, p_pages: Any,
    cp_s: int, kv_ranks: int, PS: int, kvh: int, qh: int, hd: int, scale: float, use_splash: bool, jax: Any, jnp: Any, lax: Any,
) -> Tuple[Any, Any]:
    i32, f32 = jnp.int32, jnp.float32
    t_l, S_max, P_n, ppr = int(q.shape[0]), int(p_pages.shape[0]), int(p_pages.shape[1]), int(kv_l.shape[1])
    cp_idx = lax.axis_index("cp").astype(i32)
    kv_u = _q3_scatter_kv_ring(k, v, kv_l, pos_l, sid_l, val_l, p_pages, cp_s, cp_idx, kv_ranks, ppr, PS, kvh, hd, jnp, lax)
    kv_5n = kv_u[0].reshape(ppr, PS, kvh, 2, hd)
    kv_lens = jnp.where(jnp.arange(S_max, dtype=i32) < n_real, p_lens + (q_e - q_s), i32(0))
    rank_start = (cp_idx * i32(ppr)) if kv_ranks > 1 else i32(0)
    rank_end = rank_start + i32(ppr)
    n_live_pg = (kv_lens + i32(PS - 1)) // i32(PS)
    live_pg = jnp.any((p_pages >= rank_start) & (p_pages < rank_end) & (jnp.arange(P_n, dtype=i32)[None, :] < n_live_pg[:, None]), axis=1)
    perm = [(i, (i + 1) % cp_s) for i in range(cp_s)]

    def _ring_q_rpa(_: Any) -> Any:
        def _ring_step(_s: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
            qc, pc, sqc, vc, oa, la = carry
            active = jnp.any(vc & live_pg[jnp.clip(sqc, 0, max(1, S_max) - 1)])

            def _do_loc(_x: Any) -> Tuple[Any, Any]:
                so, sl = cp_paged_attn_local(jax, jnp, lax, qc, pc, sqc, vc, kv_5n, p_pages, kv_lens, cp_idx if kv_ranks > 1 else i32(0), blocks_per_rank=ppr, nkv_l=kvh, sm_scale=scale)
                return gqa_rpa.merge_attn_states_jax(oa, la, so, sl)

            no, nl = lax.cond(active, _do_loc, lambda _x: (oa, la), None)
            return lax.ppermute((qc, pc, sqc, vc, no, nl), "cp", perm)

        end = lax.fori_loop(0, cp_s, _ring_step, (q.astype(kv_5n.dtype), pos_l, sid_l, val_l, jnp.zeros((t_l, qh, hd), f32), jnp.full((t_l, qh), -jnp.inf, f32)))
        return jnp.where(val_l[:, None, None], end[4].astype(q.dtype), jnp.zeros_like(q)).reshape(t_l, qh * hd).astype(jnp.bfloat16)

    if use_splash:
        ao = lax.cond(~jnp.any(p_lens > 0), lambda _x: gqa_rpa.splash_ring_causal_cp(jnp, lax, q, k, v, pos_l, sid_l, val_l, cp_axis="cp", cp_size=cp_s).reshape(t_l, qh * hd).astype(jnp.bfloat16), _ring_q_rpa, None)
    else:
        ao = _ring_q_rpa(None)
    return ao, kv_u


def _q3_plan_chunks(cu_q: Sequence[int], seq_lens: Sequence[int], q_chunk: int, s_max: int) -> Tuple[Tuple[Tuple[int, int, int, int, bool], ...], ...]:
    n_seq = max(1, len(cu_q) - 1)
    done, s_len, chunks = [0] * n_seq, [int(cu_q[s + 1]) - int(cu_q[s]) for s in range(n_seq)], []
    while True:
        items, tok_cnt = [], 0
        for s in range(n_seq):
            rem = s_len[s] - done[s]
            if rem <= 0:
                continue
            avail = q_chunk - tok_cnt
            if avail <= 0 or len(items) >= s_max:
                break
            take = min(rem, avail)
            lo, kv_off = int(cu_q[s]) + done[s], int(seq_lens[s]) + done[s]
            done[s] += take
            tok_cnt += take
            items.append((s, lo, take, kv_off, done[s] == s_len[s]))
            if tok_cnt >= q_chunk or len(items) >= s_max:
                break
        if not items:
            break
        chunks.append(tuple(items))
    return tuple(chunks)


class Qwen3SpmdEngine:
    def __init__(self, m_cfg: Qwen3Config, raw_weights: Mapping[str, Any], cfg_map: Optional[Mapping[str, Any]] = None, *, devices: Optional[Sequence[Any]] = None, pages_per_rank: int = 32, page_size: int = 16, compile_cache: Any = None, aot_dispatcher: Any = None) -> None:
        self.m_cfg, self.cfg_map, self.page_size, self.pages_per_rank = m_cfg, dict(cfg_map or {}), int(page_size), int(pages_per_rank)
        devs = list(devices) if devices is not None else (spmd_mesh.select_worker_devices(require_worker_jax("qwen3_runner", "init").devices(), self.cfg_map) if ("device_indices" in self.cfg_map and self.cfg_map["device_indices"] is not None) else None)
        self.plan, self.capture_indices = resolve_qwen3_spmd(self.cfg_map, visible_devices=(len(devs) if devs else None), num_layers=m_cfg.num_layers), _capture_indices(self.cfg_map, m_cfg.num_layers)
        self.step_exec = SpmdStepExecutor(self.plan, self.cfg_map, devices=devs, compile_cache_mgr=compile_cache, aot_dispatcher=aot_dispatcher)
        self.compile_cache, self.aot, self.prefill_mesh, self.decode_mesh = self.step_exec.compile_cache, self.step_exec.aot, self.step_exec.prefill_mesh, self.step_exec.decode_mesh
        ss_v, rw_v = int((self.cfg_map["state_slots"] if "state_slots" in self.cfg_map else 64) or 64), int((self.cfg_map["spec_row_width"] if "spec_row_width" in self.cfg_map else 1) or 1)
        self.token_substitutor = async_chain.AsyncTokenSubstitutor.create(self.cfg_map, capacity=ss_v, row_width=rw_v)
        self.future_token_map, mc = None, self.plan.mode
        self.layer_offset, self.num_layers_local = (self.plan.layer_range[0], self.plan.layer_range[1] - self.plan.layer_range[0]) if self.plan.layer_range else (0, m_cfg.num_layers)
        self.capture_indices = tuple(i for i in self.capture_indices if self.layer_offset <= i < self.layer_offset + self.num_layers_local)
        sh_kw = dict(num_heads=m_cfg.num_heads, num_kv_heads=m_cfg.num_kv_heads, head_dim=m_cfg.head_dim, layer_range=self.plan.layer_range, include_embed=self.plan.is_first_stage, include_final_norm=self.plan.is_last_stage)
        self.pre_w, self.pre_specs = shard_qwen3_weights(raw_weights, mesh=self.prefill_mesh, tp_size=mc.prefill_tp_size, **sh_kw)
        self.dec_w, self.dec_specs = (self.pre_w, self.pre_specs) if (mc.prefill_mesh_shape == mc.decode_mesh_shape and mc.prefill_tp_size == mc.decode_tp_size == 1) else shard_qwen3_weights(raw_weights, mesh=self.decode_mesh, tp_size=mc.decode_tp_size, **sh_kw)
        kv_ranks, nb_cfg = (max(mc.decode_dp_size, mc.prefill_cp_size) if (mc.uses_dp or mc.uses_cp) else 1), (self.cfg_map["num_blocks"] if "num_blocks" in self.cfg_map else None)
        self.kv_pool = SpmdKvPool(self.num_layers_local, kv_ranks, self.pages_per_rank, self.page_size, m_cfg.num_kv_heads, m_cfg.head_dim, self.decode_mesh if mc.uses_dp else self.prefill_mesh, outer_axis=("dp" if mc.uses_dp else ("cp" if mc.uses_cp else None)), tp_axis=("tp" if (mc.decode_tp_size > 1 or mc.prefill_tp_size > 1) else None), tp_size=max(mc.decode_tp_size, mc.prefill_tp_size), num_pages=(int(nb_cfg) if nb_cfg is not None else None))
        raw_ml = (self.cfg_map["max_model_len"] if "max_model_len" in self.cfg_map else None) or (self.cfg_map["max_seq_len"] if "max_seq_len" in self.cfg_map else None)
        max_len = max(1, int(raw_ml) if raw_ml else int(m_cfg.max_position_embeddings))
        raw_pps, dp = (self.cfg_map["decode_pages_per_seq"] if "decode_pages_per_seq" in self.cfg_map else None), max(1, mc.decode_dp_size)
        nb_cap = int(self.kv_pool.num_pages)
        self.pages_per_seq = int(raw_pps) if raw_pps is not None else compute_p_max(max_len, self.page_size, kv_num_blocks=nb_cap, align=(4 if nb_cap >= 4 else 1), min_blocks_to_cap=(1 if nb_cap < 128 else 128))
        raw_s = self.cfg_map["prefill_seq_capacity"] if "prefill_seq_capacity" in self.cfg_map else None
        self.seq_capacity = max(1, int(raw_s) if raw_s is not None else max(DEFAULT_S_MAX, max(self.plan.decode_buckets)))
        qb, max_seqs = tuple(int(b) for b in self.plan.prefill_token_buckets), int((self.cfg_map["max_num_seqs"] if "max_num_seqs" in self.cfg_map else 0) or 0)
        self.q_chunk = max(qb)
        self.prefill_contract = PrefillContractSpec(q_buckets=qb, q_chunk=self.q_chunk, p_max=self.pages_per_seq, s_max=self.seq_capacity, page_size=self.page_size, cp_size=max(1, mc.prefill_cp_size), tp_size=max(1, mc.prefill_tp_size), assert_no_runtime_compile=bool(self.cfg_map["assert_no_runtime_compile"] if "assert_no_runtime_compile" in self.cfg_map else True))
        self._assert_no_runtime_compile = bool(self.prefill_contract.assert_no_runtime_compile)
        self._guard_armed, self._last_guard_report = False, None
        b_src = list(self.plan.decode_buckets) + ([max_seqs] if max_seqs > 0 else [])
        self.r_buckets, self._pre_fns, self._dec_fns = tuple(sorted({max(1, (int(b) + dp - 1) // dp) for b in b_src})), {}, {}
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(aot_dispatcher=self.aot, compile_cache_mgr=self.compile_cache, label="qwen3")
        self._layer_groups = self.layer_groups = layer_compile.plan_layer_groups(("gqa",) * self.num_layers_local)

    def _ensure_kv_phase(self, phase: str) -> None:
        mc = self.plan.mode
        self.kv_pool.remap_to_mesh(self.prefill_mesh if phase == "prefill" else self.decode_mesh, outer_axis=(("cp" if mc.uses_cp else None) if phase == "prefill" else ("dp" if mc.uses_dp else None)), tp_axis=("tp" if (mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size) > 1 else None))

    def ensure_future_map(self) -> Any:
        if self.future_token_map is None:
            import jax.numpy as jnp
            self.future_token_map = spmd_mesh.shard_array(jnp.zeros((self.token_substitutor.layout.map_size,), jnp.int32), self.decode_mesh, ())
        return self.future_token_map

    def update_future_map(self, slot_indices: Any, tokens_or_rows: Any, valid_mask: Any = None) -> Any:
        import numpy as np

        nd = len(tokens_or_rows.shape) if pd_wire.is_jax_array(tokens_or_rows) else np.asarray(tokens_or_rows).ndim
        self.future_token_map = (async_chain.update_future_token_map_rows if nd == 2 else async_chain.update_future_token_ids_map)(self.ensure_future_map(), slot_indices, tokens_or_rows, valid_mask)
        return self.future_token_map

    def _phase_geom(self, tp_s: int, return_aux: bool) -> Tuple[int, int, int, float, float, float, List[int]]:
        c = self.m_cfg
        return c.num_heads // tp_s, c.num_kv_heads // tp_s, c.head_dim, c.rms_norm_eps, c.rope_theta, 1.0 / math.sqrt(c.head_dim), ([i for i in range(self.num_layers_local) if (self.layer_offset + i) in set(self.capture_indices)] if return_aux else [])

    def _run_prefill_embed(self, bucket: int, tok_d: Any, carry_d: Any) -> Tuple[Any, Any, Any]:
        import jax, jax.numpy as jnp
        from jax.sharding import PartitionSpec as P
        cp_s, hd, theta, is_first = self.plan.mode.prefill_cp_size, self.m_cfg.head_dim, self.m_cfg.rope_theta, self.plan.is_first_stage
        rep, tok_sp = P(), (P("cp", None) if cp_s > 1 else P())
        ekey = ("prefill_embed", int(bucket), cp_s, is_first)

        def _build() -> Callable[..., Any]:
            if is_first:
                def _emb(tok_m: Any, _carry: Any, emb_w: Any) -> Tuple[Any, Any, Any]:
                    cos, sin = mod_rope.rope_cos_sin(tok_m[:, 1], hd, theta, out_dtype=jnp.bfloat16, jnp=jnp)
                    return emb_w[tok_m[:, 0]], cos, sin
                return spmd_mesh.shard_map_compat(jax, _emb, mesh=self.prefill_mesh, in_specs=(tok_sp, rep, rep), out_specs=(tok_sp, tok_sp, tok_sp))

            def _carry_fn(tok_m: Any, carry_l: Any) -> Tuple[Any, Any, Any]:
                cos, sin = mod_rope.rope_cos_sin(tok_m[:, 1], hd, theta, out_dtype=jnp.bfloat16, jnp=jnp)
                return carry_l, cos, sin
            return spmd_mesh.shard_map_compat(jax, _carry_fn, mesh=self.prefill_mesh, in_specs=(tok_sp, tok_sp), out_specs=(tok_sp, tok_sp, tok_sp))

        self._layer_exec.get_or_build(ekey, _build)
        args = (tok_d, carry_d, self.pre_w.embed) if is_first else (tok_d, carry_d)
        return self._layer_exec.call_executable(ekey, args, aot_head=((tok_d, carry_d) if is_first else None), aot_stable=(self.pre_w.embed if is_first else None), aot_tail=(() if is_first else None))

    def _build_prefill_layer(self, bucket: int) -> Callable[..., Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        from jax.sharding import PartitionSpec as P
        mc, PS, S_max = self.plan.mode, self.page_size, self.seq_capacity
        cp_s, tp_s, kv_ranks = mc.prefill_cp_size, mc.prefill_tp_size, self.kv_pool.physical_ranks
        qh, kvh, hd, eps, _, scale, _ = self._phase_geom(tp_s, False)
        rep, tok_sp, kv_sp = P(), (P("cp", None) if cp_s > 1 else P()), self.kv_pool.pspec
        use_splash = str(jax.default_backend()) == "tpu" and hd % 128 == 0 and (bucket // cp_s) >= 128 and (bucket // cp_s) % 128 == 0
        rpa_fn = gqa_rpa.resolve_rpa_fn(head_dim=hd) if (hd % 128 == 0 and PS % 16 == 0) else gqa_rpa.rpa_paged_attention_jax

        def _layer(h_in: Any, kv_l: Any, lw: Any, cos: Any, sin: Any, tok_m: Any, pref_m: Any) -> Tuple[Any, Any]:
            pos_l, sid_l, val_l = tok_m[:, 1], tok_m[:, 2], tok_m[:, 3] != 0
            p_lens, q_s, q_e, n_real, p_pages = pref_m[:, 1], pref_m[:, 2], pref_m[:, 3], pref_m[0, 4], pref_m[:, 5:]
            t_l = int(pos_l.shape[0])
            q, k, v = _qwen3_qkv(h_in, lw, cos, sin, qh, kvh, hd, eps, jnp, lax)
            if cp_s <= 1:
                kv_lens = jnp.where(jnp.arange(S_max, dtype=jnp.int32) < n_real, p_lens + (q_e - q_s), jnp.int32(0))
                cu_q_s = jnp.concatenate([q_s[:1], q_e])
                dist = jnp.asarray([jnp.int32(0), jnp.int32(0), n_real], jnp.int32)
                ao_r, kv5 = rpa_fn(q, k, v, kv_l[0].reshape(int(kv_l.shape[1]), PS, kvh, 2, hd), kv_lens, p_pages.reshape(-1), cu_q_s, dist, use_causal_mask=True, update_kv_cache=True, sm_scale=scale)
                ao, kv_u = ao_r.reshape(t_l, qh * hd).astype(jnp.bfloat16), kv5.reshape(kv_l.shape)
            else:
                ao, kv_u = _q3_cp_paged_attn(q, k, v, kv_l, pos_l, sid_l, val_l, p_lens, q_s, q_e, n_real, p_pages, cp_s, kv_ranks, PS, kvh, qh, hd, scale, use_splash, jax, jnp, lax)
            return _qwen3_post_attn(h_in, ao, lw, eps, tp_s, jax, jnp, lax), kv_u

        return spmd_mesh.shard_map_compat(jax, _layer, mesh=self.prefill_mesh, in_specs=(tok_sp, kv_sp, self.pre_specs.layer_spec, tok_sp, tok_sp, tok_sp, rep), out_specs=(tok_sp, kv_sp))

    def _run_phase_final(self, phase: str, bucket: int, h: Any, idx_d: Any, aux_list: Tuple[Any, ...], *, last_only: bool = False) -> Tuple[Any, Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        from jax.sharding import PartitionSpec as P
        is_pre = phase == "prefill"
        par_s, fn_w = (self.plan.mode.prefill_cp_size if is_pre else self.plan.mode.decode_dp_size), (self.pre_w if is_pre else self.dec_w).final_norm
        eps, has_fn, n_aux = self.m_cfg.rms_norm_eps, bool(self.plan.is_last_stage and fn_w is not None), len(aux_list)
        use_lo = bool(is_pre and last_only)
        fkey = (f"{phase}_final", int(bucket), par_s, n_aux, has_fn, use_lo, int(self.seq_capacity) if use_lo else 0)

        def _build() -> Callable[..., Any]:
            if is_pre:
                tok_sp, rep = (P("cp", None) if par_s > 1 else P()), P()
                out_h_sp = rep if use_lo else tok_sp
                out_sp = (out_h_sp, rep if use_lo else tok_sp) if n_aux > 0 else out_h_sp
                in_sp = (tok_sp, rep) + ((rep,) if has_fn else ()) + (tok_sp,) * n_aux

                def _pre_fn(h_in: Any, lt_ix: Any, *rest: Any) -> Any:
                    w_fn, ax = (rest[0], rest[1:]) if has_fn else (None, rest)
                    if use_lo:
                        t_loc, rk = int(h_in.shape[0]), (lax.axis_index("cp") if par_s > 1 else jnp.int32(0))
                        loc_ix = lt_ix - rk * jnp.int32(t_loc)
                        v_m = (lt_ix >= 0) & (loc_ix >= 0) & (loc_ix < t_loc)
                        sf = jnp.where(v_m, loc_ix, 0)
                        ph = lax.psum(jnp.where(v_m[:, None], h_in[sf], jnp.zeros_like(h_in[sf])), "cp") if par_s > 1 else jnp.where(v_m[:, None], h_in[sf], jnp.zeros_like(h_in[sf]))
                        hn = mod_norms.rms_norm(ph, w_fn, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax) if has_fn else ph
                        if n_aux == 0: return hn
                        ac = jnp.concatenate(ax, axis=-1)
                        pa = jnp.where(v_m[:, None], ac[sf], jnp.zeros_like(ac[sf]))
                        return hn, (lax.psum(pa, "cp") if par_s > 1 else pa)
                    hn = mod_norms.rms_norm(h_in, w_fn, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax) if has_fn else h_in
                    return (hn, jnp.concatenate(ax, axis=-1)) if n_aux > 0 else hn

                return spmd_mesh.shard_map_compat(jax, _pre_fn, mesh=self.prefill_mesh, in_specs=in_sp, out_specs=out_sp)

            def _dec_post(ho: Any, ix: Any, ax: Tuple[Any, ...]) -> Any:
                ho = ho[ix] if par_s > 1 else ho
                return ho if n_aux == 0 else (ho, (jnp.concatenate(ax, axis=-1)[ix] if par_s > 1 else jnp.concatenate(ax, axis=-1)))

            if has_fn:
                return lambda h_in, ix, w_fn, *ax: _dec_post(mod_norms.rms_norm(h_in, w_fn, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax), ix, ax)
            return lambda h_in, ix, *ax: _dec_post(h_in, ix, ax)

        self._layer_exec.get_or_build(fkey, _build)
        out = self._layer_exec.call_executable(fkey, (h, idx_d, fn_w, *aux_list) if has_fn else (h, idx_d, *aux_list), aot_head=((h, idx_d) if has_fn else None), aot_stable=(fn_w if has_fn else None), aot_tail=(aux_list if has_fn else None))
        return (out, None) if n_aux == 0 else out

    def _run_decode_embed(self, rb: int, tok_d: Any, pos_d: Any, fmap: Any, carry_d: Any) -> Tuple[Any, Any, Any]:
        import jax, jax.numpy as jnp
        from jax.sharding import PartitionSpec as P
        dp_s, hd, theta, is_first, sub_on = self.plan.mode.decode_dp_size, self.m_cfg.head_dim, self.m_cfg.rope_theta, self.plan.is_first_stage, self.token_substitutor.enabled
        rep, dp_v, dp_m = P(), (P("dp") if dp_s > 1 else P()), (P("dp", None) if dp_s > 1 else P())
        ekey = ("decode_embed", int(rb), dp_s, is_first, sub_on)

        def _build() -> Callable[..., Any]:
            if is_first:
                def _emb(tok_r: Any, pos_r: Any, fm: Any, _carry: Any, emb_w: Any) -> Tuple[Any, Any, Any]:
                    tr = async_chain.resolve_future_token_ids(tok_r, fm) if sub_on else tok_r
                    cos, sin = mod_rope.rope_cos_sin(pos_r, hd, theta, out_dtype=jnp.bfloat16, jnp=jnp)
                    return emb_w[tr], cos, sin
                return spmd_mesh.shard_map_compat(jax, _emb, mesh=self.decode_mesh, in_specs=(dp_v, dp_v, rep, rep, rep), out_specs=(dp_m, dp_m, dp_m))

            def _carry_fn(_tok_r: Any, pos_r: Any, _fm: Any, carry_r: Any) -> Tuple[Any, Any, Any]:
                cos, sin = mod_rope.rope_cos_sin(pos_r, hd, theta, out_dtype=jnp.bfloat16, jnp=jnp)
                return carry_r, cos, sin
            return spmd_mesh.shard_map_compat(jax, _carry_fn, mesh=self.decode_mesh, in_specs=(dp_v, dp_v, rep, dp_m), out_specs=(dp_m, dp_m, dp_m))

        self._layer_exec.get_or_build(ekey, _build)
        args = (tok_d, pos_d, fmap, carry_d, self.dec_w.embed) if is_first else (tok_d, pos_d, fmap, carry_d)
        return self._layer_exec.call_executable(ekey, args, aot_head=((tok_d, pos_d, fmap, carry_d) if is_first else None), aot_stable=(self.dec_w.embed if is_first else None), aot_tail=(() if is_first else None))

    def _build_decode_layer(self, rb: int) -> Callable[..., Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        from jax.sharding import PartitionSpec as P
        R, PS, dp_s, tp_s = int(rb), self.page_size, self.plan.mode.decode_dp_size, self.plan.mode.decode_tp_size
        qh, kvh, hd, eps, _, scale, _ = self._phase_geom(tp_s, False)
        dp_v, dp_m, kv_sp = (P("dp") if dp_s > 1 else P()), (P("dp", None) if dp_s > 1 else P()), self.kv_pool.pspec
        rpa_fn = gqa_rpa.resolve_rpa_fn(head_dim=hd) if (hd % 128 == 0 and PS % 16 == 0) else gqa_rpa.rpa_paged_attention_jax

        def _layer(h_in: Any, kv_l: Any, lw: Any, cos: Any, sin: Any, kvl_r: Any, val_r: Any, pi_r: Any) -> Tuple[Any, Any]:
            n_ok = jnp.sum(val_r.astype(jnp.int32))
            kvl_s, pi_f, cu_r, dist = jnp.where(val_r, kvl_r, jnp.int32(0)), pi_r.reshape(-1), jnp.arange(R + 1, dtype=jnp.int32), jnp.stack([n_ok, n_ok, n_ok])
            q, k, v = _qwen3_qkv(h_in, lw, cos, sin, qh, kvh, hd, eps, jnp, lax)
            ao, kv5 = rpa_fn(q, k, v, kv_l[0].reshape(int(kv_l.shape[1]), PS, kvh, 2, hd), kvl_s, pi_f, cu_r, dist, use_causal_mask=True, update_kv_cache=True, sm_scale=scale)
            return _qwen3_post_attn(h_in, ao.reshape(R, qh * hd), lw, eps, tp_s, jax, jnp, lax), kv5.reshape(kv_l.shape)

        return spmd_mesh.shard_map_compat(jax, _layer, mesh=self.decode_mesh, in_specs=(dp_m, kv_sp, self.dec_specs.layer_spec, dp_m, dp_m, dp_v, dp_v, dp_m), out_specs=(dp_m, kv_sp))

    def _prefill_single(self, token_ids: Sequence[int], positions: Sequence[int], cu_q: Sequence[int], seq_lens: Sequence[int], block_tables: Sequence[Sequence[int]], num_seqs: int, *, slot_indices: Optional[Sequence[int]] = None, carry_hidden: Any = None, return_aux: bool = False, last_only: bool = False, last_tok_idx: Optional[Sequence[int]] = None, crop_to_actual: bool = True) -> Any:
        import jax, jax.numpy as jnp, numpy as np
        self._ensure_kv_phase("prefill")
        mc = self.plan.mode
        cp_s, tp_s, tot = mc.prefill_cp_size, mc.prefill_tp_size, len(token_ids)
        bucket = self.prefill_contract.pick_bucket(tot, align=cp_s)
        seq_ranks, loc_bt = self.kv_pool.assign_seq_pages(block_tables, slot_indices, batch_bucket=max(num_seqs, self.kv_pool.num_ranks))
        tok_lin, pref_mat = np.zeros((bucket, 4), np.int32), np.zeros((self.seq_capacity, 5 + self.pages_per_seq), np.int32)
        pref_mat[0, 4] = int(num_seqs)
        for i in range(num_seqs):
            q_i = int(cu_q[i + 1]) - int(cu_q[i])
            if (int(seq_lens[i]) + q_i + self.page_size - 1) // self.page_size > self.pages_per_seq:
                raise ValueError(f"prefill seq {i} pages exceeds pinned P_max={self.pages_per_seq}")
            pref_mat[i, 0], pref_mat[i, 1], pref_mat[i, 2], pref_mat[i, 3] = int(seq_ranks[i]), int(seq_lens[i]), int(cu_q[i]), int(cu_q[i + 1])
            p_base = (int(seq_ranks[i]) * self.pages_per_rank) if self.kv_pool.physical_ranks > 1 else 0
            pref_mat[i, 5 : 5 + min(self.pages_per_seq, len(loc_bt[i]))] = [p_base + int(p) for p in loc_bt[i][: self.pages_per_seq]]
            for j in range(int(cu_q[i]), int(cu_q[i + 1])):
                tok_lin[j] = (int(token_ids[j]), int(positions[j]), i, 1)
        for i in range(num_seqs, self.seq_capacity):
            pref_mat[i, 2] = pref_mat[i, 3] = int(cu_q[num_seqs]) if num_seqs < len(cu_q) else tot
        rep_sh, tok_sp = spmd_mesh.make_sharding(self.prefill_mesh, ()), spmd_mesh.make_sharding(self.prefill_mesh, ("cp", None) if cp_s > 1 else ())
        if carry_hidden is not None and not self.plan.is_first_stage:
            ca = jnp.asarray(carry_hidden, jnp.bfloat16)
            carry_d = jax.device_put(jnp.pad(ca, ((0, bucket - int(ca.shape[0])), (0, 0))) if int(ca.shape[0]) < bucket else ca[:bucket], tok_sp)
        else:
            carry_d = jax.device_put(jnp.zeros((1,), jnp.bfloat16), rep_sh)
        tok_d, pref_d = jax.device_put(tok_lin, tok_sp), jax.device_put(pref_mat, rep_sh)
        lt_arr = np.full((self.seq_capacity,), -1, np.int32)
        if last_tok_idx is not None:
            src_lt = np.asarray(list(last_tok_idx), np.int32).reshape(-1)[: self.seq_capacity]
            lt_arr[: len(src_lt)] = src_lt
        elif last_only:
            lt_arr[: min(self.seq_capacity, num_seqs)] = [int(cu_q[i + 1]) - 1 for i in range(min(self.seq_capacity, num_seqs))]
        lt_d = jax.device_put(lt_arr, rep_sh)
        h, cos, sin = self._run_prefill_embed(bucket, tok_d, carry_d)
        cap_local = self._phase_geom(tp_s, return_aux)[6]
        bkey = (int(bucket), cp_s, tp_s)
        h, aux_map = self._layer_exec.run_groups(
            h, self._layer_groups, phase="prefill", bucket_key=bkey,
            get_group_weights=lambda g: self.pre_w.layers[g.layer_indices[0]], get_group_state=lambda g: self.kv_pool.layers[g.layer_indices[0]],
            set_group_state=lambda g, st: self.kv_pool.replace_layer(g.layer_indices[0], st), build_group_fn=lambda _g: self._build_prefill_layer(bucket),
            shared_args=(cos, sin, tok_d, pref_d), donate_argnums=(1,), aux_layers=cap_local,
        )
        if self._layer_groups:
            lk = ("prefill", self._layer_groups[0].sig, bkey)
            self._pre_fns[lk] = self._layer_exec._jitted[lk]
        ho, ao = self._run_phase_final("prefill", bucket, h, lt_d, tuple(aux_map[i] for i in cap_local), last_only=last_only)
        exp_rows = (len(last_tok_idx) if last_tok_idx is not None else num_seqs) if last_only else tot
        if crop_to_actual and int(ho.shape[0]) > exp_rows:
            ho = jax.device_put(spmd_mesh.to_host_np(jax, ho)[:exp_rows], rep_sh)
            ao = jax.device_put(spmd_mesh.to_host_np(jax, ao)[:exp_rows], rep_sh) if (return_aux and ao is not None) else ao
        return (ho, ao) if return_aux else ho

    def prefill(self, token_ids: Sequence[int], positions: Sequence[int], cu_q: Sequence[int], seq_lens: Sequence[int], block_tables: Sequence[Sequence[int]], num_seqs: int, *, slot_indices: Optional[Sequence[int]] = None, carry_hidden: Any = None, return_aux: bool = False, last_only: bool = False, last_tok_idx: Optional[Sequence[int]] = None, crop_to_actual: bool = True) -> Any:
        jax = require_worker_jax("qwen3_runner", "prefill")
        guard = ZeroRecompileGuard(jax, layer_exec=self._layer_exec, strict=True, label="qwen3.prefill") if self._guard_armed else None
        try:
            with guard if guard is not None else contextlib.nullcontext():
                tot = len(token_ids)
                if tot <= self.q_chunk and num_seqs <= self.seq_capacity:
                    return self._prefill_single(token_ids, positions, cu_q, seq_lens, block_tables, num_seqs, slot_indices=slot_indices, carry_hidden=carry_hidden, return_aux=return_aux, last_only=last_only, last_tok_idx=last_tok_idx, crop_to_actual=crop_to_actual)
                import numpy as np
                chunks = _q3_plan_chunks(cu_q, seq_lens, self.q_chunk, self.seq_capacity)
                seq_h, seq_a, last_h, last_a = [[] for _ in range(num_seqs)], [[] for _ in range(num_seqs)], [None] * num_seqs, [None] * num_seqs
                for items in chunks:
                    c_toks, c_pos, c_cu, c_slens, c_bts, c_slots, c_lt = [], [], [0], [], [], [], []
                    for s_ix, lo, take, kv_off, _ in items:
                        c_toks.extend(token_ids[lo : lo + take])
                        c_pos.extend(positions[lo : lo + take])
                        c_slens.append(kv_off)
                        c_cu.append(len(c_toks))
                        c_bts.append(block_tables[s_ix])
                        c_slots.append(slot_indices[s_ix] if slot_indices is not None else s_ix)
                        c_lt.append(len(c_toks) - 1)
                    res = self._prefill_single(c_toks, c_pos, c_cu, c_slens, c_bts, len(items), slot_indices=c_slots, carry_hidden=carry_hidden, return_aux=return_aux, last_only=last_only, last_tok_idx=(c_lt if last_only else None), crop_to_actual=False)
                    hc, ac = res if return_aux else (res, None)
                    hh, ah = spmd_mesh.to_host_np(jax, hc), (spmd_mesh.to_host_np(jax, ac) if ac is not None else None)
                    for j, (s_ix, _lo, _tk, _kv, is_fin) in enumerate(items):
                        if last_only:
                            if is_fin:
                                last_h[s_ix] = hh[j : j + 1]
                                if ah is not None:
                                    last_a[s_ix] = ah[j : j + 1]
                        else:
                            seq_h[s_ix].append(hh[c_cu[j] : c_cu[j + 1]])
                            if ah is not None:
                                seq_a[s_ix].append(ah[c_cu[j] : c_cu[j + 1]])
                h_np = np.concatenate([x for x in last_h if x is not None], axis=0) if last_only else np.concatenate([np.concatenate(p, axis=0) for p in seq_h if p], axis=0)
                a_np = (lambda p: np.concatenate(p, axis=0) if p else None)([x for x in last_a if x is not None] if last_only else [np.concatenate(p, axis=0) for p in seq_a if p]) if return_aux else None
                rep_sh = spmd_mesh.make_sharding(self.prefill_mesh, ())
                ho, ao = jax.device_put(h_np, rep_sh), (jax.device_put(a_np, rep_sh) if a_np is not None else None)
                return (ho, ao) if return_aux else ho
        finally:
            if guard is not None:
                self._last_guard_report = guard.report

    def decode(self, token_ids: Sequence[int], positions: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], num_seqs: int, *, slot_indices: Optional[Sequence[int]] = None, carry_hidden: Any = None, return_aux: bool = False, crop_to_actual: bool = True) -> Any:
        import jax, jax.numpy as jnp, numpy as np
        guard = ZeroRecompileGuard(jax, layer_exec=self._layer_exec, strict=True, label="qwen3.decode") if self._guard_armed else None
        try:
            with guard if guard is not None else contextlib.nullcontext():
                self._ensure_kv_phase("decode")
                dp_s, tp_s = self.plan.mode.decode_dp_size, self.plan.mode.decode_tp_size
                seq_ranks, loc_bt = self.kv_pool.assign_seq_pages(block_tables, slot_indices, batch_bucket=max(num_seqs, self.kv_pool.num_ranks))
                counts = [sum(1 for r in seq_ranks if r % dp_s == k) for k in range(dp_s)]
                if (rb := next((b for b in self.r_buckets if b >= (need_r := max(1, max(counts) if counts else 1))), None)) is None:
                    if self._guard_armed: raise async_chain.PreEnqueueError(f"Qwen3SpmdEngine decode rows/rank={need_r} exceeds r_buckets={self.r_buckets}")
                    rb = 1 << (need_r - 1).bit_length()
                tot = dp_s * rb
                tok_b, pos_b, kvl_b, unp = (np.zeros((tot,), np.int32) for _ in range(4))
                val_b, pi_b, fill = np.zeros((tot,), np.bool_), np.zeros((tot, self.pages_per_seq), np.int32), [0] * dp_s
                for i in range(num_seqs):
                    r = int(seq_ranks[i]) if dp_s > 1 else 0
                    fl, fill[r] = r * rb + fill[r], fill[r] + 1
                    tok_b[fl], pos_b[fl], kvl_b[fl], val_b[fl], unp[i] = int(token_ids[i]), int(positions[i]), int(kv_lens[i]), True, fl
                    pi_b[fl, : min(self.pages_per_seq, len(loc_bt[i]))] = loc_bt[i][: self.pages_per_seq]
                rep_sh, dp_v, dp_m = spmd_mesh.make_sharding(self.decode_mesh, ()), spmd_mesh.make_sharding(self.decode_mesh, ("dp",) if dp_s > 1 else ()), spmd_mesh.make_sharding(self.decode_mesh, ("dp", None) if dp_s > 1 else ())
                fmap = self.ensure_future_map() if self.token_substitutor.enabled else jax.device_put(jnp.zeros((1,), jnp.int32), rep_sh)
                carry_d = jax.device_put(jnp.zeros((tot, self.m_cfg.hidden_size), jnp.bfloat16).at[jnp.asarray(unp[:num_seqs], jnp.int32)].set(jnp.asarray(carry_hidden, jnp.bfloat16)[:num_seqs]), dp_m) if (carry_hidden is not None and not self.plan.is_first_stage) else jax.device_put(jnp.zeros((1,), jnp.bfloat16), rep_sh)
                tok_d, pos_d, kvl_d, val_d, pi_d, unp_d = jax.device_put(tok_b, dp_v), jax.device_put(pos_b, dp_v), jax.device_put(kvl_b, dp_v), jax.device_put(val_b, dp_v), jax.device_put(pi_b, dp_m), jax.device_put(unp, rep_sh)
                h, cos, sin = self._run_decode_embed(rb, tok_d, pos_d, fmap, carry_d)
                cap_local = self._phase_geom(tp_s, return_aux)[6]
                bkey = (int(rb), dp_s, tp_s)
                h, aux_map = self._layer_exec.run_groups(
                    h, self._layer_groups, phase="decode", bucket_key=bkey,
                    get_group_weights=lambda g: self.dec_w.layers[g.layer_indices[0]], get_group_state=lambda g: self.kv_pool.layers[g.layer_indices[0]],
                    set_group_state=lambda g, st: self.kv_pool.replace_layer(g.layer_indices[0], st), build_group_fn=lambda _g: self._build_decode_layer(rb),
                    shared_args=(cos, sin, kvl_d, val_d, pi_d), donate_argnums=(1,), aux_layers=cap_local,
                )
                if self._layer_groups:
                    lk = ("decode", self._layer_groups[0].sig, bkey)
                    self._dec_fns[lk] = self._layer_exec._jitted[lk]
                ho, ao = self._run_phase_final("decode", rb, h, unp_d, tuple(aux_map[i] for i in cap_local))
                if crop_to_actual and int(ho.shape[0]) > num_seqs:
                    ho = jax.device_put(spmd_mesh.to_host_np(jax, ho)[:num_seqs], rep_sh)
                    ao = jax.device_put(spmd_mesh.to_host_np(jax, ao)[:num_seqs], rep_sh) if (return_aux and ao is not None) else ao
                return (ho, ao) if return_aux else ho
        finally:
            if guard is not None:
                self._last_guard_report = guard.report

    def warmup(self) -> None:
        self._guard_armed = False
        nc = 2 if self.aot else 1
        aux_vars = (False, True) if self.capture_indices else (False,)
        cp_s, pad_pg = max(1, self.plan.mode.prefill_cp_size), max(0, self.kv_pool.pages_per_rank - 1)
        p_bks = [int(b) for b in self.plan.prefill_token_buckets if int(b) >= cp_s and int(b) % cp_s == 0] or [self.prefill_contract.pick_bucket(1, align=cp_s)]
        import jax.numpy as jnp
        def _warm_mv() -> None:
            if self.kv_pool.num_ranks > 1:
                self.kv_pool.assign_seq_pages([[pad_pg]], [0], batch_bucket=self.kv_pool.num_ranks)
                self.kv_pool._seq_rank_by_root.pop(pad_pg, None)
                self.kv_pool.assign_seq_pages([[pad_pg]], [1], batch_bucket=self.kv_pool.num_ranks)
                self.kv_pool.free_blocks([pad_pg])

        try:
            self._ensure_kv_phase("prefill")
            _warm_mv()
            for b in p_bks:
                c_p = None if self.plan.is_first_stage else jnp.zeros((b, self.m_cfg.hidden_size), jnp.bfloat16)
                for ra in aux_vars:
                    for lo in (False, True):
                        for _ in range(nc):
                            self.prefill([0] * b, list(range(b)), [0, b], [0], [[pad_pg]], 1, carry_hidden=c_p, return_aux=ra, last_only=lo, crop_to_actual=False)
            self._ensure_kv_phase("decode")
            _warm_mv()
            for rb in self.r_buckets:
                c_d = None if self.plan.is_first_stage else jnp.zeros((rb, self.m_cfg.hidden_size), jnp.bfloat16)
                for ra in aux_vars:
                    for _ in range(nc):
                        out_d = self.decode([0] * rb, [0] * rb, [1] * rb, [[pad_pg]] * rb, rb, slot_indices=[0] * rb, carry_hidden=c_d, return_aux=ra, crop_to_actual=False)
                        if not ra and self.token_substitutor.enabled and self.plan.is_last_stage:
                            tot_d = int(out_d.shape[0])
                            update_future_map_greedy(self, out_d, self.dec_w.embed, {"slot_indices": [-1] * tot_d}, tot_d, align_hidden=False, update_fn=self.update_future_map)
        finally:
            self.kv_pool.reset_layers()
            self.future_token_map = None
        self._guard_armed = self._assert_no_runtime_compile

    def forward_stage(self, inputs: Mapping[str, Any]) -> Qwen3StageDeviceOutput:
        import jax, jax.numpy as jnp
        tids, seq_lens = [int(t) for t in inputs[INPUT_TOKEN_IDS]], [int(s) for s in inputs[INPUT_SEQ_LENS]]
        cu_in = inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else None
        n, raw_cu = len(seq_lens), (cu_in if cu_in is not None else (inputs["cu_q_lens"] if "cu_q_lens" in inputs else None))
        if raw_cu is None: raise ValueError(f"Qwen3SpmdEngine.forward_stage requires {INPUT_CU_SEQLENS!r}")
        cu_q, bt = [int(c) for c in raw_cu], [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]]
        pos = [int(p) for p in inputs[INPUT_POSITIONS]] if (INPUT_POSITIONS in inputs and inputs[INPUT_POSITIONS] is not None) else batch_meta.infer_positions(cu_q, seq_lens)
        carry = inputs["stage_carry"] if ("stage_carry" in inputs and inputs["stage_carry"] is not None) else (inputs["hidden_states"] if "hidden_states" in inputs else None)
        carry = bf16_wire.wire_to_jax(carry) if (carry is not None and not self.plan.is_first_stage and type(carry) in (tuple, list)) else carry
        lt_idx, mode_s = batch_meta.last_token_indices(inputs, len(tids)), str(inputs[INPUT_MODE] if INPUT_MODE in inputs else "")
        cap = bool(inputs["capture_aux_hidden"] if "capture_aux_hidden" in inputs else bool(self.capture_indices))
        is_dec = n > 0 and all((cu_q[i + 1] - cu_q[i]) == 1 for i in range(n)) and mode_s.upper() != "PREFILL"
        last_only = bool(self.plan.is_last_stage and not is_dec and lt_idx and len(lt_idx) < len(tids))
        slots_i = inputs["slot_indices"] if "slot_indices" in inputs else None
        res = (self.decode(tids, pos, [seq_lens[i] + 1 for i in range(n)], bt, n, slot_indices=slots_i, carry_hidden=carry, return_aux=cap, crop_to_actual=False) if is_dec else self.prefill(tids, pos, cu_q, seq_lens, bt, n, slot_indices=slots_i, carry_hidden=carry, return_aux=cap, last_only=last_only, last_tok_idx=lt_idx, crop_to_actual=False))
        hid, aux_l, prior = (*(res if cap else (res, None)), inputs[AUX_HIDDEN_STATES_KEY] if AUX_HIDDEN_STATES_KEY in inputs else None)
        prior = bf16_wire.wire_to_jax(prior) if (prior is not None and type(prior) in (tuple, list)) else prior
        aux = jnp.concatenate([jax.device_put(jnp.asarray(prior, dtype=aux_l.dtype), aux_l.sharding), aux_l], axis=-1) if (prior is not None and aux_l is not None) else (aux_l if aux_l is not None else prior)
        return Qwen3StageDeviceOutput(hidden_states=hid, stage_carry=(None if self.plan.is_last_stage else hid), aux_hidden_states=aux)


class Qwen3MtpProposer(mod_mtp.MtpDraftRunnerBase):
    def __init__(self, m_cfg: Qwen3Config, weights: Qwen3MtpWeights | Mapping[str, Any], pool: mod_dspark.DsparkJaxPool) -> None:
        self.m_cfg = m_cfg
        self.w: Qwen3MtpWeights = weights if Qwen3MtpWeights in type(weights).__mro__ else Qwen3MtpWeights(qkv=weights["qkv"], o=weights["o"], gate_up=weights["gate_up"], down=weights["down"], q_norm=weights["q_norm"], k_norm=weights["k_norm"], ln1=weights["ln1"], ln2=weights["ln2"], enorm=weights["enorm"], hnorm=weights["hnorm"], eh_proj=weights["eh_proj"], final_norm=weights["final_norm"], embed=weights["embed"], lm_head=weights["lm_head"])
        self.pool, self.sm_scale = pool, 1.0 / math.sqrt(m_cfg.head_dim)
        self._step_jits: Dict[Any, Any] = {}
        self._logit_jit: Any = None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(label="qwen3_mtp")

    def _step_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, kv_lens: Any, block_tables: Any, kv_cache: Any, w: Qwen3MtpWeights) -> Tuple[Any, Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        c, ps = self.m_cfg, int(self.pool.page_size)
        qh, kvh, hd, eps = c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps
        batch, max_pps = int(tok_ids.shape[0]), int(block_tables.shape[1])
        x = mod_mtp.mtp_fuse_hidden_embed(w.embed[jnp.asarray(tok_ids, jnp.int32)], jnp.asarray(paired_h, w.embed.dtype), w.enorm, w.hnorm, w.eh_proj, eps=eps, jnp=jnp, lax=lax)
        cos, sin = mod_rope.rope_cos_sin(jnp.asarray(positions, jnp.int32), hd, c.rope_theta, out_dtype=jnp.bfloat16, jnp=jnp)
        q, k, v = _qwen3_qkv(x, w, cos, sin, qh, kvh, hd, eps, jnp, lax)
        cu_q = jnp.arange(batch + 1, dtype=jnp.int32)
        w_pos = jnp.maximum(jnp.asarray(kv_lens, jnp.int32) - jnp.int32(1), jnp.int32(0))
        w_slots = block_tables[jnp.arange(batch, dtype=jnp.int32), jnp.clip(w_pos // ps, 0, max_pps - 1)] * ps + (w_pos % ps)
        ao, upd = mod_dspark._dspark_noncausal_attn_traceable(q, k, v, kv_cache, jnp.asarray(kv_lens, jnp.int32), cu_q, block_tables, w_slots, ps, self.sm_scale, decode_only=True, use_rpa_kernel=False)
        h_out = mod_norms.rms_norm(_qwen3_post_attn(x, ao.reshape(batch, qh * hd), w, eps, 1, jax, jnp, lax), w.final_norm, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
        return h_out.astype(jnp.asarray(paired_h).dtype), upd

    def _commit_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, block_tables: Any, kv_cache: Any, w: Qwen3MtpWeights) -> Tuple[Any, Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        c, ps = self.m_cfg, int(self.pool.page_size)
        qh, kvh, hd, eps = c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps
        n_tok, max_pps = int(tok_ids.shape[0]), int(block_tables.shape[1])
        n_seq = int(kv_lens.shape[0])
        x = mod_mtp.mtp_fuse_hidden_embed(w.embed[jnp.asarray(tok_ids, jnp.int32)], jnp.asarray(paired_h, w.embed.dtype), w.enorm, w.hnorm, w.eh_proj, eps=eps, jnp=jnp, lax=lax)
        cos, sin = mod_rope.rope_cos_sin(jnp.asarray(positions, jnp.int32), hd, c.rope_theta, out_dtype=jnp.bfloat16, jnp=jnp)
        q, k, v = _qwen3_qkv(x, w, cos, sin, qh, kvh, hd, eps, jnp, lax)
        t_idx = jnp.arange(n_tok, dtype=jnp.int32)
        in_s = (t_idx[None, :] >= cu_q[:n_seq, None]) & (t_idx[None, :] < cu_q[1 : n_seq + 1, None])
        s_of_t = jnp.argmax(in_s, axis=0)
        q_start = cu_q[s_of_t]
        q_len = cu_q[s_of_t + 1] - q_start
        w_pos = (kv_lens[s_of_t] - q_len) + (t_idx - q_start)
        w_slots = block_tables[s_of_t, jnp.clip(w_pos // ps, 0, max_pps - 1)] * ps + (w_pos % ps)
        ao, upd = mod_dspark._dspark_noncausal_attn_traceable(q, k, v, kv_cache, jnp.asarray(kv_lens, jnp.int32), jnp.asarray(cu_q, jnp.int32), block_tables, w_slots, ps, self.sm_scale, decode_only=False, use_rpa_kernel=False)
        h_out = mod_norms.rms_norm(_qwen3_post_attn(x, ao.reshape(n_tok, qh * hd), w, eps, 1, jax, jnp, lax), w.final_norm, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
        return h_out, upd

    def greedy_sample(self, hiddens: Any) -> List[int]:
        return mod_mtp.mtp_greedy_sample_chunked(hiddens, self.w.lm_head)

    def sample_tokens(self, hiddens: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        return self.sample_tokens_with_lm_head(hiddens, self.w.lm_head, temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)

    def compute_logits(self, hiddens: Any) -> Any:
        if self._logit_jit is None:
            import jax, jax.numpy as jnp
            self._logit_jit = aot_compile.step_jit(jax)(lambda h, lm: jnp.asarray(h, jnp.float32) @ jnp.asarray(lm, jnp.float32).T)
        return self._logit_jit(hiddens, self.w.lm_head)

    def draft_step_forward(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], step: int) -> Any:
        del step
        import jax, numpy as np
        t_np, p_np, cu_np, kvl_np, bt_np = np.asarray(list(token_ids), np.int32), np.asarray(list(positions), np.int32), np.asarray(list(cu_q), np.int32), np.asarray(list(kv_lens), np.int32), self.pack_block_tables(block_tables)
        ph_in = paired_hiddens if mod_mtp._is_jax_array(paired_hiddens) else np.asarray(paired_hiddens, np.float32)
        ck = ("step", int(t_np.shape[0]), tuple(int(d) for d in bt_np.shape))
        if ck not in self._step_jits: self._step_jits[ck] = aot_compile.step_jit(jax, donate_argnums=(6,))(self._commit_body_jax)
        fn = self._step_jits[ck]
        h_out, upd = fn(t_np, p_np, ph_in, cu_np, kvl_np, bt_np, self.pool.layers[0], self.w)
        self.pool.replace_layer(0, upd)
        return h_out

    def propose(self, tokens: Sequence[int], kv_state: mod_mtp.DraftKVState, num_tokens: int, return_logits: bool = False) -> mod_mtp.MtpProposalResult:
        import numpy as np
        p, batch = int(num_tokens), len(tokens)
        if p < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens!r}")
        tables, base = [[int(b) for b in r] for r in kv_state.block_tables], [int(x) for x in kv_state.draft_kv_lens]
        if len(tables) != batch or len(base) != batch or kv_state.seed_hiddens is None:
            raise ValueError(f"invalid kv_state for batch={batch}")
        if kv_state.num_pages is not None and any(not 0 <= b < int(kv_state.num_pages) for r in tables for b in r):
            raise ValueError(f"draft block out of range [0, {kv_state.num_pages})")
        sh = kv_state.seed_hiddens
        sh_in = mod_mtp.align_array_to_ref(sh, self.pool.layers[0], require_worker_jax("qwen3_mtp", "propose")) if mod_mtp._is_jax_array(sh) else np.asarray(sh, np.float32)
        steps, bt_np = p - 1, self.pack_block_tables(tables)
        ids_out, hid_out, kv_out = mod_mtp.compiled_mtp_propose_steps(
            self._step_body_jax, self.w.lm_head, np.asarray([int(t) for t in tokens], np.int32), sh_in,
            self.pool.layers[0], np.asarray(base, np.int32), bt_np, steps,
            weights=self.w, donate_kv=True, cache_key=("qwen3_mtp", id(self), batch, int(bt_np.shape[1])),
        )
        self.pool.replace_layer(0, kv_out)
        step_logits = self.compute_logits(hid_out) if (return_logits and steps > 0) else None
        return mod_mtp.MtpProposalResult(ids_out, hid_out, [base[i] + steps for i in range(batch)], step_logits)

    def _prepare_commit_inputs(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], jax_mod: Any) -> Tuple[Any, Any, Any, Any, Any, Any, Any, List[int], List[int], List[int]]:
        import numpy as np
        flat_t, pos, cu_q, kv_lens, last_i, a_lens = mod_mtp.build_commit_batch_meta(accepted_tokens, draft_kv_lens)
        tables = [[int(b) for b in r] for r in block_tables]
        if len(tables) != len(a_lens):
            raise ValueError("block_tables/draft_kv_lens batch mismatch")
        paired = mod_mtp.flatten_paired_hiddens(paired_hiddens)
        ph_in = mod_mtp.align_array_to_ref(paired, self.pool.layers[0], jax_mod) if mod_mtp._is_jax_array(paired) else np.asarray(paired, np.float32)
        return np.asarray(flat_t, np.int32), ph_in, np.asarray(pos, np.int32), np.asarray(cu_q, np.int32), np.asarray(kv_lens, np.int32), np.asarray(last_i, np.int32), self.pack_block_tables(tables), cu_q, kv_lens, a_lens

    def commit(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> mod_mtp.MtpCommitResult:
        import jax, jax.numpy as jnp
        from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
        t_a, ph_in, p_a, cu_a, kvl_a, li_a, bt_np, cu_q, _kv_lens, a_lens = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
        ck = ("commit", int(t_a.shape[0]), len(a_lens), int(bt_np.shape[1]))
        if ck not in self._step_jits:
            def _commit_graph(acc_t: Any, p_hid: Any, pos_a: Any, cu_in: Any, kvl_in: Any, li_in: Any, kv_in: Any, tbl_a: Any, lm_w: Any, w_in: Any) -> Tuple[Any, Any, Any, Any]:
                c_hid, kv_u = self._commit_body_jax(acc_t, pos_a, p_hid, cu_in, kvl_in, tbl_a, kv_in, w_in)
                last_h = c_hid[jnp.asarray(li_in, jnp.int32)]
                return c_hid, mod_sampling.greedy_sample_chunked_jax(last_h, lm_w), last_h, kv_u
            self._step_jits[ck] = aot_compile.step_jit(jax, donate_argnums=(6,))(_commit_graph)
        fn = self._step_jits[ck]
        c_hid, first_t, last_h, kv_u = fn(t_a, ph_in, p_a, cu_a, kvl_a, li_a, self.pool.layers[0], bt_np, self.w.lm_head, self.w)
        self.pool.replace_layer(0, kv_u)
        return mod_mtp.MtpCommitResult(self.split_rows_compiled(c_hid, cu_q), [int(v) for v in jax.device_get(first_t).tolist()], last_h, None, a_lens)

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mod_mtp.MtpRoundResult:
        import jax
        t_a, ph_in, p_a, cu_a, kvl_a, li_a, bt_np, cu_q, kv_lens, a_lens = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
        c_hid, first_t, last_h, ids_out, hid_out, kv_out = mod_mtp.compiled_mtp_commit_and_propose(
            self._commit_body_jax, self._step_body_jax, self.w.lm_head,
            t_a, ph_in, p_a, cu_a, kvl_a, li_a, self.pool.layers[0], bt_np, int(num_tokens),
            weights=self.w, donate_kv=True, cache_key=("qwen3_mtp_cap", id(self), int(t_a.shape[0]), len(a_lens), int(bt_np.shape[1])),
        )
        self.pool.replace_layer(0, kv_out)
        first_list = [] if defer_ids else [int(v) for v in jax.device_get(first_t).tolist()]
        return mod_mtp.MtpRoundResult(self.split_rows_compiled(c_hid, cu_q), first_list, last_h, ids_out, hid_out, [kv_lens[i] + max(0, int(num_tokens) - 1) for i in range(len(a_lens))], draft_ids_device=(ids_out if defer_ids else None), hidden_lens=a_lens)


def build_qwen3_mtp_proposer(m_cfg: Qwen3Config, cfg_map: Mapping[str, Any], model_dir: str, *, embed_w: Any, page_size: int) -> Tuple[Optional[int], str, Optional[Qwen3MtpProposer]]:
    if (num_blocks := mod_mtp.parse_draft_pool_config(cfg_map, "mtp_num_blocks")) is None:
        return None, "off", None
    import jax, jax.numpy as jnp
    kset = {k for fn in safetensors_io.resolve_st_files(model_dir) for k in safetensors_io.read_shard_header(os.path.join(model_dir, fn))[0]}
    lm_w, d_idx, raw, kind = (load_qwen3_tensors(model_dir, ["lm_head.weight"])["lm_head.weight"] if "lm_head.weight" in kset else embed_w), next((idx for idx in range(m_cfg.num_layers, m_cfg.num_layers + 8) if any(c.format(L=idx) in kset for c in _MTP_CANDS["eh_proj"])), None), {}, "random"
    if d_idx is not None and all((ch := {k: next((c.format(L=d_idx) for c in cs if c.format(L=d_idx) in kset), None) for k, cs in _MTP_CANDS.items()}).values()):
        ld = load_qwen3_tensors(model_dir, list(ch.values()))
        raw, kind = {**{k: ld[ch[k]] for k in ("enorm", "hnorm", "eh_proj", "final_norm", "q_norm", "k_norm", "ln1", "ln2")}, "o": jnp.asarray(ld[ch["o_proj"]], jnp.bfloat16).T, "down": jnp.asarray(ld[ch["down_proj"]], jnp.bfloat16).T, "qkv": jnp.concatenate([jnp.asarray(ld[ch[k]], jnp.bfloat16) for k in ("q_proj", "k_proj", "v_proj")], axis=0).T, "gate_up": jnp.concatenate([jnp.asarray(ld[ch[k]], jnp.bfloat16) for k in ("gate_proj", "up_proj")], axis=0).T}, "checkpoint"
    if not raw:
        key, h, d, inter = jax.random.PRNGKey(0), m_cfg.hidden_size, m_cfg.head_dim, m_cfg.intermediate_size
        rn = lambda s, sh: (jax.random.normal(jax.random.fold_in(key, s), sh, jnp.float32) * 0.02).astype(jnp.bfloat16)
        raw = {**{k: jnp.ones((h,), jnp.bfloat16) for k in ("enorm", "hnorm", "final_norm", "ln1", "ln2")}, "q_norm": jnp.ones((d,), jnp.bfloat16), "k_norm": jnp.ones((d,), jnp.bfloat16), "eh_proj": rn(1, (h, 2 * h)), "qkv": rn(2, (h, (m_cfg.num_heads + 2 * m_cfg.num_kv_heads) * d)), "o": rn(3, (m_cfg.num_heads * d, h)), "gate_up": rn(4, (h, 2 * inter)), "down": rn(5, (inter, h))}
    mtp_w = Qwen3MtpWeights(qkv=jnp.asarray(raw["qkv"], jnp.bfloat16), o=jnp.asarray(raw["o"], jnp.bfloat16), gate_up=jnp.asarray(raw["gate_up"], jnp.bfloat16), down=jnp.asarray(raw["down"], jnp.bfloat16), q_norm=jnp.asarray(raw["q_norm"], jnp.bfloat16), k_norm=jnp.asarray(raw["k_norm"], jnp.bfloat16), ln1=jnp.asarray(raw["ln1"], jnp.bfloat16), ln2=jnp.asarray(raw["ln2"], jnp.bfloat16), enorm=jnp.asarray(raw["enorm"], jnp.bfloat16), hnorm=jnp.asarray(raw["hnorm"], jnp.bfloat16), eh_proj=jnp.asarray(raw["eh_proj"], jnp.bfloat16), final_norm=jnp.asarray(raw["final_norm"], jnp.bfloat16), embed=jnp.asarray(embed_w, jnp.bfloat16), lm_head=jnp.asarray(lm_w, jnp.bfloat16))
    return int(num_blocks), kind, Qwen3MtpProposer(m_cfg, mtp_w, mod_dspark.DsparkJaxPool(1, int(num_blocks), int(page_size), m_cfg.num_kv_heads, m_cfg.head_dim))


def build_qwen3_dspark_proposer(m_cfg: Qwen3Config, cfg_map: Mapping[str, Any], model_dir: str, *, embed_w: Any, page_size: int) -> Tuple[Optional[mod_dspark.DsparkDraftPoolSpec], Optional[List[int]], Optional[mod_dspark.DsparkJaxProposer]]:
    if (spec := mod_dspark.DsparkDraftPoolSpec.from_config(cfg_map, int(page_size), m_cfg.num_kv_heads, m_cfg.head_dim)) is None:
        return None, None, None
    if (tids := mod_dspark.dspark_target_layer_ids(cfg_map, m_cfg.num_layers)) is None:
        raise NotImplementedError("DSpARK requires dspark_target_layer_ids in config")
    dcfg = mod_dspark.DsparkConfig.from_model_dir(model_dir, num_layers=spec.num_layers, target_layer_ids=tids)
    return spec, tids, mod_dspark.DsparkJaxProposer(dcfg, mod_dspark.random_dspark_weights_jax(dcfg, seed=0, include_embed=False), mod_dspark.DsparkJaxPool.from_spec(spec), embed_weight=embed_w)


class Qwen3Runner(mod_mtp.MtpRunnerMixin, TpuSpmdRunner):
    name, _default_kv_tag = "qwen3_runner", "default"
    kv = draft_kv = _aot_dispatch = _spmd_plan = _spmd_engine = _mtp_proposer = _dspark_spec = _dspark_target_layer_ids = _dspark_proposer = _layer_exec = layer_exec = None
    page_size, tp_size, decode_jit_enabled, mtp_num_blocks, mtp_head_weights, dspark_draft_weights = 128, 1, True, 0, "off", "random"

    def state(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"plan_ready": self.kv is not None, "pending": [], "decode_jit": bool(self.decode_jit_enabled)}
        if self.kv is not None:
            extra.update({"num_pages": int(self.kv.num_pages), "num_layers": int(self.kv.num_layers)})
        if self.draft_kv is not None:
            extra.update({"mtp_enabled": True, "mtp_num_blocks": int(self.mtp_num_blocks), "mtp_num_pages": int(self.draft_kv.num_pages), "mtp_num_layers": int(self.draft_kv.num_layers), "mtp_head_weights": self.mtp_head_weights})
        if int(self.tp_size or 1) > 1:
            extra["tp_size"] = int(self.tp_size)
        if self._aot_dispatch is not None:
            extra["aot_dispatch"] = self._aot_dispatch.stats()
        if self._layer_exec is not None:
            extra["layer_compile"] = self._layer_exec.stats()
        if self._dspark_spec is not None:
            extra.update({**self._dspark_spec.state(), "dspark_target_layer_ids": list(self._dspark_target_layer_ids or []), "dspark_draft_weights": self.dspark_draft_weights})
        if self._spmd_plan is not None:
            extra.update(self._spmd_plan.summary())
        if self._spmd_engine is not None:
            extra["compile_guard"] = {"armed": bool(self._spmd_engine._guard_armed), "assert_no_runtime_compile": bool(self._spmd_engine._assert_no_runtime_compile), "last_detail": (self._spmd_engine._last_guard_report.detail if self._spmd_engine._last_guard_report is not None else None)}
        return self.base_state_panel(extra)

    def init(self) -> None:
        import numpy as np
        jax, cfg_map, model_dir = require_worker_jax(self.name, "init"), dict(self.config), self.config["model_path"]
        self.m_cfg, self.page_size = Qwen3Config.from_model_dir(model_dir), int(cfg_map["page_size"] if "page_size" in cfg_map else 128)
        devs = spmd_mesh.select_worker_devices(jax.devices(), cfg_map)
        pm_v, dm_v = (cfg_map["prefill_parallel_mode"] if "prefill_parallel_mode" in cfg_map else None), (cfg_map["decode_parallel_mode"] if "decode_parallel_mode" in cfg_map else None)
        cp_v, dp_v = int((cfg_map["cp_size"] if "cp_size" in cfg_map else None) or (cfg_map["prefill_cp_size"] if "prefill_cp_size" in cfg_map else None) or 1), int((cfg_map["dp_size"] if "dp_size" in cfg_map else 1) or 1)
        no_tp, pp_ok = (not any((k in cfg_map and cfg_map[k] is not None) for k in ("tp_size", "spmd_tp", "prefill_tp_size", "decode_tp_size", "device_indices", "stage_device_count"))), ((cfg_map["pp_size"] if "pp_size" in cfg_map else None) in (None, 1))
        skip_8c = any((str(cfg_map[k]).strip().lower() not in ("", "0", "false", "no", "off") if type(cfg_map[k]) is str else bool(cfg_map[k])) for k in ("reuse_cache", "prefix_cache", "disable_tpu_8chip_expand") if k in cfg_map and cfg_map[k] is not None)
        if not skip_8c and len(devs) == 8 and str(jax.default_backend()) == "tpu" and no_tp and pp_ok and pm_v in (None, "cp") and dm_v in (None, "dp") and cp_v == 4 and dp_v == 4 and self.m_cfg.num_heads % 4 == 0 and self.m_cfg.num_kv_heads % 4 == 0:
            rew: Dict[str, Any] = {"prefill_parallel_mode": "cp_tp", "decode_parallel_mode": "dp_tp", "cp_size": 2, "dp_size": 2, "tp_size": 4, **({"prefill_cp_size": 2} if "prefill_cp_size" in cfg_map else {})}
            logging.getLogger(__name__).info("qwen3 8-chip topology rewrite: (%s,cp=%d,%s,dp=%d) -> (cp_tp,cp=2,dp_tp,dp=2,tp=4)", pm_v, cp_v, dm_v, dp_v)
            self.config.update(rew)
            cfg_map = {**cfg_map, **rew}
        self._spmd_plan = self.spmd_plan = resolve_qwen3_spmd(cfg_map, visible_devices=len(devs), num_layers=self.m_cfg.num_layers)
        mc = self._spmd_plan.mode
        self.tp_size, num_blocks, self.is_first_stage, self.is_last_stage = max(mc.prefill_tp_size, mc.decode_tp_size), int(cfg_map["num_blocks"]), self._spmd_plan.is_first_stage, self._spmd_plan.is_last_stage
        self._arm_compile_cache(model_dir=model_dir, buckets=self._spmd_plan.decode_buckets, pages_per_seq=default_pages_per_seq(num_blocks, self.page_size, self.m_cfg.max_position_embeddings), num_layers=self.m_cfg.num_layers, page_size=self.page_size, num_pages=num_blocks, cfg_map=cfg_map)
        self._aot_dispatch = aot_compile.AotDispatcher() if aot_compile.aot_dispatch_enabled(cfg_map).value else None
        s_l, e_l = self._spmd_plan.layer_range if self._spmd_plan.layer_range is not None else (0, self.m_cfg.num_layers)
        self.layers = tuple(range(s_l, e_l))
        tensors = load_qwen3_tensors(model_dir, ["model.embed_tokens.weight"] + (["model.norm.weight"] if self._spmd_plan.is_last_stage else []) + [f"model.layers.{i}.{s}" for i in range(s_l, e_l) for s in _LMAP.values()])
        layers = [Qwen3LayerWeights(qkv=np.concatenate([tensors[f"model.layers.{i}.{_LMAP[k]}"] for k in ("q_proj", "k_proj", "v_proj")], axis=0), o=tensors[f"model.layers.{i}.{_LMAP['o_proj']}"], gate_up=np.concatenate([tensors[f"model.layers.{i}.{_LMAP[k]}"] for k in ("gate_proj", "up_proj")], axis=0), down=tensors[f"model.layers.{i}.{_LMAP['down_proj']}"], q_norm=tensors[f"model.layers.{i}.{_LMAP['q_norm']}"], k_norm=tensors[f"model.layers.{i}.{_LMAP['k_norm']}"], ln1=tensors[f"model.layers.{i}.{_LMAP['ln1']}"], ln2=tensors[f"model.layers.{i}.{_LMAP['ln2']}"]) if s_l <= i < e_l else None for i in range(self.m_cfg.num_layers)]
        embed_raw, final_norm_raw = tensors["model.embed_tokens.weight"], (tensors["model.norm.weight"] if "model.norm.weight" in tensors else None)
        del tensors
        kv_ranks = max(mc.decode_dp_size, mc.prefill_cp_size) if (mc.uses_dp or mc.uses_cp) else 1
        if num_blocks < kv_ranks: raise ValueError(f"num_blocks={num_blocks} must be >= kv_ranks={kv_ranks}")
        self._spmd_engine = Qwen3SpmdEngine(self.m_cfg, {"embed": embed_raw, "final_norm": final_norm_raw, "layers": layers}, cfg_map, devices=devs, pages_per_rank=(num_blocks + kv_ranks - 1) // kv_ranks, page_size=self.page_size, compile_cache=self._compile_cache, aot_dispatcher=self._aot_dispatch)
        del layers, final_norm_raw
        self.spmd_exec, self.kv, self._weights_ready, self.decode_jit_enabled = self._spmd_engine.step_exec, self._spmd_engine.kv_pool, True, bool(self._spmd_plan.enable_cuda_graph)
        self._layer_exec = self.layer_exec = self._spmd_engine.layer_exec
        nb_m, m_kind, m_prop = build_qwen3_mtp_proposer(self.m_cfg, cfg_map, model_dir, embed_w=embed_raw, page_size=self.page_size)
        if m_prop is not None:
            self.mtp_num_blocks, self.mtp_head_weights, self.draft_kv, self._mtp_proposer = int(nb_m or 0), m_kind, m_prop.pool, m_prop
        self._dspark_spec, self._dspark_target_layer_ids, self._dspark_proposer = build_qwen3_dspark_proposer(self.m_cfg, cfg_map, model_dir, embed_w=embed_raw, page_size=self.page_size)
        del embed_raw
        gc.collect()
        self._spmd_engine.warmup()
        self._init_async_runner(cfg_map, chain_name="qwen3_async_chain", reset_fn=self._reset_spmd_pools)

    def _reset_spmd_pools(self, _dropped: List[int]) -> None:
        if self._spmd_engine is None: raise RuntimeError("on_async_reset requires initialized Qwen3SpmdEngine")
        self._spmd_engine.future_token_map = self._future_token_ids_map = self._spmd_engine._last_guard_report = None
        if self._mtp_proposer is not None or self._dspark_proposer is not None:
            import jax.numpy as jnp
            for prop in (p for p in (self._mtp_proposer, self._dspark_proposer) if p is not None):
                for li, arr in enumerate(prop.pool.layers): prop.pool.replace_layer(li, jnp.zeros_like(arr))

    def update_device_future_map(self, slot_indices: Any, tokens_or_rows: Any, valid_mask: Any = None) -> Any:
        if self._spmd_engine is not None and self._spmd_engine.token_substitutor.enabled:
            self._spmd_engine.update_future_map(slot_indices, tokens_or_rows, valid_mask)
        if self.token_substitutor is not None and self.token_substitutor.enabled:
            return super().update_device_future_map(slot_indices, tokens_or_rows, valid_mask)
        return None if self._spmd_engine is None else self._spmd_engine.future_token_map

    def _dispatch_dspark(self, inputs: Dict[str, Any], phase: str) -> Tuple[Any, Any, async_chain.ForwardMeta]:
        if self._dspark_proposer is None: raise async_chain.PreEnqueueError(f"dspark {phase} requires initialized DSpARK proposer")
        try:
            if phase == "commit":
                raw_h = inputs[MTP_INPUT_SEED_HIDDENS] if MTP_INPUT_SEED_HIDDENS in inputs else (inputs[AUX_HIDDEN_STATES_KEY] if AUX_HIDDEN_STATES_KEY in inputs else None)
                if raw_h is None: raise async_chain.PreEnqueueError("dspark commit requires seed_hiddens or seed_hiddens_handle")
                if mod_mtp._is_jax_array(raw_h):
                    h_dev = mod_mtp.align_array_to_ref(raw_h, self._dspark_proposer.pool.layers[0], require_worker_jax(self.name, "dspark"))
                else:
                    w = TensorPayload.from_wire(raw_h)
                    w.validate()
                    h_dev = mod_mtp.mtp_hidden_from_wire(w.data, list(w.shape))
                out = self._dspark_proposer.commit_forward(inputs, h_dev)
            else:
                out = self._dspark_proposer.propose_forward(inputs)
        except async_chain.PreEnqueueError: raise
        except (RuntimeError, ValueError, TypeError, KeyError) as exc: raise async_chain.PreEnqueueError(str(exc)) from exc
        return out, None, async_chain.make_forward_meta(total_tokens=int(out.shape[0]), bucket_rows=int(out.shape[0]), hidden_size=int(out.shape[1]), mode=(m_v.lower() if (INPUT_MODE in inputs and type(m_v := inputs[INPUT_MODE]) is str and m_v.lower() in ("prefill", "decode", "mixed")) else None), num_seqs=len(inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else ()), bucket=f"dspark_{phase}")

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, async_chain.ForwardMeta]:
        if (d_phase := mod_dspark.validate_dspark_phase(inputs)) is not None:
            return self._dispatch_dspark(inputs, d_phase)
        if self._spmd_engine is None:
            raise RuntimeError("Qwen3Runner is not initialized (call init() first)")
        mode, tids, cu_q = (inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE), [int(t) for t in inputs[INPUT_TOKEN_IDS]], [int(c) for c in inputs[INPUT_CU_SEQLENS]]
        seq_lens, bt, q_lens = [int(s) for s in inputs[INPUT_SEQ_LENS]], [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]], (inputs[INPUT_Q_LENS] if INPUT_Q_LENS in inputs else None)
        pos = [int(p) for p in inputs[INPUT_POSITIONS]] if (INPUT_POSITIONS in inputs and inputs[INPUT_POSITIONS] is not None) else batch_meta.infer_positions(cu_q, seq_lens)
        num_seqs, all_dec = len(seq_lens), (str(mode).upper() != "PREFILL" and (all(int(q) == 1 for q in q_lens) if q_lens is not None else mode == MODE_DECODE))
        cap, slots = bool(inputs["capture_aux_hidden"] if "capture_aux_hidden" in inputs else False), (inputs["slot_indices"] if "slot_indices" in inputs else None)
        lt_idx = batch_meta.last_token_indices(inputs, len(tids))
        last_only = bool(self._spmd_engine.plan.is_last_stage and not all_dec and lt_idx and len(lt_idx) < len(tids))
        guard = ZeroRecompileGuard(require_worker_jax(self.name, "_dispatch_step"), layer_exec=self._spmd_engine._layer_exec, strict=True, label="qwen3.dispatch") if self._spmd_engine._guard_armed else None
        try:
            with guard if guard is not None else contextlib.nullcontext():
                res = (self._spmd_engine.decode(tids, pos, [seq_lens[i] + (int(q_lens[i]) if q_lens is not None else 1) for i in range(num_seqs)], bt, num_seqs, slot_indices=slots, return_aux=cap, crop_to_actual=False) if all_dec else self._spmd_engine.prefill(tids, pos, cu_q, seq_lens, bt, num_seqs, slot_indices=slots, return_aux=cap, last_only=last_only, last_tok_idx=lt_idx, crop_to_actual=False))
                hid, aux = res if cap else (res, None)
                out_rows = len(lt_idx) if (last_only and lt_idx is not None) else len(tids)
                if all_dec and num_seqs > 0 and self._spmd_engine.plan.is_last_stage:
                    tot_d = int(hid.shape[0])
                    raw_sl = inputs[MTP_INPUT_REQUEST_SLOTS] if (MTP_INPUT_REQUEST_SLOTS in inputs and inputs[MTP_INPUT_REQUEST_SLOTS] is not None) else (inputs["slot_indices"] if "slot_indices" in inputs else None)
                    base_sl = [int(s) for s in list(raw_sl)[:num_seqs]] if raw_sl is not None else list(range(num_seqs))
                    update_future_map_greedy(self._spmd_engine, hid, self._spmd_engine.dec_w.embed, {"slot_indices": (base_sl + [-1] * tot_d)[:tot_d]}, tot_d, align_hidden=False, update_fn=self._spmd_engine.update_future_map)
        finally:
            if guard is not None:
                self._spmd_engine._last_guard_report = guard.report
        return hid, aux, async_chain.make_forward_meta(total_tokens=out_rows, bucket_rows=int(hid.shape[0]), hidden_size=self.m_cfg.hidden_size, mode=mode, num_seqs=num_seqs, bucket=f"{'dp' if all_dec else 'cp'}{int(hid.shape[0])}")

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        ph = mod_dspark.validate_dspark_phase(inputs)
        if ph is not None and not self.async_enabled:
            return mod_dspark.forward_dspark_payload(self._dspark_proposer, inputs, ph)
        return super(Qwen3Runner, self).forward(inputs)

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if mod_dspark.validate_dspark_phase(inputs) is not None or self._spmd_engine is None:
            return self.forward(inputs)
        res = self._spmd_engine.forward_stage(inputs)
        jax = require_worker_jax(self.name, "forward_stage")
        tids = inputs[INPUT_TOKEN_IDS]
        lt_idx = batch_meta.last_token_indices(inputs, len(tids))
        cu_q, q_lens = (inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else None), (inputs[INPUT_Q_LENS] if INPUT_Q_LENS in inputs else None)
        mode_s = str(inputs[INPUT_MODE] if INPUT_MODE in inputs else "")
        is_dec = (len(inputs[INPUT_SEQ_LENS]) > 0 and ((all(int(q) == 1 for q in q_lens) if q_lens is not None else all((cu_q[i + 1] - cu_q[i]) == 1 for i in range(len(inputs[INPUT_SEQ_LENS]))))) and mode_s.upper() != "PREFILL")
        expected_rows = len(lt_idx) if (self._spmd_engine.plan.is_last_stage and not is_dec and lt_idx and len(lt_idx) < len(tids)) else len(tids)
        out: Dict[str, Any] = {"hidden_states": bf16_wire.hidden_to_wire(spmd_mesh.to_host_np(jax, res.hidden_states), expected_rows)}
        return attach_aux_hidden_states(out, bf16_wire.hidden_to_wire(spmd_mesh.to_host_np(jax, res.aux_hidden_states), expected_rows)) if res.aux_hidden_states is not None else out

    def _parse_kv(self, tag: Optional[str]) -> pd_wire.WireTag:
        wt = pd_wire.parse_wire_tag(tag, ("default",), default_tag="default", label="qwen3")
        if self.kv is None:
            raise NotImplementedError("Qwen3Runner KV pool is not initialized")
        if wt.scale_bytes != 0:
            raise NotImplementedError("qwen3 SPMD KV pool is bf16 (no scale plane)")
        return wt

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        wt = self._parse_kv(tag)
        return pd_wire.spmd_read_blocks(self.kv, blocks, layers, tp_rank=wt.tp_rank, tp_size=wt.tp_size, slice_heads=(wt.tp_size > 1))

    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        if type(payload) not in (bytes, bytearray, memoryview):
            raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
        wt = self._parse_kv(tag)
        return pd_wire.spmd_write_blocks(self.kv, blocks, layers, bytes(payload), tp_rank=wt.tp_rank, tp_size=wt.tp_size, slice_heads=(wt.tp_size > 1))

    def _kv_wire_layers(self, tag: Optional[str]) -> Any:
        self._parse_kv(tag)
        return self.kv.layers

    def copy_blocks(self, source_blocks: Sequence[int], target_blocks: Sequence[int], layers: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        if self.kv is None:
            raise RuntimeError("copy_blocks requires initialized KV pool")
        return kv_pools.copy_spmd_blocks(self.kv, source_blocks, target_blocks, layers)

    def free_blocks(self, block_ids: Sequence[int]) -> Dict[str, Any]:
        if self.kv is None:
            raise RuntimeError("free_blocks requires initialized KV pool")
        kv_pools.zero_spmd_blocks(self.kv, block_ids)
        return {"freed": len(block_ids)}

    load_weight_meta, load_weight_chunk, load_weight_finish = (lambda s, ns: None), (lambda s, n, b, d, sh: None), (lambda s: None)


runner_factory = lambda config: Qwen3Runner(config)
