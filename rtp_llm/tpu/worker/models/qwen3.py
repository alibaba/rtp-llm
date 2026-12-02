# -*- coding: utf-8 -*-
"""Qwen3 dense GQA TPU worker model (per-layer compile, zero-copy KV, compiled MTP/DSpARK + PD + Async)."""
from __future__ import annotations
import gc, json, math, os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_MODE, INPUT_POSITIONS, INPUT_Q_LENS,
    INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MTP_INPUT_SEED_HIDDENS, TensorPayload, attach_aux_hidden_states,
)
from rtp_llm.tpu.worker.modules.attention import gqa_rpa
from rtp_llm.tpu.worker.modules.base import norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.modules.speculative import dspark as mod_dspark, mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import aot_compile, async_chain, batch_meta, bf16_wire, kv_pools, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.runner_base import require_worker_jax
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdKvPool, SpmdPlanSpec, SpmdStepExecutor, TpuSpmdRunner, resolve_spmd_plan, update_future_map_greedy
from rtp_llm.tpu.worker.weights import safetensors_io

__all__ = ["Qwen3Config", "Qwen3MtpProposer", "Qwen3Runner", "Qwen3SpmdEngine", "SpmdKvPool", "build_qwen3_dspark_proposer", "build_qwen3_mtp_proposer", "default_pages_per_seq", "interleave_gate_up_for_tp", "interleave_qkv_for_tp", "load_qwen3_tensors", "resolve_qwen3_spmd", "runner_factory", "shard_qwen3_weights"]
_LMAP: Dict[str, str] = {"q_proj": "self_attn.q_proj.weight", "k_proj": "self_attn.k_proj.weight", "v_proj": "self_attn.v_proj.weight", "o_proj": "self_attn.o_proj.weight", "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight", "gate_proj": "mlp.gate_proj.weight", "up_proj": "mlp.up_proj.weight", "down_proj": "mlp.down_proj.weight", "ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight"}
_MTP_CANDS: Dict[str, Tuple[str, ...]] = {**{k: (f"model.layers.{{L}}.{v}",) for k, v in _LMAP.items()}, "enorm": ("model.layers.{L}.enorm.weight", "model.layers.{L}.multi_tokens_predict_enorm.weight"), "hnorm": ("model.layers.{L}.hnorm.weight", "model.layers.{L}.multi_tokens_predict_hnorm.weight"), "eh_proj": ("model.layers.{L}.eh_proj.weight", "model.layers.{L}.multi_tokens_predict_eh_proj.weight"), "final_norm": ("model.layers.{L}.shared_head.norm.weight", "model.layers.{L}.norm.weight", "model.layers.{L}.multi_tokens_predict_final_layernorm.gamma")}


class Qwen3Config:
    def __init__(self, raw: Mapping[str, Any]) -> None:
        self.hidden_size, self.num_layers, self.num_heads, self.num_kv_heads = int(raw["hidden_size"]), int(raw["num_hidden_layers"]), int(raw["num_attention_heads"]), int(raw["num_key_value_heads"])
        self.head_dim, self.intermediate_size, self.vocab_size = int(raw.get("head_dim", self.hidden_size // self.num_heads)), int(raw["intermediate_size"]), int(raw["vocab_size"])
        self.rms_norm_eps, self.rope_theta, self.tie_word_embeddings, self.max_position_embeddings = float(raw.get("rms_norm_eps", 1e-6)), float(raw.get("rope_theta", 1000000.0)), bool(raw.get("tie_word_embeddings", False)), int(raw.get("max_position_embeddings", 32768))

    @classmethod
    def from_model_dir(cls, model_dir: str) -> "Qwen3Config":
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
            return cls(json.load(fh))


default_pages_per_seq = lambda num_pages, page_size, max_pos: max(1, -(-min(int(num_pages) * int(page_size), int(max_pos)) // max(1, int(page_size))))
resolve_qwen3_spmd = lambda cfg_map, *, visible_devices=None, num_layers=0: resolve_spmd_plan(cfg_map, is_moe=False, supports_pp=True, num_layers=num_layers, visible_devices=visible_devices, require_cp_eq_dp=True)


def _capture_indices(cfg_map: Mapping[str, Any], num_layers: int) -> Tuple[int, ...]:
    raw = cfg_map.get("dspark_target_layer_ids")
    if raw is None:
        raw = cfg_map.get("capture_aux_layer_ids") or cfg_map.get("aux_layer_ids")
    if raw:
        return tuple(int(i) for i in raw if 0 <= int(i) < max(1, int(num_layers)))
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


def shard_qwen3_weights(raw_weights: Mapping[str, Any], *, mesh: Any, tp_size: int, num_heads: int, num_kv_heads: int, head_dim: int, layer_range: Optional[Tuple[int, int]] = None, include_embed: bool = True, include_final_norm: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import PartitionSpec as P
    tp = max(1, int(tp_size))
    tp_col, tp_row, rep = (P(None, "tp") if tp > 1 else P()), (P("tp", None) if tp > 1 else P()), P()
    to_np = lambda a: np.asarray(jax.device_get(a)) if pd_wire.is_jax_array(a) else np.asarray(a)
    put = lambda a, ps: spmd_mesh.shard_array(jnp.asarray(to_np(a), jnp.bfloat16), mesh, tuple(ps))
    all_layers = list(raw_weights["layers"])
    s, e = layer_range if layer_range is not None else (0, len(all_layers))
    sliced = all_layers[s:e]
    w_out: Dict[str, Any] = {
        "embed": put(raw_weights["embed"], rep) if (include_embed and raw_weights.get("embed") is not None) else None,
        "final_norm": put(raw_weights["final_norm"], rep) if (include_final_norm and raw_weights.get("final_norm") is not None) else None,
    }
    s_out: Dict[str, Any] = {k: (rep if v is not None else None) for k, v in w_out.items()}
    l_sp = {"qkv": tp_col, "o": tp_row, "gate_up": tp_col, "down": tp_row, "q_norm": rep, "k_norm": rep, "ln1": rep, "ln2": rep}
    w_out["layers"] = [
        {
            "qkv": put(np.ascontiguousarray(interleave_qkv_for_tp(to_np(lw["qkv"]), num_heads, num_kv_heads, head_dim, tp).T), tp_col),
            "o": put(np.ascontiguousarray(to_np(lw["o"]).T), tp_row),
            "gate_up": put(np.ascontiguousarray(interleave_gate_up_for_tp(to_np(lw["gate_up"]), tp).T), tp_col),
            "down": put(np.ascontiguousarray(to_np(lw["down"]).T), tp_row),
            **{k: put(to_np(lw[k]), rep) for k in ("q_norm", "k_norm", "ln1", "ln2")},
        }
        for lw in sliced
    ]
    return w_out, {**s_out, "layer_spec": l_sp}


def _qwen3_qkv(h: Any, lw: Mapping[str, Any], cos: Any, sin: Any, qh: int, kvh: int, hd: int, eps: float, jnp: Any, lax: Any) -> Tuple[Any, Any, Any]:
    rows, qd, kvd = int(h.shape[0]), qh * hd, kvh * hd
    rn = lambda x, w: mod_norms.rms_norm(x, w, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
    qkv = jnp.matmul(rn(h, lw["ln1"]), lw["qkv"])
    return (
        mod_rope.apply_rope(rn(qkv[:, :qd].reshape(rows, qh, hd), lw["q_norm"]), cos, sin, jnp=jnp),
        mod_rope.apply_rope(rn(qkv[:, qd : qd + kvd].reshape(rows, kvh, hd), lw["k_norm"]), cos, sin, jnp=jnp),
        qkv[:, qd + kvd :].reshape(rows, kvh, hd),
    )


def _qwen3_post_attn(h_in: Any, ao: Any, lw: Mapping[str, Any], eps: float, tp_s: int, jax: Any, jnp: Any, lax: Any) -> Any:
    ar = lambda x: (spmd_mesh.tp_row_allreduce(x, "tp") if tp_s > 1 else x).astype(jnp.bfloat16)
    h1 = h_in + ar(jnp.matmul(ao, lw["o"]))
    gu = jnp.matmul(mod_norms.rms_norm(h1, lw["ln2"], eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax), lw["gate_up"])
    hf = int(gu.shape[-1]) // 2
    return h1 + ar(jnp.matmul((jax.nn.silu(gu[:, :hf]) * gu[:, hf:]).astype(jnp.bfloat16), lw["down"]))


class Qwen3SpmdEngine:
    def __init__(self, m_cfg: Qwen3Config, raw_weights: Mapping[str, Any], cfg_map: Optional[Mapping[str, Any]] = None, *, devices: Optional[Sequence[Any]] = None, pages_per_rank: int = 32, page_size: int = 16, compile_cache: Any = None, aot_dispatcher: Any = None) -> None:
        self.m_cfg, self.cfg_map, self.page_size, self.pages_per_rank = m_cfg, dict(cfg_map or {}), int(page_size), int(pages_per_rank)
        devs = list(devices) if devices is not None else (spmd_mesh.select_worker_devices(require_worker_jax("qwen3_runner", "init").devices(), self.cfg_map) if self.cfg_map.get("device_indices") is not None else None)
        self.plan, self.capture_indices = resolve_qwen3_spmd(self.cfg_map, visible_devices=(len(devs) if devs else None), num_layers=m_cfg.num_layers), _capture_indices(self.cfg_map, m_cfg.num_layers)
        self.step_exec = SpmdStepExecutor(self.plan, self.cfg_map, devices=devs, compile_cache_mgr=compile_cache, aot_dispatcher=aot_dispatcher)
        self.compile_cache, self.aot, self.prefill_mesh, self.decode_mesh = self.step_exec.compile_cache, self.step_exec.aot, self.step_exec.prefill_mesh, self.step_exec.decode_mesh
        self.token_substitutor = async_chain.AsyncTokenSubstitutor.create(self.cfg_map, capacity=int(self.cfg_map.get("state_slots", 64) or 64), row_width=int(self.cfg_map.get("spec_row_width", 1) or 1))
        self.future_token_map, mc = None, self.plan.mode
        self.layer_offset, self.num_layers_local = (self.plan.layer_range[0], self.plan.layer_range[1] - self.plan.layer_range[0]) if self.plan.layer_range else (0, m_cfg.num_layers)
        sh_kw = dict(num_heads=m_cfg.num_heads, num_kv_heads=m_cfg.num_kv_heads, head_dim=m_cfg.head_dim, layer_range=self.plan.layer_range, include_embed=self.plan.is_first_stage, include_final_norm=self.plan.is_last_stage)
        self.pre_w, self.pre_specs = shard_qwen3_weights(raw_weights, mesh=self.prefill_mesh, tp_size=mc.prefill_tp_size, **sh_kw)
        self.dec_w, self.dec_specs = (self.pre_w, self.pre_specs) if (mc.prefill_mesh_shape == mc.decode_mesh_shape and mc.prefill_tp_size == mc.decode_tp_size == 1) else shard_qwen3_weights(raw_weights, mesh=self.decode_mesh, tp_size=mc.decode_tp_size, **sh_kw)
        kv_ranks, nb_cfg = (max(mc.decode_dp_size, mc.prefill_cp_size) if (mc.uses_dp or mc.uses_cp) else 1), self.cfg_map.get("num_blocks")
        self.kv_pool = SpmdKvPool(self.num_layers_local, kv_ranks, self.pages_per_rank, self.page_size, m_cfg.num_kv_heads, m_cfg.head_dim, self.decode_mesh if mc.uses_dp else self.prefill_mesh, outer_axis=("dp" if mc.uses_dp else ("cp" if mc.uses_cp else None)), tp_axis=("tp" if (mc.decode_tp_size > 1 or mc.prefill_tp_size > 1) else None), tp_size=max(mc.decode_tp_size, mc.prefill_tp_size), num_pages=(int(nb_cfg) if nb_cfg is not None else None))
        raw_pps, dp = self.cfg_map.get("decode_pages_per_seq"), max(1, mc.decode_dp_size)
        self.pages_per_seq = int(raw_pps) if raw_pps is not None else default_pages_per_seq(min(self.pages_per_rank, self.kv_pool.num_pages), self.page_size, m_cfg.max_position_embeddings)
        self.seq_capacity = max(8, int(self.cfg_map.get("prefill_seq_capacity") or max(self.plan.decode_buckets)))
        self.r_buckets, self._pre_fns, self._dec_fns = tuple(sorted({max(1, (int(b) + dp - 1) // dp) for b in self.plan.decode_buckets})), {}, {}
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
        args = (tok_d, carry_d, self.pre_w["embed"]) if is_first else (tok_d, carry_d)
        return self._layer_exec.call_executable(ekey, args, aot_head=(tok_d, carry_d), aot_stable=(self.pre_w["embed"] if is_first else ()), aot_tail=())

    def _build_prefill_layer(self, bucket: int, has_prefix: bool) -> Callable[..., Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        from jax.sharding import PartitionSpec as P
        mc, PS, P_n = self.plan.mode, self.page_size, self.pages_per_seq
        cp_s, tp_s, kv_ranks = mc.prefill_cp_size, mc.prefill_tp_size, self.kv_pool.physical_ranks
        qh, kvh, hd, eps, _, scale, _ = self._phase_geom(tp_s, False)
        g, rep, tok_sp, kv_sp = max(1, qh // kvh), P(), (P("cp", None) if cp_s > 1 else P()), self.kv_pool.pspec
        use_splash = str(jax.default_backend()) == "tpu" and not has_prefix and hd % 128 == 0 and (bucket // cp_s) >= 128 and (bucket // cp_s) % 128 == 0
        attn_local = spmd_mesh.cp_ring_attention_local if self.plan.cp_attn_mode == "ring" else spmd_mesh.cp_allgather_attention_local

        def _layer(h_in: Any, kv_l: Any, lw: Any, cos: Any, sin: Any, tok_m: Any, wr_m: Any, pref_m: Any) -> Tuple[Any, Any]:
            pos_l, sid_l, val_l = tok_m[:, 1], tok_m[:, 2], tok_m[:, 3] != 0
            inv_p, wr_r, wr_pg, wr_off, wr_ok = wr_m[:, 0], wr_m[:, 1], wr_m[:, 2], wr_m[:, 3], wr_m[:, 4] != 0
            p_rank, p_lens, p_pages, t_l = pref_m[:, 0], pref_m[:, 1], pref_m[:, 2:], int(pos_l.shape[0])
            my_r, flat_len, p_grid = (lax.axis_index("cp") if (cp_s > 1 and kv_ranks > 1) else jnp.int32(0)), int(kv_l.shape[1]) * PS, jnp.arange(P_n * PS, dtype=jnp.int32)
            slots = jnp.where(wr_ok & (wr_r == my_r), wr_pg * PS + wr_off, flat_len)
            q, k, v = _qwen3_qkv(h_in, lw, cos, sin, qh, kvh, hd, eps, jnp, lax)
            kv_all = jnp.stack([k, v], axis=2).reshape(t_l, 2 * kvh, hd)
            kv_all = lax.all_gather(kv_all, "cp", axis=0, tiled=True)[inv_p] if cp_s > 1 else kv_all
            kv_u = kv_l.reshape(flat_len, 2 * kvh, hd).at[slots].set(kv_all, mode="drop").reshape(kv_l.shape)
            if has_prefix:
                k_p, q_g = kv_u[0, p_pages].reshape(self.seq_capacity, P_n * PS, 2 * kvh, hd), q.astype(jnp.float32).reshape(t_l, kvh, g, hd)
                k_sel = lax.all_gather(k_p, "cp", axis=0, tiled=False)[jnp.clip(p_rank[sid_l], 0, kv_ranks - 1), sid_l] if (cp_s > 1 and kv_ranks > 1) else k_p[sid_l]
                p_ok = val_l[:, None] & (p_grid[None, :] < p_lens[sid_l][:, None]) & (True if (cp_s > 1 and kv_ranks > 1) else (p_rank[sid_l] == my_r)[:, None])
                kn, vn, pn, sn, vdn = (tuple(lax.all_gather(x, "cp", axis=0, tiled=True) for x in (k, v, pos_l, sid_l, val_l)) if cp_s > 1 else (k, v, pos_l, sid_l, val_l))
                m_n = val_l[:, None] & vdn[None, :] & (sid_l[:, None] == sn[None, :]) & (pn[None, :] <= pos_l[:, None])
                lg = jnp.concatenate([jnp.where(p_ok[:, None, None, :], jnp.einsum("thgd,tmhd->thgm", q_g, k_sel[:, :, 0::2, :].astype(jnp.float32)) * jnp.float32(scale), jnp.float32(-1e30)), jnp.where(m_n[:, None, None, :], jnp.einsum("thgd,mhd->thgm", q_g, kn.astype(jnp.float32)) * jnp.float32(scale), jnp.float32(-1e30))], axis=-1)
                pr, pl = jnp.where(val_l[:, None, None, None], jax.nn.softmax(lg, axis=-1), jnp.float32(0.0)), P_n * PS
                ao = (jnp.einsum("thgm,tmhd->thgd", pr[..., :pl], k_sel[:, :, 1::2, :].astype(jnp.float32)) + jnp.einsum("thgm,mhd->thgd", pr[..., pl:], vn.astype(jnp.float32))).reshape(t_l, qh * hd).astype(jnp.bfloat16)
            elif use_splash:
                ao = gqa_rpa.splash_ring_causal_cp(jnp, lax, q, k, v, pos_l, sid_l, val_l, cp_axis="cp", cp_size=cp_s).reshape(t_l, qh * hd).astype(jnp.bfloat16)
            else:
                ao = attn_local(q[None], k[None], v[None], pos_l[None], pos_l[None], cp_axis="cp", cp_size=cp_s, q_seq_id=sid_l[None], kv_seq_id=sid_l[None], q_valid=val_l[None], kv_valid=val_l[None], sm_scale=scale)[0].reshape(t_l, qh * hd)
            return _qwen3_post_attn(h_in, ao, lw, eps, tp_s, jax, jnp, lax), kv_u

        return spmd_mesh.shard_map_compat(jax, _layer, mesh=self.prefill_mesh, in_specs=(tok_sp, kv_sp, self.pre_specs["layer_spec"], tok_sp, tok_sp, tok_sp, rep, rep), out_specs=(tok_sp, kv_sp))

    def _run_phase_final(self, phase: str, bucket: int, h: Any, idx_d: Any, aux_list: Tuple[Any, ...]) -> Tuple[Any, Any]:
        import jax.lax as lax, jax.numpy as jnp
        is_pre = phase == "prefill"
        par_s = self.plan.mode.prefill_cp_size if is_pre else self.plan.mode.decode_dp_size
        fn_w = (self.pre_w if is_pre else self.dec_w)["final_norm"]
        eps, has_fn, n_aux = self.m_cfg.rms_norm_eps, bool(self.plan.is_last_stage and fn_w is not None), len(aux_list)
        fkey = (f"{phase}_final", int(bucket), par_s, n_aux, has_fn)

        def _build() -> Callable[..., Any]:
            def _post(ho: Any, ix: Any, ax: Tuple[Any, ...]) -> Tuple[Any, Any]:
                ho = ho[ix] if par_s > 1 else ho
                if n_aux > 0:
                    ac = jnp.concatenate(ax, axis=-1)
                    ao = ac[ix] if par_s > 1 else ac
                else:
                    ao = jnp.zeros((1,), jnp.bfloat16)
                return ho, ao

            if has_fn:
                def _fin(h_in: Any, ix: Any, w_fn: Any, *ax: Any) -> Tuple[Any, Any]:
                    return _post(mod_norms.rms_norm(h_in, w_fn, eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax), ix, ax)
                return _fin

            def _fin_no_norm(h_in: Any, ix: Any, *ax: Any) -> Tuple[Any, Any]:
                return _post(h_in, ix, ax)
            return _fin_no_norm

        self._layer_exec.get_or_build(fkey, _build)
        if has_fn:
            return self._layer_exec.call_executable(fkey, (h, idx_d, fn_w, *aux_list), aot_head=(h, idx_d), aot_stable=fn_w, aot_tail=aux_list)
        return self._layer_exec.call_executable(fkey, (h, idx_d, *aux_list), aot_head=(h, idx_d), aot_stable=(), aot_tail=aux_list)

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
        args = (tok_d, pos_d, fmap, carry_d, self.dec_w["embed"]) if is_first else (tok_d, pos_d, fmap, carry_d)
        return self._layer_exec.call_executable(ekey, args, aot_head=(tok_d, pos_d, fmap, carry_d), aot_stable=(self.dec_w["embed"] if is_first else ()), aot_tail=())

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

        return spmd_mesh.shard_map_compat(jax, _layer, mesh=self.decode_mesh, in_specs=(dp_m, kv_sp, self.dec_specs["layer_spec"], dp_m, dp_m, dp_v, dp_v, dp_m), out_specs=(dp_m, kv_sp))

    def prefill(self, token_ids: Sequence[int], positions: Sequence[int], cu_q: Sequence[int], seq_lens: Sequence[int], block_tables: Sequence[Sequence[int]], num_seqs: int, *, slot_indices: Optional[Sequence[int]] = None, carry_hidden: Any = None, return_aux: bool = False) -> Any:
        import jax, jax.numpy as jnp, numpy as np
        self._ensure_kv_phase("prefill")
        mc = self.plan.mode
        cp_s, tp_s, tot = mc.prefill_cp_size, mc.prefill_tp_size, len(token_ids)
        unit = (2 * cp_s) if cp_s > 1 else 1
        bucket = next((b for b in self.plan.prefill_token_buckets if b >= max(tot, unit) and b % unit == 0), ((max(tot, unit) + unit - 1) // unit) * unit)
        has_prefix, (seq_ranks, loc_bt) = any(int(s) > 0 for s in seq_lens[:num_seqs]), self.kv_pool.assign_seq_pages(block_tables, slot_indices, batch_bucket=max(num_seqs, self.kv_pool.num_ranks))
        perm = spmd_mesh.cp_zigzag_perm(bucket, cp_s) if cp_s > 1 else list(range(bucket))
        tok_lin, wr_mat, pref_mat = np.zeros((bucket, 4), np.int32), np.zeros((bucket, 5), np.int32), np.zeros((self.seq_capacity, 2 + self.pages_per_seq), np.int32)
        wr_mat[:, 0] = spmd_mesh.cp_inv_perm(perm) if cp_s > 1 else perm
        for i in range(num_seqs):
            pref_mat[i, 0], pref_mat[i, 1] = int(seq_ranks[i]), int(seq_lens[i])
            pref_mat[i, 2 : 2 + min(self.pages_per_seq, len(loc_bt[i]))] = loc_bt[i][: self.pages_per_seq]
            for j in range(int(cu_q[i]), int(cu_q[i + 1])):
                p_j = int(positions[j])
                tok_lin[j], wr_mat[j, 1:5] = (int(token_ids[j]), p_j, i, 1), (int(seq_ranks[i]), int(loc_bt[i][p_j // self.page_size]), p_j % self.page_size, 1)
        rep_sh, tok_sp = spmd_mesh.make_sharding(self.prefill_mesh, ()), spmd_mesh.make_sharding(self.prefill_mesh, ("cp", None) if cp_s > 1 else ())
        if carry_hidden is not None and not self.plan.is_first_stage:
            ca = jnp.asarray(carry_hidden, jnp.bfloat16)
            ca = jnp.pad(ca, ((0, bucket - int(ca.shape[0])), (0, 0))) if int(ca.shape[0]) < bucket else ca[:bucket]
            carry_d = jax.device_put(ca[jnp.asarray(perm)] if cp_s > 1 else ca, tok_sp)
        else:
            carry_d = jax.device_put(jnp.zeros((1,), jnp.bfloat16), rep_sh)
        tok_d, wr_d, pref_d = jax.device_put(tok_lin[perm] if cp_s > 1 else tok_lin, tok_sp), jax.device_put(wr_mat, rep_sh), jax.device_put(pref_mat, rep_sh)
        inv_d = jax.device_put(wr_mat[:, 0], rep_sh)
        h, cos, sin = self._run_prefill_embed(bucket, tok_d, carry_d)
        cap_local = self._phase_geom(tp_s, return_aux)[6]
        bkey = (int(bucket), bool(has_prefix), cp_s, tp_s)
        h, aux_map = self._layer_exec.run_groups(
            h, self._layer_groups, phase="prefill", bucket_key=bkey,
            get_group_weights=lambda g: self.pre_w["layers"][g.layer_indices[0]],
            get_group_state=lambda g: self.kv_pool.layers[g.layer_indices[0]],
            set_group_state=lambda g, st: self.kv_pool.replace_layer(g.layer_indices[0], st),
            build_group_fn=lambda _g: self._build_prefill_layer(bucket, has_prefix),
            shared_args=(cos, sin, tok_d, wr_d, pref_d),
            donate_argnums=(1,),
            aux_layers=cap_local,
        )
        if self._layer_groups:
            lk = ("prefill", self._layer_groups[0].sig, bkey)
            self._pre_fns[lk] = self._layer_exec._jitted[lk]
        aux_list = tuple(aux_map[i] for i in cap_local)
        ho, ao = self._run_phase_final("prefill", bucket, h, inv_d, aux_list)
        return (ho[:tot], ao[:tot]) if return_aux else ho[:tot]

    def decode(self, token_ids: Sequence[int], positions: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], num_seqs: int, *, slot_indices: Optional[Sequence[int]] = None, carry_hidden: Any = None, return_aux: bool = False) -> Any:
        import jax, jax.numpy as jnp, numpy as np
        self._ensure_kv_phase("decode")
        dp_s, tp_s = self.plan.mode.decode_dp_size, self.plan.mode.decode_tp_size
        seq_ranks, loc_bt = self.kv_pool.assign_seq_pages(block_tables, slot_indices, batch_bucket=max(num_seqs, self.kv_pool.num_ranks))
        counts = [sum(1 for r in seq_ranks if r % dp_s == k) for k in range(dp_s)]
        if (rb := next((b for b in self.r_buckets if b >= max(1, max(counts) if counts else 1)), None)) is None:
            raise ValueError(f"Qwen3SpmdEngine decode rows/rank={max(counts)} exceeds r_buckets={self.r_buckets}")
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
            get_group_weights=lambda g: self.dec_w["layers"][g.layer_indices[0]],
            get_group_state=lambda g: self.kv_pool.layers[g.layer_indices[0]],
            set_group_state=lambda g, st: self.kv_pool.replace_layer(g.layer_indices[0], st),
            build_group_fn=lambda _g: self._build_decode_layer(rb),
            shared_args=(cos, sin, kvl_d, val_d, pi_d),
            donate_argnums=(1,),
            aux_layers=cap_local,
        )
        if self._layer_groups:
            lk = ("decode", self._layer_groups[0].sig, bkey)
            self._dec_fns[lk] = self._layer_exec._jitted[lk]
        aux_list = tuple(aux_map[i] for i in cap_local)
        ho, ao = self._run_phase_final("decode", rb, h, unp_d, aux_list)
        return (ho[:num_seqs], ao[:num_seqs]) if return_aux else ho[:num_seqs]

    def warmup(self) -> None:
        self.prefill([0], [0], [0, 1], [0], [[0]], 1)
        self.decode([0], [0], [1], [[0]], 1)
        self.kv_pool.reset_layers()

    def forward_stage(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        import jax, jax.numpy as jnp
        tids, seq_lens = [int(t) for t in inputs[INPUT_TOKEN_IDS]], [int(s) for s in inputs[INPUT_SEQ_LENS]]
        n, raw_cu = len(seq_lens), (inputs.get(INPUT_CU_SEQLENS) if inputs.get(INPUT_CU_SEQLENS) is not None else inputs.get("cu_q_lens"))
        if raw_cu is None:
            raise ValueError(f"Qwen3SpmdEngine.forward_stage requires {INPUT_CU_SEQLENS!r}")
        cu_q, bt = [int(c) for c in raw_cu], [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]]
        pos = [int(p) for p in inputs[INPUT_POSITIONS]] if inputs.get(INPUT_POSITIONS) is not None else batch_meta.infer_positions(cu_q, seq_lens)
        carry = inputs.get("stage_carry") if inputs.get("stage_carry") is not None else inputs.get("hidden_states")
        carry = bf16_wire.wire_to_jax(carry) if (carry is not None and not self.plan.is_first_stage and type(carry) in (tuple, list)) else carry
        cap, is_dec = bool(inputs.get("capture_aux_hidden", bool(self.capture_indices))), (n > 0 and all((cu_q[i + 1] - cu_q[i]) == 1 for i in range(n)) and str(inputs.get(INPUT_MODE, "")).upper() != "PREFILL")
        res = (self.decode(tids, pos, [seq_lens[i] + 1 for i in range(n)], bt, n, slot_indices=inputs.get("slot_indices"), carry_hidden=carry, return_aux=cap) if is_dec else self.prefill(tids, pos, cu_q, seq_lens, bt, n, slot_indices=inputs.get("slot_indices"), carry_hidden=carry, return_aux=cap))
        hid, aux_l, prior = (*(res if cap else (res, None)), inputs.get(AUX_HIDDEN_STATES_KEY))
        prior = bf16_wire.wire_to_jax(prior) if (prior is not None and type(prior) in (tuple, list)) else prior
        aux = jnp.concatenate([jax.device_put(jnp.asarray(prior, dtype=aux_l.dtype), aux_l.sharding), aux_l], axis=-1) if (prior is not None and aux_l is not None) else (aux_l if aux_l is not None else prior)
        return {"hidden_states": hid, **({} if self.plan.is_last_stage else {"stage_carry": hid}), **({AUX_HIDDEN_STATES_KEY: aux} if aux is not None else {})}


class Qwen3MtpProposer(mod_mtp.MtpDraftRunnerBase):
    def __init__(self, m_cfg: Qwen3Config, weights: Mapping[str, Any], pool: mod_dspark.DsparkJaxPool) -> None:
        self.m_cfg, self.w, self.pool, self.sm_scale = m_cfg, dict(weights), pool, 1.0 / math.sqrt(m_cfg.head_dim)
        self._step_jits: Dict[Any, Any] = {}
        self._logit_jit: Any = None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(label="qwen3_mtp")

    def _step_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, kv_lens: Any, block_tables: Any, kv_cache: Any, w: Mapping[str, Any]) -> Tuple[Any, Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        c, ps = self.m_cfg, int(self.pool.page_size)
        qh, kvh, hd, eps = c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps
        batch, max_pps = int(tok_ids.shape[0]), int(block_tables.shape[1])
        x = mod_mtp.mtp_fuse_hidden_embed(w["embed"][jnp.asarray(tok_ids, jnp.int32)], jnp.asarray(paired_h, w["embed"].dtype), w["enorm"], w["hnorm"], w["eh_proj"], eps=eps, jnp=jnp, lax=lax)
        cos, sin = mod_rope.rope_cos_sin(jnp.asarray(positions, jnp.int32), hd, c.rope_theta, out_dtype=jnp.bfloat16, jnp=jnp)
        q, k, v = _qwen3_qkv(x, w, cos, sin, qh, kvh, hd, eps, jnp, lax)
        cu_q = jnp.arange(batch + 1, dtype=jnp.int32)
        w_pos = jnp.maximum(jnp.asarray(kv_lens, jnp.int32) - jnp.int32(1), jnp.int32(0))
        w_slots = block_tables[jnp.arange(batch, dtype=jnp.int32), jnp.clip(w_pos // ps, 0, max_pps - 1)] * ps + (w_pos % ps)
        ao, upd = mod_dspark._dspark_noncausal_attn_traceable(q, k, v, kv_cache, jnp.asarray(kv_lens, jnp.int32), cu_q, block_tables, w_slots, ps, self.sm_scale, decode_only=True, use_rpa_kernel=False)
        h_out = mod_norms.rms_norm(_qwen3_post_attn(x, ao.reshape(batch, qh * hd), w, eps, 1, jax, jnp, lax), w["final_norm"], eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
        return h_out.astype(jnp.asarray(paired_h).dtype), upd

    def _commit_body_jax(self, tok_ids: Any, positions: Any, paired_h: Any, cu_q: Any, kv_lens: Any, block_tables: Any, kv_cache: Any, w: Mapping[str, Any]) -> Tuple[Any, Any]:
        import jax, jax.lax as lax, jax.numpy as jnp
        c, ps = self.m_cfg, int(self.pool.page_size)
        qh, kvh, hd, eps = c.num_heads, c.num_kv_heads, c.head_dim, c.rms_norm_eps
        n_tok, max_pps = int(tok_ids.shape[0]), int(block_tables.shape[1])
        n_seq = int(kv_lens.shape[0])
        x = mod_mtp.mtp_fuse_hidden_embed(w["embed"][jnp.asarray(tok_ids, jnp.int32)], jnp.asarray(paired_h, w["embed"].dtype), w["enorm"], w["hnorm"], w["eh_proj"], eps=eps, jnp=jnp, lax=lax)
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
        h_out = mod_norms.rms_norm(_qwen3_post_attn(x, ao.reshape(n_tok, qh * hd), w, eps, 1, jax, jnp, lax), w["final_norm"], eps, cast_before_scale=True, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
        return h_out, upd

    def greedy_sample(self, hiddens: Any) -> List[int]:
        return mod_mtp.mtp_greedy_sample_chunked(hiddens, self.w["lm_head"])

    def sample_tokens(self, hiddens: Any, *, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, rng_key: Any = None, chunk_rows: int = 4096) -> Any:
        return self.sample_tokens_with_lm_head(hiddens, self.w["lm_head"], temperature=temperature, top_k=top_k, top_p=top_p, rng_key=rng_key, chunk_rows=chunk_rows)

    def compute_logits(self, hiddens: Any) -> Any:
        if self._logit_jit is None:
            import jax, jax.numpy as jnp
            self._logit_jit = aot_compile.step_jit(jax)(lambda h, lm: jnp.asarray(h, jnp.float32) @ jnp.asarray(lm, jnp.float32).T)
        return self._logit_jit(hiddens, self.w["lm_head"])

    def draft_step_forward(self, token_ids: Sequence[int], positions: Sequence[int], paired_hiddens: Any, cu_q: Sequence[int], kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]], step: int) -> Any:
        del step
        import jax, numpy as np
        t_np, p_np, cu_np, kvl_np, bt_np = np.asarray(list(token_ids), np.int32), np.asarray(list(positions), np.int32), np.asarray(list(cu_q), np.int32), np.asarray(list(kv_lens), np.int32), self.pack_block_tables(block_tables)
        ph_in = paired_hiddens if mod_mtp._is_jax_array(paired_hiddens) else np.asarray(paired_hiddens, np.float32)
        ck = ("step", int(t_np.shape[0]), tuple(int(d) for d in bt_np.shape))
        if (fn := self._step_jits.get(ck)) is None:
            fn = self._step_jits.setdefault(ck, aot_compile.step_jit(jax, donate_argnums=(6,))(self._commit_body_jax))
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
            self._step_body_jax, self.w["lm_head"], np.asarray([int(t) for t in tokens], np.int32), sh_in,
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
        if (fn := self._step_jits.get(ck)) is None:
            def _commit_graph(acc_t: Any, p_hid: Any, pos_a: Any, cu_in: Any, kvl_in: Any, li_in: Any, kv_in: Any, tbl_a: Any, lm_w: Any, w_in: Any) -> Tuple[Any, Any, Any, Any]:
                c_hid, kv_u = self._commit_body_jax(acc_t, pos_a, p_hid, cu_in, kvl_in, tbl_a, kv_in, w_in)
                last_h = c_hid[jnp.asarray(li_in, jnp.int32)]
                return c_hid, mod_sampling.greedy_sample_chunked_jax(last_h, lm_w), last_h, kv_u
            fn = self._step_jits.setdefault(ck, aot_compile.step_jit(jax, donate_argnums=(6,))(_commit_graph))
        c_hid, first_t, last_h, kv_u = fn(t_a, ph_in, p_a, cu_a, kvl_a, li_a, self.pool.layers[0], bt_np, self.w["lm_head"], self.w)
        self.pool.replace_layer(0, kv_u)
        return mod_mtp.MtpCommitResult(self.split_rows_compiled(c_hid, cu_q), [int(v) for v in jax.device_get(first_t).tolist()], last_h, None, a_lens)

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mod_mtp.MtpRoundResult:
        import jax
        t_a, ph_in, p_a, cu_a, kvl_a, li_a, bt_np, cu_q, kv_lens, a_lens = self._prepare_commit_inputs(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, jax)
        c_hid, first_t, last_h, ids_out, hid_out, kv_out = mod_mtp.compiled_mtp_commit_and_propose(
            self._commit_body_jax, self._step_body_jax, self.w["lm_head"],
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
    return int(num_blocks), kind, Qwen3MtpProposer(m_cfg, {**{k: jnp.asarray(v, jnp.bfloat16) for k, v in raw.items()}, "embed": jnp.asarray(embed_w, jnp.bfloat16), "lm_head": jnp.asarray(lm_w, jnp.bfloat16)}, mod_dspark.DsparkJaxPool(1, int(num_blocks), int(page_size), m_cfg.num_kv_heads, m_cfg.head_dim))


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
        return self.base_state_panel(extra)

    def init(self) -> None:
        import numpy as np
        jax, cfg_map, model_dir = require_worker_jax(self.name, "init"), dict(self.config), self.config["model_path"]
        self.m_cfg, self.page_size = Qwen3Config.from_model_dir(model_dir), int(cfg_map.get("page_size", 128))
        devs = spmd_mesh.select_worker_devices(jax.devices(), cfg_map)
        if len(devs) == 8 and str(jax.default_backend()) == "tpu" and cfg_map.get("tp_size") is None and cfg_map.get("prefill_parallel_mode") in (None, "cp") and cfg_map.get("decode_parallel_mode") in (None, "dp") and int(cfg_map.get("cp_size", 1) or 1) == 4 and int(cfg_map.get("dp_size", 1) or 1) == 4 and self.m_cfg.num_kv_heads % 4 == 0:
            cfg_map = {**cfg_map, "prefill_parallel_mode": "cp_tp", "decode_parallel_mode": "dp_tp", "cp_size": 2, "dp_size": 2, "tp_size": 4}
        self._spmd_plan = self.spmd_plan = resolve_qwen3_spmd(cfg_map, visible_devices=len(devs), num_layers=self.m_cfg.num_layers)
        mc = self._spmd_plan.mode
        self.tp_size, num_blocks, self.is_first_stage, self.is_last_stage = max(mc.prefill_tp_size, mc.decode_tp_size), int(cfg_map["num_blocks"]), self._spmd_plan.is_first_stage, self._spmd_plan.is_last_stage
        self._arm_compile_cache(model_dir=model_dir, buckets=self._spmd_plan.decode_buckets, pages_per_seq=default_pages_per_seq(num_blocks, self.page_size, self.m_cfg.max_position_embeddings), num_layers=self.m_cfg.num_layers, page_size=self.page_size, num_pages=num_blocks, cfg_map=cfg_map)
        self._aot_dispatch = aot_compile.AotDispatcher() if aot_compile.aot_dispatch_enabled(cfg_map).value else None
        s_l, e_l = self._spmd_plan.layer_range if self._spmd_plan.layer_range is not None else (0, self.m_cfg.num_layers)
        self.layers = tuple(range(s_l, e_l))
        tensors = load_qwen3_tensors(model_dir, ["model.embed_tokens.weight"] + (["model.norm.weight"] if self._spmd_plan.is_last_stage else []) + [f"model.layers.{i}.{s}" for i in range(s_l, e_l) for s in _LMAP.values()])
        layers = [{"qkv": np.concatenate([tensors[f"model.layers.{i}.{_LMAP[k]}"] for k in ("q_proj", "k_proj", "v_proj")], axis=0), "gate_up": np.concatenate([tensors[f"model.layers.{i}.{_LMAP[k]}"] for k in ("gate_proj", "up_proj")], axis=0), "o": tensors[f"model.layers.{i}.{_LMAP['o_proj']}"], "down": tensors[f"model.layers.{i}.{_LMAP['down_proj']}"], **{k: tensors[f"model.layers.{i}.{_LMAP[k]}"] for k in ("q_norm", "k_norm", "ln1", "ln2")}} if s_l <= i < e_l else None for i in range(self.m_cfg.num_layers)]
        embed_raw, final_norm_raw = tensors["model.embed_tokens.weight"], tensors.get("model.norm.weight")
        del tensors
        kv_ranks = max(mc.decode_dp_size, mc.prefill_cp_size) if (mc.uses_dp or mc.uses_cp) else 1
        if num_blocks < kv_ranks:
            raise ValueError(f"num_blocks={num_blocks} must be >= kv_ranks={kv_ranks}")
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
        if self._spmd_engine is None:
            raise RuntimeError("on_async_reset requires initialized Qwen3SpmdEngine")
        self._spmd_engine.kv_pool.reset_layers()
        self._spmd_engine.future_token_map = self._future_token_ids_map = None

    def update_device_future_map(self, slot_indices: Any, tokens_or_rows: Any, valid_mask: Any = None) -> Any:
        if self._spmd_engine is not None and self._spmd_engine.token_substitutor.enabled:
            self._spmd_engine.update_future_map(slot_indices, tokens_or_rows, valid_mask)
        if self.token_substitutor is not None and self.token_substitutor.enabled:
            return super().update_device_future_map(slot_indices, tokens_or_rows, valid_mask)
        return None if self._spmd_engine is None else self._spmd_engine.future_token_map

    def _dispatch_dspark(self, inputs: Dict[str, Any], phase: str) -> Tuple[Any, Any, Dict[str, Any]]:
        if self._dspark_proposer is None:
            raise async_chain.PreEnqueueError(f"dspark {phase} requires initialized DSpARK proposer")
        if phase == "commit":
            raw_h = inputs.get(MTP_INPUT_SEED_HIDDENS)
            if raw_h is None:
                raw_h = inputs.get(AUX_HIDDEN_STATES_KEY)
            if raw_h is None:
                raise async_chain.PreEnqueueError("dspark commit requires seed_hiddens or seed_hiddens_handle")
            if mod_mtp._is_jax_array(raw_h):
                h_dev = mod_mtp.align_array_to_ref(raw_h, self._dspark_proposer.pool.layers[0], require_worker_jax(self.name, "dspark"))
            else:
                w = TensorPayload.from_wire(raw_h)
                w.validate()
                h_dev = mod_mtp.mtp_hidden_from_wire(w.data, list(w.shape))
            out = self._dspark_proposer.commit_forward(inputs, h_dev)
        else:
            out = self._dspark_proposer.propose_forward(inputs)
        return out, None, async_chain.make_forward_meta(total_tokens=int(out.shape[0]), bucket_rows=int(out.shape[0]), hidden_size=int(out.shape[1]), mode=f"dspark_{phase}", num_seqs=len(inputs.get(INPUT_SEQ_LENS, ())))

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        if (d_phase := mod_dspark.validate_dspark_phase(inputs)) is not None:
            return self._dispatch_dspark(inputs, d_phase)
        if self._spmd_engine is None:
            raise RuntimeError("Qwen3Runner is not initialized (call init() first)")
        mode, tids, cu_q = inputs.get(INPUT_MODE, MODE_DECODE), [int(t) for t in inputs[INPUT_TOKEN_IDS]], [int(c) for c in inputs[INPUT_CU_SEQLENS]]
        seq_lens, bt, q_lens = [int(s) for s in inputs[INPUT_SEQ_LENS]], [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]], inputs.get(INPUT_Q_LENS)
        pos = [int(p) for p in inputs[INPUT_POSITIONS]] if inputs.get(INPUT_POSITIONS) is not None else batch_meta.infer_positions(cu_q, seq_lens)
        num_seqs, all_dec, cap, slots = len(seq_lens), (all(int(q) == 1 for q in q_lens) if q_lens is not None else mode == MODE_DECODE), bool(inputs.get("capture_aux_hidden", False)), inputs.get("slot_indices")
        res = (self._spmd_engine.decode(tids, pos, [seq_lens[i] + (int(q_lens[i]) if q_lens is not None else 1) for i in range(num_seqs)], bt, num_seqs, slot_indices=slots, return_aux=cap) if all_dec else self._spmd_engine.prefill(tids, pos, cu_q, seq_lens, bt, num_seqs, slot_indices=slots, return_aux=cap))
        hid, aux = res if cap else (res, None)
        if all_dec and num_seqs > 0 and self._spmd_engine.plan.is_last_stage:
            update_future_map_greedy(self._spmd_engine, hid, self._spmd_engine.dec_w.get("embed"), inputs, num_seqs, align_hidden=False, update_fn=self._spmd_engine.update_future_map)
        return hid, aux, async_chain.make_forward_meta(total_tokens=len(tids), bucket_rows=int(hid.shape[0]), hidden_size=self.m_cfg.hidden_size, mode=mode, num_seqs=num_seqs, bucket=f"{'dp' if all_dec else 'cp'}{int(hid.shape[0])}")

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        ph = mod_dspark.validate_dspark_phase(inputs)
        if ph is not None and not self.async_enabled:
            return mod_dspark.forward_dspark_payload(self._dspark_proposer, inputs, ph)
        return super(Qwen3Runner, self).forward(inputs)

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self._spmd_engine is None:
            return self.forward(inputs)
        res = self._spmd_engine.forward_stage(inputs)
        out: Dict[str, Any] = {"hidden_states": bf16_wire.jax_to_wire(res["hidden_states"])}
        return attach_aux_hidden_states(out, bf16_wire.jax_to_wire(res[AUX_HIDDEN_STATES_KEY])) if res.get(AUX_HIDDEN_STATES_KEY) is not None else out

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
