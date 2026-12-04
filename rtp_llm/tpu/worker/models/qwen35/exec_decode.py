# -*- coding: utf-8 -*-
"""Qwen3.5 per-group compiled SPMD executor (hybrid-cycle launch, decode execution, precompilation)."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import PrefillWarmupPlan, RuntimeCompileError
from rtp_llm.tpu.worker.modules.attention import gdn_kda as mod_gdn, gqa_rpa as mod_rpa
from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm, norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.runtime import aot_compile as rt_aot, batch_meta as rt_meta, layer_compile as rt_lc, pd_wire as rt_pd, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    SpmdForwardOutput, decode_bucket_of, pack_dp_batch_stateless, permute_mixed_inputs, permute_mrope_positions,
    resolve_decode_buckets, resolve_fixed_pages_per_seq, resolve_mixed_batch_plan, select_dp_batch_ranks, unpermute_mixed_output,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    LAYER_FULL, LAYER_LINEAR, _m, local_qwen35_config, mrope_cos_sin_device, resolve_qwen35_prefill_contract, rope_cos_sin_device,
)
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import (
    _dense_dot, _eval_ffn_layer, _run_transformer_layer, forward_split_by_s_max, run_prefill_step,
)
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnPoolResidentOut, GdnStackStates, SpmdGdnPool, SpmdKvPool, _cached_gather_bucket_fn, build_spmd_gdn_pool,
    prewarm_gdn_pool_helpers, resolve_gdn_admit_buckets, resolve_gdn_pool_slots, scatter_gdn_pool_from_stacked,
    scatter_gdn_pool_host,
)
from rtp_llm.tpu.worker.models.qwen35.warmup_plan import run_qwen35_precompile_plan
from rtp_llm.tpu.worker.models.qwen35.weights import Qwen35LayerWeights, SpmdStageWeights, _ep_axis_for


def _run_dp_verify_layer(
    x: Any, lw: Qwen35LayerWeights, kind: str, is_moe: bool, cfg: Qwen35Config, lcfg: Qwen35Config,
    c_in_l: Any, r_in_l: Any, kv_l: Any, cos: Any, sin: Any, sl_a: Any, cu_q_a: Any, bt_a: Any, q_len: int,
    ep_ax: Any, ep_sz: int, tp_ax: Any, tp_sz: int, gmm_pre: bool, sm_scale: float, jax: Any, jnp: Any, lax: Any,
    verify_w: int = 0,
) -> Any:
    xn = mod_norms.zero_centered_rms_norm(x, lw.ln1, eps=cfg.rms_norm_eps, out_dtype=x.dtype, jnp=jnp, lax=lax)
    c_out = r_out = kv_out = c_hist_stk = r_hist_stk = None
    n_tok = int(x.shape[0])
    q_lens = cu_q_a[1:] - cu_q_a[:-1]
    vw = max(0, int(verify_w))
    if kind == LAYER_LINEAR:
        nk_l, nv_l = lcfg.linear_num_key_heads, lcfg.linear_num_value_heads
        dk, dv, ker = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim
        qkv, z = _dense_dot(xn, lw.qkv_w, lw.qkv_s, lax, jnp), _dense_dot(xn, lw.z_w, lw.z_s, lax, jnp)
        ar, br = _dense_dot(xn, lw.a_w, lw.a_s, lax, jnp), _dense_dot(xn, lw.b_w, lw.b_s, lax, jnp)
        c_cur, r_cur = c_in_l, r_in_l
        c_hist, r_hist = ([c_cur] if vw > 0 else None), ([r_cur] if vw > 0 else None)
        core_all = jnp.zeros((n_tok, nv_l, dv), jnp.float32)
        for s_t in range(int(q_len)):
            tok_ix = jnp.clip(cu_q_a[:-1] + jnp.int32(s_t), 0, max(0, n_tok - 1))
            act = s_t < q_lens
            core_t, c_new, r_new = mod_gdn.gdn_decode_xla_step(
                qkv[tok_ix], br[tok_ix], ar[tok_ix], c_cur, r_cur, lw.conv1d, lw.A_log, lw.dt_bias,
                nk=nk_l, nv=nv_l, dk=dk, dv=dv, ker=ker, q=1, v3_layout=False, jnp=jnp, lax=lax,
            )
            c_cur = jnp.where(act[:, None, None], c_new, c_cur)
            r_cur = jnp.where(act[:, None, None, None], r_new, r_cur)
            if vw > 0 and (s_t + 1) < vw:
                c_hist.append(c_cur)
                r_hist.append(r_cur)
            core_all = core_all.at[jnp.where(act, tok_ix, jnp.int32(n_tok))].set(core_t[:, 0], mode="drop")
        c_out, r_out = c_cur, r_cur
        if vw > 0:
            while len(c_hist) < vw:
                c_hist.append(c_cur)
                r_hist.append(r_cur)
            c_hist_stk, r_hist_stk = jnp.stack(c_hist[:vw], axis=1), jnp.stack(r_hist[:vw], axis=1)
        normed = mod_norms.gated_rms_norm(
            core_all.reshape(-1, dv), z.reshape(-1, dv), lw.gdn_norm, gate_type="silu", eps=1e-6, out_dtype=x.dtype, jnp=jnp, lax=lax
        ).reshape(n_tok, nv_l * dv)
        attn_out = _dense_dot(normed, lw.out_w, lw.out_s, lax, jnp)
    else:
        nh_l, nkv_l, hd = lcfg.num_attention_heads, lcfg.num_key_value_heads, cfg.head_dim
        qr = _dense_dot(xn, lw.q_w, lw.q_s, lax, jnp)
        if cfg.attn_output_gate:
            q4 = qr.reshape(-1, nh_l, 2, hd)
            q_h, gate = q4[:, :, 0, :], q4[:, :, 1, :].reshape(-1, nh_l * hd)
        else:
            q_h, gate = qr.reshape(-1, nh_l, hd), None
        k_h = _dense_dot(xn, lw.k_w, lw.k_s, lax, jnp).reshape(-1, nkv_l, hd)
        v_h = _dense_dot(xn, lw.v_w, lw.v_s, lax, jnp).reshape(-1, nkv_l, hd)
        q_r = mod_rope.apply_partial_rope(mod_norms.zero_centered_rms_norm(q_h, lw.q_norm, eps=cfg.rms_norm_eps, out_dtype=q_h.dtype, jnp=jnp, lax=lax), cos, sin, jnp=jnp)
        k_r = mod_rope.apply_partial_rope(mod_norms.zero_centered_rms_norm(k_h, lw.k_norm, eps=cfg.rms_norm_eps, out_dtype=k_h.dtype, jnp=jnp, lax=lax), cos, sin, jnp=jnp)
        kv_dt = kv_l.dtype
        n_pages = int(kv_l.shape[0])
        valid_row = jnp.any((bt_a >= 0) & (bt_a < n_pages), axis=-1) & (q_lens > 0)
        n_valid = jnp.sum(valid_row, dtype=jnp.int32)
        kv_lens = jnp.where(valid_row, jnp.maximum(sl_a, 0) + q_lens, jnp.int32(0))
        bt_safe = jnp.clip(bt_a, 0, max(0, n_pages - 1)).reshape(-1)
        dist = jnp.stack([jnp.int32(0), jnp.int32(0), n_valid])
        core, kv_out = mod_rpa.resolve_rpa_fn(head_dim=hd)(
            q_r.astype(kv_dt), k_r.astype(kv_dt), v_h.astype(kv_dt), kv_l, kv_lens, bt_safe, cu_q_a, dist, update_kv_cache=True, sm_scale=sm_scale
        )
        cf = core.reshape(-1, nh_l * hd)
        if gate is not None:
            cf = cf * mod_norms.sigmoid(gate.astype(jnp.float32), jnp=jnp).astype(cf.dtype)
        attn_out = _dense_dot(cf, lw.o_w, lw.o_s, lax, jnp)
    if tp_ax is not None and tp_sz > 1:
        attn_out = lax.psum(attn_out, tp_ax)
    h = x + attn_out
    ffn_in = mod_norms.zero_centered_rms_norm(h, lw.ln2, eps=cfg.rms_norm_eps, out_dtype=h.dtype, jnp=jnp, lax=lax)
    ffn_out = _eval_ffn_layer(ffn_in, lw, is_moe, cfg.num_experts_per_tok, cfg.num_experts, ep_ax, ep_sz, tp_ax, tp_sz, gmm_pre, jax, jnp, lax)
    return ((h + ffn_out).astype(x.dtype), c_out, r_out, kv_out, c_hist_stk, r_hist_stk) if vw > 0 else ((h + ffn_out).astype(x.dtype), c_out, r_out, kv_out)


class Qwen35SpmdExecutor:
    def __init__(
        self,
        weights: SpmdStageWeights,
        kv_pool: SpmdKvPool,
        gmm_fn: Any = None,
        *,
        gmm_rhs_pre: bool = False,
        cfg_map: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.w = weights
        self.kv = kv_pool
        self.cfg = weights.cfg
        self.mode_cfg = weights.mode_cfg
        self.stage = weights.stage
        self.stage_devices = weights.stage_devices
        self.gmm_fn = gmm_fn
        self.gmm_rhs_pre = bool(gmm_rhs_pre)
        owned = self.stage.loaded_layers()
        self.stage_gdn_layers = tuple(i for i in owned if self.cfg.layer_kind(i) == LAYER_LINEAR)
        self.stage_full_attn_layers = tuple(i for i in owned if self.cfg.layer_kind(i) == LAYER_FULL)
        self._p_gdn = len(self.stage_gdn_layers)
        self._p_full = len(self.stage_full_attn_layers)
        self.primary_device = self.stage_devices[0]
        self.tp_size = max(1, int(self.mode_cfg.prefill_tp_size), int(self.mode_cfg.decode_tp_size))
        self.local_cfg = local_qwen35_config(self.cfg, self.tp_size)
        self._reuse_cache = bool(rt_meta.resolve_flag(cfg_map, "reuse_cache", default=False).value)
        self.pages_per_seq = resolve_fixed_pages_per_seq(self.cfg, kv_pool.pages_per_rank, kv_pool.page_tokens, cfg_map)
        w_sb.require_worker_jax()
        pools_map = _m(cfg_map, "pools")
        gdn_slots = int(
            _m(cfg_map, "state_slots")
            or (_m(pools_map, "state_slots") if type(pools_map) is dict else 0)
            or 64
        )
        self.prefill_contract = resolve_qwen35_prefill_contract(
            self.cfg,
            cfg_map,
            pages_per_rank=kv_pool.pages_per_rank,
            page_tokens=kv_pool.page_tokens,
            cp_size=self.mode_cfg.prefill_cp_size,
            tp_size=self.tp_size,
            gdn_slots=gdn_slots,
            kv_num_blocks=kv_pool.num_blocks,
        )
        self._pd_role = str(_m(cfg_map, "pd_role") or "").strip().lower()
        self._warmup_capture_aux = bool(
            _m(cfg_map, "warmup_capture_aux", False)
            or _m(cfg_map, "capture_aux_hidden", False)
            or self.cfg.mtp_num_hidden_layers > 0
            or int(_m(cfg_map, "gen_num_per_cycle") or 1) > 1
            or int(_m(cfg_map, "num_nextn_predict_layers") or 0) > 0
            or _m(cfg_map, "mtp_num_blocks") is not None
        )
        self._prefill_buckets = self.prefill_contract.q_buckets
        dec_b = resolve_decode_buckets(cfg_map, dp_size=self.mode_cfg.decode_dp_size)
        self._warmup_verify_rw = max(
            1,
            int(_m(cfg_map, "gen_num_per_cycle") or 1),
            int(_m(cfg_map, "num_nextn_predict_layers") or 0) + 1,
            self.cfg.mtp_num_hidden_layers + 1,
        )
        self._warmed_verify_qs: Tuple[int, ...] = ()
        self._s_max = int(self.prefill_contract.s_max)
        self._prefill_seq_cap = self._s_max
        self._prefill_guard_armed = False
        self._zero_mm_cache: Dict[int, Tuple[Any, Any]] = {}
        self.spmd_plan = SpmdPlanSpec(
            replace(self.mode_cfg, pp_size=1, pp_rank=0), (self.stage.layer_start, self.stage.layer_end),
            self.stage.is_first_stage, self.stage.is_last_stage, self._prefill_buckets, dec_b,
        )
        self.step_exec = SpmdStepExecutor(self.spmd_plan, cfg_map, devices=self.stage_devices)
        self.step_exec.prefill_mesh, self.step_exec.decode_mesh = weights.prefill_mesh, weights.decode_mesh
        self._aot, self.precompile_workers = self.step_exec.aot, rt_aot.precompile_workers_from(cfg_map)
        self._layer_exec = self.layer_exec = rt_lc.CompiledLayerExecutor(aot_dispatcher=self._aot, label="qwen35")
        self._layer_sigs = tuple((self.cfg.layer_kind(i), self.cfg.is_moe_layer(i)) for i in owned)
        self._layer_groups = rt_lc.plan_layer_groups(self._layer_sigs)
        self._gdn_idx, self._full_idx, gi, fi = [], [], 0, 0
        for i in owned:
            is_gdn = self.cfg.layer_kind(i) == LAYER_LINEAR
            self._gdn_idx.append(gi if is_gdn else -1)
            self._full_idx.append(-1 if is_gdn else fi)
            gi += int(is_gdn)
            fi += int(not is_gdn)
        self._prefill_step_keys, self._decode_step_keys = set(), set()
        self.compiled_prefill_keys, self.compiled_decode_keys = [], []
        self.warmed_prefill_buckets, self.warmed_decode_buckets = [], []
        self._rep_pre, self._rep_dec = rt_mesh.make_sharding(weights.prefill_mesh, ()), rt_mesh.make_sharding(weights.decode_mesh, ())
        raw_taps = _m(cfg_map, "reuse_tap_slots")
        self._reuse_tap_slots_explicit: Optional[int] = (
            max(0, int(raw_taps)) if (self._reuse_cache and self._p_gdn > 0 and raw_taps is not None) else None
        )
        self._reuse_tap_slots = self.tap_slots_for_bucket(max(self._prefill_buckets))
        self._gdn_verify_w = 5
        self._gdn_pool_lock = threading.RLock()
        self.gdn_pool_slots = resolve_gdn_pool_slots(self.mode_cfg.decode_dp_size, min_slots=gdn_slots)
        self.gdn_pool: Optional[SpmdGdnPool] = None
        if self._p_gdn > 0 and self._pd_role != "prefill":
            jax, _, jnp = w_sb.require_worker_jax()
            dax_p = "dp" if (self.mode_cfg.decode_dp_size > 1 and "dp" in weights.decode_mesh.axis_names) else None
            self.gdn_pool = build_spmd_gdn_pool(
                self.cfg, self._p_gdn, self.gdn_pool_slots, self.tp_size, weights.decode_mesh, jax, jnp,
                dp_ax=dax_p, verify_w=self._gdn_verify_w,
            )

    def tap_slots_for_bucket(self, tb: int) -> int:
        if not (self._reuse_cache and self._p_gdn > 0):
            return 0
        if self._reuse_tap_slots_explicit is not None:
            return self._reuse_tap_slots_explicit
        ps = max(1, int(self.kv.page_tokens))
        return min(64, max(1, (int(tb) + ps - 1) // ps))

    def prefill_seq_cap_for(self, n_r: int) -> int:
        del n_r
        return int(self._s_max)

    def zero_mm_buffers(self, tb: int, tok_sh: Any, pos_sh: Any) -> Tuple[Any, Any]:
        key = int(tb)
        if key in self._zero_mm_cache:
            return self._zero_mm_cache[key]
        jax, _, jnp = w_sb.require_worker_jax()
        mm_emb = jax.device_put(jnp.zeros((int(tb), int(self.cfg.hidden_size)), jnp.bfloat16), tok_sh)
        mm_mask = jax.device_put(jnp.zeros((int(tb),), jnp.bool_), pos_sh)
        pair = (mm_emb, mm_mask)
        if len(self._zero_mm_cache) < 16:
            self._zero_mm_cache[int(tb)] = pair
        return pair

    def _check_prefill_runtime_compile(self, key: Any) -> None:
        if self._prefill_guard_armed and key not in self._layer_exec._jitted:
            raise RuntimeCompileError(
                f"Unexpected runtime prefill compile after warmup for key={key!r} "
                f"(warmed={len(self._layer_exec._jitted)})"
            )

    @property
    def _prefill_jitted(self) -> Dict[Any, Any]:
        return {k: v for k, v in self._layer_exec._jitted.items() if k[0] == "prefill"}

    @property
    def _decode_jitted(self) -> Dict[Any, Any]:
        return {k: v for k, v in self._layer_exec._jitted.items() if k[0] == "decode"}

    def _norm_keys(self, seq_keys: Any, block_tables: Sequence[Sequence[int]], n: int) -> List[Any]:
        bt = lambda i: block_tables[i] if i < len(block_tables) else ()
        blk_key = lambda row, i: ("blk", int(row[0])) if (row and int(row[0]) > 0) else ("seq", i)
        if seq_keys is None:
            return [blk_key(bt(i), i) for i in range(n)]
        out: List[Any] = []
        for i, k in enumerate(seq_keys):
            if type(k) is int and k > 0:
                out.append(("blk", k))
            elif k is None:
                out.append(blk_key(bt(i), i))
            else:
                out.append(k)
        return out

    def _dec_sharding(self) -> Tuple[Any, int, Optional[str], Any, Any]:
        mesh = self.w.decode_mesh
        dp_s = max(1, int(self.mode_cfg.decode_dp_size))
        dax = "dp" if (dp_s > 1 and "dp" in mesh.axis_names) else None
        tok_sh = rt_mesh.make_sharding(mesh, (dax,) if dax else ())
        bt_sh = rt_mesh.make_sharding(mesh, (dax, None) if dax else ())
        return mesh, dp_s, dax, tok_sh, bt_sh

    def _mesh_axes(
        self, is_prefill: bool
    ) -> Tuple[Any, Optional[str], Optional[str], Optional[str], int, int, Any, int, Optional[str]]:
        mesh = self.w.prefill_mesh if is_prefill else self.w.decode_mesh
        cp_ax = "cp" if (is_prefill and "cp" in mesh.axis_names and mesh.shape["cp"] > 1) else None
        dp_ax = "dp" if ((not is_prefill) and "dp" in mesh.axis_names and mesh.shape["dp"] > 1) else None
        tp_ax = "tp" if ("tp" in mesh.axis_names and mesh.shape["tp"] > 1) else None
        cp_sz = mesh.shape[cp_ax] if cp_ax else 1
        tp_sz = mesh.shape[tp_ax] if tp_ax else 1
        ep_sz = max(1, int(self.mode_cfg.prefill_ep_size if is_prefill else self.mode_cfg.decode_ep_size))
        return mesh, cp_ax, dp_ax, tp_ax, cp_sz, tp_sz, _ep_axis_for(mesh, ep_sz), ep_sz, (cp_ax if is_prefill else dp_ax)

    def _record_bucket_key(self, is_prefill: bool, bkey: Any) -> None:
        seen, lst = (self._prefill_step_keys, self.compiled_prefill_keys) if is_prefill else (self._decode_step_keys, self.compiled_decode_keys)
        if bkey not in seen:
            seen.add(bkey)
            lst.append(bkey)

    def _get_embed_fn(self, *, is_prefill: bool, tb: int, stage_entry: bool) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", "embed", tb, stage_entry, self._p_full > 0)
        if is_prefill:
            self._check_prefill_runtime_compile(key)

        def _build() -> Any:
            jax, _, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P

            mesh, _, _, _, _, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp = P()
            tok_sp = P(tok_ax, None) if tok_ax else P()
            ent_sp = P(tok_ax, None) if (stage_entry and tok_ax) else (P(tok_ax) if tok_ax else rep_sp)
            need_rope = self._p_full > 0
            pos_sp = ((P(None, tok_ax) if is_prefill else P(tok_ax)) if tok_ax else rep_sp) if need_rope else None
            pf, theta, sec, hd = self.cfg.partial_rotary_factor, self.cfg.rope_theta, self.cfg.mrope_section, self.cfg.head_dim
            cos_sp = (P(tok_ax, None) if tok_ax else rep_sp) if need_rope else None

            if is_prefill and not stage_entry:
                mask_sp = P(tok_ax) if tok_ax else rep_sp

                def _body_mm(entry: Any, pos_a: Any, mm_emb: Any, mm_mask: Any, emb: Any) -> Any:
                    tok_e = emb[entry].astype(jnp.bfloat16)
                    x = jnp.where(mm_mask[:, None], mm_emb.astype(jnp.bfloat16), tok_e)
                    if not need_rope:
                        return x, None, None
                    cos, sin = mrope_cos_sin_device(pos_a, hd, pf, theta, sec, jnp)
                    return x, cos, sin

                return rt_mesh.shard_map_compat(
                    jax,
                    _body_mm,
                    mesh=mesh,
                    in_specs=(ent_sp, pos_sp, tok_sp, mask_sp, rep_sp),
                    out_specs=(tok_sp, cos_sp, cos_sp),
                )

            def _body(entry: Any, pos_a: Any, emb: Any) -> Any:
                x = entry.astype(jnp.bfloat16) if stage_entry else emb[entry].astype(jnp.bfloat16)
                if not need_rope:
                    return x, None, None
                if is_prefill:
                    cos, sin = mrope_cos_sin_device(pos_a, hd, pf, theta, sec, jnp)
                else:
                    cos, sin = rope_cos_sin_device(pos_a, hd, pf, theta, jnp)
                return x, cos, sin

            return rt_mesh.shard_map_compat(
                jax, _body, mesh=mesh, in_specs=(ent_sp, pos_sp, None if stage_entry else rep_sp), out_specs=(tok_sp, cos_sp, cos_sp)
            )

        return key, self._layer_exec.get_or_build(key, _build)

    def _get_group_fn(
        self, sig: Tuple[Tuple[str, bool], ...], *, is_prefill: bool, tb: int, pps: int,
        sample_weights: Tuple[Qwen35LayerWeights, ...], q_len: int = 1, use_gdn_pool: bool = False,
    ) -> Tuple[Any, Any]:
        k_taps = self.tap_slots_for_bucket(tb) if is_prefill else 0
        q_v = 1 if is_prefill else max(1, int(q_len))
        use_pool = (not is_prefill) and bool(use_gdn_pool) and self._p_gdn > 0
        if is_prefill:
            key: Any = ("prefill", sig, tb, pps, k_taps) if k_taps > 0 else ("prefill", sig, tb, pps)
            self._check_prefill_runtime_compile(key)
        elif use_pool:
            key = ("decode_pool", sig, tb, pps, q_v)
        elif q_v == 1:
            key = ("decode", sig, tb, pps)
        else:
            key = ("decode_mq", sig, tb, pps, q_v)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import NamedSharding, PartitionSpec as P

            mesh, cp_ax, dp_ax, tp_ax, cp_sz, tp_sz, ep_ax, ep_sz, tok_ax = self._mesh_axes(is_prefill)
            rep_sp, tok_sp = P(), (P(tok_ax, None) if tok_ax else P())
            sm_scale = float(self.cfg.head_dim) ** -0.5
            gdn_dax = None if is_prefill else dp_ax
            c_sp, r_sp = P(gdn_dax, tp_ax, None), P(gdn_dax, tp_ax, None, None)
            ch_sp, rh_sp = P(gdn_dax, None, tp_ax, None), P(gdn_dax, None, tp_ax, None, None)
            kv_sp = self.kv.prefill_spec if is_prefill else self.kv.decode_spec
            st_sp = tuple((((c_sp, r_sp, ch_sp, rh_sp) if use_pool else (c_sp, r_sp)) if k == LAYER_LINEAR else kv_sp) for k, _ in sig)
            w_sp = jax.tree_util.tree_map(lambda a: (a.sharding.spec if type(a.sharding) is NamedSharding else rep_sp) if (rt_pd.is_jax_array(a) and a.ndim > 0) else rep_sp, sample_weights)
            cos_sp = (P(tok_ax, None) if tok_ax else rep_sp) if self._p_full > 0 else None
            if is_prefill:
                cp_s1 = P(cp_ax) if cp_ax else rep_sp
                meta_sp: Any = (cos_sp, cos_sp, rep_sp, rep_sp, rep_sp, cp_s1, cp_s1, cp_s1, rep_sp, rep_sp, rep_sp, rep_sp, *((cp_s1,) if k_taps > 0 else ()))
            else:
                dp_s1 = (P(dp_ax) if dp_ax else rep_sp) if self._p_full > 0 else None
                dp_s2 = (P(dp_ax, None) if dp_ax else rep_sp) if self._p_full > 0 else None
                dp_s1_b, cu_sp = (P(dp_ax) if dp_ax else rep_sp), (P(dp_ax) if dp_ax else rep_sp)
                meta_sp = (cos_sp, cos_sp, dp_s1, dp_s2, dp_s1_b, dp_s1_b, dp_s1_b, *((cu_sp,) if q_v > 1 else ())) if use_pool else (cos_sp, cos_sp, dp_s1, dp_s2, rep_sp, *((cu_sp,) if q_v > 1 else ()))
            tap_out_sp = tuple((P(None, tp_ax, None), P(None, tp_ax, None, None)) if k == LAYER_LINEAR else None for k, _ in sig) if k_taps > 0 else None
            out_sp: Any = (tok_sp, st_sp, tap_out_sp) if k_taps > 0 else (tok_sp, st_sp)

            def _body(x: Any, grp_state: Any, grp_w: Any, meta: Any) -> Any:
                slot_a = rb_a = act_slot = None
                if is_prefill:
                    cos, sin, sl_a, cu_a, bt_a, val_a, st_a, sid_a, ow_a, nr, n_dec, has_g = meta[:12]
                    tap_a = meta[12] if k_taps > 0 else None
                elif use_pool:
                    cos, sin, sl_a, bt_a, has_g, slot_a, rb_a = meta[:7]
                    cu_q_a = meta[7] if q_v > 1 else None
                    act_slot = slot_a >= 0
                    val_a, cu_a, st_a, sid_a, ow_a, tap_a, nr, n_dec = act_slot, None, None, None, None, None, 0, 0
                elif q_v > 1:
                    cos, sin, sl_a, bt_a, has_g, cu_q_a = meta
                else:
                    cos, sin, sl_a, bt_a, has_g = meta
                    val_a, cu_a, st_a, sid_a, ow_a, tap_a, nr, n_dec = jnp.ones((int(x.shape[0]),), jnp.bool_), None, None, None, None, None, 0, 0
                out_st, out_taps = [], []
                for j, (kind, is_moe) in enumerate(sig):
                    lw = grp_w[j]
                    if kind == LAYER_LINEAR and use_pool:
                        c_pl, r_pl, ch_pl, rh_pl = grp_state[j]
                        nsl_loc, vw = int(c_pl.shape[0]), int(ch_pl.shape[1])
                        safe_sl = jnp.clip(slot_a, 0, max(0, nsl_loc - 1))
                        scat_sl = jnp.where(act_slot, safe_sl, jnp.int32(nsl_loc))
                        rb_clip, use_rb = jnp.clip(rb_a, 0, max(0, vw - 1)), rb_a >= 0
                        c_pick = jnp.where(use_rb[:, None, None], ch_pl[safe_sl, rb_clip], c_pl[safe_sl])
                        r_pick = jnp.where(use_rb[:, None, None, None], rh_pl[safe_sl, rb_clip], r_pl[safe_sl])
                        c_in = jnp.where(has_g[:, None, None], c_pick, jnp.zeros_like(c_pick))
                        r_in = jnp.where(has_g[:, None, None, None], r_pick, jnp.zeros_like(r_pick))
                        if q_v > 1:
                            x, c_n, r_n, _, ch_n, rh_n = _run_dp_verify_layer(
                                x, lw, kind, is_moe, self.cfg, self.local_cfg, c_in, r_in, None, cos, sin, sl_a, cu_q_a, bt_a,
                                q_v, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax, verify_w=vw,
                            )
                            out_st.append((
                                c_pl.at[scat_sl].set(c_n.astype(c_pl.dtype), mode="drop"),
                                r_pl.at[scat_sl].set(r_n.astype(r_pl.dtype), mode="drop"),
                                ch_pl.at[scat_sl].set(ch_n.astype(ch_pl.dtype), mode="drop"),
                                rh_pl.at[scat_sl].set(rh_n.astype(rh_pl.dtype), mode="drop"),
                            ))
                        else:
                            res_l = _run_transformer_layer(
                                x, lw, kind, is_moe, self.cfg, self.local_cfg, c_in, r_in, has_g, None, cos, sin,
                                False, False, 0, act_slot, None, None, sl_a, None, bt_a, None, 0, int(c_in.shape[0]),
                                tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                            )
                            x, c_n, r_n = res_l[0], res_l[1], res_l[2]
                            out_st.append((
                                c_pl.at[scat_sl].set(c_n.astype(c_pl.dtype), mode="drop"),
                                r_pl.at[scat_sl].set(r_n.astype(r_pl.dtype), mode="drop"),
                                ch_pl, rh_pl,
                            ))
                        continue
                    if (not is_prefill) and q_v > 1:
                        if kind == LAYER_LINEAR:
                            c_l, r_l = grp_state[j]
                            x, c_n, r_n, _ = _run_dp_verify_layer(
                                x, lw, kind, is_moe, self.cfg, self.local_cfg, c_l, r_l, None, cos, sin, sl_a, cu_q_a, bt_a,
                                q_v, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                            )
                            out_st.append((c_n.astype(c_l.dtype), r_n.astype(r_l.dtype)))
                        else:
                            kv_l = grp_state[j]
                            x, _, _, kv_n = _run_dp_verify_layer(
                                x, lw, kind, is_moe, self.cfg, self.local_cfg, None, None, kv_l, cos, sin, sl_a, cu_q_a, bt_a,
                                q_v, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                            )
                            out_st.append(kv_n.astype(kv_l.dtype))
                        continue
                    if kind == LAYER_LINEAR:
                        c_l, r_l = grp_state[j]
                        res_l = _run_transformer_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, c_l, r_l, has_g, None, cos, sin,
                            is_prefill, False, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, ow_a, nr, int(c_l.shape[0]),
                            tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                            tap_slot=tap_a, tap_slots=k_taps,
                        )
                        x, c_n, r_n = res_l[0], res_l[1], res_l[2]
                        out_st.append((c_n.astype(c_l.dtype), r_n.astype(r_l.dtype)))
                        if k_taps > 0:
                            out_taps.append((res_l[4][0].astype(jnp.float32), res_l[4][1].astype(jnp.float32)))
                    else:
                        kv_l = grp_state[j]
                        res_l = _run_transformer_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, None, None, has_g, kv_l, cos, sin,
                            is_prefill, False, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, ow_a, nr, 0,
                            tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                        )
                        x, kv_n = res_l[0], res_l[3]
                        out_st.append(kv_n.astype(kv_l.dtype))
                        if k_taps > 0:
                            out_taps.append(None)
                return (x, tuple(out_st), tuple(out_taps)) if k_taps > 0 else (x, tuple(out_st))

            return rt_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(tok_sp, st_sp, w_sp, meta_sp), out_specs=out_sp)

        return key, self._layer_exec.get_or_build(key, _build, donate_argnums=(1,))

    def _get_final_fn(self, *, is_prefill: bool, tb: int, compute_logits: bool, emit_pre_norm: bool) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", "final_norm", tb, compute_logits, emit_pre_norm, self.stage.is_last_stage)
        if is_prefill:
            self._check_prefill_runtime_compile(key)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P
            mesh, cp_ax, _, _, cp_sz, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp, tok_sp = P(), (P(tok_ax, None) if tok_ax else P())
            is_last, eps = self.stage.is_last_stage, self.cfg.rms_norm_eps
            lm_sp = (rep_sp, None) if (compute_logits and is_last) else None
            if is_prefill:
                def _body_pre(x: Any, last_tok_idx: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any, Any, Any, Any]:
                    fn_w, lm_w = fw_pair
                    pre_h = x if emit_pre_norm else None
                    fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax) if (is_last and fn_w is not None) else x

                    def _gather_last(arr: Any) -> Any:
                        t_loc = int(arr.shape[0])
                        if cp_ax is not None and cp_sz > 1:
                            g_start = lax.axis_index(cp_ax).astype(jnp.int32) * jnp.int32(t_loc)
                            in_rank = (last_tok_idx >= g_start) & (last_tok_idx < g_start + jnp.int32(t_loc))
                            gathered = arr[jnp.clip(last_tok_idx - g_start, 0, max(0, t_loc - 1))]
                            return lax.psum(jnp.where(in_rank[:, None], gathered, jnp.zeros_like(gathered)), cp_ax)
                        return arr[jnp.clip(last_tok_idx, 0, max(0, t_loc - 1))]

                    fin_last = _gather_last(fin)
                    pre_last = _gather_last(pre_h) if emit_pre_norm else None
                    lg, lg_last = (_dense_dot(fin, lm_w[0], lm_w[1], lax, jnp), _dense_dot(fin_last, lm_w[0], lm_w[1], lax, jnp)) if (compute_logits and is_last and lm_w is not None) else (None, None)
                    return fin, pre_h, lg, fin_last, lg_last, pre_last

                out_sp_pre = (tok_sp, tok_sp if emit_pre_norm else None, tok_sp if (compute_logits and is_last) else None, rep_sp, rep_sp if (compute_logits and is_last) else None, rep_sp if emit_pre_norm else None)
                return rt_mesh.shard_map_compat(jax, _body_pre, mesh=mesh, in_specs=(tok_sp, rep_sp, (rep_sp if is_last else None, lm_sp)), out_specs=out_sp_pre)

            def _body(x: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any]:
                fn_w, lm_w = fw_pair
                pre_h = x if emit_pre_norm else None
                fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax) if (is_last and fn_w is not None) else x
                lg = _dense_dot(fin, lm_w[0], lm_w[1], lax, jnp) if (compute_logits and is_last and lm_w is not None) else None
                return fin, pre_h, lg

            out_sp = (tok_sp, tok_sp if emit_pre_norm else None, tok_sp if (compute_logits and is_last) else None)
            return rt_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(tok_sp, (rep_sp if is_last else None, lm_sp)), out_specs=out_sp)

        return key, self._layer_exec.get_or_build(key, _build)

    def _will_use_dp_verify(
        self, seq_lens: Sequence[int], cu_q: Sequence[int], block_tables: Sequence[Sequence[int]], *,
        cfg_map: Optional[Mapping[str, Any]] = None, mrope_positions: Any = None,
        mm_features: Any = None, mm_feature_locs: Any = None, is_target_verify: bool = False,
    ) -> int:
        if self._pd_role == "prefill" or (self.mode_cfg.decode_mode == "single" and self.mode_cfg.prefill_mode != "single"):
            return 0
        if mm_features is not None or (mm_feature_locs is not None and len(mm_feature_locs) > 0):
            return 0
        n_s = len(seq_lens)
        if n_s <= 0 or len(cu_q) != n_s + 1 or len(block_tables) != n_s:
            return 0
        dec_b = resolve_decode_buckets(cfg_map, dp_size=max(1, int(self.mode_cfg.decode_dp_size)))
        if not dec_b or n_s > max(dec_b):
            return 0
        q_lens = [int(cu_q[i + 1]) - int(cu_q[i]) for i in range(n_s)]
        max_q = max(q_lens, default=0)
        max_allowed_q = 5 if 5 in self._warmed_verify_qs else 4
        if max_q <= 1 or max_q > max_allowed_q or any(q <= 0 for q in q_lens) or any(int(sl) < 0 for sl in seq_lens):
            return 0
        if any(len(r) > self.pages_per_seq for r in block_tables):
            return 0
        if self._warmed_verify_qs:
            if max_q > max(self._warmed_verify_qs):
                return 0
        elif self.warmed_decode_buckets:
            return 0
        if mrope_positions is not None and mod_mm.decode_rope_differs(mrope_positions, seq_lens, bool(self._p_full)):
            return 0
        if (not is_target_verify) and self._reuse_cache and self._p_gdn > 0 and self._pd_role != "decode":
            ps = max(1, int(self.kv.page_tokens))
            if any(((int(seq_lens[i]) + q_lens[i]) // ps) > (int(seq_lens[i]) // ps) for i in range(n_s)):
                return 0
        return max_q

    def _pick_verify_q(self, max_q: int) -> int:
        cand = min((q for q in self._warmed_verify_qs if q >= int(max_q)), default=0)
        return cand if cand > 0 else int(max_q)

    def _run_groups_and_final(
        self, *, is_prefill: bool, tb: int, pps: int, se: bool, cmp_lg: bool, emit_pn: bool,
        entry: Any, pos_a: Any, meta_tail: Tuple[Any, ...], c_list: List[Any], r_list: List[Any],
        wv: Tuple[Any, Any, Any, Any, Any], tap_lists: Optional[Tuple[List[Any], List[Any]]] = None,
        mm_emb: Any = None, mm_mask: Any = None, last_tok_idx: Any = None,
        need_taps_host: bool = False, q_len: int = 1, use_gdn_pool: bool = False,
    ) -> Tuple[Any, Any, Any, Any, Any, Any]:
        emb, layers_w, fw_pair, _, _ = wv
        q_v = 1 if is_prefill else max(1, int(q_len))
        use_pool = (not is_prefill) and bool(use_gdn_pool) and self.gdn_pool is not None and self._p_gdn > 0
        tb_tok = tb if is_prefill else (tb * q_v)
        self._record_bucket_key(
            is_prefill,
            ("pre" if is_prefill else ("dec" if q_v == 1 else "dec_mq"), tb, *( () if q_v == 1 else (q_v,) ), pps, se, cmp_lg, emit_pn),
        )
        ek, _ = self._get_embed_fn(is_prefill=is_prefill, tb=tb_tok, stage_entry=se)
        if is_prefill and not se:
            x, cos, sin = self._layer_exec.call_executable(ek, (entry, pos_a, mm_emb, mm_mask, emb), aot_head=(entry, pos_a, mm_emb, mm_mask), aot_stable=emb, aot_tail=())
        else:
            x, cos, sin = self._layer_exec.call_executable(ek, (entry, pos_a, emb), aot_head=(entry, pos_a), aot_stable=emb, aot_tail=())
        meta = (cos, sin, *meta_tail)
        kv_lock = self.kv._io_lock if (self.kv is not None and "_io_lock" in dir(self.kv)) else nullcontext()
        gdn_lock = self._gdn_pool_lock if use_pool else nullcontext()
        k_taps = self.tap_slots_for_bucket(tb) if is_prefill else 0
        jax_mod = w_sb.require_worker_jax()[0] if (need_taps_host and k_taps > 0 and tap_lists is not None) else None
        with kv_lock, gdn_lock:
            kv_cur = [self.kv.layer_for_mesh(fi, is_prefill=is_prefill) for fi in range(self._p_full)]
            c_p, r_p, ch_p, rh_p = (list(self.gdn_pool.conv), list(self.gdn_pool.rec), list(self.gdn_pool.conv_hist), list(self.gdn_pool.rec_hist)) if use_pool else ([], [], [], [])
            for g in self._layer_groups:
                grp_w = tuple(layers_w[li] for li in g.layer_indices)
                if use_pool:
                    grp_st = tuple(((c_p[self._gdn_idx[li]], r_p[self._gdn_idx[li]], ch_p[self._gdn_idx[li]], rh_p[self._gdn_idx[li]]) if self._gdn_idx[li] >= 0 else kv_cur[self._full_idx[li]]) for li in g.layer_indices)
                else:
                    grp_st = tuple(((c_list[self._gdn_idx[li]], r_list[self._gdn_idx[li]]) if self._gdn_idx[li] >= 0 else kv_cur[self._full_idx[li]]) for li in g.layer_indices)
                gk, _ = self._get_group_fn(g.sig, is_prefill=is_prefill, tb=tb, pps=pps, sample_weights=grp_w, q_len=q_v, use_gdn_pool=use_pool)
                g_res = self._layer_exec.call_executable(gk, (x, grp_st, grp_w, meta))
                x, new_st, new_taps = g_res[0], g_res[1], (g_res[2] if k_taps > 0 else None)
                for j, li in enumerate(g.layer_indices):
                    gi = self._gdn_idx[li]
                    if gi >= 0:
                        if use_pool:
                            c_p[gi], r_p[gi], ch_p[gi], rh_p[gi] = new_st[j]
                        else:
                            c_list[gi], r_list[gi] = new_st[j]
                            if new_taps is not None and tap_lists is not None and new_taps[j] is not None:
                                tap_lists[0][gi], tap_lists[1][gi] = new_taps[j]
                    else:
                        kv_cur[self._full_idx[li]] = new_st[j]
            if use_pool:
                self.gdn_pool = SpmdGdnPool(tuple(c_p), tuple(r_p), tuple(ch_p), tuple(rh_p))
            for fi in range(self._p_full):
                nkv = kv_cur[fi]
                if is_prefill and self.kv.prefill_mesh is not None and self.kv.decode_mesh is not None and self.kv.prefill_mesh != self.kv.decode_mesh:
                    nkv = rt_mesh.zero_copy_mesh_alias(nkv, self.kv.decode_mesh, tuple(self.kv.decode_spec))
                self.kv.replace_layer(fi, nkv)
        fk, _ = self._get_final_fn(is_prefill=is_prefill, tb=tb_tok, compute_logits=cmp_lg, emit_pre_norm=emit_pn)
        if is_prefill:
            out_f = self._layer_exec.call_executable(fk, (x, last_tok_idx, fw_pair), aot_head=(x, last_tok_idx), aot_stable=fw_pair, aot_tail=())
            if jax_mod is not None and tap_lists is not None and self._p_gdn > 0:
                hc, hr = jax_mod.device_get((tap_lists[0], tap_lists[1]))
                tap_lists[0][:], tap_lists[1][:] = hc, hr
            return out_f
        fin, pre_h, lg = self._layer_exec.call_executable(fk, (x, fw_pair), aot_head=(x,), aot_stable=fw_pair, aot_tail=())
        return fin, pre_h, lg, None, None, None

    def _run_prefill(
        self, token_ids: List[int], seq_lens: List[int], cu_q: List[int], block_tables: List[List[int]],
        gdn_st: Any, cmp_lg: bool, emit_pn: bool, hidden_in: Any, seq_keys: Any, is_mixed: bool,
        n_decode: int, mrope_pos: Any, token_resolver: Optional[Callable[[Any], Any]] = None,
        linear_block_tables: Optional[Sequence[Sequence[int]]] = None, last_only: bool = False,
        mm_features: Optional[Sequence[Any]] = None, mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> SpmdForwardOutput:
        return run_prefill_step(
            self, token_ids, seq_lens, cu_q, block_tables, gdn_st, cmp_lg, emit_pn, hidden_in,
            seq_keys, is_mixed, n_decode, mrope_pos, token_resolver=token_resolver,
            linear_block_tables=linear_block_tables, last_only=last_only,
            mm_features=mm_features, mm_feature_locs=mm_feature_locs,
        )

    def _prepare_decode_pool_inputs(
        self, keys: Sequence[Any], owners: Sequence[int], orig_to_slot: Sequence[int], bb: int, dp_s: int,
        gdn_st: Any, gdn_cycle: Any, cfg_map: Any, mesh: Any, tok_sh: Any, jax: Any, jnp: Any,
    ) -> Tuple[List[int], Any, Any, Any]:
        import numpy as np
        n_s = len(keys)
        if self._p_gdn <= 0 or self.gdn_pool is None:
            rep = rt_mesh.make_sharding(mesh, ()) if mesh is not None else None
            z = jax.device_put(np.zeros((bb,), np.bool_), tok_sh if tok_sh is not None else rep)
            return [], z, z, z
        slots_per_dp = max(1, self.gdn_pool_slots // max(1, dp_s))
        dec_b = resolve_decode_buckets(cfg_map, dp_size=dp_s)
        valid_b = sorted({1, *(b for b in dec_b if not (dp_s > 1 and b % dp_s != 0))})
        admit_b = resolve_gdn_admit_buckets(dec_b, dp_s) or (1,)
        pick_k = lambda m: decode_bucket_of(max(1, m), valid_b) if m > 1 else 1
        pick_h = lambda m: decode_bucket_of(max(1, m), admit_b) if m > 1 else 1
        if gdn_cycle is not None:
            g_slots, rb_vals, has_vals, dev_groups, host_slots, host_rows = gdn_cycle.resolve_decode_pool_batch(
                keys, owners, slots_per_dp, gdn_st,
            )
            for parent, src_rows, dst_slots in dev_groups:
                self.gdn_pool = scatter_gdn_pool_from_stacked(self.gdn_pool, dst_slots, src_rows, parent, mesh, jax, jnp, bucket_k=pick_k(len(dst_slots)))
            if host_slots:
                self.gdn_pool = scatter_gdn_pool_host(self.gdn_pool, host_slots, host_rows, self.cfg, mesh, jax, jnp, bucket_k=pick_h(len(host_slots)))
            gdn_cycle._gdn_pool = self.gdn_pool
        else:
            used_r, g_slots, rb_vals, has_vals = [0] * dp_s, [], [-1] * n_s, [False] * n_s
            h_slots, h_rows = [], []
            rows_in = gdn_st.lazy_rows if (gdn_st is not None and "_is_lazy_gdn_incoming" in dir(gdn_st)) else None
            for i in range(n_s):
                r = int(owners[i]) % dp_s
                gs = r * slots_per_dp + (used_r[r] % slots_per_dp)
                used_r[r] += 1
                g_slots.append(gs)
                if rows_in is not None and i < len(rows_in) and rows_in[i] is not None:
                    h_slots.append(gs)
                    h_rows.append(rows_in[i])
                    has_vals[i] = True
                elif gdn_st is not None and rows_in is None:
                    has_vals[i] = True
            if h_slots:
                self.gdn_pool = scatter_gdn_pool_host(self.gdn_pool, h_slots, h_rows, self.cfg, mesh, jax, jnp, bucket_k=pick_h(len(h_slots)))
        slot_np, rb_np, has_np = np.full((bb,), -1, np.int32), np.full((bb,), -1, np.int32), np.zeros((bb,), np.bool_)
        for i in range(n_s):
            bs = int(orig_to_slot[i])
            slot_np[bs], rb_np[bs], has_np[bs] = g_slots[i] % slots_per_dp, rb_vals[i], has_vals[i]
        has_d, slot_d, rb_d = jax.device_put((has_np, slot_np, rb_np), tok_sh)
        return g_slots, has_d, slot_d, rb_d

    def prewarm_gdn_pool_decode(self, decode_buckets: Sequence[int], verify_qs: Sequence[int], *, cfg_map: Any = None) -> None:
        del cfg_map, verify_qs
        if self._p_gdn <= 0 or self.gdn_pool is None:
            return
        jax, _, jnp = w_sb.require_worker_jax()
        mesh, dp_s, _, _, _ = self._dec_sharding()
        admit_b = resolve_gdn_admit_buckets(decode_buckets, dp_s)
        if not admit_b:
            return
        self.gdn_pool = prewarm_gdn_pool_helpers(self.gdn_pool, admit_b, (self._s_max, 1), self.cfg, self.tp_size, mesh, jax, jnp, block=True)

    def _run_decode(
        self, token_ids: List[int], seq_lens: List[int], block_tables: List[List[int]], gdn_st: Any,
        cmp_lg: bool, emit_pn: bool, hidden_in: Any, cfg_map: Any, seq_keys: Any, mrope_pos: Any,
        token_resolver: Optional[Callable[[Any], Any]] = None, cu_q: Optional[Sequence[int]] = None,
        q_max: int = 1, gdn_cycle: Any = None,
    ) -> SpmdForwardOutput:
        import numpy as np

        jax, _, jnp = w_sb.require_worker_jax()
        mesh, dp_s, dax, tok_sh, bt_sh = self._dec_sharding()
        n_s, q_v = len(seq_lens), max(1, int(q_max))
        keys = self._norm_keys(seq_keys, block_tables, n_s)
        q_cnt = [int(cu_q[i + 1]) - int(cu_q[i]) for i in range(n_s)] if (q_v > 1 and cu_q is not None) else [1] * n_s
        if dp_s > 1:
            bb, dp_owners = select_dp_batch_ranks(
                block_tables, seq_lens, q_cnt, self.kv.page_tokens, dp_s, self.kv.pages_per_rank, cfg_map, num_blocks=self.kv.num_blocks,
            )
        else:
            bb, dp_owners = decode_bucket_of(max(1, n_s), resolve_decode_buckets(cfg_map, dp_size=1)), [0] * n_s
        pps = self.pages_per_seq
        pk = pack_dp_batch_stateless(
            ([0] * n_s if q_v > 1 else token_ids), seq_lens, block_tables, bb, pps,
            num_ranks=self.kv.kv_shards, pages_per_rank=self.kv.pages_per_rank, page_size=self.kv.page_tokens,
            dp_sharded=(dp_s > 1), num_blocks=self.kv.num_blocks, owners=dp_owners,
        )
        with self._gdn_pool_lock:
            g_slots, has_d, slot_d, rb_d = self._prepare_decode_pool_inputs(
                keys, pk.owners, pk.orig_to_slot, bb, dp_s, gdn_st, gdn_cycle, cfg_map, mesh, tok_sh, jax, jnp,
            )
        se = hidden_in is not None
        if q_v > 1 and cu_q is not None:
            tot, tb_tok, b_loc = int(cu_q[-1]), bb * q_v, bb // dp_s
            q_lens_in, slot_to_orig = [int(cu_q[i + 1]) - int(cu_q[i]) for i in range(n_s)], [-1] * bb
            for i, s in enumerate(pk.orig_to_slot):
                slot_to_orig[int(s)] = i
            cu_q_ranks = np.zeros((dp_s * (b_loc + 1),), np.int32)
            dest_tok, packed_orig = [-1] * tot, [0] * tb_tok
            tok_pk, pos_pk = np.zeros((tb_tok,), np.int32), np.zeros((tb_tok,), np.int32)
            for r in range(dp_s):
                cu_off, run = r * (b_loc + 1), 0
                for loc in range(b_loc):
                    oi = slot_to_orig[r * b_loc + loc]
                    if oi >= 0:
                        qi, c0, db = q_lens_in[oi], int(cu_q[oi]), r * (b_loc * q_v) + run
                        for t in range(qi):
                            dest_tok[c0 + t], packed_orig[db + t] = db + t, c0 + t
                            tok_pk[db + t] = int(token_ids[c0 + t])
                            pos_pk[db + t] = int(mrope_pos[0, c0 + t]) if (mrope_pos is not None and mrope_pos.ndim == 2) else (int(seq_lens[oi]) + t)
                        run += qi
                    cu_q_ranks[cu_off + loc + 1] = run
            if se:
                entry = jax.device_put(jnp.zeros((tb_tok, int(hidden_in.shape[1])), jnp.bfloat16).at[jnp.asarray(dest_tok, jnp.int32)].set(jnp.asarray(hidden_in[:tot], jnp.bfloat16)), bt_sh)
            elif token_resolver is not None:
                t_orig = np.zeros((tb_tok,), np.int32)
                t_orig[:tot] = [int(t) for t in token_ids[:tot]]
                res_o = token_resolver(jax.device_put(t_orig, self.primary_device))
                rsh = res_o.sharding if "sharding" in dir(res_o) else self._rep_dec
                entry = jax.device_put(res_o, tok_sh) if dest_tok == list(range(tot)) else jax.device_put(_cached_gather_bucket_fn(jax, (tb_tok,), res_o.dtype, rsh, ix_len=tb_tok, in_sh=rsh)(res_o, jax.device_put(np.asarray(packed_orig, np.int32), rsh)), tok_sh)
            else:
                entry = jax.device_put(tok_pk, tok_sh)
            use_gp = self._p_gdn > 0 and self.gdn_pool is not None
            rp_d = jax.device_put(pos_pk, tok_sh) if self._p_full > 0 else None
            cu_d = jax.device_put(cu_q_ranks, rt_mesh.make_sharding(mesh, (dax,)) if dax else self._rep_dec)
            sl_d = jax.device_put(np.maximum(np.asarray(pk.seq_lens, np.int32), 0), tok_sh) if self._p_full > 0 else None
            bt_d = jax.device_put(np.asarray(pk.block_tables_local, np.int32), bt_sh) if self._p_full > 0 else None
            meta_tail: Tuple[Any, ...] = (sl_d, bt_d, has_d, slot_d, rb_d, cu_d) if use_gp else (sl_d, bt_d, has_d, cu_d)
            wv, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=cmp_lg)
            fin, pre_h, lg, _, _, _ = self._run_groups_and_final(
                is_prefill=False, tb=bb, pps=pps, se=se, cmp_lg=cmp_lg, emit_pn=emit_pn,
                entry=entry, pos_a=rp_d, meta_tail=meta_tail, c_list=[], r_list=[], wv=wv, q_len=q_v, use_gdn_pool=use_gp,
            )
            if dest_tok == list(range(tot)):
                h_o, l_o, p_o = fin, lg, pre_h
            else:
                ix_out = jax.device_put(np.asarray(dest_tok + [0] * (tb_tok - tot), np.int32), self._rep_dec)
                gath = lambda a: None if a is None else _cached_gather_bucket_fn(jax, tuple(int(d) for d in a.shape), a.dtype, self._rep_dec, ix_len=tb_tok, in_sh=(a.sharding if "sharding" in dir(a) else None))(a, ix_out)
                h_o, l_o, p_o = gath(fin), gath(lg), gath(pre_h)
            gdn_out: Any = GdnPoolResidentOut(n_s, self._p_gdn, self.gdn_pool, g_slots) if use_gp else GdnStackStates.fresh(n_s, 0)
            return SpmdForwardOutput(h_o, gdn_out, l_o, p_o, h_o if self.stage.is_last_stage else None, p_o, n_s, tot)
        use_gp = self._p_gdn > 0 and self.gdn_pool is not None
        has_mr = mrope_pos is not None and mod_mm.decode_rope_differs(mrope_pos, seq_lens, bool(self._p_full))
        if se:
            entry = jax.device_put(jnp.zeros((bb, int(hidden_in.shape[1])), jnp.bfloat16).at[jnp.asarray(pk.orig_to_slot, jnp.int32)].set(jnp.asarray(hidden_in, jnp.bfloat16)), bt_sh)
        else:
            t_np = np.asarray(pk.token_ids, np.int32)
            entry = jax.device_put(token_resolver(jax.device_put(t_np, self.primary_device)) if token_resolver is not None else t_np, tok_sh)
        rpos = mod_mm.bucket_decode_rope_positions(np.maximum(pk.seq_lens, 0), mrope_pos, pk.orig_to_slot, has_mr) if self._p_full > 0 else None
        rp_d = None if rpos is None else jax.device_put(np.asarray(rpos, np.int32), tok_sh)
        sl_d = jax.device_put(np.maximum(np.asarray(pk.seq_lens, np.int32) + 1, 0), tok_sh) if self._p_full > 0 else None
        bt_d = jax.device_put(np.asarray(pk.block_tables_local, np.int32), bt_sh) if self._p_full > 0 else None
        meta_tail = (sl_d, bt_d, has_d, slot_d, rb_d) if use_gp else (sl_d, bt_d, has_d)
        wv, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=cmp_lg)
        fin, pre_h, lg, _, _, _ = self._run_groups_and_final(
            is_prefill=False, tb=bb, pps=pps, se=se, cmp_lg=cmp_lg, emit_pn=emit_pn,
            entry=entry, pos_a=rp_d, meta_tail=meta_tail, c_list=[], r_list=[], wv=wv, use_gdn_pool=use_gp,
        )
        if pk.orig_to_slot == list(range(n_s)):
            h_o, l_o, p_o = fin, lg, pre_h
        else:
            ix_b = jax.device_put(np.asarray(list(pk.orig_to_slot) + [0] * (bb - n_s), np.int32), self._rep_dec)
            gath = lambda a: None if a is None else _cached_gather_bucket_fn(jax, tuple(int(d) for d in a.shape), a.dtype, self._rep_dec, ix_len=bb, in_sh=(a.sharding if "sharding" in dir(a) else None))(a, ix_b)
            h_o, l_o, p_o = gath(fin), gath(lg), gath(pre_h)
        gdn_out = GdnPoolResidentOut(n_s, self._p_gdn, self.gdn_pool, g_slots) if use_gp else GdnStackStates.fresh(n_s, 0)
        return SpmdForwardOutput(h_o, gdn_out, l_o, p_o, h_o if self.stage.is_last_stage else None, p_o, n_s, n_s)

    def forward(
        self, token_ids: List[int], seq_lens: List[int], cu_q: List[int], block_tables: List[List[int]],
        all_decode: bool = False, gdn_states: Optional[Any] = None, compute_logits: bool = False,
        collect_router: bool = False, emit_pre_norm_hidden: bool = False, cfg_map: Optional[Mapping[str, Any]] = None,
        slice_outputs: bool = True, hidden_in: Any = None, seq_keys: Optional[Sequence[Any]] = None,
        mode: Optional[str] = None, mm_features: Optional[Sequence[Any]] = None,
        mm_feature_locs: Optional[Sequence[int]] = None, mrope_positions: Optional[Any] = None,
        token_resolver: Optional[Callable[[Any], Any]] = None,
        linear_block_tables: Optional[Sequence[Sequence[int]]] = None, last_only: bool = False,
        is_target_verify: bool = False, gdn_cycle: Any = None,
    ) -> SpmdForwardOutput:
        del collect_router, slice_outputs
        if all_decode:
            return self._run_decode(
                token_ids, seq_lens, block_tables, gdn_states, compute_logits, emit_pre_norm_hidden,
                hidden_in, cfg_map, seq_keys, mrope_positions, token_resolver=token_resolver, gdn_cycle=gdn_cycle,
            )
        if (mq := self._will_use_dp_verify(
            seq_lens, cu_q, block_tables, cfg_map=cfg_map, mrope_positions=mrope_positions,
            mm_features=mm_features, mm_feature_locs=mm_feature_locs, is_target_verify=is_target_verify,
        )) > 1:
            return self._run_decode(
                token_ids, seq_lens, block_tables, gdn_states, compute_logits, emit_pre_norm_hidden,
                hidden_in, cfg_map, seq_keys, mrope_positions, token_resolver=token_resolver,
                cu_q=cu_q, q_max=self._pick_verify_q(mq), gdn_cycle=gdn_cycle,
            )
        n_total = len(seq_lens)
        if n_total > self._s_max:
            return forward_split_by_s_max(
                self, token_ids, seq_lens, cu_q, block_tables, gdn_states=gdn_states,
                compute_logits=compute_logits, emit_pre_norm_hidden=emit_pre_norm_hidden,
                cfg_map=cfg_map, hidden_in=hidden_in, seq_keys=seq_keys, mode=mode,
                mm_features=mm_features, mm_feature_locs=mm_feature_locs,
                mrope_positions=mrope_positions, token_resolver=token_resolver,
                linear_block_tables=linear_block_tables, last_only=last_only,
            )
        plan = resolve_mixed_batch_plan(seq_lens, cu_q, block_tables, mode=mode, seq_keys=seq_keys)
        tok_c, st_c, hid_c = permute_mixed_inputs(plan, token_ids, gdn_states, hidden_in)
        if mm_features and not plan.already_canonical:
            mm_f_c, mm_l_c = mod_mm.rebase_mm_features_for_slices(
                mm_features, mm_feature_locs, [(int(cu_q[i]), int(cu_q[i + 1])) for i in plan.perm]
            )
        else:
            mm_f_c, mm_l_c = mm_features, mm_feature_locs
        canon_lbt = (
            None if linear_block_tables is None
            else [list(linear_block_tables[i]) if i < len(linear_block_tables) else [] for i in plan.perm]
        )
        out = self._run_prefill(
            tok_c, plan.canon_seq_lens, plan.canon_cu_q, plan.canon_block_tables, st_c,
            compute_logits, emit_pre_norm_hidden, hid_c, plan.canon_seq_keys, plan.is_mixed,
            plan.n_decode, permute_mrope_positions(plan, mrope_positions),
            token_resolver=token_resolver, linear_block_tables=canon_lbt, last_only=last_only,
            mm_features=mm_f_c, mm_feature_locs=mm_l_c,
        )
        return unpermute_mixed_output(plan, out)

    def forward_stage(
        self, hidden_in: Any, seq_lens: List[int], cu_q: List[int], block_tables: List[List[int]],
        all_decode: bool = False, gdn_states: Optional[Any] = None, compute_logits: bool = False,
        emit_pre_norm_hidden: bool = False, cfg_map: Optional[Mapping[str, Any]] = None,
        seq_keys: Optional[Sequence[Any]] = None, mrope_positions: Optional[Any] = None,
    ) -> SpmdForwardOutput:
        return self.forward(
            [0] * int(cu_q[-1]), seq_lens, cu_q, block_tables, all_decode=all_decode,
            gdn_states=gdn_states, compute_logits=compute_logits, emit_pre_norm_hidden=emit_pre_norm_hidden,
            cfg_map=cfg_map, hidden_in=hidden_in, seq_keys=seq_keys, mrope_positions=mrope_positions,
        )

    def precompile_buckets(
        self, prefill_buckets: Sequence[int], decode_buckets: Sequence[int], pps: Optional[int] = None,
        warmup_plan: Optional[PrefillWarmupPlan] = None, workers: Optional[int] = None,
    ) -> None:
        eff_w = self.precompile_workers if workers is None else int(workers)
        run_qwen35_precompile_plan(
            self, prefill_buckets, decode_buckets, pps=pps, warmup_plan=warmup_plan, workers=eff_w,
        )

    def state_summary(self) -> Dict[str, Any]:
        return {
            "stage": [self.stage.layer_start, self.stage.layer_end],
            "is_first_stage": self.stage.is_first_stage,
            "is_last_stage": self.stage.is_last_stage,
            "is_fp8": self.w.is_fp8,
            "gmm_rhs_pre": self.gmm_rhs_pre,
            "devices": [str(d) for d in self.stage_devices],
            "aot": {"enabled": False} if self._aot is None else self._aot.stats(),
            "layer_compile": self._layer_exec.stats(),
            "compiled_prefill_buckets": [list(k[:3]) for k in self.compiled_prefill_keys],
            "compiled_decode_buckets": [list(k[:2]) for k in self.compiled_decode_keys],
            **self.mode_cfg.summary(),
        }
