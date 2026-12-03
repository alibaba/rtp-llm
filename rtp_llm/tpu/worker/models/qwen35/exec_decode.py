# -*- coding: utf-8 -*-
"""Qwen3.5 per-group compiled SPMD executor (hybrid-cycle launch, decode execution, precompilation)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import PrefillWarmupPlan, RuntimeCompileError
from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm, norms as mod_norms
from rtp_llm.tpu.worker.runtime import aot_compile as rt_aot, batch_meta as rt_meta, layer_compile as rt_lc, pd_wire as rt_pd, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    RequestOwnerMap,
    SpmdForwardOutput,
    decode_bucket_of,
    permute_mixed_inputs,
    permute_mrope_positions,
    resolve_decode_buckets,
    resolve_fixed_pages_per_seq,
    resolve_mixed_batch_plan,
    select_dp_batch_plan,
    unpermute_mixed_output,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    LAYER_FULL,
    LAYER_LINEAR,
    _m,
    local_qwen35_config,
    mrope_cos_sin_device,
    resolve_qwen35_prefill_contract,
    rope_cos_sin_device,
)
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import (
    _dense_dot,
    _run_transformer_layer,
    forward_split_by_s_max,
    run_prefill_step,
)
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnStackStates,
    SpmdKvPool,
    StackedGdnStates,
    _cached_gather_bucket_fn,
    _prepare_per_layer_gdn_in,
)
from rtp_llm.tpu.worker.models.qwen35.warmup_plan import run_qwen35_precompile_plan
from rtp_llm.tpu.worker.models.qwen35.weights import Qwen35LayerWeights, SpmdStageWeights, _ep_axis_for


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
        self.owner_map = RequestOwnerMap(kv_pool.kv_shards, kv_pool.pages_per_rank, allow_lru_evict=not self._reuse_cache)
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
        self._s_max = int(self.prefill_contract.s_max)
        self._prefill_seq_cap = self._s_max
        self._prefill_guard_armed = False
        self._zero_mm_cache: Dict[int, Tuple[Any, Any]] = {}
        self.spmd_plan = SpmdPlanSpec(
            replace(self.mode_cfg, pp_size=1, pp_rank=0),
            (self.stage.layer_start, self.stage.layer_end),
            self.stage.is_first_stage,
            self.stage.is_last_stage,
            self._prefill_buckets,
            dec_b,
        )
        self.step_exec = SpmdStepExecutor(self.spmd_plan, cfg_map, devices=self.stage_devices)
        self.step_exec.prefill_mesh = weights.prefill_mesh
        self.step_exec.decode_mesh = weights.decode_mesh
        self._aot = self.step_exec.aot
        self.precompile_workers = rt_aot.precompile_workers_from(cfg_map)
        self._layer_exec = self.layer_exec = rt_lc.CompiledLayerExecutor(aot_dispatcher=self._aot, label="qwen35")
        self._layer_sigs = tuple((self.cfg.layer_kind(i), self.cfg.is_moe_layer(i)) for i in owned)
        self._layer_groups = rt_lc.plan_layer_groups(self._layer_sigs)
        self._gdn_idx: List[int] = []
        self._full_idx: List[int] = []
        gi = 0
        fi = 0
        for i in owned:
            if self.cfg.layer_kind(i) == LAYER_LINEAR:
                self._gdn_idx.append(gi)
                self._full_idx.append(-1)
                gi += 1
            else:
                self._gdn_idx.append(-1)
                self._full_idx.append(fi)
                fi += 1
        self._prefill_step_keys: set = set()
        self._decode_step_keys: set = set()
        self.compiled_prefill_keys: List[Any] = []
        self.compiled_decode_keys: List[Any] = []
        self.warmed_prefill_buckets: List[int] = []
        self.warmed_decode_buckets: List[int] = []
        self._rep_pre = rt_mesh.make_sharding(weights.prefill_mesh, ())
        self._rep_dec = rt_mesh.make_sharding(weights.decode_mesh, ())
        raw_taps = _m(cfg_map, "reuse_tap_slots")
        self._reuse_tap_slots_explicit: Optional[int] = (
            max(0, int(raw_taps)) if (self._reuse_cache and self._p_gdn > 0 and raw_taps is not None) else None
        )
        self._reuse_tap_slots = self.tap_slots_for_bucket(max(self._prefill_buckets))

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
        if seq_keys is None:
            return [self.owner_map.key_for(bt(i)) for i in range(n)]
        out: List[Any] = []
        for i, k in enumerate(seq_keys):
            if type(k) is int and k > 0:
                out.append(("blk", k))
            elif k is None:
                out.append(self.owner_map.key_for(bt(i)))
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
        self,
        sig: Tuple[Tuple[str, bool], ...],
        *,
        is_prefill: bool,
        tb: int,
        pps: int,
        sample_weights: Tuple[Qwen35LayerWeights, ...],
    ) -> Tuple[Any, Any]:
        k_taps = self.tap_slots_for_bucket(tb) if is_prefill else 0
        key = ("prefill" if is_prefill else "decode", sig, tb, pps, k_taps) if k_taps > 0 else ("prefill" if is_prefill else "decode", sig, tb, pps)
        if is_prefill:
            self._check_prefill_runtime_compile(key)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import NamedSharding, PartitionSpec as P

            mesh, cp_ax, dp_ax, tp_ax, cp_sz, tp_sz, ep_ax, ep_sz, tok_ax = self._mesh_axes(is_prefill)
            rep_sp = P()
            tok_sp = P(tok_ax, None) if tok_ax else P()
            sm_scale = float(self.cfg.head_dim) ** -0.5
            gdn_dax = None if is_prefill else dp_ax
            c_sp = P(gdn_dax, tp_ax, None)
            r_sp = P(gdn_dax, tp_ax, None, None)
            kv_sp = self.kv.prefill_spec if is_prefill else self.kv.decode_spec
            st_sp = tuple(((c_sp, r_sp) if k == LAYER_LINEAR else kv_sp) for k, _ in sig)

            def _sp_of(a: Any) -> Any:
                if rt_pd.is_jax_array(a) and a.ndim > 0:
                    return a.sharding.spec if type(a.sharding) is NamedSharding else rep_sp
                return rep_sp

            w_sp = jax.tree_util.tree_map(_sp_of, sample_weights)
            cos_sp = (P(tok_ax, None) if tok_ax else rep_sp) if self._p_full > 0 else None
            if is_prefill:
                cp_s1 = P(cp_ax) if cp_ax else rep_sp
                meta_sp: Any = (cos_sp, cos_sp, rep_sp, rep_sp, rep_sp, cp_s1, cp_s1, cp_s1, rep_sp, rep_sp, rep_sp, rep_sp, *((cp_s1,) if k_taps > 0 else ()))
            else:
                dp_s1 = (P(dp_ax) if dp_ax else rep_sp) if self._p_full > 0 else None
                dp_s2 = (P(dp_ax, None) if dp_ax else rep_sp) if self._p_full > 0 else None
                meta_sp = (cos_sp, cos_sp, dp_s1, dp_s2, rep_sp)
            tap_out_sp = tuple((P(None, tp_ax, None), P(None, tp_ax, None, None)) if k == LAYER_LINEAR else None for k, _ in sig) if k_taps > 0 else None
            out_sp: Any = (tok_sp, st_sp, tap_out_sp) if k_taps > 0 else (tok_sp, st_sp)

            def _body(x: Any, grp_state: Any, grp_w: Any, meta: Any) -> Any:
                if is_prefill:
                    cos, sin, sl_a, cu_a, bt_a, val_a, st_a, sid_a, ow_a, nr, n_dec, has_g = meta[:12]
                    tap_a = meta[12] if k_taps > 0 else None
                else:
                    cos, sin, sl_a, bt_a, has_g = meta
                    val_a = jnp.ones((int(x.shape[0]),), jnp.bool_)
                    cu_a = st_a = sid_a = ow_a = tap_a = None
                    nr = 0
                    n_dec = 0
                out_st, out_taps = [], []
                for j, (kind, is_moe) in enumerate(sig):
                    lw = grp_w[j]
                    if kind == LAYER_LINEAR:
                        c_l, r_l = grp_state[j]
                        nsl = int(c_l.shape[0])
                        res_l = _run_transformer_layer(
                            x, lw, kind, is_moe, self.cfg, self.local_cfg, c_l, r_l, has_g, None, cos, sin,
                            is_prefill, False, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, ow_a, nr, nsl,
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

            return rt_mesh.shard_map_compat(
                jax, _body, mesh=mesh, in_specs=(tok_sp, st_sp, w_sp, meta_sp), out_specs=out_sp
            )

        return key, self._layer_exec.get_or_build(key, _build, donate_argnums=(1,))

    def _get_final_fn(
        self, *, is_prefill: bool, tb: int, compute_logits: bool, emit_pre_norm: bool
    ) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", "final_norm", tb, compute_logits, emit_pre_norm, self.stage.is_last_stage)
        if is_prefill:
            self._check_prefill_runtime_compile(key)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P

            mesh, cp_ax, _, _, cp_sz, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp = P()
            tok_sp = P(tok_ax, None) if tok_ax else P()
            is_last, eps = self.stage.is_last_stage, self.cfg.rms_norm_eps
            lm_sp = (rep_sp, None) if (compute_logits and is_last) else None

            if is_prefill:

                def _body_pre(x: Any, last_tok_idx: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any, Any, Any, Any]:
                    fn_w, lm_w = fw_pair
                    pre_h = x if emit_pre_norm else None
                    if is_last and fn_w is not None:
                        fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
                    else:
                        fin = x

                    def _gather_last(arr: Any) -> Any:
                        t_loc = int(arr.shape[0])
                        if cp_ax is not None and cp_sz > 1:
                            cp_idx = lax.axis_index(cp_ax).astype(jnp.int32)
                            g_start = cp_idx * jnp.int32(t_loc)
                            g_end = g_start + jnp.int32(t_loc)
                            in_rank = (last_tok_idx >= g_start) & (last_tok_idx < g_end)
                            loc_idx = jnp.clip(last_tok_idx - g_start, 0, max(0, t_loc - 1))
                            gathered = arr[loc_idx]
                            masked = jnp.where(in_rank[:, None], gathered, jnp.zeros_like(gathered))
                            return lax.psum(masked, cp_ax)
                        return arr[jnp.clip(last_tok_idx, 0, max(0, t_loc - 1))]

                    fin_last = _gather_last(fin)
                    pre_last = _gather_last(pre_h) if emit_pre_norm else None
                    if compute_logits and is_last and lm_w is not None:
                        lg = _dense_dot(fin, lm_w[0], lm_w[1], lax, jnp)
                        lg_last = _dense_dot(fin_last, lm_w[0], lm_w[1], lax, jnp)
                    else:
                        lg = None
                        lg_last = None
                    return fin, pre_h, lg, fin_last, lg_last, pre_last

                out_sp_pre = (
                    tok_sp,
                    tok_sp if emit_pre_norm else None,
                    tok_sp if (compute_logits and is_last) else None,
                    rep_sp,
                    rep_sp if (compute_logits and is_last) else None,
                    rep_sp if emit_pre_norm else None,
                )
                return rt_mesh.shard_map_compat(
                    jax,
                    _body_pre,
                    mesh=mesh,
                    in_specs=(tok_sp, rep_sp, (rep_sp if is_last else None, lm_sp)),
                    out_specs=out_sp_pre,
                )

            def _body(x: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any]:
                fn_w, lm_w = fw_pair
                pre_h = x if emit_pre_norm else None
                if is_last and fn_w is not None:
                    fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
                else:
                    fin = x
                lg = _dense_dot(fin, lm_w[0], lm_w[1], lax, jnp) if (compute_logits and is_last and lm_w is not None) else None
                return fin, pre_h, lg

            out_sp = (tok_sp, tok_sp if emit_pre_norm else None, tok_sp if (compute_logits and is_last) else None)
            return rt_mesh.shard_map_compat(
                jax, _body, mesh=mesh, in_specs=(tok_sp, (rep_sp if is_last else None, lm_sp)), out_specs=out_sp
            )

        return key, self._layer_exec.get_or_build(key, _build)

    def _run_groups_and_final(
        self,
        *,
        is_prefill: bool,
        tb: int,
        pps: int,
        se: bool,
        cmp_lg: bool,
        emit_pn: bool,
        entry: Any,
        pos_a: Any,
        meta_tail: Tuple[Any, ...],
        c_list: List[Any],
        r_list: List[Any],
        wv: Tuple[Any, Any, Any, Any, Any],
        tap_lists: Optional[Tuple[List[Any], List[Any]]] = None,
        mm_emb: Any = None,
        mm_mask: Any = None,
        last_tok_idx: Any = None,
        need_taps_host: bool = False,
    ) -> Tuple[Any, Any, Any, Any, Any, Any]:
        emb, layers_w, fw_pair, _, _ = wv
        self._record_bucket_key(is_prefill, ("pre" if is_prefill else "dec", tb, pps, se, cmp_lg, emit_pn))
        ek, _ = self._get_embed_fn(is_prefill=is_prefill, tb=tb, stage_entry=se)
        if is_prefill and not se:
            x, cos, sin = self._layer_exec.call_executable(
                ek,
                (entry, pos_a, mm_emb, mm_mask, emb),
                aot_head=(entry, pos_a, mm_emb, mm_mask),
                aot_stable=emb,
                aot_tail=(),
            )
        else:
            x, cos, sin = self._layer_exec.call_executable(
                ek, (entry, pos_a, emb), aot_head=(entry, pos_a), aot_stable=emb, aot_tail=()
            )
        meta = (cos, sin, *meta_tail)
        kv_cur = [self.kv.layer_for_mesh(fi, is_prefill=is_prefill) for fi in range(self._p_full)]
        k_taps = self.tap_slots_for_bucket(tb) if is_prefill else 0
        jax_mod = w_sb.require_worker_jax()[0] if (need_taps_host and k_taps > 0 and tap_lists is not None) else None
        for g in self._layer_groups:
            grp_w = tuple(layers_w[li] for li in g.layer_indices)
            grp_st = tuple(
                ((c_list[self._gdn_idx[li]], r_list[self._gdn_idx[li]]) if self._gdn_idx[li] >= 0 else kv_cur[self._full_idx[li]])
                for li in g.layer_indices
            )
            gk, _ = self._get_group_fn(
                g.sig, is_prefill=is_prefill, tb=tb, pps=pps, sample_weights=grp_w
            )
            g_res = self._layer_exec.call_executable(gk, (x, grp_st, grp_w, meta))
            x, new_st = g_res[0], g_res[1]
            new_taps = g_res[2] if k_taps > 0 else None
            if jax_mod is not None and new_taps is not None:
                host_taps = jax_mod.device_get(new_taps)
            else:
                host_taps = new_taps
            for j, li in enumerate(g.layer_indices):
                gi = self._gdn_idx[li]
                if gi >= 0:
                    c_list[gi], r_list[gi] = new_st[j]
                    if host_taps is not None and tap_lists is not None and host_taps[j] is not None:
                        tap_lists[0][gi], tap_lists[1][gi] = host_taps[j]
                else:
                    kv_cur[self._full_idx[li]] = new_st[j]
        for fi in range(self._p_full):
            nkv = kv_cur[fi]
            if (
                is_prefill
                and self.kv.prefill_mesh is not None
                and self.kv.decode_mesh is not None
                and self.kv.prefill_mesh != self.kv.decode_mesh
            ):
                nkv = rt_mesh.zero_copy_mesh_alias(nkv, self.kv.decode_mesh, tuple(self.kv.decode_spec))
            self.kv.replace_layer(fi, nkv)
        fk, _ = self._get_final_fn(is_prefill=is_prefill, tb=tb, compute_logits=cmp_lg, emit_pre_norm=emit_pn)
        if is_prefill:
            return self._layer_exec.call_executable(
                fk, (x, last_tok_idx, fw_pair), aot_head=(x, last_tok_idx), aot_stable=fw_pair, aot_tail=()
            )
        fin, pre_h, lg = self._layer_exec.call_executable(fk, (x, fw_pair), aot_head=(x,), aot_stable=fw_pair, aot_tail=())
        return fin, pre_h, lg, None, None, None

    def _run_prefill(
        self,
        token_ids: List[int],
        seq_lens: List[int],
        cu_q: List[int],
        block_tables: List[List[int]],
        gdn_st: Any,
        cmp_lg: bool,
        emit_pn: bool,
        hidden_in: Any,
        seq_keys: Any,
        is_mixed: bool,
        n_decode: int,
        mrope_pos: Any,
        token_resolver: Optional[Callable[[Any], Any]] = None,
        linear_block_tables: Optional[Sequence[Sequence[int]]] = None,
        last_only: bool = False,
        mm_features: Optional[Sequence[Any]] = None,
        mm_feature_locs: Optional[Sequence[int]] = None,
    ) -> SpmdForwardOutput:
        return run_prefill_step(
            self,
            token_ids,
            seq_lens,
            cu_q,
            block_tables,
            gdn_st,
            cmp_lg,
            emit_pn,
            hidden_in,
            seq_keys,
            is_mixed,
            n_decode,
            mrope_pos,
            token_resolver=token_resolver,
            linear_block_tables=linear_block_tables,
            last_only=last_only,
            mm_features=mm_features,
            mm_feature_locs=mm_feature_locs,
        )

    def _run_decode(
        self,
        token_ids: List[int],
        seq_lens: List[int],
        block_tables: List[List[int]],
        gdn_st: Any,
        cmp_lg: bool,
        emit_pn: bool,
        hidden_in: Any,
        cfg_map: Any,
        seq_keys: Any,
        mrope_pos: Any,
        token_resolver: Optional[Callable[[Any], Any]] = None,
    ) -> SpmdForwardOutput:
        import numpy as np

        jax, _, jnp = w_sb.require_worker_jax()
        mesh, dp_s, dax, tok_sh, bt_sh = self._dec_sharding()
        n_s = len(seq_lens)
        keys = self._norm_keys(seq_keys, block_tables, n_s)
        if dp_s > 1:
            bb, dp_owners = select_dp_batch_plan(self.owner_map, keys, dp_s, cfg_map, block_tables=block_tables)
        else:
            bb, dp_owners = decode_bucket_of(max(1, n_s), resolve_decode_buckets(cfg_map, dp_size=1)), None
        pps = self.pages_per_seq
        pk = self.owner_map.pack_dp_batch(
            keys,
            token_ids,
            seq_lens,
            block_tables,
            gdn_st,
            hidden_in,
            bb,
            pps,
            kv_pool=self.kv,
            owners=dp_owners,
            dp_sharded=(dp_s > 1),
        )
        c_list, r_list, has_g = _prepare_per_layer_gdn_in(
            gdn_st, bb, self._p_gdn, pk.orig_to_slot, self.cfg, self.tp_size, mesh, jax, jnp, dp_ax=dax
        )
        se = hidden_in is not None
        has_mr = mrope_pos is not None and mod_mm.decode_rope_differs(mrope_pos, seq_lens, bool(self._p_full))
        if se:
            entry = jax.device_put(
                jnp.zeros((bb, int(hidden_in.shape[1])), jnp.bfloat16)
                .at[jnp.asarray(pk.orig_to_slot, jnp.int32)]
                .set(jnp.asarray(hidden_in, jnp.bfloat16)),
                bt_sh,
            )
        else:
            t_np = np.asarray(pk.token_ids, np.int32)
            entry = jax.device_put(token_resolver(jax.device_put(t_np, self.primary_device)) if token_resolver is not None else t_np, tok_sh)
        rpos = mod_mm.bucket_decode_rope_positions(np.maximum(pk.seq_lens, 0), mrope_pos, pk.orig_to_slot, has_mr) if self._p_full > 0 else None
        if rpos is None:
            rp_d = None
        else:
            rp_d = jax.device_put(np.asarray(rpos, np.int32), tok_sh)
        if self._p_full > 0:
            meta_tail: Tuple[Any, ...] = (
                jax.device_put(np.maximum(np.asarray(pk.seq_lens, np.int32) + 1, 0), tok_sh),
                jax.device_put(np.asarray(pk.block_tables_local, np.int32), bt_sh),
                jax.device_put(has_g, self._rep_dec),
            )
        else:
            meta_tail = (None, None, jax.device_put(has_g, self._rep_dec))
        wv, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=cmp_lg)
        fin, pre_h, lg, _, _, _ = self._run_groups_and_final(
            is_prefill=False,
            tb=bb,
            pps=pps,
            se=se,
            cmp_lg=cmp_lg,
            emit_pn=emit_pn,
            entry=entry,
            pos_a=rp_d,
            meta_tail=meta_tail,
            c_list=c_list,
            r_list=r_list,
            wv=wv,
        )
        id_s = pk.orig_to_slot == list(range(n_s))
        if id_s:
            h_o, l_o, p_o = fin, lg, pre_h
        else:
            ix_b = jax.device_put(np.asarray(list(pk.orig_to_slot) + [0] * (bb - n_s), np.int32), self._rep_dec)
            gath = lambda a: None if a is None else _cached_gather_bucket_fn(jax, tuple(int(d) for d in a.shape), a.dtype, self._rep_dec)(a, ix_b)
            h_o, l_o, p_o = gath(fin), gath(lg), gath(pre_h)
        gdn_out = (
            StackedGdnStates(n_s, self._p_gdn, tuple(c_list), tuple(r_list), self._p_gdn, tuple(pk.orig_to_slot), dp_s)
            if self._p_gdn > 0
            else GdnStackStates.fresh(n_s, 0)
        )
        return SpmdForwardOutput(h_o, gdn_out, l_o, p_o, h_o if self.stage.is_last_stage else None, p_o, n_s, n_s)

    def forward(
        self,
        token_ids: List[int],
        seq_lens: List[int],
        cu_q: List[int],
        block_tables: List[List[int]],
        all_decode: bool = False,
        gdn_states: Optional[Any] = None,
        compute_logits: bool = False,
        collect_router: bool = False,
        emit_pre_norm_hidden: bool = False,
        cfg_map: Optional[Mapping[str, Any]] = None,
        slice_outputs: bool = True,
        hidden_in: Any = None,
        seq_keys: Optional[Sequence[Any]] = None,
        mode: Optional[str] = None,
        mm_features: Optional[Sequence[Any]] = None,
        mm_feature_locs: Optional[Sequence[int]] = None,
        mrope_positions: Optional[Any] = None,
        token_resolver: Optional[Callable[[Any], Any]] = None,
        linear_block_tables: Optional[Sequence[Sequence[int]]] = None,
        last_only: bool = False,
    ) -> SpmdForwardOutput:
        del collect_router, slice_outputs
        if all_decode:
            return self._run_decode(
                token_ids,
                seq_lens,
                block_tables,
                gdn_states,
                compute_logits,
                emit_pre_norm_hidden,
                hidden_in,
                cfg_map,
                seq_keys,
                mrope_positions,
                token_resolver=token_resolver,
            )
        n_total = len(seq_lens)
        if n_total > self._s_max:
            return forward_split_by_s_max(
                self,
                token_ids,
                seq_lens,
                cu_q,
                block_tables,
                gdn_states=gdn_states,
                compute_logits=compute_logits,
                emit_pre_norm_hidden=emit_pre_norm_hidden,
                cfg_map=cfg_map,
                hidden_in=hidden_in,
                seq_keys=seq_keys,
                mode=mode,
                mm_features=mm_features,
                mm_feature_locs=mm_feature_locs,
                mrope_positions=mrope_positions,
                token_resolver=token_resolver,
                linear_block_tables=linear_block_tables,
                last_only=last_only,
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
            None
            if linear_block_tables is None
            else [list(linear_block_tables[i]) if i < len(linear_block_tables) else [] for i in plan.perm]
        )
        out = self._run_prefill(
            tok_c,
            plan.canon_seq_lens,
            plan.canon_cu_q,
            plan.canon_block_tables,
            st_c,
            compute_logits,
            emit_pre_norm_hidden,
            hid_c,
            plan.canon_seq_keys,
            plan.is_mixed,
            plan.n_decode,
            permute_mrope_positions(plan, mrope_positions),
            token_resolver=token_resolver,
            linear_block_tables=canon_lbt,
            last_only=last_only,
            mm_features=mm_f_c,
            mm_feature_locs=mm_l_c,
        )
        return unpermute_mixed_output(plan, out)

    def forward_stage(
        self,
        hidden_in: Any,
        seq_lens: List[int],
        cu_q: List[int],
        block_tables: List[List[int]],
        all_decode: bool = False,
        gdn_states: Optional[Any] = None,
        compute_logits: bool = False,
        emit_pre_norm_hidden: bool = False,
        cfg_map: Optional[Mapping[str, Any]] = None,
        seq_keys: Optional[Sequence[Any]] = None,
        mrope_positions: Optional[Any] = None,
    ) -> SpmdForwardOutput:
        return self.forward(
            [0] * int(cu_q[-1]),
            seq_lens,
            cu_q,
            block_tables,
            all_decode=all_decode,
            gdn_states=gdn_states,
            compute_logits=compute_logits,
            emit_pre_norm_hidden=emit_pre_norm_hidden,
            cfg_map=cfg_map,
            hidden_in=hidden_in,
            seq_keys=seq_keys,
            mrope_positions=mrope_positions,
        )

    def precompile_buckets(
        self,
        prefill_buckets: Sequence[int],
        decode_buckets: Sequence[int],
        pps: Optional[int] = None,
        warmup_plan: Optional[PrefillWarmupPlan] = None,
        workers: Optional[int] = None,
    ) -> None:
        eff_w = self.precompile_workers if workers is None else int(workers)
        run_qwen35_precompile_plan(
            self,
            prefill_buckets,
            decode_buckets,
            pps=pps,
            warmup_plan=warmup_plan,
            workers=eff_w,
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
