# -*- coding: utf-8 -*-
"""Qwen3.5 per-group compiled SPMD executor (hybrid-cycle launch, decode execution, precompilation)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import multimodal as mod_mm, norms as mod_norms
from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta, layer_compile as rt_lc, pd_wire as rt_pd, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    RequestOwnerMap,
    SpmdForwardOutput,
    decode_bucket_of,
    pages_per_seq_bucket_of,
    permute_mixed_inputs,
    permute_mrope_positions,
    resolve_decode_buckets,
    resolve_mixed_batch_plan,
    select_dp_batch_bucket,
    unpermute_mixed_output,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    DEFAULT_PREFILL_TOKEN_BUCKETS,
    LAYER_FULL,
    LAYER_LINEAR,
    local_qwen35_config,
    mrope_cos_sin_device,
    rope_cos_sin_device,
)
from rtp_llm.tpu.worker.models.qwen35.exec_prefill import (
    _dense_dot,
    _run_transformer_layer,
    run_prefill_step,
)
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnStackStates,
    SpmdKvPool,
    StackedGdnStates,
    _prepare_per_layer_gdn_in,
)
from rtp_llm.tpu.worker.models.qwen35.weights import SpmdStageWeights, _ep_axis_for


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
        self.owner_map = RequestOwnerMap(kv_pool.kv_shards, kv_pool.pages_per_rank)
        w_sb.require_worker_jax()
        if cfg_map and cfg_map.get("prefill_token_buckets"):
            self._prefill_buckets = rt_meta.positive_buckets(cfg_map.get("prefill_token_buckets"), "prefill_token_buckets")
        else:
            self._prefill_buckets = DEFAULT_PREFILL_TOKEN_BUCKETS
        dec_b = resolve_decode_buckets(cfg_map, dp_size=self.mode_cfg.decode_dp_size)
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
        self.warmed_decode_buckets: List[int] = []
        self._rep_pre = rt_mesh.make_sharding(weights.prefill_mesh, ())
        self._rep_dec = rt_mesh.make_sharding(weights.decode_mesh, ())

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

    def _get_embed_fn(self, *, is_prefill: bool, tb: int, stage_entry: bool, has_mrope: bool) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", "embed", tb, stage_entry, has_mrope, self._p_full > 0)

        def _build() -> Any:
            jax, _, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P

            mesh, _, _, _, _, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp = P()
            tok_sp = P(tok_ax, None) if tok_ax else P()
            ent_sp = P(tok_ax, None) if (stage_entry and tok_ax) else (P(tok_ax) if tok_ax else rep_sp)
            need_rope = self._p_full > 0
            pos_sp = ((P(None, tok_ax) if has_mrope else P(tok_ax)) if tok_ax else rep_sp) if need_rope else None
            pf, theta, sec, hd = self.cfg.partial_rotary_factor, self.cfg.rope_theta, self.cfg.mrope_section, self.cfg.head_dim

            def _body(entry: Any, pos_a: Any, emb: Any) -> Any:
                x = entry.astype(jnp.bfloat16) if stage_entry else emb[entry].astype(jnp.bfloat16)
                if not need_rope:
                    return x, None, None
                if has_mrope:
                    cos, sin = mrope_cos_sin_device(pos_a, hd, pf, theta, sec, jnp)
                else:
                    cos, sin = rope_cos_sin_device(pos_a, hd, pf, theta, jnp)
                return x, cos, sin

            cos_sp = (P(tok_ax, None) if tok_ax else rep_sp) if need_rope else None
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
        is_mixed: bool,
        has_mrope: bool,
        sample_weights: Tuple[Dict[str, Any], ...],
    ) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", sig, tb, pps, is_mixed, has_mrope)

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
                meta_sp: Any = (cos_sp, cos_sp, rep_sp, rep_sp, rep_sp, cp_s1, cp_s1, cp_s1, rep_sp, rep_sp, rep_sp, rep_sp)
            else:
                dp_s1 = (P(dp_ax) if dp_ax else rep_sp) if self._p_full > 0 else None
                dp_s2 = (P(dp_ax, None) if dp_ax else rep_sp) if self._p_full > 0 else None
                meta_sp = (cos_sp, cos_sp, dp_s1, dp_s2, rep_sp)

            def _body(x: Any, grp_state: Any, grp_w: Any, meta: Any) -> Tuple[Any, Any]:
                if is_prefill:
                    cos, sin, sl_a, cu_a, bt_a, val_a, st_a, sid_a, ow_a, nr, n_dec, has_g = meta
                else:
                    cos, sin, sl_a, bt_a, has_g = meta
                    val_a = jnp.ones((int(x.shape[0]),), jnp.bool_)
                    cu_a = st_a = sid_a = ow_a = None
                    nr = 0
                    n_dec = 0
                out_st = []
                for j, (kind, is_moe) in enumerate(sig):
                    ld = grp_w[j]
                    if kind == LAYER_LINEAR:
                        c_l, r_l = grp_state[j]
                        nsl = int(c_l.shape[0])
                        x, c_n, r_n, _ = _run_transformer_layer(
                            x, ld, kind, is_moe, self.cfg, self.local_cfg, c_l, r_l, has_g, None, cos, sin,
                            is_prefill, is_mixed, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, ow_a, nr, nsl,
                            tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                        )
                        out_st.append((c_n.astype(c_l.dtype), r_n.astype(r_l.dtype)))
                    else:
                        kv_l = grp_state[j]
                        x, _, _, kv_n = _run_transformer_layer(
                            x, ld, kind, is_moe, self.cfg, self.local_cfg, None, None, has_g, kv_l, cos, sin,
                            is_prefill, is_mixed, n_dec, val_a, st_a, sid_a, sl_a, cu_a, bt_a, ow_a, nr, 0,
                            tb, cp_ax, cp_sz, ep_ax, ep_sz, tp_ax, tp_sz, self.gmm_rhs_pre, sm_scale, jax, jnp, lax,
                        )
                        out_st.append(kv_n.astype(kv_l.dtype))
                return x, tuple(out_st)

            return rt_mesh.shard_map_compat(
                jax, _body, mesh=mesh, in_specs=(tok_sp, st_sp, w_sp, meta_sp), out_specs=(tok_sp, st_sp)
            )

        return key, self._layer_exec.get_or_build(key, _build, donate_argnums=(1,))

    def _get_final_fn(
        self, *, is_prefill: bool, tb: int, compute_logits: bool, emit_pre_norm: bool
    ) -> Tuple[Any, Any]:
        key = ("prefill" if is_prefill else "decode", "final_norm", tb, compute_logits, emit_pre_norm, self.stage.is_last_stage)

        def _build() -> Any:
            jax, lax, jnp = w_sb.require_worker_jax()
            from jax.sharding import PartitionSpec as P

            mesh, _, _, _, _, _, _, _, tok_ax = self._mesh_axes(is_prefill)
            rep_sp = P()
            tok_sp = P(tok_ax, None) if tok_ax else P()
            is_last, eps = self.stage.is_last_stage, self.cfg.rms_norm_eps

            def _body(x: Any, fw_pair: Tuple[Any, Any]) -> Tuple[Any, Any, Any]:
                fn_w, lm_w = fw_pair
                pre_h = x if emit_pre_norm else None
                if is_last and fn_w is not None:
                    fin = mod_norms.zero_centered_rms_norm(x, fn_w, eps=eps, out_dtype=jnp.bfloat16, jnp=jnp, lax=lax)
                else:
                    fin = x
                lg = _dense_dot(fin, lm_w[0], lm_w[1], lax, jnp) if (compute_logits and is_last and lm_w is not None) else None
                return fin, pre_h, lg

            lm_sp = (rep_sp, None) if (compute_logits and is_last) else None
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
        is_mixed: bool,
        has_mr: bool,
        entry: Any,
        pos_a: Any,
        meta_tail: Tuple[Any, ...],
        c_list: List[Any],
        r_list: List[Any],
        wv: Tuple[Any, Any, Any, Any, Any],
    ) -> Tuple[Any, Any, Any]:
        emb, layers_w, fw_pair, _, _ = wv
        self._record_bucket_key(is_prefill, ("pre" if is_prefill else "dec", tb, pps, se, cmp_lg, emit_pn, is_mixed, has_mr))
        ek, _ = self._get_embed_fn(is_prefill=is_prefill, tb=tb, stage_entry=se, has_mrope=has_mr)
        x, cos, sin = self._layer_exec.call_executable(ek, (entry, pos_a, emb), aot_head=(entry, pos_a), aot_stable=emb, aot_tail=())
        meta = (cos, sin, *meta_tail)
        kv_cur = [self.kv.layer_for_mesh(fi, is_prefill=is_prefill) for fi in range(self._p_full)]
        for g in self._layer_groups:
            grp_w = tuple(layers_w[li] for li in g.layer_indices)
            grp_st = tuple(
                ((c_list[self._gdn_idx[li]], r_list[self._gdn_idx[li]]) if self._gdn_idx[li] >= 0 else kv_cur[self._full_idx[li]])
                for li in g.layer_indices
            )
            gk, _ = self._get_group_fn(
                g.sig, is_prefill=is_prefill, tb=tb, pps=pps, is_mixed=is_mixed, has_mrope=has_mr, sample_weights=grp_w
            )
            x, new_st = self._layer_exec.call_executable(gk, (x, grp_st, grp_w, meta))
            for j, li in enumerate(g.layer_indices):
                gi = self._gdn_idx[li]
                if gi >= 0:
                    c_list[gi], r_list[gi] = new_st[j]
                else:
                    kv_cur[self._full_idx[li]] = new_st[j]
        for fi in range(self._p_full):
            nkv = kv_cur[fi]
            if is_prefill and self.kv.kv_shards > 1:
                nkv = rt_mesh.zero_copy_mesh_alias(nkv, self.kv.decode_mesh, tuple(self.kv.decode_spec))
            self.kv.replace_layer(fi, nkv)
        fk, _ = self._get_final_fn(is_prefill=is_prefill, tb=tb, compute_logits=cmp_lg, emit_pre_norm=emit_pn)
        return self._layer_exec.call_executable(fk, (x, fw_pair), aot_head=(x,), aot_stable=fw_pair, aot_tail=())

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
            bb = select_dp_batch_bucket(self.owner_map, keys, dp_s, cfg_map)
        else:
            bb = decode_bucket_of(max(1, n_s), resolve_decode_buckets(cfg_map, dp_size=1))
        pps = pages_per_seq_bucket_of(max([len(r) for r in block_tables], default=1))
        pk = self.owner_map.pack_dp_batch(keys, token_ids, seq_lens, block_tables, gdn_st, hidden_in, bb, pps)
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
            t_arr = jnp.asarray(pk.token_ids, jnp.int32)
            entry = jax.device_put(token_resolver(t_arr) if token_resolver is not None else t_arr, tok_sh)
        rpos = mod_mm.bucket_decode_rope_positions(np.maximum(pk.seq_lens, 0), mrope_pos, pk.orig_to_slot, has_mr) if self._p_full > 0 else None
        if rpos is None:
            rp_d = None
        else:
            rp_sh = rt_mesh.make_sharding(mesh, (None, dax) if dax else ()) if has_mr else tok_sh
            rp_d = jax.device_put(jnp.asarray(np.asarray(rpos, np.int32), jnp.int32), rp_sh)
        if self._p_full > 0:
            meta_tail: Tuple[Any, ...] = (
                jax.device_put(jnp.maximum(jnp.asarray(pk.seq_lens, jnp.int32) + 1, 0), tok_sh),
                jax.device_put(jnp.asarray(pk.block_tables_local, jnp.int32), bt_sh),
                jax.device_put(has_g, self._rep_dec),
            )
        else:
            meta_tail = (None, None, jax.device_put(has_g, self._rep_dec))
        wv, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=cmp_lg)
        fin, pre_h, lg = self._run_groups_and_final(
            is_prefill=False,
            tb=bb,
            pps=pps,
            se=se,
            cmp_lg=cmp_lg,
            emit_pn=emit_pn,
            is_mixed=False,
            has_mr=has_mr,
            entry=entry,
            pos_a=rp_d,
            meta_tail=meta_tail,
            c_list=c_list,
            r_list=r_list,
            wv=wv,
        )
        id_s = pk.orig_to_slot == list(range(bb))
        gath = lambda a: None if a is None else (a[:n_s] if id_s else a[jnp.asarray(pk.orig_to_slot, jnp.int32)])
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
        if hidden_in is None and mm_features:
            eh = mod_mm.embed_and_scatter_mm_spmd(
                token_ids, self.cfg.vocab_size, self.w.sb_weights_tree, mm_features, mm_feature_locs, self._rep_pre
            )
            if eh is not None:
                hidden_in = eh
        plan = resolve_mixed_batch_plan(seq_lens, cu_q, block_tables, mode=mode, seq_keys=seq_keys)
        tok_c, st_c, hid_c = permute_mixed_inputs(plan, token_ids, gdn_states, hidden_in)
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

    def precompile_buckets(self, prefill_buckets: Sequence[int], decode_buckets: Sequence[int], pps: int = 1) -> None:
        se, pi = not self.stage.is_first_stage, int(pps)
        can_dec = self._aot is not None and not (self.mode_cfg.decode_mode == "single" and self.mode_cfg.prefill_mode != "single")
        jax, _, jnp = w_sb.require_worker_jax()
        mesh, dp_s, dax, tok_sh, bt_sh = self._dec_sharding()
        wv_d, _ = self.w.stable_view(is_prefill=False, stage_entry=se, compute_logits=False)
        wv_p, _ = self.w.stable_view(is_prefill=True, stage_entry=se, compute_logits=False)
        rep_groups: List[rt_lc.LayerGroupSpec] = []
        seen_sigs: set = set()
        for g in self._layer_groups:
            if g.sig not in seen_sigs:
                seen_sigs.add(g.sig)
                rep_groups.append(g)
        for bb in (int(b) for b in decode_buckets):
            if can_dec and (dp_s <= 1 or bb % dp_s == 0):
                c_list, r_list, has_g = _prepare_per_layer_gdn_in(
                    None, bb, self._p_gdn, (), self.cfg, self.tp_size, mesh, jax, jnp, dp_ax=dax
                )
                if se:
                    entry = jax.device_put(jnp.zeros((bb, self.cfg.hidden_size), jnp.bfloat16), bt_sh)
                else:
                    entry = jax.device_put(jnp.zeros((bb,), jnp.int32), tok_sh)
                rp_d = jax.device_put(jnp.zeros((bb,), jnp.int32), tok_sh) if self._p_full > 0 else None
                if self._p_full > 0:
                    meta_tail: Tuple[Any, ...] = (
                        jax.device_put(jnp.zeros((bb,), jnp.int32), tok_sh),
                        jax.device_put(jnp.full((bb, pi), -1, jnp.int32), bt_sh),
                        jax.device_put(has_g, self._rep_dec),
                    )
                else:
                    meta_tail = (None, None, jax.device_put(has_g, self._rep_dec))
                self._run_groups_and_final(
                    is_prefill=False,
                    tb=bb,
                    pps=pi,
                    se=se,
                    cmp_lg=False,
                    emit_pn=False,
                    is_mixed=False,
                    has_mr=False,
                    entry=entry,
                    pos_a=rp_d,
                    meta_tail=meta_tail,
                    c_list=c_list,
                    r_list=r_list,
                    wv=wv_d,
                )
            else:
                self._record_bucket_key(False, ("dec", bb, pi, se, False, False, False, False))
                self._get_embed_fn(is_prefill=False, tb=bb, stage_entry=se, has_mrope=False)
                for g in rep_groups:
                    self._get_group_fn(
                        g.sig,
                        is_prefill=False,
                        tb=bb,
                        pps=pi,
                        is_mixed=False,
                        has_mrope=False,
                        sample_weights=tuple(wv_d[1][li] for li in g.layer_indices),
                    )
                self._get_final_fn(is_prefill=False, tb=bb, compute_logits=False, emit_pre_norm=False)
            if bb not in self.warmed_decode_buckets:
                self.warmed_decode_buckets.append(bb)
        for tb in (int(t) for t in prefill_buckets):
            self._record_bucket_key(True, ("pre", tb, pi, se, False, False, False, False))
            self._get_embed_fn(is_prefill=True, tb=tb, stage_entry=se, has_mrope=False)
            for g in rep_groups:
                self._get_group_fn(
                    g.sig,
                    is_prefill=True,
                    tb=tb,
                    pps=pi,
                    is_mixed=False,
                    has_mrope=False,
                    sample_weights=tuple(wv_p[1][li] for li in g.layer_indices),
                )
            self._get_final_fn(is_prefill=True, tb=tb, compute_logits=False, emit_pre_norm=False)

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
