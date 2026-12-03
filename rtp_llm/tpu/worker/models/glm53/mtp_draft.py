# -*- coding: utf-8 -*-
"""GLM-5.3 compiled SPMD MTP speculative draft controller and proposer."""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import norms, sampling
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, layer_compile, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    DsaStepMeta,
    Glm53Geometry,
    Glm53SpmdPlan,
    MtpDraftJitError,
    PAGE_SIZE,
    TAG_MLA_KV,
    TOPK,
    _phase_axes,
    build_jw_pspecs,
    build_pool_pspecs,
    build_step_meta,
    mtp_draft_jit_config,
    pack_step_meta,
    release_dp_pages,
    resolve_glm53_spmd_plan,
)
from .exec_spmd import (
    _dp_migrate_step,
    _dp_prefill_step,
    _init_spmd_ctx,
    _pack_tok_meta,
    _unpack_step_meta,
    eval_ep_moe,
    rebind_array,
    run_layer_core,
)
from .types import Glm53DraftJaxWeights, Glm53PhaseMeshes
from .weights import build_draft_jax_weights
from . import weights_stream


def draft_page_pin(kv_len: int, num_new: int, page_size: int = PAGE_SIZE) -> int:
    return max(1, (int(kv_len) + int(num_new) + int(page_size) - 1) // int(page_size))


def check_draft_write_span(block_tables: Sequence[Sequence[int]], kv_lens: Sequence[int], num_new: int, page_size: int = PAGE_SIZE) -> None:
    for i, (bt, kl) in enumerate(zip(block_tables, kv_lens)):
        if len(bt) < (need := draft_page_pin(kl, num_new, page_size)):
            raise MtpDraftJitError(f"draft seq {i}: block_table len {len(bt)} < required pages {need}")


def _make_spmd_draft_step_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Glm53DraftJaxWeights, phase: str, t_b: int, s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int) -> Any:
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, phase)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, phase)
    tok_sp = P(p_ax, None) if p_sz > 1 else P()

    def _body(meta_flat: Any, tok_meta: Any, paired_h: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        u = _unpack_step_meta(meta_flat, t_b, s_b, p_b)
        x = norms.pin_bf16(mtp.mtp_fuse_hidden_embed(dw.embed[jnp.clip(tok_meta[:, 0], 0, geom.vocab - 1)], paired_h, dw.enorm, dw.hnorm, dw.eh_proj, eps=geom.rms_norm_eps, embed_first=True), parity and not use_tpu).astype(jnp.bfloat16 if use_tpu else jnp.float32)
        lw = dw.layer
        x, nmn, nmr, nip, _ = run_layer_core(x, lw, lw.indexer, mn, mr, ip, jnp.full((int(x.shape[0]), TOPK), -1, jnp.int32), has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=tok_meta[:, 1], tok_seq=tok_meta[:, 2], tok_valid=(tok_meta[:, 3] != 0), seq_lens=u.seq_lens, q_lens=u.q_lens, cu_q_lens=u.cu_q_lens, page_indices=u.page_indices, dist=u.distribution, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=(not is_pf), tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=(p_ax if p_sz > 1 else None), p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method)
        return norms.rms_norm(x, dw.head_norm, geom.rms_norm_eps, pin=parity), nmn, nmr, nip

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, mn_sp, mr_sp, idx_sp))
    need_unzig = is_pf and p_sz > 1 and plan.cp_zigzag
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(lambda *args: ((lambda o: (mla_dsa.unzigzag_cp(o[0], p_sz), o[1], o[2], o[3]))(smap(*args)) if need_unzig else smap(*args)))


def _make_spmd_draft_propose_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Glm53DraftJaxWeights, t_b: int, s_b: int, p_b: int, k_steps: int, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, "decode")
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, "decode")
    tok_sp = P(p_ax, None) if p_sz > 1 else P()
    hid_sp = P(p_ax, None, None) if p_sz > 1 else P()

    def _body(meta_base: Any, tok_base: Any, seed_h: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        u, lw, s_loc = _unpack_step_meta(meta_base, t_b, s_b, p_b), dw.layer, int(tok_base.shape[0])
        base_sl, ql, cql, pi, dist = u.seq_lens, u.q_lens, u.cu_q_lens, u.page_indices, u.distribution
        base_pos, t_seq, t_val = tok_base[:, 1], tok_base[:, 2], (tok_base[:, 3] != 0)
        init_t, init_h = tok_base[:, 0], seed_h.astype(jnp.bfloat16 if use_tpu else jnp.float32)
        ids_buf = jnp.zeros((s_loc, k_steps), jnp.int32)
        hid_buf = jnp.zeros((s_loc, k_steps, geom.hidden), jnp.float32)
        init_tk = jnp.full((s_loc, TOPK), -1, jnp.int32)

        def _step(si: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
            cur_t, cur_h, mn_c, mr_c, ip_c, id_b, hd_b = carry
            kvl_s = base_sl + si + jnp.int32(1)
            pos_s = base_pos + si
            x = norms.pin_bf16(mtp.mtp_fuse_hidden_embed(dw.embed[jnp.clip(cur_t, 0, geom.vocab - 1)], cur_h, dw.enorm, dw.hnorm, dw.eh_proj, eps=geom.rms_norm_eps, embed_first=True), parity and not use_tpu).astype(jnp.bfloat16 if use_tpu else jnp.float32)
            x, mn_n, mr_n, ip_n, _ = run_layer_core(x, lw, lw.indexer, mn_c, mr_c, ip_c, init_tk, has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=pos_s, tok_seq=t_seq, tok_valid=t_val, seq_lens=kvl_s, q_lens=ql, cu_q_lens=cql, page_indices=pi, dist=dist, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=True, tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=(p_ax if p_sz > 1 else None), p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method)
            h_s = norms.rms_norm(x, dw.head_norm, geom.rms_norm_eps, pin=parity)
            nxt_t = sampling.greedy_sample_chunked_jax(h_s, dw.head_w)
            return nxt_t, h_s, mn_n, mr_n, ip_n, id_b.at[:, si].set(nxt_t), hd_b.at[:, si, :].set(h_s.astype(jnp.float32))

        _, _, mn_o, mr_o, ip_o, ids_o, hid_o = lax.fori_loop(0, k_steps, _step, (init_t, init_h, mn, mr, ip, ids_buf, hid_buf))
        return ids_o, hid_o, mn_o, mr_o, ip_o

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, hid_sp, mn_sp, mr_sp, idx_sp))
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(smap)


class Glm53MtpDraftJitController:
    def __init__(self, runner: Any, plan: Glm53SpmdPlan, *, k_scale: float = 1.0, parity: bool = True) -> None:
        self._runner, self.plan, self.geometry = runner, plan, runner.geometry
        self.mtp_layer, self.k_scale, self.parity = int(runner.layer_plan.mtp_layer), float(k_scale), bool(parity)
        self._built = self._use_tpu = False
        self._dsa = self._exec = self._layer_exec = None
        self._meshes = Glm53PhaseMeshes(prefill=None, decode=None)
        self._dw_by_phase: Dict[str, Glm53DraftJaxWeights] = {}
        self._dw_pspecs: Dict[str, Glm53DraftJaxWeights] = {}
        self._jitted: Dict[Any, Any] = {}
        self._logical_to_phys_dp: Dict[int, int] = {}
        self._dp_used: Dict[int, int] = {}
        self._mig_cache: Dict[Any, Any] = {}
        self._guard_armed: bool = False
        self._last_guard_report: Any = None
        self._warmed_in_rows: Set[int] = set()
        self._warmed_perm_keys: Set[Tuple[str, int, str]] = set()

    @property
    def layer_exec(self) -> Optional[layer_compile.CompiledLayerExecutor]:
        return self._layer_exec

    def _ensure_phase_weights(self, phase: str) -> None:
        if phase in self._dw_by_phase:
            return
        if self.plan.pd_role in ("prefill", "decode") and phase != self.plan.pd_role:
            raise ValueError(f"pd_role={self.plan.pd_role!r} forbids phase {phase!r}")
        p0 = self.plan.primary_phase
        self._dw_by_phase[phase], self._dw_pspecs[phase] = weights_stream.alias_pytree_to_phase(
            self._dw_by_phase[p0], self.plan, self._meshes.for_phase(phase), phase
        )

    def build(self) -> None:
        if self._built:
            return
        jax, _, _ = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        self._use_tpu, self._dsa, self._exec, self._meshes = _init_spmd_ctx(self._runner, self.plan)
        self._jitted = self._exec._step_fns
        self._layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, label="glm53_mtp_draft")
        p0 = self.plan.primary_phase
        mesh0 = self._meshes.for_phase(p0)
        trunk = self._runner._jax_trunk
        if trunk is not None and not trunk._built:
            trunk.build()
        trunk_jw = None if trunk is None else trunk._jw_by_phase.get(p0)
        trunk_embed = None if trunk_jw is None else trunk_jw.embed
        trunk_head = None if trunk_jw is None else trunk_jw.lm_head
        if self._runner.weights is not None:
            raw_dw = build_draft_jax_weights(self._runner.weights, use_tpu=self._use_tpu)
            _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(self.plan, mesh0, p0)
            ps = build_jw_pspecs(raw_dw, tp_axis=tp_ax, ep_axis=ep_ax)
            self._dw_pspecs[p0] = ps
            self._dw_by_phase[p0] = jax.tree_util.tree_map(lambda a, s: None if a is None else jax.device_put(a, NamedSharding(mesh0, s)), raw_dw, ps, is_leaf=lambda x: x is None)
        else:
            p0, dw0, ps0 = weights_stream.stream_draft_weights(
                self._runner.config["model_path"], self.geometry, self._runner.layer_plan, self.plan, self._meshes,
                cfg_map=self._runner.config, use_tpu=self._use_tpu, trunk_embed=trunk_embed, trunk_head=trunk_head,
            )
            self._dw_by_phase[p0], self._dw_pspecs[p0] = dw0, ps0
        self._built = True

    def invalidate_dp_blocks(self, block_ids: Sequence[int]) -> None:
        release_dp_pages(block_ids, self._logical_to_phys_dp, self._dp_used)

    def _head_w(self, phase: str) -> Any:
        self._ensure_phase_weights(phase)
        return self._dw_by_phase[phase].head_w

    def _warm_dp_mig(self, mesh: Any) -> None:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        pools = self._runner.kv_pools
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, "decode")
        base_cap = max(64, int(self.plan.decode_buckets[-1]) * int(self.plan.max_pages_per_seq))
        mn, mr = pools.mla_pair(self.mtp_layer)
        ip = pools.indexer_row(self.mtp_layer)
        n_pg = int(mn.shape[0])
        s_i = spmd_mesh.put_replicated_for_array(jax, mn, np.zeros((base_cap,), np.int32))
        d_i = spmd_mesh.put_replicated_for_array(jax, mn, np.full((base_cap,), n_pg, np.int32))

        def _warm_one(arr: Any, sp_: Any, tag: str) -> Any:
            sh = NamedSharding(mesh, sp_)
            fn = self._mig_cache.get((tag, sh, base_cap)) or self._mig_cache.setdefault(
                (tag, sh, base_cap),
                aot_compile.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, s, d: a.at[d].set(a[s], mode="drop")),
            )
            return fn(arr, s_i, d_i)

        nmn, nmr = _warm_one(mn, mn_sp, "mn"), _warm_one(mr, mr_sp, "mr")
        nip = _warm_one(ip, idx_sp, "idx")
        pools.replace_mla(self.mtp_layer, nmn, nmr)
        pools.replace_indexer(self.mtp_layer, nip)

    def _prepare_draft_pools(self, phase: str, step: DsaStepMeta, s_b: int) -> Tuple[Any, Any, Any, DsaStepMeta, Any, str, int]:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        mesh = self._meshes.for_phase(phase)
        p_ax = spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP
        p_sz = int(mesh.shape[p_ax])
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        pools = self._runner.kv_pools
        mn, mr = pools.mla_pair(self.mtp_layer)
        mn, mr, ip, eff_step = rebind_array(mn, mesh, mn_sp), rebind_array(mr, mesh, mr_sp), rebind_array(pools.indexer_row(self.mtp_layer), mesh, idx_sp), step
        total_pages = int(self._runner.num_blocks[TAG_MLA_KV])
        if phase == "prefill" and (self.plan.uses_dp or self._logical_to_phys_dp or self._dp_used):
            eff_step = _dp_prefill_step(step, total_pages, self._logical_to_phys_dp, self._dp_used)
        if phase == "decode" and self.plan.uses_dp and self.plan.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED:
            eff_step, copies, _ = _dp_migrate_step(step, s_b, self.plan, total_pages, self._logical_to_phys_dp, self._dp_used)
            if copies:
                base_cap = max(64, int(self.plan.decode_buckets[-1]) * int(self.plan.max_pages_per_seq))
                pad_len = base_cap if len(copies) <= base_cap else (1 << (len(copies) - 1).bit_length())
                n_pg = int(mn.shape[0])
                s_np = np.zeros((pad_len,), np.int32)
                d_np = np.full((pad_len,), n_pg, np.int32)
                for i, (sa, da) in enumerate(copies):
                    s_np[i], d_np[i] = int(sa), int(da)
                s_i = spmd_mesh.put_replicated_for_array(jax, mn, s_np)
                d_i = spmd_mesh.put_replicated_for_array(jax, mn, d_np)

                def _cp(arr: Any, sp_: Any, tag: str) -> Any:
                    sh = NamedSharding(mesh, sp_)
                    fn = self._mig_cache.get((tag, sh, pad_len)) or self._mig_cache.setdefault(
                        (tag, sh, pad_len),
                        aot_compile.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, s, d: a.at[d].set(a[s], mode="drop")),
                    )
                    return fn(arr, s_i, d_i)

                mn, mr, ip = _cp(mn, mn_sp, "mn"), _cp(mr, mr_sp, "mr"), _cp(ip, idx_sp, "idx")
        return mn, mr, ip, eff_step, mesh, p_ax, p_sz

    def _prep_paired_device(self, paired_h: Any, total: int, t_b: int, tok_s: Any, rep_s: Any, *, phase: str, uses_cp: bool, p_sz: int) -> Any:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if type(paired_h).__module__.startswith(("jax", "jaxlib")):
            in_rows, hid = int(paired_h.shape[0]), int(self.geometry.hidden)
            pad_key = ("draft_pad_h", phase, in_rows, int(t_b), bool(uses_cp and self.plan.cp_zigzag), str(paired_h.dtype))
            if self._layer_exec is not None and (not self._guard_armed or pad_key in self._layer_exec.compiled_keys()):
                ph_in = spmd_mesh.put_to_target(jax, paired_h, rep_s) if paired_h.sharding != rep_s else paired_h

                def _build_pad() -> Callable[..., Any]:
                    def _pf(a: Any, tot_i: Any) -> Any:
                        a_f = jnp.asarray(a, jnp.float32)
                        if int(a_f.shape[0]) < int(t_b):
                            sub = jnp.pad(a_f, ((0, int(t_b) - int(a_f.shape[0])), (0, 0)))
                        else:
                            sub = a_f[: int(t_b)]
                        padded = jnp.where((jnp.arange(int(t_b), dtype=jnp.int32) < tot_i)[:, None], sub, jnp.float32(0.0))
                        if uses_cp and self.plan.cp_zigzag and p_sz > 1:
                            chunk_n = int(t_b) // (2 * int(p_sz))
                            chunks = padded.reshape(2 * int(p_sz), chunk_n, hid)
                            perm = jnp.asarray([v for r in range(int(p_sz)) for v in (r, 2 * int(p_sz) - 1 - r)], jnp.int32)
                            return chunks[perm].reshape(int(t_b), hid)
                        return padded

                    return _pf

                tot_d = jax.device_put(np.int32(total), rep_s)
                return self._layer_exec.run_stage(pad_key, _build_pad, (ph_in, tot_d), out_shardings=tok_s)
        ph_arr = np.zeros((t_b, self.geometry.hidden), np.float32)
        ph_src = np.asarray(jax.device_get(paired_h), np.float32) if type(paired_h).__module__.startswith(("jax", "jaxlib")) else np.asarray(paired_h, np.float32)
        ph_arr[:total] = ph_src[:total]
        if uses_cp and self.plan.cp_zigzag:
            ph_arr = spmd_mesh.cp_shard_sequence(ph_arr, p_sz, seq_axis=0, zigzag=True)
        return jax.device_put(ph_arr, tok_s)

    def _guard_ctx(self, jax: Any, label: str) -> Any:
        if not self._guard_armed:
            return None
        return ZeroRecompileGuard(
            jax,
            layer_exec=self._layer_exec,
            count_executables=lambda: len(self._jitted) + len(self._mig_cache),
            strict=True,
            label=label,
        )

    def forward_step(self, token_ids: Sequence[int], positions: Sequence[int], paired_h: Any, step: DsaStepMeta, *, mode: str = "decode", keep_bucketed: bool = False) -> Any:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built:
            self.build()
        phase, total, n_seq = ("decode" if str(mode).lower() == "decode" else "prefill"), int(step.total_tokens), int(step.num_seqs)
        guard = self._guard_ctx(jax, f"glm53_mtp.{phase}")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                self._ensure_phase_weights(phase)
                t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step.pages_per_seq)) if phase == "decode" else self.plan.bucket_prefill_shape(total, n_seq, int(step.pages_per_seq))
                mn, mr, ip, eff_step, mesh, p_ax, p_sz = self._prepare_draft_pools(phase, step, s_b)
                dst_idx: Optional[List[int]] = None
                tok_meta_np: Any = None
                if phase == "decode":
                    if p_sz <= 1:
                        if total > t_b:
                            t_b = batch_meta.pick_bucket(max(1, total), self.plan.prefill_token_buckets, align=1, label="mtp_decode")
                    else:
                        s_loc = s_b // p_sz
                        q_l = [int(x) for x in eff_step.q_lens]
                        rank_toks = [sum(q_l[r * s_loc : min(n_seq, (r + 1) * s_loc)]) for r in range(p_sz)]
                        max_rq = max(rank_toks, default=1)
                        if max_rq > s_loc:
                            t_b = batch_meta.pick_bucket(max(1, p_sz * max_rq), self.plan.prefill_token_buckets, align=p_sz, label="mtp_dp_decode")
                            t_loc = t_b // p_sz
                            cu = np.asarray(eff_step.cu_q_lens, np.int32)
                            tok_meta_np = np.zeros((t_b, 4), np.int32)
                            dst_idx = []
                            src_off = 0
                            for r in range(p_sz):
                                cnt = rank_toks[r]
                                if cnt <= 0:
                                    continue
                                s0, s1 = r * s_loc, min(n_seq, (r + 1) * s_loc)
                                seq_ids = np.zeros((cnt,), np.int32)
                                base_c = int(cu[s0])
                                for s in range(s0, s1):
                                    seq_ids[int(cu[s]) - base_c : int(cu[s + 1]) - base_c] = s
                                dst0, dst1 = r * t_loc, r * t_loc + cnt
                                tok_meta_np[dst0:dst1, 0] = np.asarray(token_ids[src_off : src_off + cnt], np.int32)
                                tok_meta_np[dst0:dst1, 1] = np.asarray(positions[src_off : src_off + cnt], np.int32)
                                tok_meta_np[dst0:dst1, 2] = seq_ids
                                tok_meta_np[dst0:dst1, 3] = 1
                                dst_idx.extend(range(dst0, dst1))
                                src_off += cnt
                fn = self._exec.get_or_compile((phase, t_b, s_b, p_b), lambda: _make_spmd_draft_step_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs[phase], phase=phase, t_b=t_b, s_b=s_b, p_b=p_b, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV])))
                uses_cp = phase == "prefill" and p_sz > 1
                rep_s = spmd_mesh.make_sharding(mesh, ())
                tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
                if dst_idx is not None:
                    assert tok_meta_np is not None and self._layer_exec is not None
                    dst_pad = np.full((t_b,), t_b, np.int32)
                    dst_pad[: len(dst_idx)] = np.asarray(dst_idx, np.int32)
                    if type(paired_h).__module__.startswith(("jax", "jaxlib")) and (not self._guard_armed or (int(paired_h.shape[0]) in self._warmed_in_rows and int(paired_h.shape[0]) <= t_b)):
                        in_r, hid = int(paired_h.shape[0]), int(self.geometry.hidden)
                        ph_in = spmd_mesh.put_to_target(jax, paired_h, rep_s) if paired_h.sharding != rep_s else paired_h
                        ph_d = self._layer_exec.run_stage(
                            ("draft_dp_scatter_h", in_r, t_b, str(ph_in.dtype)),
                            lambda _tb=t_b, _ir=in_r, _hid=hid: (
                                lambda a, ix: jnp.zeros((_tb, _hid), jnp.float32).at[ix[:_ir]].set(jnp.asarray(a, jnp.float32)[:_ir], mode="drop")
                            ),
                            (ph_in, jax.device_put(dst_pad, rep_s)),
                            out_shardings=tok_s,
                        )
                    else:
                        ph_arr = np.zeros((t_b, self.geometry.hidden), np.float32)
                        if dst_idx:
                            ph_src = np.asarray(jax.device_get(paired_h), np.float32) if type(paired_h).__module__.startswith(("jax", "jaxlib")) else np.asarray(paired_h, np.float32)
                            ph_arr[np.asarray(dst_idx, np.int32)] = ph_src[:total]
                        ph_d = jax.device_put(ph_arr, tok_s)
                    tok_d = jax.device_put(tok_meta_np, tok_s)
                else:
                    ph_d = self._prep_paired_device(paired_h, total, t_b, tok_s, rep_s, phase=phase, uses_cp=uses_cp, p_sz=p_sz)
                    tok_d = jax.device_put(_pack_tok_meta(token_ids, positions, eff_step, t_b, uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag), tok_s)
                h_out, nmn, nmr, nip = fn(jax.device_put(pack_step_meta(t_b, s_b, p_b, eff_step, token_ids, positions), rep_s), tok_d, ph_d, self._dw_by_phase[phase], mn, mr, ip)
                pools = self._runner.kv_pools
                pools.replace_mla(self.mtp_layer, nmn, nmr)
                pools.replace_indexer(self.mtp_layer, nip)
                assert self._layer_exec is not None
                if dst_idx is not None:
                    gather_pad = np.zeros((t_b,), np.int32)
                    gather_pad[: len(dst_idx)] = np.asarray(dst_idx, np.int32)
                    h_out = self._layer_exec.run_stage(
                        ("draft_dp_gather_h", t_b, str(h_out.dtype)),
                        lambda: (lambda a, ix: a[ix]),
                        (h_out, jax.device_put(gather_pad, rep_s)),
                        out_shardings=tok_s,
                    )
                if keep_bucketed or total >= int(h_out.shape[0]):
                    return h_out
                return jax.device_put(np.asarray(jax.device_get(h_out))[:total], rep_s)
        finally:
            if guard is not None:
                self._last_guard_report = guard.report

    def propose_steps(self, seed_tokens: Sequence[int], base_kv_lens: Sequence[int], seed_hiddens: Any, block_tables: Sequence[Sequence[int]], num_steps: int, *, return_logits: bool = False, seed_tokens_dev: Any = None) -> Tuple[Any, Any, Optional[Any]]:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built:
            self.build()
        guard = self._guard_ctx(jax, "glm53_mtp.propose")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                self._ensure_phase_weights("decode")
                n_seq = len(base_kv_lens) if seed_tokens_dev is not None else len(seed_tokens)
                k_steps = max(1, int(num_steps))
                seed_host = [0] * n_seq if seed_tokens_dev is not None else [int(t) for t in seed_tokens]
                step_base = build_step_meta({"cu_seqlens": list(range(n_seq + 1)), "kv_lens": [int(l) + 1 for l in base_kv_lens], "block_tables": block_tables}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size)
                step_zero = DsaStepMeta(np.asarray(base_kv_lens, np.int32), step_base.q_lens, step_base.cu_q_lens, step_base.page_indices, n_seq, n_seq, step_base.pages_per_seq, step_base.distribution, np.asarray(base_kv_lens, np.int32), step_base.page_size)
                t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step_zero.pages_per_seq))
                mn, mr, ip, eff_step, mesh, p_ax, p_sz = self._prepare_draft_pools("decode", step_zero, s_b)
                fn = self._exec.get_or_compile(("propose_k", t_b, s_b, p_b, k_steps), lambda: _make_spmd_draft_propose_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs["decode"], t_b=t_b, s_b=s_b, p_b=p_b, k_steps=k_steps, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV])))
                rep_s = spmd_mesh.make_sharding(mesh, ())
                tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
                sh_in = spmd_mesh.put_to_target(jax, seed_hiddens, rep_s) if (type(seed_hiddens).__module__.startswith(("jax", "jaxlib")) and seed_hiddens.sharding != rep_s) else seed_hiddens
                ph_d = self._prep_paired_device(sh_in, n_seq, t_b, tok_s, rep_s, phase="decode", uses_cp=False, p_sz=p_sz)
                tok_d = jax.device_put(_pack_tok_meta(seed_host, base_kv_lens, eff_step, t_b, uses_cp=False, cp_size=p_sz, cp_zigzag=False), tok_s)
                assert self._layer_exec is not None
                if seed_tokens_dev is not None:
                    st_in = spmd_mesh.put_to_target(jax, seed_tokens_dev, rep_s) if seed_tokens_dev.sharding != rep_s else seed_tokens_dev
                    st_rows = int(st_in.shape[0])
                    inj_key = ("inject_seed_toks", t_b, st_rows, str(st_in.dtype))
                    if not self._guard_armed or inj_key in self._layer_exec.compiled_keys():

                        def _inj(tm: Any, st: Any, n_i: Any) -> Any:
                            st_a = st.astype(jnp.int32)
                            st_pad = jnp.pad(st_a, (0, max(0, int(t_b) - st_rows)))[: int(t_b)]
                            msk = jnp.arange(int(t_b), dtype=jnp.int32) < n_i
                            return tm.at[:, 0].set(jnp.where(msk, st_pad, tm[:, 0]))

                        tok_d = self._layer_exec.run_stage(inj_key, lambda: _inj, (tok_d, st_in, jax.device_put(np.int32(n_seq), rep_s)), out_shardings=tok_s)
                    else:
                        st_host = [int(v) for v in np.asarray(jax.device_get(st_in)).reshape(-1).tolist()[:n_seq]]
                        tok_d = jax.device_put(_pack_tok_meta(st_host, base_kv_lens, eff_step, t_b, uses_cp=False, cp_size=p_sz, cp_zigzag=False), tok_s)
                ids_o, hid_o, nmn, nmr, nip = fn(jax.device_put(pack_step_meta(t_b, s_b, p_b, eff_step, seed_host, base_kv_lens), rep_s), tok_d, ph_d, self._dw_by_phase["decode"], mn, mr, ip)
                pools = self._runner.kv_pools
                pools.replace_mla(self.mtp_layer, nmn, nmr)
                pools.replace_indexer(self.mtp_layer, nip)
                logits_o = self._layer_exec.run_stage(("draft_logits", t_b, k_steps), lambda: (lambda h, hw: jnp.matmul(h.astype(jnp.float32), hw.astype(jnp.float32).T)), (hid_o, self._head_w("decode"))) if return_logits else None
                return ids_o, hid_o, logits_o
        finally:
            if guard is not None:
                self._last_guard_report = guard.report

    def warmup(self, *, phases: Optional[Sequence[str]] = None, k_steps_list: Optional[Sequence[int]] = None) -> List[Any]:
        import numpy as np

        if not self._built:
            self.build()
        self._guard_armed = False
        if k_steps_list is None:
            cfg = self._runner.config
            raw_k = cfg.get("mtp_gen_num_per_cycle") or cfg.get("gen_num_per_cycle") or cfg.get("mtp_steps") or cfg.get("num_draft_tokens")
            max_k = max(4, int(raw_k)) if raw_k is not None else 4
            k_steps_list = tuple(range(1, max_k + 1))
        jax, _, jnp = sbind.require_worker_jax()
        phases_t: Tuple[str, ...] = (
            tuple(phases) if phases is not None else ((self.plan.pd_role,) if self.plan.pd_role in ("prefill", "decode") else ("prefill", "decode"))
        )
        pad_pg = max(0, int(self._runner.num_blocks[TAG_MLA_KV]) - 1)
        warmed: List[Any] = []
        self._warmed_in_rows.clear()
        self._warmed_perm_keys.clear()
        assert self._layer_exec is not None
        try:
            for phase in phases_t:
                self._ensure_phase_weights(phase)
                mesh = self._meshes.for_phase(phase)
                p_ax = spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP
                p_sz = int(mesh.shape[p_ax])
                rep_s = spmd_mesh.make_sharding(mesh, ())
                tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
                uses_cp = phase == "prefill" and p_sz > 1
                if phase == "decode" and self.plan.uses_dp and self.plan.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED:
                    self._warm_dp_mig(mesh)
                t_cands = list(self.plan.decode_buckets) + ([int(b) for b in self.plan.prefill_token_buckets] if phase == "decode" else [])
                if phase == "prefill":
                    t_cands = list(self.plan.prefill_token_buckets)
                s_cands = list(self.plan.decode_buckets) if phase == "decode" else [self.plan.max_prefill_seqs]
                seen_tb = set()
                for t_b in t_cands:
                    if int(t_b) in seen_tb:
                        continue
                    seen_tb.add(int(t_b))
                    self._warmed_in_rows.add(int(t_b))
                    perm_ix_tb = jax.device_put(np.zeros((int(t_b),), np.int32), rep_s)
                    for dt_j in (jnp.float32, jnp.bfloat16):
                        dt_s = str(jnp.dtype(dt_j))
                        ph_rep_tb = jax.device_put(np.zeros((int(t_b), int(self.geometry.hidden)), dt_j), rep_s)
                        self._prep_paired_device(ph_rep_tb, int(t_b), int(t_b), tok_s, rep_s, phase=phase, uses_cp=uses_cp, p_sz=p_sz)
                        if (phase, int(t_b), dt_s) not in self._warmed_perm_keys:
                            self._layer_exec.run_stage(("commit_perm_in", phase, int(t_b), dt_s), lambda: (lambda a, idx: a[idx]), (ph_rep_tb, perm_ix_tb), out_shardings=rep_s)
                            self._warmed_perm_keys.add((phase, int(t_b), dt_s))
                    ph_d = jax.device_put(np.zeros((int(t_b), int(self.geometry.hidden)), np.float32), tok_s)
                    for s_b_i in s_cands:
                        s_b = int(s_b_i)
                        self._warmed_in_rows.add(s_b)
                        if phase == "decode" and int(t_b) < s_b:
                            continue
                        p_b = self.plan.max_pages_per_seq
                        step = DsaStepMeta(np.ones((s_b,), np.int32), np.ones((s_b,), np.int32), np.arange(s_b + 1, dtype=np.int32), np.full((s_b,), pad_pg, np.int32), s_b, min(s_b, int(t_b)), 1, (s_b if phase == "decode" else 0, s_b, s_b), np.ones((s_b,), np.int32), self._runner.page_size)
                        mn, mr, ip, eff_step, _, _, _ = self._prepare_draft_pools(phase, step, s_b)
                        fn = self._exec.get_or_compile((phase, int(t_b), s_b, p_b), lambda _ph=phase, _tb=int(t_b), _sb=s_b, _pb=p_b, _m=mesh: _make_spmd_draft_step_fn(geom=self.geometry, plan=self.plan, mesh=_m, dw_pspec=self._dw_pspecs[_ph], phase=_ph, t_b=_tb, s_b=_sb, p_b=_pb, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV])))
                        tok_d = jax.device_put(_pack_tok_meta([0] * step.total_tokens, [0] * step.total_tokens, eff_step, int(t_b), uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag), tok_s)
                        h_out, nmn, nmr, nip = fn(jax.device_put(pack_step_meta(int(t_b), s_b, p_b, eff_step, [0] * step.total_tokens, [0] * step.total_tokens), rep_s), tok_d, ph_d, self._dw_by_phase[phase], mn, mr, ip)
                        self._runner.kv_pools.replace_mla(self.mtp_layer, nmn, nmr)
                        self._runner.kv_pools.replace_indexer(self.mtp_layer, nip)
                        if (phase, int(t_b), str(h_out.dtype)) not in self._warmed_perm_keys:
                            self._layer_exec.run_stage(("commit_perm_in", phase, int(t_b), str(h_out.dtype)), lambda: (lambda a, idx: a[idx]), (h_out, perm_ix_tb), out_shardings=rep_s)
                            self._warmed_perm_keys.add((phase, int(t_b), str(h_out.dtype)))
                        self._layer_exec.run_stage(("commit_last", phase, int(h_out.shape[0]), s_b), lambda: (lambda h, ix: h[jnp.where(ix >= 0, ix, 0)]), (h_out, jax.device_put(np.full((s_b,), -1, np.int32), rep_s)), out_shardings=rep_s)
                        inv_0 = jax.device_put(np.zeros((s_b,), np.int32), rep_s)
                        ids_sb = None
                        for dt_j in (jnp.float32, jnp.bfloat16):
                            dt_s = str(jnp.dtype(dt_j))
                            h_sb = jax.device_put(np.zeros((s_b, int(self.geometry.hidden)), dt_j), rep_s)
                            ids_sb = sampling.compiled_greedy_sample_chunked(h_sb, self._head_w(phase))
                            self._layer_exec.run_stage(("commit_unperm_last", phase, s_b, dt_s), lambda: (lambda a, idx: a[idx]), (h_sb, inv_0), out_shardings=rep_s)
                            if (phase, s_b, dt_s) not in self._warmed_perm_keys:
                                self._layer_exec.run_stage(("commit_perm_in", phase, s_b, dt_s), lambda: (lambda a, idx: a[idx]), (h_sb, inv_0), out_shardings=rep_s)
                                self._warmed_perm_keys.add((phase, s_b, dt_s))
                        self._layer_exec.run_stage(("commit_unperm_ids", phase, s_b), lambda: (lambda a, idx: a[idx]), (ids_sb, inv_0), out_shardings=rep_s)
                        warmed.append((phase, int(t_b), s_b, p_b))
                if phase == "prefill":
                    for db in self.plan.decode_buckets:
                        db_i = int(db)
                        self._warmed_in_rows.add(db_i)
                        perm_ix_db = jax.device_put(np.zeros((db_i,), np.int32), rep_s)
                        for dt_j in (jnp.float32, jnp.bfloat16):
                            dt_s = str(jnp.dtype(dt_j))
                            ph_rep_db = jax.device_put(np.zeros((db_i, int(self.geometry.hidden)), dt_j), rep_s)
                            if (phase, db_i, dt_s) not in self._warmed_perm_keys:
                                self._layer_exec.run_stage(("commit_perm_in", phase, db_i, dt_s), lambda: (lambda a, idx: a[idx]), (ph_rep_db, perm_ix_db), out_shardings=rep_s)
                                self._warmed_perm_keys.add((phase, db_i, dt_s))
                            for t_bp in self.plan.prefill_token_buckets:
                                self._prep_paired_device(ph_rep_db, min(db_i, int(t_bp)), int(t_bp), tok_s, rep_s, phase=phase, uses_cp=uses_cp, p_sz=p_sz)
                if phase == "decode":
                    mp = int(self.plan.max_prefill_seqs)
                    self._warmed_in_rows.add(mp)
                    for db in self.plan.decode_buckets:
                        t_b = s_b = int(db)
                        st_d = jax.device_put(np.zeros((s_b,), np.int32), rep_s)
                        h_seed = jax.device_put(np.zeros((s_b, int(self.geometry.hidden)), np.float32), rep_s)
                        for ks in k_steps_list:
                            ids_w, _, _ = self.propose_steps([0] * s_b, [0] * s_b, h_seed, [[pad_pg]] * s_b, int(ks), return_logits=True, seed_tokens_dev=st_d)
                            warmed.append(("propose_k", t_b, s_b, self.plan.max_pages_per_seq, int(ks)))
                            assert self._layer_exec is not None
                            for fd_w in ((st_d,) if mp == s_b else (st_d, jax.device_put(np.zeros((mp,), np.int32), rep_s))):
                                fs_w = int(fd_w.shape[0])
                                self._layer_exec.run_stage(("cat_seed_ids", fs_w, int(ids_w.shape[0]), int(ks), str(ids_w.dtype)), lambda _s=int(ks), _tb=int(ids_w.shape[0]), _fs=fs_w: (lambda fd, it: jnp.concatenate([jnp.pad(fd.astype(it.dtype), (0, max(0, _tb - _fs)))[:_tb, None], it[:, :_s]], axis=1)), (fd_w, ids_w), out_shardings=ids_w.sharding)
                        self._layer_exec.run_stage(("cat_seed_only", s_b), lambda: (lambda fd: fd[:, None].astype(jnp.int32)), (st_d,), out_shardings=rep_s)
                        if mp != s_b and "prefill" in phases_t:
                            for dt_j in (jnp.float32, jnp.bfloat16):
                                h_mp = jax.device_put(np.zeros((mp, int(self.geometry.hidden)), dt_j), rep_s)
                                self._prep_paired_device(h_mp, min(mp, t_b), t_b, tok_s, rep_s, phase="decode", uses_cp=False, p_sz=p_sz)
                            tm_0 = jax.device_put(np.zeros((t_b, 4), np.int32), tok_s)
                            st_mp = jax.device_put(np.zeros((mp,), np.int32), rep_s)

                            def _inj_mp(tm: Any, st: Any, n_i: Any, _tb: int = t_b, _sr: int = mp) -> Any:
                                st_pad = jnp.pad(st.astype(jnp.int32), (0, max(0, _tb - _sr)))[:_tb]
                                return tm.at[:, 0].set(jnp.where(jnp.arange(_tb, dtype=jnp.int32) < n_i, st_pad, tm[:, 0]))

                            self._layer_exec.run_stage(("inject_seed_toks", t_b, mp, "int32"), lambda: _inj_mp, (tm_0, st_mp, jax.device_put(np.int32(0), rep_s)), out_shardings=tok_s)
                    if p_sz > 1:
                        hid_dim = int(self.geometry.hidden)
                        for t_bp in self.plan.prefill_token_buckets:
                            tb_p = int(t_bp)
                            dst_p = jax.device_put(np.full((tb_p,), tb_p, np.int32), rep_s)
                            ix_g = jax.device_put(np.zeros((tb_p,), np.int32), rep_s)
                            src_cands = sorted(r for r in self._warmed_in_rows if r <= tb_p)
                            for dt_j in (jnp.float32, jnp.bfloat16):
                                dt_s = str(jnp.dtype(dt_j))
                                h_tok = jax.device_put(np.zeros((tb_p, hid_dim), dt_j), tok_s)
                                self._layer_exec.run_stage(
                                    ("draft_dp_gather_h", tb_p, dt_s),
                                    lambda: (lambda a, ix: a[ix]),
                                    (h_tok, ix_g),
                                    out_shardings=tok_s,
                                )
                                for src_r in src_cands:
                                    h_src = jax.device_put(np.zeros((src_r, hid_dim), dt_j), rep_s)
                                    self._layer_exec.run_stage(
                                        ("draft_dp_scatter_h", src_r, tb_p, dt_s),
                                        lambda _tb=tb_p, _ir=src_r, _hid=hid_dim: (
                                            lambda a, ix: jnp.zeros((_tb, _hid), jnp.float32).at[ix[:_ir]].set(jnp.asarray(a, jnp.float32)[:_ir], mode="drop")
                                        ),
                                        (h_src, dst_p),
                                        out_shardings=tok_s,
                                    )
        finally:
            self._logical_to_phys_dp.clear()
            self._dp_used.clear()
            self._runner.kv_pools.zero_blocks([pad_pg])
        self._guard_armed = bool(self.plan.assert_no_runtime_compile)
        return warmed

    def state(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "mtp_layer": self.mtp_layer,
            "built": self._built,
            "compiled_keys": [list(k) for k in sorted(self._jitted.keys(), key=str)],
            "compile_guard": {
                "armed": bool(self._guard_armed),
                "assert_no_runtime_compile": bool(self.plan.assert_no_runtime_compile),
                "last_detail": self._last_guard_report.detail if self._last_guard_report is not None else None,
            },
            **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {}),
        }


class Glm53MtpProposer:
    def __init__(self, runner: Any, draft_ctrl: Glm53MtpDraftJitController) -> None:
        self._runner, self.draft_ctrl, self.hidden, self.skip_topk, self.pool = runner, draft_ctrl, int(runner.geometry.hidden), False, None

    def _validate_paired(self, paired: Any, expected_rows: int) -> Any:
        import numpy as np

        flat = mtp.flatten_paired_hiddens(paired)
        arr = flat if type(flat).__module__.startswith(("jax", "jaxlib")) else np.asarray(flat, dtype=np.float32)
        if len(arr.shape) != 2 or int(arr.shape[-1]) != self.hidden:
            raise ValueError(f"paired_hiddens must be 2-D [rows, {self.hidden}], got shape {tuple(arr.shape)}")
        if int(arr.shape[0]) != int(expected_rows):
            raise ValueError(f"paired_hiddens rows {int(arr.shape[0])} != expected {int(expected_rows)}")
        return arr

    def greedy_sample_device(self, hiddens: Any, *, phase: str = "decode") -> Any:
        return sampling.compiled_greedy_sample_chunked(hiddens, self.draft_ctrl._head_w(phase))

    def greedy_sample(self, hiddens: Any, *, phase: str = "decode") -> List[int]:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        return [int(t) for t in np.asarray(jax.device_get(self.greedy_sample_device(hiddens, phase=phase))).reshape(-1).tolist()]

    def _greedy(self, h_dev: Any, phase: str) -> List[int]:
        return self.greedy_sample(h_dev, phase=phase)

    def propose(self, tokens: Sequence[int], kv_state: mtp.DraftKVState, num_tokens: int, return_logits: bool = False) -> mtp.MtpProposalResult:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        n_seq, k_steps = len(tokens), max(1, int(num_tokens))
        check_draft_write_span(kv_state.block_tables, kv_state.draft_kv_lens, k_steps, self._runner.page_size)
        base_kv, seed_h = [int(l) for l in kv_state.draft_kv_lens], self._validate_paired(kv_state.seed_hiddens, n_seq)
        ids_o, hid_o, log_o = self.draft_ctrl.propose_steps([int(t) for t in tokens], base_kv, seed_h, kv_state.block_tables, k_steps, return_logits=return_logits)
        ids_h, hid_h = jax.device_get((ids_o, hid_o))
        ids_rows = np.asarray(ids_h, np.int32)[:n_seq, :k_steps].tolist()
        hid_np = np.asarray(hid_h, np.float32)[:n_seq, :k_steps, :]
        hidden_steps = [hid_np[:, k, :] for k in range(k_steps)]
        logits_steps = [np.asarray(jax.device_get(log_o), np.float32)[:n_seq, k, :] for k in range(k_steps)] if (return_logits and log_o is not None) else None
        return mtp.MtpProposalResult(ids_rows, hidden_steps, [l + k_steps for l in base_kv], logits_steps)

    def _commit_device(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> Tuple[Any, Any, Any, Optional[List[int]], List[int], List[int]]:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        n_seq, lens = len(accepted_tokens), [len(s) for s in accepted_tokens]
        ph = self._validate_paired(paired_hiddens, sum(lens))
        flat_toks, positions, cu, new_kv = [], [], [0], []
        for i, seq in enumerate(accepted_tokens):
            base = int(draft_kv_lens[i])
            flat_toks.extend(int(t) for t in seq)
            positions.extend(base + j for j in range(len(seq)))
            cu.append(cu[-1] + len(seq))
            new_kv.append(base + len(seq))
        pd_role = self.draft_ctrl.plan.pd_role
        order = batch_meta.decode_first_order(lens)
        mode = pd_role if pd_role in ("prefill", "decode") else ("decode" if all(l == 1 for l in lens) else "prefill")
        mesh_c = self.draft_ctrl._meshes.for_phase(mode)
        rep_c = spmd_mesh.make_sharding(mesh_c, ())
        if order is not None:
            r_h_i = [r for idx in order for r in range(cu[idx], cu[idx + 1])]
            if type(ph).__module__.startswith(("jax", "jaxlib")):
                t_in = int(ph.shape[0])
                p_key = (mode, t_in, str(ph.dtype))
                if not self.draft_ctrl._guard_armed or p_key in self.draft_ctrl._warmed_perm_keys:
                    ph_rep = spmd_mesh.put_to_target(jax, ph, rep_c) if ph.sharding != rep_c else ph
                    ix_pad = np.zeros((t_in,), np.int32)
                    ix_pad[: len(r_h_i)] = np.asarray(r_h_i, np.int32)
                    r_h = self.draft_ctrl._layer_exec.run_stage(("commit_perm_in", mode, t_in, str(ph.dtype)), lambda: (lambda a, idx: a[idx]), (ph_rep, jax.device_put(ix_pad, rep_c)), out_shardings=rep_c)
                else:
                    r_h = np.asarray(jax.device_get(ph))[r_h_i]
            else:
                r_h = ph[r_h_i]
            r_toks, r_pos, r_bt, r_kv, r_cu = [flat_toks[r] for r in r_h_i], [positions[r] for r in r_h_i], [block_tables[i] for i in order], [new_kv[i] for i in order], [0]
            for idx in order:
                r_cu.append(r_cu[-1] + cu[idx + 1] - cu[idx])
        else:
            r_toks, r_pos, r_h, r_bt, r_kv, r_cu = flat_toks, positions, ph, block_tables, new_kv, cu
        h_dev = self.draft_ctrl.forward_step(r_toks, r_pos, r_h, build_step_meta({"cu_seqlens": r_cu, "kv_lens": r_kv, "block_tables": r_bt}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size), mode=mode, keep_bucketed=True)
        s_b_ph = self.draft_ctrl.plan.bucket_decode_shape(n_seq, 1)[1] if mode == "decode" else self.draft_ctrl.plan.max_prefill_seqs
        ord_pad = np.full((s_b_ph,), -1, np.int32)
        ord_pad[:n_seq] = np.asarray([r_cu[i + 1] - 1 for i in range(n_seq)], np.int32)
        last_ord = self.draft_ctrl._layer_exec.run_stage(("commit_last", mode, int(h_dev.shape[0]), s_b_ph), lambda: (lambda h, ix: h[jnp.where(ix >= 0, ix, 0)]), (h_dev, jax.device_put(ord_pad, rep_c)), out_shardings=rep_c)
        first_ord_dev = self.greedy_sample_device(last_ord, phase=mode)
        if order is not None:
            inv = [0] * s_b_ph
            for p_i, idx in enumerate(order):
                inv[idx] = p_i
            inv_d = jax.device_put(np.asarray(inv, np.int32), rep_c)
            last_dev = self.draft_ctrl._layer_exec.run_stage(("commit_unperm_last", mode, s_b_ph, str(last_ord.dtype)), lambda: (lambda a, idx: a[idx]), (last_ord, inv_d), out_shardings=rep_c)
            first_dev = self.draft_ctrl._layer_exec.run_stage(("commit_unperm_ids", mode, s_b_ph), lambda: (lambda a, idx: a[idx]), (first_ord_dev, inv_d), out_shardings=rep_c)
        else:
            last_dev, first_dev = last_ord, first_ord_dev
        return h_dev, first_dev, last_dev, order, cu, lens

    def commit(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> mtp.MtpCommitResult:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        guard = self.draft_ctrl._guard_ctx(jax, "glm53_mtp.commit")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                h_dev, first_dev, _last_dev, order, cu, _lens = self._commit_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens)
                h_ord_raw, first_raw = jax.device_get((h_dev, first_dev))
        finally:
            if guard is not None:
                self.draft_ctrl._last_guard_report = guard.report
        n_seq, tot_acc = len(accepted_tokens), cu[-1]
        h_ord = np.asarray(h_ord_raw, np.float32)[:tot_acc]
        first = [int(v) for v in np.asarray(first_raw).reshape(-1).tolist()[:n_seq]]
        if order is not None:
            h_orig, pos_c = np.empty_like(h_ord), 0
            for idx in order:
                s0, s1 = cu[idx], cu[idx + 1]
                h_orig[s0:s1] = h_ord[pos_c : pos_c + (s1 - s0)]
                pos_c += s1 - s0
        else:
            h_orig = h_ord
        last_h = h_orig[[cu[i + 1] - 1 for i in range(n_seq)]]
        return mtp.MtpCommitResult(h_orig, first, last_h)

    def commit_and_propose_device(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int) -> Tuple[mtp.MtpRoundResult, Any, Optional[List[int]], List[int]]:
        """Execute fused commit(N)+propose(N+1) 100% on device with ZERO host syncs."""
        jax, _, jnp = sbind.require_worker_jax()
        n_seq, n_req = len(accepted_tokens), max(1, int(num_tokens))
        steps = max(0, n_req - 1)
        kv_after_commit = [int(draft_kv_lens[i]) + len(accepted_tokens[i]) for i in range(n_seq)]
        if steps > 0:
            check_draft_write_span(block_tables, kv_after_commit, steps, self._runner.page_size)
        guard = self.draft_ctrl._guard_ctx(jax, "glm53_mtp.commit_and_propose")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                h_dev, first_dev, last_dev, order, cu, lens = self._commit_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens)
                assert self.draft_ctrl._layer_exec is not None
                rep_d = spmd_mesh.make_sharding(self.draft_ctrl._meshes.for_phase("decode"), ())
                fd_d = spmd_mesh.put_to_target(jax, first_dev, rep_d) if first_dev.sharding != rep_d else first_dev
                if steps > 0:
                    ids_tail, hid_o, _ = self.draft_ctrl.propose_steps([], kv_after_commit, last_dev, block_tables, steps, seed_tokens_dev=first_dev)
                    fs_w, tb_w = int(fd_d.shape[0]), int(ids_tail.shape[0])
                    ids_o = self.draft_ctrl._layer_exec.run_stage(
                        ("cat_seed_ids", fs_w, tb_w, steps, str(ids_tail.dtype)),
                        lambda _s=steps, _tb=tb_w, _fs=fs_w: (lambda fd, it: jnp.concatenate([jnp.pad(fd.astype(it.dtype), (0, max(0, _tb - _fs)))[:_tb, None], it[:, :_s]], axis=1)),
                        (fd_d, ids_tail),
                        out_shardings=ids_tail.sharding,
                    )
                else:
                    hid_o = None
                    ids_o = self.draft_ctrl._layer_exec.run_stage(("cat_seed_only", int(fd_d.shape[0])), lambda: (lambda fd: fd[:, None].astype(jnp.int32)), (fd_d,), out_shardings=rep_d)
        finally:
            if guard is not None:
                self.draft_ctrl._last_guard_report = guard.report
        res = mtp.MtpRoundResult(h_dev, [], last_dev, ids_o, hid_o, [l + steps for l in kv_after_commit], draft_ids_device=ids_o, hidden_lens=lens)
        return res, first_dev, order, cu

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mtp.MtpRoundResult:
        res_dev, first_dev, order, cu = self.commit_and_propose_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, num_tokens)
        if defer_ids:
            return res_dev
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        n_seq, n_req, tot_acc = len(accepted_tokens), max(1, int(num_tokens)), cu[-1]
        steps = max(0, n_req - 1)
        to_get = (res_dev.hiddens, first_dev, res_dev.draft_ids_device, res_dev.step_hiddens) if res_dev.step_hiddens is not None else (res_dev.hiddens, first_dev, res_dev.draft_ids_device)
        got = jax.device_get(to_get)
        h_raw, first_raw, ids_raw = got[0], got[1], got[2]
        hid_raw = got[3] if len(got) > 3 else None
        h_ord = np.asarray(h_raw, np.float32)[:tot_acc]
        if order is not None:
            h_orig, pos_c = np.empty_like(h_ord), 0
            for idx in order:
                s0, s1 = cu[idx], cu[idx + 1]
                h_orig[s0:s1] = h_ord[pos_c : pos_c + (s1 - s0)]
                pos_c += s1 - s0
        else:
            h_orig = h_ord
        last_h = h_orig[[cu[i + 1] - 1 for i in range(n_seq)]]
        ids_rows = np.asarray(ids_raw, np.int32)[:n_seq, :n_req].tolist()
        step_h = [np.asarray(hid_raw, np.float32)[:n_seq, :steps, :][:, k, :] for k in range(steps)] if (hid_raw is not None and steps > 0) else []
        first_list = [int(v) for v in np.asarray(first_raw).reshape(-1).tolist()[:n_seq]]
        return mtp.MtpRoundResult(h_orig, first_list, last_h, ids_rows, step_h, list(res_dev.kv_lens_after), hidden_lens=res_dev.hidden_lens)


def wire_mtp_draft_jit(runner: Any) -> Optional[Glm53MtpProposer]:
    if not runner.mtp_enabled or not runner.is_last_stage or runner.layer_plan.mtp_layer is None:
        return None
    dcfg = mtp_draft_jit_config(runner.config, mtp_enabled=runner.mtp_enabled, jax_trunk_attached=(runner._jax_trunk is not None))
    if dcfg is None:
        return None
    plan = runner._jax_trunk.plan if runner._jax_trunk is not None else resolve_glm53_spmd_plan(runner.config, runner.geometry, visible_devices=1)
    ctrl = Glm53MtpDraftJitController(runner, plan, k_scale=dcfg.k_scale, parity=dcfg.parity)
    ctrl.build()
    runner._mtp_draft_jit, runner._mtp_proposer = ctrl, Glm53MtpProposer(runner, ctrl)
    return runner._mtp_proposer
