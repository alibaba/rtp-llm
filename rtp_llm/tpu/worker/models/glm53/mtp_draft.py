# -*- coding: utf-8 -*-
"""GLM-5.3 compiled SPMD MTP speculative draft controller and proposer."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import norms, sampling
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, layer_compile, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    DsaStepMeta,
    Glm53Geometry,
    Glm53SpmdPlan,
    K_SCALE_CONFIG_KEY,
    MtpDraftJitError,
    PAGE_SIZE,
    PARITY_CONFIG_KEY,
    TAG_MLA_KV,
    TOPK,
    _phase_axes,
    build_jw_pspecs,
    build_pool_pspecs,
    build_step_meta,
    pack_step_meta,
    resolve_glm53_spmd_plan,
)
from .exec_spmd import (
    _dp_migrate_step,
    _init_spmd_ctx,
    _pack_tok_meta,
    _unpack_step_meta,
    eval_ep_moe,
    rebind_array,
    run_layer_core,
)
from .weights import build_draft_jax_weights


def draft_page_pin(kv_len: int, num_new: int, page_size: int = PAGE_SIZE) -> int:
    return max(1, (int(kv_len) + int(num_new) + int(page_size) - 1) // int(page_size))


def check_draft_write_span(block_tables: Sequence[Sequence[int]], kv_lens: Sequence[int], num_new: int, page_size: int = PAGE_SIZE) -> None:
    for i, (bt, kl) in enumerate(zip(block_tables, kv_lens)):
        if len(bt) < (need := draft_page_pin(kl, num_new, page_size)):
            raise MtpDraftJitError(f"draft seq {i}: block_table len {len(bt)} < required pages {need}")


def _make_spmd_draft_step_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Dict[str, Any], phase: str, t_b: int, s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int) -> Any:
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, phase)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, phase)
    tok_sp = P(p_ax, None) if p_sz > 1 else P()

    def _body(meta_flat: Any, tok_meta: Any, paired_h: Any, dw: Any, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        u = _unpack_step_meta(meta_flat, t_b, s_b, p_b)
        x = norms.pin_bf16(mtp.mtp_fuse_hidden_embed(dw["embed"][jnp.clip(tok_meta[:, 0], 0, geom.vocab - 1)], paired_h, dw["enorm"], dw["hnorm"], dw["eh_proj"], eps=geom.rms_norm_eps, embed_first=True), parity and not use_tpu).astype(jnp.bfloat16 if use_tpu else jnp.float32)
        lw = dw["layer"]
        x, nmn, nmr, nip, _ = run_layer_core(x, lw, lw, mn, mr, ip, jnp.full((int(x.shape[0]), TOPK), -1, jnp.int32), has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=tok_meta[:, 1], tok_seq=tok_meta[:, 2], tok_valid=(tok_meta[:, 3] != 0), seq_lens=u["seq_lens"], q_lens=u["q_lens"], cu_q_lens=u["cu_q_lens"], page_indices=u["page_indices"], dist=u["distribution"], s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=(not is_pf), tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=(p_ax if p_sz > 1 else None), p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method)
        return norms.rms_norm(x, dw["head_norm"], geom.rms_norm_eps, pin=parity), nmn, nmr, nip

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, mn_sp, mr_sp, idx_sp))
    need_unzig = is_pf and p_sz > 1 and plan.cp_zigzag
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(lambda *args: ((lambda o: (mla_dsa.unzigzag_cp(o[0], p_sz), o[1], o[2], o[3]))(smap(*args)) if need_unzig else smap(*args)))


def _make_spmd_draft_propose_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Dict[str, Any], t_b: int, s_b: int, p_b: int, k_steps: int, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, "decode")
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, "decode")
    tok_sp = P(p_ax, None) if p_sz > 1 else P()
    hid_sp = P(p_ax, None, None) if p_sz > 1 else P()

    def _body(meta_base: Any, tok_base: Any, seed_h: Any, dw: Any, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        u, lw, s_loc = _unpack_step_meta(meta_base, t_b, s_b, p_b), dw["layer"], int(tok_base.shape[0])
        base_sl, ql, cql, pi, dist = u["seq_lens"], u["q_lens"], u["cu_q_lens"], u["page_indices"], u["distribution"]
        base_pos, t_seq, t_val = tok_base[:, 1], tok_base[:, 2], (tok_base[:, 3] != 0)
        init_t, init_h = tok_base[:, 0], seed_h.astype(jnp.bfloat16 if use_tpu else jnp.float32)
        ids_buf = jnp.zeros((s_loc, k_steps), jnp.int32)
        hid_buf = jnp.zeros((s_loc, k_steps, geom.hidden), jnp.float32)
        init_tk = jnp.full((s_loc, TOPK), -1, jnp.int32)

        def _step(si: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
            cur_t, cur_h, mn_c, mr_c, ip_c, id_b, hd_b = carry
            kvl_s = base_sl + si + jnp.int32(1)
            pos_s = base_pos + si
            x = norms.pin_bf16(mtp.mtp_fuse_hidden_embed(dw["embed"][jnp.clip(cur_t, 0, geom.vocab - 1)], cur_h, dw["enorm"], dw["hnorm"], dw["eh_proj"], eps=geom.rms_norm_eps, embed_first=True), parity and not use_tpu).astype(jnp.bfloat16 if use_tpu else jnp.float32)
            x, mn_n, mr_n, ip_n, _ = run_layer_core(x, lw, lw, mn_c, mr_c, ip_c, init_tk, has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=pos_s, tok_seq=t_seq, tok_valid=t_val, seq_lens=kvl_s, q_lens=ql, cu_q_lens=cql, page_indices=pi, dist=dist, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=True, tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=(p_ax if p_sz > 1 else None), p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method)
            h_s = norms.rms_norm(x, dw["head_norm"], geom.rms_norm_eps, pin=parity)
            nxt_t = sampling.greedy_sample_chunked_jax(h_s, dw["head_w"])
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
        self._meshes: Dict[str, Any] = {}
        self._dw_by_phase: Dict[str, Dict[str, Any]] = {}
        self._dw_pspecs: Dict[str, Dict[str, Any]] = {}
        self._jitted: Dict[Any, Any] = {}
        self._logical_to_phys_dp: Dict[int, int] = {}
        self._mig_cache: Dict[Any, Any] = {}

    @property
    def layer_exec(self) -> Optional[layer_compile.CompiledLayerExecutor]:
        return self._layer_exec

    def build(self) -> None:
        if self._built:
            return
        jax, _, _ = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        self._use_tpu, self._dsa, self._exec, self._meshes = _init_spmd_ctx(self._runner, self.plan)
        self._jitted = self._exec._step_fns
        self._layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, label="glm53_mtp_draft")
        raw_dw = build_draft_jax_weights(self._runner.weights, use_tpu=self._use_tpu)
        for phase in ("prefill", "decode"):
            mesh = self._meshes[phase]
            _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(self.plan, mesh, phase)
            ps = build_jw_pspecs(raw_dw, tp_axis=tp_ax, ep_axis=ep_ax)
            self._dw_pspecs[phase] = ps
            self._dw_by_phase[phase] = jax.tree_util.tree_map(lambda a, s: None if a is None else jax.device_put(a, NamedSharding(mesh, s)), raw_dw, ps, is_leaf=lambda x: x is None)
        self._built = True

    def invalidate_dp_blocks(self, block_ids: Sequence[int]) -> None:
        for b in block_ids:
            self._logical_to_phys_dp.pop(int(b), None)

    def _head_w(self, phase: str) -> Any:
        return self._dw_by_phase[phase]["head_w"]

    def _prepare_draft_pools(self, phase: str, step: DsaStepMeta, s_b: int) -> Tuple[Any, Any, Any, DsaStepMeta, Any, str, int]:
        jax, _, jnp = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        mesh = self._meshes[phase]
        p_ax = spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP
        p_sz = int(mesh.shape[p_ax])
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        pools = self._runner.kv_pools
        mn, mr = pools.mla_pair(self.mtp_layer)
        mn, mr, ip, eff_step = rebind_array(mn, mesh, mn_sp), rebind_array(mr, mesh, mr_sp), rebind_array(pools.indexer_row(self.mtp_layer), mesh, idx_sp), step
        if phase == "decode" and self.plan.uses_dp and self.plan.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED:
            eff_step, copies, _ = _dp_migrate_step(step, s_b, self.plan, int(self._runner.num_blocks[TAG_MLA_KV]), self._logical_to_phys_dp)
            if copies:
                s_i, d_i = jnp.asarray([a for a, _ in copies], jnp.int32), jnp.asarray([b for _, b in copies], jnp.int32)

                def _cp(arr: Any, sp_: Any, tag: str) -> Any:
                    sh = NamedSharding(mesh, sp_)
                    fn = self._mig_cache.get((tag, sh)) or self._mig_cache.setdefault((tag, sh), aot_compile.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, s, d: a.at[d].set(a[s])))
                    return fn(arr, s_i, d_i)

                mn, mr, ip = _cp(mn, mn_sp, "mn"), _cp(mr, mr_sp, "mr"), _cp(ip, idx_sp, "idx")
        return mn, mr, ip, eff_step, mesh, p_ax, p_sz

    def _prep_paired_device(self, paired_h: Any, total: int, t_b: int, tok_s: Any, *, uses_cp: bool, p_sz: int) -> Any:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if type(paired_h).__module__.startswith(("jax", "jaxlib")):
            assert self._layer_exec is not None
            hid, pad_n = int(self.geometry.hidden), max(0, int(t_b) - int(total))

            def _build_pad() -> Callable[..., Any]:
                def _pf(a: Any) -> Any:
                    sub = jnp.asarray(a, jnp.float32)[: int(total)]
                    padded = jnp.pad(sub, ((0, pad_n), (0, 0))) if pad_n > 0 else sub
                    if uses_cp and self.plan.cp_zigzag and p_sz > 1:
                        chunk_n = int(t_b) // (2 * int(p_sz))
                        chunks = padded.reshape(2 * int(p_sz), chunk_n, hid)
                        perm = jnp.asarray([v for r in range(int(p_sz)) for v in (r, 2 * int(p_sz) - 1 - r)], jnp.int32)
                        return chunks[perm].reshape(int(t_b), hid)
                    return padded

                return _pf

            return self._layer_exec.run_stage(("draft_pad_h", int(total), int(t_b), bool(uses_cp and self.plan.cp_zigzag)), _build_pad, (paired_h,), out_shardings=tok_s)
        ph_arr = np.zeros((t_b, self.geometry.hidden), np.float32)
        ph_arr[:total] = np.asarray(paired_h, np.float32)[:total]
        if uses_cp and self.plan.cp_zigzag:
            ph_arr = spmd_mesh.cp_shard_sequence(ph_arr, p_sz, seq_axis=0, zigzag=True)
        return jax.device_put(ph_arr, tok_s)

    def forward_step(self, token_ids: Sequence[int], positions: Sequence[int], paired_h: Any, step: DsaStepMeta, *, mode: str = "decode") -> Any:
        jax, _, _ = sbind.require_worker_jax()
        if not self._built:
            self.build()
        phase, total, n_seq = ("decode" if str(mode).lower() == "decode" else "prefill"), int(step.total_tokens), int(step.num_seqs)
        t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step.pages_per_seq)) if phase == "decode" else self.plan.bucket_prefill_shape(total, n_seq, int(step.pages_per_seq))
        mn, mr, ip, eff_step, mesh, p_ax, p_sz = self._prepare_draft_pools(phase, step, s_b)
        fn = self._exec.get_or_compile((phase, t_b, s_b, p_b), lambda: _make_spmd_draft_step_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs[phase], phase=phase, t_b=t_b, s_b=s_b, p_b=p_b, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV])))
        uses_cp = phase == "prefill" and p_sz > 1
        rep_s = spmd_mesh.make_sharding(mesh, ())
        tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
        ph_d = self._prep_paired_device(paired_h, total, t_b, tok_s, uses_cp=uses_cp, p_sz=p_sz)
        h_out, nmn, nmr, nip = fn(jax.device_put(pack_step_meta(t_b, s_b, p_b, eff_step, token_ids, positions), rep_s), jax.device_put(_pack_tok_meta(token_ids, positions, eff_step, t_b, uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag), tok_s), ph_d, self._dw_by_phase[phase], mn, mr, ip)
        pools = self._runner.kv_pools
        pools.replace_mla(self.mtp_layer, nmn, nmr)
        pools.replace_indexer(self.mtp_layer, nip)
        assert self._layer_exec is not None
        return self._layer_exec.run_stage(("draft_slice", t_b, total), lambda _t=total: (lambda a: a[:_t]), (h_out,)) if total < t_b else h_out

    def propose_steps(self, seed_tokens: Sequence[int], base_kv_lens: Sequence[int], seed_hiddens: Any, block_tables: Sequence[Sequence[int]], num_steps: int, *, return_logits: bool = False, seed_tokens_dev: Any = None) -> Tuple[Any, Any, Optional[Any]]:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built:
            self.build()
        n_seq = int(seed_tokens_dev.shape[0]) if seed_tokens_dev is not None else len(seed_tokens)
        k_steps = max(1, int(num_steps))
        seed_host = [0] * n_seq if seed_tokens_dev is not None else [int(t) for t in seed_tokens]
        step_base = build_step_meta({"cu_seqlens": list(range(n_seq + 1)), "kv_lens": [int(l) + 1 for l in base_kv_lens], "block_tables": block_tables}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size)
        step_zero = DsaStepMeta(np.asarray(base_kv_lens, np.int32), step_base.q_lens, step_base.cu_q_lens, step_base.page_indices, n_seq, n_seq, step_base.pages_per_seq, step_base.distribution, np.asarray(base_kv_lens, np.int32), step_base.page_size)
        t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step_zero.pages_per_seq))
        mn, mr, ip, eff_step, mesh, p_ax, p_sz = self._prepare_draft_pools("decode", step_zero, s_b)
        fn = self._exec.get_or_compile(("propose_k", t_b, s_b, p_b, k_steps), lambda: _make_spmd_draft_propose_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs["decode"], t_b=t_b, s_b=s_b, p_b=p_b, k_steps=k_steps, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV])))
        rep_s = spmd_mesh.make_sharding(mesh, ())
        tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
        ph_d = self._prep_paired_device(seed_hiddens, n_seq, t_b, tok_s, uses_cp=False, p_sz=p_sz)
        tok_d = jax.device_put(_pack_tok_meta(seed_host, base_kv_lens, eff_step, t_b, uses_cp=False, cp_size=p_sz, cp_zigzag=False), tok_s)
        assert self._layer_exec is not None
        if seed_tokens_dev is not None:
            tok_d = self._layer_exec.run_stage(("inject_seed_toks", t_b, n_seq), lambda _n=n_seq: (lambda tm, st: tm.at[:_n, 0].set(st.astype(jnp.int32)[:_n])), (tok_d, seed_tokens_dev), out_shardings=tok_s)
        ids_o, hid_o, nmn, nmr, nip = fn(jax.device_put(pack_step_meta(t_b, s_b, p_b, eff_step, seed_host, base_kv_lens), rep_s), tok_d, ph_d, self._dw_by_phase["decode"], mn, mr, ip)
        pools = self._runner.kv_pools
        pools.replace_mla(self.mtp_layer, nmn, nmr)
        pools.replace_indexer(self.mtp_layer, nip)
        logits_o = self._layer_exec.run_stage(("draft_logits", t_b, k_steps), lambda: (lambda h, hw: jnp.matmul(h.astype(jnp.float32), hw.astype(jnp.float32).T)), (hid_o, self._head_w("decode"))) if return_logits else None
        return ids_o, hid_o, logits_o

    def state(self) -> Dict[str, Any]:
        return {"enabled": True, "mtp_layer": self.mtp_layer, "built": self._built, "compiled_keys": [list(k) for k in sorted(self._jitted.keys(), key=str)], **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {})}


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

        n_seq, lens = len(accepted_tokens), [len(s) for s in accepted_tokens]
        ph = self._validate_paired(paired_hiddens, sum(lens))
        flat_toks, positions, cu, new_kv = [], [], [0], []
        for i, seq in enumerate(accepted_tokens):
            base = int(draft_kv_lens[i])
            flat_toks.extend(int(t) for t in seq)
            positions.extend(base + j for j in range(len(seq)))
            cu.append(cu[-1] + len(seq))
            new_kv.append(base + len(seq))
        order, mode = batch_meta.decode_first_order(lens), ("decode" if all(l == 1 for l in lens) else "prefill")
        if order is not None:
            r_h_i = [r for idx in order for r in range(cu[idx], cu[idx + 1])]
            r_h = self.draft_ctrl._layer_exec.run_stage(("commit_perm_in", len(r_h_i)), lambda: (lambda a, idx: a[idx]), (ph, np.asarray(r_h_i, np.int32))) if type(ph).__module__.startswith(("jax", "jaxlib")) else ph[r_h_i]
            r_toks, r_pos, r_bt, r_kv, r_cu = [flat_toks[r] for r in r_h_i], [positions[r] for r in r_h_i], [block_tables[i] for i in order], [new_kv[i] for i in order], [0]
            for idx in order:
                r_cu.append(r_cu[-1] + cu[idx + 1] - cu[idx])
        else:
            r_toks, r_pos, r_h, r_bt, r_kv, r_cu = flat_toks, positions, ph, block_tables, new_kv, cu
        h_dev = self.draft_ctrl.forward_step(r_toks, r_pos, r_h, build_step_meta({"cu_seqlens": r_cu, "kv_lens": r_kv, "block_tables": r_bt}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size), mode=mode)
        ord_last = np.asarray([r_cu[i + 1] - 1 for i in range(n_seq)], np.int32)
        last_ord = self.draft_ctrl._layer_exec.run_stage(("commit_last", int(h_dev.shape[0]), n_seq), lambda: (lambda h, idx: h[idx]), (h_dev, ord_last))
        first_ord_dev = self.greedy_sample_device(last_ord, phase=mode)
        if order is not None:
            inv = [0] * n_seq
            for p_i, idx in enumerate(order):
                inv[idx] = p_i
            inv_np = np.asarray(inv, np.int32)
            last_dev = self.draft_ctrl._layer_exec.run_stage(("commit_unperm_last", n_seq), lambda: (lambda a, idx: a[idx]), (last_ord, inv_np))
            first_dev = self.draft_ctrl._layer_exec.run_stage(("commit_unperm_ids", n_seq), lambda: (lambda a, idx: a[idx]), (first_ord_dev, inv_np))
        else:
            last_dev, first_dev = last_ord, first_ord_dev
        return h_dev, first_dev, last_dev, order, cu, lens

    def commit(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int]) -> mtp.MtpCommitResult:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        h_dev, first_dev, _last_dev, order, cu, _lens = self._commit_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens)
        h_ord_raw, first_raw = jax.device_get((h_dev, first_dev))
        h_ord, first = np.asarray(h_ord_raw, np.float32), [int(v) for v in np.asarray(first_raw).reshape(-1).tolist()]
        if order is not None:
            h_orig, pos_c = np.empty_like(h_ord), 0
            for idx in order:
                s0, s1 = cu[idx], cu[idx + 1]
                h_orig[s0:s1] = h_ord[pos_c : pos_c + (s1 - s0)]
                pos_c += s1 - s0
        else:
            h_orig = h_ord
        last_h = h_orig[[cu[i + 1] - 1 for i in range(len(accepted_tokens))]]
        return mtp.MtpCommitResult(h_orig, first, last_h)

    def commit_and_propose_device(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int) -> Tuple[mtp.MtpRoundResult, Any, Optional[List[int]], List[int]]:
        """Execute fused commit(N)+propose(N+1) 100% on device with ZERO host syncs."""
        n_seq, k_steps = len(accepted_tokens), max(1, int(num_tokens))
        kv_after_commit = [int(draft_kv_lens[i]) + len(accepted_tokens[i]) for i in range(n_seq)]
        check_draft_write_span(block_tables, kv_after_commit, k_steps, self._runner.page_size)
        h_dev, first_dev, last_dev, order, cu, lens = self._commit_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens)
        ids_o, hid_o, _ = self.draft_ctrl.propose_steps([], kv_after_commit, last_dev, block_tables, k_steps, seed_tokens_dev=first_dev)
        ids_dev = self.draft_ctrl._layer_exec.run_stage(("propose_slice_ids", int(ids_o.shape[0]), n_seq, k_steps), lambda _n=n_seq, _k=k_steps: (lambda a: a[:_n, :_k]), (ids_o,))
        hid_dev = self.draft_ctrl._layer_exec.run_stage(("propose_slice_hid", int(hid_o.shape[0]), n_seq, k_steps), lambda _n=n_seq, _k=k_steps: (lambda a: a[:_n, :_k, :]), (hid_o,))
        res = mtp.MtpRoundResult(h_dev, [], last_dev, ids_dev, hid_dev, [l + k_steps for l in kv_after_commit], draft_ids_device=ids_dev, hidden_lens=lens)
        return res, first_dev, order, cu

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mtp.MtpRoundResult:
        res_dev, first_dev, order, cu = self.commit_and_propose_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, num_tokens)
        if defer_ids:
            return res_dev
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        h_raw, first_raw, ids_raw, hid_raw = jax.device_get((res_dev.hiddens, first_dev, res_dev.draft_ids_device, res_dev.step_hiddens))
        h_ord = np.asarray(h_raw, np.float32)
        if order is not None:
            h_orig, pos_c = np.empty_like(h_ord), 0
            for idx in order:
                s0, s1 = cu[idx], cu[idx + 1]
                h_orig[s0:s1] = h_ord[pos_c : pos_c + (s1 - s0)]
                pos_c += s1 - s0
        else:
            h_orig = h_ord
        last_h = h_orig[[cu[i + 1] - 1 for i in range(len(accepted_tokens))]]
        ids_rows = np.asarray(ids_raw, np.int32).tolist()
        hid_np = np.asarray(hid_raw, np.float32)
        return mtp.MtpRoundResult(h_orig, [int(v) for v in np.asarray(first_raw).reshape(-1).tolist()], last_h, ids_rows, [hid_np[:, k, :] for k in range(int(hid_np.shape[1]))], list(res_dev.kv_lens_after), hidden_lens=res_dev.hidden_lens)


def wire_mtp_draft_jit(runner: Any) -> Optional[Glm53MtpProposer]:
    if not runner.mtp_enabled or not runner.is_last_stage or runner.layer_plan.mtp_layer is None:
        return None
    plan = runner._jax_trunk.plan if runner._jax_trunk is not None else resolve_glm53_spmd_plan(runner.config, runner.geometry, visible_devices=1)
    ctrl = Glm53MtpDraftJitController(runner, plan, k_scale=float(runner.config.get(K_SCALE_CONFIG_KEY, 1.0)), parity=bool(runner.config.get(PARITY_CONFIG_KEY, True)))
    ctrl.build()
    runner._mtp_draft_jit, runner._mtp_proposer = ctrl, Glm53MtpProposer(runner, ctrl)
    return runner._mtp_proposer
