# -*- coding: utf-8 -*-
"""GLM-5.3 compiled SPMD MTP speculative draft controller and proposer."""
from __future__ import annotations

import contextlib
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms, sampling
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import aot_compile, batch_meta, layer_compile, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    DsaStepMeta, Glm53Geometry, Glm53SpmdPlan, MtpDraftJitError, PAGE_SIZE, TAG_INDEXER_KV, TAG_MLA_KV, TOPK,
    VERIFY_TOKEN_BUCKETS, _phase_axes, build_jw_pspecs, build_pool_pspecs, build_step_meta,
    mtp_draft_jit_config, pack_step_meta, resolve_glm53_spmd_plan, resolve_mtp_verify_width, step_meta_layout,
)
from .exec_spmd import (
    _gather_ix_fn, _init_spmd_ctx, _pack_tok_meta, _reorder_step_and_slots, _slotted_step_for_pack,
    _unpack_step_meta, eval_ep_moe, pack_dp_verify_batch, rebind_array, resolve_dp_step_stateless, run_layer_core,
)
from .types import Glm53DraftJaxWeights, Glm53PhaseMeshes
from .weights import build_draft_jax_weights
from . import weights_stream


def draft_page_pin(kv_len: int, num_new: int, page_size: int = PAGE_SIZE) -> int:
    return max(1, (int(kv_len) + int(num_new) + int(page_size) - 1) // int(page_size))


def _put_h(jax_mod: Any, arr: Any, sh: Any) -> Any:
    import numpy as np
    return spmd_mesh.put_host_array_to_global_sharding(jax_mod, arr, np.shape(arr), sh)


def check_draft_write_span(block_tables: Sequence[Sequence[int]], kv_lens: Sequence[int], num_new: int, page_size: int = PAGE_SIZE) -> None:
    for i, (bt, kl) in enumerate(zip(block_tables, kv_lens)):
        if len(bt) < (need := draft_page_pin(kl, num_new, page_size)):
            raise MtpDraftJitError(f"draft seq {i}: block_table len {len(bt)} < required pages {need}")


def _draft_commit_layer(
    jnp: Any, *, geom: Glm53Geometry, plan: Glm53SpmdPlan, dsa: Any, dw: Glm53DraftJaxWeights,
    tok_meta: Any, paired_h: Any, u: Any, mn: Any, mr: Any, ip: Any,
    s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, is_decode: bool,
    tp_ax: Optional[str], tp_sz: int, ep_ax: Any, ep_sz: int, p_ax: Optional[str], p_sz: int, kv_ax: Any, ppr: int,
) -> Tuple[Any, Any, Any, Any]:
    x = norms.pin_bf16(mtp.mtp_fuse_hidden_embed(dw.embed[jnp.clip(tok_meta[:, 0], 0, geom.vocab - 1)], paired_h, dw.enorm, dw.hnorm, dw.eh_proj, eps=geom.rms_norm_eps, embed_first=True), parity and not use_tpu).astype(jnp.bfloat16 if use_tpu else jnp.float32)
    lw = dw.layer
    x, nmn, nmr, nip, _ = run_layer_core(x, lw, lw.indexer, mn, mr, ip, jnp.full((int(x.shape[0]), TOPK), -1, jnp.int32), has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=tok_meta[:, 1], tok_seq=tok_meta[:, 2], tok_valid=(tok_meta[:, 3] != 0), seq_lens=u.seq_lens, q_lens=u.q_lens, cu_q_lens=u.cu_q_lens, page_indices=u.page_indices, dist=u.distribution, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=is_decode, tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=p_ax, p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method)
    return norms.rms_norm(x, dw.head_norm, geom.rms_norm_eps, pin=parity), nmn, nmr, nip


def _make_spmd_draft_step_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Glm53DraftJaxWeights, phase: str, t_b: int, s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int, wrap_jit: bool = True) -> Any:
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, phase)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, phase)
    tok_sp = P(p_ax, None) if p_sz > 1 else P()

    def _body(meta_flat: Any, tok_meta: Any, paired_h: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        return _draft_commit_layer(jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tok_meta=tok_meta, paired_h=paired_h, u=_unpack_step_meta(meta_flat, t_b, s_b, p_b), mn=mn, mr=mr, ip=ip, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=(not is_pf), tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz, p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, kv_ax=kv_ax, ppr=ppr)

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, mn_sp, mr_sp, idx_sp))
    need_unzig = is_pf and p_sz > 1 and plan.cp_zigzag
    raw = (lambda *args: (lambda o: (mla_dsa.unzigzag_cp(o[0], p_sz), o[1], o[2], o[3]))(smap(*args))) if need_unzig else smap
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(raw) if wrap_jit else raw


def _head_w_pspec(head_w: Any, *, ep_ax: Any, ep_sz: int) -> Any:
    from jax.sharding import PartitionSpec as P

    if type(head_w) is tuple and ep_ax is not None and int(ep_sz) > 1 and int(head_w[0].shape[0]) % int(ep_sz) == 0:
        return (P(ep_ax, None), P(ep_ax,))
    return (P(), P()) if type(head_w) is tuple else P()


def _draft_pspecs(dw: Glm53DraftJaxWeights, *, tp_ax: Optional[str], ep_ax: Any, ep_sz: int) -> Glm53DraftJaxWeights:
    ps = build_jw_pspecs(dw, tp_axis=tp_ax, ep_axis=ep_ax)
    return Glm53DraftJaxWeights(layer=ps.layer, enorm=ps.enorm, hnorm=ps.hnorm, eh_proj=ps.eh_proj, head_norm=ps.head_norm, embed=ps.embed, head_w=_head_w_pspec(dw.head_w, ep_ax=ep_ax, ep_sz=ep_sz))


def _hw_shard_info(hw_pspec: Any, mesh: Any) -> Tuple[Any, int, Tuple[Tuple[str, int], ...]]:
    if type(hw_pspec) is not tuple or not hw_pspec or not hw_pspec[0] or hw_pspec[0][0] is None: return None, 1, ()
    ax = hw_pspec[0][0]
    dims = tuple((a, int(mesh.shape[a])) for a in (ax if type(ax) is tuple else (ax,)))
    sz = 1
    for _, d in dims: sz *= d
    return ax, sz, dims


def _head_logits_jax(h: Any, head_w: Any) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    if type(head_w) is tuple:
        return linear.fp8_decode_linear_w8a16(h, head_w[0], head_w[1], w_is_nk=True, out_dtype=jnp.float32)
    return jnp.matmul(h.astype(jnp.float32), head_w.astype(jnp.float32).T)


def _greedy_sample_head_jax(
    h: Any, head_w: Any, *, chunk_rows: int = 4096,
    p_ax: Optional[str] = None, p_sz: int = 1, hw_ax: Any = None, hw_sz: int = 1, hw_dims: Tuple[Tuple[str, int], ...] = (),
) -> Any:
    if type(head_w) is not tuple:
        return sampling.greedy_sample_chunked_jax(h, head_w, chunk_rows=chunk_rows)
    _, lax, jnp = sbind.require_worker_jax()
    wq, ws = head_w
    vocab_loc, hidden = int(wq.shape[0]), int(wq.shape[1])
    x_in = jnp.asarray(h, jnp.bfloat16).reshape(-1, hidden)
    n_loc = int(x_in.shape[0])
    gather_p = bool(hw_sz > 1 and p_ax is not None and p_sz > 1)
    x_2d = lax.all_gather(x_in, axis_name=p_ax, tiled=True) if gather_p else x_in
    n_rows, ws_f32 = int(x_2d.shape[0]), jnp.asarray(ws, jnp.float32).reshape(-1)
    if (tpu_lg := linear.quantized_linear_tpu(x_2d, wq, ws_f32)) is not None:
        lg_f = tpu_lg.astype(jnp.float32)
        bi = jnp.argmax(lg_f, axis=-1).astype(jnp.int32)
        bv = jnp.take_along_axis(lg_f, bi[:, None], axis=-1)[:, 0]
    else:
        step = min(int(chunk_rows), vocab_loc)
        n_chunks = (vocab_loc + step - 1) // step
        if n_chunks == 1:
            lg_f = linear.fp8_decode_linear_w8a16(x_2d, wq, ws_f32, w_is_nk=True, out_dtype=jnp.float32)
            bi = jnp.argmax(lg_f, axis=-1).astype(jnp.int32)
            bv = jnp.take_along_axis(lg_f, bi[:, None], axis=-1)[:, 0]
        else:
            def _body(ci: Any, st: Tuple[Any, Any]) -> Tuple[Any, Any]:
                b_v, b_i = st
                raw_r0 = ci * jnp.int32(step)
                r0 = jnp.minimum(raw_r0, jnp.int32(vocab_loc - step))
                lg = jnp.where(((r0 + jnp.arange(step, dtype=jnp.int32)) >= raw_r0)[None, :], linear.fp8_decode_linear_w8a16(x_2d, lax.dynamic_slice(wq, (r0, 0), (step, hidden)), lax.dynamic_slice(ws_f32, (r0,), (step,)), w_is_nk=True, out_dtype=jnp.float32), jnp.float32(-jnp.inf))
                ci_loc = jnp.argmax(lg, axis=-1).astype(jnp.int32)
                cv = jnp.take_along_axis(lg, ci_loc[:, None], axis=-1)[:, 0]
                return jnp.where(cv > b_v, cv, b_v), jnp.where(cv > b_v, ci_loc + r0, b_i)

            bv, bi = lax.fori_loop(0, n_chunks, _body, (jnp.full((n_rows,), -jnp.inf, jnp.float32), jnp.zeros((n_rows,), jnp.int32)))
    if hw_sz <= 1:
        return bi
    sidx = jnp.int32(0)
    for ax_n, ax_d in hw_dims:
        sidx = sidx * jnp.int32(ax_d) + lax.axis_index(ax_n)
    g_vals, g_idxs = lax.all_gather(bv, axis_name=hw_ax), lax.all_gather(bi + sidx * jnp.int32(vocab_loc), axis_name=hw_ax)
    g_best = jnp.take_along_axis(g_idxs, jnp.argmax(g_vals, axis=0)[None, :], axis=0)[0]
    return lax.dynamic_slice_in_dim(g_best, lax.axis_index(p_ax) * n_loc, n_loc, axis=0) if gather_p else g_best


def _make_greedy_head_fn(mesh: Any, hw_pspec: Any) -> Callable[..., Any]:
    jax, (hw_ax, hw_sz, hw_dims) = sbind.require_worker_jax()[0], _hw_shard_info(hw_pspec, mesh)
    from jax.sharding import PartitionSpec as P
    if hw_sz <= 1: return lambda h, w: _greedy_sample_head_jax(h, w)
    return spmd_mesh.shard_map_compat(jax, lambda h, w: _greedy_sample_head_jax(h, w, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims), mesh=mesh, in_specs=(P(), hw_pspec), out_specs=P())


def _make_draft_logits_fn(mesh: Any, hid_sp: Any, hw_pspec: Any) -> Callable[..., Any]:
    (jax, lax, jnp), (hw_ax, hw_sz, _) = sbind.require_worker_jax(), _hw_shard_info(hw_pspec, mesh)
    if hw_sz <= 1:
        return lambda h, hw: _head_logits_jax(h, hw)
    return spmd_mesh.shard_map_compat(jax, lambda h, hw: jnp.transpose(lax.all_gather(_head_logits_jax(h, hw), axis_name=hw_ax), (1, 2, 0, 3)).reshape(int(h.shape[0]), int(h.shape[1]), -1), mesh=mesh, in_specs=(hid_sp, hw_pspec), out_specs=hid_sp)


def _build_pad_h_fn(t_b: int, hid: int, do_unzig_cp: bool, p_sz: int, *, gather: bool = False) -> Callable[..., Any]:
    _, _, jnp = sbind.require_worker_jax()

    def _pf(a: Any, tot_i: Any, ix: Any = None) -> Any:
        a_f = jnp.asarray(a, jnp.float32)
        sub = a_f[jnp.clip(ix, 0, max(0, int(a_f.shape[0]) - 1))] if gather else (jnp.pad(a_f, ((0, int(t_b) - int(a_f.shape[0])), (0, 0))) if int(a_f.shape[0]) < int(t_b) else a_f[: int(t_b)])
        padded = jnp.where((jnp.arange(int(t_b), dtype=jnp.int32) < tot_i)[:, None], sub, jnp.float32(0.0))
        if do_unzig_cp and p_sz > 1:
            perm = jnp.asarray([v for r in range(int(p_sz)) for v in (r, 2 * int(p_sz) - 1 - r)], jnp.int32)
            return padded.reshape(2 * int(p_sz), int(t_b) // (2 * int(p_sz)), hid)[perm].reshape(int(t_b), hid)
        return padded

    return (lambda a, ix, tot_i: _pf(a, tot_i, ix)) if gather else _pf


def _propose_loop(
    lax: Any, jnp: Any, *, geom: Glm53Geometry, plan: Glm53SpmdPlan, dsa: Any, dw: Glm53DraftJaxWeights,
    tp_ax: Optional[str], tp_sz: int, ep_ax: Any, ep_sz: int, p_ax: str, p_sz: int, kv_ax: Any, ppr: int,
    hw_ax: Any = None, hw_sz: int = 1, hw_dims: Tuple[Tuple[str, int], ...] = (),
    s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, k_steps: int,
    init_t: Any, init_h: Any, base_sl: Any, base_pos: Any, ql: Any, cql: Any, pi: Any, dist: Any,
    t_seq: Any, t_val: Any, mn: Any, mr: Any, ip: Any,
) -> Tuple[Any, Any, Any, Any, Any]:
    lw, s_loc = dw.layer, int(init_t.shape[0])
    ids_buf, hid_buf = jnp.zeros((s_loc, k_steps), jnp.int32), jnp.zeros((s_loc, k_steps, geom.hidden), jnp.float32)
    init_tk = jnp.full((s_loc, TOPK), -1, jnp.int32)
    p_a = p_ax if p_sz > 1 else None

    def _step(si: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        cur_t, cur_h, mn_c, mr_c, ip_c, id_b, hd_b = carry
        x = norms.pin_bf16(mtp.mtp_fuse_hidden_embed(dw.embed[jnp.clip(cur_t, 0, geom.vocab - 1)], cur_h, dw.enorm, dw.hnorm, dw.eh_proj, eps=geom.rms_norm_eps, embed_first=True), parity and not use_tpu).astype(jnp.bfloat16 if use_tpu else jnp.float32)
        x, mn_n, mr_n, ip_n, _ = run_layer_core(x, lw, lw.indexer, mn_c, mr_c, ip_c, init_tk, has_idx=True, is_moe=True, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=base_pos + si, tok_seq=t_seq, tok_valid=t_val, seq_lens=base_sl + si + jnp.int32(1), q_lens=ql, cu_q_lens=cql, page_indices=pi, dist=dist, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=True, tp_axis=tp_ax, tp_size=tp_sz, ep_axis=ep_ax, ep_size=ep_sz, p_axis=p_a, p_size=p_sz, kv_axis=kv_ax, ppr=ppr, cp_method=plan.cp_method)
        h_s = norms.rms_norm(x, dw.head_norm, geom.rms_norm_eps, pin=parity)
        nxt_t = _greedy_sample_head_jax(h_s, dw.head_w, p_ax=p_a, p_sz=p_sz, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims)
        return nxt_t, h_s.astype(init_h.dtype), mn_n, mr_n, ip_n, id_b.at[:, si].set(nxt_t), hd_b.at[:, si, :].set(h_s.astype(jnp.float32))

    _, _, mn_o, mr_o, ip_o, ids_o, hid_o = lax.fori_loop(0, k_steps, _step, (init_t, init_h, mn, mr, ip, ids_buf, hid_buf))
    return ids_o, hid_o, mn_o, mr_o, ip_o


def _make_spmd_draft_propose_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Glm53DraftJaxWeights, t_b: int, s_b: int, p_b: int, k_steps: int, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int, wrap_jit: bool = True) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, "decode")
    hw_ax, hw_sz, hw_dims = _hw_shard_info(dw_pspec.head_w, mesh)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, "decode")
    tok_sp, hid_sp = (P(p_ax, None) if p_sz > 1 else P()), (P(p_ax, None, None) if p_sz > 1 else P())

    def _body(meta_base: Any, tok_base: Any, seed_h: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        u = _unpack_step_meta(meta_base, t_b, s_b, p_b)
        return _propose_loop(lax, jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz, p_ax=p_ax, p_sz=p_sz, kv_ax=kv_ax, ppr=ppr, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, k_steps=k_steps, init_t=tok_base[:, 0], init_h=seed_h.astype(jnp.bfloat16 if use_tpu else jnp.float32), base_sl=u.seq_lens, base_pos=tok_base[:, 1], ql=u.q_lens, cql=u.cu_q_lens, pi=u.page_indices, dist=u.distribution, t_seq=tok_base[:, 2], t_val=(tok_base[:, 3] != 0), mn=mn, mr=mr, ip=ip)

    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=(tok_sp, hid_sp, mn_sp, mr_sp, idx_sp))
    return aot_compile.step_jit(jax, donate_argnums=(4, 5, 6))(smap) if wrap_jit else smap


def _make_spmd_round_fn(*, geom: Glm53Geometry, plan: Glm53SpmdPlan, mesh: Any, dw_pspec: Glm53DraftJaxWeights, t_b_c: int, s_b: int, p_b: int, n_req: int, ph_in_tok: bool, k_scale: float, parity: bool, use_tpu: bool, dsa: Any, total_pages: int, wrap_jit: bool = True) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    steps = max(0, int(n_req) - 1)
    _, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(plan, mesh, "decode")
    hw_ax, hw_sz, hw_dims = _hw_shard_info(dw_pspec.head_w, mesh)
    ppr = (int(total_pages) // p_sz) if kv_ax is not None else int(total_pages)
    mn_sp, mr_sp, idx_sp = build_pool_pspecs(plan, "decode")
    tok_sp, hid_sp = (P(p_ax, None) if p_sz > 1 else P()), (P(p_ax, None, None) if p_sz > 1 else P())
    ph_sp = tok_sp if (p_sz > 1 and ph_in_tok) else P()
    t_loc = int(t_b_c) // max(1, p_sz)
    mc_n, mp_n = step_meta_layout(t_b_c, s_b, p_b)["_total"][1], step_meta_layout(s_b, s_b, p_b)["_total"][1]

    def _body(round_pack: Any, tok_c: Any, ph_c: Any, ctrl_i: Any, dw: Glm53DraftJaxWeights, mn: Any, mr: Any, ip: Any) -> Tuple[Any, ...]:
        meta_c, meta_p = round_pack[:mc_n], round_pack[mc_n : mc_n + mp_n]
        in_perm, inv_perm = round_pack[mc_n + mp_n : mc_n + mp_n + t_b_c], round_pack[mc_n + mp_n + t_b_c :]
        ph_full = lax.all_gather(ph_c, p_ax, axis=0, tiled=True) if (p_sz > 1 and ph_in_tok) else ph_c
        perm_loc = lax.dynamic_slice_in_dim(in_perm, lax.axis_index(p_ax) * jnp.int32(t_loc), t_loc, axis=0) if p_sz > 1 else in_perm
        ph_raw = ph_full[jnp.clip(perm_loc, 0, max(0, int(ph_full.shape[0]) - 1))]
        ph_use = jnp.where((tok_c[:, 3] != 0)[:, None], ph_raw, jnp.zeros_like(ph_raw))
        h_c, mn1, mr1, ip1 = _draft_commit_layer(jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tok_meta=tok_c, paired_h=ph_use, u=_unpack_step_meta(meta_c, t_b_c, s_b, p_b), mn=mn, mr=mr, ip=ip, s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=True, tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz, p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, kv_ax=kv_ax, ppr=ppr)
        last_loc = h_c[jnp.clip(ctrl_i[:, 0], 0, int(h_c.shape[0]) - 1)]
        first_loc = _greedy_sample_head_jax(last_loc, dw.head_w, p_ax=(p_ax if p_sz > 1 else None), p_sz=p_sz, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims)
        if steps == 0:
            ids_raw, hid_raw, mn_o, mr_o, ip_o = first_loc[:, None].astype(jnp.int32), None, mn1, mr1, ip1
        else:
            up = _unpack_step_meta(meta_p, s_b, s_b, p_b)
            ids_tail, hid_raw, mn_o, mr_o, ip_o = _propose_loop(
                lax, jnp, geom=geom, plan=plan, dsa=dsa, dw=dw, tp_ax=tp_ax, tp_sz=tp_sz, ep_ax=ep_ax, ep_sz=ep_sz,
                p_ax=p_ax, p_sz=p_sz, kv_ax=kv_ax, ppr=ppr, hw_ax=hw_ax, hw_sz=hw_sz, hw_dims=hw_dims,
                s_b=s_b, p_b=p_b, k_scale=k_scale, parity=parity, use_tpu=use_tpu,
                k_steps=steps, init_t=first_loc, init_h=last_loc.astype(jnp.bfloat16 if use_tpu else jnp.float32),
                base_sl=up.seq_lens, base_pos=ctrl_i[:, 1], ql=up.q_lens, cql=up.cu_q_lens, pi=up.page_indices, dist=up.distribution,
                t_seq=ctrl_i[:, 2], t_val=(ctrl_i[:, 3] != 0), mn=mn1, mr=mr1, ip=ip1,
            )
            ids_raw = jnp.concatenate([first_loc[:, None].astype(jnp.int32), ids_tail], axis=1)
        if p_sz > 1:
            first_o = lax.all_gather(first_loc, p_ax, axis=0, tiled=True)[inv_perm]
            last_o = lax.all_gather(last_loc, p_ax, axis=0, tiled=True)[inv_perm]
            ids_o = lax.all_gather(ids_raw, p_ax, axis=0, tiled=True)[inv_perm]
        else:
            first_o, last_o, ids_o = first_loc[inv_perm], last_loc[inv_perm], ids_raw[inv_perm]
            if hid_raw is not None:
                hid_raw = hid_raw[inv_perm]
        return (h_c, first_o, last_o, ids_o, hid_raw, mn_o, mr_o, ip_o) if steps > 0 else (h_c, first_o, last_o, ids_o, mn_o, mr_o, ip_o)

    out_sp = (tok_sp, P(), P(), P(), hid_sp, mn_sp, mr_sp, idx_sp) if steps > 0 else (tok_sp, P(), P(), P(), mn_sp, mr_sp, idx_sp)
    smap = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P(), tok_sp, ph_sp, tok_sp, dw_pspec, mn_sp, mr_sp, idx_sp), out_specs=out_sp)
    return aot_compile.step_jit(jax, donate_argnums=(5, 6, 7))(smap) if wrap_jit else smap


def _np_paired(jax: Any, paired_h: Any, src_t: Any, rows: Any, is_dph: bool) -> Any:
    import numpy as np
    if type(src_t).__module__.startswith(("jax", "jaxlib")):
        arr = np.asarray(spmd_mesh.to_host_np(jax, src_t), np.float32)
        return arr[np.asarray(list(rows), np.int64)] if rows is not None else arr
    return np.asarray(mtp.flatten_paired_hiddens(paired_h) if is_dph else src_t, np.float32)


def _round_input_plan(in_r: int, t_b_c: int, s_b: int, p_sz: int, ph_dt: str, ph_in_tok: bool) -> Tuple[int, bool, Optional[Tuple[Any, ...]]]:
    if int(in_r) == int(t_b_c) and (not ph_in_tok or int(t_b_c) == int(s_b) or int(p_sz) <= 1):
        return int(in_r), bool(ph_in_tok), None
    return int(t_b_c), False, ("round_gather_h", int(in_r), int(t_b_c), bool(ph_in_tok), str(ph_dt))


def _extract_paired_dev(jax: Any, paired_h: Any, tok_s: Any, rep_s: Any, p_sz: int) -> Tuple[bool, Any, Any, bool, bool, Any]:
    is_dph = type(paired_h) is mtp.DevicePairedHiddens
    src_t, rows = (paired_h.tensor, paired_h.rows) if is_dph else (paired_h, None)
    if not type(src_t).__module__.startswith(("jax", "jaxlib")):
        return is_dph, src_t, rows, False, False, None
    src_sp = src_t.sharding.spec if "spec" in dir(src_t.sharding) else ()
    in_is_tok = bool(p_sz > 1 and tok_s.spec and src_sp and src_sp[0] is not None and len(src_sp) == len(tok_s.spec))
    in_sh = tok_s if in_is_tok else rep_s
    ph_in = spmd_mesh.zero_copy_mesh_alias(src_t, in_sh.mesh, tuple(in_sh.spec)) if src_t.sharding != in_sh else src_t
    return is_dph, src_t, rows, True, in_is_tok, ph_in


class Glm53MtpDraftJitController:
    def __init__(self, runner: Any, plan: Glm53SpmdPlan, *, k_scale: float = 1.0, parity: bool = True) -> None:
        self._runner, self.plan, self.geometry = runner, plan, runner.geometry
        self.mtp_layer, self.k_scale, self.parity = int(runner.layer_plan.mtp_layer), float(k_scale), bool(parity)
        self._built = self._use_tpu = False
        self._dsa = self._exec = self._layer_exec = None
        self._meshes = Glm53PhaseMeshes(prefill=None, decode=None)
        self._dw_by_phase, self._dw_pspecs, self._jitted = {}, {}, {}
        self._guard_armed, self._last_guard_report = False, None
        self._warmed_in_rows: Set[int] = set()
        self._warmed_perm_keys: Set[Tuple[str, int, str]] = set()

    @property
    def layer_exec(self) -> Optional[layer_compile.CompiledLayerExecutor]: return self._layer_exec

    def _ensure_phase_weights(self, phase: str) -> None:
        if phase in self._dw_by_phase: return
        if self.plan.pd_role in ("prefill", "decode") and phase != self.plan.pd_role: raise ValueError(f"pd_role={self.plan.pd_role!r} forbids phase {phase!r}")
        p0, jax = self.plan.primary_phase, sbind.require_worker_jax()[0]
        mesh, p0_dw, p0_ps = self._meshes.for_phase(phase), self._dw_by_phase[p0], self._dw_pspecs[p0]
        _, _, _, tp_ax, _, ep_ax, ep_sz, _ = _phase_axes(self.plan, mesh, phase)
        _, p0_hw_sz, _ = _hw_shard_info(p0_ps.head_w, self._meshes.for_phase(p0))
        al = lambda a, sp: None if a is None else spmd_mesh.zero_copy_mesh_alias(a, mesh, tuple(sp))
        dst_ps = _draft_pspecs(p0_dw, tp_ax=tp_ax, ep_ax=ep_ax, ep_sz=(ep_sz if p0_hw_sz == ep_sz else 1))
        if p0_hw_sz > 1 and ep_sz > 1 and p0_hw_sz != ep_sz:
            from jax.sharding import NamedSharding
            dst_ps = _draft_pspecs(p0_dw, tp_ax=tp_ax, ep_ax=ep_ax, ep_sz=ep_sz)
            hw_al = tuple(jax.device_put(a, NamedSharding(mesh, sp)) for a, sp in zip(p0_dw.head_w, dst_ps.head_w))
            rep_dw = jax.tree_util.tree_map(al, Glm53DraftJaxWeights(layer=p0_dw.layer, enorm=p0_dw.enorm, hnorm=p0_dw.hnorm, eh_proj=p0_dw.eh_proj, head_norm=p0_dw.head_norm, embed=p0_dw.embed, head_w=None), dst_ps, is_leaf=lambda x: x is None)
            self._dw_by_phase[phase] = Glm53DraftJaxWeights(layer=rep_dw.layer, enorm=rep_dw.enorm, hnorm=rep_dw.hnorm, eh_proj=rep_dw.eh_proj, head_norm=rep_dw.head_norm, embed=rep_dw.embed, head_w=hw_al)
        else:
            self._dw_by_phase[phase] = jax.tree_util.tree_map(al, p0_dw, dst_ps, is_leaf=lambda x: x is None)
        self._dw_pspecs[phase] = dst_ps

    def build(self) -> None:
        if self._built: return
        jax, _, jnp = sbind.require_worker_jax()
        from jax.sharding import NamedSharding
        self._use_tpu, self._dsa, self._exec, self._meshes = _init_spmd_ctx(self._runner, self.plan)
        self._jitted = self._exec._step_fns
        self._layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, compile_cache_mgr=self._exec.compile_cache, label="glm53_mtp_draft")
        p0, trunk = self.plan.primary_phase, self._runner._jax_trunk
        mesh0 = self._meshes.for_phase(p0)
        if trunk is not None and not trunk._built: trunk.build()
        trunk_jw = None if (trunk is None or p0 not in trunk._jw_by_phase) else trunk._jw_by_phase[p0]
        _, _, _, tp_ax, _, ep_ax, ep_sz, _ = _phase_axes(self.plan, mesh0, p0)
        if self._runner.weights is not None:
            raw_dw = build_draft_jax_weights(self._runner.weights, use_tpu=self._use_tpu)
            ps = _draft_pspecs(raw_dw, tp_ax=tp_ax, ep_ax=ep_ax, ep_sz=ep_sz)
            dw0 = jax.tree_util.tree_map(lambda a, s: None if a is None else jax.device_put(a, NamedSharding(mesh0, s)), raw_dw, ps, is_leaf=lambda x: x is None)
        else:
            p0, dw0, _ = weights_stream.stream_draft_weights(self._runner.config["model_path"], self.geometry, self._runner.layer_plan, self.plan, self._meshes, cfg_map=self._runner.config, use_tpu=self._use_tpu, trunk_embed=(None if trunk_jw is None else trunk_jw.embed), trunk_head=(None if trunk_jw is None else trunk_jw.lm_head))
            ps = _draft_pspecs(dw0, tp_ax=tp_ax, ep_ax=ep_ax, ep_sz=ep_sz)
        if self._use_tpu and dw0.head_w is not None and type(dw0.head_w) is not tuple and len(dw0.head_w.shape) == 2:
            hw_ps = _head_w_pspec((dw0.head_w, None), ep_ax=ep_ax, ep_sz=ep_sz)
            hw_q, hw_s = jax.jit(lambda w: linear.requant_2d_fp8(w if w.dtype == jnp.bfloat16 else w.astype(jnp.bfloat16)), out_shardings=(NamedSharding(mesh0, hw_ps[0]), NamedSharding(mesh0, hw_ps[1])))(dw0.head_w)
            dw0 = Glm53DraftJaxWeights(layer=dw0.layer, enorm=dw0.enorm, hnorm=dw0.hnorm, eh_proj=dw0.eh_proj, head_norm=dw0.head_norm, embed=dw0.embed, head_w=(hw_q, hw_s))
            ps = _draft_pspecs(dw0, tp_ax=tp_ax, ep_ax=ep_ax, ep_sz=ep_sz)
        self._dw_by_phase[p0], self._dw_pspecs[p0], self._built = dw0, ps, True

    def _head_w(self, phase: str) -> Any:
        self._ensure_phase_weights(phase)
        return self._dw_by_phase[phase].head_w

    @contextlib.contextmanager
    def _pool_lock(self) -> Any:
        lk = self._runner._kv_pool_lock if "_kv_pool_lock" in dir(self._runner) else None
        with pd_wire.get_layer_io_lock(TAG_MLA_KV, self.mtp_layer), pd_wire.get_layer_io_lock(TAG_INDEXER_KV, self.mtp_layer):
            with (contextlib.nullcontext() if lk is None else lk): yield

    def _store_pools(self, mn: Any, mr: Any, ip: Any) -> None:
        self._runner.kv_pools.replace_mla(self.mtp_layer, mn, mr)
        self._runner.kv_pools.replace_indexer(self.mtp_layer, ip)

    def _prepare_draft_pools(self, phase: str, step: DsaStepMeta, s_b: int, *, slot_indices: Optional[Sequence[int]] = None, allow_bump: bool = True, extra_bt: Optional[Sequence[Sequence[int]]] = None, rank_seq_lens: Optional[Sequence[int]] = None) -> Tuple[Any, Any, Any, DsaStepMeta, Any, str, int, List[int], List[int], int, Any]:
        mesh, p_ax = self._meshes.for_phase(phase), (spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP)
        p_sz = int(mesh.shape[p_ax])
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        pools = self._runner.kv_pools
        mn, mr = pools.mla_pair(self.mtp_layer)
        mn, mr, ip = rebind_array(mn, mesh, mn_sp), rebind_array(mr, mesh, mr_sp), rebind_array(pools.indexer_row(self.mtp_layer), mesh, idx_sp)
        eff_step, ord_slots, seq_order, eff_sb, eff_bt = resolve_dp_step_stateless(
            self.plan, phase, step, s_b, int(self._runner.num_blocks[TAG_MLA_KV]),
            decode_buckets=(self.plan.decode_buckets if (allow_bump and slot_indices is None) else None), slot_indices=slot_indices, extra_bt=extra_bt, rank_seq_lens=rank_seq_lens,
        )
        return mn, mr, ip, eff_step, mesh, p_ax, p_sz, ord_slots, seq_order, eff_sb, eff_bt

    def _prep_paired_device(self, paired_h: Any, total: int, t_b: int, tok_s: Any, rep_s: Any, *, phase: str, uses_cp: bool, p_sz: int) -> Any:
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        is_dph, src_t, rows, is_jx, in_is_tok, ph_in = _extract_paired_dev(jax, paired_h, tok_s, rep_s, p_sz)
        if is_jx:
            in_rows, hid, do_unzig = int(src_t.shape[0]), int(self.geometry.hidden), bool(uses_cp and self.plan.cp_zigzag)
            eff_rows = list(range(int(total))) if (is_dph and rows is None and in_is_tok) else rows
            if eff_rows is not None:
                pad_key = ("draft_gather_pad_h", phase, in_rows, int(t_b), in_is_tok, do_unzig, str(src_t.dtype))
                if self._layer_exec is not None and (not self._guard_armed or pad_key in self._layer_exec.compiled_keys()):
                    ix_pad = np.asarray((list(eff_rows[: int(total)]) + [0] * int(t_b))[: int(t_b)], np.int32)
                    return self._layer_exec.run_stage(pad_key, lambda _tb=t_b, _h=hid, _uz=do_unzig, _ps=p_sz: _build_pad_h_fn(_tb, _h, _uz, _ps, gather=True), (ph_in, _put_h(jax, ix_pad, rep_s), _put_h(jax, np.int32(total), rep_s)), out_shardings=tok_s)
            elif not in_is_tok:
                pad_key = ("draft_pad_h", phase, in_rows, int(t_b), do_unzig, str(src_t.dtype))
                if self._layer_exec is not None and (not self._guard_armed or pad_key in self._layer_exec.compiled_keys()):
                    return self._layer_exec.run_stage(pad_key, lambda _tb=t_b, _h=hid, _uz=do_unzig, _ps=p_sz: _build_pad_h_fn(_tb, _h, _uz, _ps), (ph_in, _put_h(jax, np.int32(total), rep_s)), out_shardings=tok_s)
        ph_arr = np.zeros((t_b, self.geometry.hidden), np.float32)
        ph_arr[:total] = _np_paired(jax, paired_h, src_t, rows, is_dph)[:total]
        if uses_cp and self.plan.cp_zigzag: ph_arr = spmd_mesh.cp_shard_sequence(ph_arr, p_sz, seq_axis=0, zigzag=True)
        return _put_h(jax, ph_arr, tok_s)

    def _guard_ctx(self, jax: Any, label: str) -> Any:
        return None if not self._guard_armed else ZeroRecompileGuard(jax, layer_exec=self._layer_exec, count_executables=lambda: len(self._jitted), strict=True, label=label)

    def _unslot_dp(self, jax: Any, s_b: int, n_seq: int, slot_of_orig: Sequence[int], rep_s: Any, *pairs: Tuple[Any, Tuple[Any, ...], Any]) -> List[Any]:
        import numpy as np
        sl_pad = np.zeros((s_b,), np.int32)
        sl_pad[:n_seq] = np.asarray(slot_of_orig, np.int32)
        sl_d = _put_h(jax, sl_pad, rep_s)
        return [arr if arr is None else self._layer_exec.run_stage(key, lambda: _gather_ix_fn, (arr, sl_d), out_shardings=out_sh) for arr, key, out_sh in pairs]

    def _pack_dp_inputs(self, jax: Any, jnp: Any, mesh: Any, eff_step: Any, token_ids: Sequence[int], positions: Sequence[int], paired_h: Any, *, t_b: int, s_b: int, n_seq: int, p_sz: int, p_ax: str, total: int, phase: str, uses_cp: bool, dst_idx: Optional[List[int]], tok_meta_np: Any) -> Tuple[Any, Any]:
        import numpy as np

        rep_s, tok_s = spmd_mesh.make_sharding(mesh, ()), spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
        if dst_idx is not None:
            assert tok_meta_np is not None
            is_dph, src_t, rows, is_jx, in_is_tok, ph_in = _extract_paired_dev(jax, paired_h, tok_s, rep_s, p_sz)
            if is_jx:
                in_r, hid, dt_s = int(src_t.shape[0]), int(self.geometry.hidden), str(src_t.dtype)
                eff_r = list(range(total)) if rows is None else [int(r) for r in rows]
                g_key = ("draft_gather_pad_h", phase, in_r, t_b, in_is_tok, False, dt_s)
                if dst_idx == list(range(total)) and self._layer_exec is not None and (not self._guard_armed or g_key in self._layer_exec.compiled_keys()):
                    ix_pad = np.asarray((eff_r[:total] + [0] * t_b)[:t_b], np.int32)
                    return self._layer_exec.run_stage(g_key, lambda _tb=t_b, _h=hid, _ps=p_sz: _build_pad_h_fn(_tb, _h, False, _ps, gather=True), (ph_in, _put_h(jax, ix_pad, rep_s), _put_h(jax, np.int32(total), rep_s)), out_shardings=tok_s), _put_h(jax, tok_meta_np, tok_s)
                pm_key = ("draft_dp_perm_scatter_h", in_r, t_b, dt_s, in_is_tok)
                if self._layer_exec is not None and (not self._guard_armed or pm_key in self._layer_exec.compiled_keys()):
                    src_pad = np.asarray((eff_r[:total] + [0] * t_b)[:t_b], np.int32)
                    dst_pad = np.asarray((list(dst_idx) + [t_b] * t_b)[:t_b], np.int32)
                    return self._layer_exec.run_stage(pm_key, lambda _tb=t_b, _hid=hid: (lambda a, six, dix: jnp.zeros((_tb, _hid), jnp.float32).at[dix].set(jnp.asarray(a, jnp.float32)[six], mode="drop")), (ph_in, _put_h(jax, src_pad, rep_s), _put_h(jax, dst_pad, rep_s)), out_shardings=tok_s), _put_h(jax, tok_meta_np, tok_s)
            ph_arr = np.zeros((t_b, self.geometry.hidden), np.float32)
            if dst_idx: ph_arr[np.asarray(dst_idx, np.int32)] = _np_paired(jax, paired_h, src_t, rows, is_dph)[:total]
            return _put_h(jax, ph_arr, tok_s), _put_h(jax, tok_meta_np, tok_s)
        ph_d = self._prep_paired_device(paired_h, total, t_b, tok_s, rep_s, phase=phase, uses_cp=uses_cp, p_sz=p_sz)
        tok_d = _put_h(jax, _pack_tok_meta(token_ids, positions, eff_step, t_b, uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag), tok_s)
        return ph_d, tok_d

    def forward_step(self, token_ids: Sequence[int], positions: Sequence[int], paired_h: Any, step: DsaStepMeta, *, mode: str = "decode", keep_bucketed: bool = False) -> Any:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built: self.build()
        phase, total, n_seq = ("decode" if str(mode).lower() == "decode" else "prefill"), int(step.total_tokens), int(step.num_seqs)
        guard = self._guard_ctx(jax, f"glm53_mtp.{phase}")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                self._ensure_phase_weights(phase)
                t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step.pages_per_seq)) if phase == "decode" else self.plan.bucket_prefill_shape(total, n_seq, int(step.pages_per_seq))
                with self._pool_lock():
                    mn, mr, ip, eff_step, mesh, p_ax, p_sz, ord_slots, seq_order, s_b, _ = self._prepare_draft_pools(phase, step, s_b)
                    if phase == "decode" and total <= s_b: t_b = max(t_b, s_b)
                    dst_idx, tok_meta_np = None, None
                    if phase == "decode":
                        if p_sz <= 1:
                            if total > t_b:
                                t_b = self.plan.decode_verify_token_bucket(total, allow_raise=True) or t_b
                        else:
                            t_v, tok_meta_np, dst_idx = pack_dp_verify_batch(eff_step, token_ids, positions, s_b, n_seq, p_sz, self.plan, slot_indices=ord_slots, seq_order=seq_order, orig_cu_q=step.cu_q_lens, allow_raise=True)
                            if t_v is not None: t_b = t_v
                    assert self._layer_exec is not None
                    dkey = ("draft_step", phase, t_b, s_b, p_b)
                    self._layer_exec.get_or_build(dkey, lambda: _make_spmd_draft_step_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs[phase], phase=phase, t_b=t_b, s_b=s_b, p_b=p_b, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV]), wrap_jit=False), donate_argnums=(4, 5, 6))
                    rep_s, tok_s = spmd_mesh.make_sharding(mesh, ()), spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
                    ph_d, tok_d = self._pack_dp_inputs(jax, jnp, mesh, eff_step, token_ids, positions, paired_h, t_b=t_b, s_b=s_b, n_seq=n_seq, p_sz=p_sz, p_ax=p_ax, total=total, phase=phase, uses_cp=(phase == "prefill" and p_sz > 1), dst_idx=dst_idx, tok_meta_np=tok_meta_np)
                    h_out, nmn, nmr, nip = self._layer_exec.call_executable(dkey, (_put_h(jax, pack_step_meta(t_b, s_b, p_b, _slotted_step_for_pack(eff_step, ord_slots, s_b), token_ids, positions), rep_s), tok_d, ph_d, self._dw_by_phase[phase], mn, mr, ip))
                    self._jitted[(phase, t_b, s_b, p_b)] = True
                    self._store_pools(nmn, nmr, nip)
                assert self._layer_exec is not None
                if dst_idx is not None:
                    h_out = self._layer_exec.run_stage(("draft_dp_gather_h", t_b, str(h_out.dtype)), lambda: _gather_ix_fn, (h_out, _put_h(jax, np.asarray((list(dst_idx) + [0] * t_b)[:t_b], np.int32), rep_s)), out_shardings=tok_s)
                if keep_bucketed or total >= int(h_out.shape[0]):
                    return h_out
                return _put_h(jax, np.asarray(spmd_mesh.to_host_np(jax, h_out))[:total], rep_s)
        finally:
            if guard is not None:
                self._last_guard_report = guard.report

    def propose_steps(self, seed_tokens: Sequence[int], base_kv_lens: Sequence[int], seed_hiddens: Any, block_tables: Sequence[Sequence[int]], num_steps: int, *, return_logits: bool = False, seed_tokens_dev: Any = None) -> Tuple[Any, Any, Optional[Any]]:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built: self.build()
        guard = self._guard_ctx(jax, "glm53_mtp.propose")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                self._ensure_phase_weights("decode")
                n_seq, k_steps = (len(base_kv_lens) if seed_tokens_dev is not None else len(seed_tokens)), max(1, int(num_steps))
                seed_host = [0] * n_seq if seed_tokens_dev is not None else [int(t) for t in seed_tokens]
                step_base = build_step_meta({"cu_seqlens": list(range(n_seq + 1)), "kv_lens": [int(l) + 1 for l in base_kv_lens], "block_tables": block_tables}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size)
                step_zero = DsaStepMeta(np.asarray(base_kv_lens, np.int32), step_base.q_lens, step_base.cu_q_lens, step_base.page_indices, n_seq, n_seq, step_base.pages_per_seq, step_base.distribution, np.asarray(base_kv_lens, np.int32), step_base.page_size)
                t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step_zero.pages_per_seq))
                with self._pool_lock():
                    mn, mr, ip, eff_step, mesh, p_ax, p_sz, ord_slots, seq_order, s_b, _ = self._prepare_draft_pools("decode", step_zero, s_b, rank_seq_lens=[int(l) + 1 for l in base_kv_lens])
                    t_b = max(t_b, s_b)
                    assert self._layer_exec is not None
                    pkey = ("propose_k", t_b, s_b, p_b, k_steps)
                    self._layer_exec.get_or_build(pkey, lambda: _make_spmd_draft_propose_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs["decode"], t_b=t_b, s_b=s_b, p_b=p_b, k_steps=k_steps, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV]), wrap_jit=False), donate_argnums=(4, 5, 6))
                    rep_s, tok_s, hid_s = spmd_mesh.make_sharding(mesh, ()), spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ()), spmd_mesh.make_sharding(mesh, (p_ax, None, None) if p_sz > 1 else ())
                    sh_in = spmd_mesh.zero_copy_mesh_alias(seed_hiddens, mesh, ()) if (type(seed_hiddens).__module__.startswith(("jax", "jaxlib")) and seed_hiddens.sharding != rep_s) else seed_hiddens
                    slot_of_orig = [0] * n_seq
                    for k_i, orig_i in enumerate(seq_order): slot_of_orig[orig_i] = ord_slots[k_i]
                    slotted = (p_sz > 1 and ord_slots != list(range(n_seq)))
                    if slotted:
                        tok_meta_np = np.zeros((t_b, 4), np.int32)
                        for k_i, orig_i in enumerate(seq_order): tok_meta_np[ord_slots[k_i]] = (seed_host[orig_i], int(base_kv_lens[orig_i]), ord_slots[k_i], 1)
                        ph_d, tok_d = self._pack_dp_inputs(jax, jnp, mesh, eff_step, seed_host, base_kv_lens, sh_in, t_b=t_b, s_b=s_b, n_seq=n_seq, p_sz=p_sz, p_ax=p_ax, total=n_seq, phase="decode", uses_cp=False, dst_idx=slot_of_orig, tok_meta_np=tok_meta_np)
                    else:
                        ph_d, tok_d = self._prep_paired_device(sh_in, n_seq, t_b, tok_s, rep_s, phase="decode", uses_cp=False, p_sz=p_sz), _put_h(jax, _pack_tok_meta(seed_host, base_kv_lens, eff_step, t_b, uses_cp=False, cp_size=p_sz, cp_zigzag=False), tok_s)
                    if seed_tokens_dev is not None:
                        st_in = spmd_mesh.zero_copy_mesh_alias(seed_tokens_dev, mesh, ()) if seed_tokens_dev.sharding != rep_s else seed_tokens_dev
                        st_rows = int(st_in.shape[0])
                        if slotted:
                            tok_d = self._layer_exec.run_stage(("inject_seed_toks_sl", t_b, st_rows, str(st_in.dtype)), lambda _tb=t_b: (lambda tm, st, dix: tm.at[dix, 0].set(st[jnp.arange(_tb, dtype=jnp.int32) % int(st.shape[0])].astype(jnp.int32), mode="drop")), (tok_d, st_in, _put_h(jax, np.asarray((slot_of_orig + [t_b] * t_b)[:t_b], np.int32), rep_s)), out_shardings=tok_s)
                        elif not self._guard_armed or (inj_key := ("inject_seed_toks", t_b, st_rows, str(st_in.dtype))) in self._layer_exec.compiled_keys():
                            tok_d = self._layer_exec.run_stage(("inject_seed_toks", t_b, st_rows, str(st_in.dtype)), lambda _tb=t_b, _sr=st_rows: (lambda tm, st, n_i: tm.at[:, 0].set(jnp.where(jnp.arange(int(_tb), dtype=jnp.int32) < n_i, jnp.pad(st.astype(jnp.int32), (0, max(0, int(_tb) - _sr)))[: int(_tb)], tm[:, 0]))), (tok_d, st_in, _put_h(jax, np.int32(n_seq), rep_s)), out_shardings=tok_s)
                        else:
                            tok_d = _put_h(jax, _pack_tok_meta([int(v) for v in np.asarray(spmd_mesh.to_host_np(jax, st_in)).reshape(-1).tolist()[:n_seq]], base_kv_lens, eff_step, t_b, uses_cp=False, cp_size=p_sz, cp_zigzag=False), tok_s)
                    ids_o, hid_o, nmn, nmr, nip = self._layer_exec.call_executable(pkey, (_put_h(jax, pack_step_meta(t_b, s_b, p_b, _slotted_step_for_pack(eff_step, ord_slots, s_b), seed_host, base_kv_lens), rep_s), tok_d, ph_d, self._dw_by_phase["decode"], mn, mr, ip))
                    self._jitted[pkey] = True
                    self._store_pools(nmn, nmr, nip)
                if slotted:
                    ids_o, hid_o = self._unslot_dp(jax, s_b, n_seq, slot_of_orig, rep_s, (ids_o, ("draft_dp_gather_i2_tok", s_b, k_steps), tok_s), (hid_o, ("draft_dp_gather_hid", s_b, k_steps), hid_s))
                logits_o = self._layer_exec.run_stage(("draft_logits", t_b, k_steps), lambda _m=mesh, _hs=hid_s, _hps=self._dw_pspecs["decode"].head_w: _make_draft_logits_fn(_m, _hs.spec, _hps), (hid_o, self._head_w("decode")), out_shardings=hid_s) if return_logits else None
                return ids_o, hid_o, logits_o
        finally:
            if guard is not None:
                self._last_guard_report = guard.report

    def round_step(
        self, r_toks: Sequence[int], r_pos: Sequence[int], paired_h: Any, block_tables: Sequence[Sequence[int]],
        r_cu: Sequence[int], r_kv: Sequence[int], r_bt: Sequence[Sequence[int]], kv_after_commit: Sequence[int],
        *, t_b_c: int, s_b: int, p_b: int, n_req: int, tot_acc: int, in_perm: Optional[Sequence[int]] = None,
        inv_perm: Optional[Sequence[int]] = None, ctrl_last: Optional[Sequence[int]] = None,
        slot_indices: Optional[Sequence[int]] = None, order: Optional[Sequence[int]] = None, lean: bool = False,
    ) -> Tuple[Any, Any, Any, Any, Optional[Any]]:
        del in_perm, inv_perm, ctrl_last
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built: self.build()
        self._ensure_phase_weights("decode")
        assert self._layer_exec is not None
        n_seq, steps = len(kv_after_commit), max(0, int(n_req) - 1)
        step_c = build_step_meta({"cu_seqlens": list(r_cu), "kv_lens": list(r_kv), "block_tables": list(r_bt)}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size)
        slots_step_c = [slot_indices[i] for i in order] if (slot_indices is not None and order is not None) else slot_indices
        with self._pool_lock():
            mn, mr, ip, eff_c, mesh, p_ax, p_sz, ord_slots, seq_order, _, eff_bt = self._prepare_draft_pools("decode", step_c, s_b, slot_indices=slots_step_c, allow_bump=False, extra_bt=block_tables)
            ord_idx = [order[j] for j in seq_order] if order is not None else seq_order
            ord_bt, ord_kv_p = [eff_bt[i] for i in ord_idx], [kv_after_commit[i] for i in ord_idx]
            step_base_p = build_step_meta({"cu_seqlens": list(range(n_seq + 1)), "kv_lens": [int(l) + 1 for l in ord_kv_p], "block_tables": ord_bt}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size)
            step_p = DsaStepMeta(np.asarray(ord_kv_p, np.int32), step_base_p.q_lens, step_base_p.cu_q_lens, step_base_p.page_indices, n_seq, n_seq, step_base_p.pages_per_seq, step_base_p.distribution, np.asarray(ord_kv_p, np.int32), step_base_p.page_size)
            rep_s, tok_s = spmd_mesh.make_sharding(mesh, ()), spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
            dp_t, tok_meta_np, dst_idx = pack_dp_verify_batch(eff_c, r_toks, r_pos, s_b, n_seq, p_sz, self.plan, slot_indices=ord_slots, seq_order=seq_order, orig_cu_q=step_c.cu_q_lens, allow_raise=False) if p_sz > 1 else (None, None, None)
            if dp_t is not None and dp_t != t_b_c: raise ValueError(f"round_step t_b_c={t_b_c} != dp verify bucket {dp_t}")
            tok_c = _put_h(jax, tok_meta_np if tok_meta_np is not None else _pack_tok_meta(r_toks, r_pos, eff_c, t_b_c, uses_cp=False, cp_size=p_sz, cp_zigzag=False), tok_s)
            is_dph, src_t, rows, is_jx, ph_in_tok, ph_d = _extract_paired_dev(jax, paired_h, tok_s, rep_s, p_sz)
            eff_rows = list(range(tot_acc)) if rows is None else [int(r) for r in rows]
            if not is_jx:
                arr_np = np.asarray(mtp.flatten_paired_hiddens(paired_h) if is_dph else src_t, dtype=(jnp.bfloat16 if self._use_tpu else np.float32))
                ph_d = _put_h(jax, arr_np if int(arr_np.shape[0]) == t_b_c else np.pad(arr_np, ((0, max(0, t_b_c - int(arr_np.shape[0]))), (0, 0)))[:t_b_c], rep_s)
                eff_rows = list(range(tot_acc))
            in_r, ph_dt = int(ph_d.shape[0]), str(ph_d.dtype)
            eff_in_r, eff_ph_tok, gkey = _round_input_plan(in_r, t_b_c, s_b, p_sz, ph_dt, ph_in_tok)
            if gkey is not None:
                ph_d = self._layer_exec.run_stage(gkey, lambda: (lambda a, ix: a[jnp.clip(ix, 0, max(0, int(a.shape[0]) - 1))]), (ph_d, _put_h(jax, np.asarray((eff_rows[:tot_acc] + [0] * t_b_c)[:t_b_c], np.int32), rep_s)), out_shardings=rep_s)
                eff_rows, ph_in_tok = list(range(tot_acc)), False
            if order is not None:
                lens_orig = [0] * n_seq
                for j, oi in enumerate(order): lens_orig[oi] = int(step_c.q_lens[j])
                cu_o = np.concatenate([[0], np.cumsum(lens_orig)]).tolist()
                src_ord = [r for oi in order for r in range(cu_o[oi], cu_o[oi + 1])]
            else:
                src_ord = list(range(tot_acc))
            in_p_np, inv_p_np, eff_dst = np.zeros((t_b_c,), np.int32), np.zeros((s_b,), np.int32), (dst_idx if dst_idx is not None else list(range(tot_acc)))
            for k in range(tot_acc): in_p_np[eff_dst[k]] = eff_rows[src_ord[k]]
            ctrl_np = np.zeros((s_b, 4), np.int32)
            ctrl_np[:, 2] = np.arange(s_b, dtype=np.int32)
            s_loc, rank_toks, slot_of_orig = s_b // max(1, p_sz), [0] * max(1, p_sz), [0] * n_seq
            for k_i, orig_i in enumerate(ord_idx):
                sl = ord_slots[k_i]
                slot_of_orig[orig_i] = inv_p_np[orig_i] = sl
                r_dp = sl // s_loc if p_sz > 1 else 0
                rank_toks[r_dp] += int(eff_c.q_lens[k_i])
                ctrl_np[sl, 0], ctrl_np[sl, 1], ctrl_np[sl, 3] = rank_toks[r_dp] - 1, int(kv_after_commit[orig_i]), 1
            mc_np = pack_step_meta(t_b_c, s_b, p_b, _slotted_step_for_pack(eff_c, ord_slots, s_b), r_toks, r_pos)
            mp_np = pack_step_meta(s_b, s_b, p_b, _slotted_step_for_pack(step_p, ord_slots, s_b), [0] * n_seq, ord_kv_p)
            rkey = ("round_step", t_b_c, s_b, p_b, int(n_req), eff_in_r, ph_dt, eff_ph_tok)
            self._layer_exec.get_or_build(rkey, lambda: _make_spmd_round_fn(geom=self.geometry, plan=self.plan, mesh=mesh, dw_pspec=self._dw_pspecs["decode"], t_b_c=t_b_c, s_b=s_b, p_b=p_b, n_req=int(n_req), ph_in_tok=eff_ph_tok, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV]), wrap_jit=False), donate_argnums=(5, 6, 7))
            pack_d = _put_h(jax, np.concatenate([mc_np, mp_np, in_p_np, inv_p_np]), rep_s)
            out = self._layer_exec.call_executable(rkey, (pack_d, tok_c, ph_d, _put_h(jax, ctrl_np, tok_s), self._dw_by_phase["decode"], mn, mr, ip))
            self._jitted[rkey] = True
            h_dev, first_dev, last_dev, ids_o, *rest = out
            hid_o, (nmn, nmr, nip) = (rest[0], rest[1:]) if steps > 0 else (None, rest)
            self._store_pools(nmn, nmr, nip)
        if not lean:
            if dst_idx is not None:
                h_dev = self._layer_exec.run_stage(("draft_dp_gather_h", t_b_c, str(h_dev.dtype)), lambda: _gather_ix_fn, (h_dev, _put_h(jax, np.asarray((list(dst_idx) + [0] * t_b_c)[:t_b_c], np.int32), rep_s)), out_shardings=tok_s)
            if p_sz > 1 and steps > 0 and hid_o is not None and slot_of_orig != list(range(n_seq)):
                hid_o = self._unslot_dp(jax, s_b, n_seq, slot_of_orig, rep_s, (hid_o, ("draft_dp_gather_hid", s_b, steps), spmd_mesh.make_sharding(mesh, (p_ax, None, None))))[0]
        return h_dev, first_dev, last_dev, ids_o, hid_o

    def warmup(self, *, phases: Optional[Sequence[str]] = None, k_steps_list: Optional[Sequence[int]] = None) -> List[Any]:
        import numpy as np
        from jax.sharding import NamedSharding

        if not self._built: self.build()
        self._guard_armed = False
        cfg = self._runner.config
        if k_steps_list is None:
            raw_k = next((cfg[k] for k in ("mtp_gen_num_per_cycle", "gen_num_per_cycle", "mtp_steps", "num_draft_tokens") if k in cfg and cfg[k] is not None), None)
            k_steps_list = (max(1, int(raw_k)),) if raw_k is not None else (4,)
        max_k = max((int(ks) for ks in k_steps_list), default=1)
        round_n_reqs = tuple(dict.fromkeys((1, max_k, max_k + 1)))
        propose_ks = tuple(dict.fromkeys((*(max(1, nr - 1) for nr in round_n_reqs if nr > 1), *(int(k) for k in k_steps_list))))
        jax, _, jnp = sbind.require_worker_jax()
        phases_t: Tuple[str, ...] = tuple(phases) if phases is not None else ((self.plan.pd_role,) if self.plan.pd_role in ("prefill", "decode") else ("prefill", "decode"))
        pad_pg, hid_dim = max(0, int(self._runner.num_blocks[TAG_MLA_KV]) - 1), int(self.geometry.hidden)
        sds, eff_w, h_out_dt = jax.ShapeDtypeStruct, aot_compile.precompile_workers_from(cfg), (jnp.bfloat16 if (self._use_tpu and not self.parity) else jnp.float32)
        warmed: List[Any] = []
        self._warmed_in_rows.clear()
        self._warmed_perm_keys.clear()
        assert self._layer_exec is not None
        lex, pools = self._layer_exec, self._runner.kv_pools
        with self._pool_lock():
            mn0, mr0 = pools.mla_pair(self.mtp_layer)
            ip0 = pools.indexer_row(self.mtp_layer)
        for phase in phases_t:
            self._ensure_phase_weights(phase)
            mesh, p_ax = self._meshes.for_phase(phase), (spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP)
            p_sz = int(mesh.shape[p_ax])
            rep_s, tok_s, hid_s = spmd_mesh.make_sharding(mesh, ()), spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ()), spmd_mesh.make_sharding(mesh, (p_ax, None, None) if p_sz > 1 else ())
            mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
            mn_sds, mr_sds, ip_sds = sds(mn0.shape, mn0.dtype, sharding=NamedSharding(mesh, mn_sp)), sds(mr0.shape, mr0.dtype, sharding=NamedSharding(mesh, mr_sp)), sds(ip0.shape, ip0.dtype, sharding=NamedSharding(mesh, idx_sp))
            do_unzig, dw_p, hw_p = bool(phase == "prefill" and p_sz > 1 and self.plan.cp_zigzag), self._dw_by_phase[phase], self._head_w(phase)
            jobs, seen = [], set()

            def _add(key: Any, builder: Callable[[], Any], s_args: Tuple[Any, ...], *, donate: Any = (), out_sh: Any = None) -> None:
                if key not in seen:
                    seen.add(key)
                    jobs.append(layer_compile.StagePrecompileJob(key, lex.get_or_build(key, builder, donate_argnums=donate, out_shardings=out_sh), s_args))

            def _mk_meta(tb: int, sb: int, pb: int) -> Tuple[Any, Any]:
                st = DsaStepMeta(np.ones((sb,), np.int32), np.ones((sb,), np.int32), np.arange(sb + 1, dtype=np.int32), np.full((sb,), pad_pg, np.int32), sb, min(sb, tb), 1, (sb if phase == "decode" else 0, sb, sb), np.ones((sb,), np.int32), self._runner.page_size)
                return st, sds(pack_step_meta(tb, sb, pb, st, [0] * st.total_tokens, [0] * st.total_tokens).shape, jnp.int32, sharding=rep_s)

            max_pf = max((int(b) for b in self.plan.prefill_token_buckets), default=0)
            dec_vt = [int(x) for x in VERIFY_TOKEN_BUCKETS if int(x) <= max_pf and (p_sz <= 1 or int(x) % p_sz == 0)] if phase == "decode" else []
            t_cands = list(self.plan.prefill_token_buckets) if phase == "prefill" else [*self.plan.decode_buckets, *dec_vt, *(int(b) for b in self.plan.prefill_token_buckets)]
            s_cands = list(self.plan.decode_buckets) if phase == "decode" else [self.plan.max_prefill_seqs]
            for t_b in dict.fromkeys(int(b) for b in t_cands):
                self._warmed_in_rows.add(t_b)
                ix_tb, tot_sds = sds((t_b,), jnp.int32, sharding=rep_s), sds((), jnp.int32, sharding=rep_s)
                for dt_j in (jnp.float32, jnp.bfloat16):
                    dt_s, ph_rep = str(jnp.dtype(dt_j)), sds((t_b, hid_dim), dt_j, sharding=rep_s)
                    _add(("draft_pad_h", phase, t_b, t_b, do_unzig, dt_s), lambda _tb=t_b, _uz=do_unzig, _ps=p_sz: _build_pad_h_fn(_tb, hid_dim, _uz, _ps), (ph_rep, tot_sds), out_sh=tok_s)
                    _add(("commit_perm_in", phase, t_b, dt_s), lambda: _gather_ix_fn, (ph_rep, ix_tb), out_sh=rep_s)
                    self._warmed_perm_keys.add((phase, t_b, dt_s))
                ph_tok, tok_sds = sds((t_b, hid_dim), jnp.float32, sharding=tok_s), sds((t_b, 4), jnp.int32, sharding=tok_s)
                for s_b in (int(x) for x in s_cands):
                    self._warmed_in_rows.add(s_b)
                    if phase == "decode" and t_b < s_b: continue
                    p_b = self.plan.max_pages_per_seq
                    _, meta_sds = _mk_meta(t_b, s_b, p_b)
                    _add(("draft_step", phase, t_b, s_b, p_b), lambda _ph=phase, _tb=t_b, _sb=s_b, _pb=p_b, _m=mesh: _make_spmd_draft_step_fn(geom=self.geometry, plan=self.plan, mesh=_m, dw_pspec=self._dw_pspecs[_ph], phase=_ph, t_b=_tb, s_b=_sb, p_b=_pb, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV]), wrap_jit=False), (meta_sds, tok_sds, ph_tok, dw_p, mn_sds, mr_sds, ip_sds), donate=(4, 5, 6))
                    self._jitted[(phase, t_b, s_b, p_b)] = True
                    inv_sds = sds((s_b,), jnp.int32, sharding=rep_s)
                    _add(("commit_last", phase, t_b, s_b), lambda: (lambda h, ix: h[jnp.where(ix >= 0, ix, 0)]), (sds((t_b, hid_dim), h_out_dt, sharding=tok_s), inv_sds), out_sh=rep_s)
                    for dt_j in (jnp.float32, jnp.bfloat16):
                        dt_s, h_sb = str(jnp.dtype(dt_j)), sds((s_b, hid_dim), dt_j, sharding=rep_s)
                        _add(("greedy_head", phase, s_b, dt_s), lambda _m=mesh, _hps=self._dw_pspecs[phase].head_w: _make_greedy_head_fn(_m, _hps), (h_sb, hw_p), out_sh=rep_s)
                        _add(("commit_unperm_last", phase, s_b, dt_s), lambda: _gather_ix_fn, (h_sb, inv_sds), out_sh=rep_s)
                        _add(("commit_perm_in", phase, s_b, dt_s), lambda: _gather_ix_fn, (h_sb, inv_sds), out_sh=rep_s)
                        self._warmed_perm_keys.add((phase, s_b, dt_s))
                    _add(("commit_unperm_ids", phase, s_b), lambda: _gather_ix_fn, (inv_sds, inv_sds), out_sh=rep_s)
                    warmed.append((phase, t_b, s_b, p_b))
            if phase == "prefill":
                for db_i in (int(db) for db in self.plan.decode_buckets):
                    self._warmed_in_rows.add(db_i)
                    ix_db, tot_db = sds((db_i,), jnp.int32, sharding=rep_s), sds((), jnp.int32, sharding=rep_s)
                    for dt_j in (jnp.float32, jnp.bfloat16):
                        dt_s, ph_db = str(jnp.dtype(dt_j)), sds((db_i, hid_dim), dt_j, sharding=rep_s)
                        _add(("commit_perm_in", phase, db_i, dt_s), lambda: _gather_ix_fn, (ph_db, ix_db), out_sh=rep_s)
                        self._warmed_perm_keys.add((phase, db_i, dt_s))
                        for tb_i in (int(x) for x in self.plan.prefill_token_buckets): _add(("draft_pad_h", phase, db_i, tb_i, do_unzig, dt_s), lambda _tb=tb_i, _uz=do_unzig, _ps=p_sz: _build_pad_h_fn(_tb, hid_dim, _uz, _ps), (ph_db, tot_db), out_sh=tok_s)
            if phase == "decode":
                mp, ph_dt_r, vw_r = int(self.plan.max_prefill_seqs), (jnp.bfloat16 if self._use_tpu else jnp.float32), 1 + max_k
                self._warmed_in_rows.add(mp)
                all_tv_r: Set[int] = set()
                for s_b in (int(db) for db in self.plan.decode_buckets):
                    p_b, s_loc = self.plan.max_pages_per_seq, max(1, s_b // max(1, p_sz))
                    _, m_d_sds = _mk_meta(s_b, s_b, p_b)
                    tok_d_sds, ph_d_sds, ids_d_sds = sds((s_b, 4), jnp.int32, sharding=tok_s), sds((s_b, hid_dim), jnp.float32, sharding=tok_s), sds((s_b,), jnp.int32, sharding=rep_s)
                    _add(("cat_seed_only", s_b), lambda: (lambda fd: fd[:, None].astype(jnp.int32)), (ids_d_sds,), out_sh=rep_s)
                    for fs_w in ((s_b,) if mp == s_b else (s_b, mp)):
                        _add(("inject_seed_toks", s_b, fs_w, "int32"), lambda _tb=s_b, _sr=fs_w: (lambda tm, st, n_i: tm.at[:, 0].set(jnp.where(jnp.arange(_tb, dtype=jnp.int32) < n_i, jnp.pad(st.astype(jnp.int32), (0, max(0, _tb - _sr)))[:_tb], tm[:, 0]))), (tok_d_sds, sds((fs_w,), jnp.int32, sharding=rep_s), sds((), jnp.int32, sharding=rep_s)), out_sh=tok_s)
                        if p_sz > 1: _add(("inject_seed_toks_sl", s_b, fs_w, "int32"), lambda _tb=s_b: (lambda tm, st, dix: tm.at[dix, 0].set(st[jnp.arange(_tb, dtype=jnp.int32) % int(st.shape[0])].astype(jnp.int32), mode="drop")), (tok_d_sds, sds((fs_w,), jnp.int32, sharding=rep_s), sds((s_b,), jnp.int32, sharding=rep_s)), out_sh=tok_s)
                    if p_sz > 1:
                        ix_sb = sds((s_b,), jnp.int32, sharding=rep_s)
                        _add(("draft_dp_gather_i1", s_b), lambda: _gather_ix_fn, (sds((s_b,), jnp.int32, sharding=spmd_mesh.make_sharding(mesh, (p_ax,))), ix_sb), out_sh=rep_s)
                        for ks in propose_ks:
                            _add(("draft_dp_gather_i2_tok", s_b, int(ks)), lambda: _gather_ix_fn, (sds((s_b, int(ks)), jnp.int32, sharding=tok_s), ix_sb), out_sh=tok_s)
                            _add(("draft_dp_gather_hid", s_b, int(ks)), lambda: _gather_ix_fn, (sds((s_b, int(ks), hid_dim), jnp.float32, sharding=hid_s), ix_sb), out_sh=hid_s)
                    for k_i in propose_ks:
                        pk = ("propose_k", s_b, s_b, p_b, k_i)
                        _add(pk, lambda _tb=s_b, _sb=s_b, _pb=p_b, _k=k_i, _m=mesh: _make_spmd_draft_propose_fn(geom=self.geometry, plan=self.plan, mesh=_m, dw_pspec=self._dw_pspecs["decode"], t_b=_tb, s_b=_sb, p_b=_pb, k_steps=_k, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV]), wrap_jit=False), (m_d_sds, tok_d_sds, ph_d_sds, dw_p, mn_sds, mr_sds, ip_sds), donate=(4, 5, 6))
                        self._jitted[pk] = True
                        warmed.append(pk)
                        _add(("draft_logits", s_b, k_i), lambda _m=mesh, _hs=hid_s, _hps=self._dw_pspecs["decode"].head_w: _make_draft_logits_fn(_m, _hs.spec, _hps), (sds((s_b, k_i, hid_dim), jnp.float32, sharding=hid_s), hw_p), out_sh=hid_s)
                        it_sds = sds((s_b, k_i), jnp.int32, sharding=tok_s)
                        for fs_w in ((s_b,) if mp == s_b else (s_b, mp)): _add(("cat_seed_ids", fs_w, s_b, k_i, "int32"), lambda _s=k_i, _tb=s_b, _fs=fs_w: (lambda fd, it: jnp.concatenate([jnp.pad(fd.astype(it.dtype), (0, max(0, _tb - _fs)))[:_tb, None], it[:, :_s]], axis=1)), (sds((fs_w,), jnp.int32, sharding=rep_s), it_sds), out_sh=rep_s)
                    tv_sb = list(dict.fromkeys([s_b, *(tv for k_r in (range(s_loc + 1, s_loc * vw_r + 1) if p_sz > 1 else range(s_b + 1, s_b * vw_r + 1)) if (tv := self.plan.decode_verify_token_bucket((p_sz * k_r) if p_sz > 1 else k_r, allow_raise=False)) is not None and tv > s_b), *(x for x in (32, 64, 128, 256) if x > s_b and x <= max_pf and (p_sz <= 1 or x % p_sz == 0) and (s_b >= 16 or x <= s_b * vw_r))]))
                    all_tv_r.update(tv_sb)
                    for tb_r in tv_sb:
                        _, m_rc_sds = _mk_meta(tb_r, s_b, p_b)
                        pack_sds = sds((int(m_rc_sds.shape[0]) + int(m_d_sds.shape[0]) + int(tb_r) + int(s_b),), jnp.int32, sharding=rep_s)
                        tok_rc_sds = sds((tb_r, 4), jnp.int32, sharding=tok_s)
                        for ph_tok_r in ((True, False) if (p_sz > 1 and tb_r == s_b) else (False,)):
                            ph_rc_sds = sds((tb_r, hid_dim), ph_dt_r, sharding=(tok_s if ph_tok_r else rep_s))
                            for n_req in round_n_reqs:
                                rk = ("round_step", tb_r, s_b, p_b, int(n_req), tb_r, str(jnp.dtype(ph_dt_r)), ph_tok_r)
                                _add(rk, lambda _tb=tb_r, _sb=s_b, _pb=p_b, _nr=int(n_req), _pt=ph_tok_r, _m=mesh: _make_spmd_round_fn(geom=self.geometry, plan=self.plan, mesh=_m, dw_pspec=self._dw_pspecs["decode"], t_b_c=_tb, s_b=_sb, p_b=_pb, n_req=_nr, ph_in_tok=_pt, k_scale=self.k_scale, parity=self.parity, use_tpu=self._use_tpu, dsa=self._dsa, total_pages=int(self._runner.num_blocks[TAG_MLA_KV]), wrap_jit=False), (pack_sds, tok_rc_sds, ph_rc_sds, tok_d_sds, dw_p, mn_sds, mr_sds, ip_sds), donate=(5, 6, 7))
                                self._jitted[rk] = True
                    if mp != s_b and "prefill" in phases_t:
                        for dt_j in (jnp.float32, jnp.bfloat16): _add(("draft_pad_h", "decode", mp, s_b, False, str(jnp.dtype(dt_j))), lambda _tb=s_b: _build_pad_h_fn(_tb, hid_dim, False, p_sz), (sds((mp, hid_dim), dt_j, sharding=rep_s), sds((), jnp.int32, sharding=rep_s)), out_sh=tok_s)
                for in_r_g in sorted({*all_tv_r, *dec_vt, *(int(b) for b in self.plan.prefill_token_buckets if int(b) <= max(256, max(all_tv_r, default=0)))}):
                    for tb_g in sorted(all_tv_r):
                        for ph_tok_g in ((True, False) if p_sz > 1 else (False,)):
                            if (gk := _round_input_plan(in_r_g, tb_g, tb_g if tb_g in self.plan.decode_buckets else -1, p_sz, str(jnp.dtype(ph_dt_r)), ph_tok_g)[2]) is not None:
                                _add(gk, lambda: (lambda a, ix: a[jnp.clip(ix, 0, max(0, int(a.shape[0]) - 1))]), (sds((in_r_g, hid_dim), ph_dt_r, sharding=(tok_s if ph_tok_g else rep_s)), sds((tb_g,), jnp.int32, sharding=rep_s)), out_sh=rep_s)
                if p_sz > 1:
                    src_cands = sorted({*(int(db) for db in self.plan.decode_buckets), *dec_vt, *([mp] if "prefill" in phases_t else [])})
                    for tb_p in dict.fromkeys([*self.plan.decode_buckets, *dec_vt, *(int(x) for x in self.plan.prefill_token_buckets)]):
                        dst_sds = sds((tb_p,), jnp.int32, sharding=rep_s)
                        for dt_j in (jnp.float32, jnp.bfloat16):
                            dt_s = str(jnp.dtype(dt_j))
                            _add(("draft_dp_gather_h", tb_p, dt_s), lambda: _gather_ix_fn, (sds((tb_p, hid_dim), dt_j, sharding=tok_s), dst_sds), out_sh=tok_s)
                            if tb_p in (*self.plan.decode_buckets, *dec_vt):
                                for src_r in src_cands:
                                    for in_tk in ((False,) if (src_r == mp and src_r not in self.plan.decode_buckets and src_r not in dec_vt) else (False, True)): _add(("draft_dp_perm_scatter_h", src_r, tb_p, dt_s, in_tk), lambda _tb=tb_p: (lambda a, six, dix: jnp.zeros((_tb, hid_dim), jnp.float32).at[dix].set(jnp.asarray(a, jnp.float32)[six], mode="drop")), (sds((src_r, hid_dim), dt_j, sharding=(tok_s if in_tk else rep_s)), dst_sds, dst_sds), out_sh=tok_s)
            pf_b, tv_b = [int(x) for x in self.plan.prefill_token_buckets], [tv for db in self.plan.decode_buckets for kr in range(1, 2 + max_k) if (tv := self.plan.decode_verify_token_bucket(int(db) * kr, allow_raise=False)) is not None]
            g_pairs = [(in_b, tb_d, in_tok, False) for in_b in dict.fromkeys([*(pf_b if "prefill" in phases_t else []), *tv_b, *(int(db) for db in self.plan.decode_buckets)]) for tb_d in (int(db) for db in self.plan.decode_buckets) for in_tok in ((True, False) if (p_sz > 1 and (in_b in tv_b or ("prefill" in phases_t and in_b in pf_b))) else (False,))] if phase == "decode" else ([(in_b, tb_p, p_sz > 1, do_unzig) for in_b in pf_b for tb_p in pf_b if tb_p <= in_b] + [(in_b, tb_p, False, do_unzig) for in_b in dict.fromkeys(tv_b) for tb_p in pf_b if tb_p <= max(in_b, pf_b[0])])
            for in_b, tb_g, in_tok, uz_g in g_pairs:
                for dt_j in (jnp.float32, jnp.bfloat16): _add(("draft_gather_pad_h", phase, in_b, tb_g, in_tok, uz_g, str(jnp.dtype(dt_j))), lambda _tb=tb_g, _uz=uz_g: _build_pad_h_fn(_tb, hid_dim, _uz, p_sz, gather=True), (sds((in_b, hid_dim), dt_j, sharding=(tok_s if in_tok else rep_s)), sds((tb_g,), jnp.int32, sharding=rep_s), sds((), jnp.int32, sharding=rep_s)), out_sh=tok_s)
            lex.precompile_stage_jobs(jobs, label=f"glm53_mtp:{phase}", workers=eff_w, use_exec_disk_cache=True)
        self._guard_armed = bool(self.plan.assert_no_runtime_compile)
        return warmed

    def state(self) -> Dict[str, Any]:
        return {"enabled": True, "mtp_layer": self.mtp_layer, "built": self._built, "compiled_keys": [list(k) for k in sorted(self._jitted.keys(), key=str)], "compile_guard": {"armed": bool(self._guard_armed), "assert_no_runtime_compile": bool(self.plan.assert_no_runtime_compile), "last_detail": self._last_guard_report.detail if self._last_guard_report is not None else None}, **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {})}


def _unpermute_hiddens(h_ord: Any, order: Optional[List[int]], cu: Sequence[int], n_seq: int) -> Tuple[Any, Any]:
    import numpy as np

    if order is not None:
        h_orig, pos_c = np.empty_like(h_ord), 0
        for idx in order:
            s0, s1 = cu[idx], cu[idx + 1]
            h_orig[s0:s1] = h_ord[pos_c : pos_c + (s1 - s0)]
            pos_c += s1 - s0
    else:
        h_orig = h_ord
    return h_orig, h_orig[[cu[i + 1] - 1 for i in range(n_seq)]]


def _pack_commit_batch(accepted_tokens: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], block_tables: Sequence[Sequence[int]]) -> Tuple[List[int], List[int], List[int], List[int], List[int], Optional[List[int]], List[int], List[int], Sequence[Sequence[int]], List[int], List[int]]:
    flat_toks, positions, cu, new_kv, lens = [], [], [0], [], []
    for i, seq in enumerate(accepted_tokens):
        base = int(draft_kv_lens[i])
        lens.append(len(seq))
        flat_toks.extend(int(t) for t in seq)
        positions.extend(base + j for j in range(len(seq)))
        cu.append(cu[-1] + len(seq))
        new_kv.append(base + len(seq))
    order = batch_meta.decode_first_order(lens)
    if order is None:
        return flat_toks, positions, cu, new_kv, lens, None, flat_toks, positions, block_tables, new_kv, cu
    r_h_i = [r for idx in order for r in range(cu[idx], cu[idx + 1])]
    r_toks, r_pos, r_bt, r_kv, r_cu = [flat_toks[r] for r in r_h_i], [positions[r] for r in r_h_i], [block_tables[i] for i in order], [new_kv[i] for i in order], [0]
    for idx in order:
        r_cu.append(r_cu[-1] + cu[idx + 1] - cu[idx])
    return flat_toks, positions, cu, new_kv, lens, order, r_toks, r_pos, r_bt, r_kv, r_cu


class Glm53MtpProposer:
    def __init__(self, runner: Any, draft_ctrl: Glm53MtpDraftJitController) -> None:
        self._runner, self.draft_ctrl, self.hidden, self.skip_topk, self.pool = runner, draft_ctrl, int(runner.geometry.hidden), False, None
        self._lean_tls = threading.local()

    def _lean_round_ctx(self, lean: bool = True) -> Any:
        @contextlib.contextmanager
        def _cm() -> Any:
            if "_lean_tls" not in dir(self): self._lean_tls = threading.local()
            prev = self._lean_tls.lean if "lean" in dir(self._lean_tls) else None
            self._lean_tls.lean = bool(lean)
            try: yield
            finally: self._lean_tls.lean = prev
        return _cm()

    def _validate_paired(self, paired: Any, expected_rows: int) -> Any:
        import numpy as np
        if type(paired) is mtp.DevicePairedHiddens:
            t_sh = tuple(int(d) for d in paired.tensor.shape)
            n_r = t_sh[0] if paired.rows is None else len(paired.rows)
            if len(t_sh) != 2 or int(t_sh[-1]) != self.hidden or (int(n_r) < int(expected_rows) if paired.rows is None else int(n_r) != int(expected_rows)):
                raise ValueError(f"paired_hiddens shape={t_sh} rows={int(n_r)} mismatch expected=({int(expected_rows)}, {self.hidden})")
            return paired
        flat = mtp.flatten_paired_hiddens(paired)
        arr = flat if type(flat).__module__.startswith(("jax", "jaxlib")) else np.asarray(flat, dtype=np.float32)
        if len(arr.shape) != 2 or int(arr.shape[-1]) != self.hidden or int(arr.shape[0]) != int(expected_rows):
            raise ValueError(f"paired_hiddens shape={tuple(arr.shape)} mismatch expected=({int(expected_rows)}, {self.hidden})")
        return arr

    def greedy_sample_device(self, hiddens: Any, *, phase: str = "decode") -> Any:
        hw = self.draft_ctrl._head_w(phase)
        if self.draft_ctrl._layer_exec is None: return sampling.compiled_greedy_sample_chunked(hiddens, hw)
        mesh = self.draft_ctrl._meshes.for_phase(phase)
        return self.draft_ctrl._layer_exec.run_stage(("greedy_head", phase, int(hiddens.shape[0]), str(hiddens.dtype)), lambda _m=mesh, _hps=self.draft_ctrl._dw_pspecs[phase].head_w: _make_greedy_head_fn(_m, _hps), (hiddens, hw), out_shardings=spmd_mesh.make_sharding(mesh, ()))

    def greedy_sample(self, hiddens: Any, *, phase: str = "decode") -> List[int]:
        import numpy as np
        return [int(t) for t in np.asarray(spmd_mesh.to_host_np(sbind.require_worker_jax()[0], self.greedy_sample_device(hiddens, phase=phase))).reshape(-1).tolist()]

    def propose(self, tokens: Sequence[int], kv_state: mtp.DraftKVState, num_tokens: int, return_logits: bool = False) -> mtp.MtpProposalResult:
        import numpy as np
        jax, _, _ = sbind.require_worker_jax()
        n_seq, k_steps = len(tokens), max(1, int(num_tokens))
        check_draft_write_span(kv_state.block_tables, kv_state.draft_kv_lens, k_steps, self._runner.page_size)
        base_kv, seed_h = [int(l) for l in kv_state.draft_kv_lens], self._validate_paired(kv_state.seed_hiddens, n_seq)
        ids_o, hid_o, log_o = self.draft_ctrl.propose_steps([int(t) for t in tokens], base_kv, seed_h, kv_state.block_tables, k_steps, return_logits=return_logits)
        ids_h, hid_h = spmd_mesh.to_host_np(jax, ids_o), spmd_mesh.to_host_np(jax, hid_o)
        log_np = np.asarray(spmd_mesh.to_host_np(jax, log_o), np.float32) if (return_logits and log_o is not None) else None
        return mtp.MtpProposalResult(np.asarray(ids_h, np.int32)[:n_seq, :k_steps].tolist(), np.asarray(hid_h, np.float32)[:n_seq, : max(0, k_steps - 1), :], [l + k_steps for l in base_kv], [log_np[:n_seq, k, :] for k in range(k_steps)] if log_np is not None else None)

    def _commit_device(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], *, skip_greedy: bool = False) -> Tuple[Any, Any, Any, Optional[List[int]], List[int], List[int]]:
        import numpy as np

        jax, _, jnp = sbind.require_worker_jax()
        n_seq = len(accepted_tokens)
        _, _, cu, _, lens, order, r_toks, r_pos, r_bt, r_kv, r_cu = _pack_commit_batch(accepted_tokens, draft_kv_lens, block_tables)
        ph = self._validate_paired(paired_hiddens, cu[-1])
        pd_role = self.draft_ctrl.plan.pd_role
        sp_v = bool(self._lean_tls.sp_verify) if ("_lean_tls" in dir(self) and "sp_verify" in dir(self._lean_tls)) else False
        mode = pd_role if pd_role in ("prefill", "decode") else ("decode" if (sp_v or all(l == 1 for l in lens)) else "prefill")
        rep_c = spmd_mesh.make_sharding(self.draft_ctrl._meshes.for_phase(mode), ())
        if order is not None:
            r_h_i = [r for idx in order for r in range(cu[idx], cu[idx + 1])]
            if type(ph) is mtp.DevicePairedHiddens:
                base_r = list(range(int(ph.tensor.shape[0]))) if ph.rows is None else list(ph.rows)
                r_h = mtp.DevicePairedHiddens(ph.tensor, rows=[base_r[r] for r in r_h_i])
            elif type(ph).__module__.startswith(("jax", "jaxlib")):
                t_in, ph_sp = int(ph.shape[0]), (ph.sharding.spec if "spec" in dir(ph.sharding) else ())
                if ph_sp and ph_sp[0] is not None:
                    r_h = mtp.DevicePairedHiddens(ph, rows=r_h_i)
                elif not self.draft_ctrl._guard_armed or (mode, t_in, str(ph.dtype)) in self.draft_ctrl._warmed_perm_keys:
                    ph_rep = spmd_mesh.zero_copy_mesh_alias(ph, rep_c.mesh, ()) if ph.sharding != rep_c else ph
                    r_h = self.draft_ctrl._layer_exec.run_stage(("commit_perm_in", mode, t_in, str(ph.dtype)), lambda: _gather_ix_fn, (ph_rep, _put_h(jax, np.asarray((r_h_i + [0] * t_in)[:t_in], np.int32), rep_c)), out_shardings=rep_c)
                else:
                    r_h = np.asarray(spmd_mesh.to_host_np(jax, ph))[r_h_i]
            else:
                r_h = ph[r_h_i]
        else:
            r_h = ph
        h_dev = self.draft_ctrl.forward_step(r_toks, r_pos, r_h, build_step_meta({"cu_seqlens": r_cu, "kv_lens": r_kv, "block_tables": r_bt}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size), mode=mode, keep_bucketed=True)
        s_b_ph = self.draft_ctrl.plan.bucket_decode_shape(n_seq, 1)[1] if mode == "decode" else self.draft_ctrl.plan.max_prefill_seqs
        ord_pad = np.full((s_b_ph,), -1, np.int32)
        ord_pad[:n_seq] = np.asarray([r_cu[i + 1] - 1 for i in range(n_seq)], np.int32)
        last_ord = self.draft_ctrl._layer_exec.run_stage(("commit_last", mode, int(h_dev.shape[0]), s_b_ph), lambda: (lambda h, ix: h[jnp.where(ix >= 0, ix, 0)]), (h_dev, _put_h(jax, ord_pad, rep_c)), out_shardings=rep_c)
        first_ord_dev = None if skip_greedy else self.greedy_sample_device(last_ord, phase=mode)
        if order is not None:
            inv = [0] * s_b_ph
            for p_i, idx in enumerate(order): inv[idx] = p_i
            inv_d = _put_h(jax, np.asarray(inv, np.int32), rep_c)
            last_dev = self.draft_ctrl._layer_exec.run_stage(("commit_unperm_last", mode, s_b_ph, str(last_ord.dtype)), lambda: _gather_ix_fn, (last_ord, inv_d), out_shardings=rep_c)
            first_dev = None if skip_greedy else self.draft_ctrl._layer_exec.run_stage(("commit_unperm_ids", mode, s_b_ph), lambda: _gather_ix_fn, (first_ord_dev, inv_d), out_shardings=rep_c)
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
                h_ord_raw, first_raw = spmd_mesh.to_host_np(jax, h_dev), spmd_mesh.to_host_np(jax, first_dev)
        finally:
            if guard is not None: self.draft_ctrl._last_guard_report = guard.report
        h_orig, last_h = _unpermute_hiddens(np.asarray(h_ord_raw, np.float32)[: cu[-1]], order, cu, len(accepted_tokens))
        return mtp.MtpCommitResult(h_orig, [int(v) for v in np.asarray(first_raw).reshape(-1).tolist()[: len(accepted_tokens)]], last_h)

    def commit_and_propose_device(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int) -> Tuple[mtp.MtpRoundResult, Any, Optional[List[int]], List[int]]:
        """Execute fused commit(N)+propose(N+1) 100% on device with ZERO host syncs."""
        jax, _, jnp = sbind.require_worker_jax()
        n_seq, n_req, lens = len(accepted_tokens), max(1, int(num_tokens)), [len(s) for s in accepted_tokens]
        steps, kv_after_commit = max(0, n_req - 1), [int(draft_kv_lens[i]) + lens[i] for i in range(n_seq)]
        if steps > 0: check_draft_write_span(block_tables, kv_after_commit, steps, self._runner.page_size)
        guard = self.draft_ctrl._guard_ctx(jax, "glm53_mtp.commit_and_propose")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                is_sp_verify = bool(lens) and max(lens) <= max(n_req, resolve_mtp_verify_width(self._runner.config if "config" in dir(self._runner) else None))
                if type(self.draft_ctrl) is Glm53MtpDraftJitController and type(self._commit_device).__name__ == "method" and self.draft_ctrl.plan.pd_role != "prefill" and (is_sp_verify or self.draft_ctrl.plan.pd_role == "decode"):
                    ctrl = self.draft_ctrl
                    _, _, cu, kv_after_c, _, order, r_toks, r_pos, r_bt, r_kv, r_cu = _pack_commit_batch(accepted_tokens, draft_kv_lens, block_tables)
                    p_sz_d = int(ctrl._meshes.for_phase("decode").shape[spmd_mesh.AXIS_DP])
                    ph, tot_acc = self._validate_paired(paired_hiddens, cu[-1]), cu[-1]
                    t_b_c, s_b, p_b = ctrl.plan.bucket_decode_shape(n_seq, max((len(bt) for bt in block_tables), default=1))
                    if p_sz_d <= 1:
                        t_b_eff, slot_of_orig = (t_b_c if tot_acc <= t_b_c else ctrl.plan.decode_verify_token_bucket(tot_acc, allow_raise=False)), None
                    else:
                        step_rs = build_step_meta({"cu_seqlens": r_cu, "kv_lens": r_kv, "block_tables": block_tables}, num_blocks=self._runner.num_blocks, page_size=self._runner.page_size)
                        _, ord_s, seq_o, s_b, _ = resolve_dp_step_stateless(ctrl.plan, "decode", step_rs, s_b, int(self._runner.num_blocks[TAG_MLA_KV]), decode_buckets=ctrl.plan.decode_buckets)
                        slot_of_orig = [0] * n_seq
                        for k_i, orig_i in enumerate(seq_o): slot_of_orig[orig_i] = ord_s[k_i]
                        t_b_c, s_loc, rank_toks = max(t_b_c, s_b), s_b // p_sz_d, [0] * p_sz_d
                        for i in range(n_seq): rank_toks[slot_of_orig[i] // s_loc] += lens[i]
                        max_rq = max(rank_toks, default=1)
                        t_b_eff = t_b_c if max_rq <= s_loc else ctrl.plan.decode_verify_token_bucket(p_sz_d * max_rq, allow_raise=False)
                    src_t = ph.tensor if type(ph) is mtp.DevicePairedHiddens else ph
                    is_jx = type(src_t).__module__.startswith(("jax", "jaxlib"))
                    in_r, ph_dt = (int(src_t.shape[0]), str(src_t.dtype)) if is_jx else (int(t_b_eff or tot_acc), "bfloat16" if ctrl._use_tpu else "float32")
                    src_sp = src_t.sharding.spec if (is_jx and "spec" in dir(src_t.sharding)) else ()
                    ph_tok = bool(p_sz_d > 1 and src_sp and src_sp[0] is not None)
                    eff_in_r, eff_ph_tok, gkey = (None, False, None) if t_b_eff is None else _round_input_plan(in_r, t_b_eff, s_b, p_sz_d, ph_dt, ph_tok)
                    rkey = ("round_step", t_b_eff, s_b, p_b, n_req, eff_in_r, ph_dt, eff_ph_tok)
                    if t_b_eff is not None and ctrl._layer_exec is not None and (not ctrl._guard_armed or (rkey in ctrl._layer_exec.compiled_keys() and (gkey is None or gkey in ctrl._layer_exec.compiled_keys()))):
                        lean = bool(self._lean_tls.lean) if ("_lean_tls" in dir(self) and "lean" in dir(self._lean_tls) and self._lean_tls.lean is not None) else False
                        h_dev, first_dev, last_dev, ids_o, hid_o = ctrl.round_step(r_toks, r_pos, ph, block_tables, r_cu, r_kv, r_bt, kv_after_c, t_b_c=t_b_eff, s_b=s_b, p_b=p_b, n_req=n_req, tot_acc=tot_acc, slot_indices=slot_of_orig, order=order, lean=lean)
                        return mtp.MtpRoundResult(h_dev, [], last_dev, ids_o, hid_o, [l + steps for l in kv_after_c], draft_ids_device=ids_o, hidden_lens=lens), first_dev, order, cu
                if "_lean_tls" not in dir(self): self._lean_tls = threading.local()
                prev_spv = self._lean_tls.sp_verify if "sp_verify" in dir(self._lean_tls) else False
                self._lean_tls.sp_verify = is_sp_verify
                try:
                    h_dev, first_dev, last_dev, order, cu, lens = self._commit_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens)
                finally:
                    self._lean_tls.sp_verify = prev_spv
                assert self.draft_ctrl._layer_exec is not None
                rep_d = spmd_mesh.make_sharding(self.draft_ctrl._meshes.for_phase("decode"), ())
                fd_d = spmd_mesh.zero_copy_mesh_alias(first_dev, rep_d.mesh, ()) if first_dev.sharding != rep_d else first_dev
                if steps > 0:
                    ids_tail, hid_o, _ = self.draft_ctrl.propose_steps([], kv_after_commit, last_dev, block_tables, steps, seed_tokens_dev=first_dev)
                    fs_w, tb_w = int(fd_d.shape[0]), int(ids_tail.shape[0])
                    ids_o = self.draft_ctrl._layer_exec.run_stage(("cat_seed_ids", fs_w, tb_w, steps, str(ids_tail.dtype)), lambda _s=steps, _tb=tb_w, _fs=fs_w: (lambda fd, it: jnp.concatenate([jnp.pad(fd.astype(it.dtype), (0, max(0, _tb - _fs)))[:_tb, None], it[:, :_s]], axis=1)), (fd_d, ids_tail), out_shardings=rep_d)
                else:
                    hid_o, ids_o = None, self.draft_ctrl._layer_exec.run_stage(("cat_seed_only", int(fd_d.shape[0])), lambda: (lambda fd: fd[:, None].astype(jnp.int32)), (fd_d,), out_shardings=rep_d)
        finally:
            if guard is not None: self.draft_ctrl._last_guard_report = guard.report
        return mtp.MtpRoundResult(h_dev, [], last_dev, ids_o, hid_o, [l + steps for l in kv_after_commit], draft_ids_device=ids_o, hidden_lens=lens), first_dev, order, cu

    def commit_and_propose(self, accepted_tokens: Sequence[Sequence[int]], paired_hiddens: Any, block_tables: Sequence[Sequence[int]], draft_kv_lens: Sequence[int], num_tokens: int, *, defer_ids: bool = False) -> mtp.MtpRoundResult:
        has_lean = "_lean_tls" in dir(self) and "lean" in dir(self._lean_tls) and self._lean_tls.lean is not None
        with (self._lean_round_ctx(True) if (defer_ids and not has_lean) else contextlib.nullcontext()):
            res_dev, first_dev, order, cu = self.commit_and_propose_device(accepted_tokens, paired_hiddens, block_tables, draft_kv_lens, num_tokens)
        if defer_ids: return res_dev
        import numpy as np

        jax, _, _ = sbind.require_worker_jax()
        n_seq, n_req, tot_acc, steps = len(accepted_tokens), max(1, int(num_tokens)), cu[-1], max(0, max(1, int(num_tokens)) - 1)
        h_raw, first_raw, ids_raw = spmd_mesh.to_host_np(jax, res_dev.hiddens), spmd_mesh.to_host_np(jax, first_dev), spmd_mesh.to_host_np(jax, res_dev.draft_ids_device)
        hid_raw = spmd_mesh.to_host_np(jax, res_dev.step_hiddens) if res_dev.step_hiddens is not None else None
        h_orig, last_h = _unpermute_hiddens(np.asarray(h_raw, np.float32)[:tot_acc], order, cu, n_seq)
        step_h = np.asarray(hid_raw, np.float32)[:n_seq, :steps, :] if (hid_raw is not None and steps > 0) else np.zeros((n_seq, 0, self.hidden), np.float32)
        return mtp.MtpRoundResult(h_orig, [int(v) for v in np.asarray(first_raw).reshape(-1).tolist()[:n_seq]], last_h, np.asarray(ids_raw, np.int32)[:n_seq, :n_req].tolist(), step_h, list(res_dev.kv_lens_after), hidden_lens=res_dev.hidden_lens)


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
