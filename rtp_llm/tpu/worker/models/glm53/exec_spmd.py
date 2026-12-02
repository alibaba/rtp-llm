# -*- coding: utf-8 -*-
"""GLM-5.3 SPMD per-layer compiled trunk execution, MLA/indexer/MoE core, and stage-rotate."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms, rope
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.quant import mxfp
from rtp_llm.tpu.worker.runtime import (
    aot_compile,
    async_chain,
    batch_meta,
    bf16_wire,
    layer_compile,
    spmd_mesh,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import (
    DsaStepMeta,
    FORWARD_FACE_JAX_TRUNK,
    Glm53DsaKernels,
    Glm53Geometry,
    Glm53LayerPlan,
    Glm53SpmdPlan,
    K_SCALE_CONFIG_KEY,
    OOB_PAGE,
    PAGE_SIZE,
    PARITY_CONFIG_KEY,
    TAG_MLA_KV,
    TOPK,
    _phase_axes,
    build_dp_migration_plan,
    build_pool_pspecs,
    fake_uniform_routing_enabled,
    pack_step_meta,
    resolve_dsa_block_config,
    resolve_glm53_spmd_plan,
    step_meta_layout,
)
from .weights import _build_per_layer_jw_phases, build_jax_weights


def _init_spmd_ctx(runner: Any, plan: Glm53SpmdPlan) -> Tuple[bool, Any, SpmdStepExecutor, Dict[str, Any]]:
    jax, _, _ = sbind.require_worker_jax()
    use_tpu = str(jax.default_backend()) == "tpu"
    ex = SpmdStepExecutor(SpmdPlanSpec(plan.mode_cfg, None, True, True, plan.prefill_token_buckets, plan.decode_buckets, plan.cp_method, plan.enable_cuda_graph), runner.config, devices=spmd_mesh.select_worker_devices(jax.devices(), runner.config))
    return use_tpu, (Glm53DsaKernels(resolve_dsa_block_config(runner.config)) if use_tpu else _PureJaxStageDsa(runner.geometry)), ex, {"prefill": ex.prefill_mesh, "decode": ex.decode_mesh}


def _i32_wire(arr: Any, rows: int) -> Tuple[bytes, str, List[int]]:
    import numpy as np

    return (np.asarray(sbind.require_worker_jax()[0].device_get(arr[: int(rows)]), np.int32).tobytes(), "int32", [int(rows), TOPK])


def _unpack_step_meta(meta_flat: Any, t_b: int, s_b: int, p_b: int) -> Dict[str, Any]:
    return {k: meta_flat[a:b] for k, (a, b) in step_meta_layout(t_b, s_b, p_b).items() if k != "_total"}


def _pack_tok_meta(token_ids: Sequence[int], positions: Sequence[int], step: DsaStepMeta, t_b: int, *, uses_cp: bool, cp_size: int, cp_zigzag: bool) -> Any:
    import numpy as np

    arr, total = np.zeros((int(t_b), 4), np.int32), int(step.total_tokens)
    cu, seq_ids = np.asarray(step.cu_q_lens, np.int32), np.zeros((total,), np.int32)
    for s in range(int(step.num_seqs)):
        seq_ids[int(cu[s]) : int(cu[s + 1])] = s
    arr[:total, 0] = np.asarray(token_ids[:total], np.int32)
    arr[:total, 1] = np.asarray(positions[:total], np.int32)
    arr[:total, 2] = seq_ids
    arr[:total, 3] = 1
    return spmd_mesh.cp_shard_sequence(arr, cp_size, seq_axis=0, zigzag=True) if (uses_cp and cp_size > 1 and cp_zigzag) else arr


def _row_meta_from_step(t_len: int, seq_lens: Any, cu_q_lens: Any, jnp: Any) -> Tuple[Any, Any, Any]:
    tok = jnp.arange(t_len, dtype=jnp.int32)
    mem = (tok[:, None] >= cu_q_lens[None, :-1]) & (tok[:, None] < cu_q_lens[None, 1:])
    valid = jnp.any(mem, axis=1)
    seq_id = jnp.where(valid, jnp.argmax(mem, axis=1), jnp.int32(0)).astype(jnp.int32)
    pos = (tok + jnp.sum(jnp.where(mem, (seq_lens.astype(jnp.int32) - cu_q_lens[1:].astype(jnp.int32))[None, :], jnp.int32(0)), axis=1)).astype(jnp.int32)
    return seq_id, pos, valid


def _flat_write_dst(n_pg: int, ps: int, pos: Any, seq_id: Any, valid: Any, bt: Any, kv_lo: Any, ppr: Optional[int], jnp: Any) -> Any:
    raw_pg = bt[seq_id, jnp.clip(pos // ps, 0, int(bt.shape[1]) - 1)]
    rel_pg = raw_pg - kv_lo
    return jnp.where(valid & (raw_pg >= kv_lo) & (raw_pg < kv_lo + (n_pg if ppr is None else int(ppr))) & (rel_pg >= 0) & (rel_pg < n_pg), rel_pg * ps + jnp.clip(pos % ps, 0, ps - 1), jnp.int32(n_pg * ps))


def _write_mla_kv_jax(c_n: Any, c_r: Any, k_n: Any, k_r: Any, pos: Any, seq_id: Any, valid: Any, bt: Any, *, page_size: int, kv_lo: Any = 0, ppr: Optional[int] = None) -> Tuple[Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    n_pg, ps, t_n = int(c_n.shape[0]), int(page_size), int(k_n.shape[0])
    dst = _flat_write_dst(n_pg, ps, pos, seq_id, valid, bt, kv_lo, ppr, jnp)
    n_u32 = lax.bitcast_convert_type(lax.bitcast_convert_type(k_n, jnp.uint8).reshape(t_n, 128, 4), jnp.uint32)
    r_u8 = lax.bitcast_convert_type(k_r, jnp.uint8)
    r_u32 = lax.bitcast_convert_type(jnp.concatenate([r_u8, jnp.zeros((t_n, 128 - int(r_u8.shape[1])), jnp.uint8)], axis=-1).reshape(t_n, 32, 4), jnp.uint32)
    return c_n.reshape(n_pg * ps, 128).at[dst].set(n_u32, mode="drop").reshape(c_n.shape), c_r.reshape(n_pg * ps, 32).at[dst].set(r_u32, mode="drop").reshape(c_r.shape)


def _write_idx_kv_jax(c_idx: Any, k_rows: Any, pos: Any, seq_id: Any, valid: Any, bt: Any, *, page_size: int, kv_lo: Any = 0, ppr: Optional[int] = None) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    n_pg, ps, w = int(c_idx.shape[0]), int(page_size), int(c_idx.shape[-1])
    return c_idx.reshape(n_pg * ps, w).at[_flat_write_dst(n_pg, ps, pos, seq_id, valid, bt, kv_lo, ppr, jnp)].set(k_rows, mode="drop").reshape(c_idx.shape)


def _decode_mla_pages(nope_pg: Any, rope_pg: Any, *, rope_dim: int, k_scale: float) -> Tuple[Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    s_b, m_kv, ks = int(nope_pg.shape[0]), int(nope_pg.shape[1]) * int(nope_pg.shape[2]), jnp.float32(k_scale)
    k_lat = lax.bitcast_convert_type(lax.bitcast_convert_type(nope_pg, jnp.uint8).reshape(s_b, m_kv, 512), jnp.float8_e4m3fn).astype(jnp.float32) * ks
    k_rp = lax.bitcast_convert_type(lax.bitcast_convert_type(rope_pg, jnp.uint8).reshape(s_b, m_kv, 128)[:, :, : int(rope_dim)], jnp.float8_e4m3fn).astype(jnp.float32) * ks
    return k_lat, k_rp


def _indexer_topk_from_pages(iq_q: Any, iw_f: Any, idx_pg: Any, seq_lens: Any, q_pos: Any, q_seq: Any, q_valid: Any, *, head_dim: int, topk: int) -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    t_loc, s_b, w = int(iq_q.shape[0]), int(idx_pg.shape[0]), int(idx_pg.shape[-1])
    m_kv = int(idx_pg.shape[1]) * int(idx_pg.shape[2]) * int(idx_pg.shape[3])
    flat_p, q_f, iw_f32 = idx_pg.reshape(s_b, m_kv, w), iq_q.astype(jnp.float32), iw_f.astype(jnp.float32)
    scores = lax.fori_loop(0, s_b, lambda b, acc: jnp.where((q_seq == b)[:, None], mla_dsa.fast_indexer_scores(q_f, iw_f32, mla_dsa.decode_indexer_k_packed(flat_p[b], head_dim=head_dim, as_f32=True), use_tpu=False), acc), jnp.zeros((t_loc, m_kv), jnp.float32))
    s_idx, take = jnp.arange(m_kv, dtype=jnp.int32)[None, :], min(m_kv, int(topk))
    vis = q_valid[:, None] & (s_idx <= q_pos[:, None]) & (s_idx < seq_lens[q_seq][:, None])
    top_i = jnp.argsort(-jnp.where(vis, scores, -jnp.inf), axis=-1, stable=True)[:, :take]
    out = jnp.where(jnp.take_along_axis(vis, top_i, axis=-1), top_i.astype(jnp.int32), jnp.int32(-1))
    return out if take == int(topk) else jnp.concatenate([out, jnp.full((t_loc, int(topk) - take), -1, jnp.int32)], axis=-1)


def _mla_block_attn_chunk(q_abs: Any, q_rp: Any, k_lat_s: Any, k_rp_s: Any, kv_pos: Any, seq_lens: Any, q_pos: Any, q_seq: Any, q_valid: Any, topk_mask: Any, *, sm_scale: float) -> Tuple[Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    t_loc, n_h, d_lat, s_b = int(q_abs.shape[0]), int(q_abs.shape[1]), int(q_abs.shape[2]), int(k_lat_s.shape[0])
    qa_f, qr_f = q_abs.astype(jnp.float32), q_rp.astype(jnp.float32)

    def _sb(b: Any, carry: Tuple[Any, Any]) -> Tuple[Any, Any]:
        ao, al = carry
        logits = (jnp.einsum("thd,md->thm", qa_f, k_lat_s[b]) + jnp.einsum("thr,mr->thm", qr_f, k_rp_s[b])) * jnp.float32(sm_scale)
        vis = q_valid[:, None] & (q_seq == b)[:, None] & (kv_pos[None, :] <= q_pos[:, None]) & (kv_pos[None, :] < seq_lens[b]) & topk_mask
        lm = jnp.where(vis[:, None, :], logits, -jnp.inf)
        mv = jnp.max(lm, axis=-1)
        ms = jnp.where(jnp.isinf(mv), jnp.float32(0.0), mv)
        pv = jnp.where(vis[:, None, :], jnp.exp(lm - ms[..., None]), jnp.float32(0.0))
        ls = jnp.sum(pv, axis=-1)
        sel = q_seq == b
        out_b = jnp.einsum("thm,md->thd", pv, k_lat_s[b]) / jnp.where(ls > 0.0, ls, jnp.float32(1.0))[..., None]
        lse_b = jnp.where(ls > 0.0, ms + jnp.log(jnp.maximum(ls, jnp.float32(1e-38))), -jnp.inf)
        return jnp.where(sel[:, None, None], out_b, ao), jnp.where(sel[:, None], lse_b, al)

    return lax.fori_loop(0, s_b, _sb, (jnp.zeros((t_loc, n_h, d_lat), jnp.float32), jnp.full((t_loc, n_h), -jnp.inf, jnp.float32)))


def _mla_attn_from_pages(q_abs: Any, q_rp: Any, nope_pg: Any, rope_pg: Any, topk_idx: Any, seq_lens: Any, q_pos: Any, q_seq: Any, q_valid: Any, *, rope_dim: int, sm_scale: float, k_scale: float, cp_axis: Optional[str] = None, cp_size: int = 1, cp_method: str = "allgather") -> Any:
    _, lax, jnp = sbind.require_worker_jax()
    k_lat, k_rp = _decode_mla_pages(nope_pg, rope_pg, rope_dim=rope_dim, k_scale=k_scale)
    t_loc, n_h, d_lat, m_kv = int(q_abs.shape[0]), int(q_abs.shape[1]), int(q_abs.shape[2]), int(k_lat.shape[1])
    tk_mask = jnp.zeros((t_loc, m_kv + 1), jnp.bool_).at[jnp.arange(t_loc, dtype=jnp.int32)[:, None], jnp.where((topk_idx >= 0) & (topk_idx < m_kv), topk_idx, m_kv)].set(True)[:, :m_kv]
    if cp_axis is not None and int(cp_size) > 1 and cp_method == "ring" and (m_kv % int(cp_size) == 0):
        cp, m_c = int(cp_size), m_kv // int(cp_size)
        start, perm = lax.axis_index(cp_axis) * jnp.int32(m_c), [(i, (i + 1) % cp) for i in range(cp)]
        c_kl = lax.dynamic_slice(k_lat, (0, start, 0), (int(k_lat.shape[0]), m_c, d_lat))
        c_kr = lax.dynamic_slice(k_rp, (0, start, 0), (int(k_rp.shape[0]), m_c, int(rope_dim)))
        c_pos = start + jnp.arange(m_c, dtype=jnp.int32)

        def _rb(_s: Any, c: Tuple[Any, ...]) -> Tuple[Any, ...]:
            ao, al, ckl, ckr, cpos = c
            bo, bl = _mla_block_attn_chunk(q_abs, q_rp, ckl, ckr, cpos, seq_lens, q_pos, q_seq, q_valid, lax.dynamic_slice(tk_mask, (0, cpos[0]), (t_loc, m_c)), sm_scale=sm_scale)
            return (*spmd_mesh.merge_attn_states_jax(ao, al, bo, bl), *lax.ppermute((ckl, ckr, cpos), axis_name=cp_axis, perm=perm))

        return lax.fori_loop(0, cp, _rb, (jnp.zeros((t_loc, n_h, d_lat), jnp.float32), jnp.full((t_loc, n_h), -jnp.inf, jnp.float32), c_kl, c_kr, c_pos))[0]
    return _mla_block_attn_chunk(q_abs, q_rp, k_lat, k_rp, jnp.arange(m_kv, dtype=jnp.int32), seq_lens, q_pos, q_seq, q_valid, tk_mask, sm_scale=sm_scale)[0]


class _PureJaxStageDsa:
    def __init__(self, geom: Glm53Geometry) -> None:
        self.geom = geom

    def kv_append_indexer(self, cache_kv: Any, k_rows: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        del dist
        s_b = int(seq_lens.shape[0])
        seq_id, pos, valid = _row_meta_from_step(int(k_rows.shape[0]), seq_lens, cu_q_lens, sbind.require_worker_jax()[2])
        return _write_idx_kv_jax(cache_kv, k_rows, pos, seq_id, valid, page_indices.reshape(s_b, int(page_indices.shape[0]) // s_b), page_size=PAGE_SIZE)

    def streamindex_topk(self, q: Any, weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Any:
        return mla_dsa.mla_sparse_topk_select(use_tpu=False, q=q, indexer_weights=weights, cache_kv=cache_kv, seq_lens=seq_lens, page_indices=page_indices, cu_q_lens=cu_q_lens, distribution=dist, k=TOPK, page_size=PAGE_SIZE)

    def mla_kv_update(self, k_n: Any, k_r: Any, c_n: Any, c_r: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, dist: Any) -> Tuple[Any, Any]:
        del dist
        s_b = int(seq_lens.shape[0])
        seq_id, pos, valid = _row_meta_from_step(int(k_n.shape[0]), seq_lens, cu_q_lens, sbind.require_worker_jax()[2])
        return _write_mla_kv_jax(c_n, c_r, k_n, k_r, pos, seq_id, valid, page_indices.reshape(s_b, int(page_indices.shape[0]) // s_b), page_size=PAGE_SIZE)

    def mla_attention(self, q_n: Any, q_r: Any, c_n: Any, c_r: Any, topk_i: Any, page_indices: Any, cu_q_lens: Any, dist: Any, *, sm_scale: float, k_scale: float = 1.0, seq_lens: Any = None) -> Any:
        del dist
        s_b = int(seq_lens.shape[0])
        bt = page_indices.reshape(s_b, int(page_indices.shape[0]) // s_b)
        seq_id, pos, valid = _row_meta_from_step(int(q_n.shape[0]), seq_lens, cu_q_lens, sbind.require_worker_jax()[2])
        return _mla_attn_from_pages(q_n, q_r, mla_dsa.mla_cp_gather_kv(pool=c_n, page_indices=bt), mla_dsa.mla_cp_gather_kv(pool=c_r, page_indices=bt), topk_i, seq_lens, pos, seq_id, valid, rope_dim=self.geom.rope, sm_scale=sm_scale, k_scale=k_scale)


def _lin(x: Any, w: Any, ws: Optional[Any], *, use_tpu: bool, parity: bool) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    if use_tpu and ws is not None and (out := linear.quantized_linear_tpu(x, w, ws)) is not None:
        return out
    dt = jnp.bfloat16 if use_tpu else jnp.float32
    if use_tpu:
        return linear.bf16_dot(x.astype(dt), w.astype(dt), transpose_rhs=True, out_dtype=jnp.bfloat16)
    return norms.pin_bf16(jnp.matmul(x.astype(dt), w.astype(dt).T), parity)


def _dequant_local_expert(w: Any, ws: Optional[Any], jnp: Any) -> Any:
    if ws is None:
        return w.astype(jnp.float32)
    if w.dtype == jnp.uint8 and ws.dtype == jnp.uint8:
        return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=True, transposed_kn=False, out_dtype=jnp.float32)
    return w.astype(jnp.float32) * ws.astype(jnp.float32)


def eval_ep_moe(h_local: Any, topk_w: Any, topk_ids: Any, w13: Any, w13_s: Optional[Any], w2: Any, w2_s: Optional[Any], *, ep_axis: Any, ep_size: int, p_axis: Optional[str] = None, p_size: int = 1, tp_axis: Optional[str] = None, tp_size: int = 1, is_decode: bool = False, use_tpu: bool = False, parity: bool = True) -> Any:
    del p_size
    _, lax, jnp = sbind.require_worker_jax()
    e_loc = int(w13.shape[0])
    if use_tpu and type(ep_axis) is str:
        if is_decode:
            return ep_moe.ep_moe_w4a8_decode_sc(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if w13.dtype != jnp.float8_e4m3fn and w13_s is not None:
            return ep_moe.w4a8_ep_moe_prefill_dispatch(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if w13.dtype == jnp.float8_e4m3fn and w13_s is not None:
            return ep_moe.fp8_ep_moe_prefill_ragged(jnp, lax, h_local, topk_w, topk_ids, w13, w2, w13_s, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, w13_s, w2_s, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size))

    def _local_fori(h_full: Any, wts_f: Any, ids_f: Any, ep_rank: Any) -> Any:
        exp_start, hf = ep_rank.astype(jnp.int32) * jnp.int32(e_loc), h_full.astype(jnp.float32)

        def _body(e: Any, acc: Any) -> Any:
            mask = ids_f == (exp_start + e)

            def _hit(_: None) -> Any:
                gu = hf @ _dequant_local_expert(w13[e], None if w13_s is None else w13_s[e], jnp).T
                half = int(gu.shape[-1]) // 2
                y = norms.pin_bf16((norms.silu(gu[:, :half], pin=parity) * gu[:, half:]) @ _dequant_local_expert(w2[e], None if w2_s is None else w2_s[e], jnp).T, parity)
                return acc + y * jnp.sum(jnp.where(mask, wts_f.astype(jnp.float32), jnp.float32(0.0)), axis=-1, keepdims=True)

            return lax.cond(jnp.any(mask), _hit, lambda _: acc, operand=None)

        return lax.fori_loop(0, e_loc, _body, jnp.zeros(hf.shape, jnp.float32))

    if int(ep_size) <= 1 or ep_axis is None:
        return _local_fori(h_local, topk_w, topk_ids, jnp.int32(0)).astype(h_local.dtype)
    if type(ep_axis) is tuple and p_axis is not None and tp_axis is not None:
        ep_r = lax.axis_index(p_axis) * jnp.int32(tp_size) + lax.axis_index(tp_axis)
        return lax.psum_scatter(lax.psum(_local_fori(lax.all_gather(h_local, p_axis, axis=0, tiled=True), lax.all_gather(topk_w, p_axis, axis=0, tiled=True), lax.all_gather(topk_ids, p_axis, axis=0, tiled=True), ep_r), tp_axis), p_axis, scatter_dimension=0, tiled=True).astype(h_local.dtype)
    if tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis:
        return lax.psum(_local_fori(h_local, topk_w, topk_ids, lax.axis_index(ep_axis)), ep_axis).astype(h_local.dtype)
    return spmd_mesh.ep_moe_allgather_psum_scatter(h_local, topk_w, topk_ids, _local_fori, ep_axis).astype(h_local.dtype)


def _indexer_proj(h_norm: Any, q_c: Any, iw: Mapping[str, Any], cos: Any, sin: Any, geom: Glm53Geometry, *, use_tpu: bool, parity: bool) -> Tuple[Any, Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    t_loc, pin_c = int(h_norm.shape[0]), (parity and not use_tpu)
    iq = _lin(q_c, iw["idx_wq_b"], iw.get("idx_wq_b_s"), use_tpu=use_tpu, parity=parity).reshape(t_loc, geom.indexer_heads, geom.indexer_head_dim)
    iq = jnp.concatenate([rope.apply_rope(iq[:, :, : geom.rope], cos, sin, interleaved=True, pin=pin_c), iq[:, :, geom.rope :]], axis=-1)
    ik_raw = norms.layer_norm(_lin(h_norm, iw["idx_wk"], iw.get("idx_wk_s"), use_tpu=use_tpu, parity=parity), iw["idx_kn_w"], iw["idx_kn_b"], eps=1e-6, pin=parity)
    ik = jnp.concatenate([rope.apply_rope(ik_raw[:, None, : geom.rope], cos, sin, interleaved=True, pin=pin_c)[:, 0, :], ik_raw[:, geom.rope :]], axis=-1)
    iq_q, iq_sc = mla_dsa.quantize_indexer_q(iq)
    iw_f = mla_dsa.fold_indexer_weights(_lin(h_norm.astype(jnp.float32), iw["idx_wp"], None, use_tpu=False, parity=parity), iq_sc, geom.indexer_head_dim ** -0.5, geom.indexer_heads, parity=parity)
    return iq_q, iw_f, mla_dsa.pack_indexer_k_rows(ik, geom.indexer_head_dim)


def run_layer_core(x: Any, lw: Mapping[str, Any], iw: Optional[Mapping[str, Any]], mla_n: Any, mla_r: Any, idx_p: Optional[Any], topk_buf: Any, *, has_idx: bool, is_moe: bool, eval_ep_moe_fn: Callable[..., Any], geom: Glm53Geometry, dsa: Any, tok_pos: Any, tok_seq: Any, tok_valid: Any, seq_lens: Any, q_lens: Any, cu_q_lens: Any, page_indices: Any, dist: Any, s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, is_decode: bool, tp_axis: Optional[str], tp_size: int, ep_axis: Any, ep_size: int, p_axis: Optional[str], p_size: int, kv_axis: Optional[str], ppr: int, cp_method: str, fake_uniform: bool = False, moe_layer_idx: Any = 0, moe_num_layers: int = 1) -> Tuple[Any, Any, Any, Optional[Any], Any]:
    del moe_layer_idx, moe_num_layers
    _, lax, jnp = sbind.require_worker_jax()
    t_loc, n_h_loc, pin_c = int(x.shape[0]), geom.n_heads // max(1, int(tp_size)), (parity and not use_tpu)
    h_norm = norms.rms_norm(x, lw["in_norm"], geom.rms_norm_eps, pin=parity, out_dtype=(jnp.bfloat16 if use_tpu else jnp.float32))
    cos, sin = rope.rope_cos_sin(tok_pos, geom.rope, theta=geom.rope_theta, out_dtype=jnp.float32)
    q_c = norms.rms_norm(_lin(h_norm, lw["q_a"], lw.get("q_a_s"), use_tpu=use_tpu, parity=parity), lw["q_a_norm"], geom.rms_norm_eps, pin=parity)
    q_all = _lin(q_c, lw["q_b"], lw.get("q_b_s"), use_tpu=use_tpu, parity=parity).reshape(t_loc, n_h_loc, geom.nope + geom.rope)
    q_rp = rope.apply_rope(q_all[:, :, geom.nope :], cos, sin, interleaved=True, pin=pin_c)
    q_abs = linear.head_proj(q_all[:, :, : geom.nope], ((lw["w_uk"], lw["w_uk_s"]) if lw.get("w_uk_s") is not None else lw["w_uk"]), parity=parity, use_tpu=use_tpu)
    kv_all = _lin(h_norm, lw["kv_a"], lw.get("kv_a_s"), use_tpu=use_tpu, parity=parity)
    k_n_f8, k_r_f8 = mla_dsa.quantize_mla_kv(norms.rms_norm(kv_all[:, : geom.kv_lora], lw["kv_a_norm"], geom.rms_norm_eps, pin=parity), rope.apply_rope(kv_all[:, geom.kv_lora :][:, None, :], cos, sin, interleaved=True, pin=pin_c)[:, 0, :], k_scale)
    bt_full, new_idx_p = page_indices.reshape(s_b, p_b), idx_p
    is_cp = (not is_decode) and (p_axis == spmd_mesh.AXIS_CP) and (p_size > 1)
    is_dp = is_decode and (p_axis == spmd_mesh.AXIS_DP) and (p_size > 1)
    idx_trip = _indexer_proj(h_norm, q_c, iw, cos, sin, geom, use_tpu=use_tpu, parity=parity) if (has_idx and iw is not None and idx_p is not None) else None
    if is_dp:
        s_loc, dp_r = s_b // p_size, lax.axis_index(p_axis)
        s_off = dp_r * jnp.int32(s_loc)
        sl_l = lax.dynamic_slice(seq_lens, (s_off,), (s_loc,))
        ql_l = lax.dynamic_slice(q_lens, (s_off,), (s_loc,))
        cu_raw = lax.dynamic_slice(cu_q_lens, (s_off,), (s_loc + 1,))
        bt_l = lax.dynamic_slice(bt_full, (s_off, 0), (s_loc, p_b))
        cu_l, kv_lo = cu_raw - cu_raw[0], ((dp_r * jnp.int32(ppr)) if kv_axis is not None else jnp.int32(0))
        pi_e = jnp.where((bt_l >= kv_lo) & (bt_l < kv_lo + ppr), bt_l - kv_lo, jnp.int32(OOB_PAGE)) if kv_axis is not None else bt_l
        n_act = jnp.sum((ql_l > 0).astype(jnp.int32))
        d_l = jnp.stack([jnp.sum((ql_l == 1).astype(jnp.int32)), n_act, n_act]).astype(jnp.int32)
        if kv_axis is None:
            all_pos, all_seq, all_val = lax.all_gather(tok_pos, p_axis, axis=0, tiled=True), lax.all_gather(tok_seq, p_axis, axis=0, tiled=True), lax.all_gather(tok_valid, p_axis, axis=0, tiled=True)
            new_mn, new_mr = _write_mla_kv_jax(mla_n, mla_r, lax.all_gather(k_n_f8, p_axis, axis=0, tiled=True), lax.all_gather(k_r_f8, p_axis, axis=0, tiled=True), all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE)
        else:
            new_mn, new_mr = dsa.mla_kv_update(k_n_f8, k_r_f8, mla_n, mla_r, sl_l, pi_e.reshape(-1), cu_l, d_l)
        if idx_trip is not None:
            iq_q, iw_f, ik_rows = idx_trip
            new_idx_p = _write_idx_kv_jax(idx_p, lax.all_gather(ik_rows, p_axis, axis=0, tiled=True), all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE) if kv_axis is None else dsa.kv_append_indexer(idx_p, ik_rows, sl_l, pi_e.reshape(-1), cu_l, d_l)
            topk_buf = dsa.streamindex_topk(iq_q, iw_f, new_idx_p, sl_l, pi_e.reshape(-1), cu_l, d_l)
        attn_out = dsa.mla_attention(q_abs, q_rp, new_mn, new_mr, topk_buf, pi_e.reshape(-1), cu_l, d_l, sm_scale=geom.mla_sm_scale, k_scale=k_scale, seq_lens=sl_l)
    elif is_cp or kv_axis is not None:
        ag = lambda a: lax.all_gather(a, p_axis, axis=0, tiled=True) if is_cp else a
        all_kn, all_kr, all_pos, all_seq, all_val = ag(k_n_f8), ag(k_r_f8), ag(tok_pos), ag(tok_seq), ag(tok_valid)
        kv_lo = (lax.axis_index(kv_axis) * jnp.int32(ppr)) if kv_axis is not None else jnp.int32(0)
        eff_ppr = ppr if kv_axis is not None else None
        new_mn, new_mr = _write_mla_kv_jax(mla_n, mla_r, all_kn, all_kr, all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE, kv_lo=kv_lo, ppr=eff_ppr)
        if idx_trip is not None:
            iq_q, iw_f, ik_rows = idx_trip
            new_idx_p = _write_idx_kv_jax(idx_p, ag(ik_rows), all_pos, all_seq, all_val, bt_full, page_size=PAGE_SIZE, kv_lo=kv_lo, ppr=eff_ppr)
            topk_buf = _indexer_topk_from_pages(iq_q, iw_f, mla_dsa.mla_cp_gather_kv(pool=new_idx_p, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr), seq_lens, tok_pos, tok_seq, tok_valid, head_dim=geom.indexer_head_dim, topk=TOPK)
        attn_out = _mla_attn_from_pages(q_abs, q_rp, mla_dsa.mla_cp_gather_kv(pool=new_mn, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr), mla_dsa.mla_cp_gather_kv(pool=new_mr, page_indices=bt_full, kv_axis=kv_axis, ppr=ppr), topk_buf, seq_lens, tok_pos, tok_seq, tok_valid, rope_dim=geom.rope, sm_scale=geom.mla_sm_scale, k_scale=k_scale, cp_axis=(p_axis if is_cp else None), cp_size=(p_size if is_cp else 1), cp_method=cp_method)
    else:
        new_mn, new_mr = dsa.mla_kv_update(k_n_f8, k_r_f8, mla_n, mla_r, seq_lens, page_indices, cu_q_lens, dist)
        if idx_trip is not None:
            iq_q, iw_f, ik_rows = idx_trip
            new_idx_p = dsa.kv_append_indexer(idx_p, ik_rows, seq_lens, page_indices, cu_q_lens, dist)
            topk_buf = dsa.streamindex_topk(iq_q, iw_f, new_idx_p, seq_lens, page_indices, cu_q_lens, dist)
        attn_out = dsa.mla_attention(q_abs, q_rp, new_mn, new_mr, topk_buf, page_indices, cu_q_lens, dist, sm_scale=geom.mla_sm_scale, k_scale=k_scale, seq_lens=seq_lens)
    o_out = _lin(linear.head_proj(attn_out, ((lw["w_uv"], lw["w_uv_s"]) if lw.get("w_uv_s") is not None else lw["w_uv"]), parity=parity, use_tpu=use_tpu).reshape(t_loc, n_h_loc * geom.v_head), lw["o_proj"], lw.get("o_proj_s"), use_tpu=use_tpu, parity=parity)
    if tp_axis is not None and tp_size > 1:
        o_out = lax.psum(o_out, tp_axis)
    x = norms.pin_bf16(x.astype(jnp.float32) + o_out.astype(jnp.float32), pin_c).astype(x.dtype)
    h2 = norms.rms_norm(x, lw["post_norm"], geom.rms_norm_eps, pin=parity, out_dtype=(jnp.bfloat16 if use_tpu else jnp.float32))
    g_k, u_k, d_k = ("sh_gate", "sh_up", "sh_down") if is_moe else ("gate", "up", "down")
    ffn = _lin(norms.silu(_lin(h2, lw[g_k], lw.get(f"{g_k}_s"), use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h2, lw[u_k], lw.get(f"{u_k}_s"), use_tpu=use_tpu, parity=parity), lw[d_k], lw.get(f"{d_k}_s"), use_tpu=use_tpu, parity=parity)
    if tp_axis is not None and tp_size > 1:
        ffn = lax.psum(ffn, tp_axis)
    if is_moe:
        if fake_uniform:
            tk_ids = jnp.broadcast_to(jnp.arange(geom.topk, dtype=jnp.int32)[None, :], (t_loc, geom.topk))
            tk_w = jnp.full((t_loc, geom.topk), jnp.float32(geom.routed_scaling_factor / geom.topk), jnp.float32)
        else:
            tk_ids, tk_w = router.route_noaux_bias_topk(h2.astype(jnp.float32), lw["router_w"], lw["router_b"], topk=geom.topk, route_scale=geom.routed_scaling_factor, score_func="sigmoid", norm_topk_prob=True, pin=pin_c, return_ids_first=True)
        ffn = ffn.astype(jnp.float32) + eval_ep_moe_fn(h2, tk_w, tk_ids, lw["w13"], lw.get("w13_s"), lw["w2"], lw.get("w2_s"), ep_axis=ep_axis, ep_size=ep_size, p_axis=p_axis, p_size=p_size, tp_axis=tp_axis, tp_size=tp_size, is_decode=is_decode, use_tpu=use_tpu, parity=parity).astype(jnp.float32)
    return norms.pin_bf16(x.astype(jnp.float32) + ffn.astype(jnp.float32), pin_c).astype(x.dtype), new_mn, new_mr, new_idx_p, topk_buf


def rebind_array(arr: Any, mesh: Any, spec: Any) -> Any:
    return spmd_mesh.zero_copy_mesh_alias(arr, mesh, tuple(spec))


def fetch_wire_and_probe(h_dev: Any, probe: Any, total: int, idx_t: Optional[Tuple[int, ...]] = None) -> Tuple[Tuple[bytes, str, List[int]], bool]:
    import numpy as np

    host_h, host_ok = sbind.require_worker_jax()[0].device_get((h_dev[list(idx_t)] if idx_t is not None else h_dev[: int(total)], probe))
    return bf16_wire.hidden_to_wire(bf16_wire.as_bf16_u16(host_h), int(host_h.shape[0])), bool(np.asarray(host_ok).all())


def resolve_aux_capture_layers(cfg: Optional[Mapping[str, Any]], layer_plan: Glm53LayerPlan, *, is_last_stage: bool) -> Tuple[int, ...]:
    if (raw := None if cfg is None else cfg.get("aux_hidden_layer_ids")) is not None:
        if len(ids := tuple(int(x) for x in raw)) > 1:
            raise ValueError(f"aux_hidden_layer_ids must have <= 1 layer for GLM-5.3, got {ids}")
        return ids
    b = layer_plan.backbone_layers()
    return (int(b[-1]),) if (is_last_stage and b) else ()


def _unwrap_wire(val: Any, rows: int, width: int, *, as_i32: bool = False) -> Any:
    import numpy as np

    if type(val) is tuple and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
        raw, dt, shp = val
        if as_i32:
            return np.frombuffer(bytes(raw), np.int32).reshape(tuple(shp))[:rows, :width].copy()
        if dt == "bfloat16":
            return bf16_wire.bf16_u16_to_f32(np.frombuffer(bytes(raw), np.uint16).reshape(tuple(shp)))[:rows, :width]
        return np.frombuffer(bytes(raw), np.float32).reshape(tuple(shp))[:rows, :width].copy()
    return np.asarray(val, dtype=(np.int32 if as_i32 else np.float32))[:rows, :width]


def _dp_migrate_step(step: DsaStepMeta, s_b: int, plan: Glm53SpmdPlan, num_mla_blocks: int, l2p: Dict[int, int]) -> Tuple[DsaStepMeta, List[Tuple[int, int]], int]:
    import numpy as np

    ppr, n_seq = int(num_mla_blocks) // plan.dp_size, int(step.num_seqs)
    res_t, copies = build_dp_migration_plan(np.asarray(step.page_indices, np.int32).reshape(n_seq, int(step.pages_per_seq)).tolist(), list(range(n_seq)), s_b, plan.dp_size, ppr, l2p)
    return DsaStepMeta(step.seq_lens, step.q_lens, step.cu_q_lens, np.asarray(res_t, np.int32).reshape(-1), n_seq, int(step.total_tokens), int(step.pages_per_seq), step.distribution, step.kv_lens, step.page_size), copies, ppr


class Glm53SpmdTrunkController:
    def __init__(self, runner: Any, jcfg: Mapping[str, Any], plan: Glm53SpmdPlan) -> None:
        self._runner, self.plan, self.geometry, self.layer_plan = runner, plan, runner.geometry, runner.layer_plan
        self.is_first_stage, self.is_last_stage = bool(self.layer_plan.stage_first), bool(self.layer_plan.stage_last)
        self.k_scale, self.k_scale_policy, self.parity = float(jcfg.get("k_scale", 1.0)), str(jcfg.get("k_scale_policy", "static")), bool(jcfg.get("parity", True))
        self.aux_layers = resolve_aux_capture_layers(runner.config, self.layer_plan, is_last_stage=self.is_last_stage)
        self.fake_uniform = fake_uniform_routing_enabled(runner.config)
        self._built = self._use_tpu = False
        self._dsa = self._exec = self._kv_phase = self._layer_exec = None
        self._meshes: Dict[str, Any] = {}
        self._jw_by_phase: Dict[str, Dict[str, Any]] = {}
        self._jw_pspecs: Dict[str, Dict[str, Any]] = {}
        self._kv_mig_cache: Dict[Any, Any] = {}
        self._logical_to_phys_dp: Dict[int, int] = {}
        self._jitted: Dict[Any, Any] = {}
        self._aot = aot_compile.AotDispatcher() if plan.aot_dispatch else None
        self._backbone: Tuple[int, ...] = ()
        self._layer_groups: Tuple[layer_compile.LayerGroupSpec, ...] = ()

    @property
    def layer_exec(self) -> Optional[layer_compile.CompiledLayerExecutor]:
        return self._layer_exec

    def _shard_kv_pools(self, phase: str, *, rebind: bool = False) -> None:
        jax, _, _ = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        mesh, pools = self._meshes[phase], self._runner.kv_pools
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        sh_mn, sh_mr, sh_idx = NamedSharding(mesh, mn_sp), NamedSharding(mesh, mr_sp), NamedSharding(mesh, idx_sp)
        put = (lambda a, sp_, _sh: rebind_array(a, mesh, sp_)) if rebind else (lambda a, _sp, sh_: jax.device_put(a, sh_))
        for l in self._backbone:
            mn, mr = pools.mla_pair(l)
            pools.replace_mla(l, put(mn, mn_sp, sh_mn), put(mr, mr_sp, sh_mr))
        for l in self.layer_plan.active_full_indexer_layers():
            pools.replace_indexer(l, put(pools.indexer_row(l), idx_sp, sh_idx))

    def build(self) -> None:
        if self._built:
            return
        jax, _, _ = sbind.require_worker_jax()
        self._use_tpu, self._dsa, self._exec, self._meshes = _init_spmd_ctx(self._runner, self.plan)
        self._jitted = self._exec._step_fns
        if self._aot is None:
            self._aot = self._exec.aot
        self._layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=self._aot, label="glm53")
        self._backbone = tuple(self.layer_plan.backbone_layers())
        sigs = tuple((bool(self.layer_plan.is_moe(l)), bool(self.layer_plan.is_full_indexer(l))) for l in self._backbone)
        self._layer_groups = layer_compile.plan_layer_groups(sigs)
        self._jw_by_phase, self._jw_pspecs = _build_per_layer_jw_phases(build_jax_weights(self._runner.weights, self.layer_plan, use_tpu=self._use_tpu), self.layer_plan, self.plan, self._meshes, use_tpu=self._use_tpu)
        init_phase = "decode" if (self.plan.uses_dp and not self.plan.uses_cp) else "prefill"
        self._shard_kv_pools(init_phase, rebind=False)
        self._kv_phase = init_phase
        self._runner._spmd_kv_invalidate = self.invalidate_kv_phase
        self._built = True

    def invalidate_kv_phase(self) -> None:
        self._kv_phase = None

    def invalidate_dp_blocks(self, block_ids: Sequence[int]) -> None:
        for b in block_ids:
            self._logical_to_phys_dp.pop(int(b), None)

    def _ensure_pool_phase(self, phase: str) -> None:
        if self._kv_phase is None:
            self._shard_kv_pools(phase, rebind=False)
            self._kv_phase = phase
        elif self._kv_phase != phase:
            self._shard_kv_pools(phase, rebind=True)
            self._kv_phase = phase

    def _migrate_dp_pages_native(self, copies: Sequence[Tuple[int, int]], mesh: Any) -> None:
        if not copies:
            return
        jax, _, jnp = sbind.require_worker_jax()
        from jax.sharding import NamedSharding

        s_i = jnp.asarray([s for s, _ in copies], jnp.int32)
        d_i = jnp.asarray([d for _, d in copies], jnp.int32)
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, "decode")
        pools = self._runner.kv_pools

        def _cp(arr: Any, sp_: Any, tag: str) -> Any:
            sh = NamedSharding(mesh, sp_)
            fn = self._kv_mig_cache.get((tag, sh)) or self._kv_mig_cache.setdefault((tag, sh), aot_compile.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, s, d: a.at[d].set(a[s])))
            return fn(arr, s_i, d_i)

        for l in self._backbone:
            mn, mr = pools.mla_pair(l)
            pools.replace_mla(l, _cp(mn, mn_sp, "mn1"), _cp(mr, mr_sp, "mr1"))
        for l in self.layer_plan.active_full_indexer_layers():
            pools.replace_indexer(l, _cp(pools.indexer_row(l), idx_sp, "idx1"))

    def _ensure_topk_rows(self, t_b: int, *, phase: str = "prefill") -> Any:
        jax, _, jnp = sbind.require_worker_jax()
        mesh = self._meshes[phase]
        p_ax = spmd_mesh.AXIS_CP if phase == "prefill" else spmd_mesh.AXIS_DP
        sh = spmd_mesh.make_sharding(mesh, (p_ax, None) if int(mesh.shape[p_ax]) > 1 else ())
        arr = self._runner.topk_buffer.array
        if arr is None or int(arr.shape[0]) != int(t_b):
            arr = jax.device_put(jnp.full((int(t_b), TOPK), -1, jnp.int32), sh)
            self._runner.topk_buffer.replace(arr)
            return arr
        return jax.device_put(arr, sh)

    def forward_device(self, token_ids: Sequence[int], positions: Sequence[int], step: DsaStepMeta, *, mode: str = "prefill", capture_aux_hidden: bool = False, future_map: Any = None, hidden_in: Any = None, stage_carry_in: Any = None, slot_indices: Optional[Sequence[int]] = None) -> Tuple[Any, Any, Any, Any]:
        del slot_indices
        import numpy as np
        from jax.sharding import PartitionSpec as P

        jax, _, jnp = sbind.require_worker_jax()
        if not self._built:
            self.build()
        assert self._layer_exec is not None
        phase = "decode" if str(mode).lower() == "decode" else "prefill"
        total, n_seq = int(step.total_tokens), int(step.num_seqs)
        t_b, s_b, p_b = self.plan.bucket_decode_shape(n_seq, int(step.pages_per_seq)) if phase == "decode" else self.plan.bucket_prefill_shape(total, n_seq, int(step.pages_per_seq))
        mesh = self._meshes[phase]
        is_pf, p_ax, p_sz, tp_ax, tp_sz, ep_ax, ep_sz, kv_ax = _phase_axes(self.plan, mesh, phase)
        self._ensure_pool_phase(phase)
        eff_step, total_pages = step, int(self._runner.num_blocks[TAG_MLA_KV])
        ppr = (total_pages // p_sz) if kv_ax is not None else total_pages
        if phase == "prefill" and self._logical_to_phys_dp:
            self.invalidate_dp_blocks([int(b) for b in np.asarray(step.page_indices, np.int32).reshape(-1) if 0 <= int(b) < total_pages])
        if phase == "decode" and self.plan.uses_dp and self.plan.kv_layout == spmd_mesh.KV_LAYOUT_PAGE_SHARDED:
            eff_step, copies, _ = _dp_migrate_step(step, s_b, self.plan, total_pages, self._logical_to_phys_dp)
            if copies:
                self._migrate_dp_pages_native(copies, mesh)
        uses_cp = phase == "prefill" and p_sz > 1
        rep_s = spmd_mesh.make_sharding(mesh, ())
        tok_s = spmd_mesh.make_sharding(mesh, (p_ax, None) if p_sz > 1 else ())
        tok_sp = P(p_ax, None) if p_sz > 1 else P()
        mn_sp, mr_sp, idx_sp = build_pool_pspecs(self.plan, phase)
        meta_d = jax.device_put(pack_step_meta(t_b, s_b, p_b, eff_step, token_ids, positions), rep_s)
        tok_d = jax.device_put(_pack_tok_meta(token_ids, positions, eff_step, t_b, uses_cp=uses_cp, cp_size=p_sz, cp_zigzag=self.plan.cp_zigzag), tok_s)
        has_aux = bool(capture_aux_hidden and self.aux_layers)
        use_fmap = future_map is not None
        need_unzig = is_pf and p_sz > 1 and self.plan.cp_zigzag
        jw_p, jw_sp, pools, geom, parity, use_tpu = self._jw_by_phase[phase], self._jw_pspecs[phase], self._runner.kv_pools, self.geometry, self.parity, self._use_tpu
        lex, tk_a = self._layer_exec, self._ensure_topk_rows(t_b, phase=phase)
        emb_w = jw_p["embed"] if jw_p.get("embed") is not None else jax.device_put(jnp.zeros((1, geom.hidden), jnp.bfloat16 if use_tpu else jnp.float32), rep_s)
        fn_w = jw_p["final_norm"] if jw_p.get("final_norm") is not None else jax.device_put(jnp.ones((geom.hidden,), jnp.float32), rep_s)
        emb_key = ("embed", phase, t_b, self.is_first_stage, use_fmap)
        if self.is_first_stage:
            fmap_d = jax.device_put(future_map, rep_s) if use_fmap else None
            emb_head: Tuple[Any, ...] = (tok_d, tk_a, fmap_d) if use_fmap else (tok_d, tk_a)

            def _build_emb() -> Callable[..., Any]:
                in_sp = (tok_sp, tok_sp, P(), P()) if use_fmap else (tok_sp, tok_sp, P())

                def _eb(*a: Any) -> Tuple[Any, Any]:
                    tm, tk_i = a[0], a[1]
                    fm, ew = (a[2], a[3]) if use_fmap else (None, a[2])
                    tids = async_chain.resolve_future_token_ids(tm[:, 0], fm) if use_fmap else tm[:, 0]
                    return norms.pin_bf16(ew[jnp.clip(tids, 0, geom.vocab - 1)], parity and not use_tpu), tk_i

                return spmd_mesh.shard_map_compat(jax, _eb, mesh=mesh, in_specs=in_sp, out_specs=(tok_sp, tok_sp))
        else:
            h_arr = np.zeros((t_b, int(geom.hidden)), np.float32)
            c_arr = np.full((t_b, TOPK), -1, np.int32)
            h_arr[:total] = _unwrap_wire(hidden_in, total, int(geom.hidden))
            if stage_carry_in is not None:
                c_arr[:total] = _unwrap_wire(stage_carry_in, total, TOPK, as_i32=True)
            if uses_cp and self.plan.cp_zigzag:
                h_arr = spmd_mesh.cp_shard_sequence(h_arr, p_sz, seq_axis=0, zigzag=True)
                c_arr = spmd_mesh.cp_shard_sequence(c_arr, p_sz, seq_axis=0, zigzag=True)
            emb_head = (jax.device_put(h_arr, tok_s), jax.device_put(c_arr, tok_s))

            def _build_emb() -> Callable[..., Any]:
                return spmd_mesh.shard_map_compat(jax, lambda hi, ci, _ew: (hi.astype(jnp.bfloat16 if use_tpu else jnp.float32), ci), mesh=mesh, in_specs=(tok_sp, tok_sp, P()), out_specs=(tok_sp, tok_sp))

        lex.get_or_build(emb_key, _build_emb)
        x, tk_b = lex.call_executable(emb_key, (*emb_head, emb_w), aot_head=emb_head, aot_stable=emb_w, aot_tail=())
        layers_w, layers_sp = jw_p["layers"], jw_sp["layers"]
        lid_to_pos = {int(l): i for i, l in enumerate(self._backbone)}
        aux_pos = tuple(lid_to_pos[int(a)] for a in self.aux_layers if int(a) in lid_to_pos) if has_aux else ()

        def _get_st(grp: layer_compile.LayerGroupSpec) -> Tuple[Any, ...]:
            out = []
            for pos_i, (_, hi) in zip(grp.layer_indices, grp.sig):
                l = self._backbone[pos_i]
                mn, mr = pools.mla_pair(l)
                out.append((mn, mr, pools.indexer_row(l)) if hi else (mn, mr))
            return tuple(out)

        def _set_st(grp: layer_compile.LayerGroupSpec, st_new: Tuple[Any, ...]) -> None:
            for pos_i, (_, hi), item in zip(grp.layer_indices, grp.sig, st_new):
                l = self._backbone[pos_i]
                pools.replace_mla(l, item[0], item[1])
                if hi:
                    pools.replace_indexer(l, item[2])

        def _get_w(grp: layer_compile.LayerGroupSpec) -> Tuple[Any, ...]:
            return tuple(layers_w[self._backbone[pos_i]] for pos_i in grp.layer_indices)

        def _build_grp(grp: layer_compile.LayerGroupSpec) -> Callable[..., Any]:
            st_sp = tuple(((mn_sp, mr_sp, idx_sp) if hi else (mn_sp, mr_sp)) for _, hi in grp.sig)
            w_sp = tuple(layers_sp[self._backbone[pos_i]] for pos_i in grp.layer_indices)
            multi = len(grp.sig) > 1

            def _gb(h_c: Tuple[Any, Any], st_g: Tuple[Any, ...], w_g: Tuple[Any, ...], m_f: Any, t_m: Any) -> Any:
                u = _unpack_step_meta(m_f, t_b, s_b, p_b)
                ctx = {"geom": geom, "dsa": self._dsa, "tok_pos": t_m[:, 1], "tok_seq": t_m[:, 2], "tok_valid": t_m[:, 3] != 0, "seq_lens": u["seq_lens"], "q_lens": u["q_lens"], "cu_q_lens": u["cu_q_lens"], "page_indices": u["page_indices"], "dist": u["distribution"], "s_b": s_b, "p_b": p_b, "k_scale": self.k_scale, "parity": parity, "use_tpu": use_tpu, "is_decode": (not is_pf), "tp_axis": tp_ax, "tp_size": tp_sz, "ep_axis": ep_ax, "ep_size": ep_sz, "p_axis": (p_ax if p_sz > 1 else None), "p_size": p_sz, "kv_axis": kv_ax, "ppr": ppr, "cp_method": self.plan.cp_method, "fake_uniform": self.fake_uniform}
                cx, ctk, st_o, xs_o = h_c[0], h_c[1], [], []
                for j, (is_m, hi) in enumerate(grp.sig):
                    lw_j, st_j = w_g[j], st_g[j]
                    cx, nmn, nmr, nip, ctk = run_layer_core(cx, lw_j, (lw_j if hi else None), st_j[0], st_j[1], (st_j[2] if hi else None), ctk, has_idx=hi, is_moe=is_m, eval_ep_moe_fn=eval_ep_moe, **ctx)
                    st_o.append((nmn, nmr, nip) if hi else (nmn, nmr))
                    xs_o.append(cx)
                return ((cx, ctk), tuple(st_o), tuple(xs_o)) if multi else ((cx, ctk), tuple(st_o))

            out_sp = ((tok_sp, tok_sp), st_sp, (tok_sp,) * len(grp.sig)) if multi else ((tok_sp, tok_sp), st_sp)
            return spmd_mesh.shard_map_compat(jax, _gb, mesh=mesh, in_specs=((tok_sp, tok_sp), st_sp, w_sp, P(), tok_sp), out_specs=out_sp)

        bkey = (t_b, s_b, p_b)
        t0 = time.perf_counter()
        step_key = (phase, t_b, s_b, p_b, has_aux, use_fmap)
        is_new = step_key not in self._jitted
        (x, tk_b), aux_map = lex.run_groups((x, tk_b), self._layer_groups, phase=f"layer_{phase}", bucket_key=bkey, get_group_weights=_get_w, get_group_state=_get_st, set_group_state=_set_st, build_group_fn=_build_grp, shared_args=(meta_d, tok_d), donate_argnums=(1,), aux_layers=aux_pos)
        aux_raw = None
        if has_aux and aux_pos:
            av = aux_map[aux_pos[0]]
            aux_raw = av[0] if type(av) is tuple else av
        fn_key = ("final_norm", phase, t_b, self.is_last_stage, has_aux, aux_raw is not None, need_unzig)

        def _build_fn() -> Callable[..., Any]:
            in_sp = (tok_sp, tok_sp, tok_sp, P()) if (aux_raw is not None) else (tok_sp, tok_sp, P())
            out_sp = (tok_sp, P(), tok_sp, tok_sp) if has_aux else (tok_sp, P(), tok_sp)

            def _fb(*a: Any) -> Tuple[Any, ...]:
                xi, tki = a[0], a[1]
                ax_i, fw = (a[2], a[3]) if (aux_raw is not None) else (None, a[2])
                h_o = norms.rms_norm(xi, fw, geom.rms_norm_eps, pin=parity) if self.is_last_stage else xi
                ok_o = jnp.all(jnp.isfinite(h_o.astype(jnp.float32)))
                return (h_o, ok_o, (ax_i if ax_i is not None else jnp.zeros_like(h_o)), tki) if has_aux else (h_o, ok_o, tki)

            smap = spmd_mesh.shard_map_compat(jax, _fb, mesh=mesh, in_specs=in_sp, out_specs=out_sp)

            def _outer(*a: Any) -> Tuple[Any, ...]:
                o = smap(*a)
                if not need_unzig:
                    return o
                lst = list(o)
                lst[0] = mla_dsa.unzigzag_cp(lst[0], p_sz)
                if has_aux:
                    lst[2] = mla_dsa.unzigzag_cp(lst[2], p_sz)
                if not self.is_last_stage:
                    lst[-1] = mla_dsa.unzigzag_cp(lst[-1], p_sz)
                return tuple(lst)

            return _outer

        fn_head: Tuple[Any, ...] = (x, tk_b, aux_raw) if (aux_raw is not None) else (x, tk_b)
        lex.get_or_build(fn_key, _build_fn)
        f_outs = lex.call_executable(fn_key, (*fn_head, fn_w), aot_head=fn_head, aot_stable=fn_w, aot_tail=())
        self._jitted[step_key] = True
        if is_new and self._use_tpu:
            print(f"[glm53_spmd] first-call key={step_key} elapsed={time.perf_counter() - t0:.2f}s", flush=True)
        h_dev, probe = f_outs[0], f_outs[1]
        aux_dev = f_outs[2] if has_aux else None
        if aux_dev is not None and int(aux_dev.shape[-1]) != int(geom.hidden):
            raise ValueError(f"aux_hidden_states width {int(aux_dev.shape[-1])} != hidden {int(geom.hidden)}; pin aux_hidden_layer_ids to a single layer")
        tk_out = f_outs[-1]
        self._runner.topk_buffer.replace(tk_out)
        carry_dev = tk_out if not self.is_last_stage else None
        return h_dev, aux_dev, carry_dev, probe

    def forward(self, token_ids: Sequence[int], positions: Sequence[int], step: DsaStepMeta, *, mode: str = "prefill", capture_aux_hidden: bool = False, future_map: Any = None, hidden_in: Any = None, stage_carry_in: Any = None, slot_indices: Optional[Sequence[int]] = None, last_token_inputs: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        total = int(step.total_tokens)
        h_dev, aux_dev, carry_dev, probe = self.forward_device(token_ids, positions, step, mode=mode, capture_aux_hidden=capture_aux_hidden, future_map=future_map, hidden_in=hidden_in, stage_carry_in=stage_carry_in, slot_indices=slot_indices)
        l_idx = batch_meta.last_token_indices(last_token_inputs, total) if (last_token_inputs is not None and self.is_last_stage and not capture_aux_hidden) else None
        h_wire, ok = fetch_wire_and_probe(h_dev, probe, total, (tuple(int(i) for i in l_idx) if l_idx else None))
        if not ok:
            raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
        return {
            "hidden_states": h_wire,
            **({"aux_hidden_states": bf16_wire.jax_to_wire(aux_dev, rows=total)} if aux_dev is not None else {}),
            **({"stage_carry": _i32_wire(carry_dev, total)} if carry_dev is not None else {}),
        }

    def state(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "face": FORWARD_FACE_JAX_TRUNK,
            "controller": "spmd",
            "parity": self.parity,
            "k_scale": self.k_scale,
            "k_scale_policy": self.k_scale_policy,
            "spmd": self.plan.summary(),
            "buckets": {"decode": list(self.plan.decode_buckets), "prefill": list(self.plan.prefill_token_buckets)},
            "compiled_keys": [list(k) for k in sorted(self._jitted.keys(), key=str)],
            **({"layer_compile": self._layer_exec.stats()} if self._layer_exec is not None else {}),
            **({"aot_dispatch": self._aot.stats()} if self._aot is not None else {}),
        }


def run_stage_rotate_forward(runner: Any, token_ids: Sequence[int], positions: Sequence[int], step: DsaStepMeta, *, hidden_in: Any = None, stage_carry_in: Any = None, capture_aux_hidden: bool = False) -> Dict[str, Any]:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    geom, lp, use_tpu = runner.geometry, runner.layer_plan, (str(jax.default_backend()) == "tpu")
    dsa = Glm53DsaKernels(resolve_dsa_block_config(runner.config)) if use_tpu else _PureJaxStageDsa(geom)
    total, n_seq, pps = int(step.total_tokens), int(step.num_seqs), int(step.pages_per_seq)
    k_scale, parity = float(runner.config.get(K_SCALE_CONFIG_KEY, 1.0)), bool(runner.config.get(PARITY_CONFIG_KEY, True))
    aux_layers, devs = resolve_aux_capture_layers(runner.config, lp, is_last_stage=lp.stage_last), runner._layer_device_map
    if runner._layer_exec is None:
        runner._layer_exec = layer_compile.CompiledLayerExecutor(jax=jax, label="glm53_rotate")
    lex, backbone = runner._layer_exec, tuple(lp.backbone_layers())
    if lp.stage_first:
        x, topk_b = lex.run_stage(("rot_embed", total), lambda: (lambda ew, ti: (norms.pin_bf16(ew[ti], parity and not use_tpu), jnp.full((total, TOPK), -1, jnp.int32))), (runner._stage_top["embed"], np.asarray(token_ids[:total], np.int32)))
    else:
        h_in_np = _unwrap_wire(hidden_in, total, geom.hidden)
        c_in_np = _unwrap_wire(stage_carry_in, total, TOPK, as_i32=True) if stage_carry_in is not None else np.full((total, TOPK), -1, np.int32)
        x, topk_b = lex.run_stage(("rot_h_in", total), lambda: (lambda hi, ci: (hi.astype(jnp.bfloat16 if use_tpu else jnp.float32), ci)), (h_in_np, c_in_np))
    cu, seq_ids = np.asarray(step.cu_q_lens, np.int32), np.zeros((total,), np.int32)
    for s in range(n_seq):
        seq_ids[int(cu[s]) : int(cu[s + 1])] = s
    tok_pos_h, tok_val_h, aux_dev = np.asarray(positions[:total], np.int32), np.ones((total,), np.bool_), None
    groups = layer_compile.plan_layer_groups(tuple((bool(lp.is_moe(l)), bool(lp.is_full_indexer(l))) for l in backbone), max_cycle_period=1)
    bkey, dev_shared = (total, n_seq, pps), {}

    def _build_rot(grp: layer_compile.LayerGroupSpec) -> Callable[..., Any]:
        is_m, hi = grp.sig[0]

        def _rf(h_c: Tuple[Any, Any], st: Tuple[Any, ...], lw: Mapping[str, Any], *sa: Any) -> Tuple[Tuple[Any, Any], Tuple[Any, ...]]:
            tp, ts, tv, sl, ql, cql, pi, dst = sa
            nx, nmn, nmr, nip, ntk = run_layer_core(h_c[0], lw, (lw if hi else None), st[0], st[1], (st[2] if hi else None), h_c[1], has_idx=hi, is_moe=is_m, eval_ep_moe_fn=eval_ep_moe, geom=geom, dsa=dsa, tok_pos=tp, tok_seq=ts, tok_valid=tv, seq_lens=sl, q_lens=ql, cu_q_lens=cql, page_indices=pi, dist=dst, s_b=n_seq, p_b=pps, k_scale=k_scale, parity=parity, use_tpu=use_tpu, is_decode=False, tp_axis=None, tp_size=1, ep_axis=None, ep_size=1, p_axis=None, p_size=1, kv_axis=None, ppr=0, cp_method="allgather")
            return (nx, ntk), ((nmn, nmr, nip) if hi else (nmn, nmr))

        return _rf

    for grp in groups:
        lid = backbone[grp.layer_indices[0]]
        d, hi = devs.get(lid), grp.sig[0][1]
        if d not in dev_shared:
            p_fn = lambda a, _d=d: (jax.device_put(a, _d) if _d is not None else jnp.asarray(a))
            dev_shared[d] = tuple(p_fn(a) for a in (tok_pos_h, seq_ids, tok_val_h, np.asarray(step.seq_lens, np.int32), np.asarray(step.q_lens, np.int32), np.asarray(step.cu_q_lens, np.int32), np.asarray(step.page_indices, np.int32), np.asarray(step.distribution, np.int32)))
        carry_in = (jax.device_put(x, d) if d is not None else x, jax.device_put(topk_b, d) if d is not None else topk_b)

        def _set_rot(_g: Any, st: Tuple[Any, ...], _l: int = lid, _hi: bool = hi) -> None:
            runner.kv_pools.replace_mla(_l, st[0], st[1])
            if _hi:
                runner.kv_pools.replace_indexer(_l, st[2])

        (x, topk_b), _ = lex.run_groups(carry_in, (grp,), phase="rot_layer", bucket_key=bkey, get_group_weights=lambda _g, _l=lid: runner._stage_layers[_l], get_group_state=lambda _g, _l=lid, _hi=hi: ((*runner.kv_pools.mla_pair(_l), runner.kv_pools.indexer_row(_l)) if _hi else runner.kv_pools.mla_pair(_l)), set_group_state=_set_rot, build_group_fn=_build_rot, shared_args=dev_shared[d], donate_argnums=(1,))
        if capture_aux_hidden and lid in aux_layers:
            aux_dev = x
    if lp.stage_last:
        fn = runner._stage_top["final_norm"]
        xd = jax.device_put(x, next(iter(fn.devices()))) if len(fn.devices()) == 1 else x
        x = lex.run_stage(("rot_final", total), lambda: (lambda xi, fw: norms.rms_norm(xi, fw, geom.rms_norm_eps, pin=parity)), (xd, fn))
    return {
        "hidden_states": bf16_wire.jax_to_wire(x, rows=total),
        **({"aux_hidden_states": bf16_wire.jax_to_wire(aux_dev, rows=total)} if aux_dev is not None else {}),
        **({"stage_carry": _i32_wire(topk_b, total)} if not lp.stage_last else {}),
    }


def attach_spmd_controller(runner: Any, jcfg: Mapping[str, Any]) -> Glm53SpmdTrunkController:
    try:
        vis: Optional[int] = len(spmd_mesh.select_worker_devices(sbind.require_worker_jax()[0].devices(), runner.config))
    except ImportError:
        vis = None
    return Glm53SpmdTrunkController(runner, jcfg, resolve_glm53_spmd_plan(runner.config, runner.geometry, visible_devices=vis))
