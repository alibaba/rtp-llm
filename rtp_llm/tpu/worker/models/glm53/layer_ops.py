# -*- coding: utf-8 -*-
"""GLM-5.3 SPMD per-layer attention, indexer, and EP-MoE core ops (lazy JAX)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms, rope
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.quant import mxfp
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import Glm53Geometry, OOB_PAGE, PAGE_SIZE, TOPK
from .types import Glm53IndexerJaxWeights, Glm53LayerJaxWeights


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
        if int(w.shape[0]) == int(ws.shape[0]) and int(w.shape[1]) == 16 * int(ws.shape[1]):
            return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=True, transposed_kn=False, out_dtype=jnp.float32).T
        return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=True, transposed_kn=True, out_dtype=jnp.float32)
    if str(w.dtype) == "float4_e2m1fn" or str(ws.dtype) == "float8_e8m0fnu":
        if int(w.shape[0]) == 32 * int(ws.shape[0]) and int(w.shape[1]) == int(ws.shape[1]):
            return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=False, transposed_kn=True, out_dtype=jnp.float32)
        if int(w.shape[0]) == int(ws.shape[0]) and int(w.shape[1]) == 32 * int(ws.shape[1]):
            return mxfp.dequant_mxfp4_g32_jax(w, ws, packed_u8=False, transposed_kn=False, out_dtype=jnp.float32).T
    wf = w.astype(jnp.float32)
    if ws.ndim == 3 and int(ws.shape[1]) == 1 and int(ws.shape[0]) > 0 and int(w.shape[0]) % int(ws.shape[0]) == 0:
        bs = int(w.shape[0]) // int(ws.shape[0])
        return (wf.reshape(int(ws.shape[0]), bs, int(w.shape[1])) * ws[:, 0:1, :].astype(jnp.float32)).reshape(w.shape)
    if ws.ndim == 2 and int(ws.shape[0]) > 1 and int(w.shape[0]) % int(ws.shape[0]) == 0 and int(ws.shape[1]) == int(w.shape[1]):
        bs = int(w.shape[0]) // int(ws.shape[0])
        return (wf.reshape(int(ws.shape[0]), bs, int(w.shape[1])) * ws[:, None, :].astype(jnp.float32)).reshape(w.shape)
    return wf * ws.astype(jnp.float32)


def _local_mxfp4_gmm(h_in: Any, topk_w: Any, topk_ids: Any, w13: Any, w13_s: Any, w2: Any, w2_s: Any, *, exp_start: Any, e_loc: int, jnp: Any) -> Any:
    from rtp_llm.tpu.worker.kernels.mxfp_moe import mxfp_moe_ffn

    t_loc, topk = int(h_in.shape[0]), int(topk_ids.shape[1])
    flat_ids = topk_ids.astype(jnp.int32).reshape(-1) - exp_start.astype(jnp.int32)
    flat_wts = topk_w.astype(jnp.float32).reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(t_loc, dtype=jnp.int32), topk)
    valid = (flat_ids >= 0) & (flat_ids < e_loc) & (flat_wts != jnp.float32(0.0))
    key = jnp.where(valid, flat_ids, jnp.int32(e_loc))
    order = jnp.argsort(key, stable=True)
    gs = jnp.bincount(key, length=e_loc + 1)[:e_loc].astype(jnp.int32)
    s_tok = flat_tok[order]
    s_wt = jnp.where(key[order] < e_loc, flat_wts[order], jnp.float32(0.0))
    y_s = mxfp_moe_ffn(h_in[s_tok].astype(jnp.bfloat16), None, w13, w13_s, w2, w2_s, group_sizes=gs, activation="silu", rhs_layout="kn", mode="pallas_gmm", out_dtype=jnp.float32)
    return jnp.zeros((t_loc, int(h_in.shape[1])), jnp.float32).at[s_tok].add(y_s * s_wt[:, None])


def eval_ep_moe(h_local: Any, topk_w: Any, topk_ids: Any, w13: Any, w13_s: Optional[Any], w2: Any, w2_s: Optional[Any], *, ep_axis: Any, ep_size: int, p_axis: Optional[str] = None, p_size: int = 1, tp_axis: Optional[str] = None, tp_size: int = 1, is_decode: bool = False, use_tpu: bool = False, parity: bool = True) -> Any:
    del p_size
    jax, lax, jnp = sbind.require_worker_jax()
    e_loc = int(w13.shape[0])
    is_tpu_backend = str(jax.default_backend()) == "tpu"
    is_tp_repl = tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis
    is_f8 = w13.dtype == jnp.float8_e4m3fn and w13_s is not None
    is_f4 = w13_s is not None and str(w13.dtype) in ("float4_e2m1fn", "uint32")

    def _local_fori(h_full: Any, wts_f: Any, ids_f: Any, ep_rank: Any) -> Any:
        exp_start, hf = ep_rank.astype(jnp.int32) * jnp.int32(e_loc), h_full.astype(jnp.float32)

        def _body(e: Any, acc: Any) -> Any:
            mask = ids_f == (exp_start + e)

            def _hit(_: None) -> Any:
                gu = hf @ _dequant_local_expert(w13[e], None if w13_s is None else w13_s[e], jnp)
                half = int(gu.shape[-1]) // 2
                y = norms.pin_bf16((norms.silu(gu[:, :half], pin=parity) * gu[:, half:]) @ _dequant_local_expert(w2[e], None if w2_s is None else w2_s[e], jnp), parity)
                return acc + y * jnp.sum(jnp.where(mask, wts_f.astype(jnp.float32), jnp.float32(0.0)), axis=-1, keepdims=True)

            return lax.cond(jnp.any(mask), _hit, lambda _: acc, operand=None)

        return lax.fori_loop(0, e_loc, _body, jnp.zeros(hf.shape, jnp.float32))

    if int(ep_size) <= 1 or ep_axis is None:
        if use_tpu and is_tpu_backend and is_f8:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm_local

            return fused_moe_gmm_local(h_local.astype(jnp.bfloat16), w13, w2, w13_s, w2_s, topk_w, topk_ids, topk=int(topk_ids.shape[1]), activation="silu", num_experts=e_loc, use_tokamax=True, multi_core=True).astype(h_local.dtype)
        if use_tpu and is_f4:
            return _local_mxfp4_gmm(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, exp_start=jnp.int32(0), e_loc=e_loc, jnp=jnp).astype(h_local.dtype)
        return _local_fori(h_local, topk_w, topk_ids, jnp.int32(0)).astype(h_local.dtype)
    if is_tp_repl:
        if use_tpu:
            if is_f8:
                s13_i = w13_s[:, :, 0, :] if (w13_s.ndim == 4 and not is_tpu_backend) else w13_s
                s2_i = w2_s[:, :, 0, :] if (w2_s is not None and w2_s.ndim == 4 and not is_tpu_backend) else w2_s
                return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, s13_i, s2_i, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size), n_routed=e_loc * int(ep_size))
            if is_f4:
                return lax.psum(_local_mxfp4_gmm(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, exp_start=lax.axis_index(ep_axis) * jnp.int32(e_loc), e_loc=e_loc, jnp=jnp), ep_axis).astype(h_local.dtype)
            if w13_s is None:
                return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, None, None, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size), n_routed=e_loc * int(ep_size))
        return lax.psum(_local_fori(h_local, topk_w, topk_ids, lax.axis_index(ep_axis)), ep_axis).astype(h_local.dtype)
    if use_tpu and type(ep_axis) is str:
        if is_decode and (is_f8 or is_f4):
            t_all = int(h_local.shape[0]) * int(ep_size)
            if is_f4 and t_all > 512:
                return ep_moe.w4a8_ep_moe_prefill_dispatch(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
            return ep_moe.ep_moe_w4a8_decode_sc(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if (not is_decode) and is_f8:
            return ep_moe.fp8_ep_moe_prefill_ragged(jnp, lax, h_local, topk_w, topk_ids, w13, w2, w13_s, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if (not is_decode) and is_f4:
            return ep_moe.w4a8_ep_moe_prefill_dispatch(h_local, topk_w, topk_ids, w13, w13_s, w2, w2_s, ep_axis=ep_axis, ep_size=int(ep_size))
        if w13_s is None:
            return ep_moe.ep_moe_allgather_gmm(h_local, topk_w, topk_ids, w13, w2, None, None, ep_axis=ep_axis, ep_size=int(ep_size), tp_axis=tp_axis, tp_size=int(tp_size), n_routed=e_loc * int(ep_size))
        return spmd_mesh.ep_moe_allgather_psum_scatter(h_local, topk_w, topk_ids, _local_fori, ep_axis).astype(h_local.dtype)
    if type(ep_axis) is tuple and p_axis is not None and tp_axis is not None:
        ep_r = lax.axis_index(p_axis) * jnp.int32(tp_size) + lax.axis_index(tp_axis)
        h_ag, w_ag, id_ag = lax.all_gather(h_local, p_axis, axis=0, tiled=True), lax.all_gather(topk_w, p_axis, axis=0, tiled=True), lax.all_gather(topk_ids, p_axis, axis=0, tiled=True)
        if use_tpu and is_tpu_backend and is_f8:
            from rtp_llm.tpu.worker.kernels.gmm import fused_moe_gmm_local

            loc = fused_moe_gmm_local(h_ag.astype(jnp.bfloat16), w13, w2, w13_s, w2_s, w_ag, id_ag, topk=int(topk_ids.shape[1]), activation="silu", experts_start=ep_r * jnp.int32(e_loc), num_experts=e_loc, use_tokamax=True, multi_core=True)
        elif use_tpu and is_f4:
            loc = _local_mxfp4_gmm(h_ag, w_ag, id_ag, w13, w13_s, w2, w2_s, exp_start=ep_r * jnp.int32(e_loc), e_loc=e_loc, jnp=jnp)
        else:
            loc = _local_fori(h_ag, w_ag, id_ag, ep_r)
        return lax.psum_scatter(lax.psum(loc.astype(jnp.float32), tp_axis), p_axis, scatter_dimension=0, tiled=True).astype(h_local.dtype)
    return spmd_mesh.ep_moe_allgather_psum_scatter(h_local, topk_w, topk_ids, _local_fori, ep_axis).astype(h_local.dtype)


def _indexer_proj(h_norm: Any, q_c: Any, iw: Glm53IndexerJaxWeights, cos: Any, sin: Any, geom: Glm53Geometry, *, use_tpu: bool, parity: bool) -> Tuple[Any, Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    t_loc, pin_c = int(h_norm.shape[0]), (parity and not use_tpu)
    iq = _lin(q_c, iw.idx_wq_b, iw.idx_wq_b_s, use_tpu=use_tpu, parity=parity).reshape(t_loc, geom.indexer_heads, geom.indexer_head_dim)
    iq = jnp.concatenate([rope.apply_rope(iq[:, :, : geom.rope], cos, sin, interleaved=True, pin=pin_c), iq[:, :, geom.rope :]], axis=-1)
    ik_raw = norms.layer_norm(_lin(h_norm, iw.idx_wk, iw.idx_wk_s, use_tpu=use_tpu, parity=parity), iw.idx_kn_w, iw.idx_kn_b, eps=1e-6, pin=parity)
    ik = jnp.concatenate([rope.apply_rope(ik_raw[:, None, : geom.rope], cos, sin, interleaved=True, pin=pin_c)[:, 0, :], ik_raw[:, geom.rope :]], axis=-1)
    iq_q, iq_sc = mla_dsa.quantize_indexer_q(iq)
    iw_f = mla_dsa.fold_indexer_weights(_lin(h_norm.astype(jnp.float32), iw.idx_wp, None, use_tpu=False, parity=parity), iq_sc, geom.indexer_head_dim ** -0.5, geom.indexer_heads, parity=parity)
    return iq_q, iw_f, mla_dsa.pack_indexer_k_rows(ik, geom.indexer_head_dim)


def run_layer_core(x: Any, lw: Glm53LayerJaxWeights, iw: Optional[Glm53IndexerJaxWeights], mla_n: Any, mla_r: Any, idx_p: Optional[Any], topk_buf: Any, *, has_idx: bool, is_moe: bool, eval_ep_moe_fn: Callable[..., Any], geom: Glm53Geometry, dsa: Any, tok_pos: Any, tok_seq: Any, tok_valid: Any, seq_lens: Any, q_lens: Any, cu_q_lens: Any, page_indices: Any, dist: Any, s_b: int, p_b: int, k_scale: float, parity: bool, use_tpu: bool, is_decode: bool, tp_axis: Optional[str], tp_size: int, ep_axis: Any, ep_size: int, p_axis: Optional[str], p_size: int, kv_axis: Optional[str], ppr: int, cp_method: str, fake_uniform: bool = False, moe_layer_idx: Any = 0, moe_num_layers: int = 1) -> Tuple[Any, Any, Any, Optional[Any], Any]:
    del moe_layer_idx, moe_num_layers
    _, lax, jnp = sbind.require_worker_jax()
    t_loc, n_h_loc, pin_c = int(x.shape[0]), geom.n_heads // max(1, int(tp_size)), (parity and not use_tpu)
    h_norm = norms.rms_norm(x, lw.in_norm, geom.rms_norm_eps, pin=parity, out_dtype=(jnp.bfloat16 if use_tpu else jnp.float32))
    cos, sin = rope.rope_cos_sin(tok_pos, geom.rope, theta=geom.rope_theta, out_dtype=jnp.float32)
    q_c = norms.rms_norm(_lin(h_norm, lw.q_a, lw.q_a_s, use_tpu=use_tpu, parity=parity), lw.q_a_norm, geom.rms_norm_eps, pin=parity)
    q_all = _lin(q_c, lw.q_b, lw.q_b_s, use_tpu=use_tpu, parity=parity).reshape(t_loc, n_h_loc, geom.nope + geom.rope)
    q_rp = rope.apply_rope(q_all[:, :, geom.nope :], cos, sin, interleaved=True, pin=pin_c)
    q_abs = linear.head_proj(q_all[:, :, : geom.nope], ((lw.w_uk, lw.w_uk_s) if lw.w_uk_s is not None else lw.w_uk), parity=parity, use_tpu=use_tpu)
    kv_all = _lin(h_norm, lw.kv_a, lw.kv_a_s, use_tpu=use_tpu, parity=parity)
    k_n_f8, k_r_f8 = mla_dsa.quantize_mla_kv(norms.rms_norm(kv_all[:, : geom.kv_lora], lw.kv_a_norm, geom.rms_norm_eps, pin=parity), rope.apply_rope(kv_all[:, geom.kv_lora :][:, None, :], cos, sin, interleaved=True, pin=pin_c)[:, 0, :], k_scale)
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
    o_out = _lin(linear.head_proj(attn_out, ((lw.w_uv, lw.w_uv_s) if lw.w_uv_s is not None else lw.w_uv), parity=parity, use_tpu=use_tpu).reshape(t_loc, n_h_loc * geom.v_head), lw.o_proj, lw.o_proj_s, use_tpu=use_tpu, parity=parity)
    if tp_axis is not None and tp_size > 1:
        o_out = lax.psum(o_out, tp_axis)
    x = norms.pin_bf16(x.astype(jnp.float32) + o_out.astype(jnp.float32), pin_c).astype(x.dtype)
    h2 = norms.rms_norm(x, lw.post_norm, geom.rms_norm_eps, pin=parity, out_dtype=(jnp.bfloat16 if use_tpu else jnp.float32))
    if is_moe:
        sg, sgs, su, sus, sd, sds = lw.sh_gate, lw.sh_gate_s, lw.sh_up, lw.sh_up_s, lw.sh_down, lw.sh_down_s
    else:
        sg, sgs, su, sus, sd, sds = lw.gate, lw.gate_s, lw.up, lw.up_s, lw.down, lw.down_s
    ffn = _lin(norms.silu(_lin(h2, sg, sgs, use_tpu=use_tpu, parity=parity), pin=pin_c) * _lin(h2, su, sus, use_tpu=use_tpu, parity=parity), sd, sds, use_tpu=use_tpu, parity=parity)
    if tp_axis is not None and tp_size > 1:
        ffn = lax.psum(ffn, tp_axis)
    if is_moe:
        if fake_uniform:
            tk_ids = jnp.broadcast_to(jnp.arange(geom.topk, dtype=jnp.int32)[None, :], (t_loc, geom.topk))
            tk_w = jnp.full((t_loc, geom.topk), jnp.float32(geom.routed_scaling_factor / geom.topk), jnp.float32)
        else:
            tk_ids, tk_w = router.route_noaux_bias_topk(h2.astype(jnp.float32), lw.router_w, lw.router_b, topk=geom.topk, route_scale=geom.routed_scaling_factor, score_func="sigmoid", norm_topk_prob=True, pin=pin_c, return_ids_first=True)
        ffn = ffn.astype(jnp.float32) + eval_ep_moe_fn(h2, tk_w, tk_ids, lw.w13, lw.w13_s, lw.w2, lw.w2_s, ep_axis=ep_axis, ep_size=ep_size, p_axis=p_axis, p_size=p_size, tp_axis=tp_axis, tp_size=tp_size, is_decode=is_decode, use_tpu=use_tpu, parity=parity).astype(jnp.float32)
    return norms.pin_bf16(x.astype(jnp.float32) + ffn.astype(jnp.float32), pin_c).astype(x.dtype), new_mn, new_mr, new_idx_p, topk_buf
