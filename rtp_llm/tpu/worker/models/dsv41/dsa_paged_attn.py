# -*- coding: utf-8 -*-
"""DeepSeek V4.1 Write-KV-First, fixed-P_max paged Top-K, and Ring-Q SWA/sparse attention (lazy JAX)."""
from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional, Tuple

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms as base_norms, rope
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .config import Dsv41CompStepWeights, Dsv41IndexerWeights, Dsv41ModelParams

_NEG = -1e9


class DsaPagedAttnConfig(NamedTuple):
    head_dim: int
    block_size: int
    p_max: int
    s_max: int
    ratio: int
    swa_window: int
    indexer_heads: int
    indexer_head_dim: int
    index_topk: int
    cand_bsz: int = 8
    cand_topk_blk: int = 2048


def _yarn_cs(positions: Any, params: Dsv41ModelParams, jnp: Any) -> Tuple[Any, Any]:
    rd = int(params.qk_rope_head_dim)
    base = float(params.compress_rope_theta or 160000.0)
    orig = int(params.rope_original_max_pos or 0)
    if orig > 0:
        return rope.yarn_rope_cos_sin(
            positions, rd, theta=base, factor=float(params.rope_factor or 16.0),
            original_seq_len=orig, beta_fast=float(params.rope_beta_fast or 32),
            beta_slow=float(params.rope_beta_slow or 1), jnp=jnp,
        )
    return rope.rope_cos_sin(positions, rd, base, jnp=jnp)


def _shard_bounds(lax: Any, jnp: Any, pool_arr: Any, pool_ax: Optional[str], ring_size: int) -> Tuple[Any, Any, Any, int, int]:
    r_loc, ppr = int(pool_arr.shape[0]), int(pool_arr.shape[1])
    my_shard = lax.axis_index(pool_ax) if (pool_ax is not None and int(ring_size) > 1) else jnp.int32(0)
    span = r_loc * ppr
    lo = my_shard.astype(jnp.int32) * jnp.int32(span)
    return my_shard.astype(jnp.int32), lo, lo + jnp.int32(span), r_loc, ppr


def write_swa_kv_first(
    kp: Any, vp: Any, k_rot: Any, pos_l: Any, val_l: Any, seq_id_l: Any, bt: Any,
    *, cp_ax: Optional[str], cp_sz: int, pool_ax: Optional[str], ring_size: int,
) -> Tuple[Any, Any]:
    """Write current-chunk SWA KV into donated sharded `(kp, vp)` before attention."""
    _, lax, jnp = sbind.require_worker_jax()
    bs = int(kp.shape[2])
    s_max, p_max = int(bt.shape[0]), int(bt.shape[1])
    use_cp = bool(cp_ax is not None and int(cp_sz) > 1)
    k_f = lax.all_gather(k_rot.astype(kp.dtype), cp_ax, axis=0, tiled=True) if use_cp else k_rot.astype(kp.dtype)
    pos_f = lax.all_gather(pos_l, cp_ax, axis=0, tiled=True) if use_cp else pos_l
    val_f = lax.all_gather(val_l, cp_ax, axis=0, tiled=True) if use_cp else val_l
    seq_f = lax.all_gather(seq_id_l, cp_ax, axis=0, tiled=True) if use_cp else seq_id_l
    _, lo, hi, r_loc, ppr = _shard_bounds(lax, jnp, kp, pool_ax, ring_size)
    s_safe = jnp.clip(seq_f.astype(jnp.int32), 0, s_max - 1)
    p_idx = jnp.clip(pos_f.astype(jnp.int32) // jnp.int32(bs), 0, p_max - 1)
    phys_pg = bt[s_safe, p_idx].astype(jnp.int32)
    in_shard = val_f & (phys_pg >= lo) & (phys_pg < hi)
    rel_pg = phys_pg - lo
    r_sub = jnp.where(in_shard, rel_pg // jnp.int32(ppr), jnp.int32(kp.shape[0]))
    lp = jnp.where(in_shard, rel_pg % jnp.int32(ppr), jnp.int32(0))
    off = jnp.where(in_shard, pos_f.astype(jnp.int32) % jnp.int32(bs), jnp.int32(0))
    kp_n = kp.at[r_sub, lp, off].set(k_f.astype(kp.dtype), mode="drop")
    vp_n = vp.at[r_sub, lp, off].set(k_f.astype(vp.dtype), mode="drop")
    return kp_n, vp_n


def write_global_kv_and_csa_first(
    h_l: Any, comp_w: Dsv41CompStepWeights, g_pool: Any, idx_pool: Any, csa_pool: Any,
    pos_l: Any, val_l: Any, seq_id_l: Any, seq_start_l: Any, bt: Any, prev_lens: Any,
    *, ratio: int, params: Dsv41ModelParams, cp_ax: Optional[str], cp_sz: int,
    pool_ax: Optional[str], ring_size: int,
) -> Tuple[Any, Any, Any]:
    """Write compressed KV, indexer KV, and CSA state into donated `gpools` with branchless boundary read."""
    _, lax, jnp = sbind.require_worker_jax()
    hd, eps, rd = int(comp_w.wkv.shape[0]), float(params.rms_norm_eps), int(params.qk_rope_head_dim)
    bs = int(idx_pool.shape[2]) * int(ratio)
    s_max, p_max = int(bt.shape[0]), int(bt.shape[1])
    h_b = h_l.astype(jnp.bfloat16)
    vals_l = lax.dot_general(h_b, comp_w.wkv.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    sc_l = lax.dot_general(h_b, comp_w.wgate.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) if ratio == 2 else None
    use_cp = bool(cp_ax is not None and int(cp_sz) > 1)
    vals_a = lax.all_gather(vals_l, cp_ax, axis=0, tiled=True) if use_cp else vals_l
    sc_a = (lax.all_gather(sc_l, cp_ax, axis=0, tiled=True) if use_cp else sc_l) if ratio == 2 else None
    pos_u = lax.all_gather(pos_l, cp_ax, axis=0, tiled=True) if use_cp else pos_l
    val_u = lax.all_gather(val_l, cp_ax, axis=0, tiled=True) if use_cp else val_l
    seq_u = lax.all_gather(seq_id_l, cp_ax, axis=0, tiled=True) if use_cp else seq_id_l
    start_u = lax.all_gather(seq_start_l, cp_ax, axis=0, tiled=True) if use_cp else seq_start_l
    if use_cp and (int(vals_a.shape[0]) % (2 * int(cp_sz))) == 0:
        vals_a = mla_dsa.unzigzag_cp(vals_a, int(cp_sz))
        if sc_a is not None:
            sc_a = mla_dsa.unzigzag_cp(sc_a, int(cp_sz))
        pos_u = mla_dsa.unzigzag_cp(pos_u, int(cp_sz))
        val_u = mla_dsa.unzigzag_cp(val_u, int(cp_sz))
        seq_u = mla_dsa.unzigzag_cp(seq_u, int(cp_sz))
        start_u = mla_dsa.unzigzag_cp(start_u, int(cp_sz))
    _, lo, hi, r_loc, ppr = _shard_bounds(lax, jnp, g_pool, pool_ax, ring_size)
    pos_u = pos_u.astype(jnp.int32)
    seq_u = seq_u.astype(jnp.int32)
    s_safe = jnp.clip(seq_u, 0, s_max - 1)
    if ratio == 2:
        prev_i = prev_lens.astype(jnp.int32)
        prev_p = jnp.maximum(prev_i - jnp.int32(1), jnp.int32(0))
        pg_prev = bt[jnp.arange(s_max, dtype=jnp.int32), jnp.clip(prev_p // jnp.int32(bs), 0, p_max - 1)].astype(jnp.int32)
        in_prev = (prev_i > jnp.int32(0)) & (pg_prev >= lo) & (pg_prev < hi)
        rel_prev = jnp.where(in_prev, pg_prev - lo, jnp.int32(0))
        st_loc = csa_pool[rel_prev // jnp.int32(ppr), rel_prev % jnp.int32(ppr), prev_p % jnp.int32(bs)].astype(jnp.float32)
        st_masked = jnp.where(in_prev[:, None], st_loc, jnp.float32(0.0))
        prev_by_seq = lax.psum(st_masked, pool_ax) if (pool_ax is not None and int(ring_size) > 1) else st_masked
        pidx = jnp.maximum(jnp.arange(int(vals_a.shape[0]), dtype=jnp.int32) - jnp.int32(1), jnp.int32(0))
        is_cont = val_u & start_u & (pos_u > jnp.int32(0))
        prev_tok = prev_by_seq[s_safe]
        vp = jnp.where(is_cont[:, None], prev_tok[:, :hd], vals_a[pidx])
        sp_ = jnp.where(is_cont[:, None], prev_tok[:, hd:], sc_a[pidx])
        pv, ps = jnp.stack([vp, vals_a], axis=1), jnp.stack([sp_, sc_a], axis=1)
        ew = jnp.exp(ps - jnp.max(ps, axis=1, keepdims=True))
        lat = base_norms.rms_norm(jnp.sum(pv * (ew / jnp.sum(ew, axis=1, keepdims=True)), axis=1), comp_w.norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16)
        st_rows = jnp.concatenate([vals_a, sc_a], axis=-1).astype(csa_pool.dtype)
    else:
        lat, st_rows = base_norms.rms_norm(vals_a, comp_w.norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), None
    ca, sa = _yarn_cs((pos_u // jnp.int32(ratio)) * jnp.int32(ratio), params, jnp)
    g_k = rope.apply_tail_rope(lat, ca, sa, rd, inverse=False)
    idx_raw = lax.dot_general(lat, comp_w.wk.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    idx_k = rope.apply_tail_rope(base_norms.rms_norm(idx_raw, comp_w.k_norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), ca, sa, rd, inverse=False)
    epp = bs // int(ratio)
    slots = pos_u // jnp.int32(ratio)
    is_bnd = val_u & (((pos_u + jnp.int32(1)) % jnp.int32(ratio)) == jnp.int32(0))
    phys_b = bt[s_safe, jnp.clip(slots // jnp.int32(epp), 0, p_max - 1)].astype(jnp.int32)
    in_b = is_bnd & (phys_b >= lo) & (phys_b < hi)
    rel_b = phys_b - lo
    r_b = jnp.where(in_b, rel_b // jnp.int32(ppr), jnp.int32(g_pool.shape[0]))
    lp_b = jnp.where(in_b, rel_b % jnp.int32(ppr), jnp.int32(0))
    off_b = jnp.where(in_b, slots % jnp.int32(epp), jnp.int32(0))
    gp_n = g_pool.at[r_b, lp_b, off_b].set(g_k.astype(g_pool.dtype), mode="drop")
    ip_n = idx_pool.at[r_b, lp_b, off_b].set(idx_k.astype(idx_pool.dtype), mode="drop")
    if ratio == 2 and st_rows is not None:
        phys_c = bt[s_safe, jnp.clip(pos_u // jnp.int32(bs), 0, p_max - 1)].astype(jnp.int32)
        in_c = val_u & (phys_c >= lo) & (phys_c < hi)
        rel_c = phys_c - lo
        r_c = jnp.where(in_c, rel_c // jnp.int32(ppr), jnp.int32(csa_pool.shape[0]))
        lp_c = jnp.where(in_c, rel_c % jnp.int32(ppr), jnp.int32(0))
        cp_n = csa_pool.at[r_c, lp_c, pos_u % jnp.int32(bs)].set(st_rows, mode="drop")
    else:
        cp_n = csa_pool
    return gp_n, ip_n, cp_n


def _is_tpu_streamindex_pool(jax: Any, jnp: Any, i_pool: Any, bt: Any) -> bool:
    if str(jax.default_backend()) != "tpu" or i_pool.dtype != jnp.uint8 or int(i_pool.ndim) != 4:
        return False
    if int(i_pool.shape[2]) != 4 or int(i_pool.shape[3]) < 256 or (int(i_pool.shape[1]) * 4) % 128 != 0:
        return False
    return int(bt.shape[0]) > 0 and int(bt.shape[1]) > 0


def _try_tpu_streamindex_topk(
    jax: Any, jnp: Any, lax: Any, qi: Any, wi: Any, i_pool: Any, bt: Any, kv_lens: Any,
    pos_l: Any, seq_id_l: Any, val_l: Any, *, ratio: int, bs: int, k_top: int,
) -> Optional[Any]:
    del bs
    if not _is_tpu_streamindex_pool(jax, jnp, i_pool, bt):
        return None
    from rtp_llm.tpu.worker.kernels.dsv4 import streamindex_topk

    t_loc, s_max = int(qi.shape[0]), int(bt.shape[0])
    s_ids = jnp.arange(s_max, dtype=jnp.int32)[:, None]
    in_s = val_l[None, :] & (seq_id_l[None, :] == s_ids)
    q_cnt_s = jnp.sum(in_s, axis=1, dtype=jnp.int32)
    max_pos_s = jnp.max(jnp.where(in_s, pos_l[None, :], jnp.int32(-1)), axis=1)
    eff_seq_len_s = jnp.where(q_cnt_s > 0, jnp.minimum(kv_lens.astype(jnp.int32), max_pos_s + jnp.int32(1)), jnp.int32(0))
    cu_q_lens = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(q_cnt_s, dtype=jnp.int32)])
    bq = 128 if (t_loc % 128) == 0 else (64 if (t_loc % 64) == 0 else min(128, t_loc))

    def _run_si(q_in: Any, w_in: Any) -> Any:
        return streamindex_topk(
            q_in.astype(jnp.bfloat16), w_in.astype(jnp.bfloat16), i_pool, eff_seq_len_s, bt.reshape(-1), cu_q_lens,
            jnp.array([0, 0, s_max], jnp.int32), k=int(k_top), compression_ratio=int(ratio),
            num_kv_pages_per_block=(1, 1, 1), num_queries_per_block=(min(16, bq), bq, bq),
            enable_early_exit=True, cp_size=1,
        )

    if t_loc <= 1:
        return _run_si(qi, wi)
    is_contig = jnp.all(val_l[:-1] >= val_l[1:]) & jnp.all(jnp.where(val_l[1:], seq_id_l[1:] >= seq_id_l[:-1], True))

    def _packed(_: Any) -> Any:
        idx = jnp.arange(t_loc, dtype=jnp.int32)
        key = jnp.where(val_l, seq_id_l.astype(jnp.int32) * jnp.int32(t_loc) + idx, jnp.int32(s_max * t_loc) + idx)
        perm = jnp.argsort(key)
        res_p = _run_si(qi[perm], wi[perm])
        return jnp.full_like(res_p, -1).at[perm].set(res_p)

    return lax.cond(is_contig, lambda _: _run_si(qi, wi), _packed, None)


def _cand_blk_indices(
    jnp: Any, slot_id: Any, *, cur_ratio: int, cand_ratio: Optional[int], cand_bsz: int, n_slots: int, cbc_cols: int,
) -> Any:
    cols = max(1, int(cbc_cols))
    if cand_ratio is not None and int(cand_ratio) > 0:
        scaled = (slot_id.astype(jnp.int32) * jnp.int32(cur_ratio)) // jnp.int32(cand_ratio)
        return jnp.clip(scaled // jnp.int32(cand_bsz), 0, cols - 1)
    exp_blk = max(1, (int(n_slots) + int(cand_bsz) - 1) // int(cand_bsz))
    if cols == exp_blk:
        return jnp.clip(slot_id.astype(jnp.int32) // jnp.int32(cand_bsz), 0, cols - 1)
    return jnp.clip((slot_id.astype(jnp.int32) * jnp.int32(cols)) // jnp.int32(max(1, int(n_slots))), 0, cols - 1)


def select_paged_topk_prefill(
    h_l: Any, q_a: Any, idx_w: Dsv41IndexerWeights, i_pool: Any, cos1: Any, sin1: Any,
    pos_l: Any, val_l: Any, seq_id_l: Any, bt: Any, kv_lens: Any,
    *, ratio: int, params: Dsv41ModelParams, pool_ax: Optional[str], ring_size: int,
    cand_mode: str = "plain", cand_bitmap: Optional[Any] = None,
    cand_bsz: int = 8, cand_topk_blk: int = 2048, cand_ratio: Optional[int] = None,
) -> Tuple[Any, Any, Any]:
    """Fixed-P_max paged Top-K over sharded `i_pool` (Ring-Q across `pool_ax`, zero `P()` replication)."""
    jax, lax, jnp = sbind.require_worker_jax()
    nh, dh, rd = int(params.indexer_heads), int(params.indexer_head_dim), int(params.qk_rope_head_dim)
    t_loc, k_top = int(h_l.shape[0]), int(params.index_topk)
    s_max, p_max = int(bt.shape[0]), int(bt.shape[1])
    pb = (int(i_pool.shape[1]) * 4) if _is_tpu_streamindex_pool(jax, jnp, i_pool, bt) else int(i_pool.shape[2])
    bs = pb * int(ratio)
    n_slots_max = p_max * pb
    n_cand_blk = max(1, (n_slots_max + int(cand_bsz) - 1) // int(cand_bsz))
    qi = rope.apply_tail_rope(linear.fast_linear_tpu(q_a, idx_w.wq_b, idx_w.wq_b_scale, out_dtype=q_a.dtype).reshape(t_loc, nh, dh), cos1, sin1, rd)
    wi = linear.fast_linear_tpu(h_l, idx_w.weights_proj, out_dtype=jnp.float32) * jnp.float32((dh * nh) ** -0.5)
    tpu_si = _try_tpu_streamindex_topk(jax, jnp, lax, qi, wi, i_pool, bt, kv_lens, pos_l, seq_id_l, val_l, ratio=ratio, bs=bs, k_top=k_top) if (cand_mode == "plain" and int(ring_size) == 1) else None
    if tpu_si is not None:
        return tpu_si, val_l[:, None] & (tpu_si >= 0), jnp.ones((t_loc, n_cand_blk), dtype=jnp.bool_)

    max_kv = jnp.max(kv_lens.astype(jnp.int32))
    early_exit = (max_kv // jnp.int32(ratio)) <= jnp.int32(k_top)
    pos_i, seq_i, kvl_i = pos_l.astype(jnp.int32), seq_id_l.astype(jnp.int32), kv_lens.astype(jnp.int32)
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else jnp.float32
    need_pub = bool(cand_mode == "publish" and n_cand_blk > int(cand_topk_blk))
    use_cbm = bool(cand_mode == "restricted" and cand_bitmap is not None)

    def _fast_path(_: Any) -> Tuple[Any, Any, Any]:
        vis = jnp.minimum(kvl_i[jnp.clip(seq_i, 0, s_max - 1)] // jnp.int32(ratio), (pos_i + jnp.int32(1)) // jnp.int32(ratio))
        ar_k = jnp.arange(k_top, dtype=jnp.int32)[None, :]
        tv = val_l[:, None] & (ar_k < vis[:, None])
        ti = jnp.where(tv, ar_k, jnp.int32(-1)).astype(jnp.int32)
        return ti, tv, jnp.ones((t_loc, n_cand_blk), dtype=jnp.bool_)

    def _common_path(_: Any) -> Tuple[Any, Any, Any]:
        _, lo, hi, _, ppr = _shard_bounds(lax, jnp, i_pool, pool_ax, ring_size)
        n_live_pg = (kvl_i + jnp.int32(bs - 1)) // jnp.int32(bs)
        p_ar = jnp.arange(p_max, dtype=jnp.int32)[None, :]
        live_loc = (bt >= lo) & (bt < hi) & (p_ar < n_live_pg[:, None])
        has_loc_s = jnp.any(live_loc, axis=1)
        b_pg = max(1, min(p_max, max(1, 256 // max(1, pb))))
        n_tiles = (p_max + b_pg - 1) // b_pg
        tile_w = b_pg * pb
        k_step = min(k_top, tile_w)
        n_blk_pad = (n_tiles * tile_w + int(cand_bsz) - 1) // int(cand_bsz)

        def _local_score_step(qc: Any, wc: Any, pc: Any, sc: Any, vc: Any, cbc: Any, acc_sc: Any, acc_id: Any, acc_bsc: Any) -> Tuple[Any, Any, Any]:
            def _seq_body(s: Any, carry: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                osc, oid, obsc = carry
                has_qs = jnp.any(vc & (sc == s)) & has_loc_s[s]

                def _run_s(st: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                    cs, ci_, cb_ = st
                    in_s = vc & (sc == s)
                    caus_lim = jnp.minimum(kvl_i[s] // jnp.int32(ratio), (pc + jnp.int32(1)) // jnp.int32(ratio))
                    bt_s = bt[s].astype(jnp.int32)
                    loc_s = live_loc[s]
                    rel_s = jnp.where(loc_s, bt_s - lo, jnp.int32(0))
                    pad_p = n_tiles * b_pg - p_max
                    if pad_p > 0:
                        rel_s = jnp.pad(rel_s, (0, pad_p))
                        loc_s = jnp.pad(loc_s, (0, pad_p), constant_values=False)
                    rel_t = rel_s.reshape(n_tiles, b_pg)
                    loc_t = loc_s.reshape(n_tiles, b_pg)
                    t_ar = jnp.arange(n_tiles, dtype=jnp.int32)

                    def _tile_step(c_tile: Tuple[Any, Any, Any], xs: Tuple[Any, Any, Any]) -> Tuple[Tuple[Any, Any, Any], Any]:
                        tsc, tid, tbsc = c_tile
                        t_i, rt, lt = xs
                        any_live = jnp.any(lt)

                        def _do_tile(ct: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                            c_sc, c_id, c_bs = ct
                            k_tile = i_pool[rt // jnp.int32(ppr), rt % jnp.int32(ppr)].reshape(tile_w, dh).astype(cdt)
                            raw = lax.dot_general(qc.astype(cdt), k_tile, (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                            logits = jnp.sum(jax.nn.relu(raw) * wc[:, :, None], axis=1)
                            slot_base = t_i * jnp.int32(tile_w)
                            slot_id = slot_base + jnp.arange(tile_w, dtype=jnp.int32)
                            slot_ok = jnp.repeat(lt, pb)[None, :] & in_s[:, None] & (slot_id[None, :] < caus_lim[:, None])
                            if use_cbm:
                                blk_i = _cand_blk_indices(jnp, slot_id, cur_ratio=ratio, cand_ratio=cand_ratio, cand_bsz=cand_bsz, n_slots=n_slots_max, cbc_cols=int(cbc.shape[1]))
                                slot_ok = slot_ok & cbc[:, blk_i]
                            masked = jnp.where(slot_ok, logits, jnp.float32(-jnp.inf))
                            tv, to = lax.top_k(jnp.where(jnp.isnan(masked), jnp.float32(jnp.inf), masked), k_step)
                            nv, pick = lax.top_k(jnp.concatenate([c_sc, tv], axis=-1), k_top)
                            co = jnp.concatenate([c_id, jnp.where(jnp.isfinite(tv), to.astype(jnp.int32) + slot_base, jnp.int32(-1))], axis=-1)
                            ni_ = jnp.take_along_axis(co, pick, axis=-1)
                            if need_pub:
                                nb_t = tile_w // int(cand_bsz)
                                b_loc = jnp.max(masked.reshape(t_loc, nb_t, int(cand_bsz)), axis=-1)
                                c_bs = lax.dynamic_update_slice(c_bs, jnp.maximum(lax.dynamic_slice(c_bs, (0, t_i * jnp.int32(nb_t)), (t_loc, nb_t)), b_loc), (0, t_i * jnp.int32(nb_t)))
                            return nv, ni_, c_bs

                        return lax.cond(any_live, _do_tile, lambda ct: ct, c_tile), None

                    (ns, ni_, nb_), _ = lax.scan(_tile_step, (cs, ci_, cb_), (t_ar, rel_t, loc_t))
                    return (
                        jnp.where(in_s[:, None], ns, cs),
                        jnp.where(in_s[:, None], ni_, ci_),
                        jnp.where(in_s[:, None], nb_, cb_) if need_pub else cb_,
                    )

                return lax.cond(has_qs, _run_s, lambda st: st, carry)

            return lax.fori_loop(0, s_max, _seq_body, (acc_sc, acc_id, acc_bsc))

        init_sc = jnp.full((t_loc, k_top), jnp.float32(-jnp.inf), jnp.float32)
        init_id = jnp.full((t_loc, k_top), jnp.int32(-1), jnp.int32)
        init_bs = jnp.full((t_loc, n_blk_pad if need_pub else 1), jnp.float32(-jnp.inf), jnp.float32)
        cb_in = cand_bitmap if use_cbm else jnp.ones((t_loc, 1), dtype=jnp.bool_)
        if pool_ax is not None and int(ring_size) > 1:
            perm = [(i, (i + 1) % int(ring_size)) for i in range(int(ring_size))]

            def _ring(_step: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
                qc, wc, pc, sc, vc, cbc, asc, aid, abs_ = carry
                nsc, nid, nbs = _local_score_step(qc, wc, pc, sc, vc, cbc, asc, aid, abs_)
                return lax.ppermute((qc, wc, pc, sc, vc, cbc, nsc, nid, nbs), pool_ax, perm)

            _, _, _, _, _, _, fin_sc, fin_id, fin_bs = lax.fori_loop(0, int(ring_size), _ring, (qi, wi, pos_i, seq_i, val_l, cb_in, init_sc, init_id, init_bs))
        else:
            fin_sc, fin_id, fin_bs = _local_score_step(qi, wi, pos_i, seq_i, val_l, cb_in, init_sc, init_id, init_bs)

        vis_q = jnp.minimum(kvl_i[jnp.clip(seq_i, 0, s_max - 1)] // jnp.int32(ratio), (pos_i + jnp.int32(1)) // jnp.int32(ratio))
        tv = val_l[:, None] & jnp.isfinite(fin_sc) & (fin_id >= 0) & (fin_id < vis_q[:, None])
        ti = jnp.where(tv, fin_id, jnp.int32(-1)).astype(jnp.int32)
        if need_pub:
            bsc = fin_bs[:, :n_cand_blk]
            tail_b = jnp.clip(jnp.maximum(vis_q - jnp.int32(1), jnp.int32(0)) // jnp.int32(cand_bsz), 0, n_cand_blk - 1)
            bsc = bsc.at[jnp.arange(t_loc, dtype=jnp.int32), tail_b].set(jnp.where(val_l & (vis_q > 0), jnp.float32(jnp.inf), jnp.float32(-jnp.inf)))
            _, cids = lax.top_k(jnp.where(jnp.isnan(bsc), jnp.float32(jnp.inf), bsc), min(int(cand_topk_blk), n_cand_blk))
            ok_c = (jnp.take_along_axis(bsc, cids, axis=-1) > jnp.float32(-jnp.inf)) & val_l[:, None]
            pub_o = jnp.zeros((t_loc, n_cand_blk), dtype=jnp.bool_).at[jnp.arange(t_loc, dtype=jnp.int32)[:, None], jnp.where(ok_c, cids, jnp.int32(n_cand_blk))].set(True, mode="drop")
        else:
            pub_o = jnp.ones((t_loc, n_cand_blk), dtype=jnp.bool_)
        return ti, tv, pub_o

    return lax.cond(early_exit, _fast_path, _common_path, None)


def _merge_o_l_m(jnp: Any, o1: Any, l1: Any, m1: Any, o2: Any, l2: Any, m2: Any) -> Tuple[Any, Any, Any]:
    m_new = jnp.maximum(m1, m2)
    w1 = jnp.where(m1 > jnp.float32(-1e20), jnp.exp(m1 - m_new), jnp.float32(0.0))
    w2 = jnp.where(m2 > jnp.float32(-1e20), jnp.exp(m2 - m_new), jnp.float32(0.0))
    return o1 * w1[:, :, None] + o2 * w2[:, :, None], l1 * w1 + l2 * w2, m_new


def _attend_page_online(jnp: Any, lax: Any, q_c: Any, k_pg: Any, v_pg: Any, mask_2d: Any, scale: Any, cdt: Any, o_s: Any, l_s: Any, m_s: Any) -> Tuple[Any, Any, Any]:
    logits = lax.dot_general(q_c.astype(cdt), k_pg.astype(cdt), (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32) * scale
    row_has = jnp.any(mask_2d, axis=1)
    lg = jnp.where(mask_2d[:, None, :], logits, jnp.float32(_NEG))
    mb = jnp.where(row_has[:, None], jnp.max(lg, axis=-1), jnp.float32(-1e30))
    mn = jnp.maximum(m_s, mb)
    alpha = jnp.where(m_s > jnp.float32(-1e20), jnp.exp(m_s - mn), jnp.float32(0.0))
    pw = jnp.where(mask_2d[:, None, :], jnp.exp(lg - mn[:, :, None]), jnp.float32(0.0))
    no = o_s * alpha[:, :, None] + lax.dot_general(pw.astype(cdt), v_pg.astype(cdt), (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return no, l_s * alpha + jnp.sum(pw, axis=-1), mn


def ring_q_swa_and_sparse_attn(
    q_rot: Any, kp: Any, vp: Any, pos_l: Any, val_l: Any, seq_id_l: Any, bt: Any, kv_lens: Any,
    *, g_pool: Optional[Any], topk_idx: Optional[Any], ratio: int, hd: int, swa_win: int, sink: Any,
    pool_ax: Optional[str], ring_size: int,
) -> Any:
    """Unified Ring-Q (`lax.ppermute` + online LSE + `attention_sinks`) paged SWA + sparse global attention."""
    jax, lax, jnp = sbind.require_worker_jax()
    t_loc, loc_qh, _ = (int(x) for x in q_rot.shape)
    bs, s_max, p_max = int(kp.shape[2]), int(bt.shape[0]), int(bt.shape[1])
    scale = jnp.float32(1.0 / math.sqrt(int(hd)))
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else q_rot.dtype
    use_g = bool(ratio > 0 and g_pool is not None)
    pb = int(g_pool.shape[2]) if use_g else 1
    _, lo, hi, _, ppr = _shard_bounds(lax, jnp, kp, pool_ax, ring_size)
    kvl_i = kv_lens.astype(jnp.int32)
    n_live_pg = (kvl_i + jnp.int32(bs - 1)) // jnp.int32(bs)
    p_ar = jnp.arange(p_max, dtype=jnp.int32)
    live_loc = (bt >= lo) & (bt < hi) & (p_ar[None, :] < n_live_pg[:, None])
    has_loc_s = jnp.any(live_loc, axis=1)
    ar_bs = jnp.arange(bs, dtype=jnp.int32)
    ar_pb = jnp.arange(pb, dtype=jnp.int32)
    t_ar = jnp.arange(t_loc, dtype=jnp.int32)[:, None]

    def _local_attend(qc: Any, pc: Any, sc: Any, vc: Any, tkc: Any) -> Tuple[Any, Any, Any]:
        o0 = jnp.zeros((t_loc, loc_qh, int(hd)), jnp.float32)
        l0 = jnp.zeros((t_loc, loc_qh), jnp.float32)
        m0 = jnp.full((t_loc, loc_qh), jnp.float32(-1e30), jnp.float32)

        def _seq_body(s: Any, acc: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
            in_s = vc & (sc == s)
            has_qs = jnp.any(in_s) & has_loc_s[s]

            def _do_seq(st: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                bt_s = bt[s].astype(jnp.int32)
                loc_s = live_loc[s]
                min_p = jnp.min(jnp.where(in_s, pc, jnp.int32(1 << 30)))
                max_p = jnp.max(jnp.where(in_s, pc, jnp.int32(0)))
                pg_lo = jnp.maximum((min_p - jnp.int32(swa_win) + jnp.int32(1)) // jnp.int32(bs), jnp.int32(0)) if swa_win > 0 else jnp.int32(0)
                pg_hi = jnp.minimum(max_p // jnp.int32(bs), jnp.int32(p_max - 1))

                def _swa_page(p: Any, swa_st: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                    is_ok = loc_s[p]

                    def _run_pg(cur: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                        rel = bt_s[p] - lo
                        r_s, lp = rel // jnp.int32(ppr), rel % jnp.int32(ppr)
                        k_pg, v_pg = kp[r_s, lp], vp[r_s, lp]
                        k_pos = p * jnp.int32(bs) + ar_bs
                        diff = pc[:, None] - k_pos[None, :]
                        m_ok = in_s[:, None] & (k_pos[None, :] < kvl_i[s]) & (diff >= 0) & ((diff < jnp.int32(swa_win)) if swa_win > 0 else True)
                        return _attend_page_online(jnp, lax, qc, k_pg, v_pg, m_ok, scale, cdt, cur[0], cur[1], cur[2])

                    return lax.cond(is_ok, _run_pg, lambda cur: cur, swa_st)

                st_swa = lax.fori_loop(pg_lo, pg_hi + jnp.int32(1), _swa_page, st)
                if not use_g:
                    return st_swa
                caus_lim = jnp.minimum(kvl_i[s] // jnp.int32(ratio), (pc + jnp.int32(1)) // jnp.int32(ratio))
                if tkc is not None:
                    tk_pg = tkc // jnp.int32(pb)
                    tk_ok = in_s[:, None] & (tkc >= 0) & (tk_pg < jnp.int32(p_max))
                    pg_hit = jnp.zeros((p_max + 1,), jnp.bool_).at[jnp.where(tk_ok, tk_pg, jnp.int32(p_max))].set(True, mode="drop")[:p_max] & loc_s
                else:
                    max_c = jnp.max(jnp.where(in_s, caus_lim, jnp.int32(0)))
                    pg_hit = loc_s & ((p_ar * jnp.int32(pb)) < max_c)
                n_hit = jnp.sum(pg_hit.astype(jnp.int32))
                hit_idx = jnp.cumsum(pg_hit.astype(jnp.int32)) - jnp.int32(1)
                hit_pgs = jnp.zeros((p_max,), jnp.int32).at[jnp.where(pg_hit, hit_idx, jnp.int32(p_max))].set(p_ar, mode="drop")

                def _g_page(hi_i: Any, g_st: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
                    p = hit_pgs[hi_i]
                    rel = bt_s[p] - lo
                    r_s, lp = rel // jnp.int32(ppr), rel % jnp.int32(ppr)
                    g_pg = g_pool[r_s, lp]
                    slot_lo = p * jnp.int32(pb)
                    slot_pos = slot_lo + ar_pb
                    if tkc is not None:
                        in_pg = (tkc >= slot_lo) & (tkc < slot_lo + jnp.int32(pb))
                        rel_sl = jnp.where(in_pg, tkc - slot_lo, jnp.int32(pb))
                        sel_hit = jnp.zeros((t_loc, pb + 1), jnp.bool_).at[t_ar, rel_sl].set(True, mode="drop")[:, :pb]
                    else:
                        sel_hit = jnp.ones((t_loc, pb), dtype=jnp.bool_)
                    m_ok = in_s[:, None] & (slot_pos[None, :] < caus_lim[:, None]) & sel_hit
                    return _attend_page_online(jnp, lax, qc, g_pg, g_pg, m_ok, scale, cdt, g_st[0], g_st[1], g_st[2])

                return lax.fori_loop(0, n_hit, _g_page, st_swa)

            return lax.cond(has_qs, _do_seq, lambda st: st, acc)

        return lax.fori_loop(0, s_max, _seq_body, (o0, l0, m0))

    o_init = jnp.zeros((t_loc, loc_qh, int(hd)), jnp.float32)
    l_init = jnp.zeros((t_loc, loc_qh), jnp.float32)
    m_init = jnp.full((t_loc, loc_qh), jnp.float32(-1e30), jnp.float32)
    pos_i, seq_i = pos_l.astype(jnp.int32), seq_id_l.astype(jnp.int32)
    if pool_ax is not None and int(ring_size) > 1:
        perm = [(i, (i + 1) % int(ring_size)) for i in range(int(ring_size))]
        tk_init = topk_idx if (use_g and topk_idx is not None) else jnp.zeros((1,), jnp.int32)

        def _ring_step(_step: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
            qc, pc, sc, vc, tkc, oa, la, ma = carry
            active = jnp.any(vc & has_loc_s[jnp.clip(sc, 0, s_max - 1)])

            def _do(_: Any) -> Tuple[Any, Any, Any]:
                so, sl, sm = _local_attend(qc, pc, sc, vc, tkc if (use_g and topk_idx is not None) else None)
                return _merge_o_l_m(jnp, oa, la, ma, so, sl, sm)

            no, nl, nm = lax.cond(active, _do, lambda _: (oa, la, ma), None)
            return lax.ppermute((qc, pc, sc, vc, tkc, no, nl, nm), pool_ax, perm)

        _, _, _, _, _, acc_o, acc_l, acc_m = lax.fori_loop(0, int(ring_size), _ring_step, (q_rot, pos_i, seq_i, val_l, tk_init, o_init, l_init, m_init))
    else:
        acc_o, acc_l, acc_m = _local_attend(q_rot, pos_i, seq_i, val_l, topk_idx if use_g else None)

    if sink is not None:
        sb = sink.astype(jnp.float32)[None, :]
        m_fin = jnp.maximum(acc_m, sb)
        wa = jnp.where(acc_m > jnp.float32(-1e20), jnp.exp(acc_m - m_fin), jnp.float32(0.0))
        l_fin = acc_l * wa + jnp.exp(sb - m_fin)
        o_fin = acc_o * wa[:, :, None]
    else:
        l_fin, o_fin = acc_l, acc_o
    return jnp.where(val_l[:, None, None] & (l_fin[:, :, None] > jnp.float32(0.0)), o_fin / jnp.maximum(l_fin[:, :, None], jnp.float32(1e-12)), jnp.float32(0.0)).astype(q_rot.dtype)


def decode_produce_compressed_kv(
    h_l: Any, comp_w: Dsv41CompStepWeights, g_pool: Any, idx_pool: Any, csa_pool: Any,
    pos_l: Any, val_l: Any, bt: Any, *, ratio: int, params: Dsv41ModelParams,
) -> Tuple[Any, Any, Any]:
    """Decode-phase in-place compressed KV + indexer KV + CSA state update."""
    _, lax, jnp = sbind.require_worker_jax()
    hd, eps, rd, bs = int(comp_w.wkv.shape[0]), float(params.rms_norm_eps), int(params.qk_rope_head_dim), int(idx_pool.shape[-2]) * int(ratio)
    h_b = h_l.astype(jnp.bfloat16)
    vals_l = lax.dot_general(h_b, comp_w.wkv.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    sc_l = lax.dot_general(h_b, comp_w.wgate.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) if ratio == 2 else None
    if ratio == 2:
        prev_p = jnp.maximum(pos_l - 1, 0)
        prev0 = csa_pool[0, bt[jnp.arange(int(pos_l.shape[0])), jnp.clip(prev_p // bs, 0, int(bt.shape[1]) - 1)], prev_p % bs].astype(jnp.float32)
        pv, ps = jnp.stack([prev0[:, :hd], vals_l], axis=1), jnp.stack([prev0[:, hd:], sc_l], axis=1)
        ew = jnp.exp(ps - jnp.max(ps, axis=1, keepdims=True))
        lat = base_norms.rms_norm(jnp.sum(pv * (ew / jnp.sum(ew, axis=1, keepdims=True)), axis=1), comp_w.norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16)
        st_rows = jnp.concatenate([vals_l, sc_l], axis=-1).astype(csa_pool.dtype)
    else:
        lat, st_rows = base_norms.rms_norm(vals_l, comp_w.norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), None
    ca, sa = _yarn_cs((pos_l // ratio) * ratio, params, jnp)
    g_k = rope.apply_tail_rope(lat, ca, sa, rd, inverse=False)
    idx_k = rope.apply_tail_rope(base_norms.rms_norm(lax.dot_general(lat, comp_w.wk.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16), comp_w.k_norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), ca, sa, rd, inverse=False)
    epp, slots, is_bnd = bs // ratio, pos_l // ratio, val_l & (((pos_l + 1) % ratio) == 0)
    blk = bt[jnp.arange(pos_l.shape[0]), jnp.clip(slots // epp, 0, bt.shape[1] - 1)]
    bg = jnp.where(is_bnd, blk, g_pool.shape[1])
    return (
        g_pool.at[0, bg, slots % epp].set(g_k.astype(g_pool.dtype), mode="drop"),
        idx_pool.at[0, bg, slots % epp].set(idx_k.astype(idx_pool.dtype), mode="drop"),
        csa_pool.at[0, jnp.where(val_l, blk, csa_pool.shape[1]), pos_l % bs].set(st_rows, mode="drop") if (ratio == 2 and st_rows is not None) else csa_pool,
    )


def _attn_stats(scores: Any, mask_b: Any, v: Any) -> Tuple[Any, Any, Any]:
    jax, lax, jnp = sbind.require_worker_jax()
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else v.dtype
    sm = jnp.where(mask_b, scores, jnp.float32(_NEG))
    m = jnp.max(sm, axis=-1)
    pw = jnp.where(mask_b, jnp.exp(sm - m[..., None]), jnp.float32(0.0))
    return lax.dot_general(pw.astype(cdt), v.astype(cdt), (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32), jnp.sum(pw, axis=-1), m


def decode_select_topk(
    h_l: Any, q_a: Any, idx_w: Dsv41IndexerWeights, i_ctx: Any, cos1: Any, sin1: Any,
    pos_l: Any, val_l: Any, *, ratio: int, params: Dsv41ModelParams,
    cand_mode: str = "plain", cand_bitmap: Optional[Any] = None,
    cand_bsz: int = 8, cand_topk_blk: int = 2048, cand_ratio: Optional[int] = None,
) -> Tuple[Any, Any, Any]:
    """Fixed-shape decode Top-K (returns fixed tensors even when `n_slots <= topk`, zero `None` splits)."""
    jax, lax, jnp = sbind.require_worker_jax()
    nh, dh, rd, nr = int(params.indexer_heads), int(params.indexer_head_dim), int(params.qk_rope_head_dim), int(h_l.shape[0])
    n_slots, topk = int(i_ctx.shape[1]), int(params.index_topk)
    n_blk = max(1, (n_slots + cand_bsz - 1) // cand_bsz)
    if n_slots <= topk:
        vis = (pos_l + 1) // ratio
        ar_k = jnp.arange(topk, dtype=jnp.int32)[None, :]
        tv = val_l[:, None] & (ar_k < vis[:, None])
        return jnp.where(tv, ar_k, jnp.int32(-1)).astype(jnp.int32), tv, jnp.ones((nr, n_blk), dtype=jnp.bool_)
    qi = rope.apply_tail_rope(linear.fast_linear_tpu(q_a, idx_w.wq_b, idx_w.wq_b_scale, out_dtype=q_a.dtype).reshape(nr, nh, dh), cos1, sin1, rd)
    wi = linear.fast_linear_tpu(h_l, idx_w.weights_proj, out_dtype=jnp.float32) * jnp.float32((dh * nh) ** -0.5)
    logits = jnp.sum(jax.nn.relu(lax.dot_general(qi.astype(jnp.bfloat16), i_ctx.astype(jnp.bfloat16), (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32)) * wi[:, :, None], axis=1)
    vis = (pos_l + 1) // ratio
    masked = jnp.where(val_l[:, None] & (jnp.arange(n_slots, dtype=jnp.int32)[None, :] < vis[:, None]), logits, jnp.float32(-jnp.inf))
    pub = jnp.ones((nr, n_blk), dtype=jnp.bool_)
    if cand_mode == "publish" and n_blk > cand_topk_blk:
        pad = n_blk * cand_bsz - n_slots
        bsc = jnp.max((jnp.pad(masked, ((0, 0), (0, pad)), constant_values=jnp.float32(-jnp.inf)) if pad else masked).reshape(nr, n_blk, cand_bsz), axis=-1)
        bsc = bsc.at[jnp.arange(nr, dtype=jnp.int32), jnp.clip(jnp.maximum(vis - 1, 0) // cand_bsz, 0, n_blk - 1)].set(jnp.where(val_l & (vis > 0), jnp.float32(jnp.inf), jnp.float32(-jnp.inf)))
        _, cids = lax.top_k(jnp.where(jnp.isnan(bsc), jnp.float32(jnp.inf), bsc), min(cand_topk_blk, n_blk))
        pub = jnp.zeros((nr, n_blk), dtype=jnp.bool_).at[jnp.arange(nr, dtype=jnp.int32)[:, None], jnp.where((jnp.take_along_axis(bsc, cids, axis=-1) > jnp.float32(-jnp.inf)) & val_l[:, None], cids, jnp.int32(n_blk))].set(True, mode="drop")
    elif cand_mode == "restricted" and cand_bitmap is not None:
        blk_i = _cand_blk_indices(jnp, jnp.arange(n_slots, dtype=jnp.int32), cur_ratio=ratio, cand_ratio=cand_ratio, cand_bsz=cand_bsz, n_slots=n_slots, cbc_cols=int(cand_bitmap.shape[1]))
        masked = jnp.where(cand_bitmap[:, blk_i], masked, jnp.float32(-jnp.inf))
    _, tidx = lax.top_k(jnp.where(jnp.isnan(masked), jnp.float32(jnp.inf), masked), topk)
    tv = jnp.isfinite(jnp.take_along_axis(masked, tidx, axis=-1)) & val_l[:, None] & (tidx < vis[:, None])
    return jnp.where(tv, tidx, jnp.int32(-1)).astype(jnp.int32), tv, pub


def decode_swa_and_dual_attn(
    q_rot: Any, k_rot: Any, kp: Any, vp: Any, pos_l: Any, val_l: Any, bt: Any,
    *, g_ctx: Any, topk_idx: Any, topk_val: Any, ratio: int, hd: int, swa_win: int, sink: Any,
) -> Tuple[Any, Any, Any]:
    """Decode-phase local SWA + global compressed sparse attention over DP-sharded pools."""
    jax, lax, jnp = sbind.require_worker_jax()
    bs, scale = int(kp.shape[-2]), jnp.float32(1.0 / math.sqrt(hd))
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else q_rot.dtype
    b_l, ppr_bt = int(pos_l.shape[0]), int(bt.shape[1])
    bw = jnp.where(val_l, bt[jnp.arange(b_l), jnp.clip(pos_l // bs, 0, ppr_bt - 1)], kp.shape[1])
    kp = kp.at[0, bw, pos_l % bs].set(k_rot.astype(kp.dtype), mode="drop")
    vp = vp.at[0, bw, pos_l % bs].set(k_rot.astype(vp.dtype), mode="drop")
    win_p = min(ppr_bt, (swa_win + bs - 1) // bs + 1) if swa_win > 0 else ppr_bt
    log_p = jnp.clip(pos_l // bs, 0, ppr_bt - 1)[:, None] + jnp.arange(-win_p + 1, 1, dtype=jnp.int32)[None, :]
    k_ctx = kp[0, jnp.take_along_axis(bt, jnp.clip(log_p, 0, ppr_bt - 1), axis=1)].reshape(b_l, win_p * bs, hd).astype(cdt)
    diff = pos_l[:, None] - (log_p[:, :, None] * bs + jnp.arange(bs, dtype=jnp.int32)[None, None, :]).reshape(b_l, win_p * bs)
    smask = (diff >= 0) & jnp.broadcast_to((log_p >= 0)[:, :, None], (b_l, win_p, bs)).reshape(b_l, win_p * bs) & val_l[:, None] & ((diff < swa_win) if swa_win > 0 else True)
    swa_acc, swa_l, swa_m = _attn_stats(lax.dot_general(q_rot.astype(cdt), k_ctx, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * scale, smask[:, None, :], k_ctx)
    sb = None if sink is None else sink.astype(jnp.float32)[None, :]
    if ratio == 0 or g_ctx is None:
        m_a = swa_m if sb is None else jnp.maximum(swa_m, sb)
        ws = jnp.exp(swa_m - m_a)
        l_a, acc_a = swa_l * ws + (jnp.exp(sb - m_a) if sb is not None else 0.0), swa_acc * ws[:, :, None]
    else:
        qf = q_rot.astype(cdt)
        if topk_idx is not None and topk_val is not None:
            gs = g_ctx[jnp.arange(pos_l.shape[0], dtype=jnp.int32)[:, None], jnp.clip(topk_idx, 0, int(g_ctx.shape[1]) - 1)].astype(cdt)
            g_acc, g_l, g_m = _attn_stats(lax.dot_general(qf, gs, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * scale, topk_val[:, None, :], gs)
        else:
            g_acc, g_l, g_m = _attn_stats(lax.dot_general(qf, g_ctx.astype(cdt), (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * scale, (val_l[:, None] & (jnp.arange(int(g_ctx.shape[1]), dtype=jnp.int32)[None, :] < ((pos_l + 1) // ratio)[:, None]))[:, None, :], g_ctx)
        m_a = jnp.maximum(swa_m, g_m) if sb is None else jnp.maximum(jnp.maximum(swa_m, g_m), sb)
        ws, wg = jnp.exp(swa_m - m_a), jnp.exp(g_m - m_a)
        l_a = swa_l * ws + g_l * wg + (jnp.exp(sb - m_a) if sb is not None else 0.0)
        acc_a = swa_acc * ws[:, :, None] + g_acc * wg[:, :, None]
    return jnp.where(val_l[:, None, None] & (l_a[:, :, None] > 0.0), acc_a / jnp.maximum(l_a[:, :, None], 1e-12), jnp.float32(0.0)).astype(q_rot.dtype), kp, vp
