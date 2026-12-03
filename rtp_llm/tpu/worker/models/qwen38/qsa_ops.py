# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next QSA projection, paged pool+ring update, QsaPagedAttn dispatch, and TP helpers."""
from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda, gqa_rpa
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms, ple as ple_mod, rope as rope_mod
from rtp_llm.tpu.worker.runtime import spmd_mesh

from . import pool_sharding, qsa_paged_attn, tp_dense_sharding
from .batch_types import QsaIndexerWeights, QsaLayerWeights, _f8_pair_1l, _linear, _mrope_cos_sin

_NEG = -1e9
_ATOL_TOPK = -1e8
_SAL_PAGE = 128
_SAL_SEQS = 64


class QsaCpMeta(NamedTuple):
    pos_all: Any
    seq_all: Any
    val_all: Any
    st_all: Any
    rope_pos_all: Any
    cos_l: Any
    sin_l: Any
    blk_seq: Any
    blk_complete: Any
    blk_pos0: Any
    blk_pos_end: Any
    cos_b: Any
    sin_b: Any
    last_valid_rank: Any
    k_blk_ok_l: Any


def _is_3d_rope(arr: Any) -> bool:
    return arr is not None and int(arr.ndim) == 2 and int(arr.shape[0]) == 3


def _qsa_project(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: QsaLayerWeights, mixed: Any,
    fp8_qi: Any = None, *, decode_fp8: bool = False,
) -> Tuple[Any, ...]:
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    ni, di = int(cfg.indexer_n_heads), int(cfg.indexer_head_dim)
    dt = jnp.bfloat16 if w.o_proj.dtype != jnp.float32 else jnp.float32
    hf = mixed if decode_fp8 else jnp.asarray(mixed, dt)
    qd, qki, tl = ni * di, w.qkv_idx_proj, int(mixed.shape[0])
    w0, w1, ir = ht * 2 * d, kvh * d, (ni + 1) * di
    if qki is not None and fp8_qi is not None and (decode_fp8 or str(jax.default_backend()) == "tpu"):
        f = _linear(lax, jnp, hf, qki, fp8_qi) if decode_fp8 else lin_mod.fp8_dense_dot(hf, qki, fp8_qi, lax=lax, jnp=jnp)
        qf, kf, vf, qk = f[:, :w0], f[:, w0 : w0 + w1], f[:, w0 + w1 : w0 + 2 * w1], f[:, w0 + 2 * w1 : w0 + 2 * w1 + ir]
    elif qki is not None:
        qf, kf, vf, qk = lin_mod.merged_linear_bf16(hf, qki, (w0, w1, w1, ir), lax=lax, jnp=jnp)
    else:
        qk, qf, kf, vf = (
            lin_mod.bf16_dot(hf, m, lax=lax, jnp=jnp)
            for m in (w.indexer.index_qk_proj, w.q_proj, w.k_proj, w.v_proj)
        )
    qg = qf.reshape(tl, ht, 2 * d)
    q_idx = norms.zero_centered_rms_norm(qk[:, :qd].reshape(tl, ni, di), w.indexer.q_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    q_att = norms.zero_centered_rms_norm(qg[..., :d], w.q_norm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    k_nrm = norms.zero_centered_rms_norm(kf.reshape(tl, kvh, d), w.k_norm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    return dt, q_idx, q_att, qg[..., d:].reshape(tl, ht * d), k_nrm, vf.reshape(tl, kvh, d), qk[:, qd:]


def _blk_hit_mask(jnp: Any, sel: Any, n_blk: int) -> Any:
    rows = jnp.arange(int(sel.shape[0]), dtype=jnp.int32)[:, None]
    return jnp.zeros((int(sel.shape[0]), n_blk + 1), jnp.bool_).at[rows, jnp.where(sel >= 0, sel, n_blk)].set(True)[:, :n_blk]


def _blk_meta(jnp: Any, pos: Any, val: Any, seq: Any, c: int) -> Tuple[Any, Any, Any, Any]:
    t = int(pos.shape[0])
    nb = (t + c - 1) // c
    pad = nb * c - t
    r = lambda a: (jnp.pad(a, ((0, pad),)) if pad else a).reshape(nb, c)
    p2, v2, s2 = r(pos), r(val), r(seq)
    return jnp.all(v2, 1) & jnp.all(s2 == s2[:, :1], 1), s2[:, 0], p2[:, 0], p2[:, -1]


def _sparse_mask(qs: Any, ks: Any, qv: Any, kv: Any, qp: Any, kp: Any, hit: Any, qt: Any) -> Any:
    return (
        (qs[:, None] == ks[None, :]) & qv[:, None] & kv[None, :] & (kp[None, :] <= qp[:, None])
        & (hit | (kp[None, :] >= qt[:, None]))
    )


def _pad_tiles(jnp: Any, a: Any, n_t: int, tile: int, pad: int, cv: Any = 0) -> Any:
    if pad:
        a = jnp.pad(a, ((0, pad),) + ((0, 0),) * (a.ndim - 1), constant_values=cv)
    return a.reshape((n_t, tile) + tuple(int(d) for d in a.shape[1:]))


def _build_cp_meta(
    jnp: Any, lax: Any, cfg: Any, pos_l: Any, seq_l: Any, val_l: Any, st_l: Any, *,
    cp_axis: str, cp_size: int, rope_pos_l: Any = None,
) -> QsaCpMeta:
    tl, c = int(pos_l.shape[0]), int(cfg.indexer_compress_ratio)
    ta = tl * int(cp_size)
    if int(cp_size) > 1:
        packed = jnp.stack([pos_l.astype(jnp.int32), seq_l.astype(jnp.int32), val_l.astype(jnp.int32), st_l.astype(jnp.int32)], -1)
        ps = lax.all_gather(packed, cp_axis, axis=0, tiled=True)
        pa, sa, va, sta = ps[:, 0], ps[:, 1], (ps[:, 2] != 0), (ps[:, 3] != 0)
        rpa = lax.all_gather(rope_pos_l.T.astype(jnp.int32), cp_axis, axis=0, tiled=True).T if rope_pos_l is not None else None
    else:
        pa, sa, va, sta = pos_l.astype(jnp.int32), seq_l.astype(jnp.int32), val_l.astype(jnp.bool_), st_l.astype(jnp.bool_)
        rpa = rope_pos_l.astype(jnp.int32) if rope_pos_l is not None else None
    cl, sl = _mrope_cos_sin(jnp, rope_pos_l if rope_pos_l is not None else pos_l, cfg, is_3d=_is_3d_rope(rope_pos_l))
    bok, bseq, bp0, bpe = _blk_meta(jnp, pa, va, sa, c)
    nb = (ta + c - 1) // c
    pad = nb * c - ta
    if _is_3d_rope(rpa):
        cb, sb = _mrope_cos_sin(jnp, (jnp.pad(rpa, ((0, 0), (0, pad))) if pad else rpa)[:, ::c], cfg, is_3d=True)
    else:
        cb, sb = _mrope_cos_sin(jnp, bp0, cfg, is_3d=False)
    lvr = jnp.maximum(jnp.where(va, jnp.arange(ta, dtype=jnp.int32) // jnp.int32(tl), jnp.int32(-1)).max(), jnp.int32(0))
    k_ok_all = bok[jnp.arange(ta, dtype=jnp.int32) // c]
    k_ok_l = lax.dynamic_slice(k_ok_all, (lax.axis_index(cp_axis) * jnp.int32(tl),), (tl,)) if int(cp_size) > 1 else k_ok_all
    return QsaCpMeta(
        pos_all=pa, seq_all=sa, val_all=va, st_all=sta, rope_pos_all=rpa,
        cos_l=cl, sin_l=sl, blk_seq=bseq, blk_complete=bok, blk_pos0=bp0,
        blk_pos_end=bpe, cos_b=cb, sin_b=sb, last_valid_rank=lvr, k_blk_ok_l=k_ok_l,
    )


def _qsa_project_tp_sp(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: QsaLayerWeights, mixed_loc: Any, *,
    tp_axis: str, tp_size: int, fp8_q: Any = None,
) -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Megatron-SP TP QSA projection returning full ``t_pad`` K/V/raw + head-sharded Q/gate."""
    is_tpu = str(jax.default_backend()) == "tpu"
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    ni, di = int(cfg.indexer_n_heads), int(cfg.indexer_head_dim)
    ht_loc, t_loc = ht // tp_size, int(mixed_loc.shape[0])
    t_pad = t_loc * tp_size
    dt = jnp.bfloat16 if w.o_proj.dtype != jnp.float32 else jnp.float32
    m_loc = jnp.asarray(mixed_loc, dt)
    m_all = tp_dense_sharding.tp_sp_allgather(lax, m_loc, tp_axis, tp_size)
    q_f8 = (fp8_q[0], fp8_q[1], fp8_q[4]) if (is_tpu and fp8_q and len(fp8_q) >= 6) else None
    kvi_f8 = (fp8_q[6], fp8_q[7], fp8_q[8]) if (is_tpu and fp8_q and len(fp8_q) >= 9) else None
    qf = lin_mod.fp8_dense_dot(m_all, w.q_proj, q_f8, lax=lax, jnp=jnp)
    ir, qd = (ni + 1) * di, ni * di
    exp_repl = 2 * kvh * d + ir
    kvi_sharded = int(w.qkv_idx_proj.shape[0]) != exp_repl
    if kvi_sharded:
        kvh_loc = kvh // tp_size
        kvi = lin_mod.fp8_dense_dot(m_all, w.qkv_idx_proj, kvi_f8, lax=lax, jnp=jnp)
        kf_p = kvi[:, : kvh_loc * d].reshape(t_pad, kvh_loc, d)
        vf_p = kvi[:, kvh_loc * d : 2 * kvh_loc * d].reshape(t_pad, kvh_loc, d)
        kf = lax.all_gather(kf_p, tp_axis, axis=1, tiled=True).reshape(t_pad, kvh, d)
        vf = lax.all_gather(vf_p, tp_axis, axis=1, tiled=True).reshape(t_pad, kvh, d)
        qk = kvi[:, 2 * kvh_loc * d :]
    else:
        kvi_loc = lin_mod.fp8_dense_dot(m_loc, w.qkv_idx_proj, kvi_f8, lax=lax, jnp=jnp)
        kvi = tp_dense_sharding.tp_sp_allgather(lax, kvi_loc, tp_axis, tp_size)
        kf = kvi[:, : kvh * d].reshape(t_pad, kvh, d)
        vf = kvi[:, kvh * d : 2 * kvh * d].reshape(t_pad, kvh, d)
        qk = kvi[:, 2 * kvh * d :]
    qg = qf.reshape(t_pad, ht_loc, 2 * d)
    q_idx = norms.zero_centered_rms_norm(qk[:, :qd].reshape(t_pad, ni, di), w.indexer.q_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    q_att = norms.zero_centered_rms_norm(qg[..., :d], w.q_norm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    k_nrm = norms.zero_centered_rms_norm(kf, w.k_norm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    return dt, q_idx, q_att, qg[..., d:].reshape(t_pad, ht_loc * d), k_nrm, vf, qk[:, qd:]


def _update_qsa_pools_and_ring(
    jnp: Any, lax: Any, cfg: Any, w_idx: QsaIndexerWeights, *,
    k_all: Any, v_all: Any, raw_all: Any, pos_all: Any, seq_all: Any, val_all: Any, rope_pos_all: Any,
    qk_p: Any, qv_p: Any, qi_fp8: Any, qi_scale: Any, qi_bf16: Any, init_ring: Any,
    page_table: Any, prev_i32: Any, has_init: Any, open_blk_pos0: Any,
    rk: Any, slot_meta: pool_sharding.ShardedSlotMeta, p_max: int, nb_pad: int,
    ring_tap_tok: Optional[int] = None, n_seq_i32: Any = None,
) -> Tuple[Any, ...]:
    pt, c, di = int(qk_p.shape[1]), int(cfg.indexer_compress_ratio), int(cfg.indexer_head_dim)
    pb, s_max, t_pad = int(qi_fp8.shape[1]), int(page_table.shape[0]), int(raw_all.shape[0])
    bpr, kvh, d = int(qk_p.shape[0]), int(qk_p.shape[2]), int(qk_p.shape[3])
    pos_i = pos_all.astype(jnp.int32)
    seq_i = seq_all.astype(jnp.int32)
    val_b = val_all.astype(jnp.bool_)
    pg_t = page_table[jnp.clip(seq_i, 0, s_max - 1), jnp.clip(pos_i // jnp.int32(pt), 0, p_max - 1)]
    g_kv = jnp.where(val_b & (pg_t >= 0), pg_t * jnp.int32(pt) + (pos_i % jnp.int32(pt)), jnp.int32(-1))
    l_kv = pool_sharding.local_page_rows(jnp, g_kv, pt, rk, slot_meta)
    qk_new = qk_p.reshape(bpr * pt, kvh, d).at[l_kv].set(jnp.asarray(k_all, qk_p.dtype), mode="drop").reshape(bpr, pt, kvh, d)
    qv_new = qv_p.reshape(bpr * pt, kvh, d).at[l_kv].set(jnp.asarray(v_all, qv_p.dtype), mode="drop").reshape(bpr, pt, kvh, d)

    eff_prev = jnp.where(has_init, jnp.asarray(prev_i32, jnp.int32), jnp.int32(0))
    ar_t, ar_c = jnp.arange(t_pad, dtype=jnp.int32), jnp.arange(c, dtype=jnp.int32)
    is_new_blk = val_b & (((pos_i % jnp.int32(c)) == jnp.int32(0)) | ((ar_t == jnp.int32(0)) & has_init))
    tok_blk = jnp.cumsum(is_new_blk.astype(jnp.int32)) - jnp.int32(1)
    nb_cap = max(int(nb_pad), min(t_pad, (t_pad // c) + max(1, s_max)))
    w_idx_t = jnp.where(val_b, jnp.clip(tok_blk, 0, nb_cap - 1), jnp.int32(nb_cap))
    blk_sum = jnp.zeros((nb_cap + 1, di), jnp.float32).at[w_idx_t].add(raw_all.astype(jnp.float32), mode="drop")[:-1]
    blk_cnt = jnp.zeros((nb_cap + 1,), jnp.int32).at[w_idx_t].add(jnp.int32(1), mode="drop")[:-1]
    n_prev_open = eff_prev % jnp.int32(c)
    init_sum = jnp.sum(jnp.where(((ar_c < n_prev_open)[:, None]) & has_init, init_ring.astype(jnp.float32), jnp.float32(0.0)), axis=0)
    blk_sum = blk_sum.at[0].add(init_sum)
    blk_cnt = blk_cnt.at[0].add(jnp.where(has_init, n_prev_open, jnp.int32(0)))

    ts_arr = jnp.nonzero(is_new_blk, size=nb_cap, fill_value=-1)[0]
    ts_clip = jnp.maximum(ts_arr, jnp.int32(0))
    seq_u, blk_ord_u = seq_i[ts_clip], pos_i[ts_clip] // jnp.int32(c)
    pg_u = page_table[jnp.clip(seq_u, 0, s_max - 1), jnp.clip(blk_ord_u // jnp.int32(pb), 0, p_max - 1)]
    comp_u = (ts_arr >= jnp.int32(0)) & (pg_u >= jnp.int32(0)) & (blk_cnt == jnp.int32(c))
    g_blk_u = jnp.where(comp_u, pg_u * jnp.int32(pb) + (blk_ord_u % jnp.int32(pb)), jnp.int32(-1))
    l_blk_u = pool_sharding.local_page_rows(jnp, g_blk_u, pb, rk, slot_meta)

    pooled_u = norms.zero_centered_rms_norm(blk_sum / jnp.float32(c), w_idx.k_layernorm, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    if _is_3d_rope(rope_pos_all):
        rp_u = rope_pos_all[:, ts_clip]
        use_open = ((jnp.arange(nb_cap, dtype=jnp.int32) == jnp.int32(0)) & has_init & (n_prev_open > jnp.int32(0)))[None, :]
        pos3_u = jnp.where(use_open, jnp.asarray(open_blk_pos0, jnp.int32)[:, None], rp_u)
        cb, sb = _mrope_cos_sin(jnp, pos3_u, cfg, is_3d=True)
    else:
        cb, sb = _mrope_cos_sin(jnp, blk_ord_u * jnp.int32(c), cfg, is_3d=False)
    rot_u = rope_mod.apply_partial_rope(pooled_u[:, None, :], cb, sb, jnp=jnp)[:, 0, :]
    fp8_u, sc_u = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, lax, rot_u)
    qi_fp8_new = qi_fp8.reshape(bpr * pb, di).at[l_blk_u].set(fp8_u, mode="drop").reshape(bpr, pb, di)
    qi_scale_new = qi_scale.reshape(bpr * pb).at[l_blk_u].set(sc_u, mode="drop").reshape(bpr, pb)
    qi_bf16_new = qi_bf16.reshape(bpr * pb, di).at[l_blk_u].set(jnp.asarray(rot_u, qi_bf16.dtype), mode="drop").reshape(bpr, pb, di)

    n_seq0 = jnp.sum(val_b & (seq_i == jnp.int32(0)), dtype=jnp.int32)
    now0 = eff_prev + n_seq0
    n_rem = now0 % jnp.int32(c)
    pos_j = (now0 // jnp.int32(c)) * jnp.int32(c) + ar_c
    tidx_j = pos_j - eff_prev
    in_init = has_init & (ar_c < n_rem) & (pos_j < eff_prev)
    in_raw = (ar_c < n_rem) & (pos_j >= eff_prev) & (tidx_j >= jnp.int32(0)) & (tidx_j < jnp.int32(t_pad))
    new_ring = jnp.where(
        in_init[:, None], init_ring.astype(jnp.float32),
        jnp.where(in_raw[:, None], raw_all[jnp.clip(tidx_j, 0, t_pad - 1)].astype(jnp.float32), jnp.float32(0.0)),
    )
    if s_max > 1 and n_seq_i32 is not None:
        def _rings_multi(_: Any) -> Any:
            s_ar = jnp.arange(s_max, dtype=jnp.int32)[:, None]
            ms = val_b[None, :] & (seq_i[None, :] == s_ar)
            cnts = jnp.sum(ms.astype(jnp.int32), axis=1)
            ends = jnp.max(jnp.where(ms, ar_t[None, :], jnp.int32(-1)), axis=1)
            rems = cnts % jnp.int32(c)
            sts = ends + jnp.int32(1) - rems
            idx = jnp.clip(sts[:, None] + ar_c[None, :], 0, t_pad - 1)
            return jnp.where((ar_c[None, :] < rems[:, None])[:, :, None], raw_all[idx].astype(jnp.float32), jnp.float32(0.0))

        new_ring = lax.cond(
            jnp.asarray(n_seq_i32, jnp.int32) > jnp.int32(1),
            _rings_multi,
            lambda _: jnp.zeros((s_max, c, di), jnp.float32).at[0].set(new_ring.astype(jnp.float32)),
            None,
        )
    if ring_tap_tok is None:
        return qk_new, qv_new, qi_fp8_new, qi_scale_new, qi_bf16_new, new_ring
    n_taps = t_pad // max(1, int(ring_tap_tok))
    if n_taps <= 0:
        return qk_new, qv_new, qi_fp8_new, qi_scale_new, qi_bf16_new, new_ring, jnp.zeros((0, c, di), jnp.float32)
    now_t = eff_prev + (jnp.arange(n_taps, dtype=jnp.int32) + jnp.int32(1)) * jnp.int32(ring_tap_tok)
    n_rem_t = now_t % jnp.int32(c)
    pos_jt = ((now_t // jnp.int32(c)) * jnp.int32(c))[:, None] + ar_c[None, :]
    tidx_jt = pos_jt - eff_prev
    in_init_t = has_init & (ar_c[None, :] < n_rem_t[:, None]) & (pos_jt < eff_prev)
    in_raw_t = (ar_c[None, :] < n_rem_t[:, None]) & (pos_jt >= eff_prev) & (tidx_jt >= jnp.int32(0)) & (tidx_jt < jnp.int32(t_pad))
    ring_taps = jnp.where(
        in_init_t[:, :, None], init_ring[None, :, :].astype(jnp.float32),
        jnp.where(in_raw_t[:, :, None], raw_all[jnp.clip(tidx_jt, 0, t_pad - 1)].astype(jnp.float32), jnp.float32(0.0)),
    )
    return qk_new, qv_new, qi_fp8_new, qi_scale_new, qi_bf16_new, new_ring, ring_taps


def qsa_spmd_paged_forward(
    jax: Any, jnp: Any, lax: Any, cfg: Any, qsa_cfg: qsa_paged_attn.QsaPagedAttnConfig,
    w: QsaLayerWeights, mixed: Any, *,
    qk_p: Any, qv_p: Any, qi_fp8: Any, qi_scale: Any, qi_bf16: Any, init_ring: Any,
    page_table: Any, kv_lens: Any, pos_l: Any, seq_l: Any, val_l: Any, rope_pos_l: Any,
    pos_all: Any, seq_all: Any, val_all: Any, rope_pos_all: Any,
    prev_i32: Any, has_init: Any, open_blk_pos0: Any, tr_i32: Any,
    cp_axis: Optional[str], cp_size: int, tp_axis: Optional[str], tp_size: int,
    pool_rk: Any, slot_meta: pool_sharding.ShardedSlotMeta, nb_pad: int,
    fp8_q: Any = None, fp8_o: Any = None, cp_meta: Optional[QsaCpMeta] = None,
    ring_tap_tok: Optional[int] = None, n_seq_i32: Any = None,
) -> Tuple[Any, ...]:
    """Zero-recompile QSA prefill: update sharded paged pools first, then run ``qsa_paged_attn_forward``."""
    is_tp_sp = int(tp_size) > 1 and int(cp_size) <= 1 and tp_axis is not None
    is_tpu = str(jax.default_backend()) == "tpu"
    ht, d = int(cfg.num_attention_heads), int(cfg.head_dim)
    if is_tp_sp:
        tp_s = int(tp_size)
        dt, qi, qa, gt, kn, vn, rn = _qsa_project_tp_sp(
            jax, jnp, lax, cfg, w, mixed, tp_axis=tp_axis, tp_size=tp_s, fp8_q=fp8_q,
        )
        ca, sna = _mrope_cos_sin(jnp, rope_pos_all if rope_pos_all is not None else pos_all, cfg, is_3d=_is_3d_rope(rope_pos_all))
        qir, qr, k_all = rope_mod.apply_partial_rope(qi, ca, sna, jnp=jnp), rope_mod.apply_partial_rope(qa, ca, sna, jnp=jnp), rope_mod.apply_partial_rope(kn, ca, sna, jnp=jnp)
        v_all, raw_all = vn, rn
        pq_in, sq_in, vq_in = pos_all, seq_all, val_all
        ring_ax, ring_sz = tp_axis, tp_s
        ht_loc, t_attn = ht // tp_s, int(pos_all.shape[0])
        fp8_o_dot = (fp8_q[2], fp8_q[3], fp8_q[5]) if (is_tpu and fp8_q and len(fp8_q) >= 6) else (fp8_o if is_tpu else None)
    else:
        cp_s = int(cp_size)
        fp8_qi = (fp8_q[0], fp8_q[1], fp8_q[4]) if (is_tpu and fp8_q and len(fp8_q) >= 6) else fp8_q
        dt, qi, qa, gt, kn, vn, rn = _qsa_project(jax, jnp, lax, cfg, w, mixed, fp8_qi)
        if cp_meta is not None:
            cl, snl = cp_meta.cos_l, cp_meta.sin_l
        else:
            cl, snl = _mrope_cos_sin(jnp, rope_pos_l if rope_pos_l is not None else pos_l, cfg, is_3d=_is_3d_rope(rope_pos_l))
        qir, qr, krl = rope_mod.apply_partial_rope(qi, cl, snl, jnp=jnp), rope_mod.apply_partial_rope(qa, cl, snl, jnp=jnp), rope_mod.apply_partial_rope(kn, cl, snl, jnp=jnp)
        if cp_s > 1 and cp_axis is not None:
            k_all = lax.all_gather(krl, cp_axis, axis=0, tiled=True)
            v_all = lax.all_gather(vn, cp_axis, axis=0, tiled=True)
            raw_all = lax.all_gather(rn, cp_axis, axis=0, tiled=True)
            ring_ax, ring_sz = cp_axis, cp_s
        else:
            k_all, v_all, raw_all = krl, vn, rn
            ring_ax, ring_sz = None, 1
        pq_in, sq_in, vq_in = pos_l, seq_l, val_l
        ht_loc, t_attn = ht, int(pos_l.shape[0])
        fp8_o_dot = fp8_o if is_tpu else None

    upd_res = _update_qsa_pools_and_ring(
        jnp, lax, cfg, w.indexer,
        k_all=k_all, v_all=v_all, raw_all=raw_all,
        pos_all=pos_all, seq_all=seq_all, val_all=val_all, rope_pos_all=rope_pos_all,
        qk_p=qk_p, qv_p=qv_p, qi_fp8=qi_fp8, qi_scale=qi_scale, qi_bf16=qi_bf16, init_ring=init_ring,
        page_table=page_table, prev_i32=prev_i32, has_init=has_init, open_blk_pos0=open_blk_pos0,
        rk=pool_rk, slot_meta=slot_meta, p_max=int(qsa_cfg.p_max), nb_pad=nb_pad,
        ring_tap_tok=ring_tap_tok, n_seq_i32=n_seq_i32,
    )
    qk_n, qv_n, qif_n, qis_n, qib_n, ring_n = upd_res[:6]
    ao = qsa_paged_attn.qsa_paged_attn_forward(
        jax, jnp, lax, qsa_cfg, qr, qir, qk_n, qv_n, qif_n, qis_n,
        page_table, pq_in, sq_in, vq_in, kv_lens, tr_i32,
        ring_axis=ring_ax, ring_size=ring_sz, rank_i32=pool_rk, blocks_per_rank=int(slot_meta.blocks_per_rank),
    )
    oin = ao.astype(dt).reshape(t_attn, ht_loc * d) * norms.sigmoid(gt, jnp=jnp).astype(dt)
    o_proj_w = w.o_proj
    if is_tp_sp:
        o_part = lin_mod.fp8_dense_dot(oin, o_proj_w, fp8_o_dot, lax=lax, jnp=jnp)
        out = tp_dense_sharding.tp_row_reduce_scatter(lax, o_part, tp_axis, int(tp_size), scatter_dimension=0).astype(jnp.float32)
    else:
        out = lin_mod.fp8_dense_dot(oin, o_proj_w, fp8_o_dot, lax=lax, jnp=jnp).astype(jnp.float32)
    if ring_tap_tok is None:
        return out, qk_n, qv_n, qif_n, qis_n, qib_n, ring_n
    return out, qk_n, qv_n, qif_n, qis_n, qib_n, ring_n, upd_res[6]


def _qsa_tp_forward(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: QsaLayerWeights, mixed: Any, pa: Any, sa: Any, va: Any, *,
    tp_axis: str, tp_size: int, rank: Any, fp8_qi: Any = None, fp8_o: Any = None, rope_pos: Any = None,
) -> Tuple[Any, Any, Any, Any]:
    """Stateless TP causal QSA helper (used for standalone TP head-sharding checks without dense blk_hit)."""
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    hl, t, rt = ht // tp_size, int(mixed.shape[0]), ht // kvh
    dt, _qi, qa, gt, kn, vn, rn = _qsa_project(jax, jnp, lax, cfg, w, mixed, fp8_qi if tp_size == 1 else None)
    if tp_size > 1:
        qal = lax.dynamic_slice(qa, (0, rank * jnp.int32(hl), 0), (t, hl, d))
        gtl = lax.dynamic_slice(gt.reshape(t, ht, d), (0, rank * jnp.int32(hl), 0), (t, hl, d)).reshape(t, hl * d)
    else:
        qal, gtl = qa, gt
    ca, sna = _mrope_cos_sin(jnp, rope_pos if rope_pos is not None else pa, cfg, is_3d=_is_3d_rope(rope_pos))
    qr, kr = rope_mod.apply_partial_rope(qal, ca, sna, jnp=jnp), rope_mod.apply_partial_rope(kn, ca, sna, jnp=jnp)
    kvg = (jnp.arange(hl, dtype=jnp.int32) + rank * jnp.int32(hl)) // rt
    cmask = (sa[:, None] == sa[None, :]) & va[:, None] & va[None, :] & (pa[None, :] <= pa[:, None])
    ol = gqa_rpa.chunk_masked_attn_bf16(jnp, lax, qr.astype(dt), kr[:, kvg, :].astype(dt), vn[:, kvg, :].astype(dt), cmask)[0].reshape(t, hl * d)
    oin = ol.astype(dt) * norms.sigmoid(gtl, jnp=jnp).astype(dt)
    if tp_size > 1:
        w_loc = lax.dynamic_slice(jnp.asarray(w.o_proj, dt).reshape(cfg.hidden_size, ht, d), (0, rank * jnp.int32(hl), 0), (cfg.hidden_size, hl, d)).reshape(cfg.hidden_size, hl * d)
        out_o = spmd_mesh.tp_row_allreduce(lin_mod.bf16_dot(oin, w_loc, lax=lax, jnp=jnp), tp_axis).astype(jnp.float32)
    else:
        out_o = lin_mod.fp8_dense_dot(oin, w.o_proj, fp8_o, lax=lax, jnp=jnp).astype(jnp.float32)
    return out_o, kr.astype(kn.dtype), vn, rn


def _tap_conv1d_windows(
    jnp: Any, full_x: Any, full_val: Any, full_sid: Any, *, t_len: int, st_len: int, tap_tok: int,
) -> Any:
    cd = int(full_x.shape[1])
    n_taps = int(t_len) // int(tap_tok) if int(tap_tok) > 0 else 0
    if n_taps <= 0 or st_len <= 0:
        return jnp.zeros((n_taps, cd, max(0, st_len)), jnp.float32)
    ends = (jnp.arange(n_taps, dtype=jnp.int32) + jnp.int32(1)) * jnp.int32(tap_tok)
    r_idx = ends[:, None] + jnp.arange(st_len, dtype=jnp.int32)[None, :]
    b_val = full_val[jnp.int32(st_len) + ends - jnp.int32(1)]
    b_sid = full_sid[jnp.int32(st_len) + ends - jnp.int32(1)]
    ok = b_val[:, None] & full_val[r_idx] & (full_sid[r_idx] == b_sid[:, None])
    return jnp.where(ok[:, :, None], full_x[r_idx].astype(jnp.float32), jnp.float32(0.0)).swapaxes(1, 2)


def _build_conv1d_full_1d(
    jnp: Any, x_t_ch: Any, valid: Any, seq_id: Any, init_st: Any, has_init: Any, sl: int,
) -> Tuple[Any, Any, Any]:
    cd, act_dt = int(x_t_ch.shape[1]), x_t_ch.dtype
    st0_raw = jnp.zeros((sl, cd), act_dt) if init_st is None else jnp.asarray(init_st, act_dt).reshape(cd, sl).T
    has_init_b = jnp.asarray(has_init, jnp.bool_)
    st0 = jnp.where(has_init_b, st0_raw, jnp.zeros((sl, cd), act_dt))
    init_val = jnp.bool_(False) if init_st is None else has_init_b
    full_x = jnp.concatenate([st0, x_t_ch], axis=0)
    full_sid = jnp.concatenate([jnp.zeros((sl,), jnp.int32), seq_id], axis=0)
    full_val = jnp.concatenate([jnp.broadcast_to(init_val, (sl,)), valid], axis=0)
    return full_x, full_val, full_sid


def _extract_conv_states_1d(
    jnp: Any, lax: Any, full_x: Any, full_val: Any, full_sid: Any,
    seq_ids: Any, valid: Any, st_len: int, s_max: int,
    cp_axis: Optional[str], cp_size: int, rk: Any,
) -> Any:
    ch, t_l, i32, f32 = int(full_x.shape[1]), int(valid.shape[0]), jnp.int32, jnp.float32
    if st_len <= 0:
        return jnp.zeros((s_max, ch, 0), f32)
    s_ar, ar_st = jnp.arange(s_max, dtype=i32)[:, None], jnp.arange(st_len, dtype=i32)[None, :]
    if cp_size > 1 and cp_axis is not None:
        val_all = lax.all_gather(valid, cp_axis, axis=0, tiled=True)
        seq_all = lax.all_gather(seq_ids.astype(i32), cp_axis, axis=0, tiled=True)
        lg = jnp.max(jnp.where(val_all[None, :] & (seq_all[None, :] == s_ar), jnp.arange(t_l * cp_size, dtype=i32)[None, :], i32(-1)), axis=1)
        lrk = jnp.where(lg >= 0, lg // i32(t_l), i32(0))
        lloc = jnp.where(rk == lrk, lg - rk * i32(t_l), i32(-1))
        ha = lloc >= 0
        ri = jnp.where(ha, lloc + i32(1), i32(0))[:, None] + ar_st
        ls = full_sid[jnp.where(ha, lloc + i32(st_len), i32(0))][:, None]
        ok = ha[:, None] & full_val[ri] & (full_sid[ri] == ls)
        cand = jnp.where((rk == lrk)[:, None, None] & ok[:, :, None], full_x[ri].astype(f32), f32(0.0))
        return lax.psum(cand, cp_axis).swapaxes(1, 2)
    li = jnp.max(jnp.where(valid[None, :] & (seq_ids.astype(i32)[None, :] == s_ar), jnp.arange(t_l, dtype=i32)[None, :], i32(-1)), axis=1)
    ha = li >= 0
    ri = jnp.where(ha, li + i32(1), i32(0))[:, None] + ar_st
    ls = full_sid[jnp.where(ha, li + i32(st_len), i32(0))][:, None]
    ok = ha[:, None] & full_val[ri] & (full_sid[ri] == ls)
    return jnp.where(ok[:, :, None], full_x[ri].astype(f32), f32(0.0)).swapaxes(1, 2)


def _gdn_recur_step(jnp: Any, rep: int, zero_rec: Any, rec: Any, kt: Any, vt: Any, gt: Any, bt: Any, val_t: Any, rst_t: Any) -> Any:
    base = jnp.where(rst_t, zero_rec, rec)
    kr = jnp.repeat(kt, rep, axis=0).astype(jnp.float32)
    st = base * jnp.exp(gt)[:, None, None]
    st = st + kr[:, :, None] * ((vt.astype(jnp.float32) - jnp.einsum("hk,hkv->hv", kr, st)) * bt[:, None])[:, None, :]
    return jnp.where(val_t, st, base)


def _extract_gdn_rec_states(
    jax: Any, jnp: Any, lax: Any, *,
    k_kq: Any, v_h: Any, a_h: Any, b_h: Any, a_log: Any, dt_bias: Any,
    valid: Any, starts: Any, seq_ids: Any, h_chunks_loc: Any,
    dk: int, dv: int, c_sz: int, cp_axis: Optional[str], cp_size: int, rk: Any, s_max: int,
) -> Any:
    t_l, nkl, nvl = int(k_kq.shape[0]), int(k_kq.shape[1]), int(v_h.shape[1])
    rep, f32, i32 = nvl // nkl, jnp.float32, jnp.int32
    act_dt = jnp.bfloat16 if v_h.dtype == jnp.bfloat16 else f32
    _, k_hat, v_in, gl_all, beta_all = gdn_kda._prep_gdn_inputs(
        jnp, lax, k_kq, k_kq, v_h, a_h, b_h, a_log, dt_bias, valid, dk=dk, dt_c=act_dt,
    )
    rst_all, zero_rec = (starts & valid), jnp.zeros((nvl, dk, dv), f32)
    use_ch = h_chunks_loc is not None and int(h_chunks_loc.shape[0]) > 0 and c_sz > 0 and (t_l % c_sz) == 0
    is_cp = cp_size > 1 and cp_axis is not None
    val_all = lax.all_gather(valid, cp_axis, axis=0, tiled=True) if is_cp else valid
    seq_all = lax.all_gather(seq_ids.astype(i32), cp_axis, axis=0, tiled=True) if is_cp else seq_ids.astype(i32)
    t_tot = t_l * cp_size if is_cp else t_l
    end_g = jnp.max(jnp.where(val_all[None, :] & (seq_all[None, :] == jnp.arange(s_max, dtype=i32)[:, None]), jnp.arange(t_tot, dtype=i32)[None, :], i32(-1)), axis=1)
    has_s = end_g >= 0
    on_rk = (has_s & (end_g >= rk * i32(t_l)) & (end_g < (rk + i32(1)) * i32(t_l))) if is_cp else has_s
    loc_end = jnp.where(on_rk, end_g - (rk * i32(t_l) if is_cp else i32(0)), i32(0))
    if use_ch:
        nt = t_l // c_sz
        h0_c = jnp.where(rk == 0, zero_rec, lax.ppermute(h_chunks_loc[-1], cp_axis, [(i, (i + 1) % cp_size) for i in range(cp_size)])) if is_cp else zero_rec
        h_starts = jnp.concatenate([h0_c[None], h_chunks_loc[:-1]], axis=0)
        kc_c, vc_c, gc_c, bc_c = k_hat.reshape(nt, c_sz, nkl, dk), v_in.reshape(nt, c_sz, nvl, dv), gl_all.reshape(nt, c_sz, nvl), beta_all.reshape(nt, c_sz, nvl)
        val_c, rst_c, j_rng = valid.reshape(nt, c_sz), rst_all.reshape(nt, c_sz), jnp.arange(c_sz, dtype=i32)

        def _one_ch(c_i: Any, off_i: Any, keep_b: Any) -> Any:
            def _step(rec: Any, x: Any) -> Tuple[Any, None]:
                nxt = _gdn_recur_step(jnp, rep, zero_rec, rec, x[0], x[1], x[2], x[3], x[4], x[5])
                return jnp.where(x[6] <= off_i, nxt, rec), None
            return lax.cond(keep_b, lambda _: lax.scan(_step, h_starts[c_i], (kc_c[c_i], vc_c[c_i], gc_c[c_i], bc_c[c_i], val_c[c_i], rst_c[c_i], j_rng))[0], lambda _: zero_rec, None)

        out_loc = jax.vmap(_one_ch)(loc_end // i32(c_sz), loc_end % i32(c_sz), on_rk)
    else:
        def _step_tok(rec: Any, x: Any) -> Tuple[Any, Any]:
            nxt = _gdn_recur_step(jnp, rep, zero_rec, rec, x[0], x[1], x[2], x[3], x[4], x[5])
            return nxt, nxt
        _, r_toks = lax.scan(_step_tok, zero_rec, (k_hat, v_in, gl_all, beta_all, valid, rst_all))
        out_loc = jnp.where(on_rk[:, None, None, None], r_toks[loc_end], zero_rec)
    return lax.psum(out_loc, cp_axis) if is_cp else out_loc


def _conv1d_halo_cp_silu(
    lax: Any, jnp: Any, x_raw: Any, w_conv: Any, valid: Any, starts: Any, seq_ids: Any, *,
    cp_axis: str, cp_size: int, rank: Any, init_conv: Any, has_init: Any, tap_tok: Optional[int] = None,
    s_max: int = 1, n_seq_i32: Any = None,
) -> Tuple[Any, ...]:
    tl, cd, ker = int(x_raw.shape[0]), int(x_raw.shape[1]), int(w_conv.shape[-1])
    sl, w2, dt, cs = max(0, ker - 1), jnp.asarray(w_conv, jnp.float32).reshape(cd, ker), x_raw.dtype, seq_ids.astype(jnp.int32)
    hi_b = jnp.asarray(has_init, jnp.bool_) & (~starts[0])
    if sl == 0:
        acc = jnp.where(valid[:, None], jnp.asarray(x_raw, jnp.float32) * w2[:, 0][None, :], jnp.float32(0.0))
        y0, st0 = (acc * norms.sigmoid(acc, jnp=jnp)).astype(dt), jnp.zeros((cd, 0), jnp.float32)
        if tap_tok is None:
            return y0, st0
        return y0, st0, jnp.zeros((tl // max(1, int(tap_tok)), cd, 0), jnp.float32)
    z_x, z_v = jnp.zeros((sl, cd), dt), jnp.zeros((sl,), jnp.bool_)
    init_t = jnp.asarray(init_conv, dt).T
    if cp_size > 1:
        if tl >= sl:
            perm = [(i, i + 1) for i in range(cp_size - 1)]
            hx = lax.ppermute(x_raw[-sl:], cp_axis, perm)
            hv = lax.ppermute(valid[-sl:], cp_axis, perm) & (rank > 0)
            hs = lax.ppermute(cs[-sl:], cp_axis, perm)
            c0 = (rank == jnp.int32(0)) & hi_b
            hx = jnp.where(c0, init_t, hx)
            hv = jnp.where(c0, jnp.ones((sl,), jnp.bool_), hv)
            hs = jnp.where(c0, cs[0], hs)
        else:
            xa = lax.all_gather(x_raw, cp_axis, axis=0, tiled=True)
            vsa = lax.all_gather(jnp.stack([valid.astype(jnp.int32), cs], -1), cp_axis, axis=0, tiled=True)
            hx_p = jnp.where(hi_b, init_t, z_x)
            hv_p = jnp.where(hi_b, jnp.ones((sl,), jnp.bool_), z_v)
            hs_p = jnp.where(hi_b, jnp.full((sl,), cs[0], jnp.int32), jnp.full((sl,), jnp.int32(-1), jnp.int32))
            o0 = rank * jnp.int32(tl)
            hx = lax.dynamic_slice(jnp.concatenate([hx_p, xa], 0), (o0, 0), (sl, cd))
            hv = lax.dynamic_slice(jnp.concatenate([hv_p, vsa[:, 0] != 0], 0), (o0,), (sl,))
            hs = lax.dynamic_slice(jnp.concatenate([hs_p, vsa[:, 1]], 0), (o0,), (sl,))
        hs = jnp.where(starts[0], jnp.int32(-1), hs)
    else:
        hx = jnp.where(hi_b, init_t, z_x)
        hv = jnp.where(hi_b, jnp.ones((sl,), jnp.bool_), z_v)
        hs = jnp.where(hi_b, jnp.full((sl,), cs[0], jnp.int32), jnp.full((sl,), jnp.int32(-1), jnp.int32))
    fx, fv, fs = jnp.concatenate([hx, x_raw], 0), jnp.concatenate([hv, valid], 0), jnp.concatenate([hs, cs], 0)
    acc = jnp.zeros((tl, cd), jnp.float32)
    for j in range(ker):
        s_ = slice(j, j + tl)
        acc = acc + jnp.where((fv[s_] & (fs[s_] == cs) & valid)[:, None], fx[s_].astype(jnp.float32), jnp.float32(0.0)) * w2[:, j][None, :]
    y = jnp.where(valid[:, None], acc * norms.sigmoid(acc, jnp=jnp), jnp.float32(0.0))
    li = jnp.where(valid, jnp.arange(tl, dtype=jnp.int32), jnp.int32(-1)).max()
    ha = li >= 0
    ri = jnp.where(ha, li + jnp.int32(1), jnp.int32(0)) + jnp.arange(sl, dtype=jnp.int32)
    ls = fs[jnp.where(ha, li + jnp.int32(sl), jnp.int32(0))]
    conv_st = jnp.where(ha, jnp.where((ha & fv[ri] & (fs[ri] == ls))[:, None], fx[ri].astype(jnp.float32), jnp.float32(0.0)), jnp.zeros((sl, cd), jnp.float32)).T
    if s_max > 1 and n_seq_i32 is not None:
        conv_st = lax.cond(
            jnp.asarray(n_seq_i32, jnp.int32) > jnp.int32(1),
            lambda _: _extract_conv_states_1d(jnp, lax, fx, fv, fs, cs, valid, sl, s_max, cp_axis, cp_size, rank),
            lambda _: jnp.zeros((s_max, cd, sl), jnp.float32).at[0].set(conv_st),
            None,
        )
    if tap_tok is None:
        return y.astype(dt), conv_st
    return y.astype(dt), conv_st, _tap_conv1d_windows(jnp, fx, fv, fs, t_len=tl, st_len=sl, tap_tok=int(tap_tok))


def _m_gdn_cp_fn(
    jax: Any, jnp: Any, lax: Any, qc: Any, ar: Any, br: Any, al: Any, dtb: Any,
    valid: Any, starts: Any, se: Any, h_ch: Any, *,
    tl: int, nk: int, nv: int, dk: int, dv: int, kd: int, c_sz: int, cp_sz: int, rank: Any, s_max: int,
) -> Any:
    return _extract_gdn_rec_states(
        jax, jnp, lax, k_kq=qc[:, kd : 2 * kd].reshape(tl, nk, dk), v_h=qc[:, 2 * kd :].reshape(tl, nv, dv),
        a_h=ar, b_h=br, a_log=al, dt_bias=dtb, valid=valid, starts=starts, seq_ids=se, h_chunks_loc=h_ch,
        dk=dk, dv=dv, c_sz=c_sz, cp_axis="cp", cp_size=cp_sz, rk=rank, s_max=s_max,
    )


def _gdn_subchunk_taps(
    jax: Any, jnp: Any, lax: Any, *,
    k_kq: Any, v_h: Any, a_h: Any, b_h: Any, a_log: Any, dt_bias: Any,
    valid: Any, starts: Any, seq_ids: Any, init_rec: Any, has_init: Any,
    h_chunks: Any, dk: int, dv: int, tap_tok: int, chunk_sz: int, act_dt: Any,
) -> Any:
    t_pad = int(k_kq.shape[0])
    nkl, nvl = int(k_kq.shape[1]), int(v_h.shape[1])
    rep, n_taps = nvl // nkl, (t_pad // int(tap_tok) if int(tap_tok) > 0 else 0)
    f32, i32 = jnp.float32, jnp.int32
    if n_taps <= 0:
        return jnp.zeros((0, nvl, dk, dv), f32)
    kf = k_kq.astype(f32)
    k_hat = kf * lax.rsqrt(jnp.sum(kf * kf, axis=-1, keepdims=True) + f32(1e-6))
    k_hat = jnp.where(valid[:, None, None], k_hat.astype(act_dt), jnp.zeros((), act_dt))
    v_in = jnp.where(valid[:, None, None], v_h.astype(act_dt), jnp.zeros((), act_dt))
    gate = a_h.astype(f32) + dt_bias.astype(f32).reshape(1, nvl)
    sp_thr = f32(20.0)
    sp_gate = jnp.where(gate > sp_thr, gate, jnp.log1p(jnp.exp(jnp.minimum(gate, sp_thr))))
    gl_all = jnp.where(valid[:, None], -jnp.exp(jnp.minimum(a_log.astype(f32).reshape(1, nvl), f32(30.0))) * sp_gate, f32(0.0))
    beta_all = jnp.where(valid[:, None], norms.sigmoid(b_h.astype(f32), jnp=jnp), f32(0.0))
    se = jnp.cumsum((starts & valid).astype(i32)) if seq_ids is None else seq_ids
    seq_diff = jnp.concatenate([jnp.zeros((1,), jnp.bool_), valid[:-1] & (se[1:] != se[:-1])], axis=0)
    rst_all = (starts & valid) | (valid & seq_diff)
    zero_rec = jnp.zeros((nvl, dk, dv), f32)
    rec0_raw = zero_rec if init_rec is None else jnp.asarray(init_rec, f32)
    rec0 = rec0_raw if has_init is None else jnp.where(jnp.asarray(has_init, jnp.bool_), rec0_raw, zero_rec)
    cs = int(chunk_sz)
    if h_chunks is None or cs <= 0 or (t_pad % cs) != 0 or t_pad < cs:
        def _step_all(rec: Any, xs: Any) -> Tuple[Any, Any]:
            nxt = _gdn_recur_step(jnp, rep, zero_rec, rec, xs[0], xs[1], xs[2], xs[3], xs[4], xs[5])
            return nxt, nxt
        _, r_toks = lax.scan(_step_all, rec0, (k_hat, v_in, gl_all, beta_all, valid, rst_all))
        return r_toks[int(tap_tok) - 1 :: int(tap_tok)]
    nc = t_pad // cs
    h_starts = jnp.concatenate([rec0[None], h_chunks[:-1]], axis=0)
    k_c, v_c = k_hat.reshape(nc, cs, nkl, dk), v_in.reshape(nc, cs, nvl, dv)
    g_c, b_c = gl_all.reshape(nc, cs, nvl), beta_all.reshape(nc, cs, nvl)
    val_c, rst_c = valid.reshape(nc, cs), rst_all.reshape(nc, cs)
    ends = (jnp.arange(n_taps, dtype=i32) + i32(1)) * i32(tap_tok) - i32(1)
    c_idxs, offs, j_rng = ends // i32(cs), ends % i32(cs), jnp.arange(cs, dtype=i32)

    def _tap_one(c_idx: Any, off: Any) -> Any:
        def _step(rec: Any, x: Any) -> Tuple[Any, None]:
            nxt = _gdn_recur_step(jnp, rep, zero_rec, rec, x[0], x[1], x[2], x[3], x[4], x[5])
            return jnp.where(x[6] <= off, nxt, rec), None
        h_tap, _ = lax.scan(_step, h_starts[c_idx], (k_c[c_idx], v_c[c_idx], g_c[c_idx], b_c[c_idx], val_c[c_idx], rst_c[c_idx], j_rng))
        return jnp.where(off == i32(cs - 1), h_chunks[c_idx], h_tap)

    return jax.vmap(_tap_one)(c_idxs, offs)


def gdn_spmd_forward_with_taps(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: Any, mixed: Any, valid: Any, starts: Any, *,
    cp_sz: int, tp_sz: int, rank: Any, fp8_g: Tuple[Any, ...] = (),
    seq_ids: Any = None, init_conv: Any = None, init_rec: Any = None, has_init: Any = False,
    tap_stride_chunks: Optional[int] = None,
    tap_token_stride: Optional[int] = None,
    sharded_taps: bool = False, s_max: int = 1, n_seq_i32: Any = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    nk, nv = int(cfg.linear_num_key_heads), int(cfg.linear_num_value_heads)
    dk, dv, ker = int(cfg.linear_key_head_dim), int(cfg.linear_value_head_dim), int(cfg.linear_conv_kernel_dim)
    rep, kd, vd = nv // nk, nk * dk, nv * dv
    is_tpu, tl = (str(jax.default_backend()) == "tpu"), int(mixed.shape[0])
    dt = jnp.bfloat16 if w.out_proj.dtype != jnp.float32 else jnp.float32
    fp8_qz = (fp8_g[0], fp8_g[1], fp8_g[4]) if (is_tpu and len(fp8_g) >= 6) else _f8_pair_1l(fp8_g, 0)
    fp8_o = (fp8_g[2], fp8_g[3], fp8_g[5]) if (is_tpu and len(fp8_g) >= 6) else _f8_pair_1l(fp8_g, 1)
    cw = jnp.asarray(w.conv1d, jnp.float32).reshape(2 * kd + vd, ker)
    nw, al, dtb = jnp.asarray(w.norm, jnp.float32), jnp.asarray(w.A_log, jnp.float32), jnp.asarray(w.dt_bias, jnp.float32)
    if tap_token_stride is not None and int(tap_token_stride) > 0:
        tap_tok: Optional[int] = int(tap_token_stride)
    elif tap_token_stride is not None and int(tap_token_stride) == 0 and tap_stride_chunks is None:
        tap_tok = None
    elif tap_stride_chunks is not None and int(tap_stride_chunks) > 0:
        tap_tok = int(tap_stride_chunks) * 64
    else:
        tap_tok = None

    if cp_sz > 1 or tp_sz == 1:
        hf, wq, iqz, iba = jnp.asarray(mixed, dt), 2 * kd + vd, w.in_proj_qkvz, w.in_proj_ba
        if fp8_qz is not None and is_tpu:
            fz = lin_mod.fp8_dense_dot(hf, iqz if iqz is not None else w.in_proj_qkv, fp8_qz, lax=lax, jnp=jnp)
            qkv, zr = fz[:, :wq], fz[:, wq:]
        elif iqz is not None:
            qkv, zr = lin_mod.merged_linear_bf16(hf, iqz, (wq, vd), lax=lax, jnp=jnp)
        else:
            qkv, zr = lin_mod.bf16_dot(hf, w.in_proj_qkv, lax=lax, jnp=jnp), lin_mod.bf16_dot(hf, w.in_proj_z, lax=lax, jnp=jnp)
        br, ar = (
            lin_mod.merged_linear_bf16(hf, iba, (nv, nv), lax=lax, jnp=jnp) if iba is not None
            else (lin_mod.bf16_dot(hf, w.in_proj_b, lax=lax, jnp=jnp), lin_mod.bf16_dot(hf, w.in_proj_a, lax=lax, jnp=jnp))
        )
        se = jnp.cumsum((starts & valid).astype(jnp.int32)) if seq_ids is None else seq_ids
        qkv_in, sw = (qkv.astype(dt) if is_tpu else qkv), max(0, ker - 1)
        if cp_sz > 1:
            t_pad_cp = tl * cp_sz
            c_sz = next((c for c in (64, 32, 16, 8, 4, 2) if tl >= c and (tl % c) == 0), max(1, tl))
            nt_cp = tl // c_sz
            conv_mode = "none"
            conv_tap_arg: Optional[int] = None
            if tap_tok is not None and t_pad_cp >= tap_tok:
                if tl >= tap_tok and (tl % tap_tok) == 0:
                    conv_mode, conv_tap_arg = "local", tap_tok
                elif tl < tap_tok and (tap_tok % tl) == 0:
                    conv_mode, conv_tap_arg = "stride_ranks", tl
                else:
                    conv_mode = "gather"
            c_res = _conv1d_halo_cp_silu(
                lax, jnp, qkv_in, cw, valid, starts, se,
                cp_axis="cp", cp_size=cp_sz, rank=rank, init_conv=init_conv, has_init=has_init, tap_tok=conv_tap_arg,
                s_max=s_max, n_seq_i32=n_seq_i32,
            )
            qc, gc = c_res[0], c_res[1]
            if tap_tok is None:
                conv_taps = None
            elif conv_mode == "local":
                conv_taps = c_res[2] if sharded_taps else lax.all_gather(c_res[2], "cp", axis=0, tiled=True)
            elif conv_mode == "stride_ranks":
                sr_c = tap_tok // tl
                conv_taps = lax.all_gather(c_res[2], "cp", axis=0, tiled=True)[sr_c - 1 :: sr_c]
            elif conv_mode == "gather":
                if sw <= 0:
                    conv_taps = jnp.zeros((t_pad_cp // tap_tok, wq, 0), jnp.float32)
                else:
                    qkv_all = lax.all_gather(qkv_in, "cp", axis=0, tiled=True)
                    val_all_c = lax.all_gather(valid, "cp", axis=0, tiled=True)
                    se_all_c = lax.all_gather(se, "cp", axis=0, tiled=True)
                    st_all_c = lax.all_gather(starts, "cp", axis=0, tiled=True)
                    hi_b0 = jnp.asarray(has_init, jnp.bool_) & (~st_all_c[0])
                    fx_a, fv_a, fs_a = _build_conv1d_full_1d(jnp, qkv_all, val_all_c, se_all_c, init_conv, hi_b0, sw)
                    conv_taps = _tap_conv1d_windows(jnp, fx_a, fv_a, fs_a, t_len=t_pad_cp, st_len=sw, tap_tok=tap_tok)
            else:
                conv_taps = jnp.zeros((0, wq, sw), jnp.float32)

            if tap_tok is None or t_pad_cp < tap_tok:
                gdn_stride_cp: Optional[int] = None
                h_mode = "empty" if tap_tok is not None else "none"
            elif (tap_tok % c_sz) == 0:
                eff_st = tap_tok // c_sz
                if nt_cp >= eff_st and (nt_cp % eff_st) == 0:
                    gdn_stride_cp, h_mode = eff_st, "fast"
                else:
                    gdn_stride_cp, h_mode = 1, "gather_slice"
            else:
                gdn_stride_cp, h_mode = 1, "subchunk"

            gdn_stride_cp_in = gdn_stride_cp if gdn_stride_cp is not None else (1 if (s_max > 1 and n_seq_i32 is not None) else None)
            g_res = gdn_kda.cp_gdn_forward(
                jnp, lax, qc[:, :kd].reshape(tl, nk, dk), qc[:, kd : 2 * kd].reshape(tl, nk, dk), qc[:, 2 * kd :].reshape(tl, nv, dv),
                ar, br, al, dtb, valid, starts, se, dk=dk, dv=dv, cp_axis="cp", cp_size=cp_sz,
                init_rec=init_rec, has_init=has_init, tap_stride_chunks=gdn_stride_cp_in,
            )
            core, rec = g_res[0], g_res[1]
            if h_mode == "none":
                taps = None
            elif h_mode == "empty":
                taps = jnp.zeros((0, nv, dk, dv), jnp.float32)
            elif h_mode == "fast":
                taps = g_res[2] if sharded_taps else lax.all_gather(g_res[2], "cp", axis=0, tiled=True)
            elif h_mode == "gather_slice":
                eff_st = tap_tok // c_sz  # type: ignore[operator]
                taps = lax.all_gather(g_res[2], "cp", axis=0, tiled=True)[eff_st - 1 :: eff_st]
            else:
                h_chunks_all = lax.all_gather(g_res[2], "cp", axis=0, tiled=True)
                qc_all = lax.all_gather(qc, "cp", axis=0, tiled=True)
                ar_all = lax.all_gather(ar, "cp", axis=0, tiled=True)
                br_all = lax.all_gather(br, "cp", axis=0, tiled=True)
                val_all_g = lax.all_gather(valid, "cp", axis=0, tiled=True)
                st_all_g = lax.all_gather(starts, "cp", axis=0, tiled=True)
                se_all_g = lax.all_gather(se, "cp", axis=0, tiled=True)
                act_dt_cp = jnp.bfloat16 if qc_all.dtype == jnp.bfloat16 else jnp.float32
                taps = _gdn_subchunk_taps(
                    jax, jnp, lax, k_kq=qc_all[:, kd : 2 * kd].reshape(t_pad_cp, nk, dk), v_h=qc_all[:, 2 * kd :].reshape(t_pad_cp, nv, dv),
                    a_h=ar_all, b_h=br_all, a_log=al, dt_bias=dtb, valid=val_all_g, starts=st_all_g, seq_ids=se_all_g,
                    init_rec=init_rec, has_init=has_init, h_chunks=h_chunks_all, dk=dk, dv=dv, tap_tok=int(tap_tok), chunk_sz=c_sz, act_dt=act_dt_cp,
                )
            if s_max > 1 and n_seq_i32 is not None:
                rec = lax.cond(
                    jnp.asarray(n_seq_i32, jnp.int32) > jnp.int32(1),
                    lambda _: _m_gdn_cp_fn(jax, jnp, lax, qc, ar, br, al, dtb, valid, starts, se, g_res[2], tl=tl, nk=nk, nv=nv, dk=dk, dv=dv, kd=kd, c_sz=c_sz, cp_sz=cp_sz, rank=rank, s_max=s_max),
                    lambda _: jnp.zeros((s_max, nv, dk, dv), jnp.float32).at[0].set(rec.astype(jnp.float32)), None,
                )
        else:
            qc, gc = gdn_kda.vectorized_conv1d_silu(
                jnp, qkv_in, cw, valid, starts, init_st=init_conv, seq_id=se, has_init=has_init,
            )
            is_64_div = (tl >= 64 and (tl % 64) == 0)
            if tap_tok is None or tl < tap_tok:
                gdn_stride_1: Optional[int] = None
            elif is_64_div and (tap_tok % 64) == 0:
                gdn_stride_1 = tap_tok // 64
            else:
                gdn_stride_1 = 1 if is_64_div else None
            gdn_stride_1_in = gdn_stride_1 if gdn_stride_1 is not None else (1 if (s_max > 1 and n_seq_i32 is not None and is_64_div) else None)
            g_res = gdn_kda.gdn_chunked_pallas_prefill(
                jnp, lax, qc[:, :kd].reshape(tl, nk, dk), qc[:, kd : 2 * kd].reshape(tl, nk, dk), qc[:, 2 * kd :].reshape(tl, nv, dv),
                ar, br, al, dtb, valid, starts, dk=dk, dv=dv,
                init_rec=init_rec, has_init=has_init, tap_stride_chunks=gdn_stride_1_in,
            )
            core, rec = g_res[0], g_res[1]
            if tap_tok is None:
                taps, conv_taps = None, None
            else:
                if tl < tap_tok:
                    taps = jnp.zeros((0, nv, dk, dv), jnp.float32)
                elif is_64_div and (tap_tok % 64) == 0:
                    taps = g_res[2]
                else:
                    h_ch_1 = g_res[2] if gdn_stride_1 == 1 else None
                    act_dt_1 = jnp.bfloat16 if qc.dtype == jnp.bfloat16 else jnp.float32
                    taps = _gdn_subchunk_taps(
                        jax, jnp, lax,
                        k_kq=qc[:, kd : 2 * kd].reshape(tl, nk, dk), v_h=qc[:, 2 * kd :].reshape(tl, nv, dv),
                        a_h=ar, b_h=br, a_log=al, dt_bias=dtb, valid=valid, starts=starts, seq_ids=se,
                        init_rec=init_rec, has_init=has_init, h_chunks=h_ch_1,
                        dk=dk, dv=dv, tap_tok=tap_tok, chunk_sz=64, act_dt=act_dt_1,
                    )
                if sw > 0 and tl >= tap_tok:
                    hi_1 = jnp.asarray(has_init, jnp.bool_) & (~starts[0])
                    fx1, fv1, fs1 = _build_conv1d_full_1d(jnp, qkv_in, valid, se, init_conv, hi_1, sw)
                    conv_taps = _tap_conv1d_windows(jnp, fx1, fv1, fs1, t_len=tl, st_len=sw, tap_tok=tap_tok)
                else:
                    conv_taps = jnp.zeros((tl // tap_tok if (sw == 0 and tl >= tap_tok) else 0, wq, sw), jnp.float32)
            if s_max > 1 and n_seq_i32 is not None:
                h_ch_m = g_res[2] if gdn_stride_1_in == 1 else None
                def _m_conv1(_: Any) -> Any:
                    fx1, fv1, fs1 = _build_conv1d_full_1d(jnp, qkv_in, valid, se, init_conv, jnp.asarray(has_init, jnp.bool_) & (~starts[0]), sw)
                    return _extract_conv_states_1d(jnp, lax, fx1, fv1, fs1, se, valid, sw, s_max, None, 1, rank)
                gc = lax.cond(jnp.asarray(n_seq_i32, jnp.int32) > jnp.int32(1), _m_conv1, lambda _: jnp.zeros((s_max, wq, sw), jnp.float32).at[0].set(gc.astype(jnp.float32)), None)
                rec = lax.cond(
                    jnp.asarray(n_seq_i32, jnp.int32) > jnp.int32(1),
                    lambda _: _extract_gdn_rec_states(
                        jax, jnp, lax, k_kq=qc[:, kd : 2 * kd].reshape(tl, nk, dk), v_h=qc[:, 2 * kd :].reshape(tl, nv, dv),
                        a_h=ar, b_h=br, a_log=al, dt_bias=dtb, valid=valid, starts=starts, seq_ids=se, h_chunks_loc=h_ch_m,
                        dk=dk, dv=dv, c_sz=64, cp_axis=None, cp_size=1, rk=rank, s_max=s_max,
                    ),
                    lambda _: jnp.zeros((s_max, nv, dk, dv), jnp.float32).at[0].set(rec.astype(jnp.float32)),
                    None,
                )
        gn = norms.gated_rms_norm(core, zr.reshape(tl, nv, dv), nw, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
        ao = lin_mod.fp8_dense_dot(gn.astype(dt).reshape(tl, vd), w.out_proj, fp8_o if is_tpu else None, lax=lax, jnp=jnp)
        return ao, gc, rec, taps, conv_taps

    m_all = tp_dense_sharding.tp_sp_allgather(lax, jnp.asarray(mixed, dt), "tp", tp_sz)
    t_pad = int(m_all.shape[0])
    ds, skq = lax.dynamic_slice, ((nk >= tp_sz) and (nk % tp_sz == 0))
    nvl, nkl = nv // tp_sz, (nk // tp_sz) if skq else (nv // tp_sz)
    qc_, vc_, sw = nkl * dk, nvl * dv, max(0, ker - 1)
    fz = lin_mod.fp8_dense_dot(m_all, w.in_proj_qkvz, fp8_qz if is_tpu else None, lax=lax, jnp=jnp)
    qkv_l, zh = fz[:, : 2 * qc_ + vc_], fz[:, 2 * qc_ + vc_ :].reshape(t_pad, nvl, dv)
    ba = lin_mod.bf16_dot(m_all, w.in_proj_ba, lax=lax, jnp=jnp)
    bh, ah = ba[:, :nvl], ba[:, nvl:]
    cwq, cwk, cwv = cw[:kd].reshape(nk, dk, ker), cw[kd : 2 * kd].reshape(nk, dk, ker), cw[2 * kd :].reshape(nv, dv, ker)
    if not skq:
        cwq, cwk = jnp.repeat(cwq, rep, 0), jnp.repeat(cwk, rep, 0)
    lk, lh = rank * jnp.int32(nkl), rank * jnp.int32(nvl)
    cw_l = jnp.concatenate([ds(cwq, (lk, 0, 0), (nkl, dk, ker)).reshape(qc_, ker), ds(cwk, (lk, 0, 0), (nkl, dk, ker)).reshape(qc_, ker), ds(cwv, (lh, 0, 0), (nvl, dv, ker)).reshape(vc_, ker)], 0)
    al_l, dt_l = ds(al, (lh,), (nvl,)), ds(dtb, (lh,), (nvl,))
    iq_a, ik_a = init_conv[:kd].reshape(nk, dk, sw), init_conv[kd : 2 * kd].reshape(nk, dk, sw)
    if not skq:
        iq_a, ik_a = jnp.repeat(iq_a, rep, 0), jnp.repeat(ik_a, rep, 0)
    iv_a = init_conv[2 * kd :].reshape(nv, dv, sw)
    c_init = jnp.concatenate([ds(iq_a, (lk, 0, 0), (nkl, dk, sw)).reshape(qc_, sw), ds(ik_a, (lk, 0, 0), (nkl, dk, sw)).reshape(qc_, sw), ds(iv_a, (lh, 0, 0), (nvl, dv, sw)).reshape(vc_, sw)], 0)
    r_init = ds(init_rec, (lh, 0, 0), (nvl, dk, dv))
    qkv_l_in = qkv_l.astype(dt) if is_tpu else qkv_l
    yc, sc_ = gdn_kda.vectorized_conv1d_silu(jnp, qkv_l_in, cw_l, valid, starts, init_st=c_init, has_init=has_init)
    is_tp_64 = (t_pad >= 64 and (t_pad % 64) == 0)
    if tap_tok is None or t_pad < tap_tok:
        gdn_stride_tp: Optional[int] = None
    elif is_tp_64 and (tap_tok % 64) == 0:
        gdn_stride_tp = tap_tok // 64
    else:
        gdn_stride_tp = 1 if is_tp_64 else None
    gdn_stride_tp_in = gdn_stride_tp if gdn_stride_tp is not None else (1 if (s_max > 1 and n_seq_i32 is not None and is_tp_64) else None)
    g_res = gdn_kda.gdn_chunked_pallas_prefill(
        jnp, lax, yc[:, :qc_].reshape(t_pad, nkl, dk), yc[:, qc_ : 2 * qc_].reshape(t_pad, nkl, dk), yc[:, 2 * qc_ :].reshape(t_pad, nvl, dv),
        ah, bh, al_l, dt_l, valid, starts, dk=dk, dv=dv, init_rec=r_init, has_init=has_init, tap_stride_chunks=gdn_stride_tp_in,
    )
    cl, rl = g_res[0], g_res[1]
    nh = norms.gated_rms_norm(cl, zh, nw, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    ao_part = lin_mod.fp8_dense_dot(nh.astype(dt).reshape(t_pad, vc_), w.out_proj, fp8_o if is_tpu else None, lax=lax, jnp=jnp)
    ao = tp_dense_sharding.tp_row_reduce_scatter(lax, ao_part, "tp", tp_sz, scatter_dimension=0).astype(jnp.float32)
    cq, ck, cv = sc_[:qc_].reshape(nkl, dk, sw), sc_[qc_ : 2 * qc_].reshape(nkl, dk, sw), sc_[2 * qc_ :].reshape(nvl, dv, sw)
    cq, ck, cv, rl = (lax.all_gather(x, "tp", axis=0, tiled=True) for x in (cq, ck, cv, rl))
    if not skq:
        cq, ck = cq[::rep], ck[::rep]
    gc_tp = jnp.concatenate([cq.reshape(kd, -1), ck.reshape(kd, -1), cv.reshape(vd, -1)], 0)
    se_tp = jnp.cumsum((starts & valid).astype(jnp.int32)) if seq_ids is None else seq_ids
    if s_max > 1 and n_seq_i32 is not None:
        h_ch_m_tp = g_res[2] if gdn_stride_tp_in == 1 else None
        def _m_tp(_: Any) -> Tuple[Any, Any]:
            fxt, fvt, fst = _build_conv1d_full_1d(jnp, qkv_l_in, valid, se_tp, c_init, jnp.asarray(has_init, jnp.bool_) & (~starts[0]), sw)
            scm = _extract_conv_states_1d(jnp, lax, fxt, fvt, fst, se_tp, valid, sw, s_max, None, 1, rank)
            cqm = lax.all_gather(scm[:, :qc_].reshape(s_max, nkl, dk, sw), "tp", axis=1, tiled=True)
            ckm = lax.all_gather(scm[:, qc_ : 2 * qc_].reshape(s_max, nkl, dk, sw), "tp", axis=1, tiled=True)
            cvm = lax.all_gather(scm[:, 2 * qc_ :].reshape(s_max, nvl, dv, sw), "tp", axis=1, tiled=True)
            if not skq:
                cqm, ckm = cqm[:, ::rep], ckm[:, ::rep]
            rlm = lax.all_gather(_extract_gdn_rec_states(jax, jnp, lax, k_kq=yc[:, qc_ : 2 * qc_].reshape(t_pad, nkl, dk), v_h=yc[:, 2 * qc_ :].reshape(t_pad, nvl, dv), a_h=ah, b_h=bh, a_log=al_l, dt_bias=dt_l, valid=valid, starts=starts, seq_ids=se_tp, h_chunks_loc=h_ch_m_tp, dk=dk, dv=dv, c_sz=64, cp_axis=None, cp_size=1, rk=rank, s_max=s_max), "tp", axis=1, tiled=True)
            return jnp.concatenate([cqm.reshape(s_max, kd, sw), ckm.reshape(s_max, kd, sw), cvm.reshape(s_max, vd, sw)], 1), rlm
        gc_tp, rl = lax.cond(jnp.asarray(n_seq_i32, jnp.int32) > jnp.int32(1), _m_tp, lambda _: (jnp.zeros((s_max, 2 * kd + vd, sw), jnp.float32).at[0].set(gc_tp.astype(jnp.float32)), jnp.zeros((s_max, nv, dk, dv), jnp.float32).at[0].set(rl.astype(jnp.float32))), None)
    conv_taps, taps = None, None
    if tap_tok is not None:
        if sw > 0 and t_pad >= tap_tok:
            hi_tp = jnp.asarray(has_init, jnp.bool_) & (~starts[0])
            fxt, fvt, fst = _build_conv1d_full_1d(jnp, qkv_l_in, valid, se_tp, c_init, hi_tp, sw)
            ct_loc = _tap_conv1d_windows(jnp, fxt, fvt, fst, t_len=t_pad, st_len=sw, tap_tok=tap_tok)
            nt_c = int(ct_loc.shape[0])
            if nt_c > 0:
                ctq = lax.all_gather(ct_loc[:, :qc_].reshape(nt_c, nkl, dk, sw), "tp", axis=1, tiled=True)
                ctk = lax.all_gather(ct_loc[:, qc_ : 2 * qc_].reshape(nt_c, nkl, dk, sw), "tp", axis=1, tiled=True)
                ctv = lax.all_gather(ct_loc[:, 2 * qc_ :].reshape(nt_c, nvl, dv, sw), "tp", axis=1, tiled=True)
                if not skq:
                    ctq, ctk = ctq[:, ::rep], ctk[:, ::rep]
                conv_taps = jnp.concatenate([ctq.reshape(nt_c, kd, sw), ctk.reshape(nt_c, kd, sw), ctv.reshape(nt_c, vd, sw)], 1)
            else:
                conv_taps = jnp.zeros((0, 2 * kd + vd, sw), jnp.float32)
        else:
            conv_taps = jnp.zeros((t_pad // tap_tok if (sw == 0 and t_pad >= tap_tok) else 0, 2 * kd + vd, sw), jnp.float32)
        if t_pad < tap_tok:
            taps = jnp.zeros((0, nv, dk, dv), jnp.float32)
        elif is_tp_64 and (tap_tok % 64) == 0:
            taps = g_res[2] if sharded_taps else lax.all_gather(g_res[2], "tp", axis=1, tiled=True)
        else:
            h_ch_tp = g_res[2] if gdn_stride_tp == 1 else None
            act_dt_tp = jnp.bfloat16 if yc.dtype == jnp.bfloat16 else jnp.float32
            taps_loc = _gdn_subchunk_taps(
                jax, jnp, lax,
                k_kq=yc[:, qc_ : 2 * qc_].reshape(t_pad, nkl, dk),
                v_h=yc[:, 2 * qc_ :].reshape(t_pad, nvl, dv),
                a_h=ah, b_h=bh, a_log=al_l, dt_bias=dt_l,
                valid=valid, starts=starts, seq_ids=seq_ids,
                init_rec=r_init, has_init=has_init, h_chunks=h_ch_tp,
                dk=dk, dv=dv, tap_tok=tap_tok, chunk_sz=64, act_dt=act_dt_tp,
            )
            taps = taps_loc if sharded_taps else lax.all_gather(taps_loc, "tp", axis=1, tiled=True)
    return ao, gc_tp, rl, taps, conv_taps


def ple_halo_cp_forward_with_taps(
    jnp: Any, lax: Any, cfg: Any, w_ple: Any, h_loc: Any, ple_loc: Any, valid_loc: Any, starts_loc: Any, *,
    cp_axis: Optional[str], cp_size: int, ple_scale: Any, conv_init: Any, tap_tok: Optional[int],
    sharded_taps: bool = False, seq_ids: Any = None, s_max: int = 1, n_seq_i32: Any = None,
) -> Tuple[Any, Any, Any]:
    if tap_tok is None and (s_max <= 1 or n_seq_i32 is None):
        inj, st_f = ple_mod.ple_halo_cp_forward(
            jnp, lax, cfg, w_ple, h_loc, ple_loc, valid_loc, starts_loc,
            cp_axis=cp_axis, cp_size=cp_size, ple_scale=ple_scale, conv_init=conv_init,
        )
        return inj, st_f, None
    f32, i32 = jnp.float32, jnp.int32
    hidden, hc, t_l = int(cfg.hidden_size), int(cfg.hc_count), int(h_loc.shape[0])
    act_dt = jnp.bfloat16 if jnp.asarray(w_ple.key_proj).dtype != f32 else f32
    ple_dt = ple_loc.dtype
    if ple_dt == jnp.uint8:
        ef = lax.bitcast_convert_type(ple_loc, jnp.float8_e4m3fn).astype(act_dt) * jnp.asarray(ple_scale, act_dt)
    elif ple_dt == jnp.uint16:
        ef = lax.bitcast_convert_type(ple_loc, jnp.bfloat16).astype(act_dt)
    else:
        ef = jnp.asarray(ple_loc, act_dt)
    gated, gated_norm = ple_mod._ple_gated_value(jnp, lax, w_ple, h_loc, ef, hidden, hc)
    dd, kk, st_len = int(cfg.ple_conv_dilation), int(cfg.ple_conv_kernel_size), int(cfg.ple_conv_state_len)
    wconv = jnp.asarray(w_ple.conv1d, f32).reshape(hc * hidden, kk)
    t_tot = int(cp_size) * t_l
    use_m = (s_max > 1 and n_seq_i32 is not None)
    def _wrap(st1: Any, fx: Any, fv: Any, fs: Any, sq: Any, vl: Any, c_ax: Optional[str], c_sz: int, rk_i: Any) -> Any:
        if not use_m:
            return st1
        return lax.cond(jnp.asarray(n_seq_i32, i32) > i32(1), lambda _: _extract_conv_states_1d(jnp, lax, fx, fv, fs, sq, vl, st_len, s_max, c_ax, c_sz, rk_i), lambda _: jnp.zeros((s_max, hc * hidden, st_len), f32).at[0].set(st1.astype(f32)), None)
    if st_len <= 0:
        inj, st_f = ple_mod.ple_halo_cp_forward(
            jnp, lax, cfg, w_ple, h_loc, ple_loc, valid_loc, starts_loc,
            cp_axis=cp_axis, cp_size=cp_size, ple_scale=ple_scale, conv_init=conv_init,
        )
        st_out = jnp.zeros((s_max, hc * hidden, 0), f32) if use_m else st_f
        return inj, st_out, (None if tap_tok is None else jnp.zeros((t_tot // max(1, int(tap_tok)), hc * hidden, 0), f32))
    if cp_size > 1 and cp_axis is not None:
        rank, ag = lax.axis_index(cp_axis), (lambda a: lax.all_gather(a, cp_axis, axis=0, tiled=True))
        if t_l < st_len:
            s_all, g_all, v_all = ag(starts_loc), ag(gated_norm), ag(valid_loc)
            c_init = jnp.where(~s_all[0], jnp.asarray(conv_init, f32), jnp.zeros_like(conv_init, f32)) if conv_init is not None else None
            yv_all, st_final = ple_mod._dilated_conv1d_silu(jnp, g_all, wconv, v_all, s_all, dilation=dd, init_st=c_init)
            fx, fv, fs = _build_conv1d_full_1d(jnp, g_all, v_all, jnp.cumsum(s_all.astype(i32)), c_init, ~s_all[0], st_len)
            sq_a = ag(seq_ids) if seq_ids is not None else jnp.cumsum(s_all.astype(i32)) - i32(1)
            st_final = _wrap(st_final, fx, fv, fs, sq_a, v_all, None, 1, i32(0))
            ptaps = None if tap_tok is None else _tap_conv1d_windows(jnp, fx, fv, fs, t_len=t_tot, st_len=st_len, tap_tok=int(tap_tok))
            return gated + lax.dynamic_slice(yv_all, (rank * i32(t_l), 0), (t_l, hc * hidden)), st_final, ptaps
        sid_loc = lax.dynamic_slice(jnp.cumsum(ag(starts_loc).astype(i32)), (rank * i32(t_l),), (t_l,))
        halo_x, halo_sid, halo_val = lax.ppermute((gated_norm[-st_len:], sid_loc[-st_len:], valid_loc[-st_len:]), cp_axis, [(i, (i + 1) % int(cp_size)) for i in range(int(cp_size))])
        not_r0, g_dt = (rank > i32(0)), gated_norm.dtype
        is_cont0 = (rank == i32(0)) & (~starts_loc[0])
        hx = jnp.where(not_r0, halo_x, jnp.where(is_cont0, jnp.asarray(conv_init, g_dt).T, jnp.zeros((), g_dt)) if conv_init is not None else jnp.zeros((), g_dt))
        hsid = jnp.where(not_r0, halo_sid, jnp.where(is_cont0, sid_loc[0], i32(-1)) if conv_init is not None else i32(-1))
        hval = jnp.where(not_r0, halo_val, jnp.where(is_cont0, jnp.bool_(True), jnp.bool_(False)) if conv_init is not None else jnp.bool_(False))
        full_x, full_sid, full_val = jnp.concatenate([hx, gated_norm], axis=0), jnp.concatenate([hsid, sid_loc], axis=0), jnp.concatenate([hval, valid_loc], axis=0)
        yv = ple_mod._conv1d_silu_body(jnp, full_x, full_sid, full_val, sid_loc, valid_loc, wconv, t_l, kk, dd)
        last_g = jnp.where(ag(valid_loc), jnp.arange(t_tot, dtype=i32), i32(-1)).max()
        last_rank = jnp.where(last_g >= 0, last_g // i32(t_l), i32(0))
        local_last = jnp.where(rank == last_rank, last_g - rank * i32(t_l), i32(-1))
        has_any = local_last >= 0
        r_idx = jnp.where(has_any, local_last + i32(1), i32(0)) + jnp.arange(st_len, dtype=i32)
        lsid = full_sid[jnp.where(has_any, local_last + i32(st_len), i32(0))]
        ok_st = has_any & full_val[r_idx] & (full_sid[r_idx] == lsid)
        cand_st = jnp.where(rank == last_rank, jnp.where(ok_st[:, None], full_x[r_idx].astype(f32), f32(0.0)), f32(0.0))
        st_final = _wrap(lax.psum(cand_st, cp_axis).T, full_x, full_val, full_sid, seq_ids if seq_ids is not None else (sid_loc - i32(1)), valid_loc, cp_axis, cp_size, rank)
        if tap_tok is None:
            ptaps = None
        elif t_l >= int(tap_tok) and (t_l % int(tap_tok)) == 0:
            ptaps_loc = _tap_conv1d_windows(jnp, full_x, full_val, full_sid, t_len=t_l, st_len=st_len, tap_tok=int(tap_tok))
            ptaps = ptaps_loc if sharded_taps else ag(ptaps_loc)
        elif t_l < int(tap_tok) and t_tot >= int(tap_tok) and (int(tap_tok) % t_l) == 0:
            sr = int(tap_tok) // t_l
            ptaps = ag(_tap_conv1d_windows(jnp, full_x, full_val, full_sid, t_len=t_l, st_len=st_len, tap_tok=t_l))[sr - 1 :: sr]
        elif t_tot < int(tap_tok):
            ptaps = jnp.zeros((0, hc * hidden, st_len), f32)
        else:
            s_all, g_all, v_all = ag(starts_loc), ag(gated_norm), ag(valid_loc)
            c_init = jnp.where(~s_all[0], jnp.asarray(conv_init, f32), jnp.zeros_like(conv_init, f32)) if conv_init is not None else None
            fx, fv, fs = _build_conv1d_full_1d(jnp, g_all, v_all, jnp.cumsum(s_all.astype(i32)), c_init, ~s_all[0], st_len)
            ptaps = _tap_conv1d_windows(jnp, fx, fv, fs, t_len=t_tot, st_len=st_len, tap_tok=int(tap_tok))
        return gated + yv, st_final, ptaps
    c_init = jnp.where(~starts_loc[0], jnp.asarray(conv_init, f32), jnp.zeros_like(conv_init, f32)) if conv_init is not None else None
    yv, st_final = ple_mod._dilated_conv1d_silu(jnp, gated_norm, wconv, valid_loc, starts_loc, dilation=dd, init_st=c_init)
    fx1, fv1, fs1 = _build_conv1d_full_1d(jnp, gated_norm, valid_loc, jnp.cumsum(starts_loc.astype(i32)), c_init, ~starts_loc[0], st_len)
    st_final = _wrap(st_final, fx1, fv1, fs1, seq_ids if seq_ids is not None else (jnp.cumsum(starts_loc.astype(i32)) - i32(1)), valid_loc, None, 1, i32(0))
    ptaps = None if tap_tok is None else _tap_conv1d_windows(jnp, fx1, fv1, fs1, t_len=t_l, st_len=st_len, tap_tok=int(tap_tok))
    return gated + yv, st_final, ptaps


__all__ = [
    "QsaCpMeta", "_ATOL_TOPK", "_NEG", "_SAL_PAGE", "_SAL_SEQS", "_blk_hit_mask", "_blk_meta",
    "_build_cp_meta", "_pad_tiles", "_qsa_project", "_qsa_tp_forward", "_sparse_mask",
    "gdn_spmd_forward_with_taps", "ple_halo_cp_forward_with_taps", "qsa_spmd_paged_forward",
]
