# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next QSA projection, prefill forward, tiled StreamIndex top-k, Ulysses, and continuation ops."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from rtp_llm.tpu.worker.modules.attention import gqa_rpa
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms, rope as rope_mod
from rtp_llm.tpu.worker.runtime import spmd_mesh

from .batch_types import _linear, _mrope_cos_sin

_NEG = -1e9
_ATOL_TOPK = -1e8
_SAL_PAGE = 128
_SAL_SEQS = 64


def _is_3d_rope(arr: Any) -> bool:
    return arr is not None and int(arr.ndim) == 2 and int(arr.shape[0]) == 3


def _qsa_project(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: Any, mixed: Any,
    fp8_qi: Any = None, *, decode_fp8: bool = False,
) -> Tuple[Any, ...]:
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    ni, di = int(cfg.indexer_n_heads), int(cfg.indexer_head_dim)
    dt = jnp.bfloat16 if w["o_proj"].dtype != jnp.float32 else jnp.float32
    hf = mixed if decode_fp8 else jnp.asarray(mixed, dt)
    qd, qki, tl = ni * di, w.get("qkv_idx_proj"), int(mixed.shape[0])
    w0, w1, ir = ht * 2 * d, kvh * d, int(w["indexer"]["index_qk_proj"].shape[0])
    if qki is not None and fp8_qi is not None and (decode_fp8 or str(jax.default_backend()) == "tpu"):
        f = _linear(lax, jnp, hf, qki, fp8_qi) if decode_fp8 else lin_mod.fp8_dense_dot(hf, qki, fp8_qi, lax=lax, jnp=jnp)
        qf, kf, vf, qk = f[:, :w0], f[:, w0 : w0 + w1], f[:, w0 + w1 : w0 + 2 * w1], f[:, w0 + 2 * w1 : w0 + 2 * w1 + ir]
    elif qki is not None:
        qf, kf, vf, qk = lin_mod.merged_linear_bf16(hf, qki, (w0, w1, w1, ir), lax=lax, jnp=jnp)
    else:
        qk, qf, kf, vf = (
            lin_mod.bf16_dot(hf, m, lax=lax, jnp=jnp)
            for m in (w["indexer"]["index_qk_proj"], w["q_proj"], w["k_proj"], w["v_proj"])
        )
    qg = qf.reshape(tl, ht, 2 * d)
    q_idx = norms.zero_centered_rms_norm(qk[:, :qd].reshape(tl, ni, di), w["indexer"]["q_layernorm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
    q_att = norms.zero_centered_rms_norm(qg[..., :d], w["q_norm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
    k_nrm = norms.zero_centered_rms_norm(kf.reshape(tl, kvh, d), w["k_norm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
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
) -> Dict[str, Any]:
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
    return {
        "pos_all": pa, "seq_all": sa, "val_all": va, "st_all": sta, "rope_pos_all": rpa,
        "cos_l": cl, "sin_l": sl, "blk_seq": bseq, "blk_complete": bok, "blk_pos0": bp0,
        "blk_pos_end": bpe, "cos_b": cb, "sin_b": sb, "last_valid_rank": lvr, "k_blk_ok_l": k_ok_l,
    }


def _tiled_topk_scan(
    jnp: Any, lax: Any, qir: Any, blk_rot: Any, bok: Any, bseq: Any, bpe: Any,
    pq: Any, vq: Any, sq: Any, *, k_top: int, d_idx: int, force_tiled: bool = False,
) -> Any:
    t_q, n_blk = int(qir.shape[0]), int(blk_rot.shape[0])
    k_sel = min(int(k_top), n_blk)
    dt = jnp.bfloat16 if (qir.dtype == jnp.bfloat16 or blk_rot.dtype == jnp.bfloat16) else jnp.float32
    sc_s = jnp.float32(d_idx ** -0.5)

    def _score(q_t: Any, b_t: Any, c_b: Any, s_b: Any, p_b: Any, p_q: Any, v_q: Any, s_q: Any) -> Any:
        raw = lax.dot_general(jnp.asarray(q_t, dt), jnp.asarray(b_t, dt), (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        sc = jnp.sum(jnp.maximum(raw, jnp.float32(0.0)), axis=1) * sc_s
        ok = c_b[None, :] & (s_b[None, :] == s_q[:, None]) & (p_b[None, :] <= p_q[:, None]) & v_q[:, None]
        return jnp.where(ok, sc, jnp.float32(_NEG))

    if (not force_tiled) and t_q <= 256 and n_blk <= 2048:
        vals, order = lax.top_k(_score(qir, blk_rot, bok, bseq, bpe, pq, vq, sq), k_sel)
        return jnp.where(vals > _ATOL_TOPK, order, jnp.int32(-1)).astype(jnp.int32)

    q_tile = min(t_q, 256)
    nq = (t_q + q_tile - 1) // q_tile
    pad_q = nq * q_tile - t_q
    q_pack = (
        _pad_tiles(jnp, qir, nq, q_tile, pad_q),
        _pad_tiles(jnp, pq, nq, q_tile, pad_q),
        _pad_tiles(jnp, vq, nq, q_tile, pad_q, False),
        _pad_tiles(jnp, sq, nq, q_tile, pad_q),
    )
    if (not force_tiled) and n_blk <= 2048:
        def _scan_q(_c: Any, xs: Any) -> Tuple[Any, Any]:
            qt, pqt, vqt, sqt = xs
            vt, ot = lax.top_k(_score(qt, blk_rot, bok, bseq, bpe, pqt, vqt, sqt), k_sel)
            return None, jnp.where(vt > _ATOL_TOPK, ot, jnp.int32(-1)).astype(jnp.int32)
        return lax.scan(_scan_q, None, q_pack)[1].reshape(nq * q_tile, k_sel)[:t_q]

    b_tile = min(n_blk, 1024)
    nb_t = (n_blk + b_tile - 1) // b_tile
    pad_b = nb_t * b_tile - n_blk
    b_pack = (
        jnp.arange(nb_t, dtype=jnp.int32) * jnp.int32(b_tile),
        _pad_tiles(jnp, blk_rot, nb_t, b_tile, pad_b),
        _pad_tiles(jnp, bok, nb_t, b_tile, pad_b, False),
        _pad_tiles(jnp, bseq, nb_t, b_tile, pad_b),
        _pad_tiles(jnp, bpe, nb_t, b_tile, pad_b),
    )
    k_step = min(k_sel, b_tile)

    def _scan_qb(_c: Any, xs: Any) -> Tuple[Any, Any]:
        qt, pqt, vqt, sqt = xs

        def _inner_b(cb: Any, bxs: Any) -> Tuple[Any, Any]:
            b_base, brt, bct, bst, bpt = bxs
            tv, to = lax.top_k(_score(qt, brt, bct, bst, bpt, pqt, vqt, sqt), k_step)
            nv, pick = lax.top_k(jnp.concatenate([cb[0], tv], -1), k_sel)
            co = jnp.concatenate([cb[1], to.astype(jnp.int32) + b_base], -1)
            return (nv, jnp.take_along_axis(co, pick, axis=-1)), None

        init = (jnp.full((q_tile, k_sel), jnp.float32(_NEG), jnp.float32), jnp.full((q_tile, k_sel), jnp.int32(-1), jnp.int32))
        (fv, fo), _ = lax.scan(_inner_b, init, b_pack)
        return None, jnp.where(fv > _ATOL_TOPK, fo, jnp.int32(-1)).astype(jnp.int32)

    return lax.scan(_scan_qb, None, q_pack)[1].reshape(nq * q_tile, k_sel)[:t_q]


def _qsa_indexer_topk(
    jax: Any, jnp: Any, lax: Any, cfg: Any, wi: Any, qir: Any, raw_all: Any,
    pa: Any, va: Any, sa: Any, pq: Any, vq: Any, sq: Any, *, cp_meta: Any = None, rope_pos_all: Any = None,
) -> Any:
    c, kt, di = int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk), int(cfg.indexer_head_dim)
    tf, tq, ni = int(raw_all.shape[0]), int(qir.shape[0]), int(qir.shape[1])
    nb = (tf + c - 1) // c
    pad = nb * c - tf
    rp = jnp.pad(raw_all, ((0, pad), (0, 0))) if pad else raw_all
    if cp_meta is not None:
        bok, bseq, bp0, bpe, cb, sb = (
            cp_meta["blk_complete"], cp_meta["blk_seq"], cp_meta["blk_pos0"],
            cp_meta["blk_pos_end"], cp_meta["cos_b"], cp_meta["sin_b"],
        )
    else:
        bok, bseq, bp0, bpe = _blk_meta(jnp, pa, va, sa, c)
        if _is_3d_rope(rope_pos_all):
            cb, sb = _mrope_cos_sin(jnp, (jnp.pad(rope_pos_all, ((0, 0), (0, pad))) if pad else rope_pos_all)[:, ::c], cfg, is_3d=True)
        else:
            cb, sb = _mrope_cos_sin(jnp, bp0, cfg, is_3d=False)
    pooled = norms.zero_centered_rms_norm(jnp.mean(rp.reshape(nb, c, di), 1), wi["k_layernorm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
    br = rope_mod.apply_partial_rope(pooled[:, None, :], cb, sb, jnp=jnp)[:, 0, :]
    if str(jax.default_backend()) == "tpu" and (di % 128) == 0 and (kt % 16) == 0 and 0 < kt <= 4096 and (c & (c - 1)) == 0 and tq >= 1 and nb >= 1:
        from rtp_llm.tpu.worker.kernels.glm53.deepseek_v4.streamindex_topk.streamindex_topk import KVLayout, streamindex_topk

        ps, ms = _SAL_PAGE, _SAL_SEQS
        qc = jnp.bincount(jnp.where(vq, sq, ms), length=ms + 1)[:ms].astype(jnp.int32)
        bc = jnp.bincount(jnp.where(bok, bseq, ms), length=ms + 1)[:ms].astype(jnp.int32)
        mp = (nb + ps - 1) // ps
        bpg, tpg = (bc + jnp.int32(ps - 1)) // jnp.int32(ps), mp + ms
        bi, sbi = jnp.arange(nb, dtype=jnp.int32), jnp.clip(bseq.astype(jnp.int32), 0, ms - 1)
        pg0 = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(bpg[:-1], dtype=jnp.int32)])
        sb0 = jnp.where(bc > 0, jnp.full((ms,), jnp.int32(nb), jnp.int32).at[sbi].min(jnp.where(bok, bi, jnp.int32(nb))), jnp.int32(0))
        dst_k = jnp.where(bok & (bseq >= 0) & (bseq < ms), pg0[sbi] * jnp.int32(ps) + (bi - sb0[sbi]), jnp.int32(tpg * ps))
        kf = jnp.zeros((tpg * ps + 1, di), jnp.float32).at[dst_k].set(br.astype(jnp.float32), mode="drop")[:-1].reshape(tpg, ps, di)
        u8e = jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(jnp.max(jnp.abs(kf), -1, keepdims=True) / jnp.float32(448.0), jnp.float32(2.0 ** -126)))).astype(jnp.int32) + jnp.int32(127), 1, 254).astype(jnp.uint32)
        ckv = jnp.concatenate([
            lax.bitcast_convert_type(jnp.clip(kf / lax.bitcast_convert_type(u8e << jnp.uint32(23), jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn), jnp.uint8).swapaxes(1, 2).reshape(tpg, di // 4, 4, ps),
            jnp.pad(u8e[..., 0].astype(jnp.uint8)[:, None, None, :], ((0, 0), (0, 0), (0, 3), (0, 0))),
        ], 1)
        cuq = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(qc, dtype=jnp.int32)])
        qmx = jnp.full((ms,), jnp.int32(-1), jnp.int32).at[jnp.clip(sq, 0, ms - 1)].max(jnp.where(vq, pq, jnp.int32(-1)))
        bmn = jnp.where(bc > 0, jnp.full((ms,), jnp.int32(0x3FFFFFFF), jnp.int32).at[sbi].min(jnp.where(bok, bp0, jnp.int32(0x3FFFFFFF))), jnp.int32(0))
        slns = jnp.where(qc > 0, jnp.maximum(qmx - bmn + jnp.int32(1), jnp.int32(0)), jnp.int32(0))
        nsp = jnp.where(jnp.any(qc > 0), jnp.max(jnp.where(qc > 0, jnp.arange(ms, dtype=jnp.int32) + jnp.int32(1), jnp.int32(0))), jnp.int32(0))
        pgi = jnp.minimum(pg0[:, None] + jnp.arange(mp, dtype=jnp.int32)[None, :], jnp.int32(tpg - 1)).reshape(-1)
        bq = 128 if (tq % 128) == 0 else (64 if (tq % 64) == 0 else min(128, tq))
        ch_t = 256 if (tq % 256 == 0 and 256 % bq == 0) else (128 if (tq % 128 == 0 and 128 % bq == 0) else bq)
        lsel = streamindex_topk(
            qir.astype(jnp.bfloat16), jnp.full((tq, ni), jnp.float32(di ** -0.5), jnp.bfloat16), ckv, slns, pgi, cuq,
            jnp.array([0, 0, nsp], jnp.int32), k=kt, compression_ratio=c, num_kv_pages_per_block=(1, 1, 1),
            num_queries_per_block=(min(16, bq), bq, bq), kv_layout=KVLayout.SEQ_ALONG_LANE, cp_size=1, chunk_tokens=ch_t,
        )
        return jnp.where((lsel >= 0) & vq[:, None], lsel + sb0[jnp.clip(sq.astype(jnp.int32), 0, ms - 1)][:, None], jnp.int32(-1)).astype(jnp.int32)
    return _tiled_topk_scan(jnp, lax, qir, br, bok, bseq, bpe, pq, vq, sq, k_top=kt, d_idx=di)


def qsa_hist_prepare_and_topk(
    jnp: Any, lax: Any, cfg: Any, w_idx: Any, q_idx_rot: Any, raw_all: Any, pos_l: Any, valid_l: Any,
    seq_l: Any, valid_all: Any, rope_pos_all: Any, *, hist_blk: Any, init_ring: Any, prev_i32: Any, open_blk_pos0: Any,
) -> Tuple[Any, Any, Any, int, int]:
    """Combine historical completed blocks + [init_ring, raw_all] new blocks and run full tiled top-k."""
    c, d_idx, k_top, t_all = int(cfg.indexer_compress_ratio), int(cfg.indexer_head_dim), int(cfg.indexer_block_topk), int(raw_all.shape[0])
    b0 = prev_i32 // jnp.int32(c)
    ar_c, shift_r = jnp.arange(c, dtype=jnp.int32), jnp.int32(c) - (prev_i32 % jnp.int32(c))
    r_right = jnp.where((ar_c >= shift_r)[:, None], init_ring.astype(jnp.float32)[(ar_c - shift_r) % c], jnp.float32(0.0))
    n_new_blk = (t_all + c - 1) // c + 1
    r_cat = jnp.concatenate([r_right, raw_all.astype(jnp.float32), jnp.zeros((max(c, n_new_blk * c + c - t_all), d_idx), jnp.float32)], 0)
    r_blk = lax.dynamic_slice(r_cat, (shift_r, 0), (n_new_blk * c, d_idx))
    pooled_n = norms.zero_centered_rms_norm(jnp.mean(r_blk.reshape(n_new_blk, c, d_idx), 1), w_idx["k_layernorm"], out_dtype=jnp.float32, jnp=jnp, lax=lax)
    tok_j0 = (b0 + jnp.arange(n_new_blk, dtype=jnp.int32)) * jnp.int32(c)
    tok_je = tok_j0 + jnp.int32(c - 1)
    if _is_3d_rope(rope_pos_all):
        pos_n3 = jnp.where((tok_j0 >= prev_i32)[None, :], rope_pos_all[:, jnp.clip(tok_j0 - prev_i32, 0, max(0, t_all - 1))], open_blk_pos0[:, None])
        cos_nb, sin_nb = _mrope_cos_sin(jnp, pos_n3, cfg, is_3d=True)
    else:
        cos_nb, sin_nb = _mrope_cos_sin(jnp, tok_j0, cfg, is_3d=False)
    new_blk_rot = rope_mod.apply_partial_rope(pooled_n[:, None, :], cos_nb, sin_nb, jnp=jnp)[:, 0, :]
    rel_e, rel_s = tok_je - prev_i32, tok_j0 - prev_i32
    new_comp = (rel_e >= 0) & (rel_e < t_all) & valid_all[jnp.clip(rel_e, 0, max(0, t_all - 1))] & ((rel_s < 0) | valid_all[jnp.clip(rel_s, 0, max(0, t_all - 1))])
    n_hb = int(hist_blk.shape[0])
    ar_hb = jnp.arange(n_hb, dtype=jnp.int32)
    sel_all = _tiled_topk_scan(
        jnp, lax, q_idx_rot,
        jnp.concatenate([hist_blk.astype(jnp.float32), new_blk_rot.astype(jnp.float32)], 0),
        jnp.concatenate([ar_hb < b0, new_comp], 0),
        jnp.zeros((n_hb + n_new_blk,), jnp.int32),
        jnp.concatenate([ar_hb * jnp.int32(c) + jnp.int32(c - 1), tok_je], 0),
        pos_l, valid_l, seq_l, k_top=k_top, d_idx=d_idx, force_tiled=True,
    )
    return (
        jnp.where((sel_all >= 0) & (sel_all < b0), sel_all, jnp.int32(-1)),
        jnp.where(sel_all >= jnp.int32(n_hb), sel_all - jnp.int32(n_hb), jnp.int32(-1)),
        b0, n_hb, n_new_blk,
    )


def _tiled_sparse_attn(
    jnp: Any, lax: Any, q_in: Any, k_in: Any, v_in: Any, sel: Any,
    pos_q: Any, seq_q: Any, val_q: Any, pos_k: Any, seq_k: Any, val_k: Any,
    acc_o: Any, acc_lse: Any, *, k_blk_idx: Any, blk_off: Any, n_win: int, c: int, bq_max: int = 256, bk_max: int = 512,
) -> Tuple[Any, Any]:
    """2D QxK tiled sparse online-softmax merge with bounded ``(bq, n_win)`` block-hit masks."""
    t_q, h_l, d = (int(x) for x in q_in.shape)
    t_k = int(k_in.shape[0])
    bq, bk = min(t_q, bq_max), min(t_k, bk_max)
    nq, nk = (t_q + bq - 1) // bq, (t_k + bk - 1) // bk
    pq, pk = nq * bq - t_q, nk * bk - t_k
    tail_pos = ((pos_q + 1) // c) * c
    q_pack = (
        _pad_tiles(jnp, q_in, nq, bq, pq), _pad_tiles(jnp, sel, nq, bq, pq, -1),
        _pad_tiles(jnp, pos_q, nq, bq, pq), _pad_tiles(jnp, seq_q, nq, bq, pq),
        _pad_tiles(jnp, val_q, nq, bq, pq, False), _pad_tiles(jnp, tail_pos, nq, bq, pq),
        _pad_tiles(jnp, acc_o, nq, bq, pq), _pad_tiles(jnp, acc_lse, nq, bq, pq, -jnp.inf),
    )
    k_pack = (
        _pad_tiles(jnp, k_in, nk, bk, pk), _pad_tiles(jnp, v_in, nk, bk, pk),
        _pad_tiles(jnp, pos_k, nk, bk, pk), _pad_tiles(jnp, seq_k, nk, bk, pk),
        _pad_tiles(jnp, val_k, nk, bk, pk, False), _pad_tiles(jnp, k_blk_idx, nk, bk, pk),
    )
    q_rng = jnp.arange(bq, dtype=jnp.int32)[:, None]

    def _scan_q(_c: Any, qxs: Any) -> Tuple[Any, Any]:
        qt, selt, pqt, sqt, vqt, tpt, aot, alt = qxs
        in_w = (selt >= blk_off) & (selt < blk_off + jnp.int32(n_win))
        bh_q = jnp.zeros((bq, n_win + 1), jnp.bool_).at[q_rng, jnp.where(in_w, selt - blk_off, jnp.int32(n_win))].set(True)[:, :n_win]

        def _scan_k(ck: Any, kxs: Any) -> Tuple[Any, Any]:
            kt, vt, pkt, skt, vkt, kbt = kxs
            hit_b = bh_q[:, jnp.clip(kbt - blk_off, 0, n_win - 1)]
            co, cl = gqa_rpa.chunk_masked_attn_bf16(jnp, lax, qt, kt, vt, _sparse_mask(sqt, skt, vqt, vkt, pqt, pkt, hit_b, tpt))
            return gqa_rpa.merge_attn_states_jax(ck[0], ck[1], co, cl), None

        return None, lax.scan(_scan_k, (aot, alt), k_pack)[0]

    _, (nao_t, nal_t) = lax.scan(_scan_q, None, q_pack)
    return nao_t.reshape(nq * bq, h_l, d)[:t_q], nal_t.reshape(nq * bq, h_l)[:t_q]


def _attend_hist_kv_tiled(
    jax: Any, jnp: Any, lax: Any, q_rot: Any, hist_k_loc: Any, hist_v_loc: Any, sel_hist: Any,
    pos_l: Any, seq_l: Any, valid_l: Any, *, prev_i32: Any, c: int, n_hb: int, cp_axis: Optional[str], cp_size: int,
) -> Tuple[Any, Any]:
    """Streamed/tiled sparse attention over historical KV ``[0, prev)`` returning ``(out, lse)``."""
    del n_hb
    t_l, h_l, d = (int(x) for x in q_rot.shape)
    hist_t_loc, kvh_l = int(hist_k_loc.shape[0]), int(hist_k_loc.shape[1])
    rep_l, n_hb_loc = h_l // kvh_l, max(1, hist_t_loc // c)
    acc_o, acc_lse = jnp.zeros((t_l, h_l, d), jnp.float32), jnp.full((t_l, h_l), -jnp.inf, jnp.float32)
    rank_cur = lax.axis_index(cp_axis) if (cp_size > 1 and cp_axis is not None) else jnp.int32(0)
    perm = [(i, (i + 1) % int(cp_size)) for i in range(int(cp_size))] if (cp_size > 1 and cp_axis is not None) else ()
    hk_cur, hv_cur = hist_k_loc.astype(jnp.bfloat16), hist_v_loc.astype(jnp.bfloat16)
    use_splash = str(jax.default_backend()) == "tpu" and (t_l % 128) == 0 and (hist_t_loc % 512) == 0 and (d % 128) == 0 and (hist_t_loc % c) == 0
    for step_i in range(max(1, int(cp_size))):
        p_off, blk_off = rank_cur * jnp.int32(hist_t_loc), rank_cur * jnp.int32(n_hb_loc)
        pos_h = p_off + jnp.arange(hist_t_loc, dtype=jnp.int32)
        val_h, seq_h = pos_h < prev_i32, jnp.zeros((hist_t_loc,), jnp.int32)
        if use_splash:
            q_gqa = q_rot.astype(jnp.bfloat16).reshape(t_l, kvh_l, rep_l, d).transpose(1, 2, 0, 3)
            co, clse = gqa_rpa.splash_gqa_block_sparse_chunked(
                jnp, lax, q_gqa, hk_cur.swapaxes(0, 1), hv_cur.swapaxes(0, 1), sel_hist,
                pos_l, seq_l, valid_l, pos_h, seq_h, val_h,
                n_blocks=n_hb_loc, c=c, sm_scale=float(d ** -0.5), bq=128, bk=512,
                q_chunk=512, return_lse=True, blk_offset=blk_off,
            )
            acc_o, acc_lse = gqa_rpa.merge_attn_states_jax(
                acc_o, acc_lse, co.reshape(h_l, t_l, d).swapaxes(0, 1), clse.reshape(h_l, t_l).swapaxes(0, 1),
            )
        else:
            acc_o, acc_lse = _tiled_sparse_attn(
                jnp, lax, q_rot, hk_cur, hv_cur, sel_hist, pos_l, seq_l, valid_l, pos_h, seq_h, val_h,
                acc_o, acc_lse, k_blk_idx=(pos_h // jnp.int32(c)), blk_off=blk_off, n_win=n_hb_loc, c=c,
            )
        if step_i + 1 < int(cp_size) and perm:
            hk_cur, hv_cur, rank_cur = lax.ppermute((hk_cur, hv_cur, rank_cur), cp_axis, perm)
    return acc_o, acc_lse


def _qsa_ulysses_sparse(
    jax: Any, jnp: Any, lax: Any, cfg: Any, wi: Any, qir: Any, qr: Any, krl: Any, vn: Any, rn: Any,
    pl: Any, sl: Any, vl: Any, *, cp_axis: str, cp_size: int, cp_meta: Dict[str, Any],
) -> Any:
    tl, nh, d = (int(x) for x in qr.shape)
    kvh, c, di = int(krl.shape[1]), int(cfg.indexer_compress_ratio), int(cfg.indexer_head_dim)
    ta, nb, hl, rep, wkv = tl * cp_size, (tl * cp_size + c - 1) // c, nh // cp_size, nh // kvh, kvh * d
    kva = lax.all_gather(jnp.concatenate([krl.astype(jnp.bfloat16).reshape(tl, wkv), vn.astype(jnp.bfloat16).reshape(tl, wkv), rn.astype(jnp.bfloat16).reshape(tl, di)], -1), cp_axis, axis=0, tiled=True)
    ka, va, ra = kva[:, :wkv].reshape(ta, kvh, d), kva[:, wkv : 2 * wkv].reshape(ta, kvh, d), kva[:, 2 * wkv :]
    pa, sa, vla = cp_meta["pos_all"], cp_meta["seq_all"], cp_meta["val_all"]
    sel_all = lax.all_gather(_qsa_indexer_topk(jax, jnp, lax, cfg, wi, qir, ra, pa, vla, sa, pl, vl, sl, cp_meta=cp_meta), cp_axis, axis=0, tiled=True)
    qu = lax.all_to_all(qr.astype(jnp.bfloat16).reshape(tl, cp_size, hl, d), cp_axis, split_axis=1, concat_axis=0, tiled=True).reshape(ta, hl, d).transpose(1, 0, 2)
    rk = lax.axis_index(cp_axis)

    def _run_group(q_gqa: Any, k_kv: Any, v_kv: Any) -> Any:
        co = gqa_rpa.splash_gqa_block_sparse_chunked(
            jnp, lax, q_gqa, k_kv, v_kv, sel_all, pa, sa, vla, pa, sa, vla,
            n_blocks=nb, c=c, sm_scale=float(d ** -0.5), bq=128, bk=512, q_chunk=512,
        )
        return co.reshape(int(q_gqa.shape[0]) * int(q_gqa.shape[1]), ta, d)

    if (rep % hl) == 0:
        kv_i = (rk * jnp.int32(hl)) // jnp.int32(rep)
        ou = _run_group(qu[None, ...], lax.dynamic_slice(ka, (0, kv_i, 0), (ta, 1, d)).swapaxes(0, 1), lax.dynamic_slice(va, (0, kv_i, 0), (ta, 1, d)).swapaxes(0, 1))
    else:
        outs = []
        for hi in range(hl):
            kv_i = (rk * jnp.int32(hl) + jnp.int32(hi)) // jnp.int32(rep)
            outs.append(_run_group(qu[hi : hi + 1][None, ...], lax.dynamic_slice(ka, (0, kv_i, 0), (ta, 1, d)).swapaxes(0, 1), lax.dynamic_slice(va, (0, kv_i, 0), (ta, 1, d)).swapaxes(0, 1))[0])
        ou = jnp.stack(outs, 0)
    o_msk = jnp.where(vla[:, None, None], ou.astype(jnp.bfloat16).transpose(1, 0, 2), jnp.zeros((), jnp.bfloat16))
    return lax.all_to_all(o_msk.reshape(ta, 1, hl, d), cp_axis, split_axis=0, concat_axis=1, tiled=True).reshape(tl, nh, d).astype(jnp.float32)


def _qsa_cp_forward(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: Any, mixed: Any, pl: Any, sl: Any, vl: Any, *,
    cp_axis: str, cp_size: int, fp8_qi: Any, fp8_o: Any, cp_meta: Optional[Dict[str, Any]],
    rope_pos_l: Any = None, hist_k_loc: Any = None, hist_v_loc: Any = None, hist_blk: Any = None,
    init_ring: Any = None, prev_i32: Any = None, open_blk_pos0: Any = None,
) -> Tuple[Any, Any, Any, Any]:
    ht, d, c, kt = int(cfg.num_attention_heads), int(cfg.head_dim), int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk)
    tl, is_tpu = int(mixed.shape[0]), (str(jax.default_backend()) == "tpu")
    dt, qi, qa, gt, kn, vn, rn = _qsa_project(jax, jnp, lax, cfg, w, mixed, fp8_qi)
    ta, nb = tl * cp_size, (tl * cp_size + c - 1) // c
    if cp_meta is not None:
        cl, snl, pa, sa, vla = cp_meta["cos_l"], cp_meta["sin_l"], cp_meta["pos_all"], cp_meta["seq_all"], cp_meta["val_all"]
    else:
        cl, snl = _mrope_cos_sin(jnp, rope_pos_l if rope_pos_l is not None else pl, cfg, is_3d=_is_3d_rope(rope_pos_l))
        pa = sa = vla = None
    qr, krl = rope_mod.apply_partial_rope(qa, cl, snl, jnp=jnp), rope_mod.apply_partial_rope(kn, cl, snl, jnp=jnp)
    if hist_k_loc is not None and hist_v_loc is not None and hist_blk is not None and init_ring is not None:
        if pa is None:
            psv = lax.all_gather(jnp.stack([pl.astype(jnp.int32), sl.astype(jnp.int32), vl.astype(jnp.int32)], -1), cp_axis, axis=0, tiled=True)
            pa, sa, vla = psv[:, 0], psv[:, 1], psv[:, 2] != 0
        rpa = cp_meta.get("rope_pos_all") if cp_meta is not None else (lax.all_gather(rope_pos_l.T, cp_axis, axis=0, tiled=True).T if (rope_pos_l is not None and cp_size > 1) else rope_pos_l)
        raw_all = lax.all_gather(rn, cp_axis, axis=0, tiled=True) if cp_size > 1 else rn
        sel_h, sel_n, b0_h, n_hb, n_nb = qsa_hist_prepare_and_topk(
            jnp, lax, cfg, w["indexer"], rope_mod.apply_partial_rope(qi, cl, snl, jnp=jnp), raw_all, pl, vl, sl, vla, rpa,
            hist_blk=hist_blk, init_ring=init_ring, prev_i32=prev_i32, open_blk_pos0=open_blk_pos0,
        )
        ao, al = _attend_hist_kv_tiled(jax, jnp, lax, qr, hist_k_loc, hist_v_loc, sel_h, pl, sl, vl, prev_i32=prev_i32, c=c, n_hb=n_hb, cp_axis=cp_axis, cp_size=int(cp_size))
        perm = [(i, (i + 1) % cp_size) for i in range(cp_size)]
        kc, vc, pc, sc, vlc = krl.astype(dt), vn.astype(dt), pl, sl, vl
        for st_i in range(cp_size):
            ao, al = _tiled_sparse_attn(jnp, lax, qr, kc, vc, sel_n, pl, sl, vl, pc, sc, vlc, ao, al, k_blk_idx=(pc // jnp.int32(c)) - b0_h, blk_off=jnp.int32(0), n_win=n_nb, c=c)
            if st_i + 1 < cp_size:
                kc, vc, pc, sc, vlc = lax.ppermute((kc, vc, pc, sc, vlc), cp_axis, perm)
    elif is_tpu and nb <= kt and (tl % 128) == 0 and (d % 128) == 0:
        ao = gqa_rpa.splash_ring_causal_cp(jnp, lax, qr, krl, vn, pl, sl, vl, cp_axis=cp_axis, cp_size=cp_size, k_blk_ok_l=cp_meta["k_blk_ok_l"], compress_ratio=c)
    elif is_tpu and (tl % 512) == 0 and (d % 128) == 0 and (tl % c) == 0:
        sel = _qsa_indexer_topk(jax, jnp, lax, cfg, w["indexer"], rope_mod.apply_partial_rope(qi, cl, snl, jnp=jnp), lax.all_gather(rn, cp_axis, axis=0, tiled=True), pa, vla, sa, pl, vl, sl, cp_meta=cp_meta)
        ao = gqa_rpa.splash_ring_sparse_cp(jnp, lax, qr, krl, vn, None, pl, sl, vl, cp_axis=cp_axis, cp_size=cp_size, c=c, sel=sel)
    elif is_tpu and (tl % 128) == 0 and (ta % 512) == 0 and (ta % c) == 0 and (ht % cp_size) == 0 and (d % 128) == 0:
        ao = _qsa_ulysses_sparse(jax, jnp, lax, cfg, w["indexer"], rope_mod.apply_partial_rope(qi, cl, snl, jnp=jnp), qr, krl, vn, rn, pl, sl, vl, cp_axis=cp_axis, cp_size=cp_size, cp_meta=cp_meta)
    else:
        sel = _qsa_indexer_topk(jax, jnp, lax, cfg, w["indexer"], rope_mod.apply_partial_rope(qi, cl, snl, jnp=jnp), lax.all_gather(rn, cp_axis, axis=0, tiled=True), pa, vla, sa, pl, vl, sl, cp_meta=cp_meta)
        ao, al = jnp.zeros((tl, ht, d), jnp.float32), jnp.full((tl, ht), -jnp.inf, jnp.float32)
        kc, vc, pc, sc, vlc, rc = krl.astype(dt), vn.astype(dt), pl, sl, vl, lax.axis_index(cp_axis)
        perm, ar_tl = [(i, (i + 1) % cp_size) for i in range(cp_size)], jnp.arange(tl, dtype=jnp.int32)
        if tl <= 256 and nb <= 1024:
            bh, tp = _blk_hit_mask(jnp, sel, nb), ((pl + 1) // c) * c
            for st_i in range(cp_size):
                hit_c = bh[:, jnp.minimum((rc * jnp.int32(tl) + ar_tl) // c, nb - 1)]
                ao, al = gqa_rpa.merge_attn_states_jax(ao, al, *gqa_rpa.chunk_masked_attn_bf16(jnp, lax, qr, kc, vc, _sparse_mask(sl, sc, vl, vlc, pl, pc, hit_c, tp)))
                if st_i + 1 < cp_size:
                    kc, vc, pc, sc, vlc, rc = lax.ppermute((kc, vc, pc, sc, vlc, rc), cp_axis, perm)
        else:
            for st_i in range(cp_size):
                ao, al = _tiled_sparse_attn(jnp, lax, qr, kc, vc, sel, pl, sl, vl, pc, sc, vlc, ao, al, k_blk_idx=jnp.minimum((rc * jnp.int32(tl) + ar_tl) // c, nb - 1), blk_off=jnp.int32(0), n_win=nb, c=c)
                if st_i + 1 < cp_size:
                    kc, vc, pc, sc, vlc, rc = lax.ppermute((kc, vc, pc, sc, vlc, rc), cp_axis, perm)
    out = lin_mod.fp8_dense_dot(ao.astype(dt).reshape(tl, ht * d) * norms.sigmoid(gt, jnp=jnp).astype(dt), w["o_proj"], fp8_o, lax=lax, jnp=jnp)
    return out, krl.astype(kn.dtype), vn, rn


def _qsa_tp_forward(
    jax: Any, jnp: Any, lax: Any, cfg: Any, w: Any, mixed: Any, pa: Any, sa: Any, va: Any, *,
    tp_axis: str, tp_size: int, rank: Any, fp8_qi: Any = None, fp8_o: Any = None, rope_pos: Any = None,
    hist_k: Any = None, hist_v: Any = None, hist_blk: Any = None, init_ring: Any = None,
    prev_i32: Any = None, open_blk_pos0: Any = None,
) -> Tuple[Any, Any, Any, Any]:
    ht, kvh, d = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    c, kt = int(cfg.indexer_compress_ratio), int(cfg.indexer_block_topk)
    hl, t, rt, nb, ol = ht // tp_size, int(mixed.shape[0]), ht // kvh, (int(mixed.shape[0]) + c - 1) // c, None
    dt, qi, qa, gt, kn, vn, rn = _qsa_project(jax, jnp, lax, cfg, w, mixed, fp8_qi if tp_size == 1 else None)
    if tp_size > 1:
        qal = lax.dynamic_slice(qa, (0, rank * jnp.int32(hl), 0), (t, hl, d))
        gtl = lax.dynamic_slice(gt.reshape(t, ht, d), (0, rank * jnp.int32(hl), 0), (t, hl, d)).reshape(t, hl * d)
    else:
        qal, gtl = qa, gt
    ca, sna = _mrope_cos_sin(jnp, rope_pos if rope_pos is not None else pa, cfg, is_3d=_is_3d_rope(rope_pos))
    qir, qr, kr = rope_mod.apply_partial_rope(qi, ca, sna, jnp=jnp), rope_mod.apply_partial_rope(qal, ca, sna, jnp=jnp), rope_mod.apply_partial_rope(kn, ca, sna, jnp=jnp)
    if hist_k is not None and hist_v is not None and hist_blk is not None and init_ring is not None:
        sel_h, sel_n, b0_h, n_hb, n_nb = qsa_hist_prepare_and_topk(
            jnp, lax, cfg, w["indexer"], qir, rn, pa, va, sa, va, rope_pos,
            hist_blk=hist_blk, init_ring=init_ring, prev_i32=prev_i32, open_blk_pos0=open_blk_pos0,
        )
        kv_g = (jnp.arange(hl, dtype=jnp.int32) + rank * jnp.int32(hl)) // rt
        ao, al = _attend_hist_kv_tiled(jax, jnp, lax, qr, hist_k[:, kv_g, :], hist_v[:, kv_g, :], sel_h, pa, sa, va, prev_i32=prev_i32, c=c, n_hb=n_hb, cp_axis=None, cp_size=1)
        ol = _tiled_sparse_attn(
            jnp, lax, qr.astype(dt), kr[:, kv_g, :].astype(dt), vn[:, kv_g, :].astype(dt), sel_n,
            pa, sa, va, pa, sa, va, ao, al, k_blk_idx=(pa // jnp.int32(c)) - b0_h, blk_off=jnp.int32(0), n_win=n_nb, c=c,
        )[0].reshape(t, hl * d)
    elif str(jax.default_backend()) == "tpu" and (t % 128) == 0 and (d % 128) == 0:
        if hl >= rt and (kvh % tp_size) == 0:
            kvhl, lokv, repl = kvh // tp_size, rank * jnp.int32(kvh // tp_size), rt
        elif rt > hl and (rt % hl) == 0:
            kvhl, lokv, repl = 1, (rank * jnp.int32(hl)) // jnp.int32(rt), hl
        else:
            kvhl, lokv, repl = 0, jnp.int32(0), 0
        if kvhl > 0:
            ksl = (lax.dynamic_slice(kr, (0, lokv, 0), (t, kvhl, d)) if tp_size > 1 else kr).swapaxes(0, 1)
            vsl = (lax.dynamic_slice(vn, (0, lokv, 0), (t, kvhl, d)) if tp_size > 1 else vn).swapaxes(0, 1)
            qg = qr.astype(jnp.bfloat16).reshape(t, kvhl, repl, d).transpose(1, 2, 0, 3)
            if nb <= kt:
                bk_sz = 512 if (t % 512) == 0 else (256 if (t % 256) == 0 else 128)
                og = gqa_rpa.splash_gqa_causal_pallas(
                    jnp, lax, qg, ksl, vsl, pa, sa, va, pa, sa, va, sm_scale=float(d ** -0.5), bq=128, bk=bk_sz,
                    k_blk_ok=_blk_meta(jnp, pa, va, sa, c)[0][jnp.arange(t, dtype=jnp.int32) // c], compress_ratio=c,
                )
            elif (t % 512) == 0 and (t % c) == 0:
                sel = _qsa_indexer_topk(jax, jnp, lax, cfg, w["indexer"], qir, rn, pa, va, sa, pa, va, sa, rope_pos_all=rope_pos)
                og = gqa_rpa.splash_gqa_block_sparse_chunked(
                    jnp, lax, qg, ksl, vsl, sel, pa, sa, va, pa, sa, va,
                    n_blocks=nb, c=c, sm_scale=float(d ** -0.5), bq=128, bk=512, q_chunk=512,
                )
            else:
                og = None
            if og is not None:
                ol = jnp.where(va[:, None, None], og.reshape(hl, t, d).swapaxes(0, 1), jnp.float32(0.0)).reshape(t, hl * d)
    if ol is None:
        sel = _qsa_indexer_topk(jax, jnp, lax, cfg, w["indexer"], qir, rn, pa, va, sa, pa, va, sa, rope_pos_all=rope_pos)
        tp, kvg, ch = ((pa + 1) // c) * c, (jnp.arange(hl, dtype=jnp.int32) + rank * jnp.int32(hl)) // rt, 512
        qdt, kl, vl = qr.astype(dt), kr[:, kvg, :].astype(dt), vn[:, kvg, :].astype(dt)
        if t <= ch:
            bh = _blk_hit_mask(jnp, sel, nb)
            ol = gqa_rpa.chunk_masked_attn_bf16(jnp, lax, qdt, kl, vl, _sparse_mask(sa, sa, va, va, pa, pa, bh[:, jnp.arange(t, dtype=jnp.int32) // c], tp))[0].reshape(t, hl * d)
        else:
            ao, _ = _tiled_sparse_attn(
                jnp, lax, qdt, kl, vl, sel, pa, sa, va, pa, sa, va,
                jnp.zeros((t, hl, d), jnp.float32), jnp.full((t, hl), -jnp.inf, jnp.float32),
                k_blk_idx=jnp.minimum(jnp.arange(t, dtype=jnp.int32) // c, nb - 1),
                blk_off=jnp.int32(0), n_win=nb, c=c, bq_max=ch, bk_max=ch,
            )
            ol = ao.reshape(t, hl * d)
    oin = ol.astype(dt) * norms.sigmoid(gtl, jnp=jnp).astype(dt)
    if tp_size > 1:
        w_loc = lax.dynamic_slice(jnp.asarray(w["o_proj"], dt).reshape(cfg.hidden_size, ht, d), (0, rank * jnp.int32(hl), 0), (cfg.hidden_size, hl, d)).reshape(cfg.hidden_size, hl * d)
        out_o = spmd_mesh.tp_row_allreduce(lin_mod.bf16_dot(oin, w_loc, lax=lax, jnp=jnp), tp_axis).astype(jnp.float32)
    else:
        out_o = lin_mod.fp8_dense_dot(oin, w["o_proj"], fp8_o, lax=lax, jnp=jnp).astype(jnp.float32)
    return out_o, kr.astype(kn.dtype), vn, rn


__all__ = [
    "_ATOL_TOPK", "_NEG", "_SAL_PAGE", "_SAL_SEQS", "_attend_hist_kv_tiled", "_blk_hit_mask", "_blk_meta",
    "_build_cp_meta", "_qsa_cp_forward", "_qsa_indexer_topk", "_qsa_project", "_qsa_tp_forward",
    "_qsa_ulysses_sparse", "_sparse_mask", "qsa_hist_prepare_and_topk",
]
