# -*- coding: utf-8 -*-
"""Kimi-Linear unified zero-recompile fixed-(S_max, P_max) paged MLA and host staging."""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import (
    DEFAULT_S_MAX,
    PrefillContractSpec,
    compute_p_max,
)
from rtp_llm.tpu.worker.modules.attention import gdn_kda, gqa_rpa
from rtp_llm.tpu.worker.modules.base import norms as base_norms
from rtp_llm.tpu.worker.runtime import async_chain, spmd_mesh
from rtp_llm.tpu.worker.models.kimi.config import choose_bucket, require_worker_jax
from rtp_llm.tpu.worker.models.kimi.weights import KimiCpPrefillStaged, KimiStepPrepared


class KimiPrefillBounds(NamedTuple):
    q_buckets: Tuple[int, ...]
    q_chunk: int
    s_max: int
    p_max: int
    k_pg: int
    spec: PrefillContractSpec


def resolve_kimi_prefill_bounds(
    cfg: Any,
    cfg_map: Optional[Mapping[str, Any]],
    pools: Any,
    cg: Any,
    *,
    cp_size: int = 1,
    tp_size: int = 1,
) -> KimiPrefillBounds:
    qb = tuple(int(b) for b in cg.prefill_token_buckets)
    ns = max(1, int(pools.binding.kda_state.num_slots))
    nb = max(1, int(pools.binding.mla_latent.num_blocks))
    pt = max(1, int(pools.binding.mla_latent.page_tokens))
    raw_s = cfg_map["prefill_seq_capacity"] if (cfg_map is not None and "prefill_seq_capacity" in cfg_map and cfg_map["prefill_seq_capacity"] is not None) else None
    s_max = max(1, min(int(raw_s) if raw_s is not None else DEFAULT_S_MAX, ns))
    raw_ml = None
    if cfg_map is not None:
        if "max_model_len" in cfg_map and cfg_map["max_model_len"]:
            raw_ml = int(cfg_map["max_model_len"])
        elif "max_seq_len" in cfg_map and cfg_map["max_seq_len"]:
            raw_ml = int(cfg_map["max_seq_len"])
    max_len = max(1, raw_ml if raw_ml is not None else int(cfg.model_max_length))
    p_align = 4 if nb >= 4 else 1
    p_max = compute_p_max(
        max_len,
        pt,
        kv_num_blocks=nb,
        align=p_align,
        min_blocks_to_cap=(1 if nb < 128 else 128),
    )
    k_pg = 4 if (p_max % 4 == 0) else (2 if (p_max % 2 == 0) else 1)
    assert_nrc = bool(cg.assert_no_runtime_compile) if "assert_no_runtime_compile" in dir(cg) else True
    spec = PrefillContractSpec(
        q_buckets=qb,
        q_chunk=max(qb),
        p_max=p_max,
        s_max=s_max,
        page_size=pt,
        cp_size=max(1, int(cp_size)),
        tp_size=max(1, int(tp_size)),
        assert_no_runtime_compile=assert_nrc,
    )
    return KimiPrefillBounds(qb, max(qb), s_max, p_max, k_pg, spec)


def stage_cp_prefill_host(
    token_ids: Sequence[int],
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    kda_slots: Sequence[Optional[int]],
    num_slots: int,
    t_bucket: int,
    page_tokens: int,
    num_blocks: int,
    conv_kernel: int = 4,
    bsz_bucket: Optional[int] = None,
    *,
    s_max: Optional[int] = None,
    p_max: Optional[int] = None,
    mega_ok: bool = False,
) -> KimiCpPrefillStaged:
    import numpy as np

    z, i32, bo = np.zeros, np.int32, np.bool_
    cu = [int(c) for c in cu_q]
    t_b = int(t_bucket)
    actual = cu[-1]
    if t_b < actual:
        raise ValueError(f"prefill bucket {t_b} < actual tokens {actual}")
    bsz = max(1, len(cu) - 1)
    km1 = max(1, int(conv_kernel) - 1)
    bsz_eff = max(bsz, int(s_max)) if s_max is not None else (max(bsz, int(bsz_bucket)) if bsz_bucket is not None else bsz)
    raw_pp = max(1, max((((int(s) + page_tokens - 1) // page_tokens) for s in seq_lens), default=1))
    max_pp = int(p_max) if p_max is not None else raw_pp
    if raw_pp > max_pp:
        raise ValueError(f"prefix pages {raw_pp} exceeds pinned p_max={max_pp}")
    tok_pad, q_pos, w_rows, tok_seq_idx = (z((t_b,), i32) for _ in range(4))
    valid, w_valid, tok_first, tok_last = (z((t_b,), bo) for _ in range(4))
    q_seq_id = np.full((t_b,), -1, i32)
    win_idx = z((t_b, int(conv_kernel)), i32)
    tok_pad[:actual] = np.asarray(list(token_ids), i32)
    valid[:actual] = True
    pref_pages = z((bsz_eff, max_pp), i32)
    pref_lens = z((bsz_eff,), i32)
    seq_slots = z((bsz_eff,), i32)
    write_mask = z((bsz_eff,), bo)
    final_idx = z((bsz_eff, km1), i32)
    last_tok_idx = np.full((bsz_eff,), -1, i32)
    base_raw = bsz_eff * km1
    m_grid = np.arange(t_b, dtype=i32)
    j_arr = np.arange(int(conv_kernel), dtype=i32)[None, :]
    r_arr = np.arange(km1, dtype=i32)
    for b in range(len(cu) - 1):
        lo, hi, s0 = cu[b], cu[b + 1], int(seq_lens[b])
        q_b = hi - lo
        pref_lens[b] = s0
        raw_s = kda_slots[b] if b < len(kda_slots) else None
        sid = 0 if raw_s is None else int(raw_s)
        q_pos[lo:hi] = s0 + m_grid[:q_b]
        q_seq_id[lo:hi] = b
        tok_seq_idx[lo:hi] = b
        if not 0 <= sid < int(num_slots):
            raise ValueError(f"KDA slot {sid} out of [0, {num_slots})")
        seq_slots[b] = sid
        write_mask[b] = (raw_s is not None) and sid > 0 and q_b > 0
        tbl = [int(p) for p in block_tables[b]]
        if q_b > 0:
            tok_first[lo] = True
            tok_last[hi - 1] = True
            last_tok_idx[b] = hi - 1
            rel = m_grid[:q_b, None] - (km1 - j_arr)
            f_rel = q_b - (km1 - r_arr)
            win_idx[lo:hi] = np.where(rel < 0, b * km1 + (km1 + rel), base_raw + lo + rel)
            final_idx[b] = np.where(f_rel < 0, b * km1 + (km1 + f_rel), base_raw + lo + f_rel)
        if tbl:
            pref_pages[b, : min(max_pp, len(tbl))] = tbl[:max_pp]
        if q_b > 0 and tbl:
            abs_p = s0 + m_grid[:q_b]
            bi = abs_p // page_tokens
            pids = np.asarray(tbl, i32)[np.minimum(bi, len(tbl) - 1)]
            vp = (bi < len(tbl)) & (0 <= pids) & (pids < num_blocks)
            w_rows[lo:hi] = np.where(vp, pids * page_tokens + (abs_p % page_tokens), 0)
            w_valid[lo:hi] = vp
    return KimiCpPrefillStaged(
        total_actual=actual,
        t_bucket=t_b,
        tok_ids=tok_pad,
        q_pos=q_pos,
        q_seq_id=q_seq_id,
        valid=valid,
        w_rows=w_rows,
        w_valid=w_valid,
        pref_pages=pref_pages,
        pref_lens=pref_lens,
        seq_slots=seq_slots,
        win_idx=win_idx,
        tok_seq_idx=tok_seq_idx,
        tok_first=tok_first,
        tok_last=tok_last,
        write_mask=write_mask,
        final_idx=final_idx,
        num_slots=int(num_slots),
        last_tok_idx=last_tok_idx,
        n_valid_seqs=bsz,
        mega_ok=bool(mega_ok),
    )


def _project_kv_heads(
    lat: Any, kv_b: Any, ln_w: Any, heads_l: int, lora: int, nope: int, v_head: int, eps: float, jnp: Any, lax: Any
) -> Tuple[Any, Any]:
    kp = base_norms.rms_norm(lat[:, :lora], ln_w, eps, jnp=jnp, lax=lax)
    up = lax.dot_general(kp, kv_b.astype(kp.dtype), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(
        kp.dtype
    ).reshape(int(lat.shape[0]), heads_l, nope + v_head)
    k_rope = jnp.broadcast_to(lat[:, lora:][:, None, :], (int(lat.shape[0]), heads_l, int(lat.shape[1]) - lora))
    return jnp.concatenate([up[..., :nope], k_rope], axis=-1), up[..., nope:]


def _safe_softmax_exp(sc: Any, jnp: Any) -> Tuple[Any, Any, Any, Any]:
    f32 = jnp.float32
    m = jnp.max(sc, axis=-1)
    ms = jnp.where(jnp.isinf(m), f32(0.0), m)
    pr = jnp.exp(sc - ms[..., None])
    den = jnp.sum(pr, axis=-1)
    return pr, ms, jnp.where(den > f32(0.0), den, f32(1.0)), den


def mla_cp_paged_op(
    x: Any,
    mla_w: Tuple[Any, ...],
    pool_lat: Any,
    cp_mla_meta: Tuple[Any, ...],
    *,
    q_proj_fn: Any,
    tp_ar_fn: Any,
    fp8_lin_f32_fn: Any,
    cp_axis: str,
    cp_size: int,
    tp_size: int,
    heads_tp: int,
    nope: int,
    rope: int,
    v_head: int,
    lora: int,
    scale: float,
    eps: float,
    pool_sharded: bool,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    q_pos_l, q_seq_l, q_val_l, pref_pages, pref_lens, w_rows_all, w_val_all, n_valid_seqs = cp_mla_meta
    f32, i32, dt, t_loc = jnp.float32, jnp.int32, x.dtype, int(x.shape[0])
    q_l, lat_l, kv_b, ln_w, o_proj, op_s = q_proj_fn(x, mla_w, heads_tp, nope, rope, jnp, lax)
    p_r, pt = int(pool_lat.shape[0]), int(pool_lat.shape[1])
    max_pp = int(pref_pages.shape[1])
    cp_idx = lax.axis_index(cp_axis) if cp_size > 1 else i32(0)
    if cp_size > 1:
        lat_all = lax.all_gather(lat_l, cp_axis, axis=0, tiled=True)
        ma = lax.all_gather(jnp.stack([q_pos_l.astype(i32), q_seq_l.astype(i32), q_val_l.astype(i32)], axis=1), cp_axis, axis=0, tiled=True)
        pos_all, seq_all, val_all = ma[:, 0], ma[:, 1], ma[:, 2].astype(jnp.bool_)
    else:
        lat_all, pos_all, seq_all, val_all = lat_l, q_pos_l, q_seq_l, q_val_l
    t_all = int(lat_all.shape[0])

    # Write-first: commit current-chunk latents into fixed paged pool before attending.
    cap = p_r * pt
    fp = pool_lat.reshape(cap, lora + rope)
    if pool_sharded and cp_size > 1:
        keep = w_val_all & ((w_rows_all // cap) == cp_idx)
        fp = lax.cond(
            jnp.any(keep),
            lambda p: p.at[jnp.where(keep, w_rows_all % cap, i32(cap))].set(lat_all.astype(pool_lat.dtype), mode="drop"),
            lambda p: p,
            fp,
        )
    else:
        fp = fp.at[jnp.where(w_val_all, w_rows_all, i32(cap))].set(lat_all.astype(pool_lat.dtype), mode="drop")
    pool_out = fp.reshape(pool_lat.shape)

    use_ulysses = cp_size > 1 and heads_tp % cp_size == 0
    on_tpu = require_worker_jax().default_backend() == "tpu"
    d_qk = nope + rope
    if use_ulysses:
        hl_u = heads_tp // cp_size
        qu = spmd_mesh.ulysses_seq_to_head(q_l.reshape(t_loc, cp_size, hl_u * d_qk), cp_axis, 0, 1).reshape(t_all, hl_u, d_qk)
        kv_b_u = lax.dynamic_slice(kv_b.reshape(cp_size, hl_u * (nope + v_head), lora), (cp_idx, 0, 0), (1, hl_u * (nope + v_head), lora)).reshape(hl_u * (nope + v_head), lora)
        q_pos_u, q_seq_u, q_val_u = pos_all, seq_all, val_all
    else:
        hl_u, qu, kv_b_u = heads_tp, q_l, kv_b
        q_pos_u, q_seq_u, q_val_u = q_pos_l, q_seq_l, q_val_l
    t_q_u = int(qu.shape[0])
    q_hf = qu.swapaxes(0, 1)
    d_fa = ((max(d_qk, v_head) + 127) // 128) * 128

    def _splash_lse(kc: Any, vc: Any, kpos: Any, kseq: Any, kval: Any) -> Tuple[Any, Any]:
        t_k = int(kc.shape[0])
        bq = 512 if t_q_u % 512 == 0 else (256 if t_q_u % 256 == 0 else 128)
        bk = 512 if t_k % 512 == 0 else (256 if t_k % 256 == 0 else 128)
        pad_q = jnp.pad(q_hf.astype(dt)[:, None, :, :], ((0, 0), (0, 0), (0, 0), (0, d_fa - d_qk)))
        pad_k = jnp.pad(kc.astype(dt).swapaxes(0, 1), ((0, 0), (0, 0), (0, d_fa - d_qk)))
        pad_v = jnp.pad(vc.astype(dt).swapaxes(0, 1), ((0, 0), (0, 0), (0, d_fa - v_head)))
        oo, ol = gqa_rpa.splash_gqa_causal_pallas(
            jnp, lax, pad_q, pad_k, pad_v, q_pos_u, q_seq_u, q_val_u, kpos, kseq, kval,
            sm_scale=float(scale), bq=bq, bk=bk, return_lse=True,
        )
        return oo[:, 0, :, :v_head], jnp.where(ol[:, 0, :] <= f32(-1e29), -jnp.inf, ol[:, 0, :])

    def _mc_chunk(cur: Tuple[Any, Any], lc: Any, kpos: Any, kseq: Any, kval: Any, causal: bool) -> Tuple[Any, Any]:
        kc, vc = _project_kv_heads(lc, kv_b_u, ln_w, hl_u, lora, nope, v_head, eps, jnp, lax)
        if on_tpu and t_q_u >= 128 and t_q_u % 128 == 0 and int(lc.shape[0]) >= 128 and int(lc.shape[0]) % 128 == 0:
            no, nl = _splash_lse(kc, vc, kpos, kseq, kval)
            return spmd_mesh.merge_attn_states_jax(cur[0], cur[1], no, nl)
        mk = q_val_u[:, None] & kval[None, :] & (q_seq_u[:, None] == kseq[None, :])
        if causal:
            mk = mk & (kpos[None, :] <= q_pos_u[:, None])
        scores = lax.dot_general(q_hf, kc.swapaxes(0, 1).astype(dt), (((2,), (2,)), ((0,), (0,))), preferred_element_type=f32) * f32(scale)
        pr, ms, sd, den = _safe_softmax_exp(jnp.where(mk[None, :, :], scores, f32(-jnp.inf)), jnp)
        wv = lax.dot_general(pr.astype(dt), vc.swapaxes(0, 1).astype(dt), (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32) / sd[..., None]
        return spmd_mesh.merge_attn_states_jax(cur[0], cur[1], wv, jnp.where(den == f32(0.0), -jnp.inf, ms + jnp.log(sd)))

    acc = jnp.zeros((hl_u, t_q_u, v_head), f32)
    lse = jnp.full((hl_u, t_q_u), -jnp.inf, f32)
    if on_tpu and t_q_u >= 128 and t_q_u % 128 == 0 and t_all >= 128 and t_all % 128 == 0:
        acc, lse = _mc_chunk((acc, lse), lat_all, pos_all, seq_all, val_all, True)
    else:
        blk = 512 if (t_all >= 512 and t_all % 512 == 0) else t_all
        if blk < t_all:
            def _scan_blk(car: Tuple[Any, Any], xs: Tuple[Any, Any, Any, Any]) -> Tuple[Tuple[Any, Any], None]:
                mk = q_val_u[:, None] & xs[3][None, :] & (q_seq_u[:, None] == xs[2][None, :]) & (xs[1][None, :] <= q_pos_u[:, None])
                return lax.cond(jnp.any(mk), lambda c: _mc_chunk(c, xs[0], xs[1], xs[2], xs[3], True), lambda c: c, car), None

            (acc, lse), _ = lax.scan(
                _scan_blk,
                (acc, lse),
                (lat_all.reshape(t_all // blk, blk, lora + rope), pos_all.reshape(t_all // blk, blk), seq_all.reshape(t_all // blk, blk), val_all.reshape(t_all // blk, blk)),
            )
        else:
            acc, lse = _mc_chunk((acc, lse), lat_all, pos_all, seq_all, val_all, True)

    # Branchless K_PG-tiled prefix loop over fixed (S_max, P_max); executes 0 tiles when pref_lens[bi] == 0.
    k_pg = 4 if (max_pp % 4 == 0) else (2 if (max_pp % 2 == 0) else 1)
    tile_toks = k_pg * pt
    t_off = jnp.arange(tile_toks, dtype=i32)

    def _seq_loop(bi: Any, al_seq: Tuple[Any, Any]) -> Tuple[Any, Any]:
        p_len_i = pref_lens[bi]
        n_tiles = (p_len_i + i32(tile_toks - 1)) // i32(tile_toks)
        k_seq_t = jnp.full((tile_toks,), bi, i32)

        def _tile_loop(ti: Any, al_t: Tuple[Any, Any]) -> Tuple[Any, Any]:
            pg_sl = lax.dynamic_slice(pref_pages, (bi, ti * i32(k_pg)), (1, k_pg))[0]
            if pool_sharded and cp_size > 1:
                loc_t = pool_out[pg_sl % p_r]
                t_lat = lax.psum(jnp.where(((pg_sl // p_r) == cp_idx)[:, None, None], loc_t, jnp.zeros_like(loc_t)), cp_axis).reshape(tile_toks, lora + rope)
            else:
                t_lat = pool_out[jnp.clip(pg_sl, 0, p_r - 1)].reshape(tile_toks, lora + rope)
            k_pos_t = ti * i32(tile_toks) + t_off
            return _mc_chunk(al_t, t_lat, k_pos_t, k_seq_t, k_pos_t < p_len_i, False)

        return lax.fori_loop(0, n_tiles, _tile_loop, al_seq)

    acc, lse = lax.fori_loop(0, n_valid_seqs, _seq_loop, (acc, lse))
    if use_ulysses:
        o_flat = spmd_mesh.ulysses_head_to_seq(acc.swapaxes(0, 1).reshape(t_all, 1, hl_u * v_head), cp_axis, 0, 1).reshape(t_loc, heads_tp * v_head).astype(dt)
    else:
        o_flat = acc.swapaxes(0, 1).reshape(t_loc, heads_tp * v_head).astype(dt)
    return tp_ar_fn(fp8_lin_f32_fn(o_flat, o_proj, op_s, jnp, lax), tp_size, dt), pool_out


def plan_prefill_chunks(
    cu_q: Sequence[int], seq_lens: Sequence[int], q_chunk: int, s_max: int
) -> Tuple[Tuple[Tuple[int, int, int, int, bool], ...], ...]:
    n_seq = max(1, len(cu_q) - 1)
    done = [0] * n_seq
    s_len = [int(cu_q[s + 1]) - int(cu_q[s]) for s in range(n_seq)]
    chunks = []
    while True:
        items = []
        tok_cnt = 0
        for s in range(n_seq):
            rem = s_len[s] - done[s]
            if rem <= 0:
                continue
            avail = q_chunk - tok_cnt
            if avail <= 0 or len(items) >= s_max:
                break
            take = min(rem, avail)
            lo = int(cu_q[s]) + done[s]
            kv_off = int(seq_lens[s]) + done[s]
            done[s] += take
            tok_cnt += take
            items.append((s, lo, take, kv_off, done[s] == s_len[s]))
            if tok_cnt >= q_chunk or len(items) >= s_max:
                break
        if not items:
            break
        chunks.append(tuple(items))
    return tuple(chunks)


def run_chunked_prefill_forward(
    *,
    jax: Any,
    mesh: Any,
    hidden_size: int,
    q_chunk: int,
    s_max: int,
    token_ids: Sequence[int],
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    kda_slots: Sequence[Optional[int]],
    capture_aux: bool,
    last_only: bool,
    step_fn: Any,
) -> Tuple[Any, Optional[Any], async_chain.ForwardMeta]:
    import numpy as np

    n_seq = max(1, len(cu_q) - 1)
    chunks = plan_prefill_chunks(cu_q, seq_lens, int(q_chunk), int(s_max))
    seq_h = [[] for _ in range(n_seq)]
    seq_a = [[] for _ in range(n_seq)]
    last_h: Any = [None] * n_seq
    last_a: Any = [None] * n_seq
    is_jax = False
    for items in chunks:
        c_toks, c_slens, c_cu, c_bts, c_slots, c_lt = [], [], [0], [], [], []
        for s_idx, lo, take, kv_off, _ in items:
            c_toks.extend(token_ids[lo : lo + take])
            c_slens.append(kv_off)
            c_cu.append(len(c_toks))
            c_bts.append(block_tables[s_idx])
            c_slots.append(kda_slots[s_idx])
            c_lt.append(len(c_toks) - 1)
        hc, ac, _ = step_fn(c_toks, c_slens, c_cu, c_bts, c_slots, c_lt if last_only else None)
        if type(hc).__module__.startswith(("jax", "jaxlib")):
            is_jax = True
            hh, ah = hc, ac
        else:
            hh = np.asarray(hc)
            ah = np.asarray(ac) if ac is not None else None
        for j, (s_idx, _lo, _take, _kvo, is_fin) in enumerate(items):
            if last_only:
                if is_fin:
                    last_h[s_idx] = (hh, (j, j + 1))
                    if ah is not None:
                        last_a[s_idx] = (ah, (j, j + 1))
            else:
                seq_h[s_idx].append((hh, (c_cu[j], c_cu[j + 1])))
                if ah is not None:
                    seq_a[s_idx].append((ah, (c_cu[j], c_cu[j + 1])))
    h_parts = [x for x in last_h if x is not None] if last_only else [it for p in seq_h if p for it in p]
    a_parts = ([x for x in last_a if x is not None] if last_only else [it for p in seq_a if p for it in p]) if capture_aux else []
    out_rows = sum(hi - lo for _, (lo, hi) in h_parts)
    if is_jax:
        h_fut = async_chain.ChunkedTensorFuture(h_parts, hidden_size=int(hidden_size))
        a_fut = async_chain.ChunkedTensorFuture(a_parts, hidden_size=int(hidden_size)) if (capture_aux and a_parts) else None
        return h_fut, a_fut, async_chain.make_forward_meta(total_tokens=out_rows, bucket_rows=out_rows, hidden_size=int(hidden_size), mode="prefill")
    h_cat = np.concatenate([np.asarray(arr)[lo:hi] for arr, (lo, hi) in h_parts], axis=0)
    a_cat = np.concatenate([np.asarray(arr)[lo:hi] for arr, (lo, hi) in a_parts], axis=0) if (capture_aux and a_parts) else None
    rep_sp = spmd_mesh.make_sharding(mesh, ())
    h_dev = jax.device_put(h_cat, rep_sp)
    a_dev = jax.device_put(a_cat, rep_sp) if a_cat is not None else None
    return h_dev, a_dev, async_chain.make_forward_meta(total_tokens=out_rows, bucket_rows=out_rows, hidden_size=int(hidden_size), mode="prefill")


def prepare_step_inputs(
    *,
    engine: Any,
    phase: str,
    token_ids: Sequence[int],
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    kda_slots: Sequence[Optional[int]],
    pools: Any,
    token_resolver: Any,
    stage_dp_decode_fn: Any,
    last_tok_idx: Optional[Sequence[int]] = None,
) -> KimiStepPrepared:
    import numpy as np

    jax = require_worker_jax()
    pplan, cg = engine.parallel_plan, engine.cuda_graph_config
    mesh = engine.mesh_for_phase(phase)
    par_sz = pplan.phase_dims(phase)[0]
    ns = int(pools.binding.kda_state.num_slots)
    nb = int(pools.binding.mla_latent.num_blocks)
    pt = int(pools.binding.mla_latent.page_tokens)
    bounds = engine.prefill_bounds(pools)
    s_max, p_max = int(bounds.s_max), int(bounds.p_max)

    def _pad(a: Any, sh: Tuple[int, ...]) -> Any:
        if tuple(int(d) for d in a.shape) == sh:
            return a
        o = np.zeros(sh, dtype=a.dtype)
        o[tuple(slice(0, int(d)) for d in a.shape)] = a
        return o

    def _tok(arr: Any, sp: Any) -> Any:
        td = jax.device_put(arr, sp)
        if token_resolver is not None and any(int(t) < 0 for t in token_ids):
            return token_resolver(td)
        return td

    rep_sp = spmd_mesh.make_sharding(mesh, ())
    if phase == "decode":
        b_b = choose_bucket(max(len(seq_lens), par_sz), cg.decode_buckets, align=par_sz)
        psh = (pplan.kv_layout == "page_sharded") and pplan.mode_cfg.uses_dp
        st = stage_dp_decode_fn(
            token_ids, seq_lens, block_tables, kda_slots, dp_size=par_sz, b_bucket=b_b, num_slots=ns, num_blocks=nb, page_tokens=pt, pool_sharded=psh
        )
        if int(st.max_pages) > p_max:
            raise ValueError(f"decode prefix pages {st.max_pages} exceeds pinned p_max={p_max}")
        ug = bool(psh and par_sz > 1)
        pg_pad = _pad(st.pages_global if ug else st.pages_local, (int(st.pages_local.shape[0]), p_max))
        dec_m = np.column_stack([st.slot_local, st.slot_global, st.valid, st.kv_ends, st.w_row_global if ug else st.w_row_local, pg_pad]).astype(np.int32, copy=False)
        g_idx_pad = np.zeros((int(st.b_bucket),), dtype=np.int32)
        g_src = st.seq_gather_idx.astype(np.int32, copy=False).reshape(-1)
        g_idx_pad[: len(g_src)] = g_src
        return KimiStepPrepared(
            phase=phase,
            main_b=int(st.b_bucket),
            bsz_b=1,
            pp_b=p_max,
            seq_gather_idx=st.seq_gather_idx,
            tok_d=_tok(st.tok_ids, spmd_mesh.make_sharding(mesh, ("dp",) if par_sz > 1 else ())),
            kda_meta=(),
            mla_meta=jax.device_put(dec_m, spmd_mesh.make_sharding(mesh, ("dp", None) if par_sz > 1 else ())),
            actual_tokens=b_b,
            mega_ok=False,
            last_tok_idx=jax.device_put(g_idx_pad, rep_sp),
            n_valid_seqs=int(len(seq_lens)),
        )
    t_b = bounds.spec.pick_bucket(len(token_ids), align=max(1, par_sz))
    mega_ok = bool(engine.use_pallas and gdn_kda.segments_fit_mega_tile(cu_q, t_b, 64))
    st_p = stage_cp_prefill_host(
        token_ids, seq_lens, cu_q, block_tables, kda_slots,
        num_slots=ns, t_bucket=t_b, page_tokens=pt, num_blocks=nb,
        conv_kernel=pplan.conv_kernel, bsz_bucket=s_max, s_max=s_max, p_max=p_max, mega_ok=mega_ok,
    )
    rt = np.column_stack([st_p.tok_seq_idx, st_p.tok_first, st_p.tok_last, st_p.valid, st_p.w_rows, st_p.w_valid, st_p.win_idx]).astype(np.int32, copy=False)
    nseq_col = np.full((s_max,), int(st_p.n_valid_seqs), dtype=np.int32)
    mega_col = np.full((s_max,), 1 if mega_ok else 0, dtype=np.int32)
    rb = np.column_stack(
        [
            _pad(st_p.seq_slots, (s_max,)),
            _pad(st_p.write_mask, (s_max,)),
            _pad(st_p.pref_lens, (s_max,)),
            _pad(st_p.final_idx, (s_max, int(st_p.final_idx.shape[1]))),
            _pad(st_p.pref_pages, (s_max, p_max)),
            nseq_col,
            mega_col,
        ]
    ).astype(np.int32, copy=False)
    q_m = np.column_stack([st_p.q_pos, st_p.q_seq_id, st_p.valid]).astype(np.int32, copy=False)
    lt_arr = np.full((s_max,), -1, dtype=np.int32)
    if last_tok_idx is not None:
        src_lt = np.asarray(list(last_tok_idx), dtype=np.int32).reshape(-1)[:s_max]
        lt_arr[: len(src_lt)] = src_lt
    elif st_p.last_tok_idx is not None:
        lt_arr[: min(s_max, len(st_p.last_tok_idx))] = np.asarray(st_p.last_tok_idx, dtype=np.int32)[:s_max]
    return KimiStepPrepared(
        phase=phase,
        main_b=t_b,
        bsz_b=s_max,
        pp_b=p_max,
        seq_gather_idx=np.arange(st_p.total_actual, dtype=np.int32),
        tok_d=_tok(st_p.tok_ids, spmd_mesh.make_sharding(mesh, ("cp",) if par_sz > 1 else ())),
        kda_meta=(jax.device_put(rt, rep_sp), jax.device_put(rb, rep_sp)),
        mla_meta=jax.device_put(q_m, spmd_mesh.make_sharding(mesh, ("cp", None) if par_sz > 1 else ())),
        actual_tokens=int(st_p.total_actual),
        mega_ok=mega_ok,
        last_tok_idx=jax.device_put(lt_arr, rep_sp),
        n_valid_seqs=int(st_p.n_valid_seqs),
    )
