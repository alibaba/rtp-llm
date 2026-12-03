# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S speculative verify snapshot, rollback, and q=1 replay."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms, ple as ple_mod
from rtp_llm.tpu.worker.runtime import spmd_mesh

from .batch_types import SegmentBatch, _linear, _np
from .config import Qwen38FlashNextConfig
from .rs_layout import _PAGE_KINDS, _RsLayout, _build_direct_layout, _empty_meta, _pack_meta


@dataclass(frozen=True)
class _SlotVerifyRec:
    pre_kv: int
    pre_q: int
    token_ids: Tuple[int, ...]
    pre_history: Tuple[int, ...]
    translated_table: Tuple[int, ...]
    pre_open_blk_pos0: Tuple[int, int, int] = (0, 0, 0)
    pre_mrope_delta: int = 0
    pre_has_mrope_delta: bool = False
    rope_positions: Optional[Tuple[Tuple[int, ...], ...]] = None


def _set_row_mh(arr: Any, idx: int, val: Any, *, jax_mod: Any = None) -> Any:
    np = _np()
    if type(arr) is np.ndarray:
        arr[int(idx)] = val
        return arr
    v = spmd_mesh.put_replicated_for_array(jax_mod, arr, np.asarray(val))
    return arr.at[int(idx)].set(v if v.dtype == arr.dtype else v.astype(arr.dtype))


class RsVerifyRollback:
    """Snapshot and rollback Regime-S recurrent/mRoPE/PLE states across rejected verify tokens."""

    def __init__(self) -> None:
        self._snap: Any = None
        self._copy_cache: Dict[Any, Any] = {}
        self._sel_cache: Dict[Any, Any] = {}

    def pending_slots(self) -> Tuple[int, ...]:
        return () if self._snap is None else tuple(self._snap[3])

    def drop_slots(self, slots: Sequence[int]) -> None:
        if self._snap is None or not slots:
            return
        per = self._snap[3]
        for sl in slots:
            per.pop(int(sl), None)
        if not per:
            self._snap = None

    def snapshot(
        self, rs: Any, batch: Any, slots: Sequence[int], layout: _RsLayout, bucket: int, q: int, pps: int,
    ) -> None:
        hist, stacked, xp, st = rs._ple_history, rs._stacked, rs._xp, rs._store
        assert stacked is not None
        b_rope, per = batch.rope_positions, {}
        for s, sl in enumerate(slots):
            sli, lo, hi = int(sl), int(batch.cu_q[s]), int(batch.cu_q[s + 1])
            rp_sl = tuple(tuple(int(v) for v in row[lo:hi]) for row in b_rope) if b_rope is not None else None
            in_st = 0 <= sli < st.state_slots
            per[sli] = _SlotVerifyRec(
                int(batch.seq_lens[s]), int(q), tuple(int(t) for t in batch.token_ids[lo:hi]),
                tuple(hist[sli] if sli in hist else ()) if hist is not None else (), tuple(int(p) for p in batch.block_tables[s]),
                tuple(int(v) for v in st.open_blk_pos0[sli].tolist()) if in_st else (0, 0, 0),
                int(st.mrope_delta[sli]) if in_st else 0, bool(st.has_mrope_delta[sli]) if in_st else False, rp_sl,
            )
        np_keys = tuple(k for k in rs._order if k[0] not in _PAGE_KINDS)
        if np_keys:
            np_arrs = tuple(stacked[k] for k in np_keys)
            sig = (np_keys, tuple((tuple(a.shape), str(a.dtype)) for a in np_arrs), id(rs._shard_b))
            cfn = self._copy_cache[sig] if sig in self._copy_cache else None
            if cfn is None:
                cfn = self._copy_cache[sig] = rs._jax.jit(
                    lambda *xs: tuple(xp.array(a, copy=True) for a in xs),
                    out_shardings=(rs._shard_b,) * len(np_keys),
                )
            snaps = dict(zip(np_keys, cfn(*np_arrs)))
        else:
            snaps = {}
        self._snap = (layout, int(bucket), int(pps), per, snaps, None)

    def attach_post_tok0(self, post_tok0: Optional[Dict[Tuple[str, int], Any]]) -> None:
        if self._snap is not None and post_tok0 is not None:
            lay, bk, pps, per, snaps, _ = self._snap
            self._snap = (lay, bk, pps, per, snaps, post_tok0)

    def _replay_q1(
        self, rs: Any, layout: _RsLayout, bucket: int, pps: int,
        rejected: Dict[int, Tuple[_SlotVerifyRec, int]], tbl_ov: Optional[Dict[int, Tuple[int, ...]]] = None,
    ) -> None:
        if (max_d := max((d for _, d in rejected.values()), default=0)) <= 0:
            return
        np = _np()
        rs.ensure_weights_placed()
        on_dev, hist, st = rs._ple_on_device, rs._ple_history, rs._store
        keep, n, b_loc = max(0, int(rs._cfg.ngram_size) - 1), layout.n, layout.local_bucket
        pad_i, pt, c_rat = int(rs._pad_page), layout.page_tokens, int(rs._cfg.indexer_compress_ratio)
        ordered = sorted(sl for sl in rejected if sl in layout.slot_map)
        ple_lyrs = tuple(sorted(int(l) for l in rs._cfg.ple_layers))
        dt = np.int32 if on_dev else np.float32
        for sk in range(max_d):
            by_r = [
                [(sl, layout.slot_map[sl][1], rejected[sl][0]) for sl in ordered if layout.slot_map[sl][0] == r and sk < rejected[sl][1]]
                for r in range(n)
            ]
            ents = [(r * b_loc + lane, int(rec.token_ids[sk]), int(sl)) for r, rr in enumerate(by_r) for lane, (sl, _, rec) in enumerate(rr)]
            if not ple_lyrs:
                ple_st = np.zeros((n, 1), dt)
            else:
                ple_rows = []
                for lyr in ple_lyrs:
                    vals = (ple_mod.batch_ple_hash_ids if on_dev else ple_mod.batch_ple_lookup)(
                        rs._layers[lyr].ple_lookup, [e[1] for e in ents], list(range(len(ents) + 1)), [1] * len(ents),
                        [e[2] for e in ents], lambda sl, fresh=False: rs._ple_prefix(sl, fresh=False),
                    )
                    mat = np.full((bucket, int(vals.shape[1])), -1, np.int32) if on_dev else np.zeros((bucket, int(vals.shape[1])), np.float32)
                    for pos_i, (ri, _, _) in enumerate(ents):
                        mat[ri] = vals[pos_i]
                    ple_rows.append(mat.reshape(n, b_loc, -1))
                ple_st = np.ascontiguousarray(np.stack(ple_rows, axis=1), dt)
            metas = []
            for r, rr in enumerate(by_r):
                if not rr:
                    metas.append(_empty_meta(b_loc, 1, pps, layout.local_scratch))
                    continue
                rope_cols, open_cols = np.zeros((3, b_loc, 1), np.int32), np.zeros((3, b_loc), np.int32)
                for lane, (sl, _, rec) in enumerate(rr):
                    if rec.rope_positions is not None:
                        rp_1 = np.asarray([row[sk] for row in rec.rope_positions], dtype=np.int32)
                    elif 0 <= sl < st.state_slots and bool(st.has_mrope_delta[sl]):
                        rp_1 = np.full((3,), int(rec.pre_kv + sk + int(st.mrope_delta[sl])), dtype=np.int32)
                    else:
                        rp_1 = np.full((3,), int(rec.pre_kv + sk), dtype=np.int32)
                    rope_cols[:, lane, 0] = rp_1
                    open_cols[:, lane] = st.open_blk_pos0[sl] if 0 <= sl < st.state_slots else 0
                    prev_k, now_k = int(rec.pre_kv + sk), int(rec.pre_kv + sk + 1)
                    if 0 <= sl < st.state_slots:
                        if (now_k % c_rat) != 0 and ((now_k // c_rat) * c_rat) >= prev_k:
                            st.open_blk_pos0[sl] = rp_1
                        if rec.rope_positions is not None and ((dk := int(np.max(rp_1)) + 1 - now_k) != 0 or bool(st.has_mrope_delta[sl])):
                            st.mrope_delta[sl], st.has_mrope_delta[sl] = np.int32(dk), True
                metas.append(_pack_meta(
                    b_loc, 1, pps,
                    [rec.token_ids[sk] for _, _, rec in rr],
                    [rec.pre_kv + sk for _, _, rec in rr],
                    [rec.pre_kv + sk for _, _, rec in rr],
                    [
                        layout.translate_row(
                            r, tbl_ov[sl] if (tbl_ov and sl in tbl_ov) else rec.translated_table, pps, pad_i,
                            active_pages=(None if pt is None else max(1, -(-(rec.pre_kv + sk + 1) // pt))),
                        )
                        for sl, _, rec in rr
                    ],
                    [j for _, j, _ in rr], len(rr), layout.local_scratch,
                    rope_positions=rope_cols.reshape(3, b_loc), open_blk_pos0=open_cols,
                ))
            rs._run_whole(bucket, 1, pps, np.stack(metas, 0), ple_st, capture_aux=False)
            if hist is not None and keep > 0:
                for rr in by_r:
                    for sl, _, rec in rr:
                        h = hist.setdefault(sl, [])
                        h.append(int(rec.token_ids[sk]))
                        del h[:-keep]

    def before_step(self, rs: Any, batch: Any, slots: Sequence[int], *, enumerating: bool) -> None:
        if self._snap is None:
            return
        np = _np()
        s_lay, s_bk, s_pps, per_slot, snaps, post_tok0 = self._snap
        if not enumerating and not ({int(s) for s in slots} & set(per_slot)):
            return
        rejected = {
            int(sl): (rec, int(batch.seq_lens[s]) - rec.pre_kv)
            for s, sl in enumerate(slots)
            if (rec := (per_slot[int(sl)] if int(sl) in per_slot else None)) is not None and rec.pre_kv <= int(batch.seq_lens[s]) < rec.pre_kv + rec.pre_q
        }
        self._snap = None
        if not rejected:
            return
        for sl, (rec, _) in rejected.items():
            if 0 <= int(sl) < rs._store.state_slots:
                rs._store.open_blk_pos0[int(sl)] = np.asarray(rec.pre_open_blk_pos0, dtype=np.int32)
                rs._store.mrope_delta[int(sl)] = np.int32(rec.pre_mrope_delta)
                rs._store.has_mrope_delta[int(sl)] = bool(rec.pre_has_mrope_delta)
        if (hist := rs._ple_history) is not None:
            for sl, (rec, _) in rejected.items():
                hist[sl] = list(rec.pre_history)
        lay = rs._layout
        same_lay = (
            lay is not None and rs._stacked is not None and (
                s_lay is lay or (
                    (s_lay.n, s_lay.bucket, s_lay.local_slots, s_lay.p0, s_lay.tail_pages, s_lay.rank_pages, s_lay.prefix_pages)
                    == (lay.n, lay.bucket, lay.local_slots, lay.p0, lay.tail_pages, lay.rank_pages, lay.prefix_pages)
                    and all((lay.slot_map[sl] if sl in lay.slot_map else None) == (s_lay.slot_map[sl] if sl in s_lay.slot_map else None) for sl in rejected)
                )
            )
        )
        if same_lay:
            xp = rs._xp
            tok0_ok = post_tok0 is not None and all(k in post_tok0 for k in snaps)
            tok0_slots = {sl: rd for sl, rd in rejected.items() if rd[1] == 1} if tok0_ok else {}
            replay_slots = {sl: rd for sl, rd in rejected.items() if sl not in tok0_slots}
            if snaps:
                s_keys = tuple(snaps.keys())
                s_arrs = tuple(snaps[k] for k in s_keys)
                c_arrs = tuple(rs._stacked[k] for k in s_keys)
                m_pre = np.zeros((s_lay.n, s_lay.local_slots), bool)
                for sl in replay_slots:
                    m_pre[s_lay.slot_map[sl]] = True
                m_pre_dev = spmd_mesh.put_host_array_to_global_sharding(rs._jax, m_pre, m_pre.shape, rs._shard_b)
                ndims = tuple(a.ndim for a in c_arrs)
                if tok0_slots:
                    assert post_tok0 is not None
                    t0_arrs = tuple(post_tok0[k] for k in s_keys)
                    m_t0 = np.zeros((s_lay.n, s_lay.local_slots), bool)
                    for sl in tok0_slots:
                        m_t0[s_lay.slot_map[sl]] = True
                    m_t0_dev = spmd_mesh.put_host_array_to_global_sharding(rs._jax, m_t0, m_t0.shape, rs._shard_b)
                    sig = ("t0", s_keys, tuple((tuple(a.shape), str(a.dtype)) for a in c_arrs), id(rs._shard_b))
                    fn = self._sel_cache[sig] if sig in self._sel_cache else None
                    if fn is None:
                        def _sel_tree_t0(mp, mt, sa_t, t0_t, ca_t, _nd=ndims):
                            m0, m1 = mp.shape[0], mp.shape[1]
                            return tuple(
                                xp.where(mt.reshape((m0, m1) + (1,) * (nd - 2)), t0a, xp.where(mp.reshape((m0, m1) + (1,) * (nd - 2)), sa, ca))
                                for sa, t0a, ca, nd in zip(sa_t, t0_t, ca_t, _nd)
                            )
                        fn = self._sel_cache[sig] = rs._jax.jit(_sel_tree_t0, out_shardings=(rs._shard_b,) * len(s_keys))
                    out_arrs = fn(m_pre_dev, m_t0_dev, s_arrs, t0_arrs, c_arrs)
                else:
                    sig = ("pre", s_keys, tuple((tuple(a.shape), str(a.dtype)) for a in c_arrs), id(rs._shard_b))
                    fn = self._sel_cache[sig] if sig in self._sel_cache else None
                    if fn is None:
                        def _sel_tree_pre(mp, sa_t, ca_t, _nd=ndims):
                            m0, m1 = mp.shape[0], mp.shape[1]
                            return tuple(
                                xp.where(mp.reshape((m0, m1) + (1,) * (nd - 2)), sa, ca)
                                for sa, ca, nd in zip(sa_t, ca_t, _nd)
                            )
                        fn = self._sel_cache[sig] = rs._jax.jit(_sel_tree_pre, out_shardings=(rs._shard_b,) * len(s_keys))
                    out_arrs = fn(m_pre_dev, s_arrs, c_arrs)
                for k, oa in zip(s_keys, out_arrs):
                    rs._stacked[k] = oa
            if tok0_slots:
                st, c_rat = rs._store, int(rs._cfg.indexer_compress_ratio)
                keep = max(0, int(rs._cfg.ngram_size) - 1)
                for sl, (rec, _) in tok0_slots.items():
                    if 0 <= sl < st.state_slots:
                        if rec.rope_positions is not None:
                            rp_1 = np.asarray([row[0] for row in rec.rope_positions], dtype=np.int32)
                        elif bool(st.has_mrope_delta[sl]):
                            rp_1 = np.full((3,), int(rec.pre_kv + int(st.mrope_delta[sl])), dtype=np.int32)
                        else:
                            rp_1 = np.full((3,), int(rec.pre_kv), dtype=np.int32)
                        prev_k, now_k = int(rec.pre_kv), int(rec.pre_kv + 1)
                        if (now_k % c_rat) != 0 and ((now_k // c_rat) * c_rat) >= prev_k:
                            st.open_blk_pos0[sl] = rp_1
                        if rec.rope_positions is not None and ((dk := int(np.max(rp_1)) + 1 - now_k) != 0 or bool(st.has_mrope_delta[sl])):
                            st.mrope_delta[sl], st.has_mrope_delta[sl] = np.int32(dk), True
                    if hist is not None and keep > 0:
                        h = hist.setdefault(sl, [])
                        h.append(int(rec.token_ids[0]))
                        del h[:-keep]
            if replay_slots:
                self._replay_q1(rs, s_lay, s_bk, s_pps, replay_slots)
            return
        rs.disengage()
        for (knd, lyr), s_a in snaps.items():
            arr_h, tbl = spmd_mesh.to_host_np(rs._jax, s_a), rs._store._by_kind[knd]
            for sl in rejected:
                r0, j0 = s_lay.slot_map[sl]
                tbl[lyr] = _set_row_mh(tbl[lyr], sl, arr_h[r0, j0], jax_mod=rs._jax)
        if max((d for _, d in rejected.values()), default=0) > 0:
            t_ov = {int(slots[s]): tuple(int(p) for p in batch.block_tables[s]) for s in range(len(slots)) if int(slots[s]) in rejected}
            ord_s, n, pt, pad_i = sorted(rejected), rs._n, int(rs._page_tokens), int(rs._pad_page)
            seq_ps = [
                [int(p) for p in tb[: min(len(tb), s_pps, max(1, -(-(rejected[sl][0].pre_kv + rejected[sl][1]) // pt)))] if int(p) != pad_i]
                for sl in ord_s
                for tb in (t_ov[sl] if sl in t_ov else rejected[sl][0].translated_table,)
            ]
            rlay = _build_direct_layout(n, max(s_bk, max(1, -(-len(ord_s) // n)) * n), rs._kv_num_blocks, pt, seq_ps, ord_s)
            assert rlay is not None
            rs._engage(rlay)
            rs._live_map.update(rlay.slot_map)
            try:
                self._replay_q1(rs, rlay, rlay.bucket, s_pps, rejected, t_ov)
                rs.adopt_to_store()
            finally:
                rs._stacked = rs._layout = None
                rs._live_map.clear()


def can_capture_tok0(jax_mod: Any, stacked: Optional[Mapping[Tuple[str, int], Any]], n: int) -> bool:
    if stacked is None:
        return False
    non_page_bytes = sum(int(a.size) * int(a.dtype.itemsize) for k, a in stacked.items() if k[0] not in _PAGE_KINDS) // max(1, int(n))
    devs = list(jax_mod.devices())
    if devs and "memory_stats" in dir(devs[0]):
        st = devs[0].memory_stats()
        if type(st) is dict and int(st["bytes_limit"] if "bytes_limit" in st else 0) > 0:
            free = int(st["bytes_limit"]) - int(st["bytes_in_use"] if "bytes_in_use" in st else 0)
            return non_page_bytes * 2 < free
    return True


def build_ragged_pad_batch(
    batch: SegmentBatch, q_all: Sequence[int], q_pad: int, pt: int, c: int, pb: int, pad_page: int,
) -> Optional[SegmentBatch]:
    num_seqs = len(batch.seq_lens)
    if str(batch.mode) == "prefill" and min(int(p) for p in batch.seq_lens) == 0:
        return None
    toks: List[int] = []
    poss: List[int] = []
    rp_rows: Optional[List[List[int]]] = [[] for _ in range(len(batch.rope_positions))] if batch.rope_positions is not None else None
    mm_locs: Optional[List[int]] = [] if batch.mm_feature_locs is not None else None
    mm_per_s: List[List[int]] = [[] for _ in range(num_seqs)]
    if batch.mm_feature_locs is not None:
        s_idx = 0
        for orig_loc in batch.mm_feature_locs:
            ol = int(orig_loc)
            while s_idx + 1 < num_seqs and ol >= int(batch.cu_q[s_idx + 1]):
                s_idx += 1
            mm_per_s[s_idx].append(ol - int(batch.cu_q[s_idx]))
    for s in range(num_seqs):
        ps, qs = int(batch.seq_lens[s]), int(q_all[s])
        lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
        if qs < 1 or qs > q_pad or hi - lo != qs:
            return None
        hi_blk = max(-(-(ps + q_pad) // pt), (((ps + q_pad) // c - 1) // pb) + 1)
        row = batch.block_tables[s]
        if any(not 0 <= int(p) < pad_page for p in row) or len(row) < hi_blk:
            return None
        if list(batch.positions[lo:hi]) != list(range(ps, ps + qs)):
            return None
        toks.extend(int(t) for t in batch.token_ids[lo:hi])
        toks.extend([0] * (q_pad - qs))
        poss.extend(int(p) for p in batch.positions[lo:hi])
        poss.extend(range(ps + qs, ps + q_pad))
        if rp_rows is not None and batch.rope_positions is not None:
            for r_i, rp_row in enumerate(batch.rope_positions):
                rp_rows[r_i].extend(int(v) for v in rp_row[lo:hi])
                last_rp = int(rp_row[hi - 1])
                rp_rows[r_i].extend([last_rp] * (q_pad - qs))
        if mm_locs is not None:
            for off in mm_per_s[s]:
                mm_locs.append(s * q_pad + off)
    rp_out = tuple(tuple(r) for r in rp_rows) if rp_rows is not None else None
    tt_mask: Optional[Tuple[int, ...]] = None
    if batch.text_tokens_mask is not None:
        m_list: List[int] = []
        for s in range(num_seqs):
            qs = int(q_all[s])
            lo, hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
            m_list.extend(int(v) for v in batch.text_tokens_mask[lo:hi])
            m_list.extend([1] * (q_pad - qs))
        tt_mask = tuple(m_list)
    return SegmentBatch(
        tuple(toks), tuple(poss), tuple(int(p) for p in batch.seq_lens), (q_pad,) * num_seqs,
        tuple(q_pad * i for i in range(num_seqs + 1)), tuple(batch.block_tables), batch.mode,
        rope_positions=rp_out, mm_features=batch.mm_features,
        mm_feature_locs=(tuple(mm_locs) if mm_locs is not None else batch.mm_feature_locs),
        text_tokens_mask=tt_mask, mm_extra_input=batch.mm_extra_input,
    )


def pack_q_lens_stack(layout: _RsLayout, slots: Sequence[int], q_all: Sequence[int]) -> Any:
    np = _np()
    n, b_loc = layout.n, layout.local_bucket
    out = np.zeros((n, b_loc), np.int32)
    rcnt = [0] * n
    for s, qv in enumerate(q_all):
        r_s = layout.slot_map[int(slots[s])][0]
        lane = rcnt[r_s]
        rcnt[r_s] += 1
        out[r_s, lane] = int(qv)
    return out


def _gdn_core_step(
    jax: Any, jnp: Any, lax: Any, wg: Any, qkv_b: Any, br_b: Any, ar_b: Any,
    conv_p: Any, rec_p: Any, slots: Any, *, b: int, q_len: int, nk: int, nv: int, dk: int, dv: int, ker: int, cdim: int, v3: bool, gdn_meta: Any,
) -> Tuple[Any, Any, Any]:
    if gdn_kda.can_use_pallas_gdn_decode(q_len, conv_p, rec_p, cdim, dk, dv, jax):
        gm = gdn_meta if (gdn_meta is not None and q_len == 1) else gdn_kda.build_gdn_decode_meta(b, jnp, slots=slots)
        return gdn_kda.gdn_decode_pallas_step(qkv_b.astype(jnp.float32), br_b.astype(jnp.float32), ar_b.astype(jnp.float32), conv_p, rec_p, wg.conv1d, wg.A_log, wg.dt_bias, gm, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, jnp=jnp, v3_layout=v3)
    return gdn_kda.gdn_decode_xla_step(qkv_b, br_b, ar_b, conv_p, rec_p, wg.conv1d, wg.A_log, wg.dt_bias, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, q=q_len, slots=slots, v3_layout=v3, jnp=jnp, lax=lax)


def _gdn_step(
    jax: Any, jnp: Any, lax: Any, cfg: Qwen38FlashNextConfig, wg: Any, mixed: Any, conv_p: Any, rec_p: Any,
    slots: Any, *, b: int, q: int, f8_qz: Any, f8_o: Any, gdn_meta: Any,
    capture_tok0: bool = False, q_valid: Any = None,
) -> Any:
    nk, nv = int(cfg.linear_num_key_heads), int(cfg.linear_num_value_heads)
    dk, dv, ker = int(cfg.linear_key_head_dim), int(cfg.linear_value_head_dim), int(cfg.linear_conv_kernel_dim)
    cdim, vdim = 2 * nk * dk + nv * dv, nv * dv
    if wg.in_proj_qkvz is not None:
        if f8_qz is not None:
            fqz = _linear(lax, jnp, mixed, wg.in_proj_qkvz, f8_qz)
            qkv, zr = fqz[:, :cdim], fqz[:, cdim:]
        else:
            qkv, zr = lin_mod.merged_linear_bf16(mixed, wg.in_proj_qkvz, (cdim, vdim), lax=lax, jnp=jnp)
    else:
        qkv, zr = lin_mod.bf16_dot(mixed, wg.in_proj_qkv, lax=lax, jnp=jnp), lin_mod.bf16_dot(mixed, wg.in_proj_z, lax=lax, jnp=jnp)
    br, ar = (
        lin_mod.merged_linear_bf16(mixed, wg.in_proj_ba, (nv, nv), lax=lax, jnp=jnp) if wg.in_proj_ba is not None
        else (lin_mod.bf16_dot(mixed, wg.in_proj_b, lax=lax, jnp=jnp), lin_mod.bf16_dot(mixed, wg.in_proj_a, lax=lax, jnp=jnp))
    )
    v3 = conv_p.ndim == 3 and int(conv_p.shape[-1]) == cdim
    cn_t0, rn_t0 = conv_p, rec_p
    if q_valid is not None:
        qkv_3, br_3, ar_3, qv_32 = qkv.reshape(b, q, cdim), br.reshape(b, q, nv), ar.reshape(b, q, nv), jnp.asarray(q_valid, jnp.int32)
        cn_cur, rn_cur, core_l = conv_p, rec_p, []
        for s_t in range(q):
            sl_t = jnp.where(jnp.int32(s_t) < qv_32, slots, jnp.int32(0))
            c_s, cn_cur, rn_cur = _gdn_core_step(jax, jnp, lax, wg, qkv_3[:, s_t : s_t + 1].reshape(b, cdim), br_3[:, s_t : s_t + 1].reshape(b, nv), ar_3[:, s_t : s_t + 1].reshape(b, nv), cn_cur, rn_cur, sl_t, b=b, q_len=1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None)
            core_l.append(c_s.reshape(b, 1, nv, dv))
            if s_t == 0:
                cn_t0, rn_t0 = cn_cur, rn_cur
        core, cn, rn = (core_l[0] if q == 1 else jnp.concatenate(core_l, axis=1)), cn_cur, rn_cur
    elif capture_tok0 and q > 1:
        qkv_3, br_3, ar_3 = qkv.reshape(b, q, cdim), br.reshape(b, q, nv), ar.reshape(b, q, nv)
        core0, cn_t0, rn_t0 = _gdn_core_step(jax, jnp, lax, wg, qkv_3[:, :1].reshape(b, cdim), br_3[:, :1].reshape(b, nv), ar_3[:, :1].reshape(b, nv), conv_p, rec_p, slots, b=b, q_len=1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None)
        core_r, cn, rn = _gdn_core_step(jax, jnp, lax, wg, qkv_3[:, 1:].reshape(b * (q - 1), cdim), br_3[:, 1:].reshape(b * (q - 1), nv), ar_3[:, 1:].reshape(b * (q - 1), nv), cn_t0, rn_t0, slots, b=b, q_len=q - 1, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=None)
        core = jnp.concatenate([core0.reshape(b, 1, nv, dv), core_r.reshape(b, q - 1, nv, dv)], axis=1)
    else:
        core, cn, rn = _gdn_core_step(jax, jnp, lax, wg, qkv, br, ar, conv_p, rec_p, slots, b=b, q_len=q, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, cdim=cdim, v3=v3, gdn_meta=gdn_meta)
    gn = norms.gated_rms_norm(core.reshape(b * q, nv, dv), zr.reshape(b * q, nv, dv), wg.norm, gate_type=cfg.output_gate_type, out_dtype=jnp.float32, jnp=jnp, lax=lax)
    out = _linear(lax, jnp, gn.reshape(b * q, vdim), wg.out_proj, f8_o)
    return (out, cn, rn, cn_t0, rn_t0) if capture_tok0 else (out, cn, rn)


__all__ = [
    "RsVerifyRollback",
    "_SlotVerifyRec",
    "_gdn_core_step",
    "_gdn_step",
    "_set_row_mh",
    "build_ragged_pad_batch",
    "can_capture_tok0",
    "pack_q_lens_stack",
]
