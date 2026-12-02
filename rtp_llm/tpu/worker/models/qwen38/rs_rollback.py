# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S speculative verify snapshot, rollback, and q=1 replay."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import ple as ple_mod
from rtp_llm.tpu.worker.runtime import spmd_mesh

from .batch_types import _np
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
                tuple(hist.get(sli, ())) if hist is not None else (), tuple(int(p) for p in batch.block_tables[s]),
                tuple(int(v) for v in st.open_blk_pos0[sli].tolist()) if in_st else (0, 0, 0),
                int(st.mrope_delta[sli]) if in_st else 0, bool(st.has_mrope_delta[sli]) if in_st else False, rp_sl,
            )
        snaps: Dict[Tuple[str, int], Any] = {}
        for k in rs._order:
            if k[0] not in _PAGE_KINDS:
                arr = stacked[k]
                cfn = self._copy_cache.setdefault(
                    (tuple(arr.shape), str(arr.dtype), id(rs._shard_b)),
                    rs._jax.jit(lambda a: xp.array(a, copy=True), out_shardings=rs._shard_b),
                )
                snaps[k] = cfn(arr)
        self._snap = (layout, int(bucket), int(pps), per, snaps)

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
        s_lay, s_bk, s_pps, per_slot, snaps = self._snap
        if not enumerating and not ({int(s) for s in slots} & set(per_slot)):
            return
        rejected = {
            int(sl): (rec, int(batch.seq_lens[s]) - rec.pre_kv)
            for s, sl in enumerate(slots)
            if (rec := per_slot.get(int(sl))) is not None and rec.pre_kv <= int(batch.seq_lens[s]) < rec.pre_kv + rec.pre_q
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
                    and all(lay.slot_map.get(sl) == s_lay.slot_map.get(sl) for sl in rejected)
                )
            )
        )
        if same_lay:
            mask, xp = np.zeros((s_lay.n, s_lay.local_slots), bool), rs._xp
            for sl in rejected:
                mask[s_lay.slot_map[sl]] = True
            m_dev = spmd_mesh.put_host_array_to_global_sharding(rs._jax, mask, mask.shape, rs._shard_b)
            for k, s_a in snaps.items():
                cur = rs._stacked[k]
                fn = self._sel_cache.setdefault(
                    (tuple(cur.shape), str(cur.dtype), id(rs._shard_b)),
                    rs._jax.jit(
                        lambda m, sa, ca, _e=(1,) * (cur.ndim - 2): xp.where(m.reshape((m.shape[0], m.shape[1]) + _e), sa, ca),
                        out_shardings=rs._shard_b,
                    ),
                )
                rs._stacked[k] = fn(m_dev, s_a, cur)
            self._replay_q1(rs, s_lay, s_bk, s_pps, rejected)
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
                for tb in (t_ov.get(sl, rejected[sl][0].translated_table),)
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


__all__ = ["RsVerifyRollback", "_SlotVerifyRec", "_set_row_mh"]
