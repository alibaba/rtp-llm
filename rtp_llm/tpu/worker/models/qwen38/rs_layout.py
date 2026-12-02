# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S layout, page/slot allocation, stacked pools, and COW block copy."""
from __future__ import annotations

import bisect
import dataclasses
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.base import ple as ple_mod
from rtp_llm.tpu.worker.runtime import kv_pools, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .batch_types import SegmentBatch, _np, ple_batch_token_ids
from .config import Qwen38FlashNextConfig, SegmentExecError
from .pools_store import sync_device_pools

_RS_AXIS = "b"
_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
_MAX_TOKS = 1024 * 1024
_MAX_SCORE = 4 * 1024 * 1024 * 1024
_MODE_SPLIT = 64
_PAGE_KINDS = frozenset({"qsa_k", "qsa_v", "indexer"})


def _pps_g(kv_max: int, pt: int) -> int:
    n = max(1, -(-kv_max // pt))
    return 2 if n <= 2 else (8 if n <= 8 else (32 if n <= 32 else 64))


def copy_pool_arrays(
    arrays: Sequence[Any], sources: Sequence[int], targets: Sequence[int], *, is_np: bool = False, setter: Optional[Any] = None,
) -> List[Any]:
    if not sources or not arrays:
        return list(arrays)
    np = _np()
    s_np, d_np = np.asarray(list(sources), np.int32), np.asarray(list(targets), np.int32)
    if is_np:
        snaps = [np.array(a[s_np], copy=True) for a in arrays]
        for i, (a, sn) in enumerate(zip(arrays, snaps)):
            a[d_np] = sn
            if setter is not None:
                setter(i, a)
        return list(arrays)
    jax, _, _ = sbind.require_worker_jax()
    p_dev: Dict[Any, Tuple[Any, Any]] = {}
    snaps_d = []
    for a in arrays:
        single_dev = sbind.arr_single_device(a)
        if single_dev is not None and spmd_mesh.is_fully_addressable(a):
            dev = spmd_mesh.ensure_local_device(jax, single_dev)
            ckey: Any = ("dev", dev)
            if ckey not in p_dev:
                p_dev[ckey] = (jax.device_put(s_np, dev), jax.device_put(d_np, dev))
        else:
            sh = pd_wire.arr_sharding(a)
            ckey = ("sh", id(sh) if sh is not None else None)
            if ckey not in p_dev:
                p_dev[ckey] = (spmd_mesh.put_replicated_for_array(jax, a, s_np), spmd_mesh.put_replicated_for_array(jax, a, d_np))
        s_ix, d_ix = p_dev[ckey]
        snaps_d.append((a, d_ix, a[s_ix]))
    jax.block_until_ready([x[2] for x in snaps_d])
    upd = [a.at[d_ix].set(sn) for a, d_ix, sn in snaps_d]
    jax.block_until_ready(upd)
    if setter is not None:
        for i, v in enumerate(upd):
            setter(i, v)
    return upd


def _migrate_store_pages(cfg: Any, store: Any, sources: Sequence[int], targets: Sequence[int], is_np: bool) -> None:
    if not sources:
        return
    owners = [(tbl, int(l)) for l in cfg.full_attn_layers for tbl in (store.qsa_k, store.qsa_v, store.indexer)]
    upd = copy_pool_arrays([tbl[l] for tbl, l in owners], sources, targets, is_np=is_np)
    if not is_np:
        for (tbl, l), v in zip(owners, upd):
            tbl[l] = v


def runner_copy_blocks(runner: Any, source_blocks: List[int], target_blocks: List[int], layers: Optional[List[int]] = None) -> Dict[str, Any]:
    np = _np()
    if (cfg := runner.qwen38_config) is None:
        raise RuntimeError("Qwen38Runner.copy_blocks requires init_plan()")
    lim, full = int(runner.kv_num_blocks), sorted(int(l) for l in cfg.full_attn_layers)
    srcs, dsts = kv_pools.norm_block_indices(source_blocks, "source_blocks"), kv_pools.norm_block_indices(target_blocks, "target_blocks")
    if len(srcs) != len(dsts) or len(set(dsts)) != len(dsts) or any(not 0 <= b < lim for b in srcs + dsts):
        raise ValueError(f"invalid source_blocks/target_blocks for [0, {lim})")
    if layers is None:
        sel = full
    else:
        ls = kv_pools.norm_block_indices(layers, "layers")
        if not ls or len(set(ls)) != len(ls) or any(not 0 <= l < int(cfg.num_hidden_layers) for l in ls):
            raise ValueError(f"invalid layers {layers!r}")
        sel = [l for l in full if l in set(ls)]
    if not srcs:
        return {"copied_blocks": 0, "completed": True}
    if (rs := runner._decode_rs) is not None:
        rs.disengage()
        alloc = rs._alloc
        fwd = alloc._pages.fwd() if alloc is not None else {}
        m_src, m_dst = [fwd.get(s, s) for s in srcs], [fwd.get(t, t) for t in dsts]
    else:
        alloc, m_src, m_dst = None, list(srcs), list(dsts)
    store, pools = runner._store, runner.pools
    if store is not None:
        owners = [(tbl, l) for l in sel for tbl in (store.qsa_k, store.qsa_v, store.indexer) if l in tbl]
        arrs = [tbl[l] for tbl, l in owners]
        for (tbl, l), v in zip(owners, copy_pool_arrays(arrs, m_src, m_dst, is_np=(type(arrs[0]) is np.ndarray) if arrs else True)):
            tbl[l] = v
        if alloc is not None:
            alloc.mark_cow_blocks(srcs, dsts, m_dst)
        if pools is not None:
            sync_device_pools(pools, store)
    elif pools is not None:
        arrs = [x for l in sel for x in (*pools.kv(l), pools.indexer(l))]
        upd = copy_pool_arrays(arrs, srcs, dsts, is_np=(type(arrs[0]) is np.ndarray) if arrs else True)
        for i, l in enumerate(sel):
            pools.replace_kv(l, upd[3 * i], upd[3 * i + 1])
            pools.replace_indexer(l, upd[3 * i + 2])
    if runner._prefix_ckpt_obj is not None:
        runner._prefix_ckpt_obj.invalidate_blocks(dsts)
    return {"copied_blocks": len(srcs), "completed": True}


def _meta_layout(b: int, q: int, pps: int) -> Tuple[int, ...]:
    return (0, b * q, 2 * b * q, 2 * b * q + b, 2 * b * q + b + b * pps, 2 * b * q + 2 * b + b * pps, 2 * b * q + 3 * b + b * pps, 2 * b * q + 3 * b + b * pps + 3)


def _pack_meta(
    b: int, q: int, pps: int, ids: Sequence[int], pos: Sequence[int], kvl: Sequence[int],
    tables: Sequence[Sequence[int]], slots: Sequence[int], num_seqs: int, pad_page: int, *,
    rope_positions: Any = None, open_blk_pos0: Any = None,
) -> Any:
    np = _np()
    a_ids, a_pos, a_kvl, a_sl = np.zeros(b * q, np.int32), np.zeros(b * q, np.int32), np.zeros(b, np.int32), np.zeros(b, np.int32)
    a_pi = np.full(b * pps, int(pad_page), np.int32)
    a_ids[: num_seqs * q], a_pos[: num_seqs * q], a_kvl[:num_seqs], a_sl[:num_seqs] = ids, pos, kvl, slots
    for i, pages in enumerate(tables[:num_seqs]):
        row = np.asarray(pages, np.int64)[:pps]
        a_pi[i * pps : i * pps + row.size] = row
    if rope_positions is not None:
        rp, rp_in = np.zeros((3, b * q), np.int32), np.asarray(rope_positions, np.int32).reshape(3, -1)
        rp[:, : min(int(rp_in.shape[1]), b * q)] = rp_in[:, : min(int(rp_in.shape[1]), b * q)]
        rp_flat = rp.reshape(-1)
    else:
        rp_flat = np.broadcast_to(a_pos[None, :], (3, b * q)).reshape(-1)
    if open_blk_pos0 is not None:
        ob, ob_in = np.zeros((3, b), np.int32), np.asarray(open_blk_pos0, np.int32).reshape(3, -1)
        ob[:, : min(int(ob_in.shape[1]), b)] = ob_in[:, : min(int(ob_in.shape[1]), b)]
        ob_flat = ob.reshape(-1)
    else:
        ob_flat = np.zeros(3 * b, np.int32)
    return np.concatenate([a_ids, a_pos, a_kvl, a_pi, a_sl, a_sl, np.asarray([num_seqs] * 3, np.int32), rp_flat, ob_flat])


def _empty_meta(b_loc: int, q: int, pps: int, scr: int) -> Any:
    return _pack_meta(b_loc, q, pps, [0] * q, [0] * q, [0], [[scr] * pps], [0], 1, scr)


def _smalls(xp: Any, meta: Any, b: int, q: int, pps: int, pt: int) -> Tuple[Any, ...]:
    o_ids, o_pos, o_kvl, o_pi, o_sl, _, _, _ = _meta_layout(b, q, pps)
    ids, pos, kvl, slots = meta[o_ids : o_ids + b * q], meta[o_pos : o_pos + b * q], meta[o_kvl : o_kvl + b], meta[o_sl : o_sl + b]
    pages2 = meta[o_pi : o_pi + b * pps].reshape(b, pps)
    return ids, pos, kvl, pages2, pages2[xp.arange(b * q) // q, pos // pt] * pt + pos % pt, slots, (kvl == 0)


def segment_rope_meta(xp: Any, meta: Any, b: int, q: int, pps: int) -> Tuple[Any, Any]:
    """Extract ``(rope_pos (3, b, q), open_blk_pos0 (3, b))`` from packed RS meta."""
    bi, qi, pi = int(b), int(q), int(pps)
    _, o_pos, _, _, _, _, _, o_tot = _meta_layout(bi, qi, pi)
    n_rp, n_ob = 3 * bi * qi, 3 * bi
    if int(meta.shape[0]) >= o_tot + n_rp + n_ob:
        return meta[o_tot : o_tot + n_rp].reshape(3, bi, qi), meta[o_tot + n_rp : o_tot + n_rp + n_ob].reshape(3, bi)
    return xp.broadcast_to(meta[o_pos : o_pos + bi * qi].reshape(bi, qi)[None, :, :], (3, bi, qi)), xp.zeros((3, bi), dtype=xp.int32)


class _RsLayout:
    def __init__(
        self, n: int, bucket: int, p0: int, tail_pages: int, kv_num_blocks: int, slot_map: Dict[int, Tuple[int, int]], *,
        rank_pages: Optional[Sequence[Sequence[int]]] = None, prefix_pages: Optional[Sequence[int]] = None, page_tokens: Optional[int] = None,
    ) -> None:
        self.n, self.bucket, self.p0, self.tail_pages, self.kv_num_blocks = int(n), int(bucket), int(p0), int(tail_pages), int(kv_num_blocks)
        self.local_bucket, self.local_pages, self.local_slots, self.local_scratch = self.bucket // self.n, self.tail_pages + self.p0 + 1, self.bucket // self.n + 1, self.tail_pages + self.p0
        self.slot_map, self.page_tokens, self._is_direct = dict(slot_map), (None if page_tokens is None else int(page_tokens)), (rank_pages is not None)
        self.rank_pages = tuple(tuple(int(p) for p in rp) for rp in rank_pages) if rank_pages is not None else tuple(tuple(range(self.tail_lo(r), self.tail_hi(r))) for r in range(self.n))
        self.prefix_pages = tuple(int(p) for p in (prefix_pages or ())) if rank_pages is not None else tuple(range(self.p0))
        self._rank_luts = tuple({p: i for i, p in enumerate(rp)} for rp in self.rank_pages)
        self._prefix_lut = {p: self.tail_pages + i for i, p in enumerate(self.prefix_pages)}

    def tail_lo(self, r: int) -> int:
        return self.p0 + int(r) * self.tail_pages

    def tail_hi(self, r: int) -> int:
        return min(self.tail_lo(r) + self.tail_pages, self.kv_num_blocks)

    def translate_row(self, r: int, raw_table: Sequence[int], pps: int, pad_page: int, *, active_pages: Optional[int] = None) -> Any:
        np = _np()
        pp, pad_i, scr, rlut, plut = int(pps), int(pad_page), self.local_scratch, self._rank_luts[int(r)], self._prefix_lut
        lim = min(len(raw_table), pp) if active_pages is None else min(len(raw_table), pp, max(0, int(active_pages)))
        out = np.full(pp, scr, np.int64)
        for i in range(lim):
            p = int(raw_table[i])
            out[i] = scr if p == pad_i else (rlut[p] if p in rlut else plut[p])
        return out

    def as_dict(self) -> Dict[str, int]:
        return {
            "n": self.n, "bucket": self.bucket, "p0": self.p0, "tail_pages": self.tail_pages,
            "local_bucket": self.local_bucket, "local_pages": self.local_pages, "local_slots": self.local_slots, "local_scratch": self.local_scratch,
        }


def _build_direct_layout(
    n: int, bucket: int, kv_num_blocks: int, page_tokens: int,
    seq_pages: Sequence[Sequence[int]], slots: Sequence[int], write_pages: Optional[Sequence[Set[int]]] = None,
) -> Optional[_RsLayout]:
    b_loc, pranks = bucket // n, {}
    for s, ps in enumerate(seq_pages):
        for p in ps:
            pranks.setdefault(p, set()).add(s // b_loc)
    shared = {p for p, rs_s in pranks.items() if len(rs_s) > 1}
    if write_pages is not None and any(ws & shared for ws in write_pages):
        return None
    rlists: List[List[int]] = [[] for _ in range(n)]
    rseen: List[Set[int]] = [set() for _ in range(n)]
    smap: Dict[int, Tuple[int, int]] = {}
    for s, sl_raw in enumerate(slots):
        sl = int(sl_raw)
        if sl in smap:
            return None
        r = s // b_loc
        smap[sl] = (r, s % b_loc + 1)
        for p in seq_pages[s]:
            if p not in shared and p not in rseen[r]:
                rseen[r].add(p)
                rlists[r].append(p)
    tp = max((len(rp) for rp in rlists), default=0)
    if tp < 1 and write_pages is not None:
        return None
    return _RsLayout(n, bucket, len(shared), max(1, tp), int(kv_num_blocks), smap, rank_pages=rlists, prefix_pages=tuple(sorted(shared)), page_tokens=page_tokens)


def _rs_form_ok(
    cfg: Qwen38FlashNextConfig, batch: Any, q_all: Sequence[int], *, n: int, slots: Sequence[int], kv_num_blocks: int,
    page_tokens: int, layout: Optional[_RsLayout] = None, buckets: Sequence[int] = _BUCKETS, pps_grain: int = 64,
    live_map: Optional[Dict[int, Tuple[int, int]]] = None, fresh_slots: Any = None, released_slots: Any = None,
    skip_tail: bool = False, direct_pages: bool = False,
) -> Optional[Tuple[int, int, int, _RsLayout]]:
    num_seqs, n_i = len(batch.seq_lens), int(n)
    if n_i < 1 or num_seqs < 1 or len(slots) < num_seqs or len({int(q) for q in q_all}) != 1:
        return None
    q, bucket = int(q_all[0]), next((int(b) for b in sorted(buckets) if int(b) >= num_seqs), None)
    if q < 1 or bucket is None or bucket % n_i != 0 or bucket * q > _MAX_TOKS or (q > _MODE_SPLIT and batch.mode != "prefill"):
        return None
    pt, c, pad_page = int(page_tokens), int(cfg.indexer_compress_ratio), int(kv_num_blocks) - 1
    pps = -(-(-(-max(int(p) + q for p in batch.seq_lens) // pt)) // int(pps_grain)) * int(pps_grain)
    pb, seen_p = pt // c, {}
    if pps > int(kv_num_blocks) or q * int(cfg.indexer_n_heads) * (pps * pb) > _MAX_SCORE:
        return None
    for s, row in enumerate(batch.block_tables):
        ps, ns = int(batch.seq_lens[s]), int(batch.seq_lens[s]) + q
        lo, hi = min(ps // pt, (ps // c) // pb), max(-(-ns // pt), ((ns // c - 1) // pb) + 1)
        if any(not 0 <= int(p) < pad_page for p in row) or len(row) < hi or list(batch.positions[s * q : (s + 1) * q]) != list(range(ps, ns)):
            return None
        for idx in range(lo, hi):
            if seen_p.setdefault(int(row[idx]), s) != s:
                return None
    b_loc, min_prev = bucket // n_i, min(int(p) for p in batch.seq_lens)
    if str(batch.mode) == "prefill" and min_prev == 0:
        return None
    if direct_pages and live_map is None:
        raw_rs = [batch.block_tables[s][: min(len(batch.block_tables[s]), pps, max(1, -(-(int(batch.seq_lens[s]) + int(q_all[s])) // pt)))] for s in range(num_seqs)]
        seq_pages = [[int(p) for p in r if int(p) != pad_page] for r in raw_rs]
        if any(not ps_l for ps_l in seq_pages):
            return None
        write_pages = [{int(raw_rs[s][bi]) for bi in range(int(batch.seq_lens[s]) // pt, min((int(batch.seq_lens[s]) + int(q_all[s]) - 1) // pt + 1, len(raw_rs[s]))) if int(raw_rs[s][bi]) != pad_page} for s in range(num_seqs)]
        if layout is not None:
            bad = (
                not layout._is_direct or bucket != layout.bucket or len({int(slots[s]) for s in range(num_seqs)}) != num_seqs
                or any(
                    layout.slot_map.get(int(slots[s])) != (s // b_loc, s % b_loc + 1)
                    or any(p not in layout._rank_luts[s // b_loc] and p not in layout._prefix_lut for p in seq_pages[s])
                    or any(wp not in layout._rank_luts[s // b_loc] for wp in write_pages[s])
                    for s in range(num_seqs)
                )
            )
            return None if bad else (bucket, q, pps, layout)
        dlay = _build_direct_layout(n_i, bucket, kv_num_blocks, pt, seq_pages, slots[:num_seqs], write_pages)
        return None if dlay is None else (bucket, q, pps, dlay)
    p0 = 0
    if num_seqs > 1:
        rows_b = [r[:pps] for r in batch.block_tables[:num_seqs]]
        min_l = min(len(r) for r in rows_b)
        while p0 < min_l and {int(rows_b[s][p0]) for s in range(num_seqs)} == {p0}:
            p0 += 1
    own_p = max((len({int(p) for p in batch.block_tables[s][:pps] if int(p) >= p0 and int(p) != pad_page}) for s in range(num_seqs)), default=0)
    if min_prev < p0 * pt or own_p < 1:
        return None
    tp = max(b_loc * own_p, 1)
    if layout is not None and (p0, tp, bucket) != (layout.p0, layout.tail_pages, layout.bucket):
        return None
    fresh, rel = frozenset(int(g) for g in (fresh_slots or ())), frozenset(int(g) for g in (released_slots or ()))
    b_lim, smap, props = (layout.local_bucket if layout is not None else b_loc), {}, {}
    for s in range(num_seqs):
        r, sl = s // b_loc, int(slots[s])
        lo_r, hi_r = (layout.tail_lo(r), layout.tail_hi(r)) if layout else (p0 + r * tp, min(p0 + (r + 1) * tp, int(kv_num_blocks)))
        if (not skip_tail) and any(int(p) != pad_page and int(p) >= p0 and not (lo_r <= int(p) < hi_r) for p in batch.block_tables[s][:pps]):
            return None
        if live_map is None:
            if (layout is not None and layout.slot_map.get(sl) != (r, s % b_loc + 1)) or sl in smap:
                return None
            smap[sl] = (r, s % b_loc + 1)
            continue
        if sl in props:
            return None
        bd = live_map.get(sl)
        if bd is not None and sl not in fresh:
            if bd[0] != r or not 1 <= bd[1] <= b_lim:
                return None
            j = bd[1]
        else:
            used = {jj for g, (rr, jj) in live_map.items() if rr == r and g not in rel and g not in fresh} | {jj for rr, jj in props.values() if rr == r}
            if (j := next((c_j for c_j in range(1, b_lim + 1) if c_j not in used), b_lim + 1)) > b_lim:
                return None
        props[sl] = (r, j)
    if live_map is not None:
        for g in rel:
            live_map.pop(g, None)
        live_map.update(props)
        smap = dict(live_map)
    return bucket, q, pps, _RsLayout(n_i, bucket, p0, tp, int(kv_num_blocks), smap)


def _pack_rs_meta(
    layout: _RsLayout, q: int, pps: int, batch: Any, slots: Sequence[int], pad_page: int, *,
    store: Any = None, compress_ratio: int = 16, advance_store: bool = False,
) -> Any:
    np = _np()
    n, b_loc, num_seqs, pt, batch_rope = layout.n, layout.local_bucket, len(batch.seq_lens), layout.page_tokens, batch.rope_positions
    rows, per_seq_rope = [], []
    for r in range(n):
        lo, hi = r * b_loc, min((r + 1) * b_loc, num_seqs)
        if lo >= hi:
            rows.append(_empty_meta(b_loc, q, pps, layout.local_scratch))
        else:
            rope_cols, open_cols, toks, pos_l = np.zeros((3, b_loc, q), np.int32), np.zeros((3, b_loc), np.int32), [], []
            for lane, s in enumerate(range(lo, hi)):
                s_lo, s_hi = int(batch.cu_q[s]), int(batch.cu_q[s + 1])
                toks.extend(int(t) for t in batch.token_ids[s_lo:s_hi])
                pos_l.extend(int(p) for p in batch.positions[s_lo:s_hi])
                if store is not None:
                    rp_s, ob_s = store.resolve_seq_rope_positions(batch, s, int(slots[s]))
                    per_seq_rope.append((s, int(slots[s]), rp_s))
                elif batch_rope is not None:
                    rp_s = np.asarray([row[s_lo:s_hi] for row in batch_rope], dtype=np.int32)
                    ob_s = rp_s[:, 0] if int(batch.seq_lens[s]) == 0 and q > 0 else np.zeros((3,), dtype=np.int32)
                else:
                    rp_s, ob_s = np.broadcast_to(np.asarray(batch.positions[s_lo:s_hi], dtype=np.int32)[None, :], (3, q)).copy(), np.zeros((3,), dtype=np.int32)
                rope_cols[:, lane, :], open_cols[:, lane] = rp_s, ob_s
            rows.append(_pack_meta(
                b_loc, q, pps, toks, pos_l, [int(batch.seq_lens[s]) for s in range(lo, hi)],
                [layout.translate_row(r, batch.block_tables[s], pps, pad_page, active_pages=(None if pt is None else max(1, -(-(int(batch.seq_lens[s]) + q) // pt)))) for s in range(lo, hi)],
                [layout.slot_map[int(slots[s])][1] for s in range(lo, hi)], hi - lo, layout.local_scratch,
                rope_positions=rope_cols.reshape(3, b_loc * q), open_blk_pos0=open_cols,
            ))
    if advance_store and store is not None:
        for s, sl, rp_s in per_seq_rope:
            store.advance_seq_rope_state(batch, s, sl, rp_s, compress_ratio=int(compress_ratio))
    return np.stack(rows, axis=0)


def _pack_ple(cfg: Qwen38FlashNextConfig, layers: Sequence[Any], ple_prefix: Any, batch: Any, slots: Sequence[int], bucket: int, q: int, n: int, *, on_device: bool) -> Any:
    np = _np()
    ple_lyrs, dt, b_loc, rows = tuple(sorted(int(l) for l in cfg.ple_layers)), (np.int32 if on_device else np.float32), bucket // n, []
    if not ple_lyrs:
        return np.zeros((n, 1), dt)
    ple_toks = ple_batch_token_ids(batch, cfg.eos_token_id)
    for lyr in ple_lyrs:
        if (lkp := layers[lyr].ple_lookup) is None:
            raise RuntimeError(f"PLE layer {lyr} missing lookup")
        arr = (ple_mod.batch_ple_hash_ids if on_device else ple_mod.batch_ple_lookup)(lkp, ple_toks, batch.cu_q, batch.seq_lens, slots, ple_prefix)
        if (pad := bucket * q - int(arr.shape[0])) > 0:
            arr = np.concatenate([arr, np.full((pad, int(arr.shape[1])), -1, np.int32) if on_device else np.zeros((pad, int(arr.shape[1])), np.float32)], axis=0)
        rows.append(np.asarray(arr, dt).reshape(n, b_loc * q, -1))
    return np.ascontiguousarray(np.stack(rows, axis=1), dtype=dt)


def _slot_rows_of(slot_map: Mapping[int, Tuple[int, int]], n: int, local_slots: Optional[int] = None) -> List[List[int]]:
    out = []
    for r in range(int(n)):
        inv = {j: g for g, (rr, j) in slot_map.items() if rr == r}
        out.append([inv.get(j, -1) for j in range(1, (max(inv, default=0) if local_slots is None else int(local_slots) - 1) + 1)])
    return out


def _gather_rows(xp: Any, pool: Any, indices: Sequence[int]) -> Any:
    np = _np()
    if not indices:
        return pool[:0]
    if len(indices) == 1 or all(int(indices[i + 1]) == int(indices[i]) + 1 for i in range(len(indices) - 1)):
        return pool[int(indices[0]) : int(indices[-1]) + 1]
    if xp is np or type(pool) is np.ndarray:
        return np.ascontiguousarray(pool[list(indices)])
    return xp.concatenate([pool[int(p) : int(p) + 1] for p in indices], axis=0)


def _build_stacked_pools(
    pool_of: Callable[[str, int], Any], order: Dict[Tuple[str, int], int], layout: _RsLayout,
    slot_rows: Sequence[Sequence[int]], *, xp: Any, shard_put: Callable[[Any], Any], native: bool = False, jax_mod: Any = None,
) -> Dict[Tuple[str, int], Any]:
    np = _np()
    t, stacked = layout.tail_pages, {}
    for kind, layer in order:
        raw_pool = pool_of(kind, layer)
        src, mod = (raw_pool, xp) if native else (spmd_mesh.to_host_np(jax_mod, raw_pool), np)
        rest = tuple(int(d) for d in src.shape[1:])
        if kind in _PAGE_KINDS:
            pfx, z1, parts = _gather_rows(mod, src, layout.prefix_pages), mod.zeros((1,) + rest, dtype=src.dtype), []
            for r in range(layout.n):
                tr = _gather_rows(mod, src, layout.rank_pages[r])
                if int(tr.shape[0]) < t:
                    tr = mod.concatenate([tr, mod.zeros((t - int(tr.shape[0]),) + rest, dtype=src.dtype)], 0)
                parts.append(mod.concatenate([tr, pfx, z1], 0))
        else:
            z0 = mod.zeros(rest, dtype=src.dtype)
            parts = [mod.stack([z0] + [z0 if g < 0 else src[g] for g in slot_rows[r]] + [z0] * (layout.local_slots - 1 - len(slot_rows[r])), 0) for r in range(layout.n)]
        stacked[(kind, layer)] = shard_put(mod.stack(parts, axis=0))
    return stacked


def _unstack_pool_to_table(
    table: Dict[int, Any], layer: int, kind: str, stacked: Any, layout: _RsLayout,
    slot_rows: Sequence[Sequence[int]], *, put: Any, device: Any, jax_mod: Any = None,
) -> None:
    np = _np()
    res_jax = jax_mod
    if res_jax is None and put is not None:
        import jax as res_jax
    arr, cur = (stacked if type(stacked) is np.ndarray else spmd_mesh.to_host_np(res_jax, stacked)), table[layer]
    if kind in _PAGE_KINDS:
        pairs = [(np.asarray(layout.rank_pages[r], np.int32), arr[r, : len(layout.rank_pages[r])]) for r in range(layout.n) if layout.rank_pages[r]]
        if not pairs:
            return
        idx_np = pairs[0][0] if len(pairs) == 1 else np.concatenate([p[0] for p in pairs], 0)
        val_np = np.ascontiguousarray(pairs[0][1] if len(pairs) == 1 else np.concatenate([p[1] for p in pairs], 0))
    else:
        gids = [(r, j + 1, int(g)) for r in range(layout.n) for j, g in enumerate(slot_rows[r]) if g >= 0]
        if not gids:
            return
        idx_np, val_np = np.asarray([x[2] for x in gids], np.int32), np.ascontiguousarray(np.stack([arr[x[0], x[1]] for x in gids], 0))
    if type(cur) is np.ndarray:
        cur[idx_np] = val_np
        return
    single_dev = sbind.arr_single_device(cur)
    is_multi = (single_dev is None and pd_wire.arr_sharding(cur) is not None) or not spmd_mesh.is_fully_addressable(cur)
    if is_multi:
        id_d = spmd_mesh.put_replicated_for_array(res_jax, cur, idx_np)
        vd = spmd_mesh.put_replicated_for_array(res_jax, cur, val_np, dtype=cur.dtype)
    else:
        tgt_dev = single_dev if single_dev is not None else device
        ldev = spmd_mesh.ensure_local_device(res_jax, tgt_dev) if tgt_dev is not None else None
        id_d = put(idx_np, ldev) if (put is not None and ldev is not None) else idx_np
        vd = put(val_np, ldev) if (put is not None and ldev is not None) else val_np
        if vd.dtype != cur.dtype:
            vd = vd.astype(cur.dtype)
    table[layer] = cur.at[id_d].set(vd)


def _active_prefix(pages: Sequence[int], kv_len: int, pt: Optional[int], scr: Optional[int]) -> Tuple[int, ...]:
    lim = min(-(-max(int(kv_len), 0) // int(pt)), len(pages)) if (pt and kv_len > 0) else (0 if pt else len(pages))
    vals = [int(p) for p in pages[:lim]]
    while scr is not None and vals and vals[-1] == int(scr):
        vals.pop()
    return tuple(vals)


def _match_prefix(mp: Tuple[int, ...], prev_pages: Tuple[int, ...], par: Mapping[int, int]) -> bool:
    return len(mp) >= len(prev_pages) and all(pn == po or par.get(pn) == po for pn, po in zip(mp, prev_pages))


class _SlotBookExhausted(SegmentExecError):
    pass


class _SlotBook:
    def __init__(self, cap: int, pt: Optional[int], scr: Optional[int]) -> None:
        self._cap, self._pt, self._scr, self._live = int(cap), pt, scr, {}

    def assign(
        self, batch: Any, cow_parents: Optional[Dict[int, int]] = None, *,
        release_absent: bool = False, verify_rollback: Optional[Dict[int, Tuple[int, int, Tuple[int, ...]]]] = None,
    ) -> Tuple[List[int], Set[int], Set[int]]:
        by_kv: Dict[int, List[int]] = {}
        for g, (kv, _) in self._live.items():
            by_kv.setdefault(kv, []).append(g)
        slots, fresh, nl, par = [], set(), {}, (cow_parents or {})
        for s in range(len(batch.seq_lens)):
            prev, q = int(batch.seq_lens[s]), int(batch.cu_q[s + 1]) - int(batch.cu_q[s])
            pgs, mp = _active_prefix(batch.block_tables[s], prev + q, self._pt, self._scr), _active_prefix(batch.block_tables[s], prev, self._pt, self._scr)
            g = next((c for c in by_kv.get(prev, ()) if c not in nl and _match_prefix(mp, self._live[c][1], par)), None)
            if g is None and verify_rollback:
                g = next((cand for cand, (pkv, pq, ppg) in verify_rollback.items() if cand not in nl and cand in self._live and pkv <= prev < pkv + pq and _match_prefix(mp, ppg, par)), None)
            if g is None:
                if (g := next((c for c in range(1, self._cap) if c not in nl and c not in self._live), self._cap)) >= self._cap:
                    raise _SlotBookExhausted(f"slot book exhausted ({self._cap})")
                fresh.add(g)
            nl[g] = (prev + q, pgs)
            slots.append(g)
        rel = (set(self._live) - set(nl)) if ((not bool(batch.partial_batch)) and (str(batch.mode) == "decode" or bool(release_absent))) else set()
        for g in rel:
            self._live.pop(g, None)
        self._live.update(nl)
        return slots, fresh, rel

    def register_imported(self, slot: int, bt: Sequence[int], kv_len: int) -> None:
        self._live[int(slot)] = (int(kv_len), _active_prefix(bt, int(kv_len), self._pt, self._scr))

    def release_imported(self, slot: int, bt: Sequence[int], kv_len: int) -> bool:
        if self._live.get(int(slot)) != (int(kv_len), _active_prefix(bt, int(kv_len), self._pt, self._scr)):
            return False
        return self._live.pop(int(slot), None) is not None


class _PageBook:
    def __init__(self, kv_num_blocks: int, n: int) -> None:
        self._kv, self._n, self._scr = int(kv_num_blocks), int(n), int(kv_num_blocks) - 1
        self._geom: Optional[Tuple[int, int]] = None
        self._fwd: Dict[int, int] = {}
        self._free: Optional[List[List[int]]] = None
        self.needs_rebuild = False

    def fwd(self) -> Dict[int, int]:
        return dict(self._fwd)

    def _claim(self, r: int, e: int) -> Optional[int]:
        if self._free is None or not (fs := self._free[int(r)]):
            return None
        i = bisect.bisect_left(fs, e)
        return fs.pop(i) if (i < len(fs) and fs[i] == e) else fs.pop(0)

    def rebuild(self, p0: int, t: int, refs: Sequence[Tuple[int, int]]) -> Tuple[Dict[int, int], Dict[int, int]]:
        old, self._geom, self._fwd = self._fwd, (int(p0), int(t)), {}
        self._free = [list(range(p0 + r * t, min(p0 + (r + 1) * t, self._scr))) for r in range(self._n)]
        for e, r in refs:
            if int(e) not in self._fwd and (w := self._claim(int(r), int(e))) is not None:
                self._fwd[int(e)] = w
        return old, self._fwd

    def translate(self, batch: SegmentBatch, b_loc: Optional[int], release: bool = True) -> SegmentBatch:
        if self._geom is None:
            return batch
        p0, t = self._geom
        if release and self._free is not None:
            ref = {int(p) for row in batch.block_tables for p in row if int(p) != self._scr}
            for e in [k for k in self._fwd if k not in ref]:
                w = self._fwd.pop(e)
                bisect.insort(self._free[(w - p0) // t], w)
        rows = []
        for s, row in enumerate(batch.block_tables):
            out_r = []
            for p_raw in row:
                p = int(p_raw)
                if p == self._scr or p < p0:
                    out_r.append(p)
                elif (w := self._fwd.get(p)) is not None:
                    out_r.append(w)
                elif b_loc is not None and (w2 := self._claim(s // b_loc, p)) is not None:
                    out_r.append(self._fwd.setdefault(p, w2))
                else:
                    out_r.append(p)
            rows.append(tuple(out_r))
        return dataclasses.replace(batch, block_tables=tuple(rows))


class RsAlloc:
    def __init__(
        self, cfg: Qwen38FlashNextConfig, store: Any, *, n: int, kv_num_blocks: int,
        page_tokens: int, state_slots: int, buckets: Sequence[int] = _BUCKETS,
    ) -> None:
        self._cfg, self._store, self._n, self._kv, self._pt = cfg, store, int(n), int(kv_num_blocks), int(page_tokens)
        self._buckets = tuple(int(b) for b in buckets if int(b) % int(n) == 0) or (int(n),)
        self._slots, self._pages = _SlotBook(state_slots, self._pt, self._kv - 1), _PageBook(self._kv, self._n)
        self.fresh_slots: Set[int] = set()
        self.released_slots: Set[int] = set()
        self._ext_rel: Set[int] = set()
        self._cow_parents: Dict[int, int] = {}
        self._cow_pop: Dict[int, int] = {}
        self._step_pre_verify: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
        self._verify_windows: Dict[int, Tuple[int, int, Tuple[int, ...]]] = {}
        self._step_bypass = False

    def register_imported_slot(self, slot: int, bt: Sequence[int], kv_len: int) -> None:
        self._slots.register_imported(slot, bt, kv_len)

    def _b_loc(self, num_seqs: int) -> Optional[int]:
        bk = next((b for b in self._buckets if b >= num_seqs), None)
        return None if (bk is None or bk % self._n != 0) else bk // self._n

    def request_rebuild(self) -> None:
        self._pages.needs_rebuild = True

    def release_imported_slot(self, slot: int, bt: Sequence[int], kv_len: int) -> bool:
        rem = self._slots.release_imported(slot, bt, kv_len)
        if rem:
            self._ext_rel.add(int(slot))
        return rem

    def mark_cow_blocks(self, sources: Sequence[int], targets: Sequence[int], backing: Sequence[int]) -> None:
        for s, t, b in zip(sources, targets, backing):
            self._cow_parents[int(t)], self._cow_pop[int(t)] = int(s), int(b)

    def clear_step_pre_verify(self) -> None:
        self._step_pre_verify.clear()

    def record_verify_slots(self, slots: Sequence[int], q: int, batch: Any = None) -> None:
        self._verify_windows, qi = {}, int(q)
        if batch is not None:
            for s, sl in enumerate(slots):
                if s >= len(batch.seq_lens) or s >= len(batch.block_tables):
                    break
                pre_kv = int(batch.seq_lens[s])
                self._verify_windows[int(sl)] = (pre_kv, qi, _active_prefix(batch.block_tables[s], pre_kv, self._pt, self._kv - 1))
            return
        for sl in slots:
            if (ent := self._step_pre_verify.get(int(sl))) is not None:
                self._verify_windows[int(sl)] = (int(ent[0]), qi, ent[1])

    def _maybe_rebuild(self, batch: Any, slots: Sequence[int]) -> None:
        if (self._pages._geom is not None and not self._pages.needs_rebuild) or len(slots) != len(self._slots._live):
            return
        q_all = [int(batch.cu_q[s + 1]) - int(batch.cu_q[s]) for s in range(len(batch.seq_lens))]
        pps_g = _pps_g(max((int(p) + int(q) for p, q in zip(batch.seq_lens, q_all)), default=1), self._pt)
        probe = _rs_form_ok(self._cfg, batch, q_all, n=self._n, slots=slots, kv_num_blocks=self._kv, page_tokens=self._pt, buckets=self._buckets, pps_grain=pps_g, live_map={}, skip_tail=True)
        self._pages.needs_rebuild = False
        if probe is None or (b_loc := self._b_loc(len(batch.seq_lens))) is None:
            return
        geo = probe[3]
        refs = [(int(p), s // b_loc) for s, row in enumerate(batch.block_tables) for p in row[: probe[2]] if int(p) != self._kv - 1 and int(p) >= geo.p0]
        old_f, new_f = self._pages.rebuild(geo.p0, geo.tail_pages, refs)
        if mv := [(old_f.get(e, e), w) for e, w in new_f.items() if old_f.get(e, e) != w]:
            _migrate_store_pages(self._cfg, self._store, [a for a, _ in mv], [b for _, b in mv], is_np=False)

    def prepare_batch(
        self, batch: SegmentBatch, *, skip_zero_slots: bool = False, spmd_prefill: Any = None,
        enumerating: bool = False, fallback_slots: Optional[Sequence[int]] = None, verify_slots: Optional[Sequence[int]] = None,
    ) -> Tuple[SegmentBatch, List[int]]:
        self._step_bypass = False
        self._step_pre_verify.clear()
        is_enum = (not bool(batch.partial_batch)) and (str(batch.mode) == "decode" or bool(enumerating))
        v_set = {int(s) for s in verify_slots} if verify_slots else set()
        if not v_set:
            self._verify_windows.clear()
        v_rb = {sl: win for sl, win in self._verify_windows.items() if sl in v_set} if v_set else None
        try:
            slots, fresh, rel = self._slots.assign(batch, self._cow_parents, release_absent=is_enum, verify_rollback=v_rb)
        except _SlotBookExhausted:
            self._step_bypass, self.fresh_slots, self.released_slots = True, set(), set()
            return batch, (list(fallback_slots) if fallback_slots is not None else [i + 1 for i in range(len(batch.seq_lens))])
        for s, sl in enumerate(slots):
            pre_kv = int(batch.seq_lens[s])
            self._step_pre_verify[int(sl)] = (pre_kv, _active_prefix(batch.block_tables[s], pre_kv, self._pt, self._kv - 1))
        if self._ext_rel:
            rel = set(rel) | self._ext_rel
            self._ext_rel.clear()
        for g in rel:
            self._verify_windows.pop(int(g), None)
        self.fresh_slots, self.released_slots = fresh, rel
        is_spmd_fresh = (
            spmd_prefill is not None
            and bool(spmd_prefill.spmd_cfg.spmd_prefill_active)
            and str(batch.mode) == "prefill"
            and bool(batch.seq_lens)
            and all(int(p) == 0 for p in batch.seq_lens)
        )
        if not skip_zero_slots and not is_spmd_fresh:
            for sl in slots:
                if sl in fresh:
                    self._store.zero_slot(sl)
        self._maybe_rebuild(batch, slots)
        out = self._pages.translate(batch, self._b_loc(len(batch.seq_lens)), release=is_enum)
        if self._cow_pop:
            mv = [(bk, int(w)) for rr, tr in zip(batch.block_tables, out.block_tables) for e, w in zip(rr, tr) if (bk := self._cow_pop.pop(int(e), None)) is not None and bk != int(w)]
            if mv:
                _migrate_store_pages(self._cfg, self._store, [a for a, _ in mv], [b for _, b in mv], is_np=False)
        return out, slots

    def rebuild_and_translate(self, batch: SegmentBatch, slots: Sequence[int], *, enumerating: bool = False) -> SegmentBatch:
        self._maybe_rebuild(batch, slots)
        rel = (not bool(batch.partial_batch)) and (str(batch.mode) == "decode" or bool(enumerating))
        return self._pages.translate(batch, self._b_loc(len(batch.seq_lens)), release=rel)

    def state(self) -> Dict[str, Any]:
        fwd = self._pages.fwd()
        return {"live_slots": len(self._slots._live), "pages_mapped": len(fwd), "pages_remapped": sum(1 for e, w in fwd.items() if e != w), "page_geometry": self._pages._geom}


__all__ = [
    "RsAlloc", "_BUCKETS", "_MAX_SCORE", "_MAX_TOKS", "_MODE_SPLIT", "_PAGE_KINDS", "_RS_AXIS",
    "_RsLayout", "_build_direct_layout", "_build_stacked_pools", "_empty_meta", "_meta_layout",
    "_pack_meta", "_pack_ple", "_pack_rs_meta", "_pps_g", "_rs_form_ok", "_slot_rows_of",
    "_smalls", "_unstack_pool_to_table", "copy_pool_arrays", "runner_copy_blocks", "segment_rope_meta",
]
