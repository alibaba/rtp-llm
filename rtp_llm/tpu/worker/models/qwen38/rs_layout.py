# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next Regime-S layout, page/slot allocation, stacked pools, and COW block copy."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.modules.base import ple as ple_mod
from rtp_llm.tpu.worker.runtime import kv_pools, pd_wire, spmd_mesh, spmd_runner
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from . import pool_sharding
from .batch_types import SegmentBatch, _np, ple_batch_token_ids
from .config import Qwen38FlashNextConfig
from .pools_store import sync_device_pools

_RS_AXIS = "b"
_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
_MAX_TOKS = 1024 * 1024
_MAX_SCORE = 4 * 1024 * 1024 * 1024
_MODE_SPLIT = 64
_PAGE_KINDS = frozenset({"qsa_k", "qsa_v", "indexer"})
_COPY_POOL_JITS: Dict[Any, Any] = {}


def _pps_g(kv_max: int, pt: int) -> int:
    n = max(1, -(-kv_max // pt))
    return 2 if n <= 2 else (8 if n <= 8 else (32 if n <= 32 else 64))


def _bucket_pps(pages_needed: int, pps_grain: int, kv_num_blocks: int) -> int:
    need, grain = max(1, int(pages_needed)), max(1, int(pps_grain))
    if need > 64 and grain >= 64:
        cap, p2 = max(64, int(kv_num_blocks)), 128
        while p2 < need and p2 < cap:
            p2 *= 2
        return min(p2, cap) if need <= int(kv_num_blocks) else p2
    return -(-need // grain) * grain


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
    m_pad = 1
    while m_pad < len(s_np):
        m_pad <<= 1
    if m_pad > len(s_np):
        pad_c = m_pad - len(s_np)
        s_pad = np.concatenate([s_np, np.full((pad_c,), int(s_np[-1]), dtype=np.int32)])
        d_pad = np.concatenate([d_np, np.full((pad_c,), int(d_np[-1]), dtype=np.int32)])
    else:
        s_pad, d_pad = s_np, d_np
    p_dev: Dict[Any, Tuple[Any, Any]] = {}
    upd = []
    for a in arrays:
        single_dev = sbind.arr_single_device(a)
        sh = pd_wire.arr_sharding(a)
        if single_dev is not None and spmd_mesh.is_fully_addressable(a):
            dev = spmd_mesh.ensure_local_device(jax, single_dev)
            ckey: Any = ("dev", dev)
            out_sh = None
            if ckey not in p_dev:
                p_dev[ckey] = (jax.device_put(s_pad, dev), jax.device_put(d_pad, dev))
        else:
            ckey = ("sh", spmd_runner._sharding_key(sh))
            out_sh = sh
            if ckey not in p_dev:
                p_dev[ckey] = (spmd_mesh.put_replicated_for_array(jax, a, s_pad), spmd_mesh.put_replicated_for_array(jax, a, d_pad))
        s_ix, d_ix = p_dev[ckey]
        j_ck = (id(jax), tuple(int(d) for d in a.shape), str(a.dtype), spmd_runner._sharding_key(out_sh), m_pad)
        fn = _COPY_POOL_JITS[j_ck] if j_ck in _COPY_POOL_JITS else None
        if fn is None:
            if len(_COPY_POOL_JITS) >= 128:
                _COPY_POOL_JITS.clear()
            fn = jax.jit(lambda x, sx, dx: x.at[dx].set(x[sx]), **({"out_shardings": out_sh} if out_sh is not None else {}))
            _COPY_POOL_JITS[j_ck] = fn
        upd.append(fn(a, s_ix, d_ix))
    jax.block_until_ready(upd)
    if setter is not None:
        for i, v in enumerate(upd):
            setter(i, v)
    return upd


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
    store, pools = runner._store, runner.pools
    if store is not None:
        owners = [(tbl, l) for l in sel for tbl in (store.qsa_k, store.qsa_v, store.indexer) if l in tbl]
        arrs = [tbl[l] for tbl, l in owners]
        for (tbl, l), v in zip(owners, copy_pool_arrays(arrs, srcs, dsts, is_np=(type(arrs[0]) is np.ndarray) if arrs else True)):
            tbl[l] = v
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


_WARMUP_LOCAL_PAGES = (2, 3, 5, 9)


@dataclass(frozen=True)
class BucketedPageGeometry:
    raw_local_pages: int
    bucketed_local_pages: int
    p0: int
    tail_pages: int


class RsFormCheck(NamedTuple):
    compatible: bool
    reason: str


def bucket_direct_local_pages(raw_pages: int, grain: int = 8) -> int:
    """Round ``raw_pages`` onto the warmup ladder ``(2, 3, 5, 9, 17, 33, ...)``."""
    raw = max(2, int(raw_pages))
    for cand in _WARMUP_LOCAL_PAGES:
        if raw <= cand:
            return cand
    step = max(16, max(1, int(grain)) * 2)
    while True:
        cand = 1 + step
        if raw <= cand:
            return cand
        step *= 2


class _RsLayout:
    def __init__(
        self, n: int, bucket: int, p0: int, tail_pages: int, kv_num_blocks: int, slot_map: Dict[int, Tuple[int, int]], *,
        rank_pages: Optional[Sequence[Sequence[int]]] = None, prefix_pages: Optional[Sequence[int]] = None, page_tokens: Optional[int] = None,
        local_pages: Optional[int] = None,
    ) -> None:
        self.n, self.bucket, self.p0, self.tail_pages, self.kv_num_blocks = int(n), int(bucket), int(p0), int(tail_pages), int(kv_num_blocks)
        raw_local_pages = self.tail_pages + self.p0 + 1
        eff_local_pages = raw_local_pages if local_pages is None else max(raw_local_pages, int(local_pages))
        self.local_bucket, self.local_pages, self.local_slots, self.local_scratch = self.bucket // self.n, eff_local_pages, self.bucket // self.n + 1, eff_local_pages - 1
        self.slot_map, self.page_tokens, self._is_direct = dict(slot_map), (None if page_tokens is None else int(page_tokens)), (rank_pages is not None)
        self.rank_pages = tuple(tuple(int(p) for p in rp) for rp in rank_pages) if rank_pages is not None else tuple(tuple(range(self.tail_lo(r), self.tail_hi(r))) for r in range(self.n))
        self.prefix_pages = tuple(int(p) for p in (prefix_pages or ())) if rank_pages is not None else tuple(range(self.p0))
        self._rank_luts = tuple({p: i for i, p in enumerate(rp)} for rp in self.rank_pages)
        self._prefix_lut = {p: self.tail_pages + i for i, p in enumerate(self.prefix_pages)}
        self.page_geometry = BucketedPageGeometry(raw_local_pages=raw_local_pages, bucketed_local_pages=eff_local_pages, p0=self.p0, tail_pages=self.tail_pages)

    def tail_lo(self, r: int) -> int:
        return self.p0 + int(r) * self.tail_pages

    def tail_hi(self, r: int) -> int:
        return min(self.tail_lo(r) + self.tail_pages, self.kv_num_blocks)

    @property
    def blocks(self) -> frozenset[int]:
        return frozenset(p for rp in self.rank_pages for p in rp) | frozenset(self.prefix_pages)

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


def build_direct_layout_bucketed(
    n: int, bucket: int, kv_num_blocks: int, page_tokens: int,
    seq_pages: Sequence[Sequence[int]], slots: Sequence[int], write_pages: Optional[Sequence[Set[int]]] = None,
    *, prev_layout: Optional[_RsLayout] = None, grain: int = 8, min_local_pages: int = 0,
) -> Optional[_RsLayout]:
    n_i, b_loc, kv_nb = int(n), int(bucket) // max(1, int(n)), int(kv_num_blocks)
    if n_i < 1 or int(bucket) < 1 or int(bucket) % n_i != 0 or len(seq_pages) != len(slots):
        return None
    if n_i > 1 and (kv_nb < n_i or kv_nb % n_i != 0):
        return None
    ppr = (kv_nb // n_i) if n_i > 1 else kv_nb
    smap: Dict[int, Tuple[int, int]] = {}
    used_lanes: List[Set[int]] = [set() for _ in range(n_i)]
    rank_counts: List[int] = [0] * n_i
    seen_slots: Set[int] = set()
    for sl_raw in slots:
        sl = int(sl_raw)
        if sl in seen_slots:
            return None
        seen_slots.add(sl)
    seq_ranks: List[int] = []
    for ps in seq_pages:
        if not ps:
            return None
        r_set: Set[int] = set()
        for p in ps:
            pi = int(p)
            if not 0 <= pi < kv_nb:
                return None
            r_set.add((pi // ppr) if n_i > 1 else 0)
        if len(r_set) != 1:
            return None
        r = next(iter(r_set))
        if not 0 <= r < n_i:
            return None
        seq_ranks.append(r)
    if prev_layout is not None:
        for s, sl_raw in enumerate(slots):
            sl, r = int(sl_raw), seq_ranks[s]
            prev_pos = prev_layout.slot_map[sl] if sl in prev_layout.slot_map else None
            if prev_pos is not None:
                pr, pj = int(prev_pos[0]), int(prev_pos[1])
                if pr != r or not (1 <= pj <= b_loc) or pj in used_lanes[r] or rank_counts[r] >= b_loc:
                    return None
                smap[sl] = (r, pj)
                used_lanes[r].add(pj)
                rank_counts[r] += 1
    for s, sl_raw in enumerate(slots):
        sl, r = int(sl_raw), seq_ranks[s]
        if sl in smap:
            continue
        if rank_counts[r] >= b_loc:
            return None
        pj = next((j for j in range(1, b_loc + 1) if j not in used_lanes[r]), b_loc + 1)
        if pj > b_loc:
            return None
        smap[sl] = (r, pj)
        used_lanes[r].add(pj)
        rank_counts[r] += 1
    pranks: Dict[int, Set[int]] = {}
    for s, ps in enumerate(seq_pages):
        r = smap[int(slots[s])][0]
        for p in ps:
            pranks.setdefault(int(p), set()).add(r)
    shared = {p for p, rs_s in pranks.items() if len(rs_s) > 1}
    if write_pages is not None and any(ws & shared for ws in write_pages):
        return None
    rlists: List[List[int]] = [[] for _ in range(n_i)]
    rseen: List[Set[int]] = [set() for _ in range(n_i)]
    for s, sl_raw in enumerate(slots):
        r = smap[int(sl_raw)][0]
        for p in seq_pages[s]:
            pi = int(p)
            if pi not in shared and pi not in rseen[r]:
                rseen[r].add(pi)
                rlists[r].append(pi)
    tp = max((len(rp) for rp in rlists), default=0)
    if tp < 1 and write_pages is not None:
        return None
    tail_pages, p0 = max(1, tp), len(shared)
    bucketed_local = bucket_direct_local_pages(max(tail_pages + p0 + 1, int(min_local_pages)), grain=grain)
    return _RsLayout(
        n_i, bucket, p0, tail_pages, int(kv_num_blocks), smap,
        rank_pages=rlists, prefix_pages=tuple(sorted(shared)), page_tokens=page_tokens,
        local_pages=bucketed_local,
    )


def _build_direct_layout(
    n: int, bucket: int, kv_num_blocks: int, page_tokens: int,
    seq_pages: Sequence[Sequence[int]], slots: Sequence[int], write_pages: Optional[Sequence[Set[int]]] = None,
    *, prev_layout: Optional[_RsLayout] = None, grain: int = 8, min_local_pages: int = 0,
) -> Optional[_RsLayout]:
    return build_direct_layout_bucketed(
        n, bucket, kv_num_blocks, page_tokens, seq_pages, slots, write_pages,
        prev_layout=prev_layout, grain=grain, min_local_pages=min_local_pages,
    )


def rs_form_compatible(
    layout: Optional[_RsLayout],
    slots: Sequence[int],
    bucket: int,
    n: int,
    required_local_pages: int,
) -> RsFormCheck:
    if layout is None:
        return RsFormCheck(False, "no_layout")
    if int(n) < 1 or layout.n != int(n) or int(bucket) < 1 or int(bucket) > layout.bucket or layout.bucket % int(n) != 0:
        return RsFormCheck(False, "bucket_mismatch")
    b_loc = layout.local_bucket
    seen_s: Set[int] = set()
    rank_cnt = [0] * layout.n
    for sl_raw in slots:
        sl = int(sl_raw)
        if sl in seen_s or sl not in layout.slot_map:
            return RsFormCheck(False, "missing_slot")
        seen_s.add(sl)
        r_s, j_s = layout.slot_map[sl]
        if not (0 <= r_s < layout.n) or not (1 <= j_s <= b_loc):
            return RsFormCheck(False, "bucket_mismatch")
        rank_cnt[r_s] += 1
        if rank_cnt[r_s] > b_loc:
            return RsFormCheck(False, "bucket_mismatch")
    if int(required_local_pages) > layout.local_pages:
        return RsFormCheck(False, "pages_overflow")
    return RsFormCheck(True, "ok")


def _rs_form_ok(
    cfg: Qwen38FlashNextConfig, batch: Any, q_all: Sequence[int], *, n: int, slots: Sequence[int], kv_num_blocks: int,
    page_tokens: int, layout: Optional[_RsLayout] = None, buckets: Sequence[int] = _BUCKETS, pps_grain: int = 64,
    prev_layout: Optional[_RsLayout] = None, page_bucket_grain: int = 8,
    min_local_pages: int = 0,
) -> Optional[Tuple[int, int, int, _RsLayout]]:
    num_seqs, n_i = len(batch.seq_lens), int(n)
    if n_i < 1 or num_seqs < 1 or len(slots) < num_seqs or len({int(q) for q in q_all}) != 1:
        return None
    q, bucket = int(q_all[0]), next((int(b) for b in sorted(buckets) if int(b) >= num_seqs), None)
    if q < 1 or bucket is None or bucket % n_i != 0 or bucket * q > _MAX_TOKS or (q > _MODE_SPLIT and batch.mode != "prefill"):
        return None
    pt, c, pad_page = int(page_tokens), int(cfg.indexer_compress_ratio), int(kv_num_blocks) - 1
    pps = _bucket_pps(max(1, -(-max(int(p) + q for p in batch.seq_lens) // pt)), pps_grain, kv_num_blocks)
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
    min_prev = min(int(p) for p in batch.seq_lens)
    if str(batch.mode) == "prefill" and min_prev == 0:
        return None
    raw_rs = [batch.block_tables[s][: min(len(batch.block_tables[s]), pps, max(1, -(-(int(batch.seq_lens[s]) + int(q_all[s])) // pt)))] for s in range(num_seqs)]
    seq_pages = [[int(p) for p in r if int(p) != pad_page] for r in raw_rs]
    if any(not ps_l for ps_l in seq_pages):
        return None
    write_pages = [{int(raw_rs[s][bi]) for bi in range(int(batch.seq_lens[s]) // pt, min((int(batch.seq_lens[s]) + int(q_all[s]) - 1) // pt + 1, len(raw_rs[s]))) if int(raw_rs[s][bi]) != pad_page} for s in range(num_seqs)]
    if layout is not None:
        if not layout._is_direct or any(int(slots[s]) not in layout.slot_map for s in range(num_seqs)):
            return None
        rp_need: List[Set[int]] = [set() for _ in range(n_i)]
        for s in range(num_seqs):
            r_s = layout.slot_map[int(slots[s])][0]
            for p in seq_pages[s]:
                if p not in layout._prefix_lut:
                    rp_need[r_s].add(p)
        req_lp = max((len(rp) for rp in rp_need), default=0) + layout.p0 + 1
        if not rs_form_compatible(layout, slots[:num_seqs], bucket, n_i, req_lp).compatible:
            return None
        bad_pages = any(
            any(p not in layout._rank_luts[layout.slot_map[int(slots[s])][0]] and p not in layout._prefix_lut for p in seq_pages[s])
            or any(wp not in layout._rank_luts[layout.slot_map[int(slots[s])][0]] for wp in write_pages[s])
            for s in range(num_seqs)
        )
        return None if bad_pages else (layout.bucket, q, pps, layout)
    dlay = build_direct_layout_bucketed(
        n_i, bucket, kv_num_blocks, pt, seq_pages, slots[:num_seqs], write_pages,
        prev_layout=prev_layout, grain=page_bucket_grain, min_local_pages=min_local_pages,
    )
    return None if dlay is None else (bucket, q, pps, dlay)


def _pack_rs_meta(
    layout: _RsLayout, q: int, pps: int, batch: Any, slots: Sequence[int], pad_page: int, *,
    store: Any = None, compress_ratio: int = 16, advance_store: bool = False,
) -> Any:
    np = _np()
    n, b_loc, num_seqs, pt, batch_rope = layout.n, layout.local_bucket, len(batch.seq_lens), layout.page_tokens, batch.rope_positions
    by_rank: List[List[int]] = [[] for _ in range(n)]
    if num_seqs > 0 and len(slots) >= num_seqs and all(int(slots[s]) in layout.slot_map for s in range(num_seqs)):
        for s in range(num_seqs):
            by_rank[layout.slot_map[int(slots[s])][0]].append(s)
        if any(len(rr) > b_loc for rr in by_rank):
            by_rank = [[s for s in range(r * b_loc, min((r + 1) * b_loc, num_seqs))] for r in range(n)]
    else:
        for r in range(n):
            by_rank[r] = list(range(r * b_loc, min((r + 1) * b_loc, num_seqs)))
    rows, per_seq_rope = [], []
    for r in range(n):
        seq_idxs = by_rank[r]
        if not seq_idxs:
            rows.append(_empty_meta(b_loc, q, pps, layout.local_scratch))
        else:
            rope_cols, open_cols, toks, pos_l = np.zeros((3, b_loc, q), np.int32), np.zeros((3, b_loc), np.int32), [], []
            for lane, s in enumerate(seq_idxs):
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
                b_loc, q, pps, toks, pos_l, [int(batch.seq_lens[s]) for s in seq_idxs],
                [layout.translate_row(r, batch.block_tables[s], pps, pad_page, active_pages=(None if pt is None else max(1, -(-(int(batch.seq_lens[s]) + q) // pt)))) for s in seq_idxs],
                [layout.slot_map[int(slots[s])][1] for s in seq_idxs], len(seq_idxs), layout.local_scratch,
                rope_positions=rope_cols.reshape(3, b_loc * q), open_blk_pos0=open_cols,
            ))
    if advance_store and store is not None:
        for s, sl, rp_s in per_seq_rope:
            store.advance_seq_rope_state(batch, s, sl, rp_s, compress_ratio=int(compress_ratio))
    return np.stack(rows, axis=0)


def _pack_ple(
    cfg: Qwen38FlashNextConfig, layers: Sequence[Any], ple_prefix: Any, batch: Any, slots: Sequence[int],
    bucket: int, q: int, n: int, *, on_device: bool, layout: Optional[_RsLayout] = None,
) -> Any:
    np = _np()
    ple_lyrs, dt, b_loc, rows = tuple(sorted(int(l) for l in cfg.ple_layers)), (np.int32 if on_device else np.float32), bucket // n, []
    if not ple_lyrs:
        return np.zeros((n, 1), dt)
    num_seqs = len(batch.seq_lens)
    rank_of_seq: Optional[List[Tuple[int, int]]] = None
    if layout is not None and num_seqs > 0 and len(slots) >= num_seqs and all(int(slots[s]) in layout.slot_map for s in range(num_seqs)):
        rcnt = [0] * n
        cand: List[Tuple[int, int]] = []
        ok_map = True
        for s in range(num_seqs):
            r_s = layout.slot_map[int(slots[s])][0]
            if not (0 <= r_s < n) or rcnt[r_s] >= b_loc:
                ok_map = False
                break
            cand.append((r_s, rcnt[r_s]))
            rcnt[r_s] += 1
        if ok_map and cand != [(s // b_loc, s % b_loc) for s in range(num_seqs)]:
            rank_of_seq = cand
    ple_toks = ple_batch_token_ids(batch, cfg.eos_token_id)
    for lyr in ple_lyrs:
        if (lkp := layers[lyr].ple_lookup) is None:
            raise RuntimeError(f"PLE layer {lyr} missing lookup")
        arr = (ple_mod.batch_ple_hash_ids if on_device else ple_mod.batch_ple_lookup)(lkp, ple_toks, batch.cu_q, batch.seq_lens, slots, ple_prefix)
        if rank_of_seq is not None:
            mat = np.full((bucket * q, int(arr.shape[1])), -1, np.int32) if on_device else np.zeros((bucket * q, int(arr.shape[1])), np.float32)
            for s, (r_s, lane_s) in enumerate(rank_of_seq):
                dst_lo = (r_s * b_loc + lane_s) * q
                mat[dst_lo : dst_lo + q] = arr[s * q : (s + 1) * q]
            arr = mat
        elif (pad := bucket * q - int(arr.shape[0])) > 0:
            arr = np.concatenate([arr, np.full((pad, int(arr.shape[1])), -1, np.int32) if on_device else np.zeros((pad, int(arr.shape[1])), np.float32)], axis=0)
        rows.append(np.asarray(arr, dt).reshape(n, b_loc * q, -1))
    return np.ascontiguousarray(np.stack(rows, axis=1), dtype=dt)


def _slot_rows_of(slot_map: Mapping[int, Tuple[int, int]], n: int, local_slots: Optional[int] = None) -> List[List[int]]:
    out = []
    for r in range(int(n)):
        inv = {j: g for g, (rr, j) in slot_map.items() if rr == r}
        out.append([inv[j] if j in inv else -1 for j in range(1, (max(inv, default=0) if local_slots is None else int(local_slots) - 1) + 1)])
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


def _gather_row_indices(layout: _RsLayout) -> List[List[int]]:
    out: List[List[int]] = []
    pad_tail = max(0, layout.local_pages - layout.tail_pages - layout.p0)
    pfx = list(layout.prefix_pages)
    for r in range(layout.n):
        rp = list(layout.rank_pages[r])
        row = rp + [-1] * max(0, layout.tail_pages - len(rp)) + pfx + [-1] * pad_tail
        out.append(row[: layout.local_pages])
    return out


def _unstack_row_indices(layout: _RsLayout) -> List[List[int]]:
    out: List[List[int]] = []
    for r in range(layout.n):
        rp = list(layout.rank_pages[r])
        row = rp + [-1] * max(0, layout.local_pages - len(rp))
        out.append(row[: layout.local_pages])
    return out


def _padded_slot_rows(slot_rows: Sequence[Sequence[int]], local_slots: int) -> List[List[int]]:
    out: List[List[int]] = []
    for r_rows in slot_rows:
        row = [-1] + [int(g) for g in r_rows]
        if len(row) < local_slots:
            row.extend([-1] * (local_slots - len(row)))
        out.append(row[:local_slots])
    return out


def _build_stacked_pools(
    pool_of: Callable[[str, int], Any], order: Dict[Tuple[str, int], int], layout: _RsLayout,
    slot_rows: Sequence[Sequence[int]], *, xp: Any, shard_put: Callable[[Any], Any], native: bool = False, jax_mod: Any = None,
    mesh: Any = None, shard_b: Any = None, store_by_kind: Optional[Mapping[str, Mapping[int, Any]]] = None,
) -> Dict[Tuple[str, int], Any]:
    if native and jax_mod is not None and mesh is not None and shard_b is not None:
        if store_by_kind is None:
            built_store: Dict[str, Dict[int, Any]] = {}
            for kind, layer in order:
                built_store.setdefault(kind, {})[int(layer)] = pool_of(kind, layer)
            store_map: Mapping[str, Mapping[int, Any]] = built_store
        else:
            store_map = store_by_kind
        return pool_sharding.build_resident_sharded_pools(
            jax_mod, mesh, shard_b, store_map, list(order),
            _gather_row_indices(layout), _padded_slot_rows(slot_rows, layout.local_slots), layout.kv_num_blocks - 1,
        )
    np = _np()
    t, stacked = layout.tail_pages, {}
    extra_z = max(0, layout.local_pages - t - layout.p0 - 1)
    for kind, layer in order:
        raw_pool = pool_of(kind, layer)
        src, mod = (raw_pool, xp) if native else (spmd_mesh.to_host_np(jax_mod, raw_pool), np)
        rest = tuple(int(d) for d in src.shape[1:])
        if kind in _PAGE_KINDS:
            pfx, z_tail, parts = _gather_rows(mod, src, layout.prefix_pages), mod.zeros((extra_z + 1,) + rest, dtype=src.dtype), []
            for r in range(layout.n):
                tr = _gather_rows(mod, src, layout.rank_pages[r])
                if int(tr.shape[0]) < t:
                    tr = mod.concatenate([tr, mod.zeros((t - int(tr.shape[0]),) + rest, dtype=src.dtype)], 0)
                parts.append(mod.concatenate([tr, pfx, z_tail], 0))
        else:
            z0 = mod.zeros(rest, dtype=src.dtype)
            parts = [mod.stack([z0] + [z0 if g < 0 else src[g] for g in slot_rows[r]] + [z0] * (layout.local_slots - 1 - len(slot_rows[r])), 0) for r in range(layout.n)]
        stacked[(kind, layer)] = shard_put(mod.stack(parts, axis=0))
    return stacked


def _unstack_pool_to_table(
    table: Dict[int, Any], layer: int, kind: str, stacked: Any, layout: _RsLayout,
    slot_rows: Sequence[Sequence[int]], *, put: Any, device: Any, jax_mod: Any = None,
    mesh: Any = None, native: bool = False,
) -> None:
    res_jax = jax_mod
    if res_jax is None and put is not None:
        import jax as res_jax
    if native and res_jax is not None and mesh is not None:
        pool_sharding.unstack_pool_to_store_on_device(
            res_jax, mesh, {(kind, int(layer)): stacked}, {kind: table},
            _unstack_row_indices(layout), _padded_slot_rows(slot_rows, layout.local_slots), layout.kv_num_blocks - 1,
        )
        return
    np = _np()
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


__all__ = [
    "BucketedPageGeometry", "RsFormCheck", "_BUCKETS", "_MAX_SCORE", "_MAX_TOKS", "_MODE_SPLIT",
    "_PAGE_KINDS", "_RS_AXIS", "_RsLayout", "_build_direct_layout", "_build_stacked_pools", "_empty_meta",
    "_gather_row_indices", "_meta_layout", "_pack_meta", "_pack_ple", "_pack_rs_meta", "_padded_slot_rows",
    "_pps_g", "_rs_form_ok", "_slot_rows_of", "_smalls", "_unstack_pool_to_table", "_unstack_row_indices",
    "bucket_direct_local_pages", "build_direct_layout_bucketed", "copy_pool_arrays", "rs_form_compatible",
    "runner_copy_blocks", "segment_rope_meta",
]
