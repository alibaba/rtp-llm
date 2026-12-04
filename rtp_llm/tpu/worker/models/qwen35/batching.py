# -*- coding: utf-8 -*-
"""Qwen3.5 DP/CP batch packing, request owner map, bucket selection, and mixed-batch permutation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import MODE_PREFILL
from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta, pd_wire as rt_pd
from rtp_llm.tpu.worker.runtime.async_spec_pipeline import PreEnqueueError
from rtp_llm.tpu.worker.models.qwen35.config import DEFAULT_DECODE_BUCKETS
from rtp_llm.tpu.worker.models.qwen35.pools import GdnStackStates, StackedGdnStates


class Q35KvPoolExhaustedError(PreEnqueueError, ValueError):
    pass

@dataclass
class DpPackedBatch:
    owners: List[int]
    orig_to_slot: List[int]
    token_ids: Any
    seq_lens: Any
    block_tables_local: Any
    bucket: int


class RequestOwnerMap:
    def __init__(self, num_ranks: int, pages_per_rank: int, *, allow_lru_evict: bool = True) -> None:
        self.num_ranks = max(1, int(num_ranks))
        self.pages_per_rank = max(1, int(pages_per_rank))
        self.allow_lru_evict = bool(allow_lru_evict)
        self._owners: Dict[Any, int] = {}
        self._key_blocks: Dict[Any, Set[int]] = {}
        self._rr = 0
        self._h2l: Dict[int, Dict[int, int]] = {r: {} for r in range(self.num_ranks)}
        self._lru: Dict[int, List[int]] = {r: [] for r in range(self.num_ranks)}
        self._l2h: Dict[int, Dict[int, int]] = {r: {} for r in range(self.num_ranks)}

    @staticmethod
    def key_for(block_table: Sequence[int], rid: Any = None) -> Any:
        if rid is not None:
            return ("rid", int(rid))
        if block_table and int(block_table[0]) > 0:
            return ("blk", int(block_table[0]))
        return ("anon", id(block_table))

    def owner_for(self, key: Any, preferred_rank: Optional[int] = None) -> int:
        if key in self._owners:
            return self._owners[key]
        r = (int(preferred_rank) % self.num_ranks) if preferred_rank is not None else (self._rr % self.num_ranks)
        if preferred_rank is None:
            self._rr += 1
        self._owners[key] = r
        return r

    def preferred_rank_for(self, block_table: Sequence[int]) -> Optional[int]:
        counts: Dict[int, int] = {}
        first_r: Optional[int] = None
        for b in block_table:
            r = self.rank_of_block(int(b))
            if r is not None:
                if first_r is None:
                    first_r = r
                counts[r] = (counts[r] if r in counts else 0) + 1
        if not counts:
            return None
        if len(counts) == 1:
            return first_r
        return max(counts, key=lambda r: (counts[r], self.pages_per_rank - len(self._h2l[r]), r == first_r))

    def _resolve_batch_owners(
        self,
        keys: Sequence[Any],
        block_tables: Optional[Sequence[Sequence[int]]] = None,
        *,
        max_per_rank: Optional[int] = None,
    ) -> Tuple[List[int], int, int]:
        if not keys:
            return [], 0, self._rr
        nr = self.num_ranks
        cap = int(max_per_rank) if max_per_rank is not None else len(keys)
        if cap < 1 or len(keys) > nr * cap:
            raise ValueError(
                f"DP batch size {len(keys)} exceeds capacity {nr * cap} (num_ranks={nr}, max_per_rank={cap})"
            )
        owners = [-1] * len(keys)
        cnt = [0] * nr
        rr = self._rr
        new_k: Dict[Any, int] = {}
        pending_free: List[Tuple[int, Any]] = []
        pending_overflow: List[Tuple[int, Any]] = []
        for i, k in enumerate(keys):
            if k in self._owners:
                r = int(self._owners[k]) % nr
                if cnt[r] < cap:
                    owners[i] = r
                    cnt[r] += 1
                else:
                    pending_overflow.append((i, k))
        for i, k in enumerate(keys):
            if k in self._owners:
                continue
            if k in new_k:
                r = new_k[k]
                if cnt[r] < cap:
                    owners[i] = r
                    cnt[r] += 1
                else:
                    pending_overflow.append((i, k))
                continue
            bt = block_tables[i] if (block_tables is not None and i < len(block_tables)) else ()
            cand = self.preferred_rank_for(bt)
            if cand is not None:
                r = int(cand) % nr
                if cnt[r] < cap:
                    owners[i] = r
                    cnt[r] += 1
                    new_k[k] = r
                else:
                    pending_overflow.append((i, k))
            else:
                pending_free.append((i, k))
        for i, k in pending_free:
            if k in new_k and cnt[new_k[k]] < cap:
                r = new_k[k]
            else:
                r = min(range(nr), key=lambda rank: (cnt[rank], (rank - rr) % nr))
                new_k[k] = r
                rr = (r + 1) % nr
            owners[i] = r
            cnt[r] += 1
        for i, _k in pending_overflow:
            r = min(range(nr), key=lambda rank: (cnt[rank], (rank - rr) % nr))
            owners[i] = r
            cnt[r] += 1
            rr = (r + 1) % nr
        return owners, max(cnt, default=0), rr

    def peek_owners(
        self,
        keys: Sequence[Any],
        block_tables: Optional[Sequence[Sequence[int]]] = None,
        *,
        max_per_rank: Optional[int] = None,
    ) -> Tuple[List[int], int]:
        owners, max_cnt, _ = self._resolve_batch_owners(keys, block_tables, max_per_rank=max_per_rank)
        return owners, max_cnt

    def rank_of_block(self, hp: int) -> Optional[int]:
        if int(hp) <= 0 or self.num_ranks <= 1:
            return None
        return next((r for r in range(self.num_ranks) if int(hp) in self._h2l[r]), None)

    def live_blocks(self) -> Set[int]:
        return {b for blks in self._key_blocks.values() for b in blks}

    def blocks_for_keys(self, keys: Sequence[Any]) -> Set[int]:
        out: Set[int] = set()
        for k in keys:
            if k in self._key_blocks:
                out.update(self._key_blocks[k])
        return out

    def release_key(self, key: Any) -> bool:
        self._key_blocks.pop(key, None)
        return self._owners.pop(key, None) is not None

    def local_page(self, rank: int, host_page: int, protected: Sequence[int] = ()) -> int:
        r, gp = int(rank) % self.num_ranks, int(host_page)
        if gp <= 0 or self.num_ranks <= 1:
            return max(0, gp)
        h2l, lru = self._h2l[r], self._lru[r]
        if gp in h2l:
            if gp in lru:
                lru.remove(gp)
            lru.append(gp)
            return h2l[gp]
        if len(h2l) < self.pages_per_rank:
            used = set(h2l.values())
            loc = next(p for p in range(1, self.pages_per_rank) if p not in used) if len(used) < self.pages_per_rank - 1 else 0
            if loc in self._l2h[r]:
                loc = next(p for p in range(self.pages_per_rank) if p not in used)
        else:
            if not self.allow_lru_evict:
                raise Q35KvPoolExhaustedError(
                    f"Rank {r} KV local page pool full (cap={self.pages_per_rank}) with allow_lru_evict=False; "
                    f"release_blocks required before allocating host_page={gp}"
                )
            prot_set = {int(p) for p in protected} | self.live_blocks()
            ev = next((x for x in lru if x not in prot_set), None)
            if ev is None:
                raise Q35KvPoolExhaustedError(f"Rank {r} KV local page pool exhausted (cap={self.pages_per_rank})")
            loc = h2l.pop(ev)
            lru.remove(ev)
        h2l[gp] = loc
        self._l2h[r][loc] = gp
        lru.append(gp)
        return loc

    def release_blocks(self, blocks: Sequence[int]) -> int:
        drop = {int(b) for b in blocks}
        cnt = 0
        for r in range(self.num_ranks):
            for b in drop:
                if b in self._h2l[r]:
                    self._l2h[r].pop(self._h2l[r].pop(b), None)
                    cnt += 1
                    if b in self._lru[r]:
                        self._lru[r].remove(b)
        return cnt

    def pack_dp_batch(
        self,
        keys: Sequence[Any],
        token_ids: Sequence[int],
        seq_lens: Sequence[int],
        block_tables: Sequence[Sequence[int]],
        _gdn: Any,
        _hid: Any,
        bucket: int,
        pps: int,
        *,
        kv_pool: Any = None,
        owners: Optional[Sequence[int]] = None,
        dp_sharded: bool = True,
    ) -> DpPackedBatch:
        import numpy as np

        bb = int(bucket)
        if dp_sharded and self.num_ranks > 1 and (bb < self.num_ranks or bb % self.num_ranks != 0):
            raise ValueError(f"DP bucket {bb} must be a positive multiple of num_ranks={self.num_ranks}")
        per_r = (max(1, bb // self.num_ranks) if dp_sharded else max(1, bb))
        if owners is None:
            owners_l, _, next_rr = self._resolve_batch_owners(keys, block_tables, max_per_rank=per_r)
        else:
            if len(owners) != len(keys):
                raise ValueError(f"DP owners length {len(owners)} != keys length {len(keys)}")
            owners_l = [int(r) for r in owners]
            next_rr = self._rr
        if not dp_sharded:
            if len(keys) > bb:
                raise ValueError(f"Decode batch {len(keys)} exceeds bucket {bb}")
            o2s = list(range(len(keys)))
        else:
            used = [0] * self.num_ranks
            o2s = []
            for r in owners_l:
                if r < 0 or r >= self.num_ranks:
                    raise ValueError(f"DP owner rank {r} out of range [0, {self.num_ranks})")
                if used[r] >= per_r:
                    raise ValueError(
                        f"DP rank {r} slot overflow: count={used[r] + 1} > per_rank={per_r} (bucket={bb}, num_ranks={self.num_ranks})"
                    )
                slot = r * per_r + used[r]
                if slot >= bb:
                    raise ValueError(f"DP slot {slot} >= bucket {bb} (rank={r}, used={used[r]}, per_rank={per_r})")
                used[r] += 1
                o2s.append(slot)
        if owners is not None:
            first_r: Dict[Any, int] = {}
            free_rr: Optional[int] = None
            ovf_rr: Optional[int] = None
            for i, k in enumerate(keys):
                r_i = owners_l[i]
                if k in self._owners:
                    if r_i != (int(self._owners[k]) % self.num_ranks):
                        ovf_rr = (r_i + 1) % self.num_ranks
                elif k in first_r:
                    if r_i != first_r[k]:
                        free_rr = (r_i + 1) % self.num_ranks
                else:
                    first_r[k] = r_i
                    bt_i = block_tables[i] if i < len(block_tables) else ()
                    pref = self.preferred_rank_for(bt_i)
                    if pref is None:
                        free_rr = (r_i + 1) % self.num_ranks
                    elif r_i != (int(pref) % self.num_ranks):
                        ovf_rr = (r_i + 1) % self.num_ranks
            if ovf_rr is not None:
                next_rr = ovf_rr
            elif free_rr is not None:
                next_rr = free_rr
        prot = {int(b) for row in block_tables for b in row if int(b) > 0}
        if kv_pool is not None:
            ensure_seq_blocks_on_owners(kv_pool, self, block_tables, owners_l, prot)
        tok = np.zeros((bb,), np.int32)
        sl = np.full((bb,), -1, np.int32)
        bt = np.full((bb, int(pps)), -1, np.int32)
        live_prot = prot | self.live_blocks()
        for i, r in enumerate(owners_l):
            slot = o2s[i]
            tok[slot] = int(token_ids[i])
            sl[slot] = int(seq_lens[i])
            row = block_tables[i] if i < len(block_tables) else ()
            for j, b in enumerate(row[: int(pps)]):
                bi = int(b)
                if bi == 0:
                    bt[slot, j] = 0
                elif bi > 0:
                    lp = self.local_page(r, bi, protected=live_prot)
                    bt[slot, j] = (r * self.pages_per_rank + lp) if (not dp_sharded and self.num_ranks > 1) else lp
        self._rr = next_rr
        for i, k in enumerate(keys):
            self._owners[k] = int(owners_l[i])
            row = block_tables[i] if i < len(block_tables) else ()
            self._key_blocks[k] = {int(b) for b in row if int(b) > 0}
        return DpPackedBatch(owners_l, o2s, tok, sl, bt, bb)


_MIGRATE_CACHE: Dict[Tuple[int, Any], Any] = {}


def ensure_seq_blocks_on_owners(
    kv_pool: Any,
    om: RequestOwnerMap,
    block_tables: Sequence[Sequence[int]],
    owners: Sequence[int],
    protected: Sequence[int] = (),
) -> int:
    if kv_pool is None or int(kv_pool.kv_shards) <= 1 or om.num_ranks <= 1 or not kv_pool._layers:
        return 0
    needed_on_rank: Dict[int, Set[int]] = {}
    pre_src: Dict[int, Tuple[int, int]] = {}
    pending: List[Tuple[int, int, int, int]] = []
    seen_dst: Set[Tuple[int, int]] = set()
    batch_prot = {int(b) for b in protected if int(b) > 0} | {
        int(b) for row in block_tables for b in row if int(b) > 0
    }
    prot_set = batch_prot | om.live_blocks()
    for i, r_dst in enumerate(owners):
        rd = int(r_dst) % om.num_ranks
        row = block_tables[i] if i < len(block_tables) else ()
        need_r = needed_on_rank.setdefault(rd, set())
        for b in row:
            bi = int(b)
            if bi <= 0:
                continue
            need_r.add(bi)
            if bi in om._h2l[rd] or (rd, bi) in seen_dst:
                continue
            src = pre_src[bi] if bi in pre_src else None
            if src is None:
                r_src = om.rank_of_block(bi)
                if r_src is None:
                    continue
                src = (r_src, om._h2l[r_src][bi])
                pre_src[bi] = src
            r_src, lp_src = src
            if r_src != rd:
                seen_dst.add((rd, bi))
                pending.append((r_src, lp_src, rd, bi))
    for rd, need_r in needed_on_rank.items():
        if len(need_r) > om.pages_per_rank:
            raise Q35KvPoolExhaustedError(
                f"Rank {rd} KV local page pool exhausted: needs {len(need_r)} > pages_per_rank={om.pages_per_rank}"
            )
    if not om.allow_lru_evict and kv_pool._layers:
        for rd, need_r in needed_on_rank.items():
            if (deficit := len(set(om._h2l[rd]) | need_r) - om.pages_per_rank) > 0:
                rebalance_rank_slots(kv_pool, om, rd, deficit, prot_set | need_r, reserved_by_rank=needed_on_rank)
                if (rem := len(set(om._h2l[rd]) | need_r) - om.pages_per_rank) > 0:
                    rebalance_rank_slots(kv_pool, om, rd, rem, batch_prot | need_r, reserved_by_rank=needed_on_rank)
    if not pending:
        return 0
    all_ranks = range(om.num_ranks)
    snap_h2l = {r: dict(om._h2l[r]) for r in all_ranks}
    snap_l2h = {r: dict(om._l2h[r]) for r in all_ranks}
    snap_lru = {r: list(om._lru[r]) for r in all_ranks}
    moves: List[Tuple[int, int, int, int]] = []
    moved_sources: List[Tuple[int, int]] = []
    seen_moved: Set[Tuple[int, int]] = set()
    used_swap_src: Set[Tuple[int, int]] = set()
    try:
        if not om.allow_lru_evict and kv_pool._layers:
            for rd, need_r in needed_on_rank.items():
                if (over := len(set(om._h2l[rd]) | need_r) - om.pages_per_rank) <= 0:
                    continue
                evac = [b for b in om._lru[rd] if b not in need_r and b not in prot_set]
                if len(evac) < over:
                    seen_ev = set(evac)
                    evac.extend(b for b in om._lru[rd] if b not in need_r and b not in batch_prot and b not in seen_ev)
                for r_src, lp_src, dst_r, bi in pending:
                    if over <= 0 or not evac:
                        break
                    src_need = needed_on_rank[r_src] if r_src in needed_on_rank else ()
                    if dst_r != rd or bi in src_need or (r_src, bi) in used_swap_src:
                        continue
                    b_ev = evac.pop(0)
                    lp_ev = om._h2l[rd].pop(b_ev)
                    om._l2h[rd].pop(lp_ev, None)
                    if b_ev in om._lru[rd]:
                        om._lru[rd].remove(b_ev)
                    om._h2l[rd][bi], om._l2h[rd][lp_ev] = lp_ev, bi
                    om._lru[rd].append(bi)
                    om._h2l[r_src].pop(bi, None)
                    om._h2l[r_src][b_ev], om._l2h[r_src][lp_src] = lp_src, b_ev
                    if bi in om._lru[r_src]:
                        om._lru[r_src].remove(bi)
                    om._lru[r_src].append(b_ev)
                    moves.append((r_src, lp_src, rd, lp_ev))
                    moves.append((rd, lp_ev, r_src, lp_src))
                    used_swap_src.add((r_src, bi))
                    over -= 1
        for r_src, lp_src, rd, bi in pending:
            if (r_src, bi) in used_swap_src and bi in om._h2l[rd]:
                continue
            lp_dst = om.local_page(rd, bi, protected=prot_set)
            moves.append((r_src, lp_src, rd, lp_dst))
            if (r_src, bi) not in seen_moved:
                seen_moved.add((r_src, bi))
                moved_sources.append((r_src, bi))
    except Exception:
        for r in all_ranks:
            om._h2l[r], om._l2h[r], om._lru[r] = snap_h2l[r], snap_l2h[r], snap_lru[r]
        raise
    if not kv_pool._layers:
        return 0
    migrate_kv_slots(kv_pool, moves)
    for r_src, bi in moved_sources:
        if bi not in (needed_on_rank[r_src] if r_src in needed_on_rank else ()):
            lp = om._h2l[r_src].pop(bi, None)
            if lp is not None:
                om._l2h[r_src].pop(lp, None)
            if bi in om._lru[r_src]:
                om._lru[r_src].remove(bi)
    return len(moves)


def migrate_kv_slots(kv_pool: Any, moves: Sequence[Tuple[int, int, int, int]]) -> None:
    if not moves or kv_pool is None or not kv_pool._layers:
        return
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    fn = _get_kv_migrate_fn(jax, kv_pool)
    n_moves = len(moves)
    cap = max(16, 1 << (n_moves - 1).bit_length())
    rep = NamedSharding(kv_pool.decode_mesh, P())
    sr_np = np.zeros((cap,), np.int32)
    sp_np = np.zeros((cap,), np.int32)
    dr_np = np.zeros((cap,), np.int32)
    dp_np = np.full((cap,), int(kv_pool.pages_per_rank), np.int32)
    sr_np[:n_moves] = [m[0] for m in moves]
    sp_np[:n_moves] = [m[1] for m in moves]
    dr_np[:n_moves] = [m[2] for m in moves]
    dp_np[:n_moves] = [m[3] for m in moves]
    sr, sp, dr, dp = (jax.device_put(x, rep) for x in (sr_np, sp_np, dr_np, dp_np))
    for li in range(len(kv_pool._layers)):
        kv_pool.replace_layer(li, fn(kv_pool._layers[li], sr, sp, dr, dp))


def rebalance_rank_slots(
    kv_pool: Any, om: RequestOwnerMap, target_r: int, deficit: int, blocked: Set[int],
    *, max_cap: Optional[int] = None, reserved_by_rank: Optional[Mapping[int, Set[int]]] = None,
) -> int:
    if deficit <= 0 or kv_pool is None or not kv_pool._layers or om.num_ranks <= 1:
        return 0
    cap_r = min(int(om.pages_per_rank), int(max_cap) if max_cap is not None else int(om.pages_per_rank))
    cands = [b for b in om._lru[target_r] if b not in blocked and b in om._h2l[target_r]]
    for b in list(om._h2l[target_r]):
        if len(cands) >= deficit:
            break
        if b not in blocked and b not in cands:
            cands.append(b)
    if not cands:
        return 0
    all_r = range(om.num_ranks)
    eff_used = (lambda r: len(om._h2l[r].keys() | reserved_by_rank[r]) if (reserved_by_rank is not None and r in reserved_by_rank) else len(om._h2l[r]))
    snap_h2l = {r: dict(om._h2l[r]) for r in all_r}
    snap_l2h = {r: dict(om._l2h[r]) for r in all_r}
    snap_lru = {r: list(om._lru[r]) for r in all_r}
    moves: List[Tuple[int, int, int, int]] = []
    moved: List[int] = []
    try:
        for bi in cands[:deficit]:
            dst = max(
                (r for r in all_r if r != target_r and eff_used(r) < cap_r),
                key=lambda r: (cap_r - eff_used(r), -r),
                default=-1,
            )
            if dst < 0:
                break
            lp_src = om._h2l[target_r][bi]
            lp_dst = om.local_page(dst, bi, protected=blocked)
            moves.append((target_r, lp_src, dst, lp_dst))
            moved.append(bi)
    except Exception:
        for r in all_r:
            om._h2l[r], om._l2h[r], om._lru[r] = snap_h2l[r], snap_l2h[r], snap_lru[r]
        raise
    if not moves:
        return 0
    migrate_kv_slots(kv_pool, moves)
    for bi in moved:
        lp = om._h2l[target_r].pop(bi, None)
        if lp is not None:
            om._l2h[target_r].pop(lp, None)
        if bi in om._lru[target_r]:
            om._lru[target_r].remove(bi)
    return len(moved)


def _get_kv_migrate_fn(jax: Any, kv_pool: Any) -> Any:
    ks, ppr = int(kv_pool.kv_shards), int(kv_pool.pages_per_rank)
    ps, da = int(kv_pool.local_shape[1]), int(kv_pool.local_shape[4])
    l0 = kv_pool._layers[0]
    orig_sh, out_sh = tuple(int(d) for d in l0.shape), l0.sharding
    ck = (id(jax), orig_sh, ks, ppr, ps, da, out_sh)
    if (fn := _MIGRATE_CACHE[ck] if ck in _MIGRATE_CACHE else None) is None:
        def _mig(a: Any, sr: Any, sp: Any, dr: Any, dp: Any) -> Any:
            r5 = a.reshape(ks, ppr, ps, -1, da)
            return r5.at[dr, dp].set(r5[sr, sp], mode="drop").reshape(orig_sh)
        fn = jax.jit(_mig, donate_argnums=(0,), out_shardings=out_sh)
        if len(_MIGRATE_CACHE) < 32:
            _MIGRATE_CACHE[ck] = fn
    return fn


def prewarm_kv_migrate(kv_pool: Any) -> None:
    if kv_pool is None or not kv_pool._layers or int(kv_pool.kv_shards) <= 1:
        return
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    fn = _get_kv_migrate_fn(jax, kv_pool)
    rep = NamedSharding(kv_pool.decode_mesh, P())
    ppr = int(kv_pool.pages_per_rank)
    max_cap = max(16, 1 << (max(1, ppr) - 1).bit_length())
    out0 = kv_pool._layers[0]
    for cap in (c for c in (16, 32, 64, 128) if c <= max_cap):
        z = jax.device_put(np.zeros((cap,), np.int32), rep)
        dp_drop = jax.device_put(np.full((cap,), ppr, np.int32), rep)
        out0 = fn(out0, z, z, z, dp_drop)
    kv_pool.replace_layer(0, out0)
    jax.block_until_ready(out0)


def sync_kv_block_locs(
    om: RequestOwnerMap,
    block_tables: Sequence[Sequence[int]],
    keys: Sequence[Any],
    pps: int,
    n_seqs: int,
    *,
    kv_pool: Any = None,
    stripe_cp: bool = False,
) -> Tuple[List[int], Any]:
    import numpy as np

    prot = {int(b) for row in block_tables for b in row if int(b) > 0}
    live_prot = prot | om.live_blocks()
    owners = [
        om.owner_for(
            keys[i],
            next(
                (om.rank_of_block(b) for b in (block_tables[i] if i < len(block_tables) else ()) if om.rank_of_block(b) is not None),
                None,
            ),
        )
        for i in range(n_seqs)
    ]
    for i in range(n_seqs):
        row_k = block_tables[i] if i < len(block_tables) else ()
        om._key_blocks[keys[i]] = {int(b) for b in row_k if int(b) > 0}
    if stripe_cp and om.num_ranks > 1:
        bt = np.full((n_seqs, int(pps)), -1, np.int32)
        for i in range(n_seqs):
            row = block_tables[i] if i < len(block_tables) else ()
            for j, b in enumerate(row[: int(pps)]):
                bi = int(b)
                if bi < 0:
                    continue
                if bi == 0:
                    bt[i, j] = 0
                    continue
                r_ex = om.rank_of_block(bi)
                r_blk = r_ex if r_ex is not None else (((bi - 1) % om.num_ranks) if bi > 0 else (j % om.num_ranks))
                lp = om.local_page(r_blk, bi, protected=live_prot)
                bt[i, j] = r_blk * om.pages_per_rank + lp
        return owners, bt
    if kv_pool is not None:
        ensure_seq_blocks_on_owners(kv_pool, om, block_tables, owners, prot)
    bt = np.full((n_seqs, int(pps)), -1, np.int32)
    for i in range(n_seqs):
        row = block_tables[i] if i < len(block_tables) else ()
        for j, b in enumerate(row[: int(pps)]):
            if int(b) >= 0:
                bt[i, j] = om.local_page(owners[i], int(b), protected=live_prot)
    return owners, bt


def resolve_decode_buckets(cfg_map: Optional[Mapping[str, Any]], *, dp_size: int = 1) -> Tuple[int, ...]:
    raw = cfg_map["decode_buckets"] if (cfg_map is not None and "decode_buckets" in cfg_map) else None
    base = tuple(sorted(set(rt_meta.positive_buckets(raw, "decode_buckets") if raw is not None else DEFAULT_DECODE_BUCKETS)))
    dp = max(1, int(dp_size))
    if dp == 1:
        return base
    aligned = {b for b in base if b >= dp and b % dp == 0} | {dp * k for k in (1, 2, 4, 8) if dp * k <= max(64, max(base))}
    return tuple(sorted(aligned) or (dp,))


def decode_jit_enabled(cfg_map: Optional[Mapping[str, Any]] = None) -> bool:
    return bool(rt_meta.resolve_flag(cfg_map, "decode_jit", default=True, env_key="TPU_QWEN35_DECODE_JIT").value)


def decode_bucket_of(n_reqs: int, buckets: Sequence[int]) -> int:
    return rt_meta.pick_bucket(int(n_reqs), buckets, label="decode")


def pages_per_seq_bucket_of(max_pages: int, max_cap: int = 256) -> int:
    m = max(1, int(max_pages))
    if m > int(max_cap):
        raise ValueError(f"max_pages={m} exceeds max_cap={int(max_cap)}")
    return min(int(max_cap), max(1 << (m - 1).bit_length(), m))


def resolve_fixed_pages_per_seq(
    cfg: Any,
    pages_per_rank: int,
    page_tokens: int,
    cfg_map: Optional[Mapping[str, Any]] = None,
) -> int:
    if cfg_map is not None:
        for key in ("pages_per_seq", "decode_pages_per_seq"):
            if key in cfg_map and cfg_map[key] is not None and int(cfg_map[key]) > 0:
                return int(cfg_map[key])
    ps = max(1, int(page_tokens))
    max_pos_pages = max(1, (int(cfg.max_position_embeddings) + ps - 1) // ps)
    return max(1, min(max(1, int(pages_per_rank)), max_pos_pages))


def select_dp_batch_plan(
    om: RequestOwnerMap,
    keys: Sequence[Any],
    dp_size: int,
    cfg_map: Optional[Mapping[str, Any]] = None,
    *,
    block_tables: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[int, List[int]]:
    dp = max(1, int(dp_size))
    buckets = resolve_decode_buckets(cfg_map, dp_size=dp)
    if not keys:
        return decode_bucket_of(0, buckets), []
    decode_bucket_of(len(keys), buckets)
    max_per_r = max(1, max(buckets) // max(1, dp, om.num_ranks))
    owners, max_cnt = om.peek_owners(keys, block_tables, max_per_rank=max_per_r)
    need = max(len(keys), max_cnt * dp)
    return decode_bucket_of(need, buckets), owners


def select_dp_batch_bucket(
    om: RequestOwnerMap,
    keys: Sequence[Any],
    dp_size: int,
    cfg_map: Optional[Mapping[str, Any]] = None,
    *,
    block_tables: Optional[Sequence[Sequence[int]]] = None,
) -> int:
    return select_dp_batch_plan(om, keys, dp_size, cfg_map, block_tables=block_tables)[0]


@dataclass(frozen=True)
class MixedBatchPlan:
    is_mixed: bool
    n_decode: int
    n_prefill: int
    already_canonical: bool
    perm: Tuple[int, ...]
    inv_perm: Tuple[int, ...]
    canon_seq_lens: List[int]
    canon_cu_q: List[int]
    canon_block_tables: List[List[int]]
    canon_seq_keys: Optional[List[Any]] = None


def resolve_mixed_batch_plan(
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    *,
    mode: Optional[str] = None,
    seq_keys: Optional[Sequence[Any]] = None,
) -> MixedBatchPlan:
    n = len(seq_lens)
    q_lens = [int(cu_q[i + 1]) - int(cu_q[i]) for i in range(n)]
    if mode == MODE_PREFILL:
        dec: List[int] = []
        pre = list(range(n))
    else:
        dec = [i for i in range(n) if int(seq_lens[i]) > 0 and q_lens[i] == 1]
        pre = [i for i in range(n) if not (int(seq_lens[i]) > 0 and q_lens[i] == 1)]
    perm = tuple(dec + pre)
    inv = [0] * n
    c_cu = [0]
    for p_new, p_old in enumerate(perm):
        inv[p_old] = p_new
        c_cu.append(c_cu[-1] + q_lens[p_old])
    return MixedBatchPlan(
        bool(dec and pre),
        len(dec),
        len(pre),
        perm == tuple(range(n)),
        perm,
        tuple(inv),
        [int(seq_lens[i]) for i in perm],
        c_cu,
        [list(block_tables[i]) for i in perm],
        None if seq_keys is None else [seq_keys[i] for i in perm],
    )


def _perm_tok_idx(plan: MixedBatchPlan) -> List[int]:
    q_o = [0] * len(plan.perm)
    cu = [0]
    for ci, oi in enumerate(plan.perm):
        q_o[oi] = plan.canon_cu_q[ci + 1] - plan.canon_cu_q[ci]
    for q in q_o:
        cu.append(cu[-1] + q)
    return [k for i in plan.perm for k in range(cu[i], cu[i + 1])]


def _gather_gdn_state(st: Any, order: Sequence[int]) -> Any:
    if st is None or st.num_layers <= 0:
        return st
    if st._is_spmd_stacked:
        return StackedGdnStates(
            st.num_seqs, st.num_layers, st.conv_stack, st.rec_stack, st.n_phys_layers, [st.rows[i] for i in order], st.dp_size
        )
    import numpy as np

    ns = GdnStackStates.fresh(st.num_seqs, st.num_layers)
    ix = np.asarray(order, np.int32)
    for li in range(st.num_layers):
        ns.conv[li] = None if st.conv[li] is None else st.conv[li][ix]
        ns.recurrent[li] = None if st.recurrent[li] is None else st.recurrent[li][ix]
    return ns


def permute_mixed_inputs(plan: MixedBatchPlan, token_ids: Any, gdn_states: Any, hidden_in: Any) -> Tuple[Any, Any, Any]:
    if plan.already_canonical:
        return token_ids, gdn_states, hidden_in
    import numpy as np

    idx = _perm_tok_idx(plan)
    idx_a = np.asarray(idx, np.int32)
    tok_out = [token_ids[k] for k in idx] if type(token_ids) in (list, tuple) else token_ids[idx_a]
    hid_out = None if hidden_in is None else hidden_in[idx_a]
    return tok_out, _gather_gdn_state(gdn_states, plan.perm), hid_out


def permute_mrope_positions(plan: MixedBatchPlan, mrope_positions: Any) -> Any:
    if mrope_positions is None or plan.already_canonical:
        return mrope_positions
    idx = _perm_tok_idx(plan)
    if rt_pd.is_jax_array(mrope_positions):
        import jax
        from rtp_llm.tpu.worker.runtime import spmd_mesh as rt_mesh

        return rt_mesh.to_host_np(jax, mrope_positions)[:, idx]
    import numpy as np

    return np.asarray(mrope_positions)[:, idx]


@dataclass
class SpmdForwardOutput:
    hidden: Any
    gdn_states: Any
    logits: Any = None
    pre_norm_hidden: Any = None
    hidden_bf16_bucket: Any = None
    pre_norm_bf16_bucket: Any = None
    real_seqs: int = 0
    real_tokens: int = 0
    page_taps: Any = None
    is_last_only: bool = False


def unpermute_mixed_output(plan: MixedBatchPlan, out: SpmdForwardOutput) -> SpmdForwardOutput:
    if plan.already_canonical:
        return out
    import numpy as np
    from rtp_llm.tpu.worker.runtime import spmd_mesh as rt_mesh

    n_tok = int(plan.canon_cu_q[-1])
    inv_tok = [
        k
        for oi in range(len(plan.perm))
        for k in range(plan.canon_cu_q[plan.inv_perm[oi]], plan.canon_cu_q[plan.inv_perm[oi] + 1])
    ]

    def _gather_host(x: Any, base_idx: List[int], n_real: int) -> Any:
        if x is None:
            return None
        full_idx = base_idx if int(x.shape[0]) == n_real else (base_idx + list(range(n_real, int(x.shape[0]))))
        if rt_pd.is_jax_array(x):
            import jax

            arr = rt_mesh.to_host_np(jax, x)
        else:
            arr = np.asarray(x)
        return np.ascontiguousarray(arr[full_idx])

    if out.is_last_only:
        n_seq = len(plan.inv_perm)
        inv_seq = list(plan.inv_perm)
        return SpmdForwardOutput(
            _gather_host(out.hidden, inv_seq, n_seq),
            _gather_gdn_state(out.gdn_states, plan.inv_perm),
            _gather_host(out.logits, inv_seq, n_seq),
            _gather_host(out.pre_norm_hidden, inv_seq, n_seq),
            _gather_host(out.hidden_bf16_bucket, inv_tok, n_tok),
            _gather_host(out.pre_norm_bf16_bucket, inv_tok, n_tok),
            out.real_seqs,
            out.real_tokens,
            out.page_taps,
            True,
        )

    return SpmdForwardOutput(
        _gather_host(out.hidden, inv_tok, n_tok),
        _gather_gdn_state(out.gdn_states, plan.inv_perm),
        _gather_host(out.logits, inv_tok, n_tok),
        _gather_host(out.pre_norm_hidden, inv_tok, n_tok),
        _gather_host(out.hidden_bf16_bucket, inv_tok, n_tok),
        _gather_host(out.pre_norm_bf16_bucket, inv_tok, n_tok),
        out.real_seqs,
        out.real_tokens,
        out.page_taps,
        False,
    )


