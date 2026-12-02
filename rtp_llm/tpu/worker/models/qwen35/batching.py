# -*- coding: utf-8 -*-
"""Qwen3.5 DP/CP batch packing, request owner map, bucket selection, and mixed-batch permutation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import MODE_PREFILL
from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta, pd_wire as rt_pd
from rtp_llm.tpu.worker.models.qwen35.config import DEFAULT_DECODE_BUCKETS
from rtp_llm.tpu.worker.models.qwen35.pools import GdnStackStates, StackedGdnStates

@dataclass
class DpPackedBatch:
    owners: List[int]
    orig_to_slot: List[int]
    token_ids: Any
    seq_lens: Any
    block_tables_local: Any
    bucket: int


class RequestOwnerMap:
    def __init__(self, num_ranks: int, pages_per_rank: int) -> None:
        self.num_ranks = max(1, int(num_ranks))
        self.pages_per_rank = max(1, int(pages_per_rank))
        self._owners: Dict[Any, int] = {}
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

    def peek_owners(self, keys: Sequence[Any]) -> Tuple[List[int], int]:
        owners: List[int] = []
        rr = self._rr
        new_k: Dict[Any, int] = {}
        cnt = [0] * self.num_ranks
        for k in keys:
            if k in self._owners:
                r = self._owners[k]
            elif k in new_k:
                r = new_k[k]
            else:
                r = new_k[k] = rr % self.num_ranks
                rr += 1
            owners.append(r)
            cnt[r] += 1
        return owners, max(cnt, default=0)

    def rank_of_block(self, hp: int) -> Optional[int]:
        if int(hp) <= 0 or self.num_ranks <= 1:
            return None
        return next((r for r in range(self.num_ranks) if int(hp) in self._h2l[r]), None)

    def release_key(self, key: Any) -> bool:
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
            prot_set = {int(p) for p in protected}
            ev = next((x for x in lru if x not in prot_set), None)
            if ev is None:
                raise ValueError(f"Rank {r} KV local page pool exhausted (cap={self.pages_per_rank})")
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
    ) -> DpPackedBatch:
        import numpy as np

        bb = int(bucket)
        per_r = max(1, bb // self.num_ranks)
        owners = [
            self.owner_for(keys[i], next((self.rank_of_block(b) for b in block_tables[i] if self.rank_of_block(b) is not None), None))
            for i in range(len(keys))
        ]
        used = [0] * self.num_ranks
        o2s: List[int] = []
        prot = {int(b) for row in block_tables for b in row if int(b) > 0}
        tok = np.zeros((bb,), np.int32)
        sl = np.full((bb,), -1, np.int32)
        bt = np.full((bb, int(pps)), -1, np.int32)
        for i, r in enumerate(owners):
            slot = r * per_r + used[r]
            used[r] += 1
            o2s.append(slot)
            tok[slot] = int(token_ids[i])
            sl[slot] = int(seq_lens[i])
            for j, b in enumerate(block_tables[i][: int(pps)]):
                bt[slot, j] = self.local_page(r, int(b), protected=prot)
        return DpPackedBatch(owners, o2s, tok, sl, bt, bb)


def sync_kv_block_locs(
    om: RequestOwnerMap, block_tables: Sequence[Sequence[int]], keys: Sequence[Any], pps: int, n_seqs: int
) -> Tuple[List[int], Any]:
    import numpy as np

    prot = {int(b) for row in block_tables for b in row if int(b) > 0}
    owners = [om.owner_for(keys[i]) for i in range(n_seqs)]
    bt = np.zeros((n_seqs, int(pps)), np.int32)
    for i in range(n_seqs):
        for j, b in enumerate(block_tables[i][: int(pps)]):
            bt[i, j] = om.local_page(owners[i], int(b), protected=prot)
    return owners, bt


def resolve_decode_buckets(cfg_map: Optional[Mapping[str, Any]], *, dp_size: int = 1) -> Tuple[int, ...]:
    raw = None if not cfg_map else cfg_map.get("decode_buckets")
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
    return min(max_cap, max(1 << (m - 1).bit_length(), m))


def select_dp_batch_bucket(
    om: RequestOwnerMap, keys: Sequence[Any], dp_size: int, cfg_map: Optional[Mapping[str, Any]] = None
) -> int:
    need = max(len(keys), om.peek_owners(keys)[1] * max(1, int(dp_size)))
    return decode_bucket_of(need, resolve_decode_buckets(cfg_map, dp_size=dp_size))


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
        import jax.numpy as jnp

        return mrope_positions[:, jnp.asarray(idx, jnp.int32)]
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


def unpermute_mixed_output(plan: MixedBatchPlan, out: SpmdForwardOutput) -> SpmdForwardOutput:
    if plan.already_canonical:
        return out
    import numpy as np

    n_tok = int(plan.canon_cu_q[-1])
    inv_t = [
        k
        for oi in range(len(plan.perm))
        for k in range(plan.canon_cu_q[plan.inv_perm[oi]], plan.canon_cu_q[plan.inv_perm[oi] + 1])
    ]

    def _unp(x: Any, tail: bool = False) -> Any:
        if x is None:
            return None
        if rt_pd.is_jax_array(x):
            import jax.numpy as jnp

            h = x[:n_tok][jnp.asarray(inv_t, jnp.int32)]
            return h if not tail or int(x.shape[0]) == n_tok else jnp.concatenate([h, x[n_tok:]], 0)
        a = np.asarray(x)
        h = a[:n_tok][inv_t]
        return h if not tail or a.shape[0] == n_tok else np.concatenate([h, a[n_tok:]], 0)

    return SpmdForwardOutput(
        _unp(out.hidden),
        _gather_gdn_state(out.gdn_states, plan.inv_perm),
        _unp(out.logits),
        _unp(out.pre_norm_hidden),
        _unp(out.hidden_bf16_bucket, True),
        _unp(out.pre_norm_bf16_bucket, True),
        out.real_seqs,
        out.real_tokens,
    )


