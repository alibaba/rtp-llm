# -*- coding: utf-8 -*-
"""Qwen3.5 stateless DP/CP batch packing, bucket selection, and mixed-batch permutation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import MODE_PREFILL
from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta, pd_wire as rt_pd, spmd_mesh as rt_mesh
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


def select_dp_batch_ranks(
    block_tables: Sequence[Sequence[int]],
    seq_lens: Sequence[int],
    q_lens: Sequence[int],
    page_size: int,
    dp_size: int,
    pages_per_rank: int,
    cfg_map: Optional[Mapping[str, Any]] = None,
    *,
    num_blocks: Optional[int] = None,
) -> Tuple[int, List[int]]:
    dp = max(1, int(dp_size))
    buckets = resolve_decode_buckets(cfg_map, dp_size=dp)
    n_s = len(seq_lens)
    if not n_s:
        return decode_bucket_of(0, buckets), []
    cap_b = int(num_blocks) if num_blocks is not None else dp * max(1, int(pages_per_rank))
    ranks = rt_mesh.resolve_dp_seq_ranks(
        block_tables,
        seq_lens,
        q_lens,
        page_size,
        dp,
        pages_per_rank,
        num_blocks=cap_b,
        exc_type=Q35KvPoolExhaustedError,
    )
    max_cnt = max((ranks.count(r) for r in range(dp)), default=0) if dp > 1 else n_s
    need = max(n_s, max_cnt * dp) if dp > 1 else n_s
    if buckets and need > max(buckets):
        raise Q35KvPoolExhaustedError(
            f"DP batch need={need} (max_per_rank={max_cnt}, dp={dp}) exceeds max bucket {max(buckets)}"
        )
    return decode_bucket_of(need, buckets), ranks


def pack_dp_batch_stateless(
    token_ids: Sequence[int],
    seq_lens: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    bucket: int,
    pps: int,
    *,
    num_ranks: int,
    pages_per_rank: int,
    page_size: int,
    dp_sharded: bool = True,
    num_blocks: Optional[int] = None,
    owners: Optional[Sequence[int]] = None,
) -> DpPackedBatch:
    import numpy as np

    bb = int(bucket)
    nr = max(1, int(num_ranks))
    ppr = max(1, int(pages_per_rank))
    ps = max(1, int(page_size))
    n_s = len(seq_lens)
    cap_b = int(num_blocks) if num_blocks is not None else nr * ppr
    if dp_sharded and nr > 1 and (bb < nr or bb % nr != 0):
        raise Q35KvPoolExhaustedError(f"DP bucket {bb} must be a positive multiple of num_ranks={nr}")
    per_r = max(1, bb // nr) if dp_sharded else max(1, bb)
    if owners is None:
        owners_l = (
            rt_mesh.resolve_dp_seq_ranks(
                block_tables,
                seq_lens,
                [1] * n_s,
                ps,
                nr,
                ppr,
                num_blocks=cap_b,
                exc_type=Q35KvPoolExhaustedError,
            )
            if n_s
            else []
        )
    else:
        if len(owners) != n_s:
            raise ValueError(f"DP owners length {len(owners)} != seqs length {n_s}")
        owners_l = [int(r) for r in owners]
    if not dp_sharded:
        if n_s > bb:
            raise Q35KvPoolExhaustedError(f"Decode batch {n_s} exceeds bucket {bb}")
        o2s = list(range(n_s))
    else:
        used = [0] * nr
        o2s = []
        for r in owners_l:
            if r < 0 or r >= nr:
                raise Q35KvPoolExhaustedError(f"DP owner rank {r} out of range [0, {nr})")
            if used[r] >= per_r:
                raise Q35KvPoolExhaustedError(
                    f"DP rank {r} slot overflow: count={used[r] + 1} > per_rank={per_r} (bucket={bb}, num_ranks={nr})"
                )
            o2s.append(r * per_r + used[r])
            used[r] += 1
    tok = np.zeros((bb,), np.int32)
    sl = np.full((bb,), -1, np.int32)
    bt = np.full((bb, int(pps)), -1, np.int32)
    for i, r in enumerate(owners_l):
        slot = o2s[i]
        tok[slot] = int(token_ids[i])
        sl[slot] = int(seq_lens[i])
        row = block_tables[i] if i < len(block_tables) else ()
        active_end = max(0, (int(seq_lens[i]) + 1 + ps - 1) // ps)
        if active_end > int(pps) or (len(row) > int(pps) and any(int(b) >= 0 for b in row[int(pps) : active_end])):
            raise Q35KvPoolExhaustedError(
                f"Decode seq {i} active pages {active_end} exceeds pages_per_seq={int(pps)}"
            )
        for j, b_raw in enumerate(row[: int(pps)]):
            bi = int(b_raw)
            if bi < 0:
                continue
            if active_end > 0 and j >= active_end:
                continue
            if bi >= cap_b:
                raise Q35KvPoolExhaustedError(f"Decode seq {i} block_id {bi} out of range [0, {cap_b})")
            bt[slot, j] = (bi % ppr) if (dp_sharded and nr > 1) else bi
    return DpPackedBatch(owners_l, o2s, tok, sl, bt, bb)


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


_MIXED_GATHER_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _idx_sharding_for(jax: Any, sh: Any) -> Any:
    from jax.sharding import NamedSharding, PartitionSpec as P

    if sh is not None and "mesh" in dir(sh):
        return NamedSharding(sh.mesh, P())
    return sh


def _get_mixed_gather_jit(jax: Any, shape: Tuple[int, ...], dtype: Any, sh: Any, *, axis: int = 0) -> Any:
    ck = (id(jax), tuple(int(d) for d in shape), dtype, sh, int(axis))
    fn = _MIXED_GATHER_CACHE[ck] if ck in _MIXED_GATHER_CACHE else None
    if fn is None:
        if axis == 0:
            fn = jax.jit(lambda a, ix: a[ix], out_shardings=sh) if sh is not None else jax.jit(lambda a, ix: a[ix])
        else:
            fn = jax.jit(lambda a, ix: a[:, ix], out_shardings=sh) if sh is not None else jax.jit(lambda a, ix: a[:, ix])
        if len(_MIXED_GATHER_CACHE) < 256:
            _MIXED_GATHER_CACHE[ck] = fn
    return fn


def prewarm_mixed_gather_for_sds(jax: Any, sds_a: Any, *, axis: int = 0) -> None:
    if sds_a is None:
        return
    import jax.numpy as jnp

    shp = tuple(int(d) for d in sds_a.shape)
    sh = sds_a.sharding if "sharding" in dir(sds_a) else None
    idx_sh = _idx_sharding_for(jax, sh)
    sds_ix = jax.ShapeDtypeStruct((shp[int(axis)],), jnp.int32, sharding=idx_sh)
    fn = _get_mixed_gather_jit(jax, shp, sds_a.dtype, sh, axis=axis)
    fn.lower(sds_a, sds_ix).compile()


def _gather_bucketed_jax(jax: Any, x: Any, idx_seq: Sequence[int], *, axis: int = 0) -> Any:
    import numpy as np

    sh = x.sharding if ("sharding" in dir(x) and x.sharding is not None) else None
    shp = tuple(int(d) for d in x.shape)
    fn = _get_mixed_gather_jit(jax, shp, x.dtype, sh, axis=axis)
    ix_np = np.asarray(idx_seq, dtype=np.int32)
    idx_sh = _idx_sharding_for(jax, sh)
    ix_d = rt_mesh.put_host_array_to_global_sharding(jax, ix_np, ix_np.shape, idx_sh) if idx_sh is not None else jax.device_put(ix_np)
    return fn(x, ix_d)


def permute_mrope_positions(plan: MixedBatchPlan, mrope_positions: Any) -> Any:
    if mrope_positions is None or plan.already_canonical:
        return mrope_positions
    idx = _perm_tok_idx(plan)
    if rt_pd.is_jax_array(mrope_positions):
        import jax

        return _gather_bucketed_jax(jax, mrope_positions, idx, axis=1)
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

            return _gather_bucketed_jax(jax, x, full_idx, axis=0)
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


