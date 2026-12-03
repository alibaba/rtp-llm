# -*- coding: utf-8 -*-
"""DeepSeek V4.1 DP KV-page ownership, migration, and intra-batch pinned allocation (lazy JAX)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from rtp_llm.tpu.protocol import WorkerRequestError
from rtp_llm.tpu.worker.quant import mxfp as q_mxfp
from rtp_llm.tpu.worker.runtime import aot_compile as aot, bf16_wire as bfw, spmd_mesh as sp
from rtp_llm.tpu.worker.weights import spec_bind as sbind

from .spmd_plan import Dsv41SpmdPlan, Dsv41SpmdPools

_MIGRATE_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _migrate_one_list(
    jax: Any,
    jnp: Any,
    np_mod: Any,
    arrays: Sequence[Any],
    moves: Sequence[Tuple[int, int, int, int]],
    *,
    batch_dim0: bool = False,
) -> List[Any]:
    out = list(arrays)
    if not out or not moves:
        return out
    for i, arr in enumerate(out):
        sh = arr.sharding
        key = (bool(batch_dim0), tuple(int(d) for d in arr.shape), str(arr.dtype), str(sh))
        fn = _MIGRATE_CACHE[key] if key in _MIGRATE_CACHE else None
        if fn is None:
            fn = aot.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(
                (lambda a, sr, sp_, dr, dp: a.at[:, dr, dp].set(a[:, sr, sp_]))
                if batch_dim0
                else (lambda a, sr, sp_, dr, dp: a.at[dr, dp].set(a[sr, sp_]))
            )
            _MIGRATE_CACHE[key] = fn
        for sr, sp_, dr, dp in moves:
            s_args = tuple(sp.put_replicated_for_array(jax, arr, np_mod.int32(x), dtype=jnp.int32) for x in (sr, sp_, dr, dp))
            arr = fn(arr, *s_args)
        out[i] = arr
    return out


def migrate_dp_pages_device(
    k_pool: Any, v_pool: Any, moves: Sequence[Tuple[int, int, int, int]], *, kv_ranks: int, ppr: int
) -> Tuple[Any, Any]:
    del ppr
    if not moves or int(kv_ranks) <= 1:
        return k_pool, v_pool
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    if type(k_pool) is list:
        return _migrate_one_list(jax, jnp, np, k_pool, moves), _migrate_one_list(jax, jnp, np, v_pool, moves)
    return (
        _migrate_one_list(jax, jnp, np, [k_pool], moves, batch_dim0=True)[0],
        _migrate_one_list(jax, jnp, np, [v_pool], moves, batch_dim0=True)[0],
    )


def migrate_all_dp_pages_device(pools: Dsv41SpmdPools, moves: Sequence[Tuple[int, int, int, int]]) -> Dsv41SpmdPools:
    if not moves or int(pools.kv_ranks) <= 1:
        return pools
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    pools.k, pools.v = migrate_dp_pages_device(pools.k, pools.v, moves, kv_ranks=pools.kv_ranks, ppr=pools.blocks_per_rank)
    if pools.global_pools is not None:
        pools.global_pools = tuple(_migrate_one_list(jax, jnp, np, g_list, moves) for g_list in pools.global_pools)  # type: ignore[assignment]
    return pools


def warm_dp_migrate_cache(pools: Dsv41SpmdPools) -> Dsv41SpmdPools:
    return migrate_all_dp_pages_device(pools, [(0, 0, 0, 0)])


@dataclass
class _DpPageStage:
    dp_block_map: Dict[int, int]
    dp_by_rank: Dict[Tuple[int, int], int]
    dp_used: Dict[int, Dict[int, int]]


def _stage_dp_state(plan: Dsv41SpmdPlan) -> _DpPageStage:
    return _DpPageStage(
        dp_block_map=dict(plan.dp_block_map),
        dp_by_rank=dict(plan.dp_by_rank),
        dp_used={r: dict(u) for r, u in plan.dp_used.items()},
    )


def _commit_dp_state(plan: Dsv41SpmdPlan, stage: _DpPageStage) -> None:
    plan.dp_block_map.clear()
    plan.dp_block_map.update(stage.dp_block_map)
    plan.dp_by_rank.clear()
    plan.dp_by_rank.update(stage.dp_by_rank)
    plan.dp_used.clear()
    plan.dp_used.update(stage.dp_used)


def _record_block_owner(plan: Union[Dsv41SpmdPlan, _DpPageStage], block_id: int, rank: int, local_p: int, ppr: int) -> None:
    bid, r, lp, ppr_i = int(block_id), int(rank), int(local_p), max(1, int(ppr))
    if bid in plan.dp_block_map:
        prev = plan.dp_block_map[bid]
        pr, plp = divmod(prev, ppr_i)
        if pr != r or plp != lp:
            plan.dp_by_rank.pop((pr, bid), None)
            if pr in plan.dp_used:
                pu = plan.dp_used[pr]
                if plp in pu and pu[plp] == bid:
                    pu.pop(plp, None)
    used_r = plan.dp_used.setdefault(r, {})
    if lp in used_r and used_r[lp] != bid:
        ob = used_r[lp]
        if (plan.dp_block_map[ob] if ob in plan.dp_block_map else None) == r * ppr_i + lp:
            plan.dp_block_map.pop(ob, None)
            plan.dp_by_rank.pop((r, ob), None)
    plan.dp_block_map[bid] = plan.dp_by_rank[(r, bid)] = r * ppr_i + lp
    used_r[lp] = bid


def release_spmd_blocks(plan: Dsv41SpmdPlan, block_ids: Sequence[int]) -> None:
    ppr = 1 if plan.spmd_pools is None else max(1, int(plan.spmd_pools.blocks_per_rank))
    for b in block_ids:
        bid = int(b)
        if (phys := plan.dp_block_map.pop(bid, None)) is not None:
            r, lp = divmod(phys, ppr)
            plan.dp_by_rank.pop((r, bid), None)
            if r in plan.dp_used:
                pu = plan.dp_used[r]
                if lp in pu and pu[lp] == bid:
                    pu.pop(lp, None)


def _alloc_local_page(
    plan: Union[Dsv41SpmdPlan, _DpPageStage],
    blk_id: int,
    rank: int,
    ppr: int,
    *,
    pinned_phys: Optional[Set[Tuple[int, int]]] = None,
    src_phys: Optional[int] = None,
) -> Tuple[int, Optional[Tuple[int, int, int, int]]]:
    bid, r, ppr_i = int(blk_id), int(rank), max(1, int(ppr))
    if (r, bid) in plan.dp_by_rank:
        lp = plan.dp_by_rank[(r, bid)] % ppr_i
        if pinned_phys is not None:
            pinned_phys.add((r, lp))
        return lp, None
    used_r, lp = plan.dp_used.setdefault(r, {}), bid % ppr_i
    if (lp in used_r and used_r[lp] != bid) or (pinned_phys is not None and (r, lp) in pinned_phys):
        free_lp = next(
            (i for i in range(ppr_i) if i not in used_r and (pinned_phys is None or (r, i) not in pinned_phys)),
            None,
        )
        if free_lp is None:
            raise ValueError(f"DP rank {r} KV pool exhausted (blocks_per_rank={ppr_i}, block={bid})")
        lp = free_lp
    prev = (plan.dp_block_map[bid] if bid in plan.dp_block_map else None) if src_phys is None else (None if src_phys < 0 else int(src_phys))
    _record_block_owner(plan, bid, r, lp, ppr_i)
    if pinned_phys is not None:
        pinned_phys.add((r, lp))
    move: Optional[Tuple[int, int, int, int]] = None
    if prev is not None:
        pr, plp = divmod(int(prev), ppr_i)
        if pr != r:
            if pinned_phys is not None:
                pinned_phys.add((pr, plp))
            move = (pr, plp, r, lp)
    return lp, move


def _check_block_row_capacity(row: Any, limit: int, total_cap: int, label: str) -> None:
    if len(row) > limit and any(int(b) >= 0 for b in row[limit:]):
        raise WorkerRequestError(f"{label} block_table has active blocks beyond limit={limit} (row_len={len(row)})")
    for b_raw in row[:limit]:
        if (b := int(b_raw)) >= 0 and b >= total_cap:
            raise WorkerRequestError(f"{label} block_id {b} exceeds spmd capacity {total_cap}")


def allocate_prefill_dp_pages(
    plan: Dsv41SpmdPlan,
    bta: Any,
    owner_s: Sequence[int],
    prev_s: Sequence[int],
    bt_arr: Any,
    n_seq: int,
    pm: int,
    ppr: int,
    kv_ranks: int,
) -> List[Tuple[int, int, int, int]]:
    total_cap = max(1, int(ppr)) * max(1, int(kv_ranks))
    for s in range(n_seq):
        row_b = bta[s] if s < bta.shape[0] else bta[0]
        _check_block_row_capacity(row_b, pm, total_cap, f"prefill seq={s}")
    stage = _stage_dp_state(plan)
    orig_owner: Dict[int, int] = {}
    for s in range(n_seq):
        row_b = bta[s] if s < bta.shape[0] else bta[0]
        for j in range(min(pm, len(row_b))):
            if (b := int(row_b[j])) >= 0 and b not in orig_owner:
                orig_owner[b] = int(stage.dp_block_map[b]) if b in stage.dp_block_map else -1
    pinned_phys: Set[Tuple[int, int]] = set()
    batch_rank_page: Dict[Tuple[int, int], int] = {}
    for s in range(n_seq):
        row_b = bta[s] if s < bta.shape[0] else bta[0]
        own_r = owner_s[s]
        for j in range(min(pm, len(row_b))):
            if (b := int(row_b[j])) < 0:
                continue
            if (own_r, b) in stage.dp_by_rank:
                lp = stage.dp_by_rank[(own_r, b)] % ppr
                bt_arr[s, j] = (own_r * ppr + lp) if kv_ranks > 1 else lp
                pinned_phys.add((own_r, lp))
                batch_rank_page[(own_r, b)] = lp
    moves: List[Tuple[int, int, int, int]] = []
    for s in range(n_seq):
        row_b = bta[s] if s < bta.shape[0] else bta[0]
        own_r = owner_s[s]
        for j in range(min(pm, len(row_b))):
            if (b := int(row_b[j])) < 0:
                continue
            if (own_r, b) in batch_rank_page:
                lp = batch_rank_page[(own_r, b)]
                bt_arr[s, j] = (own_r * ppr + lp) if kv_ranks > 1 else lp
                continue
            lp, mv = _alloc_local_page(
                stage, b, own_r, ppr, pinned_phys=pinned_phys, src_phys=orig_owner[b],
            )
            batch_rank_page[(own_r, b)] = lp
            bt_arr[s, j] = (own_r * ppr + lp) if kv_ranks > 1 else lp
            if mv is not None and prev_s[s] > 0:
                moves.append(mv)
    _commit_dp_state(plan, stage)
    return moves


def allocate_decode_dp_pages(
    plan: Dsv41SpmdPlan,
    bt_2d: Any,
    rloc: Sequence[Tuple[int, int]],
    b_pr: int,
    bt_p: Any,
    ppr: int,
    kv_ranks: int,
) -> List[Tuple[int, int, int, int]]:
    total_cap = max(1, int(ppr)) * max(1, int(kv_ranks))
    for i in range(len(rloc)):
        _check_block_row_capacity(bt_2d[i], ppr, total_cap, f"decode seq={i}")
    stage = _stage_dp_state(plan)
    orig_owner: Dict[int, int] = {}
    for i in range(len(rloc)):
        for b_raw in bt_2d[i][:ppr]:
            if (b := int(b_raw)) >= 0 and b not in orig_owner:
                orig_owner[b] = int(stage.dp_block_map[b]) if b in stage.dp_block_map else -1
    pinned_phys: Set[Tuple[int, int]] = set()
    batch_rank_page: Dict[Tuple[int, int], int] = {}
    for i, (r, lr) in enumerate(rloc):
        dst = r * b_pr + lr
        own_r = r if kv_ranks > 1 else 0
        for j, b_raw in enumerate(bt_2d[i][:ppr]):
            if (b := int(b_raw)) < 0:
                continue
            if (own_r, b) in stage.dp_by_rank:
                lp = stage.dp_by_rank[(own_r, b)] % ppr
                bt_p[dst, j] = lp
                pinned_phys.add((own_r, lp))
                batch_rank_page[(own_r, b)] = lp
    moves: List[Tuple[int, int, int, int]] = []
    for i, (r, lr) in enumerate(rloc):
        dst = r * b_pr + lr
        own_r = r if kv_ranks > 1 else 0
        for j, b_raw in enumerate(bt_2d[i][:ppr]):
            if (b := int(b_raw)) < 0:
                continue
            if (own_r, b) in batch_rank_page:
                bt_p[dst, j] = batch_rank_page[(own_r, b)]
                continue
            lp, mv = _alloc_local_page(
                stage, b, own_r, ppr, pinned_phys=pinned_phys, src_phys=orig_owner[b],
            )
            batch_rank_page[(own_r, b)] = lp
            bt_p[dst, j] = lp
            if mv is not None:
                moves.append(mv)
    _commit_dp_state(plan, stage)
    return moves


def _dp_pack_slots(slots: Sequence[int], dp_size: int, min_total: int, *, unit: int = 1) -> Tuple[List[Tuple[int, int]], int, int]:
    cnts, locs = [0] * dp_size, []
    for s in slots:
        r = int(s) % dp_size if dp_size > 1 else 0
        locs.append((r, cnts[r]))
        cnts[r] += 1
    per_r = max(1, max(cnts), -(-int(min_total) // max(1, dp_size * unit)))
    return locs, per_r, per_r * dp_size


def resolve_decode_bucket_tokens(n_tok: int, slot_indices: Any, dp_size: int) -> int:
    n = max(1, int(n_tok))
    dp_sz = max(1, int(dp_size))
    if dp_sz <= 1:
        return n
    slots = list(range(n)) if slot_indices is None else [int(s) for s in slot_indices]
    if not slots:
        return max(n, dp_sz)
    max_per_rank = max(Counter(s % dp_sz for s in slots).values())
    return max(n, max_per_rank * dp_sz)


def _pack_u16_bf16(arr: Any) -> Any:
    import numpy as np
    if str(arr.dtype) == "bfloat16":
        return np.ascontiguousarray(arr).view(np.uint16)
    return bfw.f32_to_bf16_u16(np.asarray(arr, dtype=np.float32))


def _unpack_u16_to_dtype(u16: Any, dtype_str: str) -> Any:
    import numpy as np
    if dtype_str == "bfloat16":
        return np.ascontiguousarray(u16, dtype=np.uint16)
    return bfw.bf16_u16_to_f32(np.asarray(u16, dtype=np.uint16))


def pack_mxfp4_rows(vals: Any, wire_b: int, group_sz: int) -> Any:
    import numpy as np
    f32 = np.asarray(vals, dtype=np.float32)
    n_blk, n_rows, dim = f32.shape
    if dim * 2 <= wire_b:
        out = np.zeros((n_blk, n_rows, wire_b), dtype=np.uint8)
        out[:, :, : dim * 2] = _pack_u16_bf16(vals).view(np.uint8).reshape(n_blk, n_rows, dim * 2)
        return out
    flat = f32.reshape(-1, dim)
    n_g = dim // group_sz
    grp = flat.reshape(-1, n_g, group_sz)
    amax = np.max(np.abs(grp), axis=-1, keepdims=True)
    sc_u8, _ = q_mxfp.encode_ue8m0_scale_host(amax[..., 0] / 6.0, dtype_max=1.0)
    sc_f = q_mxfp.e8m0_to_fp32_host_bits(sc_u8)[..., None]
    q = np.clip(grp / np.where(sc_f > 0, sc_f, 1.0), -6.0, 6.0)
    idx_map = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    sign = (q < 0).astype(np.uint8) << 3
    mag = np.argmin(np.abs(np.abs(q)[..., None] - idx_map), axis=-1).astype(np.uint8)
    codes = (sign | mag).reshape(-1, dim // 2, 2)
    packed = (codes[..., 0] & 0x0F) | ((codes[..., 1] & 0x0F) << 4)
    row = np.concatenate([packed, sc_u8], axis=-1).reshape(n_blk, n_rows, -1)
    if row.shape[-1] == wire_b:
        return row
    out = np.zeros((n_blk, n_rows, wire_b), dtype=np.uint8)
    w = min(wire_b, int(row.shape[-1]))
    out[:, :, :w] = row[:, :, :w]
    return out


def unpack_mxfp4_rows(raw_u8: Any, dim: int, group_sz: int, dtype_str: str) -> Any:
    import numpy as np
    n_blk, n_rows, wire_b = raw_u8.shape
    if dim * 2 <= wire_b:
        u16 = np.ascontiguousarray(raw_u8[:, :, : dim * 2]).view(np.uint16).reshape(n_blk, n_rows, dim)
        return _unpack_u16_to_dtype(u16, dtype_str)
    n_nib, n_g = dim // 2, dim // group_sz
    lut = np.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    flat = raw_u8.reshape(-1, wire_b)
    nib = flat[:, :n_nib]
    sc = q_mxfp.e8m0_to_fp32_host_bits(flat[:, n_nib : n_nib + n_g])[..., None]
    codes = np.stack([nib & 0x0F, (nib >> 4) & 0x0F], axis=-1).reshape(-1, n_g, group_sz)
    out = (lut[codes] * sc).reshape(n_blk, n_rows, dim)
    return _pack_u16_bf16(out) if dtype_str == "bfloat16" else out.astype(np.float32)


def pack_spmd_wire_entry(tag: str, arr_dtype: Any, sub: Any, bs: int, n_blk: int, *, csa_entries: int, swa_b: int, glob_b: int, idx_b: int) -> bytes:
    import numpy as np
    if tag == "indexer_kv":
        if int(sub.shape[1]) < bs:
            sub = np.pad(np.asarray(sub), [(0, 0), (0, bs - int(sub.shape[1])), (0, 0)])
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, idx_b, 32)).tobytes()
    if tag in ("global_kv_2", "global_kv_1"):
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, glob_b, 16)).tobytes()
    if tag == "swa_kv":
        f32 = bfw.bf16_u16_to_f32(sub.view(np.uint16)) if str(arr_dtype) == "bfloat16" else sub
        return np.ascontiguousarray(pack_mxfp4_rows(f32, swa_b, 64)).tobytes()
    out = np.zeros((n_blk, csa_entries * 4096), dtype=np.uint8)
    raw_b = np.ascontiguousarray(sub, dtype=np.float32).reshape(n_blk, -1).view(np.uint8)
    w = min(out.shape[1], int(raw_b.shape[1]))
    out[:, :w] = raw_b[:, :w]
    return out.tobytes()


def unpack_spmd_wire_entry(tag: str, seg: bytes, n_blk: int, rows: int, arr_shape: Tuple[int, ...], dtype_str: str, *, idx_b: int, glob_b: int, swa_b: int = 528) -> Any:
    import numpy as np
    if tag == "csa_state":
        flat_f32 = np.zeros((n_blk, int(np.prod(arr_shape[2:]))), dtype=np.float32)
        raw_u8 = np.frombuffer(seg, dtype=np.uint8).reshape(n_blk, -1)
        f32_in = np.ascontiguousarray(raw_u8[:, : (raw_u8.shape[1] // 4) * 4]).view(np.float32)
        w = min(flat_f32.shape[1], int(f32_in.shape[1]))
        flat_f32[:, :w] = f32_in[:, :w]
        return flat_f32.reshape((n_blk,) + tuple(int(d) for d in arr_shape[2:]))
    if tag == "swa_kv":
        wb, gsz = int(swa_b), 64
    elif tag == "indexer_kv":
        wb, gsz = int(idx_b), 32
    elif tag in ("global_kv_2", "global_kv_1"):
        wb, gsz = int(glob_b), 16
    else:
        raise ValueError(f"unsupported spmd wire tag {tag!r}")
    u8 = np.frombuffer(seg, dtype=np.uint8).reshape(n_blk, rows, wb)
    row_cap = int(arr_shape[2]) if len(arr_shape) >= 4 else int(arr_shape[1])
    return np.ascontiguousarray(unpack_mxfp4_rows(u8, int(arr_shape[-1]), gsz, dtype_str)[:, :row_cap, :])
