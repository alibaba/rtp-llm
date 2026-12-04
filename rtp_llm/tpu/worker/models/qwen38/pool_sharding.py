# -*- coding: utf-8 -*-
"""Axis-0 sharded KV/state pools, zero-copy mesh aliasing, and on-device RS gather/scatter."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh

_PAGE_POOL_KINDS = frozenset({"qsa_k", "qsa_v", "indexer", "qsa_kv", "indexer_k"})
_STAGED_SCATTER_JITS: Dict[Any, Any] = {}
_UNSTACK_SCATTER_JITS: Dict[Tuple[int, bool, Any, Tuple[int, ...], str], Any] = {}
_ADMIT_JITS: Dict[Any, Any] = {}
_BUILD_STACK_JITS: Dict[Any, Any] = {}


def _np() -> Any:
    import numpy as np

    return np


@dataclass(frozen=True)
class ShardedPoolSpec:
    """Geometry & sharding specification for Qwen3.8 axis-0 sharded pools."""

    pool_axis: Optional[str]
    num_shards: int
    kv_num_blocks: int
    state_slots: int
    ple_conv_slots: int
    page_tokens: int

    def __post_init__(self) -> None:
        for name, val in (
            ("num_shards", self.num_shards),
            ("kv_num_blocks", self.kv_num_blocks),
            ("state_slots", self.state_slots),
            ("ple_conv_slots", self.ple_conv_slots),
            ("page_tokens", self.page_tokens),
        ):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be int >= 1, got {val!r}")
        if self.pool_axis is not None and self.num_shards > 1:
            if self.kv_num_blocks % self.num_shards != 0:
                raise ValueError(
                    f"kv_num_blocks={self.kv_num_blocks} must be divisible by num_shards={self.num_shards}"
                )
            if self.state_slots % self.num_shards != 0:
                raise ValueError(
                    f"state_slots={self.state_slots} must be divisible by num_shards={self.num_shards}"
                )

    def slot_meta(self) -> "ShardedSlotMeta":
        return ShardedSlotMeta(
            slots_per_rank=self.state_slots // self.num_shards,
            blocks_per_rank=self.kv_num_blocks // self.num_shards,
        )


@dataclass(frozen=True)
class PoolShardingSpec:
    """Per-layer pool shape, partition spec, and dtype metadata."""

    kind: str
    layer: int
    global_shape: Tuple[int, ...]
    partition_spec: Tuple[Optional[str], ...]
    dtype_name: str


@dataclass(frozen=True)
class DevicePoolView:
    """View of an on-device pool array along with its sharding metadata."""

    spec: PoolShardingSpec
    sharded_array: Any
    is_aliased: bool


class ShardedSlotMeta(NamedTuple):
    """JAX PyTree helper passed inside shard_map for axis-0 sharded pools."""

    slots_per_rank: int
    blocks_per_rank: int


def pool_partition_spec(P: Any, pool_axis: Optional[str]) -> Any:
    """Return ``P(pool_axis)`` when sharded or ``P()`` when replicated."""
    return P(pool_axis) if pool_axis else P()


def alias_pool_on_mesh(jax_mod: Any, arr: Any, mesh: Any, pool_axis: Optional[str]) -> Any:
    """Zero-copy rewrap ``arr`` onto ``mesh`` with ``P(pool_axis)`` or ``P()``."""
    del jax_mod
    if mesh is None:
        return arr
    spec_tuple: Tuple[Any, ...] = (pool_axis,) if pool_axis else ()
    return spmd_mesh.zero_copy_mesh_alias(arr, mesh, spec_tuple)


def sharded_slot_read(
    jnp: Any,
    lax: Any,
    pool_shard: Any,
    slot_i32: Any,
    rank_i32: Any,
    meta: ShardedSlotMeta,
    axis_name: Optional[str],
) -> Any:
    """Read global slot(s) from an axis-0 sharded ``pool_shard`` via owner-masked ``lax.psum``."""
    sl = jnp.asarray(slot_i32, jnp.int32)
    n_loc = max(1, int(pool_shard.shape[0]))
    if not axis_name:
        return pool_shard[jnp.clip(sl, 0, n_loc - 1)]
    spr = jnp.int32(max(1, int(meta.slots_per_rank)))
    rk = jnp.asarray(rank_i32, jnp.int32)
    owner = sl // spr
    loc_sl = jnp.clip(sl - owner * spr, 0, n_loc - 1)
    raw = pool_shard[loc_sl]
    is_own = rk == owner
    mask = is_own if raw.ndim == 0 else is_own.reshape(is_own.shape + (1,) * (raw.ndim - is_own.ndim))
    masked = jnp.where(mask, raw, jnp.zeros_like(raw))
    if str(masked.dtype) == "float8_e4m3fn":
        return lax.psum(masked.astype(jnp.float32), axis_name).astype(raw.dtype)
    return lax.psum(masked, axis_name)


def sharded_slot_write(
    jnp: Any,
    pool_shard: Any,
    val: Any,
    slot_i32: Any,
    rank_i32: Any,
    meta: ShardedSlotMeta,
) -> Any:
    """Write global slot(s) into local ``pool_shard`` using positive-OOB ``mode='drop'``."""
    sl = jnp.asarray(slot_i32, jnp.int32)
    rk = jnp.asarray(rank_i32, jnp.int32)
    spr = jnp.int32(max(1, int(meta.slots_per_rank)))
    owner = sl // spr
    loc_sl = sl - owner * spr
    oob = jnp.int32(pool_shard.shape[0])
    w_idx = jnp.where(rk == owner, loc_sl, oob)
    return pool_shard.at[w_idx].set(jnp.asarray(val, pool_shard.dtype), mode="drop")


def local_page_rows(
    jnp: Any,
    global_rows: Any,
    page_tokens: int,
    rank_i32: Any,
    meta: ShardedSlotMeta,
) -> Any:
    """Map global flattened page-row indices to rank-local rows (OOB ``rank_span`` for drop)."""
    span = int(meta.blocks_per_rank) * int(page_tokens)
    rank_span = jnp.int32(span)
    rank_base = jnp.asarray(rank_i32, jnp.int32) * rank_span
    loc = jnp.asarray(global_rows, jnp.int32) - rank_base
    ok = (loc >= jnp.int32(0)) & (loc < rank_span)
    return jnp.where(ok, loc, rank_span)


def verify_donated_alias_bytes(compiled_exe: Any, expected_shard_bytes: int) -> None:
    """Assert compiled XLA executable aliases at least ``expected_shard_bytes``."""
    ma = compiled_exe.memory_analysis()
    alias_bytes = int(ma.alias_size_in_bytes)
    if alias_bytes < int(expected_shard_bytes):
        raise RuntimeError(
            f"XLA donated alias mismatch: alias_size_in_bytes={alias_bytes} < expected={int(expected_shard_bytes)}"
        )


def _norm_host_i32_2d(raw: Any) -> Any:
    np = _np()
    if type(raw) in (list, tuple):
        rows = [[int(x) for x in r] for r in raw]
        width = max((len(r) for r in rows), default=0)
        arr = np.full((len(rows), width), -1, dtype=np.int32)
        for ri, row in enumerate(rows):
            if row:
                arr[ri, : len(row)] = row
        return arr
    return np.asarray(raw, dtype=np.int32)


def _place_indices_repl(jax_mod: Any, mesh: Any, repl_sh: Any, raw: Any) -> Any:
    if type(raw).__module__.startswith(("jax", "jaxlib")):
        jnp = jax_mod.numpy
        arr = raw.astype(jnp.int32) if raw.dtype != jnp.int32 else raw
        return arr if arr.sharding == repl_sh else jax_mod.device_put(arr, repl_sh)
    arr_np = _norm_host_i32_2d(raw)
    return spmd_mesh.put_host_array_to_global_sharding(jax_mod, arr_np, arr_np.shape, repl_sh)


def _is_mesh_aligned_sharded(arr: Any, mesh: Any, repl_sh: Any) -> bool:
    addr_set = set(repl_sh.addressable_devices)
    addr_devs = [d for d in mesh.devices.flat if d in addr_set]
    shards = arr.addressable_shards
    return len(shards) == len(addr_devs) and len(addr_devs) > 1 and [s.device for s in shards] == addr_devs


def _mapped_mesh_spec(mesh: Any, orig_spec: Tuple[Any, ...]) -> Tuple[Any, ...]:
    if not orig_spec or orig_spec[0] is None:
        return ()
    return (mesh.axis_names[0],)


def _prepare_pool_on_mesh(jax_mod: Any, mesh: Any, repl_sh: Any, shard_b_spec: Tuple[Any, ...], arr: Any) -> Any:
    if type(arr).__module__ in ("builtins", "numpy"):
        np = _np()
        arr_np = np.asarray(arr)
        return spmd_mesh.put_host_array_to_global_sharding(jax_mod, arr_np, arr_np.shape, repl_sh)
    if _is_mesh_aligned_sharded(arr, mesh, repl_sh):
        sh = arr.sharding
        spec = _mapped_mesh_spec(mesh, tuple(sh.spec)) if spmd_mesh._is_named_sharding(sh) else shard_b_spec
        return spmd_mesh.zero_copy_mesh_alias(arr, mesh, spec)
    return arr if arr.sharding == repl_sh else jax_mod.device_put(arr, repl_sh)


def _gather_page_rows_impl(jnp: Any, raw_pool: Any, idx_2d: Any, scratch_i32: Any) -> Any:
    safe = jnp.clip(idx_2d, 0, max(1, int(raw_pool.shape[0])) - 1)
    vals = raw_pool[safe]
    mask = (idx_2d >= jnp.int32(0)) & (idx_2d != scratch_i32)
    if vals.ndim > 2:
        mask = mask.reshape(mask.shape + (1,) * (vals.ndim - 2))
    return jnp.where(mask, vals, jnp.zeros((), dtype=raw_pool.dtype))


def _gather_slot_rows_impl(jnp: Any, raw_pool: Any, slot_2d: Any) -> Any:
    safe = jnp.clip(slot_2d, 0, max(1, int(raw_pool.shape[0])) - 1)
    vals = raw_pool[safe]
    mask = slot_2d >= jnp.int32(0)
    if vals.ndim > 2:
        mask = mask.reshape(mask.shape + (1,) * (vals.ndim - 2))
    return jnp.where(mask, vals, jnp.zeros((), dtype=raw_pool.dtype))


def _scatter_page_rows_impl(jnp: Any, cur_pool: Any, stacked: Any, idx_2d: Any, scratch_i32: Any) -> Any:
    f_idx = idx_2d.reshape(-1)
    f_vals = stacked.reshape((-1,) + stacked.shape[2:])
    oob = jnp.int32(cur_pool.shape[0])
    w_idx = jnp.where((f_idx >= jnp.int32(0)) & (f_idx != scratch_i32), f_idx, oob)
    return cur_pool.at[w_idx].set(f_vals.astype(cur_pool.dtype), mode="drop")


def _scatter_slot_rows_impl(jnp: Any, cur_pool: Any, stacked: Any, slot_2d: Any) -> Any:
    f_idx = slot_2d.reshape(-1)
    f_vals = stacked.reshape((-1,) + stacked.shape[2:])
    oob = jnp.int32(cur_pool.shape[0])
    w_idx = jnp.where(f_idx >= jnp.int32(0), f_idx, oob)
    return cur_pool.at[w_idx].set(f_vals.astype(cur_pool.dtype), mode="drop")


def build_resident_sharded_pools(
    jax_mod: Any,
    mesh: Any,
    shard_b: Any,
    store_by_kind: Mapping[str, Mapping[int, Any]],
    order: Sequence[Tuple[str, int]],
    row_indices_by_rank: Any,
    slot_rows: Any,
    scratch_page: int,
) -> Dict[Tuple[str, int], Any]:
    """On-device gather/stack via ``jax.jit(out_shardings=shard_b)`` + ``zero_copy_mesh_alias``."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    jnp = jax_mod.numpy
    repl_sh = NamedSharding(mesh, P())
    shard_b_spec = tuple(shard_b.spec) if spmd_mesh._is_named_sharding(shard_b) else ("b",)
    row_ix = _place_indices_repl(jax_mod, mesh, repl_sh, row_indices_by_rank)
    slot_ix = _place_indices_repl(jax_mod, mesh, repl_sh, slot_rows)
    scr_i32 = spmd_mesh.put_host_array_to_global_sharding(jax_mod, _np().asarray(int(scratch_page), _np().int32), (), repl_sh)
    gk = (id(jax_mod), shard_b, len(row_indices_by_rank), len(row_indices_by_rank[0]) if len(row_indices_by_rank) > 0 else 0)
    sk = (id(jax_mod), shard_b, len(slot_rows), len(slot_rows[0]) if len(slot_rows) > 0 else 0)
    gather_page = _BUILD_STACK_JITS[("pg", gk)] if ("pg", gk) in _BUILD_STACK_JITS else None
    if gather_page is None:
        gather_page = jax_mod.jit(lambda p, ix, sc: _gather_page_rows_impl(jnp, p, ix, sc), out_shardings=shard_b)
        if len(_BUILD_STACK_JITS) < 64:
            _BUILD_STACK_JITS[("pg", gk)] = gather_page
    gather_slot = _BUILD_STACK_JITS[("sl", sk)] if ("sl", sk) in _BUILD_STACK_JITS else None
    if gather_slot is None:
        gather_slot = jax_mod.jit(lambda p, ix: _gather_slot_rows_impl(jnp, p, ix), out_shardings=shard_b)
        if len(_BUILD_STACK_JITS) < 64:
            _BUILD_STACK_JITS[("sl", sk)] = gather_slot
    stacked: Dict[Tuple[str, int], Any] = {}
    for kind, layer in order:
        raw = _prepare_pool_on_mesh(jax_mod, mesh, repl_sh, shard_b_spec, store_by_kind[kind][int(layer)])
        if kind in _PAGE_POOL_KINDS:
            stacked[(kind, int(layer))] = gather_page(raw, row_ix, scr_i32)
        else:
            stacked[(kind, int(layer))] = gather_slot(raw, slot_ix)
    return stacked


def unstack_pool_to_store_on_device(
    jax_mod: Any,
    mesh: Any,
    stacked_by_key: Mapping[Tuple[str, int], Any],
    store_by_kind: Dict[str, Dict[int, Any]],
    row_indices_by_rank: Any,
    slot_rows: Any,
    scratch_page: int,
) -> None:
    """On-device scatter back into ``store_by_kind`` via ``.at[idx].set(..., mode='drop')``."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    jnp = jax_mod.numpy
    repl_sh = NamedSharding(mesh, P())
    row_ix_repl = _place_indices_repl(jax_mod, mesh, repl_sh, row_indices_by_rank)
    slot_ix_repl = _place_indices_repl(jax_mod, mesh, repl_sh, slot_rows)
    scr_repl = jax_mod.device_put(jnp.int32(int(scratch_page)), repl_sh)
    for (kind, layer), st_arr in stacked_by_key.items():
        lyr = int(layer)
        cur = store_by_kind[kind][lyr]
        is_page = kind in _PAGE_POOL_KINDS
        if type(cur).__module__ in ("builtins", "numpy"):
            np = _np()
            cur_np = np.asarray(cur)
            cur = spmd_mesh.put_host_array_to_global_sharding(jax_mod, cur_np, cur_np.shape, repl_sh)
        cur_sh = cur.sharding
        if _is_mesh_aligned_sharded(cur, mesh, repl_sh):
            orig_mesh = cur_sh.mesh if spmd_mesh._is_named_sharding(cur_sh) else None
            orig_spec = tuple(cur_sh.spec) if spmd_mesh._is_named_sharding(cur_sh) else ()
            mesh_spec = _mapped_mesh_spec(mesh, orig_spec)
            aliased_cur = (
                cur
                if orig_mesh == mesh
                else spmd_mesh.zero_copy_mesh_alias(cur, mesh, mesh_spec)
            )
            tgt_sh = aliased_cur.sharding
            uk = (id(jax_mod), bool(is_page), tgt_sh, tuple(int(d) for d in aliased_cur.shape), str(aliased_cur.dtype))
            fn = _UNSTACK_SCATTER_JITS[uk] if uk in _UNSTACK_SCATTER_JITS else None
            if fn is None:
                fn = (
                    jax_mod.jit(lambda c, s, ix, sc: _scatter_page_rows_impl(jnp, c, s, ix, sc), out_shardings=tgt_sh)
                    if is_page
                    else jax_mod.jit(lambda c, s, ix: _scatter_slot_rows_impl(jnp, c, s, ix), out_shardings=tgt_sh)
                )
                if len(_UNSTACK_SCATTER_JITS) < 256:
                    _UNSTACK_SCATTER_JITS[uk] = fn
            upd = fn(aliased_cur, st_arr, row_ix_repl, scr_repl) if is_page else fn(aliased_cur, st_arr, slot_ix_repl)
            store_by_kind[kind][lyr] = (
                upd
                if (orig_mesh is None or orig_mesh == mesh)
                else spmd_mesh.zero_copy_mesh_alias(upd, orig_mesh, orig_spec)
            )
        else:
            loc_repl = NamedSharding(cur_sh.mesh, P()) if spmd_mesh._is_named_sharding(cur_sh) else cur_sh
            uk = (id(jax_mod), bool(is_page), cur_sh, tuple(int(d) for d in cur.shape), str(cur.dtype))
            fn = _UNSTACK_SCATTER_JITS[uk] if uk in _UNSTACK_SCATTER_JITS else None
            if fn is None:
                fn = (
                    jax_mod.jit(lambda c, s, ix, sc: _scatter_page_rows_impl(jnp, c, s, ix, sc), out_shardings=cur_sh)
                    if is_page
                    else jax_mod.jit(lambda c, s, ix: _scatter_slot_rows_impl(jnp, c, s, ix), out_shardings=cur_sh)
                )
                if len(_UNSTACK_SCATTER_JITS) < 256:
                    _UNSTACK_SCATTER_JITS[uk] = fn
            st_loc = st_arr if st_arr.sharding == loc_repl else jax_mod.device_put(st_arr, loc_repl)
            if is_page:
                ix_loc = row_ix_repl if row_ix_repl.sharding == loc_repl else jax_mod.device_put(row_ix_repl, loc_repl)
                sc_loc = scr_repl if scr_repl.sharding == loc_repl else jax_mod.device_put(scr_repl, loc_repl)
                store_by_kind[kind][lyr] = fn(cur, st_loc, ix_loc, sc_loc)
            else:
                ix_loc = slot_ix_repl if slot_ix_repl.sharding == loc_repl else jax_mod.device_put(slot_ix_repl, loc_repl)
                store_by_kind[kind][lyr] = fn(cur, st_loc, ix_loc)


def _bucket_admit_len(k: int) -> int:
    for b in (64, 256):
        if k <= b:
            return b
    p = 512
    while p < k:
        p *= 2
    return p


def batch_scatter_staged_groups(
    jax_mod: Any,
    group_entries: Sequence[Tuple[Any, Sequence[Tuple[Dict[Any, Any], Any]]]],
    coord: Tuple[int, ...],
) -> bool:
    """Place <= 4 stacked group arrays on device and scatter into store/stacked via 1 donated JIT."""
    if not group_entries:
        return False
    np = _np()
    first_tbl, first_key = group_entries[0][1][0]
    first_arr = first_tbl[first_key]
    if type(first_arr) is np.ndarray:
        for payload_np, targets in group_entries:
            for pos, (tbl, key) in enumerate(targets):
                arr = tbl[key]
                if len(coord) == 1:
                    arr[coord[0]] = np.asarray(payload_np[pos], dtype=arr.dtype)
                else:
                    arr[coord[0], coord[1]] = np.asarray(payload_np[pos], dtype=arr.dtype)
        return True
    if jax_mod is None:
        import jax as jax_mod
    jnp = jax_mod.numpy
    flat_targets: List[Tuple[int, int, Dict[Any, Any], Any]] = []
    dev_payloads: List[Any] = []
    for g_idx, (payload_np, targets) in enumerate(group_entries):
        dev_payloads.append(spmd_mesh.put_replicated_for_array(jax_mod, first_arr, np.asarray(payload_np)))
        for l_pos, (tbl, key) in enumerate(targets):
            flat_targets.append((g_idx, l_pos, tbl, key))
    sh_list = [pd_wire.arr_sharding(tbl[key]) for _, _, tbl, key in flat_targets]
    meshes = {pd_wire.sharding_mesh(sh) for sh in sh_list}
    same_mesh = (len(meshes) == 1 and next(iter(meshes)) is not None) or len({id(s) for s in sh_list}) == 1
    if same_mesh:
        groups_to_run: List[List[Tuple[int, int, Dict[Any, Any], Any, Any]]] = [
            [(g_i, l_p, tbl, key, sh) for (g_i, l_p, tbl, key), sh in zip(flat_targets, sh_list)]
        ]
    else:
        by_sh: Dict[Any, List[Tuple[int, int, Dict[Any, Any], Any, Any]]] = {}
        for (g_i, l_p, tbl, key), sh in zip(flat_targets, sh_list):
            by_sh.setdefault(sh, []).append((g_i, l_p, tbl, key, sh))
        groups_to_run = list(by_sh.values())

    is_stacked = len(coord) == 2
    for grp in groups_to_run:
        n_t = len(grp)
        t_arrs = tuple(tbl[key] for _, _, tbl, key, _ in grp)
        out_shs = tuple(sh for _, _, _, _, sh in grp)
        grp_sh0 = out_shs[0]
        pays_g = dev_payloads if same_mesh else [
            (p if pd_wire.arr_sharding(p) == grp_sh0 else jax_mod.device_put(p, grp_sh0)) for p in dev_payloads
        ]
        spec_meta = tuple((g_i, l_p, tuple(int(d) for d in a.shape), str(a.dtype)) for (g_i, l_p, _, _, _), a in zip(grp, t_arrs))
        p_meta = tuple((tuple(int(d) for d in p.shape), str(p.dtype)) for p in pays_g)
        ck = (id(jax_mod), is_stacked, spec_meta, p_meta, out_shs)
        fn = _STAGED_SCATTER_JITS[ck] if ck in _STAGED_SCATTER_JITS else None
        if fn is None:
            g_pos = tuple((g_i, l_p) for g_i, l_p, _, _, _ in grp)

            def _scatter_body(*args: Any) -> Tuple[Any, ...]:
                pools_in = args[:n_t]
                pays = args[n_t : n_t + len(pays_g)]
                c_args = args[n_t + len(pays_g) :]
                if is_stacked:
                    rk_i, j_i = c_args[0], c_args[1]
                    return tuple(
                        p_a.at[rk_i, j_i].set(pays[gi][lp].astype(p_a.dtype))
                        for p_a, (gi, lp) in zip(pools_in, g_pos)
                    )
                sl_i = c_args[0]
                return tuple(
                    p_a.at[sl_i].set(pays[gi][lp].astype(p_a.dtype))
                    for p_a, (gi, lp) in zip(pools_in, g_pos)
                )

            jit_kw: Dict[str, Any] = {"donate_argnums": tuple(range(n_t))}
            if all(s is not None for s in out_shs):
                jit_kw["out_shardings"] = out_shs
            fn = jax_mod.jit(_scatter_body, **jit_kw)
            if len(_STAGED_SCATTER_JITS) < 64:
                _STAGED_SCATTER_JITS[ck] = fn
        dyn_c = (int(coord[0]), int(coord[1])) if is_stacked else (int(coord[0]),)
        updated = fn(*t_arrs, *pays_g, *dyn_c)
        for (_, _, tbl, key, _), new_arr in zip(grp, updated):
            tbl[key] = new_arr
    return True


def try_incremental_layout(
    prev_layout: Any,
    seq_pages: Sequence[Sequence[int]],
    slots: Sequence[int],
    write_pages: Sequence[Set[int]],
) -> Optional[Tuple[Any, List[Tuple[int, int, int]], List[Tuple[int, int, int]]]]:
    """Admit new slots/pages into ``prev_layout`` preserving resident offsets & pinned ``local_pages``."""
    if prev_layout is None or not prev_layout._is_direct:
        return None
    n_i, bucket, b_loc, kv_nb = int(prev_layout.n), int(prev_layout.bucket), int(prev_layout.local_bucket), int(prev_layout.kv_num_blocks)
    if len(slots) < 1 or len(slots) > bucket or len(seq_pages) != len(slots) or len({int(s) for s in slots}) != len(slots):
        return None
    if n_i > 1 and (kv_nb < n_i or kv_nb % n_i != 0):
        return None
    ppr = (kv_nb // n_i) if n_i > 1 else kv_nb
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
    smap: Dict[int, Tuple[int, int]] = {}
    used_lanes: List[Set[int]] = [set() for _ in range(n_i)]
    rank_counts: List[int] = [0] * n_i
    admit_slots: List[Tuple[int, int, int]] = []
    for s, sl_raw in enumerate(slots):
        sl, r = int(sl_raw), seq_ranks[s]
        if sl in prev_layout.slot_map:
            pr, pj = int(prev_layout.slot_map[sl][0]), int(prev_layout.slot_map[sl][1])
            if pr != r or not (1 <= pj <= b_loc) or pj in used_lanes[r] or rank_counts[r] >= b_loc:
                return None
            smap[sl] = (r, pj)
            used_lanes[r].add(pj)
            rank_counts[r] += 1
    prev_unused = {int(k): (int(v[0]), int(v[1])) for k, v in prev_layout.slot_map.items() if int(k) not in smap}
    unused_lanes_by_rank: List[Set[int]] = [set() for _ in range(n_i)]
    for pr_u, pj_u in prev_unused.values():
        if 0 <= pr_u < n_i and 1 <= pj_u <= b_loc:
            unused_lanes_by_rank[pr_u].add(pj_u)
    for s, sl_raw in enumerate(slots):
        sl, r = int(sl_raw), seq_ranks[s]
        if sl in smap:
            continue
        if rank_counts[r] >= b_loc:
            return None
        pj = next((j for j in range(1, b_loc + 1) if j not in used_lanes[r] and j not in unused_lanes_by_rank[r]), None)
        if pj is None:
            pj = next((j for j in range(1, b_loc + 1) if j not in used_lanes[r]), b_loc + 1)
        if pj > b_loc:
            return None
        smap[sl] = (r, pj)
        used_lanes[r].add(pj)
        rank_counts[r] += 1
        admit_slots.append((r, pj, sl))
    for old_sl, (pr_u, pj_u) in prev_unused.items():
        if 0 <= pr_u < n_i and 1 <= pj_u <= b_loc and pj_u not in used_lanes[pr_u] and rank_counts[pr_u] < b_loc:
            smap[old_sl] = (pr_u, pj_u)
            used_lanes[pr_u].add(pj_u)
            rank_counts[pr_u] += 1
    pranks: Dict[int, Set[int]] = {}
    for s, ps in enumerate(seq_pages):
        r = smap[int(slots[s])][0]
        for p in ps:
            pranks.setdefault(int(p), set()).add(r)
    shared = {p for p, rs_s in pranks.items() if len(rs_s) > 1}
    if any(ws & shared for ws in write_pages) or (shared - set(prev_layout.prefix_pages)):
        return None
    rlists: List[List[int]] = [list(rp) for rp in prev_layout.rank_pages]
    rseen: List[Set[int]] = [set(rp) for rp in prev_layout.rank_pages]
    admit_pages: List[Tuple[int, int, int]] = []
    for s, sl_raw in enumerate(slots):
        r = smap[int(sl_raw)][0]
        for p in seq_pages[s]:
            pi = int(p)
            if pi not in prev_layout._prefix_lut and pi not in rseen[r]:
                admit_pages.append((r, len(rlists[r]), pi))
                rseen[r].add(pi)
                rlists[r].append(pi)
    if any(wp not in rseen[smap[int(slots[s])][0]] for s in range(len(slots)) for wp in write_pages[s]):
        return None
    tp = max(int(prev_layout.tail_pages), max((len(rp) for rp in rlists), default=1))
    if prev_layout.p0 > 0 and tp > int(prev_layout.tail_pages):
        return None
    if tp + int(prev_layout.p0) + 1 > int(prev_layout.local_pages):
        return None
    new_layout = type(prev_layout)(
        n_i, bucket, prev_layout.p0, tp, prev_layout.kv_num_blocks, smap,
        rank_pages=rlists, prefix_pages=prev_layout.prefix_pages, page_tokens=prev_layout.page_tokens,
        local_pages=prev_layout.local_pages,
    )
    return new_layout, admit_pages, admit_slots


def incremental_admit(
    jax_mod: Any,
    mesh: Any,
    shard_b: Any,
    stacked: Dict[Tuple[str, int], Any],
    store_by_kind: Mapping[str, Mapping[int, Any]],
    order: Sequence[Tuple[str, int]],
    admit_pages: Sequence[Tuple[int, int, int]],
    admit_slots: Sequence[Tuple[int, int, int]],
) -> None:
    """On-device incremental scatter of new pages/slots from ``store_by_kind`` into ``stacked``."""
    if not admit_pages and not admit_slots:
        return
    from jax.sharding import NamedSharding, PartitionSpec as P

    np, jnp = _np(), jax_mod.numpy
    repl_sh = NamedSharding(mesh, P())
    shard_b_spec = tuple(shard_b.spec) if spmd_mesh._is_named_sharding(shard_b) else ("b",)
    oob_rk = int(next(iter(stacked.values())).shape[0])

    def _pad_triples(triples: Sequence[Tuple[int, int, int]]) -> Tuple[Any, Any, Any]:
        cap = _bucket_admit_len(len(triples))
        r_np = np.full((cap,), oob_rk, np.int32)
        l_np = np.zeros((cap,), np.int32)
        g_np = np.zeros((cap,), np.int32)
        for i, (rk, loc, glb) in enumerate(triples):
            r_np[i], l_np[i], g_np[i] = int(rk), int(loc), int(glb)
        return (
            spmd_mesh.put_host_array_to_global_sharding(jax_mod, r_np, (cap,), repl_sh),
            spmd_mesh.put_host_array_to_global_sharding(jax_mod, l_np, (cap,), repl_sh),
            spmd_mesh.put_host_array_to_global_sharding(jax_mod, g_np, (cap,), repl_sh),
        )

    def _get_admit_fn(st_arr: Any, raw_arr: Any, cap: int) -> Any:
        raw_sh = pd_wire.arr_sharding(raw_arr)
        ck = (id(jax_mod), tuple(int(d) for d in st_arr.shape), str(st_arr.dtype), tuple(int(d) for d in raw_arr.shape), str(raw_arr.dtype), int(cap), shard_b, raw_sh)
        fn = _ADMIT_JITS[ck] if ck in _ADMIT_JITS else None
        if fn is None:
            def _body(st_a: Any, raw_a: Any, rk_i: Any, loc_i: Any, glb_i: Any) -> Any:
                vals = raw_a[jnp.clip(glb_i, 0, max(1, int(raw_a.shape[0])) - 1)].astype(st_a.dtype)
                return st_a.at[rk_i, loc_i].set(vals, mode="drop")

            fn = jax_mod.jit(_body, donate_argnums=(0,), out_shardings=shard_b)
            if len(_ADMIT_JITS) < 64:
                _ADMIT_JITS[ck] = fn
        return fn

    pg_ix = _pad_triples(admit_pages) if admit_pages else None
    sl_ix = _pad_triples(admit_slots) if admit_slots else None
    for kind, layer in order:
        ix = pg_ix if kind in _PAGE_POOL_KINDS else sl_ix
        if ix is None:
            continue
        lyr = int(layer)
        st_arr = stacked[(kind, lyr)]
        raw_arr = _prepare_pool_on_mesh(jax_mod, mesh, repl_sh, shard_b_spec, store_by_kind[kind][lyr])
        fn = _get_admit_fn(st_arr, raw_arr, int(ix[0].shape[0]))
        stacked[(kind, lyr)] = fn(st_arr, raw_arr, ix[0], ix[1], ix[2])


__all__ = [
    "DevicePoolView",
    "PoolShardingSpec",
    "ShardedPoolSpec",
    "ShardedSlotMeta",
    "alias_pool_on_mesh",
    "batch_scatter_staged_groups",
    "build_resident_sharded_pools",
    "incremental_admit",
    "local_page_rows",
    "pool_partition_spec",
    "sharded_slot_read",
    "sharded_slot_write",
    "try_incremental_layout",
    "unstack_pool_to_store_on_device",
    "verify_donated_alias_bytes",
]
