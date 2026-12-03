# -*- coding: utf-8 -*-
"""Native-layout bucketed KV wire scatter/gather for Qwen3.5 full-attention layers."""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.worker.models.qwen35.batching import RequestOwnerMap
from rtp_llm.tpu.worker.models.qwen35.pools import SpmdKvPool
from rtp_llm.tpu.worker.runtime import pd_wire as rt_pd
from rtp_llm.tpu.worker.runtime import spmd_mesh as rt_mesh

_WIRE_BUCKETS: Tuple[int, ...] = (1, 4, 16, 64, 128)
_IO_JIT_LOCK = threading.Lock()
_GATHER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_SCATTER_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def wire_bucket_cap(n: int) -> int:
    cnt = max(1, int(n))
    for b in _WIRE_BUCKETS:
        if cnt <= b:
            return b
    return 1 << (cnt - 1).bit_length()


def _resolve_flat_slots(
    pool: SpmdKvPool, om: Optional[RequestOwnerMap], blocks: Sequence[int], *, allocate: bool
) -> np.ndarray:
    ppr, kv_sh = int(pool.pages_per_rank), int(pool.kv_shards)
    if kv_sh <= 1 or om is None:
        return np.asarray([int(b) for b in blocks], dtype=np.int32)
    prot = tuple(int(b) for b in blocks if int(b) > 0)
    fb = next(
        (r for b in blocks if (r := om.rank_of_block(int(b))) is not None),
        (int(blocks[0]) % kv_sh if blocks else 0),
    )
    if allocate:
        cap_ppr = min(ppr, int(om.pages_per_rank))
        n_new = len({int(raw_b) for raw_b in blocks if int(raw_b) > 0 and om.rank_of_block(int(raw_b)) is None})
        if n_new > cap_ppr:
            raise ValueError(f"Rank {fb} KV local page pool capacity ({cap_ppr}) < {n_new} unallocated blocks")
    out: List[int] = []
    for raw_b in blocks:
        b = int(raw_b)
        found = -1
        for r in range(kv_sh):
            if b in om._h2l[r]:
                found = r * ppr + int(om._h2l[r][b])
                break
        if found >= 0:
            out.append(found)
        else:
            lp = int(om.local_page(fb, b, protected=prot)) if allocate else (b % ppr)
            out.append(fb * ppr + lp)
    return np.asarray(out, dtype=np.int32)


def _full_geom(
    pool: SpmdKvPool,
    blocks: Sequence[int],
    lyr_idxs: Optional[Sequence[int]],
    tp_rank: int,
    tp_size: int,
    slice_heads: bool,
) -> Tuple[List[int], List[int], int, int, int, int, int, int, int, int, Any, Any]:
    import jax

    nb = rt_pd.validate_block_ids(list(blocks), int(pool.num_blocks))
    nl = rt_pd.validate_layer_indices(
        None if lyr_idxs is None else list(lyr_idxs), range(len(pool.layer_indices)), "qwen35_full"
    )
    _, ps, hg_loc, pk, da = (int(x) for x in pool.local_shape)
    tp_m = int(pool.tp_size) if (int(pool.tp_size) > 1 and "tp" in pool.decode_mesh.axis_names) else 1
    h_g = hg_loc * tp_m
    kvh, hd = int(pool.num_kv_heads), da
    if slice_heads and int(tp_size) > 1 and kvh % int(tp_size) != 0:
        raise ValueError(f"num_kv_heads={kvh} not divisible by tp_size={tp_size}")
    lh2, h0 = (2 * (kvh // int(tp_size)), 2 * int(tp_rank) * (kvh // int(tp_size))) if slice_heads else (2 * kvh, 0)
    h_pad = ((lh2 + pk - 1) // pk) * pk if slice_heads else h_g * pk
    pool_sh = rt_mesh.make_sharding(pool.decode_mesh, tuple(pool.decode_spec))
    rep_sh = rt_mesh.make_sharding(pool.decode_mesh, ())
    return nb, nl, ps, h_g, pk, da, hd, lh2, h0, h_pad, pool_sh, rep_sh


def _get_gather_jit(jax_mod: Any, rep_sh: Any, h0: int, lh2: int, hd: int, full_fast: bool) -> Any:
    key = (id(jax_mod), rep_sh, int(h0), int(lh2), int(hd), bool(full_fast))
    with _IO_JIT_LOCK:
        fn = _GATHER_JIT_CACHE[key] if key in _GATHER_JIT_CACHE else None
        if fn is None:
            import jax.numpy as jnp

            def _gather(arr: Any, flat_idx: Any) -> Any:
                sub = arr.at[flat_idx].get(mode="drop", fill_value=0)
                if not full_fast:
                    cap, ps, hg, pk, da = sub.shape
                    sub = sub.reshape(cap, ps, hg * pk, da)[:, :, h0 : h0 + lh2, :hd]
                return jax_mod.lax.bitcast_convert_type(sub, jnp.uint16)

            fn = jax_mod.jit(_gather, out_shardings=rep_sh)
            if len(_GATHER_JIT_CACHE) < 128:
                _GATHER_JIT_CACHE[key] = fn
        return fn


def _get_scatter_jit(jax_mod: Any, pool_sh: Any, h0: int, lh2: int, hd: int, full_fast: bool) -> Any:
    key = (id(jax_mod), pool_sh, int(h0), int(lh2), int(hd), bool(full_fast))
    with _IO_JIT_LOCK:
        fn = _SCATTER_JIT_CACHE[key] if key in _SCATTER_JIT_CACHE else None
        if fn is None:
            import jax.numpy as jnp

            def _scatter(arr: Any, flat_idx: Any, upd_u16: Any) -> Any:
                upd_bf = jax_mod.lax.bitcast_convert_type(upd_u16, jnp.bfloat16)
                if full_fast:
                    patched = upd_bf.reshape((int(flat_idx.shape[0]),) + tuple(int(d) for d in arr.shape[1:]))
                else:
                    cur = arr.at[flat_idx].get(mode="drop", fill_value=0)
                    cap, ps, hg, pk, da = cur.shape
                    cur_f = cur.reshape(cap, ps, hg * pk, da).at[:, :, h0 : h0 + lh2, :hd].set(upd_bf)
                    patched = cur_f.reshape(cap, ps, hg, pk, da)
                return arr.at[flat_idx].set(patched, mode="drop")

            fn = jax_mod.jit(_scatter, donate_argnums=(0,), out_shardings=pool_sh)
            if len(_SCATTER_JIT_CACHE) < 128:
                _SCATTER_JIT_CACHE[key] = fn
        return fn


def spmd_read_full_layers(
    pool: SpmdKvPool,
    om: Optional[RequestOwnerMap],
    blocks: Sequence[int],
    lyr_idxs: Optional[Sequence[int]],
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    slice_heads: bool = False,
) -> bytes:
    import jax

    nb, nl, ps, h_g, pk, da, hd, lh2, h0, h_pad, _, rep_sh = _full_geom(
        pool, blocks, lyr_idxs, tp_rank, tp_size, slice_heads
    )
    n_b = len(nb)
    cap = wire_bucket_cap(n_b)
    flat_slots = _resolve_flat_slots(pool, om, nb, allocate=False)
    padded_idx = np.full((cap,), int(pool.num_blocks), dtype=np.int32)
    padded_idx[:n_b] = flat_slots
    idx_dev = rt_mesh.put_to_target(jax, padded_idx, rep_sh)
    full_fast = (not slice_heads) and (hd == da) and (lh2 == h_g * pk)
    gather = _get_gather_jit(jax, rep_sh, h0, lh2, hd, full_fast)
    lock_tag = ("qwen35_full", id(pool))
    parts: List[bytes] = []
    for li in nl:
        with rt_pd.get_layer_io_lock(lock_tag, li):
            raw_dev = gather(pool._layers[li], idx_dev)
            raw = np.asarray(rt_mesh.to_host_np(jax, raw_dev), dtype=np.uint16)[:n_b]
        if full_fast:
            parts.append(np.ascontiguousarray(raw).tobytes())
        else:
            pad = np.zeros((n_b, ps, h_pad, da), dtype=np.uint16)
            pad[:, :, :lh2, :hd] = raw
            parts.append(np.ascontiguousarray(pad if slice_heads else pad.reshape(n_b, ps, h_g, pk, da)).tobytes())
    return b"".join(parts)


def spmd_write_full_layers(
    pool: SpmdKvPool,
    om: Optional[RequestOwnerMap],
    blocks: Sequence[int],
    lyr_idxs: Optional[Sequence[int]],
    payload: bytes,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    slice_heads: bool = False,
) -> int:
    import jax

    nb, nl, ps, h_g, pk, da, hd, lh2, h0, h_pad, pool_sh, rep_sh = _full_geom(
        pool, blocks, lyr_idxs, tp_rank, tp_size, slice_heads
    )
    n_b = len(nb)
    seg = n_b * ps * h_pad * da * 2
    exp = len(nl) * seg
    mv = memoryview(payload)
    if len(mv) != exp:
        raise ValueError(f"payload size mismatch: got {len(mv)}, expected {exp}")
    cap = wire_bucket_cap(n_b)
    flat_slots = _resolve_flat_slots(pool, om, nb, allocate=True)
    padded_idx = np.full((cap,), int(pool.num_blocks), dtype=np.int32)
    padded_idx[:n_b] = flat_slots
    idx_dev = rt_mesh.put_to_target(jax, padded_idx, rep_sh)
    full_fast = (not slice_heads) and (hd == da) and (lh2 == h_g * pk)
    scatter = _get_scatter_jit(jax, pool_sh, h0, lh2, hd, full_fast)
    lock_tag = ("qwen35_full", id(pool))
    upd_shape = (cap, ps, h_g, pk, da) if full_fast else (cap, ps, lh2, hd)
    for idx, li in enumerate(nl):
        sub_np = np.zeros(upd_shape, dtype=np.uint16)
        raw_blk = np.frombuffer(mv[idx * seg : (idx + 1) * seg], dtype=np.uint16)
        if full_fast:
            sub_np[:n_b] = raw_blk.reshape(n_b, ps, h_g, pk, da)
        else:
            sub_np[:n_b] = raw_blk.reshape(n_b, ps, h_pad, da)[:, :, :lh2, :hd]
        upd_dev = rt_mesh.put_to_target(jax, sub_np, rep_sh)
        with rt_pd.get_layer_io_lock(lock_tag, li):
            new_arr = scatter(pool._layers[li], idx_dev, upd_dev)
            jax.block_until_ready(new_arr)
            pool.replace_layer(li, new_arr)
    return exp


def prewarm_full_kv_wire(
    pool: Optional[SpmdKvPool], buckets: Sequence[int] = _WIRE_BUCKETS
) -> None:
    if pool is None or not pool._layers:
        return
    import jax

    modes: List[Tuple[int, int, bool]] = [(1, 0, False)]
    if int(pool.tp_size) > 1 and int(pool.num_kv_heads) % int(pool.tp_size) == 0:
        modes.extend((int(pool.tp_size), r, True) for r in range(int(pool.tp_size)))
    lock_tag = ("qwen35_full", id(pool))
    for tp_sz, tp_rk, sl_h in modes:
        _, _, ps, h_g, pk, da, hd, lh2, h0, _, pool_sh, rep_sh = _full_geom(pool, [0], [0], tp_rk, tp_sz, sl_h)
        full_fast = (not sl_h) and (hd == da) and (lh2 == h_g * pk)
        gather = _get_gather_jit(jax, rep_sh, h0, lh2, hd, full_fast)
        scatter = _get_scatter_jit(jax, pool_sh, h0, lh2, hd, full_fast)
        for cap in buckets:
            c = max(1, int(cap))
            idx_dev = rt_mesh.put_to_target(jax, np.full((c,), int(pool.num_blocks), dtype=np.int32), rep_sh)
            upd_shape = (c, ps, h_g, pk, da) if full_fast else (c, ps, lh2, hd)
            upd_dev = rt_mesh.put_to_target(jax, np.zeros(upd_shape, dtype=np.uint16), rep_sh)
            with rt_pd.get_layer_io_lock(lock_tag, 0):
                g_out = gather(pool._layers[0], idx_dev)
                jax.block_until_ready(g_out)
                s_out = scatter(pool._layers[0], idx_dev, upd_dev)
                jax.block_until_ready(s_out)
                pool.replace_layer(0, s_out)
