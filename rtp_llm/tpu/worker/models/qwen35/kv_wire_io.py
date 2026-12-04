# -*- coding: utf-8 -*-
"""Native-layout bucketed KV wire scatter/gather for Qwen3.5 full-attention layers."""
from __future__ import annotations

from contextlib import nullcontext
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from rtp_llm.tpu.protocol import (
    INPUT_CACHE_DEVICE_HIDDEN, INPUT_COMPUTE_LM_HEAD, INPUT_NEED_ALL_LOGITS, INPUT_RETURN_SAMPLED_TOKENS, MODE_PREFILL,
)
from rtp_llm.tpu.worker.models.qwen35.batching import RequestOwnerMap, rebalance_rank_slots
from rtp_llm.tpu.worker.models.qwen35.config import _m
from rtp_llm.tpu.worker.models.qwen35.pools import SpmdKvPool
from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import pd_wire as rt_pd, runner_base as rt_rb, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb

_WIRE_BUCKETS: Tuple[int, ...] = (1, 4, 16, 64, 128, 256, 512)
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
    pool: SpmdKvPool, om: Optional[RequestOwnerMap], blocks: Sequence[int], *, allocate: bool, stripe_cp: bool = False
) -> np.ndarray:
    ppr, kv_sh = int(pool.pages_per_rank), int(pool.kv_shards)
    if kv_sh <= 1 or om is None:
        return np.asarray([int(b) for b in blocks], dtype=np.int32)
    pos = [int(raw_b) for raw_b in blocks if int(raw_b) > 0]
    prot = tuple(pos)
    if allocate and stripe_cp:
        out_cp: List[int] = []
        for raw_b in blocks:
            b = int(raw_b)
            if b <= 0:
                out_cp.append(max(0, b))
            else:
                r_ex = om.rank_of_block(b)
                r_blk = r_ex if r_ex is not None else ((b - 1) % kv_sh)
                out_cp.append(r_blk * ppr + int(om.local_page(r_blk, b, protected=prot)))
        return np.asarray(out_cp, dtype=np.int32)
    fb_def = next((r for b in pos if (r := om.rank_of_block(b)) is not None), (pos[0] % kv_sh if pos else 0))
    if not allocate:
        fb = fb_def
    else:
        cap_ppr = min(ppr, int(om.pages_per_rank))
        uniq_pos = list(dict.fromkeys(pos))
        if len(uniq_pos) > cap_ppr:
            raise ValueError(f"Rank KV local page pool capacity ({cap_ppr}) < {len(uniq_pos)} blocks")
        counts = [sum(1 for b in uniq_pos if b in om._h2l[r]) for r in range(kv_sh)]
        if uniq_pos and max(counts) == len(uniq_pos):
            fb = counts.index(len(uniq_pos))
        else:
            if (cap_ppr - len(om._h2l[fb_def])) >= (len(uniq_pos) - counts[fb_def]):
                fb = fb_def
            else:
                fb = max(
                    range(kv_sh),
                    key=lambda r: (
                        (cap_ppr - len(om._h2l[r])) >= (len(uniq_pos) - counts[r]),
                        counts[r]
                        if (cap_ppr - len(om._h2l[r])) >= (len(uniq_pos) - counts[r])
                        else ((cap_ppr - len(om._h2l[r])) - (len(uniq_pos) - counts[r])),
                        cap_ppr - len(om._h2l[r]),
                        -((r - (pos[0] % kv_sh if pos else 0)) % kv_sh),
                    ),
                )
            drop = [b for b in uniq_pos if (rc := om.rank_of_block(b)) is not None and rc != fb]
            if drop:
                om.release_blocks(drop)
            need_fb = sum(1 for b in uniq_pos if b not in om._h2l[fb])
            if (deficit := need_fb - (cap_ppr - len(om._h2l[fb]))) > 0:
                rebalance_rank_slots(pool, om, fb, deficit, set(uniq_pos), max_cap=cap_ppr)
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
            from jax.sharding import PartitionSpec as P

            mesh = pool_sh.mesh if (pool_sh is not None and "mesh" in dir(pool_sh)) else None
            pool_sp = tuple(pool_sh.spec) if (pool_sh is not None and "spec" in dir(pool_sh)) else ()
            dp_ax = pool_sp[0] if (len(pool_sp) > 0 and pool_sp[0] is not None) else None
            tp_ax = pool_sp[2] if (len(pool_sp) > 2 and pool_sp[2] is not None) else None
            if mesh is not None and (full_fast or tp_ax is None):
                pool_p = P(*pool_sp)
                upd_p = P(None, *pool_sp[1:]) if (full_fast and len(pool_sp) > 1) else P()

                def _local_scatter(local_arr: Any, flat_idx: Any, upd_u16: Any) -> Any:
                    ppr = int(local_arr.shape[0])
                    if dp_ax is not None:
                        lo = jax_mod.lax.axis_index(dp_ax).astype(jnp.int32) * jnp.int32(ppr)
                        loc_ix = flat_idx - lo
                        valid = (flat_idx >= lo) & (flat_idx < lo + jnp.int32(ppr))
                    else:
                        loc_ix = flat_idx
                        valid = (flat_idx >= 0) & (flat_idx < jnp.int32(ppr))
                    safe_ix = jnp.where(valid, loc_ix, jnp.int32(ppr))
                    upd_bf = jax_mod.lax.bitcast_convert_type(upd_u16, jnp.bfloat16)
                    if full_fast:
                        patched = upd_bf.reshape((int(flat_idx.shape[0]),) + tuple(int(d) for d in local_arr.shape[1:]))
                    else:
                        cur = local_arr.at[safe_ix].get(mode="drop", fill_value=0)
                        cap, ps, hg, pk, da = cur.shape
                        cur_f = cur.reshape(cap, ps, hg * pk, da).at[:, :, h0 : h0 + lh2, :hd].set(upd_bf)
                        patched = cur_f.reshape(cap, ps, hg, pk, da)
                    return local_arr.at[safe_ix].set(patched, mode="drop")

                sm = rt_mesh.shard_map_compat(
                    jax_mod, _local_scatter, mesh=mesh, in_specs=(pool_p, P(), upd_p), out_specs=pool_p
                )
                fn = jax_mod.jit(sm, donate_argnums=(0,))
            else:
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
    full_fast = (not slice_heads) and (hd == da) and (lh2 == h_g * pk)
    gather = _get_gather_jit(jax, rep_sh, h0, lh2, hd, full_fast)
    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    with pool_lock:
        flat_slots = _resolve_flat_slots(pool, om, nb, allocate=False)
        padded_idx = np.full((cap,), int(pool.num_blocks), dtype=np.int32)
        padded_idx[:n_b] = flat_slots
        idx_dev = rt_mesh.put_to_target(jax, padded_idx, rep_sh)
        snaps = [gather(pool._layers[li], idx_dev) for li in nl]
    host_snaps = jax.device_get(snaps)
    parts: List[bytes] = []
    for raw_h in host_snaps:
        raw = np.asarray(raw_h, dtype=np.uint16)[:n_b]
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
    stripe_cp: bool = False,
    wait_for_completion: bool = True,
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
    full_fast = (not slice_heads) and (hd == da) and (lh2 == h_g * pk)
    scatter = _get_scatter_jit(jax, pool_sh, h0, lh2, hd, full_fast)
    upd_shape = (cap, ps, h_g, pk, da) if full_fast else (cap, ps, lh2, hd)
    upd_sh = (
        rt_mesh.make_sharding(pool.decode_mesh, (None, *pool.decode_spec[1:]))
        if (full_fast and len(pool.decode_spec) > 1)
        else rep_sh
    )
    upd_devs: List[Any] = []
    for idx in range(len(nl)):
        sub_np = np.zeros(upd_shape, dtype=np.uint16)
        raw_blk = np.frombuffer(mv[idx * seg : (idx + 1) * seg], dtype=np.uint16)
        if full_fast:
            sub_np[:n_b] = raw_blk.reshape(n_b, ps, h_g, pk, da)
        else:
            sub_np[:n_b] = raw_blk.reshape(n_b, ps, h_pad, da)[:, :, :lh2, :hd]
        upd_devs.append(rt_mesh.put_to_target(jax, sub_np, upd_sh))
    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    with pool_lock:
        flat_slots = _resolve_flat_slots(pool, om, nb, allocate=True, stripe_cp=stripe_cp)
        padded_idx = np.full((cap,), int(pool.num_blocks), dtype=np.int32)
        padded_idx[:n_b] = flat_slots
        idx_dev = rt_mesh.put_to_target(jax, padded_idx, rep_sh)
        updated: List[Any] = []
        for idx, li in enumerate(nl):
            new_arr = scatter(pool._layers[li], idx_dev, upd_devs[idx])
            pool.replace_layer(li, new_arr)
            updated.append(new_arr)
    if wait_for_completion and updated:
        jax.block_until_ready(updated)
    return exp


def prewarm_full_kv_wire(
    pool: Optional[SpmdKvPool], buckets: Sequence[int] = _WIRE_BUCKETS, *, draft_pool: Any = None
) -> None:
    if draft_pool is not None and "kv_pages" in dir(draft_pool) and draft_pool.kv_pages is not None:
        d_lim = wire_bucket_cap(int(draft_pool.kv_pages.shape[0]))
        d_bks = tuple(int(b) for b in buckets if int(b) <= d_lim) or (1,)
        draft_pool.kv_pages = rt_pd.prewarm_device_blocks_write(draft_pool.kv_pages, buckets=d_bks)
    if pool is None or not pool._layers:
        return
    import jax

    p_lim = wire_bucket_cap(int(pool.num_blocks))
    p_bks = tuple(int(b) for b in buckets if int(b) <= p_lim) or (1,)
    modes: List[Tuple[int, int, bool]] = [(1, 0, False)]
    if int(pool.tp_size) > 1 and int(pool.num_kv_heads) % int(pool.tp_size) == 0:
        modes.extend((int(pool.tp_size), r, True) for r in range(int(pool.tp_size)))
    pool_lock = pool._io_lock if "_io_lock" in dir(pool) else nullcontext()
    ready_outs: List[Any] = []
    for tp_sz, tp_rk, sl_h in modes:
        _, _, ps, h_g, pk, da, hd, lh2, h0, _, pool_sh, rep_sh = _full_geom(pool, [0], [0], tp_rk, tp_sz, sl_h)
        full_fast = (not sl_h) and (hd == da) and (lh2 == h_g * pk)
        upd_sh = (
            rt_mesh.make_sharding(pool.decode_mesh, (None, *pool.decode_spec[1:]))
            if (full_fast and len(pool.decode_spec) > 1)
            else rep_sh
        )
        gather = _get_gather_jit(jax, rep_sh, h0, lh2, hd, full_fast)
        scatter = _get_scatter_jit(jax, pool_sh, h0, lh2, hd, full_fast)
        for cap in p_bks:
            c = max(1, int(cap))
            idx_dev = rt_mesh.put_to_target(jax, np.full((c,), int(pool.num_blocks), dtype=np.int32), rep_sh)
            upd_shape = (c, ps, h_g, pk, da) if full_fast else (c, ps, lh2, hd)
            upd_dev = rt_mesh.put_to_target(jax, np.zeros(upd_shape, dtype=np.uint16), upd_sh)
            with pool_lock:
                g_out = gather(pool._layers[0], idx_dev)
                s_out = scatter(pool._layers[0], idx_dev, upd_dev)
                pool.replace_layer(0, s_out)
            ready_outs.append(g_out)
    ready_outs.append(pool._layers[0])
    if ready_outs:
        jax.block_until_ready(ready_outs)


def read_linear_wire_bytes(
    cfg: Any, lays: Tuple[int, ...], sdt: str, cdt: str, cyc: Any, glock: Any,
    blocks: Sequence[int], layers: Optional[Sequence[int]], tpr: int, tps: int, pd_role: str,
) -> bytes:
    nb = rt_pd.validate_linear_blocks(blocks, unique=False)
    nl = rt_pd.validate_layer_indices(layers, lays, "linear")
    nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    cdim, km1 = int(cfg.gdn_conv_dim), max(0, cfg.linear_conv_kernel_dim - 1)
    refs: List[Tuple[Any, Any]] = []
    dev_idx: List[Tuple[int, int, Any]] = []
    with glock:
        for l in nl:
            li = lays.index(l)
            for b in nb:
                if (sp := _m(cyc._staged_linear, (b, l))) is not None:
                    ssm, conv = sp[0], sp[1]
                elif (lp := cyc.linear_checkpoint_layer(b, li)) is not None:
                    ssm, conv = lp[0], lp[1]
                elif (st := _m(cyc._states, _m(cyc._blk_to_key, b, b))) is not None and st.recurrent[li] is not None and st.conv[li] is not None:
                    ssm, conv = st.recurrent[li], st.conv[li]
                elif b in cyc._active_linear_blocks or pd_role == "prefill":
                    raise RuntimeError(f"missing active linear/GDN state for block {b} (layer {l}): not in _staged_linear, _linear_ckpts, or _states")
                else:
                    ssm, conv = np.zeros((nv, dk, dv), np.float32), np.zeros((cdim, km1), np.float32)
                idx_r = len(refs)
                refs.append((ssm, conv))
                if rt_pd.is_jax_array(ssm):
                    dev_idx.append((idx_r, 0, ssm))
                if rt_pd.is_jax_array(conv):
                    dev_idx.append((idx_r, 1, conv))
    if dev_idx:
        jax, _, _ = w_sb.require_worker_jax()
        host_vals = jax.device_get([item[2] for item in dev_idx])
        for (idx_r, pos, _), hv in zip(dev_idx, host_vals):
            s_cur, c_cur = refs[idx_r]
            h_arr = np.asarray(hv)
            if pos == 0:
                refs[idx_r] = (h_arr[0] if h_arr.ndim == 4 else h_arr, c_cur)
            else:
                refs[idx_r] = (s_cur, h_arr[0] if h_arr.ndim == 3 else h_arr)
    norm_pairs = [
        (np.asarray(s[0] if s.ndim == 4 else s), np.asarray(c[0] if c.ndim == 3 else c))
        for s, c in refs
    ]
    if tps <= 1 and norm_pairs and sdt in ("float32", "bfloat16") and cdt in ("float32", "bfloat16"):
        m = len(norm_pairs)
        sb_n = nv * dv * dk * (4 if sdt == "float32" else 2)
        cb_n = km1 * cdim * (4 if cdt == "float32" else 2)
        buf = np.empty((m, sb_n + cb_n), dtype=np.uint8)
        s_view = buf[:, :sb_n].view(np.float32 if sdt == "float32" else np.uint16).reshape(m, nv, dv, dk) if sb_n > 0 else None
        c_view = buf[:, sb_n:].view(np.float32 if cdt == "float32" else np.uint16).reshape(m, km1, cdim) if cb_n > 0 else None
        for idx, (s, c) in enumerate(norm_pairs):
            if s_view is not None:
                s_view[idx] = np.asarray(s, dtype=np.float32).swapaxes(-1, -2) if sdt == "float32" else rt_pd.as_bf16_u16(s).swapaxes(-1, -2)
            if c_view is not None:
                c_view[idx] = np.asarray(c, dtype=np.float32).T if cdt == "float32" else rt_pd.as_bf16_u16(c).T
        return buf.tobytes()
    parts: List[bytes] = []
    for ssm, conv in norm_pairs:
        ssm_w, conv_w = rt_pd.slice_linear_tp_shard(
            np.ascontiguousarray(ssm.swapaxes(-1, -2)), np.ascontiguousarray(conv.T),
            tpr, tps, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
        )
        parts.append(rt_pd.pack_linear_block(ssm_w, conv_w, ssm_dtype=sdt, conv_dtype=cdt))
    return b"".join(parts)


def dispatch_qwen35_lm_head(
    runner: Any, hid: Any, aux: Any, eff: Mapping[str, Any], sl: Sequence[int], cu: Sequence[int],
    tot: int, mode: str, is_tv: bool, all_decode: bool, out_last_only: bool,
) -> rt_rb.SampledOutputFuture:
    want_lm = bool(_m(eff, INPUT_COMPUTE_LM_HEAD, False))
    want_sm = bool(_m(eff, INPUT_RETURN_SAMPLED_TOKENS, False))
    jax_m = w_sb.require_worker_jax()[0] if (mod_sampling._is_jax_array(hid) or mod_sampling._is_jax_array(runner._dec_lm_vh)) else None
    hid_lm = mod_mtp.align_array_to_ref(hid, runner._dec_lm_vh, jax_m)
    lm_sh = runner._dec_lm_vh.sharding if mod_sampling._is_jax_array(runner._dec_lm_vh) else None
    if not mod_sampling._is_jax_array(hid_lm) and lm_sh is not None and jax_m is not None:
        hid_lm = jax_m.device_put(hid_lm, lm_sh)
    ex = runner._executor
    if all_decode and runner.decode_buckets:
        samp_b = runner.decode_buckets
    elif is_tv and runner.mtp_enabled and ex is not None and ex._warmed_verify_qs:
        vq_b = {bb * q_v for bb in (runner.decode_buckets or ()) for q_v in ex._warmed_verify_qs}
        samp_b = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | vq_b))
    else:
        samp_b = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | ({int(ex._s_max)} if ex is not None else set())))
    if all_decode or out_last_only or int(hid_lm.shape[0]) == len(sl):
        sample_lm, valid_rows = hid_lm, len(sl)
    elif mode == MODE_PREFILL and not bool(_m(eff, INPUT_NEED_ALL_LOGITS, False)) and not is_tv and tot > len(sl) > 0:
        idx_list = [int(cu[i + 1]) - 1 for i in range(len(sl))]
        sample_lm, valid_rows = mod_sampling.compiled_gather_rows_bucketed(hid_lm, idx_list, buckets=samp_b, out_sharding=lm_sh), len(sl)
    else:
        sample_lm, valid_rows = hid_lm, tot
    sampled_out = mod_sampling.compiled_greedy_sample_chunked(sample_lm, runner._dec_lm_vh, buckets=samp_b, out_sharding=lm_sh, return_bucketed=True) if want_sm else None
    logits_out = mod_sampling.compiled_lm_head_logits(sample_lm, runner._dec_lm_vh, buckets=samp_b, out_sharding=lm_sh, return_bucketed=True) if (want_lm and not want_sm) else None
    return rt_rb.SampledOutputFuture(
        hid, aux, logits=logits_out, sampled_tokens=sampled_out,
        skip_aux_wire=bool(_m(eff, INPUT_CACHE_DEVICE_HIDDEN, False)),
        logits_rows=valid_rows, sampled_rows=valid_rows,
    )


def prewarm_qwen35_lm_head(runner: Any, pd_role: str) -> None:
    jax, _, jnp = w_sb.require_worker_jax()
    lm_vh = runner._dec_lm_vh
    ex = runner._executor
    lm_sh = lm_vh.sharding if mod_sampling._is_jax_array(lm_vh) else jax.sharding.SingleDeviceSharding(ex.primary_device)
    act_dt = jnp.bfloat16 if lm_vh.dtype in (jnp.bfloat16, jnp.uint16) else jnp.float32
    h_dim = int(lm_vh.shape[1])
    ready_lm: List[Any] = []
    if pd_role == "prefill":
        s_cap = max(8, int(ex._s_max))
        bks_ref = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | {int(ex._s_max)}))
        lm_b = tuple(sorted({1, *(b for b in bks_ref if b <= s_cap)}))
        for b in lm_b:
            dh = jax.device_put(jnp.zeros((b, h_dim), dtype=act_dt), lm_sh)
            if runner.supports_device_lm_head:
                ready_lm.append(mod_sampling.compiled_lm_head_logits(dh, lm_vh, buckets=bks_ref, out_sharding=lm_sh, return_bucketed=True))
            if runner.supports_device_sampling:
                ready_lm.append(mod_sampling.compiled_greedy_sample_chunked(dh, lm_vh, buckets=bks_ref, out_sharding=lm_sh, return_bucketed=True))
        for in_b in (ex._prefill_buckets if ex is not None else ()):
            dh_in = jax.device_put(jnp.zeros((int(in_b), h_dim), dtype=act_dt), lm_sh)
            for b_s in lm_b:
                if int(b_s) <= int(in_b):
                    ready_lm.append(mod_sampling.compiled_gather_rows_bucketed(dh_in, np.zeros((int(b_s),), dtype=np.int32), buckets=bks_ref, out_sharding=lm_sh))
    else:
        vq_b = {bb * q_v for bb in (runner.decode_buckets or ()) for q_v in ex._warmed_verify_qs} if (ex is not None and runner.mtp_enabled) else set()
        bks_dec = tuple(sorted(set(runner.decode_buckets or mod_sampling.DEFAULT_SAMPLE_BUCKETS)))
        s_cap = max([8, *bks_dec, *vq_b])
        for b in (x for x in bks_dec if x <= s_cap):
            dh = jax.device_put(jnp.zeros((b, h_dim), dtype=act_dt), lm_sh)
            if runner.supports_device_lm_head:
                ready_lm.append(mod_sampling.compiled_lm_head_logits(dh, lm_vh, buckets=bks_dec, out_sharding=lm_sh, return_bucketed=True))
            if runner.supports_device_sampling:
                ready_lm.append(mod_sampling.compiled_greedy_sample_chunked(dh, lm_vh, buckets=bks_dec, out_sharding=lm_sh, return_bucketed=True))
        if vq_b:
            bks_tv = tuple(sorted(set(mod_sampling.DEFAULT_SAMPLE_BUCKETS) | vq_b))
            for b in sorted(x for x in vq_b if x <= s_cap):
                dh = jax.device_put(jnp.zeros((b, h_dim), dtype=act_dt), lm_sh)
                if runner.supports_device_lm_head:
                    ready_lm.append(mod_sampling.compiled_lm_head_logits(dh, lm_vh, buckets=bks_tv, out_sharding=lm_sh, return_bucketed=True))
                if runner.supports_device_sampling:
                    ready_lm.append(mod_sampling.compiled_greedy_sample_chunked(dh, lm_vh, buckets=bks_tv, out_sharding=lm_sh, return_bucketed=True))
    if ready_lm:
        jax.block_until_ready(ready_lm)
