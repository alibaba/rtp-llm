"""CP state-pool read cache, block selection, and slot compaction helpers."""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import torch

from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_prefetch import (
    _acquire_cp_buffer,
    _cp_tp_all_gather,
)

_CP_STATE_READ_SELECTION_CACHE = weakref.WeakKeyDictionary()
_T = torch.Tensor


def _buf(dev: torch.device, slot: str, shape, dt=torch.uint8) -> _T:
    return _acquire_cp_buffer(
        dev, slot, shape, dtype=dt, allow_grow=_cp.direct_collective_enabled()
    )


@dataclass(frozen=True)
class _CPStateReadSelection:
    """Selected state block IDs and compacted read block table for CP gather."""

    block_ids: _T
    read_block_table: _T
    compacted: bool = False


def _select_cp_state_read_tail_blocks(
    state_cache, block_table, *, seq_start_per_req, token_count, state_tokens_per_block
):
    bt0, ss0, stpb = block_table, seq_start_per_req, int(state_tokens_per_block)
    if token_count <= 1 or stpb <= 0 or bt0.dim() != 2 or int(bt0.shape[1]) <= 0:
        return None
    dev = state_cache.device
    bt = bt0.to(device=dev, dtype=torch.long).contiguous()
    B, max_blk = min(int(bt.shape[0]), int(ss0.numel())), int(bt.shape[1])
    read_bt = torch.zeros_like(bt)
    if B <= 0:
        return _CPStateReadSelection(bt.new_empty((0,)), read_bt.to(dtype=bt0.dtype))
    starts = ss0[:B].to(device=dev, dtype=torch.long).reshape(B)
    cols = (((starts - 1).clamp_min(0) // stpb) % max_blk).view(B, 1)
    bids = bt[:B].gather(1, cols).reshape(-1)
    ok = (starts > 0) & (bids > 0)
    bids = torch.where(ok, bids, torch.zeros_like(bids)).contiguous()
    idx = torch.arange(1, B + 1, device=dev, dtype=torch.long)
    sids = torch.where(ok, idx, torch.zeros(B, device=dev, dtype=torch.long))
    read_bt[:B].scatter_(1, cols, sids.view(B, 1).to(dtype=read_bt.dtype))
    return _CPStateReadSelection(bids, read_bt.to(dtype=bt0.dtype))


def _select_cp_state_read_blocks(
    state_cache,
    block_table,
    *,
    seq_start_per_req,
    token_count,
    state_tokens_per_block,
    compact=False,
):
    sel = None
    if seq_start_per_req is not None:
        sel = _select_cp_state_read_tail_blocks(
            state_cache,
            block_table,
            seq_start_per_req=seq_start_per_req,
            token_count=token_count,
            state_tokens_per_block=state_tokens_per_block,
        )
    if sel is None:
        bt = block_table.to(device=state_cache.device, dtype=torch.long).contiguous()
        flat = bt.reshape(-1)
        valid = flat > 0
        bids, rbt = flat[valid], torch.zeros_like(bt)
        if int(bids.numel()) > 0:
            rbt[valid.view_as(bt)] = torch.arange(
                1, int(bids.numel()) + 1, device=bt.device, dtype=rbt.dtype
            )
        sel = _CPStateReadSelection(bids, rbt.to(dtype=block_table.dtype))
    if not compact or sel.compacted or int(sel.block_ids.numel()) == 0:
        return sel
    act = torch.nonzero(sel.block_ids > 0).squeeze(-1)
    n_act = int(act.numel())
    if n_act == int(sel.block_ids.numel()):
        return _CPStateReadSelection(sel.block_ids, sel.read_block_table, True)
    rbt = sel.read_block_table
    rm = torch.zeros(int(sel.block_ids.numel()) + 1, dtype=rbt.dtype, device=rbt.device)
    if n_act > 0:
        rm[act + 1] = torch.arange(1, n_act + 1, dtype=rm.dtype, device=rm.device)
    new_rbt = rm.index_select(0, rbt.reshape(-1).long()).view_as(rbt).contiguous()
    return _CPStateReadSelection(
        sel.block_ids.index_select(0, act).contiguous(), new_rbt, True
    )


def _get_cp_sel(sc, bt, ss, tc, stpb, key) -> _CPStateReadSelection:
    sel = (
        _CP_STATE_READ_SELECTION_CACHE[key]
        if (key is not None and key in _CP_STATE_READ_SELECTION_CACHE)
        else None
    )
    if sel is None or not sel.compacted:
        sel = _select_cp_state_read_blocks(
            sc,
            bt,
            seq_start_per_req=ss,
            token_count=tc,
            state_tokens_per_block=stpb,
            compact=True,
        )
        if key is not None:
            try:
                _CP_STATE_READ_SELECTION_CACHE[key] = sel
            except TypeError:
                pass
    return sel


def _fill_cp_state_read_cache(rc, g, cp_sz: int, nb: int, leb: int, hid: int):
    rc[0].zero_()
    if nb > 0:
        rc[1:].view(nb, cp_sz, leb, hid).copy_(
            g.view(cp_sz, nb, leb, hid).permute(1, 0, 2, 3)
        )
    return rc


def _select_cp_payload(sc, bids, tail: int, cp_sz: int, slot=None):
    eb, hid = int(sc.shape[1]), int(sc.shape[2])
    is_tail = 0 < tail <= eb and tail < cp_sz * eb
    rows = tail if is_tail else eb
    if slot is not None:
        buf = _buf(sc.device, slot, (int(bids.numel()), rows, hid), dt=sc.dtype)
        if is_tail:
            buf.copy_(sc.index_select(0, bids)[:, eb - tail :])
        else:
            torch.index_select(sc, 0, bids, out=buf)
        return buf
    sel = sc.index_select(0, bids)
    return (sel[:, eb - tail :] if is_tail else sel).contiguous()


def _build_cp_full_state_read_cache(
    state_cache,
    block_table,
    cp_size,
    *,
    seq_start_per_req=None,
    token_count=0,
    state_tokens_per_block=0,
    selection_cache_key=None,
    tail_rows=0,
    read_cache_slot_key="compressor.state_read_cache",
    gathered_override=None,
    selection_override=None,
):
    sc, bt, gov, sov = state_cache, block_table, gathered_override, selection_override
    if cp_size <= 1 or bt is None or int(bt.numel()) == 0:
        return sc, bt
    if not sc.is_cuda:
        raise RuntimeError("CP-sliced DSV4 state-cache read requires CUDA state pools")
    leb, hid, key = int(sc.shape[1]), int(sc.shape[2]), selection_cache_key
    sel = sov or _get_cp_sel(
        sc, bt, seq_start_per_req, token_count, state_tokens_per_block, key
    )
    nb, feb, sk = int(sel.block_ids.numel()), cp_size * leb, read_cache_slot_key
    rc = _buf(sc.device, sk, (nb + 1, feb, hid), dt=sc.dtype)
    is_tail = 0 < tail_rows <= leb and tail_rows < feb
    if nb == 0 or is_tail:
        rc.zero_()
    if nb == 0:
        return rc, sel.read_block_table
    ag_kw = {
        "ag_fn": all_gather,
        "allow_into": _cp.direct_collective_enabled(),
        "err_pfx": "CP state read cache",
    }
    if is_tail:
        tsrc = (
            gov.reshape(cp_size, nb, tail_rows, hid)[cp_size - 1]
            if gov is not None
            else None
        )
        get_group = _cp.get_collective_group() if tsrc is None else None
        if (
            tsrc is None
            and _cp.direct_collective_enabled()
            and torch.distributed.is_initialized()
            and get_group is not None
        ):
            pg = get_group(Group.TP)
            ranks = torch.distributed.get_process_group_ranks(pg)
            if len(ranks) == cp_size:
                og, bsk = ranks[cp_size - 1], f"{sk}.tail_bcast"
                if torch.distributed.get_rank() == og:
                    tsrc = _select_cp_payload(
                        sc, sel.block_ids, tail_rows, cp_size, bsk
                    )
                else:
                    tsrc = _buf(sc.device, bsk, (nb, tail_rows, hid), sc.dtype)
                with record_function_range(
                    "dsv4.cp.broadcast.state_read_tail.sync.launch"
                ):
                    torch.distributed.broadcast(tsrc, src=og, group=pg)
        if tsrc is None:
            loc = _select_cp_payload(sc, sel.block_ids, tail_rows, cp_size).reshape(
                -1, hid
            )
            g = _cp_tp_all_gather(
                loc,
                loc.device,
                cp_size,
                hid,
                f"{sk}.tail_gathered",
                "dsv4.cp.all_gather.state_read_tail.sync",
                **ag_kw,
            )
            tsrc = g.view(cp_size, nb, tail_rows, hid)[cp_size - 1]
        rc[1:, feb - tail_rows :].copy_(tsrc)
        return rc, sel.read_block_table
    if gov is not None:
        g = gov.reshape(cp_size * nb * leb, hid)
    else:
        loc = _select_cp_payload(sc, sel.block_ids, 0, cp_size).reshape(nb * leb, hid)
        g = _cp_tp_all_gather(
            loc,
            loc.device,
            cp_size,
            hid,
            f"{sk}.full_gathered",
            "dsv4.cp.all_gather.state_read_cache.sync",
            **ag_kw,
        )
    return _fill_cp_state_read_cache(rc, g, cp_size, nb, leb, hid), sel.read_block_table


def _cp_sliced_state_read_needed(meta, cp_ctx, raw_disabled: bool) -> bool:
    if not (
        cp_ctx and cp_ctx.cp_size > 1 and cp_ctx.kv_cache_sharded and meta.has_prefix
    ):
        return False
    return raw_disabled or (
        not meta.can_skip_state_cache_read and bool(meta.any_cached_boundary_global)
    )


def _cache_cp_state_read_selection(
    meta, sc, bt, *, cp_ctx, token_count, state_tokens_per_block
):
    if sc is None or bt is None or meta.seq_start_per_req is None:
        return meta
    if _cp_sliced_state_read_needed(meta, cp_ctx, raw_disabled=False):
        with record_function_range("dsv4.fp8.compressor.meta.cp_state_read_selection"):
            _get_cp_sel(
                sc,
                bt,
                meta.seq_start_per_req,
                token_count,
                state_tokens_per_block,
                meta,
            )
    return meta


def _compact_slot_indices(
    pos, bi, s_sl, k_sl, ssr, pf, skip, wz, r, hi, hp, csz, crk, ob
):
    N, dev = int(pos.shape[0]), pos.device
    if N <= 0:
        return None, None, None, None, False
    if pos.is_cuda and torch.cuda.is_current_stream_capturing():
        return None, None, None, None, bool(pf and not skip)
    empty = pos.new_empty((0,), dtype=torch.int32)
    if (
        hi
        and hp
        and len(hi) == len(hp) == int(ssr.numel())
        and sum(map(int, hi)) == N
        and (csz <= 1 or ob > 0)
    ):
        raw_l, cac_l, act_l, any_g, cu_q = [], [], [], False, 0
        for Lb, Pb in zip(map(int, hi), map(int, hp)):
            off = (r - 1 - (Pb % r)) % r
            while off < Lb:
                p = Pb + off
                need = (not skip) and pf and Pb > 0 and (p - wz + 1) < Pb
                any_g = any_g or need
                if csz <= 1 or ((p // ob) % csz) == crk:
                    tok = cu_q + off
                    act_l.append(tok)
                    (cac_l if need else raw_l).append(tok)
                off += r
            cu_q += Lb
        if not act_l:
            return None, empty, empty, empty, any_g
        raw_t = torch.tensor(raw_l, dtype=torch.int32, device=dev) if raw_l else empty
        cac_t = torch.tensor(cac_l, dtype=torch.int32, device=dev) if cac_l else empty
        act_t = (
            torch.tensor(act_l, dtype=torch.int32, device=dev)
            if (cac_l and raw_l)
            else (cac_t if cac_l else raw_t)
        )
        return None, raw_t, cac_t, act_t, any_g

    act_st = (
        torch.nonzero(s_sl >= 0).squeeze(-1).to(torch.int32).contiguous()
        if N > 32
        else None
    )
    act_kv = torch.nonzero(k_sl >= 0).squeeze(-1).to(torch.int32).contiguous()
    if skip or not pf:
        return act_st, act_kv, empty, act_kv, False
    starts = ssr.to(device=dev, dtype=torch.long).reshape(-1)
    all_st = (
        starts.expand_as(pos)
        if int(starts.numel()) == 1
        else starts.index_select(0, bi.long())
    )
    g_need = (
        ((pos >= 0) & (((pos + 1) % int(r)) == 0))
        & (all_st > 0)
        & ((pos - wz + 1) < all_st)
    )
    if int(act_kv.numel()) == 0:
        return act_st, act_kv, empty, act_kv, bool(g_need.any().item())
    m = g_need.index_select(0, act_kv.long())
    return act_st, act_kv[~m], act_kv[m], act_kv, bool(g_need.any().item())


def _prepare_compressor_metadata_core(
    comp,
    pos,
    b_idx,
    has_prefix,
    is_batched,
    ss,
    cu,
    prefix_lengths_host,
    host_input_lengths,
    slot_map_fn,
    meta_cls,
):
    cp_ctx = comp._cp_ctx if comp._kv_cache_sharded else None
    cp_sz, cp_rk = (int(cp_ctx.cp_size), int(cp_ctx.cp_rank)) if cp_ctx else (1, 0)
    otpb = comp._kv_owner_tokens_per_block or comp._kv_tokens_per_block
    stpb, cr = comp._state_tokens_per_block, comp.compress_ratio
    fa = (pos, b_idx, comp._state_block_table, comp._state_eb)
    fb = (comp._kv_block_table, comp._kv_eb, cr, ss, cu, stpb, comp._kv_pool_rows())
    fk = {
        "kv_tokens_per_block": comp._kv_tokens_per_block,
        "cp_size": cp_sz,
        "cp_rank": cp_rk,
        "kv_owner_tokens_per_block": otpb,
    }
    s_sl, k_sl, t2r = slot_map_fn(*fa, *fb, **fk)
    h_pf = prefix_lengths_host
    if h_pf is None and comp._cp_ctx is not None:
        ctx = comp._cp_ctx
        if ctx.prefix_lengths_host is not None:
            h_pf = ctx.prefix_lengths_host
        elif ctx.prefix_lengths is None:
            h_pf = (int(ctx.prefix_length),)
    elif h_pf is None and ss.device.type == "cpu":
        h_pf = ss.tolist()
    h_pf = tuple(map(int, h_pf)) if h_pf is not None else None
    can_skip = (not has_prefix) or (
        not comp.overlap and bool(h_pf) and all((p % cr) == 0 for p in h_pf)
    )
    feb, tail = comp._state_eb * max(1, cp_sz), 0
    if comp.overlap and has_prefix and h_pf and stpb > cr and feb > cr:
        if all((p % stpb) == 0 and (p % feb) == 0 for p in h_pf):
            tail = cr
    h_in = host_input_lengths
    g_hi = cp_ctx.input_lengths_global_host if (h_in is None and cp_ctx) else None
    h_in = tuple(map(int, g_hi)) if g_hi is not None else h_in
    wsz = comp._window_size()
    act_st, raw_b, cac_b, act_b, any_g = _compact_slot_indices(
        pos,
        b_idx,
        s_sl,
        k_sl,
        ss,
        has_prefix,
        can_skip,
        wsz,
        cr,
        h_in,
        h_pf,
        cp_sz,
        cp_rk,
        otpb,
    )
    meta = meta_cls(
        pos,
        b_idx,
        s_sl,
        k_sl,
        t2r,
        has_prefix,
        is_batched,
        ss,
        cu,
        None,
        act_st,
        raw_b,
        cac_b,
        act_b,
        can_skip,
        tail,
        any_g,
    )
    return _cache_cp_state_read_selection(
        meta,
        comp._state_pool_3d,
        comp._state_block_table,
        cp_ctx=comp._cp_ctx,
        token_count=wsz,
        state_tokens_per_block=stpb,
    )


def _prepare_cp_state_read_payload_core(comp, meta, cp_ctx, slot_key: str):
    if not comp._cp_state_read_eligible(meta, cp_ctx):
        return None
    assert meta is not None and cp_ctx is not None
    sc, bt = comp._state_pool_3d, comp._state_block_table
    assert sc is not None and bt is not None
    sel = _get_cp_sel(
        sc,
        bt,
        meta.seq_start_per_req,
        comp._window_size(),
        comp._state_tokens_per_block,
        meta,
    )
    nb, tr = int(sel.block_ids.numel()), int(meta.cp_state_tail_rows)
    return (
        (None, 0, tr, sel)
        if nb == 0
        else (
            _select_cp_payload(sc, sel.block_ids, tr, int(cp_ctx.cp_size), slot_key),
            nb,
            tr,
            sel,
        )
    )


def _finalize_cp_state_read_cache_core(
    comp, meta, cp_ctx, prepared, gathered_payload, read_cache_slot_key: str
):
    if prepared is None and not comp._cp_state_read_eligible(meta, cp_ctx):
        return None
    sc, bt = comp._state_pool_3d, comp._state_block_table
    if meta is None or cp_ctx is None or sc is None or bt is None:
        return None
    kw = {
        "selection_cache_key": meta if prepared is None else None,
        "tail_rows": int(meta.cp_state_tail_rows) if prepared is None else prepared[2],
        "read_cache_slot_key": read_cache_slot_key,
        "gathered_override": None if prepared is None else gathered_payload,
        "selection_override": None if prepared is None else prepared[3],
    }
    return comp._build_read_cache(meta.seq_start_per_req, cp_ctx, **kw)


def _run_compressor_launch_core(
    comp,
    kv_flat,
    score_flat,
    meta,
    seq_start,
    unpad_restore,
    state_read_cache_override,
    save_fn,
    fused_fn,
) -> None:
    if not comp._has_pools() or int(meta.positions.shape[0]) == 0:
        return
    cos_sin = comp._cos_sin_cache
    assert cos_sin is not None
    with record_function_range("dsv4.fp8.compressor.launch.save_partial_states"):
        save_fn(
            kv_flat,
            score_flat,
            comp.ape,
            meta.positions,
            comp._state_pool_3d,
            meta.state_slots,
            comp.compress_ratio,
            unpad_restore,
            meta.active_state_indices,
        )

    ss_m, cu_m = meta.seq_start_per_req, meta.cu_seq_per_req
    use_v = meta.is_batched and ss_m is not None and cu_m is not None
    raw_dis = (seq_start is None) and not use_v
    eff_sp = 0 if (raw_dis or use_v) else seq_start
    eff_ss, eff_cu = (ss_m if use_v else None), (cu_m if use_v else None)
    sr, br = comp._resolve_read_cache(
        meta,
        eff_ss,
        raw_disabled=raw_dis,
        state_read_cache_override=state_read_cache_override,
    )
    rb, cb, sp3, sbt, passes = (
        meta.raw_boundary_indices,
        meta.cached_boundary_indices,
        comp._state_pool_3d,
        comp._state_block_table,
        [],
    )
    if not raw_dis and rb is not None and cb is not None:
        if int(rb.numel()) > 0:
            passes.append((sp3, sbt, False, False, rb))
        if int(cb.numel()) > 0:
            passes.append((sr, br, False, True, cb))
    else:
        may = raw_dis or (meta.has_prefix and not meta.can_skip_state_cache_read)
        passes.append((sr, br, raw_dis, may, meta.active_boundary_indices))

    c1 = (meta.token_to_req, meta.positions, meta.state_slots)
    c2 = (comp.norm.weight, comp.norm_eps, cos_sin, comp._kv_pool_view)
    c3 = (meta.kv_slots, kv_flat, score_flat, comp.ape, eff_sp)
    wkw = {
        "head_dim": comp.head_dim,
        "rope_head_dim": comp.rope_head_dim,
        "compress_ratio": comp.compress_ratio,
        "overlap": comp.overlap,
        "seq_start_per_req": eff_ss,
        "cu_seq_per_req": eff_cu,
        "state_tokens_per_block": comp._state_tokens_per_block,
        "unpad_restore": unpad_restore,
    }
    for sc, bt, dis_raw, may, act in passes:
        with record_function_range("dsv4.fp8.compressor.launch.compress_kv_write"):
            fused_fn(
                sc,
                *c1,
                bt,
                *c2,
                *c3,
                dis_raw,
                **wkw,
                may_use_cache=may,
                active_token_indices=act,
            )
