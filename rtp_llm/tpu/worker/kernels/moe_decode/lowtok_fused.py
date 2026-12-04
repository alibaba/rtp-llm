# SPDX-License-Identifier: Apache-2.0
"""Fused low-token MoE decode Pallas kernel (U-M6)."""

from __future__ import annotations

import functools
from typing import Optional

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_opts import (
    _LANE, _ROW_TILE, _VMEM_FRACTION, LowtokDecodeOpts, _coeff_from_topk, _pad_route_logits,
    ring_units_for_w13_parts, select_topk_table, vmem_budget_limit,
)
from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_slots import (
    plan_lowtok_decode_ring, prep_lowtok_w4_inputs, shared_tile_width,
)

__all__ = ["fused_moe_decode_lowtok"]


def _advance(idx, part, by, units):
    p = part + by
    wrap = p >= units
    return jnp.where(wrap, idx + 1, idx), jnp.where(wrap, p - units, p)


def _fused_lowtok_kernel(
    meta_ref, rank_ref, x_ref, route_in_ref, shared_gate_ref, w1_hbm, w2_hbm, w1_scale_hbm, w2_scale_hbm,
    shared_w1_hbm, shared_w1_scale_hbm, shared_w2_hbm, shared_w2_scale_hbm, out_ref, *scratch,
    m: int, h: int, i: int, i_s: int, w_s: int, n_sblk: int, s_bufs: int,
    experts: int, parts: int, n_ranks: int, weight_dtype, act_q_dtype,
    rows: Optional[int], ib: Optional[int], n_chunk: int, q_block: int,
    topk: Optional[int], routed_scale: float, g1: int, g2: int, cast_w: bool, ep_axis: Optional[str] = None,
):
    if topk is None:
        coeff_ref, estart = route_in_ref, jnp.int32(0)
    else:
        coeff_ref, hits_v, hits_s, hit_sem, *scratch = scratch
        estart = meta_ref[0]
    (
        w13_buf, w2_buf, s13_buf, s2_buf, h_acc, sw1_v, sw1s_v, sw2_v, sw2s_v, xq_ref, xs_ref,
        acc_ref, acc_bf16, recv, red, ids_ref, w13_sem, w2_sem, shared_sem, sw2s_sem, a2a_send, a2a_recv, ag_send, ag_recv,
    ) = scratch
    w = i if ib is None else ib
    nblk = 1 if ib is None else i // ib
    half, units_per_blk, me, chunk = w // parts, ring_units_for_w13_parts(parts), rank_ref[0], h // n_ranks
    qmax = float(jnp.finfo(act_q_dtype).max)
    lane_128 = lax.broadcasted_iota(jnp.int32, (m, _LANE), 1)
    barrier = pltpu.get_barrier_semaphore()
    dev_id = (lambda d: {ep_axis: jnp.int32(d)}) if ep_axis is not None else (lambda d: (jnp.int32(d),))
    for d in range(n_ranks):
        pl.semaphore_signal(barrier, inc=1, device_id=dev_id(d), device_id_type=pl.DeviceIdType.MESH)

    def _gu_copies(w_src, s_src, w_dst, s_dst, sem_row, gcol, ucol, width):
        return (
            pltpu.make_async_copy(w_src.at[:, pl.ds(gcol, width)], w_dst.at[:, pl.ds(0, width)], sem_row.at[0]),
            pltpu.make_async_copy(w_src.at[:, pl.ds(ucol, width)], w_dst.at[:, pl.ds(width, width)], sem_row.at[1]),
            pltpu.make_async_copy(s_src.at[:, pl.ds(gcol, width)], s_dst.at[:, pl.ds(0, width)], sem_row.at[2]),
            pltpu.make_async_copy(s_src.at[:, pl.ds(ucol, width)], s_dst.at[:, pl.ds(width, width)], sem_row.at[3]),
        )

    def sh_copies(sb):
        slot = sb % s_bufs
        if n_sblk == 1:
            return (
                pltpu.make_async_copy(shared_w1_hbm, sw1_v.at[0], shared_sem.at[0, 0]),
                pltpu.make_async_copy(shared_w1_scale_hbm, sw1s_v.at[0], shared_sem.at[0, 1]),
                pltpu.make_async_copy(shared_w2_hbm, sw2_v.at[0], shared_sem.at[0, 2]),
            )
        gcol, ucol = pl.multiple_of(sb * w_s, w_s), pl.multiple_of(i_s + sb * w_s, w_s)
        return (*_gu_copies(shared_w1_hbm, shared_w1_scale_hbm, sw1_v.at[slot], sw1s_v.at[slot], shared_sem.at[slot], gcol, ucol, w_s), pltpu.make_async_copy(shared_w2_hbm.at[pl.ds(gcol, w_s), :], sw2_v.at[slot], shared_sem.at[slot, 4]))

    sw2s_cp = pltpu.make_async_copy(shared_w2_scale_hbm, sw2s_v, sw2s_sem.at[0])
    sw2s_cp.start()
    for cp in sh_copies(jnp.int32(0)):
        cp.start()
    acc_ref[...] = jnp.zeros((m, h), jnp.float32)
    for k in range(0, h, q_block):
        xb = x_ref[:, k : k + q_block].astype(jnp.float32)
        xsc = jnp.max(jnp.abs(xb), axis=1, keepdims=True) / qmax
        xq_ref[:, k : k + q_block] = jnp.clip(xb * jnp.where(xsc == 0, 0.0, 1.0 / xsc), -qmax, qmax).astype(act_q_dtype)
        xs_ref[k // q_block] = jnp.broadcast_to(xsc, (m, 128))
    if topk is not None:
        wt = select_topk_table(route_in_ref[...], topk, from_logits=True)
        if routed_scale != 1.0:
            wt = wt * jnp.float32(routed_scale)
        coeff_ref[...] = wt
        hits_v[...] = jnp.where(jnp.any(wt != 0, axis=0, keepdims=True), 1, 0).astype(jnp.int32)
        hcp = pltpu.make_async_copy(hits_v, hits_s, hit_sem.at[0])
        hcp.start()
        hcp.wait()

    def compact(e, cnt):
        flag = (hits_s[0, estart + e] != 0) if topk is not None else (meta_ref[e] != 0)

        @pl.when(flag)
        def _rec():
            ids_ref[cnt] = e

        return cnt + flag.astype(jnp.int32)

    count = lax.fori_loop(0, experts, compact, jnp.int32(0))
    total_blks = count * nblk
    total_units = total_blks * units_per_blk

    def first_mm(w1_mat, s13_blk=None, is_routed: bool = False):
        acc1 = None
        s13_arr = s13_blk[...] if s13_blk is not None else None
        rows_g1 = lax.broadcasted_iota(jnp.int32, (int(s13_arr.shape[0]), 1), 0) if s13_arr is not None else None
        for k in range(0, h, q_block):
            wm = w1_mat[k : k + q_block, :]
            if cast_w and is_routed:
                wm = wm.astype(act_q_dtype)
            p = jnp.matmul(xq_ref[:, k : k + q_block], wm, preferred_element_type=jnp.float32)
            xs = xs_ref[k // q_block]
            p = p * jnp.concatenate([xs] * (p.shape[1] // 128), axis=1)
            if s13_arr is not None:
                s_row = jnp.sum(s13_arr * (rows_g1 == ((k * g1) // h)).astype(jnp.float32), axis=0, keepdims=True)
                p = p * s_row
            acc1 = p if acc1 is None else acc1 + p
        return acc1

    def down_accum(mid, w2_mat, s2_row, g_rows: int = 1, g_base=0, is_routed: bool = False):
        width = mid.shape[1]
        qa = min((i // g_rows) if g_rows > 1 else q_block, width)
        blks = []
        for k in range(0, width, qa):
            b = mid[:, k : k + qa]
            ms = jnp.max(jnp.abs(b), axis=1, keepdims=True) / qmax
            blks.append((jnp.clip(b * jnp.where(ms == 0, 0.0, 1.0 / ms), -qmax, qmax).astype(act_q_dtype), ms))
        rows_g2 = lax.broadcasted_iota(jnp.int32, (int(s2_row.shape[0]), 1), 0) if g_rows > 1 else None
        for n in range(0, h, n_chunk):
            acc2 = None
            s2_blk = s2_row[:, n : n + n_chunk]
            for bi, (mq, ms) in enumerate(blks):
                wm = w2_mat[bi * qa : (bi + 1) * qa, n : n + n_chunk]
                if cast_w and is_routed:
                    wm = wm.astype(act_q_dtype)
                p = jnp.matmul(mq, wm, preferred_element_type=jnp.float32) * ms
                if g_rows > 1:
                    p = p * jnp.sum(s2_blk * (rows_g2 == (g_base + bi)).astype(jnp.float32), axis=0, keepdims=True)
                acc2 = p if acc2 is None else acc2 + p
            acc_ref[:, n : n + n_chunk] += (acc2 * s2_blk) if g_rows == 1 else acc2

    def blk_copies(b_idx, part):
        e = ids_ref[b_idx] if ib is None else ids_ref[b_idx // nblk]
        b_off = 0 if ib is None else (b_idx % nblk) * w
        slot = jnp.minimum(part, parts - 1)
        s1_ref = w1_scale_hbm.at[e] if g1 > 1 else w1_scale_hbm.at[e, 0]
        s2_ref = w2_scale_hbm.at[e] if g2 > 1 else w2_scale_hbm.at[e, 0]
        if parts == 2:
            scol = pl.multiple_of(b_off + slot * i, w)
            w13_cp = (
                pltpu.make_async_copy(w1_hbm.at[e, :, pl.ds(scol, w)], w13_buf.at[slot], w13_sem.at[slot, 0]),
                pltpu.make_async_copy(s1_ref.at[:, pl.ds(scol, w)], s13_buf.at[slot], w13_sem.at[slot, 1]),
            )
        elif parts == 1 and ib is None:
            w13_cp = (
                pltpu.make_async_copy(w1_hbm.at[e], w13_buf.at[0], w13_sem.at[0, 0]),
                pltpu.make_async_copy(s1_ref, s13_buf.at[0], w13_sem.at[0, 1]),
            )
        else:
            w13_cp = _gu_copies(w1_hbm.at[e], s1_ref, w13_buf.at[slot], s13_buf.at[slot], w13_sem.at[slot], pl.multiple_of(b_off + slot * half, half), pl.multiple_of(i + b_off + slot * half, half), half)
        wrow = pl.multiple_of(b_off, w)
        w2_cp = (
            pltpu.make_async_copy(w2_hbm.at[e, pl.ds(wrow, w)], w2_buf.at[0], w2_sem.at[0, 0]),
            pltpu.make_async_copy(s2_ref, s2_buf.at[0], w2_sem.at[0, 1]),
        )
        return w13_cp, w2_cp

    def _run_u(b_idx, part, wait: bool):
        w13_cp, w2_cp = blk_copies(b_idx, part)
        @pl.when(part < parts)
        def _u13():
            for c in w13_cp:
                c.wait() if wait else c.start()
        @pl.when(part == parts)
        def _u2():
            for c in w2_cp:
                c.wait() if wait else c.start()

    @pl.when(count > 0)
    def _prime():
        for ahead in range(units_per_blk - 1):
            @pl.when(ahead < total_units)
            def _p(ahead=ahead):
                _run_u(jnp.int32(0), jnp.int32(ahead), False)

    sw2s_cp.wait()
    scoeff = jnp.max(shared_gate_ref[...], axis=1, keepdims=True)
    sw2s_arr = sw2s_v[...]

    def _sh_body(sb, _):
        slot = sb % s_bufs
        if n_sblk > 1:
            @pl.when(sb + 1 < n_sblk)
            def _pf_sh():
                for cp in sh_copies(sb + 1):
                    cp.start()
        for cp in sh_copies(sb):
            cp.wait()
        s_gu = first_mm(sw1_v.at[slot]) * sw1s_v[slot]
        s_mid = jnp.where(scoeff != 0, jax.nn.silu(s_gu[:, :w_s]) * s_gu[:, w_s:] * scoeff, 0.0)
        down_accum(s_mid, sw2_v.at[slot], sw2s_arr)
        return None

    if n_sblk == 1:
        _sh_body(jnp.int32(0), None)
    else:
        lax.fori_loop(0, n_sblk, _sh_body, None)

    def route_coeff(e):
        g = estart + e
        blk = pl.multiple_of((g >> 7) << 7, _LANE)
        return jnp.sum(jnp.where(lane_128 + blk == g, coeff_ref[:, pl.ds(blk, _LANE)], 0.0), axis=1, keepdims=True)

    @pl.when(count > 0)
    def _run_routed():
        def u_body(u, carry):
            b_idx, part = carry
            e = ids_ref[b_idx] if ib is None else ids_ref[b_idx // nblk]
            @pl.when(u + units_per_blk - 1 < total_units)
            def _pf():
                _run_u(*_advance(b_idx, part, units_per_blk - 1, units_per_blk), False)
            _run_u(b_idx, part, True)
            if parts == 2:
                @pl.when(part == 0)
                def _g():
                    res = first_mm(w13_buf.at[0], s13_buf.at[0] if g1 > 1 else None, is_routed=True)
                    h_acc[...] = jax.nn.silu(res if g1 > 1 else res * s13_buf[0])
                @pl.when(part == 1)
                def _u():
                    res = first_mm(w13_buf.at[1], s13_buf.at[1] if g1 > 1 else None, is_routed=True)
                    h_acc[...] = h_acc[...] * (res if g1 > 1 else res * s13_buf[1])
                @pl.when(part == 2)
                def _d():
                    cf = route_coeff(e)
                    gb = 0 if (ib is None or g2 <= 1) else ((b_idx % nblk) * w) // (i // g2)
                    down_accum(jnp.where(cf != 0, h_acc[...] * cf, 0.0), w2_buf.at[0], s2_buf[0], g_rows=g2, g_base=gb, is_routed=True)
            else:
                for p in range(parts):
                    @pl.when(part == p)
                    def _gu(p=p):
                        res = first_mm(w13_buf.at[p], s13_buf.at[p] if g1 > 1 else None, is_routed=True)
                        gu = res if g1 > 1 else res * s13_buf[p]
                        col = p * half
                        h_acc[:, col : col + half] = gu[:, :half]
                        h_acc[:, w + col : w + col + half] = gu[:, half:]
                @pl.when(part == parts)
                def _d():
                    act = jax.nn.silu(h_acc[:, :w]) * h_acc[:, w:]
                    cf = route_coeff(e)
                    gb = 0 if (ib is None or g2 <= 1) else ((b_idx % nblk) * w) // (i // g2)
                    down_accum(jnp.where(cf != 0, act * cf, 0.0), w2_buf.at[0], s2_buf[0], g_rows=g2, g_base=gb, is_routed=True)
            return _advance(b_idx, part, 1, units_per_blk)
        lax.fori_loop(0, total_units, u_body, (jnp.int32(0), jnp.int32(0)))

    def a2a_sum(send_slice, dst):
        pl.semaphore_wait(barrier, n_ranks)
        cps = [
            pltpu.make_async_remote_copy(
                send_slice(d), recv.at[me], a2a_send.at[d], a2a_recv,
                device_id=dev_id(d), device_id_type=pl.DeviceIdType.MESH,
            )
            for d in range(n_ranks)
        ]
        for c in cps:
            c.start()
        pltpu.make_async_copy(recv, recv, a2a_recv).wait()
        s_acc = recv[0].astype(jnp.float32)
        for s in range(1, n_ranks):
            s_acc = s_acc + recv[s].astype(jnp.float32)
        dst[...] = s_acc.astype(dst.dtype)
        for c in cps:
            c.wait_send()

    if rows is not None:
        for d in range(n_ranks):
            acc_bf16[d, :rows, :] = acc_ref[d * rows : (d + 1) * rows, :].astype(acc_bf16.dtype)
        a2a_sum(lambda d: acc_bf16.at[d], out_ref)
        return
    acc_bf16[...] = acc_ref[...].astype(acc_bf16.dtype)
    a2a_sum(lambda d: acc_bf16.at[:, pl.ds(d * chunk, chunk)], red)
    col = pl.multiple_of(me * chunk, chunk)
    gathers = [
        pltpu.make_async_remote_copy(
            red, out_ref.at[:, pl.ds(col, chunk)], ag_send.at[d], ag_recv,
            device_id=dev_id(d), device_id_type=pl.DeviceIdType.MESH,
        )
        for d in range(n_ranks)
    ]
    for c in gathers:
        c.start()
    pltpu.make_async_copy(out_ref, out_ref, ag_recv).wait()
    for c in gathers:
        c.wait_send()


def fused_moe_decode_lowtok(
    rank, hidden, w1, w2, w1_scale, w2_scale,
    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_gate_weight, topk_weights=None, topk_ids=None, *,
    n_ranks: int, expert_start=None, scatter_rows: bool = False, routed_scale: float = 1.0,
    i_block: Optional[int] = None, n_chunk: int = 512, q_block: int = 512,
    router_logits=None, topk: Optional[int] = None,
    w13_parts: Optional[int] = None, vmem_fraction: Optional[float] = None, interpret: bool = False,
    ep_axis: Optional[str] = None, lowtok_opts: Optional[LowtokDecodeOpts] = None,
    shared_i_block: Optional[int] = None,
):
    """Fused MoE decode with `_ROW_TILE=8`, 3-unit `w13_parts` ring, tiled `shared_w1/w2`, and 0.75 VMEM cap."""
    tokens, h = hidden.shape
    experts, i, _ = w2.shape
    row_tile = int(lowtok_opts.row_tile) if lowtok_opts is not None else _ROW_TILE
    eff_vf = lowtok_opts.vmem_fraction if (vmem_fraction is None and lowtok_opts is not None) else vmem_fraction
    frac = _VMEM_FRACTION if eff_vf is None else float(eff_vf)
    eff_parts = w13_parts if (w13_parts is not None or lowtok_opts is None) else (None if lowtok_opts.use_w13_parts_ring else 1)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"vmem_fraction must be in (0, 1], got {eff_vf!r}")
    if (topk_weights is None) != (topk_ids is None):
        raise ValueError("topk_weights and topk_ids must both be provided or both omitted")
    if router_logits is not None:
        if topk_weights is not None:
            raise ValueError("Pass either (topk_weights, topk_ids) or (router_logits, topk), not both")
        if type(topk) is not int or topk <= 0 or topk > router_logits.shape[1]:
            raise ValueError(f"Invalid topk={topk!r} for router_logits {router_logits.shape}")
        if router_logits.shape[0] != tokens or router_logits.shape[1] < experts:
            raise ValueError(f"Incompatible router_logits shape {router_logits.shape} for tokens={tokens}, E={experts}")
    elif topk_weights is None:
        raise ValueError("Either (topk_weights, topk_ids) or (router_logits, topk) is required")
    rows = tokens // n_ranks if scatter_rows else None
    pad = (-tokens) % row_tile
    m = tokens + pad
    if pad:
        hidden = jnp.pad(hidden, ((0, pad), (0, 0)))
    if router_logits is not None:
        eg = router_logits.shape[1]
        rlanes = eg + (-eg) % _LANE
        route_in = _pad_route_logits(router_logits, pad, rlanes, jnp)
        meta = jnp.zeros((1,), jnp.int32) if expert_start is None else jnp.asarray(expert_start, jnp.int32).reshape(1)
        topk_sc = (
            pltpu.VMEM((m, rlanes), jnp.float32), pltpu.VMEM((1, rlanes), jnp.int32),
            pltpu.SMEM((1, rlanes), jnp.int32), pltpu.SemaphoreType.DMA((1,)),
        )
        k_arg = int(topk)
    else:
        if pad:
            topk_weights = jnp.pad(topk_weights, ((0, pad), (0, 0)))
            topk_ids = jnp.pad(topk_ids, ((0, pad), (0, 0)))
        coeff = _coeff_from_topk(topk_ids, topk_weights, experts, expert_start, routed_scale, hidden.dtype, jnp)
        meta = jnp.any(coeff != 0, axis=0).astype(jnp.int32)
        rlanes = experts + (-experts) % _LANE
        route_in, topk_sc, k_arg = jnp.pad(coeff, ((0, 0), (0, rlanes - experts))), (), None
    if shared_gate_weight is None:
        shared_gate = jnp.ones((m, 128), jnp.float32)
    else:
        sgd = jnp.dot(hidden, shared_gate_weight.astype(hidden.dtype), preferred_element_type=jnp.float32)
        shared_gate = jnp.broadcast_to(jax.nn.sigmoid(sgd), (m, 128))
    i_s = int(shared_w2.shape[0])
    w_s = shared_tile_width(i_s) if shared_i_block is None else int(shared_i_block)
    if w_s <= 0 or (i_s % w_s) != 0 or (w_s < i_s and (w_s % _LANE) != 0):
        raise ValueError(f"shared_i_block={w_s} must divide i_s={i_s} in {_LANE}-lane blocks")
    n_sblk = i_s // w_s
    s_bufs = 2 if n_sblk > 1 else 1
    weight_dtype = w1.dtype
    s1_in, s2_in, g1, g2, g1_pad, g2_pad, cast_w, act_q_dt, sw_dt, q_blk = prep_lowtok_w4_inputs(
        w1, w1_scale, w2, w2_scale, shared_w1, q_block, interpret, jax, jnp,
    )
    cap = (64 << 20) if interpret else int(pltpu.get_tpu_info().vmem_capacity_bytes)
    ib, parts = plan_lowtok_decode_ring(
        m, h, i, i_s, experts, n_ranks, act_q_dt, i_block=i_block, w13_parts=eff_parts, q_block=q_blk,
        vmem_fraction=frac, vmem_capacity=cap, route_lanes=rlanes, in_kernel_topk=(k_arg is not None),
        shared_i_block=w_s, scatter_rows=bool(rows is not None),
    )
    w = i if ib is None else ib
    half, chunk = w // parts, h // n_ranks
    h_cols = w if parts == 2 else 2 * w
    if rows is None:
        wire, out_rows = (hidden.dtype if m % 16 == 0 else jnp.float32), m
        acc_bf16_shape, recv_shape, red_shape = (m, h), (n_ranks, m, chunk), (m, chunk)
    else:
        wire = hidden.dtype if rows % 16 == 0 else jnp.float32
        out_rows = rows if rows % 16 == 0 else -(-rows // 8) * 8
        acc_bf16_shape = recv_shape = (n_ranks, out_rows, h)
        red_shape = (8, 128)
    w13_sem_w = 2 if (parts == 2 or (parts == 1 and ib is None)) else 4
    pallas_kw = {"interpret": pltpu.InterpretParams() if interpret is True else interpret} if interpret else {}
    comp_kw = {"collective_id": 0}
    if not interpret:
        comp_kw["vmem_limit_bytes"] = vmem_budget_limit(vmem_fraction=frac, vmem_capacity_bytes=cap)
    VMEM, DMA = pltpu.VMEM, pltpu.SemaphoreType.DMA
    out = pl.pallas_call(
        functools.partial(
            _fused_lowtok_kernel, m=m, h=h, i=i, i_s=i_s, w_s=w_s, n_sblk=n_sblk, s_bufs=s_bufs,
            experts=experts, parts=parts, n_ranks=n_ranks,
            weight_dtype=weight_dtype, act_q_dtype=act_q_dt, rows=rows, ib=ib, n_chunk=n_chunk,
            q_block=q_blk, topk=k_arg, routed_scale=float(routed_scale), g1=g1, g2=g2, cast_w=cast_w,
            ep_axis=ep_axis,
        ),
        out_shape=jax.ShapeDtypeStruct((out_rows, h), wire),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=VMEM)] * 3 + [pl.BlockSpec(memory_space=pltpu.HBM)] * 8,
            out_specs=pl.BlockSpec(memory_space=VMEM),
            scratch_shapes=[
                *topk_sc, VMEM((parts, h, 2 * half), weight_dtype), VMEM((1, w, h), weight_dtype),
                VMEM((parts, g1_pad, 2 * half), jnp.float32), VMEM((1, g2_pad, h), jnp.float32),
                VMEM((m, h_cols), jnp.float32), VMEM((s_bufs, h, 2 * w_s), sw_dt), VMEM((s_bufs, 1, 2 * w_s), jnp.float32),
                VMEM((s_bufs, w_s, h), sw_dt), VMEM((1, h), jnp.float32), VMEM((m, h), act_q_dt),
                VMEM((h // q_blk, m, 128), jnp.float32), VMEM((m, h), jnp.float32),
                VMEM(acc_bf16_shape, wire), VMEM(recv_shape, wire), VMEM(red_shape, wire),
                pltpu.SMEM((experts,), jnp.int32), DMA((parts, w13_sem_w)), DMA((1, 2)),
                DMA((s_bufs, 3 if n_sblk == 1 else 5)), DMA((1,)), DMA((n_ranks,)), DMA(()), DMA((n_ranks,)), DMA(()),
            ],
        ),
        compiler_params=pltpu.CompilerParams(**comp_kw),
        name=f"fused_moe_decode_lowtok{'_rs' if rows else ''}-e_{experts}-m_{m}-h_{h}-i_{i}-p_{parts}{f'-ib_{ib}' if ib else ''}-isb_{w_s}",
        **pallas_kw,
    )(
        meta, rank.reshape(1).astype(jnp.int32), hidden, route_in, shared_gate,
        w1, w2, s1_in, s2_in, shared_w1, shared_w1_scale.astype(jnp.float32), shared_w2, shared_w2_scale.astype(jnp.float32),
    )
    if rows is not None:
        return out[:rows].astype(hidden.dtype)
    return out[:tokens].astype(hidden.dtype)
