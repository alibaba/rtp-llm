# SPDX-License-Identifier: Apache-2.0
"""Standalone low-token MoE decode Pallas kernel (U-M6)."""

from __future__ import annotations

import functools
from typing import Optional

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_opts import (
    _FP8_MAX, _LANE, _ROW_TILE, _VMEM_FRACTION,
    _pad_route_logits, align_rows, lowtok_vmem_budget, resolve_w13_parts,
    ring_units_for_w13_parts, select_topk_table,
)

__all__ = ["moe_lowtok"]


def _quantize_rows(v, fp8_dtype):
    amax = jnp.max(jnp.abs(v), axis=1, keepdims=True)
    scale = jnp.maximum(amax, 1e-12) / _FP8_MAX
    return (v / scale).astype(fp8_dtype), scale


def _advance(idx, part, by, units):
    p = part + by
    wrap = p >= units
    return jnp.where(wrap, idx + 1, idx), jnp.where(wrap, p - units, p)


def _moe_lowtok_body(
    gid_s, x_ref, route_ref, s13_hbm, s2_hbm, w13_hbm, w2_hbm, out_ref, ids, hits_v, hits_s, hsem, *scratch,
    n_experts: int, inter: int, w13_parts: int, topk: Optional[int], from_logits: bool,
):
    if topk is None:
        wtab_ref = route_ref
    else:
        wtab_ref, *scratch = scratch
        wtab_ref[...] = select_topk_table(route_ref[...], topk, from_logits=from_logits)
    w13_buf, w2_buf, s13_buf, s2_buf, w13_sem, w2_sem, h_acc, acc = scratch
    hit = jnp.any(wtab_ref[...] != 0, axis=0, keepdims=True)
    hits_v[...] = jnp.where(hit, 1, 0).astype(jnp.int32)
    cp = pltpu.make_async_copy(hits_v, hits_s, hsem.at[0])
    cp.start()
    cp.wait()
    rows = wtab_ref.shape[0]
    half = inter // w13_parts
    units = ring_units_for_w13_parts(w13_parts)
    lane_128 = lax.broadcasted_iota(jnp.int32, (rows, _LANE), 1)
    fp8_dtype = w13_hbm.dtype

    def collect(e, n):
        h_flag = hits_s[0, gid_s[0, e]]

        @pl.when(h_flag == 1)
        def _rec():
            ids[n] = e

        return n + h_flag

    n_hit = lax.fori_loop(0, n_experts, collect, jnp.int32(0))
    n_units = n_hit * units

    def unit_copies(e_idx, part):
        expert = ids[e_idx]
        slot = jnp.minimum(part, w13_parts - 1)
        if w13_parts == 2:
            col = pl.multiple_of(slot * inter, inter)
            w13_cp = (
                pltpu.make_async_copy(w13_hbm.at[expert, :, pl.ds(col, inter)], w13_buf.at[slot], w13_sem.at[slot, 0]),
                pltpu.make_async_copy(s13_hbm.at[expert, :, pl.ds(col, inter)], s13_buf.at[slot], w13_sem.at[slot, 1]),
            )
        elif w13_parts == 1:
            w13_cp = (
                pltpu.make_async_copy(w13_hbm.at[expert], w13_buf.at[0], w13_sem.at[0, 0]),
                pltpu.make_async_copy(s13_hbm.at[expert], s13_buf.at[0], w13_sem.at[0, 1]),
            )
        else:
            col = pl.multiple_of(slot * half, half)
            w13_cp = (
                pltpu.make_async_copy(w13_hbm.at[expert, :, pl.ds(col, half)], w13_buf.at[slot, :, pl.ds(0, half)], w13_sem.at[slot, 0]),
                pltpu.make_async_copy(w13_hbm.at[expert, :, pl.ds(inter + col, half)], w13_buf.at[slot, :, pl.ds(half, half)], w13_sem.at[slot, 1]),
                pltpu.make_async_copy(s13_hbm.at[expert, :, pl.ds(col, half)], s13_buf.at[slot, :, pl.ds(0, half)], w13_sem.at[slot, 2]),
                pltpu.make_async_copy(s13_hbm.at[expert, :, pl.ds(inter + col, half)], s13_buf.at[slot, :, pl.ds(half, half)], w13_sem.at[slot, 3]),
            )
        w2_cp = (
            pltpu.make_async_copy(w2_hbm.at[expert], w2_buf.at[0], w2_sem.at[0, 0]),
            pltpu.make_async_copy(s2_hbm.at[expert], s2_buf.at[0], w2_sem.at[0, 1]),
        )
        return w13_cp, w2_cp

    def start_u(e_idx, part):
        w13_cp, w2_cp = unit_copies(e_idx, part)
        @pl.when(part < w13_parts)
        def _s13():
            for c in w13_cp:
                c.start()
        @pl.when(part == w13_parts)
        def _s2():
            for c in w2_cp:
                c.start()

    def wait_u(e_idx, part):
        w13_cp, w2_cp = unit_copies(e_idx, part)
        @pl.when(part < w13_parts)
        def _w13():
            for c in w13_cp:
                c.wait()
        @pl.when(part == w13_parts)
        def _w2():
            for c in w2_cp:
                c.wait()

    for ahead in range(units - 1):
        @pl.when(ahead < n_units)
        def _prime(ahead=ahead):
            start_u(jnp.int32(0), jnp.int32(ahead))
    acc[...] = jnp.zeros_like(acc)
    x_q, x_s = _quantize_rows(x_ref[...].astype(jnp.float32), fp8_dtype)

    def body(u, carry):
        e_idx, part = carry
        expert = ids[e_idx]
        @pl.when(u + units - 1 < n_units)
        def _pf():
            start_u(*_advance(e_idx, part, units - 1, units))
        wait_u(e_idx, part)
        if w13_parts == 2:
            @pl.when(part == 0)
            def _g():
                gate = lax.dot_general(x_q, w13_buf[0], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * x_s * s13_buf[0]
                h_acc[...] = gate * jax.nn.sigmoid(gate)
            @pl.when(part == 1)
            def _u():
                up = lax.dot_general(x_q, w13_buf[1], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * x_s * s13_buf[1]
                h_acc[...] = h_acc[...] * up
            @pl.when(part == 2)
            def _d():
                a_q, a_s = _quantize_rows(h_acc[...], fp8_dtype)
                g = gid_s[0, expert]
                blk = pl.multiple_of((g >> 7) << 7, _LANE)
                w = jnp.sum(jnp.where(lane_128 + blk == g, wtab_ref[:, pl.ds(blk, _LANE)], 0.0), axis=1, keepdims=True)
                o = lax.dot_general(a_q, w2_buf[0], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                acc[...] += (o * s2_buf[0]) * (a_s * w)
        else:
            for p in range(w13_parts):
                @pl.when(part == p)
                def _gu(p=p):
                    gu = lax.dot_general(x_q, w13_buf[p], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) * x_s * s13_buf[p]
                    col = p * half
                    h_acc[:, col : col + half] = gu[:, :half]
                    h_acc[:, inter + col : inter + col + half] = gu[:, half:]
            @pl.when(part == w13_parts)
            def _d():
                act = jax.nn.silu(h_acc[:, pl.ds(0, inter)]) * h_acc[:, pl.ds(inter, inter)]
                a_q, a_s = _quantize_rows(act, fp8_dtype)
                g = gid_s[0, expert]
                blk = pl.multiple_of((g >> 7) << 7, _LANE)
                w = jnp.sum(jnp.where(lane_128 + blk == g, wtab_ref[:, pl.ds(blk, _LANE)], 0.0), axis=1, keepdims=True)
                o = lax.dot_general(a_q, w2_buf[0], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                acc[...] += (o * s2_buf[0]) * (a_s * w)
        return _advance(e_idx, part, 1, units)
    lax.fori_loop(0, n_units, body, (jnp.int32(0), jnp.int32(0)))
    out_ref[...] = acc[...].astype(out_ref.dtype)


def moe_lowtok(
    x, route, w13, s13, w2, s2, experts_start: int = 0, *, topk: Optional[int] = None, from_logits: bool = False,
    w13_parts: Optional[int] = None, vmem_fraction: float = _VMEM_FRACTION, interpret: bool = False,
):
    """Small-batch routed FP8 MoE streaming active experts through a 3-unit ring."""
    tokens, hidden = x.shape
    n_experts, _, two_inter = w13.shape
    inter = two_inter // 2
    parts = resolve_w13_parts(inter, w13_parts)
    rows = align_rows(tokens, _ROW_TILE)
    lanes = pl.cdiv(route.shape[1], _LANE) * _LANE
    x_rows = jnp.pad(x, ((0, rows - tokens), (0, 0)))
    if from_logits:
        if topk is None:
            raise ValueError("from_logits=True requires topk to be set")
        route = _pad_route_logits(route, rows - tokens, lanes, jnp)
    else:
        route = jnp.pad(route.astype(jnp.float32), ((0, rows - tokens), (0, lanes - route.shape[1])))
    s13 = s13.reshape(n_experts, 1, 2 * inter).astype(jnp.float32)
    s2 = s2.reshape(n_experts, 1, hidden).astype(jnp.float32)
    gid = (experts_start + jnp.arange(n_experts, dtype=jnp.int32)).reshape(1, n_experts)
    half = inter // parts
    h_acc_cols = inter if parts == 2 else 2 * inter
    wtab = () if topk is None else (pltpu.VMEM((rows, lanes), jnp.float32),)
    vmem, hbm = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)
    pallas_kw = {"interpret": pltpu.InterpretParams() if interpret is True else interpret} if interpret else {}
    comp_kw = {} if interpret else {
        "vmem_limit_bytes": lowtok_vmem_budget(rows, hidden, inter, parts, lanes, vmem_fraction=vmem_fraction)
    }
    VMEM, SMEM, DMA = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    out = pl.pallas_call(
        functools.partial(_moe_lowtok_body, n_experts=n_experts, inter=inter, w13_parts=parts, topk=topk, from_logits=from_logits),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem, hbm, hbm, hbm, hbm],
            out_specs=vmem,
            scratch_shapes=(
                SMEM((n_experts,), jnp.int32), VMEM((1, lanes), jnp.int32), SMEM((1, lanes), jnp.int32), DMA((1,)),
                *wtab, VMEM((parts, hidden, 2 * half), w13.dtype), VMEM((1, inter, hidden), w13.dtype),
                VMEM((parts, 1, 2 * half), jnp.float32), VMEM((1, 1, hidden), jnp.float32),
                DMA((parts, 2 if parts <= 2 else 4)), DMA((1, 2)),
                VMEM((rows, h_acc_cols), jnp.float32), VMEM((rows, hidden), jnp.float32),
            ),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(**comp_kw),
        name=f"moe_lowtok-e_{n_experts}-r_{rows}-h_{hidden}-i_{inter}-p_{parts}",
        **pallas_kw,
    )(gid, x_rows, route, s13, s2, w13, w2)
    return out[:tokens]
