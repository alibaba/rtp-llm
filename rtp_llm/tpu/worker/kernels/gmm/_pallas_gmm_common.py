# -*- coding: utf-8 -*-
"""Shared Mosaic TPU Pallas grouped GEMM grid, metadata, writeout, and pipeline builder."""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, Callable, Optional, Tuple

__all__ = [
    "align_to",
    "fill_gmm_meta",
    "gmm_lhs_slice_bounds",
    "gmm_out_slice_bounds",
    "pad_axis0",
    "pad_last",
    "pallas_gmm_meta_cls",
    "run_tpu_pallas_gmm",
]


def align_to(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def pad_last(arr: Any, new_last: int, *, fill_val: int = 0) -> Any:
    import jax.numpy as jnp

    pad = new_last - int(arr.shape[-1])
    if pad <= 0:
        return arr
    return jnp.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, pad)], constant_values=fill_val)


def pad_axis0(arr: Any, new_m: int, *, fill_val: int = 0) -> Any:
    import jax.numpy as jnp

    pad = new_m - int(arr.shape[0])
    if pad <= 0:
        return arr
    return jnp.pad(arr, [(0, pad)] + [(0, 0)] * (arr.ndim - 1), constant_values=fill_val)


@functools.lru_cache(maxsize=1)
def pallas_gmm_meta_cls() -> Any:
    import jax

    @dataclasses.dataclass(frozen=True)
    class _Meta:
        group_id: Any
        m_offset: Any

    return jax.tree_util.register_dataclass(
        _Meta, data_fields=["group_id", "m_offset"], meta_fields=[]
    )


def fill_gmm_meta(
    gs_ref: Any,
    meta_ref: Any,
    *,
    e_num: int,
    tile_m: int,
    sublane: int,
    fori_fn: Any = None,
) -> Any:
    import jax.lax as lax
    import jax.numpy as jnp

    loop_fn = lax.fori_loop if fori_fn is None else fori_fn
    meta_ref.m_offset[0] = 0

    def _inner_tm(tm_id: Any, cur_m: Any, *, end_m: Any, g_id: Any) -> Any:
        loc = cur_m % sublane
        tm_sz = jnp.minimum(tile_m - loc, end_m - cur_m)
        meta_ref.group_id[tm_id] = g_id
        nxt = cur_m + tm_sz
        meta_ref.m_offset[tm_id] = cur_m
        meta_ref.m_offset[tm_id + 1] = nxt
        return nxt

    def _outer_g(g_id: Any, carry: Any) -> Any:
        num_gm, start_m = carry
        g_sz = gs_ref[g_id]
        end_m = start_m + g_sz
        cnt = jnp.where(g_sz > 0, (g_sz + (start_m % sublane) + tile_m - 1) // tile_m, 0)
        nxt_gm = num_gm + cnt
        loop_fn(num_gm, nxt_gm, functools.partial(_inner_tm, end_m=end_m, g_id=g_id), start_m)
        return nxt_gm, end_m

    total_gm, _ = loop_fn(0, e_num, _outer_g, (0, 0))
    return total_gm


def gmm_lhs_slice_bounds(ms: Any, me: Any, sublane: int) -> Tuple[Any, Any]:
    r0 = ms // sublane
    r1 = (me + sublane - 1) // sublane
    return r0, r1 - r0


def gmm_out_slice_bounds(
    ms: Any, me: Any, sublane: int, is_last: Any, jnp_mod: Any
) -> Tuple[Any, Any]:
    r0 = ms // sublane
    r1 = jnp_mod.where(is_last, (me + sublane - 1) // sublane, me // sublane)
    return r0, r1 - r0


def run_tpu_pallas_gmm(
    *,
    gs_i32: Any,
    lhs_pad: Any,
    rhs_q_pad: Any,
    rhs_s_pad: Any,
    tile_matmul_fn: Callable[..., Any],
    m_orig: int,
    n_orig: int,
    e_num: int,
    k_pad: int,
    n_pad: int,
    m_pad: int,
    tile_m: int,
    tile_k: int,
    tile_n: int,
    sublane: int,
    tk_groups: int,
    out_dtype: Any,
    lhs_s_tiled: Optional[Any] = None,
    vmem_limit_bytes: int = 64 * 1024 * 1024,
) -> Any:
    """Execute a Mosaic TPU Pallas grouped GEMM with sublane partial carry and safe SMEM sizing."""
    import jax
    import jax.experimental.pallas as pl
    import jax.experimental.pallas.tpu as pltpu
    import jax.lax as lax
    import jax.numpy as jnp

    num_sub_rows = tile_m // sublane
    num_k = k_pad // tile_k
    num_n = n_pad // tile_n
    # Worst-case tile count accounts for non-zero start_m % sublane reducing advance to tile_m - sublane + 1.
    max_gm = e_num + pl.cdiv(m_pad, max(1, tile_m - sublane + 1))
    meta_cls = pallas_gmm_meta_cls()
    has_lhs_s = lhs_s_tiled is not None

    def _accumulate_and_store(
        acc: Any,
        gm_id: Any,
        k_id: Any,
        o_ref: Any,
        p_ref: Any,
        a_ref: Any,
        m_ref: Any,
    ) -> None:
        m_start, m_end = m_ref.m_offset[gm_id], m_ref.m_offset[gm_id + 1]
        m_off = m_start - (m_start % sublane)
        m_s_loc, m_e_loc = m_start - m_off, m_end - m_off
        acc = lax.cond(k_id == 0, lambda: acc, lambda: acc + a_ref[...])

        def _write_out() -> None:
            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = (m_s_loc <= iota) & (iota < m_e_loc)
            acc_masked = jnp.where(mask, acc, jnp.float32(0.0))
            out_2d = o_ref.reshape(-1, tile_n)
            out_2d[:] = acc_masked.astype(out_dtype)
            zero_p = jnp.zeros((sublane, tile_n), dtype=out_dtype)
            prev_p = jnp.where(gm_id == 0, zero_p, p_ref[...])
            o_ref[0] += prev_p
            safe_sub = jnp.minimum(m_e_loc // sublane, num_sub_rows - 1)
            p_ref[...] = jnp.where((m_e_loc % sublane) == 0, zero_p, o_ref[safe_sub])

        def _save_acc() -> None:
            a_ref[...] = acc

        lax.cond(k_id == (num_k - 1), _write_out, _save_acc)

    def _build_and_run_pipe(
        gs_ref: Any,
        l_ref: Any,
        ls_ref: Optional[Any],
        rq_ref: Any,
        rs_ref: Any,
        out_ref: Any,
        partial_ref: Any,
        acc_ref: Any,
        meta_ref: Any,
    ) -> None:
        num_gm = fill_gmm_meta(gs_ref, meta_ref, e_num=e_num, tile_m=tile_m, sublane=sublane)
        bs = pl.BoundedSlice(num_sub_rows)

        def _lhs_map(_n: Any, gm_id: Any, k_id: Any) -> Any:
            ms, me = meta_ref.m_offset[gm_id], meta_ref.m_offset[gm_id + 1]
            r0, span_r = gmm_lhs_slice_bounds(ms, me, sublane)
            return (pl.ds(r0, span_r), 0, k_id)

        def _lhs_s_map(_n: Any, gm_id: Any, k_id: Any) -> Any:
            ms, me = meta_ref.m_offset[gm_id], meta_ref.m_offset[gm_id + 1]
            r0, span_r = gmm_lhs_slice_bounds(ms, me, sublane)
            return (pl.ds(r0, span_r), k_id, 0, 0)

        def _out_map(n_id: Any, gm_id: Any, _k: Any) -> Any:
            is_last = gm_id == (num_gm - 1)
            ms, me = meta_ref.m_offset[gm_id], meta_ref.m_offset[gm_id + 1]
            r0, span_r = gmm_out_slice_bounds(ms, me, sublane, is_last, jnp)
            return (pl.ds(r0, span_r), 0, n_id)

        rq_spec = pl.BlockSpec((None, tile_k, tile_n), lambda n, gm, k: (meta_ref.group_id[gm], k, n))
        rs_spec = pl.BlockSpec((None, tk_groups, 1, tile_n), lambda n, gm, k: (meta_ref.group_id[gm], k, 0, n))
        out_spec = pl.BlockSpec((bs, sublane, tile_n), _out_map)

        if ls_ref is None:
            def _inner_3(
                l_tile: Any,
                r_q: Any,
                r_s: Any,
                o_ref: Any,
                p_ref: Any,
                a_ref: Any,
                m_ref: Any,
            ) -> None:
                gm_id, k_id = pl.program_id(1), pl.program_id(2)
                acc = tile_matmul_fn(l_tile, r_q, r_s)
                _accumulate_and_store(acc, gm_id, k_id, o_ref, p_ref, a_ref, m_ref)

            pipe = pltpu.emit_pipeline(
                _inner_3,
                grid=(num_n, num_gm, num_k),
                in_specs=(pl.BlockSpec((bs, sublane, tile_k), _lhs_map), rq_spec, rs_spec),
                out_specs=out_spec,
            )
            pipe(
                l_ref.reshape(-1, sublane, k_pad),
                rq_ref,
                rs_ref,
                out_ref.reshape(-1, sublane, n_pad),
                scratches=[partial_ref, acc_ref, meta_ref],
            )
        else:
            def _inner_4(
                l_q: Any,
                l_s: Any,
                r_q: Any,
                r_s: Any,
                o_ref: Any,
                p_ref: Any,
                a_ref: Any,
                m_ref: Any,
            ) -> None:
                gm_id, k_id = pl.program_id(1), pl.program_id(2)
                acc = tile_matmul_fn(l_q, l_s, r_q, r_s)
                _accumulate_and_store(acc, gm_id, k_id, o_ref, p_ref, a_ref, m_ref)

            pipe = pltpu.emit_pipeline(
                _inner_4,
                grid=(num_n, num_gm, num_k),
                in_specs=(
                    pl.BlockSpec((bs, sublane, tile_k), _lhs_map),
                    pl.BlockSpec((bs, None, sublane, tk_groups), _lhs_s_map),
                    rq_spec,
                    rs_spec,
                ),
                out_specs=out_spec,
            )
            pipe(
                l_ref.reshape(-1, sublane, k_pad),
                ls_ref,
                rq_ref,
                rs_ref,
                out_ref.reshape(-1, sublane, n_pad),
                scratches=[partial_ref, acc_ref, meta_ref],
            )

    if has_lhs_s:
        def _kernel_main(
            gs_ref: Any,
            lq_ref: Any,
            ls_ref: Any,
            rq_ref: Any,
            rs_ref: Any,
            out_ref: Any,
            partial_ref: Any,
            acc_ref: Any,
            meta_ref: Any,
        ) -> None:
            _build_and_run_pipe(
                gs_ref, lq_ref, ls_ref, rq_ref, rs_ref, out_ref, partial_ref, acc_ref, meta_ref
            )

        hbm_in_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * 4
        call_args = (gs_i32, lhs_pad, lhs_s_tiled, rhs_q_pad, rhs_s_pad)
    else:
        def _kernel_main(
            gs_ref: Any,
            l_ref: Any,
            rq_ref: Any,
            rs_ref: Any,
            out_ref: Any,
            partial_ref: Any,
            acc_ref: Any,
            meta_ref: Any,
        ) -> None:
            _build_and_run_pipe(
                gs_ref, l_ref, None, rq_ref, rs_ref, out_ref, partial_ref, acc_ref, meta_ref
            )

        hbm_in_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * 3
        call_args = (gs_i32, lhs_pad, rhs_q_pad, rhs_s_pad)

    out_full = pl.pallas_call(
        _kernel_main,
        out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=hbm_in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((sublane, tile_n), out_dtype),
                pltpu.VMEM((tile_m, tile_n), jnp.float32),
                meta_cls(
                    group_id=pltpu.SMEM((max_gm,), jnp.int32),
                    m_offset=pltpu.SMEM((max_gm + 1,), jnp.int32),
                ),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes, disable_bounds_checks=True
        ),
    )(*call_args)
    valid_row = jnp.arange(m_orig, dtype=jnp.int32) < jnp.sum(gs_i32)
    return jnp.where(
        valid_row[:, None], out_full[:m_orig, :n_orig], jnp.zeros((1, 1), dtype=out_dtype)
    )
