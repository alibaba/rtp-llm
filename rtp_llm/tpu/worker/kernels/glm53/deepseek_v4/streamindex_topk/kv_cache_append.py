# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Pallas writer for the 4-way sublane-packed indexer K cache."""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tokamax._src.ops.lightning_indexer.kernel import config

from . import kv_cache_utils

KVLayout = config.KVLayout

_KV_PACKING = 4
_LANES = 128
_MAX_WAVE = 128
_MAX_SAFE_VMEM_BYTES = 24 * 1024 * 1024
_MAX_TOKENS = 48 * 1024


def _align_to(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def cache_page_size(cache_kv: jax.Array, kv_layout: KVLayout | str | None) -> int:
    """Validates `cache_kv` against `kv_layout` and returns its page size."""
    layout = KVLayout.parse(kv_layout)
    if cache_kv.ndim != 4:
        raise ValueError(f"Expected 4-D cache_kv, got {cache_kv.ndim}-D shape {cache_kv.shape}.")
    if cache_kv.shape[2] != _KV_PACKING:
        raise ValueError(f"Expected kv_packing={_KV_PACKING}, got cache_kv shape {cache_kv.shape}.")
    if layout == KVLayout.SEQ_ALONG_LANE:
        _, sublane_groups, _, page_size = cache_kv.shape
        if sublane_groups >= 64 and sublane_groups % _KV_PACKING == 0:
            raise ValueError(
                f"cache_kv shape {cache_kv.shape} looks like HEAD_ALONG_SUBLANE"
                f" (dim 1 == {sublane_groups}) but kv_layout=SEQ_ALONG_LANE. Pass"
                " kv_layout='head_along_sublane'."
            )
        if page_size % _LANES:
            raise ValueError(
                "SEQ_ALONG_LANE requires page_size to be a positive multiple of"
                f" {_LANES}, got {page_size=}."
            )
        return page_size
    _, quads_per_page, _, lkv_dim = cache_kv.shape
    page_size = quads_per_page * _KV_PACKING
    if page_size < 64 or page_size % 64 or lkv_dim % _LANES:
        raise ValueError(
            f"cache_kv shape {cache_kv.shape} is invalid for HEAD_ALONG_SUBLANE"
            f" (page_size={page_size} must be a positive multiple of 64,"
            f" lkv_dim={lkv_dim} must be a multiple of {_LANES}). If this is a"
            " SEQ_ALONG_LANE cache, pass kv_layout='seq_along_lane'."
        )
    return page_size


def _format_rows(src: jax.Array, cache_kv: jax.Array, layout: KVLayout) -> jax.Array:
    """Pads or truncates `src` rows to the cache's per-token record width."""
    if layout == KVLayout.SEQ_ALONG_LANE:
        sublane_groups = cache_kv.shape[1]
        head_dim = (sublane_groups - 1) * _KV_PACKING
        rec_dim = sublane_groups * _KV_PACKING
        width = src.shape[-1]
        if width == rec_dim:
            return src
        if width <= head_dim + 1:
            return jnp.pad(src, ((0, 0), (0, rec_dim - width)))
        return jnp.pad(src[:, : head_dim + 1], ((0, 0), (0, _KV_PACKING - 1)))
    lkv_dim = cache_kv.shape[-1]
    if src.shape[-1] < lkv_dim:
        return jnp.pad(src, ((0, 0), (0, lkv_dim - src.shape[-1])))
    return src[:, :lkv_dim]


def _blend_token_into_quad(
    cur_quad_i32: jax.Array, src_quad_i32: jax.Array, src_l: jax.Array, dst_l: jax.Array,
) -> jax.Array:
    """Returns `cur_quad_i32` with row `dst_l` set to `src_quad_i32[src_l]`."""
    kv_packing, lkv_dim = cur_quad_i32.shape
    row_iota = lax.broadcasted_iota(jnp.int32, (kv_packing, lkv_dim), 0)
    tok_val_i32 = jnp.max(jnp.where(row_iota == src_l, src_quad_i32, 0), axis=0, keepdims=True)
    return jnp.where(row_iota == dst_l, jnp.broadcast_to(tok_val_i32, (kv_packing, lkv_dim)), cur_quad_i32)


class _HasQuads:
    """`HEAD_ALONG_SUBLANE` granule ops: a granule is one 4-token quad."""
    granule = _KV_PACKING

    def __init__(self, k_ref, cache_ref, rmw_ref):
        num_pages, quads_per_page, _, lkv_dim = cache_ref.shape
        self.cache = cache_ref.reshape(num_pages * quads_per_page, _KV_PACKING, lkv_dim)
        self.k = k_ref
        self.rmw = rmw_ref
        self.num_src_quads = k_ref.shape[0]
        self.lkv_dim = lkv_dim

    def granule_copy(self, row, rmw_slot, sem, *, to_hbm):
        hbm = self.cache.at[pl.ds(row >> 2, 1)]
        vmem = self.rmw.at[pl.ds(rmw_slot, 1)]
        src, dst = (vmem, hbm) if to_hbm else (hbm, vmem)
        return pltpu.make_async_copy(src, dst, sem)

    def blend(self, rmw_slot, row, src_tok, n):
        """Overwrites rows `[row, row + n)` (one quad) of RMW quad `rmw_slot`."""
        q0 = src_tok >> 2
        q1 = jnp.minimum(q0 + 1, self.num_src_quads - 1)
        pair = jnp.concatenate([self.k[q0].astype(jnp.int32), self.k[q1].astype(jnp.int32)], axis=0)
        first = row & 3
        src = pltpu.roll(pair, shift=(first - (src_tok & 3)) & 7, axis=0)
        d = lax.broadcasted_iota(jnp.int32, (_KV_PACKING, self.lkv_dim), 0)
        quad = jnp.where((d >= first) & (d < first + n), src[:_KV_PACKING], self.rmw[rmw_slot].astype(jnp.int32))
        self.rmw[rmw_slot] = quad.astype(self.rmw.dtype)

    def move_token(self, tok, dst_tok):
        """Copies staged token `tok` to staged position `dst_tok` (`<= tok`)."""
        self.k[dst_tok >> 2] = _blend_token_into_quad(
            self.k[dst_tok >> 2].astype(jnp.int32), self.k[tok >> 2].astype(jnp.int32), tok & 3, dst_tok & 3,
        ).astype(self.k.dtype)


class _SalTiles:
    """`SEQ_ALONG_LANE` granule ops: a granule is one 128-lane tile."""
    granule = _LANES

    def __init__(
        self, k_ref, cache_ref, rmw_ref, page_size, *, ensure_blocks_transposed=None,
        short_run_fast_path: bool = True,
    ):
        _, self.sublane_groups, _, _ = cache_ref.shape
        self.cache = cache_ref
        self.k = k_ref
        self.rmw = rmw_ref
        self.page_size = page_size
        self.padded_tokens = k_ref.shape[2]
        self.rec_dim = self.sublane_groups * _KV_PACKING
        self._ensure_blocks_transposed = ensure_blocks_transposed
        self.short_run_fast_path = short_run_fast_path

    def _cache_lanes(self, row, n):
        """Lanes `[row, row + n)` of the cache; `row` is 128-aligned."""
        slot = pl.multiple_of(row % self.page_size, _LANES)
        return self.cache.at[row // self.page_size, :, :, pl.ds(slot, n)]

    def _src_tile(self, src_ref, tok_aligned):
        if self.short_run_fast_path and self.padded_tokens == _LANES:
            return pltpu.bitcast(src_ref[...].reshape(self.rec_dim, _LANES), jnp.uint32)
        off = pl.multiple_of(jnp.clip(tok_aligned, 0, self.padded_tokens - _LANES), _LANES)
        return pltpu.bitcast(src_ref[:, :, pl.ds(off, _LANES)].reshape(self.rec_dim, _LANES), jnp.uint32)

    def granule_copy(self, row, rmw_slot, sem, *, to_hbm):
        hbm = self._cache_lanes((row >> 7) << 7, _LANES)
        vmem = self.rmw.at[rmw_slot]
        src, dst = (vmem, hbm) if to_hbm else (hbm, vmem)
        return pltpu.make_async_copy(src, dst, sem)

    def blend(self, rmw_slot, row, src_tok, n):
        """Overwrites lanes `[row, row + n) & 127` of RMW tile `rmw_slot`."""
        dst_start = row & 127
        src_start = src_tok & 127
        tok_aligned = (src_tok >> 7) << 7
        delta = (dst_start - src_start) & 127
        lane = lax.broadcasted_iota(jnp.int32, (self.sublane_groups, _LANES), 1)
        dst = pltpu.bitcast(self.rmw[rmw_slot].reshape(self.rec_dim, _LANES), jnp.uint32)
        mask = (lane >= dst_start) & (lane < dst_start + n)

        def _write(src):
            blended = jnp.where(mask, src, dst)
            self.rmw[rmw_slot] = pltpu.bitcast(blended, jnp.uint8).reshape(self.sublane_groups, _KV_PACKING, _LANES)

        if self.short_run_fast_path and self.padded_tokens == _LANES:
            a = pltpu.roll(self._src_tile(self.k, 0), shift=delta, axis=1)
            _write(a)
            return

        if self.short_run_fast_path:
            @pl.when((n <= _KV_PACKING) & (src_start + n <= _LANES))
            def _():
                a = pltpu.roll(self._src_tile(self.k, tok_aligned), shift=delta, axis=1)
                _write(a)

            @pl.when((n > _KV_PACKING) | (src_start + n > _LANES))
            def _():
                a = pltpu.roll(self._src_tile(self.k, tok_aligned), shift=delta, axis=1)
                b = pltpu.roll(self._src_tile(self.k, tok_aligned + _LANES), shift=delta, axis=1)
                _write(jnp.where(lane < dst_start + (_LANES - src_start), a, b))

            return

        a = pltpu.roll(self._src_tile(self.k, tok_aligned), shift=delta, axis=1)
        b = pltpu.roll(self._src_tile(self.k, tok_aligned + _LANES), shift=delta, axis=1)
        src = jnp.where(lane < dst_start + (_LANES - src_start), a, b)
        _write(src)

    def move_token(self, tok, dst_tok):
        """Copies staged token (lane) `tok` to lane `dst_tok` (`<= tok`)."""
        if self._ensure_blocks_transposed is not None:
            self._ensure_blocks_transposed((tok >> 7) + 1)
        src = pltpu.roll(self._src_tile(self.k, (tok >> 7) << 7), shift=(dst_tok - tok) & 127, axis=1)
        dst_off = pl.multiple_of((dst_tok >> 7) << 7, _LANES)
        lane = lax.broadcasted_iota(jnp.int32, (self.sublane_groups, _LANES), 1)
        out = jnp.where(lane == (dst_tok & 127), src, self._src_tile(self.k, dst_off))
        if self.short_run_fast_path and self.padded_tokens == _LANES:
            self.k[...] = pltpu.bitcast(out, jnp.uint8).reshape(self.sublane_groups, _KV_PACKING, _LANES)
        else:
            self.k[:, :, pl.ds(dst_off, _LANES)] = pltpu.bitcast(
                out, jnp.uint8
            ).reshape(self.sublane_groups, _KV_PACKING, _LANES)


def _find_runs(
    ops: _HasQuads | _SalTiles, dst_ref: Any, run_src_ref: Any, run_dst_ref: Any, *, num_rows: int,
) -> jax.Array:
    """Walks `dst_rows` once, compacting writable tokens and recording runs."""
    def _step(tok, carry):
        num_runs, num_valid, next_row = carry
        row = dst_ref[tok]
        valid = (row >= 0) & (row < num_rows)
        starts = valid & ((row != next_row) | (row % ops.granule == 0))
        run_src_ref[num_runs] = num_valid
        run_dst_ref[num_runs] = row

        @pl.when(valid & (num_valid != tok))
        def _():
            ops.move_token(tok, num_valid)

        return (
            num_runs + starts.astype(jnp.int32), num_valid + valid.astype(jnp.int32),
            jnp.where(valid, row + 1, next_row),
        )

    zero = jnp.int32(0)
    num_runs, num_valid, _ = lax.fori_loop(0, dst_ref.shape[0], _step, (zero, zero, jnp.int32(-1)), unroll=8)
    run_src_ref[num_runs] = num_valid
    return num_runs


def _write_runs(
    ops: _HasQuads | _SalTiles, num_runs: jax.Array, run_src_ref: Any, run_dst_ref: Any, rd_sem: Any, wr_sem: Any, *,
    wave: int,
) -> None:
    """Writes every run (each inside one granule), `wave` runs at a time."""
    g = ops.granule

    def _wave(w, _):
        first = w * wave
        count = jnp.minimum(wave, num_runs - first)

        def _for_each(fn):
            def _body(i, _):
                src = run_src_ref[first + i]
                fn(i, src, run_dst_ref[first + i], run_src_ref[first + i + 1] - src)
                return None

            lax.fori_loop(0, count, _body, None)

        def _reads(action):
            def _fn(i, src, row, n):
                del src

                @pl.when(n < g)
                def _():
                    action(ops.granule_copy(row, i, rd_sem, to_hbm=False))

            return _fn

        def _blend_and_start_write(i, src, row, n):
            ops.blend(i, row, src, n)
            ops.granule_copy(row, i, wr_sem, to_hbm=True).start()

        def _wait_write(i, src, row, n):
            del src, n
            ops.granule_copy(row, i, wr_sem, to_hbm=True).wait()

        _for_each(_reads(lambda c: c.start()))
        _for_each(_reads(lambda c: c.wait()))
        _for_each(_blend_and_start_write)
        _for_each(_wait_write)
        return None

    lax.fori_loop(0, (num_runs + wave - 1) // wave, _wave, None)


def _has_kernel(
    dst_ref, k_ref, cache_in_ref, cache_ref, run_src_ref, run_dst_ref, rmw_ref, sems, *, page_size: int, wave: int,
) -> None:
    del cache_in_ref
    ops = _HasQuads(k_ref, cache_ref, rmw_ref)
    num_runs = _find_runs(ops, dst_ref, run_src_ref, run_dst_ref, num_rows=cache_ref.shape[0] * page_size)
    _write_runs(ops, num_runs, run_src_ref, run_dst_ref, sems.at[0], sems.at[1], wave=wave)


def _sal_kernel(
    dst_ref, k_ref, cache_in_ref, cache_ref, run_src_ref, run_dst_ref, transposed_ref, k_sal_ref, rmw_ref, sems, *,
    page_size: int, transpose_groups: int, wave: int, mask_scale_tail: bool = False, short_run_fast_path: bool = True,
) -> None:
    del cache_in_ref
    sublane_groups = cache_ref.shape[1]

    def _transpose(b, _):
        blk = jnp.swapaxes(k_ref[b], 0, 1).reshape(transpose_groups, _KV_PACKING, _LANES)[:sublane_groups]
        if mask_scale_tail:
            grp = lax.broadcasted_iota(jnp.int32, blk.shape, 0)
            sub = lax.broadcasted_iota(jnp.int32, blk.shape, 1)
            blk = jnp.where((grp == sublane_groups - 1) & (sub > 0), 0, blk)
        if short_run_fast_path and k_sal_ref.shape[2] == _LANES:
            k_sal_ref[...] = blk
        else:
            k_sal_ref[:, :, pl.ds(pl.multiple_of(b * _LANES, _LANES), _LANES)] = blk
        return None

    if not short_run_fast_path:
        lax.fori_loop(0, k_ref.shape[0], _transpose, None)
        ops = _SalTiles(k_sal_ref, cache_ref, rmw_ref, page_size, short_run_fast_path=False)
        num_runs = _find_runs(ops, dst_ref, run_src_ref, run_dst_ref, num_rows=cache_ref.shape[0] * page_size)
        _write_runs(ops, num_runs, run_src_ref, run_dst_ref, sems.at[0], sems.at[1], wave=wave)
        return

    def _ensure_blocks_transposed(target_blocks):
        done = transposed_ref[0]

        @pl.when(done < target_blocks)
        def _():
            if k_ref.shape[0] == 1:
                _transpose(0, None)
            else:
                lax.fori_loop(done, target_blocks, _transpose, None)
            transposed_ref[0] = target_blocks

    transposed_ref[0] = 0
    ops = _SalTiles(
        k_sal_ref, cache_ref, rmw_ref, page_size, ensure_blocks_transposed=_ensure_blocks_transposed,
        short_run_fast_path=True,
    )
    num_runs = _find_runs(ops, dst_ref, run_src_ref, run_dst_ref, num_rows=cache_ref.shape[0] * page_size)

    @pl.when(num_runs > 0)
    def _():
        num_valid = run_src_ref[num_runs]
        _ensure_blocks_transposed((num_valid + _LANES - 1) >> 7)
        _write_runs(ops, num_runs, run_src_ref, run_dst_ref, sems.at[0], sems.at[1], wave=wave)


def _check_vmem(vmem_bytes: int, per_token_bytes: int, fixed_bytes: int, name):
    if vmem_bytes > _MAX_SAFE_VMEM_BYTES:
        max_tokens = (_MAX_SAFE_VMEM_BYTES - fixed_bytes) // per_token_bytes
        raise ValueError(
            f"scatter_rows({name}) needs {vmem_bytes / 2**20:.2f} MiB of VMEM,"
            f" exceeding the safe limit of {_MAX_SAFE_VMEM_BYTES / 2**20:.2f} MiB"
            f" (max supported tokens per call: ~{max_tokens})."
        )


def _run_table_shapes(num_tokens: int) -> list[Any]:
    """SMEM `run_src` / `run_dst` scratch (one slot per token + a sentinel)."""
    return [pltpu.SMEM((num_tokens + 1,), jnp.int32)] * 2


def _has_launch(cache_kv: jax.Array, rows: jax.Array, *, page_size: int, wave: int):
    """`HEAD_ALONG_SUBLANE`: `(staged source, kernel, scratch shapes)`."""
    num_tokens, lkv_dim = rows.shape
    padded_tokens = _align_to(num_tokens, _KV_PACKING)
    rmw_bytes = wave * _KV_PACKING * lkv_dim
    _check_vmem(padded_tokens * lkv_dim + rmw_bytes, lkv_dim, rmw_bytes, "HEAD_ALONG_SUBLANE")
    k_in = jnp.pad(rows, ((0, padded_tokens - num_tokens), (0, 0))).reshape(
        padded_tokens // _KV_PACKING, _KV_PACKING, lkv_dim
    )
    scratch_shapes = _run_table_shapes(num_tokens) + [
        pltpu.VMEM((wave, _KV_PACKING, lkv_dim), cache_kv.dtype), pltpu.SemaphoreType.DMA((2,)),
    ]
    kernel = functools.partial(_has_kernel, page_size=page_size, wave=wave)
    return k_in, kernel, scratch_shapes


def _sal_launch(cache_kv: jax.Array, rows: jax.Array, *, page_size: int, wave: int, short_run_fast_path: bool = True):
    """`SEQ_ALONG_LANE`: `(staged source, kernel, scratch shapes)`."""
    num_tokens, width = rows.shape
    sublane_groups = cache_kv.shape[1]
    head_dim = (sublane_groups - 1) * _KV_PACKING
    rec_dim = sublane_groups * _KV_PACKING
    transpose_width = _align_to(rec_dim, _LANES)
    padded_tokens = _align_to(num_tokens, _LANES)
    rmw_bytes = wave * rec_dim * _LANES
    per_token_bytes = transpose_width + rec_dim
    _check_vmem(padded_tokens * per_token_bytes + rmw_bytes, per_token_bytes, rmw_bytes, "SEQ_ALONG_LANE")
    row_pad = padded_tokens - num_tokens
    if short_run_fast_path and width == transpose_width:
        mask_scale_tail = width != rec_dim
        k_2d = rows if row_pad == 0 else jnp.pad(rows, ((0, row_pad), (0, 0)))
    elif width == rec_dim or width <= head_dim + 1:
        mask_scale_tail = False
        k_2d = jnp.pad(rows, ((0, row_pad), (0, transpose_width - width)))
    else:
        mask_scale_tail = False
        k_2d = jnp.pad(rows[:, : head_dim + 1], ((0, row_pad), (0, transpose_width - (head_dim + 1))))
    k_in = k_2d.reshape(padded_tokens // _LANES, _LANES, transpose_width)
    kernel = functools.partial(
        _sal_kernel, page_size=page_size, transpose_groups=transpose_width // _KV_PACKING, wave=wave,
        mask_scale_tail=mask_scale_tail, short_run_fast_path=short_run_fast_path,
    )
    tokens_shape = (sublane_groups, _KV_PACKING, padded_tokens)
    scratch_shapes = _run_table_shapes(num_tokens) + [
        pltpu.SMEM((1,), jnp.int32), pltpu.VMEM(tokens_shape, cache_kv.dtype),
        pltpu.VMEM((wave, sublane_groups, _KV_PACKING, _LANES), cache_kv.dtype), pltpu.SemaphoreType.DMA((2,)),
    ]
    return k_in, kernel, scratch_shapes


def scatter_rows(
    cache_kv: jax.Array, src: jax.Array, dst_rows: jax.Array,
    kv_layout: KVLayout | str | None = KVLayout.HEAD_ALONG_SUBLANE, *, interpret: bool = False,
    short_run_fast_path: bool = True,
) -> jax.Array:
    """Writes `src[i]` into flat cache row `dst_rows[i]` of `cache_kv` in place."""
    layout = KVLayout.parse(kv_layout)
    page_size = cache_page_size(cache_kv, layout)
    num_tokens = src.shape[0]
    if dst_rows.shape != (num_tokens,):
        raise ValueError(
            f"dst_rows shape {dst_rows.shape} must be ({num_tokens},) to match"
            f" src shape {src.shape}."
        )
    if num_tokens == 0:
        return cache_kv
    if num_tokens > _MAX_TOKENS:
        raise ValueError(
            f"scatter_rows supports at most {_MAX_TOKENS} tokens per call (SMEM"
            f" run table), got {num_tokens}."
        )

    wave = min(num_tokens, _MAX_WAVE)
    if layout == KVLayout.SEQ_ALONG_LANE:
        k_in, kernel, scratch_shapes = _sal_launch(
            cache_kv, src if short_run_fast_path else _format_rows(src, cache_kv, layout), page_size=page_size,
            wave=wave, short_run_fast_path=short_run_fast_path,
        )
    else:
        k_in, kernel, scratch_shapes = _has_launch(
            cache_kv, _format_rows(src, cache_kv, layout), page_size=page_size, wave=wave,
        )
    if interpret or jax.default_backend() != "tpu":
        return scatter_rows_reference(cache_kv, src, dst_rows, layout)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(cache_kv.shape, cache_kv.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(k_in.shape, lambda *_: (0,) * k_in.ndim, memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
            grid=(1,),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), disable_bounds_checks=True),
        input_output_aliases={2: 0},
        name="indexer_k_scatter_rows",
    )(dst_rows.astype(jnp.int32), k_in, cache_kv)


def coalesced_kv_append(
    cache_kv: jax.Array, k_packed: jax.Array, seq_lens: jax.Array, page_indices: jax.Array, cu_q_lens: jax.Array,
    kv_layout: KVLayout | str | None = KVLayout.HEAD_ALONG_SUBLANE, *, interpret: bool = False,
) -> jax.Array:
    """Appends this step's K rows into an unsharded paged indexer cache."""
    page_size = cache_page_size(cache_kv, kv_layout)
    page, slot = kv_cache_utils.get_page_and_slot(
        k_packed.shape[0], seq_lens, page_indices, cu_q_lens, page_size=page_size, num_pages=cache_kv.shape[0],
    )
    return scatter_rows(
        cache_kv, k_packed, kv_cache_utils.get_dst_rows(page, slot, page_size), kv_layout, interpret=interpret,
    )


def scatter_rows_reference(
    cache_kv: jax.Array, src: jax.Array, dst_rows: jax.Array,
    kv_layout: KVLayout | str | None = KVLayout.HEAD_ALONG_SUBLANE,
) -> jax.Array:
    """Pure-XLA `scatter_rows` (same arguments and contract); the test golden."""
    layout = KVLayout.parse(kv_layout)
    page_size = cache_page_size(cache_kv, layout)
    num_rows = cache_kv.shape[0] * page_size
    rows = _format_rows(src, cache_kv, layout)
    valid = (dst_rows >= 0) & (dst_rows < num_rows)
    if layout == KVLayout.SEQ_ALONG_LANE:
        page = jnp.where(valid, dst_rows // page_size, kv_cache_utils.OOB_PAGE)
        slot = jnp.where(valid, dst_rows % page_size, 0)
        return cache_kv.at[page, :, :, slot].set(rows.reshape(-1, cache_kv.shape[1], _KV_PACKING), mode="drop")
    flat = cache_kv.reshape(num_rows, cache_kv.shape[-1])
    flat = flat.at[jnp.where(valid, dst_rows, num_rows)].set(rows, mode="drop")
    return flat.reshape(cache_kv.shape)
