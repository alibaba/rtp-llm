# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from tokamax._src.ops.masked_dense_mla import kv_cache_utils


def main_kernel(
    nope_in_hbm_ref: Any, rope_in_hbm_ref: Any, indices_hbm_ref: Any, valid_indices_ref: Any, nope_out_hbm_ref: Any,
    rope_out_hbm_ref: Any, nope_sem: Any, *, core_axis_name: str, subcore_axis_name: str, num_row_subchunks: int,
    num_streams: int,
):
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    num_cores = jax.lax.axis_size((core_axis_name, subcore_axis_name))
    row_subchunk_size = num_simd_lanes
    row_chunk_size = row_subchunk_size * num_row_subchunks
    block_size = row_chunk_size * num_cores
    num_blocks = pl.cdiv(indices_hbm_ref.shape[0], block_size)

    in_bits = jax.dtypes.itemsize_bits(nope_in_hbm_ref.dtype)
    in_packing = 32 // in_bits
    in_mask = (1 << in_bits) - 1
    rope_out_bits = jax.dtypes.itemsize_bits(rope_out_hbm_ref.dtype)
    rope_out_packing = 32 // rope_out_bits
    core_index = lax.axis_index((core_axis_name, subcore_axis_name))

    nope_in_i32 = nope_in_hbm_ref.bitcast(jnp.int32)
    rope_in_i32 = rope_in_hbm_ref.bitcast(jnp.int32)
    nope_out_i32 = nope_out_hbm_ref.bitcast(jnp.int32)
    rope_out_i32 = rope_out_hbm_ref.bitcast(jnp.int32)

    nope_in_cols = nope_in_i32.shape[1]
    rope_in_cols = rope_in_i32.shape[1]
    rope_out_cols = rope_out_hbm_ref.shape[1]
    rope_rows_per_stream = row_subchunk_size // rope_out_packing

    def process_rope(gather_ref, out_ref, idx_sub, out_row_base=0):
        for rg in range(rope_rows_per_stream):
            packed = jnp.zeros((1, rope_out_cols), dtype=jnp.int32)
            for sub in range(rope_out_packing):
                k = rg * rope_out_packing + sub
                sub_in = lax.rem(idx_sub[k], in_packing)
                data = gather_ref[pl.ds(k, 1), :]
                val = jnp.bitwise_and(jnp.bitwise_right_shift(data, 8 * sub_in), in_mask)
                packed = jnp.bitwise_or(packed, jnp.left_shift(val, 8 * sub))
            out_ref[pl.ds(out_row_base + rg, 1), :] = packed

    def outer_pipeline(idx_ref, valid_ref):
        valid_indices = valid_ref[pl.ds(0, row_subchunk_size)][0]
        b = pl.program_id(0)
        out_row_base = (b * num_cores + core_index) * num_row_subchunks

        def subchunk(r, s):
            return r * num_streams + s

        def idx_window(r, s):
            return idx_ref[pl.ds(subchunk(r, s) * row_subchunk_size, row_subchunk_size)]

        def _body(nope_sem, nope_out_i32, *refs):
            r = pl.program_id(0)
            nope_g = refs[0 * num_streams : 1 * num_streams]
            rope_g = refs[1 * num_streams : 2 * num_streams]
            rope_o = refs[2 * num_streams]

            nope_copies = []
            for s in range(num_streams):
                out_row = (out_row_base + subchunk(r, s)) * row_subchunk_size
                copy = pltpu.make_async_copy(
                    nope_g[s], nope_out_i32.at[pl.ds(out_row, row_subchunk_size)], nope_sem.at[s],
                )
                copy.start()
                nope_copies.append(copy)

            for s in range(num_streams):
                process_rope(
                    gather_ref=rope_g[s], out_ref=rope_o, idx_sub=idx_window(r, s),
                    out_row_base=s * rope_rows_per_stream,
                )

            for copy in nope_copies:
                copy.wait()

        nope_in_specs = tuple(
            pl.BlockSpec((pl.Indirect(row_subchunk_size), nope_in_cols), lambda r, s=s: (idx_window(r, s), 0))
            for s in range(num_streams)
        )
        rope_in_specs = tuple(
            pl.BlockSpec(
                (pl.Indirect(row_subchunk_size), rope_in_cols),
                lambda r, s=s: (lax.div(idx_window(r, s), in_packing), 0),
            )
            for s in range(num_streams)
        )

        rope_out_spec = pl.BlockSpec(
            (num_streams * rope_rows_per_stream, rope_out_i32.shape[1]),
            lambda r: (out_row_base // num_streams + r, 0),
        )
        core_start_idx = out_row_base * row_subchunk_size

        @pl.when(core_start_idx < valid_indices)
        def _run_gather():
            pltpu.emit_pipeline(
                functools.partial(_body, nope_sem, nope_out_i32), grid=(num_row_subchunks // num_streams,),
                in_specs=nope_in_specs + rope_in_specs, out_specs=(rope_out_spec,),
            )(*([nope_in_i32] * num_streams), *([rope_in_i32] * num_streams), rope_out_i32)

    pltpu.emit_pipeline(
        outer_pipeline,
        grid=(num_blocks,),
        in_specs=(
            pl.BlockSpec((row_chunk_size,), lambda b: (b * num_cores + core_index,)),
            pl.BlockSpec((row_subchunk_size,), lambda b: (0,)),
        ),
    )(indices_hbm_ref, valid_indices_ref)


@functools.partial(jax.jit)
def dsa_gather(
    nope_cache: jax.Array, rope_cache: jax.Array, indices: jax.Array, num_valid_indices: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Fused SparseCore gather of the nope and rope caches."""
    word_bytes = kv_cache_utils.WORD_BYTES
    tile_lane_bytes = kv_cache_utils.TILE_LANE_BYTES
    assert indices.ndim == 1, "Indices must be 1D."
    assert nope_cache.dtype == rope_cache.dtype, "Caches must share a dtype."
    assert nope_cache.dtype == jnp.uint8, "Caches must be uint8."
    assert nope_cache.shape[2:] == (word_bytes, tile_lane_bytes), (
        f"nope_cache must be tiled (..., {word_bytes}, {tile_lane_bytes}), "
        f"got {nope_cache.shape}"
    )
    assert rope_cache.shape[2:] == (word_bytes, tile_lane_bytes), (
        f"rope_cache must be tiled (..., {word_bytes}, {tile_lane_bytes}), "
        f"got {rope_cache.shape}"
    )
    rope_out_cols = rope_cache.shape[3]

    nope_cache = nope_cache.reshape(-1, nope_cache.shape[3])
    rope_cache = rope_cache.reshape(-1, rope_cache.shape[3])
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None, "SparseCore info is missing."
    out_size = indices.size
    num_simd_lanes = sc_info.num_lanes
    num_cores = sc_info.num_cores * sc_info.num_subcores
    row_subchunk_size = num_simd_lanes

    if num_valid_indices is None:
        valid_indices = jnp.full((row_subchunk_size,), out_size, dtype=jnp.int32)
    else:
        valid_indices = jnp.full((row_subchunk_size,), num_valid_indices, dtype=jnp.int32)

    num_streams = 4
    num_row_subchunks = 32
    assert num_row_subchunks % num_streams == 0, (f"{num_streams=} must divide {num_row_subchunks=}.")
    row_chunk_size = row_subchunk_size * num_row_subchunks
    block_size = row_chunk_size * num_cores
    out_pad_size = ((out_size + block_size - 1) // block_size) * block_size - out_size
    indices = jnp.pad(indices, ((0, out_pad_size)))
    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores, num_subcores=sc_info.num_subcores, core_axis_name="core",
        subcore_axis_name="subcore",
    )
    nope_out, rope_out = cast(
        Any,
        pl.kernel(
            functools.partial(
                main_kernel, core_axis_name=vector_mesh.core_axis_name,
                subcore_axis_name=vector_mesh.subcore_axis_name, num_row_subchunks=num_row_subchunks,
                num_streams=num_streams,
            ),
            out_type=(
                jax.ShapeDtypeStruct(((out_size + out_pad_size) * word_bytes, tile_lane_bytes), jnp.uint8),
                jax.ShapeDtypeStruct((out_size + out_pad_size, rope_out_cols), jnp.uint8),
            ),
            scratch_types=(pltpu.SemaphoreType.DMA((num_streams,)),),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=True, needs_layout_passes=True, disable_bounds_checks=True,
            ),
            mesh=vector_mesh,
            name="sc_dsa_gather",
        )(nope_cache, rope_cache, indices, valid_indices),
    )  # pyrefly: ignore[not-iterable]
    return (nope_out.reshape(-1, word_bytes, tile_lane_bytes)[:out_size], rope_out[:out_size])
