# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Combined native-SparseCore NOPE/ROPE gather for GLM-5.2."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from rtp_llm.tpu.worker.kernels._whl_loader import import_tpu_inference as _import_tpu_inference

core_map_helper = _import_tpu_inference("kernels.sparse_core.core_map_helper")

NUM_CORES = 2
NUM_SUBCORES = 16
NUM_LANES = 16
ROPE_PACKING = 4
QUADS_PER_ATOM = 16
OCCURRENCES_PER_ATOM = QUADS_PER_ATOM * ROPE_PACKING
ROPE_WORDS = 32


def _delta_swap(x, y, shift, mask):
    tmp = jnp.bitwise_and(jnp.bitwise_xor(jnp.right_shift(x, shift), y), mask)
    return (jnp.bitwise_xor(x, jnp.left_shift(tmp, shift)), jnp.bitwise_xor(y, tmp))


def transpose_quad(data: list[Any]) -> list[Any]:
    """Four tokens' banded words -> four bands of token-interleaved words."""
    data = list(data)
    low_16 = jnp.uint32(0x0000FFFF)
    low_byte_each_half = jnp.uint32(0x00FF00FF)
    data[0], data[2] = _delta_swap(data[0], data[2], 16, low_16)
    data[1], data[3] = _delta_swap(data[1], data[3], 16, low_16)
    data[0], data[1] = _delta_swap(data[0], data[1], 8, low_byte_each_half)
    data[2], data[3] = _delta_swap(data[2], data[3], 8, low_byte_each_half)
    return data


def _kernel(
    nope_hbm_ref: Any, rope_hbm_ref: Any, indices_hbm_ref: Any, nope_out_hbm_ref: Any, rope_out_hbm_ref: Any,
    sem_ref: Any, live_vmem_ref: Any = None, live_sem_ref: Any = None, *, core_axis_name: str, subcore_axis_name: str,
    num_owners: int, atoms_per_batch: int, batches_per_owner: int, wait_mode: str, serve_pipelined: bool,
    live_hbm_ref: Any = None, guard_tail: bool = False, rope_words: int = ROPE_WORDS,
):
    owner = lax.axis_index((core_axis_name, subcore_axis_name))
    live_batches = None
    if live_hbm_ref is not None:
        cp = pltpu.make_async_copy(live_hbm_ref, live_vmem_ref, live_sem_ref.at[0])
        cp.start()
        cp.wait()
        live_batches = live_vmem_ref[pl.ds(0, NUM_LANES)][0]

    def serve_batch(indices_ref):
        owner_batch = pl.program_id(0)
        logical_batch = owner + owner_batch * num_owners
        occurrence_base = logical_batch * atoms_per_batch * OCCURRENCES_PER_ATOM

        def values(atom, stream):
            return indices_ref[0, atom, stream, :]

        def destinations(atom, stream):
            return pl.ds(occurrence_base + atom * OCCURRENCES_PER_ATOM + stream * NUM_LANES, NUM_LANES)

        def body(*refs):
            atom = pl.program_id(0)
            nope_inputs = refs[:ROPE_PACKING]
            rope_inputs = refs[ROPE_PACKING : 2 * ROPE_PACKING]
            rope_output = refs[-1]

            nope_copies = []
            for stream in range(ROPE_PACKING):
                copy = pltpu.make_async_copy(
                    nope_inputs[stream], nope_out_hbm_ref.at[destinations(atom, stream), :], sem_ref.at[stream],
                )
                copy.start()
                nope_copies.append(copy)
            if wait_mode == "before_rope":
                for copy in nope_copies:
                    copy.wait()

            for row in range(QUADS_PER_ATOM):
                data = []
                for token_slot in range(ROPE_PACKING):
                    logical_rank = row * ROPE_PACKING + token_slot
                    input_stream = logical_rank // NUM_LANES
                    input_lane = logical_rank % NUM_LANES
                    data.append(rope_inputs[input_stream][pl.ds(input_lane, 1), pl.ds(0, rope_words)])

                data = transpose_quad(data)
                for band in range(ROPE_PACKING):
                    rope_output[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = (data[band])
                for band in range(ROPE_PACKING, 128 // rope_words):
                    rope_output[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = (
                        jnp.zeros((1, rope_words), jnp.uint32)
                    )

            if wait_mode == "overlap_rope":
                for copy in nope_copies:
                    copy.wait()

        nope_specs = tuple(
            pl.BlockSpec((pl.Indirect(NUM_LANES), 128), lambda atom, stream=stream: (values(atom, stream), 0))
            for stream in range(ROPE_PACKING)
        )
        rope_specs = tuple(
            pl.BlockSpec((pl.Indirect(NUM_LANES), rope_words), lambda atom, stream=stream: (values(atom, stream), 0))
            for stream in range(ROPE_PACKING)
        )
        rope_out_spec = pl.BlockSpec((QUADS_PER_ATOM, 128), lambda atom: (logical_batch * atoms_per_batch + atom, 0))

        def run_inner():
            pltpu.emit_pipeline(
                body, grid=(atoms_per_batch,), in_specs=nope_specs + rope_specs, out_specs=(rope_out_spec,),
                no_pipelining=not serve_pipelined,
            )(*([nope_hbm_ref] * ROPE_PACKING), *([rope_hbm_ref] * ROPE_PACKING), rope_out_hbm_ref)

        if live_batches is not None and guard_tail:
            pl.when(logical_batch < live_batches)(run_inner)
        else:
            run_inner()

    indices_spec = pl.BlockSpec(
        (1, atoms_per_batch, ROPE_PACKING, NUM_LANES), lambda batch: (owner + batch * num_owners, 0, 0, 0),
    )
    if live_batches is None:
        pltpu.emit_pipeline(serve_batch, grid=(batches_per_owner,), in_specs=(indices_spec,))(indices_hbm_ref)
    else:
        owner_batches = live_vmem_ref[pl.ds(NUM_LANES, NUM_LANES)][0]

        @pl.when(owner_batches > 0)
        def _serve_live():
            pltpu.emit_pipeline(serve_batch, grid=(owner_batches,), in_specs=(indices_spec,))(indices_hbm_ref)


@functools.partial(
    jax.jit, static_argnames=("out_size", "atoms_per_batch", "wait_mode", "serve_pipelined", "live_multiple"),
)
def dsa_gather_native_sc(
    nope_cache: jax.Array, rope_cache: jax.Array, indices: jax.Array, *, out_size: int, atoms_per_batch: int = 16,
    wait_mode: str = "overlap_rope", serve_pipelined: bool = True, num_live_indices: jax.Array | None = None,
    live_multiple: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Gather explicit native-SC ``uint32`` NOPE and ROPE cache rows."""
    if wait_mode not in ("overlap_rope", "before_rope"):
        raise ValueError(f"unknown {wait_mode=}")
    if nope_cache.dtype != jnp.uint32 or nope_cache.shape[-1] != 128:
        raise ValueError("native-SC NOPE must be explicit uint32[...,128]")
    if rope_cache.dtype != jnp.uint32 or rope_cache.shape[-1] != 128:
        raise ValueError("native-SC ROPE must be banded uint32[...,128]")
    if indices.dtype != jnp.int32 or indices.ndim != 2:
        raise ValueError("indices must be int32[query, topk]")
    if indices.size != out_size:
        raise ValueError(f"indices has {indices.size} values, expected {out_size}")

    nope_rows_view = nope_cache.reshape(-1, 128)
    num_tokens = nope_rows_view.shape[0]
    if num_tokens <= 0 or rope_cache.size % num_tokens != 0:
        raise ValueError(
            f"ROPE cache ({rope_cache.size} words) must divide evenly across "
            f"NOPE tokens ({num_tokens})"
        )
    rope_words = rope_cache.size // num_tokens
    if (rope_words <= 0 or rope_words % NUM_LANES != 0 or ROPE_PACKING * rope_words > 128 or 128 % rope_words != 0):
        raise ValueError(
            f"derived rope_words ({rope_words}) must be a positive multiple of "
            f"{NUM_LANES} dividing 128 with {ROPE_PACKING} * rope_words <= 128"
        )
    rope_rows_view = rope_cache.reshape(-1, rope_words)

    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    num_cores = sc_info.num_cores if sc_info is not None else NUM_CORES
    num_subcores = sc_info.num_subcores if sc_info is not None else NUM_SUBCORES
    num_owners = num_cores * num_subcores

    max_possible_atoms = out_size // (num_owners * OCCURRENCES_PER_ATOM)
    if atoms_per_batch > max_possible_atoms > 0:
        atoms_per_batch = max_possible_atoms
    if atoms_per_batch <= 0:
        raise ValueError(
            f"atoms_per_batch ({atoms_per_batch}) must be > 0 "
            f"(out_size={out_size}, num_owners={num_owners})"
        )

    occurrences_per_batch = atoms_per_batch * OCCURRENCES_PER_ATOM
    owner_batch_size = num_owners * occurrences_per_batch
    if out_size % owner_batch_size != 0:
        raise ValueError(
            f"out_size ({out_size}) must be divisible by num_owners * "
            f"occurrences_per_batch ({owner_batch_size})"
        )
    num_batches = out_size // occurrences_per_batch
    batches_per_owner = num_batches // num_owners
    live = num_live_indices is not None
    scratch_types = {"sem_ref": pltpu.SemaphoreType.DMA((ROPE_PACKING,))}
    operands = [
        nope_rows_view, rope_rows_view, indices.reshape(num_batches, atoms_per_batch, ROPE_PACKING, NUM_LANES),
    ]
    guard_tail = False
    if live:
        live_b = jnp.clip(
            (jnp.asarray(num_live_indices, jnp.int32) + occurrences_per_batch - 1)
            // occurrences_per_batch,
            0,
            num_batches,
        )
        owner_b = (live_b + num_owners - 1) // num_owners
        live_vec = jnp.concatenate(
            [jnp.full((NUM_LANES,), live_b, jnp.int32), jnp.full((NUM_LANES,), owner_b, jnp.int32)]
        )
        operands.append(live_vec)
        scratch_types["live_vmem_ref"] = pltpu.VMEM((2 * NUM_LANES,), jnp.int32)
        scratch_types["live_sem_ref"] = pltpu.SemaphoreType.DMA((1,))
        guard_tail = live_multiple % owner_batch_size != 0
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores, num_subcores=num_subcores, core_axis_name="core", subcore_axis_name="subcore",
    )
    body = functools.partial(
        _kernel, core_axis_name=mesh.core_axis_name, subcore_axis_name=mesh.subcore_axis_name, num_owners=num_owners,
        atoms_per_batch=atoms_per_batch, batches_per_owner=batches_per_owner, wait_mode=wait_mode,
        serve_pipelined=serve_pipelined, guard_tail=guard_tail, rope_words=rope_words,
    )
    if live:
        inner = body

        def body(nope, rope, idx, live_hbm, nope_o, rope_o, **scr):
            return inner(nope, rope, idx, nope_o, rope_o, live_hbm_ref=live_hbm, **scr)

    return core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, 128), jnp.uint32),
            jax.ShapeDtypeStruct((out_size // ROPE_PACKING, 128), jnp.uint32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False, needs_layout_passes=True, disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=(
            f"sc_native_sc_gather_a{atoms_per_batch}_rw{rope_words}_{wait_mode}_"
            f"{'pipe' if serve_pipelined else 'nopipe'}{'_live' if live else ''}"
        ),
    )(*operands)
