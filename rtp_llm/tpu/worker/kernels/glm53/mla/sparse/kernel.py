# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU-Friendly MLA Ragged Paged Attention host dispatch & facade - GLM5.2 DeepSeek Sparse Attention."""

import functools
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tokamax._src.ops.masked_dense_mla import kv_cache_utils
from . import dsa_gather, native_sc_gather
from .pallas_body import (
    _GATHER_PAGE_CHUNK,
    _attention_kernel,
    _capped_window_indices_kernel,
    _floor_divmod_const,
    _gather_page_ids_kernel,
    align_to,
    cdiv,
    get_dtype_bitwidth,
    get_dtype_packing,
)

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
TENSORCORE_CACHE_LAYOUT = "tensorcore"
SPARSECORE_CACHE_LAYOUT = "sparsecore"
DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE = 64
DEFAULT_ATTENTION_KERNEL_BATCH_SIZE = 16
GATHER_ATOM_ROWS = native_sc_gather.OCCURRENCES_PER_ATOM

__all__ = [
    "DEFAULT_ATTENTION_KERNEL_BATCH_SIZE",
    "DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE",
    "DEFAULT_VMEM_LIMIT_BYTES",
    "GATHER_ATOM_ROWS",
    "SPARSECORE_CACHE_LAYOUT",
    "TENSORCORE_CACHE_LAYOUT",
    "_GATHER_PAGE_CHUNK",
    "_attention_kernel",
    "_capped_window_indices_kernel",
    "_chunk_kernel_batch_size",
    "_floor_divmod_const",
    "_gather_page_ids_kernel",
    "_largest_divisor",
    "align_to",
    "capped_live_windows",
    "cdiv",
    "gather_page_ids",
    "get_dtype_bitwidth",
    "get_dtype_packing",
    "prepare_capped_window_indices",
    "prepare_gather_indices",
    "prepare_outputs",
    "prepare_q_inputs",
    "sparse_attention_chunk",
    "sparse_ragged_paged_attention",
    "supports_split_q",
]


def _largest_divisor(x: int, cap: int) -> int:
    """Largest divisor of ``x`` that is <= ``cap``."""
    for candidate in range(min(x, cap), 0, -1):
        if x % candidate == 0:
            return candidate
    return 1


def gather_page_ids(
    page_indices: jax.Array, seq_page_ids: jax.Array, seq_ids_segment: jax.Array, max_num_seqs: int, *,
    block_tokens: int = 8,
) -> jax.Array:
    """Gathers physical page ids for the CSA top-k tokens."""
    num_tokens, topk = seq_page_ids.shape
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    num_chunks = cdiv(pages_per_seq, _GATHER_PAGE_CHUNK)
    padded_pps = num_chunks * _GATHER_PAGE_CHUNK

    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
    windows = page_table[seq_ids_segment]
    logical = jnp.clip(seq_page_ids, 0, pages_per_seq - 1)

    padded_tokens = align_to(num_tokens, block_tokens)
    if padded_tokens != num_tokens:
        pad = padded_tokens - num_tokens
        windows = jnp.pad(windows, ((0, pad), (0, 0)))
        logical = jnp.pad(logical, ((0, pad), (0, 0)))

    out = pl.pallas_call(
        functools.partial(_gather_page_ids_kernel, num_chunks=num_chunks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((block_tokens, padded_pps), lambda t: (t, 0)),
                pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
            ],
            out_specs=pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
            grid=(padded_tokens // block_tokens,),
        ),
        out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), disable_bounds_checks=True),
        name="gather_page_ids",
    )(windows, logical)
    return out[:num_tokens]


def prepare_capped_window_indices(
    topk_indices: jax.Array, page_indices: jax.Array, cu_q_lens: jax.Array, live_windows: jax.Array, *,
    chunk_size: int, topk_cap: int, page_size: int, total_num_pages: int, block_tokens: int | None = None,
) -> jax.Array:
    """Launches the TPU kernel to translate logical slots to physical rows."""
    num_tokens, topk = topk_indices.shape
    if num_tokens % chunk_size or topk % topk_cap:
        raise ValueError(
            f"num_tokens ({num_tokens}) and topk ({topk}) must be multiples of "
            f"chunk_size ({chunk_size}) and topk_cap ({topk_cap})"
        )
    if block_tokens is None:
        block_tokens = next((b for b in (32, 16, 8) if chunk_size % b == 0), chunk_size)
    if chunk_size % block_tokens:
        raise ValueError(f"block_tokens ({block_tokens}) must divide chunk_size ({chunk_size})")
    num_windows = topk // topk_cap
    num_chunks = num_tokens // chunk_size
    blocks_per_chunk = chunk_size // block_tokens
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs

    padded_pps = align_to(pages_per_seq, _GATHER_PAGE_CHUNK)
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    if padded_pps != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))

    tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
    seq_ids_segment = jnp.repeat(jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens)
    windows = page_table[seq_ids_segment]

    def token_block(w, c, tb, lw):
        del w, lw
        return c * blocks_per_chunk + tb

    kernel = functools.partial(
        _capped_window_indices_kernel, block_tokens=block_tokens, chunk_size=chunk_size, topk=topk, topk_cap=topk_cap,
        page_size=page_size, pages_per_seq=pages_per_seq, total_num_pages=total_num_pages,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((block_tokens, padded_pps), lambda w, c, tb, lw: (token_block(w, c, tb, lw), 0)),
                pl.BlockSpec((block_tokens, topk_cap), lambda w, c, tb, lw: (token_block(w, c, tb, lw), w)),
            ],
            out_specs=pl.BlockSpec(
                (block_tokens, topk_cap), lambda w, c, tb, lw: ((c * num_windows + w) * blocks_per_chunk + tb, 0),
            ),
            grid=(live_windows, num_chunks, blocks_per_chunk),
        ),
        out_shape=jax.ShapeDtypeStruct((num_chunks * num_windows * chunk_size, topk_cap), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"), disable_bounds_checks=True,
        ),
        name="capped_window_indices",
    )(jnp.reshape(live_windows, (1,)).astype(jnp.int32), windows, topk_indices)


def capped_live_windows(
    kv_lens: jax.Array, token_end: jax.Array, *, chunk_size: int, kernel_batch_size: int, topk_cap: int,
    num_windows: int,
) -> jax.Array:
    """Calculates how many `topk_cap` (512-slot) windows the capped path must process."""
    num_tokens = kv_lens.shape[0]
    local = jnp.arange(num_tokens, dtype=jnp.int32) % chunk_size
    start = jnp.arange(num_tokens, dtype=jnp.int32) - local
    valid_rows = jnp.clip(token_end - start, 0, chunk_size)
    grid_rows = (valid_rows + kernel_batch_size - 1) // kernel_batch_size * kernel_batch_size
    token_windows = jnp.where(local < grid_rows, (jnp.maximum(kv_lens, 1) + topk_cap - 1) // topk_cap, 1)
    return jnp.clip(jnp.max(token_windows), 1, num_windows).astype(jnp.int32)


def _chunk_kernel_batch_size(
    chunk_size: int, attention_kernel_batch_size: int, small_chunk_tokens: int, small_chunk_batch_size: int | None,
) -> tuple[bool, int]:
    """(is a small chunk, attention grid step) -- as `sparse_attention_chunk`."""
    small_chunk = small_chunk_tokens > 0 and chunk_size <= small_chunk_tokens
    batch_cap = attention_kernel_batch_size
    if small_chunk and small_chunk_batch_size is not None:
        batch_cap = small_chunk_batch_size
    return small_chunk, _largest_divisor(chunk_size, batch_cap)


def supports_split_q(q_nope: jax.Array, q_pe: jax.Array) -> bool:
    """Whether `(q_nope, q_pe)` satisfies the `q_pe=` split-Q kernel envelope."""
    return (
        q_nope.ndim == 3
        and q_pe.ndim == 3
        and q_pe.shape[:2] == q_nope.shape[:2]
        and q_pe.dtype == q_nope.dtype
        and q_nope.shape[-1] % 128 == 0
        and q_nope.shape[1] % get_dtype_packing(q_nope.dtype) == 0
    )


def prepare_q_inputs(q: jax.Array):
    _, actual_num_q_heads, actual_head_dim = q.shape
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads = align_to(actual_num_q_heads, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    return jnp.pad(
        q, ((0, 0), (0, num_q_heads - actual_num_q_heads), (0, head_dim - actual_head_dim)), constant_values=0,
    )


def prepare_outputs(out, actual_num_q_heads: int, actual_head_dim: int):
    return out[:, :actual_num_q_heads, :actual_head_dim]


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale", "k_scale", "attention_kernel_batch_size", "gather_and_attention_chunk_size", "vmem_limit_bytes",
        "return_lse", "cache_layout", "sparsecore_atoms_per_batch", "sparsecore_gather_wait_mode",
        "sparsecore_gather_pipelined", "small_chunk_tokens", "small_chunk_batch_size", "small_chunk_live_gather",
        "small_chunk_gather_atoms", "live_gather_all_chunks", "topk_cap", "lse_lane_dense",
    ),
)
def sparse_ragged_paged_attention(
    q: jax.Array, cache_kv_nope: jax.Array, cache_kv_rope: jax.Array, topk_indices: jax.Array,
    page_indices: jax.Array | None, cu_q_lens: jax.Array, distribution: jax.Array, *, sm_scale: float = 1.0,
    k_scale: float = 1.0, gather_and_attention_chunk_size: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES, return_lse: bool = False,
    cache_layout: str = TENSORCORE_CACHE_LAYOUT, sparsecore_atoms_per_batch: int = 16,
    sparsecore_gather_wait_mode: str = "overlap_rope", sparsecore_gather_pipelined: bool = True,
    small_chunk_tokens: int = 16, small_chunk_batch_size: int | None = 1, small_chunk_live_gather: bool = True,
    small_chunk_gather_atoms: int = 1, live_gather_all_chunks: bool = True, topk_cap: int | None = None,
    q_pe: jax.Array | None = None, lse_lane_dense: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """MLA Ragged paged attention that supports mixed prefill and decode."""
    if cache_layout not in (TENSORCORE_CACHE_LAYOUT, SPARSECORE_CACHE_LAYOUT):
        raise ValueError(
            f"cache_layout must be {TENSORCORE_CACHE_LAYOUT!r} or "
            f"{SPARSECORE_CACHE_LAYOUT!r}, got {cache_layout!r}"
        )
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    if sparsecore_layout:
        if cache_kv_nope.dtype != jnp.uint32 or cache_kv_nope.ndim != 3 or cache_kv_nope.shape[-1] != 128:
            raise ValueError("sparsecore NOPE cache must be uint32[pages,page_size,128]")
        if cache_kv_rope.dtype != jnp.uint32 or cache_kv_rope.ndim != 3 or cache_kv_rope.shape[-1] != 128:
            raise ValueError("sparsecore ROPE cache must be uint32[pages,rope_rows,128]")
        rope_rows = cache_kv_rope.shape[1]
        if rope_rows <= 0 or cache_kv_nope.shape[1] % rope_rows != 0:
            raise ValueError("NOPE and ROPE caches must have matching page counts and page geometry")
        rope_tokens_per_row = cache_kv_nope.shape[1] // rope_rows
        rope_words = 128 // rope_tokens_per_row if 128 % rope_tokens_per_row == 0 else -1
        if (
            rope_words <= 0
            or rope_words % native_sc_gather.NUM_LANES != 0
            or native_sc_gather.ROPE_PACKING * rope_words > 128
        ):
            raise ValueError(
                f"sparsecore ROPE cache packs {rope_tokens_per_row} tokens per "
                "128-word row, which is incompatible with SparseCore gather"
            )
    else:
        rope_tokens_per_row = 4
        if cache_kv_nope.dtype != jnp.uint8 or cache_kv_nope.ndim != 4 or cache_kv_nope.shape[-2:] != (4, 128):
            raise ValueError("tensorcore NOPE cache must be uint8[pages,page_size,4,128]")
        if cache_kv_rope.dtype != jnp.uint8 or cache_kv_rope.ndim != 4 or cache_kv_rope.shape[-2:] != (4, 128):
            raise ValueError("tensorcore ROPE cache must be uint8[pages,page_size/4,4,128]")
    if cache_kv_nope.size != rope_tokens_per_row * cache_kv_rope.size:
        raise ValueError(
            f"NOPE cache size ({cache_kv_nope.size}) must be exactly "
            f"{rope_tokens_per_row} * ROPE cache size ({cache_kv_rope.size})"
        )
    if (
        cache_kv_nope.shape[0] != cache_kv_rope.shape[0]
        or cache_kv_nope.shape[1] != rope_tokens_per_row * cache_kv_rope.shape[1]
    ):
        raise ValueError("NOPE and ROPE caches must have matching page counts and page geometry")

    _, actual_num_q_heads, actual_head_dim = q.shape
    if q_pe is not None:
        if q_pe.ndim != 3 or q_pe.shape[:2] != q.shape[:2] or q_pe.dtype != q.dtype:
            raise ValueError(
                f"q_pe {q_pe.shape}/{q_pe.dtype} must be 3D and match q_nope "
                f"{q.shape}/{q.dtype} in tokens, heads and dtype"
            )
        if not supports_split_q(q, q_pe):
            raise ValueError(f"split q needs a 128-multiple nope dim and packed heads, got {q.shape}")
    else:
        q = prepare_q_inputs(q)

    page_size = cache_kv_nope.shape[1]
    _, num_q_heads, _ = q.shape

    if topk_indices.dtype != jnp.int32 or topk_indices.ndim != 2:
        raise ValueError("topk_indices must be int32[num_tokens, topk]")
    if q.shape[0] != topk_indices.shape[0]:
        raise ValueError(f"q tokens ({q.shape[0]}) must match topk_indices tokens ({topk_indices.shape[0]})")
    topk = topk_indices.shape[-1]
    if sparsecore_layout and topk % native_sc_gather.ROPE_PACKING != 0:
        raise ValueError(
            f"topk ({topk}) must be a multiple of "
            f"{native_sc_gather.ROPE_PACKING} for sparsecore ROPE packing"
        )
    if not sparsecore_layout or (topk_cap is not None and topk_cap >= topk):
        topk_cap = None
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} dividing topk ({topk})")

    num_chunks = cdiv(q.shape[0], gather_and_attention_chunk_size)
    uniform_chunk = min(gather_and_attention_chunk_size, q.shape[0])
    window_prep = topk_cap is not None and page_indices is not None and q.shape[0] % uniform_chunk == 0
    window_indices_all = None
    chunk_window_rows = 0
    if window_prep:
        assert topk_cap is not None
        chunk_window_rows = topk // topk_cap * uniform_chunk
        kv_lens = jnp.sum(topk_indices != -1, axis=-1)
        physical_indices = None
        _, prep_batch = _chunk_kernel_batch_size(
            uniform_chunk, attention_kernel_batch_size, small_chunk_tokens, small_chunk_batch_size,
        )
        live_windows = capped_live_windows(
            kv_lens, cu_q_lens[distribution[2]], chunk_size=uniform_chunk, kernel_batch_size=prep_batch,
            topk_cap=topk_cap, num_windows=topk // topk_cap,
        )
        window_indices_all = prepare_capped_window_indices(
            topk_indices, page_indices, cu_q_lens, live_windows, chunk_size=uniform_chunk, topk_cap=topk_cap,
            page_size=page_size, total_num_pages=cache_kv_nope.shape[0],
        )
    else:
        kv_lens, physical_indices = prepare_gather_indices(
            topk_indices, page_indices, cu_q_lens, page_size=page_size, total_num_pages=cache_kv_nope.shape[0],
        )

    lse = (
        jnp.full(
            (q.shape[0], num_q_heads) if lse_lane_dense else (q.shape[0], num_q_heads, 1),
            jnp.finfo(jnp.float32).min,
            dtype=jnp.float32,
        )
        if return_lse
        else None
    )

    for i in range(num_chunks):
        start_pos = i * gather_and_attention_chunk_size
        end_pos = min(start_pos + gather_and_attention_chunk_size, q.shape[0])
        win_idx = None if window_indices_all is None else window_indices_all[i * chunk_window_rows : (i + 1) * chunk_window_rows]
        result = sparse_attention_chunk(
            q, cache_kv_nope, cache_kv_rope, kv_lens, physical_indices, lse,
            start_pos=start_pos, end_pos=end_pos, token_end=cu_q_lens[distribution[2]],
            sm_scale=sm_scale, k_scale=k_scale, attention_kernel_batch_size=attention_kernel_batch_size,
            vmem_limit_bytes=vmem_limit_bytes, cache_layout=cache_layout,
            sparsecore_atoms_per_batch=sparsecore_atoms_per_batch,
            sparsecore_gather_wait_mode=sparsecore_gather_wait_mode,
            sparsecore_gather_pipelined=sparsecore_gather_pipelined,
            small_chunk_tokens=small_chunk_tokens, small_chunk_batch_size=small_chunk_batch_size,
            small_chunk_live_gather=small_chunk_live_gather, small_chunk_gather_atoms=small_chunk_gather_atoms,
            live_gather_all_chunks=live_gather_all_chunks, topk_cap=topk_cap, topk_override=topk,
            window_indices=win_idx, q_pe=q_pe, lse_lane_dense=lse_lane_dense,
        )
        if return_lse:
            q, lse = result
        else:
            q = result

    out = prepare_outputs(q, actual_num_q_heads, actual_head_dim)
    if return_lse:
        if lse_lane_dense:
            return out, cast(jax.Array, lse)[:, :actual_num_q_heads]
        return out, cast(jax.Array, lse)[:, :actual_num_q_heads, 0]
    return out


def prepare_gather_indices(
    topk_indices: jax.Array, page_indices: jax.Array | None, cu_q_lens: jax.Array, *, page_size: int,
    total_num_pages: int,
) -> tuple[jax.Array, jax.Array]:
    """Per-token valid top-k counts and flat cache row indices to gather."""
    max_num_seqs = cu_q_lens.shape[0] - 1
    num_tokens, topk = topk_indices.shape
    kv_lens = jnp.sum(topk_indices != -1, axis=-1)
    is_padding = topk_indices == -1
    flat_element_index = jnp.arange(num_tokens * topk, dtype=jnp.int32).reshape(num_tokens, topk)
    if page_indices is not None:
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"page_indices size ({num_page_indices}) must be divisible by "
                f"the sequence count ({max_num_seqs})"
            )
        tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
        seq_ids_segment = jnp.repeat(jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens)
        seq_page_ids = topk_indices // page_size
        token_offset = topk_indices % page_size
        page_ids = gather_page_ids(page_indices, seq_page_ids, seq_ids_segment, max_num_seqs)

        scattered_page_ids = (flat_element_index * 104729) % total_num_pages
        scattered_token_offset = (flat_element_index * 15485863) % page_size
        invalid = is_padding | (page_ids < 0) | (page_ids >= total_num_pages)
        page_ids = jnp.where(invalid, scattered_page_ids, page_ids)
        token_offset = jnp.where(invalid, scattered_token_offset, token_offset)
        physical_indices = page_ids * page_size + token_offset
    else:
        total_tokens = total_num_pages * page_size
        scattered_physical = (flat_element_index * 15485863) % total_tokens
        physical_indices = jnp.where(is_padding, scattered_physical, topk_indices)

    return kv_lens, physical_indices.astype(jnp.int32)


def sparse_attention_chunk(
    q: jax.Array, cache_kv_nope: jax.Array, cache_kv_rope: jax.Array, kv_lens: jax.Array,
    physical_indices: jax.Array | None, lse: jax.Array | None, *, start_pos: int, end_pos: int, token_end: jax.Array,
    sm_scale: float, k_scale: float, preserve_suffix: bool = False,
    attention_kernel_batch_size: int = DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES, cache_layout: str = TENSORCORE_CACHE_LAYOUT,
    sparsecore_atoms_per_batch: int = 16, sparsecore_gather_wait_mode: str = "overlap_rope",
    sparsecore_gather_pipelined: bool = True, small_chunk_tokens: int = 0, small_chunk_batch_size: int | None = None,
    small_chunk_live_gather: bool = False, small_chunk_gather_atoms: int = 1, live_gather_all_chunks: bool = False,
    topk_cap: int | None = None, topk_override: int | None = None, window_indices: jax.Array | None = None,
    q_pe: jax.Array | None = None, lse_lane_dense: bool = False,
):
    """Gathers and attends query rows `[start_pos, min(end_pos, token_end))`."""
    return_lse = lse is not None
    if topk_override is not None:
        topk = topk_override
    else:
        assert physical_indices is not None
        topk = physical_indices.shape[-1]
    if window_indices is not None and topk_cap is None:
        raise ValueError("window_indices requires topk_cap")
    sparsecore_layout = cache_layout == SPARSECORE_CACHE_LAYOUT
    if topk_cap is not None and not sparsecore_layout:
        raise ValueError("topk_cap requires the sparsecore cache layout")
    if topk_cap is not None and (topk_cap % GATHER_ATOM_ROWS or topk % topk_cap):
        raise ValueError(f"topk_cap ({topk_cap}) must be a multiple of {GATHER_ATOM_ROWS} dividing topk ({topk})")
    if preserve_suffix and (return_lse or sparsecore_layout):
        raise ValueError("Prefix stores require TensorCore caches without LSE")
    _, num_q_heads, head_dim = q.shape
    split_q = q_pe is not None
    if split_q:
        head_dim = align_to(head_dim + q_pe.shape[-1], 128)
    chunk_size = end_pos - start_pos
    capped_windows = None if topk_cap is None else topk // topk_cap

    def run_mla_kernel(
        q: jax.Array, cache_kv_nope: jax.Array, cache_kv_rope: jax.Array, kv_lens: jax.Array, start_seq_idx: int,
        end_seq_idx: jax.Array, kernel_batch_size: int, lse: jax.Array | None = None,
    ):
        batch_size = kernel_batch_size
        end_seq_idx = jnp.maximum(start_seq_idx, end_seq_idx)
        grid = (cdiv(end_seq_idx - start_seq_idx, batch_size),)
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        in_specs = [hbm, hbm, hbm]
        if split_q:
            in_specs.append(hbm)
        out_specs = hbm
        if return_lse:
            in_specs.append(hbm)
            out_specs = [out_specs, hbm]

        nope_tile = cache_kv_nope.shape[1:]
        rope_tile = cache_kv_rope.shape[1:]
        bkv_nope_double_buf = pltpu.VMEM((2, batch_size, *nope_tile), cache_kv_nope.dtype)
        bkv_rope_double_buf = pltpu.VMEM((2, batch_size, *rope_tile), cache_kv_rope.dtype)
        bq_double_buf = pltpu.VMEM((2, batch_size, num_q_heads, q.shape[-1]), q.dtype)
        scratch_shapes = [bkv_nope_double_buf, bkv_rope_double_buf, bq_double_buf, bq_double_buf]
        if return_lse:
            lse_shape = (2, batch_size, num_q_heads) if lse_lane_dense else (2, batch_size, num_q_heads, 1)
            scratch_shapes.append(pltpu.VMEM(lse_shape, jnp.float32))
        scratch_shapes.append(pltpu.SemaphoreType.DMA((5 if return_lse else 4, 2)))
        if capped_windows is not None:
            scratch_shapes += [
                pltpu.VMEM((2, *nope_tile), cache_kv_nope.dtype), pltpu.VMEM((2, *rope_tile), cache_kv_rope.dtype),
                pltpu.VMEM((num_q_heads, 1), jnp.float32), pltpu.VMEM((num_q_heads, 1), jnp.float32),
                pltpu.VMEM((num_q_heads, head_dim), jnp.float32), pltpu.SemaphoreType.DMA((2, 2)),
            ]
        if split_q:
            scratch_shapes.append(pltpu.VMEM((2, batch_size, num_q_heads, q_pe.shape[-1]), q_pe.dtype))

        bounds = [start_seq_idx, end_seq_idx]
        if preserve_suffix:
            bounds.append(token_end)
        scalar_prefetches = (kv_lens, jnp.array(bounds, jnp.int32), jnp.zeros((2,), jnp.int32))
        kernel_body = functools.partial(
            _attention_kernel, sm_scale=sm_scale, k_scale=k_scale, batch_size=batch_size,
            preserve_suffix=preserve_suffix, return_lse=return_lse, sparsecore_layout=sparsecore_layout,
            capped_windows=capped_windows, split_q=split_q, lse_lane_dense=lse_lane_dense,
        )

        scope_name = f"MLA-{cache_layout}-p_{cache_kv_rope.shape[1]}-bz_{batch_size}-gcz_{cache_kv_nope.shape[0]}"
        if capped_windows is not None:
            scope_name += f"-capw_{capped_windows}"
        num_prefetch = len(scalar_prefetches)
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                kernel_body,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=num_prefetch, in_specs=in_specs, out_specs=out_specs, grid=grid,
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit_bytes, disable_bounds_checks=True,
                ),
                out_shape=(
                    [
                        jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                        jax.ShapeDtypeStruct(shape=cast(jax.Array, lse).shape, dtype=cast(jax.Array, lse).dtype),
                    ]
                    if return_lse
                    else jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype)
                ),
                input_output_aliases=(
                    {num_prefetch: 0, num_prefetch + 3 + int(split_q): 1} if return_lse else {num_prefetch: 0}
                ),
                name=scope_name,
            )
        )
        operands = [q, cache_kv_nope, cache_kv_rope]
        if split_q:
            operands.append(q_pe)
        if return_lse:
            operands.append(cast(jax.Array, lse))
        return kernel(*scalar_prefetches, *operands)

    indices = None if physical_indices is None else physical_indices[start_pos:end_pos]
    small_chunk, kernel_batch_size = _chunk_kernel_batch_size(
        chunk_size, attention_kernel_batch_size, small_chunk_tokens, small_chunk_batch_size,
    )
    assert chunk_size % kernel_batch_size == 0
    valid_rows = jnp.maximum(0, jnp.minimum(token_end, end_pos) - start_pos)
    batch_end = start_pos + cdiv(valid_rows, kernel_batch_size) * kernel_batch_size
    num_valid_indices = jnp.maximum(0, batch_end - start_pos) * topk

    if topk_cap is not None:
        assert capped_windows is not None
        gather_atoms = small_chunk_gather_atoms if (small_chunk and small_chunk_live_gather) else sparsecore_atoms_per_batch
        live_tokens = batch_end - start_pos
        token_windows = jnp.where(
            jnp.arange(chunk_size) < live_tokens,
            (jnp.maximum(kv_lens[start_pos:end_pos], 1) + topk_cap - 1) // topk_cap, 1,
        )
        live_windows = jnp.clip(jnp.max(token_windows), 1, capped_windows)
        num_live_capped = (live_windows - 1) * chunk_size * topk_cap + jnp.maximum(0, live_tokens) * topk_cap
        if window_indices is None:
            assert indices is not None
            window_indices = (
                indices.reshape(chunk_size, capped_windows, topk_cap)
                .transpose(1, 0, 2)
                .reshape(capped_windows * chunk_size, topk_cap)
            )
        gathered_nope_buffer, gathered_rope_buffer = native_sc_gather.dsa_gather_native_sc(
            cache_kv_nope, cache_kv_rope, window_indices, out_size=chunk_size * topk,
            atoms_per_batch=gather_atoms, wait_mode=sparsecore_gather_wait_mode,
            serve_pipelined=sparsecore_gather_pipelined, num_live_indices=num_live_capped,
            live_multiple=kernel_batch_size * topk_cap,
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(capped_windows * chunk_size, topk_cap, 128)
        gathered_rope_buffer = gathered_rope_buffer.reshape(
            capped_windows * chunk_size, topk_cap // native_sc_gather.ROPE_PACKING, 128
        )
    elif sparsecore_layout:
        live_kwargs = {}
        gather_atoms = sparsecore_atoms_per_batch
        if small_chunk and small_chunk_live_gather:
            gather_atoms = small_chunk_gather_atoms
            live_kwargs = dict(num_live_indices=num_valid_indices, live_multiple=kernel_batch_size * topk)
        elif live_gather_all_chunks:
            live_kwargs = dict(num_live_indices=num_valid_indices, live_multiple=kernel_batch_size * topk)
        gathered_nope_buffer, gathered_rope_buffer = native_sc_gather.dsa_gather_native_sc(
            cache_kv_nope, cache_kv_rope, indices, out_size=chunk_size * topk, atoms_per_batch=gather_atoms,
            wait_mode=sparsecore_gather_wait_mode, serve_pipelined=sparsecore_gather_pipelined, **live_kwargs,
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(chunk_size, topk, 128)
        gathered_rope_buffer = gathered_rope_buffer.reshape(chunk_size, topk // native_sc_gather.ROPE_PACKING, 128)
    else:
        assert indices is not None
        gathered_nope_buffer, gathered_rope_buffer = dsa_gather.dsa_gather(
            cache_kv_nope, cache_kv_rope, indices.reshape(-1), num_valid_indices=num_valid_indices,
        )
        gathered_nope_buffer = gathered_nope_buffer.reshape(
            chunk_size, topk * kv_cache_utils.WORD_BYTES, kv_cache_utils.TILE_LANE_BYTES,
        )
        gathered_rope_buffer = gathered_rope_buffer.reshape(chunk_size, topk, -1)
    return run_mla_kernel(
        q, gathered_nope_buffer, gathered_rope_buffer, kv_lens, start_seq_idx=start_pos, end_seq_idx=batch_end,
        kernel_batch_size=kernel_batch_size, lse=lse,
    )
