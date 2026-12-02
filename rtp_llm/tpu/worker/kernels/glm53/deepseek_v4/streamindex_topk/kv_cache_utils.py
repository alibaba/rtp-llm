# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Plain-JAX addressing for the indexer K cache writer."""

import jax
import jax.numpy as jnp

OOB_PAGE = 2**30
SKIP_ROW = -1

__all__ = ["OOB_PAGE", "SKIP_ROW", "get_dcp_page_and_slot", "get_dst_rows", "get_page_and_slot"]


def _row_positions(
    num_tokens: int, seq_lens: jax.Array, query_start_loc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-token `(sequence, full-sequence KV position, in_batch)`."""
    num_seqs = seq_lens.shape[0]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)[:, None]
    member = (tok >= query_start_loc[None, :-1]) & (tok < query_start_loc[None, 1:])
    seq_id = jnp.sum(jnp.where(member, jnp.arange(num_seqs, dtype=jnp.int32)[None, :], 0), axis=1)
    pos_offset = seq_lens - query_start_loc[1:]
    pos = tok[:, 0] + jnp.sum(jnp.where(member, pos_offset[None, :], 0), axis=1)
    return seq_id, pos, jnp.any(member, axis=1)


def _lookup_page(
    block_tables: jax.Array, num_seqs: int, seq_id: jax.Array, page_ordinal: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Returns `(raw_page, ordinal_valid)` for `block_tables[seq_id, ordinal]`."""
    block_tables_2d = block_tables.reshape(num_seqs, -1)
    pages_per_seq = block_tables_2d.shape[1]
    ordinal_valid = (page_ordinal >= 0) & (page_ordinal < pages_per_seq)
    safe_ordinal = jnp.clip(page_ordinal, 0, pages_per_seq - 1)
    return block_tables_2d[seq_id, safe_ordinal], ordinal_valid


def get_page_and_slot(
    num_tokens: int, seq_lens: jax.Array, block_tables: jax.Array, query_start_loc: jax.Array, *, page_size: int,
    num_pages: int,
) -> tuple[jax.Array, jax.Array]:
    """Target `(page, slot)` of every token in an unsharded paged cache."""
    seq_id, pos, in_batch = _row_positions(num_tokens, seq_lens, query_start_loc)
    safe_pos = jnp.maximum(pos, 0)
    raw_page, ordinal_valid = _lookup_page(block_tables, seq_lens.shape[0], seq_id, safe_pos // page_size)
    valid = (in_batch & (pos >= 0) & ordinal_valid & (raw_page >= 0) & (raw_page < num_pages))
    page = jnp.where(valid, raw_page, jnp.int32(OOB_PAGE))
    slot = jnp.where(valid, safe_pos % page_size, 0)
    return page, slot


def get_dcp_page_and_slot(
    num_tokens: int, seq_lens: jax.Array, block_tables: jax.Array, query_start_loc: jax.Array,
    dcp_rank: jax.Array | int, *, page_size: int, num_pages: int, dcp_size: int, interleave_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Target `(page, slot)` of every token in this rank's DCP cache shard."""
    if dcp_size < 1 or interleave_size < 1:
        raise ValueError(f"dcp_size={dcp_size} and interleave_size={interleave_size} must be >= 1.")
    if page_size % interleave_size:
        raise ValueError(
            f"interleave_size={interleave_size} must divide page_size={page_size};"
            " otherwise an interleave chunk straddles a page boundary and the"
            " local slot a reader derives from the full-sequence position disagrees with"
            " the one written here."
        )
    seq_id, pos, in_batch = _row_positions(num_tokens, seq_lens, query_start_loc)
    safe_pos = jnp.maximum(pos, 0)
    virtual_page_size = page_size * dcp_size
    cycle = dcp_size * interleave_size
    offset = safe_pos % virtual_page_size
    owner = (offset % cycle) // interleave_size
    slot = (offset // cycle) * interleave_size + offset % interleave_size
    raw_page, ordinal_valid = _lookup_page(block_tables, seq_lens.shape[0], seq_id, safe_pos // virtual_page_size)
    valid = (
        in_batch
        & (pos >= 0)
        & (owner == jnp.asarray(dcp_rank, dtype=jnp.int32))
        & ordinal_valid
        & (raw_page >= 0)
        & (raw_page < num_pages * dcp_size)
    )
    page = jnp.where(valid, jnp.mod(raw_page, jnp.int32(num_pages)), jnp.int32(OOB_PAGE))
    return page, jnp.where(valid, slot, 0)


def get_dst_rows(page: jax.Array, slot: jax.Array, page_size: int) -> jax.Array:
    """Flattens `(page, slot)` to cache rows; `OOB_PAGE` becomes `SKIP_ROW`."""
    return jnp.where(page < OOB_PAGE, page * page_size + slot, SKIP_ROW).astype(jnp.int32)
