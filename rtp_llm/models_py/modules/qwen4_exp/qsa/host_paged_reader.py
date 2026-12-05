"""Fixed QSA workspace for one eager tile or captured decode/verify bucket."""

import math
import os

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    sparse_paged_gqa_attn,
)


@triton.jit
def _prepare_rows(visible, generations, errors, rows, QUERY_COUNT: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, TILE)
    lengths = tl.load(visible + row * QUERY_COUNT + lanes, lanes < QUERY_COUNT, other=0)
    errored = tl.load(errors + row) != 0
    count = tl.max(tl.where((lengths > 0) & ~errored, lanes + 1, 0), axis=0).to(tl.int64)
    end = tl.max(lengths, axis=0).to(tl.int64)
    generation = tl.load(generations + row)
    # HostGatherRow is {uint64 generation, int32 visible_tokens, int32 count}.
    tl.store(rows + row * 2, generation)
    tl.store(rows + row * 2 + 1, (count << 32) | end)


@triton.jit
def _record_row_error(status, errors, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.load(status + row, row < N, other=0).to(tl.int32)
    # EMPTY and READY are normal. STALE and INVALID are sticky across tiles
    # and layers until replay preparation resets the forward's error buffer.
    tl.atomic_max(errors + row, value, mask=(row < N) & (value >= 2), sem="relaxed")


@triton.jit
def _validate_host_directory(records, generations, errors, C: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    generation = tl.load(generations + row)
    record = records + (row.to(tl.int64) * C + col) * 4
    address = tl.load(record, col < C, other=0)
    version = tl.load(record + 1, col < C, other=0)
    size = tl.load(record + 2, col < C, other=0)
    directory_generation = tl.load(record + 3, col < C, other=0)
    present = (address != 0) | (version != 0) | (directory_generation != 0)
    stale = present & (directory_generation != generation)
    invalid = present & ((address == 0) | (version <= 0) | (size <= 0))
    verdict = tl.max(tl.where(invalid, 3, tl.where(stale, 2, 0)), 0)
    tl.atomic_max(errors + row, verdict, mask=verdict != 0, sem="relaxed")


def validate_host_directory(attention):
    """Check published Host identities before any layer touches persistent state."""
    records = attention.qsa_host_pages.view(torch.int64)
    batch, columns, _ = records.shape
    if batch and columns:
        _validate_host_directory[(batch, triton.cdiv(columns, 128))](
            records, attention.qsa_host_row_generations, attention.qsa_host_row_errors, columns, 128
        )


def suppress_live_writes(offsets, row_errors):
    """Route invalid rows to the allocator's non-serving page zero."""
    errors = row_errors.reshape(-1, 1, 1, 1)
    dummy = torch.arange(2, dtype=offsets.dtype, device=offsets.device).view(1, 1, 2, 1)
    return torch.where(errors == 0, offsets, dummy)


class HostPagedReader:
    """Gather only selected Host atoms into a bounded, independent device pool."""

    def __init__(
        self,
        *,
        batch,
        columns,
        queries,
        width,
        page_tokens,
        atom_tokens,
        q_heads,
        kv_heads,
        head_dim,
        kv_pool,
        shared_scratch=None,
    ):
        from rtp_llm.ops.compute_ops import QsaHostGatherWorkspace

        device = kv_pool.device
        self.batch = batch
        self.queries = queries
        self.width = width
        self.resident_pages = kv_pool.shape[0]
        self.page_tokens = page_tokens
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        # A packed QSA selection contains whole compression atoms plus a
        # partial newest atom. Query tiling bounds the union staged at once.
        per_request = math.ceil(queries * math.ceil(width / atom_tokens) / (page_tokens // atom_tokens))
        per_request = min(per_request, columns)
        self.workspace = QsaHostGatherWorkspace(
            batch, columns, queries, width, page_tokens, atom_tokens, per_request, device
        )
        pages = 1 + batch * per_request
        self.hot_pages = torch.arange(
            self.resident_pages + 1, self.resident_pages + pages, device=device, dtype=torch.int32
        ).view(batch, per_request)
        if shared_scratch is None:
            scratch = torch.empty(
                (pages, 2, kv_heads, page_tokens, head_dim), dtype=kv_pool.dtype, device=device
            )
            scratch_scale = (
                torch.empty((pages, 2 * kv_heads * page_tokens), dtype=torch.float32, device=device)
                if kv_pool.dtype == torch.float8_e4m3fn
                else None
            )
        else:
            scratch, scratch_scale = shared_scratch
            if scratch.shape[0] < pages:
                raise RuntimeError("QSA graph buckets must share a scratch allocation sized for the largest bucket")
        self.host_atom_hits = (
            torch.zeros((), dtype=torch.int64, device=device)
            if os.environ.get("QWEN4_QSA_HISPARSE_STATS", "0") == "1"
            else None
        )
        self.scratch_storage = (scratch, scratch_scale)
        self.scratch = scratch[:pages]
        self.scratch_flat = self.scratch.view(pages, -1)
        self.scratch_scale = scratch_scale[:pages] if scratch_scale is not None else None
        self.row_words = torch.empty((batch, 2), dtype=torch.int64, device=device)
        self.rows = self.row_words.view(torch.uint8)
        self.query = torch.empty(
            (batch, q_heads, queries, head_dim), device=device, dtype=torch.bfloat16
        )
        self.visible = torch.empty((batch, queries), dtype=torch.int32, device=device)
        self.selection = torch.empty((batch, queries, width), dtype=torch.int32, device=device)
        self.packed_selection = torch.empty((batch, queries, width + 1), dtype=torch.int32, device=device)
        self.output = torch.empty_like(self.query)
        self.gated_output = torch.empty(
            (batch, queries, q_heads, head_dim), device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        split_tiles = math.ceil(width / 64)
        splits = min(8, max(2, 1 << (split_tiles - 1).bit_length()))
        self.partial = torch.empty(
            (batch, q_heads, queries, splits, head_dim + 2), device=device, dtype=torch.float32
        )

    def resolve(
        self,
        kv_cache,
        *,
        selected,
        visible_lengths,
        device_table,
        expected_generations,
        host_pages,
        row_errors,
        validate_only=False,
    ):
        resident = kv_cache.kv_cache_base
        if resident.shape[0] != self.resident_pages or resident.dtype != self.scratch.dtype:
            raise RuntimeError("QSA Host reader cache layout changed")
        live = visible_lengths.shape[1]
        width = selected.shape[-1]
        packed = width == self.width + 1
        if live > self.queries or width > self.width + 1:
            raise RuntimeError("QSA input exceeds the Host reader workspace")
        selection = self.packed_selection if packed else self.selection
        if live != self.queries or width != selection.shape[-1]:
            selection.fill_(-1)
            self.visible.zero_()
        self.visible[:, :live].copy_(visible_lengths)
        selection[:, :live, :width].copy_(selected)
        _prepare_rows[(self.batch,)](
            self.visible,
            expected_generations,
            row_errors,
            self.row_words,
            self.queries,
            triton.next_power_of_2(self.queries),
        )
        kv_offset, scale_offset = kv_cache.qsa_host_offsets
        self.workspace.resolve(
            selection,
            self.visible,
            self.rows,
            expected_generations,
            host_pages,
            device_table,
            self.hot_pages,
            self.scratch_flat,
            self.scratch_scale,
            self.kv_heads,
            self.head_dim,
            kv_offset,
            scale_offset,
            packed,
            self.resident_pages,
            validate_only,
        )
        _record_row_error[(triton.cdiv(self.batch, 32),)](
            self.workspace.status, row_errors, self.batch, 32
        )
        if self.host_atom_hits is not None and not validate_only:
            self.host_atom_hits.add_(self.workspace.host_atom_counts.masked_fill(self.workspace.status != 1, 0).sum())

    def read(self, q, kv_cache, *, output_gate=None, **metadata):
        live = q.shape[2]
        if live != self.queries:
            self.query.zero_()
        self.query[:, :, :live].copy_(q)
        self.resolve(kv_cache, **metadata)
        resident = kv_cache.kv_cache_base
        device_table = metadata["device_table"]
        output = self.output if output_gate is None else self.gated_output
        result = sparse_paged_gqa_attn(
            self.query,
            resident,
            device_table,
            self.visible,
            self.workspace.locators,
            page_size=self.page_tokens,
            kv_head_num=self.kv_heads,
            kv_scale=kv_cache.kv_scale_base,
            output_gate=output_gate,
            _physical_locators=True,
            _output_workspace=(output, self.partial),
            _scratch=(self.scratch, self.scratch_scale),
        )
        return result[:, :, :live]
