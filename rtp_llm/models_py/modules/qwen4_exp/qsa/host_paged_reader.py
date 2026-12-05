"""Fixed QSA workspace for one eager tile or captured decode/verify bucket.

Maintains persistent per-request-slot, per-layer GPU hot-KV caches with exact LRU
eviction, miss-only compact Host->GPU gather, and zero-sync uint64[4] counters.
"""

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


def attention_kv_geometry(attn) -> tuple[int, int]:
    """Resolve (kv_heads, head_dim) from attn_configs or Qwen4ExpAttention attrs."""
    attn_cfg = getattr(attn, "attn_configs", None)
    if attn_cfg is not None:
        return int(attn_cfg.kv_head_num), int(attn_cfg.size_per_head)
    return int(attn.head_num // attn.num_key_value_groups), int(attn.head_dim)


def required_host_payload_bytes(kv_cache, kv_heads: int, head_dim: int) -> int:
    """Exact minimum host-page payload_bytes required by qsa_host_gather.h:165-171."""
    offsets = getattr(kv_cache, "qsa_host_offsets", None)
    if offsets is None:
        return 1
    kv_offset, scale_offset = int(offsets[0]), int(offsets[1])
    kv_base = kv_cache.kv_cache_base
    page_tokens = int(getattr(kv_cache, "seq_size_per_block", kv_base.shape[3]))
    plane_rows = page_tokens * 2 * int(kv_heads)
    kv_end = kv_offset + plane_rows * int(head_dim) * int(kv_base.element_size())
    scale_end = (
        scale_offset + plane_rows * 4
        if kv_base.dtype == torch.float8_e4m3fn
        else 0
    )
    return max(1, kv_end, scale_end)


@triton.jit
def _validate_host_preflight(
    records,
    generations,
    device_table,
    prefix_or_seq,
    input_lengths,
    cache_slots,
    errors,
    page_tokens,
    resident_pages,
    required_payload_bytes,
    slot_capacity,
    IS_PREFILL: tl.constexpr,
    CHECK_SLOTS: tl.constexpr,
    C: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    in_bounds = col < C
    generation = tl.load(generations + row)
    if IS_PREFILL:
        in_len = tl.load(input_lengths + row)
        pref_len = tl.load(prefix_or_seq + row)
        visible_len = tl.where(in_len > 0, pref_len + in_len, 0)
        write_start = tl.where(in_len > 0, pref_len, 0)
    else:
        visible_len = tl.load(prefix_or_seq + row)
        write_start = tl.maximum(visible_len - 1, 0)
    record = records + (row.to(tl.int64) * C + col) * 4
    address = tl.load(record, in_bounds, other=0)
    version = tl.load(record + 1, in_bounds, other=0)
    size = tl.load(record + 2, in_bounds, other=0)
    directory_generation = tl.load(record + 3, in_bounds, other=0)
    present = in_bounds & ((address != 0) | (version != 0) | (directory_generation != 0))
    stale = present & (directory_generation != generation)
    bad_present = present & (
        (address == 0)
        | ((address & 15) != 0)
        | (version <= 0)
        | (size < required_payload_bytes)
    )
    row_live = (generation != 0) & (visible_len > 0)
    visible_pages = (visible_len + page_tokens - 1) // page_tokens
    write_first_page = write_start // page_tokens
    overflow = row_live & (visible_pages > C)
    in_visible = in_bounds & row_live & (col < visible_pages)
    in_write = in_visible & (col >= write_first_page)
    dev_page = tl.load(device_table + row.to(tl.int64) * C + col, in_visible, other=1)
    bad_dev = in_visible & (
        (dev_page < -1)
        | (dev_page >= resident_pages)
        | (in_write & (dev_page <= 0))
    )
    missing_host = in_visible & (~in_write) & (dev_page <= 0) & (~present)
    if CHECK_SLOTS:
        slot = tl.load(cache_slots + row)
        bad_slot = row_live & ((slot < 0) | (slot >= slot_capacity))
    else:
        bad_slot = False
    invalid = bad_present | bad_dev | overflow | bad_slot
    stale_any = stale | missing_host
    verdict = tl.max(tl.where(invalid, 3, tl.where(stale_any, 2, 0)), 0)
    tl.atomic_max(errors + row, verdict, mask=verdict != 0, sem="relaxed")


def validate_host_preflight(
    attention,
    *,
    page_tokens: int,
    resident_pages: int,
    required_payload_bytes: int,
    visible_lengths: torch.Tensor | None = None,
    write_starts: torch.Tensor | None = None,
) -> None:
    """Fail-closed pre-RoPE validation of host descriptors, payload extents,
    sealed-prefix vs active-write residency, and persistent cache slots.

    Runs once before live KV/GDN writes without H2D copies or hot-cache mutation.
    """
    host_pages = getattr(attention, "qsa_host_pages", None)
    generations = getattr(attention, "qsa_host_row_generations", None)
    errors = getattr(attention, "qsa_host_row_errors", None)
    if host_pages is None or generations is None or errors is None:
        return
    records = host_pages.view(torch.int64)
    batch, columns, _ = records.shape
    if not batch or not columns:
        return
    is_prefill = bool(getattr(attention, "is_prefill", False))
    is_target_verify = bool(getattr(attention, "is_target_verify", False))
    is_cuda_graph = bool(getattr(attention, "is_cuda_graph", False))
    device_table = getattr(attention, "kv_cache_kernel_block_id_device", None)
    valid_table = (
        device_table is not None
        and device_table.ndim == 2
        and device_table.shape[0] >= batch
        and device_table.shape[1] >= columns
    )
    use_prefill_lengths = False
    prefix_or_seq = None
    input_lengths = None
    if visible_lengths is not None and visible_lengths.numel() >= batch:
        if write_starts is not None and write_starts.numel() >= batch:
            use_prefill_lengths = True
            prefix_or_seq = write_starts[:batch].to(dtype=torch.int32).contiguous()
            input_lengths = (
                visible_lengths[:batch].to(dtype=torch.int32) - prefix_or_seq
            ).clamp_min(0).contiguous()
        else:
            prefix_or_seq = visible_lengths[:batch].to(dtype=torch.int32).contiguous()
            input_lengths = prefix_or_seq
    elif is_prefill:
        pref_dev = getattr(attention, "prefix_lengths_device", None)
        in_dev = getattr(attention, "input_lengths_device", None)
        if (
            pref_dev is not None
            and in_dev is not None
            and pref_dev.numel() >= batch
            and in_dev.numel() >= batch
        ):
            use_prefill_lengths = True
            prefix_or_seq = pref_dev[:batch].to(dtype=torch.int32).contiguous()
            input_lengths = in_dev[:batch].to(dtype=torch.int32).contiguous()
    else:
        seq_dev = getattr(attention, "sequence_lengths_plus_1_device", None)
        if seq_dev is not None and seq_dev.numel() >= batch:
            prefix_or_seq = seq_dev[:batch].to(dtype=torch.int32).contiguous()
            input_lengths = prefix_or_seq

    if not valid_table or prefix_or_seq is None:
        # Fallback when device_table/lengths are unavailable (synthetic unit tests):
        # still enforce descriptor alignment and layer payload extent via zero lengths.
        device_table_arg = torch.ones((batch, columns), dtype=torch.int32, device=records.device)
        prefix_or_seq = torch.zeros((batch,), dtype=torch.int32, device=records.device)
        input_lengths = prefix_or_seq
        use_prefill_lengths = False
    else:
        device_table_arg = device_table[:batch, :columns].contiguous()

    raw_slots = getattr(attention, "qsa_host_cache_slots", None)
    slot_cap = int(getattr(attention, "qsa_host_cache_slot_capacity", 0) or 0)
    # Validate persistent slots whenever persistent slots are active (decode,
    # target verify, or CUDA Graph buckets). Oversized eager batches (batch >
    # slot_cap) and eager ragged prefills fall back to ephemeral 1:1 scratch
    # (effective_slots=None), so skip persistent-slot rejection there.
    check_slots = bool(
        raw_slots is not None
        and slot_cap > 0
        and raw_slots.numel() >= batch
        and (not is_prefill or is_target_verify or is_cuda_graph)
        and (is_cuda_graph or batch <= slot_cap)
    )
    cache_slots_arg = (
        raw_slots[:batch].to(dtype=torch.int32).contiguous() if check_slots else errors
    )
    _validate_host_preflight[(batch, triton.cdiv(columns, 128))](
        records,
        generations,
        device_table_arg,
        prefix_or_seq,
        input_lengths,
        cache_slots_arg,
        errors,
        int(page_tokens),
        int(resident_pages),
        max(1, int(required_payload_bytes)),
        slot_cap if check_slots else 0,
        IS_PREFILL=use_prefill_lengths,
        CHECK_SLOTS=check_slots,
        C=columns,
        TILE=128,
    )


def suppress_live_writes(offsets, row_errors):
    """Route invalid rows to the allocator's non-serving page zero."""
    rows = row_errors.numel()
    dummy = torch.arange(2, dtype=offsets.dtype, device=offsets.device).view(1, 1, 2, 1)
    if offsets.shape[0] == rows:
        errors = row_errors.reshape(rows, 1, 1, 1)
    elif offsets.shape[0] == rows + 1:
        # Request-lane draft graphs append one reserved-block-0 sentinel row.
        errors = torch.nn.functional.pad(
            row_errors.reshape(rows), (0, 1), value=1
        ).reshape(rows + 1, 1, 1, 1)
    else:
        raise ValueError(
            f"suppress_live_writes row mismatch: offsets={offsets.shape[0]}, row_errors={rows}"
        )
    return torch.where(errors == 0, offsets, dummy)


class LayerHotCache:
    """Bounded persistent per-layer GPU hot-KV pages and exact-LRU slot metadata.

    Keyed solely by ``(tag, layer_id, kv_dtype)`` so HBM is strictly bounded and
    never accumulates across sequence widths. Once frozen (e.g. for CUDA Graph
    capture), its storage addresses are immutable across all buckets and replays.
    """

    def __init__(
        self,
        *,
        max_slots: int | None = None,
        max_batch: int | None = None,
        hot_pages_per_row: int,
        page_tokens: int,
        atom_tokens: int,
        kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        slots = max_slots if max_slots is not None else max_batch
        if slots is None or int(slots) <= 0:
            raise ValueError("LayerHotCache requires a positive max_slots")
        self.max_slots = int(slots)
        self.max_batch = self.max_slots
        self.hot_pages_per_row = int(hot_pages_per_row)
        self.hot_atoms = self.hot_pages_per_row * (page_tokens // atom_tokens)
        self.dtype = dtype
        self.device = device
        self.frozen = False
        self._hot_pages_by_resident: dict[int, torch.Tensor] = {}
        pages = 1 + self.max_slots * self.hot_pages_per_row
        self.kv = torch.empty(
            (pages, 2, kv_heads, page_tokens, head_dim), dtype=dtype, device=device
        )
        self.scale = (
            torch.empty((pages, 2 * kv_heads * page_tokens), dtype=torch.float32, device=device)
            if dtype == torch.float8_e4m3fn
            else None
        )
        self.slot_addr = torch.zeros((self.max_slots, self.hot_atoms), dtype=torch.int64, device=device)
        self.slot_generation = torch.zeros((self.max_slots, self.hot_atoms), dtype=torch.int64, device=device)
        self.slot_atom_in_page = torch.full((self.max_slots, self.hot_atoms), -1, dtype=torch.int32, device=device)
        self.slot_logical_atom = torch.full((self.max_slots, self.hot_atoms), -1, dtype=torch.int32, device=device)
        self.lru_slots = (
            torch.arange(self.hot_atoms, dtype=torch.int16, device=device)
            .unsqueeze(0)
            .expand(self.max_slots, self.hot_atoms)
            .contiguous()
        )

    def freeze(self) -> None:
        """Mark GPU allocations immutable so captured CUDA Graph pointers stay valid."""
        self.frozen = True

    def clear(self) -> None:
        """Invalidate all cached hot slots in place (preserves captured addresses)."""
        self.slot_addr.zero_()
        self.slot_generation.zero_()
        self.slot_atom_in_page.fill_(-1)
        self.slot_logical_atom.fill_(-1)
        self.lru_slots.copy_(
            torch.arange(self.hot_atoms, dtype=torch.int16, device=self.device)
            .unsqueeze(0)
            .expand(self.max_slots, self.hot_atoms)
        )

    def hot_pages_table(self, resident_pages: int) -> torch.Tensor:
        """Stable [max_slots, hot_pages_per_row] virtual page IDs for this cache."""
        resident = int(resident_pages)
        table = self._hot_pages_by_resident.get(resident)
        if table is None:
            pages = 1 + self.max_slots * self.hot_pages_per_row
            table = torch.arange(
                resident + 1, resident + pages, device=self.device, dtype=torch.int32
            ).view(self.max_slots, self.hot_pages_per_row)
            self._hot_pages_by_resident[resident] = table
        return table

    def view_all(self):
        pages = self.kv.shape[0]
        kv_flat = self.kv.view(pages, -1)
        meta = (
            self.slot_addr,
            self.slot_generation,
            self.slot_atom_in_page,
            self.slot_logical_atom,
            self.lru_slots,
        )
        return self.kv, kv_flat, self.scale, meta

    def view_for_batch(self, batch: int):
        pages = 1 + batch * self.hot_pages_per_row
        kv = self.kv[:pages]
        kv_flat = kv.view(pages, -1)
        scale = self.scale[:pages] if self.scale is not None else None
        meta = (
            self.slot_addr[:batch],
            self.slot_generation[:batch],
            self.slot_atom_in_page[:batch],
            self.slot_logical_atom[:batch],
            self.lru_slots[:batch],
        )
        return kv, kv_flat, scale, meta


def read_counter_tensor(counters: torch.Tensor, *, reset: bool = False) -> dict[str, int]:
    """Read zero-sync GPU uint64[4] counters on demand (outside CUDA Graph capture)."""
    if counters.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cannot read HiSparse counters during CUDA Graph capture")
    values = [int(v) & 0xFFFFFFFFFFFFFFFF for v in counters.detach().cpu().tolist()]
    if reset:
        counters.zero_()
    return {
        "resident_hits": values[0],
        "hot_cache_hits": values[1],
        "host_misses": values[2],
        "host_miss_bytes": values[3],
    }


def apply_qsa_init_resource(model, init_resource) -> None:
    """Update model-owned HiSparse hot-cache state on PyWrappedModel initialize().

    Clears persistent hot caches ONLY when ``init_resource.kv_cache is None``
    (e.g. decodeWarmUp teardown before real KV sizing), preserving frozen
    captured buffers across subsequent non-None wrapper binds (such as
    ``sp_prefill_draft_model_`` sharing ``py_sp_model`` with ``draft_model_``).
    """
    if getattr(init_resource, "kv_cache", None) is None:
        model._qsa_layer_hot_caches.clear()
        model._qsa_hisparse_counters = None
        model._qsa_stats_poller = None
    model._qsa_max_persistent_queries = max(
        1, int(getattr(init_resource, "max_persistent_queries", 1) or 1)
    )


class HostPagedReader:
    """Gather missed Host atoms into bounded persistent per-layer GPU hot-KV caches."""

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
        hot_pages=None,
        max_slots=None,
        max_persistent_queries=1,
        persistent=True,
        is_cuda_graph=False,
        layer_hot_caches=None,
        stats_counters=None,
        shared_scratch=None,
    ):
        from rtp_llm.ops.compute_ops import QsaHostGatherWorkspace

        device = kv_pool.device
        self.batch = int(batch)
        self.queries = int(queries)
        self.width = int(width)
        self.resident_pages = int(kv_pool.shape[0])
        self.page_tokens = int(page_tokens)
        self.atom_tokens = int(atom_tokens)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.kv_dtype = kv_pool.dtype
        self.device = device
        self.is_cuda_graph = bool(is_cuda_graph)
        # Persistent per-layer hot caches (model-owned when provided so state
        # persists across eager steps and CUDA Graph buckets).
        if layer_hot_caches is not None:
            self.layer_hot_caches = layer_hot_caches
        elif isinstance(shared_scratch, dict):
            self.layer_hot_caches = shared_scratch
        else:
            self.layer_hot_caches = {}
        self._ephemeral_layer_caches: dict[tuple, LayerHotCache] = {}
        self.persistent = bool(persistent)
        requested_slots = int(max_slots) if (max_slots is not None and int(max_slots) > 0) else 0
        capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        graph_warmup = os.environ.get("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD") == "1"

        # Overflow contract: when batch exceeds the configured persistent slot
        # capacity, never widen max_slots while still passing cache_slots (which
        # carry -1 for rows >= slot_cap). Eager forwards (and initCapture's
        # max_bs warmup probe) fall back cleanly to ephemeral 1:1 scratch; real
        # CUDA Graph buckets fail closed.
        if self.persistent and requested_slots > 0 and self.batch > requested_slots:
            if (self.is_cuda_graph and not graph_warmup) or capturing:
                raise RuntimeError(
                    f"QSA graph batch={self.batch} exceeds hot-cache slot capacity={requested_slots}"
                )
            self.persistent = False

        # Fixed bounded hot-pages-per-row policy (NEVER keyed by or clamped to
        # incidental sequence `columns`). Include max_persistent_queries (e.g.
        # 1 + gen_num_per_cycle for MTP draft+commit sharing) before the first
        # freeze so a later multi-query capture fits the frozen allocation.
        atoms_per_page = self.page_tokens // self.atom_tokens
        max_hot_pages = 32767 // atoms_per_page
        single_query_pages = math.ceil(math.ceil(self.width / self.atom_tokens) / atoms_per_page)
        min_pages = math.ceil(self.queries * math.ceil(self.width / self.atom_tokens) / atoms_per_page)
        persistent_queries = max(self.queries, max(1, int(max_persistent_queries)))
        persistent_min_pages = math.ceil(
            persistent_queries * math.ceil(self.width / self.atom_tokens) / atoms_per_page
        )
        self.min_pages = min_pages
        required_pages = persistent_min_pages if self.persistent else min_pages
        if hot_pages is None:
            env_hot_pages = os.environ.get("QWEN4_QSA_HISPARSE_HOT_PAGES")
            if env_hot_pages:
                parsed = int(env_hot_pages)
                if parsed > 0:
                    hot_pages = parsed
        if hot_pages is not None:
            per_request = max(int(hot_pages), required_pages)
        else:
            per_request = max(required_pages, 2 * single_query_pages)
        per_request = min(per_request, max_hot_pages)

        # If a persistent cache already exists for this dtype, align workspace
        # hot_pages to it when this forward fits; if this forward exceeds a
        # frozen cache, fall back cleanly to ephemeral non-persistent scratch
        # in eager mode (or fail-closed during CUDA Graph capture).
        existing_persistent = next(
            (
                st
                for st in self.layer_hot_caches.values()
                if isinstance(st, LayerHotCache) and st.dtype == self.kv_dtype
            ),
            None,
        )
        if self.persistent and existing_persistent is not None:
            if (
                self.batch <= existing_persistent.max_slots
                and self.min_pages <= existing_persistent.hot_pages_per_row
            ):
                per_request = existing_persistent.hot_pages_per_row
            elif existing_persistent.frozen or capturing:
                if (self.is_cuda_graph and not graph_warmup) or capturing:
                    raise RuntimeError(
                        "QSA graph bucket exceeds frozen persistent hot-cache capacity "
                        f"(batch={self.batch}, min_pages={self.min_pages}, "
                        f"frozen_slots={existing_persistent.max_slots}, "
                        f"frozen_hot_pages={existing_persistent.hot_pages_per_row})"
                    )
                self.persistent = False
            elif not self.is_cuda_graph:
                # Keep existing persistent allocation bounded; use ephemeral scratch
                # for oversized eager forwards.
                self.persistent = False
            # Else: unfrozen pre-capture cache promoted once before capture begins.

        self.per_request = per_request
        self.max_slots = requested_slots if (self.persistent and requested_slots > 0) else self.batch
        self.workspace = QsaHostGatherWorkspace(
            self.batch, columns, self.queries, self.width, self.page_tokens, self.atom_tokens, per_request, device
        )
        # Zero-sync GPU uint64[4] counters:
        # [resident_hits, hot_cache_hits, host_misses, host_miss_bytes].
        self.stats_counters = (
            stats_counters if stats_counters is not None else self.workspace.counters
        )
        self.row_words = torch.empty((self.batch, 2), dtype=torch.int64, device=device)
        self.rows = self.row_words.view(torch.uint8)
        self.query = torch.empty(
            (self.batch, q_heads, self.queries, self.head_dim), device=device, dtype=torch.bfloat16
        )
        self.visible = torch.empty((self.batch, self.queries), dtype=torch.int32, device=device)
        self.selection = torch.empty((self.batch, self.queries, self.width), dtype=torch.int32, device=device)
        self.packed_selection = torch.empty((self.batch, self.queries, self.width + 1), dtype=torch.int32, device=device)
        self.output = torch.empty_like(self.query)
        self.gated_output = torch.empty(
            (self.batch, self.queries, q_heads, self.head_dim), device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        split_tiles = math.ceil(self.width / 64)
        splits = min(8, max(2, 1 << (split_tiles - 1).bit_length()))
        self.partial = torch.empty(
            (self.batch, q_heads, self.queries, splits, self.head_dim + 2), device=device, dtype=torch.float32
        )

    def _layer_cache_key(self, kv_cache) -> tuple:
        return (
            getattr(kv_cache, "tag", "default"),
            int(getattr(kv_cache, "layer_id", -1)),
            self.kv_dtype,
        )

    def _get_ephemeral_layer_cache(self, key: tuple) -> LayerHotCache:
        state = self._ephemeral_layer_caches.get(key)
        if state is None:
            state = LayerHotCache(
                max_slots=self.batch,
                hot_pages_per_row=self.per_request,
                page_tokens=self.page_tokens,
                atom_tokens=self.atom_tokens,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                dtype=self.kv_dtype,
                device=self.device,
            )
            self._ephemeral_layer_caches[key] = state
        return state

    def _get_layer_hot_cache(self, kv_cache, *, freeze: bool = False) -> tuple[LayerHotCache, bool]:
        key = self._layer_cache_key(kv_cache)
        if not self.persistent:
            return self._get_ephemeral_layer_cache(key), False
        stream_capturing = (
            self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        )
        state = self.layer_hot_caches.get(key)
        if state is None:
            state = LayerHotCache(
                max_slots=self.max_slots,
                hot_pages_per_row=self.per_request,
                page_tokens=self.page_tokens,
                atom_tokens=self.atom_tokens,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                dtype=self.kv_dtype,
                device=self.device,
            )
            if freeze or self.is_cuda_graph or stream_capturing:
                state.freeze()
            self.layer_hot_caches[key] = state
            return state, True
        fits = (
            self.batch <= state.max_slots
            and self.min_pages <= state.hot_pages_per_row
            and self.per_request == state.hot_pages_per_row
        )
        if fits:
            if freeze or self.is_cuda_graph or stream_capturing:
                state.freeze()
            return state, True
        if state.frozen or stream_capturing:
            if stream_capturing or self.is_cuda_graph:
                raise RuntimeError(
                    "QSA graph buckets must share a frozen hot-cache allocation sized for the largest bucket"
                )
            return self._get_ephemeral_layer_cache(key), False
        if self.is_cuda_graph:
            # Promote an unfrozen pre-capture cache once before graph capture begins,
            # then freeze it permanently.
            state = LayerHotCache(
                max_slots=max(self.max_slots, state.max_slots),
                hot_pages_per_row=max(self.per_request, state.hot_pages_per_row),
                page_tokens=self.page_tokens,
                atom_tokens=self.atom_tokens,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                dtype=self.kv_dtype,
                device=self.device,
            )
            if freeze or self.is_cuda_graph:
                state.freeze()
            self.layer_hot_caches[key] = state
            return state, True
        # Even when not yet frozen, keep persistent HBM bounded and avoid freeing
        # an existing cache; use ephemeral scratch for an oversized eager forward.
        return self._get_ephemeral_layer_cache(key), False

    def preallocate_layer(self, kv_cache, *, freeze: bool = False) -> None:
        """Ensure per-layer persistent hot-cache buffers exist (and optionally freeze)."""
        self._get_layer_hot_cache(kv_cache, freeze=freeze or self.is_cuda_graph)

    def clear_hot_cache(self) -> None:
        """Clear all per-layer hot-cache metadata owned/referenced by this reader."""
        for state in self.layer_hot_caches.values():
            if isinstance(state, LayerHotCache):
                state.clear()
        for state in self._ephemeral_layer_caches.values():
            state.clear()
        self.workspace.reset_hot_cache()

    def read_stats(self, *, reset: bool = False) -> dict[str, int]:
        """Read zero-sync GPU counters to host (diagnostics only, outside CUDA Graph)."""
        return read_counter_tensor(self.stats_counters, reset=reset)

    def reset_stats(self) -> None:
        self.stats_counters.zero_()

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
        cache_slots=None,
        validate_only=False,
    ):
        resident = kv_cache.kv_cache_base
        if resident.shape[0] != self.resident_pages or resident.dtype != self.kv_dtype:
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
        layer_cache, use_persistent_slots = self._get_layer_hot_cache(kv_cache)
        layer_kv, layer_kv_flat, layer_scale, hot_meta = layer_cache.view_all()
        hot_pages_table = layer_cache.hot_pages_table(self.resident_pages)
        effective_slots = cache_slots if use_persistent_slots else None
        kv_offset, scale_offset = kv_cache.qsa_host_offsets
        self.workspace.resolve(
            selection,
            self.visible,
            self.rows,
            expected_generations,
            host_pages,
            device_table,
            hot_pages_table,
            layer_kv_flat,
            layer_scale,
            self.kv_heads,
            self.head_dim,
            kv_offset,
            scale_offset,
            packed,
            self.resident_pages,
            validate_only,
            hot_meta,
            self.stats_counters,
            effective_slots,
        )
        _record_row_error[(triton.cdiv(self.batch, 32),)](
            self.workspace.status, row_errors, self.batch, 32
        )
        return layer_kv, layer_scale

    def read(self, q, kv_cache, *, output_gate=None, **metadata):
        live = q.shape[2]
        if live != self.queries:
            self.query.zero_()
        self.query[:, :, :live].copy_(q)
        layer_kv, layer_scale = self.resolve(kv_cache, **metadata)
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
            _scratch=(layer_kv, layer_scale),
        )
        return result[:, :, :live]

    def stage_prefill_chunk(
        self,
        kv_cache,
        *,
        device_table: torch.Tensor,
        host_pages: torch.Tensor,
        expected_generations: torch.Tensor,
        prefix_pages: torch.Tensor,
        row_errors: torch.Tensor,
        staging_capacity: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None]]:
        """Stage all missing Host prefix pages for a continuation prefill chunk once per layer."""
        from rtp_llm.ops.compute_ops import stage_qsa_prefill_host_pages

        resident = kv_cache.kv_cache_base
        if resident.shape[0] != self.resident_pages or resident.dtype != self.kv_dtype:
            raise RuntimeError("QSA Host reader cache layout changed")
        chunk_rows, columns = int(device_table.shape[0]), int(device_table.shape[1])
        cap = max(1, int(staging_capacity))
        staging = getattr(self, "_prefill_staging", None)
        if (
            staging is None
            or staging.staging_capacity < cap
            or staging.max_rows < chunk_rows
            or staging.columns != columns
            or staging.dtype != self.kv_dtype
            or staging.device != self.device
        ):
            staging = PrefillHostStagingWorkspace(
                max_rows=max(chunk_rows, staging.max_rows if staging is not None else 1),
                columns=columns,
                staging_capacity=max(cap, staging.staging_capacity if staging is not None else 1),
                page_tokens=self.page_tokens,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                dtype=self.kv_dtype,
                device=self.device,
            )
            self._prefill_staging = staging
        patched = staging.patched_table[:chunk_rows]
        kv_offset, scale_offset = kv_cache.qsa_host_offsets
        stage_qsa_prefill_host_pages(
            device_table.contiguous(),
            host_pages.contiguous(),
            expected_generations.contiguous(),
            prefix_pages.contiguous(),
            row_errors,
            staging.staging_kv_flat,
            staging.staging_scale_flat,
            patched,
            staging.staging_counter,
            staging.stage_jobs,
            self.stats_counters,
            self.kv_heads,
            self.head_dim,
            self.page_tokens,
            self.atom_tokens,
            kv_offset,
            scale_offset,
            self.resident_pages,
        )
        return patched, (staging.staging_kv, staging.staging_scale)


DEFAULT_PREFILL_STAGING_MAX_PAGES = 512


def prefill_staging_max_pages() -> int:
    raw = os.environ.get("QWEN4_HISPARSE_PREFILL_STAGING_PAGES")
    if raw:
        val = int(raw)
        if val > 0:
            return val
    return DEFAULT_PREFILL_STAGING_MAX_PAGES


def plan_prefill_host_chunks(
    prefix_page_counts: list[int],
    max_staging_pages: int = DEFAULT_PREFILL_STAGING_MAX_PAGES,
) -> list[tuple[int, int, int]]:
    """Partition request rows into contiguous chunks fitting within max_staging_pages."""
    if max_staging_pages <= 0:
        raise ValueError(f"max_staging_pages must be positive, got {max_staging_pages}")
    chunks: list[tuple[int, int, int]] = []
    n = len(prefix_page_counts)
    idx = 0
    while idx < n:
        p = max(0, int(prefix_page_counts[idx]))
        if p > max_staging_pages:
            chunks.append((idx, idx + 1, p))
            idx += 1
            continue
        begin = idx
        total = p
        idx += 1
        while idx < n:
            nxt = max(0, int(prefix_page_counts[idx]))
            if nxt > max_staging_pages or total + nxt > max_staging_pages:
                break
            total += nxt
            idx += 1
        chunks.append((begin, idx, total))
    return chunks


class PrefillHostStagingWorkspace:
    """Transient per-forward staging buffer shared across all QSA layers during continuation prefill."""

    def __init__(
        self,
        *,
        max_rows: int,
        columns: int,
        staging_capacity: int,
        page_tokens: int,
        kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.max_rows = int(max_rows)
        self.columns = int(columns)
        self.staging_capacity = max(1, int(staging_capacity))
        self.dtype = dtype
        self.device = device
        slots = 1 + self.staging_capacity
        self.staging_kv = torch.empty(
            (slots, 2, int(kv_heads), int(page_tokens), int(head_dim)),
            dtype=dtype,
            device=device,
        )
        self.staging_kv_flat = self.staging_kv.view(slots, -1)
        if dtype == torch.float8_e4m3fn:
            self.staging_scale = torch.empty(
                (slots, 2, int(kv_heads), int(page_tokens)),
                dtype=torch.float32,
                device=device,
            )
            self.staging_scale_flat = self.staging_scale.view(slots, -1)
        else:
            self.staging_scale = None
            self.staging_scale_flat = None
        self.patched_table = torch.empty(
            (self.max_rows, self.columns), dtype=torch.int32, device=device
        )
        self.staging_counter = torch.empty((1,), dtype=torch.int32, device=device)
        self.stage_jobs = torch.empty(
            (self.staging_capacity, 3), dtype=torch.int32, device=device
        )
