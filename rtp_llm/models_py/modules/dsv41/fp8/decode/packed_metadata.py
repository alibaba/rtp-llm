"""Request-major packed V4.1 verification metadata with static token capacity.

The model tensor uses [execution_groups, group_width, H] for existing GEMMs.
That view never defines request boundaries: device lengths/cumulative lengths
own all positions, cache writes and attention request ids.

Fusion
------
``update_packed_decode_metadata`` runs inside the target-verify CUDA graph, so
every eager aten kernel it launches is replayed on every step.  The dense path
already collapses its equivalents into Triton kernels
(``_fused_prepare_meta_triton``); this module now does the same for the three
hottest groups:

* ``packed_pool_slots`` (write map + ``[rows, window]`` read map) →
  ``packed_pool_slots_fused``, which also writes the int32
  ``swa_global_slots`` buffer directly instead of materialising an int64
  tensor and converting it.
* the ``arange(win)`` / broadcast sub-clamp-add / ``where`` window that is
  copied into ``meta.swa_abs_idx`` → ``packed_swa_abs_idx_fused``; the filled
  buffer doubles as the read-map positions, so no second ``[rows, window]``
  tensor is built.
* ``arange(batch) < live`` → ``packed_valid_requests_fused``, and the per-tag
  ``zero_() + copy_()`` block-table refresh → the existing
  ``try_snapshot_block_tables``.

Fallback
--------
Every fused helper returns ``False`` instead of raising when the inputs are not
something the kernel can reproduce exactly (CPU tensors, unsupported dtypes,
mismatched shapes, aliased storage, or a Triton/CUDA import failure).  The
eager chain is then executed verbatim, so numerics and error behaviour are
unchanged — including for CPU-only unit tests, which never take the fused path.
"""

from __future__ import annotations

from dataclasses import replace

import torch


def _load_fused_kernels():
    """Return the Triton fusion module, or ``None`` when it is unavailable."""
    try:
        from rtp_llm.models_py.modules.dsv41.fp8.decode import (
            _fused_prepare_meta_triton,
        )
    except ImportError:  # pragma: no cover - Triton/CUDA not installed
        return None
    return _fused_prepare_meta_triton


def packed_execution_shape(request_capacity: int, token_count: int) -> tuple[int, int]:
    """Factor all token rows into rectangular groups, with room for every request."""
    if request_capacity <= 0 or token_count < request_capacity:
        raise ValueError("Packed verification needs at least one row per request slot")
    width = token_count // request_capacity
    while token_count % width:
        width -= 1
    return token_count // width, width


def packed_row_mapping(lengths, prefixes, row_count, cu_seqlens=None):
    """Return (request, absolute position, cumulative lengths), without D2H."""
    if lengths.ndim != 1 or prefixes.shape != lengths.shape or not lengths.numel():
        raise ValueError("Packed verification requires one length/prefix per request")
    lengths = lengths.to(torch.int64)
    prefixes = prefixes.to(device=lengths.device, dtype=torch.int64)
    if cu_seqlens is None:
        cu_seqlens = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    else:
        if cu_seqlens.shape != (lengths.numel() + 1,):
            raise ValueError("Packed cumulative lengths must have B+1 entries")
        cu_seqlens = cu_seqlens.to(device=lengths.device, dtype=torch.int64)
    rows = torch.arange(row_count, device=lengths.device, dtype=torch.int64)
    request = torch.searchsorted(cu_seqlens[1:].contiguous(), rows, right=True)
    # Graph padding consists of explicit dummy requests, so every row belongs
    # to a request. Clamp only to keep malformed metadata from an OOB gather;
    # the caller validates lengths and the fixed total before dispatch.
    request = request.clamp_max(lengths.numel() - 1)
    positions = prefixes[request] + rows - cu_seqlens[request]
    return request, positions, cu_seqlens


def packed_pool_slots(table, request, positions, entries, tokens_per_block):
    """Translate arbitrary query/request maps; nonallocated pages stay -1."""
    columns = positions.clamp_min(0) // tokens_per_block
    valid = (positions >= 0) & (columns < table.shape[1])
    blocks = table[request.long(), columns.clamp_max(table.shape[1] - 1)].long()
    slots = blocks * entries + positions.remainder(entries)
    return torch.where(valid & (blocks > 0), slots, torch.full_like(slots, -1))


def _validate_packed_tables(capacities, tables, batch):
    if tables is None:
        raise ValueError("Packed verification requires tagged block tables")
    unknown = set(tables) - capacities.keys()
    if unknown:
        raise ValueError(
            f"Packed verification received unknown block table tags: {sorted(unknown)}"
        )
    for tag, capacity in capacities.items():
        table = tables[tag] if tag in tables else None
        shape = None if table is None else tuple(table.shape)
        if (
            table is None
            or table.ndim != 2
            or table.shape[0] != batch
            or table.shape[1] <= 0
        ):
            raise ValueError(
                f"Packed verification requires a complete block table for {tag}: "
                f"src_shape={shape}, dst_shape={capacity}"
            )


def update_packed_decode_metadata(
    meta,
    attention_inputs,
    paged_block_tables,
    paged_pool_entries_per_block,
    paged_pool_tokens_per_block,
    *,
    valid_request_count: int | None = None,
    valid_request_count_device: torch.Tensor | None = None,
    capture_full_width_lengths=False,
):
    """Refresh graph-stable buffers; all data-dependent work stays on device."""
    from rtp_llm.models_py.modules.dsv41.attn_type import DECODER_SWA_KV, SWA_KV

    device = meta.start_pos.device
    lengths = attention_inputs.input_lengths_device
    prefixes = attention_inputs.prefix_lengths_device
    if (
        meta.is_cuda_graph
        and device.type == "cuda"
        and (
            lengths is None
            or not lengths.is_cuda
            or prefixes is None
            or not prefixes.is_cuda
        )
    ):
        raise ValueError(
            "Packed graph preparation requires device lengths and prefixes"
        )
    if lengths is None or not lengths.numel():
        lengths = attention_inputs.input_lengths
    if prefixes is None or not prefixes.numel():
        prefixes = attention_inputs.prefix_lengths
    lengths = lengths.to(device=device, dtype=torch.int64)
    prefixes = prefixes.to(device=device, dtype=torch.int64)
    batch = int(lengths.numel())
    rows = meta.total_tokens
    if batch != meta.packed_request_capacity:
        raise ValueError(
            "Packed metadata capacity must match the captured token/request shapes"
        )
    cu = attention_inputs.cu_seqlens_device
    if cu is not None and not cu.numel():
        cu = None
    request, positions, cu = packed_row_mapping(lengths, prefixes, rows, cu)
    live = batch if valid_request_count is None else valid_request_count
    if valid_request_count_device is not None:
        if valid_request_count is not None:
            raise ValueError("Specify only one packed live request count")
        live_device = valid_request_count_device
        if not (
            live_device.numel() == 1
            and live_device.dtype == torch.int32
            and live_device.device == device
            and live_device.is_contiguous()
        ):
            raise ValueError(
                "Packed live request count must be one contiguous device int32"
            )
        # The runner validates the count before filling this persistent device
        # input. Captured preparation must consume it without a scalar readback.
        valid_request_count_device = live_device.reshape(())
    elif not 0 <= live <= batch:
        raise ValueError("Packed live request count exceeds capture capacity")
    _validate_packed_tables(
        {tag: dst.shape for tag, dst in meta.pool_block_tables.items()},
        paged_block_tables,
        batch,
    )
    for tag, dst in meta.pool_block_tables.items():
        src = paged_block_tables[tag]
        if src.shape[1] > dst.shape[1]:
            raise ValueError(
                f"Packed block table exceeds captured capacity for {tag}: "
                f"src_shape={tuple(src.shape)}, dst_shape={tuple(dst.shape)}"
            )
    meta.is_packed = True
    meta.start_pos[:batch].copy_(prefixes)
    meta.input_lengths[:batch].copy_(lengths)
    meta.position_ids.copy_(positions)
    meta.position_ids_long.copy_(positions)
    meta.req_id_per_token.copy_(request)
    meta.req_id_per_token_long.copy_(request)
    meta.decode_seq_start_per_req[:batch].copy_(prefixes)
    meta.decode_cu_seq_per_req[: batch + 1].copy_(cu)
    fused = _load_fused_kernels()
    valid_requests = meta.valid_requests[:batch]
    if fused is None or not fused.packed_valid_requests_fused(
        valid_requests, live, valid_request_count_device
    ):
        limit = (
            live if valid_request_count_device is None else valid_request_count_device
        )
        valid_requests.copy_(torch.arange(batch, device=device) < limit)

    win = meta.window_size
    if fused is not None and fused.packed_swa_abs_idx_fused(
        positions, meta.swa_abs_idx, win
    ):
        # The kernel wrote the window in place; reuse that buffer as the read
        # map so the read slots never materialise a second [rows, win] tensor.
        absolute = meta.swa_abs_idx.reshape(rows, win)
    else:
        columns = torch.arange(win, device=device, dtype=torch.int64)
        candidates = (positions[:, None] - win + 1).clamp_min(0) + columns
        absolute = torch.where(candidates <= positions[:, None], candidates, -1)
        meta.swa_abs_idx.copy_(absolute.reshape_as(meta.swa_abs_idx))
    # FlashMLA bounds the same index width for S execution rows. Those rows
    # can straddle requests, so use their maximum, not a request's last row.
    if capture_full_width_lengths:
        meta.swa_topk_length.fill_(win)
    else:
        visible = (
            (positions + 1).clamp(0, win).reshape(meta.batch_size, meta.q_len_per_req)
        )
        meta.swa_topk_length.copy_(visible.max(dim=1).values)
    meta.topk_buffer_compressed.fill_(-1)
    # ``zero_() + copy_()`` per tag is exactly what the batched snapshot writes:
    # the source rectangle, zeros elsewhere.
    if fused is None or not fused.try_snapshot_block_tables(
        meta.pool_block_tables, paged_block_tables, batch
    ):
        for tag, dst in meta.pool_block_tables.items():
            src = paged_block_tables[tag]
            dst.zero_()
            dst[:batch, : src.shape[1]].copy_(src)

    for tag in (SWA_KV, DECODER_SWA_KV):
        if tag not in meta.pool_block_tables:
            continue
        table = meta.pool_block_tables[tag]
        entries = paged_pool_entries_per_block[tag]
        span = paged_pool_tokens_per_block[tag]
        write_slots = meta.pool_write_slot_mappings[tag]
        if fused is None or not fused.packed_pool_slots_fused(
            table, request, positions, entries, span, out=write_slots
        ):
            write_slots.copy_(
                packed_pool_slots(table, request, positions, entries, span)
            )
        read_request = request[:, None].expand_as(absolute)
        if tag == SWA_KV:
            read_slots = meta.swa_global_slots
        else:
            child = meta.decoder_swa_metadata
            if child is None:
                child = replace(
                    meta,
                    pool_block_tables={**meta.pool_block_tables, SWA_KV: table},
                    pool_write_slot_mappings={
                        **meta.pool_write_slot_mappings,
                        SWA_KV: meta.pool_write_slot_mappings[tag],
                    },
                    paged_pool_tokens_per_block={
                        **meta.paged_pool_tokens_per_block,
                        SWA_KV: span,
                    },
                    swa_global_slots=torch.empty_like(meta.swa_global_slots),
                    sched_meta_cache={},
                )
                meta.decoder_swa_metadata = child
            child.is_packed = True
            read_slots = child.swa_global_slots
        if fused is None or not fused.packed_pool_slots_fused(
            table, read_request, absolute, entries, span, out=read_slots
        ):
            read_slots.copy_(
                packed_pool_slots(table, read_request, absolute, entries, span).int()
            )


def allocate_packed_decode_metadata(
    *, paged_block_tables=None, request_capacity=None, **kwargs
):
    from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_attn_metadata import (
        allocate_decode_metadata_fp8,
    )

    # V4.1 global ratio 1/2 metadata is owned by AttentionV41FP8. The shared
    # legacy metadata allocator only owns the sliding-window mappings here.
    if any(r != 0 for r in kwargs["compress_ratios"]):
        raise ValueError("Packed verification is restricted to V4.1 attention")
    groups = kwargs["max_batch_size"]
    requests = groups if request_capacity is None else request_capacity
    if not 0 < requests <= groups:
        raise ValueError("Packed request capacity must fit the execution groups")
    if paged_block_tables is not None:
        specs = kwargs["paged_pool_specs"]
        _validate_packed_tables(
            {tag: (requests, spec[2]) for tag, spec in specs.items()},
            paged_block_tables,
            requests,
        )
        # Native graph tables include the physical block reserve expanded to
        # kernel granularity. Its width can exceed ceil(max_seq/kernel)+1.
        # Allocate that full schema before capture; replay must never truncate
        # input columns or resize these graph-owned buffers.
        kwargs["paged_pool_specs"] = {
            tag: (entries, span, max(width, paged_block_tables[tag].shape[1]))
            for tag, (entries, span, width) in specs.items()
        }
    meta = allocate_decode_metadata_fp8(**kwargs)
    meta.is_packed = True
    meta.packed_request_capacity = requests
    meta.input_lengths = torch.empty_like(meta.start_pos)
    if requests < groups:
        # Extra groups tile real token rows, but never own requests or KV pages.
        # Their start positions and block tables were zeroed by the allocator.
        meta.input_lengths[requests:].zero_()
        meta.decode_cu_seq_per_req[requests + 1 :].fill_(meta.total_tokens)
    # The allocator can create a decoder SWA child before this field exists.
    if meta.decoder_swa_metadata is not None:
        meta.decoder_swa_metadata.is_packed = True
        meta.decoder_swa_metadata.packed_request_capacity = requests
        meta.decoder_swa_metadata.input_lengths = meta.input_lengths
    return meta
