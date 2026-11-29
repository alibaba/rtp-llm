"""Bounded startup warmup for V4.1 prefill attention, using private buffers.

The first model initialization can precede KV allocation. Independent kernels
are warmed then; a second call with the real cache schema warms pool layouts.
Only shapes/dtypes/strides are read from that cache. No collective or real pool
write is issued here. Request lengths remain runtime arguments to the Triton
metadata kernels, so arbitrary prefix reuse does not require an M/N grid.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import partial
from itertools import product

_WARMED: set[tuple] = set()


@dataclass(frozen=True)
class PoolLayout:
    region: int
    entries: int
    stride_bytes: int
    tokens_per_block: int
    owner_tokens_per_block: int
    ratio: int
    entry_width: int = 0


def _attention_key(attn):
    """Host-only specialization key, independent of layer and tensor pointers."""
    return (
        int(attn.compress_ratio),
        int(attn.n_heads),
        int(attn.head_dim),
        int(attn.window_size),
        int(getattr(attn, "index_topk", 0)),
        int(getattr(attn, "index_n_heads", 0)),
        int(getattr(attn, "index_head_dim", 0)),
        float(attn.eps),
        int(attn.freqs_cis.shape[0]),
        str(getattr(getattr(attn, "global_norm", None), "dtype", None)),
        str(getattr(getattr(attn, "index_k_norm", None), "dtype", None)),
        bool(getattr(attn, "_use_v4_kv_cache", False)),
    )


def _collect_attentions(v4):
    result = {}
    for layer in getattr(v4, "layers", ()):
        attn = getattr(layer, "attn", None)
        if attn is None or not hasattr(attn, "v41_config"):
            continue
        # Keep producer representatives: they also own the index norms.
        key = _attention_key(attn)
        if key not in result or getattr(attn, "is_kv_source", False):
            result[key] = attn
    return result


def _candidate_widths(max_seq_len, block_size, candidate_count):
    """One width for each reachable bitmap tile, plus the exact upper bound."""
    first = block_size * candidate_count + 1
    if first > max_seq_len:
        return ()
    widths = {first, int(max_seq_len)}
    width = 1 << (first - 1).bit_length()
    while width < max_seq_len:
        widths.add(width)
        widths.add(width + 1)
        width *= 2
    return tuple(sorted(widths))


def _collect_pool_layouts(attentions, kv_cache, cp_size, kv_cache_sharded):
    if kv_cache is None:
        return {}
    from rtp_llm.models_py.modules.dsv41.attn_type import (
        CSA_KV,
        CSA_STATE,
        HCA_KV,
        INDEXER_KV,
        INDEXER_KV_2,
        SWA_KV,
    )
    from rtp_llm.models_py.modules.dsv41.fp8._kv_cache_utils import (
        pool_entry_count,
        require_pool_tokens_per_block,
    )

    layouts = {}
    for attn in attentions.values():
        regions = [SWA_KV]
        ratio = int(attn.compress_ratio)
        if getattr(attn, "is_kv_source", False):
            regions.extend(
                (
                    CSA_KV if ratio == 2 else HCA_KV,
                    attn._indexer_region()
                    if getattr(attn, "_use_v4_kv_cache", False)
                    else INDEXER_KV,
                )
            )
            if ratio == 2:
                regions.append(CSA_STATE)
        for region in regions:
            from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
                indexer_region_for_ratio,
                swa_region_for_layer,
            )

            physical_tag = (
                swa_region_for_layer(kv_cache, attn.layer_id)
                if region == SWA_KV
                else (
                    indexer_region_for_ratio(kv_cache, ratio)
                    if region == INDEXER_KV
                    else region
                )
            )
            cache = kv_cache.get_layer_cache(attn.layer_id, physical_tag)
            base = cache.kv_cache_base
            if base is None or len(base.shape) != 2 or not base.shape[0]:
                raise RuntimeError(f"V4.1 warmup missing allocated region {region}")
            dtype, width = attn._pool_spec[region]
            stride = int(base.shape[1]) * base.element_size()
            if region == SWA_KV and kv_cache_sharded:
                stride *= cp_size  # Encoder/decoder sees reconstructed full pages.
            entries = pool_entry_count(kv_cache, physical_tag)
            if entries is None:
                entries = stride // (int(width) * dtype.itemsize)
            tpb = require_pool_tokens_per_block(kv_cache, region=physical_tag)
            owner = (
                int(kv_cache.get_seq_size_per_block(physical_tag))
                if kv_cache_sharded
                else tpb
            )
            layout = PoolLayout(region, entries, stride, tpb, owner, ratio, int(width))
            layouts[(layout, _attention_key(attn))] = attn
    return layouts


def _private_pool(layout, width, device):
    import torch

    raw = torch.zeros((2, layout.stride_bytes), dtype=torch.uint8, device=device)
    return raw.as_strided((2, layout.entries, width), (layout.stride_bytes, width, 1))


def _require_launch(result, label, *, enabled=True):
    if result is None or result is False:
        if enabled:
            raise RuntimeError(f"V4.1 startup warmup rejected reachable {label}")
        logging.info("[DSV41 Attention] skipped disabled/unsupported %s", label)
    return result


def _private_slots(rows, entries, device):
    import torch

    # Never race duplicate writes even when STATE has fewer than 16 entries.
    slots = torch.arange(rows, device=device, dtype=torch.int64)
    return torch.where(slots < entries, slots, -1)


def _slot_metadata_layouts():
    # CP tiled slices independently offset the position/request vectors and
    # the table view. Both pointers affect Triton's alignment specialization.
    return ((0, 0), (0, 1), (1, 0), (1, 1))


def _warm_swa_metadata(attn, layout, max_batch_size, device):
    import torch

    from rtp_llm.models_py.modules.dsv41.dsv4_kernel_jit_warmup import (
        _swa_slot_batch_block_warmup_sizes,
    )
    from rtp_llm.models_py.modules.dsv41.fp8 import _swa_ops_triton as ops

    _warm_host_swa_metadata(layout, device)

    rows = 16
    cu = torch.arange(0, rows + 1, rows, dtype=torch.int32, device=device)
    prefix = torch.full((1,), 1, dtype=torch.int32, device=device)
    lengths = torch.full((1,), rows + 1, dtype=torch.int32, device=device)
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    positions = torch.arange(1, rows + 1, dtype=torch.int64, device=device)
    ops.compute_window_topk_and_length_varlen(
        attn.window_size, cu, positions, prefix, requests
    )
    ops.compute_prefill_gather_lens(lengths, cu, 1, 0, attn.window_size)
    packed_origin = torch.zeros(1, dtype=torch.int64, device=device)
    empty_topk = torch.zeros((rows, 0), dtype=torch.int32, device=device)
    # Packed pointers select new JIT variants even though request lengths
    # remain runtime values. Warm them before the first continuation request.
    for prefix_dtype, request_dtype in product((torch.int32, torch.int64), repeat=2):
        typed_prefix = prefix.to(prefix_dtype)
        typed_requests = requests.to(request_dtype)
        ops.compute_swa_slot_in_flat(
            positions,
            typed_requests,
            typed_prefix,
            M=rows + 1,
            window_size=attn.window_size,
            row_offsets=packed_origin,
        )
        ops.combine_topk_swa_indices_cp(
            empty_topk,
            positions,
            1,
            attn.window_size,
            1,
            0,
            rows + 1,
            0,
            typed_requests,
            typed_prefix,
            row_offsets=packed_origin,
        )
    ops.combine_topk_swa_indices(
        empty_topk,
        cu,
        lengths,
        lengths,
        attn.window_size,
        1,
        0,
        rows + 1,
        0,
        row_offsets=packed_origin,
    )
    for table_offset in (0, 1):
        table = torch.ones(2 + table_offset, dtype=torch.int32, device=device)[
            table_offset:
        ].view(1, 2)
        ops.compute_swa_slot_mapping(
            table,
            cu,
            lengths,
            rows,
            pool_entries_per_block=layout.entries,
            tokens_per_block_for_block_table=layout.tokens_per_block,
            ring_entries=layout.entries,
        )
        ops.compute_swa_slot_mapping_from_positions(
            table,
            requests,
            positions.to(torch.int32),
            lengths,
            rows,
            layout.entries,
            layout.tokens_per_block,
            layout.entries,
        )
    # Reuse V4's bucket planner with the engine's configured concurrency bound.
    # Exact request counts are runtime; only BLOCK_B requires multiple kernels.
    for batch in _swa_slot_batch_block_warmup_sizes(max_batch_size):
        full_cu = torch.arange(0, 2 * batch + 1, 2, dtype=torch.int32, device=device)
        packed_offsets = torch.arange(0, 3 * batch, 3, dtype=torch.int64, device=device)
        for dtype in (torch.int32, torch.int64):
            prefixes = torch.ones(batch, dtype=dtype, device=device)
            for row_offsets in (None, packed_offsets):
                ops.compute_swa_slot_in_flat_from_cu(
                    full_cu,
                    prefixes,
                    num_tokens=2 * batch,
                    M=attn.window_size + 2,
                    window_size=attn.window_size,
                    base_offset=0,
                    row_offsets=row_offsets,
                )


def _warm_host_swa_metadata(layout, device):
    """Warm packed target and rank-ordered draft planners on private pages."""
    from types import SimpleNamespace

    import torch

    from ._v41_swa_metadata import try_host_slot_metadata

    host_table = torch.tensor([[1, 2], [2, 1], [1, 2]], dtype=torch.int32)
    table = host_table.to(device)
    for prefix_dtype, length_dtype in product((torch.int32, torch.int64), repeat=2):
        cp = SimpleNamespace(
            cp_size=4,
            kv_cache_sharded=True,
            prefix_lengths_host=(0, 1, 3),
            input_lengths_global_host=(0, 1, 17),
            prefix_lengths=torch.tensor((0, 1, 3), dtype=prefix_dtype, device=device),
            input_lengths_global=torch.tensor(
                (0, 1, 17), dtype=length_dtype, device=device
            ),
        )
        for offset_dtype in (torch.int32, torch.int64):
            cp.cu_seqlens_global = torch.tensor(
                (0, 0, 1, 18), dtype=offset_dtype, device=device
            )
            for read in (False, True):
                _require_launch(
                    try_host_slot_metadata(
                        table,
                        host_table,
                        cp,
                        entries=layout.entries,
                        span=layout.tokens_per_block,
                        num_blocks=3,
                        read=read,
                    ),
                    "host SWA slot metadata",
                )
        for request_dtype, position_dtype in product(
            (torch.int32, torch.int64), repeat=2
        ):
            _require_launch(
                try_host_slot_metadata(
                    table,
                    host_table,
                    cp,
                    entries=layout.entries,
                    span=layout.tokens_per_block,
                    num_blocks=3,
                    request_ids=torch.tensor(
                        (-1, 2, 1, 2), dtype=request_dtype, device=device
                    ),
                    positions=torch.tensor(
                        (-1, 5, 1, 3), dtype=position_dtype, device=device
                    ),
                ),
                "host SWA draft slot metadata",
            )


def _warm_swa_byte_slices(layout, cp_size, cp_rank, device):
    import torch

    from . import _v41_swa_triton as swa
    from ._swa_cp_byte_sliced import CPByteSlicedSlotCompaction

    if cp_size < 1 or layout.entries <= 0 or layout.stride_bytes < layout.entries * 528:
        return
    rows, pages = 16, 2
    local_bytes = layout.stride_bytes // cp_size
    raw = torch.zeros((pages, local_bytes), dtype=torch.uint8, device=device)
    gathered = torch.zeros(
        (cp_size * pages, local_bytes), dtype=torch.uint8, device=device
    )
    keys = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    out = torch.empty((1, rows + 1, 512), dtype=torch.bfloat16, device=device)
    for slot_offset, page_offset in _slot_metadata_layouts():
        slots = torch.arange(rows + slot_offset, dtype=torch.int64, device=device)[
            slot_offset:
        ]
        blocks = torch.tensor(
            [0] * page_offset + list(range(pages)), dtype=torch.int64, device=device
        )[page_offset:]
        compaction = CPByteSlicedSlotCompaction(blocks, slots)
        swa.quantize_and_insert_k_cache_cp_byte_sliced(
            keys, raw, slots, layout.entries, cp_rank, cp_size, compaction
        )
        for dtype in (torch.int32, torch.int64):
            for offset in (0, 1):
                fresh_slots = torch.arange(rows + offset, dtype=dtype, device=device)[
                    offset:
                ]
                swa.quantize_and_insert_k_cache_cp_byte_sliced(
                    keys,
                    raw,
                    slots,
                    layout.entries,
                    cp_rank,
                    cp_size,
                    compaction,
                    fresh_out=out,
                    fresh_slots=fresh_slots,
                )
        if page_offset == 0:
            for lengths in (
                None,
                torch.full((1,), rows, dtype=torch.int32, device=device),
            ):
                swa._gather_swa_rank_major(
                    out,
                    gathered,
                    slots[None],
                    lengths,
                    1,
                    pages,
                    local_bytes,
                    layout.entries,
                )
                swa._gather_swa_rank_major(
                    out.view(-1, 512),
                    gathered,
                    slots[None],
                    lengths,
                    1,
                    pages,
                    local_bytes,
                    layout.entries,
                    out_row_offsets=torch.zeros(1, dtype=torch.int64, device=device),
                )


def _warm_joint_pool(main_layout, index_layout, cp_size, cp_rank, device):
    import torch

    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_joint_pool as joint

    def describe(layout, dtype):
        return joint.PoolLayout(
            tokens_per_block=layout.tokens_per_block,
            entries_per_block=layout.entries,
            owner_tokens_per_block=layout.owner_tokens_per_block,
            table_dtype=dtype,
            ratio=layout.ratio,
        )

    if not joint.is_supported_layout(
        describe(main_layout, torch.int32),
        describe(index_layout, torch.int32),
        cp_size=cp_size,
    ):
        return
    for main_dtype in (torch.int32, torch.int64):
        for index_dtype in (torch.int32, torch.int64):
            _require_launch(
                joint.warmup(
                    describe(main_layout, main_dtype),
                    describe(index_layout, index_dtype),
                    cp_size=cp_size,
                    cp_rank=cp_rank,
                    device=device,
                ),
                "joint pool readback",
            )


def _warm_chunk_metadata(meta, ratio, window, device):
    import torch

    physical_offsets = torch.arange(3, dtype=torch.int64, device=device)
    # CP lengths and prefixes may have different integer dtypes. Independently
    # cover their pointer alignment and request offsets, not just equal pairs.
    for prefix_dtype, length_dtype in product((torch.int32, torch.int64), repeat=2):
        for prefix_offset, length_offset, request_offset in product((0, 1), repeat=3):
            prefixes = torch.zeros(
                3 + prefix_offset, dtype=prefix_dtype, device=device
            )[prefix_offset:]
            lengths = torch.ones(3 + length_offset, dtype=length_dtype, device=device)[
                length_offset:
            ]
            requests = torch.zeros(
                3 + request_offset, dtype=torch.int64, device=device
            )[request_offset:]
            for replay, compact_replay, offsets in product(
                (False, True), (False, True), (None, physical_offsets)
            ):
                _require_launch(
                    meta.try_chunk_metadata(
                        prefixes,
                        lengths,
                        requests,
                        ratio,
                        window,
                        replay,
                        replay_tokens=window if compact_replay else 0,
                        physical_offsets=offsets,
                    ),
                    "chunk metadata",
                )


def _warm_pool(attn, layout, cp_size, cp_rank, max_batch_size, device):
    import torch

    from rtp_llm.models_py.modules.dsv41.attn_type import (
        CSA_KV,
        CSA_STATE,
        HCA_KV,
        INDEXER_KV,
        INDEXER_KV_2,
        SWA_KV,
    )
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_fp4_triton as fp4
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_global as producer
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_metadata as meta
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_swa_triton as swa

    rows = 16
    starts = torch.zeros((1,), dtype=torch.int64, device=device)
    slots = _private_slots(rows, layout.entries, device)
    if layout.region != SWA_KV:
        _warm_chunk_metadata(meta, layout.ratio, attn.window_size, device)
        for offset, table_offset in _slot_metadata_layouts():
            metadata_positions = _indexer_warmup_vector(
                rows, torch.int64, device, 1, offset
            )
            metadata_requests = _indexer_warmup_vector(
                rows, torch.int64, device, 1, offset, fill=0
            )
            table = torch.ones(2 + table_offset, dtype=torch.int32, device=device)[
                table_offset:
            ].view(1, 2)
            for ends in (None, torch.full_like(starts, rows + offset)):
                mapping = meta.try_slot_mapping(
                    metadata_positions,
                    metadata_requests,
                    table,
                    layout.entries,
                    layout.tokens_per_block,
                    layout.ratio,
                    cp_size,
                    cp_rank,
                    owner_tokens_per_block=layout.owner_tokens_per_block,
                    state=layout.region == CSA_STATE,
                    seq_ends=ends,
                )
                _require_launch(
                    mapping,
                    f"slot mapping {layout}",
                    enabled=layout.region == CSA_STATE
                    or layout.owner_tokens_per_block % layout.tokens_per_block == 0,
                )
    if layout.region == SWA_KV:
        _warm_swa_metadata(attn, layout, max_batch_size, device)
        pool = _private_pool(layout, swa.ENTRY_BYTES, device)
        kv = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
        out = torch.empty((1, rows + 1, 512), dtype=torch.bfloat16, device=device)
        for dtype in (torch.int32, torch.int64):
            typed_slots = slots.to(dtype)
            swa.quantize_and_insert_swa_k_cache(kv, pool, typed_slots)
            swa.dequantize_swa_k_cache(pool, typed_slots)
            for lengths in (
                None,
                torch.full((1,), rows, dtype=torch.int32, device=device),
            ):
                swa.dequantize_and_gather_k_cache_slots(
                    out, pool, typed_slots[None], lengths, 1
                )
                swa.dequantize_and_gather_k_cache_slots(
                    out.view(-1, 512),
                    pool,
                    typed_slots[None],
                    lengths,
                    1,
                    out_row_offsets=torch.zeros(1, dtype=torch.int64, device=device),
                )
        _warm_swa_byte_slices(layout, cp_size, cp_rank, device)
        return
    if layout.region in (INDEXER_KV, INDEXER_KV_2):
        if getattr(attn, "_indexer_mode", "fp4") == "fp8_dg":
            from ._indexer_quant_triton import quantize_indexer_k
            from ._v41_sm90_fp8_indexer_cache import (
                dg_block_table, dg_pages, initialize_zero_page,
            )
            from ._v41_sm90_fp8_prefill import (
                gather_fp8_indexer, gather_raw_fp8_indexer,
                unpack_raw_fp8_indexer,
            )

            pool = torch.zeros((2, layout.entries, 132), dtype=torch.uint8, device=device)
            pages = dg_pages(pool)
            initialize_zero_page(pages)
            dg_block_table(torch.tensor([[1]], dtype=torch.int32, device=device), pool)
            projected = torch.zeros((rows, 128), dtype=torch.bfloat16, device=device)
            for offset, slot_offset in ((0, 0), (0, 1), (1, 0), (1, 1)):
                index_positions = _indexer_warmup_vector(
                    rows, torch.int64, device, 1, offset
                )
                index_slots = _private_slots(rows + slot_offset, pages.shape[1], device)[
                    slot_offset:
                ]
                stored = producer.store_index(
                    projected,
                    attn.index_k_norm,
                    attn.eps,
                    index_positions,
                    attn.freqs_cis,
                    pages,
                    index_slots,
                    layout.ratio,
                )
                _require_launch(stored, "index store fp8", enabled=producer._enabled(projected))
            quantize_indexer_k(projected, slots, pages)
            gather_fp8_indexer(pages, slots)
            unpack_raw_fp8_indexer(gather_raw_fp8_indexer(pages, slots))
            return
        pool = _private_pool(layout, 68, device)
        projected = torch.zeros((rows, 128), dtype=torch.bfloat16, device=device)
        for offset, slot_offset in ((0, 0), (0, 1), (1, 0), (1, 1)):
            index_positions = _indexer_warmup_vector(
                rows, torch.int64, device, 1, offset
            )
            index_slots = _private_slots(rows + slot_offset, layout.entries, device)[
                slot_offset:
            ]
            stored = producer.store_index(
                projected,
                attn.index_k_norm,
                attn.eps,
                index_positions,
                attn.freqs_cis,
                pool,
                index_slots,
                layout.ratio,
            )
            _require_launch(stored, "index store", enabled=producer._enabled(projected))
        fp4.quantize_indexer_k_fp4(projected, slots, pool)
        fp4.gather_indexer_k_fp4(pool, slots)
        fp4.dequantize_indexer_k_fp4(pool, slots)
        return
    if layout.region == CSA_STATE:
        pool = torch.zeros(
            (2 * layout.entries, 1024), dtype=torch.float32, device=device
        )
        table = torch.ones((1, 2), dtype=torch.int32, device=device)
        for dtype in (torch.int32, torch.int64):
            prefixes = torch.ones(1, dtype=dtype, device=device)
            meta.read_predecessor_states(
                prefixes,
                table,
                pool,
                layout.entries,
                layout.tokens_per_block,
                cp_size,
                cp_rank,
            )
        for stride, slot_offset in ((512, 0), (512, 1), (1024, 0), (1024, 1)):
            values = torch.zeros((rows, stride), dtype=torch.float32, device=device)
            state_slots = _private_slots(rows + slot_offset, layout.entries, device)[
                slot_offset:
            ]
            stored = producer.store_states(
                values[:, :512], values[:, -512:], state_slots, pool
            )
            _require_launch(stored, "state store", enabled=producer._enabled(values))
        return
    if layout.region in (CSA_KV, HCA_KV):
        from ._v41_prefill_pools import _group_row_metadata

        if layout.ratio == 2:
            _warm_raw_producer_metadata(layout.ratio, cp_size, device)
        pool_ends = torch.tensor(
            [0, 2 * layout.ratio, 3 * layout.ratio], dtype=torch.int64, device=device
        )
        _group_row_metadata(pool_ends, 0, 3, 512, layout.ratio)
        pool = _private_pool(layout, 288, device)
        kv = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
        fp4.quantize_and_insert_k_cache_fp4(kv, pool, slots)
        fp4.dequantize_k_cache_slots_fp4(pool, slots)
        raw = fp4.gather_k_cache_bytes_fp4(pool, slots)
        fp4.dequantize_k_cache_bytes_fp4(raw)
        previous = (
            torch.zeros((1, 1024), dtype=torch.float32, device=device)
            if layout.ratio == 2
            else None
        )
        # REDUCE_WIDTH has only three reachable values: C<8, C<16, C>=16.
        for count in (1, 8, 16):
            for stride in (512, 1024):
                values = torch.zeros(
                    (2 * count, stride), dtype=torch.float32, device=device
                )
                scores = values[:, -512:]
                for offset, slot_offset, boundary_offset in product((0, 1), repeat=3):
                    # Ragged tiles slice a packed completed-pair vector. An odd
                    # preceding count shifts int64 boundaries by eight bytes.
                    indices = _indexer_warmup_vector(
                        count, torch.int64, device, 1, boundary_offset
                    )
                    indices.mul_(2).add_(1 - 2 * boundary_offset)
                    pos = _indexer_warmup_vector(
                        2 * count, torch.int64, device, 1, offset
                    )
                    req = _indexer_warmup_vector(
                        2 * count, torch.int64, device, 1, offset, fill=0
                    )
                    write_slots = _private_slots(
                        count + slot_offset, layout.entries, device
                    )[slot_offset:]
                    for has_carry in (False, True) if layout.ratio == 2 else (False,):
                        carry = (
                            (values[:1, :512].contiguous(), scores[:1].contiguous())
                            if has_carry
                            else None
                        )
                        latent = producer.compress_main(
                            values[:, :512],
                            scores if layout.ratio == 2 else None,
                            attn.global_norm,
                            attn.eps,
                            pos,
                            req,
                            starts,
                            previous,
                            indices,
                            attn.freqs_cis,
                            pool,
                            write_slots,
                            layout.ratio,
                            carry,
                        )
                        _require_launch(
                            latent,
                            "main compression",
                            enabled=producer._enabled(values),
                        )


def _warm_raw_producer_metadata(ratio, cp_size, device):
    from types import SimpleNamespace

    import torch

    from ._v41_producer_metadata import prepare_raw

    # Slot kernels are separately warmed with the actual allocated pool schema.
    def slots(region, positions, requests, **kwargs):
        return torch.empty_like(positions)

    for lengths_host, prefixes_host in (
        ((3, 4), (0, 1)),
        ((4, 4), (0, 1)),
        ((1, 1), (0, 0)),
    ):
        cp = SimpleNamespace(
            cp_size=cp_size,
            input_lengths_global_host=lengths_host,
            prefix_lengths_host=prefixes_host,
        )
        values = (
            [p for s, n in zip(prefixes_host, lengths_host) for p in range(s, s + n)],
            [r for r, n in enumerate(lengths_host) for _ in range(n)],
            prefixes_host,
            lengths_host,
        )
        # The raw path passes fresh contiguous position/ID and .long() vectors.
        vectors = [
            torch.tensor(host, dtype=torch.int64, device=device) for host in values
        ]
        _require_launch(
            prepare_raw(cp, *vectors, ratio, slots, (1, 2, 3)),
            "raw producer metadata",
        )


def _warm_fused_producer_metadata(layouts, cp_size, cp_rank, device):
    from types import SimpleNamespace

    import torch

    from . import _v41_producer_metadata as producer

    ratio = layouts[0].ratio
    if len(layouts) != (3 if ratio == 2 else 2):
        return

    def unexpected_fallback(*args, **kwargs):
        raise RuntimeError("fused producer warmup used legacy slot callbacks")

    for table_dtype in (torch.int32, torch.int64):
        for length_dtype in (torch.int32, torch.int64):
            for lengths_host, prefixes_host in (
                ((3, 4), (0, 1)),
                ((4, 4), (0, 1)),
                ((1, 1), (0, 0)),
            ):
                cp = SimpleNamespace(
                    cp_size=cp_size,
                    input_lengths_global_host=lengths_host,
                    prefix_lengths_host=prefixes_host,
                )
                positions = torch.tensor(
                    [
                        p
                        for s, n in zip(prefixes_host, lengths_host)
                        for p in range(s, s + n)
                    ],
                    dtype=torch.int64,
                    device=device,
                )
                requests = torch.tensor(
                    [r for r, n in enumerate(lengths_host) for _ in range(n)],
                    dtype=torch.int64,
                    device=device,
                )
                starts = torch.tensor(prefixes_host, dtype=length_dtype, device=device)
                lengths = torch.tensor(lengths_host, dtype=length_dtype, device=device)
                descriptors = tuple(
                    producer.SlotLayout(
                        torch.ones((2, 2), dtype=table_dtype, device=device),
                        layout.entries,
                        layout.tokens_per_block,
                        # Producer ownership follows the global KV region for
                        # every plane; state retains its own physical page size.
                        layouts[0].owner_tokens_per_block,
                        cp_size,
                        cp_rank,
                    )
                    for layout in layouts
                )
                result = _require_launch(
                    producer.prepare_raw(
                        cp,
                        positions,
                        requests,
                        starts,
                        lengths,
                        ratio,
                        unexpected_fallback,
                        (1, 2, 3),
                        slot_layouts=descriptors,
                    ),
                    "fused producer metadata",
                )
                if result.key_counts is None:
                    raise RuntimeError("fused producer warmup did not publish counts")
        # The streamed source path uses a separate kernel specialized by the
        # power-of-two request count. Scheduler updates can raise B after
        # initialization, so compile every production B<=1024 bucket.
        scratch = torch.empty(
            (8, producer._RAW_TILE_ROWS), dtype=torch.int64, device=device
        )
        for batch in (1, 129, 257, 513):
            starts = torch.full(
                (batch,),
                cp_rank * layouts[0].owner_tokens_per_block,
                dtype=torch.int64,
                device=device,
            )
            lengths = torch.full((batch,), 2, dtype=torch.int32, device=device)
            tile_layouts = tuple(
                producer.SlotLayout(
                    torch.ones((batch, 2), dtype=table_dtype, device=device),
                    layout.entries,
                    layout.tokens_per_block,
                    layouts[0].owner_tokens_per_block,
                    cp_size,
                    cp_rank,
                )
                for layout in layouts
            )
            _require_launch(
                producer.prepare_fused_tile(
                    starts,
                    lengths,
                    ratio,
                    tile_layouts,
                    (0, 2, 1 if ratio == 2 else 2),
                    scratch,
                ),
                "streamed producer metadata",
            )


def _indexer_warmup_layouts():
    # Bounds returned by unbind([2,M])/[3,M] have aligned, half-word and odd
    # row offsets. These three M values cover all pointer-alignment classes
    # without specializing logical M/N or allocating real request-sized data.
    return tuple(
        (rows, stride, offset)
        for rows in (4, 2, 1)
        for stride in (1, 2)
        for offset in (0, 1)
    )


def _indexer_warmup_vector(rows, dtype, device, stride, offset, *, fill=None):
    import torch

    # Preserve the backing offset even for dtype changes: .to(dtype) on an
    # existing strided vector would allocate an aligned contiguous tensor and
    # silently miss the intended specialization. Production request slices may
    # start at a non-16B-aligned int64 position or int32 cached bound.
    size = offset + (rows - 1) * stride + 1
    storage = (
        torch.arange(size, dtype=dtype, device=device)
        if fill is None
        else torch.full((size,), fill, dtype=dtype, device=device)
    )
    return storage[offset::stride]


def _warm_indexer(attn, max_seq_len, device):
    for rows, stride, offset in _indexer_warmup_layouts():
        _warm_indexer_layout(
            attn,
            max_seq_len,
            device,
            rows=rows,
            vector_stride=stride,
            vector_offset=offset,
        )


def _warm_fp8_indexer_layout(attn, device, max_seq_len, *, include_prefill: bool = True):
    """Compile SM90 FP8 prefill/decode and bounded TopK before graph capture."""
    import torch

    from ._indexer_quant_triton import quantize_indexer_k
    from ._v41_decode_topk import (
        mask_candidates, select_candidates, select_tokens,
    )
    from ._v41_sm90_fp8_indexer_cache import (
        dg_block_table, dg_pages, initialize_zero_page,
    )
    from ._v41_sm90_fp8_indexer_score import score_paged_fp8_indexer
    from ._v41_sm90_fp8_prefill import (
        quantize_contiguous_fp8_indexer, score_fp8_prefill_chunk, score_fp8_prefill_sparse,
    )
    from ._indexer_q_quant_triton import indexer_q_rope_fp8_quant_fold_indexed

    prefill_width = 1024
    capacity = max_seq_len // int(attn.compress_ratio)
    entries = 128 if int(attn.compress_ratio) == 1 else 64
    resident_blocks = 1 + prefill_width // entries
    keys = torch.zeros((prefill_width, 128), dtype=torch.bfloat16, device=device)
    pool = torch.zeros((resident_blocks, entries, 132), dtype=torch.uint8, device=device)
    pages = dg_pages(pool)
    slots = torch.arange(
        entries, prefill_width + entries, dtype=torch.int64, device=device
    )
    quantize_indexer_k(keys, slots, pages)
    initialize_zero_page(pages)
    table = dg_block_table(
        (
            torch.arange(
                (capacity + entries - 1) // entries,
                dtype=torch.int32, device=device,
            ) % (prefill_width // entries) + 1
        ).view(1, -1),
        pool,
    )
    if include_prefill:
        contiguous = quantize_contiguous_fp8_indexer(keys)
        from . import _v41_sparse_prefill_indexer as sparse_prefill_indexer
        from ._v41_prefill_topk import try_select_tokens as prefill_try_select_tokens

        q_sp = torch.zeros((2, 32, 128), dtype=torch.float8_e4m3fn, device=device)
        w_sp = torch.ones((2, 32), dtype=torch.float32, device=device)
        vis_sp = torch.full((2,), prefill_width, dtype=torch.int32, device=device)
        req_sp = torch.zeros((2,), dtype=torch.int32, device=device)
        rkc_sp = torch.tensor([prefill_width], dtype=torch.int32, device=device)
        for k_c in sorted({64, int(getattr(attn, "v41_config", {}).get("candidate_topk_blocks", 512) or 512), 2048}):
            cand_sp = torch.zeros((2, k_c), dtype=torch.int32, device=device)
            kc_width = max(prefill_width, k_c * 8)
            rkc_c = torch.tensor([kc_width], dtype=torch.int32, device=device)
            sparse_prefill_indexer.prepare_plan(cand_sp, vis_sp, kc_width, 8, sm90=True)
            sparse_prefill_indexer.prepare_plan(
                cand_sp, vis_sp, kc_width, 8,
                request_ids=req_sp, request_key_counts=rkc_c,
                request_start=0, request_stop=1, positions_ratio=1, sm90=True,
            )
        cand_sp64 = torch.arange(64, dtype=torch.int32, device=device)[None].expand(2, -1).contiguous()
        plan_sp = sparse_prefill_indexer.prepare_plan(
            cand_sp64, vis_sp, prefill_width, 8, sm90=True
        )
        if plan_sp is not None:
            logits_sp = score_fp8_prefill_sparse(q_sp, w_sp, contiguous.quant, contiguous.scale, plan_sp)
            sel_buf = torch.empty((2, 512), dtype=torch.int32, device=device)
            sel_sp = prefill_try_select_tokens(
                logits_sp, plan_sp.end, 512, bounds=(plan_sp.row_ks, plan_sp.end), out=sel_buf, filter_finite=False
            )
            if sel_sp is not None:
                sparse_prefill_indexer.remap(sel_sp, plan_sp, logits=logits_sp)
    for query_len in (1, 2, 3, 5):
        q = torch.zeros((1, query_len, 32, 128), dtype=torch.bfloat16, device=device)
        weights = torch.ones((1, query_len, 32), dtype=torch.float32, device=device)
        positions = torch.arange(query_len, dtype=torch.int64, device=device)
        lengths = torch.full((1, query_len), prefill_width, dtype=torch.int32, device=device)
        q_fp8, folded = indexer_q_rope_fp8_quant_fold_indexed(
            q, weights, attn.freqs_cis, positions, attn.rope_head_dim
        )
        if include_prefill:
            score_fp8_prefill_chunk(
                q_fp8.view(query_len, 32, 128), folded.view(query_len, 32),
                contiguous, lengths.view(-1),
            )
        paged = score_paged_fp8_indexer(
            q, weights, attn.freqs_cis, positions, pages, table, lengths,
            max_ctx_len=capacity, rope_head_dim=attn.rope_head_dim,
        )
        select_tokens(paged.logits, paged.lengths, 512)
    # Warm compact candidate_blocks reindex (next_n=1, next_n=2) and packed request_ids.
    warmup_topks = sorted({512, int(getattr(attn, "index_topk", 512) or 512)})
    max_topk = warmup_topks[-1]
    k_cand = max(8, (max_topk + 63) // 64)
    compact_pages_total = max(20, 2 * k_cand + 4)
    compact_ctx = compact_pages_total * 64
    compact_table = torch.ones((1, compact_pages_total), dtype=torch.int32, device=device)
    for query_len in (1, 2):
        q = torch.zeros((1, query_len, 32, 128), dtype=torch.bfloat16, device=device)
        weights = torch.ones((1, query_len, 32), dtype=torch.float32, device=device)
        positions = torch.arange(query_len, dtype=torch.int64, device=device)
        lengths = torch.full((1, query_len), compact_ctx, dtype=torch.int32, device=device)
        cand = torch.arange(k_cand, dtype=torch.int32, device=device)[None].expand(query_len, -1).contiguous()
        paged_c = score_paged_fp8_indexer(
            q, weights, attn.freqs_cis, positions, pages, compact_table, lengths,
            max_ctx_len=compact_ctx, rope_head_dim=attn.rope_head_dim,
            candidate_blocks=cand, candidate_size=8, min_compact_ctx=max_topk,
        )
        for k in warmup_topks:
            sel_c = select_tokens(paged_c.logits, paged_c.lengths, k)
            paged_c.compact_selected(sel_c)
    q_pack = torch.zeros((1, 4, 32, 128), dtype=torch.bfloat16, device=device)
    w_pack = torch.ones((1, 4, 32), dtype=torch.float32, device=device)
    pos_pack = torch.arange(4, dtype=torch.int64, device=device)
    len_pack = torch.full((1, 4), compact_ctx, dtype=torch.int32, device=device)
    req_ids = torch.zeros(4, dtype=torch.int32, device=device)
    cand_pack = torch.arange(k_cand, dtype=torch.int32, device=device)[None].expand(4, -1).contiguous()
    paged_p = score_paged_fp8_indexer(
        q_pack, w_pack, attn.freqs_cis, pos_pack, pages, compact_table, len_pack,
        max_ctx_len=compact_ctx, rope_head_dim=attn.rope_head_dim,
        request_ids=req_ids,
    )
    for k in warmup_topks:
        paged_p.compact_selected(select_tokens(paged_p.logits, paged_p.lengths, k))
    paged_pc = score_paged_fp8_indexer(
        q_pack, w_pack, attn.freqs_cis, pos_pack, pages, compact_table, len_pack,
        max_ctx_len=compact_ctx, rope_head_dim=attn.rope_head_dim,
        request_ids=req_ids, candidate_blocks=cand_pack, candidate_size=8, min_compact_ctx=max_topk,
    )
    for k in warmup_topks:
        paged_pc.compact_selected(select_tokens(paged_pc.logits, paged_pc.lengths, k))
    candidate_config = getattr(attn, "v41_config", {})
    candidate_size = int(candidate_config.get("candidate_block_size", 8)) or 8
    candidate_count = int(candidate_config.get("candidate_topk_blocks", 512)) or 512
    candidate_width = capacity
    candidate_logits = torch.zeros(
        (1, candidate_width), dtype=torch.float32, device=device
    )
    candidate_lengths = torch.full(
        (1,), min(capacity, candidate_size * candidate_count),
        dtype=torch.int32, device=device,
    )
    _, flags = select_candidates(
        candidate_logits, candidate_lengths, candidate_size, candidate_count,
        bounded_flags=True,
    )
    mask_candidates(
        candidate_logits, flags, candidate_size,
        lengths=candidate_lengths, flag_lengths=candidate_lengths,
    )
    if include_prefill:
        from rtp_llm.models_py.modules.dsv41.fp8 import (
            _v41_prefill_candidates as prefill_candidates,
        )
        from ._v41_grouped_prefill_score import _grouped_score_bounds_kernel

        p_width = min(max(candidate_size * candidate_count + candidate_size, 64), max_seq_len)
        p_logits = torch.zeros((2, p_width), dtype=torch.float32, device=device)
        for vis_dtype in (torch.int32, torch.int64):
            p_vis = torch.full((2,), p_width, dtype=vis_dtype, device=device)
            p_sel = prefill_candidates.select_candidates(
                p_logits, p_vis, candidate_size, candidate_count, build_bitmap=False
            )
            if prefill_candidates.bitmap_is_bounded(2, p_width, candidate_size):
                p_dense = prefill_candidates.select_candidates(
                    p_logits, p_vis, candidate_size, candidate_count, build_bitmap=True
                )
                if p_dense is not None:
                    prefill_candidates.mask_candidates(p_logits, p_dense[1], candidate_size)
            if p_sel is not None and prefill_candidates.bitmap_is_bounded(2, p_width, candidate_size):
                p_flags = prefill_candidates.build_flags(p_sel[0], p_width, candidate_size)
                if p_flags is not None:
                    prefill_candidates.mask_candidates(p_logits, p_flags, candidate_size)
        g_pos = torch.full((4,), 1023, dtype=torch.int64, device=device)
        g_req = torch.full((4,), 1, dtype=torch.int64, device=device)
        g_cnt = torch.full((2,), 1024, dtype=torch.int32, device=device)
        g_bnd = torch.empty((4, 4), dtype=torch.int32, device=device)
        _grouped_score_bounds_kernel[(1,)](
            g_pos, g_req, g_cnt, g_bnd, 4, 2, 1, 2, 1024, 1024, attn.compress_ratio, num_warps=4,
        )


def _native_topk_warmup_shapes(max_seq_len):
    """Minimal witnesses for the K512 dispatcher in kernels/topk_v3.cu.

    Register1/2/4, direct Cluster8/4, Streaming, and direct Cluster2 are
    separate native functions. Width/row values themselves are runtime data.
    The persistent branch is unreachable for K512: above 128K it requires
    batch > 144, while uniform_plan's largest capacity is 128; at <= 128K
    the capacities are <= 60, below the earlier direct-cluster batch limit.
    Keep the dispatcher contract test in sync when native routing changes.
    """
    witnesses = (
        (1, 512),
        (1, 4097),
        (1, 8193),
        (1, 16385),
        (9, 16385),
        (17, 16385),
        (37, 32769),
    )
    return tuple((rows, width) for rows, width in witnesses if width <= max_seq_len)


def _warm_native_selectors(max_seq_len, device):
    """Load native selector families without repeating Q/score JIT warmup.

    DeepSelect has a second CUDA function above the device's SM count, even
    though it is AOT rather than JIT. TopK-v3 remains reachable for ragged
    widths/layouts and disabled DeepSelect; call its native entry directly so
    the preferred selector cannot hide the fallback during startup.
    Buffers are private and bounded by the dispatch witnesses, not context
    capacity: the largest FP32 TopK score buffer is less than 5 MiB.
    """
    import torch

    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_deepselect as sparse
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_deepselect as dense
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_topk as topk

    if max_seq_len < 512:
        return
    width = 1024 if max_seq_len >= 1024 else 512
    sorted_decode_available = (
        os.environ.get("DSV41_DECODE_DEEPSELECT", "1") == "1"
        and os.environ.get("DSV41_DECODE_DEEPSELECT_SORTED", "1") == "1"
        and getattr(dense.rtp_llm_ops, "deepselect_bf16_dense_sorted", None) is not None
        and dense.is_available(device, torch.bfloat16, enabled=True)
    )
    dense_types = tuple(
        dtype
        for dtype in (torch.float32, torch.bfloat16)
        if dense.is_available(device, dtype)
        or (dtype == torch.bfloat16 and sorted_decode_available)
    )
    sparse_available = sparse.is_available(device)
    if dense_types or sparse_available:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        for rows in (1, sms + 1):
            ends = torch.full((rows,), width, dtype=torch.int32, device=device)
            output = torch.empty((rows, 512), dtype=torch.int32, device=device)
            for dtype in (torch.float32, torch.bfloat16):
                if dtype not in dense_types and not (
                    dtype == torch.bfloat16 and sparse_available
                ):
                    continue
                # Include native score padding without materializing a large
                # request. Width and strides are not native template keys.
                logits = torch.zeros((rows, width + 512), dtype=dtype, device=device)[
                    :, :width
                ]
                if dtype in dense_types:
                    for finite in (False, True):
                        _require_launch(
                            dense.try_select_tokens(
                                logits,
                                ends,
                                out=output,
                                filter_finite=finite,
                                enabled=True,
                            ),
                            "native dense DeepSelect",
                        )
                    if dtype == torch.bfloat16 and sorted_decode_available:
                        _require_launch(
                            dense.try_select_tokens(
                                logits,
                                ends,
                                out=output,
                                filter_finite=False,
                                enabled=True,
                                sorted_index=True,
                            ),
                            "native sorted dense DeepSelect",
                        )
                if dtype == torch.bfloat16 and sparse_available:
                    _require_launch(
                        sparse.try_select_sparse_tokens(logits, ends, output),
                        "native sparse DeepSelect",
                    )
                del logits

    if not topk._TOPK_V3_OK:
        return
    ops = topk.rtp_llm_ops
    workspace = topk._get_topk_workspace(device)
    finite_select = getattr(ops, "dsv41_topk_v3_finite", None)
    selectors = (ops.topk_v3,)
    if finite_select is not None:
        selectors += (finite_select,)
    dtypes = (
        (torch.float32, torch.bfloat16) if topk.supports_bf16() else (torch.float32,)
    )
    for rows, width in _native_topk_warmup_shapes(max_seq_len):
        ends = torch.full((rows,), width, dtype=torch.int32, device=device)
        output = torch.empty((rows, 512), dtype=torch.int32, device=device)
        stride = (width + 3) // 4 * 4
        for dtype in dtypes:
            # Native dispatch tests both base pointer and row-stride alignment.
            # Offset one element selects its scalar-load specialization; this
            # is also the branch used by a ragged contiguous odd-width matrix.
            for offset in (0, 1):
                storage = torch.zeros(
                    rows * stride + offset, dtype=dtype, device=device
                )
                logits = storage[offset:].view(rows, stride)[:, :width]
                for select in selectors:
                    select(logits, ends, output, workspace, 512, width)
                del logits, storage

    # The finite BF16 SM103 streaming masks dispatch on reference geometry.
    # Use one short row to load the CUDA functions without large score buffers.
    reference_select = getattr(ops, "dsv41_topk_v3_with_reference", None)
    if (
        reference_select is not None
        and torch.bfloat16 in dtypes
        and max_seq_len > 32768
        and torch.device(device).type == "cuda"
        and torch.cuda.get_device_capability(device) == (10, 3)
    ):
        width = 513
        ends = torch.full((1,), width, dtype=torch.int32, device=device)
        output = torch.empty((1, 512), dtype=torch.int32, device=device)
        stride = (width + 3) // 4 * 4
        storage = torch.zeros(stride + 1, dtype=torch.bfloat16, device=device)
        for reference_width in (32769, 163841, 262145):
            if reference_width <= max_seq_len:
                for offset in (0, 1):
                    logits = storage[offset : offset + stride].view(1, stride)[
                        :, :width
                    ]
                    reference_select(
                        logits,
                        ends,
                        output,
                        workspace,
                        512,
                        width,
                        145,
                        reference_width,
                        True,
                    )


def _warm_swa_refresh(device):
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_swa_refresh_triton

    _require_launch(_v41_swa_refresh_triton.warmup(device), "ragged SWA refresh")


def _warm_norm_quant(device):
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_norm_quant

    _require_launch(_v41_norm_quant.warmup(device), "attention RMSNorm quantization")


def _warm_candidate_topk(device):
    import torch

    from . import _v41_candidate_topk_v3

    if not any(
        _v41_candidate_topk_v3.is_available(phase, device)
        for phase in ("prefill", "decode")
    ):
        return
    scores = torch.zeros((1, 4096), dtype=torch.float32, device=device)
    block_lengths = torch.full((1,), 4096, dtype=torch.int32, device=device)
    _v41_candidate_topk_v3.select(scores, block_lengths)


def _warm_grouped_bounds(attn, device):
    import itertools

    import torch

    from ._v41_grouped_prefill_score import _all_grouped_score_bounds_kernel

    descriptors = torch.tensor(
        [(i + 1, 0, 2, 2 * i, 2, 320, 64, i) for i in range(4)],
        dtype=torch.int64,
        device=device,
    )
    output = torch.empty(32, dtype=torch.int32, device=device)
    # Query positions/IDs are long; batched selection publishes int32 counts.
    for po, ro, co in itertools.product((0, 1), repeat=3):
        positions = torch.ones(8 + po, dtype=torch.int64, device=device)[po:]
        requests = torch.zeros(8 + ro, dtype=torch.int64, device=device)[ro:]
        counts = torch.full((2 + co,), 64, dtype=torch.int32, device=device)[co:]
        _all_grouped_score_bounds_kernel[(4,)](
            positions,
            requests,
            counts,
            descriptors,
            output,
            2,
            4,
            attn.compress_ratio,
            num_warps=4,
        )


def _warm_indexer_layout(
    attn, max_seq_len, device, *, rows, vector_stride, vector_offset
):
    import torch

    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_deepselect as deepselect
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_indexer_q_triton as qfusion
    from rtp_llm.models_py.modules.dsv41.fp8 import (
        _v41_prefill_candidates as candidates,
    )
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_indexer as indexer
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_metadata as meta
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_topk as topk
    from rtp_llm.models_py.modules.dsv41.fp8 import (
        _v41_sparse_prefill_indexer as sparse,
    )

    if not indexer.is_supported(device, attn.index_n_heads, attn.index_head_dim):
        logging.info(
            "[DSV41 Attention] indexer unsupported on %s / H=%s D=%s",
            device,
            attn.index_n_heads,
            attn.index_head_dim,
        )
        return
    width = 1024
    heads = int(attn.index_n_heads)
    q = torch.zeros((rows, 1, heads, 128), dtype=torch.bfloat16, device=device)
    positions = _indexer_warmup_vector(
        rows, torch.int64, device, vector_stride, vector_offset
    )
    raw_weights = torch.ones((rows, 1, heads), dtype=torch.bfloat16, device=device)
    prepared = qfusion.try_fused_indexer_q(q, raw_weights, attn.freqs_cis, positions)
    _require_launch(
        prepared,
        "fused indexer Q",
        enabled=qfusion.is_supported(q, raw_weights, attn.freqs_cis, positions),
    )
    if prepared is None:
        q_fp4, q_sf = indexer.quantize_indexer_q(q.squeeze(1))
        weights = raw_weights.squeeze(1).float()
    else:
        q_fp4, q_sf, weights = (x.squeeze(1) for x in prepared)
    # Sparse candidate consumers use a distinct BF16 output-pointer JIT
    # specialization; compiling the dense FP32 variant does not warm it.
    prepared_sparse = qfusion.try_fused_indexer_q(
        q,
        raw_weights,
        attn.freqs_cis,
        positions,
        weights_out_dtype=torch.bfloat16,
    )
    _require_launch(
        prepared_sparse,
        "fused indexer Q BF16 weights",
        enabled=qfusion.is_supported(
            q,
            raw_weights,
            attn.freqs_cis,
            positions,
            weights_out_dtype=torch.bfloat16,
        ),
    )
    # Prefill initializes token/candidate selection outputs in the Q launch.
    # Widths are model configuration, independent of request lengths. Warm the
    # token-only and candidate-publishing signatures before profiling/capture.
    selection = torch.empty((rows, attn.index_topk), dtype=torch.int32, device=device)
    count = int(attn.v41_config.get("candidate_topk_blocks", 0))
    outputs = [None]
    if count > 0:
        outputs.append(torch.empty((rows, count), dtype=torch.int32, device=device))
    for candidates_out in outputs:
        initialized = qfusion.try_fused_indexer_q(
            q,
            raw_weights,
            attn.freqs_cis,
            positions,
            weights_out_dtype=torch.bfloat16,
            selection_out=selection,
            candidates_out=candidates_out,
        )
        _require_launch(
            initialized,
            "fused indexer Q selection initialization",
            enabled=qfusion.is_supported(
                q,
                raw_weights,
                attn.freqs_cis,
                positions,
                weights_out_dtype=torch.bfloat16,
            ),
        )
    sparse_weights = (
        prepared_sparse[2].squeeze(1)
        if prepared_sparse is not None
        else weights.to(torch.bfloat16)
    )
    # Also compile the explicit quantizer used for unsupported fused-Q layouts.
    indexer.quantize_indexer_q(q.squeeze(1))
    keys = indexer.PrefillIndexerKeys(
        torch.zeros((width, 64), dtype=torch.int8, device=device),
        torch.full((width,), 0x7F7F7F7F, dtype=torch.int32, device=device),
    )
    bounds = meta.try_score_bounds(positions, width, attn.compress_ratio)
    _require_launch(bounds, "score bounds")
    visible = _indexer_warmup_vector(
        rows, torch.int32, device, vector_stride, vector_offset, fill=width
    )
    # Preserve the public FP32 compatibility path and prime direct BF16
    # consumers with the native padded score strides, including finite cleanup.
    score_modes = (False, True) if topk.supports_bf16() else (False,)
    for return_bf16 in score_modes:
        logits = indexer.score_indexer_chunk(
            q_fp4,
            q_sf,
            keys.quant,
            keys.scale,
            sparse_weights,
            visible,
            bounds=bounds,
            return_bf16=return_bf16,
        )
        if heads == 32 and torch.cuda.get_device_capability(device)[0] == 10:
            from ._indexer_score import (
                balanced_mqa_schedule_builder,
                fp8_fp4_mqa_indexer_score,
            )
            from ._v41_grouped_prefill_score import (
                _grouped_score_bounds_kernel,
                _mask_tail_kernel,
            )

            grouped_positions = _indexer_warmup_vector(
                rows, torch.int64, device, 1, vector_offset, fill=width - 1
            )
            grouped_requests = _indexer_warmup_vector(
                rows, torch.int64, device, 1, vector_offset, fill=1
            )
            grouped_counts = torch.full((2,), width, dtype=torch.int32, device=device)
            grouped_bounds = torch.empty((4, rows), dtype=torch.int32, device=device)
            _grouped_score_bounds_kernel[(1,)](
                grouped_positions,
                grouped_requests,
                grouped_counts,
                grouped_bounds,
                rows,
                2,
                1,
                2,
                width,
                width,
                attn.compress_ratio,
                num_warps=4,
            )

            grouped_logits = fp8_fp4_mqa_indexer_score(
                q_fp4,
                q_sf,
                keys.quant,
                keys.scale,
                sparse_weights,
                *bounds,
                clean_logits=False,
                max_seqlen_k=width,
                return_bf16=return_bf16,
            )
            _mask_tail_kernel[(rows,)](
                grouped_logits, bounds[1], width, grouped_logits.stride(0), 256
            )
            del grouped_logits
            if (
                return_bf16
                and torch.cuda.get_device_capability(device) == (10, 3)
                and os.environ.get("DSV41_PREFILL_INDEXER_BALANCED_SCORE", "1") == "1"
                and balanced_mqa_schedule_builder()
            ):
                fp8_fp4_mqa_indexer_score(
                    q_fp4,
                    q_sf,
                    keys.quant,
                    keys.scale,
                    sparse_weights,
                    torch.zeros_like(visible),
                    visible,
                    clean_logits=False,
                    max_seqlen_k=width,
                    return_bf16=True,
                    balance_kv_tiles=True,
                )
        if attn.index_topk == 512:
            for dtype in (torch.int32, torch.int64):
                typed_visible = _indexer_warmup_vector(
                    rows, dtype, device, vector_stride, vector_offset, fill=width
                )
                for cached in (bounds, None):
                    selected = topk.try_select_tokens(
                        logits, typed_visible, bounds=cached
                    )
                    _require_launch(
                        selected,
                        "dense token TopK",
                        enabled=topk.is_supported(logits, typed_visible),
                    )
                    if cached is not None and selected is not None:
                        # Candidate publication defers finite filtering to its
                        # epilogue. Exercise the same adapter with a caller-owned
                        # output; shapes/strides remain runtime kernel parameters.
                        raw_output = torch.empty_like(selected)
                        raw_selected = topk.try_select_tokens(
                            logits,
                            typed_visible,
                            bounds=cached,
                            out=raw_output,
                            filter_finite=False,
                        )
                        _require_launch(raw_selected, "deferred-filter token TopK")
                        topk.finish_tokens(logits, cached[1], raw_selected)
    config = attn.v41_config
    count = int(config.get("candidate_topk_blocks", 0))
    block = int(config.get("candidate_block_size", 0))
    if attn.compress_ratio != 1 or block <= 0 or count <= 0:
        return
    # Candidate pooling is independent of query row count. Cover the finite
    # bitmap buckets once per visible pointer/stride layout, not for every M.
    widths = _candidate_widths(max_seq_len, block, count) if rows == 4 else ()
    if rows == 4 and max_seq_len > 0:
        # Also cover the indices-only path where every candidate block fits.
        widths = tuple(sorted({*widths, min(max_seq_len, block * count)}))
    for width in widths:
        # BF16 input pointers require their own pool/mask JIT variants; the
        # smaller pooled scores deliberately retain the FP32 TopK policy.
        for score_dtype in (torch.float32, torch.bfloat16):
            # Two rows bound each 512K-score startup buffer to at most 4 MiB.
            logits = torch.zeros((2, width + 256), dtype=score_dtype, device=device)[
                :, :width
            ]
            for dtype in (torch.int32, torch.int64):
                visible = _indexer_warmup_vector(
                    2, dtype, device, vector_stride, vector_offset, fill=width
                )
                selected = candidates.select_candidates(
                    logits, visible, block, count, build_bitmap=False
                )
                _require_launch(
                    selected,
                    "candidate selection",
                    enabled=candidates.is_supported(logits, visible, block, count),
                )
                if score_dtype == torch.bfloat16:
                    # Single-request publication masks raw logits without the
                    # grouped token-filter epilogue: a separate constexpr path.
                    for build_bitmap in (False, True):
                        masked = candidates.select_candidates(
                            logits,
                            visible,
                            block,
                            count,
                            build_bitmap=build_bitmap,
                            mask_tail=True,
                        )
                        _require_launch(
                            masked,
                            "masked candidate publication",
                            enabled=not build_bitmap
                            or candidates.bitmap_is_bounded(2, width, block),
                        )
                if (
                    dtype == torch.int32
                    and vector_stride == 1
                    and attn.index_topk == 512
                ):
                    token_indices = torch.zeros(
                        (2, 512), dtype=torch.int32, device=device
                    )
                    for build_bitmap in (False, True):
                        published = candidates.select_candidates(
                            logits,
                            visible,
                            block,
                            count,
                            build_bitmap=build_bitmap,
                            mask_tail=True,
                            token_indices=token_indices,
                            token_ends=visible,
                        )
                        _require_launch(
                            published,
                            "candidate publication and token filtering",
                            enabled=not build_bitmap
                            or candidates.bitmap_is_bounded(2, width, block),
                        )
                if selected is not None:
                    ids = selected[0]
                    dense = candidates.select_candidates(logits, visible, block, count)
                    _require_launch(
                        dense,
                        "candidate bitmap",
                        enabled=candidates.bitmap_is_bounded(2, width, block),
                    )
                    if dense is not None:
                        _require_launch(
                            candidates.mask_candidates(logits, dense[1], block),
                            "candidate mask",
                        )
                    flags = candidates.build_flags(ids, width, block)
                    _require_launch(
                        flags,
                        "candidate bitmap rebuild",
                        enabled=candidates.bitmap_is_bounded(2, width, block),
                    )
                    if flags is not None:
                        _require_launch(
                            candidates.mask_candidates(logits, flags, block),
                            "rebuilt candidate mask",
                        )
    if (
        max_seq_len <= count * block
        or heads != 32
        or attn.index_topk != 512
        or not deepselect.is_available(device)
    ):
        return
    width = count * block + block
    ids = torch.arange(count, dtype=torch.int32, device=device)[None].repeat(rows, 1)
    for dtype in (torch.int32, torch.int64):
        visible = _indexer_warmup_vector(
            rows, dtype, device, vector_stride, vector_offset, fill=width
        )
        plan = sparse.prepare_plan(ids, visible, width, block)
        _require_launch(plan, "sparse index plan")
        if plan is not None:
            keys = indexer.PrefillIndexerKeys(
                torch.zeros((width, 64), dtype=torch.int8, device=device),
                torch.full((width,), 0x7F7F7F7F, dtype=torch.int32, device=device),
            )
            logits = sparse.score(q_fp4, q_sf, keys, sparse_weights, plan)
            _require_launch(logits, "sparse score")
            selected = deepselect.try_select_sparse_tokens(logits, plan.end)
            _require_launch(selected, "BF16 DeepSelect")
            _require_launch(
                sparse.remap(selected, plan, logits=logits), "sparse logical remap"
            )
            # The offset variant uses the same bounded sorting tile and DG
            # scorer; M and request-specific K offsets remain runtime values.
            padded_width = (width + 255) // 256 * 256
            joined_keys = indexer.PrefillIndexerKeys(
                torch.zeros(
                    (padded_width + width, 64), dtype=torch.int8, device=device
                ),
                torch.full(
                    (padded_width + width,),
                    0x7F7F7F7F,
                    dtype=torch.int32,
                    device=device,
                ),
            )
            requests = _indexer_warmup_vector(
                rows, torch.int64, device, 1, vector_offset, fill=1
            )
            counts = torch.full((2,), width, dtype=torch.int32, device=device)
            batched_plan = sparse.prepare_plan(
                ids,
                visible,
                padded_width + width,
                block,
                request_ids=requests,
                request_key_counts=counts,
            )
            for ratio in (1, 2):
                _require_launch(
                    sparse.prepare_plan(
                        ids,
                        visible,
                        padded_width + width,
                        block,
                        request_ids=requests,
                        request_key_counts=counts,
                        positions_ratio=ratio,
                    ),
                    "batched sparse position bounds",
                )
            _require_launch(batched_plan, "batched sparse index plan")
            batched_logits = sparse.score(
                q_fp4, q_sf, joined_keys, sparse_weights, batched_plan
            )
            _require_launch(batched_logits, "batched sparse score")
            selected = deepselect.try_select_sparse_tokens(
                batched_logits, batched_plan.end
            )
            _require_launch(selected, "batched sparse selection")
            _require_launch(
                sparse.remap(selected, batched_plan, logits=batched_logits),
                "batched sparse logical remap",
            )


def _warm_index_plan(attn, device):
    import torch

    from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_index_plan import (
        try_build_index_plan,
    )

    # Production selection is contiguous int32. Query positions are long,
    # including views; retain the existing int32 compatibility signature too.
    # [3,M,1].unbind(0) is the actual batched metadata layout: odd M changes
    # the count/start pointer alignment independently of query positions.
    for rows, stride, offset in _indexer_warmup_layouts():
        selected = torch.full(
            (rows, attn.index_topk), -1, dtype=torch.int32, device=device
        )
        for dtype in (torch.int32, torch.int64):
            positions = _indexer_warmup_vector(rows, dtype, device, stride, offset)
            _require_launch(
                try_build_index_plan(selected, positions, 0, 1, 0, attn.window_size),
                "scalar FlashMLA index plan",
            )
            metadata = torch.ones((3, rows, 1), dtype=dtype, device=device)
            _require_launch(
                try_build_index_plan(
                    selected, positions, *metadata.unbind(0), attn.window_size
                ),
                "batched FlashMLA index plan",
            )
            if (
                dtype == torch.int64
                and getattr(attn, "layer_id", None) == 20
                and getattr(attn, "swa_bounded_replay", False)
            ):
                _require_launch(
                    try_build_index_plan(
                        selected,
                        positions,
                        0,
                        1,
                        0,
                        attn.window_size,
                        swa_replay=1,
                    ),
                    "scalar L20 replay index plan",
                )
                _require_launch(
                    try_build_index_plan(
                        selected,
                        positions,
                        *metadata.unbind(0),
                        attn.window_size,
                        swa_replay=(
                            torch.zeros_like(positions),
                            torch.ones(2, dtype=torch.int32, device=device),
                            1,
                        ),
                    ),
                    "batched L20 replay index plan",
                )


def _warm_flash_mla(attn, device):
    import torch

    from rtp_llm.models_py.modules.dsv41.dsv4_kernel_jit_warmup import (
        _warmup_combine_topk_swa_indices_cp,
    )
    from rtp_llm.models_py.modules.dsv41.flash_mla import flash_mla_sparse_fwd

    width = attn.window_size + (attn.index_topk if attn.compress_ratio else 0)
    width = (width + 63) // 64 * 64
    q = torch.zeros(
        (2, attn.n_heads, attn.head_dim), dtype=torch.bfloat16, device=device
    )
    kv = torch.zeros((4, 1, attn.head_dim), dtype=torch.bfloat16, device=device)
    indices = torch.full((2, 1, width), -1, dtype=torch.int32, device=device)
    indices[:, :, :4] = torch.arange(4, dtype=torch.int32, device=device)
    lengths = torch.full((2,), 4, dtype=torch.int32, device=device)
    if attn.compress_ratio:
        _warm_index_plan(attn, device)
    flash_mla_sparse_fwd(
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=attn.softmax_scale,
        attn_sink=attn.attn_sink,
        topk_length=lengths,
    )
    if not attn.compress_ratio:
        _warmup_combine_topk_swa_indices_cp(
            window_size=attn.window_size, compress_ratio=1, topk=0, device=device
        )


def _warm_q_norm_rope(attn, device):
    import torch

    from rtp_llm.models_py.modules.dsv41._v41_fused_qkv import strided_q_rmsnorm
    from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_kv import swa_kv_norm_rope
    from rtp_llm.models_py.modules.dsv41.fp8.attention_v41 import rope_only

    rows = 2
    frequencies = attn.freqs_cis[:rows]
    q = torch.zeros(
        (rows, attn.n_heads, attn.head_dim), dtype=torch.bfloat16, device=device
    )
    rope_only(q, frequencies, attn.rope_head_dim)
    rank = attn.q_lora_rank
    combined = torch.zeros(
        (1, rows, rank + attn.head_dim), dtype=torch.bfloat16, device=device
    )
    strided_q_rmsnorm(combined[..., :rank], attn.q_norm, attn.eps)
    if (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] in (9, 10)
        and rank % 128 == 0
    ):
        from rtp_llm.models_py.modules.dsv41._v41_query_quant import (
            query_norm_quant,
            query_norm_quant_mn_major,
            uses_native_mn_major_scales,
        )

        quantize = (
            query_norm_quant_mn_major
            if uses_native_mn_major_scales(attn)
            else query_norm_quant
        )
        for q_rows in (2, 16):
            q_comb = torch.zeros(
                (1, q_rows, rank + attn.head_dim), dtype=torch.bfloat16, device=device
            )
            quantize(q_comb[..., :rank], attn.q_norm, attn.eps, emit_norm=False)
    swa_kv_norm_rope(
        combined[..., rank:],
        attn.kv_norm,
        frequencies,
        attn.rope_head_dim,
        eps=attn.eps,
    )
    # The unfused projection's contiguous KV is also reachable via the flag.
    swa_kv_norm_rope(
        combined[..., rank:].contiguous(),
        attn.kv_norm,
        frequencies,
        attn.rope_head_dim,
        eps=attn.eps,
    )


def _warm_sm90_v4_pool(layout, cp_size, cp_rank, device):
    """Warm the selected V4 codec without entering SM100-only index kernels.

    Uses private storage only. Decode producer and paged attention variants
    are warmed by the normal decode/CUDA-graph warmup, not sparse prefill.
    """
    import torch

    from rtp_llm.models_py.modules.dsv41.attn_type import SWA_KV

    from . import _v41_sm90_v4_cache as codec
    from ._swa_cp_byte_sliced import CPByteSlicedSlotCompaction

    if layout.entry_width != codec.ENTRY_BYTES:
        return
    pool = _private_pool(layout, codec.ENTRY_BYTES, device)
    rows = min(16, 2 * layout.entries)
    keys = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    slots = _private_slots(rows, layout.entries, device)
    out = torch.empty((1, rows + 1, 512), dtype=torch.bfloat16, device=device)
    for dtype in (torch.int32, torch.int64):
        typed_slots = slots.to(dtype)
        if layout.region == SWA_KV:
            codec.quantize_and_insert_swa_k_cache(keys, pool, typed_slots)
        else:
            codec.quantize_and_insert_k_cache(keys, pool, typed_slots)
        codec.dequantize_swa_k_cache(pool, typed_slots)
        raw = codec.gather_k_cache_bytes(pool, typed_slots)
        codec.dequantize_k_cache_bytes(raw)
        for lengths in (None, torch.full((1,), rows, dtype=torch.int32, device=device)):
            codec.dequantize_and_gather_k_cache_slots(
                out, pool, typed_slots[None], lengths, 1
            )
    if layout.region == SWA_KV and cp_size > 1:
        # Warm only the local writer: startup must not issue a CP collective.
        local = torch.zeros(
            (2, layout.stride_bytes // cp_size), dtype=torch.uint8, device=device
        )
        blocks = torch.arange(2, dtype=torch.int64, device=device)
        compaction = CPByteSlicedSlotCompaction(blocks, slots)
        codec.quantize_and_insert_k_cache_cp_byte_sliced(
            keys, local, slots, layout.entries, cp_rank, cp_size, compaction
        )


def _warm_sm90_main_pool(attn, layout, cp_size, cp_rank, device):
    import torch

    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_global as producer
    from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_metadata as meta
    from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_pools import _group_row_metadata

    rows = 16
    starts = torch.zeros((1,), dtype=torch.int64, device=device)
    _warm_chunk_metadata(meta, layout.ratio, attn.window_size, device)
    for offset, table_offset in _slot_metadata_layouts():
        metadata_positions = _indexer_warmup_vector(rows, torch.int64, device, 1, offset)
        metadata_requests = _indexer_warmup_vector(rows, torch.int64, device, 1, offset, fill=0)
        table = torch.ones(2 + table_offset, dtype=torch.int32, device=device)[table_offset:].view(1, 2)
        for ends in (None, torch.full_like(starts, rows + offset)):
            _require_launch(
                meta.try_slot_mapping(
                    metadata_positions,
                    metadata_requests,
                    table,
                    layout.entries,
                    layout.tokens_per_block,
                    layout.ratio,
                    cp_size,
                    cp_rank,
                    owner_tokens_per_block=layout.owner_tokens_per_block,
                    state=False,
                    seq_ends=ends,
                ),
                f"sm90 slot mapping {layout}",
                enabled=layout.owner_tokens_per_block % layout.tokens_per_block == 0,
            )
    if layout.ratio == 2:
        _warm_raw_producer_metadata(layout.ratio, cp_size, device)
    pool_ends = torch.tensor([0, 2 * layout.ratio, 3 * layout.ratio], dtype=torch.int64, device=device)
    _group_row_metadata(pool_ends, 0, 3, 512, layout.ratio)
    pool = _private_pool(layout, 584, device)
    previous = torch.zeros((1, 1024), dtype=torch.float32, device=device) if layout.ratio == 2 else None
    for count in (1, 8, 16):
        for stride in (512, 1024):
            values = torch.zeros((2 * count, stride), dtype=torch.float32, device=device)
            scores = values[:, -512:]
            for offset, slot_offset, boundary_offset in product((0, 1), repeat=3):
                indices = _indexer_warmup_vector(count, torch.int64, device, 1, boundary_offset)
                indices.mul_(2).add_(1 - 2 * boundary_offset)
                pos = _indexer_warmup_vector(2 * count, torch.int64, device, 1, offset)
                req = _indexer_warmup_vector(2 * count, torch.int64, device, 1, offset, fill=0)
                write_slots = _private_slots(count + slot_offset, layout.entries, device)[slot_offset:]
                for has_carry in (False, True) if layout.ratio == 2 else (False,):
                    carry = (values[:1, :512].contiguous(), scores[:1].contiguous()) if has_carry else None
                    _require_launch(
                        producer.compress_main(
                            values[:, :512],
                            scores if layout.ratio == 2 else None,
                            attn.global_norm,
                            attn.eps,
                            pos,
                            req,
                            starts,
                            previous,
                            indices,
                            attn.freqs_cis,
                            pool,
                            write_slots,
                            layout.ratio,
                            carry,
                        ),
                        "sm90 main compression",
                        enabled=producer._enabled(values),
                    )


def warmup_v41_attention_jit(
    v4,
    *,
    max_seq_len,
    max_m,
    max_batch_size,
    cp_size,
    cp_rank,
    kv_cache_sharded,
    device,
    kv_cache=None,
):
    """Prewarm reachable variants; a later cache-bearing call completes pools."""
    import torch

    from rtp_llm.models_py.modules.dsv41.dsv4_kernel_jit_warmup import (
        _assert_not_capturing,
        _run_deepgemm_warmup_launch_with_retry,
        _run_deepgemm_warmup_launches_serialized,
        _run_triton_warmup_launch_with_retry,
    )
    from rtp_llm.utils.warmup import model_warm_up_enabled

    device = torch.device(device)
    from rtp_llm.device.device_type import is_cuda

    if (
        not is_cuda()
        or not model_warm_up_enabled()
        or device.type != "cuda"
        or max_m <= 0
    ):
        return
    _assert_not_capturing()
    capability = torch.cuda.get_device_capability(device)[0]
    if capability not in (9, 10):
        return
    attentions = _collect_attentions(v4)
    stream = torch.cuda.current_stream(device)
    prefix = (device.index, stream.cuda_stream)

    def run(key, fn, deepgemm=False):
        key = prefix + key
        if key in _WARMED:
            return
        launch = partial(
            _run_triton_warmup_launch_with_retry,
            "DSV41 Attention",
            str(key),
            fn,
            device=device,
        )
        if deepgemm:
            launch = partial(
                _run_deepgemm_warmup_launch_with_retry,
                "DSV41 Attention",
                str(key),
                launch,
                device=device,
            )
            _run_deepgemm_warmup_launches_serialized("DSV41 Attention", launch)
        else:
            launch()
        torch.cuda.synchronize(device)
        _WARMED.add(key)

    with torch.inference_mode(), torch.cuda.device(device):
        if capability == 9:
            run(("swa_refresh",), partial(_warm_swa_refresh, device))
            from rtp_llm.models_py.modules.dsv41.attn_type import (
                CSA_KV,
                CSA_STATE,
                HCA_KV,
                INDEXER_KV,
                INDEXER_KV_2,
                SWA_KV,
            )
            layouts = _collect_pool_layouts(
                attentions, kv_cache, cp_size, kv_cache_sharded
            )
            size = cp_size if kv_cache_sharded else 1
            rank = cp_rank if kv_cache_sharded else 0
            for (layout, attn_key), attn in layouts.items():
                if layout.entry_width == 584:
                    run(
                        ("sm90_v4_pool", layout, attn_key, size, rank),
                        partial(_warm_sm90_v4_pool, layout, size, rank, device),
                    )
                    if layout.region == SWA_KV:
                        run(
                            ("sm90_swa_metadata", layout, attn_key, max_batch_size),
                            partial(_warm_swa_metadata, attn, layout, max_batch_size, device),
                        )
                    else:
                        run(
                            ("sm90_main_pool", layout, attn_key, size, rank),
                            partial(_warm_sm90_main_pool, attn, layout, size, rank, device),
                        )
                elif layout.region == CSA_STATE:
                    run(
                        ("sm90_state_pool", layout, attn_key, size, rank),
                        partial(_warm_pool, attn, layout, size, rank, max_batch_size, device),
                    )
                elif (
                    layout.entry_width == 132
                    and getattr(attn, "_indexer_mode", "fp4") == "fp8_dg"
                ):
                    run(
                        ("sm90_fp8_indexer_pool", layout, attn_key, size, rank),
                        partial(_warm_pool, attn, layout, size, rank, max_batch_size, device),
                    )
            if kv_cache is not None and kv_cache_sharded and cp_size > 1 and max_batch_size >= 1:
                paired = {}
                for layout, attn_key in layouts:
                    paired.setdefault(attn_key, {})[layout.region] = layout
                for regions in paired.values():
                    main_layout = regions.get(CSA_KV, regions.get(HCA_KV))
                    index_layout = regions.get(INDEXER_KV, regions.get(INDEXER_KV_2))
                    if main_layout is None or index_layout is None:
                        continue
                    producer_layouts = (main_layout, index_layout)
                    if main_layout.ratio == 2:
                        state_layout = regions.get(CSA_STATE)
                        producer_layouts += (
                            (state_layout,) if state_layout is not None else ()
                        )
                    if len(producer_layouts) == (3 if main_layout.ratio == 2 else 2):
                        run(
                            ("fused_producer", producer_layouts, cp_size, cp_rank),
                            partial(
                                _warm_fused_producer_metadata,
                                producer_layouts,
                                cp_size,
                                cp_rank,
                                device,
                            ),
                        )
            for key, attn in attentions.items():
                run(("flash_mla", key), partial(_warm_flash_mla, attn, device))
                if getattr(attn, "is_index_source", False) and getattr(attn, "compress_ratio", 0):
                    run(("candidate_topk",), partial(_warm_candidate_topk, device))
                    if getattr(attn, "index_n_heads", 0) == 32:
                        run(
                            ("grouped_bounds", key),
                            partial(_warm_grouped_bounds, attn, device),
                        )
                    if getattr(attn, "_indexer_mode", "fp4") == "fp8_dg":
                        run(
                            ("sm90_fp8_indexer", key, max_seq_len),
                            partial(_warm_fp8_indexer_layout, attn, device, max_seq_len, include_prefill=True),
                            True,
                        )
                run(("q_norm_rope", key), partial(_warm_q_norm_rope, attn, device))
            return
        run(("swa_refresh",), partial(_warm_swa_refresh, device))
        run(("norm_quant",), partial(_warm_norm_quant, device))
        for key, attn in attentions.items():
            run(("flash_mla", key), partial(_warm_flash_mla, attn, device))
            run(("q_norm_rope", key), partial(_warm_q_norm_rope, attn, device))
            if getattr(attn, "is_index_source", False) and attn.compress_ratio:
                run(("candidate_topk",), partial(_warm_candidate_topk, device))
                if attn.index_topk == 512:
                    run(
                        ("native_selectors", max_seq_len),
                        partial(_warm_native_selectors, max_seq_len, device),
                    )
                if attn.index_n_heads == 32:
                    run(
                        ("grouped_bounds", key),
                        partial(_warm_grouped_bounds, attn, device),
                    )
                run(
                    ("indexer", key, max_seq_len),
                    partial(_warm_indexer, attn, max_seq_len, device),
                    True,
                )
        if kv_cache is None:
            logging.info(
                "[DSV41 Attention] pool-layout warmup deferred until KV allocation"
            )
        else:
            layouts = _collect_pool_layouts(
                attentions, kv_cache, cp_size, kv_cache_sharded
            )
            for (layout, attn_key), attn in layouts.items():
                size = cp_size if kv_cache_sharded else 1
                rank = cp_rank if kv_cache_sharded else 0
                run(
                    ("pool", layout, attn_key, size, rank, max_batch_size),
                    partial(
                        _warm_pool, attn, layout, size, rank, max_batch_size, device
                    ),
                )
            if (kv_cache_sharded or cp_size == 1) and max_batch_size >= 1:
                from rtp_llm.models_py.modules.dsv41.attn_type import (
                    CSA_KV,
                    CSA_STATE,
                    HCA_KV,
                    INDEXER_KV,
                    INDEXER_KV_2,
                )

                paired = {}
                for layout, attn_key in layouts:
                    paired.setdefault(attn_key, {})[layout.region] = layout
                for regions in paired.values():
                    main_layout = regions.get(CSA_KV, regions.get(HCA_KV))
                    index_layout = regions.get(INDEXER_KV)
                    if main_layout is None or index_layout is None:
                        continue
                    producer_layouts = (main_layout, index_layout)
                    if main_layout.ratio == 2:
                        state_layout = regions.get(CSA_STATE)
                        producer_layouts += (
                            (state_layout,) if state_layout is not None else ()
                        )
                    if (
                        kv_cache_sharded
                        and cp_size > 1
                        and max_batch_size >= 1
                        and len(producer_layouts)
                        == (3 if main_layout.ratio == 2 else 2)
                    ):
                        run(
                            ("fused_producer", producer_layouts, cp_size, cp_rank),
                            partial(
                                _warm_fused_producer_metadata,
                                producer_layouts,
                                cp_size,
                                cp_rank,
                                device,
                            ),
                        )
                    run(
                        ("joint_pool", main_layout, index_layout, cp_size, cp_rank),
                        partial(
                            _warm_joint_pool,
                            main_layout,
                            index_layout,
                            cp_size,
                            cp_rank,
                            device,
                        ),
                    )
            logging.info(
                "[DSV41 Attention] warmed %d private pool layouts", len(layouts)
            )


def warmup_v41_sm90_decode_attention_jit(v4, *, max_seq_len, device):
    """Prewarm SM90 decode-reachable attention/indexer kernels using private buffers."""
    import torch

    from rtp_llm.device.device_type import is_cuda
    from rtp_llm.models_py.modules.dsv41.dsv4_kernel_jit_warmup import (
        _assert_not_capturing,
        _run_deepgemm_warmup_launch_with_retry,
        _run_deepgemm_warmup_launches_serialized,
        _run_triton_warmup_launch_with_retry,
    )
    from rtp_llm.utils.warmup import model_warm_up_enabled

    device = torch.device(device)
    if (
        not is_cuda()
        or torch.version.hip is not None
        or not model_warm_up_enabled()
        or device.type != "cuda"
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        return
    _assert_not_capturing()
    attentions = _collect_attentions(v4)
    stream = torch.cuda.current_stream(device)
    prefix = (device.index, stream.cuda_stream)

    def run(key, fn, deepgemm=False):
        key = prefix + key
        if key in _WARMED:
            return
        launch = partial(
            _run_triton_warmup_launch_with_retry,
            "DSV41 Decode Attention",
            str(key),
            fn,
            device=device,
        )
        if deepgemm:
            launch = partial(
                _run_deepgemm_warmup_launch_with_retry,
                "DSV41 Decode Attention",
                str(key),
                launch,
                device=device,
            )
            _run_deepgemm_warmup_launches_serialized("DSV41 Decode Attention", launch)
        else:
            launch()
        torch.cuda.synchronize(device)
        _WARMED.add(key)

    with torch.inference_mode(), torch.cuda.device(device):
        for key, attn in attentions.items():
            run(("q_norm_rope", key), partial(_warm_q_norm_rope, attn, device))
            if getattr(attn, "is_index_source", False) and getattr(attn, "compress_ratio", 0):
                run(("candidate_topk",), partial(_warm_candidate_topk, device))
                if getattr(attn, "_indexer_mode", "fp4") == "fp8_dg":
                    run(
                        ("sm90_fp8_indexer_decode", key, max_seq_len),
                        partial(_warm_fp8_indexer_layout, attn, device, max_seq_len, include_prefill=False),
                        True,
                    )


__all__ = ["warmup_v41_attention_jit", "warmup_v41_sm90_decode_attention_jit"]
