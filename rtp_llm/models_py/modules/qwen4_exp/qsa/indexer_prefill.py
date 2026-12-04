"""Transactional QSA prefill writes for the released BF16 layout."""

import itertools

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.qsa.abi import (
    PREFILL_COMPRESS_RATIO,
    PREFILL_HEAD_DIM,
    PREFILL_STATE_RING_ROWS,
)

STATE_RING_ROWS = tl.constexpr(PREFILL_STATE_RING_ROWS)
INDEXER_HEAD_DIM = tl.constexpr(PREFILL_HEAD_DIM)
COMPRESS_RATIO = tl.constexpr(PREFILL_COMPRESS_RATIO)

from rtp_llm.models_py.kernels.cuda.qsa.indexer_prefill import (
    _kv_snapshot,
    _kv_write,
    _kv_write_packed,
    _metadata,
    _prefix_write_tables,
    _restore_slots,
    _state_snapshot,
    _state_write,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import IndexerCacheUndo


def restore_padded_indexer_cache(undo: IndexerCacheUndo) -> None:
    for pool, slots, original in (
        (undo.state_pool, undo.state_slots, undo.original_state),
        (undo.kv_pool, undo.kv_slots, undo.original_kv),
    ):
        if slots.numel():
            _restore_slots[(slots.numel(),)](pool, slots, original, num_warps=4)


def _check_host_mirrors(lengths, cu, tables, device_tables, pool_sizes):
    """Validate C++'s CPU sources of the device metadata without a GPU readback.

    None means that a device-only path must use the GPU preflight below. C++
    constructs each device tensor with tensorHoldHostAndToCuda from this CPU
    tensor in the ordinary eager prefill path.
    """
    batch = len(lengths)
    mirrors = (cu, *tables)
    if not all(
        isinstance(t, torch.Tensor)
        and t.device.type == "cpu"
        and t.dtype == torch.int32
        for t in mirrors
    ):
        return None
    if cu.shape != (batch + 1,) or any(
        host.shape != device.shape for host, device in zip(tables, device_tables)
    ):
        return None
    if cu.tolist() != [0, *itertools.accumulate(lengths)]:
        raise ValueError("QSA prefill has invalid cu_seqlens or physical block ids")
    aliased = False
    for table, pool_size, ratio in zip(tables, pool_sizes, (1, 4)):
        seen = set()
        for row, length in zip(table.tolist(), lengths):
            required = triton.cdiv(length // ratio * ratio, 128)
            for block in row[:required]:
                if block <= 0 or block >= pool_size:
                    raise ValueError(
                        "QSA prefill has invalid cu_seqlens or physical block ids"
                    )
                if block in seen:
                    aliased = True
                seen.add(block)
    return aliased


def write_zero_prefix_prefill(
    raw_keys,
    cu_seqlens,
    lengths,
    rope_cos,
    rope_sin,
    gamma,
    kv_pool,
    kv_table,
    state_pool,
    state_table,
    *,
    page_size,
    norm_eps,
    emit_dense_keys=False,
    collect_stats=True,
    host_cu_seqlens=None,
    host_kv_table=None,
    host_state_table=None,
) -> dict | None:
    """Return None for unsupported geometry or aliased pages, before any write.

    The caller validates zero prefixes and position/RoPE semantics. This writer
    validates the host partition against device cu_seqlens and every required
    physical page. Snapshots of BOTH pools finish before the first mutation.
    """
    batch, maximum = len(lengths), max(lengths, default=0)
    device = raw_keys.device
    if not (
        batch > 0
        and maximum > 0
        and raw_keys.is_cuda
        and torch.version.hip is None
        and page_size == 128
        and raw_keys.dtype == torch.bfloat16
        and raw_keys.shape == (sum(lengths), 128)
        and all(isinstance(n, int) and n > 0 for n in lengths)
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.shape == (batch + 1,)
        and rope_cos.shape == rope_sin.shape == (batch, maximum, 64)
        and rope_cos.dtype == rope_sin.dtype == torch.bfloat16
        and gamma.shape == (128,)
        and gamma.dtype in (torch.bfloat16, torch.float32)
        and kv_pool.dim() == state_pool.dim() == 3
        and kv_pool.shape[1:] == (32, 128)
        and kv_pool.dtype == torch.bfloat16
        and state_pool.shape[1:] == (8, 128)
        and state_pool.dtype == torch.float32
        and kv_table.dim() == state_table.dim() == 2
        and kv_table.shape[0] == state_table.shape[0] == batch
        and kv_table.dtype == state_table.dtype == torch.int32
        and all(
            t.device == device and t.is_contiguous()
            for t in (
                cu_seqlens,
                rope_cos,
                rope_sin,
                gamma,
                kv_pool,
                kv_table,
                state_pool,
                state_table,
            )
        )
    ):
        return None
    pages, groups = triton.cdiv(maximum, page_size), maximum // 4
    if state_table.shape[1] < pages or kv_table.shape[1] < triton.cdiv(
        groups * 4, page_size
    ):
        raise ValueError("QSA prefill block table does not cover required pages")
    if _prefill_tables_aliased(
        lengths,
        cu_seqlens,
        (state_table, kv_table),
        (state_pool.shape[0], kv_pool.shape[0]),
        host_cu_seqlens,
        (host_state_table, host_kv_table),
    ):
        return None
    return _write_prefill_window(
        raw_keys,
        cu_seqlens,
        lengths,
        rope_cos,
        rope_sin,
        gamma,
        kv_pool,
        kv_table,
        state_pool,
        state_table,
        page_size=page_size,
        norm_eps=norm_eps,
        emit_dense_keys=emit_dense_keys,
        collect_stats=collect_stats,
    )


def _prefill_tables_aliased(
    lengths,
    cu,
    tables,
    pool_sizes,
    host_cu=None,
    host_tables=(None, None),
):
    host_alias = _check_host_mirrors(lengths, host_cu, host_tables, tables, pool_sizes)
    if host_alias is not None:
        return host_alias

    # Device-only tables use one readback for the whole write plan.
    batch = len(lengths)
    expected = [0, *itertools.accumulate(lengths)]
    counts = (
        [triton.cdiv(n, 128) for n in lengths],
        [triton.cdiv(n // 4 * 4, 128) for n in lengths],
    )
    metadata = torch.tensor(
        [*expected, *counts[0], *counts[1]],
        dtype=torch.int32,
        device="cpu",
        pin_memory=True,
    ).to(device=cu.device, non_blocking=True)
    invalid = torch.any(cu != metadata[: batch + 1])
    aliases = torch.zeros((), dtype=torch.bool, device=cu.device)
    sentinel = torch.iinfo(torch.int32).max
    for index, (table, size) in enumerate(zip(tables, pool_sizes)):
        offset = batch + 1 + index * batch
        required = (
            torch.arange(table.shape[1], device=cu.device)[None, :]
            < metadata[offset : offset + batch, None]
        )
        invalid = invalid | torch.any(required & ((table <= 0) | (table >= size)))
        ids = torch.where(required, table, sentinel).flatten().sort().values
        aliases = aliases | torch.any((ids[1:] == ids[:-1]) & (ids[1:] != sentinel))
    verdict = int((invalid.to(torch.int32) + 2 * aliases.to(torch.int32)).item())
    if verdict & 1:
        raise ValueError("QSA prefill has invalid cu_seqlens or physical block ids")
    return bool(verdict & 2)


def prepare_prefix_write_tables(
    cu, lengths, prefixes, kv_table, state_table, pool_sizes
):
    """Resolve each aligned suffix's destination pages once per forward."""
    pages = triton.cdiv(max(lengths), 128)
    batch = len(lengths)
    if (
        cu.is_cuda
        and torch.version.hip is None
        and 0 < batch * pages <= 512
        and kv_table.dtype == state_table.dtype == torch.int32
    ):
        # A single block can compare all writable page IDs, including aliases
        # between requests. Physical IDs in the reused prefix are irrelevant.
        expected = torch.tensor(
            [0, *itertools.accumulate(lengths)],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        ).to(cu.device, non_blocking=True)
        kv = kv_table.new_empty((batch, pages))
        state = state_table.new_empty((batch, pages))
        flags = cu.new_empty((), dtype=torch.int32)
        state_size, kv_size = pool_sizes
        _prefix_write_tables[(1,)](
            cu,
            expected,
            prefixes,
            kv_table,
            state_table,
            kv,
            state,
            flags,
            batch,
            pages,
            cu.stride(0),
            prefixes.stride(0),
            kv_table.shape[1],
            *kv_table.stride(),
            state_table.shape[1],
            *state_table.stride(),
            kv_size,
            state_size,
            triton.next_power_of_2(batch + 1),
            max(2, triton.next_power_of_2(batch * pages)),
            num_warps=4,
        )
        verdict = int(flags.item())
        if verdict & 1:
            raise ValueError("QSA prefill has invalid cu_seqlens or physical block ids")
        return None if verdict & 2 else (kv, state)
    columns = (prefixes[:, None] // 128) + torch.arange(pages, device=cu.device)

    def suffix(table):
        in_bounds = columns < table.shape[1]
        selected = table.gather(1, columns.clamp_max(table.shape[1] - 1))
        return selected.masked_fill(~in_bounds, 0).contiguous()

    kv, state = suffix(kv_table), suffix(state_table)
    if _prefill_tables_aliased(lengths, cu, (state, kv), pool_sizes):
        return None
    return kv, state


def write_prefix_prefill(
    raw_keys,
    cu,
    lengths,
    cos,
    sin,
    gamma,
    kv_pool,
    state_pool,
    tables,
    *,
    norm_eps,
):
    """Write the packed suffix with the same kernels as zero-prefix prefill."""
    kv_table, state_table = tables
    return _write_prefill_window(
        raw_keys,
        cu.contiguous(),
        lengths,
        cos.contiguous(),
        sin.contiguous(),
        gamma,
        kv_pool,
        kv_table,
        state_pool,
        state_table,
        page_size=128,
        norm_eps=norm_eps,
        packed_rope=True,
    )["undo"]


def _write_prefill_window(
    raw_keys,
    cu_seqlens,
    lengths,
    rope_cos,
    rope_sin,
    gamma,
    kv_pool,
    kv_table,
    state_pool,
    state_table,
    *,
    page_size,
    norm_eps,
    emit_dense_keys=False,
    packed_rope=False,
    collect_stats=False,
):
    batch, maximum = len(lengths), max(lengths)
    pages, groups = triton.cdiv(maximum, page_size), maximum // 4
    device = raw_keys.device
    # Cold prefill uses its original contiguous projection and reduction layout.
    # Its cached BF16 keys can change if the compiler reassociates this reduction.
    if not packed_rope or raw_keys.stride(1) != 1:
        raw_keys = raw_keys.contiguous()
    dense_keys = (
        torch.empty((batch, groups, 128), device=device, dtype=torch.bfloat16)
        if emit_dense_keys
        else kv_pool
    )
    state_slots = torch.empty(batch * pages * 8, dtype=torch.int64, device=device)
    kv_slots = torch.empty(batch * groups, dtype=torch.int64, device=device)
    original_state = torch.empty(
        (state_slots.numel(), 128), dtype=torch.float32, device=device
    )
    original_kv = torch.empty(
        (kv_slots.numel(), 128), dtype=torch.bfloat16, device=device
    )
    undo = IndexerCacheUndo(
        state_pool,
        state_slots,
        original_state,
        kv_pool,
        kv_slots,
        original_kv,
        padded_slots=True,
    )
    _state_snapshot[(batch, pages)](
        cu_seqlens,
        state_table,
        state_pool,
        state_slots,
        original_state,
        WIDTH=state_table.shape[1],
        PAGES=pages,
        PAGE=page_size,
        num_warps=4,
    )
    if groups:
        _kv_snapshot[(groups, batch)](
            cu_seqlens,
            kv_table,
            kv_pool,
            kv_slots,
            original_kv,
            WIDTH=kv_table.shape[1],
            GROUPS=groups,
            PAGE=page_size,
            num_warps=4,
        )
    if collect_stats:
        token_state_slots = torch.empty(
            raw_keys.shape[0], dtype=torch.int64, device=device
        )
        token_kv_slots = torch.empty_like(token_state_slots)
        completed = torch.empty(raw_keys.shape[0], dtype=torch.bool, device=device)
    # All allocations and snapshot launches precede any mutation.
    try:
        _state_write[(batch, pages)](
            raw_keys,
            cu_seqlens,
            state_slots,
            state_pool,
            raw_row_stride=raw_keys.stride(0),
            PAGES=pages,
            PAGE=page_size,
            num_warps=4,
        )
        if groups and packed_rope:
            _kv_write_packed[(groups, batch)](
                raw_keys,
                cu_seqlens,
                rope_cos,
                rope_sin,
                gamma,
                kv_slots,
                kv_pool,
                GROUPS=groups,
                raw_row_stride=raw_keys.stride(0),
                EPS=norm_eps,
                num_warps=4,
                enable_fp_fusion=False,
            )
        elif groups:
            _kv_write[(groups, batch)](
                raw_keys,
                cu_seqlens,
                rope_cos,
                rope_sin,
                gamma,
                kv_slots,
                kv_pool,
                dense_keys,
                GROUPS=groups,
                MAX_LENGTH=maximum,
                EPS=norm_eps,
                EMIT_DENSE=emit_dense_keys,
                num_warps=4,
                enable_fp_fusion=False,
            )
        if collect_stats:
            _metadata[(batch, triton.cdiv(maximum, 128))](
                cu_seqlens,
                state_table,
                kv_table,
                token_state_slots,
                token_kv_slots,
                completed,
                STATE_WIDTH=state_table.shape[1],
                KV_WIDTH=kv_table.shape[1],
                PAGE=page_size,
                num_warps=4,
            )
    except BaseException:
        restore_padded_indexer_cache(undo)
        torch.cuda.current_stream(device).synchronize()
        raise
    result = {"undo": undo}
    if emit_dense_keys:
        result["block_keys"] = dense_keys
    if collect_stats:
        result.update(
            state_slots=token_state_slots,
            kv_slots=token_kv_slots,
            completed=completed,
            num_state_writes=sum(lengths),
            num_kv_writes=sum(n // 4 for n in lengths),
        )
    return result
