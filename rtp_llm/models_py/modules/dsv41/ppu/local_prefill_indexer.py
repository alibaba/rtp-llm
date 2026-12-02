"""Request-relative FP4 scoring over bounded groups of local Prefill requests."""

from dataclasses import dataclass
from functools import lru_cache
from inspect import signature

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_candidates as candidate_pool
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_sparse_prefill_indexer as sparse
from rtp_llm.models_py.modules.dsv41.fp8._indexer_score import fp8_fp4_mqa_indexer_score
from rtp_llm.models_py.modules.dsv41.fp8._v41_grouped_prefill_score import _mask_tail_kernel
from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_indexer import PrefillIndexerKeys
from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_metadata import _upload
from rtp_llm.models_py.modules.dsv41.ppu import local_prefill_hierarchical_topk as hierarchical
from rtp_llm.models_py.modules.dsv41.ppu import prefill_token_topk as token_topk
from rtp_llm.models_py.modules.dsv41.ppu._quant import is_ppu
from rtp_llm.models_py.modules.dsv41.ppu.native_cache_adapter import SharedNativeCache
from rtp_llm.models_py.modules.dsv41.ppu.optimization_config import (
    L20_SAIL_ALIGNMENT,
    L20_SAIL_REFINEMENTS,
    env_value,
)
from rtp_llm.models_py.modules.dsv41.ppu.prefill import _quantized_indexer_query
from rtp_llm.models_py.modules.dsv41.ppu.topk import deepselect_ops, select_tokens


# Bound the live BF16 logits slab and the concatenated FP4 keys separately.
_SCORE_BYTES = 1 << 30
# A wide call can use a larger slab without growing with the whole group.
_WIDE_SCORE_BYTES = 4 * _SCORE_BYTES
_MAX_BANK_ROWS = 1 << 20
_KEY_ALIGNMENT = 256
_L20_TILED_POOL_ENV = "RTP_V41_PPU_PREFILL_L20_TILED_POOL"
_L20_CANDIDATE_IDS_ONLY_ENV = "RTP_V41_PPU_PREFILL_L20_CANDIDATE_IDS_ONLY"
_L20_INDEXER_ONLY_ENV = "RTP_V41_PPU_PREFILL_L20_INDEXER_ONLY"
_L20_REUSE_INDEXER_KEYS_ENV = "RTP_V41_PPU_PREFILL_L20_REUSE_INDEXER_KEYS"
_DEEPSELECT_NAN_RETRY_ENV = "RTP_V41_PPU_PREFILL_DEEPSELECT_NAN_RETRY"
_DEEPSELECT_PERSISTENT_ENV = "RTP_V41_PPU_PREFILL_DEEPSELECT_PERSISTENT"
_TILED_INDEXER_Q_ENV = "RTP_V41_PPU_PREFILL_TILED_INDEXER_Q"
_WIDE_DENSE_INDEXER_ENV = "RTP_V41_PPU_PREFILL_WIDE_DENSE_INDEXER"
_SINGLE_DENSE_SELECT_ENV = "RTP_V41_PPU_PREFILL_SINGLE_DENSE_SELECT"
_DEEPSELECT_UNMASKED_TAIL_ENV = "RTP_V41_PPU_PREFILL_DEEPSELECT_UNMASKED_TAIL"
_PACKED_DENSE_K_ENV = "RTP_V41_PPU_PREFILL_PACKED_DENSE_K"
_DEEPSELECT_NAN_SENTINEL = 0x3F3F3F3F


def _align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


@dataclass(frozen=True)
class ScoreGroup:
    first_request: int
    rows: slice
    counts: tuple
    offsets: tuple
    bank_rows: int
    width: int
    tile_rows: int

    def tiles(self, *, start=None, tile_rows=None):
        first = self.rows.start if start is None else start
        step = self.tile_rows if tile_rows is None else tile_rows
        for left in range(first, self.rows.stop, step):
            yield slice(left, min(left + step, self.rows.stop))


def score_groups(request_slices, counts, rows, heads, *, sparse_width=0, score_bytes=_SCORE_BYTES):
    """Partition by packed K capacity and padded score bytes, in request order."""
    if (not request_slices or len(request_slices) != len(counts)
            or heads not in (32, 64) or any(not 0 < n <= _MAX_BANK_ROWS for n in counts)):
        return None
    cursor = 0
    for span in request_slices:
        if span.step not in (None, 1) or span.start != cursor or not cursor < span.stop <= rows:
            return None
        cursor = span.stop
    if cursor != rows:
        return None

    groups = []
    first = 0
    alignment = 128 // heads
    while first < len(counts):
        last, bank_rows, offsets = first, 0, []
        while last < len(counts) and bank_rows + _align(counts[last], _KEY_ALIGNMENT) <= _MAX_BANK_ROWS:
            offsets.append(bank_rows)
            bank_rows += _align(counts[last], _KEY_ALIGNMENT)
            last += 1
        group_counts = tuple(counts[first:last])
        width = sparse_width or max(group_counts)
        tile_rows = score_bytes // (2 * _align(width, 512)) // alignment * alignment
        if tile_rows == 0:
            return None
        if sparse_width:
            tile_rows = min(tile_rows, sparse.MAX_CHUNK_ROWS)
        groups.append(ScoreGroup(
            first, slice(request_slices[first].start, request_slices[last - 1].stop),
            group_counts, tuple(offsets), offsets[-1] + group_counts[-1],
            width, tile_rows,
        ))
        first = last
    return tuple(groups)


def prepare(cache, positions, request_slices, counts, heads, *, sparse_width=0):
    """Use the caller's creation-proved local row ranges on the eager PPU path."""
    if (type(cache) is not SharedNativeCache or not cache._is_prefill or cache.sharded
            or request_slices is None or torch.is_grad_enabled()
            or not positions.is_cuda or not is_ppu()
            or torch.cuda.is_current_stream_capturing()):
        return None
    return score_groups(request_slices, counts, positions.numel(), heads, sparse_width=sparse_width)


def _pack_keys(cache, source, group):
    banks = [
        cache.read_indexer_fp4(source, rid, global_entries=count)
        for rid, count in enumerate(group.counts, group.first_request)
    ]
    return _join_key_banks(banks, group)


def _join_key_banks(banks, group):
    if len(banks) == 1:
        return PrefillIndexerKeys(*banks[0])
    payload, scales = [], []
    for (keys, sf), start, count, stop in zip(
        banks, group.offsets, group.counts, (*group.offsets[1:], group.bank_rows),
    ):
        padding = stop - start - count
        payload.append(F.pad(keys, (0, 0, 0, padding)) if padding else keys)
        scales.append(F.pad(sf, (0, padding)) if padding else sf)
    return PrefillIndexerKeys(torch.cat(payload), torch.cat(scales))


@triton.jit(do_not_specialize=["stride", "count", "rows", "offset"])
def _copy_dense_key_bank(src, kv, sf, stride, count, rows, offset, TILE: tl.constexpr):
    block = tl.program_id(0)
    i = block * TILE + tl.arange(0, TILE)
    row, word = i // 16, i % 16
    payload = tl.load(src + row * stride + word, row < count, other=0)
    tl.store(kv + offset * 16 + i, payload, row < rows)
    scale_row = block * (TILE // 16) + tl.arange(0, TILE // 16)
    scale = tl.load(src + scale_row * stride + 16, scale_row < count, other=0)
    tl.store(sf + offset + scale_row, scale, scale_row < rows)


def _try_pack_dense_keys(cache, source, group, device):
    """Join checked packed readbacks directly into the scorer's FP4 banks."""
    packed = []
    for request, count in enumerate(group.counts, group.first_request):
        _, rows = cache.read_source(source, request, global_entries=count)
        if (type(rows) is not torch.Tensor or rows.layout != torch.strided
                or rows.device != device or rows.dtype != torch.uint8
                or rows.shape != (count, 68) or rows.stride(1) != 1
                or not 68 <= rows.stride(0) <= 80 or rows.stride(0) % 4
                or rows.storage_offset() % 4 or rows.is_neg()):
            return None
        packed.append(rows.view(torch.int32))

    keys = torch.empty((group.bank_rows, 64), device=device, dtype=torch.int8)
    scales = torch.empty(group.bank_rows, device=device, dtype=torch.int32)
    words = keys.view(torch.int32)
    for rows, count, start, stop in zip(
        packed, group.counts, group.offsets, (*group.offsets[1:], group.bank_rows),
    ):
        extent = stop - start
        _copy_dense_key_bank[(triton.cdiv(extent * 16, 1024),)](
            rows, words, scales, rows.stride(0), count, extent, start, 1024, num_warps=4,
        )
    return PrefillIndexerKeys(keys, scales)


@triton.jit(
    do_not_specialize=["pool_stride", "table_row_stride", "table_column_stride", "first_request"]
)
def _gather_indexer_pages(
    pool, table, plan, keys, scales, pool_stride, table_row_stride,
    table_column_stride, first_request, BLOCK_ROWS: tl.constexpr, UNIFORM_COUNT: tl.constexpr = 0,
):
    request = tl.program_id(1)
    first = tl.program_id(0) * BLOCK_ROWS
    if UNIFORM_COUNT:
        count = UNIFORM_COUNT
        extent = UNIFORM_COUNT
        start = request * UNIFORM_COUNT
    else:
        count = tl.load(plan + request * 3)
        start = tl.load(plan + request * 3 + 1)
        extent = tl.load(plan + request * 3 + 2)
    if first < extent:
        row = first + tl.arange(0, BLOCK_ROWS)
        page = tl.load(
            table + (first_request + request) * table_row_stride + (first // 256) * table_column_stride,
            first < count, other=0,
        ).to(tl.int64)
        base = pool + page * pool_stride
        entry = row % 256
        word = tl.arange(0, 16)
        payload = tl.load(
            base + entry[:, None] * 16 + word[None, :], row[:, None] < count, other=0,
        )
        scale = tl.load(base + 256 * 16 + entry, row < count, other=0)
        tl.store(
            keys + (start + row[:, None]) * 16 + word[None, :],
            payload, row[:, None] < extent,
        )
        tl.store(scales + start + row, scale, row < extent)


def _gather_l20_indexer_keys(pool, group, *, uniform_count=0):
    """Read native planar pages directly into the request-relative score bank."""
    device = pool.tensor.device
    if uniform_count:
        max_extent = uniform_count
        plan = None
    else:
        requests = list(zip(group.counts, group.offsets, (
            stop - start for start, stop in zip(group.offsets, (*group.offsets[1:], group.bank_rows))
        )))
        max_extent = max(row[2] for row in requests)
        plan = _upload(requests, device, torch.int32)
    keys = torch.empty((group.bank_rows, 64), device=device, dtype=torch.int8)
    scales = torch.empty(group.bank_rows, device=device, dtype=torch.int32)
    block_rows = 64
    _gather_indexer_pages[(triton.cdiv(max_extent, block_rows), len(group.counts))](
        pool.tensor.view(torch.int32), pool.table, plan, keys.view(torch.int32), scales,
        pool.tensor.stride(0) // 4, *pool.table.stride(), group.first_request, block_rows,
        UNIFORM_COUNT=uniform_count, num_warps=4,
    )
    return PrefillIndexerKeys(keys, scales)


def _try_gather_l20_indexer_keys(cache, source, group):
    key = (source, "indexer_kv")
    pool = cache.pools[key]
    tensor = pool.tensor
    if (not cache._local_source_native_read_enabled
            or cache._local_source_native_read_nonce is not cache._local_source_native_read_birth_nonce
            or not cache._local_source_native_read_business()
            or not cache._local_source_native_read_device(pool)
            or cache.geometry.ratio(source) != 1 or pool.span != 256 or pool.entries != 256
            or tensor.dtype != torch.uint8 or tensor.ndim != 2 or not tensor.is_contiguous()
            or tensor.shape[1] < 256 * 68 or tensor.stride(0) % 4 or tensor.data_ptr() % 4
            or max(group.counts) > 131072):
        return None
    mirror = cache._verified_local_source_native_table(key, pool)
    if mirror is None or group.first_request + len(group.counts) > mirror.shape[0]:
        return None
    if (env_value(L20_SAIL_REFINEMENTS) == "1" and _uniform_l20_bank(group)):
        pages = group.width // 256
        if pages > mirror.shape[1]:
            return None
        first, stop = group.first_request, group.first_request + len(group.counts)
        minimum, maximum = mirror[first:stop, :pages].aminmax()
        if int(minimum) < 0 or int(maximum) >= tensor.shape[0]:
            return None
        return _gather_l20_indexer_keys(pool, group, uniform_count=group.width)
    for request, count in enumerate(group.counts, group.first_request):
        pages = triton.cdiv(count, 256)
        if pages > mirror.shape[1]:
            return None
        minimum, maximum = mirror[request, :pages].aminmax()
        if int(minimum) < 0 or int(maximum) >= tensor.shape[0]:
            return None
    return _gather_l20_indexer_keys(pool, group)


def _try_l20_indexer_only_keys(cache, source, group, shared, stream):
    if (cache._local_sg_source_enabled or not cache._local_source_cache_eligible()
            or cache._local_source_native_read_stats["closed"]):
        return None
    owners = []
    signature = cache._local_source_signature(source, owners=owners)
    if signature is None:
        return None
    epoch = cache._cp_shared_global_epoch
    shape = (group.first_request, group.counts, group.offsets, group.bank_rows)
    packed = shared.setdefault("local_l20_indexer_only_keys", {})
    saved = packed.get(shape)
    if saved is not None and saved[0] is cache and saved[1:4] == (stream, epoch, signature):
        return saved[4]

    keys = (_try_gather_l20_indexer_keys(cache, source, group)
            if env_value(L20_SAIL_ALIGNMENT) == "1" else None)
    if keys is None:
        banks = []
        for request, count in enumerate(group.counts, group.first_request):
            bank = cache._try_read_local_source_pool((source, "indexer_kv"), request, count, split_indexer=True)
            if bank is None:
                packed.pop(shape, None)
                return None
            banks.append(bank)
        keys = _join_key_banks(banks, group)
    # Keep the original pool/table identities alive and expire this bank before
    # any full-pool store, including writes through native aliases.
    packed[shape] = cache, stream, epoch, signature, keys, owners
    return keys


def _pack_or_reuse_l20_keys(cache, source, group, shared, device):
    stream = torch.cuda.current_stream(device)
    if (shared.get("local_sail_tail_native_indices")
            and env_value(_L20_INDEXER_ONLY_ENV) == "1"):
        keys = _try_l20_indexer_only_keys(cache, source, group, shared, stream)
        if keys is not None:
            return keys
    shape = (group.first_request, group.counts, group.offsets, group.bank_rows)
    requests = tuple((source, group.first_request + i) for i in range(len(group.counts)))
    packed = shared.setdefault("local_l20_indexer_keys", {})
    saved = packed.get(shape)
    if saved is not None and saved[0] is cache and saved[1] == stream and cache._check_local_source_reads():
        # The native reader can invalidate or replace any source alias. A
        # group hit requires the same admitted readback for every request.
        if all(key in cache._local_source_reads and cache._source_reads.get(key) is owner
               for key, owner in zip(requests, saved[2])):
            return saved[3]

    keys = _pack_keys(cache, source, group)
    if all(key in cache._local_source_reads and key in cache._source_reads for key in requests):
        packed[shape] = cache, stream, tuple(cache._source_reads[key] for key in requests), keys
    else:
        packed.pop(shape, None)
    return keys


def dense_logits(q, keys, weights, starts, visible, width, *, ends=None, mask_tail=True):
    """The provider returns request-relative columns even for a shared K slab."""
    logits = fp8_fp4_mqa_indexer_score(
        q.values, q.scales, keys.quant, keys.scale, weights, starts,
        starts + visible if ends is None else ends,
        return_bf16=True, max_seqlen_k=width,
    )
    if logits.dtype != torch.bfloat16 or logits.shape != (visible.numel(), width) or logits.stride(1) != 1:
        raise RuntimeError("unexpected local Prefill FP4 logits layout")
    if mask_tail:
        _mask_tail_kernel[(visible.numel(),)](logits, visible, width, logits.stride(0), 512)
    return logits


def _uniform_l20_bank(group):
    return (group.width == 131072 and all(count == group.width for count in group.counts)
            and group.offsets == tuple(range(0, group.bank_rows, group.width)))


def dense_selection_tiles(logits, output, local_token_topk):
    """Keep the fast TopK domain independent of the scorer's tile size."""
    rows, width = logits.shape
    limit = (
        hierarchical.MAX_ROWS
        if local_token_topk and output.shape[1] == hierarchical.K and hierarchical.supports_width(width)
        else rows
    )
    for start in range(0, rows, limit):
        yield slice(start, min(start + limit, rows))


@triton.jit(do_not_specialize=["STRIDE"])
def _prepare_failed_rows(scores, raw_ids, ends, retry_ends, STRIDE, TOPK: tl.constexpr, SENTINEL: tl.constexpr,
                         TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    failed = tl.load(raw_ids + row * TOPK) == SENTINEL
    end = tl.load(ends + row)
    tl.store(retry_ends + row, tl.where(failed, end, 0))
    if failed:
        slot = tl.arange(0, TILE)
        for start in range(0, end, TILE):
            col = start + slot
            addr = scores + row * STRIDE + col
            value = tl.load(addr, col < end, other=0).to(tl.uint16, bitcast=True)
            nan = (value & 0x7FFF) > 0x7F80
            tl.store(addr, float("inf"), (col < end) & nan)


@triton.jit(do_not_specialize=["STRIDE"])
def _finish_with_retries(scores, raw_ids, retry_ids, ends, retry_ends, STRIDE, TOPK: tl.constexpr,
                         SORT_INITIAL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    retry = tl.load(retry_ends + row) > 0
    slot = row * TOPK + tl.arange(0, TOPK)
    initial = tl.load(raw_ids + slot, not retry, other=-1)
    if SORT_INITIAL:
        # Preserve ascending selected IDs before filtering non-finite scores.
        initial = tl.sort(tl.where(initial >= 0, initial, 2147483647), descending=False)
    repaired = tl.load(retry_ids + slot, retry, other=-1)
    ids = tl.where(retry, repaired, initial)
    end = tl.load(ends + row)
    in_range = (ids >= 0) & (ids < end)
    score = tl.load(scores + row * STRIDE + ids, in_range, other=-float("inf"))
    finite = (score.to(tl.uint16, bitcast=True) & 0x7FFF) < 0x7F80
    tl.store(raw_ids + slot, tl.where(in_range & finite, ids, -1))


@triton.jit(do_not_specialize=["STRIDE"])
def _finish_gather_before_sort(scores, raw_ids, retry_ids, ends, retry_ends, STRIDE, TOPK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = row * TOPK + tl.arange(0, TOPK)
    if retry_ends is None:
        retry = False
        ids = tl.load(raw_ids + slot)
    else:
        retry = tl.load(retry_ends + row) > 0
        initial = tl.load(raw_ids + slot, not retry, other=-1)
        repaired = tl.load(retry_ids + slot, retry, other=-1)
        ids = tl.where(retry, repaired, initial)
    end = tl.load(ends + row)
    inside = (ids >= 0) & (ids < end)
    score = tl.load(scores + row * STRIDE + ids, inside, other=-float("inf"))
    finite = (score.to(tl.uint16, bitcast=True) & 0x7FFF) < 0x7F80
    if not retry:
        # Carry finiteness through the ID sort so filtered slots stay in place.
        sortable = tl.where(inside, (ids << 1) | (~finite).to(tl.int32), 2147483647)
        sortable = tl.sort(sortable, descending=False)
        ids = tl.where((sortable & 1) == 0, sortable >> 1, -1)
    else:
        ids = tl.where(inside & finite, ids, -1)
    tl.store(raw_ids + slot, ids)


@lru_cache(maxsize=1)
def _supports_nan_sentinel(select):
    try:
        return "abort_when_nan_found" in signature(select).parameters
    except (TypeError, ValueError):
        return False


def _try_dense_topk_nan_retry(logits, ends, output, *, wide=False, single=False):
    if (logits.ndim != 2 or logits.shape[1] != 65536
            or (not wide and logits.shape[0] not in (4096, 8192))
            or ends.dtype != torch.int32 or not ends.is_contiguous()
            or not token_topk.is_supported(logits, ends, out=output, disposable=True)
            or torch.cuda.current_stream(logits.device) != torch.cuda.default_stream(logits.device)):
        return False
    wheel = deepselect_ops(logits)
    if wheel is None:
        return False
    alignment, select, _ = wheel
    input_alignment, output_alignment = alignment()
    if (not _supports_nan_sentinel(select)
            or logits.stride(0) * logits.element_size() % input_alignment
            or output.stride(0) * output.element_size() % output_alignment):
        return False

    # The producer has published all score consumers and bounded these ends.
    # Long NaN rows only define slot zero until the second selection.
    rows = logits.shape[0]
    persistent = (rows == 4096 or wide) and env_value(_DEEPSELECT_PERSISTENT_ENV) == "1"
    options = dict(indices_type=torch.int32, idx_oob_fill_value=-1, return_value=False)
    select(logits, token_topk.K, end=ends, output_idx=output, sorted_index=not persistent,
           abort_when_nan_found=False, **options)
    if single and not (output[:, 0] == _DEEPSELECT_NAN_SENTINEL).any().item():
        retry_ends = (
            None if env_value(_DEEPSELECT_UNMASKED_TAIL_ENV) == "1" else torch.zeros_like(ends)
        )
        _finish_gather_before_sort[(rows,)](
            logits, output, output, ends, retry_ends, logits.stride(0), token_topk.K,
        )
        return True
    retry_ends = torch.empty_like(ends)
    retry_ids = torch.empty_like(output)
    _prepare_failed_rows[(rows,)](
        logits, output, ends, retry_ends, logits.stride(0), token_topk.K, _DEEPSELECT_NAN_SENTINEL, 1024,
    )
    select(logits, token_topk.K, end=retry_ends, output_idx=retry_ids, sorted_index=True,
           abort_when_nan_found=True, **options)
    if wide and persistent:
        _finish_gather_before_sort[(rows,)](
            logits, output, retry_ids, ends, retry_ends, logits.stride(0), token_topk.K,
        )
    else:
        _finish_with_retries[(rows,)](
            logits, output, retry_ids, ends, retry_ends, logits.stride(0), token_topk.K, persistent,
        )
    return True


def run(groups, index_q, weights, context, cache, shared, out, *, source, ratio,
        candidates, block, candidate_k, dense, publish, local_token_topk,
        store_dense_topk, sparse_plan):
    """Score each tile once; retain RTP's candidate publication and remapping."""
    scores = []
    tiled_q = (dense and local_token_topk and not publish and ratio == 2
               and env_value(_TILED_INDEXER_Q_ENV) == "1")
    wide = (
        tiled_q and candidates is None
        and env_value(_WIDE_DENSE_INDEXER_ENV) == "1"
        and env_value(_DEEPSELECT_NAN_RETRY_ENV) == "1"
        and env_value(_DEEPSELECT_PERSISTENT_ENV) == "1"
        and env_value(token_topk.ENV) == "1"
        and index_q.shape[1:] == (32, 128)
        and torch.cuda.current_stream(index_q.device) == torch.cuda.default_stream(index_q.device)
    )
    if wide:
        wheel = deepselect_ops(index_q)
        wide = wheel is not None and _supports_nan_sentinel(wheel[1])
    packed_k = (tiled_q and candidates is None and env_value(_PACKED_DENSE_K_ENV) == "1"
                and type(cache) is SharedNativeCache and not cache._local_sg_source_enabled)
    reuse_l20 = (source == 20 and ratio == 1 and type(cache) is SharedNativeCache
                 and env_value(_L20_REUSE_INDEXER_KEYS_ENV) == "1")
    compact_l20 = (dense and publish and source == 20 and ratio == 1
                   and shared.get("local_sail_tail_native_indices")
                   and env_value(L20_SAIL_ALIGNMENT) == "1"
                   and env_value(L20_SAIL_REFINEMENTS) == "1")
    for group in groups:
        group_rows = group.rows.stop - group.rows.start
        wide_group = wide and group.width == 65536 and group.tile_rows == 8192
        if reuse_l20 and all(count == 131072 for count in group.counts):
            keys = _pack_or_reuse_l20_keys(cache, source, group, shared, index_q.device)
        else:
            keys = _try_pack_dense_keys(cache, source, group, index_q.device) if packed_k and group.width == 65536 else None
            if keys is None:
                keys = _pack_keys(cache, source, group)
        packed_queries = None
        if compact_l20 and group_rows <= group.tile_rows and _uniform_l20_bank(group):
            from rtp_llm.models_py.modules.dsv41.ppu.local_prefill_indexer_quant import try_pack_l20_queries

            packed_queries = try_pack_l20_queries(
                index_q[group.rows], context.positions[group.rows], context.request_ids[group.rows],
                group.first_request, len(group.counts), group.width,
            )
        if packed_queries is not None:
            packed_q, offsets, visible, absolute_ends = packed_queries
        else:
            owner = context.request_ids[group.rows] - group.first_request
            offsets = _upload(group.offsets, index_q.device, torch.int32).index_select(0, owner)
            counts = _upload(group.counts, index_q.device, torch.int32).index_select(0, owner)
            positions = context.positions[group.rows]
            visible = torch.minimum(((positions + 1) // ratio).clamp_min(0), counts).to(torch.int32)
            packed_q = absolute_ends = None
        next_row = group.rows.start
        if (wide_group and group_rows > group.tile_rows and env_value(_SINGLE_DENSE_SELECT_ENV) == "1"
                and not shared.get("single_dense_allocation_failed")):
            from rtp_llm.models_py.modules.dsv41.ppu.local_prefill_indexer_quant import try_pack_dense_queries

            wide_rows = _WIDE_SCORE_BYTES // (2 * group.width)
            for tile in group.tiles(tile_rows=wide_rows):
                rows = tile.stop - tile.start
                if rows <= group.tile_rows:
                    break
                local = slice(tile.start - group.rows.start, tile.stop - group.rows.start)
                tile_visible = visible[local]
                try:
                    q = try_pack_dense_queries(index_q[tile])
                    if q is None:
                        break
                    logits = dense_logits(
                        q, keys, weights[tile], offsets[local], tile_visible, group.width,
                        mask_tail=env_value(_DEEPSELECT_UNMASKED_TAIL_ENV) != "1",
                    )
                except torch.cuda.OutOfMemoryError:
                    # The current tile has published no output. Retry it and the
                    # remaining rows using the regular score budget.
                    shared["single_dense_allocation_failed"] = True
                    break
                finally:
                    q = None
                selected = _try_dense_topk_nan_retry(logits, tile_visible, out[tile], wide=True, single=True)
                del logits
                if not selected:
                    break
                scores.append((rows, group.width))
                next_row = tile.stop
        for tile in group.tiles(start=next_row):
            local = slice(tile.start - group.rows.start, tile.stop - group.rows.start)
            tile_visible = visible[local]
            query = index_q[tile]
            q = packed_q
            if tiled_q and group.width == 65536:
                from rtp_llm.models_py.modules.dsv41.ppu.local_prefill_indexer_quant import (
                    try_pack_dense_queries,
                )

                q = try_pack_dense_queries(query)
            if q is None:
                q = _quantized_indexer_query(query)
            if dense:
                logits = dense_logits(
                    q, keys, weights[tile], offsets[local], tile_visible, group.width,
                    ends=absolute_ends[local] if absolute_ends is not None else None,
                )
                output = out[tile, :min(out.shape[1], group.width)]
                publication = candidates[tile] if publish and candidates is not None else None
                retry_nan = (local_token_topk and publication is None and ratio == 2 and group.width == 65536
                             and env_value(_DEEPSELECT_NAN_RETRY_ENV) == "1")
                tiled_pool = (
                    publication is not None
                    and (source, ratio, group.width, block, candidate_k) == (20, 1, 131072, 8, 2048)
                    and env_value(_L20_TILED_POOL_ENV) == "1"
                )
                selected_wide = (wide_group and retry_nan
                                 and _try_dense_topk_nan_retry(logits, tile_visible, output, wide=True))
                selections = () if selected_wide else dense_selection_tiles(logits, output, local_token_topk)
                for selection in selections:
                    scores_tile, ends = logits[selection], tile_visible[selection]
                    output_tile = output[selection]
                    if retry_nan and _try_dense_topk_nan_retry(scores_tile, ends, output_tile):
                        continue
                    blocks_out = publication[selection] if publication is not None else None
                    # Sparse planning sorts the block IDs. Publish the selected
                    # set before the disposable token TopK reads these scores.
                    if (tiled_pool and local_token_topk
                            and env_value(L20_SAIL_ALIGNMENT) == "1"
                            and env_value(_L20_CANDIDATE_IDS_ONLY_ENV) == "1"):
                        from rtp_llm.models_py.modules.dsv41.ppu.local_prefill_sg_topk import try_select_l20

                        if try_select_l20(scores_tile, ends, output_tile, blocks_out):
                            continue
                    if tiled_pool and candidate_pool.select_candidates(
                        scores_tile, ends, block, candidate_k, out=blocks_out,
                        build_bitmap=env_value(_L20_CANDIDATE_IDS_ONLY_ENV) != "1",
                    ) is not None:
                        blocks_out = None
                    store_dense_topk(
                        scores_tile, output_tile, blocks_out, ends, block, candidate_k,
                        local_token_topk=local_token_topk,
                    )
            else:
                plan = sparse_plan(
                    shared, ("local_batch", tile.start, tile.stop, source, group.counts, group.offsets),
                    candidates[tile], tile_visible, group.bank_rows, block, ppu=True,
                    row_key_offsets=offsets[local], row_key_counts=counts[local],
                )
                logits = sparse.score(q.values, q.scales, keys, weights[tile], plan)
                if logits is None:
                    raise RuntimeError("local Prefill sparse scorer rejected an admitted tile")
                _mask_tail_kernel[(plan.rows,)](logits, plan.end, plan.sparse_columns, logits.stride(0), 512)
                selected = (select_tokens(logits, plan.end, contract="local", disposable=True)
                            if local_token_topk else None)
                if selected is None:
                    selected = logits.topk(out.shape[1], dim=-1).indices
                if sparse.remap(selected, plan, logits=logits, out=out[tile]) is None:
                    raise RuntimeError("local Prefill sparse remap rejected an admitted tile")
            scores.append((tile.stop - tile.start, group.width))
            del logits
    return scores
