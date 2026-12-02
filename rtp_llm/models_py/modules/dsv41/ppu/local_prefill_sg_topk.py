"""Adapters for pinned SGLang's native Indexer selection pipeline.

The caller owns phase/rollout admission and proves device length values are in
range. Dense scores are FP32, sparse scores BF16, and neither path sanitizes,
canonicalizes or finite-filters. In particular the native SG NaN/Inf behavior,
newest-block convention and arbitrary tie order are deliberately retained.
Imports/JIT/launch failures after admission propagate, without a serial retry.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv41.ppu.optimization_config import (
    L20_SAIL_REFINEMENTS,
    env_value,
)
from rtp_llm.models_py.modules.dsv41.ppu.topk import (
    deepselect_ops,
    local_device_supported as _device_supported,
    overlaps as _overlap,
    raw_tensor as _raw,
)

TOKEN_K = 512
BLOCK_SIZE = 8
CANDIDATE_K = 2048


def _base(scores, lengths, dtype, maximum):
    return (not torch.is_grad_enabled() and _raw(scores) and _raw(lengths)
            and scores.dtype == dtype and scores.ndim == 2
            and 1 <= scores.shape[0] <= 4096
            and 8 <= scores.shape[1] <= maximum and scores.shape[1] % 8 == 0
            and scores.stride(1) == 1 and scores.stride(0) >= scores.shape[1]
            and scores.stride(0) % 8 == 0
            and scores.data_ptr() % (8 * scores.element_size()) == 0
            and lengths.device == scores.device and lengths.dtype == torch.int32
            and lengths.shape == (scores.shape[0],) and lengths.is_contiguous()
            and not _overlap(scores, lengths))


def _output(value, scores, lengths, width):
    return (value is None or (
        _raw(value) and value.dtype == torch.int32 and value.device == scores.device
        and value.shape == (scores.shape[0], width) and value.is_contiguous()
        and value.data_ptr() % 16 == 0
        and not _overlap(value, scores) and not _overlap(value, lengths)))


def is_supported_dense(scores, ends, out=None, *, block_topk=512, blocks_out=None):
    """Metadata-only gate. Caller proves 0 <= ends[row] <= score width.

    ``blocks_out`` is the actual publication buffer at L20, not an intermediate
    copy. C512 is private selection, C2048 is shared publication and selection.
    Both writable outputs must be exclusive; source scores/ends are read-only.
    """
    if block_topk not in (512, 2048) or not _base(scores, ends, torch.float32, 131072):
        return False
    if not (_output(out, scores, ends, TOKEN_K)
            and _output(blocks_out, scores, ends, block_topk)):
        return False
    if out is not None and blocks_out is not None and _overlap(out, blocks_out):
        return False
    return _device_supported(scores)


def is_supported_sparse(scores, valid_lens, blocks, out=None):
    """Caller proves valid_lens <= width and valid slots' page IDs are >= 0.

    ``blocks`` is the already prepared native SG page table, including its
    original count/padding convention. IDs are translated by the native kernel
    as page*8+lane; this adapter does not add a second remap or finite filter.
    """
    if not _base(scores, valid_lens, torch.bfloat16, 16384):
        return False
    if not (_raw(blocks) and blocks.dtype == torch.int32
            and blocks.device == scores.device
            and blocks.shape == (scores.shape[0], scores.shape[1] // 8)
            and blocks.stride(1) == 1 and blocks.stride(0) >= blocks.shape[1]
            and not _overlap(blocks, scores) and not _overlap(blocks, valid_lens)
            and _output(out, scores, valid_lens, TOKEN_K)):
        return False
    if out is not None and _overlap(out, blocks):
        return False
    return _device_supported(scores)


@lru_cache(maxsize=None)
def _module(kind):
    from rtp_llm.models_py.kernels.ppu.jit.sglang_jit import load_sglang_kernel

    header, symbol = {
        "amax": ("csrc/deepseek_v4/block_amax.cuh",
                 "sglang::BlockAmaxKernel<false, float, float>::amax8_varlen"),
        "select": ("compat/prefill_topk_entry.cuh", "sglang::PrefillTopKEntry::forward"),
        "small": ("csrc/deepseek_v4/topk_bf16_small.cuh",
                  "sglang::TopKBF16Kernel<false>::transform"),
        "decode": ("csrc/deepseek_v4/topk_v1.cuh",
                   "sglang::TopKKernel<false>::transform"),
        "l20_pool": ("compat/l20_candidate_pool.cuh",
                     "sglang::RtpL20CandidatePool::forward"),
    }[kind]
    return load_sglang_kernel("prefill_topk_" + kind, header, symbol, (8, 9),
                             bundle="prefill_topk")


def select_dense(scores, ends, out=None, *, block_topk=512, blocks_out=None):
    """Return (token512, blocksC), or None before unsupported GPU work.

    One fresh native amax is shared by token selection and block publication.
    The SG selector may modify its private keys; original scores stay valid.
    Scratch is per-call and has no cross-forward or cross-stream cache.
    """
    if not is_supported_dense(scores, ends, out, block_topk=block_topk,
                              blocks_out=blocks_out):
        return None
    amax, selector = _module("amax"), _module("select")
    rows, width = scores.shape
    if out is None:
        out = torch.empty((rows, TOKEN_K), dtype=torch.int32, device=scores.device)
    if blocks_out is None:
        blocks_out = torch.empty((rows, block_topk), dtype=torch.int32, device=scores.device)
    key_width = ((width // BLOCK_SIZE + 3) // 4) * 4
    keys = torch.empty((rows, key_width), dtype=torch.float32, device=scores.device)
    block_ends = torch.div(ends + 7, 8, rounding_mode="floor")
    offsets = torch.zeros_like(ends)
    amax.forward(scores, ends, keys, 0)
    selector.forward(keys, block_ends, None, offsets, blocks_out)
    selector.forward(scores, ends, blocks_out, offsets, out)
    return out, blocks_out


@triton.jit
def _select_l20_ragged_blocks(keys, lengths, selected, WIDTH: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    end = tl.load(lengths + row)
    if end <= K:
        short_column = tl.arange(0, K)
        short_key = tl.load(keys + row * WIDTH + short_column, short_column < end, other=0)
        short_keep = (short_key > 0x007F) & (short_key < 0xFFFF)
        tl.store(selected + row * K + short_column, tl.where(short_keep, short_column, -1))
    else:
        column = tl.arange(0, triton.next_power_of_2(WIDTH))
        key = tl.load(keys + row * WIDTH + column, column < end, other=0)
        buckets = tl.arange(0, 256)
        high, low = key >> 8, key & 255
        # Do not cap the cutoff bin. One coarse half-precision bin can hold
        # more than K distinct ranked entries on this score distribution.
        coarse = tl.histogram(high, 256, mask=column < end)
        high_prefix = tl.cumsum(coarse, reverse=True)
        high_cut = tl.max(tl.where(high_prefix >= K, buckets, 0), axis=0)
        above_high = tl.sum(tl.where(buckets > high_cut, coarse, 0), axis=0)
        fine = tl.histogram(low, 256, mask=(column < end) & (high == high_cut))
        low_prefix = tl.cumsum(fine, reverse=True)
        low_cut = tl.max(tl.where(low_prefix >= K - above_high, buckets, 0), axis=0)
        cutoff = (high_cut << 8) | low_cut
        above, equal = (column < end) & (key > cutoff), (column < end) & (key == cutoff)
        above_count = tl.sum(above.to(tl.int32), axis=0)
        above_rank = tl.cumsum(above.to(tl.int32)) - 1
        equal_rank = above_count + tl.cumsum(equal.to(tl.int32)) - 1
        rank = tl.where(above, above_rank, equal_rank)
        # NaN/negative infinity consume a selected slot but are unpublished.
        keep = (key > 0x007F) & (key < 0xFFFF)
        tl.store(selected + row * K + rank, tl.where(keep, column, -1), (above | equal) & (rank < K))


@triton.jit
def _filter_l20_native_blocks(keys, block_ends, blocks, WIDTH: tl.constexpr,
                              K: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slots = tl.program_id(1) * TILE + tl.arange(0, TILE)
    indices = tl.load(blocks + row * K + slots)
    in_range = (indices >= 0) & (indices < tl.load(block_ends + row))
    key = tl.load(keys + row * WIDTH + indices, in_range, other=0)
    bits = key.to(tl.uint32, bitcast=True)
    # The native pool encodes -inf and NaNs as finite float32 sentinels.
    keep = in_range & (bits != 0xFF7FFFFF) & (bits != 0x7F7FFFFF)
    tl.store(blocks + row * K + slots, tl.where(keep, indices, -1))


def try_select_l20(scores, visible, out, blocks_out):
    """Use a single ragged block selector and one DeepSelect on a disposable tile."""
    from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_candidates import _prefill_candidate_pool_kernel
    from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_topk import finish_tokens
    from rtp_llm.models_py.modules.dsv41.ppu.prefill_token_topk import is_supported

    if (out is None or blocks_out is None or not _base(scores, visible, torch.bfloat16, 131072)
            or scores.shape[1] % 32
            or not is_supported(scores, visible, out=out, disposable=True)
            or not _output(blocks_out, scores, visible, CANDIDATE_K)
            or _overlap(out, blocks_out) or not _device_supported(scores)):
        return False
    wheel = deepselect_ops(scores)
    if wheel is None:
        return False
    alignment, select, _ = wheel
    if scores.stride(0) * scores.element_size() % alignment()[0]:
        return False
    rows, width = scores.shape
    blocks = width // BLOCK_SIZE
    # V1, unlike the ragged V2 entry, refines an overfull coarse cutoff bin
    # with an exact radix fallback. Both consume private per-forward keys.
    native = _module("decode") if env_value(L20_SAIL_REFINEMENTS) == "1" else None
    if native is None:
        keys = torch.empty((rows, blocks), device=scores.device, dtype=torch.int32)
        metadata = torch.empty((2, rows), device=scores.device, dtype=torch.int32)
        block_ends, ends = metadata.unbind()
        tile = 128
        _prefill_candidate_pool_kernel[(rows, triton.cdiv(blocks, tile))](
            scores, visible, keys, width, scores.stride(0), 1, BLOCK_SIZE, blocks, tile,
            MASK_TAIL=True, native_metadata=metadata, num_warps=4,
        )
        _select_l20_ragged_blocks[(rows,)](
            keys, block_ends, blocks_out, blocks, CANDIDATE_K, num_warps=8,
        )
    else:
        keys = torch.empty((rows, blocks), device=scores.device, dtype=torch.float32)
        metadata = torch.empty((3, rows), device=scores.device, dtype=torch.int32)
        block_ends, ends, padded_ends = metadata.unbind()
        _module("l20_pool").forward(scores, visible, keys, metadata)
        native.forward(keys, padded_ends, None, blocks_out, 1, None)
        tile = 512
        _filter_l20_native_blocks[(rows, CANDIDATE_K // tile)](
            keys, block_ends, blocks_out, blocks, CANDIDATE_K, tile,
        )
    select(
        scores, TOKEN_K, end=ends, indices_type=torch.int32, sorted_index=False,
        output_idx=out, idx_oob_fill_value=-1, return_value=False,
    )
    finish_tokens(scores, ends, out, sort_indices=True)
    return True


def select_sparse(scores, valid_lens, blocks, out=None):
    """Return page-translated token512, or None before unsupported work."""
    if not is_supported_sparse(scores, valid_lens, blocks, out):
        return None
    if out is None:
        out = torch.empty((scores.shape[0], TOKEN_K), dtype=torch.int32, device=scores.device)
    return _select_paged(scores, valid_lens, blocks, out)


@triton.jit(do_not_specialize=["ROWS"])
def _paged_retry_lengths(out, lengths, retry_lengths, ROWS, K: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    end = tl.load(lengths + row, row < ROWS, other=0)
    first = tl.load(out + row * K, row < ROWS, other=0)
    second = tl.load(out + row * K + 1, row < ROWS, other=0)
    tl.store(retry_lengths + row, tl.where((end > K) & (first == second), end, 0), row < ROWS)


@triton.jit
def _merge_paged_retries(out, retry_out, retry_lengths, K: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(retry_lengths + row) > 0:
        slot = row * K + tl.arange(0, K)
        tl.store(out + slot, tl.load(retry_out + slot))


def _select_paged(scores, lengths, pages, out):
    small = _module("small")
    # On the 890P, Sail wins for small tiles once NaN retry work is included.
    wheel = (
        deepselect_ops(scores)
        if out.shape[1] == TOKEN_K and scores.numel() >= (1 << 20)
        else None
    )
    if wheel is None:
        small.forward(scores, lengths, pages, out, BLOCK_SIZE)
        return out
    _, _, select = wheel
    rows = scores.shape[0]
    select(scores, TOKEN_K, page_table=pages, page_size=BLOCK_SIZE, end=lengths, output_idx=out)

    # A long row with a NaN is filled with its first mapped position by the
    # wheel. Retry those rows in Sail to keep the original NaN treatment.
    # Aliased physical pages may also retry. This stays on device during replay.
    retry_lengths = torch.empty_like(lengths)
    retry_out = torch.empty_like(out)
    _paged_retry_lengths[(triton.cdiv(rows, 128),)](out, lengths, retry_lengths, rows, TOKEN_K, 128)
    small.forward(scores, retry_lengths, pages, retry_out, BLOCK_SIZE)
    _merge_paged_retries[(rows,)](out, retry_out, retry_lengths, TOKEN_K)
    return out


def select_decode_tokens(scores, lengths, topk):
    """Call Sail's paged V1 TopK in raw-position mode for RTP logical IDs."""
    output = torch.empty((scores.shape[0], topk), dtype=torch.int32, device=scores.device)
    _module("decode").forward(scores, lengths, None, output, 1, None)
    return output


def select_decode_blocks(scores, lengths, topk):
    """Sail Decode block publication: varlen amax8 then raw-position V1 TopK."""
    rows, width = scores.shape
    key_width = ((width + 31) // 32) * 4
    keys = torch.empty((rows, key_width), dtype=torch.float32, device=scores.device)
    block_lengths = torch.div(lengths + 7, 8, rounding_mode="floor")
    _module("amax").forward(scores, lengths, keys, 0)
    return select_decode_tokens(keys, block_lengths, topk)


def select_decode_sparse(scores, lengths, pages, topk):
    """Select BF16 scores and map through the prepared logical page table."""
    output = torch.empty((scores.shape[0], topk), dtype=torch.int32, device=scores.device)
    _module("small").forward(scores, lengths, pages, output, BLOCK_SIZE)
    return output
