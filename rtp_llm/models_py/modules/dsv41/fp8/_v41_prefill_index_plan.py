"""FlashMLA index plans with canonical global-KV order and no host reads.

The caller still owns per-forward plan caching and CED/layout invalidation.
Unsupported metadata returns None before allocation/launch; execution errors
propagate.
"""

from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name not in ("triton", "triton.language"):
        raise
    triton = None


_MAX_WIDTH = 2048
_INT32_MAX = 2**31 - 1


def build_index_plan_eager(
    selected, positions, offset, global_count, swa_start, window_size=128
):
    """Bound fallback sort/partition scratch independently of prompt length.

    Only the final int32 plan spans all query rows; eager intermediates are
    confined to a chunk and released before the caller allocates the combined
    KV workspace. Preserve the original cast before stable validity
    partition, including int32 overflow semantics.
    """
    rows, k = selected.shape
    width = k + window_size
    padded = ((width + 63) // 64) * 64
    output = torch.empty((rows, padded), dtype=torch.int32, device=selected.device)
    lengths = torch.empty((rows,), dtype=torch.int32, device=selected.device)
    if padded > width:
        output[:, width:].fill_(-1)
    window = torch.arange(window_size, device=selected.device)[None]

    def metadata_slice(value, start, stop):
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == rows:
            return value[start:stop]
        return value

    def build_chunk(start, stop):
        chunk_offset = metadata_slice(offset, start, stop)
        chunk_count = metadata_slice(global_count, start, stop)
        chunk_start = metadata_slice(swa_start, start, stop)
        swpos = positions[start:stop, None] - window_size + 1 + window
        swidx = torch.where(
            swpos >= chunk_start,
            chunk_offset + chunk_count + swpos - chunk_start,
            -1,
        )
        ordered = selected[start:stop].sort(dim=-1).values
        global_idx = torch.where(ordered >= 0, chunk_offset + ordered, -1)
        indices = torch.cat((global_idx, swidx), -1).int()
        indices = indices.gather(
            1, torch.argsort(indices < 0, dim=-1, stable=True)
        )
        output[start:stop, :width].copy_(indices)
        lengths[start:stop].copy_((indices >= 0).sum(-1).int())

    for start in range(0, rows, 2048):
        build_chunk(start, min(start + 2048, rows))
    return output, lengths


@lru_cache(maxsize=16)
def _device_supported(device):
    return torch.version.hip is None and torch.cuda.get_device_capability(device)[0] in (9, 10)


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "OFFSET",
            "GLOBAL_COUNT",
            "SWA_START",
            "SWA_REPLAY_START",
            "REPLAY_TOKENS",
            "REPLAY_BATCH",
        ]
    )
    def _prefill_index_plan_kernel(
        selected,
        positions,
        indices,
        lengths,
        OFFSET,
        GLOBAL_COUNT,
        SWA_START,
        SWA_REPLAY_START,
        REQUEST_IDS,
        FRESH_LENGTHS,
        REPLAY_TOKENS,
        REPLAY_BATCH,
        SELECTED_STRIDE: tl.constexpr,
        POSITION_STRIDE: tl.constexpr,
        K: tl.constexpr,
        WINDOW: tl.constexpr,
        PADDED: tl.constexpr,
        BLOCK: tl.constexpr,
        SELECTED_BLOCK: tl.constexpr,
        TENSOR_META: tl.constexpr = False,
        OFFSET_STRIDE: tl.constexpr = 0,
        COUNT_STRIDE: tl.constexpr = 0,
        START_STRIDE: tl.constexpr = 0,
        REPLAY: tl.constexpr = False,
        REQUEST_STRIDE: tl.constexpr = 0,
        FRESH_LENGTH_STRIDE: tl.constexpr = 0,
    ):
        row = tl.program_id(0).to(tl.int64)
        column = tl.arange(0, BLOCK)
        selected_column = tl.arange(0, SELECTED_BLOCK)
        if selected.dtype.element_ty == tl.int32:
            sentinel: tl.constexpr = 0x7FFFFFFF
        else:
            sentinel: tl.constexpr = 0x7FFFFFFFFFFFFFFF
        picked = tl.load(
            selected + row * SELECTED_STRIDE + selected_column,
            selected_column < K,
            other=sentinel,
        )
        # Atomic top-k emission order must not change FlashMLA's reduction order.
        picked = tl.sort(picked, descending=False)
        picked = tl.gather(picked, tl.minimum(column, SELECTED_BLOCK - 1), axis=0).to(
            tl.int64
        )
        position = tl.load(positions + row * POSITION_STRIDE)
        if TENSOR_META:
            offset = tl.load(OFFSET + row * OFFSET_STRIDE).to(tl.int64)
            size = tl.load(GLOBAL_COUNT + row * COUNT_STRIDE).to(tl.int64)
            start = tl.load(SWA_START + row * START_STRIDE).to(tl.int64)
        else:
            offset = OFFSET.to(tl.int64)
            size = GLOBAL_COUNT.to(tl.int64)
            start = SWA_START.to(tl.int64)
        # Eager subtract/add happens before promotion by the int64 arange.
        swbase = (position - WINDOW + 1).to(position.dtype).to(tl.int64)
        swpos = swbase + (column - K).to(tl.int64)
        global_index = tl.where(picked >= 0, offset + picked, -1)
        visible = swpos >= start
        if REPLAY:
            if TENSOR_META:
                request = tl.load(REQUEST_IDS + row * REQUEST_STRIDE).to(tl.int64)
                request = tl.where(request < 0, request + REPLAY_BATCH, request)
                fresh = tl.load(
                    FRESH_LENGTHS + request * FRESH_LENGTH_STRIDE,
                    (request >= 0) & (request < REPLAY_BATCH),
                    other=0,
                ).to(tl.int64)
                replay = start + tl.maximum(fresh - REPLAY_TOKENS, 0)
            else:
                replay = SWA_REPLAY_START.to(tl.int64)
            visible &= (position < replay) | (swpos >= replay)
        swa_index = tl.where(visible, offset + size + swpos - start, -1)
        # The eager path casts to int32 BEFORE sorting validity and summing.
        value = tl.where(column < K, global_index, swa_index).to(tl.int32)
        active = column < K + WINDOW
        valid = active & (value >= 0)
        prefix = tl.cumsum(valid.to(tl.int32), axis=0)
        count = tl.sum(valid.to(tl.int32), axis=0)
        # Sorted global IDs precede chronological SWA IDs. Invalid
        # columns fill [count,K+WINDOW), normally with -1. Preserve wrapped
        # negative int32 payloads as well, matching eager .int()+stable sort.
        destination = tl.where(valid, prefix - 1, count + column - prefix)
        tl.store(indices + row * PADDED + destination, value, active)
        # Logical invalids and alignment padding occupy disjoint addresses.
        tl.store(
            indices + row * PADDED + column,
            -1,
            (column >= K + WINDOW) & (column < PADDED),
        )
        tl.store(lengths + row, count)

else:
    _prefill_index_plan_kernel = None


def is_supported(selected, positions, offset, global_count, swa_start, window_size):
    """Accept scalar metadata or the caller's per-row [M,1] integer views."""
    if not (
        _prefill_index_plan_kernel is not None
        and torch.version.hip is None
        and type(window_size) is int
        and 1 <= window_size <= _MAX_WIDTH
        and selected.is_cuda
        and selected.dtype in (torch.int32, torch.int64)
        and selected.ndim == 2
        and 1 <= selected.shape[1] <= _MAX_WIDTH - window_size
        and selected.stride(1) == 1
        and selected.stride(0) >= selected.shape[1]
        and positions.device == selected.device
        and positions.ndim == 1
        and positions.shape[0] == selected.shape[0]
        and positions.dtype in (torch.int32, torch.int64)
        and positions.stride(0) > 0
    ):
        return False
    metadata = (offset, global_count, swa_start)
    if all(type(value) is int for value in metadata):
        if not (
            0 <= offset <= _INT32_MAX
            and 0 <= global_count <= _INT32_MAX - offset
            and -(2**31) <= swa_start <= _INT32_MAX
        ):
            return False
    elif not all(
        isinstance(value, torch.Tensor)
        and value.device == selected.device
        and value.dtype in (torch.int32, torch.int64)
        and value.shape == (selected.shape[0], 1)
        and value.stride(0) >= 0
        for value in metadata
    ):
        return False
    return _device_supported(selected.device)


def try_build_index_plan(
    selected,
    positions,
    offset,
    global_count,
    swa_start,
    window_size=128,
    *,
    out=None,
    lengths_out=None,
    swa_replay=None,
):
    """Return contiguous int32 (indices[M,pad64(K+window)], lengths[M]).

    Metadata follows _prefill_chunk_meta's scalar or per-row [M,1] contract.
    Global selected IDs are sorted; duplicates are retained. Negative selected
    entries are normalized to -1 before offsetting. SWA
    validity uses exactly the eager lower bound, with no extra upper clamp.
    Replay accepts an absolute boundary for scalar metadata, or a tuple
    (row request IDs, per-request fresh lengths, retained token count).
    It restricts retained queries without shifting physical SWA offsets.
    Optional outputs avoid allocation during graph capture/replay. No tensor
    is cached, synchronized, or retained by the module.
    """
    if not is_supported(
        selected, positions, offset, global_count, swa_start, window_size
    ):
        return None
    rows, k = selected.shape
    replay_start, request_ids, fresh_lengths, replay_tokens = 0, None, None, 0
    if swa_replay is not None:
        if type(swa_start) is int:
            if type(swa_replay) is not int:
                return None
            replay_start = swa_replay
        else:
            if not isinstance(swa_replay, tuple) or len(swa_replay) != 3:
                return None
            request_ids, fresh_lengths, replay_tokens = swa_replay
            if not (
                isinstance(request_ids, torch.Tensor)
                and isinstance(fresh_lengths, torch.Tensor)
                and request_ids.shape == (rows,)
                and fresh_lengths.ndim == 1
                and all(
                    x.device == selected.device
                    and x.dtype in (torch.int32, torch.int64)
                    and x.stride(0) > 0
                    for x in (request_ids, fresh_lengths)
                )
                and type(replay_tokens) is int
                and replay_tokens > 0
            ):
                return None
    padded = ((k + window_size + 63) // 64) * 64
    for output, shape in ((out, (rows, padded)), (lengths_out, (rows,))):
        if output is not None and not (
            output.device == selected.device
            and output.dtype == torch.int32
            and output.shape == shape
            and output.is_contiguous()
        ):
            return None
    # Reject any output sharing storage with an input or the other output.
    # Storage metadata is host-visible and never requires a CUDA synchronize.
    provided = [x for x in (out, lengths_out) if x is not None and x.numel()]
    sources = [x for x in (selected, positions) if x.numel()]
    sources.extend(
        x
        for x in (offset, global_count, swa_start, request_ids, fresh_lengths)
        if isinstance(x, torch.Tensor) and x.numel()
    )
    storage = {x.untyped_storage().data_ptr() for x in sources}
    for output in provided:
        pointer = output.untyped_storage().data_ptr()
        if pointer in storage:
            return None
        storage.add(pointer)
    if out is None:
        out = torch.empty((rows, padded), dtype=torch.int32, device=selected.device)
    if lengths_out is None:
        lengths_out = torch.empty((rows,), dtype=torch.int32, device=selected.device)
    if rows:
        _prefill_index_plan_kernel[(rows,)](
            selected,
            positions,
            out,
            lengths_out,
            offset,
            global_count,
            swa_start,
            replay_start,
            request_ids,
            fresh_lengths,
            replay_tokens,
            0 if fresh_lengths is None else fresh_lengths.numel(),
            selected.stride(0),
            positions.stride(0),
            k,
            window_size,
            padded,
            triton.next_power_of_2(padded),
            triton.next_power_of_2(k),
            **(
                {
                    "TENSOR_META": True,
                    "OFFSET_STRIDE": offset.stride(0),
                    "COUNT_STRIDE": global_count.stride(0),
                    "START_STRIDE": swa_start.stride(0),
                }
                if isinstance(offset, torch.Tensor)
                else {}
            ),
            REPLAY=swa_replay is not None,
            **(
                {
                    "REQUEST_STRIDE": request_ids.stride(0),
                    "FRESH_LENGTH_STRIDE": fresh_lengths.stride(0),
                }
                if request_ids is not None
                else {}
            ),
            num_warps=4,
        )
    return out, lengths_out
