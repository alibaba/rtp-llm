"""Check one invocation's partition, selected tokens and physical page bounds."""

import threading
from collections import deque

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.qsa.paged_validation import raise_geometry_error

_MAX_INFLIGHT_PREFILL_VERDICTS = 16
_VERDICT_LOCK = threading.Lock()
_VERDICT_FREE = {}
_VERDICT_INFLIGHT = {}


def _raise_prefill_flags(flags: int) -> None:
    if flags & 1:
        raise ValueError(
            "qwen4_exp incremental prefill cu_seqlens do not match input lengths"
        )
    raise_geometry_error(flags & (16 | 32))
    if flags & 2:
        raise ValueError("selected indices may only use -1 as padding")
    if flags & 4:
        raise ValueError(
            "incremental prefill selected indices contain a token outside the row's visible KV"
        )


def _acquire_verdict_channel(device):
    with _VERDICT_LOCK:
        free = _VERDICT_FREE.get(device)
        if free:
            return free.pop()
    return (
        torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True),
        torch.cuda.Event(),
    )


def _release_verdict_channel(device, pinned, event) -> None:
    with _VERDICT_LOCK:
        free = _VERDICT_FREE.setdefault(device, [])
        if len(free) < _MAX_INFLIGHT_PREFILL_VERDICTS + 2:
            free.append((pinned, event))


def _check_and_release(device, pinned, event) -> None:
    try:
        flags = int(pinned[0].item())
        if flags:
            _raise_prefill_flags(flags)
    finally:
        _release_verdict_channel(device, pinned, event)


def _poll_completed_verdicts(device) -> None:
    completed = []
    with _VERDICT_LOCK:
        queue = _VERDICT_INFLIGHT.get(device)
        while queue and queue[0][1].query():
            completed.append(queue.popleft())
    first_error = None
    for pinned, event in completed:
        try:
            _check_and_release(device, pinned, event)
        except Exception as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _enqueue_verdict(device, pinned, event) -> None:
    overflow = None
    with _VERDICT_LOCK:
        queue = _VERDICT_INFLIGHT.setdefault(device, deque())
        queue.append((pinned, event))
        if len(queue) > _MAX_INFLIGHT_PREFILL_VERDICTS:
            overflow = queue.popleft()
    if overflow is not None:
        ov_pinned, ov_event = overflow
        ov_event.synchronize()
        _check_and_release(device, ov_pinned, ov_event)


def drain_prefill_validation_verdicts(device=None) -> None:
    """Synchronously drain and verify all pending async prefill verdicts."""
    pending = []
    with _VERDICT_LOCK:
        if device is None:
            for dev, queue in _VERDICT_INFLIGHT.items():
                while queue:
                    pinned, event = queue.popleft()
                    pending.append((dev, pinned, event))
        else:
            queue = _VERDICT_INFLIGHT.get(device)
            if queue:
                while queue:
                    pinned, event = queue.popleft()
                    pending.append((device, pinned, event))
    first_error = None
    for dev, pinned, event in pending:
        event.synchronize()
        try:
            _check_and_release(dev, pinned, event)
        except Exception as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


@triton.jit(do_not_specialize=["B", "N", "K", "WIDTH", "PAGES", "TABLE_ROW"])
def _validate_packed_inputs(
    Ids,
    Cu,
    Lengths,
    Prefixes,
    Table,
    Visible,
    Flag,
    B,
    N,
    K,
    WIDTH,
    PAGES,
    IDS_ROW: tl.constexpr,
    IDS_COL: tl.constexpr,
    TABLE_ROW,
    TABLE_COL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PADDED: tl.constexpr,
    CHECK_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
    BATCH: tl.constexpr,
):
    # Report every failure before the host permits any cache mutation.
    row = tl.program_id(0)
    if row == 0:
        b = tl.arange(0, BATCH)
        start = tl.load(Cu + b, b < B, other=0)
        end = tl.load(Cu + b + 1, b < B, other=0)
        length = tl.load(Lengths + b, b < B, other=0)
        bad = tl.sum(((b < B) & ((end - start) != length)).to(tl.int32), 0) > 0
        bad = bad | (tl.load(Cu) != 0) | (tl.load(Cu + B) != N)
        tl.atomic_or(Flag, 1, bad, sem="relaxed")
    # A matching model preflight already checked every visible physical page.
    if CHECK_PAGES and row < B:
        prefix = tl.load(Prefixes + row).to(tl.int64)
        length = tl.load(Lengths + row).to(tl.int64)
        # Widen before rounding up so large invalid prefixes cannot wrap.
        required = tl.cdiv(prefix + length, PAGE_SIZE)
        column = tl.arange(0, 128)
        invalid = False
        active = False
        for tile in range(tl.cdiv(WIDTH, 128)):
            col = tile * 128 + column
            page = tl.load(
                Table + row.to(tl.int64) * TABLE_ROW + col * TABLE_COL,
                col < WIDTH,
                other=0,
            )
            active = active | (
                tl.sum(((col < WIDTH) & (page != 0)).to(tl.int32), 0) > 0
            )
            invalid = invalid | (
                tl.sum(
                    (
                        (col < WIDTH)
                        & (col < required)
                        & ((page <= 0) | (page >= PAGES))
                    ).to(tl.int32),
                    0,
                )
                > 0
            )
        if PADDED:
            required = tl.where(active, required, 0)
            invalid = invalid & active
        flags = (required > WIDTH).to(tl.int32) * 16 + invalid.to(tl.int32) * 32
        tl.atomic_or(Flag, flags, flags != 0, sem="relaxed")
    low = 0
    high = B
    while low < high:
        mid = (low + high) // 2
        if row >= tl.load(Cu + mid + 1):
            low = mid + 1
        else:
            high = mid
    base = tl.load(Cu + low, low < B, other=0)
    prefix = tl.load(Prefixes + low, low < B, other=0)
    visible = prefix + row - base + 1
    tl.store(Visible + row, visible)
    column = tl.arange(0, BLOCK)
    ids = tl.load(
        Ids + row.to(tl.int64) * IDS_ROW + column * IDS_COL, column < K, other=-1
    )
    bad_padding = tl.sum((ids < -1).to(tl.int32), 0) > 0
    bad_visible = tl.sum(((ids >= 0) & (ids >= visible)).to(tl.int32), 0) > 0
    flags = bad_padding.to(tl.int32) * 2 + bad_visible.to(tl.int32) * 4
    tl.atomic_or(Flag, flags, flags != 0, sem="relaxed")


def validate_prefill_inputs(
    selected,
    cu,
    lengths,
    prefixes,
    table,
    page_size,
    pages,
    padded,
    *,
    check_pages=True,
    defer_verdict=False,
):
    device = selected.device
    if device.type == "cuda":
        _poll_completed_verdicts(device)
    tokens, width = selected.shape
    visible = torch.empty(tokens, dtype=torch.int32, device=device)
    flag = torch.zeros(1, dtype=torch.int32, device=device)
    _validate_packed_inputs[(tokens,)](
        selected,
        cu,
        lengths.contiguous(),
        prefixes.contiguous(),
        table,
        visible,
        flag,
        lengths.numel(),
        tokens,
        width,
        table.shape[1],
        pages,
        selected.stride(0),
        selected.stride(1),
        table.stride(0),
        table.stride(1),
        page_size,
        padded,
        check_pages,
        triton.next_power_of_2(width),
        triton.next_power_of_2(lengths.numel()),
        num_warps=4,
    )
    if device.type == "cuda" and defer_verdict:
        pinned, event = _acquire_verdict_channel(device)
        pinned.copy_(flag, non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        _enqueue_verdict(device, pinned, event)
        return visible
    flags = int(flag.item())
    if flags:
        _raise_prefill_flags(flags)
    return visible
