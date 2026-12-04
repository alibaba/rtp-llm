"""Stage Main KV pages from the cache manager's pinned-host pool."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Lock
from typing import NamedTuple

import torch

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import PAGE_SIZE


class HostMainKVFrame(NamedTuple):
    cache: torch.Tensor
    write_slots: torch.Tensor
    block_table: torch.Tensor | None


class _PreparedHostMainKV(NamedTuple):
    frame: HostMainKVFrame
    pages: torch.Tensor
    dirty: torch.Tensor
    hot_ids: torch.Tensor


class HostMainKVHotPages:
    """Bounded per-layer HBM storage for sink and sliding-window pages."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Main KV hot capacity must be positive")
        self.capacity = capacity
        self.lock = Lock()
        self._slots: OrderedDict[int, int] = OrderedDict()
        self._snapshot: torch.Tensor | None = None
        self._device_cache: torch.Tensor | None = None
        self._ready: torch.cuda.Event | None = None

    def clear(self) -> None:
        self._slots.clear()
        self._snapshot = None
        self._device_cache = None
        self._ready = None

    def load(self, host_cache, pages, staging):
        """Read canonical bytes and transfer only pages without an HBM hit."""
        packed = _gather_cpu_pages(host_cache, pages, staging)
        if self._device_cache is None or self._device_cache.device != staging.device:
            staging.copy_(packed, non_blocking=staging.is_cuda)
            return
        resident = [
            (i, self._slots[page])
            for i, page in enumerate(pages.tolist())
            if page in self._slots
        ]
        if not resident:
            staging.copy_(packed, non_blocking=staging.is_cuda)
            return
        offsets, slots = torch.tensor(
            resident, dtype=torch.int64, device="cpu"
        ).unbind(dim=1)
        # Physical IDs can be reused or filled by P/D outside Python. Match
        # exact canonical bytes before using an older GPU copy.
        equal = (
            packed.index_select(0, offsets)
            .eq(self._snapshot.index_select(0, slots))
            .flatten(start_dim=1)
            .all(dim=1)
        )
        if not equal.any():
            staging.copy_(packed, non_blocking=staging.is_cuda)
            return
        hits, slots = offsets[equal], slots[equal]
        if self._ready is not None:
            stream = torch.cuda.current_stream(staging.device)
            stream.wait_event(self._ready)
            self._device_cache.record_stream(stream)
        staging.index_copy_(
            0,
            hits.to(staging.device),
            self._device_cache.index_select(0, slots.to(staging.device)),
        )
        if self._ready is not None:
            self._ready.record(stream)
        is_cold = torch.ones(pages.numel(), dtype=torch.bool, device="cpu")
        is_cold[hits] = False
        cold = is_cold.nonzero().flatten()
        if cold.numel():
            cold_packed = _gather_cpu_pages(packed, cold, staging)
            staging.index_copy_(
                0,
                cold.to(staging.device),
                cold_packed.to(staging.device, non_blocking=staging.is_cuda),
            )

    def remember(self, host_cache, pages, staging, hot_ids):
        """Refresh selected entries after the canonical host writes commit."""
        if hot_ids.numel() == 0:
            return
        if self._device_cache is None or self._device_cache.device != staging.device:
            shape = (self.capacity, *staging.shape[1:])
            self._device_cache = staging.new_empty(shape)
            self._snapshot = torch.empty(shape, dtype=host_cache.dtype, device="cpu")
            self._slots.clear()
            self._ready = torch.cuda.Event() if staging.is_cuda else None
        elif self._ready is not None:
            torch.cuda.current_stream(staging.device).wait_event(self._ready)
        # Keep the promoted set within the bound so no update below can
        # evict a slot already assigned by the same update.
        hot_ids = hot_ids[-self.capacity :]
        slots = []
        for page in hot_ids.tolist():
            if page in self._slots:
                slot = self._slots.pop(page)
            elif len(self._slots) < self.capacity:
                slot = len(self._slots)
            else:
                _, slot = self._slots.popitem(last=False)
            self._slots[page] = slot
            slots.append(slot)
        slot_ids = torch.tensor(slots, dtype=torch.int64, device="cpu")
        offsets = torch.searchsorted(pages, hot_ids).to(staging.device)
        if self._ready is not None:
            stream = torch.cuda.current_stream(staging.device)
            self._device_cache.record_stream(stream)
        self._device_cache.index_copy_(
            0, slot_ids.to(staging.device), staging.index_select(0, offsets)
        )
        self._snapshot.index_copy_(0, slot_ids, host_cache.index_select(0, hot_ids))
        if self._ready is not None:
            self._ready.record(stream)


def _gather_cpu_pages(host_cache, page_ids, out):
    packed = torch.empty(
        (page_ids.numel(), *out.shape[1:]),
        dtype=out.dtype,
        device="cpu",
        pin_memory=out.is_cuda,
    )
    torch.index_select(
        host_cache, 0, page_ids.to(device="cpu", dtype=torch.int64), out=packed
    )
    return packed


def gather_host_main_pages(
    host_cache: torch.Tensor, page_ids: torch.Tensor, out: torch.Tensor
) -> None:
    """Gather compact pages in host memory, then submit one H2D copy."""
    if host_cache.device.type != "cpu":
        raise ValueError("Main KV host staging requires a CPU cache")
    if out.shape[0] == 0:
        return
    packed = _gather_cpu_pages(host_cache, page_ids, out)
    out.copy_(packed, non_blocking=out.is_cuda)


def _selected_host_pages(block_table, selected, query_batch_ids):
    logical_pages = selected.flatten(start_dim=1).to(torch.int64)
    requests = query_batch_ids.to(torch.int64)[:, None]
    batch_size, width = block_table.shape
    valid = (
        (requests >= 0)
        & (requests < batch_size)
        & (logical_pages >= 0)
        & (logical_pages < width)
    )
    safe_requests = requests.clamp(0, batch_size - 1)
    safe_pages = logical_pages.clamp(0, width - 1)
    host_pages = block_table[safe_requests, safe_pages].to(torch.int64)
    table_offsets = (safe_requests * width + safe_pages).masked_fill(
        ~valid, batch_size * width
    )
    return host_pages.masked_fill(~valid, -1).flatten(), table_offsets.flatten()


_prefetch_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="main-kv")
# Accessed by the prefetch worker only.
_prefetch_streams: dict[torch.device, torch.cuda.Stream] = {}


class HostMainKVPrefetch:
    """One lookahead stage owned by its forward until consume or cancel."""

    def __init__(
        self,
        future: Future[tuple[_PreparedHostMainKV, torch.cuda.Event | None]],
        host_cache: torch.Tensor,
        hot_pages: HostMainKVHotPages | None,
    ):
        self._future: Future[tuple[_PreparedHostMainKV, torch.cuda.Event | None]] | None
        self._future = future
        self._host_cache = host_cache
        self._hot_pages = hot_pages

    @contextmanager
    def consume(self):
        future = self._future
        if future is None:
            raise RuntimeError("Main KV prefetch was already consumed or canceled")
        prepared, ready = future.result()
        if ready is not None:
            stream = torch.cuda.current_stream(prepared.frame.cache.device)
            stream.wait_event(ready)
            for tensor in prepared.frame:
                if tensor is not None:
                    tensor.record_stream(stream)
        self._future = None
        hot_pages = self._hot_pages
        with hot_pages.lock if hot_pages is not None else nullcontext():
            yield prepared.frame
            _commit_host_main_kv(self._host_cache, prepared, hot_pages)

    def cancel(self) -> None:
        future, self._future = self._future, None
        if future is None or future.cancel():
            return
        try:
            _, ready = future.result()
            if ready is not None:
                ready.synchronize()
        except Exception:
            # Preserve the exception that aborted the forward. The worker
            # drains its stream before propagating a preparation failure.
            return


def begin_host_main_kv(
    host_cache: torch.Tensor,
    write_slots: torch.Tensor,
    device: torch.device,
    *,
    block_table: torch.Tensor,
    selected: torch.Tensor,
    query_batch_ids: torch.Tensor,
    hot_pages: HostMainKVHotPages | None = None,
    query_positions: torch.Tensor | None = None,
    init_blocks: int = 1,
    local_blocks: int = 9,
) -> HostMainKVPrefetch:
    """Prepare the Main KV frame while the scheduler retains its page leases."""
    _validate_staging(
        host_cache, block_table, selected, query_batch_ids, hot_pages, query_positions
    )
    device = torch.device(device)
    selection_ready = None
    if device.type == "cuda":
        producer = torch.cuda.current_stream(device)
        device = producer.device
        selection_ready = producer.record_event()
    inference_mode = torch.is_inference_mode_enabled()
    grad_enabled = torch.is_grad_enabled()

    def prepare():
        if selection_ready is None:
            stream = None
        else:
            stream = _prefetch_streams.get(device)
            if stream is None:
                stream = _prefetch_streams[device] = torch.cuda.Stream(device=device)
        with (
            torch.inference_mode(inference_mode),
            torch.set_grad_enabled(grad_enabled),
            torch.cuda.stream(stream),
        ):
            try:
                if stream is not None:
                    stream.wait_event(selection_ready)
                    for tensor in (write_slots, block_table, selected, query_batch_ids, query_positions):
                        if tensor is not None and tensor.is_cuda:
                            tensor.record_stream(stream)
                with hot_pages.lock if hot_pages is not None else nullcontext():
                    prepared = _prepare_host_main_kv(
                        host_cache, write_slots, device, block_table, selected, query_batch_ids,
                        hot_pages, query_positions, init_blocks, local_blocks,
                    )
                return prepared, stream.record_event() if stream is not None else None
            except BaseException:
                if stream is not None:
                    stream.synchronize()
                raise

    return HostMainKVPrefetch(_prefetch_worker.submit(prepare), host_cache, hot_pages)


@contextmanager
def stage_host_main_kv(
    host_cache: torch.Tensor,
    write_slots: torch.Tensor,
    device: torch.device,
    *,
    block_table: torch.Tensor | None = None,
    selected: torch.Tensor | None = None,
    query_batch_ids: torch.Tensor | None = None,
    hot_pages: HostMainKVHotPages | None = None,
    query_positions: torch.Tensor | None = None,
    init_blocks: int = 1,
    local_blocks: int = 9,
):
    """Map only selected and writable pages to a CUDA workspace for one layer.

    The scheduler retains the physical page leases during the forward. Index
    K and logical selections stay in their original address spaces. A
    successful write frame commits dirty pages before releasing its leases.
    """
    _validate_staging(
        host_cache, block_table, selected, query_batch_ids, hot_pages, query_positions
    )
    with hot_pages.lock if hot_pages is not None else nullcontext():
        prepared = _prepare_host_main_kv(
            host_cache, write_slots, device, block_table, selected, query_batch_ids,
            hot_pages, query_positions, init_blocks, local_blocks,
        )
        yield prepared.frame
        _commit_host_main_kv(host_cache, prepared, hot_pages)


def _validate_staging(
    host_cache, block_table, selected, query_batch_ids, hot_pages, query_positions
):
    if (block_table is None) != (selected is None) or (
        block_table is None
    ) != (query_batch_ids is None):
        raise ValueError(
            "Main KV staging requires table, selections and request IDs together"
        )
    if hot_pages is not None and (block_table is None or query_positions is None):
        raise ValueError("Main KV hot residency requires attention selections and positions")
    if host_cache.device.type != "cpu":
        raise ValueError("Main KV host staging requires a CPU cache")


def _prepare_host_main_kv(
    host_cache, write_slots, device, block_table, selected, query_batch_ids,
    hot_pages, query_positions, init_blocks, local_blocks,
):
    n_writes = write_slots.numel()
    n_selected = 0
    if block_table is None:
        table_offsets = None
        packed_ids = write_slots.to(torch.int64).cpu()
    else:
        selected_pages, table_offsets = _selected_host_pages(
            block_table, selected, query_batch_ids
        )
        n_selected = selected_pages.numel()
        ids = [write_slots.to(torch.int64), selected_pages]
        if hot_pages is not None:
            logical = selected.flatten(start_dim=1)
            local_start = (query_positions // PAGE_SIZE + 1 - local_blocks).clamp_min(0)
            hot = (logical < init_blocks) | (logical >= local_start[:, None])
            ids.append(selected_pages.masked_fill(~hot.flatten(), -1))
        packed_ids = torch.cat(ids).cpu()

    host_slots = packed_ids[:n_writes]
    page_ids = packed_ids[: n_writes + n_selected].clone()
    page_ids[:n_writes] = host_slots // PAGE_SIZE
    live = page_ids >= 0
    pages, inverse = page_ids[live].unique(sorted=True, return_inverse=True)
    mapped = torch.full_like(page_ids, -1)
    mapped[live] = inverse
    write_pages = mapped[:n_writes]
    dirty = write_pages[write_pages >= 0].unique(sorted=True)
    mapped_slots = torch.where(
        write_pages >= 0, write_pages * PAGE_SIZE + host_slots.remainder(PAGE_SIZE), -1
    )
    mapped[:n_writes] = mapped_slots
    device_mapping = mapped.to(device)

    staging = torch.empty(
        (pages.numel(), *host_cache.shape[1:]), dtype=host_cache.dtype, device=device
    )
    if hot_pages is None:
        gather_host_main_pages(host_cache, pages, staging)
    else:
        hot_pages.load(host_cache, pages, staging)

    staged_table = None
    if block_table is not None:
        # Requests can select the same logical page in multiple query/head
        # rows. Reduce identical mappings and keep padded selections separate.
        flat = block_table.new_full((block_table.numel() + 1,), -1)
        flat.scatter_reduce_(
            0,
            table_offsets,
            device_mapping[n_writes:].to(block_table.dtype),
            reduce="amax",
        )
        staged_table = flat[:-1].view(block_table.shape)
    frame = HostMainKVFrame(
        staging, device_mapping[:n_writes].to(write_slots.dtype), staged_table
    )
    return _PreparedHostMainKV(frame, pages, dirty, packed_ids[n_writes + n_selected :])


def _commit_host_main_kv(host_cache, prepared, hot_pages):
    frame, pages, dirty, hot_ids = prepared
    staging = frame.cache
    device = staging.device
    if dirty.numel():
        dirty_staging = staging
        if dirty.numel() != staging.shape[0]:
            dirty_staging = staging.index_select(0, dirty.to(device))
        packed = torch.empty_like(
            dirty_staging, device="cpu", pin_memory=dirty_staging.is_cuda
        )
        packed.copy_(dirty_staging, non_blocking=dirty_staging.is_cuda)
        if dirty_staging.is_cuda:
            torch.cuda.current_stream(device).synchronize()
        host_cache.index_copy_(0, pages[dirty], packed)
    if hot_pages is not None:
        hot_ids = torch.cat((hot_ids[hot_ids >= 0], pages[dirty])).unique(sorted=True)
        try:
            hot_pages.remember(host_cache, pages, staging, hot_ids)
        except BaseException:
            hot_pages.clear()
            raise
