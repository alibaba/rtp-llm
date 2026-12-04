from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Optional

import torch
import triton

from rtp_llm.models_py.modules.offload import policy as eviction
from rtp_llm.models_py.modules.offload.layout import (
    DEFAULT_MAX_FETCH_CTAS,
    PACED_MAX_FETCH_CTAS,
    PagedRowLayout,
)

if TYPE_CHECKING:
    from rtp_llm.ops import OffloadStorage


@dataclass(frozen=True)
class KVWrite:
    backing_ids: torch.Tensor
    planes: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class KVReadView:
    planes: tuple[torch.Tensor, ...]
    indices: torch.Tensor


class SparseOffloadRuntime:
    """One active selection; the engine serializes forwards and backing reuse."""

    def __init__(
        self,
        storages: tuple[OffloadStorage, ...],
        layout: PagedRowLayout | None = None,
        *,
        max_selected_rows: int | None = None,
        max_requests: int = 1,
        eviction_policy: str = "rr",
        owners: torch.Tensor | None = None,
        error: torch.Tensor | None = None,
        transfer_stream: torch.cuda.Stream | None = None,
        paced_fetch: bool = False,
    ):
        if not storages:
            raise ValueError("offload group must contain storage")
        first = storages[0]
        self.device = first.generations.device
        if (
            self.device.type != "cuda"
            or first.generations.dtype != torch.int64
            or first.generations.ndim != 1
            or not first.generations.is_contiguous()
        ):
            raise ValueError("generations must be contiguous CUDA int64[N]")
        if not first.resident_planes or first.resident_planes[0].ndim != 3:
            raise ValueError(
                "offload planes must be native paged pinned-host/CUDA tensors"
            )
        total = int(first.generations.shape[0])
        hbm = int(first.hbm_blocks)
        block = int(first.rows_per_block)
        page = int(first.resident_planes[0].shape[1])
        derived_capacity = int(first.resident_planes[0].shape[0]) * page - hbm * block
        maximum = (
            derived_capacity if max_selected_rows is None else int(max_selected_rows)
        )
        if not (
            2 <= hbm <= total
            and block > 0
            and page > 0
            and block % page == 0
            and maximum > 0
        ):
            raise ValueError("invalid offload storage geometry")
        capacity = (maximum + page - 1) // page * page
        if max(total * block, hbm * block + capacity) > torch.iinfo(torch.int32).max:
            raise ValueError("offload row address spaces must fit int32")
        for storage in storages:
            if (
                (int(storage.hbm_blocks), int(storage.rows_per_block)) != (hbm, block)
                or storage.generations.data_ptr() != first.generations.data_ptr()
                or storage.generations.device != self.device
            ):
                raise ValueError("group storages must share geometry and generations")
            if not storage.host_planes or len(storage.host_planes) != len(
                storage.resident_planes
            ):
                raise ValueError("offload storage plane count mismatch")
            for host, resident in zip(storage.host_planes, storage.resident_planes):
                if (
                    host.device.type != "cpu"
                    or not host.is_pinned()
                    or resident.device != self.device
                    or host.ndim != 3
                    or host.shape[2] == 0
                    or host.shape[1] != page
                    or host.shape[1:] != resident.shape[1:]
                    or host.dtype != resident.dtype
                    or host.shape[0] != (total - hbm) * block // page
                    or resident.shape[0] != (hbm * block + capacity) // page
                ):
                    raise ValueError(
                        "offload planes must be native paged pinned-host/CUDA tensors"
                    )
                for plane in (host, resident):
                    self._check_plane(plane)
        self.storages = storages
        self.paced_fetch = bool(paced_fetch)
        if layout is None:
            max_fetch_ctas = (
                PACED_MAX_FETCH_CTAS if self.paced_fetch else DEFAULT_MAX_FETCH_CTAS
            )
            layout = PagedRowLayout(max_fetch_ctas=max_fetch_ctas)
        self.layout = layout
        self.capacity = capacity
        self.maximum = maximum
        self.page_rows = page
        self.hbm_rows = hbm * block
        self.total_rows = total * block
        self.host_rows = (total - hbm) * block
        self.block_rows = block
        self.generations = first.generations
        host_table_rows = max(self.host_rows, 1)
        self.mapping = torch.full(
            (host_table_rows,), -1, dtype=torch.int32, device=self.device
        )
        if owners is None:
            self.owners = torch.full_like(self.mapping, 0x7FFFFFFF)
        else:
            if (
                owners.device != self.device
                or owners.dtype != torch.int32
                or owners.shape != (host_table_rows,)
                or not owners.is_contiguous()
            ):
                raise ValueError(
                    "shared offload owners must be contiguous CUDA int32[host_rows]"
                )
            self.owners = owners
        self.tags = torch.full((capacity,), -1, dtype=torch.int32, device=self.device)
        self.versions = torch.full(
            (capacity,), -1, dtype=torch.int64, device=self.device
        )
        self.protected = torch.zeros_like(self.versions)
        self.epoch = torch.ones((), dtype=torch.int64, device=self.device)
        self.policy = eviction_policy
        if self.policy not in ("rr", "lru"):
            raise ValueError("sparse_kv_offload_policy must be rr or lru")
        self.max_requests = int(max_requests)
        if self.max_requests <= 0 or maximum % self.max_requests:
            raise ValueError(
                "offload selection capacity must contain whole request quotas"
            )
        self.quota = maximum // self.max_requests
        self.clock = torch.zeros(
            (self.max_requests,), dtype=torch.int64, device=self.device
        )
        self._bound_keys = torch.zeros_like(self.clock)
        self._bound_generations = torch.full_like(self.clock, -1)
        self._seen_requests = torch.zeros_like(self.clock)
        self._kept_partitions = torch.zeros_like(self.clock)
        self._reset_partitions = torch.zeros_like(self.clock)
        self._request_parts = torch.empty(
            (self.max_requests,), dtype=torch.int32, device=self.device
        )
        self._first_requests = torch.empty_like(self._request_parts)
        self._pending_count = torch.zeros_like(self._request_parts)
        self._slots = torch.empty((maximum,), dtype=torch.int32, device=self.device)
        self._misses = torch.empty_like(self._slots)
        self._pending_positions = torch.empty_like(self._slots)
        # Share the counter allocation, avoiding another allocator-sized chunk.
        # Error is sticky across selections/replay; reset() explicitly clears it.
        # Device-side validation accumulates the ERROR_* bits from policy.py.
        if error is None:
            self._counts = torch.zeros((2,), dtype=torch.int32, device=self.device)
            self._miss_count, self.error = self._counts[0], self._counts[1]
        else:
            if (
                error.device != self.device
                or error.dtype != torch.int32
                or error.numel() != 1
            ):
                raise ValueError(
                    "shared offload error must be a scalar CUDA int32 tensor"
                )
            self._counts = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self._miss_count = self._counts[0]
            self.error = error.reshape(())
        if transfer_stream is None:
            self.transfer_stream = torch.cuda.Stream(device=self.device)
        else:
            if transfer_stream.device != self.device:
                raise ValueError("shared transfer_stream must match storage device")
            self.transfer_stream = transfer_stream
        self.ready = tuple(torch.cuda.Event() for _ in storages)
        self._kickoff = torch.cuda.Event()
        self._prefetch_kickoffs = tuple(torch.cuda.Event() for _ in storages)
        # Materialize event handles before capture; no work depends on these records.
        for event in (*self.ready, self._kickoff, *self._prefetch_kickoffs):
            event.record(torch.cuda.current_stream(self.device))
        self._started = False
        self._capturing = False
        self._indices = None
        self._pending_fetch_ids: torch.Tensor | None = None
        self._pending_fetch_n = 0
        self._next_fetch_index = len(storages)
        self._last_launched_index = -1

    def shared_error_tensor(self) -> Optional[torch.Tensor]:
        if (
            not self.error.is_cuda
            or self.error.dtype != torch.int32
            or self.error.numel() != 1
        ):
            return None
        return self.error.reshape(())

    @staticmethod
    def _check_plane(plane: torch.Tensor) -> None:
        span = 1
        for size, stride in sorted(
            zip(plane.shape, plane.stride()), key=lambda axis: axis[1]
        ):
            if stride <= 0 or (size > 1 and stride < span):
                raise ValueError("native KV plane axes overlap or have invalid strides")
            span += max(size - 1, 0) * stride

    def _check_ids(self, ids: torch.Tensor) -> None:
        if (
            ids.device != self.device
            or ids.dtype != torch.int32
            or not ids.is_contiguous()
        ):
            raise ValueError(
                "backing IDs must be contiguous int32 on the storage device"
            )

    def _launch_fetch(self, storage_index: int, *, wait_caller: bool) -> None:
        if wait_caller:
            caller = torch.cuda.current_stream(self.device)
            kickoff = self._prefetch_kickoffs[storage_index]
            kickoff.record(caller)
            self.transfer_stream.wait_event(kickoff)
        with torch.cuda.stream(self.transfer_stream):
            if (
                self._pending_fetch_n
                and self._pending_fetch_ids is not None
                and self._indices is not None
            ):
                self.layout.fetch(
                    self.storages[storage_index],
                    self._pending_fetch_ids,
                    self._indices,
                    self._misses,
                    self._miss_count,
                    self.error,
                )
            self.ready[storage_index].record(self.transfer_stream)
        self._last_launched_index = storage_index
        self._next_fetch_index = storage_index + 1

    def _ensure_launched(self, storage_index: int) -> None:
        if (
            not self._started
            or not self.paced_fetch
            or self._capturing != torch.cuda.is_current_stream_capturing()
        ):
            return
        while self._next_fetch_index <= storage_index and self._next_fetch_index < len(
            self.storages
        ):
            self._launch_fetch(self._next_fetch_index, wait_caller=True)

    def prefetch(self, storage_index: int) -> None:
        """Launch one deferred layer fetch on transfer_stream after caller work."""
        if (
            not self.paced_fetch
            or not self._started
            or self._capturing != torch.cuda.is_current_stream_capturing()
        ):
            return
        if storage_index < 0 or storage_index >= len(self.storages):
            return
        if self._next_fetch_index != storage_index:
            return
        self._launch_fetch(storage_index, wait_caller=True)

    def quiesce(self) -> None:
        """Join any in-flight paced fetch before a whole-GPU cooperative kernel."""
        if (
            not self.paced_fetch
            or not self._started
            or self._last_launched_index < 0
            or self._capturing != torch.cuda.is_current_stream_capturing()
        ):
            return
        torch.cuda.current_stream(self.device).wait_event(
            self.ready[self._last_launched_index]
        )

    def _wait(self, storage_index: int) -> None:
        if not 0 <= storage_index < len(self.storages):
            raise IndexError("offload storage index out of range")
        # A capture must only wait for events recorded in that capture. The
        # model resets between captures; graph replay includes its own drain.
        if (
            self._started
            and self._capturing == torch.cuda.is_current_stream_capturing()
        ):
            self._ensure_launched(storage_index)
            torch.cuda.current_stream(self.device).wait_event(self.ready[storage_index])

    def begin(
        self,
        backing_ids: torch.Tensor,
        *,
        request_keys: torch.Tensor,
        request_ids: torch.Tensor,
    ) -> None:
        """Deduplicate Host reads globally; evict only within the owning request.

        request_keys holds each request's first physical page ID. request_ids
        maps each query (the first selection dimension) to that request, also
        for ragged MTP verify/extend inputs. -1 selection entries are padding.
        """
        ids = backing_ids
        self._check_ids(ids)
        n = ids.numel()
        if n > self.maximum:
            raise ValueError("flattened selection exceeds max_selected_rows")
        if ids.ndim == 0:
            raise ValueError("offload selection must be at least 1D")
        queries = 1 if ids.ndim == 1 else ids.shape[0]
        width = max(n, 1) if ids.ndim == 1 else prod(ids.shape[1:])
        keys, query_requests = request_keys, request_ids
        if (
            keys.device != self.device
            or keys.dtype != torch.int32
            or keys.ndim != 1
            or not 0 < keys.numel() <= self.max_requests
            or keys.stride(0) <= 0
            or query_requests.device != self.device
            or query_requests.dtype != torch.int32
            or query_requests.ndim != 1
            or not query_requests.is_contiguous()
            or query_requests.numel() != queries
        ):
            raise ValueError("invalid offload request identity tensors")
        if width <= 0 and n > 0:
            raise ValueError("offload query selection width must be positive")
        requests, key_stride = keys.numel(), keys.stride(0)
        self.drain()
        compute = torch.cuda.current_stream(self.device)
        self._kickoff.record(compute)
        self.transfer_stream.wait_event(self._kickoff)
        indices = self._slots[:n].view(ids.shape)
        with torch.cuda.stream(self.transfer_stream):
            if n:
                grid = (triton.cdiv(n, 256),)
                eviction.mark_requests[(triton.cdiv(max(n, self.max_requests), 256),)](
                    ids,
                    query_requests,
                    self._seen_requests,
                    self.epoch,
                    self._pending_count,
                    self.error,
                    NUM_ROWS=n,
                    ROWS_PER_QUERY=width,
                    NUM_REQUESTS=requests,
                    MAX_REQUESTS=self.max_requests,
                    HBM_ROWS=self.hbm_rows,
                    TOTAL_ROWS=self.total_rows,
                    TILE_SIZE=256,
                )
                eviction.match_requests[(requests,)](
                    keys,
                    self.generations,
                    self._seen_requests,
                    self._bound_keys,
                    self._bound_generations,
                    self._request_parts,
                    self._first_requests,
                    self._kept_partitions,
                    self.epoch,
                    self.error,
                    NUM_REQUESTS=requests,
                    MAX_REQUESTS=self.max_requests,
                    KEY_STRIDE=key_stride,
                    ROWS_PER_PAGE=self.page_rows,
                    ROWS_PER_BLOCK=self.block_rows,
                    TOTAL_ROWS=self.total_rows,
                    TILE_SIZE=256,
                )
                eviction.assign_requests[(1,)](
                    keys,
                    self.generations,
                    self._bound_keys,
                    self._bound_generations,
                    self._request_parts,
                    self._first_requests,
                    self._kept_partitions,
                    self._reset_partitions,
                    self.epoch,
                    self.error,
                    NUM_REQUESTS=requests,
                    MAX_REQUESTS=self.max_requests,
                    KEY_STRIDE=key_stride,
                    ROWS_PER_PAGE=self.page_rows,
                    ROWS_PER_BLOCK=self.block_rows,
                    TOTAL_ROWS=self.total_rows,
                    TILE_SIZE=triton.next_power_of_2(self.max_requests),
                )
                eviction.reset_partitions[(self.max_requests,)](
                    self._reset_partitions,
                    self.epoch,
                    self.tags,
                    self.mapping,
                    self.versions,
                    self.protected,
                    self.clock,
                    self.error,
                    ROWS_PER_REQUEST=self.quota,
                    HBM_ROWS=self.hbm_rows,
                    TILE_SIZE=256,
                )
                eviction.protect[grid](
                    ids,
                    indices,
                    self.owners,
                    self.mapping,
                    self.protected,
                    self.epoch,
                    self._miss_count,
                    self.generations,
                    self.versions,
                    self.error,
                    TOTAL_ROWS=self.total_rows,
                    ROWS_PER_BLOCK=self.block_rows,
                    NUM_ROWS=n,
                    TILE_SIZE=256,
                    HBM_ROWS=self.hbm_rows,
                )
                eviction.collect_misses[grid](
                    ids,
                    indices,
                    self.owners,
                    self.mapping,
                    self._misses,
                    self._miss_count,
                    self.generations,
                    self.versions,
                    query_requests,
                    self._request_parts,
                    self._first_requests,
                    self._pending_positions,
                    self._pending_count,
                    self.error,
                    NUM_ROWS=n,
                    ROWS_PER_QUERY=width,
                    ROWS_PER_BLOCK=self.block_rows,
                    ROWS_PER_REQUEST=self.quota,
                    NUM_REQUESTS=requests,
                    HBM_ROWS=self.hbm_rows,
                    TILE_SIZE=256,
                )
                eviction.admit[(self.max_requests,)](
                    ids,
                    self._pending_positions,
                    self._pending_count,
                    self.mapping,
                    self.tags,
                    self.versions,
                    self.protected,
                    self.epoch,
                    self.clock,
                    self.generations,
                    self.error,
                    ROWS_PER_REQUEST=self.quota,
                    ROWS_PER_BLOCK=self.block_rows,
                    HBM_ROWS=self.hbm_rows,
                    LRU=self.policy == "lru",
                    TILE_SIZE=(
                        triton.next_power_of_2(self.quota)
                        if self.policy == "lru"
                        else 256
                    ),
                    num_warps=32 if self.policy == "lru" and self.quota >= 2048 else 4,
                )
                eviction.finish_admission[grid](
                    ids,
                    indices,
                    self.mapping,
                    self.owners,
                    self.epoch,
                    self.error,
                    NUM_ROWS=n,
                    HBM_ROWS=self.hbm_rows,
                    TILE_SIZE=256,
                )
            else:
                self._miss_count.zero_()
            if self.paced_fetch:
                if n:
                    self.layout.fetch(
                        self.storages[0],
                        ids,
                        indices,
                        self._misses,
                        self._miss_count,
                        self.error,
                    )
                self.ready[0].record(self.transfer_stream)
            else:
                for storage, ready in zip(self.storages, self.ready):
                    if n:
                        self.layout.fetch(
                            storage,
                            ids,
                            indices,
                            self._misses,
                            self._miss_count,
                            self.error,
                        )
                    ready.record(self.transfer_stream)
        ids.record_stream(self.transfer_stream)
        keys.record_stream(self.transfer_stream)
        query_requests.record_stream(self.transfer_stream)
        self._started = True
        self._capturing = torch.cuda.is_current_stream_capturing()
        self._indices = indices
        self._pending_fetch_ids = ids
        self._pending_fetch_n = n
        self._next_fetch_index = 1 if self.paced_fetch else len(self.storages)
        self._last_launched_index = 0 if self.paced_fetch else len(self.storages) - 1

    def write(self, storage_index: int, data: KVWrite) -> None:
        self._check_ids(data.backing_ids)
        if data.backing_ids.ndim != 1:
            raise ValueError("write backing IDs must have shape [W]")
        self._wait(storage_index)
        storage = self.storages[storage_index]
        n = data.backing_ids.numel()
        if len(data.planes) != len(storage.resident_planes):
            raise ValueError("write plane count mismatch")
        for values, resident in zip(data.planes, storage.resident_planes):
            if (
                values.device != self.device
                or values.dtype != resident.dtype
                or values.ndim != 2
                or values.shape != (n, resident.shape[2])
            ):
                raise ValueError("write planes must contain W native KV rows on CUDA")
            self._check_plane(values)
        if n:
            self.layout.store(
                storage,
                data.backing_ids,
                data.planes,
                self.mapping,
                self.generations,
                self.versions,
                self.error,
            )

    def acquire(self, storage_index: int) -> KVReadView:
        if self._indices is None:
            raise RuntimeError("begin must precede acquire")
        self._wait(storage_index)
        return KVReadView(
            self.storages[storage_index].resident_planes,
            self._indices,
        )

    def drain(self) -> None:
        if self._started:
            if self.paced_fetch and self._last_launched_index >= 0:
                self._wait(self._last_launched_index)
            else:
                self._wait(len(self.storages) - 1)
        self._pending_fetch_ids = None
        self._pending_fetch_n = 0

    def reset(self) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("reset must run outside graph capture")
        torch.cuda.current_stream(self.device).wait_stream(self.transfer_stream)
        self.error.zero_()
        self.mapping.fill_(-1)
        self.owners.fill_(0x7FFFFFFF)
        self.tags.fill_(-1)
        self.versions.fill_(-1)
        self.protected.zero_()
        self.epoch.fill_(1)
        self.clock.zero_()
        self._bound_keys.zero_()
        self._bound_generations.fill_(-1)
        self._seen_requests.zero_()
        self._kept_partitions.zero_()
        self._reset_partitions.zero_()
        self._pending_count.zero_()
        self._miss_count.zero_()
        self._indices = None
        self._started = False
        self._capturing = False
        self._pending_fetch_ids = None
        self._pending_fetch_n = 0
        self._next_fetch_index = len(self.storages)
        self._last_launched_index = -1
