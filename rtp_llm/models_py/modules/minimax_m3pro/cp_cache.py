"""Rank-major read workspace for M3Pro's page-sharded CP prefill."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
)


from rtp_llm.models_py.modules.minimax_m3pro.index_cache import WINDOWS_PER_PAGE, WINDOW_KEY_BYTES
from rtp_llm.models_py.modules.minimax_m3pro.host_main_kv import gather_host_main_pages

def _plan_pages(prefixes, lengths, main_table, index_table, cp_size, cp_rank):
    """Plan one set of rendezvous rows for both cache groups.

    TP broadcasts the compact allocation tables from rank zero. A full CP
    stripe can therefore be shared by requests with the same pair of block
    IDs. Keep the last incomplete stripe private: its last page can receive
    fresh rows, and ranks past the end of the prefix have nothing to send.
    """
    prefix_rows = []
    shared_stripes = {}
    history = []
    tail_pages = 0
    reader_rows = []
    for req, (prefix, length) in enumerate(zip(prefixes, lengths)):
        prefix_pages = (prefix + PAGE_SIZE - 1) // PAGE_SIZE
        total_pages = (prefix + length + PAGE_SIZE - 1) // PAGE_SIZE
        row = []
        prefix_stripes = (prefix_pages + cp_size - 1) // cp_size
        if min(len(main_table[req]), len(index_table[req])) < prefix_stripes:
            raise RuntimeError("M3Pro sharded prefill has an incomplete prefix table")
        for block in range(prefix_stripes):
            main_id = main_table[req][block]
            index_id = index_table[req][block]
            if min(main_id, index_id) <= 0:
                raise RuntimeError("M3Pro sharded prefill has an unallocated prefix block")
            fully_cached = (block + 1) * cp_size * PAGE_SIZE <= prefix
            key = (main_id, index_id)
            stripe = shared_stripes.get(key) if fully_cached else None
            if stripe is None:
                stripe = len(history)
                owner_has_prefix = block * cp_size + cp_rank < prefix_pages
                history.append(key if owner_has_prefix else (0, 0))
                if fully_cached:
                    shared_stripes[key] = stripe
            row.append(stripe)
        reader_rows.append((row, prefix_pages, total_pages))
        prefix_rows.append(tail_pages)
        tail_pages += total_pages - prefix_pages

    history_count = len(history)
    history_pages = history_count * cp_size
    width = max(total_pages for _, _, total_pages in reader_rows)
    table = []
    for (stripes, prefix_pages, total_pages), tail_start in zip(reader_rows, prefix_rows):
        cached = [
            (page % cp_size) * history_count + stripes[page // cp_size]
            for page in range(prefix_pages)
        ]
        start = history_pages + tail_start
        table.extend(cached)
        table.extend(range(start, start + total_pages - prefix_pages))
        table.extend([-1] * (width - total_pages))
    return table, width, history, history_pages + tail_pages


@triton.jit
def _map_slots(
    positions, requests, main, index, reader, main_slots, index_slots, reader_slots,
    COUNT: tl.constexpr, PAGE: tl.constexpr, CP_SIZE: tl.constexpr, CP_RANK: tl.constexpr,
    MAIN_WIDTH: tl.constexpr, MAIN_STRIDE: tl.constexpr,
    INDEX_WIDTH: tl.constexpr, INDEX_STRIDE: tl.constexpr,
    READER_WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < COUNT
    req = tl.load(requests + row, live, 0)
    pos = tl.load(positions + row, live, 0)
    page = pos // PAGE
    offset = pos % PAGE
    block = page // CP_SIZE
    owned = live & (page % CP_SIZE == CP_RANK)
    main_id = tl.load(main + req * MAIN_STRIDE + block, owned & (block < MAIN_WIDTH), 0)
    index_id = tl.load(index + req * INDEX_STRIDE + block, owned & (block < INDEX_WIDTH), 0)
    reader_id = tl.load(reader + req * READER_WIDTH + page, live, 0)
    tl.store(main_slots + row, tl.where(main_id > 0, main_id * PAGE + offset, -1), live)
    tl.store(index_slots + row, tl.where(index_id > 0, index_id * PAGE + offset, -1), live)
    tl.store(reader_slots + row, reader_id * PAGE + offset, live)


@dataclass(frozen=True)
class M3ProShardedPrefillCache:
    block_table: torch.Tensor
    main_slots: torch.Tensor
    index_slots: torch.Tensor
    reader_slots: torch.Tensor
    main_cache: torch.Tensor
    index_cache: torch.Tensor
    history_ids: torch.Tensor
    main_send: torch.Tensor
    index_send: torch.Tensor
    history_pages: int

    @classmethod
    def build(cls, cp, positions, requests, main, index, main_host, index_host):
        prefixes = cp.prefix_lengths_host
        lengths = cp.input_lengths_global_host
        if prefixes is None or lengths is None:
            raise RuntimeError("M3Pro sharded prefill requires CPU prefix and input lengths")
        batch = len(lengths)
        if (
            len(prefixes) != batch
            or not isinstance(main_host, torch.Tensor)
            or not isinstance(index_host, torch.Tensor)
            or main_host.device.type not in ("cpu", "cuda")
            or index_host.device.type not in ("cpu", "cuda")
            or main_host.shape != main.shape
            or index_host.shape != index.shape
            or main.shape[0] != batch
            or index.shape[0] != batch
            or main.stride(1) != 1
            or index.stride(1) != 1
        ):
            raise RuntimeError("M3Pro sharded prefill requires compact CP block tables")
        # Device-input mode can publish the compact page tables on CUDA.
        # Keep the existing CPU tables on the host and copy only when needed.
        table, width, history, pages = _plan_pages(
            prefixes, lengths, main_host.cpu().tolist(), index_host.cpu().tolist(),
            cp.cp_size, cp.cp_rank,
        )
        local_pages = len(history)
        history_pages = local_pages * cp.cp_size
        # One pinned upload for the logical reader table and both packing lists.
        cpu_plan = torch.tensor(
            table + [b[0] for b in history] + [b[1] for b in history],
            dtype=torch.int32, pin_memory=True,
        )
        plan = cpu_plan.to(positions.device, non_blocking=True)
        block_table = plan[: batch * width].view(batch, width)
        history_ids = plan[batch * width :].view(2, local_pages)
        main_slots = torch.empty_like(positions, dtype=torch.int64)
        index_slots = torch.empty_like(main_slots)
        reader_slots = torch.empty_like(main_slots)
        if positions.numel():
            _map_slots[(triton.cdiv(positions.numel(), 128),)](
                positions, requests, main, index, block_table,
                main_slots, index_slots, reader_slots,
                COUNT=positions.numel(), PAGE=PAGE_SIZE, CP_SIZE=cp.cp_size,
                CP_RANK=cp.cp_rank, MAIN_WIDTH=main.shape[1], MAIN_STRIDE=main.stride(0),
                INDEX_WIDTH=index.shape[1], INDEX_STRIDE=index.stride(0),
                READER_WIDTH=width, BLOCK=128,
            )

        def allocate(page_count, entries, entry_bytes):
            return torch.empty(
                (page_count, entries, entry_bytes), dtype=torch.uint8, device=positions.device
            )

        return cls(
            block_table, main_slots, index_slots, reader_slots,
            allocate(pages, PAGE_SIZE, MAIN_ENTRY_BYTES),
            allocate(pages, WINDOWS_PER_PAGE, WINDOW_KEY_BYTES), history_ids,
            allocate(local_pages, PAGE_SIZE, MAIN_ENTRY_BYTES),
            allocate(local_pages, WINDOWS_PER_PAGE, WINDOW_KEY_BYTES),
            history_pages,
        )

    def _gather_history_async(self, cache, ids, send, receive):
        if not self.history_pages:
            return None
        if cache.device.type == "cpu":
            gather_host_main_pages(cache, ids, send)
        else:
            torch.index_select(cache, 0, ids, out=send)
        return torch.distributed.all_gather_into_tensor(
            receive[: self.history_pages], send, group=collective_torch._get_group(Group.TP),
            async_op=True,
        )

    def gather_main_history_async(self, cache):
        return self._gather_history_async(
            cache, self.history_ids[0], self.main_send, self.main_cache
        )

    def gather_index_history_async(self, cache):
        return self._gather_history_async(
            cache, self.history_ids[1], self.index_send, self.index_cache
        )
