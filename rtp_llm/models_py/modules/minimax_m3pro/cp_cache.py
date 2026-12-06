"""Rank-major read workspace for M3Pro's page-sharded CP prefill."""

from dataclasses import dataclass

import numpy as np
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

    Identical fully cached stripes share a reader entry across requests.
    Partial stripes stay private because they may also hold current tokens.
    """
    prefix_pages = (np.asarray(prefixes, dtype=np.int64) + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = (np.asarray(prefixes, dtype=np.int64) + lengths + PAGE_SIZE - 1) // PAGE_SIZE
    stripes = (prefix_pages + cp_size - 1) // cp_size
    stripe_columns = np.arange(int(stripes.max()))
    if min(main_table.shape[1], index_table.shape[1]) < stripe_columns.size:
        raise RuntimeError("M3Pro sharded prefill has an incomplete prefix table")
    rows, columns = np.nonzero(stripe_columns[None, :] < stripes[:, None])
    main_ids = main_table[rows, columns]
    index_ids = index_table[rows, columns]
    if np.any(main_ids <= 0) or np.any(index_ids <= 0):
        raise RuntimeError("M3Pro sharded prefill has an unallocated prefix block")

    offsets = np.empty((len(lengths), stripe_columns.size), dtype=np.int32)
    if len(lengths) == 1:
        # Each stripe belongs to this single request. Its block table has
        # distinct allocated rows, so no cross-request alias check is needed.
        first = columns
        offsets[0] = columns
    else:
        complete = (columns + 1) * cp_size * PAGE_SIZE <= np.asarray(prefixes)[rows]
        # A unique third key prevents aliasing incomplete stripes. Preserve
        # first-occurrence ordering so all ranks agree on the gather layout.
        private_key = np.where(complete, 0, np.arange(rows.size) + 1)
        keys = np.stack((main_ids, index_ids, private_key), axis=-1)
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)
        first = first[order]
        stripe_ids = np.empty_like(order)
        stripe_ids[order] = np.arange(order.size)
        offsets[rows, columns] = stripe_ids[inverse.reshape(-1)]

    local_pages = first.size
    history_pages = local_pages * cp_size
    owner_has_prefix = columns[first] * cp_size + cp_rank < prefix_pages[rows[first]]
    history = np.stack(
        (np.where(owner_has_prefix, main_ids[first], 0),
         np.where(owner_has_prefix, index_ids[first], 0))
    )
    width = int(total_pages.max())
    table = np.full((len(lengths), width), -1, dtype=np.int32)
    all_columns = np.arange(width)
    tail_start = history_pages
    for req, (prefix, total) in enumerate(zip(prefix_pages, total_pages)):
        cached = all_columns[:prefix]
        table[req, :prefix] = (cached % cp_size) * local_pages + offsets[req, cached // cp_size]
        tail_count = int(total - prefix)
        table[req, prefix:total] = tail_start + all_columns[:tail_count]
        tail_start += tail_count
    return table, history, tail_start


# Query count and table dimensions vary with each CP chunk. Keep them runtime
# scalars so a new suffix length or a wider history does not compile a new kernel.
@triton.jit(do_not_specialize=[
    "COUNT", "MAIN_WIDTH", "MAIN_STRIDE", "INDEX_WIDTH", "INDEX_STRIDE", "READER_WIDTH",
])
def _map_slots(
    positions, requests, main, index, reader, main_slots, index_slots, reader_slots,
    COUNT, PAGE: tl.constexpr, CP_SIZE: tl.constexpr, CP_RANK: tl.constexpr,
    MAIN_WIDTH, MAIN_STRIDE, INDEX_WIDTH, INDEX_STRIDE,
    READER_WIDTH, BLOCK: tl.constexpr,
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
        # Only read the compact prefix columns. The engine normally supplies
        # these tables on CPU; device-input mode needs one bounded copy per group.
        stripe_tokens = cp.cp_size * PAGE_SIZE
        prefix_columns = (max(prefixes) + stripe_tokens - 1) // stripe_tokens
        table, history, pages = _plan_pages(
            prefixes, lengths,
            main_host[:, :prefix_columns].cpu().numpy(),
            index_host[:, :prefix_columns].cpu().numpy(),
            cp.cp_size, cp.cp_rank,
        )
        local_pages = history.shape[1]
        history_pages = local_pages * cp.cp_size
        width = table.shape[1]
        # Put the reader table and both packing lists in one pinned upload.
        cpu_plan = torch.empty(table.size + history.size, dtype=torch.int32, pin_memory=True)
        cpu_plan[:table.size].view(table.shape).copy_(torch.from_numpy(table))
        cpu_plan[table.size:].view(history.shape).copy_(torch.from_numpy(history))
        plan = cpu_plan.to(positions.device, non_blocking=True)
        block_table = plan[:table.size].view(batch, width)
        history_ids = plan[table.size:].view(2, local_pages)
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
