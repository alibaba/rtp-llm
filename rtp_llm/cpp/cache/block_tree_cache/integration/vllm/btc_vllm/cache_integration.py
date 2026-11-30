# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Engine-local bindings for BTC pages in the vLLM cache allocator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from block_tree_cache import PageState, Position
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from block_tree_cache import Plan, PlanPage

    from btc_vllm.scheduler import BtcScheduler


@dataclass
class BtcCacheBlocks(KVCacheBlocks):
    load_positions: tuple[tuple[int, ...], ...] | None = None
    join_positions: tuple[tuple[int, ...], ...] | None = None
    plan: Plan | None = None


class _BtcBoundRow(list[KVCacheBlock]):
    """Keep pending BTC bindings with the block table that owns them."""

    __slots__ = ("adopted",)

    def __init__(self, blocks: list[KVCacheBlock], first_pending: int) -> None:
        super().__init__(blocks)
        self.adopted = {
            pos: blocks[pos].block_id
            for pos in range(first_pending, len(blocks))
            if not blocks[pos].is_null
        }


@dataclass
class _Allocation:
    request_id: str
    bindings: BtcCacheBlocks | None
    num_loads: int
    required_blocks: int | None = None
    full_sequence_gate: bool = False


@dataclass
class _SplitLoad:
    primary_tokens: int
    device_tokens: int
    pages_by_frontier: dict[int, tuple[PlanPage, ...]]
    extra_pages: dict[Position, PlanPage]
    extra_blocks: dict[Position, KVCacheBlock] = field(default_factory=dict)
    primary_blocks: dict[Position, KVCacheBlock] = field(default_factory=dict)
    keys: tuple[bytes, ...] = ()
    ready_tokens: int | None = None

    @classmethod
    def from_plan(cls, plan: Plan) -> _SplitLoad:
        primary = {page.position for page in plan.pages}
        extra = {
            page.position: page
            for page in (*plan.host_pages, *plan.ready_pages)
            if page.position not in primary
        }
        return cls(
            plan.recoverable_tokens, plan.ready_tokens, {
                plan.ready_tokens: plan.ready_pages,
                plan.host_tokens: plan.host_pages,
                plan.recoverable_tokens: plan.pages,
            },
            extra,
        )


class BtcCacheIntegration:
    """Extend the cache objects owned by one BTC scheduler."""

    def __init__(self, manager: KVCacheManager, btc: BtcScheduler) -> None:
        self.manager = manager
        self.btc = btc
        self.coordinator = manager.coordinator
        self.pool = manager.block_pool
        self._allocation: _Allocation | None = None
        self._pending_events: set[int] = set()
        self._split_loads: dict[str, _SplitLoad] = {}

        self._allocate = manager.allocate_slots
        self._count = self.coordinator.get_num_blocks_to_allocate
        self._adopt = self.coordinator.allocate_new_computed_blocks
        self._cache = self.pool.cache_full_blocks
        self._remove = self.pool._remove_cached_block_hashes
        self._reset = self.pool.reset_prefix_cache

        # Only the objects created by this BTC engine get these hooks.
        vars(manager)["allocate_slots"] = self.allocate_slots
        vars(self.coordinator).update(
            get_num_blocks_to_allocate=self._count_slots,
            allocate_new_computed_blocks=self._adopt_slots,
        )
        vars(self.pool).update(
            cache_full_blocks=self._cache_full_blocks,
            _remove_cached_block_hashes=self._remove_hashes,
            reset_prefix_cache=self._reset_prefix_cache,
        )

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> KVCacheBlocks | None:
        """Keep vLLM's allocation flow and reclaim unreferenced BTC pages."""
        plan = (
            new_computed_blocks.plan
            if isinstance(new_computed_blocks, BtcCacheBlocks)
            else None
        )
        if plan is None:
            # vLLM can discard a local hit before allocating a replacement row.
            self.btc.abandon_admission(request.request_id)
        options = dict(
            num_new_computed_tokens=num_new_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_lookahead_tokens=num_lookahead_tokens,
            num_external_computed_tokens=num_external_computed_tokens,
            delay_cache_blocks=delay_cache_blocks,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=full_sequence_must_fit,
            reserved_blocks=reserved_blocks,
            has_scheduled_reqs=has_scheduled_reqs,
            skip_zeroing_group_ids=skip_zeroing_group_ids,
        )
        split = _SplitLoad.from_plan(plan) if plan is not None and plan.split_load else None
        result = None
        bound = False
        rid = request.request_id
        try:
            result = self._allocate_with_reclaim(request, num_new_tokens, options, split)
            if result is None and split is not None:
                assert plan is not None and delay_cache_blocks and not num_new_tokens
                local = self.btc.local_plan(request, plan)
                if local is None:
                    return None
                plan = local.plan
                assert plan is not None
                split = _SplitLoad.from_plan(plan)
                options.update(
                    new_computed_blocks=local,
                    num_new_computed_tokens=plan.ready_tokens,
                    num_external_computed_tokens=plan.recoverable_tokens - plan.ready_tokens,
                )
                # The original scheduler step still waits for the admitted transfer.
                # A zero-length fallback needs no row or physical blocks.
                if plan.recoverable_tokens:
                    result = self._allocate_with_reclaim(request, num_new_tokens, options, split)
                else:
                    self.manager.free(request)
                    result = self.manager.empty_kv_cache_blocks
            if result is None or plan is None:
                return result

            assert request.num_computed_tokens == 0, "BTC binds only admission rows"
            if split is not None:
                self._reserve_split(request, split)
            bound = self.btc.bind_allocated(request, plan)
            return result if bound else None
        finally:
            if plan is not None and not bound:
                try:
                    if split is not None:
                        self.abort_split(rid)
                    if result is not None or split is not None:
                        self.manager.free(request)
                finally:
                    self.btc.abandon_admission(rid, plan)

    def _allocate_with_reclaim(
        self, request: Request, num_new_tokens: int, options: dict, split: _SplitLoad | None,
    ) -> KVCacheBlocks | None:
        new_computed_blocks = options["new_computed_blocks"]
        bindings = (
            new_computed_blocks
            if isinstance(new_computed_blocks, BtcCacheBlocks)
            and (
                new_computed_blocks.load_positions or new_computed_blocks.join_positions
            )
            else None
        )
        num_loads = (
            sum(map(len, bindings.load_positions))
            if bindings is not None and bindings.load_positions is not None
            else 0
        )
        if split is not None:
            num_loads += sum(page.state == PageState.LOAD for page in split.extra_pages.values())
        protected = (
            {
                block.block_id
                for row in new_computed_blocks.blocks
                for block in row
                if not block.is_null
            }
            if new_computed_blocks is not None
            else set()
        )
        assert self._allocation is None, "BTC allocation must run on one scheduler"
        attempt = _Allocation(request.request_id, bindings, num_loads)
        self._allocation = attempt
        has_scheduled_reqs = options["has_scheduled_reqs"]
        reserved_blocks = options["reserved_blocks"]
        try:
            while True:
                attempt.required_blocks = None
                result = self._allocate(request, num_new_tokens, **options)
                required = attempt.required_blocks
                if result is not None:
                    return result
                if required is None:
                    return None
                if (
                    not attempt.full_sequence_gate
                    and required == 0
                    and num_new_tokens == 0
                    and bindings is not None
                    and bindings.join_positions is not None
                ):
                    # The full-sequence gate has passed, and this step only
                    # adopts existing slots. Headroom cannot affect the join.
                    return self._allocate(
                        request, num_new_tokens, **dict(options, reserved_blocks=0, has_scheduled_reqs=False)
                    )
                if has_scheduled_reqs and request.status in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    required += self.manager.watermark_blocks
                if not attempt.full_sequence_gate:
                    required += reserved_blocks
                if required >= self.pool.num_gpu_blocks:
                    # Includes the Mamba same-step admission sentinel.
                    return None
                free_before = self.pool.get_num_free_blocks()
                self.btc.reclaim(required, protected)
                if self.pool.get_num_free_blocks() <= free_before:
                    return None
        finally:
            self._allocation = None

    def _reserve_split(self, request: Request, split: _SplitLoad) -> None:
        rid = request.request_id
        assert rid not in self._split_loads, "BTC request already owns split-load targets"
        self._split_loads[rid] = split
        rows = self.manager.get_blocks(rid).blocks
        groups = self.coordinator.single_type_managers
        for page in split.pages_by_frontier[split.primary_tokens]:
            position = page.position
            group = position.group
            split.primary_blocks[position] = rows[group][position.end_token // groups[group].block_size - 1]
        split.keys = tuple(request.block_hashes[:split.primary_tokens // self.pool.hash_block_size])
        pending = []
        for position, page in split.extra_pages.items():
            if page.state == PageState.LOAD:
                pending.append(position)
                continue
            (device,) = page.pages
            block = self.btc.device_block(device)
            self.pool.touch([block])
            split.extra_blocks[position] = block
        if pending:
            targets = self.pool.get_new_blocks(len(pending))
            split.extra_blocks.update(zip(pending, targets, strict=True))

    def extra_load_targets(self, rid: str):
        split = self._split_loads[rid]
        return (
            (position, split.extra_blocks[position])
            for position, page in split.extra_pages.items() if page.state == PageState.LOAD
        )

    def note_ready(self, rid: str, tokens: int) -> bool:
        split = self._split_loads.get(rid)
        if split is None:
            return False
        assert split.ready_tokens is None and tokens in split.pages_by_frontier, (
            "BTC split load returned a duplicate or unexpected frontier"
        )
        split.ready_tokens = tokens
        return True

    def abort_split(self, rid: str) -> None:
        split = self._split_loads.pop(rid, None)
        if split is not None:
            self.pool.free_blocks(split.extra_blocks.values())

    def abort_all_splits(self) -> None:
        for rid in tuple(self._split_loads):
            self.abort_split(rid)

    def has_split_loads(self) -> bool:
        return bool(self._split_loads)

    def finish_split(self, request: Request) -> bool:
        rid = request.request_id
        split = self._split_loads.get(rid)
        if split is None:
            return True
        tokens = split.ready_tokens
        assert tokens is not None, "BTC split load has not reached a terminal frontier"
        verified = self._check_split_frontier(request, tokens, split)
        if not verified:
            tokens = 0
        elif tokens != split.primary_tokens:
            self._install_split_frontier(rid, tokens, split)
        self.abort_split(rid)
        request.num_computed_tokens = tokens
        if request.prefill_stats is not None and request.num_preemptions <= 0:
            device = min(tokens, split.device_tokens)
            request.prefill_stats.set(
                num_prompt_tokens=request.num_prompt_tokens,
                num_local_cached_tokens=device,
                num_external_cached_tokens=tokens - device,
            )
        return verified

    def _check_split_frontier(self, request: Request, tokens: int, split: _SplitLoad) -> bool:
        step = self.pool.hash_block_size
        if tuple(request.block_hashes[:tokens // step]) != split.keys[:tokens // step]:
            return False
        rows = self.manager.get_blocks(request.request_id).blocks
        groups = self.coordinator.single_type_managers
        for page in split.pages_by_frontier[tokens]:
            position = page.position
            group, end = position.group, position.end_token
            if position in split.extra_blocks:
                block = split.extra_blocks[position]
            else:
                row = rows[group]
                index = end // groups[group].block_size - 1
                if index >= len(row) or row[index] is not split.primary_blocks[position]:
                    return False
                block = row[index]
            if block.is_null or block.ref_cnt <= 0 or self.pool.blocks[block.block_id] is not block:
                return False
            if block.block_hash is not None:
                key = BlockHash(split.keys[end // step - 1])
                if (block.block_hash != make_block_hash_with_group_id(key, group)
                        or block.block_hash_num_tokens != end):
                    return False
        return True

    def _install_split_frontier(self, rid: str, tokens: int, split: _SplitLoad) -> None:
        groups = self.coordinator.single_type_managers
        next_rows = [[self.pool.null_block] * (tokens // manager.block_size) for manager in groups]
        first_pending = [len(row) for row in next_rows]
        previous = [manager.req_to_blocks[rid] for manager in groups]
        retained = [set() for _ in groups]
        for page in split.pages_by_frontier[tokens]:
            group, end = page.position.group, page.position.end_token
            position = end // groups[group].block_size - 1
            if page.position in split.extra_blocks:
                block = split.extra_blocks.pop(page.position)
            else:
                block = previous[group][position]
                retained[group].add(position)
            assert not block.is_null, "BTC selected a missing split-load block"
            next_rows[group][position] = block
            if page.state != PageState.READY:
                first_pending[group] = min(first_pending[group], position)

        for group, manager in enumerate(groups):
            row = next_rows[group]
            # Clear manager-owned checkpoint, retirement and lookahead bookkeeping.
            manager.pop_blocks_for_free(rid)
            if tokens:
                manager.req_to_blocks[rid] = _BtcBoundRow(row, first_pending[group])
                manager.num_cached_block[rid] = first_pending[group]
            old = previous[group]
            self.pool.free_blocks(
                old[pos] for pos in range(len(old) - 1, -1, -1)
                if pos not in retained[group] and not old[pos].is_null
            )

    def _count_slots(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        required = self._count(
            request_id,
            num_tokens,
            new_computed_blocks,
            num_encoder_tokens,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        attempt = self._allocation
        if attempt is not None:
            assert attempt.request_id == request_id
            required += attempt.num_loads
            attempt.required_blocks = required
            attempt.full_sequence_gate = apply_admission_cap
        return required

    def _adopt_slots(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        attempt = self._allocation
        bindings = attempt.bindings if attempt is not None else None
        if bindings is None:
            self._adopt(
                request_id,
                new_computed_blocks,
                num_local_computed_tokens,
                num_external_computed_tokens,
                skip_zeroing_group_ids,
            )
            return
        assert attempt is not None and attempt.request_id == request_id
        groups = self.coordinator.single_type_managers
        empty_positions = ((),) * len(groups)
        loads = (
            bindings.load_positions
            if bindings.load_positions is not None
            else empty_positions
        )
        joins = (
            bindings.join_positions
            if bindings.join_positions is not None
            else empty_positions
        )
        if len(new_computed_blocks) != len(groups) or not (
            len(loads) == len(joins) == len(groups)
        ):
            raise ValueError("BTC page bindings must have one row per cache group")

        end = num_local_computed_tokens + num_external_computed_tokens
        for group, manager in enumerate(groups):
            row = new_computed_blocks[group]
            pending = loads[group] + joins[group]
            skipped = max(0, manager.get_num_skipped_tokens(end)) // manager.block_size
            load_set = set(loads[group])
            if (
                end % manager.block_size
                or num_local_computed_tokens % manager.block_size
                or len(row) != end // manager.block_size
                or len(set(pending)) != len(pending)
                or any(pos < skipped or pos >= len(row) for pos in pending)
                or any(
                    block.is_null != (pos < skipped or pos in load_set)
                    for pos, block in enumerate(row)
                )
                or any(
                    not block.is_null
                    and (
                        not 0 <= block.block_id < self.pool.num_gpu_blocks
                        or self.pool.blocks[block.block_id] is not block
                    )
                    for block in row
                )
            ):
                raise ValueError(
                    f"Invalid BTC positional cache bindings for group {group}"
                )

        # The entire aligned prefix row is supplied. Let vLLM adopt every
        # group's existing blocks, then fill only the connector's LOAD holes.
        self._adopt(request_id, new_computed_blocks, end, 0)
        for group, manager in enumerate(groups):
            pending = loads[group] + joins[group]
            if not pending:
                continue
            row = manager.req_to_blocks[request_id]
            targets = self.pool.get_new_blocks(len(loads[group]))
            for position, target in zip(loads[group], targets):
                row[position] = target
            first = min(pending)
            manager.num_cached_block[request_id] = first
            manager.req_to_blocks[request_id] = _BtcBoundRow(row, first)

    def register_loaded_block(
        self,
        block_hash: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int,
    ) -> None:
        """Publish an HBM receipt and let the first waiter announce its event."""
        assert not block.is_null and block.ref_cnt > 0 and block.block_hash is None
        self.pool._insert_block_hash(block_hash, block, num_tokens)
        if self.pool.enable_kv_cache_events:
            self._pending_events.add(block.block_id)

    def _cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
    ) -> None:
        if not isinstance(blocks, _BtcBoundRow) or not blocks.adopted:
            self._cache(
                request,
                blocks,
                num_cached_blocks,
                num_full_blocks,
                block_size,
                kv_cache_group_id,
                block_mask,
            )
            return
        hashes = resolve_block_hashes(
            request.block_hashes, self.pool.hash_block_size, block_size
        )
        for pos in range(num_cached_blocks, num_full_blocks):
            block = blocks[pos]
            if block.is_null or (
                block_mask is not None and not block_mask[pos - num_cached_blocks]
            ):
                continue
            if (
                blocks.adopted.pop(pos, None) != block.block_id
                or block.block_hash is None
            ):
                self._cache(
                    request, blocks, pos, pos + 1, block_size, kv_cache_group_id
                )
                continue
            assert (
                block.block_hash
                == make_block_hash_with_group_id(hashes[pos], kv_cache_group_id)
                and block.block_hash_num_tokens == (pos + 1) * block_size
            ), "Adopted BTC page has a different prefix or endpoint"
            if block.block_id in self._pending_events:
                self._pending_events.remove(block.block_id)
                self.emit_cached_block_events(
                    request, 1, block_size, kv_cache_group_id, first_block=pos
                )

    def emit_cached_block_events(
        self,
        request: Request,
        num_cached_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        *,
        first_block: int,
    ) -> None:
        """Publish a contiguous run of cached pages at the actual token range."""
        if not self.pool.enable_kv_cache_events or not num_cached_blocks:
            return
        if first_block == 0:
            self.pool.emit_cached_block_events(
                request, num_cached_blocks, block_size, kv_cache_group_id
            )
            return
        hashes = resolve_block_hashes(
            request.block_hashes, self.pool.hash_block_size, block_size
        )
        stop = first_block + num_cached_blocks
        extra_keys_list = []
        mm_index = 0
        for pos in range(first_block, stop):
            extra_keys, mm_index = self.pool._generate_event_extra_keys(
                request, pos * block_size, (pos + 1) * block_size, mm_index
            )
            extra_keys_list.append(extra_keys)
        self.pool.kv_event_queue.append(
            self.pool._build_block_stored_event(
                request,
                block_hashes=[
                    maybe_convert_block_hash(hashes[pos])
                    for pos in range(first_block, stop)
                ],
                parent_block_hash=maybe_convert_block_hash(hashes[first_block - 1]),
                start_token_idx=first_block * block_size,
                end_token_idx=stop * block_size,
                block_size=block_size,
                kv_cache_group_id=kv_cache_group_id,
                extra_keys_list=extra_keys_list,
                lookahead_token_ids=(
                    [
                        self.pool._lookahead_token_ids(request, (pos + 1) * block_size)
                        for pos in range(first_block, stop)
                    ]
                    if self.pool.num_hash_lookahead_tokens
                    else None
                ),
            )
        )

    def _remove_hashes(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        self._pending_events.discard(block.block_id)
        if block.block_hash is not None:
            self.btc.invalidate(block.block_id)
        return self._remove(block)

    def _reset_prefix_cache(self) -> bool:
        self.btc.prepare_reset()
        if not self._reset():
            return False
        self._pending_events.clear()
        return True
