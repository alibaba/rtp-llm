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

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, call, patch

import pytest

from btc_vllm.cache_integration import BtcCacheBlocks, BtcCacheIntegration
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

from btc_vllm.connector import BtcTpuConnector
from btc_vllm.scheduler_adapter import BtcSchedulerAdapter

if TYPE_CHECKING:
    from block_tree_cache import Plan


@dataclass
class _Request:
    request_id: str
    num_computed_tokens: int = 16
    num_in_flight_tokens: int = 8
    num_stale_output_tokens: int = 0

    def is_finished(self) -> bool:
        return False


def test_btc_output_publication_respects_committed_pages_and_stop_order():
    events = []
    requests = {
        request_id: _Request(request_id)
        for request_id in ("stream", "continuing", "stale", "failed", "invalid")
    }
    requests["stale"].num_stale_output_tokens = 4

    def prepare(output, protected):
        assert protected == {9}
        events.append("receipts")
        output.failed_recving.add("failed")
        return output

    def stop(request):
        events.append("stopped")
        request.num_computed_tokens = 0  # A streaming stop moves the frontier.
        return False

    def update(step, output):
        assert output.kv_connector_output.failed_recving == {"failed"}
        invalid = scheduler._handle_invalid_blocks(
            output.kv_connector_output.invalid_block_ids, step.num_scheduled_tokens
        )
        for request_id, tokens in step.num_scheduled_tokens.items():
            request = requests[request_id]
            request.num_in_flight_tokens -= tokens
            request.num_stale_output_tokens = max(
                0, request.num_stale_output_tokens - tokens
            )
            if request_id not in invalid and request_id == "stream":
                scheduler._handle_stopped_request(request)
        return {}

    scheduler = SimpleNamespace(
        requests=requests,
        update_from_output=update,
        _handle_stopped_request=stop,
        _handle_invalid_blocks=lambda *_: {"invalid"},
        _update_waiting_for_remote_kv=lambda _: None,
    )
    connector = SimpleNamespace(
        early_receipts=None,
        prepare_scheduler_output=prepare,
        publish_computed_gpu_blocks=lambda req, end: events.append(
            (req.request_id, end)
        ),
        balance_device=lambda protected: events.append(("balance", protected)),
    )
    BtcSchedulerAdapter(cast(Scheduler, scheduler), cast(BtcTpuConnector, connector))
    step = SchedulerOutput.make_empty()
    step.new_block_ids_to_zero = [9]
    step.num_scheduled_tokens = dict.fromkeys(requests, 4)
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            [], {}, kv_connector_output=KVConnectorOutput(invalid_block_ids={1})
        ),
    )

    assert events == ["receipts", ("stream", 12), "stopped", ("continuing", 12), ("balance", {9})]
    assert requests["stale"].num_stale_output_tokens == 0


def test_btc_load_publication_uses_cached_frontier_before_replay_trim():
    publications = []
    request = _Request("load", num_in_flight_tokens=0)

    def finish_load(req):
        req.num_computed_tokens -= 1

    scheduler = SimpleNamespace(
        update_from_output=lambda *_: {},
        _handle_stopped_request=lambda _: False,
        _handle_invalid_blocks=lambda *_: set(),
        _update_waiting_for_remote_kv=finish_load,
        failed_recving_kv_req_ids=set(),
    )
    connector = SimpleNamespace(
        early_receipts=None,
        finish_waiting_load=lambda _: True,
        publish_computed_gpu_blocks=lambda _req, end: publications.append(end),
    )
    BtcSchedulerAdapter(cast(Scheduler, scheduler), cast(BtcTpuConnector, connector))
    scheduler._update_waiting_for_remote_kv(request)
    assert publications == [16]
    assert request.num_computed_tokens == 15

    scheduler.failed_recving_kv_req_ids.add("load")
    scheduler._update_waiting_for_remote_kv(request)
    assert publications == [16]


def test_invalidated_split_uses_vllm_failed_receive_path():
    request = _Request("stale-split", num_computed_tokens=24)
    failures = set()
    publications = []

    def finish_load(req):
        assert req.num_computed_tokens == 0
        failures.remove(req.request_id)

    def reject_split(req):
        req.num_computed_tokens = 0
        return False

    scheduler = SimpleNamespace(
        update_from_output=lambda *_: {}, _handle_stopped_request=lambda _: False,
        _handle_invalid_blocks=lambda *_: set(), _update_waiting_for_remote_kv=finish_load,
        failed_recving_kv_req_ids=failures,
    )
    connector = SimpleNamespace(
        early_receipts=None,
        finish_waiting_load=reject_split,
        publish_computed_gpu_blocks=lambda _req, end: publications.append(end),
    )
    BtcSchedulerAdapter(cast(Scheduler, scheduler), cast(BtcTpuConnector, connector))
    scheduler._update_waiting_for_remote_kv(request)
    assert not failures and not publications


def test_stale_plan_returns_entire_provisional_request_row():
    request = _Request("retry", num_computed_tokens=0)
    pending = BtcCacheBlocks(((),), plan=cast("Plan", SimpleNamespace(split_load=False)))
    released = []
    native_calls = []
    adapter = object.__new__(BtcCacheIntegration)
    adapter._allocation = None
    adapter._allocate = lambda *_args, **_kwargs: BtcCacheBlocks(((),))
    adapter.manager = SimpleNamespace(free=released.append)

    def reject_binding(req, plan):
        native_calls.append((req, plan))
        return False

    adapter.btc = SimpleNamespace(
        bind_allocated=reject_binding, abandon_admission=Mock(),
    )
    assert adapter.allocate_slots(request, 0, new_computed_blocks=pending) is None
    assert native_calls == [(request, pending.plan)]
    assert released == [request]
    assert adapter._allocation is None

    def fail_binding(_req, _plan):
        raise RuntimeError("native bind failed")

    adapter.btc.bind_allocated = fail_binding
    try:
        adapter.allocate_slots(request, 0, new_computed_blocks=pending)
    except RuntimeError as error:
        assert str(error) == "native bind failed"
    else:
        raise AssertionError("BTC must propagate a native binding error")
    assert released == [request, request]
    assert adapter.btc.abandon_admission.call_args_list == [
        call(request.request_id, pending.plan), call(request.request_id, pending.plan),
    ]
    assert adapter._allocation is None


def test_allocation_shortage_abandons_even_an_empty_claimed_plan():
    request = _Request("shortage", num_computed_tokens=0)
    blocks = BtcCacheBlocks(((),), plan=cast("Plan", SimpleNamespace(split_load=False)))
    adapter = object.__new__(BtcCacheIntegration)
    adapter._allocation = None
    adapter._allocate = Mock(return_value=None)
    adapter.manager = SimpleNamespace(free=Mock())
    adapter.btc = Mock()

    assert adapter.allocate_slots(request, 1, new_computed_blocks=blocks) is None
    adapter.btc.abandon_admission.assert_called_once_with(request.request_id, blocks.plan)
    adapter.btc.bind_allocated.assert_not_called()
    adapter.manager.free.assert_not_called()
    assert adapter._allocation is None

    # vLLM can discard a cache hit before allocating a normal row.
    adapter.btc.reset_mock()
    assert adapter.allocate_slots(request, 1) is None
    adapter.btc.abandon_admission.assert_called_once_with(request.request_id)
    adapter.btc.bind_allocated.assert_not_called()


def _admission_scheduler():
    from btc_vllm.scheduler import BtcScheduler

    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={}),
        model_config=SimpleNamespace(model="fixture"),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    scheduler = BtcScheduler(config)
    scheduler._native = Mock()
    scheduler._remote = Mock()
    scheduler.cache = Mock()
    scheduler.step = 8
    scheduler.group_sizes = (8,)
    scheduler.manager = SimpleNamespace(
        empty_kv_cache_blocks=BtcCacheBlocks(((),)),
        prefix_cache_lookup_enabled=lambda _: True,
        get_blocks=lambda _: BtcCacheBlocks(((),)),
    )
    scheduler.pool = SimpleNamespace(
        enable_kv_cache_events=False,
        null_block=SimpleNamespace(is_null=True),
        blocks=[None, SimpleNamespace(block_id=1, is_null=False)],
    )
    return scheduler


def test_pending_admission_polls_until_claim_and_reuses_selected_pages():
    from block_tree_cache import Limits, Page, PageState, Position, Status

    scheduler = _admission_scheduler()
    hold = scheduler._holds[1] = Page(0, 1, 5, 5)
    native = scheduler.native
    plan = SimpleNamespace(
        ready_tokens=8, host_tokens=16, recoverable_tokens=16, split_load=False, close=Mock(),
        pages=(SimpleNamespace(position=Position(0, 8), state=PageState.READY, pages=(hold,)),
               SimpleNamespace(position=Position(0, 16), state=PageState.LOAD, pages=())),
    )
    native.match.return_value = None
    native.poll_match.side_effect = [None, plan]
    request = SimpleNamespace(
        request_id="one", block_hashes=[b"a", b"b"], num_tokens=17,
        kv_transfer_params={"max_load_tokens": 8},
    )

    for _ in range(2):
        assert scheduler.match(request, None) == (scheduler.manager.empty_kv_cache_blocks, 0)
        assert scheduler.external(request) == (None, False)
    blocks, ready = scheduler.match(request, None)
    assert ready == 8
    assert blocks.blocks[0][0] is scheduler.pool.blocks[1]
    assert scheduler._selected_device_slots() == {1}
    assert scheduler.external(request) == (8, True)
    assert scheduler.match(request, None)[0] is blocks
    native.match.assert_called_once_with(
        1, (b"a", b"b"), Limits(16, max_load_tokens=8), overlap_loads=True,
    )
    assert native.poll_match.call_args_list == [call(1), call(1)]
    scheduler.finish_request("one")
    native.cancel.assert_called_once_with(1)
    plan.close.assert_called_once()
    assert scheduler._selected_device_slots() == set()
    assert scheduler.external(request) == (0, False)


@pytest.mark.parametrize("retry_initial", [True, False])
def test_admission_retry_is_abandoned_and_changed_input_gets_a_new_id(retry_initial):
    from block_tree_cache import Error, Status

    scheduler = _admission_scheduler()
    native = scheduler.native
    native.match.side_effect = [Error(Status.RETRY, "stale") if retry_initial else None, None, None]
    native.poll_match.side_effect = Error(Status.RETRY, "stale")
    request = SimpleNamespace(
        request_id="retry", block_hashes=[b"a"], num_tokens=9, kv_transfer_params={},
    )
    empty = scheduler.manager.empty_kv_cache_blocks
    assert scheduler.match(request, None) == (empty, 0)
    if not retry_initial:
        assert scheduler.external(request) == (None, False)
        assert scheduler.match(request, None) == (empty, 0)
    assert scheduler.external(request) == (0, False)
    assert scheduler.match(request, None) == (empty, 0)
    request.block_hashes[0] = b"b"
    assert scheduler.match(request, None) == (empty, 0)
    assert [(entry.args[0], entry.args[1]) for entry in native.match.call_args_list] == [
        (1, (b"a",)), (2, (b"a",)), (3, (b"b",)),
    ]
    assert native.cancel.call_args_list == [call(1), call(2)]


@pytest.mark.parametrize("has_remote,cap", [(False, None), (True, 0)])
def test_binding_a_local_admission_does_not_cancel_the_native_request(has_remote, cap):
    from block_tree_cache import Limits, Status

    scheduler = _admission_scheduler()
    if not has_remote:
        scheduler._remote = None
    native = scheduler.native
    plan = SimpleNamespace(ready_tokens=0, host_tokens=0, recoverable_tokens=0, pages=(), split_load=False, close=Mock())
    native.match.return_value = plan
    native.bind.return_value = Status.OK
    request = SimpleNamespace(
        request_id="local", block_hashes=[b"a"], num_tokens=9,
        kv_transfer_params={} if cap is None else {"max_load_tokens": cap},
    )
    blocks, ready = scheduler.match(request, None)
    assert ready == 0
    assert scheduler.match(request, None)[0] is blocks
    assert scheduler.bind_allocated(request, blocks.plan)
    scheduler.allocated(request, blocks, 0)
    native.match.assert_called_once_with(
        1, (b"a",), Limits(8, allow_remote=False, max_load_tokens=cap), overlap_loads=False,
    )
    native.poll_match.assert_not_called()
    native.bind.assert_called_once_with(plan, [])
    native.cancel.assert_not_called()
    plan.close.assert_called_once()


@pytest.mark.parametrize("frontier", [8, 16, 24, None])
def test_split_binds_the_union_once_and_installs_the_actual_group_rows(frontier):
    from block_tree_cache import PageState, PlanPage, Position, Status
    from btc_vllm.cache_integration import _SplitLoad
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.metrics.stats import PrefillStats

    scheduler = _admission_scheduler()
    scheduler.group_sizes = (8, 8, 8)
    pool = scheduler.pool = BlockPool(20, enable_caching=True, hash_block_size=8)
    null = pool.null_block
    full_d, linear_d, swa_d = pool.get_new_blocks(3)
    device = [
        PlanPage(Position(group, 8), PageState.READY, (scheduler._hold(block.block_id),), 0)
        for group, block in enumerate((full_d, linear_d, swa_d))
    ]
    full_h, linear_h, swa_h = (
        PlanPage(Position(group, 16), PageState.LOAD, (), 0) for group in range(3)
    )
    full_r, linear_r, swa_r = (
        PlanPage(Position(group, 24), PageState.LOAD, (), 0) for group in range(3)
    )
    base = SimpleNamespace(
        split_load=True, ready_tokens=8, host_tokens=16, recoverable_tokens=24,
        ready_pages=tuple(device),
        host_pages=(device[0], full_h, linear_h, device[2], swa_h),
        pages=(device[0], full_h, full_r, linear_r, swa_h, swa_r), close=Mock(),
    )
    scheduler._native.match.return_value = base
    scheduler._native.bind.return_value = Status.WAITING
    request = SimpleNamespace(
        request_id="mixed", num_prompt_tokens=25, num_tokens=25, block_hashes=(b"a", b"b", b"c"),
        kv_transfer_params={}, num_computed_tokens=0, num_preemptions=0, prefill_stats=PrefillStats(),
    )
    rid = request.request_id
    groups = []
    for _ in range(3):
        rows, counts = {}, {}

        def forget(key, rows=rows, counts=counts):
            counts.pop(key)
            return rows.pop(key)

        groups.append(SimpleNamespace(
            block_size=8, req_to_blocks=rows, num_cached_block=counts,
            pop_blocks_for_free=Mock(side_effect=forget),
        ))
    manager = scheduler.manager
    manager.get_blocks = lambda _: BtcCacheBlocks(tuple(group.req_to_blocks.get(rid, []) for group in groups))
    adapter = scheduler.cache = object.__new__(BtcCacheIntegration)
    adapter.manager, adapter.btc, adapter.pool = manager, scheduler, pool
    adapter.coordinator = SimpleNamespace(single_type_managers=groups)
    adapter._split_loads = {}
    blocks, d = scheduler.match(request, None)
    assert d == 8 and blocks.plan is base
    assert scheduler.native.match.call_args.kwargs == {"overlap_loads": True}
    assert scheduler._selected_device_slots() == {full_d.block_id, linear_d.block_id, swa_d.block_id}

    pool.touch([full_d])
    fh, fr, lr, sh, sr = pool.get_new_blocks(5)
    for group, row in zip(groups, ([full_d, fh, fr], [null, null, lr], [null, sh, sr]), strict=True):
        group.req_to_blocks[rid] = row
        group.num_cached_block[rid] = 0
    split = _SplitLoad.from_plan(base)
    adapter._reserve_split(request, split)
    lh = split.extra_blocks[linear_h.position]
    assert scheduler.bind_allocated(request, base)
    _, bindings = scheduler.native.bind.call_args.args
    assert [entry.position for entry in bindings] == [
        page.position for page in (full_h, full_r, linear_r, swa_h, swa_r, linear_h)
    ]
    assert len({entry.pages[0].slot for entry in bindings}) == 6
    base.close.assert_called_once()
    assert lh.ref_cnt == 2  # One vLLM reference, one native transfer hold.
    scheduler._release(scheduler._holds[lh.block_id])
    assert lh.ref_cnt == 1  # A valid duplicate need not become the native catalog's preferred page.

    request.num_computed_tokens = 24
    request.prefill_stats.set(num_prompt_tokens=25, num_local_cached_tokens=8, num_external_cached_tokens=16)
    with pytest.raises(AssertionError, match="terminal frontier"):
        adapter.finish_split(request)
    assert adapter.note_ready(rid, frontier if frontier is not None else 16)
    if frontier is None:
        request.block_hashes = (b"revised", b"b", b"c")
        assert not scheduler.finish_waiting_load(request)
        scheduler.native.cancel.assert_called_once_with(1)
        assert request.num_computed_tokens == request.prefill_stats.num_cached_tokens == 0
        assert rid in scheduler._bypass and not adapter.has_split_loads()
        assert all(not group.pop_blocks_for_free.called for group in groups)
        return
    assert adapter.finish_split(request)
    expected = {
        8: ([full_d], [linear_d], [swa_d]),
        16: ([full_d, fh], [null, lh], [swa_d, sh]),
        24: ([full_d, fh, fr], [null, null, lr], [null, sh, sr]),
    }[frontier]
    assert manager.get_blocks(rid).blocks == expected
    assert [group.pop_blocks_for_free.call_count for group in groups] == [int(frontier < 24)] * 3
    assert request.num_computed_tokens == request.prefill_stats.num_cached_tokens == frontier
    assert request.prefill_stats.num_external_cached_tokens == frontier - 8
    assert lh.ref_cnt == int(frontier == 16)
    assert not adapter.has_split_loads()


@pytest.mark.parametrize("shorter_fits", [True, False])
def test_split_allocation_shortage_retries_the_same_admission_at_host_frontier(shorter_fits):
    request = _Request("short", num_computed_tokens=0)
    fields = dict(ready_tokens=8, host_tokens=16, ready_pages=(), host_pages=(), pages=())
    offered = BtcCacheBlocks(((),), plan=SimpleNamespace(split_load=True, recoverable_tokens=24, **fields))
    shorter = BtcCacheBlocks(((),), plan=SimpleNamespace(split_load=False, recoverable_tokens=16, **fields))
    adapter = object.__new__(BtcCacheIntegration)
    adapter._allocate_with_reclaim = Mock(side_effect=[None, shorter if shorter_fits else None])
    adapter.manager = SimpleNamespace(free=Mock())
    adapter.btc = SimpleNamespace(
        local_plan=Mock(return_value=shorter), bind_allocated=Mock(return_value=True),
        abandon_admission=Mock(),
    )
    adapter._reserve_split, adapter.abort_split = Mock(), Mock()

    result = adapter.allocate_slots(
        request, 0, num_new_computed_tokens=8, new_computed_blocks=offered,
        num_external_computed_tokens=16, delay_cache_blocks=True,
    )
    assert result is (shorter if shorter_fits else None)
    adapter.btc.local_plan.assert_called_once_with(request, offered.plan)
    options = adapter._allocate_with_reclaim.call_args.args[2]
    assert options["new_computed_blocks"] is shorter and options["num_external_computed_tokens"] == 8
    if shorter_fits:
        adapter.btc.bind_allocated.assert_called_once_with(request, shorter.plan)
        adapter.btc.abandon_admission.assert_not_called()
    else:
        adapter.btc.bind_allocated.assert_not_called()
        adapter.btc.abandon_admission.assert_called_once_with(request.request_id, shorter.plan)
        adapter.manager.free.assert_called_once_with(request)


def test_split_shortage_binds_empty_fallback_so_native_can_wake_the_waiter():
    request = _Request("empty", num_computed_tokens=0)
    fields = dict(ready_tokens=0, host_tokens=0, ready_pages=(), host_pages=(), pages=())
    offered = BtcCacheBlocks(((),), plan=SimpleNamespace(split_load=True, recoverable_tokens=8, **fields))
    shorter = BtcCacheBlocks(((),), plan=SimpleNamespace(split_load=False, recoverable_tokens=0, **fields))
    empty = BtcCacheBlocks(((),))
    adapter = object.__new__(BtcCacheIntegration)
    adapter._allocate_with_reclaim = Mock(return_value=None)
    adapter.manager = SimpleNamespace(free=Mock(), empty_kv_cache_blocks=empty)
    adapter.btc = SimpleNamespace(
        local_plan=Mock(return_value=shorter), bind_allocated=Mock(return_value=True),
    )
    adapter._reserve_split = Mock()

    assert adapter.allocate_slots(
        request, 0, new_computed_blocks=offered, num_external_computed_tokens=8,
        delay_cache_blocks=True,
    ) is empty
    adapter._allocate_with_reclaim.assert_called_once()
    adapter.btc.bind_allocated.assert_called_once_with(request, shorter.plan)
    adapter.manager.free.assert_called_once_with(request)


def test_ordinary_scheduler_uses_no_optional_btc_imports():
    from vllm_torchtpu.distributed.kv_transfer.btc.scheduler_adapter import (
        install_btc_scheduler_adapter,
    )

    def plain_init(self, config):
        self.config = config

    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector="TPURaidenConnector"),
    )
    with patch.object(Scheduler, "__init__", plain_init):
        install_btc_scheduler_adapter()
        with patch("builtins.__import__", side_effect=AssertionError("unexpected import")):
            assert Scheduler(config).config is config


def test_rank_receipt_keeps_failed_copy_live_until_safe():
    from block_tree_cache import Operation, Result, WorkKind
    from btc_vllm.connector import BtcRankReceipts
    from btc_vllm.scheduler import BtcScheduler
    from btc_vllm.torchtpu.rank_transfers import RankResult

    op = Operation(8, 1)
    work = SimpleNamespace(id=op, kind=WorkKind.HOST_TO_DEVICE, participants=(0, 1, 2), pages=())
    completed = []
    published = []
    scheduler = _admission_scheduler()
    scheduler._device_work = {op: work}
    scheduler._device_receipts = {op: {}}
    scheduler._native = SimpleNamespace(complete=completed.extend)
    scheduler._advance = lambda: None
    scheduler._publish_loaded = published.append
    early = BtcRankReceipts({op: {1: RankResult(False, False)}})
    late = BtcRankReceipts({op: {1: RankResult(True, True)}})
    assert early.aggregate(late).jobs == late.aggregate(early).jobs == {
        op: {1: RankResult(False, True)},
    }
    BtcScheduler.settle(scheduler, {op: {0: RankResult(True, True), 2: RankResult(True, True)}}, set())
    BtcScheduler.settle(scheduler, early.jobs, set())
    assert op in scheduler._device_work
    assert [(r.participant, r.result, r.safe) for r in completed] == [
        (0, Result.SUCCESS, True), (2, Result.SUCCESS, True), (1, Result.FAILED, False),
    ]
    BtcScheduler.settle(scheduler, late.jobs, set())
    assert (completed[-1].participant, completed[-1].result, completed[-1].safe) == (
        1, Result.SUCCESS, True,
    )
    assert op not in scheduler._device_work and not published


def test_device_balance_uses_physical_capacity_and_protected_holds():
    from block_tree_cache import Page
    from btc_vllm.scheduler import BtcScheduler
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    native = Mock()
    native.device_balance_needed.return_value = True
    idle, active, watched, copying, zeroed, handed_off = (
        Page(0, slot, slot, slot) for slot in range(1, 7)
    )
    pool = SimpleNamespace(
        num_gpu_blocks=9, get_num_free_blocks=lambda: 1,
        blocks=[SimpleNamespace(ref_cnt=2 if slot == active.slot else 1) for slot in range(9)],
        _reuse_watchers={watched.slot: object()},
    )
    scheduler = BtcScheduler.__new__(BtcScheduler)
    scheduler._native = native
    scheduler.early_receipts = None
    scheduler._holds = {page.slot: page for page in (idle, active, watched, copying, zeroed, handed_off)}
    scheduler.pool = pool
    scheduler._admissions = {}
    scheduler._advance = lambda: ()
    step = SchedulerOutput.make_empty()
    step.kv_cache_block_copies = [KVCacheBlockCopy(copying.slot, 8)]
    step.new_block_ids_to_zero = [zeroed.slot]
    step.kv_connector_block_state = SimpleNamespace(boundary_state_offloads={"req": [(0, handed_off.slot, 8)]})
    assert scheduler.dispatch(step) == {}
    native.balance_device.assert_called_once_with(0, 8, 1, [idle])
    native.device_balance_needed.return_value = False
    native.balance_device.reset_mock()
    scheduler.balance_device(set())
    native.balance_device.assert_not_called()
    scheduler.reclaim(2, {copying.slot, zeroed.slot, handed_off.slot})
    native.reclaim.assert_called_once_with(0, 1, [idle])


def test_demote_rechecks_before_dispatch_and_delivers_real_inflight_receipts():
    from block_tree_cache import Operation, Page, Receipt, Result, WorkKind
    from btc_vllm.scheduler import BtcScheduler
    from btc_vllm.torchtpu.rank_transfers import RankResult

    page = Page(0, 1, 5, 5)
    op = Operation(8, 2)
    work = SimpleNamespace(id=op, kind=WorkKind.DEVICE_TO_HOST, request=0, participants=(0,),
                           pages=(SimpleNamespace(source=(page,)),))
    scheduler = BtcScheduler.__new__(BtcScheduler)
    scheduler._native = native = Mock()
    scheduler.early_receipts = None
    native.device_balance_needed.return_value = True
    scheduler.pool = SimpleNamespace(num_gpu_blocks=3, get_num_free_blocks=lambda: 0,
                                     blocks=[None, SimpleNamespace(ref_cnt=1)], _reuse_watchers={})
    scheduler._holds = {1: page}
    scheduler._device_work = {}
    scheduler._device_receipts = {}
    scheduler._deferred = set()
    scheduler._finished, scheduler._failed = set(), set()
    scheduler._admissions = {}
    scheduler._advance = lambda: (work,)
    step = SchedulerOutput.make_empty()
    step.new_block_ids_to_zero = [page.slot]
    assert scheduler.dispatch(step) == {}
    assert native.method_calls == [call.device_balance_needed(0, 2, 0), call.balance_device(0, 2, 0, []),
                                   call.complete([Receipt(op, 0, Result.REJECTED, True)])]
    native.reset_mock()
    step.new_block_ids_to_zero = None
    assert scheduler.dispatch(step) == {op: work}
    native.reset_mock()
    scheduler.pool.blocks[1].ref_cnt = 2
    scheduler.settle({op: {0: RankResult(True, True)}}, set())
    assert native.method_calls == [call.device_balance_needed(0, 2, 0), call.balance_device(0, 2, 0, []),
                                   call.complete([Receipt(op, 0, Result.SUCCESS, True)])]


def test_publish_loaded_requires_exact_native_target_installation():
    from block_tree_cache import Binding, Page, Position
    from btc_vllm.scheduler import BtcScheduler
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    good, wrong, recycled = (Page(0, slot, slot, slot) for slot in range(1, 4))
    keys = (b"prefix", b"longer")
    pairs = [(Position(0, 8), good), (Position(1, 16), wrong), (Position(0, 16), recycled)]
    work = SimpleNamespace(pages=tuple(SimpleNamespace(position=p, target=(page,)) for p, page in pairs))
    scheduler = BtcScheduler.__new__(BtcScheduler)
    scheduler._native = Mock()
    scheduler._native.installed_device_pages.return_value = (True, False)
    scheduler._load_keys = {good.hold: keys, wrong.hold: keys}
    scheduler._holds = {1: good, 2: wrong, 3: Page(0, 3, 8, 8)}
    scheduler.step = 8
    scheduler.pool = SimpleNamespace(blocks=[None, object(), object(), object()])
    scheduler.cache = Mock()
    scheduler._publish_loaded(work)
    scheduler.native.installed_device_pages.assert_called_once_with(
        keys, [Binding(position, (page,)) for position, page in pairs[:2]],
    )
    scheduler.cache.register_loaded_block.assert_called_once_with(
        make_block_hash_with_group_id(b"prefix", 0), scheduler.pool.blocks[1], 8,
    )


@pytest.mark.parametrize("enabled,protection,fallback", [
    (False, None, None), (True, None, None),
    (True, "handoff", None), (True, "copy", None), (True, "zero", None),
    (True, None, "full"), (True, None, "disconnect"),
])
def test_early_eviction_allows_allocation_before_output(enabled, protection, fallback):
    from contextlib import ExitStack
    from queue import Full
    from block_tree_cache import Binding, Group, Operation, Position, Rule, Status
    from btc_vllm.connector import BtcHostHandshakeMetadata
    from btc_vllm.scheduler import BtcScheduler
    from btc_vllm.torchtpu.rank_transfers import RankResult, RankTransfers
    from btc_vllm.torchtpu.worker import BtcHostGeometry
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    extra = {"btc_early_device_evict_receipts": True} if enabled else {}
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_both", kv_connector_extra_config=extra,
                                           get_from_extra_config=extra.get),
        model_config=SimpleNamespace(model="test"),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=True),
    )
    geometry = BtcHostGeometry("test", 2, 8, 4096, 1)
    workers = []

    def init(conn, config, role, _):
        if role is KVConnectorRole.SCHEDULER:
            conn._geometry = geometry
            conn.scheduler = BtcScheduler(config)
            return
        rank = len(workers)
        jobs = RankTransfers(Mock(wait=Mock(return_value=(True, True))), rank)
        conn.worker = SimpleNamespace(
            rank=rank, submit=jobs.submit, wait=jobs.wait, finished_result=jobs.finished_result,
            get_finished=jobs.get_finished, close=jobs.close,
            handshake=lambda endpoint: BtcHostHandshakeMetadata(rank, (1, 2, 4096), geometry, None, endpoint),
        )
        workers.append(conn)

    with ExitStack() as stack:
        stack.enter_context(patch.object(BtcTpuConnector, "_init_btc", init))
        cache_config = SimpleNamespace(hisparse_host_num_blocks=None)
        connector = BtcTpuConnector(config, KVConnectorRole.SCHEDULER, cache_config)
        btc = connector.scheduler
        btc.pool = BlockPool(2, enable_caching=True, hash_block_size=8)
        btc.step, btc.group_sizes, btc.last_checkpoint = 8, (8,), (False,)
        btc._groups = (Group(0, Rule.FULL, 8, member_pools=(0,)),)
        btc.cache = Mock()
        for _ in range(2):
            worker = BtcTpuConnector(config, KVConnectorRole.WORKER, cache_config)
            stack.callback(worker.shutdown)
        stack.callback(connector.shutdown)
        if fallback == "disconnect":
            stack.enter_context(patch("btc_vllm.torchtpu.rank_rpc.RankClient.call",
                                      side_effect=ConnectionError("test disconnect")))
        elif fallback == "full":
            stack.enter_context(patch.object(workers[1].receipt_publisher._queue,
                                             "put_nowait", side_effect=Full))
        connector.set_xfer_handshake_metadata_pp_aware({
            (0, w.worker.rank): w.get_handshake_metadata() for w in workers
        })
        core = Mock(requests={}, schedule=lambda throttle_prefills=False: btc.pool.get_num_free_blocks())
        BtcSchedulerAdapter(core, connector)
        page = btc._hold(1)
        assert btc.native.publish((b"K",), 8, [Binding(Position(0, 8), (page,))]) is Status.OK
        batch = SchedulerOutput.make_empty()
        metadata = connector.build_connector_meta(batch)
        op, = metadata.jobs
        guard = SchedulerOutput.make_empty()
        if protection == "handoff":
            guard.kv_connector_block_state = SimpleNamespace(boundary_state_offloads={"x": [(0, page.slot, 8)]})
        elif protection == "copy":
            guard.kv_cache_block_copies = [KVCacheBlockCopy(page.slot, 7)]
        elif protection == "zero":
            guard.new_block_ids_to_zero = [page.slot]
        connector.build_connector_meta(guard)
        guard.kv_connector_block_state = None
        for rank, worker in enumerate(workers):
            worker.flush_stores_before_update(metadata)
            if enabled and fallback != "disconnect" and (fallback != "full" or rank == 0):
                queue = connector.early_receipts._queue
                record = queue.get(timeout=5)
                assert record == (op, rank, RankResult(True, True))
                queue.put_nowait((Operation(op.instance + 1, op.operation), rank, RankResult(True, True)))
                queue.put_nowait(record)
            assert core.schedule() == int(enabled and rank == 1 and not protection and not fallback)
        output = workers[0].build_connector_worker_meta().aggregate(workers[1].build_connector_worker_meta())
        assert output.jobs == {op: {0: RankResult(True, True), 1: RankResult(True, True)}}
        model = ModelRunnerOutput([], {}, kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=output))
        core.update_from_output(batch, model)
        assert btc.pool.get_num_free_blocks() == int(protection is None)
        if protection is None:
            block, = btc.pool.get_new_blocks(1)
            assert block.block_id == page.slot and block.ref_cnt == 1
            btc.pool.free_blocks([block])
        else:
            assert connector.early_receipts.protected_slots()
            core.update_from_output(guard, ModelRunnerOutput([], {}))
            assert not connector.early_receipts.protected_slots()


def test_qwen4_multi_connector_registers_receipt_routes_by_global_rank():
    from btc_vllm.multi_connector import BtcProducerMultiConnector
    from btc_vllm.scheduler import BtcScheduler
    from btc_vllm.torchtpu.layout import BtcRankLayout, BtcTopology
    from vllm_torchtpu.models.vllm.qwen4_exp.btc_connector import Qwen4BtcTpuConnector

    topology = BtcTopology(pp_size=2, pcp_size=1, tp_size=1, local_world_size=1, num_nodes=2)
    cache = object.__new__(Qwen4BtcTpuConnector)
    cache._topology, cache._group_count = topology, 2
    cache._config = SimpleNamespace(model_config=SimpleNamespace(model="qwen4"),
                                    cache_config=SimpleNamespace(cache_dtype="auto"))
    cache._kvcm = Mock()
    cache.scheduler = BtcScheduler(cache._config)
    cache.scheduler.step = 8
    cache.scheduler._open = Mock()
    cache.scheduler.early_receipts = Mock()
    parent = object.__new__(BtcProducerMultiConnector)
    raiden = Mock()
    raiden.get_handshake_metadata.return_value = None
    parent.cache = cache
    parent._connectors = [raiden, cache]
    metadata, endpoints = {}, {}
    for stage in (1, 0):
        rank = topology.rank(stage, 0, 0, stage)
        payload = (16, 0) if stage == 0 else (0, 16)
        cache.worker = Mock(num_slots=4)
        cache.worker.describe.return_value = BtcRankLayout(rank, str(stage), payload)
        cache._server = SimpleNamespace(endpoint=("worker", 100 + stage, "storage"))
        endpoints[stage] = ("worker", 200 + stage, "receipts")
        cache.receipt_publisher = SimpleNamespace(endpoint=endpoints[stage])
        metadata[stage, 0] = parent.get_handshake_metadata()
        assert metadata[stage, 0].transfer_rank == stage
    parent.set_xfer_handshake_metadata_pp_aware(metadata)
    cache._kvcm.open_sharded.assert_called_once_with(
        ((16, 0), (0, 16)), {r: ("worker", 100 + r, "storage") for r in (0, 1)}, 4,
        fingerprint=cache.scheduler._open.call_args.args[0], block_size=8, model_name="qwen4",
        dtype="auto", tp_size=1, pp_size=2,
    )
    assert cache.scheduler._remote is cache._kvcm.open_sharded.return_value
    parent.early_receipts.start.assert_called_once_with(endpoints, 2)
    raiden.set_xfer_handshake_metadata_pp_aware.assert_not_called()


def test_kvcm_configuration_rejects_ambiguous_alias_before_loading_backend():
    import sys
    from btc_vllm.kvcm import configured_kvcm

    with patch.dict(sys.modules, btc_kvcm=None):
        with pytest.raises(ValueError, match="only one"):
            configured_kvcm({"btc_kvcm": {}, "btc_pace": None})
        with pytest.raises(ValueError, match="configuration"):
            configured_kvcm({"btc_kvcm": True})
