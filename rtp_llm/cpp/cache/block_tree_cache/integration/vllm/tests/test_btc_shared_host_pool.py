# SPDX-License-Identifier: Apache-2.0
"""Whole TPU rows are mapped only in workers. Scheduler operations carry slot IDs."""

import mmap
import multiprocessing
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import pytest

from block_tree_cache import Binding, Group, Page, Position, Receipt, Result, Rule, Status, WorkKind
from btc_vllm.connector import BtcHostHandshakeMetadata
from btc_vllm.scheduler import BtcScheduler
from btc_vllm.torchtpu.worker import BtcHostGeometry, open_tpu_host_region

RANK_BYTES = 257
SLOTS = 3
GUARD = 0xe3


def scheduler_for(geometry, pace=None):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"btc_pace": pace}),
        model_config=SimpleNamespace(model="test"), cache_config=SimpleNamespace(cache_dtype="test"),
    )
    scheduler = BtcScheduler(config, geometry)
    scheduler.cache = SimpleNamespace(has_split_loads=lambda: False, abort_all_splits=lambda: None)
    scheduler.group_sizes = (8, 8)
    scheduler.last_checkpoint = (False, True)
    scheduler._groups = (Group(0, Rule.FULL, 8), Group(1, Rule.LINEAR, 8))
    scheduler.step = 8
    return scheduler


class TestTransfer:
    __test__ = False

    def __init__(self, memory, fd):
        self.memory = memoryview(memory).cast("B")
        assert os.fstat(fd).st_size == self.memory.nbytes

    def connect(self, storage, options, name):
        assert name == "F0"

    def read_many(self, items):
        from btc_kvcm import PaceBufferOwnershipUnknown
        for uri, spec, offset, digests in items:
            if uri == "pace://lost":
                raise PaceBufferOwnershipUnknown("SDK lost its completion")
            assert spec.rank_bytes == (RANK_BYTES, RANK_BYTES)
            self.memory[offset:offset + spec.size] = bytes([31]) * RANK_BYTES + bytes([47]) * RANK_BYTES
        return True

    def write_receipt(self, uri, spec, offset):
        assert bytes(self.memory[offset:offset + spec.size]) == bytes([31]) * RANK_BYTES + bytes([47]) * RANK_BYTES
        return [uri, {"ch3:0": "a" * 16, "ch3:1": "b" * 16}]

    def close(self):
        self.memory.release()


class TestMetadata:
    __test__ = False

    def __init__(self, config, specs):
        self.specs = specs

    def connect(self):
        return [], {}

    def close(self):
        pass


def transfer(client, operation, action, group, slot, uri, *, generation=1):
    name = ("F0", "L1")[group]
    entry = [group, [(1 << 64) - 1, slot, generation, 0], name, uri, {}]
    return client.deliver(dict(id=[42, operation], parent=[42, 100 + operation], op=action,
                               budget_ms=5000, ranks=[[0, [entry]]]))[0]


def worker_peer(channel, geometry, rank):
    from btc_vllm.storage_worker import RankStorageWorker
    from btc_vllm.torchtpu.layout import BtcHostRows

    with ExitStack() as stack:
        region = open_tpu_host_region(geometry)
        stack.callback(region.cleanup)
        memory = stack.enter_context(region.create_kv_memoryview().cast("B"))
        endpoint = None
        if rank == 0:
            memory[:] = bytes([GUARD]) * len(memory)
            stack.enter_context(patch("btc_vllm.storage_worker.PaceHostTransfer", TestTransfer))
            rows = BtcHostRows(SLOTS, geometry.row_bytes, (2 * RANK_BYTES,) * 2)
            server = RankStorageWorker("127.0.0.1", rank, rows, lambda: region, memory, region.fd)
            stack.callback(server.close)
            endpoint = server.endpoint
        channel.send(BtcHostHandshakeMetadata(rank, region.backing_identity(), geometry, endpoint))
        while True:
            op = channel.recv()
            if op == "stop":
                return
            if op == "detach":
                channel.send(region.detach_name())
            elif op == "inspect":
                channel.send(bytes(memory))


def test_whole_row_pace_tp2_and_reset():
    geometry = BtcHostGeometry("btc_test_" + uuid.uuid4().hex, 2, RANK_BYTES, mmap.PAGESIZE, SLOTS)
    path = Path(f"/dev/shm/vllm_offload_{geometry.engine_id}.mmap")
    ctx = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        reports, channels = {}, []
        for rank in range(2):
            parent, child = ctx.Pipe()
            peer = ctx.Process(target=worker_peer, args=(child, geometry, rank))
            peer.start()
            child.close()
            stack.callback(parent.close)
            def stop(peer=peer, parent=parent):
                if peer.is_alive():
                    parent.send("stop")
                peer.join(10)
                if peer.is_alive():
                    peer.kill()
                    peer.join()
                assert peer.exitcode == 0
            stack.callback(stop)
            assert parent.poll(60)
            reports[0, rank] = parent.recv()
            channels.append(parent)
        channels[0].send("detach")
        assert channels[0].recv() and not path.exists()
        config = dict(instance_id="host-contract", instance_group="contract", kvcm_url="http://127.0.0.1:1")
        scheduler = scheduler_for(geometry, config)
        stack.callback(scheduler.close)
        with pytest.raises(ValueError):
            scheduler.finish_host_attachment({(0, 0): reports[0, 0]})
        scheduler.finish_host_attachment(reports)
        assert geometry.engine_id not in Path("/proc/self/maps").read_text()
        assert scheduler.native._host_memory is None and scheduler.reset()
        storage = scheduler._remote
        fake = TestMetadata(config, storage._metadata._specs)
        stack.enter_context(patch.object(storage._metadata, "connect", fake.connect))
        assert not transfer(storage, 1, "read", 0, 0, "pace://F0")["failed"]
        assert not transfer(storage, 2, "read", 1, 2, "pace://L1", generation=2)["failed"]
        assert transfer(storage, 3, "write", 1, 2, "pace://L1", generation=1)["failed"]
        assert transfer(storage, 4, "write", 1, 2, "pace://L1", generation=2)["written"]["L1"][0] == "pace://L1"
        expected = bytearray([GUARD]) * (SLOTS * geometry.row_bytes)
        for slot in (0, 2):
            start = slot * geometry.row_bytes
            expected[start:start + 2 * RANK_BYTES] = bytes([31]) * RANK_BYTES + bytes([47]) * RANK_BYTES
        for channel in channels:
            channel.send("inspect")
            assert channel.recv() == expected


def test_lost_sdk_receipt_keeps_registration_and_rejects_new_io():
    from btc_kvcm import PaceRankStorage
    from btc_vllm.torchtpu.layout import BtcHostRows
    from btc_vllm.rank_rpc import RankClient
    from btc_vllm.storage_worker import RankStorageWorker
    from btc_vllm.torchtpu.worker import BtcTpuWorker

    geometry = BtcHostGeometry("btc_test_" + uuid.uuid4().hex, 2, RANK_BYTES, mmap.PAGESIZE, SLOTS)
    region = open_tpu_host_region(geometry)
    assert region.detach_name()
    rows = BtcHostRows(SLOTS, geometry.row_bytes, (2 * RANK_BYTES,) * 2)
    with patch("btc_vllm.storage_worker.PaceHostTransfer", TestTransfer), region.create_kv_memoryview() as memory:
        server = RankStorageWorker("127.0.0.1", 0, rows, lambda: region, memory, region.fd)
        with patch("btc_kvcm.PaceMetadata", TestMetadata):
            client = PaceRankStorage.whole_rows({}, geometry, (False, True), 8, RankClient(server.endpoint, 0))
        try:
            lost = transfer(client, 1, "read", 0, 0, "pace://lost")
            assert lost["failed"] and not lost["safe"]
            refused = transfer(client, 2, "read", 0, 1, "pace://F0")
            assert refused["failed"] and refused["safe"]
        finally:
            client.close()
            worker = SimpleNamespace(_storage_worker=server, _region=region, _jobs=None, _tensors=[])
            BtcTpuWorker.close(worker)
    assert os.fstat(region.fd).st_nlink == 0 and not region.mmap_obj.closed


def test_no_pace_late_receipt_holds_slot():
    geometry = BtcHostGeometry("btc_test_" + uuid.uuid4().hex, 1, 64, mmap.PAGESIZE, 1)
    scheduler = scheduler_for(geometry)
    scheduler.finish_host_attachment({(0, 0): BtcHostHandshakeMetadata(
        0, (1, 2, mmap.PAGESIZE), geometry, None)})
    cache = scheduler.native
    assert cache._host_memory is None
    page = Page(0, 1, 1, 1)
    assert cache.publish((b"dirty-host",), 8, [Binding(Position(0, 8), (page,))]) is Status.OK
    cache.balance_device(0, 2, 0, [page])
    work, = cache.poll().work
    assert work.kind is WorkKind.DEVICE_TO_HOST
    cache.accept(work.id, 0)
    cache.complete([Receipt(work.id, 0, Result.TIMEOUT, False)])
    assert cache.host_capacity(0) == (1, 0) and cache.close() is Status.PENDING
    cache.complete([Receipt(work.id, 0, Result.TIMEOUT, True)])
    cache.drain()
    for release in cache.poll().work:
        assert release.kind is WorkKind.RELEASE
        cache.complete([Receipt(release.id, 0, Result.SUCCESS, True)])
    scheduler.close()


def test_rank_rpc_recovers_original_command_without_a_scheduler_tick():
    from threading import Event
    from btc_kvcm import PaceRankStorage
    from btc_vllm.torchtpu.layout import BtcHostRows
    from btc_vllm.rank_rpc import RankClient
    from btc_vllm.storage_worker import RankStorageWorker

    started, release, settled = Event(), Event(), Event()
    calls = []

    class SlowTransfer(TestTransfer):
        def read_many(self, items):
            calls.append("read")
            started.set()
            assert release.wait(5)
            return super().read_many(items)

    geometry = BtcHostGeometry("btc_test_" + uuid.uuid4().hex, 2, RANK_BYTES, mmap.PAGESIZE, SLOTS)
    with ExitStack() as stack:
        region = open_tpu_host_region(geometry)
        stack.callback(region.cleanup)
        rows = BtcHostRows(SLOTS, geometry.row_bytes, (2 * RANK_BYTES,) * 2)
        memory = stack.enter_context(region.create_kv_memoryview())
        stack.enter_context(patch("btc_vllm.storage_worker.PaceHostTransfer", SlowTransfer))
        worker = RankStorageWorker("127.0.0.1", 0, rows, lambda: region, memory, region.fd)
        stack.callback(worker.close)
        with patch("btc_kvcm.PaceMetadata", TestMetadata):
            client = PaceRankStorage.whole_rows({}, geometry, (False, True), 8, RankClient(worker.endpoint, 0))
        stack.callback(client.close)
        def safe(instance, parent):
            calls.append((instance, parent))
            settled.set()
        client.buffers_released = safe
        client._connect()
        client._timeout = 0.1
        receipt = transfer(client, 17, "read", 0, 0, "pace://F0")
        assert started.is_set() and receipt["failed"] and not receipt["safe"]
        assert not settled.is_set()
        release.set()
        assert settled.wait(5) and calls == ["read", (42, 117)]


if __name__ == "__main__":
    for test in (test_whole_row_pace_tp2_and_reset, test_no_pace_late_receipt_holds_slot,
                 test_lost_sdk_receipt_keeps_registration_and_rejects_new_io,
                 test_rank_rpc_recovers_original_command_without_a_scheduler_tick):
        test()
        print("BTC_SHARED_HOST_TEST_OK", test.__name__, flush=True)


def test_custom_provider_uses_worker_mapping_and_scheduler_endpoint(monkeypatch):
    import sys
    from unittest.mock import Mock

    from btc_vllm.host_region import attach_worker
    from btc_vllm.rank_storage import storage_settings

    geometry = BtcHostGeometry("test", 1, RANK_BYTES, mmap.PAGESIZE, SLOTS)
    provider = Mock()
    provider.open_worker.return_value.endpoint = ("localhost", 7, "cookie")
    options = {"pool": "test"}
    factory = Mock(return_value=provider)
    monkeypatch.setattr(sys.modules[__name__], "open_test_provider", factory, raising=False)
    extra = {"btc_storage": {"factory": __name__ + ":open_test_provider", "options": options}}
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra),
                             model_config=SimpleNamespace(model="test"),
                             cache_config=SimpleNamespace(cache_dtype="test"))
    region = Mock()
    worker = attach_worker(region, geometry, config, 0, 1)
    rank, rows, mapping = provider.open_worker.call_args.args
    assert rank == 0 and mapping is region and rows.bounds(0, 1) == (mmap.PAGESIZE, mmap.PAGESIZE + RANK_BYTES)
    scheduler = BtcScheduler(config, geometry)
    scheduler.last_checkpoint, scheduler.step = (False,), 8
    scheduler.configure_remote = Mock()
    backing = (1, 2, SLOTS * mmap.PAGESIZE)
    scheduler.finish_host_attachment({(0, 0): BtcHostHandshakeMetadata(0, backing, geometry, worker.endpoint)})
    provider.open_scheduler.assert_called_once_with(geometry, (False,), 8, worker.endpoint)
    scheduler.configure_remote.assert_called_once_with(provider.open_scheduler.return_value, (1, RANK_BYTES))
    assert factory.call_count == 2
    with pytest.raises(ValueError, match="only one"):
        storage_settings({**extra, "btc_pace": {}})
