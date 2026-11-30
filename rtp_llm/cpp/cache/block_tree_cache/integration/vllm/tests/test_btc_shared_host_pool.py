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


class TestStorage:
    """Stand in for the SDK. Keep old full-row spec names, rank lengths and descriptor bytes."""
    __test__ = False

    def __init__(self, config, rank_bytes, ranks, *, memory, memory_fd):
        assert ranks == 2 and rank_bytes == RANK_BYTES
        assert os.fstat(memory_fd).st_size == memory.nbytes
        for group, name in enumerate(("F0", "L1")):
            spec, = config["specs"][group]
            assert (spec.name, spec.offset, spec.rank_bytes) == (name, 0, (rank_bytes,) * ranks)

    def describe(self, keys):
        return {key: b"old-format-descriptor" for key in keys}

    def read_described(self, items):
        from btc_kvcm import PaceBufferOwnershipUnknown

        for _, _, view, proof in items:
            if proof == b"unconfirmed":
                raise PaceBufferOwnershipUnknown("SDK lost its completion")
            assert proof == b"old-format-descriptor"
            view[:] = bytes([31]) * RANK_BYTES + bytes([47]) * RANK_BYTES
        return True

    def write(self, group, key, source):
        return bytes(source) == bytes([31]) * RANK_BYTES + bytes([47]) * RANK_BYTES

    def close(self):
        pass


def worker_peer(channel, geometry, rank):
    from btc_vllm.torchtpu.remote import WholeRowPaceServer

    with ExitStack() as stack:
        region = open_tpu_host_region(geometry)
        stack.callback(region.cleanup)
        memory = stack.enter_context(region.create_kv_memoryview().cast("B"))
        endpoint = None
        if rank == 0:
            memory[:] = bytes([GUARD]) * len(memory)
            stack.enter_context(patch("btc_vllm.torchtpu.remote.PaceStorageBackend", TestStorage))
            server = WholeRowPaceServer(geometry, region, {})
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
        scheduler = scheduler_for(geometry, {})
        stack.callback(scheduler.close)
        with pytest.raises(ValueError):
            scheduler.finish_host_attachment({(0, 0): reports[0, 0]})
        scheduler.finish_host_attachment(reports)
        assert geometry.engine_id not in Path("/proc/self/maps").read_text()
        assert scheduler.native._host_memory is None and scheduler.reset()
        storage = scheduler._remote.storage
        keys = [(0, b"a"), (1, b"b")]
        proofs = storage.describe(keys)
        assert storage.read_described([(g, k, slot, proofs[g, k]) for (g, k), slot in zip(keys, (0, 2))])
        assert storage.write(1, b"b", 2)
        expected = bytearray([GUARD]) * (SLOTS * geometry.row_bytes)
        for slot in (0, 2):
            start = slot * geometry.row_bytes
            expected[start:start + 2 * RANK_BYTES] = bytes([31]) * RANK_BYTES + bytes([47]) * RANK_BYTES
        for channel in channels:
            channel.send("inspect")
            assert channel.recv() == expected


def test_lost_sdk_receipt_keeps_registration_and_rejects_new_io():
    from btc_kvcm import BtcHostOwnershipUnknown
    from btc_vllm.torchtpu.remote import WholeRowPaceClient, WholeRowPaceServer
    from btc_vllm.torchtpu.rank_rpc import RankCommandNotSent
    from btc_vllm.torchtpu.worker import BtcTpuWorker

    geometry = BtcHostGeometry("btc_test_" + uuid.uuid4().hex, 2, RANK_BYTES, mmap.PAGESIZE, SLOTS)
    region = open_tpu_host_region(geometry)
    assert region.detach_name()
    with patch("btc_vllm.torchtpu.remote.PaceStorageBackend", TestStorage):
        server = WholeRowPaceServer(geometry, region, {})
        client = WholeRowPaceClient(server.endpoint, SLOTS, {}, 8, (False, True))
        try:
            with pytest.raises(BtcHostOwnershipUnknown):
                client.read_described([(0, b"first", 0, b"unconfirmed")])
            with pytest.raises(RankCommandNotSent):
                client.read_described([(0, b"new", 1, b"old-format-descriptor")])
        finally:
            client.close()
            worker = SimpleNamespace(_pace_server=server, _region=region, _jobs=None, _tensors=[])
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


if __name__ == "__main__":
    for test in (test_whole_row_pace_tp2_and_reset, test_no_pace_late_receipt_holds_slot,
                 test_lost_sdk_receipt_keeps_registration_and_rejects_new_io):
        test()
        print("BTC_SHARED_HOST_TEST_OK", test.__name__, flush=True)
