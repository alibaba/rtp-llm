# SPDX-License-Identifier: Apache-2.0
"""Exercise the same native cache admission using memory and real CUDA transfers."""

import sys
import unittest
from types import SimpleNamespace

from block_tree_cache import Binding, Cache, Group, Limits, Page, PageState, Position, Receipt, Result, Rule, Status, WorkKind
from btc_vllm.device_platform import DevicePlatform, select_platform


class MemoryWorker:
    def __init__(self, config, kv_config, geometry):
        self.host = bytearray(8)
        self.device = bytearray(b"abcd")
        self.rank = 0

    def submit(self, job, load, pages):
        for _, block, slot in pages:
            dst, src = (self.device, self.host) if load else (self.host, self.device)
            dst[block if load else slot] = src[slot if load else block]

    def wait(self, jobs):
        return True


def memory_platform(config, kv_config):
    return DevicePlatform(None, MemoryWorker, lambda geometry: None)


class DevicePlatformTest(unittest.TestCase):
    def round_trip(self, worker):
        routes = {WorkKind.DEVICE_TO_HOST: (0,), WorkKind.HOST_TO_DEVICE: (0,)}
        keys = [b"prefix"]
        position = Position(0, 1)
        source, target = Page(0, 1, 1, 11), Page(0, 2, 1, 12)
        cache = Cache(b"device-test", 1, [Group(0, Rule.FULL, 1)],
                      host_slots=2, routes=routes, tiered_eviction=True)

        def settle(work):
            cache.complete([Receipt(work.id, 0, Result.SUCCESS, True)])

        def move(work, load):
            cache.accept(work.id, 0)
            page, = work.pages
            device, host = (page.target, page.source) if load else (page.source, page.target)
            worker.submit(work.id.operation, load, [(0, device[0].slot, host[0].slot)])
            self.assertTrue(worker.wait([work.id.operation]))
            settle(work)

        cache.publish(keys, 1, [Binding(position, (source,))])
        cache.demote(0, 1, [source])
        store, = cache.poll().work
        self.assertEqual(store.kind, WorkKind.DEVICE_TO_HOST)
        move(store, False)
        for release in cache.poll().work:
            self.assertEqual(release.kind, WorkKind.RELEASE)
            settle(release)
        plan = cache.match(1, keys, Limits(1))
        self.assertEqual((plan.ready_tokens, plan.recoverable_tokens), (0, 1))
        self.assertEqual(plan.pages[0].state, PageState.LOAD)
        cache.bind(plan, [Binding(position, (target,))])
        plan.close()
        load, = cache.poll().work
        self.assertEqual(load.kind, WorkKind.HOST_TO_DEVICE)
        move(load, True)
        ready = cache.match(2, keys, Limits(1))
        self.assertEqual(ready.ready_tokens, 1)
        self.assertEqual(ready.pages[0].state, PageState.READY)
        ready.close()
        cache.cancel(1)
        cache.cancel(2)
        while cache.drain() == Status.PENDING:
            for release in cache.poll().work:
                self.assertEqual(release.kind, WorkKind.RELEASE)
                settle(release)
        self.assertEqual(cache.close(), Status.OK)

    def test_custom_platform_round_trip(self):
        key = __name__ + ":memory_platform"
        config = SimpleNamespace(kv_transfer_config=SimpleNamespace(get_from_extra_config=lambda *_: key))
        before = set(sys.modules)
        platform = select_platform(config, None, "torchtpu")
        worker = platform.create_worker(config, None, platform.geometry)
        self.round_trip(worker)
        self.assertEqual(worker.device, b"abbd")
        self.assertFalse(any(m.startswith(("vllm_torchtpu", "btc_vllm.torchtpu"))
                             for m in set(sys.modules) - before))

    def test_cuda_strided_kv_round_trip(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")
        from btc_vllm.cuda import CudaPageCopies

        # [K/V, blocks, width]; selecting a block yields a strided K/V pair.
        tensor = torch.arange(2 * 4 * 3, device="cuda", dtype=torch.float32).reshape(2, 4, 3)
        expected = tensor[:, 1].clone()
        guard = tensor[:, 3].clone()
        geometry = SimpleNamespace(num_ranks=2, num_slots=2, row_bytes=64, rank_bytes=32)
        host = torch.full((128,), 0xAD, dtype=torch.uint8, pin_memory=True)
        worker = CudaPageCopies(host, geometry, 1, 4, [(("layer", 32),)], {"layer": tensor}, 1)
        try:
            self.round_trip(worker)
            self.assertTrue(torch.equal(tensor[:, 2], expected))
            self.assertTrue(torch.equal(tensor[:, 3], guard))
            self.assertTrue((host.view(2, 64)[:, :32] == 0xAD).all())
            self.assertTrue(all(proof.ok and proof.safe for _, proof in worker.get_finished()))
        finally:
            worker.close()

    def test_cancel_retains_destination_until_cuda_is_safe(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")
        from btc_vllm.cuda import CudaPageCopies

        geometry = SimpleNamespace(num_ranks=1, num_slots=2, row_bytes=4, rank_bytes=4)
        tensor = torch.arange(4, dtype=torch.int32, device="cuda")
        host = torch.zeros(8, dtype=torch.uint8, pin_memory=True)
        worker = CudaPageCopies(host, geometry, 0, 4, [(("layer", 4),)], {"layer": tensor}, 0)
        cache = Cache(b"cuda-cancel", 1, [Group(0, Rule.FULL, 1)], host_slots=2,
                      routes={WorkKind.DEVICE_TO_HOST: (0,), WorkKind.HOST_TO_DEVICE: (0,)},
                      tiered_eviction=True)
        position = Position(0, 1)
        source, target = Page(0, 1, 1, 11), Page(0, 2, 1, 12)
        keys = [b"prefix"]
        def complete(work):
            cache.complete([Receipt(work.id, 0, Result.SUCCESS, True)])
        try:
            cache.publish(keys, 1, [Binding(position, (source,))])
            cache.demote(0, 1, [source])
            store, = cache.poll().work
            cache.accept(store.id, 0)
            worker.submit(store.id.operation, False, [(0, 1, 0)])
            worker.wait([store.id.operation])
            complete(store)
            for release in cache.poll().work:
                complete(release)
            plan = cache.match(7, keys, Limits(1))
            self.assertEqual(plan.pages[0].state, PageState.LOAD)
            cache.bind(plan, [Binding(position, (target,))])
            plan.close()
            load, = cache.poll().work
            cache.accept(load.id, 0)
            worker.submit(load.id.operation, True, [(0, 2, 0)])
            cache.cancel(7)
            outstanding = cache.poll().work
            self.assertFalse(any(w.kind == WorkKind.RELEASE and
                                 any(target in p.source for p in w.pages) for w in outstanding))
            self.assertTrue(worker.wait([load.id.operation]))
            self.assertIn((load.id.operation, (True, True)), worker.get_finished())
            complete(load)
            for work in cache.poll().work:
                if work.kind == WorkKind.RELEASE:
                    complete(work)
            while cache.drain() == Status.PENDING:
                for work in cache.poll().work:
                    self.assertEqual(work.kind, WorkKind.RELEASE)
                    complete(work)
            self.assertEqual(cache.close(), Status.OK)
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
