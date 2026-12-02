"""A failed write retains its Host page through a late, operation-bound safety proof."""

import ctypes as c
from threading import Event
import unittest

import block_tree_cache as btc


class DriverTest(unittest.TestCase):
    def test_unknown_write_drain_and_replay(self):
        received, aborted = Event(), Event()
        calls, operations = [], []
        reply_fn = c.CFUNCTYPE(None, c.c_void_p, c.c_uint32, c.c_uint32, c.POINTER(btc._RemoteObject), c.c_size_t)
        execute_fn = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(btc._Work), reply_fn, c.c_void_p)
        finish_fn = c.CFUNCTYPE(c.c_uint32, c.c_void_p, c.c_uint32)
        destroy_fn = c.CFUNCTYPE(None, c.c_void_p)

        class Publication(c.Structure):
            _fields_ = [("context", c.c_void_p), ("finish", finish_fn), ("destroy", destroy_fn)]

        @execute_fn
        def execute(_, work, reply, sink):
            reply(sink, btc.Result.FAILED, 1, None, 0)

        @finish_fn
        def finish(_, publish):
            calls.append(publish)
            aborted.set()
            return btc.Result.FAILED

        @destroy_fn
        def destroy(_):
            calls.append("released")

        @c.CFUNCTYPE(None, c.c_void_p, c.POINTER(btc._Work), reply_fn, c.c_void_p, c.POINTER(Publication))
        def prepare(_, raw, reply, sink, result):
            work = raw.contents.decode()
            operations.append(work.id)
            result[0] = Publication(1, finish, destroy)
            reply(sink, btc.Result.FAILED, 0, None, 0)
            received.set()

        class Binding:
            driver = btc.StorageDriverV1(1, None, c.cast(execute, c.c_void_p), 5000, c.cast(prepare, c.c_void_p))

        storage = Binding()
        routes = {btc.WorkKind.HOST_TO_DEVICE: [0], btc.WorkKind.DEVICE_TO_HOST: [0]}
        groups = [btc.Group(0, btc.Rule.FULL, 1), btc.Group(1, btc.Rule.FULL, 1)]
        cache = btc.Cache(b"driver", 1, groups, host_slots=6, routes=routes, tiered_eviction=True, storage=storage)
        cache.set_metric_page_bytes(32)
        for i in range(6):
            page = btc.Page(0, i, 1, i + 1)
            cache.publish([bytes([65 + i])], 1, [btc.Binding(btc.Position(i % 2, 1), (page,))])
            cache.demote(0, 1, [page])
            copy, = cache.poll().work
            cache.complete([btc.Receipt(copy.id, 0, btc.Result.SUCCESS, True)])
            for release in cache.poll().work:
                self.assertEqual(release.kind, btc.WorkKind.RELEASE)
                cache.complete([btc.Receipt(release.id, 0, btc.Result.SUCCESS, True)])
        self.assertTrue(received.wait(5))
        operation, = operations
        self.assertEqual(cache.host_capacity(0), (6, 0))
        self.assertEqual(cache.drain(), btc.Status.PENDING)
        storage.buffers_released(operation.instance ^ 1, operation.operation)
        self.assertEqual(cache.wait_storage_idle(), btc.Status.PENDING)
        self.assertEqual(calls, [])
        storage.buffers_released(operation.instance, operation.operation)
        storage.buffers_released(operation.instance, operation.operation)
        self.assertTrue(aborted.wait(5))
        self.assertEqual(cache.wait_storage_idle(), btc.Status.OK)
        metrics = {(name, kind): value for name, kind, value, _ in cache.take_metrics()}
        self.assertEqual(metrics["pool_slots", "host"], 6)
        self.assertEqual(metrics["transfer_pages", "device_to_host"], 6)
        self.assertEqual(metrics["transfer_bytes", "device_to_host"], 6 * 32)
        self.assertEqual(metrics["storage_operations", "prepare_write"], 1)
        self.assertEqual(metrics["storage_failures", "prepare_write"], 1)
        self.assertEqual(metrics["storage_unsafe_replies", ""], 1)
        second = {(name, kind): value for name, kind, value, _ in cache.take_metrics()}
        self.assertEqual(second["pool_slots", "host"], 6)
        self.assertNotIn(("storage_operations", "prepare_write"), second)
        self.assertEqual(second["storage_unsafe_replies", ""], 0)
        self.assertEqual(cache.close(), btc.Status.OK)
        self.assertEqual(calls, [0, "released"])


if __name__ == "__main__":
    unittest.main()
