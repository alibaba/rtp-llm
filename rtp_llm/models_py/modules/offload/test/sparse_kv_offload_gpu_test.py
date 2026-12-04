import os
import unittest
import weakref
from math import prod
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.cpp.cache.test.libcache_config_creator_py_test import (
    make_offload_test_cache,
)
from rtp_llm.models_py.model_desc.generic_moe import (
    GenericMoeLayer,
    GenericMoeModel,
    _offload_routed_moe_quiesce,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
    SparseMlaFp8Op,
    SparseMlaImpl,
    SparseMlaOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.models_py.modules.hybrid.mla_attention import MlaAttention
from rtp_llm.models_py.modules.offload.layout import (
    DEFAULT_MAX_FETCH_CTAS,
    PACED_MAX_FETCH_CTAS,
    PagedRowLayout,
    _select_fetch_tile,
)
from rtp_llm.models_py.modules.offload.plan import (
    LayerOffloadPlan,
    build_offload_plans,
    offload_plan_signature,
)
from rtp_llm.models_py.modules.offload.runtime import KVWrite, SparseOffloadRuntime
from rtp_llm.ops import KvCacheDataType, compute_ops
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W


def offload_descs(groups, tag="default"):
    layer_count = max(layer for owners in groups.values() for layer in owners) + 1
    descs = [[] for _ in range(layer_count)]
    for group, owners in groups.items():
        for layer in owners:
            descs[layer].append(
                SimpleNamespace(
                    tag=tag,
                    offload=SimpleNamespace(
                        enabled=True,
                        runtime_group=group,
                        max_selected_rows=None,
                        max_requests=1,
                        eviction_policy="rr",
                    ),
                )
            )
    return descs


class _CudaStreamTestCase(unittest.TestCase):
    seed = 412

    def setUp(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA worker required")
        torch.manual_seed(self.seed)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.context = torch.cuda.stream(self.stream)
        self.context.__enter__()
        self._single_key = torch.ones((1,), dtype=torch.int32, device="cuda")
        self._single_queries = torch.zeros((64,), dtype=torch.int32, device="cuda")

    def begin(self, runtime, ids):
        queries = 1 if ids.ndim <= 1 else ids.shape[0]
        runtime.begin(
            ids,
            request_keys=self._single_key,
            request_ids=self._single_queries[:queries],
        )

    def tearDown(self):
        self.stream.synchronize()
        self.context.__exit__(None, None, None)


class SparseOffloadRuntimeTest(_CudaStreamTestCase):
    def make_runtime(
        self,
        capacity=64,
        layers=2,
        planes=((torch.uint8, 288, 32),),
        layout=None,
        total=None,
        hbm=2,
        block=16,
        page=8,
        requests=1,
        policy="rr",
        paced_fetch=False,
    ):
        maximum = capacity
        capacity = (maximum + page - 1) // page * page
        total = total or max(128, capacity // block * 4)
        generations = torch.ones(total, dtype=torch.int64, device="cuda")
        storages, references, allocations = [], [], []
        for layer in range(layers):
            hosts, residents, refs = [], [], []
            for dtype, width, padding in planes:
                stride = page * width + padding

                def allocate(pages, host):
                    backing = torch.empty(
                        max(pages * stride, 8),
                        dtype=dtype,
                        device="cpu" if host else "cuda",
                        pin_memory=host,
                    )
                    backing.view(torch.uint8).fill_(0xA5)
                    tensor = backing.as_strided(
                        (pages, page, width), (stride, width, 1)
                    )
                    allocations.append((backing, pages, stride, page * width))
                    return tensor

                host = allocate((total - hbm) * block // page, True)
                resident = allocate((hbm * block + capacity) // page, False)
                byte_width = width * resident.element_size()
                reference = torch.randint(
                    0,
                    256,
                    (total * block, byte_width),
                    dtype=torch.uint8,
                    device="cuda",
                )
                reference = reference.view(dtype).reshape(total * block, width)
                host.copy_(reference[hbm * block :].reshape_as(host))
                resident[: hbm * block // page].copy_(
                    reference[: hbm * block].reshape(-1, page, width)
                )
                hosts.append(host)
                residents.append(resident)
                refs.append(reference)
            storages.append(
                SimpleNamespace(
                    hbm_blocks=hbm,
                    rows_per_block=block,
                    host_planes=tuple(hosts),
                    resident_planes=tuple(residents),
                    generations=generations,
                )
            )
            references.append(refs)
        return (
            SparseOffloadRuntime(
                tuple(storages),
                layout,
                max_selected_rows=maximum,
                max_requests=requests,
                eviction_policy=policy,
                paced_fetch=paced_fetch,
            ),
            references,
            allocations,
        )

    def assert_rows(self, runtime, references, ids):
        valid = ids >= 0
        for layer, reference_planes in enumerate(references):
            view = runtime.acquire(layer)
            self.assertEqual(view.indices.shape, ids.shape)
            self.assertTrue(torch.equal(view.indices < 0, ~valid))
            hbm = valid & (ids < runtime.hbm_rows)
            self.assertTrue(torch.equal(view.indices[hbm], ids[hbm]))
            slots = view.indices[valid].long()
            page = runtime.page_rows
            for resident, reference in zip(view.planes, reference_planes):
                actual = (
                    resident[slots // page, slots % page].contiguous().view(torch.uint8)
                )
                expected = reference[ids[valid].long()].contiguous().view(torch.uint8)
                self.assertTrue(
                    torch.equal(actual, expected), f"wrong row bytes in storage {layer}"
                )
        runtime.drain()

    def assert_backing(self, runtime, references):
        self.stream.synchronize()
        for storage, refs in zip(runtime.storages, references):
            for host, resident, reference in zip(
                storage.host_planes, storage.resident_planes, refs
            ):
                expected_host = reference[runtime.hbm_rows :].cpu().reshape(host.shape)
                self.assertTrue(
                    torch.equal(
                        host.contiguous().view(torch.uint8),
                        expected_host.contiguous().view(torch.uint8),
                    )
                )
                expected_hbm = reference[: runtime.hbm_rows].view(torch.uint8)
                actual_hbm = (
                    resident[: runtime.hbm_rows // storage.resident_planes[0].shape[1]]
                    .contiguous()
                    .view(torch.uint8)
                    .flatten(0, 1)
                )
                self.assertTrue(torch.equal(actual_hbm, expected_hbm))

    def assert_padding(self, allocations):
        self.stream.synchronize()
        for allocation, pages, stride, payload in allocations:
            padding = allocation[: pages * stride].reshape(pages, stride)[:, payload:]
            self.assertTrue(
                padding.contiguous().view(torch.uint8).eq(0xA5).all().item()
            )

    def test_private_eviction_survives_request_reordering(self):
        for policy in ("rr", "lru"):
            with self.subTest(policy=policy):
                runtime, refs, _ = self.make_runtime(
                    capacity=8, requests=2, policy=policy
                )
                keys = torch.tensor([4, 8], dtype=torch.int32, device="cuda")
                requests = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
                ids = torch.tensor(
                    [[32, 33, 34, 35], [64, 65, 66, 67]],
                    dtype=torch.int32,
                    device="cuda",
                )
                runtime.begin(ids, request_keys=keys, request_ids=requests)
                self.assert_rows(runtime, refs, ids)
                preserved = runtime.mapping[
                    64 - runtime.hbm_rows : 68 - runtime.hbm_rows
                ].clone()
                # B moves to batch position 0; only A replaces its four rows.
                keys.copy_(torch.tensor([8, 4], dtype=torch.int32, device="cuda"))
                ids.copy_(
                    torch.tensor(
                        [[64, 65, 66, 67], [36, 37, 38, 39]],
                        dtype=torch.int32,
                        device="cuda",
                    )
                )
                runtime.begin(ids, request_keys=keys, request_ids=requests)
                self.assert_rows(runtime, refs, ids)
                self.assertTrue(
                    torch.equal(
                        runtime.mapping[64 - runtime.hbm_rows : 68 - runtime.hbm_rows],
                        preserved,
                    )
                )
                self.assertEqual(runtime._miss_count.item(), 4)

    def test_private_policies_keep_global_io_deduplication(self):
        for policy in ("rr", "lru"):
            with self.subTest(policy=policy):
                runtime, refs, _ = self.make_runtime(
                    capacity=16, requests=2, policy=policy
                )
                keys = torch.tensor([4, 8], dtype=torch.int32, device="cuda")
                # Two queries for A plus one for B, sharing a selected backing row.
                requests = torch.tensor([0, 0, 1], dtype=torch.int32, device="cuda")
                ids = torch.tensor(
                    [[80, 80], [80, 81], [80, 82]], dtype=torch.int32, device="cuda"
                )
                runtime.begin(ids, request_keys=keys, request_ids=requests)
                self.assert_rows(runtime, refs, ids)
                self.assertEqual(runtime._miss_count.item(), 3)
                self.assertEqual(
                    runtime.acquire(0).indices[ids == 80].unique().numel(), 1
                )
                runtime.begin(ids, request_keys=keys, request_ids=requests)
                self.assert_rows(runtime, refs, ids)
                self.assertEqual(runtime._miss_count.item(), 0)

    def test_lru_retains_the_more_recent_selection(self):
        runtime, refs, _ = self.make_runtime(capacity=4, policy="lru")
        for values in ([32, 33, 34, 35], [32], [36]):
            ids = torch.tensor(values, dtype=torch.int32, device="cuda")
            self.begin(runtime, ids)
            self.assert_rows(runtime, refs, ids)
        self.assertGreaterEqual(runtime.mapping[32 - runtime.hbm_rows].item(), 0)
        self.assertGreaterEqual(runtime.mapping[36 - runtime.hbm_rows].item(), 0)
        self.assertEqual(
            (runtime.mapping[33 - runtime.hbm_rows : 36 - runtime.hbm_rows] < 0)
            .sum()
            .item(),
            1,
        )

    def test_mixed_duplicates_padding_and_empty(self):
        runtime, refs, _ = self.make_runtime()
        for values in ([7, 55, 89, 55, -1], [55, 55, 7, 89, -1], [-1] * 5, []):
            ids = torch.tensor(values, dtype=torch.int32, device="cuda").reshape(
                1, 1, -1
            )
            self.begin(runtime, ids)
            self.assert_rows(runtime, refs, ids)
            if 55 in values:
                self.assertEqual(
                    runtime.acquire(0).indices[ids == 55].unique().numel(), 1
                )

    def test_native_dtypes_multiple_planes_and_page_padding(self):
        for planes in (
            ((torch.bfloat16, 576, 16),),
            ((torch.float8_e4m3fn, 656, 32),),
            ((torch.uint8, 288, 160), (torch.float32, 4, 8)),
            ((torch.uint8, 7, 3),),
        ):
            with self.subTest(planes=planes):
                runtime, refs, allocations = self.make_runtime(planes=planes)
                ids = torch.tensor(
                    [3, 31, 32, 33, 200, 201, -1], dtype=torch.int32, device="cuda"
                )
                selection = ids
                self.begin(runtime, selection)
                self.assert_rows(runtime, refs, selection)
                write_ids = torch.tensor(
                    [3, 32, 1800, -1], dtype=torch.int32, device="cuda"
                )
                for layer, storage in enumerate(runtime.storages):
                    values = tuple(
                        torch.randint(
                            0,
                            256,
                            (4, ref.shape[1] * ref.element_size()),
                            dtype=torch.uint8,
                            device="cuda",
                        ).view(ref.dtype)
                        for ref in refs[layer]
                    )
                    runtime.write(layer, KVWrite(write_ids, values))
                    for reference, value in zip(refs[layer], values):
                        reference.view(torch.uint8)[write_ids[:3].long()] = value.view(
                            torch.uint8
                        )[:3]
                self.assert_rows(runtime, refs, selection)
                self.assert_backing(runtime, refs)
                self.assert_padding(allocations)

    def test_write_before_begin_and_after_prefetch_preserve_metadata(self):
        class SlowLastLayout(PagedRowLayout):
            def fetch(self, storage, *args, **kwargs):
                if storage is runtime.storages[1]:
                    torch.cuda._sleep(1_000_000)
                super().fetch(storage, *args, **kwargs)

        runtime, refs, _ = self.make_runtime(layout=SlowLastLayout())
        # W can exceed S; chunks must use fixed scratch without truncation.
        write_ids = torch.arange(100, 200, dtype=torch.int32, device="cuda")
        for layer in range(2):
            values = torch.full(
                (100, 288), 21 + layer, dtype=torch.uint8, device="cuda"
            )
            runtime.write(layer, KVWrite(write_ids, (values,)))
            refs[layer][0][write_ids.long()] = values
        selection = write_ids[:64]
        self.begin(runtime, selection)
        for layer in range(2):
            values = torch.full(
                (100, 288), 47 + layer, dtype=torch.uint8, device="cuda"
            )
            runtime.write(layer, KVWrite(write_ids, (values,)))
            refs[layer][0][write_ids.long()] = values
        self.assert_rows(runtime, refs, selection)
        before = tuple(
            t.clone() for t in (runtime.mapping, runtime.versions, runtime.tags)
        )
        runtime.write(0, KVWrite(write_ids, (refs[0][0][write_ids.long()],)))
        for expected, actual in zip(
            before, (runtime.mapping, runtime.versions, runtime.tags)
        ):
            self.assertTrue(torch.equal(expected, actual))
        self.assert_backing(runtime, refs)

    def test_begin_joins_previous_fetch_without_acquire(self):
        class DelayedLayout(PagedRowLayout):
            def fetch(self, storage, *args, **kwargs):
                if storage is runtime.storages[1]:
                    torch.cuda._sleep(1_000_000)
                super().fetch(storage, *args, **kwargs)

        runtime, refs, _ = self.make_runtime(layout=DelayedLayout())
        for step in range(12):
            ids = torch.arange(64, dtype=torch.int32, device="cuda") + 32 + step * 64
            selection = ids
            self.begin(runtime, selection)
        self.assert_rows(runtime, refs, selection)

    def test_sparse_eviction_with_only_one_victim_and_counter_wrap(self):
        for capacity in (64, 512, 8192):
            with self.subTest(capacity=capacity):
                runtime, refs, _ = self.make_runtime(
                    capacity=capacity, planes=((torch.uint8, 16, 0),)
                )
                ids = (
                    torch.arange(capacity, dtype=torch.int32, device="cuda")
                    + runtime.hbm_rows
                )
                selection = ids
                self.begin(runtime, selection)
                self.assert_rows(runtime, refs, selection)
                runtime.epoch.fill_((1 << 31) - 2)
                for step in range(12):
                    old = runtime.tags.clone()
                    ids[:-1] = old[:-1]
                    ids[-1] = runtime.hbm_rows + capacity + step
                    runtime.clock.fill_((1 << 32) * (step % 2))
                    self.begin(runtime, selection)
                    self.assert_rows(runtime, refs, selection)
                    self.assertEqual(
                        runtime.acquire(0).indices.unique().numel(), capacity
                    )
                    self.assertEqual(
                        runtime.mapping[old[-1].long() - runtime.hbm_rows].item(), -1
                    )

    def test_two_runtimes_share_cuda_generations_and_refresh_before_write(self):
        group, refs, _ = self.make_runtime(layers=2)
        runtime = SparseOffloadRuntime((group.storages[0],))
        other = SparseOffloadRuntime((group.storages[1],))
        selection = torch.arange(48, 64, dtype=torch.int32, device="cuda")
        self.begin(runtime, selection)
        self.begin(other, selection)
        self.assert_rows(runtime, refs[:1], selection)
        self.assert_rows(other, refs[1:], selection)
        self.stream.synchronize()
        for layer, storage in enumerate(group.storages):
            storage.host_planes[0][2:4].fill_(81 + layer)
            refs[layer][0][48:64].fill_(81 + layer)
        runtime.generations[3] += 1
        # A stale hot slot must not be declared fresh by a one-row write.
        runtime.write(0, KVWrite(selection[:1], (refs[0][0][48:49],)))
        for cache, reference in ((runtime, refs[:1]), (other, refs[1:])):
            self.begin(cache, selection)
            self.assert_rows(cache, reference, selection)

    def test_concurrent_admissions_with_sparse_victims_and_duplicates(self):
        for capacity in (512, 8192):
            runtime, refs, _ = self.make_runtime(
                capacity=capacity, planes=((torch.uint8, 16, 0),)
            )
            ids = (
                torch.arange(capacity, dtype=torch.int32, device="cuda")
                + runtime.hbm_rows
            )
            self.begin(runtime, ids)
            self.assert_rows(runtime, refs, ids)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                self.begin(runtime, ids)
                runtime.drain()
            victims = capacity // 256
            positions = torch.arange(victims, device="cuda") * 256
            runtime.epoch.fill_((1 << 31) - 4)
            for duplicate in (False, True):
                keep = torch.ones(capacity, dtype=torch.bool, device="cuda")
                keep[positions] = False
                if duplicate:
                    keep[positions + 1] = False
                removed = victims * (2 if duplicate else 1)
                for step in range(12):
                    old = runtime.tags.clone()
                    ids[keep] = old[:-removed]
                    new_ids = (
                        torch.arange(victims, dtype=ids.dtype, device="cuda")
                        + runtime.hbm_rows
                        + capacity
                        + (step + 12 * duplicate) * victims
                    )
                    ids[positions] = new_ids
                    if duplicate:
                        # Each new ID also appears in another admission CTA.
                        ids[positions + 1] = new_ids.roll(1)
                    runtime.clock.fill_((1 << 32) * (step % 2))
                    graph.replay()
                    self.assert_rows(runtime, refs, ids)
                    slots = runtime.acquire(0).indices
                    self.assertEqual(
                        slots.unique().numel(), capacity - removed + victims
                    )
                    self.assertEqual(
                        runtime.mapping[old[-removed:].long() - runtime.hbm_rows]
                        .eq(-1)
                        .sum()
                        .item(),
                        victims,
                    )
                    if duplicate:
                        self.assertTrue(
                            torch.equal(slots[positions + 1], slots[positions].roll(1))
                        )

    def test_aligned_tiles_reserve_disjoint_offsets_per_request(self):
        width = 512
        runtime, refs, _ = self.make_runtime(
            capacity=4 * width, planes=((torch.uint8, 16, 0),), requests=4
        )
        host = torch.arange(width, dtype=torch.int32, device="cuda") + runtime.hbm_rows
        # Two queries reuse one partition. Duplicates span multiple CTAs.
        ids = torch.stack((host, host.roll(129), host + width, host + 2 * width))
        keys = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
        requests = torch.tensor([2, 2, 0, 1], dtype=torch.int32, device="cuda")
        runtime.begin(ids, request_keys=keys, request_ids=requests)
        self.assert_rows(runtime, refs, ids)
        self.assertEqual(runtime._miss_count.item(), 3 * width)
        self.assertEqual(runtime._pending_count.sum().item(), 3 * width)

        runtime.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            runtime.begin(ids, request_keys=keys, request_ids=requests)
            runtime.drain()
        ids[3].fill_(-1)
        ids[3, 0] = 1
        graph.replay()
        self.assert_rows(runtime, refs, ids)
        self.assertEqual(runtime._miss_count.item(), 2 * width)
        self.assertEqual(runtime._pending_count.sum().item(), 2 * width)

    def test_graph_buckets_reset_version_publication_and_writes(self):
        runtime, refs, _ = self.make_runtime()
        captures = []
        for n in (16, 64):
            ids = torch.arange(n, dtype=torch.int32, device="cuda") + 32
            write_ids = torch.tensor([33], dtype=torch.int32, device="cuda")
            values = torch.full((1, 288), 19, dtype=torch.uint8, device="cuda")
            selection = ids

            def run():
                self.begin(runtime, selection)
                runtime.write(0, KVWrite(write_ids, (values,)))
                views = [runtime.acquire(i) for i in range(2)]
                snapshots = [v.planes[0].clone() for v in views]
                indices = views[0].indices.clone()
                runtime.drain()
                return snapshots, indices

            run()
            runtime.reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                snapshots, indices = run()
            runtime.reset()
            captures.append((graph, selection, write_ids, values, snapshots, indices))
        self.stream.synchronize()
        refs[0][0][33].fill_(19)
        for step in range(12):
            graph, selection, write_ids, values, snapshots, indices = captures[step % 2]
            selection.copy_(
                torch.arange(selection.numel(), device="cuda") + 32 + step * 64
            )
            write_ids.copy_(selection[:1])
            values.fill_(step + 31)
            if step == 6:
                self.stream.synchronize()
                for layer, storage in enumerate(runtime.storages):
                    storage.host_planes[0][0:2].fill_(91 + layer)
                    refs[layer][0][32:48].fill_(91 + layer)
                runtime.generations[2] += 1
                selection[:16] = torch.arange(32, 48, dtype=torch.int32, device="cuda")
                write_ids.copy_(selection[:1])
            graph.replay()
            refs[0][0][write_ids.long()] = values
            slots = indices.long()
            for layer in range(2):
                actual = snapshots[layer][slots // 8, slots % 8]
                self.assertTrue(torch.equal(actual, refs[layer][0][selection.long()]))
        self.assert_backing(runtime, refs)

    def test_drain_waits_on_callers_stream_in_eager_and_graph(self):
        payload = torch.zeros((), dtype=torch.uint8, device="cuda")

        class DelayedLayout(PagedRowLayout):
            def fetch(self, storage, *args, **kwargs):
                super().fetch(storage, *args, **kwargs)
                if storage is runtime.storages[1]:
                    torch.cuda._sleep(1_000_000)
                    storage.resident_planes[0].copy_(payload)

        runtime, _, _ = self.make_runtime(layout=DelayedLayout())
        consumer = torch.cuda.Stream()
        observed = torch.empty_like(runtime.storages[1].resident_planes[0])
        selection = torch.arange(32, 64, dtype=torch.int32, device="cuda")

        def run():
            self.begin(runtime, selection)
            consumer.wait_stream(self.stream)
            with torch.cuda.stream(consumer):
                runtime.drain()
                observed.copy_(runtime.storages[1].resident_planes[0])
            self.stream.wait_stream(consumer)

        run()
        self.assertTrue(observed.eq(payload).all().item())
        runtime.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            run()
        runtime.reset()
        for value in (37, 53, 79):
            payload.fill_(value)
            graph.replay()
            self.assertTrue(observed.eq(payload).all().item())

    def test_reset_preserves_backing_and_generations_and_guards_shapes(self):
        runtime, refs, _ = self.make_runtime(capacity=61)
        self.assertEqual(runtime.capacity, 64)
        self.assertEqual(runtime.maximum, 61)
        selection = torch.arange(32, 64, dtype=torch.int32, device="cuda")
        self.begin(runtime, selection)
        self.assert_rows(runtime, refs, selection)
        generations = runtime.generations.clone()
        runtime.reset()
        self.assertTrue(torch.equal(runtime.generations, generations))
        self.assertTrue(runtime.mapping.eq(-1).all().item())
        self.assert_backing(runtime, refs)
        with self.assertRaisesRegex(RuntimeError, "begin"):
            runtime.acquire(0)
        with self.assertRaisesRegex(ValueError, "max_selected_rows"):
            self.begin(runtime, torch.zeros(62, dtype=torch.int32, device="cuda"))
        with self.assertRaisesRegex(ValueError, "int32"):
            self.begin(runtime, selection.long())
        with self.assertRaisesRegex(ValueError, "plane count"):
            runtime.write(0, KVWrite(selection[:1], ()))
        with self.assertRaises(IndexError):
            runtime.write(2, KVWrite(selection[:0], (refs[0][0][:0],)))
        bad = SimpleNamespace(**vars(runtime.storages[1]))
        bad.generations = bad.generations.clone()
        with self.assertRaisesRegex(ValueError, "share"):
            SparseOffloadRuntime((runtime.storages[0], bad))

    def test_csa_compressed_entries_preserve_page_padding(self):
        runtime, refs, allocations = self.make_runtime(
            layers=1,
            block=64,
            page=32,
            planes=((torch.uint8, 584, 320),),
        )
        ids = torch.tensor(
            [[65, 129, 191, -1], [129, 192, 257, 258]], dtype=torch.int32, device="cuda"
        )
        self.begin(runtime, ids)
        writes = torch.randint(0, 256, (2, 584), dtype=torch.uint8, device="cuda")
        write_ids = torch.tensor([129, 192], dtype=torch.int32, device="cuda")
        runtime.write(0, KVWrite(write_ids, (writes,)))
        refs[0][0][write_ids.long()] = writes
        self.assert_rows(runtime, refs, ids)
        self.assert_backing(runtime, refs)
        self.assert_padding(allocations)

    def test_plans_use_descriptor_tags_and_distinguish_private_groups(self):
        first, _, _ = self.make_runtime(layers=3, planes=((torch.uint8, 16, 0),))
        second, _, _ = self.make_runtime(layers=3, planes=((torch.uint8, 32, 0),))
        storages = {}
        for tag, runtime in (("sparse_heads", first), ("csa_kv", second)):
            for layer, storage in enumerate(runtime.storages):
                storages[layer, tag] = storage
        descs = offload_descs({0: (1, 2)}, "sparse_heads")
        descs[0] = offload_descs({0: (0,)}, "sparse_heads")[0]
        descs[0][0].offload.runtime_group = None
        for layer, extra in zip(descs, offload_descs({0: (0, 1, 2)}, "csa_kv")):
            layer.extend(extra)
        cache = SimpleNamespace(
            get_offload_storage=lambda layer, tag: (
                storages[(layer, tag)] if (layer, tag) in storages else None
            )
        )
        plans = build_offload_plans(cache, descs)
        self.assertEqual(len(plans), 6)
        self.assertIsNot(
            plans[0, "sparse_heads"].runtime, plans[1, "sparse_heads"].runtime
        )
        self.assertIs(
            plans[1, "sparse_heads"].runtime, plans[2, "sparse_heads"].runtime
        )
        self.assertIsNot(plans[1, "sparse_heads"].runtime, plans[1, "csa_kv"].runtime)
        self.assertTrue(plans[0, "csa_kv"].begin)
        self.assertFalse(plans[0, "csa_kv"].drain)
        self.assertTrue(plans[2, "csa_kv"].drain)
        descs[0][0].offload.enabled = False
        with self.assertRaisesRegex(ValueError, "declaration/storage mismatch"):
            build_offload_plans(cache, descs)

    def test_invalid_row_ids_do_not_access_metadata_or_backing(self):
        runtime, _, _ = self.make_runtime()
        ids = torch.tensor(
            [-2, runtime.total_rows, 0x7FFFFFFF],
            dtype=torch.int32,
            device="cuda",
        )
        self.begin(runtime, ids)
        view = runtime.acquire(0)
        self.assertTrue(view.indices.eq(-1).all().item())
        self.assertNotEqual(runtime.error.item() & 1, 0)
        self.assertTrue(runtime.mapping.eq(-1).all().item())
        runtime.reset()
        storage = runtime.storages[0]
        before_host = storage.host_planes[0].clone()
        before_gpu = storage.resident_planes[0].clone()
        runtime.write(
            0, KVWrite(ids, (torch.zeros((3, 288), dtype=torch.uint8, device="cuda"),))
        )
        self.stream.synchronize()
        self.assertNotEqual(runtime.error.item() & 1, 0)
        self.assertTrue(torch.equal(before_host, storage.host_planes[0]))
        self.assertTrue(torch.equal(before_gpu, storage.resident_planes[0]))

    def test_invalid_request_identity_is_guarded(self):
        runtime, _, _ = self.make_runtime(capacity=8, requests=2)
        ids = torch.tensor([[32]], dtype=torch.int32, device="cuda")
        for key, request, error_bit in ((0x7FFFFFFF, 0, 4), (4, -1, 2), (4, 1, 2)):
            runtime.reset()
            runtime.begin(
                ids,
                request_keys=torch.tensor([key], dtype=torch.int32, device="cuda"),
                request_ids=torch.tensor([request], dtype=torch.int32, device="cuda"),
            )
            runtime.drain()
            self.assertNotEqual(runtime.error.item() & error_bit, 0)
            self.assertTrue(runtime.mapping.eq(-1).all().item())

    def test_private_quota_overflow_is_guarded(self):
        for policy in ("rr", "lru"):
            runtime, _, _ = self.make_runtime(capacity=8, requests=2, policy=policy)
            keys = torch.tensor([4, 6], dtype=torch.int32, device="cuda")
            queries = torch.arange(2, dtype=torch.int32, device="cuda")
            hbm = torch.tensor([[3]], dtype=torch.int32, device="cuda")
            runtime.begin(hbm, request_keys=keys[:1], request_ids=queries[:1])
            self.assertEqual(runtime.acquire(0).indices.item(), 3)
            self.assertEqual(runtime.error.item(), 0)
            over_quota = torch.arange(32, 37, dtype=torch.int32, device="cuda").view(
                1, 5
            )
            runtime.begin(over_quota, request_keys=keys[:1], request_ids=queries[:1])
            runtime.drain()
            self.assertNotEqual(runtime.error.item() & 16, 0)
            runtime.reset()
            host = torch.tensor([[32], [48]], dtype=torch.int32, device="cuda")
            runtime.begin(host, request_keys=keys, request_ids=queries)
            runtime.drain()
            self.assertEqual(runtime.error.item(), 0)

    def test_no_host_blocks(self):
        runtime, refs, _ = self.make_runtime(total=2)
        self.assertEqual(runtime.host_rows, 0)
        selection = torch.tensor([7, 17, 31, -1], dtype=torch.int32, device="cuda")
        self.begin(runtime, selection)
        self.assert_rows(runtime, refs, selection)

    def test_build_offload_plans_shares_owners_error_and_stream_across_runtimes(self):
        cache = make_offload_test_cache(False, 64)
        descs = offload_descs({0: (0,), 1: (1,)})
        plans = build_offload_plans(cache, descs)
        r0 = plans[0, "default"].runtime
        r1 = plans[1, "default"].runtime
        self.assertIsNot(r0, r1)
        self.assertEqual(r0.mapping.numel(), r0.host_rows)
        self.assertEqual(r1.mapping.numel(), r1.host_rows)
        self.assertEqual(r0.owners.data_ptr(), r1.owners.data_ptr())
        self.assertEqual(r0.error.data_ptr(), r1.error.data_ptr())
        self.assertEqual(r0.transfer_stream.cuda_stream, r1.transfer_stream.cuda_stream)
        model = GenericMoeModel.__new__(GenericMoeModel)
        torch.nn.Module.__init__(model)
        model.offload_plans = plans
        shared_error = model.sparse_kv_offload_error_tensor()
        self.assertIsNotNone(shared_error)
        self.assertEqual(shared_error.data_ptr(), r0.error.data_ptr())
        # Trigger an error in r1 and confirm it is observed via the shared error scalar.
        bad = torch.tensor([-2], dtype=torch.int32, device="cuda")
        self.begin(r1, bad)
        r1.drain()
        self.assertNotEqual(shared_error.item() & 1, 0)
        model.reset_sparse_kv_offload()
        self.assertEqual(shared_error.item(), 0)

    def test_select_fetch_tile_and_cta_defaults(self):
        self.assertEqual(_select_fetch_tile(144), (256, 32, 16))
        self.assertEqual(_select_fetch_tile(164), (256, 32, 16))
        self.assertEqual(_select_fetch_tile(1024), (1024, 8, 16))
        with self.assertRaisesRegex(ValueError, "max_fetch_ctas must be positive"):
            PagedRowLayout(0)
        unpaced, _, _ = self.make_runtime(layers=2, paced_fetch=False)
        paced, _, _ = self.make_runtime(layers=2, paced_fetch=True)
        self.assertEqual(unpaced.layout.max_fetch_ctas, DEFAULT_MAX_FETCH_CTAS)
        self.assertEqual(paced.layout.max_fetch_ctas, PACED_MAX_FETCH_CTAS)

    def test_paced_fetch_multi_layer_eager_fallback_and_cuda_graph(self):
        runtime, refs, allocations = self.make_runtime(
            capacity=64,
            layers=4,
            planes=((torch.uint8, 656, 0),),
            hbm=2,
            block=16,
            page=8,
            requests=2,
            paced_fetch=True,
        )
        ids = torch.tensor(
            [[0, 32, 64, 96, 128, -1], [16, 48, 80, 112, 144, 176]],
            dtype=torch.int32,
            device="cuda",
        )
        req_keys = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
        req_ids = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        valid = ids >= 0
        page = runtime.page_rows

        # Eager paced flow: begin launches only layer 0; prefetch advances lazily.
        runtime.begin(ids, request_keys=req_keys, request_ids=req_ids)
        self.assertEqual(runtime._last_launched_index, 0)
        self.assertEqual(runtime._next_fetch_index, 1)
        for layer in range(4):
            view = runtime.acquire(layer)
            runtime.prefetch(layer + 1)
            expected_last = min(layer + 1, 3)
            self.assertEqual(runtime._last_launched_index, expected_last)
            runtime.quiesce()
            slots = view.indices[valid].long()
            actual = view.planes[0][slots // page, slots % page]
            expected = refs[layer][0][ids[valid].long()]
            self.assertTrue(torch.equal(actual, expected))
        runtime.drain()

        # Fallback: skipping prefetch() still launches on demand in acquire().
        ids2 = torch.tensor(
            [[192, 208, 224, 240, -1, -1], [256, 272, 288, 304, 320, 336]],
            dtype=torch.int32,
            device="cuda",
        )
        runtime.begin(ids2, request_keys=req_keys, request_ids=req_ids)
        self.assertEqual(runtime._last_launched_index, 0)
        view2 = runtime.acquire(2)
        self.assertEqual(runtime._last_launched_index, 2)
        slots2 = view2.indices[ids2 >= 0].long()
        self.assertTrue(
            torch.equal(
                view2.planes[0][slots2 // page, slots2 % page],
                refs[2][0][ids2[ids2 >= 0].long()],
            )
        )
        runtime.drain()

        # reset() clears deferred fetch state cleanly.
        runtime.reset()
        self.assertIsNone(runtime._pending_fetch_ids)
        self.assertEqual(runtime._last_launched_index, -1)

        # CUDA Graph capture + replay with paced prefetch and quiesce.
        static_ids = ids.clone()
        static_keys = req_keys.clone()
        static_req_ids = req_ids.clone()
        captured_out = []

        def run_step():
            runtime.begin(
                static_ids, request_keys=static_keys, request_ids=static_req_ids
            )
            outs = []
            for layer in range(4):
                view = runtime.acquire(layer)
                runtime.prefetch(layer + 1)
                slots = view.indices.clamp(min=0).long()
                outs.append(view.planes[0][slots // page, slots % page].clone())
                runtime.quiesce()
            runtime.drain()
            return outs

        # Warmup outside capture
        _ = run_step()
        torch.cuda.synchronize()
        runtime.reset()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_out = run_step()

        for step_ids in (ids, ids2):
            static_ids.copy_(step_ids)
            graph.replay()
            torch.cuda.synchronize()
            step_valid = step_ids >= 0
            for layer in range(4):
                actual = captured_out[layer][step_valid]
                expected = refs[layer][0][step_ids[step_valid].long()]
                self.assertTrue(
                    torch.equal(actual, expected),
                    f"CUDA graph paced replay mismatch on layer {layer}",
                )
        self.assert_padding(allocations)

    def test_paced_fetch_plan_signature_and_env_override(self):
        base, _, _ = self.make_runtime(layers=2, planes=((torch.uint8, 16, 0),))
        storages = {(layer, "default"): base.storages[layer] for layer in range(2)}
        descs = offload_descs({0: (0, 1)}, "default")
        cache = SimpleNamespace(
            get_offload_storage=lambda layer, tag: storages[(layer, tag)]
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RTP_LLM_SPARSE_KV_OFFLOAD_PACED_FETCH", None)
            sig_off = offload_plan_signature(cache, descs, paced_fetch=False)
            sig_on = offload_plan_signature(cache, descs, paced_fetch=True)
            self.assertNotEqual(sig_off, sig_on)
            plans_off = build_offload_plans(cache, descs, paced_fetch=False)
            plans_on = build_offload_plans(cache, descs, paced_fetch=True)
            self.assertFalse(plans_off[0, "default"].runtime.paced_fetch)
            self.assertEqual(
                plans_off[0, "default"].runtime.layout.max_fetch_ctas,
                DEFAULT_MAX_FETCH_CTAS,
            )
            self.assertTrue(plans_on[0, "default"].runtime.paced_fetch)
            self.assertEqual(
                plans_on[0, "default"].runtime.layout.max_fetch_ctas,
                PACED_MAX_FETCH_CTAS,
            )
        with patch.dict(
            os.environ, {"RTP_LLM_SPARSE_KV_OFFLOAD_PACED_FETCH": "0"}, clear=False
        ):
            plans = build_offload_plans(cache, descs, paced_fetch=True)
            self.assertFalse(plans[0, "default"].runtime.paced_fetch)
        with patch.dict(
            os.environ, {"RTP_LLM_SPARSE_KV_OFFLOAD_PACED_FETCH": "1"}, clear=False
        ):
            plans = build_offload_plans(cache, descs, paced_fetch=False)
            self.assertTrue(plans[0, "default"].runtime.paced_fetch)

    def test_generic_moe_paced_fetch_detection_and_quiesce_hook(self):
        model = GenericMoeModel.__new__(GenericMoeModel)
        self.assertFalse(model._uses_paced_offload_fetch())
        model.moe_config = None
        self.assertFalse(model._uses_paced_offload_fetch())
        model.moe_config = SimpleNamespace(moe_strategy="auto")
        self.assertFalse(model._uses_paced_offload_fetch())
        model.moe_config = SimpleNamespace(moe_strategy="mega_moe")
        self.assertTrue(model._uses_paced_offload_fetch())
        model.moe_config = SimpleNamespace(moe_strategy="mega_moe_se")
        self.assertTrue(model._uses_paced_offload_fetch())

        # _offload_routed_moe_quiesce returns runtime.quiesce only when paced_fetch=True
        self.assertIsNone(_offload_routed_moe_quiesce(SimpleNamespace()))
        self.assertIsNone(
            _offload_routed_moe_quiesce(SimpleNamespace(offload_plan=None))
        )
        quiesce_fn = lambda: None
        rt_off = SimpleNamespace(paced_fetch=False, quiesce=quiesce_fn)
        rt_on = SimpleNamespace(paced_fetch=True, quiesce=quiesce_fn)
        self.assertIsNone(
            _offload_routed_moe_quiesce(
                SimpleNamespace(offload_plan=SimpleNamespace(runtime=rt_off))
            )
        )
        self.assertIs(
            _offload_routed_moe_quiesce(
                SimpleNamespace(offload_plan=SimpleNamespace(runtime=rt_on))
            ),
            quiesce_fn,
        )

        # GenericMoeLayer._forward_routed invokes before_routed_moe after _route and before fused_moe
        order = []
        moe = GenericMoeLayer.__new__(GenericMoeLayer)
        torch.nn.Module.__init__(moe)
        moe.use_unified_tp_allreduce = False
        moe.shared_expert = None
        moe._route = lambda hs: (order.append("route") or hs, hs)
        moe.fused_moe = lambda **kwargs: (
            order.append("fused_moe") or kwargs["hidden_states"]
        )
        moe._add_shared_expert = lambda hs, out, x_fp8, x_scale: out
        dummy = torch.zeros((2, 4), device="cuda")
        moe.forward(dummy, before_routed_moe=lambda: order.append("quiesce"))
        self.assertEqual(order, ["route", "quiesce", "fused_moe"])


class SparseMlaOffloadTest(_CudaStreamTestCase):
    seed = 93

    def test_warmup_release_allows_new_storage_and_preserves_mtp_wrapper_identity(self):
        from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel
        from rtp_llm.models_py.model_desc.glm5 import Glm5MoeModel

        def decode_resource(kv_cache):
            return SimpleNamespace(
                kv_cache=kv_cache, is_speculative=True, is_decode_role=True
            )

        for model_type in (GenericMoeModel, Glm5MoeModel, GenericMoeMTPModel):
            with self.subTest(model=model_type.__name__):
                model = model_type.__new__(model_type)
                torch.nn.Module.__init__(model)
                model.config = SimpleNamespace(
                    attn_config=SimpleNamespace(use_mla=True, is_sparse=True),
                    kv_cache_spec_descs=offload_descs({0: (0, 1)}),
                    gen_num_per_cycle=3,
                )
                model.parallelism_config = SimpleNamespace(prefill_cp_config=None)
                model.max_generate_batch_size = 4
                model.layers = []
                for _ in range(2):
                    attn = SimpleNamespace(
                        attn_config=SimpleNamespace(kv_cache_dtype=KvCacheDataType.BASE)
                    )
                    attn.configure_offload = MethodType(
                        MlaAttention.configure_offload, attn
                    )
                    model.layers.append(SimpleNamespace(self_attn=attn))
                warmup = make_offload_test_cache(False)
                model.initialize(decode_resource(warmup))
                runtime_ref = weakref.ref(model.offload_plans[0, "default"].runtime)
                staging_ref = weakref.ref(
                    model.layers[0].self_attn.offload_writer._pack_staging
                )
                self.assertEqual(staging_ref().numel(), 128 * 576)
                model.initialize(decode_resource(warmup))
                self.assertIs(model.offload_plans[0, "default"].runtime, runtime_ref())
                self.assertIs(
                    model.layers[0].self_attn.offload_writer._pack_staging,
                    staging_ref(),
                )
                if model_type is GenericMoeModel:
                    replacement = make_offload_test_cache(False)

                    def build_after_release(*args, **kwargs):
                        # Check at allocation time, not just the final live
                        # object count: two metadata generations must not overlap.
                        self.assertIsNone(runtime_ref())
                        self.assertIsNone(staging_ref())
                        return build_offload_plans(*args, **kwargs)

                    with patch(
                        "rtp_llm.models_py.modules.offload.plan.build_offload_plans",
                        side_effect=build_after_release,
                    ):
                        model.initialize(decode_resource(replacement))
                    runtime_ref = weakref.ref(model.offload_plans[0, "default"].runtime)
                    staging_ref = weakref.ref(
                        model.layers[0].self_attn.offload_writer._pack_staging
                    )
                model.initialize(decode_resource(None))
                model.release_kv_cache()  # Teardown is idempotent.
                self.assertIsNone(runtime_ref())
                self.assertIsNone(staging_ref())
                self.assertIsNone(model.kv_cache)
                self.assertEqual(model.offload_plans, {})
                production = make_offload_test_cache(False)
                model.initialize(decode_resource(production))
                self.assertEqual(
                    model.offload_plans[0, "default"].storage.generations.data_ptr(),
                    production.get_offload_storage(0, "default").generations.data_ptr(),
                )
                model.release_kv_cache()

    def test_plan_uses_physical_owner_resources(self):
        cache = make_offload_test_cache(False)
        plans = build_offload_plans(cache, offload_descs({0: (0,), 1: (1,)}))
        self.assertIsNot(plans[0, "default"].runtime, plans[1, "default"].runtime)
        self.assertEqual(
            plans[0, "default"].runtime.generations.data_ptr(),
            plans[1, "default"].runtime.generations.data_ptr(),
        )
        for plan in plans.values():
            self.assertEqual(
                (plan.storage_index, plan.begin, plan.drain),
                (0, True, True),
            )
        shared = build_offload_plans(cache, offload_descs({0: (0, 1)}))
        self.assertIs(shared[0, "default"].runtime, shared[1, "default"].runtime)
        self.assertEqual(
            (
                shared[0, "default"].begin,
                shared[0, "default"].drain,
                shared[1, "default"].begin,
                shared[1, "default"].drain,
            ),
            (True, False, False, True),
        )
        # The binding is read-only and its views retain the C++ allocation.
        with self.assertRaises(AttributeError):
            shared[0, "default"].storage.hbm_blocks = 3
        with self.assertRaisesRegex(RuntimeError, "get_offload_storage"):
            cache.get_layer_cache(0, "default")
        del cache
        shared[0, "default"].storage.host_planes[0].fill_(11)
        self.assertTrue(shared[0, "default"].storage.host_planes[0].eq(11).all().item())

    def test_forward_failure_joins_pending_fetch(self):
        class DelayedLayout(PagedRowLayout):
            def fetch(self, storage, *args, **kwargs):
                torch.cuda._sleep(20_000_000)
                super().fetch(storage, *args, **kwargs)

        cache = make_offload_test_cache(False)
        plan = build_offload_plans(cache, offload_descs({0: (0,)}))[0, "default"]
        plan.runtime.layout = DelayedLayout()
        storage = plan.runtime.storages[0]
        ids = torch.tensor(
            [storage.hbm_blocks * storage.rows_per_block],
            dtype=torch.int32,
            device="cuda",
        )
        model = GenericMoeModel.__new__(GenericMoeModel)
        torch.nn.Module.__init__(model)
        model.offload_plans = {(0, "default"): plan}

        def fail(inputs):
            self.begin(plan.runtime, ids)
            raise RuntimeError("injected after begin")

        model.embedding = fail
        with self.assertRaisesRegex(RuntimeError, "injected after begin"):
            model.forward(None)
        self.assertTrue(plan.runtime.transfer_stream.query())
        self.assertFalse(plan.runtime._started)

    def _compare_attention(self, fp8, graph, queries=1, top_k=128):
        tokens = 2 * queries
        cache = make_offload_test_cache(fp8, tokens * top_k)
        plan = build_offload_plans(cache, offload_descs({0: (0,)}))[0, "default"]
        storage = plan.runtime.storages[0]
        dtype = KvCacheDataType.FP8 if fp8 else KvCacheDataType.BASE
        writer = MlaKVCacheWriteOp(dtype)
        writer.configure_offload(storage, tokens)
        width = 656 if fp8 else 576
        total = int(storage.generations.shape[0]) * storage.rows_per_block
        full = torch.empty(
            (total // 128, 128, width),
            dtype=storage.resident_planes[0].dtype,
            device="cuda",
        )
        scale = torch.ones((), dtype=torch.float32, device="cuda")
        codec = "fp8_ds_mla" if fp8 else "auto"
        compute_ops.concat_and_cache_mla(
            torch.randn(total, 512, dtype=torch.bfloat16, device="cuda"),
            torch.randn(total, 64, dtype=torch.bfloat16, device="cuda"),
            full,
            torch.arange(total, dtype=torch.int64, device="cuda"),
            codec,
            scale,
        )
        storage.resident_planes[0][:4].copy_(full[:4])
        storage.host_planes[0].copy_(full[4:])
        storage.generations.fill_(1)
        op_class = SparseMlaFp8Op if fp8 else SparseMlaOp
        op = op_class(128, 512, 64, 128, 128, 1.0, top_k)
        reference = op_class(128, 512, 64, 128, 128, 1.0, top_k)
        batch_indice = torch.arange(2, dtype=torch.int32).repeat_interleave(queries)
        params = SimpleNamespace(
            batch_indice_d=batch_indice.cuda(),
            batch_indice_h=batch_indice,
            slot_mapping=(
                torch.tensor([300, 700], dtype=torch.int64, device="cuda")[:, None]
                + torch.arange(queries, device="cuda")
            ).flatten(),
        )
        table = torch.tensor(
            [list(range(2, 12)), list(range(4, 12)) + [2, 3]],
            dtype=torch.int32,
            device="cuda",
        )
        op.plan(params, table)
        reference.plan(params, table)
        topk = torch.randint(
            0, 1280, (tokens, 1, top_k), dtype=torch.int32, device="cuda"
        )
        topk[0, 0, 0] = 44
        topk[1, 0, 0] = 188
        topk[..., 1] = topk[..., 0]
        topk[..., 2:6] = torch.tensor([127, 128, 255, 256], device="cuda")
        topk[..., -1] = -1
        q = torch.randn(tokens, 128, 192, dtype=torch.bfloat16, device="cuda")
        ckv = torch.randn(tokens, 512, dtype=torch.bfloat16, device="cuda")
        rope = torch.randn(tokens, 64, dtype=torch.bfloat16, device="cuda")
        impl = SparseMlaImpl.__new__(SparseMlaImpl)
        impl.num_heads, impl.nope_head_dim = 128, 128
        impl.kv_lora_rank, impl.rope_head_dim = 512, 64
        impl.weights = [
            {W.mla_kc: torch.randn(128, 128, 512, dtype=q.dtype, device="cuda") * 0.02}
        ]
        impl.rope_impl = SimpleNamespace(forward=lambda *args: None)
        impl.rope_params = params
        impl.fmha_impl = op
        impl._apply_output_bmm = lambda output, layer_id: output
        transformed_q = impl._apply_input_bmm(q, 0)

        def run():
            self.begin(plan.runtime, op.translate_selection(topk))
            return impl.forward(
                q,
                ckv,
                rope,
                None,
                0,
                topk,
                offload_plan=plan,
                offload_writer=writer,
            )

        actual = run()
        captured = None
        if graph:
            plan.runtime.reset()
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured, stream=self.stream):
                actual = run()
            plan.runtime.reset()
        for step in range(3):
            ckv.add_(0.125)
            rope.add_(0.25)
            compute_ops.concat_and_cache_mla(
                ckv, rope, full, params.slot_mapping, codec, scale
            )
            # SparseMlaImpl passes this flat native view to the original path.
            expected = reference.forward(transformed_q, full.view(-1, 1, width), topk)
            if captured is None:
                actual = run()
            else:
                captured.replay()
            self.assertTrue(torch.isfinite(expected).all().item())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            packed = writer._pack_staging.view(torch.uint8).flatten(0, 1)[:tokens]
            expected_bytes = full.view(torch.uint8).flatten(0, 1)[params.slot_mapping]
            self.assertTrue(torch.equal(packed, expected_bytes))
        self.stream.synchronize()
        self.assertTrue(
            torch.equal(
                storage.host_planes[0].view(torch.uint8),
                full[4:].view(torch.uint8).cpu(),
            )
        )

    def test_bf16_attention_matches_original_eager_and_graph(self):
        for graph in (False, True):
            with self.subTest(graph=graph):
                self._compare_attention(False, graph)

    def test_fp8_attention_matches_original_eager_and_graph(self):
        for graph in (False, True):
            with self.subTest(graph=graph):
                self._compare_attention(True, graph)

    def test_fp8_verify_topk_2048_crosses_native_pages(self):
        for graph in (False, True):
            with self.subTest(graph=graph):
                self._compare_attention(True, graph, queries=4, top_k=2048)

    def test_dummy_writes_are_private_staging_only(self):
        for fp8 in (False, True):
            cache = make_offload_test_cache(fp8)
            plan = build_offload_plans(cache, offload_descs({0: (0,)}))[0, "default"]
            storage = plan.runtime.storages[0]
            writer = MlaKVCacheWriteOp(
                KvCacheDataType.FP8 if fp8 else KvCacheDataType.BASE
            )
            writer.configure_offload(storage, 4)
            params = SimpleNamespace(
                slot_mapping=torch.tensor(
                    [0, 1, 255, -1], dtype=torch.int64, device="cuda"
                )
            )
            ckv = torch.ones((4, 512), dtype=torch.bfloat16, device="cuda")
            rope = torch.ones((4, 64), dtype=torch.bfloat16, device="cuda")
            storage.host_planes[0].view(torch.uint8).fill_(13)
            storage.resident_planes[0].view(torch.uint8).fill_(19)
            for _ in range(2):
                plan.runtime.write(0, writer.pack(ckv, rope, params))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                plan.runtime.write(0, writer.pack(ckv, rope, params))
            graph.replay()
            self.stream.synchronize()
            self.assertTrue(writer._pack_backing_ids.eq(-1).all().item())
            self.assertTrue(
                storage.host_planes[0].view(torch.uint8).eq(13).all().item()
            )
            self.assertTrue(
                storage.resident_planes[0].view(torch.uint8).eq(19).all().item()
            )

    def test_shared_write_ids_follow_slot_mapping_on_graph_replay(self):
        cache = make_offload_test_cache(True)
        plans = build_offload_plans(cache, offload_descs({0: (0, 1)}))
        writers = []
        for layer in range(2):
            writer = MlaKVCacheWriteOp(KvCacheDataType.FP8)
            writer.configure_offload(plans[layer, "default"].storage, 4)
            writers.append(writer)
        storage = plans[0, "default"].storage
        block = storage.rows_per_block
        host = storage.hbm_blocks * block
        params = SimpleNamespace(
            slot_mapping=torch.tensor(
                [0, block, -1, host], dtype=torch.int64, device="cuda"
            )
        )
        ckv = torch.ones((4, 512), dtype=torch.bfloat16, device="cuda")
        rope = torch.ones((4, 64), dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            backing_ids = writers[0].pack_write_ids(params, ckv.shape[0])
            for writer in writers:
                data = writer.pack(ckv, rope, params, backing_ids=backing_ids)
                self.assertIs(data.backing_ids, backing_ids)
        graph.replay()
        self.assertEqual(backing_ids.tolist(), [-1, block, -1, host])
        params.slot_mapping.add_(1)
        graph.replay()
        self.assertEqual(backing_ids.tolist(), [-1, block + 1, -1, host + 1])

    def test_early_indexer_keeps_projection_output_unchanged(self):
        attention = MlaAttention.__new__(MlaAttention)
        torch.nn.Module.__init__(attention)
        attention.attn_config = SimpleNamespace(is_sparse=True)
        attention._fuse_kv_a_norm = False
        attention._fuse_q_a_norm_mode = "off"
        attention.q_lora_rank = attention.kv_lora_rank = attention.q_head_dim = 4
        attention.num_heads = attention.qk_rope_head_dim = attention.v_head_dim = 2
        attention.layer_idx = 0
        attention.offload_plan = None
        attention.offload_writer = None
        attention.reuse_topk_indices = False
        attention.parallelism_config = SimpleNamespace(get_attn_tp_size=lambda: 1)
        attention.fused_qkv_a_proj = torch.nn.Linear(16, 10, bias=False).cuda()
        attention.q_a_layernorm = torch.nn.LayerNorm(4).cuda()
        attention.q_b_proj = torch.nn.Linear(4, 8, bias=False).cuda()
        attention.kv_a_layernorm = torch.nn.LayerNorm(4).cuda()
        attention.o_proj = torch.nn.Identity()
        events = []
        attention.q_b_proj.register_forward_hook(lambda *args: events.append("q_b"))
        attention.kv_a_layernorm.register_forward_hook(
            lambda *args: events.append("kv_norm")
        )
        topk = torch.zeros((3, 1, 1), dtype=torch.int32, device="cuda")

        def indexer(*args, **kwargs):
            self.assertIs(args[2], caches["indexer_kv"])
            self.assertIs(args[3], indexer_fmha.fmha_params)
            events.append("indexer")
            return topk

        def forward(q, kv, rope, cache, layer, selected, **kwargs):
            events.append("attention")
            return q[:, :, :2] + kv.reshape(-1, 2, 2)

        attention.indexer = indexer
        routes = {}
        for tag, blocks in (("default", [2, 3, 4]), ("indexer_kv", [9, 10, 11])):
            impl = SparseMlaImpl.__new__(SparseMlaImpl)
            table = torch.tensor(blocks, dtype=torch.int32, device="cuda").view(3, 1)
            impl.fmha_params = SimpleNamespace(
                batch_indice_d=torch.arange(3, dtype=torch.int32, device="cuda"),
                slot_mapping=table[:, 0].to(torch.int64) * 128 + 7,
            )
            impl.rope_params = impl.fmha_params
            impl.attn_inputs = SimpleNamespace(is_prefill=False)
            impl.cp_params = None
            impl.fmha_impl = SparseMlaOp(2, 4, 2, 2, 128, 1.0, 1)
            impl.fmha_impl.plan(impl.fmha_params, table)
            routes[tag] = impl
        fmha, indexer_fmha = routes["default"], routes["indexer_kv"]
        fmha.forward = forward
        caches = {"default": LayerKVCache(), "indexer_kv": LayerKVCache()}
        hidden = torch.randn((3, 16), device="cuda")
        expected = attention(hidden, routes, caches)
        self.assertEqual(events, ["q_b", "kv_norm", "indexer", "attention"])
        events.clear()
        writes = []

        def begin(selection, *, request_keys, request_ids):
            torch.testing.assert_close(
                request_keys, torch.tensor([2, 3, 4], dtype=torch.int32, device="cuda")
            )
            torch.testing.assert_close(
                request_ids, torch.arange(3, dtype=torch.int32, device="cuda")
            )
            expected_ids = torch.tensor(
                [256, 384, 512], dtype=torch.int32, device="cuda"
            )
            torch.testing.assert_close(selection.flatten(), expected_ids)
            events.append("begin")

        def pack(kv, rope, params, *, backing_ids):
            self.assertIs(params, fmha.rope_params)
            self.assertIsNot(params.slot_mapping, indexer_fmha.rope_params.slot_mapping)
            torch.testing.assert_close(
                params.slot_mapping, torch.tensor([263, 391, 519], device="cuda")
            )
            torch.testing.assert_close(backing_ids, params.slot_mapping.to(torch.int32))
            return KVWrite(backing_ids, (kv, rope))

        # Keep the real SparseMlaImpl.forward so pack's parameter route is exercised.
        fmha.forward = MethodType(SparseMlaImpl.forward, fmha)
        fmha.nope_head_dim = 2
        fmha.rope_impl = SimpleNamespace(forward=lambda *args: None)
        fmha._apply_input_bmm = lambda q, layer: q
        fmha._apply_output_bmm = lambda output, layer: output
        fmha.fmha_impl.forward_resident = lambda q, view, layer_id: forward(
            q, view.planes[0], None, None, layer_id, topk
        )
        attention.offload_writer = SimpleNamespace(
            pack_write_ids=lambda params, n: params.slot_mapping[:n].to(torch.int32),
            pack=pack,
        )
        runtime = SimpleNamespace(
            begin=begin,
            write=lambda index, data: writes.append(data),
            acquire=lambda index: writes[-1],
            prefetch=lambda index: events.append(f"prefetch:{index}"),
            drain=lambda: None,
        )
        attention.offload_plan = LayerOffloadPlan(runtime, 0, True, True)
        caches["default"] = None
        actual = attention(hidden, routes, caches)
        self.assertEqual(
            events, ["indexer", "begin", "q_b", "kv_norm", "prefetch:1", "attention"]
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(len(writes), 1)

        events.clear()
        attention.layer_idx = 1
        attention.indexer = None
        attention.reuse_topk_indices = True
        attention.offload_plan = LayerOffloadPlan(runtime, 1, False, True)
        actual, reused = attention(
            hidden, routes, caches, prev_topk_indices=topk, return_topk=True
        )
        self.assertIs(reused, topk)
        self.assertEqual(events, ["prefetch:2", "q_b", "kv_norm", "attention"])
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(len(writes), 2)
        with self.assertRaisesRegex(RuntimeError, "needs previous top-k"):
            attention(hidden, routes, caches)

        attention.offload_plan = None
        indexer_fmha.is_sparse = lambda: False
        fmha.forward = forward
        caches["default"] = LayerKVCache()
        actual, reused = attention(hidden, routes, caches, return_topk=True)
        self.assertIsNone(reused)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
