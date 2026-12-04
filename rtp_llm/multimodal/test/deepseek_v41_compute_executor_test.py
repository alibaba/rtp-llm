"""Fixed compute policy and scheduler/process-boundary regression tests."""

import os
import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.multimodal.mm_batch_pipeline import PrefetchedMMBatch
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41 import deepseek_v41_vision as v


class Config:
    vision = dict(patch_size=2, downsample_ratio=2, max_image_tokens=64, min_pixels=16)
    text = dict(hidden_size=16)

    def vision_parameters(self):
        return dict(
            vision_dim=16,
            vision_n_heads=2,
            vision_inter_dim=16,
            vision_n_layers=2,
            vision_patch_size=2,
            vision_downsample_ratio=2,
            hidden_size=16,
            vision_rope_theta=10000.0,
        )


class FixedPolicyTest(unittest.TestCase):
    def setUp(self):
        self.model = v.DeepSeekV41VisionEmbedding(
            Config(), device="cpu", graph_max_entries=0, cache_reserved_bytes=0
        ).eval()
        self.images = [
            v._DecodedImage(torch.zeros(8, 8, 3, dtype=torch.uint8)) for _ in range(3)
        ]

    def test_fa4_varlen_role_policy_reaches_packed_attention(self):
        from rtp_llm.models_py.modules.dsv41 import vision_attention
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.packed_vision import (
            forward_packed_vit,
        )

        grids = [(2, 2), (2, 3)]
        patches = [torch.zeros(h * w, 3, 2, 2, dtype=torch.bfloat16) for h, w in grids]
        for block in self.model.vision.blocks:
            block.attn._attention_backend = "fa4"
        with (
            torch.inference_mode(),
            mock.patch.object(
                vision_attention,
                "apply_vision_fa4_varlen",
                side_effect=lambda q, *_args, **_kwargs: q,
            ) as launch,
        ):
            for enabled in (False, True):
                with self.subTest(enabled=enabled):
                    launch.reset_mock()
                    self.model.vision.tune_dyn_cross = enabled
                    forward_packed_vit(self.model.vision, patches, grids)
                    self.assertEqual(
                        [c.kwargs["tune_dyn_cross"] for c in launch.call_args_list],
                        [enabled] * len(self.model.vision.blocks),
                    )

    def test_fa4_varlen_policy_is_owned_by_each_gpu_model(self):
        for shared in (True, False):
            with self.subTest(shared=shared):
                model = v.DeepSeekV41VisionEmbedding(
                    Config(), device="cpu", gpu_shared=shared
                )
                self.assertEqual(model.vision.tune_dyn_cross, not shared)
                self.assertEqual(model._iso_spec["ctor_kwargs"]["gpu_shared"], shared)

    def test_isolated_patch_input_matches_cpu_preprocess_output(self):
        from PIL import Image

        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_processor import (
            preprocess_image,
        )

        rgb = self.images[0]
        patches, h, w, _, _ = preprocess_image(
            Image.new("RGB", (8, 8)), self.model.processor_config
        )
        runtime = v._RuntimeImage(patches, h, w)
        self.model._isolated_executor = executor = mock.Mock()
        groups = [[rgb, runtime], [runtime]]
        prepared = self.model._prepare_isolated_batch(
            groups, [v.MMUrlType.IMAGE] * len(groups)
        )
        self.assertIs(prepared, executor.prepare.return_value)
        payload, out_bytes = executor.prepare.call_args.args
        self.assertEqual(list(map(len, payload)), [2, 1])
        self.assertIs(payload[0][0][0], rgb.rgb)
        for matrix, grid in (payload[0][1], payload[1][0]):
            self.assertEqual(grid, (h, w))
            self.assertTrue(torch.equal(matrix, patches.flatten(1)))
        tokens = sum(self.model.estimate_work(g).output_tokens for g in groups)
        self.assertEqual(out_bytes, tokens * self.model.image_start.numel() * 2)

    def test_partition_preserves_images_and_order(self):
        self.assertEqual(
            [v._balsq_chunk_count(n) for n in [1, 7, 8, 41, 50]], [1, 1, 2, 2, 3]
        )
        for n in (8, 41, 50):
            parts = v._balsq_partition(
                [17 + (i * 997) % 4096 for i in range(n)], v._balsq_chunk_count(n)
            )
            self.assertEqual(sorted(i for part in parts for i in part), list(range(n)))
            self.assertTrue(all(part == sorted(part) for part in parts))

    def test_isolated_rgb_forwards_one_table_per_geometry(self):
        from dataclasses import replace

        image = self.images[0]
        tables = v.prepare_resize_tables((8, 8), (4, 4), patch_size=2)
        resized = replace(image, resize_tables=tables)
        self.model._isolated_executor = executor = mock.Mock()
        self.model._prepare_isolated_batch(
            [[resized, image], [resized]], [v.MMUrlType.IMAGE] * 2
        )
        supplied = executor.prepare.call_args.kwargs["resize_tables"]
        self.assertEqual(list(supplied), [((8, 8), (4, 4), 2)])
        self.assertIs(next(iter(supplied.values())), tables)

    def test_weights_are_padded_and_transposed_on_load(self):
        state = {k: torch.randn_like(t) for k, t in self.model.state_dict().items()}
        self.model.load_state_dict(state)
        w = self.model.vision.patch_embed.proj.weight
        self.assertEqual(w.shape[1], 64)
        self.assertTrue(torch.equal(w[:, :12], state["vision.patch_embed.proj.weight"]))
        self.assertTrue(bool((w[:, 12:] == 0).all()))
        attn = self.model.vision.blocks[0].attn
        self.assertTrue(torch.equal(attn._nn_wqkv, attn.wqkv.weight.t()))
        self.model.load_state_dict(
            state
        )  # strict reload restores checkpoint shape first
        self.assertEqual(self.model.vision.patch_embed.proj.weight.shape[1], 64)

    def test_prefetch_preserves_cpu_rgb_when_isolation_enabled(self):
        remote = mock.Mock()
        with (
            mock.patch.object(
                type(self.model),
                "_device",
                new_callable=mock.PropertyMock,
                return_value=torch.device("cuda:0"),
            ),
            mock.patch.dict(os.environ, {"V41_VISION_EXECUTOR_ISOLATION": "1"}),
            mock.patch.object(
                self.model, "_prepare_isolated_batch", return_value=remote
            ) as prepare,
        ):
            items = [
                SimpleNamespace(preprocess_result=im, mm_type=v.MMUrlType.IMAGE)
                for im in self.images
            ]
            batch = PrefetchedMMBatch([SimpleNamespace(work_items=items)])
            batch.prepare(self.model)
            inputs = batch.inputs_for(items)
            self.assertTrue(all(x.original.rgb.device.type == "cpu" for x in inputs))
            with mock.patch.object(
                self.model,
                "_consume_isolated_batch",
                return_value=[("embedding", [], [])],
            ) as consume:
                self.model.batched_embedding([inputs[2]], [v.MMUrlType.IMAGE])
                self.assertEqual(consume.call_args.args[1], [2])
                self.assertIs(consume.call_args.args[2][0], self.images[2])
            batch.close()
        remote.close.assert_called_once()
        prepare.assert_called_once()

    def test_framework_loader_binds_checkpoint_and_reload_stops_child(self):
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_mixin import (
            DeepSeekV41Mixin,
        )

        state = {k: torch.randn_like(t) for k, t in self.model.state_dict().items()}
        loader = SimpleNamespace(
            mm_part=self.model, weights=dict(state), ckpt_path="/tmp/vit-checkpoint"
        )
        DeepSeekV41Mixin.load_mm_weight(loader, torch.bfloat16, "cpu")
        self.assertEqual(self.model._iso_checkpoint, loader.ckpt_path)
        self.assertFalse(loader.weights)
        child = mock.Mock()
        self.model._isolated_executor = child
        self.model.load_state_dict(state)
        child.close.assert_called_once()
        self.assertIsNone(self.model._isolated_executor)
        self.assertIsNone(self.model._iso_checkpoint)

    def test_cancelled_subset_does_not_reuse_full_batch_lead(self):
        owner = v._PreparedVisionBatch(self.images, lead={"full_batch": True})
        outputs = [torch.zeros(1, 16)]
        with (
            mock.patch.object(self.model, "_ds_applies", return_value=True),
            mock.patch.object(
                self.model, "_encode_images_ds", return_value=outputs
            ) as encode,
        ):
            self.model.batched_embedding([owner.data_list[1]], [v.MMUrlType.IMAGE])
            self.assertIsNone(encode.call_args.kwargs["lead"])
        owner.close()

    def test_prepared_owner_has_no_reference_cycle(self):
        owner = v._PreparedVisionBatch(self.images, lead={"buffer": object()})
        ref = weakref.ref(owner)
        item = owner.data_list[0]
        del owner
        self.assertIsNone(ref())
        self.assertIsNone(item.batch())

    def test_child_failure_stops_before_fallback(self):
        client = mock.Mock()
        client.embed_prepared.side_effect = TimeoutError("injected")
        self.model._isolated_executor = client
        remote = SimpleNamespace(client=lambda: client)
        self.assertIsNone(
            self.model._consume_isolated_batch(remote, [0], self.images[:1])
        )
        client.close.assert_called_once()
        self.assertIsNone(self.model._isolated_executor)
        self.assertEqual(self.model.executor_stats()["isolation_fallbacks"], 1)

    def test_chunk_graph_respects_disabled_topology_and_entry_budget(self):
        chunks = [([0], [(2, 2)]), ([1], [(3, 3)])]
        with mock.patch.object(self.model, "_ds_graph_capture") as capture:
            for limit in (0, 1):
                self.model._packed_graph.max_entries = limit
                self.assertIsNone(
                    self.model._encode_images_ds_graph([], chunks, [None, None], None)
                )
            capture.assert_not_called()

    def test_chunk_graph_combined_budget_falls_back_after_eviction(self):
        self.model._packed_graph.max_entries = 4
        self.model._graph_max_bytes = 100
        chunks = [([0], [(2, 2)]), ([1], [(3, 3)])]
        with (
            mock.patch(
                "rtp_llm.utils.cuda_graph_gate.cuda_graph_gate.try_capture",
                return_value=nullcontext(True),
            ),
            mock.patch.object(self.model, "_graph_context", return_value="test"),
            mock.patch.object(
                self.model,
                "_ds_graph_capture",
                side_effect=lambda *args: dict(charged=60, done=mock.Mock()),
            ) as capture,
        ):
            for _ in range(2):
                self.assertIsNone(
                    self.model._encode_images_ds_graph([], chunks, [None, None], None)
                )
            self.assertEqual(capture.call_count, 2)
        self.assertEqual(len(self.model._ds_graph_cache), 1)
        self.assertEqual(len(self.model._ds_graph_failed), 1)
        self.assertTrue(
            self.model._ds_graph_failed.keys().isdisjoint(self.model._ds_graph_cache)
        )


class PinnedRgbUploadTest(unittest.TestCase):

    def test_host_allocation_failure_uses_regular_transfer(self):
        from rtp_llm.models_py.modules.dsv41 import vision_pinned_h2d as upload

        rgb = torch.zeros((2, 2, 3), dtype=torch.uint8)
        with (
            mock.patch.dict(upload._POOLS, clear=True),
            mock.patch.object(torch, "empty", side_effect=RuntimeError("pin failed")),
            mock.patch.object(torch.Tensor, "to", autospec=True) as copy,
        ):
            result = upload.pinned_rgb_to_device(rgb, "cuda:0")
            self.assertIs(result, copy.return_value)
            copy.assert_called_once_with(device=torch.device("cuda:0"))
            self.assertEqual(upload._POOLS[0], [])

    def test_busy_slots_fall_back_to_pageable_copy(self):
        from rtp_llm.models_py.modules.dsv41 import vision_pinned_h2d as upload

        rgb = torch.zeros((2, 2, 3), dtype=torch.uint8)
        device = torch.device("cuda:0")
        slots = [{"busy": True} for _ in range(upload._MAX_SLOTS)]
        with (
            mock.patch.dict(upload._POOLS, {0: slots}, clear=True),
            mock.patch.object(torch.Tensor, "to", autospec=True) as copy,
        ):
            self.assertIs(upload.pinned_rgb_to_device(rgb, device), copy.return_value)
            copy.assert_called_once_with(device=device)
        self.assertTrue(all(slot["busy"] for slot in slots))


class SharedMemoryOwnershipTest(unittest.TestCase):
    def make_client(self):
        import threading

        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.vision_executor_isolation import (
            IsolatedVisionExecutor,
        )

        client = IsolatedVisionExecutor.__new__(IsolatedVisionExecutor)
        client._state_lock = threading.Lock()
        client._control_lock = threading.Lock()
        client._execute_lock = threading.Lock()
        client._executing_batch = None
        client._buffers = {}
        client._free_buffers = []
        client._releasing = set()
        client._preparing = 0
        client._shm_allocations = 0
        client._closed = False
        client._failed = False
        client._timeout = 1
        client._control = mock.Mock()
        client._execution = mock.Mock()
        client._proc = mock.Mock(pid=None)
        client._receive = mock.Mock(return_value={"ok": True})
        self.addCleanup(client.close)
        return client

    def test_slots_reuse_and_close_unlinks_all(self):
        from multiprocessing import shared_memory

        client = self.make_client()
        groups = [[(torch.zeros(4, 4, 3, dtype=torch.uint8), (4, 4))]]
        a = client.prepare(groups, 64)
        b = client.prepare(groups, 64)
        names = [shm.name for pair in client._buffers.values() for shm in pair]
        with self.assertRaisesRegex(RuntimeError, "lookahead full"):
            client.prepare(groups, 64)
        a.close()
        client._control.send.assert_called_with(dict(op="drop", id=a.batch_id))
        b.close()
        c = client.prepare(groups, 64)
        c.close()
        self.assertEqual(client.buffer_stats()["allocations"], 4)
        self.assertEqual(client.buffer_stats()["cached"], 2)
        client.close()
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name)

    def test_mixed_rgb_and_patch_pack_survives_short_writes(self):
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41 import (
            vision_executor_isolation as isolation,
        )

        client = self.make_client()
        rgb = torch.arange(9, dtype=torch.uint8).reshape(1, 3, 3)
        patches = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3).T
        groups = [[(rgb, (2, 2))], [(patches, (1, 3))]]
        real_pwrite = os.pwrite
        for vectored in (False, True):

            def writev(fd, chunks, offset):
                return real_pwrite(fd, b"".join(chunks)[:5], offset)

            def write(fd, chunk, offset):
                return real_pwrite(fd, chunk[:5], offset)

            with (
                mock.patch.object(isolation.os, "pwrite", side_effect=write),
                mock.patch.object(
                    isolation.os, "pwritev", writev if vectored else None
                ),
            ):
                batch = client.prepare(groups, 64)
            message = client._control.send.call_args.args[0]
            inp = client._buffers[batch.batch_id][0]
            self.assertEqual(message["sizes"], [1, 1])
            self.assertEqual(
                message["layout"],
                [("rgb", 0, (1, 3, 3), (2, 2)), ("patch", 10, (3, 4), (1, 3))],
            )
            self.assertEqual(inp.buf[:9].tobytes(), rgb.numpy().tobytes())
            self.assertEqual(
                inp.buf[10:34].tobytes(),
                patches.contiguous().view(torch.uint8).numpy().tobytes(),
            )
            batch.close()

    def test_resize_table_tail_roundtrip_in_reused_slot(self):
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.vision_executor_isolation import (
            _read_resize_tables,
        )

        client = self.make_client()
        # Both axes resized, only horizontal, only vertical, and pad without resizing.
        geometries = [
            ((7, 9), (8, 12)),
            ((1, 3), (2, 4)),
            ((3, 1), (4, 2)),
            ((2, 2), (2, 2)),
        ]
        for pairs in (geometries, geometries[:1]):
            originals = {
                (source, target, 2): v.prepare_resize_tables(
                    source, target, patch_size=2
                )
                for source, target in pairs
            }
            group = [
                (torch.full((*source, 3), 197, dtype=torch.uint8), target)
                for source, target in pairs
            ]
            batch = client.prepare([group], 32, resize_tables=originals)
            msg = client._control.send.call_args.args[0]
            shm = client._buffers[batch.batch_id][0]
            pixel_bytes = sum(rgb.numel() for rgb, _ in group)
            self.assertEqual(bytes(shm.buf[:pixel_bytes]), b"\xc5" * pixel_bytes)
            restored = _read_resize_tables(shm, msg["resize_tables"])
            self.assertEqual(restored.keys(), originals.keys())
            for key, tables in restored.items():
                self.assertEqual(
                    (tables.source_hw, tables.target_hw, tables.patch_size), key
                )
                for name in ("horizontal", "vertical"):
                    expected = getattr(originals[key], name)
                    actual = getattr(tables, name)
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        for src, dst in zip(expected, actual):
                            self.assertEqual(dst.dtype, torch.int32)
                            self.assertTrue(torch.equal(src, dst))
                            self.assertEqual(dst.data_ptr() % 4, 0)
                self.assertIs(tables.normalization, originals[key].normalization)
            batch.close()
        self.assertEqual(client.buffer_stats()["allocations"], 2)

    def test_import_rejects_failed_generation_and_accepts_replacement(self):
        client = self.make_client()
        stored = object()
        with mock.patch(
            "torch.multiprocessing.reductions.rebuild_cuda_tensor",
            side_effect=[stored, RuntimeError("IPC disabled")],
        ):
            client._accept_output_offer(dict(output_offer=(1,), generation=1))
            self.assertIs(client._ipc_buffer, stored)
            client._execution.send.assert_called_with(dict(generation=1, accepted=True))
            client._accept_output_offer(dict(output_offer=(2,), generation=2))
        self.assertIsNone(client._ipc_buffer)
        client._execution.send.assert_called_with(dict(generation=2, accepted=False))

    def test_reused_output_has_independent_request_storage_and_order(self):
        client = self.make_client()
        source = torch.arange(12, dtype=torch.bfloat16)
        client._ipc_buffer = source.view(torch.uint8)
        client._ipc_generation = 1
        item = (torch.zeros(1, 1, 3, dtype=torch.uint8), (2, 2))
        batch = client.prepare([[item, item], [item]], 32)
        reply = dict(
            mode="cuda",
            generation=1,
            dtype="bfloat16",
            nbytes=24,
            shapes=[(1, 2), (2, 2), (3, 2)],
            compute_ms=1,
            dtoh_ms=0,
            d2d_ms=1,
            pid=42,
            stats={},
            peak_allocated_bytes=0,
            peak_reserved_bytes=0,
        )
        client._receive.return_value = reply
        client._control.send.reset_mock()
        with (
            mock.patch("torch.cuda.device", return_value=nullcontext()),
            mock.patch("torch.cuda.current_stream"),
        ):
            groups, stats = client.embed_prepared(batch, [1, 0], "cpu")
        self.assertEqual(client.buffer_stats()["cached"], 1)
        batch.close()
        client._control.send.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "no longer available"):
            client.embed_prepared(batch, [0], "cpu")
        source.fill_(-1)
        self.assertEqual(stats["mode"], "cuda")
        self.assertTrue(torch.equal(groups[0][0], torch.tensor([[0, 1]])))
        self.assertTrue(torch.equal(groups[1][1], torch.arange(6, 12).reshape(3, 2)))
        batch.close()

    def test_release_defers_reuse_until_consumer_finishes(self):
        client = self.make_client()
        batch = client.prepare(
            [[(torch.zeros(1, 1, 3, dtype=torch.uint8), (2, 2))]], 64
        )

        def consume(*args):
            batch.close()
            self.assertEqual(client.buffer_stats()["active"], 1)
            return 123

        with mock.patch.object(client, "_embed_owned", side_effect=consume):
            self.assertEqual(client.embed_prepared(batch, [0], "cpu"), 123)
        self.assertEqual(client.buffer_stats()["cached"], 1)

    def test_execution_error_is_propagated_and_channel_cannot_be_reused(self):
        client = self.make_client()
        item = (torch.zeros(1, 1, 3, dtype=torch.uint8), (2, 2))
        a = client.prepare([[item]], 32)
        b = client.prepare([[item]], 32)
        client._receive.side_effect = RuntimeError("forward or copy failed")
        with self.assertRaisesRegex(RuntimeError, "forward or copy failed"):
            client.embed_prepared(a, [0], "cpu")
        with self.assertRaisesRegex(RuntimeError, "no longer available"):
            client.embed_prepared(b, [0], "cpu")
        self.assertEqual(client._execution.send.call_count, 1)
        a.close()
        b.close()
        self.assertEqual(client.buffer_stats()["cached"], 0)

    def test_grown_slot_replaces_old_input_and_reuses_new_capacity(self):
        from multiprocessing import shared_memory

        client = self.make_client()

        def prepare(width):
            rgb = torch.arange(3 * width, dtype=torch.uint8).reshape(1, width, 3)
            batch = client.prepare([[(rgb, (1, width))]], 32)
            shm = client._buffers[batch.batch_id][0]
            self.assertEqual(bytes(shm.buf[: rgb.numel()]), rgb.numpy().tobytes())
            batch.close()
            return shm.name

        small = prepare(2)
        large = prepare(7)
        self.assertNotEqual(small, large)
        self.assertEqual(large, prepare(3))
        self.assertEqual(client.buffer_stats()["cached"], 1)
        with self.assertRaises(FileNotFoundError):
            shared_memory.SharedMemory(name=small)

    def test_control_timeout_retires_active_and_cached_slots(self):
        from multiprocessing import shared_memory

        group = [[(torch.zeros(1, 2, 3, dtype=torch.uint8), (1, 2))]]
        for operation in ("prepare", "drop"):
            with self.subTest(operation=operation):
                client = self.make_client()
                first = client.prepare(group, 16)
                second = client.prepare(group, 16)
                names = [s.name for pair in client._buffers.values() for s in pair]
                second.close()
                client._receive.side_effect = TimeoutError("late control reply")
                with self.assertRaises(TimeoutError):
                    if operation == "prepare":
                        client.prepare(group, 16)
                    else:
                        first.close()
                self.assertTrue(client._closed)
                sends = client._control.send.call_count
                with self.assertRaises(RuntimeError):
                    client.prepare(group, 16)
                self.assertEqual(client._control.send.call_count, sends)
                self.assertEqual(client.buffer_stats()["bytes"], 0)
                for name in names:
                    with self.assertRaises(FileNotFoundError):
                        shared_memory.SharedMemory(name=name)

    def test_prepare_failure_unlinks_owned_segments(self):
        from multiprocessing import shared_memory

        client = self.make_client()
        client._receive.side_effect = TimeoutError("injected")
        groups = [[(torch.zeros(4, 4, 3, dtype=torch.uint8), (4, 4))]]
        with self.assertRaises(TimeoutError):
            client.prepare(groups, 64)
        message = client._control.send.call_args.args[0]
        self.assertFalse(client._buffers)
        self.assertEqual(client._preparing, 0)
        for field in ("input", "output"):
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=message[field])


if __name__ == "__main__":
    unittest.main()
