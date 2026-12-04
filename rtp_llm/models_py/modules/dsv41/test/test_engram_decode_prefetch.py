"""Decode prefetch ownership, changed graph inputs, batch switching and reload."""

import ast
import gc
import os
import unittest
import uuid
import weakref
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.dsv41 import _engram_decode_prefetch as prefetch


class DecodePrefetchCPU(unittest.TestCase):
    def test_enabled_by_default_with_explicit_opt_out(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(prefetch.enabled())
            with patch.dict(os.environ, {"DSV41_DECODE_ENGRAM_PREFETCH": "0"}):
                self.assertFalse(prefetch.enabled())
            with patch.dict(os.environ, {"DSV41_DECODE_ENGRAM_PREFETCH": "1"}):
                self.assertTrue(prefetch.enabled())

    def test_disabled_lookup_without_device_tables_skips_verify_fork_and_cuda(self):
        embedding = SimpleNamespace(_device_scale_lease=None)
        model = SimpleNamespace(
            layers=[SimpleNamespace(engram=SimpleNamespace(embed_tokens=embedding))]
        )
        forked = Mock()
        with (
            patch.dict(
                os.environ,
                {
                    "DSV41_ENGRAM_DEVICE_SCALES": "0",
                    "DSV41_DECODE_ENGRAM_PREFETCH": "0",
                },
                clear=True,
            ),
            patch.object(torch.cuda, "current_stream") as current,
            patch.object(torch.cuda, "is_current_stream_capturing") as capturing,
        ):
            work = prefetch.DecodeEngramPrefetch(model, object())
            work.start_verify_lookup(forked)
            work.before_layer(0)
            work.close()
        forked.assert_not_called()
        current.assert_not_called()
        capturing.assert_not_called()

    def test_cold_capture_falls_back_without_creating_stream(self):
        module = SimpleNamespace(
            q_weight=SimpleNamespace(is_cuda=True),
            embed_tokens=SimpleNamespace(_uva=object(), _pinned=object()),
        )
        with (
            patch.dict(os.environ, {"DSV41_DECODE_ENGRAM_PREFETCH": "1"}),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(torch.cuda, "Stream") as stream,
        ):
            self.assertIsNone(prefetch.prepare(module))
        stream.assert_not_called()

    def test_replay_preparation_rejects_reload_before_metadata_update(self):
        root = Path(__file__).resolve().parents[1]
        for source in ("decode/decode_fmha_impl.py", "fp8/decode/decode_fmha_impl.py"):
            tree = ast.parse((root / source).read_text())
            methods = []
            for cls in tree.body:
                match cls:
                    case ast.ClassDef(body=body):
                        for node in body:
                            match node:
                                case ast.FunctionDef(name="prepare_cuda_graph"):
                                    methods.append(node)
            method = methods[0]
            for node in ast.walk(method):
                match node:
                    case ast.arg():
                        node.annotation = None
            method.returns = None
            namespace = {}
            exec(
                compile(ast.Module(body=[method], type_ignores=[]), source, "exec"),
                namespace,
            )
            owner = SimpleNamespace(
                validate=Mock(side_effect=RuntimeError("stale table"))
            )
            runner = SimpleNamespace(
                metadata=SimpleNamespace(_engram_decode_tables=owner)
            )
            kwargs = {"valid_request_count": 1} if source.startswith("fp8/") else {}
            with (
                self.subTest(source=source),
                self.assertRaisesRegex(RuntimeError, "stale table"),
            ):
                namespace["prepare_cuda_graph"](runner, None, **kwargs)
            owner.validate.assert_called_once()

    def test_graph_owns_old_table_and_rejects_reload(self):
        model = torch.nn.Module()
        lease = object()
        embedding = SimpleNamespace(
            _uva=object(),
            _pinned=object(),
            _device_scale_lease=lease,
            _device_scale_resources=lambda: lease,
        )
        module = SimpleNamespace(embed_tokens=embedding)
        model.layers = [SimpleNamespace(engram=module)]
        state = prefetch._TableSnapshot(embedding)
        resources = prefetch._GraphTables(model, ((0, module, state),))
        reference = weakref.ref(state)
        resources.validate()
        original_uva = embedding._uva
        for change in ("uva", "lease", "embedding", "module"):
            with self.subTest(change=change):
                if change == "uva":
                    embedding._uva = object()
                elif change == "lease":
                    embedding._device_scale_lease = object()
                elif change == "embedding":
                    module.embed_tokens = object()
                else:
                    model.layers[0].engram = object()
                with self.assertRaisesRegex(
                    RuntimeError, "recreate decode CUDA graphs"
                ):
                    resources.validate()
                embedding._uva = original_uva
                embedding._device_scale_lease = lease
                module.embed_tokens = embedding
                model.layers[0].engram = module
        del state
        gc.collect()
        self.assertIsNotNone(reference())
        del resources
        gc.collect()
        self.assertIsNone(reference())

    def test_close_joins_abandoned_work_and_clears_only_its_own_pending(self):
        pending = object()
        module = SimpleNamespace(_lookup_work=pending)
        work = SimpleNamespace(module=module, wait=Mock())
        plan = prefetch.DecodeEngramPrefetch.__new__(prefetch.DecodeEngramPrefetch)
        plan.work = [work]
        plan.close()
        work.wait.assert_called_once()
        self.assertIs(module._lookup_work, pending)
        module._lookup_work = work
        plan.work = [work]
        plan.close()
        self.assertIsNone(module._lookup_work)


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
class DecodePrefetchCUDA(unittest.TestCase):
    def setUp(self):
        from rtp_llm.models_py.modules.dsv41.engram import (
            Engram,
            EngramLayout,
            HostEngramEmbedding,
            NgramHashState,
            _PinnedSharedTable,
        )

        self.context = patch.dict(os.environ, {"DSV41_DECODE_ENGRAM_PREFETCH": "1"})
        self.context.start()
        self.addCleanup(self.context.stop)
        os.environ.pop("DSV41_ENGRAM_DEVICE_SCALES", None)
        torch.manual_seed(20261022)
        self.layout = EngramLayout(
            dict(
                engram_layer_ids=[1, 14],
                engram_num_embeddings=[4000, 4000],
                engram_max_ngram_size=4,
                engram_n_heads=2,
                engram_head_dim=32,
                engram_compressed_vocab_size=32,
                engram_pad_token_id=2,
                engram_vocab_size=32,
            )
        )
        self.hash = NgramHashState(
            self.layout, token_map=list(range(32)), device="cuda"
        )
        self.model = torch.nn.Module()
        self.model.layers = [
            SimpleNamespace(engram=None, engram_hashes=None) for _ in range(15)
        ]
        self.sources = []
        for index, layer in enumerate((1, 14)):
            weight = torch.randn(4000, 32).to(torch.float8_e4m3fn)
            scales = torch.randint(125, 129, (4000, 1), dtype=torch.uint8)
            pinned = _PinnedSharedTable(
                weight, scales, "decode-test-" + uuid.uuid4().hex, "cuda"
            )
            embedding = HostEngramEmbedding(pinned.weight, pinned.scales, pinned=pinned)
            module = Engram(
                self.layout,
                index,
                embedding,
                torch.nn.Linear(
                    192, 96, bias=False, device="cuda", dtype=torch.bfloat16
                ),
                torch.randn(2, 32, device="cuda", dtype=torch.bfloat16),
                torch.randn(2, 32, device="cuda", dtype=torch.bfloat16),
                1e-20,
            )
            self.model.layers[layer].engram = module
            self.sources.append((weight, scales))

    @torch.inference_mode()
    def test_default_device_scales_and_explicit_host_fallback_are_equivalent(self):
        from rtp_llm.models_py.modules.dsv41.engram import HostEngramEmbedding

        ids = torch.tensor([[0, 7, -1], [3999, 17, 4000]], device="cuda")
        for layer in (1, 14):
            embedding = self.model.layers[layer].engram.embed_tokens
            pinned = embedding._pinned
            self.assertIsNotNone(embedding._device_scale_lease)
            self.assertEqual(embedding._uva[1].dtype, torch.uint8)
            self.assertNotEqual(
                embedding._uva[1].data_ptr(), pinned.cuda_view(pinned.scales).data_ptr()
            )
            torch.testing.assert_close(embedding._uva[1].cpu(), pinned.scales)
            with patch.dict(os.environ, {"DSV41_ENGRAM_DEVICE_SCALES": "0"}):
                fallback = HostEngramEmbedding(
                    pinned.weight, pinned.scales, pinned=pinned
                )
            self.assertIsNone(fallback._device_scale_lease)
            self.assertEqual(
                fallback._uva[1].data_ptr(), pinned.cuda_view(pinned.scales).data_ptr()
            )
            actual = embedding(ids, ids.device)
            torch.testing.assert_close(
                actual, fallback(ids, ids.device), rtol=0, atol=0
            )
            self.assertEqual(torch.count_nonzero(actual[:, 2]).item(), 0)

    def _run(self, windows, hidden, metadata, asynchronous):
        hashes = self.hash(windows)
        for index, layer in enumerate((1, 14)):
            self.model.layers[layer].engram_hashes = hashes[:, index].contiguous()
        with patch.dict(
            os.environ, {"DSV41_DECODE_ENGRAM_PREFETCH": "1" if asynchronous else "0"}
        ):
            plan = prefetch.DecodeEngramPrefetch(self.model, metadata)
        outputs = []
        try:
            for index, layer in enumerate(self.model.layers):
                if plan is not None:
                    plan.before_layer(index)
                if layer.engram is not None:
                    outputs.append(
                        layer.engram(
                            hidden.clone(), layer.engram_hashes, windows[:, 0] >= 0
                        )
                    )
            return outputs
        finally:
            if plan is not None:
                plan.close()

    @torch.inference_mode()
    def test_replay_changes_hashes_padding_and_switches_batch_graphs(self):
        graphs = []
        for asynchronous, (batch, span) in product(
            (False, True), ((1, 1), (1, 6), (7, 6), (64, 6))
        ):
            rows = batch * span
            metadata = SimpleNamespace(batch_size=batch, q_len_per_req=span)
            windows = torch.full((rows, 4), 7, device="cuda", dtype=torch.int32)
            hidden = torch.randn(rows, 2, 32, device="cuda", dtype=torch.bfloat16)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run(windows, hidden, metadata, asynchronous)
                expected = self._run(windows, hidden, metadata, False)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = self._run(windows, hidden, metadata, asynchronous)
            graphs.append(
                (
                    graph,
                    metadata,
                    windows,
                    hidden,
                    outputs,
                    [x.data_ptr() for x in outputs],
                )
            )
        for replay in range(12):
            # Revisit smaller graphs after larger ones; output storage is per graph.
            for graph, metadata, windows, hidden, outputs, pointers in graphs[
                :: (-1 if replay % 2 else 1)
            ]:
                windows.fill_((replay * 7 + 3) % 32)
                windows[::3] = -1
                hidden.normal_()
                metadata._engram_decode_tables.validate()
                graph.replay()
                expected = self._run(windows, hidden, metadata, False)
                torch.cuda.synchronize()
                self.assertEqual([x.data_ptr() for x in outputs], pointers)
                for actual, reference in zip(outputs, expected):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    @torch.inference_mode()
    def test_unsupported_layout_cross_stream_capture_falls_back(self):
        metadata = SimpleNamespace(batch_size=1, q_len_per_req=6)
        windows = torch.full((6, 4), 7, device="cuda", dtype=torch.int32)
        hidden = torch.randn(6, 2, 32, device="cuda", dtype=torch.bfloat16)
        self._run(windows, hidden, metadata, True)
        origin, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        origin.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=origin):
            hashes = self.hash(windows)
            for index, layer in enumerate((1, 14)):
                self.model.layers[layer].engram_hashes = hashes[:, index].contiguous()
            plan = prefetch.DecodeEngramPrefetch(self.model, metadata)
            plan.before_layer(0)
            consumer.wait_stream(origin)
            with torch.cuda.stream(consumer):
                layer = self.model.layers[1]
                output = layer.engram(hidden.clone(), layer.engram_hashes)
            origin.wait_stream(consumer)
            # This small BF16 test layout stays serial under the new policy.
            plan.before_layer(10)
            self.assertEqual(plan.work, [])
            plan.close()
        for token in (3, 11, 7):
            windows.fill_(token)
            graph.replay()
            expected = self._run(windows, hidden, metadata, False)[0]
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            self.assertTrue(
                all(
                    layer.engram._lookup_work is None
                    for layer in self.model.layers
                    if layer.engram is not None
                )
            )

    @torch.inference_mode()
    def test_reload_keeps_old_uva_alive_and_recaptures_new_table(self):
        from rtp_llm.models_py.modules.dsv41.engram import (
            HostEngramEmbedding,
            _PinnedSharedTable,
        )

        metadata = SimpleNamespace(batch_size=2, q_len_per_req=6)
        windows = torch.full((12, 4), 7, device="cuda", dtype=torch.int32)
        hidden = torch.randn(12, 2, 32, device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._run(windows, hidden, metadata, True)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            old_outputs = self._run(windows, hidden, metadata, True)
        graph.replay()
        old_values = [x.clone() for x in old_outputs]
        torch.cuda.synchronize()
        module = self.model.layers[14].engram
        old_pinned = weakref.ref(module.embed_tokens._pinned)
        weight, scales = self.sources[1]
        replacement = _PinnedSharedTable(
            (-weight.float()).to(torch.float8_e4m3fn),
            scales,
            "decode-reload-" + uuid.uuid4().hex,
            "cuda",
        )
        module.embed_tokens = HostEngramEmbedding(
            replacement.weight, replacement.scales, pinned=replacement
        )
        gc.collect()
        self.assertIsNotNone(old_pinned())
        with self.assertRaisesRegex(RuntimeError, "recreate decode CUDA graphs"):
            metadata._engram_decode_tables.validate()
        # The retained old capture is still memory-safe until the runner drops it.
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference in zip(old_outputs, old_values):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        new_metadata = SimpleNamespace(batch_size=2, q_len_per_req=6)
        with torch.cuda.stream(stream):
            self._run(windows, hidden, new_metadata, True)
        stream.synchronize()
        new_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(new_graph, stream=stream):
            new_outputs = self._run(windows, hidden, new_metadata, True)
        new_graph.replay()
        expected = self._run(windows, hidden, new_metadata, False)
        torch.cuda.synchronize()
        for actual, reference in zip(new_outputs, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertFalse(torch.equal(new_outputs[1], old_values[1]))
        del graph, metadata
        gc.collect()
        self.assertIsNone(old_pinned())


if __name__ == "__main__":
    unittest.main()
