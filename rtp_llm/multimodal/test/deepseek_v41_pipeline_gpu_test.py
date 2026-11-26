"""New RGB transfer/graph paths vs unchanged eager path; never writes golden."""

import json
import os
import sys
import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from rtp_llm.config.dsv41_config import V41Config
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_processor import (
    _rgb_tensor,
)
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_vision import (
    DeepSeekV41VisionEmbedding,
    _DecodedImage,
)
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.packed_graph import (
    PackedVisionGraph,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType


class PipelineGPUExactTest(unittest.TestCase):
    def check_outputs(self, embeddings, expected, label):
        self.assertEqual(len(embeddings), len(expected), label)
        for actual, want in zip(embeddings, expected):
            actual = actual.cpu()
            self.assertEqual(actual.shape, want.shape, label)
            self.assertEqual(actual.dtype, want.dtype, label)
            self.assertTrue(torch.isfinite(actual).all(), label)
            self.assertTrue(
                torch.equal(
                    actual.contiguous().view(torch.uint8),
                    want.contiguous().view(torch.uint8),
                ),
                label,
            )

    @torch.inference_mode()
    def test_tuning_large_batch_and_grouped_cpu_inputs(self):
        """192-image eager/graph paths versus the explicit 126-image reference."""
        self.assertTrue(torch.cuda.is_available(), "GPU gate must not skip")
        self.assertEqual(os.environ.get("GPU_COUNT"), "1")
        self.assertEqual(os.environ.get("WORLD_SIZE"), "1")
        torch.cuda.set_device(0)
        torch.set_num_threads(8)
        checkpoint = os.environ["DSV41_VISUAL_CHECKPOINT"]
        model = DeepSeekV41VisionEmbedding(
            V41Config.from_path(checkpoint), device="cuda:0"
        )
        model.eval().requires_grad_(False)
        model.load_checkpoint(checkpoint)
        self.assertTrue(model.get_preprocess_params()["gpu_preprocess"])
        self.assertTrue(model.packed_forward_stats()["enabled"])
        self.assertIsInstance(model._packed_graph, PackedVisionGraph)
        model._packed_graph = None  # Explicit eager reference; no env toggle.
        self.assertEqual(model._packed_max_images, sys.maxsize)
        paths = json.loads(os.environ["DSV41_JPEG_PATHS"])
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(_DecodedImage(_rgb_tensor(image)))
        self.assertEqual(len(images), 2)
        media = [
            MultimodalInput(path, MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig())
            for path in paths
        ]
        decoded_group = model.preprocess_input(
            media,
            SimpleNamespace(download_headers="", mm_image_max_file_size_kb=-1),
            **model.get_preprocess_params(),
        )
        for got, want in zip(decoded_group, images):
            self.assertTrue(torch.equal(got.rgb, want.rgb))
        count = 192
        sequence = images * (count // 2)

        def baseline(items):
            graph = model._packed_graph
            cap = model._packed_max_images
            model._packed_graph = None
            # The original JPEG fixture had 8400 patches/image: the former
            # 1061888 patch ceiling split this batch at 126, not 128.
            model._packed_max_images = 126
            try:
                return [
                    value[0].cpu()
                    for value in model.batched_embedding(
                        items, [MMUrlType.IMAGE] * len(items)
                    )
                ]
            finally:
                model._packed_max_images = cap
                model._packed_graph = graph

        def check_groups(outputs, expected, label):
            embeddings = []
            for group, *_ in outputs:
                embeddings.extend(group if isinstance(group, list) else [group])
            self.check_outputs(embeddings, expected, label)

        expected = baseline(sequence)
        model._packed_max_images = count
        grouped = [decoded_group] * (count // 2)
        staged = model.prepare_embedding_batch(
            grouped, [MMUrlType.IMAGE] * len(grouped)
        )
        self.assertIsNotNone(staged)
        try:
            staged.wait()
            got = model.batched_embedding(
                staged.data_list, [MMUrlType.IMAGE] * len(grouped)
            )
            check_groups(got, expected, "CPU_group2_upload_eager192_vs_old126_chunks")
        finally:
            staged.close()
        del got, staged
        model._packed_graph = PackedVisionGraph(
            count, count * 8400, max_bytes=200 * 1024**3
        )
        self.assertEqual(
            model._packed_graph.effective_batch_images(model._vit_grid(images[0])),
            count,
        )
        got = model.batched_embedding(grouped, [MMUrlType.IMAGE] * len(grouped))
        check_groups(got, expected, "CPU_group2_graph192_vs_old126_chunks")
        self.assertTrue(model.run_embedding_idle_work())
        changed = list(reversed(sequence))
        changed_expected = baseline(changed)
        changed_groups = [list(reversed(decoded_group))] * (count // 2)
        staged = model.prepare_embedding_batch(
            changed_groups, [MMUrlType.IMAGE] * len(changed_groups)
        )
        self.assertIsNotNone(staged)
        try:
            staged.wait()
            replay = model.batched_embedding(
                staged.data_list, [MMUrlType.IMAGE] * len(changed_groups)
            )
            check_groups(
                replay, changed_expected, "CPU_group2_upload_graph192_changed_order"
            )
            check_groups(got, expected, "prior_graph_outputs_owned")
        finally:
            staged.close()
        self.assertEqual(model.packed_graph_stats()["captures"], 1)
        self.assertEqual(model.packed_graph_stats()["replays"], 1)
        self.assertEqual(model.input_transfer_stats()["budget_fallbacks"], 0)

    @torch.inference_mode()
    def test_real_weights_rgb_handoff_and_patch_limited_graph(self):
        self.assertTrue(torch.cuda.is_available(), "GPU gate must not skip")
        self.assertEqual(os.environ.get("GPU_COUNT"), "1")
        self.assertEqual(os.environ.get("WORLD_SIZE"), "1")
        torch.cuda.set_device(0)
        torch.set_num_threads(8)
        checkpoint = os.environ["DSV41_VISUAL_CHECKPOINT"]
        model = DeepSeekV41VisionEmbedding(
            V41Config.from_path(checkpoint), device="cuda:0"
        )
        model.eval().requires_grad_(False)
        model.load_checkpoint(checkpoint)
        self.assertTrue(model.get_preprocess_params()["gpu_preprocess"])
        self.assertTrue(model.packed_forward_stats()["enabled"])
        self.assertIsInstance(model._packed_graph, PackedVisionGraph)
        model._packed_graph = None  # Start with the unchanged eager reference.
        self.assertEqual(model._packed_max_images, sys.maxsize)
        images = []
        for path in json.loads(os.environ["DSV41_JPEG_PATHS"]):
            with Image.open(path) as image:
                images.append(_DecodedImage(_rgb_tensor(image)))
        self.assertEqual(len(images), 2)
        images.append(_DecodedImage(images[0].rgb[:192, :224].contiguous()))

        def reference(batch):
            return [
                value[0].cpu()
                for value in model.batched_embedding(
                    batch, [MMUrlType.IMAGE] * len(batch)
                )
            ]

        def check(outputs, expected, label):
            self.check_outputs([item[0] for item in outputs], expected, label)

        for order in ([0, 1], [0, 2, 1], [0, 1] * 63):
            batch = [images[index] for index in order]
            expected = reference(batch)
            staged = model.prepare_embedding_batch(
                batch, [MMUrlType.IMAGE] * len(batch)
            )
            self.assertIsNotNone(staged, "new transfer path must actually execute")
            other = torch.cuda.Stream()
            try:
                with torch.cuda.stream(other):
                    staged.wait()
                    got = model.batched_embedding(
                        staged.data_list, [MMUrlType.IMAGE] * len(batch)
                    )
                # close waits H2D, not forward; record_stream protects device inputs.
                staged.close()
                torch.cuda.current_stream().wait_stream(other)
                check(got, expected, f"upload_cross_stream_B{len(batch)}")
            finally:
                staged.close()

        # Cancellation before a consumer waits must safely retire pinned storage.
        cancelled = model.prepare_embedding_batch(images[:2], [MMUrlType.IMAGE] * 2)
        cancelled.close()
        cancelled.close()

        batch = [images[i] for i in ([0, 1] * 63)]
        expected = reference(batch)
        grids = [model._vit_grid(image) for image in batch]
        self.assertTrue(all(grid == grids[0] for grid in grids))
        model._packed_graph = PackedVisionGraph(128, 1061888, max_bytes=200 * 1024**3)
        self.assertEqual(model._packed_graph.effective_batch_images(grids[0]), 126)
        got = model.batched_embedding(batch, [MMUrlType.IMAGE] * len(batch))
        check(got, expected, "graph_patch_limited126")
        self.assertTrue(model.run_embedding_idle_work())
        retained = [value[0].cpu() for value in got]
        changed = list(reversed(batch))
        # The eager reference remains independently produced, not a new golden.
        graph = model._packed_graph
        model._packed_graph = None
        changed_expected = reference(changed)
        model._packed_graph = graph
        staged = model.prepare_embedding_batch(
            changed, [MMUrlType.IMAGE] * len(changed)
        )
        try:
            staged.wait()
            replay = model.batched_embedding(
                staged.data_list, [MMUrlType.IMAGE] * len(changed)
            )
            check(replay, changed_expected, "upload_plus_graph_changed_input126")
            check(got, retained, "prior_output_not_overwritten")
        finally:
            staged.close()
        model._packed_graph = None
        tail_expected = reference(images[:2])
        model._packed_graph = graph
        tail = model.batched_embedding(images[:2], [MMUrlType.IMAGE] * 2)
        check(tail, tail_expected, "graph_tail_eager")
        stats = model.packed_graph_stats()
        self.assertEqual(stats["captures"], 1)
        self.assertEqual(stats["replays"], 1)
        self.assertEqual(stats["eager"], 2)
        self.assertEqual(stats["pending"], 1)


if __name__ == "__main__":
    unittest.main()
