"""Fixed compute policy and scheduler/process-boundary regression tests."""

import unittest
import weakref
from contextlib import nullcontext
from unittest import mock

import torch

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
            ),
        ):
            self.assertIsNone(
                self.model._encode_images_ds_graph([], chunks, [None, None], None)
            )
        self.assertEqual(len(self.model._ds_graph_cache), 1)
        self.assertEqual(len(self.model._ds_graph_failed), 1)


if __name__ == "__main__":
    unittest.main()
