"""GPU batch invariants for the production GLM54 mixin, using a small tower."""

import unittest
from unittest.mock import patch

import torch

from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_vit import (
    Glm54ImageEmbedding,
)
from rtp_llm.multimodal.test import glm54_vit_test as fixtures
from rtp_llm.utils.base_model_datatypes import MMUrlType


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Glm54PackedContractTest(unittest.TestCase):
    def make_model(self):
        cfg = fixtures.Glm54VitTest().configure(bias=True, limit=7.0)
        with torch.random.fork_rng():
            torch.manual_seed(43)
            dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                model = Glm54ImageEmbedding(cfg.mm_related_params)
            finally:
                torch.set_default_dtype(dtype)
        model.visual.eval().cuda()
        # Formatting only: the tokenizer is not part of this forward test.
        model._encode_timestamp = lambda t: [int(t * 10)]
        return model

    def inputs(self):
        gen = torch.Generator().manual_seed(28)
        data = []
        for t, h, w in [(1, 2, 4), (1, 4, 6), (2, 4, 4), (1, 2, 2)]:
            row = (
                torch.randn((t * h * w, 24), generator=gen),
                torch.tensor([[t, h, w]]),
            )
            if t > 1:
                row += ([0.0, 0.5],)
            data.append(row)
        return data

    def equal_tree(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertEqual(left.dtype, right.dtype)
            self.assertEqual(left.shape, right.shape)
            self.assertTrue(
                torch.equal(
                    left.contiguous().view(torch.uint8),
                    right.contiguous().view(torch.uint8),
                )
            )
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.equal_tree(a, b)
        else:
            self.assertEqual(left, right)

    def test_packed_order_video_partial_cache_and_independent_storage(self):
        m = self.make_model()
        data = self.inputs()
        with torch.inference_mode():
            expected = [m.embedding(d) for d in data]
            for ids in ([0, 1, 2, 3], [3, 2, 0], [1, 0], [2], [0, 0]):
                with self.subTest(ids=ids):
                    out = m.batched_embedding(
                        [data[i] for i in ids],
                        [
                            MMUrlType.VIDEO if len(data[i]) > 2 else MMUrlType.IMAGE
                            for i in ids
                        ],
                    )
                    for i, r in zip(ids, out):
                        self.equal_tree(r, expected[i])
                    for i, r in enumerate(out):
                        ptr = r[0][0].untyped_storage().data_ptr()
                        self.assertTrue(
                            all(
                                ptr != s[0][0].untyped_storage().data_ptr()
                                for s in out[i + 1 :]
                            )
                        )
                    out[0][0][0].zero_()
                    for i, r in zip(ids[1:], out[1:]):
                        self.equal_tree(r, expected[i])

    def test_other_cuda_dtypes_preserve_per_media_results(self):
        model = self.make_model()
        data = self.inputs()
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype), torch.inference_mode():
                for parameter in model.visual.parameters():
                    parameter.data = parameter.data.to(dtype)
                expected = [model.embedding(item) for item in data]
                actual = model.batched_embedding(
                    data,
                    [
                        MMUrlType.VIDEO if len(item) > 2 else MMUrlType.IMAGE
                        for item in data
                    ],
                )
                for left, right in zip(expected, actual):
                    self.equal_tree(left, right)

    def test_invalid_grid_is_rejected_before_any_gpu_forward(self):
        m = self.make_model()
        good = self.inputs()[0]
        bad = [
            (good[0], torch.tensor([[1, 3, 4]])),
            (good[0][:-1], good[1]),
            (good[0], torch.tensor([[0, 2, 4]])),
            (torch.randn(16, 24), torch.tensor([[2, 2, 4]])),
            (torch.randn(16, 24), torch.tensor([[2, 2, 4]]), [0.0]),
        ]
        for value in bad:
            with self.subTest(grid=value[1]), patch.object(
                m.visual, "forward", side_effect=AssertionError("GPU forward called")
            ):
                with self.assertRaises(ValueError):
                    m.batched_embedding([good, value], [MMUrlType.IMAGE] * 2)

    def test_empty_and_mismatched_batch(self):
        m = self.make_model()
        self.assertEqual(m.batched_embedding([], []), [])
        with self.assertRaises(ValueError):
            m.batched_embedding(self.inputs()[:1], [])


if __name__ == "__main__":
    unittest.main()
