import unittest

import torch
from dsv4_test_utils import eq, i32

from rtp_llm.models_py.modules.dsv4.indexer_topk import (
    AutoIndexerTopKBackend,
    FastIndexerTopKBackend,
    PersistentIndexerTopKBackend,
    TorchIndexerTopKBackend,
)


def _assert_valid_compact(tc, got, lengths):
    for row, length in zip(got.cpu(), lengths.cpu().view(-1)):
        v = int((row >= 0).sum().item())
        tc.assertTrue(
            torch.all(row[:v] >= 0)
            and torch.all(row[v:] == -1)
            and torch.all(row[:v] < int(length.item()))
        )


class TestIndexerTopKBackend(unittest.TestCase):
    def _assert_topk_sets(self, got, ref):
        self.assertEqual(got.shape, ref.shape)
        self.assertTrue(eq(got.sort(dim=-1).values, ref.sort(dim=-1).values))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA required")
    def test_cuda_backends_match_torch_and_compactness(self):
        cases = (
            (AutoIndexerTopKBackend, (3, 2048), [2048, 777, 13], 512, False, 1, 1),
            (
                PersistentIndexerTopKBackend,
                (4, 16384),
                [16384, 9000, 512, 17],
                512,
                True,
                1,
                2,
            ),
            (
                PersistentIndexerTopKBackend,
                (5, 16384),
                [16384, 9000, 4096, 511, 17],
                512,
                True,
                5,
                5,
            ),
            (
                PersistentIndexerTopKBackend,
                (3, 4096),
                [4096, 2048, 33],
                1024,
                True,
                1,
                4,
            ),
            (
                FastIndexerTopKBackend,
                (4, 4096),
                [4096, 3000, 2048, 17],
                2048,
                False,
                1,
                3,
            ),
        )
        for cls, shape, lens, topk, chk_c, repeats, seed in cases:
            with self.subTest(backend=cls.__name__, shape=shape, topk=topk):
                torch.manual_seed(seed)
                sc, lt = torch.randn(*shape, device="cuda"), i32(lens, "cuda")
                ref = TorchIndexerTopKBackend().select(sc, topk, lengths=lt).cpu()
                first = None
                for _ in range(repeats):
                    got = cls().select(sc, topk, lengths=lt)
                    self._assert_topk_sets(
                        got.cpu(), first if first is not None else ref
                    )
                    if chk_c:
                        _assert_valid_compact(self, got, lt)
                    first = got.cpu() if first is None else first


if __name__ == "__main__":
    unittest.main()
