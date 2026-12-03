import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import indexer


class IndexerTopkV3RoutingTest(unittest.TestCase):
    def setUp(self) -> None:
        indexer._topk_v3_workspace_cache.clear()

    def test_flash_and_pro_shared_indexer_routes_to_topk_v3(self) -> None:
        logits = torch.empty((3, 2048), dtype=torch.float32)
        lengths = torch.tensor([2048, 1024, 512], dtype=torch.int32)
        output = torch.empty((3, 512), dtype=torch.int32)
        workspace = torch.empty(indexer._TOPK_V3_WORKSPACE_SIZE, dtype=torch.uint8)
        topk_v3 = mock.Mock()

        with (
            mock.patch.object(indexer, "rtp_llm_ops", SimpleNamespace(topk_v3=topk_v3)),
            mock.patch.object(indexer, "_TOPK_V3_OK", True),
            mock.patch.object(indexer, "_get_topk_workspace", return_value=workspace),
        ):
            self.assertTrue(indexer._run_topk_v3(logits, lengths, output, 512, 2048))

        topk_v3.assert_called_once_with(logits, lengths, output, workspace, 512, 2048)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.hip is None, "requires CUDA"
    )
    def test_prefill_topk_respects_shared_memory_limit(self) -> None:
        # Two individually short requests together exceed the 12k threshold.
        logits = torch.randperm(8192, device="cuda").reshape(2, 4096).float()
        starts = torch.tensor([0, 2048], dtype=torch.int32, device="cuda")
        ends = starts + 2048
        output = torch.empty((2, 512), dtype=torch.int32, device="cuda")
        with (
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(shared_memory_per_block_optin=99 * 1024),
            ),
            mock.patch.object(indexer, "_FAST_PREFILL_TOPK_OK", True),
            mock.patch.object(
                indexer.rtp_llm_ops,
                "fast_topk_v2_variable",
                side_effect=AssertionError(
                    "fast top-k exceeds available shared memory"
                ),
            ),
        ):
            indexer._run_prefill_topk(logits, starts, ends, output, 512, 4, 2048)

        for row, scores in enumerate((logits[0, :2048], logits[1, 2048:])):
            expected = scores.topk(512).indices.sort().values
            actual = output[row].long().sort().values
            torch.testing.assert_close(actual, expected)

    def test_unsupported_k_uses_existing_fallback(self) -> None:
        topk_v3 = mock.Mock()
        fake_ops = SimpleNamespace(topk_v3=topk_v3)
        tensor = torch.empty((1, 256), dtype=torch.float32)
        lengths = torch.tensor([256], dtype=torch.int32)
        output = torch.empty((1, 256), dtype=torch.int32)

        with (
            mock.patch.object(indexer, "rtp_llm_ops", fake_ops),
            mock.patch.object(indexer, "_TOPK_V3_OK", True),
        ):
            self.assertFalse(indexer._run_topk_v3(tensor, lengths, output, 256, 256))

        topk_v3.assert_not_called()


if __name__ == "__main__":
    unittest.main()
