import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.index_cache import write_compressed_index_k
from rtp_llm.models_py.modules.minimax_m3pro.indexer import quantize_index_q


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M4IndexCacheTest(unittest.TestCase):
    def test_partial_window_and_verify_rollback(self):
        torch.manual_seed(29)
        device = torch.device("cuda")
        keys = torch.randn((12, 128), dtype=torch.bfloat16, device=device)
        rejected = torch.randn_like(keys)
        # Use a fixed learned pooling vector distinct from the tested keys.
        query = torch.randn(128, dtype=torch.bfloat16, device=device)
        cache = torch.zeros((2, 4, 72), dtype=torch.uint8, device=device)
        tail = torch.empty((2, 16, 128), dtype=torch.bfloat16, device=device)
        table = torch.tensor([[1]], dtype=torch.int32, device=device)

        def write(start, stop, values):
            positions = torch.arange(start, stop, dtype=torch.int32, device=device)
            write_compressed_index_k(
                values[start:stop], positions, torch.zeros_like(positions),
                torch.tensor([start], device=device), torch.tensor([stop], device=device),
                torch.zeros(1, dtype=torch.int32, device=device), positions + 16, cache,
                table, tail, 16, query,
            )

        write(0, 3, keys)
        self.assertFalse(bool(cache.any()))
        write(3, 8, keys)
        # Reject positions 5 onward, then overwrite from the accepted prefix.
        write(5, 10, rejected)
        write(5, 12, keys)

        windows = keys.float().view(-1, 4, 128)
        weights = (windows.matmul(query.float()) / 128**0.5).softmax(-1)
        pooled = (windows * weights.unsqueeze(-1)).sum(-2)
        payload, scales = quantize_index_q(pooled[:, None, :].expand(-1, 16, -1).contiguous())
        encoded = cache[1].flatten()
        torch.testing.assert_close(encoded[:192].view(3, 64), payload[:, 0])
        torch.testing.assert_close(encoded[256:280].view(3, 8), scales[:, 0])
        self.assertFalse(bool(encoded[192:256].any()))


if __name__ == "__main__":
    unittest.main()
