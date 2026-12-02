import unittest

import torch

from rtp_llm.eplb.test.runtime_test import make_layer


def torch_map_ids(layer, ids):
    logical = ids.clamp_min(0).long()
    position = torch.arange(ids.numel(), device=ids.device).reshape(ids.shape)
    if ids.ndim > 1:
        position = position // ids.size(-1)
    rotation = (layer.replica_offset + position * 23333) & 0xFFFFFFFF
    replica = rotation % layer.logical_count[logical]
    physical = layer.logical_to_physical[logical, replica]
    return torch.where(ids >= 0, physical, -1).to(ids.dtype)


class RuntimeMappingTest(unittest.TestCase):
    def test_map_ids_matches_torch(self):
        layer = make_layer(
            (0, 1, 2, 3, 0, 1, 0), device="cuda", replica_offset=0xFFFFFFFD
        )
        for dtype in (torch.int32, torch.int64):
            ids = (
                torch.arange(130 * 6, dtype=dtype, device="cuda").reshape(130, 6) % 5
                - 1
            )
            for logical in (
                ids,
                ids[:, ::2],
                ids.view(2, 65, 6),
                ids[0],
                ids[0, 0],
                ids[:0],
            ):
                with self.subTest(dtype=dtype, shape=logical.shape):
                    saved = logical.clone()
                    expected = torch_map_ids(layer, logical)
                    mapped = layer.map_ids(logical)
                    torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
                    self.assertTrue(torch.equal(logical, saved))
                    valid = logical >= 0
                    self.assertTrue(
                        torch.equal(
                            layer.physical_to_logical[mapped[valid]],
                            logical[valid].int(),
                        )
                    )

    def test_token_hash_has_fixed_reference_values_across_topk_columns(self):
        layer = make_layer((0, 1, 0, 1, 0, 1), device="cuda")
        ids = torch.tensor([[0, 0, 1]] * 3, dtype=torch.int32, device="cuda")
        self.assertEqual(layer.map_ids(ids).tolist(), [[0, 0, 1], [4, 4, 5], [2, 2, 3]])

    def test_one_dimensional_ids_use_uint32_token_rotation(self):
        ids = torch.zeros(6, dtype=torch.int64, device="cuda")
        for offset, expected in (
            (0, [0, 4, 2, 0, 4, 2]),
            (0xFFFFFFFD, [2, 4, 2, 0, 4, 2]),
        ):
            with self.subTest(offset=offset):
                layer = make_layer(
                    (0, 1, 0, 1, 0, 1), device="cuda", replica_offset=offset
                )
                self.assertEqual(layer.map_ids(ids).tolist(), expected)

    def test_replica_offset_is_independent_of_tp_storage_rank(self):
        ids = torch.tensor([[0, 1], [1, 0], [0, 3]], dtype=torch.int32, device="cuda")
        for rank, offset, expected in (
            (0, 0, [[0, 1], [5, 4], [0, 3]]),
            (1, 0, [[0, 1], [5, 4], [0, 3]]),
            (1, 1, [[4, 5], [1, 0], [4, 3]]),
        ):
            with self.subTest(rank=rank, offset=offset):
                layer = make_layer(
                    ep_rank=rank, ep_size=2, device="cuda", replica_offset=offset
                )
                self.assertEqual(layer.map_ids(ids).tolist(), expected)


if __name__ == "__main__":
    unittest.main()
