import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    INDEX_ENTRY_BYTES,
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
    read_index_k,
    read_main_k,
    write_index_k,
    write_main_k,
)

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _index_reference(values: torch.Tensor) -> torch.Tensor:
    groups = values.float().reshape(-1, 8, 16)
    maximum = groups.abs().amax(-1).clamp_min(6.0 * (2.0**-9))
    scale = (maximum / 6.0).to(torch.float8_e4m3fn).float()
    normalized = (groups / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    magnitude = normalized.abs()
    code = (magnitude > 0.25).to(torch.int64)
    code += (magnitude >= 0.75).to(torch.int64)
    code += (magnitude > 1.25).to(torch.int64)
    code += (magnitude >= 1.75).to(torch.int64)
    code += (magnitude > 2.5).to(torch.int64)
    code += (magnitude >= 3.5).to(torch.int64)
    code += (magnitude > 5.0).to(torch.int64)
    quant = _E2M1.to(values.device)[code]
    return quant.copysign(normalized) * scale.unsqueeze(-1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProCacheCodecTest(unittest.TestCase):
    def test_rejects_noncontiguous_kernel_inputs(self):
        cache = torch.zeros(
            1, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        values = torch.randn(32, 256, dtype=torch.bfloat16, device="cuda")[::2]
        slots = torch.arange(16, dtype=torch.int64, device="cuda")
        self.assertEqual(values.stride(1), 1)
        self.assertFalse(values.is_contiguous())
        with self.assertRaisesRegex(ValueError, "values must be contiguous"):
            write_main_k(values, slots, cache)

        values = torch.randn(16, 256, dtype=torch.bfloat16, device="cuda")
        slots = torch.arange(32, dtype=torch.int64, device="cuda")[::2]
        self.assertFalse(slots.is_contiguous())
        with self.assertRaisesRegex(ValueError, "matching CUDA"):
            write_main_k(values, slots, cache)

    def test_main_roundtrip_and_invalid_slots(self):
        torch.manual_seed(11)
        values = torch.randn(23, 256, device="cuda", dtype=torch.bfloat16) * 3
        slots = torch.tensor(
            [
                31,
                0,
                18,
                7,
                -1,
                22,
                1,
                33,
                15,
                16,
                2,
                47,
                46,
                17,
                3,
                14,
                13,
                12,
                11,
                10,
                9,
                8,
                6,
            ],
            device="cuda",
        )
        cache = torch.zeros(
            3, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        write_main_k(values, slots, cache)
        actual = read_main_k(cache, slots)
        scale = (values.float().abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
        expected = (values.float() / scale).clamp(-448, 448).to(
            torch.float8_e4m3fn
        ).float() * scale
        expected[slots < 0] = 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[:, :192], expected[:, :192], rtol=0, atol=0)

    def test_index_roundtrip_page_planar_layout(self):
        torch.manual_seed(17)
        values = torch.randn(19, 128, device="cuda", dtype=torch.bfloat16) * 2
        values[0].zero_()
        slots = torch.tensor(
            [17, 0, 31, 16, 1, 18, 2, 19, 3, 20, 4, 21, 5, 22, 6, 23, -1, 30, 7],
            device="cuda",
        )
        cache = torch.zeros(
            2, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        write_index_k(values, slots, cache)
        actual = read_index_k(cache, slots)
        expected = _index_reference(values).reshape_as(values)
        expected[slots < 0] = 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # The page stores all 16 payload rows before its scale plane.
        self.assertEqual(cache[0].reshape(-1)[: PAGE_SIZE * 64].numel(), 1024)

    def test_graph_replay_observes_new_inputs(self):
        values = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
        slots = torch.arange(16, device="cuda", dtype=torch.int64)
        cache = torch.empty(
            1, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        out = torch.empty(16, 128, dtype=torch.float32, device="cuda")
        write_index_k(values, slots, cache)
        read_index_k(cache, slots, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write_index_k(values, slots, cache)
            read_index_k(cache, slots, out=out)
        graph.replay()
        first = out.clone()
        values.mul_(0.25)
        graph.replay()
        self.assertFalse(torch.equal(first, out))
        torch.testing.assert_close(
            out, _index_reference(values).reshape_as(values), rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
