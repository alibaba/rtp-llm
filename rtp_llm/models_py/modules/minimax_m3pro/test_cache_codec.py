import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
    pack_main_k_rows,
    read_main_k,
    write_main_k,
    write_packed_main_k_rows,
)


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

    def test_cp_packed_main_rows_match_direct_cache_write(self):
        values = torch.randn(23, 256, device="cuda", dtype=torch.bfloat16)
        reader_slots = torch.arange(23, device="cuda")
        owner_slots = torch.where(reader_slots % 2 == 0, reader_slots + 3, -1)
        owner = torch.zeros((2, PAGE_SIZE, MAIN_ENTRY_BYTES), device="cuda", dtype=torch.uint8)
        reader = torch.zeros_like(owner)
        reference_owner = torch.zeros_like(owner)
        reference_reader = torch.zeros_like(owner)
        write_main_k(values, owner_slots, reference_owner)
        write_main_k(values, reader_slots, reference_reader)
        write_packed_main_k_rows(
            pack_main_k_rows(values), owner_slots, owner,
            reader_slots=reader_slots, reader=reader,
        )
        torch.testing.assert_close(owner, reference_owner, rtol=0, atol=0)
        torch.testing.assert_close(reader, reference_reader, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
