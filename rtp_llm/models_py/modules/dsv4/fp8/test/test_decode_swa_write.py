"""UT for decode SWA FP8 write dispatch and write_kv_to_pool scatter."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton import (
    dequantize_slots_to_bf16,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.kv_write_decode_op import (
    write_kv_to_pool,
)
from rtp_llm.models_py.modules.dsv4.fp8.decode.write_swa import decode_write_swa_fp8
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

EB, HD = fu.KV_ENTRY_BYTES, fu.KV_HEAD_DIM
NOPE, BLK, FMAX, QB = 448, 256, 448.0, 64


class DecodeSwaWriteTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda")
        torch.manual_seed(11)

    def _assert_rt(
        self, kv: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor
    ) -> None:
        v = slots >= 0
        exp, act = kv.reshape(-1, HD)[v], dequantize_slots_to_bf16(
            cache, slots[v].long()
        )
        diff = (act[:, :NOPE].float() - exp[:, :NOPE].float()).abs()
        for t in range(exp.shape[0]):
            sc = [
                max(exp[t, s : s + QB].float().abs().max().item(), 1e-4) / FMAX
                for s in range(0, NOPE, QB)
            ]
            self.assertLessEqual(
                diff[t].max().item(),
                16.0 * max(2.0 ** math.ceil(math.log2(x)) for x in sc),
            )
        self.assertEqual((act[:, NOPE:] - exp[:, NOPE:]).abs().max().item(), 0.0)

    def test_triton_roundtrip_for_decode_batch_sizes(self):
        for bsz in (1, 8, 64, 256):
            with self.subTest(bsz=bsz):
                kv = (
                    torch.randn(bsz, 1, HD, dtype=torch.bfloat16, device=self.device)
                    * 0.1
                )
                slots = torch.arange(bsz, dtype=torch.int64, device=self.device) + BLK
                if bsz >= 8:
                    slots[1], slots[-2] = -1, -1
                nb = max(1, int(slots.clamp(min=0).max().item()) // BLK + 1)
                cache = torch.full(
                    (nb, BLK, EB), 0x5A, dtype=torch.uint8, device=self.device
                )
                decode_write_swa_fp8(kv, slots, cache, bsz=bsz, q_len=1, head_dim=HD)
                torch.cuda.synchronize()
                self._assert_rt(kv, slots, cache)
                if bsz >= 8:
                    blk = cache[1].reshape(-1)
                    self.assertTrue(
                        torch.all(blk[576:1152] == 0x5A)
                        and torch.all(blk[BLK * 576 + 8 : BLK * 576 + 16] == 0x5A)
                    )


class WriteKvToPoolScatterTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda")
        torch.manual_seed(17)

    def test_write_kv_to_pool_mask_negative_and_dtypes(self):
        cases = (
            (torch.bfloat16, 512, torch.int32, False),
            (torch.uint8, 584, torch.int64, False),
            (torch.uint8, 132, torch.int32, True),
            (torch.bfloat16, 512, torch.int32, True),
            (torch.float32, 128, torch.int64, True),
        )
        for dt, dim, sdt, mneg in cases:
            with self.subTest(dtype=dt, dim=dim, slot_dtype=sdt, mask_negative=mneg):
                pool = torch.full((32, dim), 7, dtype=dt, device=self.device)
                ref = pool.clone()
                src = (
                    torch.randint(0, 255, (6, dim), dtype=dt, device=self.device)
                    if dt == torch.uint8
                    else torch.randn((6, dim), dtype=dt, device=self.device)
                )
                vals = [2, -1, 17, -1, 0, 29] if mneg else [2, 5, 17, 11, 0, 29]
                slots = torch.tensor(vals, dtype=sdt, device=self.device)
                with mock.patch.object(
                    torch.Tensor,
                    "nonzero",
                    side_effect=AssertionError("unexpected nonzero"),
                ):
                    write_kv_to_pool(src, slots, pool, mask_negative=mneg)
                torch.cuda.synchronize()
                v = slots >= 0
                if v.any():
                    ref.index_copy_(0, slots[v].to(torch.long), src[v])
                self.assertTrue(torch.equal(pool, ref))


if __name__ == "__main__":
    unittest.main()
