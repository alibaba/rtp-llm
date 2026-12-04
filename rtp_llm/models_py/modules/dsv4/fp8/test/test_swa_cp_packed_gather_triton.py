"""Exactness and launch-count tests for direct CP SWA packed gather & restore."""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as swa_dq
from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
    quantize_and_insert_k_cache,
)
from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import eq, t32, t64

ENTRY_BYTES, HEAD_DIM = swa_dq.ENTRY_BYTES, swa_dq.HEAD_DIM


class SwaCPPackedGatherTritonTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        self.device = torch.device("cuda")
        torch.manual_seed(20260826)

    def _make_case(
        self,
        padded_lens: list[int],
        actual_lens: list[int],
        block_size: int,
        *,
        bp: int = 0,
        tp: int = 0,
    ):
        dev = self.device
        bpr = [(ln + block_size - 1) // block_size for ln in actual_lens]
        max_blk, nb, blk_bytes = (
            max(bpr, default=0),
            max(1, 1 + sum(bpr)),
            block_size * ENTRY_BYTES,
        )
        storage = torch.randint(
            0, 256, (nb, blk_bytes + bp), dtype=torch.uint8, device=dev
        )
        pool = torch.as_strided(
            storage, (nb, block_size, ENTRY_BYTES), (blk_bytes + bp, ENTRY_BYTES, 1)
        )
        bt = torch.full(
            (len(padded_lens), max_blk + tp), -1, dtype=torch.int32, device=dev
        )[:, :max_blk]
        phys, off = (
            torch.randperm(sum(bpr), dtype=torch.int64, device=dev).to(torch.int32) + 1,
            0,
        )
        for r, rb in enumerate(bpr):
            if rb:
                bt[r, :rb] = phys[off : off + rb]
                off += rb
        return (
            pool,
            bt,
            t32(padded_lens, dev).contiguous(),
            t32(actual_lens, dev).contiguous(),
        )

    def _old_ref(
        self, pool, bt, actual, padded_lens: list[int], bs: int
    ) -> torch.Tensor:
        max_p, dev = max(padded_lens, default=0), self.device
        packed = torch.zeros(
            (len(padded_lens), max_p, ENTRY_BYTES), dtype=torch.uint8, device=dev
        )
        if bool(torch.any(actual > 0)):
            swa_dq.gather_k_cache_packed(
                packed, pool, actual, None, bt.contiguous(), bs, 0
            )
        rows = [packed[i, :ln] for i, ln in enumerate(padded_lens)]
        return (
            torch.cat(rows, 0)
            if rows and sum(padded_lens) > 0
            else torch.empty((0, ENTRY_BYTES), dtype=torch.uint8, device=dev)
        )

    def test_gather_pack_parity_and_guards(self) -> None:
        dev = self.device
        cases = (
            ([64], [7], 64, 0, 0),
            ([300], [257], 256, 128, 1),
            ([8, 4], [5, 0], 4, 0, 0),
            ([2, 2, 2, 2], [1, 2, 0, 1], 1, 256, 3),
            ([8, 4, 8, 4, 8, 4, 8, 4, 8, 4], [3, 0, 7, 4, 2, 1, 8, 0, 5, 3], 2, 64, 2),
            ([0, 4, 0, 8, 0], [0, 3, 0, 7, 0], 4, 128, 2),
            ([4] * 63, [i % 5 for i in range(63)], 4, 128, 1),
            ([4] * 64, [(i * 3) % 5 for i in range(64)], 4, 0, 0),
            ([4, 4, 4, 4], [0, 0, 0, 0], 4, 0, 1),
        )
        for padded_l, actual_l, bs, bp, tp in cases:
            pool, bt, p_t, a_t = self._make_case(padded_l, actual_l, bs, bp=bp, tp=tp)
            exp = self._old_ref(pool, bt, a_t, padded_l, bs)
            out = torch.empty_like(exp)
            self.assertTrue(
                swa_dq.try_gather_k_cache_packed_to_flat(
                    out,
                    pool,
                    bt,
                    p_t,
                    a_t,
                    block_size=bs,
                    has_actual_tokens=any(actual_l),
                )
            )
            torch.cuda.synchronize()
            eq(out, exp)
            s = 0
            for pl, al in zip(padded_l, actual_l):
                self.assertEqual(int(out[s + al : s + pl].count_nonzero()), 0)
                s += pl

        pool, bt, p_t, a_t = self._make_case([4], [2], 2)
        out = torch.full((4, ENTRY_BYTES), 0xA5, dtype=torch.uint8, device=dev)
        bef = out.clone()
        self.assertFalse(
            swa_dq.try_gather_k_cache_packed_to_flat(
                out,
                pool,
                bt,
                p_t.to(torch.int64),
                a_t,
                block_size=2,
                has_actual_tokens=True,
            )
        )
        with mock.patch.object(
            swa_dq, "cp_direct_flat_pack_enabled", return_value=False
        ):
            self.assertFalse(
                swa_dq.try_gather_k_cache_packed_to_flat(
                    out, pool, bt, p_t, a_t, block_size=2, has_actual_tokens=True
                )
            )
        self.assertFalse(
            swa_dq.try_gather_k_cache_packed_to_flat(
                out, pool, bt, p_t, a_t, block_size=1, has_actual_tokens=True
            )
        )
        p65, t65, pd65, ac65 = self._make_case([1] * 65, [1] * 65, 1)
        self.assertFalse(
            swa_dq.try_gather_k_cache_packed_to_flat(
                torch.full((65, ENTRY_BYTES), 0xA5, dtype=torch.uint8, device=dev),
                p65,
                t65,
                pd65,
                ac65,
                block_size=1,
                has_actual_tokens=True,
            )
        )
        eq(out, bef)
        p0, b0, pd0, ac0 = self._make_case([0], [0], 4)
        self.assertTrue(
            swa_dq.try_gather_k_cache_packed_to_flat(
                torch.empty((0, ENTRY_BYTES), dtype=torch.uint8, device=dev),
                p0,
                b0,
                pd0,
                ac0,
                block_size=4,
                has_actual_tokens=False,
            )
        )

    def test_fused_restore_dequant_scatter_and_guards(self) -> None:
        dev, bs, sl_list = self.device, 8, [5, 0, 9]
        tot = sum(sl_list)
        pool, vals = torch.zeros(
            (3, bs, ENTRY_BYTES), dtype=torch.uint8, device=dev
        ), torch.randn(tot, HEAD_DIM, dtype=torch.bfloat16, device=dev)
        quantize_and_insert_k_cache(
            vals, pool, torch.arange(tot, dtype=torch.int64, device=dev) + bs
        )
        packed3 = torch.empty((1, tot, ENTRY_BYTES), dtype=torch.uint8, device=dev)
        swa_dq.gather_k_cache_packed(
            packed3, pool, t32([tot], dev), None, t32([[1, 2]], dev), bs, 0
        )
        perm = torch.randperm(tot, device=dev)
        gathered, restore_idx = packed3[0].index_select(
            0, perm
        ).contiguous(), torch.empty_like(perm)
        restore_idx[perm] = torch.arange(tot, device=dev)
        restored = torch.empty((tot, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        swa_dq.dequantize_packed_k_cache_flat(
            restored, gathered.index_select(0, restore_idx).contiguous()
        )
        exp, st = (
            torch.full((3, 12, HEAD_DIM), -29, dtype=torch.bfloat16, device=dev),
            0,
        )
        for r, ln in enumerate(sl_list):
            exp[r, 2 : 2 + ln].copy_(restored[st : st + ln])
            st += ln
        act = torch.full_like(exp, -29)
        self.assertTrue(
            swa_dq.try_restore_dequantize_scatter_packed_k_cache_flat(
                act,
                gathered,
                restore_idx,
                t32(sl_list, dev),
                offset=2,
                seq_lens_total=tot,
            )
        )
        torch.cuda.synchronize()
        eq(act.view(torch.int16), exp.view(torch.int16))

        out, z2 = torch.full(
            (1, 4, HEAD_DIM), -17, dtype=torch.bfloat16, device=dev
        ), torch.zeros((2, ENTRY_BYTES), dtype=torch.uint8, device=dev)
        self.assertFalse(
            swa_dq.try_restore_dequantize_scatter_packed_k_cache_flat(
                out, z2, t64([0, 1], dev), t64([2], dev), offset=1, seq_lens_total=2
            )
        )
        with self.assertRaisesRegex(ValueError, "host seq_lens total"):
            swa_dq.try_restore_dequantize_scatter_packed_k_cache_flat(
                out, z2, t64([0, 1], dev), t32([2], dev), offset=1, seq_lens_total=1
            )
        self.assertTrue(
            swa_dq.try_restore_dequantize_scatter_packed_k_cache_flat(
                out, z2[:1], t64([0, 9], dev), t32([2], dev), offset=1, seq_lens_total=2
            )
        )
        torch.cuda.synchronize()
        self.assertEqual(
            (int(out[0, 1].count_nonzero()), out[0, 2, 0].item()), (0, -17)
        )


if __name__ == "__main__":
    unittest.main()
