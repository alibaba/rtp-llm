"""Exactness and JIT-shape tests for fused CP indexer-K gather and ragged restore."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8._swa_dequant_triton import (
    ENTRY_BYTES,
    HEAD_DIM,
    _restore_dequantize_scatter_packed_k_cache_flat_kernel,
    try_restore_dequantize_scatter_packed_k_cache_flat,
)
from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import (
    eq,
    t32,
    t64,
    triton_cache_size,
)


class RaggedRestoreScatterTritonTest(unittest.TestCase):
    def test_try_restore_2d_ragged_parity_and_no_recompile(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        dev = torch.device("cuda")
        torch.manual_seed(91)
        _restore_dequantize_scatter_packed_k_cache_flat_kernel.device_caches.clear()
        gathered = torch.randint(
            0, 64, (24, ENTRY_BYTES), dtype=torch.uint8, device=dev
        )
        gathered[:, 576:] = 127
        sl, ri = t32([5, 0, 3], dev), t64([7, 1, 9, 2, 14, 18, 3, 11], dev)
        o3, o2 = torch.full(
            (3, 8, HEAD_DIM), -4.0, dtype=torch.bfloat16, device=dev
        ), torch.full((18, HEAD_DIM), -4.0, dtype=torch.bfloat16, device=dev)
        self.assertTrue(
            try_restore_dequantize_scatter_packed_k_cache_flat(
                o3, gathered, ri, sl, 1, seq_lens_total=8
            )
        )
        self.assertTrue(
            try_restore_dequantize_scatter_packed_k_cache_flat(
                o2,
                gathered,
                ri,
                sl,
                1,
                seq_lens_total=8,
                cu_dst_offsets=t32([2, 10, 12], dev),
            )
        )
        torch.cuda.synchronize()
        eq(o2[3:8].view(torch.int16), o3[0, 1:6].view(torch.int16))
        eq(o2[13:16].view(torch.int16), o3[2, 1:4].view(torch.int16))
        self.assertTrue(
            bool(
                (o2[:3] == -4.0).all()
                and (o2[8:13] == -4.0).all()
                and (o2[16:] == -4.0).all()
            )
        )
        c_first = triton_cache_size(
            _restore_dequantize_scatter_packed_k_cache_flat_kernel
        )
        ob = torch.empty((47, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.assertTrue(
            try_restore_dequantize_scatter_packed_k_cache_flat(
                ob,
                gathered,
                torch.arange(6, dtype=torch.int64, device=dev),
                t32([2, 1, 3], dev),
                0,
                seq_lens_total=6,
                cu_dst_offsets=t32([0, 9, 25], dev),
            )
        )
        torch.cuda.synchronize()
        self.assertEqual(
            triton_cache_size(_restore_dequantize_scatter_packed_k_cache_flat_kernel),
            c_first,
        )
        self.assertFalse(
            try_restore_dequantize_scatter_packed_k_cache_flat(
                ob,
                gathered,
                torch.arange(6, dtype=torch.int64, device=dev),
                t32([2, 1, 3], dev),
                0,
                seq_lens_total=6,
                cu_dst_offsets=t32([0, 2], dev),
            )
        )


if __name__ == "__main__":
    unittest.main()
