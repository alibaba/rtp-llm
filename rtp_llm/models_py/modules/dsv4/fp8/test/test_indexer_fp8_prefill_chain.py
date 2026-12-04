"""UT: IndexerFP8 prefill kernel chain — gather + score + top-K."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
    indexer_q_fp8_quant_fold,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES as EB,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_HEAD_DIM as D,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import fp8_mqa_indexer_score
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.ops.compute_ops import rtp_llm_ops

_OPS = (
    "cp_gather_indexer_k_quant_cache",
    "indexer_k_quant_and_cache",
    "dsv4_top_k_per_row_prefill",
)


class IndexerFP8PrefillChainTest(unittest.TestCase):
    def setUp(self) -> None:
        if not (torch.cuda.is_available() and all(fu.has_rtp_op(op) for op in _OPS)):
            self.skipTest("CUDA + gather/quant/topk ops required")
        self.device, self.n_heads, self.q_bs, self.k_bs = (
            torch.device("cuda"),
            32,
            128,
            64,
        )
        torch.manual_seed(42)

    def _run_chain(self, N: int, nkv: int, topk: int, *, rev=False, causal=True):
        dev, nb = self.device, (nkv + self.k_bs - 1) // self.k_bs
        pool = torch.empty(nb, self.k_bs, EB, dtype=torch.uint8, device=dev)
        kb = torch.randn(nkv, D, dtype=torch.bfloat16, device=dev)
        rtp_llm_ops.indexer_k_quant_and_cache(
            kb,
            pool,
            torch.arange(nkv, dtype=torch.int64, device=dev),
            self.q_bs,
            "ue8m0",
        )
        ar = (
            torch.arange(nb - 1, -1, -1, dtype=torch.int32, device=dev)
            if rev
            else torch.arange(nb, dtype=torch.int32, device=dev)
        )
        kq = torch.empty((nkv, D), dtype=torch.float8_e4m3fn, device=dev)
        ksu = torch.empty((nkv, 4), dtype=torch.uint8, device=dev)
        rtp_llm_ops.cp_gather_indexer_k_quant_cache(
            pool, kq, ksu, ar.view(1, nb), fu.t32([0, nkv], dev)
        )
        ksc = ksu.view(torch.float32).squeeze(-1)
        self.assertEqual((ksc.dim(), ksc.dtype), (1, torch.float32))

        qb = torch.randn(N, self.n_heads, D, dtype=torch.bfloat16, device=dev)
        wb = torch.rand(N, self.n_heads, dtype=torch.bfloat16, device=dev)
        qf, wf = indexer_q_fp8_quant_fold(
            qb.view(1, N, self.n_heads, D), wb.view(1, N, self.n_heads)
        )
        ks = torch.zeros(N, dtype=torch.int32, device=dev)
        ke = (
            torch.arange(1, N + 1, dtype=torch.int32, device=dev).clamp(max=nkv)
            if causal
            else torch.full((N,), nkv, dtype=torch.int32, device=dev)
        )
        with fu.count_indexer_dispatch("mqa") as (cnt, fbk):
            lg = fp8_mqa_indexer_score(
                qf.view(N, self.n_heads, D),
                wf.view(N, self.n_heads),
                kq,
                ksc,
                ks,
                ke,
                clean_logits=False,
            )
        fu.assert_indexer_dispatch(cnt, fbk, mode="mqa", expected_calls=1)
        self.assertEqual((lg.shape, lg.dtype), ((N, nkv), torch.float32))
        out = torch.empty((N, topk), dtype=torch.int32, device=dev)
        rtp_llm_ops.dsv4_top_k_per_row_prefill(
            lg, ks, ke, out, N, lg.stride(0), lg.stride(1), topk
        )
        return out

    def test_chain_causal_k_scale_glue_and_multi_block_indirection(self) -> None:
        tk = self._run_chain(32, 64, 2048, causal=True)
        self.assertEqual((tk.shape, tk.dtype), ((32, 2048), torch.int32))
        for r in range(32):
            vc = min(r + 1, 64)
            self.assertTrue(
                ((tk[r, :vc] >= 0) & (tk[r, :vc] < 64)).all().item()
                and (tk[r, vc:] == -1).all().item()
            )
        self.assertEqual(self._run_chain(8, 8, 64, causal=False).shape, (8, 64))
        mb = self._run_chain(16, 192, 128, rev=True, causal=False)
        self.assertTrue(((mb >= 0) & (mb < 192)).all().item())


if __name__ == "__main__":
    unittest.main()
