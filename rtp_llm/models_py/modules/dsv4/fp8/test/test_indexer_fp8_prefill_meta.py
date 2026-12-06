"""UT: IndexerFP8 prefill metadata builder."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8.indexer import (
    IndexerFP8,
    _IndexerFP8PrefillMeta,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu


class _StubIndexerFP8:
    compressor = None
    _get_compressor = IndexerFP8._get_compressor

    def __init__(self, ratio: int, freqs_cis, bt, kv_eb: int) -> None:
        self.compress_ratio, self.freqs_cis = ratio, freqs_cis
        self._kv_block_table, self._kv_eb = bt, kv_eb
        self._cp_ctx = self._state_block_table = None
        self._state_eb, self.index_topk, self._kv_owner_tokens_per_block = 0, 2048, 0


def _prep(stub, bsz: int, sl: int, sp: int, dev, **kw) -> _IndexerFP8PrefillMeta:
    uv = kw.pop("use_varlen", False)
    if uv and "batch_size" not in kw:
        kw["batch_size"] = bsz
    return IndexerFP8.prepare(
        stub,
        bsz,
        sl,
        sp,
        dev,
        kv_block_table=stub._kv_block_table,
        kv_eb=stub._kv_eb,
        use_varlen=uv,
        has_prefix=kw.pop("has_prefix", sp > 0),
        **kw,
    )


class IndexerFP8PrepareTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.dev = torch.device("cuda")
        self.freqs = torch.arange(4096 * 32, dtype=torch.float32, device=self.dev).view(
            4096, 32
        )
        self.bt = fu.make_block_table(2, 16, self.dev)
        self.vstub = _StubIndexerFP8(4, self.freqs, self.bt, 64)

    def test_varlen_parity_mixed_sp_wrapped_and_legacy_fallback(self) -> None:
        kw1 = fu.build_varlen_inputs([12], [20], self.dev)
        leg = _prep(self.vstub, 1, 20, 12, self.dev)
        new = _prep(self.vstub, 1, 20, 12, self.dev, use_varlen=True, **kw1)
        self.assertEqual(
            (leg.M, leg.T, leg.sp_int, leg.end_pos, leg.is_fresh_prefill),
            (new.M, new.T, new.sp_int, new.end_pos, new.is_fresh_prefill),
        )
        for a, b, nm in (
            (leg.positions_d, new.positions_d, "positions_d"),
            (leg.ke, new.ke, "ke"),
            (leg.ks, new.ks, "ks"),
            (leg.cu_kv_seqlens, new.cu_kv_seqlens, "cu_kv_seqlens"),
            (leg.block_table_i32, new.block_table_i32, "block_table_i32"),
            (leg.freqs_cis_slice, new.freqs_cis_slice, "freqs_cis_slice"),
        ):
            fu.eq(a, b, nm)

        kw2 = fu.build_varlen_inputs([0, 8], [16, 12], self.dev)
        m2 = _prep(
            self.vstub, 2, 16, 0, self.dev, use_varlen=True, has_prefix=True, **kw2
        )
        self.assertEqual(
            (m2.M, m2.T, m2.cu_kv_seqlens.tolist(), m2.positions_d.shape),
            (28, 9, [0, 4, 9], (28,)),
        )
        idx = (0, 15, 16, 27)
        self.assertEqual([int(m2.positions_d[i].item()) for i in idx], [0, 15, 8, 19])
        self.assertEqual([int(m2.ke[i].item()) for i in idx], [0, 4, 6, 9])
        fu.eq(m2.block_table_i32, self.bt[:2].to(torch.int32))
        fu.eq(m2.freqs_cis_slice, self.freqs.index_select(0, kw2["position_ids"]))

        wrapped = {
            k: (v.view(1, -1) if torch.is_tensor(v) else v) for k, v in kw2.items()
        }
        mw = _prep(
            self.vstub, 2, 16, 0, self.dev, use_varlen=True, has_prefix=True, **wrapped
        )
        for a, b, nm in (
            (mw.positions_d, m2.positions_d, "positions_d"),
            (mw.ks, m2.ks, "ks"),
            (mw.ke, m2.ke, "ke"),
            (mw.cu_kv_seqlens, m2.cu_kv_seqlens, "cu_kv_seqlens"),
        ):
            fu.eq(a, b, nm)

        fb = _prep(self.vstub, 1, 16, 0, self.dev, **kw2)
        self.assertEqual((fb.M, fb.T, fb.cu_kv_seqlens.tolist()), (16, 4, [0, 4]))


if __name__ == "__main__":
    unittest.main()
