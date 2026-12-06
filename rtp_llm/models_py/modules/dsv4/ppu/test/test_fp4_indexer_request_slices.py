import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer import PpuFP4Indexer

_I32, _BF, _C64, _I8 = torch.int32, torch.bfloat16, torch.complex64, torch.int8


class PpuFP4IndexerRequestSlicesTest(unittest.TestCase):
    def test_varlen_scores_each_request_against_local_k_slice(self):
        ix = PpuFP4Indexer.__new__(PpuFP4Indexer)
        torch.nn.Module.__init__(ix)
        ix._cp_ctx, ix._prefill_score_chunk_rows = None, 0
        ix._kv_pool_view = torch.empty((1, 1, 68), dtype=torch.uint8)
        ix._kv_block_table = torch.ones((2, 1), dtype=_I32)
        ix._kv_eb, ix.n_heads, ix.index_topk, ix.weight_scale = 1, 2, 2, 1.0
        ix.weights_proj, ix.freqs_cis = torch.empty((2, 3)), torch.zeros(
            (32, 1), dtype=_C64
        )
        ix._propagate_pool_to_nested, ix._clear_nested_pool = Mock(), Mock()
        ix._compute_indexer_q = Mock(return_value=torch.zeros((5, 2, 128), dtype=_BF))
        ix.compressor = Mock(_profile_label="")
        mkw = dict(M=5, T=9, sp_int=0, freqs_cis_slice=torch.zeros((5, 1), dtype=_C64))
        mkw["compressor_meta"], mkw["block_table_i32"] = NS(
            positions=torch.arange(5)
        ), torch.ones((2, 1), dtype=_I32)
        mkw["cu_kv_seqlens"] = torch.tensor([0, 4, 9], dtype=_I32)
        mkw["ks"], mkw["ke"] = torch.tensor([0, 0, 4, 4, 4], dtype=_I32), torch.tensor(
            [1, 4, 5, 7, 9], dtype=_I32
        )
        mkw["request_score_slices"] = ((0, 2, 0, 4), (2, 5, 4, 9))
        meta, x, qr = (
            NS(**mkw),
            torch.zeros((5, 3), dtype=_BF),
            torch.zeros((5, 3), dtype=_BF),
        )
        gathered = torch.arange(9 * 64, dtype=_I8).reshape(9, 64), torch.arange(
            9, dtype=_I32
        ).reshape(9, 1)
        score_calls, topk_calls = [], []

        def fake_score(qp, kp, w, st, en, **kw):
            r, width = qp[0].shape[0], kp[0].shape[0]
            score_calls.append(
                {"rows": r, "width": width, "starts": st.clone(), "ends": en.clone()}
            )
            return torch.zeros((r, width), dtype=_BF)

        def fake_topk(logits, st, en, out):
            topk_calls.append((logits.shape, st.clone(), en.clone()))
            return out.fill_(0)

        ix._score = fake_score
        mod = "rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_fp4_indexer."
        q_ret = (
            torch.zeros((5, 2, 128), dtype=_I8),
            torch.ones((5, 2), dtype=_I32),
            torch.zeros((5, 2), dtype=_BF),
        )
        with patch(
            mod + "F.linear", return_value=torch.zeros((5, 2), dtype=_BF)
        ), patch(mod + "quantize_q", return_value=q_ret), patch(
            mod + "gather_k", return_value=gathered
        ) as gather, patch(
            mod + "topk_bf16", side_effect=fake_topk
        ):
            res = ix.forward(x, qr, meta, workspace=object())

        gather.assert_called_once()
        self.assertEqual(res.shape, (5, 2))
        self.assertEqual([c["width"] for c in score_calls], [4, 5])
        self.assertEqual([c["rows"] for c in score_calls], [2, 3])
        self.assertTrue(torch.equal(score_calls[0]["starts"], torch.tensor([0, 0])))
        self.assertTrue(torch.equal(score_calls[0]["ends"], torch.tensor([1, 4])))
        self.assertTrue(torch.equal(score_calls[1]["starts"], torch.tensor([0, 0, 0])))
        self.assertTrue(torch.equal(score_calls[1]["ends"], torch.tensor([1, 3, 5])))
        self.assertEqual([s for s, _, _ in topk_calls], [(2, 4), (3, 5)])
        ix._clear_nested_pool.assert_called_once()


if __name__ == "__main__":
    unittest.main()
