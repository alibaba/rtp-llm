"""UT: ``_build_swa_prefill_meta_varlen`` and concat-SWA."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
    quantize_and_insert_k_cache,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import SWA_KV

t32, eq = fu.t32, fu.eq


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ViaConcatScatterAndGatherLensTest(unittest.TestCase):
    def test_scatter_and_mixed_ragged_workspace_e2e(self) -> None:
        dev, win, eb = torch.device("cuda"), 8, 16
        torch.manual_seed(17)
        pf_l, in_l = [0, 20, 4], [5, 4, 3]
        T, exp_r = sum(in_l), sum(min(p, win - 1) + s for p, s in zip(pf_l, in_l))
        pool = torch.zeros(
            (12, eb, fu.SWA_FP8_ENTRY_BYTES), dtype=torch.uint8, device=dev
        )
        bt = t32([[0, 1], [2, 3], [4, 5]], dev)
        mk = lambda n, off=0.0: (
            (torch.arange(1, n + 1, dtype=torch.bfloat16, device=dev) + off)[:, None]
            .expand(n, 512)
            .contiguous()
        )
        r1, r2 = mk(20), mk(4, 100.0)
        quantize_and_insert_k_cache(
            r1,
            pool,
            torch.cat(
                [
                    2 * eb + torch.arange(eb, dtype=torch.int64, device=dev),
                    3 * eb + torch.arange(4, dtype=torch.int64, device=dev),
                ]
            ),
        )
        quantize_and_insert_k_cache(
            r2, pool, 4 * eb + torch.arange(4, dtype=torch.int64, device=dev)
        )

        lay = fu.make_bare_attn(
            0,
            0,
            window_size=win,
            _kv_cache=fu.StubKvCache(eb),
            _block_tables_by_type={SWA_KV: bt},
            _pool_entries_per_block=lambda _t: eb,
            _swa_entries_per_block=lambda: eb,
            _swa_cp_byte_sliced=lambda: False,
            _pool_raw_u8=lambda _t: None,
            _pool_view_3d_fp8=lambda _t: pool,
        )
        pos, req, cu = fu.flat_positions(pf_l, in_l, dev)
        pl, il = t32(pf_l, dev), t32(in_l, dev)
        kw = dict(
            seqlen=T,
            device=dev,
            any_cont=True,
            batch_size=3,
            cu_seqlens=cu,
            input_lengths=il,
            prefix_lengths=pl,
            position_ids=pos,
            req_id_per_token=req,
        )
        sm = lay._build_swa_prefill_meta_varlen(**kw)
        self.assertEqual(sm.total_ws_rows, exp_r)
        lay._cp_ctx = SimpleNamespace(
            cp_size=2,
            cp_rank=0,
            seq_len_full=T,
            input_lengths_global=il,
            input_lengths_global_host=tuple(in_l),
            prefix_lengths=pl,
            prefix_lengths_host=tuple(pf_l),
            chunk_lengths_per_req=None,
            kv_cache_sharded=False,
            cu_seqlens_global=cu,
            global_positions=pos,
        )
        self.assertEqual(
            (lay._build_swa_prefill_meta_varlen(**kw).cu_swa_offsets_cpu, exp_r),
            ((0, 5, 16), exp_r),
        )
        lay._cp_ctx = None

        kvf, cap = mk(T, 200.0), {}

        def _fake_sparse(
            *, q, kv, indices, topk_length, freqs_cis, prefill_workspace, profile_name
        ):
            cap["kv"] = kv.clone()
            return torch.zeros((T, 16), dtype=torch.bfloat16, device=dev)

        lay._flash_mla_sparse_fwd_chunked_projected = _fake_sparse
        com = fu.make_prefill_meta(
            T,
            T,
            dev,
            any_cont=True,
            row_seqlens_full=il.long(),
            use_varlen=True,
            sp_per_req=pl.long(),
            cu_seqlens=cu,
            batch_size=3,
            input_lengths=il,
            prefix_lengths=pl,
            position_ids=pos,
            req_id_per_token=req,
            max_seqlen_q=max(in_l),
            swa_meta=sm,
        )
        qkv = fu.make_prefill_qkv(T, dev=dev, kv_full=kvf)
        with mock.patch(
            "rtp_llm.models_py.modules.dsv4.fp8.attention.dispose_tensor",
            lambda _t: None,
        ):
            lay._attn_fp8_swa_via_concat(qkv, com)
        kv = cap["kv"]
        self.assertEqual(tuple(kv.shape), (exp_r, 1, 512))
        eq(kv[0:5, 0], kvf[0:5])
        torch.testing.assert_close(
            kv[5:12, 0].float(), r1[-7:].float(), rtol=0.1, atol=1.0
        )
        eq(kv[12:16, 0], kvf[5:9])
        torch.testing.assert_close(
            kv[16:20, 0].float(), r2[-4:].float(), rtol=0.1, atol=1.0
        )
        eq(kv[20:23, 0], kvf[9:12])


if __name__ == "__main__":
    unittest.main()
