"""Verify pool-size-dependent params don't trigger Triton recompilation."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as cc
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as sd
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_ops_triton as sw
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

DEV, t32, t64 = "cuda", fu.t32, fu.t64


class NoRecompileTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_ragged_2d_workspace_kernels_no_recompile(self):
        kernels = {
            "dq_bt": sd._dequantize_and_gather_k_kernel,
            "dq_slots": sd._dequantize_and_gather_k_slots_kernel,
            "restore": sd._restore_dequantize_scatter_packed_k_cache_flat_kernel,
            "cmb": sw._combine_topk_swa_indices_kernel,
            "cmb_cp": sw._combine_topk_swa_indices_cp_kernel,
        }
        for k in kernels.values():
            k.device_caches.clear()

        bs, kc = 16, torch.zeros(
            (8, 16, cc.KV_ENTRY_BYTES), dtype=torch.uint8, device=DEV
        )
        bt = t32([[0, 1], [2, 3]], DEV)
        slots = t64(
            [[0, 1, 2, 3, -1, -1, -1, -1, -1], [16, 17, -1, -1, -1, -1, -1, -1, -1]],
            DEV,
        )
        snapshots = []
        for ws_rows, sl_v, gl_v, cu_v, n_tok in (
            (17, [5, 7], [4, 3], [0, 7], 6),
            (63, [11, 13], [8, 9], [2, 29], 10),
            (129, [15, 2], [9, 2], [1, 45], 12),
        ):
            ws = torch.empty((ws_rows, 512), dtype=torch.bfloat16, device=DEV)
            seql, gl, cud = t32(sl_v, DEV), t32(gl_v, DEV), t32(cu_v, DEV)
            sd.dequantize_and_gather_k_cache(
                ws, kc, seql, gl, bt, bs, 0, cu_dst_offsets=cud, max_tokens_hint=9
            )
            sd.dequantize_and_gather_k_cache_slots(
                ws, kc, slots, gl, 0, cu_dst_offsets=cud
            )
            ok = sd.try_restore_dequantize_scatter_packed_k_cache_flat(
                ws,
                torch.zeros((32, cc.KV_ENTRY_BYTES), dtype=torch.uint8, device=DEV),
                torch.arange(n_tok, dtype=torch.int64, device=DEV),
                t32([n_tok // 2, n_tok - n_tok // 2], DEV),
                0,
                seq_lens_total=n_tok,
                cu_dst_offsets=cud,
            )
            self.assertTrue(ok)
            topk_i, qh = (
                torch.zeros((n_tok, 4), dtype=torch.int32, device=DEV),
                n_tok // 2,
            )
            kw_cp = dict(
                window_size=8,
                compress_ratio=4,
                topk=4,
                flash_mla_indices=True,
                cu_cmp_offsets=cud,
                cu_swa_offsets=cud + 4,
            )
            sw.combine_topk_swa_indices(
                topk_i, t32([0, qh, n_tok], DEV), seql, gl, **kw_cp
            )
            sw.combine_topk_swa_indices_cp(
                topk_i,
                torch.arange(n_tok, dtype=torch.int64, device=DEV),
                sp_int=0,
                req_id_per_token=t32([0] * qh + [1] * (n_tok - qh), DEV),
                prefix_lengths=torch.zeros((2,), dtype=torch.int32, device=DEV),
                **kw_cp,
            )
            torch.cuda.synchronize()
            snapshots.append(
                {name: fu.triton_cache_size(fn) for name, fn in kernels.items()}
            )
        self.assertEqual(snapshots[0], snapshots[-1])


if __name__ == "__main__":
    unittest.main()
