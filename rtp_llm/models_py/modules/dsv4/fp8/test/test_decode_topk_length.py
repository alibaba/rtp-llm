"""CPU tests for opt_flash_mla decode effective-length plumbing and sparse op."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
    _update_topk_lengths_in_place,
    allocate_decode_metadata_fp8,
    build_decode_metadata_fp8,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

WINDOW, HEAD_DIM, INDEX_TOPK, RATIOS = 128, 512, 1024, [0, 4, 128]


def _alloc(max_bs: int, q_len: int, max_seq: int, ratios=RATIOS):
    return allocate_decode_metadata_fp8(
        max_batch_size=max_bs,
        q_len=q_len,
        window_size=WINDOW,
        head_dim=HEAD_DIM,
        max_seq_len=max_seq,
        compress_ratios=ratios,
        index_topk=INDEX_TOPK,
        device=torch.device("cpu"),
    )


def _build(sp, q_len: int, max_seq: int):
    return build_decode_metadata_fp8(
        fu.t32(sp, "cpu"),
        q_len=q_len,
        window_size=WINDOW,
        head_dim=HEAD_DIM,
        max_seq_len=max_seq,
        compress_ratios=RATIOS,
        index_topk=INDEX_TOPK,
        device=torch.device("cpu"),
    )


class DecodeTopkLengthTest(unittest.TestCase):
    def test_in_place_no_realloc_full_width_and_eager_parity(self) -> None:
        meta = _alloc(16, 4, 1024 * 1024)
        self.assertEqual(
            (
                tuple(meta.swa_topk_length.shape),
                meta.swa_topk_length.dtype,
                tuple(meta.compressed_topk_length_by_ratio[128].shape),
            ),
            ((16,), torch.int32, (16,)),
        )
        p_swa = meta.swa_topk_length.data_ptr()
        p_cmp = {
            r: t.data_ptr() for r, t in meta.compressed_topk_length_by_ratio.items()
        }
        for sp_list in ([16 * 1024 - 1, 403], [128 * 1024 - 1, 50]):
            sp = fu.t32(sp_list, "cpu")
            for r in (4, 128):
                meta.compressed_lens[r][:2].copy_((sp + 4) // r)
            _update_topk_lengths_in_place(meta, sp, 2)
        self.assertEqual(meta.swa_topk_length.data_ptr(), p_swa)
        self.assertTrue(
            all(
                t.data_ptr() == p_cmp[r]
                for r, t in meta.compressed_topk_length_by_ratio.items()
            )
        )

        sp_p = fu.t32([128 * 1024 - 4, 16 * 1024 - 4, 200, 7], "cpu")
        eager, graph = _build(sp_p.tolist(), 4, 1024 * 1024), _alloc(4, 4, 1024 * 1024)
        for r in (4, 128):
            graph.compressed_lens[r][:4].copy_((sp_p + 4) // r)
        _update_topk_lengths_in_place(graph, sp_p, 4)
        fu.eq(eager.swa_topk_length, graph.swa_topk_length[:4])
        for r in (4, 128):
            fu.eq(
                eager.compressed_topk_length_by_ratio[r],
                graph.compressed_topk_length_by_ratio[r][:4],
            )

        cap, real = _alloc(4, 1, 1024 * 1024), _alloc(4, 1, 1024 * 1024)
        sp_fw = fu.t32([128 * 1024 - 1, 16 * 1024 - 1, 403, 7], "cpu")
        for m in (cap, real):
            for r in (4, 128):
                m.compressed_lens[r][:4].copy_((sp_fw + 1) // r)
        cap_p = (
            cap.swa_topk_length.data_ptr(),
            {r: t.data_ptr() for r, t in cap.compressed_topk_length_by_ratio.items()},
        )
        _update_topk_lengths_in_place(cap, sp_fw, 4, full_width=True)
        _update_topk_lengths_in_place(real, sp_fw, 4, full_width=False)
        self.assertEqual(cap.swa_topk_length[:4].tolist(), [WINDOW] * 4)
        self.assertTrue(
            bool((cap.swa_topk_length >= real.swa_topk_length).all())
            and cap.swa_topk_length.data_ptr() == cap_p[0]
        )
        for r in (4, 128):
            ct = cap.compressed_topk_length_by_ratio[r]
            self.assertEqual(
                ct[:4].tolist(), [cap.topk_total_by_ratio[r].shape[-1] - WINDOW] * 4
            )
            self.assertTrue(
                bool((ct >= real.compressed_topk_length_by_ratio[r]).all())
                and ct.data_ptr() == cap_p[1][r]
            )

        swa_only = _alloc(4, 1, 4096, ratios=[0])
        self.assertEqual(dict(swa_only.compressed_topk_length_by_ratio), {})
        _update_topk_lengths_in_place(swa_only, fu.t32([300, 50], "cpu"), 2)
        self.assertEqual(swa_only.swa_topk_length[:2].tolist(), [WINDOW, 51])
        _update_topk_lengths_in_place(
            swa_only, fu.t32([300, 50], "cpu"), 2, full_width=True
        )
        self.assertEqual(swa_only.swa_topk_length[:2].tolist(), [WINDOW, WINDOW])


if __name__ == "__main__":
    unittest.main()
