"""UT: SWA ``combine_topk_swa_indices*`` and slot_mapping Triton."""

from __future__ import annotations

import unittest

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _swa_ops_triton as sw
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

eq, t32 = fu.eq, fu.t32


def _ref_combine(tk, qsl_t, seq_t, gl_t, win: int, ratio: int, k: int, M: int, N: int):
    al = sw._SPARSE_PREFILL_TOPK_ALIGNMENT
    al_w = ((k + win + al - 1) // al) * al
    T, dev = int(tk.shape[0]), tk.device
    out = torch.full((T, al_w), -1, dtype=torch.int32, device=dev)
    lens = torch.zeros(T, dtype=torch.int32, device=dev)
    qsl, sl, gl = qsl_t.tolist(), seq_t.tolist(), gl_t.tolist()
    for b, (sl_i, gl_i) in enumerate(zip(sl, gl)):
        qs, qe = qsl[b] - qsl[0], qsl[b + 1] - qsl[0]
        ql, gs = qe - qs, sl_i - gl_i
        for loc in range(ql):
            tok, pos = qs + loc, sl_i - ql + loc
            tkl, swal = min((pos + 1) // ratio, k), min(pos + 1, win)
            if tkl > 0:
                out[tok, :tkl] = tk[tok, :tkl] + M * b
            bs = M * b + N + (pos - swal + 1 - gs)
            ar = torch.arange(bs, bs + swal, dtype=torch.int32, device=dev)
            out[tok, tkl : tkl + swal], lens[tok] = ar, tkl + swal
    return out, lens


class SwaCombineTopkTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda")
        torch.manual_seed(0)

    def test_combine_non_cp_and_cp_parity(self) -> None:
        dev = self.device
        cases = (
            (200, 0, 1, 128, [200], [0, 200], [200], 0),
            (80, 0, 1, 128, [180], [0, 80], [80 + min(100, 127)], 0),
            (100, 16, 4, 64, [100], [0, 100], [100], 128),
            (300, 4, 128, 64, [300], [0, 300], [300], 64),
            (30, 17, 2, 50, [30], [0, 30], [30], 32),
        )
        for T, topk, ratio, win, sl, qsl, gl, N in cases:
            tk = (
                torch.randint(0, max(N, 1), (T, topk), dtype=torch.int32, device=dev)
                if topk > 0
                else torch.empty((T, 0), dtype=torch.int32, device=dev)
            )
            slt, qslt, glt = t32(sl, dev), t32(qsl, dev), t32(gl, dev)
            M = max(N + win + max(gl), 1)
            gi, g_len = sw.combine_topk_swa_indices(
                tk, qslt, slt, glt, win, ratio, topk, M, N
            )
            ri, r_len = _ref_combine(tk, qslt, slt, glt, win, ratio, topk, M, N)
            eq(g_len, r_len)
            for t in range(T):
                n = int(g_len[t])
                ok = torch.equal(gi[t, :n], ri[t, :n]) and torch.all(gi[t, n:] == -1)
                self.assertTrue(ok)

        ei, el = sw.combine_topk_swa_indices(
            torch.empty((0, 0), dtype=torch.int32, device=dev),
            t32([0], dev),
            t32([], dev),
            t32([], dev),
            128,
            4,
            16,
            1,
            0,
        )
        self.assertEqual((tuple(ei.shape), tuple(el.shape)), ((0, 256), (0,)))

        win, ratio, topk, pfs, cnts = 128, 4, 64, [0, 20, 300], [8, 12, 10]
        T = sum(cnts)
        gp = torch.cat(
            [
                torch.arange(p, p + c, dtype=torch.int64, device=dev)
                for p, c in zip(pfs, cnts)
            ]
        )
        req = torch.cat(
            [
                torch.full((c,), r, dtype=torch.int32, device=dev)
                for r, c in enumerate(cnts)
            ]
        )
        pref, cuc, cus = (
            t32(pfs, dev),
            t32([0, 2, 10, 80], dev),
            t32([0, 8, 28, 166], dev),
        )
        tk = torch.randint(0, 8, (T, topk), dtype=torch.int32, device=dev)
        ar = torch.arange(topk, dtype=torch.int32, device=dev)[None].expand(T, topk)
        qsl_b = t32([0, 8, 20, 30], dev)
        sl_b = t32([p + c for p, c in zip(pfs, cnts)], dev)
        gl_b = t32([c + min(p, win - 1) for p, c in zip(pfs, cnts)], dev)
        ckw = dict(cu_cmp_offsets=cuc, cu_swa_offsets=cus)
        gi, gl = sw.combine_topk_swa_indices_cp(
            tk,
            gp,
            0,
            win,
            ratio,
            topk,
            req_id_per_token=req,
            prefix_lengths=pref,
            flash_mla_indices=True,
            **ckw,
        )
        bi, bl = sw.combine_topk_swa_indices(
            tk, qsl_b, sl_b, gl_b, win, ratio, topk, **ckw
        )
        eq(gl, bl)
        self.assertEqual(gi.shape[1], 1)
        eq(gi.squeeze(1), bi)
        di, dl = sw.combine_topk_swa_indices_cp(
            ar,
            gp,
            0,
            win,
            ratio,
            topk,
            req_id_per_token=req,
            prefix_lengths=pref,
            flash_mla_indices=False,
            dense_arange_topk=True,
            **ckw,
        )
        self.assertEqual((tuple(di.shape), dl.tolist()), ((T, 256), bl.tolist()))
        zi, zl = sw.combine_topk_swa_indices_cp(
            torch.empty((T, 0), dtype=torch.int32, device=dev),
            gp,
            0,
            win,
            1,
            0,
            req_id_per_token=req,
            prefix_lengths=pref,
            flash_mla_indices=True,
            cu_swa_offsets=cus,
        )
        self.assertEqual(
            (tuple(zi.shape), zl.tolist()),
            ((T, 1, 128), [min(int(p) + 1, win) for p in gp.tolist()]),
        )


class SwaSlotMappingTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda")
        torch.manual_seed(0)

    def test_position_slot_mapping_cuda_graph_replay(self) -> None:
        dev = self.device
        bt = torch.arange(1, 33, dtype=torch.int32, device=dev).view(32, 1)
        req = torch.full((192,), -1, dtype=torch.int32, device=dev)
        pos = torch.full((192,), -1, dtype=torch.int32, device=dev)
        seq = torch.zeros(32, dtype=torch.int32, device=dev)
        launch = lambda: sw.compute_swa_slot_mapping_from_positions(
            bt, req, pos, seq, 192, 134, 16384, 134
        )
        launch()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = launch()
        req[:3], pos[:3], seq[0], req[6], pos[6], seq[1] = (
            0,
            t32([4096, 4097, 4098], dev),
            4099,
            1,
            1000,
            1001,
        )
        g.replay()
        self.assertEqual(
            (out[0] >= 0, out[1] >= 0, out[2] >= 0, out[6] >= 0, out[3].item()),
            (True, True, True, True, -1),
        )


if __name__ == "__main__":
    unittest.main()
