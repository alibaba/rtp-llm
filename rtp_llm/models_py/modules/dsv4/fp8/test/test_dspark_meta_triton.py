"""UT: fused DSpARK draft decode metadata Triton kernel."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.model_desc.deepseek_v4_dspark_model import DeepSeekV4DSparkModel
from rtp_llm.models_py.modules.dsv4.fp8 import _dspark_meta_triton as dmt
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

_CUDA_OK = torch.cuda.is_available() and dmt._TRITON_AVAILABLE
_DEV = "cuda" if _CUDA_OK else "cpu"
t32, eq = fu.t32, fu.eq


def _torch_ref(gamma: int, win: int, epb: int, tpb: int, bt, pos, pf, act):
    m = DeepSeekV4DSparkModel.__new__(DeepSeekV4DSparkModel)
    m._gen_num_per_cycle, m._v4_args = gamma, SimpleNamespace(window_size=win)
    rids = torch.arange(int(pf.numel()), dtype=torch.long, device=bt.device)
    gs = DeepSeekV4DSparkModel._global_pool_slots(
        bt, rids.repeat_interleave(gamma), pos.reshape(-1), epb, tpb
    )
    return (gs, *m._build_noncausal_indices(pf, act, bt, epb, tpb))


def _pos(pf: torch.Tensor, gamma: int) -> torch.Tensor:
    ar = torch.arange(gamma, device=pf.device).view(1, gamma)
    return pf.to(torch.long).view(-1, 1) + ar


def _call(bt, pos, pf, act, g=4, w=64, e=16, t=32):
    return dmt.try_compute_dspark_decode_meta(
        bt, pos, pf, act, gamma=g, window=w, entries_per_block=e, tokens_per_block=t
    )


@unittest.skipUnless(_CUDA_OK, "CUDA/Triton unavailable")
class DSparkMetaTritonTest(unittest.TestCase):
    def _cmp(self, g: int, w: int, e: int, t: int, bt, pos, pf, act):
        ref = _torch_ref(g, w, e, t, bt, pos, pf, act)
        fused = _call(bt, pos, pf, act, g, w, e, t)
        self.assertIsNotNone(fused)
        gs, gi, gl = fused
        self.assertEqual(
            (gs.dtype, gi.dtype, gl.dtype), (torch.int64, torch.int32, torch.int32)
        )
        self.assertEqual(
            tuple(gi.shape), (int(pf.numel()) * g, ((w + g + 127) // 128) * 128)
        )
        for gv, rv in zip(fused, ref):
            eq(gv, rv)
        return fused

    def test_parity_cases_and_randomized_shapes(self):
        cases = (
            (
                "mixed_sent",
                8,
                200,
                134,
                256,
                [[3, 4, 0, 6], [0] * 4, [7, 8, 9, 10], [-1, 12, 13, 14]],
                [500, 0, 130, 40],
            ),
            (
                "nonpow2_g",
                5,
                64,
                16,
                32,
                [[3, 0, 5], [6, 7, -2], [0, 9, 10]],
                [33, 200, 7],
            ),
        )
        for label, g, win, epb, tpb, btl, pfl in cases:
            with self.subTest(case=label):
                pf = t32(pfl, _DEV)
                self._cmp(g, win, epb, tpb, t32(btl, _DEV), _pos(pf, g), pf, pf > 0)

        pf_ov = t32([800], _DEV)
        gs, gi, _ = self._cmp(
            4, 4096, 64, 256, t32([[9, 10]], _DEV), _pos(pf_ov, 4), pf_ov, pf_ov > 0
        )
        self.assertTrue(
            torch.all(gi[0, :512] >= 0)
            and torch.all(gi[0, 512:] == -1)
            and torch.all(gs == -1)
        )

        pf_neg = t32([40, 33], _DEV)
        pos_neg = _pos(pf_neg, 4)
        pos_neg[1, 2:] = -1
        gsn, _, _ = self._cmp(
            4, 64, 16, 32, t32([[3, 4], [5, 6]], _DEV), pos_neg, pf_neg, pf_neg > 0
        )
        self.assertTrue(torch.all(gsn[6:8] == -1))

        g, w, e, t, pfx = 8, 192, 134, 256, 431
        pf_p = t32([pfx, 0], _DEV)
        gs, gi, gl = self._cmp(
            g,
            w,
            e,
            t,
            t32([[5, 6, 7, 8], [0] * 4], _DEV),
            _pos(pf_p, g),
            pf_p,
            pf_p > 0,
        )
        self.assertEqual((int(gl[0]), int(gl[1])), (w + g, 0))
        self.assertTrue(
            all(torch.equal(gi[i], gi[0]) for i in range(1, g))
            and torch.all(gi[g:] == -1)
        )
        self.assertEqual(gs[:g].tolist(), [6 * e + (pfx + i) % e for i in range(g)])
        self.assertTrue(torch.all(gs[g:] == -1))

        torch.manual_seed(20261126)
        for g in (1, 3, 8, 16):
            for w in (7, 128, 511):
                for e, t in ((134, 256), (16, 16), (256, 64)):
                    bt = torch.randint(-1, 30, (5, 7), dtype=torch.int32, device=_DEV)
                    bt[0] = torch.randint(1, 30, (7,), dtype=torch.int32, device=_DEV)
                    pf = torch.randint(0, 1500, (5,), dtype=torch.int32, device=_DEV)
                    self._cmp(g, w, e, t, bt, _pos(pf, g), pf, pf > 0)


@unittest.skipUnless(_CUDA_OK, "CUDA/Triton unavailable")
class DSparkMetaCudaGraphTest(unittest.TestCase):
    def test_replay_and_int64_active_flag(self):
        g, w, e, t = 8, 192, 134, 256
        torch.manual_seed(7)
        bt = torch.randint(1, 50, (4, 6), dtype=torch.int32, device=_DEV)
        bt[3, :] = 0
        pf = t32([431, 17, 1000, 0], _DEV)
        pos, act = _pos(pf, g), pf > 0
        launch = lambda: _call(bt, pos, pf, act, g, w, e, t)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            dw = launch()
        torch.cuda.current_stream().wait_stream(side)
        del dw
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = launch()
        self.assertIsNotNone(static_out)
        npf = t32([500, 0, 130, 40], _DEV)
        nbt = torch.randint(-1, 60, (4, 6), dtype=torch.int32, device=_DEV)
        nbt[0] = torch.randint(1, 60, (6,), dtype=torch.int32, device=_DEV)
        pf.copy_(npf)
        bt.copy_(nbt)
        act.copy_(npf > 0)
        pos.copy_(_pos(npf, g))
        graph.replay()
        torch.cuda.synchronize()
        for gv, rv in zip(static_out, _torch_ref(g, w, e, t, bt, pos, pf, act)):
            eq(gv, rv)

        bt2 = torch.randint(1, 40, (2, 16), dtype=torch.int32, device=_DEV)
        pf2 = t32([120, 90], _DEV)
        pos2, act2 = _pos(pf2, 4), torch.tensor(
            [1 << 32, 0], dtype=torch.int64, device=_DEV
        )
        got2 = _call(bt2, pos2, pf2, act2)
        self.assertIsNotNone(got2)
        for gv, rv in zip(got2, _torch_ref(4, 64, 16, 32, bt2, pos2, pf2, act2)):
            eq(gv, rv)


if __name__ == "__main__":
    unittest.main()
