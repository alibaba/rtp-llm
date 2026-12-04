"""SM100/SM103 GPU parity, CUDA graph barrier, and MegaMoe x-pack execution tests."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_se import (
    MegaMoeSEExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import mega_gate as mg
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import Gate
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.input_packer import (
    FusedMegaMoEInputPacker,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.shared_fp8_scale import (
    stage_shared_fp8_input_scales,
)
from rtp_llm.utils.model_weight import W

_DEV = torch.device("cuda:0")


def _gate(
    h=512,
    e=16,
    k=4,
    sf="sqrtsoftplus",
    is_hash=False,
    vl=False,
    vis=False,
    vs=128,
    scale=2.5,
) -> Gate:
    t2e = torch.stack(
        [torch.randperm(e, device=_DEV)[:k] for _ in range(vs)]
    ).contiguous()
    w = {
        W.moe_gate: torch.randn((e, h), dtype=torch.bfloat16, device=_DEV) * 0.1,
        W.moe_gate_bias: torch.randn((e,), dtype=torch.float32, device=_DEV) * 0.05,
        W.moe_gate_tid2eid: t2e,
    }
    if vl:
        w[W.moe_gate_bias_vl] = (
            torch.randn((e,), dtype=torch.float32, device=_DEV) * 0.05
        )
    g = Gate(0, h, e, k, sf, scale, int(is_hash), vs, layer_weights=w)
    g._has_visual_tokens = vis
    return g


def _sym_buf(cap: int, h: int, k: int, bm: int = 128):
    sf_rows = ((cap + bm - 1) // bm) * (((bm + 127) // 128) * 128)
    return SimpleNamespace(
        num_max_tokens_per_rank=cap,
        x=torch.empty((cap, h), dtype=torch.float8_e4m3fn, device=_DEV),
        x_sf=torch.empty((cap, h // 128), dtype=torch.int32, device=_DEV),
        topk_idx=torch.empty((cap, k), dtype=torch.int64, device=_DEV),
        topk_weights=torch.empty((cap, k), dtype=torch.float32, device=_DEV),
        shared_l1_acts_sf=torch.empty(
            (sf_rows, h // 128), dtype=torch.int32, device=_DEV
        ),
    )


class MegaGateSm100Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
        assert mg.is_bf16_mega_gate_available(), "deep_gemm.bf16_mega_gate required"

    def _ref_got(self, g, x, ids=None, attr="_fp32_gemm", val=True):
        args = (x,) if ids is None else (x, ids)
        with mock.patch.object(g, attr, val):
            ref = g(*args)
        return ref, g(*args)

    def _assert_parity(self, gw, gi, rw, ri, *, exact=(), rtol=2e-2, atol=5e-3):
        self.assertEqual((gi.dtype, gw.dtype), (torch.int64, torch.float32))
        ex = set(exact)
        for r in range(gi.size(0)):
            if r in ex:
                self.assertTrue(torch.equal(gi[r], ri[r]))
            else:
                self.assertEqual(set(ri[r].tolist()), set(gi[r].tolist()))
        torch.testing.assert_close(
            gw.sort(-1).values, rw.sort(-1).values, rtol=rtol, atol=atol
        )

    def test_gate_parity_nonhash_and_hash_vl(self):
        torch.manual_seed(42)
        for t in (1, 7, 17, 64):
            with self.subTest(score_func="sqrtsoftplus", tokens=t):
                g = _gate(e=256, k=6)
                x = torch.randn((t, 512), dtype=torch.bfloat16, device=_DEV)
                self.assertTrue(mg.can_use_bf16_mega_gate(g, x))
                (rw, ri), (gw, gi) = self._ref_got(g, x)
                self._assert_parity(gw, gi, rw, ri)

        sg = _gate(e=256, k=6, sf="sigmoid")
        xs = torch.randn((17, 512), dtype=torch.bfloat16, device=_DEV)
        self.assertFalse(mg.can_use_bf16_mega_gate(sg, xs))
        (rw, ri), (gw, gi) = self._ref_got(sg, xs, attr="_fused_gate", val=False)
        self.assertTrue(torch.equal(gi, ri))
        torch.testing.assert_close(gw, rw, rtol=1e-4, atol=1e-4)

        hg = _gate(e=64, k=6, is_hash=True, vl=True, vis=True, vs=64)
        orig = hg.tid2eid.clone()
        xvl = torch.randn((8, 512), dtype=torch.bfloat16, device=_DEV)
        ids = torch.tensor([1, 70, 5, 80, 11, 90, 3, 64], dtype=torch.long, device=_DEV)
        (rw, ri), (gw, gi) = self._ref_got(hg, xvl, ids)
        self.assertTrue(torch.equal(hg.tid2eid, orig))
        self._assert_parity(gw, gi, rw, ri, exact=(0, 2, 4, 6))

        hs = _gate(h=4096, is_hash=True, vs=64, scale=1.5)
        x2 = torch.randn((2, 4096), dtype=torch.bfloat16, device=_DEV)
        id2 = torch.tensor([1, 0], dtype=torch.long, device=_DEV)
        (rw, ri), (gw, gi) = self._ref_got(hs, x2, id2)
        self.assertTrue(torch.equal(gi, ri))
        torch.testing.assert_close(gw, rw, rtol=5e-2, atol=2e-2)

    def _capture(self, stream, g, x, *, expect_mega: bool, poison: bool = False):
        with torch.cuda.stream(stream):
            xs = x.clone()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=stream):
                self.assertEqual(mg.can_use_bf16_mega_gate(g, xs), expect_mega)
                w, i = g(xs)
            if poison:
                w.fill_(float("nan"))
                i.fill_(-1)
            xs.copy_(x)
            cg.replay()
            torch.cuda.current_stream(_DEV).synchronize()
        return w, i

    def test_cuda_graph_capture_and_replay_on_dedicated_stream(self):
        torch.manual_seed(7)
        g = _gate(e=64, k=6)
        x = torch.randn((4, 512), dtype=torch.bfloat16, device=_DEV)
        we, ie = g(x)

        s1 = torch.cuda.Stream(device=_DEV)
        with torch.cuda.stream(s1):
            self.assertTrue(mg.prepare_capture_stream_barrier(_DEV))
        wc, ic = self._capture(s1, g, x, expect_mega=True)
        self.assertTrue(torch.equal(ic, ie))
        torch.testing.assert_close(wc, we, rtol=1e-5, atol=1e-5)

        with mock.patch.object(mg, "can_use_bf16_mega_gate", return_value=False):
            wf_ref, if_ref = g(x)
        s2 = torch.cuda.Stream(device=_DEV)
        wf, if_ = self._capture(s2, g, x, expect_mega=False, poison=True)
        self.assertTrue(torch.equal(if_, if_ref))
        torch.testing.assert_close(wf, wf_ref, rtol=1e-5, atol=1e-5)
        self._assert_parity(wf, if_, we, ie)

    def test_mega_moe_se_forward_mega_gate_matches_gate_pack_staging(self):
        torch.manual_seed(19)
        t, h, e, k, bm = 17, 512, 64, 6, 128
        ex = MegaMoeSEExecutor.__new__(MegaMoeSEExecutor)
        torch.nn.Module.__init__(ex)
        ref_b, got_b = _sym_buf(32, h, k, bm), _sym_buf(32, h, k, bm)
        ex.cfg = SimpleNamespace(
            layer_id=0,
            n_activated_experts=k,
            dim=h,
            physical_expert_num=e,
            n_routed_experts=e,
        )
        ex._input_packer, ex._mega_buf = FusedMegaMoEInputPacker(), got_b
        ex._mega_y = torch.empty((32, h), dtype=torch.bfloat16, device=_DEV)
        ex._shared_mid_fp8 = torch.empty(
            (32, 128), dtype=torch.float8_e4m3fn, device=_DEV
        )
        ex._block_m = lambda n: bm
        ex._check_shared_expert_ready = lambda: None
        ex._shared_fp8_scale_stage_target = lambda n: (got_b.shared_l1_acts_sf, bm)

        g = _gate(h=h, e=e, k=k)
        x = torch.randn((t, h), dtype=torch.bfloat16, device=_DEV)
        out = torch.empty((t, h), dtype=torch.bfloat16, device=_DEV)
        with mock.patch.object(ex, "_launch") as launch_mock:
            y, gw, gi = ex.forward_mega_gate(x, g, out=out)
            launch_mock.assert_called_once_with(out, t, _DEV)
        self.assertIs(y, out)

        ri, rw = mg.run_bf16_mega_gate(g, x)
        FusedMegaMoEInputPacker().pack(x, rw, ri, ref_b, t)
        ref_sf = torch.empty_like(got_b.shared_l1_acts_sf)
        stage_shared_fp8_input_scales(ref_b.x_sf[:t], ref_sf, tokens=t, block_m=bm)
        rows = ((t + bm - 1) // bm) * bm
        torch.testing.assert_close(gw, rw, rtol=0, atol=0)
        pairs = (
            (gi, ri),
            (got_b.topk_idx[:t], ri),
            (got_b.topk_weights[:t], rw),
            (got_b.x[:t].view(torch.uint8), ref_b.x[:t].view(torch.uint8)),
            (got_b.x_sf[:t], ref_b.x_sf[:t]),
            (got_b.shared_l1_acts_sf[:rows], ref_sf[:rows]),
        )
        for got_t, ref_t in pairs:
            self.assertTrue(torch.equal(got_t, ref_t))


if __name__ == "__main__":
    unittest.main()
