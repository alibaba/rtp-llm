"""Bitwise old/new boundaries, including changing inputs in CUDA Graph replay."""

import importlib
import unittest
from itertools import product

import torch

from rtp_llm.models_py.kernels.ppu.attention import ppu_qkv_norm as _qn
from rtp_llm.models_py.kernels.ppu.hc import ppu_hc_sum as _hcs
from rtp_llm.models_py.modules.factory.linear.ppu_impl import fp8_linear as _fl

_F32, _BF = torch.float32, torch.bfloat16
_U8, _I64 = torch.uint8, torch.int64
_imp = importlib.import_module


def _cu(fn, *sh, dt=_F32):
    return fn(sh, device="cuda", dtype=dt)


def _bf(*sh):
    return _cu(torch.randn, *sh, dt=_BF)


def _ar(*a, dt=_I64):
    return torch.arange(*a, device="cuda", dtype=dt)


def _freq(rows):
    a = _cu(torch.randn, rows, 32)
    return torch.polar(torch.ones_like(a), a)


def _check_qkv_swa_case(tc, ins, qw, kw, b, q, bs):
    nqkv, rows, x, freq = _qn.normalize_decode_qkv, b * q, _bf(b, q, 1536), _freq(b * q)
    blks, st = (rows + bs - 1) // bs + 1, bs * 584 + 64
    raw0 = torch.full((blks * st,), 133, device="cuda", dtype=_U8)
    raw1 = raw0.clone()
    c0, c1 = raw0.as_strided((blks, bs, 584), (st, 584, 1)), raw1.as_strided(
        (blks, bs, 584), (st, 584, 1)
    )
    slots = _ar(rows)
    slots[::3] = -1

    def old():
        y = nqkv(x, qw, kw, freq, 1e-6, quantize_q=True)
        ins(y[1].view(-1, 512), c0, slots)
        return y, raw0

    def new():
        return (
            nqkv(
                x, qw, kw, freq, 1e-6, quantize_q=True, swa_cache=c1, slot_mapping=slots
            ),
            raw1,
        )

    def mutate():
        x.normal_()
        slots.copy_(torch.randperm(rows, device="cuda"))
        slots[1::3] = -1
        raw0.fill_(133)
        raw1.fill_(133)

    for std in (0.0, 1e-30, 1.0, 1e8):
        mutate()
        x.mul_(std)
        tc.replay(old, new, mutate)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_name() == "ZW-M890P",
    "requires a PPU M890P",
)
class DecodeFusionsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(890424)

    def same(self, actual, expected):
        if torch.is_tensor(expected):
            self.assertEqual(
                (actual.shape, actual.dtype), (expected.shape, expected.dtype)
            )
            a = _cu(torch.empty, actual.numel(), dt=actual.dtype)
            e = torch.empty_like(a)
            a.copy_(actual.reshape(-1))
            e.copy_(expected.reshape(-1))
            self.assertTrue(torch.equal(a.view(_U8), e.view(_U8)))
        elif type(expected) in (tuple, list):
            self.assertEqual(len(actual), len(expected))
            for a, e in zip(actual, expected):
                self.same(a, e)
        else:
            self.assertEqual(actual, expected)

    def replay(self, old, new, mutate):
        expected = old()
        self.same(new(), expected)
        for _ in range(3):
            new()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            actual = new()
        for _ in range(3):
            mutate()
            expected = old()
            g.replay()
            self.same(actual, expected)

    @torch.inference_mode()
    def test_hc_pre_quantized(self):
        RMSNorm = _imp("rtp_llm.models_py.modules.base.cuda.norm").RMSNorm
        PpuHCUnit = _imp("rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc").PpuHCUnit
        kw = {"options": {"DSV4_MHC_PRE_GEMM_BACKEND": "deepgemm_deterministic"}}
        kw.update(dim=4096, hc_mult=4, hc_sinkhorn_iters=20, norm_eps=1e-6, hc_eps=1e-6)
        kw.update(
            allow_graph=True, fuse_prenorm=True, fuse_norm=True, fuse_pre_quant=True
        )
        w0, b0, g0 = (
            _cu(torch.randn, 24, 16384) / 128,
            _cu(torch.randn, 24),
            _cu(torch.ones, 3),
        )
        unit, norm = PpuHCUnit(w0, b0, g0, **kw), RMSNorm(
            _cu(torch.rand, 4096, dt=_BF), 1e-6
        )
        for b, q in ((1, 1), (8, 1), (8, 4), (32, 4), (128, 4)):
            x = _bf(b, q, 4, 4096)

            def old():
                y, post, comb = unit.pre_norm(x, norm, tp_size=1, tp_rank=0)
                yq = _fl.quantize_ppu_fp8_activation(
                    y.reshape(-1, 4096), quantization="v2_column"
                )
                return y, post, comb, yq

            new = lambda: unit.pre_norm_quantized(x, norm)
            for std in (0.0, 1e-30, 1.0, 1e8):
                x.normal_().mul_(std)
                self.replay(old, new, x.normal_)

    @torch.inference_mode()
    def test_qkv_swa_cache(self):
        ins = _imp(
            "rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton"
        ).quantize_and_insert_k_cache
        qw, kw = _bf(1024), _bf(512)
        for (b, q), bs in product(
            ((1, 1), (8, 1), (8, 4), (32, 4), (128, 4)), (1, 64, 256)
        ):
            _check_qkv_swa_case(self, ins, qw, kw, b, q, bs)

    @torch.inference_mode()
    def test_hc_sum_alias_and_rounding(self):
        _imp("rtp_llm.models_py.modules.dsv4.tilelang_kernels")
        epi = _imp(
            "rtp_llm.models_py.triton_kernels.moe.shared_expert"
        ).fused_moe_epilogue
        old_post = _imp(
            "rtp_llm.models_py.3rdparty.tile_kernels.mhc.post_kernel"
        ).mhc_post_fwd
        for b, q in ((1, 1), (8, 1), (8, 4), (32, 4)):
            r, s, res = _bf(b, q, 4096), _bf(b, q, 4096), _bf(b, q, 4, 4096)
            post, comb = _cu(torch.rand, b, q, 4, 1), _cu(torch.rand, b, q, 4, 4)

            def old():
                y = epi(r.reshape(-1, 4096), s.reshape(-1, 4096), _BF).view_as(r)
                return old_post(y, res.clone(), post, comb)

            def new():
                out = _hcs.hc_post_sum(r, s, res, post, comb)
                self.assertEqual(out.data_ptr(), res.data_ptr())
                return out

            def mutate():
                for t in (r, s, res):
                    t.normal_()
                post.uniform_()
                comb.uniform_()

            self.replay(old, new, mutate)


if __name__ == "__main__":
    unittest.main()
