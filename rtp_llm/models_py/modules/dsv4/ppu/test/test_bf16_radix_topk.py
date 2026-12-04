import unittest
from itertools import product

import torch

from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import (
    bf16_radix_topk,
    canonicalize_topk_indices,
)

_I32, _BF, _F32 = torch.int32, torch.bfloat16, torch.float32


def _cu(fn, *sh, dt=_I32):
    return fn(sh, device="cuda", dtype=dt)


def _t(vals, dt=_I32):
    return torch.tensor(vals, device="cuda", dtype=dt)


def _ref_topk(x, ends, k, starts=None, sort_row=True):
    out = torch.full((x.shape[0], k), -1, device="cuda", dtype=_I32)
    sl = [0] * x.shape[0] if starts is None else starts.tolist()
    for row, (s, e) in enumerate(zip(sl, ends.tolist())):
        c = min(k, e - s)
        idx = torch.argsort(x[row, s:e], descending=True, stable=True)[:c].int() + s
        out[row, :c] = idx.sort().values if sort_row else idx
    return out if sort_row else out.sort().values


def _seed_overflow(x, w):
    x.fill_(1)
    x[:, w // 2 :] = 1.0078125
    x[1].fill_(100000)
    x[1, w // 2 :] = 200000
    x[2].fill_(0)
    x[2, ::2] = -0.0


def _capture(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


@unittest.skipUnless(torch.cuda.is_available(), "requires PPU/CUDA")
class RadixTopKTest(unittest.TestCase):
    def test_canonical_indices_preserve_padding_stride_and_graph(self):
        for k in (512, 1024):
            stor = torch.full((4, k + 11), -77, device="cuda", dtype=_I32)
            out, orig = stor[:, :k], torch.full((4, k), -1, device="cuda", dtype=_I32)
            orig[0] = torch.randperm(k, device="cuda", dtype=_I32)
            orig[1, :17] = torch.arange(16, -1, -1, device="cuda", dtype=_I32)
            orig[3] = 2 * torch.randperm(k, device="cuda", dtype=_I32)
            exp = orig.masked_fill(orig < 0, 2147483647).sort(dim=-1).values
            exp.masked_fill_(exp == 2147483647, -1)
            out.copy_(orig)
            canonicalize_topk_indices(out)
            self.assertTrue(torch.equal(out, exp))
            g = _capture(lambda: canonicalize_topk_indices(out))
            for _ in range(3):
                out.copy_(orig)
                g.replay()
                self.assertTrue(torch.equal(out, exp))
                self.assertTrue(torch.all(stor[:, k:] == -77).item())

    def test_native_candidate_overflow_and_graph_replay(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
            topk_bf16,
            topk_decode,
        )

        for dt, ws in ((_BF, (2048, 16384)), (_F32, (2048, 16384, 32768, 65537))):
            for w, k in product(ws, (512, 1024)):
                with self.subTest(dtype=dt, width=w, k=k):
                    x = _cu(torch.empty, 4, w + 128, dt=dt)[:, :w]
                    _seed_overflow(x, w)
                    lens, out = _t([w, w, w, 17]), _cu(torch.empty, 4, k)
                    st = _cu(torch.zeros, 4)
                    bf16 = dt == _BF
                    run = (
                        (lambda: topk_bf16(x, st, lens, out))
                        if bf16
                        else (lambda: topk_decode(x, lens, out))
                    )
                    g = _capture(run)
                    for rep in range(3):
                        if rep == 1:
                            x[0].fill_(1)
                            x[0, : w // 2] = 1.0078125
                        g.replay()
                        exp = _ref_topk(x, lens, k, sort_row=False)
                        self.assertTrue(
                            torch.equal(out.sort().values, exp), (rep, k, w)
                        )

    def test_wide_scores_bounds_ties_and_stride(self):
        torch.manual_seed(890617)
        for w, k in product((16385, 32768, 65537, 131072, 250000, 262144), (512, 1024)):
            with self.subTest(width=w, k=k):
                x = torch.randn(8, w + 7, device="cuda").bfloat16()[:, :w]
                x[1], x[1, ::2], x[2], x[2, ::2] = 0, -0.0, -2, 3
                x[3, :2048], x[3, 2048:4096] = float("inf"), float("-inf")
                x[7], x[7, 0] = -10, float("inf")
                st = _t([0, 37, 8111, 0, w - 17, 53, w, 0])
                en = _t([w, w - 3, w, w, w, 53, w, w])
                res, again = _cu(torch.empty, 8, k), _cu(torch.empty, 8, k)
                bf16_radix_topk(x, st, en, res)
                exp = _ref_topk(x, en, k, st, sort_row=False)
                self.assertTrue(torch.equal(res.sort().values, exp), (w, k))
                bf16_radix_topk(x, st, en, again)
                self.assertTrue(torch.equal(res, again))


if __name__ == "__main__":
    unittest.main()
