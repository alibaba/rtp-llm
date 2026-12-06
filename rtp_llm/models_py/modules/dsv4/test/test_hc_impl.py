import importlib
import unittest

import dsv4_test_utils as _u
import torch


def _scale_bytes(s: torch.Tensor) -> torch.Tensor:
    return s.contiguous().view(torch.uint8).reshape(s.shape[0], s.shape[1] * 4)


def _ref_mhc_pre(x, fn, base, scale, *, hc, dim, iters=10, eps=1e-6):
    xf = x.float()
    flat = xf.reshape(xf.shape[0], hc * dim)
    mix = (flat @ fn.t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    pre = torch.sigmoid(mix[:, :hc] * scale[0] + base[:hc]) + eps
    post = torch.sigmoid(mix[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc]) * 2.0
    logits = (mix[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(xf.shape[0], hc, hc)
    cm = torch.softmax(logits, dim=-1) + eps
    cm = cm / (cm.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        cm = cm / (cm.sum(dim=-1, keepdim=True) + eps)
        cm = cm / (cm.sum(dim=-2, keepdim=True) + eps)
    return (pre.unsqueeze(-1) * xf).sum(1).to(torch.bfloat16), post.unsqueeze(-1), cm


class TestHCImpl(unittest.TestCase):
    def _require_sm10x(self) -> None:
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("requires SM100/SM103 for tf32_hc_prenorm_gemm")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_mhc_pre_norm_parity_and_tail_pad(self) -> None:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            sgl_per_token_group_quant_fp8,
        )
        from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm
        from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_fp8_quant_triton import (
            rmsnorm_fp8_quant_ue8m0,
        )
        from rtp_llm.models_py.modules.dsv4.hc import (
            can_use_fused_mhc_pre_norm,
            fused_mhc_pre_norm,
            fused_mhc_pre_norm_quant,
        )

        self._require_sm10x()
        cases = (
            ((17, 4, 4096), None, 0, False),
            ((8, 1, 4, 4096), None, 0, False),
            ((17, 4, 3200), 101, 0, True),
            ((1025, 4, 4096), 202, 1024, True),
        )
        for shape, seed, min_t, tail in cases:
            dim = shape[-1]
            u = _u.make_tilelang_hc_unit(dim=dim, device="cuda", sinkhorn_iters=10)
            if seed is not None:
                torch.manual_seed(seed)
            w = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
            norm, x = RMSNorm(w, eps=1e-6), torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16
            )
            with torch.inference_mode():
                if not can_use_fused_mhc_pre_norm(
                    x, u, norm, quant_ue8m0=tail, min_tokens=min_t
                ):
                    continue
                xp, pr, cr = u.pre(x)
                nr = (
                    norm(xp.reshape(-1, dim)).view(*xp.shape)
                    if xp.dim() > 2
                    else norm(xp)
                )
                ng, pg, cg = fused_mhc_pre_norm(x, u, norm)
                _u.close(pg, pr, atol=1e-4, rtol=1e-4)
                _u.close(cg, cr, atol=1e-4, rtol=1e-4)
                _u.close(ng, nr, atol=2e-2, rtol=2e-2)
                if len(shape) == 3 and dim % 128 == 0:
                    nqr, qr, sr = rmsnorm_fp8_quant_ue8m0(xp.clone(), w, eps=1e-6)
                    nqg, qp, qc, (qg, sg) = fused_mhc_pre_norm_quant(x, u, norm)
                    _u.close(qp, pr, atol=1e-4, rtol=1e-4)
                    _u.close(qc, cr, atol=1e-4, rtol=1e-4)
                    _u.close(nqg, nqr, atol=2e-2, rtol=2e-2)
                    self.assertEqual(
                        (tuple(sg.shape), tuple(sg.stride())),
                        (tuple(sr.shape), tuple(sr.stride())),
                    )
                    qs, ss = sgl_per_token_group_quant_fp8(
                        nqg,
                        group_size=128,
                        eps=1e-4,
                        column_major_scales=True,
                        scale_tma_aligned=True,
                        scale_ue8m0=True,
                    )
                    ag, sbg, sbs, sbr = (
                        dim // 128,
                        _scale_bytes(sg),
                        _scale_bytes(ss),
                        _scale_bytes(sr),
                    )
                    self.assertTrue(
                        _u.eq(sbg[:, :ag], sbs[:, :ag]) and torch.all(sbg[:, ag:] == 0)
                    )
                    _u.assert_fp8_scale_parity(
                        self,
                        qs,
                        qg,
                        sbs[:, :ag],
                        sbg[:, :ag],
                        min_fp8_exact=0.9999,
                        min_scale_exact=1.0,
                        max_scale_byte=0,
                    )
                    _u.close(qg.float(), qs.float(), atol=0.125, rtol=0.13)
                    _u.assert_fp8_scale_parity(
                        self,
                        qr,
                        qg,
                        sbr[:, :ag],
                        sbg[:, :ag],
                        min_fp8_exact=0.999,
                        min_scale_exact=0.9999,
                        max_scale_byte=1,
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_mhc_pre_post_and_cuda_kernel_parity(self) -> None:
        self._require_sm10x()
        from rtp_llm.models_py.modules.dsv4 import tilelang_kernels  # noqa: F401
        from rtp_llm.models_py.modules.dsv4.hc import tilelang_impl as ti
        from rtp_llm.models_py.modules.dsv4.hc.mhc_tilelang import tk_mhc_post

        tk, hc, bf = "rtp_llm.models_py.3rdparty.tile_kernels", 4, torch.bfloat16
        post_k = importlib.import_module(f"{tk}.mhc.post_kernel")._mhc_post_fwd
        pre_k = importlib.import_module(
            f"{tk}.mhc.pre_big_fuse_kernel"
        )._mhc_pre_big_fuse
        pre_ops = importlib.import_module(f"{tk}.modeling.mhc.ops.pre_big_fuse")
        for t, dim in ((18, 4096), (512, 4096), (18, 7168)):
            u = _u.make_tilelang_hc_unit(dim=dim, device="cuda", sinkhorn_iters=10)
            x, lo = torch.randn(t, hc, dim, device="cuda", dtype=bf), torch.randn(
                t, dim, device="cuda", dtype=bf
            )
            with torch.inference_mode():
                pg, post_g, comb_g = u.pre(x)
                pr, post_r, comb_r = _ref_mhc_pre(
                    x, u.fn, u.base, u.scale, hc=hc, dim=dim
                )
                _u.close(post_g, post_r, atol=5e-3, rtol=5e-3)
                _u.close(comb_g, comb_r, atol=5e-3, rtol=5e-3)
                _u.close(pg, pr, atol=2e-2, rtol=2e-2)
                og = u.post(lo, x.clone(), post_g, comb_g)
                _u.close(
                    og,
                    _u.ref_mhc_post(lo, x.clone(), post_r, comb_r),
                    atol=2e-2,
                    rtol=2e-2,
                )
                if t == 18:
                    ns = pre_ops._compute_num_split(
                        64, hc * dim, 1, torch.cuda.current_device()
                    )
                    gm, gs = torch.empty(ns, t, 24, device="cuda"), torch.empty(
                        ns, t, device="cuda"
                    )
                    pre_ops._run_deepgemm_splitk_gemm(
                        x.view(t, hc * dim), u.fn, gm, gs, ns
                    )
                    p1, c1, pre1, o1 = (
                        torch.empty(t, hc, device="cuda"),
                        torch.empty(t, 16, device="cuda"),
                        torch.empty(t, dim, dtype=bf, device="cuda"),
                        x.clone(),
                    )
                    pre_k(
                        dim,
                        1e-6,
                        1e-6,
                        1e-6,
                        2.0,
                        10,
                        n_splits=ns,
                        mhc_mult=hc,
                        delayed=False,
                        h_split=1,
                    )(gm, gs, u.scale, u.base, x, p1, p1, p1, c1, pre1)
                    post_k(hc, dim, h_blk=1024, h_split=1)(
                        comb_g.view(t, hc, hc), o1, post_g.view(t, hc), lo, o1
                    )
                    self.assertTrue(
                        _u.eq(post_g, p1.view(t, hc, 1))
                        and _u.eq(comb_g, c1.view(t, hc, hc))
                        and _u.eq(pg, pre1)
                        and _u.eq(og, o1)
                    )

        if ti._get_cuda_mhc_post_op() is None:
            self.skipTest("dsv4_mhc_post_fwd CUDA op unavailable")
        self.assertIs(ti.tk_mhc_post, ti._DEFAULT_TK_MHC_POST)
        torch.manual_seed(17)
        for dim, lead in ((4096, (4, 1)), (7168, (16,))):
            u = _u.make_tilelang_hc_unit(dim=dim, device="cuda", sinkhorn_iters=10)
            x, res = torch.randn(*lead, dim, device="cuda", dtype=bf), torch.randn(
                *lead, 4, dim, device="cuda", dtype=bf
            )
            post, comb = torch.rand(*lead, 4, 1, device="cuda"), torch.softmax(
                torch.randn(*lead, 4, 4, device="cuda"), dim=-1
            )
            w4 = lambda t: t.unsqueeze(0) if len(lead) == 1 else t
            tkr, cur = res.clone(), res.clone()
            with torch.inference_mode():
                ref = tk_mhc_post(
                    w4(x), w4(tkr), w4(post), w4(comb), hc_mult=4, out=w4(tkr)
                )
            out = u.post(x, cur, post, comb)
            self.assertEqual(
                (out.data_ptr(), tuple(out.shape)), (cur.data_ptr(), (*lead, 4, dim))
            )
            _u.close(w4(out), ref, atol=2e-2, rtol=2e-2)
            self.assertTrue(_u.eq(out, u.post(x, res.clone(), post, comb)))


if __name__ == "__main__":
    unittest.main()
