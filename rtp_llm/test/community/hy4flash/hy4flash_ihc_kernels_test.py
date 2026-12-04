import unittest
import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.hy4flash import (hc_pre_kernel, ihc_epilogue_kernels,)
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection, Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (assert_bf16_ulp_bounded as _assert_bf16_ulp_bounded, max_abs_diff as _max_abs_diff)
from rtp_llm.utils.model_weight import W
_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = False
try:
    import triton  # noqa: F401
    _TRITON = True
except ImportError:
    pass
TOL = dict(rtol=1e-2, atol=1e-2)
def _eager_pre_post(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    magnitude: float,
    n: int = 4,
):
    scale = scale.reshape(2)
    flat = (streams.flatten(2).float() if streams.dim() == 4 else streams.flatten(1).float())
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat, fn) * inv
    pre_b, post_b = base.split(n, dim=-1)
    pre_scale, post_scale = scale.unbind(0)
    pre_logits, post_logits = mixes.split(n, dim=-1)
    pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + hc_eps
    post = magnitude * torch.sigmoid(post_logits * post_scale + post_b) + hc_eps
    return pre, post
def _eager_combine(post, sublayer_out, residual):
    return (post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2) + residual.float()).to(residual.dtype)
def _eager_head(streams, fn, scale, base, *, norm_eps, hc_eps):
    dtype = streams.dtype
    stream_dim = 2 if streams.dim() == 4 else 1
    flat = (streams.flatten(2) if streams.dim() == 4 else streams.flatten(1)).float()
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat, fn) * inv
    pre = torch.sigmoid(mixes * scale.float() + base) + hc_eps
    return (pre.unsqueeze(-1) * streams.float()).sum(dim=stream_dim).to(dtype)
def _eager_gate_tail(attn, gate):
    b, h, s, v = attn.shape
    gate_sig = torch.sigmoid(gate).transpose(1, 2)
    a = attn * gate_sig
    return a.transpose(1, 2).reshape(b, s, h * v)
@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class IhcEpilogueKernelParityTest(unittest.TestCase):
    def _post_operands(self, shape, seed=0):
        torch.manual_seed(seed)
        lead = shape[:-2]
        post = torch.rand(*lead, shape[-2], device="cuda")
        sub = (torch.randn(*lead, shape[-1], device="cuda") * 0.5).to(torch.bfloat16)
        residual = (torch.randn(*shape, device="cuda") * 0.5).to(torch.bfloat16)
        return post, sub, residual
    def _check_post_parity(self, shape, seed=0, atol=0):
        post, sub, residual = self._post_operands(shape, seed=seed)
        ref = _eager_combine(post, sub, residual.clone())
        with torch.inference_mode():
            got = ihc_epilogue_kernels.ihc_post_merge(post, sub, residual)
        self.assertIsNotNone(got, f"gate unexpectedly missed for {shape}")
        self.assertIs(got, residual)  # in-place: the returned buffer IS residual
        self.assertEqual(tuple(got.shape), shape)
        torch.testing.assert_close(got, ref, rtol=0, atol=atol)
        return got
    def test_post_merge_kernel_vs_eager_bit_exact(self):
        for shape in ((7, 4, 64), (2, 3, 4, 64), (4, 1, 4, 64)):
            self._check_post_parity(shape, seed=hash(shape) % 1000)
        self._check_post_parity((4, 1, 4, 3072), seed=11)
    def _gate_operands(self, shape, seed=0, gate_scale=3.0):
        torch.manual_seed(seed)
        b, h, s, v = shape
        attn = (torch.randn(b, h, s, v, device="cuda") * 0.5).to(torch.bfloat16)
        gate = (torch.randn(b, s, h, v, device="cuda") * gate_scale).to(torch.bfloat16)
        return attn, gate
    def _check_gate_parity(self, shape, seed=0):
        attn, gate = self._gate_operands(shape, seed=seed)
        ref = _eager_gate_tail(attn, gate)
        with torch.inference_mode():
            got = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        self.assertIsNotNone(got, f"gate unexpectedly missed for {shape}")
        self.assertEqual(tuple(got.shape), (shape[0], shape[2], shape[1] * shape[3]))
        self.assertEqual(got.dtype, torch.bfloat16)
        torch.testing.assert_close(got, ref, **TOL)
        if not torch.equal(got, ref):
            mism = got != ref
            self.assertLess(mism.float().mean().item(), 1e-4,
                "sigmoid-mul mismatch fraction beyond the last-ulp relaxation")
            _assert_bf16_ulp_bounded(self, got, ref)
        self.assertLess(_max_abs_diff(got, ref), 1e-2)
        return got
    def test_gate_mul_kernel_vs_eager(self):
        for shape in ((2, 4, 3, 16), (2, 4, 5, 16), (4, 32, 1, 256), (2, 64, 7, 96)):
            self._check_gate_parity(shape, seed=hash(shape) % 1000)
@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class IhcPdlStreamSplitFusionTest(unittest.TestCase):
    @staticmethod
    def _make_ihc_weights(C, *, device="cuda", fn_scale=0.01, with_post_w=False):
        fn = torch.randn(8, 4 * C, device=device, dtype=torch.float32) * fn_scale
        scale = torch.tensor([0.5, 0.5], device=device, dtype=torch.float32)
        base = torch.randn(8, device=device, dtype=torch.float32) * 0.1
        fn_h = torch.randn(4, 4 * C, device=device, dtype=torch.float32) * fn_scale
        scale_h = torch.tensor([0.5], device=device, dtype=torch.float32)
        base_h = torch.randn(4, device=device, dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device=device) * 0.1 + 1.0).to(torch.bfloat16)
        if with_post_w:
            post_w = (torch.randn(C, device=device) * 0.1 + 1.0).to(torch.bfloat16)
            return fn, scale, base, fn_h, scale_h, base_h, gamma, post_w
        return fn, scale, base, fn_h, scale_h, base_h, gamma
    def _assert_ue8m0_equal(self, q_got, qs_got, h_ref, C):
        T = h_ref.shape[0]
        rf = h_ref.float().view(T, C // 128, 128)
        am = rf.abs().amax(dim=-1).clamp(min=1e-4)
        bits = (am / 448.0).view(torch.int32)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        sf = (exp << 23).view(torch.float32)
        q_ref = torch.clamp(rf / sf.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).view(T, C)
        e4 = (exp & 0xFF).view(T, C // 512, 4)
        qs_ref = (e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24))
        self.assertTrue(torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8)))
        self.assertTrue(torch.equal(qs_got, qs_ref))
    def test_vectorized_sigmoid_gate_fp8_ue8m0_and_graph_replay(self):
        torch.manual_seed(77)
        for H in (32, 64):
            for B, S, allow_large in (
                (1, 1, False),
                (1, 6, False),
                (8, 6, False),
                (16, 6, True),
                (32, 8, True),
                (50, 6, True),
            ):
                T = B * S
                attn = (torch.randn(H, T, 256, device="cuda") * 1.5).to(torch.bfloat16)
                gate = (torch.randn(B, S, H, 256, device="cuda") * 1.5).to(torch.bfloat16)
                with torch.inference_mode():
                    res = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                        attn, gate, B, S, allow_large_t=allow_large
                    )
                    res2 = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                        attn, gate, B, S, allow_large_t=allow_large
                    )
                self.assertIsNotNone(res)
                q, s = res
                self.assertTrue(torch.equal(q.view(torch.uint8), res2[0].view(torch.uint8)))
                self.assertTrue(torch.equal(s, res2[1]))
                self.assertEqual(tuple(q.shape), (T, H * 256))
                self.assertEqual(tuple(s.shape), (T, H // 2))
                ref_bf16 = (
                    attn.permute(1, 0, 2).float()
                    * torch.sigmoid(gate.reshape(T, H, 256).float()).to(torch.bfloat16).float()
                ).to(torch.bfloat16).reshape(T, H * 256)
                self._assert_ue8m0_equal(q, s, ref_bf16, H * 256)
                if T > 64:
                    with torch.inference_mode():
                        self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(attn, gate, B, S))
        C, B, S = 3072, 8, 6
        T = B * S
        fn, scale, base, fn_h, scale_h, base_h, gamma = self._make_ihc_weights(C)
        s_src = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
        s_w1 = torch.empty_like(s_src)
        s_w2 = torch.empty_like(s_src)
        sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
        post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
        delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
        x = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
        attn = (torch.randn(64, T, 256, device="cuda") * 1.5).to(torch.bfloat16)
        gate = (torch.randn(B, S, 64, 256, device="cuda") * 1.5).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)
        with torch.inference_mode():
            s_w1.copy_(s_src)
            s_w2.copy_(s_src)
            hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(post_p, sub, s_w1, fn, scale, base, gamma, **kw)
            hc_pre_kernel.ihc_pre_mix_rmsnorm(s_src, fn, scale, base, gamma, **kw)
            hc_pre_kernel.ihc_add_pre_mix_rmsnorm(s_w2, delta, fn, scale, base, gamma, **kw)
            hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(x, fn, scale, base, gamma, **kw)
            hc_pre_kernel.ihc_head_rmsnorm(
                s_src, fn_h, scale_h, base_h, gamma, norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5
            )
            ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(attn, gate, B, S)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                s_w1.copy_(s_src)
                s_w2.copy_(s_src)
                c_s, c_p, c_h = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s_w1, fn, scale, base, gamma, **kw
                )
                p_p, p_h = hc_pre_kernel.ihc_pre_mix_rmsnorm(s_src, fn, scale, base, gamma, **kw)
                a_s, a_p, a_h = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(s_w2, delta, fn, scale, base, gamma, **kw)
                e_s, e_p, e_h = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(x, fn, scale, base, gamma, **kw)
                hd = hc_pre_kernel.ihc_head_rmsnorm(s_src, fn_h, scale_h, base_h, gamma, norm_eps=1e-5, hc_eps=1e-6,
                    rms_eps=1e-5)
                gq, gs = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(attn, gate, B, S)
            for r in range(3):
                s_src.copy_((torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16))
                sub.copy_((torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16))
                post_p.copy_(torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1)
                delta.copy_((torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16))
                x.copy_((torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16))
                attn.copy_((torch.randn(64, T, 256, device="cuda") * 1.5).to(torch.bfloat16))
                gate.copy_((torch.randn(B, S, 64, 256, device="cuda") * 1.5).to(torch.bfloat16))
                g.replay()
                torch.cuda.synchronize()
                rc_s, rc_p, rc_h = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s_src.clone(), fn, scale, base, gamma, **kw
                )
                rp_p, rp_h = hc_pre_kernel.ihc_pre_mix_rmsnorm(s_src, fn, scale, base, gamma, **kw)
                ra_s, ra_p, ra_h = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    s_src.clone(), delta, fn, scale, base, gamma, **kw
                )
                re_s, re_p, re_h = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(x, fn, scale, base, gamma, **kw)
                rhd = hc_pre_kernel.ihc_head_rmsnorm(s_src, fn_h, scale_h, base_h, gamma, norm_eps=1e-5, hc_eps=1e-6,
                    rms_eps=1e-5)
                rgq, rgs = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(attn, gate, B, S)
                self.assertTrue(torch.equal(c_s, rc_s) and torch.equal(c_p, rc_p) and torch.equal(c_h, rc_h))
                self.assertTrue(torch.equal(p_p, rp_p) and torch.equal(p_h, rp_h))
                self.assertTrue(torch.equal(a_s, ra_s) and torch.equal(a_p, ra_p) and torch.equal(a_h, ra_h))
                self.assertTrue(torch.equal(e_s, re_s) and torch.equal(e_p, re_p) and torch.equal(e_h, re_h))
                self.assertTrue(torch.equal(hd, rhd))
                self.assertTrue(torch.equal(gq.view(torch.uint8), rgq.view(torch.uint8)))
                self.assertTrue(torch.equal(gs, rgs))
    def test_round4_prefill_hilo_gemm_and_sigmoid_int64(self):
        torch.manual_seed(404)
        C = 3072
        fn = torch.randn(8, 4 * C, device="cuda", dtype=torch.float32) * 0.02
        scale = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
        base = torch.randn(8, device="cuda", dtype=torch.float32) * 0.1
        fn_h = torch.randn(4, 4 * C, device="cuda", dtype=torch.float32) * 0.02
        scale_h = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        base_h = torch.randn(4, device="cuda", dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)
        def _ref_ue8m0(h_bf16):
            t_n = h_bf16.shape[0]
            hf = h_bf16.float().view(t_n, C // 128, 128)
            am = hf.abs().amax(dim=-1).clamp(min=1e-4)
            bits = (am / 448.0).view(torch.int32)
            exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            sf = (exp << 23).view(torch.float32)
            qf = (torch.clamp(hf / sf.unsqueeze(-1), -448.0, 448.0) .to(torch.float8_e4m3fn) .view(t_n, C))
            e4 = (exp & 0xFF).view(t_n, C // 512, 4)
            qs = e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
            return qf, qs
        def _ref_mix_norm(streams_bf16, pre_f32):
            mixed = ((pre_f32.unsqueeze(-1) * streams_bf16.float()) .sum(dim=-2) .to(torch.bfloat16))
            mf = mixed.float()
            inv = torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            return (mf * inv * gamma.float()).to(torch.bfloat16)
        calls = {"mix": 0, "head": 0}
        orig_mix = hc_pre_kernel._launch_prefill_gemm_mix_rmsnorm
        orig_head = hc_pre_kernel._launch_prefill_gemm_head_rmsnorm
        def spy_mix(**kwargs):
            calls["mix"] += 1
            return orig_mix(**kwargs)
        def spy_head(**kwargs):
            calls["head"] += 1
            return orig_head(**kwargs)
        hc_pre_kernel._launch_prefill_gemm_mix_rmsnorm = spy_mix
        hc_pre_kernel._launch_prefill_gemm_head_rmsnorm = spy_head
        try:
            T = 2560
            streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
            sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
            delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
            post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
            hidden_in = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
            with torch.inference_mode():
                merged_ref = _eager_combine(post_p, sub, streams)
                pre_c, post_c = _eager_pre_post(
                    merged_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_c_ref = _ref_mix_norm(merged_ref, pre_c)
                s1 = streams.clone()
                s1_out, p1, h1 = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s1, fn, scale, base, gamma, **kw
                )
                self.assertTrue(torch.equal(s1_out, merged_ref))
                self.assertLess(_max_abs_diff(p1, post_c), 5e-5)
                torch.testing.assert_close(h1, h_c_ref, rtol=2e-2, atol=2e-2)
                s2 = streams.clone()
                s2_out, p2, h2, (q2, qs2) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s2, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s2_out, merged_ref))
                self.assertTrue(torch.equal(p2, p1))
                self.assertTrue(torch.equal(h2, h1))
                q2_ref, qs2_ref = _ref_ue8m0(h2)
                self.assertTrue(torch.equal(q2.view(torch.uint8), q2_ref.view(torch.uint8)))
                self.assertTrue(torch.equal(qs2, qs2_ref))
                pre_p, post_p_ref = _eager_pre_post(
                    streams, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_p_ref = _ref_mix_norm(streams, pre_p)
                p_pre, h_pre, (q_pre, qs_pre) = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    streams, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertLess(_max_abs_diff(p_pre, post_p_ref), 5e-5)
                torch.testing.assert_close(h_pre, h_p_ref, rtol=2e-2, atol=2e-2)
                qp_ref, qsp_ref = _ref_ue8m0(h_pre)
                self.assertTrue(torch.equal(q_pre.view(torch.uint8), qp_ref.view(torch.uint8)))
                self.assertTrue(torch.equal(qs_pre, qsp_ref))
                added_ref = (streams.float() + delta.float()).to(torch.bfloat16)
                pre_a, post_a_ref = _eager_pre_post(
                    added_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_a_ref = _ref_mix_norm(added_ref, pre_a)
                s_a = streams.clone()
                s_a_out, p_a, h_a, (q_a, qs_a) = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    s_a, delta, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s_a_out, added_ref))
                self.assertLess(_max_abs_diff(p_a, post_a_ref), 5e-5)
                torch.testing.assert_close(h_a, h_a_ref, rtol=2e-2, atol=2e-2)
                qa_ref, qsa_ref = _ref_ue8m0(h_a)
                self.assertTrue(torch.equal(q_a.view(torch.uint8), qa_ref.view(torch.uint8)))
                self.assertTrue(torch.equal(qs_a, qsa_ref))
                exp_ref = hidden_in.unsqueeze(1).expand(T, 4, C).contiguous()
                pre_e, post_e_ref = _eager_pre_post(
                    exp_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_e_ref = _ref_mix_norm(exp_ref, pre_e)
                s_e, p_e, h_e, (q_e, qs_e) = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    hidden_in, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s_e, exp_ref))
                self.assertLess(_max_abs_diff(p_e, post_e_ref), 5e-5)
                torch.testing.assert_close(h_e, h_e_ref, rtol=2e-2, atol=2e-2)
                qe_ref, qse_ref = _ref_ue8m0(h_e)
                self.assertTrue(torch.equal(q_e.view(torch.uint8), qe_ref.view(torch.uint8)))
                self.assertTrue(torch.equal(qs_e, qse_ref))
                head_raw0 = _eager_head(streams, fn_h, scale_h, base_h, norm_eps=1e-5, hc_eps=1e-6)
                h_hd0_ref = (
                    head_raw0.float()
                    * torch.rsqrt(head_raw0.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    * gamma.float()
                ).to(torch.bfloat16)
                hd0_got = hc_pre_kernel.ihc_head_rmsnorm(
                    streams, fn_h, scale_h, base_h, gamma, norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5
                )
                torch.testing.assert_close(hd0_got, h_hd0_ref, rtol=2e-2, atol=2e-2)
                head_raw1 = _eager_head(merged_ref, fn_h, scale_h, base_h, norm_eps=1e-5, hc_eps=1e-6)
                h_hd1_ref = (
                    head_raw1.float()
                    * torch.rsqrt(head_raw1.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    * gamma.float()
                ).to(torch.bfloat16)
                s_hd1 = streams.clone()
                hd1_got = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p, sub, s_hd1, fn_h, scale_h, base_h, gamma,
                    norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5,
                )
                self.assertTrue(torch.equal(s_hd1, merged_ref))
                torch.testing.assert_close(hd1_got, h_hd1_ref, rtol=2e-2, atol=2e-2)
        finally:
            hc_pre_kernel._launch_prefill_gemm_mix_rmsnorm = orig_mix
            hc_pre_kernel._launch_prefill_gemm_head_rmsnorm = orig_head
        self.assertEqual(calls, {"mix": 5, "head": 2})
        H, V, T_sg = 64, 256, 2048
        attn_sg = (torch.randn(H, T_sg, V, device="cuda") * 0.5).to(torch.bfloat16)
        gate_sg = (torch.randn(1, T_sg, H, V, device="cuda") * 2.0).to(torch.bfloat16)
        with torch.inference_mode():
            got_sg = ihc_epilogue_kernels.sigmoid_gate_mul_flash(attn_sg, gate_sg, 1, T_sg)
        ref_sg = (attn_sg.permute(1, 0, 2).unsqueeze(0) * torch.sigmoid(gate_sg)).reshape(1, T_sg, H * V)
        self.assertTrue(torch.equal(got_sg, ref_sg))
    def test_round5_tc_hilo_stage1_unmasked_stage2_and_rmsnorm_3072(self):
        from rtp_llm.models_py.modules.hy4flash import norm_kernels
        torch.manual_seed(505)
        C = 3072
        fn = torch.randn(8, 4 * C, device="cuda", dtype=torch.float32) * 0.02
        scale = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
        base = torch.randn(8, device="cuda", dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)
        post_w = (torch.randn(C, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)
        def _ref_mix_norm(streams_bf16, pre_f32):
            mixed = ((pre_f32.unsqueeze(-1) * streams_bf16.float()) .sum(dim=-2) .to(torch.bfloat16))
            mf = mixed.float()
            inv = torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            return (mf * inv * gamma.float()).to(torch.bfloat16)
        def _ref_ue8m0(h_bf16):
            t_n = h_bf16.shape[0]
            hf = h_bf16.float().view(t_n, C // 128, 128)
            am = hf.abs().amax(dim=-1).clamp(min=1e-4)
            bits = (am / 448.0).view(torch.int32)
            exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            sf = (exp << 23).view(torch.float32)
            qf = (torch.clamp(hf / sf.unsqueeze(-1), -448.0, 448.0) .to(torch.float8_e4m3fn) .view(t_n, C))
            e4 = (exp & 0xFF).view(t_n, C // 512, 4)
            qs = e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
            return qf, qs
        with torch.inference_mode():
            for T in (200, 1024):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                hidden_in = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                merged_ref = _eager_combine(post_p, sub, streams)
                pre_c, post_c = _eager_pre_post(
                    merged_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_c_ref = _ref_mix_norm(merged_ref, pre_c)
                s1 = streams.clone()
                s1_out, p1, h1, (q1, qs1) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s1, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s1_out, merged_ref))
                self.assertLess(_max_abs_diff(p1, post_c), 5e-5)
                torch.testing.assert_close(h1, h_c_ref, rtol=2e-2, atol=2e-2)
                q1_ref, qs1_ref = _ref_ue8m0(h1)
                self.assertTrue(torch.equal(q1.view(torch.uint8), q1_ref.view(torch.uint8)))
                self.assertTrue(torch.equal(qs1, qs1_ref))
                pre_0, post_0 = _eager_pre_post(streams, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0)
                p0, h0 = hc_pre_kernel.ihc_pre_mix_rmsnorm(streams, fn, scale, base, gamma, **kw)
                self.assertLess(_max_abs_diff(p0, post_0), 5e-5)
                torch.testing.assert_close(h0, _ref_mix_norm(streams, pre_0), rtol=2e-2, atol=2e-2)
                add_ref = (streams.float() + delta.float()).to(torch.bfloat16)
                pre_a, post_a = _eager_pre_post(add_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0)
                sa, pa, ha = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    streams.clone(), delta, fn, scale, base, gamma, **kw
                )
                self.assertTrue(torch.equal(sa, add_ref))
                self.assertLess(_max_abs_diff(pa, post_a), 5e-5)
                torch.testing.assert_close(ha, _ref_mix_norm(add_ref, pre_a), rtol=2e-2, atol=2e-2)
                exp_ref = hidden_in.unsqueeze(1).expand(T, 4, C).contiguous()
                pre_e, post_e = _eager_pre_post(exp_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0)
                se, pe, he = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(hidden_in, fn, scale, base, gamma, **kw)
                self.assertTrue(torch.equal(se, exp_ref))
                self.assertLess(_max_abs_diff(pe, post_e), 5e-5)
                torch.testing.assert_close(he, _ref_mix_norm(exp_ref, pre_e), rtol=2e-2, atol=2e-2)
            for T in (6, 24, 48, 64, 96, 128):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                sub_in = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                normed = norm_kernels.rmsnorm_fused(sub_in, post_w, 1e-5)
                merged_ref = _eager_combine(post_p, normed, streams)
                pre_r, post_r = _eager_pre_post(
                    merged_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                sb, pb, hb = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, normed, streams.clone(), fn, scale, base, gamma, **kw
                )
                sf, pf, hf, (qf, qsf) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, normed, streams.clone(), fn, scale, base, gamma,
                    return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(sb, merged_ref))
                self.assertTrue(torch.equal(sf, merged_ref))
                self.assertLess(_max_abs_diff(pb, post_r), 5e-5)
                self.assertTrue(torch.equal(pb, pf))
                torch.testing.assert_close(hb, hf, rtol=1e-2, atol=1e-2)
                qf_ref, qsf_ref = _ref_ue8m0(hf)
                self.assertTrue(torch.equal(qf.view(torch.uint8), qf_ref.view(torch.uint8)))
                self.assertTrue(torch.equal(qsf, qsf_ref))
            for T in (6, 96, 2048):
                x = (torch.randn(T, C, device="cuda") * 0.5).to(torch.bfloat16)
                got = norm_kernels.rmsnorm_fused(x, gamma, 1e-5)
                xf = x.float()
                ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * gamma.float()).to(
                    torch.bfloat16
                )
                torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
                self.assertLess(_max_abs_diff(got.float(), ref.float()), 0.05)
if __name__ == "__main__":
    unittest.main()
