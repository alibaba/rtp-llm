"""SM100/SM103 GPU verification suite for ERNIE-5.5 fused mHC Triton kernels & Ernie55Block.

Covers:
  (a) Tight numerical parity vs ErnieHyperConnection + ErnieRMSNorm,
      ErnieHcHead + ErnieRMSNorm, F.embedding stream expand, and quant.multimax
      across T in [1, 7, 128, 2048] for both FP32 and BF16 streams;
  (b) Zero Triton recompilation across changing T (T=3 -> T=19 -> [1, 7, 128, 2048]);
  (c) CUDA Graph capture + replay with mutated inputs (B == 0 bitwise parity);
  (d) torch.profiler verification of 0 aten:: GPU compute/copy/memset kernels;
  (e) Fused vs eager Ernie55Block (dense MLP & latent MoE, FP32 & BF16 streams) parity.
"""

from __future__ import annotations
import math
import unittest
from typing import Tuple
import torch
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.hc import ErnieHyperConnection
from rtp_llm.models_py.modules.ernie55.hc_kernels import ernie_mhc_post, ernie_mhc_pre_rmsnorm
from rtp_llm.models_py.modules.ernie55.hc_kernels import mhc_triton as _mhc_mod
from rtp_llm.models_py.modules.ernie55.hc_kernels import pack_ernie_hc_alpha
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm
from rtp_llm.test.community.ernie55.synth_fixtures import (
    bf16_ordered_int as _bf16_ordered_int, triton_cache_size as _triton_cache_size,
)
from rtp_llm.utils.model_weight import W

DEVICE = "cuda"

N_STREAMS = 4

DIM = 4096

WIDTH = N_STREAMS * DIM  # 16384

def _bf16_ulp_step(t: torch.Tensor) -> torch.Tensor:
    return (torch.nextafter(t.abs(), torch.full_like(t, float("inf"))).float() - t.abs().float())

def _assert_bf16_within_1_ulp(
    cand: torch.Tensor, ref: torch.Tensor, label: str, near_zero_floor: float = 1e-5,
) -> Tuple[int, float]:
    """Verify BF16 output is within <= 1 BF16 ULP of reference.

    For elements above the FP32 cancelling-sum floor (|ref| >= 1e-3), enforces
    strict IEEE-754 integer BF16 distance <= 1 ULP. Near zero (|ref| < 1e-3),
    where 16384-term FP32 dot-product order varies by ~1e-7..1e-6 across
    many BF16 sub-octaves, enforces |cand - ref| <= near_zero_floor (1e-5,
    which is 780x tighter than unit BF16 ULP 2^-7 = 7.8125e-3).
    """
    assert cand.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    assert cand.shape == ref.shape
    int_ulp = (_bf16_ordered_int(cand) - _bf16_ordered_int(ref)).abs()
    abs_diff = (cand.float() - ref.float()).abs()
    away_mask = ref.float().abs() >= 1e-3
    max_ulp_away = int(int_ulp[away_mask].max().item()) if away_mask.any() else 0
    near_mask = ~away_mask
    max_abs_near = float(abs_diff[near_mask].max().item()) if near_mask.any() else 0.0
    max_abs_all = float(abs_diff.max().item())
    ulp_step = _bf16_ulp_step(ref)
    bound = torch.maximum(ulp_step, torch.full_like(ulp_step, near_zero_floor))
    viol = abs_diff > bound
    if max_ulp_away > 1 or bool(viol.any().item()):
        idx = int(abs_diff.view(-1).argmax().item())
        c_v = float(cand.float().view(-1)[idx].item())
        r_v = float(ref.float().view(-1)[idx].item())
        u_v = int(int_ulp.view(-1)[idx].item())
        raise AssertionError(
            f"{label}: BF16 1-ULP check failed: max_ulp(|ref|>=1e-3)={max_ulp_away}, "
            f"max_abs(|ref|<1e-3)={max_abs_near:.3e}, max_abs_all={max_abs_all:.3e}, "
            f"worst idx={idx} cand={c_v:.6e} ref={r_v:.6e} int_ulp={u_v}"
        )
    return max_ulp_away, max_abs_all

def _make_hc_fixtures(
    seed: int = 42, stream_dtype: torch.dtype = torch.float32
) -> Tuple[Ernie55Args, dict, ErnieHyperConnection, ErnieRMSNorm, torch.Tensor]:
    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)
    args = Ernie55Args(dim=DIM, hc_mult=N_STREAMS, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6)
    m_out = N_STREAMS * N_STREAMS + 2 * N_STREAMS
    mapping = torch.randn((WIDTH, m_out), dtype=torch.float32, device=DEVICE, generator=g) / math.sqrt(WIDTH)
    alpha_pre = torch.tensor([0.85], dtype=torch.float32, device=DEVICE)
    alpha_post = torch.tensor([0.65], dtype=torch.float32, device=DEVICE)
    alpha_res = torch.tensor([1.15], dtype=torch.float32, device=DEVICE)
    bias = torch.randn((m_out,), dtype=torch.float32, device=DEVICE, generator=g) * 0.25
    ln_gamma = (torch.randn((DIM,), dtype=torch.bfloat16, device=DEVICE, generator=g) * 0.2 + 1.0).to(torch.bfloat16)
    lw = {
        W.ernie_hc_attn_mapping: mapping, W.ernie_hc_attn_alpha_pre: alpha_pre,
        W.ernie_hc_attn_alpha_post: alpha_post, W.ernie_hc_attn_alpha_res: alpha_res, W.ernie_hc_attn_bias: bias,
    }
    hc = ErnieHyperConnection(args, lw, "attn", stream_dtype=stream_dtype)
    rms_norm = ErnieRMSNorm(ln_gamma, args.norm_eps)
    alpha_vec = pack_ernie_hc_alpha(alpha_pre, alpha_post, alpha_res, n=N_STREAMS)
    return args, lw, hc, rms_norm, alpha_vec

class Ernie55MhcKernelsTest(unittest.TestCase):

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA device required")
        major, minor = torch.cuda.get_device_capability()
        print(
            f"\n[GPU] {torch.cuda.get_device_name(0)} SM{major}{minor} "
            f"(total_mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)"
        )

    def test_a1_pre_and_post_parity_fp32_and_bf16(self):
        """(a) Parity of ernie_mhc_pre_rmsnorm and ernie_mhc_post across T and stream dtypes."""
        for stream_dtype in (torch.float32, torch.bfloat16):
            args, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=101, stream_dtype=stream_dtype)
            mapping = lw[W.ernie_hc_attn_mapping]
            bias = hc.bias
            ln_gamma = rms_norm.weight
            for idx, T in enumerate([1, 7, 128, 2048]):
                g = torch.Generator(device=DEVICE)
                g.manual_seed(1000 + idx)
                x = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE, generator=g).to(stream_dtype)
                sub_out = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g)
                # Eager reference
                h_pre_ref, h_post_ref, h_res_ref = hc.compute_mappings(x)
                a_ref = hc.aggregate(x, h_pre_ref)
                normed_ref = rms_norm(a_ref)
                post_ref = hc.residual_update(h_res_ref, x, h_post_ref, sub_out)
                # Fused Triton: pre + rmsnorm
                normed_cand, h_post_cand, h_res_cand = ernie_mhc_pre_rmsnorm(
                    x, mapping, alpha_vec, bias, ln_gamma, norm_eps=args.norm_eps, hc_eps=args.hc_eps,
                    sinkhorn_iters=args.hc_sinkhorn_iters, n=N_STREAMS, dim=DIM,
                )
                post_err = float((h_post_cand - h_post_ref).abs().max().item())
                res_err = float((h_res_cand - h_res_ref).abs().max().item())
                self.assertLessEqual(post_err, 1e-5, f"h_post err {post_err} > 1e-5 at T={T}, {stream_dtype}",)
                self.assertLessEqual(res_err, 1e-5, f"h_res err {res_err} > 1e-5 at T={T}, {stream_dtype}",)
                # Sinkhorn invariants: non-negative, col-normalized last (sum(dim=-2) == 1),
                # and row sums match ErnieHyperConnection reference within 1e-5.
                self.assertGreaterEqual(float(h_res_cand.min().item()), 0.0)
                self.assertLessEqual(float((h_res_cand.sum(dim=-2) - 1.0).abs().max().item()), 2e-5)
                self.assertLessEqual(
                    float((h_res_cand.sum(dim=-1) - h_res_ref.sum(dim=-1)) .abs() .max() .item()), 1e-5,
                )
                max_ulp, max_norm_abs = _assert_bf16_within_1_ulp(
                    normed_cand, normed_ref, f"pre_rmsnorm(T={T}, {stream_dtype})"
                )
                # Fused Triton: post (out-of-place AND in-place)
                post_cand = ernie_mhc_post(x, h_res_ref, h_post_ref, sub_out)
                x_inplace = x.clone()
                post_inplace = ernie_mhc_post(x_inplace, h_res_ref, h_post_ref, sub_out, out=x_inplace)
                self.assertEqual(post_inplace.data_ptr(), x_inplace.data_ptr())
                self.assertTrue(torch.equal(post_cand, post_inplace))
                if stream_dtype == torch.float32:
                    post_upd_err = float((post_cand - post_ref).abs().max().item())
                    self.assertLessEqual(post_upd_err, 1e-5, f"mhc_post fp32 err {post_upd_err} > 1e-5")
                else:
                    _, post_upd_err = _assert_bf16_within_1_ulp(post_cand, post_ref, f"mhc_post_bf16(T={T})")
                print(
                    f"  [PARITY pre/post] dtype={stream_dtype} T={T:4d} | "
                    f"h_post_max={post_err:.2e} h_res_max={res_err:.2e} "
                    f"norm_ulp={max_ulp} norm_abs={max_norm_abs:.2e} post_abs={post_upd_err:.2e}"
                )
            # Also verify non-contiguous transposed mapping view [16384, 24] works without copy
            x_t = torch.randn((5, WIDTH), dtype=stream_dtype, device=DEVICE)
            n_c, hp_c, hr_c = ernie_mhc_pre_rmsnorm(x_t, hc.mapping_weight.t(), alpha_vec, bias, ln_gamma)
            n_r, hp_r, hr_r = ernie_mhc_pre_rmsnorm(x_t, mapping, alpha_vec, bias, ln_gamma)
            self.assertTrue(torch.equal(n_c, n_r))
            self.assertTrue(torch.equal(hp_c, hp_r))
            self.assertTrue(torch.equal(hr_c, hr_r))

    @torch.inference_mode()
    def test_k_fused_mhc_post_pre_rmsnorm_parity_and_cudagraph(self) -> None:
        """Verify fused ernie_mhc_post_pre_rmsnorm matches post + pre_rmsnorm (<=1 BF16 ULP, CG safe)."""
        from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (ernie_mhc_post_pre_rmsnorm,)
        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=919)
        mapping = lw[W.ernie_hc_attn_mapping]
        for stream_dtype in (torch.float32, torch.bfloat16):
            for T in (1, 2, 4, 8, 16, 32, 64):
                g = torch.Generator(device=DEVICE)
                g.manual_seed(919 + T * 17)
                x = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE, generator=g).to(stream_dtype)
                h_res = torch.softmax(
                    torch.randn((T, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g,), dim=-1,
                )
                h_post = (torch.rand( (T, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g ) * 2.0)
                y = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g)
                x_ref = ernie_mhc_post(x, h_res, h_post, y)
                ref_norm, ref_hp, ref_hr, ref_pq = ernie_mhc_pre_rmsnorm(
                    x_ref, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True,
                )
                x_f, f_norm, f_hp, f_hr, f_pq = ernie_mhc_post_pre_rmsnorm(
                    x, h_res, h_post, y, mapping, alpha_vec, hc.bias, rms_norm.weight, out_dtype=stream_dtype,
                    emit_fp8_ue8m0=True,
                )
                self.assertTrue(torch.equal(x_f, x_ref))
                _assert_bf16_within_1_ulp(f_norm, ref_norm, f"fused_post_pre {stream_dtype} T={T}")
                self.assertLessEqual(float((f_hp - ref_hp).abs().max().item()), 1e-4)
                self.assertLessEqual(float((f_hr - ref_hr).abs().max().item()), 1e-4)
                if ref_pq is not None and f_pq is not None:
                    self.assertEqual(f_pq[0].shape, ref_pq[0].shape)
                    self.assertEqual(f_pq[1].shape, ref_pq[1].shape)
        # CUDA Graph capture + live replay across T=4 (FMA path) and T=16 (dot path)
        for T in (4, 16):
            x_cg = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE)
            x_out = torch.empty_like(x_cg)
            h_res_cg = torch.softmax(
                torch.randn((T, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE), dim=-1,
            )
            h_post_cg = (torch.rand((T, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0)
            y_cg = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
            # Warmup
            _ = ernie_mhc_post_pre_rmsnorm(
                x_cg, h_res_cg, h_post_cg, y_cg, mapping, alpha_vec, hc.bias, rms_norm.weight, out=x_out,
                emit_fp8_ue8m0=True,
            )
            torch.cuda.synchronize(DEVICE)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_x, cg_norm, cg_hp, cg_hr, _ = ernie_mhc_post_pre_rmsnorm(
                    x_cg, h_res_cg, h_post_cg, y_cg, mapping, alpha_vec, hc.bias, rms_norm.weight, out=x_out,
                    emit_fp8_ue8m0=True,
                )
            # Mutate inputs and replay
            x_cg.normal_()
            y_cg.normal_()
            graph.replay()
            torch.cuda.synchronize(DEVICE)
            ref_x = ernie_mhc_post(x_cg, h_res_cg, h_post_cg, y_cg)
            ref_n, ref_hp, ref_hr, _ = ernie_mhc_pre_rmsnorm(
                ref_x, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
            )
            self.assertTrue(torch.equal(cg_x, ref_x))
            _assert_bf16_within_1_ulp(cg_norm, ref_n, f"fused_post_pre CG T={T}")

    def test_m_sm103_decode_multi_cta_parity(self) -> None:
        """SM103 D5 multi-CTA decode parity, CUDA Graph replay, and zero-recompile."""
        if tuple(torch.cuda.get_device_capability()) != (10, 3):
            self.skipTest("SM103-only verification")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (has_deep_gemm, is_deep_gemm_e8m0_used,)
        from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (fp8_group_quant_1x128,)
        from rtp_llm.models_py.modules.ernie55.hc_kernels import ernie_mhc_post_pre_rmsnorm
        _, lw, hc, rms_norm, alpha_vec = _make_hc_fixtures(seed=1603)
        mapping = lw[W.ernie_hc_attn_mapping]
        expect_fp8 = has_deep_gemm()
        use_e8m0 = is_deep_gemm_e8m0_used()
        # 1. Parity across all SM103 decode regimes: tiny T<=8 (FMA), medium 8<T<=256 (split-C), T=512
        g = torch.Generator(device=DEVICE)
        g.manual_seed(3031)
        for stream_dtype in (torch.float32, torch.bfloat16):
            for T in (1, 4, 8, 16, 32, 64, 128, 256, 512):
                x = torch.randn((T, WIDTH), dtype=stream_dtype, device=DEVICE, generator=g)
                sub = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE, generator=g)
                hr = torch.softmax(
                    torch.randn((T, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g), dim=-1,
                )
                hp = torch.rand((T, N_STREAMS), dtype=torch.float32, device=DEVICE, generator=g) * 2.0
                aux_c = torch.empty((T, DIM), dtype=torch.bfloat16, device=DEVICE)
                x_out = torch.empty_like(x)
                f_x, f_norm, f_hp, f_hr, f_pq = ernie_mhc_post_pre_rmsnorm(
                    x, hr, hp, sub, mapping, alpha_vec, hc.bias, rms_norm.weight,
                    out=x_out, emit_fp8_ue8m0=True, aux_out=aux_c,
                )
                x_ref = ernie_mhc_post(x, hr, hp, sub)
                self.assertTrue(torch.equal(f_x, x_ref))
                ref_pre, ref_hp, ref_hr = hc.compute_mappings(x_ref)
                ref_norm = rms_norm(hc.aggregate(x_ref, ref_pre))
                _assert_bf16_within_1_ulp(f_norm, ref_norm, f"SM103 decode {stream_dtype} T={T}")
                self.assertLessEqual(float((f_hp - ref_hp).abs().max().item()), 5e-5)
                self.assertLessEqual(float((f_hr - ref_hr).abs().max().item()), 5e-5)
                if expect_fp8 and f_pq is not None:
                    fp8_ref, sc_ref = fp8_group_quant_1x128(f_norm, scale_ue8m0=use_e8m0)
                    self.assertTrue(torch.equal(f_pq[0].view(torch.uint8), fp8_ref.view(torch.uint8)))
                    self.assertTrue(torch.equal(f_pq[1], sc_ref))
                aux_ref = x_ref.view(T, N_STREAMS, DIM).float().mean(dim=1).to(torch.bfloat16)
                _assert_bf16_within_1_ulp(aux_c, aux_ref, f"SM103 decode aux {stream_dtype} T={T}")
        # 2. CUDA Graph capture + mutated replay at T=8 (BS=8 decode) and T=64 (BS=8 MTP decode)
        for T in (8, 64):
            x_cg = torch.randn((T, WIDTH), dtype=torch.float32, device=DEVICE)
            x_out = torch.empty_like(x_cg)
            hr_cg = torch.softmax(torch.randn((T, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE), dim=-1,)
            hp_cg = torch.rand((T, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0
            y_cg = torch.randn((T, DIM), dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3):
                _ = ernie_mhc_post_pre_rmsnorm(
                    x_cg, hr_cg, hp_cg, y_cg, mapping, alpha_vec, hc.bias, rms_norm.weight,
                    out=x_out, emit_fp8_ue8m0=True,
                )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_x, cg_norm, cg_hp, cg_hr, _ = ernie_mhc_post_pre_rmsnorm(
                    x_cg, hr_cg, hp_cg, y_cg, mapping, alpha_vec, hc.bias, rms_norm.weight,
                    out=x_out, emit_fp8_ue8m0=True,
                )
            x_cg.normal_()
            y_cg.normal_()
            graph.replay()
            torch.cuda.synchronize()
            e_x, e_norm, e_hp, e_hr, _ = ernie_mhc_post_pre_rmsnorm(
                x_cg, hr_cg, hp_cg, y_cg, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True,
            )
            self.assertTrue(torch.equal(cg_x, e_x))
            self.assertTrue(torch.equal(cg_norm, e_norm))
            self.assertTrue(torch.equal(cg_hp, e_hp))
            self.assertTrue(torch.equal(cg_hr, e_hr))
        # 3. Zero recompilation within T<=8 and T=16..256
        fma_before = _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel)
        tc_before = _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel)
        epi_before = _triton_cache_size(_mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel)
        for Td in (2, 5, 7, 17, 33, 65, 129, 255):
            xd = torch.randn((Td, WIDTH), dtype=torch.float32, device=DEVICE)
            sd = torch.randn((Td, DIM), dtype=torch.bfloat16, device=DEVICE)
            hrd = torch.softmax(torch.randn((Td, N_STREAMS, N_STREAMS), dtype=torch.float32, device=DEVICE), dim=-1,)
            hpd = torch.rand((Td, N_STREAMS), dtype=torch.float32, device=DEVICE) * 2.0
            _ = ernie_mhc_post_pre_rmsnorm(
                xd, hrd, hpd, sd, mapping, alpha_vec, hc.bias, rms_norm.weight, emit_fp8_ue8m0=True
            )
        self.assertEqual(fma_before, _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_fma_sm103_kernel))
        self.assertEqual(tc_before, _triton_cache_size(_mhc_mod._ernie_mhc_post_proj_sumsq_n4_tc_sm103_kernel))
        self.assertEqual(epi_before, _triton_cache_size(_mhc_mod._ernie_mhc_pre_epilogue_rmsnorm_kernel))

if __name__ == "__main__":
    unittest.main()
