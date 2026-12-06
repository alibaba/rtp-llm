"""SM90/SM100/SM103/SM120 correctness, zero-copy view, and chain test suite for ERNIE-5.5 FP8 linears."""

from __future__ import annotations

import math
import unittest
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import per_block_cast_to_fp8
from rtp_llm.models_py.modules.ernie55.fp8_linear import (
    ErnieFp8Linear,
    ErnieGroupedFp8Einsum,
    ErnieMergedFp8Linear,
    repack_ernie_fp8_scale_to_int32,
)
from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
    quantize_grouped_bf16_to_fp8,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_masked_fp8_scale,
)
from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    build_vha_matrix,
    ernie_sigmoid_gate_mul,
    ernie_sigmoid_gate_mul_fp8_quant,
    ernie_vha_inv_rope,
    ernie_vha_inv_rope_fp8_quant,
    ernie_vha_sigmoid_gate_mul_fp8_quant,
)

_TEST_M_VALUES = (1, 7, 128, 4096)
_GROUPED_M_VALUES = (1, 7, 16, 63, 64, 128, 129, 4096)
_CHAIN_M_VALUES = (1, 7, 16, 63, 64, 128)
_MIN_COSINE_SIM = 0.9995
# Theoretical 1x128 UE8M0 E4M3 dynamic-quant relative L2 error on Gaussian inputs is
# ~0.0271 (matching sqrt(2 * (1 - 0.9995)) = 0.0316); 0.035 bounds finite-sample variance,
# while exact FP8xFP8 dequantized-operand checks below verify <= 0.0025 BF16 rounding error.
_MAX_REL_L2 = 0.035
_MIN_FP8_EXACT_COS = 0.99999
_MAX_FP8_EXACT_REL_L2 = 0.0025


def _dequant_activation_2d(x_fp8: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
    m, k = x_fp8.shape
    k_blk = math.ceil(k / 128)
    if x_s.dtype == torch.int32:
        shifts = torch.tensor([0, 8, 16, 24], device=x_fp8.device, dtype=torch.int32)
        exp_bytes = (x_s.contiguous().unsqueeze(-1) >> shifts) & 0xFF
        sf_f32 = (exp_bytes << 23).view(torch.float32).reshape(m, -1)[:, :k_blk]
    else:
        sf_f32 = x_s.float().reshape(m, -1)[:, :k_blk]
    return x_fp8.float() * sf_f32.repeat_interleave(128, dim=-1)[:, :k]


def _dequant_weight_f32(w_fp8: torch.Tensor, s_f32: torch.Tensor) -> torch.Tensor:
    n, k = w_fp8.shape
    sf = (
        s_f32.float()
        .repeat_interleave(128, dim=0)[:n]
        .repeat_interleave(128, dim=1)[:, :k]
    )
    return w_fp8.float() * sf


def _make_ernie_fp8_weight(
    n: int, k: int, seed: int, device: str = "cuda"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesize ERNIE ckpt-authentic ``[N, K]`` e4m3fn weight + F32 UE8M0 power-of-2 scales."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    std = 1.0 / math.sqrt(k)
    w_bf16 = (
        torch.randn((n, k), generator=gen, device=device, dtype=torch.bfloat16) * std
    )
    # Modulate per-128x128 block amplitude so scales span multiple UE8M0 exponents.
    n_blk = math.ceil(n / 128)
    k_blk = math.ceil(k / 128)
    exps = (
        (
            torch.arange(n_blk, device=device).unsqueeze(1) * 5
            + torch.arange(k_blk, device=device).unsqueeze(0) * 3
        )
        % 5
    ) - 2
    blk_gain = torch.pow(2.0, exps.float())
    gain_full = blk_gain.repeat_interleave(128, dim=0)[:n].repeat_interleave(
        128, dim=1
    )[:, :k]
    w_mod = (w_bf16.float() * gain_full).to(torch.bfloat16)
    w_fp8, s_f32 = per_block_cast_to_fp8(w_mod, use_ue8m0=True)
    # Confirm exact IEEE-754 power-of-two representation (zero sign + zero mantissa).
    assert int((s_f32.view(torch.int32) & 0x807FFFFF).abs().max().item()) == 0
    return w_fp8.contiguous(), s_f32.contiguous()


def _make_bf16_activation(
    m: int, k: int, seed: int, device: str = "cuda"
) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.5


def _accuracy_metrics(
    cand: torch.Tensor, ref: torch.Tensor
) -> Tuple[float, float, float]:
    c_f = cand.float().reshape(-1)
    r_f = ref.float().reshape(-1)
    cos = float(F.cosine_similarity(c_f.unsqueeze(0), r_f.unsqueeze(0), dim=-1).item())
    diff = c_f - r_f
    rel_l2 = float(
        torch.linalg.vector_norm(diff) / (torch.linalg.vector_norm(r_f) + 1e-12)
    )
    max_abs = float(diff.abs().max().item())
    return cos, rel_l2, max_abs


class Ernie55Fp8LinearTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            torch.cuda.is_available(),
            "CUDA device required for SM90/SM100/SM120 DeepGEMM test",
        )
        major, minor = torch.cuda.get_device_capability()
        self.assertIn(
            major,
            (9, 10, 12),
            f"SM90/SM100/SM120 GPU required for DeepGEMM test, got SM{major}.{minor}",
        )
        self.major = major
        self.use_ue8m0 = is_deep_gemm_e8m0_used()

    def test_repack_ernie_fp8_scale_to_int32_exact_and_non_128_multiple(self) -> None:
        for n, k in [(1024, 4096), (576, 4096), (1600, 4096), (577, 1024)]:
            n_blk = math.ceil(n / 128)
            k_blk = math.ceil(k / 128)
            raw_exp = (
                118
                + (
                    torch.arange(n_blk, device="cuda").unsqueeze(1) * 7
                    + torch.arange(k_blk, device="cuda").unsqueeze(0) * 3
                )
                % 16
            ).to(torch.int32)
            scale_f32 = (raw_exp << 23).view(torch.float32).contiguous()

            packed = repack_ernie_fp8_scale_to_int32(scale_f32, n, k)
            packed_k = math.ceil(k / 512)
            tma_n = ((n + 3) // 4) * 4
            self.assertEqual(packed.dtype, torch.int32)
            self.assertEqual(tuple(packed.shape), (n, packed_k))
            self.assertEqual(packed.stride(), (1, tma_n))

            shifts = torch.tensor([0, 8, 16, 24], device="cuda", dtype=torch.int32)
            unpacked_bytes = (
                (packed.contiguous().unsqueeze(-1) >> shifts) & 0xFF
            ).reshape(n, packed_k * 4)[:, :k_blk]
            expected_bytes = raw_exp[torch.arange(n, device="cuda") // 128]
            self.assertTrue(
                torch.equal(unpacked_bytes, expected_bytes),
                f"UE8M0 packed scale mismatch for (n={n}, k={k})",
            )

    def test_non_square_block_varying_ue8m0_marker_kv_a_576(self) -> None:
        expected_scale_dtype = torch.int32 if self.use_ue8m0 else torch.float32
        for case_idx, (label, n, k) in enumerate(
            [("kv_a_576", 576, 4096), ("q_a_kv_a_1600", 1600, 4096)]
        ):
            w_fp8, s_f32 = _make_ernie_fp8_weight(n, k, seed=101 + case_idx * 13)
            cand_lin = ErnieFp8Linear(w_fp8, s_f32)
            ref_lin = Fp8BlockLinear(w_fp8, s_f32)

            self.assertTrue(cand_lin.is_deepgemm, label)
            self.assertEqual(cand_lin.weight.dtype, torch.float8_e4m3fn, label)
            self.assertEqual(cand_lin.weight.element_size(), 1, label)
            assert cand_lin.weight_scales is not None
            self.assertEqual(cand_lin.weight_scales.dtype, expected_scale_dtype, label)
            if self.use_ue8m0:
                self.assertEqual(
                    tuple(cand_lin.weight_scales.shape),
                    (n, math.ceil(k / 512)),
                    label,
                )
            else:
                self.assertEqual(
                    tuple(cand_lin.weight_scales.shape),
                    (math.ceil(n / 128), math.ceil(k / 128)),
                    label,
                )

            tail_start = (n // 128) * 128
            w_exact = _dequant_weight_f32(w_fp8, s_f32)
            for m in _TEST_M_VALUES:
                x = _make_bf16_activation(m, k, seed=200 + case_idx * 50 + m)
                y_cand = cand_lin(x)
                y_ref = ref_lin(x)
                self.assertEqual(tuple(y_cand.shape), (m, n))

                cos_all, rel_all, _ = _accuracy_metrics(y_cand, y_ref)
                cos_tail, rel_tail, _ = _accuracy_metrics(
                    y_cand[:, tail_start:n], y_ref[:, tail_start:n]
                )
                self.assertGreater(
                    cos_all, _MIN_COSINE_SIM, f"{label} M={m} cos={cos_all}"
                )
                self.assertGreater(
                    cos_tail, _MIN_COSINE_SIM, f"{label} tail M={m} cos={cos_tail}"
                )
                self.assertLess(rel_all, _MAX_REL_L2, f"{label} M={m} rel_l2={rel_all}")
                self.assertLess(
                    rel_tail, _MAX_REL_L2, f"{label} tail M={m} rel_l2={rel_tail}"
                )

                x_fp8, x_s = cand_lin.quantize_input(x)
                self.assertEqual(x_s.dtype, expected_scale_dtype)
                self.assertEqual(x_s.stride(), (1, ((m + 3) // 4) * 4))
                y_fp8_exact = _dequant_activation_2d(x_fp8, x_s) @ w_exact.T
                cos_ex, rel_ex, _ = _accuracy_metrics(y_cand, y_fp8_exact)
                self.assertGreater(
                    cos_ex, _MIN_FP8_EXACT_COS, f"{label} exact M={m} cos={cos_ex}"
                )
                self.assertLess(
                    rel_ex, _MAX_FP8_EXACT_REL_L2, f"{label} exact M={m} rel={rel_ex}"
                )

        # Illegal CUDA FP8 shape on SM90/SM100/SM120 must raise RuntimeError
        # rather than silently falling back to Fp8BlockLinear BF16 dequantization.
        w_illegal = torch.zeros((577, 1024), dtype=torch.float8_e4m3fn, device="cuda")
        s_illegal = torch.ones((5, 8), dtype=torch.float32, device="cuda")
        with self.assertRaises(RuntimeError):
            ErnieFp8Linear(w_illegal, s_illegal)

    def test_single_linears_all_ernie_shapes(self) -> None:
        shapes = [
            ("dense_mlp_up", 14336, 4096),
            ("dense_mlp_down", 4096, 14336),
            ("d_kv_a_single", 576, 4096),
            ("d_q_a_kv_a_single", 1600, 4096),
            ("h_q_down_kv_single", 1536, 4096),
            ("h_o_proj", 4096, 8192),
            ("d_o_proj", 4096, 16384),
        ]
        for idx, (label, n, k) in enumerate(shapes):
            w_fp8, s_f32 = _make_ernie_fp8_weight(n, k, seed=300 + idx)
            cand_lin = ErnieFp8Linear(w_fp8, s_f32)
            ref_lin = Fp8BlockLinear(w_fp8, s_f32)
            self.assertTrue(cand_lin.is_deepgemm, label)
            self.assertEqual(cand_lin.weight.dtype, torch.float8_e4m3fn, label)

            for m in _TEST_M_VALUES:
                x = _make_bf16_activation(m, k, seed=400 + idx * 17 + m)
                y_cand = cand_lin(x)
                y_ref = ref_lin(x)
                cos, rel_l2, _ = _accuracy_metrics(y_cand, y_ref)
                self.assertGreater(cos, _MIN_COSINE_SIM, f"{label} M={m} cos={cos:.6f}")
                self.assertLess(
                    rel_l2, _MAX_REL_L2, f"{label} M={m} rel_l2={rel_l2:.6f}"
                )

            # Verify pre-quantized path and 3D leading dims.
            x_3d = _make_bf16_activation(14, k, seed=500 + idx).view(2, 7, k)
            y_3d = cand_lin(x_3d)
            self.assertEqual(tuple(y_3d.shape), (2, 7, n))
            x_fp8, x_scales = cand_lin.quantize_input(x_3d)
            y_3d_q = cand_lin.forward_quantized(x_fp8.view(2, 7, k), x_scales)
            self.assertTrue(
                torch.equal(y_3d, y_3d_q), f"{label} forward_quantized mismatch"
            )

    def test_merged_linears_all_ernie_shapes_and_zero_copy_views(self) -> None:
        merged_specs: List[Tuple[str, int, Sequence[int]]] = [
            ("H_q_down_kv", 4096, (1024, 512)),
            ("H_q_down_kv_comp", 4096, (1024, 512, 1024)),
            ("H_q_up_gate", 1024, (32768, 8192)),
            ("D_q_a_kv_a", 4096, (1024, 576)),
            ("D_q_b_gate_wq_b", 1024, (16384, 16384, 8192)),
            ("MoE_fc1_shared_w1_w3", 4096, (2048, 2048, 2048)),
        ]
        for spec_idx, (label, k, out_sizes) in enumerate(merged_specs):
            slices = [
                _make_ernie_fp8_weight(n_i, k, seed=600 + spec_idx * 10 + i)
                for i, n_i in enumerate(out_sizes)
            ]
            merged = ErnieMergedFp8Linear(slices)
            refs = [Fp8BlockLinear(w_i, s_i) for w_i, s_i in slices]
            self.assertTrue(merged.is_deepgemm, label)
            self.assertEqual(merged.weight.dtype, torch.float8_e4m3fn, label)

            for m in _TEST_M_VALUES:
                x = _make_bf16_activation(m, k, seed=700 + spec_idx * 31 + m)
                splits = merged(x)
                self.assertEqual(len(splits), len(out_sizes))

                base_storage_ptr = splits[0].untyped_storage().data_ptr()
                base_data_ptr = splits[0].data_ptr()
                elem_bytes = splits[0].element_size()
                col_offset = 0
                for s_idx, (y_i, n_i, ref_i) in enumerate(zip(splits, out_sizes, refs)):
                    self.assertEqual(tuple(y_i.shape), (m, n_i))
                    self.assertIsNotNone(
                        y_i._base, f"{label} slice {s_idx} is not a view"
                    )
                    self.assertEqual(
                        y_i.untyped_storage().data_ptr(),
                        base_storage_ptr,
                        f"{label} slice {s_idx} copied storage",
                    )
                    self.assertEqual(
                        y_i.data_ptr(),
                        base_data_ptr + col_offset * elem_bytes,
                        f"{label} slice {s_idx} unexpected data_ptr offset",
                    )
                    col_offset += n_i

                    y_ref_i = ref_i(x)
                    cos, rel_l2, _ = _accuracy_metrics(y_i, y_ref_i)
                    self.assertGreater(
                        cos,
                        _MIN_COSINE_SIM,
                        f"{label} slice {s_idx} M={m} cos={cos:.6f}",
                    )
                    self.assertLess(
                        rel_l2,
                        _MAX_REL_L2,
                        f"{label} slice {s_idx} M={m} rel_l2={rel_l2:.6f}",
                    )

            # Verify 3D input and forward_quantized zero-copy splits.
            x_3d = _make_bf16_activation(14, k, seed=800 + spec_idx).view(2, 7, k)
            splits_3d = merged(x_3d)
            x_fp8, x_scales = merged.quantize_input(x_3d)
            splits_3d_q = merged.forward_quantized(x_fp8.view(2, 7, k), x_scales)
            for y_a, y_b, n_i in zip(splits_3d, splits_3d_q, out_sizes):
                self.assertEqual(tuple(y_a.shape), (2, 7, n_i))
                self.assertTrue(torch.equal(y_a, y_b))

        # Non-final non-128-multiple slice (576 before 1024) must raise ValueError.
        w_576, s_576 = _make_ernie_fp8_weight(576, 4096, seed=901)
        w_1024, s_1024 = _make_ernie_fp8_weight(1024, 4096, seed=902)
        with self.assertRaises(ValueError):
            ErnieMergedFp8Linear([(w_576, s_576), (w_1024, s_1024)])

    def test_grouped_fp8_einsum_o_group(self) -> None:
        g, r, k = 8, 1024, 4096
        w_fp8, s_f32 = _make_ernie_fp8_weight(g * r, k, seed=1001)
        self.assertEqual(tuple(w_fp8.shape), (8192, 4096))
        self.assertEqual(tuple(s_f32.shape), (64, 32))

        grouped = ErnieGroupedFp8Einsum(w_fp8, s_f32, num_groups=g)
        self.assertTrue(grouped.is_deepgemm)
        self.assertEqual(grouped.is_sm120_grouped_gemm, self.major == 12)
        assert grouped.w_stk is not None and grouped.s_stk is not None
        self.assertEqual(grouped.w_stk.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(grouped.w_stk.shape), (8, 1024, 4096))
        if self.use_ue8m0:
            self.assertEqual(grouped.s_stk.dtype, torch.int32)
            self.assertEqual(tuple(grouped.s_stk.shape), (8, 1024, 8))
            self.assertEqual(grouped.s_stk.stride(), (8192, 1, 1024))
        else:
            self.assertEqual(grouped.s_stk.dtype, torch.float32)
            self.assertEqual(tuple(grouped.s_stk.shape), (8, 8, 32))
            self.assertTrue(grouped.s_stk.is_contiguous())

        w_deq = Fp8BlockLinear(w_fp8, s_f32).weight.view(g, r, k)
        w_exact_3d = _dequant_weight_f32(w_fp8, s_f32).view(g, r, k)
        expected_scale_dtype = torch.int32 if self.use_ue8m0 else torch.float32

        for m in _GROUPED_M_VALUES:
            x = _make_bf16_activation(m * g, k, seed=1100 + m).view(m, g, k)
            y_cand = grouped(x)
            y_ref = torch.einsum("tgk,grk->tgr", x, w_deq)
            self.assertEqual(tuple(y_cand.shape), (m, g, r))

            cos, rel_l2, _ = _accuracy_metrics(y_cand, y_ref)
            self.assertGreater(cos, _MIN_COSINE_SIM, f"o_group M={m} cos={cos:.6f}")
            self.assertLess(rel_l2, _MAX_REL_L2, f"o_group M={m} rel_l2={rel_l2:.6f}")

            for g_idx in range(g):
                cos_g, rel_g, _ = _accuracy_metrics(y_cand[:, g_idx], y_ref[:, g_idx])
                self.assertGreater(
                    cos_g, _MIN_COSINE_SIM, f"o_group M={m} g={g_idx} cos={cos_g:.6f}"
                )
                self.assertLess(
                    rel_g, _MAX_REL_L2, f"o_group M={m} g={g_idx} rel_l2={rel_g:.6f}"
                )

            x_fp8, x_scale = grouped.quantize_input(x)
            self.assertEqual(x_scale.dtype, expected_scale_dtype)
            self.assertEqual(x_scale.stride(0), 1)
            self.assertEqual(x_scale.stride(2), ((m + 3) // 4) * 4)
            y_q = grouped.forward_quantized(x_fp8, x_scale)
            self.assertTrue(
                torch.equal(y_cand, y_q), f"o_group M={m} forward_quantized mismatch"
            )

            x_deq_3d = _dequant_activation_2d(
                x_fp8.reshape(m * g, k), x_scale.reshape(m * g, -1)
            ).view(m, g, k)
            y_fp8_exact = torch.einsum("tgk,grk->tgr", x_deq_3d, w_exact_3d)
            cos_ex, rel_ex, _ = _accuracy_metrics(y_cand, y_fp8_exact)
            self.assertGreater(
                cos_ex, _MIN_FP8_EXACT_COS, f"o_group exact M={m} cos={cos_ex}"
            )
            self.assertLess(
                rel_ex, _MAX_FP8_EXACT_REL_L2, f"o_group exact M={m} rel={rel_ex}"
            )

            if grouped.is_sm120_grouped_gemm:
                m_buf = max(64, ((m + 63) // 64) * 64)
                fp8_gmk, scale_gmk = quantize_grouped_bf16_to_fp8(
                    x, scale_ue8m0=True, group_major_m_buf=m_buf
                )
                z_gmr = grouped.forward_quantized_sm120_gmr(
                    fp8_gmk, scale_gmk, actual_t=m
                )
                self.assertEqual(tuple(z_gmr.shape), (g, m_buf, r))
                self.assertTrue(
                    torch.equal(z_gmr[:, :m, :].permute(1, 0, 2).contiguous(), y_cand),
                    f"SM120 GMR mismatch at M={m}",
                )

        # Non-contiguous strided 3D input (exercises strided Triton quantizer)
        x_noncontig = (
            _make_bf16_activation(7 * g, k, seed=1201).view(g, 7, k).transpose(0, 1)
        )
        self.assertFalse(x_noncontig.is_contiguous())
        self.assertTrue(
            torch.equal(grouped(x_noncontig), grouped(x_noncontig.contiguous()))
        )

        # 4D leading dimensions [B, S, G, K]
        x_4d = _make_bf16_activation(14 * g, k, seed=1205).view(2, 7, g, k)
        y_4d = grouped(x_4d)
        self.assertEqual(tuple(y_4d.shape), (2, 7, g, r))

    def test_vha_grouped_einsum_sigmoid_gate_linear_chain(self) -> None:
        g, r, k_grp, d_out = 8, 1024, 4096, 4096
        w_grp, s_grp = _make_ernie_fp8_weight(g * r, k_grp, seed=1401)
        w_o, s_o = _make_ernie_fp8_weight(d_out, g * r, seed=1402)
        o_group = ErnieGroupedFp8Einsum(w_grp, s_grp, num_groups=g)
        o_proj = ErnieFp8Linear(w_o, s_o)
        o_group_ref_w = Fp8BlockLinear(w_grp, s_grp).weight.view(g, r, k_grp)
        o_proj_ref = Fp8BlockLinear(w_o, s_o)

        gen = torch.Generator(device="cuda")
        gen.manual_seed(1403)
        u_f32 = (
            torch.randn((64, 16), generator=gen, device="cuda", dtype=torch.float32)
            * 0.1
        )
        v_f32 = (
            torch.randn((64, 16), generator=gen, device="cuda", dtype=torch.float32)
            * 0.1
        )
        mix_h = build_vha_matrix(u_f32, v_f32, dtype=torch.bfloat16)

        theta = torch.arange(0, 32, device="cuda", dtype=torch.float32) * 0.01 + 0.001
        steps = torch.arange(0, 512, device="cuda", dtype=torch.float32)
        freqs_cis = torch.polar(
            torch.ones((512, 32), device="cuda"), torch.outer(steps, theta)
        )
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()

        expected_scale_dtype = torch.int32 if self.use_ue8m0 else torch.float32

        for t in _CHAIN_M_VALUES:
            attn_out = _make_bf16_activation(t * 64, 512, seed=1500 + t).view(
                t, 64, 512
            )
            pos_i32 = (torch.arange(t, device="cuda", dtype=torch.int32) * 3) % 500
            # Strided gate_raw mimicking ErnieMergedFp8Linear q_up_gate split (32768, 8192)
            q_up_gate_buf = _make_bf16_activation(t, 32768 + g * r, seed=1600 + t)
            _, gate_raw = q_up_gate_buf.split((32768, g * r), dim=-1)
            self.assertEqual(gate_raw.stride(0), 32768 + g * r)

            # BF16 reference chain
            vha_bf16 = ernie_vha_inv_rope(
                attn_out,
                freqs_row=freqs_cis.index_select(0, pos_i32.long()),
                nope_dim=448,
                vha_mix=mix_h,
            )
            z_ref = torch.einsum(
                "tgk,grk->tgr", vha_bf16.view(t, g, k_grp), o_group_ref_w
            ).reshape(t, g * r)
            gated_ref = ernie_sigmoid_gate_mul(z_ref, gate_raw)
            y_ref = o_proj_ref(gated_ref)

            # Fused FP8 chain (positional contract signature)
            vha_fp8, vha_scale = ernie_vha_inv_rope_fp8_quant(
                attn_out, freqs_ri, pos_i32, mix_h
            )
            self.assertEqual(vha_scale.dtype, expected_scale_dtype)
            vha_fp8_kw, vha_scale_kw = ernie_vha_inv_rope_fp8_quant(
                attn_out,
                nope_dim=448,
                pos_i32=pos_i32,
                freqs_table_ri=freqs_ri,
                n_groups=g,
                vha_mix=mix_h,
                is_identity=False,
            )
            self.assertTrue(
                torch.equal(vha_fp8.view(torch.uint8), vha_fp8_kw.view(torch.uint8))
            )
            self.assertTrue(torch.equal(vha_scale, vha_scale_kw))

            z_3d = o_group.forward_quantized(vha_fp8, vha_scale)
            y_fp8, y_scale = ernie_sigmoid_gate_mul_fp8_quant(z_3d, gate_raw)
            self.assertEqual(y_scale.dtype, expected_scale_dtype)
            y_cand = o_proj.forward_quantized(y_fp8, y_scale)

            cos, rel_l2, _ = _accuracy_metrics(y_cand, y_ref)
            self.assertGreater(cos, 0.999, f"chain T={t} cos={cos:.6f}")
            self.assertLess(rel_l2, 0.05, f"chain T={t} rel_l2={rel_l2:.6f}")

            # Verify z_is_gmr=True zero-copy [G, M_buf, R] sigmoid-gate-quant matches z_is_gmr=False bitwise
            m_buf = max(64, ((t + 63) // 64) * 64)
            z_gmr_synth = torch.empty(
                (g, m_buf, r), dtype=torch.bfloat16, device="cuda"
            )
            z_gmr_synth[:, :t, :].copy_(z_3d.permute(1, 0, 2))
            y_fp8_gmr, y_scale_gmr = ernie_sigmoid_gate_mul_fp8_quant(
                z_gmr_synth, gate_raw, z_is_gmr=True
            )
            self.assertTrue(
                torch.equal(y_fp8_gmr.view(torch.uint8), y_fp8.view(torch.uint8)),
                f"z_is_gmr FP8 mismatch at T={t}",
            )
            self.assertTrue(
                torch.equal(y_scale_gmr, y_scale),
                f"z_is_gmr scale mismatch at T={t}",
            )

            # On SM120, also verify end-to-end zero-copy GMR chain + CUDA Graph static buffer execution
            if o_group.is_sm120_grouped_gemm:
                static_fp8_gmk = torch.empty(
                    (g, m_buf, k_grp), dtype=torch.float8_e4m3fn, device="cuda"
                )
                static_scale_gmk = allocate_masked_fp8_scale(
                    g, m_buf, k_grp, device=torch.device("cuda"), scale_ue8m0=True
                )
                ernie_vha_inv_rope_fp8_quant(
                    attn_out,
                    freqs_ri,
                    pos_i32,
                    mix_h,
                    group_major_m_buf=m_buf,
                    out_gmk=(static_fp8_gmk, static_scale_gmk),
                )
                z_buf_gmr = o_group.forward_quantized_sm120_gmr(
                    static_fp8_gmk, static_scale_gmk, actual_t=t
                )
                y_fp8_sm120, y_scale_sm120 = ernie_sigmoid_gate_mul_fp8_quant(
                    z_buf_gmr, gate_raw, z_is_gmr=True
                )
                y_sm120 = o_proj.forward_quantized(y_fp8_sm120, y_scale_sm120)
                self.assertTrue(
                    torch.equal(y_sm120, y_cand),
                    f"SM120 zero-copy GMR chain mismatch at T={t}",
                )

    def test_bf16_and_cpu_fallbacks(self) -> None:
        # 1. BF16 scale=None fallback on CUDA
        w_bf16 = _make_bf16_activation(256, 512, seed=1301)
        x_cuda = _make_bf16_activation(5, 512, seed=1302)
        lin_bf16 = ErnieFp8Linear(w_bf16, None)
        ref_bf16 = Fp8BlockLinear(w_bf16, None)
        self.assertFalse(lin_bf16.is_deepgemm)
        self.assertTrue(torch.equal(lin_bf16(x_cuda), ref_bf16(x_cuda)))

        # 2. CPU FP8 + F32 UE8M0 fallback
        w_fp8_gpu, s_f32_gpu = _make_ernie_fp8_weight(256, 512, seed=1303)
        w_cpu, s_cpu = w_fp8_gpu.cpu(), s_f32_gpu.cpu()
        x_cpu = x_cuda.cpu()
        lin_cpu = ErnieFp8Linear(w_cpu, s_cpu)
        ref_cpu = Fp8BlockLinear(w_cpu, s_cpu)
        self.assertFalse(lin_cpu.is_deepgemm)
        self.assertTrue(torch.equal(lin_cpu(x_cpu), ref_cpu(x_cpu)))

        merged_cpu = ErnieMergedFp8Linear(
            [(w_cpu[:128], s_cpu[:1]), (w_cpu[128:], s_cpu[1:])]
        )
        s0, s1 = merged_cpu(x_cpu)
        self.assertTrue(torch.equal(torch.cat([s0, s1], dim=-1), ref_cpu(x_cpu)))

        grp_cpu = ErnieGroupedFp8Einsum(w_cpu, s_cpu, num_groups=2)
        x_grp_cpu = _make_bf16_activation(6, 512, seed=1304).cpu().view(3, 2, 512)
        ref_grp = torch.einsum(
            "tgk,grk->tgr", x_grp_cpu, ref_cpu.weight.view(2, 128, 512)
        )
        self.assertTrue(torch.equal(grp_cpu(x_grp_cpu), ref_grp))

    @torch.inference_mode()
    def test_sm103_n_chunked_linear_and_fused_vha_gate_kernels(self) -> None:
        # 1. ErnieFp8Linear SM103 N-chunking shape (40960, 1024) at M=4096
        w_qb, s_qb = _make_ernie_fp8_weight(40960, 1024, seed=1501)
        x_qb = _make_bf16_activation(4096, 1024, seed=1502)
        lin_qb = ErnieFp8Linear(w_qb, s_qb)
        ref_qb = Fp8BlockLinear(w_qb, s_qb)
        y_qb = lin_qb(x_qb)
        y_ref = ref_qb(x_qb)
        cos_qb, rel_qb, _ = _accuracy_metrics(y_qb, y_ref)
        self.assertGreater(cos_qb, _MIN_COSINE_SIM, f"40960x1024 cos={cos_qb}")
        self.assertLess(rel_qb, _MAX_REL_L2, f"40960x1024 rel={rel_qb}")
        x_qb_fp8, x_qb_s = lin_qb.quantize_input(x_qb)
        y_qb_q = lin_qb.forward_quantized(x_qb_fp8, x_qb_s)
        self.assertTrue(torch.equal(y_qb, y_qb_q))

        # 2. Multi-row sigmoid_gate_mul_fp8_quant with non-multiple-of-4 M=4097
        z_bf16 = _make_bf16_activation(4097, 8192, seed=1503)
        g_bf16 = _make_bf16_activation(4097, 8192, seed=1504)
        yg_fp8, yg_s = ernie_sigmoid_gate_mul_fp8_quant(z_bf16, g_bf16)
        yg_gmr_fp8, yg_gmr_s = ernie_sigmoid_gate_mul_fp8_quant(
            z_bf16.view(4097, 8, 1024).permute(1, 0, 2).contiguous(),
            g_bf16,
            z_is_gmr=True,
        )
        self.assertTrue(
            torch.equal(yg_fp8.view(torch.uint8), yg_gmr_fp8.view(torch.uint8))
        )
        self.assertTrue(torch.equal(yg_s, yg_gmr_s))
        yg_deq = _dequant_activation_2d(yg_fp8, yg_s)
        yg_ref = ernie_sigmoid_gate_mul(z_bf16, g_bf16)
        cos_g, rel_g, _ = _accuracy_metrics(yg_deq.to(torch.bfloat16), yg_ref)
        self.assertGreater(cos_g, _MIN_COSINE_SIM, f"sigmoid_gate M=4097 cos={cos_g}")
        self.assertLess(rel_g, _MAX_REL_L2, f"sigmoid_gate M=4097 rel={rel_g}")

        # 3. Dynamic-loop SM10x VHA inv-rope (H D=512) & VHA sigmoid-gate (D D=256/128)
        gen = torch.Generator(device="cuda").manual_seed(1505)
        u_f32 = (
            torch.randn((64, 16), generator=gen, device="cuda", dtype=torch.float32)
            * 0.1
        )
        v_f32 = (
            torch.randn((64, 16), generator=gen, device="cuda", dtype=torch.float32)
            * 0.1
        )
        mix_h = build_vha_matrix(u_f32, v_f32, dtype=torch.bfloat16)

        t_vha = 512
        theta = torch.arange(0, 32, device="cuda", dtype=torch.float32) * 0.01 + 0.001
        steps = torch.arange(0, 512, device="cuda", dtype=torch.float32)
        freqs_cis = torch.polar(
            torch.ones((512, 32), device="cuda"), torch.outer(steps, theta)
        )
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()
        pos_i32 = (torch.arange(t_vha, device="cuda", dtype=torch.int32) * 3) % 500

        o_h = _make_bf16_activation(t_vha * 64, 512, seed=1506).view(t_vha, 64, 512)
        vha_fp8, vha_s = ernie_vha_inv_rope_fp8_quant(o_h, freqs_ri, pos_i32, mix_h)
        vha_ref = ernie_vha_inv_rope(
            o_h,
            freqs_row=freqs_cis.index_select(0, pos_i32.long()),
            nope_dim=448,
            vha_mix=mix_h,
        )
        cos_vh, rel_vh, _ = _accuracy_metrics(
            _dequant_activation_2d(
                vha_fp8.reshape(t_vha, -1), vha_s.reshape(t_vha, -1)
            ).to(torch.bfloat16),
            vha_ref.reshape(t_vha, -1),
        )
        self.assertGreater(cos_vh, _MIN_COSINE_SIM, f"vha_inv_rope T=512 cos={cos_vh}")
        self.assertLess(rel_vh, _MAX_REL_L2, f"vha_inv_rope T=512 rel={rel_vh}")

        for d_dim in (128, 256):
            o_d = _make_bf16_activation(t_vha * 64, d_dim, seed=1510 + d_dim).view(
                t_vha, 64, d_dim
            )
            gate_d = _make_bf16_activation(t_vha, 64 * d_dim, seed=1520 + d_dim)
            vd_fp8, vd_s = ernie_vha_sigmoid_gate_mul_fp8_quant(
                o_d, gate_d, vha_mix=mix_h
            )
            mixed_d = torch.einsum("gh,thd->tgd", mix_h.float(), o_d.float()).to(
                torch.bfloat16
            )
            vd_ref = ernie_sigmoid_gate_mul(mixed_d.reshape(t_vha, -1), gate_d)
            cos_vd, rel_vd, _ = _accuracy_metrics(
                _dequant_activation_2d(vd_fp8, vd_s).to(torch.bfloat16), vd_ref
            )
            self.assertGreater(
                cos_vd, _MIN_COSINE_SIM, f"vha_sig_gate D={d_dim} cos={cos_vd}"
            )
            self.assertLess(rel_vd, _MAX_REL_L2, f"vha_sig_gate D={d_dim} rel={rel_vd}")

        # Large-T prefill (T > 8192) D=256 with strided gate slice (no compact copy)
        t_vha_pre = 8400
        o_pre = _make_bf16_activation(t_vha_pre * 64, 256, seed=1600).view(
            t_vha_pre, 64, 256
        )
        gate_backing = _make_bf16_activation(t_vha_pre, 64 * 256 + 8192, seed=1601)
        gate_strided = gate_backing[:, 8192:]
        self.assertFalse(gate_strided.is_contiguous())
        vp_fp8, vp_s = ernie_vha_sigmoid_gate_mul_fp8_quant(
            o_pre, gate_strided, vha_mix=mix_h
        )
        mixed_pre = torch.einsum("gh,thd->tgd", mix_h.float(), o_pre.float()).to(
            torch.bfloat16
        )
        vp_ref = ernie_sigmoid_gate_mul(mixed_pre.reshape(t_vha_pre, -1), gate_strided)
        cos_vp, rel_vp, _ = _accuracy_metrics(
            _dequant_activation_2d(vp_fp8, vp_s).to(torch.bfloat16), vp_ref
        )
        self.assertGreater(
            cos_vp, _MIN_COSINE_SIM, f"vha_sig_gate_pre D=256 cos={cos_vp}"
        )
        self.assertLess(rel_vp, _MAX_REL_L2, f"vha_sig_gate_pre D=256 rel={rel_vp}")


if __name__ == "__main__":
    unittest.main()
