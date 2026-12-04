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
    ErnieFp8Linear, ErnieGroupedFp8Einsum, ErnieMergedFp8Linear,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (allocate_masked_fp8_scale,)
from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    build_vha_matrix, ernie_sigmoid_gate_mul, ernie_sigmoid_gate_mul_fp8_quant, ernie_vha_inv_rope,
    ernie_vha_inv_rope_fp8_quant,
)

_TEST_M_VALUES = (1, 7, 128, 4096)

_CHAIN_M_VALUES = (1, 7, 16, 63, 64, 128)

_MIN_COSINE_SIM = 0.9995

_MAX_REL_L2 = 0.035

def _make_ernie_fp8_weight(n: int, k: int, seed: int, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesize ERNIE ckpt-authentic ``[N, K]`` e4m3fn weight + F32 UE8M0 power-of-2 scales."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    std = 1.0 / math.sqrt(k)
    w_bf16 = (torch.randn((n, k), generator=gen, device=device, dtype=torch.bfloat16) * std)
    # Modulate per-128x128 block amplitude so scales span multiple UE8M0 exponents.
    n_blk = math.ceil(n / 128)
    k_blk = math.ceil(k / 128)
    exps = (
        (torch.arange(n_blk, device=device).unsqueeze(1) * 5 + torch.arange(k_blk, device=device).unsqueeze(0) * 3)
        % 5
    ) - 2
    blk_gain = torch.pow(2.0, exps.float())
    gain_full = blk_gain.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
    w_mod = (w_bf16.float() * gain_full).to(torch.bfloat16)
    w_fp8, s_f32 = per_block_cast_to_fp8(w_mod, use_ue8m0=True)
    # Confirm exact IEEE-754 power-of-two representation (zero sign + zero mantissa).
    assert int((s_f32.view(torch.int32) & 0x807FFFFF).abs().max().item()) == 0
    return w_fp8.contiguous(), s_f32.contiguous()

def _make_bf16_activation(m: int, k: int, seed: int, device: str = "cuda") -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.5

def _accuracy_metrics(cand: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float, float]:
    c_f = cand.float().reshape(-1)
    r_f = ref.float().reshape(-1)
    cos = float(F.cosine_similarity(c_f.unsqueeze(0), r_f.unsqueeze(0), dim=-1).item())
    diff = c_f - r_f
    rel_l2 = float(torch.linalg.vector_norm(diff) / (torch.linalg.vector_norm(r_f) + 1e-12))
    max_abs = float(diff.abs().max().item())
    return cos, rel_l2, max_abs

class Ernie55Fp8LinearTest(unittest.TestCase):

    def setUp(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA device required for SM90/SM100/SM120 DeepGEMM test",)
        major, minor = torch.cuda.get_device_capability()
        self.assertIn(major, (9, 10, 12), f"SM90/SM100/SM120 GPU required for DeepGEMM test, got SM{major}.{minor}",)
        self.major = major
        self.use_ue8m0 = is_deep_gemm_e8m0_used()

    def test_single_linears_all_ernie_shapes(self) -> None:
        shapes = [
            ("dense_mlp_up", 14336, 4096), ("dense_mlp_down", 4096, 14336), ("d_kv_a_single", 576, 4096),
            ("d_q_a_kv_a_single", 1600, 4096), ("h_q_down_kv_single", 1536, 4096), ("h_o_proj", 4096, 8192),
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
                self.assertLess(rel_l2, _MAX_REL_L2, f"{label} M={m} rel_l2={rel_l2:.6f}")
            # Verify pre-quantized path and 3D leading dims.
            x_3d = _make_bf16_activation(14, k, seed=500 + idx).view(2, 7, k)
            y_3d = cand_lin(x_3d)
            self.assertEqual(tuple(y_3d.shape), (2, 7, n))
            x_fp8, x_scales = cand_lin.quantize_input(x_3d)
            y_3d_q = cand_lin.forward_quantized(x_fp8.view(2, 7, k), x_scales)
            self.assertTrue(torch.equal(y_3d, y_3d_q), f"{label} forward_quantized mismatch")

    def test_merged_linears_all_ernie_shapes_and_zero_copy_views(self) -> None:
        merged_specs: List[Tuple[str, int, Sequence[int]]] = [
            ("H_q_down_kv", 4096, (1024, 512)), ("H_q_down_kv_comp", 4096, (1024, 512, 1024)),
            ("H_q_up_gate", 1024, (32768, 8192)), ("D_q_a_kv_a", 4096, (1024, 576)),
            ("D_q_b_gate_wq_b", 1024, (16384, 16384, 8192)), ("MoE_fc1_shared_w1_w3", 4096, (2048, 2048, 2048)),
        ]
        for spec_idx, (label, k, out_sizes) in enumerate(merged_specs):
            slices = [_make_ernie_fp8_weight(n_i, k, seed=600 + spec_idx * 10 + i) for i, n_i in enumerate(out_sizes)]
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
                    self.assertIsNotNone(y_i._base, f"{label} slice {s_idx} is not a view")
                    self.assertEqual(
                        y_i.untyped_storage().data_ptr(), base_storage_ptr, f"{label} slice {s_idx} copied storage",
                    )
                    self.assertEqual(
                        y_i.data_ptr(), base_data_ptr + col_offset * elem_bytes,
                        f"{label} slice {s_idx} unexpected data_ptr offset",
                    )
                    col_offset += n_i
                    y_ref_i = ref_i(x)
                    cos, rel_l2, _ = _accuracy_metrics(y_i, y_ref_i)
                    self.assertGreater(cos, _MIN_COSINE_SIM, f"{label} slice {s_idx} M={m} cos={cos:.6f}",)
                    self.assertLess(rel_l2, _MAX_REL_L2, f"{label} slice {s_idx} M={m} rel_l2={rel_l2:.6f}",)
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
        u_f32 = (torch.randn((64, 16), generator=gen, device="cuda", dtype=torch.float32) * 0.1)
        v_f32 = (torch.randn((64, 16), generator=gen, device="cuda", dtype=torch.float32) * 0.1)
        mix_h = build_vha_matrix(u_f32, v_f32, dtype=torch.bfloat16)
        theta = torch.arange(0, 32, device="cuda", dtype=torch.float32) * 0.01 + 0.001
        steps = torch.arange(0, 512, device="cuda", dtype=torch.float32)
        freqs_cis = torch.polar(torch.ones((512, 32), device="cuda"), torch.outer(steps, theta))
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()
        expected_scale_dtype = torch.int32 if self.use_ue8m0 else torch.float32
        for t in _CHAIN_M_VALUES:
            attn_out = _make_bf16_activation(t * 64, 512, seed=1500 + t).view(t, 64, 512)
            pos_i32 = (torch.arange(t, device="cuda", dtype=torch.int32) * 3) % 500
            # Strided gate_raw mimicking ErnieMergedFp8Linear q_up_gate split (32768, 8192)
            q_up_gate_buf = _make_bf16_activation(t, 32768 + g * r, seed=1600 + t)
            _, gate_raw = q_up_gate_buf.split((32768, g * r), dim=-1)
            self.assertEqual(gate_raw.stride(0), 32768 + g * r)
            # BF16 reference chain
            vha_bf16 = ernie_vha_inv_rope(
                attn_out, freqs_row=freqs_cis.index_select(0, pos_i32.long()), nope_dim=448, vha_mix=mix_h,
            )
            z_ref = torch.einsum("tgk,grk->tgr", vha_bf16.view(t, g, k_grp), o_group_ref_w).reshape(t, g * r)
            gated_ref = ernie_sigmoid_gate_mul(z_ref, gate_raw)
            y_ref = o_proj_ref(gated_ref)
            # Fused FP8 chain (positional contract signature)
            vha_fp8, vha_scale = ernie_vha_inv_rope_fp8_quant(attn_out, freqs_ri, pos_i32, mix_h)
            self.assertEqual(vha_scale.dtype, expected_scale_dtype)
            vha_fp8_kw, vha_scale_kw = ernie_vha_inv_rope_fp8_quant(
                attn_out, nope_dim=448, pos_i32=pos_i32, freqs_table_ri=freqs_ri, n_groups=g, vha_mix=mix_h,
                is_identity=False,
            )
            self.assertTrue(torch.equal(vha_fp8.view(torch.uint8), vha_fp8_kw.view(torch.uint8)))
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
            z_gmr_synth = torch.empty((g, m_buf, r), dtype=torch.bfloat16, device="cuda")
            z_gmr_synth[:, :t, :].copy_(z_3d.permute(1, 0, 2))
            y_fp8_gmr, y_scale_gmr = ernie_sigmoid_gate_mul_fp8_quant(z_gmr_synth, gate_raw, z_is_gmr=True)
            self.assertTrue(
                torch.equal(y_fp8_gmr.view(torch.uint8), y_fp8.view(torch.uint8)), f"z_is_gmr FP8 mismatch at T={t}",
            )
            self.assertTrue(torch.equal(y_scale_gmr, y_scale), f"z_is_gmr scale mismatch at T={t}",)
            # On SM120, also verify end-to-end zero-copy GMR chain + CUDA Graph static buffer execution
            if o_group.is_sm120_grouped_gemm:
                static_fp8_gmk = torch.empty((g, m_buf, k_grp), dtype=torch.float8_e4m3fn, device="cuda")
                static_scale_gmk = allocate_masked_fp8_scale(
                    g, m_buf, k_grp, device=torch.device("cuda"), scale_ue8m0=True
                )
                ernie_vha_inv_rope_fp8_quant(
                    attn_out, freqs_ri, pos_i32, mix_h, group_major_m_buf=m_buf,
                    out_gmk=(static_fp8_gmk, static_scale_gmk),
                )
                z_buf_gmr = o_group.forward_quantized_sm120_gmr(static_fp8_gmk, static_scale_gmk, actual_t=t)
                y_fp8_sm120, y_scale_sm120 = ernie_sigmoid_gate_mul_fp8_quant(z_buf_gmr, gate_raw, z_is_gmr=True)
                y_sm120 = o_proj.forward_quantized(y_fp8_sm120, y_scale_sm120)
                self.assertTrue(torch.equal(y_sm120, y_cand), f"SM120 zero-copy GMR chain mismatch at T={t}",)

if __name__ == "__main__":
    unittest.main()
