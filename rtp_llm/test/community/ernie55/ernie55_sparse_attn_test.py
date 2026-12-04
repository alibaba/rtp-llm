"""GPU accuracy and CUDA-graph tests for ERNIE-5.5 sparse attention & kernels."""

from __future__ import annotations
import unittest
from typing import Optional, Tuple
from unittest.mock import patch
import torch
import torch.nn.functional as F
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.dsv4.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.ernie55.args import Ernie55Args
from rtp_llm.models_py.modules.ernie55.attention import (
    ErnieVhaPostmix, _d_attend, _rope_tail, _same_doc_mask, _sink_softmax,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn import (
    D_SM_SCALE, H_SM_SCALE, apply_indexer_half_split_rope_bf16, build_h_window_block_indices, build_vha_matrix,
    d_absorb_q, d_project_v, ernie_d_fp8_indexer, ernie_d_sparse_attn, ernie_h_sparse_attn, ernie_sigmoid_gate_mul,
    ernie_sigmoid_gate_mul_fp8_quant, ernie_vha_inv_rope, ernie_vha_inv_rope_fp8_quant, is_vha_identity,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (ernie_vha_sigmoid_gate_mul_fp8_quant,)
from rtp_llm.models_py.utils.arch import is_sm90, is_sm12x
from rtp_llm.test.community.ernie55.synth_fixtures import (
    bf16_ordered_int as _bf16_to_ordered_int, d_indexer_hadamard_fp32_ref, fwht_fp32,
)

def _max_bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert a.shape == b.shape
    return int((_bf16_to_ordered_int(a) - _bf16_to_ordered_int(b)).abs().max().item())

def _assert_within_1_bf16_ulp_gemm(
    actual: torch.Tensor, ref: torch.Tensor, fp32_accum_floor: float = 1e-5,
) -> Tuple[int, float]:
    """Verify ``<= 1`` BF16 ULP everywhere above FP32 64-term accumulation noise ``1e-5``."""
    assert actual.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    act_f32 = actual.float()
    ref_f32 = ref.float()
    abs_diff = (act_f32 - ref_f32).abs()
    _, exp = torch.frexp(ref_f32)
    one_ulp = torch.ldexp(torch.ones_like(ref_f32), exp - 8)
    bound = torch.maximum(one_ulp, torch.full_like(one_ulp, fp32_accum_floor))
    if not bool((abs_diff <= bound).all().item()):
        worst = int((abs_diff - bound).argmax().item())
        raise AssertionError(
            f"Exceeded 1 BF16 ULP bound at flat idx {worst}: "
            f"actual={act_f32.flatten()[worst].item():.8e}, "
            f"ref={ref_f32.flatten()[worst].item():.8e}, "
            f"diff={abs_diff.flatten()[worst].item():.8e}, "
            f"1ulp={one_ulp.flatten()[worst].item():.8e}"
        )
    sig_mask = ref_f32.abs() >= 2e-3
    max_ulp_sig = (_max_bf16_ulp(actual[sig_mask], ref[sig_mask]) if bool(sig_mask.any()) else 0)
    return max_ulp_sig, float(abs_diff.max().item())

def _dequant_ue8m0_2d(q_fp8: torch.Tensor, packed_scale: torch.Tensor) -> torch.Tensor:
    m_rows, k_dim = q_fp8.shape
    num_groups = k_dim // 128
    s_contig = packed_scale.contiguous()
    shifts = torch.tensor([0, 8, 16, 24], device=q_fp8.device, dtype=torch.int32)
    exp_bytes = ((s_contig.unsqueeze(-1) >> shifts) & 0xFF).reshape(m_rows, -1)[:, :num_groups]
    scales_f32 = (exp_bytes << 23).view(torch.float32)
    q_3d = q_fp8.to(torch.float32).view(m_rows, num_groups, 128)
    return (q_3d * scales_f32.unsqueeze(-1)).reshape(m_rows, k_dim)

def _h_attend_exact_ref(
    q_rot: torch.Tensor, keys: torch.Tensor, allowed: Optional[torch.Tensor], attn_sink: torch.Tensor,
    freqs_row: torch.Tensor, nope_dim: int = 448,
) -> torch.Tensor:
    """Exact FP32 H-layer dot-product attention reference (``q . k / sqrt(512)``).

    Note: ``ernie55/attention.py:_h_attend`` at wave-base has a typo
    ``einsum("thd,sk->hts")`` instead of ``einsum("thd,sd->hts")``; this
    oracle contracts ``d`` properly to verify ``flash_mla_sparse_fwd``.
    """
    logits = (torch.einsum("thd,sd->hts", q_rot.to(torch.float32), keys.to(torch.float32)) * H_SM_SCALE)
    if allowed is not None:
        logits = logits.masked_fill(~allowed.view(1, allowed.shape[0], -1), float("-inf"))
    probs = _sink_softmax(logits, attn_sink)
    out = torch.einsum("hts,sc->htc", probs, keys.to(torch.float32)).permute(1, 0, 2)
    return _rope_tail(out, nope_dim, freqs_row, inverse=True)

class _DummyDAttn:
    def __init__(self, softmax_offset: torch.Tensor, c_kv: int = 512):
        self.softmax_offset = softmax_offset
        self.c_kv = c_kv
        self.scale = D_SM_SCALE

class Ernie55SparseAttnTest(unittest.TestCase):

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA device required for SM100/SM103 sparse attention tests")
        self.device = torch.device("cuda:0")
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)

    def test_h_sparse_attn_prefill_multidoc_and_decode(self) -> None:
        args = Ernie55Args()
        freqs_table = precompute_freqs_cis(
            args.h_rope_head_dim, 1024, args.original_seq_len, args.compress_rope_theta, args.rope_factor,
            args.beta_fast, args.beta_slow, device=self.device,
        )
        attn_sink = torch.linspace(-2.5, 2.5, 64, device=self.device, dtype=torch.float32)
        # 1) Single-doc T=300 crossing 2 complete 128-blocks + 128 sliding window
        T = 300
        n_blocks = T // 128
        self.assertEqual(n_blocks, 2)
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cu_seqlens = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        freqs_row = freqs_table[pos]
        q_rot = (torch.randn(T, 64, 512, device=self.device, dtype=torch.float32) * 3.0).to(torch.bfloat16)
        kv_tok = (torch.randn(T, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        blk_rows = (torch.randn(n_blocks, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        keys = torch.cat([kv_tok, blk_rows], dim=0)
        tok_ok = (pos.view(T, 1) - pos.view(1, T) < 128) & (pos.view(1, T) <= pos.view(T, 1))
        blk_ok = torch.arange(n_blocks, device=self.device).view(1, -1) < ((pos + 1) // 128).view(-1, 1)
        allowed = torch.cat([tok_ok, blk_ok], dim=1)
        ref_out = _h_attend_exact_ref(q_rot, keys, allowed, attn_sink, freqs_row).to(torch.bfloat16)
        indices, topk_len = build_h_window_block_indices(
            pos, cu_seqlens, num_kv_tokens=T, window_size=128, block_size=128
        )
        expected_k = 256 if is_sm90(self.device) else 192
        self.assertEqual(tuple(indices.shape), (T, 1, expected_k))
        self.assertEqual(int(topk_len.sum().item()), int(allowed.sum().item()))
        for use_len in (True, False):
            mla_raw = ernie_h_sparse_attn(
                q_rot, keys.unsqueeze(1), indices, attn_sink, topk_length=topk_len if use_len else None,
            )
            mla_out = _rope_tail(mla_raw, 448, freqs_row, inverse=True)
            max_diff = float((mla_out.float() - ref_out.float()).abs().max().item())
            print(f"[H prefill T=300 topk_length={use_len}] max_diff={max_diff:.6e}")
            self.assertLessEqual(max_diff, 2e-3)
        # 2) Multi-doc cu_seqlens [0, 160, 460] (1 block + 2 blocks = 3 blocks)
        cu_multi = torch.tensor([0, 160, 460], device=self.device, dtype=torch.int32)
        T_m = 460
        pos_m = torch.cat(
            [
                torch.arange(160, device=self.device, dtype=torch.long),
                torch.arange(300, device=self.device, dtype=torch.long),
            ]
        )
        freqs_m = freqs_table[pos_m]
        q_m = (torch.randn(T_m, 64, 512, device=self.device, dtype=torch.float32) * 3.0).to(torch.bfloat16)
        kv_m = (torch.randn(T_m, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        blk_m = (torch.randn(3, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        keys_m = torch.cat([kv_m, blk_m], dim=0)
        same_doc = _same_doc_mask(cu_multi, T_m, self.device)
        tok_ok_m = (
            same_doc
            & (pos_m.view(T_m, 1) - pos_m.view(1, T_m) < 128)
            & (pos_m.view(1, T_m) <= pos_m.view(T_m, 1))
        )
        blk_ok_m = torch.zeros(T_m, 3, dtype=torch.bool, device=self.device)
        blk_ok_m[:160, 0:1] = torch.arange(1, device=self.device).view(1, -1) < ((pos_m[:160] + 1) // 128).view(-1, 1)
        blk_ok_m[160:, 1:3] = torch.arange(2, device=self.device).view(1, -1) < ((pos_m[160:] + 1) // 128).view(-1, 1)
        allowed_m = torch.cat([tok_ok_m, blk_ok_m], dim=1)
        ref_m = _h_attend_exact_ref(q_m, keys_m, allowed_m, attn_sink, freqs_m).to(torch.bfloat16)
        idx_m, len_m = build_h_window_block_indices(
            pos_m, cu_multi, num_kv_tokens=T_m, window_size=128, block_size=128
        )
        self.assertEqual(int(len_m.sum().item()), int(allowed_m.sum().item()))
        mla_m = _rope_tail(
            ernie_h_sparse_attn(q_m, keys_m, idx_m, attn_sink, topk_length=len_m), 448, freqs_m, inverse=True,
        )
        max_diff_m = float((mla_m.float() - ref_m.float()).abs().max().item())
        print(f"[H multidoc T=460] max_diff={max_diff_m:.6e}")
        self.assertLessEqual(max_diff_m, 2e-3)
        # 3) Decode T=1..8 across heterogeneous positions (including block boundaries 127, 128, 255)
        decode_positions_full = [0, 17, 127, 128, 200, 255, 256, 340]
        for bsz in (1, 2, 4, 8):
            dec_pos_list = decode_positions_full[:bsz]
            dec_pos = torch.tensor(dec_pos_list, device=self.device, dtype=torch.long)
            dec_freqs = freqs_table[dec_pos]
            q_dec = (torch.randn(bsz, 64, 512, device=self.device, dtype=torch.float32) * 3.0).to(torch.bfloat16)
            win_chunks = []
            blk_chunks = []
            kv_starts = []
            cu_kv_list = [0]
            cu_blk_list = [0]
            ref_rows = []
            for b_idx, p_val in enumerate(dec_pos_list):
                lo_p = max(0, p_val - 128 + 1)
                w_len = p_val - lo_p + 1
                n_done = (p_val + 1) // 128
                w_k = (torch.randn(w_len, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
                b_k = (torch.randn(n_done, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
                win_chunks.append(w_k)
                blk_chunks.append(b_k)
                kv_starts.append(lo_p)
                cu_kv_list.append(cu_kv_list[-1] + w_len)
                cu_blk_list.append(cu_blk_list[-1] + n_done)
                compact_keys = torch.cat([w_k, b_k], dim=0) if n_done > 0 else w_k
                ref_rows.append(
                    _h_attend_exact_ref(
                        q_dec[b_idx : b_idx + 1], compact_keys, None, attn_sink, dec_freqs[b_idx : b_idx + 1],
                    ).to(torch.bfloat16)
                )
            ref_dec = torch.cat(ref_rows, dim=0)
            all_win_kv = torch.cat(win_chunks, dim=0)
            all_blk_kv = (torch.cat(blk_chunks, dim=0) if cu_blk_list[-1] > 0 else all_win_kv[:0])
            kv_table_dec = torch.cat([all_win_kv, all_blk_kv], dim=0)
            cu_q_dec = torch.arange(bsz + 1, device=self.device, dtype=torch.int32)
            cu_kv_dec = torch.tensor(cu_kv_list, device=self.device, dtype=torch.int32)
            cu_blk_dec = torch.tensor(cu_blk_list, device=self.device, dtype=torch.int32)
            kv_start_t = torch.tensor(kv_starts, device=self.device, dtype=torch.int32)
            idx_dec, len_dec = build_h_window_block_indices(
                dec_pos, cu_q_dec, num_kv_tokens=int(all_win_kv.shape[0]), max_blocks_per_doc=max(1, cu_blk_list[-1]),
                window_size=128, block_size=128, cu_seqlens_kv=cu_kv_dec, kv_start_pos=kv_start_t,
                cu_blocks=cu_blk_dec,
            )
            mla_dec = _rope_tail(
                ernie_h_sparse_attn(q_dec, kv_table_dec, idx_dec, attn_sink, topk_length=len_dec), 448, dec_freqs,
                inverse=True,
            )
            diff_dec = float((mla_dec.float() - ref_dec.float()).abs().max().item())
            print(f"[H decode B={bsz}] max_diff={diff_dec:.6e}")
            self.assertLessEqual(diff_dec, 2e-3)

    def test_d_sparse_attn_and_mla_projections(self) -> None:
        softmax_offset = torch.linspace(-2.0, 2.0, 64, device=self.device, dtype=torch.float32)
        dummy_d = _DummyDAttn(softmax_offset=softmax_offset)
        # Verify d_absorb_q and d_project_v (<= 1 BF16 ULP vs FP32 einsum, exact vs BF16 bmm)
        T_proj = 129
        q_nope = (torch.randn(T_proj, 64, 192, device=self.device, dtype=torch.bfloat16) * 0.2)
        q_pe = (torch.randn(T_proj, 64, 64, device=self.device, dtype=torch.bfloat16) * 0.2)
        w_uk = torch.randn(64, 512, 192, device=self.device, dtype=torch.bfloat16) * 0.1
        w_uv = (torch.randn(64, 256, 512, device=self.device, dtype=torch.bfloat16) * 0.04)
        q_abs = d_absorb_q(q_nope, w_uk, q_pe)
        q_abs_bmm_ref = torch.cat(
            [torch.bmm(q_nope.transpose(0, 1), w_uk.transpose(1, 2)).transpose(0, 1), q_pe,], dim=-1,
        )
        q_abs_fp32_ref = torch.cat(
            [torch.einsum("thd,hcd->thc", q_nope.float(), w_uk.float()).to( torch.bfloat16 ), q_pe,], dim=-1,
        )
        self.assertTrue(torch.equal(q_abs, q_abs_bmm_ref))
        self.assertLessEqual(float((q_abs.float() - q_abs_fp32_ref.float()).abs().max().item()), 5e-3)
        lat_sample = (torch.randn(T_proj, 64, 512, device=self.device, dtype=torch.bfloat16) * 0.2)
        v_proj = d_project_v(lat_sample, w_uv)
        v_proj_bmm_ref = torch.bmm(lat_sample.transpose(0, 1), w_uv.transpose(1, 2)).transpose(0, 1)
        v_proj_fp32_ref = (
            torch.einsum("htc,hdc->htd", lat_sample.permute(1, 0, 2).float(), w_uv.float(),)
            .permute(1, 0, 2)
            .to(torch.bfloat16)
        )
        self.assertTrue(torch.equal(v_proj, v_proj_bmm_ref))
        self.assertLessEqual(float((v_proj.float() - v_proj_fp32_ref.float()).abs().max().item()), 5e-3)
        # Verify ernie_d_sparse_attn at T=300 (-1 padded) and T=2400 (>2176)
        for T in (300, 2400):
            q_d = (torch.randn(T, 64, 576, device=self.device, dtype=torch.float32) * 2.5).to(torch.bfloat16)
            latent_kv = (torch.randn(T, 576, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
            indices = torch.full((T, 1, 2176), -1, dtype=torch.int32, device=self.device)
            topk_len = torch.empty((T,), dtype=torch.int32, device=self.device)
            allowed = torch.zeros((T, T), dtype=torch.bool, device=self.device)
            gen = torch.Generator(device=self.device)
            gen.manual_seed(1000 + T)
            for p in range(T):
                rem_len = max(0, p - 128 + 1)
                win_lo = max(0, p - 128 + 1)
                win_idx = torch.arange(win_lo, p + 1, device=self.device, dtype=torch.int32)
                if rem_len <= 2048:
                    rem_idx = torch.arange(0, rem_len, device=self.device, dtype=torch.int32)
                else:
                    perm = torch.randperm(rem_len, generator=gen, device=self.device)[:2048]
                    rem_idx = perm.to(torch.int32)
                comb = torch.cat([rem_idx, win_idx], dim=0)
                cnt = int(comb.numel())
                indices[p, 0, :cnt] = comb
                topk_len[p] = cnt
                allowed[p, comb.long()] = True
            # _d_attend returns [H, T, C] fp32
            ref_d = (_d_attend(dummy_d, q_d.float(), latent_kv, allowed) .permute(1, 0, 2) .to(torch.bfloat16))
            for use_len in (True, False):
                out_d = ernie_d_sparse_attn(
                    q_d, latent_kv.unsqueeze(1), indices, softmax_offset, topk_length=topk_len if use_len else None,
                )
                max_diff = float((out_d.float() - ref_d.float()).abs().max().item())
                print(f"[D sparse attn T={T} topk_length={use_len}] max_diff={max_diff:.6e}")
                self.assertLessEqual(max_diff, 2e-3)

    def test_vha_inv_rope_and_sigmoid_gate_ulp_and_cudagraph(self) -> None:
        args = Ernie55Args()
        freqs_table = precompute_freqs_cis(
            args.h_rope_head_dim, 1024, args.original_seq_len, args.compress_rope_theta, args.rope_factor,
            args.beta_fast, args.beta_slow, device=self.device,
        )
        # 1) H-layer VHA + inv-RoPE (D=512, freqs_row present)
        u_h = torch.randn(64, 16, device=self.device, dtype=torch.float32) * 0.15
        v_h = torch.randn(64, 16, device=self.device, dtype=torch.float32) * 0.15
        vha_eager_h = ErnieVhaPostmix(u_h, v_h)
        mix_h = build_vha_matrix(u_h, v_h)
        self.assertFalse(is_vha_identity(v_h))
        self.assertTrue(is_vha_identity(torch.zeros_like(v_h)))
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for T in (1, 7, 300):
                o_h = torch.randn(T, 64, 512, device=self.device, dtype=torch.bfloat16)
                pos = torch.arange(T, device=self.device, dtype=torch.long)
                freqs_row = freqs_table[pos]
                # Stage A: inverse RoPE alone (is_identity=True) <= 1 BF16 ULP
                eager_inv = _rope_tail(o_h, 448, freqs_row, inverse=True)
                out_id = ernie_vha_inv_rope(o_h, freqs_row=freqs_row, nope_dim=448, is_identity=True)
                ulp_inv_rope, _ = _assert_within_1_bf16_ulp_gemm(out_id, eager_inv)
                self.assertLessEqual(ulp_inv_rope, 1)
                # Stage B: VHA alone on D=512 <= 1 BF16 ULP
                out_vha_only = ernie_vha_inv_rope(eager_inv, u_h, v_h, freqs_row=None, nope_dim=448)
                ref_h_exact = torch.einsum("kh,thd->tkd", mix_h.float(), eager_inv.float()).to(torch.bfloat16)
                ulp_vha_512, _ = _assert_within_1_bf16_ulp_gemm(out_vha_only, ref_h_exact)
                self.assertLessEqual(ulp_vha_512, 1)
                # Stage A+B fused: exact <= 1 BF16 ULP vs single-rounding FP32 VHA+InvRoPE,
                # and bounded 2-stage BF16 diff vs eager
                out_uv = ernie_vha_inv_rope(o_h, u_h, v_h, freqs_row=freqs_row, nope_dim=448)
                out_mix = ernie_vha_inv_rope(o_h, freqs_row=freqs_row, nope_dim=448, vha_mix=mix_h)
                self.assertTrue(torch.equal(out_uv, out_mix))
                ref_fused_exact = _rope_tail(
                    torch.einsum("kh,thd->tkd", mix_h.float(), o_h.float()), 448, freqs_row, inverse=True,
                ).to(torch.bfloat16)
                ulp_fused, max_abs = _assert_within_1_bf16_ulp_gemm(out_mix, ref_fused_exact)
                ref_h_module = vha_eager_h(eager_inv)
                mod_diff = float((out_mix.float() - ref_h_module.float()).abs().max().item())
                print(
                    f"[VHA+InvRoPE H D=512 T={T}] ulp_inv={ulp_inv_rope}, "
                    f"ulp_vha={ulp_vha_512}, ulp_fused={ulp_fused}, "
                    f"max_abs_vs_fp32={max_abs:.6e}, max_abs_2stage_vs_eager={mod_diff:.6e}"
                )
                self.assertLessEqual(ulp_fused, 1)
                self.assertLess(mod_diff, 5e-2)
            # 2) D-layer VHA without RoPE (D=256, freqs_row=None)
            u_d = torch.randn(64, 16, device=self.device, dtype=torch.float32) * 0.15
            v_d = torch.randn(64, 16, device=self.device, dtype=torch.float32) * 0.15
            vha_eager_d = ErnieVhaPostmix(u_d, v_d)
            mix_d = build_vha_matrix(u_d, v_d)
            for T in (1, 8, 300):
                o_d = torch.randn(T, 64, 256, device=self.device, dtype=torch.bfloat16)
                ref_d_exact = torch.einsum("kh,thd->tkd", mix_d.float(), o_d.float()).to(torch.bfloat16)
                ref_d_module = vha_eager_d(o_d)
                out_d_uv = ernie_vha_inv_rope(o_d, u_d, v_d, freqs_row=None)
                out_d_mix = ernie_vha_inv_rope(o_d, freqs_row=None, vha_mix=mix_d)
                self.assertTrue(torch.equal(out_d_uv, out_d_mix))
                ulp_d_sig, max_d_abs = _assert_within_1_bf16_ulp_gemm(out_d_mix, ref_d_exact)
                mod_d_diff = float((out_d_mix.float() - ref_d_module.float()).abs().max().item())
                print(
                    f"[VHA D=256 T={T}] ulp_above_2e-3={ulp_d_sig}, "
                    f"max_abs_vs_fp32={max_d_abs:.6e}, max_abs_vs_eager={mod_d_diff:.6e}"
                )
                self.assertLessEqual(ulp_d_sig, 1)
                self.assertLessEqual(mod_d_diff, 2e-2)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        # 3) Sigmoid gate multiply (H K=8192, D K=16384)
        for K in (8192, 16384):
            for T in (1, 6, 300):
                z = torch.randn(T, K, device=self.device, dtype=torch.bfloat16)
                gate = torch.randn(T, K, device=self.device, dtype=torch.bfloat16) * 2.0
                ref_gate = z * torch.sigmoid(gate.to(torch.float32)).to(torch.bfloat16)
                out_gate = ernie_sigmoid_gate_mul(z, gate)
                ulp_gate = _max_bf16_ulp(out_gate, ref_gate)
                print(f"[SigmoidGate K={K} T={T}] ulp={ulp_gate}")
                self.assertLessEqual(ulp_gate, 1)
        # 4) FP8 1x128 UE8M0 & SM90 FP32 & SM120 GMK quantize variants
        T_q = 37  # non-multiple of 4 to exercise TMA M-alignment padding
        o_hq = torch.randn(T_q, 64, 512, device=self.device, dtype=torch.bfloat16)
        freqs_hq = freqs_table[:T_q]
        ref_hq_bf16 = ernie_vha_inv_rope(o_hq, u_h, v_h, freqs_row=freqs_hq)
        fp8_g8, scale_g8 = ernie_vha_inv_rope_fp8_quant(
            o_hq, u_h, v_h, freqs_row=freqs_hq, n_groups=8, scale_ue8m0=True
        )
        self.assertEqual(tuple(fp8_g8.shape), (T_q, 8, 4096))
        self.assertEqual(tuple(scale_g8.shape), (T_q, 8, 8))
        self.assertEqual(scale_g8.stride(0), 1)
        self.assertEqual(scale_g8.stride(2), 40)  # ceil_align(37, 4)
        for g in range(8):
            dq_g = _dequant_ue8m0_2d(fp8_g8[:, g, :], scale_g8[:, g, :])
            ref_g = ref_hq_bf16.view(T_q, 8, 4096)[:, g, :].float()
            cos_g = float(F.cosine_similarity(dq_g.flatten(), ref_g.flatten(), dim=0).item())
            self.assertGreater(cos_g, 0.999)
        # SM90 non-UE8M0 FP32 TMA scale layout
        fp8_sm90, scale_sm90 = ernie_vha_inv_rope_fp8_quant(
            o_hq, u_h, v_h, freqs_row=freqs_hq, n_groups=8, scale_ue8m0=False
        )
        self.assertEqual(tuple(fp8_sm90.shape), (T_q, 8, 4096))
        self.assertEqual(scale_sm90.dtype, torch.float32)
        self.assertEqual(tuple(scale_sm90.shape), (T_q, 8, 32))
        self.assertEqual(scale_sm90.stride(0), 1)
        self.assertEqual(scale_sm90.stride(2), 40)
        # SM120 zero-copy group_major_m_buf + z_is_gmr=True layout
        fp8_gmk, scale_gmk = ernie_vha_inv_rope_fp8_quant(
            o_hq, u_h, v_h, freqs_row=freqs_hq, n_groups=8, scale_ue8m0=True, group_major_m_buf=64,
        )
        self.assertEqual(tuple(fp8_gmk.shape), (8, 64, 4096))
        self.assertEqual(tuple(scale_gmk.shape), (8, 64, 8))
        self.assertEqual(scale_gmk.dtype, torch.int32)
        o_dq = torch.randn(T_q, 64, 256, device=self.device, dtype=torch.bfloat16)
        ref_dq_bf16 = ernie_vha_inv_rope(o_dq, u_d, v_d, freqs_row=None).reshape(T_q, 16384)
        fp8_d1, scale_d1 = ernie_vha_inv_rope_fp8_quant(o_dq, u_d, v_d, freqs_row=None, n_groups=1, scale_ue8m0=True)
        self.assertEqual(tuple(fp8_d1.shape), (T_q, 16384))
        self.assertEqual(tuple(scale_d1.shape), (T_q, 32))
        dq_d1 = _dequant_ue8m0_2d(fp8_d1, scale_d1)
        self.assertGreater(
            float(F.cosine_similarity( dq_d1.flatten(), ref_dq_bf16.float().flatten(), dim=0 ).item()), 0.999,
        )
        z_q = torch.randn(T_q, 16384, device=self.device, dtype=torch.bfloat16)
        g_q = torch.randn(T_q, 16384, device=self.device, dtype=torch.bfloat16)
        y_fp8, y_scale = ernie_sigmoid_gate_mul_fp8_quant(z_q, g_q, scale_ue8m0=True)
        ref_yq, ref_ys = sgl_per_token_group_quant_fp8(
            ernie_sigmoid_gate_mul(z_q, g_q), group_size=128, eps=1e-4, column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True,
        )
        self.assertEqual(y_scale.shape, ref_ys.shape)
        self.assertEqual(y_scale.stride(), ref_ys.stride())
        self.assertTrue(torch.equal(y_scale, ref_ys))
        self.assertTrue(torch.equal(y_fp8.view(torch.uint8), ref_yq.view(torch.uint8)))
        # Verify z_is_gmr=True matches permute(1, 0, 2)[:T_q] exactly
        z_gmr = torch.randn(8, 64, 1024, device=self.device, dtype=torch.bfloat16)
        g_h = torch.randn(T_q, 8192, device=self.device, dtype=torch.bfloat16)
        y_gmr_q, y_gmr_s = ernie_sigmoid_gate_mul_fp8_quant(z_gmr, g_h, scale_ue8m0=True, z_is_gmr=True)
        y_tgr_q, y_tgr_s = ernie_sigmoid_gate_mul_fp8_quant(
            z_gmr.permute(1, 0, 2)[:T_q].contiguous(), g_h, scale_ue8m0=True, z_is_gmr=False,
        )
        self.assertTrue(torch.equal(y_gmr_s, y_tgr_s))
        self.assertTrue(torch.equal(y_gmr_q.view(torch.uint8), y_tgr_q.view(torch.uint8)))
        # 5) CUDA-graph capture & replay verification
        B_cg = 4
        o_static = torch.randn(B_cg, 64, 512, device=self.device, dtype=torch.bfloat16)
        f_static = freqs_table[:B_cg].contiguous()
        z_static = torch.randn(B_cg, 8192, device=self.device, dtype=torch.bfloat16)
        g_static = torch.randn(B_cg, 8192, device=self.device, dtype=torch.bfloat16)
        out_vha_cg = torch.empty_like(o_static)
        out_gate_cg = torch.empty_like(z_static)
        ernie_vha_inv_rope(o_static, freqs_row=f_static, vha_mix=mix_h, out=out_vha_cg)
        ernie_sigmoid_gate_mul(z_static, g_static, out=out_gate_cg)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ernie_vha_inv_rope(o_static, freqs_row=f_static, vha_mix=mix_h, out=out_vha_cg)
            ernie_sigmoid_gate_mul(z_static, g_static, out=out_gate_cg)
        o_new = torch.randn_like(o_static)
        z_new = torch.randn_like(z_static)
        g_new = torch.randn_like(g_static)
        o_static.copy_(o_new)
        z_static.copy_(z_new)
        g_static.copy_(g_new)
        graph.replay()
        torch.cuda.synchronize()
        expected_vha = ernie_vha_inv_rope(o_new, freqs_row=f_static, vha_mix=mix_h)
        expected_gate = ernie_sigmoid_gate_mul(z_new, g_new)
        self.assertTrue(torch.equal(out_vha_cg, expected_vha))
        self.assertTrue(torch.equal(out_gate_cg, expected_gate))

    def test_d_fp8_indexer_recall_and_downstream_attn(self) -> None:
        from fast_hadamard_transform import hadamard_transform
        if not is_sm12x(self.device):
            from deep_gemm import fp8_mqa_logits
            self.assertIsNotNone(fp8_mqa_logits)
        # Verify Hadamard orthogonality in FP32 and parity with fast_hadamard_transform
        x_test = torch.randn(16, 128, device=self.device, dtype=torch.bfloat16)
        y_test = torch.randn(16, 128, device=self.device, dtype=torch.bfloat16)
        hx = fwht_fp32(x_test)
        hy = fwht_fp32(y_test)
        dot_orig = (x_test.float() * y_test.float()).sum(dim=-1)
        dot_had = (hx * hy).sum(dim=-1)
        self.assertLessEqual(float((dot_orig - dot_had).abs().max().item()), 1e-4)
        fht_bf16 = hadamard_transform(x_test, scale=128**-0.5)
        self.assertLessEqual(float( (hx.to(torch.bfloat16).float() - fht_bf16.float()).abs().max().item() ), 2e-2,)
        args = Ernie55Args()
        idx_freqs_table = precompute_freqs_cis(
            args.index_head_dim // 2, 4096, 0, args.rope_theta, 1.0, 1, 32, device=self.device,
        )
        T = 2500  # p in 2176..2499 have 2049..2372 > 2048 remote keys
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cu_seqlens = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        idx_freqs = idx_freqs_table[pos]
        q_idx = torch.randn(T, 64, 128, device=self.device, dtype=torch.bfloat16)
        k_idx = F.layer_norm(torch.randn(T, 128, device=self.device, dtype=torch.float32), (128,)).to(torch.bfloat16)
        head_weights = (
            F.softplus(torch.randn(T, 64, device=self.device, dtype=torch.float32))
            * (64**-0.5)
            * (128**-0.5)
        )
        idx_fp8, len_fp8 = ernie_d_fp8_indexer(
            q_idx, k_idx, head_weights, pos, cu_seqlens, q_freqs_cis=idx_freqs, k_freqs_cis=idx_freqs,
            window_size=128, topk=2048,
        )
        idx_ref, len_ref = d_indexer_hadamard_fp32_ref(
            q_idx, k_idx, head_weights, pos, cu_seqlens, q_freqs_cis=idx_freqs, k_freqs_cis=idx_freqs,
            window_size=128, topk=2048,
        )
        self.assertEqual(tuple(idx_fp8.shape), (T, 1, 2176))
        self.assertTrue(torch.equal(len_fp8, len_ref))
        # Check exact set equality for p < 2176 (where remote_len <= 2048)
        for p_small in (0, 63, 127, 128, 1000, 2175):
            cnt = int(len_fp8[p_small].item())
            set_fp8 = set(idx_fp8[p_small, 0, :cnt].tolist())
            set_ref = set(idx_ref[p_small, 0, :cnt].tolist())
            self.assertEqual(set_fp8, set_ref)
        # Check top-2048 remote recall for all queries with > 2048 remote keys (p in 2176..2499)
        recalls = []
        idx_fp8_cpu = idx_fp8[:, 0, :2048].cpu()
        idx_ref_cpu = idx_ref[:, 0, :2048].cpu()
        for p_long in range(2176, T):
            s_fp8 = set(idx_fp8_cpu[p_long].tolist())
            s_ref = set(idx_ref_cpu[p_long].tolist())
            self.assertNotIn(-1, s_fp8)
            self.assertEqual(len(s_fp8), 2048)
            recalls.append(len(s_fp8 & s_ref) / 2048.0)
        mean_recall = float(sum(recalls) / len(recalls))
        min_recall = float(min(recalls))
        print(
            f"[D FP8 Indexer T=2500] remote>2048 rows={len(recalls)}, "
            f"mean_recall={mean_recall * 100:.2f}%, min_recall={min_recall * 100:.2f}%"
        )
        self.assertGreater(mean_recall, 0.98)
        self.assertGreater(min_recall, 0.98)
        # Downstream D sparse attention cosine similarity:
        # In DSA, main attention Q/K logits correlate with the rotated indexer Q/K
        # so rank-2048 boundary swaps occur in the low-mass softmax tail.
        q_idx_rot = apply_indexer_half_split_rope_bf16(q_idx, idx_freqs)
        k_idx_rot = apply_indexer_half_split_rope_bf16(k_idx, idx_freqs)
        q_abs = torch.randn(T, 64, 576, device=self.device, dtype=torch.bfloat16) * 0.25
        latent_kv = torch.randn(T, 576, device=self.device, dtype=torch.bfloat16) * 0.25
        q_abs[:, :, :128] = q_idx_rot * 1.5
        latent_kv[:, :128] = k_idx_rot * 1.5
        softmax_offset = torch.linspace(-1.5, 1.5, 64, device=self.device, dtype=torch.float32)
        out_attn_fp8 = ernie_d_sparse_attn(q_abs, latent_kv, idx_fp8, softmax_offset, topk_length=len_fp8)
        out_attn_ref = ernie_d_sparse_attn(q_abs, latent_kv, idx_ref, softmax_offset, topk_length=len_ref)
        cos_sim = float(
            F.cosine_similarity(
                out_attn_fp8[2176:].float().flatten(), out_attn_ref[2176:].float().flatten(), dim=0,
            ).item()
        )
        cos_sim_all = float(
            F.cosine_similarity(out_attn_fp8.float().flatten(), out_attn_ref.float().flatten(), dim=0,).item()
        )
        print(
            f"[D Downstream Sparse Attn T=2500] cos_sim_remote_gt_2048={cos_sim:.6f}, "
            f"cos_sim_all={cos_sim_all:.6f}"
        )
        self.assertGreater(cos_sim, 0.999)
        self.assertGreater(cos_sim_all, 0.999)

    @torch.inference_mode()
    def test_fp8_kv_prefill_upconvert_and_decode_chunk(self) -> None:
        """Verify FP8-KV prefill gathers+upconverts to BF16 and >4K 3D decode chunks cleanly."""
        from unittest import mock as _mock
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_fp8_sparse_decode as dfsd
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia
        g = torch.Generator(device=self.device).manual_seed(7777)
        idx_eb, idx_tpb, idx_entry_bytes = 256, 256, 132
        idx_blk_stride = idx_eb * idx_entry_bytes
        seq_len = 640
        num_blks = 6
        pool_u8 = torch.zeros((num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device)
        idx_pool_fp8 = pool_u8.view(torch.float8_e4m3fn)
        idx_pool_f32 = pool_u8.view(torch.float32)
        idx_bt = torch.tensor([[1, 2, 3, 0]], dtype=torch.int32, device=self.device)
        q_fill = torch.randn((seq_len, 64, 128), dtype=torch.bfloat16, device=self.device, generator=g)
        k_fill = torch.randn((seq_len, 128), dtype=torch.bfloat16, device=self.device, generator=g)
        w_fill = torch.rand((seq_len, 64), dtype=torch.float32, device=self.device, generator=g)
        pos_fill = torch.arange(seq_len, dtype=torch.int32, device=self.device)
        doc_fill = torch.zeros((seq_len,), dtype=torch.int32, device=self.device)
        had_mat = dia.build_hadamard_128_bf16(self.device)
        ln_w_idx = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b_idx = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri_idx = torch.zeros((seq_len, 32, 2), dtype=torch.float32, device=self.device)
        freqs_ri_idx[..., 0] = 1.0
        q_fp8_fill, w_fold_fill = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_fill, torch.cat([k_fill, w_fill.to(torch.bfloat16)], dim=-1), ln_w_idx, ln_b_idx, pos_fill, doc_fill,
            freqs_ri_idx, had_mat, idx_pool_fp8, idx_pool_f32, idx_bt, idx_blk_stride, idx_entry_bytes, idx_tpb,
            idx_eb, w_total_scale=1.0, num_idx_heads=64,
        )
        # Build packed 656B FP8 D-KV pool matching [num_blks, 256, 656]
        raw_latent = torch.randn((seq_len, 576), dtype=torch.bfloat16, device=self.device, generator=g)
        packed = dfsd.pack_d_kv_fp8(raw_latent)
        expected_bf16 = dfsd.unpack_d_kv_fp8(packed)
        d_blk_stride = idx_eb * 656
        d_pool_u8 = torch.zeros((num_blks, d_blk_stride), dtype=torch.uint8, device=self.device)
        for p in range(seq_len):
            blk = int(idx_bt[0, p // idx_eb].item())
            off = (p % idx_eb) * 656
            d_pool_u8[blk, off : off + 656].copy_(packed[p])
        cu_kv = torch.tensor([0, seq_len], dtype=torch.int32, device=self.device)
        rem_lens = torch.clamp(pos_fill - 127, min=0)
        ks = torch.zeros((seq_len,), dtype=torch.int32, device=self.device)
        ke = rem_lens
        # 1a. Prefill fast CUDA path (d_ratio_one=True, d_bt.stride(1)==1)
        d_kv_cuda, idx_cuda, tlen_cuda = dia.ernie_d_paged_fp8_indexer(
            q_fp8_fill, w_fold_fill, pos_fill, doc_fill,
            torch.tensor([seq_len], dtype=torch.int32, device=self.device), rem_lens,
            idx_pool_fp8, idx_pool_f32, idx_bt, idx_blk_stride, idx_entry_bytes, idx_tpb, idx_eb,
            d_pool_u8, idx_bt, d_blk_stride, num_blks, idx_tpb, idx_eb, is_prefill=True, window_size=128, topk=256,
            total_d_kv=seq_len, max_seqlen_k=seq_len, cu_kv_i32=cu_kv, ks_i32=ks, ke_i32=ke,
        )
        self.assertEqual(d_kv_cuda.dtype, torch.bfloat16)
        self.assertEqual(tuple(d_kv_cuda.shape), (seq_len, 1, 576))
        self.assertLess(float((d_kv_cuda[:, 0, :] - expected_bf16).abs().max().item()), 1e-6)
        # Prefill upconvert emits flat 0..seq_len-1 token indices (TRANSLATE_TO_PHYS=False)
        last_valid = int(tlen_cuda[-1].item())
        self.assertEqual(last_valid, 256 + 128)
        self.assertEqual(idx_cuda[-1, 0, 256:last_valid].tolist(), list(range(seq_len - 128, seq_len)))
        # 1b. Prefill Triton fallback (d_bt.stride(1)==2 != 1 forces non-CUDA upconvert path)
        d_bt_strided = idx_bt.repeat_interleave(2, dim=1)[:, ::2]
        self.assertEqual(d_bt_strided.stride(1), 2)
        d_kv_tri, idx_tri, tlen_tri = dia.ernie_d_paged_fp8_indexer(
            q_fp8_fill, w_fold_fill, pos_fill, doc_fill,
            torch.tensor([seq_len], dtype=torch.int32, device=self.device), rem_lens,
            idx_pool_fp8, idx_pool_f32, idx_bt, idx_blk_stride, idx_entry_bytes, idx_tpb, idx_eb,
            d_pool_u8, d_bt_strided, d_blk_stride, num_blks, idx_tpb, idx_eb,
            is_prefill=True, window_size=128, topk=256,
            total_d_kv=seq_len, max_seqlen_k=seq_len, cu_kv_i32=cu_kv, ks_i32=ks, ke_i32=ke,
        )
        self.assertTrue(torch.equal(d_kv_tri, d_kv_cuda))
        self.assertTrue(torch.equal(tlen_tri, tlen_cuda))
        self.assertTrue(torch.equal(idx_tri, idx_cuda))
        # 2. Defensive >4096 3D chunking in ernie_d_fp8_sparse_decode
        seen_b: list[int] = []

        def _fake_with_kvcache(**kw):
            qb = kw["q"]
            seen_b.append(int(qb.shape[0]))
            return torch.ones((qb.shape[0], qb.shape[1], qb.shape[2], 512), dtype=qb.dtype, device=qb.device), None
        big_q = torch.zeros((4200, 64, 576), dtype=torch.bfloat16, device=self.device)
        big_kv = torch.zeros((4, 64, 656), dtype=torch.uint8, device=self.device)
        big_idx = torch.zeros((4200, 1, 64), dtype=torch.int32, device=self.device)
        big_tlen = torch.full((4200,), 64, dtype=torch.int32, device=self.device)
        with _mock.patch.object(dfsd, "_FLASH_MLA_FP8_AVAILABLE", True), _mock.patch.object(
            dfsd, "flash_mla_with_kvcache", side_effect=_fake_with_kvcache, create=True
        ), _mock.patch.object(
            dfsd, "get_mla_metadata", return_value=(object(), None), create=True
        ), _mock.patch.object(dfsd, "is_sm12x", return_value=False):
            chunk_out = dfsd.ernie_d_fp8_sparse_decode(big_q, big_kv, big_idx, 64, topk_length=big_tlen)
        self.assertEqual(seen_b, [4096, 104])
        self.assertEqual(tuple(chunk_out.shape), (4200, 64, 512))

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)

_ROPE_TABLE_ROWS = 8192

def _ref_vha_inv_rope_fp8_quant(
    o: torch.Tensor, mix: torch.Tensor | None, freqs_ri: torch.Tensor | None, pos_i32: torch.Tensor | None, *,
    nope_dim: int, n_groups: int, is_identity: bool, scale_ue8m0: bool, eps: float = 1e-4, group_major_m_buf: int = 0,
):
    """Exact PyTorch FP32 reference matching VHA + inv-RoPE + FP8 quant arithmetic."""
    num_tokens, num_heads, head_dim = o.shape
    heads_per_group = num_heads // n_groups
    d_per_group = heads_per_group * head_dim
    num_chunks = head_dim // 128
    if num_tokens == 0:
        m_out = group_major_m_buf if group_major_m_buf > 0 else 0
        if scale_ue8m0:
            s_shape = (
                (n_groups, m_out, d_per_group // 512)
                if group_major_m_buf > 0
                else ((0, d_per_group // 512) if n_groups == 1 else (0, n_groups, d_per_group // 512))
            )
            s_dtype = torch.int32
        else:
            s_shape = (0, d_per_group // 128) if n_groups == 1 else (0, n_groups, d_per_group // 128)
            s_dtype = torch.float32
        fp8_shape = (
            (n_groups, m_out, d_per_group)
            if group_major_m_buf > 0
            else ((0, d_per_group) if n_groups == 1 else (0, n_groups, d_per_group))
        )
        return (
            torch.empty(fp8_shape, dtype=torch.float8_e4m3fn, device=o.device),
            torch.empty(s_shape, dtype=s_dtype, device=o.device),
        )
    if is_identity:
        y = o.float()
    else:
        assert mix is not None
        y = torch.einsum("kh,thd->tkd", mix.to(torch.bfloat16).float(), o.float())
    if freqs_ri is not None:
        if pos_i32 is not None:
            rope_max_len = freqs_ri.shape[0]
            freq_t = pos_i32.long().clamp(0, rope_max_len - 1)
            fr = freqs_ri.index_select(0, freq_t)
        else:
            q_len = num_tokens // freqs_ri.shape[0]
            fr = freqs_ri.repeat_interleave(q_len, dim=0)
        tail = y[:, :, nope_dim:].reshape(num_tokens, num_heads, -1, 2)
        cos_v = fr[:, None, :, 0]
        sin_v = fr[:, None, :, 1]
        even = tail[..., 0]
        odd = tail[..., 1]
        new_even = even * cos_v + odd * sin_v
        new_odd = odd * cos_v - even * sin_v
        y = torch.cat(
            [y[:, :, :nope_dim], torch.stack([new_even, new_odd], dim=-1).reshape(num_tokens, num_heads, -1),],
            dim=-1,
        )
    y_f32 = y.to(torch.bfloat16).float()
    y_chunks = y_f32.reshape(num_tokens, num_heads, num_chunks, 128)
    absmax = y_chunks.abs().amax(dim=-1).clamp(min=eps)
    scale_raw = absmax * (1.0 / _FP8_MAX)
    if scale_ue8m0:
        bits = scale_raw.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        exp = exp.clamp(1, 254)
        scales = (exp << 23).view(torch.float32)
        q = (y_chunks / scales.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        tma_t = group_major_m_buf if group_major_m_buf > 0 else ((num_tokens + 3) // 4) * 4
        packed_k = d_per_group // 512
        exp_g = exp.reshape(num_tokens, n_groups, packed_k, 4)
        shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=o.device)
        packed = (exp_g << shifts).sum(dim=-1).to(torch.int32)
        scale_storage = torch.zeros((n_groups, packed_k, tma_t), dtype=torch.int32, device=o.device)
        scale_storage[:, :, :num_tokens] = packed.permute(1, 2, 0)
        fp8_out = q.reshape(num_tokens, n_groups, d_per_group)
        if group_major_m_buf > 0:
            fp8_gmk = torch.empty((n_groups, tma_t, d_per_group), dtype=torch.float8_e4m3fn, device=o.device)
            fp8_gmk[:, :num_tokens, :] = fp8_out.permute(1, 0, 2)
            return fp8_gmk, scale_storage.transpose(1, 2)
        scale_view = scale_storage.transpose(1, 2)[:, :num_tokens, :]
        if n_groups == 1:
            return fp8_out.squeeze(1), scale_view.squeeze(0)
        return fp8_out, scale_view.transpose(0, 1)
    else:
        q = (y_chunks / scale_raw.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        tma_t = ((num_tokens + 3) // 4) * 4
        num_sf_k = d_per_group // 128
        scale_storage = torch.zeros((n_groups, num_sf_k, tma_t), dtype=torch.float32, device=o.device)
        scale_storage[:, :, :num_tokens] = scale_raw.reshape(num_tokens, n_groups, num_sf_k).permute(1, 2, 0)
        fp8_out = q.reshape(num_tokens, n_groups, d_per_group)
        scale_out = scale_storage.permute(2, 0, 1)[:num_tokens, :, :]
        if n_groups == 1:
            return fp8_out.squeeze(1), scale_out.squeeze(1)
        return fp8_out, scale_out

def _dequant_fp8_vha(fp8: torch.Tensor, scale: torch.Tensor, head_dim: int, n_groups: int) -> torch.Tensor:
    t = fp8.shape[0]
    fp8_2d = fp8.reshape(t, n_groups, -1)
    if scale.dtype == torch.int32:
        s_3d = scale.reshape(t, n_groups, -1)
        shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=fp8.device)
        exp = (s_3d.unsqueeze(-1) >> shifts) & 0xFF
        sf = (exp << 23).view(torch.float32).reshape(t, n_groups, -1)
    else:
        sf = scale.reshape(t, n_groups, -1)
    return (fp8_2d.float().reshape(t, n_groups, -1, 128) * sf.unsqueeze(-1)).reshape(t, -1)

@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestErnie55VhaGateParity(unittest.TestCase):

    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    @torch.inference_mode()
    def test_02_parity_and_no_sync(self) -> None:
        g = torch.Generator(device=self.device).manual_seed(2026)
        u = torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32) * 0.1
        v = torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32) * 0.1
        mix = build_vha_matrix(u, v, dtype=torch.bfloat16)
        theta = torch.arange(0, 32, device=self.device, dtype=torch.float32) * 0.01 + 0.001
        steps = torch.arange(0, _ROPE_TABLE_ROWS, device=self.device, dtype=torch.float32)
        freqs_cis = torch.polar(torch.ones((_ROPE_TABLE_ROWS, 32), device=self.device), torch.outer(steps, theta))
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()
        cases = [
            (512, 448, True, True, 8, False, True, 0, 1), (512, 448, True, True, 8, True, True, 0, 1),
            (512, 448, True, False, 8, False, True, 0, 1), (512, 448, True, False, 8, False, True, 0, 4),
            (512, 448, False, False, 8, False, True, 0, 1), (512, 448, False, False, 1, True, True, 0, 1),
            (512, 448, True, True, 8, False, False, 0, 1), (512, 448, True, True, 8, True, False, 0, 1),
            (512, 448, True, True, 8, False, True, 128, 1), (256, 192, True, True, 1, False, True, 0, 1),
            (256, 192, True, True, 1, True, True, 0, 1), (256, 192, False, False, 1, False, True, 0, 1),
            (256, 192, False, False, 4, False, False, 0, 1),
        ]
        token_counts = (0, 1, 3, 4, 8, 17, 31, 32, 33, 56, 64, 65, 129, 257, 1025, 4097)
        for head_dim, nope_dim, has_rope, use_pos, n_groups, is_id, ue8m0, gmk_buf, q_len in cases:
            for num_tokens in token_counts:
                if gmk_buf > 0 and (num_tokens > gmk_buf or num_tokens == 0):
                    continue
                if has_rope and not use_pos and num_tokens > 0 and num_tokens % q_len != 0:
                    continue
                if has_rope and not use_pos and num_tokens > _ROPE_TABLE_ROWS:
                    continue
                o = torch.randn((num_tokens, 64, head_dim), generator=g, device=self.device, dtype=torch.bfloat16)
                pos = (
                    (torch.arange(num_tokens, device=self.device, dtype=torch.int32) * 7) % 1024
                    if (has_rope and use_pos)
                    else None
                )
                if has_rope and use_pos:
                    f_arg = freqs_ri
                    f_row_arg = None
                elif has_rope:
                    freq_rows = max(1, num_tokens // q_len)
                    f_row_arg = freqs_cis[:freq_rows].contiguous()
                    f_arg = None
                else:
                    f_arg = None
                    f_row_arg = None
                with self.subTest(
                    D=head_dim, rope=has_rope, pos_tbl=use_pos, G=n_groups, is_id=is_id, ue8m0=ue8m0, gmk=gmk_buf,
                    T=num_tokens,
                ):
                    ref_fp8, ref_s = _ref_vha_inv_rope_fp8_quant(
                        o, mix,
                        freqs_ri if use_pos else (torch.view_as_real(f_row_arg) if f_row_arg is not None else None),
                        pos, nope_dim=nope_dim, n_groups=n_groups, is_identity=is_id, scale_ue8m0=ue8m0,
                        group_major_m_buf=gmk_buf,
                    )
                    with (
                        patch.object(torch.Tensor, "item", side_effect=AssertionError(".item() in forward")),
                        patch.object(torch.cuda, "synchronize", side_effect=AssertionError("sync in forward")),
                    ):
                        if use_pos:
                            cand_fp8, cand_s = ernie_vha_inv_rope_fp8_quant(
                                o, nope_dim=nope_dim, pos_i32=pos, freqs_table_ri=f_arg, n_groups=n_groups,
                                vha_mix=None if is_id else mix, is_identity=is_id, scale_ue8m0=ue8m0,
                                group_major_m_buf=gmk_buf,
                            )
                        else:
                            cand_fp8, cand_s = ernie_vha_inv_rope_fp8_quant(
                                o, nope_dim=nope_dim, freqs_row=f_row_arg, n_groups=n_groups,
                                vha_mix=None if is_id else mix, is_identity=is_id, scale_ue8m0=ue8m0,
                                group_major_m_buf=gmk_buf,
                            )
                    self.assertEqual(tuple(cand_fp8.shape), tuple(ref_fp8.shape))
                    self.assertEqual(tuple(cand_s.shape), tuple(ref_s.shape))
                    self.assertEqual(cand_s.dtype, ref_s.dtype)
                    if num_tokens > 0:
                        self.assertEqual(cand_s.stride(), ref_s.stride())
                    if num_tokens == 0:
                        continue
                    tma_t = gmk_buf if gmk_buf > 0 else ((num_tokens + 3) // 4) * 4
                    if tma_t > num_tokens:
                        if gmk_buf > 0:
                            tail_s = cand_s[:, num_tokens:, :]
                        elif n_groups == 1:
                            s_full = torch.empty(0, dtype=cand_s.dtype, device=self.device).set_(
                                cand_s.untyped_storage(), 0, (cand_s.shape[1], tma_t), (tma_t, 1)
                            )
                            tail_s = s_full[:, num_tokens:]
                        else:
                            s_full = torch.empty(0, dtype=cand_s.dtype, device=self.device).set_(
                                cand_s.untyped_storage(), 0, (n_groups, cand_s.shape[2], tma_t), (cand_s.shape[2] * tma_t, tma_t, 1)
                            )
                            tail_s = s_full[:, :, num_tokens:]
                        self.assertTrue(torch.all(tail_s == 0), f"Non-zero scale padding at T={num_tokens}")
                    if gmk_buf > 0:
                        dq_cand = _dequant_fp8_vha(cand_fp8[:, :num_tokens, :].transpose(0, 1), cand_s[:, :num_tokens, :].transpose(0, 1), head_dim, n_groups)
                        dq_ref = _dequant_fp8_vha(ref_fp8[:, :num_tokens, :].transpose(0, 1), ref_s[:, :num_tokens, :].transpose(0, 1), head_dim, n_groups)
                    else:
                        dq_cand = _dequant_fp8_vha(cand_fp8, cand_s, head_dim, n_groups)
                        dq_ref = _dequant_fp8_vha(ref_fp8, ref_s, head_dim, n_groups)
                    if is_id and not has_rope:
                        self.assertTrue(torch.equal(cand_fp8.view(torch.uint8)[:, :num_tokens] if gmk_buf > 0 else cand_fp8.view(torch.uint8),
                                                    ref_fp8.view(torch.uint8)[:, :num_tokens] if gmk_buf > 0 else ref_fp8.view(torch.uint8)))
                        self.assertTrue(torch.equal(cand_s[:, :num_tokens] if gmk_buf > 0 else cand_s,
                                                    ref_s[:, :num_tokens] if gmk_buf > 0 else ref_s))
                    else:
                        cos = float(torch.nn.functional.cosine_similarity(dq_cand.flatten(), dq_ref.flatten(), dim=0).item())
                        rel = float((dq_cand - dq_ref).norm().item() / max(dq_ref.norm().item(), 1e-8))
                        self.assertGreater(cos, 0.9999, f"cos={cos}")
                        self.assertLess(rel, 0.015, f"rel={rel}")
        # CUDA Graph capture + replay check on T=56
        o_cg = torch.randn((56, 64, 512), generator=g, device=self.device, dtype=torch.bfloat16)
        pos_cg = (torch.arange(56, device=self.device, dtype=torch.int32) * 3) % 1024
        ernie_vha_inv_rope_fp8_quant(
            o_cg, nope_dim=448, pos_i32=pos_cg, freqs_table_ri=freqs_ri, n_groups=8, vha_mix=mix, is_identity=False, scale_ue8m0=True
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fp8_cg, s_cg = ernie_vha_inv_rope_fp8_quant(
                o_cg, nope_dim=448, pos_i32=pos_cg, freqs_table_ri=freqs_ri, n_groups=8, vha_mix=mix, is_identity=False, scale_ue8m0=True
            )
        o_new = torch.randn_like(o_cg)
        o_cg.copy_(o_new)
        graph.replay()
        torch.cuda.synchronize()
        fp8_exp, s_exp = ernie_vha_inv_rope_fp8_quant(
            o_new, nope_dim=448, pos_i32=pos_cg, freqs_table_ri=freqs_ri, n_groups=8, vha_mix=mix, is_identity=False, scale_ue8m0=True
        )
        self.assertTrue(torch.equal(fp8_cg.view(torch.uint8), fp8_exp.view(torch.uint8)))
        self.assertTrue(torch.equal(s_cg, s_exp))
        # Parity for ernie_vha_sigmoid_gate_mul_fp8_quant and ernie_sigmoid_gate_mul_fp8_quant
        for d_dim in (128, 256, 512):
            for num_tokens in (1, 8, 56, 65, 513):
                o_d = torch.randn((num_tokens, 64, d_dim), generator=g, device=self.device, dtype=torch.bfloat16)
                gate_d = torch.randn((num_tokens, 64 * d_dim), generator=g, device=self.device, dtype=torch.bfloat16)
                for is_id in (False, True):
                    for ue8m0 in (True, False):
                        cand_fp8, cand_s = ernie_vha_sigmoid_gate_mul_fp8_quant(
                            o_d, gate_d, vha_mix=mix, is_identity=is_id, scale_ue8m0=ue8m0
                        )
                        if is_id:
                            ref_v = o_d.float()
                        else:
                            ref_v = torch.einsum("kh,thd->tkd", mix.float(), o_d.float())
                        ref_v_bf16 = ref_v.to(torch.bfloat16)
                        ref_fp8, ref_s = ernie_sigmoid_gate_mul_fp8_quant(
                            ref_v_bf16.reshape(num_tokens, -1), gate_d, scale_ue8m0=ue8m0
                        )
                        dq_c = _dequant_fp8_vha(cand_fp8, cand_s, d_dim, 1)
                        dq_r = _dequant_fp8_vha(ref_fp8, ref_s, d_dim, 1)
                        cos = float(torch.nn.functional.cosine_similarity(dq_c.flatten(), dq_r.flatten(), dim=0).item())
                        self.assertGreater(cos, 0.9999, f"vha_sig_gate D={d_dim} T={num_tokens} cos={cos}")

if __name__ == "__main__":
    unittest.main()
