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
    ErnieVhaPostmix,
    _d_attend,
    _rope_tail,
    _same_doc_mask,
    _sink_softmax,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn import (
    D_SM_SCALE,
    H_SM_SCALE,
    apply_indexer_half_split_rope_bf16,
    build_h_window_block_indices,
    build_vha_matrix,
    d_absorb_q,
    d_project_v,
    ernie_d_fp8_indexer,
    ernie_d_sparse_attn,
    ernie_h_sparse_attn,
    ernie_sigmoid_gate_mul,
    ernie_sigmoid_gate_mul_fp8_quant,
    ernie_vha_inv_rope,
    ernie_vha_inv_rope_fp8_quant,
    is_vha_identity,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_scoring import (
    _score_mqa_logits_raw,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
    ernie_h_q_norm_rope,
    ernie_h_q_norm_rope_triton,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    ernie_vha_sigmoid_gate_mul_fp8_quant,
)
from rtp_llm.models_py.utils.arch import is_sm12x, is_sm90
from rtp_llm.test.community.ernie55.synth_fixtures import (
    bf16_ordered_int as _bf16_to_ordered_int,
)
from rtp_llm.test.community.ernie55.synth_fixtures import (
    d_indexer_hadamard_fp32_ref,
    fwht_fp32,
)


def _max_bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert a.shape == b.shape
    return int((_bf16_to_ordered_int(a) - _bf16_to_ordered_int(b)).abs().max().item())


def _assert_within_1_bf16_ulp_gemm(
    actual: torch.Tensor,
    ref: torch.Tensor,
    fp32_accum_floor: float = 1e-5,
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
    max_ulp_sig = (
        _max_bf16_ulp(actual[sig_mask], ref[sig_mask]) if bool(sig_mask.any()) else 0
    )
    return max_ulp_sig, float(abs_diff.max().item())


def _dequant_ue8m0_2d(q_fp8: torch.Tensor, packed_scale: torch.Tensor) -> torch.Tensor:
    m_rows, k_dim = q_fp8.shape
    num_groups = k_dim // 128
    s_contig = packed_scale.contiguous()
    shifts = torch.tensor([0, 8, 16, 24], device=q_fp8.device, dtype=torch.int32)
    exp_bytes = ((s_contig.unsqueeze(-1) >> shifts) & 0xFF).reshape(m_rows, -1)[
        :, :num_groups
    ]
    scales_f32 = (exp_bytes << 23).view(torch.float32)
    q_3d = q_fp8.to(torch.float32).view(m_rows, num_groups, 128)
    return (q_3d * scales_f32.unsqueeze(-1)).reshape(m_rows, k_dim)


def _h_attend_exact_ref(
    q_rot: torch.Tensor,
    keys: torch.Tensor,
    allowed: Optional[torch.Tensor],
    attn_sink: torch.Tensor,
    freqs_row: torch.Tensor,
    nope_dim: int = 448,
) -> torch.Tensor:
    """Exact FP32 H-layer dot-product attention reference (``q . k / sqrt(512)``).

    Note: ``ernie55/attention.py:_h_attend`` at wave-base has a typo
    ``einsum("thd,sk->hts")`` instead of ``einsum("thd,sd->hts")``; this
    oracle contracts ``d`` properly to verify ``flash_mla_sparse_fwd``.
    """
    logits = (
        torch.einsum("thd,sd->hts", q_rot.to(torch.float32), keys.to(torch.float32))
        * H_SM_SCALE
    )
    if allowed is not None:
        logits = logits.masked_fill(
            ~allowed.view(1, allowed.shape[0], -1), float("-inf")
        )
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

    # ------------------------------------------------------------------
    # (a) H-layer FlashMLA sparse attention + Triton index builder
    # ------------------------------------------------------------------
    def test_h_sparse_attn_prefill_multidoc_and_decode(self) -> None:
        args = Ernie55Args()
        freqs_table = precompute_freqs_cis(
            args.h_rope_head_dim,
            1024,
            args.original_seq_len,
            args.compress_rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
            device=self.device,
        )
        attn_sink = torch.linspace(
            -2.5, 2.5, 64, device=self.device, dtype=torch.float32
        )

        # 1) Single-doc T=300 crossing 2 complete 128-blocks + 128 sliding window
        T = 300
        n_blocks = T // 128
        self.assertEqual(n_blocks, 2)
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cu_seqlens = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        freqs_row = freqs_table[pos]

        q_rot = (
            torch.randn(T, 64, 512, device=self.device, dtype=torch.float32) * 3.0
        ).to(torch.bfloat16)
        kv_tok = (
            torch.randn(T, 512, device=self.device, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16)
        blk_rows = (
            torch.randn(n_blocks, 512, device=self.device, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16)
        keys = torch.cat([kv_tok, blk_rows], dim=0)

        tok_ok = (pos.view(T, 1) - pos.view(1, T) < 128) & (
            pos.view(1, T) <= pos.view(T, 1)
        )
        blk_ok = torch.arange(n_blocks, device=self.device).view(1, -1) < (
            (pos + 1) // 128
        ).view(-1, 1)
        allowed = torch.cat([tok_ok, blk_ok], dim=1)
        ref_out = _h_attend_exact_ref(q_rot, keys, allowed, attn_sink, freqs_row).to(
            torch.bfloat16
        )

        indices, topk_len = build_h_window_block_indices(
            pos, cu_seqlens, num_kv_tokens=T, window_size=128, block_size=128
        )
        expected_k = 256 if is_sm90(self.device) else 192
        self.assertEqual(tuple(indices.shape), (T, 1, expected_k))
        self.assertEqual(int(topk_len.sum().item()), int(allowed.sum().item()))

        for use_len in (True, False):
            mla_raw = ernie_h_sparse_attn(
                q_rot,
                keys.unsqueeze(1),
                indices,
                attn_sink,
                topk_length=topk_len if use_len else None,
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
        q_m = (
            torch.randn(T_m, 64, 512, device=self.device, dtype=torch.float32) * 3.0
        ).to(torch.bfloat16)
        kv_m = (
            torch.randn(T_m, 512, device=self.device, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16)
        blk_m = (torch.randn(3, 512, device=self.device, dtype=torch.float32) * 0.1).to(
            torch.bfloat16
        )
        keys_m = torch.cat([kv_m, blk_m], dim=0)

        same_doc = _same_doc_mask(cu_multi, T_m, self.device)
        tok_ok_m = (
            same_doc
            & (pos_m.view(T_m, 1) - pos_m.view(1, T_m) < 128)
            & (pos_m.view(1, T_m) <= pos_m.view(T_m, 1))
        )
        blk_ok_m = torch.zeros(T_m, 3, dtype=torch.bool, device=self.device)
        blk_ok_m[:160, 0:1] = torch.arange(1, device=self.device).view(1, -1) < (
            (pos_m[:160] + 1) // 128
        ).view(-1, 1)
        blk_ok_m[160:, 1:3] = torch.arange(2, device=self.device).view(1, -1) < (
            (pos_m[160:] + 1) // 128
        ).view(-1, 1)
        allowed_m = torch.cat([tok_ok_m, blk_ok_m], dim=1)
        ref_m = _h_attend_exact_ref(q_m, keys_m, allowed_m, attn_sink, freqs_m).to(
            torch.bfloat16
        )

        idx_m, len_m = build_h_window_block_indices(
            pos_m, cu_multi, num_kv_tokens=T_m, window_size=128, block_size=128
        )
        self.assertEqual(int(len_m.sum().item()), int(allowed_m.sum().item()))
        mla_m = _rope_tail(
            ernie_h_sparse_attn(q_m, keys_m, idx_m, attn_sink, topk_length=len_m),
            448,
            freqs_m,
            inverse=True,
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
            q_dec = (
                torch.randn(bsz, 64, 512, device=self.device, dtype=torch.float32) * 3.0
            ).to(torch.bfloat16)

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
                w_k = (
                    torch.randn(w_len, 512, device=self.device, dtype=torch.float32)
                    * 0.1
                ).to(torch.bfloat16)
                b_k = (
                    torch.randn(n_done, 512, device=self.device, dtype=torch.float32)
                    * 0.1
                ).to(torch.bfloat16)
                win_chunks.append(w_k)
                blk_chunks.append(b_k)
                kv_starts.append(lo_p)
                cu_kv_list.append(cu_kv_list[-1] + w_len)
                cu_blk_list.append(cu_blk_list[-1] + n_done)
                compact_keys = torch.cat([w_k, b_k], dim=0) if n_done > 0 else w_k
                ref_rows.append(
                    _h_attend_exact_ref(
                        q_dec[b_idx : b_idx + 1],
                        compact_keys,
                        None,
                        attn_sink,
                        dec_freqs[b_idx : b_idx + 1],
                    ).to(torch.bfloat16)
                )

            ref_dec = torch.cat(ref_rows, dim=0)
            all_win_kv = torch.cat(win_chunks, dim=0)
            all_blk_kv = (
                torch.cat(blk_chunks, dim=0) if cu_blk_list[-1] > 0 else all_win_kv[:0]
            )
            kv_table_dec = torch.cat([all_win_kv, all_blk_kv], dim=0)
            cu_q_dec = torch.arange(bsz + 1, device=self.device, dtype=torch.int32)
            cu_kv_dec = torch.tensor(cu_kv_list, device=self.device, dtype=torch.int32)
            cu_blk_dec = torch.tensor(
                cu_blk_list, device=self.device, dtype=torch.int32
            )
            kv_start_t = torch.tensor(kv_starts, device=self.device, dtype=torch.int32)

            idx_dec, len_dec = build_h_window_block_indices(
                dec_pos,
                cu_q_dec,
                num_kv_tokens=int(all_win_kv.shape[0]),
                max_blocks_per_doc=max(1, cu_blk_list[-1]),
                window_size=128,
                block_size=128,
                cu_seqlens_kv=cu_kv_dec,
                kv_start_pos=kv_start_t,
                cu_blocks=cu_blk_dec,
            )
            mla_dec = _rope_tail(
                ernie_h_sparse_attn(
                    q_dec, kv_table_dec, idx_dec, attn_sink, topk_length=len_dec
                ),
                448,
                dec_freqs,
                inverse=True,
            )
            diff_dec = float((mla_dec.float() - ref_dec.float()).abs().max().item())
            print(f"[H decode B={bsz}] max_diff={diff_dec:.6e}")
            self.assertLessEqual(diff_dec, 2e-3)

    # ------------------------------------------------------------------
    # (b) D-layer FlashMLA sparse attention + d_absorb_q + d_project_v
    # ------------------------------------------------------------------
    def test_d_sparse_attn_and_mla_projections(self) -> None:
        softmax_offset = torch.linspace(
            -2.0, 2.0, 64, device=self.device, dtype=torch.float32
        )
        dummy_d = _DummyDAttn(softmax_offset=softmax_offset)

        # Verify d_absorb_q and d_project_v (<= 1 BF16 ULP vs FP32 einsum, exact vs BF16 bmm)
        T_proj = 129
        q_nope = (
            torch.randn(T_proj, 64, 192, device=self.device, dtype=torch.bfloat16) * 0.2
        )
        q_pe = (
            torch.randn(T_proj, 64, 64, device=self.device, dtype=torch.bfloat16) * 0.2
        )
        w_uk = torch.randn(64, 512, 192, device=self.device, dtype=torch.bfloat16) * 0.1
        w_uv = (
            torch.randn(64, 256, 512, device=self.device, dtype=torch.bfloat16) * 0.04
        )

        q_abs = d_absorb_q(q_nope, w_uk, q_pe)
        q_abs_bmm_ref = torch.cat(
            [
                torch.bmm(q_nope.transpose(0, 1), w_uk.transpose(1, 2)).transpose(0, 1),
                q_pe,
            ],
            dim=-1,
        )
        q_abs_fp32_ref = torch.cat(
            [
                torch.einsum("thd,hcd->thc", q_nope.float(), w_uk.float()).to(
                    torch.bfloat16
                ),
                q_pe,
            ],
            dim=-1,
        )
        self.assertTrue(torch.equal(q_abs, q_abs_bmm_ref))
        self.assertLessEqual(
            float((q_abs.float() - q_abs_fp32_ref.float()).abs().max().item()), 5e-3
        )

        lat_sample = (
            torch.randn(T_proj, 64, 512, device=self.device, dtype=torch.bfloat16) * 0.2
        )
        v_proj = d_project_v(lat_sample, w_uv)
        v_proj_bmm_ref = torch.bmm(
            lat_sample.transpose(0, 1), w_uv.transpose(1, 2)
        ).transpose(0, 1)
        v_proj_fp32_ref = (
            torch.einsum(
                "htc,hdc->htd",
                lat_sample.permute(1, 0, 2).float(),
                w_uv.float(),
            )
            .permute(1, 0, 2)
            .to(torch.bfloat16)
        )
        self.assertTrue(torch.equal(v_proj, v_proj_bmm_ref))
        self.assertLessEqual(
            float((v_proj.float() - v_proj_fp32_ref.float()).abs().max().item()), 5e-3
        )

        # Verify ernie_d_sparse_attn at T=300 (-1 padded) and T=2400 (>2176)
        for T in (300, 2400):
            q_d = (
                torch.randn(T, 64, 576, device=self.device, dtype=torch.float32) * 2.5
            ).to(torch.bfloat16)
            latent_kv = (
                torch.randn(T, 576, device=self.device, dtype=torch.float32) * 0.1
            ).to(torch.bfloat16)

            indices = torch.full(
                (T, 1, 2176), -1, dtype=torch.int32, device=self.device
            )
            topk_len = torch.empty((T,), dtype=torch.int32, device=self.device)
            allowed = torch.zeros((T, T), dtype=torch.bool, device=self.device)

            gen = torch.Generator(device=self.device)
            gen.manual_seed(1000 + T)
            for p in range(T):
                rem_len = max(0, p - 128 + 1)
                win_lo = max(0, p - 128 + 1)
                win_idx = torch.arange(
                    win_lo, p + 1, device=self.device, dtype=torch.int32
                )
                if rem_len <= 2048:
                    rem_idx = torch.arange(
                        0, rem_len, device=self.device, dtype=torch.int32
                    )
                else:
                    perm = torch.randperm(rem_len, generator=gen, device=self.device)[
                        :2048
                    ]
                    rem_idx = perm.to(torch.int32)
                comb = torch.cat([rem_idx, win_idx], dim=0)
                cnt = int(comb.numel())
                indices[p, 0, :cnt] = comb
                topk_len[p] = cnt
                allowed[p, comb.long()] = True

            # _d_attend returns [H, T, C] fp32
            ref_d = (
                _d_attend(dummy_d, q_d.float(), latent_kv, allowed)
                .permute(1, 0, 2)
                .to(torch.bfloat16)
            )

            for use_len in (True, False):
                out_d = ernie_d_sparse_attn(
                    q_d,
                    latent_kv.unsqueeze(1),
                    indices,
                    softmax_offset,
                    topk_length=topk_len if use_len else None,
                )
                max_diff = float((out_d.float() - ref_d.float()).abs().max().item())
                print(
                    f"[D sparse attn T={T} topk_length={use_len}] max_diff={max_diff:.6e}"
                )
                self.assertLessEqual(max_diff, 2e-3)

    # ------------------------------------------------------------------
    # (c) Fused VHA + inv-RoPE & sigmoid-gate Triton kernels (<= 1 BF16 ULP)
    #     + FP8 UE8M0 quantization + CUDA-graph replay
    # ------------------------------------------------------------------
    def test_vha_inv_rope_and_sigmoid_gate_ulp_and_cudagraph(self) -> None:
        args = Ernie55Args()
        freqs_table = precompute_freqs_cis(
            args.h_rope_head_dim,
            1024,
            args.original_seq_len,
            args.compress_rope_theta,
            args.rope_factor,
            args.beta_fast,
            args.beta_slow,
            device=self.device,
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
                out_id = ernie_vha_inv_rope(
                    o_h, freqs_row=freqs_row, nope_dim=448, is_identity=True
                )
                ulp_inv_rope, _ = _assert_within_1_bf16_ulp_gemm(out_id, eager_inv)
                self.assertLessEqual(ulp_inv_rope, 1)

                # Stage B: VHA alone on D=512 <= 1 BF16 ULP
                out_vha_only = ernie_vha_inv_rope(
                    eager_inv, u_h, v_h, freqs_row=None, nope_dim=448
                )
                ref_h_exact = torch.einsum(
                    "kh,thd->tkd", mix_h.float(), eager_inv.float()
                ).to(torch.bfloat16)
                ulp_vha_512, _ = _assert_within_1_bf16_ulp_gemm(
                    out_vha_only, ref_h_exact
                )
                self.assertLessEqual(ulp_vha_512, 1)

                # Stage A+B fused: exact <= 1 BF16 ULP vs single-rounding FP32 VHA+InvRoPE,
                # and bounded 2-stage BF16 diff vs eager
                out_uv = ernie_vha_inv_rope(
                    o_h, u_h, v_h, freqs_row=freqs_row, nope_dim=448
                )
                out_mix = ernie_vha_inv_rope(
                    o_h, freqs_row=freqs_row, nope_dim=448, vha_mix=mix_h
                )
                self.assertTrue(torch.equal(out_uv, out_mix))
                ref_fused_exact = _rope_tail(
                    torch.einsum("kh,thd->tkd", mix_h.float(), o_h.float()),
                    448,
                    freqs_row,
                    inverse=True,
                ).to(torch.bfloat16)
                ulp_fused, max_abs = _assert_within_1_bf16_ulp_gemm(
                    out_mix, ref_fused_exact
                )
                ref_h_module = vha_eager_h(eager_inv)
                mod_diff = float(
                    (out_mix.float() - ref_h_module.float()).abs().max().item()
                )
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
                ref_d_exact = torch.einsum(
                    "kh,thd->tkd", mix_d.float(), o_d.float()
                ).to(torch.bfloat16)
                ref_d_module = vha_eager_d(o_d)
                out_d_uv = ernie_vha_inv_rope(o_d, u_d, v_d, freqs_row=None)
                out_d_mix = ernie_vha_inv_rope(o_d, freqs_row=None, vha_mix=mix_d)
                self.assertTrue(torch.equal(out_d_uv, out_d_mix))
                ulp_d_sig, max_d_abs = _assert_within_1_bf16_ulp_gemm(
                    out_d_mix, ref_d_exact
                )
                mod_d_diff = float(
                    (out_d_mix.float() - ref_d_module.float()).abs().max().item()
                )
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
            cos_g = float(
                F.cosine_similarity(dq_g.flatten(), ref_g.flatten(), dim=0).item()
            )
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
            o_hq,
            u_h,
            v_h,
            freqs_row=freqs_hq,
            n_groups=8,
            scale_ue8m0=True,
            group_major_m_buf=64,
        )
        self.assertEqual(tuple(fp8_gmk.shape), (8, 64, 4096))
        self.assertEqual(tuple(scale_gmk.shape), (8, 64, 8))
        self.assertEqual(scale_gmk.dtype, torch.int32)

        o_dq = torch.randn(T_q, 64, 256, device=self.device, dtype=torch.bfloat16)
        ref_dq_bf16 = ernie_vha_inv_rope(o_dq, u_d, v_d, freqs_row=None).reshape(
            T_q, 16384
        )
        fp8_d1, scale_d1 = ernie_vha_inv_rope_fp8_quant(
            o_dq, u_d, v_d, freqs_row=None, n_groups=1, scale_ue8m0=True
        )
        self.assertEqual(tuple(fp8_d1.shape), (T_q, 16384))
        self.assertEqual(tuple(scale_d1.shape), (T_q, 32))
        dq_d1 = _dequant_ue8m0_2d(fp8_d1, scale_d1)
        self.assertGreater(
            float(
                F.cosine_similarity(
                    dq_d1.flatten(), ref_dq_bf16.float().flatten(), dim=0
                ).item()
            ),
            0.999,
        )

        z_q = torch.randn(T_q, 16384, device=self.device, dtype=torch.bfloat16)
        g_q = torch.randn(T_q, 16384, device=self.device, dtype=torch.bfloat16)
        y_fp8, y_scale = ernie_sigmoid_gate_mul_fp8_quant(z_q, g_q, scale_ue8m0=True)
        ref_yq, ref_ys = sgl_per_token_group_quant_fp8(
            ernie_sigmoid_gate_mul(z_q, g_q),
            group_size=128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        self.assertEqual(y_scale.shape, ref_ys.shape)
        self.assertEqual(y_scale.stride(), ref_ys.stride())
        self.assertTrue(torch.equal(y_scale, ref_ys))
        self.assertTrue(torch.equal(y_fp8.view(torch.uint8), ref_yq.view(torch.uint8)))

        # Verify z_is_gmr=True matches permute(1, 0, 2)[:T_q] exactly
        z_gmr = torch.randn(8, 64, 1024, device=self.device, dtype=torch.bfloat16)
        g_h = torch.randn(T_q, 8192, device=self.device, dtype=torch.bfloat16)
        y_gmr_q, y_gmr_s = ernie_sigmoid_gate_mul_fp8_quant(
            z_gmr, g_h, scale_ue8m0=True, z_is_gmr=True
        )
        y_tgr_q, y_tgr_s = ernie_sigmoid_gate_mul_fp8_quant(
            z_gmr.permute(1, 0, 2)[:T_q].contiguous(),
            g_h,
            scale_ue8m0=True,
            z_is_gmr=False,
        )
        self.assertTrue(torch.equal(y_gmr_s, y_tgr_s))
        self.assertTrue(
            torch.equal(y_gmr_q.view(torch.uint8), y_tgr_q.view(torch.uint8))
        )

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
            ernie_vha_inv_rope(
                o_static, freqs_row=f_static, vha_mix=mix_h, out=out_vha_cg
            )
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

    # ------------------------------------------------------------------
    # (d) FP8 D Indexer vs FP32 Hadamard Reference (T=2500, >2048 remote keys)
    # ------------------------------------------------------------------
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
        self.assertLessEqual(
            float(
                (hx.to(torch.bfloat16).float() - fht_bf16.float()).abs().max().item()
            ),
            2e-2,
        )

        args = Ernie55Args()
        idx_freqs_table = precompute_freqs_cis(
            args.index_head_dim // 2,
            4096,
            0,
            args.rope_theta,
            1.0,
            1,
            32,
            device=self.device,
        )

        T = 2500  # p in 2176..2499 have 2049..2372 > 2048 remote keys
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cu_seqlens = torch.tensor([0, T], device=self.device, dtype=torch.int32)
        idx_freqs = idx_freqs_table[pos]

        q_idx = torch.randn(T, 64, 128, device=self.device, dtype=torch.bfloat16)
        k_idx = F.layer_norm(
            torch.randn(T, 128, device=self.device, dtype=torch.float32), (128,)
        ).to(torch.bfloat16)
        head_weights = (
            F.softplus(torch.randn(T, 64, device=self.device, dtype=torch.float32))
            * (64**-0.5)
            * (128**-0.5)
        )

        idx_fp8, len_fp8 = ernie_d_fp8_indexer(
            q_idx,
            k_idx,
            head_weights,
            pos,
            cu_seqlens,
            q_freqs_cis=idx_freqs,
            k_freqs_cis=idx_freqs,
            window_size=128,
            topk=2048,
        )
        idx_ref, len_ref = d_indexer_hadamard_fp32_ref(
            q_idx,
            k_idx,
            head_weights,
            pos,
            cu_seqlens,
            q_freqs_cis=idx_freqs,
            k_freqs_cis=idx_freqs,
            window_size=128,
            topk=2048,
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
        softmax_offset = torch.linspace(
            -1.5, 1.5, 64, device=self.device, dtype=torch.float32
        )

        out_attn_fp8 = ernie_d_sparse_attn(
            q_abs, latent_kv, idx_fp8, softmax_offset, topk_length=len_fp8
        )
        out_attn_ref = ernie_d_sparse_attn(
            q_abs, latent_kv, idx_ref, softmax_offset, topk_length=len_ref
        )
        cos_sim = float(
            F.cosine_similarity(
                out_attn_fp8[2176:].float().flatten(),
                out_attn_ref[2176:].float().flatten(),
                dim=0,
            ).item()
        )
        cos_sim_all = float(
            F.cosine_similarity(
                out_attn_fp8.float().flatten(),
                out_attn_ref.float().flatten(),
                dim=0,
            ).item()
        )
        print(
            f"[D Downstream Sparse Attn T=2500] cos_sim_remote_gt_2048={cos_sim:.6f}, "
            f"cos_sim_all={cos_sim_all:.6f}"
        )
        self.assertGreater(cos_sim, 0.999)
        self.assertGreater(cos_sim_all, 0.999)

    # ------------------------------------------------------------------
    # (e) SM90 128-alignment, index_n_heads=32, and FP8 MQA logits
    # ------------------------------------------------------------------
    def test_sm90_pad128_index_heads32_and_fp8_mqa(self) -> None:
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn

        T_s = 40
        pos_s = torch.arange(T_s, device=self.device, dtype=torch.int32)
        cu_s = torch.tensor([0, T_s], device=self.device, dtype=torch.int32)

        # 1) SM90 topk=64 -> 128 alignment with -1 padding and unchanged topk_length
        raw_idx64 = torch.arange(64, device=self.device, dtype=torch.int32).repeat(
            T_s, 1
        )
        with patch.object(d_indexer_attn, "is_sm90", return_value=True):
            padded128 = d_indexer_attn._ensure_indices_3d_pad64(raw_idx64)
            self.assertEqual(tuple(padded128.shape), (T_s, 1, 128))
            self.assertTrue(torch.equal(padded128[:, 0, :64], raw_idx64))
            self.assertTrue(bool((padded128[:, 0, 64:] == -1).all().item()))

            h_idx128, h_len128 = build_h_window_block_indices(
                pos_s, cu_s, num_kv_tokens=T_s, window_size=64, block_size=128
            )
            self.assertEqual(tuple(h_idx128.shape), (T_s, 1, 128))
            self.assertTrue(bool((h_idx128[:, 0, 64:] == -1).all().item()))

        with patch.object(d_indexer_attn, "is_sm90", return_value=False):
            padded64 = d_indexer_attn._ensure_indices_3d_pad64(raw_idx64)
            self.assertEqual(tuple(padded64.shape), (T_s, 1, 64))
            h_idx64, h_len64 = build_h_window_block_indices(
                pos_s, cu_s, num_kv_tokens=T_s, window_size=64, block_size=128
            )
            self.assertEqual(tuple(h_idx64.shape), (T_s, 1, 64))
            self.assertTrue(torch.equal(h_len128, h_len64))

        # 2) index_n_heads=32 in ernie_d_fp8_indexer vs d_indexer_hadamard_fp32_ref
        T_32 = 700
        pos_32 = torch.arange(T_32, device=self.device, dtype=torch.long)
        cu_32 = torch.tensor([0, T_32], device=self.device, dtype=torch.int32)
        idx_freqs_32 = precompute_freqs_cis(
            64, 1024, 0, 8.0e6, 1.0, 1, 32, device=self.device
        )[pos_32]
        q_idx_32 = torch.randn(T_32, 32, 128, device=self.device, dtype=torch.bfloat16)
        k_idx_32 = F.layer_norm(
            torch.randn(T_32, 128, device=self.device, dtype=torch.float32), (128,)
        ).to(torch.bfloat16)
        w_32 = (
            F.softplus(torch.randn(T_32, 32, device=self.device, dtype=torch.float32))
            * (32**-0.5)
            * (128**-0.5)
        )
        idx_32_fp8, len_32_fp8, sc_32_fp8 = ernie_d_fp8_indexer(
            q_idx_32,
            k_idx_32,
            w_32,
            pos_32,
            cu_32,
            q_freqs_cis=idx_freqs_32,
            k_freqs_cis=idx_freqs_32,
            window_size=128,
            topk=512,
            force_score=True,
            return_scores=True,
        )
        idx_32_ref, len_32_ref, sc_32_ref = d_indexer_hadamard_fp32_ref(
            q_idx_32,
            k_idx_32,
            w_32,
            pos_32,
            cu_32,
            q_freqs_cis=idx_freqs_32,
            k_freqs_cis=idx_freqs_32,
            window_size=128,
            topk=512,
            return_scores=True,
        )
        self.assertTrue(torch.equal(len_32_fp8, len_32_ref))
        recalls_32 = []
        for r in range(640, T_32):
            s_a = set(idx_32_fp8[r, 0, :512].tolist())
            s_b = set(idx_32_ref[r, 0, :512].tolist())
            recalls_32.append(len(s_a & s_b) / 512.0)
        self.assertGreater(float(sum(recalls_32) / len(recalls_32)), 0.98)

        # 3) FP8 Indexer check for H in {32, 64}
        for h_idx in (32, 64):
            qf = (
                torch.randn(19, h_idx, 128, device=self.device, dtype=torch.float32)
                .clamp(-400, 400)
                .to(torch.float8_e4m3fn)
            )
            kf = (
                torch.randn(270, 128, device=self.device, dtype=torch.float32)
                .clamp(-400, 400)
                .to(torch.float8_e4m3fn)
            )
            ks_f = torch.rand(270, device=self.device, dtype=torch.float32) * 0.05
            wf = torch.rand(19, h_idx, device=self.device, dtype=torch.float32)
            ks_i = torch.full((19,), 10, device=self.device, dtype=torch.int32)
            ke_i = torch.full((19,), 220, device=self.device, dtype=torch.int32)
            out_mqa = _score_mqa_logits_raw(
                qf, kf, ks_f, wf, ks_i, ke_i, clean_logits=True
            )
            dots_ref = torch.einsum("mhd,nd->mhn", qf.float(), kf.float())
            ref_mqa = torch.einsum(
                "mh,mhn->mn", wf, torch.relu(dots_ref)
            ) * ks_f.unsqueeze(0)
            self.assertLessEqual(
                float((out_mqa[:, 10:220] - ref_mqa[:, 10:220]).abs().max().item()),
                1e-3,
            )

    @torch.inference_mode()
    def test_blackwell_d_indexer_subpage64_nextn_hoisted_and_vha_gate_fusion(
        self,
    ) -> None:
        """Verify subpage-64 idx_eb=256 layout, next_n>1 batched DG paged MQA, CG live schedule, VHA+gate fusion, and strided d_absorb_q."""
        from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
            build_hadamard_128_bf16,
            can_use_dg_paged_indexer,
            d_absorb_q,
            d_project_v,
            ernie_d_indexer_fused_ln_rope_had_quant_cache,
            ernie_d_paged_fp8_indexer,
            prepare_d_indexer_dg_paged_step,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
            build_vha_matrix,
            ernie_sigmoid_gate_mul_fp8_quant,
            ernie_vha_inv_rope,
            ernie_vha_sigmoid_gate_mul_fp8_quant,
        )

        # 1. Fused VHA + SigmoidGate + FP8 quant parity (bit-exact vs 2-kernel baseline)
        g = torch.Generator(device=self.device)
        g.manual_seed(4242)
        w_uv_t = (
            torch.randn(
                (64, 512, 256), device=self.device, dtype=torch.bfloat16, generator=g
            )
            * 0.05
        )
        u = (
            torch.randn((64, 16), device=self.device, dtype=torch.float32, generator=g)
            * 0.05
        )
        v = (
            torch.randn((64, 16), device=self.device, dtype=torch.float32, generator=g)
            * 0.05
        )
        vha_mix = build_vha_matrix(u, v, dtype=torch.bfloat16)
        for T in (1, 4, 16, 65):
            latent_out = torch.randn(
                (T, 64, 512), device=self.device, dtype=torch.bfloat16, generator=g
            )
            gate_raw = torch.randn(
                (T, 64 * 256), device=self.device, dtype=torch.bfloat16, generator=g
            )
            v_proj = d_project_v(latent_out, w_uv_t=w_uv_t, contiguous=False)
            for is_id in (False, True):
                for use_ue8m0 in (True, False):
                    v_mixed = torch.empty(
                        (T, 64, 256), dtype=torch.bfloat16, device=self.device
                    )
                    ernie_vha_inv_rope(
                        v_proj,
                        freqs_row=None,
                        vha_mix=vha_mix,
                        is_identity=is_id,
                        out=v_mixed,
                    )
                    ref_fp8, ref_s = ernie_sigmoid_gate_mul_fp8_quant(
                        v_mixed.view(T, 64 * 256), gate_raw, scale_ue8m0=use_ue8m0
                    )
                    cand_fp8, cand_s = ernie_vha_sigmoid_gate_mul_fp8_quant(
                        v_proj,
                        gate_raw,
                        vha_mix=vha_mix,
                        is_identity=is_id,
                        scale_ue8m0=use_ue8m0,
                    )
                    self.assertTrue(
                        torch.equal(
                            cand_fp8.view(torch.uint8), ref_fp8.view(torch.uint8)
                        )
                    )
                    self.assertTrue(torch.equal(cand_s, ref_s))

        # 2. Strided-bmm d_absorb_q parity (standalone + pre-written q_pe out)
        w_uk = (
            torch.randn(
                (64, 512, 192), device=self.device, dtype=torch.bfloat16, generator=g
            )
            * 0.05
        )
        for T in (1, 4, 19):
            q_nope = torch.randn(
                (T, 64, 192), device=self.device, dtype=torch.bfloat16, generator=g
            )
            q_pe = torch.randn(
                (T, 64, 64), device=self.device, dtype=torch.bfloat16, generator=g
            )
            ref_abs = torch.cat(
                [
                    torch.bmm(q_nope.transpose(0, 1), w_uk.transpose(1, 2)).transpose(
                        0, 1
                    ),
                    q_pe,
                ],
                dim=-1,
            )
            cand_abs = d_absorb_q(q_nope, w_uk, q_pe)
            self.assertTrue(torch.equal(cand_abs, ref_abs))
            out_pre = torch.empty(
                (T, 64, 576), dtype=torch.bfloat16, device=self.device
            )
            out_pre[:, :, 512:].copy_(q_pe)
            cand_pre = d_absorb_q(
                None,
                None,
                None,
                q_nope_htd=q_nope.transpose(0, 1).contiguous(),
                w_uk_t=w_uk.transpose(1, 2).contiguous(),
                out=out_pre,
                q_pe_written=True,
            )
            self.assertTrue(torch.equal(cand_pre, ref_abs))

        # 3. Subpage-64 idx_eb=256 + batched next_n=4 + hoisted live CG schedule
        idx_eb = 256
        idx_tpb = 256
        idx_entry_bytes = 132
        idx_block_stride_bytes = idx_eb * idx_entry_bytes
        if can_use_dg_paged_indexer(
            64, idx_eb, idx_entry_bytes, idx_block_stride_bytes, self.device
        ):
            num_blocks = 12
            B, q_len = 2, 4
            T = B * q_len
            pool_u8 = torch.zeros(
                (num_blocks, idx_block_stride_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            idx_pool_fp8 = pool_u8.view(torch.float8_e4m3fn)
            idx_pool_f32 = pool_u8.view(torch.float32)
            # Assign non-contiguous physical blocks (>0) across 3 blocks (768 tokens) per req
            idx_bt = torch.tensor(
                [[2, 5, 8, 0], [3, 6, 9, 0]], dtype=torch.int32, device=self.device
            )
            d_pool_bf16 = torch.zeros(
                (num_blocks, idx_eb * 576), dtype=torch.bfloat16, device=self.device
            )
            # Populate 640 tokens per request into indexer pool (spanning 2.5 blocks = 10 subpages!)
            seq_fill = 640
            k_had_all = torch.randn(
                (B * seq_fill, 128),
                device=self.device,
                dtype=torch.bfloat16,
                generator=g,
            )
            q_dummy = torch.randn(
                (B * seq_fill, 64, 128),
                device=self.device,
                dtype=torch.bfloat16,
                generator=g,
            )
            w_dummy = torch.ones(
                (B * seq_fill, 64), device=self.device, dtype=torch.float32
            )
            pos_fill = torch.cat(
                [torch.arange(seq_fill, device=self.device, dtype=torch.int32)] * B
            )
            doc_fill = torch.cat(
                [
                    torch.full((seq_fill,), b, device=self.device, dtype=torch.int32)
                    for b in range(B)
                ]
            )
            had_mat = build_hadamard_128_bf16(self.device)
            ln_w_idx = torch.ones((128,), dtype=torch.float32, device=self.device)
            ln_b_idx = torch.zeros((128,), dtype=torch.float32, device=self.device)
            freqs_ri_idx = torch.zeros(
                (seq_fill, 32, 2), dtype=torch.float32, device=self.device
            )
            freqs_ri_idx[..., 0] = 1.0
            ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_dummy,
                torch.cat([k_had_all, w_dummy.to(torch.bfloat16)], dim=-1),
                ln_w_idx,
                ln_b_idx,
                pos_fill,
                doc_fill,
                freqs_ri_idx,
                had_mat,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_block_stride_bytes,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                w_total_scale=1.0,
                num_idx_heads=64,
            )

            # Query with next_n = 4 at positions [636..639] (remote_lens = [509..512], spanning subpages 0..7!)
            q_had = torch.randn(
                (T, 64, 128), device=self.device, dtype=torch.bfloat16, generator=g
            )
            k_had_q = torch.randn(
                (T, 128), device=self.device, dtype=torch.bfloat16, generator=g
            )
            w_raw = torch.rand(
                (T, 64), device=self.device, dtype=torch.float32, generator=g
            )
            pos_q = torch.tensor(
                [636, 637, 638, 639, 500, 501, 502, 503],
                dtype=torch.int32,
                device=self.device,
            )
            doc_q = torch.tensor(
                [0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=self.device
            )
            seq_end = torch.tensor([640, 504], dtype=torch.int32, device=self.device)
            rem_lens = torch.clamp(pos_q - 127, min=0)
            zero_off = torch.zeros((T,), dtype=torch.int32, device=self.device)

            q_fp8, w_fold = ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_had,
                torch.cat([k_had_q, w_raw.to(torch.bfloat16)], dim=-1),
                ln_w_idx,
                ln_b_idx,
                pos_q,
                doc_q,
                freqs_ri_idx,
                had_mat,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_block_stride_bytes,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                w_total_scale=1.0,
                num_idx_heads=64,
            )

            # Compare batched next_n=4 hoisted path vs next_n=1 path AND Triton fallback!
            dg_bt_buf = torch.empty(
                (B, idx_bt.shape[1] * (idx_eb // 64)),
                dtype=torch.int32,
                device=self.device,
            )
            dg_bt, dg_sched, dg_next_n = prepare_d_indexer_dg_paged_step(
                idx_bt,
                doc_q,
                rem_lens,
                idx_eb,
                batch_size=B,
                q_len_per_req=q_len,
                is_draft_prefill=False,
                dg_bt_buf=dg_bt_buf,
            )
            self.assertEqual(dg_next_n, q_len)
            _, idx_batched, len_batched = ernie_d_paged_fp8_indexer(
                q_fp8,
                w_fold,
                pos_q,
                doc_q,
                seq_end,
                rem_lens,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_block_stride_bytes,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                d_pool_bf16,
                idx_bt,
                idx_eb * 576,
                num_blocks,
                idx_tpb,
                idx_eb,
                is_prefill=False,
                window_size=128,
                topk=64,
                max_ctx_len=1024,
                zero_offsets_i32=zero_off,
                batch_size=B,
                q_len_per_req=q_len,
                is_draft_prefill=False,
                dg_bt_precomputed=dg_bt,
                dg_schedule_precomputed=dg_sched,
                dg_next_n_precomputed=dg_next_n,
            )
            _, idx_n1, len_n1 = ernie_d_paged_fp8_indexer(
                q_fp8,
                w_fold,
                pos_q,
                doc_q,
                seq_end,
                rem_lens,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_block_stride_bytes,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                d_pool_bf16,
                idx_bt,
                idx_eb * 576,
                num_blocks,
                idx_tpb,
                idx_eb,
                is_prefill=False,
                window_size=128,
                topk=64,
                max_ctx_len=1024,
                zero_offsets_i32=zero_off,
                batch_size=B,
                q_len_per_req=1,
                is_draft_prefill=True,
            )
            # Compare against Triton fallback (forces subpage-64 read path parity!)
            import unittest.mock as _mock

            from rtp_llm.models_py.modules.ernie55.sparse_attn import (
                d_indexer_attn as _dia_mod,
            )

            with _mock.patch.object(
                _dia_mod, "can_use_dg_paged_indexer", return_value=False
            ):
                _, idx_triton, len_triton = ernie_d_paged_fp8_indexer(
                    q_fp8,
                    w_fold,
                    pos_q,
                    doc_q,
                    seq_end,
                    rem_lens,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    idx_tpb,
                    idx_eb,
                    d_pool_bf16,
                    idx_bt,
                    idx_eb * 576,
                    num_blocks,
                    idx_tpb,
                    idx_eb,
                    is_prefill=False,
                    window_size=128,
                    topk=64,
                    max_ctx_len=1024,
                    zero_offsets_i32=zero_off,
                )
            self.assertTrue(torch.equal(len_batched, len_n1))
            self.assertTrue(torch.equal(len_batched, len_triton))
            self.assertTrue(torch.equal(idx_batched, idx_n1))
            # Top-64 sets from DeepGEMM vs Triton must have >= 98% overlap (exact up to FP32 dot rounding)
            for row in range(T):
                set_dg = set(idx_batched[row, 0, :64].tolist())
                set_tr = set(idx_triton[row, 0, :64].tolist())
                self.assertGreaterEqual(len(set_dg & set_tr), 62)

            # 4. CUDA Graph capture at short context_lens (200), replay at long context_lens (512) -> proves live schedule!
            rem_live = torch.tensor(
                [200, 201, 202, 203, 180, 181, 182, 183],
                dtype=torch.int32,
                device=self.device,
            )
            out_idx_cg = torch.empty((T, 1, 256), dtype=torch.int32, device=self.device)
            out_len_cg = torch.empty((T,), dtype=torch.int32, device=self.device)
            top_rem_cg = torch.empty((T, 64), dtype=torch.int32, device=self.device)

            def _cg_step():
                bt_c, sch_c, nn_c = prepare_d_indexer_dg_paged_step(
                    idx_bt,
                    doc_q,
                    rem_live,
                    idx_eb,
                    batch_size=B,
                    q_len_per_req=q_len,
                    is_draft_prefill=False,
                    dg_bt_buf=dg_bt_buf,
                )
                return ernie_d_paged_fp8_indexer(
                    q_fp8,
                    w_fold,
                    pos_q,
                    doc_q,
                    seq_end,
                    rem_live,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    idx_tpb,
                    idx_eb,
                    d_pool_bf16,
                    idx_bt,
                    idx_eb * 576,
                    num_blocks,
                    idx_tpb,
                    idx_eb,
                    is_prefill=False,
                    window_size=128,
                    topk=64,
                    max_ctx_len=1024,
                    zero_offsets_i32=zero_off,
                    top_remote_buf=top_rem_cg,
                    out_indices_buf=out_idx_cg,
                    topk_len_buf=out_len_cg,
                    batch_size=B,
                    q_len_per_req=q_len,
                    is_draft_prefill=False,
                    dg_bt_precomputed=bt_c,
                    dg_schedule_precomputed=sch_c,
                    dg_next_n_precomputed=nn_c,
                )

            _cg_step()
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _cg_step()
            # Grow live context_lens beyond capture-time 203 -> 509..512 and replay!
            rem_live.copy_(rem_lens)
            graph.replay()
            torch.cuda.synchronize(self.device)
            self.assertTrue(
                torch.equal(out_idx_cg[:, :, : len(idx_batched[0, 0])], idx_batched)
            )

    def test_fused_prefill_meta_no_compressor_l300_cc1(self) -> None:
        from rtp_llm.models.ernie55.kv_cache import SWA_KV_TAG
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _build_fused_prefill_meta_from_lengths,
        )
        from rtp_llm.ops.compute_ops import PyAttentionInputs
        from rtp_llm.test.community.ernie55.fake_kv_cache import (
            FakeKVCache,
            FakeRequest,
        )

        args = Ernie55Args(
            n_layers=1,
            compress_ratios=[128],
            has_compressor=False,
            has_flashindexer=False,
            use_plain_rope=True,
        )
        cache = FakeKVCache(
            [(SWA_KV_TAG,)],
            kv_itemsize=2,
            num_blocks=16,
            device=self.device,
            args=args,
            stride_pad=0,
            gen_num_per_cycle=7,
        )
        req0 = FakeRequest(cache)
        req1 = FakeRequest(cache)
        req0.ensure(300)
        req1.ensure(140)
        max_bt = max(len(req0.tables[SWA_KV_TAG]), len(req1.tables[SWA_KV_TAG]), 1)
        bt = torch.tensor(
            [
                req0.tables[SWA_KV_TAG] + [0] * (max_bt - len(req0.tables[SWA_KV_TAG])),
                req1.tables[SWA_KV_TAG] + [0] * (max_bt - len(req1.tables[SWA_KV_TAG])),
            ],
            dtype=torch.int32,
        )
        a = PyAttentionInputs()
        a.is_prefill = True
        a.is_target_verify = False
        a.input_lengths = torch.tensor([300, 140], dtype=torch.int32)
        a.prefix_lengths = torch.tensor([0, 0], dtype=torch.int32)
        a.cu_seqlens = torch.tensor([0, 300, 440], dtype=torch.int32)
        a.kv_cache_kernel_block_id = bt
        a.kv_cache_kernel_block_id_device = bt.to(self.device)
        meta, k_h_pad64 = _build_fused_prefill_meta_from_lengths(
            args,
            cache,
            {SWA_KV_TAG: a},
            440,
            self.device,
            [300, 140],
            [0, 0],
        )
        torch.cuda.synchronize(self.device)
        self.assertEqual(k_h_pad64, int(args.window_size))
        self.assertEqual(meta.num_tokens, 440)
        self.assertEqual(meta.h_total_kv_rows, 440)
        assert meta.h_topk_len_i32 is not None and meta.h_indices_i32 is not None
        self.assertLessEqual(
            int(meta.h_topk_len_i32.max().item()), int(args.window_size)
        )
        self.assertLess(int(meta.h_indices_i32.max().item()), 440)
        self.assertTrue(bool((meta.h_indices_i32[299, :128] >= 0).all().item()))

    def test_fused_h_attention_standalone_no_compressor_long_b3(self) -> None:
        import math

        from rtp_llm.models_py.modules.ernie55.sparse_attn import ErnieFusedHAttention
        from rtp_llm.utils.model_weight import W

        def _mk_fp8_local(
            out_dim: int, in_dim: int, std: float
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            nb, kb = math.ceil(out_dim / 128), math.ceil(in_dim / 128)
            w = (
                torch.randn(out_dim, in_dim, device=self.device, dtype=torch.float32)
                * std
            )
            pad_w = F.pad(w, (0, kb * 128 - in_dim, 0, nb * 128 - out_dim))
            wv = pad_w.reshape(nb, 128, kb, 128)
            sf = torch.exp2(
                torch.ceil(
                    torch.log2(wv.abs().amax(dim=(1, 3)).clamp_min(1e-4) / 448.0)
                )
            )
            wq = (
                (wv / sf[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
            wq = wq.reshape(nb * 128, kb * 128)[:out_dim, :in_dim].contiguous()
            return wq, sf.float().contiguous()

        args = Ernie55Args(
            n_layers=1,
            compress_ratios=[128],
            has_compressor=False,
            has_flashindexer=False,
            use_plain_rope=True,
        )
        c, H, D, ql = args.dim, args.h_heads, args.h_head_dim, args.h_q_lora_rank
        go = args.o_groups * args.o_lora_rank
        lw = {
            W.ernie_attn_q_norm: torch.ones(
                ql, dtype=torch.bfloat16, device=self.device
            ),
            W.ernie_attn_kv_norm: torch.full(
                (D,), 0.55, dtype=torch.bfloat16, device=self.device
            ),
            W.ernie_attn_sink: torch.randn(H, device=self.device) * 0.2,
            W.ernie_vha_u: (
                torch.randn(H, args.vha_rank, device=self.device) * 0.04
            ).to(torch.bfloat16),
            W.ernie_vha_v: (
                torch.randn(H, args.vha_rank, device=self.device) * 0.04
            ).to(torch.bfloat16),
        }
        for wk, sk, o_d, i_d, sd in (
            (W.ernie_attn_q_down_w, W.ernie_attn_q_down_s, ql, c, 1.0 / math.sqrt(c)),
            (W.ernie_attn_q_up_w, W.ernie_attn_q_up_s, H * D, ql, 1.0 / math.sqrt(ql)),
            (W.ernie_attn_kv_w, W.ernie_attn_kv_s, D, c, 1.0 / math.sqrt(c)),
            (W.ernie_attn_gate_w, W.ernie_attn_gate_s, go, ql, 0.12 / math.sqrt(ql)),
            (
                W.ernie_attn_ogroup_w,
                W.ernie_attn_ogroup_s,
                go,
                (H // args.o_groups) * D,
                1.0 / math.sqrt((H // args.o_groups) * D),
            ),
            (W.ernie_attn_o_w, W.ernie_attn_o_s, c, go, 1.0 / math.sqrt(go)),
        ):
            lw[wk], lw[sk] = _mk_fp8_local(o_d, i_d, sd)
        attn = ErnieFusedHAttention(args, lw)
        T = 300
        x = (torch.randn(T, args.dim, device=self.device) * 0.2).to(torch.bfloat16)
        pos_full = torch.arange(T, dtype=torch.int32, device=self.device)
        cu_single = torch.tensor([0, T], dtype=torch.int32, device=self.device)
        out_single = attn.forward(x, pos_full, cu_single)

        pos_split = torch.cat(
            [
                torch.arange(150, dtype=torch.int32, device=self.device),
                torch.arange(150, dtype=torch.int32, device=self.device),
            ]
        )
        cu_split = torch.tensor([0, 150, 300], dtype=torch.int32, device=self.device)
        out_split = attn.forward(x, pos_split, cu_split)
        torch.cuda.synchronize(self.device)
        self.assertTrue(bool(torch.isfinite(out_single).all().item()))
        self.assertGreater(
            F.cosine_similarity(
                out_single[:150].float().reshape(1, -1),
                out_split[:150].float().reshape(1, -1),
            ).item(),
            0.9999,
        )
        self.assertLess(
            (out_single[:150].float() - out_split[:150].float()).abs().max().item(),
            2e-2,
        )

    def test_d_fp8_sparse_decode_sched_meta_cache_bounded_cc6(self) -> None:
        from rtp_llm.models_py.modules.ernie55.sparse_attn import (
            d_fp8_sparse_decode as mod,
        )

        if not mod._FLASH_MLA_FP8_AVAILABLE:
            self.skipTest("flash_mla fp8 decode kernel unavailable on this host")
        saved = dict(mod._SCHED_META_CACHE)
        mod._SCHED_META_CACHE.clear()
        try:
            for b in range(1, mod._SCHED_META_CACHE_MAX + 17):
                mod._sched_meta((b, 1, 64), 2048)
            self.assertEqual(len(mod._SCHED_META_CACHE), mod._SCHED_META_CACHE_MAX)
            self.assertNotIn(((1, 1, 64), 2048), mod._SCHED_META_CACHE)
            self.assertIn(
                ((mod._SCHED_META_CACHE_MAX + 16, 1, 64), 2048),
                mod._SCHED_META_CACHE,
            )
            mod._sched_meta((mod._SCHED_META_MAX_CACHE_ROWS + 72, 1, 64), 2048)
            self.assertEqual(len(mod._SCHED_META_CACHE), mod._SCHED_META_CACHE_MAX)
            self.assertNotIn(
                ((mod._SCHED_META_MAX_CACHE_ROWS + 72, 1, 64), 2048),
                mod._SCHED_META_CACHE,
            )
        finally:
            mod._SCHED_META_CACHE.clear()
            mod._SCHED_META_CACHE.update(saved)

    def test_d_fp8_sparse_decode_varying_topk_length_and_graph_replay(self) -> None:
        from rtp_llm.models_py.modules.ernie55.sparse_attn import (
            d_fp8_sparse_decode as mod,
        )

        if (
            not torch.cuda.is_available()
            or not mod._FLASH_MLA_FP8_AVAILABLE
            or is_sm12x(self.device)
        ):
            self.skipTest("flash_mla fp8 decode kernel unavailable on this host")
        try:
            from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd
        except ImportError:
            self.skipTest("flash_mla_sparse_fwd unavailable")

        saved = dict(mod._SCHED_META_CACHE)
        mod._SCHED_META_CACHE.clear()
        try:
            g = torch.Generator(device=self.device).manual_seed(2026)
            B, H, topk_pad = 4, 64, 2176
            num_kv = 2112
            page_size = 64
            kv_bf16 = (
                torch.randn((num_kv, 576), generator=g, device=self.device) * 0.2
            ).to(torch.bfloat16)
            kv_packed = mod.pack_d_kv_fp8(kv_bf16)
            kv_unpacked = mod.unpack_d_kv_fp8(kv_packed).unsqueeze(1).contiguous()
            q = (torch.randn((B, 1, H, 576), generator=g, device=self.device) * 0.2).to(
                torch.bfloat16
            )
            sink = torch.randn((H,), generator=g, device=self.device) * 0.1

            tl_small = torch.tensor([1, 2, 5, 6], dtype=torch.int32, device=self.device)
            tl_large = torch.tensor(
                [2049, 2050, 2055, 2056], dtype=torch.int32, device=self.device
            )

            def _mk_idx(tl: torch.Tensor) -> torch.Tensor:
                idx = torch.full(
                    (B, 1, topk_pad), -1, dtype=torch.int32, device=self.device
                )
                for b in range(B):
                    n_valid = int(tl[b].item())
                    idx[b, 0, :n_valid] = torch.arange(
                        n_valid, dtype=torch.int32, device=self.device
                    )
                return idx

            idx_small = _mk_idx(tl_small)
            idx_large = _mk_idx(tl_large)

            # 1) Consecutive eager calls with identical (B=4, q_len=1, H=64, topk=2176)
            #    must NOT reuse the narrow [1,2,5,6] FlashMLA schedule on [2049..2056].
            out_small = mod.ernie_d_fp8_sparse_decode(
                q,
                kv_packed,
                idx_small,
                page_size,
                attn_sink=sink,
                topk_length=tl_small,
                sm_scale=D_SM_SCALE,
            )
            out_large = mod.ernie_d_fp8_sparse_decode(
                q,
                kv_packed,
                idx_large,
                page_size,
                attn_sink=sink,
                topk_length=tl_large,
                sm_scale=D_SM_SCALE,
            )
            self.assertNotIn(((B, 1, H), topk_pad), mod._SCHED_META_CACHE)

            ref_small, _, _ = flash_mla_sparse_fwd(
                q=q.squeeze(1),
                kv=kv_unpacked,
                indices=idx_small,
                sm_scale=D_SM_SCALE,
                d_v=512,
                attn_sink=sink,
                topk_length=tl_small,
            )
            ref_large, _, _ = flash_mla_sparse_fwd(
                q=q.squeeze(1),
                kv=kv_unpacked,
                indices=idx_large,
                sm_scale=D_SM_SCALE,
                d_v=512,
                attn_sink=sink,
                topk_length=tl_large,
            )
            for tag, out_t, ref_t in (
                ("eager_small", out_small, ref_small),
                ("eager_large", out_large, ref_large),
            ):
                cos = F.cosine_similarity(
                    out_t.float().reshape(1, -1), ref_t.float().reshape(1, -1)
                ).item()
                self.assertGreater(cos, 0.9999, f"{tag} cos={cos:.6f}")

            # 2) Prewarmed full-width superset schedule under CUDAGraph replay must
            #    remain accurate when replayed with larger topk_length than at capture.
            mod.prewarm_sched_meta(B, 1, H, topk_pad, self.device)
            self.assertIn(((B, 1, H), topk_pad), mod._SCHED_META_CACHE)
            idx_buf = idx_small.clone()
            tl_buf = tl_small.clone()
            out_buf = torch.empty((B, H, 512), dtype=torch.bfloat16, device=self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                mod.ernie_d_fp8_sparse_decode(
                    q,
                    kv_packed,
                    idx_buf,
                    page_size,
                    attn_sink=sink,
                    topk_length=tl_buf,
                    sm_scale=D_SM_SCALE,
                    out=out_buf,
                )
            idx_buf.copy_(idx_large)
            tl_buf.copy_(tl_large)
            graph.replay()
            torch.cuda.synchronize(self.device)
            cos_cg = F.cosine_similarity(
                out_buf.float().reshape(1, -1), ref_large.float().reshape(1, -1)
            ).item()
            self.assertGreater(cos_cg, 0.9999, f"graph_replay_large cos={cos_cg:.6f}")
        finally:
            mod._SCHED_META_CACHE.clear()
            mod._SCHED_META_CACHE.update(saved)

    @torch.inference_mode()
    def test_flashindexer_h8_routing_and_paged_fallback_b4(self) -> None:
        """B-4: Verify H=8 FlashIndexer SM90 guard and paged decode Triton fallback."""
        import unittest.mock as _mock

        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia

        # Routing + SM90 H=8 guard + paged decode Triton fallback
        g = torch.Generator(device=self.device).manual_seed(8808)
        qf8 = (
            torch.randn((20, 8, 128), device=self.device, generator=g)
            .clamp(-400, 400)
            .to(torch.float8_e4m3fn)
        )
        kf8 = (
            torch.randn((1200, 128), device=self.device, generator=g)
            .clamp(-400, 400)
            .to(torch.float8_e4m3fn)
        )
        ks8 = torch.rand((1200,), device=self.device, generator=g) * 0.05
        wf8 = torch.rand((20, 8), device=self.device, generator=g)
        ks_r = torch.cat(
            [
                torch.zeros((10,), dtype=torch.int32, device=self.device),
                torch.full((10,), 600, dtype=torch.int32, device=self.device),
            ]
        )
        rl_r = torch.full((20,), 580, dtype=torch.int32, device=self.device)
        ke_r = ks_r + rl_r
        dots_ref8 = torch.einsum("mhd,nd->mhn", qf8.float(), kf8.float())
        ref8 = torch.einsum("mh,mhn->mn", wf8, torch.relu(dots_ref8)) * ks8.unsqueeze(0)

        # Mocked SM90 with H=8 must NOT hit deep_gemm.fp8_mqa_logits (which asserts H in {32,64})
        with _mock.patch.object(
            dia, "is_sm12x", return_value=False
        ), _mock.patch.object(dia, "get_sm", return_value=(9, 0)):
            out_sm90 = dia._score_mqa_logits_raw(
                qf8, kf8, ks8, wf8, ks_r, ke_r, clean_logits=True
            )
            for r in range(20):
                lo, hi = int(ks_r[r].item()), int(ke_r[r].item())
                self.assertLessEqual(
                    float((out_sm90[r, lo:hi] - ref8[r, lo:hi]).abs().max().item()),
                    1e-3,
                )

        # Paged decode Triton fallback with H=8 (BH=16 padding)
        idx_eb, idx_tpb, idx_entry_bytes = 256, 256, 132
        idx_blk_stride = idx_eb * idx_entry_bytes
        num_blks = 6
        pool_u8 = torch.zeros(
            (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
        )
        idx_pool_fp8 = pool_u8.view(torch.float8_e4m3fn)
        idx_pool_f32 = pool_u8.view(torch.float32)
        idx_bt = torch.tensor([[1, 2, 3, 0]], dtype=torch.int32, device=self.device)
        d_pool_bf16 = torch.zeros(
            (num_blks, idx_eb * 576), dtype=torch.bfloat16, device=self.device
        )
        seq_fill = 640
        q_fill = torch.randn(
            (seq_fill, 8, 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        k_fill = torch.randn(
            (seq_fill, 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        w_fill = torch.rand(
            (seq_fill, 8), dtype=torch.float32, device=self.device, generator=g
        )
        pos_fill = torch.arange(seq_fill, dtype=torch.int32, device=self.device)
        doc_fill = torch.zeros((seq_fill,), dtype=torch.int32, device=self.device)
        had_mat = dia.build_hadamard_128_bf16(self.device)
        ln_w_idx = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b_idx = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri_idx = torch.zeros(
            (seq_fill, 32, 2), dtype=torch.float32, device=self.device
        )
        freqs_ri_idx[..., 0] = 1.0
        q_fp8_fill, w_fold_fill = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_fill,
            torch.cat([k_fill, w_fill.to(torch.bfloat16)], dim=-1),
            ln_w_idx,
            ln_b_idx,
            pos_fill,
            doc_fill,
            freqs_ri_idx,
            had_mat,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_blk_stride,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            w_total_scale=1.0,
            num_idx_heads=8,
        )
        _, idx_dec8, tlen_dec8 = dia.ernie_d_paged_fp8_indexer(
            q_fp8_fill[-4:],
            w_fold_fill[-4:],
            pos_fill[-4:],
            doc_fill[-4:],
            torch.tensor([seq_fill], dtype=torch.int32, device=self.device),
            torch.clamp(pos_fill[-4:] - 127, min=0),
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_blk_stride,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            d_pool_bf16,
            idx_bt,
            idx_eb * 576,
            num_blks,
            idx_tpb,
            idx_eb,
            is_prefill=False,
            window_size=128,
            topk=64,
            max_ctx_len=640,
            zero_offsets_i32=torch.zeros((4,), dtype=torch.int32, device=self.device),
        )
        self.assertTrue(
            torch.equal(
                tlen_dec8, torch.full((4,), 192, dtype=torch.int32, device=self.device)
            )
        )
        self.assertTrue(bool((idx_dec8[:, 0, :192] >= 0).all().item()))

    @torch.inference_mode()
    def test_flashindexer_prequant_exact_parity_m6(self) -> None:
        """M-6: Verify pre-quant FlashIndexer head selection parity (fused cache + ernie_d_fp8_indexer)."""
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia

        g = torch.Generator(device=self.device).manual_seed(6060)
        had_mat = dia.build_hadamard_128_bf16(self.device)
        freqs_cis = precompute_freqs_cis(
            64, 4096, 0, 8.0e6, 1.0, 1, 32, device=self.device
        )
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()
        ln_w = (
            torch.randn((128,), dtype=torch.float32, device=self.device, generator=g)
            * 0.1
            + 1.0
        )
        ln_b = (
            torch.randn((128,), dtype=torch.float32, device=self.device, generator=g)
            * 0.05
        )
        gate_w = (
            torch.randn(
                (64, 256), dtype=torch.bfloat16, device=self.device, generator=g
            )
            * 0.05
        ).contiguous()
        gate_b = (
            torch.randn((64,), dtype=torch.float32, device=self.device, generator=g)
            * 0.02
        )

        idx_eb, idx_tpb, idx_entry_bytes = 256, 256, 132
        idx_blk_stride = idx_eb * idx_entry_bytes

        # 1. Fused LN+RoPE+Had+Quant+Cache with pre-quant FlashIndexer vs 64-head + post-quant select
        for num_tokens in (19, 2500):
            num_blks = num_tokens // idx_tpb + 4
            pool_a = torch.zeros(
                (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
            )
            pool_b = torch.zeros(
                (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
            )
            pool_konly = torch.zeros(
                (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
            )
            idx_bt = torch.arange(
                1, num_blks, dtype=torch.int32, device=self.device
            ).unsqueeze(0)

            q_idx_raw = torch.randn(
                (num_tokens, 64 * 128),
                dtype=torch.bfloat16,
                device=self.device,
                generator=g,
            )
            idx_kw_raw = torch.randn(
                (num_tokens, 128 + 64),
                dtype=torch.bfloat16,
                device=self.device,
                generator=g,
            )
            hidden_2d = torch.randn(
                (num_tokens, 256), dtype=torch.bfloat16, device=self.device, generator=g
            )
            pos_i32 = torch.arange(num_tokens, dtype=torch.int32, device=self.device)
            doc_ids_i32 = torch.zeros(
                (num_tokens,), dtype=torch.int32, device=self.device
            )

            q64, w64 = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_idx_raw,
                idx_kw_raw,
                ln_w,
                ln_b,
                pos_i32,
                doc_ids_i32,
                freqs_ri,
                had_mat,
                pool_a.view(torch.float8_e4m3fn),
                pool_a.view(torch.float32),
                idx_bt,
                idx_blk_stride,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                num_idx_heads=64,
            )
            q_post, w_post = dia.flashindexer_select_heads_fused(
                q64, w64, gate_w, gate_b, hidden_2d, topk_heads=8
            )
            q_pre, w_pre = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_idx_raw,
                idx_kw_raw,
                ln_w,
                ln_b,
                pos_i32,
                doc_ids_i32,
                freqs_ri,
                had_mat,
                pool_b.view(torch.float8_e4m3fn),
                pool_b.view(torch.float32),
                idx_bt,
                idx_blk_stride,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                num_idx_heads=64,
                flashindexer_gate_w=gate_w,
                flashindexer_bias=gate_b,
                hidden_2d=hidden_2d,
                flashindexer_topk_heads=8,
            )
            dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_idx_raw,
                idx_kw_raw,
                ln_w,
                ln_b,
                pos_i32,
                doc_ids_i32,
                freqs_ri,
                had_mat,
                pool_konly.view(torch.float8_e4m3fn),
                pool_konly.view(torch.float32),
                idx_bt,
                idx_blk_stride,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                num_idx_heads=64,
                need_q_score=False,
            )
            self.assertEqual(tuple(q_pre.shape), (num_tokens, 8, 128))
            self.assertEqual(tuple(w_pre.shape), (num_tokens, 8))
            # K-only cache write must match pre-quant K cache bit-for-bit!
            self.assertTrue(torch.equal(pool_b, pool_konly))
            if num_tokens >= 1024:
                # Both use blocked tl.dot for K and cuBLASLt for gates -> 100% BIT-EXACT!
                self.assertTrue(
                    torch.equal(q_pre.view(torch.uint8), q_post.view(torch.uint8))
                )
                self.assertTrue(torch.equal(w_pre, w_post))
                self.assertTrue(torch.equal(pool_a, pool_b))
            else:
                # Small-T baseline uses _had128_inline_1d for K; verify K close and Q/w close to ref
                q_ref, w_ref = dia.flashindexer_select_heads_ref(
                    q64, w64, gate_w, gate_b, hidden_2d, topk_heads=8
                )
                self.assertLessEqual(
                    float((q_pre.float() - q_ref.float()).abs().max().item()), 1e-4
                )
                self.assertLessEqual(float((w_pre - w_ref).abs().max().item()), 1e-4)
                # Verify K pool values agree within FP8 quantization step (1 ULP)
                k_a_fp8 = pool_a.view(torch.float8_e4m3fn)[
                    1, : num_tokens * 128
                ].float()
                k_b_fp8 = pool_b.view(torch.float8_e4m3fn)[
                    1, : num_tokens * 128
                ].float()
                cos_k = F.cosine_similarity(
                    k_a_fp8.reshape(1, -1), k_b_fp8.reshape(1, -1)
                ).item()
                self.assertGreater(cos_k, 0.99999)

            # Also verify standalone H=8 fused LN+RoPE+Had+Quant+Cache works at both T=19 and T=2500
            pool_h8 = torch.zeros(
                (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
            )
            q_h8, w_h8 = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_idx_raw[:, : 8 * 128].contiguous(),
                idx_kw_raw,
                ln_w,
                ln_b,
                pos_i32,
                doc_ids_i32,
                freqs_ri,
                had_mat,
                pool_h8.view(torch.float8_e4m3fn),
                pool_h8.view(torch.float32),
                idx_bt,
                idx_blk_stride,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                num_idx_heads=8,
            )
            self.assertEqual(tuple(q_h8.shape), (num_tokens, 8, 128))
            self.assertTrue(
                torch.equal(q_h8.view(torch.uint8), q64[:, :8, :].view(torch.uint8))
            )
            self.assertTrue(torch.equal(w_h8, w64[:, :8]))

        # 2. flashindexer_select_heads_fused parity vs ref at T=19 (Triton) and T=512 (cuBLASLt)
        for t_fi in (19, 512):
            qf_fi = (
                torch.randn((t_fi, 64, 128), device=self.device, generator=g)
                .clamp(-400, 400)
                .to(torch.float8_e4m3fn)
            )
            wf_fi = torch.rand(
                (t_fi, 64), dtype=torch.float32, device=self.device, generator=g
            )
            hid_fi = torch.randn(
                (t_fi, 256), dtype=torch.bfloat16, device=self.device, generator=g
            )
            q_f, w_f = dia.flashindexer_select_heads_fused(
                qf_fi, wf_fi, gate_w, gate_b, hid_fi, topk_heads=8
            )
            q_r, w_r = dia.flashindexer_select_heads_ref(
                qf_fi, wf_fi, gate_w, gate_b, hid_fi, topk_heads=8
            )
            self.assertTrue(torch.equal(q_f.view(torch.uint8), q_r.view(torch.uint8)))
            self.assertLessEqual(float((w_f - w_r).abs().max().item()), 1e-4)

        # 3. ernie_d_fp8_indexer pre-RoPE/Had/Quant FlashIndexer selection parity (T=512 early exit & T=2400)
        for t_idx in (512, 2400):
            q_bf16 = torch.randn(
                (t_idx, 64, 128), dtype=torch.bfloat16, device=self.device, generator=g
            )
            k_bf16 = torch.randn(
                (t_idx, 128), dtype=torch.bfloat16, device=self.device, generator=g
            )
            hw = torch.rand(
                (t_idx, 64), dtype=torch.float32, device=self.device, generator=g
            )
            hid = torch.randn(
                (t_idx, 256), dtype=torch.bfloat16, device=self.device, generator=g
            )
            pos = torch.arange(t_idx, dtype=torch.int32, device=self.device)
            cu = torch.tensor([0, t_idx], dtype=torch.int32, device=self.device)
            fc = freqs_cis[:t_idx]

            idx_pre, len_pre = dia.ernie_d_fp8_indexer(
                q_bf16,
                k_bf16,
                hw,
                pos,
                cu,
                q_freqs_cis=fc,
                k_freqs_cis=fc,
                window_size=128,
                topk=2048,
                flashindexer_gate_w=gate_w,
                flashindexer_bias=gate_b,
                hidden_2d=hid,
                flashindexer_topk_heads=8,
            )
            q_rot = dia.apply_indexer_half_split_rope_bf16(q_bf16, fc)
            q_sel_post, w_sel_post = dia.flashindexer_select_heads_fused(
                q_rot, hw, gate_w, gate_b, hid, topk_heads=8
            )
            idx_post, len_post = dia.ernie_d_fp8_indexer(
                q_sel_post,
                k_bf16,
                w_sel_post,
                pos,
                cu,
                q_freqs_cis=None,
                k_freqs_cis=fc,
                window_size=128,
                topk=2048,
            )
            self.assertTrue(torch.equal(len_pre, len_post))
            if t_idx <= 2176:
                self.assertTrue(torch.equal(idx_pre, idx_post))
            else:
                for row in (2176, 2250, 2399):
                    self.assertTrue(
                        torch.equal(idx_pre[row, 0, 2048:], idx_post[row, 0, 2048:])
                    )
                    overlap = len(
                        set(idx_pre[row, 0, :2048].tolist())
                        & set(idx_post[row, 0, :2048].tolist())
                    )
                    self.assertGreaterEqual(
                        overlap, 2040, f"row={row} overlap={overlap}"
                    )

    @torch.inference_mode()
    def test_multidoc_compressed_prefill_and_pack_phys_m6(self) -> None:
        """M-6: Verify multi-doc SM10x compressed logits + doc-relative pack_phys for H=8 and H=64."""
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia

        g = torch.Generator(device=self.device).manual_seed(9090)
        doc_lens = [600, 700, 800, 900]
        total_kv = sum(doc_lens)
        max_doc = max(doc_lens)
        n_docs = len(doc_lens)
        idx_eb, idx_tpb, idx_entry_bytes = 256, 256, 132
        idx_blk_stride = idx_eb * idx_entry_bytes
        blks_per_doc = (max_doc + idx_tpb - 1) // idx_tpb
        num_blks = n_docs * blks_per_doc + 4

        pool_u8 = torch.zeros(
            (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
        )
        idx_pool_fp8 = pool_u8.view(torch.float8_e4m3fn)
        idx_pool_f32 = pool_u8.view(torch.float32)
        d_pool_bf16 = torch.zeros(
            (num_blks, idx_eb * 576), dtype=torch.bfloat16, device=self.device
        )
        idx_bt = torch.zeros(
            (n_docs, blks_per_doc), dtype=torch.int32, device=self.device
        )
        blk_cur = 1
        for d, dl in enumerate(doc_lens):
            nb = (dl + idx_tpb - 1) // idx_tpb
            idx_bt[d, :nb] = torch.arange(
                blk_cur, blk_cur + nb, dtype=torch.int32, device=self.device
            )
            blk_cur += nb

        pos_list, doc_list, ks_list, ke_list, rl_list = [], [], [], [], []
        cu_list = [0]
        for d, dl in enumerate(doc_lens):
            p = torch.arange(dl, dtype=torch.int32, device=self.device)
            pos_list.append(p)
            doc_list.append(torch.full((dl,), d, dtype=torch.int32, device=self.device))
            ks_list.append(
                torch.full((dl,), cu_list[-1], dtype=torch.int32, device=self.device)
            )
            rl = torch.clamp(p - 127, min=0)
            rl_list.append(rl)
            ke_list.append(ks_list[-1] + rl)
            cu_list.append(cu_list[-1] + dl)

        pos_i32 = torch.cat(pos_list)
        doc_ids_i32 = torch.cat(doc_list)
        ks_i32 = torch.cat(ks_list)
        ke_i32 = torch.cat(ke_list)
        rem_lens_i32 = torch.cat(rl_list)
        cu_kv_i32 = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        req_seq_end_i32 = torch.tensor(doc_lens, dtype=torch.int32, device=self.device)

        had_mat = dia.build_hadamard_128_bf16(self.device)
        ln_w_idx = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b_idx = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri_idx = torch.zeros(
            (max_doc, 32, 2), dtype=torch.float32, device=self.device
        )
        freqs_ri_idx[..., 0] = 1.0
        k_had = torch.randn(
            (total_kv, 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        for h_idx in (8, 64):
            q_had = torch.randn(
                (total_kv, h_idx, 128),
                dtype=torch.bfloat16,
                device=self.device,
                generator=g,
            )
            w_raw = torch.rand(
                (total_kv, h_idx), dtype=torch.float32, device=self.device, generator=g
            )
            q_fp8, w_fold = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_had,
                torch.cat([k_had, w_raw.to(torch.bfloat16)], dim=-1),
                ln_w_idx,
                ln_b_idx,
                pos_i32,
                doc_ids_i32,
                freqs_ri_idx,
                had_mat,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_blk_stride,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                w_total_scale=1.0,
                num_idx_heads=h_idx,
            )
            _, phys_idx, tlen = dia.ernie_d_paged_fp8_indexer(
                q_fp8,
                w_fold,
                pos_i32,
                doc_ids_i32,
                req_seq_end_i32,
                rem_lens_i32,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_blk_stride,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                d_pool_bf16,
                idx_bt,
                idx_eb * 576,
                num_blks,
                idx_tpb,
                idx_eb,
                is_prefill=True,
                window_size=128,
                topk=512,
                total_d_kv=total_kv,
                max_seqlen_k=max_doc,
                cu_kv_i32=cu_kv_i32,
                ks_i32=ks_i32,
                ke_i32=ke_i32,
            )

            # Compare against non-compressed legacy scoring on last query of each doc
            k_flat = torch.empty(
                (total_kv, 128), dtype=torch.float8_e4m3fn, device=self.device
            )
            k_sc = torch.empty(
                (dia._align_up(total_kv, 4),), dtype=torch.float32, device=self.device
            )
            dia._ernie_d_indexer_gather_k_kernel[
                ((dia._align_up(total_kv, 4) + 31) // 32,)
            ](
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                cu_kv_i32,
                k_flat,
                k_sc,
                total_kv,
                dia._align_up(total_kv, 4),
                n_docs,
                idx_bt.stride(0),
                int(idx_bt.shape[1]),
                idx_tpb,
                idx_eb,
                idx_blk_stride,
                idx_entry_bytes,
                BLOCK_R=32,
                num_warps=4,
            )
            k_sc_v = k_sc[:total_kv]
            for d, dl in enumerate(doc_lens):
                q_row = cu_list[d + 1] - 1
                doc_start = cu_list[d]
                rem_len = dl - 128
                expected_valid = min(rem_len, 512) + 128
                self.assertEqual(int(tlen[q_row].item()), expected_valid)
                # Compute exact FP32 scores for this query over its document's remote keys
                k_doc = k_flat[doc_start : doc_start + rem_len].float()
                ks_doc = k_sc_v[doc_start : doc_start + rem_len]
                dots = torch.einsum("hd,nd->hn", q_fp8[q_row].float(), k_doc)
                sc_ref = (
                    torch.einsum("h,hn->n", w_fold[q_row], torch.relu(dots)) * ks_doc
                )
                if rem_len > 512:
                    ref_rel = torch.topk(sc_ref, k=512).indices.tolist()
                else:
                    ref_rel = list(range(rem_len))
                bt_row = idx_bt[d].tolist()
                ref_phys = set(
                    bt_row[s // idx_tpb] * idx_eb + (s % idx_tpb) for s in ref_rel
                )
                got_phys = set(phys_idx[q_row, 0, : min(rem_len, 512)].tolist())
                self.assertGreaterEqual(
                    len(ref_phys & got_phys),
                    int(len(ref_phys) * 0.99),
                    f"H={h_idx} doc={d} overlap={len(ref_phys & got_phys)}/{len(ref_phys)}",
                )
                # Verify local window slots match exactly!
                win_start = dl - 128
                ref_win = [
                    bt_row[s // idx_tpb] * idx_eb + (s % idx_tpb)
                    for s in range(win_start, dl)
                ]
                got_win = phys_idx[
                    q_row, 0, min(rem_len, 512) : expected_valid
                ].tolist()
                self.assertEqual(got_win, ref_win)

    @torch.inference_mode()
    def test_d_fp8_sparse_decode_sched_meta_bounded_and_no_leak_m6(self) -> None:
        """M-6: Verify _SCHED_META_CACHE page_block_size guard, LRU cap, and zero GPU leak."""
        from rtp_llm.models_py.modules.ernie55.sparse_attn import (
            d_fp8_sparse_decode as mod,
        )

        if (
            not torch.cuda.is_available()
            or not mod._FLASH_MLA_FP8_AVAILABLE
            or is_sm12x(self.device)
        ):
            self.skipTest("flash_mla fp8 decode kernel unavailable on this host")

        saved = dict(mod._SCHED_META_CACHE)
        mod._SCHED_META_CACHE.clear()
        try:
            g = torch.Generator(device=self.device).manual_seed(3030)
            # 1. Prewarm across > _SCHED_META_CACHE_MAX shapes -> stays strictly bounded
            for b in range(1, mod._SCHED_META_CACHE_MAX + 25):
                mod.prewarm_sched_meta(b, 1, 64, 2176, self.device, page_size=64)
            self.assertEqual(len(mod._SCHED_META_CACHE), mod._SCHED_META_CACHE_MAX)
            # Large T > _SCHED_META_MAX_CACHE_ROWS is never cached
            mod.prewarm_sched_meta(
                mod._SCHED_META_MAX_CACHE_ROWS + 32, 1, 64, 2176, self.device
            )
            self.assertEqual(len(mod._SCHED_META_CACHE), mod._SCHED_META_CACHE_MAX)

            # 2. Mismatched page_block_size in cache is rejected cleanly by _meta_compatible
            mod._SCHED_META_CACHE.clear()
            B, H, topk_pad = 4, 64, 2176
            mod.prewarm_sched_meta(B, 1, H, topk_pad, self.device, page_size=64)
            kv_bf16 = (
                torch.randn((2304, 576), generator=g, device=self.device) * 0.2
            ).to(torch.bfloat16)
            kv_packed = mod.pack_d_kv_fp8(kv_bf16)
            q = (torch.randn((B, 1, H, 576), generator=g, device=self.device) * 0.2).to(
                torch.bfloat16
            )
            idx = (
                torch.arange(2048, dtype=torch.int32, device=self.device)
                .view(1, 1, 2048)
                .expand(B, 1, -1)
                .contiguous()
            )
            idx_pad = F.pad(idx, (0, topk_pad - 2048), value=-1)
            tl = torch.full((B,), 2048, dtype=torch.int32, device=self.device)
            out_p256 = mod.ernie_d_fp8_sparse_decode(
                q, kv_packed, idx_pad, 256, topk_length=tl, sm_scale=D_SM_SCALE
            )
            self.assertTrue(bool(torch.isfinite(out_p256).all().item()))

            # 3. Repeated variable-length calls leak 0 GPU bytes after warmup
            mod._SCHED_META_CACHE.clear()
            out_buf = torch.empty((B, H, 512), dtype=torch.bfloat16, device=self.device)
            for step in range(5):
                tl_step = torch.tensor(
                    [
                        512 + step * 100,
                        600 + step * 100,
                        700 + step * 100,
                        800 + step * 100,
                    ],
                    dtype=torch.int32,
                    device=self.device,
                )
                mod.ernie_d_fp8_sparse_decode(
                    q,
                    kv_packed,
                    idx_pad,
                    64,
                    topk_length=tl_step,
                    sm_scale=D_SM_SCALE,
                    out=out_buf,
                )
            torch.cuda.synchronize(self.device)
            mem_before = torch.cuda.memory_allocated(self.device)
            for step in range(50):
                b_var = 1 + (step % 4)
                tl_v = torch.full(
                    (b_var,),
                    500 + (step * 31) % 1500,
                    dtype=torch.int32,
                    device=self.device,
                )
                mod.ernie_d_fp8_sparse_decode(
                    q[:b_var],
                    kv_packed,
                    idx_pad[:b_var],
                    64,
                    topk_length=tl_v,
                    sm_scale=D_SM_SCALE,
                    out=out_buf[:b_var],
                )
            torch.cuda.synchronize(self.device)
            mem_after = torch.cuda.memory_allocated(self.device)
            self.assertEqual(len(mod._SCHED_META_CACHE), 0)
            self.assertLessEqual(mem_after - mem_before, 4096)
        finally:
            mod._SCHED_META_CACHE.clear()
            mod._SCHED_META_CACHE.update(saved)

    @torch.inference_mode()
    def test_fused_meta_b12_dev_lens_and_pinned_h2d(self) -> None:
        """Verify B>8 dev-len and pinned H2D paths produce bit-exact metadata."""
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _build_fused_prefill_meta_from_lengths,
            build_fused_decode_meta,
        )
        from rtp_llm.ops.compute_ops import PyAttentionInputs
        from rtp_llm.test.community.ernie55.fake_kv_cache import (
            H_TAGS,
            FakeKVCache,
            FakeRequest,
        )

        args = Ernie55Args(
            n_layers=1,
            compress_ratios=[128],
            has_compressor=True,
            has_flashindexer=False,
            use_plain_rope=True,
            max_position_embeddings=4096,
        )
        cache = FakeKVCache(
            [H_TAGS],
            kv_itemsize=2,
            num_blocks=64,
            device=self.device,
            args=args,
            stride_pad=0,
            gen_num_per_cycle=1,
        )
        B = 12
        il_list = [30 + b for b in range(B)]
        pl_list = [b * 4 for b in range(B)]
        T = sum(il_list)
        reqs = [FakeRequest(cache) for _ in range(B)]
        for r, lb, pb in zip(reqs, il_list, pl_list):
            r.ensure(pb + lb)

        by_tag = {}
        for tag in H_TAGS:
            max_bt = max(len(r.tables[tag]) for r in reqs)
            bt = torch.tensor(
                [r.tables[tag] + [0] * (max_bt - len(r.tables[tag])) for r in reqs],
                dtype=torch.int32,
            )
            ai = PyAttentionInputs()
            ai.is_prefill = True
            ai.is_target_verify = False
            ai.input_lengths = torch.tensor(il_list, dtype=torch.int32)
            ai.prefix_lengths = torch.tensor(pl_list, dtype=torch.int32)
            ai.kv_cache_kernel_block_id = bt
            ai.kv_cache_kernel_block_id_device = bt.to(self.device)
            by_tag[tag] = ai

        il_dev = torch.tensor(il_list, dtype=torch.int32, device=self.device)
        pl_dev = torch.tensor(pl_list, dtype=torch.int32, device=self.device)
        meta_h2d, kh_h2d = _build_fused_prefill_meta_from_lengths(
            args, cache, by_tag, T, self.device, il_list, pl_list
        )
        meta_dev, kh_dev = _build_fused_prefill_meta_from_lengths(
            args,
            cache,
            by_tag,
            T,
            self.device,
            il_list,
            pl_list,
            il_dev_gpu=il_dev,
            pl_dev_gpu=pl_dev,
        )
        torch.cuda.synchronize(self.device)
        self.assertEqual(kh_h2d, kh_dev)
        self.assertTrue(torch.equal(meta_h2d.positions_i32, meta_dev.positions_i32))
        self.assertTrue(torch.equal(meta_h2d.doc_ids_i32, meta_dev.doc_ids_i32))
        self.assertTrue(torch.equal(meta_h2d.req_start_q_i32, meta_dev.req_start_q_i32))
        self.assertTrue(torch.equal(meta_h2d.req_len_q_i32, meta_dev.req_len_q_i32))
        self.assertTrue(torch.equal(meta_h2d.req_prefix_i32, meta_dev.req_prefix_i32))
        self.assertTrue(torch.equal(meta_h2d.req_seq_end_i32, meta_dev.req_seq_end_i32))
        assert meta_h2d.h_indices_i32 is not None and meta_dev.h_indices_i32 is not None
        assert (
            meta_h2d.h_topk_len_i32 is not None and meta_dev.h_topk_len_i32 is not None
        )
        self.assertTrue(torch.equal(meta_h2d.h_topk_len_i32, meta_dev.h_topk_len_i32))
        self.assertTrue(torch.equal(meta_h2d.h_indices_i32, meta_dev.h_indices_i32))

        # Verify ragged target-verify decode metadata at B=12 (dev_lens vs pinned H2D)
        dec_il = [1 + (b % 3) for b in range(B)]
        dec_pl = [10 + b * 5 for b in range(B)]
        dec_T = sum(dec_il)
        dec_h2d = {}
        dec_dev = {}
        dec_il_dev = torch.tensor(dec_il, dtype=torch.int32, device=self.device)
        dec_pl_dev = torch.tensor(dec_pl, dtype=torch.int32, device=self.device)

        class _DeviceAttnInputs:
            def __init__(
                self,
                base: PyAttentionInputs,
                il_dev_t: torch.Tensor,
                pl_dev_t: torch.Tensor,
            ) -> None:
                self._base = base
                self.input_lengths_device = il_dev_t
                self.prefix_lengths_device = pl_dev_t
                self.is_prefill = base.is_prefill
                self.is_target_verify = base.is_target_verify
                self.is_s_padded = base.is_s_padded
                self.input_lengths = base.input_lengths
                self.prefix_lengths = base.prefix_lengths
                self.sequence_lengths = base.sequence_lengths
                self.sequence_lengths_plus_1_device = (
                    base.sequence_lengths_plus_1_device
                )
                self.cu_seqlens = base.cu_seqlens
                self.kv_cache_kernel_block_id = base.kv_cache_kernel_block_id
                self.kv_cache_kernel_block_id_device = (
                    base.kv_cache_kernel_block_id_device
                )

        for tag in H_TAGS:
            max_bt = max(len(r.tables[tag]) for r in reqs)
            bt = torch.tensor(
                [r.tables[tag] + [0] * (max_bt - len(r.tables[tag])) for r in reqs],
                dtype=torch.int32,
            )
            a0 = PyAttentionInputs()
            a0.is_prefill = False
            a0.is_target_verify = True
            a0.input_lengths = torch.tensor(dec_il, dtype=torch.int32)
            a0.prefix_lengths = torch.tensor(dec_pl, dtype=torch.int32)
            a0.kv_cache_kernel_block_id = bt
            a0.kv_cache_kernel_block_id_device = bt.to(self.device)
            dec_h2d[tag] = a0
            dec_dev[tag] = _DeviceAttnInputs(a0, dec_il_dev, dec_pl_dev)

        dm0 = build_fused_decode_meta(args, cache, dec_h2d, dec_T, self.device)
        dm1 = build_fused_decode_meta(args, cache, dec_dev, dec_T, self.device)
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(dm0.positions_i32, dm1.positions_i32))
        self.assertTrue(torch.equal(dm0.doc_ids_i32, dm1.doc_ids_i32))
        self.assertTrue(torch.equal(dm0.req_seq_end_i32, dm1.req_seq_end_i32))
        assert dm0.h_indices_i32 is not None and dm1.h_indices_i32 is not None
        self.assertTrue(torch.equal(dm0.h_indices_i32, dm1.h_indices_i32))

    @torch.inference_mode()
    def test_cp_packed_strided_zero_copy_and_d_prequant_wiring(self) -> None:
        """Verify zero-copy CP packed views and ErnieFusedDAttention pre-quant FlashIndexer wiring."""
        import math

        from rtp_llm.models_py.modules.ernie55.sparse_attn import ErnieFusedDAttention
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _ernie_d_attn_q_kv_rope_write_kernel,
            _ernie_d_cp_write_paged_pools_kernel,
            _ernie_h_attn_comp_pool_chunk_kernel,
            _ernie_h_attn_kv_gather_kernel,
            _ernie_h_attn_kv_state_write_kernel,
            _ernie_h_attn_ring_persist_kernel,
            build_fused_prefill_meta,
        )
        from rtp_llm.ops.compute_ops import PyAttentionInputs
        from rtp_llm.test.community.ernie55.fake_kv_cache import (
            D_TAGS,
            FakeKVCache,
            FakeRequest,
        )
        from rtp_llm.utils.model_weight import W

        g = torch.Generator(device=self.device).manual_seed(4242)
        T = 260

        # 1. D-layer CP packed strided view vs contiguous + .copy_()
        q_raw = torch.randn(
            (T, 64 * 256), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_raw = torch.randn(
            (T, 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_norm = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        freqs_ri = torch.zeros((512, 64), dtype=torch.float32, device=self.device)
        freqs_ri[:, 0::2] = 1.0
        pos_i32 = torch.arange(T, dtype=torch.int32, device=self.device)
        doc_i32 = torch.zeros((T,), dtype=torch.int32, device=self.device)
        dummy_i32 = torch.zeros((4,), dtype=torch.int32, device=self.device)
        dummy_u8 = torch.zeros((1, 256 * 656), dtype=torch.uint8, device=self.device)

        q_idx_raw = torch.randn(
            (T, 64 * 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        idx_kw_raw = torch.randn(
            (T, 128 + 64), dtype=torch.bfloat16, device=self.device, generator=g
        )
        ln_w = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b = torch.zeros((128,), dtype=torch.float32, device=self.device)
        had_mat = torch.eye(128, dtype=torch.bfloat16, device=self.device)
        gate_w = (
            torch.randn(
                (64, 256), dtype=torch.bfloat16, device=self.device, generator=g
            )
            * 0.05
        )
        gate_b = torch.zeros((64,), dtype=torch.float32, device=self.device)
        hid_2d = torch.randn(
            (T, 256), dtype=torch.bfloat16, device=self.device, generator=g
        )
        idx_bt = torch.tensor([[1, 2]], dtype=torch.int32, device=self.device)
        dummy_pool_fp8 = torch.zeros(
            (3, 256 * 132), dtype=torch.uint8, device=self.device
        ).view(torch.float8_e4m3fn)
        dummy_pool_f32 = dummy_pool_fp8.view(torch.float32)

        lat_contig = torch.empty((T, 576), dtype=torch.bfloat16, device=self.device)
        q_nope_ref = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs_ref = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        k_fp8_c = torch.empty((T, 128), dtype=torch.float8_e4m3fn, device=self.device)
        k_sf_c = torch.empty((T,), dtype=torch.float32, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri,
            q_nope_ref,
            q_abs_ref,
            dummy_u8,
            dummy_i32,
            lat_contig,
            T,
            q_raw.stride(0),
            q_nope_ref.stride(0),
            kv_a_raw.stride(0),
            576,
            int(freqs_ri.shape[0]),
            0,
            0,
            256,
            256,
            576,
            1e-6,
            q_abs_ref,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=False,
            num_warps=4,
        )
        qc, wc = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_pool_fp8,
            dummy_pool_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            k_fp8_out=k_fp8_c,
            k_scale_out=k_sf_c,
            write_paged=False,
            flashindexer_gate_w=gate_w,
            flashindexer_bias=gate_b,
            hidden_2d=hid_2d,
            flashindexer_topk_heads=8,
            need_q_score=True,
        )
        packed_ref = torch.empty((T, 648), dtype=torch.bfloat16, device=self.device)
        packed_ref[:, :576].copy_(lat_contig)
        packed_ref[:, 576:640].copy_(k_fp8_c.view(torch.bfloat16))
        packed_ref[:, 640:642].copy_(k_sf_c.unsqueeze(1).view(torch.bfloat16))

        packed_zc = torch.empty((T, 648), dtype=torch.bfloat16, device=self.device)
        q_nope_zc = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs_zc = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri,
            q_nope_zc,
            q_abs_zc,
            dummy_u8,
            dummy_i32,
            packed_zc[:, :576],
            T,
            q_raw.stride(0),
            q_nope_zc.stride(0),
            kv_a_raw.stride(0),
            648,
            int(freqs_ri.shape[0]),
            0,
            0,
            256,
            256,
            576,
            1e-6,
            q_abs_zc,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=False,
            num_warps=4,
        )
        self.assertTrue(torch.equal(q_nope_zc, q_nope_ref))
        self.assertTrue(torch.equal(q_abs_zc[:, :, 512:], q_abs_ref[:, :, 512:]))
        qz, wz = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_pool_fp8,
            dummy_pool_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            k_fp8_out=packed_zc.view(torch.uint8)[:, 1152:1280].view(
                torch.float8_e4m3fn
            ),
            k_scale_out=packed_zc.view(torch.float32)[:, 320],
            write_paged=False,
            flashindexer_gate_w=gate_w,
            flashindexer_bias=gate_b,
            hidden_2d=hid_2d,
            flashindexer_topk_heads=8,
            need_q_score=True,
        )
        torch.cuda.synchronize(self.device)
        self.assertTrue(
            torch.equal(
                packed_zc[:, :642].view(torch.uint8),
                packed_ref[:, :642].view(torch.uint8),
            )
        )
        self.assertTrue(torch.equal(qz.view(torch.uint8), qc.view(torch.uint8)))
        self.assertTrue(torch.equal(wz, wc))

        d_pool_a = torch.zeros((3, 256 * 656), dtype=torch.uint8, device=self.device)
        d_pool_b = torch.zeros_like(d_pool_a)
        idx_pool_a = torch.zeros((3, 256 * 132), dtype=torch.uint8, device=self.device)
        idx_pool_b = torch.zeros_like(idx_pool_a)
        for p_src, dp, ip in (
            (packed_ref, d_pool_a, idx_pool_a),
            (packed_zc, d_pool_b, idx_pool_b),
        ):
            _ernie_d_cp_write_paged_pools_kernel[(T,)](
                p_src,
                pos_i32,
                doc_i32,
                dp,
                idx_bt,
                ip.view(torch.float8_e4m3fn),
                ip.view(torch.float32),
                idx_bt,
                T,
                p_src.stride(0),
                idx_bt.stride(0),
                2,
                256,
                256,
                256 * 656,
                idx_bt.stride(0),
                2,
                256,
                256,
                256 * 132,
                132,
                ip.view(torch.float8_e4m3fn),
                ip.view(torch.float32),
                p_src,
                FP8_PAGED=True,
                num_warps=4,
            )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(d_pool_a, d_pool_b))
        self.assertTrue(torch.equal(idx_pool_a, idx_pool_b))

        # 2. H-layer strided packed_local/packed_full view vs contiguous buffers
        kv_raw_h = torch.randn(
            (T, 512), dtype=torch.bfloat16, device=self.device, generator=g
        )
        comp_raw_h = torch.randn(
            (T, 1024), dtype=torch.bfloat16, device=self.device, generator=g
        )
        comp_ape_h = torch.randn(
            (128, 512), dtype=torch.float32, device=self.device, generator=g
        )
        kv_norm_h = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        comp_norm_h = torch.ones((512,), dtype=torch.bfloat16, device=self.device)

        h_c_kv = torch.empty((T, 512), dtype=torch.bfloat16, device=self.device)
        h_c_st = torch.empty((T, 1024), dtype=torch.float32, device=self.device)
        h_pack = torch.empty((T, 2560), dtype=torch.bfloat16, device=self.device)
        h_z_kv = h_pack[:, :512]
        h_z_st = h_pack.view(torch.float32)[:, 256:]

        bt_1 = torch.tensor([[1, 2]], dtype=torch.int32, device=self.device)
        dummy_f32 = torch.zeros(
            (3, 130 * 1024), dtype=torch.float32, device=self.device
        )
        dummy_bf = torch.zeros((3, 130 * 512), dtype=torch.bfloat16, device=self.device)
        _ernie_h_attn_kv_state_write_kernel[(T,)](
            kv_raw_h,
            kv_norm_h,
            comp_raw_h,
            comp_ape_h,
            pos_i32,
            doc_i32,
            dummy_i32,
            freqs_ri,
            h_c_kv,
            h_c_st,
            dummy_bf,
            bt_1,
            dummy_f32,
            bt_1,
            T,
            512,
            1024,
            512,
            1024,
            512,
            2,
            2,
            256,
            130,
            130 * 512,
            2,
            2,
            256,
            130,
            130 * 1024,
            1e-6,
            WRITE_POOLS_DIRECT=False,
            EMIT_STATE_OUT=True,
            HAS_COMP=True,
            num_warps=4,
        )
        _ernie_h_attn_kv_state_write_kernel[(T,)](
            kv_raw_h,
            kv_norm_h,
            comp_raw_h,
            comp_ape_h,
            pos_i32,
            doc_i32,
            dummy_i32,
            freqs_ri,
            h_z_kv,
            h_z_st,
            dummy_bf,
            bt_1,
            dummy_f32,
            bt_1,
            T,
            512,
            1024,
            2560,
            1280,
            512,
            2,
            2,
            256,
            130,
            130 * 512,
            2,
            2,
            256,
            130,
            130 * 1024,
            1e-6,
            WRITE_POOLS_DIRECT=False,
            EMIT_STATE_OUT=True,
            HAS_COMP=True,
            num_warps=4,
        )
        hca_a = torch.zeros((3, 2 * 512), dtype=torch.bfloat16, device=self.device)
        hca_b = torch.zeros_like(hca_a)
        swa_a = torch.zeros((3, 130 * 512), dtype=torch.bfloat16, device=self.device)
        swa_b = torch.zeros_like(swa_a)
        st_a = torch.zeros((3, 130 * 1024), dtype=torch.float32, device=self.device)
        st_b = torch.zeros_like(st_a)
        tbl_a = torch.zeros((T + 2, 1, 512), dtype=torch.bfloat16, device=self.device)
        tbl_b = torch.zeros_like(tbl_a)
        z1 = torch.zeros((1,), dtype=torch.int32, device=self.device)
        l1 = torch.tensor([T], dtype=torch.int32, device=self.device)
        b1 = torch.tensor([T], dtype=torch.int32, device=self.device)
        for kv_s, st_s, hca_p, swa_p, st_p, tbl_p in (
            (h_c_kv, h_c_st, hca_a, swa_a, st_a, tbl_a),
            (h_z_kv, h_z_st, hca_b, swa_b, st_b, tbl_b),
        ):
            _ernie_h_attn_comp_pool_chunk_kernel[(2, 1)](
                z1,
                z1,
                l1,
                st_s,
                comp_norm_h,
                freqs_ri,
                st_p,
                bt_1,
                hca_p,
                bt_1,
                1,
                2,
                st_s.stride(0),
                512,
                2,
                2,
                256,
                130,
                130 * 1024,
                2,
                2,
                256,
                2,
                2 * 512,
                1e-6,
                num_warps=8,
            )
            _ernie_h_attn_kv_gather_kernel[(T + 2, 1)](
                z1,
                l1,
                z1,
                l1,
                z1,
                b1,
                kv_s,
                swa_p,
                bt_1,
                hca_p,
                bt_1,
                tbl_p,
                1,
                T + 2,
                128,
                0,
                kv_s.stride(0),
                2,
                2,
                256,
                130,
                130 * 512,
                2,
                2,
                256,
                2,
                2 * 512,
                IS_FIXED_STRIDE=False,
                ROWS_PER_CTA=1,
                HAS_COMP=True,
                num_warps=4,
            )
            _ernie_h_attn_ring_persist_kernel[(T,)](
                pos_i32,
                doc_i32,
                l1,
                kv_s,
                st_s,
                swa_p,
                bt_1,
                st_p,
                bt_1,
                T,
                kv_s.stride(0),
                st_s.stride(0),
                2,
                2,
                256,
                130,
                130 * 512,
                2,
                2,
                256,
                130,
                130 * 1024,
                PERSIST_STATE_RING_SURVIVORS=False,
                HAS_COMP=True,
                num_warps=4,
            )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(hca_a, hca_b))
        self.assertTrue(torch.equal(swa_a, swa_b))
        self.assertTrue(torch.equal(st_a, st_b))
        self.assertTrue(torch.equal(tbl_a, tbl_b))

        # 3. ErnieFusedDAttention.forward_paged wires pre-quant FlashIndexer & need_q_score
        def _mk_fp8_d(
            out_dim: int, in_dim: int, std: float
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            nb, kb = math.ceil(out_dim / 128), math.ceil(in_dim / 128)
            w = (
                torch.randn(
                    out_dim,
                    in_dim,
                    device=self.device,
                    dtype=torch.float32,
                    generator=g,
                )
                * std
            )
            pad_w = F.pad(w, (0, kb * 128 - in_dim, 0, nb * 128 - out_dim))
            wv = pad_w.reshape(nb, 128, kb, 128)
            sf = torch.exp2(
                torch.ceil(
                    torch.log2(wv.abs().amax(dim=(1, 3)).clamp_min(1e-4) / 448.0)
                )
            )
            wq = (
                (wv / sf[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
            return (
                wq.reshape(nb * 128, kb * 128)[:out_dim, :in_dim].contiguous(),
                sf.float().contiguous(),
            )

        d_args = Ernie55Args(
            n_layers=1,
            dim=256,
            d_q_lora_rank=256,
            compress_ratios=[-2],
            has_compressor=False,
            has_flashindexer=True,
            flashindexer_topk_heads=8,
            use_plain_rope=True,
            max_position_embeddings=4096,
        )
        c_dim, ql = d_args.dim, d_args.d_q_lora_rank
        H_d, nope_d, rope_d, v_d = (
            d_args.d_heads,
            d_args.d_qk_nope_head_dim,
            d_args.d_qk_rope_head_dim,
            d_args.d_v_head_dim,
        )
        lw_d = {
            W.ernie_indexer_wk: (
                torch.randn(128, c_dim, device=self.device, generator=g)
                / math.sqrt(c_dim)
            ).to(torch.bfloat16),
            W.ernie_indexer_weights_proj_w: (
                torch.randn(64, c_dim, device=self.device, generator=g)
                / math.sqrt(c_dim)
            ).to(torch.bfloat16),
            W.ernie_attn_qa_norm: torch.ones(
                ql, dtype=torch.bfloat16, device=self.device
            ),
            W.ernie_attn_kva_norm: torch.ones(
                d_args.d_kv_lora_rank, dtype=torch.bfloat16, device=self.device
            ),
            W.ernie_indexer_k_norm_w: torch.ones(
                128, dtype=torch.float32, device=self.device
            ),
            W.ernie_indexer_k_norm_b: torch.zeros(
                128, dtype=torch.float32, device=self.device
            ),
            W.ernie_attn_softmax_offset: torch.zeros(
                H_d, dtype=torch.float32, device=self.device
            ),
            W.ernie_vha_u: (
                torch.randn(H_d, d_args.vha_rank, device=self.device, generator=g)
                * 0.04
            ).to(torch.bfloat16),
            W.ernie_vha_v: (
                torch.randn(H_d, d_args.vha_rank, device=self.device, generator=g)
                * 0.04
            ).to(torch.bfloat16),
            W.ernie_indexer_gate_w: (
                torch.randn(64, c_dim, device=self.device, generator=g) * 0.05
            ).to(torch.bfloat16),
            W.ernie_indexer_gate_bias: torch.zeros(
                64, dtype=torch.float32, device=self.device
            ),
        }
        for wk, sk, o_d, i_d, sd in (
            (W.ernie_attn_q_a_w, W.ernie_attn_q_a_s, ql, c_dim, 1.0 / math.sqrt(c_dim)),
            (
                W.ernie_attn_kv_a_w,
                W.ernie_attn_kv_a_s,
                d_args.d_kv_lora_rank + rope_d,
                c_dim,
                1.0 / math.sqrt(c_dim),
            ),
            (
                W.ernie_attn_q_b_w,
                W.ernie_attn_q_b_s,
                H_d * (nope_d + rope_d),
                ql,
                1.0 / math.sqrt(ql),
            ),
            (
                W.ernie_attn_gate_w,
                W.ernie_attn_gate_s,
                H_d * v_d,
                ql,
                0.12 / math.sqrt(ql),
            ),
            (
                W.ernie_indexer_wq_b_w,
                W.ernie_indexer_wq_b_s,
                64 * 128,
                ql,
                1.0 / math.sqrt(ql),
            ),
            (
                W.ernie_attn_kv_b_w,
                W.ernie_attn_kv_b_s,
                H_d * (nope_d + v_d),
                d_args.d_kv_lora_rank,
                1.0 / math.sqrt(d_args.d_kv_lora_rank),
            ),
            (
                W.ernie_attn_o_w,
                W.ernie_attn_o_s,
                c_dim,
                H_d * v_d,
                1.0 / math.sqrt(H_d * v_d),
            ),
        ):
            lw_d[wk], lw_d[sk] = _mk_fp8_d(o_d, i_d, sd)

        d_attn = ErnieFusedDAttention(d_args, lw_d)
        for L_d in (320, 2350):
            d_cache = FakeKVCache(
                [D_TAGS],
                kv_itemsize=2,
                num_blocks=16,
                device=self.device,
                args=d_args,
                stride_pad=0,
                gen_num_per_cycle=1,
            )
            req = FakeRequest(d_cache)
            req.ensure(L_d)
            by_tag_d = {}
            for tag in D_TAGS:
                bt = torch.tensor([req.tables[tag]], dtype=torch.int32)
                ai = PyAttentionInputs()
                ai.is_prefill = True
                ai.is_target_verify = False
                ai.input_lengths = torch.tensor([L_d], dtype=torch.int32)
                ai.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                ai.kv_cache_kernel_block_id = bt
                ai.kv_cache_kernel_block_id_device = bt.to(self.device)
                by_tag_d[tag] = ai
            meta_d = build_fused_prefill_meta(
                d_args, d_cache, by_tag_d, L_d, self.device
            )
            x_d = (torch.randn(L_d, c_dim, device=self.device, generator=g) * 0.2).to(
                torch.bfloat16
            )
            pos_d = torch.arange(L_d, dtype=torch.int32, device=self.device)
            cu_d = torch.tensor([0, L_d], dtype=torch.int32, device=self.device)
            out_standalone = d_attn.forward(x_d, pos_d, cu_d)
            with patch.object(
                dia,
                "flashindexer_select_heads_fused",
                wraps=dia.flashindexer_select_heads_fused,
            ) as mock_post:
                out_paged = d_attn.forward_paged(x_d, 0, d_cache, meta_d)
                # Pre-quant selection avoids any post-quant select in ernie_d_paged_fp8_indexer
                self.assertEqual(mock_post.call_count, 0)
            torch.cuda.synchronize(self.device)
            cos_d = F.cosine_similarity(
                out_paged.float().reshape(1, -1), out_standalone.float().reshape(1, -1)
            ).item()
            self.assertGreater(
                cos_d, 0.9999, f"L={L_d} pre-quant paged vs standalone cos={cos_d:.6f}"
            )

    @torch.inference_mode()
    def test_fp8_kv_prefill_upconvert_and_decode_chunk(self) -> None:
        """Verify FP8-KV prefill gathers+upconverts to BF16 and >4K 3D decode chunks cleanly."""
        from unittest import mock as _mock

        from rtp_llm.models_py.modules.ernie55.sparse_attn import (
            d_fp8_sparse_decode as dfsd,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia

        g = torch.Generator(device=self.device).manual_seed(7777)
        idx_eb, idx_tpb, idx_entry_bytes = 256, 256, 132
        idx_blk_stride = idx_eb * idx_entry_bytes
        seq_len = 640
        num_blks = 6

        pool_u8 = torch.zeros(
            (num_blks, idx_blk_stride), dtype=torch.uint8, device=self.device
        )
        idx_pool_fp8 = pool_u8.view(torch.float8_e4m3fn)
        idx_pool_f32 = pool_u8.view(torch.float32)
        idx_bt = torch.tensor([[1, 2, 3, 0]], dtype=torch.int32, device=self.device)

        q_fill = torch.randn(
            (seq_len, 64, 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        k_fill = torch.randn(
            (seq_len, 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        w_fill = torch.rand(
            (seq_len, 64), dtype=torch.float32, device=self.device, generator=g
        )
        pos_fill = torch.arange(seq_len, dtype=torch.int32, device=self.device)
        doc_fill = torch.zeros((seq_len,), dtype=torch.int32, device=self.device)
        had_mat = dia.build_hadamard_128_bf16(self.device)
        ln_w_idx = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b_idx = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri_idx = torch.zeros(
            (seq_len, 32, 2), dtype=torch.float32, device=self.device
        )
        freqs_ri_idx[..., 0] = 1.0
        q_fp8_fill, w_fold_fill = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_fill,
            torch.cat([k_fill, w_fill.to(torch.bfloat16)], dim=-1),
            ln_w_idx,
            ln_b_idx,
            pos_fill,
            doc_fill,
            freqs_ri_idx,
            had_mat,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_blk_stride,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            w_total_scale=1.0,
            num_idx_heads=64,
        )

        # Build packed 656B FP8 D-KV pool matching [num_blks, 256, 656]
        raw_latent = torch.randn(
            (seq_len, 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        packed = dfsd.pack_d_kv_fp8(raw_latent)
        expected_bf16 = dfsd.unpack_d_kv_fp8(packed)
        d_blk_stride = idx_eb * 656
        d_pool_u8 = torch.zeros(
            (num_blks, d_blk_stride), dtype=torch.uint8, device=self.device
        )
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
            q_fp8_fill,
            w_fold_fill,
            pos_fill,
            doc_fill,
            torch.tensor([seq_len], dtype=torch.int32, device=self.device),
            rem_lens,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_blk_stride,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            d_pool_u8,
            idx_bt,
            d_blk_stride,
            num_blks,
            idx_tpb,
            idx_eb,
            is_prefill=True,
            window_size=128,
            topk=256,
            total_d_kv=seq_len,
            max_seqlen_k=seq_len,
            cu_kv_i32=cu_kv,
            ks_i32=ks,
            ke_i32=ke,
        )
        self.assertEqual(d_kv_cuda.dtype, torch.bfloat16)
        self.assertEqual(tuple(d_kv_cuda.shape), (seq_len, 1, 576))
        self.assertLess(
            float((d_kv_cuda[:, 0, :] - expected_bf16).abs().max().item()), 1e-6
        )
        # Prefill upconvert emits flat 0..seq_len-1 token indices (TRANSLATE_TO_PHYS=False)
        last_valid = int(tlen_cuda[-1].item())
        self.assertEqual(last_valid, 256 + 128)
        self.assertEqual(
            idx_cuda[-1, 0, 256:last_valid].tolist(),
            list(range(seq_len - 128, seq_len)),
        )

        # 1b. Prefill Triton fallback (d_bt.stride(1)==2 != 1 forces non-CUDA upconvert path)
        d_bt_strided = idx_bt.repeat_interleave(2, dim=1)[:, ::2]
        self.assertEqual(d_bt_strided.stride(1), 2)
        d_kv_tri, idx_tri, tlen_tri = dia.ernie_d_paged_fp8_indexer(
            q_fp8_fill,
            w_fold_fill,
            pos_fill,
            doc_fill,
            torch.tensor([seq_len], dtype=torch.int32, device=self.device),
            rem_lens,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_blk_stride,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            d_pool_u8,
            d_bt_strided,
            d_blk_stride,
            num_blks,
            idx_tpb,
            idx_eb,
            is_prefill=True,
            window_size=128,
            topk=256,
            total_d_kv=seq_len,
            max_seqlen_k=seq_len,
            cu_kv_i32=cu_kv,
            ks_i32=ks,
            ke_i32=ke,
        )
        self.assertTrue(torch.equal(d_kv_tri, d_kv_cuda))
        self.assertTrue(torch.equal(tlen_tri, tlen_cuda))
        self.assertTrue(torch.equal(idx_tri, idx_cuda))

        # 2. Defensive >4096 3D chunking in ernie_d_fp8_sparse_decode
        seen_b: list[int] = []

        def _fake_with_kvcache(**kw):
            qb = kw["q"]
            seen_b.append(int(qb.shape[0]))
            return (
                torch.ones(
                    (qb.shape[0], qb.shape[1], qb.shape[2], 512),
                    dtype=qb.dtype,
                    device=qb.device,
                ),
                None,
            )

        big_q = torch.zeros((4200, 64, 576), dtype=torch.bfloat16, device=self.device)
        big_kv = torch.zeros((4, 64, 656), dtype=torch.uint8, device=self.device)
        big_idx = torch.zeros((4200, 1, 64), dtype=torch.int32, device=self.device)
        big_tlen = torch.full((4200,), 64, dtype=torch.int32, device=self.device)
        with _mock.patch.object(
            dfsd, "_FLASH_MLA_FP8_AVAILABLE", True
        ), _mock.patch.object(
            dfsd, "flash_mla_with_kvcache", side_effect=_fake_with_kvcache, create=True
        ), _mock.patch.object(
            dfsd, "get_mla_metadata", return_value=(object(), None), create=True
        ), _mock.patch.object(
            dfsd, "is_sm12x", return_value=False
        ):
            chunk_out = dfsd.ernie_d_fp8_sparse_decode(
                big_q, big_kv, big_idx, 64, topk_length=big_tlen
            )
        self.assertEqual(seen_b, [4096, 104])
        self.assertEqual(tuple(chunk_out.shape), (4200, 64, 512))

    @torch.inference_mode()
    def test_sm103_comp_pool_aot_sched_cache_cu_diff_and_topk_v3(self) -> None:
        """Verify AOT C++ comp_pool_chunk vs Triton, step sched_meta reuse, cu_diff/pack kernels, and topk_v3."""
        from unittest import mock as _mock

        from rtp_llm.models_py.modules.ernie55.sparse_attn import (
            d_fp8_sparse_decode as dfsd,
        )
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia
        from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_attn_ops as fao
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        g = torch.Generator(device=self.device).manual_seed(9101)

        # 1. AOT C++ H compressor pool chunk vs Triton chunk kernel (B=8, jb=1 & jb=4)
        for jb in (1, 4):
            B = 8
            req_len = jb * 128
            T = B * req_len
            state_write = torch.randn(
                (T, 1024), dtype=torch.float32, device=self.device, generator=g
            )
            comp_norm_w = (
                torch.randn(
                    (512,), dtype=torch.bfloat16, device=self.device, generator=g
                )
                * 0.5
                + 1.0
            )
            theta = (
                torch.arange(0, 32, device=self.device, dtype=torch.float32) * 0.01
                + 0.001
            )
            steps = torch.arange(0, 1024, device=self.device, dtype=torch.float32)
            freqs_ri = torch.view_as_real(
                torch.polar(
                    torch.ones((1024, 32), device=self.device),
                    torch.outer(steps, theta),
                )
            ).contiguous()
            req_start_q = (
                torch.arange(B, dtype=torch.int32, device=self.device) * req_len
            )
            req_prefix = torch.zeros((B,), dtype=torch.int32, device=self.device)
            req_seq_end = torch.full(
                (B,), req_len, dtype=torch.int32, device=self.device
            )

            st_tpb, st_eb, st_stride_f32 = 256, 130, 130 * 1024
            hca_tpb, hca_eb, hca_stride_bf16 = 256, 2, 2 * 512
            num_st_blks = B * 2 + 2
            num_hca_blks = B * 3 + 2
            st_bt = (
                torch.arange(B * 2, dtype=torch.int32, device=self.device) + 1
            ).view(B, 2)
            hca_bt = (
                torch.arange(B * 3, dtype=torch.int32, device=self.device) + 1
            ).view(B, 3)
            st_base = torch.randn(
                (num_st_blks, st_stride_f32),
                dtype=torch.float32,
                device=self.device,
                generator=g,
            )
            st_1 = st_base.clone()
            st_2 = st_base.clone()
            hca_1 = torch.zeros(
                (num_hca_blks, hca_stride_bf16),
                dtype=torch.bfloat16,
                device=self.device,
            )
            hca_2 = torch.zeros_like(hca_1)

            fao._ernie_h_attn_comp_pool_chunk_kernel[(jb, B)](
                req_start_q,
                req_prefix,
                req_seq_end,
                state_write,
                comp_norm_w,
                freqs_ri,
                st_1,
                st_bt,
                hca_1,
                hca_bt,
                B,
                jb,
                state_write.stride(0),
                int(freqs_ri.shape[0]),
                st_bt.stride(0),
                int(st_bt.shape[1]),
                st_tpb,
                st_eb,
                st_stride_f32,
                hca_bt.stride(0),
                int(hca_bt.shape[1]),
                hca_tpb,
                hca_eb,
                hca_stride_bf16,
                1e-6,
                num_warps=8,
            )
            if fao._CPP_H_COMP_POOL_CHUNK is not None:
                ok_cpp = fao._CPP_H_COMP_POOL_CHUNK(
                    req_start_q,
                    req_prefix,
                    req_seq_end,
                    state_write,
                    comp_norm_w,
                    freqs_ri,
                    st_2,
                    st_bt,
                    hca_2,
                    hca_bt,
                    B,
                    jb,
                    st_tpb,
                    st_eb,
                    st_stride_f32,
                    hca_tpb,
                    hca_eb,
                    hca_stride_bf16,
                    1e-6,
                )
                self.assertTrue(ok_cpp, f"AOT comp_pool_chunk returned False jb={jb}")
                torch.testing.assert_close(
                    hca_2.float(), hca_1.float(), rtol=8e-3, atol=4e-3
                )
                self.assertTrue(
                    torch.equal(st_1, st_2), f"AOT comp_pool st_pool mismatch jb={jb}"
                )

        # 2. Per-step FlashMLASchedMeta reuse across D-layers + step reset
        q_dec = torch.zeros((8, 64, 576), dtype=torch.bfloat16, device=self.device)
        kv_dec = torch.zeros((4, 64, 656), dtype=torch.uint8, device=self.device)
        idx_dec = torch.zeros((8, 1, 64), dtype=torch.int32, device=self.device)
        tlen_dec = torch.full((8,), 64, dtype=torch.int32, device=self.device)
        sched_cache = {}
        get_meta_calls = 0

        def _fake_get_meta(*_a, **_kw):
            nonlocal get_meta_calls
            get_meta_calls += 1
            return (
                torch.tensor([get_meta_calls], dtype=torch.int32, device=self.device),
                None,
            )

        def _fake_with_kv(**kw):
            return (
                torch.ones(
                    (kw["q"].shape[0], kw["q"].shape[1], kw["q"].shape[2], 512),
                    dtype=kw["q"].dtype,
                    device=self.device,
                ),
                None,
            )

        with _mock.patch.object(
            dfsd, "_FLASH_MLA_FP8_AVAILABLE", True
        ), _mock.patch.object(
            dfsd, "get_mla_metadata", side_effect=_fake_get_meta, create=True
        ), _mock.patch.object(
            dfsd, "flash_mla_with_kvcache", side_effect=_fake_with_kv, create=True
        ), _mock.patch.object(
            dfsd, "is_sm12x", return_value=False
        ):
            for _ in range(6):
                _ = dfsd.ernie_d_fp8_sparse_decode(
                    q_dec,
                    kv_dec,
                    idx_dec,
                    64,
                    topk_length=tlen_dec,
                    step_sched_cache=sched_cache,
                    step_sched_tag=(128, 2048),
                )
        self.assertEqual(get_meta_calls, 1)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=self.device)
        dummy_meta = fao.ErnieAttnStepMeta(
            is_prefill=False,
            is_target_verify=False,
            is_cuda_graph=False,
            batch_size=0,
            num_tokens=0,
            q_len_per_req=0,
            max_pos_hint=1,
            positions_i32=empty_i32,
            doc_ids_i32=empty_i32,
            req_start_q_i32=empty_i32,
            req_len_q_i32=empty_i32,
            req_prefix_i32=empty_i32,
            req_seq_end_i32=empty_i32,
            block_tables={},
            d_mla_sched_cache=sched_cache,
        )
        fao.clear_d_indexer_step_meta(dummy_meta)
        self.assertIsNone(dummy_meta.d_mla_sched_cache)

        # 3. Triton _indexer_cu_diff_i32_kernel + pack_to_row_start USE_KE_DIFF parity
        cu = torch.tensor([0, 13, 47, 128, 300], dtype=torch.int32, device=self.device)
        out_diff = torch.empty((4,), dtype=torch.int32, device=self.device)
        dia._indexer_cu_diff_i32_kernel[(1,)](cu, out_diff, 4, BLOCK=128, num_warps=2)
        self.assertEqual(out_diff.tolist(), [13, 34, 81, 172])

        packed_test = torch.full((4, 16), -9.0, dtype=torch.float32, device=self.device)
        raw_logits = torch.arange(4 * 32, dtype=torch.float32, device=self.device).view(
            4, 32
        )
        ks_t = torch.tensor([2, 0, 10, 5], dtype=torch.int32, device=self.device)
        ke_t = torch.tensor([10, 0, 30, 8], dtype=torch.int32, device=self.device)
        dia._indexer_pack_ragged_logits_kernel[(4, 1)](
            raw_logits,
            ks_t,
            ke_t,
            packed_test,
            4,
            32,
            raw_logits.stride(0),
            packed_test.stride(0),
            16,
            USE_KE_DIFF=True,
            BLOCK_N=256,
            num_warps=4,
        )
        self.assertEqual(packed_test[0, :8].tolist(), list(range(2, 10)))
        self.assertEqual(packed_test[2, :16].tolist(), list(range(74, 90)))
        self.assertEqual(packed_test[3, :3].tolist(), list(range(101, 104)))

        # 4. SM10x topk_v3 parity across C8/C4/C2 batch regimes, unaligned offset, and high-tie fallback
        if dia._can_use_sm10x_topk_v3(self.device):
            ws = dia._get_sm10x_topk_v3_workspace(self.device)
            configs = [
                (8, 65537, 1, "randn_ties"),
                (8, 65536, 0, "randn"),
                (32, 65536, 0, "randn"),
                (48, 65536, 0, "randn"),
                (16, 131072, 0, "randn"),
                (48, 131072, 0, "randn"),
                (8, 65536, 0, "all_equal"),
            ]
            for batch, seq_len, offset, mode in configs:
                if mode == "all_equal":
                    buf = torch.full(
                        (batch, seq_len + offset),
                        1.5,
                        dtype=torch.float32,
                        device=self.device,
                    )
                else:
                    buf = torch.randn(
                        (batch, seq_len + offset),
                        dtype=torch.bfloat16,
                        device=self.device,
                        generator=g,
                    ).float()
                    if mode == "randn_ties":
                        buf[0, offset : offset + min(seq_len, 51000) : 17] = 2.5
                scores = buf[:, offset:]
                lens = torch.full(
                    (batch,), seq_len, dtype=torch.int32, device=self.device
                )
                if batch > 1:
                    lens[1] = 1024
                out_idx = torch.empty(
                    (batch, 2048), dtype=torch.int32, device=self.device
                )
                rtp_llm_ops.topk_v3(scores, lens, out_idx, ws, 2048, seq_len)
                for b in range(batch):
                    valid_l = int(lens[b].item())
                    got = out_idx[b]
                    if valid_l <= 2048:
                        self.assertEqual(got[:valid_l].tolist(), list(range(valid_l)))
                        self.assertTrue((got[valid_l:] == -1).all().item())
                    else:
                        self.assertTrue(((got >= 0) & (got < valid_l)).all().item())
                        self.assertEqual(int(torch.unique(got).numel()), 2048)
                        cand_vals = torch.sort(
                            scores[b, :valid_l].index_select(0, got.long())
                        )[0]
                        ref_vals = torch.sort(
                            torch.topk(scores[b, :valid_l], 2048).values
                        )[0]
                        self.assertTrue(
                            torch.equal(cand_vals, ref_vals),
                            f"topk_v3 mismatch B={batch} S={seq_len} off={offset} mode={mode} row={b}",
                        )

    def test_flashmla_disables_persisting_l2_by_default(self) -> None:
        """ERNIE-5.5 sparse attention must not lock L2 persisting cache by default."""
        if (
            not torch.cuda.is_available()
            or is_sm12x(self.device)
            or is_sm90(self.device)
        ):
            return
        import ctypes
        import os

        from rtp_llm.models_py.modules.dsv41.fp8.attention import (
            _configure_flash_mla_l2_persist,
        )

        cudart = ctypes.CDLL("libcudart.so")
        limit_id = 6  # cudaLimitPersistingL2CacheSize
        limit_before = ctypes.c_size_t(0)
        self.assertEqual(
            cudart.cudaDeviceGetLimit(ctypes.byref(limit_before), limit_id), 0
        )

        _configure_flash_mla_l2_persist.cache_clear()
        self.addCleanup(_configure_flash_mla_l2_persist.cache_clear)
        self.addCleanup(lambda: cudart.cudaDeviceSetLimit(limit_id, limit_before.value))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLASH_MLA_NO_L2_PERSIST", None)
            q_d = torch.randn((32, 64, 576), device=self.device, dtype=torch.bfloat16)
            kv_d = torch.randn(
                (65536, 1, 576), device=self.device, dtype=torch.bfloat16
            )
            idx_d = (
                (torch.arange(2048, device=self.device, dtype=torch.int32) * 31)
                .view(1, 1, 2048)
                .expand(32, 1, 2048)
                .contiguous()
            )
            sink_d = torch.full((64,), -10.0, device=self.device, dtype=torch.float32)
            topk_d = torch.full((32,), 2048, device=self.device, dtype=torch.int32)
            _ = ernie_d_sparse_attn(q_d, kv_d, idx_d, sink_d, topk_d)
            torch.cuda.synchronize(self.device)
            self.assertEqual(os.environ.get("FLASH_MLA_NO_L2_PERSIST"), "1")

            limit_after = ctypes.c_size_t(0)
            self.assertEqual(
                cudart.cudaDeviceGetLimit(ctypes.byref(limit_after), limit_id), 0
            )
            self.assertLessEqual(limit_after.value, limit_before.value)

    def test_gather_k_batched_ragged_multidoc_and_subpage64(self) -> None:
        """Verify BLOCK_R=32 _ernie_d_indexer_gather_k_kernel across ragged docs,
        subpage-64 block-split layout, idx_ratio>1, unaligned tails, and zero phys blocks.
        """
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia

        g = torch.Generator(device=self.device).manual_seed(777)
        entry_bytes = 132
        for idx_eb, idx_ratio, doc_lens in (
            (128, 1, [300]),
            (128, 1, [37, 131, 64, 290, 5]),
            (32, 2, [19, 129, 77]),
        ):
            idx_tpb = idx_eb * idx_ratio
            num_docs = len(doc_lens)
            cu_list = [0]
            for l in doc_lens:
                cu_list.append(cu_list[-1] + l)
            cu_kv = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
            total_kv = cu_list[-1]
            aligned_kv = ((total_kv + 3) // 4) * 4
            max_blks = max((l + idx_tpb - 1) // idx_tpb for l in doc_lens)
            # Reserve block 0 (null) + allocate shuffled physical blocks; leave one slot 0.
            total_pool_blks = num_docs * max_blks + 2
            sp_eb = 64 if (idx_eb >= 64 and idx_eb % 64 == 0) else idx_eb
            num_sp = (idx_eb + sp_eb - 1) // sp_eb
            blk_stride = num_sp * (
                64 * entry_bytes if sp_eb == 64 else sp_eb * entry_bytes
            )
            pool_u8 = torch.zeros(
                (total_pool_blks * blk_stride,), dtype=torch.uint8, device=self.device
            )
            pool_fp8 = pool_u8.view(torch.float8_e4m3fn)
            pool_f32 = pool_u8.view(torch.float32)

            bt = torch.zeros(
                (num_docs, max_blks), dtype=torch.int32, device=self.device
            )
            perm = (
                torch.randperm(total_pool_blks - 1, device=self.device, generator=g) + 1
            )
            cur_p = 0
            ref_k = torch.zeros(
                (total_kv, 128), dtype=torch.float8_e4m3fn, device=self.device
            )
            ref_s = torch.zeros((aligned_kv,), dtype=torch.float32, device=self.device)

            for d_i, dl in enumerate(doc_lens):
                n_b = (dl + idx_tpb - 1) // idx_tpb
                for c in range(n_b):
                    if d_i == 1 and c == 1 and n_b > 1:
                        pb = 0  # exercise phys_blk == 0 zero-fill mid-batch
                    else:
                        pb = int(perm[cur_p].item())
                        cur_p += 1
                    bt[d_i, c] = pb
                    if pb > 0:
                        for e in range(idx_eb):
                            sp_i = e // sp_eb
                            sp_e = e % sp_eb
                            sp_base = pb * blk_stride + sp_i * (64 * 132)
                            vb = sp_base + sp_e * 128
                            sb = sp_base + sp_eb * 128 + sp_e * 4
                            vals = (
                                torch.randn((128,), device=self.device, generator=g)
                                * 0.5
                            ).to(torch.float8_e4m3fn)
                            sc = float(
                                torch.rand((1,), device=self.device, generator=g).item()
                                + 0.1
                            )
                            pool_fp8[vb : vb + 128].copy_(vals)
                            pool_f32[sb >> 2] = sc

                for s_rel in range(dl):
                    col = s_rel // idx_tpb
                    ent = (s_rel % idx_tpb) // idx_ratio
                    pb = int(bt[d_i, col].item())
                    if pb > 0:
                        sp_i = ent // sp_eb
                        sp_e = ent % sp_eb
                        sp_base = pb * blk_stride + sp_i * (64 * 132)
                        vb = sp_base + sp_e * 128
                        sb = sp_base + sp_eb * 128 + sp_e * 4
                        ref_k[cu_list[d_i] + s_rel].copy_(pool_fp8[vb : vb + 128])
                        ref_s[cu_list[d_i] + s_rel] = pool_f32[sb >> 2]

            got_k = torch.empty(
                (total_kv, 128), dtype=torch.float8_e4m3fn, device=self.device
            )
            got_s = torch.full(
                (aligned_kv,), -1.0, dtype=torch.float32, device=self.device
            )
            grid = ((aligned_kv + 31) // 32,)
            dia._ernie_d_indexer_gather_k_kernel[grid](
                pool_fp8,
                pool_f32,
                bt,
                cu_kv,
                got_k,
                got_s,
                total_kv,
                aligned_kv,
                num_docs,
                bt.stride(0),
                max_blks,
                idx_tpb,
                idx_eb,
                blk_stride,
                entry_bytes,
                SINGLE_DOC=(num_docs == 1),
                num_warps=4,
            )
            torch.cuda.synchronize(self.device)
            self.assertTrue(
                torch.equal(got_k.view(torch.uint8), ref_k.view(torch.uint8)),
                f"gather_k fp8 mismatch eb={idx_eb} ratio={idx_ratio} docs={doc_lens}",
            )
            self.assertTrue(
                torch.equal(got_s, ref_s),
                f"gather_k scale mismatch eb={idx_eb} ratio={idx_ratio} docs={doc_lens}",
            )

    @torch.inference_mode()
    def test_splitkv_sparse_attn_generalized_parity_and_perf(self) -> None:
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia
        from rtp_llm.models_py.utils.flash_mla_legacy import flash_mla_sparse_fwd

        g = torch.Generator(device=self.device)
        g.manual_seed(20261127)
        num_kv = 4096
        kv_pool = (
            torch.randn(
                (num_kv, 1, 576), dtype=torch.float32, device=self.device, generator=g
            )
            * 0.1
        ).to(torch.bfloat16)
        sink_vec = torch.linspace(
            -2.0, 2.0, 64, device=self.device, dtype=torch.float32
        )

        # Cover odd/prime T, prime/aligned k_width, ragged topk_len (including 0), and sink variants.
        cases = [
            (1, 2176, [2176], True),
            (3, 2176, [0, 129, 2176], True),
            (5, 640, [64, 128, 192, 513, 640], True),
            (7, 704, [1, 130, 384, 512, 640, 700, 704], False),
            (13, 1152, [64 + (i * 89) % 1088 for i in range(13)], True),
            (16, 2176, [128 + (i * 131) % 2049 for i in range(16)], True),
            (29, 640, [100 + (i * 23) % 541 for i in range(29)], True),
        ]
        for T, k_pad, len_list, use_sink in cases:
            q_bf16 = (
                torch.randn(
                    (T, 64, 576), dtype=torch.float32, device=self.device, generator=g
                )
                * 0.5
            ).to(torch.bfloat16)
            indices = torch.full(
                (T, 1, k_pad), -1, dtype=torch.int32, device=self.device
            )
            for row, valid_k in enumerate(len_list):
                if valid_k > 0:
                    indices[row, 0, :valid_k] = torch.randint(
                        0,
                        num_kv,
                        (valid_k,),
                        dtype=torch.int32,
                        device=self.device,
                        generator=g,
                    )
            topk_len = torch.tensor(len_list, dtype=torch.int32, device=self.device)
            sink_in = sink_vec if use_sink else None

            ref_out, _, _ = flash_mla_sparse_fwd(
                q=q_bf16,
                kv=kv_pool,
                indices=indices,
                sm_scale=dia.D_SM_SCALE,
                d_v=512,
                attn_sink=sink_in,
                topk_length=topk_len,
            )
            cand_out = dia._run_flash_mla_sparse_fwd_maybe_splitkv(
                q_bf16,
                kv_pool,
                indices,
                dia.D_SM_SCALE,
                sink_in,
                topk_len,
            )
            diff = float((cand_out.float() - ref_out.float()).abs().max().item())
            ns_sel, chunk_sel = dia._choose_sparse_split_kv(T, k_pad, self.device)
            print(
                f"[SplitKV parity T={T} k_pad={k_pad} ns={ns_sel} chunk={chunk_sel} sink={use_sink}] max_diff={diff:.6e}"
            )
            self.assertLessEqual(diff, 2e-3)

        # Inf sink edge case: +inf => zeros, -inf => standard un-sunk output.
        q_inf = (
            torch.randn(
                (3, 64, 576), dtype=torch.float32, device=self.device, generator=g
            )
            * 0.5
        ).to(torch.bfloat16)
        idx_inf = torch.randint(
            0, num_kv, (3, 1, 640), dtype=torch.int32, device=self.device, generator=g
        )
        tlen_inf = torch.tensor([640, 257, 0], dtype=torch.int32, device=self.device)
        sink_inf = torch.zeros((64,), dtype=torch.float32, device=self.device)
        sink_inf[:32] = float("inf")
        sink_inf[32:] = float("-inf")
        ref_inf, _, _ = flash_mla_sparse_fwd(
            q_inf,
            kv_pool,
            idx_inf,
            dia.D_SM_SCALE,
            d_v=512,
            attn_sink=sink_inf,
            topk_length=tlen_inf,
        )
        cand_inf = dia._run_flash_mla_sparse_fwd_maybe_splitkv(
            q_inf, kv_pool, idx_inf, dia.D_SM_SCALE, sink_inf, tlen_inf
        )
        self.assertTrue((cand_inf[:, :32, :] == 0).all().item())
        self.assertLessEqual(
            float((cand_inf.float() - ref_inf.float()).abs().max().item()), 2e-3
        )

        # CUDA Graph capture + replay parity for Split-KV sparse attention.
        q_cg = torch.randn((8, 64, 576), dtype=torch.bfloat16, device=self.device)
        idx_cg = torch.randint(
            0, num_kv, (8, 1, 2176), dtype=torch.int32, device=self.device
        )
        tlen_cg = torch.full((8,), 2176, dtype=torch.int32, device=self.device)
        _ = dia._run_flash_mla_sparse_fwd_maybe_splitkv(
            q_cg, kv_pool, idx_cg, dia.D_SM_SCALE, sink_vec, tlen_cg
        )
        torch.cuda.synchronize(self.device)
        g_sp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sp):
            cg_sp_out = dia._run_flash_mla_sparse_fwd_maybe_splitkv(
                q_cg, kv_pool, idx_cg, dia.D_SM_SCALE, sink_vec, tlen_cg
            )
        q_cg.copy_(torch.randn_like(q_cg))
        g_sp.replay()
        torch.cuda.synchronize(self.device)
        ref_sp_out, _, _ = flash_mla_sparse_fwd(
            q_cg,
            kv_pool,
            idx_cg,
            dia.D_SM_SCALE,
            d_v=512,
            attn_sink=sink_vec,
            topk_length=tlen_cg,
        )
        self.assertLessEqual(
            float((cg_sp_out.float() - ref_sp_out.float()).abs().max().item()), 2e-3
        )
        g_sp.reset()

    def test_h_comp_pool_write_and_kv_gather_cg_parity(self):
        """Parity & CUDA-Graph check for AOT C++ ernie55_h_comp_pool_write & kv_gather."""
        from rtp_llm.models_py.modules.ernie55.sparse_attn import fused_attn_ops as fao

        self.assertIsNotNone(fao._CPP_H_COMP_POOL_WRITE)
        g = torch.Generator(device=self.device)
        g.manual_seed(2026)

        st_tpb, st_eb = 128, 128
        hca_tpb, hca_eb = 16384, 128
        rope_len = 8192
        comp_norm_w = (
            torch.randn((512,), dtype=torch.float32, device=self.device, generator=g)
            * 0.2
            + 1.0
        ).to(torch.bfloat16)
        freqs_ri = torch.randn(
            (rope_len, 32, 2), dtype=torch.float32, device=self.device, generator=g
        )
        norm_eps = 1e-6

        for B in (1, 3, 7, 8, 16, 37, 64):
            num_st_blks = B + 2
            num_hca_blks = B + 2
            st_pool = torch.randn(
                (num_st_blks, st_eb, 1024),
                dtype=torch.float32,
                device=self.device,
                generator=g,
            )
            # Keep scores in realistic range so softmax stays well-conditioned.
            st_pool[:, :, 512:] *= 2.0
            st_2d = st_pool.view(num_st_blks * st_eb, 1024)
            st_mb = 4
            st_bt = torch.zeros((B, st_mb), dtype=torch.int32, device=self.device)
            hca_mb = 8
            hca_bt = torch.zeros((B, hca_mb), dtype=torch.int32, device=self.device)
            req_prefix = torch.zeros((B,), dtype=torch.int32, device=self.device)
            req_seq_end = torch.zeros((B,), dtype=torch.int32, device=self.device)
            for b in range(B):
                st_bt[b, :] = b + 1
                hca_bt[b, :] = b + 1
                if b % 3 == 0:
                    # Active boundary crossing: blk_start = 128*b + 128*0 ... varied offsets
                    p0 = (b * 128) + 127
                    req_prefix[b] = p0
                    req_seq_end[b] = p0 + 2
                elif b % 3 == 1:
                    # Same block (no pool write needed)
                    p0 = 256 + b * 7
                    req_prefix[b] = p0
                    req_seq_end[b] = p0 + 1
                else:
                    # Inactive zero-len row
                    req_prefix[b] = 0
                    req_seq_end[b] = 0

            hca_triton = torch.zeros(
                (num_hca_blks, hca_eb, 512), dtype=torch.bfloat16, device=self.device
            )
            hca_cpp = torch.zeros_like(hca_triton)

            fao._ernie_h_attn_comp_pool_write_kernel[(B,)](
                req_prefix,
                req_seq_end,
                comp_norm_w,
                freqs_ri,
                st_2d,
                st_bt,
                hca_triton.view(num_hca_blks * hca_eb, 512),
                hca_bt,
                B,
                rope_len,
                st_bt.stride(0),
                st_mb,
                st_tpb,
                st_eb,
                st_eb * 1024,
                hca_bt.stride(0),
                hca_mb,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                norm_eps,
                num_warps=8,
            )
            ok = fao._CPP_H_COMP_POOL_WRITE(
                req_prefix,
                req_seq_end,
                comp_norm_w,
                freqs_ri,
                st_2d,
                st_bt,
                hca_cpp.view(num_hca_blks * hca_eb, 512),
                hca_bt,
                B,
                st_tpb,
                st_eb,
                st_eb * 1024,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                norm_eps,
            )
            self.assertTrue(ok)
            ulp = _max_bf16_ulp(hca_cpp, hca_triton)
            self.assertLessEqual(ulp, 2)

        # CUDA Graph capture + replay parity for _CPP_H_COMP_POOL_WRITE (boundary + early_exit)
        B_cg = 8
        st_pool_cg = torch.randn(
            (B_cg + 2, st_eb, 1024),
            dtype=torch.float32,
            device=self.device,
            generator=g,
        )
        st_2d_cg = st_pool_cg.view((B_cg + 2) * st_eb, 1024)
        st_bt_cg = (
            torch.arange(1, B_cg + 1, dtype=torch.int32, device=self.device)
            .view(B_cg, 1)
            .expand(B_cg, 4)
            .contiguous()
        )
        hca_bt_cg = st_bt_cg.clone()
        hca_out_cg = torch.zeros(
            (B_cg + 2, hca_eb, 512), dtype=torch.bfloat16, device=self.device
        )
        hca_out_tri = torch.zeros_like(hca_out_cg)
        rp_cg = torch.full((B_cg,), 127, dtype=torch.int32, device=self.device)
        re_cg = torch.full((B_cg,), 129, dtype=torch.int32, device=self.device)
        self.assertTrue(
            fao._CPP_H_COMP_POOL_WRITE(
                rp_cg,
                re_cg,
                comp_norm_w,
                freqs_ri,
                st_2d_cg,
                st_bt_cg,
                hca_out_cg.view((B_cg + 2) * hca_eb, 512),
                hca_bt_cg,
                B_cg,
                st_tpb,
                st_eb,
                st_eb * 1024,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                norm_eps,
            )
        )
        torch.cuda.synchronize(self.device)
        cg_w = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_w):
            self.assertTrue(
                fao._CPP_H_COMP_POOL_WRITE(
                    rp_cg,
                    re_cg,
                    comp_norm_w,
                    freqs_ri,
                    st_2d_cg,
                    st_bt_cg,
                    hca_out_cg.view((B_cg + 2) * hca_eb, 512),
                    hca_bt_cg,
                    B_cg,
                    st_tpb,
                    st_eb,
                    st_eb * 1024,
                    hca_tpb,
                    hca_eb,
                    hca_eb * 512,
                    norm_eps,
                )
            )
        st_2d_cg.copy_(torch.randn_like(st_2d_cg))
        hca_out_cg.zero_()
        cg_w.replay()
        torch.cuda.synchronize(self.device)
        fao._ernie_h_attn_comp_pool_write_kernel[(B_cg,)](
            rp_cg,
            re_cg,
            comp_norm_w,
            freqs_ri,
            st_2d_cg,
            st_bt_cg,
            hca_out_tri.view((B_cg + 2) * hca_eb, 512),
            hca_bt_cg,
            B_cg,
            rope_len,
            st_bt_cg.stride(0),
            4,
            st_tpb,
            st_eb,
            st_eb * 1024,
            hca_bt_cg.stride(0),
            4,
            hca_tpb,
            hca_eb,
            hca_eb * 512,
            norm_eps,
            num_warps=8,
        )
        self.assertLessEqual(_max_bf16_ulp(hca_out_cg, hca_out_tri), 2)
        cg_w.reset()


class TestErnie55HKvAotParityAndPerf(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        self.device = torch.device("cuda:0")

    def test_kv_state_write_aot_parity_odd_shapes_and_cg(self):
        import rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops as fao
        from rtp_llm.ops.compute_ops import ernie55_h_kv_state_write

        g = torch.Generator(device=self.device)
        g.manual_seed(20261127)
        rope_len = 2048
        freqs_ri = torch.view_as_real(
            torch.polar(
                torch.ones((rope_len, 32), dtype=torch.float32, device=self.device),
                torch.randn(
                    (rope_len, 32), dtype=torch.float32, device=self.device, generator=g
                ),
            )
        ).contiguous()
        comp_ape = torch.randn(
            (128, 512), dtype=torch.float32, device=self.device, generator=g
        )

        for T, B, write_direct, has_comp, w_fp32, c_fp32, use_strided in [
            (1, 1, True, True, True, False, False),
            (3, 3, True, True, False, True, False),
            (7, 5, True, False, True, False, False),
            (13, 4, False, True, True, False, True),
            (33, 7, False, False, False, False, False),
        ]:
            kv_raw = torch.randn(
                (T, 512), dtype=torch.bfloat16, device=self.device, generator=g
            )
            kv_w = torch.randn(
                (512,),
                dtype=(torch.float32 if w_fp32 else torch.bfloat16),
                device=self.device,
                generator=g,
            )
            comp_raw = torch.randn(
                (T, 1024),
                dtype=(torch.float32 if c_fp32 else torch.bfloat16),
                device=self.device,
                generator=g,
            )
            pos = torch.tensor(
                [
                    -1 if (i % 7 == 6) else (i * 19 + 5) % (rope_len - 1)
                    for i in range(T)
                ],
                dtype=torch.int32,
                device=self.device,
            )
            doc_ids = torch.arange(T, dtype=torch.int32, device=self.device) % B
            req_seq_end = torch.tensor(
                [(i + 1) * 40 for i in range(B)], dtype=torch.int32, device=self.device
            )

            swa_eb, swa_tpb, st_eb, st_tpb = 136, 256, 130, 256
            n_blks = B * 3 + 2
            swa_bt = torch.arange(
                1, B * 2 + 1, dtype=torch.int32, device=self.device
            ).view(B, 2)
            swa_bt[0, 0] = 0  # exercise block-0 skip guard
            st_bt = torch.arange(
                1, B * 2 + 1, dtype=torch.int32, device=self.device
            ).view(B, 2)

            if use_strided:
                p_ref = torch.empty((T, 2560), dtype=torch.bfloat16, device=self.device)
                p_aot = torch.empty((T, 2560), dtype=torch.bfloat16, device=self.device)
                kv_rot_ref, st_out_ref = (
                    p_ref[:, :512],
                    p_ref.view(torch.float32)[:, 256:],
                )
                kv_rot_aot, st_out_aot = (
                    p_aot[:, :512],
                    p_aot.view(torch.float32)[:, 256:],
                )
            else:
                kv_rot_ref = torch.empty(
                    (T, 512), dtype=torch.bfloat16, device=self.device
                )
                kv_rot_aot = torch.empty(
                    (T, 512), dtype=torch.bfloat16, device=self.device
                )
                st_out_ref = torch.empty(
                    (T, 1024), dtype=torch.float32, device=self.device
                )
                st_out_aot = torch.empty(
                    (T, 1024), dtype=torch.float32, device=self.device
                )

            swa_ref = torch.zeros(
                (n_blks * swa_eb, 512), dtype=torch.bfloat16, device=self.device
            )
            swa_aot = torch.zeros_like(swa_ref)
            st_pool_ref = torch.zeros(
                (n_blks * st_eb, 1024), dtype=torch.float32, device=self.device
            )
            st_pool_aot = torch.zeros_like(st_pool_ref)

            emit_st = (not write_direct) and has_comp
            fao._ernie_h_attn_kv_state_write_kernel[(T,)](
                kv_raw,
                kv_w,
                comp_raw if has_comp else kv_raw,
                comp_ape if has_comp else kv_w,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_rot_ref,
                st_out_ref if emit_st else kv_rot_ref,
                swa_ref,
                swa_bt,
                st_pool_ref if has_comp else kv_rot_ref,
                st_bt,
                T,
                kv_raw.stride(0),
                comp_raw.stride(0),
                kv_rot_ref.stride(0),
                st_out_ref.stride(0),
                rope_len,
                swa_bt.stride(0),
                swa_bt.shape[1],
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                st_bt.stride(0),
                st_bt.shape[1],
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                WRITE_POOLS_DIRECT=write_direct,
                EMIT_STATE_OUT=emit_st,
                HAS_COMP=has_comp,
                num_warps=4,
            )
            ok = ernie55_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw if has_comp else kv_raw,
                comp_ape if has_comp else kv_w,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_rot_aot,
                st_out_aot if emit_st else kv_rot_aot,
                swa_aot,
                swa_bt,
                st_pool_aot if has_comp else kv_rot_aot,
                st_bt,
                rope_len,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                has_comp,
                emit_st,
                write_direct,
            )
            self.assertTrue(ok)
            torch.testing.assert_close(kv_rot_aot, kv_rot_ref, rtol=1e-2, atol=1e-2)
            if emit_st:
                torch.testing.assert_close(st_out_aot, st_out_ref, rtol=0.0, atol=0.0)
            if write_direct:
                torch.testing.assert_close(swa_aot, swa_ref, rtol=1e-2, atol=1e-2)
                if has_comp:
                    torch.testing.assert_close(
                        st_pool_aot, st_pool_ref, rtol=0.0, atol=0.0
                    )

        # CUDA Graph A/B parity check at T=8 and T=17
        for T_cg, B_cg in [(8, 8), (17, 7)]:
            kv_raw = torch.randn(
                (T_cg, 512), dtype=torch.bfloat16, device=self.device, generator=g
            )
            kv_w = torch.randn(
                (512,), dtype=torch.bfloat16, device=self.device, generator=g
            )
            comp_raw = torch.randn(
                (T_cg, 1024), dtype=torch.bfloat16, device=self.device, generator=g
            )
            pos = torch.arange(T_cg, dtype=torch.int32, device=self.device) + 3
            doc_ids = torch.arange(T_cg, dtype=torch.int32, device=self.device) % B_cg
            req_seq_end = torch.full(
                (B_cg,), 100, dtype=torch.int32, device=self.device
            )
            swa_bt = torch.arange(
                1, B_cg + 1, dtype=torch.int32, device=self.device
            ).view(B_cg, 1)
            st_bt = torch.arange(
                1, B_cg + 1, dtype=torch.int32, device=self.device
            ).view(B_cg, 1)
            swa_tr = torch.zeros(
                ((B_cg + 2) * 136, 512), dtype=torch.bfloat16, device=self.device
            )
            st_tr = torch.zeros(
                ((B_cg + 2) * 130, 1024), dtype=torch.float32, device=self.device
            )
            kv_tr = torch.empty((T_cg, 512), dtype=torch.bfloat16, device=self.device)
            swa_cpp = torch.zeros_like(swa_tr)
            st_cpp = torch.zeros_like(st_tr)
            kv_cpp = torch.empty_like(kv_tr)

            self.assertTrue(
                ernie55_h_kv_state_write(
                    kv_raw,
                    kv_w,
                    comp_raw,
                    comp_ape,
                    pos,
                    doc_ids,
                    req_seq_end,
                    freqs_ri,
                    kv_cpp,
                    st_cpp,
                    swa_cpp,
                    swa_bt,
                    st_cpp,
                    st_bt,
                    rope_len,
                    256,
                    136,
                    136 * 512,
                    256,
                    130,
                    130 * 1024,
                    1e-6,
                    True,
                    False,
                    True,
                )
            )
            torch.cuda.synchronize(self.device)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                self.assertTrue(
                    ernie55_h_kv_state_write(
                        kv_raw,
                        kv_w,
                        comp_raw,
                        comp_ape,
                        pos,
                        doc_ids,
                        req_seq_end,
                        freqs_ri,
                        kv_cpp,
                        st_cpp,
                        swa_cpp,
                        swa_bt,
                        st_cpp,
                        st_bt,
                        rope_len,
                        256,
                        136,
                        136 * 512,
                        256,
                        130,
                        130 * 1024,
                        1e-6,
                        True,
                        False,
                        True,
                    )
                )
            kv_raw.copy_(
                torch.randn(
                    (T_cg, 512), dtype=torch.bfloat16, device=self.device, generator=g
                )
            )
            comp_raw.copy_(
                torch.randn(
                    (T_cg, 1024), dtype=torch.bfloat16, device=self.device, generator=g
                )
            )
            cg.replay()
            torch.cuda.synchronize(self.device)
            fao._ernie_h_attn_kv_state_write_kernel[(T_cg,)](
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_tr,
                st_tr,
                swa_tr,
                swa_bt,
                st_tr,
                st_bt,
                T_cg,
                512,
                1024,
                512,
                1024,
                rope_len,
                1,
                1,
                256,
                136,
                136 * 512,
                1,
                1,
                256,
                130,
                130 * 1024,
                1e-6,
                WRITE_POOLS_DIRECT=True,
                EMIT_STATE_OUT=False,
                HAS_COMP=True,
                num_warps=4,
            )
            torch.testing.assert_close(kv_cpp, kv_tr, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(swa_cpp, swa_tr, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(st_cpp, st_tr, rtol=0.0, atol=0.0)
            cg.reset()

    def test_kv_gather_aot_parity_ragged_odd_and_cg(self):
        import triton

        import rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops as fao
        from rtp_llm.ops.compute_ops import ernie55_h_kv_gather

        g = torch.Generator(device=self.device)
        g.manual_seed(20261128)
        swa_tpb, swa_eb = 256, 136
        hca_tpb, hca_eb = 256, 2  # hca_ratio = 128

        # Mix odd/prime B, ragged zero/small/long prefixes, fixed & ragged stride, high & low total_work
        cases = [
            (1, [0], [1], True, True),
            (3, [0, 50, 513], [1, 0, 7], True, True),
            (
                7,
                [127, 128, 300, 1025, 0, 2049, 4097],
                [1, 3, 2, 1, 5, 0, 4],
                True,
                False,
            ),
            (
                13,
                [i * 256 + 64 for i in range(13)],
                [1 + (i % 5) for i in range(13)],
                False,
                True,
            ),
            (19, [i * 1024 + 127 for i in range(19)], [1] * 19, True, True),
        ]
        for B, prefixes, q_lens, has_comp, fixed_stride in cases:
            req_prefix = torch.tensor(prefixes, dtype=torch.int32, device=self.device)
            req_len_q = torch.tensor(q_lens, dtype=torch.int32, device=self.device)
            req_seq_end = req_prefix + req_len_q
            req_seq_end[req_len_q == 0] = 0
            req_start_q = torch.cumsum(
                torch.nn.functional.pad(req_len_q[:-1], (1, 0)),
                dim=0,
                dtype=torch.int32,
            )
            T = max(int(req_len_q.sum().item()), 1)

            h_win_cap = 140
            max_blk = max(int(req_seq_end.max().item()) // 128, 1) + 2
            h_req_kv_stride = h_win_cap + max_blk
            max_rows = max(h_win_cap + max_blk, 8)
            if fixed_stride:
                req_h_tok_base = torch.empty(
                    (0,), dtype=torch.int32, device=self.device
                )
                req_h_blk_base = torch.empty(
                    (0,), dtype=torch.int32, device=self.device
                )
                total_tbl_rows = B * h_req_kv_stride
            else:
                tok_bases, blk_bases = [], []
                cur = 0
                for p, lq, se in zip(prefixes, q_lens, req_seq_end.tolist()):
                    tok_bases.append(cur)
                    cur += min(p, 127) + lq
                    blk_bases.append(cur)
                    cur += (se // 128) if has_comp else 0
                req_h_tok_base = torch.tensor(
                    tok_bases, dtype=torch.int32, device=self.device
                )
                req_h_blk_base = torch.tensor(
                    blk_bases, dtype=torch.int32, device=self.device
                )
                total_tbl_rows = max(cur, 1)

            max_p = max(int(req_seq_end.max().item()), 1)
            swa_mb = max_p // swa_tpb + 2
            hca_mb = max_p // hca_tpb + 2
            n_swa = B * swa_mb + 2
            n_hca = B * hca_mb + 2
            swa_2d = torch.randn(
                (n_swa * swa_eb, 512),
                dtype=torch.bfloat16,
                device=self.device,
                generator=g,
            )
            hca_2d = torch.randn(
                (n_hca * hca_eb, 512),
                dtype=torch.bfloat16,
                device=self.device,
                generator=g,
            )
            swa_bt = torch.arange(
                1, B * swa_mb + 1, dtype=torch.int32, device=self.device
            ).view(B, swa_mb)
            hca_bt = torch.arange(
                1, B * hca_mb + 1, dtype=torch.int32, device=self.device
            ).view(B, hca_mb)
            swa_bt[-1, 0] = 0
            hca_bt[0, -1] = 0

            kv_src_packed = torch.randn(
                (T, 640), dtype=torch.bfloat16, device=self.device, generator=g
            )
            kv_write_src = kv_src_packed[:, :512]
            tbl_ref = torch.full(
                (total_tbl_rows, 512), 7.0, dtype=torch.bfloat16, device=self.device
            )
            tbl_aot = tbl_ref.clone()

            rpc = 4 if (B * max_rows) > 8192 else 1
            fao._ernie_h_attn_kv_gather_kernel[(triton.cdiv(max_rows, rpc), B)](
                req_start_q,
                req_len_q,
                req_prefix,
                req_seq_end,
                req_h_tok_base if not fixed_stride else req_prefix,
                req_h_blk_base if not fixed_stride else req_prefix,
                kv_write_src,
                swa_2d,
                swa_bt,
                hca_2d,
                hca_bt,
                tbl_ref,
                B,
                max_rows,
                h_win_cap,
                h_req_kv_stride,
                kv_write_src.stride(0),
                swa_bt.stride(0),
                swa_mb,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                hca_bt.stride(0),
                hca_mb,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                IS_FIXED_STRIDE=fixed_stride,
                ROWS_PER_CTA=rpc,
                HAS_COMP=has_comp,
                num_warps=2,
            )
            ok = ernie55_h_kv_gather(
                swa_2d,
                swa_bt,
                hca_2d,
                hca_bt,
                kv_write_src,
                req_start_q,
                req_len_q,
                req_prefix,
                req_seq_end,
                req_h_tok_base,
                req_h_blk_base,
                tbl_aot,
                B,
                max_rows,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                h_win_cap,
                h_req_kv_stride,
                has_comp,
                fixed_stride,
            )
            self.assertTrue(ok)
            torch.testing.assert_close(tbl_aot, tbl_ref, rtol=0.0, atol=0.0)

        # CUDA Graph A/B parity check at B=13, 64K-scale rows
        B_cg = 13
        h_win_cap = 140
        max_rows = 640
        h_req_kv_stride = max_rows
        swa_mb, hca_mb = 260, 260
        swa_2d = torch.randn(
            ((B_cg * 4 + 4) * swa_eb, 512),
            dtype=torch.bfloat16,
            device=self.device,
            generator=g,
        )
        hca_2d = torch.randn(
            ((B_cg * 4 + 4) * hca_eb, 512),
            dtype=torch.bfloat16,
            device=self.device,
            generator=g,
        )
        swa_bt = (
            torch.arange(B_cg * swa_mb, dtype=torch.int32, device=self.device)
            % (B_cg * 4)
            + 1
        ).view(B_cg, swa_mb)
        hca_bt = (
            torch.arange(B_cg * hca_mb, dtype=torch.int32, device=self.device)
            % (B_cg * 4)
            + 1
        ).view(B_cg, hca_mb)
        req_prefix = torch.full((B_cg,), 65535, dtype=torch.int32, device=self.device)
        req_len_q = torch.ones((B_cg,), dtype=torch.int32, device=self.device)
        req_seq_end = req_prefix + 1
        req_start_q = torch.arange(B_cg, dtype=torch.int32, device=self.device)
        kv_write_src = torch.randn(
            (B_cg, 512), dtype=torch.bfloat16, device=self.device, generator=g
        )
        tbl_cpp = torch.zeros(
            (B_cg * h_req_kv_stride, 512), dtype=torch.bfloat16, device=self.device
        )
        tbl_tr = torch.zeros_like(tbl_cpp)
        dummy = torch.empty((0,), dtype=torch.int32, device=self.device)

        rpc = 4 if (B_cg * max_rows) > 8192 else 1
        self.assertTrue(
            ernie55_h_kv_gather(
                swa_2d,
                swa_bt,
                hca_2d,
                hca_bt,
                kv_write_src,
                req_start_q,
                req_len_q,
                req_prefix,
                req_seq_end,
                dummy,
                dummy,
                tbl_cpp,
                B_cg,
                max_rows,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                h_win_cap,
                h_req_kv_stride,
                True,
                True,
            )
        )
        torch.cuda.synchronize(self.device)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            self.assertTrue(
                ernie55_h_kv_gather(
                    swa_2d,
                    swa_bt,
                    hca_2d,
                    hca_bt,
                    kv_write_src,
                    req_start_q,
                    req_len_q,
                    req_prefix,
                    req_seq_end,
                    dummy,
                    dummy,
                    tbl_cpp,
                    B_cg,
                    max_rows,
                    swa_tpb,
                    swa_eb,
                    swa_eb * 512,
                    hca_tpb,
                    hca_eb,
                    hca_eb * 512,
                    h_win_cap,
                    h_req_kv_stride,
                    True,
                    True,
                )
            )
        kv_write_src.copy_(
            torch.randn(
                (B_cg, 512), dtype=torch.bfloat16, device=self.device, generator=g
            )
        )
        cg.replay()
        torch.cuda.synchronize(self.device)
        fao._ernie_h_attn_kv_gather_kernel[(triton.cdiv(max_rows, rpc), B_cg)](
            req_start_q,
            req_len_q,
            req_prefix,
            req_seq_end,
            req_prefix,
            req_prefix,
            kv_write_src,
            swa_2d,
            swa_bt,
            hca_2d,
            hca_bt,
            tbl_tr,
            B_cg,
            max_rows,
            h_win_cap,
            h_req_kv_stride,
            512,
            swa_bt.stride(0),
            swa_mb,
            swa_tpb,
            swa_eb,
            swa_eb * 512,
            hca_bt.stride(0),
            hca_mb,
            hca_tpb,
            hca_eb,
            hca_eb * 512,
            IS_FIXED_STRIDE=True,
            ROWS_PER_CTA=rpc,
            HAS_COMP=True,
            num_warps=2,
        )
        torch.testing.assert_close(tbl_cpp, tbl_tr, rtol=0.0, atol=0.0)
        cg.reset()

    def test_h_kv_aot_production_2d_and_3d_shapes(self):
        import rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops as fao
        from rtp_llm.ops.compute_ops import (
            ernie55_h_kv_gather,
            ernie55_h_kv_state_write,
        )

        g = torch.Generator(device=self.device)
        g.manual_seed(20261129)
        T, B = 17, 3
        rope_len = 2048
        swa_tpb, swa_eb = 256, 136
        st_tpb, st_eb = 256, 130
        hca_tpb, hca_eb = 256, 2
        swa_stride_bf16 = swa_eb * 512 + 32
        st_stride_f32 = st_eb * 1024 + 16
        hca_stride_bf16 = hca_eb * 512 + 32

        n_blks = B * 4 + 2
        swa_pool_aot = torch.zeros(
            (n_blks, swa_stride_bf16), dtype=torch.bfloat16, device=self.device
        )
        swa_pool_ref = swa_pool_aot.clone()
        st_pool_aot = torch.zeros(
            (n_blks, st_stride_f32), dtype=torch.float32, device=self.device
        )
        st_pool_ref = st_pool_aot.clone()
        hca_pool = torch.randn(
            (n_blks, hca_stride_bf16),
            dtype=torch.bfloat16,
            device=self.device,
            generator=g,
        )

        kv_raw = torch.randn(
            (T, 512), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_w = torch.randn(
            (512,), dtype=torch.bfloat16, device=self.device, generator=g
        )
        comp_raw = torch.randn(
            (T, 1024), dtype=torch.bfloat16, device=self.device, generator=g
        )
        comp_ape = torch.randn(
            (128, 512), dtype=torch.float32, device=self.device, generator=g
        )
        freqs_ri = torch.randn(
            (rope_len, 64), dtype=torch.float32, device=self.device, generator=g
        )
        pos = torch.tensor(
            [
                0,
                127,
                128,
                255,
                256,
                511,
                512,
                1,
                2,
                130,
                260,
                400,
                500,
                600,
                700,
                800,
                900,
            ],
            dtype=torch.int32,
            device=self.device,
        )
        doc_ids = torch.tensor(
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
            dtype=torch.int32,
            device=self.device,
        )
        req_seq_end = torch.tensor(
            [513, 300, 901], dtype=torch.int32, device=self.device
        )
        swa_bt = torch.arange(1, B * 4 + 1, dtype=torch.int32, device=self.device).view(
            B, 4
        )
        st_bt = torch.arange(1, B * 4 + 1, dtype=torch.int32, device=self.device).view(
            B, 4
        )
        hca_bt = torch.arange(1, B * 4 + 1, dtype=torch.int32, device=self.device).view(
            B, 4
        )

        kv_rot_ref = torch.empty((T, 512), dtype=torch.bfloat16, device=self.device)
        kv_rot_aot = torch.empty((T, 512), dtype=torch.bfloat16, device=self.device)
        st_out_ref = torch.empty((T, 1024), dtype=torch.float32, device=self.device)
        st_out_aot = torch.empty((T, 1024), dtype=torch.float32, device=self.device)

        fao._ernie_h_attn_kv_state_write_kernel[(T,)](
            kv_raw,
            kv_w,
            comp_raw,
            comp_ape,
            pos,
            doc_ids,
            req_seq_end,
            freqs_ri,
            kv_rot_ref,
            st_out_ref,
            swa_pool_ref,
            swa_bt,
            st_pool_ref,
            st_bt,
            T,
            kv_raw.stride(0),
            comp_raw.stride(0),
            kv_rot_ref.stride(0),
            st_out_ref.stride(0),
            rope_len,
            swa_bt.stride(0),
            swa_bt.shape[1],
            swa_tpb,
            swa_eb,
            swa_stride_bf16,
            st_bt.stride(0),
            st_bt.shape[1],
            st_tpb,
            st_eb,
            st_stride_f32,
            1e-6,
            WRITE_POOLS_DIRECT=True,
            EMIT_STATE_OUT=True,
            HAS_COMP=True,
            num_warps=4,
        )
        ok_w = ernie55_h_kv_state_write(
            kv_raw,
            kv_w,
            comp_raw,
            comp_ape,
            pos,
            doc_ids,
            req_seq_end,
            freqs_ri,
            kv_rot_aot,
            st_out_aot,
            swa_pool_aot,
            swa_bt,
            st_pool_aot,
            st_bt,
            rope_len,
            swa_tpb,
            swa_eb,
            swa_stride_bf16,
            st_tpb,
            st_eb,
            st_stride_f32,
            1e-6,
            True,
            True,
            True,
        )
        self.assertTrue(ok_w)
        torch.testing.assert_close(kv_rot_aot, kv_rot_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(st_out_aot, st_out_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(swa_pool_aot, swa_pool_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(st_pool_aot, st_pool_ref, rtol=0.0, atol=0.0)

        # 3D (rows, 1, 512) h_kv_table_buf + production 2D strided pools
        req_prefix = torch.tensor([130, 0, 512], dtype=torch.int32, device=self.device)
        req_len_q = torch.tensor([7, 4, 6], dtype=torch.int32, device=self.device)
        req_start_q = torch.tensor([0, 7, 11], dtype=torch.int32, device=self.device)
        req_seq_end_g = req_prefix + req_len_q
        h_win_cap = 140
        h_req_kv_stride = 160
        max_rows = 160
        tbl_ref = torch.full(
            (B * h_req_kv_stride, 1, 512), 3.0, dtype=torch.bfloat16, device=self.device
        )
        tbl_aot = tbl_ref.clone()
        dummy = torch.empty((0,), dtype=torch.int32, device=self.device)

        fao._ernie_h_attn_kv_gather_kernel[(max_rows, B)](
            req_start_q,
            req_len_q,
            req_prefix,
            req_seq_end_g,
            req_prefix,
            req_prefix,
            kv_rot_ref,
            swa_pool_ref,
            swa_bt,
            hca_pool,
            hca_bt,
            tbl_ref,
            B,
            max_rows,
            h_win_cap,
            h_req_kv_stride,
            kv_rot_ref.stride(0),
            swa_bt.stride(0),
            swa_bt.shape[1],
            swa_tpb,
            swa_eb,
            swa_stride_bf16,
            hca_bt.stride(0),
            hca_bt.shape[1],
            hca_tpb,
            hca_eb,
            hca_stride_bf16,
            IS_FIXED_STRIDE=True,
            ROWS_PER_CTA=1,
            HAS_COMP=True,
            num_warps=2,
        )
        ok_g = ernie55_h_kv_gather(
            swa_pool_ref,
            swa_bt,
            hca_pool,
            hca_bt,
            kv_rot_ref,
            req_start_q,
            req_len_q,
            req_prefix,
            req_seq_end_g,
            dummy,
            dummy,
            tbl_aot,
            B,
            max_rows,
            swa_tpb,
            swa_eb,
            swa_stride_bf16,
            hca_tpb,
            hca_eb,
            hca_stride_bf16,
            h_win_cap,
            h_req_kv_stride,
            True,
            True,
        )
        self.assertTrue(ok_g)
        self.assertTrue(torch.equal(tbl_aot, tbl_ref))

    def test_d_cp_fp8_packed_allgather_parity(self):
        import rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn as dia
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _ernie_d_attn_q_kv_rope_write_kernel,
            _ernie_d_cp_write_paged_pools_kernel,
        )

        g = torch.Generator(device=self.device)
        g.manual_seed(20261130)
        T = 23
        q_raw = torch.randn(
            (T, 64 * 256), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_raw = torch.randn(
            (T, 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_norm = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        q_idx_raw = torch.randn(
            (T, 64 * 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        idx_kw_raw = torch.randn(
            (T, 128 + 64), dtype=torch.bfloat16, device=self.device, generator=g
        )
        ln_w = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri = torch.randn(
            (1024, 64), dtype=torch.float32, device=self.device, generator=g
        )
        had_mat = dia.build_hadamard_128_bf16(self.device)
        pos_i32 = torch.arange(T, dtype=torch.int32, device=self.device)
        doc_i32 = torch.zeros((T,), dtype=torch.int32, device=self.device)
        idx_bt = torch.tensor([[1, 2]], dtype=torch.int32, device=self.device)
        gate_w = torch.randn(
            (64, 8), dtype=torch.bfloat16, device=self.device, generator=g
        )
        gate_b = torch.zeros((64,), dtype=torch.float32, device=self.device)
        hid_2d = torch.randn(
            (T, 8), dtype=torch.bfloat16, device=self.device, generator=g
        )
        dummy_i32 = torch.zeros((2, 2), dtype=torch.int32, device=self.device)
        dummy_u8 = torch.zeros((1, 256 * 656), dtype=torch.uint8, device=self.device)
        dummy_idx_fp8 = torch.zeros(
            (1, 256 * 132), dtype=torch.float8_e4m3fn, device=self.device
        )
        dummy_idx_f32 = torch.zeros(
            (1, 256 * 33), dtype=torch.float32, device=self.device
        )

        # Reference: 1296 B/row BF16 packed + quant inside _ernie_d_cp_write_paged_pools_kernel
        packed_ref = torch.empty((T, 648), dtype=torch.bfloat16, device=self.device)
        q_nope_ref = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs_ref = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri,
            q_nope_ref,
            q_abs_ref,
            dummy_u8,
            dummy_i32,
            packed_ref[:, :576],
            T,
            q_raw.stride(0),
            q_nope_ref.stride(0),
            kv_a_raw.stride(0),
            648,
            int(freqs_ri.shape[0]),
            2,
            2,
            256,
            256,
            256 * 656,
            1e-6,
            q_abs_ref,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=False,
            num_warps=4,
        )
        qr, wr = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_idx_fp8,
            dummy_idx_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            k_fp8_out=packed_ref.view(torch.uint8)[:, 1152:1280].view(
                torch.float8_e4m3fn
            ),
            k_scale_out=packed_ref.view(torch.float32)[:, 320],
            write_paged=False,
            flashindexer_gate_w=gate_w,
            flashindexer_bias=gate_b,
            hidden_2d=hid_2d,
            flashindexer_topk_heads=8,
            need_q_score=True,
        )

        # Compact FP8 packed: 800 B/row (400 bf16)
        packed_fp8 = torch.empty((T, 400), dtype=torch.bfloat16, device=self.device)
        q_nope_new = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs_new = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri,
            q_nope_new,
            q_abs_new,
            dummy_u8,
            dummy_i32,
            packed_fp8,
            T,
            q_raw.stride(0),
            q_nope_new.stride(0),
            kv_a_raw.stride(0),
            400,
            int(freqs_ri.shape[0]),
            2,
            2,
            256,
            256,
            256 * 656,
            1e-6,
            q_abs_new,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=True,
            num_warps=4,
        )
        qf, wf = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_idx_fp8,
            dummy_idx_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            k_fp8_out=packed_fp8.view(torch.uint8)[:, 656:784].view(
                torch.float8_e4m3fn
            ),
            k_scale_out=packed_fp8.view(torch.float32)[:, 196],
            write_paged=False,
            flashindexer_gate_w=gate_w,
            flashindexer_bias=gate_b,
            hidden_2d=hid_2d,
            flashindexer_topk_heads=8,
            need_q_score=True,
        )

        d_pool_ref = torch.zeros((3, 256 * 656), dtype=torch.uint8, device=self.device)
        d_pool_new = torch.zeros_like(d_pool_ref)
        idx_pool_ref = torch.zeros(
            (3, 256 * 132), dtype=torch.uint8, device=self.device
        )
        idx_pool_new = torch.zeros_like(idx_pool_ref)
        _ernie_d_cp_write_paged_pools_kernel[(T,)](
            packed_ref,
            pos_i32,
            doc_i32,
            d_pool_ref,
            idx_bt,
            idx_pool_ref.view(torch.float8_e4m3fn),
            idx_pool_ref.view(torch.float32),
            idx_bt,
            T,
            packed_ref.stride(0),
            idx_bt.stride(0),
            2,
            256,
            256,
            256 * 656,
            idx_bt.stride(0),
            2,
            256,
            256,
            256 * 132,
            132,
            idx_pool_ref.view(torch.float8_e4m3fn),
            idx_pool_ref.view(torch.float32),
            q_abs_ref,
            FP8_PAGED=True,
            FP8_PACKED=False,
            num_warps=4,
        )
        _ernie_d_cp_write_paged_pools_kernel[(T,)](
            packed_fp8,
            pos_i32,
            doc_i32,
            d_pool_new,
            idx_bt,
            idx_pool_new.view(torch.float8_e4m3fn),
            idx_pool_new.view(torch.float32),
            idx_bt,
            T,
            packed_fp8.stride(0),
            idx_bt.stride(0),
            2,
            256,
            256,
            256 * 656,
            idx_bt.stride(0),
            2,
            256,
            256,
            256 * 132,
            132,
            idx_pool_new.view(torch.float8_e4m3fn),
            idx_pool_new.view(torch.float32),
            q_abs_new,
            FP8_PAGED=True,
            FP8_PACKED=True,
            num_warps=4,
        )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(d_pool_new, d_pool_ref))
        self.assertTrue(torch.equal(idx_pool_new, idx_pool_ref))
        self.assertTrue(torch.equal(qf.view(torch.uint8), qr.view(torch.uint8)))
        self.assertTrue(torch.equal(wf, wr))
        self.assertTrue(
            torch.equal(q_nope_new.view(torch.uint8), q_nope_ref.view(torch.uint8))
        )
        self.assertTrue(
            torch.equal(
                q_abs_new[:, :, 512:].view(torch.uint8),
                q_abs_ref[:, :, 512:].view(torch.uint8),
            )
        )

    def test_d_prefill_zero_prefix_bypass_parity(self):
        import rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn as dia
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _ernie_d_attn_q_kv_rope_write_kernel,
            _ernie_d_cp_write_paged_pools_kernel,
        )

        g = torch.Generator(device=self.device)
        g.manual_seed(20261131)
        # Multi-doc concatenated zero-prefix case: doc0=3100, doc1=2500 -> T=5600 (>2176 so topk scoring runs)
        il_list = [3100, 2500]
        T = sum(il_list)
        B = len(il_list)
        q_raw = torch.randn(
            (T, 64 * 256), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_raw = torch.randn(
            (T, 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_norm = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        q_idx_raw = torch.randn(
            (T, 64 * 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        idx_kw_raw = torch.randn(
            (T, 128 + 64), dtype=torch.bfloat16, device=self.device, generator=g
        )
        ln_w = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri = torch.randn(
            (4096, 64), dtype=torch.float32, device=self.device, generator=g
        )
        had_mat = dia.build_hadamard_128_bf16(self.device)

        pos_list = []
        doc_list = []
        seq_end_list = []
        cu_kv = [0]
        for b, lb in enumerate(il_list):
            pos_list.append(torch.arange(lb, dtype=torch.int32, device=self.device))
            doc_list.append(torch.full((lb,), b, dtype=torch.int32, device=self.device))
            seq_end_list.append(lb)
            cu_kv.append(cu_kv[-1] + lb)
        pos_i32 = torch.cat(pos_list)
        doc_i32 = torch.cat(doc_list)
        req_seq_end_i32 = torch.tensor(
            seq_end_list, dtype=torch.int32, device=self.device
        )
        cu_kv_i32 = torch.tensor(cu_kv, dtype=torch.int32, device=self.device)
        ks_i32 = torch.cat(
            [
                (
                    torch.zeros((lb,), dtype=torch.int32, device=self.device)
                    if b == 0
                    else torch.full(
                        (lb,), il_list[0], dtype=torch.int32, device=self.device
                    )
                )
                for b, lb in enumerate(il_list)
            ]
        )
        window_size = 128
        topk = 2048
        remote_lens_i32 = torch.clamp(pos_i32 - window_size + 1, min=0)
        ke_i32 = ks_i32 + remote_lens_i32

        tpb = 256
        eb = 256
        blks_per_doc = 16
        d_bt = torch.arange(
            1, B * blks_per_doc + 1, dtype=torch.int32, device=self.device
        ).view(B, blks_per_doc)
        idx_bt = d_bt.clone()
        num_blks = B * blks_per_doc + 2

        # 1. FP8 656B pool: CP packed + non-CP write bypasses vs baseline pool gather/upconvert
        d_pool_u8 = torch.zeros(
            (num_blks, eb * 656), dtype=torch.uint8, device=self.device
        )
        idx_pool_u8 = torch.zeros(
            (num_blks, eb * 132), dtype=torch.uint8, device=self.device
        )
        idx_pool_fp8 = idx_pool_u8.view(torch.float8_e4m3fn)
        idx_pool_f32 = idx_pool_u8.view(torch.float32)

        q_nope = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        pre_d_kv = torch.empty((T, 1, 576), dtype=torch.bfloat16, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri,
            q_nope,
            q_abs,
            d_pool_u8,
            d_bt,
            d_pool_u8,
            T,
            q_raw.stride(0),
            q_nope.stride(0),
            kv_a_raw.stride(0),
            576,
            int(freqs_ri.shape[0]),
            d_bt.stride(0),
            blks_per_doc,
            tpb,
            eb,
            eb * 656,
            1e-6,
            pre_d_kv,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=True,
            WRITE_CONTIG=False,
            FP8_PAGED=True,
            EMIT_DEQUANT_CONTIG=True,
            num_warps=4,
        )
        pre_k_fp8 = torch.empty((T, 128), dtype=torch.float8_e4m3fn, device=self.device)
        pre_k_scale = torch.empty((T,), dtype=torch.float32, device=self.device)
        q_fp8, w_fold = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            num_idx_heads=64,
            k_fp8_out=pre_k_fp8,
            k_scale_out=pre_k_scale,
            write_paged=True,
            need_q_score=True,
        )

        # Baseline (no bypass):
        d_kv_ref, idx_ref, len_ref = dia.ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            pos_i32,
            doc_i32,
            req_seq_end_i32,
            remote_lens_i32,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            d_pool_u8,
            d_bt,
            eb * 656,
            num_blks,
            tpb,
            eb,
            is_prefill=True,
            window_size=window_size,
            topk=topk,
            total_d_kv=T,
            max_seqlen_k=max(il_list),
            cu_kv_i32=cu_kv_i32,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
        )
        # Non-CP bypass:
        d_kv_byp, idx_byp, len_byp = dia.ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            pos_i32,
            doc_i32,
            req_seq_end_i32,
            remote_lens_i32,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            d_pool_u8,
            d_bt,
            eb * 656,
            num_blks,
            tpb,
            eb,
            is_prefill=True,
            window_size=window_size,
            topk=topk,
            total_d_kv=T,
            max_seqlen_k=max(il_list),
            cu_kv_i32=cu_kv_i32,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
            pregathered_k_fp8=pre_k_fp8,
            pregathered_k_scale=pre_k_scale,
            pregathered_d_kv_mla=pre_d_kv,
        )
        torch.cuda.synchronize(self.device)
        self.assertTrue(
            torch.equal(d_kv_byp.view(torch.uint8), d_kv_ref.view(torch.uint8))
        )
        self.assertTrue(torch.equal(idx_byp, idx_ref))
        self.assertTrue(torch.equal(len_byp, len_ref))

        # CP packed (800B/row) bypass via _ernie_d_cp_write_paged_pools_kernel:
        packed_fp8 = torch.empty((T, 400), dtype=torch.bfloat16, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri,
            q_nope,
            q_abs,
            d_pool_u8,
            d_bt,
            packed_fp8,
            T,
            q_raw.stride(0),
            q_nope.stride(0),
            kv_a_raw.stride(0),
            400,
            int(freqs_ri.shape[0]),
            d_bt.stride(0),
            blks_per_doc,
            tpb,
            eb,
            eb * 656,
            1e-6,
            q_abs,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=True,
            EMIT_DEQUANT_CONTIG=False,
            num_warps=4,
        )
        dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            num_idx_heads=64,
            k_fp8_out=packed_fp8.view(torch.uint8)[:, 656:784].view(
                torch.float8_e4m3fn
            ),
            k_scale_out=packed_fp8.view(torch.float32)[:, 196],
            write_paged=False,
            need_q_score=False,
        )
        cp_d_pool = torch.zeros_like(d_pool_u8)
        cp_idx_u8 = torch.zeros_like(idx_pool_u8)
        cp_k_fp8 = torch.empty((T, 128), dtype=torch.float8_e4m3fn, device=self.device)
        cp_k_scale = torch.empty((T,), dtype=torch.float32, device=self.device)
        cp_d_kv = torch.empty((T, 1, 576), dtype=torch.bfloat16, device=self.device)
        _ernie_d_cp_write_paged_pools_kernel[(T,)](
            packed_fp8,
            pos_i32,
            doc_i32,
            cp_d_pool,
            d_bt,
            cp_idx_u8.view(torch.float8_e4m3fn),
            cp_idx_u8.view(torch.float32),
            idx_bt,
            T,
            packed_fp8.stride(0),
            d_bt.stride(0),
            blks_per_doc,
            tpb,
            eb,
            eb * 656,
            idx_bt.stride(0),
            blks_per_doc,
            tpb,
            eb,
            eb * 132,
            132,
            cp_k_fp8,
            cp_k_scale,
            cp_d_kv,
            FP8_PAGED=True,
            FP8_PACKED=True,
            EMIT_K_OUT=True,
            EMIT_D_KV_OUT=True,
            num_warps=4,
        )
        d_kv_cp_byp, idx_cp_byp, len_cp_byp = dia.ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            pos_i32,
            doc_i32,
            req_seq_end_i32,
            remote_lens_i32,
            cp_idx_u8.view(torch.float8_e4m3fn),
            cp_idx_u8.view(torch.float32),
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            cp_d_pool,
            d_bt,
            eb * 656,
            num_blks,
            tpb,
            eb,
            is_prefill=True,
            window_size=window_size,
            topk=topk,
            total_d_kv=T,
            max_seqlen_k=max(il_list),
            cu_kv_i32=cu_kv_i32,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
            pregathered_k_fp8=cp_k_fp8,
            pregathered_k_scale=cp_k_scale,
            pregathered_d_kv_mla=cp_d_kv,
        )
        torch.cuda.synchronize(self.device)
        self.assertTrue(
            torch.equal(cp_k_fp8.view(torch.uint8), pre_k_fp8.view(torch.uint8))
        )
        self.assertTrue(torch.equal(cp_k_scale, pre_k_scale))
        self.assertTrue(
            torch.equal(d_kv_cp_byp.view(torch.uint8), d_kv_ref.view(torch.uint8))
        )
        self.assertTrue(torch.equal(idx_cp_byp, idx_ref))
        self.assertTrue(torch.equal(len_cp_byp, len_ref))

        # 2. BF16 zero-copy pool: ensure pregathered_d_kv_mla=None keeps TRANSLATE_TO_PHYS=True while skipping gather_k
        d_pool_bf16 = torch.randn(
            (num_blks, eb * 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        d_kv_zref, idx_zref, len_zref = dia.ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            pos_i32,
            doc_i32,
            req_seq_end_i32,
            remote_lens_i32,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            d_pool_bf16,
            d_bt,
            eb * 576,
            num_blks,
            tpb,
            eb,
            is_prefill=True,
            window_size=window_size,
            topk=topk,
            total_d_kv=T,
            max_seqlen_k=max(il_list),
            cu_kv_i32=cu_kv_i32,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
        )
        d_kv_zbyp, idx_zbyp, len_zbyp = dia.ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            pos_i32,
            doc_i32,
            req_seq_end_i32,
            remote_lens_i32,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            d_pool_bf16,
            d_bt,
            eb * 576,
            num_blks,
            tpb,
            eb,
            is_prefill=True,
            window_size=window_size,
            topk=topk,
            total_d_kv=T,
            max_seqlen_k=max(il_list),
            cu_kv_i32=cu_kv_i32,
            ks_i32=ks_i32,
            ke_i32=ke_i32,
            pregathered_k_fp8=pre_k_fp8,
            pregathered_k_scale=pre_k_scale,
            pregathered_d_kv_mla=None,
        )
        torch.cuda.synchronize(self.device)
        self.assertEqual(d_kv_zbyp.data_ptr(), d_pool_bf16.data_ptr())
        self.assertTrue(torch.equal(idx_zbyp, idx_zref))
        self.assertTrue(torch.equal(len_zbyp, len_zref))

    def test_indexer_flashidx_topk_rejection_and_skip_q_chaining(self):
        import rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn as dia
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
            _ernie_d_attn_q_kv_rope_write_kernel,
            _ernie_d_cp_write_paged_pools_kernel,
        )

        g = torch.Generator(device=self.device)
        g.manual_seed(20261132)
        T, tpb, eb = 32, 256, 256
        q_idx_raw = torch.randn(
            (T, 64 * 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        idx_kw_raw = torch.randn(
            (T, 128 + 64), dtype=torch.bfloat16, device=self.device, generator=g
        )
        ln_w = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b = torch.zeros((128,), dtype=torch.float32, device=self.device)
        freqs_ri = torch.randn(
            (1024, 64), dtype=torch.float32, device=self.device, generator=g
        )
        had_mat = dia.build_hadamard_128_bf16(self.device)
        pos_i32 = torch.arange(T, dtype=torch.int32, device=self.device)
        doc_i32 = torch.zeros((T,), dtype=torch.int32, device=self.device)
        idx_bt = torch.tensor([[1]], dtype=torch.int32, device=self.device)
        idx_pool_u8 = torch.zeros((3, eb * 132), dtype=torch.uint8, device=self.device)
        idx_pool_fp8 = idx_pool_u8.view(torch.float8_e4m3fn)
        idx_pool_f32 = idx_pool_u8.view(torch.float32)
        gate_w = torch.randn(
            (64, 8), dtype=torch.bfloat16, device=self.device, generator=g
        )
        gate_b = torch.zeros((64,), dtype=torch.float32, device=self.device)
        hid_2d = torch.randn(
            (T, 8), dtype=torch.bfloat16, device=self.device, generator=g
        )

        for bad_k in (4, 16):
            with self.assertRaises(ValueError):
                dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
                    q_idx_raw,
                    idx_kw_raw,
                    ln_w,
                    ln_b,
                    pos_i32,
                    doc_i32,
                    freqs_ri,
                    had_mat,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    eb * 132,
                    132,
                    tpb,
                    eb,
                    num_idx_heads=64,
                    write_paged=True,
                    flashindexer_gate_w=gate_w,
                    flashindexer_bias=gate_b,
                    hidden_2d=hid_2d,
                    flashindexer_topk_heads=bad_k,
                    need_q_score=True,
                )

        # need_q_score=False must not allocate full Q/W HBM, yet satisfies num_idx_heads==8
        # and emits clean K outputs that chain into ernie_d_paged_fp8_indexer (even with p < 0 rows).
        k_out_fp8 = torch.empty((T, 128), dtype=torch.float8_e4m3fn, device=self.device)
        k_out_sc = torch.empty((T,), dtype=torch.float32, device=self.device)
        q_skip, w_skip = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            num_idx_heads=64,
            k_fp8_out=k_out_fp8,
            k_scale_out=k_out_sc,
            write_paged=False,
            need_q_score=False,
        )
        self.assertEqual(tuple(q_skip.shape), (T, 8, 128))
        self.assertEqual(tuple(w_skip.shape), (T, 8))
        self.assertEqual(q_skip.untyped_storage().nbytes(), 1)
        self.assertEqual(w_skip.untyped_storage().nbytes(), 4)

        d_pool_u8 = torch.zeros((3, eb * 656), dtype=torch.uint8, device=self.device)
        packed = torch.empty((T, 400), dtype=torch.bfloat16, device=self.device)
        q_raw = torch.randn(
            (T, 64 * 256), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_raw = torch.randn(
            (T, 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_norm = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        q_nope = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        # Include a negative padding position (row T-1) and verify EMIT_K_OUT/EMIT_D_KV_OUT still run.
        pos_with_pad = pos_i32.clone()
        pos_with_pad[-1] = -1
        doc_with_pad = doc_i32.clone()
        doc_with_pad[-1] = -1
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_with_pad,
            doc_with_pad,
            freqs_ri,
            q_nope,
            q_abs,
            d_pool_u8,
            idx_bt,
            packed,
            T,
            q_raw.stride(0),
            q_nope.stride(0),
            kv_a_raw.stride(0),
            400,
            int(freqs_ri.shape[0]),
            idx_bt.stride(0),
            1,
            tpb,
            eb,
            eb * 656,
            1e-6,
            q_abs,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=True,
            EMIT_DEQUANT_CONTIG=False,
            num_warps=4,
        )
        packed.view(torch.uint8)[:, 656:784].copy_(k_out_fp8.view(torch.uint8))
        packed.view(torch.float32)[:, 196].copy_(k_out_sc)
        cp_k_fp8 = torch.full((T, 128), 0, dtype=torch.uint8, device=self.device).view(
            torch.float8_e4m3fn
        )
        cp_k_sc = torch.full((T,), -999.0, dtype=torch.float32, device=self.device)
        cp_d_kv = torch.full(
            (T, 1, 576), -999.0, dtype=torch.bfloat16, device=self.device
        )
        _ernie_d_cp_write_paged_pools_kernel[(T,)](
            packed,
            pos_with_pad,
            doc_with_pad,
            d_pool_u8,
            idx_bt,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            T,
            packed.stride(0),
            idx_bt.stride(0),
            1,
            tpb,
            eb,
            eb * 656,
            idx_bt.stride(0),
            1,
            tpb,
            eb,
            eb * 132,
            132,
            cp_k_fp8,
            cp_k_sc,
            cp_d_kv,
            FP8_PAGED=True,
            FP8_PACKED=True,
            EMIT_K_OUT=True,
            EMIT_D_KV_OUT=True,
            num_warps=4,
        )
        self.assertTrue(
            torch.equal(cp_k_fp8.view(torch.uint8), k_out_fp8.view(torch.uint8))
        )
        self.assertTrue(torch.equal(cp_k_sc, k_out_sc))
        self.assertTrue(torch.all(cp_d_kv[-1] != -999.0))

        # Chain skip-Q outputs + pregathered K/KV into ernie_d_paged_fp8_indexer
        d_kv_out, idx_out, len_out = dia.ernie_d_paged_fp8_indexer(
            q_skip,
            w_skip,
            pos_i32,
            doc_i32,
            torch.tensor([T], dtype=torch.int32, device=self.device),
            torch.zeros((T,), dtype=torch.int32, device=self.device),
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            eb * 132,
            132,
            tpb,
            eb,
            d_pool_u8,
            idx_bt,
            eb * 656,
            3,
            tpb,
            eb,
            is_prefill=True,
            window_size=64,
            topk=64,
            total_d_kv=T,
            max_seqlen_k=T,
            cu_kv_i32=torch.tensor([0, T], dtype=torch.int32, device=self.device),
            ks_i32=torch.zeros((T,), dtype=torch.int32, device=self.device),
            ke_i32=torch.zeros((T,), dtype=torch.int32, device=self.device),
            pregathered_k_fp8=cp_k_fp8,
            pregathered_k_scale=cp_k_sc,
            pregathered_d_kv_mla=cp_d_kv,
        )
        self.assertEqual(tuple(d_kv_out.shape), (T, 1, 576))
        self.assertEqual(tuple(idx_out.shape), (T, 1, 128))
        self.assertTrue(torch.equal(len_out, pos_i32 + 1))

    def test_h_kv_aot_negative_validation_and_wrapper_dispatch(self):
        import rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops as fao
        from rtp_llm.ops.compute_ops import (
            ernie55_h_kv_gather,
            ernie55_h_kv_state_write,
        )

        T, B, rope_len = 8, 2, 128
        swa_tpb, swa_eb = 256, 136
        st_tpb, st_eb = 256, 130
        hca_tpb, hca_eb = 256, 2
        kv_raw = torch.zeros((T, 512), dtype=torch.bfloat16, device=self.device)
        kv_w = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        comp_raw = torch.zeros((T, 1024), dtype=torch.bfloat16, device=self.device)
        comp_ape = torch.zeros((128, 512), dtype=torch.float32, device=self.device)
        freqs_ri = torch.ones((rope_len, 64), dtype=torch.float32, device=self.device)
        pos = torch.arange(T, dtype=torch.int32, device=self.device)
        doc_ids = torch.arange(T, dtype=torch.int32, device=self.device) % B
        req_seq_end = torch.full((B,), 64, dtype=torch.int32, device=self.device)
        swa_bt = torch.ones((B, 2), dtype=torch.int32, device=self.device)
        st_bt = torch.ones((B, 2), dtype=torch.int32, device=self.device)
        kv_out = torch.empty((T, 512), dtype=torch.bfloat16, device=self.device)
        st_out = torch.empty((T, 1024), dtype=torch.float32, device=self.device)
        swa_flat = torch.zeros(
            (4 * swa_eb, 512), dtype=torch.bfloat16, device=self.device
        )
        st_flat = torch.zeros(
            (4 * st_eb, 1024), dtype=torch.float32, device=self.device
        )

        # Bad flat_2d blk_stride
        self.assertFalse(
            ernie55_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_flat,
                swa_bt,
                st_flat,
                st_bt,
                rope_len,
                swa_tpb,
                swa_eb,
                (swa_eb + 2) * 512,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                True,
                True,
                True,
            )
        )
        # Bad 3D size(1) < eb
        swa_3d_short = torch.zeros(
            (4, swa_eb - 1, 512), dtype=torch.bfloat16, device=self.device
        )
        self.assertFalse(
            ernie55_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_3d_short,
                swa_bt,
                st_flat,
                st_bt,
                rope_len,
                swa_tpb,
                swa_eb,
                (swa_eb - 1) * 512,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                True,
                True,
                True,
            )
        )
        # 4D pool tensor rejected
        swa_4d = torch.zeros(
            (2, 2, swa_eb, 512), dtype=torch.bfloat16, device=self.device
        )
        self.assertFalse(
            ernie55_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_4d,
                swa_bt,
                st_flat,
                st_bt,
                rope_len,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                True,
                True,
                True,
            )
        )
        # swa_bt.size(0) < req_seq_end.size(0) and state_bt.size(0) < req_seq_end.size(0)
        self.assertFalse(
            ernie55_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_flat,
                swa_bt[:1],
                st_flat,
                st_bt,
                rope_len,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                True,
                True,
                True,
            )
        )
        self.assertFalse(
            ernie55_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_flat,
                swa_bt,
                st_flat,
                st_bt[:1],
                rope_len,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                True,
                True,
                True,
            )
        )

        # Same negative checks on ernie55_h_kv_gather
        hca_flat = torch.zeros(
            (4 * hca_eb, 512), dtype=torch.bfloat16, device=self.device
        )
        hca_bt = torch.ones((B, 2), dtype=torch.int32, device=self.device)
        req_prefix = torch.zeros((B,), dtype=torch.int32, device=self.device)
        req_len_q = torch.ones((B,), dtype=torch.int32, device=self.device)
        req_start_q = torch.arange(B, dtype=torch.int32, device=self.device)
        dummy = torch.empty((0,), dtype=torch.int32, device=self.device)
        tbl = torch.zeros((B * 160, 512), dtype=torch.bfloat16, device=self.device)
        self.assertFalse(
            ernie55_h_kv_gather(
                swa_flat,
                swa_bt,
                hca_flat,
                hca_bt,
                kv_out[:B],
                req_start_q,
                req_len_q,
                req_prefix,
                req_seq_end,
                dummy,
                dummy,
                tbl,
                B,
                160,
                swa_tpb,
                swa_eb,
                (swa_eb + 2) * 512,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                140,
                160,
                True,
                True,
            )
        )
        self.assertFalse(
            ernie55_h_kv_gather(
                swa_3d_short,
                swa_bt,
                hca_flat,
                hca_bt,
                kv_out[:B],
                req_start_q,
                req_len_q,
                req_prefix,
                req_seq_end,
                dummy,
                dummy,
                tbl,
                B,
                160,
                swa_tpb,
                swa_eb,
                (swa_eb - 1) * 512,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                140,
                160,
                True,
                True,
            )
        )
        self.assertFalse(
            ernie55_h_kv_gather(
                swa_4d,
                swa_bt,
                hca_flat,
                hca_bt,
                kv_out[:B],
                req_start_q,
                req_len_q,
                req_prefix,
                req_seq_end,
                dummy,
                dummy,
                tbl,
                B,
                160,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                hca_tpb,
                hca_eb,
                hca_eb * 512,
                140,
                160,
                True,
                True,
            )
        )

        # Wrapper dispatch via fao._ernie_h_kv_state_write: write_pools_direct=False hits C++ AOT,
        # write_pools_direct=True stays on Triton.
        cpp_calls = []
        triton_calls = []

        class _FakeGridKernel:
            def __getitem__(self, grid):
                return lambda *a, **kw: triton_calls.append((grid, kw))

        with (
            patch.object(
                fao,
                "_CPP_H_KV_STATE_WRITE",
                side_effect=lambda *a: (cpp_calls.append(a), True)[1],
            ),
            patch.object(fao, "_ernie_h_attn_kv_state_write_kernel", _FakeGridKernel()),
        ):
            fao._ernie_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_flat,
                swa_bt,
                st_flat,
                st_bt,
                T,
                rope_len,
                2,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                2,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                write_pools_direct=False,
                emit_state_out=True,
                has_comp=True,
            )
            self.assertEqual(len(cpp_calls), 1)
            self.assertEqual(len(triton_calls), 0)

            fao._ernie_h_kv_state_write(
                kv_raw,
                kv_w,
                comp_raw,
                comp_ape,
                pos,
                doc_ids,
                req_seq_end,
                freqs_ri,
                kv_out,
                st_out,
                swa_flat,
                swa_bt,
                st_flat,
                st_bt,
                T,
                rope_len,
                2,
                swa_tpb,
                swa_eb,
                swa_eb * 512,
                2,
                st_tpb,
                st_eb,
                st_eb * 1024,
                1e-6,
                write_pools_direct=True,
                emit_state_out=False,
                has_comp=True,
            )
            self.assertEqual(len(cpp_calls), 1)
            self.assertEqual(len(triton_calls), 1)


_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_ROPE_TABLE_ROWS = 8192


def _ref_vha_inv_rope_fp8_quant(
    o: torch.Tensor,
    mix: torch.Tensor | None,
    freqs_ri: torch.Tensor | None,
    pos_i32: torch.Tensor | None,
    *,
    nope_dim: int,
    n_groups: int,
    is_identity: bool,
    scale_ue8m0: bool,
    eps: float = 1e-4,
    group_major_m_buf: int = 0,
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
                else (
                    (0, d_per_group // 512)
                    if n_groups == 1
                    else (0, n_groups, d_per_group // 512)
                )
            )
            s_dtype = torch.int32
        else:
            s_shape = (
                (0, d_per_group // 128)
                if n_groups == 1
                else (0, n_groups, d_per_group // 128)
            )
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
            [
                y[:, :, :nope_dim],
                torch.stack([new_even, new_odd], dim=-1).reshape(
                    num_tokens, num_heads, -1
                ),
            ],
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
        q = (
            (y_chunks / scales.unsqueeze(-1))
            .clamp(-_FP8_MAX, _FP8_MAX)
            .to(torch.float8_e4m3fn)
        )
        tma_t = (
            group_major_m_buf if group_major_m_buf > 0 else ((num_tokens + 3) // 4) * 4
        )
        packed_k = d_per_group // 512
        exp_g = exp.reshape(num_tokens, n_groups, packed_k, 4)
        shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=o.device)
        packed = (exp_g << shifts).sum(dim=-1).to(torch.int32)
        scale_storage = torch.zeros(
            (n_groups, packed_k, tma_t), dtype=torch.int32, device=o.device
        )
        scale_storage[:, :, :num_tokens] = packed.permute(1, 2, 0)
        fp8_out = q.reshape(num_tokens, n_groups, d_per_group)
        if group_major_m_buf > 0:
            fp8_gmk = torch.empty(
                (n_groups, tma_t, d_per_group),
                dtype=torch.float8_e4m3fn,
                device=o.device,
            )
            fp8_gmk[:, :num_tokens, :] = fp8_out.permute(1, 0, 2)
            return fp8_gmk, scale_storage.transpose(1, 2)
        scale_view = scale_storage.transpose(1, 2)[:, :num_tokens, :]
        if n_groups == 1:
            return fp8_out.squeeze(1), scale_view.squeeze(0)
        return fp8_out, scale_view.transpose(0, 1)
    else:
        q = (
            (y_chunks / scale_raw.unsqueeze(-1))
            .clamp(-_FP8_MAX, _FP8_MAX)
            .to(torch.float8_e4m3fn)
        )
        tma_t = ((num_tokens + 3) // 4) * 4
        num_sf_k = d_per_group // 128
        scale_storage = torch.zeros(
            (n_groups, num_sf_k, tma_t), dtype=torch.float32, device=o.device
        )
        scale_storage[:, :, :num_tokens] = scale_raw.reshape(
            num_tokens, n_groups, num_sf_k
        ).permute(1, 2, 0)
        fp8_out = q.reshape(num_tokens, n_groups, d_per_group)
        scale_out = scale_storage.permute(2, 0, 1)[:num_tokens, :, :]
        if n_groups == 1:
            return fp8_out.squeeze(1), scale_out.squeeze(1)
        return fp8_out, scale_out


def _dequant_fp8_vha(
    fp8: torch.Tensor, scale: torch.Tensor, head_dim: int, n_groups: int
) -> torch.Tensor:
    t = fp8.shape[0]
    fp8_2d = fp8.reshape(t, n_groups, -1)
    if scale.dtype == torch.int32:
        s_3d = scale.reshape(t, n_groups, -1)
        shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=fp8.device)
        exp = (s_3d.unsqueeze(-1) >> shifts) & 0xFF
        sf = (exp << 23).view(torch.float32).reshape(t, n_groups, -1)
    else:
        sf = scale.reshape(t, n_groups, -1)
    return (fp8_2d.float().reshape(t, n_groups, -1, 128) * sf.unsqueeze(-1)).reshape(
        t, -1
    )


def _ref_sigmoid_gate_mul_fp8_quant(
    z_2d: torch.Tensor,
    gate_2d: torch.Tensor,
    *,
    scale_ue8m0: bool,
    eps: float = 1e-4,
):
    m_rows, k_dim = z_2d.shape
    num_groups = k_dim // 128
    gate_sig = torch.sigmoid(gate_2d.float()).to(torch.bfloat16).float()
    y_f32 = (z_2d.float() * gate_sig).to(torch.bfloat16).float()
    y_chunks = y_f32.reshape(m_rows, num_groups, 128)
    absmax = y_chunks.abs().amax(dim=-1).clamp(min=eps)
    scale_raw = absmax * (1.0 / _FP8_MAX)
    if scale_ue8m0:
        bits = scale_raw.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        exp = exp.clamp(1, 254)
        scales = (exp << 23).view(torch.float32)
        q = (
            (y_chunks / scales.unsqueeze(-1))
            .clamp(-_FP8_MAX, _FP8_MAX)
            .to(torch.float8_e4m3fn)
        )
        tma_m = ((m_rows + 3) // 4) * 4
        packed_k = num_groups // 4
        exp_g = exp.reshape(m_rows, packed_k, 4)
        shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=z_2d.device)
        packed = (exp_g << shifts).sum(dim=-1).to(torch.int32)
        storage = torch.zeros((packed_k, tma_m), dtype=torch.int32, device=z_2d.device)
        storage[:, :m_rows] = packed.transpose(0, 1)
        scale_out = storage.transpose(0, 1)[:m_rows, :]
    else:
        q = (
            (y_chunks / scale_raw.unsqueeze(-1))
            .clamp(-_FP8_MAX, _FP8_MAX)
            .to(torch.float8_e4m3fn)
        )
        tma_m = ((m_rows + 3) // 4) * 4
        storage = torch.zeros(
            (num_groups, tma_m), dtype=torch.float32, device=z_2d.device
        )
        storage[:, :m_rows] = scale_raw.transpose(0, 1)
        scale_out = storage.transpose(0, 1)[:m_rows, :]
    return q.reshape(m_rows, k_dim), scale_out


def _ref_h_q_norm_rope(
    q_raw: torch.Tensor,
    pos_i32: torch.Tensor,
    freqs_ri: torch.Tensor,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    num_tokens = int(q_raw.shape[0])
    if num_tokens == 0:
        return torch.empty((0, 64, 512), dtype=torch.bfloat16, device=q_raw.device)
    q = q_raw.reshape(num_tokens, 64, 512).float()
    rstd = torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + norm_eps)
    qn = q * rstd
    safe_p = pos_i32.long().clamp(0, freqs_ri.shape[0] - 1)
    fr = freqs_ri.index_select(0, safe_p)
    cos_v = fr[:, None, :, 0]
    sin_v = fr[:, None, :, 1]
    tail = qn[:, :, 448:].to(torch.bfloat16).float().reshape(num_tokens, 64, 32, 2)
    even, odd = tail[..., 0], tail[..., 1]
    re = (even * cos_v - odd * sin_v).to(torch.bfloat16)
    ro = (odd * cos_v + even * sin_v).to(torch.bfloat16)
    rot_tail = torch.stack([re, ro], dim=-1).reshape(num_tokens, 64, 64)
    return torch.cat([qn[:, :, :448].to(torch.bfloat16), rot_tail], dim=-1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestErnie55VhaGateParity(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    @torch.inference_mode()
    def test_01_vha_identity_helper(self) -> None:
        """Init-time helper works on CUDA and CPU; repeat calls match."""
        g = torch.Generator(device=self.device).manual_seed(2026)
        v = (
            torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32)
            * 0.1
        )
        self.assertFalse(is_vha_identity(v))
        self.assertFalse(is_vha_identity(v))
        self.assertTrue(is_vha_identity(torch.zeros_like(v)))
        self.assertTrue(is_vha_identity(torch.zeros((64, 16), dtype=torch.float32)))

    @torch.inference_mode()
    def test_02_parity_and_no_sync(self) -> None:
        g = torch.Generator(device=self.device).manual_seed(2026)
        u = (
            torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32)
            * 0.1
        )
        v = (
            torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32)
            * 0.1
        )
        mix = build_vha_matrix(u, v, dtype=torch.bfloat16)

        theta = (
            torch.arange(0, 32, device=self.device, dtype=torch.float32) * 0.01 + 0.001
        )
        steps = torch.arange(
            0, _ROPE_TABLE_ROWS, device=self.device, dtype=torch.float32
        )
        freqs_cis = torch.polar(
            torch.ones((_ROPE_TABLE_ROWS, 32), device=self.device),
            torch.outer(steps, theta),
        )
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()

        cases = [
            (512, 448, True, True, 8, False, True, 0, 1),
            (512, 448, True, True, 8, True, True, 0, 1),
            (512, 448, True, False, 8, False, True, 0, 1),
            (512, 448, True, False, 8, False, True, 0, 4),
            (512, 448, False, False, 8, False, True, 0, 1),
            (512, 448, False, False, 1, True, True, 0, 1),
            (512, 448, True, True, 8, False, False, 0, 1),
            (512, 448, True, True, 8, True, False, 0, 1),
            (512, 448, True, True, 8, False, True, 128, 1),
            (256, 192, True, True, 1, False, True, 0, 1),
            (256, 192, True, True, 1, True, True, 0, 1),
            (256, 192, False, False, 1, False, True, 0, 1),
            (256, 192, False, False, 4, False, False, 0, 1),
        ]
        token_counts = (0, 1, 3, 4, 8, 17, 31, 32, 33, 56, 64, 65, 129, 257, 1025, 4097)

        for (
            head_dim,
            nope_dim,
            has_rope,
            use_pos,
            n_groups,
            is_id,
            ue8m0,
            gmk_buf,
            q_len,
        ) in cases:
            for num_tokens in token_counts:
                if gmk_buf > 0 and (num_tokens > gmk_buf or num_tokens == 0):
                    continue
                if (
                    has_rope
                    and not use_pos
                    and num_tokens > 0
                    and num_tokens % q_len != 0
                ):
                    continue
                if has_rope and not use_pos and num_tokens > _ROPE_TABLE_ROWS:
                    continue
                o = torch.randn(
                    (num_tokens, 64, head_dim),
                    generator=g,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                pos = (
                    (
                        torch.arange(num_tokens, device=self.device, dtype=torch.int32)
                        * 7
                    )
                    % 1024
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
                    D=head_dim,
                    rope=has_rope,
                    pos_tbl=use_pos,
                    G=n_groups,
                    is_id=is_id,
                    ue8m0=ue8m0,
                    gmk=gmk_buf,
                    T=num_tokens,
                ):
                    ref_fp8, ref_s = _ref_vha_inv_rope_fp8_quant(
                        o,
                        mix,
                        (
                            freqs_ri
                            if use_pos
                            else (
                                torch.view_as_real(f_row_arg)
                                if f_row_arg is not None
                                else None
                            )
                        ),
                        pos,
                        nope_dim=nope_dim,
                        n_groups=n_groups,
                        is_identity=is_id,
                        scale_ue8m0=ue8m0,
                        group_major_m_buf=gmk_buf,
                    )

                    with (
                        patch.object(
                            torch.Tensor,
                            "item",
                            side_effect=AssertionError(".item() in forward"),
                        ),
                        patch.object(
                            torch.cuda,
                            "synchronize",
                            side_effect=AssertionError("sync in forward"),
                        ),
                    ):
                        if use_pos:
                            cand_fp8, cand_s = ernie_vha_inv_rope_fp8_quant(
                                o,
                                nope_dim=nope_dim,
                                pos_i32=pos,
                                freqs_table_ri=f_arg,
                                n_groups=n_groups,
                                vha_mix=None if is_id else mix,
                                is_identity=is_id,
                                scale_ue8m0=ue8m0,
                                group_major_m_buf=gmk_buf,
                            )
                        else:
                            cand_fp8, cand_s = ernie_vha_inv_rope_fp8_quant(
                                o,
                                nope_dim=nope_dim,
                                freqs_row=f_row_arg,
                                n_groups=n_groups,
                                vha_mix=None if is_id else mix,
                                is_identity=is_id,
                                scale_ue8m0=ue8m0,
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
                            s_full = torch.empty(
                                0, dtype=cand_s.dtype, device=self.device
                            ).set_(
                                cand_s.untyped_storage(),
                                0,
                                (cand_s.shape[1], tma_t),
                                (tma_t, 1),
                            )
                            tail_s = s_full[:, num_tokens:]
                        else:
                            s_full = torch.empty(
                                0, dtype=cand_s.dtype, device=self.device
                            ).set_(
                                cand_s.untyped_storage(),
                                0,
                                (n_groups, cand_s.shape[2], tma_t),
                                (cand_s.shape[2] * tma_t, tma_t, 1),
                            )
                            tail_s = s_full[:, :, num_tokens:]
                        self.assertTrue(
                            torch.all(tail_s == 0),
                            f"Non-zero scale padding at T={num_tokens}",
                        )

                    if gmk_buf > 0:
                        dq_cand = _dequant_fp8_vha(
                            cand_fp8[:, :num_tokens, :].transpose(0, 1),
                            cand_s[:, :num_tokens, :].transpose(0, 1),
                            head_dim,
                            n_groups,
                        )
                        dq_ref = _dequant_fp8_vha(
                            ref_fp8[:, :num_tokens, :].transpose(0, 1),
                            ref_s[:, :num_tokens, :].transpose(0, 1),
                            head_dim,
                            n_groups,
                        )
                    else:
                        dq_cand = _dequant_fp8_vha(cand_fp8, cand_s, head_dim, n_groups)
                        dq_ref = _dequant_fp8_vha(ref_fp8, ref_s, head_dim, n_groups)

                    if is_id and not has_rope:
                        self.assertTrue(
                            torch.equal(
                                (
                                    cand_fp8.view(torch.uint8)[:, :num_tokens]
                                    if gmk_buf > 0
                                    else cand_fp8.view(torch.uint8)
                                ),
                                (
                                    ref_fp8.view(torch.uint8)[:, :num_tokens]
                                    if gmk_buf > 0
                                    else ref_fp8.view(torch.uint8)
                                ),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                cand_s[:, :num_tokens] if gmk_buf > 0 else cand_s,
                                ref_s[:, :num_tokens] if gmk_buf > 0 else ref_s,
                            )
                        )
                    else:
                        cos = float(
                            torch.nn.functional.cosine_similarity(
                                dq_cand.flatten(), dq_ref.flatten(), dim=0
                            ).item()
                        )
                        rel = float(
                            (dq_cand - dq_ref).norm().item()
                            / max(dq_ref.norm().item(), 1e-8)
                        )
                        self.assertGreater(cos, 0.9999, f"cos={cos}")
                        self.assertLess(rel, 0.015, f"rel={rel}")

        # CUDA Graph capture + replay check on T=56
        o_cg = torch.randn(
            (56, 64, 512), generator=g, device=self.device, dtype=torch.bfloat16
        )
        pos_cg = (torch.arange(56, device=self.device, dtype=torch.int32) * 3) % 1024
        ernie_vha_inv_rope_fp8_quant(
            o_cg,
            nope_dim=448,
            pos_i32=pos_cg,
            freqs_table_ri=freqs_ri,
            n_groups=8,
            vha_mix=mix,
            is_identity=False,
            scale_ue8m0=True,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fp8_cg, s_cg = ernie_vha_inv_rope_fp8_quant(
                o_cg,
                nope_dim=448,
                pos_i32=pos_cg,
                freqs_table_ri=freqs_ri,
                n_groups=8,
                vha_mix=mix,
                is_identity=False,
                scale_ue8m0=True,
            )
        o_new = torch.randn_like(o_cg)
        o_cg.copy_(o_new)
        graph.replay()
        torch.cuda.synchronize()
        fp8_exp, s_exp = ernie_vha_inv_rope_fp8_quant(
            o_new,
            nope_dim=448,
            pos_i32=pos_cg,
            freqs_table_ri=freqs_ri,
            n_groups=8,
            vha_mix=mix,
            is_identity=False,
            scale_ue8m0=True,
        )
        self.assertTrue(
            torch.equal(fp8_cg.view(torch.uint8), fp8_exp.view(torch.uint8))
        )
        self.assertTrue(torch.equal(s_cg, s_exp))

        # Parity for ernie_vha_sigmoid_gate_mul_fp8_quant and ernie_sigmoid_gate_mul_fp8_quant
        for d_dim in (128, 256, 512):
            for num_tokens in (1, 8, 56, 65, 513):
                o_d = torch.randn(
                    (num_tokens, 64, d_dim),
                    generator=g,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                gate_d = torch.randn(
                    (num_tokens, 64 * d_dim),
                    generator=g,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                for is_id in (False, True):
                    for ue8m0 in (True, False):
                        cand_fp8, cand_s = ernie_vha_sigmoid_gate_mul_fp8_quant(
                            o_d,
                            gate_d,
                            vha_mix=mix,
                            is_identity=is_id,
                            scale_ue8m0=ue8m0,
                        )
                        if is_id:
                            ref_v = o_d.float()
                        else:
                            ref_v = torch.einsum(
                                "kh,thd->tkd", mix.float(), o_d.float()
                            )
                        ref_v_bf16 = ref_v.to(torch.bfloat16)
                        ref_fp8, ref_s = ernie_sigmoid_gate_mul_fp8_quant(
                            ref_v_bf16.reshape(num_tokens, -1),
                            gate_d,
                            scale_ue8m0=ue8m0,
                        )
                        dq_c = _dequant_fp8_vha(cand_fp8, cand_s, d_dim, 1)
                        dq_r = _dequant_fp8_vha(ref_fp8, ref_s, d_dim, 1)
                        cos = float(
                            torch.nn.functional.cosine_similarity(
                                dq_c.flatten(), dq_r.flatten(), dim=0
                            ).item()
                        )
                        self.assertGreater(
                            cos,
                            0.9999,
                            f"vha_sig_gate D={d_dim} T={num_tokens} cos={cos}",
                        )

    @torch.inference_mode()
    def test_03_sig_gate_and_q_norm_rope_parity(self) -> None:
        g = torch.Generator(device=self.device).manual_seed(2027)
        theta = (
            torch.arange(0, 32, device=self.device, dtype=torch.float32) * 0.01 + 0.001
        )
        steps = torch.arange(
            0, _ROPE_TABLE_ROWS, device=self.device, dtype=torch.float32
        )
        freqs_cis = torch.polar(
            torch.ones((_ROPE_TABLE_ROWS, 32), device=self.device),
            torch.outer(steps, theta),
        )
        freqs_ri = torch.view_as_real(freqs_cis).contiguous()

        for k_dim in (8192, 16384):
            for num_tokens in (0, 1, 3, 8, 17, 33, 56, 65, 257, 4097):
                z = torch.randn(
                    (num_tokens, k_dim),
                    generator=g,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                buf = torch.randn(
                    (num_tokens, 32768 + k_dim),
                    generator=g,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                _, gate_strided = buf.split((32768, k_dim), dim=-1)
                gate_contig = gate_strided.contiguous()
                for gate_in in (gate_strided, gate_contig):
                    for ue8m0 in (True, False):
                        with self.subTest(
                            kernel="sig_gate_fp8",
                            K=k_dim,
                            T=num_tokens,
                            ue8m0=ue8m0,
                            strided=not gate_in.is_contiguous(),
                        ):
                            with (
                                patch.object(
                                    torch.Tensor,
                                    "item",
                                    side_effect=AssertionError(".item() in forward"),
                                ),
                                patch.object(
                                    torch.cuda,
                                    "synchronize",
                                    side_effect=AssertionError("sync in forward"),
                                ),
                            ):
                                cand_fp8, cand_s = ernie_sigmoid_gate_mul_fp8_quant(
                                    z, gate_in, scale_ue8m0=ue8m0
                                )
                            if num_tokens == 0:
                                self.assertEqual(cand_fp8.shape, (0, k_dim))
                                self.assertEqual(cand_s.shape[0], 0)
                                continue
                            ref_fp8, ref_s = _ref_sigmoid_gate_mul_fp8_quant(
                                z, gate_in, scale_ue8m0=ue8m0
                            )
                            dq_c = _dequant_fp8_vha(cand_fp8, cand_s, k_dim, 1)
                            dq_r = _dequant_fp8_vha(ref_fp8, ref_s, k_dim, 1)
                            cos = float(
                                torch.nn.functional.cosine_similarity(
                                    dq_c.flatten(), dq_r.flatten(), dim=0
                                ).item()
                            )
                            rel = float(
                                (dq_c - dq_r).norm().item()
                                / max(dq_r.norm().item(), 1e-8)
                            )
                            self.assertGreater(
                                cos,
                                0.9999,
                                f"sig_gate K={k_dim} T={num_tokens} cos={cos}",
                            )
                            self.assertLess(
                                rel,
                                0.015,
                                f"sig_gate K={k_dim} T={num_tokens} rel={rel}",
                            )
                            tma_m = ((num_tokens + 3) // 4) * 4
                            if tma_m > num_tokens:
                                s_full = torch.empty(
                                    0, dtype=cand_s.dtype, device=self.device
                                ).set_(
                                    cand_s.untyped_storage(),
                                    0,
                                    (cand_s.shape[1], tma_m),
                                    (tma_m, 1),
                                )
                                self.assertTrue(torch.all(s_full[:, num_tokens:] == 0))

        # z_is_gmr=True path check
        z_gmr = torch.randn(
            (8, 64, 1024), generator=g, device=self.device, dtype=torch.bfloat16
        )
        gate_gmr = torch.randn(
            (53, 8192), generator=g, device=self.device, dtype=torch.bfloat16
        )
        cand_fp8, cand_s = ernie_sigmoid_gate_mul_fp8_quant(
            z_gmr, gate_gmr, scale_ue8m0=True, z_is_gmr=True
        )
        z_dense = z_gmr[:, :53, :].permute(1, 0, 2).reshape(53, 8192)
        ref_fp8, ref_s = _ref_sigmoid_gate_mul_fp8_quant(
            z_dense, gate_gmr, scale_ue8m0=True
        )
        dq_c = _dequant_fp8_vha(cand_fp8, cand_s, 8192, 1)
        dq_r = _dequant_fp8_vha(ref_fp8, ref_s, 8192, 1)
        self.assertGreater(
            float(
                torch.nn.functional.cosine_similarity(
                    dq_c.flatten(), dq_r.flatten(), dim=0
                ).item()
            ),
            0.9999,
        )

        # CUDA graph check for sig_gate_fp8
        z_cg = torch.randn(
            (64, 8192), generator=g, device=self.device, dtype=torch.bfloat16
        )
        g_cg = torch.randn(
            (64, 8192), generator=g, device=self.device, dtype=torch.bfloat16
        )
        ernie_sigmoid_gate_mul_fp8_quant(z_cg, g_cg, scale_ue8m0=True)
        torch.cuda.synchronize()
        graph_sg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_sg):
            sg_fp8_cg, sg_s_cg = ernie_sigmoid_gate_mul_fp8_quant(
                z_cg, g_cg, scale_ue8m0=True
            )
        z_cg.copy_(torch.randn_like(z_cg))
        g_cg.copy_(torch.randn_like(g_cg))
        graph_sg.replay()
        torch.cuda.synchronize()
        sg_fp8_exp, sg_s_exp = ernie_sigmoid_gate_mul_fp8_quant(
            z_cg, g_cg, scale_ue8m0=True
        )
        self.assertTrue(
            torch.equal(sg_fp8_cg.view(torch.uint8), sg_fp8_exp.view(torch.uint8))
        )
        self.assertTrue(torch.equal(sg_s_cg, sg_s_exp))

        # ERNIE-5.5 H-layer ernie_h_q_norm_rope parity + CUDA Graph + vs Triton
        for num_tokens in (0, 1, 3, 8, 56, 65, 255, 256, 257, 4097):
            buf = torch.randn(
                (num_tokens, 32768 + 8192),
                generator=g,
                device=self.device,
                dtype=torch.bfloat16,
            )
            q_strided, _ = buf.split((32768, 8192), dim=-1)
            q_contig = q_strided.contiguous()
            pos = (
                torch.arange(num_tokens, device=self.device, dtype=torch.int32) * 5
            ) % _ROPE_TABLE_ROWS
            for q_in in (q_strided, q_contig):
                with self.subTest(
                    kernel="q_norm_rope", T=num_tokens, strided=not q_in.is_contiguous()
                ):
                    with (
                        patch.object(
                            torch.Tensor,
                            "item",
                            side_effect=AssertionError(".item() in forward"),
                        ),
                        patch.object(
                            torch.cuda,
                            "synchronize",
                            side_effect=AssertionError("sync in forward"),
                        ),
                    ):
                        cand_q = ernie_h_q_norm_rope(q_in, pos, freqs_ri, 1e-6)
                    self.assertEqual(tuple(cand_q.shape), (num_tokens, 64, 512))
                    if num_tokens == 0:
                        continue
                    ref_q = _ref_h_q_norm_rope(q_in, pos, freqs_ri, 1e-6)
                    tri_q = ernie_h_q_norm_rope_triton(q_in, pos, freqs_ri, 1e-6)
                    for cmp_name, cmp_q in (("fp32_ref", ref_q), ("triton", tri_q)):
                        c_f = cand_q.float().flatten()
                        r_f = cmp_q.float().flatten()
                        cos = float(
                            torch.nn.functional.cosine_similarity(
                                c_f, r_f, dim=0
                            ).item()
                        )
                        rel = float(
                            (c_f - r_f).norm().item() / max(r_f.norm().item(), 1e-8)
                        )
                        self.assertGreater(
                            cos,
                            0.99999,
                            f"q_norm_rope vs {cmp_name} T={num_tokens} cos={cos}",
                        )
                        self.assertLess(
                            rel,
                            0.005,
                            f"q_norm_rope vs {cmp_name} T={num_tokens} rel={rel}",
                        )

        q_cg = torch.randn(
            (56, 32768), generator=g, device=self.device, dtype=torch.bfloat16
        )
        p_cg = (
            torch.arange(56, device=self.device, dtype=torch.int32) * 3
        ) % _ROPE_TABLE_ROWS
        ernie_h_q_norm_rope(q_cg, p_cg, freqs_ri, 1e-6)
        torch.cuda.synchronize()
        graph_q = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_q):
            q_rot_cg = ernie_h_q_norm_rope(q_cg, p_cg, freqs_ri, 1e-6)
        q_cg.copy_(torch.randn_like(q_cg))
        graph_q.replay()
        torch.cuda.synchronize()
        q_rot_exp = ernie_h_q_norm_rope(q_cg, p_cg, freqs_ri, 1e-6)
        self.assertTrue(
            torch.equal(q_rot_cg.view(torch.uint16), q_rot_exp.view(torch.uint16))
        )

        # BF16 helpers ernie_vha_inv_rope & ernie_sigmoid_gate_mul parity
        mix = build_vha_matrix(
            torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32)
            * 0.1,
            torch.randn((64, 16), generator=g, device=self.device, dtype=torch.float32)
            * 0.1,
            dtype=torch.bfloat16,
        )
        for num_tokens in (0, 1, 56, 257):
            o_b = torch.randn(
                (num_tokens, 64, 512),
                generator=g,
                device=self.device,
                dtype=torch.bfloat16,
            )
            f_row = freqs_ri[: max(1, num_tokens)].contiguous()
            vha_out = ernie_vha_inv_rope(
                o_b,
                vha_mix=mix,
                freqs_row=freqs_cis[:num_tokens] if num_tokens > 0 else None,
                nope_dim=448,
                is_identity=False,
            )
            self.assertEqual(tuple(vha_out.shape), (num_tokens, 64, 512))
            if num_tokens > 0:
                ref_v = torch.einsum("kh,thd->tkd", mix.float(), o_b.float())
                tail = ref_v[:, :, 448:].reshape(num_tokens, 64, 32, 2)
                c_v, s_v = f_row[:, None, :, 0], f_row[:, None, :, 1]
                ne = tail[..., 0] * c_v + tail[..., 1] * s_v
                no = tail[..., 1] * c_v - tail[..., 0] * s_v
                ref_v = torch.cat(
                    [
                        ref_v[:, :, :448],
                        torch.stack([ne, no], dim=-1).reshape(num_tokens, 64, 64),
                    ],
                    dim=-1,
                )
                self.assertGreater(
                    float(
                        torch.nn.functional.cosine_similarity(
                            vha_out.float().flatten(), ref_v.flatten(), dim=0
                        ).item()
                    ),
                    0.99999,
                )
            z_b = torch.randn(
                (num_tokens, 8192),
                generator=g,
                device=self.device,
                dtype=torch.bfloat16,
            )
            g_b = torch.randn(
                (num_tokens, 8192),
                generator=g,
                device=self.device,
                dtype=torch.bfloat16,
            )
            sg_out = ernie_sigmoid_gate_mul(z_b, g_b)
            self.assertEqual(tuple(sg_out.shape), (num_tokens, 8192))
            if num_tokens > 0:
                ref_sg = (
                    z_b.float() * torch.sigmoid(g_b.float()).to(torch.bfloat16).float()
                )
                self.assertGreater(
                    float(
                        torch.nn.functional.cosine_similarity(
                            sg_out.float().flatten(), ref_sg.flatten(), dim=0
                        ).item()
                    ),
                    0.99999,
                )

    @torch.inference_mode()
    def test_d_layer_cp_kq_split_parity(self) -> None:
        """Verify D-layer K-only + Q-only split produces bit-exact parity vs combined launch."""
        if (
            not torch.cuda.is_available()
            or is_sm12x(self.device)
            or is_sm90(self.device)
        ):
            return
        from rtp_llm.models_py.modules.ernie55.sparse_attn import d_indexer_attn as dia
        from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_d_attn import (
            _ernie_d_attn_q_kv_rope_write_kernel,
        )

        g = torch.Generator(device=self.device).manual_seed(7731)

        # D-layer K-only + Q-only split vs combined call (T=1024 -> exercises blocked kernel)
        T = 1024
        q_raw = torch.randn(
            (T, 64 * 256), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_raw = torch.randn(
            (T, 576), dtype=torch.bfloat16, device=self.device, generator=g
        )
        kv_a_norm = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        freqs_ri = torch.zeros((2048, 32, 2), dtype=torch.float32, device=self.device)
        freqs_ri[..., 0] = 1.0
        pos_i32 = torch.arange(T, dtype=torch.int32, device=self.device)
        doc_i32 = torch.zeros((T,), dtype=torch.int32, device=self.device)
        dummy_i32 = torch.zeros((4,), dtype=torch.int32, device=self.device)
        dummy_u8 = torch.zeros((1, 256 * 656), dtype=torch.uint8, device=self.device)

        q_idx_raw = torch.randn(
            (T, 64 * 128), dtype=torch.bfloat16, device=self.device, generator=g
        )
        idx_kw_raw = torch.randn(
            (T, 128 + 64), dtype=torch.bfloat16, device=self.device, generator=g
        )
        ln_w = torch.ones((128,), dtype=torch.float32, device=self.device)
        ln_b = torch.zeros((128,), dtype=torch.float32, device=self.device)
        had_mat = dia.build_hadamard_128_bf16(self.device)
        idx_bt = torch.arange(1, 6, dtype=torch.int32, device=self.device).unsqueeze(0)
        dummy_pool_fp8 = torch.zeros(
            (6, 256 * 132), dtype=torch.uint8, device=self.device
        ).view(torch.float8_e4m3fn)
        dummy_pool_f32 = dummy_pool_fp8.view(torch.float32)

        packed_ref = torch.empty((T, 400), dtype=torch.bfloat16, device=self.device)
        q_nope_ref = torch.empty((64, T, 192), dtype=torch.bfloat16, device=self.device)
        q_abs_ref = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=self.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri.view(2048, 64),
            q_nope_ref,
            q_abs_ref,
            dummy_u8,
            dummy_i32,
            packed_ref,
            T,
            q_raw.stride(0),
            q_nope_ref.stride(0),
            kv_a_raw.stride(0),
            400,
            int(freqs_ri.shape[0]),
            0,
            0,
            256,
            256,
            656,
            1e-6,
            q_abs_ref,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=True,
            num_warps=4,
        )
        k_fp8_ref = packed_ref.view(torch.uint8)[:, 656:784].view(torch.float8_e4m3fn)
        k_sf_ref = packed_ref.view(torch.float32)[:, 196]
        q_ref, w_ref = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_pool_fp8,
            dummy_pool_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            k_fp8_out=k_fp8_ref,
            k_scale_out=k_sf_ref,
            write_paged=False,
        )

        packed_split = torch.empty((T, 400), dtype=torch.bfloat16, device=self.device)
        q_nope_split = torch.empty(
            (64, T, 192), dtype=torch.bfloat16, device=self.device
        )
        q_abs_split = torch.empty(
            (T, 64, 576), dtype=torch.bfloat16, device=self.device
        )
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 1)](
            q_raw,
            kv_a_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri.view(2048, 64),
            q_nope_split,
            q_abs_split,
            dummy_u8,
            dummy_i32,
            packed_split,
            T,
            q_raw.stride(0),
            q_nope_split.stride(0),
            kv_a_raw.stride(0),
            400,
            int(freqs_ri.shape[0]),
            0,
            0,
            256,
            256,
            656,
            1e-6,
            q_abs_split,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=True,
            DO_Q=False,
            num_warps=4,
        )
        k_fp8_s = packed_split.view(torch.uint8)[:, 656:784].view(torch.float8_e4m3fn)
        k_sf_s = packed_split.view(torch.float32)[:, 196]
        dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_pool_fp8,
            dummy_pool_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            k_fp8_out=k_fp8_s,
            k_scale_out=k_sf_s,
            write_paged=False,
            need_q_score=False,
        )
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 8)](
            q_raw,
            q_raw,
            kv_a_norm,
            pos_i32,
            doc_i32,
            freqs_ri.view(2048, 64),
            q_nope_split,
            q_abs_split,
            dummy_u8,
            dummy_i32,
            q_abs_split,
            T,
            q_raw.stride(0),
            q_nope_split.stride(0),
            1,
            1,
            int(freqs_ri.shape[0]),
            0,
            0,
            256,
            256,
            656,
            1e-6,
            q_abs_split,
            HEADS_PER_CTA=8,
            DO_KV=False,
            WRITE_PAGED=False,
            WRITE_CONTIG=False,
            FP8_PAGED=True,
            DO_Q=True,
            num_warps=4,
        )
        q_split, w_split = dia.ernie_d_indexer_fused_ln_rope_had_quant_cache(
            q_idx_raw,
            idx_kw_raw,
            ln_w,
            ln_b,
            pos_i32,
            doc_i32,
            freqs_ri,
            had_mat,
            dummy_pool_fp8,
            dummy_pool_f32,
            idx_bt,
            256 * 132,
            132,
            256,
            256,
            num_idx_heads=64,
            write_paged=False,
            skip_k=True,
        )
        self.assertTrue(
            torch.equal(
                packed_split.view(torch.uint8)[:, :788],
                packed_ref.view(torch.uint8)[:, :788],
            )
        )
        self.assertTrue(torch.equal(q_nope_split, q_nope_ref))
        self.assertTrue(torch.equal(q_abs_split[:, :, 512:], q_abs_ref[:, :, 512:]))
        self.assertTrue(torch.equal(q_split.view(torch.uint8), q_ref.view(torch.uint8)))
        self.assertTrue(torch.equal(w_split, w_ref))


if __name__ == "__main__":
    unittest.main()
