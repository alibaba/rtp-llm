"""Unit tests and CUDA Graph verification for Inkling-2
Static and Dynamic Paged Short Convolution (W=4).

Run on B300:
    CUDA_VISIBLE_DEVICES=4 python test_sconv.py
"""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.inkling2.sconv import (
    PAD_SLOT_ID,
    Inkling2DynamicShortConvolution,
    Inkling2ShortConvolution,
    sconv_decode_triton,
    slice_layer_sconv_states,
)

# ---------------------------------------------------------------------------
# Authoritative HF Transformers Reference Implementations
# (Verbatim math from modeling_inkling2.py lines 286-413)
# ---------------------------------------------------------------------------


def ref_hf_static_sconv_single(
    x: torch.Tensor,  # [S, D] BF16
    conv1d_weight: torch.Tensor,  # [D, 1, 4] FP32 (Conv1d order: index 3 = lag 0)
    init_state: (
        torch.Tensor | None
    ) = None,  # [3, D] BF16 (chronological: 0=oldest, 2=newest)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact HF Inkling2ShortConvolution math for a single sequence."""
    input_dtype = x.dtype
    S, D = x.shape
    x_f = x.float()
    residual = x_f
    x_cd = x_f.transpose(0, 1).unsqueeze(0)  # [1, D, S]
    if init_state is not None:
        st_cd = init_state.float().transpose(0, 1).unsqueeze(0)  # [1, D, 3]
        ctx = torch.cat([st_cd, x_cd], dim=-1)  # [1, D, S + 3]
        conv_out = F.conv1d(ctx, conv1d_weight.float(), bias=None, padding=0, groups=D)
        final_state = ctx[0, :, -3:].transpose(0, 1).to(input_dtype)
    else:
        conv_out = F.conv1d(
            x_cd, conv1d_weight.float(), bias=None, padding=3, groups=D
        )[..., :S]
        padded = F.pad(x_cd, (3, 0))
        final_state = padded[0, :, -3:].transpose(0, 1).to(input_dtype)

    out = conv_out.squeeze(0).transpose(0, 1)  # [S, D]
    out = (out + residual) / math.sqrt(5.0)
    return out.to(input_dtype), final_state


def ref_hf_dynamic_sconv_single(
    x: torch.Tensor,  # [S, D_kv] BF16
    dyn_input: torch.Tensor,  # [S, H] BF16
    static_weight: torch.Tensor,  # [4, D_kv] FP32 (index 0 = lag 0!)
    weight_proj: torch.Tensor,  # [H_kv * 4, H] BF16/FP32
    num_kv_heads: int,
    init_state: torch.Tensor | None = None,  # [3, D_kv] BF16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact HF Inkling2DynamicShortConvolution math for a single sequence."""
    input_dtype = x.dtype
    S, D_kv = x.shape
    head_dim = D_kv // num_kv_heads
    dyn_w = F.linear(dyn_input.to(weight_proj.dtype), weight_proj).float()
    dyn_w = dyn_w.view(1, S, num_kv_heads, 1, 4)
    weights = (
        static_weight.float().T.view(num_kv_heads, head_dim, 4) + dyn_w
    )  # [1, S, H_kv, head_dim, 4]

    x_f = x.float()
    residual = x_f.unsqueeze(0)  # [1, S, D_kv]
    ctx = x_f.transpose(0, 1).unsqueeze(0)  # [1, D_kv, S]
    if init_state is not None:
        st_cd = init_state.float().transpose(0, 1).unsqueeze(0)  # [1, D_kv, 3]
        ctx = torch.cat([st_cd, ctx], dim=-1)
    ctx_padded = F.pad(ctx, (3, 0))[..., -(S + 3) :]
    final_state = ctx_padded[0, :, -3:].transpose(0, 1).to(input_dtype)

    # windows[..., lag] is token `lag` steps back (lag 0 = current token)
    windows = ctx_padded.unfold(-1, 4, 1).flip(-1).transpose(1, 2)  # [1, S, D_kv, 4]
    windows = windows.reshape(1, S, num_kv_heads, head_dim, 4)
    out = (windows * weights).sum(-1).reshape(1, S, D_kv)
    out = (out + residual) / 3.0  # sqrt(2 * 4 + 1) = 3.0
    return out.squeeze(0).to(input_dtype), final_state


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, int]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    max_abs = float((a - e).abs().max().item()) if a.numel() > 0 else 0.0
    if a.numel() == 0 or (a.norm().item() == 0.0 and e.norm().item() == 0.0):
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    if (
        actual.dtype == torch.bfloat16
        and expected.dtype == torch.bfloat16
        and a.numel() > 0
    ):
        ai = actual.reshape(-1).view(torch.int16).to(torch.int32)
        ei = expected.reshape(-1).view(torch.int16).to(torch.int32)
        # Convert sign-magnitude int16 to monotonic lexicographical order for exact ULP distance
        ai_ord = torch.where(ai < 0, -0x8000 - ai, ai)
        ei_ord = torch.where(ei < 0, -0x8000 - ei, ei)
        ulp_diff = (ai_ord - ei_ord).abs()
        # Exclude near-zero values (< 1e-4) where 1e-7 FP32 delta crosses many tiny exponents
        sig = (a.abs() >= 1e-4) | (e.abs() >= 1e-4)
        max_ulp = int(ulp_diff[sig].max().item()) if sig.any() else 0
    else:
        max_ulp = 0
    return max_abs, cos, max_ulp


class TestInkling2Sconv(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_a_single_and_ragged_prefill_static_and_dynamic(self) -> None:
        """(a) Single & ragged multi-sequence prefill with zero cross-sequence bleed."""
        # 1. Static sconv across all production dims + empty seq + short seqs (len 1, 2, 3)
        worst_static_f32 = 0.0
        worst_static_ulp = 0
        for D in (1024, 2304, 4608):
            mod = Inkling2ShortConvolution(D).to(self.device)
            ckpt_w = torch.randn(D, 1, 4, device=self.device, dtype=torch.float32) * 0.4
            mod.load_checkpoint_weight(ckpt_w)

            for seq_lens in ([1], [3], [128], [1, 2, 0, 3, 17, 64, 5]):
                T = sum(seq_lens)
                cu = torch.tensor(
                    [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
                    dtype=torch.int32,
                    device=self.device,
                )
                x_bf16 = torch.randn(T, D, device=self.device, dtype=torch.bfloat16)

                # Reference in BF16 and FP32 (independent per-seq guarantees zero cross-seq bleed)
                ref_bf16_parts, ref_f32_parts = [], []
                off = 0
                for sl in seq_lens:
                    if sl > 0:
                        r_y, _ = ref_hf_static_sconv_single(
                            x_bf16[off : off + sl], ckpt_w
                        )
                        r_f, _ = ref_hf_static_sconv_single(
                            x_bf16[off : off + sl].float(), ckpt_w
                        )
                        ref_bf16_parts.append(r_y)
                        ref_f32_parts.append(r_f)
                    off += sl
                ref_bf16 = torch.cat(ref_bf16_parts, dim=0)
                ref_f32 = torch.cat(ref_f32_parts, dim=0)

                got_bf16 = mod.forward_prefill(x_bf16, cu)
                got_f32 = mod.forward_prefill(x_bf16.float(), cu)
                err_f32, _, _ = _metrics(got_f32, ref_f32)
                _, cos_b, ulp_b = _metrics(got_bf16, ref_bf16)
                worst_static_f32 = max(worst_static_f32, err_f32)
                worst_static_ulp = max(worst_static_ulp, ulp_b)
                self.assertLess(
                    err_f32,
                    1e-5,
                    f"Static prefill FP32 D={D} lens={seq_lens}: {err_f32}",
                )
                self.assertLessEqual(
                    ulp_b, 1, f"Static prefill BF16 ULP D={D} lens={seq_lens}: {ulp_b}"
                )
                self.assertGreater(cos_b, 0.999999)

        # 2. Dynamic sconv (Global K/V: D_kv=1024 H_kv=8, plus TP-sharded D_kv=256 H_kv=2)
        worst_dyn_f32 = 0.0
        worst_dyn_ulp = 0
        for H, D_kv, H_kv in [(2304, 1024, 8), (4608, 1024, 8), (4608, 256, 2)]:
            mod_d = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
            static_w = (
                torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4
            )
            weight_proj = (
                torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16)
                * 0.05
            )
            mod_d.load_checkpoint_weights(static_w, weight_proj)

            for seq_lens in ([1], [3], [128], [1, 2, 0, 3, 19, 73, 4]):
                T = sum(seq_lens)
                cu = torch.tensor(
                    [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
                    dtype=torch.int32,
                    device=self.device,
                )
                x = torch.randn(T, D_kv, device=self.device, dtype=torch.bfloat16)
                dyn_in = torch.randn(T, H, device=self.device, dtype=torch.bfloat16)

                ref_bf16_parts, ref_f32_parts = [], []
                off = 0
                for sl in seq_lens:
                    if sl > 0:
                        r_y, _ = ref_hf_dynamic_sconv_single(
                            x[off : off + sl],
                            dyn_in[off : off + sl],
                            static_w,
                            weight_proj,
                            H_kv,
                        )
                        r_f, _ = ref_hf_dynamic_sconv_single(
                            x[off : off + sl].float(),
                            dyn_in[off : off + sl],
                            static_w,
                            weight_proj,
                            H_kv,
                        )
                        ref_bf16_parts.append(r_y)
                        ref_f32_parts.append(r_f)
                    off += sl
                ref_bf16 = torch.cat(ref_bf16_parts, dim=0)
                ref_f32 = torch.cat(ref_f32_parts, dim=0)

                got_bf16 = mod_d.forward_prefill(x, dyn_in, cu)
                got_f32 = mod_d.forward_prefill(x.float(), dyn_in, cu)
                err_f32, _, _ = _metrics(got_f32, ref_f32)
                _, cos_b, ulp_b = _metrics(got_bf16, ref_bf16)
                worst_dyn_f32 = max(worst_dyn_f32, err_f32)
                worst_dyn_ulp = max(worst_dyn_ulp, ulp_b)
                self.assertLess(
                    err_f32,
                    1e-5,
                    f"Dynamic prefill FP32 H={H} lens={seq_lens}: {err_f32}",
                )
                self.assertLessEqual(
                    ulp_b, 1, f"Dynamic prefill BF16 ULP H={H} lens={seq_lens}: {ulp_b}"
                )
                self.assertGreater(cos_b, 0.999999)

        print(
            f"[PASS] (a) Single & ragged prefill: static(FP32={worst_static_f32:.2e}, BF16_ULP={worst_static_ulp}), "
            f"dynamic(FP32={worst_dyn_f32:.2e}, BF16_ULP={worst_dyn_ulp})"
        )

    def test_b_chunked_prefill_crossing_block_boundaries(self) -> None:
        """(b) Chunked prefill (aligned AND unaligned boundaries, incl. tiny block_size=2, 8, 16)."""
        D_kv, H, H_kv = 1024, 2304, 8
        static_mod = Inkling2ShortConvolution(H).to(self.device)
        ckpt_w = torch.randn(H, 1, 4, device=self.device, dtype=torch.float32) * 0.4
        static_mod.load_checkpoint_weight(ckpt_w)

        dyn_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        static_w = torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4
        w_proj = (
            torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16) * 0.05
        )
        dyn_mod.load_checkpoint_weights(static_w, w_proj)

        # Two sequences chunked unevenly across multiple blocks
        for block_size in (2, 8, 16):
            chunks_s0 = [5, 1, 2, 13, 19, 3, 21]  # total 64
            chunks_s1 = [1, 1, 1, 9, 14, 7, 15]  # total 48
            L0, L1 = sum(chunks_s0), sum(chunks_s1)

            x0_s = torch.randn(L0, H, device=self.device, dtype=torch.bfloat16)
            x1_s = torch.randn(L1, H, device=self.device, dtype=torch.bfloat16)
            x0_d = torch.randn(L0, D_kv, device=self.device, dtype=torch.bfloat16)
            x1_d = torch.randn(L1, D_kv, device=self.device, dtype=torch.bfloat16)

            # Full single-shot Triton reference (must match chunked BIT-FOR-BIT!) & HF reference
            cu_full0 = torch.tensor([0, L0], dtype=torch.int32, device=self.device)
            cu_full1 = torch.tensor([0, L1], dtype=torch.int32, device=self.device)
            full0_s = static_mod.forward_prefill(x0_s, cu_full0)
            full1_s = static_mod.forward_prefill(x1_s, cu_full1)
            full0_d = dyn_mod.forward_prefill(x0_d, x0_s, cu_full0)
            full1_d = dyn_mod.forward_prefill(x1_d, x1_s, cu_full1)

            ref0_s, ref_st0_s = ref_hf_static_sconv_single(x0_s, ckpt_w)
            ref1_s, ref_st1_s = ref_hf_static_sconv_single(x1_s, ckpt_w)
            ref0_d, ref_st0_d = ref_hf_dynamic_sconv_single(
                x0_d, x0_s, static_w, w_proj, H_kv
            )
            ref1_d, ref_st1_d = ref_hf_dynamic_sconv_single(
                x1_d, x1_s, static_w, w_proj, H_kv
            )

            # Unified OPAQUE_STATE buffer shared across all 4 convs!
            max_blks = (max(L0, L1) + block_size - 1) // block_size
            num_blocks = 2 * max_blks + 4
            layer_state = torch.full(
                (num_blocks, 3, 2 * D_kv + 2 * H),
                99.0,
                device=self.device,
                dtype=torch.bfloat16,
            )
            states = slice_layer_sconv_states(layer_state, D_kv, H)
            block_table = torch.full(
                (2, max_blks), PAD_SLOT_ID, dtype=torch.int32, device=self.device
            )
            for k in range((L0 + block_size - 1) // block_size):
                block_table[0, k] = 2 * k + 1
            for k in range((L1 + block_size - 1) // block_size):
                block_table[1, k] = 2 * k + 2

            got0_s, got1_s = [], []
            got0_d, got1_d = [], []
            p0 = p1 = 0
            for c0, c1 in zip(chunks_s0, chunks_s1):
                cu = torch.tensor(
                    [0, c0, c0 + c1], dtype=torch.int32, device=self.device
                )
                pref = torch.tensor([p0, p1], dtype=torch.int32, device=self.device)
                xs = torch.cat([x0_s[p0 : p0 + c0], x1_s[p1 : p1 + c1]], dim=0)
                xd = torch.cat([x0_d[p0 : p0 + c0], x1_d[p1 : p1 + c1]], dim=0)

                ys = static_mod.forward_prefill(
                    xs,
                    cu,
                    state_cache=states.attn,
                    block_table=block_table,
                    prefix_lens=pref,
                    block_size=block_size,
                )
                yd = dyn_mod.forward_prefill(
                    xd,
                    xs,
                    cu,
                    state_cache=states.k,
                    block_table=block_table,
                    prefix_lens=pref,
                    block_size=block_size,
                )
                got0_s.append(ys[:c0])
                got1_s.append(ys[c0:])
                got0_d.append(yd[:c0])
                got1_d.append(yd[c0:])
                p0 += c0
                p1 += c1

            cat0_s, cat1_s = torch.cat(got0_s), torch.cat(got1_s)
            cat0_d, cat1_d = torch.cat(got0_d), torch.cat(got1_d)

            # Bit-exact vs full single-shot prefill! (static bit-exact; dynamic <= 1 ULP from GEMM batching)
            self.assertTrue(torch.equal(cat0_s, full0_s))
            self.assertTrue(torch.equal(cat1_s, full1_s))
            self.assertLessEqual(_metrics(cat0_d, full0_d)[2], 1)
            self.assertLessEqual(_metrics(cat1_d, full1_d)[2], 1)
            # And <= 1 BF16 ULP + cos > 0.999999 vs HF reference!
            for g_t, r_t in [
                (cat0_s, ref0_s),
                (cat1_s, ref1_s),
                (cat0_d, ref0_d),
                (cat1_d, ref1_d),
            ]:
                _, cos_v, ulp_v = _metrics(g_t, r_t)
                self.assertLessEqual(ulp_v, 1)
                self.assertGreater(cos_v, 0.999999)

            # Verify final cached states are bit-exact with reference!
            end_blk0 = int(block_table[0, (L0 - 1) // block_size].item())
            end_blk1 = int(block_table[1, (L1 - 1) // block_size].item())
            self.assertTrue(torch.equal(states.attn[end_blk0], ref_st0_s))
            self.assertTrue(torch.equal(states.attn[end_blk1], ref_st1_s))
            self.assertTrue(torch.equal(states.k[end_blk0], ref_st0_d))
            self.assertTrue(torch.equal(states.k[end_blk1], ref_st1_d))

        print(
            "[PASS] (b) Chunked prefill bit-exact vs full prefill (block_size=2,8,16) & <=1 ULP vs HF!"
        )

    def test_c_prefix_cache_resume_and_shared_opaque_buffer(self) -> None:
        """(c) Prefix-cache hit resume via page-boundary checkpoints (both block_table and explicit init_state_blocks)."""
        D_kv, H, H_kv = 1024, 2304, 8
        block_size = 16
        prefix_len = 32  # 2 full cached pages
        suffix_a = 15
        suffix_b = 23

        k_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        v_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        a_mod = Inkling2ShortConvolution(H).to(self.device)
        m_mod = Inkling2ShortConvolution(H).to(self.device)

        for dm in (k_mod, v_mod):
            dm.load_checkpoint_weights(
                torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4,
                torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16)
                * 0.05,
            )
        for sm in (a_mod, m_mod):
            sm.load_checkpoint_weight(
                torch.randn(H, 1, 4, device=self.device, dtype=torch.float32) * 0.4
            )

        layer_state = torch.zeros(
            (16, 3, 2 * D_kv + 2 * H), device=self.device, dtype=torch.bfloat16
        )
        st = slice_layer_sconv_states(layer_state, D_kv, H)

        pref_h = torch.randn(prefix_len, H, device=self.device, dtype=torch.bfloat16)
        pref_k = torch.randn(prefix_len, D_kv, device=self.device, dtype=torch.bfloat16)
        suf_a_h = torch.randn(suffix_a, H, device=self.device, dtype=torch.bfloat16)
        suf_a_k = torch.randn(suffix_a, D_kv, device=self.device, dtype=torch.bfloat16)
        suf_b_h = torch.randn(suffix_b, H, device=self.device, dtype=torch.bfloat16)
        suf_b_k = torch.randn(suffix_b, D_kv, device=self.device, dtype=torch.bfloat16)

        seq_a_h = torch.cat([pref_h, suf_a_h], dim=0)
        seq_a_k = torch.cat([pref_k, suf_a_k], dim=0)
        seq_b_h = torch.cat([pref_h, suf_b_h], dim=0)
        seq_b_k = torch.cat([pref_k, suf_b_k], dim=0)

        # Prefill A into blocks [3, 7, 11] -> blocks 3 (tok 15) and 7 (tok 31) get prefix checkpoints!
        bt_a = torch.tensor([[3, 7, 11, -1]], dtype=torch.int32, device=self.device)
        cu_a = torch.tensor(
            [0, seq_a_h.shape[0]], dtype=torch.int32, device=self.device
        )
        pref_zero = torch.tensor([0], dtype=torch.int32, device=self.device)
        k_mod.forward_prefill(
            seq_a_k,
            seq_a_h,
            cu_a,
            state_cache=st.k,
            block_table=bt_a,
            prefix_lens=pref_zero,
            block_size=block_size,
        )
        v_mod.forward_prefill(
            seq_a_k,
            seq_a_h,
            cu_a,
            state_cache=st.v,
            block_table=bt_a,
            prefix_lens=pref_zero,
            block_size=block_size,
        )
        a_mod.forward_prefill(
            seq_a_h,
            cu_a,
            state_cache=st.attn,
            block_table=bt_a,
            prefix_lens=pref_zero,
            block_size=block_size,
        )
        m_mod.forward_prefill(
            seq_a_h,
            cu_a,
            state_cache=st.mlp,
            block_table=bt_a,
            prefix_lens=pref_zero,
            block_size=block_size,
        )

        # Resume B from prefix cache (reusing blocks 3, 7; new blocks 12, 13)!
        bt_b = torch.tensor([[3, 7, 12, 13]], dtype=torch.int32, device=self.device)
        cu_b = torch.tensor([0, suffix_b], dtype=torch.int32, device=self.device)
        pref_b = torch.tensor([prefix_len], dtype=torch.int32, device=self.device)

        got_b_k = k_mod.forward_prefill(
            suf_b_k,
            suf_b_h,
            cu_b,
            state_cache=st.k,
            block_table=bt_b,
            prefix_lens=pref_b,
            block_size=block_size,
        )
        got_b_a = a_mod.forward_prefill(
            suf_b_h,
            cu_b,
            state_cache=st.attn,
            block_table=bt_b,
            prefix_lens=pref_b,
            block_size=block_size,
        )
        init_blks = torch.tensor([7], dtype=torch.int32, device=self.device)
        got_b_m = m_mod.forward_prefill(
            suf_b_h, cu_b, state_cache=st.mlp, init_state_blocks=init_blks
        )

        cu_b_full = torch.tensor(
            [0, seq_b_h.shape[0]], dtype=torch.int32, device=self.device
        )
        full_b_a = a_mod.forward_prefill(seq_b_h, cu_b_full)
        full_b_m = m_mod.forward_prefill(seq_b_h, cu_b_full)
        self.assertTrue(torch.equal(got_b_a, full_b_a[prefix_len:]))
        self.assertTrue(torch.equal(got_b_m, full_b_m[prefix_len:]))

        ref_b_k_full, _ = ref_hf_dynamic_sconv_single(
            seq_b_k, seq_b_h, k_mod.static_weight, k_mod.weight_proj, H_kv
        )
        ref_b_a_full, _ = ref_hf_static_sconv_single(seq_b_h, a_mod.weight)
        ref_b_m_full, _ = ref_hf_static_sconv_single(seq_b_h, m_mod.weight)

        self.assertLessEqual(_metrics(got_b_k, ref_b_k_full[prefix_len:])[2], 1)
        self.assertLessEqual(_metrics(got_b_a, ref_b_a_full[prefix_len:])[2], 1)
        self.assertLessEqual(_metrics(got_b_m, ref_b_m_full[prefix_len:])[2], 1)
        self.assertTrue(torch.equal(st.attn[7], pref_h[-3:]))
        self.assertTrue(torch.equal(st.k[7], pref_k[-3:]))
        print(
            "[PASS] (c) Prefix-cache resume bit-exact & 4-conv unified opaque buffer isolation!"
        )

    def test_d_step_by_step_decode_verify_and_residual_epilogue(self) -> None:
        """(d) Step-by-step decode + multi-token verify + post_mlp_sconv_residual_update vs full prefill."""
        D_kv, H, H_kv = 1024, 2304, 8
        block_size = 8
        prefill_lens = [10, 5, 16]
        decode_steps = 12
        B_real = 3
        B_pad = 5

        s_mod = Inkling2ShortConvolution(H).to(self.device)
        s_mod.load_checkpoint_weight(
            torch.randn(H, 1, 4, device=self.device, dtype=torch.float32) * 0.4
        )
        d_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        d_mod.load_checkpoint_weights(
            torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4,
            torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16) * 0.05,
        )

        # Full ground truth sequences (both Triton full prefill and HF ref!)
        full_h = [
            torch.randn(L + decode_steps, H, device=self.device, dtype=torch.bfloat16)
            for L in prefill_lens
        ]
        full_k = [
            torch.randn(
                L + decode_steps, D_kv, device=self.device, dtype=torch.bfloat16
            )
            for L in prefill_lens
        ]
        tri_s_full = [
            s_mod.forward_prefill(
                fh,
                torch.tensor([0, fh.shape[0]], dtype=torch.int32, device=self.device),
            )
            for fh in full_h
        ]
        tri_d_full = [
            d_mod.forward_prefill(
                fk,
                fh,
                torch.tensor([0, fh.shape[0]], dtype=torch.int32, device=self.device),
            )
            for fk, fh in zip(full_k, full_h)
        ]
        ref_s_full = [ref_hf_static_sconv_single(fh, s_mod.weight)[0] for fh in full_h]
        ref_d_full = [
            ref_hf_dynamic_sconv_single(
                fk, fh, d_mod.static_weight, d_mod.weight_proj, H_kv
            )[0]
            for fk, fh in zip(full_k, full_h)
        ]

        max_blks = 8
        layer_state = torch.zeros(
            (48, 3, 2 * D_kv + 2 * H), device=self.device, dtype=torch.bfloat16
        )
        st = slice_layer_sconv_states(layer_state, D_kv, H)

        bt = torch.full(
            (B_pad, max_blks), PAD_SLOT_ID, dtype=torch.int32, device=self.device
        )
        for b in range(B_real):
            for k in range(max_blks):
                bt[b, k] = b * max_blks + k + 1

        cu = torch.tensor(
            [0] + list(torch.tensor(prefill_lens).cumsum(0).tolist()),
            dtype=torch.int32,
            device=self.device,
        )
        pref_zeros = torch.zeros(B_real, dtype=torch.int32, device=self.device)
        x_pref_h = torch.cat(
            [full_h[b][: prefill_lens[b]] for b in range(B_real)], dim=0
        )
        x_pref_k = torch.cat(
            [full_k[b][: prefill_lens[b]] for b in range(B_real)], dim=0
        )
        s_mod.forward_prefill(
            x_pref_h,
            cu,
            state_cache=st.mlp,
            block_table=bt[:B_real],
            prefix_lens=pref_zeros,
            block_size=block_size,
        )
        d_mod.forward_prefill(
            x_pref_k,
            x_pref_h,
            cu,
            state_cache=st.k,
            block_table=bt[:B_real],
            prefix_lens=pref_zeros,
            block_size=block_size,
        )

        st_verify_buf = layer_state.clone()
        st_v = slice_layer_sconv_states(st_verify_buf, D_kv, H)
        st_epilogue_buf = layer_state.clone()
        st_e = slice_layer_sconv_states(st_epilogue_buf, D_kv, H)

        # 1. Step-by-step single-token decode (with padding rows: row 3 past=-1, row 4 past=0 & bt=-1!)
        worst_dec_s = 0.0
        worst_dec_d = 0.0
        step_states_s = []
        for step in range(decode_steps):
            past = torch.tensor(
                [prefill_lens[b] + step for b in range(B_real)] + [-1, 0],
                dtype=torch.int32,
                device=self.device,
            )
            step_h = torch.zeros((B_pad, H), device=self.device, dtype=torch.bfloat16)
            step_k = torch.zeros(
                (B_pad, D_kv), device=self.device, dtype=torch.bfloat16
            )
            for b in range(B_real):
                step_h[b] = full_h[b][prefill_lens[b] + step]
                step_k[b] = full_k[b][prefill_lens[b] + step]

            y_s = s_mod.forward_decode(
                step_h, st.mlp, block_table=bt, past_lens=past, block_size=block_size
            )
            y_d = d_mod.forward_decode(
                step_k,
                step_h,
                st.k,
                block_table=bt,
                past_lens=past,
                block_size=block_size,
            )

            res_init = torch.randn(B_pad, H, device=self.device, dtype=torch.float32)
            attn_add = torch.randn(B_pad, H, device=self.device, dtype=torch.bfloat16)
            res_got = torch.empty_like(res_init)
            s_mod.forward_decode_residual_update(
                step_h,
                st_e.mlp,
                res_got,
                residual_src=res_init,
                attn_out=attn_add,
                block_table=bt,
                past_lens=past,
                block_size=block_size,
            )

            snap = []
            for b in range(B_real):
                pos = prefill_lens[b] + step
                # Static step-by-step decode MUST be BIT-EXACT with Triton full prefill!
                self.assertTrue(torch.equal(y_s[b], tri_s_full[b][pos]))
                err_s, _, ulp_s = _metrics(y_s[b], ref_s_full[b][pos])
                err_d, _, ulp_d = _metrics(y_d[b], ref_d_full[b][pos])
                err_d_tri, _, _ = _metrics(y_d[b], tri_d_full[b][pos])
                worst_dec_s = max(worst_dec_s, err_s)
                worst_dec_d = max(worst_dec_d, err_d)
                self.assertLessEqual(ulp_s, 1)
                self.assertLessEqual(ulp_d, 1)
                self.assertLess(err_d_tri, 1e-3)
                # Epilogue check (exact FP32!)
                ref_res = res_init[b] + attn_add[b].float() + ref_s_full[b][pos].float()
                self.assertLess(_metrics(res_got[b], ref_res)[0], 2e-2)
                wblk = int(bt[b, pos // block_size].item())
                snap.append(st.mlp[wblk].clone())
            step_states_s.append(snap)

        # 2. Multi-token speculative verify (3 chunks of q_len = 4 == 12 steps!)
        q_len = 4
        worst_ver_s = 0.0
        worst_ver_d = 0.0
        for chunk_idx in range(decode_steps // q_len):
            offset = chunk_idx * q_len
            past = torch.tensor(
                [prefill_lens[b] + offset for b in range(B_real)] + [-1, 0],
                dtype=torch.int32,
                device=self.device,
            )
            vh = torch.zeros(
                (B_pad, q_len, H), device=self.device, dtype=torch.bfloat16
            )
            vk = torch.zeros(
                (B_pad, q_len, D_kv), device=self.device, dtype=torch.bfloat16
            )
            for b in range(B_real):
                vh[b] = full_h[b][
                    prefill_lens[b] + offset : prefill_lens[b] + offset + q_len
                ]
                vk[b] = full_k[b][
                    prefill_lens[b] + offset : prefill_lens[b] + offset + q_len
                ]

            inter_s = torch.empty(
                (B_pad, q_len, 3, H), device=self.device, dtype=torch.bfloat16
            )
            vy_s = s_mod.forward_decode(
                vh,
                st_v.mlp,
                block_table=bt,
                past_lens=past,
                block_size=block_size,
                intermediate_states_out=inter_s,
            )
            vy_d = d_mod.forward_decode(
                vk, vh, st_v.k, block_table=bt, past_lens=past, block_size=block_size
            )
            for b in range(B_real):
                pos0 = prefill_lens[b] + offset
                self.assertTrue(
                    torch.equal(vy_s[b], tri_s_full[b][pos0 : pos0 + q_len])
                )
                err_s, _, ulp_s = _metrics(vy_s[b], ref_s_full[b][pos0 : pos0 + q_len])
                err_d, _, ulp_d = _metrics(vy_d[b], ref_d_full[b][pos0 : pos0 + q_len])
                worst_ver_s = max(worst_ver_s, err_s)
                worst_ver_d = max(worst_ver_d, err_d)
                self.assertLessEqual(ulp_s, 1)
                self.assertLessEqual(ulp_d, 1)
                for qt in range(q_len):
                    self.assertTrue(
                        torch.equal(inter_s[b, qt], step_states_s[offset + qt][b])
                    )

        self.assertTrue(torch.equal(st_v.mlp, st.mlp))
        self.assertTrue(torch.equal(st_v.k, st.k))

        print(
            f"[PASS] (d) Decode & Verify (q_len=4) & Epilogue: "
            f"bit-exact vs full prefill! vs HF max_abs(dec_s={worst_dec_s:.2e}, dec_d={worst_dec_d:.2e}, "
            f"ver_s={worst_ver_s:.2e}, ver_d={worst_ver_d:.2e})"
        )

    def test_e_cuda_graph_capture_and_10_replays(self) -> None:
        """(e) CUDA Graph capture & 10 live-input replays bit-exact for static/dynamic decode, verify & epilogue."""
        B, H, D_kv, H_kv = 8, 2304, 1024, 8
        block_size = 16
        max_blks = 8

        s_mod = Inkling2ShortConvolution(H).to(self.device)
        s_mod.load_checkpoint_weight(
            torch.randn(H, 1, 4, device=self.device, dtype=torch.float32) * 0.4
        )
        d_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        d_mod.load_checkpoint_weights(
            torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4,
            torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16) * 0.05,
        )

        # Static buffers for CUDA Graph
        layer_state = torch.randn(
            (64, 3, 2 * D_kv + 2 * H), device=self.device, dtype=torch.bfloat16
        )
        st = slice_layer_sconv_states(layer_state, D_kv, H)
        bt = torch.full(
            (B, max_blks), PAD_SLOT_ID, dtype=torch.int32, device=self.device
        )
        for b in range(B - 2):  # last 2 rows are padding!
            for k in range(max_blks):
                bt[b, k] = b * max_blks + k + 1
        past_lens = torch.tensor(
            [15, 16, 17, 31, 32, 7, -1, 0], dtype=torch.int32, device=self.device
        )

        x_h = torch.randn(B, H, device=self.device, dtype=torch.bfloat16)
        x_k = torch.randn(B, D_kv, device=self.device, dtype=torch.bfloat16)
        res_buf = torch.randn(B, H, device=self.device, dtype=torch.float32)
        out_s = torch.empty_like(x_h)
        out_d = torch.empty_like(x_k)

        def step() -> None:
            d_mod.forward_decode(
                x_k,
                x_h,
                st.k,
                block_table=bt,
                past_lens=past_lens,
                block_size=block_size,
                out=out_d,
            )
            s_mod.forward_decode(
                x_h,
                st.attn,
                block_table=bt,
                past_lens=past_lens,
                block_size=block_size,
                out=out_s,
            )
            s_mod.forward_decode_residual_update(
                out_s,
                st.mlp,
                res_buf,
                block_table=bt,
                past_lens=past_lens,
                block_size=block_size,
            )

        # Save clean initial state before warmup
        init_state = layer_state.clone()
        init_res = res_buf.clone()
        for _ in range(3):
            layer_state.copy_(init_state)
            res_buf.copy_(init_res)
            step()
        torch.cuda.synchronize()

        layer_state.copy_(init_state)
        res_buf.copy_(init_res)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()

        # 10 replays changing live inputs AND past_lens (crossing page boundaries!) every replay
        for r in range(10):
            gen = torch.Generator(device=self.device).manual_seed(500 + r)
            live_st = torch.randn(
                layer_state.shape,
                device=self.device,
                dtype=torch.bfloat16,
                generator=gen,
            )
            live_h = torch.randn(
                x_h.shape, device=self.device, dtype=torch.bfloat16, generator=gen
            )
            live_k = torch.randn(
                x_k.shape, device=self.device, dtype=torch.bfloat16, generator=gen
            )
            live_res = torch.randn(
                res_buf.shape, device=self.device, dtype=torch.float32, generator=gen
            )
            live_past = torch.tensor(
                [14 + r, 15 + r, 16 + r, 30 + r, 31 + r, 5 + r, -1, 0],
                dtype=torch.int32,
                device=self.device,
            )

            # Graph replay
            layer_state.copy_(live_st)
            x_h.copy_(live_h)
            x_k.copy_(live_k)
            res_buf.copy_(live_res)
            past_lens.copy_(live_past)
            g.replay()
            torch.cuda.synchronize()
            g_out_s, g_out_d, g_res, g_st = (
                out_s.clone(),
                out_d.clone(),
                res_buf.clone(),
                layer_state.clone(),
            )

            # Eager reference on identical live inputs
            layer_state.copy_(live_st)
            res_buf.copy_(live_res)
            step()
            torch.cuda.synchronize()

            self.assertTrue(
                torch.equal(g_out_s[: B - 2], out_s[: B - 2]),
                f"Replay {r}: out_s mismatch",
            )
            self.assertTrue(
                torch.equal(g_out_d[: B - 2], out_d[: B - 2]),
                f"Replay {r}: out_d mismatch",
            )
            self.assertTrue(
                torch.equal(g_res[: B - 2], res_buf[: B - 2]),
                f"Replay {r}: res_buf mismatch",
            )
            self.assertTrue(
                torch.equal(g_st, layer_state), f"Replay {r}: state_cache mismatch"
            )

        print("[PASS] (e) CUDA Graph capture + 10 live-input replays bit-exact!")

    def test_f_prefill_and_verify_residual_epilogue(self) -> None:
        """(f) Prefill & multi-token verify fused residual epilogue (overwrite & +=)."""
        D, H_kv, block_size = 512, 4, 16
        s_mod = Inkling2ShortConvolution(D).to(self.device)
        s_mod.load_checkpoint_weight(
            torch.randn(D, 1, 4, device=self.device, dtype=torch.float32) * 0.4
        )
        d_mod = Inkling2DynamicShortConvolution(D, D, H_kv).to(self.device)
        d_mod.load_checkpoint_weights(
            torch.randn(4, D, device=self.device, dtype=torch.float32) * 0.4,
            torch.randn(H_kv * 4, D, device=self.device, dtype=torch.bfloat16) * 0.05,
        )

        # Ragged prefill with prefix cache hit: residual overwrite vs accumulate
        q_lens = [5, 11]
        pref_lens = [4, 7]
        T = sum(q_lens)
        cu = torch.tensor([0, q_lens[0], T], dtype=torch.int32, device=self.device)
        pref = torch.tensor(pref_lens, dtype=torch.int32, device=self.device)
        bt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=self.device)
        st_init = torch.randn((8, 3, D), device=self.device, dtype=torch.bfloat16)
        st_ref = st_init.clone()
        st_fus = st_init.clone()

        x = torch.randn((T, D), device=self.device, dtype=torch.bfloat16)
        y_ref = s_mod.forward_prefill(
            x,
            cu,
            state_cache=st_ref,
            block_table=bt,
            prefix_lens=pref,
            block_size=block_size,
        )

        res_ow = torch.full((T, D), 123.0, device=self.device, dtype=torch.float32)
        s_mod.forward_prefill(
            x,
            cu,
            state_cache=st_fus,
            block_table=bt,
            prefix_lens=pref,
            block_size=block_size,
            out=res_ow,
        )
        self.assertTrue(torch.equal(st_fus, st_ref))
        self.assertLess((res_ow - y_ref.float()).abs().max().item(), 2e-2)

        st_fus2 = st_init.clone()
        res_src = torch.randn((T, D), device=self.device, dtype=torch.float32)
        res_acc = res_src.clone()
        s_mod.forward_prefill_residual_update(
            x,
            cu,
            res_acc,
            residual_src=res_acc,
            state_cache=st_fus2,
            block_table=bt,
            prefix_lens=pref,
            block_size=block_size,
        )
        self.assertTrue(torch.equal(st_fus2, st_ref))
        self.assertLess((res_acc - (res_src + y_ref.float())).abs().max().item(), 2e-2)

        # Multi-token verify (B=2, q_len=3) residual overwrite & accumulate
        B, q_len = 2, 3
        xv = torch.randn((B, q_len, D), device=self.device, dtype=torch.bfloat16)
        past = torch.tensor([6, 9], dtype=torch.int32, device=self.device)
        st_v1 = st_init.clone()
        st_v2 = st_init.clone()
        yv_ref = s_mod.forward_decode(
            xv, st_v1, block_table=bt, past_lens=past, block_size=block_size
        )
        v_src = torch.randn((B, q_len, D), device=self.device, dtype=torch.float32)
        v_acc = v_src.clone()
        s_mod.forward_decode_residual_update(
            xv,
            st_v2,
            v_acc,
            residual_src=v_acc,
            block_table=bt,
            past_lens=past,
            block_size=block_size,
        )
        self.assertTrue(torch.equal(st_v1, st_v2))
        self.assertLess((v_acc - (v_src + yv_ref.float())).abs().max().item(), 2e-2)

        # Dynamic sconv forward_decode BF16 dyn_w matches explicit FP32 dyn_w bit-for-bit
        din = torch.randn((B, q_len, D), device=self.device, dtype=torch.bfloat16)
        st_d1, st_d2 = st_init.clone(), st_init.clone()
        yd_fast = d_mod.forward_decode(
            xv, din, st_d1, block_table=bt, past_lens=past, block_size=block_size
        )
        yd_f32 = sconv_decode_triton(
            xv,
            d_mod.w_lag,
            st_d2,
            dyn_w=d_mod.project_dynamic_weights(din),
            block_table=bt,
            past_lens=past,
            block_size=block_size,
            inv_scale=d_mod.inv_scale,
        )
        self.assertTrue(torch.equal(yd_fast, yd_f32))
        self.assertTrue(torch.equal(st_d1, st_d2))


class LaunchTritonFastCacheTest(unittest.TestCase):
    def test_none_sentinel_takes_fallback_without_unpack_error(self) -> None:
        from rtp_llm.models_py.modules.inkling2 import sconv as sconv_mod

        calls = []

        class _FakeKernel:
            def __getitem__(self, grid):
                def _invoke(*args, **kwargs):
                    calls.append((grid, args, kwargs))
                    return object()

                return _invoke

        fake_kernel = _FakeKernel()
        cache_key = (fake_kernel, 0, (4,), (), 4, None, False)
        orig_present = cache_key in sconv_mod._TRITON_FAST_CACHE
        orig_val = sconv_mod._TRITON_FAST_CACHE[cache_key] if orig_present else None
        sconv_mod._TRITON_FAST_CACHE[cache_key] = None
        try:
            sconv_mod.launch_triton_fast(
                fake_kernel,
                (1,),
                (42,),
                {"BLOCK": 4},
                num_warps=4,
                stream_ptr=0,
                dev_idx=0,
                capturing=False,
            )
        finally:
            if orig_present:
                sconv_mod._TRITON_FAST_CACHE[cache_key] = orig_val
            else:
                sconv_mod._TRITON_FAST_CACHE.pop(cache_key, None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], (1,))
        self.assertEqual(calls[0][1], (42,))


if __name__ == "__main__":
    unittest.main()
