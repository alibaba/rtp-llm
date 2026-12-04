"""Unit tests and CUDA Graph verification for Inkling-2 Static and Dynamic Short Convolution (W=4)."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.inkling2.sconv import (
    PAD_SLOT_ID,
    Inkling2DynamicShortConvolution,
    Inkling2ShortConvolution,
    slice_layer_sconv_states,
)


def ref_hf_static_sconv_single(
    x: torch.Tensor, conv1d_weight: torch.Tensor, init_state: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    input_dtype = x.dtype
    S, D = x.shape
    x_f = x.float()
    x_cd = x_f.transpose(0, 1).unsqueeze(0)
    if init_state is not None:
        ctx = torch.cat([init_state.float().transpose(0, 1).unsqueeze(0), x_cd], dim=-1)
        conv_out = F.conv1d(ctx, conv1d_weight.float(), bias=None, padding=0, groups=D)
        final_state = ctx[0, :, -3:].transpose(0, 1).to(input_dtype)
    else:
        conv_out = F.conv1d(x_cd, conv1d_weight.float(), bias=None, padding=3, groups=D)[..., :S]
        final_state = F.pad(x_cd, (3, 0))[0, :, -3:].transpose(0, 1).to(input_dtype)
    return ((conv_out.squeeze(0).transpose(0, 1) + x_f) / math.sqrt(5.0)).to(input_dtype), final_state


def ref_hf_dynamic_sconv_single(
    x: torch.Tensor, dyn_input: torch.Tensor, static_weight: torch.Tensor,
    weight_proj: torch.Tensor, num_kv_heads: int, init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_dtype = x.dtype
    S, D_kv = x.shape
    head_dim = D_kv // num_kv_heads
    dyn_w = F.linear(dyn_input.to(weight_proj.dtype), weight_proj).float().view(1, S, num_kv_heads, 1, 4)
    weights = static_weight.float().T.view(num_kv_heads, head_dim, 4) + dyn_w
    x_f = x.float()
    ctx = x_f.transpose(0, 1).unsqueeze(0)
    if init_state is not None:
        ctx = torch.cat([init_state.float().transpose(0, 1).unsqueeze(0), ctx], dim=-1)
    ctx_padded = F.pad(ctx, (3, 0))[..., -(S + 3) :]
    final_state = ctx_padded[0, :, -3:].transpose(0, 1).to(input_dtype)
    windows = ctx_padded.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(1, S, num_kv_heads, head_dim, 4)
    out = ((windows * weights).sum(-1).reshape(1, S, D_kv) + x_f.unsqueeze(0)) / 3.0
    return out.squeeze(0).to(input_dtype), final_state


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, int]:
    a, e = actual.float().reshape(-1), expected.float().reshape(-1)
    max_abs = float((a - e).abs().max().item()) if a.numel() else 0.0
    cos = 1.0 if (a.numel() == 0 or (a.norm().item() == 0.0 and e.norm().item() == 0.0)) else float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    max_ulp = 0
    if actual.dtype == torch.bfloat16 and expected.dtype == torch.bfloat16 and a.numel() > 0:
        ai = actual.reshape(-1).view(torch.int16).to(torch.int32)
        ei = expected.reshape(-1).view(torch.int16).to(torch.int32)
        ai_ord = torch.where(ai < 0, -0x8000 - ai, ai)
        ei_ord = torch.where(ei < 0, -0x8000 - ei, ei)
        sig = (a.abs() >= 1e-4) | (e.abs() >= 1e-4)
        max_ulp = int((ai_ord - ei_ord).abs()[sig].max().item()) if sig.any() else 0
    return max_abs, cos, max_ulp


class TestInkling2Sconv(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_a_single_and_ragged_prefill_static_and_dynamic(self) -> None:
        for D in (1024, 2304, 4608):
            mod = Inkling2ShortConvolution(D).to(self.device)
            ckpt_w = torch.randn(D, 1, 4, device=self.device, dtype=torch.float32) * 0.4
            mod.load_checkpoint_weight(ckpt_w)
            for seq_lens in ([1], [3], [128], [1, 2, 0, 3, 17, 64, 5]):
                cu = torch.tensor([0] + list(torch.tensor(seq_lens).cumsum(0).tolist()), dtype=torch.int32, device=self.device)
                x_bf16 = torch.randn(sum(seq_lens), D, device=self.device, dtype=torch.bfloat16)
                ref_b, ref_f, off = [], [], 0
                for sl in seq_lens:
                    if sl > 0:
                        ref_b.append(ref_hf_static_sconv_single(x_bf16[off : off + sl], ckpt_w)[0])
                        ref_f.append(ref_hf_static_sconv_single(x_bf16[off : off + sl].float(), ckpt_w)[0])
                    off += sl
                self.assertLess(_metrics(mod.forward_prefill(x_bf16.float(), cu), torch.cat(ref_f, dim=0))[0], 1e-5)
                _, cos_b, ulp_b = _metrics(mod.forward_prefill(x_bf16, cu), torch.cat(ref_b, dim=0))
                self.assertLessEqual(ulp_b, 1)
                self.assertGreater(cos_b, 0.999999)

        for H, D_kv, H_kv in [(2304, 1024, 8), (4608, 1024, 8), (4608, 256, 2)]:
            mod_d = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
            static_w = torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4
            weight_proj = torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16) * 0.05
            mod_d.load_checkpoint_weights(static_w, weight_proj)
            for seq_lens in ([1], [3], [128], [1, 2, 0, 3, 19, 73, 4]):
                cu = torch.tensor([0] + list(torch.tensor(seq_lens).cumsum(0).tolist()), dtype=torch.int32, device=self.device)
                x = torch.randn(sum(seq_lens), D_kv, device=self.device, dtype=torch.bfloat16)
                dyn_in = torch.randn(sum(seq_lens), H, device=self.device, dtype=torch.bfloat16)
                ref_b, ref_f, off = [], [], 0
                for sl in seq_lens:
                    if sl > 0:
                        ref_b.append(ref_hf_dynamic_sconv_single(x[off : off + sl], dyn_in[off : off + sl], static_w, weight_proj, H_kv)[0])
                        ref_f.append(ref_hf_dynamic_sconv_single(x[off : off + sl].float(), dyn_in[off : off + sl], static_w, weight_proj, H_kv)[0])
                    off += sl
                self.assertLess(_metrics(mod_d.forward_prefill(x.float(), dyn_in, cu), torch.cat(ref_f, dim=0))[0], 1e-5)
                _, cos_b, ulp_b = _metrics(mod_d.forward_prefill(x, dyn_in, cu), torch.cat(ref_b, dim=0))
                self.assertLessEqual(ulp_b, 1)
                self.assertGreater(cos_b, 0.999999)

    def test_d_step_by_step_decode_verify_and_residual_epilogue(self) -> None:
        D_kv, H, H_kv, block_size = 1024, 2304, 8, 8
        prefill_lens, decode_steps, B_real, B_pad = [10, 5, 16], 12, 3, 5
        s_mod = Inkling2ShortConvolution(H).to(self.device)
        s_mod.load_checkpoint_weight(torch.randn(H, 1, 4, device=self.device, dtype=torch.float32) * 0.4)
        d_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        d_mod.load_checkpoint_weights(
            torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4,
            torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16) * 0.05,
        )
        full_h = [torch.randn(L + decode_steps, H, device=self.device, dtype=torch.bfloat16) for L in prefill_lens]
        full_k = [torch.randn(L + decode_steps, D_kv, device=self.device, dtype=torch.bfloat16) for L in prefill_lens]
        tri_s_full = [s_mod.forward_prefill(fh, torch.tensor([0, fh.shape[0]], dtype=torch.int32, device=self.device)) for fh in full_h]
        tri_d_full = [d_mod.forward_prefill(fk, fh, torch.tensor([0, fh.shape[0]], dtype=torch.int32, device=self.device)) for fk, fh in zip(full_k, full_h)]
        ref_s_full = [ref_hf_static_sconv_single(fh, s_mod.weight)[0] for fh in full_h]
        ref_d_full = [ref_hf_dynamic_sconv_single(fk, fh, d_mod.static_weight, d_mod.weight_proj, H_kv)[0] for fk, fh in zip(full_k, full_h)]

        max_blks = 8
        layer_state = torch.zeros((48, 3, 2 * D_kv + 2 * H), device=self.device, dtype=torch.bfloat16)
        st = slice_layer_sconv_states(layer_state, D_kv, H)
        bt = torch.full((B_pad, max_blks), PAD_SLOT_ID, dtype=torch.int32, device=self.device)
        for b in range(B_real):
            bt[b] = torch.arange(b * max_blks + 1, (b + 1) * max_blks + 1, dtype=torch.int32, device=self.device)
        cu = torch.tensor([0] + list(torch.tensor(prefill_lens).cumsum(0).tolist()), dtype=torch.int32, device=self.device)
        pref_zeros = torch.zeros(B_real, dtype=torch.int32, device=self.device)
        x_pref_h = torch.cat([full_h[b][: prefill_lens[b]] for b in range(B_real)], dim=0)
        x_pref_k = torch.cat([full_k[b][: prefill_lens[b]] for b in range(B_real)], dim=0)
        s_mod.forward_prefill(x_pref_h, cu, state_cache=st.mlp, block_table=bt[:B_real], prefix_lens=pref_zeros, block_size=block_size)
        d_mod.forward_prefill(x_pref_k, x_pref_h, cu, state_cache=st.k, block_table=bt[:B_real], prefix_lens=pref_zeros, block_size=block_size)

        st_v_buf, st_e_buf = layer_state.clone(), layer_state.clone()
        st_v, st_e = slice_layer_sconv_states(st_v_buf, D_kv, H), slice_layer_sconv_states(st_e_buf, D_kv, H)
        step_states_s = []
        for step in range(decode_steps):
            past = torch.tensor([prefill_lens[b] + step for b in range(B_real)] + [-1, 0], dtype=torch.int32, device=self.device)
            step_h = torch.zeros((B_pad, H), device=self.device, dtype=torch.bfloat16)
            step_k = torch.zeros((B_pad, D_kv), device=self.device, dtype=torch.bfloat16)
            for b in range(B_real):
                step_h[b], step_k[b] = full_h[b][prefill_lens[b] + step], full_k[b][prefill_lens[b] + step]
            y_s = s_mod.forward_decode(step_h, st.mlp, block_table=bt, past_lens=past, block_size=block_size)
            y_d = d_mod.forward_decode(step_k, step_h, st.k, block_table=bt, past_lens=past, block_size=block_size)
            res_init = torch.randn(B_pad, H, device=self.device, dtype=torch.float32)
            attn_add = torch.randn(B_pad, H, device=self.device, dtype=torch.bfloat16)
            res_got = torch.empty_like(res_init)
            s_mod.forward_decode_residual_update(step_h, st_e.mlp, res_got, residual_src=res_init, attn_out=attn_add, block_table=bt, past_lens=past, block_size=block_size)
            snap = []
            for b in range(B_real):
                pos = prefill_lens[b] + step
                self.assertTrue(torch.equal(y_s[b], tri_s_full[b][pos]))
                self.assertLessEqual(_metrics(y_s[b], ref_s_full[b][pos])[2], 1)
                self.assertLessEqual(_metrics(y_d[b], ref_d_full[b][pos])[2], 1)
                self.assertLess(_metrics(y_d[b], tri_d_full[b][pos])[0], 1e-3)
                self.assertLess(_metrics(res_got[b], res_init[b] + attn_add[b].float() + ref_s_full[b][pos].float())[0], 2e-2)
                snap.append(st.mlp[int(bt[b, pos // block_size].item())].clone())
            step_states_s.append(snap)

        q_len = 4
        for chunk_idx in range(decode_steps // q_len):
            off = chunk_idx * q_len
            past = torch.tensor([prefill_lens[b] + off for b in range(B_real)] + [-1, 0], dtype=torch.int32, device=self.device)
            vh = torch.zeros((B_pad, q_len, H), device=self.device, dtype=torch.bfloat16)
            vk = torch.zeros((B_pad, q_len, D_kv), device=self.device, dtype=torch.bfloat16)
            for b in range(B_real):
                vh[b] = full_h[b][prefill_lens[b] + off : prefill_lens[b] + off + q_len]
                vk[b] = full_k[b][prefill_lens[b] + off : prefill_lens[b] + off + q_len]
            inter_s = torch.empty((B_pad, q_len, 3, H), device=self.device, dtype=torch.bfloat16)
            vy_s = s_mod.forward_decode(vh, st_v.mlp, block_table=bt, past_lens=past, block_size=block_size, intermediate_states_out=inter_s)
            vy_d = d_mod.forward_decode(vk, vh, st_v.k, block_table=bt, past_lens=past, block_size=block_size)
            for b in range(B_real):
                pos0 = prefill_lens[b] + off
                self.assertTrue(torch.equal(vy_s[b], tri_s_full[b][pos0 : pos0 + q_len]))
                self.assertLessEqual(_metrics(vy_s[b], ref_s_full[b][pos0 : pos0 + q_len])[2], 1)
                self.assertLessEqual(_metrics(vy_d[b], ref_d_full[b][pos0 : pos0 + q_len])[2], 1)
                for qt in range(q_len):
                    self.assertTrue(torch.equal(inter_s[b, qt], step_states_s[off + qt][b]))
        self.assertTrue(torch.equal(st_v.mlp, st.mlp) and torch.equal(st_v.k, st.k))

    def test_e_cuda_graph_capture_and_10_replays(self) -> None:
        B, H, D_kv, H_kv, block_size, max_blks = 8, 2304, 1024, 8, 16, 8
        s_mod = Inkling2ShortConvolution(H).to(self.device)
        s_mod.load_checkpoint_weight(torch.randn(H, 1, 4, device=self.device, dtype=torch.float32) * 0.4)
        d_mod = Inkling2DynamicShortConvolution(D_kv, H, H_kv).to(self.device)
        d_mod.load_checkpoint_weights(
            torch.randn(4, D_kv, device=self.device, dtype=torch.float32) * 0.4,
            torch.randn(H_kv * 4, H, device=self.device, dtype=torch.bfloat16) * 0.05,
        )
        layer_state = torch.randn((64, 3, 2 * D_kv + 2 * H), device=self.device, dtype=torch.bfloat16)
        st = slice_layer_sconv_states(layer_state, D_kv, H)
        bt = torch.full((B, max_blks), PAD_SLOT_ID, dtype=torch.int32, device=self.device)
        for b in range(B - 2):
            bt[b] = torch.arange(b * max_blks + 1, (b + 1) * max_blks + 1, dtype=torch.int32, device=self.device)
        past_lens = torch.tensor([15, 16, 17, 31, 32, 7, -1, 0], dtype=torch.int32, device=self.device)
        x_h = torch.randn(B, H, device=self.device, dtype=torch.bfloat16)
        x_k = torch.randn(B, D_kv, device=self.device, dtype=torch.bfloat16)
        res_buf = torch.randn(B, H, device=self.device, dtype=torch.float32)
        out_s, out_d = torch.empty_like(x_h), torch.empty_like(x_k)

        def step() -> None:
            d_mod.forward_decode(x_k, x_h, st.k, block_table=bt, past_lens=past_lens, block_size=block_size, out=out_d)
            s_mod.forward_decode(x_h, st.attn, block_table=bt, past_lens=past_lens, block_size=block_size, out=out_s)
            s_mod.forward_decode_residual_update(out_s, st.mlp, res_buf, block_table=bt, past_lens=past_lens, block_size=block_size)

        init_state, init_res = layer_state.clone(), res_buf.clone()
        for _ in range(3):
            layer_state.copy_(init_state); res_buf.copy_(init_res); step()
        torch.cuda.synchronize()
        layer_state.copy_(init_state); res_buf.copy_(init_res)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()

        for r in range(10):
            gen = torch.Generator(device=self.device).manual_seed(500 + r)
            live_st = torch.randn(layer_state.shape, device=self.device, dtype=torch.bfloat16, generator=gen)
            live_h = torch.randn(x_h.shape, device=self.device, dtype=torch.bfloat16, generator=gen)
            live_k = torch.randn(x_k.shape, device=self.device, dtype=torch.bfloat16, generator=gen)
            live_res = torch.randn(res_buf.shape, device=self.device, dtype=torch.float32, generator=gen)
            live_past = torch.tensor([14 + r, 15 + r, 16 + r, 30 + r, 31 + r, 5 + r, -1, 0], dtype=torch.int32, device=self.device)
            layer_state.copy_(live_st); x_h.copy_(live_h); x_k.copy_(live_k); res_buf.copy_(live_res); past_lens.copy_(live_past)
            g.replay(); torch.cuda.synchronize()
            g_out_s, g_out_d, g_res, g_st = out_s.clone(), out_d.clone(), res_buf.clone(), layer_state.clone()
            layer_state.copy_(live_st); res_buf.copy_(live_res); step(); torch.cuda.synchronize()
            self.assertTrue(torch.equal(g_out_s[: B - 2], out_s[: B - 2]))
            self.assertTrue(torch.equal(g_out_d[: B - 2], out_d[: B - 2]))
            self.assertTrue(torch.equal(g_res[: B - 2], res_buf[: B - 2]))
            self.assertTrue(torch.equal(g_st, layer_state))


if __name__ == "__main__":
    unittest.main()
