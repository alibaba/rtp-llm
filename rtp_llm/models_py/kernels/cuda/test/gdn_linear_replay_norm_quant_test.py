import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    quant_weight_ue8m0_packed,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated
from rtp_llm.models_py.triton_kernels.linear_replay import LinearReplay
from rtp_llm.ops.compute_ops import rtp_llm_ops


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.to(torch.float32).reshape(-1), b.to(torch.float32).reshape(-1)
    if torch.all(af == 0) and torch.all(bf == 0):
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _make_replay_cache(*, n_slots, capacity, n_blocks, h, hv, dim, conv_width, ssm_dtype, val_dtype, device):
    channels = (2 * h + hv) * dim
    ssm_states = torch.randn(n_blocks, hv, dim, dim, device=device, dtype=ssm_dtype) * 0.1
    ssm_states[0].zero_()
    conv_states = torch.randn(n_blocks, conv_width - 1, channels, device=device, dtype=val_dtype) * 0.15
    conv_states[0].zero_()
    lc = SimpleNamespace(
        k=torch.zeros(n_slots, capacity, h, dim, device=device, dtype=torch.float32),
        u=torch.zeros(n_slots, capacity, hv, dim, device=device, dtype=torch.float32),
        g=torch.zeros(n_slots, capacity, hv, 1, device=device, dtype=torch.float32),
        conv_inputs=torch.zeros(n_slots, capacity, channels, device=device, dtype=val_dtype),
    )
    return ssm_states, conv_states, lc


def _clone_layer_cache(lc):
    return SimpleNamespace(k=lc.k.clone(), u=lc.u.clone(), g=lc.g.clone(), conv_inputs=lc.conv_inputs.clone())


def _run_triton_replay_reference(
    *, mixed_qkv, z, a, b, conv_weights, a_log, dt_bias, norm_weight, ssm_states,
    conv_states, layer_cache, replay_inputs, group_id, h, hv, dim, norm_eps, is_sigmoid, output_ue8m0,
):
    q_proj, k_proj, v_proj = torch.split(mixed_qkv, [h * dim, h * dim, hv * dim], dim=-1)
    m = mixed_qkv.shape[0]
    attn_out = LinearReplay(
        conv_weights, a_log, dt_bias, ssm_states, conv_states, layer_cache,
        group_id=group_id, vector_gate=False, state_v_first=True,
    ).projected(q_proj, k_proj, v_proj, a.reshape(m, hv), b.reshape(m, hv), replay_inputs=replay_inputs)
    y_norm = RmsNormGated(
        norm_weight, group_size=dim, eps=norm_eps, activation="sigmoid" if is_sigmoid else "silu",
    )(attn_out.reshape(m, hv * dim), z)
    if not output_ue8m0:
        return None, None, y_norm
    y_fp8, y_scales = sgl_per_token_group_quant_fp8(
        y_norm, group_size=dim, eps=1e-4, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True,
    )
    return y_fp8, y_scales, y_norm


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None,
    "NVIDIA CUDA is required",
)
class GdnLinearReplayNormQuantTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        torch.cuda.manual_seed(2026)
        self.device = torch.device("cuda", torch.cuda.current_device())

    def _assert_ue8m0_and_deepgemm_match(self, *, fused_q, fused_s, ref_q, ref_s, ref_y, m, hv, dim) -> None:
        shifts = torch.tensor([0, 8, 16, 24], device=self.device, dtype=torch.int64)
        f_u8 = ((fused_s[:m].to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(m, -1)
        r_u8 = ((ref_s[:m].to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(m, -1)
        if hv % 4 != 0:
            self.assertTrue(bool(torch.all(f_u8[:, hv:] == 0)))
        self.assertGreaterEqual(float((f_u8[:, :hv] == r_u8[:, :hv]).float().mean().item()), 0.94)
        self.assertGreaterEqual(float(((f_u8[:, :hv] - r_u8[:, :hv]).abs() <= 1).float().mean().item()), 0.999)
        deq = fused_q.float().view(m, hv, dim) * torch.pow(2.0, (f_u8[:, :hv].float() - 127.0).unsqueeze(-1))
        self.assertGreaterEqual(_cos_sim(deq.reshape(m, hv * dim), ref_y), 0.999)
        if has_deep_gemm() and is_deep_gemm_e8m0_used() and (hv * dim) % 128 == 0:
            w_fp8, w_s = quant_weight_ue8m0_packed(torch.randn(256, hv * dim, device=self.device, dtype=torch.bfloat16) * 0.02)
            out_ref = torch.empty((m, 256), device=self.device, dtype=torch.bfloat16)
            out_fus = torch.empty((m, 256), device=self.device, dtype=torch.bfloat16)
            fp8_gemm_nt((ref_q, ref_s), (w_fp8, w_s), out_ref, disable_ue8m0_cast=False)
            fp8_gemm_nt((fused_q, fused_s), (w_fp8, w_s), out_fus, disable_ue8m0_cast=False)
            self.assertGreaterEqual(_cos_sim(out_fus, out_ref), 0.999)

    def test_parity_across_dtypes_widths_T_and_activations(self) -> None:
        configs = [
            (2, 1, 2, 8, 4, torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, True, True, False),
            (4, 4, 4, 16, 4, torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, True, True, True),
            (3, 5, 2, 6, 4, torch.bfloat16, torch.bfloat16, torch.float32, torch.float32, torch.float32, False, False, True),
            (2, 9, 2, 8, 3, torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, False, True, True),
            (2, 12, 2, 8, 6, torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, True, True, True),
            (3, 4, 2, 8, 2, torch.float16, torch.float16, torch.float16, torch.float16, torch.float16, False, False, False),
        ]
        dim = 128
        for idx, (B, T, H, HV, W_conv, ssm_dt, val_dt, cw_dt, w_dt, b_dt, shared_w, is_sig, out_ue8) in enumerate(configs):
            with self.subTest(idx=idx, B=B, T=T, HV=HV, W=W_conv, ssm_dt=ssm_dt, val_dt=val_dt, ue8=out_ue8):
                torch.manual_seed(300 + idx)
                M, C, cap = B * T, (2 * H + HV) * dim, max(T, 14)
                ssm_ref, conv_ref, lc_ref = _make_replay_cache(
                    n_slots=B + 2, capacity=cap, n_blocks=1 + 4 * B, h=H, hv=HV, dim=dim,
                    conv_width=W_conv, ssm_dtype=ssm_dt, val_dtype=val_dt, device=self.device,
                )
                ssm_fused, conv_fused, lc_fused = ssm_ref.clone(), conv_ref.clone(), _clone_layer_cache(lc_ref)
                conv_w = torch.randn(C, W_conv, device=self.device, dtype=cw_dt) * 0.2
                a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
                dt_bias = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.2
                norm_w = torch.randn(dim if shared_w else HV * dim, device=self.device, dtype=w_dt) * 0.5 + 1.0
                slot_list = list(range(B))
                if B >= 3:
                    slot_list[-1] = -1
                slot_ids = torch.tensor(slot_list, device=self.device, dtype=torch.int32)
                src_t = torch.tensor([1 + 2 * i for i in range(B)], device=self.device, dtype=torch.int32)
                dst_t = torch.tensor([2 + 2 * i for i in range(B)], device=self.device, dtype=torch.int32)
                if B >= 2:
                    dst_t[0] = src_t[0]
                banks = torch.zeros(B, device=self.device, dtype=torch.int32)
                ri0 = SimpleNamespace(
                    slot_ids=slot_ids, state_read_block_ids=src_t.unsqueeze(0), active_block_ids=dst_t.unsqueeze(0),
                    prev_accept_lengths=torch.zeros(B, device=self.device, dtype=torch.int32),
                    history_valid_lengths=torch.zeros(B, device=self.device, dtype=torch.int32),
                    history_log_banks=banks,
                    init_kinds=torch.tensor([2 if i % 2 == 0 else 1 for i in range(B)], device=self.device, dtype=torch.int32),
                )
                qkv_raw = torch.randn(M, C + 7, device=self.device, dtype=val_dt) * 0.25
                mixed_qkv = qkv_raw[:, :C]
                z = torch.randn(M, HV * dim, device=self.device, dtype=val_dt) * 0.4
                ab_shape = (B, T, HV) if idx % 2 == 1 else (M, HV)
                a = torch.randn(*ab_shape, device=self.device, dtype=b_dt) * 0.2
                b = torch.randn(*ab_shape, device=self.device, dtype=b_dt) * 0.2
                for round_idx in range(3):
                    if round_idx == 0:
                        ri, cur_src, cur_dst = ri0, src_t, dst_t
                    else:
                        sl_r = slot_ids.clone()
                        if B >= 2 and slot_ids[1] != -1:
                            sl_r[0], sl_r[1] = int(sl_r[1].item()), int(sl_r[0].item())
                        cur_src = dst_t.clone()
                        cur_dst = torch.tensor([2 * B + 1 + i for i in range(B)], device=self.device, dtype=torch.int32)
                        if B >= 2 and round_idx == 2:
                            cur_dst[0] = cur_src[0]
                        acc_vals = [1 if round_idx == 1 else min(T, max(1, (W_conv - 1) + (i % 3) - 1)) for i in range(B)]
                        ri = SimpleNamespace(
                            slot_ids=sl_r, state_read_block_ids=torch.stack([cur_src, cur_src], dim=0),
                            active_block_ids=torch.stack([cur_dst, cur_dst], dim=0),
                            prev_accept_lengths=torch.tensor(acc_vals, device=self.device, dtype=torch.int32),
                            history_valid_lengths=torch.full((B,), T, device=self.device, dtype=torch.int32),
                            history_log_banks=banks, init_kinds=torch.zeros(B, device=self.device, dtype=torch.int32),
                        )
                        qkv_raw.normal_(0, 0.25)
                        z.normal_(0, 0.4)
                        a.normal_(0, 0.2)
                        b.normal_(0, 0.2)
                    ref_q, ref_s, ref_y = _run_triton_replay_reference(
                        mixed_qkv=mixed_qkv, z=z, a=a, b=b, conv_weights=conv_w, a_log=a_log, dt_bias=dt_bias,
                        norm_weight=norm_w, ssm_states=ssm_ref, conv_states=conv_ref, layer_cache=lc_ref,
                        replay_inputs=ri, group_id=0 if round_idx == 0 else 1, h=H, hv=HV, dim=dim,
                        norm_eps=1e-6, is_sigmoid=is_sig, output_ue8m0=out_ue8,
                    )
                    fused_q, fused_s, fused_y = rtp_llm_ops.gdn_linear_replay_norm_quant(
                        mixed_qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, ssm_fused, conv_fused,
                        lc_fused.k, lc_fused.u, lc_fused.g, lc_fused.conv_inputs, ri.slot_ids, cur_src, cur_dst,
                        ri.prev_accept_lengths, ri.history_valid_lengths, ri.init_kinds,
                        H, HV, dim, 0.0, 1e-6, is_sig, out_ue8, True,
                    )
                    for row_i in (ri.slot_ids == -1).nonzero(as_tuple=False).reshape(-1).tolist():
                        row_sl = slice(row_i * T, (row_i + 1) * T)
                        self.assertTrue(bool(torch.all((fused_q[row_sl].view(torch.uint8) if out_ue8 else fused_y[row_sl]) == 0)))
                    for fa, ra, tol in ((ssm_fused, ssm_ref, 0.9998), (conv_fused, conv_ref, 0.9999),
                                        (lc_fused.k, lc_ref.k, 0.9999), (lc_fused.u, lc_ref.u, 0.9998), (lc_fused.g, lc_ref.g, 0.99999)):
                        self.assertGreaterEqual(_cos_sim(fa, ra), tol)
                    self.assertTrue(torch.equal(lc_fused.conv_inputs, lc_ref.conv_inputs))
                    if not out_ue8:
                        self.assertIsNone(fused_q)
                        self.assertIsNone(fused_s)
                        self.assertGreaterEqual(_cos_sim(fused_y, ref_y), 0.9998)
                    else:
                        self.assertIsNone(fused_y)
                        self._assert_ue8m0_and_deepgemm_match(fused_q=fused_q, fused_s=fused_s, ref_q=ref_q, ref_s=ref_s, ref_y=ref_y, m=M, hv=HV, dim=dim)

    def test_cuda_graph_capture_and_multiround_dynamic_replay(self) -> None:
        B, T, H, HV, dim, W_conv = 4, 4, 4, 16, 128, 4
        C = (2 * H + HV) * dim
        ssm_graph, conv_graph, lc_graph = _make_replay_cache(
            n_slots=8, capacity=8, n_blocks=24, h=H, hv=HV, dim=dim, conv_width=W_conv,
            ssm_dtype=torch.float32, val_dtype=torch.bfloat16, device=self.device,
        )
        ssm_eager, conv_eager, lc_eager = ssm_graph.clone(), conv_graph.clone(), _clone_layer_cache(lc_graph)
        mixed_qkv = torch.randn(B * T, C, device=self.device, dtype=torch.bfloat16) * 0.25
        z = torch.randn(B * T, HV * dim, device=self.device, dtype=torch.bfloat16) * 0.4
        a = torch.randn(B * T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(B * T, HV, device=self.device, dtype=torch.bfloat16) * 0.2
        conv_w = torch.randn(C, W_conv, device=self.device, dtype=torch.bfloat16) * 0.2
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32) * 0.3
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16) * 0.2
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16) + 1.0
        slot_ids = torch.full((B,), -1, device=self.device, dtype=torch.int32)
        src_ids, dst_ids = torch.zeros(B, device=self.device, dtype=torch.int32), torch.zeros(B, device=self.device, dtype=torch.int32)
        acc_lens, hist_lens, init_kinds = torch.zeros(B, device=self.device, dtype=torch.int32), torch.zeros(B, device=self.device, dtype=torch.int32), torch.zeros(B, device=self.device, dtype=torch.int32)
        for _ in range(3):
            rtp_llm_ops.gdn_linear_replay_norm_quant(
                mixed_qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, ssm_eager.clone(), conv_eager.clone(),
                lc_eager.k.clone(), lc_eager.u.clone(), lc_eager.g.clone(), lc_eager.conv_inputs.clone(),
                slot_ids, src_ids, dst_ids, acc_lens, hist_lens, init_kinds, H, HV, dim, 0.0, 1e-6, True, True, True,
            )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gq, gs, _ = rtp_llm_ops.gdn_linear_replay_norm_quant(
                mixed_qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, ssm_graph, conv_graph,
                lc_graph.k, lc_graph.u, lc_graph.g, lc_graph.conv_inputs,
                slot_ids, src_ids, dst_ids, acc_lens, hist_lens, init_kinds, H, HV, dim, 0.0, 1e-6, True, True, True,
            )
        rounds = [
            ([0, 1, 2, -1], [1, 3, 5, 0], [2, 4, 6, 0], [0, 0, 0, 0], [0, 0, 0, 0], [2, 1, 2, 0]),
            ([0, 1, 2, 3], [2, 4, 6, 7], [10, 11, 12, 13], [4, 2, 1, 0], [4, 4, 4, 0], [0, 0, 0, 1]),
            ([1, 2, -1, 3], [11, 12, 0, 13], [14, 12, 0, 15], [3, 1, 0, 4], [4, 4, 0, 4], [0, 0, 0, 0]),
        ]
        try:
            for r_idx, (sl, sr, ds, ac, hl, ik) in enumerate(rounds):
                for t_buf, vals in ((slot_ids, sl), (src_ids, sr), (dst_ids, ds), (acc_lens, ac), (hist_lens, hl), (init_kinds, ik)):
                    t_buf.copy_(torch.tensor(vals, dtype=torch.int32, device=self.device))
                mixed_qkv.normal_(0, 0.2 * (r_idx + 1))
                z.normal_(0, 0.3 * (r_idx + 1))
                a.normal_(0, 0.2)
                b.normal_(0, 0.2)
                eq, es, _ = rtp_llm_ops.gdn_linear_replay_norm_quant(
                    mixed_qkv, z, a, b, conv_w, a_log, dt_bias, norm_w, ssm_eager, conv_eager,
                    lc_eager.k, lc_eager.u, lc_eager.g, lc_eager.conv_inputs,
                    slot_ids, src_ids, dst_ids, acc_lens, hist_lens, init_kinds, H, HV, dim, 0.0, 1e-6, True, True, True,
                )
                g.replay()
                torch.cuda.synchronize()
                for ga, ea in ((gq.view(torch.uint8), eq.view(torch.uint8)), (gs, es), (ssm_graph, ssm_eager), (conv_graph, conv_eager),
                               (lc_graph.k, lc_eager.k), (lc_graph.u, lc_eager.u), (lc_graph.g, lc_eager.g), (lc_graph.conv_inputs, lc_eager.conv_inputs)):
                    self.assertTrue(torch.equal(ga, ea))
        finally:
            g.reset()

    def test_host_validation_errors(self) -> None:
        B, T, H, HV, dim, W_conv = 2, 4, 2, 8, 128, 4
        C = (2 * H + HV) * dim
        ssm, conv, lc = _make_replay_cache(
            n_slots=4, capacity=4, n_blocks=8, h=H, hv=HV, dim=dim, conv_width=W_conv,
            ssm_dtype=torch.float32, val_dtype=torch.bfloat16, device=self.device,
        )
        conv_w = torch.randn(C, W_conv, device=self.device, dtype=torch.bfloat16)
        a_log = torch.randn(HV, device=self.device, dtype=torch.float32)
        dt_bias = torch.randn(HV, device=self.device, dtype=torch.bfloat16)
        norm_w = torch.randn(dim, device=self.device, dtype=torch.bfloat16)
        slot_ids = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
        src_ids, dst_ids = torch.tensor([1, 2], device=self.device, dtype=torch.int32), torch.tensor([3, 4], device=self.device, dtype=torch.int32)
        acc, hist, init = torch.zeros(2, device=self.device, dtype=torch.int32), torch.zeros(2, device=self.device, dtype=torch.int32), torch.tensor([1, 2], device=self.device, dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.gdn_linear_replay_norm_quant(
                torch.randn(B * 5, C, device=self.device, dtype=torch.bfloat16), torch.randn(B * 5, HV * dim, device=self.device, dtype=torch.bfloat16),
                torch.randn(B * 5, HV, device=self.device, dtype=torch.bfloat16), torch.randn(B * 5, HV, device=self.device, dtype=torch.bfloat16),
                conv_w, a_log, dt_bias, norm_w, ssm, conv, lc.k, lc.u, lc.g, lc.conv_inputs,
                slot_ids, src_ids, dst_ids, acc, hist, init, H, HV, dim, 0.0, 1e-6, True, False, True,
            )
        with self.assertRaises(RuntimeError):
            rtp_llm_ops.gdn_linear_replay_norm_quant(
                torch.randn(B * T, C, device=self.device, dtype=torch.half), torch.randn(B * T, HV * dim, device=self.device, dtype=torch.half),
                torch.randn(B * T, HV, device=self.device, dtype=torch.bfloat16), torch.randn(B * T, HV, device=self.device, dtype=torch.bfloat16),
                conv_w, a_log, dt_bias, norm_w, ssm, conv.half(), lc.k, lc.u, lc.g, lc.conv_inputs.half(),
                slot_ids, src_ids, dst_ids, acc, hist, init, H, HV, dim, 0.0, 1e-6, True, True, True,
            )


if __name__ == "__main__":
    unittest.main()
