"""Unit tests and CUDA Graph verification for Inkling-2
Block AttnRes, Cross-Pass Message AttnRes, and MessageGate.

Run on B300:
    CUDA_VISIBLE_DEVICES=4 python test_attn_res.py
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.models_py.modules.inkling2.attn_res import (
    BlockAttentionResidual,
    Inkling2AttnResState,
    MessageAttentionResidual,
    MessageGate,
    fused_attn_res_rmsnorm,
    fused_message_gate_batched,
)

# ---------------------------------------------------------------------------
# Authoritative HF Transformers Reference Implementations
# (Verbatim math from modeling_inkling2.py & modeling_inkling2_loop.py)
# ---------------------------------------------------------------------------


def ref_unweighted_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    input_dtype = x.dtype
    x_f = x.float()
    x_f = x_f * torch.rsqrt(x_f.square().mean(-1, keepdim=True) + eps)
    return x_f.to(input_dtype)


def ref_t5_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    input_dtype = x.dtype if out_dtype is None else out_dtype
    x_f = x.to(torch.float32)
    variance = x_f.pow(2).mean(-1, keepdim=True)
    x_f = x_f * torch.rsqrt(variance + eps)
    return (weight * x_f).to(input_dtype)


def ref_block_attn_res(
    states_mth: torch.Tensor,  # [M, T, H]
    queries: torch.Tensor,  # [Q, H] or [H]
    norm_weights: torch.Tensor | None = None,  # [Q, H] or [H]
    *,
    eps: float = 1e-6,
    normalize_values: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact HF Inkling2BlockAttentionResidual / Inkling2LoopMessageAttentionResidual math."""
    # Convert [M, T, H] -> [1, T, M, H] (matching HF [batch, seq_len, num_blocks, H])
    stacked = states_mth.transpose(0, 1).unsqueeze(0).float()  # [1, T, M, H]
    stacked_norm = ref_unweighted_rmsnorm(stacked, eps=eps)
    values = stacked_norm if normalize_values else stacked
    H = stacked.shape[-1]

    q = queries.float()
    if q.ndim == 1:
        q = q.unsqueeze(0)
    Q = q.shape[0]
    # [1, T, Q, H]
    q_exp = q.view(1, 1, Q, H).expand(1, stacked.shape[1], Q, H)

    # eager_attention_forward: attn_weights = (q @ k^T) * H^-0.5 -> softmax(fp32) -> @ v
    attn_weights = torch.matmul(q_exp, stacked_norm.transpose(2, 3)) * (H**-0.5)
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_out = torch.matmul(attn_weights, values)  # [1, T, Q, H]
    # Rearrange to [Q, T, H]
    out = attn_out.squeeze(0).transpose(0, 1).contiguous()

    if norm_weights is not None:
        nw = norm_weights.unsqueeze(0) if norm_weights.ndim == 1 else norm_weights
        target_dtype = out_dtype if out_dtype is not None else nw.dtype
        normed = [
            ref_t5_rmsnorm(out[qi], nw[qi], eps=eps, out_dtype=target_dtype)
            for qi in range(Q)
        ]
        return torch.stack(normed, dim=0)

    target_dtype = out_dtype if out_dtype is not None else torch.float32
    return out.to(target_dtype)


def ref_message_gate(
    hidden_states: torch.Tensor,  # [T, H]
    message: torch.Tensor,  # [T, H]
    down_weight: torch.Tensor,  # [R, 2*H]
    forget_weight: torch.Tensor,  # [H, R] FP32
    gain_weight: torch.Tensor,  # [H, R] FP32
    norm_weight: torch.Tensor | None = None,  # [H]
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact HF Inkling2LoopMessageGate math (modeling_inkling2_loop.py:79-96)."""
    h, m = hidden_states.float(), message.float()
    gate_in = torch.cat(
        [ref_unweighted_rmsnorm(h, eps), ref_unweighted_rmsnorm(m, eps)], dim=-1
    )
    z = F.linear(gate_in.to(down_weight.dtype), down_weight).float()
    forget_gate = torch.tanh(F.linear(z, forget_weight))
    message_gate = torch.tanh(F.linear(z, gain_weight))
    out = (1.0 - forget_gate) * h + message_gate * m
    if norm_weight is not None:
        target_dtype = out_dtype if out_dtype is not None else norm_weight.dtype
        return ref_t5_rmsnorm(out, norm_weight, eps=eps, out_dtype=target_dtype)
    target_dtype = out_dtype if out_dtype is not None else torch.float32
    return out.to(target_dtype)


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    max_abs = float((a - e).abs().max().item()) if a.numel() > 0 else 0.0
    if a.numel() == 0 or (a.norm().item() == 0.0 and e.norm().item() == 0.0):
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    return max_abs, cos


class TestInkling2AttnRes(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_fused_attn_res_parity_sweep(self) -> None:
        """Sweep H in {2304, 4608}, M in {1..9}, Q in {1, 3, 4}, T in {1, 7, 128, 2048}."""
        worst_fp32_err = 0.0
        worst_bf16_cos = 1.0

        # Full production sweep (all combinations of H, Q, T, plus all M in 1..9)
        for H in (2304, 4608):
            for Q in (1, 3, 4):
                queries = (
                    torch.randn(Q, H, device=self.device, dtype=torch.float32) * 0.5
                )
                norm_w = (
                    torch.randn(Q, H, device=self.device, dtype=torch.bfloat16) * 0.2
                    + 1.0
                )
                # Test every M in 1..9 at T=7 and key Ms across all T
                for T in (1, 7, 128, 2048):
                    m_list = list(range(1, 10)) if T == 7 else [1, 3, 9]
                    for M in m_list:
                        states_fp32 = torch.randn(
                            M, T, H, device=self.device, dtype=torch.float32
                        )

                        # 1. FP32 no-norm (e.g., MessageAttnRes or pre-MessageGate)
                        got_fp32 = fused_attn_res_rmsnorm(states_fp32, queries)
                        ref_fp32 = ref_block_attn_res(states_fp32, queries)
                        max_abs, cos = _metrics(got_fp32, ref_fp32)
                        worst_fp32_err = max(worst_fp32_err, max_abs)
                        self.assertLess(
                            max_abs,
                            2e-4,
                            f"FP32 mismatch H={H} M={M} Q={Q} T={T}: max_abs={max_abs}",
                        )

                        # 2. FP32 states + fused BF16 T5 RMSNorm
                        got_bf16 = fused_attn_res_rmsnorm(states_fp32, queries, norm_w)
                        ref_bf16 = ref_block_attn_res(states_fp32, queries, norm_w)
                        self.assertEqual(got_bf16.dtype, torch.bfloat16)
                        max_abs_b, cos_b = _metrics(got_bf16, ref_bf16)
                        worst_bf16_cos = min(worst_bf16_cos, cos_b)
                        self.assertGreater(
                            cos_b,
                            0.99999,
                            f"BF16 norm cos mismatch H={H} M={M} Q={Q} T={T}: cos={cos_b}, max_abs={max_abs_b}",
                        )

                        # 3. BF16 states + fused BF16 T5 RMSNorm (at T=7)
                        if T == 7:
                            states_bf16 = states_fp32.to(torch.bfloat16)
                            got_sbf = fused_attn_res_rmsnorm(
                                states_bf16, queries, norm_w
                            )
                            ref_sbf = ref_block_attn_res(states_bf16, queries, norm_w)
                            _, cos_sbf = _metrics(got_sbf, ref_sbf)
                            worst_bf16_cos = min(worst_bf16_cos, cos_sbf)
                            self.assertGreater(cos_sbf, 0.99999)

        print(
            f"[PASS] fused_attn_res_rmsnorm sweep: worst FP32 max_abs={worst_fp32_err:.2e}, "
            f"worst BF16 cos={worst_bf16_cos:.7f}"
        )

    def test_edge_cases_and_chunked_path(self) -> None:
        """Test T=0, all-zero blocks, normalize_values=False, Q=1 1D query, non-pow2/large H."""
        # T = 0
        s0 = torch.empty(3, 0, 2304, device=self.device, dtype=torch.float32)
        q0 = torch.randn(3, 2304, device=self.device, dtype=torch.float32)
        out0 = fused_attn_res_rmsnorm(s0, q0)
        self.assertEqual(tuple(out0.shape), (3, 0, 2304))

        # All-zero block mixed with non-zero blocks -> no NaN
        s_zero = torch.randn(4, 5, 2304, device=self.device, dtype=torch.float32)
        s_zero[1].zero_()
        q = torch.randn(3, 2304, device=self.device, dtype=torch.float32)
        nw = torch.ones(3, 2304, device=self.device, dtype=torch.bfloat16)
        got = fused_attn_res_rmsnorm(s_zero, q, nw)
        ref = ref_block_attn_res(s_zero, q, nw)
        self.assertFalse(torch.isnan(got).any())
        _, cos = _metrics(got, ref)
        self.assertGreater(cos, 0.99999)

        # normalize_values=False + 1D query + 1D norm_weight
        s = torch.randn(5, 8, 2304, device=self.device, dtype=torch.float32)
        q1 = torch.randn(2304, device=self.device, dtype=torch.float32)
        got_nv = fused_attn_res_rmsnorm(s, q1, normalize_values=False)
        ref_nv = ref_block_attn_res(s, q1, normalize_values=False)
        max_abs, _ = _metrics(got_nv, ref_nv)
        self.assertLess(max_abs, 2e-4)

        # Chunked kernel paths: H=4608 Q=4 no-norm (chunked) & H=9216 with/without norm
        for H, Q, with_norm in [
            (4608, 4, False),
            (9216, 3, True),
            (9216, 1, False),
            (1000, 3, True),
        ]:
            st = torch.randn(6, 11, H, device=self.device, dtype=torch.float32)
            qu = torch.randn(Q, H, device=self.device, dtype=torch.float32) * 0.3
            nw_t = (
                torch.randn(Q, H, device=self.device, dtype=torch.bfloat16) * 0.2 + 1.0
                if with_norm
                else None
            )
            got_c = fused_attn_res_rmsnorm(st, qu, nw_t)
            ref_c = ref_block_attn_res(st, qu, nw_t)
            max_abs, cos = _metrics(got_c, ref_c)
            if with_norm:
                self.assertGreater(cos, 0.99999, f"H={H} Q={Q} cos={cos}")
            else:
                self.assertLess(max_abs, 2e-4, f"H={H} Q={Q} max_abs={max_abs}")

    def test_state_and_loop_snapshot_parity(self) -> None:
        """Simulate full Inkling-2-Mini 24-layer 3-pass loop state trajectory vs HF ref."""
        T, H = 16, 2304
        n_layers = 24
        block_size = 6
        loop_start, loop_end, num_passes = 6, 18, 3

        embed = torch.randn(T, H, device=self.device, dtype=torch.bfloat16)

        # Build modules
        attn_res_mods = nn.ModuleList(
            [
                BlockAttentionResidual(H, num_queries=1 if i % 6 != 5 else 3).to(
                    self.device
                )
                for i in range(n_layers)
            ]
        )
        mlp_res_mods = nn.ModuleList(
            [
                BlockAttentionResidual(H, num_queries=1).to(self.device)
                for _ in range(n_layers)
            ]
        )
        final_res = BlockAttentionResidual(H, num_queries=1).to(self.device)
        msg_res = MessageAttentionResidual(loop_end - loop_start, H).to(self.device)
        for m in [*attn_res_mods, *mlp_res_mods, final_res, msg_res]:
            nn.init.normal_(m.query, std=0.2)

        # Synthetic per-(pass, layer) deterministic attn & mlp outputs in BF16
        gen = torch.Generator(device=self.device).manual_seed(123)
        attn_outs: dict[tuple[int, int], torch.Tensor] = {}
        mlp_outs: dict[tuple[int, int], torch.Tensor] = {}
        for p in range(num_passes):
            for l in range(n_layers):
                attn_outs[(p, l)] = (
                    torch.randn(
                        T, H, device=self.device, dtype=torch.bfloat16, generator=gen
                    )
                    * 0.1
                )
                mlp_outs[(p, l)] = (
                    torch.randn(
                        T, H, device=self.device, dtype=torch.bfloat16, generator=gen
                    )
                    * 0.1
                )

        # --- Our preallocated Inkling2AttnResState (FP32 accumulation) ---
        state = Inkling2AttnResState(
            embed,
            max_blocks=9,
            n_layers_per_block=block_size,
            state_dtype=torch.float32,
            enable_loop_buffers=True,
        )
        got_traces = []

        def run_layer_fast(
            layer_idx: int, pass_idx: int, prev_states=None, loop_l_idx=None
        ):
            if layer_idx > 0:
                got_traces.append(attn_res_mods[layer_idx](state.active_states))
            if prev_states is not None:
                got_traces.append(msg_res(prev_states, loop_l_idx))
            state.add_attention_output(layer_idx, attn_outs[(pass_idx, layer_idx)])
            got_traces.append(mlp_res_mods[layer_idx](state.active_states))
            state.add_mlp_output(mlp_outs[(pass_idx, layer_idx)])

        for l in range(loop_start):
            run_layer_fast(l, 0)
        state.save_snapshot()
        for l in range(loop_start, loop_end):
            run_layer_fast(l, 0)
        for p in range(1, num_passes):
            prev = state.restore_snapshot(save_prev_pass=True, skip_first_loop_block=1)
            self.assertEqual(
                prev.shape[0], 2
            )  # layer-12 boundary block + layer-17 partial
            for idx, l in enumerate(range(loop_start, loop_end)):
                run_layer_fast(l, p, prev_states=prev, loop_l_idx=idx)
        for l in range(loop_end, n_layers):
            run_layer_fast(l, 0)
        got_final = final_res(state.active_states)
        self.assertEqual(state.active_states.shape[0], 5)

        # --- Reference FP32-residual HF trajectory ---
        ref_traces = []
        h_ref = embed.float()
        blocks_ref = embed.new_zeros(0, T, H, dtype=torch.float32)

        def run_layer_ref(
            layer_idx: int,
            pass_idx: int,
            h_cur,
            b_cur,
            prev_b=None,
            prev_h=None,
            loop_l_idx=None,
        ):
            block_residual = h_cur
            if layer_idx > 0:
                ref_traces.append(
                    ref_block_attn_res(
                        torch.cat([b_cur, h_cur.unsqueeze(0)], dim=0),
                        attn_res_mods[layer_idx].query,
                    )
                )
            if prev_b is not None:
                ref_traces.append(
                    ref_block_attn_res(
                        torch.cat([prev_b, prev_h.unsqueeze(0)], dim=0),
                        msg_res.query[loop_l_idx],
                    )
                )
            ao = attn_outs[(pass_idx, layer_idx)].float()
            if layer_idx % block_size == 0:
                b_cur = torch.cat([b_cur, block_residual.unsqueeze(0)], dim=0)
                res = ao
            else:
                res = block_residual + ao
            ref_traces.append(
                ref_block_attn_res(
                    torch.cat([b_cur, res.unsqueeze(0)], dim=0),
                    mlp_res_mods[layer_idx].query,
                )
            )
            h_next = res + mlp_outs[(pass_idx, layer_idx)].float()
            return h_next, b_cur

        for l in range(loop_start):
            h_ref, blocks_ref = run_layer_ref(l, 0, h_ref, blocks_ref)
        pre_h, pre_b = h_ref.clone(), blocks_ref.clone()
        num_pre = pre_b.shape[0]
        for l in range(loop_start, loop_end):
            h_ref, blocks_ref = run_layer_ref(l, 0, h_ref, blocks_ref)
        for p in range(1, num_passes):
            prev_b = blocks_ref[num_pre + 1 :].clone()
            prev_h = h_ref.clone()
            h_ref, blocks_ref = pre_h.clone(), pre_b.clone()
            for idx, l in enumerate(range(loop_start, loop_end)):
                h_ref, blocks_ref = run_layer_ref(
                    l, p, h_ref, blocks_ref, prev_b, prev_h, idx
                )
        for l in range(loop_end, n_layers):
            h_ref, blocks_ref = run_layer_ref(l, 0, h_ref, blocks_ref)
        ref_final = ref_block_attn_res(
            torch.cat([blocks_ref, h_ref.unsqueeze(0)], dim=0), final_res.query
        )

        self.assertEqual(len(got_traces), len(ref_traces))
        max_trace_err = 0.0
        for g_t, r_t in zip(got_traces, ref_traces):
            err, _ = _metrics(g_t, r_t)
            max_trace_err = max(max_trace_err, err)
            self.assertLess(err, 2e-4)
        final_err, final_cos = _metrics(got_final, ref_final)
        self.assertLess(final_err, 2e-4)
        self.assertGreater(final_cos, 0.999999)
        print(
            f"[PASS] Inkling2Loop 24L x 3-pass state parity: max_trace_err={max_trace_err:.2e}, "
            f"final_err={final_err:.2e}, cos={final_cos:.7f}"
        )

    def test_message_gate_parity(self) -> None:
        """Verify MessageGate (FP32 and BF16 down_proj, with/without fused T5 RMSNorm) vs HF ref."""
        worst_fp32_err = 0.0
        worst_bf16_cos = 1.0
        for H in (2304, 4608):
            norm_w = (
                torch.randn(H, device=self.device, dtype=torch.bfloat16) * 0.2 + 1.0
            )

            # 1. Pure FP32 down_proj: strict FP32 max_abs < 2e-4 across all shapes
            gate_f32 = MessageGate(H, gate_rank=64, down_dtype=torch.float32).to(
                self.device
            )
            nn.init.normal_(gate_f32.down_weight, std=0.05)
            nn.init.normal_(gate_f32.forget_weight, std=0.1)
            nn.init.normal_(gate_f32.gain_weight, std=0.1)
            for packed in (False, True):
                if packed:
                    gate_f32.pack_weights()
                for T in (0, 1, 7, 16, 128, 2048):
                    h = torch.randn(T, H, device=self.device, dtype=torch.float32)
                    m = torch.randn(T, H, device=self.device, dtype=torch.float32)
                    got = gate_f32(h, m)
                    ref = ref_message_gate(
                        h,
                        m,
                        gate_f32.down_weight,
                        gate_f32.forget_weight,
                        gate_f32.gain_weight,
                    )
                    err, _ = _metrics(got, ref)
                    worst_fp32_err = max(worst_fp32_err, err)
                    self.assertLess(
                        err,
                        2e-4,
                        f"MessageGate FP32 H={H} T={T} packed={packed}: {err}",
                    )

            # 2. Production BF16 down_proj (with & without fused BF16 T5 RMSNorm): cos > 0.99999
            gate_bf16 = MessageGate(H, gate_rank=64, down_dtype=torch.bfloat16).to(
                self.device
            )
            nn.init.normal_(gate_bf16.down_weight, std=0.05)
            nn.init.normal_(gate_bf16.forget_weight, std=0.1)
            nn.init.normal_(gate_bf16.gain_weight, std=0.1)
            for packed in (False, True):
                if packed:
                    gate_bf16.pack_weights()
                for T in (0, 1, 7, 16, 128, 2048):
                    h = torch.randn(T, H, device=self.device, dtype=torch.float32)
                    m = torch.randn(T, H, device=self.device, dtype=torch.float32)

                    got = gate_bf16(h, m)
                    ref = ref_message_gate(
                        h,
                        m,
                        gate_bf16.down_weight,
                        gate_bf16.forget_weight,
                        gate_bf16.gain_weight,
                    )
                    _, cos = _metrics(got, ref)
                    worst_bf16_cos = min(worst_bf16_cos, cos)
                    if T > 0:
                        self.assertGreater(
                            cos,
                            0.99999,
                            f"MessageGate BF16-down H={H} T={T} packed={packed}: cos={cos}",
                        )

                    got_n = gate_bf16(h, m, norm_weight=norm_w)
                    ref_n = ref_message_gate(
                        h,
                        m,
                        gate_bf16.down_weight,
                        gate_bf16.forget_weight,
                        gate_bf16.gain_weight,
                        norm_weight=norm_w,
                    )
                    self.assertEqual(got_n.dtype, torch.bfloat16)
                    _, cos_n = _metrics(got_n, ref_n)
                    worst_bf16_cos = min(worst_bf16_cos, cos_n)
                    if T > 0:
                        self.assertGreater(
                            cos_n,
                            0.99999,
                            f"MessageGate+Norm H={H} T={T} packed={packed}: cos={cos_n}",
                        )
        print(
            f"[PASS] MessageGate parity: worst FP32 max_abs={worst_fp32_err:.2e}, "
            f"worst BF16 cos={worst_bf16_cos:.7f}"
        )

    def test_cuda_graph_capture_and_10_replays(self) -> None:
        """Capture AttnRes + State + MessageAttnRes + MessageGate into a CUDA Graph and
        verify 10 replays with fresh live inputs match eager execution bit-for-bit!
        """
        T, H = 7, 2304
        embed_static = torch.randn(T, H, device=self.device, dtype=torch.bfloat16)
        ao0_static = torch.randn(T, H, device=self.device, dtype=torch.bfloat16) * 0.1
        mo0_static = torch.randn(T, H, device=self.device, dtype=torch.bfloat16) * 0.1
        ao1_static = torch.randn(T, H, device=self.device, dtype=torch.bfloat16) * 0.1
        mo1_static = torch.randn(T, H, device=self.device, dtype=torch.bfloat16) * 0.1

        state = Inkling2AttnResState(
            embed_static,
            max_blocks=9,
            n_layers_per_block=1,
            state_dtype=torch.float32,
            enable_loop_buffers=True,
        )
        block_res3 = BlockAttentionResidual(H, num_queries=3).to(self.device)
        msg_res = MessageAttentionResidual(2, H).to(self.device)
        gate = MessageGate(H, gate_rank=64).to(self.device)
        nn.init.normal_(block_res3.query, std=0.2)
        nn.init.normal_(msg_res.query, std=0.2)
        nn.init.normal_(gate.down_weight, std=0.05)
        nn.init.normal_(gate.forget_weight, std=0.1)
        nn.init.normal_(gate.gain_weight, std=0.1)
        gate.pack_weights()

        norm_w3 = (
            torch.randn(3, H, device=self.device, dtype=torch.bfloat16) * 0.2 + 1.0
        )
        norm_w1 = torch.randn(H, device=self.device, dtype=torch.bfloat16) * 0.2 + 1.0
        out_ar3 = torch.empty(3, T, H, device=self.device, dtype=torch.bfloat16)
        out_msg = torch.empty(4, T, H, device=self.device, dtype=torch.float32)
        out_gate = torch.empty(T, H, device=self.device, dtype=torch.bfloat16)

        def step() -> None:
            state.reset(embed_static)
            state.save_snapshot()
            state.add_attention_output(0, ao0_static, is_block_boundary=True)
            state.add_mlp_output(mo0_static)
            state.add_attention_output(1, ao1_static, is_block_boundary=True)
            state.add_mlp_output(mo1_static)
            prev = state.restore_snapshot(save_prev_pass=True, skip_first_loop_block=1)
            msg_res(prev, 0, out=out_msg)
            state.add_attention_output(0, ao0_static, is_block_boundary=True)
            block_res3(state.active_states, norm_weights=norm_w3, out=out_ar3)
            gate(out_ar3[0].float(), out_msg[0], norm_weight=norm_w1, out=out_gate)

        # Warmup outside capture
        for _ in range(3):
            step()
        torch.cuda.synchronize()

        # Capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()

        # 10 replays with distinct live inputs, checking bit-exact match vs eager!
        for r in range(10):
            gen = torch.Generator(device=self.device).manual_seed(1000 + r)
            e_live = torch.randn(
                T, H, device=self.device, dtype=torch.bfloat16, generator=gen
            )
            a0_live = (
                torch.randn(
                    T, H, device=self.device, dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )
            m0_live = (
                torch.randn(
                    T, H, device=self.device, dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )
            a1_live = (
                torch.randn(
                    T, H, device=self.device, dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )
            m1_live = (
                torch.randn(
                    T, H, device=self.device, dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )

            embed_static.copy_(e_live)
            ao0_static.copy_(a0_live)
            mo0_static.copy_(m0_live)
            ao1_static.copy_(a1_live)
            mo1_static.copy_(m1_live)
            g.replay()
            torch.cuda.synchronize()

            g_ar3 = out_ar3.clone()
            g_msg = out_msg.clone()
            g_gate = out_gate.clone()

            # Eager reference on identical live inputs
            step()
            torch.cuda.synchronize()

            self.assertTrue(
                torch.equal(g_ar3, out_ar3), f"Replay {r}: out_ar3 not bit-exact!"
            )
            self.assertTrue(
                torch.equal(g_msg, out_msg), f"Replay {r}: out_msg not bit-exact!"
            )
            self.assertTrue(
                torch.equal(g_gate, out_gate), f"Replay {r}: out_gate not bit-exact!"
            )

        print("[PASS] CUDA Graph capture + 10 live-input replays bit-exact!")

    def test_m1_fast_path_and_batched_message_gate(self) -> None:
        """Verify M==1 zero-softmax path, commit_block + skip_partial_copy, and batched QKV MessageGate."""
        for H in (512, 2304, 4608):
            for Q in (1, 3, 4):
                for normalize_values in (True, False):
                    st = torch.randn(1, 37, H, device=self.device, dtype=torch.float32)
                    q = torch.randn(Q, H, device=self.device, dtype=torch.float32) * 0.3
                    nw = (
                        torch.randn(Q, H, device=self.device, dtype=torch.bfloat16)
                        * 0.2
                        + 1.0
                    )
                    ref = ref_block_attn_res(
                        st, q, nw, normalize_values=normalize_values
                    )
                    got = fused_attn_res_rmsnorm(
                        st,
                        q,
                        nw,
                        normalize_values=normalize_values,
                        out_dtype=torch.bfloat16,
                    )
                    cos = F.cosine_similarity(
                        got.float().flatten(), ref.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.99999)
                    ref_f32 = ref_block_attn_res(
                        st, q, None, normalize_values=normalize_values
                    )
                    got_f32 = fused_attn_res_rmsnorm(
                        st, q, None, normalize_values=normalize_values
                    )
                    self.assertLess((got_f32 - ref_f32).abs().max().item(), 2e-5)

        # commit_block + skip_partial_copy=True trajectory vs reference
        H, T = 2304, 9
        emb = torch.randn(T, H, device=self.device, dtype=torch.bfloat16)
        st_opt = Inkling2AttnResState(
            emb,
            max_blocks=9,
            n_layers_per_block=2,
            state_dtype=torch.float32,
            enable_loop_buffers=True,
        )
        st_ref = Inkling2AttnResState(
            emb,
            max_blocks=9,
            n_layers_per_block=2,
            state_dtype=torch.float32,
            enable_loop_buffers=True,
        )
        st_opt.save_snapshot(skip_partial_copy=True)
        st_ref.save_snapshot(skip_partial_copy=False)
        for p in range(3):
            if p > 0:
                prev_opt = st_opt.restore_snapshot(
                    save_prev_pass=True, skip_first_loop_block=1, restore_partial=False
                )
                prev_ref = st_ref.restore_snapshot(
                    save_prev_pass=True, skip_first_loop_block=1, restore_partial=True
                )
                self.assertTrue(torch.equal(prev_opt, prev_ref))
            a0 = torch.randn(T, H, device=self.device, dtype=torch.float32) * 0.1
            m0 = torch.randn(T, H, device=self.device, dtype=torch.float32) * 0.1
            st_opt.commit_block().copy_(a0)
            st_opt.partial.add_(m0)
            st_ref.add_attention_output(0, a0, is_block_boundary=True)
            st_ref.add_mlp_output(m0)
            self.assertTrue(torch.equal(st_opt.active_states, st_ref.active_states))

        # Batched MessageGate (Q=3): shared h + shared nw AND per-q h + per-q nw, decode & prefill
        Q, R = 3, 64
        for down_dtype in (torch.bfloat16, torch.float32):
            gates = [
                MessageGate(H, gate_rank=R, down_dtype=down_dtype).to(self.device)
                for _ in range(Q)
            ]
            for g in gates:
                nn.init.normal_(g.down_weight, std=0.05)
                nn.init.normal_(g.forget_weight, std=0.1)
                nn.init.normal_(g.gain_weight, std=0.1)
                g.pack_weights()
            down_t = (
                torch.stack([g.down_weight.data for g in gates], dim=0)
                .transpose(1, 2)
                .contiguous()
            )
            fg_p = torch.stack([g._fg_weight_packed for g in gates], dim=0).contiguous()
            nw3 = (
                torch.randn(Q, H, device=self.device, dtype=torch.bfloat16) * 0.2 + 1.0
            )
            nw1 = nw3[0]

            for T_case in (1, 7, 128):
                h1 = torch.randn(T_case, H, device=self.device, dtype=torch.float32)
                h3 = torch.randn(Q, T_case, H, device=self.device, dtype=torch.float32)
                m3 = torch.randn(Q, T_case, H, device=self.device, dtype=torch.float32)

                got_sh = fused_message_gate_batched(
                    h1, m3, down_t, fg_p, norm_weights=nw1, out_dtype=torch.bfloat16
                )
                ref_sh = torch.stack(
                    [
                        ref_message_gate(
                            h1,
                            m3[q],
                            gates[q].down_weight,
                            gates[q].forget_weight,
                            gates[q].gain_weight,
                            norm_weight=nw1,
                        ).to(torch.bfloat16)
                        for q in range(Q)
                    ],
                    dim=0,
                )
                cos_sh = F.cosine_similarity(
                    got_sh.float().flatten(), ref_sh.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_sh, 0.99998)

                got_3 = fused_message_gate_batched(
                    h3, m3, down_t, fg_p, norm_weights=nw3, out_dtype=torch.bfloat16
                )
                ref_3 = torch.stack(
                    [
                        ref_message_gate(
                            h3[q],
                            m3[q],
                            gates[q].down_weight,
                            gates[q].forget_weight,
                            gates[q].gain_weight,
                            norm_weight=nw3[q],
                        ).to(torch.bfloat16)
                        for q in range(Q)
                    ],
                    dim=0,
                )
                cos_3 = F.cosine_similarity(
                    got_3.float().flatten(), ref_3.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_3, 0.99998)


if __name__ == "__main__":
    unittest.main()
