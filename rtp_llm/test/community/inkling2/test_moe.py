"""Unit tests for Inkling-2 Mixed NVFP4 + MXFP8 Sparse MoE with SiTU (SM103 Blackwell)."""

from __future__ import annotations

import unittest
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from rtp_llm.models_py.modules.inkling2.moe import (
    Inkling2SparseMoe,
    _fake_quant_nvfp4_fouroversix_mae,
    dequantize_inkling2_nvfp4,
)

_FP8_E4M3_MAX = 448.0
_TOPK_NORM_EPS = 1e-20


def _dequantize_mxfp8(
    weight_fp8: torch.Tensor, scale_u8: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    sf_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    return (weight_fp8.to(torch.float32) * sf_f32.repeat_interleave(32, dim=-1)).to(dtype)


def _fake_quant_mxfp8(x: torch.Tensor) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    rows, k = x_f32.shape
    xb = x_f32.reshape(rows, k // 32, 32)
    bmax = xb.abs().amax(dim=-1, keepdim=True)
    bits = (bmax / _FP8_E4M3_MAX).clamp(min=1e-30).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = torch.where(bmax > 0.0, exp.clamp(1, 253), torch.full_like(exp, 127))
    s = (exp << 23).view(torch.float32)
    return ((xb / s).to(torch.float8_e4m3fn).to(torch.float32) * s).reshape(rows, k)


def _inkling2_router_reference(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor] = None,
    top_k: int = 8,
    route_scale: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    scores = torch.sigmoid(F.linear(x.to(torch.float32), gate_weight.to(torch.float32)))
    biased = scores + gate_bias.to(torch.float32) if gate_bias is not None else scores
    topk_idx = torch.topk(biased, k=top_k, dim=-1).indices
    topk_w = scores.gather(1, topk_idx)
    return (topk_w / (topk_w.sum(dim=-1, keepdim=True) + _TOPK_NORM_EPS)) * route_scale, topk_idx


def _inkling2_situ_reference(
    gate_up: torch.Tensor, gate_softcap: float = 4.0, up_softcap: float = 25.0
) -> torch.Tensor:
    g = gate_up[..., 0::2].to(torch.float32)
    u = gate_up[..., 1::2].to(torch.float32)
    g_cap = gate_softcap * torch.tanh(g / gate_softcap) if gate_softcap > 0 else g
    u_cap = up_softcap * torch.tanh(u / up_softcap) if up_softcap > 0 else u
    return (g_cap * torch.sigmoid(g) * u_cap).to(gate_up.dtype)


def _ref_moe_inlined(
    x: torch.Tensor,
    scheme: str,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_amax: Optional[torch.Tensor] = None,
    w13_denom: Optional[torch.Tensor] = None,
    w2_amax: Optional[torch.Tensor] = None,
    w2_denom: Optional[torch.Tensor] = None,
    top_k: int = 8,
    route_scale: float = 8.0,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
    ep_rank: int = 0,
    quantize_activations: bool = False,
    **_unused,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    num_tokens, hidden_size = x_2d.shape
    if num_tokens == 0:
        return x.new_empty(orig_shape)
    topk_w, topk_idx = _inkling2_router_reference(
        x_2d, gate_weight, gate_bias, top_k=top_k, route_scale=route_scale
    )
    e_loc = w13_weight.shape[0]
    ep_start, ep_end = ep_rank * e_loc, (ep_rank + 1) * e_loc
    scheme_l = scheme.lower()
    out_f32 = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=x.device)
    flat_idx, flat_w = topk_idx.reshape(-1), topk_w.reshape(-1)
    token_ids = torch.arange(num_tokens, device=x.device).repeat_interleave(top_k)
    local_mask = (flat_idx >= ep_start) & (flat_idx < ep_end)
    if not bool(local_mask.any()):
        return out_f32.to(x.dtype).reshape(orig_shape)

    local_e, local_t, local_w = flat_idx[local_mask] - ep_start, token_ids[local_mask], flat_w[local_mask]
    compute_dtype = torch.float32 if quantize_activations else torch.bfloat16
    x_in = (
        (_fake_quant_nvfp4_fouroversix_mae(x_2d) if scheme_l == "nvfp4" else _fake_quant_mxfp8(x_2d))
        if quantize_activations
        else x_2d.to(torch.bfloat16)
    )
    for e in torch.unique(local_e).tolist():
        sel = local_e == e
        t_sel, w_sel = local_t[sel], local_w[sel]
        if scheme_l == "nvfp4":
            assert w13_amax is not None and w2_amax is not None
            w13_e = dequantize_inkling2_nvfp4(
                w13_weight[e : e + 1], w13_scale[e : e + 1], w13_amax[e : e + 1], denom=w13_denom, dtype=compute_dtype
            )[0]
            w2_e = dequantize_inkling2_nvfp4(
                w2_weight[e : e + 1], w2_scale[e : e + 1], w2_amax[e : e + 1], denom=w2_denom, dtype=compute_dtype
            )[0]
        else:
            w13_e = _dequantize_mxfp8(w13_weight[e : e + 1], w13_scale[e : e + 1], dtype=compute_dtype)[0]
            w2_e = _dequantize_mxfp8(w2_weight[e : e + 1], w2_scale[e : e + 1], dtype=compute_dtype)[0]
        act = _inkling2_situ_reference(
            F.linear(x_in[t_sel], w13_e), gate_softcap=gate_softcap, up_softcap=up_softcap
        )
        if quantize_activations:
            act = _fake_quant_nvfp4_fouroversix_mae(act) if scheme_l == "nvfp4" else _fake_quant_mxfp8(act)
        out_f32.index_add_(0, t_sel, F.linear(act, w2_e).to(torch.float32) * w_sel.unsqueeze(-1))
    return out_f32.to(x.dtype).reshape(orig_shape)


def _make_synthetic_nvfp4_weights(
    num_local_experts: int, out_dim: int, in_dim: int, device: torch.device, std: float = 0.02, seed: int = 0
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_f = (torch.randn((num_local_experts, out_dim, in_dim), generator=gen, dtype=torch.float32) * std).to(device)
    amax = w_f.abs().amax(dim=(1, 2)).clamp(min=1e-4)
    denom = torch.tensor([2688.0], dtype=torch.float32, device=device)
    vb = (w_f * (2688.0 / amax.view(-1, 1, 1))).view(num_local_experts, out_dim, in_dim // 16, 16)
    scale = (vb.abs().amax(dim=-1) / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
    s_f32 = scale.to(torch.float32).unsqueeze(-1)
    u = torch.where(s_f32 > 0, vb / s_f32.clamp(min=1e-30), 0.0)
    ax = u.abs()
    mag = (
        (ax > 0.25).to(torch.uint8) + (ax >= 0.75).to(torch.uint8) + (ax > 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8) + (ax > 2.5).to(torch.uint8) + (ax >= 3.5).to(torch.uint8)
        + (ax > 5.0).to(torch.uint8)
    )
    code = torch.where((u < 0) & (mag != 0), mag | 8, mag).view(num_local_experts, out_dim, in_dim // 2, 2)
    packed = (code[..., 0] & 0x0F) | ((code[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale.contiguous(), amax.contiguous(), denom


def _make_synthetic_mxfp8_weights(
    num_local_experts: int, out_dim: int, in_dim: int, device: torch.device, std: float = 0.02, seed: int = 0
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_f = (torch.randn((num_local_experts, out_dim, in_dim), generator=gen, dtype=torch.float32) * std).to(device)
    wb = w_f.view(num_local_experts, out_dim, in_dim // 32, 32)
    bmax = wb.abs().amax(dim=-1)
    bits = (bmax / 448.0).clamp(min=1e-30).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = torch.where(bmax > 0, exp.clamp(1, 253), torch.full_like(exp, 127))
    s_f32 = (exp << 23).view(torch.float32).unsqueeze(-1)
    return (wb / s_f32).to(torch.float8_e4m3fn).view(num_local_experts, out_dim, in_dim).contiguous(), exp.to(torch.uint8).contiguous()


def _unit_rms_input(num_tokens: int, hidden_size: int, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.float32).to(device)
    return (x / x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)).to(torch.bfloat16)


def _build_moe_kwargs(scheme: str, e_total: int, e_local: int, hidden: int, inter: int, device: torch.device, seed_base: int, ep_rank: int = 0, ep_size: int = 1):
    gw = (torch.randn((e_total, hidden), device=device) * 0.04).to(torch.bfloat16)
    gb = torch.randn((e_total,), dtype=torch.float32, device=device) * 0.05
    if scheme == "nvfp4":
        w13_q, w13_s, w13_a, w13_d = _make_synthetic_nvfp4_weights(e_local, 2 * inter, hidden, device, std=1.0 / (hidden**0.5), seed=seed_base)
        w2_q, w2_s, w2_a, w2_d = _make_synthetic_nvfp4_weights(e_local, hidden, inter, device, std=1.0 / (inter**0.5), seed=seed_base + 1)
        return dict(
            scheme="nvfp4", gate_weight=gw, gate_bias=gb,
            w13_weight=w13_q, w13_scale=w13_s, w13_amax=w13_a, w13_denom=w13_d,
            w2_weight=w2_q, w2_scale=w2_s, w2_amax=w2_a, w2_denom=w2_d,
            ep_rank=ep_rank, ep_size=ep_size,
        )
    w13_q, w13_s = _make_synthetic_mxfp8_weights(e_local, 2 * inter, hidden, device, std=1.0 / (hidden**0.5), seed=seed_base)
    w2_q, w2_s = _make_synthetic_mxfp8_weights(e_local, hidden, inter, device, std=1.0 / (inter**0.5), seed=seed_base + 1)
    return dict(
        scheme="mxfp8", gate_weight=gw, gate_bias=gb,
        w13_weight=w13_q, w13_scale=w13_s, w2_weight=w2_q, w2_scale=w2_s,
        ep_rank=ep_rank, ep_size=ep_size,
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2SparseMoe(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")
        torch.manual_seed(1234)

    def _run_parity_suite(
        self, *, name: str, scheme: str, num_experts: int, ep_size: int, ep_rank: int,
        hidden: int, inter: int, token_counts: tuple[int, ...],
        cos_thresh_exact_quant: float, cos_thresh_bf16_unquant: float,
    ) -> None:
        kwargs = _build_moe_kwargs(scheme, num_experts, num_experts // ep_size, hidden, inter, self.device, 101 if scheme == "nvfp4" else 303, ep_rank=ep_rank, ep_size=ep_size)
        moe = Inkling2SparseMoe(**kwargs)
        major, _ = torch.cuda.get_device_capability(self.device)
        if major == 10:
            self.assertEqual(moe._backend, f"flashinfer_{scheme}")
        for t in token_counts:
            x = _unit_rms_input(t, hidden, self.device, seed=1000 + t)
            out = moe(x, reduce_output=False)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(out.dtype, x.dtype)
            self.assertTrue(torch.isfinite(out).all(), f"{name} T={t} non-finite")
            ref_q = _ref_moe_inlined(x, quantize_activations=True, **kwargs)
            ref_bf16 = _ref_moe_inlined(x, quantize_activations=False, **kwargs)
            if ref_q.float().norm().item() == 0.0:
                self.assertEqual(out.float().abs().max().item(), 0.0)
                continue
            cos_q = F.cosine_similarity(out.float().flatten(), ref_q.float().flatten(), dim=0).item()
            cos_bf16 = F.cosine_similarity(out.float().flatten(), ref_bf16.float().flatten(), dim=0).item()
            self.assertGreater(cos_q, cos_thresh_exact_quant, f"{name} T={t} cos_q={cos_q:.6f}")
            self.assertGreater(cos_bf16, cos_thresh_bf16_unquant, f"{name} T={t} cos_bf16={cos_bf16:.6f}")

    def test_mini_nvfp4_parity(self) -> None:
        self._run_parity_suite(
            name="Mini-NVFP4", scheme="nvfp4", num_experts=128, ep_size=1, ep_rank=0,
            hidden=2304, inter=1152, token_counts=(1, 4, 16, 64, 512),
            cos_thresh_exact_quant=0.9985, cos_thresh_bf16_unquant=0.985,
        )

    def test_mini_mxfp8_parity(self) -> None:
        self._run_parity_suite(
            name="Mini-MXFP8", scheme="mxfp8", num_experts=128, ep_size=1, ep_rank=0,
            hidden=2304, inter=1152, token_counts=(1, 4, 16, 64, 512),
            cos_thresh_exact_quant=0.9995, cos_thresh_bf16_unquant=0.998,
        )

    def test_ep_sharding_sum_matches_ep1(self) -> None:
        e_total, ep_size, hidden, inter = 32, 4, 1024, 512
        e_local = e_total // ep_size
        gw = (torch.randn((e_total, hidden), device=self.device) * 0.05).to(torch.bfloat16)
        gb = torch.randn((e_total,), dtype=torch.float32, device=self.device) * 0.05
        for scheme in ("nvfp4", "mxfp8"):
            if scheme == "nvfp4":
                w13_q, w13_s, w13_a, w13_d = _make_synthetic_nvfp4_weights(e_total, 2 * inter, hidden, self.device, std=0.03, seed=11)
                w2_q, w2_s, w2_a, w2_d = _make_synthetic_nvfp4_weights(e_total, hidden, inter, self.device, std=0.03, seed=12)
                moe_ep1 = Inkling2SparseMoe(
                    scheme="nvfp4", gate_weight=gw, gate_bias=gb,
                    w13_weight=w13_q, w13_scale=w13_s, w13_amax=w13_a, w13_denom=w13_d,
                    w2_weight=w2_q, w2_scale=w2_s, w2_amax=w2_a, w2_denom=w2_d,
                )
                ranks = [
                    Inkling2SparseMoe(
                        scheme="nvfp4", gate_weight=gw, gate_bias=gb,
                        w13_weight=w13_q[r * e_local : (r + 1) * e_local], w13_scale=w13_s[r * e_local : (r + 1) * e_local],
                        w13_amax=w13_a[r * e_local : (r + 1) * e_local], w13_denom=w13_d,
                        w2_weight=w2_q[r * e_local : (r + 1) * e_local], w2_scale=w2_s[r * e_local : (r + 1) * e_local],
                        w2_amax=w2_a[r * e_local : (r + 1) * e_local], w2_denom=w2_d, ep_rank=r, ep_size=ep_size,
                    )
                    for r in range(ep_size)
                ]
            else:
                w13_q, w13_s = _make_synthetic_mxfp8_weights(e_total, 2 * inter, hidden, self.device, std=0.03, seed=13)
                w2_q, w2_s = _make_synthetic_mxfp8_weights(e_total, hidden, inter, self.device, std=0.03, seed=14)
                moe_ep1 = Inkling2SparseMoe(scheme="mxfp8", gate_weight=gw, gate_bias=gb, w13_weight=w13_q, w13_scale=w13_s, w2_weight=w2_q, w2_scale=w2_s)
                ranks = [
                    Inkling2SparseMoe(
                        scheme="mxfp8", gate_weight=gw, gate_bias=gb,
                        w13_weight=w13_q[r * e_local : (r + 1) * e_local], w13_scale=w13_s[r * e_local : (r + 1) * e_local],
                        w2_weight=w2_q[r * e_local : (r + 1) * e_local], w2_scale=w2_s[r * e_local : (r + 1) * e_local], ep_rank=r, ep_size=ep_size,
                    )
                    for r in range(ep_size)
                ]
            for t in (1, 16):
                x = _unit_rms_input(t, hidden, self.device, seed=500 + t)
                out_ep1 = moe_ep1(x, reduce_output=False)
                out_sum = sum(m(x, reduce_output=False).float() for m in ranks).to(torch.bfloat16)
                self.assertGreater(F.cosine_similarity(out_ep1.float().flatten(), out_sum.float().flatten(), dim=0).item(), 0.99999)

    def test_cuda_graph_capture_and_10_replays(self) -> None:
        e, hidden, inter = 128, 2304, 1152
        moe_nv = Inkling2SparseMoe(**_build_moe_kwargs("nvfp4", e, e, hidden, inter, self.device, 901))
        moe_mx = Inkling2SparseMoe(**_build_moe_kwargs("mxfp8", e, e, hidden, inter, self.device, 903))
        for scheme_name, moe in (("nvfp4", moe_nv), ("mxfp8", moe_mx)):
            for t in (1, 8):
                static_x = _unit_rms_input(t, hidden, self.device, seed=2000 + t)
                for _ in range(3):
                    _ = moe(static_x)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = moe(static_x)
                torch.cuda.synchronize()
                for step in range(10):
                    live_x = (_unit_rms_input(t, hidden, self.device, seed=3000 + step * 17 + t).float() * (0.25 + 0.5 * (step % 5))).to(torch.bfloat16)
                    static_x.copy_(live_x)
                    graph.replay()
                    torch.cuda.synchronize()
                    cg_out = static_out.clone()
                    eager_out = moe(live_x)
                    torch.cuda.synchronize()
                    self.assertEqual((cg_out.float() - eager_out.float()).abs().max().item(), 0.0, f"{scheme_name} T={t} step={step}")


if __name__ == "__main__":
    unittest.main()
