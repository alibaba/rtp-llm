"""ERNIE-5.5 split-feature latent MoE (E layer) — eager reference path.

Reference arithmetic (Megatron-Bridge ``modeling_ernie55/moe.py``):

1. ``s = sigmoid(x_f32 W^T) + sigmoid(x_f32 W_1^T)`` — two fp32 ``[E, h]``
   GEMMs, scores in ``(0, 2)`` (split-feature routing).
2. noaux_tc: ``I = topk(s + e_bias)``; gate values are the UNBIASED
   ``p = s[I]`` (the bias only selects).
3. ``norm_topk_prob`` with ``k > 1``: ``p = p / (sum(p) + 1e-20)``.
4. learned per-expert scale: ``p = p * rho[I]`` (init 3.0).
5. ``z = fc1_latent(x)`` [T, latent]; routed experts at latent width:
   ``e(z) = SiTU(z w1^T) * (z w3^T)``, scaled by ``p`` BEFORE ``w2``.
6. combine → ``latent_norm`` (RMSNorm) → ``fc2_latent`` → hidden; the
   ungated shared expert runs on the FULL-width input and its output is
   added (MTP drafts share this math — ERNIE ECHO loads the layer-43 copy).

Router contract: gate weights ``W``/``W_1`` are fp32 parameters (ckpt BF16,
widened exactly); ``e_bias``/``rho`` fp32; gating/selection/normalization run
in fp32.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.quant_layouts import dequantize_fp4_weight
from rtp_llm.models_py.modules.ernie55.fused_moe.nvfp4_moe import (
    dequantize_nvfp4_weight,
    quantize_dequantize_activation_nvfp4,
)
from rtp_llm.models_py.modules.ernie55.quant import ErnieRMSNorm, Fp8BlockLinear
from rtp_llm.utils.model_weight import W

_TOPK_NORM_EPS = 1e-20


class ErnieSplitFeatureRouter(torch.nn.Module):
    """Two-sigmoid split-feature router with noaux_tc + learned per-expert scale."""

    def __init__(self, layer_weights):
        super().__init__()
        # ckpt stores both gate matrices BF16; the reference keeps them fp32
        # (exact widening on load).
        self.weight = layer_weights[W.ernie_router_w].to(torch.float32)
        self.weight_1 = layer_weights[W.ernie_router_w1].to(torch.float32)
        self.expert_bias = layer_weights[W.ernie_router_bias].to(torch.float32)
        self.rho = layer_weights[W.ernie_router_rho].to(torch.float32)

    def gating(self, x: torch.Tensor) -> torch.Tensor:
        """fp32 split-feature scores ``sigmoid(x W^T) + sigmoid(x W_1^T)``."""
        xf = x.to(torch.float32)
        return torch.sigmoid(F.linear(xf, self.weight)) + torch.sigmoid(
            F.linear(xf, self.weight_1)
        )

    def routing(
        self, scores: torch.Tensor, topk: int, topk_norm: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select experts on biased scores; weight with unbiased scores.

        Returns ``(probs, top_indices)``: fp32 ``[T, k]`` and int64 ``[T, k]``.
        """
        s = scores.reshape(-1, self.weight.shape[0]).to(torch.float32)
        top_indices = torch.topk(s + self.expert_bias, k=topk, dim=-1).indices
        probs = s.gather(-1, top_indices)
        if topk_norm and topk > 1:
            probs = probs / (probs.sum(dim=-1, keepdim=True) + _TOPK_NORM_EPS)
        probs = probs * self.rho[top_indices]
        return probs, top_indices


class ErnieLatentMoe(torch.nn.Module):
    """Latent MoE layer: latent projections + routed experts + shared expert.

    Eager reference: per-expert gather/scatter loops (oracle correctness); the
    fused_moe executor path runs in production on CUDA.
    """

    def __init__(self, args, layer_weights):
        super().__init__()
        self.args = args
        self.router = ErnieSplitFeatureRouter(layer_weights)
        self.fc1_latent = Fp8BlockLinear(
            layer_weights[W.ernie_moe_fc1_latent_w],
            layer_weights[W.ernie_moe_fc1_latent_s],
        )
        self.fc2_latent = Fp8BlockLinear(
            layer_weights[W.ernie_moe_fc2_latent_w],
            layer_weights[W.ernie_moe_fc2_latent_s],
        )
        # latent RMSNorm before the up-projection (latent_moe_use_norm).
        self.latent_norm = (
            ErnieRMSNorm(layer_weights[W.ernie_moe_latent_norm], args.norm_eps)
            if (
                W.ernie_moe_latent_norm in layer_weights
                and layer_weights[W.ernie_moe_latent_norm] is not None
            )
            else None
        )
        # routed experts: stacked [E, N, K] fp8 (+ scales [E, nb, kb])
        self.experts_w1 = layer_weights[W.ernie_routed_w1_w]
        self.experts_w2 = layer_weights[W.ernie_routed_w2_w]
        self.experts_w3 = layer_weights[W.ernie_routed_w3_w]
        self.experts_w1_s = (
            layer_weights[W.ernie_routed_w1_s]
            if W.ernie_routed_w1_s in layer_weights
            else None
        )
        self.experts_w2_s = (
            layer_weights[W.ernie_routed_w2_s]
            if W.ernie_routed_w2_s in layer_weights
            else None
        )
        self.experts_w3_s = (
            layer_weights[W.ernie_routed_w3_s]
            if W.ernie_routed_w3_s in layer_weights
            else None
        )
        self.experts_w1_s2 = (
            layer_weights[W.ernie_routed_w1_s2]
            if W.ernie_routed_w1_s2 in layer_weights
            else None
        )
        self.experts_w2_s2 = (
            layer_weights[W.ernie_routed_w2_s2]
            if W.ernie_routed_w2_s2 in layer_weights
            else None
        )
        self.experts_w3_s2 = (
            layer_weights[W.ernie_routed_w3_s2]
            if W.ernie_routed_w3_s2 in layer_weights
            else None
        )
        self.is_nvfp4 = (
            self.experts_w1.dtype == torch.uint8 and self.experts_w1_s2 is not None
        )
        self.has_shared = args.n_shared_experts > 0
        if self.has_shared:
            self.shared_w1 = Fp8BlockLinear(
                layer_weights[W.ernie_shared_w1_w],
                layer_weights[W.ernie_shared_w1_s],
            )
            self.shared_w2 = Fp8BlockLinear(
                layer_weights[W.ernie_shared_w2_w],
                layer_weights[W.ernie_shared_w2_s],
            )
            self.shared_w3 = Fp8BlockLinear(
                layer_weights[W.ernie_shared_w3_w],
                layer_weights[W.ernie_shared_w3_s],
            )

    def _dequant_single_expert(
        self,
        w: torch.Tensor,
        s: Optional[torch.Tensor],
        expert_idx: int,
        dtype: torch.dtype,
        s2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """On-demand single-expert FP8/MXFP4/NVFP4 dequantization (avoids 12 GiB peak)."""
        w_e = w[expert_idx]
        if w_e.dtype == torch.uint8 and s is not None and s2 is not None:
            return dequantize_nvfp4_weight(
                w_e, s[expert_idx], s2[expert_idx], dtype=dtype
            )
        if w_e.dtype == torch.int8 and s is not None:
            return dequantize_fp4_weight(w_e, s[expert_idx]).to(dtype)
        if w_e.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and s is not None:
            n, k = w_e.shape
            wf = w_e.to(torch.float32)
            s_e = s[expert_idx]
            scale_rows = s_e.repeat_interleave(128, dim=0)[:n, :]
            scale_cols = scale_rows.repeat_interleave(128, dim=1)[:, :k]
            return (wf * scale_cols).to(dtype)
        return w_e.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: [T, hidden] (pre-MLP norm output, bf16). Returns [T, hidden]."""
        args = self.args
        scores = self.router.gating(x)
        probs, top_indices = self.router.routing(
            scores, args.n_activated_experts, topk_norm=args.norm_topk_prob
        )

        z = self.fc1_latent(x)  # [T, latent]
        if self.is_nvfp4 and z.shape[0] > 0:
            z = quantize_dequantize_activation_nvfp4(z)
        routed = torch.zeros_like(z)
        if z.shape[0] > 0:
            flat_p = probs.reshape(-1)
            flat_i = top_indices.reshape(-1)
            t_rows = torch.arange(z.shape[0], device=z.device).repeat_interleave(
                args.n_activated_experts
            )
            # group token-slots by expert
            order = flat_i.argsort()
            sorted_experts = flat_i[order]
            sorted_tokens = t_rows[order]
            sorted_p = flat_p[order].to(torch.float32)
            boundaries = torch.searchsorted(
                sorted_experts,
                torch.arange(
                    args.n_routed_experts + 1,
                    device=z.device,
                    dtype=sorted_experts.dtype,
                ),
            )
            bounds_cpu = boundaries.tolist()
            for e in range(args.n_routed_experts):
                lo, hi = bounds_cpu[e], bounds_cpu[e + 1]
                if lo == hi:
                    continue
                tokens = sorted_tokens[lo:hi]
                ze = z[tokens]
                w1_e = self._dequant_single_expert(
                    self.experts_w1,
                    self.experts_w1_s,
                    e,
                    z.dtype,
                    s2=self.experts_w1_s2,
                )
                w3_e = self._dequant_single_expert(
                    self.experts_w3,
                    self.experts_w3_s,
                    e,
                    z.dtype,
                    s2=self.experts_w3_s2,
                )
                w2_e = self._dequant_single_expert(
                    self.experts_w2,
                    self.experts_w2_s,
                    e,
                    z.dtype,
                    s2=self.experts_w2_s2,
                )
                gate = F.linear(ze, w1_e)
                up = F.linear(ze, w3_e)
                h = situ_glu_cat(
                    gate,
                    up,
                    args.activation_situ_beta,
                    args.activation_situ_linear_beta,
                )
                if self.is_nvfp4:
                    h = quantize_dequantize_activation_nvfp4(h)
                # REF: experts round the activation, then its product with the
                # fp32 routing probability (one rounding back to bf16).
                h = (h.to(torch.float32) * sorted_p[lo:hi].unsqueeze(-1)).to(h.dtype)
                out = F.linear(h, w2_e)
                routed.index_add_(0, tokens, out.to(routed.dtype))

        normed = self.latent_norm(routed) if self.latent_norm is not None else routed
        y = self.fc2_latent(normed)

        if self.has_shared:
            g = F.linear(x, self.shared_w1.weight)
            u = F.linear(x, self.shared_w3.weight)
            sh = situ_glu_cat(
                g, u, args.activation_situ_beta, args.activation_situ_linear_beta
            )
            y = y + F.linear(sh, self.shared_w2.weight)
        return y


def situ_glu_cat(
    gate: torch.Tensor, up: torch.Tensor, beta: float, beta_lin
) -> torch.Tensor:
    """SiTU-GLU on precomputed gate/up tensors (same math as quant.situ_glu)."""
    gf = gate.to(torch.float32)
    out = (beta * torch.tanh(gf / beta)) * torch.sigmoid(gf)
    if beta_lin is not None:
        uf = up.to(torch.float32)
        out = out * (beta_lin * torch.tanh(uf / beta_lin))
    else:
        out = out * up
    return out.to(gate.dtype)
