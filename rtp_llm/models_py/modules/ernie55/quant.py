"""ERNIE-5.5 eager FP8 blockwise linear + norms + activation (reference path).

Reference arithmetic:
  * FP8 dequant: ``W[i,j] = float(W_fp8)[i,j] * scale_inv[i//128, j//128]``
    (F32 scales holding exact powers of two — scale_fmt ue8m0).
  * RMSNorm: ``(x_f32 * rsqrt(mean(x_f32^2) + eps) * w_f32).to(w.dtype)``.
  * SiTU-GLU: ``(beta*tanh(g/beta) * sigmoid_precise(g)) *
    (beta_lin*tanh(u/beta_lin) or u)`` in fp32, rounded once.
  * multimax: piecewise correction in fp32.

The eager dequant path is the correctness oracle; DeepGEMM fp8 GEMMs replace
it in the optimization phase (dsv4's ``_v4_fp8_linear_from_dict`` contract).
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F

_BLOCK = 128


class Fp8BlockLinear(torch.nn.Module):
    """``y = x @ dequant(W)^T`` with optional bias-free blockwise FP8 weight.

    ``weight`` is ``[N, K]`` e4m3; ``scale`` is ``[ceil(N/128), ceil(K/128)]``
    F32 (ue8m0 semantics). Dequantizes once at construction (weights are
    static); the returned linear is BF16 matmul.
    """

    def __init__(self, weight: torch.Tensor, scale: Optional[torch.Tensor]):
        super().__init__()
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            # Already-dequantized (BF16) tensor — pass through.
            self.weight = weight
            self.scale = None
        else:
            assert scale is not None, "FP8 weight without scale"
            n, k = weight.shape
            assert scale.shape == (math.ceil(n / _BLOCK), math.ceil(k / _BLOCK)), (
                f"scale shape {tuple(scale.shape)} does not match weight "
                f"{(n, k)} / {_BLOCK}"
            )
            with torch.no_grad():
                w = weight.to(torch.float32)
                # dequant by block: expand each block scale over its block
                n_blocks, k_blocks = scale.shape
                scale_rows = scale.repeat_interleave(_BLOCK, dim=0)[:n]
                scale_cols = scale_rows.repeat_interleave(_BLOCK, dim=1)[:, :k]
                dequant = (w * scale_cols).to(torch.bfloat16)
            self.weight = dequant
            self.scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class ErnieRMSNorm(torch.nn.Module):
    """Reference RMSNorm arithmetic: fp32 stats, weight in fp32, one rounding."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.weight.dtype
        xf = x.to(torch.float32)
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.to(torch.float32)).to(w_dtype)


def weightless_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-head weightless RMSNorm over the last dim (H-layer q, REF step 2)."""
    xf = x.to(torch.float32)
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return normed.to(x.dtype)


class LayerNormFp32(torch.nn.Module):
    """D-indexer k_norm: LayerNorm with weight+bias, fp32 stats."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        mean = xf.mean(-1, keepdim=True)
        var = xf.pow(2).mean(-1, keepdim=True) - mean.pow(2)
        normed = (xf - mean) / torch.sqrt(var + self.eps)
        out = normed * self.weight.to(torch.float32) + self.bias.to(torch.float32)
        return out.to(x.dtype)


def situ_glu(x: torch.Tensor, beta: float, beta_lin: Optional[float]) -> torch.Tensor:
    """SiTU-GLU on ``[..., 2n]`` (gate|up halves), fp32 compute, one rounding.

    ``out = (beta*tanh(g/beta) * sigmoid(g)) * (beta_lin*tanh(u/beta_lin) or u)``
    """
    gate, up = x.chunk(2, dim=-1)
    gf = gate.to(torch.float32)
    out = (beta * torch.tanh(gf / beta)) * torch.sigmoid(gf)
    if beta_lin is not None:
        uf = up.to(torch.float32)
        out = out * (beta_lin * torch.tanh(uf / beta_lin))
    else:
        out = out * up
    return out.to(x.dtype)


def multimax(
    logits: torch.Tensor, ranges: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """``x + t0*relu(r0-x) + t1*relu(x-r1) + t2*relu(r2-x)^2 + t3*relu(x-r3)^2``."""
    r0, r1, r2, r3 = ranges.unbind()
    t0, t1, t2, t3 = scales.unbind()
    x = logits.to(torch.float32)
    out = (
        x
        + t0.to(torch.float32) * torch.relu(r0.to(torch.float32) - x)
        + t1.to(torch.float32) * torch.relu(x - r1.to(torch.float32))
        + t2.to(torch.float32) * torch.relu(r2.to(torch.float32) - x).square()
        + t3.to(torch.float32) * torch.relu(x - r3.to(torch.float32)).square()
    )
    return out.to(logits.dtype)
