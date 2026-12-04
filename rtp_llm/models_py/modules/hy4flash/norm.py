"""Shared RMSNorm for the hy4flash module package (reference HYV4RMSNorm).

P1 of the glue-elimination plan: the CUDA+contiguous+D<=4096 geometry
dispatches to ONE Triton launch (``norm_kernels.rmsnorm_fused`` — the
fused_kv_write latent-norm core, bit-exact at the pinned D's); every
gate-miss keeps this eager body verbatim. All 21 call sites fan out
through this single function — zero per-site changes."""

import torch

from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
    _can_use_norm_kernel,
    rmsnorm_fused,
)


def hy4_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    if _can_use_norm_kernel(x, gamma):
        return rmsnorm_fused(x, gamma, eps)
    dtype = x.dtype
    x = x.float()
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * gamma.float()).to(dtype)
