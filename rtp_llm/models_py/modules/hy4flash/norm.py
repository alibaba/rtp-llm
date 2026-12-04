'Shared RMSNorm for the hy4flash module package (reference HYV4RMSNorm).'
import torch
from rtp_llm.models_py.modules.hy4flash.norm_kernels import (_can_use_norm_kernel, rmsnorm_fused,)
def hy4_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    if (x.is_cuda and torch.version.hip is None and not torch.is_grad_enabled()
        and x.dtype in (torch.bfloat16, torch.float16) and gamma.dtype == x.dtype and x.is_contiguous()
        and gamma.is_cuda and gamma.is_contiguous() and x.dim() in (2, 3) and x.numel() > 0):
        try:
            import flashinfer
            flat = x.view(-1, int(x.shape[-1]))
            out = torch.empty_like(flat)
            flashinfer.norm.rmsnorm(flat, gamma, eps=float(eps), out=out)
            return out.view(*x.shape)
        except Exception:
            pass
    if _can_use_norm_kernel(x, gamma):
        return rmsnorm_fused(x, gamma, eps)
    dtype = x.dtype
    x = x.float()
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * gamma.float()).to(dtype)
