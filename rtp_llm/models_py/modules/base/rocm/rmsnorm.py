"""ROCm RMSNorm dispatch shared by runtime and parameter owners."""

import torch
from aiter import rms_norm, rmsnorm2d_fwd_opus, rmsnorm2d_fwd_with_add_opus
from aiter import rmsnorm2d_fwd_with_add as fused_add_rmsnorm


def _requires_opus_rmsnorm(hidden_states: torch.Tensor) -> bool:
    # AITER's module_rmsnorm_quant HIP fast path uses 4-byte vector accesses for
    # 2-byte inputs and corrupts row boundaries when the hidden size is odd.
    return (
        hidden_states.dim() == 2
        and hidden_states.element_size() == 2
        and hidden_states.shape[-1] <= 8192
        and hidden_states.shape[-1] % 2 == 1
    )


def rocm_rms_norm(hidden_states, weight, eps):
    if _requires_opus_rmsnorm(hidden_states):
        return rmsnorm2d_fwd_opus(hidden_states, weight, eps)
    return rms_norm(hidden_states, weight, eps)


def rocm_rms_res_norm(hidden_states, residual, weight, eps):
    output = torch.empty_like(hidden_states)
    residual_out = torch.empty_like(hidden_states)
    if _requires_opus_rmsnorm(hidden_states):
        rmsnorm2d_fwd_with_add_opus(
            output,
            hidden_states,
            residual,
            residual_out,
            weight,
            eps,
        )
    else:
        fused_add_rmsnorm(
            output,
            hidden_states,
            residual,
            residual_out,
            weight,
            eps,
            0,
        )
    return output, residual_out
