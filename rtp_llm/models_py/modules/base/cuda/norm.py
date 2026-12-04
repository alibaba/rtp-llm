from typing import Optional, Tuple

import torch
from torch import nn

# LayerNorm re-exports the shared implementation for the platform dispatch in
# base/__init__.py; the noqa covers its otherwise-unused appearance here.
from rtp_llm.models_py.modules.base.common.norm import (  # noqa: F401
    BaseAddBiasResLayerNorm,
    BaseNorm,
    BaseResNorm,
    LayerNorm,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops

try:
    from rtp_llm.ops.compute_ops import (
        rms_res_norm_fp8_quant as _rms_res_norm_fp8_quant_cuda,
    )
except ImportError:
    _rms_res_norm_fp8_quant_cuda = None


class RMSNorm(BaseNorm):
    is_rms_norm: bool = True

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, eps)

    def forward(
        self, hidden_states: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Lazy import: this module is also imported where flashinfer is
        # absent (e.g. ppu/rocm), so importing it must not require flashinfer.
        import flashinfer

        return flashinfer.norm.rmsnorm(
            hidden_states,
            self.weight.data,
            eps=self.variance_epsilon,
            out=output,
        )


class RMSResNorm(BaseResNorm):
    supports_quantized_ue8m0: bool = True
    supports_quantized_fp32: bool = True

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        import flashinfer

        if residual is None:
            output = torch.empty_like(hidden_states)
            flashinfer.norm.rmsnorm(
                hidden_states,
                self.weight.data,
                eps=self.variance_epsilon,
                out=output,
            )
            return output, hidden_states.clone()

        flashinfer.norm.fused_add_rmsnorm(
            hidden_states,
            residual,
            self.weight.data,
            eps=self.variance_epsilon,
        )
        return hidden_states, residual

    def forward_quantized_ue8m0(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        return_bf16: bool = False,
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """Fuse residual add, RMSNorm, and UE8M0 group quantization; update residual in-place."""
        from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
            rms_res_norm_ue8m0_quant,
        )

        return rms_res_norm_ue8m0_quant(
            hidden_states,
            residual,
            self.weight.data,
            self.variance_epsilon,
            return_bf16=return_bf16,
        )

    def forward_quantized_fp32(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        return_bf16: bool = False,
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """Fuse residual add, RMSNorm, and SM90 FP32-scale FP8 group quantization."""
        weight = self.weight.data
        def _ok_bf16(t: torch.Tensor) -> bool:
            return t.is_cuda and t.device == hidden_states.device and t.dtype == torch.bfloat16
        if (
            not hidden_states.is_cuda or hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16
            or hidden_states.shape[0] <= 0 or hidden_states.shape[1] % 128 != 0
            or not _ok_bf16(weight) or weight.shape != (hidden_states.shape[1],)
            or (residual is not None and (not _ok_bf16(residual) or residual.shape != hidden_states.shape))
        ):
            return None

        def _aligned(t: torch.Tensor) -> bool:
            return t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0 and not t.requires_grad

        if (
            _rms_res_norm_fp8_quant_cuda is not None and hidden_states.shape[1] <= 8192
            and _aligned(hidden_states) and weight.stride(0) == 1 and weight.data_ptr() % 16 == 0
            and not weight.requires_grad and (residual is None or _aligned(residual))
        ):
            y_fp8, scales, y_bf16, r_out = _rms_res_norm_fp8_quant_cuda(
                hidden_states, residual, weight, self.variance_epsilon, return_bf16, False
            )
            final_res = residual if residual is not None else r_out
            return (y_fp8, scales, y_bf16, final_res) if return_bf16 else (y_fp8, scales, final_res)

        if residual is None:
            return None

        from rtp_llm.models_py.triton_kernels.common.fused_add_rmsnorm_fp8_quant import (
            fused_add_rmsnorm_fp8_quant,
            fused_add_rmsnorm_fp8_quant_with_bf16_output,
        )

        if return_bf16:
            bf16_out, fp8_out, scale = fused_add_rmsnorm_fp8_quant_with_bf16_output(
                hidden_states, residual, weight, self.variance_epsilon, group_size=128, scale_ue8m0=False
            )
            return fp8_out, scale, bf16_out, residual
        fp8_out, scale = fused_add_rmsnorm_fp8_quant(
            hidden_states, residual, weight, self.variance_epsilon, group_size=128, scale_ue8m0=False
        )
        return fp8_out, scale, residual


class QKRMSNorm(nn.Module):
    enable_pdl: bool = False
    supports_split_qkv: bool = False

    def __init__(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        head_num: int,
        kv_head_num: int,
        size_per_head: int = 128,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.q_norm = RMSNorm(q_weight, eps)
        self.k_norm = RMSNorm(k_weight, eps)
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = self.kv_head_num * self.size_per_head
        self.variance_epsilon = eps

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_by_head = q.reshape(-1, self.size_per_head)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.reshape(-1, self.size_per_head)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        return q, k

    def forward(self, hidden_states):
        q, k, v = hidden_states.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self._apply_qk_norm(q, k)
        output = torch.cat([q, k, v], dim=-1)
        return output


from rtp_llm.models_py.triton_kernels.common.qk_rmsnorm import (
    can_use_fused_qk_rmsnorm,
    fused_split_qk_rmsnorm,
)


class FusedQKRMSNorm(nn.Module):
    enable_pdl: bool = False
    supports_split_qkv: bool = True

    def __init__(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        head_num: int,
        kv_head_num: int,
        size_per_head: int = 128,
        eps: float = 1e-6,
        enable_pdl: bool = False,
    ):
        super().__init__()
        self.q_weight = q_weight
        self.k_weight = k_weight
        self.eps = eps
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = self.kv_head_num * self.size_per_head
        self.enable_pdl = enable_pdl

    def forward(self, hidden_states: torch.Tensor):
        import flashinfer

        assert hidden_states.dim() == 2
        m, n = hidden_states.shape
        if m == 0:
            return hidden_states
        qkv = hidden_states.reshape(
            m, (self.head_num + self.kv_head_num * 2), self.size_per_head
        )
        q = qkv[:, : self.head_num, :]
        k = qkv[:, self.head_num : self.head_num + self.kv_head_num, :]
        flashinfer.norm.rmsnorm(
            q, self.q_weight, eps=self.eps, out=q, enable_pdl=self.enable_pdl
        )
        flashinfer.norm.rmsnorm(
            k, self.k_weight, eps=self.eps, out=k, enable_pdl=self.enable_pdl
        )
        return qkv.reshape(m, n)

    def forward_split_qkv(
        self, qkv_gate: torch.Tensor, qkv_size: int
    ) -> torch.Tensor:
        """Split QKV from fused qkv_gate and apply Q/K RMSNorm in a single pass."""
        expected_qkv_size = self.q_size + 2 * self.kv_size
        if (
            not self.enable_pdl
            and qkv_size == expected_qkv_size
            and can_use_fused_qk_rmsnorm(
                qkv_gate,
                self.q_weight,
                self.k_weight,
                self.size_per_head,
                allow_strided_rows=True,
            )
        ):
            return fused_split_qk_rmsnorm(
                qkv_gate,
                self.q_weight,
                self.k_weight,
                self.head_num,
                self.kv_head_num,
                self.size_per_head,
                self.eps,
            )
        return self.forward(qkv_gate[:, :qkv_size].contiguous())


class AddBiasResLayerNorm(BaseAddBiasResLayerNorm):
    def __init__(self, weight: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, beta, eps)

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor
    ):
        rtp_llm_ops.fused_add_layernorm(
            hidden_states,
            residual,
            bias,
            self.weight.data,
            self.beta,
            self.variance_epsilon,
        )
        return hidden_states
