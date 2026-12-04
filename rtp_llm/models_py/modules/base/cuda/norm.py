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


class RMSNorm(BaseNorm):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6, *, implementation=None):
        super().__init__(weight, eps)
        self._implementation = implementation

    def forward(
        self, hidden_states: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Lazy import: this module is also imported where flashinfer is
        # absent (e.g. ppu/rocm), so importing it must not require flashinfer.
        if self._implementation is None:
            import flashinfer

            implementation = flashinfer.norm.rmsnorm
        else:
            implementation = self._implementation
        return implementation(
            hidden_states,
            self.weight.data,
            eps=self.variance_epsilon,
            out=output,
        )


class RMSResNorm(BaseResNorm):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, eps)

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        import flashinfer

        flashinfer.norm.fused_add_rmsnorm(
            hidden_states,
            residual,
            self.weight.data,
            eps=self.variance_epsilon,
        )
        return hidden_states, residual


class QKRMSNorm(nn.Module):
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


class FusedQKRMSNorm(nn.Module):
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


class AddBiasResLayerNorm(BaseAddBiasResLayerNorm):
    def __init__(self, weight: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, beta, eps)

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor
    ):
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        rtp_llm_ops.fused_add_layernorm(
            hidden_states,
            residual,
            bias,
            self.weight.data,
            self.beta,
            self.variance_epsilon,
        )
        return hidden_states

    def forward_quantized(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            create_per_token_group_quant_fp8_output_scale,
        )
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        output = torch.empty_like(hidden_states, dtype=torch.float8_e4m3fn)
        scales = create_per_token_group_quant_fp8_output_scale(
            x_shape=hidden_states.shape,
            device=hidden_states.device,
            group_size=128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        rtp_llm_ops.fused_add_layernorm_quant_fp8(
            hidden_states,
            residual,
            bias,
            self.weight.data,
            self.beta,
            output,
            scales,
            self.variance_epsilon,
        )
        return hidden_states, output, scales
