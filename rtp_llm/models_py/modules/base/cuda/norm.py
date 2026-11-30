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


class RMSNorm(BaseNorm):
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
    def __init__(
        self, weight: torch.Tensor, eps: float = 1e-6, hadamard_16: bool = False
    ):
        super().__init__(weight, eps)
        self.hadamard_16 = bool(hadamard_16)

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

    def forward_quantized_nvfp4(
        self,
        hidden_states: torch.Tensor,
        input_global_scale: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        return_bf16: bool = False,
        hadamard_16: Optional[bool] = None,
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """Fuse residual add, RMSNorm, and NVFP4 quantization; update residual in-place."""
        from rtp_llm.models_py.kernels.cuda.fp4_kernel import (
            is_fused_nvfp4_quant_available,
            rms_res_norm_scaled_fp4_quant_wrapper,
        )

        if (
            is_fused_nvfp4_quant_available is None
            or not is_fused_nvfp4_quant_available()
        ):
            return None

        weight = self.weight.data
        if (
            not hidden_states.is_cuda
            or hidden_states.ndim != 2
            or hidden_states.dtype not in (torch.bfloat16, torch.float16)
            or hidden_states.shape[0] <= 0
            or hidden_states.stride(1) != 1
            or hidden_states.stride(0) % 8 != 0
            or hidden_states.data_ptr() % 16 != 0
        ):
            return None

        hidden_k = hidden_states.shape[1]
        if (
            hidden_k <= 0
            or hidden_k > 32768
            or hidden_k % 16 != 0
            or not weight.is_cuda
            or weight.device != hidden_states.device
            or weight.dtype != hidden_states.dtype
            or weight.shape != (hidden_k,)
            or weight.stride(0) != 1
            or weight.data_ptr() % 16 != 0
        ):
            return None

        if residual is not None and (
            not residual.is_cuda
            or residual.device != hidden_states.device
            or residual.dtype != hidden_states.dtype
            or residual.shape != hidden_states.shape
            or residual.stride(1) != 1
            or residual.stride(0) % 8 != 0
            or residual.data_ptr() % 16 != 0
        ):
            return None

        if (
            not input_global_scale.is_cuda
            or input_global_scale.device != hidden_states.device
            or input_global_scale.dtype != torch.float32
            or input_global_scale.numel() != 1
            or not input_global_scale.is_contiguous()
        ):
            return None

        use_hadamard_16 = (
            self.hadamard_16 if hadamard_16 is None else bool(hadamard_16)
        )
        y_fp4, scales, y_bf16, r_out = rms_res_norm_scaled_fp4_quant_wrapper(
            hidden_states,
            residual,
            weight,
            input_global_scale,
            eps=self.variance_epsilon,
            return_bf16=return_bf16,
            hadamard_16=use_hadamard_16,
        )
        if return_bf16:
            assert y_bf16 is not None
            return y_fp4, scales, y_bf16, r_out
        return y_fp4, scales, r_out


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


from rtp_llm.models_py.triton_kernels.common.qk_rmsnorm import (
    can_use_fused_qk_rmsnorm,
    fused_split_qk_rmsnorm,
)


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
