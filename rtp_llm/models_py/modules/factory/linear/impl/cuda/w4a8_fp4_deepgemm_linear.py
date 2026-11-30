"""W4A8 MXFP4 DeepGEMM Linear layer for NVIDIA Blackwell (SM100/SM103).

Uses DeepGEMM `fp8_fp4_gemm_nt` with:
  - Dynamic online 1x128 UE8M0 FP8 activations (`sgl_per_token_group_quant_fp8`)
  - Offline 1x32 UE8M0 E2M1 packed FP4 weights (`prepare_fp4_weight_scale_for_deepgemm`)
"""

import logging
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_fp4_gemm_nt,
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.kernels.cuda.quant_layouts import (
    FP4_BLOCK,
    FP8_BLOCK,
    prepare_fp4_weight_scale_for_deepgemm,
)
from rtp_llm.models_py.modules.factory.linear import LinearBase
from rtp_llm.ops import HWKernelConfig

try:
    from rtp_llm.ops.compute_ops import (
        fused_silu_mul_per_token_group_quant_fp8_ue8m0 as _fused_silu_mul_quant_op,
    )
except ImportError:
    _fused_silu_mul_quant_op = None

logger = logging.getLogger(__name__)


class CudaW4A8Fp4DeepGEMMLinear(LinearBase):
    """W4A8 MXFP4 Linear using DeepGEMM `fp8_fp4_gemm_nt` on SM100+."""

    supports_fused_silu_quant = True

    @classmethod
    def can_handle(
        cls,
        quant_config: object,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor],
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        weight_scale_2: Optional[torch.Tensor] = None,
        input_scale: Optional[torch.Tensor] = None,
    ) -> bool:
        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            return False
        if quant_config is None:
            return False
        get_method = getattr(quant_config, "get_method", None)
        if get_method is None or get_method() != "W4A8_MXFP4":
            return False
        if weight.dim() != 2 or weight.dtype not in (torch.uint8, torch.int8):
            return False
        if weight_scales is None or weight_scales.dim() != 2:
            return False
        return weight_scales.dtype in (
            torch.float8_e8m0fnu,
            torch.int32,
            torch.uint8,
        )

    @torch.inference_mode()
    def __init__(
        self,
        weight: torch.Tensor,
        weight_scales: Optional[torch.Tensor] = None,
        input_scales: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        quant_config: object = None,
        weight_scale_2: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            weight, weight_scales, input_scales, bias, quant_config, weight_scale_2
        )
        if not has_deep_gemm():
            raise RuntimeError(
                "CudaW4A8Fp4DeepGEMMLinear requires DeepGEMM to be installed"
            )
        if not is_deep_gemm_e8m0_used():
            raise RuntimeError(
                "CudaW4A8Fp4DeepGEMMLinear requires DeepGEMM UE8M0 support (SM100+)"
            )
        if weight.dim() != 2 or weight.dtype not in (torch.uint8, torch.int8):
            raise ValueError(
                f"Expected 2D int8/uint8 packed FP4 weight, got shape={tuple(weight.shape)} dtype={weight.dtype}"
            )
        if weight_scales is None or weight_scales.dim() != 2:
            raise ValueError("weight_scales is required as a 2D tensor for W4A8_MXFP4")

        self.N = weight.shape[0]
        self.K = weight.shape[1] * 2
        if self.K % FP8_BLOCK != 0:
            raise ValueError(
                f"K={self.K} must be divisible by DeepGEMM FP8 block size {FP8_BLOCK}"
            )

        if bias is not None and (bias.dim() != 1 or bias.shape[0] != self.N):
            raise ValueError(
                f"bias must have shape ({self.N},), got {tuple(bias.shape)}"
            )

        # DeepGEMM fp8_fp4_gemm_nt expects packed E2M1 weights viewed as int8 [N, K // 2].
        self.weight = weight.contiguous().view(torch.int8)

        scales = weight_scales
        if scales.device != self.weight.device:
            scales = scales.to(self.weight.device)
        if scales.dtype == torch.uint8:
            scales = scales.view(torch.float8_e8m0fnu)

        if scales.dtype == torch.float8_e8m0fnu:
            expected_scale_k = self.K // FP4_BLOCK
            if scales.shape != (self.N, expected_scale_k):
                raise ValueError(
                    f"Expected UE8M0 weight_scales shape ({self.N}, {expected_scale_k}), "
                    f"got {tuple(scales.shape)}"
                )
            self.scale_gemm = prepare_fp4_weight_scale_for_deepgemm(
                scales.contiguous(), self.N, self.K
            )
        elif scales.dtype == torch.int32:
            # Accept either unpacked [N, K // 128] int32 scales or pre-packed TMA-aligned scales.
            if scales.shape == (self.N, self.K // FP8_BLOCK) and scales.is_contiguous():
                self.scale_gemm = prepare_fp4_weight_scale_for_deepgemm(
                    scales, self.N, self.K
                )
            else:
                self.scale_gemm = scales
        else:
            raise ValueError(
                f"Unsupported weight_scales dtype {weight_scales.dtype}; expected float8_e8m0fnu or int32"
            )

        self.weight_scales = scales
        self.bias = bias
        self.scale_ue8m0 = True

    @classmethod
    @torch.inference_mode()
    def from_prepacked(
        cls,
        weight: torch.Tensor,
        scale_gemm: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> "CudaW4A8Fp4DeepGEMMLinear":
        """Bind already-packed E2M1 weights and TMA-aligned UE8M0 scales."""
        if not has_deep_gemm():
            raise RuntimeError(
                "CudaW4A8Fp4DeepGEMMLinear requires DeepGEMM to be installed"
            )
        if not is_deep_gemm_e8m0_used():
            raise RuntimeError(
                "CudaW4A8Fp4DeepGEMMLinear requires DeepGEMM UE8M0 support (SM100+)"
            )
        if weight.dim() != 2 or weight.dtype not in (torch.uint8, torch.int8):
            raise ValueError(
                f"Expected 2D int8/uint8 packed FP4 weight, got shape={tuple(weight.shape)} dtype={weight.dtype}"
            )
        if scale_gemm.dim() != 2 or scale_gemm.dtype != torch.int32:
            raise ValueError(
                f"Expected 2D int32 TMA-aligned weight scales, got shape={tuple(scale_gemm.shape)} dtype={scale_gemm.dtype}"
            )
        n = weight.shape[0]
        k = weight.shape[1] * 2
        if k % FP8_BLOCK != 0:
            raise ValueError(
                f"K={k} must be divisible by DeepGEMM FP8 block size {FP8_BLOCK}"
            )
        if bias is not None and (bias.dim() != 1 or bias.shape[0] != n):
            raise ValueError(
                f"bias must have shape ({n},), got {tuple(bias.shape)}"
            )

        instance = cls.__new__(cls)
        LinearBase.__init__(instance, weight, scale_gemm, None, bias, None, None)
        instance.N = n
        instance.K = k
        instance.weight = weight.contiguous().view(torch.int8)
        instance.scale_gemm = (
            scale_gemm.to(instance.weight.device)
            if scale_gemm.device != instance.weight.device
            else scale_gemm
        )
        instance.weight_scales = instance.scale_gemm
        instance.bias = bias
        instance.scale_ue8m0 = True
        return instance

    def _prepare_output(
        self,
        m: int,
        device: torch.device,
        out: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if out is None:
            return torch.empty((m, self.N), dtype=torch.bfloat16, device=device)
        if out.shape != (m, self.N):
            raise ValueError(
                f"Expected out shape ({m}, {self.N}), got {tuple(out.shape)}"
            )
        if out.dtype != torch.bfloat16:
            raise ValueError(
                f"CudaW4A8Fp4DeepGEMMLinear requires bfloat16 output buffer, got {out.dtype}"
            )
        if not out.is_contiguous():
            raise ValueError("out buffer must be contiguous")
        return out

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return bool(m > 0 and k == self.K and self.K % FP8_BLOCK == 0)

    def quantize_input(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not input.is_contiguous():
            input = input.contiguous()
        return sgl_per_token_group_quant_fp8(
            input,
            group_size=FP8_BLOCK,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )

    def forward_quantized(
        self,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_shape = input_fp8.shape
        if input_shape[-1] != self.K:
            raise ValueError(
                f"CudaW4A8Fp4DeepGEMMLinear expects last dim {self.K}, got {input_shape[-1]}"
            )
        input_fp8_2d = (
            input_fp8.reshape(-1, self.K) if input_fp8.dim() != 2 else input_fp8
        )
        m = input_fp8_2d.shape[0]
        if m == 0:
            empty_out = torch.empty(
                (*input_shape[:-1], self.N),
                dtype=torch.bfloat16,
                device=input_fp8.device,
            )
            if out is not None:
                if out.shape != empty_out.shape:
                    raise ValueError(
                        f"Expected out shape {tuple(empty_out.shape)}, got {tuple(out.shape)}"
                    )
                return out
            return empty_out

        out_2d = (
            out.reshape(m, self.N)
            if (out is not None and len(input_shape) > 2)
            else out
        )
        output_2d = self._prepare_output(m, input_fp8.device, out_2d)
        fp8_fp4_gemm_nt(
            a=(input_fp8_2d, input_scales),
            b=(self.weight, self.scale_gemm),
            output=output_2d,
            recipe_a=(1, FP8_BLOCK),
            recipe_b=(1, FP4_BLOCK),
        )
        if self.bias is not None:
            output_2d.add_(self.bias.to(output_2d.dtype))
        if len(input_shape) > 2:
            return output_2d.reshape(*input_shape[:-1], self.N)
        return output_2d

    def forward_silu_and_mul_quantized(self, gate_up: torch.Tensor) -> torch.Tensor:
        if (
            gate_up.dtype != torch.bfloat16
            or gate_up.dim() != 2
            or gate_up.shape[-1] != 2 * self.K
            or not gate_up.is_contiguous()
            or self.K % FP8_BLOCK != 0
        ):
            gate, up = gate_up.split(self.K, dim=-1)
            return self.forward(F.silu(gate) * up)

        m = gate_up.shape[0]
        if m == 0:
            return torch.empty((0, self.N), dtype=torch.bfloat16, device=gate_up.device)

        if _fused_silu_mul_quant_op is not None:
            x_fp8, x_scales = _fused_silu_mul_quant_op(gate_up, 1e-4)
        else:
            x_fp8, x_scales = sgl_per_token_group_quant_fp8(
                gate_up,
                group_size=FP8_BLOCK,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=True,
                preserve_silu_mul_rounding=True,
            )
        return self.forward_quantized(x_fp8, x_scales)

    def forward(
        self, input: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if input.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"CudaW4A8Fp4DeepGEMMLinear accepts bfloat16 and float16 input, got {input.dtype}"
            )
        input_shape = input.shape
        if input_shape[-1] != self.K:
            raise ValueError(
                f"CudaW4A8Fp4DeepGEMMLinear expects last dim {self.K}, got {input_shape[-1]}"
            )
        input_2d = input.reshape(-1, self.K) if input.dim() != 2 else input
        m = input_2d.shape[0]
        if m == 0:
            empty_out = torch.empty(
                (*input_shape[:-1], self.N),
                dtype=torch.bfloat16,
                device=input.device,
            )
            if out is not None:
                if out.shape != empty_out.shape:
                    raise ValueError(
                        f"Expected out shape {tuple(empty_out.shape)}, got {tuple(out.shape)}"
                    )
                return out
            return empty_out

        input_fp8, input_scales = self.quantize_input(input_2d)
        out_2d = (
            out.reshape(m, self.N)
            if (out is not None and len(input_shape) > 2)
            else out
        )
        output_2d = self.forward_quantized(input_fp8, input_scales, out=out_2d)
        if len(input_shape) > 2:
            return output_2d.reshape(*input_shape[:-1], self.N)
        return output_2d


@torch.inference_mode()
def maybe_quantize_draft_lm_head_w4a8_mxfp4(
    weight: torch.Tensor,
    chunk_rows: int = 8192,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize a BF16 draft LM-head weight [N, K] into W4A8 MXFP4 (int8 + int32 TMA scales).

    Returns ``None`` if DeepGEMM SM100 UE8M0 is unavailable or alignment/dtype
    preconditions are not met, allowing callers to fall back to rowwise FP8.
    """
    if (
        not has_deep_gemm()
        or not is_deep_gemm_e8m0_used()
        or not weight.is_cuda
        or weight.dim() != 2
        or weight.dtype != torch.bfloat16
    ):
        return None
    n, k = weight.shape
    if n <= 0 or k <= 0 or n % 16 != 0 or k % (FP8_BLOCK * 4) != 0:
        return None

    device = weight.device
    scale_k = k // FP4_BLOCK
    pos_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=device,
    )
    midpoints = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    packed = torch.empty((n, k // 2), dtype=torch.int8, device=device)
    scale_u8 = torch.empty((n, scale_k), dtype=torch.uint8, device=device)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        rows = end - start
        w_grp = weight[start:end].float().view(rows, scale_k, FP4_BLOCK)
        amax = w_grp.abs().amax(dim=-1)
        ratio = (amax / 6.0).clamp_min(2.0**-126)
        bits = ratio.view(torch.int32)
        base_exp = (
            ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        ).clamp(1, 254)

        best_mse = torch.full_like(amax, float("inf"))
        best_exp = base_exp.clone()
        best_nibbles = torch.zeros_like(w_grp, dtype=torch.uint8)

        for delta in (-1, 0, 1):
            cand_exp = (base_exp + delta).clamp(1, 254)
            cand_scale = ((cand_exp << 23).view(torch.float32)).unsqueeze(-1)
            scaled = w_grp / cand_scale
            sign = (scaled < 0).to(torch.uint8)
            abs_val = scaled.abs()
            mag_code = torch.zeros_like(abs_val, dtype=torch.int64)
            for thresh in midpoints:
                mag_code += (abs_val > thresh).to(torch.int64)
            q_abs = pos_vals[mag_code]
            recon = torch.where(sign.bool(), -q_abs, q_abs) * cand_scale
            mse = (w_grp - recon).square().mean(dim=-1)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_exp = torch.where(better, cand_exp, best_exp)
            nibbles = (sign << 3) | mag_code.to(torch.uint8)
            best_nibbles = torch.where(better.unsqueeze(-1), nibbles, best_nibbles)

        zero_mask = amax == 0
        if zero_mask.any():
            best_exp = torch.where(zero_mask, torch.ones_like(best_exp), best_exp)
            best_nibbles = torch.where(
                zero_mask.unsqueeze(-1), torch.zeros_like(best_nibbles), best_nibbles
            )

        flat = best_nibbles.view(rows, k)
        packed[start:end].copy_(
            ((flat[:, 1::2] << 4) | flat[:, 0::2]).to(torch.int8)
        )
        scale_u8[start:end].copy_(best_exp.to(torch.uint8))

    scale_gemm = prepare_fp4_weight_scale_for_deepgemm(
        scale_u8.view(torch.float8_e8m0fnu), n, k
    )
    return packed, scale_gemm
