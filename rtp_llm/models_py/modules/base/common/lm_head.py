"""Python LM-head GEMM module supporting all 5 quantized formats and native dtypes."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from rtp_llm.device.device_type import is_cuda

try:
    from rtp_llm.ops.compute_ops import cublas_gemm_bf16_bf16_fp32, per_tensor_quant_fp8, per_token_quant_fp8
except ImportError:
    cublas_gemm_bf16_bf16_fp32 = per_tensor_quant_fp8 = per_token_quant_fp8 = None


def _create_prepacked_lm_head_linear(kernel: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor] = None):
    from rtp_llm.models_py.modules.factory.linear.lm_head_quant import build_prepacked_lm_head_linear
    return build_prepacked_lm_head_linear(kernel, scales, bias)


class LmHeadModule(nn.Module):
    """Executes local LM-head projection for W4A8_MXFP4, FP8 (UE8M0/block/rowwise/per-tensor), BF16, and float dtypes."""

    def __init__(self, kernel: torch.Tensor, scales: Optional[torch.Tensor] = None, bias: Optional[torch.Tensor] = None, *, emit_bf16: bool = False) -> None:
        super().__init__()
        if kernel is None or kernel.dim() != 2 or kernel.size(0) <= 0 or kernel.size(1) <= 0:
            raise RuntimeError("LM head requires a non-empty 2D weight matrix")
        self.kernel, self.scales, self.bias = kernel, scales, bias
        self.emit_bf16 = bool(emit_bf16)
        self.vocab_rows, self.hidden_cols = int(kernel.size(0)), int(kernel.size(1))
        self._prepacked_linear: Any = None
        self._fp8_quant_scratch: Optional[torch.Tensor] = None
        self._fp8_scale_scratch: Optional[torch.Tensor] = None
        self._mode = self._select_backend()

    def _select_backend(self) -> str:
        kernel, scales, rows, cols = self.kernel, self.scales, self.vocab_rows, self.hidden_cols
        if kernel.dtype == torch.int8:
            if not is_cuda() or not kernel.is_cuda:
                raise RuntimeError("W4A8_MXFP4 LM head requires a CUDA build")
            if not kernel.is_contiguous():
                raise RuntimeError("W4A8_MXFP4 LM head requires a contiguous int8 [N, K/2] weight matrix")
            if scales is None or not scales.is_cuda or scales.device != kernel.device or scales.dim() != 2 or scales.dtype != torch.int32:
                raise RuntimeError("W4A8_MXFP4 LM head requires 2D int32 scales on the weight device")
            k = cols * 2
            exp_sc = (k + 127) // 128
            if rows % 16 != 0 or k % 128 != 0 or int(scales.size(0)) != rows or int(scales.size(1)) != exp_sc:
                raise RuntimeError(f"W4A8_MXFP4 LM head requires N divisible by 16, K divisible by 128, and scales shape ({rows}, {exp_sc}), got N={rows}, K={k}, scales={tuple(scales.shape)}")
            built = _create_prepacked_lm_head_linear(kernel, scales, self.bias)
            if built is None:
                raise RuntimeError("W4A8_MXFP4 LM head requires initialized CudaW4A8Fp4DeepGEMMLinear")
            self._prepacked_linear = built[1]
            return built[0]

        if kernel.dtype == torch.float8_e4m3fn:
            if not is_cuda() or not kernel.is_cuda:
                raise RuntimeError("FP8 LM head requires a CUDA build with FP8 support")
            if scales is None or scales.device != kernel.device:
                raise RuntimeError("FP8 LM head requires weight scales on the weight device")
            if scales.dtype == torch.int32:
                exp_sc = (cols + 511) // 512
                if rows % 128 != 0 or cols % 128 != 0 or scales.dim() != 2 or int(scales.size(0)) != rows or int(scales.size(1)) != exp_sc:
                    raise RuntimeError("FP8 LM head requires N and K divisible by 128 with [N, ceil(K/512)] int32 scales on the weight device")
                built = _create_prepacked_lm_head_linear(kernel, scales, self.bias)
                if built is None:
                    raise RuntimeError("FP8 LM head requires initialized 128x128 UE8M0 FP8 GEMM linear")
                self._prepacked_linear = built[1]
                return built[0]
            if scales.dtype != torch.float32:
                raise RuntimeError("FP8 LM head requires FP32 or int32 UE8M0 weight scales on the weight device")
            is_block = rows % 128 == 0 and cols % 128 == 0 and scales.dim() == 2 and int(scales.size(0)) == rows // 128 and int(scales.size(1)) == cols // 128
            is_pt = scales.dim() <= 1 and scales.numel() == 1
            is_row = scales.dim() == 2 and int(scales.size(0)) == 1 and int(scales.size(1)) == rows
            if not (is_block or is_pt or is_row):
                raise RuntimeError("FP8 LM head requires a scalar, [1, N], [N/128, K/128] FP32, or [N, ceil(K/512)] int32 weight scale on the weight device")
            if not bool(torch.logical_and(torch.isfinite(scales), scales.gt(0)).all().item()):
                raise RuntimeError("FP8 LM head requires positive finite FP32 weight scales on the weight device")
            if is_block:
                built = _create_prepacked_lm_head_linear(kernel, scales, self.bias)
                if built is not None:
                    self._prepacked_linear = built[1]
                    return built[0]
                return "fp8_block_dequant"
            return "fp8_rowwise" if is_row else "fp8_per_tensor"

        if kernel.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            raise RuntimeError("native LM head requires floating-point weights")
        return "bf16" if kernel.dtype == torch.bfloat16 and kernel.is_cuda and is_cuda() else "float_mm"

    def _can_write_out(self, out_logits: Optional[torch.Tensor], row_count: int, out_dtype: torch.dtype, device: torch.device) -> bool:
        return (
            out_logits is not None and out_logits.is_contiguous() and out_logits.dim() == 2
            and out_logits.dtype == out_dtype and int(out_logits.size(0)) == row_count
            and int(out_logits.size(1)) == self.vocab_rows and out_logits.device == device
        )

    def _maybe_write_out_and_bias(self, logits: torch.Tensor, out_logits: Optional[torch.Tensor], can_write_out: bool, *, apply_bias: bool = True) -> torch.Tensor:
        if apply_bias and self.bias is not None:
            logits = logits + self.bias.to(device=logits.device, dtype=logits.dtype)
        if can_write_out and out_logits is not None:
            if logits.data_ptr() != out_logits.data_ptr():
                out_logits.copy_(logits)
            return out_logits
        return logits

    def _get_rowwise_scratch(self, padded_rows: int, cols: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        can_reuse = torch.is_inference_mode_enabled() or (
            (self._fp8_quant_scratch is None or not self._fp8_quant_scratch.is_inference())
            and (self._fp8_scale_scratch is None or not self._fp8_scale_scratch.is_inference())
        )
        if can_reuse:
            if self._fp8_quant_scratch is None or int(self._fp8_quant_scratch.size(0)) < padded_rows or int(self._fp8_quant_scratch.size(1)) != cols or self._fp8_quant_scratch.device != dev:
                self._fp8_quant_scratch = torch.empty((padded_rows, cols), device=dev, dtype=self.kernel.dtype)
            if self._fp8_scale_scratch is None or int(self._fp8_scale_scratch.size(0)) < padded_rows or self._fp8_scale_scratch.device != dev:
                self._fp8_scale_scratch = torch.empty((padded_rows, 1), device=dev, dtype=torch.float32)
            return self._fp8_quant_scratch.narrow(0, 0, padded_rows), self._fp8_scale_scratch.narrow(0, 0, padded_rows)
        return torch.empty((padded_rows, cols), device=dev, dtype=self.kernel.dtype), torch.empty((padded_rows, 1), device=dev, dtype=torch.float32)

    def _gemm_bf16_or_fp32(self, rows: torch.Tensor, weight_bf16: torch.Tensor, use_bf16: bool, out_logits: Optional[torch.Tensor], can_write: bool) -> torch.Tensor:
        if use_bf16:
            if can_write and out_logits is not None and self.bias is None:
                torch.mm(rows, weight_bf16.t(), out=out_logits)
                return out_logits
            return self._maybe_write_out_and_bias(torch.mm(rows, weight_bf16.t()), out_logits, can_write)
        return self._maybe_write_out_and_bias(cublas_gemm_bf16_bf16_fp32(rows.contiguous(), weight_bf16), out_logits, can_write)

    def project_local(self, hidden: torch.Tensor, *, emit_bf16: Optional[bool] = None, out_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        use_bf16 = self.emit_bf16 if emit_bf16 is None else bool(emit_bf16)
        out_dtype = torch.bfloat16 if use_bf16 else torch.float32
        live_rows = int(hidden.size(0))
        can_write = self._can_write_out(out_logits, live_rows, out_dtype, hidden.device)
        if live_rows == 0:
            return out_logits if (can_write and out_logits is not None) else torch.empty((0, self.vocab_rows), device=hidden.device, dtype=out_dtype)

        if self._mode in ("w4a8", "fp8_deepgemm"):
            rows = hidden.to(torch.bfloat16).contiguous()
            logits = self._prepacked_linear(rows, out=out_logits) if (use_bf16 and can_write and out_logits is not None) else self._prepacked_linear(rows)
            return self._maybe_write_out_and_bias(logits if use_bf16 else logits.to(torch.float32), out_logits, can_write, apply_bias=False)

        if self._mode in ("fp8_block_dequant", "fp8_rowwise", "fp8_per_tensor"):
            if self.scales is None or self.scales.device != hidden.device or self.kernel.device != hidden.device:
                raise RuntimeError("FP8 LM head requires its FP32 weight scale on the hidden device")
            rows = hidden.to(torch.bfloat16).contiguous()
            if self._mode == "fp8_block_dequant":
                w_bf16 = (self.kernel.to(torch.float32) * self.scales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)).to(torch.bfloat16)
                return self._gemm_bf16_or_fp32(rows, w_bf16, use_bf16, out_logits, can_write)
            if self.vocab_rows % 16 != 0 or self.hidden_cols % 16 != 0:
                s_exp = self.scales.t() if self._mode == "fp8_rowwise" else self.scales
                logits = torch.mm(rows, (self.kernel.to(torch.float32) * s_exp).to(torch.bfloat16).t())
                return self._maybe_write_out_and_bias(logits if use_bf16 else logits.to(torch.float32), out_logits, can_write)
            padded_rows = ((live_rows + 15) // 16) * 16
            if self._mode == "fp8_rowwise":
                quantized, scale = self._get_rowwise_scratch(padded_rows, self.hidden_cols, self.kernel.device)
                per_token_quant_fp8(rows, quantized.narrow(0, 0, live_rows), scale.narrow(0, 0, live_rows))
                if padded_rows > live_rows:
                    quantized.narrow(0, live_rows, padded_rows - live_rows).zero_()
                    scale.narrow(0, live_rows, padded_rows - live_rows).fill_(1.0)
            else:
                quantized = torch.empty((padded_rows, self.hidden_cols), device=self.kernel.device, dtype=self.kernel.dtype)
                scale = torch.zeros((1,), device=rows.device, dtype=torch.float32)
                per_tensor_quant_fp8(rows, quantized, scale, False)
            logits = torch._scaled_mm(quantized, self.kernel.t(), scale_a=scale, scale_b=self.scales, out_dtype=torch.bfloat16).narrow(0, 0, live_rows)
            return self._maybe_write_out_and_bias(logits if use_bf16 else logits.to(torch.float32), out_logits, can_write)

        if self._mode == "bf16":
            return self._gemm_bf16_or_fp32(hidden.to(torch.bfloat16), self.kernel, use_bf16, out_logits, can_write)
        return self._maybe_write_out_and_bias(torch.mm(hidden.to(self.kernel.dtype), self.kernel.t()).to(out_dtype), out_logits, can_write)
