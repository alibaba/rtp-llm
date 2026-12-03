"""Python-side LM-head runtime quantization and prepacked linear wrapper helpers."""

import logging
from typing import Any, Optional, Tuple

import torch


def maybe_quantize_lm_head(
    kernel: torch.Tensor,
    prefer_w4a8_mxfp4: bool = False,
    allow_fp8: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, str]]:
    """Quantize a BF16 LM-head weight `[vocab, hidden]` for runtime inference."""
    if kernel is None or not kernel.is_cuda or kernel.dim() != 2 or kernel.dtype != torch.bfloat16:
        return None
    rows, cols = int(kernel.size(0)), int(kernel.size(1))
    if rows <= 0 or cols <= 0:
        return None

    with torch.no_grad():
        if prefer_w4a8_mxfp4 and rows % 16 == 0 and cols % 512 == 0:
            try:
                from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import (
                    maybe_quantize_draft_lm_head_w4a8_mxfp4,
                )

                res = maybe_quantize_draft_lm_head_w4a8_mxfp4(kernel)
                if res is not None:
                    return res[0], res[1], "W4A8_MXFP4"
            except Exception as exc:
                logging.warning("[speculative decoding] W4A8_MXFP4 draft lm_head quantization skipped: %s", exc)

        if allow_fp8 and rows % 128 == 0 and cols % 128 == 0:
            try:
                from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used

                if not prefer_w4a8_mxfp4 and has_deep_gemm() and is_deep_gemm_e8m0_used():
                    from rtp_llm.models_py.kernels.cuda.fp8_kernel import quant_weight_ue8m0_packed

                    w_fp8, w_scales = quant_weight_ue8m0_packed(kernel)
                    if (
                        w_fp8 is not None and w_scales is not None
                        and w_fp8.dtype == torch.float8_e4m3fn and w_scales.dtype == torch.int32
                        and w_scales.dim() == 2 and tuple(w_scales.shape) == (rows, (cols + 511) // 512)
                    ):
                        return w_fp8, w_scales, "128x128 UE8M0 DeepGEMM FP8"
            except Exception as exc:
                logging.warning("[target model] 128x128 UE8M0 FP8 lm_head quantization skipped (%s), falling back", exc)

            try:
                if torch.cuda.get_device_capability(kernel.device) == (9, 0):
                    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used

                    if has_deep_gemm() and not is_deep_gemm_e8m0_used():
                        chunk_rows, scale_cols = 8192, cols // 128
                        w_fp8 = torch.empty((rows, cols), device=kernel.device, dtype=torch.float8_e4m3fn)
                        w_scales = torch.empty((rows // 128, scale_cols), device=kernel.device, dtype=torch.float32)
                        for start in range(0, rows, chunk_rows):
                            length = min(chunk_rows, rows - start)
                            blk_rows = length // 128
                            c32 = kernel.narrow(0, start, length).to(torch.float32).reshape(blk_rows, 128, scale_cols, 128)
                            bs = c32.abs().amax(dim=3, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
                            w_fp8.narrow(0, start, length).copy_((c32 / bs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(length, cols))
                            w_scales.narrow(0, start // 128, blk_rows).copy_(bs.squeeze(3).squeeze(1))
                        return w_fp8, w_scales, "128x128 FP32-scale FP8"
            except Exception as exc:
                logging.warning("[lm_head] SM90 128x128 FP32-scale FP8 quantization skipped (%s), falling back to rowwise FP8", exc)

        if allow_fp8 and rows % 16 == 0 and cols % 16 == 0:
            chunk_rows = 8192
            w_fp8 = torch.empty((rows, cols), device=kernel.device, dtype=torch.float8_e4m3fn)
            w_scales = torch.empty((1, rows), device=kernel.device, dtype=torch.float32)
            for start in range(0, rows, chunk_rows):
                length = min(chunk_rows, rows - start)
                c32 = kernel.narrow(0, start, length).to(torch.float32)
                rs = c32.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
                w_fp8.narrow(0, start, length).copy_((c32 / rs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                w_scales.narrow(1, start, length).copy_(rs.t())
            return w_fp8, w_scales, "rowwise FP8"
    return None


def build_prepacked_lm_head_linear(
    kernel: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> Optional[Tuple[str, Any]]:
    """Construct the Python GEMM module for a prepacked LM-head tensor pair."""
    if kernel is None or scales is None or not kernel.is_cuda or not scales.is_cuda or kernel.dim() != 2 or scales.dim() != 2:
        return None
    rows, cols = int(kernel.size(0)), int(kernel.size(1))
    if rows <= 0 or cols <= 0:
        return None

    if kernel.dtype == torch.int8 and scales.dtype == torch.int32:
        k = cols * 2
        exp_cols = (k + 127) // 128
        if not kernel.is_contiguous():
            raise RuntimeError("W4A8_MXFP4 LM head requires a contiguous int8 [N, K/2] weight matrix")
        if scales.device != kernel.device:
            raise RuntimeError("W4A8_MXFP4 LM head requires 2D int32 scales on the weight device")
        if rows % 16 != 0 or k % 128 != 0 or tuple(scales.shape) != (rows, exp_cols):
            raise RuntimeError(f"W4A8_MXFP4 LM head requires N%16==0, K%128==0, scales=({rows}, {exp_cols}), got N={rows}, K={k}, scales={tuple(scales.shape)}")
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used

        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            raise RuntimeError("W4A8_MXFP4 LM head requires DeepGEMM UE8M0 support (SM100+)")
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import CudaW4A8Fp4DeepGEMMLinear

        return "w4a8", CudaW4A8Fp4DeepGEMMLinear.from_prepacked(kernel, scales, bias)

    if kernel.dtype == torch.float8_e4m3fn:
        if scales.dtype == torch.int32:
            if rows % 128 != 0 or cols % 128 != 0 or tuple(scales.shape) != (rows, (cols + 511) // 512):
                raise RuntimeError("FP8 LM head requires N and K divisible by 128 with [N, ceil(K/512)] int32 scales on the weight device")
            if scales.device != kernel.device:
                raise RuntimeError("FP8 LM head requires weight and int32 scales on the same CUDA device")
            from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used

            if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
                raise RuntimeError("FP8 LM head requires SM100+/SM120 DeepGEMM UE8M0 support for int32 blockwise scales")
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import CudaFp8DeepGEMMLinear

            return "fp8_deepgemm", CudaFp8DeepGEMMLinear(kernel, scales, None, bias)

        if scales.dtype == torch.float32 and rows % 128 == 0 and cols % 128 == 0 and tuple(scales.shape) == (rows // 128, cols // 128):
            if scales.device != kernel.device:
                raise RuntimeError("FP8 LM head requires 128x128 blockwise weight and scales on the same CUDA device")
            if not bool(torch.logical_and(torch.isfinite(scales), scales.gt(0)).all().item()):
                raise RuntimeError("FP8 LM head requires positive finite FP32 weight scales on the weight device")
            from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used
            from rtp_llm.models_py.utils.arch import is_sm90

            if has_deep_gemm() and is_deep_gemm_e8m0_used():
                from rtp_llm.models_py.kernels.cuda.fp8_kernel import requant_weight_ue8m0
                from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import CudaFp8DeepGEMMLinear

                w_ue8m0, s_ue8m0 = requant_weight_ue8m0(kernel.contiguous(), scales.contiguous())
                return "fp8_deepgemm", CudaFp8DeepGEMMLinear(w_ue8m0, s_ue8m0, None, bias)

            if is_sm90() and has_deep_gemm() and not is_deep_gemm_e8m0_used():
                from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
                from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import CudaFp8GEMMLinear

                return "fp8_deepgemm", CudaFp8GEMMLinear(
                    kernel.contiguous().reshape(cols, rows),
                    scales.contiguous().reshape(cols // 128, rows // 128),
                    None, bias, Fp8BlockWiseQuantConfig(),
                )
    return None
