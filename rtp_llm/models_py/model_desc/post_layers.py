"""Shared Python LM-head projection and TP logits gather helpers.

Used by :meth:`GptModelBase.forward_post_layers` (and isolated C++ wrapper
tests via ``_PostLayersTestMixin``). Kept pure-torch at module import time so
the isolated C++ test extension can load it without importing
``rtp_llm.ops.compute_ops`` twice.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, NamedTuple, Optional

import torch

_ISOLATED_TEST_EXTENSION = (
    "rtp_llm.cpp.models.test.libth_pywrapped_model_cache_store_integration_test"
)
_CUSTOM_OUTPUT_ALLOWED_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
)


class PostLayerOutputs(NamedTuple):
    logits: torch.Tensor
    hidden_states: torch.Tensor
    all_hidden_states: torch.Tensor
    all_logits: Optional[torch.Tensor] = None
    custom_output: Optional[torch.Tensor] = None
    custom_output_error: str = ""


def _get_cuda_ops():
    """Return ``rtp_llm.ops.compute_ops`` when safe to import."""
    if _ISOLATED_TEST_EXTENSION in sys.modules:
        return None
    if "rtp_llm.ops.compute_ops" in sys.modules:
        return sys.modules["rtp_llm.ops.compute_ops"]
    try:
        from rtp_llm.ops import compute_ops as ops
    except (ImportError, RuntimeError):
        return None
    return ops


def _validate_output_vocab_kernel(
    kernel: torch.Tensor,
    tp_size: int,
    output_vocab_size: int,
    output_vocab_padded_size: int,
) -> None:
    if output_vocab_size <= 0:
        return
    if output_vocab_padded_size < output_vocab_size:
        raise RuntimeError(
            f"invalid output vocabulary layout: K={output_vocab_size}, P={output_vocab_padded_size}"
        )
    if output_vocab_padded_size % tp_size != 0:
        raise RuntimeError(
            f"output vocabulary padded size {output_vocab_padded_size} is not divisible by gather world size {tp_size}"
        )
    expected_local_rows = output_vocab_padded_size // tp_size
    actual_rows = kernel.shape[0] if kernel.ndim > 0 else -1
    if kernel.ndim != 2 or actual_rows != expected_local_rows:
        raise RuntimeError(
            f"output vocabulary LM head rows mismatch: expected {expected_local_rows}, got {actual_rows}"
        )


def _project_fp8_lm_head(
    last_hidden: torch.Tensor,
    kernel: torch.Tensor,
    scales: Optional[torch.Tensor],
) -> torch.Tensor:
    if not last_hidden.is_cuda or torch.version.hip is not None:
        raise RuntimeError("FP8 LM head requires a CUDA build with FP8 support")
    if (
        scales is None
        or scales.numel() != 1
        or scales.dtype != torch.float32
        or scales.device != last_hidden.device
        or kernel.device != last_hidden.device
    ):
        raise RuntimeError(
            "FP8 LM head requires its FP32 weight scale on the hidden device"
        )

    rows = last_hidden.to(torch.bfloat16).contiguous()
    if rows.shape[0] == 0:
        return torch.empty((0, kernel.shape[0]), dtype=torch.float32, device=rows.device)

    scales_1d = scales.reshape(1).contiguous()
    if kernel.shape[0] % 16 != 0 or kernel.shape[1] % 16 != 0:
        weight = (kernel.to(torch.float32) * scales_1d).to(torch.bfloat16)
        return torch.mm(rows, weight.t()).to(torch.float32)

    padded_rows = ((rows.shape[0] + 15) // 16) * 16
    ops = _get_cuda_ops()
    if ops is not None:
        quantized = torch.empty(
            (padded_rows, rows.shape[1]),
            dtype=kernel.dtype,
            device=rows.device,
        )
        scale = torch.zeros((1,), dtype=torch.float32, device=rows.device)
        ops.per_tensor_quant_fp8(rows, quantized, scale, False)
    else:
        scale = (rows.float().abs().amax() / 448.0).reshape(1)
        quantized = torch.zeros(
            (padded_rows, rows.shape[1]),
            dtype=kernel.dtype,
            device=rows.device,
        )
        quantized[: rows.shape[0]].copy_(
            (rows.float() * scale.clamp_min(1e-9).reciprocal())
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )

    return torch._scaled_mm(
        quantized,
        kernel.t(),
        scale_a=scale,
        scale_b=scales_1d,
        out_dtype=torch.bfloat16,
    )[: rows.shape[0]].to(torch.float32)


def project_lm_head(
    last_hidden: torch.Tensor,
    kernel: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
    *,
    tp_size: int = 1,
    output_vocab_size: int = 0,
    output_vocab_padded_size: int = 0,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Project selected post-norm ``last_hidden`` rows onto the local LM head shard."""
    _validate_output_vocab_kernel(
        kernel, tp_size, output_vocab_size, output_vocab_padded_size
    )
    if kernel.dtype == torch.float8_e4m3fn:
        result = _project_fp8_lm_head(last_hidden, kernel, scales)
        if output is not None:
            output.copy_(result)
            return output
        return result

    if kernel.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        raise RuntimeError("native LM head requires floating-point weights")

    if (
        kernel.dtype == torch.bfloat16
        and last_hidden.is_cuda
        and torch.version.hip is None
    ):
        ops = _get_cuda_ops()
        gemm_fn = None
        if ops is not None:
            try:
                gemm_fn = ops.cublas_gemm_bf16_bf16_fp32
            except AttributeError:
                gemm_fn = None
        if gemm_fn is not None:
            return gemm_fn(last_hidden.to(torch.bfloat16), kernel, output)
        rows_f32 = last_hidden.to(torch.bfloat16).float()
        vocab_rows = int(kernel.shape[0])
        out = (
            output
            if output is not None
            else torch.empty(
                (int(rows_f32.shape[0]), vocab_rows),
                dtype=torch.float32,
                device=rows_f32.device,
            )
        )
        chunk_rows = 4096
        for start in range(0, vocab_rows, chunk_rows):
            end = min(start + chunk_rows, vocab_rows)
            torch.mm(rows_f32, kernel[start:end].float().t(), out=out[:, start:end])
        return out

    result = torch.mm(last_hidden.to(kernel.dtype), kernel.t()).to(torch.float32)
    if output is not None:
        output.copy_(result)
        return output
    return result


def finalize_logits(
    logits: torch.Tensor,
    *,
    tp_size: int = 1,
    output_vocab_size: int = 0,
    output_vocab_padded_size: int = 0,
    all_gather_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Gather TP-sharded logits and trim padded output vocabulary columns."""
    logits = logits if logits.is_contiguous() else logits.contiguous()
    if tp_size > 1:
        rows, cols = logits.shape
        if rows == 0:
            logits = torch.empty(
                (0, cols * tp_size),
                dtype=logits.dtype,
                device=logits.device,
            )
        else:
            if all_gather_fn is None:
                from rtp_llm.models_py.distributed.collective_torch import (
                    Group,
                    all_gather,
                )

                gathered = all_gather(logits, Group.TP)
            else:
                gathered = all_gather_fn(logits)
            logits = (
                gathered.view(tp_size, rows, cols)
                .permute(1, 0, 2)
                .contiguous()
                .view(rows, cols * tp_size)
            )
    if output_vocab_size > 0:
        actual_cols = logits.shape[1] if logits.ndim > 1 else -1
        if logits.ndim != 2 or actual_cols != output_vocab_padded_size:
            raise RuntimeError(
                f"output vocabulary gathered width mismatch: expected {output_vocab_padded_size}, got {actual_cols}"
            )
        logits = logits.narrow(1, 0, output_vocab_size).contiguous()
    return logits


def _validate_logits(logits: torch.Tensor, lm_input: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 2 or logits.shape[0] != lm_input.shape[0]:
        raise RuntimeError(
            "forward_post_layers must return a 2-D [rows, vocab] tensor"
        )
    if logits.dtype != torch.float32:
        raise RuntimeError("forward_post_layers must return FP32 logits")
    if logits.device != lm_input.device:
        raise RuntimeError("forward_post_layers must keep the hidden device")
    return logits if logits.is_contiguous() else logits.contiguous()


def _run_custom_output(
    hidden: torch.Tensor,
    handler: Any,
    indexes: torch.Tensor,
    target_dtype: Optional[torch.dtype],
) -> tuple[Optional[torch.Tensor], str]:
    try:
        rows = torch.index_select(hidden, 0, indexes)
        if target_dtype is not None and rows.dtype != target_dtype:
            rows = rows.to(target_dtype)
        output = handler.extend_forward(selected_hidden_states=rows)
        if output is None or output.dim() not in (1, 2) or output.numel() == 0:
            raise RuntimeError(
                "custom output must be a nonempty [batch] or [batch, width] tensor"
            )
        if output.shape[0] != rows.shape[0]:
            raise RuntimeError(
                "custom output must return one row per selected context sequence"
            )
        if output.device != rows.device:
            raise RuntimeError(
                "custom output must remain on the input CUDA device"
            )
        if output.dtype not in _CUSTOM_OUTPUT_ALLOWED_DTYPES:
            raise RuntimeError(
                "custom output dtype must be float32, float16, bfloat16 or int32 for RPC serialization"
            )
        return output, ""
    except Exception as exc:
        return None, str(exc)


def execute_post_layers(
    hidden: torch.Tensor,
    compute_logits_fn: Callable[..., torch.Tensor],
    *,
    lm_output_indexes: Optional[torch.Tensor] = None,
    need_all_logits: bool = False,
    custom_output_handler: Optional[Any] = None,
    custom_output_indexes: Optional[torch.Tensor] = None,
    custom_output_dtype: Optional[torch.dtype] = None,
    check_nan: bool = False,
    proposal_output: Optional[torch.Tensor] = None,
) -> PostLayerOutputs:
    """Execute LM-head projection, custom output scoring, and prompt logit slicing."""
    select_before_lm = lm_output_indexes is not None and not need_all_logits
    lm_input = (
        torch.index_select(hidden, 0, lm_output_indexes)
        if select_before_lm
        else hidden
    )
    target_output = proposal_output if not need_all_logits else None
    raw_logits = (
        compute_logits_fn(lm_input, output=target_output)
        if target_output is not None
        else compute_logits_fn(lm_input)
    )
    logits = _validate_logits(raw_logits, lm_input)

    custom_output: Optional[torch.Tensor] = None
    custom_output_error = ""
    if custom_output_handler is not None and custom_output_indexes is not None:
        custom_output, custom_output_error = _run_custom_output(
            hidden,
            custom_output_handler,
            custom_output_indexes,
            custom_output_dtype,
        )

    if check_nan:
        if torch.isnan(lm_input).any().item():
            raise RuntimeError("NAN detected in last_hidden")
        if torch.isnan(logits).any().item():
            raise RuntimeError("NAN detected in logits")

    if need_all_logits:
        if lm_output_indexes is None:
            raise RuntimeError("need_all_logits requires lm_output_indexes")
        return PostLayerOutputs(
            logits=torch.index_select(logits, 0, lm_output_indexes),
            hidden_states=torch.index_select(hidden, 0, lm_output_indexes),
            all_hidden_states=hidden,
            all_logits=logits,
            custom_output=custom_output,
            custom_output_error=custom_output_error,
        )
    return PostLayerOutputs(
        logits=logits,
        hidden_states=lm_input,
        all_hidden_states=hidden,
        all_logits=None,
        custom_output=custom_output,
        custom_output_error=custom_output_error,
    )
