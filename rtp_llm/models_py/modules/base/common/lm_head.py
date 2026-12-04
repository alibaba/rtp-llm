from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple
import torch
from torch import nn
from rtp_llm.ops.compute_ops import PyLmHeadInitParams

if TYPE_CHECKING:
    from rtp_llm.models_py.distributed.distributed_argmax import DistributedArgmax

try:
    from rtp_llm.ops.compute_ops import cublas_gemm_bf16_bf16_fp32
except ImportError:
    cublas_gemm_bf16_bf16_fp32 = None
try:
    from rtp_llm.ops.compute_ops import per_tensor_quant_fp8, per_token_quant_fp8
except ImportError:
    per_tensor_quant_fp8 = per_token_quant_fp8 = None
try:
    from rtp_llm.ops.compute_ops import fast_argmax_int32_into
except ImportError:
    fast_argmax_int32_into = None


def _build_prepacked_lm_head_fallback(kernel: torch.Tensor, scales: Optional[torch.Tensor], bias: Optional[torch.Tensor]) -> Optional[Tuple[str, Any]]:
    if kernel is None or scales is None or not kernel.is_cuda or not scales.is_cuda or kernel.dim() != 2 or scales.dim() != 2:
        return None
    rows, cols = int(kernel.size(0)), int(kernel.size(1))
    if rows <= 0 or cols <= 0:
        return None
    try:
        from rtp_llm.models_py.modules.factory.linear.lm_head_quant import build_prepacked_lm_head_linear
        return build_prepacked_lm_head_linear(kernel, scales, bias)
    except ImportError:
        pass
    if kernel.dtype == torch.int8 and scales.dtype == torch.int32:
        try:
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import CudaW4A8Fp4DeepGEMMLinear
            return "w4a8", CudaW4A8Fp4DeepGEMMLinear.from_prepacked(kernel, scales, bias)
        except ImportError:
            return None
    if kernel.dtype == torch.float8_e4m3fn:
        if scales.dtype == torch.int32 and int(scales.size(0)) == rows and int(scales.size(1)) == (cols + 511) // 512:
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import CudaFp8DeepGEMMLinear
            return "fp8_deepgemm", CudaFp8DeepGEMMLinear(kernel, scales, None, bias)
        if scales.dtype == torch.float32 and rows % 128 == 0 and cols % 128 == 0 and int(scales.size(0)) == rows // 128 and int(scales.size(1)) == cols // 128:
            from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import CudaFp8GEMMLinear
            return "fp8_deepgemm", CudaFp8GEMMLinear(kernel.contiguous().reshape(cols, rows), scales.contiguous().reshape(cols // 128, rows // 128), None, bias, Fp8BlockWiseQuantConfig())
    return None


class LmHeadModule(nn.Module):
    """Python-layer LM head supporting 6 GEMM backends, TP gather, and DistributedArgmax."""

    def __init__(
        self, kernel: Optional[torch.Tensor], scales: Optional[torch.Tensor] = None, bias: Optional[torch.Tensor] = None, *,
        emit_bf16: bool = False, d2t_map: Optional[torch.Tensor] = None, output_vocab_size: int = 0,
        output_vocab_padded_size: int = 0, tp_size: int = 1, tp_rank: int = 0, lm_head_replicated: bool = False,
        emit_bf16_target_verify_logits: bool = False, enable_distributed_argmax: bool = False, max_graph_logits_rows: int = 0,
    ) -> None:
        super().__init__()
        self.kernel = kernel
        self.scales = scales if scales is not None and scales.numel() > 0 else None
        self.bias = bias if bias is not None and bias.numel() > 0 else None
        self.d2t_map = d2t_map if d2t_map is not None and d2t_map.numel() > 0 else None
        self.output_vocab_size, self.output_vocab_padded_size = int(output_vocab_size), int(output_vocab_padded_size)
        self.tp_size, self.tp_rank = max(1, int(tp_size)), int(tp_rank)
        self.lm_head_replicated = bool(lm_head_replicated)
        self.emit_bf16_logits, self.emit_bf16_target_verify_logits = bool(emit_bf16), bool(emit_bf16_target_verify_logits)
        self.enable_distributed_argmax = bool(enable_distributed_argmax)
        self.max_graph_logits_rows = int(max_graph_logits_rows)
        self._prepacked_linear: Any = None
        self._fp8_is_rowwise = False
        self._fp8_quant_scratch: Optional[torch.Tensor] = None
        self._fp8_scale_scratch: Optional[torch.Tensor] = None
        self._single_ws_buf: Optional[torch.Tensor] = None
        self._single_out_buf: Optional[torch.Tensor] = None
        self._graph_buffers_frozen = self.max_graph_logits_rows > 0
        if self.kernel is None or self.kernel.numel() == 0:
            raise ValueError("LmHeadModule requires a defined kernel tensor")
        self.backend = self._select_backend()
        self._dist_argmax: Optional["DistributedArgmax"] = None
        if self.supports_distributed_argmax:
            from rtp_llm.models_py.distributed.distributed_argmax import DistributedArgmax
            self._dist_argmax = DistributedArgmax(
                tp_size=self.tp_size, tp_rank=self.tp_rank, local_vocab_size=int(self.kernel.size(0)),
                global_vocab_size=self.output_vocab_size, device=self.kernel.device, d2t_map=self.d2t_map, max_graph_rows=self.max_graph_logits_rows,
            )
        if self._graph_buffers_frozen and self.kernel.is_cuda and self.max_graph_logits_rows > 0:
            self._single_ws_buf = torch.empty((2 * self.max_graph_logits_rows * 64,), dtype=torch.int32, device=self.kernel.device)
            self._single_out_buf = torch.empty((self.max_graph_logits_rows,), dtype=torch.int32, device=self.kernel.device)

    @classmethod
    def from_init_params(cls, p: PyLmHeadInitParams) -> "LmHeadModule":
        return cls(
            p.kernel, p.scales, p.bias, emit_bf16=bool(p.emit_bf16_logits), d2t_map=p.d2t_map,
            output_vocab_size=int(p.output_vocab_size), output_vocab_padded_size=int(p.output_vocab_padded_size),
            tp_size=max(1, int(p.tp_size)), tp_rank=int(p.tp_rank), lm_head_replicated=bool(p.lm_head_replicated),
            emit_bf16_target_verify_logits=bool(p.emit_bf16_target_verify_logits),
            enable_distributed_argmax=bool(p.enable_distributed_argmax), max_graph_logits_rows=int(p.max_graph_logits_rows),
        )

    def _select_backend(self) -> str:
        dtype = self.kernel.dtype
        if dtype == torch.int8:
            built = _build_prepacked_lm_head_fallback(self.kernel, self.scales, self.bias)
            if built is not None:
                self._prepacked_linear = built[1]
                return built[0]
            return "w4a8"
        if dtype == torch.float8_e4m3fn:
            rows = int(self.kernel.size(0)) if self.kernel.dim() == 2 else 0
            cols = int(self.kernel.size(1)) if self.kernel.dim() == 2 else 0
            s = self.scales
            is_block = self.kernel.dim() == 2 and rows > 0 and cols > 0 and s is not None and s.dim() == 2 and (
                (s.dtype == torch.int32 and int(s.size(0)) == rows and int(s.size(1)) == (cols + 511) // 512)
                or (s.dtype == torch.float32 and rows % 128 == 0 and cols % 128 == 0 and int(s.size(0)) == rows // 128 and int(s.size(1)) == cols // 128)
            )
            if is_block:
                built = _build_prepacked_lm_head_fallback(self.kernel, s, self.bias)
                if built is not None:
                    self._prepacked_linear = built[1]
                return "fp8_deepgemm"
            is_per_tensor = s is not None and s.numel() == 1
            is_rowwise = s is not None and s.dim() == 2 and int(s.size(0)) == 1 and int(s.size(1)) == rows
            if (not (is_per_tensor or is_rowwise)) or s.dtype != torch.float32:
                raise RuntimeError("FP8 LM head requires a scalar or [1, N] FP32 weight scale on the hidden device")
            self._fp8_is_rowwise = is_rowwise
            return "fp8_rowwise" if is_rowwise else "fp8_per_tensor"
        if dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            raise RuntimeError("native LM head requires floating-point weights")
        return "bf16" if dtype == torch.bfloat16 else "float_mm"

    @property
    def supports_distributed_argmax(self) -> bool:
        if not self.enable_distributed_argmax or self.tp_size <= 1 or self.lm_head_replicated or not self.kernel.is_cuda or self.kernel.dim() != 2 or int(self.kernel.size(0)) <= 0:
            return False
        local_rows = int(self.kernel.size(0))
        return not (self.output_vocab_size > 0 and (self.output_vocab_padded_size < self.output_vocab_size or self.output_vocab_padded_size % self.tp_size != 0 or self.output_vocab_padded_size // self.tp_size != local_rows))

    def _can_write_out_for_rows(self, out_logits: Optional[torch.Tensor], row_count: int, out_dtype: torch.dtype, device: torch.device) -> bool:
        return out_logits is not None and out_logits.is_cuda and out_logits.is_contiguous() and out_logits.dim() == 2 and out_logits.dtype == out_dtype and int(out_logits.size(0)) == row_count and int(out_logits.size(1)) == int(self.kernel.size(0)) and out_logits.device == device

    def _finalize_logits(self, logits: torch.Tensor, use_bf16: bool) -> torch.Tensor:
        if self.bias is not None and self.bias.numel() > 0:
            logits = logits + self.bias.to(logits.dtype)
        return logits if use_bf16 else logits.to(torch.float32)

    def _run_prepacked_linear(self, missing_msg: str, hidden: torch.Tensor, emit_bf16: bool, out_logits: Optional[torch.Tensor]) -> torch.Tensor:
        if self._prepacked_linear is None:
            raise RuntimeError(missing_msg)
        rows = hidden.to(torch.bfloat16).contiguous()
        row_count, out_dtype = int(rows.size(0)), (torch.bfloat16 if emit_bf16 else torch.float32)
        if row_count == 0:
            if self._can_write_out_for_rows(out_logits, 0, out_dtype, hidden.device):
                assert out_logits is not None
                return out_logits
            return torch.empty((0, int(self.kernel.size(0))), dtype=out_dtype, device=hidden.device)
        if emit_bf16 and self._can_write_out_for_rows(out_logits, row_count, torch.bfloat16, hidden.device):
            return self._prepacked_linear(rows, out=out_logits)
        logits = self._prepacked_linear(rows)
        return logits if (emit_bf16 or logits.dtype == torch.float32) else logits.to(torch.float32)

    def _get_fp8_rowwise_scratch(self, padded_rows: int, cols: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        can_reuse = torch.is_inference_mode_enabled() or ((self._fp8_quant_scratch is None or not self._fp8_quant_scratch.is_inference()) and (self._fp8_scale_scratch is None or not self._fp8_scale_scratch.is_inference()))
        if not can_reuse:
            return torch.empty((padded_rows, cols), dtype=self.kernel.dtype, device=self.kernel.device), torch.empty((padded_rows, 1), dtype=torch.float32, device=dev)
        if self._fp8_quant_scratch is None or self._fp8_quant_scratch.size(0) < padded_rows or self._fp8_quant_scratch.size(1) != cols or self._fp8_quant_scratch.device != self.kernel.device:
            self._fp8_quant_scratch = torch.empty((padded_rows, cols), dtype=self.kernel.dtype, device=self.kernel.device)
        if self._fp8_scale_scratch is None or self._fp8_scale_scratch.size(0) < padded_rows or self._fp8_scale_scratch.device != self.kernel.device:
            self._fp8_scale_scratch = torch.empty((padded_rows, 1), dtype=torch.float32, device=dev)
        return self._fp8_quant_scratch.narrow(0, 0, padded_rows), self._fp8_scale_scratch.narrow(0, 0, padded_rows)

    def project_local(self, hidden: torch.Tensor, *, emit_bf16: Optional[bool] = None, out_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        use_bf16 = self.emit_bf16_logits if emit_bf16 is None else bool(emit_bf16)
        out_dtype = torch.bfloat16 if use_bf16 else torch.float32
        vocab_local = int(self.kernel.size(0))
        if self.backend == "w4a8":
            if not hidden.is_cuda:
                raise RuntimeError("W4A8_MXFP4 LM head requires a CUDA build")
            return self._run_prepacked_linear("W4A8_MXFP4 LM head requires initialized CudaW4A8Fp4DeepGEMMLinear", hidden, use_bf16, out_logits)
        if self.backend == "fp8_deepgemm":
            if self.scales is None or self.scales.device != hidden.device or self.kernel.device != hidden.device:
                raise RuntimeError("128x128 blockwise FP8 LM head requires weight and scales on the hidden device")
            return self._run_prepacked_linear("128x128 blockwise FP8 LM head requires initialized FP8 GEMM linear", hidden, use_bf16, out_logits)
        if self.backend in ("fp8_rowwise", "fp8_per_tensor"):
            if self.scales is None or self.scales.device != hidden.device or self.kernel.device != hidden.device or not self.kernel.is_cuda:
                raise RuntimeError("FP8 LM head requires a scalar or [1, N] FP32 weight scale on the hidden device")
            rows = hidden.to(torch.bfloat16).contiguous()
            live_rows = int(rows.size(0))
            if live_rows == 0:
                return torch.empty((0, vocab_local), dtype=out_dtype, device=hidden.device)
            if vocab_local % 16 != 0 or int(self.kernel.size(1)) % 16 != 0:
                weight = (self.kernel.to(torch.float32) * (self.scales.t() if self._fp8_is_rowwise else self.scales)).to(torch.bfloat16)
                return self._finalize_logits(torch.mm(rows, weight.t()), use_bf16)
            padded_rows = ((live_rows + 15) // 16) * 16
            if self._fp8_is_rowwise:
                if per_token_quant_fp8 is None:
                    raise RuntimeError("per_token_quant_fp8 requires a CUDA build")
                quantized, scale = self._get_fp8_rowwise_scratch(padded_rows, int(rows.size(1)), rows.device)
                per_token_quant_fp8(rows, quantized.narrow(0, 0, live_rows), scale.narrow(0, 0, live_rows))
                if padded_rows > live_rows:
                    quantized.narrow(0, live_rows, padded_rows - live_rows).zero_()
                    scale.narrow(0, live_rows, padded_rows - live_rows).fill_(1.0)
            else:
                if per_tensor_quant_fp8 is None:
                    raise RuntimeError("per_tensor_quant_fp8 requires a CUDA build")
                quantized = torch.empty((padded_rows, rows.size(1)), dtype=self.kernel.dtype, device=self.kernel.device)
                scale = torch.zeros((1,), dtype=torch.float32, device=rows.device)
                per_tensor_quant_fp8(rows, quantized, scale, False)
            return self._finalize_logits(torch._scaled_mm(quantized, self.kernel.t(), scale_a=scale, scale_b=self.scales, out_dtype=torch.bfloat16).narrow(0, 0, live_rows), use_bf16)
        if self.backend == "bf16" and hidden.is_cuda:
            rows = hidden.to(torch.bfloat16)
            row_count = int(rows.size(0))
            if row_count == 0:
                if self._can_write_out_for_rows(out_logits, 0, out_dtype, hidden.device):
                    assert out_logits is not None
                    return out_logits
                return torch.empty((0, vocab_local), dtype=out_dtype, device=rows.device)
            if use_bf16 and self._can_write_out_for_rows(out_logits, row_count, torch.bfloat16, hidden.device):
                assert out_logits is not None
                torch.mm(rows, self.kernel.t(), out=out_logits)
                if self.bias is not None and self.bias.numel() > 0:
                    out_logits.add_(self.bias.to(out_logits.dtype))
                return out_logits
            logits = cublas_gemm_bf16_bf16_fp32(rows, self.kernel) if (not use_bf16 and cublas_gemm_bf16_bf16_fp32 is not None) else (torch.mm(rows, self.kernel.t()) if use_bf16 else torch.mm(rows, self.kernel.t()).to(torch.float32))
            return self._finalize_logits(logits, True)
        rows = hidden.to(self.kernel.dtype)
        if int(rows.size(0)) == 0:
            return torch.empty((0, vocab_local), dtype=out_dtype, device=rows.device)
        return self._finalize_logits(torch.mm(rows, self.kernel.t()).to(out_dtype), True)

    def gather_full_vocab_logits(self, local_logits: torch.Tensor) -> torch.Tensor:
        logits = local_logits
        if self.tp_size > 1 and not self.lm_head_replicated:
            from rtp_llm.models_py.distributed import collective_torch
            from rtp_llm.models_py.distributed.rank_layout import Group
            rows, cols = int(logits.size(0)), int(logits.size(1))
            logits = collective_torch.all_gather(logits.contiguous(), Group.TP).view(self.tp_size, rows, cols).permute(1, 0, 2).contiguous().reshape(rows, cols * self.tp_size)
        if self.output_vocab_size > 0:
            if logits.dim() != 2 or int(logits.size(1)) != self.output_vocab_padded_size:
                raise RuntimeError(f"output vocabulary gathered width mismatch: expected {self.output_vocab_padded_size}, got {logits.size(1) if logits.dim() > 1 else -1}")
            if self.output_vocab_padded_size > self.output_vocab_size:
                logits = logits.narrow(1, 0, self.output_vocab_size).contiguous()
        return logits

    def _ensure_single_argmax_buffers(self, rows: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ws_needed = 2 * rows * 64
        ws_ok = self._single_ws_buf is not None and self._single_ws_buf.device == device and self._single_ws_buf.numel() >= ws_needed
        out_ok = self._single_out_buf is not None and self._single_out_buf.device == device and self._single_out_buf.numel() >= rows
        if ws_ok and out_ok:
            assert self._single_ws_buf is not None and self._single_out_buf is not None
            return self._single_ws_buf, self._single_out_buf
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("LmHeadModule argmax scratch buffers cannot reallocate during CUDA graph capture")
        opts = {"dtype": torch.int32, "device": device}
        if self._graph_buffers_frozen:
            return torch.empty((ws_needed,), **opts), torch.empty((rows,), **opts)
        if not ws_ok:
            self._single_ws_buf = torch.empty((ws_needed,), **opts)
        if not out_ok:
            self._single_out_buf = torch.empty((rows,), **opts)
        assert self._single_ws_buf is not None and self._single_out_buf is not None
        return self._single_ws_buf, self._single_out_buf

    def top1_token_ids(self, logits: torch.Tensor, *, logits_are_sharded: bool, apply_d2t: bool = False, out_token_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if logits_are_sharded:
            if self._dist_argmax is None:
                raise RuntimeError("DistributedArgmax is not initialized for sharded logits")
            return self._dist_argmax.forward(logits, apply_d2t=apply_d2t, out_token_ids=out_token_ids)
        rows, device = int(logits.size(0)), logits.device
        if rows == 0:
            return torch.empty((0, 1), dtype=torch.int32, device=device)
        d2t = self.d2t_map if (apply_d2t and self.d2t_map is not None and self.d2t_map.numel() > 0) else None
        vocab_limit = self.output_vocab_size if (0 < self.output_vocab_size < int(logits.size(1))) else int(logits.size(1))
        if not logits.is_cuda or fast_argmax_int32_into is None:
            tok = torch.argmax(logits.narrow(1, 0, vocab_limit), dim=-1, keepdim=True).to(torch.int32)
            if d2t is not None:
                tok = d2t[tok.to(torch.long)].to(torch.int32)
            if out_token_ids is not None:
                out_token_ids.view(rows, 1).copy_(tok)
                return out_token_ids.view(rows, 1)
            return tok
        ws_buf, out_buf = self._ensure_single_argmax_buffers(rows, device)
        use_ext = out_token_ids is not None and out_token_ids.is_cuda and out_token_ids.dtype == torch.int32 and out_token_ids.is_contiguous() and out_token_ids.numel() >= rows
        out_tokens = (out_token_ids.view(-1) if use_ext else out_buf).narrow(0, 0, rows).view(rows, 1)
        fast_argmax_int32_into(logits.contiguous(), vocab_limit, out_tokens, ws_buf.narrow(0, 0, 2 * rows * 64).view(2, rows, 64), d2t)
        return out_tokens

    def forward(
        self, hidden: torch.Tensor, *, out_logits: Optional[torch.Tensor] = None, emit_bf16: Optional[bool] = None,
        use_distributed_argmax: bool = False, compute_top1_token: bool = False, apply_d2t: bool = False, gather_full_vocab: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
        should_dist = bool(use_distributed_argmax and self.supports_distributed_argmax)
        will_gather = self.tp_size > 1 and not self.lm_head_replicated
        will_narrow = self.output_vocab_size > 0 and self.output_vocab_padded_size > self.output_vocab_size
        keep_sharded = should_dist or ((not gather_full_vocab) and (will_gather or will_narrow) and not compute_top1_token)
        direct_out = out_logits if (not (will_gather and not keep_sharded) and not (will_narrow and not keep_sharded)) else None
        local_logits = self.project_local(hidden, emit_bf16=emit_bf16, out_logits=direct_out)
        logits, logits_are_sharded = (local_logits, True) if keep_sharded else (self.gather_full_vocab_logits(local_logits), False)
        token_ids = self.top1_token_ids(logits, logits_are_sharded=logits_are_sharded, apply_d2t=apply_d2t) if compute_top1_token else None
        return logits, token_ids, logits_are_sharded
