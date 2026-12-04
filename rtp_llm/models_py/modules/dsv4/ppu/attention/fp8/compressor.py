"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict, Optional

import torch

from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8._compressor_vllm_triton import (
    run_save_partial_states,
)
from rtp_llm.models_py.modules.dsv4.fp8.compressor import (
    _CUBLAS_GEMM_BF16_BF16_FP32,
)
from rtp_llm.models_py.modules.dsv4.fp8.compressor import (
    CompressorFP8 as _BaseCompressorFP8,
)
from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorMeta


def _default_bf16_fp32_linear(
    activation: torch.Tensor, linear_weight: torch.Tensor
) -> torch.Tensor:
    assert (
        _CUBLAS_GEMM_BF16_BF16_FP32 is not None
    ), "cublas_gemm_bf16_bf16_fp32 op is not built"
    return _CUBLAS_GEMM_BF16_BF16_FP32(activation, linear_weight)


def _linear_bf16_bf16_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    linear_op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        _default_bf16_fp32_linear
    ),
) -> torch.Tensor:
    """``F.linear(x, weight)`` with BF16 operands and FP32 accumulation/output."""
    assert x.dtype == torch.bfloat16, f"expected BF16 input, got {x.dtype}"
    assert weight.dtype == torch.bfloat16, f"expected BF16 weight, got {weight.dtype}"
    assert x.is_contiguous(), "expected contiguous input"
    assert weight.is_contiguous(), "expected contiguous weight"
    leading_shape = x.shape[:-1]
    out_2d = linear_op(x.reshape(-1, x.shape[-1]), weight)
    expected_shape = (x.reshape(-1, x.shape[-1]).shape[0], int(weight.shape[0]))
    if out_2d.dtype != torch.float32 or tuple(out_2d.shape) != expected_shape:
        raise RuntimeError(
            "BF16-to-FP32 linear returned an invalid output contract: "
            f"dtype={out_2d.dtype}, shape={tuple(out_2d.shape)}, "
            f"expected=torch.float32/{expected_shape}"
        )
    return out_2d.reshape(*leading_shape, weight.shape[0])


class CompressorFP8(_BaseCompressorFP8):
    """PPU FP8 KV compressor binding provider linear and write kernels."""

    _platform_provider: Any = None
    _bf16_fp32_linear: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        staticmethod(_default_bf16_fp32_linear)
    )

    def __init__(
        self,
        dim: int,
        head_dim: int,
        rope_head_dim: int,
        compress_ratio: int,
        max_batch_size: int,
        *,
        cp_role: str,
        norm_eps: float = 1e-6,
        rotate: bool = False,
        compressor_weights: Optional[Dict[str, torch.Tensor]] = None,
        platform_provider: Any = None,
    ):
        super().__init__(
            dim,
            head_dim,
            rope_head_dim,
            compress_ratio,
            max_batch_size,
            cp_role=cp_role,
            norm_eps=norm_eps,
            rotate=rotate,
            compressor_weights=compressor_weights,
        )
        self._platform_provider = platform_provider
        if platform_provider is not None:
            self._bf16_fp32_linear = partial(
                platform_provider.run_bf16_fp32_linear, _default_bf16_fp32_linear
            )

    def _fused_linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return _linear_bf16_bf16_fp32(x, w, linear_op=self._bf16_fp32_linear)

    def _launch(
        self,
        kv_flat: torch.Tensor,
        score_flat: torch.Tensor,
        meta: CompressorMeta,
        seq_start: Optional[int] = None,
        is_decode: bool = False,
    ) -> None:
        """Dispatch partial state save and KV compress write via ``platform_provider``."""
        if self._platform_provider is None:
            super()._launch(kv_flat, score_flat, meta, seq_start=seq_start)
            return
        if not self._has_pools() or int(meta.positions.shape[0]) == 0:
            return
        cos_sin_cache = self._cos_sin_cache
        assert cos_sin_cache is not None
        with record_function_range("dsv4.fp8.compressor.launch.save_partial_states"):
            run_save_partial_states(
                kv_flat,
                score_flat,
                self.ape,
                meta.positions,
                self._state_pool_3d,
                meta.state_slots,
                compress_ratio=self.compress_ratio,
            )
        ss_m, cu_m = meta.seq_start_per_req, meta.cu_seq_per_req
        use_varlen_raw = meta.is_batched and ss_m is not None and cu_m is not None
        raw_disabled = (seq_start is None) and not use_varlen_raw
        sr, br = self._resolve_read_cache(
            meta,
            ss_m if use_varlen_raw else None,
            raw_disabled=raw_disabled,
            state_read_cache_override=None,
        )
        with record_function_range("dsv4.fp8.compressor.launch.compress_kv_write"):
            self._platform_provider.run_compress_kv_write(
                sr,
                meta.token_to_req,
                meta.positions,
                meta.state_slots,
                br,
                self.norm.weight,
                self.norm_eps,
                cos_sin_cache,
                self._kv_pool_view,
                meta.kv_slots,
                kv_flat,
                score_flat,
                self.ape,
                0 if (raw_disabled or use_varlen_raw) else seq_start,
                disable_raw_path=raw_disabled,
                head_dim=self.head_dim,
                rope_head_dim=self.rope_head_dim,
                compress_ratio=self.compress_ratio,
                overlap=self.overlap,
                seq_start_per_req=ss_m if use_varlen_raw else None,
                cu_seq_per_req=cu_m if use_varlen_raw else None,
                state_tokens_per_block=self._state_tokens_per_block,
                is_decode=is_decode,
            )
