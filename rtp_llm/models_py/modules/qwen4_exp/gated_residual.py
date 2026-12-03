"""Qwen4 BF16 HC consumer with the existing residual/norm rounding order."""

import logging
from functools import lru_cache

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.base.common.fp8_linear import Fp8Linear, dense_projection
from rtp_llm.models_py.modules.hybrid.gated_residual import GatedResidual


@lru_cache(maxsize=None)
def _inject_projection_stream(device):
    return torch.cuda.Stream(device=device)


class Qwen4GatedResidual(GatedResidual):
    def __init__(self, *args, is_mtp: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._hc_role = str(kwargs.get("role", "PDFUSION")).rsplit(".", 1)[-1]
        self._is_mtp = bool(is_mtp)
        self._inject_stream = None
        if (
            not self._is_mtp
            and self._hc_role in ("DECODE", "PDFUSION")
            and self.merged_down_inject is not None
            and self.down_projection is None
            and self.inject_projection is None
            and self.mix_down.is_cuda
            and tuple(self.mix_down.shape) == (320, 10240)
            and torch.cuda.get_device_capability(self.mix_down.device) == (12, 0)
        ):
            self._inject_stream = _inject_projection_stream(self.mix_down.device)
        self._bf16_mix_raw = None
        self._bf16_mix_counters = None
        if (
            self._is_mtp
            and self.hc_mult == 4
            and self.down_projection is None
            and self.up_projection is None
            and self.inject_projection is None
            and self.mix_down.is_cuda
            and torch.version.hip is None
            and self.mix_down.dtype == self.mix_up.dtype == torch.bfloat16
            and tuple(self.mix_down.shape) == (320, 10240)
            and tuple(self.mix_up.shape) == (10240, 320)
            and torch.cuda.get_device_capability(self.mix_down.device) == (12, 0)
        ):
            out_down = 324 if self.inject is not None else 320
            self._bf16_mix_raw = torch.zeros(
                (16, out_down), device=self.mix_down.device, dtype=torch.float32
            )
            self._bf16_mix_counters = torch.zeros(
                (2,), device=self.mix_down.device, dtype=torch.int32
            )

        self._decode_gr = None
        if (
            self._hc_role == "DECODE"
            and self.hc_mult == 4
            and all(
                projection is None
                for projection in (
                    self.down_projection,
                    self.up_projection,
                    self.inject_projection,
                )
            )
        ):
            from .sm120_gr import DecodeGrMixer

            self._decode_gr = DecodeGrMixer.create(
                self.mix_down, self.mix_up, self.inject
            )
            if self._decode_gr is not None:
                logging.info(
                    "Qwen4 fused GR enabled: rank=%d role=%s is_mtp=%s write_gate=%s",
                    (
                        torch.distributed.get_rank()
                        if torch.distributed.is_initialized()
                        else -1
                    ),
                    self._hc_role,
                    is_mtp,
                    self.inject is not None,
                )

    def _project_down_inject(self, normed):
        side = self._inject_stream
        if (
            side is not None
            and normed.shape == (64, 10240)
            and normed.dtype == torch.bfloat16
            and normed.device == side.device
            and normed.is_contiguous()
            and torch.cuda.current_device() == normed.device.index
            and torch.cuda.is_current_stream_capturing()
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.down import (
                separate_down_inject_epilogue,
            )

            # Merging the weights at 64 rows changes cuBLAS accumulation.
            # Keep each GEMM's layout and overlap their independent reads.
            main = torch.cuda.current_stream(normed.device)
            side.wait_stream(main)
            try:
                with torch.cuda.stream(side):
                    injection = F.linear(normed, self.inject)
                down = F.linear(normed, self.mix_down)
            finally:
                main.wait_stream(side)
            return separate_down_inject_epilogue(down, injection)
        return super()._project_down_inject(normed)

    def _forward_normed(self, hyper_input, normed, *, down_input_scale=None, down=None):
        if (
            down is None
            and self._decode_gr is not None
            and down_input_scale is None
            and self._decode_gr.supports(normed)
        ):
            mixed, gates = self._decode_gr(normed, self.mix_down, self.inject)
            return mixed, hyper_input, gates
        if (
            down is None
            and self._bf16_mix_raw is not None
            and self.down_projection is None
            and self.up_projection is None
            and self.inject_projection is None
            and down_input_scale is None
        ):
            has_inject = self.inject is not None
            w_down = (
                self.merged_down_inject[:324]
                if has_inject and self.merged_down_inject is not None
                else self.mix_down
            )
            if not has_inject or self.merged_down_inject is not None:
                from rtp_llm.models_py.triton_kernels.gated_residual.bf16_persistent_mix import (
                    try_bf16_persistent_hc_mix,
                )

                fused = try_bf16_persistent_hc_mix(
                    normed,
                    w_down,
                    self.mix_up,
                    has_inject=has_inject,
                    branches=self.hc_mult,
                    t_raw=self._bf16_mix_raw,
                    counters=self._bf16_mix_counters,
                )
                if fused is not None:
                    mixed, inject_weights = fused
                    return mixed, hyper_input, inject_weights
        up = self.up_projection
        weight = self.mix_up if up is None else up.weight
        scale = None if up is None else up.scale
        if self._hc_role in (
            "PREFILL",
            "PDFUSION",
        ):
            from .hc_prefill_mix import hc_up_mix, supports_hc_prefill

            # Only replace the large Prefill shape. The native small-batch
            # projection/graph path and its independent scales remain active.
            if (
                self.hc_mult == 4
                and self.mix_down.shape == (320, 10240)
                and (up is None or up.bias is None)
                and weight.dtype == torch.float8_e4m3fn
                and normed.ndim == 2
                and normed.shape[0] >= 8192
                and supports_hc_prefill(normed, weight, scale)
            ):
                from rtp_llm.models_py.triton_kernels.gated_residual.down import (
                    separate_down_inject_epilogue,
                )

                down = (
                    down
                    if down is not None
                    else (
                        dense_projection(normed, self.mix_down, self.down_projection)
                        if down_input_scale is None
                        else self.down_projection(normed, input_scale=down_input_scale)
                    )
                )
                injection = (
                    dense_projection(normed, self.inject, self.inject_projection)
                    if self.inject is not None
                    else None
                )
                mix, gates = separate_down_inject_epilogue(down, injection)
                return hc_up_mix(mix, weight, normed, scale), hyper_input, gates
        return super()._forward_normed(
            hyper_input, normed, down_input_scale=down_input_scale, down=down
        )

    def forward_with_injection(self, hyper_input, sublayer_out, inject_weights):
        projection = self.down_projection
        if (
            type(projection) is Fp8Linear
            and projection.use_scaled_mm
            and self.hc_mult == 4
            and tuple(projection.weight.shape) == (320, 10240)
            and hyper_input.ndim == 2
            and 1 <= hyper_input.shape[0] <= 64
            and not self._has_forward_hooks()
            and "forward" not in projection.__dict__
            and not projection._forward_pre_hooks
            and not projection._forward_hooks
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.prefill_inject_norm import (
                try_inject_quantized_norm,
            )

            packed = try_inject_quantized_norm(
                hyper_input,
                sublayer_out,
                inject_weights,
                self.norm_gamma,
                self.norm_eps,
            )
            if packed is not None:
                residual, normed, quant, scale = packed
                down = projection._run_quantized(
                    quant, scale, normed.shape[:-1], normed.shape[0]
                )
                return self._forward_normed(residual, normed, down=down)
        # A BF16 descriptor has no FP8 projection/scale consumer. Fuse the
        # same BF16 producer without computing an unused activation scale.
        if (
            not self._has_forward_hooks()
            and self.down_projection is None
            and self.hc_mult == 4
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.prefill_inject_norm import (
                try_inject_grouped_norm,
            )

            result = try_inject_grouped_norm(
                hyper_input,
                sublayer_out,
                inject_weights,
                self.norm_gamma,
                self.norm_eps,
                collect_scale=False,
            )
            if result is not None:
                residual, normed, _ = result
                return self._forward_normed(residual, normed)
        return super().forward_with_injection(hyper_input, sublayer_out, inject_weights)
