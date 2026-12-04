"""Qwen4 BF16 HC consumer with the existing residual/norm rounding order."""

import torch

from rtp_llm.models_py.modules.base.common.fp8_linear import Fp8Linear, dense_projection
from rtp_llm.models_py.modules.hybrid.gated_residual import (
    GatedResidual,
    inject_into_residual,
)


class Qwen4GatedResidual(GatedResidual):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hc_role = str(kwargs.get("role", "PDFUSION")).rsplit(".", 1)[-1]

    def _forward_normed(self, hyper_input, normed, *, down_input_scale=None, down=None):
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
                    dense_projection(normed, self.mix_down, self.down_projection)
                    if down_input_scale is None
                    else self.down_projection(normed, input_scale=down_input_scale)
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
        has_hooks = self._has_forward_hooks()
        use_grouped_norm = projection is None
        if (
            type(projection) is Fp8Linear
            and projection.use_scaled_mm
            and self.hc_mult == 4
            and tuple(projection.weight.shape) == (320, 10240)
            and hyper_input.ndim == 2
            and (1 <= hyper_input.shape[0] <= 32 or hyper_input.shape[0] == 64)
            and not has_hooks
            and "forward" not in projection.__dict__
            and not projection._forward_pre_hooks
            and not projection._forward_hooks
        ):
            use_grouped_norm = self._can_use_persistent_mix(hyper_input)
            if not use_grouped_norm:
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
                # The grouped producer uses the same support check.
                return self(
                    inject_into_residual(hyper_input, sublayer_out, inject_weights)
                )
        # BF16 projections and the persistent mixer consume the unquantized norm.
        if use_grouped_norm and self.hc_mult == 4 and not has_hooks:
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
            return self(inject_into_residual(hyper_input, sublayer_out, inject_weights))
        return super().forward_with_injection(hyper_input, sublayer_out, inject_weights)
