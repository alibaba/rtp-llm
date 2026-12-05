"""Qwen4 BF16 HC consumer with the existing residual/norm rounding order."""

import torch

from rtp_llm.models_py.modules.base.common.fp8_linear import dense_projection
from rtp_llm.models_py.modules.hybrid.gated_residual import GatedResidual


class Qwen4GatedResidual(GatedResidual):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hc_role = str(kwargs.get("role", "PDFUSION")).rsplit(".", 1)[-1]

    def forward(self, hyper_input: torch.Tensor):
        chunk_rows = (
            self._wide_prefill_chunk_rows(hyper_input)
            if type(self) is Qwen4GatedResidual
            else 0
        )
        if chunk_rows:
            rows = hyper_input.shape[0]
            mixed_out = torch.empty(
                (rows, self.hidden_size),
                device=hyper_input.device,
                dtype=hyper_input.dtype,
            )
            inject_out = (
                torch.empty(
                    (rows, self.hc_mult),
                    device=hyper_input.device,
                    dtype=hyper_input.dtype,
                )
                if self.inject is not None
                else None
            )
            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)
                x_chunk = hyper_input[start:end]
                normed_chunk = self._norm(x_chunk)
                _, _, gates_chunk = self._forward_normed(
                    x_chunk, normed_chunk, out_mixed=mixed_out[start:end]
                )
                if inject_out is not None:
                    inject_out[start:end].copy_(gates_chunk)
                del normed_chunk, gates_chunk
            return mixed_out, hyper_input, inject_out
        return super().forward(hyper_input)

    def _forward_normed(
        self, hyper_input, normed, *, down_input_scale=None, out_mixed=None
    ):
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
            hyper_input,
            normed,
            down_input_scale=down_input_scale,
            out_mixed=out_mixed,
        )

    def forward_with_injection(
        self, hyper_input, sublayer_out, inject_weights, *, inplace: bool = False
    ):
        # A BF16 descriptor has no FP8 projection/scale consumer. Fuse the
        # producer independently of the projection dtype, then ignore the
        # optional FP8 scale. Other layouts keep the shared implementation.
        if (
            not self._has_forward_hooks()
            and self.down_projection is None
            and self.hc_mult == 4
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.prefill_inject_norm import (
                try_inject_grouped_norm,
            )

            chunk_rows = (
                self._wide_prefill_chunk_rows(hyper_input)
                if type(self) is Qwen4GatedResidual
                else 0
            )
            if chunk_rows:
                rows = hyper_input.shape[0]
                first_end = min(chunk_rows, rows)
                first_result = try_inject_grouped_norm(
                    hyper_input[:first_end],
                    sublayer_out[:first_end],
                    inject_weights[:first_end],
                    self.norm_gamma,
                    self.norm_eps,
                    inplace=inplace,
                )
                if first_result is not None:
                    residual_out = (
                        hyper_input if inplace else torch.empty_like(hyper_input)
                    )
                    mixed_out = torch.empty(
                        (rows, self.hidden_size),
                        device=hyper_input.device,
                        dtype=hyper_input.dtype,
                    )
                    inject_out = (
                        torch.empty(
                            (rows, self.hc_mult),
                            device=hyper_input.device,
                            dtype=hyper_input.dtype,
                        )
                        if self.inject is not None
                        else None
                    )
                    res_chunk, normed_chunk, _ = first_result
                    if not inplace:
                        residual_out[:first_end].copy_(res_chunk)
                    _, _, gates_chunk = self._forward_normed(
                        res_chunk, normed_chunk, out_mixed=mixed_out[:first_end]
                    )
                    if inject_out is not None:
                        inject_out[:first_end].copy_(gates_chunk)
                    del first_result, res_chunk, normed_chunk, gates_chunk
                    for start in range(first_end, rows, chunk_rows):
                        end = min(start + chunk_rows, rows)
                        res_chunk, normed_chunk, _ = try_inject_grouped_norm(
                            hyper_input[start:end],
                            sublayer_out[start:end],
                            inject_weights[start:end],
                            self.norm_gamma,
                            self.norm_eps,
                            inplace=inplace,
                        )
                        if not inplace:
                            residual_out[start:end].copy_(res_chunk)
                        _, _, gates_chunk = self._forward_normed(
                            res_chunk, normed_chunk, out_mixed=mixed_out[start:end]
                        )
                        if inject_out is not None:
                            inject_out[start:end].copy_(gates_chunk)
                        del res_chunk, normed_chunk, gates_chunk
                    return mixed_out, residual_out, inject_out

            result = try_inject_grouped_norm(
                hyper_input,
                sublayer_out,
                inject_weights,
                self.norm_gamma,
                self.norm_eps,
                inplace=inplace,
            )
            if result is not None:
                residual, normed, _ = result
                return self._forward_normed(residual, normed)
        return super().forward_with_injection(
            hyper_input, sublayer_out, inject_weights, inplace=inplace
        )
