import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.models_py.modules.base.common.fp8_linear import (
    dense_projection,
    make_projection,
)


def grouped_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """RMS taken independently per ``group_size``-wide group, one shared gamma.

    ``gamma`` is the raw checkpoint tensor, which is zero-centred: upstream
    RMSNorm is ``x * (1.0 + weight)``. The ``+1`` is applied here, in fp32 after
    the cast, because that is the order upstream uses -- folding it into the
    stored weight in bf16 instead would round the gain by up to ~4e-3 relative
    and cost bit-exactness. So these norms deliberately do NOT take the loader's
    ``plus_one``, unlike the rest of the repo's RMSNorms.
    """
    if x.is_cuda and torch.version.hip is None:
        from rtp_llm.models_py.triton_kernels.gated_residual.norm import (
            try_grouped_rms_norm,
        )

        result = try_grouped_rms_norm(x, gamma, group_size, eps)
        if result is not None:
            return result
    out = x.float().unflatten(-1, (x.shape[-1] // group_size, group_size))
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    return (out.flatten(-2) * (1.0 + gamma.float())).type_as(x)


def inject_into_residual(
    hyper_input: torch.Tensor,
    sublayer_out: torch.Tensor,
    inject_weights: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Write a sublayer output back into every branch of the residual stream.

    ``hyper_input`` is ``[..., hc_mult * hidden]``, ``sublayer_out`` is
    ``[..., hidden]`` and ``inject_weights`` is ``[..., hc_mult]``.
    """
    if hyper_input.is_cuda and torch.version.hip is None:
        from rtp_llm.models_py.triton_kernels.gated_residual.inject import (
            try_fused_inject,
        )

        result = try_fused_inject(
            hyper_input, sublayer_out, inject_weights, inplace=inplace
        )
        if result is not None:
            return result
    injection = sublayer_out.unsqueeze(-2) * inject_weights.unsqueeze(-1)
    if inplace:
        hyper_input.add_(injection.flatten(-2))
        return hyper_input
    return hyper_input + injection.flatten(-2)


_DEFAULT_WIDE_PREFILL_CHUNK_ROWS = 16384
_WIDE_PREFILL_MIN_WIDTH = 32768
_GATED_RESIDUAL_CHUNK_TOKENS_ENV = "RTP_GATED_RESIDUAL_CHUNK_TOKENS"


def _gated_residual_chunk_tokens() -> int:
    raw = os.environ.get(_GATED_RESIDUAL_CHUNK_TOKENS_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_WIDE_PREFILL_CHUNK_ROWS
    chunk_tokens = int(raw)
    if chunk_tokens < 0:
        raise ValueError(f"{_GATED_RESIDUAL_CHUNK_TOKENS_ENV} must be non-negative")
    return chunk_tokens


class GatedResidual(nn.Module):
    """Read side of a multi-branch gated residual stream.

    Collapses an ``[..., hc_mult * hidden]`` stream down to ``[..., hidden]`` for
    the next sublayer, and produces the per-branch scalar write gate that
    :func:`inject_into_residual` later applies to that sublayer's output.

    Shapes are inferred from the weights: ``mix_down`` is
    ``[lowrank, hc_mult * hidden]``, ``mix_up`` is ``[hc_mult * hidden, lowrank]``
    and ``inject`` is ``[hc_mult, hc_mult * hidden]``. The global mixer is built
    without ``inject``.

    ``norm_gamma`` is the raw checkpoint tensor; the ``+1`` that upstream RMSNorm
    applies is added inside :func:`grouped_rms_norm`, not folded in at load time.
    """

    def __init__(
        self,
        norm_gamma: torch.Tensor,
        mix_down: torch.Tensor,
        mix_up: torch.Tensor,
        inject: Optional[torch.Tensor],
        *,
        hc_mult: int,
        norm_eps: float,
        weight_scales=None,
        role="PDFUSION",
    ):
        super().__init__()
        hc_hidden = norm_gamma.shape[-1]
        if hc_hidden % hc_mult != 0:
            raise ValueError(
                f"gated residual width {hc_hidden} is not divisible by "
                f"hc_mult {hc_mult}"
            )
        if mix_down.shape[-1] != hc_hidden or mix_up.shape[-2] != hc_hidden:
            raise ValueError(
                f"mix weights {tuple(mix_down.shape)} / {tuple(mix_up.shape)} do not "
                f"match the {hc_hidden}-wide stream"
            )
        if mix_down.shape[-2] != mix_up.shape[-1]:
            raise ValueError(
                f"mix_down rank {mix_down.shape[-2]} != mix_up rank {mix_up.shape[-1]}"
            )
        if inject is not None and tuple(inject.shape) != (hc_mult, hc_hidden):
            raise ValueError(
                f"inject weight {tuple(inject.shape)} != {(hc_mult, hc_hidden)}"
            )

        self.hc_mult = hc_mult
        self.hc_hidden_size = hc_hidden
        self.hidden_size = hc_hidden // hc_mult
        self.norm_eps = norm_eps
        self.norm_gamma = norm_gamma
        self.mix_down = mix_down
        self.mix_up = mix_up
        self.inject = inject
        scales = weight_scales or (None, None, None)
        self.down_projection = make_projection(mix_down, scales[0], role=role)
        self.up_projection = make_projection(mix_up, scales[1], role=role)
        self.inject_projection = (
            make_projection(inject, scales[2], role=role)
            if inject is not None
            else None
        )
        self.merged_down_inject = None
        if (
            inject is not None
            and hc_mult == 4
            and mix_down.is_cuda
            and torch.version.hip is None
            and mix_down.dtype == inject.dtype == torch.bfloat16
            and mix_down.device == inject.device
        ):
            # Build the read-only projection before any CUDA Graph capture.
            # Padding the output width gives cuBLAS an aligned GEMM shape.
            padding = (-(mix_down.shape[0] + hc_mult)) % 16
            self.merged_down_inject = torch.cat(
                (mix_down, inject, mix_down.new_zeros((padding, hc_hidden))), dim=0
            ).contiguous()

    def _norm(self, hyper_input: torch.Tensor) -> torch.Tensor:
        return grouped_rms_norm(
            hyper_input, self.norm_gamma, self.hidden_size, self.norm_eps
        )

    def _wide_prefill_chunk_rows(self, hyper_input: torch.Tensor) -> int:
        if not (
            hyper_input.is_cuda
            and torch.version.hip is None
            and hyper_input.ndim == 2
            and hyper_input.is_contiguous()
            and self.hc_hidden_size >= _WIDE_PREFILL_MIN_WIDTH
            and self.down_projection is None
            and self.up_projection is None
            and not hyper_input.requires_grad
            and not self._has_forward_hooks()
            and not torch.cuda.is_current_stream_capturing()
        ):
            return 0
        chunk_rows = _gated_residual_chunk_tokens()
        if chunk_rows <= 0 or hyper_input.shape[0] <= chunk_rows:
            return 0
        return chunk_rows

    def forward(
        self, hyper_input: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if hyper_input.shape[-1] != self.hc_hidden_size:
            raise ValueError(
                f"expected {self.hc_hidden_size} gated residual features, got "
                f"{hyper_input.shape[-1]}"
            )
        chunk_rows = (
            self._wide_prefill_chunk_rows(hyper_input)
            if type(self) is GatedResidual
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
        if (
            self.down_projection is not None
            and self.down_projection.use_scaled_mm
            and tuple(self.down_projection.weight.shape) == (320, 10240)
            and 8192 <= hyper_input.numel() // self.hc_hidden_size <= 12288
            and hyper_input.is_cuda
            and torch.version.hip is None
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.norm import (
                try_grouped_rms_norm_with_fp8_scale,
            )

            fused = try_grouped_rms_norm_with_fp8_scale(
                hyper_input, self.norm_gamma, self.hidden_size, self.norm_eps
            )
            if fused is not None:
                normed, scale = fused
                return self._forward_normed(hyper_input, normed, down_input_scale=scale)
        normed = self._norm(hyper_input)

        return self._forward_normed(hyper_input, normed)

    def _has_forward_hooks(self) -> bool:
        module_hooks = torch.nn.modules.module
        return bool(
            self._forward_pre_hooks
            or self._forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_forward_hooks
        )

    def forward_with_injection(
        self,
        hyper_input: torch.Tensor,
        sublayer_out: torch.Tensor,
        inject_weights: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if (
            not self._has_forward_hooks()
            and self.down_projection is not None
            and self.down_projection.use_scaled_mm
            and tuple(self.down_projection.weight.shape) == (320, 10240)
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.prefill_inject_norm import (
                try_inject_grouped_norm,
            )

            fused = try_inject_grouped_norm(
                hyper_input,
                sublayer_out,
                inject_weights,
                self.norm_gamma,
                self.norm_eps,
                inplace=inplace,
            )
            if fused is not None:
                residual, normed, scale = fused
                return self._forward_normed(residual, normed, down_input_scale=scale)
        return self(
            inject_into_residual(
                hyper_input, sublayer_out, inject_weights, inplace=inplace
            )
        )

    def _forward_normed(
        self,
        hyper_input: torch.Tensor,
        normed: torch.Tensor,
        *,
        down_input_scale=None,
        out_mixed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:

        inject_weights = None
        merged = self.merged_down_inject
        if (
            merged is not None
            and normed.is_contiguous()
            and normed.dtype == merged.dtype
            and normed.device == merged.device
            and 1 <= normed.numel() // self.hc_hidden_size <= 32
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.down import (
                down_inject_epilogue,
            )

            mix, inject_weights = down_inject_epilogue(
                F.linear(normed, merged), self.mix_down.shape[0], self.hc_mult
            )
        else:
            down = (
                dense_projection(normed, self.mix_down, self.down_projection)
                if down_input_scale is None
                else self.down_projection(normed, input_scale=down_input_scale)
            )
            fused = None
            if (
                self.inject_projection is not None
                and self.inject_projection.compute_weight is not None
            ):
                from rtp_llm.models_py.triton_kernels.gated_residual.splitk_inject import (
                    try_splitk_down_inject,
                )

                fused = try_splitk_down_inject(
                    normed, self.inject_projection.compute_weight, down
                )
            if (
                fused is None
                and self.hc_mult == 4
                and down.is_cuda
                and torch.version.hip is None
            ):
                from rtp_llm.models_py.triton_kernels.gated_residual.down import (
                    separate_down_inject_epilogue,
                )

                injection = (
                    dense_projection(normed, self.inject, self.inject_projection)
                    if self.inject is not None
                    else None
                )
                fused = separate_down_inject_epilogue(down, injection)
            if fused is None:
                mix = F.silu(down / self.hc_mult)
            else:
                mix, inject_weights = fused
        mixed = None
        up = self.up_projection
        if up is not None and up.bias is None and up.role in ("DECODE", "PDFUSION"):
            from rtp_llm.models_py.triton_kernels.gated_residual.up_mix import (
                try_fp8_up_mix,
            )

            mixed = try_fp8_up_mix(mix, up.weight, up.scale, normed, self.hc_mult)
        if (
            mixed is None
            and up is not None
            and up.bias is None
            and up.role in ("PREFILL", "DECODE", "PDFUSION")
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.prefill_up_mix import (
                try_fp8_prefill_up_mix,
            )

            mixed = try_fp8_prefill_up_mix(
                mix, up.weight, up.scale, normed, self.hc_mult
            )
        if mixed is None:
            mix_logits = dense_projection(mix, self.mix_up, self.up_projection)
            if normed.is_cuda and torch.version.hip is None:
                from rtp_llm.models_py.triton_kernels.gated_residual.mix import (
                    try_fused_mix_reduce,
                )

                mixed = try_fused_mix_reduce(
                    mix_logits, normed, self.hc_mult, out=out_mixed
                )
            if mixed is None:
                branches = (self.hc_mult, self.hidden_size)
                mix = torch.sigmoid(mix_logits)
                mixed = (
                    mix.unflatten(-1, branches) * normed.unflatten(-1, branches)
                ).mean(-2)
                if out_mixed is not None:
                    out_mixed.copy_(mixed)
                    mixed = out_mixed
            del mix_logits

        if self.inject is None:
            return mixed, hyper_input, None
        if inject_weights is None:
            inject_weights = 2 * torch.sigmoid(
                dense_projection(normed, self.inject, self.inject_projection)
                / self.hc_mult
            )
        return mixed, hyper_input, inject_weights
