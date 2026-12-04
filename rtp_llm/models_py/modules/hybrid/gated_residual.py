from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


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
) -> torch.Tensor:
    """Write a sublayer output back into every branch of the residual stream.

    ``hyper_input`` is ``[..., hc_mult * hidden]``, ``sublayer_out`` is
    ``[..., hidden]`` and ``inject_weights`` is ``[..., hc_mult]``.
    """
    if hyper_input.is_cuda and torch.version.hip is None:
        from rtp_llm.models_py.triton_kernels.gated_residual.inject import (
            try_fused_inject,
        )

        result = try_fused_inject(hyper_input, sublayer_out, inject_weights)
        if result is not None:
            return result
    injection = sublayer_out.unsqueeze(-2) * inject_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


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
        if weight_scales is not None and any(s is not None for s in weight_scales):
            raise NotImplementedError("GLM gated residual requires BF16 weights")
        if any(w.dtype != torch.bfloat16 for w in (mix_down, mix_up)):
            # FP32 remains useful for independent CPU numerical references.
            if any(w.dtype != torch.float32 for w in (mix_down, mix_up)):
                raise NotImplementedError(
                    "GLM gated residual requires BF16 or FP32 weights"
                )
        self.role = role
        self._persistent_counters = None
        if mix_down.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.triton_kernels.gated_residual.persistent_mix import (
                get_persistent_counters,
            )

            self._persistent_counters = get_persistent_counters(mix_down.device)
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

    def forward(
        self, hyper_input: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if hyper_input.shape[-1] != self.hc_hidden_size:
            raise ValueError(
                f"expected {self.hc_hidden_size} gated residual features, got "
                f"{hyper_input.shape[-1]}"
            )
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if (
            not self._has_forward_hooks()
            and hyper_input.is_cuda
            and torch.version.hip is None
            and self.hc_mult == 4
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.norm import (
                try_fused_inject_grouped_rms_norm,
            )

            fused = try_fused_inject_grouped_rms_norm(
                hyper_input,
                sublayer_out,
                inject_weights,
                self.norm_gamma,
                self.norm_eps,
            )
            if fused is not None:
                residual, normed = fused
                return self._forward_normed(residual, normed)
        return self(inject_into_residual(hyper_input, sublayer_out, inject_weights))

    def _forward_normed(
        self, hyper_input: torch.Tensor, normed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if not self._has_forward_hooks() and self.role in (None, "DECODE", "PDFUSION"):
            from rtp_llm.models_py.triton_kernels.gated_residual.persistent_mix import (
                try_persistent_hc_mix,
            )

            persisted = try_persistent_hc_mix(
                normed,
                self.mix_down,
                self.mix_up,
                self.hc_mult,
                w_inj=self.inject,
                counters=self._persistent_counters,
            )
            if persisted is not None:
                mixed, inject_weights = persisted
                return mixed, hyper_input, inject_weights

        inject_weights = None
        merged = self.merged_down_inject
        if (
            merged is not None
            and normed.is_contiguous()
            and normed.dtype == merged.dtype
            and normed.device == merged.device
            and 1 <= normed.numel() // self.hc_hidden_size <= 512
        ):
            from rtp_llm.models_py.triton_kernels.gated_residual.down import (
                down_inject_epilogue,
            )

            mix, inject_weights = down_inject_epilogue(
                F.linear(normed, merged), self.mix_down.shape[0], self.hc_mult
            )
        else:
            down = F.linear(normed, self.mix_down)
            fused = None
            if self.hc_mult == 4 and down.is_cuda and torch.version.hip is None:
                from rtp_llm.models_py.triton_kernels.gated_residual.down import (
                    separate_down_inject_epilogue,
                )

                injection = (
                    F.linear(normed, self.inject) if self.inject is not None else None
                )
                fused = separate_down_inject_epilogue(down, injection)
            if fused is None:
                mix = F.silu(down / self.hc_mult)
            else:
                mix, inject_weights = fused
        mix_logits = F.linear(mix, self.mix_up)
        mixed = None
        if normed.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.triton_kernels.gated_residual.mix import (
                try_fused_mix_reduce,
            )

            mixed = try_fused_mix_reduce(mix_logits, normed, self.hc_mult)
        if mixed is None:
            branches = (self.hc_mult, self.hidden_size)
            mix = torch.sigmoid(mix_logits)
            mixed = (mix.unflatten(-1, branches) * normed.unflatten(-1, branches)).mean(
                -2
            )
        if self.inject is None:
            return mixed, hyper_input, None
        if inject_weights is None:
            inject_weights = 2 * torch.sigmoid(
                F.linear(normed, self.inject) / self.hc_mult
            )
        return mixed, hyper_input, inject_weights
