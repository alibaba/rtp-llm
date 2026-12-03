from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as module_hooks

from rtp_llm.models_py.modules.base.common.fp8_linear import (
    dense_projection,
    make_projection,
)
from rtp_llm.models_py.utils.device_capability import cached_device_capability

try:
    from rtp_llm.models_py.modules.qwen4_exp.tp2_ar_hc_fused import (
        DeferredTp2Sublayer,
    )
except ImportError:
    DeferredTp2Sublayer = ()

try:
    from rtp_llm.models_py.triton_kernels.gated_residual import (
        down as _hc_down,
        inject as _hc_inject,
        mix as _hc_mix,
        norm as _hc_norm,
        prefill_inject_norm as _hc_prefill_inject_norm,
        prefill_up_mix as _hc_prefill_up_mix,
        splitk_inject as _hc_splitk_inject,
        up_mix as _hc_up_mix,
    )
except ImportError:
    _hc_down = None
    _hc_inject = None
    _hc_mix = None
    _hc_norm = None
    _hc_prefill_inject_norm = None
    _hc_prefill_up_mix = None
    _hc_splitk_inject = None
    _hc_up_mix = None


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
    if _hc_norm is not None and x.is_cuda and torch.version.hip is None:
        result = _hc_norm.try_grouped_rms_norm(x, gamma, group_size, eps)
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
    if not isinstance(sublayer_out, torch.Tensor) and isinstance(
        sublayer_out, DeferredTp2Sublayer
    ):
        fused = sublayer_out.workspace.try_inject_only(
            hyper_input, sublayer_out, inject_weights
        )
        if fused is not None:
            return fused
        sublayer_out = sublayer_out.materialize()
    if _hc_inject is not None and hyper_input.is_cuda and torch.version.hip is None:
        result = _hc_inject.try_fused_inject(hyper_input, sublayer_out, inject_weights)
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
        scales = weight_scales or (None, None, None)
        self.down_projection = make_projection(mix_down, scales[0], role=role)
        self.up_projection = make_projection(mix_up, scales[1], role=role)
        self.bf16_fp8_up = None
        if (
            self.up_projection is not None
            and self.up_projection.use_scaled_mm
            and self.up_projection.bias is None
            and tuple(mix_up.shape) == (10240, 320)
            and mix_up.dtype == torch.float8_e4m3fn
            and mix_up.is_cuda
            and torch.version.hip is None
            and cached_device_capability(mix_up.device) == (9, 0)
        ):
            # Prepare before graph capture; preserve the original FP8 weight.
            self.bf16_fp8_up = (
                self.up_projection.weight.float() * self.up_projection.scale
            ).to(torch.bfloat16).contiguous()
            # A live update cannot refresh this precomputed graph input safely.
            mix_up._rtp_requires_restart_for_update = True
            scales[1]._rtp_requires_restart_for_update = True
        self.inject_projection = (
            make_projection(inject, scales[2], role=role)
            if inject is not None
            else None
        )
        self._persistent_counters = None
        if mix_down.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.triton_kernels.gated_residual.persistent_mix import (
                get_persistent_counters,
            )

            self._persistent_counters = get_persistent_counters(mix_down.device)
        self.merged_down_inject = None
        self.bf16_fp8_down_inject = None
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

        # This path changes the down projection's numerical rounding.
        # Build the dequantized copy once during model initialization, never
        # during forward or CUDA Graph replay; unsupported cases fall back.
        if (
            inject is not None
            and hc_mult == 4
            and self.down_projection is not None
            and self.down_projection.use_scaled_mm
            and mix_down.dtype == torch.float8_e4m3fn
            and tuple(mix_down.shape) == (320, 10240)
            and mix_down.is_cuda
            and torch.version.hip is None
            and cached_device_capability(mix_down.device) == (9, 0)
        ):
            inject_bf16 = (
                self.inject_projection.compute_weight
                if self.inject_projection is not None
                else inject
            )
            if (
                inject_bf16 is not None
                and inject_bf16.dtype == torch.bfloat16
                and inject_bf16.device == mix_down.device
            ):
                down_bf16 = (
                    self.down_projection.weight.float() * self.down_projection.scale
                ).to(torch.bfloat16)
                padding = (-(down_bf16.shape[0] + hc_mult)) % 16
                self.bf16_fp8_down_inject = torch.cat(
                    (down_bf16, inject_bf16, down_bf16.new_zeros((padding, hc_hidden))),
                    dim=0,
                ).contiguous()
                for source in (mix_down, scales[0], inject, scales[2]):
                    if source is not None:
                        source._rtp_requires_restart_for_update = True

    def _use_bf16_down_inject(self, x: torch.Tensor) -> bool:
        """Select the prebuilt BF16 projection when its input is supported."""
        merged = self.bf16_fp8_down_inject
        return (
            merged is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.device == merged.device
            and 1 <= x.numel() // self.hc_hidden_size <= 32768
        )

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
        if (
            self.down_projection is not None
            and self.down_projection.use_scaled_mm
            and tuple(self.down_projection.weight.shape) == (320, 10240)
            and not self._use_bf16_down_inject(hyper_input)
            and 1 <= hyper_input.numel() // self.hc_hidden_size <= 32768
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        fp8_down = (
            self.down_projection is not None
            and self.down_projection.use_scaled_mm
            and tuple(self.down_projection.weight.shape) == (320, 10240)
        )
        rows = hyper_input.numel() // self.hc_hidden_size
        if not isinstance(sublayer_out, torch.Tensor) and isinstance(
            sublayer_out, DeferredTp2Sublayer
        ):
            bf16_only = (
                self.down_projection is None
                and self.merged_down_inject is not None
            )
            if (fp8_down or bf16_only) and not (
                self._forward_pre_hooks
                or self._forward_hooks
                or module_hooks._global_forward_pre_hooks
                or module_hooks._global_forward_hooks
            ):
                collect_scale = (
                    fp8_down
                    and rows <= 32768
                    and not self._use_bf16_down_inject(hyper_input)
                )
                fused = sublayer_out.workspace.try_inject_grouped_norm(
                    hyper_input,
                    sublayer_out,
                    inject_weights,
                    self.norm_gamma,
                    self.norm_eps,
                    collect_scale=collect_scale,
                )
                if fused is not None:
                    residual, normed, scale = fused
                    return self._forward_normed(
                        residual, normed, down_input_scale=scale
                    )
            sublayer_out = sublayer_out.materialize()
        bf16_candidate = (
            (
                (self.hc_hidden_size == 10240 and 4096 <= rows <= 32768)
                or (
                    self.down_projection is None
                    and self.merged_down_inject is not None
                )
            )
            and hyper_input.is_cuda
            and torch.version.hip is None
            and cached_device_capability(hyper_input.device) == (9, 0)
        )
        if (
            _hc_prefill_inject_norm is not None
            and not self._has_forward_hooks()
            and (fp8_down or bf16_candidate)
        ):
            collect_scale = (
                fp8_down
                and rows <= 32768
                and not self._use_bf16_down_inject(hyper_input)
                and not self._can_use_persistent_mix(hyper_input)
            )
            fused = _hc_prefill_inject_norm.try_inject_grouped_norm(
                hyper_input,
                sublayer_out,
                inject_weights,
                self.norm_gamma,
                self.norm_eps,
                collect_scale=collect_scale,
            )
            if fused is not None:
                residual, normed, scale = fused
                return self._forward_normed(residual, normed, down_input_scale=scale)
        return self(inject_into_residual(hyper_input, sublayer_out, inject_weights))

    def _persistent_mix_inputs(self):
        down_p = self.down_projection
        up_p = self.up_projection
        inj_p = self.inject_projection
        if (down_p is not None and down_p.bias is not None) or (
            up_p is not None and up_p.bias is not None
        ):
            return None
        if self.inject is not None and inj_p is not None and inj_p.bias is not None:
            return None
        for proj in (down_p, up_p, inj_p):
            if proj is not None and proj.role not in (
                None,
                "DECODE",
                "PDFUSION",
            ):
                return None
        w_down = (
            self.mix_down
            if down_p is None
            else (
                down_p.compute_weight
                if down_p.compute_weight is not None
                else down_p.weight
            )
        )
        s_down = (
            None
            if (down_p is None or down_p.compute_weight is not None)
            else down_p.scale
        )
        w_up = (
            self.mix_up
            if up_p is None
            else (
                up_p.compute_weight if up_p.compute_weight is not None else up_p.weight
            )
        )
        s_up = (
            None if (up_p is None or up_p.compute_weight is not None) else up_p.scale
        )
        if self.inject is None:
            w_inj = None
        elif inj_p is None:
            w_inj = self.inject
        else:
            w_inj = inj_p.compute_weight
        return w_down, s_down, w_up, s_up, w_inj

    def _can_use_persistent_mix(self, x: torch.Tensor) -> bool:
        # SM90 uses fused down/inject + mix-reduce/FP8-prequant kernels below.
        if x.is_cuda and cached_device_capability(x.device) == (9, 0):
            return False
        if self._has_forward_hooks():
            return False
        for proj in (self.down_projection, self.up_projection, self.inject_projection):
            if proj is not None and (proj._forward_pre_hooks or proj._forward_hooks):
                return False
        inputs = self._persistent_mix_inputs()
        if inputs is None:
            return False
        w_down, s_down, w_up, s_up, w_inj = inputs
        from rtp_llm.models_py.triton_kernels.gated_residual.persistent_mix import (
            can_use_persistent_hc_mix,
        )

        return can_use_persistent_hc_mix(
            x,
            w_down,
            w_up,
            self.hc_mult,
            scale_down=s_down,
            scale_up=s_up,
            w_inj=w_inj,
        )

    def _forward_normed(
        self, hyper_input: torch.Tensor, normed: torch.Tensor, *, down_input_scale=None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if (
            not (normed.is_cuda and cached_device_capability(normed.device) == (9, 0))
            and not self._has_forward_hooks()
        ):
            hooked = any(
                proj is not None and (proj._forward_pre_hooks or proj._forward_hooks)
                for proj in (
                    self.down_projection,
                    self.up_projection,
                    self.inject_projection,
                )
            )
            if not hooked:
                inputs = self._persistent_mix_inputs()
                if inputs is not None:
                    from rtp_llm.models_py.triton_kernels.gated_residual.persistent_mix import (
                        try_persistent_hc_mix,
                    )

                    w_down, s_down, w_up, s_up, w_inj = inputs
                    persisted = try_persistent_hc_mix(
                        normed,
                        w_down,
                        w_up,
                        self.hc_mult,
                        scale_down=s_down,
                        scale_up=s_up,
                        w_inj=w_inj,
                        counters=self._persistent_counters,
                    )
                    if persisted is not None:
                        mixed, inject_weights = persisted
                        return mixed, hyper_input, inject_weights

        inject_weights = None
        bf16_fp8_candidate = self._use_bf16_down_inject(normed)
        merged = self.bf16_fp8_down_inject if bf16_fp8_candidate else self.merged_down_inject
        rows = normed.numel() // self.hc_hidden_size
        bf16_up = self.bf16_fp8_up
        # On SM90, cuBLASLt picks a slow split-K kernel with an explicit Memset
        # for BF16 (M=8, 320) @ (320, 10240), whereas M=9 picks the fast
        # non-split-K 192x16 tile with zero Memset. Pad one zero row directly in
        # the preceding epilogue kernel and slice back to 8 rows after F.linear.
        pad_up_m8 = (
            bf16_up is not None
            and normed.ndim == 2
            and rows == 8
            and self.mix_down.shape[0] == 320
            and self.hc_hidden_size == 10240
            and normed.dtype == torch.bfloat16
            and normed.device == bf16_up.device
            and cached_device_capability(normed.device) == (9, 0)
        )
        # Wide BF16 inputs use separate projections to preserve the model's
        # down/inject rounding.
        if (
            _hc_down is not None
            and merged is not None
            and normed.is_contiguous()
            and normed.dtype == merged.dtype
            and normed.device == merged.device
            and (1 <= rows <= 32 or bf16_fp8_candidate)
        ):
            mix, inject_weights = _hc_down.down_inject_epilogue(
                F.linear(normed, merged),
                self.mix_down.shape[0],
                self.hc_mult,
                pad_rows=1 if pad_up_m8 else 0,
            )
        else:
            down = (
                dense_projection(normed, self.mix_down, self.down_projection)
                if down_input_scale is None
                else self.down_projection(normed, input_scale=down_input_scale)
            )
            fused = None
            inject_weight = (
                self.inject_projection.compute_weight
                if self.inject_projection is not None
                else self.inject
            )
            if _hc_splitk_inject is not None and inject_weight is not None:
                fused = _hc_splitk_inject.try_splitk_down_inject(
                    normed, inject_weight, down
                )
            if (
                fused is None
                and _hc_down is not None
                and self.hc_mult == 4
                and down.is_cuda
                and torch.version.hip is None
            ):
                injection = (
                    dense_projection(normed, self.inject, self.inject_projection)
                    if self.inject is not None
                    else None
                )
                fused = _hc_down.separate_down_inject_epilogue(
                    down, injection, pad_rows=1 if pad_up_m8 else 0
                )
            if fused is None:
                mix = F.silu(down / self.hc_mult)
            else:
                mix, inject_weights = fused
        mixed = None
        up = self.up_projection
        use_bf16_up = (
            bf16_up is not None
            and mix.dtype == torch.bfloat16
            and mix.device == bf16_up.device
        )
        if (
            mixed is None
            and _hc_up_mix is not None
            and not use_bf16_up
            and up is not None
            and up.bias is None
            and up.role in ("DECODE", "PDFUSION")
        ):
            mixed = _hc_up_mix.try_fp8_up_mix(
                mix, up.weight, up.scale, normed, self.hc_mult
            )
        if (
            mixed is None
            and _hc_prefill_up_mix is not None
            and not use_bf16_up
            and up is not None
            and up.bias is None
            and up.role in ("PREFILL", "DECODE", "PDFUSION")
        ):
            mixed = _hc_prefill_up_mix.try_fp8_prefill_up_mix(
                mix, up.weight, up.scale, normed, self.hc_mult
            )
        if mixed is None:
            if use_bf16_up:
                mix_logits = F.linear(mix, bf16_up)
                if pad_up_m8 and mix_logits.shape[0] != rows:
                    mix_logits = mix_logits[:rows]
            else:
                mix_logits = dense_projection(mix, self.mix_up, self.up_projection)
            if _hc_mix is not None and normed.is_cuda and torch.version.hip is None:
                fp8_req = _hc_mix._mix_reduce_fp8_request.get()
                if fp8_req is not None and _hc_mix.is_fp8_supported(
                    mix_logits, normed, self.hc_mult
                ):
                    bundle = _hc_mix.fused_mix_reduce_fp8(
                        mix_logits, normed, self.hc_mult, mode=fp8_req.mode
                    )
                    fp8_req.result = bundle
                    mixed = bundle.x
                else:
                    mixed = _hc_mix.try_fused_mix_reduce(
                        mix_logits, normed, self.hc_mult
                    )
            if mixed is None:
                branches = (self.hc_mult, self.hidden_size)
                mix = torch.sigmoid(mix_logits)
                mixed = (
                    mix.unflatten(-1, branches) * normed.unflatten(-1, branches)
                ).mean(-2)

        if self.inject is None:
            return mixed, hyper_input, None
        if inject_weights is None:
            inject_weights = 2 * torch.sigmoid(
                dense_projection(normed, self.inject, self.inject_projection)
                / self.hc_mult
            )
        return mixed, hyper_input, inject_weights
