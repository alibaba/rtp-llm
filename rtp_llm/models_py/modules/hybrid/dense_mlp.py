"""Unified dense MLP implementation supporting multiple activation types."""

import functools
import json
import os
from typing import Dict, Optional, Tuple, Type

import torch
from torch import nn

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.modules.base import FusedSiluAndMul
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.ops import ActivationType, HWKernelConfig, ParallelismConfig
from rtp_llm.utils.model_weight import W

# CUDA-only fused silu_and_mul + per-token-group fp8 quant. Activated when
# down_proj is CudaFp8GEMMLinear with UE8M0 scales — saves one launch
# (silu_and_mul) and one launch (per_token_group_quant_8bit) per forward.
_DEVICE_TYPE = get_device_type()
if _DEVICE_TYPE == DeviceType.Cuda:
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
        CudaFp8GEMMLinear,
    )
    from rtp_llm.models_py.triton_kernels.common.activation import (
        silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd,
    )
else:
    CudaFp8GEMMLinear = None  # type: ignore

_ACTIVATION_FUNC_MAP: Dict[ActivationType, Type[nn.Module]] = {
    ActivationType.Swiglu: FusedSiluAndMul,
    ActivationType.Gelu: nn.GELU,
}

_GATED_ACTIVATION_TYPE_LIST = [ActivationType.Swiglu]


@functools.lru_cache(maxsize=32)
def _read_nvfp4_hadamard_metadata(
    ckpt_path: str,
) -> Tuple[Optional[int], Optional[Tuple[str, ...]]]:
    config_path = os.path.join(ckpt_path, "config.json")
    if not os.path.isfile(config_path):
        return None, None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_json = json.load(f)
    except (OSError, ValueError):
        return None, None

    qcfg = config_json.get("quantization_config")
    if not isinstance(qcfg, dict):
        text_cfg = config_json.get("text_config")
        if isinstance(text_cfg, dict):
            qcfg = text_cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        return None, None

    block_size = qcfg.get("nvfp4_hadamard_block_size")
    modules = qcfg.get("nvfp4_hadamard_modules")
    norm_modules = (
        tuple(str(m) for m in modules) if isinstance(modules, (list, tuple)) else None
    )
    return block_size, norm_modules


def hydrate_nvfp4_hadamard_config(
    quant_config: object, ckpt_path: Optional[str]
) -> None:
    """Populate optional NVFP4 Hadamard metadata from checkpoint config.json onto quant_config."""
    if quant_config is None or not ckpt_path:
        return
    get_method = getattr(quant_config, "get_method", None)
    if callable(get_method) and get_method() != "modelopt_fp4":
        return
    if (
        getattr(quant_config, "nvfp4_hadamard_block_size", None) is not None
        and getattr(quant_config, "nvfp4_hadamard_modules", None) is not None
    ):
        return
    block_size, modules = _read_nvfp4_hadamard_metadata(ckpt_path)
    if (
        getattr(quant_config, "nvfp4_hadamard_block_size", None) is None
        and block_size is not None
    ):
        setattr(quant_config, "nvfp4_hadamard_block_size", block_size)
    if (
        getattr(quant_config, "nvfp4_hadamard_modules", None) is None
        and modules is not None
    ):
        setattr(quant_config, "nvfp4_hadamard_modules", modules)


def resolve_nvfp4_hadamard_16(quant_config: object, module_role: str) -> bool:
    """Return True when quant_config enables H_16 rotation for the given MLP module role."""
    if quant_config is None:
        return False
    get_method = getattr(quant_config, "get_method", None)
    if callable(get_method) and get_method() != "modelopt_fp4":
        return False
    block_size = getattr(quant_config, "nvfp4_hadamard_block_size", None)
    if block_size is None or block_size is False or block_size == 0:
        return False
    if int(block_size) != 16:
        raise ValueError(
            f"Unsupported nvfp4_hadamard_block_size={block_size!r}; only 16 is supported"
        )
    modules = getattr(quant_config, "nvfp4_hadamard_modules", None)
    if modules is None:
        return module_role in ("gate_up", "down_proj")
    normalized = [str(m).strip().lower() for m in modules if str(m).strip()]
    if module_role == "gate_up":
        return any(
            t in ("mlp", "*mlp*")
            or "gate_up" in t
            or "gate_proj" in t
            or "up_proj" in t
            for t in normalized
        )
    if module_role == "down_proj":
        return any(t in ("mlp", "*mlp*") or "down_proj" in t for t in normalized)
    return False


class DenseMLP(nn.Module):
    """
    Unified DenseMLP implementation supporting both SiGLU and GELU activations.

    - For SiGLU (Swiglu): Uses gate_up_proj + fused silu_and_mul + down_proj
    - For GELU (Gelu): Uses intermediate_proj + GELU activation + output_proj
    """

    def __init__(
        self,
        activation_type: ActivationType,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        quant_config: object,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        linear_factory=None,
    ):
        super().__init__()
        self.linear_factory = linear_factory or LinearFactory

        self.activation_type = activation_type
        self.parallelism_config = parallelism_config
        if self.activation_type not in _ACTIVATION_FUNC_MAP:
            raise ValueError(f"Unsupported activation type: {activation_type}")
        self.act_fn = _ACTIVATION_FUNC_MAP[activation_type]()
        self.is_gated = activation_type in _GATED_ACTIVATION_TYPE_LIST

        if self.is_gated:
            if W.ffn_w13 not in weights:
                self.up_proj = self.linear_factory.create_merged_linear(
                    weights,
                    weight_keys=[W.ffn_w1, W.ffn_w3],
                    scale_keys=[W.ffn_s1, W.ffn_s3],
                    bias_keys=[W.ffn_b1, W.ffn_b3],
                    quant_config=quant_config,
                    dim=-1,
                    hw_kernel_config=hw_kernel_config,
                    scale2_keys=[W.ffn_w1_s2, W.ffn_w3_s2],
                    input_scale_keys=[W.ffn_w1_i_s, W.ffn_w3_i_s],
                )
            else:
                self.up_proj = self.linear_factory.create_linear_from_weights(
                    weights,
                    W.ffn_w13,
                    W.ffn_s13,
                    W.ffn_b13,
                    quant_config=quant_config,
                    hw_kernel_config=hw_kernel_config,
                    weight_scale_2_key=W.ffn_w13_s2,
                    input_scale_key=W.ffn_w13_i_s,
                )

        else:
            self.up_proj = self.linear_factory.create_linear_from_weights(
                weights,
                W.ffn_w3,
                W.ffn_s3,
                W.ffn_b3,
                quant_config=quant_config,
                hw_kernel_config=hw_kernel_config,
                weight_scale_2_key=W.ffn_w3_s2,
                input_scale_key=W.ffn_w3_i_s,
            )

        self.down_proj = self.linear_factory.create_linear_from_weights(
            weights,
            W.ffn_w2,
            W.ffn_s2,
            W.ffn_b2,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
            weight_scale_2_key=W.ffn_w2_s2,
            input_scale_key=W.ffn_w2_i_s,
        )

        from rtp_llm.models_py.utils.fuse_config import fuse_kernels_enabled

        self._fuse_kernels_enabled = fuse_kernels_enabled(hw_kernel_config)
        self._fuse_silu_quant = (
            self._fuse_kernels_enabled
            and self.is_gated
            and CudaFp8GEMMLinear is not None
            and isinstance(self.down_proj, CudaFp8GEMMLinear)
            and (self.down_proj.K % 128 == 0)
        )

        self._gate_up_hadamard_16 = hasattr(
            self.up_proj, "hadamard_16"
        ) and resolve_nvfp4_hadamard_16(quant_config, "gate_up")
        self._down_hadamard_16 = hasattr(
            self.down_proj, "hadamard_16"
        ) and resolve_nvfp4_hadamard_16(quant_config, "down_proj")
        if self._gate_up_hadamard_16 and hasattr(self.up_proj, "set_hadamard_16"):
            self.up_proj.set_hadamard_16(True)
        if self._down_hadamard_16 and hasattr(self.down_proj, "set_hadamard_16"):
            self.down_proj.set_hadamard_16(True)

    @property
    def nvfp4_hadamard_16(self) -> bool:
        return self._gate_up_hadamard_16

    @property
    def accepts_fp8_input(self) -> bool:
        return CudaFp8GEMMLinear is not None and isinstance(
            self.up_proj, CudaFp8GEMMLinear
        )

    def _finish_forward(
        self, up: torch.Tensor, skip_allreduce: bool = False
    ) -> torch.Tensor:
        output = None
        if (
            getattr(self, "_fuse_kernels_enabled", False)
            and self.is_gated
            and getattr(self.down_proj, "supports_fused_silu_quant", False)
        ):
            output = self.down_proj.forward_silu_and_mul_quantized(up)
        if output is not None:
            pass
        elif self._fuse_silu_quant and up.dim() == 2:
            scale_ue8m0 = self.down_proj.scale_ue8m0
            fp8_out, scale_out = (
                silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd(
                    up.contiguous(),
                    quant_group_size=128,
                    scale_ue8m0=scale_ue8m0,
                )
            )
            output = self.down_proj(fp8_out, input_scales=scale_out)
        else:
            activated = self.act_fn(up)
            output = self.down_proj(activated)
        ffn_tp_size = self.parallelism_config.get_ffn_tp_size()
        if not skip_allreduce and ffn_tp_size > 1:
            output = all_reduce(output, group=Group.TP)
        return output

    def _up_proj_supports_quantized(self, method_name: str, m: int, k: int) -> bool:
        if not self.is_gated and self.activation_type == ActivationType.Gelu:
            return False
        supports_fn = getattr(self.up_proj, method_name, None)
        return bool(callable(supports_fn) and supports_fn(m, k))

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return self._up_proj_supports_quantized(
            "supports_forward_quantized_ue8m0", m, k
        )

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return self._up_proj_supports_quantized(
            "supports_forward_quantized_fp32", m, k
        )

    def supports_forward_quantized_nvfp4(self, m: int, k: int) -> bool:
        return self._up_proj_supports_quantized(
            "supports_forward_quantized_nvfp4", m, k
        )

    @property
    def nvfp4_input_global_scale(self) -> Optional[torch.Tensor]:
        return getattr(self.up_proj, "input_scale_inv", None)

    def forward_quantized_input(
        self,
        x_fp8: torch.Tensor,
        x_scales: torch.Tensor,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        """Run DenseMLP from caller-quantized UE8M0 FP8 or NVFP4 input and scales."""
        up = self.up_proj.forward_quantized(x_fp8, x_scales)
        return self._finish_forward(up, skip_allreduce=skip_allreduce)

    def forward(
        self,
        x: torch.Tensor,
        skip_allreduce: bool = False,
        *,
        x_fp8: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.is_gated and self.activation_type == ActivationType.Gelu:
            activated = self.up_proj.forward_with_bias_gelu(x)
            output = self.down_proj(activated)
            ffn_tp_size = self.parallelism_config.get_ffn_tp_size()
            if not skip_allreduce and ffn_tp_size > 1:
                output = all_reduce(output, group=Group.TP)
            return output
        if x_fp8 is not None and x_scale is not None and self.accepts_fp8_input:
            up = self.up_proj(x_fp8, input_scales=x_scale)
        else:
            up = self.up_proj(x)
        return self._finish_forward(up, skip_allreduce=skip_allreduce)
