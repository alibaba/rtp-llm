"""Dense and shared-expert MLP used by DeepSeek newloader models."""

from typing import Optional

import torch

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.layers.activation import silu_and_mul
from rtp_llm.models_py.layers.groupwise_ffn import merged_ffn_linear, row_ffn_linear
from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.quant_methods.base import QuantizationConfig


class DeepSeekV32MLP(RtpModule):
    """SiLU-gated MLP with TP-safe FP8 padding and reduction semantics."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        tp_size: int = 1,
        tp_rank: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        params_dtype: torch.dtype = torch.bfloat16,
        reduce_output: bool = True,
        prefix: str = "mlp",
    ):
        super().__init__()
        self.intermediate_size = intermediate_size
        self.act_fn = None
        if get_device_type() != DeviceType.Cpu:
            from rtp_llm.models_py.modules.base import FusedSiluAndMul

            self.act_fn = FusedSiluAndMul()
        self.gate_up_proj = merged_ffn_linear(
            input_size=hidden_size,
            output_size=2 * intermediate_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            bias=False,
            shard_names=["gate_proj", "up_proj"],
            params_dtype=params_dtype,
        )
        self.down_proj = row_ffn_linear(
            input_size=intermediate_size,
            output_size=hidden_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
            bias=False,
            reduce_output=reduce_output,
            params_dtype=params_dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        # CPU checkpoint regression must not initialize a CUDA stream. Preserve
        # the existing fused activation unchanged for real CUDA/ROCm execution.
        if gate_up.is_cuda and self.act_fn is None:
            from rtp_llm.models_py.modules.base import FusedSiluAndMul

            self.act_fn = FusedSiluAndMul()
        activated = self.act_fn(gate_up) if gate_up.is_cuda else silu_and_mul(gate_up)
        return self.down_proj(activated)
