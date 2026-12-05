from typing import Dict, Optional

import torch
import torch.nn as nn

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.ops import AttentionConfigs, HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W

device_type = get_device_type()
if device_type == DeviceType.ROCm:
    from rtp_llm.models_py.modules.base.rocm.norm import FusedQKRMSNorm
else:
    from rtp_llm.models_py.modules.base.cuda.norm import FusedQKRMSNorm


class CausalAttention(nn.Module):

    def __init__(
        self,
        attn_config: AttentionConfigs,
        parallelism_config: ParallelismConfig,
        weights: Dict[str, torch.Tensor],
        layernorm_eps: float,
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
        layer_idx: int = 0,
        linear_factory=None,
    ):
        super().__init__()
        self.linear_factory = linear_factory or LinearFactory
        self.layer_idx = layer_idx
        self.parallelism_config = parallelism_config
        self.tp_size = parallelism_config.get_attn_tp_size()
        self.head_num = attn_config.head_num
        self.num_key_value_groups = attn_config.head_num // attn_config.kv_head_num
        self.head_dim = attn_config.size_per_head
        self.q_size = attn_config.head_num * self.head_dim

        self.qkv_proj = self.linear_factory.create_linear_from_weights(
            weights,
            W.attn_qkv_w,
            W.attn_qkv_s,
            W.attn_qkv_b,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
            weight_scale_2_key=W.attn_qkv_s2,
            input_scale_key=W.attn_qkv_i_s,
        )
        self.o_proj = self.linear_factory.create_linear_from_weights(
            weights,
            W.attn_o_w,
            W.attn_o_s,
            W.attn_o_b,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
            weight_scale_2_key=W.attn_o_s2,
            input_scale_key=W.attn_o_i_s,
        )
        self.cache_scale_len = 1024
        self.o_proj.maybe_cache_quant_scale(self.cache_scale_len)
        self.qk_fuse_norm = None
        if W.q_ln_gamma in weights and W.k_ln_gamma in weights:
            self.qk_fuse_norm = FusedQKRMSNorm(
                weights[W.q_ln_gamma],
                weights[W.k_ln_gamma],
                attn_config.head_num,
                attn_config.kv_head_num,
                attn_config.size_per_head,
                layernorm_eps,
            )

    def _tp_all_reduce(self, output: torch.Tensor) -> torch.Tensor:
        try:
            reduce = self.tp_all_reduce
        except AttributeError:
            reduce = all_reduce
        return reduce(output, group=Group.TP)

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_output = self._attention_output(hidden_states, fmha_impl, kv_cache, gate)
        output = self.o_proj(attn_output)
        if self.tp_size > 1:
            output = self._tp_all_reduce(output)
        return output

    def forward_without_output_bias(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        gate: Optional[torch.Tensor] = None,
        quantized_hidden_states: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        output_rows: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_output = self._attention_output(
            hidden_states, fmha_impl, kv_cache, gate, quantized_hidden_states
        )
        if output_rows is not None:
            # Attention still consumes every key/value. Each following operation
            # in the last encoder layer is independent across token rows.
            attn_output = attn_output.index_select(0, output_rows)
        if self.tp_size > 1 or not self.o_proj.supports_deferred_bias:
            output = self.o_proj(attn_output)
            if self.tp_size > 1:
                output = self._tp_all_reduce(output)
            return output, None
        output = self.o_proj.forward_without_bias(attn_output)
        return output, self.o_proj.bias

    def _attention_output(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache],
        gate: Optional[torch.Tensor],
        quantized_hidden_states: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        if (
            quantized_hidden_states is not None
            and self.qkv_proj.supports_prequantized_activation
        ):
            qkv = self.qkv_proj.forward_quantized(
                *quantized_hidden_states, apply_bias=True
            )
        else:
            qkv = self.qkv_proj(hidden_states)
        if self.qk_fuse_norm is not None:
            qkv = self.qk_fuse_norm(qkv)
        attn_output = fmha_impl.forward(qkv, kv_cache, self.layer_idx)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if gate is not None:
            attn_output = attn_output * torch.sigmoid(gate)
        return attn_output
