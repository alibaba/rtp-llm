"""Block-FP8 expert computation preserving checkpoint FP32 scales.

Dispatch and shared experts belong to the caller. Routing IDs are global; this
kernel computes only the local expert interval and returns its partial sum.
"""

import torch
import triton

from rtp_llm.models_py.triton_kernels.common.glm54_fp8_linear import (
    _quantize_source_fp32_groups,
)


class Glm54SourceFp32MoeKernel:
    def __init__(
        self,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        *,
        num_experts: int,
        top_k: int,
        expert_offset: int,
        w13_layout: str,
    ):
        if w13.ndim != 3 or w2.ndim != 3:
            raise ValueError("FP8 expert weights must have shape [E, N, K]")
        local, twice_inter, hidden = w13.shape
        inter = twice_inter // 2
        if (
            local <= 0
            or twice_inter != 2 * inter
            or hidden % 128
            or inter % 128
            or hidden < 256
            or inter < 256
            or w2.shape != (local, hidden, inter)
            or not 0 < top_k < num_experts
            or not 0 <= expert_offset <= num_experts - local
        ):
            raise ValueError("Invalid block-FP8 expert geometry or expert interval")
        if w13_layout not in ("up_gate", "gate_up"):
            raise ValueError(f"Unsupported expert projection order: {w13_layout}")
        for weight, scale in ((w13, s13), (w2, s2)):
            if (
                weight.dtype != torch.float8_e4m3fn
                or scale.dtype != torch.float32
                or weight.device.type != "cuda"
                or weight.device != w13.device
                or scale.device != weight.device
                or scale.shape
                != (weight.shape[0], weight.shape[1] // 128, weight.shape[2] // 128)
            ):
                raise ValueError(
                    "Expected CUDA E4M3 weights and original FP32 128x128 block scales"
                )
        if torch.cuda.get_device_capability(w13.device) != (10, 3):
            raise ValueError("GLM5.4 source-scale MoE is validated on SM103 only")
        if w13_layout == "gate_up":
            # Byte views avoid unsupported FP8 cat kernels in older torch.
            w13 = torch.cat(
                (w13[:, inter:].view(torch.uint8), w13[:, :inter].view(torch.uint8)),
                dim=1,
            ).view(w13.dtype)
            s13 = torch.cat((s13[:, inter // 128 :], s13[:, : inter // 128]), dim=1)
        self.w13, self.s13 = w13.contiguous(), s13.contiguous()
        self.w2, self.s2 = w2.contiguous(), s2.contiguous()
        self.hidden, self.inter = hidden, inter
        self.num_experts, self.top_k = num_experts, top_k
        self.expert_offset, self.local_experts = expert_offset, local
        from flashinfer.fused_moe import (
            Fp8QuantizationType,
            trtllm_fp8_block_scale_routed_moe,
        )
        from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module
        from flashinfer.tllm_enums import RoutingMethodType

        # Compile before any dispatch collective, never between dispatch/combine.
        get_trtllm_moe_sm100_module()
        self._run = trtllm_fp8_block_scale_routed_moe
        self._quant_type = Fp8QuantizationType.DeepSeekFp8
        self._routing_method = int(RoutingMethodType.TopK)

    def __call__(self, x, topk_ids, topk_weights):
        if x.ndim != 2:
            raise ValueError("Expected a rank-2 MoE input tensor")
        rows = x.shape[0]
        if (
            x.ndim != 2
            or x.shape[1] != self.hidden
            or x.dtype != torch.bfloat16
            or x.device != self.w13.device
            or not x.is_contiguous()
            or topk_ids.shape != (rows, self.top_k)
            or topk_weights.shape != topk_ids.shape
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_weights.dtype != torch.float32
            or topk_ids.device != x.device
            or topk_weights.device != x.device
        ):
            raise ValueError(
                "Expected contiguous BF16 input and matching global routing tensors"
            )
        if rows == 0:
            return torch.empty_like(x)
        quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scales = torch.empty(
            (rows, self.hidden // 128), device=x.device, dtype=torch.float32
        )
        groups = scales.numel()
        _quantize_source_fp32_groups[(triton.cdiv(groups, 4),)](
            x,
            quantized,
            scales,
            groups,
            GROUP_SIZE=128,
            GROUPS_PER_BLOCK=4,
            USE_INT64_OFFSETS=x.numel() > 2**31 - 1,
            num_warps=4,
        )
        result = self._run(
            topk_ids=(topk_ids.contiguous(), topk_weights.contiguous()),
            routing_bias=None,
            hidden_states=quantized,
            hidden_states_scale=scales.T.contiguous(),
            gemm1_weights=self.w13,
            gemm1_weights_scale=self.s13,
            gemm2_weights=self.w2,
            gemm2_weights_scale=self.s2,
            num_experts=self.num_experts,
            top_k=self.top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=self.inter,
            local_expert_offset=self.expert_offset,
            local_num_experts=self.local_experts,
            routed_scaling_factor=1.0,
            routing_method_type=self._routing_method,
            use_shuffled_weight=False,
            fp8_quantization_type=self._quant_type,
            tune_max_num_tokens=max(4, triton.next_power_of_2(rows)),
        )
        return result
