"""Explicit GLM5.4 source-scale MoE for pure-DP or pure-CP/EP roles."""

import torch
import torch.nn.functional as F

from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    reduce_scatter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    FusedMoeExpertExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.priority_attributes import (
    StrategyAttributes,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.strategy_base import MoeStrategy
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import ExecutorType
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.fp8_fp4_router import (
    Fp8Fp4Router,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver import (
    MoeConfigResolver,
)
from rtp_llm.ops import RoleType
from rtp_llm.utils.model_weight import W

STRATEGY = "glm54_source_fp32_moe"


def source_decode_capacity(config):
    """Use one EP-wide capacity for verify, irrespective of graph bucket."""
    steps = int(getattr(config.model_config, "gen_num_per_cycle", 0) or 0)
    batch = int(config.max_generate_batch_size)
    if steps < 0 or batch <= 0:
        raise ValueError("Invalid source-scale MoE decode capacity")
    # Each draft iteration emits one token; target verification sees gamma+1.
    width = 1 if config.model_config.model_type == "glm_5_mtp" else steps + 1
    return batch * width


class Glm54SourceFp32Router(Fp8Fp4Router):
    @classmethod
    def check_conditions(cls, checker, config):
        checker.check(config.moe_quant_method == "FP8_PER_BLOCK")


class Glm54SourceFp32Executor(FusedMoeExpertExecutor):
    execute_empty_inputs = True
    requires_synchronized_token_plan = True

    @classmethod
    def executor_type(cls):
        return ExecutorType.TRTLLM_FP8

    @classmethod
    def check_conditions(cls, checker, config):
        parallel = config.parallelism_config
        checker.check(config.model_config.model_type in ("glm_5", "glm_5_mtp"))
        checker.check(config.moe_strategy == STRATEGY)
        checker.check(config.moe_quant_method == "FP8_PER_BLOCK")
        checker.check(MoeConfigResolver().is_bf16(config))
        checker.check(getattr(config.quant_config, "glm54_source_fp32_linear", False))
        checker.check(parallel.pp_size == 1 and config.ep_size >= 1)
        checker.check(parallel.role_type in (RoleType.PREFILL, RoleType.DECODE))
        if parallel.prefill_cp_config.is_enabled():
            # CP owns disjoint token rows; STAGE is the same set/order as EP.
            # Every expert keeps full hidden/intermediate dimensions.
            checker.check(parallel.role_type == RoleType.PREFILL)
            checker.check(config.dp_size == 1 and parallel.tp_size == config.ep_size)
            checker.check(parallel.get_attn_tp_size() == 1)
            checker.check(parallel.get_ffn_tp_size() == 1)
        else:
            checker.check(parallel.tp_size == 1 and config.dp_size == config.ep_size)
        checker.check(not config.has_redundant_experts)
        checker.check(config.swiglu_limit == 0)
        checker.check(config.moe_w1_layout == "up_gate")
        checker.check(
            not config.enable_cuda_graph or parallel.role_type == RoleType.DECODE
        )
        checker.check(config.max_generate_batch_size > 0)
        checker.check(
            int(getattr(config.model_config, "gen_num_per_cycle", 0) or 0) >= 0
        )

    def __init__(self, config, quant_config, weights):
        super().__init__(config, quant_config, weights)
        from rtp_llm.models_py.triton_kernels.common.glm54_fp8_moe import (
            Glm54SourceFp32MoeKernel,
        )

        self.kernel = Glm54SourceFp32MoeKernel(
            weights[W.moe_w1],
            weights[W.moe_s1],
            weights[W.moe_w2],
            weights[W.moe_s2],
            num_experts=config.expert_num,
            top_k=config.moe_k,
            expert_offset=config.local_expert_start,
            w13_layout=config.moe_w1_layout,
        )
        self.ep_size = config.ep_size
        self.is_decode = config.parallelism_config.role_type == RoleType.DECODE
        # Every D rank uses this fixed communication size, even when its local
        # graph bucket differs. P uses a once-per-forward synchronized plan.
        self.decode_capacity = source_decode_capacity(config)
        self.prefill_capacity = min(2048, max(1, config.prefill_max_tokens_per_rank))

    @property
    def topk_ids_dtype(self):
        return torch.int32

    def execute(
        self,
        payload,
        activation,
        expert_map,
        a2_scale,
        apply_router_weight_on_input,
        extra_expert_args,
    ):
        if activation.lower() not in ("silu", "swiglu", "siglu"):
            raise ValueError("GLM5.4 source-scale MoE requires SwiGLU")
        if (
            expert_map is not None
            or a2_scale is not None
            or apply_router_weight_on_input
        ):
            raise ValueError(
                "Source-scale MoE requires original expert IDs and output routing weights"
            )
        x = payload.expert_x
        ids, route = payload.expert_topk_ids, payload.expert_topk_weights
        local_rows = x.shape[0]
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
            moe_decode_forward,
            planned_moe_tokens,
        )

        decode = moe_decode_forward()
        capacity = self.decode_capacity if decode else self.prefill_capacity
        if decode:
            if local_rows > capacity:
                raise ValueError(
                    "Decode MoE rows exceed the configured fixed communication capacity"
                )
            total = capacity
        else:
            total = planned_moe_tokens()
            if total is None:
                if self.ep_size != 1:
                    raise RuntimeError(
                        "Source-scale EP Prefill requires a synchronized token plan"
                    )
                total = local_rows
            if total < local_rows:
                raise RuntimeError(
                    "MoE token plan is smaller than the rank-local input"
                )
        output = torch.empty_like(x)
        for start in range(0, total, capacity):
            count = min(capacity, total - start)
            begin, end = min(start, local_rows), min(start + count, local_rows)
            valid = end - begin
            part_x = F.pad(x[begin:end], (0, 0, 0, count - valid)).contiguous()
            part_ids = F.pad(
                ids[begin:end], (0, 0, 0, count - valid), value=-1
            ).contiguous()
            part_route = F.pad(route[begin:end], (0, 0, 0, count - valid)).contiguous()
            if self.ep_size > 1:
                part_x = all_gather(part_x, Group.STAGE)
                part_ids = all_gather(part_ids, Group.STAGE)
                part_route = all_gather(part_route, Group.STAGE)
            partial = self.kernel(part_x, part_ids, part_route)
            combined = (
                reduce_scatter(partial, Group.STAGE) if self.ep_size > 1 else partial
            )
            output[begin:end].copy_(combined[:valid])
        return CombineForwardPayload(fused_expert_output=output)


class CudaGlm54SourceFp32Strategy(MoeStrategy):
    strategy_name = STRATEGY
    supported_moe_quant_method = "FP8_PER_BLOCK"

    @classmethod
    def check_conditions(cls, checker, config):
        checker.check(config.moe_strategy == STRATEGY)

    def get_attributes(self):
        return StrategyAttributes(
            router_class=Glm54SourceFp32Router,
            executor_class=Glm54SourceFp32Executor,
            quant_config=FusedMoEQuantConfig(
                quant_dtype=torch.float8_e4m3fn, block_shape=[128, 128]
            ),
        )
