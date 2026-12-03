"""SM120 CUTLASS NVFP4 MoE with BF16 input and fused activation quantization."""

from typing import NamedTuple

import torch
from flashinfer import ActivationType
from flashinfer.fused_moe import cutlass_fused_moe

try:
    from flashinfer.fused_moe import cutlass_fused_moe_workspace_size
except ImportError:
    cutlass_fused_moe_workspace_size = None

from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    FusedMoeExpertExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import ExecutorType
from rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver import (
    MoeConfigResolver,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.nvfp4_parallelism import (
    use_nvfp4_tensor_parallel,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.nvfp4_weights import (
    Nvfp4WeightViews,
)


class CutlassNvfp4PrefillTiling(NamedTuple):
    min_rows: int
    tile_rows: int
    top_k: int


class CutlassNvfp4Executor(FusedMoeExpertExecutor):
    @classmethod
    def executor_type(cls):
        return ExecutorType.CUTLASS_NVFP4

    @classmethod
    def check_conditions(cls, checker, config):
        resolver = MoeConfigResolver()
        checker.check(resolver.is_bf16(config))
        checker.check(resolver.get_quant_method(config) == "modelopt_fp4")
        checker.check(
            torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12
        )
        tensor_parallel = use_nvfp4_tensor_parallel(config)
        checker.check(
            config.ep_size > 1
            or config.parallelism_config.get_ffn_tp_size() == 1
            or tensor_parallel
        )
        checker.check(
            config.moe_config.fp4_moe_op == "cutlass"
            or (
                config.moe_config.fp4_moe_op == "auto"
                and config.moe_config.moe_strategy == "nvfp4_cutlass"
            )
        )
        quant_config = config.model_config.quant_config
        checker.check(quant_config is not None and not quant_config.is_quanted())
        checker.check(not config.has_redundant_experts)
        checker.check(not config.model_config.eplb_config.enable_eplb())
        checker.check(config.tp_size == config.ep_size or tensor_parallel)

    @property
    def topk_ids_dtype(self):
        return torch.int32

    def __init__(self, config, quant_config, weights):
        super().__init__(config, quant_config, weights)
        prepared = Nvfp4WeightViews(config, quant_config, weights)
        self.w1, self.w2 = prepared.w1, prepared.w2
        self.quant_scales = prepared.cutlass_quant_scales()
        self.ep_size, self.ep_rank = prepared.ep_size, prepared.ep_rank
        self.tp_size, self.tp_rank = prepared.tp_size, prepared.tp_rank
        self.prefill_tiling: CutlassNvfp4PrefillTiling | None = None

    @property
    def local_num_experts(self):
        return self.w1.shape[0]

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
            raise ValueError("CUTLASS NVFP4 requires SwiGLU")
        if (
            apply_router_weight_on_input
            or payload.expert_ids_are_local
            or expert_map is not None
        ):
            raise ValueError(
                "CUTLASS NVFP4 requires global expert IDs and output router weighting"
            )
        expert_x = payload.expert_x
        ids = payload.expert_topk_ids.to(torch.int32)
        scales = payload.expert_topk_weights.to(torch.float32)
        dtype = payload.expert_x_origin_dtype or torch.bfloat16
        rows = expert_x.size(0)
        tiling = self.prefill_tiling
        if (
            tiling is not None
            and rows >= tiling.min_rows
            and expert_x.shape == (rows, self.w2.shape[1])
            and expert_x.is_cuda
            and torch.version.hip is None
            and expert_x.dtype == dtype == torch.bfloat16
            and ids.shape == scales.shape == (rows, tiling.top_k)
            and expert_x.is_contiguous()
            and ids.is_contiguous()
            and scales.is_contiguous()
            and not (expert_x.requires_grad or scales.requires_grad)
            and cutlass_fused_moe_workspace_size is not None
            and torch.cuda.get_device_capability(expert_x.device) == (12, 0)
            and not torch.cuda.is_current_stream_capturing()
        ):
            workspace = (
                extra_expert_args["prefill_workspace"]
                if extra_expert_args is not None
                and "prefill_workspace" in extra_expert_args
                else None
            )
            if workspace is not None and not workspace.matches(expert_x.device, rows):
                workspace = None
            tile_rows = (
                workspace.moe_tile_rows if workspace is not None else tiling.tile_rows
            )
            output = self._tiled_prefill(
                expert_x, ids, scales, dtype, tile_rows, workspace
            )
        else:
            output = cutlass_fused_moe(
                input=expert_x,
                token_selected_experts=ids,
                token_final_scales=scales,
                input_sf=None,
                fc1_expert_weights=self.w1,
                fc2_expert_weights=self.w2,
                output_dtype=dtype,
                quant_scales=self.quant_scales,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                activation_type=ActivationType.Swiglu,
                enable_pdl=False,
            )
            if isinstance(output, list):
                output = output[0]
        return CombineForwardPayload(fused_expert_output=output)

    def _tiled_prefill(self, expert_x, ids, scales, dtype, tile_rows, shared):
        rows = expert_x.size(0)
        # Keep all routes for each token and reuse scratch in stream order.
        size = cutlass_fused_moe_workspace_size(
            tile_rows,
            expert_x.shape[1],
            self.w1.shape[1] // 2,
            self.w2.shape[0] * self.ep_size,
            ids.shape[1],
            x_dtype=expert_x.dtype,
            weight_dtype=self.w1.dtype,
            output_dtype=dtype,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            activation_type=ActivationType.Swiglu,
            device=expert_x.device,
        )
        workspace = (
            shared.bytes(size)
            if shared is not None
            else torch.empty(size, dtype=torch.uint8, device=expert_x.device)
        )
        output = torch.empty_like(expert_x)
        for start in range(0, rows, tile_rows):
            tile = slice(start, start + tile_rows)
            cutlass_fused_moe(
                input=expert_x[tile],
                token_selected_experts=ids[tile],
                token_final_scales=scales[tile],
                output=output[tile],
                workspace_buffer=workspace,
                input_sf=None,
                fc1_expert_weights=self.w1,
                fc2_expert_weights=self.w2,
                output_dtype=dtype,
                quant_scales=self.quant_scales,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                activation_type=ActivationType.Swiglu,
                enable_pdl=False,
            )
        return output
