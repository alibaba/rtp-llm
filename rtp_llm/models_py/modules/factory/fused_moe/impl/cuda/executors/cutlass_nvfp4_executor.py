"""SM120 CUTLASS NVFP4 MoE with BF16 input and fused activation quantization."""

import os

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
        # Qwen4's validated ModelOpt export uses the same prepared packed
        # weights/scales as the online path. Keep other prequantized formats
        # excluded: their layout and scale contracts have not been validated.
        checker.check(
            quant_config is not None
            and (
                not quant_config.is_quanted()
                or (
                    config.model_config.model_type in ("qwen4_exp", "qwen4_exp_mtp")
                    and getattr(config.model_config, "_qwen4_nvfp4_source", False)
                    and quant_config.bits == 4
                    and quant_config.group_size() == 16
                )
            )
        )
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

        self.sm120_prefill = None
        pinned = os.getenv("RTP_QWEN4_PREFILL_NVFP4_LIBRARY")
        if (
            pinned
            and str(config.parallelism_config.role_type).rsplit(".", 1)[-1] == "PREFILL"
            and config.model_config.model_type == "qwen4_exp"
            and getattr(config.model_config, "_qwen4_nvfp4_source", False)
            and self.ep_size == 2
            and self.tp_size == 1
            and self.w1.shape == (256, 1280, 160)
            and self.w2.shape == (256, 2560, 40)
            and self.w1.is_cuda
            and torch.version.cuda == "13.0"
            and torch.cuda.get_device_name(self.w1.device)
            == "NVIDIA RTX PRO 5000 72GB Blackwell"
        ):
            from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.sm120_nvfp4_prefill import (
                Sm120Prefill073,
            )

            self.sm120_prefill = Sm120Prefill073(pinned, self.w1.device)

        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.sm120_nvfp4_moe import (
            Sm120Nvfp4MoE,
        )

        pc = getattr(config, "parallelism_config", None)
        role = str(getattr(pc, "role_type", "PDFUSION")).rsplit(".", 1)[-1]
        self.sm120_nvfp4_moe = Sm120Nvfp4MoE.create(
            self.w1,
            self.w2,
            self.quant_scales,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            tp_size=self.tp_size,
            role=role,
        )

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
        if extra_expert_args and "sm120_verify_runner" in extra_expert_args:
            output = extra_expert_args["sm120_verify_runner"](self, payload)
            if output is not None:
                return CombineForwardPayload(fused_expert_output=output)
        if (
            self.sm120_prefill is not None
            and expert_x.ndim == 2
            and expert_x.dtype == torch.bfloat16
            and expert_x.is_contiguous()
            and 128 <= expert_x.shape[0] <= 32768
            and expert_x.shape[1] == 2560
            and self.w1.ndim == self.w2.ndim == 3
            and self.w1.shape[0] == self.w2.shape[0]
            and self.w1.shape[2] * 16 == expert_x.shape[1]
            and self.w2.shape[1] == expert_x.shape[1]
            and self.w1.shape[1] == 32 * self.w2.shape[2]
            and not torch.cuda.is_current_stream_capturing()
        ):
            output = self.sm120_prefill(
                expert_x,
                payload.expert_topk_ids.to(torch.int32),
                payload.expert_topk_weights.to(torch.float32),
                self.w1,
                self.w2,
                self.quant_scales,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
            )
            return CombineForwardPayload(fused_expert_output=output)
        output_dtype = payload.expert_x_origin_dtype or torch.bfloat16
        if self.sm120_nvfp4_moe is not None and self.sm120_nvfp4_moe.supports(
            expert_x,
            payload.expert_topk_ids,
            payload.expert_topk_weights,
            output_dtype,
        ):
            output = self.sm120_nvfp4_moe(
                expert_x,
                payload.expert_topk_ids,
                payload.expert_topk_weights,
                self.w1,
                self.w2,
                self.quant_scales,
            )
            return CombineForwardPayload(fused_expert_output=output)
        ids = payload.expert_topk_ids.to(torch.int32)
        scales = payload.expert_topk_weights.to(torch.float32)
        dtype = payload.expert_x_origin_dtype or torch.bfloat16
        rows = expert_x.size(0)
        if (
            rows > 32768
            and expert_x.shape == (rows, 2560)
            and expert_x.is_cuda
            and torch.version.hip is None
            and expert_x.dtype == dtype == torch.bfloat16
            and ids.shape == scales.shape == (rows, 10)
            and self.ep_size == 2
            and self.tp_size == 1
            and self.w1.shape == (256, 1280, 160)
            and self.w2.shape == (256, 2560, 40)
            and expert_x.is_contiguous()
            and ids.is_contiguous()
            and scales.is_contiguous()
            and not (expert_x.requires_grad or scales.requires_grad)
            and cutlass_fused_moe_workspace_size is not None
            and torch.cuda.get_device_capability(expert_x.device) == (12, 0)
            and not torch.cuda.is_current_stream_capturing()
        ):
            output = self._tiled_prefill(expert_x, ids, scales, dtype)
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

    def _tiled_prefill(self, expert_x, ids, scales, dtype):
        rows = expert_x.size(0)
        # Routing and the EP combine are outside this local expert operation.
        # Every tile retains all ten routes for its tokens. Its exclusive
        # scratch is reused in stream order.
        from rtp_llm.models_py.utils.memory import current_prefill_workspace

        shared = current_prefill_workspace(expert_x.device, rows)
        # Four 12K tiles keep the shared buffer close to the adjacent
        # GDN FP32 chunk state. Each token retains all expert routes.
        tile_rows = 12288 if shared is not None else 24576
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
