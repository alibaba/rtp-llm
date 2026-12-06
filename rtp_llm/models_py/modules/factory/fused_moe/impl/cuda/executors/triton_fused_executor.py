from typing import Any, Dict, Optional

import torch
import triton.language as tl

from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    ExpertForwardPayload,
    FusedMoeExpertExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import ExecutorType
from rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver import (
    MoeConfigResolver,
)
from rtp_llm.models_py.triton_kernels.common.activation import silu_and_mul
from rtp_llm.models_py.triton_kernels.moe.fused_moe_kernel import (
    get_default_config,
    invoke_fused_moe_kernel,
    moe_align_block_size_torch,
)
from rtp_llm.utils.model_weight import W

from .decode_capabilities import (
    DecodeCapabilities,
    decode_capabilities,
    masked_histogram_available,
)


class TritonFusedMoeExecutor(FusedMoeExpertExecutor):
    _batch_invariant = False

    @classmethod
    def executor_type(cls):
        return ExecutorType.FUSED_MOE

    @classmethod
    def check_conditions(cls, checker: Any, config: MoEConfigAdapter) -> None:
        resolver = MoeConfigResolver()
        checker.check(not resolver.has_quantization(config))

    def __init__(
        self,
        config: MoEConfigAdapter,
        quant_config: FusedMoEQuantConfig,
        weights: Dict[str, torch.Tensor],
    ):
        super().__init__(config, quant_config, weights)

        self.ep_size = config.ep_size
        self.ep_rank = config.ep_rank
        self.num_experts = config.physical_expert_num
        assert self.num_experts % self.ep_size == 0
        self.num_experts_per_partition = self.num_experts // self.ep_size
        self.start_expert_id = self.ep_rank * self.num_experts_per_partition
        self.end_expert_id = self.start_expert_id + self.num_experts_per_partition - 1
        self.top_k = config.moe_k

        # w1: [E, 2*inter_size, hidden_size], w2: [E, hidden_size, inter_size]
        self.w1 = weights[W.moe_w1]
        self.w2 = weights[W.moe_w2]
        self.E, self.N, self.K = self.w1.shape
        self.inter_size = self.N // 2
        self._batch_invariant = getattr(config, "batch_invariant", False) is True
        if self._batch_invariant:
            if not MoeConfigResolver.is_pure_tp_mode(config):
                raise ValueError("batch-invariant experts require pure TP")
            # Route packing only permutes integer indices. Both projections keep
            # the BI GEMM tiles and reduce their outputs in the original slot order.
            capabilities = DecodeCapabilities(
                alignment=(
                    self.w1.is_cuda
                    and torch.version.hip is None
                    and self.w1.dtype == torch.bfloat16
                    and 0 < self.E <= 512
                    and self.E & (self.E - 1) == 0
                    and 0 < self.top_k <= 10
                    and masked_histogram_available()
                ),
                tuned_tiles=False,
                small_gemv=False,
            )
        else:
            capabilities = decode_capabilities(
                self.w1,
                self.top_k,
                self.ep_size,
                getattr(getattr(config, "model_config", None), "model_type", ""),
            )
        self._decode_alignment = capabilities.alignment
        self._decode_tiles = capabilities.tuned_tiles
        self._small_moe_gemv = capabilities.small_gemv

    def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
        return self.w1, self.w2

    @property
    def topk_ids_dtype(self) -> torch.dtype:
        return torch.int32

    def execute(
        self,
        payload: ExpertForwardPayload,
        activation: str,
        expert_map: Optional[torch.Tensor],
        a2_scale: Optional[torch.Tensor],
        apply_router_weight_on_input: bool,
        extra_expert_args: Optional[dict[str, Any]],
    ) -> CombineForwardPayload:
        hidden_states = payload.expert_x  # [M, K]
        topk_ids = payload.expert_topk_ids  # [M, top_k]
        topk_weights = payload.expert_topk_weights  # [M, top_k]

        assert topk_ids is not None
        assert topk_weights is not None

        if self._batch_invariant:
            if activation not in ("silu", "SiGLU") or apply_router_weight_on_input:
                raise ValueError(
                    "batch-invariant experts require SwiGLU and output weighting"
                )
            if expert_map is not None or a2_scale is not None or extra_expert_args:
                raise ValueError(
                    "batch-invariant experts require unquantized pure-TP inputs"
                )
            from rtp_llm.models_py.determinism.batch_invariant import (
                batch_invariant_experts,
            )

            output = batch_invariant_experts(
                hidden_states,
                self.w1,
                self.w2,
                topk_ids,
                topk_weights,
                self._project_experts,
            )
            return CombineForwardPayload(fused_expert_output=output)

        if (
            self._small_moe_gemv
            and activation in ("silu", "SiGLU")
            and expert_map is None
            and a2_scale is None
            and not apply_router_weight_on_input
            and not extra_expert_args
        ):
            from rtp_llm.models_py.triton_kernels.moe.small_moe_gemv import (
                small_moe_gemv,
            )

            output = small_moe_gemv(
                hidden_states, self.w1, self.w2, topk_ids, topk_weights
            )
            if output is not None:
                return CombineForwardPayload(fused_expert_output=output)

        load_topk_ids = topk_ids.reshape(-1)
        if self.ep_size > 1:
            local_ids = topk_ids - self.start_expert_id
            local_mask = (local_ids >= 0) & (local_ids < self.num_experts_per_partition)
            topk_ids = local_ids.clamp(min=0, max=self.num_experts_per_partition - 1)
            topk_weights = topk_weights * local_mask

        M, K = hidden_states.shape
        top_k = topk_ids.size(1)
        # Config selection for both GEMMs
        config1 = get_default_config(M, self.E, self.N, K, top_k)
        config2 = get_default_config(M, self.E, K, self.inter_size, top_k)
        if self._decode_tiles:
            from rtp_llm.models_py.triton_kernels.moe.decode_alignment import (
                sm120_decode_gemm_configs,
            )

            config1, config2 = sm120_decode_gemm_configs(M, config1, config2)

        expert_load = payload.expert_load
        output = self._project_experts(
            hidden_states,
            topk_ids,
            topk_weights,
            config1,
            config2,
            expert_token_counts=(
                expert_load.expert_token_counts if expert_load is not None else None
            ),
            load_topk_ids=load_topk_ids,
            load_expert_offset=(
                0 if payload.expert_ids_are_local else self.start_expert_id
            ),
        )
        return CombineForwardPayload(fused_expert_output=output)

    def _project_experts(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        config1,
        config2,
        *,
        expert_token_counts=None,
        load_topk_ids=None,
        load_expert_offset=0,
    ) -> torch.Tensor:
        """Project the experts. The invariant caller reduces routing slots in fixed order."""
        M, K = hidden_states.shape
        top_k = topk_ids.size(1)
        device = hidden_states.device
        dtype = hidden_states.dtype
        compute_type = tl.bfloat16 if dtype == torch.bfloat16 else tl.float16

        # Flat routing tensors for the kernel
        flat_topk_weights = topk_weights.view(-1)  # [M * top_k]
        flat_topk_ids = topk_ids.view(-1)  # [M * top_k]

        # Token-expert alignment: compute once if block sizes match, else twice
        block_m1 = config1["BLOCK_SIZE_M"]
        block_m2 = config2["BLOCK_SIZE_M"]
        align = moe_align_block_size_torch
        if (
            self._decode_alignment
            and 0 < M <= 32
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
        ):
            from rtp_llm.models_py.triton_kernels.moe.decode_alignment import (
                moe_align_decode,
            )

            align = moe_align_decode
        sorted_token_ids, expert_ids, num_tokens_post_padded = align(
            topk_ids, block_m1, self.E
        )
        if block_m1 == block_m2:
            sorted_token_ids2, expert_ids2, num_tokens_post_padded2 = (
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
            )
        else:
            sorted_token_ids2, expert_ids2, num_tokens_post_padded2 = align(
                topk_ids, block_m2, self.E
            )

        # GEMM1: hidden_states @ w1.T → intermediate1 [M*top_k, 2*inter]
        intermediate1 = torch.empty(M * top_k, self.N, device=device, dtype=dtype)
        invoke_fused_moe_kernel(
            hidden_states,
            self.w1,
            intermediate1,
            flat_topk_weights,
            flat_topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight=False,
            top_k=top_k,
            config=config1,
            compute_type=compute_type,
            expert_token_counts=expert_token_counts,
            load_topk_ids=load_topk_ids,
            load_expert_offset=load_expert_offset,
        )

        # Activation: silu_and_mul(intermediate1) → intermediate2 [M*top_k, inter]
        intermediate2 = torch.empty(
            M * top_k, self.inter_size, device=device, dtype=dtype
        )
        silu_and_mul(intermediate2, intermediate1)
        if self._batch_invariant:
            del intermediate1  # Keep invariant chunks within their workspace budget.

        # GEMM2: intermediate2 @ w2.T → out [M*top_k, K]
        out = torch.empty(M * top_k, K, device=device, dtype=dtype)
        invoke_fused_moe_kernel(
            intermediate2,
            self.w2,
            out,
            flat_topk_weights,
            flat_topk_ids,
            sorted_token_ids2,
            expert_ids2,
            num_tokens_post_padded2,
            mul_routed_weight=True,
            top_k=1,
            config=config2,
            compute_type=compute_type,
            expert_token_counts=None,
            load_topk_ids=None,
            load_expert_offset=0,
        )

        if self._batch_invariant:
            return out
        return out.view(M, top_k, K).sum(dim=1)
