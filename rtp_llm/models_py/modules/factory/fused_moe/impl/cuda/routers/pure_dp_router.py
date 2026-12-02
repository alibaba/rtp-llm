"""Pure DP router using allgather + reduce_scatter.

Replaces the per-token all_reduce pattern in PureTpRouter with a communication
pattern designed for Data Parallel (DP) MoE:

  prepare:  allgather(scattered_tokens, STAGE) -> full_tokens
  execute:  MoE on full_tokens (each rank computes partial sums)
  finalize: reduce_scatter(partial_output, STAGE) -> scattered_output

This uses standard NCCL collectives within the current stage's EP group.
STAGE is the same WORLD communicator when pipeline parallelism is disabled.

In DP mode, different ranks may have different batch sizes (real requests vs
fake/empty batches). Since NCCL allgather requires equal tensor sizes across
ranks, this router pads tensors to the max batch size before allgather and
trims the output after reduce_scatter.
"""

from abc import abstractmethod
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    reduce_scatter,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    CombineForwardPayload,
    ExpertForwardPayload,
    ExpertTokensMetadata,
    FinalizeArgs,
    FusedMoeDataRouter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import RouterType
from rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver import (
    MoeConfigResolver,
)
from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
    recompute_topk_ids_sum_expert_count,
)


class PureDpRouterBase(FusedMoeDataRouter):
    """Base class for pure DP routers using allgather + reduce_scatter.

    Instead of all_reduce at finalize time, this router:
    - In prepare(): allgathers scattered tokens across the current stage
    - In finalize(): reduce_scatters the partial MoE output back

    In DP mode, ranks may have different batch sizes (real vs fake streams).
    Tensors are padded to the max batch size before allgather and trimmed after
    reduce_scatter.
    """

    @classmethod
    def router_type(cls):
        return RouterType.PURE_TP

    @classmethod
    def check_conditions(cls, checker: Any, config: MoEConfigAdapter) -> None:
        resolver = MoeConfigResolver()
        # Pure DP + EP only: physical tp must be 1, dp > 1, ep == dp.
        # Read raw parallelism_config.tp_size so future CP+DP topologies
        # (where adapter tp_size==1 but physical tp>1) aren't misclassified.
        # Mixed tp>1+dp>1 (i.e. tp*dp == ep with tp>1) is intentionally
        # routed back to DeepEP.
        checker.check(config.parallelism_config.tp_size == 1)
        checker.check(config.dp_size > 1)
        checker.check(config.ep_size == config.dp_size)
        checker.check(resolver.use_all_gather(config))
        # BI agrees on a common decode bucket across the stage before replay.
        checker.check(
            not config.enable_cuda_graph
            or getattr(config, "batch_invariant", False) is True
        )

    def __init__(
        self,
        config: MoEConfigAdapter,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(config, quant_config)

        self.tp_size = config.tp_size
        self.ep_size = config.ep_size
        self.ep_rank = config.ep_rank
        self.expert_num = config.expert_num
        self.expert_num_per_rank = self.expert_num // self.ep_size
        self.expert_start_id = self.ep_rank * self.expert_num_per_rank
        self._batch_invariant = getattr(config, "batch_invariant", False) is True
        self._graph_inputs_are_padded = self._batch_invariant and config.enable_cuda_graph

    @abstractmethod
    def _do_quant(
        self, a1: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

    def _pad_to_max(
        self, a1: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad inputs to a common batch size for the stage allgathers."""
        # The graph runner already selected the same decode bucket on every rank.
        if self._graph_inputs_are_padded and torch.cuda.is_current_stream_capturing():
            return a1, topk_weights, topk_ids

        # TODO(perf): .item() forces a D2H sync on every MoE layer's hot path.
        # Plan to lift max_n to step-level host metadata (computed once before
        # entering the MoE stack) in a follow-up PR. Tracked on PR #968 review.
        local_n = a1.shape[0]
        n_tensor = torch.tensor([local_n], device=a1.device, dtype=torch.int64)
        all_n = all_gather(n_tensor, group=Group.STAGE)
        max_n = int(all_n.max().item())

        if local_n < max_n:
            pad_n = max_n - local_n
            a1 = F.pad(a1, (0, 0, 0, pad_n))
            topk_weights = F.pad(topk_weights, (0, 0, 0, pad_n))
            topk_ids = F.pad(topk_ids, (0, 0, 0, pad_n), value=-1)

        return a1, topk_weights, topk_ids

    def _prepare_expert_ids(
        self, topk_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return recompute_topk_ids_sum_expert_count(
            topk_ids, self.expert_start_id, self.expert_num_per_rank
        )

    def prepare(
        self,
        a1: torch.Tensor,
        a1_scale: Optional[torch.Tensor],
        a2_scale: Optional[torch.Tensor],
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> ExpertForwardPayload:
        assert a1_scale is None and a2_scale is None, "not support quanted moe"

        a1, topk_weights, topk_ids = self._pad_to_max(a1, topk_weights, topk_ids)

        a1_full = all_gather(a1, group=Group.STAGE)
        topk_weights_full = all_gather(topk_weights, group=Group.STAGE)
        topk_ids_full = all_gather(topk_ids, group=Group.STAGE)

        expert_x, expert_x_scale = self._do_quant(a1_full)

        adjusted_topk_ids, num_recv_tokens_per_expert = self._prepare_expert_ids(
            topk_ids_full
        )

        return ExpertForwardPayload(
            expert_x,
            a1.dtype,
            expert_x_scale,
            ExpertTokensMetadata(None, num_recv_tokens_per_expert, None),
            adjusted_topk_ids,
            topk_weights_full,
        )

    def finalize(
        self,
        payload: CombineForwardPayload,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        extra_finalize_args: Optional[FinalizeArgs],
    ) -> torch.Tensor:
        # Read the local batch size from extra_finalize_args (injected by
        # FusedMoeDataRouter.forward as original_num_tokens) instead of relying
        # on cross-call instance state. Same pattern as deepep_normal_router.
        assert (
            extra_finalize_args is not None
            and "original_num_tokens" in extra_finalize_args
        ), "PureDpRouter.finalize requires extra_finalize_args['original_num_tokens']"
        local_batch_size: int = extra_finalize_args["original_num_tokens"]

        output = reduce_scatter(
            payload.fused_expert_output,
            group=Group.STAGE,
            batch_invariant=self._batch_invariant,
        )
        if output.shape[0] > local_batch_size:
            output = output[:local_batch_size]
        return output


class PureDpRouterNoQuant(PureDpRouterBase):
    """Gather BF16 activations and let the Triton executor map global IDs."""

    def _do_quant(self, a1: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return a1, None

    def _prepare_expert_ids(self, topk_ids: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return topk_ids, None


class PureDpRouterFp8PerBlock(PureDpRouterBase):
    """Pure DP router with FP8 per-block quantization."""

    @classmethod
    def check_conditions(cls, checker: Any, config: MoEConfigAdapter) -> None:
        super().check_conditions(checker, config)
        resolver = MoeConfigResolver()
        quant_method = resolver.get_quant_method(config)
        checker.check(quant_method == "FP8_PER_BLOCK")

    def _do_quant(
        self, a1: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if is_deep_gemm_e8m0_used():
            return sgl_per_token_group_quant_fp8(
                a1,
                128,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
        else:
            from rtp_llm.ops.compute_ops import trt_fp8_quantize_128

            return trt_fp8_quantize_128(a1, False)
