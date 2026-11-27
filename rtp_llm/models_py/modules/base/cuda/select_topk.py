import torch
from torch import nn

import rtp_llm.ops.compute_ops as compute_ops
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.triton_kernels.common.router_sigmoid_bias import (
    fuse_router_sigmoid_bias,
)


class SelectTopk(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.select_topk_op = compute_ops.SelectTopkOp(self.config)

    def forward(
        self,
        router_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        self.select_topk_op.forward(router_logits.float(), topk_ids, topk_weights)


class GroupTopK(nn.Module):
    def __init__(self, fuse_sigmoid_bias: bool = False):
        super().__init__()
        self.group_topk_op = compute_ops.GroupTopKOp()
        # Per-module opt-in: only layers that explicitly ask for it (and only
        # when RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION=1) use the fused input
        # preparation. Every other GroupTopK caller keeps the eager path even
        # when the process switch is on.
        self.fuse_sigmoid_bias = fuse_sigmoid_bias

    def forward(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        scores: torch.Tensor,
        correction_bias: torch.Tensor,
        n_group: int,
        topk_group: int,
        topk: int,
        renormalize: bool,
        routed_scaling_factor: float,
    ):
        # One launch produces sigmoid(scores) and sigmoid(scores) + bias when the
        # tensors match the fast-path contract (CUDA FP32 contiguous, 1-D bias
        # of exactly `scores.shape[1]`), default off behind
        # RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION=1. Otherwise the two PyTorch
        # ops below run unchanged; both paths are bit-identical, so the native
        # GroupTopK call keeps the same ranking, ties and normalization.
        fused = (
            fuse_router_sigmoid_bias(scores, correction_bias)
            if self.fuse_sigmoid_bias
            else None
        )
        if fused is None:
            scores = scores.float().sigmoid()
            scores_with_bias = scores + correction_bias.unsqueeze(0)
        else:
            scores, scores_with_bias = fused
        self.group_topk_op.forward(
            topk_weights,
            topk_ids,
            scores,
            scores_with_bias,
            n_group,
            topk_group,
            topk,
            renormalize,
            routed_scaling_factor,
        )


class FakeBalanceExpert(nn.Module):
    def __init__(
        self,
        expert_num: int,
        moe_k: int,
        dp_rank: int,
        dp_size: int,
        ep_size: int,
    ):
        super().__init__()
        self.fake_balance_expert_op = compute_ops.FakeBalanceExpertOp(
            expert_num, moe_k, dp_rank, dp_size, ep_size
        )

    def forward(
        self,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        self.fake_balance_expert_op.forward(topk_ids, topk_weights)
