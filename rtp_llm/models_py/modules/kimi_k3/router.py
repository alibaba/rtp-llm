"""K3 MoE gate projection and single-group sigmoid top-k routing."""

import torch
from torch import nn

from rtp_llm.models_py.utils.arch import get_sm

_K3_EXPERTS = 896
_K3_TOP_K = 16
_SM103_TRITON_MAX_ROWS = 64


class KimiK3Router(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        *,
        top_k: int,
        groups: int,
        top_groups: int,
        renormalize: bool,
        scale: float,
    ):
        super().__init__()
        if weight.ndim != 2:
            raise ValueError("K3 router weight must have shape [hidden, experts]")
        fp32 = weight.float()
        self._bf16_exact = weight.dtype == torch.bfloat16 or torch.equal(
            fp32, fp32.bfloat16().float()
        )
        # Preserve higher-precision values present in the loaded weight.
        dtype = torch.bfloat16 if self._bf16_exact else torch.float32
        # Prepare the cuBLAS [experts, hidden] view at load, never in forward.
        prepared = weight.to(dtype=dtype).t().contiguous().t()
        self.register_buffer("weight", prepared, persistent=False)
        self.correction = bias.float()
        self.top_k = top_k
        self.groups = groups
        self.top_groups = top_groups
        self.renormalize = renormalize
        self.scale = scale
        self.group_topk = None
        if prepared.is_cuda:
            from rtp_llm.models_py.modules.base.cuda.select_topk import GroupTopK

            self.group_topk = GroupTopK()

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.is_cuda and hidden.dtype == torch.bfloat16 and self._bf16_exact:
            # Write FP32 logits directly, without an intermediate BF16 output.
            return torch.mm(hidden, self.weight, out_dtype=torch.float32)
        return hidden.float() @ self.weight.float()

    def _select_routes(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bias = self.correction
        if logits.dtype != torch.float32 or bias.dtype != torch.float32:
            raise RuntimeError("K3 fused sigmoid routing requires FP32 logits and bias")
        if not (
            logits.is_cuda
            and logits.is_contiguous()
            and logits.ndim == 2
            and logits.shape[0] > 0
            and logits.shape[1] == _K3_EXPERTS
            and bias.is_cuda
            and bias.device == logits.device
            and bias.is_contiguous()
            and bias.numel() == _K3_EXPERTS
            and self.groups == 1
            and self.top_groups == 1
            and self.top_k == _K3_TOP_K
        ):
            raise ValueError(
                "K3 fused sigmoid routing requires nonempty contiguous CUDA FP32 "
                f"logits and correction bias, {_K3_EXPERTS} experts, "
                f"top_k={_K3_TOP_K} and groups=top_groups=1"
            )

        rows = logits.shape[0]
        weights = torch.empty(
            (rows, self.top_k), dtype=torch.float32, device=logits.device
        )
        ids = torch.empty((rows, self.top_k), dtype=torch.int32, device=logits.device)
        # Keep Triton within the measured small-batch SM103 range.
        if rows <= _SM103_TRITON_MAX_ROWS and get_sm(logits.device) == (10, 3):
            from rtp_llm.models_py.triton_kernels.moe.sigmoid_topk import sigmoid_topk

            sigmoid_topk(
                logits,
                bias,
                weights,
                ids,
                self.renormalize,
                self.scale,
            )
        else:
            group_topk = self.group_topk
            if group_topk is None:
                from rtp_llm.models_py.modules.base.cuda.select_topk import GroupTopK

                group_topk = GroupTopK()
            group_topk.forward_fused_sigmoid(
                weights,
                ids,
                logits,
                bias,
                self.top_k,
                self.renormalize,
                self.scale,
            )
        return weights, ids

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self._project_logits(hidden)
        if not logits.is_cuda:
            raise ValueError("K3 fused routing requires CUDA logits")
        return self._select_routes(logits)
