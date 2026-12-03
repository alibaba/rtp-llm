"""Fused FP32 softmax and ten-expert routing for the Qwen4 MoE geometry."""

import torch
import triton
import triton.language as tl


@triton.jit
def _moe_topk(
    logits,
    ids,
    weights,
    STRIDE: tl.constexpr,
    EXPERTS: tl.constexpr = 512,
    TOPK: tl.constexpr = 10,
    SLOTS_PAD: tl.constexpr = 16,
    NATIVE_INVALID_ID0: tl.constexpr = 256,
):
    row = tl.program_id(0)
    experts = tl.arange(0, EXPERTS)
    values = tl.load(logits + row * STRIDE + experts).to(tl.float32)
    probabilities = tl.exp(values - tl.max(values, 0))
    probabilities = probabilities / tl.sum(probabilities, 0)
    invalid = tl.sum((probabilities != probabilities).to(tl.int32), 0) > 0
    slots = tl.arange(0, SLOTS_PAD)
    chosen = tl.full((SLOTS_PAD,), 0, tl.float32)
    norm = tl.full((), 0, tl.float32)
    for i in tl.static_range(TOPK):
        # Softmax probabilities are nonnegative; their signed integer bits
        # preserve ordering above the -1 sentinel. Both warp reductions can
        # use hardware instructions, without changing softmax rounding ties.
        # Invalid softmax rows contain only NaNs and retain the override below.
        best = tl.max(probabilities.to(tl.int32, bitcast=True), 0).to(
            tl.float32, bitcast=True
        )
        expert = tl.min(tl.where(probabilities == best, experts, 2147483647), 0)
        chosen = tl.where(slots == i, best, chosen)
        norm = norm + best
        # The native 512-expert router scans two 256-element chunks and picks 256
        # first on NaN ArgMax; single-chunk 256-expert configs start at 0.
        native_invalid_id = NATIVE_INVALID_ID0 if i == 0 else 0
        tl.store(ids + row * TOPK + i, tl.where(invalid, native_invalid_id, expert))
        probabilities = tl.where(experts == expert, -1.0, probabilities)
    tl.store(weights + row * TOPK + slots, chosen * (1.0 / norm), slots < TOPK)


def is_supported(
    logits,
    ids,
    weights,
    experts: int = 512,
    topk: int = 10,
    max_rows: int = 16384,
    id_dtypes: tuple[torch.dtype, ...] = (torch.int32,),
):
    return (
        isinstance(logits, torch.Tensor)
        and logits.is_cuda
        and torch.version.hip is None
        and logits.ndim == 2
        and logits.shape[1] == experts
        and 0 < logits.shape[0] <= max_rows
        and logits.dtype in (torch.bfloat16, torch.float32)
        and logits.stride(-1) == 1
        and logits.stride(0) > 0
        and ids.shape == weights.shape == (logits.shape[0], topk)
        and ids.dtype in id_dtypes
        and weights.dtype == torch.float32
        and ids.device == weights.device == logits.device
        and ids.is_contiguous()
        and weights.is_contiguous()
        and torch.cuda.get_device_capability(logits.device)[0] >= 8
    )
