"""Single-group MoE routing for FP32 gate logits with correction bias."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _sigmoid_topk_row(
    row_logits,
    bias,
    num_experts: tl.constexpr,
    top_k: tl.constexpr,
    expert_block: tl.constexpr,
    top_k_block: tl.constexpr,
    renormalize: tl.constexpr,
    scaling_factor: tl.constexpr,
):
    expert = tl.arange(0, expert_block)
    valid_expert = expert < num_experts
    value = tl.load(row_logits + expert, valid_expert, other=0.0).to(tl.float32)
    correction = tl.load(bias + expert, valid_expert, other=0.0)
    score = tl.div_rn(1.0, 1.0 + libdevice.exp(-value)) + correction
    score = tl.where(score == 0.0, 0.0, score)

    # Sort by biased score, then prefer the smaller expert ID on ties.
    bits = score.to(tl.uint32, bitcast=True)
    sign = tl.full((), 0x80000000, tl.uint32)
    sortable = tl.where((bits & sign) != 0, ~bits, bits ^ sign)
    key = (sortable.to(tl.uint64) << 32) | (num_experts - expert).to(tl.uint64)
    finite = (tl.abs(value) < float("inf")) & (tl.abs(correction) < float("inf"))
    selected = tl.topk(tl.where(valid_expert & finite, key, 0), top_k_block)

    # The existing CUDA router fills vacant slots with expert zero and uses
    # that expert's unbiased score if it is finite.
    index = tl.where(
        selected != 0, num_experts - selected.to(tl.uint32).to(tl.int32), 0
    )
    slot = tl.arange(0, top_k_block)
    sel_val = tl.load(row_logits + index).to(tl.float32)
    sel_corr = tl.load(bias + index)
    sel_finite = (tl.abs(sel_val) < float("inf")) & (tl.abs(sel_corr) < float("inf"))
    unbiased = tl.where(
        (slot < top_k) & sel_finite,
        tl.div_rn(1.0, 1.0 + libdevice.exp(-sel_val)),
        0.0,
    )
    scale = scaling_factor
    if renormalize:
        scale = tl.div_rn(scaling_factor, tl.sum(unbiased, axis=0) + 1.0e-20)
    return unbiased * scale, index, slot


@triton.jit
def _sigmoid_topk(
    logits,
    bias,
    weights,
    ids,
    num_experts: tl.constexpr,
    top_k: tl.constexpr,
    expert_block: tl.constexpr,
    top_k_block: tl.constexpr,
    renormalize: tl.constexpr,
    scaling_factor: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_logits = logits + row * num_experts
    w_out, index, slot = _sigmoid_topk_row(
        row_logits,
        bias,
        num_experts,
        top_k,
        expert_block,
        top_k_block,
        renormalize,
        scaling_factor,
    )
    tl.store(weights + row * top_k + slot, w_out, slot < top_k)
    tl.store(ids + row * top_k + slot, index, slot < top_k)


def sigmoid_topk(logits, bias, weights, ids, renormalize, scale):
    """Write contiguous FP32 weights and int32 IDs for contiguous FP32 logits and bias."""
    rows, num_experts = logits.shape
    top_k = ids.shape[1]
    # tl.topk on this Triton version needs at least two elements in its result.
    top_k_block = max(2, triton.next_power_of_2(top_k))
    _sigmoid_topk[(rows,)](
        logits,
        bias,
        weights,
        ids,
        num_experts,
        top_k,
        max(top_k_block, triton.next_power_of_2(num_experts)),
        top_k_block,
        renormalize,
        scale,
        num_warps=4,
    )
