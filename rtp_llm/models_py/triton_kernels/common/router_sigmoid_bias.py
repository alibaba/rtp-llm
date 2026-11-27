"""Fused router sigmoid + expert correction bias for GroupTopK input preparation.

``GroupTopK.forward`` needs two FP32 tensors per router call:

    scores          = sigmoid(logits)
    scores_with_bias = scores + correction_bias

Both are produced here by one Triton launch that reproduces the two PyTorch ops
bit for bit: ``tl.div_rn(1, 1 + exp(-x))`` is IEEE round-to-nearest division of
the CUDA ``expf`` result (the same expression PyTorch's fp32 sigmoid uses), and
the bias add is a plain fp32 add, so the ranked order, ties and the native
GroupTopK output are unchanged.

The fast path is opt-in and only used when the tensors match its contract:
CUDA, FP32, contiguous, 2-D logits, 1-D bias of exactly ``logits.shape[1]``
elements on the same device, and at most 2**31-1 elements. Everything else
returns ``None`` and the caller keeps its original PyTorch ops, so non-M3-Pro
models and non-CUDA backends are untouched.

Enable with ``RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION=1`` (default off), which
allows an A/B on a single wheel.
"""

import os

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except Exception:  # pragma: no cover - non-CUDA / non-Triton hosts
    triton = None

# Public switch value, read once: layers that opt in capture this at import so a
# process-wide A/B keeps one decision per model instance.
ENABLED = os.environ.get("RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION") == "1"
_ENABLED = ENABLED
_TILE = 512

if triton is not None:

    @triton.jit
    def _router_sigmoid_bias_kernel(
        logits,
        correction,
        scores,
        adjusted,
        count,
        experts: tl.constexpr,
        tile: tl.constexpr,
    ):
        index = tl.program_id(0) * tile + tl.arange(0, tile)
        valid = index < count
        value = tl.load(logits + index, mask=valid, other=0)
        bias = tl.load(correction + index % experts)
        probability = tl.div_rn(1.0, 1.0 + libdevice.exp(-value))
        tl.store(scores + index, probability, mask=valid)
        tl.store(adjusted + index, probability + bias, mask=valid)


def fuse_router_sigmoid_bias(scores: torch.Tensor, correction_bias: torch.Tensor, *, enabled=None):
    """Return ``(sigmoid(scores), sigmoid(scores) + correction_bias)`` or ``None``.

    ``None`` means "not applicable": the caller must run its own PyTorch ops.
    ``enabled=None`` follows ``RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION``; the
    explicit form is only used by tests.
    """
    if enabled is None:
        enabled = _ENABLED
    if not enabled or triton is None:
        return None
    if not (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.dim() == 2
        and scores.is_contiguous()
        and scores.numel() > 0
    ):
        return None
    if not (
        correction_bias.is_cuda
        and correction_bias.dtype == torch.float32
        and correction_bias.dim() == 1
        and correction_bias.is_contiguous()
    ):
        return None
    experts = scores.shape[1]
    if experts == 0 or correction_bias.numel() != experts:
        return None
    if scores.device != correction_bias.device:
        return None
    count = scores.numel()
    if count > 2**31 - 1:
        return None

    probabilities = torch.empty_like(scores)
    adjusted = torch.empty_like(scores)
    _router_sigmoid_bias_kernel[(triton.cdiv(count, _TILE),)](
        scores,
        correction_bias,
        probabilities,
        adjusted,
        count,
        experts,
        _TILE,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return probabilities, adjusted