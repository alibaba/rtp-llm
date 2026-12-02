"""V4.1 FA4 forward with native BSHD producer/consumer layout.

No package-path mutation, automatic installation, or silent retry after a
supported launch fails. FA4 is the model default and requires its Python package
to be importable. The attention selector can explicitly choose SDPA instead.
"""

import os
from contextvars import ContextVar
from functools import lru_cache

import torch

_tune_vision_attention = ContextVar("tune_vision_attention", default=False)


def fa4_dyn_cross_min_tokens(gpu_shared):
    """Read before warmup so eager and captured kernels use the same policy."""
    if gpu_shared or os.environ.get("V41_VISION_FA4_DYN_CROSS") == "0":
        return None
    try:
        return max(0, int(os.environ.get("V41_VISION_FA4_DYN_CROSS_MIN_TOKENS", "0")))
    except ValueError:
        return 0


def _supported(q, k, v):
    return (
        not torch.is_grad_enabled()
        and all(
            isinstance(t, torch.Tensor) and t.layout == torch.strided for t in (q, k, v)
        )
        and q.device.type == "cuda"
        and q.dtype == torch.bfloat16
        and q.ndim == 4
        and q.shape[0] > 0
        and q.shape[1] > 0
        and q.shape[2:] == (16, 64)
        and all(
            t.shape == q.shape
            and t.device == q.device
            and t.dtype == q.dtype
            and t.stride(-1) == 1
            for t in (q, k, v)
        )
        and torch.cuda.get_device_capability(q.device)[0] == 10
    )


@lru_cache(maxsize=1)
def _fa4_forward():
    # Keep optional imports off CPU/SDPA paths and resolve before capture
    # during normal warmup. A missing plugin is a visible configuration error.
    from flash_attn.cute import flash_attn_func

    return flash_attn_func


def apply_vision_fa4(q, k, v):
    """Fresh [B,S,16,64] output, or None for an unsupported input contract.

    B isolates independent images. Non-contiguous outer strides are intentional:
    Q/K may share a rotary allocation and V remains a view into packed QKV.
    Only the head dimension must be contiguous. Inputs are never mutated.
    """
    if not _supported(q, k, v):
        return None
    with torch.cuda.device(q.device):
        output, _ = _fa4_forward()(q, k, v, softmax_scale=0.125, causal=False)
    return output


@lru_cache(maxsize=1)
def _install_fa4_dyn_cross():
    """Wrap flash_attn.cute.interface.select_fwd_config once per process.

    Only varlen problems (packed vision attention) are re-derived; dense BSHD
    calls keep the stock config. Per-shape results are cached; any derive or
    validate rejection falls back to the stock config for that shape.
    """
    from flash_attn.cute import interface as _fi

    # Older FA4 releases provide varlen attention without a tuning API.
    orig_select = getattr(_fi, "select_fwd_config", None)
    if orig_select is None:
        return
    from flash_attn.cute.config import derive_fwd_config

    stats = {"tuned": 0, "fallback": 0}

    @lru_cache(maxsize=1024)
    def tuned_config(inputs):
        cfg = orig_select(inputs)
        try:
            tuned = derive_fwd_config(
                cfg,
                inputs,
                use_dynamic_varlen=True,
                use_clc_scheduler=False,
                is_static_persistent=False,
                sm_stats_cross_stage=True,
            )
            stats["tuned"] += 1
        except Exception:
            tuned = cfg
            stats["fallback"] += 1
        return tuned

    def select_with_dyn_cross(inputs):
        if _tune_vision_attention.get() and inputs.has_cu_seqlens_q:
            return tuned_config(inputs)
        return orig_select(inputs)

    _fi.select_fwd_config = select_with_dyn_cross
    return stats


@lru_cache(maxsize=2)
def _fa4_varlen_forward(tune_dyn_cross):
    from flash_attn.cute import flash_attn_varlen_func

    if not tune_dyn_cross or _install_fa4_dyn_cross() is None:
        return flash_attn_varlen_func

    def vision_varlen_forward(*args, **kwargs):
        token = _tune_vision_attention.set(True)
        try:
            return flash_attn_varlen_func(*args, **kwargs)
        finally:
            _tune_vision_attention.reset(token)

    return vision_varlen_forward


def apply_vision_fa4_varlen(q, k, v, cu_seqlens, max_seqlen, *, tune_dyn_cross=True):
    """Attend within each image in packed THD storage, without regrouping copies.

    The caller owns the cumulative image boundaries and their stream readiness.
    They are built once per forward, or retained with an exact-shape graph.
    """
    if q.ndim != 3 or not _supported(*(t.unsqueeze(0) for t in (q, k, v))):
        return None
    if (
        cu_seqlens.device != q.device
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.ndim != 1
        or not cu_seqlens.is_contiguous()
        or cu_seqlens.numel() < 2
        or max_seqlen <= 0
    ):
        raise ValueError("invalid packed vision attention boundaries")
    with torch.cuda.device(q.device):
        output, _ = _fa4_varlen_forward(tune_dyn_cross)(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=0.125,
            causal=False,
        )
    return output


@torch.inference_mode()
def warmup_vision_fa4_varlen(device, *, dyn_cross_min_tokens=0):
    """Compile the short/long sequence variants using native producer strides."""
    with torch.cuda.device(device):
        for length in (8, 512):
            rows = 2 * length
            qk = torch.zeros(rows, 32, 64, device=device, dtype=torch.bfloat16)
            qkv = torch.zeros(rows, 3072, device=device, dtype=torch.bfloat16)
            v = qkv[:, 2048:].view(rows, 16, 64)
            cu = torch.tensor([0, length, rows], device=device, dtype=torch.int32)
            # A positive floor allows both dispatch modes for either specialization.
            modes = (
                (False, True) if dyn_cross_min_tokens else (dyn_cross_min_tokens == 0,)
            )
            for tune in modes:
                apply_vision_fa4_varlen(
                    qk[:, :16], qk[:, 16:], v, cu, length, tune_dyn_cross=tune
                )
