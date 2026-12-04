"""Symm-mem buffer cache + capability gates for DeepGEMM Mega MoE.

The Mega MoE kernel needs a PyTorch ``symmetric_memory`` buffer for cross-rank
NVLink dispatch + combine. The buffer holds only single-layer staging
(per-token x/sf, topk, l1_acts/sf, l2_acts/sf) — the previous layer's data is
no longer needed once the next layer's MoE starts. So we share **one buffer**
across all MoE layers via a module-level cache; otherwise V4-Flash's 64+ MoE
layers each allocate ~3.4 GiB at CP=4 → ~218 GiB symm memory per rank,
OOMing the GB200's 188 GiB after dozens of allocs.
"""

import logging
import os
from inspect import signature

import torch

_MEGA_BUF_CACHE: dict = {}
_MEGA_OUTPUT_CACHE: dict[tuple[torch.device, int, torch.dtype], torch.Tensor] = {}


def estimate_mega_moe_symm_buffer_bytes(
    group_size: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    use_fp8_dispatch: bool = True,
    activation: str = "swiglu",
) -> int | None:
    try:
        import deep_gemm

        get_size = deep_gemm._C.get_symm_buffer_size_for_mega_moe
        try:
            get_alignment = deep_gemm._C.get_token_alignment_for_mega_moe
        except AttributeError:
            get_alignment = None
        if get_alignment is not None:
            alignment = int(get_alignment())
            num_max_tokens_per_rank = (
                (num_max_tokens_per_rank + alignment - 1) // alignment * alignment
            )
        shape_args = (
            group_size,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
        )
        try:
            result = get_size(
                *shape_args,
                "fp8xfp4" if use_fp8_dispatch else "bf16xbf16",
                activation,
                0,
            )
        except TypeError:
            result = get_size(*shape_args, use_fp8_dispatch, activation)
        return int(result[0])
    except Exception:
        return None


def _get_or_create_mega_buf(
    group,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    use_fp8_dispatch,
    activation,
):
    import deep_gemm

    key = (
        id(group),
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        bool(use_fp8_dispatch),
        activation,
    )
    try:
        buf = _MEGA_BUF_CACHE[key]
    except KeyError:
        buf = None
    if buf is None:
        try:
            group_size = int(group.size())
        except Exception:
            group_size = 0
        estimated_bytes = (
            estimate_mega_moe_symm_buffer_bytes(
                group_size=group_size,
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                use_fp8_dispatch=use_fp8_dispatch,
                activation=activation,
            )
            if group_size > 0
            else None
        )
        make_buffer = deep_gemm.get_symm_buffer_for_mega_moe
        if "mma_type" in signature(make_buffer).parameters:
            dispatch = {"mma_type": "fp8xfp4" if use_fp8_dispatch else "bf16xbf16"}
        else:
            dispatch = {"use_fp8_dispatch": use_fp8_dispatch}
        buf = make_buffer(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            activation=activation,
            **dispatch,
        )
        actual_bytes = None
        try:
            actual_bytes = int(buf.buffer.numel() * buf.buffer.element_size())
        except Exception:
            pass
        if actual_bytes is not None:
            if estimated_bytes is not None:
                logging.info(
                    "[DSV4 MegaMoE] allocated symm buffer: group_size=%d num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d intermediate=%d actual=%.3f GiB estimated=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    actual_bytes / 1024**3,
                    estimated_bytes / 1024**3,
                )
            else:
                logging.info(
                    "[DSV4 MegaMoE] allocated symm buffer: group_size=%d num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d intermediate=%d actual=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    actual_bytes / 1024**3,
                )
        elif estimated_bytes is not None:
            logging.info(
                "[DSV4 MegaMoE] allocated symm buffer: group_size=%d num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d intermediate=%d actual=unavailable estimated=%.3f GiB",
                group_size,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                estimated_bytes / 1024**3,
            )
        _MEGA_BUF_CACHE[key] = buf
    return buf


def _get_or_create_mega_output(
    capacity: int, hidden: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    key = (device, hidden, dtype)
    cached = _MEGA_OUTPUT_CACHE.get(key)
    if cached is not None:
        if cached.size(0) >= capacity:
            return cached
        del _MEGA_OUTPUT_CACHE[key], cached
    cached = torch.empty((max(capacity, 1), hidden), dtype=dtype, device=device)
    _MEGA_OUTPUT_CACHE[key] = cached
    return cached


def _mega_moe_unavailable_reason() -> str | None:
    """Return ``None`` when Mega MoE can run, otherwise a human-readable reason."""
    try:
        import deep_gemm

        try:
            deep_gemm.fp8_fp4_mega_moe
        except AttributeError:
            return "deep_gemm.fp8_fp4_mega_moe is missing"
    except Exception as e:
        return f"failed to import deep_gemm: {e}"
    try:
        import torch.distributed as dist

        if not dist.is_initialized():
            return "torch.distributed is not initialized"
        if dist.get_world_size() <= 1:
            return f"distributed world_size={dist.get_world_size()} is not > 1"
    except Exception as e:
        return f"failed to query torch.distributed: {e}"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    cap = torch.cuda.get_device_capability()
    if cap[0] < 10:
        return f"CUDA device capability sm{cap[0]}{cap[1]} is below SM100"
    return None


def _mega_moe_available() -> bool:
    """Whether DeepGEMM's ``fp8_fp4_mega_moe`` (symm-mem fused dispatch +
    L1 GEMM + SwiGLU + L2 GEMM + combine, SM100-only) is usable here.

    Requires: deep_gemm >= 2.5 (commit 891d57b introduced it), torch >= 2.9
    for ``torch.distributed._symmetric_memory``, CUDA device SM100+, and
    an initialised world-size process group of size > 1."""
    return _mega_moe_unavailable_reason() is None


def _mega_moe_enabled() -> bool:
    """Default on when ``_mega_moe_available()`` holds.

    ``DSV4_USE_MEGA_MOE=0`` disables Mega explicitly. EP>1 callers must treat
    that as a configuration error rather than falling back to DeepEP.
    """
    if os.environ.get("DSV4_USE_MEGA_MOE", "1") == "0":
        return False
    return _mega_moe_available()


def _mega_moe_disabled_or_unavailable_reason() -> str:
    if os.environ.get("DSV4_USE_MEGA_MOE", "1") == "0":
        return "DSV4_USE_MEGA_MOE=0 disables Mega MoE"
    return _mega_moe_unavailable_reason() or "unknown Mega MoE availability failure"
