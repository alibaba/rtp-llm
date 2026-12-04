"""Symmetric-memory buffer cache and capability gates for MegaMoE.

The Mega MoE kernel needs a PyTorch ``symmetric_memory`` buffer for cross-rank
NVLink dispatch + combine. The buffer holds only single-layer staging
(per-token x/sf, topk, l1_acts/sf, l2_acts/sf) — the previous layer's data is
no longer needed once the next layer's MoE starts. So we share **one buffer**
across all MoE layers via a module-level cache, avoiding one large persistent
allocation per layer.

The cache key set MUST stay invariant across the refactor — see Phase 1 risk
#9 in ``.claude/plans/optimized-riding-mist.md``.
"""

import logging
from inspect import signature

import torch

# Module-level cache for the Mega MoE symm-mem dispatch buffer. Keyed by the
# shape parameters so different model configs in the same process don't
# collide; in practice there's only ever one entry per process.
_MEGA_BUF_CACHE: dict = {}
_MEGA_OUTPUT_CACHE: dict = {}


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
        if callable(get_alignment):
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
    buf = _MEGA_BUF_CACHE.get(key)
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
                    "[MegaMoE] allocated symm buffer: group_size=%d "
                    "num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d "
                    "intermediate=%d actual=%.3f GiB estimated=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    actual_bytes / (1024**3),
                    estimated_bytes / (1024**3),
                )
            else:
                logging.info(
                    "[MegaMoE] allocated symm buffer: group_size=%d "
                    "num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d "
                    "intermediate=%d actual=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    actual_bytes / (1024**3),
                )
        elif estimated_bytes is not None:
            logging.info(
                "[MegaMoE] allocated symm buffer: group_size=%d "
                "num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d "
                "intermediate=%d actual=unavailable estimated=%.3f GiB",
                group_size,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                estimated_bytes / (1024**3),
            )
        _MEGA_BUF_CACHE[key] = buf
    return buf


def _get_or_create_mega_output(
    capacity,
    hidden,
    dtype,
    device,
):
    key = (device, hidden, dtype)
    cached = _MEGA_OUTPUT_CACHE.get(key)
    if cached is not None and cached.size(0) >= capacity:
        return cached
    cached = torch.empty((max(capacity, 1), hidden), dtype=dtype, device=device)
    _MEGA_OUTPUT_CACHE[key] = cached
    return cached


def _mega_moe_unavailable_reason(
    *, kernel_name="fp8_fp4_mega_moe", allocator_name=None, allow_single_rank=False
) -> str | None:
    """Return ``None`` when Mega MoE can run, otherwise a human-readable reason."""
    try:
        import deep_gemm

        if not hasattr(deep_gemm, kernel_name):
            return f"deep_gemm.{kernel_name} is missing"
        if allocator_name is not None and not hasattr(deep_gemm, allocator_name):
            return f"deep_gemm.{allocator_name} is missing"
    except Exception as e:
        return f"failed to import deep_gemm: {e}"
    try:
        import torch.distributed as dist

        if not dist.is_initialized():
            return "torch.distributed is not initialized"
        if not allow_single_rank and dist.get_world_size() <= 1:
            return f"distributed world_size={dist.get_world_size()} is not > 1"
    except Exception as e:
        return f"failed to query torch.distributed: {e}"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    cap = torch.cuda.get_device_capability()
    if cap[0] < 10:
        return f"CUDA device capability sm{cap[0]}{cap[1]} is below SM100"
    # The DeepGEMM Mega kernels target datacenter Blackwell; SM120
    # (compute capability 12.0) has no compatible cubin and uses the SM120
    # executors instead.
    if tuple(cap) == (12, 0):
        return "MegaMoE is unavailable on SM120 (compute capability 12.0)"
    return None


def _mega_moe_available(**kwargs) -> bool:
    """Whether DeepGEMM's ``fp8_fp4_mega_moe`` (symm-mem fused dispatch +
    L1 GEMM + SwiGLU + L2 GEMM + combine, SM100-only) is usable here.

    Requires: deep_gemm >= 2.5 (commit 891d57b introduced it), torch >= 2.9
    for ``torch.distributed._symmetric_memory``, CUDA device SM100+, and
    an initialised world-size process group of size > 1."""
    return _mega_moe_unavailable_reason(**kwargs) is None


_MEGA_CLONE_BUF_CACHE: dict[tuple, object] = {}


def get_or_create_mega_clone_buffer(src_buf, allocator_name: str, **kwargs):
    """Allocate a clone arena with the same recipe as the source executor."""
    if src_buf is None or kwargs.get("group") is None:
        return src_buf
    key = (
        id(src_buf),
        allocator_name,
        tuple((name, value) for name, value in sorted(kwargs.items())),
    )
    cached = _MEGA_CLONE_BUF_CACHE.get(key)
    if cached is None or cached[0] is not src_buf:
        import deep_gemm

        cached = getattr(deep_gemm, allocator_name)(**kwargs)
        _MEGA_CLONE_BUF_CACHE[key] = (src_buf, cached)
        return cached
    return cached[1]
