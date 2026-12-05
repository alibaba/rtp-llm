"""Symmetric-memory buffer and output caches for K3 MegaMoE (SiTU) kernels.

DeepGEMM's K3 SiTU backend uses a separate workspace ABI
(``get_symm_buffer_for_mega_moe_k3`` with ``mma_type="fp8xfp4"`` and optional
``shared_intermediate_hidden``) and token-alignment contract. Keeping its
buffer cache isolated from ``buffer.py`` ensures K3 never collides with or
alters SwiGLU MegaMoE arenas.
"""

from __future__ import annotations

import logging

import torch

_MEGA_K3_BUF_CACHE: dict = {}
_MEGA_K3_SHARED_OUTPUT_CACHE: dict = {}


def estimate_mega_moe_k3_symm_buffer_bytes(
    group_size: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str = "situ",
) -> int | None:
    try:
        import deep_gemm

        alignment = int(deep_gemm._C.get_token_alignment_for_mega_moe_k3())
        capacity = (num_max_tokens_per_rank + alignment - 1) // alignment * alignment
        return int(
            deep_gemm._C.get_symm_buffer_size_for_mega_moe_k3(
                group_size,
                num_experts,
                capacity,
                num_topk,
                hidden,
                intermediate_hidden,
                "fp8xfp4",
                activation,
            )[0]
        )
    except Exception:
        return None


def _get_or_create_mega_k3_buf(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str = "situ",
    shared_intermediate_hidden: int | None = None,
):
    import deep_gemm

    key = (
        id(group),
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation,
        shared_intermediate_hidden,
    )
    buf = _MEGA_K3_BUF_CACHE[key] if key in _MEGA_K3_BUF_CACHE else None
    if buf is None:
        try:
            group_size = int(group.size())
        except Exception:
            group_size = 0
        estimated_bytes = (
            estimate_mega_moe_k3_symm_buffer_bytes(
                group_size=group_size,
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                activation=activation,
            )
            if group_size > 0 and shared_intermediate_hidden is None
            else None
        )
        allocation_kwargs = dict(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            mma_type="fp8xfp4",
            activation=activation,
        )
        if shared_intermediate_hidden is not None:
            allocation_kwargs["shared_intermediate_hidden"] = shared_intermediate_hidden
        buf = deep_gemm.get_symm_buffer_for_mega_moe_k3(**allocation_kwargs)
        if shared_intermediate_hidden is not None:
            expected = (int(buf.num_max_tokens_per_rank), shared_intermediate_hidden)
            if tuple(buf.shared_l2_acts.shape) != expected:
                raise RuntimeError(
                    "DeepGEMM returned the wrong shared workspace layout"
                )
        actual_bytes = None
        try:
            actual_bytes = int(buf.buffer.numel() * buf.buffer.element_size())
        except Exception:
            pass
        if actual_bytes is not None:
            if estimated_bytes is not None:
                logging.info(
                    "[MegaMoE-K3] allocated symm buffer: group_size=%d "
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
                    "[MegaMoE-K3] allocated symm buffer: group_size=%d "
                    "num_experts=%d max_tokens_per_rank=%d topk=%d hidden=%d "
                    "intermediate=%d shared_intermediate=%s actual=%.3f GiB",
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    shared_intermediate_hidden,
                    actual_bytes / (1024**3),
                )
        _MEGA_K3_BUF_CACHE[key] = buf
    return buf


def _get_or_create_mega_k3_shared_outputs(
    capacity: int,
    latent: int,
    shared_hidden: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, capacity, latent, shared_hidden)
    outputs = (
        _MEGA_K3_SHARED_OUTPUT_CACHE[key]
        if key in _MEGA_K3_SHARED_OUTPUT_CACHE
        else None
    )
    if outputs is None:
        outputs = (
            torch.empty((capacity, latent), device=device, dtype=torch.bfloat16),
            torch.empty((capacity, shared_hidden), device=device, dtype=torch.bfloat16),
            torch.empty((capacity, shared_hidden), device=device, dtype=torch.bfloat16),
        )
        _MEGA_K3_SHARED_OUTPUT_CACHE[key] = outputs
    return outputs
