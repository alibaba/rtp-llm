"""Context position helpers for the GLM DSpark draft."""

from typing import Any

import torch
from rtp_llm.ops import check_rope_cache, get_rope_cache_once


class _RopePositions:
    def __init__(self, positions: torch.Tensor) -> None:
        self.positions_d = positions


def _apply_non_interleaved_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
) -> None:
    """Apply LLaMA/Qwen-style RoPE to the leading dimensions in-place."""
    if query.numel() == 0:
        return
    if rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be positive and even, got {rope_dim}")
    if rope_dim > query.size(-1) or rope_dim > key.size(-1):
        raise ValueError(
            f"RoPE dimension {rope_dim} exceeds Q/K head dimensions "
            f"{query.size(-1)}/{key.size(-1)}"
        )

    positions = positions.narrow(0, 0, query.size(0)).long()
    cos_sin = cos_sin_cache.index_select(0, positions)
    half_dim = rope_dim // 2
    cos = cos_sin[:, :half_dim].unsqueeze(1)
    sin = cos_sin[:, half_dim:rope_dim].unsqueeze(1)

    def rotate(tensor: torch.Tensor) -> None:
        rope_input = tensor[..., :rope_dim].float()
        first = rope_input[..., :half_dim]
        second = rope_input[..., half_dim:]
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin), dim=-1
        )
        tensor[..., :rope_dim].copy_(rotated)

    rotate(query)
    rotate(key)


class _TorchMhaRotaryEmbeddingOp:
    """ROCm fallback for the FlashInfer-only DSpark context RoPE path."""

    def __init__(self, attn_config) -> None:
        self.rope_config = attn_config.rope_config
        self.rope_dim = self.rope_config.dim
        rope_cache = get_rope_cache_once(
            self.rope_config,
            attn_config.max_seq_len + attn_config.gen_num_per_cycle + 1,
            # This API flag means "GPU cache"; torch::kCUDA maps to HIP in a
            # ROCm PyTorch build.
            is_cuda=True,
            interleave=False,
        )
        if not check_rope_cache(self.rope_config, rope_cache):
            raise RuntimeError(
                "GLM DSpark ROCm context RoPE requires a supported GPU cache"
            )
        self.cos_sin_cache = rope_cache.data

    def _apply_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        rope_params: Any,
    ) -> None:
        _apply_non_interleaved_rope(
            query,
            key,
            self.cos_sin_cache,
            rope_params.positions_d,
            self.rope_dim,
        )
