from typing import Optional

import flashinfer.rope as rope
import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm_mrope import (
    resolve_rotary_inputs,
)
from rtp_llm.ops import KvCacheDataType, compute_ops
from rtp_llm.ops.compute_ops import KVCache, rtp_llm_ops


class NewMlaRotaryEmbeddingOp(object):
    """Original rotary positional embedding."""

    def __init__(
        self,
        cos_sin_cache: torch.Tensor | None,
        is_neox_style: bool,
    ) -> None:
        if cos_sin_cache is None:
            raise Exception(f"RotaryEmbedding need cos_sin_cache but got none")
        super().__init__()
        self.is_neox_style = is_neox_style
        self.cos_sin_cache = cos_sin_cache

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        fmha_params: rtp_llm_ops.SparseMlaParams,
        precomputed_pos_ids: torch.Tensor = None,
    ):

        rotary_cache, rotary_positions = resolve_rotary_inputs(
            getattr(self, "glm_mrope", None)
            or (
                precomputed_pos_ids
                if precomputed_pos_ids is not None
                else fmha_params.positions_d
            ),
            self.cos_sin_cache,
        )
        rope._apply_rope_pos_ids_cos_sin_cache(
            q=query,
            k=key.unsqueeze(1),
            q_rope=query,
            k_rope=key.unsqueeze(1),
            cos_sin_cache=rotary_cache,
            pos_ids=rotary_positions,
            interleave=not self.is_neox_style,
        )

    def forward_query(self, query: torch.Tensor, pos_ids: torch.Tensor) -> None:
        """Rotate Q only after a separate CP KV producer has rotated K."""
        rotary_cache, rotary_positions = resolve_rotary_inputs(
            getattr(self, "glm_mrope", None) or (pos_ids), self.cos_sin_cache
        )
        empty_key = query[:, :0, :]
        rope._apply_rope_pos_ids_cos_sin_cache(
            q=query,
            k=empty_key,
            q_rope=query,
            k_rope=empty_key,
            cos_sin_cache=rotary_cache,
            pos_ids=rotary_positions,
            interleave=not self.is_neox_style,
        )
