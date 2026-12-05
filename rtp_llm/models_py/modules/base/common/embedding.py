from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    all_gather_transpose_tp,
    all_to_all_single,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import rtp_llm_ops


class EmbeddingTorch(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.embedding(input, self.weight)


class Embedding(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weight: torch.Tensor,
        *,
        replicated: bool = False,
    ):
        super().__init__()
        self.weight = weight
        self.config = config
        self.parallelism_config = parallelism_config
        # Query-CP ranks embed different tokens with complete hidden vectors.
        self.tp_size = 1 if replicated else parallelism_config.get_attn_tp_size()

    def forward(
        self,
        input: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        token_types: Optional[torch.Tensor] = None,
        text_tokens_mask: Optional[torch.Tensor] = None,
        *,
        tp_gather=None,
    ) -> torch.Tensor:
        tokens = input.size(0)
        hidden_size = self.weight.size(-1)
        output = torch.empty(
            (tokens, hidden_size), dtype=self.weight.dtype, device=input.device
        )
        rtp_llm_ops.embedding(
            output, input, self.weight.data, position_ids, token_types, text_tokens_mask
        )
        if self.tp_size > 1:
            if tp_gather is None:
                fused = all_gather_transpose_tp(output)
                if fused is not None:
                    return fused
            m, n = output.shape
            output = (
                tp_gather(output)
                if tp_gather is not None
                else all_gather(output, group=Group.TP)
            )
            output = (
                output.reshape(self.tp_size, m, n)
                .transpose(0, 1)
                .contiguous()
                .reshape(m, -1)
            )
        return output

    def forward_local_sp(
        self,
        input: torch.Tensor,
        local_rows: int,
        *,
        tp_all_to_all=None,
    ) -> torch.Tensor:
        """Embed global token IDs and exchange directly into this rank's SP rows.

        Instead of AllGathering [tp_size * local_rows, hidden // tp_size] into
        [tp_size * local_rows, hidden] and slicing local_rows (discarding
        (tp_size - 1) / tp_size of traffic, transpose work, and memory),
        reshape the local hidden-shard lookup to [tp_size, local_rows, shard]
        and run all_to_all_single so each rank receives only its local_rows
        across all hidden shards, then transpose [tp_size, local_rows, shard]
        -> [local_rows, hidden].
        """
        if self.tp_size <= 1:
            return self.forward(input)
        tokens = input.size(0)
        if tokens != self.tp_size * local_rows:
            raise ValueError(
                f"Local SP embedding requires tokens={tokens} == "
                f"tp_size({self.tp_size}) * local_rows({local_rows})"
            )
        hidden_shard = self.weight.size(-1)
        local_shard = torch.empty(
            (tokens, hidden_shard), dtype=self.weight.dtype, device=input.device
        )
        rtp_llm_ops.embedding(
            local_shard, input, self.weight.data, None, None, None
        )
        exchange = (
            tp_all_to_all
            if tp_all_to_all is not None
            else lambda shard: all_to_all_single(shard, Group.TP)
        )
        gathered = exchange(
            local_shard.view(self.tp_size, local_rows, hidden_shard)
        )
        del local_shard
        return (
            gathered.view(self.tp_size, local_rows, hidden_shard)
            .transpose(0, 1)
            .contiguous()
            .reshape(local_rows, -1)
        )


class EmbeddingBert(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weight: torch.Tensor,
    ):
        super().__init__()
        self.weight = weight
        self.config = config
        self.parallelism_config = parallelism_config
        self.tp_size = parallelism_config.get_attn_tp_size()

    def forward(
        self,
        input: torch.Tensor,
        combo_position_ids: torch.Tensor,
        position_encoding: torch.Tensor,
        combo_tokens_type_ids: torch.Tensor,
        token_type_embedding: torch.Tensor,
        input_embedding_scalar: float,
        text_tokens_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tokens = input.size(0)
        hidden_size = self.weight.size(-1)
        output = torch.empty(
            (tokens, hidden_size), dtype=self.weight.dtype, device=input.device
        )

        rtp_llm_ops.embedding_bert(
            output,
            input,
            self.weight.data,
            combo_position_ids,
            position_encoding,
            combo_tokens_type_ids,
            token_type_embedding,
            input_embedding_scalar,
            text_tokens_mask,
        )

        if self.tp_size > 1:
            m, n = output.shape
            output = all_gather(output, group=Group.TP)
            output = (
                output.reshape(self.tp_size, m, n)
                .transpose(0, 1)
                .contiguous()
                .reshape(m, -1)
            )
        return output
