import threading
import weakref
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    distributed_environment_initialized,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import rtp_llm_ops

_MAX_REPLICATED_WEIGHT_BYTES = 3 * 1024**3


class EmbeddingTorch(nn.Module):
    is_embedding: bool = True
    tp_size: int = 1

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.embedding(input, self.weight)


class Embedding(nn.Module):
    is_embedding: bool = True

    # Identity-validated weak-lifetime cache keyed by orig_weight Python object id
    # (never WeakKeyDictionary directly, because hash collisions invoke Tensor.__eq__
    # which raises "Boolean value of Tensor with more than one value is ambiguous").
    _CACHE_LOCK = threading.Lock()
    _REPLICATED_WEIGHT_CACHE: dict[
        int,
        tuple[
            weakref.ref,
            tuple[tuple[int, ...], torch.dtype, int, int],
            torch.Tensor,
            object,
        ],
    ] = {}
    _replicate_enabled: bool = False
    _replicated: bool = False

    def __init__(
        self,
        config: Optional[ModelConfig],
        parallelism_config: ParallelismConfig,
        weight: torch.Tensor,
    ):
        super().__init__()
        self.weight = weight
        self.config = config
        self.parallelism_config = parallelism_config
        raw_tp_size = parallelism_config.get_attn_tp_size()
        hidden_size = config.hidden_size if config is not None else None
        self.tp_size = 1 if (raw_tp_size > 1 and hidden_size and weight.size(-1) == hidden_size) else raw_tp_size
        self._replicate_enabled = bool(
            self.tp_size > 1 and hidden_size and hidden_size > 0 and weight.is_cuda
            and weight.dtype in (torch.bfloat16, torch.float16, torch.float32) and weight.dim() == 2
            and weight.shape[-1] * self.tp_size == hidden_size
            and weight.shape[0] * hidden_size * weight.element_size() <= _MAX_REPLICATED_WEIGHT_BYTES
        )
        self._replicated = False
        if self._replicate_enabled and distributed_environment_initialized():
            self._maybe_replicate_weight()

    @classmethod
    def _evict_replicated_weight(cls, obj_id: int, token: object) -> None:
        with cls._CACHE_LOCK:
            entry = (
                cls._REPLICATED_WEIGHT_CACHE[obj_id]
                if obj_id in cls._REPLICATED_WEIGHT_CACHE
                else None
            )
            if entry is not None and entry[3] is token:
                cls._REPLICATED_WEIGHT_CACHE.pop(obj_id, None)

    def _maybe_replicate_weight(self) -> None:
        if self._replicated or not self._replicate_enabled or torch.cuda.is_current_stream_capturing():
            return
        orig_w = self.weight
        meta_key = (tuple(orig_w.shape), orig_w.dtype, int(self.tp_size), int(orig_w.device.index or 0))
        cache_id, full_w = id(orig_w), None
        with self._CACHE_LOCK:
            entry = (
                self._REPLICATED_WEIGHT_CACHE[cache_id]
                if cache_id in self._REPLICATED_WEIGHT_CACHE
                else None
            )
            if entry is not None and entry[0]() is orig_w and entry[1] == meta_key:
                full_w = entry[2]
        if full_w is None:
            vocab_rows, shard_cols = orig_w.shape
            full_cols, chunk_rows = shard_cols * self.tp_size, 32768
            with torch.device(orig_w.device), torch.no_grad():
                full_w = torch.empty((vocab_rows, full_cols), dtype=orig_w.dtype, device=orig_w.device)
                for start in range(0, vocab_rows, chunk_rows):
                    rows = min(start + chunk_rows, vocab_rows) - start
                    g = all_gather(orig_w.narrow(0, start, rows).contiguous(), group=Group.TP)
                    full_w.narrow(0, start, rows).copy_(g.reshape(self.tp_size, rows, shard_cols).transpose(0, 1).contiguous().reshape(rows, full_cols))
            token = object()
            weakref.finalize(orig_w, Embedding._evict_replicated_weight, cache_id, token)
            with self._CACHE_LOCK:
                self._REPLICATED_WEIGHT_CACHE[cache_id] = (weakref.ref(orig_w), meta_key, full_w, token)
        orig_w._rtp_requires_restart_for_update = True
        self.weight = nn.Parameter(full_w, requires_grad=False) if type(orig_w) is nn.Parameter else full_w
        self._replicated = True

    def forward(
        self,
        input: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        token_types: Optional[torch.Tensor] = None,
        text_tokens_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._replicate_enabled and not self._replicated:
            self._maybe_replicate_weight()
        tokens = input.size(0)
        hidden_size = self.weight.size(-1)
        output = torch.empty(
            (tokens, hidden_size), dtype=self.weight.dtype, device=input.device
        )
        rtp_llm_ops.embedding(
            output, input, self.weight.data, position_ids, token_types, text_tokens_mask
        )
        if self.tp_size > 1 and not self._replicated:
            m, n = output.shape
            output = all_gather(output, group=Group.TP)
            output = (
                output.reshape(self.tp_size, m, n)
                .transpose(0, 1)
                .contiguous()
                .reshape(m, -1)
            )
        return output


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
        raw_tp_size = parallelism_config.get_attn_tp_size()
        hidden_size = config.hidden_size if config is not None else 0
        self.tp_size = (
            1
            if (
                raw_tp_size > 1
                and hidden_size is not None
                and hidden_size > 0
                and weight.size(-1) == hidden_size
            )
            else raw_tp_size
        )

    def forward(
        self,
        input: torch.Tensor,
        combo_position_ids: torch.Tensor,
        position_encoding: torch.Tensor,
        combo_tokens_type_ids: torch.Tensor,
        token_type_embedding: torch.Tensor,
        input_embedding_scalar: float,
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
