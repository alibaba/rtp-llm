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
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.embedding(input, self.weight)


class Embedding(nn.Module):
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
        self.tp_size = parallelism_config.get_attn_tp_size()
        hidden_size = getattr(config, "hidden_size", None)
        self._replicate_enabled = bool(
            self.tp_size > 1
            and hidden_size is not None
            and hidden_size > 0
            and weight.is_cuda
            and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and weight.dim() == 2
            and weight.shape[-1] * self.tp_size == hidden_size
            and weight.shape[0] * hidden_size * weight.element_size()
            <= _MAX_REPLICATED_WEIGHT_BYTES
        )
        self._replicated = False
        if self._replicate_enabled and distributed_environment_initialized():
            self._maybe_replicate_weight()

    @classmethod
    def _evict_replicated_weight(cls, obj_id: int, token: object) -> None:
        with cls._CACHE_LOCK:
            entry = cls._REPLICATED_WEIGHT_CACHE.get(obj_id)
            if entry is not None and entry[3] is token:
                cls._REPLICATED_WEIGHT_CACHE.pop(obj_id, None)

    def _maybe_replicate_weight(self) -> None:
        if (
            self._replicated
            or not self._replicate_enabled
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        orig_weight = self.weight
        dev_idx = orig_weight.device.index or 0
        meta_key = (
            tuple(orig_weight.shape),
            orig_weight.dtype,
            int(self.tp_size),
            int(dev_idx),
        )
        cache_id = id(orig_weight)
        full_weight: Optional[torch.Tensor] = None
        with self._CACHE_LOCK:
            entry = self._REPLICATED_WEIGHT_CACHE.get(cache_id)
            if entry is not None:
                ref_w, cached_meta, cached_full, _ = entry
                if ref_w() is orig_weight and cached_meta == meta_key:
                    full_weight = cached_full
        if full_weight is None:
            vocab_rows, shard_cols = orig_weight.shape
            full_cols = shard_cols * self.tp_size
            chunk_rows = 32768
            with torch.device(orig_weight.device), torch.no_grad():
                full_weight = torch.empty(
                    (vocab_rows, full_cols),
                    dtype=orig_weight.dtype,
                    device=orig_weight.device,
                )
                for start in range(0, vocab_rows, chunk_rows):
                    end = min(start + chunk_rows, vocab_rows)
                    rows = end - start
                    gathered = all_gather(
                        orig_weight.narrow(0, start, rows).contiguous(), group=Group.TP
                    )
                    gathered = (
                        gathered.reshape(self.tp_size, rows, shard_cols)
                        .transpose(0, 1)
                        .contiguous()
                        .reshape(rows, full_cols)
                    )
                    full_weight.narrow(0, start, rows).copy_(gathered)
            token = object()
            weakref.finalize(
                orig_weight,
                Embedding._evict_replicated_weight,
                cache_id,
                token,
            )
            with self._CACHE_LOCK:
                self._REPLICATED_WEIGHT_CACHE[cache_id] = (
                    weakref.ref(orig_weight),
                    meta_key,
                    full_weight,
                    token,
                )
        if isinstance(orig_weight, nn.Parameter):
            self.weight = nn.Parameter(full_weight, requires_grad=False)
        else:
            self.weight = full_weight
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
        self.tp_size = parallelism_config.get_attn_tp_size()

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
