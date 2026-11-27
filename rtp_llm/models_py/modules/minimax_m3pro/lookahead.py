"""Experimental eager lookahead contract for MiniMax-M3Pro.

There is no authoritative M3-Pro forward available yet.  The pooling rule in
this module is therefore an explicit, fail-closed hypothesis derived from the
checkpoint tensor shapes and the reference fixture ABI:

* index Q is ``[..., 16, 128]``;
* the only compression parameter is ``index_compress_query[128]``;
* the 16 heads form four contiguous groups of four;
* each group is softmax pooled to one centroid;
* centroid block scores are reduced to one shared score per block.

Keeping the rule isolated makes it straightforward to replace when a golden
forward becomes available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


INDEX_HEADS = 16
INDEX_DIM = 128
INDEX_CENTROIDS = 4
HEADS_PER_CENTROID = INDEX_HEADS // INDEX_CENTROIDS
LOOKAHEAD_DISTANCE = 2
LOOKAHEAD_START_LAYER = 2


def softmax_pool_index_heads(
    index_q: torch.Tensor,
    compress_query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool ``[..., 16, 128]`` index Q into four centroids.

    Returns centroids in the input dtype and FP32 pooling weights.  Projection
    and reduction are performed in FP32 so the routing decision is stable for
    BF16/FP16 activations.
    """
    if index_q.ndim < 2 or tuple(index_q.shape[-2:]) != (
        INDEX_HEADS,
        INDEX_DIM,
    ):
        raise ValueError("index_q must end in [16,128]")
    if compress_query.ndim != 1 or compress_query.shape[0] != INDEX_DIM:
        raise ValueError("compress_query must be [128]")
    if index_q.device != compress_query.device:
        raise ValueError("index_q and compress_query must share one device")
    if not index_q.is_floating_point() or not compress_query.is_floating_point():
        raise TypeError("index_q and compress_query must be floating point")

    grouped = index_q.float().reshape(
        *index_q.shape[:-2],
        INDEX_CENTROIDS,
        HEADS_PER_CENTROID,
        INDEX_DIM,
    )
    logits = torch.einsum("...chd,d->...ch", grouped, compress_query.float())
    logits = logits * (INDEX_DIM**-0.5)
    weights = torch.softmax(logits, dim=-1)
    centroids = torch.sum(grouped * weights.unsqueeze(-1), dim=-2)
    return centroids.to(index_q.dtype), weights


def reduce_centroid_block_scores(scores: torch.Tensor) -> torch.Tensor:
    """Reduce ``[..., 4, blocks]`` to one shared score per logical block."""
    if scores.ndim < 2 or scores.shape[-2] != INDEX_CENTROIDS:
        raise ValueError("centroid scores must end in [4,logical_blocks]")
    return scores.amax(dim=-2)


def selection_source_layer(consumer_layer: int) -> int:
    """Return the activation source for a consumer attention layer.

    Layers 0 and 1 synchronously select from their own attention input.  From
    layer 2 onward, the source is the ``pre_ffn_norm`` activation two layers
    earlier.
    """
    if consumer_layer < 0:
        raise ValueError("consumer_layer must be non-negative")
    if consumer_layer < LOOKAHEAD_START_LAYER:
        return consumer_layer
    return consumer_layer - LOOKAHEAD_DISTANCE


@dataclass(frozen=True)
class LookaheadSelection:
    pages: torch.Tensor
    source_layer: int
    consumer_layer: int
    forward_epoch: int
    cache_epoch: int


class EagerLookaheadSelectionRing:
    """Two-slot, single-forward selection ring for eager execution or capture.

    CUDA Graph capture executes this controller once and records the tensor
    dependencies between producer and consumer layers. Replay does not rerun
    the Python bookkeeping; it recomputes the selected-page tensors at their
    captured addresses before their consumers execute.
    """

    def __init__(self, num_layers: int):
        if num_layers <= LOOKAHEAD_START_LAYER:
            raise ValueError("num_layers must be greater than 2")
        self._num_layers = num_layers
        self._slots: list[Optional[LookaheadSelection]] = [
            None for _ in range(LOOKAHEAD_DISTANCE)
        ]
        self._forward_epoch: Optional[int] = None
        self._cache_epoch: Optional[int] = None

    def begin_forward(self, *, forward_epoch: int, cache_epoch: int) -> None:
        if any(slot is not None for slot in self._slots):
            raise RuntimeError("cannot begin a forward with unconsumed selections")
        self._slots = [None for _ in range(LOOKAHEAD_DISTANCE)]
        self._forward_epoch = forward_epoch
        self._cache_epoch = cache_epoch

    def abort_forward(self) -> None:
        """Explicitly invalidate selections after cancellation or cache reset."""
        self._slots = [None for _ in range(LOOKAHEAD_DISTANCE)]
        self._forward_epoch = None
        self._cache_epoch = None

    def produce(self, source_layer: int, pages: torch.Tensor) -> bool:
        self._require_active()
        if source_layer < 0 or source_layer >= self._num_layers:
            raise ValueError("source_layer is out of range")
        consumer_layer = source_layer + LOOKAHEAD_DISTANCE
        if consumer_layer >= self._num_layers:
            return False
        if pages.ndim != 2 or pages.dtype not in (torch.int32, torch.int64):
            raise ValueError("pages must be an integer [rows,topk] tensor")
        slot = source_layer % LOOKAHEAD_DISTANCE
        if self._slots[slot] is not None:
            raise RuntimeError("lookahead slot would be overwritten before consume")
        self._slots[slot] = LookaheadSelection(
            pages=pages,
            source_layer=source_layer,
            consumer_layer=consumer_layer,
            forward_epoch=self._forward_epoch,  # type: ignore[arg-type]
            cache_epoch=self._cache_epoch,  # type: ignore[arg-type]
        )
        return True

    def consume(self, consumer_layer: int) -> torch.Tensor:
        self._require_active()
        if consumer_layer < LOOKAHEAD_START_LAYER:
            raise ValueError("layers 0 and 1 use synchronous selection")
        expected_source = selection_source_layer(consumer_layer)
        slot = consumer_layer % LOOKAHEAD_DISTANCE
        selection = self._slots[slot]
        if selection is None:
            raise RuntimeError("missing lookahead selection")
        if (
            selection.source_layer != expected_source
            or selection.consumer_layer != consumer_layer
            or selection.forward_epoch != self._forward_epoch
            or selection.cache_epoch != self._cache_epoch
        ):
            raise RuntimeError("stale or misrouted lookahead selection")
        self._slots[slot] = None
        return selection.pages

    def _require_active(self) -> None:
        if self._forward_epoch is None or self._cache_epoch is None:
            raise RuntimeError("begin_forward must be called first")
