"""Per-forward MoE view of the engine-selected decode execution."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterator, Optional, Tuple

import torch

if TYPE_CHECKING:
    from rtp_llm.ops.compute_ops import (
        DecodeExecutionMode,
        DecodeExecutionPhase,
        PyModelInputs,
    )


@dataclass(frozen=True)
class DecodeMoePlan:
    """Immutable host plan describing eager or graph decode execution."""

    mode: DecodeExecutionMode
    phase: DecodeExecutionPhase
    bucket: int
    token_width: int
    valid_rows: torch.Tensor

    @classmethod
    def from_inputs(cls, inputs: PyModelInputs) -> DecodeMoePlan | None:
        try:
            execution = inputs.decode_execution
        except AttributeError:
            execution = None
        if execution is None:
            return None
        from rtp_llm.ops.compute_ops import DecodeExecutionMode

        if execution.mode not in (
            DecodeExecutionMode.EAGER,
            DecodeExecutionMode.GRAPH,
        ):
            raise ValueError(f"Invalid decode execution mode: {execution.mode}")
        return cls(
            execution.mode,
            execution.phase,
            int(execution.bucket),
            int(execution.token_width),
            inputs.decode_row_validity,
        )

    @property
    def fixed(self) -> bool:
        from rtp_llm.ops.compute_ops import DecodeExecutionMode

        return self.mode == DecodeExecutionMode.GRAPH

    def validate_rows(self, x: torch.Tensor) -> None:
        mask = self.valid_rows
        if (
            not torch.is_tensor(mask)
            or mask.shape != (x.size(0),)
            or mask.dtype != torch.bool
            or mask.device != x.device
        ):
            raise ValueError("Decode validity must be a device bool per row")
        if self.fixed and (
            self.bucket <= 0
            or self.token_width <= 0
            or self.bucket * self.token_width != x.size(0)
        ):
            raise ValueError("Decode rows must match the planned bucket and width")


_EAGER_A2A_RECV_COUNTS_CACHE: ContextVar[
    Optional[Dict[Tuple[int, int, int], list[int]]]
] = ContextVar("eager_a2a_recv_counts_cache", default=None)


@contextmanager
def cache_eager_a2a_recv_counts() -> Iterator[Dict[Tuple[int, int, int], list[int]]]:
    """Share validated eager A2A recv_counts within one forward pass."""
    current = _EAGER_A2A_RECV_COUNTS_CACHE.get()
    if current is not None:
        yield current
        return
    cache: Dict[Tuple[int, int, int], list[int]] = {}
    token = _EAGER_A2A_RECV_COUNTS_CACHE.set(cache)
    try:
        yield cache
    finally:
        _EAGER_A2A_RECV_COUNTS_CACHE.reset(token)


def get_eager_a2a_recv_counts_cache() -> (
    Optional[Dict[Tuple[int, int, int], list[int]]]
):
    return _EAGER_A2A_RECV_COUNTS_CACHE.get()
