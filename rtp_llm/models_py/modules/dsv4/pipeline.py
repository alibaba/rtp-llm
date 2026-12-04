"""DeepSeek-V4's local view of the resolved pipeline partition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from rtp_llm.ops.compute_ops import PyModelOutputs


MHC_INTERMEDIATE = "hidden_states"


@dataclass(frozen=True)
class Dsv4StagePlan:
    layer_ids: range
    num_layers: int
    pp_size: int = 1
    pp_rank: int = 0
    is_draft: bool = False
    tail_layer_ids: range | None = None

    def __post_init__(self) -> None:
        ids = self.layer_ids
        if (
            self.pp_size < 1
            or not 0 <= self.pp_rank < self.pp_size
            or self.num_layers < 0
            or ids.step != 1
            or not 0 <= ids.start <= ids.stop <= self.num_layers
            or (self.partitioned and ids.start == ids.stop)
        ):
            raise ValueError(f"Invalid DeepSeek-V4 pipeline placement: {self}")
        if not self.partitioned and ids != range(self.num_layers):
            raise ValueError("A complete DeepSeek-V4 model must own every layer")
        if self.is_draft and self.pp_rank != self.pp_size - 1:
            raise ValueError("DeepSeek-V4 draft belongs to the final PP stage")

    @property
    def partitioned(self) -> bool:
        return self.pp_size > 1 and not self.is_draft

    @property
    def owns_embedding(self) -> bool:
        return self.layer_ids.start == 0

    @property
    def owns_head(self) -> bool:
        return self.layer_ids.stop == self.num_layers

    def validate_draft_taps(self, ids: Sequence[int]) -> None:
        if not self.partitioned:
            return
        tail_layers = self.tail_layer_ids
        if tail_layers is None or tail_layers.stop != self.num_layers:
            raise ValueError(
                "DeepSeek-V4 pipeline requires the resolved final stage range"
            )
        off_stage = tuple(layer for layer in ids if layer not in tail_layers)
        if off_stage:
            raise ValueError(
                f"DeepSeek-V4 draft hidden taps {off_stage} must be on the final PP stage"
            )

    def weight_indices(self, loaded_layers: int) -> range:
        """Map owned global IDs to the loader's global slots or compact arrays."""
        if loaded_layers == self.num_layers:
            return self.layer_ids
        if loaded_layers == len(self.layer_ids):
            return range(loaded_layers)
        raise ValueError(
            f"DeepSeek-V4 received {loaded_layers} layer weight slots for "
            f"stage {self.pp_rank} with {len(self.layer_ids)} owned layers"
        )

    def resolve_incoming_carrier(
        self,
        tensors: Mapping[str, torch.Tensor] | None,
        input_ids: torch.Tensor,
        hc_mult: int,
        dim: int,
    ) -> torch.Tensor | None:
        if not self.partitioned:
            return None
        if self.owns_embedding:
            if tensors:
                raise ValueError(
                    "The first DeepSeek-V4 PP stage does not take a carrier"
                )
            return None
        return read_mhc_intermediate(tensors, input_ids, hc_mult, dim)


def make_mhc_intermediates(
    hidden_template: torch.Tensor, hc_mult: int, dim: int
) -> dict[str, torch.Tensor]:
    if (
        hidden_template.ndim != 2
        or hidden_template.size(1) != dim
        or hidden_template.dtype != torch.bfloat16
    ):
        raise ValueError(
            "DeepSeek-V4 PP warmup requires a BF16 [tokens, hidden] template"
        )
    return {
        MHC_INTERMEDIATE: hidden_template.new_zeros(
            (hidden_template.size(0), hc_mult, dim)
        )
    }


def read_mhc_intermediate(
    tensors: Mapping[str, torch.Tensor] | None,
    input_ids: torch.Tensor,
    hc_mult: int,
    dim: int,
) -> torch.Tensor:
    if tensors is None:
        raise ValueError("DeepSeek-V4 PP requires one hidden_states mHC intermediate")
    try:
        keys = set(tensors.keys())
        if keys != {MHC_INTERMEDIATE}:
            raise ValueError(
                "DeepSeek-V4 PP requires one hidden_states mHC intermediate"
            )
        hidden = tensors[MHC_INTERMEDIATE]
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(
            "DeepSeek-V4 PP requires one hidden_states mHC intermediate"
        ) from exc
    expected = (input_ids.numel(), hc_mult, dim)
    if (
        hidden.shape != expected
        or hidden.dtype != torch.bfloat16
        or hidden.device != input_ids.device
        or not hidden.is_contiguous()
    ):
        raise ValueError(
            f"DeepSeek-V4 PP expected contiguous BF16 carrier {expected} "
            f"on {input_ids.device}; got {tuple(hidden.shape)}, "
            f"{hidden.dtype}, {hidden.device}"
        )
    return hidden


def make_stage_output(hidden: torch.Tensor, owns_head: bool) -> PyModelOutputs:
    from rtp_llm.ops.compute_ops import PyModelOutputs

    if owns_head:
        return PyModelOutputs(hidden)
    # C++ transports only the named tensors for a non-final stage.
    hidden = hidden.contiguous()
    output = PyModelOutputs()
    output.pp_intermediates = {MHC_INTERMEDIATE: hidden}
    return output
