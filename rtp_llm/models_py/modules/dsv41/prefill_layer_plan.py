"""Select prefill entry points after the model's layer stack has been wired."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from torch import Tensor

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv41.block import Block

PrefillLayerCall = Callable[..., Tensor]


class PrefillAttentionLayout(Enum):
    PADDED = auto()
    FLAT = auto()
    V41_FLAT = auto()


@dataclass(frozen=True)
class PrefillLayerEntry:
    call: PrefillLayerCall
    # Only an entry that accepts pending mHC inputs and outputs may participate.
    transition_block: Optional["Block"] = None


@dataclass(frozen=True)
class PrefillLayerPlan:
    calls: tuple[PrefillLayerCall, ...]
    post_boundaries: tuple[Optional[bool], ...]

    @classmethod
    def build(cls, layers: Iterable["Block"]) -> Optional["PrefillLayerPlan"]:
        from rtp_llm.models_py.modules.dsv41.hc.decode_transition import (
            has_delayed_post_connection,
        )

        entries = []
        for layer in layers:
            entry = layer.prefill_layer_entry()
            if entry is None:
                return None
            entries.append(entry)

        if not entries:
            return None
        boundaries = []
        for i, entry in enumerate(entries):
            block = entry.transition_block
            successor = (
                entries[i + 1].transition_block if i + 1 < len(entries) else None
            )
            boundaries.append(
                None
                if block is None
                else successor is not None
                and has_delayed_post_connection(block, successor)
            )
        return cls(tuple(entry.call for entry in entries), tuple(boundaries))
