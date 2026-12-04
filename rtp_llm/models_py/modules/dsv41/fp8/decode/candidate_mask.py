"""Forward-local provenance and optional bitmap for sparse decode candidates."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CandidateMask:
    candidates: torch.Tensor
    flags: torch.Tensor | None
    block_size: int
    complete_prefix: bool = False
