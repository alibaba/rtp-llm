"""Prefill FP4 key storage shared by the producer, scorer and CP transport."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PrefillIndexerKeys:
    """Raw FP4 index-K bytes: ``quant`` is the packed payload, ``scale`` the packed-UE8M0 int32 scales."""

    quant: torch.Tensor  # [N, 64] int8 packed e2m1 payload
    scale: torch.Tensor  # [N] int32 packed UE8M0 scales

    def __len__(self) -> int:
        return self.quant.shape[0]
