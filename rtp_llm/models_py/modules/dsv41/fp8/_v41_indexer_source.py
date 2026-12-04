"""The key layout and data published together by a V4.1 KV source layer."""

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class IndexerKeySource(Generic[T]):
    layout: Literal["dense", "prefill_fp4", "decode_paged"]
    keys: T
