"""DSv4 indexer FP8 KV-cache constants and trap helper (132B grouped layout)."""

from __future__ import annotations

import triton
import triton.language as tl

INDEXER_HEAD_DIM = 128
INDEXER_ENTRY_BYTES = 132
FP8_E4M3_MAX = 448.0


@triton.jit
def _trap_invalid_kv_access(TRAP_INVALID_KV_ACCESS: tl.constexpr) -> None:
    if TRAP_INVALID_KV_ACCESS:
        tl.inline_asm_elementwise(
            "trap; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
