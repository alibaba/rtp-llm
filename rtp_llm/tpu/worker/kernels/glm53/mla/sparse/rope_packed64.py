# SPDX-License-Identifier: Apache-2.0
"""Packed-64 RoPE cache layout helpers for GLM-5.3 sparse MLA."""

from __future__ import annotations

import os
from typing import NamedTuple

from rtp_llm.tpu.worker.runtime.batch_meta import as_bool

NOPE_SUBROWS = 4
LANE_BYTES = 128
ROPE_WORDS = 32
WORD_BYTES = 4
ROW_BYTES = WORD_BYTES * LANE_BYTES
SC_ROPE_ALIGN_BYTES = 16 * WORD_BYTES

ROPE_PACKED64_ENV = "TPU_ROPE_PACKED64"


def rope_packed64_enabled(env=None) -> bool:
    """门解析：absent/空 = OFF（缺省）；严格词表经共享权威 ``config_resolution.as_bool``——``"1"``/``"true"`` = ON、"""
    environ = os.environ if env is None else env
    raw = environ.get(ROPE_PACKED64_ENV)
    if raw is None or not str(raw).strip():
        return False
    return as_bool(str(raw), f"env {ROPE_PACKED64_ENV}")


def xla_unpadded_word_rows(rows: int) -> bool:
    """``rows`` 条 128-word 行/页是否避开 XLA ``(8, 128)`` HBM tile 零垫。"""
    return rows > 0 and (rows % 8 == 0 or (rows < 8 and (rows & (rows - 1)) == 0))


def tokens_per_row(token_bytes: int) -> int:
    """一条 ``ROW_BYTES`` 字节行共享的 token 数（= ``512 // token_bytes``）。"""
    return ROW_BYTES // token_bytes


def sc_packed_head_dim(unpadded_head_dim: int, page_size: int) -> int | None:
    """packed ROPE 的准入判定（上游 ``SparseMLAKVCacheSpec.create`` 的 SC 分支）。"""
    if unpadded_head_dim <= 0 or page_size <= 0:
        return None
    sc_head_dim = (unpadded_head_dim + SC_ROPE_ALIGN_BYTES - 1) // SC_ROPE_ALIGN_BYTES * SC_ROPE_ALIGN_BYTES
    if not (0 < sc_head_dim <= LANE_BYTES):
        return None
    if ROW_BYTES % sc_head_dim != 0:
        return None
    per_row = ROW_BYTES // sc_head_dim
    if page_size % per_row != 0:
        return None
    if not xla_unpadded_word_rows(page_size // per_row):
        return None
    return sc_head_dim


class RopeCachePlan(NamedTuple):
    """``rope_cache_plan`` 的裁决结果——ROPE cache 布局单源描述。"""

    form: str
    token_bytes: int
    tokens_per_row: int
    rope_words: int
    rows_per_page: int


def rope_cache_plan(unpadded_head_dim: int, page_size: int, env=None) -> RopeCachePlan:
    """门分发单点：absent=OFF → banded 现状面；ON → packed（不准入则响亮失败）。"""
    if not rope_packed64_enabled(env):
        if page_size <= 0 or page_size % NOPE_SUBROWS != 0:
            raise ValueError(f"banded ROPE rows need page_size % {NOPE_SUBROWS} == 0, got page_size={page_size}")
        return RopeCachePlan(
            form="banded", token_bytes=LANE_BYTES, tokens_per_row=NOPE_SUBROWS, rope_words=ROPE_WORDS,
            rows_per_page=page_size // NOPE_SUBROWS,
        )
    sc_dim = sc_packed_head_dim(unpadded_head_dim, page_size)
    if sc_dim is None:
        raise ValueError(
            f"{ROPE_PACKED64_ENV}=ON 但几何不准入 packed 形："
            f"unpadded_head_dim={unpadded_head_dim}, page_size={page_size}"
            "（要求 head_dim 按 64B 上取整后 ≤128B、整除 512B 行宽、页内"
            "容纳整行、且行数避开 XLA (8,128) tile 零垫）"
        )
    per_row = tokens_per_row(sc_dim)
    return RopeCachePlan(
        form="packed", token_bytes=sc_dim, tokens_per_row=per_row, rope_words=sc_dim // WORD_BYTES,
        rows_per_page=page_size // per_row,
    )
