# SPDX-License-Identifier: Apache-2.0
"""MoE permute and combine dispatch selection (SparseCore vs dense fallback)."""

from __future__ import annotations

import dataclasses
import sys
import types

import jax
import jax.numpy as jnp

__all__ = [
    "counting_sort_positions", "counting_sort_scatter_max_rows", "resolve_sc_threshold",
    "single_sort_permutation", "use_counting_sort", "use_single_sort", "try_sparse_core_combine",
]

_ONEHOT_AUTO_CAP = 512
_SINGLE_SORT_MAX_ROWS = 2048
_COUNTING_SORT_BLOCK = 512
_COUNTING_SORT_SCATTER_MAX_ROWS = _COUNTING_SORT_BLOCK


@dataclasses.dataclass
class _CombineDispatchState:
    combine_mode: str = "auto"
    single_sort: bool = True
    counting_sort: bool = False


_STATE = _CombineDispatchState()


def _norm(value) -> str:
    if value is True:
        return "1"
    if value is False:
        return "0"
    return str(value).strip().lower()


def configure(combine=None, single_sort=None, counting_sort=None) -> None:
    """Inject init-config dispatch knobs (None or blank string leaves current value)."""
    if combine is not None and str(combine).strip() != "":
        _STATE.combine_mode = _norm(combine)
    if single_sort is not None and str(single_sort).strip() != "":
        _STATE.single_sort = _norm(single_sort) not in ("0", "false", "off")
    if counting_sort is not None and str(counting_sort).strip() != "":
        _STATE.counting_sort = _norm(counting_sort) not in ("0", "false", "off")


def _get_tpu_and_sc_info():
    try:
        from jax.experimental.pallas import tpu as pltpu

        tpu_info = pltpu.get_tpu_info()
        return tpu_info, tpu_info.sparse_core
    except (ValueError, RuntimeError, ImportError):
        return None, None


def resolve_sc_threshold() -> int:
    """Minimum row count for SC gather-reduce: ``min(SC block rows - 1, 512)``."""
    _, sc_info = _get_tpu_and_sc_info()
    if sc_info is None:
        return 0
    return min(sc_info.num_lanes * sc_info.num_cores * sc_info.num_subcores - 1, _ONEHOT_AUTO_CAP)


def single_sort_permutation(sort_keys: jax.Array, topk: int):
    """Single packed sort -> ``(sorted_indices, revert, token_ids)``."""
    pos = jnp.arange(sort_keys.shape[0], dtype=jnp.int32)
    flat_bits = max(1, int(pos.shape[0] - 1).bit_length())
    packed = jax.lax.sort(jnp.left_shift(sort_keys, flat_bits) | pos, is_stable=False)
    sorted_indices = jnp.bitwise_and(packed, (1 << flat_bits) - 1)
    revert = jnp.zeros_like(pos).at[sorted_indices].set(pos, unique_indices=True)
    return sorted_indices, revert, sorted_indices // topk


def use_single_sort(rows: int, local_num_experts: int, topk: int) -> bool:
    """Gate check for single-sort permute."""
    if not _STATE.single_sort or topk < 1 or rows <= 0:
        return False
    flat_bits = max(1, (rows - 1).bit_length())
    return rows <= _SINGLE_SORT_MAX_ROWS and ((local_num_experts + 1).bit_length() + flat_bits < 31)


def counting_sort_scatter_max_rows() -> int:
    """Max row count for scatter-based counting sort permutation."""
    return _COUNTING_SORT_SCATTER_MAX_ROWS


def use_counting_sort(rows: int, local_num_experts: int) -> bool:
    """Gate check for counting-sort permute."""
    return _STATE.counting_sort and local_num_experts >= 1 and 0 < rows <= _SINGLE_SORT_MAX_ROWS


def counting_sort_positions(sort_keys: jax.Array, num_buckets: int):
    """Stable counting sort: row -> its position in the sorted order."""
    m = sort_keys.shape[0]
    block = min(_COUNTING_SORT_BLOCK, m)
    if num_buckets > block:
        return None, None
    pad = -m % block
    if pad:
        sort_keys = jnp.pad(sort_keys, (0, pad), constant_values=num_buckets)
    onehot = jax.nn.one_hot(sort_keys.reshape(-1, block), num_buckets, dtype=jnp.bfloat16)
    lower = jnp.concatenate(
        [jnp.ones((1, block), jnp.bfloat16), jnp.tril(jnp.ones((block, block), jnp.bfloat16), -1)], axis=0
    )
    both = jnp.einsum("ij,bje->bie", lower, onehot, preferred_element_type=jnp.float32)
    hist, rank = both[:, 0, :], both[:, 1:, :]
    upper_buckets = jnp.triu(jnp.ones((num_buckets, num_buckets), jnp.bfloat16), 1)
    hi_kw = dict(precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32)
    if hist.shape[0] == 1:
        counts = hist[0]
        base = jnp.einsum("e,ef->f", counts, upper_buckets, **hi_kw)[None, :]
    else:
        counts = hist.sum(axis=0)
        bucket_offset = jnp.einsum("e,ef->f", counts, upper_buckets, **hi_kw)
        if hist.shape[0] <= _COUNTING_SORT_BLOCK:
            lower_blocks = jnp.tril(jnp.ones((hist.shape[0], hist.shape[0]), jnp.bfloat16), -1)
            block_offset = jnp.einsum("ab,be->ae", lower_blocks, hist, **hi_kw)
        else:
            block_offset = jnp.cumsum(hist, axis=0) - hist
        base = block_offset + bucket_offset
    pos = ((base[:, None, :] + rank) * onehot).sum(axis=2)
    return pos.reshape(-1)[:m].astype(jnp.int32), counts.astype(jnp.int32)


def try_sparse_core_combine(
    gmm2_res: jax.Array, revert_indices: jax.Array, topk_weights_flat: jax.Array,
    valid_mask_flat: jax.Array, *, topk: int, num_tokens: int,
):
    """Dispatch SparseCore v3 gather-reduce when eligible; otherwise return None."""
    if _STATE.combine_mode == "plain":
        return None
    rows = int(gmm2_res.shape[0])
    if not (2 <= topk and topk != 8) or gmm2_res.dtype != jnp.bfloat16 or gmm2_res.ndim != 2 or rows > (1 << 20):
        return None
    if _STATE.combine_mode == "auto" and rows <= resolve_sc_threshold():
        return None
    tpu_info, sc_info = _get_tpu_and_sc_info()
    if tpu_info is None or sc_info is None or sc_info.num_lanes != 16:
        return None
    hidden = int(gmm2_res.shape[-1])
    if hidden % tpu_info.num_lanes != 0:
        return None
    dtype_bytes = jax.dtypes.itemsize_bits(gmm2_res.dtype) // 8
    if gmm2_res.size * dtype_bytes * 2 < tpu_info.vmem_capacity_bytes * 0.6:
        return None
    try:
        from rtp_llm.tpu.worker.kernels.gmm.sparse_core import (
            ragged_gather_reduce as _sc_v3,
            token_block_alignment as _token_block_alignment,
        )
    except ImportError:
        return None
    alignment = _token_block_alignment(hidden, tpu_info)
    padded_tokens = -(-num_tokens // alignment) * alignment
    if num_tokens < alignment or padded_tokens * 2 > num_tokens * 3:
        return None
    return _sc_v3(gmm2_res, revert_indices, topk_weights_flat, valid_mask_flat, reduce_group_size=topk)


class _CombineDispatchModule(types.ModuleType):
    """Module proxy exposing legacy state attributes backed by ``_STATE``."""

    @property
    def _COMBINE_MODE(self) -> str:
        return _STATE.combine_mode

    @_COMBINE_MODE.setter
    def _COMBINE_MODE(self, value: str) -> None:
        _STATE.combine_mode = value

    @property
    def _SINGLE_SORT(self) -> bool:
        return _STATE.single_sort

    @_SINGLE_SORT.setter
    def _SINGLE_SORT(self, value: bool) -> None:
        _STATE.single_sort = value

    @property
    def _COUNTING_SORT(self) -> bool:
        return _STATE.counting_sort

    @_COUNTING_SORT.setter
    def _COUNTING_SORT(self, value: bool) -> None:
        _STATE.counting_sort = value


if __name__ in sys.modules:
    sys.modules[__name__].__class__ = _CombineDispatchModule
