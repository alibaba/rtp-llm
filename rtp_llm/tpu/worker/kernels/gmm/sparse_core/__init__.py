# SPDX-License-Identifier: Apache-2.0
"""SparseCore ragged MoE token-movement facade backed by ``tokamax`` and ``tpu-inference``."""

from typing import Any, Optional

from ..._whl_loader import import_tokamax, import_tpu_inference

_RGR = "_src.ops.ragged_gather_reduce.pallas_mosaic_tpu_kernel"
_RG2 = "kernels.sparse_core.ragged_gather_v2"
_CMH = "kernels.sparse_core.core_map_helper"

_LOADERS = {
    "partition_counts": lambda: import_tokamax(_RGR).partition_counts,
    "token_block_alignment": lambda: import_tokamax(_RGR).token_block_alignment,
    "calculate_col_size_v2": lambda: import_tpu_inference(_RG2).calculate_col_size,
    "ragged_gather_v2": lambda: import_tpu_inference(_RG2).ragged_gather_v2,
    "core_map_kernel": lambda: import_tpu_inference(_CMH).kernel,
    "core_map_helper": lambda: import_tpu_inference(_CMH),
}

__all__ = sorted(
    tuple(_LOADERS)
    + (
        "get_sparse_core_info",
        "ragged_gather_reduce",
        "ragged_gather_reduce_v2",
        "ragged_gather_reduce_v3",
    )
)


def get_sparse_core_info() -> Any:
    """Return active TPU SparseCore descriptor, or ``None`` if unavailable."""
    from jax.experimental.pallas import tpu as pltpu

    return pltpu.get_tpu_info().sparse_core


def ragged_gather_reduce(
    x: Any,
    indices: Any,
    topk_weights: Any,
    valid_rows_mask: Any,
    reduce_group_size: int,
    *,
    num_column_partitions: Optional[int] = None,
) -> Any:
    """Destination-major SparseCore ragged gather-reduce via ``tokamax`` with v6e/XLA fallback."""
    tok_mod = import_tokamax("_src.ops.ragged_gather_reduce.pallas_mosaic_tpu_kernel")
    reason = tok_mod.get_unsupported_reason(
        x.shape[0], x.shape[-1], x.dtype, reduce_group_size
    )
    if reason is None:
        return tok_mod.ragged_gather_reduce(
            x,
            indices,
            topk_weights,
            valid_rows_mask,
            reduce_group_size,
            num_column_partitions=num_column_partitions,
        )
    if num_column_partitions is None:
        ti_mod = import_tpu_inference("kernels.sparse_core.ragged_gather_reduce_v3")
        return ti_mod.ragged_gather_reduce(
            x, indices, topk_weights, valid_rows_mask, reduce_group_size
        )
    ref_mod = import_tokamax("_src.ops.ragged_gather_reduce.reference")
    return ref_mod.ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )


ragged_gather_reduce_v2 = ragged_gather_reduce
ragged_gather_reduce_v3 = ragged_gather_reduce


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
