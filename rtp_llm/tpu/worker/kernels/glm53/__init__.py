# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 DSA kernels facade backed by ``tokamax`` wheel + documented gap kernels."""

import importlib
from typing import Any

from .._whl_loader import import_tokamax


def _kv_append_mod() -> Any:
    return importlib.import_module(".deepseek_v4.streamindex_topk.kv_cache_append", __name__)


def _topk_mod() -> Any:
    return importlib.import_module(".deepseek_v4.streamindex_topk.streamindex_topk", __name__)


def _sparse_mla_mod() -> Any:
    return importlib.import_module(".mla.sparse.kernel", __name__)


_TOPK_TOKAMAX = "_src.ops.topk.pallas_mosaic_tpu_kernel"
_KV_TOKAMAX = "_src.ops.masked_dense_mla.kv_cache_utils"

_LOADERS = {
    "coalesced_kv_append": lambda: _kv_append_mod().coalesced_kv_append,
    "get_kv_cache_shape": lambda: _topk_mod().get_kv_cache_shape,
    "scatter_rows": lambda: _kv_append_mod().scatter_rows,
    "streamindex_topk": lambda: _topk_mod().streamindex_topk,
    "sparse_ragged_paged_attention": lambda: _sparse_mla_mod().sparse_ragged_paged_attention,
    "BITS_NEG_INF": lambda: import_tokamax(_TOPK_TOKAMAX).BITS_NEG_INF,
    "sparsecore_topk": lambda: import_tokamax(_TOPK_TOKAMAX).sparsecore_topk,
    "sparsecore_topk_dcp_merge": lambda: import_tokamax(_TOPK_TOKAMAX).sparsecore_topk_dcp_merge,
    "KVCacheLayout": lambda: import_tokamax(_KV_TOKAMAX).KVCacheLayout,
    "KVCacheType": lambda: import_tokamax(_KV_TOKAMAX).KVCacheType,
    "SparseMLAKVCacheSpec": lambda: import_tokamax(_KV_TOKAMAX).SparseMLAKVCacheSpec,
    "pack_tokens": lambda: import_tokamax(_KV_TOKAMAX).pack_tokens,
    "update_sparse_mla_kv_cache": lambda: import_tokamax(_KV_TOKAMAX).update_sparse_mla_kv_cache,
    "update_sparse_mla_kv_cache_jax": lambda: import_tokamax(_KV_TOKAMAX).update_sparse_mla_kv_cache_jax,
    "masked_dense_ragged_paged_attention": (
        lambda: import_tokamax("_src.ops.masked_dense_mla.pallas_mosaic_tpu_kernel")
        .masked_dense_ragged_paged_attention
    ),
    "generate_mask_sc": lambda: import_tokamax("_src.ops.masked_dense_mla.csa_mask").generate_mask_sc,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
