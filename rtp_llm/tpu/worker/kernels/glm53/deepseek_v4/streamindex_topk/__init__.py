# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU-Friendly StreamIndex Top-K kernel (U-A1 gap kernel + ``tokamax`` shared helpers)."""

from tokamax._src.ops.lightning_indexer.kernel import (bref_override, config, metadata)
from tokamax._src.ops.lightning_indexer.kernel.config import (DEFAULT_BUFFER_COUNT, KVLayout, MlaCase)
from . import (kv_cache_append, kv_cache_utils)
from .kv_cache_append import (
    cache_page_size, coalesced_kv_append, scatter_rows, scatter_rows_reference,
)
from .kv_cache_utils import (get_dcp_page_and_slot, get_dst_rows, get_page_and_slot)
from .streamindex_topk import (
    DCP_AXIS_NAME, DEFAULT_VMEM_LIMIT_BYTES, cp_global_to_local, cp_local_length,
    cp_local_to_global, cp_owner_rank, cp_rank_as_data, get_kv_cache_shape, streamindex_topk,
)

__all__ = [
    "bref_override", "config", "kv_cache_append", "kv_cache_utils", "metadata", "MlaCase", "KVLayout",
    "DEFAULT_BUFFER_COUNT", "DEFAULT_VMEM_LIMIT_BYTES", "DCP_AXIS_NAME", "cache_page_size",
    "coalesced_kv_append", "cp_local_to_global", "cp_local_length", "cp_owner_rank", "cp_global_to_local",
    "cp_rank_as_data", "get_dcp_page_and_slot", "get_dst_rows", "get_kv_cache_shape", "get_page_and_slot",
    "scatter_rows", "scatter_rows_reference", "streamindex_topk",
]
