"""Physical cache entries for MiniMax-M3Pro sparse attention."""

from rtp_llm.ops import (
    DataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)

MAIN_KV_TAG = "m3pro_kv"
INDEX_K_TAG = "m3pro_index_k"


def build_m3pro_kv_cache_descs(
    layer_count: int, kv_heads: int, head_dim: int, index_dim: int
):
    """Return one FP8 K/scale and one packed NVFP4 index-K pool per layer.

    V aliases the first ``value_head_dim`` non-RoPE channels of main K; it
    does not require another physical cache entry. The main entry appends a
    FP32 token scale. Index K stores two E2M1 values per byte plus one E4M3
    scale per 16 values. Kernels interpret both pages as a payload plane
    followed by a scale plane.
    """
    if min(layer_count, kv_heads, head_dim, index_dim) <= 0:
        raise ValueError(
            "MiniMax-M3Pro cache dimensions and layer count must be positive"
        )
    if index_dim % 16:
        raise ValueError("MiniMax-M3Pro index dimension must be divisible by 16")

    def page(tag: str, entry_bytes: int) -> KVCacheSpecDesc:
        desc = KVCacheSpecDesc()
        desc.tag = tag
        desc.cache_type = KVCacheSpecType.OPAQUE_KV
        desc.dtype = DataType.TYPE_UINT8
        desc.entry_dtype = DataType.TYPE_UINT8
        desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
        desc.compression_ratio = 1
        desc.entry_elems = entry_bytes
        return desc

    main_bytes = kv_heads * head_dim + 4
    index_bytes = index_dim // 2 + index_dim // 16
    return [
        [page(MAIN_KV_TAG, main_bytes), page(INDEX_K_TAG, index_bytes)]
        for _ in range(layer_count)
    ]
