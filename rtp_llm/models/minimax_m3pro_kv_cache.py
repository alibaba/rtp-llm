"""Physical cache entries for MiniMax-M3Pro sparse attention."""

import os

from rtp_llm.ops import (
    CacheCapacityPolicyDesc,
    CacheCpPolicyDesc,
    CacheMemoryPlacement,
    CacheMemoryPolicyDesc,
    CpBlockMappingMode,
    CacheTailPolicyDesc,
    DataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)

MAIN_KV_TAG = "m3pro_kv"
INDEX_K_TAG = "m4_index_k4"
INDEX_TAIL_TAG = "m4_index_tail"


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

    def main():
        desc = page(MAIN_KV_TAG, kv_heads * head_dim + 4)
        host_blocks = int(os.environ.get("RTP_LLM_M3PRO_HOST_MAIN_BLOCKS", "0"))
        if host_blocks:
            if host_blocks < 2:
                raise ValueError("M4 host Main KV needs at least two physical blocks")
            memory = CacheMemoryPolicyDesc()
            memory.placement = CacheMemoryPlacement.HOST_PINNED
            desc.memory = memory
            capacity = CacheCapacityPolicyDesc()
            capacity.explicit_block_num = host_blocks
            capacity.charge_to_paged_budget = False
            desc.capacity = capacity
        return desc

    def tail():
        desc = KVCacheSpecDesc()
        desc.tag = INDEX_TAIL_TAG
        desc.cache_type = KVCacheSpecType.OPAQUE_STATE
        desc.is_state_cache = True
        desc.dtype = DataType.TYPE_BF16
        desc.entry_dtype = DataType.TYPE_BF16
        desc.entry_elems = index_dim
        desc.entry_count_mode = OpaqueBlockEntryCountMode.STATE_RING
        # A fixed 16-entry ring covers a partial four-token window plus
        # speculative writes and has identical geometry on Prefill and Decode.
        desc.compression_ratio = 8
        desc.state_ring_overlap = 1
        cp = CacheCpPolicyDesc()
        # All Prefill ranks restore the same logical Index K rows. Replicate
        # the small rolling state on 16-token blocks so chunk planning and
        # P/D transfer can address it in the base cache key space.
        cp.mapping = CpBlockMappingMode.NONE
        desc.cp = cp
        policy = CacheTailPolicyDesc()
        policy.active_tail_blocks = 2
        desc.tail = policy
        return desc

    # CacheConfigCreator counts entries over the original 16-token page.
    # Kernels address this opaque payload as four packed 72-byte keys.
    index_bytes = index_dim // 2 + index_dim // 16
    if index_bytes % 4:
        raise ValueError("M4 compressed Index K needs a whole-byte page stride")
    return [
        [main(), page(INDEX_K_TAG, index_bytes // 4), tail()]
        for _ in range(layer_count)
    ]
