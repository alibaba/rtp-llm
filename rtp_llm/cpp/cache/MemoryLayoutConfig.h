
#pragma once

#include <tuple>

#include "rtp_llm/cpp/cache/KVCacheSpecType.h"
#include "rtp_llm/models_py/bindings/core/Types.h"

namespace rtp_llm {

struct MemoryLayoutConfig {
    uint32_t layer_num = 0;
    uint32_t block_num = 0;

    rtp_llm::DataType dtype = rtp_llm::TYPE_INVALID;
    // Copied from this group's KVCacheSpec, independently of model-level attention flags.
    KVCacheSpecType cache_type = KVCacheSpecType::MultiHeadAttention;

    // ---- Offsets within BlockPool global buffer ----
    size_t kv_cache_offset_bytes = 0;
    size_t kv_scale_offset_bytes = 0;

    // ---- Pool sizes ----
    size_t kv_block_pool_size_bytes = 0;
    size_t kv_scale_pool_size_bytes = 0;
    size_t total_size_bytes         = 0;

    // ---- Per-block strides (one layer) ----
    size_t kv_block_stride_bytes = 0;
    size_t kv_scale_stride_bytes = 0;
    size_t block_stride_bytes    = 0;

    // For partitioning / kernels (KV separation info)
    size_t k_block_stride_bytes = 0;
    size_t v_block_stride_bytes = 0;
    size_t k_scale_stride_bytes = 0;
    size_t v_scale_stride_bytes = 0;

    // TODO(xinfei.sxf) rm head info
    size_t local_head_num_kv  = 0;
    size_t seq_size_per_block = 0;

    // Number of kernel pages in one physical allocation. LayerKVCache owns the
    // kernel-page projection; MemoryLayoutStrategy retains physical block IDs.
    size_t kernel_blocks_per_kv_block = 1;

    bool enable_kv_scale         = false;

    bool sameBlockLayout(const MemoryLayoutConfig& other) const {
        const auto fields = [](const MemoryLayoutConfig& layout) {
            return std::tie(layout.layer_num,
                            layout.dtype,
                            layout.cache_type,
                            layout.kv_block_stride_bytes,
                            layout.kv_scale_stride_bytes,
                            layout.k_block_stride_bytes,
                            layout.v_block_stride_bytes,
                            layout.k_scale_stride_bytes,
                            layout.v_scale_stride_bytes,
                            layout.local_head_num_kv,
                            layout.seq_size_per_block,
                            layout.kernel_blocks_per_kv_block,
                            layout.enable_kv_scale);
        };
        return fields(*this) == fields(other);
    }

    bool hasScale() const {
        return enable_kv_scale && kv_scale_pool_size_bytes > 0;
    }
};

}  // namespace rtp_llm
