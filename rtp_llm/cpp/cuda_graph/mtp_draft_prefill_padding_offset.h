#pragma once

#include <cstddef>
#include <cstdint>

namespace rtp_llm {

// Build prefill_fused_rope_kvcache's padding_offset for MTP_DRAFT_PREFILL replay.
//
// Captured MTP draft prefill graphs freeze the kernel's per-request stride at
// `seq_len = tokens_per_bs` and launch `graph_token_capacity` token blocks.
// Each live token `j` of request `b` (`0 <= j < input_lengths[b]`) sits at
// packed index `t = cu[b] + j` and must map to `(batch_idx = b, seq_idx = j)`:
//   t + padding_offset[t] = b * tokens_per_bs + j
//   => padding_offset[t] = b * tokens_per_bs - cu[b].
//
// Padded tail tokens `t in [live_token_count, graph_token_capacity)` must not
// read past the captured batch dimension or write into any live request's Q or
// KV cache slot. Fixed-capacity request-lane MTP draft graphs reserve a
// sentinel row at `graph_batch_size` whose `cu_seqlens[graph_batch_size]` is
// `live_token_count` (disjoint Q destination at index `live_token_count`),
// `prefix_lengths[graph_batch_size] = 0`, and `kv_cache_offset[graph_batch_size]`
// maps to allocator-reserved block 0; every tail token routes to
// `(batch_idx = graph_batch_size, seq_idx = 0)`.
inline bool prepareMtpDraftPrefillPaddingOffset(const int32_t* input_lengths,
                                                size_t         input_lengths_capacity,
                                                int32_t*       padding_offset,
                                                size_t         padding_offset_capacity,
                                                int            live_batch_size,
                                                int            graph_batch_size,
                                                int            tokens_per_bs,
                                                int            live_token_count,
                                                int            graph_token_capacity) {
    if (input_lengths == nullptr || padding_offset == nullptr || live_batch_size <= 0 || graph_batch_size <= 0
        || live_batch_size > graph_batch_size || tokens_per_bs <= 0 || live_token_count <= 0
        || live_token_count > graph_token_capacity
        || input_lengths_capacity < static_cast<size_t>(live_batch_size)
        || padding_offset_capacity < static_cast<size_t>(graph_token_capacity)) {
        return false;
    }

    int packed_offset = 0;
    for (int batch_idx = 0; batch_idx < live_batch_size; ++batch_idx) {
        const int length = input_lengths[batch_idx];
        if (length < 0 || length > tokens_per_bs || length > live_token_count - packed_offset) {
            return false;
        }
        const int fixed_offset = batch_idx * tokens_per_bs - packed_offset;
        for (int j = 0; j < length; ++j) {
            padding_offset[packed_offset + j] = fixed_offset;
        }
        packed_offset += length;
    }
    if (packed_offset != live_token_count) {
        return false;
    }

    if (live_token_count < graph_token_capacity) {
        const int tail_tgt_token_idx = graph_batch_size * tokens_per_bs;
        for (int token_idx = live_token_count; token_idx < graph_token_capacity; ++token_idx) {
            padding_offset[token_idx] = tail_tgt_token_idx - token_idx;
        }
    }
    return true;
}

// Packed MTP draft graphs (`!usesFixedCapacityMtpDraftPrefillCudaGraph()`) do
// not reserve a sentinel row in FusedRopeKVCachePrefillOp, so any padded tail
// or live per-request length != captured stride `tokens_per_bs` can race or
// corrupt live Q/KV slots. Require exact full-stride coverage with zero tail.
inline bool canRunPackedMtpDraftPrefillWithCapturedStride(const int32_t* input_lengths_host,
                                                          size_t         input_lengths_capacity,
                                                          int            live_batch_size,
                                                          int            tokens_per_bs,
                                                          int            live_token_count,
                                                          int            graph_token_capacity) {
    if (live_batch_size <= 0 || tokens_per_bs <= 0 || live_token_count <= 0
        || live_token_count != graph_token_capacity) {
        return false;
    }
    if (static_cast<int64_t>(live_batch_size) * tokens_per_bs != static_cast<int64_t>(live_token_count)) {
        return false;
    }
    if (input_lengths_host != nullptr) {
        if (input_lengths_capacity < static_cast<size_t>(live_batch_size)) {
            return false;
        }
        for (int batch_idx = 0; batch_idx < live_batch_size; ++batch_idx) {
            if (input_lengths_host[batch_idx] != tokens_per_bs) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace rtp_llm
