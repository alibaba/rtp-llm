#include "rtp_llm/cpp/cache/CacheCapacityNegotiator.h"

#include <algorithm>
#include <limits>

#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

std::vector<size_t> computeTierBlockCounts(size_t                     capacity_bytes,
                                           const std::vector<size_t>& device_block_counts,
                                           const std::vector<size_t>& pool_strides) {
    RTP_LLM_CHECK(device_block_counts.size() == pool_strides.size());
    size_t weighted_bytes = 0;
    for (size_t i = 0; i < device_block_counts.size(); ++i) {
        RTP_LLM_CHECK(device_block_counts[i] > 0 && pool_strides[i] > 0);
        RTP_LLM_CHECK_WITH_INFO(device_block_counts[i]
                                    <= (std::numeric_limits<size_t>::max() - weighted_bytes) / pool_strides[i],
                                "BlockTreeCache weighted lower-tier budget overflow at group_set=%zu",
                                i);
        weighted_bytes += device_block_counts[i] * pool_strides[i];
    }
    std::vector<size_t> block_counts;
    block_counts.reserve(device_block_counts.size());
    for (size_t i = 0; i < device_block_counts.size(); ++i) {
        const size_t physical_blocks =
            static_cast<unsigned __int128>(capacity_bytes) * device_block_counts[i] / weighted_bytes;
        RTP_LLM_CHECK_WITH_INFO(
            physical_blocks >= 2 && physical_blocks <= static_cast<size_t>(std::numeric_limits<BlockIdxType>::max()),
            "BlockTreeCache tier capacity out of range: group_set=%zu budget_bytes=%zu device_blocks=%zu "
            "stride_bytes=%zu physical_blocks=%zu",
            i,
            capacity_bytes,
            device_block_counts[i],
            pool_strides[i],
            physical_blocks);
        block_counts.push_back(physical_blocks);
    }
    return block_counts;
}

std::vector<size_t> computeHostTierBlockCounts(size_t                             capacity_bytes,
                                               const std::vector<size_t>&         device_block_counts,
                                               const std::vector<size_t>&         pool_strides,
                                               const std::vector<CacheGroupType>& group_types,
                                               bool                               has_host_source) {
    RTP_LLM_CHECK(device_block_counts.size() == pool_strides.size()
                  && device_block_counts.size() == group_types.size());
    if (!has_host_source || device_block_counts.empty()) {
        return computeTierBlockCounts(capacity_bytes, device_block_counts, pool_strides);
    }

    std::vector<size_t> linear_idx;
    std::vector<size_t> other_idx;
    for (size_t i = 0; i < group_types.size(); ++i) {
        if (group_types[i] == CacheGroupType::LINEAR) {
            linear_idx.push_back(i);
        } else {
            other_idx.push_back(i);
        }
    }
    if (linear_idx.empty() || other_idx.empty()) {
        return computeTierBlockCounts(capacity_bytes, device_block_counts, pool_strides);
    }

    size_t total_weighted_bytes  = 0;
    size_t linear_weighted_bytes = 0;
    size_t sum_linear_strides    = 0;
    size_t min_other_bytes       = 0;
    for (size_t i = 0; i < device_block_counts.size(); ++i) {
        RTP_LLM_CHECK(device_block_counts[i] > 0 && pool_strides[i] > 0);
        RTP_LLM_CHECK_WITH_INFO(device_block_counts[i]
                                    <= (std::numeric_limits<size_t>::max() - total_weighted_bytes) / pool_strides[i],
                                "BlockTreeCache weighted lower-tier budget overflow at group_set=%zu",
                                i);
        const size_t group_bytes = device_block_counts[i] * pool_strides[i];
        total_weighted_bytes += group_bytes;
        if (group_types[i] == CacheGroupType::LINEAR) {
            linear_weighted_bytes += group_bytes;
            RTP_LLM_CHECK_WITH_INFO(pool_strides[i] <= std::numeric_limits<size_t>::max() - sum_linear_strides,
                                    "BlockTreeCache LINEAR stride sum overflow");
            sum_linear_strides += pool_strides[i];
        } else {
            RTP_LLM_CHECK_WITH_INFO(pool_strides[i] <= (std::numeric_limits<size_t>::max() - min_other_bytes) / 2,
                                    "BlockTreeCache non-LINEAR minimum budget overflow");
            min_other_bytes += 2 * pool_strides[i];
        }
    }

    const size_t proportional_linear_bytes = static_cast<size_t>(
        static_cast<unsigned __int128>(capacity_bytes) * linear_weighted_bytes / total_weighted_bytes);
    const size_t min_linear_bytes =
        sum_linear_strides <= std::numeric_limits<size_t>::max() / 2 ? 2 * sum_linear_strides : capacity_bytes;
    size_t linear_budget_cap = std::max(min_linear_bytes, capacity_bytes / 5);
    if (capacity_bytes > min_other_bytes) {
        linear_budget_cap = std::min(linear_budget_cap, capacity_bytes - min_other_bytes);
    }
    const size_t linear_budget_bytes = std::min(proportional_linear_bytes, linear_budget_cap);

    std::vector<size_t> linear_dev, linear_strides;
    linear_dev.reserve(linear_idx.size());
    linear_strides.reserve(linear_idx.size());
    for (size_t idx : linear_idx) {
        linear_dev.push_back(device_block_counts[idx]);
        linear_strides.push_back(pool_strides[idx]);
    }
    const auto linear_counts = computeTierBlockCounts(linear_budget_bytes, linear_dev, linear_strides);

    size_t used_linear_bytes = 0;
    for (size_t i = 0; i < linear_idx.size(); ++i) {
        used_linear_bytes += linear_counts[i] * linear_strides[i];
    }
    RTP_LLM_CHECK(used_linear_bytes <= capacity_bytes);
    const size_t other_budget_bytes = capacity_bytes - used_linear_bytes;

    std::vector<size_t> other_dev, other_strides;
    other_dev.reserve(other_idx.size());
    other_strides.reserve(other_idx.size());
    for (size_t idx : other_idx) {
        other_dev.push_back(device_block_counts[idx]);
        other_strides.push_back(pool_strides[idx]);
    }
    const auto other_counts = computeTierBlockCounts(other_budget_bytes, other_dev, other_strides);

    std::vector<size_t> result(device_block_counts.size(), 0);
    for (size_t i = 0; i < linear_idx.size(); ++i) {
        result[linear_idx[i]] = linear_counts[i];
    }
    for (size_t i = 0; i < other_idx.size(); ++i) {
        result[other_idx[i]] = other_counts[i];
    }
    return result;
}

}  // namespace rtp_llm
