#include "rtp_llm/cpp/cache/PPTopologyValidator.h"

#include <algorithm>
#include <cstring>

#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {

std::vector<StageCacheSnapshot> PPSnapshotCollector::collect() {
    const auto payload    = local_.serialize();
    const auto local_size = torch::tensor({static_cast<int64_t>(payload.size())}, torch::kInt64);
    auto       sizes      = torch::empty({pp_size_}, torch::kInt64);
    execAllGather({{sizes}, ParallelMode::PP, {local_size}, false});

    // The existing tensor all-gather stages CPU buffers through NCCL and copies them back before returning.
    const auto* size_data = sizes.data_ptr<int64_t>();
    const auto  max_size  = *std::max_element(size_data, size_data + pp_size_);
    auto        send      = torch::zeros({max_size}, torch::kUInt8);
    std::memcpy(send.data_ptr(), payload.data(), payload.size());
    auto received = torch::empty({pp_size_, max_size}, torch::kUInt8);
    execAllGather({{received}, ParallelMode::PP, {send}, false});

    const auto*                     data = received.data_ptr<uint8_t>();
    std::vector<StageCacheSnapshot> stages;
    stages.reserve(static_cast<size_t>(pp_size_));
    for (size_t s = 0; s < static_cast<size_t>(pp_size_); ++s) {
        try {
            stages.push_back(StageCacheSnapshot::deserialize(
                std::string(reinterpret_cast<const char*>(data + s * max_size), size_data[s])));
        } catch (const std::exception& e) {
            RTP_LLM_FAIL("PP snapshot exchange: stage %zu payload rejected: %s", s, e.what());
        }
    }
    return stages;
}

NegotiatedCapacity PPCacheCapacityNegotiator::negotiate(const CacheConfig&          topology,
                                                        uint32_t                    local_block_num,
                                                        const BlockTreeCacheSizing& block_tree_sizing,
                                                        const RuntimeConfig&        runtime_config) {
    /**
     * Size a throwaway copy, exchange stage-aligned snapshots, and reduce all
     * owner stages to the same per-tag minima without mutating the input.
     */
    CacheConfig sized = topology;
    sized.mtp_sub_configs.clear();
    sized.finalizeBlockNums(local_block_num, runtime_config);
    auto                snapshot = StageCacheSnapshot::captureLocalStage(sized, block_tree_sizing);
    PPSnapshotCollector collector(std::move(snapshot), pp_size_);
    auto                validation = validatePPTopology(collector.collect());
    if (!validation.ok) {
        RTP_LLM_FAIL("PP cache topology validation failed: %s", validation.error.c_str());
    }
    RTP_LLM_LOG_INFO("PP cache negotiation: local block_num %u -> agreed paged %u over %zu canonical groups",
                     local_block_num,
                     validation.agreed.paged_block_num,
                     validation.canonical_groups.size());
    return std::move(validation.agreed);
}

}  // namespace rtp_llm
