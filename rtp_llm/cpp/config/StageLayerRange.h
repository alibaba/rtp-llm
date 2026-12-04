#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/RankLayout.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

struct LayerRange {
    uint32_t begin = 0;
    uint32_t size  = 0;

    uint32_t end() const {
        return begin + size;
    }
};

/** Main-model layer range [begin, begin + size) owned by one PP stage. */
using StageLayerRange = LayerRange;

/** Use shared main-model counts so cache and execution agree on layer ownership. */
inline StageLayerRange stageLayerRange(const ParallelismConfig& config, int64_t stage, int64_t total_layers) {
    if (config.pp_size <= 1) {
        return {0, static_cast<uint32_t>(total_layers)};
    }
    const auto& counts = config.pp_stage_layer_counts;
    RTP_LLM_CHECK_WITH_INFO(stage >= 0 && stage < config.pp_size
                                && counts.size() == static_cast<std::size_t>(config.pp_size),
                            "invalid PP stage or layer partition");
    int64_t     begin  = 0;
    for (int64_t s = 0; s < stage; ++s) {
        begin += counts[static_cast<std::size_t>(s)];
    }
    return {static_cast<uint32_t>(begin), static_cast<uint32_t>(counts[static_cast<std::size_t>(stage)])};
}

inline std::vector<LayerRange> ppStageModuleLayerRanges(const ParallelismConfig& config,
                                                       int64_t                  main_layer_count,
                                                       std::optional<int64_t>   draft_layer_count = std::nullopt) {
    constexpr auto max_layer_count = std::numeric_limits<uint32_t>::max();
    RTP_LLM_CHECK_WITH_INFO(main_layer_count >= 0 && main_layer_count <= max_layer_count,
                            "invalid main-model layer count");
    const auto main = stageLayerRange(config, config.pp_rank, main_layer_count);
    RTP_LLM_CHECK_WITH_INFO(main.begin <= main_layer_count && main.size <= main_layer_count - main.begin,
                            "PP stage range exceeds the main-model layer count");
    std::vector<LayerRange> local_ranges{main};
    if (draft_layer_count) {
        RTP_LLM_CHECK_WITH_INFO(*draft_layer_count >= 0 && *draft_layer_count <= max_layer_count - main_layer_count,
                                "invalid draft layer count");
        const bool is_last_stage = config.pp_size <= 1 || RankLayout::fromParallelismConfig(config).isLastStage();
        RTP_LLM_CHECK_WITH_INFO(!is_last_stage || *draft_layer_count == 0 || main.end() == main_layer_count,
                                "draft backing must follow the main model on the last PP stage");
        local_ranges.push_back({0, is_last_stage ? static_cast<uint32_t>(*draft_layer_count) : 0u});
    }
    return local_ranges;
}

}  // namespace rtp_llm
