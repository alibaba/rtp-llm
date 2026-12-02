#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/KVCacheSpec.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/LinearReplayPlan.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/utils/StringUtil.h"

namespace rtp_llm {

using PPBlockNumOverrides = std::unordered_map<std::string, uint32_t>;

// Residency (memory_placement) and budget (charge_to_paged_budget) are independent.
inline void checkGroupResidencyBudget(const CacheGroupPolicy& policy, const std::string& tag) {
    RTP_LLM_CHECK_WITH_INFO(
        !(policy.memory_placement != CacheMemoryPlacement::DEVICE && policy.charge_to_paged_budget),
        "cache group '%s' is host-resident (memory_placement=%d) but still charges the paged HBM budget; "
        "host-resident pools must set capacity.charge_to_paged_budget=false",
        tag.c_str(),
        static_cast<int>(policy.memory_placement));
}

struct LinearPrefillPoolRatio {
    static constexpr uint32_t kMaxPhysicalBlocks = std::numeric_limits<int32_t>::max();

    uint32_t reference_pages  = 0;
    uint32_t reference_states = 0;
    uint32_t min_states       = 0;

    // Apply the ratio to usable pages, then add the LINEAR pool's block zero.
    uint64_t physicalBlocks(uint32_t physical_pages) const {
        const auto usable_pages = physical_pages - 1;
        const auto scaled       = static_cast<uint64_t>(usable_pages) * reference_states;
        const auto states       = (scaled + reference_pages - 1) / reference_pages;
        return 1 + std::max<uint64_t>(states, std::min(min_states, usable_pages));
    }
};

struct CacheConfig {
private:
    /** Group tags describe the model's logical topology. Layer bindings identify groups with local storage. */
    std::shared_ptr<const CacheTopology> cache_topology;

public:
    int     cache_min_replay_tokens = 1;
    int64_t cache_key_hash_seed     = 0;

    int maxPrefixReuseTokens(int prompt_tokens) const {
        return std::max(0, prompt_tokens - std::max(1, cache_min_replay_tokens));
    }

    bool use_typed_cache_regions                  = false;
    bool use_opaque_kv_cache_store                = false;
    bool disable_decode_first_malloc_device_reuse = false;
    /** Keep the target's group transfer policy in the MTP cache config. */
    bool model_has_multiple_cache_groups = false;
    // Resolved before allocator construction. Only FULL/BLOCK_ROUND_ROBIN
    // groups use compact owned-page tables; LINEAR state keeps its own policy.
    bool local_kv_cache_sharded = false;

    rtp_llm::DataType dtype              = rtp_llm::DataType::TYPE_INVALID;
    uint32_t          layer_num          = 0;  // the number of main model layers
    uint32_t          global_layer_begin = 0;
    // Legacy model-level transport/event metadata; never determines per-group storage layout.
    bool              use_mla            = false;
    bool              is_sparse          = false;

    // Block configuration
    size_t seq_size_per_block = 1;  // tokens/base cache-key block; groups may cover multiple key blocks

    // Attention-specific configuration
    bool enable_linear_cache_reclaim = false;
    // Reusable tail retention (main #1574): number of trailing blocks kept
    // reusable per group; replaces the old linear_step field.
    int reuse_cache_tail_blocks = std::numeric_limits<int>::max();
    // Deployment sizing only; never part of a cache Spec or group policy identity.
    std::map<std::string, uint32_t> pool_block_weights;
    LinearPrefillPoolRatio linear_prefill_pool_ratio;

    bool usesLinearPrefillPoolRatio(const GroupBase& group) const {
        return linear_prefill_pool_ratio.reference_pages > 0 && group.policy.explicit_block_num == 0
               && group.policy.memory_placement == CacheMemoryPlacement::DEVICE
               && group.supportsBorrowedLinearPrefill(seq_size_per_block);
    }

    // Accepted-prefix replay is enabled for target LINEAR groups during MTP.
    // Group IDs follow the merged physical topology; the draft groups are excluded.
    LinearReplayPlan linear_replay;

    // mtp-model configurations
    std::vector<std::shared_ptr<CacheConfig>> mtp_sub_configs;

    CacheConfig() {}

    uint32_t layer_all_num() const {
        if (cache_topology == nullptr) {
            return layer_num;
        }
        RTP_LLM_CHECK_WITH_INFO(cache_topology->layers().size() <= std::numeric_limits<uint32_t>::max(),
                                "CacheConfig layer count exceeds uint32_t range");
        return static_cast<uint32_t>(cache_topology->layers().size());
    }

    uint32_t cacheKeyLayerId(int local_layer_id) const {
        return global_layer_begin + static_cast<uint32_t>(local_layer_id);
    }

    static uint32_t
    mtpGlobalLayerId(uint32_t main_layer_num, int module_index, uint32_t module_layer_num, int local_layer_id) {
        constexpr uint32_t invalid = std::numeric_limits<uint32_t>::max();
        if (module_index < 0 || module_layer_num == 0 || local_layer_id < 0
            || static_cast<uint32_t>(local_layer_id) >= module_layer_num) {
            return invalid;
        }
        const uint64_t global_layer_id = static_cast<uint64_t>(main_layer_num)
                                         + static_cast<uint64_t>(module_index) * module_layer_num
                                         + static_cast<uint32_t>(local_layer_id);
        return global_layer_id < invalid ? static_cast<uint32_t>(global_layer_id) : invalid;
    }

    int groupNums() const {
        return cache_topology == nullptr ? 0 : static_cast<int>(cache_topology->groups().size());
    }

    bool usesGroupCacheTransferPolicy() const {
        return model_has_multiple_cache_groups || groupNums() > 1;
    }

    const CacheTopology& topology() const {
        RTP_LLM_CHECK_WITH_INFO(cache_topology != nullptr, "CacheConfig topology is not initialized");
        return *cache_topology;
    }

    const std::shared_ptr<const CacheTopology>& topologyPtr() const {
        RTP_LLM_CHECK_WITH_INFO(cache_topology != nullptr, "CacheConfig topology is not initialized");
        return cache_topology;
    }

    std::shared_ptr<const CacheTopology> activeModelTopologyPtr() const;

    const GroupBase& group(const std::string& tag) const {
        return topology().group(tag);
    }

    const std::vector<GroupBase>& groups() const {
        return topology().groups();
    }

    // Startup resolves the replay switch for all eligible target LINEAR groups.
    // Group consumers share that decision instead of checking runtime flags.
    bool isLinearReplayGroup(int group_id) const {
        return linear_replay.containsGroup(group_id);
    }

    bool isLegacyLinearGroup(int group_id) const {
        return groups()[static_cast<size_t>(group_id)].policy.group_type == CacheGroupType::LINEAR
               && !isLinearReplayGroup(group_id);
    }

    CacheTopology::GroupRefs groupsForLayer(int layer_id) const {
        return topology().groupsForLayer(layer_id);
    }

    const GroupBase& groupForLayer(int layer_id, const std::string& tag) const {
        return topology().groupForLayer(layer_id, tag);
    }

    const GroupBase& soleGroupForLayer(int layer_id) const {
        return topology().soleGroupForLayer(layer_id);
    }

    std::vector<int> layerIdsForGroup(std::string_view group_tag) const {
        return topology().layerIdsForGroup(group_tag);
    }

    size_t blockSizeBytesForGroup(std::string_view group_tag) const {
        size_t      total = 0;
        const auto& tag   = topology().group(group_tag).tag;
        for (int layer_id : layerIdsForGroup(group_tag)) {
            const auto&  physical_group = physicalGroupForLayer(layer_id, tag);
            const size_t kv_bytes       = physical_group.kvBlockStrideBytes();
            const size_t scale_bytes    = physical_group.kvScaleStrideBytes();
            RTP_LLM_CHECK_WITH_INFO(scale_bytes <= std::numeric_limits<size_t>::max() - kv_bytes,
                                    "CacheConfig tag=%s layer=%d stride overflow",
                                    tag.c_str(),
                                    layer_id);
            const size_t layer_bytes = kv_bytes + scale_bytes;
            RTP_LLM_CHECK_WITH_INFO(layer_bytes <= std::numeric_limits<size_t>::max() - total,
                                    "CacheConfig tag=%s block size overflow",
                                    tag.c_str());
            total += layer_bytes;
        }
        return total;
    }

    size_t totalGroupBlockSizeBytes() const {
        size_t total = 0;
        for (const auto& group : topology().groups()) {
            const size_t group_bytes = blockSizeBytesForGroup(group.tag);
            RTP_LLM_CHECK_WITH_INFO(group_bytes <= std::numeric_limits<size_t>::max() - total,
                                    "CacheConfig total block size overflow");
            total += group_bytes;
        }
        return total;
    }

    size_t layerBlockStrideBytes(size_t layer_id) const {
        size_t total = 0;
        for (const auto& group : groupsForLayer(static_cast<int>(layer_id))) {
            const auto& physical_group = physicalGroupForLayer(static_cast<int>(layer_id), group.get().tag);
            total += physical_group.kvBlockStrideBytes() + physical_group.kvScaleStrideBytes();
        }
        return total;
    }

    // The merged topology owns logical tag membership, while each MTP child
    // remains the authority for its physical byte layout. Resolve that owner
    // on demand instead of copying a second geometry table into the topology.
    const GroupBase& physicalGroupForLayer(int layer_id, const std::string& tag) const;

    const std::vector<std::string>& groupTags() const {
        return topology().groupTags();
    }

    void setGroupBlockLayout(const std::vector<std::string>& group_tags,
                             const std::vector<uint32_t>&    block_nums,
                             const std::vector<size_t>&      kv_block_stride_bytes,
                             const std::vector<size_t>&      kv_scale_stride_bytes);

    std::shared_ptr<CacheConfig>
    mergeMTPModule(const CacheConfig& propose_config, int module_index, uint32_t main_layer_num);

    static bool samePolicy(const CacheGroupPolicy& lhs, const CacheGroupPolicy& rhs);

    // Shared by budget estimation and final capacity publication. The
    // deployment weight scales a pool group's share of the baseline blocks.
    uint32_t blockWeight(const std::string& tag) const;
    uint32_t blockNumForGroup(const GroupBase& group, uint32_t baseline) const;
    uint32_t maxBaselineBlockNum() const;

    void        setTopology(std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers);
    void        fromGroupedSpecs(const std::vector<KVCacheSpecPtr>&   specs,
                                 const std::vector<std::vector<int>>& layers_by_group,
                                 const std::vector<CacheGroupType>&   types,
                                 const std::vector<std::string>&      tags     = {},
                                 const std::vector<CacheGroupPolicy>& policies = {});
    void        finalizeBlockNums(uint32_t                   global_block_num,
                                  const RuntimeConfig&       runtime_config,
                                  const PPBlockNumOverrides* pp_overrides = nullptr);
    std::string debugString(size_t indent = 0) const;
};

}  // namespace rtp_llm
