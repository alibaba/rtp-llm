#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/KVCacheSpec.h"
#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/LinearReplayPlan.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/StageLayerRange.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/models_py/bindings/core/Types.h"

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

// Module 0 is the main model. Each draft module has its own topology and layer IDs.
struct CacheConfig {
    int     cache_min_replay_tokens = 1;
    int64_t cache_key_hash_seed     = 0;
    // All modules share the cache-key block span because they share the token sequence.
    size_t seq_size_per_block = 1;
    // FULL PageRR groups use compact local tables on this rank.
    bool local_kv_cache_sharded = false;
    int reuse_cache_tail_blocks = std::numeric_limits<int>::max();
    // Deployment sizing weights are keyed by physical pool tag.
    std::map<std::string, uint32_t> pool_block_weights;
    LinearReplayPlan                linear_replay;

    CacheConfig() {}

    // Slot 0 must contain a main-model topology.
    explicit CacheConfig(std::vector<std::shared_ptr<CacheTopology>> modules);
    CacheConfig(std::vector<std::shared_ptr<CacheTopology>> modules, std::vector<LayerRange> local_module_ranges);

    LayerRange backedModuleLayerRange(size_t module_id) const {
        return module_id < local_module_ranges_.size() ? local_module_ranges_[module_id] : LayerRange{};
    }

public:
    size_t moduleCount() const {
        return modules_.size();
    }

    const CacheTopology& mainTopology() const {
        return topology(kMainCacheModuleId);
    }

    const CacheTopology& topology(size_t module_id) const {
        const auto& topology = topologyPtr(module_id);
        RTP_LLM_CHECK_WITH_INFO(topology != nullptr, "cache module %zu topology is not initialized", module_id);
        return *topology;
    }

    const std::shared_ptr<CacheTopology>& topologyPtr(size_t module_id) const {
        RTP_LLM_CHECK_WITH_INFO(
            module_id < modules_.size(), "cache module id %zu out of range [0, %zu)", module_id, modules_.size());
        return modules_[module_id];
    }

    size_t totalGroupBlockSizeBytes(size_t module_id) const;

    size_t totalAllModulesBlockSizeBytes() const {
        size_t total = 0;
        for (size_t module_id = 0; module_id < moduleCount(); ++module_id) {
            const auto& topology = topologyPtr(module_id);
            if (topology == nullptr) {
                continue;
            }
            const size_t module_bytes = totalGroupBlockSizeBytes(module_id);
            RTP_LLM_CHECK_WITH_INFO(module_bytes <= std::numeric_limits<size_t>::max() - total,
                                    "CacheConfig total block size overflow across modules");
            total += module_bytes;
        }
        return total;
    }

    // The order is main first, then drafts. Tags are unique across modules.
    std::vector<std::reference_wrapper<const GroupBase>> allGroups() const {
        std::vector<std::reference_wrapper<const GroupBase>> groups;
        groups.reserve(allGroupNums());
        for (const auto& module : modules_) {
            if (module) {
                groups.insert(groups.end(), module->groups().begin(), module->groups().end());
            }
        }
        return groups;
    }

    std::vector<std::string> allGroupTags() const {
        std::vector<std::string> tags;
        tags.reserve(allGroupNums());
        for (const auto& module : modules_) {
            if (module) {
                const auto& module_tags = module->groupTags();
                tags.insert(tags.end(), module_tags.begin(), module_tags.end());
            }
        }
        return tags;
    }

    int allGroupNums() const {
        return static_cast<int>(groups_by_tag_.size());
    }

    size_t moduleOfTag(std::string_view tag) const;

    bool hasGroup(const std::string& tag) const {
        return groups_by_tag_.count(tag) != 0;
    }

    const GroupBase& group(std::string_view tag) const;

    size_t blockSizeBytesForGroup(std::string_view tag) const;

    // Returns module-local layer IDs with backing storage on this PP stage.
    std::vector<int> backedLayerIdsForGroup(std::string_view tag) const;

    static bool samePolicy(const CacheGroupPolicy& lhs, const CacheGroupPolicy& rhs);

    void validateCrossModuleInvariants() const;

    // Shared by budget estimation and final capacity publication. The
    // deployment weight scales a pool group's share of the baseline blocks.
    uint32_t blockWeight(const std::string& tag) const;
    uint32_t blockNumForGroup(const GroupBase& group, uint32_t baseline) const;
    uint32_t maxBaselineBlockNum() const;

    // Publication clones Specs and validates the layout before replacing the snapshot.
    void setTopology(size_t module_id, std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers);

    void        finalizeBlockNums(uint32_t                   global_block_num,
                                  const RuntimeConfig&       runtime_config,
                                  const PPBlockNumOverrides* pp_overrides = nullptr);
    std::string debugString(size_t indent = 0) const;

    int maxPrefixReuseTokens(int prompt_tokens) const {
        return std::max(0, prompt_tokens - std::max(1, cache_min_replay_tokens));
    }

    bool disable_decode_first_malloc_device_reuse() const {
        for (size_t module_id = 0; module_id < moduleCount(); ++module_id) {
            if (topology(module_id).hasOpaqueGroups()) {
                return true;
            }
        }
        return false;
    }

    bool anyLinearCacheReclaim() const {
        for (size_t module_id = 0; module_id < moduleCount(); ++module_id) {
            if (topologyPtr(module_id) != nullptr && topologyPtr(module_id)->enable_linear_cache_reclaim) {
                return true;
            }
        }
        return false;
    }

    bool isLinearReplayGroup(std::string_view tag) const {
        return linear_replay.containsGroup(tag);
    }

    bool isLegacyLinearGroup(std::string_view tag) const {
        return isLegacyLinearGroup(group(tag));
    }

    bool isLegacyLinearGroup(const GroupBase& group) const {
        return group.policy.group_type == CacheGroupType::LINEAR && !isLinearReplayGroup(group.tag);
    }

private:
    friend class CacheConfigCreator;
    friend class CoordinatorCacheManager;
    friend class KVCacheManager;

    void freezeBlockNums() const;
    void setBlockNums(const std::function<uint32_t(const GroupBase&)>& resolve);

    // A default-constructed config has an unpublished main slot.
    std::vector<std::shared_ptr<CacheTopology>>       modules_{nullptr};
    std::vector<LayerRange>                           local_module_ranges_{{}};

    // Capacity-only updates preserve each group's position.
    struct GroupLocation {
        size_t module_id;
        size_t group_id;
    };
    using GroupIndex = std::unordered_map<std::string, GroupLocation>;

    static GroupIndex    buildGroupIndex(const std::vector<std::shared_ptr<CacheTopology>>& modules);
    const GroupLocation& groupLocation(std::string_view tag) const;

    GroupIndex groups_by_tag_;
};

}  // namespace rtp_llm
