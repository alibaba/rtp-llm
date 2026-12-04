#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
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

struct CacheConfig {
private:
    friend class CacheConfigCreator;

    std::shared_ptr<CacheTopology>              target_topology_;
    std::vector<std::shared_ptr<CacheTopology>> draft_topologies_;

    // Request rows borrow groups from the module owners shared by configuration copies.
    CacheTopology::GroupRefs                request_groups_;
    std::vector<std::string>                request_group_tags_;
    std::unordered_map<std::string, size_t> request_rows_;

    void setOwnedTopology(std::vector<GroupBase> groups, std::vector<LayerBase> layers);
    void applyGroupBlockNums(const std::vector<uint32_t>& block_nums);

    const std::shared_ptr<CacheTopology>& moduleOwner(size_t module_id) const {
        RTP_LLM_CHECK_WITH_INFO(target_topology_ != nullptr, "CacheConfig topology is not initialized");
        return module_id == 0 ? target_topology_ : draft_topologies_.at(module_id - 1);
    }

public:
    int     cache_min_replay_tokens = 1;
    int64_t cache_key_hash_seed     = 0;

    int maxPrefixReuseTokens(int prompt_tokens) const {
        return std::max(0, prompt_tokens - std::max(1, cache_min_replay_tokens));
    }

    bool use_typed_cache_regions                  = false;
    bool use_opaque_kv_cache_store                = false;
    bool disable_decode_first_malloc_device_reuse = false;
    // Resolved before allocator construction. Only FULL/BLOCK_ROUND_ROBIN
    // groups use compact owned-page tables; LINEAR state keeps its own policy.
    bool local_kv_cache_sharded = false;

    rtp_llm::DataType dtype     = rtp_llm::DataType::TYPE_INVALID;
    uint32_t          layer_num = 0;  // the number of main model layers
    // Legacy model-level transport/event metadata; never determines per-group storage layout.
    bool use_mla   = false;
    bool is_sparse = false;

    // Block configuration
    size_t seq_size_per_block = 1;  // tokens/base cache-key block; groups may cover multiple key blocks

    // Attention-specific configuration
    bool enable_linear_cache_reclaim = false;
    // Reusable tail retention (main #1574): number of trailing blocks kept
    // reusable per group; replaces the old linear_step field.
    int reuse_cache_tail_blocks = std::numeric_limits<int>::max();
    // Deployment sizing only; never part of a cache Spec or group policy identity.
    std::map<std::string, uint32_t> pool_block_weights;

    // Accepted-prefix replay is enabled for target LINEAR groups during MTP.
    // The plan identifies participating target pools by their qualified tags.
    LinearReplayPlan linear_replay;

    CacheConfig() {}

    // PP stage window over the global layer space: main layers are numbered
    // [0, mainLayerNum()) and draft modules follow. The stage that owns the
    // draft modules extends its window past mainLayerNum(). An unset window
    // (stage_layer_count == 0) keeps the single-stage upstream behavior where
    // every declared layer is local.
    uint32_t global_layer_begin = 0;
    uint32_t stage_layer_count  = 0;

    uint32_t mainLayerNum() const {
        return target_topology_ ? static_cast<uint32_t>(target_topology_->layers().size()) : layer_num;
    }

    // Draft modules are owned whole: the window either covers them or not.
    bool ownsLocalDraft() const {
        return !draft_topologies_.empty()
               && (stage_layer_count == 0 || global_layer_begin + stage_layer_count > mainLayerNum());
    }

    bool ownsLayer(uint32_t global_layer) const {
        return stage_layer_count == 0
               || (global_layer >= global_layer_begin && global_layer < global_layer_begin + stage_layer_count);
    }

    size_t moduleCount() const {
        return 1 + draft_topologies_.size();
    }

    std::shared_ptr<const CacheTopology> moduleTopologyPtr(size_t module_id) const {
        return moduleOwner(module_id);
    }

    const CacheTopology& moduleTopology(size_t module_id) const {
        return *moduleOwner(module_id);
    }

    // Counts declared layers, including draft modules backed on another PP stage.
    uint32_t layer_all_num() const;

    int groupNums() const {
        return static_cast<int>(request_groups_.size());
    }

    bool usesGroupCacheTransferPolicy() const {
        return groupNums() > 1;
    }

    bool hasGroup(const std::string& tag) const {
        return request_rows_.count(tag) != 0;
    }

    const GroupBase& group(std::string_view tag) const {
        return request_groups_.at(requestRow(tag));
    }

    size_t requestRow(std::string_view tag) const {
        return request_rows_.at(std::string(tag));
    }
    // At a payload boundary, align the supplied rows (possibly a subset) to request order.
    std::vector<size_t> requestRowsForPayload(const std::vector<std::string>& payload_tags) const;

    const CacheTopology::GroupRefs& groups() const {
        return request_groups_;
    }

    // Startup resolves the replay switch for all eligible target LINEAR groups.
    // Group consumers share that decision instead of checking runtime flags.
    bool isLinearReplayGroup(std::string_view tag) const {
        return linear_replay.containsGroup(tag);
    }

    bool isLegacyLinearGroup(const GroupBase& group) const {
        return group.policy.group_type == CacheGroupType::LINEAR && !isLinearReplayGroup(group.tag);
    }

    CacheTopology::GroupRefs groupsForLayer(size_t module_id, int local_layer_id) const {
        return moduleTopology(module_id).groupsForLayer(local_layer_id);
    }

    const GroupBase& groupForLayer(int local_layer, std::string_view tag) const {
        return moduleTopology(group(tag).module_id).groupForLayer(local_layer, tag);
    }

    const GroupBase& soleGroupForLayer(size_t module_id, int local_layer) const {
        return moduleTopology(module_id).soleGroupForLayer(local_layer);
    }

    std::vector<int> layerIdsForGroup(std::string_view group_tag) const {
        const auto& owner = group(group_tag);
        if (owner.module_id > 0) {
            // Draft modules are owned whole; non-owners see no local layers.
            return ownsLocalDraft() ? moduleTopology(owner.module_id).layerIdsForGroup(group_tag) : std::vector<int>{};
        }
        // Main groups keep global layer ids; this stage operates the window
        // [global_layer_begin, global_layer_begin + stage_layer_count).
        std::vector<int> owned;
        for (int layer : moduleTopology(0).layerIdsForGroup(group_tag)) {
            if (ownsLayer(static_cast<uint32_t>(layer))) {
                owned.push_back(layer);
            }
        }
        return owned;
    }

    size_t blockSizeBytesForGroup(std::string_view group_tag) const {
        const auto module = group(group_tag).module_id;
        const bool owned  = module == 0 ? !layerIdsForGroup(group_tag).empty() : ownsLocalDraft();
        return owned ? moduleTopology(module).blockSizeBytesForGroup(group_tag) : 0;
    }

    size_t totalGroupBlockSizeBytes() const {
        size_t total = 0;
        for (const GroupBase& group : groups()) {
            const size_t group_bytes = blockSizeBytesForGroup(group.tag);
            RTP_LLM_CHECK_WITH_INFO(group_bytes <= std::numeric_limits<size_t>::max() - total,
                                    "CacheConfig total block size overflow");
            total += group_bytes;
        }
        return total;
    }

    size_t maxKernelBlocksPerKvBlock() const {
        size_t count = target_topology_ ? target_topology_->maxKernelBlocksPerKvBlock() : 1;
        for (const auto& draft : draft_topologies_) {
            count = std::max(count, draft->maxKernelBlocksPerKvBlock());
        }
        return count;
    }

    const std::vector<std::string>& groupTags() const {
        return request_group_tags_;
    }

    // Draft slots are in execution order; every stage carries the same full
    // draft topologies, and the owning stage is expressed by the layer window
    // (global_layer_begin + stage_layer_count covers mainLayerNum()).
    void addDraftTopology(std::vector<GroupBase> groups, std::vector<LayerBase> layers);

    static bool samePolicy(const CacheGroupPolicy& lhs, const CacheGroupPolicy& rhs);

    // Shared by budget estimation and final capacity publication. The
    // deployment weight scales a pool group's share of the baseline blocks.
    uint32_t blockWeight(const std::string& tag) const;
    uint32_t blockNumForGroup(const GroupBase& group, uint32_t baseline) const;
    uint32_t maxBaselineBlockNum() const;

    void setTopology(std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers);
    void fromGroupedSpecs(const std::vector<KVCacheSpecPtr>&   specs,
                          const std::vector<std::vector<int>>& layers_by_group,
                          const std::vector<CacheGroupType>&   types,
                          const std::vector<std::string>&      spec_tags = {},
                          const std::vector<CacheGroupPolicy>& policies  = {});
    // Size all modules before sharing their topologies with cache consumers.
    void        finalizeBlockNums(uint32_t                   global_block_num,
                                  const RuntimeConfig&       runtime_config,
                                  const PPBlockNumOverrides* pp_overrides = nullptr);
    std::string debugString(size_t indent = 0) const;
};

}  // namespace rtp_llm
