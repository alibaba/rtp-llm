#include "rtp_llm/cpp/cache/CacheConfig.h"

#include <algorithm>
#include <sstream>

#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/StringUtil.h"

namespace rtp_llm {

namespace {

CacheGroupType groupTypeForSpec(const KVCacheSpec& spec) {
    return spec.type == KVCacheSpecType::LinearAttention ? CacheGroupType::LINEAR : CacheGroupType::FULL;
}

}  // namespace

bool CacheConfig::samePolicy(const CacheGroupPolicy& lhs, const CacheGroupPolicy& rhs) {
    return lhs.policyFingerprint() == rhs.policyFingerprint();
}

namespace {

void checkModuleLayerCounts(const std::vector<std::shared_ptr<CacheTopology>>& modules) {
    size_t total = 0;
    for (const auto& module : modules) {
        RTP_LLM_CHECK(module != nullptr);
        RTP_LLM_CHECK_WITH_INFO(module->layerCount() <= std::numeric_limits<uint32_t>::max() - total,
                                "cache global layer count exceeds uint32_t");
        total += module->layerCount();
    }
}

}  // namespace

CacheConfig::CacheConfig(std::vector<std::shared_ptr<CacheTopology>> modules):
    modules_(std::move(modules)), local_module_ranges_(modules_.size()), groups_by_tag_(buildGroupIndex(modules_)) {
    RTP_LLM_CHECK_WITH_INFO(!modules_.empty(), "CacheConfig requires at least the main module");
    checkModuleLayerCounts(modules_);
    for (size_t i = 0; i < modules_.size(); ++i) {
        local_module_ranges_[i] = {0, static_cast<uint32_t>(modules_[i]->layerCount())};
    }
}

CacheConfig::CacheConfig(std::vector<std::shared_ptr<CacheTopology>> modules,
                         std::vector<LayerRange>                     local_module_ranges):
    CacheConfig(std::move(modules)) {
    RTP_LLM_CHECK_WITH_INFO(local_module_ranges.size() == modules_.size(), "expected one layer range per cache module");
    for (size_t i = 0; i < modules_.size(); ++i) {
        const auto range = local_module_ranges[i];
        const auto count = modules_[i]->layerCount();
        RTP_LLM_CHECK_WITH_INFO(range.begin <= count && range.size <= count - range.begin,
                                "cache module %zu backing exceeds its layer count %zu",
                                i,
                                count);
    }
    local_module_ranges_ = std::move(local_module_ranges);
}

CacheConfig::GroupIndex CacheConfig::buildGroupIndex(const std::vector<std::shared_ptr<CacheTopology>>& modules) {
    GroupIndex index;
    for (size_t module_id = 0; module_id < modules.size(); ++module_id) {
        const auto& module = modules[module_id];
        if (!module) {
            continue;
        }
        const auto& groups = module->groups();
        for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
            const auto& tag = groups[group_id].tag;
            RTP_LLM_CHECK_WITH_INFO(
                index.emplace(tag, GroupLocation{module_id, group_id}).second,
                "cache tag '%s' (module %zu) collides with the tag of another module; the Python model "
                "description must declare module-scoped tags (e.g. mtp_<tag>)",
                tag.c_str(),
                module_id);
        }
    }
    return index;
}

const CacheConfig::GroupLocation& CacheConfig::groupLocation(std::string_view tag) const {
    const auto location = groups_by_tag_.find(std::string(tag));
    RTP_LLM_CHECK_WITH_INFO(location != groups_by_tag_.end(),
                            "unknown cache group tag %.*s",
                            static_cast<int>(tag.size()),
                            tag.data());
    return location->second;
}

size_t CacheConfig::moduleOfTag(std::string_view tag) const {
    return groupLocation(tag).module_id;
}

const GroupBase& CacheConfig::group(std::string_view tag) const {
    const auto& location = groupLocation(tag);
    return topology(location.module_id).groupById(location.group_id);
}

size_t CacheConfig::blockSizeBytesForGroup(std::string_view tag) const {
    const auto& location = groupLocation(tag);
    const auto& module   = topology(location.module_id);
    return module.blockSizeBytesForGroup(module.groupById(location.group_id),
                                         backedModuleLayerRange(location.module_id));
}

std::vector<int> CacheConfig::backedLayerIdsForGroup(std::string_view tag) const {
    const auto module_id = groupLocation(tag).module_id;
    return topology(module_id).layerIdsForGroup(tag, backedModuleLayerRange(module_id));
}

size_t CacheConfig::totalGroupBlockSizeBytes(size_t module_id) const {
    const auto& module = topology(module_id);
    const auto  range  = backedModuleLayerRange(module_id);
    size_t      total  = 0;
    for (const auto& group : module.groups()) {
        const auto bytes = module.blockSizeBytesForGroup(group, range);
        RTP_LLM_CHECK_WITH_INFO(bytes <= std::numeric_limits<size_t>::max() - total,
                                "CacheConfig total block size overflow in module %zu",
                                module_id);
        total += bytes;
    }
    return total;
}

void CacheConfig::setTopology(size_t module_id, std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers) {
    const auto& old_topology = topologyPtr(module_id);
    RTP_LLM_CHECK_WITH_INFO(!new_groups.empty(), "CacheConfig::setTopology requires at least one cache group");

    for (size_t gid = 0; gid < new_groups.size(); ++gid) {
        auto& group = new_groups[gid];
        RTP_LLM_CHECK_WITH_INFO(group.spec != nullptr, "CacheConfig::setTopology got null spec at group %zu", gid);
        RTP_LLM_CHECK_WITH_INFO(!group.tag.empty(), "CacheConfig::setTopology requires tag for group %zu", gid);
        RTP_LLM_CHECK_WITH_INFO(group.spec->tag == group.tag,
                                "CacheConfig::setTopology tag=%s does not match spec tag=%s",
                                group.tag.c_str(),
                                group.spec->tag.c_str());

        const auto expected_group_type = groupTypeForSpec(*group.spec);
        RTP_LLM_CHECK_WITH_INFO(expected_group_type != CacheGroupType::LINEAR
                                    || group.policy.group_type == CacheGroupType::LINEAR,
                                "CacheConfig::setTopology group %zu tag=%s policy type %s does not match "
                                "spec type %d",
                                gid,
                                group.tag.c_str(),
                                cacheGroupTypeName(group.policy.group_type),
                                static_cast<int>(group.spec->type));

        group.spec = group.spec->clone();
        RTP_LLM_CHECK_WITH_INFO(group.spec->seq_size_per_block > 0,
                                "CacheConfig::setTopology tag=%s has zero seq_size_per_block",
                                group.tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group.spec->kernel_seq_size_per_block > 0,
                                "CacheConfig::setTopology tag=%s has zero kernel_seq_size_per_block",
                                group.tag.c_str());
    }

    auto modules = modules_;
    if (!old_topology) {
        modules[module_id] = CacheTopology::create(std::move(new_groups), std::move(new_layers));
    } else {
        modules[module_id] = CacheTopology::create(std::move(new_groups),
                                                   std::move(new_layers),
                                                   old_topology->dtype,
                                                   old_topology->use_mla,
                                                   old_topology->is_sparse,
                                                   old_topology->enable_linear_cache_reclaim,
                                                   old_topology->use_opaque_kv_cache_store);
    }
    auto index = buildGroupIndex(modules);
    if (!old_topology || old_topology->layerCount() != modules[module_id]->layerCount()) {
        const auto old_range = backedModuleLayerRange(module_id);
        RTP_LLM_CHECK_WITH_INFO(!old_topology || (old_range.begin == 0 && old_range.size == old_topology->layerCount()),
                                "cannot resize a stage-partitioned cache topology");
        checkModuleLayerCounts(modules);
        local_module_ranges_[module_id] = {0, static_cast<uint32_t>(modules[module_id]->layerCount())};
    }
    modules_[module_id] = std::move(modules[module_id]);
    groups_by_tag_.swap(index);
}

void CacheConfig::validateCrossModuleInvariants() const {
    RTP_LLM_CHECK_WITH_INFO(moduleCount() > 0, "cache config requires at least one module");
    RTP_LLM_CHECK_WITH_INFO(seq_size_per_block > 0, "cache-key block span must be positive");
    for (size_t module_id = 0; module_id < moduleCount(); ++module_id) {
        const auto& groups = topology(module_id).groups();
        for (size_t earlier_id = 0; earlier_id < module_id; ++earlier_id) {
            for (const auto& group : groups) {
                if (!group.policy.enable_prefix_reuse) {
                    continue;
                }
                for (const auto& earlier : topology(earlier_id).groups()) {
                    if (earlier.policy.enable_prefix_reuse && earlier.policy.group_type == group.policy.group_type) {
                        RTP_LLM_CHECK_WITH_INFO(
                            earlier.policy.explicit_block_num == group.policy.explicit_block_num,
                            "jointly reusable groups %s and %s must use the same explicit block capacity",
                            earlier.tag.c_str(),
                            group.tag.c_str());
                    }
                }
            }
        }
    }
}

uint32_t CacheConfig::blockWeight(const std::string& tag) const {
    const auto it = pool_block_weights.find(tag);
    return it == pool_block_weights.end() ? 1u : it->second;
}

uint32_t CacheConfig::blockNumForGroup(const GroupBase& group, uint32_t baseline) const {
    const auto weight = blockWeight(group.tag);
    RTP_LLM_CHECK_WITH_INFO(weight > 0, "cache pool '%s' block weight must be positive", group.tag.c_str());
    // Main's #1574 rule: a group either pins its own explicit block count or
    // follows the global baseline; pool weights scale the baseline share.
    const uint64_t blocks =
        group.policy.explicit_block_num > 0 ?
            group.policy.explicit_block_num :
            static_cast<uint64_t>(baseline) * weight;
    RTP_LLM_CHECK_WITH_INFO(
        blocks <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
        "cache pool '%s' block count exceeds int32 block ID range: baseline=%u weight=%u blocks=%lu",
        group.tag.c_str(),
        baseline,
        weight,
        blocks);
    return static_cast<uint32_t>(blocks);
}

uint32_t CacheConfig::maxBaselineBlockNum() const {
    uint64_t maximum = std::numeric_limits<uint32_t>::max();
    for (const GroupBase& group : allGroups()) {
        if (backedLayerIdsForGroup(group.tag).empty()) {
            continue;
        }
        if (group.policy.explicit_block_num > 0) {
            (void)blockNumForGroup(group, 1);
            continue;
        }
        const auto weight = blockWeight(group.tag);
        RTP_LLM_CHECK_WITH_INFO(weight > 0, "cache pool '%s' block weight must be positive", group.tag.c_str());
        // Baseline * weight must stay inside the int32 block-ID range.
        const uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / weight;
        maximum = std::min(maximum, limit);
    }
    return static_cast<uint32_t>(maximum);
}

void CacheConfig::finalizeBlockNums(uint32_t                   global_block_num,
                                    const RuntimeConfig&       runtime_config,
                                    const PPBlockNumOverrides* pp_overrides) {
    RTP_LLM_CHECK_WITH_INFO(global_block_num > 0, "cache configuration requires positive baseline block count");
    (void)runtime_config;
    setBlockNums([&](const GroupBase& group) {
        if (pp_overrides == nullptr) {
            return blockNumForGroup(group, global_block_num);
        }
        const auto it = pp_overrides->find(group.tag);
        RTP_LLM_CHECK_WITH_INFO(
            it != pp_overrides->end(), "cache group [%s] is missing from PP block overrides", group.tag.c_str());
        return it->second;
    });
}

void CacheConfig::setBlockNums(const std::function<uint32_t(const GroupBase&)>& resolve) {
    // Validate every module before changing any shared capacity.
    std::vector<uint32_t> counts;
    counts.reserve(allGroupNums());
    for (const auto& topology : modules_) {
        if (!topology) {
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(!topology->block_nums_frozen_,
                                "cannot change cache capacity after manager construction");
        for (const auto& group : topology->groups()) {
            const auto count = resolve(group);
            RTP_LLM_CHECK_WITH_INFO(count > 0, "cache group [%s] requires positive block count", group.tag.c_str());
            counts.push_back(count);
        }
    }
    size_t row = 0;
    for (const auto& topology : modules_) {
        if (!topology) {
            continue;
        }
        for (size_t id = 0; id < topology->groups().size(); ++id) {
            topology->setBlockNum(id, counts[row++]);
        }
    }
}

void CacheConfig::freezeBlockNums() const {
    for (const auto& topology : modules_) {
        if (topology) {
            topology->block_nums_frozen_ = true;
        }
    }
}

std::string CacheConfig::debugString(size_t indent) const {
    const std::string indent_str = std::string(indent, ' ');
    const std::string indent1    = indent_str + "  ";

    std::ostringstream os;
    os << indent_str << "CacheConfig{\n";

#define OUTPUT_FIELD(field) os << indent1 << #field << "=" << field << "\n"
#define OUTPUT_FIELD_EXPR(name, expr) os << indent1 << name << "=" << expr << "\n"

    os << indent1 << "# Shared Configuration:\n";
    OUTPUT_FIELD(cache_min_replay_tokens);
    OUTPUT_FIELD(cache_key_hash_seed);
    OUTPUT_FIELD(seq_size_per_block);
    OUTPUT_FIELD_EXPR("local_kv_cache_sharded", (local_kv_cache_sharded ? "true" : "false"));
    OUTPUT_FIELD(reuse_cache_tail_blocks);
    os << "\n";

#undef OUTPUT_FIELD
#undef OUTPUT_FIELD_EXPR

    for (size_t module_id = 0; module_id < moduleCount(); ++module_id) {
        os << indent1 << "module[" << module_id << "]:\n";
        const auto& topology = topologyPtr(module_id);
        os << indent1 << "  layer_num=" << (topology == nullptr ? 0u : topology->layers().size()) << "\n";
        if (topology == nullptr) {
            os << indent1 << "  topology=<unpublished>\n";
            continue;
        }
        const auto range = backedModuleLayerRange(module_id);
        os << indent1 << "  backed_layer_begin=" << range.begin << "\n";
        os << indent1 << "  backed_layer_count=" << range.size << "\n";
        os << indent1 << "  dtype=" << static_cast<int>(topology->dtype) << "\n";
        os << indent1 << "  use_mla=" << (topology->use_mla ? "true" : "false") << "\n";
        os << indent1 << "  enable_linear_cache_reclaim=" << (topology->enable_linear_cache_reclaim ? "true" : "false")
           << "\n";
        os << indent1 << "  use_opaque_kv_cache_store=" << (topology->use_opaque_kv_cache_store ? "true" : "false")
           << "\n";
        os << indent1 << "  disable_decode_first_malloc_device_reuse="
           << (topology->hasOpaqueGroups() ? "true" : "false") << "\n";
        std::vector<uint32_t>         group_block_nums;
        std::vector<std::vector<int>> layers_by_group;
        layers_by_group.reserve(topology->groups().size());
        for (const auto& group : topology->groups()) {
            layers_by_group.push_back(topology->layerIdsForGroup(group.tag));
            group_block_nums.push_back(group.block_num);
        }
        os << indent1 << "  group_block_nums=" << rtp_llm::vectorToString(group_block_nums) << "\n";
        os << indent1 << "  group_tags=[";
        for (size_t i = 0; i < topology->groups().size(); ++i) {
            os << topology->groups()[i].tag;
            if (i + 1 < topology->groups().size()) {
                os << ",";
            }
        }
        os << "]\n";
        os << indent1 << "  layers_by_group=" << rtp_llm::vectorsToString(layers_by_group) << "\n";
        os << "\n";
    }

    os << indent_str << "}\n";
    return os.str();
}

}  // namespace rtp_llm
