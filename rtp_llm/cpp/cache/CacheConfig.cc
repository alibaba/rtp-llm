#include "rtp_llm/cpp/cache/CacheConfig.h"

#include <algorithm>
#include <sstream>
#include <unordered_set>

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace {

void checkGroupType(const GroupBase& group) {
    RTP_LLM_CHECK_WITH_INFO(group.spec->type != KVCacheSpecType::LinearAttention
                                || group.policy.group_type == CacheGroupType::LINEAR,
                            "cache group tag=%s policy type %s does not match spec type %d",
                            group.tag.c_str(),
                            cacheGroupTypeName(group.policy.group_type),
                            static_cast<int>(group.spec->type));
}

}  // namespace

bool CacheConfig::samePolicy(const CacheGroupPolicy& lhs, const CacheGroupPolicy& rhs) {
    return lhs.policyFingerprint() == rhs.policyFingerprint();
}

void CacheConfig::setTopology(std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers) {
    for (auto& group : new_groups) {
        if (group.spec) {
            group.spec = group.spec->clone();
        }
    }
    setOwnedTopology(std::move(new_groups), std::move(new_layers));
}

void CacheConfig::setOwnedTopology(std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers) {
    RTP_LLM_CHECK_WITH_INFO(!new_groups.empty(), "CacheConfig::setTopology requires at least one cache group");
    RTP_LLM_CHECK_WITH_INFO(!new_layers.empty(), "CacheConfig::setTopology requires at least one cache layer");
    RTP_LLM_CHECK_WITH_INFO(new_layers.size() >= layer_num,
                            "CacheConfig::setTopology layer count %zu is less than main layer count %u",
                            new_layers.size(),
                            layer_num);

    for (size_t gid = 0; gid < new_groups.size(); ++gid) {
        auto& group     = new_groups[gid];
        group.module_id = 0;
        RTP_LLM_CHECK_WITH_INFO(group.spec != nullptr, "CacheConfig::setTopology got null spec at group %zu", gid);
        RTP_LLM_CHECK_WITH_INFO(!group.tag.empty(), "CacheConfig::setTopology requires tag for group %zu", gid);
        RTP_LLM_CHECK_WITH_INFO(group.spec->tag == group.tag,
                                "CacheConfig::setTopology tag=%s does not match spec tag=%s",
                                group.tag.c_str(),
                                group.spec->tag.c_str());

        checkGroupType(group);
        RTP_LLM_CHECK_WITH_INFO(group.spec->seq_size_per_block > 0,
                                "CacheConfig::setTopology tag=%s has zero seq_size_per_block",
                                group.tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group.spec->kernel_seq_size_per_block > 0,
                                "CacheConfig::setTopology tag=%s has zero kernel_seq_size_per_block",
                                group.tag.c_str());
    }

    auto                     target = CacheTopology::create(std::move(new_groups), std::move(new_layers));
    CacheTopology::GroupRefs groups;
    std::vector<std::string> tags;
    std::unordered_map<std::string, size_t> rows;
    const auto                              append = [&](const CacheTopology& module) {
        for (const auto& group : module.groups()) {
            RTP_LLM_CHECK_WITH_INFO(
                rows.emplace(group.tag, groups.size()).second, "Duplicate request group tag=%s", group.tag.c_str());
            groups.emplace_back(group);
            tags.push_back(group.tag);
        }
    };
    append(*target);
    for (const auto& draft : draft_topologies_) {
        append(*draft);
    }
    request_groups_     = std::move(groups);
    request_group_tags_ = std::move(tags);
    request_rows_       = std::move(rows);
    target_topology_    = std::move(target);
}

uint32_t CacheConfig::layer_all_num() const {
    if (!target_topology_) {
        return layer_num;
    }
    size_t count = 0;
    for (size_t module = 0; module < moduleCount(); ++module) {
        count += moduleTopology(module).layers().size();
    }
    RTP_LLM_CHECK_WITH_INFO(count <= std::numeric_limits<uint32_t>::max(),
                            "CacheConfig layer count exceeds uint32_t range");
    return static_cast<uint32_t>(count);
}

void CacheConfig::addDraftTopology(std::vector<GroupBase> groups, std::vector<LayerBase> layers) {
    RTP_LLM_CHECK_WITH_INFO(target_topology_ != nullptr, "CacheConfig topology is not initialized");
    const size_t module_id = moduleCount();
    const auto   prefix    = "mtp." + std::to_string(module_id) + ".";
    for (auto& group : groups) {
        RTP_LLM_CHECK(group.spec != nullptr && group.tag == group.spec->tag);
        checkGroupType(group);
        group.module_id = module_id;
        group.tag       = prefix + group.spec->tag;
    }
    for (auto& layer : layers) {
        for (auto& tag : layer.group_tags) {
            tag = prefix + tag;
        }
    }
    auto draft = CacheTopology::create(std::move(groups), std::move(layers));
    for (const auto& group : draft->groups()) {
        RTP_LLM_CHECK_WITH_INFO(!hasGroup(group.tag), "Duplicate request group tag=%s", group.tag.c_str());
    }
    draft_topologies_.push_back(std::move(draft));
    for (const auto& group : draft_topologies_.back()->groups()) {
        request_rows_.emplace(group.tag, request_groups_.size());
        request_groups_.emplace_back(group);
        request_group_tags_.push_back(group.tag);
    }
}

std::vector<size_t> CacheConfig::requestRowsForPayload(const std::vector<std::string>& payload_tags) const {
    std::vector<size_t> rows;
    rows.reserve(payload_tags.size());
    std::vector<bool> seen(groups().size());
    for (const auto& tag : payload_tags) {
        const size_t row = requestRow(tag);
        RTP_LLM_CHECK_WITH_INFO(!seen[row], "Duplicate payload group tag=%s", tag.c_str());
        seen[row] = true;
        rows.push_back(row);
    }
    return rows;
}

void CacheConfig::fromGroupedSpecs(const std::vector<KVCacheSpecPtr>&   specs,
                                   const std::vector<std::vector<int>>& layers_by_group,
                                   const std::vector<CacheGroupType>&   types,
                                   const std::vector<std::string>&      spec_tags,
                                   const std::vector<CacheGroupPolicy>& policies) {
    const size_t group_num = specs.size();
    RTP_LLM_CHECK_WITH_INFO(group_num > 0, "CacheConfig::fromGroupedSpecs requires at least one cache spec");
    RTP_LLM_CHECK_WITH_INFO(layers_by_group.size() == group_num,
                            "CacheConfig::fromGroupedSpecs layer group count %zu != spec count %zu",
                            layers_by_group.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(types.size() == group_num,
                            "CacheConfig::fromGroupedSpecs group type count %zu != spec count %zu",
                            types.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(spec_tags.empty() || spec_tags.size() == group_num,
                            "CacheConfig::fromGroupedSpecs tag count %zu != spec count %zu",
                            spec_tags.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(policies.empty() || policies.size() == group_num,
                            "CacheConfig::fromGroupedSpecs policy count %zu != spec count %zu",
                            policies.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(layer_num > 0, "CacheConfig::fromGroupedSpecs requires positive layer_num");

    const bool             has_explicit_policies = !policies.empty();
    std::vector<GroupBase> new_groups;
    std::vector<LayerBase> new_layers(static_cast<size_t>(layer_num));
    new_groups.reserve(group_num);
    for (size_t layer_id = 0; layer_id < new_layers.size(); ++layer_id) {
        new_layers[layer_id].layer_id = static_cast<int>(layer_id);
    }

    for (size_t gid = 0; gid < group_num; ++gid) {
        const auto& spec = specs[gid];
        RTP_LLM_CHECK_WITH_INFO(spec != nullptr, "CacheConfig::fromGroupedSpecs got null spec at group %zu", gid);
        std::string spec_tag = spec_tags.empty() ? spec->tag : spec_tags[gid];
        if (spec_tag.empty() && group_num == 1) {
            spec_tag = "default";
        }
        RTP_LLM_CHECK_WITH_INFO(
            !spec_tag.empty(), "CacheConfig::fromGroupedSpecs requires non-empty tag for cache spec %zu", gid);
        auto stored_spec = spec->clone();
        stored_spec->tag = spec_tag;

        GroupBase group;
        group.tag    = spec_tag;
        group.spec   = stored_spec;
        group.policy = has_explicit_policies ? policies[gid] : defaultCacheGroupPolicy(types[gid]);
        RTP_LLM_CHECK_WITH_INFO(group.policy.group_type == types[gid],
                                "CacheConfig::fromGroupedSpecs policy type mismatch gid=%zu policy=%d type=%d",
                                gid,
                                static_cast<int>(group.policy.group_type),
                                static_cast<int>(types[gid]));
        new_groups.push_back(group);

        for (int layer_id : layers_by_group[gid]) {
            RTP_LLM_CHECK_WITH_INFO(layer_id >= 0 && static_cast<size_t>(layer_id) < new_layers.size(),
                                    "CacheConfig::fromGroupedSpecs tag=%s has invalid layer id %d for layer_num=%u",
                                    spec_tag.c_str(),
                                    layer_id,
                                    layer_num);
            auto& layer = new_layers[static_cast<size_t>(layer_id)];
            layer.group_tags.push_back(spec_tag);
        }
    }

    setOwnedTopology(std::move(new_groups), std::move(new_layers));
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
    const uint64_t blocks = group.policy.explicit_block_num > 0 ? group.policy.explicit_block_num :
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
    for (const GroupBase& group : groups()) {
        if (layerIdsForGroup(group.tag).empty()) {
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
        maximum              = std::min(maximum, limit);
    }
    return static_cast<uint32_t>(maximum);
}

void CacheConfig::finalizeBlockNums(uint32_t                   global_block_num,
                                    const RuntimeConfig&       runtime_config,
                                    const PPBlockNumOverrides* pp_overrides) {
    RTP_LLM_CHECK_WITH_INFO(global_block_num > 0, "cache configuration requires positive baseline block count");
    // TODO: use RuntimeConfig when group-level block sizing needs runtime parallelism context.
    (void)runtime_config;
    if (groupNums() == 0) {
        return;
    }

    // Main's #1574 sizing rule (explicit block count or global baseline)
    // folded into blockNumForGroup, which additionally applies the pool
    // block-weight multiplier.
    std::vector<uint32_t> capacities;
    capacities.reserve(groups().size());
    for (const GroupBase& group : groups()) {
        uint32_t blocks;
        if (pp_overrides != nullptr) {
            const auto it = pp_overrides->find(group.tag);
            RTP_LLM_CHECK_WITH_INFO(it != pp_overrides->end() && it->second > 0,
                                    "cache group [%s] requires a positive PP block override",
                                    group.tag.c_str());
            blocks = it->second;
        } else {
            blocks = blockNumForGroup(group, global_block_num);
        }
        capacities.push_back(blocks);
    }
    applyGroupBlockNums(capacities);
}

void CacheConfig::applyGroupBlockNums(const std::vector<uint32_t>& block_nums) {
    RTP_LLM_CHECK(block_nums.size() == groups().size());
    // Check every owner before changing any group, including modules on other PP stages.
    for (size_t id = 0; id < moduleCount(); ++id) {
        RTP_LLM_CHECK_WITH_INFO(
            moduleOwner(id).use_count() == 1, "finalizeBlockNums requires exclusive ownership of cache module %zu", id);
    }
    size_t row = 0;
    for (size_t module_id = 0; module_id < moduleCount(); ++module_id) {
        const auto& module = moduleOwner(module_id);
        for (size_t id = 0; id < module->groups().size(); ++id) {
            module->setBlockNum(id, block_nums[row++]);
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

    os << indent1 << "# Model Configuration:\n";
    OUTPUT_FIELD_EXPR("dtype", static_cast<int>(dtype));
    OUTPUT_FIELD(layer_num);
    OUTPUT_FIELD_EXPR("layer_all_num", layer_all_num());
    OUTPUT_FIELD_EXPR("use_mla", (use_mla ? "true" : "false"));
    os << "\n";

    os << indent1 << "# Block Configuration:\n";
    OUTPUT_FIELD(seq_size_per_block);
    OUTPUT_FIELD_EXPR("local_kv_cache_sharded", (local_kv_cache_sharded ? "true" : "false"));
    os << "\n";

    os << indent1 << "# Block Sizing Information:\n";
    OUTPUT_FIELD_EXPR("total_group_block_size_bytes", totalGroupBlockSizeBytes());
    os << "\n";

    const auto&                   topology_groups = groups();
    std::vector<uint32_t>         group_block_nums;
    std::vector<std::vector<int>> layers_by_group;
    layers_by_group.reserve(topology_groups.size());
    for (const GroupBase& group : topology_groups) {
        layers_by_group.push_back(layerIdsForGroup(group.tag));
        group_block_nums.push_back(group.block_num);
    }

    os << indent1 << "# Attention Configuration:\n";
    OUTPUT_FIELD(reuse_cache_tail_blocks);
    OUTPUT_FIELD_EXPR("full_group_num",
                      std::count_if(topology_groups.begin(), topology_groups.end(), [](const GroupBase& group) {
                          return group.policy.group_type == CacheGroupType::FULL;
                      }));
    OUTPUT_FIELD_EXPR("linear_group_num",
                      std::count_if(topology_groups.begin(), topology_groups.end(), [](const GroupBase& group) {
                          return group.policy.group_type == CacheGroupType::LINEAR;
                      }));
    os << indent1 << "group_block_nums=" << rtp_llm::vectorToString(group_block_nums) << "\n";
    os << indent1 << "pool_block_weights={";
    for (const GroupBase& group : topology_groups) {
        os << group.tag << ":" << blockWeight(group.tag) << ",";
    }
    os << "}\n";
    os << "\n";

    os << indent1 << "# Cache Specifications:\n";
    OUTPUT_FIELD_EXPR("groups.size()", topology_groups.size());
    for (size_t i = 0; i < topology_groups.size(); ++i) {
        const auto& spec = topology_groups[i].get().spec;
        if (!spec) {
            os << indent1 << "groups[" << i << "].spec=null\n";
            continue;
        }

        os << indent1 << "groups[" << i << "] {\n";
        os << spec->debugString(indent + 2);
        os << indent1 << "}\n";
    }
    os << "\n";

    os << indent1 << "# Layer Mapping:\n";
    OUTPUT_FIELD_EXPR("layers_by_group.size()", layers_by_group.size());
    os << indent1 << "layers_by_group=" << rtp_llm::vectorsToString(layers_by_group) << "\n";
    OUTPUT_FIELD_EXPR("group_policies.size()", topology_groups.size());
    os << indent1 << "group_types=[";
    for (size_t i = 0; i < topology_groups.size(); ++i) {
        os << static_cast<int>(topology_groups[i].get().policy.group_type);
        if (i + 1 < topology_groups.size()) {
            os << ",";
        }
    }
    os << "]\n";
    OUTPUT_FIELD_EXPR("group_tags.size()", topology_groups.size());
    os << indent1 << "group_tags=[";
    for (size_t i = 0; i < topology_groups.size(); ++i) {
        os << topology_groups[i].get().tag;
        if (i + 1 < topology_groups.size()) {
            os << ",";
        }
    }
    os << "]\n";
    OUTPUT_FIELD_EXPR("layer_to_group_tags.size()", layer_all_num());
    os << indent1 << "layer_to_group_tags=[";
    bool first_layer = true;
    for (size_t module = 0; module < moduleCount(); ++module) {
        for (const auto& layer : moduleTopology(module).layers()) {
            if (!first_layer) {
                os << ", ";
            }
            first_layer = false;
            os << "[";
            for (size_t i = 0; i < layer.group_tags.size(); ++i) {
                if (i != 0) {
                    os << ",";
                }
                os << layer.group_tags[i];
            }
            os << "]";
        }
    }
    os << "]\n";
    os << "\n";

    OUTPUT_FIELD_EXPR("module_count", moduleCount());
#undef OUTPUT_FIELD
#undef OUTPUT_FIELD_EXPR

    os << indent_str << "}\n";
    return os.str();
}

}  // namespace rtp_llm
