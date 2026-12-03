#include "rtp_llm/cpp/cache/CacheConfig.h"

#include <rapidjson/document.h>
#include <set>

#include <algorithm>
#include <optional>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

namespace {

CacheGroupType groupTypeForSpec(const KVCacheSpec& spec) {
    return spec.type == KVCacheSpecType::LinearAttention ? CacheGroupType::LINEAR : CacheGroupType::FULL;
}

bool isFullAttentionSpec(KVCacheSpecType type) {
    return type == KVCacheSpecType::MultiHeadAttention || type == KVCacheSpecType::MultiHeadLatentAttention;
}

std::string cacheGroupPolicySummary(const CacheGroupPolicy& policy) {
    std::ostringstream os;
    os << "{group_type=" << cacheGroupTypeName(policy.group_type) << ", prefix_reuse=" << policy.enable_prefix_reuse
       << ", reservable=" << policy.reservable << ", explicit_block_num=" << policy.explicit_block_num
       << ", charge_to_paged_budget=" << policy.charge_to_paged_budget
       << ", memory_placement=" << static_cast<int>(policy.memory_placement)
       << ", active_tail_blocks=" << policy.active_tail_blocks << ", shared_chunk_state=" << policy.shared_chunk_state
       << ", validate_tail_blocks=" << policy.validate_tail_blocks
       << ", cp_mapping=" << static_cast<int>(policy.cp_mapping) << ", cp_slice=" << static_cast<int>(policy.cp_slice)
       << '}';
    return os.str();
}

std::string targetGroupSummary(const CacheConfig& target_config) {
    std::ostringstream os;
    os << '[';
    bool first = true;
    for (const auto& group : target_config.topology().groups()) {
        if (!first) {
            os << ", ";
        }
        first = false;
        os << "{tag=" << group.tag << ", group_type=" << cacheGroupTypeName(group.policy.group_type);
        if (group.spec != nullptr) {
            os << ", spec_type=" << static_cast<int>(group.spec->type)
               << ", dtype=" << static_cast<int>(group.spec->memoryLayoutDType())
               << ", block_size_bytes=" << group.spec->block_size_bytes()
               << ", scale_block_size_bytes=" << group.spec->scale_block_size_bytes();
        } else {
            os << ", spec=null";
        }
        os << ", seq_size_per_block=" << group.seqSizePerBlock()
           << ", kv_block_stride_bytes=" << group.kvBlockStrideBytes()
           << ", kv_scale_stride_bytes=" << group.kvScaleStrideBytes()
           << ", policy=" << cacheGroupPolicySummary(group.policy) << '}';
    }
    os << ']';
    return os.str();
}

std::optional<size_t> resolveDefaultMTPGroupAlias(const CacheConfig& target_config, const CacheConfig& propose_config) {
    if (propose_config.groupNums() != 1 || propose_config.topology().groups().front().tag != "default") {
        return std::nullopt;
    }

    for (const auto& group : target_config.topology().groups()) {
        if (group.tag == "default") {
            return std::nullopt;  // Exact tag matching remains authoritative.
        }
    }

    const auto& source_group = propose_config.topology().groups().front();
    if (source_group.policy.group_type != CacheGroupType::FULL || source_group.spec == nullptr
        || !isFullAttentionSpec(source_group.spec->type)) {
        return std::nullopt;
    }

    std::vector<size_t> candidates;
    for (size_t target_gid = 0; target_gid < target_config.topology().groups().size(); ++target_gid) {
        const auto& target_group = target_config.topology().groups()[target_gid];
        // The aliased draft layer uses its own MTP memory layout. Group-tag APIs still expose it as the target
        // group, however, so both logical block granularity and physical block shape must remain compatible.
        if (CacheConfig::samePolicy(target_group.policy, source_group.policy) && target_group.spec != nullptr
            && target_group.spec->type == source_group.spec->type
            && target_group.spec->memoryLayoutDType() == source_group.spec->memoryLayoutDType()
            && target_group.spec->block_size_bytes() == source_group.spec->block_size_bytes()
            && target_group.spec->scale_block_size_bytes() == source_group.spec->scale_block_size_bytes()
            && target_group.seqSizePerBlock() == source_group.seqSizePerBlock()
            && target_group.kvBlockStrideBytes() == source_group.kvBlockStrideBytes()
            && target_group.kvScaleStrideBytes() == source_group.kvScaleStrideBytes()) {
            candidates.push_back(target_gid);
        }
    }

    if (candidates.empty()) {
        const auto target_summary = targetGroupSummary(target_config);
        const auto source_policy  = cacheGroupPolicySummary(source_group.policy);
        RTP_LLM_FAIL("CacheConfig::mergeMTPModule no compatible target group for sole propose tag=default: "
                     "source_spec_type=%d source_dtype=%d source_seq_size_per_block=%zu "
                     "source_block_size_bytes=%zu source_scale_block_size_bytes=%zu "
                     "source_kv_block_stride_bytes=%zu source_kv_scale_stride_bytes=%zu "
                     "source_policy=%s target_groups=%s",
                     static_cast<int>(source_group.spec->type),
                     static_cast<int>(source_group.spec->memoryLayoutDType()),
                     source_group.seqSizePerBlock(),
                     source_group.spec->block_size_bytes(),
                     source_group.spec->scale_block_size_bytes(),
                     source_group.kvBlockStrideBytes(),
                     source_group.kvScaleStrideBytes(),
                     source_policy.c_str(),
                     target_summary.c_str());
    }
    if (candidates.size() > 1) {
        const auto target_summary = targetGroupSummary(target_config);
        RTP_LLM_FAIL("CacheConfig::mergeMTPModule ambiguous default FULL group mapping: "
                     "compatible target groups=%zu spec_type=%d target_groups=%s",
                     candidates.size(),
                     static_cast<int>(source_group.spec->type),
                     target_summary.c_str());
    }
    return candidates.front();
}

}  // namespace

bool CacheConfig::samePolicy(const CacheGroupPolicy& lhs, const CacheGroupPolicy& rhs) {
    return lhs.policyFingerprint() == rhs.policyFingerprint();
}

void CacheConfig::setTopology(std::vector<GroupBase> new_groups, std::vector<LayerBase> new_layers) {
    RTP_LLM_CHECK_WITH_INFO(!new_groups.empty(), "CacheConfig::setTopology requires at least one cache group");
    RTP_LLM_CHECK_WITH_INFO(!new_layers.empty(), "CacheConfig::setTopology requires at least one cache layer");
    RTP_LLM_CHECK_WITH_INFO(new_layers.size() >= layer_num,
                            "CacheConfig::setTopology layer count %zu is less than main layer count %u",
                            new_layers.size(),
                            layer_num);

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
                                "CacheConfig::setTopology group %zu tag=%s policy type %s does not match spec type %d",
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

    cache_topology = CacheTopology::create(std::move(new_groups), std::move(new_layers));
}

void CacheConfig::setGroupBlockLayout(const std::vector<std::string>& group_tags,
                                      const std::vector<uint32_t>&    block_nums,
                                      const std::vector<size_t>&      kv_block_stride_bytes,
                                      const std::vector<size_t>&      kv_scale_stride_bytes) {
    const size_t group_num = topology().groups().size();
    RTP_LLM_CHECK_WITH_INFO(group_tags.size() == group_num,
                            "CacheConfig::setGroupBlockLayout tags size %zu != group size %zu",
                            group_tags.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(block_nums.size() == group_num,
                            "CacheConfig::setGroupBlockLayout block_nums size %zu != group size %zu",
                            block_nums.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(kv_block_stride_bytes.size() == group_num,
                            "CacheConfig::setGroupBlockLayout kv stride size %zu != group size %zu",
                            kv_block_stride_bytes.size(),
                            group_num);
    RTP_LLM_CHECK_WITH_INFO(kv_scale_stride_bytes.size() == group_num,
                            "CacheConfig::setGroupBlockLayout scale stride size %zu != group size %zu",
                            kv_scale_stride_bytes.size(),
                            group_num);
    auto                            groups = topology().groups();
    std::unordered_set<std::string> seen_tags;
    for (size_t row = 0; row < group_num; ++row) {
        const auto& tag = group_tags[row];
        RTP_LLM_CHECK_WITH_INFO(
            seen_tags.emplace(tag).second, "CacheConfig::setGroupBlockLayout duplicate tag=%s", tag.c_str());
        auto group = std::find_if(
            groups.begin(), groups.end(), [&](const GroupBase& candidate) { return candidate.tag == tag; });
        RTP_LLM_CHECK_WITH_INFO(group != groups.end(), "CacheConfig::setGroupBlockLayout unknown tag=%s", tag.c_str());
        group->block_num = block_nums[row];
        RTP_LLM_CHECK_WITH_INFO(group->kvBlockStrideBytes() == kv_block_stride_bytes[row]
                                    && group->kvScaleStrideBytes() == kv_scale_stride_bytes[row],
                                "CacheConfig layout must match Spec for tag=%s",
                                tag.c_str());
    }
    cache_topology = CacheTopology::create(std::move(groups), topology().layers());
}

std::shared_ptr<const CacheTopology> CacheConfig::activeModelTopologyPtr() const {
    const auto& allocated_topology = topologyPtr();
    if (mtp_sub_configs.empty()) {
        return allocated_topology;
    }
    RTP_LLM_CHECK_WITH_INFO(mtp_sub_configs.front() != nullptr && mtp_sub_configs.front()->layer_num > 0,
                            "active MTP module 0 must have a nonempty cache config");
    const size_t active_layer_count = static_cast<size_t>(layer_num) + mtp_sub_configs.front()->layer_num;
    RTP_LLM_CHECK_WITH_INFO(active_layer_count <= allocated_topology->layers().size(),
                            "active model layers=%zu exceed allocated topology layers=%zu",
                            active_layer_count,
                            allocated_topology->layers().size());
    if (active_layer_count == allocated_topology->layers().size()) {
        return allocated_topology;
    }
    auto groups = allocated_topology->groups();
    auto layers = allocated_topology->layers();
    layers.resize(active_layer_count);
    return CacheTopology::create(std::move(groups), std::move(layers));
}

std::shared_ptr<CacheConfig>
CacheConfig::mergeMTPModule(const CacheConfig& propose_config, int module_index, uint32_t main_layer_num) {
    RTP_LLM_CHECK_WITH_INFO(local_kv_cache_sharded == propose_config.local_kv_cache_sharded,
                            "target and MTP must use the same local KV cache layout");
    RTP_LLM_CHECK_WITH_INFO(groupNums() > 0, "CacheConfig::mergeMTPModule requires destination topology");
    RTP_LLM_CHECK_WITH_INFO(propose_config.groupNums() > 0, "CacheConfig::mergeMTPModule requires propose topology");
    RTP_LLM_CHECK_WITH_INFO(module_index >= 0, "CacheConfig::mergeMTPModule invalid module_index=%d", module_index);

    const auto default_alias_target_gid = resolveDefaultMTPGroupAlias(*this, propose_config);
    bool       any_group                = false;
    for (const auto& propose_group : propose_config.topology().groups()) {
        const auto& tag              = propose_group.tag;
        const bool  has_exact_target = std::any_of(topology().groups().begin(),
                                                  topology().groups().end(),
                                                  [&tag](const auto& group) { return group.tag == tag; });
        // Every declared draft segment needs backing in an existing target
        // pool. Dropping an unmatched tag would also omit its memory budget.
        RTP_LLM_CHECK_WITH_INFO(has_exact_target || (!any_group && default_alias_target_gid.has_value()),
                                "CacheConfig::mergeMTPModule unmapped draft cache group tag=%s",
                                tag.c_str());
        any_group = true;
    }
    auto sub_cfg = std::make_shared<CacheConfig>(propose_config);
    /** Draft groups are rebuilt against target groups below; their wire format must
     * inherit the target's effective policy, including configs built without a model flag. */
    sub_cfg->model_has_multiple_cache_groups = usesGroupCacheTransferPolicy();

    const auto mtp_layer_num = propose_config.layer_num;
    RTP_LLM_CHECK_WITH_INFO(mtp_layer_num > 0, "CacheConfig::mergeMTPModule requires module layers");
    const auto total_layers =
        static_cast<uint64_t>(main_layer_num) + (static_cast<uint64_t>(module_index) + 1) * mtp_layer_num;
    RTP_LLM_CHECK_WITH_INFO(total_layers <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                            "CacheConfig::mergeMTPModule layer count exceeds int range");
    auto target_groups = topology().groups();
    auto target_layers = topology().layers();
    target_layers.resize(total_layers);
    for (size_t layer_id = 0; layer_id < target_layers.size(); ++layer_id) {
        target_layers[layer_id].layer_id = static_cast<int>(layer_id);
    }
    const auto                              target_group_num = target_groups.size();
    std::unordered_map<std::string, size_t> propose_gid_by_tag;
    for (size_t gid = 0; gid < propose_config.topology().groups().size(); ++gid) {
        propose_gid_by_tag.emplace(propose_config.topology().groups()[gid].tag, gid);
    }
    std::vector<GroupBase> sub_groups;
    std::vector<LayerBase> sub_layers(static_cast<size_t>(mtp_layer_num));
    sub_groups.reserve(target_group_num);

    for (size_t target_gid = 0; target_gid < target_group_num; ++target_gid) {
        const auto& tag             = target_groups[target_gid].tag;
        const auto  propose_it      = propose_gid_by_tag.find(tag);
        const bool  has_exact_group = propose_it != propose_gid_by_tag.end();
        const bool  uses_default_alias =
            !has_exact_group && default_alias_target_gid.has_value() && target_gid == *default_alias_target_gid;

        const CacheConfig* source_config = this;
        size_t             source_gid    = target_gid;
        if (has_exact_group) {
            source_config = &propose_config;
            source_gid    = propose_it->second;
        } else if (uses_default_alias) {
            source_config = &propose_config;
            source_gid    = 0;
        }
        const bool  has_propose_group = has_exact_group || uses_default_alias;
        const auto& source_group      = source_config->topology().groups()[source_gid];
        const auto  source_layer_ids  = source_config->layerIdsForGroup(source_group.tag);

        if (has_propose_group) {
            RTP_LLM_CHECK_WITH_INFO(samePolicy(target_groups[target_gid].policy, source_group.policy),
                                    "CacheConfig::mergeMTPModule incompatible pool policy for tag=%s",
                                    tag.c_str());
            // MTP reuses the target stream's physical/kernel block tables. Its
            // own backing may have different byte strides, but table entries
            // must address the same token spans in both model segments.
            RTP_LLM_CHECK_WITH_INFO(target_groups[target_gid].seqSizePerBlock() == source_group.seqSizePerBlock()
                                        && target_groups[target_gid].kernelSeqSizePerBlock()
                                               == source_group.kernelSeqSizePerBlock(),
                                    "CacheConfig::mergeMTPModule incompatible block token spans for tag=%s",
                                    tag.c_str());
            RTP_LLM_CHECK_WITH_INFO(
                source_layer_ids.size() == static_cast<size_t>(mtp_layer_num),
                "CacheConfig::mergeMTPModule source_tag=%s target_tag=%s must cover every module layer, "
                "got=%zu expected=%u",
                source_group.tag.c_str(),
                tag.c_str(),
                source_layer_ids.size(),
                mtp_layer_num);
            for (size_t local_layer_id = 0; local_layer_id < source_layer_ids.size(); ++local_layer_id) {
                RTP_LLM_CHECK_WITH_INFO(
                    source_layer_ids[local_layer_id] == static_cast<int>(local_layer_id),
                    "CacheConfig::mergeMTPModule source_tag=%s target_tag=%s source layers must be ordered 0..%u, "
                    "index=%zu value=%d",
                    source_group.tag.c_str(),
                    tag.c_str(),
                    mtp_layer_num - 1,
                    local_layer_id,
                    source_layer_ids[local_layer_id]);
            }
        }

        GroupBase sub_group = source_group;
        if (uses_default_alias) {
            RTP_LLM_LOG_INFO("CacheConfig::mergeMTPModule aliases propose tag=default to target tag=%s: "
                             "module=%d spec_type=%d dtype=%d seq_size_per_block=%zu "
                             "kv_block_stride_bytes=%zu kv_scale_stride_bytes=%zu",
                             tag.c_str(),
                             module_index,
                             static_cast<int>(source_group.spec->type),
                             static_cast<int>(source_group.spec->memoryLayoutDType()),
                             source_group.seqSizePerBlock(),
                             source_group.kvBlockStrideBytes(),
                             source_group.kvScaleStrideBytes());
            auto aliased_spec = source_group.spec->clone();
            aliased_spec->tag = tag;
            sub_group.tag     = tag;
            sub_group.spec    = std::move(aliased_spec);
        }

        if (!has_propose_group) {
            sub_groups.push_back(std::move(sub_group));
            continue;
        }

        for (int local_layer_id : source_layer_ids) {
            if (local_layer_id < 0 || local_layer_id >= static_cast<int>(mtp_layer_num)) {
                continue;
            }
            const auto global_layer_id = mtpGlobalLayerId(main_layer_num, module_index, mtp_layer_num, local_layer_id);
            RTP_LLM_CHECK_WITH_INFO(global_layer_id != std::numeric_limits<uint32_t>::max(),
                                    "CacheConfig::mergeMTPModule invalid global layer: main=%u module=%d "
                                    "module_layers=%u local=%d",
                                    main_layer_num,
                                    module_index,
                                    mtp_layer_num,
                                    local_layer_id);
            const auto global_layer = static_cast<size_t>(global_layer_id);

            auto& sub_layer    = sub_layers[static_cast<size_t>(local_layer_id)];
            sub_layer.layer_id = local_layer_id;
            sub_layer.group_tags.push_back(tag);

            target_layers[global_layer].group_tags.push_back(tag);
        }

        sub_groups.push_back(std::move(sub_group));
    }

    RTP_LLM_CHECK_WITH_INFO(sub_groups.size() == target_group_num,
                            "CacheConfig::mergeMTPModule sub group count %zu != target group count %zu",
                            sub_groups.size(),
                            target_group_num);
    for (size_t layer_id = 0; layer_id < sub_layers.size(); ++layer_id) {
        RTP_LLM_CHECK_WITH_INFO(!sub_layers[layer_id].group_tags.empty(),
                                "CacheConfig::mergeMTPModule missing group mapping for sub layer %zu",
                                layer_id);
    }

    sub_cfg->setTopology(std::move(sub_groups), std::move(sub_layers));
    setTopology(std::move(target_groups), std::move(target_layers));
    return sub_cfg;
}

const GroupBase& CacheConfig::physicalGroupForLayer(int layer_id, const std::string& tag) const {
    const auto& logical_group = topology().groupForLayer(layer_id, tag);
    if (layer_id < static_cast<int>(layer_num)) {
        return logical_group;
    }

    for (size_t module_index = 0; module_index < mtp_sub_configs.size(); ++module_index) {
        const auto& sub_config = mtp_sub_configs[module_index];
        RTP_LLM_CHECK_WITH_INFO(
            sub_config != nullptr, "CacheConfig has null MTP configuration at module=%zu", module_index);
        const auto first_layer_id =
            mtpGlobalLayerId(layer_num, static_cast<int>(module_index), sub_config->layer_num, 0);
        if (first_layer_id != std::numeric_limits<uint32_t>::max()
            && static_cast<uint64_t>(layer_id) >= first_layer_id
            && static_cast<uint64_t>(layer_id) - first_layer_id < sub_config->layer_num) {
            return sub_config->topology().groupForLayer(layer_id - static_cast<int>(first_layer_id), tag);
        }
    }

    RTP_LLM_FAIL("CacheConfig cannot resolve physical owner for layer=%d tag=%s", layer_id, tag.c_str());
}

void CacheConfig::fromGroupedSpecs(const std::vector<KVCacheSpecPtr>&   specs,
                                   const std::vector<std::vector<int>>& layers_by_group,
                                   const std::vector<CacheGroupType>&   types,
                                   const std::vector<std::string>&      tags,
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
    RTP_LLM_CHECK_WITH_INFO(tags.empty() || tags.size() == group_num,
                            "CacheConfig::fromGroupedSpecs tag count %zu != spec count %zu",
                            tags.size(),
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
        std::string tag = tags.empty() ? spec->tag : tags[gid];
        if (tag.empty() && group_num == 1) {
            tag = "default";
        }
        RTP_LLM_CHECK_WITH_INFO(
            !tag.empty(), "CacheConfig::fromGroupedSpecs requires non-empty tag for cache spec %zu", gid);
        auto stored_spec = spec->clone();
        stored_spec->tag = tag;

        GroupBase group;
        group.tag    = tag;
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
                                    tag.c_str(),
                                    layer_id,
                                    layer_num);
            auto& layer = new_layers[static_cast<size_t>(layer_id)];
            layer.group_tags.push_back(tag);
        }
    }

    setTopology(std::move(new_groups), std::move(new_layers));
}

std::vector<CacheConfig::PoolConfig> CacheConfig::parseTierPools(
    Tier tier, const std::string& json, const std::map<std::string, std::vector<std::string>>& members_by_tag) {
    rapidjson::Document document(rapidjson::kObjectType);
    if (!json.empty()) {
        document.Parse<rapidjson::kParseValidateEncodingFlag>(json.data(), json.size());
    }
    RTP_LLM_CHECK_WITH_INFO(json.find('\0') == std::string::npos && !document.HasParseError() && document.IsObject(),
                            "%s requires a JSON object of named physical pools",
                            tierName(tier));
    const bool device_weights =
        tier == Tier::DEVICE && std::all_of(document.MemberBegin(), document.MemberEnd(), [](const auto& entry) {
            return entry.value.IsInt();
        });
    if (json.empty() || device_weights) {
        for (const auto& [tag, members] : members_by_tag) {
            if (!document.HasMember(tag.c_str())) {
                rapidjson::Value name(tag.data(), tag.size(), document.GetAllocator());
                document.AddMember(name, 1u, document.GetAllocator());
            }
        }
    }
    std::vector<PoolConfig> pool_configs;
    std::set<std::string>   assigned_tags;
    for (const auto& entry : document.GetObject()) {
        const std::string pool_name(entry.name.GetString(), entry.name.GetStringLength());
        RTP_LLM_CHECK_WITH_INFO(!pool_name.empty() && pool_name.find('\0') == std::string::npos
                                    && (tier != Tier::DISK || pool_name.find('/') == std::string::npos),
                                "invalid %s pool name '%s'",
                                tierName(tier),
                                pool_name.c_str());
        const auto&              value = entry.value;
        std::vector<std::string> tags;
        if (value.IsObject()) {
            RTP_LLM_CHECK_WITH_INFO(value.MemberCount() == 2 && value.HasMember("weight")
                                        && value.HasMember("group_tags") && value["group_tags"].IsArray()
                                        && value["group_tags"].Size() >= 2 && !members_by_tag.count(pool_name),
                                    "shared %s pool '%s' requires a distinct name, group_tags and weight",
                                    tierName(tier),
                                    pool_name.c_str());
            for (const auto& member : value["group_tags"].GetArray()) {
                RTP_LLM_CHECK_WITH_INFO(
                    member.IsString(), "invalid member of %s pool '%s'", tierName(tier), pool_name.c_str());
                tags.emplace_back(member.GetString(), member.GetStringLength());
            }
            std::sort(tags.begin(), tags.end());
        } else {
            tags.push_back(pool_name);
        }
        const auto& weight = value.IsObject() ? value["weight"] : value;
        RTP_LLM_CHECK_WITH_INFO(weight.IsInt() && weight.GetInt() > 0,
                                "%s pool '%s' requires a positive integer weight",
                                tierName(tier),
                                pool_name.c_str());
        std::vector<std::string> model_tags;
        for (const auto& tag : tags) {
            const auto members = members_by_tag.find(tag);
            RTP_LLM_CHECK_WITH_INFO(members != members_by_tag.end() && assigned_tags.insert(tag).second,
                                    "unknown or duplicate group '%s' in %s pool '%s'",
                                    tag.c_str(),
                                    tierName(tier),
                                    pool_name.c_str());
            model_tags.insert(model_tags.end(), members->second.begin(), members->second.end());
        }
        std::sort(model_tags.begin(), model_tags.end());
        pool_configs.push_back({pool_name, std::move(model_tags), weight.GetUint()});
    }
    std::sort(pool_configs.begin(), pool_configs.end(), [](const auto& a, const auto& b) {
        return a.pool_name < b.pool_name;
    });
    for (size_t i = 1; i < pool_configs.size(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(pool_configs[i - 1].pool_name != pool_configs[i].pool_name,
                                "duplicate %s pool '%s'",
                                tierName(tier),
                                pool_configs[i].pool_name.c_str());
    }
    for (const auto& [tag, members] : members_by_tag) {
        RTP_LLM_CHECK_WITH_INFO(
            assigned_tags.count(tag), "%s group '%s' is missing its pool", tierName(tier), tag.c_str());
    }
    uint32_t common_weight = 0;
    for (const auto& pool_config : pool_configs) {
        common_weight = std::gcd(common_weight, pool_config.weight);
    }
    for (auto& pool_config : pool_configs) {
        pool_config.weight /= common_weight;
    }
    return pool_configs;
}

const CacheConfig::PoolConfig*
CacheConfig::findPoolConfig(const TierPools& tier_pools, Tier tier, const std::string& group_tag) {
    const auto layer = tier_pools.find(tier);
    if (layer != tier_pools.end()) {
        for (const auto& pool_config : layer->second) {
            const auto& tags = pool_config.group_tags;
            if (std::find(tags.begin(), tags.end(), group_tag) != tags.end()) {
                return &pool_config;
            }
        }
    }
    return nullptr;
}

const std::string& CacheConfig::poolName(Tier tier, const std::string& group_tag) const {
    const auto* pool_config = findPoolConfig(tier_pools, tier, group_tag);
    return pool_config ? pool_config->pool_name : group_tag;
}

uint32_t CacheConfig::blockWeight(const std::string& tag) const {
    const auto* pool_config = findPoolConfig(tier_pools, Tier::DEVICE, tag);
    return pool_config ? pool_config->weight : 1;
}

uint32_t CacheConfig::maxLocalDevicePoolWeight() const {
    uint32_t max_weight = 1;
    for (const auto& group : groups()) {
        const auto weight = blockWeight(group.tag);
        if (weight > max_weight && !layerIdsForGroup(group.tag).empty()) {
            max_weight = weight;
        }
    }
    return max_weight;
}

uint32_t CacheConfig::weightedUsableBlocks(uint32_t baseline, uint32_t weight, uint32_t max_weight) {
    RTP_LLM_CHECK(baseline > 0 && weight > 0 && max_weight > 0);
    if (weight >= max_weight) {
        return baseline - 1;
    }
    if (baseline == 1) {
        return 0;
    }
    return std::max<uint64_t>(1, static_cast<uint64_t>(baseline - 1) * weight / max_weight);
}

uint32_t CacheConfig::blockNumForGroup(const GroupBase& group, uint32_t baseline) const {
    uint32_t blocks = group.policy.explicit_block_num;
    if (blocks == 0) {
        const auto* pool_config = findPoolConfig(tier_pools, Tier::DEVICE, group.tag);
        blocks = pool_config ? 1 + weightedUsableBlocks(baseline, pool_config->weight, maxLocalDevicePoolWeight()) :
                               baseline;
    }
    RTP_LLM_CHECK_WITH_INFO(blocks <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
                            "cache pool '%s' block count exceeds int32 block ID range: blocks=%u",
                            group.tag.c_str(),
                            blocks);
    return blocks;
}

uint32_t CacheConfig::maxBaselineBlockNum() const {
    return std::numeric_limits<int32_t>::max();
}

void CacheConfig::finalizeBlockNums(uint32_t                   global_block_num,
                                    const RuntimeConfig&       runtime_config,
                                    const PPBlockNumOverrides* pp_overrides) {
    RTP_LLM_CHECK_WITH_INFO(global_block_num > 0, "cache configuration requires positive baseline block count");
    if (groupNums() == 0) {
        return;
    }

    auto groups = topology().groups();
    for (auto& group : groups) {
        // PP rank-scoped overrides (when present) are absolute per-group block
        // counts and take precedence over the weighted baseline share.
        if (pp_overrides != nullptr) {
            const auto it = pp_overrides->find(group.tag);
            RTP_LLM_CHECK_WITH_INFO(
                it != pp_overrides->end(), "cache group [%s] is missing from PP block overrides", group.tag.c_str());
            RTP_LLM_CHECK_WITH_INFO(it->second > 0, "cache group [%s] requires positive block count", group.tag.c_str());
            group.block_num = it->second;
        } else {
            group.block_num = blockNumForGroup(group, global_block_num);
        }
    }
    // The published topology already owns frozen Specs; changing capacity does
    // not require cloning their immutable byte layouts again.
    cache_topology = CacheTopology::create(std::move(groups), topology().layers());

    if (!mtp_sub_configs.empty()) {
        PPBlockNumOverrides mtp_block_nums;
        for (const auto& group : topology().groups()) {
            mtp_block_nums.emplace(group.tag, group.block_num);
        }
        for (auto& sub_cfg : mtp_sub_configs) {
            if (sub_cfg != nullptr) {
                sub_cfg->tier_pools = tier_pools;
                sub_cfg->finalizeBlockNums(global_block_num, runtime_config, &mtp_block_nums);
            }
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
    OUTPUT_FIELD(global_layer_begin);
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

    const auto&                   topology_groups = topology().groups();
    std::vector<uint32_t>         group_block_nums;
    std::vector<std::vector<int>> layers_by_group;
    layers_by_group.reserve(topology_groups.size());
    for (const auto& group : topology_groups) {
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
    for (const auto& group : topology_groups) {
        os << group.tag << ":" << blockWeight(group.tag) << ",";
    }
    os << "}\n";
    os << "\n";

    os << indent1 << "# Cache Specifications:\n";
    OUTPUT_FIELD_EXPR("groups.size()", topology_groups.size());
    for (size_t i = 0; i < topology_groups.size(); ++i) {
        const auto& spec = topology_groups[i].spec;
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
        os << static_cast<int>(topology_groups[i].policy.group_type);
        if (i + 1 < topology_groups.size()) {
            os << ",";
        }
    }
    os << "]\n";
    OUTPUT_FIELD_EXPR("group_tags.size()", topology_groups.size());
    os << indent1 << "group_tags=[";
    for (size_t i = 0; i < topology_groups.size(); ++i) {
        os << topology_groups[i].tag;
        if (i + 1 < topology_groups.size()) {
            os << ",";
        }
    }
    os << "]\n";
    OUTPUT_FIELD_EXPR("layer_to_group_tags.size()", topology().layers().size());
    os << indent1 << "layer_to_group_tags=[";
    bool first_layer = true;
    for (const auto& layer : topology().layers()) {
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
    os << "]\n";
    os << "\n";

    os << indent1 << "# MTP Configurations:\n";
    OUTPUT_FIELD_EXPR("mtp_sub_configs.size()", mtp_sub_configs.size());
    for (size_t i = 0; i < mtp_sub_configs.size(); ++i) {
        const auto& sub = mtp_sub_configs[i];
        if (!sub) {
            os << indent1 << "mtp_sub_configs[" << i << "]=null\n";
            continue;
        }
        os << indent1 << "mtp_sub_configs[" << i << "]:\n";
        os << sub->debugString(indent + 4);
    }
    os << "\n";

#undef OUTPUT_FIELD
#undef OUTPUT_FIELD_EXPR

    os << indent_str << "}\n";
    return os.str();
}

}  // namespace rtp_llm
