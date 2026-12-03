#include "rtp_llm/cpp/cache/PPTopologyValidator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {

namespace {

std::string joinTags(const std::vector<StageCacheGroupSnapshot>& groups) {
    std::ostringstream oss;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << groups[i].tag;
    }
    return oss.str();
}

PPValidationResult fail(std::string error) {
    PPValidationResult result;
    result.ok    = false;
    result.error = std::move(error);
    return result;
}

/** Fills per-tag construction inputs from the completed canonical table. */
void deriveConstructionInputs(PPValidationResult& result) {
    uint32_t paged_min = std::numeric_limits<uint32_t>::max();
    uint32_t any_max   = 0;
    result.agreed.block_num_overrides.clear();
    result.agreed.block_num_overrides.reserve(result.canonical_groups.size());
    for (const auto& entry : result.canonical_groups) {
        result.agreed.block_num_overrides.emplace(entry.tag, entry.logical_block_num);
        any_max = std::max(any_max, entry.logical_block_num);
        const bool follows_global_budget =
            entry.explicit_block_num == 0
            && (entry.type == CacheGroupType::FULL || entry.type == CacheGroupType::LINEAR);
        if (follows_global_budget) {
            paged_min = std::min(paged_min, entry.logical_block_num);
        }
    }
    if (paged_min == std::numeric_limits<uint32_t>::max()) {
        paged_min = any_max;
    }
    RTP_LLM_CHECK_WITH_INFO(paged_min > 0, "PP canonical table yielded a non-positive top-level block count");
    result.agreed.paged_block_num = paged_min;
}

CanonicalGroupEntry makeCanonicalGroupEntry(const StageCacheGroupSnapshot& group) {
    CanonicalGroupEntry entry;
    entry.tag                       = group.tag;
    entry.type                      = group.type;
    entry.seq_size_per_block        = group.seq_size_per_block;
    entry.kernel_seq_size_per_block = group.kernel_seq_size_per_block;
    entry.cache_key_token_stride    = group.cache_key_token_stride;
    entry.logical_block_num         = group.has_local_backing ? group.block_num : 0;
    entry.explicit_block_num        = group.explicit_block_num;
    entry.policy_fingerprint        = group.policy_fingerprint;
    return entry;
}

std::string
validateAndMergeCanonicalGroup(CanonicalGroupEntry& entry, const StageCacheGroupSnapshot& group, size_t stage_index) {
    if (group.type != entry.type) {
        return "stage " + std::to_string(stage_index) + " group [" + group.tag
               + "] type differs from the canonical entry";
    }
    if (group.seq_size_per_block != entry.seq_size_per_block) {
        return "stage " + std::to_string(stage_index) + " group [" + group.tag + "] seq_size_per_block "
               + std::to_string(group.seq_size_per_block) + " != canonical " + std::to_string(entry.seq_size_per_block);
    }
    if (group.kernel_seq_size_per_block != entry.kernel_seq_size_per_block) {
        return "stage " + std::to_string(stage_index) + " group [" + group.tag + "] kernel_seq_size_per_block "
               + std::to_string(group.kernel_seq_size_per_block) + " != canonical "
               + std::to_string(entry.kernel_seq_size_per_block);
    }
    if (group.cache_key_token_stride != entry.cache_key_token_stride) {
        return "stage " + std::to_string(stage_index) + " group [" + group.tag + "] cache_key_token_stride "
               + std::to_string(group.cache_key_token_stride) + " != canonical "
               + std::to_string(entry.cache_key_token_stride);
    }
    if (group.explicit_block_num != entry.explicit_block_num) {
        return "stage " + std::to_string(stage_index) + " group [" + group.tag + "] explicit_block_num "
               + std::to_string(group.explicit_block_num) + " != canonical " + std::to_string(entry.explicit_block_num);
    }
    if (group.policy_fingerprint != entry.policy_fingerprint) {
        return "stage " + std::to_string(stage_index) + " group [" + group.tag + "] policy [" + group.policy_fingerprint
               + "] != canonical [" + entry.policy_fingerprint + "]";
    }
    if (group.has_local_backing) {
        entry.logical_block_num =
            entry.logical_block_num == 0 ? group.block_num : std::min(entry.logical_block_num, group.block_num);
    }
    return {};
}

std::string validateTierSizing(const StageCacheSnapshot& stage, const BlockTreeCacheSizing& expected) {
    const auto& sizing = stage.block_tree;
    if ((sizing.host_budget_bytes > 0) != (expected.host_budget_bytes > 0)
        || (sizing.disk_budget_bytes > 0) != (expected.disk_budget_bytes > 0)) {
        return "HOST/DISK cache enablement differs across PP stages";
    }
    if (sizing.host_budget_bytes == 0 && sizing.disk_budget_bytes == 0) {
        return {};
    }
    if (sizing.tier_pools != expected.tier_pools) {
        return "HOST/DISK shared pools differ across PP stages";
    }
    std::unordered_set<CacheGroupType> remaining_types;
    std::unordered_set<std::string>    seen_records;
    for (const auto& group : stage.groups) {
        if (group.block_tree_group_member && group.has_local_backing) {
            remaining_types.insert(group.type);
        }
    }
    for (const auto& group_set : sizing.group_sets) {
        const auto member = std::find_if(stage.groups.begin(), stage.groups.end(), [&](const auto& group) {
            return group.tag
                   == (group_set.local_device_tag.empty() ? group_set.first_group_tag : group_set.local_device_tag);
        });
        if (member == stage.groups.end() || !member->block_tree_group_member || !member->has_local_backing
            || group_set.pool_stride == 0 || !seen_records.insert(group_set.first_group_tag).second) {
            return "invalid or duplicate BlockTreeCache group-set sizing";
        }
        remaining_types.erase(member->type);
    }
    return remaining_types.empty() ? "" : "missing BlockTreeCache group-set sizing";
}

void mergeMinBlockNums(TierBlockNumOverrides& counts, const TierBlockNumOverrides& candidates) {
    for (const auto& [pool_name, count] : candidates) {
        auto [it, inserted] = counts.emplace(pool_name, count);
        if (!inserted) {
            it->second = std::min(it->second, count);
        }
    }
}

}  // namespace

StageCacheSnapshot StageCacheSnapshot::captureLocalStage(const CacheConfig&          config,
                                                         uint32_t                    local_block_num,
                                                         const BlockTreeCacheSizing& block_tree_sizing) {
    std::unordered_set<std::string> local_tags;
    for (const auto& layer : config.topology().layers()) {
        local_tags.insert(layer.group_tags.begin(), layer.group_tags.end());
    }

    StageCacheSnapshot snapshot;
    snapshot.groups.reserve(config.topology().groups().size());
    for (const auto& group : config.topology().groups()) {
        StageCacheGroupSnapshot captured;
        captured.tag                       = group.tag;
        captured.type                      = group.policy.group_type;
        captured.has_local_backing         = local_tags.count(group.tag) != 0;
        captured.block_tree_group_member   = cacheGroupParticipatesInBlockTree(group.policy);
        captured.seq_size_per_block        = group.seqSizePerBlock();
        captured.kernel_seq_size_per_block = group.kernelSeqSizePerBlock();
        captured.cache_key_token_stride    = group.cacheKeyTokenStride();
        captured.block_num                 = captured.has_local_backing ? config.blockNumForGroup(group, local_block_num) : 0;
        captured.explicit_block_num        = group.policy.explicit_block_num;
        captured.policy_fingerprint        = group.policy.policyFingerprint();
        snapshot.groups.push_back(std::move(captured));
    }
    snapshot.block_tree = block_tree_sizing;
    return snapshot;
}

namespace {

constexpr char kFieldSep = '|';
constexpr char kTagSep   = '\x1f';
constexpr char kNumSep   = ',';

std::vector<std::string> splitFields(const std::string& s, char sep) {
    std::vector<std::string> parts;
    std::stringstream        ss(s);
    std::string              item;
    while (std::getline(ss, item, sep)) {
        parts.push_back(item);
    }
    return parts;
}

template<typename Item, typename Getter>
std::string joinGroupNums(const std::vector<Item>& groups, Getter getter) {
    std::ostringstream oss;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (i > 0) {
            oss << kNumSep;
        }
        oss << static_cast<unsigned long long>(getter(groups[i]));
    }
    return oss.str();
}

template<typename Item, typename Getter>
std::string joinGroupStrings(const std::vector<Item>& groups, Getter getter, const char* field_name) {
    std::ostringstream oss;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (i > 0) {
            oss << kTagSep;
        }
        const auto& value = getter(groups[i]);
        RTP_LLM_CHECK_WITH_INFO(value.find_first_of("\x1f|,") == std::string::npos,
                                "PP snapshot %s contains a wire-format delimiter: %s",
                                field_name,
                                value.c_str());
        oss << value;
    }
    return oss.str();
}

template<typename T>
std::vector<T> parseNums(const std::string& field, size_t expected_size) {
    std::vector<T> values;
    if (field.empty()) {
        RTP_LLM_CHECK_WITH_INFO(expected_size == 0, "PP snapshot is missing numeric entries");
        return values;
    }
    std::stringstream ss(field);
    std::string       item;
    while (std::getline(ss, item, kNumSep)) {
        values.push_back(static_cast<T>(std::stoull(item)));
    }
    RTP_LLM_CHECK_WITH_INFO(values.size() == expected_size,
                            "PP snapshot field has %zu entries, expected %zu",
                            values.size(),
                            expected_size);
    return values;
}

}  // namespace

std::string StageCacheSnapshot::serialize() const {
    std::ostringstream oss;
    oss << joinGroupStrings(
        groups, [](const auto& group) -> const std::string& { return group.tag; }, "tag")
        << kFieldSep << joinGroupNums(groups, [](const auto& group) { return group.type; }) << kFieldSep
        << joinGroupNums(groups, [](const auto& group) { return group.block_tree_group_member; }) << kFieldSep
        << joinGroupNums(groups, [](const auto& group) { return group.seq_size_per_block; }) << kFieldSep
        << joinGroupNums(groups, [](const auto& group) { return group.kernel_seq_size_per_block; }) << kFieldSep
        << joinGroupNums(groups, [](const auto& group) { return group.cache_key_token_stride; }) << kFieldSep
        << joinGroupNums(groups, [](const auto& group) { return group.block_num; }) << kFieldSep
        << joinGroupNums(groups, [](const auto& group) { return group.explicit_block_num; }) << kFieldSep
        << joinGroupStrings(
               groups,
               [](const auto& group) -> const std::string& { return group.policy_fingerprint; },
               "policy fingerprint")
        << kFieldSep
        << joinGroupStrings(
               block_tree.group_sets,
               [](const auto& group_set) -> const std::string& { return group_set.first_group_tag; },
               "first group tag")
        << kFieldSep
        << joinGroupNums(block_tree.group_sets, [](const auto& group_set) { return group_set.pool_stride; })
        << kFieldSep << joinGroupNums(groups, [](const auto& group) { return group.has_local_backing; }) << kFieldSep
        << block_tree.host_budget_bytes << kFieldSep << block_tree.disk_budget_bytes << kFieldSep;
    oss << "pools";
    for (const auto& record : block_tree.group_sets) {
        oss << ' ' << std::quoted(record.local_device_tag);
    }
    for (const auto& [tier, pool_configs] : block_tree.tier_pools) {
        for (const auto& pool_config : pool_configs) {
            oss << ' ' << static_cast<int>(tier) << ' ' << std::quoted(pool_config.pool_name) << ' '
                << pool_config.weight << ' ' << pool_config.group_tags.size();
            for (const auto& tag : pool_config.group_tags) {
                oss << ' ' << std::quoted(tag);
            }
        }
    }
    return oss.str();
}

StageCacheSnapshot StageCacheSnapshot::deserialize(const std::string& payload) {
    std::istringstream       wire(payload);
    std::vector<std::string> fields(14);
    for (auto& field : fields) {
        RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(std::getline(wire, field, kFieldSep)),
                                "PP snapshot payload is malformed");
    }
    auto group_tags = splitFields(fields[0], kTagSep);
    if (fields[0].empty()) {
        group_tags.clear();
    }
    const auto group_types                 = parseNums<CacheGroupType>(fields[1], group_tags.size());
    const auto block_tree_group_membership = parseNums<uint8_t>(fields[2], group_tags.size());
    const auto seq_size_per_block          = parseNums<size_t>(fields[3], group_tags.size());
    const auto kernel_seq_size_per_block   = parseNums<size_t>(fields[4], group_tags.size());
    const auto cache_key_token_strides     = parseNums<size_t>(fields[5], group_tags.size());
    const auto block_nums                  = parseNums<uint32_t>(fields[6], group_tags.size());
    const auto explicit_block_nums         = parseNums<uint32_t>(fields[7], group_tags.size());
    const auto local_backing_flags         = parseNums<uint8_t>(fields[11], group_tags.size());
    auto       policy_fingerprints         = splitFields(fields[8], kTagSep);
    if (fields[8].empty()) {
        policy_fingerprints.clear();
    }
    RTP_LLM_CHECK_WITH_INFO(policy_fingerprints.size() == group_tags.size(),
                            "PP snapshot policy fingerprint field has %zu entries, expected %zu",
                            policy_fingerprints.size(),
                            group_tags.size());
    RTP_LLM_CHECK_WITH_INFO(std::all_of(block_tree_group_membership.begin(),
                                        block_tree_group_membership.end(),
                                        [](uint8_t value) { return value == 0 || value == 1; }),
                            "PP snapshot block-tree membership field must contain only 0 or 1");

    StageCacheSnapshot snapshot;
    snapshot.groups.reserve(group_tags.size());
    for (size_t i = 0; i < group_tags.size(); ++i) {
        StageCacheGroupSnapshot group;
        group.tag                       = std::move(group_tags[i]);
        group.type                      = group_types[i];
        group.block_tree_group_member   = block_tree_group_membership[i] != 0;
        group.has_local_backing         = local_backing_flags[i] != 0;
        group.seq_size_per_block        = seq_size_per_block[i];
        group.kernel_seq_size_per_block = kernel_seq_size_per_block[i];
        group.cache_key_token_stride    = cache_key_token_strides[i];
        group.block_num                 = block_nums[i];
        group.explicit_block_num        = explicit_block_nums[i];
        group.policy_fingerprint        = std::move(policy_fingerprints[i]);
        snapshot.groups.push_back(std::move(group));
    }
    auto       first_group_tags = splitFields(fields[9], kTagSep);
    const auto strides          = parseNums<size_t>(fields[10], first_group_tags.size());
    for (size_t i = 0; i < first_group_tags.size(); ++i) {
        snapshot.block_tree.group_sets.push_back({std::move(first_group_tags[i]), strides[i]});
    }
    snapshot.block_tree.host_budget_bytes = std::stoull(fields[12]);
    snapshot.block_tree.disk_budget_bytes = std::stoull(fields[13]);
    std::string format;
    wire >> format;
    if (format == "1" && wire.eof()) {
        return snapshot;
    }
    RTP_LLM_CHECK_WITH_INFO(format == "pools", "invalid PP pool configuration");
    for (auto& record : snapshot.block_tree.group_sets) {
        RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(wire >> std::quoted(record.local_device_tag)),
                                "invalid PP local device tag");
    }
    while (wire >> std::ws && !wire.eof()) {
        int         tier;
        std::string pool_name;
        uint32_t    weight;
        size_t      members;
        RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(wire >> tier >> std::quoted(pool_name) >> weight >> members),
                                "invalid PP pool");
        RTP_LLM_CHECK_WITH_INFO((tier == static_cast<int>(Tier::HOST) || tier == static_cast<int>(Tier::DISK))
                                    && !pool_name.empty() && weight && members && members <= snapshot.groups.size(),
                                "invalid PP pool description");
        CacheConfig::PoolConfig pool_config{std::move(pool_name), {}, weight};
        for (size_t i = 0; i < members; ++i) {
            std::string tag;
            RTP_LLM_CHECK_WITH_INFO(wire >> std::quoted(tag) && !tag.empty(), "invalid PP pool member");
            pool_config.group_tags.push_back(std::move(tag));
        }
        auto& pool_configs = snapshot.block_tree.tier_pools[static_cast<Tier>(tier)];
        RTP_LLM_CHECK_WITH_INFO(
            std::none_of(pool_configs.begin(),
                         pool_configs.end(),
                         [&](const auto& existing) { return existing.pool_name == pool_config.pool_name; }),
            "duplicate PP pool");
        pool_configs.push_back(std::move(pool_config));
    }
    return snapshot;
}

PPValidationResult validatePPTopology(const std::vector<StageCacheSnapshot>& stages) {
    PPValidationResult result;

    if (stages.empty()) {
        result.ok = true;
        return result;
    }

    std::unordered_map<std::string, size_t> canonical_index;
    for (size_t s = 0; s < stages.size(); ++s) {
        const auto& stage = stages[s];
        if (s == 0 && stage.groups.empty()) {
            return fail("stage 0 cache snapshot has no cache groups");
        }

        std::unordered_set<std::string> unique_tags;
        for (const auto& group : stage.groups) {
            if (group.tag.empty() || !unique_tags.emplace(group.tag).second) {
                return fail("stage " + std::to_string(s) + " has an empty or duplicate cache group tag [" + group.tag
                            + "]");
            }
            if (group.has_local_backing && group.block_num < 2) {
                return fail("stage " + std::to_string(s) + " group [" + group.tag
                            + "] has invalid local block capacity " + std::to_string(group.block_num));
            }
            if (s == 0) {
                canonical_index.emplace(group.tag, result.canonical_groups.size());
                result.canonical_groups.push_back(makeCanonicalGroupEntry(group));
                continue;
            }

            const auto it = canonical_index.find(group.tag);
            if (it == canonical_index.end()) {
                return fail("stage " + std::to_string(s) + " declares logical cache group [" + group.tag
                            + "] that is absent from stage 0 [" + joinTags(stages.front().groups) + "]");
            }
            auto& entry = result.canonical_groups[it->second];
            if (const auto error = validateAndMergeCanonicalGroup(entry, group, s); !error.empty()) {
                return fail(error);
            }
        }

        if (unique_tags.size() != canonical_index.size()) {
            return fail("stage " + std::to_string(s) + " logical cache groups [" + joinTags(stage.groups)
                        + "] do not match stage 0 [" + joinTags(stages.front().groups) + "]");
        }
        if (const auto error = validateTierSizing(stage, stages.front().block_tree); !error.empty()) {
            return fail("stage " + std::to_string(s) + ": " + error);
        }
    }

    for (const auto& group : result.canonical_groups) {
        if (group.logical_block_num == 0) {
            return fail("cache group [" + group.tag + "] has no PP stage with local backing");
        }
    }
    deriveConstructionInputs(result);
    std::unordered_map<std::string, std::pair<unsigned __int128, size_t>> record_strides;
    for (size_t s = 0; s < stages.size(); ++s) {
        const auto& sizing = stages[s].block_tree;
        if (sizing.host_budget_bytes == 0 && sizing.disk_budget_bytes == 0) {
            continue;
        }
        try {
            std::vector<GroupSetPoolSizing> group_set_sizes;
            for (const auto& group_set : sizing.group_sets) {
                const auto& device_tag =
                    group_set.local_device_tag.empty() ? group_set.first_group_tag : group_set.local_device_tag;
                const auto& group = result.canonical_groups[canonical_index.at(device_tag)];
                group_set_sizes.push_back({group_set.first_group_tag, group.logical_block_num, group_set.pool_stride});
                auto& [stride_sum, owner_count] = record_strides[group_set.first_group_tag];
                stride_sum += group_set.pool_stride;
                ++owner_count;
            }
            const auto counts = computeHostDiskBlockCounts(group_set_sizes, sizing);
            if (!counts.ok()) {
                return fail(std::string(counts.status().message()) + " on stage " + std::to_string(s));
            }
            mergeMinBlockNums(result.agreed.block_tree.host, counts->host);
            mergeMinBlockNums(result.agreed.block_tree.disk, counts->disk);
        } catch (const std::exception& e) {
            return fail("BlockTreeCache capacity on stage " + std::to_string(s) + ": " + e.what());
        }
    }
    for (const auto& [tag, strides] : record_strides) {
        const auto& [stride_sum, owner_count] = strides;
        result.agreed.block_tree.mean_record_stride_bytes[tag] =
            static_cast<size_t>((stride_sum + owner_count - 1) / owner_count);
    }
    result.ok = true;
    return result;
}

std::vector<std::string> collectPPStagePayloads(const std::string& payload, int64_t pp_size) {
    const auto local_size = torch::tensor({static_cast<int64_t>(payload.size())}, torch::kInt64);
    auto       sizes      = torch::empty({pp_size}, torch::kInt64);
    execAllGather({{sizes}, ParallelMode::PP, {local_size}, false});

    // The existing tensor all-gather stages CPU buffers through NCCL and copies them back before returning.
    const auto* size_data = sizes.data_ptr<int64_t>();
    const auto  max_size  = *std::max_element(size_data, size_data + pp_size);
    auto        send      = torch::zeros({max_size}, torch::kUInt8);
    std::memcpy(send.data_ptr(), payload.data(), payload.size());
    auto received = torch::empty({pp_size, max_size}, torch::kUInt8);
    execAllGather({{received}, ParallelMode::PP, {send}, false});

    const auto*              data = received.data_ptr<uint8_t>();
    std::vector<std::string> stages;
    stages.reserve(static_cast<size_t>(pp_size));
    for (int64_t s = 0; s < pp_size; ++s) {
        stages.emplace_back(reinterpret_cast<const char*>(data + s * max_size), size_data[s]);
    }
    return stages;
}

std::vector<StageCacheSnapshot> PPSnapshotCollector::collect() {
    const auto                      payloads = collectPPStagePayloads(local_.serialize(), pp_size_);
    std::vector<StageCacheSnapshot> stages;
    stages.reserve(payloads.size());
    for (size_t s = 0; s < payloads.size(); ++s) {
        try {
            stages.push_back(StageCacheSnapshot::deserialize(payloads[s]));
        } catch (const std::exception& e) {
            RTP_LLM_FAIL("PP snapshot exchange: stage %zu payload rejected: %s", s, e.what());
        }
    }
    return stages;
}

NegotiatedCapacity PPCacheCapacityNegotiator::negotiate(const CacheConfig&          topology,
                                                        uint32_t                    local_block_num,
                                                        const BlockTreeCacheSizing& block_tree_sizing,
                                                        const RuntimeConfig&        /*runtime_config*/) {
    auto snapshot = StageCacheSnapshot::captureLocalStage(topology, local_block_num, block_tree_sizing);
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
