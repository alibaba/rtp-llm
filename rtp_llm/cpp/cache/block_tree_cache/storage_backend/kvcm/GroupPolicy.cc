#include <sstream>
#include <bitset>
#include <algorithm>
#include <typeinfo>
#include <limits>
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/GroupPolicy.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace kvcm {

namespace {

std::string getBitHashStr(uint64_t bithash, size_t width = 64) {
    std::string res = std::bitset<64>(bithash).to_string().substr(64 - width);
    return "0b" + res;
}

}  // namespace

std::string genLocationSpecName(int                tp_rank,
                                const std::string& group_name,
                                const std::string& model_name,
                                bool               merge_full) {
    const bool legacy_dsv41_specs = model_name == "DeepSeekV41" || model_name == "DeepSeekV41DSpark";
    if (merge_full && legacy_dsv41_specs
        && (group_name == "Fglobal_kv_1" || group_name == "Fhca_kv" || group_name == "Fglobal_kv_2"
            || group_name == "Fcsa_kv" || group_name == "Findexer_kv")) {
        return "F_TP" + std::to_string(tp_rank);
    }
    if (group_name == "Fglobal_kv_1" || (legacy_dsv41_specs && group_name == "Fhca_kv")) {
        return "F0_TP" + std::to_string(tp_rank);
    }
    if (group_name == "Fglobal_kv_2" || (legacy_dsv41_specs && group_name == "Fcsa_kv")) {
        return "F1_TP" + std::to_string(tp_rank);
    }
    if (group_name == "Findexer_kv") {
        return "F2_TP" + std::to_string(tp_rank);
    }
    if (group_name == "Lcsa_state") {
        return "S3_TP" + std::to_string(tp_rank);
    }
    if (group_name == "Lswa_kv") {
        return "S4_TP" + std::to_string(tp_rank);
    }
    return "tp" + std::to_string(tp_rank) + "_" + group_name;
}

std::vector<std::string> GroupPolicy::protocolGroupTags() const {
    std::vector<std::string> tags;
    tags.reserve(cache_config_->allGroupNums());
    for (const GroupBase& group : cache_config_->allGroups()) {
        if (group.policy.enable_prefix_reuse && !cache_config_->backedLayerIdsForGroup(group.tag).empty()) {
            tags.push_back(group.tag);
        }
    }
    return tags;
}

std::vector<std::pair<int, std::string>> GroupPolicy::layerEncounterOrder() const {
    std::vector<std::pair<int, std::string>> encounter;
    for (size_t module_id = 0; module_id < cache_config_->moduleCount(); ++module_id) {
        std::unordered_map<std::string, int> tag_ordinals;
        const auto&                          topology = cache_config_->topology(module_id);
        const auto                           range = cache_config_->backedModuleLayerRange(module_id);
        for (uint32_t layer_id = range.begin; layer_id < range.end(); ++layer_id) {
            for (const auto& tag : topology.layer(layer_id).group_tags) {
                if (topology.group(tag).policy.enable_prefix_reuse)
                    encounter.emplace_back(tag_ordinals[tag]++, tag);
            }
        }
    }
    return encounter;
}

size_t GroupPolicy::blockSizeBytesForTag(const std::string& tag) const {
    return cache_config_->blockSizeBytesForGroup(tag);
}

bool GroupPolicy::buildLocationSpecGroups(int                 tp_size,
                                          LocationSpecGroups& location_spec_groups,
                                          const std::string&  model_name,
                                          bool                merge_full) {
    if (tp_size <= 0 || groups_.empty()) {
        RTP_LLM_LOG_ERROR("cannot build KVCM location groups: tp_size=%d groups=%zu", tp_size, groups_.size());
        return false;
    }
    LocationSpecGroups                        new_location_spec_groups;
    std::unordered_map<uint64_t, std::string> new_location_spec_group_map;
    SpecInfoMap                               new_spec_name_to_info;
    std::vector<std::string>                  compound_group_names;
    uint64_t                                  compound_mask = 0;
    for (const auto& [group_id, group] : groups_) {
        auto [group_it, inserted] = new_location_spec_groups.emplace(group.group_name, std::vector<std::string>{});
        if (!inserted) {
            RTP_LLM_LOG_ERROR("duplicate KVCM singleton location group [%s]", group.group_name.c_str());
            return false;
        }
        const bool compound_member = genLocationSpecName(0, group.group_name, model_name, merge_full)
                                     != genLocationSpecName(0, group.group_name, model_name);
        if (compound_member) {
            // The caller validates the three compatible FULL groups before enabling merge_full.
            compound_group_names.push_back(group.group_name);
            compound_mask |= group.group_name_bithash;
        } else {
            new_location_spec_group_map[group.group_name_bithash] = group.group_name;
        }
        for (int rank = 0; rank < tp_size; ++rank) {
            const std::string spec_name = genLocationSpecName(rank, group.group_name, model_name, merge_full);
            group_it->second.push_back(spec_name);
            const auto [spec_it, spec_inserted] =
                new_spec_name_to_info.emplace(spec_name, SpecInfo{group_id, rank, group.tag, {group_id}});
            if (!spec_inserted) {
                if (!compound_member) {
                    RTP_LLM_LOG_ERROR("duplicate KVCM location spec [%s]", spec_name.c_str());
                    return false;
                }
                spec_it->second.group_ids.push_back(group_id);
            }
        }
    }
    for (auto& [name, info] : new_spec_name_to_info) {
        (void)name;
        if (info.group_ids.size() > 1) {
            std::sort(info.group_ids.begin(), info.group_ids.end(), [&](int32_t lhs, int32_t rhs) {
                return groups_.at(lhs).group_name < groups_.at(rhs).group_name;
            });
        }
    }

    for (uint64_t aggregate_mask : reachableAggregateMasks()) {
        uint64_t                                                      matched_mask = 0;
        std::vector<std::pair<std::string, std::vector<std::string>>> selected_groups;
        for (const auto& [group_id, group] : groups_) {
            (void)group_id;
            if ((aggregate_mask & group.group_name_bithash) == 0) {
                continue;
            }
            matched_mask |= group.group_name_bithash;
            selected_groups.emplace_back(group.group_name, new_location_spec_groups.at(group.group_name));
        }
        if (aggregate_mask == 0 || matched_mask != aggregate_mask
            || ((aggregate_mask & compound_mask) != 0 && (aggregate_mask & compound_mask) != compound_mask)) {
            RTP_LLM_LOG_ERROR("invalid KVCM aggregate mask [%lu], matched [%lu]", aggregate_mask, matched_mask);
            return false;
        }
        std::sort(selected_groups.begin(), selected_groups.end());
        std::string              aggregate_name;
        std::vector<std::string> aggregate_specs;
        for (const auto& [group_name, singleton_specs] : selected_groups) {
            aggregate_name += group_name;
            for (const auto& spec_name : singleton_specs) {
                if (std::find(aggregate_specs.begin(), aggregate_specs.end(), spec_name) == aggregate_specs.end()) {
                    aggregate_specs.push_back(spec_name);
                }
            }
        }
        new_location_spec_group_map[aggregate_mask] = aggregate_name;
        const auto [unused_it, inserted] =
            new_location_spec_groups.emplace(std::move(aggregate_name), std::move(aggregate_specs));
        (void)unused_it;
        // A one-group aggregate intentionally aliases its singleton.
        if (!inserted && selected_groups.size() != 1) {
            RTP_LLM_LOG_ERROR("duplicate KVCM aggregate location group");
            return false;
        }
    }
    for (const auto& group_name : compound_group_names) {
        new_location_spec_groups.erase(group_name);
    }
    if (model_name == "DeepSeekV41" || model_name == "DeepSeekV41DSpark") {
        // Rename only the published groups; keep spec order and writable masks unchanged.
        static const std::map<std::string, std::string> compact_names{
            {"Fhca_kv", "F0"},
            {"Fglobal_kv_1", "F0"},
            {"Fcsa_kv", "F1"},
            {"Fglobal_kv_2", "F1"},
            {"Findexer_kv", "F2"},
            {"Lcsa_state", "L3"},
            {"Lswa_kv", "L4"},
            {"Fcsa_kvFhca_kvFindexer_kv", "F"},
            {"Fglobal_kv_1Fglobal_kv_2Findexer_kv", "F"},
            {"Fcsa_kvFhca_kvFindexer_kvLcsa_stateLswa_kv", "FL"},
            {"Fglobal_kv_1Fglobal_kv_2Findexer_kvLcsa_stateLswa_kv", "FL"},
        };
        LocationSpecGroups compact_groups;
        for (auto& [name, specs] : new_location_spec_groups) {
            const auto  it           = compact_names.find(name);
            const auto& compact_name = it == compact_names.end() ? name : it->second;
            if (!compact_groups.emplace(compact_name, std::move(specs)).second) {
                RTP_LLM_LOG_ERROR("duplicate KVCM compact location group [%s]", compact_name.c_str());
                return false;
            }
        }
        for (auto& [mask, name] : new_location_spec_group_map) {
            (void)mask;
            if (const auto it = compact_names.find(name); it != compact_names.end()) {
                name = it->second;
            }
        }
        new_location_spec_groups = std::move(compact_groups);
    }
    location_spec_group_map_ = std::move(new_location_spec_group_map);
    spec_name_to_info_       = std::move(new_spec_name_to_info);
    all_spec_names_.clear();
    all_spec_names_.reserve(spec_name_to_info_.size());
    for (const auto& [spec_name, spec_info] : spec_name_to_info_) {
        (void)spec_info;
        all_spec_names_.push_back(spec_name);
    }
    rebuildDerivedSpecInfo();
    location_spec_groups = std::move(new_location_spec_groups);
    return true;
}

bool GroupPolicy::validateLocationSpecs(const kv_cache_manager::Location& location,
                                        const SpecNames&                  expected_specs,
                                        const char*                       kind) const {
    if (location.size() != expected_specs.size()) {
        RTP_LLM_LOG_WARNING(
            "invalid KVCM %s spec count: expected=%zu actual=%zu", kind, expected_specs.size(), location.size());
        return false;
    }
    std::vector<std::string_view> actual_specs;
    actual_specs.reserve(location.size());
    for (const auto& unit : location) {
        actual_specs.emplace_back(unit.spec_name);
    }
    std::sort(actual_specs.begin(), actual_specs.end());
    for (size_t index = 0; index < expected_specs.size(); ++index) {
        if (actual_specs[index] != expected_specs[index]) {
            RTP_LLM_LOG_WARNING("invalid KVCM %s spec set at index=%zu: expected=%s actual=%.*s",
                                kind,
                                index,
                                expected_specs[index].c_str(),
                                static_cast<int>(actual_specs[index].size()),
                                actual_specs[index].data());
            return false;
        }
    }
    return true;
}

bool GroupPolicy::setLocationView(const kv_cache_manager::Location& location,
                                  const SpecNames&                  expected_specs,
                                  const SpecNames&                  selected_specs,
                                  const char*                       kind,
                                  LocationView&                     location_view) const {
    if (!validateLocationSpecs(location, expected_specs, kind)) {
        return false;
    }
    location_view.reserve(selected_specs.size());
    for (const auto& unit : location) {
        if (std::binary_search(selected_specs.begin(), selected_specs.end(), unit.spec_name)) {
            location_view.emplace_back(unit);
        }
    }
    RTP_LLM_CHECK_WITH_INFO(location_view.size() == selected_specs.size(),
                            "validated KVCM %s location selected %zu specs, expected %zu",
                            kind,
                            location_view.size(),
                            selected_specs.size());
    return true;
}

std::string GroupPolicy::debugString() const {
    size_t            gs = groups_.size();
    std::stringstream debug_ss;
    debug_ss << "groups (" << typeid(*this).name() << "):\n";
    for (const auto& entry : groups_) {
        debug_ss << '\t';
        const auto& group = entry.second;
        debug_ss << entry.first << ":[" << group.is_full << "|" << getBitHashStr(group.group_name_bithash, gs) << "|"
                 << group.group_name << "];\n";
    }

    debug_ss << "location_spec_group_map : \n\t";
    for (const auto& entry : location_spec_group_map_) {
        debug_ss << '[' << getBitHashStr(entry.first, gs) << ':' << entry.second << "]";
    }
    debug_ss << "\nspec_name_to_info :\n";
    for (const auto& entry : spec_name_to_info_) {
        const auto& spec_info = entry.second;
        debug_ss << '\t' << entry.first << ":[" << spec_info.tag << "|" << spec_info.group_id << "|"
                 << spec_info.tp_rank << "|members=";
        for (const auto group_id : spec_info.group_ids) {
            debug_ss << group_id << ',';
        }
        debug_ss << "]\n";
    }
    return debug_ss.str();
}

bool DefaultLayerGroupPolicy::init() {
    const size_t declared_group_count = static_cast<size_t>(cache_config_->allGroupNums());
    RTP_LLM_CHECK_WITH_INFO(group_block_size_bytes_.size() <= declared_group_count,
                            "remote cache group byte-size table has %zu entries but topology has %zu groups",
                            group_block_size_bytes_.size(),
                            declared_group_count);
    std::vector<std::string> intersection;
    std::set_intersection(full_group_tags_.begin(),
                          full_group_tags_.end(),
                          other_group_tags_.begin(),
                          other_group_tags_.end(),
                          std::back_inserter(intersection));

    if (!intersection.empty()) {
        std::stringstream ss;
        for (const auto& tag : intersection) {
            ss << tag << "|";
        }
        RTP_LLM_LOG_ERROR("exist intersection between full and other [%s]", ss.str().c_str());
        return false;
    }
    // Protocol IDs follow topology tag order. Mask bits below follow layer encounter order.
    const auto                               protocol_tags = protocolGroupTags();
    std::unordered_map<std::string, int32_t> protocol_group_ids;
    protocol_group_ids.reserve(protocol_tags.size());
    int32_t protocol_group_id = 0;
    for (const auto& tag : protocol_tags) {
        protocol_group_ids.emplace(tag, protocol_group_id++);
    }
    if (full_group_tags_.size() + other_group_tags_.size() != protocol_group_ids.size()) {
        RTP_LLM_LOG_ERROR("remote cache group classification count mismatch: classified=%zu topology=%zu",
                          full_group_tags_.size() + other_group_tags_.size(),
                          protocol_group_ids.size());
        return false;
    }
    for (const auto& tag : full_group_tags_) {
        if (protocol_group_ids.count(tag) == 0) {
            RTP_LLM_LOG_ERROR("remote cache full group has unknown tag [%s]", tag.c_str());
            return false;
        }
    }
    for (const auto& tag : other_group_tags_) {
        if (protocol_group_ids.count(tag) == 0) {
            RTP_LLM_LOG_ERROR("remote cache other group has unknown tag [%s]", tag.c_str());
            return false;
        }
    }

    GroupIdMap                               pending_groups;
    std::unordered_map<std::string, int32_t> pending_tag_to_group_id;
    std::map<int32_t, std::vector<int>>      pending_group_layer_ordinals;
    uint64_t                                 group_name_bithash = 1;
    for (const auto& [layer_ordinal, cache_tag] : layerEncounterOrder()) {
        const auto group_id_it = protocol_group_ids.find(cache_tag);
        if (group_id_it == protocol_group_ids.end()) {
            RTP_LLM_LOG_ERROR("not find valid group tag, [%s]", cache_tag.c_str());
            return false;
        }
        const int32_t group_idx     = group_id_it->second;
        bool          is_full_group = false;
        if (full_group_tags_.find(cache_tag) != full_group_tags_.end()) {
            is_full_group = true;
        }
        if (!is_full_group) {
            if (other_group_tags_.find(cache_tag) == other_group_tags_.end()) {
                RTP_LLM_LOG_ERROR("not find valid group tag, [%s]", cache_tag.c_str());
                return false;
            }
        }
        if (pending_groups.count(group_idx) == 0) {
            if (pending_groups.size() >= 64) {
                RTP_LLM_LOG_ERROR("not support bigger than 64 groups");
                return false;
            }
            RTP_LLM_CHECK_WITH_INFO(group_idx >= 0, "invalid remote cache group id=%d", group_idx);
            pending_tag_to_group_id.emplace(cache_tag, group_idx);
            const std::string prefix      = is_full_group ? "F" : GetOtherGroupPrefixName();
            std::string       group_name  = prefix + cache_tag;
            const auto        exact_bytes = group_block_size_bytes_.find(cache_tag);
            const size_t      block_size_bytes =
                exact_bytes == group_block_size_bytes_.end() ? blockSizeBytesForTag(cache_tag) : exact_bytes->second;
            pending_groups[group_idx] =
                Group{is_full_group, group_name_bithash, group_name, cache_tag, block_size_bytes};
            pending_group_layer_ordinals[group_idx] = {};
            if (pending_groups.size() < 64) {
                group_name_bithash <<= 1;
            }
        }
        pending_group_layer_ordinals.at(group_idx).push_back(layer_ordinal);
    }
    if (pending_tag_to_group_id.size() != protocol_group_ids.size()) {
        for (const auto& tag : protocol_tags) {
            if (pending_tag_to_group_id.count(tag) == 0) {
                RTP_LLM_LOG_ERROR("remote cache topology tag [%s] has no layer membership", tag.c_str());
            }
        }
        return false;
    }

    groups_               = std::move(pending_groups);
    tag_to_group_id_      = std::move(pending_tag_to_group_id);
    group_layer_ordinals_ = std::move(pending_group_layer_ordinals);
    // The exact CacheConfig sizes are initialization input only. Group already
    // owns the protocol field that KVCM needs; do not retain a second cache.
    group_block_size_bytes_.clear();
    return true;
}

bool DefaultLayerGroupPolicy::filterNeedLoadLocations(const kv_cache_manager::Locations& locations,
                                                      LocationsView&                     locations_view,
                                                      kv_cache_manager::BlockMaskOffset  block_mask,
                                                      bool /*full_only*/) const {
    LocationsView filtered_locations(locations.size());
    for (size_t i = block_mask; i < locations.size(); i++) {
        if (!setLocationView(locations[i], all_spec_names_, all_spec_names_, "full", filtered_locations[i])) {
            return false;
        }
    }
    locations_view = std::move(filtered_locations);
    return true;
}

bool DefaultLayerGroupPolicy::getNeedWriteGroups(const StorageRequest&     request,
                                                 size_t                    valid_keys_size,
                                                 std::vector<std::string>& location_spec_group_names) const {
    RTP_LLM_CHECK(request.keys != nullptr);
    RTP_LLM_CHECK_WITH_INFO(valid_keys_size <= request.keys->size() && request.handles.size() == request.keys->size(),
                            "invalid storage write shape: valid=%zu keys=%zu handles=%zu",
                            valid_keys_size,
                            request.keys->size(),
                            request.handles.size());
    location_spec_group_names.reserve(valid_keys_size);
    for (size_t key_idx = 0; key_idx < valid_keys_size; ++key_idx) {
        uint64_t groups_name_bithash = 0;
        for (const auto& handle : request.handles[key_idx]) {
            if (isNullBlockIdx(handle.block)) {
                continue;
            }
            const auto group_id = tag_to_group_id_.find(handle.tag);
            if (group_id == tag_to_group_id_.end()) {
                RTP_LLM_LOG_WARNING("remote write references unknown tag [%s]", handle.tag.c_str());
                return false;
            }
            groups_name_bithash |= groups_.at(group_id->second).group_name_bithash;
        }
        const auto group_name = location_spec_group_map_.find(groups_name_bithash);
        if (group_name == location_spec_group_map_.end()) {
            RTP_LLM_LOG_WARNING(
                "remote write has unsupported group mask [%lu] at key [%zu]", groups_name_bithash, key_idx);
            return false;
        }
        location_spec_group_names.push_back(group_name->second);
    }
    return true;
}

#define CHECK_BLOCK_INFO_VALID(block_info, format, args...)                                                            \
    do {                                                                                                               \
        if (block_info.addr == nullptr || block_info.size_bytes == 0) {                                                \
            RTP_LLM_LOG_WARNING(format, ##args);                                                                       \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)

bool DefaultLayerGroupPolicy::genBlockBuffers(const std::vector<std::string>& group_tags,
                                              const std::vector<int32_t>&     block_ids,
                                              kv_cache_manager::BlockBuffers& block_buffers) const {
    static auto push_iov = [](std::vector<kv_cache_manager::Iov>& iovs, const BlockInfo& block_info) {
        const auto memory_type =
            block_info.is_cuda ? kv_cache_manager::MemoryType::GPU : kv_cache_manager::MemoryType::CPU;
        iovs.push_back({memory_type, block_info.addr, block_info.size_bytes, false});
    };
    RTP_LLM_CHECK_WITH_INFO(group_tags.size() == block_ids.size(),
                            "remote cache group/block count mismatch: groups=%zu blocks=%zu",
                            group_tags.size(),
                            block_ids.size());
    for (size_t i = 0; i < group_tags.size(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(
            tag_to_group_id_.count(group_tags[i]) != 0, "remote cache policy missing tag=%s", group_tags[i].c_str());
        RTP_LLM_CHECK_WITH_INFO(
            !isNullBlockIdx(block_ids[i]), "remote cache request has null block for tag=%s", group_tags[i].c_str());
    }
    kv_cache_manager::BlockBuffers pending_buffers;
    pending_buffers.reserve(block_ids.size());
    for (size_t i = 0; i < block_ids.size(); ++i) {
        const auto group_id_it = tag_to_group_id_.find(group_tags[i]);
        RTP_LLM_CHECK_WITH_INFO(
            group_id_it != tag_to_group_id_.end(), "remote cache policy missing tag=%s", group_tags[i].c_str());
        const auto group_id = group_id_it->second;
        pending_buffers.push_back({});
        const auto& layer_ordinals     = group_layer_ordinals_.at(group_id);
        const auto& tag                = groups_.at(group_id).tag;
        auto&       iovs               = pending_buffers.back().iovs;
        size_t      actual_block_bytes = 0;
        iovs.reserve(layer_ordinals.size() * 2);
        for (size_t j = 0; j < layer_ordinals.size(); ++j) {
            // if support scale, block_infos: {kv_info, scale_info}
            const auto block_infos = buffer_resolver_(layer_ordinals[j], tag, block_ids[i]);
            if (block_infos.empty()) {
                RTP_LLM_LOG_WARNING(
                    "convertIndexToBuffer returned empty for layer_ordinal [%d] group_id [%d] block_id[%d]",
                    layer_ordinals[j],
                    group_id,
                    block_ids[i]);
            }
            for (size_t idx = 0; idx < block_infos.size(); ++idx) {
                CHECK_BLOCK_INFO_VALID(
                    block_infos[idx],
                    "convertIndexToBuffer failed layer_ordinal [%d] group_id [%d] block_id[%d], block_info.addr or block_info.size_bytes is invalid",
                    layer_ordinals[j],
                    group_id,
                    block_ids[i]);
                actual_block_bytes += block_infos[idx].size_bytes;
                push_iov(iovs, block_infos[idx]);
            }
        }
        const size_t expected_block_bytes = groups_.at(group_id).block_size_bytes;
        if (actual_block_bytes != expected_block_bytes) {
            RTP_LLM_LOG_WARNING(
                "remote cache block size mismatch tag [%s] group_id [%d] block_id [%d], expected [%zu] actual [%zu]",
                tag.c_str(),
                group_id,
                block_ids[i],
                expected_block_bytes,
                actual_block_bytes);
            return false;
        }
    }
    block_buffers.reserve(block_buffers.size() + pending_buffers.size());
    for (auto& pending_buffer : pending_buffers) {
        block_buffers.push_back(std::move(pending_buffer));
    }
    return true;
}

std::string DefaultLayerGroupPolicy::debugString() const {
    std::stringstream debug_ss;
    debug_ss << GroupPolicy::debugString();
    debug_ss << "group_to_layer_ordinals:\n";
    for (const auto& entry : group_layer_ordinals_) {
        debug_ss << '\t' << entry.first << " : ";
        for (int layer_ordinal : entry.second) {
            debug_ss << layer_ordinal << '|';
        }
        debug_ss << '\n';
    }
    return debug_ss.str();
}

bool FullLayerGroupPolicy::init() {
    if (full_group_tags_.empty()) {
        RTP_LLM_LOG_ERROR("FullLayerGroupPolicy requires at least one full group");
        return false;
    }
    if (!other_group_tags_.empty()) {
        RTP_LLM_LOG_ERROR("FullLayerGroupPolicy not support other groups");
        return false;
    }
    return DefaultLayerGroupPolicy::init();
}

bool FullLayerGroupPolicy::getNeedWriteGroups(const StorageRequest&     request,
                                              size_t                    valid_keys_size,
                                              std::vector<std::string>& location_spec_group_names) const {
    if (groups_.size() == 1) {
        return true;
    }
    return DefaultLayerGroupPolicy::getNeedWriteGroups(request, valid_keys_size, location_spec_group_names);
}

std::vector<uint64_t> FullLayerGroupPolicy::reachableAggregateMasks() const {
    RTP_LLM_CHECK_WITH_INFO(!groups_.empty(), "FullLayerGroupPolicy must be initialized before reading masks");
    uint64_t all_full_mask = 0;
    for (const auto& [group_id, group] : groups_) {
        (void)group_id;
        all_full_mask |= group.group_name_bithash;
    }
    return {all_full_mask};
}

bool FullOtherGroupPolicy::init() {
    if (full_group_tags_.empty()) {
        RTP_LLM_LOG_ERROR("FullOtherLayerGroupPolicy: not support empty full groups");
        return false;
    }
    if (other_group_tags_.empty()) {
        RTP_LLM_LOG_ERROR("FullOtherLayerGroupPolicy: not support empty other groups");
        return false;
    }
    if (!DefaultLayerGroupPolicy::init()) {
        return false;
    }
    for (const auto& full_tag : full_group_tags_) {
        const auto group_it = tag_to_group_id_.find(full_tag);
        if (group_it == tag_to_group_id_.end()) {
            RTP_LLM_LOG_ERROR("not find full group tag [%s]", full_tag.c_str());
            return false;
        }
        valid_full_bithash_ |= groups_.at(group_it->second).group_name_bithash;
        valid_full_other_bithash_ |= groups_.at(group_it->second).group_name_bithash;
    }
    for (const auto& other_tag : other_group_tags_) {
        const auto group_it = tag_to_group_id_.find(other_tag);
        if (group_it == tag_to_group_id_.end()) {
            RTP_LLM_LOG_ERROR("not find other group tag [%s]", other_tag.c_str());
            return false;
        }
        valid_full_other_bithash_ |= groups_.at(group_it->second).group_name_bithash;
    }
    if (groups_.size() < 2) {
        RTP_LLM_LOG_ERROR("FullOtherLayerGroupPolicy: invalid group size [%lu]", groups_.size());
        return false;
    }
    return true;
}

bool FullOtherGroupPolicy::getNeedWriteGroups(const StorageRequest&     request,
                                              size_t                    valid_keys_size,
                                              std::vector<std::string>& location_spec_group_names) const {
    if (std::any_of(other_group_tags_.begin(), other_group_tags_.end(), [&](const auto& tag) {
            return cache_config_->group(tag).policy.group_type == CacheGroupType::SWA;
        })) {
        // A sliding window needs each available tail block, rather than one
        // LINEAR checkpoint. Preserve the actual per-key group mask.
        return DefaultLayerGroupPolicy::getNeedWriteGroups(request, valid_keys_size, location_spec_group_names);
    }
    RTP_LLM_CHECK(request.keys != nullptr);
    RTP_LLM_CHECK_WITH_INFO(valid_keys_size <= request.keys->size() && request.handles.size() == request.keys->size(),
                            "invalid hybrid storage write shape: valid=%zu keys=%zu handles=%zu",
                            valid_keys_size,
                            request.keys->size(),
                            request.handles.size());
    location_spec_group_names.resize(valid_keys_size);
    for (size_t key_idx = valid_keys_size; key_idx-- > 0;) {
        uint64_t groups_name_bithash = 0;
        for (const auto& handle : request.handles[key_idx]) {
            if (isNullBlockIdx(handle.block)) {
                continue;
            }
            const auto group_id = tag_to_group_id_.find(handle.tag);
            if (group_id == tag_to_group_id_.end()) {
                RTP_LLM_LOG_WARNING("hybrid remote write references unknown tag [%s]", handle.tag.c_str());
                return false;
            }
            groups_name_bithash |= groups_.at(group_id->second).group_name_bithash;
        }
        if (groups_name_bithash != valid_full_bithash_ && groups_name_bithash != valid_full_other_bithash_) {
            RTP_LLM_LOG_WARNING("invalid hybrid remote group mask [%lu]", groups_name_bithash);
            return false;
        }
        location_spec_group_names[key_idx] = location_spec_group_map_.at(groups_name_bithash);
    }
    return true;
}

void FullOtherGroupPolicy::rebuildDerivedSpecInfo() {
    full_spec_names_.clear();
    full_other_spec_names_.clear();
    for (const auto& [spec_name, spec_info] : spec_name_to_info_) {
        const auto group_it = groups_.find(spec_info.group_id);
        RTP_LLM_CHECK_WITH_INFO(group_it != groups_.end(),
                                "KVCM spec [%s] references unknown group [%d]",
                                spec_name.c_str(),
                                spec_info.group_id);
        if (group_it->second.is_full) {
            full_spec_names_.push_back(spec_name);
        }
        full_other_spec_names_.push_back(spec_name);
    }
}

std::vector<uint64_t> FullOtherGroupPolicy::reachableAggregateMasks() const {
    RTP_LLM_CHECK_WITH_INFO(valid_full_bithash_ != 0 && valid_full_other_bithash_ != 0,
                            "FullOtherGroupPolicy must be initialized before reading masks");
    const bool has_swa = std::any_of(other_group_tags_.begin(), other_group_tags_.end(), [&](const auto& tag) {
        return cache_config_->group(tag).policy.group_type == CacheGroupType::SWA;
    });
    if (!has_swa) {
        return {valid_full_bithash_, valid_full_other_bithash_};
    }
    std::set<size_t> distances{1};
    for (const auto& tag : other_group_tags_) {
        const auto count = cache_config_->group(tag).reuseBlockCount(std::numeric_limits<size_t>::max());
        if (count < std::numeric_limits<size_t>::max()) {
            distances.insert(count + 1);
        }
    }
    std::set<uint64_t> masks;
    uint64_t full_linear_mask = valid_full_bithash_;
    for (const auto& [id, group] : groups_) {
        (void)id;
        if (cache_config_->group(group.tag).policy.group_type == CacheGroupType::LINEAR) {
            full_linear_mask |= group.group_name_bithash;
        }
    }
    // A complete LINEAR state can precede SWA materialization. Register that
    // partial write shape; readers still require the complete SWA window.
    masks.insert(full_linear_mask);
    for (const auto distance : distances) {
        uint64_t mask = valid_full_bithash_;
        for (const auto& [id, group] : groups_) {
            (void)id;
            if (!group.is_full
                && cache_config_->group(group.tag).reuseBlockCount(std::numeric_limits<size_t>::max()) >= distance) {
                mask |= group.group_name_bithash;
            }
        }
        masks.insert(mask);
    }
    return {masks.begin(), masks.end()};
}

std::string FullOtherGroupPolicy::debugString() const {
    size_t            gs = groups_.size();
    std::stringstream debug_ss;
    debug_ss << DefaultLayerGroupPolicy::debugString();
    debug_ss << "valid_full_bithash : " << getBitHashStr(valid_full_bithash_, gs) << '\n';
    debug_ss << "valid_full_other_bithash : " << getBitHashStr(valid_full_other_bithash_, gs) << '\n';
    debug_ss << "full_spec_names : ";
    for (const auto& spec_name : full_spec_names_) {
        debug_ss << '[' << spec_name << ']';
    }
    debug_ss << '\n';
    debug_ss << "full_other_spec_names : ";
    for (const auto& spec_name : full_other_spec_names_) {
        debug_ss << '[' << spec_name << ']';
    }
    debug_ss << '\n';
    return debug_ss.str();
}

bool FullLinearLayerGroupPolicy::filterNeedLoadLocations(const kv_cache_manager::Locations& locations,
                                                         LocationsView&                     locations_view,
                                                         kv_cache_manager::BlockMaskOffset  block_mask,
                                                         bool                               full_only) const {
    if (full_only) {
        // PD decode gets its recurrent state from the prefill peer. Its remote
        // FULL prefix can extend past the last published LINEAR checkpoint, and
        // reading a mixed location must not require a LINEAR destination block.
        LocationsView filtered_locations(locations.size());
        for (size_t i = block_mask; i < locations.size(); ++i) {
            const auto& expected =
                locations[i].size() == full_spec_names_.size() ? full_spec_names_ : full_other_spec_names_;
            if (!setLocationView(locations[i], expected, full_spec_names_, "full-only", filtered_locations[i])) {
                return false;
            }
        }
        locations_view = std::move(filtered_locations);
        return true;
    }
    LocationsView filtered_locations;
    bool          exist_linear_location = false;
    for (size_t i = locations.size(); i-- > block_mask;) {
        const auto& location = locations[i];
        if (location.size() == full_spec_names_.size()) {
            if (exist_linear_location) {
                if (!setLocationView(location, full_spec_names_, full_spec_names_, "full", filtered_locations[i])) {
                    return false;
                }
            } else {
                if (!validateLocationSpecs(location, full_spec_names_, "full")) {
                    return false;
                }
            }
        } else if (location.size() == full_other_spec_names_.size()) {
            if (!exist_linear_location) {
                filtered_locations.resize(i + 1);
                if (!setLocationView(location,
                                     full_other_spec_names_,
                                     full_other_spec_names_,
                                     "full+linear",
                                     filtered_locations[i])) {
                    return false;
                }
                exist_linear_location = true;
            } else {
                if (!setLocationView(
                        location, full_other_spec_names_, full_spec_names_, "full+linear", filtered_locations[i])) {
                    return false;
                }
            }
        } else {
            RTP_LLM_LOG_WARNING("invalid spec size, full [%lu], linear [%lu], real [%lu]",
                                full_spec_names_.size(),
                                full_other_spec_names_.size(),
                                location.size());
            return false;
        }
    }
    locations_view = std::move(filtered_locations);
    return true;
}

}  // namespace kvcm
}  // namespace rtp_llm
