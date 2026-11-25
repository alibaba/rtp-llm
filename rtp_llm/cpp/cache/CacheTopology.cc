#include "rtp_llm/cpp/cache/CacheTopology.h"

#include <algorithm>
#include <limits>
#include <unordered_set>

#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

size_t GroupBase::seqSizePerBlock() const {
    RTP_LLM_CHECK_WITH_INFO(spec != nullptr, "CacheTopology tag=%s has null spec", tag.c_str());
    return spec->seq_size_per_block;
}

size_t GroupBase::kernelSeqSizePerBlock() const {
    RTP_LLM_CHECK_WITH_INFO(spec != nullptr, "CacheTopology tag=%s has null spec", tag.c_str());
    return spec->kernel_seq_size_per_block;
}

size_t GroupBase::kernelBlocksPerKvBlock() const {
    const auto physical = seqSizePerBlock();
    const auto kernel   = kernelSeqSizePerBlock();
    RTP_LLM_CHECK_WITH_INFO(kernel > 0 && physical % kernel == 0,
                            "CacheTopology tag=%s seq_size_per_block=%zu is not divisible by kernel size=%zu",
                            tag.c_str(),
                            physical,
                            kernel);
    return std::max<size_t>(1, physical / kernel);
}

size_t GroupBase::kvBlockStrideBytes() const {
    RTP_LLM_CHECK_WITH_INFO(spec != nullptr, "CacheTopology tag=%s has null spec", tag.c_str());
    return spec->block_size_bytes();
}

size_t GroupBase::kvScaleStrideBytes() const {
    RTP_LLM_CHECK_WITH_INFO(spec != nullptr, "CacheTopology tag=%s has null spec", tag.c_str());
    return spec->scale_block_size_bytes();
}

size_t GroupBase::cacheKeyTokenStride() const {
    RTP_LLM_CHECK_WITH_INFO(spec != nullptr, "CacheTopology tag=%s has null spec", tag.c_str());
    return spec->cacheKeyTokenStride();
}

size_t GroupBase::reuseBlockCount(size_t matched_block_count) const {
    switch (policy.group_type) {
        case CacheGroupType::FULL:
            return matched_block_count;
        case CacheGroupType::LINEAR:
            return matched_block_count == 0 ? 0 : 1;
        case CacheGroupType::SWA:
            if (policy.sliding_window_size == 0) {
                return matched_block_count;
            }
            const size_t window = static_cast<size_t>(policy.sliding_window_size);
            return std::min(matched_block_count,
                            window / cacheKeyTokenStride() + (window % cacheKeyTokenStride() != 0));
    }
    return 0;
}

uint32_t GroupBase::localKvHeadNum() const {
    RTP_LLM_CHECK_WITH_INFO(spec != nullptr && spec->local_kv_head_num > 0,
                            "CacheTopology tag=%s has invalid local head count",
                            tag.c_str());
    return spec->local_kv_head_num;
}

size_t
GroupBase::chunkCacheBlockCount(int prompt_tokens, int chunk_tokens, bool reuse_cache, int reserve_tokens) const {
    if (prompt_tokens <= 0 || chunk_tokens <= 0 || policy.group_type == CacheGroupType::FULL
        || policy.shared_chunk_state || (reuse_cache && policy.enable_prefix_reuse)) {
        return 0;
    }
    const size_t block_tokens = seqSizePerBlock();
    RTP_LLM_CHECK(block_tokens > 0 && kernelBlocksPerKvBlock() == 1);
    const auto pages   = [block_tokens](size_t tokens) { return (tokens + block_tokens - 1) / block_tokens; };
    size_t     history = 1;
    if (policy.group_type == CacheGroupType::SWA) {
        history = policy.sliding_window_size > 0 ? pages(static_cast<size_t>(policy.sliding_window_size - 1)) :
                                                   std::max<size_t>(1, policy.active_tail_blocks);
    }
    const size_t write_tokens = static_cast<size_t>(chunk_tokens) + static_cast<size_t>(std::max(reserve_tokens, 0));
    const size_t banks        = std::max(pages(write_tokens) + history, static_cast<size_t>(policy.active_tail_blocks));
    return std::min(pages(static_cast<size_t>(prompt_tokens)), banks);
}

namespace {
bool layerHasGroup(const LayerBase& layer, std::string_view tag) {
    return std::find(layer.group_tags.begin(), layer.group_tags.end(), tag) != layer.group_tags.end();
}
}  // namespace

size_t CacheTopology::blockSizeBytesForGroup(const GroupBase& cache_group, LayerRange range) const {
    const auto kv_block_stride_bytes = cache_group.kvBlockStrideBytes();
    const auto kv_scale_stride_bytes = cache_group.kvScaleStrideBytes();
    const auto layer_count           = static_cast<size_t>(std::count_if(
        layers_.begin() + range.begin, layers_.begin() + range.end(), [&cache_group](const LayerBase& layer) {
            return layerHasGroup(layer, cache_group.tag);
        }));
    if (layer_count == 0) {
        return 0;
    }
    RTP_LLM_CHECK_WITH_INFO(kv_scale_stride_bytes <= std::numeric_limits<size_t>::max() - kv_block_stride_bytes,
                            "CacheTopology tag=%s stride overflow",
                            cache_group.tag.c_str());
    const auto stride = kv_block_stride_bytes + kv_scale_stride_bytes;
    RTP_LLM_CHECK_WITH_INFO(stride <= std::numeric_limits<size_t>::max() / layer_count,
                            "CacheTopology tag=%s block size overflow",
                            cache_group.tag.c_str());
    return layer_count * stride;
}

std::shared_ptr<CacheTopology> CacheTopology::create(std::vector<GroupBase> groups,
                                                     std::vector<LayerBase> layers,
                                                     DataType               dtype,
                                                     bool                   use_mla,
                                                     bool                   is_sparse,
                                                     bool                   enable_linear_cache_reclaim,
                                                     bool                   use_opaque_kv_cache_store) {
    return std::shared_ptr<CacheTopology>(new CacheTopology(std::move(groups),
                                                            std::move(layers),
                                                            dtype,
                                                            use_mla,
                                                            is_sparse,
                                                            enable_linear_cache_reclaim,
                                                            use_opaque_kv_cache_store));
}

CacheTopology::CacheTopology(std::vector<GroupBase> groups,
                             std::vector<LayerBase> layers,
                             DataType               dtype,
                             bool                   use_mla,
                             bool                   is_sparse,
                             bool                   enable_linear_cache_reclaim,
                             bool                   use_opaque_kv_cache_store):
    dtype(dtype),
    use_mla(use_mla),
    is_sparse(is_sparse),
    enable_linear_cache_reclaim(enable_linear_cache_reclaim),
    use_opaque_kv_cache_store(use_opaque_kv_cache_store),
    groups_(std::move(groups)), layers_(std::move(layers)) {
    RTP_LLM_CHECK(layers_.size() <= static_cast<size_t>(std::numeric_limits<int>::max()));
    std::sort(groups_.begin(), groups_.end(), [](const auto& left, const auto& right) { return left.tag < right.tag; });
    validateAndBuildIndex();
}

void CacheTopology::validateAndBuildIndex() {
    RTP_LLM_CHECK_WITH_INFO(!groups_.empty(), "CacheTopology requires at least one cache group");

    tag_to_group_id_.reserve(groups_.size());
    group_tags_.reserve(groups_.size());
    for (size_t group_id = 0; group_id < groups_.size(); ++group_id) {
        const auto& group = groups_[group_id];
        RTP_LLM_CHECK_WITH_INFO(!group.tag.empty(), "CacheTopology group_id=%zu has empty tag", group_id);
        RTP_LLM_CHECK_WITH_INFO(group.spec != nullptr, "CacheTopology tag=%s has null spec", group.tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group.spec->tag == group.tag,
                                "CacheTopology tag=%s does not match spec tag=%s",
                                group.tag.c_str(),
                                group.spec->tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(tag_to_group_id_.emplace(group.tag, group_id).second,
                                "CacheTopology has duplicate tag=%s",
                                group.tag.c_str());
        group_tags_.push_back(group.tag);
        RTP_LLM_CHECK_WITH_INFO(
            group.seqSizePerBlock() > 0, "CacheTopology tag=%s has zero seq_size_per_block", group.tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group.kernelSeqSizePerBlock() > 0,
                                "CacheTopology tag=%s has zero kernel_seq_size_per_block",
                                group.tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group.seqSizePerBlock() % group.kernelSeqSizePerBlock() == 0,
                                "CacheTopology tag=%s seq_size_per_block=%zu is not divisible by kernel size=%zu",
                                group.tag.c_str(),
                                group.seqSizePerBlock(),
                                group.kernelSeqSizePerBlock());
        RTP_LLM_CHECK_WITH_INFO(
            group.cacheKeyTokenStride() > 0, "CacheTopology tag=%s has zero cache-key token stride", group.tag.c_str());
    }

    for (size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
        const auto& layer = layers_[layer_index];
        RTP_LLM_CHECK_WITH_INFO(layer.layer_id == static_cast<int>(layer_index),
                                "CacheTopology layer index=%zu has layer_id=%d",
                                layer_index,
                                layer.layer_id);
        RTP_LLM_CHECK_WITH_INFO(!layer.group_tags.empty(), "CacheTopology layer=%zu has no cache group", layer_index);
        std::unordered_set<std::string> seen_tags;
        for (const auto& tag : layer.group_tags) {
            RTP_LLM_CHECK_WITH_INFO(tag_to_group_id_.count(tag) != 0,
                                    "CacheTopology layer=%zu references unknown tag=%s",
                                    layer_index,
                                    tag.c_str());
            RTP_LLM_CHECK_WITH_INFO(seen_tags.emplace(tag).second,
                                    "CacheTopology layer=%zu has duplicate tag=%s",
                                    layer_index,
                                    tag.c_str());
        }
    }
}

size_t CacheTopology::groupIdForTag(std::string_view tag) const {
    const std::string value(tag);
    const auto        it = tag_to_group_id_.find(value);
    RTP_LLM_CHECK_WITH_INFO(it != tag_to_group_id_.end(), "CacheTopology missing tag=%s", value.c_str());
    return it->second;
}

const GroupBase& CacheTopology::group(std::string_view tag) const {
    return groupById(groupIdForTag(tag));
}

const GroupBase& CacheTopology::groupById(size_t group_id) const {
    RTP_LLM_CHECK_WITH_INFO(
        group_id < groups_.size(), "CacheTopology invalid group_id=%zu size=%zu", group_id, groups_.size());
    return groups_[group_id];
}

const LayerBase& CacheTopology::layer(int layer_id) const {
    RTP_LLM_CHECK_WITH_INFO(layer_id >= 0 && static_cast<size_t>(layer_id) < layers_.size(),
                            "CacheTopology invalid layer_id=%d size=%zu",
                            layer_id,
                            layers_.size());
    return layers_[static_cast<size_t>(layer_id)];
}

const GroupBase& CacheTopology::groupForLayer(int layer_id, std::string_view tag) const {
    const auto&       layer_config = layer(layer_id);
    const std::string value(tag);
    const auto        it = std::find(layer_config.group_tags.begin(), layer_config.group_tags.end(), value);
    RTP_LLM_CHECK_WITH_INFO(
        it != layer_config.group_tags.end(), "CacheTopology layer=%d does not own tag=%s", layer_id, value.c_str());
    return group(tag);
}

bool CacheTopology::hasSingleGlobalGroup() const {
    return groups_.size() == 1;
}

bool CacheTopology::hasOpaqueGroups() const {
    return std::any_of(groups_.begin(), groups_.end(), [](const GroupBase& group) {
        return group.spec->type == KVCacheSpecType::OpaqueKV || group.spec->type == KVCacheSpecType::OpaqueState;
    });
}

std::vector<int> CacheTopology::layerIdsForGroup(std::string_view tag, LayerRange range) const {
    std::vector<int> ids;
    for (uint32_t i = range.begin; i < range.end(); ++i) {
        const auto& layer = layers_[i];
        if (layerHasGroup(layer, tag)) {
            ids.push_back(layer.layer_id);
        }
    }
    return ids;
}

std::vector<int> CacheTopology::layerIdsForGroup(std::string_view tag) const {
    return layerIdsForGroup(group(tag).tag, {0, static_cast<uint32_t>(layers_.size())});
}

}  // namespace rtp_llm
