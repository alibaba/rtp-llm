#pragma once

#include <cstdint>
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/KVCacheSpec.h"

namespace rtp_llm {

// Cache-group configuration owned by its module topology. The tag is
// unique across the request. spec->tag is the module-local Attention name.
struct GroupBase {
    std::string                        tag;
    std::shared_ptr<const KVCacheSpec> spec;
    CacheGroupPolicy                   policy;

    uint32_t block_num = 0;
    size_t   module_id = 0;

    size_t   seqSizePerBlock() const;
    size_t   kernelSeqSizePerBlock() const;
    size_t   kernelBlocksPerKvBlock() const;
    size_t   kvBlockStrideBytes() const;
    size_t   kvScaleStrideBytes() const;
    size_t   cacheKeyTokenStride() const;
    size_t   reuseBlockCount(size_t matched_block_count) const;
    // Zero keeps the ordinary table; otherwise reserve distinct native banks for chunk execution.
    size_t chunkCacheBlockCount(int prompt_tokens, int chunk_tokens, bool reuse_cache, int reserve_tokens = 0) const;
    uint32_t localKvHeadNum() const;
};

// Order is deterministic but carries no business meaning.
struct LayerBase {
    int                      layer_id = -1;
    std::vector<std::string> group_tags;
};

struct CacheTopology {
public:
    using GroupRefs = std::vector<std::reference_wrapper<const GroupBase>>;

    static std::shared_ptr<CacheTopology> create(std::vector<GroupBase> groups, std::vector<LayerBase> layers);

    // Groups and their numeric IDs follow lexicographic tag order.
    const std::vector<GroupBase>& groups() const {
        return groups_;
    }

    // References remain valid for the lifetime of this topology.
    const std::vector<std::string>& groupTags() const {
        return group_tags_;
    }

    const std::vector<LayerBase>& layers() const {
        return layers_;
    }

    const GroupBase& group(std::string_view tag) const;
    const GroupBase& groupForSpec(std::string_view spec_tag) const;
    const LayerBase& layer(int layer_id) const;
    GroupRefs        groupsForLayer(int layer_id) const;
    const GroupBase& groupForLayer(int layer_id, std::string_view tag) const;
    const GroupBase& soleGroupForLayer(int layer_id) const;

    bool   hasSingleGlobalGroup() const;
    bool   hasOneGroupPerLayer() const;

    size_t           blockSizeBytesForGroup(std::string_view group_tag) const;
    std::vector<int> layerIdsForGroup(std::string_view group_tag) const;

    size_t maxKernelBlocksPerKvBlock() const {
        size_t result = 1;
        for (const auto& group : groups_) {
            result = std::max(result, group.kernelBlocksPerKvBlock());
        }
        return result;
    }

private:
    friend struct CacheConfig;

    void setBlockNum(size_t group_id, uint32_t block_num) {
        groups_[group_id].block_num = block_num;
    }

    CacheTopology(std::vector<GroupBase> groups, std::vector<LayerBase> layers);
    void validateAndBuildIndex();

    std::vector<GroupBase> groups_;
    std::vector<LayerBase> layers_;
    std::vector<std::string> group_tags_;

    std::unordered_map<std::string, size_t> tag_to_group_id_;
    std::unordered_map<std::string, size_t> spec_to_group_id_;
};

}  // namespace rtp_llm
