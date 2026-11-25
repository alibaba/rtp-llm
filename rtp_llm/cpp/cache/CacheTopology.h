#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/KVCacheSpec.h"
#include "rtp_llm/cpp/config/StageLayerRange.h"

namespace rtp_llm {

inline constexpr std::size_t kMainCacheModuleId = 0;

// Tags identify groups. Only block_num may change during capacity negotiation.
struct GroupBase {
    std::string                        tag;
    std::shared_ptr<const KVCacheSpec> spec;
    CacheGroupPolicy                   policy;

    uint32_t block_num = 0;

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
    static std::shared_ptr<CacheTopology> create(std::vector<GroupBase> groups,
                                                 std::vector<LayerBase> layers,
                                                 DataType               dtype     = DataType::TYPE_INVALID,
                                                 bool                   use_mla   = false,
                                                 bool                   is_sparse = false,
                                                 bool                   enable_linear_cache_reclaim = false,
                                                 bool                   use_opaque_kv_cache_store   = false);

    const DataType dtype;
    const bool     use_mla;
    const bool     is_sparse;
    const bool     enable_linear_cache_reclaim;
    const bool     use_opaque_kv_cache_store;

    // Layer IDs always start at the module's first layer.
    size_t layerCount() const {
        return layers_.size();
    }

    // Groups are sorted by tag.
    const std::vector<GroupBase>& groups() const {
        return groups_;
    }

    const std::vector<std::string>& groupTags() const {
        return group_tags_;
    }

    const std::vector<LayerBase>& layers() const {
        return layers_;
    }

    const GroupBase& group(std::string_view tag) const;
    const LayerBase& layer(int layer_id) const;
    const GroupBase& groupForLayer(int layer_id, std::string_view tag) const;

    bool usesGroupCacheTransferPolicy() const {
        return groups_.size() > 1;
    }

    bool   hasSingleGlobalGroup() const;
    bool   hasOpaqueGroups() const;

    std::vector<int> layerIdsForGroup(std::string_view group_tag) const;

private:
    friend struct CacheConfig;

    void setBlockNum(size_t group_id, uint32_t block_num) noexcept {
        groups_[group_id].block_num = block_num;
    }

    std::atomic<bool> block_nums_frozen_{false};

    size_t           blockSizeBytesForGroup(const GroupBase& group, LayerRange range) const;
    std::vector<int> layerIdsForGroup(std::string_view tag, LayerRange range) const;

    size_t           groupIdForTag(std::string_view tag) const;
    const GroupBase& groupById(size_t group_id) const;

    CacheTopology(std::vector<GroupBase> groups,
                  std::vector<LayerBase> layers,
                  DataType               dtype,
                  bool                   use_mla,
                  bool                   is_sparse,
                  bool                   enable_linear_cache_reclaim,
                  bool                   use_opaque_kv_cache_store);
    void validateAndBuildIndex();

    std::vector<GroupBase> groups_;
    std::vector<LayerBase> layers_;
    std::vector<std::string> group_tags_;

    std::unordered_map<std::string, size_t> tag_to_group_id_;
};

}  // namespace rtp_llm
