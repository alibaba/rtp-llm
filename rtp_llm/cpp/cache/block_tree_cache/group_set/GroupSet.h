#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSetResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm {

struct TreeNode;

struct MultiNodeResource {
    size_t                                                       group_set_id{0};
    Tier                                                         tier{Tier::DEVICE};
    std::vector<std::pair<TreeNode*, std::vector<BlockIdxType>>> node_blocks;
};

class MatchValidator {
public:
    virtual ~MatchValidator()                               = default;
    virtual bool validate(const GroupSetResource& resource) = 0;
};

class GroupSet {
public:
    GroupSet(std::vector<DeviceBlockPoolPtr> device_pools,
             std::shared_ptr<HostBlockPool>  host_pool,
             DiskBlockPoolPtr                disk_pool);

    virtual ~GroupSet() = default;

    void initialize(size_t                               group_set_id,
                    std::shared_ptr<const CacheTopology> topology,
                    std::vector<std::string>             group_tags,
                    BackingLayout                        backing_layout,
                    size_t                               eviction_block_bytes,
                    size_t                               checkpoint_pages = 1);

    size_t groupSetId() const {
        return group_set_id_;
    }
    const std::vector<std::string>& groupTags() const {
        return group_tags_;
    }
    size_t deviceMemberCount() const {
        return transferMemberTags().size();
    }
    const std::string& deviceMemberGroupTag(size_t member) const {
        return checkpoint_pages_ == 1 ? group_tags_.at(member) : group_tags_.front();
    }
    // A complete CP checkpoint is stored oldest page first.
    size_t deviceMemberPageOffset(size_t member) const {
        return checkpoint_pages_ == 1 ? 0 : checkpoint_pages_ - 1 - member;
    }
    size_t checkpointPages() const {
        return checkpoint_pages_;
    }
    const std::vector<std::string>& transferMemberTags() const {
        return checkpoint_pages_ == 1 ? group_tags_ : checkpoint_transfer_tags_;
    }
    std::shared_ptr<const CacheTopology> topologyPtr() const {
        return topology_;
    }
    const GroupBase& group(std::string_view tag) const {
        return topology_->group(tag);
    }
    size_t payloadBytes() const {
        return payload_bytes_;
    }
    size_t evictionBlockBytes() const {
        return eviction_block_bytes_;
    }
    bool usesPhysicalPayloadGeometry() const {
        return uses_physical_payload_geometry_;
    }
    // Storage adds a per-backing footer after the physical payload.
    size_t storageBytes() const {
        return storage_bytes_;
    }
    bool crcEnabled() const {
        return enable_crc_;
    }
    CacheGroupType groupType() const {
        return group(groupTags().front()).policy.group_type;
    }
    virtual std::unique_ptr<MatchValidator> createMatchValidator() = 0;

    virtual size_t computeReuseBlockCount(size_t matched_block_count) const = 0;

    const std::vector<DeviceBlockPoolPtr>& devicePools() const {
        return device_pools_;
    }
    const std::shared_ptr<HostBlockPool>& hostPool() const {
        return host_pool_;
    }
    const std::shared_ptr<DiskBlockPool>& diskPool() const {
        return disk_pool_;
    }

    IBlockPool* hostOrDiskPool(Tier tier) const;

    void referenceBlocks(const MultiNodeResource& resource) const;
    void unreferenceBlocks(const MultiNodeResource& resource) const;
    void referenceBlocks(const MultiNodeResource& resource, BlockTreeRefType ref_type) const;
    void unreferenceBlocks(const MultiNodeResource& resource, BlockTreeRefType ref_type) const;

    BlockIdxType               allocateSingleBlock(Tier tier, BlockTreeRefType ref_type);
    std::optional<BlockIdList> allocateBlocks(size_t n, Tier tier, BlockTreeRefType ref_type);
    void                       unreferenceBlocks(Tier tier, const BlockIdList& blocks, BlockTreeRefType ref_type) const;

private:
    std::vector<DeviceBlockPoolPtr>      device_pools_;
    std::shared_ptr<HostBlockPool>       host_pool_;
    std::shared_ptr<DiskBlockPool>       disk_pool_;
    size_t                               group_set_id_{0};
    std::shared_ptr<const CacheTopology> topology_;
    std::vector<std::string>             group_tags_;
    size_t                               checkpoint_pages_{1};
    std::vector<std::string>             checkpoint_transfer_tags_;
    size_t                               payload_bytes_{0};
    size_t                               eviction_block_bytes_{0};
    size_t                               storage_bytes_{0};
    bool                                 enable_crc_{false};
    bool                                 uses_physical_payload_geometry_{false};
};

using GroupSetPtr = std::shared_ptr<GroupSet>;

void appendBlocks(std::vector<MultiNodeResource>& resources, size_t group_set_id, Tier tier, const BlockIdList& blocks);

void referenceBlocks(const std::vector<GroupSetPtr>& group_sets, const std::vector<MultiNodeResource>& resources);
void unreferenceBlocks(const std::vector<GroupSetPtr>& group_sets, const std::vector<MultiNodeResource>& resources);
void referenceBlocks(const std::vector<GroupSetPtr>&       group_sets,
                     const std::vector<MultiNodeResource>& resources,
                     BlockTreeRefType                      ref_type);
void unreferenceBlocks(const std::vector<GroupSetPtr>&       group_sets,
                       const std::vector<MultiNodeResource>& resources,
                       BlockTreeRefType                      ref_type);

}  // namespace rtp_llm
