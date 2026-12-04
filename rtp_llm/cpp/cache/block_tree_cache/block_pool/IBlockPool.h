#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

using BlockIdList = std::vector<BlockIdxType>;

enum class BlockPoolType {
    DEVICE,
    HOST,
    DISK,
};

enum class BlockTreeRefType : uint8_t {
    CACHE = 0,
    LOAD,
    EVICT,
    FROZEN,
    COUNT,
};

constexpr size_t kBlockTreeRefTypeCount = static_cast<size_t>(BlockTreeRefType::COUNT);

struct BlockPoolConfigBase {
    virtual ~BlockPoolConfigBase() = default;

    BlockPoolType pool_type{BlockPoolType::DEVICE};
    std::string   pool_name;
    size_t        physical_block_count{0};
    bool          allocate_storage{true};
    size_t        num_dp_ranks{1};
};

// IBlockPool owns allocation and Tree-internal lifetime shared by Device, Host, and Disk.
// DeviceBlockPool adds request-like outer ownership through the protected Tree edge hooks.
class IBlockPool {
public:
    struct TreeReferenceStats {
        size_t                                     total_blocks;
        size_t                                     free_blocks;
        size_t                                     cache_only_blocks;
        size_t                                     active_blocks;
        std::array<size_t, kBlockTreeRefTypeCount> ref_blocks;

        size_t blocksWithRef(BlockTreeRefType type) const {
            return ref_blocks[static_cast<size_t>(type)];
        }
    };

    virtual ~IBlockPool() = default;

    void setCapacityChangeCallback(std::function<void()> callback);

    const std::string&  poolName() const;
    BlockPoolType poolType() const { return config_->pool_type; }
    virtual std::string debugString() const;
    virtual size_t      blockSizeBytes() const = 0;

    std::optional<BlockIdxType> malloc();
    std::optional<BlockIdList>  malloc(size_t n);
    std::optional<BlockIdxType> mallocForRank(size_t dp_rank);
    std::optional<BlockIdList>  mallocForRank(size_t n, size_t dp_rank);

    size_t numDpRanks() const { return num_dp_ranks_; }
    size_t blockToRank(BlockIdxType block) const;

    void     incTreeRef(BlockIdxType block, BlockTreeRefType ref_type);
    void     incTreeRef(const BlockIdList& blocks, BlockTreeRefType ref_type);
    void     decTreeRef(BlockIdxType block, BlockTreeRefType ref_type);
    void     decTreeRef(const BlockIdList& blocks, BlockTreeRefType ref_type);
    uint32_t treeRefCount(BlockIdxType block) const;

    // True when releasing one CACHE reference would immediately free the block.
    // Checks tree and external ownership together under the pool mutex.
    bool canReclaimCacheBlock(BlockIdxType block) const;

    // Add one FROZEN reference; the caller decides when to release its hold.
    void freezeBlock(BlockIdxType block) noexcept;
    bool isFrozen(BlockIdxType block) const;

    std::function<void()> prepareFrozenReferenceRelease(BlockIdList blocks);

    // Number of distinct blocks carrying at least one tree reference of this type.
    size_t referencedBlocksNum(BlockTreeRefType ref_type) const;

    bool validBlock(BlockIdxType block) const;
    bool isAllocated(BlockIdxType block) const;

    size_t totalBlocksNum() const;
    size_t freeBlocksNum() const;
    // Blocks that can be reclaimed for a new request: physical free blocks plus
    // blocks held exclusively by BlockTreeRefType::CACHE.
    size_t availableBlocksNum() const;
    size_t usedBlocksNum() const;
    size_t activeBlocksNum() const;

    size_t totalBlocksNumForRank(size_t dp_rank) const;
    size_t freeBlocksNumForRank(size_t dp_rank) const;
    size_t availableBlocksNumForRank(size_t dp_rank) const;
    size_t usedBlocksNumForRank(size_t dp_rank) const;

protected:
    explicit IBlockPool(std::shared_ptr<const BlockPoolConfigBase> config);

    void markInitialized();
    bool initialized() const;

    virtual void onFirstTreeRefNoLock(BlockIdxType) {}
    virtual bool onLastTreeRefNoLock(BlockIdxType) {
        return true;
    }
    virtual bool hasExternalRefNoLock(BlockIdxType) const {
        return false;
    }

    template<typename Validator, typename Mutator>
    void mutateAllocatedBlocks(const BlockIdList& blocks, Validator&& validate, Mutator&& mutate) {
        std::function<void()> notify;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            checkInitializedNoLock();
            if (blocks.empty()) {
                return;
            }
            checkUniqueBlocksNoLock(blocks);
            for (const auto block : blocks) {
                checkAllocatedNoLock(block);
                validate(block);
            }
            const auto free_before      = availableFreeBlocksNoLock();
            const auto available_before = total_available_blocks_num_;
            for (const auto block : blocks) {
                mutate(block);
            }
            if (availableFreeBlocksNoLock() > free_before || total_available_blocks_num_ > available_before) {
                notify = capacity_change_callback_;
            }
        }
        if (notify) {
            notify();
        }
    }

    // Helpers for derived-pool transactions; the caller holds mutex_.
    std::optional<BlockIdList> mallocNoLock(size_t n, size_t dp_rank = 0);
    size_t                     availableFreeBlocksNoLock() const;
    size_t                     availableFreeBlocksNoLock(size_t dp_rank) const;
    TreeReferenceStats         treeReferenceStatsNoLock() const;
    void                       reserveReleasedBlocksNoLock(size_t additional, size_t dp_rank = 0) {
        auto& released = rank_pools_[dp_rank].released_blocks;
        released.reserve(released.size() + additional);
    }
    void reserveAllReleasedBlocksNoLock() {
        for (auto& rp : rank_pools_) {
            rp.released_blocks.reserve(rp.total_blocks_num);
        }
    }
    std::function<void()> capacityChangeCallbackNoLock() const {
        return capacity_change_callback_;
    }

    void     checkInitializedNoLock() const;
    void     checkAllocatedNoLock(BlockIdxType block) const;
    uint32_t treeRefCountNoLock(BlockIdxType block) const;
    uint32_t treeRefCountNoLock(BlockIdxType block, BlockTreeRefType ref_type) const;
    bool     isActiveNoLock(BlockIdxType block) const;
    bool     isAvailableNoLock(BlockIdxType block) const;
    void     updateActiveBlocksNumNoLock(BlockIdxType block, bool was_active);
    void     updateAvailableBlocksNumNoLock(BlockIdxType block, bool was_available);
    void     freeAllocatedBlockNoLock(BlockIdxType block);

    mutable std::mutex mutex_;

    template<typename ConfigT>
    const ConfigT& configAs(BlockPoolType expected_type) const {
        RTP_LLM_CHECK(config_->pool_type == expected_type);
        return static_cast<const ConfigT&>(*config_);
    }

private:
    bool          validBlockNoLock(BlockIdxType block) const;
    void          checkUniqueBlocksNoLock(const BlockIdList& blocks) const;
    static size_t treeRefTypeIndex(BlockTreeRefType ref_type);
    void          incTreeRefNoLock(BlockIdxType block, size_t ref_type_index);
    void          decTreeRefNoLock(BlockIdxType block, size_t ref_type_index);
    void          releaseFrozenReferences(const BlockIdList& blocks, const std::function<void()>& notify) noexcept;

    size_t       totalBlocksNumNoLock() const;
    size_t       activeBlocksNumNoLock() const;
    void         refillAscendingFreeBlocksNoLock(size_t dp_rank);
    BlockIdxType popFreeBlockNoLock(size_t dp_rank);
    void         pushFreeBlockNoLock(BlockIdxType block);

private:
    struct RankPool {
        std::vector<BlockIdxType> free_blocks;
        std::vector<BlockIdxType> released_blocks;
        size_t                    free_head{0};
        size_t                    total_blocks_num{0};
        size_t                    active_blocks_num{0};
        size_t                    available_blocks_num{0};
    };

    std::shared_ptr<const BlockPoolConfigBase>                config_;
    size_t                                                    num_dp_ranks_{1};
    size_t                                                    ppr_{0};
    bool                                                      initialized_{false};
    std::function<void()>                                     capacity_change_callback_;
    std::vector<uint8_t>                                      allocated_;
    std::vector<uint32_t>                                     tree_refcounts_;
    std::array<std::vector<uint32_t>, kBlockTreeRefTypeCount> tree_refcounts_by_type_;
    std::array<size_t, kBlockTreeRefTypeCount>                tree_referenced_block_counts_{};
    std::vector<RankPool>                                     rank_pools_;
    size_t                                                    total_available_blocks_num_{0};
};

}  // namespace rtp_llm
