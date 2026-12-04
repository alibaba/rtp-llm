#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/IBlockPool.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <sstream>

namespace rtp_llm {

IBlockPool::IBlockPool(std::shared_ptr<const BlockPoolConfigBase> config): config_(std::move(config)) {
    RTP_LLM_CHECK(config_ != nullptr);
    RTP_LLM_CHECK(config_->physical_block_count > 1);
    num_dp_ranks_ = std::max<size_t>(1, config_->num_dp_ranks);
    if (num_dp_ranks_ > 1) {
        ppr_ = config_->physical_block_count / num_dp_ranks_;
        RTP_LLM_CHECK_WITH_INFO(ppr_ >= 2,
                                "block pool [%s] physical_block_count [%zu] / num_dp_ranks [%zu] must be >= 2",
                                config_->pool_name.c_str(),
                                config_->physical_block_count,
                                num_dp_ranks_);
    } else {
        ppr_ = config_->physical_block_count;
    }
    allocated_.assign(config_->physical_block_count, 0);
    tree_refcounts_.assign(config_->physical_block_count, 0);
    for (std::vector<uint32_t>& typed_refcounts : tree_refcounts_by_type_) {
        typed_refcounts.assign(config_->physical_block_count, 0);
    }
    rank_pools_.resize(num_dp_ranks_);
    for (size_t r = 0; r < num_dp_ranks_; ++r) {
        auto&        rp    = rank_pools_[r];
        const size_t begin = std::max<size_t>(1, r * ppr_);
        const size_t end   = (r + 1) * ppr_;
        rp.free_blocks.reserve(end - begin);
        for (size_t block = begin; block < end; ++block) {
            rp.free_blocks.push_back(static_cast<BlockIdxType>(block));
        }
        rp.total_blocks_num     = rp.free_blocks.size();
        rp.available_blocks_num = rp.free_blocks.size();
        total_available_blocks_num_ += rp.available_blocks_num;
    }
}

void IBlockPool::setCapacityChangeCallback(std::function<void()> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    capacity_change_callback_ = std::move(callback);
}

const std::string& IBlockPool::poolName() const {
    return config_->pool_name;
}

std::string IBlockPool::debugString() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ostringstream          oss;
    const size_t free_blocks = availableFreeBlocksNoLock();
    const size_t used_blocks = totalBlocksNumNoLock() - free_blocks;
    oss << "IBlockPool{name=" << config_->pool_name << ", total=" << totalBlocksNumNoLock() << ", used=" << used_blocks
        << ", free=" << free_blocks << ", available=" << total_available_blocks_num_
        << ", cache_ref_blocks=" << tree_referenced_block_counts_[treeRefTypeIndex(BlockTreeRefType::CACHE)]
        << ", load_ref_blocks=" << tree_referenced_block_counts_[treeRefTypeIndex(BlockTreeRefType::LOAD)]
        << ", eviction_ref_blocks="
        << tree_referenced_block_counts_[treeRefTypeIndex(BlockTreeRefType::EVICT)]
        << ", frozen_ref_blocks=" << tree_referenced_block_counts_[treeRefTypeIndex(BlockTreeRefType::FROZEN)] << "}";
    return oss.str();
}

size_t IBlockPool::blockToRank(BlockIdxType block) const {
    if (num_dp_ranks_ <= 1) {
        return 0;
    }
    RTP_LLM_CHECK_WITH_INFO(
        validBlockNoLock(block), "invalid block id [%d] for pool [%s]", block, config_->pool_name.c_str());
    return static_cast<size_t>(block) / ppr_;
}

std::optional<BlockIdxType> IBlockPool::malloc() {
    return mallocForRank(0);
}

std::optional<BlockIdList> IBlockPool::malloc(size_t n) {
    return mallocForRank(n, 0);
}

std::optional<BlockIdxType> IBlockPool::mallocForRank(size_t dp_rank) {
    auto blocks = mallocForRank(1, dp_rank);
    if (!blocks.has_value()) {
        return std::nullopt;
    }
    return (*blocks)[0];
}

std::optional<BlockIdList> IBlockPool::mallocForRank(size_t n, size_t dp_rank) {
    std::lock_guard<std::mutex> lock(mutex_);
    return mallocNoLock(n, dp_rank);
}

std::optional<BlockIdList> IBlockPool::mallocNoLock(size_t n, size_t dp_rank) {
    checkInitializedNoLock();
    RTP_LLM_CHECK_WITH_INFO(dp_rank < num_dp_ranks_,
                            "invalid dp_rank [%zu] >= num_dp_ranks [%zu] for pool [%s]",
                            dp_rank,
                            num_dp_ranks_,
                            config_->pool_name.c_str());
    if (n == 0) {
        return BlockIdList{};
    }
    auto& rp = rank_pools_[dp_rank];
    if (availableFreeBlocksNoLock(dp_rank) < n) {
        return std::nullopt;
    }
    if (rp.free_blocks.size() - rp.free_head < n) {
        refillAscendingFreeBlocksNoLock(dp_rank);
    }

    BlockIdList result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        result.push_back(popFreeBlockNoLock(dp_rank));
    }

    for (const auto block : result) {
        const bool was_available = isAvailableNoLock(block);
        assert(was_available);
        allocated_[block]      = 1;
        tree_refcounts_[block] = 0;
        for (std::vector<uint32_t>& typed_refcounts : tree_refcounts_by_type_) {
            typed_refcounts[block] = 0;
        }
        updateAvailableBlocksNumNoLock(block, was_available);
    }
    return result;
}

void IBlockPool::incTreeRef(BlockIdxType block, BlockTreeRefType ref_type) {
    incTreeRef(BlockIdList{block}, ref_type);
}

void IBlockPool::incTreeRef(const BlockIdList& blocks, BlockTreeRefType ref_type) {
    RTP_LLM_CHECK(ref_type != BlockTreeRefType::FROZEN);
    const size_t ref_type_index = treeRefTypeIndex(ref_type);
    mutateAllocatedBlocks(
        blocks,
        [](BlockIdxType) {},
        [this, ref_type_index](BlockIdxType block) { incTreeRefNoLock(block, ref_type_index); });
}

void IBlockPool::incTreeRefNoLock(BlockIdxType block, size_t ref_type_index) {
    RTP_LLM_CHECK(tree_refcounts_[block] < std::numeric_limits<uint32_t>::max());
    const bool was_active    = isActiveNoLock(block);
    const bool was_available = isAvailableNoLock(block);
    if (tree_refcounts_[block] == 0) {
        onFirstTreeRefNoLock(block);
    }
    ++tree_refcounts_[block];

    uint32_t& typed_refcount = tree_refcounts_by_type_[ref_type_index][block];
    if (typed_refcount == 0) {
        ++tree_referenced_block_counts_[ref_type_index];
    }
    ++typed_refcount;
    updateActiveBlocksNumNoLock(block, was_active);
    updateAvailableBlocksNumNoLock(block, was_available);
}

void IBlockPool::freezeBlock(BlockIdxType block) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    checkAllocatedNoLock(block);
    incTreeRefNoLock(block, treeRefTypeIndex(BlockTreeRefType::FROZEN));
}

bool IBlockPool::isFrozen(BlockIdxType block) const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    RTP_LLM_CHECK(validBlockNoLock(block));
    return treeRefCountNoLock(block, BlockTreeRefType::FROZEN) != 0;
}

std::function<void()> IBlockPool::prepareFrozenReferenceRelease(BlockIdList blocks) {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    checkUniqueBlocksNoLock(blocks);
    for (const auto block : blocks) {
        checkAllocatedNoLock(block);
    }
    reserveAllReleasedBlocksNoLock();
    auto notify = capacity_change_callback_;
    return [this, blocks = std::move(blocks), notify = std::move(notify)]() noexcept {
        releaseFrozenReferences(blocks, notify);
    };
}

void IBlockPool::releaseFrozenReferences(const BlockIdList& blocks, const std::function<void()>& notify) noexcept {
    bool capacity_grew = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto                  type = treeRefTypeIndex(BlockTreeRefType::FROZEN);
        for (const auto block : blocks) {
            checkAllocatedNoLock(block);
            RTP_LLM_CHECK(tree_refcounts_by_type_[type][block] > 0);
        }
        const auto free_before      = availableFreeBlocksNoLock();
        const auto available_before = total_available_blocks_num_;
        for (const auto block : blocks) {
            decTreeRefNoLock(block, type);
        }
        capacity_grew = availableFreeBlocksNoLock() > free_before || total_available_blocks_num_ > available_before;
    }
    if (capacity_grew && notify) {
        try {
            notify();
        } catch (...) {}
    }
}

void IBlockPool::decTreeRef(BlockIdxType block, BlockTreeRefType ref_type) {
    decTreeRef(BlockIdList{block}, ref_type);
}

void IBlockPool::decTreeRef(const BlockIdList& blocks, BlockTreeRefType ref_type) {
    RTP_LLM_CHECK(ref_type != BlockTreeRefType::FROZEN);
    const size_t ref_type_index = treeRefTypeIndex(ref_type);
    mutateAllocatedBlocks(
        blocks,
        [this, ref_type_index](BlockIdxType block) {
            RTP_LLM_CHECK_WITH_INFO(tree_refcounts_by_type_[ref_type_index][block] > 0,
                                    "cannot decTreeRef block [%d] of pool [%s] with ref type [%zu] at 0",
                                    block,
                                    poolName().c_str(),
                                    ref_type_index);
        },
        [this, ref_type_index](BlockIdxType block) {
            decTreeRefNoLock(block, ref_type_index);
        });
}

void IBlockPool::decTreeRefNoLock(BlockIdxType block, size_t ref_type_index) {
            const bool was_active     = isActiveNoLock(block);
            const bool was_available  = isAvailableNoLock(block);
            uint32_t&  typed_refcount = tree_refcounts_by_type_[ref_type_index][block];
            --typed_refcount;
            if (typed_refcount == 0) {
                assert(tree_referenced_block_counts_[ref_type_index] > 0);
                --tree_referenced_block_counts_[ref_type_index];
            }

            assert(tree_refcounts_[block] > 0);
            --tree_refcounts_[block];
            if (tree_refcounts_[block] == 0 && onLastTreeRefNoLock(block)) {
                freeAllocatedBlockNoLock(block);
            }
            updateActiveBlocksNumNoLock(block, was_active);
            updateAvailableBlocksNumNoLock(block, was_available);
}

uint32_t IBlockPool::treeRefCount(BlockIdxType block) const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    checkAllocatedNoLock(block);
    return tree_refcounts_[block];
}

bool IBlockPool::canReclaimCacheBlock(BlockIdxType block) const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    checkAllocatedNoLock(block);
    return tree_refcounts_[block] == 1 && treeRefCountNoLock(block, BlockTreeRefType::CACHE) == 1
           && !hasExternalRefNoLock(block);
}

size_t IBlockPool::referencedBlocksNum(BlockTreeRefType ref_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    return tree_referenced_block_counts_[treeRefTypeIndex(ref_type)];
}

size_t IBlockPool::activeBlocksNum() const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    return activeBlocksNumNoLock();
}

bool IBlockPool::validBlock(BlockIdxType block) const {
    return validBlockNoLock(block);
}

bool IBlockPool::isAllocated(BlockIdxType block) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!validBlockNoLock(block)) {
        return false;
    }
    return allocated_[block] != 0;
}

size_t IBlockPool::totalBlocksNum() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalBlocksNumNoLock();
}

size_t IBlockPool::freeBlocksNum() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return availableFreeBlocksNoLock();
}

size_t IBlockPool::availableBlocksNum() const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    return total_available_blocks_num_;
}

size_t IBlockPool::usedBlocksNum() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalBlocksNumNoLock() - availableFreeBlocksNoLock();
}

size_t IBlockPool::totalBlocksNumForRank(size_t dp_rank) const {
    std::lock_guard<std::mutex> lock(mutex_);
    RTP_LLM_CHECK(dp_rank < num_dp_ranks_);
    return rank_pools_[dp_rank].total_blocks_num;
}

size_t IBlockPool::freeBlocksNumForRank(size_t dp_rank) const {
    std::lock_guard<std::mutex> lock(mutex_);
    RTP_LLM_CHECK(dp_rank < num_dp_ranks_);
    return availableFreeBlocksNoLock(dp_rank);
}

size_t IBlockPool::availableBlocksNumForRank(size_t dp_rank) const {
    std::lock_guard<std::mutex> lock(mutex_);
    checkInitializedNoLock();
    RTP_LLM_CHECK(dp_rank < num_dp_ranks_);
    return rank_pools_[dp_rank].available_blocks_num;
}

size_t IBlockPool::usedBlocksNumForRank(size_t dp_rank) const {
    std::lock_guard<std::mutex> lock(mutex_);
    RTP_LLM_CHECK(dp_rank < num_dp_ranks_);
    return rank_pools_[dp_rank].total_blocks_num - availableFreeBlocksNoLock(dp_rank);
}

void IBlockPool::markInitialized() {
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_ = true;
}

bool IBlockPool::initialized() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return initialized_;
}

bool IBlockPool::validBlockNoLock(BlockIdxType block) const {
    return block > 0 && static_cast<size_t>(block) < num_dp_ranks_ * ppr_ && !isNullBlockIdx(block);
}

void IBlockPool::checkInitializedNoLock() const {
    RTP_LLM_CHECK_WITH_INFO(initialized_, "block pool [%s] is not initialized", config_->pool_name.c_str());
}

void IBlockPool::checkAllocatedNoLock(BlockIdxType block) const {
    RTP_LLM_CHECK_WITH_INFO(
        validBlockNoLock(block), "invalid block id [%d] for pool [%s]", block, config_->pool_name.c_str());
    RTP_LLM_CHECK_WITH_INFO(
        allocated_[block] != 0, "block [%d] of pool [%s] is not allocated", block, config_->pool_name.c_str());
}

void IBlockPool::checkUniqueBlocksNoLock(const BlockIdList& blocks) const {
    if (blocks.size() < 2) {
        return;
    }
    BlockIdList sorted_blocks(blocks.begin(), blocks.end());
    std::sort(sorted_blocks.begin(), sorted_blocks.end());
    RTP_LLM_CHECK_WITH_INFO(std::adjacent_find(sorted_blocks.begin(), sorted_blocks.end()) == sorted_blocks.end(),
                            "duplicate block id in batch operation for pool [%s]",
                            config_->pool_name.c_str());
}

size_t IBlockPool::treeRefTypeIndex(BlockTreeRefType ref_type) {
    const size_t ref_type_index = static_cast<size_t>(ref_type);
    RTP_LLM_CHECK_WITH_INFO(
        ref_type_index < kBlockTreeRefTypeCount, "invalid tree block ref type [%zu]", ref_type_index);
    return ref_type_index;
}

size_t IBlockPool::totalBlocksNumNoLock() const {
    return num_dp_ranks_ * ppr_ - 1;
}

size_t IBlockPool::activeBlocksNumNoLock() const {
    size_t total = 0;
    for (const auto& rp : rank_pools_) {
        total += rp.active_blocks_num;
    }
    return total;
}

size_t IBlockPool::availableFreeBlocksNoLock() const {
    size_t total = 0;
    for (size_t r = 0; r < num_dp_ranks_; ++r) {
        total += availableFreeBlocksNoLock(r);
    }
    return total;
}

size_t IBlockPool::availableFreeBlocksNoLock(size_t dp_rank) const {
    const auto& rp = rank_pools_[dp_rank];
    RTP_LLM_CHECK(rp.free_head <= rp.free_blocks.size());
    const size_t available_blocks = rp.free_blocks.size() - rp.free_head + rp.released_blocks.size();
    RTP_LLM_CHECK(available_blocks <= rp.total_blocks_num);
    return available_blocks;
}

IBlockPool::TreeReferenceStats IBlockPool::treeReferenceStatsNoLock() const {
    checkInitializedNoLock();
    const size_t free_blocks = availableFreeBlocksNoLock();
    return {totalBlocksNumNoLock(),
            free_blocks,
            total_available_blocks_num_ - free_blocks,
            activeBlocksNumNoLock(),
            tree_referenced_block_counts_};
}

void IBlockPool::refillAscendingFreeBlocksNoLock(size_t dp_rank) {
    auto&       rp = rank_pools_[dp_rank];
    BlockIdList merged(rp.free_blocks.begin() + rp.free_head, rp.free_blocks.end());
    merged.insert(merged.end(), rp.released_blocks.begin(), rp.released_blocks.end());
    std::sort(merged.begin(), merged.end());
    merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
    rp.free_blocks = std::move(merged);
    rp.free_head   = 0;
    rp.released_blocks.clear();
}

BlockIdxType IBlockPool::popFreeBlockNoLock(size_t dp_rank) {
    auto& rp = rank_pools_[dp_rank];
    RTP_LLM_CHECK_WITH_INFO(
        rp.free_head < rp.free_blocks.size(), "no free block available in pool [%s]", config_->pool_name.c_str());
    const BlockIdxType block = rp.free_blocks[rp.free_head];
    ++rp.free_head;
    return block;
}

void IBlockPool::pushFreeBlockNoLock(BlockIdxType block) {
    rank_pools_[blockToRank(block)].released_blocks.push_back(block);
}

uint32_t IBlockPool::treeRefCountNoLock(BlockIdxType block) const {
    return tree_refcounts_[block];
}

uint32_t IBlockPool::treeRefCountNoLock(BlockIdxType block, BlockTreeRefType ref_type) const {
    return tree_refcounts_by_type_[treeRefTypeIndex(ref_type)][block];
}

bool IBlockPool::isActiveNoLock(BlockIdxType block) const {
    if (hasExternalRefNoLock(block)) {
        return true;
    }
    for (size_t ref_type_index = treeRefTypeIndex(BlockTreeRefType::LOAD); ref_type_index < kBlockTreeRefTypeCount;
         ++ref_type_index) {
        if (tree_refcounts_by_type_[ref_type_index][block] > 0) {
            return true;
        }
    }
    return false;
}

bool IBlockPool::isAvailableNoLock(BlockIdxType block) const {
    if (allocated_[block] == 0) {
        return true;
    }
    return tree_refcounts_by_type_[treeRefTypeIndex(BlockTreeRefType::CACHE)][block] > 0 && !isActiveNoLock(block);
}

void IBlockPool::updateActiveBlocksNumNoLock(BlockIdxType block, bool was_active) {
    const bool is_active = isActiveNoLock(block);
    if (was_active != is_active) {
        auto& rp = rank_pools_[blockToRank(block)];
        if (is_active) {
            ++rp.active_blocks_num;
        } else {
            assert(rp.active_blocks_num > 0);
            --rp.active_blocks_num;
        }
    }
}

void IBlockPool::updateAvailableBlocksNumNoLock(BlockIdxType block, bool was_available) {
    const bool is_available = isAvailableNoLock(block);
    if (was_available != is_available) {
        auto& rp = rank_pools_[blockToRank(block)];
        if (is_available) {
            ++rp.available_blocks_num;
            ++total_available_blocks_num_;
        } else {
            assert(rp.available_blocks_num > 0);
            assert(total_available_blocks_num_ > 0);
            --rp.available_blocks_num;
            --total_available_blocks_num_;
        }
        assert(rp.available_blocks_num <= rp.total_blocks_num);
        assert(total_available_blocks_num_ <= totalBlocksNumNoLock());
    }
}

void IBlockPool::freeAllocatedBlockNoLock(BlockIdxType block) {
    assert(tree_refcounts_[block] == 0);
    for (size_t ref_type_index = 0; ref_type_index < kBlockTreeRefTypeCount; ++ref_type_index) {
        assert(tree_refcounts_by_type_[ref_type_index][block] == 0);
    }
    allocated_[block]      = 0;
    tree_refcounts_[block] = 0;
    pushFreeBlockNoLock(block);
}

}  // namespace rtp_llm
