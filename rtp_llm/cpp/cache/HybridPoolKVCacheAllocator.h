#pragma once

#include <memory>
#include <vector>

#include "rtp_llm/cpp/cache/HybridKVCacheAllocator.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

namespace rtp_llm {

class HybridPoolKVCacheAllocator: public HybridKVCacheAllocator {
public:
    HybridPoolKVCacheAllocator(const CacheConfig&                 config,
                               AllocationType                     allocation_type     = AllocationType::DEVICE,
                               const kmonitor::MetricsReporterPtr metrics_reporter    = nullptr,
                               int64_t                            reserve_block_ratio = 0,
                               RoleType                           role_type           = RoleType::PDFUSION);

    BlockAddrInfo          convertIndexToAddr(int layer_id, int block_id) const override;
    std::vector<BlockInfo> convertIndexToBuffer(int layer_id, int block_id) const override;
    std::vector<BlockInfo>
    convertIndexToBuffer(int layer_id, int block_id, int partition_count, int partition_id) const override;
    BlockAddrInfo convertIndexToAddr(int layer_id, KVCacheRegionName region_name, int block_id) const override;
    std::vector<BlockInfo>
    convertIndexToBuffer(int layer_id, KVCacheRegionName region_name, int block_id) const override;
    std::vector<BlockInfo> convertIndexToBuffer(int               layer_id,
                                                KVCacheRegionName region_name,
                                                int               block_id,
                                                int               partition_count,
                                                int               partition_id) const override;
    void blockBatchCopy(const BlockIdPair* copy_mapping_begin, const BlockIdPair* copy_mapping_end) override;

    CacheLayerLayout allLayerCacheBase() const override;
    std::vector<torch::Tensor> gpuCacheTensors() const override;

    size_t                  freeBlocksNum() const override;
    size_t                  availableBlocksNum() const override;
    BatchKVCacheResourcePtr popBlocksFromCache(size_t min_blocks_to_free) override;
    void                    blockCacheFree(const BatchKVCacheResourcePtr& batch_kv_cache_resource) override;
    size_t                  requestRefBlocksNum() const override;
    size_t                  connectorRefBlocksNum() const override;
    size_t                  blockCacheRefBlocksNum() const override;
    size_t                  notInUseBlocksNum() const override;
    size_t                  availableTokensNum() const override;
    size_t                  totalTokensNum() const override;
    size_t                  totalBlocksNum() const override;
    size_t                  maxAvailableTokensNum() const override;
    void                    regUserMr(size_t model_id, std::shared_ptr<CacheStore> cache_store = nullptr) override;
    void                    deregUserMr() override;
    int64_t                 getMrCostTimeMs() const override;

    // Per-pool access for diagnostics / per-pool metrics reporting.
    const std::vector<BlockPoolPtr>& groupBlockPools() const {
        return group_block_pools_;
    }

    std::vector<BlockPoolPtr> getBlockPools() const override {
        return group_block_pools_;
    }

    std::pair<void*, size_t> physicalMemoryBacking() const override {
        if (kv_buffer_arena_.defined()) {
            return {kv_buffer_arena_.data_ptr(), static_cast<size_t>(kv_buffer_arena_.numel())};
        }
        return HybridKVCacheAllocator::physicalMemoryBacking();
    }

private:
    bool doInit() override;

    MallocStatus
    evaluateInitCapacity(const MallocInfo& malloc_info, size_t reserve_blocks, InitCapacityMode mode) const override;

    void referenceBlocksInGroup(int gid, const BlockIndicesType& blocks, bool is_connector = false) const override;
    void freeBlocksInGroup(int gid, const BlockIndicesType& blocks, bool is_connector = false) override;
    bool hasAvailableBlocksForReserve(const MallocInfo& malloc_info, size_t reserve_blocks) const override;
    void logMallocFailure(const MallocInfo& malloc_info,
                          const char*       phase,
                          int               failed_batch,
                          int               failed_group,
                          bool              incremental,
                          int               failed_need_blocks) const override;

    int    groupIdForLayerRegion(int layer_id, KVCacheRegionName region_name) const;
    int    defaultGroupIdForLayer(int layer_id) const;
    size_t minTokenCapacity(bool use_available_blocks, bool full_groups_only) const;

    std::vector<BlockPoolPtr> group_block_pools_;
    RoleType                  role_type_{RoleType::PDFUSION};
    torch::Tensor             kv_buffer_arena_;
};

using HybridPoolKVCacheAllocatorPtr = std::shared_ptr<HybridPoolKVCacheAllocator>;

}  // namespace rtp_llm
