#pragma once

#include <gmock/gmock.h>

#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"

namespace rtp_llm {

class MockCoordinatorCacheManager: public CoordinatorCacheManager {
public:
    explicit MockCoordinatorCacheManager(const CacheConfig& config, AllocationType atype = AllocationType::DEVICE):
        CoordinatorCacheManager(config, atype) {}
    MockCoordinatorCacheManager(const CacheConfig& config, std::shared_ptr<const CpManager> cp):
        CoordinatorCacheManager(config, std::move(cp)) {}
    ~MockCoordinatorCacheManager() override = default;

public:
    MOCK_METHOD(void, free, (const FreeInfo&), (override));
    MOCK_METHOD(void, insertIntoCache, (const InsertInfo&, size_t&), (override));
    MOCK_METHOD(BlockAddrInfo, convertIndexToAddr, (int layer_id, int block_id), (const, override));
    MOCK_METHOD(std::vector<BlockInfo>, convertIndexToBuffer, (int layer_id, int block_id), (const, override));
    using CoordinatorCacheManager::convertIndexToAddr;
    using CoordinatorCacheManager::convertIndexToBuffer;
    MOCK_METHOD(std::vector<BlockInfo>,
                convertIndexToBuffer,
                (int layer_id, int block_id, int partition_count, int partition_id),
                (const, override));
    MOCK_METHOD(std::shared_ptr<KVCacheResource>,
                incrKVCacheRef,
                (const KVCacheResource& kvcache_resource, const CacheKeysType& cache_keys, bool is_connector),
                (override));
    MOCK_METHOD(GroupedCacheLayerLayout, allLayerCacheBase, (), (const, override));
    MOCK_METHOD(bool,
                updateKVBlock,
                (const BatchKVCacheResourcePtr&  batch_kv_cache_resource,
                 const std::vector<int>&         block_src_batch,
                 bool                            copy_last_block,
                 std::vector<TaggedBlockIdPair>& block_update_mapping),
                (override));
    MOCK_METHOD(int, seqSizePerBlock, (), (const, override));
    MOCK_METHOD(int,
                singleBatchNeedBlocks,
                (const BatchKVCacheResourcePtr& batch_kv_cache_resource, int seq_len, int reserve_step),
                (const, override));
    MOCK_METHOD(int,
                estimatePeakNeedBlocks,
                (const KVCacheResource& kv_cache_resource,
                 int                    seq_len,
                 int                    remaining_tokens,
                 int                    reserve_step,
                 bool                   enable_reuse_cache,
                 LinearCachePolicy      linear_cache_policy,
                 int                    writeback_alignment_tokens),
                (const, override));
    MOCK_METHOD(size_t, availableBlocksNum, (), (const, override));
    MOCK_METHOD(size_t, totalBlocksNum, (), (const, override));
    MOCK_METHOD(size_t, maxAvailableTokensNum, (), (const, override));

protected:
    MOCK_METHOD(bool, doInit, (), (override));
    MOCK_METHOD(MallocResult, incrMalloc, (const MallocInfo&), (override));
    MOCK_METHOD(MallocResult, initMallocForCommonLen, (const MallocInfo&), (override));
    MOCK_METHOD(int, getNeedBlocks, (const MallocInfo&), (const, override));
    MOCK_METHOD(int,
                estimateInitialBatchPeakNeedBlocks,
                (int               seq_len,
                 int               common_seq_len,
                 int               remaining_tokens,
                 int               reserve_step,
                 bool              enable_reuse_cache,
                 int               target_batch_size,
                 LinearCachePolicy linear_cache_policy,
                 int               writeback_alignment_tokens),
                (const, override));
};

}  // namespace rtp_llm
