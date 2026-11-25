#include "rtp_llm/cpp/cache/block_tree_cache/test/BlockTreeCacheTestUtils.h"

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionTaskRunner.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/LinearGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/load/LoadOperation.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/MultiRankBlockTransferEngine.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/transfer/test/PerRankBlockTransferEngineTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm::block_tree_cache_test {

using block_transfer_engine_test::bufferSafeResult;

void CallbackBarrier::enterAndWait() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++entered_count_;
    cv_.notify_all();
    cv_.wait(lock, [this] { return released_; });
}

void CallbackBarrier::waitUntilEntered(size_t expected_count) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this, expected_count] { return entered_count_ >= expected_count; });
}

bool CallbackBarrier::waitUntilEnteredFor(size_t expected_count, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [this, expected_count] { return entered_count_ >= expected_count; });
}

void CallbackBarrier::release() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
}

const char* transferCopyActionName(TransferCopyAction action) {
    switch (action) {
        case TransferCopyAction::Succeed:
            return "succeed";
        case TransferCopyAction::Fail:
            return "fail";
        case TransferCopyAction::Throw:
            return "throw";
    }
    return "unknown";
}

ControlledPerRankBlockTransferEngine::ControlledPerRankBlockTransferEngine(const std::vector<GroupSetPtr>&  groups,
                                                                           TransferCopyAction               action,
                                                                           std::shared_ptr<CallbackBarrier> barrier):
    PerRankBlockTransferEngine(workLoopTestGroups(groups),
                               std::any_of(groups.begin(),
                                           groups.end(),
                                           [](const GroupSetPtr& group) { return group->diskPool() != nullptr; }),
                               128,
                               8,
                               4,
                               10000,
                               nullptr,
                               0,
                               4),
    action_(action),
    barrier_(std::move(barrier)) {}

std::shared_ptr<TransferAsyncContext> ControlledPerRankBlockTransferEngine::executeBatch(TransferTask task) {
    submit_count_.fetch_add(1);
    if (barrier_ != nullptr) {
        barrier_->enterAndWait();
    }
    if (action_ == TransferCopyAction::Throw) {
        task.completionProof()->report(true);
        throw std::runtime_error("injected copy failure");
    }
    if (action_ == TransferCopyAction::Fail) {
        return std::make_shared<CompletedTransferAsyncContext>(
            bufferSafeResult(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "injected copy failure")));
    }
    return PerRankBlockTransferEngine::executeBatch(std::move(task));
}

void ControlledPerRankBlockTransferEngine::setCopyBehavior(TransferCopyAction               action,
                                                           std::shared_ptr<CallbackBarrier> barrier) {
    action_  = action;
    barrier_ = std::move(barrier);
}

size_t ControlledPerRankBlockTransferEngine::submittedBatchCount() const {
    return submit_count_.load();
}

std::shared_ptr<HostBlockPool> makeHostPool(size_t payload_bytes, size_t usable_count) {
    auto pool = block_transfer_engine_test::makeHostPool(payload_bytes, usable_count, true);
    for (size_t block = 1; block <= usable_count; ++block) {
        const auto buffer = pool->blockBuffer(static_cast<BlockIdxType>(block));
        std::memset(buffer.addr, 0, buffer.stride_bytes);
        block_transfer_engine_test::encodeTestRecord(buffer.addr, payload_bytes);
    }
    return pool;
}

DiskBlockIOStatus MemoryDiskBlockIO::openAndPreallocate(const std::string&, size_t bytes, bool) {
    data_.assign(bytes, 0);
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus MemoryDiskBlockIO::read(uint64_t offset, void* dst, size_t bytes) {
    if (offset + bytes > data_.size()) {
        return DiskBlockIOStatus::INVALID_SIZE;
    }
    std::memcpy(dst, data_.data() + offset, bytes);
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus MemoryDiskBlockIO::write(uint64_t offset, const void* src, size_t bytes) {
    if (offset + bytes > data_.size()) {
        return DiskBlockIOStatus::INVALID_SIZE;
    }
    std::memcpy(data_.data() + offset, src, bytes);
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus MemoryDiskBlockIO::read(const std::vector<DiskRead>& reads) {
    for (const auto& read_request : reads) {
        const auto status = read(read_request.offset, read_request.buffer, read_request.bytes);
        if (status != DiskBlockIOStatus::OK) {
            return status;
        }
    }
    return DiskBlockIOStatus::OK;
}

DiskBlockIOStatus MemoryDiskBlockIO::write(const std::vector<DiskWrite>& writes) {
    for (const auto& write_request : writes) {
        const auto status = write(write_request.offset, write_request.buffer, write_request.bytes);
        if (status != DiskBlockIOStatus::OK) {
            return status;
        }
    }
    return DiskBlockIOStatus::OK;
}

void MemoryDiskBlockIO::close() {}

std::string MemoryDiskBlockIO::debugString() const {
    return "MemoryDiskBlockIO";
}

std::shared_ptr<DiskBlockPool>
makeDiskPool(size_t payload_bytes, size_t usable_count, std::unique_ptr<DiskBlockIO> io) {
    return block_transfer_engine_test::makeDiskPool(
        payload_bytes, usable_count, "/tmp", std::move(io), "block_tree_cache_disk", true, true);
}

bool cudaAvailable() {
    try {
        return torch::cuda::is_available();
    } catch (const std::exception&) {
        return false;
    }
}

DeviceBlockPoolPtr
makeDevicePool(const std::vector<DeviceLayerBufferSpec>& specs, size_t usable_count, const std::string& pool_name) {
    const auto physical_block_count = usable_count + 1;

    auto config                       = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = pool_name;
    config->physical_block_count      = physical_block_count;
    config->use_device_malloc_backing = true;

    size_t offset = 0;
    for (const auto& spec : specs) {
        MemoryLayoutConfig layout;
        layout.layer_num                = 1;
        layout.block_num                = static_cast<uint32_t>(physical_block_count);
        layout.dtype                    = TYPE_INT8;
        layout.kv_cache_offset_bytes    = offset;
        layout.kv_block_stride_bytes    = spec.kv_bytes;
        layout.kv_block_pool_size_bytes = physical_block_count * spec.kv_bytes;
        layout.block_stride_bytes       = spec.kv_bytes + spec.scale_bytes;
        layout.total_size_bytes         = layout.kv_block_pool_size_bytes;
        offset += layout.kv_block_pool_size_bytes;

        if (spec.scale_bytes > 0) {
            layout.enable_kv_scale          = true;
            layout.kv_scale_offset_bytes    = offset;
            layout.kv_scale_stride_bytes    = spec.scale_bytes;
            layout.kv_scale_pool_size_bytes = physical_block_count * spec.scale_bytes;
            layout.total_size_bytes += layout.kv_scale_pool_size_bytes;
            offset += layout.kv_scale_pool_size_bytes;
        }

        layout.local_head_num_kv          = 1;
        layout.seq_size_per_block         = 1;
        layout.kernel_blocks_per_kv_block = 1;
        config->memory_layouts.push_back(layout);
    }
    config->total_size_bytes = offset;

    auto pool = std::make_shared<DeviceBlockPool>(config);
    RTP_LLM_CHECK(pool->init());
    return pool;
}

BlockIdxType poolMalloc(IBlockPool& pool) {
    return block_transfer_engine_test::poolMalloc(pool);
}

std::optional<BlockIdList>
allocateBlocksForTest(GroupSet& group_set, size_t count, Tier tier, BlockTreeRefType ref_type) {
    auto* pool = group_set.hostOrDiskPool(tier);
    if (!pool) {
        return std::nullopt;
    }
    return pool->reserveTreeBlocks(count, ref_type);
}

BlockIdxType allocateBlockForTest(GroupSet& group_set, Tier tier, BlockTreeRefType ref_type) {
    const auto blocks = allocateBlocksForTest(group_set, 1, tier, ref_type);
    return blocks ? blocks->front() : NULL_BLOCK_IDX;
}

MultiNodeBlocks allocateDeviceBlocksForTest(GroupSet& group_set, size_t count) {
    MultiNodeBlocks resource(count);
    for (const auto& pool : group_set.devicePools()) {
        const auto blocks = pool->malloc(count);
        if (!blocks.has_value()) {
            for (size_t i = 0; i < count; ++i) {
                for (size_t pool_index = 0; pool_index < resource[i].size(); ++pool_index) {
                    group_set.devicePools()[pool_index]->decRef(resource[i][pool_index]);
                }
            }
            return {};
        }
        pool->incRef(*blocks);
        for (size_t i = 0; i < count; ++i) {
            resource[i].push_back((*blocks)[i]);
        }
    }
    return resource;
}

MultiNodeBlocks allocateDeviceBlocksForTest(GroupSet& group_set, size_t count, BlockTreeRefType ref_type) {
    MultiNodeBlocks resource(count);
    for (const auto& pool : group_set.devicePools()) {
        const auto blocks = pool->malloc(count);
        if (!blocks.has_value()) {
            for (size_t i = 0; i < count; ++i) {
                for (size_t pool_index = 0; pool_index < resource[i].size(); ++pool_index) {
                    group_set.devicePools()[pool_index]->decTreeRef(resource[i][pool_index], ref_type);
                }
            }
            return {};
        }
        pool->incTreeRef(*blocks, ref_type);
        for (size_t i = 0; i < count; ++i) {
            resource[i].push_back((*blocks)[i]);
        }
    }
    return resource;
}

void referenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks) {
    for (const auto& node_blocks : blocks) {
        RTP_LLM_CHECK(node_blocks.size() == group_set.devicePools().size());
        for (size_t pool_index = 0; pool_index < node_blocks.size(); ++pool_index) {
            group_set.devicePools()[pool_index]->incRef(node_blocks[pool_index]);
        }
    }
}

void referenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks, BlockTreeRefType ref_type) {
    for (const auto& node_blocks : blocks) {
        RTP_LLM_CHECK(node_blocks.size() == group_set.devicePools().size());
        for (size_t pool_index = 0; pool_index < node_blocks.size(); ++pool_index) {
            group_set.devicePools()[pool_index]->incTreeRef(node_blocks[pool_index], ref_type);
        }
    }
}

void unreferenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks) {
    for (const auto& node_blocks : blocks) {
        RTP_LLM_CHECK(node_blocks.size() == group_set.devicePools().size());
        for (size_t pool_index = 0; pool_index < node_blocks.size(); ++pool_index) {
            group_set.devicePools()[pool_index]->decRef(node_blocks[pool_index]);
        }
    }
}

void unreferenceDeviceBlocksForTest(GroupSet& group_set, const MultiNodeBlocks& blocks, BlockTreeRefType ref_type) {
    for (const auto& node_blocks : blocks) {
        RTP_LLM_CHECK(node_blocks.size() == group_set.devicePools().size());
        for (size_t pool_index = 0; pool_index < node_blocks.size(); ++pool_index) {
            group_set.devicePools()[pool_index]->decTreeRef(node_blocks[pool_index], ref_type);
        }
    }
}

MultiNodeResource makeMultiNodeResourceForTest(size_t                        group_set_id,
                                               Tier                          tier,
                                               const std::vector<TreeNode*>& nodes,
                                               const MultiNodeBlocks&        blocks) {
    RTP_LLM_CHECK(nodes.size() == blocks.size());
    MultiNodeResource resource{group_set_id, tier};
    for (size_t i = 0; i < nodes.size(); ++i) {
        RTP_LLM_CHECK(nodes[i] != nullptr);
        resource.node_blocks.emplace_back(nodes[i], blocks[i]);
    }
    return resource;
}

size_t unreferencedBlocksNum(const DeviceBlockPool& pool) {
    std::lock_guard<std::mutex> lock(pool.mutex_);
    size_t                      count = 0;
    for (size_t block = 1; block < pool.allocated_.size(); ++block) {
        if (pool.allocated_[block] != 0 && pool.refcounts_[block] == 0) {
            ++count;
        }
    }
    return count;
}

void releaseRequestRefsForTest(BlockTreeCache& cache, const std::vector<MultiNodeResource>& resources) {
    const auto& group_sets = cache.groupSets();
    for (const MultiNodeResource& resource : resources) {
        RTP_LLM_CHECK(resource.tier == Tier::DEVICE);
        RTP_LLM_CHECK(resource.group_set_id < group_sets.size());
        const GroupSetPtr& group_set  = group_sets[resource.group_set_id];
        const auto&        group_tags = group_set->groupTags();
        const auto&        pools      = group_set->devicePools();
        RTP_LLM_CHECK(group_tags.size() == pools.size());
        for (const auto& [_, blocks] : resource.node_blocks) {
            RTP_LLM_CHECK(blocks.size() == pools.size());
            for (size_t member_group_id = 0; member_group_id < blocks.size(); ++member_group_id) {
                pools[member_group_id]->decRef(blocks[member_group_id]);
            }
        }
    }
}

void releaseDeviceBlocks(BlockTreeCache& cache, const DeviceBlockPoolPtr& pool, const BlockIdList& blocks) {
    for (const GroupSetPtr& group_set : cache.groupSets()) {
        for (size_t member_group_id = 0; member_group_id < group_set->devicePools().size(); ++member_group_id) {
            if (group_set->devicePools()[member_group_id] != pool) {
                continue;
            }
            pool->decRef(blocks);
            return;
        }
    }
    RTP_LLM_CHECK(false);
}

DeviceBlockPoolPtr makeStructuralDevicePool(size_t group_set_id) {
    constexpr size_t physical_block_count = 1024;
    constexpr size_t block_bytes          = 1;

    MemoryLayoutConfig layout;
    layout.layer_num                  = 1;
    layout.block_num                  = static_cast<uint32_t>(physical_block_count);
    layout.dtype                      = TYPE_INT8;
    layout.kv_cache_offset_bytes      = 0;
    layout.kv_block_stride_bytes      = block_bytes;
    layout.kv_block_pool_size_bytes   = physical_block_count * block_bytes;
    layout.block_stride_bytes         = block_bytes;
    layout.total_size_bytes           = layout.kv_block_pool_size_bytes;
    layout.local_head_num_kv          = 1;
    layout.seq_size_per_block         = 1;
    layout.kernel_blocks_per_kv_block = 1;

    auto config                       = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = "block_tree_cache_test_" + std::to_string(group_set_id);
    config->physical_block_count      = physical_block_count;
    config->total_size_bytes          = layout.total_size_bytes;
    config->memory_layouts            = {layout};
    config->use_device_malloc_backing = true;

    auto pool = std::make_shared<DeviceBlockPool>(config);
    // Structural tree/eviction tests only exercise block-id ownership and do not
    // access payload memory. Mark the logical pool ready without allocating a
    // CUDA tensor so these tests remain runnable on CPU-only test hosts.
    pool->markInitialized();
    auto structural_blocks = pool->malloc(physical_block_count - 1);
    RTP_LLM_CHECK(structural_blocks.has_value());
    return pool;
}

std::shared_ptr<LoadOperation> makeLoadOperationForTest(Tier source_tier, uint64_t workflow_id) {
    std::vector<GroupSetPtr> groups{
        std::make_shared<FullGroupSet>(std::vector<DeviceBlockPoolPtr>{makeStructuralDevicePool(0)},
                                       makeHostPool(1, 1),
                                       makeDiskPool(1, 1, std::make_unique<MemoryDiskBlockIO>()))};
    prepareGroupSetsForTest(groups);
    const auto source     = allocateBlockForTest(*groups.front(), source_tier, BlockTreeRefType::LOAD);
    auto       descriptor = source_tier == Tier::HOST ? TransferDescriptor::hostToDevice(0, source, {1}) :
                                                        TransferDescriptor::diskToDevice(0, source, {1});
    groups.front()->referenceBlocks(MultiNodeResource{0, Tier::DEVICE, {{nullptr, descriptor.target_blocks}}},
                                    BlockTreeRefType::LOAD);
    return std::make_shared<LoadOperation>(std::move(descriptor), groups.front(), workflow_id);
}

namespace {

std::shared_ptr<const CacheConfig> makeFixtureCacheConfig(const CacheTopology& topology) {
    RTP_LLM_CHECK(!topology.groups().empty());
    auto config                            = std::make_shared<CacheConfig>();
    config->seq_size_per_block             = topology.groups().front().seqSizePerBlock();
    config->setTopology(0, topology.groups(), topology.layers());
    return config;
}

void prepareGroupSets(std::vector<GroupSetPtr>& group_sets) {
    const bool has_uninitialized = std::any_of(group_sets.begin(), group_sets.end(), [](const GroupSetPtr& group_set) {
        return group_set != nullptr && group_set->groupTags().empty();
    });
    if (!has_uninitialized) {
        return;
    }

    std::vector<block_transfer_engine_test::TestGroupConfig> groups;
    groups.reserve(group_sets.size());
    for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
        const GroupSetPtr& group_set = group_sets[group_set_id];
        RTP_LLM_CHECK(group_set != nullptr && group_set->groupTags().empty());

        CacheGroupType type               = CacheGroupType::FULL;
        size_t         seq_size_per_block = 1;
        if (const auto* swa = dynamic_cast<SWAGroupSet*>(group_set.get()); swa != nullptr) {
            type               = CacheGroupType::SWA;
            seq_size_per_block = swa->seqSizePerBlock();
        } else if (dynamic_cast<LinearGroupSet*>(group_set.get()) != nullptr) {
            type = CacheGroupType::LINEAR;
        }
        auto policy                = defaultCacheGroupPolicy(type);
        policy.enable_prefix_reuse = true;
        if (const auto* swa = dynamic_cast<SWAGroupSet*>(group_set.get()); swa != nullptr) {
            policy.sliding_window_size = static_cast<int>(swa->slidingWindowSize());
        }
        size_t payload_bytes = 1;
        if (group_set->hostPool() != nullptr) {
            payload_bytes = group_set->hostPool()->payloadBytes();
        } else if (group_set->diskPool() != nullptr) {
            payload_bytes = group_set->diskPool()->payloadBytes();
        }
        groups.push_back(block_transfer_engine_test::makeTestGroupBase(
            policy, {static_cast<int>(group_set_id)}, payload_bytes, 0, 128, seq_size_per_block));
    }

    auto topology     = block_transfer_engine_test::makeTestTopology(std::move(groups));
    auto cache_config = makeFixtureCacheConfig(*topology);
    for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
        group_sets[group_set_id]->initialize(group_set_id, cache_config, {topology->groupTags()[group_set_id]});
    }
}

std::shared_ptr<const CacheConfig> resolveStorageCacheConfig(const std::vector<GroupSetPtr>& group_sets) {
    RTP_LLM_CHECK_WITH_INFO(!group_sets.empty(), "storage setup requires at least one group set");
    RTP_LLM_CHECK_WITH_INFO(group_sets.front() != nullptr, "storage setup encountered null group set at index 0");
    RTP_LLM_CHECK_WITH_INFO(!group_sets.front()->groupTags().empty(), "storage setup requires initialized group sets");

    auto storage_config = group_sets.front()->cacheConfig();
    if (storage_config) {
        for (size_t i = 1; i < group_sets.size(); ++i) {
            RTP_LLM_CHECK_WITH_INFO(
                group_sets[i] != nullptr, "storage setup encountered null group set at index %zu", i);
            RTP_LLM_CHECK_WITH_INFO(group_sets[i]->cacheConfig() == storage_config,
                                    "fixture GroupSets must share the same CacheConfig; "
                                    "group set %zu has a different config",
                                    i);
        }
        return storage_config;
    }

    RTP_LLM_CHECK_WITH_INFO(!group_sets.empty() && group_sets.front() != nullptr,
                            "storage setup requires at least one group set");
    auto cache_config = group_sets.front()->cacheConfig();
    RTP_LLM_CHECK_WITH_INFO(cache_config != nullptr, "fixture group set has no cache config");
    for (size_t i = 1; i < group_sets.size(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(group_sets[i] != nullptr, "storage setup encountered null group set at index %zu", i);
        RTP_LLM_CHECK_WITH_INFO(group_sets[i]->cacheConfig() == cache_config,
                                "fixture GroupSets must share the same CacheConfig");
    }
    return cache_config;
}

}  // namespace

std::vector<GroupSetPtr> workLoopTestGroups(std::vector<GroupSetPtr> groups) {
    prepareGroupSets(groups);
    for (const auto& group : groups) {
        if (group->devicePools().empty() || (!group->hostPool() && !group->diskPool()))
            continue;
        bool real_gpu = true;
        for (const auto& pool : group->devicePools()) {
            if (pool->deviceIndex() < 0) {
                real_gpu = false;
                break;  // Structural fakes deliberately have no backing/layout strategies.
            }
            const auto buffers = pool->convertIndexToBuffer(0, 0);
            real_gpu           = real_gpu && !buffers.empty() && buffers[0].addr;
        }
        if (real_gpu) {
            auto layout = block_transfer_engine_test::makeTestBackingLayout(
                group->payloadBytes(), true, group->usesPhysicalPayloadGeometry());
            group->initialize(
                group->groupSetId(), group->cacheConfig(), group->groupTags(), layout, group->evictionBlockBytes());
        }
    }
    return groups;
}

EvictionTransferBatch chooseTransferVictimsForTest(
    BlockTreeEvictor& evictor, size_t group_set_id, Tier source_tier, Tier target_tier, size_t max_victim_count) {
    const auto group_type = evictor.tree_->groupSets()[group_set_id]->groupType();
    auto*      counters =
        evictor.getEvictionVictimCounters(EvictionVictimTrigger::WATERMARK, source_tier, group_type, /*drop=*/false);
    return evictor.candidatesFor(group_set_id, source_tier)
        ->chooseTransferVictims(target_tier, max_victim_count, counters);
}

void reserveEvictionSourceForTest(BlockTreeEvictor& evictor, const TransferDescriptor& desc) {
    auto& resource = desc.node->group_set_resources[desc.group_set_id];
    evictor.suspendCandidate(desc.node, desc.group_set_id, desc.source_tier);
    resource.eviction_access_seq = resource.candidate_meta.last_access_seq;
    resource.transfer_state      = GroupSetTransferState::EVICTING;
    evictor.tree_->refreshPublishedState(desc.node);
}

void prepareGroupSetsForTest(std::vector<GroupSetPtr>& group_sets) {
    prepareGroupSets(group_sets);
}

std::unique_ptr<BlockTreeCache> makeBlockTreeCacheForTest(std::vector<GroupSetPtr>                   group_sets,
                                                          BlockTreeCacheConfig                       config,
                                                          std::shared_ptr<StorageBackend>            storage_backend,
                                                          std::shared_ptr<BroadcastManager>          broadcast_manager,
                                                          std::shared_ptr<kmonitor::MetricsReporter> metrics_reporter,
                                                          RecoveryTestOptions                        recovery) {
    group_sets = workLoopTestGroups(std::move(group_sets));
    // Fixtures bypass the factory; a full-capacity low watermark suppresses automatic eviction.
    for (auto* watermark : {&config.device_watermark, &config.host_watermark, &config.disk_watermark}) {
        if (watermark->low_ratio == 0.0 && watermark->high_ratio == 0.0) {
            *watermark = {1.0, 1.0};
        }
    }
    if (!config.enable_remote_cache) {
        storage_backend = nullptr;
    }
    std::shared_ptr<const CacheConfig>    storage_config;
    StorageBackend::PoolsByTag            storage_pools;
    StorageBackend::BufferResolver storage_buffer_resolver;
    if (storage_backend != nullptr) {
        storage_config = resolveStorageCacheConfig(group_sets);
        for (const auto& group_set : group_sets) {
            for (size_t member = 0; member < group_set->groupTags().size(); ++member) {
                RTP_LLM_CHECK(
                    storage_pools.emplace(group_set->groupTags()[member], group_set->devicePools()[member]).second);
            }
        }
        storage_buffer_resolver = [cache_config = storage_config,
                                   pools = storage_pools](int layer_ordinal, const std::string& tag, int block_id) {
            const auto& module_config = cache_config->topology(cache_config->moduleOfTag(tag));
            const auto  layer_ids     = module_config.layerIdsForGroup(tag);
            RTP_LLM_CHECK(layer_ordinal >= 0 && static_cast<size_t>(layer_ordinal) < layer_ids.size());
            return pools.at(tag)->convertIndexToBuffer(layer_ordinal, block_id);
        };
    }
    auto cache_metrics_reporter = std::make_shared<BlockTreeCacheMetricsReporter>(std::move(metrics_reporter));
    auto reclaimer              = std::make_shared<BlockTreeReclaimer>(cache_metrics_reporter);
    reclaimer->configure(recovery.rank,
                         recovery.interval_ms,
                         recovery.query_timeout_ms,
                         recovery.force_release_timeout_ms,
                         broadcast_manager);
    auto per_rank_engine = std::make_shared<PerRankBlockTransferEngine>(group_sets,
                                                                        config.enable_disk_cache,
                                                                        config.device_disk_staging_block_count,
                                                                        config.max_descriptors_per_transfer_batch,
                                                                        config.transfer_worker_count,
                                                                        config.transfer_queue_max_size,
                                                                        cache_metrics_reporter,
                                                                        recovery.rank,
                                                                        kDefaultCrcSlotsPerWorkLoop);
    std::shared_ptr<MultiRankBlockTransferEngine> multi_rank_engine;
    if (broadcast_manager != nullptr) {
        multi_rank_engine = std::make_shared<MultiRankBlockTransferEngine>(group_sets, std::move(broadcast_manager));
    }
    auto transfer_dispatcher =
        std::make_unique<BlockTransferDispatcher>(std::move(per_rank_engine), reclaimer, std::move(multi_rank_engine));
    auto task_pool = std::make_unique<BlockTreeTaskPool>(
        static_cast<size_t>(config.task_pool_size), config.business_queue_max_size, "BlockTreeCacheTaskPool");
    auto tree  = std::make_unique<BlockTree>(std::move(group_sets));
    auto cache = std::make_unique<BlockTreeCache>(std::move(tree),
                                                  std::move(config),
                                                  std::move(storage_backend),
                                                  std::move(transfer_dispatcher),
                                                  std::move(task_pool),
                                                  std::move(cache_metrics_reporter),
                                                  reclaimer);
    if (cache->storageBackend()) {
        cache->storageBackend()->setReclaimer(reclaimer);
        RTP_LLM_CHECK_WITH_INFO(cache->storageBackend()->init(std::move(storage_config),
                                                              std::move(storage_pools),
                                                              std::move(storage_buffer_resolver)),
                                "StorageBackend init failed");
    }
    if (!cache->init()) {
        return nullptr;
    }
    return cache;
}

bool insertGroupSetResources(BlockTreeCache&                                   cache,
                             const CacheKeysType&                              cache_keys,
                             const std::vector<std::vector<GroupSetResource>>& resources) {
    BlockTree* tree = cache.tree();
    if (tree == nullptr) {
        return false;
    }
    const BlockTreeInsertResult insert_result =
        tree->insertNode(cache_keys, resources, /*collect_path=*/false, /*is_resident=*/false);
    releaseLowerTierSeedRefs(tree->groupSets(), resources);
    cache.evictor_.onInserted(insert_result);
    return !insert_result.inserted_nodes.empty() || !insert_result.adopted_nodes.empty();
}

void releaseLowerTierSeedRefs(const std::vector<GroupSetPtr>&                   group_sets,
                              const std::vector<std::vector<GroupSetResource>>& resources) {
    for (const std::vector<GroupSetResource>& per_key_resources : resources) {
        for (size_t group_set_id = 0; group_set_id < per_key_resources.size(); ++group_set_id) {
            const GroupSetResource& resource = per_key_resources[group_set_id];
            const Tier              tier     = resource.getTopTier();
            if (tier != Tier::HOST && tier != Tier::DISK) {
                continue;
            }
            group_sets[group_set_id]->unreferenceBlocks(
                tier, {resource.getBlocks(tier).front()}, BlockTreeRefType::CACHE);
        }
    }
}

void BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(
    BlockTreeCache& cache, PerRankBlockTransferEnginePtr per_rank_transfer_engine) {
    std::lock_guard<std::mutex> lock(cache.mutex_);
    if (per_rank_transfer_engine == nullptr) {
        ADD_FAILURE() << "test PerRankBlockTransferEngine must not be null";
        return;
    }
    if (cache.task_pool_->pending_tasks_.load() != 0 || cache.tree_->size() != 0) {
        ADD_FAILURE() << "test PerRankBlockTransferEngine must be installed before any cache work starts";
        return;
    }
    cache.transfer_dispatcher_->per_rank_engine_ = std::move(per_rank_transfer_engine);
}

void BlockTreeCacheTestPeer::setTierWatermarkForTest(BlockTreeCache& cache, Tier tier, double ratio) {
    const double high_ratio = ratio == 0.0 ? 0.0 : std::nextafter(ratio, 1.0);
    setTierWatermarkForTest(cache, tier, ratio, high_ratio);
}

void BlockTreeCacheTestPeer::setTierWatermarkForTest(BlockTreeCache& cache,
                                                     Tier            tier,
                                                     double          low_ratio,
                                                     double          high_ratio) {
    std::lock_guard<std::mutex> lock(cache.mutex_);
    const TierWatermark         watermark =
        low_ratio == 0.0 && high_ratio == 0.0 ? TierWatermark{1.0, 1.0} : TierWatermark{low_ratio, high_ratio};
    switch (tier) {
        case Tier::DEVICE:
            cache.config_.device_watermark = watermark;
            break;
        case Tier::HOST:
            cache.config_.host_watermark = watermark;
            break;
        case Tier::DISK:
            cache.config_.disk_watermark = watermark;
            break;
        default:
            break;
    }
}

void BlockTreeCacheTestPeer::refreshCandidateForTest(BlockTreeCache& cache, TreeNode* node, size_t group_set_id) {
    std::lock_guard<std::mutex> lock(cache.mutex_);
    const GroupSetResource&     resource = node->group_set_resources[group_set_id];
    const Tier                  tier     = resource.getTopTier();
    if (resource.transfer_state == GroupSetTransferState::IDLE) {
        cache.evictor_.admitCandidate(node, group_set_id, tier);
    } else {
        cache.evictor_.suspendCandidate(node, group_set_id, tier);
    }
}

void BlockTreeCacheTestPeer::markPathMatchedForTest(BlockTreeCache& cache, const std::vector<TreeNode*>& path) {
    std::lock_guard<std::mutex>                         lock(cache.mutex_);
    const uint64_t                                      access_seq     = cache.evictor_.nextAccessSeq();
    const int64_t                                       access_time_us = currentTimeUs();
    std::vector<BlockTreeCacheReuseTimeMetrics>         metrics_list;
    for (const GroupSetPtr& group_set : cache.tree()->groupSets()) {
        const size_t reuse_count = std::min(group_set->computeReuseBlockCount(path.size()), path.size());
        for (size_t i = path.size() - reuse_count; i < path.size(); ++i) {
            cache.loader_.collectReuseTimeMetrics(
                path[i], group_set->groupSetId(), access_seq, access_time_us, metrics_list);
        }
    }
}

size_t BlockTreeCacheTestPeer::pendingEvictionReleasesForTest(const BlockTreeCache& cache) {
    std::lock_guard<std::mutex> lock(cache.mutex_);
    size_t                      pending = 0;
    for (const auto& [_, count] : cache.evictor_.pending_release_counts_) {
        pending += count;
    }
    return pending;
}

void BlockTreeCacheTestPeer::runMaintenanceForTest(BlockTreeCache& cache) {
    cache.evictor_.checkCapacity();
}

bool BlockTreeCacheTestPeer::evictOneForGroupSetForTest(BlockTreeCache& cache,
                                                         size_t          group_set_id,
                                                         Tier            tier,
                                                         bool            force_drop) {
    std::lock_guard<std::mutex> lock(cache.mutex_);
    if (!cache.config_.isTierEnabled(tier)) {
        return false;
    }
    if (force_drop) {
        BlockTreeEvictor::DropBatchContext context;
        auto                               task = cache.evictor_.chooseDropTask(group_set_id, tier, context);
        if (!task) {
            return false;
        }
        cache.evictor_.runDropTask(std::move(*task));
        return true;
    }
    return cache.evictor_.batchEvictLocked(group_set_id, tier, /*max_victim_count=*/1);
}

int BlockTreeCacheTestPeer::dropBlocksForTest(BlockTreeCache& cache, size_t num_blocks, Tier tier) {
    std::lock_guard<std::mutex> lock(cache.mutex_);
    if (!cache.config_.isTierEnabled(tier)) {
        return 0;
    }

    int total_evicted = 0;
    for (size_t attempt = 0; attempt < num_blocks; ++attempt) {
        bool evicted = false;
        for (const GroupSetPtr& group_set : cache.tree_->groupSets()) {
            BlockTreeEvictor::DropBatchContext context;
            if (auto task = cache.evictor_.chooseDropTask(group_set->groupSetId(), tier, context)) {
                cache.evictor_.runDropTask(std::move(*task));
                evicted = true;
                break;
            }
        }
        if (!evicted) {
            break;
        }
        ++total_evicted;
    }
    return total_evicted;
}

BlockTreeCacheTestPeer::ScopedQueueRejectionGuard::ScopedQueueRejectionGuard(BlockTreeCache& cache):
    cache_(&cache), armed_(BlockTreeCacheTestPeer::armQueueRejectionForTest(cache)) {
    if (!armed_) {
        cache_ = nullptr;
    }
}

BlockTreeCacheTestPeer::ScopedQueueRejectionGuard::~ScopedQueueRejectionGuard() {
    (void)restore();
}

bool BlockTreeCacheTestPeer::ScopedQueueRejectionGuard::armed() const {
    return armed_;
}

bool BlockTreeCacheTestPeer::ScopedQueueRejectionGuard::restore() {
    if (!armed_ || cache_ == nullptr) {
        return false;
    }
    BlockTreeCache* cache = cache_;
    cache_                = nullptr;
    armed_                = false;
    return BlockTreeCacheTestPeer::restoreQueueAfterRejectionForTest(*cache);
}

void BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(const BlockTreeCache& cache) {
    for (;;) {
        cache.task_pool_->waitForIdle();
        cache.transfer_dispatcher_->waitForTransfers();
        auto& engine = *cache.transfer_dispatcher_->per_rank_engine_;
        engine.waitForIdle();
        cache.task_pool_->waitForIdle();
        engine.waitForIdle();
        const auto                  queues = engine.queueSizes();
        std::lock_guard<std::mutex> lock(cache.transfer_dispatcher_->inflight_mutex_);
        if (cache.transfer_dispatcher_->inflight_count_ == 0 && cache.task_pool_->pending_tasks_.load() == 0
            && queues.load == 0 && queues.background == 0 && queues.completion == 0) {
            return;
        }
    }
}

void BlockTreeCacheTestPeer::setTransferDrainObserverForTest(BlockTreeCache& cache, std::function<void()> observer) {
    cache.transfer_dispatcher_->drain_observer_for_test_ = std::move(observer);
}

std::unique_lock<std::mutex> BlockTreeCacheTestPeer::lockForTest(const BlockTreeCache& cache) {
    return std::unique_lock<std::mutex>(cache.mutex_);
}

bool BlockTreeCacheTestPeer::armQueueRejectionForTest(BlockTreeCache& cache) {
    waitForTaskPoolIdleForTest(cache);
    if (cache.task_pool_->pending_tasks_.load() != 0) {
        ADD_FAILURE() << "queue-rejection guard requires zero pending cache tasks";
        return false;
    }
    cache.task_pool_->stopAdmission();
    return true;
}

bool BlockTreeCacheTestPeer::restoreQueueAfterRejectionForTest(BlockTreeCache& cache) {
    std::lock_guard<std::mutex> lock(cache.task_pool_->lifecycle_mutex_);
    cache.task_pool_->admission_stopped_ = false;
    return true;
}

ScriptedPerRankBlockTransferEngine::ScriptedPerRankBlockTransferEngine(const std::vector<GroupSetPtr>& groups,
                                                                       bool perform_successful_transfers,
                                                                       bool enable_disk_cache):
    PerRankBlockTransferEngine(workLoopTestGroups(groups), enable_disk_cache, 128, 8, 4, 10000, nullptr, 0, 4),
    group_set_results_(groups.size()),
    perform_successful_transfers_(perform_successful_transfers) {}

std::shared_ptr<TransferAsyncContext> ScriptedPerRankBlockTransferEngine::executeBatch(TransferTask task) {
    const auto& descriptors = task.descriptors();
    bool        success     = true;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++submitted_batch_count_;
        descriptors_.insert(descriptors_.end(), descriptors.begin(), descriptors.end());
        const size_t group_set_id = descriptors.empty() ? group_set_results_.size() : descriptors.front().group_set_id;
        if (group_set_id < group_set_results_.size() && !group_set_results_[group_set_id].empty()) {
            success = group_set_results_[group_set_id].front();
            group_set_results_[group_set_id].pop_front();
        } else if (!results_.empty()) {
            success = results_.front();
            results_.pop_front();
        }
    }
    if (success && perform_successful_transfers_) {
        return PerRankBlockTransferEngine::executeBatch(std::move(task));
    }
    if (success) {
        return std::make_shared<CompletedTransferAsyncContext>(bufferSafeResult());
    }
    return std::make_shared<CompletedTransferAsyncContext>(
        bufferSafeResult(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "scripted transfer failure")));
}

void ScriptedPerRankBlockTransferEngine::enqueue(bool success) {
    std::lock_guard<std::mutex> lock(mutex_);
    results_.push_back(success);
}

void ScriptedPerRankBlockTransferEngine::enqueueForGroupSet(size_t group_set_id, bool success) {
    std::lock_guard<std::mutex> lock(mutex_);
    RTP_LLM_CHECK(group_set_id < group_set_results_.size());
    group_set_results_[group_set_id].push_back(success);
}

void ScriptedPerRankBlockTransferEngine::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    results_.clear();
    for (auto& results : group_set_results_) {
        results.clear();
    }
    descriptors_.clear();
    submitted_batch_count_ = 0;
}

std::vector<TransferDescriptor> ScriptedPerRankBlockTransferEngine::descriptors() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return descriptors_;
}

size_t ScriptedPerRankBlockTransferEngine::submittedBatchCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return submitted_batch_count_;
}

size_t ScriptedPerRankBlockTransferEngine::submittedDescriptorCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return descriptors_.size();
}

namespace {

constexpr size_t kGroupPayloadBytes = 16;

uint8_t payloadPattern(size_t pool_id, size_t path_index) {
    return static_cast<uint8_t>(0x10 + pool_id * 0x20 + path_index);
}

void fillDeviceBlock(const DeviceBlockPoolPtr& pool, BlockIdxType block, uint8_t pattern) {
    for (const auto& buffer : pool->convertIndexToBuffer(0, block)) {
        auto view = torch::from_blob(buffer.addr,
                                     {static_cast<int64_t>(buffer.size_bytes)},
                                     torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        view.fill_(pattern);
        // Materialize once on Host so the pattern is visible before an eviction worker
        // starts a copy on a different CUDA stream.
        (void)view.cpu();
    }
}

void expectDeviceBlock(const DeviceBlockPoolPtr& pool, BlockIdxType block, uint8_t pattern) {
    for (const auto& buffer : pool->convertIndexToBuffer(0, block)) {
        auto                view = torch::from_blob(buffer.addr,
                                                    {static_cast<int64_t>(buffer.size_bytes)},
                                     torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        const torch::Tensor host = view.cpu();
        const auto*         data = host.data_ptr<uint8_t>();
        for (size_t index = 0; index < buffer.size_bytes; ++index) {
            EXPECT_EQ(data[index], pattern);
        }
    }
}

void expectBytes(const uint8_t* data, size_t bytes, uint8_t pattern) {
    ASSERT_NE(data, nullptr);
    for (size_t index = 0; index < bytes; ++index) {
        EXPECT_EQ(data[index], pattern);
    }
}

}  // namespace

namespace {

std::vector<TreeNode*> topologyPath(BlockTree& tree, const CacheKeysType& keys) {
    std::vector<TreeNode*> path;
    TreeNode*              current = tree.root();
    path.reserve(keys.size());
    for (CacheKeyType key : keys) {
        const auto child = current->children.find(key);
        if (child == current->children.end() || child->second == nullptr) {
            break;
        }
        current = child->second;
        path.push_back(current);
    }
    return path;
}

}  // namespace

FullSWAEnvironment::FullSWAEnvironment(FullSWAEnvironmentOptions options): options_(std::move(options)) {}

std::unique_ptr<FullSWAEnvironment> FullSWAEnvironment::create(const FullSWAEnvironmentOptions& options) {
    auto environment = std::unique_ptr<FullSWAEnvironment>(new FullSWAEnvironment(options));

    environment->device_pools = {
        makeDevicePool({{kGroupPayloadBytes, 0}}, options.usable_device_blocks, "p1_full_kv"),
        makeDevicePool({{kGroupPayloadBytes, 0}}, options.usable_device_blocks, "p1_full_aux"),
        makeDevicePool({{kGroupPayloadBytes, 0}}, options.usable_device_blocks, "p1_swa_kv"),
    };
    environment->host_pools = {
        makeHostPool(2 * kGroupPayloadBytes, options.usable_host_blocks),
        makeHostPool(kGroupPayloadBytes,
                     options.usable_swa_host_blocks ? options.usable_swa_host_blocks : options.usable_host_blocks),
    };
    if (options.enable_disk) {
        environment->disk_pools = {
            makeDiskPool(2 * kGroupPayloadBytes, options.usable_disk_blocks, std::make_unique<MemoryDiskBlockIO>()),
            makeDiskPool(kGroupPayloadBytes, options.usable_disk_blocks, std::make_unique<MemoryDiskBlockIO>()),
        };
    }

    auto full_policy                = defaultCacheGroupPolicy(CacheGroupType::FULL);
    full_policy.enable_prefix_reuse = true;
    auto swa_policy                 = defaultCacheGroupPolicy(CacheGroupType::SWA);
    swa_policy.enable_prefix_reuse  = true;
    swa_policy.sliding_window_size  = 2;
    environment->topology           = block_transfer_engine_test::makeTestTopology({
        block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, kGroupPayloadBytes),
        block_transfer_engine_test::makeTestGroupBase(full_policy, {0}, kGroupPayloadBytes),
        block_transfer_engine_test::makeTestGroupBase(swa_policy, {0}, kGroupPayloadBytes),
    });

    auto full =
        block_transfer_engine_test::makeTestGroupSet(0,
                                                     environment->topology,
                                                     {"group0", "group1"},
                                                     {environment->device_pools[0], environment->device_pools[1]},
                                                     environment->host_pools[0],
                                                     options.enable_disk ? environment->disk_pools[0] : nullptr);
    auto swa            = block_transfer_engine_test::makeTestGroupSet(1,
                                                            environment->topology,
                                                                       {"group2"},
                                                                       {environment->device_pools[2]},
                                                            environment->host_pools[1],
                                                            options.enable_disk ? environment->disk_pools[1] : nullptr);
    environment->groups = {full, swa};
    BlockTreeCacheConfig config;
    config.task_pool_size          = options.task_pool_size;
    config.business_queue_max_size = options.business_queue_max_size;
    config.enable_device_cache     = true;
    config.enable_host_cache       = true;
    config.enable_disk_cache       = options.enable_disk;

    environment->scripted_per_rank_transfer_engine =
        std::make_shared<ScriptedPerRankBlockTransferEngine>(environment->groups, true, options.enable_disk);

    std::vector<GroupSetPtr> cache_groups = environment->groups;
    environment->cache                    = makeBlockTreeCacheForTest(std::move(cache_groups), std::move(config));
    if (environment->cache == nullptr) {
        ADD_FAILURE() << "failed to initialize BlockTreeCache test environment";
        return nullptr;
    }
    BlockTreeCacheTestPeer::setPerRankBlockTransferEngineForTest(*environment->cache,
                                                                 environment->scripted_per_rank_transfer_engine);

    environment->keys.resize(options.path_length);
    std::iota(environment->keys.begin(), environment->keys.end(), static_cast<CacheKeyType>(100));
    environment->request_refs_released_.assign(2, true);
    return environment;
}

void FullSWAEnvironment::insertRequestPath() {
    ASSERT_TRUE(request_blocks.empty());
    request_blocks = {
        allocateDeviceBlocksForTest(*groups[0], options_.path_length),
        allocateDeviceBlocksForTest(*groups[1], options_.path_length),
    };
    ASSERT_EQ(request_blocks[0].size(), options_.path_length);
    ASSERT_EQ(request_blocks[1].size(), options_.path_length);
    request_refs_released_.assign(2, false);
    fillRequestPayloads();

    std::vector<std::vector<GroupSetResource>> resources(options_.path_length, std::vector<GroupSetResource>(2));
    for (size_t path_index = 0; path_index < options_.path_length; ++path_index) {
        resources[path_index][0].device_blocks = request_blocks[0][path_index];
        resources[path_index][1].device_blocks = request_blocks[1][path_index];
    }
    cache->insert(keys, resources, Tier::DEVICE);
}

void FullSWAEnvironment::releaseRequestRefs() {
    for (size_t group_id = 0; group_id < request_blocks.size(); ++group_id) {
        releaseRequestRefsForGroup(static_cast<int>(group_id));
    }
}

void FullSWAEnvironment::releaseRequestRefsForGroup(int group_id) {
    ASSERT_GE(group_id, 0);
    ASSERT_LT(static_cast<size_t>(group_id), request_blocks.size());
    if (request_refs_released_[static_cast<size_t>(group_id)]) {
        return;
    }
    // Requests can outlive the cache nodes that originally published their blocks.
    const auto& pools = groups[static_cast<size_t>(group_id)]->devicePools();
    for (const auto& blocks : request_blocks[static_cast<size_t>(group_id)]) {
        ASSERT_EQ(blocks.size(), pools.size());
        for (size_t member = 0; member < pools.size(); ++member) {
            pools[member]->decRef(blocks[member]);
        }
    }
    request_refs_released_[static_cast<size_t>(group_id)] = true;
}

void FullSWAEnvironment::releaseMatch(BlockTreeMatchResult& result) {
    block_tree_cache_test::releaseRequestRefsForTest(*cache, result.matched_device_resources);
    result.matched_device_resources.clear();
}

void FullSWAEnvironment::setTierWatermark(Tier tier, double ratio) {
    for (Tier candidate : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
        BlockTreeCacheTestPeer::setTierWatermarkForTest(*cache, candidate, candidate == tier ? ratio : 0.0);
    }
}

void FullSWAEnvironment::runMaintenance() {
    BlockTreeCacheTestPeer::runMaintenanceForTest(*cache);
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
}

void FullSWAEnvironment::evictAll(Tier tier) {
    setTierWatermark(tier, 0.01);
    for (size_t attempt = 0; attempt < options_.path_length * 4; ++attempt) {
        runMaintenance();
        bool source_present = false;
        for (size_t path_index = 0; path_index < options_.path_length; ++path_index) {
            for (const GroupSetResource& resource : resourcesForPathNode(path_index)) {
                source_present = source_present || resource.hasTier(tier);
            }
        }
        if (!source_present) {
            break;
        }
    }
    setTierWatermark(tier, 0.0);
}

void FullSWAEnvironment::dropAll() {
    releaseRequestRefs();
    for (Tier tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
        for (size_t attempt = 0; attempt < options_.path_length * groups.size() * 4; ++attempt) {
            if (BlockTreeCacheTestPeer::dropBlocksForTest(*cache, 1, tier) == 0) {
                break;
            }
            block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
        }
    }
    block_tree_cache_test::BlockTreeCacheTestPeer::waitForTaskPoolIdleForTest(*cache);
}

bool FullSWAEnvironment::allResourcesAtTier(Tier tier) const {
    for (size_t path_index = 0; path_index < options_.path_length; ++path_index) {
        for (const GroupSetResource& resource : resourcesForPathNode(path_index)) {
            if (!resource.hasTier(tier)) {
                return false;
            }
        }
    }
    return true;
}

std::vector<BlockIdxType> FullSWAEnvironment::blocksForDevicePool(size_t pool_id) const {
    std::vector<BlockIdxType> result;
    if (pool_id >= 3 || request_blocks.size() != 2) {
        return result;
    }
    const size_t group_id   = pool_id < 2 ? 0 : 1;
    const size_t pool_index = pool_id < 2 ? pool_id : 0;
    for (const auto& node_blocks : request_blocks[group_id]) {
        result.push_back(node_blocks[pool_index]);
    }
    return result;
}

std::vector<GroupSetResource> FullSWAEnvironment::resourcesForPathNode(size_t path_index) const {
    if (path_index >= keys.size()) {
        return {};
    }
    const std::vector<TreeNode*> path = topologyPath(*cache->tree(), keys);
    if (path_index >= path.size()) {
        return {};
    }
    return path[path_index]->group_set_resources;
}

void FullSWAEnvironment::fillRequestPayloads() {
    for (size_t pool_id = 0; pool_id < 3; ++pool_id) {
        const std::vector<BlockIdxType> blocks = blocksForDevicePool(pool_id);
        for (size_t path_index = 0; path_index < blocks.size(); ++path_index) {
            fillDeviceBlock(device_pools[pool_id], blocks[path_index], payloadPattern(pool_id, path_index));
        }
    }
}

void FullSWAEnvironment::expectPayloads() const {
    for (size_t path_index = 0; path_index < options_.path_length; ++path_index) {
        const std::vector<GroupSetResource> node_resources = resourcesForPathNode(path_index);
        ASSERT_EQ(node_resources.size(), 2u);
        for (size_t group_id = 0; group_id < node_resources.size(); ++group_id) {
            const GroupSetResource& resource = node_resources[group_id];
            if (resource.hasTier(Tier::DEVICE)) {
                const size_t device_pool_begin = group_id == 0 ? 0 : 2;
                for (size_t pool_index = 0; pool_index < resource.device_blocks.size(); ++pool_index) {
                    const size_t device_pool_id = device_pool_begin + pool_index;
                    expectDeviceBlock(device_pools[device_pool_id],
                                      resource.device_blocks[pool_index],
                                      payloadPattern(device_pool_id, path_index));
                }
            } else if (resource.hasTier(Tier::HOST)) {
                const auto   buffer            = host_pools[group_id]->blockBuffer(resource.host_block);
                const auto*  data              = static_cast<const uint8_t*>(buffer.addr);
                const size_t device_pool_begin = group_id == 0 ? 0 : 2;
                const size_t device_pool_count = group_id == 0 ? 2 : 1;
                for (size_t local = 0; local < device_pool_count; ++local) {
                    expectBytes(data + local * kGroupPayloadBytes,
                                kGroupPayloadBytes,
                                payloadPattern(device_pool_begin + local, path_index));
                }
            } else if (resource.hasTier(Tier::DISK)) {
                std::vector<uint8_t> data(disk_pools[group_id]->payloadBytes());
                ASSERT_EQ(disk_pools[group_id]->read(resource.disk_block, data.data(), data.size()), BlockIOStatus::OK);
                const size_t device_pool_begin = group_id == 0 ? 0 : 2;
                const size_t device_pool_count = group_id == 0 ? 2 : 1;
                for (size_t local = 0; local < device_pool_count; ++local) {
                    expectBytes(data.data() + local * kGroupPayloadBytes,
                                kGroupPayloadBytes,
                                payloadPattern(device_pool_begin + local, path_index));
                }
            } else {
                ADD_FAILURE() << "node " << path_index << " group " << group_id << " has no resident tier";
            }
        }
    }
}

void FullSWAEnvironment::expectPoolFreeCounts(const std::vector<size_t>& device_free,
                                              const std::vector<size_t>& host_free,
                                              const std::vector<size_t>& disk_free) const {
    ASSERT_EQ(device_free.size(), device_pools.size());
    ASSERT_EQ(host_free.size(), host_pools.size());
    ASSERT_EQ(disk_free.size(), disk_pools.size());
    for (size_t index = 0; index < device_pools.size(); ++index) {
        EXPECT_EQ(device_pools[index]->freeBlocksNum(), device_free[index]);
    }
    for (size_t index = 0; index < host_pools.size(); ++index) {
        EXPECT_EQ(host_pools[index]->freeBlocksNum(), host_free[index]);
    }
    for (size_t index = 0; index < disk_pools.size(); ++index) {
        EXPECT_EQ(disk_pools[index]->freeBlocksNum(), disk_free[index]);
    }
}

void FullSWAEnvironment::expectAllBlocksFree() const {
    EXPECT_EQ(cache->getStats().tree_node_count, 0u);
    expectPoolFreeCounts(std::vector<size_t>(device_pools.size(), options_.usable_device_blocks),
                         std::vector<size_t>{options_.usable_host_blocks,
                                             options_.usable_swa_host_blocks ? options_.usable_swa_host_blocks :
                                                                               options_.usable_host_blocks},
                         std::vector<size_t>(disk_pools.size(), options_.usable_disk_blocks));
}

}  // namespace rtp_llm::block_tree_cache_test
