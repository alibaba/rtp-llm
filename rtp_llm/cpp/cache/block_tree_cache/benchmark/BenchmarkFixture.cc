#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/AlignedHostMemory.h"
#include "rtp_llm/cpp/cache/block_tree_cache/benchmark/BenchmarkFixture.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <cuda_runtime.h>

#include "rtp_llm/cpp/cache/CacheTopology.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTree.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/benchmark/ModelProfile.h"
#include "rtp_llm/cpp/cache/block_tree_cache/benchmark/TreeWorkloadGenerator.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/FullGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/SWAGroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/CrcCopyExecutor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm::benchmark {

namespace {

constexpr size_t kPoolAlignment   = 4096;
constexpr size_t kScaleFactor     = 256;
constexpr size_t kMinScaledStride = 64;
constexpr size_t kScaledAlignment = 64;

class BenchmarkLayoutSpec final: public KVCacheSpec {
public:
    BenchmarkLayoutSpec(std::string tag, uint32_t tokens_per_block, size_t block_stride_bytes):
        KVCacheSpec(std::move(tag), tokens_per_block, tokens_per_block, 1), block_stride_bytes_(block_stride_bytes) {}

    size_t block_size() const override {
        return block_stride_bytes_;
    }
    size_t k_block_size() const override {
        return block_stride_bytes_;
    }
    size_t v_block_size() const override {
        return 0;
    }
    size_t block_size_bytes() const override {
        return block_stride_bytes_;
    }
    size_t k_block_size_bytes() const override {
        return block_stride_bytes_;
    }
    size_t v_block_size_bytes() const override {
        return 0;
    }
    DataType memoryLayoutDType() const override {
        return DataType::TYPE_UINT8;
    }
    KVCacheSpecPtr clone() const override {
        return std::make_shared<BenchmarkLayoutSpec>(*this);
    }
    std::string debugString(size_t indent = 0) const override {
        return commonDebugString(indent);
    }

private:
    size_t block_stride_bytes_;
};

size_t alignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // anonymous namespace

DeviceBlockPoolPtr BenchmarkFixture::createDevicePool(size_t             layer_stride_bytes,
                                                      size_t             layer_num,
                                                      size_t             usable_count,
                                                      const std::string& pool_name,
                                                      size_t             tokens_per_block) {
    RTP_LLM_CHECK(tokens_per_block > 0);
    const size_t physical_block_count = usable_count + 1;
    const size_t block_stride_bytes   = layer_stride_bytes * layer_num;

    auto config                       = std::make_shared<DeviceBlockPoolConfig>();
    config->pool_type                 = BlockPoolType::DEVICE;
    config->pool_name                 = pool_name;
    config->physical_block_count      = physical_block_count;
    config->use_device_malloc_backing = true;
    config->total_size_bytes          = physical_block_count * block_stride_bytes;

    MemoryLayoutConfig layout;
    layout.cache_type = KVCacheSpecType::OpaqueKV;

    layout.layer_num                  = static_cast<uint32_t>(layer_num);
    layout.block_num                  = static_cast<uint32_t>(physical_block_count);
    layout.dtype                      = TYPE_INT8;
    layout.kv_cache_offset_bytes      = 0;
    layout.kv_block_stride_bytes      = layer_stride_bytes;
    layout.kv_block_pool_size_bytes   = physical_block_count * block_stride_bytes;
    layout.block_stride_bytes         = block_stride_bytes;
    layout.total_size_bytes           = layout.kv_block_pool_size_bytes;
    layout.local_head_num_kv          = 1;
    layout.seq_size_per_block         = tokens_per_block;
    layout.kernel_blocks_per_kv_block = 1;
    config->memory_layouts.push_back(layout);

    auto pool = std::make_shared<DeviceBlockPool>(config);
    RTP_LLM_CHECK(pool->init());
    return pool;
}

std::shared_ptr<HostBlockPool> BenchmarkFixture::createHostPool(size_t             payload_bytes,
                                                                size_t             usable_count,
                                                                const std::string& pool_name,
                                                                bool               enable_crc) {
    auto config                  = std::make_shared<HostBlockPoolConfig>();
    config->pool_type            = BlockPoolType::HOST;
    config->pool_name            = pool_name;
    config->physical_block_count = usable_count + 1;
    config->payload_bytes        = payload_bytes;
    config->stride_bytes =
        alignUp(enable_crc ? CrcCopyWorkspace::encodedBytes(payload_bytes) : payload_bytes, kPoolAlignment);
    config->alignment = kPoolAlignment;

    auto pool = std::make_shared<HostBlockPool>(config);
    RTP_LLM_CHECK(pool->initBacking(allocatePinnedHostRows(*config)));
    return pool;
}

DiskBlockPoolPtr BenchmarkFixture::createDiskPool(size_t             payload_bytes,
                                                  size_t             usable_count,
                                                  const std::string& work_dir,
                                                  const std::string& pool_name,
                                                  bool               buffered_io,
                                                  bool               enable_crc) {
    const size_t stride_bytes =
        alignUp(enable_crc ? CrcCopyWorkspace::encodedBytes(payload_bytes) : payload_bytes, kPoolAlignment);

    auto config             = std::make_shared<DiskBlockPoolConfig>();
    config->pool_type       = BlockPoolType::DISK;
    config->pool_name       = pool_name;
    config->work_dir        = work_dir;
    config->local_rank      = 0;
    config->world_rank      = 0;
    config->disk_size_bytes = stride_bytes * (usable_count + 1);
    config->payload_bytes   = payload_bytes;
    config->stride_bytes    = stride_bytes;
    config->buffered_io     = buffered_io;

    auto pool = std::make_shared<DiskBlockPool>(config, nullptr);
    RTP_LLM_CHECK(pool->init());
    return pool;
}

GroupSetPtr BenchmarkFixture::createFullGroupSet(std::vector<DeviceBlockPoolPtr>      device_pools,
                                                 std::shared_ptr<HostBlockPool>       host_pool,
                                                 DiskBlockPoolPtr                     disk_pool,
                                                 size_t                               group_set_id,
                                                 std::shared_ptr<const CacheTopology> topology,
                                                 const std::vector<std::string>&      group_tags,
                                                 bool                                 enable_crc) {
    auto   group_set = std::make_shared<FullGroupSet>(device_pools, host_pool, disk_pool);
    size_t payload   = 0;
    for (const auto& tag : group_tags)
        payload += topology->blockSizeBytesForGroup(tag);
    const auto storage = enable_crc ? CrcCopyWorkspace::encodedBytes(payload) : payload;
    group_set->initialize(group_set_id,
                          std::move(topology),
                          group_tags,
                          {0, storage, alignUp(storage, kPoolAlignment), enable_crc},
                          alignUp(storage, kPoolAlignment));
    return group_set;
}

GroupSetPtr BenchmarkFixture::createSWAGroupSet(std::vector<DeviceBlockPoolPtr>      device_pools,
                                                std::shared_ptr<HostBlockPool>       host_pool,
                                                DiskBlockPoolPtr                     disk_pool,
                                                size_t                               group_set_id,
                                                std::shared_ptr<const CacheTopology> topology,
                                                const std::vector<std::string>&      group_tags,
                                                size_t                               sliding_window_size,
                                                size_t                               tokens_per_block,
                                                bool                                 enable_crc) {
    auto group_set =
        std::make_shared<SWAGroupSet>(sliding_window_size, tokens_per_block, device_pools, host_pool, disk_pool);
    size_t payload = 0;
    for (const auto& tag : group_tags)
        payload += topology->blockSizeBytesForGroup(tag);
    const auto storage = enable_crc ? CrcCopyWorkspace::encodedBytes(payload) : payload;
    group_set->initialize(group_set_id,
                          std::move(topology),
                          group_tags,
                          {0, storage, alignUp(storage, kPoolAlignment), enable_crc},
                          alignUp(storage, kPoolAlignment));
    return group_set;
}

std::shared_ptr<const CacheTopology>
BenchmarkFixture::createTopology(const std::vector<std::pair<std::string, rtp_llm::CacheGroupType>>& group_specs,
                                 const std::vector<size_t>& layer_stride_bytes_per_group,
                                 size_t                     tokens_per_block,
                                 const std::vector<size_t>& layer_counts_per_group,
                                 const std::vector<size_t>& sliding_windows) {
    RTP_LLM_CHECK(tokens_per_block > 0);
    RTP_LLM_CHECK(group_specs.size() == layer_stride_bytes_per_group.size());
    RTP_LLM_CHECK(layer_counts_per_group.empty() || layer_counts_per_group.size() == group_specs.size());
    RTP_LLM_CHECK(sliding_windows.empty() || sliding_windows.size() == group_specs.size());

    std::vector<GroupBase> groups;
    std::vector<LayerBase> layers;
    groups.reserve(group_specs.size());
    layers.reserve(group_specs.size());

    int next_layer_id = 0;
    for (size_t i = 0; i < group_specs.size(); ++i) {
        const auto& [tag, type]  = group_specs[i];
        const size_t layer_count = layer_counts_per_group.empty() ? 1 : layer_counts_per_group[i];

        GroupBase group_base;
        group_base.tag = tag;
        auto spec      = std::make_shared<BenchmarkLayoutSpec>(
            tag, static_cast<uint32_t>(tokens_per_block), layer_stride_bytes_per_group[i]);
        group_base.spec   = spec;
        group_base.policy = defaultCacheGroupPolicy(type);
        if (type == rtp_llm::CacheGroupType::SWA) {
            RTP_LLM_CHECK(!sliding_windows.empty() && sliding_windows[i] > 0);
            group_base.policy.sliding_window_size = sliding_windows[i];
        }
        group_base.block_num = 0;
        for (size_t l = 0; l < layer_count; ++l) {
            LayerBase layer;
            layer.layer_id = next_layer_id;
            layer.group_tags.push_back(tag);
            layers.push_back(std::move(layer));
            ++next_layer_id;
        }
        groups.push_back(std::move(group_base));
    }

    return CacheTopology::create(std::move(groups), std::move(layers));
}

std::unique_ptr<BlockTreeCache> BenchmarkFixture::createCache(std::vector<GroupSetPtr> group_sets,
                                                              bool                     enable_host,
                                                              bool                     enable_disk,
                                                              size_t                   task_pool_size,
                                                              double                   device_watermark_ratio,
                                                              double                   host_watermark_ratio) {
    BlockTreeCacheConfig config;
    config.enable_device_cache                = true;
    config.enable_host_cache                  = enable_host;
    config.enable_disk_cache                  = enable_disk;
    config.task_pool_size                     = static_cast<int>(task_pool_size);
    config.device_watermark                   = {1.0, 1.0};
    config.host_watermark                     = {1.0, 1.0};
    config.disk_watermark                     = {1.0, 1.0};
    if (device_watermark_ratio > 0.0) {
        config.device_watermark = {device_watermark_ratio, std::nextafter(device_watermark_ratio, 1.0)};
    }
    if (host_watermark_ratio > 0.0) {
        config.host_watermark = {host_watermark_ratio, std::nextafter(host_watermark_ratio, 1.0)};
    }

    auto cache_metrics_reporter = std::make_shared<BlockTreeCacheMetricsReporter>(nullptr);
    auto reclaimer = std::make_shared<BlockTreeReclaimer>(cache_metrics_reporter);
    auto engine                 = std::make_shared<PerRankBlockTransferEngine>(group_sets,
                                                               config.enable_disk_cache,
                                                               config.device_disk_staging_block_count,
                                                               config.max_descriptors_per_transfer_batch,
                                                               config.transfer_worker_count,
                                                               config.transfer_queue_max_size,
                                                               cache_metrics_reporter);
    auto dispatcher = std::make_unique<BlockTransferDispatcher>(engine, reclaimer);
    auto task_pool =
        std::make_unique<BlockTreeTaskPool>(config.task_pool_size, 1000, "BlockTreeCacheBenchmarkTaskPool");
    auto tree = std::make_unique<BlockTree>(group_sets);

    auto cache = std::make_unique<BlockTreeCache>(std::move(tree),
                                                  config,
                                                  nullptr,
                                                  std::move(dispatcher),
                                                  std::move(task_pool),
                                                  std::move(cache_metrics_reporter),
                                                  std::move(reclaimer));

    if (!cache->init()) {
        throw std::runtime_error("Failed to initialize BlockTreeCache");
    }
    return cache;
}

ResourceBudget BenchmarkFixture::preflightTreeResources(const ModelProfile&             profile,
                                                        const OnlineTreeWorkloadConfig& config,
                                                        int                             cuda_device,
                                                        double                          max_device_memory_fraction) {
    ResourceBudget budget;

    // Per-block payload for one flattened coordinate, matching the scaled
    // group-set pools created by TreeBenchmarkRunner.
    size_t total_payload_per_coordinate = 0;
    for (const auto& gs : profile.group_sets) {
        total_payload_per_coordinate += computeScaledPayload(gs.payload_bytes);
    }

    // Fixed pools plus the admission preparation peak: at most
    // active_token_budget / tokens_per_block logical input blocks can be held
    // by requests at once (matched prefix refs, load targets and suffix).
    const size_t preparation_peak_blocks = config.active_token_budget / config.tokens_per_block;
    const size_t device_block_count      = config.device_pool_blocks + preparation_peak_blocks;
    const size_t host_block_count        = config.host_pool_blocks;

    budget.estimated_device_bytes = static_cast<int64_t>(device_block_count * total_payload_per_coordinate);
    budget.estimated_host_bytes   = static_cast<int64_t>(host_block_count * total_payload_per_coordinate);

    const cudaError_t set_device_status = cudaSetDevice(cuda_device);
    if (set_device_status != cudaSuccess) {
        throw std::runtime_error("cudaSetDevice(" + std::to_string(cuda_device)
                                 + ") failed during Tree preflight: " + cudaGetErrorString(set_device_status));
    }
    size_t            free_bytes      = 0;
    size_t            total_bytes     = 0;
    const cudaError_t mem_info_status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (mem_info_status != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo failed during Tree preflight: "
                                 + std::string(cudaGetErrorString(mem_info_status)));
    }
    budget.raw_available_device_bytes = static_cast<int64_t>(free_bytes);
    budget.available_device_bytes = static_cast<int64_t>(static_cast<double>(free_bytes) * max_device_memory_fraction);
    // Host allocation is validated by the real pinned-memory pool. The old
    // cgroup-v1/RLIMIT_MEMLOCK/fixed-128-GiB fallback could reject healthy
    // cgroup-v2 hosts, so no synthetic host availability is reported.
    budget.available_host_or_cgroup_bytes = -1;

    budget.sufficient = true;
    if (budget.estimated_device_bytes > budget.available_device_bytes) {
        budget.sufficient = false;
    }
    return budget;
}

size_t BenchmarkFixture::computeScaledPayload(size_t original_payload) {
    return alignUp(std::max(kMinScaledStride, original_payload / kScaleFactor), kScaledAlignment);
}

}  // namespace rtp_llm::benchmark
