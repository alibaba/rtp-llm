#include "rtp_llm/cpp/distribute/context_parallel/CpManager.h"
#include "rtp_llm/cpp/distribute/context_parallel/CpStorageGeometry.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/FrozenTaskRecovery.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferCompletionForget.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferCompletionCleanup.h"
#include "rtp_llm/cpp/cache/events/KVCMPublisher.h"

#include <algorithm>
#if USING_CUDA
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#endif
#include <array>
#include <stdexcept>
#include <chrono>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <pthread.h>
#include <shared_mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/CacheTier.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/PrefillCacheHitMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/KVCMStorageBackend.h"
#include "rtp_llm/cpp/utils/RemoteCacheConfig.h"
#endif
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageCompletionAdmission.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferRequestConverter.h"
#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"
#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"
#include "rtp_llm/cpp/cache/metrics/CachePoolMetrics.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/metrics/RpcFailureMetrics.h"
#include "rtp_llm/cpp/model_rpc/BroadcastManager.h"
#include "rtp_llm/cpp/engine_base/stream/CompleteTokenIds.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

namespace rtp_llm {

class KVCacheAllocationWaitState {
public:
    std::atomic<uint64_t>   generation{0};
    std::atomic<bool>       stopped{false};
    std::mutex              mutex;
    std::condition_variable cv;
};

// Storage work never owns the KVCacheManager. Only an active page scan borrows
// it; stopping the manager invalidates that borrow before tearing down pools.
class DSparkPublicationManagerAccess {
public:
    explicit DSparkPublicationManagerAccess(const KVCacheManager* manager): manager(manager) {}
    std::shared_mutex mutex;
    const KVCacheManager* manager;
};

namespace {

size_t firstPrefillHistorySlot(const GroupBase& group, size_t end, size_t span) {
    const auto& policy = group.policy;
    if (policy.group_type != CacheGroupType::SWA || policy.sliding_window_size <= 0)
        return (end - 1) / span;
    // DSV4's non-reusable HCA scratch advances at compression boundaries. A preceding
    // SWA page is not required when the next HCA compression group starts in the terminal slot.
    if (!policy.enable_prefix_reuse) {
        const auto* state = dynamic_cast<const FixedStateCacheSpec*>(group.spec.get());
        if (state && state->state_compression_ratio > 0) {
            const size_t ratio      = state->state_compression_ratio;
            const size_t next_group = end / ratio;
            return (next_group - std::min<size_t>(next_group, state->state_overlap_groups)) * ratio / span;
        }
    }
    return (end - std::min<size_t>(end, policy.sliding_window_size)) / span;
}

using DecodeFrozenPages = std::unordered_map<DeviceBlockPool*, std::unordered_set<BlockIdxType>>;

void freezeDecodePage(DecodeFrozenPages& frozen, const DeviceBlockPoolPtr& pool, BlockIdxType block) noexcept {
    // Ordinary request/endpoint pins still own these allocations. Failure to
    // acquire native custody must not unwind and release uncovered pages.
    if (pool && pool->isAllocated(block) && frozen[pool.get()].insert(block).second)
        pool->freezeBlock(block, "Decode writer completion unknown; native FROZEN custody");
}

void freezeDecodeEndpointPages(DecodeFrozenPages& frozen,
                               const std::shared_ptr<const DecodeEndpoint>& endpoint) noexcept {
    if (!endpoint) return;
    for (const auto& [tag, pages] : endpoint->pages)
        for (const auto& page : pages)
            if (page && page->pin) freezeDecodePage(frozen, page->pool, page->block);
    for (const auto& entry : endpoint->full_prefixes) {
        for (auto segment = entry.second.get(); segment; segment = segment->previous.get())
            for (const auto& page : segment->suffix)
                freezeDecodePage(frozen, page->pool, page->block);
    }
}

void notifyAllocationChangeState(const std::shared_ptr<KVCacheAllocationWaitState>& state) {
    if (!state) {
        return;
    }
    {
        // Coordinate the predicate update with wait_for()'s unlock-and-wait
        // transition. Without this lock a notify can race between the final
        // predicate check and actually enqueueing the waiter.
        std::lock_guard<std::mutex> lock(state->mutex);
        state->generation.fetch_add(1, std::memory_order_release);
    }
    state->cv.notify_all();
}

std::string resolveKVCacheEventInstanceGroup(const std::string& event_group, const std::string& reco_group) {
    return event_group.empty() ? reco_group : event_group;
}

std::string cacheEventSpecName(int32_t block_size_tokens, const std::string& tag, bool legacy_dsv41_specs) {
    if (tag == "global_kv_1" || (legacy_dsv41_specs && tag == "hca_kv")) {
        return "F0";
    }
    if (tag == "global_kv_2" || (legacy_dsv41_specs && tag == "csa_kv")) {
        return "F1";
    }
    if (tag == "indexer_kv") {
        return "F2";
    }
    if (tag == "indexer_kv_c2") {
        return "F2C2";
    }
    return "rtp_llm_hbm_" + std::to_string(block_size_tokens) + "_" + tag;
}

RtpLLMCacheMetricsCollector collectGlobalCacheMetrics(const CoordinatorCacheManagerPtr& coordinator_manager) {
    RtpLLMCacheMetricsCollector collector;
    const BlockTreeCachePtr     block_tree_cache = coordinator_manager->blockTreeCache();
    collector.kv_cache_item_num =
        block_tree_cache ? static_cast<int64_t>(block_tree_cache->getStats().tree_node_count) : 0;
    collector.kv_cache_left_seq = static_cast<int64_t>(coordinator_manager->availableTokensNum());
    collector.mr_cost_time_ms   = coordinator_manager->getMrCostTimeMs();

    return collector;
}

void logGlobalCacheMetrics(const RtpLLMCacheMetricsCollector& collector) {
    RTP_LLM_LOG_INFO("kvc raw global: tree_node_count=%ld available_tokens=%ld",
                     static_cast<long>(collector.kv_cache_item_num),
                     static_cast<long>(collector.kv_cache_left_seq));
}

void reportPoolCacheMetrics(const kmonitor::MetricsReporterPtr& metrics_reporter,
                            const CachePoolMetrics&             pool_metrics,
                            bool                                should_log,
                            bool                                report_frozen_ref_blocks) {
    if (should_log) {
        RTP_LLM_LOG_INFO("kvc raw pool[%s/%s]: block_size_bytes=%zu total=%zu free=%zu used=%zu available=%zu "
                         "active=%zu "
                         "reserve=%zu request_ref_blocks=%zu "
                         "remote_connector_ref_blocks=%zu pd_connector_ref_blocks=%zu "
                         "block_cache_ref_blocks=%zu "
                         "load_ref_blocks=%zu eviction_ref_blocks=%zu used_ratio=%.4f%%",
                         tierName(pool_metrics.tier),
                         pool_metrics.pool_name.c_str(),
                         pool_metrics.block_size_bytes,
                         pool_metrics.total_blocks,
                         pool_metrics.free_blocks,
                         pool_metrics.used_blocks,
                         pool_metrics.available_blocks,
                         pool_metrics.active_blocks,
                         pool_metrics.reserve_blocks,
                         pool_metrics.request_ref_blocks,
                         pool_metrics.remote_connector_ref_blocks,
                         pool_metrics.pd_connector_ref_blocks,
                         pool_metrics.block_cache_ref_blocks,
                         pool_metrics.load_ref_blocks,
                         pool_metrics.eviction_ref_blocks,
                         pool_metrics.used_ratio);
    }

    RtpLLMCachePoolMetricsCollector pool_collector;
    pool_collector.block_size_bytes                  = static_cast<int64_t>(pool_metrics.block_size_bytes);
    pool_collector.free_blocks                       = static_cast<int64_t>(pool_metrics.free_blocks);
    pool_collector.used_blocks                       = static_cast<int64_t>(pool_metrics.used_blocks);
    pool_collector.available_blocks                  = static_cast<int64_t>(pool_metrics.available_blocks);
    pool_collector.active_blocks                     = static_cast<int64_t>(pool_metrics.active_blocks);
    pool_collector.total_blocks                      = static_cast<int64_t>(pool_metrics.total_blocks);
    pool_collector.reserve_blocks                    = static_cast<int64_t>(pool_metrics.reserve_blocks);
    pool_collector.request_ref_blocks                = static_cast<int64_t>(pool_metrics.request_ref_blocks);
    pool_collector.remote_connector_ref_blocks       = static_cast<int64_t>(pool_metrics.remote_connector_ref_blocks);
    pool_collector.pd_connector_ref_blocks           = static_cast<int64_t>(pool_metrics.pd_connector_ref_blocks);
    pool_collector.block_cache_ref_blocks            = static_cast<int64_t>(pool_metrics.block_cache_ref_blocks);
    pool_collector.load_ref_blocks                   = static_cast<int64_t>(pool_metrics.load_ref_blocks);
    pool_collector.eviction_ref_blocks               = static_cast<int64_t>(pool_metrics.eviction_ref_blocks);
    pool_collector.frozen_ref_blocks                 = static_cast<int64_t>(pool_metrics.frozen_ref_blocks);
    pool_collector.report_frozen_ref_blocks          = report_frozen_ref_blocks;
    pool_collector.used_ratio                        = pool_metrics.used_ratio;
    pool_collector.read_bytes                        = pool_metrics.read_bytes;
    pool_collector.write_bytes                       = pool_metrics.write_bytes;
    pool_collector.read_bandwidth_bytes_per_sec      = pool_metrics.read_bandwidth_bytes_per_sec;
    pool_collector.write_bandwidth_bytes_per_sec     = pool_metrics.write_bandwidth_bytes_per_sec;

    kmonitor::MetricsTags pool_tags("pool_name", pool_metrics.pool_name);
    pool_tags.AddTag("tier", tierName(pool_metrics.tier));
    metrics_reporter->report<RtpLLMCachePoolMetrics, RtpLLMCachePoolMetricsCollector>(&pool_tags, &pool_collector);
}

std::shared_ptr<const CacheTopology> projectTopology(const CacheTopology&       source,
                                                     const std::vector<size_t>& global_layer_ids) {
    std::vector<GroupBase> groups = source.groups();

    std::vector<LayerBase> layers;
    layers.reserve(global_layer_ids.size());
    for (size_t local_layer_id = 0; local_layer_id < global_layer_ids.size(); ++local_layer_id) {
        const auto& source_layer = source.layer(static_cast<int>(global_layer_ids[local_layer_id]));
        LayerBase   layer;
        layer.layer_id   = static_cast<int>(local_layer_id);
        layer.group_tags = source_layer.group_tags;
        layers.push_back(std::move(layer));
    }
    return CacheTopology::create(std::move(groups), std::move(layers));
}

GroupedCacheLayerLayout projectLayout(const GroupedCacheLayerLayout&       source,
                                      std::shared_ptr<const CacheTopology> target_topology,
                                      const std::vector<size_t>&           global_layer_ids) {
    RTP_LLM_CHECK_WITH_INFO(target_topology != nullptr, "cache layout projection requires a target topology");
    RTP_LLM_CHECK_WITH_INFO(target_topology->layers().size() == global_layer_ids.size(),
                            "cache layout projection topology layers=%zu mapping size=%zu",
                            target_topology->layers().size(),
                            global_layer_ids.size());

    GroupedCacheLayerLayout::GroupLayouts groups;
    for (const auto& target_group : target_topology->groups()) {
        std::vector<BlockBufferPtrInfo> layers(global_layer_ids.size());
        const auto&                     source_group = source.group(target_group.tag);
        for (int local_layer_id : target_topology->layerIdsForGroup(target_group.tag)) {
            RTP_LLM_CHECK_WITH_INFO(local_layer_id >= 0
                                        && static_cast<size_t>(local_layer_id) < global_layer_ids.size(),
                                    "cache layout projection tag=%s invalid local layer=%d",
                                    target_group.tag.c_str(),
                                    local_layer_id);
            const auto local  = static_cast<size_t>(local_layer_id);
            const auto global = global_layer_ids[local];
            if (source_group.hasLayer(global)) {
                layers[local] = source_group.at(global);
            }
        }
        groups.emplace(target_group.tag, CacheLayerLayout(std::move(layers)));
    }
    return GroupedCacheLayerLayout(std::move(target_topology), std::move(groups));
}

void reportCacheOperation(const kmonitor::MetricsReporterPtr&          metrics_reporter,
                          RtpLLMCacheOperationMetricsCollector::OpType operation_type,
                          int64_t                                      begin_time_us) {
    if (metrics_reporter == nullptr) {
        return;
    }
    RtpLLMCacheOperationMetricsCollector collector;
    collector.operation_type = operation_type;
    collector.latency_us     = currentTimeUs() - begin_time_us;
    metrics_reporter->report<RtpLLMCacheOperationMetrics, RtpLLMCacheOperationMetricsCollector>(nullptr, &collector);
}

struct DSparkPublicationWork {
    struct Row {
        DeviceBlockPoolPtr pool;
        const BlockIndicesType* blocks;
    };
    // Destroy last so the budget covers both canceled REQUEST references and
    // any endpoint pins still owned by resource after planning fails.
    std::shared_ptr<StorageCompletionAdmission> admission;
    BatchKVCacheResourcePtr resource;
    std::vector<Row> rows;
    std::shared_ptr<KVCacheAllocationWaitState> allocation_wait_state;
    kmonitor::MetricsReporterPtr metrics_reporter;
    std::atomic<bool> owns_request_pages{false};
    std::atomic<int64_t> free_latency_us{0};
    std::atomic<int> pending_free_phases{1};

    ~DSparkPublicationWork() {
        releaseRequestPages();
    }

    void recordFreePhase(int64_t elapsed_us) noexcept {
        free_latency_us.fetch_add(elapsed_us, std::memory_order_acq_rel);
        if (pending_free_phases.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const int64_t total_us = free_latency_us.load(std::memory_order_acquire);
            try {
                if (metrics_reporter != nullptr) {
                    RtpLLMCacheOperationMetricsCollector collector;
                    collector.operation_type = RtpLLMCacheOperationMetricsCollector::OpType::FREE;
                    collector.latency_us     = total_us;
                    metrics_reporter->report<RtpLLMCacheOperationMetrics, RtpLLMCacheOperationMetricsCollector>(nullptr, &collector);
                }
            } catch (...) {
                // Metrics must not interfere with retiring the detached references.
            }
        }
    }

    void releaseRequestPages() noexcept {
        if (!owns_request_pages.exchange(false)) return;
        const int64_t begin_time_us = metrics_reporter == nullptr ? 0 : currentTimeUs();
        bool capacity_grew = false;
        for (const auto& row : rows) {
            capacity_grew |= row.pool->releaseDeferredRequestReferences(*row.blocks);
        }
        if (capacity_grew) {
            notifyAllocationChangeState(allocation_wait_state);
        }
        const int64_t elapsed_us = metrics_reporter == nullptr ? 0 : (currentTimeUs() - begin_time_us);
        recordFreePhase(elapsed_us);
    }
};

}  // namespace

CpManager::CacheProjection KVCacheManager::cacheProjection(const CacheConfig& pool) const {
    return cp_manager_ ? cp_manager_->projectCache(pool) : CpManager::projectUnshardedCache(pool);
}

KVCacheManager::KVCacheManager(const CacheConfig&                 config,
                               bool                               warmup,
                               const kmonitor::MetricsReporterPtr metrics_reporter,
                               const KVCacheConfig&               kv_cache_config,
                               const ParallelismConfig&           parallelism_config,
                               const RuntimeConfig&               runtime_config,
                               const SpeculativeExecutionConfig&  sp_config,
                               const PDSepConfig&                 pd_sep_config,
                               const CacheStoreConfig& /*cache_store_config*/,
                               bool                             use_device_malloc_block_pool,
                               std::shared_ptr<const CpManager> cp_manager):
    config_(config),
    cp_manager_(std::move(cp_manager)),
    metrics_reporter_(metrics_reporter),
    kv_cache_config_(kv_cache_config),
    parallelism_config_(parallelism_config),
    runtime_config_(runtime_config),
    sp_config_(sp_config),
    pd_sep_config_(pd_sep_config),
    use_device_malloc_block_pool_(use_device_malloc_block_pool),
    warmup_(warmup),
    allocation_wait_state_(std::make_shared<KVCacheAllocationWaitState>()) {
    for (const auto& group : config_.topology().groups()) {
        RTP_LLM_CHECK_WITH_INFO(group.block_num > 0, "cache manager requires capacity-complete cache groups");
    }
    for (const auto& child : config_.mtp_sub_configs) {
        RTP_LLM_CHECK_WITH_INFO(child != nullptr, "null MTP cache configuration");
        for (const auto& group : child->topology().groups()) {
            RTP_LLM_CHECK_WITH_INFO(group.block_num > 0, "cache manager requires capacity-complete MTP cache groups");
        }
    }

    if (!cp_manager_ && CpStorageGeometry::localPageRoundRobin(parallelism_config_, false)) {
        // Direct callers may construct the pool without an engine-owned manager.
        config_.local_kv_cache_sharded = true;
        cp_manager_                    = std::make_shared<const CpManager>(parallelism_config_);
    }
    const auto projection = cacheProjection();
    (void)projection.reuseBlockTokens();
    if (!projection.isIdentity()) {
        RTP_LLM_LOG_INFO("Sharded KV cache enabled: block_size=%zu, virtual_block_size=%d",
                         config_.seq_size_per_block,
                         projection.canonicalTokenStride());
    }

    if (pd_sep_config_.role_type == RoleType::PREFILL) {
        if (PrefillCacheHitMetricsReporter::enabled()) {
            prefill_cache_hit_metrics_reporter_ = std::make_unique<PrefillCacheHitMetricsReporter>(metrics_reporter_);
        } else {
            RTP_LLM_LOG_INFO("prefill recent-cache-key metrics disabled by PREFILL_CACHE_HIT_METRIC_ENABLE");
        }
    }

    RTP_LLM_LOG_INFO("cache config: layer_num=%d, block_size=%dB, seq_size_per_block=%zu",
                     config_.layer_num,
                     config_.totalGroupBlockSizeBytes(),
                     config_.seq_size_per_block);
}

KVCacheManager::~KVCacheManager() {
    // Wait only for scans already using the allocator. Queued storage work
    // releases its own pages even after the manager can no longer be borrowed.
    if (dspark_publication_access_) {
        std::unique_lock lock(dspark_publication_access_->mutex);
        dspark_publication_access_->manager = nullptr;
    }
    // Queries, cleanup and capacity notifications must finish while the cache, RPC
    // manager and allocation wait state are still alive. Never join under a lock.
    stopFrozenTaskRecovery();
    stopMissingCleanup();
    {
        std::lock_guard<std::mutex> lock(allocation_wait_state_->mutex);
        allocation_wait_state_->stopped.store(true, std::memory_order_release);
    }
    allocation_wait_state_->cv.notify_all();
    stopMetricsReporter();
    stopCacheEventPublisher();
}

void KVCacheManager::stopMetricsReporter() {
    stop_.store(true, std::memory_order_release);
    if (metrics_reporter_thread_.joinable()) {
        metrics_reporter_thread_.join();
    }
}

// 初始化和配置相关

bool KVCacheManager::init() {
    RTP_LLM_CHECK_WITH_INFO(!coordinator_manager_ && !block_tree_cache_ && !metrics_reporter_thread_.joinable(),
                            "KVCacheManager::init called more than once");
    RTP_LLM_CHECK_WITH_INFO(config_.groupNums() > 0, "cache specs must not be empty");
    if (kv_cache_config_.block_tree_frozen_recovery_interval_ms < 0
        || kv_cache_config_.block_tree_frozen_recovery_interval_ms > std::numeric_limits<int>::max()
        || kv_cache_config_.block_tree_frozen_recovery_query_timeout_ms <= 0
        || kv_cache_config_.block_tree_frozen_recovery_query_timeout_ms > std::numeric_limits<int>::max()
        || kv_cache_config_.block_tree_frozen_force_release_timeout_ms < 0
        || kv_cache_config_.block_tree_frozen_force_release_timeout_ms > std::numeric_limits<int>::max()) {
        RTP_LLM_LOG_ERROR("invalid frozen recovery interval/query timeout; interval must be in [0, INT_MAX] "
                          "and query timeout in [1, INT_MAX], force release timeout in [0, INT_MAX]");
        return false;
    }
    if (kv_cache_config_.enable_remote_cache && kv_cache_config_.kvcm_asyncwrapper_thread_num == 0) {
        RTP_LLM_LOG_ERROR("remote cache executor thread count must be positive");
        return false;
    }

    coordinator_manager_ = std::make_shared<CoordinatorCacheManager>(config_,
                                                                     AllocationType::DEVICE,
                                                                     metrics_reporter_,
                                                                     kv_cache_config_.reserve_block_ratio,
                                                                     pd_sep_config_.role_type,
                                                                     cp_manager_);

    if (use_device_malloc_block_pool_) {
        RTP_LLM_LOG_INFO("use raw device malloc KV cache block-pool backing");
        coordinator_manager_->setUseDeviceMallocBlockPool(true);
    }

    coordinator_manager_->setSkipRemoteReusedWrite(pd_sep_config_.role_type == RoleType::PREFILL
                                                   && kv_cache_config_.kvcm_min_replica_count <= 1);
    RTP_LLM_CHECK_WITH_INFO(coordinator_manager_->init(), "CoordinatorCacheManager init failed");
    // Observe real pool capacity, including asynchronous eviction and lease release.
    const auto capacity_changed = allocationChangeCallback();
    for (const auto& pool : coordinator_manager_->groupBlockPools()) {
        pool->setCapacityChangeCallback(capacity_changed);
    }
    const bool requires_broadcast_manager = parallelism_config_.tp_size > 1 && parallelism_config_.tp_rank == 0
                                            && !runtime_config_.worker_grpc_addrs.empty();
    std::shared_ptr<BroadcastManager> broadcast_manager;
    if (requires_broadcast_manager) {
        broadcast_manager = createMultiRankBlockTransferManager();
        if (!broadcast_manager) {
            return false;
        }
    }

    std::shared_ptr<StorageBackend> storage_backend;
    if (kv_cache_config_.enable_remote_cache) {
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
        storage_backend =
            std::make_shared<KVCMStorageBackend>(config_,
                                                 kv_cache_config_,
                                                 runtime_config_,
                                                 parallelism_config_,
                                                 sp_config_,
                                                 broadcast_manager,
                                                 kv_cache_config_.enable_remote_cache && remoteCacheGdrEnabled(),
                                                 metrics_reporter_);
#else
        RTP_LLM_LOG_ERROR("remote cache was requested, but this build does not include the KVCM client");
        return false;
#endif
    }

    block_tree_cache_ = createBlockTreeCache(config_,
                                             kv_cache_config_,
                                             coordinator_manager_,
                                             parallelism_config_,
                                             std::move(storage_backend),
                                             broadcast_manager,
                                             metrics_reporter_);
    if (!block_tree_cache_) {
        RTP_LLM_LOG_ERROR("KVCacheManager::init: failed to create BlockTreeCache");
        return false;
    }
    transfer_broadcast_manager_ = std::move(broadcast_manager);
    if (parallelism_config_.tp_rank == 0) {
        completion_cleanup_ = std::make_shared<TransferCompletionCleanup>();
        block_tree_cache_->setCompletionCleanup(completion_cleanup_);
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
        if (auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend()))
            backend->setCompletionCleanup(completion_cleanup_);
#endif
    }
    coordinator_manager_->attachBlockTreeCache(block_tree_cache_);
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
    if (kv_cache_config_.enable_remote_cache && remoteCacheDecodePublicationEnabled()
        && pd_sep_config_.role_type == RoleType::DECODE && isAllocatorOwner() && sp_config_.type == SP_TYPE_DSPARK) {
        initDSparkPublicationHandoff();
    }
#endif
    initCacheEventPublisher();

    missing_cleanup_thread_ = std::thread(&KVCacheManager::missingCleanupLoop, this);

    stop_.store(false, std::memory_order_relaxed);
    metrics_reporter_thread_ = std::thread(&KVCacheManager::reportMetricsLoop, this);

    return startFrozenTaskRecovery();
}

void KVCacheManager::initDSparkPublicationHandoff() {
    // Even canceled storage tasks must be able to retire their REQUEST
    // references without allocating memory.
    for (const auto& pool : coordinator_manager_->groupBlockPools()) {
        pool->prepareDeferredRequestRelease();
    }
    dspark_publication_access_ = std::make_shared<DSparkPublicationManagerAccess>(this);
}

bool KVCacheManager::startFrozenTaskRecovery() {
    if (parallelism_config_.tp_rank != 0 || kv_cache_config_.block_tree_frozen_recovery_interval_ms == 0) {
        return true;
    }
    if (!block_tree_cache_) {
        return false;
    }
    if (frozen_task_recovery_) {
        return true;
    }
    try {
        auto recovery = std::make_unique<FrozenTaskRecovery>(
            [this] { return frozenTasks(); },
            [this](const FrozenTask::ExecutionInfo& execution, int timeout_ms) {
                return queryTransferCompletion(execution, timeout_ms);
            },
            [this](int timeout_ms, const std::function<bool()>& stopped) {
                if (completion_cleanup_) {
                    return completion_cleanup_->drain(
                        [this](const auto& target, const auto& traces, int timeout) {
                            return forgetTransferCompletion(target, traces, timeout);
                        }, timeout_ms, stopped);
                }
                return TransferCompletionCleanup::Summary{};
            },
            [this](const FrozenTask::ExecutionInfo& execution, bool forced) {
                block_tree_cache_->reportUnfreezeMetrics(execution, forced);
            },
            static_cast<int>(kv_cache_config_.block_tree_frozen_force_release_timeout_ms));
        if (!recovery->start(static_cast<int>(kv_cache_config_.block_tree_frozen_recovery_interval_ms),
                             static_cast<int>(kv_cache_config_.block_tree_frozen_recovery_query_timeout_ms))) {
            RTP_LLM_LOG_ERROR("failed to start frozen task recovery thread");
            return false;
        }
        frozen_task_recovery_ = std::move(recovery);
        return true;
    } catch (const std::exception& error) {
        RTP_LLM_LOG_ERROR("failed to initialize frozen task recovery: %s", error.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("failed to initialize frozen task recovery");
    }
    return false;
}

void KVCacheManager::stopFrozenTaskRecovery() noexcept {
    if (frozen_task_recovery_) {
        frozen_task_recovery_->stop();
        frozen_task_recovery_.reset();
    }
}

std::shared_ptr<BroadcastManager> KVCacheManager::createMultiRankBlockTransferManager() const {
    const size_t expected_worker_count = static_cast<size_t>(parallelism_config_.tp_size);
    if (runtime_config_.worker_grpc_addrs.size() != expected_worker_count) {
        RTP_LLM_LOG_ERROR("KVCacheManager: worker grpc address count mismatch, expected=%zu, actual=%zu",
                          expected_worker_count,
                          runtime_config_.worker_grpc_addrs.size());
        return nullptr;
    }

    auto broadcast_manager = std::make_shared<BroadcastManager>(runtime_config_.worker_grpc_addrs,
                                                                makeConnectFailureReporter(metrics_reporter_));
    if (!broadcast_manager->init()) {
        RTP_LLM_LOG_ERROR("KVCacheManager: failed to initialize BlockTreeCache BroadcastManager");
        return nullptr;
    }
    return broadcast_manager;
}

const CacheConfig& KVCacheManager::cacheConfig() const {
    return config_;
}

const CacheConfig& KVCacheManager::getMTPModuleCacheConfig(int mtp_module_id) const {
    RTP_LLM_CHECK_WITH_INFO(mtp_module_id >= 0 && static_cast<size_t>(mtp_module_id) < config_.mtp_sub_configs.size(),
                            "Invalid mtp_module_id: %d, must be in range [0, %zu)",
                            mtp_module_id,
                            config_.mtp_sub_configs.size());
    RTP_LLM_CHECK_WITH_INFO(
        config_.mtp_sub_configs[mtp_module_id] != nullptr, "mtp_sub_configs[%d] is null", mtp_module_id);
    return *config_.mtp_sub_configs[mtp_module_id];
}

bool KVCacheManager::supportsPrefillCheckpoints() const {
    return kv_cache_config_.enablePrefillPreciseReuse() && isAllocatorOwner() && block_tree_cache_
           && cacheProjection().supportsPrecisePrefixReuse();
}

std::shared_ptr<const PrefillDeviceCheckpoint> KVCacheManager::matchPrefillResume(const MallocInfo& request,
                                                                                  size_t            canonical_prefix,
                                                                                  bool allow_pending_parent,
                                                                                  bool device_only) const {
    if (!supportsPrefillCheckpoints() || !block_tree_cache_->isDeviceCacheEnabled() || !request.enable_cache_lookup
        || !request.reuse_cache || !request.complete_token_ids || !request.batch_kv_cache_resource
        || request.batch_kv_cache_resource->batchSize() != 1)
        return {};
    auto&        runtime  = *request.batch_kv_cache_resource;
    const auto   geometry = cacheProjection();
    const size_t stride   = geometry.canonicalTokenStride();
    if (!stride || canonical_prefix % stride)
        return {};
    auto&       ids    = *request.complete_token_ids;
    const auto& keys   = runtime.cacheKeys(0);
    const auto  tokens = ids.completeTokenIdsVec(0);
    if (canonical_prefix >= tokens.size())
        return {};
    auto path = geometry.prefixKeys(keys, canonical_prefix);
    if (path.size() != canonical_prefix / stride)
        return {};
    const auto& tags = config_.groupTags();
    auto        source = block_tree_cache_->matchPrefillCheckpoint(
        path,
        tokens,
        stride,
        tags,
        [&](size_t end, CacheKeyType key) {
            return end <= static_cast<size_t>(config_.maxPrefixReuseTokens(ids.seqLength()))
                   && ids.isValidPrefillEndpoint(end) && ids.isValidReuseLength(end, config_.cache_min_replay_tokens)
                   && key
                          == cacheKeyAtEndpoint(
                              ids, tokens, keys, end, config_.seq_size_per_block, config_.cache_key_hash_seed);
        },
        allow_pending_parent,
        device_only);
    if (!source)
        return {};
    // The terminal tag set alone does not prove that all fixed-window rows preceding G are present.
    size_t history_index = 0;
    for (const auto& tag : tags) {
        const auto& policy = config_.group(tag).policy;
        if (policy.group_type != CacheGroupType::SWA || policy.sliding_window_size <= 0)
            continue;
        const size_t end   = source->endpoint;
        const size_t span  = geometry.groupLogicalPageTokens(tag);
        const size_t first = firstPrefillHistorySlot(config_.group(tag), end, span);
        for (size_t slot = first; slot < (end - 1) / span; ++slot) {
            if (history_index == source->history_pages.size())
                return {};
            const auto& [stored_slot, page] = source->history_pages[history_index++];
            if (stored_slot != slot || page.tag != tag || !page.available())
                return {};
        }
    }
    if (history_index != source->history_pages.size())
        return {};
    return source;
}

std::shared_ptr<const PrefillDeviceCheckpoint>
KVCacheManager::bindPrefillResume(BatchKVCacheResource&                               runtime,
                                  const std::weak_ptr<const PrefillDeviceCheckpoint>& candidate,
                                  std::vector<TaggedBlockIdPair>&                     copies) const {
    if (candidate.expired())
        return {};
    return bindRestoredPrefillResume(runtime, block_tree_cache_->pinPrefillCheckpoint(candidate), copies);
}

std::shared_ptr<const PrefillDeviceCheckpoint>
KVCacheManager::bindRestoredPrefillResume(BatchKVCacheResource&                          runtime,
                                          std::shared_ptr<const PrefillDeviceCheckpoint> source,
                                          std::vector<TaggedBlockIdPair>&                copies) const {
    if (!source)
        return {};
    const auto geometry = cacheProjection();
    // Reserve all replacements before changing the parent match. A failed group leaves the canonical
    // page tables and their request references intact. An exclusively owned destination needs no extra allocation.
    std::vector<std::pair<size_t, PrefillDeviceCheckpoint::Page>> replacements;
    std::vector<TaggedBlockIdPair>                                mappings;
    const size_t count = source->pages.size() + source->history_pages.size();
    replacements.reserve(count);
    mappings.reserve(count);
    auto prepare = [&](const PrefillDeviceCheckpoint::Page& page, size_t slot) {
        if (!page.pool || !page.in_tree || isNullBlockIdx(page.id))
            return false;
        const auto& blocks = runtime.blocks(0, page.tag);
        if (slot >= blocks.size())
            return false;
        auto dst = blocks[slot];
        if (isNullBlockIdx(dst) || !page.pool->isExclusiveRequestBlock(dst)) {
            auto block = page.pool->malloc();
            if (!block)
                return false;
            replacements.emplace_back(slot, PrefillDeviceCheckpoint::Page(page.tag, *block, page.pool));
            dst = *block;
        }
        mappings.push_back({page.tag, page.id, dst});
        return true;
    };
    for (const auto& page : source->pages) {
        if (!prepare(page, (source->endpoint - 1) / geometry.groupLogicalPageTokens(page.tag)))
            return {};
    }
    for (const auto& [slot, page] : source->history_pages) {
        if (!prepare(page, slot))
            return {};
    }
    for (auto& [slot, replacement] : replacements) {
        auto&      ids      = runtime.mutableBlockIds(0, replacement.tag);
        const auto previous = ids.blocks()[slot];
        ids.setAt(slot, replacement.id);
        if (!isNullBlockIdx(previous))
            replacement.pool->decRef(previous);
        replacement.pool.reset();  // The page table now owns this request reference.
    }
    copies = std::move(mappings);
    return source;
}

std::shared_ptr<PrefillDeviceCheckpoint>
KVCacheManager::preparePrefillCheckpoint(const PrefillEndpointCandidates& candidates,
                                         const CompleteTokenIds&          tokens,
                                         const BatchKVCacheResource&      runtime,
                                         size_t                           prefix,
                                         size_t                           end) {
    if (!isAllocatorOwner() || !block_tree_cache_ || !block_tree_cache_->isDeviceCacheEnabled() || !coordinator_manager_
        || runtime.batchSize() != 1 || prefix >= end || end > candidates.original_tokens.size()) {
        return {};
    }
    const auto   geometry      = cacheProjection();
    const size_t stride        = geometry.canonicalTokenStride();
    const size_t canonical_end = (end - 1) / stride * stride;
    auto         checkpoint    = std::make_shared<PrefillDeviceCheckpoint>();
    checkpoint->endpoint       = end;
    checkpoint->key            = cacheKeyAtEndpoint(tokens,
                                         candidates.original_tokens,
                                         candidates.original_keys,
                                         end,
                                         cacheConfig().seq_size_per_block,
                                         cacheConfig().cache_key_hash_seed);
    checkpoint->canonical_path = geometry.routeCacheKeys(candidates.original_keys);
    if (checkpoint->canonical_path.size() < canonical_end / stride)
        return {};
    checkpoint->canonical_path.resize(canonical_end / stride);
    checkpoint->edge_tokens.assign(candidates.original_tokens.begin() + canonical_end,
                                   candidates.original_tokens.begin() + end);
    const auto groups = coordinator_manager_->cacheGroups();
    checkpoint->pages.reserve(groups.size());
    for (const auto& group : groups) {
        auto         tag           = group->tag();
        const size_t span          = geometry.groupLogicalPageTokens(tag);
        const size_t slot          = (end - 1) / span;
        const auto&  blocks        = runtime.blocks(0, tag);
        const bool   needs_history = prefix > slot * span;
        if (needs_history && (slot >= blocks.size() || isNullBlockIdx(blocks[slot]))) {
            return {};
        }
        auto pool  = group->blockPool();
        auto block = pool->malloc();
        if (!block) {
            return {};
        }
        checkpoint->pages.emplace_back(tag, *block, pool);
        const auto& policy = config_.group(tag).policy;
        if (policy.group_type == CacheGroupType::SWA && policy.sliding_window_size > 0) {
            const size_t first = firstPrefillHistorySlot(config_.group(tag), end, span);
            for (size_t i = first; i < slot; ++i) {
                if (i >= blocks.size() || isNullBlockIdx(blocks[i]))
                    return {};
                checkpoint->history_pages.emplace_back(i, PrefillDeviceCheckpoint::Page(tag, blocks[i], pool));
            }
        }
        if (needs_history) {
            checkpoint->history_copies.push_back({group->tag(), blocks[slot], *block});
        }
    }
    return checkpoint;
}

std::optional<PrefillEndpointCandidates> KVCacheManager::identifyPrefillEndpoints(const MallocInfo& request) const {
    if (!supportsPrefillCheckpoints()) {
        return std::nullopt;
    }

    auto&                     tokens = *request.complete_token_ids;
    PrefillEndpointCandidates candidates;
    candidates.original_tokens = tokens.completeTokenIdsVec(0);
    candidates.original_keys   = request.batch_kv_cache_resource->cacheKeys(0);
    const size_t length        = candidates.original_tokens.size();
    const size_t canonical     = cacheProjection().reuseBlockTokens();
    const auto   eligible      = [&](size_t end) { return end % canonical != 0 && tokens.isValidPrefillEndpoint(end); };

    // Terminal and fork endpoints have priority over segment matches at the same position.
    if (kv_cache_config_.enable_prefill_partial_tail_reuse && eligible(length)) {
        candidates.token_ends.push_back(length);
    }
    if (kv_cache_config_.enable_prefill_common_prefix_recovery) {
        candidates.prefix_probe_token_count = length;
        const auto fork =
            coordinator_manager_->probePrefix(tokens, candidates.original_keys, candidates.original_tokens)
                .farthest_fork;
        if (fork && *fork < length && eligible(*fork)) {
            candidates.token_ends.push_back(*fork);
        }
    }

    std::set<size_t> segment_ends;
    const auto       collect = [&](const std::vector<std::vector<int>>& rules, bool after) {
        for (const auto& rule : rules) {
            if (rule.empty() || rule.size() > length) {
                continue;
            }
            for (size_t start = 0; start <= length - rule.size(); ++start) {
                const size_t end = after ? start + rule.size() : start;
                if (std::equal(rule.begin(), rule.end(), candidates.original_tokens.begin() + start) && eligible(end)) {
                    segment_ends.insert(end);
                }
            }
        }
    };
    collect(kv_cache_config_.prefill_segment_before, false);
    collect(kv_cache_config_.prefill_segment_after, true);
    for (size_t end : candidates.token_ends) {
        segment_ends.erase(end);
    }
    candidates.token_ends.insert(candidates.token_ends.end(), segment_ends.begin(), segment_ends.end());
    return candidates;
}

// 显存管理和缓存分配
MallocResult KVCacheManager::malloc(const MallocInfo&                                    malloc_info,
                                    const CoordinatorCacheManager::PrefillMatchObserver& on_prefill_match) {
    RTP_LLM_PROFILE_FUNCTION();
    const int64_t malloc_begin_time_us = currentTimeUs();
    RTP_LLM_CHECK(malloc_info.batch_kv_cache_resource && malloc_info.complete_token_ids);

    const int  seq_size_per_block = config_.seq_size_per_block;
    const bool is_first_malloc    = !malloc_info.batch_kv_cache_resource->curBlocksNum();
    // A first malloc that failed with MallocStatus::RETRYABLE_RESOURCE_EXHAUSTED leaves the stream
    // WAITING and re-enters here having allocated nothing, so curBlocksNum() is still zero and
    // is_first_malloc is still true. Recomputing the keys is wasted work, and reporting the
    // prefill-cache-hit metric again would double-count the request. cacheKeysInitialized() is the
    // discriminator rather than hasCacheKeys(): it is cleared by resetBatchSize() /
    // resetAndReturnOldResources(), so a batch reshape between attempts correctly forces a recompute
    // even though the surviving batch rows still hold keys. Only the attempt that actually
    // initialises the keys owns the metric.
    const bool keys_already_initialized = malloc_info.batch_kv_cache_resource->cacheKeysInitialized();
    bool       keys_initialized_now     = false;
    if (is_first_malloc) {
        if (!keys_already_initialized) {
            initCacheKeys(malloc_info.batch_kv_cache_resource,
                          malloc_info.complete_token_ids,
                          seq_size_per_block,
                          config_.cache_key_hash_seed);
            keys_initialized_now = true;
        }
    } else {
        updateCacheKeys(malloc_info.batch_kv_cache_resource,
                        malloc_info.complete_token_ids,
                        seq_size_per_block,
                        config_.cache_key_hash_seed);
    }
    reportPrefillCacheHitMetrics(malloc_info, keys_initialized_now);

    MallocResult  result             = coordinator_manager_->malloc(malloc_info, on_prefill_match);
    const int64_t malloc_end_time_us = currentTimeUs();
    result.malloc_begin_time_us      = malloc_begin_time_us;
    if (result.load_attempted) {
        result.load_prepare_latency_us = std::max<int64_t>(malloc_end_time_us - result.match_end_time_us, 0);
    }
    reportCacheOperation(metrics_reporter_, RtpLLMCacheOperationMetricsCollector::OpType::MALLOC, malloc_begin_time_us);
    return result;
}

// is_first_malloc is passed as "this call is the one that initialised the cache keys", which is the
// first malloc minus its retries. Retried init-mallocs must not re-report, or the hit rate is
// double-counted for every request that waited on cache pressure.
void KVCacheManager::reportPrefillCacheHitMetrics(const MallocInfo& malloc_info, bool is_first_malloc) {
    if (!is_first_malloc || !prefill_cache_hit_metrics_reporter_ || !malloc_info.batch_kv_cache_resource
        || !malloc_info.complete_token_ids) {
        return;
    }
    prefill_cache_hit_metrics_reporter_->record(*malloc_info.batch_kv_cache_resource,
                                                cacheProjection(),
                                                malloc_info.request_id,
                                                malloc_info.complete_token_ids->seqLength());
}

void KVCacheManager::free(const FreeInfo& free_info) {
    RTP_LLM_PROFILE_FUNCTION();
    const int64_t begin_time_us = metrics_reporter_ == nullptr ? 0 : currentTimeUs();
    RTP_LLM_CHECK(free_info.batch_kv_cache_resource && free_info.complete_token_ids);
    coordinator_manager_->free(free_info);
    reportCacheOperation(metrics_reporter_, RtpLLMCacheOperationMetricsCollector::OpType::FREE, begin_time_us);
}

bool KVCacheManager::abortPendingLoad(const std::shared_ptr<AsyncContext>& context) {
    return coordinator_manager_ != nullptr && coordinator_manager_->abortPendingLoad(context);
}

bool KVCacheManager::detachSharedBlocksForRecompute(const BatchKVCacheResourcePtr& resource,
                                                    int                            device_ready_reuse_length) {
    return coordinator_manager_->detachSharedBlocksForRecompute(resource, device_ready_reuse_length);
}

uint64_t KVCacheManager::allocationGeneration() const {
    return allocation_wait_state_->generation.load(std::memory_order_acquire);
}

bool KVCacheManager::waitForAllocationChange(uint64_t observed_generation,
                                             int64_t  timeout_ms,
                                             int64_t  minimum_wait_ms) {
    const auto                   state = allocation_wait_state_;
    std::unique_lock<std::mutex> lock(state->mutex);
    const auto backoff_ms = std::min(std::max<int64_t>(minimum_wait_ms, 0), std::max<int64_t>(timeout_ms, 0));
    if (backoff_ms > 0) {
        // A failed match can release its own temporary prefix pins. That advances
        // generation without making the unavailable suffix any easier to allocate.
        // Bound repeated self-wakeups without discarding genuine release events.
        state->cv.wait_for(lock, std::chrono::milliseconds(backoff_ms), [state] {
            return state->stopped.load(std::memory_order_acquire);
        });
    }
    if (timeout_ms > backoff_ms) {
        state->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms - backoff_ms), [state, observed_generation] {
            return state->stopped.load(std::memory_order_acquire)
                   || state->generation.load(std::memory_order_acquire) != observed_generation;
        });
    }
    return state->generation.load(std::memory_order_acquire) != observed_generation;
}

void KVCacheManager::setPdCapacityChangeCallback(std::weak_ptr<const std::function<void()>> callback) {
    for (const auto& pool : coordinator_manager_->groupBlockPools()) {
        pool->setPdCapacityChangeCallback(callback);
    }
}

std::function<void()> KVCacheManager::allocationChangeCallback() const {
    std::weak_ptr<KVCacheAllocationWaitState> weak_state = allocation_wait_state_;
    return [weak_state]() {
        if (const auto state = weak_state.lock()) {
            notifyAllocationChangeState(state);
        }
    };
}

std::shared_ptr<PDLoadDestinationHold>
KVCacheManager::holdPDLoadDestination(const GroupBlockIds& rows, const PDLoadDestinationBlocks& targets) const {
    if (!isAllocatorOwner() || !coordinator_manager_) {
        return nullptr;
    }
    const auto& pools = coordinator_manager_->groupBlockPools();
    const auto& tags  = config_.groupTags();
    if (tags.empty() || pools.size() != tags.size() || rows.size() != tags.size()) {
        return nullptr;
    }

    auto hold                               = std::make_shared<PDLoadDestinationHold>();
    hold->block_ids_snapshot_.tag_to_index_ = rows.tag_to_index_;
    hold->block_ids_snapshot_.rows_.resize(rows.size());

    // Main/MTP and multiple ranks may write different regions on the same
    // physical page. Pin once per pool and page, while retaining the group tags
    // workers use to validate their load plans.
    std::unordered_map<DeviceBlockPoolPtr, std::unordered_set<BlockIdxType>> pages;
    size_t                                                                   matched_tags = 0;
    for (size_t group = 0; group < tags.size(); ++group) {
        const auto& tag = tags[group];
        if (!pools[group] || !rows.tag_to_index_.count(tag)) {
            return nullptr;
        }
        std::unordered_set<BlockIdxType> selected;
        const auto                       it = targets.find(tag);
        if (it != targets.end()) {
            ++matched_tags;
            selected.insert(it->second.begin(), it->second.end());
            selected.erase(NULL_BLOCK_IDX);
        }

        const auto& original = rows.blockIds(tag);
        const auto& ids      = original.blocks();
        if (ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return nullptr;
        }
        std::unordered_set<BlockIdxType> found;
        std::vector<int32_t>             positions;
        for (size_t pos = 0; pos < ids.size(); ++pos) {
            if (selected.count(ids[pos])) {
                found.insert(ids[pos]);
                positions.push_back(static_cast<int32_t>(pos));
            }
        }
        if (found.size() != selected.size()) {
            return nullptr;  // The selector named a physical page outside this request's row.
        }
        if (!positions.empty()) {
            auto& pool_pages = pages[pools[group]];
            pool_pages.insert(found.begin(), found.end());
            hold->protected_positions_.emplace(tag, std::move(positions));
        }
        auto snapshot = std::make_shared<BlockIds>(original.kernelBlocksPerKvBlock());
        snapshot->assign(original.blocks());
        hold->block_ids_snapshot_.rows_[rows.tag_to_index_.at(tag)] = std::move(snapshot);
    }
    if (matched_tags != targets.size()) {
        return nullptr;
    }
    hold->pools_.reserve(pages.size());
    for (const auto& [pool, ids] : pages) {
        if (ids.empty()) {
            continue;
        }
        hold->pools_.push_back({pool, {}});
        auto& pins = hold->pools_.back().pins;
        pins.reserve(ids.size());
        for (const auto id : ids) {
            auto pin = pool->tryPinForPDLoad(id);
            if (!pin) {
                return nullptr;
            }
            pins.push_back(std::move(pin));
        }
    }
    return hold;
}

bool KVCacheManager::freezeUnknownDecodeWriter(const BatchKVCacheResource& resource) const noexcept {
    if (!isAllocatorOwner() || !coordinator_manager_) return false;
    DecodeFrozenPages frozen;
    const auto& pools = coordinator_manager_->groupBlockPools();
    const auto& tags = config_.groupTags();
    for (size_t group = 0; group < tags.size() && group < pools.size(); ++group) {
        const auto& pool = pools[group];
        if (!pool) continue;
        for (int batch = 0; batch < resource.batchSize(); ++batch) {
            for (auto block : resource.blocks(batch, tags[group])) {
                // Own a frozen reference even if another operation already
                // froze this page: its later recovery must not hide our hold.
                freezeDecodePage(frozen, pool, block);
            }
        }
    }
    // Endpoint STATE/SWA pages may have left the current table. Their ordinary
    // connector pins must also be replaceable by native frozen references.
    freezeDecodeEndpointPages(frozen, resource.decode_endpoint);
    for (const auto& endpoint : resource.decode_provisional_endpoints)
        freezeDecodeEndpointPages(frozen, endpoint);
    return true;
}

size_t KVCacheManager::decodePublicationUnit(bool allow_linear) const {
    const auto& cp = parallelism_config_.prefill_cp_config;
    const bool cp_sharded = cp.kv_cache_sharded && cp.prefill_cp_size > 1;
    size_t unit = config_.seq_size_per_block * (cp.kv_cache_sharded ? cp.prefill_cp_size : 1);
    for (const auto& group : config_.topology().groups()) {
        if (!group.policy.enable_prefix_reuse || group.policy.group_type == CacheGroupType::FULL) continue;
        if (group.policy.group_type == CacheGroupType::LINEAR
            && (!allow_linear || cp_sharded || group.seqSizePerBlock() != config_.seq_size_per_block)) {
            return 0;
        }
        const auto span = group.seqSizePerBlock();
        const auto multiplier = span / std::gcd(unit, span);
        if (!unit || multiplier > std::numeric_limits<size_t>::max() / unit) return 0;
        unit *= multiplier;
    }
    return unit;
}

std::shared_ptr<const DecodeEndpoint> KVCacheManager::retainDecodeEndpoint(
    const torch::Tensor& physical_ids, const std::vector<std::string>& tags, size_t row, size_t end,
    const std::shared_ptr<const DecodeEndpoint>& previous, bool defer_writer_wait,
    const torch::Tensor& writer_kernel_ids) const {
    if (!physical_ids.defined() || physical_ids.dim() != 3 || !physical_ids.is_cpu() || physical_ids.scalar_type() != torch::kInt32
        || row >= static_cast<size_t>(physical_ids.size(1))
        || tags.size() != static_cast<size_t>(physical_ids.size(0))) return {};
    const bool exact_writer_row = writer_kernel_ids.defined();
    if (exact_writer_row && (!writer_kernel_ids.is_cpu() || writer_kernel_ids.scalar_type() != torch::kInt32
        || writer_kernel_ids.dim() != 3 || writer_kernel_ids.size(0) != physical_ids.size(0)
        || writer_kernel_ids.size(1) != physical_ids.size(1))) return {};
    return retainDecodeEndpointPages(end, previous, [&](const std::string& tag) {
        const auto it = std::find(tags.begin(), tags.end(), tag);
        const auto input = it == tags.end() ? torch::Tensor{} :
            physical_ids.select(0, it - tags.begin()).select(0, row);
        const auto kernel = exact_writer_row && it != tags.end() ?
            writer_kernel_ids.select(0, it - tags.begin()).select(0, row) : torch::Tensor{};
        return [input, kernel, exact_writer_row](size_t slot, bool full) -> BlockIdxType {
            if (!input.defined() || !input.numel()
                || ((full || exact_writer_row) && slot >= static_cast<size_t>(input.numel()))) {
                return NULL_BLOCK_IDX;
            }
            const auto source = input.accessor<int32_t, 1>()[slot % input.numel()];
            // These native STATE/SWA pages have identical physical and kernel IDs.
            // A missing column must never wrap to a page from an earlier endpoint.
            if (exact_writer_row && !full
                && (slot >= static_cast<size_t>(kernel.numel()) || kernel.accessor<int32_t, 1>()[slot] != source)) {
                return NULL_BLOCK_IDX;
            }
            return source;
        };
    }, defer_writer_wait, /*share_full_prefix=*/exact_writer_row);
}

std::shared_ptr<const DecodeEndpoint> KVCacheManager::retainDecodeEndpoint(
    const BatchKVCacheResource& resource, size_t end,
    const std::shared_ptr<const DecodeEndpoint>& previous) const {
    if (resource.batchSize() != 1) return {};
    return retainDecodeEndpointPages(end, previous, [&](const std::string& tag) {
        const auto* blocks = &resource.blocks(0, tag);
        return [blocks](size_t slot, bool) -> BlockIdxType {
            // Host BlockIds retain logical positions: removed old SWA slots
            // become NULL, not a compact ring that may wrap to a newer page.
            if (slot >= blocks->size()) return NULL_BLOCK_IDX;
            return (*blocks)[slot];
        };
    }, /*defer_writer_wait=*/true);
}

template<typename ReadGroup>
std::shared_ptr<const DecodeEndpoint> KVCacheManager::retainDecodeEndpointPages(
    size_t end, const std::shared_ptr<const DecodeEndpoint>& previous,
    ReadGroup&& read_group, bool defer_writer_wait, bool share_full_prefix,
    const std::unordered_map<std::string, std::vector<size_t>>* release_state_slots) const {
    // Decode owns the native pages locally; the existing D->P projection
    // performs the actual target-CP slicing at publication time.
    if (decode_capture_stopped_.load() || !isAllocatorOwner() || !coordinator_manager_ || !end) return {};
    const bool release_snapshot = release_state_slots != nullptr;
    const auto unit = decodePublicationUnit(/*allow_linear=*/release_snapshot);
    if (!unit || end % unit) return {};
    auto endpoint = std::make_shared<DecodeEndpoint>();
    endpoint->end = end;
    endpoint->release_snapshot = release_snapshot;
    const auto& pools = coordinator_manager_->groupBlockPools();
    const size_t canonical = config_.seq_size_per_block *
        (parallelism_config_.prefill_cp_config.kv_cache_sharded ? parallelism_config_.prefill_cp_config.prefill_cp_size : 1);
    for (size_t group_id = 0; group_id < config_.groupTags().size(); ++group_id) {
        const auto& tag = config_.groupTags()[group_id];
        const auto& group = config_.topology().group(tag);
        if (!group.policy.enable_prefix_reuse) continue;
        if (group.policy.group_type != CacheGroupType::FULL && group.policy.group_type != CacheGroupType::SWA
            && !(release_snapshot && group.policy.group_type == CacheGroupType::LINEAR))
            throw std::runtime_error("DSV4.1 endpoint requires native FULL/SWA pages");
        if (group_id >= pools.size()) return {};
        const auto& pool = pools[group_id];
        if (!pool || pool->where() != MemoryType::MEMORY_GPU) return {};
        const size_t count = end / group.seqSizePerBlock();
        if (!count) return {};
        const bool full = group.policy.group_type == CacheGroupType::FULL;
        const size_t first = full ? 0 : count - std::min(count, group.reuseBlockCount(end / canonical));
        const auto* selected_slots = release_state_slots && !full ? &release_state_slots->at(tag) : nullptr;
        if (share_full_prefix) {
            const size_t bytes = pool->blockSizeBytes();
            const size_t retained = selected_slots ? selected_slots->size() : count - first;
            if (bytes && retained > (std::numeric_limits<size_t>::max() - endpoint->retained_page_bytes) / bytes)
                return {};
            endpoint->retained_page_bytes += retained * bytes;
        }
        auto source_at = read_group(tag);
        auto pin = [&](BlockIdxType block) -> std::shared_ptr<const DecodeEndpoint::PageHold> {
            auto hold = std::make_shared<DecodeEndpoint::PageHold>();
            hold->pool = pool;
            hold->block = block;
            hold->pin = pool->tryPinForRemotePublication(block);
            if (!hold->pin) return {};
            return hold;
        };
        if (share_full_prefix && full) {
            auto segment = std::make_shared<DecodeEndpoint::FullPrefix>();
            if (previous && previous->end <= end) {
                const auto prior = previous->full_prefixes.find(tag);
                if (prior != previous->full_prefixes.end()) {
                    segment->previous = prior->second;
                    segment->first = previous->end / group.seqSizePerBlock();
                }
            }
            // Share continuously held allocations only when the current
            // writer names the same pages at those absolute slots.
            for (auto prefix = segment->previous.get(); prefix; prefix = prefix->previous.get()) {
                bool matches = true;
                for (size_t i = 0; i < prefix->suffix.size(); ++i) {
                    const auto& held = prefix->suffix[i];
                    if (held->pool.get() != pool.get() || source_at(prefix->first + i, true) != held->block) {
                        matches = false;
                        break;
                    }
                }
                if (!matches) {
                    segment->previous.reset();
                    segment->first = 0;
                    break;
                }
            }
            segment->suffix.reserve(count - segment->first);
            for (size_t slot = segment->first; slot < count; ++slot) {
                const auto source = source_at(slot, true);
                if (isNullBlockIdx(source)) return {};
                auto held = pin(source);
                if (!held) return {};
                segment->suffix.push_back(std::move(held));
            }
            endpoint->full_prefixes.emplace(tag, std::move(segment));
            continue;
        }
        auto& blocks = endpoint->blocks[tag]; blocks.assign(count, NULL_BLOCK_IDX);
        auto& holds = endpoint->pages[tag];
        if (selected_slots) {
            holds.reserve(selected_slots->size());
            for (size_t slot : *selected_slots) {
                const auto source = source_at(slot, false);
                if (isNullBlockIdx(source)) return {};
                auto held = pin(source);
                if (!held) return {};
                blocks.at(slot) = source;
                holds.push_back(std::move(held));
            }
            continue;
        }
        holds.reserve(count - first);
        const DecodeEndpoint::PageHolds* prior = nullptr;
        if (group.policy.group_type == CacheGroupType::FULL && previous && previous->end <= end) {
            const auto found = previous->pages.find(tag);
            if (found != previous->pages.end()) prior = &found->second;
        }
        for (size_t slot = first; slot < count; ++slot) {
            const auto source = source_at(slot, group.policy.group_type == CacheGroupType::FULL);
            if (isNullBlockIdx(source)) return {};
            const auto* held = prior && slot < prior->size() ? (*prior)[slot].get() : nullptr;
            if (held && held->pool.get() == pool.get() && held->block == source
                && held->pin && held->pin.get() == pool.get() && held->pin.get_deleter().block == source) {
                // This exact page's live connector pin already proves allocation.
                holds.push_back((*prior)[slot]); // Share this FULL page, never the old endpoint's owner.
            } else {
                auto held = pin(source);
                if (!held) return {};
                holds.push_back(std::move(held));
            }
            blocks[slot] = source; // Actual DSV4.1 STATE/SWA use position-based pages, not LINEAR accept swaps.
        }
    }
    try {
#if USING_CUDA
        // Production speculative captures remain pending until specUpdate,
        // after the original final draft_event host wait. Other callers keep
        // the synchronous capture contract; pin alone is not readiness.
        if (!defer_writer_wait)
            check_cuda_value(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
#endif
    } catch (...) {
#if USING_CUDA
        if (cudaDeviceSynchronize() != cudaSuccess) {
            // Keep the original device-health stop. Native frozen references
            // protect every actual page after this temporary endpoint unwinds.
            decode_capture_stopped_.store(true);
            DecodeFrozenPages frozen;
            freezeDecodeEndpointPages(frozen, endpoint);
        }
#endif
        throw;
    }
    RTP_LLM_LOG_DEBUG("DSV41_NATIVE_ENDPOINT H=%zu state_copies=0 source=original_pages writer_wait_deferred=%d",
                      end, static_cast<int>(defer_writer_wait));
    return endpoint;
}

std::shared_ptr<const DecodeEndpoint> KVCacheManager::retainReleasedDSparkPages(
    const BatchKVCacheResource& resource, std::shared_ptr<StorageCompletionAdmission>* admission) const {
    const auto unit = resource.dspark_decode_publication_unit;
    const auto& tags = config_.groupTags();
    if (!unit || unit != decodePublicationUnit(/*allow_linear=*/true) || !coordinator_manager_
        || resource.batchSize() != 1 || resource.dspark_release_provenance_lost) return {};
    if (admission && !coordinator_manager_->canStartDecodePublication(resource)) return {};

    const auto source_at = [&](size_t group, size_t slot) -> BlockIdxType {
        const auto row = resource.groupBlockIds(0, tags[group]);
        if (!row || slot >= row->blocksNum()) return NULL_BLOCK_IDX;
        const auto block = row->blocks()[slot];
        return block > 0 ? block : NULL_BLOCK_IDX;
    };

    const size_t latest = resource.dspark_release_computed_end.value_or(0) / unit * unit;
    size_t end = latest;
    const size_t canonical = config_.seq_size_per_block * (parallelism_config_.prefill_cp_config.kv_cache_sharded
        ? parallelism_config_.prefill_cp_config.prefill_cp_size : 1);
    std::unordered_map<std::string, std::vector<size_t>> state_slots;
    std::vector<std::unordered_map<BlockIdxType, size_t>> last_slot(tags.size());
    for (size_t group = 0; group < tags.size(); ++group) {
        const auto& spec = config_.topology().group(tags[group]);
        if (!spec.policy.enable_prefix_reuse) continue;
        if (spec.policy.group_type == CacheGroupType::FULL) {
            const auto span = spec.seqSizePerBlock();
            size_t complete = 0;
            while (complete < end / span && !isNullBlockIdx(source_at(group, complete))) ++complete;
            end = std::min(end, complete * span / unit * unit);
        } else if (spec.policy.group_type == CacheGroupType::SWA
                   || spec.policy.group_type == CacheGroupType::LINEAR) {
            state_slots.try_emplace(tags[group]);
            const auto row = resource.groupBlockIds(0, tags[group]);
            if (row) {
                for (size_t slot = 0; slot < row->blocksNum(); ++slot) {
                    const auto block = row->blocks()[slot];
                    if (block > 0) last_slot[group][block] = slot;
                }
            }
        } else {
            return {};
        }
    }
    if (!end || !canonical || end <= resource.dspark_decode_start) return {};

    // A clipped prefix before the newly computed decode span does not prove a
    // source checkpoint. Publish state only for the terminal aligned checkpoint.
    if (end == latest) {
        std::vector<std::pair<size_t, size_t>> candidate;
        bool complete = true;
        const size_t count = end / canonical;
        for (size_t group = 0; group < tags.size() && complete; ++group) {
            const auto& tag = tags[group];
            if (!state_slots.count(tag)) continue;
            const auto& spec = config_.topology().group(tag);
            const bool is_linear = spec.policy.group_type == CacheGroupType::LINEAR;
            if (is_linear && resource.dspark_release_stop_clipped) {
                complete = false;
                break;
            }
            const auto span = spec.seqSizePerBlock();
            const size_t required = std::min(count, spec.reuseBlockCount(count));
            const auto backfills = resource.dspark_state_backfills.find(tag);
            for (size_t key = count - required; key < count; ++key) {
                const size_t checkpoint = (key + 1) * canonical;
                if (checkpoint % span) {
                    complete = false;
                    break;
                }
                const size_t slot = checkpoint / span - 1;
                const auto block = source_at(group, slot);
                const auto latest_slot = last_slot[group].find(block);
                if (isNullBlockIdx(block) || latest_slot == last_slot[group].end() || latest_slot->second != slot) {
                    complete = false;
                    break;
                }
                const size_t window = !is_linear && spec.policy.sliding_window_size > 0
                    ? std::min(span, static_cast<size_t>(spec.policy.sliding_window_size)) : span;
                const bool requires_handoff = is_linear
                    ? resource.dspark_decode_start > 0
                    : checkpoint - window < resource.dspark_decode_start;
                if (requires_handoff) {
                    const auto handoff = resource.prefillComputedEnd();
                    if (!handoff || static_cast<size_t>(*handoff) < resource.dspark_decode_start) {
                        complete = false;
                        break;
                    }
                }
                if (backfills != resource.dspark_state_backfills.end()) {
                    const auto replacement = backfills->second.find(slot);
                    if (replacement != backfills->second.end() && replacement->second > checkpoint - window) {
                        complete = false;
                        break;
                    }
                }
                candidate.emplace_back(group, slot);
            }
        }
        if (complete)
            for (const auto& [group, slot] : candidate) state_slots.at(tags[group]).push_back(slot);
    }
    for (auto& [tag, slots] : state_slots) {
        std::sort(slots.begin(), slots.end());
        slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    }

    std::shared_ptr<StorageCompletionAdmission> reservation;
    if (admission) {
        if (!coordinator_manager_->canStartDecodePublication(resource)) return {};
        reservation = *admission;
        if (!reservation) {
            size_t bytes = 0;
            const auto& pools = coordinator_manager_->groupBlockPools();
            for (size_t group = 0; group < tags.size(); ++group) {
                const auto& spec = config_.topology().group(tags[group]);
                if (!spec.policy.enable_prefix_reuse) continue;
                const auto& pool = pools.at(group);
                if (!pool || pool->where() != MemoryType::MEMORY_GPU) return {};
                const auto count = spec.policy.group_type == CacheGroupType::FULL ? end / spec.seqSizePerBlock()
                    : state_slots.at(tags[group]).size();
                const auto size = pool->blockSizeBytes();
                if (size && count > (std::numeric_limits<size_t>::max() - bytes) / size) return {};
                bytes += count * size;
            }
            reservation = coordinator_manager_->reserveDecodePublication(bytes);
            if (!reservation) {
                RTP_LLM_LOG_DEBUG("DTOP_GPU release admission=rejected retained_bytes=%zu", bytes);
                return {};
            }
        }
    }
    auto endpoint = retainDecodeEndpointPages(end, {}, [&](const std::string& tag) {
        const auto group = std::distance(tags.begin(), std::find(tags.begin(), tags.end(), tag));
        return [&, group](size_t slot, bool) { return source_at(group, slot); };
    }, /*defer_writer_wait=*/true, /*share_full_prefix=*/true, &state_slots);
    if (endpoint && admission) *admission = std::move(reservation);
    return endpoint;
}

bool KVCacheManager::tryDeferDSparkPublication(const FreeInfo& free_info, bool append_only) {
    auto& source = *free_info.batch_kv_cache_resource;
    const auto computed_end = source.dspark_release_computed_end.value_or(0);
    const auto unit = source.dspark_decode_publication_unit;
    if (!dspark_publication_access_ || !unit || source.batchSize() != 1
        || computed_end / unit <= source.dspark_decode_start / unit
        || source.dspark_release_provenance_lost) {
        return false;
    }
    const auto aligned_end = computed_end / unit * unit;
    if (const auto& handoff = source.prefillComputedEnd();
        handoff && *handoff >= 0 && static_cast<size_t>(*handoff) <= computed_end
        && aligned_end <= static_cast<size_t>(*handoff)) {
        return false;
    }
    const auto backend = block_tree_cache_->storageBackend();
    if (!backend || !backend->canStartDecodePublication(source)) return false;

    // Charge only prefix-reusable pools retained for publication planning;
    // release non-reusable pools (e.g., decoder_swa_kv) immediately once queued.
    size_t queued_bytes = 0;
    const auto& tags = config_.groupTags();
    const auto& pools = coordinator_manager_->groupBlockPools();
    auto work = std::make_shared<DSparkPublicationWork>();
    work->rows.reserve(tags.size());
    std::vector<size_t> non_reusable_groups;
    non_reusable_groups.reserve(tags.size());
    for (size_t group = 0; group < tags.size(); ++group) {
        const auto& spec = config_.topology().group(tags[group]);
        const auto& row = source.blocks(0, tags[group]);
        if (!spec.policy.enable_prefix_reuse) {
            if (!row.empty()) {
                non_reusable_groups.push_back(group);
            }
            continue;
        }
        work->rows.push_back({pools[group], &row});
        const auto bytes = pools[group]->blockSizeBytes();
        if (bytes && row.size() > (std::numeric_limits<size_t>::max() - queued_bytes) / bytes) return false;
        queued_bytes += row.size() * bytes;
    }
    if (work->rows.empty()) return false;
    work->admission = backend->reserveDecodePublication(queued_bytes);
    if (!work->admission) {
        RTP_LLM_LOG_DEBUG("DTOP_GPU preparation admission=rejected queued_bytes=%zu", queued_bytes);
        return false;
    }

    // CompleteTokenIds belongs to the live stream. Freeze only the CPU keys
    // and move the remaining request references as-is.
    auto keys = std::make_shared<const CacheKeysType>(buildDecodePublicationKeys(
        *free_info.complete_token_ids, config_.seq_size_per_block, computed_end, config_.cache_key_hash_seed,
        append_only ? &source : nullptr));
    work->resource = std::make_shared<BatchKVCacheResource>();
    work->resource->resetBatchSize(1);
    work->resource->initGroups(config_.topologyPtr());
    work->allocation_wait_state = allocation_wait_state_;
    work->metrics_reporter = metrics_reporter_;

    auto& detached = *work->resource;
    struct ImmediateRow {
        size_t group;
        BlockIds* detached_ids;
        BlockIds extracted;
    };
    std::vector<ImmediateRow> immediate_rows;
    immediate_rows.reserve(non_reusable_groups.size());
    for (size_t group : non_reusable_groups) {
        auto& src_ids = source.cacheResource(0).mutableBlockIds(tags[group]);
        immediate_rows.push_back({group, &src_ids, BlockIds(src_ids.kernelBlocksPerKvBlock())});
    }
    work->pending_free_phases.store(immediate_rows.empty() ? 1 : 2, std::memory_order_relaxed);
    work->owns_request_pages.store(true);
    source.swap(detached);
    for (auto& imm : immediate_rows) {
        std::swap(*imm.detached_ids, imm.extracted);
    }
    block_tree_cache_detail::ScopeRollback restore([&] {
        work->owns_request_pages.store(false);
        work->pending_free_phases.store(0, std::memory_order_relaxed);
        for (auto& imm : immediate_rows) {
            std::swap(*imm.detached_ids, imm.extracted);
        }
        source.swap(detached);
    });
    const bool queued = backend->enqueueCompletedDecode(
        detached, computed_end,
        [access = dspark_publication_access_, work, keys = std::move(keys),
         queued_bytes]() -> std::shared_ptr<const BatchKVCacheResource> {
            block_tree_cache_detail::ScopeRollback release([&] { work->releaseRequestPages(); });
            RTP_LLM_PROFILE_SCOPE("cache.dspark.prepare_publication");
            auto& resource = *work->resource;
            std::shared_ptr<const DecodeEndpoint> endpoint;
            {
                std::shared_lock lock(access->mutex);
                if (!access->manager) return {};
                resource.dspark_release_admission = work->admission;
                endpoint = access->manager->retainReleasedDSparkPages(
                    resource, &resource.dspark_release_admission);
            }
            if (!endpoint) return {};
            if (endpoint->retained_page_bytes > queued_bytes) {
                RTP_LLM_LOG_ERROR("DSpark publication pinned more bytes than its preparation reservation");
                return {};
            }
            const auto pinned_bytes = endpoint->retained_page_bytes;
            resource.decode_endpoint = std::move(endpoint);
            resource.decode_publication_keys = keys;
            // Keep only the pinned endpoint for planning and I/O in this same
            // storage job. Return the rest before reducing the shared budget.
            release.run();
            work->admission->reduceTo(pinned_bytes);
            return work->resource;
        });
    if (queued) restore.dismiss();
    if (queued && !immediate_rows.empty()) {
        const int64_t begin_time_us = metrics_reporter_ == nullptr ? 0 : currentTimeUs();
        bool capacity_grew = false;
        for (const auto& imm : immediate_rows) {
            capacity_grew |= pools[imm.group]->releaseDeferredRequestReferences(imm.extracted.blocks());
        }
        if (capacity_grew) {
            notifyAllocationChangeState(allocation_wait_state_);
        }
        const int64_t elapsed_us = metrics_reporter_ == nullptr ? 0 : (currentTimeUs() - begin_time_us);
        work->recordFreePhase(elapsed_us);
    }
    return queued;
}

bool KVCacheManager::captureCompletedDecode(const BatchKVCacheResource& resource,
                                            size_t                      computed_end,
                                            bool                        finished) const {
    return coordinator_manager_ && coordinator_manager_->captureCompletedDecode(resource, computed_end, finished);
}

void KVCacheManager::insertIntoCache(const InsertInfo& insert_info, size_t& resident_prefix_length) {
    RTP_LLM_PROFILE_FUNCTION();
    const int64_t begin_time_us = metrics_reporter_ == nullptr ? 0 : currentTimeUs();
    dropLastPartialBlock(insert_info.batch_kv_cache_resource);
    coordinator_manager_->insertIntoCache(insert_info, resident_prefix_length);
    reportCacheOperation(metrics_reporter_, RtpLLMCacheOperationMetricsCollector::OpType::INSERT, begin_time_us);
}

int KVCacheManager::singleBatchNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                                          int                            seq_len,
                                          int                            reserve_step) const {
    RTP_LLM_CHECK_WITH_INFO(coordinator_manager_ != nullptr,
                            "singleBatchNeedBlocks called before KVCacheManager initialized");
    return coordinator_manager_->singleBatchNeedBlocks(batch_kv_cache_resource, seq_len, reserve_step);
}

int KVCacheManager::estimatePeakNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                                           int                            seq_len,
                                           int                            common_seq_len,
                                           int                            remaining_tokens,
                                           int                            reserve_step,
                                           bool                           enable_reuse_cache,
                                           int                            target_batch_size) const {
    return coordinator_manager_->estimateBatchPeakNeedBlocks(batch_kv_cache_resource,
                                                             seq_len,
                                                             common_seq_len,
                                                             remaining_tokens,
                                                             reserve_step,
                                                             enable_reuse_cache,
                                                             target_batch_size);
}

// 块操作相关

void KVCacheManager::blockCopy(int src_block_index, int dest_block_index) {
    return coordinator_manager_->blockCopy(src_block_index, dest_block_index);
}

void KVCacheManager::blockBatchCopy(const std::vector<BlockIdPair>& copy_mapping) {
    return coordinator_manager_->blockBatchCopy(copy_mapping);
}

void KVCacheManager::blockBatchCopy(const torch::Tensor& copy_mapping) {
    return coordinator_manager_->blockBatchCopy(copy_mapping);
}

void KVCacheManager::blockBatchCopy(const BlockIdPair* copy_mapping_begin, const BlockIdPair* copy_mapping_end) {
    return coordinator_manager_->blockBatchCopy(copy_mapping_begin, copy_mapping_end);
}

void KVCacheManager::blockBatchCopyByGroup(const std::vector<TaggedBlockIdPair>& copy_mapping) {
    return coordinator_manager_->blockBatchCopyByGroup(copy_mapping);
}

void KVCacheManager::blockBatchCopyForForward(const torch::Tensor&            copy_mapping,
                                              const std::vector<std::string>& group_tags) {
    coordinator_manager_->blockBatchCopyForForward(copy_mapping, group_tags);
}

bool KVCacheManager::updateKVBlock(const BatchKVCacheResourcePtr&  batch_kv_cache_resource,
                                   const std::vector<int>&         block_src_batch,
                                   bool                            copy_last_block,
                                   std::vector<TaggedBlockIdPair>& block_update_mapping) {
    RTP_LLM_PROFILE_FUNCTION();
    const bool updated = coordinator_manager_->updateKVBlock(
        batch_kv_cache_resource, block_src_batch, copy_last_block, block_update_mapping);
    return updated;
}

// 地址转换和缓冲区访问

BlockAddrInfo KVCacheManager::convertIndexToAddr(int block_index, int layer_id) const {
    return coordinator_manager_->convertIndexToAddr(layer_id, block_index);
}

std::vector<BlockInfo> KVCacheManager::convertIndexToBuffer(int block_index, int layer_id) const {
    return coordinator_manager_->convertIndexToBuffer(layer_id, block_index);
}

std::vector<BlockInfo>
KVCacheManager::convertIndexToBuffer(int block_index, int layer_id, int partition_count, int partition_id) const {
    return coordinator_manager_->convertIndexToBuffer(layer_id, block_index, partition_count, partition_id);
}

BlockAddrInfo KVCacheManager::convertIndexToAddr(int layer_id, const std::string& group_tag, int block_id) const {
    return coordinator_manager_->convertIndexToAddr(layer_id, group_tag, block_id);
}

std::vector<BlockInfo>
KVCacheManager::convertIndexToBuffer(int layer_id, const std::string& group_tag, int block_id) const {
    return coordinator_manager_->convertIndexToBuffer(layer_id, group_tag, block_id);
}

std::vector<BlockInfo> KVCacheManager::convertIndexToBuffer(
    int layer_id, const std::string& group_tag, int block_id, int partition_count, int partition_id) const {
    return coordinator_manager_->convertIndexToBuffer(layer_id, group_tag, block_id, partition_count, partition_id);
}

GroupedCacheLayerLayout KVCacheManager::allLayerCacheBase() const {
    return coordinator_manager_->allLayerCacheBase();
}

GroupedCacheLayerLayout KVCacheManager::getMainModelGroupedCacheLayerLayout() const {
    const auto          all_layout = coordinator_manager_->allLayerCacheBase();
    std::vector<size_t> global_layer_ids(config_.layer_num);
    std::iota(global_layer_ids.begin(), global_layer_ids.end(), 0);
    auto main_topology = projectTopology(all_layout.topology(), global_layer_ids);
    return projectLayout(all_layout, std::move(main_topology), global_layer_ids);
}

GroupedCacheLayerLayout KVCacheManager::getMTPModuleGroupedCacheLayerLayout(int mtp_module_id) const {
    RTP_LLM_CHECK_WITH_INFO(mtp_module_id >= 0 && static_cast<size_t>(mtp_module_id) < config_.mtp_sub_configs.size(),
                            "Invalid mtp_module_id: %d, must be in range [0, %zu)",
                            mtp_module_id,
                            config_.mtp_sub_configs.size());

    const auto& mtp_sub_config = config_.mtp_sub_configs[mtp_module_id];
    RTP_LLM_CHECK_WITH_INFO(mtp_sub_config != nullptr, "mtp_sub_configs[%d] is null", mtp_module_id);
    const uint32_t      mtp_layer_num = mtp_sub_config->layer_num;
    std::vector<size_t> global_layer_ids;
    global_layer_ids.reserve(mtp_layer_num);
    for (uint32_t local_layer_id = 0; local_layer_id < mtp_layer_num; ++local_layer_id) {
        const auto global_layer_id = CacheConfig::mtpGlobalLayerId(
            config_.layer_num, mtp_module_id, mtp_layer_num, static_cast<int>(local_layer_id));
        RTP_LLM_CHECK_WITH_INFO(global_layer_id != std::numeric_limits<uint32_t>::max(),
                                "invalid MTP global layer: main=%u module=%d module_layers=%u local=%u",
                                config_.layer_num,
                                mtp_module_id,
                                mtp_layer_num,
                                local_layer_id);
        global_layer_ids.push_back(global_layer_id);
    }
    return projectLayout(coordinator_manager_->allLayerCacheBase(), mtp_sub_config->topologyPtr(), global_layer_ids);
}

// 资源统计和信息查询

size_t KVCacheManager::freeBlocksNum() const {
    return coordinator_manager_->freeBlocksNum();
}

size_t KVCacheManager::availableBlocksNum() const {
    return coordinator_manager_->availableBlocksNum();
}

size_t KVCacheManager::reserveBlocksNum() const {
    return coordinator_manager_->reserveBlocksNum();
}

size_t KVCacheManager::availableTokensNum() const {
    return coordinator_manager_->availableTokensNum();
}

size_t KVCacheManager::totalBlocksNum() const {
    return coordinator_manager_->totalBlocksNum();
}

size_t KVCacheManager::maxAvailableTokensNum() const {
    return coordinator_manager_->maxAvailableTokensNum();
}

KVCacheInfo KVCacheManager::getKVCacheInfo(int64_t latest_version, bool need_cache_keys) const {
    KVCacheInfo info;
    info.version = latest_version;

    if (!coordinator_manager_) {
        RTP_LLM_LOG_ERROR("getKVCacheInfo called before KVCacheManager initialized");
        return info;
    }

    if (need_cache_keys && block_tree_cache_) {
        BlockTreeKeySnapshot snapshot = block_tree_cache_->getKeySnapshot(latest_version);
        info.version                  = snapshot.version;
        info.cached_keys              = std::move(snapshot.keys);
    }

    const size_t block_size_tokens = cacheProjection().canonicalTokenStride();

    const auto capacity     = coordinator_manager_->tokenCapacity(block_size_tokens);
    info.block_size         = block_size_tokens;
    info.total_kv_cache     = capacity.total_tokens;
    info.available_kv_cache = capacity.available_tokens;

    return info;
}

// 系统资源管理

void KVCacheManager::regUserMr(size_t model_id, std::shared_ptr<CacheStore> cache_store) {
    coordinator_manager_->regUserMr(model_id, std::move(cache_store));
}

void KVCacheManager::setCacheStore(std::shared_ptr<CacheStore> cache_store) {
    std::lock_guard<std::mutex> lock(cache_store_mutex_);
    cache_store_ = std::move(cache_store);
}

std::shared_ptr<CacheStore> KVCacheManager::getCacheStore() const {
    std::lock_guard<std::mutex> lock(cache_store_mutex_);
    return cache_store_;
}

// PD separation: increment KV cache reference count
std::shared_ptr<KVCacheResource>
KVCacheManager::incrKVCacheRef(const KVCacheResource& resource, const CacheKeysType& cache_keys, bool is_connector) {
    return coordinator_manager_->incrKVCacheRef(resource, cache_keys, is_connector);
}

std::vector<std::shared_ptr<FrozenTask>> KVCacheManager::frozenTasks() const {
    if (!block_tree_cache_) {
        return {};
    }
    auto tasks = block_tree_cache_->frozenTasks();
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
    auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend());
    if (backend) {
        const auto remote_tasks = backend->frozenTasks();
        tasks.insert(tasks.end(), remote_tasks.begin(), remote_tasks.end());
    }
#endif
    return tasks;
}

TransferTaskRegistry::State KVCacheManager::localTransferCompletion(
    const TransferExecutionTrace& trace_id,
    [[maybe_unused]] std::chrono::steady_clock::time_point completion_deadline) const {
    if (!validTransferExecutionTrace(trace_id) || !block_tree_cache_) {
        return TransferTaskRegistry::State::UNKNOWN;
    }
    if (const auto* transfer_trace = std::get_if<uint64_t>(&trace_id)) {
        return block_tree_cache_->localTransferCompletion(*transfer_trace);
    }
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
    auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend());
    if (backend) {
        return backend->queryReadCompletion(std::get<std::string>(trace_id), completion_deadline);
    }
#endif
    return TransferTaskRegistry::State::UNKNOWN;
}

TransferTaskRegistry::ForgetResult
KVCacheManager::localForgetTransferCompletion(const TransferExecutionTrace& trace_id, bool force) const {
    using Result = TransferTaskRegistry::ForgetResult;
    if (!validTransferExecutionTrace(trace_id)) {
        RTP_LLM_LOG_WARNING("completion forget requires a nonempty execution trace");
        return Result::INVALID;
    }
    if (!block_tree_cache_)
        return Result::FAILED;
    if (const auto* trace = std::get_if<uint64_t>(&trace_id))
        return block_tree_cache_->forgetLocalTransferCompletion(*trace, force);
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
    auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend());
    if (backend)
        return backend->forgetReadCompletion(std::get<std::string>(trace_id), force);
#endif
    return Result::FAILED;
}

TransferCompletionForgetResult
KVCacheManager::forgetTransferCompletion(const TransferCompletionTarget& target,
                                        const std::vector<TransferExecutionTrace>& traces, int timeout_ms) const {
    return TransferCompletionForget(transfer_broadcast_manager_,
                                    [this](const TransferExecutionTrace& trace, bool force) {
                                        return localForgetTransferCompletion(trace, force);
                                    }).forget(target, traces, timeout_ms);
}

TransferCompletionQueryResult KVCacheManager::queryTransferCompletion(const FrozenTask::ExecutionInfo& execution,
                                                                    int timeout_ms) const {
    return TransferCompletionQuery(transfer_broadcast_manager_,
                                   [this](const TransferExecutionTrace& trace_id) {
                                       return localTransferCompletion(trace_id);
                                   })
        .query(execution, timeout_ms);
}

bool KVCacheManager::executeFunction(const FunctionRequestPB& request,
                                     FunctionResponsePB& response,
                                     std::chrono::steady_clock::time_point completion_deadline) {
    if (request.has_completion_forget()) {
        auto* forget_response = response.mutable_completion_forget();
        forget_response->Clear();
        forget_response->set_rank(static_cast<uint32_t>(parallelism_config_.tp_rank));
        const auto& forget = request.completion_forget();
        const auto& keys = forget.keys();
        if (static_cast<size_t>(keys.size()) > kTransferCompletionForgetBatchSize) {
            RTP_LLM_LOG_WARNING("completion forget batch exceeds limit: %d", keys.size());
            return false;
        }
        for (const auto& key : keys) {
            auto* entry = forget_response->add_entries();
            entry->mutable_key()->CopyFrom(key);
            auto result = TransferTaskRegistry::ForgetResult::INVALID;
            switch (key.trace_case()) {
                case TransferCompletionKeyPB::kTransferTraceId:
                    result = localForgetTransferCompletion(TransferExecutionTrace{key.transfer_trace_id()}, forget.transfer_released());
                    break;
                case TransferCompletionKeyPB::kKvcmTraceId:
                    result = localForgetTransferCompletion(TransferExecutionTrace{key.kvcm_trace_id()},
                                                           forget.kvcm_read_released());
                    break;
                default:
                    RTP_LLM_LOG_WARNING("completion forget key has no trace namespace");
                    break;
            }
            switch (result) {
                case TransferTaskRegistry::ForgetResult::DONE:
                    entry->set_status(TRANSFER_FORGET_DONE);
                    break;
                case TransferTaskRegistry::ForgetResult::RUNNING:
                    entry->set_status(TRANSFER_FORGET_RUNNING);
                    break;
                case TransferTaskRegistry::ForgetResult::INVALID:
                    entry->set_status(TRANSFER_FORGET_INVALID);
                    break;
                default:
                    entry->set_status(TRANSFER_FORGET_FAILED);
                    break;
            }
        }
        return true;
    }
    if (request.has_completion_query()) {
        auto* query_response = response.mutable_completion_query();
        query_response->Clear();
        query_response->set_rank(static_cast<uint32_t>(parallelism_config_.tp_rank));
        for (const auto& key : request.completion_query().keys()) {
            auto* entry = query_response->add_entries();
            entry->mutable_key()->CopyFrom(key);
            auto state = TransferTaskRegistry::State::UNKNOWN;
            switch (key.trace_case()) {
                case TransferCompletionKeyPB::kTransferTraceId:
                    state = localTransferCompletion(TransferExecutionTrace{key.transfer_trace_id()});
                    break;
                case TransferCompletionKeyPB::kKvcmTraceId:
                    state = localTransferCompletion(TransferExecutionTrace{key.kvcm_trace_id()}, completion_deadline);
                    break;
                default:
                    break;
            }
            switch (state) {
                case TransferTaskRegistry::State::REJECTED:
                    entry->set_state(TRANSFER_COMPLETION_UNKNOWN);
                    entry->set_admission_closed(true);
                    break;
                case TransferTaskRegistry::State::RUNNING:
                    entry->set_state(TRANSFER_COMPLETION_RUNNING);
                    break;
                case TransferTaskRegistry::State::BUFFER_SAFE:
                    entry->set_state(TRANSFER_COMPLETION_BUFFER_SAFE);
                    break;
                default:
                    entry->set_state(TRANSFER_COMPLETION_UNKNOWN);
                    break;
            }
        }
        return true;
    }
    if (request.has_remote_request()) {
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
        if (!block_tree_cache_) {
            RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: block tree cache is not initialized");
            return false;
        }
        auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend());
        if (!backend) {
            RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: KVCM storage backend is not initialized");
            return false;
        }
        const auto& remote_request = request.remote_request();
        const bool  success        = backend->execute(remote_request, *response.mutable_remote_response());
        if (remote_request.op() == REMOTE_OPERATION_READ || remote_request.op() == REMOTE_OPERATION_WRITE) {
            // A handled transfer failure is carried in remote_response so the
            // coordinator can distinguish failure from timeout. Keep the RPC
            // successful long enough to deliver that payload to rank 0.
            return true;
        }
        return success;
#else
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: KVCM support is not compiled in");
        return false;
#endif
    }
    if (!request.has_mem_request()) {
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: unsupported request type");
        return false;
    }
    RTP_LLM_LOG_DEBUG("transfer_lifecycle event=rpc_execute_enter trace=%lu request=%ld rank=%ld timeout_ms=%ld",
                      request.mem_request().transfer_trace_id(), request.mem_request().transfer_request_id(),
                      parallelism_config_.tp_rank, request.mem_request().timeout_ms());
    if (!block_tree_cache_) {
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: block tree cache is not initialized");
        return false;
    }

    MemoryOperationResponsePB* memory_response = response.mutable_mem_response();
    memory_response->set_code(MemoryOperationResponsePB::INVALID_REQUEST);
    memory_response->set_buffer_safe(false);
    memory_response->mutable_error_info()->set_error_code(static_cast<int64_t>(ErrorCode::INVALID_PARAMS));
    memory_response->mutable_error_info()->set_error_message("invalid grouped transfer request");
    memory_response->clear_block_errors();
    for (int i = 0; i < request.mem_request().copy_items_size(); ++i) {
        memory_response->add_block_errors(MemoryOperationResponsePB::INVALID_REQUEST);
    }
    if (request.mem_request().transfer_trace_id() == 0) {
        memory_response->set_buffer_safe(true);
        memory_response->mutable_error_info()->set_error_message("transfer execution trace ID is required");
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: missing transfer execution trace ID");
        return true;
    }
    std::vector<TransferDescriptor> descriptors;
    if (!BlockTransferRequestConverter::decodeTransfer(
            request.mem_request(), descriptors, block_tree_cache_->transferGroupSets())) {
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: invalid grouped transfer request");
        return true;
    }

    const int64_t timeout_ms = request.mem_request().timeout_ms();
    if (timeout_ms > std::numeric_limits<int>::max()) {
        memory_response->mutable_error_info()->set_error_message("transfer timeout exceeds supported range");
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: transfer timeout exceeds supported range");
        return true;
    }
    const auto timeout =
        timeout_ms > 0 ? std::chrono::milliseconds(timeout_ms) : BlockTreeTaskPool::kDefaultQueueWaitTimeout;
    TransferTask transfer_task(descriptors,
                               timeout,
                               request.mem_request().has_transfer_request_id() ?
                                   std::optional<int64_t>(request.mem_request().transfer_request_id()) :
                                   std::nullopt);
    transfer_task.setTraceId(request.mem_request().transfer_trace_id());
    transfer_task.setWorkflow(request.mem_request().transfer_workflow_id(), request.mem_request().transfer_parent_id());
    const auto status = block_tree_cache_->executeTransfer(std::move(transfer_task));
    BlockTransferRequestConverter::encodeTransferResult(*memory_response, status);
    RTP_LLM_LOG_DEBUG("transfer_lifecycle event=rpc_execute_exit trace=%lu rank=%ld code=%ld buffer_safe=%d",
                      request.mem_request().transfer_trace_id(), parallelism_config_.tp_rank,
                      static_cast<int64_t>(status.status.code()), status.buffer_safe);
    if (!status.ok()) {
        RTP_LLM_LOG_WARNING("KVCacheManager::executeFunction: grouped transfer failed");
        return true;
    }
    return true;
}

void KVCacheManager::initCacheEventPublisher(std::shared_ptr<KVCacheEventReporter> reporter) {
    try {
        const auto& publisher_type = kv_cache_config_.kv_cache_event_publisher_type;
        if (warmup_ || parallelism_config_.pp_size != 1 || parallelism_config_.tp_rank != 0 || !block_tree_cache_) {
            return;
        }

        KVCacheEventPublisherConfig publisher_config;
        publisher_config.manager_endpoint     = kv_cache_config_.kv_cache_event_manager_endpoint;
        publisher_config.snapshot_interval_ms = kv_cache_config_.kv_cache_event_snapshot_interval_ms;
        publisher_config.enable_vipserver     = kv_cache_config_.kvcm_enable_vipserver;
        publisher_config.vipserver_domain     = kv_cache_config_.kvcm_vipserver_domain;
        publisher_config.server_address       = kv_cache_config_.kvcm_server_address;
        std::optional<KVCacheEventPublisherContext> control_context;
        std::optional<bool>                         control_merge_full_specs;
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
        if (const auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend())) {
            if (const auto control = backend->controlConfig()) {
                control_context.emplace();
                control_merge_full_specs                   = control->merge_full_specs;
                control_context->instance_group            = control->instance_group;
                control_context->instance_id               = control->instance_id;
                control_context->register_instance_request = control->register_instance_request;
                publisher_config.enable_vipserver          = control->enable_vipserver;
                publisher_config.vipserver_domain          = control->vipserver_domain;
                publisher_config.server_addresses          = control->addresses;
            }
        }
#endif
        bool publish_cache_events = publisher_type == "kvcm";
        if (!publisher_type.empty() && publisher_type != "none" && !publish_cache_events) {
            RTP_LLM_LOG_WARNING("unknown HBM event publisher type=%s; cache events disabled", publisher_type.c_str());
        }
        if (!publish_cache_events && !control_context) {
            return;
        }
        if (!kv_cache_config_.reuse_cache || !kv_cache_config_.enable_device_cache) {
            publish_cache_events = false;
        }
        std::vector<std::string> reuse_group_tags;
        for (const auto& group : config_.topology().groups()) {
            if (!publish_cache_events || !cacheGroupPublishesEvents(group.policy)
                || group.policy.memory_placement != CacheMemoryPlacement::DEVICE || group.tag == "csa_state"
                || group.tag == "swa_kv") {
                continue;
            }
            reuse_group_tags.push_back(group.tag);
        }
        if (reuse_group_tags.empty()) {
            publish_cache_events = false;
        }

        // Match the runtime pool tags while keeping the published F/F0/F1/F2 schema stable.
        const bool legacy_dsv41_specs =
            runtime_config_.model_name == "DeepSeekV41" || runtime_config_.model_name == "DeepSeekV41DSpark";
        std::vector<std::string> full_group_tags{"global_kv_1", "global_kv_2", "indexer_kv"};
        if (legacy_dsv41_specs
            && std::find(reuse_group_tags.begin(), reuse_group_tags.end(), "hca_kv") != reuse_group_tags.end()) {
            full_group_tags[0] = "hca_kv";
        }
        if (legacy_dsv41_specs
            && std::find(reuse_group_tags.begin(), reuse_group_tags.end(), "csa_kv") != reuse_group_tags.end()) {
            full_group_tags[1] = "csa_kv";
        }
        if (legacy_dsv41_specs
            && std::find(reuse_group_tags.begin(), reuse_group_tags.end(), "indexer_kv_c2") != reuse_group_tags.end()) {
            full_group_tags.push_back("indexer_kv_c2");
        }
        const auto& group_sets = block_tree_cache_->groupSets();
        // Remote payload and HBM event registration must expose the same effective wire specs.
        // Event-only deployments keep the local GroupSet geometry fallback.
        const bool merge_full_specs =
            control_merge_full_specs.has_value() ?
                *control_merge_full_specs :
                std::any_of(group_sets.begin(), group_sets.end(), [&](const auto& group_set) {
                    if (group_set->groupType() != CacheGroupType::FULL) {
                        return false;
                    }
                    const auto& members = group_set->groupTags();
                    return std::all_of(full_group_tags.begin(), full_group_tags.end(), [&](const auto& tag) {
                        return std::find(reuse_group_tags.begin(), reuse_group_tags.end(), tag)
                                   != reuse_group_tags.end()
                               && std::find(members.begin(), members.end(), tag) != members.end();
                    });
                });
        if (merge_full_specs) {
            // One representative still requires every member of the shared FULL GroupSet to be resident.
            reuse_group_tags.erase(
                std::remove_if(reuse_group_tags.begin(),
                               reuse_group_tags.end(),
                               [&](const auto& tag) {
                                   return std::find(full_group_tags.begin() + 1, full_group_tags.end(), tag)
                                          != full_group_tags.end();
                               }),
                reuse_group_tags.end());
        }

        KVCacheEventPublisherContext publisher_context;
        publisher_context.instance_group = resolveKVCacheEventInstanceGroup(
            kv_cache_config_.kv_cache_event_instance_group,
            control_context ? control_context->instance_group : kv_cache_config_.kvcm_instance_group);
        publisher_context.instance_id  = kv_cache_config_.kv_cache_event_instance_id;
        publisher_context.host_ip_port = kv_cache_config_.kv_cache_event_host_ip_port;
        publisher_context.model_name   = runtime_config_.model_name;
        publisher_context.dtype        = getDataTypeStr(config_.dtype);
        // CoordinatorCacheManager inserts canonical CP keys into the tree at this token stride.
        publisher_context.block_size_tokens = cacheProjection().canonicalTokenStride();
        // Pipeline parallelism is rejected above because a unique PP owner is
        // not represented in ParallelismConfig yet.
        for (const auto& tag : reuse_group_tags) {
            const auto name = merge_full_specs && tag == full_group_tags[0] ?
                                  "F" :
                                  cacheEventSpecName(publisher_context.block_size_tokens, tag, legacy_dsv41_specs);
            publisher_context.specs.push_back({name, "event_report://" + publisher_context.host_ip_port + "/hbm"});
        }
        publisher_context.tp_size = static_cast<int32_t>(parallelism_config_.tp_size);
        publisher_context.dp_size = static_cast<int32_t>(parallelism_config_.dp_size);
        publisher_context.pp_size = static_cast<int32_t>(parallelism_config_.pp_size);
        publisher_context.dp_rank = static_cast<int32_t>(parallelism_config_.dp_rank);
        publisher_context.use_mla = config_.use_mla;

        const bool valid_event_context =
            !publisher_context.instance_group.empty() && !publisher_context.instance_id.empty()
            && !publisher_context.host_ip_port.empty() && !publisher_context.model_name.empty()
            && !publisher_context.dtype.empty() && publisher_context.block_size_tokens > 0
            && !publisher_context.specs.empty() && publisher_config.snapshot_interval_ms > 0
            && (!control_context || publisher_context.instance_group == control_context->instance_group);
        if (!publish_cache_events || !valid_event_context) {
            if (!control_context) {
                return;
            }
            if (publisher_type == "kvcm") {
                RTP_LLM_LOG_WARNING("HBM event publishing unavailable; retaining KVCM control heartbeats");
            }
            publisher_context              = std::move(*control_context);
            publisher_context.host_ip_port = kv_cache_config_.kv_cache_event_host_ip_port;
            publisher_context.dp_rank      = static_cast<int32_t>(parallelism_config_.dp_rank);
            publish_cache_events           = false;
        }
        publisher_config.publish_cache_events = publish_cache_events;

        std::weak_ptr<BlockTreeCache> weak_shared_cache = block_tree_cache_;
        KVCacheSnapshotProvider       snapshot_provider;
        if (publish_cache_events) {
            snapshot_provider = [weak_shared_cache]() {
                const auto shared_cache = weak_shared_cache.lock();
                if (!shared_cache) {
                    throw std::runtime_error("BlockTreeCache is no longer available");
                }
                return shared_cache->logicalCacheSnapshot();
            };
        }

        std::weak_ptr<StorageBackend> weak_backend         = block_tree_cache_->storageBackend();
        auto                          remote_cache_control = [weak_backend,
                                     instance_group = publisher_context.instance_group,
                                     instance_id = publisher_context.instance_id](bool enabled) {
            if (const auto backend = weak_backend.lock()) {
                const bool previous = backend->remoteCacheEnabled();
                backend->setRemoteCacheEnabled(enabled);
                if (previous != enabled) {
                    RTP_LLM_LOG_INFO("KVCM remote cache control changed: instance_group=%s instance_id=%s "
                                                              "enabled=%d->%d",
                                     instance_group.c_str(),
                                     instance_id.c_str(),
                                     previous,
                                     enabled);
                }
            }
        };
        cache_event_publisher_ = std::make_shared<KVCMPublisher>(publisher_config,
                                                                 publisher_context,
                                                                 std::move(snapshot_provider),
                                                                 std::move(reporter),
                                                                 std::move(remote_cache_control));
        if (publish_cache_events) {
            block_tree_cache_->setEventPublisher(cache_event_publisher_, reuse_group_tags);
        } else {
            block_tree_cache_->setEventPublisher(nullptr, {});
        }
        if (!cache_event_publisher_->start()) {
            RTP_LLM_LOG_WARNING("KV cache event publisher failed to start, type=%s; inference remains enabled",
                                publisher_type.c_str());
            stopCacheEventPublisher();
            cache_event_publisher_.reset();
            return;
        }

        RTP_LLM_LOG_INFO("KVCM publisher started, type=%s cache_events=%d instance_id=%s host=%s "
                         "pp_size=%lld tp_rank=%lld "
                         "dp_rank=%lld",
                         publisher_type.c_str(),
                         publish_cache_events,
                         publisher_context.instance_id.c_str(),
                         publisher_context.host_ip_port.c_str(),
                         static_cast<long long>(parallelism_config_.pp_size),
                         static_cast<long long>(parallelism_config_.tp_rank),
                         static_cast<long long>(parallelism_config_.dp_rank));
    } catch (const std::exception& e) {
        stopCacheEventPublisher();
        cache_event_publisher_.reset();
        RTP_LLM_LOG_WARNING("KV cache event publisher initialization failed; inference remains enabled: %s", e.what());
    } catch (...) {
        stopCacheEventPublisher();
        cache_event_publisher_.reset();
        RTP_LLM_LOG_WARNING(
            "KV cache event publisher initialization failed with unknown error; inference remains enabled");
    }
}

void KVCacheManager::stopCacheEventPublisher() {
    if (cache_event_publisher_) {
        cache_event_publisher_->stop();
    }
    if (block_tree_cache_) {
        block_tree_cache_->setEventPublisher(nullptr, {});
    }
    cache_event_publisher_.reset();
}

void KVCacheManager::stopMissingCleanup() {
    {
        std::lock_guard<std::mutex> lock(missing_cleanup_mutex_);
        missing_cleanup_stopped_ = true;
    }
    missing_cleanup_cv_.notify_all();
    if (missing_cleanup_thread_.joinable()) {
        missing_cleanup_thread_.join();
    }
}

void KVCacheManager::missingCleanupLoop() {
    pthread_setname_np(pthread_self(), "kv_missing_gc");
    std::unique_lock<std::mutex> lock(missing_cleanup_mutex_);
    while (!missing_cleanup_cv_.wait_for(lock, std::chrono::minutes(1),
                                         [this] { return missing_cleanup_stopped_; })) {
        lock.unlock();
        block_tree_cache_->cleanupExpiredMissing();
#ifdef RTP_LLM_USE_REMOTE_KV_CACHE
        if (auto backend = std::dynamic_pointer_cast<KVCMStorageBackend>(block_tree_cache_->storageBackend())) {
            backend->cleanupExpiredMissing();
        }
#endif
        lock.lock();
    }
}

void KVCacheManager::reportMetricsLoop() {
    pthread_setname_np(pthread_self(), "kv_cache_stats");
    RTP_LLM_PROFILE_FUNCTION();
    kmonitor::MetricsTags tags;
    constexpr auto        kLogInterval                 = std::chrono::minutes(1);
    auto                  last_log_time                = std::chrono::steady_clock::now() - kLogInterval;
    uint64_t              previous_queue_full_count    = 0;
    uint64_t              previous_report_failed_count = 0;
    while (!stop_.load(std::memory_order_acquire)) {
        if (!metrics_reporter_ || !coordinator_manager_) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }

        RtpLLMCacheMetricsCollector global_metrics = collectGlobalCacheMetrics(coordinator_manager_);
        metrics_reporter_->report<RtpLLMCacheMetrics, RtpLLMCacheMetricsCollector>(&tags, &global_metrics);
        if (parallelism_config_.tp_rank == 0 && block_tree_cache_->storageBackend()) {
            RtpLLMRemoteCacheControlMetricsCollector control_metrics;
            control_metrics.enabled = block_tree_cache_->storageBackend()->remoteCacheEnabled();
            metrics_reporter_->report<RtpLLMRemoteCacheControlMetrics, RtpLLMRemoteCacheControlMetricsCollector>(
                &tags, &control_metrics);
        }

        if (cache_event_publisher_) {
            const auto                           status = cache_event_publisher_->status();
            RtpLLMCacheEventDropMetricsCollector event_metrics;
            event_metrics.queue_full_count    = status.queue_full_count - previous_queue_full_count;
            event_metrics.report_failed_count = status.report_failed_count - previous_report_failed_count;
            previous_queue_full_count         = status.queue_full_count;
            previous_report_failed_count      = status.report_failed_count;
            metrics_reporter_->report<RtpLLMCacheEventDropMetrics, RtpLLMCacheEventDropMetricsCollector>(
                &tags, &event_metrics);
        }

        const auto now        = std::chrono::steady_clock::now();
        const bool should_log = (now - last_log_time) >= kLogInterval;
        if (should_log) {
            last_log_time = now;
            logGlobalCacheMetrics(global_metrics);
        }

        block_tree_cache_->reportMetrics();
        const std::vector<CachePoolMetrics> tree_pool_metrics_list   = block_tree_cache_->poolMetrics();
        const std::vector<CachePoolMetrics> device_pool_metrics_list = coordinator_manager_->poolMetrics();
        const std::vector<CachePoolMetrics> report_metrics_list =
            mergeCachePoolMetrics(device_pool_metrics_list, tree_pool_metrics_list);
        if (isAllocatorOwner()) {
            block_tree_cache_->reportUnfreezeZeroMetrics(report_metrics_list);
        }
        for (const CachePoolMetrics& report_metrics : report_metrics_list) {
            reportPoolCacheMetrics(metrics_reporter_, report_metrics, should_log, isAllocatorOwner());
        }

        std::this_thread::sleep_for(std::chrono::seconds(1));  // 1s
    }
}

}  // namespace rtp_llm
