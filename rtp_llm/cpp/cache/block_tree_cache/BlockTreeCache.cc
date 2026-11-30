#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/CacheDiagnostics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheLockGuard.h"

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/FullPrefixInvariantScanner.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"

namespace rtp_llm {

BlockTreeCache::BlockTreeCache(std::unique_ptr<BlockTree>                     tree,
                               BlockTreeCacheConfig                           config,
                               std::shared_ptr<StorageBackend>                storage_backend,
                               std::unique_ptr<BlockTransferDispatcher>       transfer_dispatcher,
                               std::unique_ptr<BlockTreeTaskPool>             task_pool,
                               std::shared_ptr<CacheObserver> metrics_reporter):
    config_(std::move(config)),
    tree_(std::move(tree)),
    storage_backend_(std::move(storage_backend)),
    transfer_dispatcher_(std::move(transfer_dispatcher)),
    task_pool_(std::move(task_pool)),
    metrics_reporter_(metrics_reporter ? std::move(metrics_reporter) : std::make_shared<CacheObserver>()),
    evictor_(
        tree_.get(),
        config_.device_eviction_policy,
        config_.host_eviction_policy,
        config_.disk_eviction_policy,
        transfer_dispatcher_.get(),
        task_pool_.get(),
        *metrics_reporter_,
        mutex_,
        config_.host_cache_sync_timeout_ms,
        config_.disk_cache_evict_timeout_ms,
        config_.max_descriptors_per_transfer_batch,
        [this](Tier tier) { return config_.isTierEnabled(tier); },
        [this](bool check_watermark) { onWorkflowSettledLocked(check_watermark); },
        config_.disk_cache_evict_max_pending_bytes,
        config_.write_remote_on_host_pressure ? storage_backend_ : nullptr),
    loader_(tree_.get(),
            evictor_,
            transfer_dispatcher_.get(),
            task_pool_.get(),
            *metrics_reporter_,
            mutex_,
            config_.disk_cache_sync_timeout_ms,
            config_.host_cache_sync_timeout_ms,
            config_.enable_device_cache,
            storage_backend_,
            [this](bool check_watermark) { onWorkflowSettledLocked(check_watermark); }),
    storer_(tree_.get(), evictor_, *metrics_reporter_, storage_backend_,
            [this](bool check_watermark) { onWorkflowSettledLocked(check_watermark); },
            !config_.write_remote_on_host_pressure) {
    evictor_.setHostReleaseFailureCallback([this](const HostBlockPool& pool) {
        loader_.failRemotePrefetchesLocked(pool);
    });
    metrics_reporter_->initEvictionMetricGroupTypes(tree_->groupSets());
    if (storage_backend_)
        storage_backend_->setStageMetricsReporter(metrics_reporter_);
}

bool BlockTreeCache::init() {
    if (initialized_) {
        BTC_LOG_ERROR("cache is already initialized");
        return false;
    }
    if (!task_pool_->start()) {
        BTC_LOG_ERROR("failed to start task pool, size=%d", config_.task_pool_size);
        return false;
    }
    BTC_LOG_INFO("initialized with %zu group sets, %zu reusable topology groups, "
                     "pool_threads=%d, storage_backend=%s, "
                     "device=%s, host=%s, disk=%s, remote=%s",
                     tree_->groupSets().size(),
                     tree_->reusableGroupCount(),
                     config_.task_pool_size,
                     storage_backend_ ? "enabled" : "null",
                     config_.enable_device_cache ? "on" : "off",
                     config_.enable_host_cache ? "on" : "off",
                     config_.enable_disk_cache ? "on" : "off",
                     config_.enable_remote_cache ? "on" : "off");
    for (const GroupSetPtr& group_set : tree_->groupSets()) {
        BTC_LOG_INFO("  group_set[%zu] type=%s host_pool=%s disk_pool=%s",
                         group_set->groupSetId(),
                         cacheGroupTypeName(group_set->groupType()),
                         group_set->pools().host ? "enabled" : "null",
                         group_set->pools().disk ? "enabled" : "null");
    }
    if (config_.full_prefix_scan_interval_ms > 0) {
        auto scanner = std::make_unique<FullPrefixInvariantScanner>(
            *tree_, mutex_, config_.full_prefix_scan_interval_ms, metrics_reporter_.get());
        if (scanner->start()) {
            full_prefix_scanner_ = std::move(scanner);
            BTC_LOG_INFO("FULL prefix invariant scanner enabled, interval_ms=%ld",
                             config_.full_prefix_scan_interval_ms);
        }
    }
    initialized_ = true;
    return true;
}

BlockTreeCache::~BlockTreeCache() {
    stopping_.store(true);
    full_prefix_scanner_.reset();
    BTC_LOG_INFO("destroying, closing load tickets...");
    shutdownLoads();
    if (storage_backend_) {
        storage_backend_->shutdown();
    }
    BTC_LOG_INFO("load tickets closed, draining cache tasks...");
    task_pool_->stopAdmission();
    if (transfer_dispatcher_) {
        transfer_dispatcher_->cancelPendingStagingTransfers();
    }
    task_pool_->waitForIdle();
    // Task-body idleness does not imply asynchronous RPC/transfer completion.
    // Keep dispatcher and cache state alive until transfer callbacks return,
    // then drain the settlement tasks those callbacks submitted.
    if (transfer_dispatcher_) {
        transfer_dispatcher_->shutdown();
    }
    task_pool_->waitForIdle();
    transfer_dispatcher_.reset();
    task_pool_.reset();
    BTC_LOG_INFO("destroyed");
}

void BlockTreeCache::shutdownLoads() {
    loader_.shutdown();
}

void BlockTreeCache::onCapacityChanged() {
    if (stopping_.load() || watermark_check_pending_.exchange(true)) {
        return;
    }
    // Capacity callbacks can run under mutex_ while tree references are released.
    // Queue the check and coalesce wakeups instead of reacquiring that mutex inline.
    if (!task_pool_->submitCompletion([this] {
            watermark_check_pending_.store(false);
            std::lock_guard<std::mutex> lock(mutex_);
            if (!stopping_.load()) {
                checkWatermark();
            }
        })) {
        watermark_check_pending_.store(false);
    }
}

std::vector<std::shared_ptr<FrozenTask>> BlockTreeCache::frozenTasks() const {
    return transfer_dispatcher_ ? transfer_dispatcher_->frozenTasks() : std::vector<std::shared_ptr<FrozenTask>>{};
}

TransferTaskRegistry::ForgetResult BlockTreeCache::forgetLocalTransferCompletion(uint64_t trace_id) const {
    return transfer_dispatcher_ ? transfer_dispatcher_->forgetLocalCompletion(trace_id) :
                                  TransferTaskRegistry::ForgetResult::FAILED;
}

void BlockTreeCache::setCompletionCleanup(std::shared_ptr<TransferCompletionCleanup> cleanup) {
    if (transfer_dispatcher_)
        transfer_dispatcher_->setCompletionCleanup(std::move(cleanup));
}

TransferTaskRegistry::State BlockTreeCache::localTransferCompletion(uint64_t trace_id) const {
    if (!transfer_dispatcher_) {
        return TransferTaskRegistry::State::UNKNOWN;
    }
    return transfer_dispatcher_->queryLocalCompletion(trace_id);
}

TransferResult BlockTreeCache::executeTransfer(TransferTask task) {
    auto context = transfer_dispatcher_->executePerRank(std::move(task));
    context->waitDone();
    auto result = context->result();
    if (!result.ok()) {
        BTC_LOG_WARNING("per-rank block transfer failed: %s", result.status.ToString().c_str());
    }
    return result;
}

BlockTreeMatchResult BlockTreeCache::match(const CacheKeysType&               cache_keys,
                                           const std::function<bool(size_t)>& valid_prefix,
                                           bool                               enable_storage_backend,
                                           std::optional<int64_t>             request_id,
                                           bool                               skip_linear) {
    BlockTreeMatchResult result;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
        result = loader_.matchLocked(cache_keys, valid_prefix, enable_storage_backend, request_id, skip_linear);
    }
    metrics_reporter_->reportCacheReuseTimeMetrics(result.reuse_time_metrics);
    return result;
}

BlockTreeMatchResult BlockTreeCache::match(const BlockTreeKeys& cache_keys,
                                           const std::function<bool(size_t)>& valid_prefix,
                                           bool enable_storage_backend,
                                           std::optional<int64_t> request_id,
                                           bool skip_linear,
                                           const std::vector<bool>& selected_groups,
                                           size_t max_load_pages,
                                           bool stage_disk_through_host) {
    if (!selected_groups.empty() && selected_groups.size() != tree_->groupSets().size()) {
        throw std::invalid_argument("cache group selection does not match the tree topology");
    }
    BlockTreeMatchResult result;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
        result = loader_.matchLocked(cache_keys, valid_prefix, enable_storage_backend, request_id,
                                     skip_linear, selected_groups, max_load_pages, stage_disk_through_host);
    }
    metrics_reporter_->reportCacheReuseTimeMetrics(result.reuse_time_metrics);
    return result;
}

std::shared_ptr<LocalMatchAdmission> BlockTreeCache::prepareHostAdmission(
    const BlockTreeKeys& keys, const std::function<bool(size_t)>& valid_prefix,
    std::optional<int64_t> request_id, const std::vector<bool>& selected_groups,
    size_t max_load_pages, bool stage_disk_through_host, size_t max_load_rows) {
    if (!selected_groups.empty() && selected_groups.size() != tree_->groupSets().size()) {
        throw std::invalid_argument("cache group selection does not match the tree topology");
    }
    if (std::any_of(keys.begin(), keys.end(), [](const auto& key) { return !key.isOpaque(); })) {
        throw std::invalid_argument("Host admission requires opaque cache keys");
    }
    CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
    return loader_.prepareHostAdmissionLocked(
        keys, valid_prefix, request_id, selected_groups, max_load_pages, stage_disk_through_host, max_load_rows);
}

std::optional<BlockTreeMatchResult> BlockTreeCache::completeHostAdmission(
    const std::shared_ptr<LocalMatchAdmission>& admission, const std::shared_ptr<HostPrefetchMatch>& warmed) {
    if (!admission) {
        throw std::invalid_argument("Missing local cache admission");
    }
    std::optional<BlockTreeMatchResult> result;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "complete_host_admission");
        result = loader_.completeHostAdmissionLocked(*admission, warmed);
    }
    if (result) {
        metrics_reporter_->reportCacheReuseTimeMetrics(result->reuse_time_metrics);
    }
    return result;
}

std::optional<StagedHostAdmission> BlockTreeCache::stageHostAdmission(
    const std::shared_ptr<LocalMatchAdmission>& admission, const std::shared_ptr<HostPrefetchPreview>& preview) {
    if (!admission || !preview) {
        throw std::invalid_argument("Missing staged Host admission");
    }
    std::optional<StagedHostAdmission> result;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "stage_host_admission");
        result = loader_.stageHostAdmissionLocked(*admission, preview);
    }
    if (result) {
        metrics_reporter_->reportCacheReuseTimeMetrics(result->local.reuse_time_metrics);
    }
    return result;
}

std::shared_ptr<LoadAsyncContext> BlockTreeCache::prepareStagedRemoteLoad(
    const std::shared_ptr<HostPrefetchPreview>& preview, const std::shared_ptr<HostPrefetchMatch>& confirmed,
    std::optional<int64_t> request_id) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "prepare_staged_remote_load");
    return loader_.prepareStagedRemoteLoadLocked(preview, confirmed, request_id);
}

bool BlockTreeCache::prefetchRemote(const BlockTreeKeys& cache_keys,
                                    size_t locally_matched_rows,
                                    const std::function<bool(size_t)>& valid_prefix,
                                    const std::vector<bool>& selected_groups,
                                    size_t max_load_pages,
                                    std::optional<int64_t> request_id,
                                    std::function<bool()> still_needed,
                                    std::function<void(bool)> notice,
                                    BlockTreeLoader::RemotePrefetchDone on_ready,
                                    BlockTreeLoader::RemotePrefetchPreview on_preview) {
    if (stopping_.load() || !config_.enable_host_cache || !config_.enable_remote_cache) {
        return false;
    }
    if (!selected_groups.empty() && selected_groups.size() != tree_->groupSets().size()) {
        throw std::invalid_argument("cache group selection does not match the tree topology");
    }
    return loader_.prefetchRemote(cache_keys, locally_matched_rows, valid_prefix, selected_groups, max_load_pages, request_id,
        std::chrono::milliseconds(config_.host_cache_sync_timeout_ms),
        [this](const BlockTreeKeys& keys, const std::vector<std::vector<GroupSetResource>>& resources) {
            size_t unused = 0;
            const auto write = storer_.storeLocked(keys, resources, Tier::HOST, false, unused, {}, 0, 0);
            BTC_CHECK(!write);
        }, std::move(still_needed), std::move(notice), std::move(on_ready), std::move(on_preview));
}

void BlockTreeCache::advanceRemotePrefetch() {
    std::lock_guard lock(mutex_);
    loader_.resumeRemotePrefetchesLocked(!stopping_.load());
}

void BlockTreeCache::expireRemotePrefetches() {
    std::lock_guard lock(mutex_);
    loader_.resumeRemotePrefetchesLocked(false);
}

void BlockTreeCache::notifyRemoteHostPressureFailure(const HostBlockPool& pool) {
    std::lock_guard lock(mutex_);
    loader_.failRemotePrefetchesLocked(pool);
}

void BlockTreeCache::insert(const CacheKeysType&                              cache_keys,
                            const std::vector<std::vector<GroupSetResource>>& resources,
                            Tier                                              target_tier) {
    (void)insert(cache_keys, resources, target_tier, false);
}

size_t BlockTreeCache::insert(const CacheKeysType&                              cache_keys,
                              const std::vector<std::vector<GroupSetResource>>& resources,
                              Tier                                              target_tier,
                              bool                                              is_resident,
                              std::optional<int64_t>                            request_id,
                              size_t                                            remote_reuse_begin,
                              size_t                                            remote_reuse_end) {
    return insertImpl(cache_keys, resources, target_tier, is_resident, request_id, remote_reuse_begin, remote_reuse_end);
}

size_t BlockTreeCache::insert(const BlockTreeKeys& cache_keys,
                              const std::vector<std::vector<GroupSetResource>>& resources,
                              Tier target_tier,
                              bool is_resident,
                              std::optional<int64_t> request_id,
                              size_t remote_reuse_begin,
                              size_t remote_reuse_end) {
    return insertImpl(cache_keys, resources, target_tier, is_resident, request_id, remote_reuse_begin, remote_reuse_end);
}

template<class Keys>
size_t BlockTreeCache::insertImpl(const Keys& cache_keys,
                                  const std::vector<std::vector<GroupSetResource>>& resources,
                                  Tier target_tier,
                                  bool is_resident,
                                  std::optional<int64_t> request_id,
                                  size_t remote_reuse_begin,
                                  size_t remote_reuse_end) {
    size_t           resident_prefix_length = 0;
    StorageWriteTask storage_write;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "insert");
        storage_write = storer_.storeLocked(cache_keys,
                                            resources,
                                            target_tier,
                                            is_resident,
                                            resident_prefix_length,
                                            request_id,
                                            remote_reuse_begin,
                                            remote_reuse_end);
    }
    if (storage_write) {
        storage_backend_->write(std::move(storage_write));
    }
    return resident_prefix_length;
}

int BlockTreeCache::evictForGroup(std::string_view group_tag, size_t num_blocks) {
    CacheLockGuard lock(mutex_,
                        "force_drop",
                        CacheStageContext::forLock(metrics_reporter_.get(), "force_drop", Tier::DEVICE, Tier::NONE));
    if (!config_.isTierEnabled(Tier::DEVICE)) {
        return 0;
    }
    const ReusableGroupLocation* location = tree_->reusableGroupLocation(group_tag);
    if (location == nullptr) {
        return 0;
    }
    const size_t reclaimed =
        evictor_.reclaimDeviceBlocksLocked(location->group_set_id, location->member_group_id, num_blocks);
    BTC_LOG_DEBUG("tag=%.*s group_set[%zu] reclaimed %zu/%zu device blocks",
                      static_cast<int>(group_tag.size()),
                      group_tag.data(),
                      location->group_set_id,
                      reclaimed,
                      num_blocks);
    return static_cast<int>(reclaimed);
}

BlockIdList BlockTreeCache::matchedBlocksForGroup(std::string_view                      group_tag,
                                                       const std::vector<MultiNodeResource>& matched_resources) const {
    return loader_.matchedBlocksForGroup(group_tag, matched_resources);
}

size_t BlockTreeCache::releaseDevicePages(const IBlockPool& pool, const std::vector<BlockIdList>& slots,
                                          size_t requested_slots, const BlockIdList& eligible, size_t pressure,
                                         bool copy_only, bool demote_to_host, bool cascade) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "force_drop");
    return evictor_.releaseDevicePagesLocked(pool, slots, requested_slots, eligible, pressure,
                                             copy_only, demote_to_host, cascade);
}

bool BlockTreeCache::invalidateDevicePages(const IBlockPool& pool, const BlockIdList& blocks) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "invalidate");
    return evictor_.invalidateDevicePagesLocked(pool, blocks);
}

size_t BlockTreeCache::reclaimLocalPages(Tier tier, size_t group_id, size_t pressure) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "local_reclaim");
    return evictor_.reclaimLocalPagesLocked(tier, group_id, pressure);
}

void BlockTreeCache::balanceDevicePages(const IBlockPool& pool, const std::vector<BlockIdList>& slots,
                                        size_t eligible_count, size_t capacity, size_t free_slots,
                                        size_t returning, bool& triggered) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "device_watermark");
    evictor_.balanceDevicePagesLocked(pool, slots, eligible_count, capacity, free_slots, returning,
                                     config_.watermark_device, triggered);
}

void BlockTreeCache::setLocalEvictionPolicy(Tier tier, EvictionPolicy policy) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "eviction_policy");
    evictor_.setLocalEvictionPolicyLocked(tier, policy);
}

CacheStats BlockTreeCache::getStats() const {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "other");
    CacheStats     stats;
    stats.tree_node_count           = tree_->size();
    const CandidateStats candidates = evictor_.candidateStats();
    stats.device_heap_total_size    = candidates.device_candidates;
    stats.host_heap_total_size      = candidates.host_candidates;
    stats.disk_heap_total_size      = candidates.disk_candidates;
    return stats;
}

std::vector<CachePoolMetrics> BlockTreeCache::poolMetrics() const {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "other");
    return metrics_reporter_->collectPoolMetrics(tree_->groupSets());
}

void BlockTreeCache::cleanupExpiredMissing() const {
    if (transfer_dispatcher_)
        transfer_dispatcher_->cleanupExpiredMissing();
}

void BlockTreeCache::reportUnfreezeMetrics(const FrozenTask::ExecutionInfo& execution, bool forced) const {
    metrics_reporter_->reportUnfreezeMetrics(execution, forced);
}

void BlockTreeCache::reportUnfreezeZeroMetrics(const std::vector<CachePoolMetrics>& pools) const {
    metrics_reporter_->reportUnfreezeZeroMetrics(pools);
}

void BlockTreeCache::reportMetrics() const {
    EvictionVictimMetrics metrics_data;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "other");
        metrics_data = evictor_.getAndResetEvictionVictimMetrics();
    }
    metrics_reporter_->reportEvictionMetrics(metrics_data);
    metrics_reporter_->reportQueueBacklog(task_pool_->queueSizes(), "business");
    metrics_reporter_->reportQueueBacklog(transfer_dispatcher_->queueSizes(), "transfer");
    if (storage_backend_)
        metrics_reporter_->reportQueueBacklog(storage_backend_->queueSizes(), "remote");
}

void BlockTreeCache::setEventPublisher(KVCacheEventPublisherPtr        publisher,
                                       const std::vector<std::string>& required_group_tags) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "other");
    tree_->setEventPublisher(std::move(publisher), required_group_tags);
}

KVCacheSnapshot BlockTreeCache::logicalCacheSnapshot() const {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "snapshot");
    return tree_->logicalCacheSnapshot();
}

void BlockTreeCache::visitTreeLocked(const std::function<void(const BlockTree&)>& visit) const {
    std::lock_guard<std::mutex> lock(mutex_);
    visit(*tree_);
}

BlockTreeKeySnapshot BlockTreeCache::getKeySnapshot(int64_t latest_version) const {
    CacheLockGuard       lock(mutex_, *metrics_reporter_, "snapshot");
    BlockTreeKeySnapshot snapshot;
    snapshot.version = tree_->keyVersion();
    if (latest_version != snapshot.version) {
        snapshot.keys = tree_->cacheKeys();
    }
    return snapshot;
}

bool BlockTreeCache::abortPendingLoad(const std::shared_ptr<AsyncContext>& context) {
    return loader_.abortPendingLoad(context);
}

void BlockTreeCache::onWorkflowSettledLocked(bool check_watermark) {
    loader_.resumeRemotePrefetchesLocked(!stopping_.load());
    if (check_watermark) {
        checkWatermark();
    }
}

void BlockTreeCache::checkWatermark() {
    if (stopping_.load()) {
        return;
    }
    for (Tier tier : {Tier::DISK, Tier::HOST, Tier::DEVICE}) {
        const auto watermark = config_.watermarkForTier(tier);
        if (!config_.isTierEnabled(tier)) {
            continue;
        }
        if (config_.external_device_capacity) {
            if (tier == Tier::DEVICE || watermark.low_ratio == 1.0)
                continue;
            if (tier == Tier::HOST) {
                evictor_.balanceHostPoolsLocked(watermark);
                continue;
            }
        }
        evictor_.scheduleWatermarkEvictionsLocked(tier, watermark);
    }
}

}  // namespace rtp_llm
