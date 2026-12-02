#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/CacheDiagnostics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"

#include "rtp_llm/cpp/cache/block_tree_cache/load/HostMatchContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"

#include <algorithm>
#include <type_traits>
#include <stdexcept>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheLockGuard.h"

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/FullPrefixInvariantScanner.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"

namespace rtp_llm {

struct BlockTreeCache::CapacityCallbackState {
    explicit CapacityCallbackState(BlockTreeCache* cache): owner(cache) {}

    std::mutex      mutex;
    BlockTreeCache* owner;
};

BlockTreeCache::BlockTreeCache(std::unique_ptr<BlockTree>                     tree,
                               BlockTreeCacheConfig                           config,
                               std::shared_ptr<StorageBackend>                storage_backend,
                               std::unique_ptr<BlockTransferDispatcher>       transfer_dispatcher,
                               std::unique_ptr<BlockTreeTaskPool>             task_pool,
                               std::shared_ptr<CacheObserver> metrics_reporter,
                               std::shared_ptr<BlockTreeReclaimer> reclaimer):
    config_(std::move(config)),
    tree_(std::move(tree)),
    storage_backend_(std::move(storage_backend)),
    transfer_dispatcher_(std::move(transfer_dispatcher)),
    task_pool_(std::move(task_pool)),
    metrics_reporter_(metrics_reporter ? std::move(metrics_reporter) : std::make_shared<CacheObserver>()),
    evictor_(tree_.get(), config_, transfer_dispatcher_.get(), task_pool_.get(), *metrics_reporter_, mutex_,
             [this](bool check_watermark) { onWorkflowSettledLocked(check_watermark); },
             config_.write_remote_on_host_pressure ? storage_backend_ : nullptr),
    loader_(tree_.get(),
            evictor_,
            transfer_dispatcher_.get(),
            task_pool_.get(),
            *metrics_reporter_,
            mutex_,
            config_.disk_to_device_timeout_ms,
            config_.device_host_timeout_ms,
            config_.enable_device_cache,
            storage_backend_,
            [this] { onWorkflowSettledLocked(true); }),
    storer_(tree_.get(), evictor_, *metrics_reporter_, storage_backend_,
            [this](bool check_watermark) { onWorkflowSettledLocked(check_watermark); },
            !config_.write_remote_on_host_pressure),
    reclaimer_(std::move(reclaimer)),
    capacity_callback_state_(std::make_shared<CapacityCallbackState>(this)) {
    evictor_.setHostReleaseFailureCallback([this](const HostBlockPool& pool) {
        loader_.failRemotePrefetchesLocked(pool);
    });
    metrics_reporter_->initEvictionMetricGroupTypes(tree_->groupSets());
    if (storage_backend_) {
        storage_backend_->setStageMetricsReporter(metrics_reporter_);
    }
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
    if (reclaimer_ && !reclaimer_->start())
        return false;
    initialized_ = true;
    return true;
}

void BlockTreeCache::stopBackgroundTasks() {
    if (reclaimer_)
        reclaimer_->stop();
}

BlockTreeCache::~BlockTreeCache() {
    stopping_.store(true);
    {
        std::lock_guard<std::mutex> lock(capacity_callback_state_->mutex);
        capacity_callback_state_->owner = nullptr;
    }
    stopBackgroundTasks();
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

std::function<void()> BlockTreeCache::capacityChangeCallback() const {
    return [state = capacity_callback_state_] {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->owner) {
            state->owner->scheduleCapacityCheck();
        }
    };
}

void BlockTreeCache::scheduleCapacityCheck() {
    if (stopping_.load() || !evictor_.capacityCheckEnabled()) {
        return;
    }
    task_pool_->submit(BlockTreeTaskClass::CAPACITY_CHECK, [this] {
        if (!stopping_.load()) {
            evictor_.checkCapacity();
        }
    });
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

ErrorInfo BlockTreeCache::matchForExternalInsert(const CacheKeysType&  cache_keys,
                                                 size_t                required_prefix_blocks,
                                                 BlockTreeMatchResult& match_result,
                                                 bool                  require_device_prefix) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto                  error = validateWritebackPrefixLocked(
            cache_keys, tree_->findNode(cache_keys), required_prefix_blocks, require_device_prefix);
        if (error.hasError()) {
            return error;
        }
        // Take the prefix references before eviction can invalidate the admission result.
        match_result = loader_.matchLocked(cache_keys, {}, /*enable_storage_backend=*/false);
    }
    metrics_reporter_->reportCacheReuseTimeMetrics(match_result.reuse_time_metrics);
    return ErrorInfo::OkStatus();
}

ErrorInfo BlockTreeCache::validateWritebackPrefixLocked(const CacheKeysType&          cache_keys,
                                                        const std::vector<TreeNode*>& path,
                                                        size_t                        required_prefix_blocks,
                                                        bool                          require_device_prefix) const {
    // Check that the request targets a valid DEVICE cache range.
    if (!config_.enable_device_cache || cache_keys.empty() || required_prefix_blocks > cache_keys.size()
        || tree_->groupSets().empty()) {
        return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED,
                         "external insert requires a device cache and a valid key range");
    }

    // Check that the complete required prefix still exists in the tree.
    if (path.size() < required_prefix_blocks) {
        return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "prefix_evicted_or_demoted");
    }

    // Use each group's normal reuse range: FULL prefix, SWA window, or LINEAR endpoint state.
    for (size_t gid = 0; gid < tree_->groupSets().size(); ++gid) {
        const auto reuse_blocks =
            std::min(tree_->groupSets()[gid]->computeReuseBlockCount(required_prefix_blocks), required_prefix_blocks);
        for (size_t i = required_prefix_blocks - reuse_blocks; i < required_prefix_blocks; ++i) {
            const auto& resource     = path[i]->group_set_resources[gid];
            const bool  device_ready = resource.hasCompleteDeviceValue()
                                      && resource.device_blocks.size() == tree_->groupSets()[gid]->pools().device.size();
            const bool loadable =
                !require_device_prefix && (resource.hasTier(Tier::HOST) || resource.hasTier(Tier::DISK));
            if (!resource.isValidSteadyState() || resource.transfer_detached || (!device_ready && !loadable)) {
                return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED, "prefix_evicted_or_demoted");
            }
        }
    }
    return ErrorInfo::OkStatus();
}

ErrorInfo BlockTreeCache::insertExternalBlocks(const CacheKeysType&                              cache_keys,
                                               size_t                                            start_block,
                                               const std::vector<std::vector<GroupSetResource>>& resources,
                                               int64_t                                           deadline_ms) {
    StorageWriteTask storage_write;
    {
        std::lock_guard<std::mutex> lock(mutex_);

        // Do not publish a writeback after its request deadline.
        if (std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count() >= deadline_ms) {
            return ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "external insert expired before publication");
        }

        // Confirm that matched and locally loaded blocks are still published on DEVICE.
        auto       path         = tree_->findNode(cache_keys);
        const auto prefix_error = validateWritebackPrefixLocked(cache_keys, path, start_block);
        if (prefix_error.hasError()) {
            return prefix_error;
        }

        const auto& groups = tree_->groupSets();
        if (resources.size() != cache_keys.size()
            || std::any_of(
                resources.begin(), resources.end(), [&](const auto& row) { return row.size() != groups.size(); })) {
            return ErrorInfo(ErrorCode::INVALID_PARAMS, "external insert resource shape does not match target");
        }

        // A concurrent Prefill or eviction can claim suffix slots after admission.
        // Validate the final reuse window of each group before publishing any blocks.
        for (size_t gid = 0; gid < groups.size(); ++gid) {
            const auto&  group        = groups[gid];
            const size_t reuse_blocks = std::min(group->computeReuseBlockCount(cache_keys.size()), cache_keys.size());
            const size_t reuse_begin  = cache_keys.size() - reuse_blocks;
            for (size_t i = start_block; i < cache_keys.size(); ++i) {
                const GroupSetResource* existing = i < path.size() ? &path[i]->group_set_resources[gid] : nullptr;
                if (existing && (!existing->isValidSteadyState() || existing->transfer_detached)) {
                    return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED,
                                     "writeback publication incomplete: existing suffix unavailable");
                }
                if (i >= reuse_begin) {
                    // Writeback can adopt DEVICE data or fill an empty slot.
                    const auto& value = existing && !existing->is_removable() ? *existing : resources[i][gid];
                    if (!value.hasCompleteDeviceValue() || value.device_blocks.size() != group->pools().device.size()) {
                        return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED,
                                         "writeback publication incomplete: final reuse endpoint unavailable");
                    }
                }
            }
        }

        storer_.publishDeviceLocked(cache_keys, resources, /*is_resident=*/false, /*is_writeback=*/true);
        path = tree_->findNode(cache_keys);
        if (validateWritebackPrefixLocked(cache_keys, path, cache_keys.size()).hasError()) {
            return ErrorInfo(ErrorCode::CACHE_STORE_STORE_FAILED,
                             "writeback publication incomplete: final reuse endpoint unavailable");
        }
        // The transfer only supplies the suffix. Pin the actual published blocks for every remote key.
        storage_write = storer_.preparePublishedWriteLocked(cache_keys, path);
    }
    // Persist the published blocks when a storage backend is configured.
    if (storage_write) {
        storage_backend_->write(std::move(storage_write));
    }
    return ErrorInfo::OkStatus();
}

template<class Keys>
BlockTreeMatchResult BlockTreeCache::match(const Keys& keys,
                                           const std::function<bool(size_t)>& valid_prefix,
                                           bool enable_storage_backend,
                                           std::optional<int64_t> request_id,
                                           bool skip_linear,
                                           const MatchLoadOptions& load) {
    if (!load.groups.empty() && load.groups.size() != tree_->groupSets().size()) {
        throw std::invalid_argument("cache group selection does not match the tree topology");
    }
    if (load.host) {
        if constexpr (std::is_same_v<Keys, BlockTreeKeys>) {
            if (load.stage_disk || skip_linear
                || std::any_of(keys.begin(), keys.end(), [](const auto& key) { return !key.isOpaque(); })) {
                throw std::invalid_argument("Host admission requires opaque keys and Device/Host group selection");
            }
            return matchThroughHost(keys, valid_prefix, request_id, load, enable_storage_backend);
        } else {
            throw std::invalid_argument("Host admission requires opaque cache keys");
        }
    }
    BlockTreeMatchResult result;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
        result = loader_.matchLocked(keys, valid_prefix, enable_storage_backend, request_id,
                                     skip_linear, load.groups, load.max_pages, load.stage_disk);
    }
    metrics_reporter_->reportCacheReuseTimeMetrics(result.reuse_time_metrics);
    return result;
}

template BlockTreeMatchResult BlockTreeCache::match(const CacheKeysType&, const std::function<bool(size_t)>&,
    bool, std::optional<int64_t>, bool, const MatchLoadOptions&);
template BlockTreeMatchResult BlockTreeCache::match(const BlockTreeKeys&, const std::function<bool(size_t)>&,
    bool, std::optional<int64_t>, bool, const MatchLoadOptions&);

BlockTreeMatchResult BlockTreeCache::matchThroughHost(const BlockTreeKeys& keys,
    const std::function<bool(size_t)>& valid_prefix, std::optional<int64_t> request_id,
    const MatchLoadOptions& load, bool enable_storage_backend) {
    BlockTreeMatchResult result;
    size_t lookup_end = 0;
    const auto& host = *load.host;
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
        result = loader_.matchThroughHostLocked(keys, valid_prefix, request_id, load.groups, load.max_pages,
            host.max_load_rows, enable_storage_backend && bool(host.lookup), lookup_end);
    }
    if (lookup_end) {
        block_tree_cache_detail::ScopeRollback release([&] {
            for (const auto& ref : result.matched_device_resources)
                groupSets()[ref.group_set_id]->unreferenceBlocks(ref);
        });
        const auto local = result.matched_recoverable_blocks;
        auto read = lookup_end == keys.size() ? host.lookup(keys, local)
            : host.lookup(BlockTreeKeys(keys.begin(), keys.begin() + lookup_end), local);
        std::static_pointer_cast<HostMatchContext>(result.async_context)->attach(std::move(read), host.allow_preview);
        release.dismiss();
    }
    metrics_reporter_->reportCacheReuseTimeMetrics(result.reuse_time_metrics);
    return result;
}

void HostMatchContext::attach(std::shared_ptr<HostMatchRead> read, bool allow_preview) {
    std::lock_guard lock(submission_mutex_);
    if (!submitted_) {
        read_ = std::move(read);
        allow_preview_ = allow_preview;
    }
}

bool HostMatchContext::planReady() const {
    std::lock_guard lock(submission_mutex_);
    return !done() && (!read_ || !read_->pending(allow_preview_));
}

std::optional<StagedHostAdmission> HostMatchContext::plan(BlockTreeCache& cache, bool local_only) {
    std::unique_lock state_lock(submission_mutex_);
    if (!selection_) return std::nullopt;
    if (local_only) {
        read_.reset();
        preview_.reset();
    }
    preview_ = read_ && allow_preview_ ? read_->reservedPages() : nullptr;
    auto warm = read_ && !preview_ ? read_->takeResidency() : nullptr;
    std::optional<StagedHostAdmission> result;
    {
        CacheLockGuard lock(cache.mutex_, *cache.metrics_reporter_, "claim_load_plan");
        if (preview_) result = cache.loader_.stageHostAdmissionLocked(*selection_, preview_);
        if (!result) {
            if (auto local = cache.loader_.completeHostAdmissionLocked(*selection_, warm)) {
                result.emplace();
                result->local = std::move(*local);
            }
        }
    }
    if (!result || !result->recovery_rows) {
        read_.reset();
        preview_.reset();
    }
    state_lock.unlock();
    if (result) cache.metrics_reporter_->reportCacheReuseTimeMetrics(result->local.reuse_time_metrics);
    return result;
}

std::optional<std::shared_ptr<LoadAsyncContext>> HostMatchContext::remoteCopy(BlockTreeCache& cache) {
    std::lock_guard state_lock(submission_mutex_);
    if (!read_) return std::shared_ptr<LoadAsyncContext>{};
    if (read_->pending(false)) return std::nullopt;
    auto confirmed = read_->takeResidency();
    auto preview = std::move(preview_);
    read_.reset();
    if (!confirmed) return std::shared_ptr<LoadAsyncContext>{};
    CacheLockGuard lock(cache.mutex_, *cache.metrics_reporter_, "prepare_staged_remote_load");
    return cache.loader_.prepareStagedRemoteLoadLocked(preview, confirmed, requestId());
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
                                    BlockTreeLoader::RemotePrefetchPreview on_preview,
                                    std::optional<std::chrono::milliseconds> timeout) {
    if (stopping_.load() || !config_.enable_host_cache || !config_.enable_remote_cache) {
        return false;
    }
    if (!selected_groups.empty() && selected_groups.size() != tree_->groupSets().size()) {
        throw std::invalid_argument("cache group selection does not match the tree topology");
    }
    return loader_.prefetchRemote(cache_keys, locally_matched_rows, valid_prefix, selected_groups, max_load_pages, request_id,
        timeout.value_or(std::chrono::milliseconds(config_.device_host_timeout_ms)),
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
                              size_t                                            remote_reuse_end,
                              const ReuseAccounting&                            accounting) {
    return insertImpl(cache_keys, resources, target_tier, is_resident, request_id, remote_reuse_begin, remote_reuse_end, accounting);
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
                                  size_t remote_reuse_end, const ReuseAccounting& accounting) {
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
                                            remote_reuse_end,
                                            accounting);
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
    const size_t initial_free =
        tree_->groupSets()[location->group_set_id]->pools().device[location->member_group_id]->freeBlocksNum();
    const size_t freed =
        evictor_
            .batchDropLocked(location->group_set_id, Tier::DEVICE, num_blocks, initial_free, location->member_group_id)
            .freed;
    BTC_LOG_DEBUG("tag=%.*s group_set[%zu] freed %zu/%zu device blocks",
                      static_cast<int>(group_tag.size()),
                      group_tag.data(),
                      location->group_set_id,
                      freed,
                      num_blocks);
    return static_cast<int>(freed);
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
                                     config_.device_watermark, triggered);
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
        scheduleCapacityCheck();
    }
}

}  // namespace rtp_llm
