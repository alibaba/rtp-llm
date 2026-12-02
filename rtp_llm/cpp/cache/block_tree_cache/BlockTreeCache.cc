#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheLockGuard.h"

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/FullPrefixInvariantScanner.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {

BlockTreeCache::BlockTreeCache(std::unique_ptr<BlockTree>                     tree,
                               BlockTreeCacheConfig                           config,
                               std::shared_ptr<StorageBackend>                storage_backend,
                               std::unique_ptr<BlockTransferDispatcher>       transfer_dispatcher,
                               std::unique_ptr<BlockTreeTaskPool>             task_pool,
                               std::shared_ptr<BlockTreeCacheMetricsReporter> metrics_reporter,
                               std::vector<GroupSetPtr>                       checkpoint_groups,
                               std::vector<GroupSetPtr>                       transfer_groups):
    config_(std::move(config)),
    tree_(std::move(tree)),
    checkpoint_groups_(std::move(checkpoint_groups)),
    transfer_groups_(std::move(transfer_groups)),
    storage_backend_(std::move(storage_backend)),
    transfer_dispatcher_(std::move(transfer_dispatcher)),
    task_pool_(std::move(task_pool)),
    metrics_reporter_(std::move(metrics_reporter)),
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
        config_.disk_cache_evict_max_pending_bytes),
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
    storer_(tree_.get(), evictor_, *metrics_reporter_, storage_backend_, [this](bool check_watermark) {
        onWorkflowSettledLocked(check_watermark);
    }) {
    metrics_reporter_->initEvictionMetricGroupTypes(tree_->groupSets());
    if (storage_backend_)
        storage_backend_->setStageMetricsReporter(metrics_reporter_);
}

bool BlockTreeCache::init() {
    if (initialized_) {
        RTP_LLM_LOG_ERROR("cache is already initialized");
        return false;
    }
    if (!task_pool_->start()) {
        RTP_LLM_LOG_ERROR("failed to start task pool, size=%d", config_.task_pool_size);
        return false;
    }
    RTP_LLM_LOG_INFO("initialized with %zu group sets, %zu reusable topology groups, "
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
        RTP_LLM_LOG_INFO("  group_set[%zu] type=%s host_pool=%s disk_pool=%s",
                         group_set->groupSetId(),
                         cacheGroupTypeName(group_set->groupType()),
                         group_set->hostPool() ? "enabled" : "null",
                         group_set->diskPool() ? "enabled" : "null");
    }
    if (config_.full_prefix_scan_interval_ms > 0) {
        auto scanner = std::make_unique<FullPrefixInvariantScanner>(
            *tree_, mutex_, config_.full_prefix_scan_interval_ms, metrics_reporter_.get());
        if (scanner->start()) {
            full_prefix_scanner_ = std::move(scanner);
            RTP_LLM_LOG_INFO("FULL prefix invariant scanner enabled, interval_ms=%ld",
                             config_.full_prefix_scan_interval_ms);
        }
    }
    initialized_ = true;
    return true;
}

BlockTreeCache::~BlockTreeCache() {
    full_prefix_scanner_.reset();
    RTP_LLM_LOG_INFO("destroying, closing load tickets...");
    shutdownLoads();
    if (storage_backend_) {
        storage_backend_->shutdown();
    }
    RTP_LLM_LOG_INFO("load tickets closed, draining cache tasks...");
    task_pool_->stopAdmission();
    transfer_dispatcher_->cancelPendingStagingTransfers();
    task_pool_->waitForIdle();
    // Task-body idleness does not imply asynchronous RPC/transfer completion.
    // Keep dispatcher and cache state alive until transfer callbacks return,
    // then drain the settlement tasks those callbacks submitted.
    transfer_dispatcher_->shutdown();
    task_pool_->waitForIdle();
    transfer_dispatcher_.reset();
    task_pool_.reset();
    RTP_LLM_LOG_INFO("destroyed");
}

void BlockTreeCache::shutdownLoads() {
    loader_.shutdown();
}

std::vector<std::shared_ptr<FrozenTask>> BlockTreeCache::frozenTasks() const {
    return transfer_dispatcher_ ? transfer_dispatcher_->frozenTasks() : std::vector<std::shared_ptr<FrozenTask>>{};
}

TransferTaskRegistry::ForgetResult BlockTreeCache::forgetLocalTransferCompletion(uint64_t trace_id, bool force) const {
    return transfer_dispatcher_ ? transfer_dispatcher_->forgetLocalCompletion(trace_id, force) :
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
        RTP_LLM_LOG_WARNING("per-rank block transfer failed: %s", result.status.ToString().c_str());
    }
    return result;
}

BlockTreeMatchResult BlockTreeCache::match(const CacheKeysType&               cache_keys,
                                           const std::function<bool(size_t)>& valid_prefix,
                                           bool                               enable_storage_backend,
                                           std::optional<int64_t>             request_id) {
    BlockTreeMatchResult                   result;
    std::vector<DropEvictionMetricRecord>  deferred_drop_metrics;
    block_tree_cache_detail::ScopeRollback flush_metrics([&]() noexcept {
        metrics_reporter_->reportEvictionDropBatchSafe(deferred_drop_metrics, tree_->groupSets());
    });
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
        auto           metrics_scope = evictor_.deferDropMetricsLocked(deferred_drop_metrics);
        result                       = loader_.matchLocked(cache_keys, valid_prefix, enable_storage_backend, request_id);
    }
    metrics_reporter_->reportCacheReuseTimeMetrics(result.reuse_time_metrics);
    return result;
}

std::shared_ptr<const PrefillDeviceCheckpoint>
BlockTreeCache::matchPrefillCheckpoint(const CacheKeysType&                             canonical_path,
                                       const std::vector<int>&                          tokens,
                                       size_t                                           stride,
                                       const std::vector<std::string>&                  required_tags,
                                       const std::function<bool(size_t, CacheKeyType)>& eligible,
                                       bool                                             allow_pending_parent,
                                       bool                                             device_only) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "match");
    return loader_.matchPrefillCheckpointLocked(
        canonical_path, tokens, stride, required_tags, eligible, allow_pending_parent, device_only);
}

PrefixMatchProbe BlockTreeCache::probePrefix(const CacheKeysType&             canonical_keys,
                                             const std::vector<int>&          request_tokens,
                                             size_t                           canonical_stride,
                                             const BlockTree::SourceIdentity& source_identity) {
    CacheLockGuard lock(mutex_, *metrics_reporter_, "probe_prefix");
    return tree_->probePrefix(canonical_keys, request_tokens, canonical_stride, source_identity);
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
                              const std::vector<std::vector<int>>&              token_segments) {
    size_t                                 resident_prefix_length = 0;
    StorageWriteTask                       storage_write;
    std::vector<DropEvictionMetricRecord>  deferred_drop_metrics;
    block_tree_cache_detail::ScopeRollback flush_metrics([&]() noexcept {
        metrics_reporter_->reportEvictionDropBatchSafe(deferred_drop_metrics, tree_->groupSets());
    });
    {
        CacheLockGuard lock(mutex_, *metrics_reporter_, "insert");
        auto           metrics_scope = evictor_.deferDropMetricsLocked(deferred_drop_metrics);
        storage_write                = storer_.storeLocked(cache_keys,
                                            resources,
                                            target_tier,
                                            is_resident,
                                            resident_prefix_length,
                                            request_id,
                                            remote_reuse_begin,
                                            remote_reuse_end,
                                            token_segments);
    }
    if (storage_write) {
        storage_backend_->write(std::move(storage_write));
    }
    return resident_prefix_length;
}

std::shared_ptr<const PrefillDeviceCheckpoint>
BlockTreeCache::pinPrefillCheckpoint(const std::weak_ptr<const PrefillDeviceCheckpoint>& candidate) const {
    // Serialize the weak reference promotion with the reclaim use-count check.
    const std::lock_guard<std::mutex> lock(mutex_);
    auto                              source = candidate.lock();
    return source && tree_->currentPrefillCheckpoint(*source) ? source : nullptr;
}

bool BlockTreeCache::publishPrefillCheckpoint(std::shared_ptr<PrefillDeviceCheckpoint> checkpoint,
                                              const std::vector<std::string>&          required_tags) {
    if (!checkpoint || checkpoint->pages.size() != required_tags.size())
        return false;
    for (size_t i = 0; i < required_tags.size(); ++i) {
        const auto& page = checkpoint->pages[i];
        if (page.tag != required_tags[i] || isNullBlockIdx(page.id) || !page.pool || page.in_tree)
            return false;
    }
    for (const auto& [slot, page] : checkpoint->history_pages) {
        if (isNullBlockIdx(page.id) || !page.pool || page.in_tree)
            return false;
    }
    CacheLockGuard lock(mutex_, *metrics_reporter_, "insert");
    const bool     inserted = tree_->insertPrefillCheckpoint(std::move(checkpoint));
    if (inserted && !checkpoint_groups_.empty())
        checkWatermark();
    return inserted;
}

namespace {
using Checkpoint = PrefillDeviceCheckpoint;

// Preserve terminal order and absolute history slots across snapshot replacements.
template<class MapPage>
std::shared_ptr<Checkpoint> mapCheckpoint(const Checkpoint& source, MapPage map) {
    auto out            = std::make_shared<Checkpoint>();
    out->endpoint       = source.endpoint;
    out->canonical_path = source.canonical_path;
    out->key            = source.key;
    out->edge_tokens    = source.edge_tokens;
    for (const auto& page : source.pages) {
        auto dest = map(page);
        if (!dest)
            return {};
        out->pages.push_back(std::move(*dest));
    }
    for (const auto& [slot, page] : source.history_pages) {
        auto dest = map(page);
        if (!dest)
            return {};
        out->history_pages.emplace_back(slot, std::move(*dest));
    }
    return out;
}

CacheCopyError checkpointTransferError(const TransferResult& result, size_t count) {
    auto error = result.copy_error;
    if (!result.block_errors.empty()) {
        if (result.block_errors.size() != count)
            return CacheCopyError::COPY_FAILED;
        error = *std::max_element(result.block_errors.begin(), result.block_errors.end());
    }
    if (error == CacheCopyError::NONE && (!result.ok() || !result.buffer_safe))
        return CacheCopyError::COPY_FAILED;
    return error;
}

void submitCheckpointTransfer(BlockTransferDispatcher&            dispatcher,
                              TransferTask                        task,
                              const char*                         operation,
                              std::function<void(CacheCopyError)> settle) {
    const auto count   = task.descriptors().size();
    const auto claimed = std::make_shared<std::atomic<bool>>(false);
    try {
        dispatcher.runTransfer(
            std::move(task),
            [claimed, count, settle](TransferResult result) {
                if (!claimed->exchange(true))
                    settle(checkpointTransferError(result, count));
            },
            operation);
        return;
    } catch (const std::exception& error) {
        if (claimed->exchange(true))
            throw;  // Preserve exceptions from inline business settlement.
        RTP_LLM_LOG_WARNING("%s submission failed: %s", operation, error.what());
    } catch (...) {
        if (claimed->exchange(true))
            throw;
        RTP_LLM_LOG_WARNING("%s submission failed", operation);
    }
    settle(CacheCopyError::COPY_FAILED);
}
}  // namespace

void BlockTreeCache::restorePrefillCheckpoint(std::shared_ptr<const Checkpoint>                      source,
                                              std::function<void(std::shared_ptr<const Checkpoint>)> done) {
    if (!source || source->pages.empty()
        || (!checkpoint_groups_.empty() && source->pages.size() != checkpoint_groups_.size())) {
        done({});
        return;
    }
    bool device_only = true;
    auto available   = [&](const Checkpoint::Page& page) {
        device_only &= page.tier() == Tier::DEVICE;
        return page.available();
    };
    for (size_t i = 0; i < source->pages.size(); ++i) {
        const auto& page = source->pages[i];
        if (!available(page)
            || (!checkpoint_groups_.empty() && page.tag != checkpoint_groups_[i]->groupTags().front())) {
            done({});
            return;
        }
    }
    for (const auto& history : source->history_pages) {
        if (!available(history.second)) {
            done({});
            return;
        }
    }
    if (device_only) {
        done(std::move(source));
        return;
    }
    std::vector<TransferDescriptor> host_reads, disk_reads;
    auto dest = mapCheckpoint(*source, [&](const Checkpoint::Page& page) -> std::optional<Checkpoint::Page> {
        if (page.tier() == Tier::DEVICE)
            return page.retain();
        const auto& backing = *page.backing;
        auto        pool    = backing.group->devicePools().front();
        auto        block   = pool->malloc();
        if (!block)
            return {};
        Checkpoint::Page out(page.tag, *block, pool);
        out.promote();
        out.source_tier = backing.medium;
        const auto id   = backing.group->groupSetId();
        if (backing.medium == Tier::DISK)
            disk_reads.emplace_back(TransferDescriptor::diskToDevice(id, backing.block, {*block}));
        else
            host_reads.emplace_back(TransferDescriptor::hostToDevice(id, backing.block, {*block}));
        return out;
    });
    if (!dest) {
        done({});
        return;
    }
    struct Read {
        std::shared_ptr<const Checkpoint> source, dest;
        CacheCopyError                    host_error{}, disk_error{};
        std::atomic<int>                  pending{0};
    };
    auto read     = std::make_shared<Read>();
    read->source  = std::move(source);
    read->dest    = std::move(dest);
    read->pending = static_cast<int>(!host_reads.empty()) + static_cast<int>(!disk_reads.empty());
    auto settle   = [this, read, done = std::move(done)](CacheCopyError& tier_error, CacheCopyError error) {
        tier_error = error;
        if (--read->pending != 0)
            return;
        const auto failure = std::max(read->host_error, read->disk_error);
        bool       current = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (auto* leaf = tree_->currentPrefillCheckpoint(*read->source)) {
                current = true;
                if (failure == CacheCopyError::CRC_MISMATCH)
                    tree_->dropPrefillCheckpoint(leaf);
                else if (failure != CacheCopyError::NONE)
                    leaf->checkpoint_read_error = failure;
            }
        }
        done(current && failure == CacheCopyError::NONE ? read->dest : nullptr);
    };
    if (!host_reads.empty())
        submitCheckpointTransfer(
            *transfer_dispatcher_,
            TransferTask(std::move(host_reads), std::chrono::milliseconds(config_.host_cache_sync_timeout_ms)),
            "prefill_checkpoint_load",
            [read, settle](CacheCopyError error) { settle(read->host_error, error); });
    if (!disk_reads.empty())
        submitCheckpointTransfer(
            *transfer_dispatcher_,
            TransferTask(std::move(disk_reads), std::chrono::milliseconds(config_.disk_cache_sync_timeout_ms)),
            "prefill_checkpoint_load",
            [read, settle](CacheCopyError error) { settle(read->disk_error, error); });
}

void BlockTreeCache::scheduleCheckpointDemotionsLocked(Tier tier) {
    if (checkpoint_groups_.empty() || tree_->prefillCheckpoints().empty() || checkpoint_demotion_pending_)
        return;
    const Tier target = tier == Tier::DEVICE && config_.enable_host_cache ? Tier::HOST :
                        tier == Tier::HOST && config_.enable_disk_cache   ? Tier::DISK :
                                                                            Tier::NONE;
    for (size_t i = 0; i < checkpoint_groups_.size(); ++i) {
        const auto& route = checkpoint_groups_[i];
        auto*       pool  = tier == Tier::DEVICE ? static_cast<IBlockPool*>(route->devicePools().front().get()) :
                            tier == Tier::HOST   ? static_cast<IBlockPool*>(route->hostPool().get()) :
                                                   static_cast<IBlockPool*>(route->diskPool().get());
        if (!pool || !pool->totalBlocksNum())
            continue;
        const auto watermark = (route->groupType() == CacheGroupType::FULL ? config_.fullWatermarkForTier(tier) :
                                                                             std::optional<TierWatermark>{})
                                   .value_or(config_.watermarkForTier(tier));
        const auto used   = pool->usedBlocksNum();
        const auto total  = pool->totalBlocksNum();
        auto&      active = checkpoint_watermarks_[{i, tier}];
        if (used <= total * watermark.low_ratio)
            active = false;
        else if (used >= total * watermark.high_ratio)
            active = true;
        if (!active)
            continue;
        for (auto* node : tree_->prefillCheckpoints()) {
            if (i >= node->prefill_checkpoint->pages.size() || node->prefill_checkpoint->pages[i].tier() != tier)
                continue;
            if (demotePrefillCheckpointGroupLocked(node, i, target))
                return;
        }
    }
}

bool BlockTreeCache::demotePrefillCheckpointGroupLocked(TreeNode* node, size_t route_index, Tier target) {
    if (!node || !node->prefill_checkpoint || checkpoint_demotion_pending_ || route_index >= checkpoint_groups_.size())
        return false;
    const auto& route    = checkpoint_groups_[route_index];
    const auto& snapshot = node->prefill_checkpoint;
    if (snapshot.use_count() != 1 || route_index >= snapshot->pages.size())
        return false;
    const auto& page = snapshot->pages[route_index];
    const Tier  tier = page.tier();
    if (page.tag != route->groupTags().front())
        return false;
    if (target == Tier::NONE) {
        tree_->dropPrefillCheckpoint(node);
        return true;
    }
    if (!config_.isTierEnabled(target)
        || !((tier == Tier::DEVICE && target == Tier::HOST) || (tier == Tier::HOST && target == Tier::DISK)))
        return false;
    std::vector<TransferDescriptor> writes;
    auto dest = mapCheckpoint(*snapshot, [&](const Checkpoint::Page& page) -> std::optional<Checkpoint::Page> {
        if (page.tag != route->groupTags().front())
            return page.retain();
        if (!page.available() || page.tier() != tier)
            return {};
        auto lower = std::make_shared<Checkpoint::Backing>(route, target);
        if (isNullBlockIdx(lower->block))
            return {};
        if (tier == Tier::DEVICE)
            writes.emplace_back(TransferDescriptor::deviceToHost(route->groupSetId(), {page.id}, lower->block));
        else
            writes.emplace_back(TransferDescriptor::hostToDisk(route->groupSetId(), page.backing->block, lower->block));
        return Checkpoint::Page(page.tag, std::move(lower));
    });
    if (!dest)
        return false;
    const auto timeout =
        target == Tier::DISK ? config_.disk_cache_evict_timeout_ms : config_.host_cache_sync_timeout_ms;
    checkpoint_demotion_pending_ = task_pool_->submit(
        BlockTreeTaskClass::BACKGROUND,
        [this, source = snapshot, dest = std::move(dest), timeout, writes = std::move(writes)]() mutable {
            submitCheckpointTransfer(
                *transfer_dispatcher_,
                TransferTask(std::move(writes), std::chrono::milliseconds(timeout)),
                "prefill_checkpoint_evict",
                [this, source = std::move(source), dest = std::move(dest)](CacheCopyError error) mutable {
                    std::lock_guard<std::mutex> lock(mutex_);
                    checkpoint_demotion_pending_ = false;
                    auto* node                   = tree_->currentPrefillCheckpoint(*source);
                    if (error == CacheCopyError::NONE && node) {
                        node->prefill_checkpoint = std::move(dest);
                        source.reset();
                        checkWatermark();
                    }
                });
        });
    return checkpoint_demotion_pending_;
}

int BlockTreeCache::evictForGroup(std::string_view group_tag, size_t num_blocks) {
    size_t                                 group_set_id = 0;
    size_t                                 precise       = 0;
    size_t                                 reclaimed    = 0;
    std::vector<DropEvictionMetricRecord>  deferred_drop_metrics;
    block_tree_cache_detail::ScopeRollback flush_metrics([&]() noexcept {
        metrics_reporter_->reportEvictionDropBatchSafe(deferred_drop_metrics, tree_->groupSets());
    });
    {
        CacheLockGuard lock(mutex_,
                            "force_drop",
                            CacheStageContext::forLock(metrics_reporter_.get(), "force_drop", Tier::DEVICE, Tier::NONE));
        if (!config_.isTierEnabled(Tier::DEVICE)) {
            return 0;
        }
        precise = tree_->reclaimPrefillCheckpoints(group_tag, num_blocks);
        if (precise == num_blocks) {
            return static_cast<int>(precise);
        }
        const ReusableGroupLocation* location = tree_->reusableGroupLocation(group_tag);
        if (location == nullptr) {
            return static_cast<int>(precise);
        }
        group_set_id       = location->group_set_id;
        auto metrics_scope = evictor_.deferDropMetricsLocked(deferred_drop_metrics);
        reclaimed          = evictor_.reclaimDeviceBlocksLocked(group_set_id, location->member_group_id, num_blocks - precise);
    }
    RTP_LLM_LOG_DEBUG("tag=%.*s group_set[%zu] reclaimed %zu/%zu device blocks",
                      static_cast<int>(group_tag.size()),
                      group_tag.data(),
                      group_set_id,
                      reclaimed,
                      num_blocks);
    return static_cast<int>(precise + reclaimed);
}

BlockIndicesType BlockTreeCache::matchedBlocksForGroup(std::string_view                      group_tag,
                                                       const std::vector<MultiNodeResource>& matched_resources) const {
    return loader_.matchedBlocksForGroup(group_tag, matched_resources);
}

CacheStats BlockTreeCache::getStats() const {
    CacheLockGuard              lock(mutex_, *metrics_reporter_, "other");
    CacheStats                  stats;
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

BlockTreeKeySnapshot BlockTreeCache::getKeySnapshot(int64_t latest_version) const {
    CacheLockGuard              lock(mutex_, *metrics_reporter_, "snapshot");
    BlockTreeKeySnapshot        snapshot;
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
    if (check_watermark) {
        checkWatermark();
    }
}

void BlockTreeCache::checkWatermark() {
    for (Tier tier : {Tier::DISK, Tier::HOST, Tier::DEVICE}) {
        const auto watermark = config_.watermarkForTier(tier);
        if (!config_.isTierEnabled(tier)) {
            continue;
        }
        scheduleCheckpointDemotionsLocked(tier);
        evictor_.scheduleWatermarkEvictionsLocked(tier, watermark, config_.fullWatermarkForTier(tier));
    }
}

}  // namespace rtp_llm
