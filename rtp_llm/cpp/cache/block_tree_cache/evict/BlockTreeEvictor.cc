#include "rtp_llm/cpp/cache/block_tree_cache/metrics/CacheLockGuard.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/BlockTreeEvictor.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/CompletionStage.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/metrics/BlockTreeCacheMetricsReporter.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/EvictionTaskRunner.h"
#include "rtp_llm/cpp/cache/block_tree_cache/evict/SharedEvictionCandidates.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm {

BlockTreeEvictor::BlockTreeEvictor(BlockTree*                     tree,
                                   const BlockTreeCacheConfig&    config,
                                   const BlockTransferDispatcher* transfer_dispatcher,
                                   BlockTreeTaskPool*             task_pool,
                                   BlockTreeCacheMetricsReporter& metrics_reporter,
                                   std::mutex&                    mutex,
                                   std::function<void()>          schedule_capacity_check):
    tree_(tree),
    config_(config),
    task_pool_(task_pool),
    metrics_reporter_(&metrics_reporter),
    mutex_(&mutex),
    schedule_capacity_check_(std::move(schedule_capacity_check)),
    task_runner_(
        std::make_unique<EvictionTaskRunner>(tree->groupSets(), transfer_dispatcher, task_pool, metrics_reporter)),
    watermark_strategies_{
        WatermarkEvictionStrategy::create(Tier::DEVICE, config, tree->groupSets().size(), metrics_reporter),
        WatermarkEvictionStrategy::create(Tier::HOST, config, tree->groupSets().size(), metrics_reporter),
        WatermarkEvictionStrategy::create(Tier::DISK, config, tree->groupSets().size(), metrics_reporter)},
    on_demand_strategy_(metrics_reporter) {
    initEvictionCandidates();
}

void BlockTreeEvictor::initEvictionCandidates() {
    group_contexts_.resize(tree_->groupSets().size());
    for (size_t group_set_id = 0; group_set_id < tree_->groupSets().size(); ++group_set_id) {
        auto& group_context = group_contexts_[group_set_id];
        group_context.device =
            std::make_unique<EvictionCandidates>(*tree_, group_set_id, Tier::DEVICE, config_.device_eviction_policy);
        group_context.host =
            std::make_unique<EvictionCandidates>(*tree_, group_set_id, Tier::HOST, config_.host_eviction_policy);
        group_context.disk =
            std::make_unique<EvictionCandidates>(*tree_, group_set_id, Tier::DISK, config_.disk_eviction_policy);
        group_context.next_device_evict_log.resize(tree_->groupSets()[group_set_id]->devicePools().size());
    }
    for (const auto& [tier, pool_configs] : config_.tier_pools) {
        if (!config_.isTierEnabled(tier)) {
            continue;
        }
        for (const auto& pool_config : pool_configs) {
            if (pool_config.group_tags.size() < 2) {
                continue;
            }
            const IBlockPool*                shared_pool = nullptr;
            std::vector<EvictionCandidates*> candidate_sets;
            for (const auto& group_tag : pool_config.group_tags) {
                const auto* location = tree_->reusableGroupLocation(group_tag);
                if (!location) {
                    continue;
                }
                const auto&       group_set   = *tree_->groupSets()[location->group_set_id];
                const IBlockPool* member_pool = tier == Tier::DEVICE ?
                                                    group_set.devicePools().at(location->member_group_id).get() :
                                                    group_set.hostOrDiskPool(tier);
                RTP_LLM_CHECK_WITH_INFO(member_pool && (!shared_pool || shared_pool == member_pool),
                                        "shared %s pool binding mismatch for %s",
                                        tierName(tier),
                                        group_tag.c_str());
                shared_pool                = member_pool;
                auto* group_set_candidates = candidatesFor(location->group_set_id, tier);
                if (std::find(candidate_sets.begin(), candidate_sets.end(), group_set_candidates)
                    == candidate_sets.end()) {
                    candidate_sets.push_back(group_set_candidates);
                }
            }
            if (shared_pool && (tier == Tier::DEVICE || candidate_sets.size() > 1)) {
                std::sort(candidate_sets.begin(), candidate_sets.end(), [](auto* a, auto* b) {
                    return a->groupSetId() < b->groupSetId();
                });
                shared_candidates_.emplace_back(shared_pool, std::move(candidate_sets));
            }
        }
    }
}

BlockTreeEvictor::~BlockTreeEvictor() {
    for (const auto& [pool, count] : pending_release_counts_) {
        RTP_LLM_CHECK_WITH_INFO(count == 0,
                                "pending eviction releases remain: pool=%s address=%p count=%zu",
                                pool ? pool->poolName().c_str() : "<null>",
                                static_cast<void*>(pool),
                                count);
    }
}

EvictionCandidates* BlockTreeEvictor::candidatesFor(size_t group_set_id, Tier tier) const {
    switch (tier) {
        case Tier::DEVICE:
            return group_contexts_[group_set_id].device.get();
        case Tier::HOST:
            return group_contexts_[group_set_id].host.get();
        case Tier::DISK:
            return group_contexts_[group_set_id].disk.get();
        default:
            return nullptr;
    }
}

void BlockTreeEvictor::suspendCandidate(TreeNode* node, size_t group_set_id, Tier source_tier) {
    if (auto* candidates = candidatesFor(group_set_id, source_tier)) {
        candidates->suspend(node);
    }
}

void BlockTreeEvictor::admitCandidate(TreeNode* node, size_t group_set_id, Tier target_tier) {
    if (auto* candidates = candidatesFor(group_set_id, target_tier)) {
        candidates->admit(node);
    }
}

void BlockTreeEvictor::updateFullCandidate(TreeNode* parent) {
    if (parent == nullptr || parent->parent == nullptr) {
        return;
    }
    for (auto& group_set : tree_->groupSets()) {
        updateFullCandidate(parent, group_set->groupSetId());
    }
}

void BlockTreeEvictor::updateFullCandidate(TreeNode* node, size_t group_set_id) {
    if (node == nullptr || node->parent == nullptr
        || tree_->groupSets()[group_set_id]->groupType() != CacheGroupType::FULL) {
        return;
    }
    const GroupSetResource& resource = node->group_set_resources[group_set_id];
    const Tier              tier     = resource.getTopTier();
    if (resource.transfer_state != GroupSetTransferState::IDLE) {
        suspendCandidate(node, group_set_id, tier);
        return;
    }
    admitCandidate(node, group_set_id, tier);
}

void BlockTreeEvictor::onLoaded(TreeNode* node, size_t group_set_id) {
    GroupSetResource& resource                    = node->group_set_resources[group_set_id];
    const int64_t     tier_enter_time_us          = currentTimeUs();
    resource.candidate_meta.admission_seq         = ++admission_seq_;
    resource.candidate_meta.tier_enter_time_us    = tier_enter_time_us;
    resource.candidate_meta.last_access_time_us   = tier_enter_time_us;
    resource.candidate_meta.tier_last_hit_time_us = 0;
    admitCandidate(node, group_set_id, Tier::DEVICE);
    updateFullCandidate(node->parent, group_set_id);
}

// ---- Semantic events ----
void BlockTreeEvictor::onInserted(const BlockTreeInsertResult& result) {
    updatePendingReleaseBlocks(result.revoked_evictions, /*reserve=*/false, /*revoked=*/true);
    for (TreeNode* node : result.newly_resident_nodes) {
        removeAllCandidatesForNode(node);
    }
    for (const auto& candidate : result.replaced_candidates) {
        suspendCandidate(candidate.node, candidate.group_set_id, candidate.source_tier);
    }
    for (const auto& adopted : result.adopted_nodes) {
        for (size_t group_set_id : adopted.second) {
            const int64_t     insert_time_us              = currentTimeUs();
            GroupSetResource& resource                    = adopted.first->group_set_resources[group_set_id];
            resource.candidate_meta.last_access_seq       = nextAccessSeq();
            resource.candidate_meta.admission_seq         = ++admission_seq_;
            resource.candidate_meta.hit_count             = 0;
            resource.candidate_meta.tier_last_hit_time_us = 0;
            resource.candidate_meta.last_access_time_us   = insert_time_us;
            resource.candidate_meta.tier_enter_time_us    = insert_time_us;
            admitCandidate(adopted.first, group_set_id, resource.getTopTier());
            updateFullCandidate(adopted.first->parent, group_set_id);
        }
    }

    for (TreeNode* node : result.inserted_nodes) {
        const uint64_t access         = nextAccessSeq();
        const uint64_t admit          = ++admission_seq_;
        const int64_t  insert_time_us = currentTimeUs();
        for (auto& group_set : tree_->groupSets()) {
            const size_t      group_set_id                = group_set->groupSetId();
            GroupSetResource& resource                    = node->group_set_resources[group_set_id];
            resource.candidate_meta.last_access_seq       = access;
            resource.candidate_meta.admission_seq         = admit;
            resource.candidate_meta.hit_count             = 0;
            resource.candidate_meta.tier_last_hit_time_us = 0;
            resource.candidate_meta.last_access_time_us   = insert_time_us;
            resource.candidate_meta.tier_enter_time_us    = insert_time_us;
            admitCandidate(node, group_set_id, resource.getTopTier());
        }
    }

    updateFullCandidate(result.inserted_nodes.empty() ? nullptr : result.inserted_nodes.front()->parent);
}

uint64_t BlockTreeEvictor::nextAccessSeq() {
    return ++access_seq_;
}

void BlockTreeEvictor::onMatched(TreeNode* node, size_t group_set_id) {
    if (auto* candidates = candidatesFor(group_set_id, node->group_set_resources[group_set_id].getTopTier())) {
        candidates->onMatched(node);
    }
}

CandidateStats BlockTreeEvictor::candidateStats() const {
    CandidateStats stats;
    for (const auto& group_context : group_contexts_) {
        stats.device_candidates += group_context.device->size();
        stats.host_candidates += group_context.host->size();
        stats.disk_candidates += group_context.disk->size();
    }
    return stats;
}

size_t BlockTreeEvictor::candidateCount(size_t group_set_id, Tier tier) const {
    const auto* candidates = candidatesFor(group_set_id, tier);
    return candidates ? candidates->size() : 0;
}

std::vector<TreeNode*> BlockTreeEvictor::candidateNodes(size_t group_set_id, Tier tier) const {
    const auto* candidates = candidatesFor(group_set_id, tier);
    return candidates ? candidates->nodes() : std::vector<TreeNode*>{};
}

EvictionVictimMetrics BlockTreeEvictor::getAndResetEvictionVictimMetrics() const {
    return eviction_victim_metrics_.getAndReset();
}

EvictionVictimCounters* BlockTreeEvictor::getEvictionVictimCounters(EvictionVictimTrigger trigger,
                                                                    Tier                  tier,
                                                                    CacheGroupType        group_type,
                                                                    bool                  drop) {
    return metrics_reporter_->enabled() ? &eviction_victim_metrics_.at(trigger, tier, group_type, drop) : nullptr;
}

void BlockTreeEvictor::logZeroDeviceEvictLocked(size_t group_set_id,
                                                size_t member_group_id,
                                                size_t required_blocks,
                                                size_t rejected_candidate_count) {
    auto&      group_context = group_contexts_[group_set_id];
    auto&      next_log      = group_context.next_device_evict_log[member_group_id];
    const auto now        = std::chrono::steady_clock::now();
    if (now < next_log) {
        return;
    }
    next_log = now + std::chrono::seconds(5);

    const auto& group_set  = tree_->groupSets()[group_set_id];
    const auto& pool       = group_set->devicePools()[member_group_id];
    const auto  stats      = pool->referenceStats();
    const auto  candidate_count        = group_context.device->size();
    const bool  has_unfrozen_candidate = group_context.device->hasUnfrozenDeviceCandidate();
    // A candidate covers at most one block in the requested member pool. The
    // difference is only a lower bound, since candidates may share blocks or hold other references.
    const auto cache_only_outside_heap_min =
        stats.tree.cache_only_blocks - std::min(stats.tree.cache_only_blocks, candidate_count);
    const auto   pending                   = pending_release_counts_.find(pool.get());
    const size_t pending_eviction_releases = pending == pending_release_counts_.end() ? 0 : pending->second;

    // Reference counts can overlap. Candidate counts are tree nodes, not physical blocks.
    RTP_LLM_LOG_WARNING(
        "BTC on-demand DEVICE evict freed no blocks: pool=%s group_set=%zu group_type=%s required_blocks=%zu "
        "total_blocks=%zu free_blocks=%zu active_blocks=%zu cache_only_blocks=%zu cache_only_outside_heap_min=%zu "
        "device_candidate_nodes=%zu has_unfrozen_candidate=%d rejected_candidate_nodes=%zu pending_eviction_releases=%zu "
        "cache_ref_blocks=%zu load_ref_blocks=%zu eviction_ref_blocks=%zu "
        "frozen_ref_blocks=%zu request_ref_blocks=%zu remote_connector_ref_blocks=%zu pd_connector_ref_blocks=%zu",
        pool->poolName().c_str(),
        group_set_id,
        metricCacheGroupTypeName(group_set->groupType()),
        required_blocks,
        stats.tree.total_blocks,
        stats.tree.free_blocks,
        stats.tree.active_blocks,
        stats.tree.cache_only_blocks,
        cache_only_outside_heap_min,
        candidate_count,
        has_unfrozen_candidate,
        rejected_candidate_count,
        pending_eviction_releases,
        stats.tree.blocksWithRef(BlockTreeRefType::CACHE),
        stats.tree.blocksWithRef(BlockTreeRefType::LOAD),
        stats.tree.blocksWithRef(BlockTreeRefType::EVICT),
        stats.tree.blocksWithRef(BlockTreeRefType::FROZEN),
        stats.request_ref_blocks,
        stats.remote_connector_ref_blocks,
        stats.pd_connector_ref_blocks);
}

EvictionBatchResult BlockTreeEvictor::batchDropLocked(size_t                group_set_id,
                                                      Tier                  source_tier,
                                                      size_t                required_block_count,
                                                      std::optional<size_t> initial_free,
                                                      std::optional<size_t> member_group_id) {
    const auto& group_set          = *tree_->groupSets()[group_set_id];
    auto*       watermark_strategy = initial_free ? nullptr : watermarkStrategy(source_tier);
    const bool  device_request     = initial_free && source_tier == Tier::DEVICE;
    const auto*      pool               = source_tier == Tier::DEVICE && member_group_id ?
                                              group_set.devicePools()[*member_group_id].get() :
                                              group_set.hostOrDiskPool(source_tier);
    const size_t     batch_limit = watermark_strategy ?
                                       watermark_strategy->evictionBatchSize(group_set, required_block_count) :
                                       required_block_count;
    DropBatchContext context;
    context.watermark_drop = watermark_strategy != nullptr;
    context.drop_pool      = initial_free && !device_request ? pool : nullptr;
    EvictionBatchResult result{required_block_count};
    auto                drop_mode = DropMode::CASCADE;
    const auto          pool_position     = std::find_if(shared_candidates_.begin(),
                                            shared_candidates_.end(),
                                            [pool](const auto& candidates) { return candidates.usesPool(pool); });
    const auto*         shared_candidates = pool_position == shared_candidates_.end() ? nullptr : &*pool_position;
    if (shared_candidates) {
        context.drop_pool = pool;
    }
    const size_t pool_free_before    = shared_candidates && watermark_strategy ? pool->freeBlocksNum() : 0;
    size_t       remaining_watermark = required_block_count;
    for (size_t drops = 0; result.freed < batch_limit && (device_request || drops < batch_limit);) {
        const bool may_drop_again = device_request || drops + 1 < batch_limit;
        auto task = chooseDropTask(group_set_id, source_tier, context, drop_mode, may_drop_again, shared_candidates);
        if (!task) {
            if (device_request && drop_mode == DropMode::CASCADE
                && (shared_candidates || group_set.groupType() != CacheGroupType::FULL)) {
                drop_mode = DropMode::PRIMARY_ONLY;
                context.rejected_prefix_scope.reset();
                context.rejected_candidates.clear();
                context.shared_rejections.clear();
                context.endpoint_matchable.clear();
                continue;
            }
            break;
        }
        runDropTask(std::move(*task), &context);
        ++drops;
        result.dropped = true;
        if (watermark_strategy) {
            remaining_watermark = watermark_strategy->computeWatermarkEvictCount(group_set, pending_release_counts_);
            if (shared_candidates) {
                const auto free = pool->freeBlocksNum();
                result.freed    = free - std::min(free, pool_free_before);
                if (!remaining_watermark
                    || (source_tier == Tier::DEVICE
                        && group_set.devicePools()[watermark_strategy->watermarkDeviceMember(group_set_id)].get()
                               != pool)) {
                    break;
                }
            } else {
                result.freed =
                    std::max(result.freed, required_block_count - std::min(required_block_count, remaining_watermark));
            }
        } else {
            const size_t current_free = pool->freeBlocksNum();
            result.freed              = current_free - std::min(current_free, *initial_free);
        }
    }
    context.rejected_prefix_scope.reset();
    if (watermark_strategy) {
        result.needs_next_batch = watermark_strategy->finishBatchDrop(group_set, result);
        result.needs_next_batch |= shared_candidates && remaining_watermark && result.freed > 0;
    } else {
        on_demand_strategy_.finishBatchDrop(source_tier, group_set, result);
        if (device_request && result.freed == 0 && result.required != 0) {
            size_t rejected = context.rejected_candidates.size();
            for (const auto& rejections : context.shared_rejections) {
                rejected += rejections.rejected_candidates.size();
            }
            logZeroDeviceEvictLocked(group_set_id, *member_group_id, result.required, rejected);
        }
    }
    return result;
}

bool BlockTreeEvictor::submitEvictionTask(std::vector<TransferDescriptor>    descriptors,
                                          std::vector<EvictionTimingMetrics> timings) {
    const auto timeout =
        std::chrono::milliseconds(descriptors.front().source_tier == Tier::HOST ? config_.host_to_disk_timeout_ms :
                                                                                  config_.device_host_timeout_ms);
    auto task_ptr =
        std::make_shared<EvictionTransferTask>(TransferTask(std::move(descriptors), timeout), std::move(timings));
    updatePendingRelease(task_ptr->descriptors(), true);
    for (size_t i = 0; i < task_ptr->descriptors().size(); ++i) {
        const auto& desc = task_ptr->descriptors()[i];
        group_contexts_[desc.group_set_id].pending_timings.emplace(std::make_pair(desc.node, desc.generation),
                                                                   task_ptr->timings[i]);
    }
    if (!task_runner_->submit(task_ptr,
                              [this, task_ptr](bool success) { scheduleEvictionSettlement(task_ptr, success); })) {
        for (const auto& desc : task_ptr->descriptors()) {
            group_contexts_[desc.group_set_id].pending_timings.erase({desc.node, desc.generation});
        }
        updatePendingRelease(task_ptr->descriptors(), false);
        unreferenceTargetBlocks(task_ptr->descriptors());
        metrics_reporter_->reportEvictionFinished(*task_ptr, tree_->groupSets(), false, {}, 0);
        return false;
    }
    for (const auto& desc : task_ptr->descriptors()) {
        auto& resource = desc.node->group_set_resources[desc.group_set_id];
        suspendCandidate(desc.node, desc.group_set_id, desc.source_tier);
        resource.eviction_access_seq = resource.candidate_meta.last_access_seq;
        resource.transfer_state      = GroupSetTransferState::EVICTING;
    }
    return true;
}

size_t BlockTreeEvictor::batchEvictLocked(size_t group_set_id, Tier source_tier, size_t max_victim_count) {
    auto* watermark_strategy = watermarkStrategy(source_tier);
    if (!watermark_strategy || watermark_strategy->targetTier() == Tier::NONE) {
        return 0;
    }
    const Tier  target_tier = watermark_strategy->targetTier();
    const auto& group_set   = *tree_->groupSets()[group_set_id];
    auto*       counters =
        getEvictionVictimCounters(EvictionVictimTrigger::WATERMARK, source_tier, group_set.groupType(), /*drop=*/false);
    auto batch =
        candidatesFor(group_set_id, source_tier)->chooseTransferVictims(target_tier, max_victim_count, counters);
    if (batch.descriptors.empty()) {
        return 0;
    }
    const size_t victim_count = batch.descriptors.size();
    auto*        target_pool = group_set.hostOrDiskPool(target_tier);
    const auto   target_blocks =
        target_pool ? target_pool->reserveTreeBlocks(victim_count, BlockTreeRefType::EVICT) : std::nullopt;
    if (!target_blocks) {
        RTP_LLM_INTERVAL_LOG(5,
                             WARN,
                             "eviction target allocation failed: group_set=%zu source=%s target=%s blocks=%zu "
                             "target_pool=%s",
                             group_set_id,
                             tierName(source_tier),
                             tierName(target_tier),
                             victim_count,
                             target_pool ? target_pool->debugString().c_str() : "<null>");
        metrics_reporter_->reportEvictionFinished(
            EvictionTransferTask(TransferTask(std::move(batch.descriptors), std::chrono::milliseconds(0)),
                                 std::move(batch.timings)),
            tree_->groupSets(),
            false,
            {},
            0);
        return 0;
    }
    for (size_t i = 0; i < victim_count; ++i) {
        batch.descriptors[i].target_blocks = {(*target_blocks)[i]};
    }
    return submitEvictionTask(std::move(batch.descriptors), std::move(batch.timings)) ? victim_count : 0;
}

void BlockTreeEvictor::scheduleEvictionSettlement(std::shared_ptr<const EvictionTransferTask> task, bool success) {
    auto stage_context = CacheStageContext::forTransfer(*metrics_reporter_, task->transfer_task, "evict");
    auto timers        = CompletionStageTimers::create(stage_context);
    auto settle        = [this, task = std::move(task), success, stage_context, timers]() noexcept {
        timers.finishQueue(success);
        block_tree_cache_detail::ScopeRollback finish([&] { timers.finish(success); });
        auto execute = TransferStageTimer::scope(stage_context, "completion_execute", "business_completion", success);
        size_t            cancelled_blocks           = 0;
        bool              has_valid_eviction;
        std::vector<bool> skip_eviction_metrics;
        skip_eviction_metrics.reserve(task->descriptors().size());
        const auto&        descriptor = task->descriptors().front();
        TransferStageTimer watermark_timer;
        {
            CacheLockGuard lock(*mutex_, "watermark", stage_context);
            has_valid_eviction =
                settleEvictLocked(task->descriptors(), success, cancelled_blocks, skip_eviction_metrics, stage_context);
            watermark_timer = TransferStageTimer(stage_context, "completion_watermark", "business_completion");
            if (!success) {
                watermarkStrategy(descriptor.source_tier)->stopWatermark(descriptor.group_set_id);
            }
        }
        if (success && has_valid_eviction) {
            schedule_capacity_check_();
        } else {
            scheduleWatermarkEvictions(descriptor.source_tier);
        }
        watermark_timer.finish(success);
        if (has_valid_eviction) {
            auto metrics =
                TransferStageTimer::scope(stage_context, "completion_metrics", "business_completion", success);
            metrics_reporter_->reportEvictionFinished(
                *task, tree_->groupSets(), success, skip_eviction_metrics, cancelled_blocks);
        }
    };

    if (!task_pool_->submitCompletion(settle)) {
        RTP_LLM_LOG_WARNING("eviction completion queue is closed; settling inline");
        settle();
    }
}

bool BlockTreeEvictor::settleEvictLocked(DescriptorView           descs,
                                         bool                     success,
                                         size_t&                  cancelled_blocks,
                                         std::vector<bool>&       skip_eviction_metrics,
                                         const CacheStageContext& stage_context) {
    bool has_valid_eviction = false;
    {
        auto cleanup = TransferStageTimer::scope(stage_context, "completion_cleanup", "business_completion", success);
        updatePendingRelease(descs, false);
        for (const TransferDescriptor& desc : descs) {
            group_contexts_[desc.group_set_id].pending_timings.erase({desc.node, desc.generation});
            const auto& resource          = desc.node->group_set_resources[desc.group_set_id];
            const bool  is_valid_eviction = desc.isCurrentOwner() && !resource.transfer_detached;
            const bool  cancelled_by_access =
                is_valid_eviction && success && resource.candidate_meta.last_access_seq != resource.eviction_access_seq;
            cancelled_blocks += cancelled_by_access;
            skip_eviction_metrics.push_back(!is_valid_eviction || cancelled_by_access);
            has_valid_eviction |= is_valid_eviction;
        }
    }

    auto settlement = TransferStageTimer::scope(
        stage_context, success ? "completion_tree_update" : "completion_rollback", "business_completion", success);
    if (success) {
        commitTransferLocked(descs);
    } else {
        rollbackTransferLocked(descs);
    }
    return has_valid_eviction;
}

std::optional<EvictionDropTask> BlockTreeEvictor::chooseDropTask(size_t                          group_set_id,
                                                                 Tier                            source_tier,
                                                                 DropBatchContext&               context,
                                                                 DropMode                        drop_mode,
                                                                 bool                            may_drop_again,
                                                                 const SharedEvictionCandidates* shared_candidates) {
    const auto can_reclaim_primary = [&](size_t candidate_group_set_id, TreeNode* node) {
        if (drop_mode == DropMode::PRIMARY_ONLY
            && tree_->groupSets()[candidate_group_set_id]->groupType() == CacheGroupType::FULL) {
            return false;
        }
        const auto& resource = node->group_set_resources[candidate_group_set_id];
        if (source_tier == Tier::DEVICE) {
            return canReclaimDeviceBlocks(candidate_group_set_id, resource.device_blocks, context.drop_pool);
        }
        const auto block = source_tier == Tier::HOST ? resource.host_block : resource.disk_block;
        return !context.drop_pool || context.drop_pool->canReclaimCacheBlock(block);
    };
    const auto plan_drop = [&](size_t candidate_group_set_id, TreeNode* node) {
        return planReclaimableDrop(node, candidate_group_set_id, source_tier, context, drop_mode);
    };
    const auto trigger = context.watermark_drop ? EvictionVictimTrigger::WATERMARK : EvictionVictimTrigger::FORCE_DROP;
    const auto counters_for = [&](size_t id) {
        return getEvictionVictimCounters(trigger, source_tier, tree_->groupSets()[id]->groupType(), true);
    };
    std::optional<EvictionDropTask> task;
    if (shared_candidates) {
        task =
            shared_candidates->chooseDropTask(context.shared_rejections, counters_for, can_reclaim_primary, plan_drop);
    } else if (auto* candidates = candidatesFor(group_set_id, source_tier)) {
        const auto can_reclaim = [&](TreeNode* node) {
            if (!can_reclaim_primary(group_set_id, node)) {
                return false;
            }
            task = plan_drop(group_set_id, node);
            return task.has_value();
        };
        candidates->chooseDropVictim(
            context, std::ref(can_reclaim), counters_for(group_set_id), may_drop_again, nullptr);
    }
    if (task) {
        if (auto* counters = counters_for(task->primary_desc.group_set_id)) {
            ++counters->selected;
        }
    }
    return task;
}

WatermarkEvictionStrategy* BlockTreeEvictor::watermarkStrategy(Tier tier) const {
    return watermark_strategies_[static_cast<size_t>(tier)].get();
}

bool BlockTreeEvictor::capacityCheckEnabled() const {
    return config_.usesWatermark(Tier::DEVICE) || config_.usesWatermark(Tier::HOST)
           || config_.usesWatermark(Tier::DISK);
}

void BlockTreeEvictor::checkCapacity() {
    bool needs_next_batch = false;
    for (Tier tier : {Tier::DISK, Tier::HOST, Tier::DEVICE}) {
        if (!config_.usesWatermark(tier)) {
            continue;
        }
        TierWatermark watermark;
        {
            std::lock_guard<std::mutex> lock(*mutex_);
            watermark = config_.watermarkForTier(tier);
        }
        needs_next_batch |= scheduleWatermarkEvictions(tier, watermark);
    }
    if (needs_next_batch) {
        schedule_capacity_check_();
    }
}

bool BlockTreeEvictor::scheduleWatermarkEvictions(Tier tier, std::optional<TierWatermark> watermark) {
    if (tier >= Tier::REMOTE || !watermarkStrategy(tier)) {
        return false;
    }
    auto&                       watermark_strategy = *watermarkStrategy(tier);
    std::lock_guard<std::mutex> schedule_lock(watermark_mutex_);
    const size_t                group_set_count    = tree_->groupSets().size();
    const size_t                first_group_set_id = watermark_strategy.nextGroupSetId();
    bool                        waiting_for_budget = false;
    bool                        needs_next_batch   = false;
    const auto                  stage_context =
        CacheStageContext::forLock(metrics_reporter_, "watermark", tier, watermark_strategy.targetTier());
    for (size_t i = 0; i < group_set_count; ++i) {
        CacheLockGuard lock(*mutex_, "watermark", stage_context);
        needs_next_batch |= scheduleWatermarkGroupLocked(
            (first_group_set_id + i) % group_set_count, tier, watermark, waiting_for_budget);
    }
    return needs_next_batch;
}

bool BlockTreeEvictor::scheduleWatermarkGroupLocked(size_t                       group_set_id,
                                                    Tier                         tier,
                                                    std::optional<TierWatermark> watermark,
                                                    bool&                        waiting_for_budget) {
    const auto& group_set          = *tree_->groupSets()[group_set_id];
    auto&       watermark_strategy = *watermarkStrategy(tier);
    if (!watermark_strategy.startWatermark(group_set_id, watermark)) {
        watermark_strategy.finishTransferRound(group_set);
        return false;
    }
    const Tier   target_tier = watermark_strategy.targetTier();
    const size_t required    = watermark_strategy.computeWatermarkEvictCount(group_set, pending_release_counts_);
    if (target_tier == Tier::NONE) {
        const auto member = tier == Tier::DEVICE ?
                                std::optional<size_t>(watermark_strategy.watermarkDeviceMember(group_set_id)) :
                                std::nullopt;
        return batchDropLocked(group_set_id, tier, required, std::nullopt, member).needs_next_batch;
    }
    size_t batch_limit = watermark_strategy.transferBatchSize(group_set, required, waiting_for_budget);
    if (batch_limit == 0) {
        return false;
    }
    if (const auto* target_pool = group_set.hostOrDiskPool(target_tier);
        target_pool && !watermarkStrategy(target_tier)) {
        const size_t initial_free         = target_pool->freeBlocksNum();
        const size_t required_block_count = batch_limit - std::min(batch_limit, initial_free);
        const auto   drop_result =
            batchDropLocked(group_set_id, target_tier, required_block_count, initial_free, std::nullopt);
        batch_limit =
            watermark_strategy.transferBatchSizeAfterDrop(group_set, batch_limit, drop_result, waiting_for_budget);
        if (drop_result.dropped && !waiting_for_budget) {
            batch_limit = std::min(batch_limit,
                                   watermark_strategy.computeWatermarkEvictCount(group_set, pending_release_counts_));
        }
    } else if (target_pool) {
        batch_limit = std::min(batch_limit, target_pool->freeBlocksNum());
    }
    if (!waiting_for_budget) {
        watermark_strategy.finishTransferBatchScheduling(group_set, batchEvictLocked(group_set_id, tier, batch_limit));
    }
    return false;
}

void BlockTreeEvictor::updatePendingRelease(DescriptorView descs, bool reserve) {
    if (descs.empty()) {
        return;
    }
    const auto& first    = descs.front();
    const auto& group    = *tree_->groupSets()[first.group_set_id];
    auto&       strategy = *watermarkStrategy(first.source_tier);
    if (reserve) {
        size_t                                 count = 0;
        block_tree_cache_detail::ScopeRollback rollback([&] {
            for (size_t i = 0; i < count; ++i) {
                strategy.updatePending(group, false);
            }
        });
        for (; count < descs.size(); ++count) {
            strategy.updatePending(group, true);
        }
        updatePendingReleaseBlocks(descs, true, false);
        rollback.dismiss();
        return;
    }

    updatePendingReleaseBlocks(descs, false, false);
    for (size_t i = 0; i < descs.size(); ++i) {
        strategy.updatePending(group, false);
    }
}

void BlockTreeEvictor::updatePendingReleaseBlocks(DescriptorView descs, bool reserve, bool revoked) {
    if (descs.empty()) {
        return;
    }
    std::unordered_map<IBlockPool*, size_t> deltas;
    deltas.reserve(descs.size());
    const auto add_delta = [&deltas](IBlockPool* pool, size_t delta) {
        RTP_LLM_CHECK_WITH_INFO(pool != nullptr, "pending eviction release references a null pool");
        deltas[pool] += delta;
    };
    for (const TransferDescriptor& desc : descs) {
        if (!reserve) {
            if (revoked) {
                if (group_contexts_[desc.group_set_id].pending_timings.count({desc.node, desc.generation}) == 0) {
                    continue;
                }
            } else if (!desc.isCurrentOwner()) {
                continue;
            }
        }
        const GroupSetPtr& group_set = tree_->groupSets()[desc.group_set_id];
        if (desc.source_tier == Tier::DEVICE) {
            const auto& pools = group_set->devicePools();
            RTP_LLM_CHECK_WITH_INFO(desc.source_blocks.size() == pools.size(),
                                    "pending eviction release device block count mismatch: group_set=%zu blocks=%zu "
                                    "pools=%zu",
                                    desc.group_set_id,
                                    desc.source_blocks.size(),
                                    pools.size());
            for (const DeviceBlockPoolPtr& pool : pools) {
                add_delta(pool.get(), 1);
            }
        } else if (desc.source_tier == Tier::HOST) {
            add_delta(group_set->hostPool().get(), desc.source_blocks.size());
        }
    }

    if (reserve) {
        for (const auto& [pool, delta] : deltas) {
            pending_release_counts_[pool] += delta;
        }
        return;
    }
    for (const auto& [pool, delta] : deltas) {
        const auto it = pending_release_counts_.find(pool);
        RTP_LLM_CHECK_WITH_INFO(it != pending_release_counts_.end() && it->second >= delta,
                                "invalid pending eviction release settlement: "
                                "pool=%s address=%p required=%zu pending=%zu",
                                pool->poolName().c_str(),
                                static_cast<void*>(pool),
                                delta,
                                it == pending_release_counts_.end() ? 0 : it->second);
    }
    for (const auto& [pool, delta] : deltas) {
        auto it = pending_release_counts_.find(pool);
        it->second -= delta;
    }
}

// ---- Migration pipeline (begin -> copy -> finish) ----
void BlockTreeEvictor::collectFullPrune(const TransferDescriptor& eviction_desc, EvictionDropTask& task) const {
    if (task.hasFullPrune() || tree_->groupSets()[eviction_desc.group_set_id]->groupType() != CacheGroupType::FULL) {
        return;
    }

    // Reuse the output vector as the worklist. Reversing a parent-before-child
    // traversal gives the bottom-up order required by topology cleanup.
    task.full_prune_nodes_bottom_up.push_back(eviction_desc.node);
    for (size_t i = 0; i < task.full_prune_nodes_bottom_up.size(); ++i) {
        TreeNode* node = task.full_prune_nodes_bottom_up[i];
        for (const auto& [_, child] : node->children) {
            task.full_prune_nodes_bottom_up.push_back(child);
        }
        if (node == eviction_desc.node) {
            continue;
        }

        // Once a FULL prefix is removed, every descendant resource is unreachable
        // through matching. Prune every idle resource and detach in-flight transfers.
        for (const GroupSetPtr& group_set : tree_->groupSets()) {
            const size_t            group_set_id = group_set->groupSetId();
            const GroupSetResource& resource     = node->group_set_resources[group_set_id];
            if (resource.transfer_state != GroupSetTransferState::IDLE) {
                task.detached_resources.emplace_back(node, group_set_id);
                continue;
            }
            const Tier source_tier = resource.getTopTier();
            if (source_tier == Tier::NONE) {
                continue;
            }
            task.dependent_prune_descs.emplace_back(node,
                                                    group_set_id,
                                                    /*path_index=*/0,
                                                    source_tier,
                                                    Tier::NONE,
                                                    resource.getBlocks(source_tier),
                                                    /*initial_owner=*/true);
        }
    }
    std::reverse(task.full_prune_nodes_bottom_up.begin(), task.full_prune_nodes_bottom_up.end());
}

void BlockTreeEvictor::runDropTask(EvictionDropTask&& planned_task, DropBatchContext* context) {
    const EvictionDropTask task = createDropTask(std::move(planned_task), context);
    for (const auto& desc : task.dependent_prune_descs) {
        commitDropLocked(desc);
    }
    if (!task.primary_desc.node->group_set_resources[task.primary_desc.group_set_id].transfer_detached) {
        commitDropLocked(task.primary_desc);
    }
    for (const auto& desc : task.cascade_descs) {
        commitDropLocked(desc);
    }
    if (task.hasFullPrune()) {
        TreeNode* const boundary_node = task.primary_desc.node->parent;
        for (TreeNode* node : task.full_prune_nodes_bottom_up) {
            removeAllCandidatesForNode(node);
            tree_->removeNode(node);
        }
        TreeNode* survivor = tree_->removeNodeAndEmptyAncestors(boundary_node);
        updateFullCandidate(survivor);
    } else {
        settleSingleEviction(task.primary_desc.node);
    }
    metrics_reporter_->reportEvictionFinished(
        task, tree_->groupSets(), context && context->watermark_drop ? "watermark" : "force_drop");
}

void BlockTreeEvictor::commitDropLocked(const TransferDescriptor& desc) {
    const GroupSetPtr& group_set = tree_->groupSets()[desc.group_set_id];
    auto&              resource  = desc.node->group_set_resources[desc.group_set_id];
    RTP_LLM_CHECK_WITH_INFO(resource.transfer_state == GroupSetTransferState::IDLE,
                            "drop completion state mismatch: group_set=%zu node_key=%ld state=%d source=%s",
                            desc.group_set_id,
                            desc.node->cache_key,
                            static_cast<int>(resource.transfer_state),
                            tierName(desc.source_tier));

    suspendCandidate(desc.node, desc.group_set_id, desc.source_tier);
    const MultiNodeResource source_holder{desc.group_set_id, desc.source_tier, {{desc.node, desc.source_blocks}}};
    group_set->unreferenceBlocks(source_holder, BlockTreeRefType::CACHE);
    resource.evictFromTier(desc.source_tier);
    tree_->refreshPublishedState(desc.node);
    RTP_LLM_CHECK_WITH_INFO(!resource.hasTier(Tier::DEVICE) || resource.hasCompleteDeviceValue(),
                            "drop settlement produced invalid steady state: group_set_id=%zu node_key=%ld",
                            desc.group_set_id,
                            desc.node->cache_key);
}

void BlockTreeEvictor::commitTransferLocked(DescriptorView descs) {
    const TransferDescriptor&       first     = descs.front();
    const GroupSetPtr&              group_set = tree_->groupSets()[first.group_set_id];
    std::vector<MultiNodeResource>  source_holders;
    MultiNodeResource               target_holder{first.group_set_id, first.target_tier, {}};
    MultiNodeResource               active_target_holder{first.group_set_id, first.target_tier, {}};
    std::vector<TransferDescriptor> restore_descs;
    target_holder.node_blocks.reserve(descs.size());
    active_target_holder.node_blocks.reserve(descs.size());

    const int64_t tier_enter_time_us = currentTimeUs();
    for (const TransferDescriptor& desc : descs) {
        GroupSetResource& resource = desc.node->group_set_resources[desc.group_set_id];
        target_holder.node_blocks.emplace_back(desc.node, desc.target_blocks);
        if (!desc.isCurrentOwner()) {
            continue;
        }
        if (resource.transfer_detached) {
            restore_descs.push_back(desc);
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(
            resource.transfer_state == GroupSetTransferState::EVICTING,
            "eviction completion state mismatch: group_set=%zu node_key=%ld state=%d source=%s target=%s",
            desc.group_set_id,
            desc.node->cache_key,
            static_cast<int>(resource.transfer_state),
            tierName(desc.source_tier),
            tierName(desc.target_tier));
        if (resource.candidate_meta.last_access_seq != resource.eviction_access_seq) {
            restore_descs.push_back(desc);
            continue;
        }
        active_target_holder.node_blocks.emplace_back(desc.node, desc.target_blocks);
        appendBlocks(source_holders, desc.group_set_id, desc.source_tier, desc.source_blocks);

        resource.evictFromTier(desc.source_tier);
        resource.transfer_state = GroupSetTransferState::IDLE;
        resource.setBlocks(desc.target_tier, desc.target_blocks);
        tree_->refreshPublishedState(desc.node);
        RTP_LLM_CHECK_WITH_INFO(!resource.hasTier(Tier::DEVICE) || resource.hasCompleteDeviceValue(),
                                "eviction settlement produced invalid steady state: group_set_id=%zu node_key=%ld",
                                desc.group_set_id,
                                desc.node->cache_key);

        resource.candidate_meta.admission_seq         = ++admission_seq_;
        resource.candidate_meta.tier_enter_time_us    = tier_enter_time_us;
        resource.candidate_meta.last_access_time_us   = tier_enter_time_us;
        resource.candidate_meta.tier_last_hit_time_us = 0;
        admitCandidate(desc.node, desc.group_set_id, desc.target_tier);
    }

    if (!active_target_holder.node_blocks.empty()) {
        group_set->referenceBlocks(active_target_holder, BlockTreeRefType::CACHE);
    }
    group_set->unreferenceBlocks(target_holder, BlockTreeRefType::EVICT);
    unreferenceBlocks(tree_->groupSets(), source_holders, BlockTreeRefType::CACHE);

    restoreSource(restore_descs);
    cleanupTransferNodesLocked(descs);
}

void BlockTreeEvictor::rollbackTransferLocked(DescriptorView descs) {
    unreferenceTargetBlocks(descs);
    restoreSource(descs);
    cleanupTransferNodesLocked(descs);
}

// Restore a reserved source after a failed/aborted move: clear the in-flight
// state and re-evaluate candidacy at the source tier.
void BlockTreeEvictor::restoreSource(DescriptorView eviction_descs) {
    std::vector<TransferDescriptor> detached_descs;
    for (const TransferDescriptor& desc : eviction_descs) {
        GroupSetResource& resource = desc.node->group_set_resources[desc.group_set_id];
        if (!desc.isCurrentOwner()) {
            continue;
        }
        if (resource.transfer_detached) {
            detached_descs.push_back(desc);
            continue;
        }
        if (resource.transfer_state != GroupSetTransferState::EVICTING) {
            RTP_LLM_LOG_WARNING("state mismatch, group_set=%zu node_key=%ld", desc.group_set_id, desc.node->cache_key);
            continue;
        }
        resource.transfer_state = GroupSetTransferState::IDLE;
        tree_->refreshPublishedState(desc.node);
        RTP_LLM_CHECK_WITH_INFO(!resource.hasTier(Tier::DEVICE) || resource.hasCompleteDeviceValue(),
                                "eviction rollback produced invalid steady state: group_set_id=%zu node_key=%ld",
                                desc.group_set_id,
                                desc.node->cache_key);

        admitCandidate(desc.node, desc.group_set_id, desc.source_tier);
    }
    discardDetachedTransfer(detached_descs);
}

void BlockTreeEvictor::discardDetachedTransfer(DescriptorView transfer_descs) {
    std::vector<MultiNodeResource> source_holders;
    for (const TransferDescriptor& desc : transfer_descs) {
        GroupSetResource& resource     = desc.node->group_set_resources[desc.group_set_id];
        const Tier        serving_tier = resource.getTopTier();
        appendBlocks(source_holders, desc.group_set_id, serving_tier, resource.getBlocks(serving_tier));
        resource.evictFromTier(serving_tier);
        resource.transfer_state    = GroupSetTransferState::IDLE;
        resource.transfer_detached = false;
        tree_->refreshPublishedState(desc.node);
    }
    unreferenceBlocks(tree_->groupSets(), source_holders, BlockTreeRefType::CACHE);
    for (const auto& desc : transfer_descs) {
        updateFullCandidate(desc.node->parent, desc.group_set_id);
    }
}

void BlockTreeEvictor::invalidateSources(const std::vector<InvalidationSource>& sources) {
    for (const auto& source : sources) {
        const auto path = tree_->findNode(source.cache_keys);
        // findNode returns the surviving prefix when an earlier drop removed this source.
        if (path.size() != source.cache_keys.size()) {
            continue;
        }
        TreeNode*         node     = path.back();
        GroupSetResource& resource = node->group_set_resources[source.group_set_id];
        if (!resource.hasTier(source.source_tier)) {
            continue;
        }
        if (resource.transfer_state != GroupSetTransferState::IDLE
            && tree_->groupSets()[source.group_set_id]->groupType() != CacheGroupType::FULL) {
            resource.transfer_detached = true;
            tree_->refreshPublishedState(node);
            continue;
        }
        runDropTask(planDropTask(node, source.group_set_id, source.source_tier, nullptr));
    }
}

void BlockTreeEvictor::unreferenceTargetBlocks(DescriptorView descs) {
    if (descs.empty()) {
        return;
    }

    BlockIdList target_blocks;
    target_blocks.reserve(descs.size());
    for (const TransferDescriptor& desc : descs) {
        target_blocks.insert(target_blocks.end(), desc.target_blocks.begin(), desc.target_blocks.end());
    }

    if (!target_blocks.empty()) {
        const TransferDescriptor& first = descs.front();
        tree_->groupSets()[first.group_set_id]->unreferenceBlocks(
            first.target_tier, target_blocks, BlockTreeRefType::EVICT);
    }
}

void BlockTreeEvictor::cleanupTransferNodesLocked(DescriptorView descs) {
    std::vector<MultiNodeResource> source_holders;
    std::unordered_map<TreeNode*, size_t>                pending_nodes;
    std::unordered_set<TreeNode*>                        refresh_nodes;
    pending_nodes.reserve(descs.size());
    refresh_nodes.reserve(descs.size());
    for (const TransferDescriptor& desc : descs) {
        if (!desc.isCurrentOwner()) {
            appendBlocks(source_holders, desc.group_set_id, desc.source_tier, desc.source_blocks);
            ++pending_nodes[desc.node];
        }
        if (desc.node->parent == nullptr) {
            pending_nodes.try_emplace(desc.node, 0);
        } else {
            refresh_nodes.insert(desc.node->parent);
        }
    }

    unreferenceBlocks(tree_->groupSets(), source_holders, BlockTreeRefType::EVICT);
    tree_->removePendingNodes(pending_nodes);
    for (TreeNode* node : refresh_nodes) {
        updateFullCandidate(node);
    }
}

void BlockTreeEvictor::settleSingleEviction(TreeNode* node) {
    if (tree_->isRemovable(node)) {
        RTP_LLM_LOG_DEBUG("deleting empty node key=%ld", node->cache_key);
        removeAllCandidatesForNode(node);
        TreeNode* survivor = tree_->removeNodeAndEmptyAncestors(node);
        updateFullCandidate(survivor);
    } else {
        updateFullCandidate(node->parent);
    }
}

void BlockTreeEvictor::removeAllCandidatesForNode(TreeNode* node) {
    for (const auto& group_context : group_contexts_) {
        group_context.device->suspend(node);
        group_context.host->suspend(node);
        group_context.disk->suspend(node);
    }
}

bool BlockTreeEvictor::canReclaimDeviceBlocks(size_t             group_set_id,
                                              const BlockIdList& blocks,
                                              const IBlockPool*  required_pool) const {
    const auto& pools       = tree_->groupSets()[group_set_id]->devicePools();
    bool        contributes = !required_pool;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (isNullBlockIdx(blocks[i])) {
            continue;
        }
        if (!pools[i]->canReclaimCacheBlock(blocks[i])) {
            return false;
        }
        contributes |= pools[i].get() == required_pool;
    }
    return contributes;
}

std::optional<EvictionDropTask> BlockTreeEvictor::planReclaimableDrop(
    TreeNode* node, size_t group_set_id, Tier source_tier, DropBatchContext& context, DropMode drop_mode) const {
    auto task = planDropTask(node, group_set_id, source_tier, &context);
    if (source_tier != Tier::DEVICE || tree_->groupSets()[group_set_id]->groupType() == CacheGroupType::FULL) {
        return task;
    }
    if (drop_mode == DropMode::PRIMARY_ONLY) {
        // A request-held FULL sibling must actually be in the original cascade.
        for (const auto& sibling : task.cascade_descs) {
            const auto& group_set = tree_->groupSets()[sibling.group_set_id];
            if (sibling.node != task.primary_desc.node || group_set->groupType() != CacheGroupType::FULL) {
                continue;
            }
            for (size_t i = 0; i < sibling.source_blocks.size(); ++i) {
                const auto block = sibling.source_blocks[i];
                if (!isNullBlockIdx(block) && group_set->devicePools()[i]->hasRequestRef(block)) {
                    EvictionDropTask primary_task;
                    primary_task.primary_desc   = std::move(task.primary_desc);
                    primary_task.primary_timing = task.primary_timing;
                    return primary_task;
                }
            }
        }
        return std::nullopt;
    }
    // FULL pruning and cascades must not discard cache entries backed by held
    // device blocks either. Planning does not reserve or detach any resource.
    const auto can_reclaim_related = [this](const TransferDescriptor& desc) {
        return desc.source_tier != Tier::DEVICE
               || canReclaimDeviceBlocks(desc.group_set_id, desc.source_blocks, nullptr);
    };
    if (std::all_of(task.cascade_descs.begin(), task.cascade_descs.end(), can_reclaim_related)
        && std::all_of(task.dependent_prune_descs.begin(), task.dependent_prune_descs.end(), can_reclaim_related)
        && std::none_of(
            task.detached_resources.begin(), task.detached_resources.end(), [](const auto& detached_resource) {
                return detached_resource.first->group_set_resources[detached_resource.second].hasTier(Tier::DEVICE);
            })) {
        return task;
    }
    return std::nullopt;
}

EvictionDropTask BlockTreeEvictor::planDropTask(TreeNode*         primary_node,
                                                size_t            primary_group_id,
                                                Tier              source_tier,
                                                DropBatchContext* context) const {
    const auto&      primary_resource = primary_node->group_set_resources[primary_group_id];
    EvictionDropTask task;
    task.primary_timing = EvictionTimingMetrics(primary_resource.candidate_meta);
    task.primary_desc   = TransferDescriptor(primary_node,
                                           primary_group_id,
                                           /*path_index=*/0,
                                           source_tier,
                                           Tier::NONE,
                                           primary_resource.getBlocks(source_tier),
                                           /*initial_owner=*/true);
    collectFullPrune(task.primary_desc, task);
    const auto& group_sets = tree_->groupSets();
    if (primary_resource.transfer_state != GroupSetTransferState::IDLE) {
        task.detached_resources.emplace_back(primary_node, primary_group_id);
    }
    std::vector<std::pair<TreeNode*, size_t>> busy_root_cascades;

    const auto append_desc = [&](TreeNode* node, size_t group_set_id) {
        const GroupSetResource& resource = node->group_set_resources[group_set_id];
        task.cascade_descs.emplace_back(node,
                                        group_set_id,
                                        /*path_index=*/0,
                                        source_tier,
                                        Tier::NONE,
                                        resource.getBlocks(source_tier),
                                        /*initial_owner=*/true);
    };

    const bool           primary_is_leaf = tree_->isLeafAtTier(primary_node, primary_group_id, source_tier);
    const CacheGroupType primary_type    = group_sets[primary_group_id]->groupType();
    for (const GroupSetPtr& group_set : group_sets) {
        const size_t group_set_id = group_set->groupSetId();
        if (group_set_id == primary_group_id) {
            continue;
        }

        bool should_cascade = primary_is_leaf;
        if (!should_cascade) {
            switch (primary_type) {
                case CacheGroupType::FULL:
                    should_cascade = group_set->groupType() == CacheGroupType::SWA
                                     || group_set->groupType() == CacheGroupType::LINEAR;
                    break;
                case CacheGroupType::SWA:
                    should_cascade = group_set->groupType() == CacheGroupType::LINEAR;
                    break;
                case CacheGroupType::LINEAR:
                    break;
            }
        }
        if (!should_cascade) {
            continue;
        }
        const GroupSetResource& resource = primary_node->group_set_resources[group_set_id];
        if (resource.transfer_state != GroupSetTransferState::IDLE) {
            busy_root_cascades.emplace_back(primary_node, group_set_id);
            continue;
        }
        if (!isEvictable(*tree_, *primary_node, group_set_id, source_tier)) {
            continue;
        }

        append_desc(primary_node, group_set_id);
        collectFullPrune(task.cascade_descs.back(), task);
    }

    if (task.hasFullPrune()) {
        task.detached_resources.insert(
            task.detached_resources.end(), busy_root_cascades.begin(), busy_root_cascades.end());
        // Keep the later closure-root cleanup, using one serving tier per resource.
        // Primary and cascade descriptors already own their selected root resources.
        TreeNode* const closure_root = task.full_prune_nodes_bottom_up.back();
        for (const GroupSetPtr& group_set : group_sets) {
            const size_t group_set_id = group_set->groupSetId();
            if ((task.primary_desc.node == closure_root && task.primary_desc.group_set_id == group_set_id)
                || std::any_of(task.cascade_descs.begin(), task.cascade_descs.end(), [&](const auto& desc) {
                       return desc.node == closure_root && desc.group_set_id == group_set_id;
                   })) {
                continue;
            }
            const GroupSetResource& resource = closure_root->group_set_resources[group_set_id];
            if (resource.transfer_state != GroupSetTransferState::IDLE) {
                const auto detached_resource = std::make_pair(closure_root, group_set_id);
                if (std::find(task.detached_resources.begin(), task.detached_resources.end(), detached_resource)
                    == task.detached_resources.end()) {
                    task.detached_resources.push_back(detached_resource);
                }
            } else if (!resource.is_empty()) {
                const Tier tier = resource.getTopTier();
                task.dependent_prune_descs.emplace_back(closure_root,
                                                        group_set_id,
                                                        /*path_index=*/0,
                                                        tier,
                                                        Tier::NONE,
                                                        resource.getBlocks(tier),
                                                        /*initial_owner=*/true);
            }
        }
    }

    if (task.detached_resources.empty()) {
        selectUpwardCascades(task, context);
    }

    return task;
}

EvictionDropTask BlockTreeEvictor::createDropTask(EvictionDropTask task, DropBatchContext* context) {
    const auto& group_sets = tree_->groupSets();

    task.dependent_prune_timings.resize(task.dependent_prune_descs.size());
    for (size_t i = 0; i < task.dependent_prune_descs.size(); ++i) {
        const TransferDescriptor& desc = task.dependent_prune_descs[i];
        task.dependent_prune_timings[i] =
            EvictionTimingMetrics(desc.node->group_set_resources[desc.group_set_id].candidate_meta);
    }
    task.cascade_timings.reserve(task.cascade_descs.size());
    for (const TransferDescriptor& desc : task.cascade_descs) {
        task.cascade_timings.emplace_back(desc.node->group_set_resources[desc.group_set_id].candidate_meta);
    }

    if (context != nullptr) {
        auto& endpoint_matchable = context->endpoint_matchable;
        // Removing a subtree preserves every surviving prefix. Interior resource
        // changes can invalidate descendant windows, so discard the whole snapshot.
        if (task.hasFullPrune() || task.primary_desc.node->children.empty()) {
            endpoint_matchable.erase(task.primary_desc.node);
            for (TreeNode* node : task.full_prune_nodes_bottom_up) {
                endpoint_matchable.erase(node);
            }
            for (const auto& desc : task.cascade_descs) {
                endpoint_matchable.erase(desc.node);
            }
        } else if (!endpoint_matchable.empty()) {
            endpoint_matchable.clear();
        }
    }

    for (const auto& [node, group_set_id] : task.detached_resources) {
        GroupSetResource& resource = node->group_set_resources[group_set_id];
        if (resource.transfer_detached) {
            continue;
        }
        const Tier               tier = resource.getTopTier();
        const TransferDescriptor desc{
            node, group_set_id, 0, tier, Tier::NONE, resource.getBlocks(tier), /*initial_owner=*/true};
        const auto timing = resource.transfer_state == GroupSetTransferState::EVICTING ?
                                group_contexts_[group_set_id].pending_timings.at({node, resource.generation}) :
                                EvictionTimingMetrics(resource.candidate_meta);
        if (node == task.primary_desc.node && group_set_id == task.primary_desc.group_set_id) {
            task.primary_timing = timing;
        } else {
            metrics_reporter_->reportEvictionDescriptor(
                desc, timing, group_sets, context && context->watermark_drop ? "watermark" : "force_drop", true);
        }
        resource.transfer_detached = true;
        tree_->refreshPublishedState(node);
    }

    return task;
}

void BlockTreeEvictor::selectUpwardCascades(EvictionDropTask& task, DropBatchContext* context) const {
    const TransferDescriptor& primary_desc = task.primary_desc;
    TreeNode* const           primary_node = primary_desc.node;
    const Tier                target_tier  = primary_desc.target_tier;
    const auto&               group_sets   = tree_->groupSets();

    std::vector<bool> selected(group_sets.size(), false);
    selected[primary_desc.group_set_id] = true;
    for (const TransferDescriptor& desc : task.cascade_descs) {
        if (desc.node == primary_node) {
            selected[desc.group_set_id] = true;
        }
    }
    for (const TransferDescriptor& desc : task.dependent_prune_descs) {
        if (desc.node == primary_node) {
            selected[desc.group_set_id] = true;
        }
    }
    for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
        const GroupSetResource& resource = primary_node->group_set_resources[group_set_id];
        if (!resource.is_empty() && (resource.getTopTier() != primary_desc.source_tier || !selected[group_set_id])) {
            return;
        }
    }
    if (!task.hasFullPrune() && !primary_node->children.empty()) {
        return;
    }

    const auto append_desc = [&](TreeNode* node, size_t group_set_id, Tier source_tier) {
        const GroupSetResource& resource = node->group_set_resources[group_set_id];
        task.cascade_descs.emplace_back(node,
                                        group_set_id,
                                        /*path_index=*/0,
                                        source_tier,
                                        target_tier,
                                        resource.getBlocks(source_tier),
                                        /*initial_owner=*/true);
    };

    std::vector<TreeNode*> ancestors;
    std::vector<bool>      endpoint_matchable;
    if (context == nullptr || context->endpoint_matchable.count(primary_node->parent) == 0) {
        for (TreeNode* node = primary_node->parent; node != tree_->root(); node = node->parent) {
            ancestors.push_back(node);
        }
        std::reverse(ancestors.begin(), ancestors.end());

        std::vector<std::unique_ptr<MatchValidator>> match_validators;
        match_validators.reserve(group_sets.size());
        for (const GroupSetPtr& group_set : group_sets) {
            match_validators.push_back(group_set->createMatchValidator());
        }
        endpoint_matchable.reserve(ancestors.size());
        for (TreeNode* node : ancestors) {
            bool all_groups_valid = true;
            for (size_t group_set_id = 0; group_set_id < group_sets.size(); ++group_set_id) {
                if (!match_validators[group_set_id]->validate(node->group_set_resources[group_set_id])) {
                    all_groups_valid = false;
                }
            }
            endpoint_matchable.push_back(all_groups_valid);
            if (context != nullptr) {
                context->endpoint_matchable[node] = all_groups_valid;
            }
        }
    }

    size_t path_index = ancestors.size();
    for (TreeNode* parent = primary_node->parent; parent != tree_->root(); parent = parent->parent) {
        const bool matchable =
            context ? context->endpoint_matchable.at(parent) : endpoint_matchable[--path_index];
        if (parent->is_resident || matchable) {
            break;
        }

        if (parent->children.size() != 1) {
            break;
        }

        const size_t desc_begin = task.cascade_descs.size();
        bool         releasable = true;
        for (const GroupSetPtr& group_set : group_sets) {
            const size_t            group_set_id = group_set->groupSetId();
            const GroupSetResource& resource     = parent->group_set_resources[group_set_id];
            if (resource.is_empty()) {
                continue;
            }
            const Tier source_tier = resource.getTopTier();
            if (resource.transfer_state != GroupSetTransferState::IDLE) {
                releasable = false;
                break;
            }
            append_desc(parent, group_set_id, source_tier);
        }
        if (!releasable) {
            task.cascade_descs.resize(desc_begin);
            break;
        }
    }
}

}  // namespace rtp_llm
