#include "rtp_llm/cpp/cache/block_tree_cache/transfer/PerRankBlockTransferEngine.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/DeviceHostCopyGeometry.h"

#include <exception>
#include <iterator>
#include <memory>
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include <algorithm>
#include <numeric>
#include <set>
#include <limits>
#include <stdexcept>
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/CrcCopyExecutor.h"
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeTaskPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferStageState.h"

namespace rtp_llm {

namespace {

std::shared_ptr<TransferAsyncContext> invalidTransferContext(const TransferTask& task) {
    TransferResult result(ErrorInfo(ErrorCode::INVALID_PARAMS, "invalid block transfer request"));
    result.buffer_safe = true;
    return std::make_shared<CompletedTransferAsyncContext>(
        std::move(result), task.descriptors().size(), task.completionProof());
}

TransferWorkLoop::StagingPools makeLoadStaging(const std::vector<GroupSetPtr>& groups,
                                               const DiskLoadStagingBlockCounts& counts,
                                               size_t worker_count,
                                               size_t worker_index,
                                               size_t batch_limit,
                                               bool enabled,
                                               int64_t world_rank) {
    TransferWorkLoop::StagingPools staging_pools{};
    if (!enabled)
        return staging_pools;
    std::map<const DiskBlockPool*, std::set<CacheGroupType>> types_by_pool;
    for (const auto& group : groups) {
        if (!group || !group->diskPool() || group->devicePools().empty()
            || (!group->crcEnabled() && !isPlainDeviceTransferGroup(*group)))
            continue;
        types_by_pool[group->diskPool().get()].insert(group->groupType());
    }
    for (const auto& [disk_pool, types] : types_by_pool) {
        constexpr size_t alignment = HostStagingBlockPool::kAlignment;
        const size_t     required  = disk_pool->strideBytes();
        if (required > std::numeric_limits<size_t>::max() - (alignment - 1))
            throw std::overflow_error("async disk staging stride overflow");
        const size_t stride = (required + alignment - 1) / alignment * alignment;
        size_t       blocks = 0;
        for (const auto type : types) {
            const size_t count = counts.forType(type);
            if (count > std::numeric_limits<size_t>::max() - blocks)
                throw std::overflow_error("async disk staging block count overflow");
            blocks += count;
        }
        const size_t capacity = blocks / worker_count + (worker_index < blocks % worker_count ? 1 : 0);
        if (capacity < batch_limit) {
            RTP_LLM_LOG_ERROR(
                "async staging pool too small: rank=%ld worker=%zu disk_pool=%s capacity=%zu batch_limit=%zu",
                world_rank,
                worker_index,
                disk_pool->poolName().c_str(),
                capacity,
                batch_limit);
            throw std::invalid_argument("async staging pool capacity must be >= max_descriptors_per_batch");
        }
        auto staging_pool = std::make_shared<HostStagingBlockPool>(capacity, stride);
        RTP_LLM_LOG_INFO(
            "async disk load staging: rank=%ld worker=%zu disk_pool=%s blocks=%zu stride=%zu backing_bytes=%zu",
            world_rank,
            worker_index,
            disk_pool->poolName().c_str(),
            capacity,
            stride,
            staging_pool->backingBytes());
        staging_pools.emplace(disk_pool, std::move(staging_pool));
    }
    return staging_pools;
}

bool validDescriptor(const TransferDescriptor& descriptor, const GroupSet& group) {
    if (!descriptor.isExecutable())
        return false;
    for (const auto tier : {descriptor.source_tier, descriptor.target_tier}) {
        const auto& blocks = descriptor.blocksAt(tier);
        if (tier == Tier::DEVICE) {
            if (blocks.size() != group.devicePools().size())
                return false;
            for (size_t i = 0; i < blocks.size(); ++i)
                if (!group.devicePools()[i]->validBlock(blocks[i]))
                    return false;
        } else {
            const auto pool = tier == Tier::HOST ? std::static_pointer_cast<IBlockPool>(group.hostPool()) :
                                                   std::static_pointer_cast<IBlockPool>(group.diskPool());
            if (!pool || blocks.size() != 1 || !pool->validBlock(blocks[0]))
                return false;
        }
    }
    return true;
}

}  // namespace

PerRankBlockTransferEngine::PerRankBlockTransferEngine(std::vector<GroupSetPtr> group_sets,
                                                       bool                     enable_disk_cache,
                                                       DiskLoadStagingBlockCounts staging_block_counts,
                                                       size_t                   max_descriptors_per_batch,
                                                       size_t                   transfer_worker_count,
                                                       size_t                   transfer_queue_max_size,
                                                       std::shared_ptr<BlockTreeCacheMetricsReporter> metrics_reporter,
                                                       int64_t                                        world_rank,
                                                       size_t               btc_crc_slot_count,
                                                       DiskIOExecutorConfig disk_io_config):
    group_sets_(std::move(group_sets)),
    max_descriptors_per_batch_(max_descriptors_per_batch),
    enable_disk_cache_(enable_disk_cache),
    transfer_worker_count_(transfer_worker_count),
    crc_slot_count_(btc_crc_slot_count) {
    RTP_LLM_CHECK(max_descriptors_per_batch > 0);
    RTP_LLM_CHECK(transfer_worker_count > 0 && transfer_worker_count <= std::numeric_limits<size_t>::max() / 2);
    RTP_LLM_CHECK(btc_crc_slot_count > 0 && btc_crc_slot_count <= std::numeric_limits<size_t>::max() / 2);
    RTP_LLM_LOG_INFO("transfer_lifecycle event=worker_init rank=%ld engine=%p group_set=%p",
                     world_rank,
                     static_cast<const void*>(this),
                     group_sets_.empty() ? nullptr : static_cast<const void*>(group_sets_.front().get()));
    RTP_LLM_CHECK(transfer_worker_count <= std::numeric_limits<size_t>::max() / (2 * btc_crc_slot_count));
    if (transfer_queue_max_size < transfer_worker_count
        || transfer_queue_max_size > std::numeric_limits<size_t>::max() / max_descriptors_per_batch)
        throw std::invalid_argument("WorkLoop transfer requires Q >= worker count and nonoverflowing Q*M");

    std::vector<GroupSetPtr> crc_groups;
    for (const auto& group : group_sets_) {
        if (group && group->crcEnabled() && !group->devicePools().empty()
            && (group->hostPool() || (enable_disk_cache && group->diskPool())))
            crc_groups.push_back(group);
    }
    if (enable_disk_cache_ && std::any_of(group_sets_.begin(), group_sets_.end(), [](const auto& group) {
            return group && group->diskPool();
        })) {
        // Disk reads use LOAD and writes use EVICT. Q covers all owners/files;
        // each resident batch has at most one disk stage in flight.
        if (!disk_io_config.setQueueSizesFromBatchCapacity(
                transfer_queue_max_size, transfer_queue_max_size, max_descriptors_per_batch_))
            throw std::invalid_argument("async disk I/O queue capacity overflow");
        if (!disk_io_config.valid())
            throw std::invalid_argument("invalid engine-wide disk I/O budgets");
        disk_io_executor_ = std::make_unique<DiskIOExecutor>(disk_io_config);
        RTP_LLM_LOG_INFO("disk I/O queue capacities: read=%zu write=%zu resident_batches_per_direction=%zu "
                         "batch_limit=%zu read_threads=%zu write_threads=%zu",
                         disk_io_config.read_queue_size,
                         disk_io_config.write_queue_size,
                         transfer_queue_max_size,
                         max_descriptors_per_batch_,
                         disk_io_config.read_thread_count,
                         disk_io_config.write_thread_count);
    }
    const bool needs_crc = !crc_groups.empty();
    const auto make_crc  = [&](CrcCopyDirection direction) -> std::unique_ptr<CrcCopyExecutor> {
        return needs_crc ? std::make_unique<CrcCopyExecutor>(
                               crc_groups, direction, max_descriptors_per_batch_, crc_slot_count_, world_rank) :
                            nullptr;
    };
    load_loops_.reserve(transfer_worker_count);
    evict_loops_.reserve(transfer_worker_count);
    for (size_t worker = 0; worker < transfer_worker_count; ++worker) {
        const auto queue_capacity = transfer_queue_max_size / transfer_worker_count
                                    + (worker < transfer_queue_max_size % transfer_worker_count ? 1 : 0);
        auto staging = makeLoadStaging(group_sets_, staging_block_counts, transfer_worker_count, worker,
                                       max_descriptors_per_batch_, enable_disk_cache, world_rank);
        load_loops_.push_back(std::make_unique<TransferWorkLoop>(group_sets_,
                                                                 make_crc(CrcCopyDirection::LOAD),
                                                                 disk_io_executor_.get(),
                                                                 TransferOperation::LOAD,
                                                                 max_descriptors_per_batch_,
                                                                 queue_capacity,
                                                                 std::move(staging),
                                                                 metrics_reporter,
                                                                 world_rank,
                                                                 worker));
        evict_loops_.push_back(std::make_unique<TransferWorkLoop>(group_sets_,
                                                                  make_crc(CrcCopyDirection::EVICT),
                                                                  disk_io_executor_.get(),
                                                                  TransferOperation::EVICT,
                                                                  max_descriptors_per_batch_,
                                                                  queue_capacity,
                                                                  TransferWorkLoop::StagingPools{},
                                                                  metrics_reporter,
                                                                  world_rank,
                                                                  worker));
    }
    // Warm both disk pools before owners or business producers can submit.
    if (disk_io_executor_)
        disk_io_executor_->start();
    for (auto& loop : load_loops_)
        loop->start();
    for (auto& loop : evict_loops_)
        loop->start();
    RTP_LLM_LOG_INFO("BlockTree WorkLoop transfer: owners_per_direction=%zu C=%zu total_crc_slots_per_device=%zu M=%zu "
                     "resident_batch_budget_per_direction=%zu "
                     "staging_private_to_load_owners=1",
                     transfer_worker_count,
                     btc_crc_slot_count,
                     needs_crc ? crcTransferWorkspaceCount(transfer_worker_count, btc_crc_slot_count) : 0,
                     max_descriptors_per_batch_,
                     transfer_queue_max_size);
}

PerRankBlockTransferEngine::~PerRankBlockTransferEngine() {
    shutdown();
}

void PerRankBlockTransferEngine::stopAdmission() {
    for (auto& loop : load_loops_)
        loop->stopAdmission();
    for (auto& loop : evict_loops_)
        loop->stopAdmission();
}

void PerRankBlockTransferEngine::shutdown() {
    stopAdmission();
    for (auto& loop : load_loops_)
        loop->shutdown();
    for (auto& loop : evict_loops_)
        loop->shutdown();
    // Accepted CRC stages may still submit their disk successors while draining.
    if (disk_io_executor_)
        disk_io_executor_->stop();
}

void PerRankBlockTransferEngine::cancelPendingStagingTransfers() {
    for (auto& loop : load_loops_)
        loop->cancelPendingStagingTransfers();
}

BlockTreeQueueSizes PerRankBlockTransferEngine::queueSizes() const {
    BlockTreeQueueSizes sizes;
    for (const auto& loop : load_loops_)
        sizes.load += loop->outstandingBatches();
    for (const auto& loop : evict_loops_)
        sizes.background += loop->outstandingBatches();
    return sizes;
}

std::shared_ptr<TransferAsyncContext> PerRankBlockTransferEngine::execute(
    TransferTask task, std::shared_ptr<TransferBufferSafetyTracker> safety) {
    if (!safety) {
        safety = std::make_shared<TransferBufferSafetyTracker>(std::function<void()>{});
    }
    block_tree_cache_detail::ScopeRollback close_submission([safety] { safety->finishSubmitting(); });
    const auto                             descriptors = task.descriptors();
    const size_t                           count       = descriptors.size();
    if (count == 0 || !task.sanityCheck()) {
        return invalidTransferContext(task);
    }
    if (task.expired()) {
        TransferResult result(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "transfer deadline exceeded before dispatch"),
                              CacheCopyError::NOT_EXECUTED);
        result.buffer_safe = true;
        return std::make_shared<CompletedTransferAsyncContext>(std::move(result), count);
    }

    auto context = std::make_shared<TransferBatchAsyncContext>(count);
    auto state   = std::make_shared<TransferStageState>(
        [context](TransferResult result) { context->complete(std::move(result)); }, count);
    bool any_registered = false;
    for (size_t begin = 0; begin < count;) {
        std::vector<size_t>                   indices;
        bool                                  registered = false;
        TransferResult                        error;
        std::shared_ptr<TransferBufferSafety> batch_proof;
        std::shared_ptr<TransferAsyncContext> child;
        TransferAsyncContext::DoneCallback    complete;
        bool                                  attempted = false;
        try {
            const size_t batch_begin = begin;
            const auto&  first       = descriptors[begin];
            const size_t limit       = batchLimit();
            const size_t max_end     = begin + std::min(limit, count - begin);
            size_t       end         = begin + 1;
            while (end < max_end && descriptors[end].group_set_id == first.group_set_id
                   && descriptors[end].source_tier == first.source_tier
                   && descriptors[end].target_tier == first.target_tier) {
                ++end;
            }
            begin = end;
            indices.resize(end - batch_begin);
            std::iota(indices.begin(), indices.end(), batch_begin);
            auto prepared_proof = std::make_shared<TransferBufferSafety>([safety] { safety->completeBatch(); });
            safety->addBatch();
            batch_proof = std::move(prepared_proof);
            auto completed = std::make_shared<std::atomic<bool>>(false);
            complete       = [state, indices, completed](TransferResult result) {
                if (!completed->exchange(true, std::memory_order_acq_rel))
                    state->completeBatch(std::move(result), indices);
            };
            auto batch_task = task.subtask(batch_begin, end, batch_proof);
            state->addBatch();
            registered = any_registered = true;
            attempted                   = true;
            child                       = executeBatch(std::move(batch_task));
            if (!child) {
                error = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "transfer engine returned a null context");
            } else {
                child->onDone(complete);
            }
        } catch (const std::exception& exception) {
            if (batch_proof && !attempted)
                batch_proof->report(true);
            if (!any_registered) {
                throw;
            }
            error = TransferResult::executionException(false, exception.what());
            if (child)
                error.status.setErrorCode(ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
        } catch (...) {
            if (batch_proof && !attempted)
                batch_proof->report(true);
            if (!any_registered) {
                throw;
            }
            error = TransferResult::executionException(false, "unknown transfer submission exception");
            if (child)
                error.status.setErrorCode(ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
        }
        if (!error.ok()) {
            error.buffer_safe = !attempted || batch_proof->bufferSafe();
            if (!registered) {
                close_submission.run();
                state->finishSubmitting(std::move(error));
                return context;
            }
            complete(std::move(error));
        }
    }
    // Already submitted batches retain their resources until every completion
    // arrives, including when a later batch is rejected or throws.
    close_submission.run();
    state->finishSubmitting();
    return context;
}

std::shared_ptr<TransferAsyncContext> PerRankBlockTransferEngine::executeBatch(TransferTask task) {
    block_tree_cache_detail::ScopeRollback unsubmitted([proof = task.completionProof()] {
        if (proof)
            proof->report(true);
    });
    const auto&                            descriptors  = task.descriptors();
    const Tier                             source       = descriptors.front().source_tier;
    const Tier                             target       = descriptors.front().target_tier;
    const auto                             group_set_id = descriptors.front().group_set_id;
    if (group_set_id >= group_sets_.size() || !group_sets_[group_set_id])
        return invalidTransferContext(task);
    const auto* group_set = group_sets_[group_set_id].get();
    for (const auto& descriptor : descriptors) {
        if (!validDescriptor(descriptor, *group_set))
            return invalidTransferContext(task);
    }
    if ((source == Tier::DISK || target == Tier::DISK) && !enable_disk_cache_)
        return invalidTransferContext(task);
    if ((source == Tier::DEVICE || target == Tier::DEVICE) && !group_set->crcEnabled()
        && !isPlainDeviceTransferGroup(*group_set))
        return invalidTransferContext(task);
    auto&      loops  = isLoadTransfer(source, target) ? load_loops_ : evict_loops_;
    auto&      next   = isLoadTransfer(source, target) ? next_load_ : next_evict_;
    const auto worker = loops.size() == 1 ? 0 : next.fetch_add(1, std::memory_order_relaxed) % loops.size();
    std::shared_ptr<TransferAsyncContext> context;
    unsubmitted.dismiss();
    for (size_t offset = 0; offset < loops.size(); ++offset) {
        bool retryable = false;
        // The last owner returns the final rejection and records it once.
        context = loops[(worker + offset) % loops.size()]->execute(
            std::move(task), {}, offset + 1 < loops.size() ? &retryable : nullptr);
        if (!retryable) {
            break;
        }
    }
    return context;
}

void PerRankBlockTransferEngine::waitForIdle() {
    BlockTreeQueueSizes pending;
    do {
        for (auto& loop : load_loops_)
            loop->waitForIdle();
        for (auto& loop : evict_loops_)
            loop->waitForIdle();
        // A later owner's callback may have submitted to an earlier owner.
        pending = queueSizes();
    } while (pending.load != 0 || pending.background != 0);
}

}  // namespace rtp_llm
