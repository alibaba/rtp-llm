#include "rtp_llm/cpp/cache/block_tree_cache/transfer/BlockTransferDispatcher.h"

#include <atomic>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/CacheDiagnostics.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"

namespace rtp_llm {

class BlockTransferDispatcher::InflightTicket {
public:
    explicit InflightTicket(const BlockTransferDispatcher& dispatcher): dispatcher_(dispatcher) {
        std::lock_guard<std::mutex> lock(dispatcher_.inflight_mutex_);
        BTC_CHECK(dispatcher_.inflight_count_ < std::numeric_limits<size_t>::max());
        ++dispatcher_.inflight_count_;
    }
    ~InflightTicket() noexcept {
        std::lock_guard<std::mutex> lock(dispatcher_.inflight_mutex_);
        BTC_CHECK(dispatcher_.inflight_count_ != 0);
        if (--dispatcher_.inflight_count_ == 0) {
            dispatcher_.inflight_cv_.notify_all();
        }
    }
    InflightTicket(const InflightTicket&)            = delete;
    InflightTicket& operator=(const InflightTicket&) = delete;

private:
    const BlockTransferDispatcher& dispatcher_;
};

struct BlockTransferDispatcher::TargetBlockSafetyHandler {
    TargetBlockSafetyHandler(std::shared_ptr<BlockTreeReclaimer> reclaimer,
                             TransferCompletionKey key, bool remote,
                         TransferDoneCallback           done):
        reclaimer(std::move(reclaimer)), key(std::move(key)), remote(remote), done(std::move(done)) {}

    void complete(TransferResult result) {
        if (claimed.exchange(true))
            return;
        if (result.checkNeedFreeze())
            reclaimer->freezeTargetBlocksWithTraceIDAndStillIOWorkerID(key, remote ? result.still_io_worker_ids : std::vector<size_t>{0});
        else
            reclaimer->unregisterTask(key);
        auto       notify  = std::move(done);
        const bool unknown = result.status.code() == ErrorCode::TRANSFER_COMPLETION_UNKNOWN;
        try {
            notify(std::move(result));
        } catch (...) {
            if (unknown) {
                std::fputs("unknown transfer business completion could not be delivered safely\n", stderr);
                std::fflush(stderr);
                std::abort();
            }
            {
                std::lock_guard<std::mutex> lock(consumer_exception_mutex);
                consumer_exception = std::current_exception();
            }
            throw;
        }
    }

    std::shared_ptr<BlockTreeReclaimer> reclaimer;
    TransferCompletionKey key;
    bool remote;
    TransferDoneCallback                   done;
    std::atomic<bool>                      claimed{false};
    std::mutex                             consumer_exception_mutex;
    std::exception_ptr                     consumer_exception;
};

std::shared_ptr<BlockTransferDispatcher::InflightTicket> BlockTransferDispatcher::trackTransfer() const {
    return std::make_shared<InflightTicket>(*this);
}

BlockTransferDispatcher::BlockTransferDispatcher(std::vector<std::shared_ptr<GroupSet>> groups,
                                                 TransferTransport transport,
                                                 std::shared_ptr<BlockTreeReclaimer> reclaimer):
    groups_(std::move(groups)), transport_(std::move(transport)), reclaimer_(std::move(reclaimer)) {
    if (!transport_.execute_local || !reclaimer_)
        throw std::invalid_argument("block transfer requires an executor and a reclaimer");
}

BlockTransferDispatcher::~BlockTransferDispatcher() {
    shutdown();
}

void BlockTransferDispatcher::shutdown() const {
    if (transport_.shutdown)
        transport_.shutdown();
    waitForTransfers();
}

void BlockTransferDispatcher::waitForTransfers() const {
    std::unique_lock<std::mutex> lock(inflight_mutex_);
    if (inflight_count_ != 0 && drain_observer_for_test_) {
        lock.unlock();
        drain_observer_for_test_();
        lock.lock();
    }
    inflight_cv_.wait(lock, [this] { return inflight_count_ == 0; });
}

std::shared_ptr<TransferAsyncContext> BlockTransferDispatcher::executePerRank(TransferTask task) const {
    const auto numeric_trace_id = task.traceId();
    const auto trace_id         = std::to_string(numeric_trace_id);
    BTC_LOG_DEBUG("transfer_lifecycle event=worker_execute_enter trace=%s request=%ld",
                  trace_id.c_str(), task.requestId().value_or(-1));
    // Allocate the owner and its completion path before registering execution.
    // The safety callback owns the registry, not the dispatcher's business lifetime.
    const auto ticket  = trackTransfer();
    auto       context = std::make_shared<TransferBatchAsyncContext>(task.descriptors().size());
    auto       proof   = std::make_shared<TransferBufferSafety>(
        [owner = reclaimer_, trace_id] { owner->ioFinishedOnWorkerWithTraceID(trace_id); });
    if (numeric_trace_id == 0 || !reclaimer_->registerOnWorkerTaskWithTraceID(trace_id)) {
        const auto* reason = numeric_trace_id == 0 ? "empty transfer trace" : "duplicate transfer trace";
        BTC_LOG_WARNING("%s: trace=%s", reason, trace_id.c_str());
        TransferResult result(ErrorInfo(ErrorCode::INVALID_PARAMS, std::string(reason) + ": " + trace_id),
                              CacheCopyError::NOT_EXECUTED);
        // This input never reaches I/O. Do not finish or overwrite the existing trace.
        result.buffer_safe = true;
        return std::make_shared<CompletedTransferAsyncContext>(std::move(result), task.descriptors().size());
    }
    block_tree_cache_detail::ScopeRollback close_submission([proof] { proof->report(true); });
    if (task.expired()) {
        TransferResult result(
            ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "transfer deadline exceeded before TE submission"),
            CacheCopyError::NOT_EXECUTED);
        result.buffer_safe = true;  // No batch was submitted.
        proof->report(true);
        context->complete(std::move(result));
        return context;
    }
    TransferAsyncContext::DoneCallback complete = [ticket, context](TransferResult result) {
        context->complete(std::move(result));
    };
    TransferResult observation_failure(
        ErrorInfo(ErrorCode::TRANSFER_COMPLETION_UNKNOWN, "failed to observe submitted local transfer completion"));
    task.setCompletionProof(std::move(proof));
    close_submission.dismiss();
    auto child = transport_.execute_local(std::move(task));
    if (!child) {
        context->complete(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "transfer engine returned a null context"));
    } else {
        try {
            child->onDone(complete);
        } catch (...) {
            // The producer still owns its proof even when business observation fails.
            try {
                if (child->done()) {
                    complete(child->result());
                    return context;
                }
            } catch (...) {}
            complete(std::move(observation_failure));
        }
    }
    return context;
}

std::shared_ptr<TransferAsyncContext>
BlockTransferDispatcher::executeMultiRank(TransferTask task, const char* completion_operation) const {
    if (transport_.execute_parallel) {
        return transport_.execute_parallel(std::move(task), completion_operation);
    }
    return executePerRank(std::move(task));
}

std::vector<TransferTargetBlock> BlockTransferDispatcher::resolveTargetBlockRefs(const TransferTask& task) const {
    std::vector<TransferTargetBlock> targets;
    for (const auto& descriptor : task.descriptors()) {
        const auto* group = descriptor.group_set_id < groups_.size() ? groups_[descriptor.group_set_id].get() : nullptr;
        for (size_t member = 0; member < descriptor.target_blocks.size(); ++member) {
            std::shared_ptr<IBlockPool> pool;
            if (group) {
                const auto& pools = group->pools();
                if (descriptor.target_tier == Tier::DEVICE && member < pools.device.size())
                    pool = pools.device[member];
                else if (descriptor.target_tier == Tier::HOST)
                    pool = pools.host;
                else if (descriptor.target_tier == Tier::DISK)
                    pool = pools.disk;
            }
            targets.push_back({std::move(pool), descriptor.target_blocks[member]});
        }
    }
    return targets;
}

void BlockTransferDispatcher::registerTargetsAndSubmitTransfer(TransferTask task,
                                                TransferDoneCallback done,
                                                const char*          completion_operation) const {
    const bool remote = static_cast<bool>(transport_.execute_parallel);
    auto safety_handler = std::make_shared<TargetBlockSafetyHandler>(reclaimer_, task.traceId(), remote, std::move(done));
    // Construct the subscription before starting any I/O. The child's callback
    // vector may still reject it; that path also passes through this finalizer.
    TransferAsyncContext::DoneCallback complete =
        [safety_handler](TransferResult result) { safety_handler->complete(std::move(result)); };
    TransferResult observation_failure(
        ErrorInfo(ErrorCode::TRANSFER_COMPLETION_UNKNOWN, "failed to observe submitted transfer completion"));
    std::shared_ptr<TransferAsyncContext> context;
    const auto ranks = remote ? transport_.participant_addresses.size() : 1;
    if (ranks && !reclaimer_->registerTask(safety_handler->key, {remote, ranks}, resolveTargetBlockRefs(task))) {
        TransferResult duplicate(ErrorInfo(ErrorCode::INVALID_PARAMS, "duplicate or empty transfer trace"),
                                 CacheCopyError::NOT_EXECUTED);
        duplicate.buffer_safe = true;
        safety_handler->done(std::move(duplicate));
        return;
    }
    try {
        context = executeMultiRank(std::move(task), completion_operation);
        if (!context) {
            safety_handler->complete(ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "transfer engine returned a null context"));
            return;
        }
        context->onDone(std::move(complete));
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(safety_handler->consumer_exception_mutex);
            if (safety_handler->consumer_exception == std::current_exception())
                throw;
        }
        if (!context) {
            reclaimer_->unregisterTask(safety_handler->key);
            throw;
        }
        auto result = std::move(observation_failure);
        try {
            if (context && context->done()) {
                result = context->result();
            }
        } catch (...) {
            // A failed observation cannot prove a submitted execution safe.
        }
        safety_handler->complete(std::move(result));
        }
}

void BlockTransferDispatcher::runTransfer(TransferTask         task,
                                          TransferDoneCallback callback,
                                          const char*          completion_operation) const {
    // Keep a local owner even if the final callback completes synchronously.
    const auto ticket = trackTransfer();
    callback = [ticket, block_count = task.descriptors().size(), done = std::move(callback)](TransferResult result) {
        if (!result.ok()) {
            try {
                BTC_LOG_ERROR(
                    "block transfer failed: descriptor_count=%zu, error_type=%s, error_code=%d, details=%s",
                    block_count,
                    cacheCopyErrorName(result.copy_error),
                    static_cast<int>(result.status.code()),
                    result.status.ToString().c_str());
            } catch (...) {
                // Optional diagnostics cannot prevent mandatory business completion.
            }
        }
        done(std::move(result));
    };
    if (task.descriptors().empty()) {
        TransferResult result(ErrorInfo(ErrorCode::INVALID_PARAMS, "empty transfer task"), CacheCopyError::NOT_EXECUTED);
        result.buffer_safe = true;
        callback(std::move(result));
        return;
    }
    if (transport_.execute_parallel && transport_.participant_addresses.empty()) {
        auto result = TransferResult::executionException(true, "Parallel block transfer has no participants");
        result.copy_error = CacheCopyError::NOT_EXECUTED;
        callback(std::move(result));
        return;
    }
    registerTargetsAndSubmitTransfer(std::move(task), std::move(callback), completion_operation);
}

void BlockTransferDispatcher::cancelPendingStagingTransfers() const {
    cancelPendingTransfers();
}

void BlockTransferDispatcher::cancelPendingTransfers() const {
    if (transport_.cancel_pending)
        transport_.cancel_pending();
}

BlockTreeQueueSizes BlockTransferDispatcher::queueSizes() const {
    return transport_.queue_sizes ? transport_.queue_sizes() : BlockTreeQueueSizes{};
}

}  // namespace rtp_llm
