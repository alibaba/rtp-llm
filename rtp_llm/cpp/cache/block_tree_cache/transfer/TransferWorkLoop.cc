#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferWorkLoop.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <pthread.h>
#include <stdexcept>
#include <utility>

#include "rtp_llm/cpp/cache/block_tree_cache/ScopeRollback.h"
#include "rtp_llm/cpp/cache/block_tree_cache/diagnostic/CacheDiagnostics.h"

namespace rtp_llm {

namespace {

TransferResult unsubmittedResult(TransferResult result) {
    // The owner rejected this whole batch before submitting it to the backend.
    result.buffer_safe = true;
    return result;
}

template<class F>
decltype(auto) abortOnOom(F&& action) {
    try {
        return std::forward<F>(action)();
    } catch (const std::bad_alloc&) {
        std::abort();
    }
}
class CallbackTransferBackend final: public TransferWorkLoop::Backend {
public:
    explicit CallbackTransferBackend(TransferWorkLoop::SubmitBatch  submit,
                                     std::shared_ptr<CacheObserver> observer,
                                     int64_t                        rank):
        submit_(std::move(submit)), observer_(std::move(observer)), rank_(rank) {
        if (!submit_)
            throw std::invalid_argument("missing batch submission");
    }
    void setWake(std::function<void()> wake) override {
        wake_ = std::move(wake);
    }

    void submit(const TransferTask& task, TransferAsyncContext::DoneCallback done, TransferStageTimer total) override {
        const auto& d     = task.descriptors().front();
        const char* stage = d.target_tier == Tier::DEVICE ? "h2d" :
                            d.source_tier == Tier::DEVICE ? "d2h" :
                            d.source_tier == Tier::DISK   ? "disk_read" :
                                                            "disk_write";
        auto        batch = std::make_shared<Batch>();
        batch->done       = std::move(done);
        batch->total      = std::move(total);
        batch->step       = TransferStageTimer(observer_.get(),
                                         stage,
                                         task.requestId().value_or(-1),
                                         0,
                                         task.descriptors().size(),
                                         rank_,
                                         "worker_batch",
                                         batch->total.trace().transferId(),
                                         CacheStageContext::local(d.source_tier, d.target_tier),
                                         AsyncProfileKind::Lifecycle,
                                         &batch->total.trace());
        auto complete     = [this, batch](TransferResult result) {
            if (batch->claimed.exchange(true))
                return;
            std::lock_guard<std::mutex> lock(mutex_);
            batch->result = std::move(result);
            if (tail_)
                tail_->next = batch;
            else
                completed_ = batch;
            tail_ = batch.get();
            wake_();
        };
        try {
            submit_(task, complete);
        } catch (const std::bad_alloc&) {
            std::abort();
        } catch (const std::exception& error) {
            // Callback adapters may only throw before admission or after a confirmed drain.
            complete(TransferResult::executionException(true, error.what()));
        }
    }

    TransferTask::Clock::time_point advance() override {
        std::shared_ptr<Batch> completed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            completed = std::move(completed_);
            tail_     = nullptr;
        }
        while (completed) {
            auto batch    = std::move(completed);
            completed     = std::move(batch->next);
            const bool ok = batch->result.ok() && batch->result.buffer_safe;
            batch->step.finish(ok);
            batch->total.finish(ok);
            batch->done(std::move(batch->result));
        }
        return TransferTask::Clock::time_point::max();
    }

private:
    struct Batch {
        std::shared_ptr<Batch>             next;
        std::atomic<bool>                  claimed{false};
        TransferAsyncContext::DoneCallback done;
        TransferResult                     result;
        TransferStageTimer                 total, step;
    };
    TransferWorkLoop::SubmitBatch  submit_;
    std::shared_ptr<CacheObserver> observer_;
    int64_t                        rank_;
    std::mutex                     mutex_;
    std::shared_ptr<Batch>         completed_;
    Batch*                         tail_{nullptr};
    std::function<void()>          wake_;
};
}  // namespace

TransferWorkLoop::Entry::Entry(TransferTask t, BeforeCompleteCallback before):
    task(std::move(t)),
    context(std::make_shared<TransferBatchAsyncContext>(task.descriptors().size(), nullptr, task.completionProof())),
    before_complete(std::move(before)) {}

TransferWorkLoop::TransferWorkLoop(TransferOperation              operation,
                                   size_t                         limit,
                                   size_t                         capacity,
                                   std::shared_ptr<CacheObserver> observer,
                                   int64_t                        rank,
                                   size_t                         worker,
                                   SubmitBatch                    submit):
    TransferWorkLoop(operation,
                     limit,
                     capacity,
                     observer,
                     rank,
                     worker,
                     std::make_unique<CallbackTransferBackend>(std::move(submit), observer, rank)) {}

TransferWorkLoop::TransferWorkLoop(TransferOperation              operation,
                                   size_t                         limit,
                                   size_t                         capacity,
                                   std::shared_ptr<CacheObserver> observer,
                                   int64_t                        rank,
                                   size_t                         worker,
                                   std::unique_ptr<Backend>       backend):
    backend_(std::move(backend)),
    batch_limit_(limit),
    capacity_(capacity),
    metrics_reporter_(std::move(observer)),
    world_rank_(rank),
    thread_name_((operation == TransferOperation::LOAD ? "btc_load_" : "btc_evict_") + std::to_string(worker)) {
    if (!backend_ || !limit || !capacity)
        throw std::invalid_argument("transfer owner requires a backend and positive limits");
    if (capacity > std::numeric_limits<size_t>::max() / limit)
        throw std::overflow_error("async transfer descriptor capacity overflow");
    backend_->setWake([this] { wake(); });
}

TransferWorkLoop::~TransferWorkLoop() {
    shutdown();
}

void TransferWorkLoop::waitForIdle() {
    assert(thread_.get_id() != std::this_thread::get_id());
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return entry_count_ == 0 && !driving_; });
}

void TransferWorkLoop::start() {
    abortOnOom([&] {
        thread_ = std::thread([this] {
#if defined(__APPLE__)
            const auto error = pthread_setname_np(thread_name_.c_str());
#else
            const auto error = pthread_setname_np(pthread_self(), thread_name_.c_str());
#endif
            if (error)
                BTC_LOG_WARNING("cannot name transfer owner %s: %s", thread_name_.c_str(), std::strerror(error));
            BTC_LOG_INFO("BlockTree transfer owner: name=%s rank=%ld", thread_name_.c_str(), world_rank_);
            run();
        });
    });
}

std::shared_ptr<TransferAsyncContext>
TransferWorkLoop::reject(const TransferTask& task, const char* message, ErrorCode code) {
    const auto count = task.descriptors().size();
    auto       total = timer(task, "worker_task_total", 0, count, AsyncProfileKind::Lifecycle, "worker_task");
    auto       queue = timer(
        task, "transfer_queue_wait", 0, count, AsyncProfileKind::Wait, "worker_task", nullptr, total.startSteadyUs());
    const auto end_us = (total || queue) ? AsyncProfileSession::steadyNowUs() : -1;
    queue.finishAtSteady(end_us, false);
    total.finishAtSteady(end_us, false);
    return std::make_shared<CompletedTransferAsyncContext>(
        unsubmittedResult(TransferResult(ErrorInfo(code, message), CacheCopyError::NOT_EXECUTED)),
        count,
        task.completionProof());
}

std::shared_ptr<TransferAsyncContext>
TransferWorkLoop::execute(TransferTask&& task, BeforeCompleteCallback&& before_complete, bool* retryable) {
    if (retryable) {
        *retryable = false;
    }
    block_tree_cache_detail::ScopeRollback unsubmitted([proof = task.completionProof()] {
        if (proof)
            proof->report(true);
    });
    return abortOnOom([&]() -> std::shared_ptr<TransferAsyncContext> {
        const auto count = task.descriptors().size();
        if (!count)
            return reject(task, "empty WorkLoop transfer", ErrorCode::INVALID_PARAMS);
        if (task.expired())
            return reject(task, "transfer expired before WorkLoop admission", ErrorCode::DEADLINE_EXCEEDED);
        std::unique_lock<std::mutex> lock(mutex_);
        if (!accepting_) {
            lock.unlock();
            return reject(task, "async transfer owner stopped", ErrorCode::EXECUTION_EXCEPTION);
        }
        if (entry_count_ == capacity_) {
            if (retryable) {
                *retryable = true;
                unsubmitted.dismiss();  // The caller will retry the same physical batch.
                return nullptr;
            }
            lock.unlock();
            return reject(task, "RESOURCE_EXHAUSTED: async transfer queue full", ErrorCode::EXECUTION_EXCEPTION);
        }
        // Admission and the move are atomic with respect to competing submitters
        // and shutdown. The resident budget counts unfinished batches.
        auto    total_timer = timer(task, "worker_task_total", 0, count, AsyncProfileKind::Lifecycle, "worker_task");
        auto    queue_timer = timer(task,
                                 "transfer_queue_wait",
                                 0,
                                 count,
                                 AsyncProfileKind::Wait,
                                 "worker_task",
                                 &total_timer.trace(),
                                 total_timer.startSteadyUs());
        Entries incoming;
        incoming.push_back(std::make_unique<Entry>(std::move(task), std::move(before_complete)));
        incoming.front()->task_timer  = std::move(total_timer);
        incoming.front()->queue_timer = std::move(queue_timer);
        auto context                  = incoming.front()->context;
        unsubmitted.dismiss();
        incoming_.splice(incoming_.end(), incoming);
        ++entry_count_;
        cv_.notify_all();
        return context;
    });
}

void TransferWorkLoop::stopAdmission() {
    std::lock_guard<std::mutex> lock(mutex_);
    accepting_ = false;
    cv_.notify_all();
}

void TransferWorkLoop::cancelPending() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancel_pending_ = true;
    cv_.notify_all();
}

void TransferWorkLoop::shutdown() {
    stopAdmission();
    if (thread_.joinable()) {
        thread_.join();
        backend_->drain();
    }
}

size_t TransferWorkLoop::outstandingBatches() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entry_count_;
}

TransferStageTimer TransferWorkLoop::timer(const TransferTask&     task,
                                           const char*             stage,
                                           size_t                  begin,
                                           size_t                  end,
                                           AsyncProfileKind        kind,
                                           const char*             scope,
                                           const AsyncProfileSpan* parent,
                                           int64_t                 start_us) const noexcept {
    return TransferStageTimer(
        metrics_reporter_.get(),
        stage,
        task.requestId().value_or(-1),
        begin,
        end,
        world_rank_,
        scope,
        parent ? parent->transferId() : task.traceId(),
        task.descriptors().empty() ?
            CacheStageContext::local(Tier::NONE, Tier::NONE) :
            CacheStageContext::local(task.descriptors().front().source_tier, task.descriptors().front().target_tier),
        kind,
        parent,
        start_us);
}

void TransferWorkLoop::wake() {
    std::lock_guard<std::mutex> lock(mutex_);
    notified_ = true;
    cv_.notify_all();
}

void TransferWorkLoop::submit(Entry& entry) {
    const bool expired = entry.task.expired();
    entry.queue_timer.finish(!expired);
    if (expired) {
        finish(entry,
               unsubmittedResult(
                   TransferResult(ErrorInfo(ErrorCode::DEADLINE_EXCEEDED, "transfer expired in WorkLoop queue"),
                                  CacheCopyError::NOT_EXECUTED)));
        return;
    }
    // Both native and injected device I/O deliver one terminal receipt on this owner.
    try {
        backend_->submit(
            entry.task,
            [this, &entry](TransferResult result) { finish(entry, std::move(result)); },
            std::move(entry.task_timer));
    } catch (const std::bad_alloc&) {
        std::abort();
    } catch (const std::exception& error) {
        finish(entry, TransferResult::executionException(true, error.what()));
    }
}

void TransferWorkLoop::finish(Entry& entry, TransferResult result) {
    if (!result.block_errors.empty() && result.block_errors.size() != entry.task.descriptors().size())
        result = TransferResult::executionException(result.buffer_safe, "invalid worker receipt size");
    if (!result.buffer_safe)
        result.status.setErrorCode(ErrorCode::TRANSFER_COMPLETION_UNKNOWN);
    entry.task_timer.finish(result.ok());
    try {
        if (entry.before_complete)
            entry.before_complete(result);
    } catch (const std::bad_alloc&) {
        std::abort();
    } catch (...) {
        BTC_LOG_WARNING("async transfer before_complete callback failed");
    }
    entry.context->complete(std::move(result));
    entries_.erase(entry.position);
    std::lock_guard<std::mutex> lock(mutex_);
    --entry_count_;
    cv_.notify_all();
}

void TransferWorkLoop::run() {
    using Clock = TransferTask::Clock;
    auto next   = Clock::time_point::max();
    for (;;) {
        Entries incoming;
        bool    cancel;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            auto                         ready = [&] {
                return notified_ || cancel_pending_ || !incoming_.empty() || (!accepting_ && entry_count_ == 0);
            };
            if (next == Clock::time_point::max())
                cv_.wait(lock, ready);
            else if (next > Clock::now())
                cv_.wait_until(lock, next, ready);
            if (!accepting_ && entry_count_ == 0)
                return;
            driving_  = true;
            notified_ = false;
            cancel    = std::exchange(cancel_pending_, false);
            incoming.splice(incoming.end(), incoming_);
        }
        if (cancel)
            backend_->cancelPending();
        // Settle earlier I/O and unblock its successors before admitting new jobs.
        next               = backend_->advance();
        const bool has_new = !incoming.empty();
        while (!incoming.empty()) {
            auto  it    = incoming.begin();
            auto& entry = **it;
            entries_.splice(entries_.end(), incoming, it);
            entry.position = it;
            submit(entry);
        }
        if (has_new)
            next = backend_->advance();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            driving_ = false;
            if (!entry_count_)
                cv_.notify_all();
        }
    }
}

}  // namespace rtp_llm
