#pragma once

#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferStageTimer.h"

namespace rtp_llm {

class TransferWorkLoop {
public:
    using BeforeCompleteCallback = std::function<void(const TransferResult&)>;
    using SubmitBatch            = std::function<void(const TransferTask&, TransferAsyncContext::DoneCallback)>;

    // A per-owner backend. submit, advance and cancelPending run on the owner
    // thread. Deliver completions there, holding physical resources through the
    // callback. External I/O callbacks may only enqueue work and invoke wake.
    // submit may throw only before physical admission or after a confirmed drain.
    // If submit throws, it must neither call nor retain done. An accepted batch
    // must deliver exactly one receipt, including on cancellation.
    class Backend {
    public:
        virtual ~Backend()                                                                               = default;
        virtual void setWake(std::function<void()> wake)                                                 = 0;
        virtual void submit(const TransferTask&, TransferAsyncContext::DoneCallback, TransferStageTimer) = 0;
        virtual TransferTask::Clock::time_point advance()                                                = 0;
        virtual void                            cancelPending() {}
        virtual void                            drain() {}
    };

    TransferWorkLoop(TransferOperation              operation,
                     size_t                         batch_limit,
                     size_t                         capacity,
                     std::shared_ptr<CacheObserver> observer,
                     int64_t                        rank,
                     size_t                         worker,
                     SubmitBatch                    submit);
    TransferWorkLoop(TransferOperation              operation,
                     size_t                         batch_limit,
                     size_t                         capacity,
                     std::shared_ptr<CacheObserver> observer,
                     int64_t                        rank,
                     size_t                         worker,
                     std::unique_ptr<Backend>       backend);
    ~TransferWorkLoop();
    void start();
    std::shared_ptr<TransferAsyncContext>
           execute(TransferTask&& task, BeforeCompleteCallback&& before = {}, bool* retryable = nullptr);
    size_t batchLimit() const noexcept {
        return batch_limit_;
    }
    void   stopAdmission();
    void   cancelPending();
    void   shutdown();
    void   waitForIdle();
    size_t outstandingBatches() const;

private:
    struct Entry;
    using Entries = std::list<std::unique_ptr<Entry>>;
    struct Entry {
        Entry(TransferTask task, BeforeCompleteCallback before);
        TransferTask                               task;
        std::shared_ptr<TransferBatchAsyncContext> context;
        BeforeCompleteCallback                     before_complete;
        TransferStageTimer                         task_timer, queue_timer;
        Entries::iterator                          position;
    };

    std::shared_ptr<TransferAsyncContext> reject(const TransferTask&, const char*, ErrorCode);
    TransferStageTimer                    timer(const TransferTask&,
                                                const char*,
                                                size_t,
                                                size_t,
                                                AsyncProfileKind,
                                                const char*             scope    = "worker_batch",
                                                const AsyncProfileSpan* parent   = nullptr,
                                                int64_t                 start_us = -1) const noexcept;
    void                                  run();
    void                                  submit(Entry& entry);
    void                                  finish(Entry& entry, TransferResult result);
    void                                  wake();

    std::unique_ptr<Backend>       backend_;
    size_t                         batch_limit_, capacity_;
    std::shared_ptr<CacheObserver> metrics_reporter_;
    int64_t                        world_rank_;
    std::string                    thread_name_;
    Entries                        entries_, incoming_;
    mutable std::mutex             mutex_;
    std::condition_variable        cv_;
    bool                           accepting_{true}, cancel_pending_{false}, notified_{false};
    bool                           driving_{false};
    size_t                         entry_count_{0};
    std::thread                    thread_;
};
}  // namespace rtp_llm
