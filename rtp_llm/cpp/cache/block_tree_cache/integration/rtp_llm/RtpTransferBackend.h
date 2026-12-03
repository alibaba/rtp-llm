#pragma once

#include <array>
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferWorkLoop.h"
#include <cstdlib>
#include <exception>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/HostStagingLease.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferBatchAsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferStageTimer.h"

namespace rtp_llm {

class BlockTreeCacheMetricsReporter;
class CacheObserver;
class CrcCopyExecutor;
class HostStagingBlockPool;
enum class BlockIOStatus;

class DiskIOExecutor;

// One physical I/O backend per BTC owner. Only disk completion callbacks cross
// threads; the owner drives CRC, staging waits and subsequent device copies.
class RtpTransferBackend final: public TransferWorkLoop::Backend {
public:
    using HostRows = std::vector<std::shared_ptr<HostBlockRows>>;
    static HostRows allocateRankHostRows(const std::vector<GroupSetPtr>& groups);

    // submit() and advance() run on the core owner. Disk completions wake that owner.
    void submit(const TransferTask& task, TransferAsyncContext::DoneCallback done, TransferStageTimer total) override;
    TransferTask::Clock::time_point advance() override;
    void                            cancelPending() override {
        cancelStaging();
    }
    void setWake(std::function<void()> wake) override {
        wake_ = std::move(wake);
    }
    void drain() override;

    RtpTransferBackend(std::vector<GroupSetPtr>                       groups,
                       std::unique_ptr<CrcCopyExecutor>               crc,
                       DiskIOExecutor*                                disk_io_executor,
                       TransferOperation                              operation,
                       std::shared_ptr<HostStagingBlockPool>          staging,
                       std::shared_ptr<BlockTreeCacheMetricsReporter> metrics_reporter = nullptr,
                       int64_t                                        world_rank       = 0,
                       std::shared_ptr<HostStagingBlockPool>          swa_staging      = nullptr,
                       HostRows                                       host_rows        = {});

private:
    struct Entry;
    using Entries       = std::list<std::unique_ptr<Entry>>;
    using WaitDeadlines = std::multimap<TransferTask::Clock::time_point, Entry*>;
    // Intrusive, allocation-free indexes. The I/O completion queue uses mutex_;
    // other queues belong to the owner. An Entry belongs to at most one queue.
    struct Queue {
        Entry* head{nullptr};
        Entry* tail{nullptr};
        bool   empty() const {
            return head == nullptr;
        }
        void   push(Entry& entry);
        Entry* pop();
        void   remove(Entry& entry);
        Queue  take();
    };
    enum class Step {
        DISK_READ,
        DISK_WRITE,
        CRC_LOAD,
        CRC_EVICT,
        PLAIN_DEVICE_COPY
    };
    // Created and driven by the owner thread. While a disk I/O
    // operation is pending, its callback exclusively writes result; the owner
    // consumes its mutex-published completion before accessing it. Each Entry is one batch.
    struct Entry {
        Entry(TransferTask task, TransferAsyncContext::DoneCallback done);
        TransferTask task;
        // The terminal receipt retains one outcome per descriptor.
        TransferResult                         result;
        TransferAsyncContext::DoneCallback     done;
        Step                                   step{Step::DISK_READ};  // Set by the initial plan.
        std::vector<HostBufferView>            hosts;
        std::vector<HostStagingBlockLease>     staging;
        Entries::iterator                      position;
        Entry*                                 next{nullptr};
        Entry*                                 previous{nullptr};
        Queue*                                 waiting_on{nullptr};
        std::optional<WaitDeadlines::iterator> wait_deadline;
        bool                                   initial_plan{true}, step_started{false};
        TransferStageTimer                     task_timer, finalize_timer, batch_timer, staging_timer, step_timer;
        TransferCrcTiming                      crc_timing;
    };
    struct StagingResource {
        std::array<std::shared_ptr<HostStagingBlockPool>, 2> pools;  // FULL/default, SWA.
        Queue                                                waiting;
    };

    // false means the Entry is waiting for staging or has finished.
    bool               plan(Entry& entry);
    bool               acquireStaging(Entry& entry, bool waiting = false);
    void               releaseStaging(Entry& entry);
    void               confirmStagingIdle(Entry& entry);
    void               retryStaging();
    size_t             stagingIndex(const Entry& entry) const;
    void               tryStep(Entry& entry);
    void               submitCrc(Entry& entry);
    void               submitPlainDeviceCopy(Entry& entry);
    void               submitDisk(Entry& entry);
    bool               acquireRtpStaging(Entry& entry);
    void               publishCompletion(Entry& entry) noexcept;
    void               publishDisk(Entry& entry, BlockIOStatus status) noexcept;
    void               pollOnce();
    static void        recordDiskResult(Entry& entry, BlockIOStatus status) noexcept;
    static void        recordResult(Entry& entry, TransferResult result) noexcept;
    void               consumeStage(Entry& entry);
    void               finish(Entry& entry);
    void               fail(Entry& entry, TransferResult result);
    void               cancelStaging();
    void               waitForResource(Entry& entry, Queue& waiting);
    void               removeWaiter(Entry& entry);
    void               expireResourceWaiters();
    const GroupSetPtr& group(const Entry& entry) const;
    static bool        isDeviceCopy(Step step);
    // An explicit start_us backfills the interval for both observers.
    TransferStageTimer timer(const TransferTask&     task,
                             const char*             stage,
                             size_t                  begin,
                             size_t                  end,
                             AsyncProfileKind        kind,
                             const char*             scope    = "worker_batch",
                             const AsyncProfileSpan* parent   = nullptr,
                             int64_t                 start_us = -1) const noexcept;
    void               startStepTimer(Entry& entry, const char* stage);

    // Private policy: OOM is fatal and never becomes a task failure or retry.
    template<typename Action>
    static decltype(auto) abortOnOom(Action&& action) {
        try {
            return std::forward<Action>(action)();
        } catch (const std::bad_alloc&) {
            std::abort();
        }
    }

    // A submission can throw only before I/O or after a confirmed drain.
    // Accepted asynchronous work settles through its completion callback.
    template<typename Action>
    void withEntry(Entry& entry, Action&& action) noexcept {
        try {
            abortOnOom(std::forward<Action>(action));
        } catch (const std::exception& error) {
            abortOnOom([&] { fail(entry, TransferResult::executionException(true, error.what())); });
        }
    }

    // All resources below outlive the owner thread's join.
    // ==================== Fixed configuration/handles: no WorkLoop lock ====================
    // Initialized before the owner starts. CRC is exclusive to it until join.
    std::vector<GroupSetPtr>         groups_;
    HostRows                         host_rows_;
    std::shared_ptr<CrcCopyExecutor> crc_;
    DiskIOExecutor*                  disk_io_executor_{nullptr};  // Owned through shutdown/join.
    std::function<void()>            wake_;
    TransferOperation                operation_;
    std::shared_ptr<CacheObserver>   metrics_reporter_;
    int64_t                          world_rank_;

    // ==================== Owner-thread-only state: no lock ====================
    // Only load owners have staging. Both class pools and their single wait
    // queue are private to this owner and outlive every staging lease.
    StagingResource      staging_;
    std::map<int, Queue> crc_waiting_;
    Entries              entries_;
    Queue                ready_, completed_;
    WaitDeadlines        wait_deadlines_;
    bool                 has_crc_pending_{false};

    // ==================== Shared state: protected by mutex_ ====================
    // Disk callbacks publish under this mutex and notify the core owner.
    std::mutex mutex_;
    Queue      io_completed_;
};

}  // namespace rtp_llm
