#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/MallocStatus.h"
#include "rtp_llm/cpp/cache/block_tree_cache/storage_backend/StorageBackend.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTypes.h"

namespace rtp_llm {

class LoadContextCoordinator;
class LoadOperation;
class BlockTree;
class CacheObserver;

struct LoadMatchResult {
    // Keep bool-returning callbacks source-compatible. A callback failure that
    // does not provide a capacity verdict is terminal rather than eligible for
    // PREFILL's post-allocation transfer fallback.
    LoadMatchResult(bool success, MallocStatus malloc_status = MallocStatus::NONE):
        success(success),
        malloc_status(success                             ? MallocStatus::NONE :
                      malloc_status == MallocStatus::NONE ? MallocStatus::INTERNAL_ERROR :
                                                            malloc_status) {}

    bool         success;
    MallocStatus malloc_status;
};

class LoadAsyncContext: public AsyncContext, public std::enable_shared_from_this<LoadAsyncContext> {
public:
    enum class State : int {
        PENDING,
        SUCCEEDED,
        FAILED
    };
    using MatchCallback           = std::function<LoadMatchResult(LoadAsyncContext&, size_t matched_blocks)>;
    using SettlementReadyCallback = std::function<void(const std::shared_ptr<LoadAsyncContext>& context)>;

    LoadAsyncContext(std::vector<TransferDescriptor>                load_descs,
                     std::vector<bool>                              joined_load,
                     std::vector<std::shared_ptr<LoadOperation>>    load_operations,
                     size_t                                         local_matched_blocks,
                     size_t                                         matched_device_blocks,
                     size_t                                         matched_device_host_blocks,
                     std::function<bool(size_t)>                    valid_prefix,
                     uint64_t                                       context_id,
                     const std::shared_ptr<LoadContextCoordinator>& coordinator,
                     std::shared_ptr<StorageBackend>                storage_backend  = nullptr,
                     StorageRequest                                 storage_request  = {},
                     const CacheObserver*           metrics_reporter = nullptr);
    ~LoadAsyncContext() override;

    virtual bool           empty() const;
    uint64_t               contextId() const;
    std::optional<int64_t> requestId() const {
        return request_id_;
    }
    uint64_t workflowId() const {
        return backend_task_.traceId();
    }
    size_t localMatchedBlocks() const;
    size_t matchedBlocks() const;
    size_t matchedBlocks(Tier tier) const;
    size_t matchedBlocks(Tier tier, size_t prefix) const;
    size_t deviceReadyBlocks() const;
    bool   hostTransfersSucceeded() const;
    virtual bool needBackendMatch() const;
    // True once the storage lookup permits allocation. Device readiness is
    // reported separately by deviceReadyBlocks()/onDone().
    virtual bool planReady() const;

    void                       setMatchCallback(MatchCallback callback);
    void                       setSettlementReadyCallback(SettlementReadyCallback callback);
    virtual bool               startBackendMatch();
    void                       setTargetBlocks(size_t desc_index, std::vector<BlockIdxType> target_blocks);
    bool                       createLoadOperations(BlockTree& tree);
    const std::vector<size_t>& newLoadIndices() const {
        return new_load_indices_;
    }
    const std::vector<std::shared_ptr<LoadOperation>>& loadOperations() const {
        return load_operations_;
    }
    // A split scheduler obtains the native remote match before allocating
    // Device targets, then resumes the same backend request after binding.
    void startBackendMatchPaused(MatchCallback callback);
    bool resumeBackendRead();
    void setBackendTargetBlock(size_t key_index, size_t handle_index, BlockIdxType target_block);

    const std::vector<TransferDescriptor>&              loadDescs() const;
    const std::vector<bool>&                            joinedLoads() const;
    const std::vector<std::vector<StorageBlockHandle>>& backendHandles() const;

    virtual bool commit();

    virtual bool abortPending();
    bool completeTransfers(size_t                 count,
                           bool                   success,
                           Tier                   source_tier        = Tier::NONE,
                           std::optional<int64_t> join_start_time_us = std::nullopt);
    void cancelUnsubmittedTransfers();
    bool aggregateSuccess() const;
    bool localTransfersSucceeded() const;
    bool localLoadSucceeded() const;
    bool backendTimedOut() const;
    bool deadlineExceeded() const {
        return backend_deadline_state_.load() == State::FAILED;
    }
    bool    settle(bool success, bool host_success = false);
    bool    onTaskFail();
    void    waitDone() override;
    void    onDone(DoneCallback callback) override;
    bool    done() const override;
    bool    success() const override;
    int64_t completionTimeUs() const {
        return completion_time_us_.load();
    }
    ErrorInfo    errorInfo() const override;
    void         deferRelease(std::function<void()> release_refs);
    MallocStatus mallocStatus() const;

protected:
    // A composed load publishes one device-ready boundary after its child copies settle.
    void finishAt(size_t ready_blocks, bool success);
    LoadContextCoordinator& coordinator() const { return *coordinator_; }

private:
    void markAborted();
    void subscribeToJoinedLoads();
    void unsubscribeFromJoinedLoads();
    void onBackendMatch(size_t matched_blocks_num, std::shared_ptr<StorageBackendMatchMeta> match_meta, bool success);
    void launchBackendRead(std::shared_ptr<StorageBackendMatchMeta> match_meta);
    void onBackendRead(ErrorInfo error);
    void failBeforeCommit();
    void failCommit();
    void finishIfReadyLocked(bool& notify, SettlementReadyCallback& settlement_ready_callback);
    void dispatchCompletion(bool notify, SettlementReadyCallback settlement_ready_callback);
    ErrorInfo completionErrorLocked() const;
    void      notifyCompletion();

    std::shared_ptr<LoadContextCoordinator>     coordinator_;
    const CacheObserver*        metrics_reporter_;
    const uint64_t                              context_id_;
    std::vector<TransferDescriptor>             load_descs_;
    std::vector<bool>                           joined_load_;
    std::vector<size_t>                         new_load_indices_;
    std::vector<std::shared_ptr<LoadOperation>> load_operations_;
    const size_t                                local_matched_blocks_{0};
    size_t                                      matched_blocks_{0};
    size_t                                      backend_matched_blocks_{0};
    std::array<size_t, 3>                       matched_blocks_by_tier_{};
    std::unordered_map<size_t, Tier>            reuse_tier_by_path_;
    const size_t                                matched_device_host_blocks_{0};
    size_t                                      device_ready_blocks_{0};

    std::shared_ptr<StorageBackend> storage_backend_;
    const std::optional<int64_t>    request_id_;
    StorageRequest                  storage_request_;
    const TransferTask              backend_task_;
    std::function<bool(size_t)>     valid_prefix_;
    MatchCallback                   match_callback_;
    const bool                      need_backend_match_{false};
    std::atomic<bool>               backend_plan_ready_{false};
    bool                            backend_started_{false};
    bool                            backend_pending_{false};
    bool                            pause_backend_read_{false};
    bool                            backend_read_prepared_{false};
    std::shared_ptr<StorageBackendMatchMeta> paused_match_meta_;
    // SUCCEEDED closes the remote business budget; FAILED latches its expiry.
    mutable std::atomic<State> backend_deadline_state_{State::SUCCEEDED};
    std::atomic<bool>          commit_started_{false};
    bool                       committed_{false};

    std::mutex backend_match_mutex_;

    std::atomic<State>        state_{State::PENDING};
    std::atomic<int64_t>      completion_time_us_{0};
    std::atomic<MallocStatus> malloc_status_{MallocStatus::NONE};
    mutable std::mutex        mutex_;
    std::condition_variable   cv_;
    size_t                    remaining_transfer_count_{0};
    std::atomic<size_t>       remaining_join_count_{0};
    bool                      has_local_failure_{false};
    bool                      has_host_failure_{false};
    bool                      local_load_succeeded_{false};
    ErrorInfo                 backend_error_{ErrorInfo::OkStatus()};
    ErrorInfo                 error_info_{ErrorInfo::OkStatus()};
    bool                      settlement_ready_{false};
    SettlementReadyCallback   settlement_ready_callback_;
    std::vector<DoneCallback> callbacks_;

    AsyncProfileSpan  workflow_span_, join_span_;
    std::atomic<bool> workflow_trace_finished_{false}, join_trace_finished_{false};
    friend class LoadContextCoordinator;
};

class LoadContextCoordinator: public std::enable_shared_from_this<LoadContextCoordinator> {
public:
    using CommitCallback = std::function<bool(const std::shared_ptr<LoadAsyncContext>& context)>;
    using AbortCallback  = std::function<void(LoadAsyncContext& context)>;

    LoadContextCoordinator(CommitCallback                             commit_callback,
                           AbortCallback                              abort_callback,
                           std::function<bool(std::function<void()>)> defer_cleanup    = {},
                           const CacheObserver*       metrics_reporter = nullptr);

    std::optional<uint64_t> reserveContextId();
    std::shared_ptr<LoadAsyncContext> create(std::vector<TransferDescriptor>             load_descs,
                                             std::vector<bool>                           joined_load,
                                             std::vector<std::shared_ptr<LoadOperation>> load_operations,
                                             size_t                                      local_matched_blocks,
                                             size_t                                      matched_device_blocks      = 0,
                                             size_t                                      matched_device_host_blocks = 0,
                                             std::function<bool(size_t)>                 valid_prefix    = {},
                                             std::shared_ptr<StorageBackend>             storage_backend = nullptr,
                                             StorageRequest                              storage_request = {});
    bool                              registerContext(const std::shared_ptr<LoadAsyncContext>& context);
    bool                              forgetPendingContext(uint64_t context_id);
    bool                              commit(uint64_t context_id);
    bool                              abort(LoadAsyncContext& context) noexcept;
    void                              shutdown();

private:
    using PendingContextMap = std::unordered_map<uint64_t, std::weak_ptr<LoadAsyncContext>>;

    void retireActiveCallback();
    bool beginActiveCallback();

    friend class LoadAsyncContext;

    std::mutex                                 mutex_;
    std::condition_variable                    cv_;
    bool                                       accepting_{true};
    uint64_t                                   next_context_id_{1};
    size_t                                     active_callbacks_{0};
    PendingContextMap                          pending_contexts_;
    CommitCallback                             commit_callback_;
    AbortCallback                              abort_callback_;
    std::function<bool(std::function<void()>)> defer_cleanup_;
    const CacheObserver*       metrics_reporter_;
    std::function<void()>                      shutdown_wait_observer_for_test_;
};

}  // namespace rtp_llm
