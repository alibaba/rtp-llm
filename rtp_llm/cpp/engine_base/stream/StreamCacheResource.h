#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/engine_base/stream/ResourceContext.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/LinearReplayPool.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"

namespace rtp_llm {

class AsyncContext;
class LoadAsyncContext;
class GenerateStream;
struct MallocResult;

struct LinearReplayWindow {
    int32_t                                produced_steps = 0;
    int32_t                                produced_log_bank = 0;
    torch::Tensor                          accept_len_gpu;
    torch::Tensor                          anchor_block_ids_gpu;
    torch::Tensor                          anchor_processed_len_gpu;
    std::shared_ptr<LinearReplayLease>     lease;
    std::shared_ptr<LinearReplayBlockHold> state_block_hold;
    std::shared_ptr<torch::Event>          device_ready;
};

struct LinearReplayRound {
    std::shared_ptr<LinearReplayLease>        lease;
    std::shared_ptr<const LinearReplayWindow> previous_window;
    std::shared_ptr<LinearReplayBlockHold>    state_block_hold;
    std::vector<int32_t>                      initial_block_ids;
    std::shared_ptr<LinearReplayBlockHold>    initial_state_hold;

    int32_t historyLogBank() const {
        return previous_window ? previous_window->produced_log_bank : 0;
    }
};

class StreamCacheResource {
    friend class GenerateStream;

public:
    StreamCacheResource(GenerateStream*        stream,
                        const ResourceContext& resource_context,
                        bool                   need_release_resource = true,
                        const std::string&     adapter_name          = ""):
        stream_(stream),
        batch_kv_cache_resource_(std::make_shared<BatchKVCacheResource>()),
        resource_context_(resource_context),
        need_release_resource_(need_release_resource) {}

    ~StreamCacheResource() = default;

    void                 init(int batch_size);
    bool                 hasCacheKeys() const;
    const CacheKeysType& cacheKeys(int32_t batch_id) const;
    absl::Status         initKVBlock();
    absl::Status         waitForAllocatorLoad();
    // Empty while pending; a terminal status preserves retryable materialization failures.
    std::optional<absl::Status> pollAllocatorLoad();
    absl::Status                           incrKVBlock(int seq_len_override = -1, bool preserve_inflight = false);
    void                                   publishPrefillCache(int processed_length);
    std::shared_ptr<LinearReplayLease>     linearReplayLease() const {
        return linear_replay_.lease;
    }
    // Reserve decode capacity at admission, before Prefill or asynchronous loads.
    bool reserveLinearReplaySlot(bool* newly_reserved = nullptr);
    // Roll back only a new admission reservation that made no KV/load progress.
    void                                   releaseUnusedLinearReplaySlot();
    std::shared_ptr<LinearReplayBlockHold> holdLinearReplayBlocks();
    // Called under the owning stream's mutex after token/cache-layout commit.
    // Record only; the scheduler drains this watermark before admission or allocation so an
    // async output worker never mutates the host block table during gather.
    void reclaimLinearHistory(int committed_tokens);
    // Both methods require the owning stream mutex. Eligibility describes
    // future decode as well as current execution, so a fresh context is allowed.
    bool                        canReclaimLinearHistory(int target_batch_size) const;
    void                        drainLinearHistory();
    void                        fakeInitKVBlock(size_t reserved_blocks = 0);
    int                         tryReleaseKVBlock(size_t nums);
    // Called under the stream lock. Each new event covers prior writes on the same compute stream.
    void setKVCacheWriteProgress(uint64_t step, const std::shared_ptr<torch::Event>& event) {
        writeback_kv_step_ = step;
        kv_cache_write_event_ = event;
    }
    void                        freeBatchBlocks(size_t batch_id, std::vector<int>& blocks);
    void                        releaseResource();
    void                        failPrefillPublication(const ErrorInfo& error);
    bool                        asyncLoadCache();
    bool                        loadCacheDone();
    // Register one scheduler wakeup per allocator load without owning its lifetime.
    std::shared_ptr<AsyncContext> takeLoadCompletionContext();

    // swap all linear groups rhs and lhs
    void swapLinearBlocks(int32_t batch_id, size_t rhs, size_t lhs);

    // TODO, remove this after remove fallback
    int singleBatchNeedBlocks(int seq_len, int reserve_step) const;
    int estimatePeakNeedBlocks(int                seq_len,
                               int                common_seq_len,
                               int                remaining_tokens,
                               int                reserve_step,
                               int                target_batch_size,
                               const std::string& pool_tag = {}) const;

    int curBlocksNum() const;
    int mallocFailedTimes() const;
    // Count each decision to retry, even if cancelled before the next allocation.
    void reportMallocRetry() const;
    bool isContextStream() const;

    const BatchKVCacheResource& kvCache() const;
    BatchKVCacheResource&       kvCacheMutable();
    void                        setKVCache(const BatchKVCacheResource& kv_cache_resource);

    // Returns false when the ordinary kernel block table should be used.
    bool copyChunkKernelBlocks(int batch, const std::string& tag, int32_t* dst) const;
    void advanceLinearPrefillChunk(int end_tokens);
    void completeLinearPrefillChunk(int prefix_tokens, int chunk_len);

    // Rebuild KV block ownership for beam/multiple-return sequences.
    // This records copy mappings; caller must execute them via
    // getKVBlockUpdateMapping/KVCacheManager::blockBatchCopy before reuse.
    bool updateKVBlock(const std::vector<int>& block_src_batch, bool copy_last_block, int valid_tail_tokens = 0);

    // clear block copy mapping
    void clearKVBlockUpdateMapping() {
        block_update_mapping_.clear();
    }

    void setKVBlockUpdateMapping(const std::vector<TaggedBlockIdPair>& mapping) {
        block_update_mapping_ = mapping;
    }

    // get block copy mapping of last kv cache update
    const std::vector<TaggedBlockIdPair>& getKVBlockUpdateMapping() const {
        return block_update_mapping_;
    }

    const ResourceContext& resourceContext() const {
        return resource_context_;
    }

    int seqSizePerBlock() const {
        return resource_context_.cache_manager->cacheConfig().seq_size_per_block;
    }

    // KVCacheResource reuse counters follow the topology's canonical cache-key namespace.
    int reuseBlockTokens() const {
        const auto& mapper = resource_context_.cache_manager->cpSlotMapper();
        return mapper ? mapper->reuseBlockTokens(resource_context_.cache_manager->cacheConfig()) : seqSizePerBlock();
    }

    void setNeedReleaseResource(bool need_release_resource) {
        need_release_resource_ = need_release_resource;
    }

    bool p2pReleasePending() const;

    bool isResourceReleased() const {
        return resource_released_;
    }

    // Set only before the first allocation of a stream that will load its final
    // linear state from a prefill peer. This must not be inferred from the role
    // or isContextStream(), which is still true during the initial PD allocation.
    void setPDDecodeLinearTailOnly(bool enabled) {
        pd_decode_linear_tail_only_ = enabled;
    }

    // Borrow the owning stream pointer; used by GenerateStateMachine to query
    // async-bookkeeping state without duplicating accessors here. Lifetime is
    // bound by the GenerateStream that owns this StreamCacheResource.
    GenerateStream* stream() const {
        return stream_;
    }

    bool reuseCache() const;
    bool enableMemoryCache() const;
    bool enableDeviceCache() const;
    bool writebackEligible() const;
    // A missing request value preserves legacy service-level behavior.
    static bool resolveWritebackEnabled(bool deployment_enabled, const std::optional<bool>& request_enabled) noexcept;
    bool enableDiskCache() const;
    bool enableCacheLookup() const;
    Tier insertTarget() const;
    void reportCacheReuseMetrics();

    std::string debugString() const {
        std::stringstream debug_string;
        debug_string << "StreamCacheResource {"
                     << "need_release_resource: " << need_release_resource_ << ", batch_resource: ";

        debug_string << batch_kv_cache_resource_->debugString();

        debug_string << "}";
        return debug_string.str();
    }

private:
    void         trackReleasedP2PLoad();
    LinearCachePolicy linearCachePolicy(int target_batch_size) const;
    int               linearPrefillPromptTokens(bool reuse_cache) const;
    // P peer metadata is set after stream construction; refresh before estimation or first allocation.
    void         configureWritebackRetention() const;
    void         clearCacheReuseState();
    void         finalizeReuseAccounting();
    void         recordCacheReuseMallocResult(const MallocResult& result);
    void         publishReuseLengths(int total_length, int host_length, int disk_length, int backend_length);
    absl::Status finalizeAllocatorLoad();
    size_t       treeCoveredBlockNum() const;
    bool         deferAllocatorLoadRelease();
    void         publishAllocatorReuse(const LoadAsyncContext& context, bool local_only);
    absl::Status prepareLinearReplayResources(bool prepare_tails = true);

    GenerateStream*                stream_;
    BatchKVCacheResourcePtr        batch_kv_cache_resource_;
    ResourceContext                resource_context_;
    std::vector<TaggedBlockIdPair> block_update_mapping_;

    bool                             need_release_resource_ = true;
    bool                             last_block_aligned_    = false;
    int                              malloc_failed_times_   = 0;
    bool                             fake_inited_           = false;
    bool                             resource_released_     = false;
    bool                             skip_remote_cache_     = false;
    // Linear history reclaim: tokens committed to the reclaimable prefix
    // while the request keeps streaming; released once the prefix is marked.
    int                              pending_linear_history_committed_tokens_ = 0;
    bool                             pd_decode_linear_tail_only_              = false;
    uint64_t                         writeback_kv_step_ = 0;
    std::shared_ptr<torch::Event>     kv_cache_write_event_;
    std::shared_ptr<AsyncContext>    allocator_load_context_;
    std::weak_ptr<AsyncContext>       notified_load_context_;
    ReuseAccounting                  reuse_accounting_;
    bool                             reuse_accounting_done_ = false;
    RtpLLMCacheReuseMetricsCollector cache_reuse_metrics_;
    int64_t                          malloc_begin_time_us_    = 0;
    int64_t                          load_wait_begin_time_us_ = 0;
    std::shared_ptr<AsyncContext>    p2p_load_context_;
    std::weak_ptr<AsyncContext>      released_p2p_load_context_;
    absl::Status                     allocator_load_error_;
    bool                             p2p_cancel_requested_{false};

    // Physical block pins held for PD separation.
    // Window access remains protected by the owning stream's async-state mutex.
    struct LinearReplayState {
        std::shared_ptr<LinearReplayLease>        lease;
        std::shared_ptr<LinearReplayBlockHold>    initial_state_hold;
        std::vector<int32_t>                      initial_block_ids;
        std::shared_ptr<const LinearReplayWindow> window;

        void clearInitialState() {
            initial_block_ids.clear();
            initial_state_hold.reset();
        }
    } linear_replay_;
};

}  // namespace rtp_llm
