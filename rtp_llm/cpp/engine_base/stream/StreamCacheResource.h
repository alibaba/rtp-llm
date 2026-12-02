#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/engine_base/stream/ResourceContext.h"
#include "rtp_llm/cpp/cache/BatchKVCacheResource.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"

namespace rtp_llm {

class AsyncContext;
class LoadAsyncContext;
class GenerateStream;
struct MallocResult;

class StreamCacheResource {
public:
    StreamCacheResource(GenerateStream*        stream,
                        const ResourceContext& resource_context,
                        bool                   need_release_resource = true,
                        const std::string&     adapter_name          = ""):
        stream_(stream),
        batch_kv_cache_resource_(std::make_shared<BatchKVCacheResource>()),
        resource_context_(resource_context),
        need_release_resource_(need_release_resource) {}

    bool hasPrefillCheckpoints() const {
        return prefill_endpoint_candidates_ && !prefill_endpoint_candidates_->token_ends.empty();
    }
    const auto& prefillResumeCopies() const {
        return resume_copies_;
    }
    std::optional<size_t> preparedPrefillCheckpointEnd() const {
        return prepared_prefill_checkpoint_end_;
    }
    void        preparePrefillCheckpoints(size_t executed_end);
    void        finishPrefillCheckpoints(size_t executed_end);
    const auto& roundPrefillCheckpoints() const {
        return round_checkpoints_;
    }
    ~StreamCacheResource() = default;

    void                 init(int batch_size);
    bool                 hasCacheKeys() const;
    const CacheKeysType& cacheKeys(int32_t batch_id) const;
    absl::Status         initKVBlock();
    absl::Status         waitForAllocatorLoad();
    // Empty while pending; a terminal status preserves retryable materialization failures.
    std::optional<absl::Status> pollAllocatorLoad();
    absl::Status                incrKVBlock(int seq_len_override = -1);
    void                        fakeInitKVBlock(size_t reserved_blocks = 0);
    int                         tryReleaseKVBlock(size_t nums);
    void                        freeBatchBlocks(size_t batch_id, std::vector<int>& blocks);
    void                        releaseResource();
    void                        trackPDLoad(std::shared_ptr<const std::atomic<bool>> status) {
        std::atomic_store(&pd_load_ready_, std::move(status));
    }
    bool                        asyncLoadCache();
    bool                        loadCacheDone();
    // Register one scheduler wakeup per allocator load without owning its lifetime.
    std::shared_ptr<AsyncContext> takeLoadCompletionContext();

    // swap all linear groups rhs and lhs
    void swapLinearBlocks(int32_t batch_id, size_t rhs, size_t lhs);

    // TODO, remove this after remove fallback
    int singleBatchNeedBlocks(int seq_len, int reserve_step) const;
    int estimatePeakNeedBlocks(
        int seq_len, int common_seq_len, int remaining_tokens, int reserve_step, int target_batch_size) const;

    int curBlocksNum() const;
    int mallocFailedTimes() const;
    // Count each decision to retry, even if cancelled before the next allocation.
    void reportMallocRetry() const;
    bool isContextStream() const;

    void publishCompletedDecode(size_t computed_end);
    const BatchKVCacheResource& kvCache() const;
    BatchKVCacheResource&       kvCacheMutable();
    void                        setKVCache(const BatchKVCacheResource& kv_cache_resource);

    // Rebuild KV block ownership for beam/multiple-return sequences.
    // This records copy mappings; caller must execute them via
    // getKVBlockUpdateMapping/KVCacheManager::blockBatchCopy before reuse.
    bool updateKVBlock(const std::vector<int>& block_src_batch, bool copy_last_block);

    // clear block copy mapping
    void clearKVBlockUpdateMapping() {
        block_update_mapping_.clear();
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

    void setNeedReleaseResource(bool need_release_resource) {
        need_release_resource_ = need_release_resource;
    }

    bool isResourceReleased() const {
        return resource_released_;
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
    bool enableDiskCache() const;
    bool enableCacheLookup() const;
    Tier insertTarget() const;
    void reportCacheReuseMetrics();
    const CacheTiming& cacheTiming() const {
        return cache_timing_;
    }

    void holdKVCacheForPDSep();
    void releaseKVCacheForPDSep();

    std::string debugString() const {
        std::stringstream debug_string;
        debug_string << "StreamCacheResource {"
                     << "need_release_resource: " << need_release_resource_ << ", batch_resource: ";

        debug_string << batch_kv_cache_resource_->debugString();

        debug_string << "}";
        return debug_string.str();
    }

private:
    bool pdLoadReady() const {
        auto status = std::atomic_load(&pd_load_ready_);
        return !status || status->load(std::memory_order_acquire);
    }
    std::shared_ptr<const std::atomic<bool>> pd_load_ready_;
    void         clearCacheReuseState();
    void         recordCacheReuseMallocResult(const MallocResult& result);
    void         publishReuseLengths(int total_length, int host_length, int disk_length, int backend_length);
    struct PrefillResumeLoad;
    std::shared_ptr<AsyncContext> allocatorLoadWaitContext() const;
    absl::Status                  finalizeCacheLoads();
    absl::Status finalizeAllocatorLoad();
    void                          applyRestoredPrefillResume();
    bool         deferAllocatorLoadRelease();
    void         publishAllocatorReuse(const LoadAsyncContext& context, bool local_only);

    GenerateStream*                stream_;
    BatchKVCacheResourcePtr        batch_kv_cache_resource_;
    ResourceContext                resource_context_;
    std::shared_ptr<const PrefillDeviceCheckpoint>        resume_source_;
    std::vector<TaggedBlockIdPair>                        resume_copies_;
    std::optional<size_t>                                 prepared_prefill_checkpoint_end_;
    std::vector<std::shared_ptr<PrefillDeviceCheckpoint>> round_checkpoints_;
    std::vector<std::shared_ptr<PrefillDeviceCheckpoint>> completed_checkpoints_;
    std::optional<PrefillEndpointCandidates> prefill_endpoint_candidates_;
    std::vector<TaggedBlockIdPair> block_update_mapping_;

    bool                             need_release_resource_ = true;
    bool                             last_block_aligned_    = false;
    int                              malloc_failed_times_   = 0;
    bool                             fake_inited_           = false;
    bool                             resource_released_     = false;
    bool                             skip_remote_cache_     = false;
    std::shared_ptr<AsyncContext>    allocator_load_context_;
    std::shared_ptr<PrefillResumeLoad> prefill_resume_load_;
    std::weak_ptr<AsyncContext>      notified_load_context_;
    RtpLLMCacheReuseMetricsCollector cache_reuse_metrics_;
    CacheTiming                      cache_timing_;
    int64_t                          malloc_begin_time_us_    = 0;
    int64_t                          load_wait_begin_time_us_ = 0;

    // Physical block pins held for PD separation.
    std::shared_ptr<KVCacheResource> pd_kvcache_ref_;
};

}  // namespace rtp_llm
