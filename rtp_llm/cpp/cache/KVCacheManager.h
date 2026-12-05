#pragma once
#include "rtp_llm/cpp/cache/connector/Meta.h"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/statusor.h"

#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/BufferTypes.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/AsyncContext.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/LinearReplayPool.h"
#include "rtp_llm/models_py/bindings/LinearReplay.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCache.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"
#include "kmonitor/client/MetricsReporter.h"

namespace rtp_llm {

class CPSlotMapper;
class CacheStore;
class BroadcastManager;
struct BlockTreeCacheLayout;
using BlockTreeCacheLayoutConstPtr = std::shared_ptr<const BlockTreeCacheLayout>;
class PrefillCacheHitMetricsReporter;
class KVCacheAllocationWaitState;
class P2PConnector;
class WritebackSourceBudget;
class WritebackStepTracker;
class Meta;
class KVCacheEventReporter;

class KVCacheManager {
public:
    // Safe finite positive normal byte across BF16 (4.4e-5), FP16 (0.527),
    // FP32 (4.4e-5), FP8 E4M3 (1.0), FP8 E5M2 (0.5), UE8M0 (2^-71), and INT8 (56).
    static constexpr uint8_t kNonZeroPoolFillByte = 0x38;
    KVCacheManager(const CacheConfig&                 config,
                   bool                               warmup                       = false,
                   const kmonitor::MetricsReporterPtr metrics_reporter             = nullptr,
                   const KVCacheConfig&               kv_cache_config              = KVCacheConfig{},
                   const ParallelismConfig&           parallelism_config           = ParallelismConfig{},
                   const RuntimeConfig&               runtime_config               = RuntimeConfig{},
                   const SpeculativeExecutionConfig&  sp_config                    = SpeculativeExecutionConfig{},
                   const PDSepConfig&                 pd_sep_config                = PDSepConfig{},
                   const CacheStoreConfig&            cache_store_config           = CacheStoreConfig{},
                   bool                               use_device_malloc_block_pool = false,
                   BlockTreeCacheLayoutConstPtr       block_tree_layout            = nullptr);
    ~KVCacheManager();

    // 初始化和配置相关
    bool init();
    bool prepare();
    bool startServices();
    void updateRuntimeEndpoints(const RuntimeConfig& runtime_config, const std::string& pod_ip);
    bool initialized() const {
        return coordinator_manager_ != nullptr;
    }

    /** The first stage's TP0 allocates request blocks; other ranks receive its block IDs. */
    bool isAllocatorOwner() const {
        return parallelism_config_.pp_rank == 0 && parallelism_config_.tp_rank == 0;
    }

    const CacheConfig& cacheConfig() const;
    const CacheConfig& getMTPModuleCacheConfig(int mtp_module_id) const;

    // 显存管理和缓存分配
    MallocResult malloc(const MallocInfo& malloc_info);
    void         free(const FreeInfo& free_info);
    bool         abortPendingLoad(const std::shared_ptr<AsyncContext>& context);
    bool         detachSharedBlocksForRecompute(const BatchKVCacheResourcePtr& resource, int device_ready_reuse_length);
    // Outputs the resident key-prefix count; ordinary inserts report zero.
    void reclaimLinearHistory(const BatchKVCacheResourcePtr& resource, int committed_tokens, bool reuse_cache);
    void insertIntoCache(const InsertInfo& insert_info, size_t& resident_prefix_length);
    absl::StatusOr<InsertKVCacheResult> insertKVCache(const std::vector<int32_t>& token_ids,
                                                      const std::string&          auth_token);

    // Decode-side P/D admission allocates destination blocks before cache handoff.  When pools are
    // temporarily full, waiters use this generation instead of polling malloc in a tight loop.
    // Capture the generation before an allocation attempt; waitForAllocationChange() then cannot
    // miss a release racing with that attempt.
    uint64_t allocationGeneration() const;
    bool     waitForAllocationChange(uint64_t observed_generation, int64_t timeout_ms, int64_t minimum_wait_ms = 0);
    void     cancelP2PLoad(const std::shared_ptr<AsyncContext>& context);

    int
    singleBatchNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource, int seq_len, int reserve_step) const;

    std::vector<KVCachePoolCapacity> poolCapacities() const {
        return coordinator_manager_->poolCapacities();
    }

    int estimatePeakNeedBlocks(const BatchKVCacheResourcePtr& batch_kv_cache_resource,
                               int                            seq_len,
                               int                            common_seq_len,
                               int                            remaining_tokens,
                               int                            reserve_step,
                               bool                           enable_reuse_cache,
                               int                            target_batch_size,
                               LinearCachePolicy              linear_cache_policy = LinearCachePolicy::KEEP_HISTORY,
                               const std::string&             pool_tag            = {}) const;

    // 块操作相关
    void blockCopy(int src_block_index, int dest_block_index);
    void blockBatchCopy(const std::vector<BlockIdPair>& copy_mapping);
    void blockBatchCopy(const torch::Tensor& copy_mapping);
    void blockBatchCopy(const BlockIdPair* copy_mapping_begin, const BlockIdPair* copy_mapping_end);
    void blockBatchCopyByGroup(const std::vector<TaggedBlockIdPair>& copy_mapping);
    void blockBatchCopyForForward(const torch::Tensor&            copy_mapping,
                                  const std::vector<std::string>& group_tags,
                                  const torch::Tensor&            valid_token_lengths = torch::Tensor());

    bool updateKVBlock(const BatchKVCacheResourcePtr&  batch_kv_cache_resource,
                       const std::vector<int>&         block_src_batch,
                       bool                            copy_last_block,
                       std::vector<TaggedBlockIdPair>& block_update_mapping);

    // 地址转换和缓冲区访问
    BlockAddrInfo          convertIndexToAddr(int block_index, int layer_id) const;
    std::vector<BlockInfo> convertIndexToBuffer(int block_index, int layer_id) const;
    std::vector<BlockInfo>
                  convertIndexToBuffer(int block_index, int layer_id, int partition_count, int partition_id) const;
    BlockAddrInfo convertIndexToAddr(int layer_id, const std::string& group_tag, int block_id) const;
    std::vector<BlockInfo> convertIndexToBuffer(int layer_id, const std::string& group_tag, int block_id) const;
    std::vector<BlockInfo> convertIndexToBuffer(
        int layer_id, const std::string& group_tag, int block_id, int partition_count, int partition_id) const;

    GroupedCacheLayerLayout allLayerCacheBase() const;
    // SCR: every owning GPU KV allocation, including speculative caches, must be
    // registered with the checkpoint so a restore rebinds the captured device memory.
    std::vector<torch::Tensor> gpuCacheTensors() const {
        std::vector<torch::Tensor> tensors;
        if (!coordinator_manager_) {
            return tensors;
        }
        const auto layout = coordinator_manager_->allLayerCacheBase();
        for (const auto& group_config : layout.topology().groups()) {
            for (const auto& buffer : layout.group(group_config.tag).layers()) {
                // Pinned-host groups (CacheMemoryPlacement::HOST_PINNED) are not
                // device state; registering them would make the checkpoint
                // consumer reject the whole KV hint.
                for (const auto* tensor : {&buffer.kv_addr, &buffer.kv_scale_addr}) {
                    if (tensor->defined() && tensor->is_cuda()) {
                        tensors.push_back(*tensor);
                    }
                }
            }
        }
        return tensors;
    }

    // for main model; grouped layout preserves layers that own multiple cache groups
    GroupedCacheLayerLayout getMainModelGroupedCacheLayerLayout() const;
    // for mtp module
    GroupedCacheLayerLayout getMTPModuleGroupedCacheLayerLayout(int mtp_module_id) const;

    const std::map<std::string, std::vector<std::optional<torch_ext::LinearReplayLayerCache>>>&
    linearReplayByTag() const {
        return linear_replay_by_tag_;
    }
    std::shared_ptr<LinearReplayLease> acquireLinearReplaySlot();
    // A nonnegative token position retains exactly its canonical state block
    // per group; -1 retains the complete active tail.
    std::shared_ptr<LinearReplayBlockHold> holdLinearReplayBlocks(const BatchKVCacheResourcePtr& resource,
                                                                  int state_token_position = -1);
    bool                                   makeLinearReplayTailsPrivate(const BatchKVCacheResourcePtr& resource,
                                                                        int                            min_processed_length = -1,
                                                                        const std::vector<std::shared_ptr<LinearReplayBlockHold>>& request_holds = {});
    void markLinearReplayStarted(const BatchKVCacheResourcePtr& resource, int processed_length);

    // 资源统计和信息查询
    size_t      freeBlocksNum() const;
    size_t      availableBlocksNum() const;
    size_t      reserveBlocksNum() const;
    size_t      availableTokensNum() const;
    size_t      totalBlocksNum() const;
    size_t      maxAvailableTokensNum() const;
    int         maxWarmupInputTokens(int max_input_tokens, int reserve_step) const {
        return coordinator_manager_->maxWarmupInputTokens(max_input_tokens, reserve_step);
    }
    KVCacheInfo getKVCacheInfo(int64_t latest_version, bool need_cache_keys) const;

    // 系统资源管理
    void regUserMr(size_t model_id, std::shared_ptr<CacheStore> cache_store = nullptr);
    void stopP2PConnector();
    void stopMetricsReporter();

    // CacheStore ownership, read during model forward
    void                        setCacheStore(std::shared_ptr<CacheStore> cache_store);
    std::shared_ptr<CacheStore> getCacheStore() const;

    // 异步连接器操作
    // async load cache from connector to gpu, for all rank
    std::shared_ptr<AsyncContext> asyncLoadCache(const KVCacheResource&       kv_cache_resource,
                                                 const std::shared_ptr<Meta>& meta,
                                                 size_t                       tree_covered_block_num);

    // for every single rank
    // Returns whether a trustworthy mem_response was formed, not whether the transfer
    // succeeded; the transfer outcome is reported through mem_response.code.
    bool executeFunction(const FunctionRequestPB& request, FunctionResponsePB& response);

    // Handle a decode-side StartLoad RPC directly through P2PConnector.
    void handleRead(const P2PConnectorStartLoadRequestPB& request,
                    P2PConnectorStartLoadResponsePB&      response,
                    std::function<bool()>                 is_cancelled = nullptr);

    bool               hasActiveConnectors() const;
    bool               hasP2PConnector() const;
    const std::string& p2pPipelineLayout() const {
        return p2p_pipeline_layout_;
    }
    int64_t prefillRequestDeadline(const std::string& unique_key, int64_t timeout_ms, ErrorInfo* error);
    void    cancelPrefillRequest(const std::string& unique_key, int64_t request_deadline_ms);
    void    expirePrefillRequest(const std::string& unique_key, int64_t request_deadline_ms);
    void    publishPrefillPayload(const std::string&                    unique_key,
                                  int64_t                               deadline_ms,
                                  PrefillResultStore::SideChannelData&& data);
    void
    failP2PPublication(int64_t request_id, const std::string& unique_key, int64_t deadline_ms, const ErrorInfo& error);
    void              finishP2PPublication(const torch::Tensor& final_prefill,
                                           const torch::Tensor& pd_separation,
                                           const torch::Tensor& request_ids,
                                           const torch::Tensor& deadlines,
                                           int64_t              clock_offset_ms);
    bool              writeP2PLayer(size_t                               model_id,
                                    int                                  local_layer_id,
                                    const std::string&                   tag,
                                    const std::vector<int64_t>&          cache_keys,
                                    const std::vector<int32_t>&          block_ids,
                                    int64_t                              request_id,
                                    const std::shared_ptr<torch::Event>& event,
                                    int64_t                              deadline_ms,
                                    int64_t                              deadline_clock_offset_ms,
                                    int                                  chunk_id = 0);
    BlockTreeCachePtr blockTreeCache() const {
        return block_tree_cache_;
    }

    // Increment KV cache reference count for PD separation (connector refcount)
    std::shared_ptr<KVCacheResource>
    incrKVCacheRef(const KVCacheResource& resource, const CacheKeysType& cache_keys, bool is_connector = true);

    // CP page-level RR sharding context. Returns nullptr when sharding is not active
    // (single-rank or kv_cache_sharded=false).  Used by connector / cache_store to
    // remap cacheKeys -> last-rank-key namespace.
    std::shared_ptr<CPSlotMapper> cpSlotMapper() const {
        return cp_slot_mapper_;
    }

    bool writebackEnabled() const;
    // Call once per non-skipped Decode model step, from the executor on each TP/PP rank.
    uint64_t beginWritebackStep();
    void     publishWritebackStep(uint64_t step, const std::shared_ptr<torch::Event>& event = {});

    std::shared_ptr<AsyncContext> asyncWriteBack(const BatchKVCacheResourcePtr& resource,
                                                 const CompleteTokenIdsPtr&     tokens,
                                                 int                            input_length,
                                                 int                            kv_ready_token_count,
                                                 const Meta&                    meta) noexcept;

    void handleWrite(const P2PConnectorStartWriteBackRequestPB& request,
                     P2PConnectorStartWriteBackResponsePB&      response,
                     std::function<bool()>                      is_cancelled = nullptr);

    void cancelP2PWrite(const P2PConnectorCancelWriteBackRequestPB& request,
                        P2PConnectorStartWriteBackResponsePB&       response);

    bool hasP2PWriteback() const;
    void stopWriteback(int64_t steady_deadline_ms = 0);

private:
    void                              initLinearReplayPool();
    std::function<void()>             allocationChangeCallback() const;
    void                              reportMetricsLoop();
    void                              reportPrefillCacheHitMetrics(const MallocInfo& malloc_info, bool is_first_malloc);
    bool                              initP2PConnector();
    std::shared_ptr<BroadcastManager> createMultiRankBlockTransferManager() const;
    // 成员变量
    CacheConfig                                                                          config_;
    CoordinatorCacheManagerPtr                                                           coordinator_manager_;
    std::map<std::string, std::vector<std::optional<torch_ext::LinearReplayLayerCache>>> linear_replay_by_tag_;
    std::shared_ptr<LinearReplaySlotPool>                                                linear_replay_slots_;
    std::shared_ptr<LinearReplayRetirementQueue>                                         linear_replay_retirement_;

    const kmonitor::MetricsReporterPtr    metrics_reporter_;
    KVCacheConfig                         kv_cache_config_;
    const ParallelismConfig               parallelism_config_;
    RuntimeConfig                         runtime_config_;
    const SpeculativeExecutionConfig      sp_config_;
    const PDSepConfig                     pd_sep_config_;
    const CacheStoreConfig                cache_store_config_;
    uint64_t                              writeback_step_ = 0;
    std::shared_ptr<WritebackStepTracker> writeback_step_tracker_;
    const bool                            use_device_malloc_block_pool_;
    const bool                            warmup_;
    const BlockTreeCacheLayoutConstPtr    block_tree_layout_;
    KVCacheEventPublisherPtr              cache_event_publisher_;
    void initCacheEventPublisher(std::shared_ptr<KVCacheEventReporter> reporter = nullptr);
    void stopCacheEventPublisher();

    std::shared_ptr<CPSlotMapper>                   cp_slot_mapper_;
    std::unique_ptr<PrefillCacheHitMetricsReporter> prefill_cache_hit_metrics_reporter_;

    std::atomic<bool> stop_{false};
    std::thread       metrics_reporter_thread_;

    BlockTreeCachePtr                           block_tree_cache_;
    std::shared_ptr<KVCacheAllocationWaitState> allocation_wait_state_;

    mutable std::mutex                     cache_status_snapshot_mutex_;
    std::shared_ptr<const KVCacheInfo>     cache_status_snapshot_;
    std::shared_ptr<P2PConnector>          p2p_connector_;
    std::shared_ptr<WritebackSourceBudget> writeback_source_budget_;
    std::string                            p2p_pipeline_layout_;

    mutable std::mutex          cache_store_mutex_;
    std::shared_ptr<CacheStore> cache_store_;
};

}  // namespace rtp_llm
