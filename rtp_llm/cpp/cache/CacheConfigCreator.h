#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/WarmUpResult.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/ModelConfig.h"

namespace rtp_llm {

struct BlockTreeCrcWorkspacePlan;
struct StageLayerRange;

inline constexpr int64_t kLoopDefaultPrefillChunkTokens = 2048;

struct KVCacheBlockBudget {
    size_t            explicit_pool_reserve_bytes = 0;
    size_t            paged_block_bytes           = 0;
    size_t            swa_block_bytes             = 0;
    uint32_t          max_baseline_block_num      = std::numeric_limits<uint32_t>::max();
    LoopSwaPoolBudget resident_loop_swa{};
};

// Returns the largest global block count whose independent-pool backing fits
// in total_budget_bytes:
//   explicit reserve + N * (paged bytes + ordinary SWA bytes) + resident Loop SWA bytes(N).
// Fully explicit layouts use a baseline of one when their reservation fits.
uint32_t maxKVCacheBlockNumForBudget(size_t total_budget_bytes, const KVCacheBlockBudget& budget);

class CacheConfigCreator {
public:
    static CacheConfig createWarmupConfig(const ModelConfig&       model_config,
                                          const ParallelismConfig& parallelism_config,
                                          int                      gen_num_per_cycle = 0);
    static CacheConfig createWarmupConfig(const ModelConfig&       model_config,
                                          const ParallelismConfig& parallelism_config,
                                          const KVCacheConfig&     kv_cache_config,
                                          int                      gen_num_per_cycle = 0);
    // Builds main and draft layouts. Capacity is computed and finalized separately.
    static CacheConfig createConfig(const ModelConfig&                               model_config,
                                    const ParallelismConfig&                         parallelism_config,
                                    const KVCacheConfig&                             kv_cache_config,
                                    const std::optional<SpeculativeExecutionConfig>& sp_config          = std::nullopt,
                                    const ModelConfig*                               draft_model_config = nullptr,
                                    bool                                             is_mtp             = false,
                                    bool                                             is_eagle           = false);

    static void             configureLinearReplay(CacheConfig&                                     config,
                                                  const ModelConfig&                               model_config,
                                                  const ParallelismConfig&                         parallelism_config,
                                                  const RuntimeConfig&                             runtime_config,
                                                  const std::optional<SpeculativeExecutionConfig>& sp_config,
                                                  bool                                             is_mtp);
    static void             configureLoopSwaPool(CacheConfig&         config,
                                                 const ModelConfig&   model_config,
                                                 const RuntimeConfig& runtime_config,
                                                 const KVCacheConfig& kv_cache_config,
                                                 RoleType             role,
                                                 int                  configured_rpc_concurrency,
                                                 int                  reserve_step,
                                                 bool                 prewarm_system_prompts = true);
    static MlaHostCachePlan planMlaHostCache(const CacheConfig&                               config,
                                             const ModelConfig&                               model_config,
                                             const RuntimeConfig&                             runtime_config,
                                             const KVCacheConfig&                             kv_cache_config,
                                             const ParallelismConfig&                         parallelism_config,
                                             const std::optional<WarmUpResult>&               warm_up_result,
                                             const std::optional<SpeculativeExecutionConfig>& sp_config,
                                             bool               prefill_cuda_graph_requested,
                                             const ModelConfig* draft_model_config = nullptr);

    static uint32_t computeLocalBlockNum(const CacheConfig&                               config,
                                         const ModelConfig&                               model_config,
                                         const RuntimeConfig&                             runtime_config,
                                         const KVCacheConfig&                             kv_cache_config,
                                         const ParallelismConfig&                         parallelism_config,
                                         const std::optional<WarmUpResult>&               warm_up_result = std::nullopt,
                                         const std::optional<SpeculativeExecutionConfig>& sp_config      = std::nullopt,
                                         BlockTreeCrcWorkspacePlan*                       crc_plan       = nullptr,
                                         bool                                             allow_unavailable = false);
    static uint32_t synchronizeBlockNum(uint32_t local_block_num, const ParallelismConfig& parallelism_config);
    static uint32_t synchronizeBlockNum(uint32_t                 local_block_num,
                                        const ParallelismConfig& parallelism_config,
                                        CacheConfig&             config,
                                        const MlaHostCachePlan&  automatic_prefill = {});
    // is_ffn_service defaults to the attention cohort: main retired the
    // FFN-disaggregation role that used the third argument.
    static uint32_t selectConfirmedBlockNum(const int* candidates, size_t count, bool is_ffn_service = false);
    using SizingSignature = std::array<int32_t, 5>;
    // baseline=0 describes sizing rules; a positive baseline also includes
    // resulting capacities. Both signatures have a fixed collective shape.
    static SizingSignature
                sizingSignature(const CacheConfig& config, uint32_t baseline = 0, bool is_ffn_service = false);
    static void validateSizingSignatures(const int32_t* signatures, size_t rank_count);

private:
    static CacheConfig createMainModelCacheConfig(const ModelConfig&       model_config,
                                                  const ParallelismConfig& parallelism_config,
                                                  const KVCacheConfig&     kv_cache_config,
                                                  int                      gen_num_per_cycle);

    static CacheConfig createBasicConfig(const ModelConfig&       model_config,
                                         const ParallelismConfig& parallelism_config,
                                         const KVCacheConfig&     kv_cache_config,
                                         int                      gen_num_per_cycle,
                                         const StageLayerRange&   range);
};

}  // namespace rtp_llm
