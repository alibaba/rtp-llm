#pragma once
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <sstream>
#include <map>
#include <vector>
#include "rtp_llm/cpp/config/MMTransportMode.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/config/RdmaConfig.h"
#include "rtp_llm/models_py/bindings/core/Types.h"

namespace rtp_llm {

struct RpcKeepaliveConfig {
    int time_ms = 10000;
    int timeout_ms = 5000;
};

void configureRpcKeepalive(RpcKeepaliveConfig config);
RpcKeepaliveConfig rpcKeepaliveConfig();

enum class HiddenStateCaptureDtype : int32_t {
    BF16     = 0,
    FP8_E4M3 = 1,
};

/** NCCL communication config (ip + ports). Aligns with Python NcclCommConfig. */
struct NcclCommConfig {
    std::string master_ip   = "";
    int64_t     tp_port     = 0;
    int64_t     dp_tp_port  = 0;
    int64_t     ffn_tp_port = 0;
    std::string to_string() const;
};

enum class CPRotateMethod {
    DISABLED                = 0,
    ALL_GATHER              = 1,
    ALL_GATHER_WITH_OVERLAP = 2,
    ALLTOALL                = 3,
    PREFILL_CP              = 4,
    UNKNOWN                 = 5,
};
enum class CPAllGatherImpl {
    LEGACY = 0,
    FUSED  = 1,
};
struct PrefillCPConfig {
    CPAllGatherImpl all_gather_impl  = CPAllGatherImpl::LEGACY;
    CPRotateMethod method           = CPRotateMethod::DISABLED;
    size_t         comm_buffer_size = 512 * 1024 * 1024;  // 512MB
    // When true + tp_size > 1, KV cache uses page-level round-robin sharding
    // across the CP (== TP) group. Each rank physically holds only owned blocks
    // (block_idx % cp_size == cp_rank); see rtp_llm/cpp/cache/CPSlotMapper.h.
    bool kv_cache_sharded = false;
    // Explicit prefill CP size for decode-side fixed/SWA ring sizing; 0 = unset.
    int64_t prefill_cp_size = 0;
    // Hybrid attention retains TP-sharded linear weights/state while CP owns
    // token rows. Individual attention implementations bind their head layout.
    bool preserve_tp_layout = false;
    bool    is_enabled() const {
        return method != CPRotateMethod::DISABLED && method != CPRotateMethod::UNKNOWN
               && method != CPRotateMethod::PREFILL_CP;
    }
    bool is_prefill_enabled() const {
        return method == CPRotateMethod::PREFILL_CP;
    }
    std::string to_string() const;
};
struct ParallelismConfig {
    int64_t tp_size          = 1;
    int64_t ep_size          = 1;
    int64_t dp_size          = 1;
    int64_t pp_size          = 1;
    int64_t world_size       = 1;
    int64_t world_rank       = 0;
    int64_t local_world_size = 1;
    int64_t local_rank       = 0;
    int64_t tp_rank          = 0;
    int64_t ep_rank          = 0;
    int64_t dp_rank          = 0;
    int64_t pp_rank          = 0;
    int64_t ffn_tp_size      = 1;
    int64_t ffn_tp_rank      = 0;
    bool    use_ub_comm      = false;

    // Mirror of py_env_configs.role_config.role_type, plumbed in
    // engine_config.setup_engine_config so model construction (e.g.
    // DeepSeekV4Model's mega-MoE token bound cap) does not have to read
    // os.environ["ROLE_TYPE"] anymore.
    RoleType role_type = RoleType::PDFUSION;

    /** Main-model layer counts per stage; ignored by drafts and single-stage models. */
    std::vector<int64_t> pp_stage_layer_counts;

    // Context Parallel configuration
    PrefillCPConfig prefill_cp_config;

    int64_t get_attn_tp_size() const {
        return prefill_cp_config.is_enabled() && !prefill_cp_config.preserve_tp_layout ? 1 : tp_size;
    }
    int64_t get_attn_tp_rank() const {
        return prefill_cp_config.is_enabled() && !prefill_cp_config.preserve_tp_layout ? 0 : tp_rank;
    }
    int64_t get_ffn_tp_size() const {
        return prefill_cp_config.is_enabled() && !prefill_cp_config.preserve_tp_layout ? 1 : ffn_tp_size;
    }
    int64_t get_ffn_tp_rank() const {
        return prefill_cp_config.is_enabled() && !prefill_cp_config.preserve_tp_layout ? 0 : ffn_tp_rank;
    }
    std::string to_string() const;
};

struct ConcurrencyConfig {
    bool        concurrency_with_block = false;
    int         concurrency_limit      = 32;
    std::string to_string() const;
};

enum class FMHAType {
    FLASH_INFER,
    NONE,
    OPEN_SOURCE,
    PAGED_OPEN_SOURCE,
    PAGED_FLASHINFER_TRT_FMHA_V2,
    FLASHINFER_TRT_FMHA_V2,
    XQA,
    AITER_PREFILL,
    AITER_ASM_PREFILL,
    AITER_PAGED_PREFILL,
    AITER_DECODE,
    AITER_ASM_DECODE,
    AITER_TRITON_DECODE,
    PY_FLASHINFER_PREFILL_PAGED,
    PY_FLASHINFER_PREFILL_RAGGED,
    PY_FLASHINFER_DECODE,
    FLASHINFER_MLA_PREFILL,
    FLASHINFER_MLA_DECODE,
    SPARSE_FLASHMLA,
    CP_FLASH_INFER,
    CP_SPARSE_FLASHMLA,
    HEADWISE,
};

struct FMHAConfig {
    bool deterministic_gemm                  = false;
    bool indexer_native_mtp = true;
    bool enable_flashinfer_trtllm_gen        = true;
    bool enable_flashinfer_trt_fmha_v2       = true;
    bool enable_paged_flashinfer_trt_fmha_v2 = true;
    bool enable_open_source_fmha             = true;
    bool disable_flashinfer_native           = false;
    bool disable_flashinfer_hybrid_prefill   = true;
    bool enable_xqa                          = true;
    bool use_aiter_pa                        = true;
    bool use_asm_pa                          = true;
    // Default off: Triton PA on ROCm regressed vs ASM PA after the rocm_impl
    // refactor. Set to true to select Triton for decode and no-prefix prefill;
    // the latter is the ROCm generation-prefill graph-capable backend.
    bool        use_triton_pa  = false;
    int64_t     absorb_opt_len = 1024;
    std::string to_string() const;
};

constexpr double kDefaultDeviceLowWatermarkRatio        = 0.82;
constexpr double kDefaultDeviceHighWatermarkRatio       = 0.90;
constexpr double kDefaultMemoryLowWatermarkRatio        = 0.90;
constexpr double kDefaultMemoryHighWatermarkRatio       = 0.94;
constexpr double kDefaultDiskLowWatermarkRatio          = 0.92;
constexpr double kDefaultDiskHighWatermarkRatio         = 0.97;

struct KVCacheConfig {
    bool                                    reuse_cache           = false;
    std::string                             multi_task_prompt     = "";
    std::string                             multi_task_prompt_str = "";
    std::map<std::string, std::vector<int>> multi_task_prompt_tokens;
    int64_t                                 reserve_block_ratio       = 5;
    int64_t                                 memory_cache_size_mb      = 0;
    int64_t                                 device_host_timeout_ms    = 10000;
    std::string                             disk_cache_paths          = "";
    int64_t                                 disk_cache_size_mb        = 0;
    bool                                    disk_cache_buffered_io    = true;
    int64_t                                 disk_to_device_timeout_ms = 3000;
    int64_t                                 host_to_disk_timeout_ms   = 3000;

    std::string block_tree_last_tier_evict_strategy               = "on_demand";
    int64_t     device_cache_evict_max_pending_bytes              = 0;
    int64_t     memory_cache_max_descriptors_per_transfer_batch   = 32;
    int64_t     host_cache_evict_max_pending_bytes                = 100 * 1024 * 1024;
    int64_t     disk_cache_staging_block_count                    = 128;
    std::optional<int64_t> disk_cache_full_staging_block_count;
    std::optional<int64_t> disk_cache_swa_staging_block_count;
    std::optional<int64_t> disk_cache_linear_staging_block_count;
    int         block_tree_task_pool_size                         = 4;
    int64_t     block_tree_transfer_worker_count                  = 2;
    int64_t block_tree_business_queue_max_size = 10000;
    int64_t block_tree_transfer_queue_max_size = 10000;
    int64_t block_tree_frozen_force_release_timeout_ms   = 300000;
    double  block_tree_device_evict_low_watermark_ratio  = kDefaultDeviceLowWatermarkRatio;
    double  block_tree_device_evict_high_watermark_ratio = kDefaultDeviceHighWatermarkRatio;
    double  block_tree_memory_evict_low_watermark_ratio  = kDefaultMemoryLowWatermarkRatio;
    double  block_tree_memory_evict_high_watermark_ratio = kDefaultMemoryHighWatermarkRatio;
    double  block_tree_disk_evict_low_watermark_ratio    = kDefaultDiskLowWatermarkRatio;
    double  block_tree_disk_evict_high_watermark_ratio   = kDefaultDiskHighWatermarkRatio;
    int      reuse_cache_tail_blocks                           = std::numeric_limits<int>::max();
    uint32_t linear_pool_blocks                                = 0;
    uint32_t swa_pool_blocks                                   = 0;
    // Opt-in request policy; only models declaring history-state reclaim support may enable it.
    bool enable_linear_cache_reclaim = false;
    // Optional JSON map from cache-group tags to positive pool block-count weights.
    // Empty preserves the existing pool sizing policy.
    std::string kv_cache_pool_block_weights = "";
    // Fields merged from PyKvCacheConfig
    int fp8_kv_cache = 0;
    // "auto" preserves a model-declared recurrent-state dtype. Models
    // without such a declaration keep LinearAttentionConfig's BF16 default;
    // the legacy remote connector falls back to BF16 because it requires one
    // contiguous shared cache pool.
    std::string ssm_state_dtype           = "auto";
    int64_t     kv_cache_mem_mb           = -1;
    int         seq_size_per_block        = 0;
    int         kernel_seq_size_per_block = 0;
    int         test_block_num            = 0;
    bool        enable_device_cache       = true;
    bool        enable_memory_cache       = false;
    bool        enable_disk_cache         = false;
    bool        enable_remote_cache       = false;
    bool        enable_crc                = true;
    std::string device_eviction_policy    = "lru";
    std::string memory_eviction_policy    = "lru";
    std::string disk_eviction_policy      = "lru";

    // DSV4 fixed-allocation pool block count. 0 means the fixed regions
    // (INDEXER_STATE / CSA_STATE / HCA_STATE / SWA_KV) use the normal
    // automatically derived block count.
    uint32_t dsv4_fixed_pool_blocks = 0;

    // Optional V4.1 decoder-only SWA override, including reserved block zero.
    uint32_t dsv41_decoder_swa_pool_blocks = 0;

    // Usable HOST SWA blocks per FULL block; does not change checkpoint spacing.
    double memory_cache_swa_block_ratio = 1.0;

    // Optional DSV4 HCA_STATE pool block count override. 0 means HCA_STATE
    // follows dsv4_fixed_pool_blocks or the normal automatically derived count.
    uint32_t dsv4_hca_state_pool_blocks = 0;

    // DSV4 fixed-pool residency switch. false = GPU BlockPool; true = pinned
    // CPU BlockPool for INDEXER_STATE / CSA_STATE / HCA_STATE / SWA_KV.

    // GPU memory the model's initialize() adds (net of what it frees). The KV cache is sized from
    // free memory before initialize(), so a cold start pays this out of the runtime reserve. Only a
    // resident weights restart sets these: it attaches the cold initialize()'s output before the
    // sizing, and getKVCacheMemorySize adds it back so the restart sizes like its cold start.
    // Runtime values, not flags, and not pickled. If the KV cache is ever sized after initialize(),
    // the growth is already reflected in free memory: these must stay 0, and can then be removed.
    int64_t target_initialize_gpu_growth_bytes = 0;
    int64_t draft_initialize_gpu_growth_bytes  = 0;

    // HBM cache event publishing. Only tp_rank=0 with pp_size=1 creates an active publisher for each DP replica.
    std::string kv_cache_event_publisher_type       = "none";  // none | kvcm
    std::string kv_cache_event_manager_endpoint     = "";      // KVCM Meta HTTP endpoint
    std::string kv_cache_event_instance_group       = "";
    std::string kv_cache_event_instance_id          = "";
    std::string kv_cache_event_host_ip_port         = "";
    int         kv_cache_event_snapshot_interval_ms = 300000;
    // BlockTreeCache FULL prefix invariant scanner; defaults to 30 seconds.
    // An interval of 0 disables the scanner thread.
    // Batch size and detail cap are scanner-internal constants, not user-tunable.
    int64_t block_tree_full_prefix_scan_interval_ms = 30000;

    // KVCM storage backend configuration fields
    bool        kvcm_enable_vipserver                = false;
    std::string kvcm_vipserver_domain                = "";
    std::string kvcm_server_address                  = "";
    std::string kvcm_instance_group                  = "default";
    int         kvcm_task_timeout_ms                 = 5000;
    uint32_t    kvcm_meta_channel_retry_time         = 3;
    uint32_t    kvcm_meta_channel_connection_timeout = 6000;
    uint32_t    kvcm_meta_channel_call_timeout       = 1500;
    uint32_t    kvcm_storage_thread_num              = 4;
    uint32_t    kvcm_storage_queue_size              = 2000;
    int         kvcm_put_timeout_ms                  = 12000;
    int         kvcm_get_timeout_ms                  = 12000;
    std::string kvcm_model_sdk_config                = R"([{"type":"local","sdk_log_level":"DEBUG"}])";
    std::string kvcm_model_user_data                 = "";
    std::string kvcm_model_extra_info                = "";
    std::string kvcm_instance_id_salt                = "";
    size_t      kvcm_asyncwrapper_thread_num         = 16;
    size_t      kvcm_asyncwrapper_queue_size         = 10000;
    // Retained for parsing compatibility; BTC remote broadcasts inherit the task deadline.
    int         kvcm_get_broadcast_timeout = 15000;
    int         kvcm_put_broadcast_timeout = 15000;
    std::string kvcm_client_config         = "";
    void        insertMultiTaskPromptTokens(std::string task_id, std::vector<int64_t> tokens_id);
    std::string to_string() const;
};

struct ProfilingDebugLoggingConfig {
    std::string ft_alog_conf_path        = "";
    bool        gen_timeline_sync        = false;
    int         timeline_start_step      = 0;
    int         timeline_num_steps       = 3;
    std::string timeline_trace_name      = "profiler";
    std::string torch_cuda_profiler_dir  = "";
    int         log_file_backup_count    = 16;
    bool        debug_load_server        = false;
    int         hack_layer_num           = 0;
    bool        debug_start_fake_process = false;
    bool        enable_detail_log        = false;
    bool        check_nan                = false;
    bool        enable_model_inputs_log  = false;
    // Batch recording (ExecutionRecorder) switch and tuning knobs. Enabled
    // only by the switch; queue size falls back to the default below when
    // non-positive. Disk footprint is bounded by alog rotation (256MB x 160
    // per process), not by a recorder-side budget. Manifest lands under
    // LOG_PATH/batch_record.
    // Decode-step sampling ratio applied only to batches containing decode
    // streams (recording itself follows enable_batch_record): each decode
    // step adds the ratio to a per-executor credit; crossing 1.0 records
    // that step and spends the credit (deterministic, exact long-run
    // fraction). 1.0 keeps every decode step, 0.0 records none.
    // Out-of-range values are clamped at the consumer; prefill-only batches
    // are never sampled. Mixed prefill/decode batches are sampled as a whole:
    // skipping a batch also skips its prefill rows. At 0.0, only prefill-only
    // batches are recorded.
    bool    enable_batch_record       = true;
    int64_t record_queue_size         = 4096;
    double  record_decode_sample_rate = 0.1;

    std::string to_string() const;
};

struct HWKernelConfig {
    static constexpr int kGenerationPrefillCudaGraphMaxCaptureTokens = 1 << 20;
    // Every bucket retains a whole-model device graph and its graph-owned
    // allocations. Keep malformed list/range/file input from turning startup
    // into an unbounded capture loop; production presets use only seven.
    static constexpr int kGenerationPrefillCudaGraphMaxCaptureBuckets = 64;
    // The generation-prefill attention backend receives one additional
    // positive-length padding-sentinel row. CUDA's graph-safe paged-attention
    // plan is a single-CTA kernel with at most 1024 rows, so real requests must
    // stay at or below 1023.
    static constexpr int kGenerationPrefillCudaGraphMaxRequests = 1023;

    bool                       use_swizzleA                  = false;
    bool                       enable_cuda_graph             = false;
    bool                       enable_dynamic_decode_backend = false;
    std::optional<std::string> dyn_decode_gate_thresholds;
    bool                       enable_cuda_graph_debug_mode = false;
    // Generation-prefill graph is enabled only when the CUDA graph master
    // switch is on and this capture bucket list is explicitly configured.
    int              generation_prefill_cuda_graph_max_requests = 1;
    std::vector<int> generation_prefill_capture_token_buckets;
    // Prefill CUDA Graph capture configuration
    // Can be set via: prefill_capture_file_path, prefill_capture_seq_lens, or prefill_capture_max_seq_len + step
    std::vector<int> prefill_capture_seq_lens;
    // Decode CUDA Graph capture configuration
    // Comma-separated list of batch sizes, e.g., "1,2,4,8,16,32"
    std::vector<int> decode_capture_batch_sizes;
    bool             enable_decode_cascade_attention = false;
    bool             disable_dpc_random              = false;
    bool             rocm_disable_custom_ag          = true;
    bool             enable_fuse_kernels             = true;
    bool             glm5_cp_opt                     = false;
    bool             enable_glm5_cmp                 = false;
    bool             indexer_fused_topk              = false;
    bool glm5_eh_fusion = true;
    bool glm5_cmp_moe_dual_stream = true;
    bool fused_router_pad = true;
    bool             glm5_cp_defer_padded_scatter    = false;
    std::string      to_string() const;
};

struct MoeConfig {
    bool        use_deepep_moe             = false;
    bool        use_deepep_internode       = false;
    bool        use_deepep_low_latency     = true;
    bool        use_deepep_p2p_low_latency = false;
    bool        use_mori_ep                = false;
    bool        fake_balance_expert        = false;
    bool        hack_moe_expert            = false;
    int         deep_ep_num_sm             = 0;
    int         masked_max_token_num       = 256;
    bool        use_all_gather             = false;
    int         ll_num_max_token           = 0;
    std::string moe_strategy               = "auto";
    std::string fp4_moe_op                 = "auto";
    std::string to_string() const;
};

enum SpeculativeType {
    SP_TYPE_NONE          = 0,  // Not enabled (empty string or "none")
    SP_TYPE_VANILLA       = 1,  // Classic speculative sampling
    SP_TYPE_MTP           = 2,  // Multi-token prediction (DeepSeek-V3)
    SP_TYPE_EAGLE3        = 3,  // EAGLE-3
    SP_TYPE_EAGLE         = 4,  // EAGLE
    SP_TYPE_DETERMINISTIC = 5,  // Deterministic (Prompt-Lookup)
    SP_TYPE_DSPARK        = 6,  // DSpARK block-diffusion draft
    SP_TYPE_DFLASH        = 7   // DFlash parallel block draft
};

inline bool isBlockDraftType(SpeculativeType type) {
    return type == SP_TYPE_DSPARK || type == SP_TYPE_DFLASH;
}

struct SpeculativeExecutionConfig {
    std::string     model_type         = "";
    SpeculativeType type               = SP_TYPE_NONE;
    std::string     tree_decode_config = "";
    int64_t         gen_num_per_cycle  = 1;
    std::string     quantization       = "";
    std::string     checkpoint_path    = "";
    // DSpARK noise/mask token used to build each fixed-width draft block.
    // Filled from the draft checkpoint by ModelFactory.
    int64_t sp_dspark_mask_token_id = -1;
    // True: gamma query rows, including the anchor prediction. False:
    // one conditioning anchor followed by gamma prediction rows.
    bool sp_dspark_sample_from_anchor = true;
    // DeepSeek V4.1 only. observe preserves fixed-width sampling; bounded
    // verifies a confidence-selected prefix using a budget fixed before draw.
    std::string sp_dspark_confidence_mode        = "off";
    double      sp_dspark_confidence_temperature = 1.0;
    // Average draft positions per request (not including the anchor), or -1
    // for the full gamma budget. Also the cold-start budget in adaptive mode.
    int64_t sp_dspark_verify_budget = -1;
    // dense preserves the legacy physical width; packed computes only each
    // selected prefix and its anchor in DeepSeek V4.1 decode.
    std::string sp_dspark_verify_mode = "dense";
    // fixed uses the configured budget; adaptive chooses it from historical
    // confidence and measured GPU round times before sampling the next round.
    std::string sp_dspark_verify_budget_mode = "fixed";
    std::string to_string() const;
    size_t      speculativeReserveStep() const;

    // Helper functions for enum conversion
    static SpeculativeType from_string(const std::string& str);
    static std::string     to_string(SpeculativeType type);
};

struct MMControlConfig {
    // Best-effort release RPC deadline.
    int64_t release_timeout_ms = 1000;
};

struct MMTransportConfig {
    std::string     mode = kMMTransportModeGrpc;
    MMControlConfig control;
    RdmaConfig      rdma;
    // LLM-to-ViT RPC budget when no request input sets mm_timeout_ms.
    int64_t default_rpc_timeout_ms = 125 * 1000;
    // Let the ViT worker return its structured timeout before the client deadline.
    int64_t rpc_timeout_margin_ms = 5 * 1000;
};

struct VitConfig {
    VitSeparation     vit_separation = VitSeparation::VIT_SEPARATION_LOCAL;
    MMTransportConfig output_transport;

    std::string to_string() const;
};

struct CacheStoreConfig {
    bool    p2p_writeback_enable                = false;
    bool    p2p_writeback_require_device_prefix = true;
    double  p2p_writeback_max_kv_ratio          = 0.3;

    bool    cache_store_rdma_mode               = false;
    int     thread_count                        = 32;
    int     rdma_connect_timeout_ms             = 250;
    int     rdma_qp_count_per_connection        = 2;
    int     rdma_io_thread_count                = 4;
    int     rdma_worker_thread_count            = 2;
    int     messager_io_thread_count            = 2;
    int     messager_worker_thread_count        = 32;
    int     rdma_max_block_pairs_per_connection = 0;  // 每条 RDMA 连接可处理的最大 block_pair 数量，0 表示不限制
    int64_t p2p_transfer_not_done_resource_hold_ms =
        10 * 1000;  // D 后等待 RDMA 物理完成的时间；到期后 close 相关 connection
    int64_t p2p_lease_query_timeout_ms = 500;  // 单轮 lease 查询的超时上限，内部最多等待 500ms

    int64_t p2p_cancel_broadcast_timeout_ms              = 1000;
    // TTL for cancelled_keys_ tombstones; should cover the longest expected
    // decode StartLoad arrival skew so we can tell "request expired" vs
    // "request never seen". Keep ≥ business deadline upper bound.
    int64_t p2p_cancelled_keys_ttl_ms           = 3600 * 1000;
    int     cache_store_tcp_anet_rpc_thread_num     = 3;
    int     cache_store_tcp_anet_rpc_queue_num      = 100;
    int     cache_store_tcp_worker_queue_size        = 5000;
    int     rdma_transfer_worker_thread_count        = 16;
    int     rdma_transfer_worker_queue_size           = 100;
    bool    p2p_rdma_enable_h2d_copy                  = false;
    int64_t p2p_rdma_staging_total_bytes              = 0;
    int     p2p_prefill_sender_thread_count          = 4;
    int     p2p_prefill_sender_queue_size            = 10000;

    std::string to_string() const;
};

struct BatchDecodeSchedulerConfig {
    int64_t batch_decode_scheduler_batch_size = 1;
    // 0: use decode warmup, others: use prefill warmup
    int64_t     batch_decode_scheduler_warmup_type = 0;
    std::string to_string() const;
};

enum class PDFusionSchedulerMode {
    DEFAULT = 0,
    RATIO   = 1,
    UNKNOWN = 2,
};

PDFusionSchedulerMode parsePDFusionSchedulerMode(const std::string& mode);

struct FIFOSchedulerConfig {
    int64_t max_context_batch_size = 1;
    int64_t max_batch_tokens_size  = 0;
    // PDFUSION scheduler mode. Supported values:
    //   ""      -> default FIFO/decode-first scheduler
    //   "ratio" -> PDFusionRatioScheduler with decode_prefill_ratio
    std::string pdfusion_scheduler_mode = "";
    // PDFusionRatioScheduler cadence knob, as a decode:prefill round ratio string.
    //   "0"   -> always try PREFILL first when a waiting stream exists.
    //   "N"   -> 1 prefill : N decode (decode-heavy); "1" = strict alternation.
    //   "1/X" -> X prefill : 1 decode (prefill-heavy).
    //   invalid input falls back to "1".
    std::string decode_prefill_ratio = "1";
    // Opt-in CPU scheduling observations; no control collective or policy change.
    bool        pdfusion_schedule_trace = false;
    std::string pdfusion_trace_run_id   = "unset";
    // Internal per-launch control identity, assigned once before backend ranks spawn.
    // Independent of the optional trace label; never exposed as a CLI/env setting.
    std::string pdfusion_coord_group_id        = "";
    std::string pdfusion_coord_mode            = "off";
    int64_t     pdfusion_coord_timeout_ms      = 30000;
    bool        cp_force_single_prefill        = true;
    // Unconditional single-stream prefill rounds: at most one stream per
    // prefill forward regardless of the context-parallel setup. Used by the
    // deterministic batched serving mode to pin the prefill batch-total M to
    // each request's own length.
    bool        force_single_prefill           = false;
    int64_t     max_inited_kv_cache_streams    = 0;
    int64_t     max_batch_tokens_without_cache = 0;
    int64_t     max_batch_kv_len               = 0;
    // Global real-context token budget per chunked-prefill forward; <=0 disables, >0 enables.
    // Config injection requires at least one seq_size_per_block and floor-aligns larger values.
    int64_t     prefill_chunk_size = 0;
    std::string to_string() const;
};

struct GrammarConfig {
    bool constrained_json_disable_any_whitespace = false;
    // Service-level xgrammar matcher policy. Requests cannot override it.
    bool terminate_without_stop_token = false;
    // Threads used by one grammar compile. <=0 is resolved by Python from this rank's CPU share.
    int num_workers = 0;
    // Positive wall-clock budget a caller waits for a compile. Non-positive values are rejected.
    int compile_timeout_ms = 2000;
    // Positive number of grammar compiles that may run concurrently in this engine process.
    int compile_concurrency = 1;
    // Positive number of distinct compiles that may wait behind running work.
    int         compile_queue_size = 2;
    std::string tokenizer_info_json;
    // Total byte cap split between xgrammar's cache and the engine verdict LRU; <=0 = unlimited.
    int64_t compiler_cache_bytes = 2L * 1024L * 1024L * 1024L;
    // Positive wall-clock budget in ms for each CPU MTP verification or committed update.
    // Each stage tracks its own streak; three consecutive overruns disable grammar for the stream.
    int         update_timeout_ms = 10;
    std::string to_string() const;
};

struct RuntimeConfig {
    int64_t max_generate_batch_size = 1;


    int64_t reserve_runtime_mem_mb = 0;
    bool    warm_up                = false;
    bool    warm_up_with_loss      = false;
    bool    model_warm_up          = true;
    bool    enable_linear_replay   = true;

    int output_dispatcher_worker_count = 0;

    // Scheduler configuration
    bool                       use_batch_decode_scheduler = false;
    BatchDecodeSchedulerConfig batch_decode_scheduler_config;
    FIFOSchedulerConfig        fifo_scheduler_config;

    std::string              model_name = "";
    std::vector<std::string> worker_grpc_addrs;
    // All engine ranks in world-rank order, unlike the TP-only worker addresses.
    std::vector<std::string> shutdown_worker_grpc_addrs;
    std::vector<std::string> worker_addrs;

    std::string specify_gpu_arch = "";

    int64_t torch_cuda_pool_prealloc_mb        = -1;
    int64_t torch_cuda_pool_prealloc_safety_mb = 8192;
    // The worker sets its own slot after spawn. It must not be inherited through a config pickle.
    std::string prefill_progress_slot;

    std::string to_string() const;
};

struct PDSepConfig {
    RoleType role_type                       = RoleType::PDFUSION;
    bool     cache_store_rdma_mode           = true;
    int64_t  cache_store_listen_port         = 0;
    int64_t  cache_store_connect_port        = 0;
    int64_t  cache_store_rdma_listen_port    = 0;
    int64_t  cache_store_rdma_connect_port   = 0;
    int64_t  remote_rpc_server_port          = 0;
    int64_t  prefill_retry_times             = 0;
    int64_t  prefill_retry_timeout_ms        = 0;
    int64_t  load_cache_timeout_ms           = 5000;
    int64_t  max_rpc_timeout_ms              = 2 * 3600 * 1000;  // 2h default
    int64_t  worker_port_offset              = 0;
    bool     decode_linear_tail_only         = false;

    std::string to_string() const;
};

struct MiscellaneousConfig {
    std::string aux_string = "";
    std::string to_string() const;
};

class ParallelInfo final {
public:
    ParallelInfo(int tp_size          = 1,
                 int pp_size          = 1,
                 int ep_size          = 1,
                 int dp_size          = 1,
                 int world_size       = 1,
                 int world_rank       = 0,
                 int local_world_size = 1):
        tp_size_(tp_size),
        pp_size_(pp_size),
        ep_size_(ep_size),
        dp_size_(dp_size),
        world_size_(world_size),
        world_rank_(world_rank),
        local_world_size_(local_world_size) {}

public:
    static ParallelInfo& globalParallelInfo() {
        static ParallelInfo parallel_info;
        return parallel_info;
    }
    void setTpSize(int tp_size) {
        tp_size_ = tp_size;
    }
    int getTpSize() const {
        return tp_size_;
    }
    void setPpSize(int pp_size) {
        pp_size_ = pp_size;
    }
    int getPpSize() const {
        return pp_size_;
    }
    void setDpSize(int dp_size) {
        dp_size_ = dp_size;
    }
    int getDpSize() const {
        return dp_size_;
    }
    void setEpSize(int ep_size) {
        ep_size_ = ep_size;
    }
    int getEpSize() const {
        return ep_size_;
    }
    void setWorldRank(int world_rank) {
        world_rank_ = world_rank;
    }
    int getWorldRank() const {
        return world_rank_;
    }
    int getLocalRank() const {
        return world_rank_ % local_world_size_;
    }
    void setWorldSize(int world_size) {
        world_size_ = world_size;
    }
    int getWorldSize() const {
        return world_size_;
    }
    void setLocalWorldSize(int local_world_size) {
        local_world_size_ = local_world_size;
    }
    int getLocalWorldSize() const {
        return local_world_size_;
    }
    bool isMaster() const {
        return world_rank_ == 0;
    }
    bool isWorker() const {
        return !isMaster();
    }
    std::string toString() const {
        std::ostringstream oss;
        oss << "ParallelInfo:[ "
            << "tp_size=" << tp_size_ << " pp_size=" << pp_size_ << " world_size=" << world_size_
            << " world_rank=" << world_rank_ << " local_world_size=" << local_world_size_ << " ]";
        return oss.str();
    }
    // only for test
    void reload() {
        ParallelismConfig parallelism_config;
        tp_size_ = parallelism_config.tp_size;
        // in fact pipeline parallelism is not supported yet
        pp_size_          = parallelism_config.pp_size;
        ep_size_          = parallelism_config.ep_size;
        dp_size_          = parallelism_config.dp_size;
        world_size_       = parallelism_config.world_size;
        world_rank_       = parallelism_config.world_rank;
        local_world_size_ = parallelism_config.local_world_size;
    }

private:
    int tp_size_;
    int pp_size_;
    int ep_size_;
    int dp_size_;
    int world_size_;
    int world_rank_;
    int local_world_size_;
};

struct ArpcConfig {
    int         threadNum   = 10;
    int         queueNum    = 50;
    int         ioThreadNum = 2;
    std::string to_string() const;
};

/// Shared ``client_config`` / ``server_config`` maps for gRPC channel options (JSON root keys).
struct GrpcMapsConfig {
    std::map<std::string, int> client_config;
    std::map<std::string, int> server_config;
    std::map<std::string, int> get_client_config() const {
        return client_config;
    }
    std::map<std::string, int> get_server_config() const {
        return server_config;
    }
};

struct GrpcConfig: GrpcMapsConfig {
    /// If > 0, passed to gRPC sync server as ``MAX_POLLERS`` (per completion queue).
    int max_server_pollers = 0;
    int grpc_keepalive_time_ms    = RpcKeepaliveConfig{}.time_ms;
    int grpc_keepalive_timeout_ms = RpcKeepaliveConfig{}.timeout_ms;
    GrpcConfig() {};
    GrpcConfig(const std::string& json_str);
    std::string to_string() const;
    void        from_json(const std::string& json_str);
};

/// DashSc gRPC (predict_v2.proto) Python client/server channel options.
struct DashScGrpcConfig: GrpcMapsConfig {
    DashScGrpcConfig() {};
    DashScGrpcConfig(const std::string& json_str);
    std::string to_string() const;
    void        from_json(const std::string& json_str);
};

struct LinearAttentionConfig {
    int         linear_conv_kernel_dim = 0;
    int         linear_key_head_dim    = 0;
    int         linear_num_key_heads   = 0;
    int         linear_num_value_heads = 0;
    int         linear_value_head_dim  = 0;
    DataType    ssm_state_dtype        = DataType::TYPE_BF16;
    DataType    conv_state_dtype       = DataType::TYPE_BF16;
    // Execution accepts null historical checkpoint slots. Active and speculative
    // rollback state slots must still be retained by the cache manager.
    bool        supports_history_state_reclaim = false;
    // The gate is per key channel for some LINEAR implementations and scalar
    // per value head for others. Replay uses this model property, not a model name.
    bool        replay_vector_gate = false;
    std::string to_string() const;
};

enum class HybridAttentionType {
    NONE,
    LINEAR,
    SLIDING_WINDOW,
};

struct HybridAttentionConfig {
    bool                             enable_hybrid_attention = false;
    std::vector<HybridAttentionType> hybrid_attention_types;
    std::string                      to_string() const;
};

}  // namespace rtp_llm
