#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "autil/EnvUtil.h"
#include <limits>
#include <map>
#include <sstream>
#include <algorithm>
#include <string>
#include <cctype>
#include <regex>

namespace rtp_llm {

// NcclCommConfig
std::string NcclCommConfig::to_string() const {
    std::ostringstream oss;
    oss << "nccl_ip: " << master_ip << "\n"
        << "tp_nccl_port: " << tp_port << "\n"
        << "dp_tp_nccl_port: " << dp_tp_port << "\n"
        << "ffn_tp_nccl_port: " << ffn_tp_port;
    return oss.str();
}

// PrefillCPConfig
std::string PrefillCPConfig::to_string() const {
    std::ostringstream oss;
    oss << "method: ";
    switch (method) {
        case CPRotateMethod::DISABLED:
            oss << "DISABLED";
            break;
        case CPRotateMethod::ALL_GATHER:
            oss << "ALL_GATHER";
            break;
        case CPRotateMethod::ALL_GATHER_WITH_OVERLAP:
            oss << "ALL_GATHER_WITH_OVERLAP";
            break;
        case CPRotateMethod::ALLTOALL:
            oss << "ALLTOALL";
            break;
        case CPRotateMethod::PREFILL_CP:
            oss << "PREFILL_CP";
            break;
        default:
            oss << "UNKNOWN";
            break;
    }
    oss << "\n all_gather_impl: " << (all_gather_impl == CPAllGatherImpl::FUSED ? "FUSED" : "LEGACY") << "\n"
        << " comm_buffer_size: " << comm_buffer_size << "\n"
        << " kv_cache_sharded: " << kv_cache_sharded << "\n"
        << " prefill_cp_size: " << prefill_cp_size << "\n"
        << " preserve_tp_layout: " << preserve_tp_layout << "\n";
    return oss.str();
}

// ParallelismConfig
std::string ParallelismConfig::to_string() const {
    std::ostringstream oss;
    oss << "tp_size: " << tp_size << "\n"
        << "ep_size: " << ep_size << "\n"
        << "dp_size: " << dp_size << "\n"
        << "world_size: " << world_size << "\n"
        << "world_rank: " << world_rank << "\n"
        << "pp_size: " << pp_size << "\n"
        << "pp_rank: " << pp_rank << "\n"
        << "pp_stage_layer_counts: [";
    for (size_t i = 0; i < pp_stage_layer_counts.size(); ++i) {
        if (i != 0) {
            oss << ", ";
        }
        oss << pp_stage_layer_counts[i];
    }
    oss << "]\n"
        << "local_world_size: " << local_world_size << "\n"
        << "local_rank: " << local_rank << "\n"
        << "tp_rank: " << tp_rank << "\n"
        << "ep_rank: " << ep_rank << "\n"
        << "dp_rank: " << dp_rank << "\n"
        << "ffn_tp_size: " << ffn_tp_size << "\n"
        << "ffn_tp_rank: " << ffn_tp_rank << "\n"
        << "role_type: " << roleTypeToString(role_type) << "\n"
        << "prefill_cp_config: {\n"
        << prefill_cp_config.to_string() << "}\n";
    return oss.str();
}

// ConcurrencyConfig
std::string ConcurrencyConfig::to_string() const {
    std::ostringstream oss;
    oss << "concurrency_with_block: " << concurrency_with_block << "\n"
        << "concurrency_limit: " << concurrency_limit;
    return oss.str();
}

// FMHAConfig
std::string FMHAConfig::to_string() const {
    std::ostringstream oss;
    oss << "enable_flashinfer_trtllm_gen: " << enable_flashinfer_trtllm_gen << "\n"
        << "enable_flashinfer_trt_fmha_v2: " << enable_flashinfer_trt_fmha_v2 << "\n"
        << "enable_paged_flashinfer_trt_fmha_v2: " << enable_paged_flashinfer_trt_fmha_v2 << "\n"
        << "enable_open_source_fmha: " << enable_open_source_fmha << "\n"
        << "disable_flashinfer_native: " << disable_flashinfer_native << "\n"
        << "disable_flashinfer_hybrid_prefill: " << disable_flashinfer_hybrid_prefill << "\n"
        << "enable_xqa: " << enable_xqa << "\n"
        << "use_aiter_pa: " << use_aiter_pa << "\n"
        << "use_asm_pa: " << use_asm_pa << "\n"
        << "use_triton_pa: " << use_triton_pa << "\n"
        << "enable_sm90_fp8_prefill: " << enable_sm90_fp8_prefill << "\n"
        << "absorb_opt_len: " << absorb_opt_len << "\n"
        << "deterministic_gemm: " << deterministic_gemm << "\n";
    return oss.str();
}

// KVCacheConfig
void KVCacheConfig::insertMultiTaskPromptTokens(std::string task_id, std::vector<int64_t> tokens_id) {
    std::vector<int> new_tokens_id;  // to convert tokens of type int64_t to type int32_t
    for (auto token_id : tokens_id) {
        new_tokens_id.push_back(token_id);
    }
    multi_task_prompt_tokens[task_id] = new_tokens_id;
}

std::string KVCacheConfig::to_string() const {
    std::ostringstream oss;
    oss << "reuse_cache: " << reuse_cache << "\n"
        << "multi_task_prompt: " << multi_task_prompt << "\n"
        << "multi_task_prompt_str: " << multi_task_prompt_str << "\n"
        << "multi_task_prompt_tokens: " << (multi_task_prompt_tokens.empty() ? "empty" : "non-empty") << "\n"
        << "reserve_block_ratio: " << reserve_block_ratio << "\n"
        << "memory_cache_size_mb: " << memory_cache_size_mb << "\n"
        << "memory_cache_swa_block_ratio: " << memory_cache_swa_block_ratio << "\n"
        << "device_host_timeout_ms: " << device_host_timeout_ms << "\n"
        << "disk_cache_paths: " << disk_cache_paths << "\n"
        << "disk_cache_size_mb: " << disk_cache_size_mb << "\n"
        << "disk_cache_buffered_io: " << disk_cache_buffered_io << "\n"
        << "disk_to_device_timeout_ms: " << disk_to_device_timeout_ms << "\n"
        << "host_to_disk_timeout_ms: " << host_to_disk_timeout_ms << "\n"
        << "block_tree_last_tier_evict_strategy: " << block_tree_last_tier_evict_strategy << "\n"
        << "device_cache_evict_max_pending_bytes: " << device_cache_evict_max_pending_bytes << "\n"
        << "host_cache_evict_max_pending_bytes: " << host_cache_evict_max_pending_bytes << "\n"
        << "disk_cache_staging_block_count: " << disk_cache_staging_block_count << "\n"
        << "memory_cache_max_descriptors_per_transfer_batch: " << memory_cache_max_descriptors_per_transfer_batch
        << "\n"
        << "block_tree_task_pool_size: " << block_tree_task_pool_size << "\n"
        << "block_tree_transfer_worker_count: " << block_tree_transfer_worker_count << "\n"
        << "block_tree_business_queue_max_size: " << block_tree_business_queue_max_size << "\n"
        << "block_tree_transfer_queue_max_size: " << block_tree_transfer_queue_max_size << "\n"
        << "block_tree_frozen_force_release_timeout_ms: " << block_tree_frozen_force_release_timeout_ms << "\n"
        << "block_tree_device_evict_low_watermark_ratio: " << block_tree_device_evict_low_watermark_ratio << "\n"
        << "block_tree_device_evict_high_watermark_ratio: " << block_tree_device_evict_high_watermark_ratio << "\n"
        << "block_tree_memory_evict_low_watermark_ratio: " << block_tree_memory_evict_low_watermark_ratio << "\n"
        << "block_tree_memory_evict_high_watermark_ratio: " << block_tree_memory_evict_high_watermark_ratio << "\n"
        << "block_tree_disk_evict_low_watermark_ratio: " << block_tree_disk_evict_low_watermark_ratio << "\n"
        << "block_tree_disk_evict_high_watermark_ratio: " << block_tree_disk_evict_high_watermark_ratio << "\n"
        << "reuse_cache_tail_blocks: " << reuse_cache_tail_blocks << "\n"
        << "linear_cache_checkpoint_stride: " << linear_cache_checkpoint_stride << "\n"
        << "linear_pool_blocks: " << linear_pool_blocks << "\n"
        << "swa_pool_blocks: " << swa_pool_blocks << "\n"
        << "enable_linear_cache_reclaim: " << enable_linear_cache_reclaim << "\n"
        << "kv_cache_pool_block_weights: " << kv_cache_pool_block_weights << "\n"
        << "fp8_kv_cache: " << fp8_kv_cache << "\n"
        << "ssm_state_dtype: " << ssm_state_dtype << "\n"
        << "kv_cache_mem_mb: " << kv_cache_mem_mb << "\n"
        << "seq_size_per_block: " << seq_size_per_block << "\n"
        << "kernel_seq_size_per_block: " << kernel_seq_size_per_block << "\n"
        << "test_block_num: " << test_block_num << "\n"

        << "enable_device_cache: " << enable_device_cache << "\n"
        << "enable_memory_cache: " << enable_memory_cache << "\n"
        << "enable_disk_cache: " << enable_disk_cache << "\n"
        << "enable_remote_cache: " << enable_remote_cache << "\n"
        << "enable_crc: " << enable_crc << "\n"
        << "device_eviction_policy: " << device_eviction_policy << "\n"
        << "memory_eviction_policy: " << memory_eviction_policy << "\n"
        << "disk_eviction_policy: " << disk_eviction_policy << "\n"
        << "dsv4_fixed_pool_blocks: " << dsv4_fixed_pool_blocks << "\n"
        << "dsv41_decoder_swa_pool_blocks: " << dsv41_decoder_swa_pool_blocks << "\n"
        << "dsv4_hca_state_pool_blocks: " << dsv4_hca_state_pool_blocks << "\n"
        << "kv_cache_event_publisher_type: " << kv_cache_event_publisher_type << "\n"
        << "kv_cache_event_manager_endpoint: " << kv_cache_event_manager_endpoint << "\n"
        << "kv_cache_event_instance_group: " << kv_cache_event_instance_group << "\n"
        << "kv_cache_event_instance_id: " << kv_cache_event_instance_id << "\n"
        << "kv_cache_event_host_ip_port: " << kv_cache_event_host_ip_port << "\n"
        << "kv_cache_event_snapshot_interval_ms: " << kv_cache_event_snapshot_interval_ms << "\n"
        << "kvcm_asyncwrapper_thread_num: " << kvcm_asyncwrapper_thread_num << "\n"
        << "kvcm_asyncwrapper_queue_size: " << kvcm_asyncwrapper_queue_size << "\n"
        << "block_tree_full_prefix_scan_interval_ms: " << block_tree_full_prefix_scan_interval_ms << "\n";
    return oss.str();
}

// ProfilingDebugLoggingConfig
std::string ProfilingDebugLoggingConfig::to_string() const {
    std::ostringstream oss;
    oss << "ft_alog_conf_path: " << ft_alog_conf_path << "\n"
        << "gen_timeline_sync: " << gen_timeline_sync << "\n"
        << "timeline_start_step: " << timeline_start_step << "\n"
        << "timeline_num_steps: " << timeline_num_steps << "\n"
        << "timeline_trace_name: " << timeline_trace_name << "\n"
        << "torch_cuda_profiler_dir: " << torch_cuda_profiler_dir << "\n"
        << "log_file_backup_count: " << log_file_backup_count << "\n"
        << "debug_load_server: " << debug_load_server << "\n"
        << "hack_layer_num: " << hack_layer_num << "\n"
        << "debug_start_fake_process: " << debug_start_fake_process << "\n"
        << "enable_detail_log: " << enable_detail_log << "\n"
        << "check_nan: " << check_nan << "\n"
        << "enable_model_inputs_log: " << enable_model_inputs_log << "\n"
        << "enable_batch_record: " << enable_batch_record << "\n"
        << "record_queue_size: " << record_queue_size << "\n"
        << "record_decode_sample_rate: " << record_decode_sample_rate << "\n";
    return oss.str();
}

// LinearAttentionConfig
std::string LinearAttentionConfig::to_string() const {
    std::ostringstream oss;
    oss << "linear_conv_kernel_dim: " << linear_conv_kernel_dim << "\n"
        << "linear_key_head_dim: " << linear_key_head_dim << "\n"
        << "linear_num_key_heads: " << linear_num_key_heads << "\n"
        << "linear_num_value_heads: " << linear_num_value_heads << "\n"
        << "linear_value_head_dim: " << linear_value_head_dim << "\n"
        << "ssm_state_dtype: " << getDataTypeStr(ssm_state_dtype) << "\n"
        << "conv_state_dtype: " << getDataTypeStr(conv_state_dtype) << "\n"
        << "supports_history_state_reclaim: " << supports_history_state_reclaim << "\n"
        << "replay_vector_gate: " << replay_vector_gate;
    return oss.str();
}
// HybridAttentionConfig
std::string HybridAttentionConfig::to_string() const {
    std::ostringstream oss;
    oss << "enable_hybrid_attention: " << enable_hybrid_attention << "\n";
    return oss.str();
}

// HWKernelConfig
std::string HWKernelConfig::to_string() const {
    std::ostringstream oss;
    oss << "use_swizzleA: " << use_swizzleA << "\n"
        << "enable_cuda_graph: " << enable_cuda_graph << "\n"
        << "enable_dynamic_decode_backend: " << enable_dynamic_decode_backend << "\n"
        << "dyn_decode_gate_thresholds: " << dyn_decode_gate_thresholds.value_or("") << "\n"
        << "enable_cuda_graph_debug_mode: " << enable_cuda_graph_debug_mode << "\n"
        << "generation_prefill_cuda_graph_max_requests: " << generation_prefill_cuda_graph_max_requests << "\n"
        << "generation_prefill_capture_token_buckets size: " << generation_prefill_capture_token_buckets.size() << "\n"
        << "prefill_capture_seq_lens size: " << prefill_capture_seq_lens.size() << "\n"
        << "decode_capture_batch_sizes size: " << decode_capture_batch_sizes.size() << "\n"
        << "decode_capture_seq_len_buckets size: " << decode_capture_seq_len_buckets.size() << "\n"
        << "enable_decode_cascade_attention: " << enable_decode_cascade_attention << "\n"
        << "disable_dpc_random: " << disable_dpc_random << "\n"
        << "rocm_disable_custom_ag: " << rocm_disable_custom_ag << "\n"
        << "enable_fuse_kernels: " << enable_fuse_kernels << ", glm5_cp_opt: " << glm5_cp_opt
        << ", enable_glm5_cmp: " << enable_glm5_cmp;
    return oss.str();
}

// MoeConfig
std::string MoeConfig::to_string() const {
    std::ostringstream oss;
    oss << "use_deepep_moe: " << use_deepep_moe << "\n"
        << "use_deepep_internode: " << use_deepep_internode << "\n"
        << "use_deepep_low_latency: " << use_deepep_low_latency << "\n"
        << "use_deepep_p2p_low_latency: " << use_deepep_p2p_low_latency << "\n"
        << "use_mori_ep: " << use_mori_ep << "\n"
        << "fake_balance_expert: " << fake_balance_expert << "\n"
        << "hack_moe_expert: " << hack_moe_expert << "\n"
        << "deep_ep_num_sm: " << deep_ep_num_sm << "\n"
        << "masked_max_token_num: " << masked_max_token_num << "\n"
        << "use_all_gather: " << use_all_gather << "\n"
        << "ll_num_max_token: " << ll_num_max_token << "\n"
        << "moe_strategy: " << moe_strategy << "\n"
        << "fp4_moe_op: " << fp4_moe_op;
    return oss.str();
}

// SpeculativeExecutionConfig
size_t SpeculativeExecutionConfig::speculativeReserveStep() const {
    if (type == SP_TYPE_NONE) {
        return 0;
    }
    const int64_t gamma = gen_num_per_cycle;
    const int64_t limit = std::numeric_limits<int>::max();
    RTP_LLM_CHECK_WITH_INFO(gamma >= 0, "speculative gen_num_per_cycle must be non-negative: %ld", gamma);
    // Block-draft models (DSpARK/DFlash) can expose one extra accepted window
    // before host bookkeeping catches up, then seed the next gamma-wide block.
    if (isBlockDraftType(type)) {
        RTP_LLM_CHECK_WITH_INFO(gamma <= limit / 3, "block draft gen_num_per_cycle is too large: %ld", gamma);
        return static_cast<size_t>(3 * gamma);
    }
    RTP_LLM_CHECK_WITH_INFO(gamma < limit, "gen_num_per_cycle is too large: %ld", gamma);
    return static_cast<size_t>(gamma + 1);
}

std::vector<SpeculativeExecutionConfig::DynamicKTier> SpeculativeExecutionConfig::parseDynamicKSchedule() const {
    auto trim = [](const std::string& s) -> std::string {
        size_t first = 0;
        while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first]))) {
            ++first;
        }
        size_t last = s.size();
        while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1]))) {
            --last;
        }
        return s.substr(first, last - first);
    };
    const std::string trimmed = trim(dynamic_k_schedule);
    if (trimmed.empty()) {
        return {};
    }

    auto parse_pos_size = [](const std::string& text, const char* label, const std::string& raw) -> size_t {
        RTP_LLM_CHECK_WITH_INFO(!text.empty(), "empty %s in dynamic_k_schedule=%s", label, raw.c_str());
        for (char ch : text) {
            RTP_LLM_CHECK_WITH_INFO(std::isdigit(static_cast<unsigned char>(ch)),
                                    "non-numeric %s '%s' in dynamic_k_schedule=%s",
                                    label,
                                    text.c_str(),
                                    raw.c_str());
        }
        size_t val = static_cast<size_t>(std::stoull(text));
        RTP_LLM_CHECK_WITH_INFO(val > 0, "%s must be positive in dynamic_k_schedule=%s", label, raw.c_str());
        return val;
    };

    std::vector<DynamicKTier> tiers;
    std::stringstream         ss(trimmed);
    std::string               item;
    size_t                    prev_max_bs = 0;
    while (std::getline(ss, item, ',')) {
        const std::string entry = trim(item);
        RTP_LLM_CHECK_WITH_INFO(!entry.empty(), "empty tier in dynamic_k_schedule=%s", dynamic_k_schedule.c_str());
        const size_t colon = entry.find(':');
        RTP_LLM_CHECK_WITH_INFO(colon != std::string::npos && entry.find(':', colon + 1) == std::string::npos,
                                "invalid dynamic_k_schedule tier '%s' (expected 'max_bs:k')",
                                entry.c_str());
        const size_t max_bs = parse_pos_size(trim(entry.substr(0, colon)), "max_bs", dynamic_k_schedule);
        const size_t k      = parse_pos_size(trim(entry.substr(colon + 1)), "k", dynamic_k_schedule);
        RTP_LLM_CHECK_WITH_INFO(max_bs > prev_max_bs,
                                "dynamic_k_schedule max_bs must be strictly increasing (%zu <= %zu) in %s",
                                max_bs,
                                prev_max_bs,
                                dynamic_k_schedule.c_str());
        if (gen_num_per_cycle > 0) {
            RTP_LLM_CHECK_WITH_INFO(k <= static_cast<size_t>(gen_num_per_cycle),
                                    "dynamic_k_schedule tier k=%zu exceeds gen_num_per_cycle=%ld in %s",
                                    k,
                                    gen_num_per_cycle,
                                    dynamic_k_schedule.c_str());
            if (gen_num_per_cycle > 1) {
                RTP_LLM_CHECK_WITH_INFO(k >= 2,
                                        "dynamic_k_schedule tier k=%zu must be >= 2 when gen_num_per_cycle=%ld > 1",
                                        k,
                                        gen_num_per_cycle);
            }
        }
        tiers.push_back(DynamicKTier{max_bs, k});
        prev_max_bs = max_bs;
    }
    return tiers;
}

size_t SpeculativeExecutionConfig::resolveProposeStepForBatchSize(size_t batch_size) const {
    const size_t fallback = gen_num_per_cycle > 0 ? static_cast<size_t>(gen_num_per_cycle) : 1;
    const auto   tiers    = parseDynamicKSchedule();
    if (tiers.empty()) {
        return fallback;
    }
    for (const auto& tier : tiers) {
        if (batch_size <= tier.max_bs) {
            return tier.k;
        }
    }
    return tiers.back().k;
}

SpeculativeType SpeculativeExecutionConfig::from_string(const std::string& str) {
    if (str.empty() || str == "none") {
        return SP_TYPE_NONE;
    } else if (str == "vanilla") {
        return SP_TYPE_VANILLA;
    } else if (str == "mtp") {
        return SP_TYPE_MTP;
    } else if (str == "eagle3") {
        return SP_TYPE_EAGLE3;
    } else if (str == "eagle") {
        return SP_TYPE_EAGLE;
    } else if (str == "deterministic") {
        return SP_TYPE_DETERMINISTIC;
    } else if (str == "dspark") {
        return SP_TYPE_DSPARK;
    } else if (str == "dflash") {
        return SP_TYPE_DFLASH;
    } else {
        return SP_TYPE_NONE;  // Default to NONE for unknown values
    }
}

std::string SpeculativeExecutionConfig::to_string(SpeculativeType type) {
    switch (type) {
        case SP_TYPE_NONE:
            return "none";
        case SP_TYPE_VANILLA:
            return "vanilla";
        case SP_TYPE_MTP:
            return "mtp";
        case SP_TYPE_EAGLE3:
            return "eagle3";
        case SP_TYPE_EAGLE:
            return "eagle";
        case SP_TYPE_DETERMINISTIC:
            return "deterministic";
        case SP_TYPE_DSPARK:
            return "dspark";
        case SP_TYPE_DFLASH:
            return "dflash";
        default:
            return "none";
    }
}

std::string SpeculativeExecutionConfig::to_string() const {
    std::ostringstream oss;
    oss << "model_type: " << model_type << "\n"
        << "type: " << SpeculativeExecutionConfig::to_string(type) << "\n"
        << "tree_decode_config: " << tree_decode_config << "\n"
        << "gen_num_per_cycle: " << gen_num_per_cycle << "\n"
        << "quantization: " << quantization << "\n"
        << "checkpoint_path: " << checkpoint_path << "\n"
        << "dynamic_k_schedule: " << dynamic_k_schedule << "\n"
        << "sp_dspark_mask_token_id: " << sp_dspark_mask_token_id << ", "
        << "sp_dspark_sample_from_anchor: " << sp_dspark_sample_from_anchor << ", "
        << "enable_merged_verify_draft_graph: " << enable_merged_verify_draft_graph;
    return oss.str();
}

// VitConfig
std::string VitConfig::to_string() const {
    std::ostringstream oss;
    std::string        vit_sep_str;
    switch (vit_separation) {
        case VitSeparation::VIT_SEPARATION_LOCAL:
            vit_sep_str = "LOCAL";
            break;
        case VitSeparation::VIT_SEPARATION_ROLE:
            vit_sep_str = "ROLE";
            break;
        case VitSeparation::VIT_SEPARATION_REMOTE:
            vit_sep_str = "REMOTE";
            break;
        default:
            vit_sep_str = "UNKNOWN(" + std::to_string(static_cast<int>(vit_separation)) + ")";
            break;
    }
    oss << "vit_separation: " << vit_sep_str;
    return oss.str();
}

// CacheStoreConfig
std::string CacheStoreConfig::to_string() const {
    std::ostringstream oss;
    oss << "cache_store_rdma_mode: " << cache_store_rdma_mode << "\n"
        << "thread_count: " << thread_count << "\n"
        << "rdma_connect_timeout_ms: " << rdma_connect_timeout_ms << "\n"
        << "rdma_qp_count_per_connection: " << rdma_qp_count_per_connection << "\n"
        << "rdma_io_thread_count: " << rdma_io_thread_count << "\n"
        << "rdma_worker_thread_count: " << rdma_worker_thread_count << "\n"
        << "messager_io_thread_count: " << messager_io_thread_count << "\n"
        << "messager_worker_thread_count: " << messager_worker_thread_count << "\n"
        << "rdma_max_block_pairs_per_connection: " << rdma_max_block_pairs_per_connection << "\n"
        << "p2p_transfer_not_done_resource_hold_ms: " << p2p_transfer_not_done_resource_hold_ms << "\n"
        << "p2p_lease_query_timeout_ms: " << p2p_lease_query_timeout_ms << "\n"
        << "p2p_cancel_broadcast_timeout_ms: " << p2p_cancel_broadcast_timeout_ms << "\n"
        << "p2p_cancelled_keys_ttl_ms: " << p2p_cancelled_keys_ttl_ms << "\n"
        << "cache_store_tcp_anet_rpc_thread_num: " << cache_store_tcp_anet_rpc_thread_num << "\n"
        << "cache_store_tcp_anet_rpc_queue_num: " << cache_store_tcp_anet_rpc_queue_num << "\n"
        << "cache_store_tcp_worker_queue_size: " << cache_store_tcp_worker_queue_size << "\n"
        << "rdma_transfer_worker_thread_count: " << rdma_transfer_worker_thread_count << "\n"
        << "rdma_transfer_worker_queue_size: " << rdma_transfer_worker_queue_size << "\n"
        << "p2p_rdma_enable_h2d_copy: " << p2p_rdma_enable_h2d_copy << "\n"
        << "p2p_rdma_staging_total_bytes: " << p2p_rdma_staging_total_bytes << "\n"
        << "p2p_prefill_sender_thread_count: " << p2p_prefill_sender_thread_count << "\n"
        << "p2p_prefill_sender_queue_size: " << p2p_prefill_sender_queue_size << "\n"
        << "cache_store_cuda_ipc_mode: " << cache_store_cuda_ipc_mode << "\n";
    return oss.str();
}

// MiscellaneousConfig
std::string MiscellaneousConfig::to_string() const {
    std::ostringstream oss;
    oss << "aux_string: " << aux_string << "\n";
    return oss.str();
}

// BatchDecodeSchedulerConfig
std::string BatchDecodeSchedulerConfig::to_string() const {
    std::ostringstream oss;
    oss << "batch_decode_scheduler_batch_size: " << batch_decode_scheduler_batch_size << "\n"
        << "batch_decode_scheduler_warmup_type: " << batch_decode_scheduler_warmup_type;
    return oss.str();
}

// FIFOSchedulerConfig
PDFusionSchedulerMode parsePDFusionSchedulerMode(const std::string& mode) {
    if (mode.empty()) {
        return PDFusionSchedulerMode::DEFAULT;
    }
    if (mode == "ratio") {
        return PDFusionSchedulerMode::RATIO;
    }
    return PDFusionSchedulerMode::UNKNOWN;
}

std::string FIFOSchedulerConfig::to_string() const {
    std::ostringstream oss;
    oss << "max_context_batch_size: " << max_context_batch_size << "\n"
        << "max_batch_tokens_size: " << max_batch_tokens_size << "\n"
        << "pdfusion_scheduler_mode: " << pdfusion_scheduler_mode << "\n"
        << "decode_prefill_ratio: " << decode_prefill_ratio << "\n"
        << "max_batch_kv_len: " << max_batch_kv_len << "\n"
        << "cp_force_single_prefill: " << cp_force_single_prefill << "\n"
        << "force_single_prefill: " << force_single_prefill << "\n"
        << "max_inited_kv_cache_streams: " << max_inited_kv_cache_streams << "\n"
        << "max_batch_tokens_without_cache: " << max_batch_tokens_without_cache << "\n"
        << "prefill_chunk_size: " << prefill_chunk_size << "\n"
        << "adaptive_prefill_chunk_size: " << adaptive_prefill_chunk_size;
    return oss.str();
}

// GrammarConfig
std::string GrammarConfig::to_string() const {
    std::ostringstream oss;
    oss << "constrained_json_disable_any_whitespace: " << constrained_json_disable_any_whitespace << "\n"
        << "terminate_without_stop_token: " << terminate_without_stop_token << "\n"
        << "num_workers: " << num_workers << "\n"
        << "compile_timeout_ms: " << compile_timeout_ms << "\n"
        << "compile_concurrency: " << compile_concurrency << "\n"
        << "compile_queue_size: " << compile_queue_size << "\n"
        << "compiler_cache_bytes: " << compiler_cache_bytes << "\n"
        << "tokenizer_info_json_size: " << tokenizer_info_json.size();
    return oss.str();
}

// RuntimeConfig
std::string RuntimeConfig::to_string() const {
    std::ostringstream oss;
    oss << "max_generate_batch_size: " << max_generate_batch_size << "\n"
        << "max_block_size_per_item: " << max_block_size_per_item << "\n"
        << "reserve_runtime_mem_mb: " << reserve_runtime_mem_mb << "\n"
        << "warm_up: " << warm_up << "\n"
        << "warm_up_with_loss: " << warm_up_with_loss << "\n"
        << "model_warm_up: " << model_warm_up << "\n"
        << "enable_linear_replay: " << enable_linear_replay << "\n"
        << "output_dispatcher_worker_count: " << output_dispatcher_worker_count << "\n"
        << "use_batch_decode_scheduler: " << use_batch_decode_scheduler << "\n"
        << "batch_decode_scheduler_config: {\n"
        << batch_decode_scheduler_config.to_string() << "\n}\n"
        << "fifo_scheduler_config: {\n"
        << fifo_scheduler_config.to_string() << "\n}\n"
        << "model_name: " << model_name << "\n"
        << "worker_grpc_addrs: [";
    for (size_t i = 0; i < worker_grpc_addrs.size(); ++i) {
        oss << worker_grpc_addrs[i];
        if (i < worker_grpc_addrs.size() - 1)
            oss << ", ";
    }
    oss << "]\n"
        << "worker_addrs: [";
    for (size_t i = 0; i < worker_addrs.size(); ++i) {
        oss << worker_addrs[i];
        if (i < worker_addrs.size() - 1)
            oss << ", ";
    }
    oss << "]\n"
        << "specify_gpu_arch: " << specify_gpu_arch;
    return oss.str();
}

// ArpcConfig
std::string ArpcConfig::to_string() const {
    std::ostringstream oss;
    oss << "threadNum: " << threadNum << "\n"
        << "queueNum: " << queueNum << "\n"
        << "ioThreadNum: " << ioThreadNum;
    return oss.str();
}

static void parse_grpc_client_server_maps_json(const std::string&          json_str,
                                               std::map<std::string, int>& client_config,
                                               std::map<std::string, int>& server_config) {
    std::regex  client_section_pattern("\"client_config\"\\s*:\\s*\\{([^}]+)\\}");
    std::smatch client_match;
    if (std::regex_search(json_str, client_match, client_section_pattern)) {
        std::string          client_section = client_match[1].str();
        std::regex           key_value_pattern("\"([^\"]+)\"\\s*:\\s*(\\d+)");
        std::sregex_iterator iter(client_section.begin(), client_section.end(), key_value_pattern);
        std::sregex_iterator end;

        while (iter != end) {
            std::string key    = (*iter)[1].str();
            int         value  = std::stoi((*iter)[2].str());
            client_config[key] = value;
            ++iter;
        }
    }

    std::regex  server_section_pattern("\"server_config\"\\s*:\\s*\\{([^}]+)\\}");
    std::smatch server_match;
    if (std::regex_search(json_str, server_match, server_section_pattern)) {
        std::string          server_section = server_match[1].str();
        std::regex           key_value_pattern("\"([^\"]+)\"\\s*:\\s*(\\d+)");
        std::sregex_iterator iter(server_section.begin(), server_section.end(), key_value_pattern);
        std::sregex_iterator end;

        while (iter != end) {
            std::string key    = (*iter)[1].str();
            int         value  = std::stoi((*iter)[2].str());
            server_config[key] = value;
            ++iter;
        }
    }
}

static int parse_optional_root_int_json(const std::string& json_str, const char* key, int default_value) {
    try {
        std::string pat = std::string("\"") + key + "\"\\s*:\\s*(\\d+)";
        std::regex  re(pat);
        std::smatch m;
        if (std::regex_search(json_str, m, re) && m.size() > 1) {
            return std::stoi(m[1].str());
        }
    } catch (...) {}
    return default_value;
}

static void append_grpc_maps_to_stream(std::ostringstream& oss, const GrpcMapsConfig& maps) {
    oss << "Client Config:\n";
    for (auto it = maps.client_config.begin(); it != maps.client_config.end(); ++it) {
        oss << "  " << it->first << ": " << it->second << "\n";
    }
    oss << "Server Config:\n";
    for (auto it = maps.server_config.begin(); it != maps.server_config.end(); ++it) {
        oss << "  " << it->first << ": " << it->second << "\n";
    }
}

GrpcConfig::GrpcConfig(const std::string& json_str) {
    from_json(json_str);
}

std::string GrpcConfig::to_string() const {
    std::ostringstream oss;
    append_grpc_maps_to_stream(oss, *this);
    oss << "max_server_pollers: " << max_server_pollers << "\n";
    return oss.str();
}

void GrpcConfig::from_json(const std::string& json_str) {
    if (json_str.empty()) {
        return;
    }

    client_config.clear();
    server_config.clear();
    max_server_pollers = 0;

    parse_grpc_client_server_maps_json(json_str, client_config, server_config);
    max_server_pollers = parse_optional_root_int_json(json_str, "max_server_pollers", 0);
}

DashScGrpcConfig::DashScGrpcConfig(const std::string& json_str) {
    from_json(json_str);
}

std::string DashScGrpcConfig::to_string() const {
    std::ostringstream oss;
    append_grpc_maps_to_stream(oss, *this);
    return oss.str();
}

void DashScGrpcConfig::from_json(const std::string& json_str) {
    if (json_str.empty()) {
        return;
    }
    client_config.clear();
    server_config.clear();
    parse_grpc_client_server_maps_json(json_str, client_config, server_config);
}

// PDSepConfig
std::string PDSepConfig::to_string() const {
    std::ostringstream oss;
    oss << "role_type: " << roleTypeToString(role_type) << "\n"
        << "cache_store_rdma_mode: " << cache_store_rdma_mode << "\n"
        << "cache_store_cuda_ipc_mode: " << cache_store_cuda_ipc_mode << "\n"
        << "cache_store_listen_port: " << cache_store_listen_port << "\n"
        << "cache_store_connect_port: " << cache_store_connect_port << "\n"
        << "cache_store_rdma_listen_port: " << cache_store_rdma_listen_port << "\n"
        << "cache_store_rdma_connect_port: " << cache_store_rdma_connect_port << "\n"
        << "remote_rpc_server_port: " << remote_rpc_server_port << "\n"
        << "prefill_retry_times: " << prefill_retry_times << "\n"
        << "prefill_retry_timeout_ms: " << prefill_retry_timeout_ms << "\n"
        << "load_cache_timeout_ms: " << load_cache_timeout_ms << "\n"
        << "max_rpc_timeout_ms: " << max_rpc_timeout_ms << "\n"
        << "worker_port_offset: " << worker_port_offset << "\n"
        << "decode_linear_tail_only: " << decode_linear_tail_only << "\n";
    return oss.str();
}

}  // namespace rtp_llm
