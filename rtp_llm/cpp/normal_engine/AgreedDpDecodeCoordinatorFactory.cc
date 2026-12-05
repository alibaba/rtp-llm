#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/normal_engine/AgreedDpDecodeCoordinator.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <algorithm>
#include <limits>
#include <pybind11/embed.h>

namespace rtp_llm {

std::unique_ptr<DecodeReplicaCoordinator> createAgreedDpDecodeCoordinator(const EngineInitParams& params,
                                                                          bool                    has_draft) {
    const auto& parallelism_config = params.parallelism_config;
    const auto& pd_sep_config      = params.pd_sep_config;
    const auto& sp_config          = params.sp_config;
    const auto& eplb_config        = params.eplb_config;
    const auto& kv_cache_config    = params.kv_cache_config;
    const auto& runtime_config     = params.runtime_config;
    if (!params.hw_kernel_config.enable_agreed_dp_decode || !params.hw_kernel_config.enable_cuda_graph) {
        return nullptr;
    }
    RTP_LLM_CHECK_WITH_INFO(parallelism_config.role_type == pd_sep_config.role_type
                                && isAgreedDedicatedDecodeTopology(pd_sep_config.role_type,
                                                                   parallelism_config.pp_size,
                                                                   parallelism_config.tp_size,
                                                                   parallelism_config.dp_size,
                                                                   parallelism_config.ep_size,
                                                                   parallelism_config.world_size,
                                                                   parallelism_config.local_world_size,
                                                                   parallelism_config.prefill_cp_config.is_enabled()),
                            "agreed DP decode graphs require single-host DECODE PP1/TP1 and "
                            "DP=EP=world > 1, with local CP off");
    RTP_LLM_CHECK_WITH_INFO(sp_config.type == SP_TYPE_NONE
                                || (has_draft && sp_config.gen_num_per_cycle > 0
                                    && sp_config.gen_num_per_cycle < std::numeric_limits<int>::max()),
                            "agreed DP decode graphs require a local draft and a positive speculative width");
    RTP_LLM_CHECK_WITH_INFO(sp_config.type == SP_TYPE_NONE || sp_config.tree_decode_config.empty(),
                            "agreed DP decode graphs with MTP or DSpARK do not support tree_decode_config");
    RTP_LLM_CHECK_WITH_INFO(sp_config.type != SP_TYPE_DSPARK || sp_config.sp_dspark_verify_mode != "packed",
                            "agreed DP decode graphs do not support packed DSpARK verification");
    RTP_LLM_CHECK_WITH_INFO(params.model_config_.hidden_state_capture_layer_ids.empty(),
                            "agreed DP decode graphs do not support hidden_state_capture_layer_ids");
    RTP_LLM_CHECK_WITH_INFO(!runtime_config.use_batch_decode_scheduler,
                            "agreed DP decode graphs do not support use_batch_decode_scheduler");
    RTP_LLM_CHECK_WITH_INFO(
        !eplb_config.enable_eplb()
            && (sp_config.type == SP_TYPE_NONE || sp_config.type == SP_TYPE_MTP || sp_config.type == SP_TYPE_DSPARK)
            && kv_cache_config.multi_task_prompt_tokens.empty(),
        "agreed DP decode graphs require fixed expert ownership and a dedicated decode worker "
        "without local system prompts, using ordinary decode, MTP, or DSpARK");
    const int phase_width = sp_config.targetDecodeTokenWidth();
    auto      buckets     = params.hw_kernel_config.decode_capture_batch_sizes;
    std::sort(buckets.begin(), buckets.end());
    const int64_t effective_max_batch_size =
        std::min<int64_t>(static_cast<int64_t>(params.concurrency_config.concurrency_limit),
                          params.runtime_config.max_generate_batch_size);
    RTP_LLM_CHECK_WITH_INFO(validAgreedDecodeCaptureBuckets(buckets, parallelism_config.world_size, phase_width)
                                && buckets.back() <= effective_max_batch_size
                                && params.model_config_.max_seq_len > phase_width
                                && params.model_config_.max_seq_len <= std::numeric_limits<int>::max(),
                            "agreed DP decode graphs require an explicit, bounded decode capture catalog and context");
    RTP_LLM_CHECK_WITH_INFO(Py_IsInitialized(),
                            "agreed DP decode graphs require an initialized Python runtime for Gloo control transport");
    return std::make_unique<AgreedDpDecodeCoordinator>(parallelism_config.world_size, std::move(buckets));
}

}  // namespace rtp_llm
