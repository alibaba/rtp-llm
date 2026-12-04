#pragma once

#include "autil/EnvUtil.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"

namespace rtp_llm {

// Opt-in isolation for the native fixed-batch GLM MTP decode benchmark.
// This is not a serving mode: inputs use the benchmark's synthetic KV state.
inline bool decodeOnlyPerfMode(const EngineInitParams& params) {
    if (!autil::EnvUtil::getEnv("RTP_LLM_DECODE_ONLY_PERF", false)) {
        return false;
    }
    RTP_LLM_CHECK_WITH_INFO(
        params.runtime_config.use_batch_decode_scheduler
            && params.runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type == 0
            && params.parallelism_config.tp_size == 1 && params.parallelism_config.pp_size == 1
            && params.parallelism_config.role_type == RoleType::PDFUSION
            && params.pd_sep_config.role_type == RoleType::PDFUSION
            && params.model_config_.model_type == "glm_5" && params.sp_config.type == SP_TYPE_MTP,
        "RTP_LLM_DECODE_ONLY_PERF requires a TP1/PP1 GLM5 MTP PDFUSION fixed-batch decode benchmark "
        "with decode warmup; configure the same mode on every DP rank");
    return true;
}

}  // namespace rtp_llm
