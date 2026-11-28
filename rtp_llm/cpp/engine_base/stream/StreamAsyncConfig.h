#pragma once

namespace rtp_llm {

// Keep the public NPU control independent from the CUDA/ROCm control. All
// components that participate in stream-async must use the same backend-specific
// variable so dispatch, warmup, KV reservation, and RPC state cannot disagree.
inline constexpr const char* streamAsyncEnvName() {
#if USING_ASCEND
    return "RTP_LLM_ASCEND_STREAM_ASYNC";
#else
    return "RTP_LLM_STREAM_ASYNC";
#endif
}

}  // namespace rtp_llm
