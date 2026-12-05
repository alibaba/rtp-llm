#pragma once

#include <functional>
#include <memory>
#include <unordered_map>
#include "rtp_llm/cpp/cache/LinearChunkState.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPrompt.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

namespace rtp_llm {

class GenerateStream;
struct GptModelInputs;

// Bind one row's read and write banks to the model. The executor copies the
// finished write bank to the immutable checkpoint after forward.
using LinearChunkWriter = std::function<absl::Status(GptModelInputs&, size_t, const LinearChunkState::Write&)>;

struct ResourceContext {
    std::shared_ptr<KVCacheManager> cache_manager;
    std::shared_ptr<SystemPrompt>   system_prompt;
    std::unordered_map<std::string, LinearChunkWriter> linear_chunk_writers;

    RoleType role_type{RoleType::PDFUSION};
    bool     decode_entrance{false};  // PD反转模式：Decode侧作为请求入口
    bool defer_grammar_to_pp_tail{false};
    bool     capture_routed_experts{false};
    bool     batch_invariant{false};

    bool reuse_cache{false};
    bool enable_device_cache{true};
    bool enable_memory_cache{false};
    bool enable_disk_cache{false};
    bool enable_remote_cache{false};
    bool ignore_request_cache_switches{false};

    void initCacheConfig(const KVCacheConfig& kv_cache_config);
};

}  // namespace rtp_llm
