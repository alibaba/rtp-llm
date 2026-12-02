#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPrompt.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"

namespace rtp_llm {

class AsyncContext;
class GenerateStream;

struct ResourceContext {
    std::shared_ptr<KVCacheManager> cache_manager;
    std::shared_ptr<SystemPrompt>   system_prompt;

    RoleType role_type{RoleType::PDFUSION};
    bool defer_grammar_to_pp_tail{false};

    bool reuse_cache{false};
    bool enable_device_cache{true};
    bool enable_memory_cache{false};
    bool enable_disk_cache{false};
    bool enable_remote_cache{false};
    bool ignore_request_cache_switches{false};

    // External execution backends (TPU) keep the real KV pools in their workers while
    // the C++ engine stages peer and local-tier (Memory/Disk) transfers in host pages.
    // NormalEngine wires this hook from the py model's on_kv_cache_loaded when present;
    // StreamCacheResource submits an asynchronous import once a P2P load or local
    // Memory/Disk allocator load completes (with non-empty imported blocks) and polls
    // the returned AsyncContext from loadCacheDone() without holding scheduler/stream
    // locks or the Python GIL during the RPC. resource_pin holds real KVCacheManager
    // block references until the asynchronous import completes.
    std::function<std::shared_ptr<AsyncContext>(int64_t                                         request_id,
                                                const std::map<std::string, std::set<int32_t>>& blocks_by_tag,
                                                int64_t                                         request_deadline_ms,
                                                std::shared_ptr<void>                           resource_pin)>
            external_kv_import;

    // Symmetric TPU->host export invoked asynchronously before BlockTreeCache admits
    // completed blocks to local Memory/Disk tiers. NormalEngine wires this hook from
    // the py model's on_kv_cache_export when present; on_exported runs off the GIL
    // only on export success while resource_pin keeps physical blocks ref-pinned.
    std::function<std::shared_ptr<AsyncContext>(int64_t                                         request_id,
                                                const std::map<std::string, std::set<int32_t>>& blocks_by_tag,
                                                int64_t                                         timeout_ms,
                                                std::shared_ptr<void>                           resource_pin,
                                                std::function<void()>                           on_exported)>
            external_kv_export;

    void initCacheConfig(const KVCacheConfig& kv_cache_config);
};

}  // namespace rtp_llm
