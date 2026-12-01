#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

enum class CpPrefillSliceLayout : int8_t {
    NONE         = 0,
    PAYLOAD      = 1,
    BLOCK_STRIDE = 2,
};

struct CacheCpPolicyDesc {
    std::optional<CpBlockMappingMode>   mapping;
    std::optional<CpBlockSliceMode>     slice;
    std::optional<bool>                 scale_seq_size;
    std::optional<bool>                 align_payload;
    std::optional<CpPrefillSliceLayout> prefill_slice_layout;
};

struct CpSpecGeometry {
    uint32_t sequence_scale   = 1;
    uint32_t entry_alignment  = 1;
    uint32_t payload_divisor  = 1;
    uint32_t stride_alignment = 1;
    uint32_t stride_divisor   = 1;
};

class CpStorageGeometry {
public:
    static bool localPageRoundRobin(const ParallelismConfig& parallelism, bool explicit_page_rr) {
        const auto& cp      = parallelism.prefill_cp_config;
        const bool  sharded = parallelism.tp_size > 1
                             && (explicit_page_rr
                                 || (cp.kv_cache_sharded && (cp.is_enabled() || cp.is_prefill_enabled())
                                     && parallelism.role_type != RoleType::DECODE));
        RTP_LLM_CHECK_WITH_INFO(!sharded || cp.kv_cache_sharded,
                                "local PageRR allocation requires kv_cache_sharded transport metadata");
        return sharded;
    }

    static CpSpecGeometry resolveSpec(const std::optional<CacheCpPolicyDesc>& policy,
                                      const ParallelismConfig*                parallelism,
                                      const std::string&                      tag,
                                      int                                     cache_type) {
        CpSpecGeometry result;
        if (!policy) {
            return result;
        }
        const auto slice = policy->prefill_slice_layout.value_or(CpPrefillSliceLayout::NONE);
        if (!policy->scale_seq_size.value_or(false) && !policy->align_payload.value_or(false)
            && slice == CpPrefillSliceLayout::NONE) {
            return result;
        }
        RTP_LLM_CHECK_WITH_INFO(parallelism != nullptr,
                                "KVCacheSpecDesc tag=%s cache_type=%d requires SpecBuildContext.parallelism_config",
                                tag.c_str(),
                                cache_type);
        const auto& cp = parallelism->prefill_cp_config;
        if (!cp.kv_cache_sharded) {
            return result;
        }
        int64_t    cp_size   = 1;
        const bool prefill = parallelism->role_type == RoleType::PREFILL;
        if (prefill && parallelism->tp_size > 1) {
            cp_size = parallelism->tp_size;
        } else if (parallelism->role_type == RoleType::DECODE && cp.is_prefill_enabled()) {
            cp_size = cp.prefill_cp_size;
            RTP_LLM_CHECK_WITH_INFO(
                cp_size > 1,
                "fixed/SWA CP sharding decode requires explicit prefill_cp_size when PREFILL_CP and kv_cache_sharded are enabled");
        }
        const auto size       = std::max(uint32_t{1}, static_cast<uint32_t>(cp_size));
        result.sequence_scale = policy->scale_seq_size.value_or(false) ? size : 1;
        result.entry_alignment =
            policy->align_payload.value_or(false) || slice == CpPrefillSliceLayout::PAYLOAD ? size : 1;
        result.payload_divisor  = prefill && slice == CpPrefillSliceLayout::PAYLOAD ? size : 1;
        result.stride_alignment = slice == CpPrefillSliceLayout::BLOCK_STRIDE ? size : 1;
        result.stride_divisor   = prefill && slice == CpPrefillSliceLayout::BLOCK_STRIDE ? size : 1;
        return result;
    }
};

}  // namespace rtp_llm
