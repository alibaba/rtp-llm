#pragma once

#include <utility>

#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

namespace rtp_llm::test {

inline auto makeAlignedSwaTestSpecs(uint32_t cp_size) {
    KVCacheSpecDesc desc;
    desc.tag                          = "swa_kv";
    desc.cache_type                   = KVCacheSpecType::OpaqueState;
    desc.entry_dtype                  = DataType::TYPE_UINT8;
    desc.entry_elems                  = 528;
    desc.explicit_entry_count         = 136;
    desc.block_stride_bytes_alignment = 16896;  // LCM(512, 528)
    desc.cp                           = CacheCpPolicyDesc{};
    desc.cp->align_payload            = true;
    desc.cp->prefill_slice_layout     = CpPrefillSliceLayout::BLOCK_STRIDE;
    ParallelismConfig prefill;
    prefill.role_type                          = RoleType::PREFILL;
    prefill.tp_size                            = cp_size;
    prefill.prefill_cp_config.kv_cache_sharded = true;
    ParallelismConfig decode;
    decode.role_type                          = RoleType::DECODE;
    decode.prefill_cp_config.method           = CPRotateMethod::PREFILL_CP;
    decode.prefill_cp_config.kv_cache_sharded = true;
    decode.prefill_cp_config.prefill_cp_size  = cp_size;
    SpecBuildContext ctx;
    ctx.seq_size_per_block      = 128 * cp_size;
    ctx.kernel_tokens_per_block = 128;
    ctx.parallelism_config      = &prefill;
    auto prefill_spec           = FixedStateCacheSpec::build(desc, ctx);
    ctx.parallelism_config      = &decode;
    auto decode_spec            = FixedStateCacheSpec::build(desc, ctx);
    return std::make_pair(prefill_spec, decode_spec);
}

}  // namespace rtp_llm::test
