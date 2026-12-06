#include <pybind11/pybind11.h>

#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"

namespace py = pybind11;

namespace rtp_llm::test {

void validateBasicConfig(const ModelConfig& model_config) {
    ParallelismConfig parallelism_config;
    parallelism_config.tp_size = 1;
    (void)CacheConfigCreator::createWarmupConfig(model_config, parallelism_config, /*gen_num_per_cycle=*/0);
}

py::dict describeBasicConfig(const ModelConfig& model_config, int cp_size, bool prefill) {
    RTP_LLM_CHECK_WITH_INFO(cp_size > 0, "cache test CP size must be positive");
    ParallelismConfig parallelism_config;
    parallelism_config.tp_size                            = prefill ? cp_size : 1;
    parallelism_config.world_size                         = parallelism_config.tp_size;
    parallelism_config.local_world_size                   = parallelism_config.tp_size;
    parallelism_config.role_type                          = prefill ? RoleType::PREFILL : RoleType::DECODE;
    parallelism_config.prefill_cp_config.prefill_cp_size  = cp_size;
    parallelism_config.prefill_cp_config.kv_cache_sharded = cp_size > 1;
    parallelism_config.prefill_cp_config.method           = cp_size == 1 ? CPRotateMethod::DISABLED :
                                                            prefill      ? CPRotateMethod::ALL_GATHER :
                                                                           CPRotateMethod::PREFILL_CP;
    KVCacheConfig options;
    options.seq_size_per_block        = 0;
    options.kernel_seq_size_per_block = 0;
    const auto config                 = CacheConfigCreator::createConfig(model_config, parallelism_config, options);
    py::dict   groups;
    for (const auto& group : config.topology().groups()) {
        py::dict result;
        result["seq_size_per_block"]         = group.seqSizePerBlock();
        result["kernel_seq_size_per_block"]  = group.kernelSeqSizePerBlock();
        result["kernel_blocks_per_kv_block"] = group.kernelBlocksPerKvBlock();
        result["block_stride_bytes"]         = group.kvBlockStrideBytes();
        result["block_payload_bytes"]        = group.spec->block_payload_bytes();
        if (const auto opaque = std::dynamic_pointer_cast<const OpaqueKVCacheSpec>(group.spec)) {
            result["entries_per_block"]        = opaque->entriesPerBlock();
            result["entries_per_kernel_block"] = opaque->entriesPerBlock() / group.kernelBlocksPerKvBlock();
        }
        py::list layers;
        for (const auto layer_id : config.layerIdsForGroup(group.tag)) {
            layers.append(layer_id);
        }
        result["layer_ids"]        = std::move(layers);
        groups[py::str(group.tag)] = std::move(result);
    }
    return groups;
}

torch_ext::KVCache makeOffloadTestCache(bool fp8, int max_selected_rows) {
    AttentionConfigs attention;
    attention.kv_lora_rank  = 512;
    attention.rope_head_dim = 64;
    KVCacheSpecDesc desc;
    desc.tag        = "default";
    desc.cache_type = MultiHeadLatentAttention;
    desc.dtype      = fp8 ? TYPE_FP8_E4M3 : TYPE_BF16;
    SpecBuildContext context;
    context.seq_size_per_block      = 256;
    context.kernel_tokens_per_block = 128;
    context.attn_config             = &attention;
    CacheConfig config;
    config.layer_num          = 2;
    config.seq_size_per_block = 256;
    config.use_mla            = true;
    config.dtype              = desc.dtype;
    config.fromGroupedSpecs({SpecBuilder::build(desc, context)}, {{0, 1}}, {CacheGroupType::FULL}, {desc.tag});
    config.finalizeBlockNums(6, RuntimeConfig{});
    config.tiered_cache_configs.emplace(
        desc.tag,
        TieredCacheConfig{6, 2, static_cast<uint32_t>(max_selected_rows)});
    CoordinatorCacheManager manager(config);
    RTP_LLM_CHECK(manager.init());
    return torch_ext::KVCache(manager.allLayerCacheBase());
}

PYBIND11_MODULE(libcache_config_creator_py_test, m) {
    m.def("validate_basic_config", &validateBasicConfig);
    m.def("describe_basic_config",
          &describeBasicConfig,
          py::arg("model_config"),
          py::arg("cp_size") = 1,
          py::arg("prefill") = false);
    m.def("make_offload_test_cache",
          &makeOffloadTestCache,
          py::arg("fp8"),
          py::arg("max_selected_rows") = 256);
}

}  // namespace rtp_llm::test
