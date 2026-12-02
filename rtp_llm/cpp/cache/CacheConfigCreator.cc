#include "rtp_llm/cpp/cache/CacheConfigCreator.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <cstring>
#include <rapidjson/document.h>

#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/KVCacheSpec.h"
#include "rtp_llm/cpp/cache/KVCacheSpecDesc.h"
#include "rtp_llm/cpp/cache/MemoryEvaluationHelper.h"
#include "rtp_llm/cpp/config/RankLayout.h"
#include "rtp_llm/cpp/config/StageLayerRange.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {

namespace {

// Kernel blocks feeding a compressed (OpaqueKV) pool must be a whole number of
// 128-token units: 128 is the HCA compression unit and also FlashMLA's block
// quantum. Divisibility alone (the generic check) is not enough -- a 64-token
// kernel block passes it and then produces a partial compression unit.
constexpr uint32_t kCompressedKernelSeqSizeAlignment = 128;

int64_t configuredDecodeBatchSize(const RuntimeConfig& runtime) {
    if (runtime.use_batch_decode_scheduler) {
        return std::max(runtime.max_generate_batch_size,
                        runtime.batch_decode_scheduler_config.batch_decode_scheduler_batch_size);
    }
    return runtime.max_generate_batch_size;
}

bool blockNumFitsBudget(uint32_t block_num, size_t total_budget_bytes, const KVCacheBlockBudget& budget) {
    if (budget.explicit_pool_reserve_bytes > total_budget_bytes) {
        return false;
    }

    size_t remaining = total_budget_bytes - budget.explicit_pool_reserve_bytes;
    if (budget.paged_block_bytes > 0) {
        if (static_cast<size_t>(block_num) > remaining / budget.paged_block_bytes) {
            return false;
        }
        remaining -= static_cast<size_t>(block_num) * budget.paged_block_bytes;
    }

    return mla_cache_budget::charge(remaining, budget.swa_block_bytes, block_num)
           && mla_cache_budget::charge(remaining,
                                       budget.resident_loop_swa.bytes_per_block,
                                       budget.resident_loop_swa.sizing.blockCount(block_num));
}

void addBudgetBytes(size_t& total, size_t bytes, size_t count = 1) {
    RTP_LLM_CHECK_WITH_INFO(count == 0 || bytes <= (std::numeric_limits<size_t>::max() - total) / count,
                            "kv cache budget overflow: current=%zu bytes=%zu count=%zu",
                            total,
                            bytes,
                            count);
    total += bytes * count;
}

KVCacheBlockBudget blockBudgetForConfig(const CacheConfig& config) {
    KVCacheBlockBudget budget;
    budget.max_baseline_block_num = config.maxBaselineBlockNum();
    addBudgetBytes(budget.explicit_pool_reserve_bytes, config.linear_replay.reserve_bytes);
    for (size_t gid = 0; gid < config.topology().groups().size(); ++gid) {
        const auto& group          = config.topology().groups()[gid];
        size_t      group_bytes    = 0;
        const auto  append_segment = [&](const CacheConfig& source, const GroupBase& segment, bool main) {
            const auto   layer_ids = source.layerIdsForGroup(segment.tag);
            const size_t layer_count =
                main ? std::count_if(
                           layer_ids.begin(),
                           layer_ids.end(),
                           [&source](int id) { return id >= 0 && static_cast<uint32_t>(id) < source.layer_num; }) :
                        layer_ids.size();
            addBudgetBytes(group_bytes, segment.kvBlockStrideBytes(), layer_count);
            addBudgetBytes(group_bytes, segment.kvScaleStrideBytes(), layer_count);
        };
        // Exactly the physical segments assembled by BlockPoolConfigHelper:
        // target layers use the target Spec, draft layers use their own Specs.
        append_segment(config, group, true);
        for (const auto& sub : config.mtp_sub_configs) {
            RTP_LLM_CHECK_WITH_INFO(sub != nullptr, "MTP cache configuration is null for tag=%s", group.tag.c_str());
            RTP_LLM_CHECK_WITH_INFO(gid < sub->topology().groups().size(),
                                    "MTP cache configuration is missing group index=%zu for tag=%s",
                                    gid,
                                    group.tag.c_str());
            RTP_LLM_CHECK_WITH_INFO(sub->topology().groups()[gid].tag == group.tag,
                                    "MTP group order is inconsistent for tag=%s",
                                    group.tag.c_str());
            append_segment(*sub, sub->topology().groups()[gid], false);
        }
        const auto& policy = group.policy;
        if (group.isLoopSwaGroup() && policy.memory_placement == CacheMemoryPlacement::DEVICE
            && group.spec->type == KVCacheSpecType::MultiHeadLatentAttention) {
            if (policy.explicit_block_num > 0 && policy.charge_to_paged_budget) {
                budget.resident_loop_swa = {{policy.explicit_block_num, policy.explicit_block_num}, group_bytes};
                continue;
            }
            if (policy.explicit_block_num == 0 && config.loop_swa_pool_sizing.desired_blocks > 0) {
                budget.resident_loop_swa = {config.loop_swa_pool_sizing, group_bytes};
                continue;
            }
        }
        if (policy.explicit_block_num > 0) {
            if (policy.charge_to_paged_budget) {
                addBudgetBytes(budget.explicit_pool_reserve_bytes, group_bytes, policy.explicit_block_num);
            }
            continue;
        }
        switch (policy.group_type) {
            case CacheGroupType::FULL:
            case CacheGroupType::LINEAR:
                addBudgetBytes(budget.paged_block_bytes, group_bytes, config.blockWeight(group.tag));
                break;
            case CacheGroupType::SWA:
                addBudgetBytes(budget.swa_block_bytes, group_bytes, config.blockWeight(group.tag));
                break;
        }
    }
    return budget;
}

void resolvePoolBlockWeights(CacheConfig& config, const std::string& json, int64_t pp_size) {
    if (json.empty()) {
        return;
    }
    rapidjson::Document document;
    document.Parse<rapidjson::kParseValidateEncodingFlag>(json.data(), json.size());
    RTP_LLM_CHECK_WITH_INFO(json.find('\0') == std::string::npos && !document.HasParseError() && document.IsObject(),
                            "KV_CACHE_POOL_BLOCK_WEIGHTS must be a JSON object of pool tags to positive integers");
    std::map<std::string, uint32_t> weights;
    for (auto it = document.MemberBegin(); it != document.MemberEnd(); ++it) {
        const std::string tag(it->name.GetString(), it->name.GetStringLength());
        RTP_LLM_CHECK_WITH_INFO(it->value.IsUint64() && it->value.GetUint64() > 0
                                    && it->value.GetUint64() <= std::numeric_limits<int32_t>::max(),
                                "KV_CACHE_POOL_BLOCK_WEIGHTS pool '%s' must have a positive int32 integer weight",
                                tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(weights.emplace(tag, static_cast<uint32_t>(it->value.GetUint64())).second,
                                "KV_CACHE_POOL_BLOCK_WEIGHTS has duplicate pool '%s'",
                                tag.c_str());
        const auto group = std::find_if(config.groups().begin(),
                                        config.groups().end(),
                                        [&](const GroupBase& candidate) { return candidate.tag == tag; });
        if (group == config.groups().end()) {
            /** PP accepts weight entries for pools outside the configured model. */
            RTP_LLM_CHECK_WITH_INFO(pp_size > 1,
                                    "KV_CACHE_POOL_BLOCK_WEIGHTS has unknown pool '%s' in merged target/draft topology",
                                    tag.c_str());
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(group->policy.memory_placement == CacheMemoryPlacement::DEVICE,
                                "KV_CACHE_POOL_BLOCK_WEIGHTS pool '%s' must be DEVICE resident",
                                tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group->policy.explicit_block_num == 0,
                                "KV_CACHE_POOL_BLOCK_WEIGHTS pool '%s' conflicts with explicit_block_num=%u",
                                tag.c_str(),
                                group->policy.explicit_block_num);
    }
    config.pool_block_weights = std::move(weights);
    // Children have the merged logical topology, including empty target-only
    // groups. Their physical views must publish the same pool capacities.
    for (auto& sub : config.mtp_sub_configs) {
        RTP_LLM_CHECK_WITH_INFO(sub != nullptr, "MTP cache configuration is null while resolving pool weights");
        sub->pool_block_weights = config.pool_block_weights;
    }
}

std::pair<uint32_t, uint32_t> resolveSeqSizes(const ModelConfig& model_config, const KVCacheConfig& kv_cache_config) {
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.seq_size_per_block >= 0 && kv_cache_config.kernel_seq_size_per_block >= 0,
                            "cache block spans must be non-negative before resolution");
    const auto& attention = model_config.attn_config;
    RTP_LLM_CHECK_WITH_INFO(attention.tokens_per_block <= std::numeric_limits<uint32_t>::max()
                                && attention.kernel_tokens_per_block <= std::numeric_limits<uint32_t>::max(),
                            "model cache block spans exceed uint32 range");
    // Model construction has already applied CLI values and model-specific defaults.
    // Raw KVCacheConfig is a fallback for callers without resolved model geometry.
    // This is the base cache-key span (tokens/key block), before per-group projection.
    const auto physical_tokens_per_block = static_cast<uint32_t>(
        attention.tokens_per_block > 0 ? attention.tokens_per_block : kv_cache_config.seq_size_per_block);
    const auto kernel_tokens_per_block = static_cast<uint32_t>(
        attention.kernel_tokens_per_block > 0         ? attention.kernel_tokens_per_block :
        kv_cache_config.kernel_seq_size_per_block > 0 ? kv_cache_config.kernel_seq_size_per_block :
                                                        physical_tokens_per_block);
    RTP_LLM_CHECK_WITH_INFO(physical_tokens_per_block > 0, "cache-key span in tokens must be > 0");
    RTP_LLM_CHECK_WITH_INFO(kernel_tokens_per_block > 0, "cache kernel_seq_size_per_block must be > 0");
    RTP_LLM_CHECK_WITH_INFO(physical_tokens_per_block >= kernel_tokens_per_block
                                && physical_tokens_per_block % kernel_tokens_per_block == 0,
                            "cache seq_size_per_block=%u must be >= kernel_seq_size_per_block=%u and divisible by it",
                            physical_tokens_per_block,
                            kernel_tokens_per_block);
    return {physical_tokens_per_block, kernel_tokens_per_block};
}

void validateAttentionMetadata(const ModelConfig& model_config) {
    const auto& types = model_config.hybrid_attention_config.hybrid_attention_types;
    // Linear model weight loading also needs metadata for FULL-only MTP layers.
    if (types.empty() && model_config.linear_attention_config.linear_num_value_heads == 0) {
        for (const auto& descs : model_config.kv_cache_spec_descs) {
            for (const auto& desc : descs) {
                RTP_LLM_CHECK_WITH_INFO(
                    desc.cache_type != KVCacheSpecType::LinearAttention,
                    "linear attention cache requires attention metadata and linear model dimensions");
            }
        }
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(types.size() == static_cast<size_t>(model_config.num_layers),
                            "hybrid_attention_types size %zu != num_layers %ld",
                            types.size(),
                            model_config.num_layers);
    for (size_t layer_id = 0; layer_id < types.size(); ++layer_id) {
        const bool  expects_linear = types[layer_id] == HybridAttentionType::LINEAR;
        const auto& descs          = model_config.kv_cache_spec_descs[layer_id];
        const bool  is_linear      = std::any_of(descs.begin(), descs.end(), [](const KVCacheSpecDesc& desc) {
            return desc.cache_type == KVCacheSpecType::LinearAttention;
        });
        RTP_LLM_CHECK_WITH_INFO(expects_linear == is_linear,
                                "hybrid layer %zu attention type does not match cache descriptor type",
                                layer_id);
    }
}

SpecBuildContext makeSpecBuildContext(const ModelConfig&       model_config,
                                      const ParallelismConfig& parallelism_config,
                                      uint32_t                 seq_size_per_block,
                                      uint32_t                 kernel_tokens_per_block,
                                      int                      gen_num_per_cycle) {
    RTP_LLM_CHECK_WITH_INFO(
        gen_num_per_cycle >= 0, "cache config requires non-negative gen_num_per_cycle, got %d", gen_num_per_cycle);
    SpecBuildContext ctx;
    ctx.dtype                   = MemoryEvaluationHelper::getDataTypeForCache(model_config);
    ctx.seq_size_per_block      = seq_size_per_block;
    ctx.kernel_tokens_per_block = kernel_tokens_per_block;
    ctx.attn_config             = &model_config.attn_config;
    ctx.linear_attention_config = &model_config.linear_attention_config;
    ctx.parallelism_config      = &parallelism_config;
    ctx.gen_num_per_cycle       = static_cast<uint32_t>(gen_num_per_cycle);
    return ctx;
}

void validateDescs(const ModelConfig& model_config, uint32_t kernel_tokens_per_block) {
    RTP_LLM_CHECK_WITH_INFO(model_config.num_layers > 0 && model_config.num_layers <= std::numeric_limits<int>::max(),
                            "cache config requires a positive layer count within int range");
    RTP_LLM_CHECK_WITH_INFO(model_config.kv_cache_spec_descs.size() == static_cast<size_t>(model_config.num_layers),
                            "cache config requires layer-wise kv_cache_spec_descs for every layer, got %zu/%ld",
                            model_config.kv_cache_spec_descs.size(),
                            model_config.num_layers);
    for (int64_t layer_id = 0; layer_id < model_config.num_layers; ++layer_id) {
        const auto& descs = model_config.kv_cache_spec_descs[static_cast<size_t>(layer_id)];
        RTP_LLM_CHECK_WITH_INFO(!descs.empty(), "cache config layer %ld has no descs", layer_id);
        for (const auto& desc : descs) {
            if (desc.entry_count_mode == OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED) {
                RTP_LLM_CHECK_WITH_INFO(desc.compression_ratio > 0,
                                        "desc tag=%s has invalid compression_ratio=%u",
                                        desc.tag.c_str(),
                                        desc.compression_ratio);
                RTP_LLM_CHECK_WITH_INFO(kernel_tokens_per_block % desc.compression_ratio == 0,
                                        "desc tag=%s compression_ratio=%u must divide kernel block %u",
                                        desc.tag.c_str(),
                                        desc.compression_ratio,
                                        kernel_tokens_per_block);
                if (desc.compression_ratio > 1) {
                    RTP_LLM_CHECK_WITH_INFO(
                        kernel_tokens_per_block >= kCompressedKernelSeqSizeAlignment
                            && kernel_tokens_per_block % kCompressedKernelSeqSizeAlignment == 0,
                        "desc tag=%s kernel_seq_size_per_block=%u must be a positive multiple of alignment=%u",
                        desc.tag.c_str(),
                        kernel_tokens_per_block,
                        kCompressedKernelSeqSizeAlignment);
                }
            }
            if (desc.entry_count_mode == OpaqueBlockEntryCountMode::STATE_RING) {
                RTP_LLM_CHECK_WITH_INFO(desc.compression_ratio > 0,
                                        "state ring desc tag=%s requires positive compression_ratio",
                                        desc.tag.c_str());
            }
        }
    }
}

CacheGroupPolicy makeGroupPolicy(const KVCacheSpecDesc& desc, int sliding_window) {
    auto policy = SpecBuilder::groupPolicy(desc);
    checkGroupResidencyBudget(policy, desc.tag);
    if (policy.group_type == CacheGroupType::SWA) {
        RTP_LLM_CHECK_WITH_INFO(
            sliding_window >= 0, "SWA tag=%s has negative sliding window=%d", desc.tag.c_str(), sliding_window);
        policy.sliding_window_size = sliding_window;
    }
    return policy;
}

void populateGroups(CacheConfig&            config,
                    const ModelConfig&      model_config,
                    const SpecBuildContext& ctx,
                    const StageLayerRange&  range) {
    const auto&                   layer_descs = model_config.kv_cache_spec_descs;
    std::map<std::string, size_t> group_ids;
    std::vector<GroupBase>        groups;
    std::vector<LayerBase>        layers;
    layers.reserve(range.size);
    for (size_t layer_id = 0; layer_id < layer_descs.size(); ++layer_id) {
        const bool is_local = layer_id >= range.begin && layer_id < range.end();
        if (is_local) {
            layers.push_back({static_cast<int>(layer_id - range.begin), {}});
        }
        for (const auto& desc : layer_descs[layer_id]) {
            const auto spec     = SpecBuilder::build(desc, ctx);
            const auto policy   = makeGroupPolicy(desc, model_config.attn_config.sliding_window);
            auto [it, inserted] = group_ids.try_emplace(desc.tag, groups.size());
            if (inserted) {
                groups.push_back({desc.tag, spec, policy});
            } else {
                const auto& group = groups[it->second];
                RTP_LLM_CHECK_WITH_INFO(group.spec->fingerprint() == spec->fingerprint(),
                                        "cache tag=%s has multiple physical prototypes",
                                        desc.tag.c_str());
                RTP_LLM_CHECK_WITH_INFO(CacheConfig::samePolicy(group.policy, policy),
                                        "cache tag=%s has inconsistent policy",
                                        desc.tag.c_str());
            }
            if (is_local) {
                layers.back().group_tags.push_back(desc.tag);
            }
        }
    }
    config.setTopology(std::move(groups), std::move(layers));
}

CacheConfig createConfigFromDescs(const ModelConfig&       model_config,
                                  const ParallelismConfig& parallelism_config,
                                  const KVCacheConfig&     kv_cache_config,
                                  int                      gen_num_per_cycle,
                                  const StageLayerRange&   range) {
    const auto [seq_size, kernel_seq_size] = resolveSeqSizes(model_config, kv_cache_config);
    validateDescs(model_config, kernel_seq_size);
    validateAttentionMetadata(model_config);
    const auto ctx =
        makeSpecBuildContext(model_config, parallelism_config, seq_size, kernel_seq_size, gen_num_per_cycle);
    CacheConfig config;
    config.dtype                   = ctx.dtype;
    config.layer_num               = range.size;
    config.global_layer_begin      = range.begin;
    config.cache_min_replay_tokens = std::max(1, model_config.cache_min_replay_tokens);
    config.cache_key_hash_seed     = model_config.effectiveCacheKeyHashSeed();

    const auto& cp                = parallelism_config.prefill_cp_config;
    config.local_kv_cache_sharded = parallelism_config.tp_size > 1
                                    && (model_config.use_page_rr_kv_cache
                                        || (cp.kv_cache_sharded && (cp.is_enabled() || cp.is_prefill_enabled())
                                            && parallelism_config.role_type != RoleType::DECODE));
    RTP_LLM_CHECK_WITH_INFO(!config.local_kv_cache_sharded || cp.kv_cache_sharded,
                            "local PageRR allocation requires kv_cache_sharded transport metadata");

    config.seq_size_per_block = seq_size;
    config.use_mla            = model_config.attn_config.use_mla;
    config.is_sparse          = model_config.attn_config.is_sparse;
    populateGroups(config, model_config, ctx, range);
    if (config.local_kv_cache_sharded && parallelism_config.role_type != RoleType::DECODE
        && std::any_of(
            config.groups().begin(), config.groups().end(), [](const auto& group) { return group.isLoopSwaGroup(); })) {
        // The P/D transport supplies only the live attention tail.
        config.loop_swa_prefix_cp_size = static_cast<size_t>(parallelism_config.tp_size);
    }
    for (const auto& group : config.topology().groups()) {
        const bool opaque =
            group.spec->type == KVCacheSpecType::OpaqueKV || group.spec->type == KVCacheSpecType::OpaqueState;
        /** The first decode allocation decides reuse for all cache groups in the request. */
        config.disable_decode_first_malloc_device_reuse |= opaque;
        if (config.layerIdsForGroup(group.tag).empty()) {
            continue;
        }
        config.use_typed_cache_regions |= opaque;
        config.use_opaque_kv_cache_store |= opaque;
        config.is_sparse |= group.spec->type == KVCacheSpecType::OpaqueKV;
    }
    return config;
}

}  // namespace

uint32_t maxKVCacheBlockNumForBudget(size_t total_budget_bytes, const KVCacheBlockBudget& budget) {
    if (budget.paged_block_bytes == 0 && budget.swa_block_bytes == 0) {
        return blockNumFitsBudget(1, total_budget_bytes, budget) ? 1u : 0u;
    }

    uint32_t low  = 0;
    uint32_t high = budget.max_baseline_block_num;
    while (low < high) {
        const uint32_t mid = low + static_cast<uint32_t>((static_cast<uint64_t>(high) - low + 1) / 2);
        if (blockNumFitsBudget(mid, total_budget_bytes, budget)) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    return low;
}

CacheConfig CacheConfigCreator::createBasicConfig(const ModelConfig&       model_config,
                                                  const ParallelismConfig& parallelism_config,
                                                  const KVCacheConfig&     kv_cache_config,
                                                  int                      gen_num_per_cycle,
                                                  const StageLayerRange&   range) {
    auto config = createConfigFromDescs(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle, range);
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.reuse_cache_tail_blocks > 0, "reuse_cache_tail_blocks must be positive");
    config.reuse_cache_tail_blocks = kv_cache_config.reuse_cache_tail_blocks;
    {
        auto groups = config.topology().groups();
        for (auto& group : groups) {
            const uint32_t override_blocks =
                group.policy.group_type == CacheGroupType::LINEAR ? kv_cache_config.linear_pool_blocks :
                group.policy.group_type == CacheGroupType::SWA    ? kv_cache_config.swa_pool_blocks :
                                                                    0;
            RTP_LLM_CHECK_WITH_INFO(override_blocks != 1
                                        && override_blocks <= static_cast<uint32_t>(std::numeric_limits<int>::max()),
                                    "pool blocks for tag=%s must be 0 or in [2, INT_MAX]",
                                    group.tag.c_str());
            if (override_blocks > 0 && group.policy.explicit_block_num == 0) {
                group.policy.explicit_block_num     = override_blocks;
                group.policy.charge_to_paged_budget = group.policy.memory_placement == CacheMemoryPlacement::DEVICE;
            }
        }
        config.setTopology(std::move(groups), config.topology().layers());
    }
    if (!kv_cache_config.enable_linear_cache_reclaim) {
        return config;
    }
    const auto& groups     = config.topology().groups();
    const bool  has_linear = std::any_of(groups.begin(), groups.end(), [](const GroupBase& group) {
        return group.policy.group_type == CacheGroupType::LINEAR;
    });
    // Target and draft models share KVCacheConfig. A FULL-only draft has no
    // recurrent state to reclaim and must not inherit the target capability.
    if (!has_linear) {
        return config;
    }
    RTP_LLM_CHECK_WITH_INFO(model_config.linear_attention_config.supports_history_state_reclaim,
                            "enable_linear_cache_reclaim requires model supports_history_state_reclaim");
    for (const auto& group : groups) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            RTP_LLM_CHECK_WITH_INFO(
                group.cacheKeyTokenStride() == config.seq_size_per_block,
                "enable_linear_cache_reclaim requires LINEAR cache-key span to match the base span: "
                "tag=%s group_span=%zu base_span=%zu",
                group.tag.c_str(),
                group.cacheKeyTokenStride(),
                config.seq_size_per_block);
        }
    }
    RTP_LLM_CHECK_WITH_INFO(!parallelism_config.prefill_cp_config.kv_cache_sharded,
                            "enable_linear_cache_reclaim does not support CP-sharded KV cache");
    config.enable_linear_cache_reclaim = true;
    return config;
}

CacheConfig CacheConfigCreator::createWarmupConfig(const ModelConfig&       model_config,
                                                   const ParallelismConfig& parallelism_config,
                                                   int                      gen_num_per_cycle) {
    KVCacheConfig options;
    options.seq_size_per_block        = 0;
    options.kernel_seq_size_per_block = 0;
    return createWarmupConfig(model_config, parallelism_config, options, gen_num_per_cycle);
}

CacheConfig CacheConfigCreator::createMainModelCacheConfig(const ModelConfig&       model_config,
                                                           const ParallelismConfig& parallelism_config,
                                                           const KVCacheConfig&     kv_cache_config,
                                                           int                      gen_num_per_cycle) {
    const auto range = stageLayerRange(parallelism_config, parallelism_config.pp_rank, model_config.num_layers);
    return createBasicConfig(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle, range);
}

CacheConfig CacheConfigCreator::createWarmupConfig(const ModelConfig&       model_config,
                                                   const ParallelismConfig& parallelism_config,
                                                   const KVCacheConfig&     kv_cache_config,
                                                   int                      gen_num_per_cycle) {
    auto config = createMainModelCacheConfig(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle);
    // NormalEngine creates this scratch cache with a single-rank allocator.
    // Keep the production byte geometry, but do not require its CP prefix
    // checkpoints: warmup fake streams never publish or restore those snapshots.
    config.loop_swa_prefix_cp_size = 1;
    config.finalizeBlockNums(2, RuntimeConfig{});
    auto groups = config.topology().groups();
    for (auto& group : groups) {
        group.block_num = 2;
    }
    config.setTopology(std::move(groups), config.topology().layers());
    return config;
}

CacheConfig CacheConfigCreator::createConfig(const ModelConfig&                               model_config,
                                             const ParallelismConfig&                         parallelism_config,
                                             const KVCacheConfig&                             kv_cache_config,
                                             const std::optional<SpeculativeExecutionConfig>& sp_config,
                                             const ModelConfig*                               draft_model_config,
                                             bool                                             is_mtp,
                                             bool                                             is_eagle) {
    RTP_LLM_CHECK_WITH_INFO(draft_model_config == nullptr || sp_config.has_value(),
                            "draft cache configuration requires speculative execution configuration");
    RTP_LLM_CHECK_WITH_INFO(
        draft_model_config == nullptr
            || (sp_config->gen_num_per_cycle >= 0 && sp_config->gen_num_per_cycle <= std::numeric_limits<int>::max()),
        "draft proposal token count must fit a non-negative int");
    const int gen_num_per_cycle = draft_model_config != nullptr ? sp_config->gen_num_per_cycle : 0;
    auto      config = createMainModelCacheConfig(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle);
    if (draft_model_config != nullptr) {
        const auto layout = RankLayout::fromParallelismConfig(parallelism_config);
        RTP_LLM_CHECK_WITH_INFO(layout.isLastStage(), "draft cache configuration is only valid on the last PP stage");
        const StageLayerRange draft_range{0, static_cast<uint32_t>(draft_model_config->num_layers)};
        auto                  draft =
            createBasicConfig(*draft_model_config, parallelism_config, kv_cache_config, gen_num_per_cycle, draft_range);
        // DSpARK/DFlash are single multi-layer block-draft models; gamma is
        // the proposal width, not a count of independent one-layer modules.
        int num_mtp_modules = is_mtp && !is_eagle && !isBlockDraftType(sp_config->type) ? gen_num_per_cycle : 1;
        RTP_LLM_CHECK_WITH_INFO(num_mtp_modules > 0, "draft cache configuration requires at least one module");
        config.mtp_sub_configs.reserve(static_cast<size_t>(num_mtp_modules));
        for (int module = 0; module < num_mtp_modules; ++module) {
            config.mtp_sub_configs.push_back(config.mergeMTPModule(draft, module, config.layer_num));
        }
    }
    resolvePoolBlockWeights(config, kv_cache_config.kv_cache_pool_block_weights, parallelism_config.pp_size);
    return config;
}

void CacheConfigCreator::configureLinearReplay(CacheConfig&                                     config,
                                               const ModelConfig&                               model_config,
                                               const ParallelismConfig&                         parallelism_config,
                                               const RuntimeConfig&                             runtime_config,
                                               const std::optional<SpeculativeExecutionConfig>& sp_config,
                                               bool                                             is_mtp) {
    if (!runtime_config.enable_linear_replay || !is_mtp || parallelism_config.pp_size > 1
        || parallelism_config.role_type == RoleType::PREFILL || !sp_config || sp_config->gen_num_per_cycle <= 0
        || (sp_config->type != SP_TYPE_MTP && sp_config->type != SP_TYPE_EAGLE && sp_config->type != SP_TYPE_EAGLE3)) {
        return;
    }
    std::vector<int> group_ids;
    size_t           layer_count = 0;
    for (size_t group_id = 0; group_id < config.groups().size(); ++group_id) {
        const auto& group = config.groups()[group_id];
        if (group.policy.group_type != CacheGroupType::LINEAR
            || group.policy.memory_placement != CacheMemoryPlacement::DEVICE) {
            continue;
        }
        const auto layers        = config.layerIdsForGroup(group.tag);
        const auto target_layers = std::count_if(layers.begin(), layers.end(), [&](int layer) {
            return layer >= 0 && static_cast<uint32_t>(layer) < config.layer_num;
        });
        if (target_layers > 0) {
            group_ids.push_back(static_cast<int>(group_id));
            layer_count += static_cast<size_t>(target_layers);
        }
    }
    if (group_ids.empty()) {
        return;
    }
#if !USING_CUDA || USE_PPU
    // Replay kernels are CUDA-only; retain the normal LINEAR cache path elsewhere.
    return;
#endif
    const int64_t slot_count = configuredDecodeBatchSize(runtime_config);
    RTP_LLM_CHECK_WITH_INFO(slot_count > 0 && slot_count <= std::numeric_limits<int>::max(),
                            "LINEAR replay requires a positive slot count fitting int");
    RTP_LLM_CHECK_WITH_INFO(sp_config->gen_num_per_cycle < std::numeric_limits<int>::max(),
                            "LINEAR replay verify width overflows int");
    const auto& linear = model_config.linear_attention_config;
    const auto  tp     = std::max<int64_t>(1, parallelism_config.get_attn_tp_size());
    RTP_LLM_CHECK_WITH_INFO(linear.linear_num_key_heads > 0 && linear.linear_num_value_heads > 0
                                && linear.linear_num_key_heads % tp == 0 && linear.linear_num_value_heads % tp == 0,
                            "LINEAR replay requires head counts divisible by attention TP");
    RTP_LLM_CHECK_WITH_INFO(linear.linear_conv_kernel_dim > 1, "LINEAR replay requires convolution history");
    config.linear_replay = LinearReplayPlan::create(std::move(group_ids),
                                                    slot_count,
                                                    sp_config->gen_num_per_cycle + 1,
                                                    {linear.linear_num_key_heads / tp, linear.linear_key_head_dim},
                                                    {linear.linear_num_value_heads / tp, linear.linear_value_head_dim},
                                                    linear.replay_vector_gate,
                                                    linear.conv_state_dtype,
                                                    layer_count);
}

void CacheConfigCreator::configureLoopSwaPool(CacheConfig&         config,
                                              const ModelConfig&   model_config,
                                              const RuntimeConfig& runtime_config,
                                              const KVCacheConfig& kv_cache_config,
                                              RoleType             role,
                                              int                  configured_rpc_concurrency,
                                              int                  reserve_step,
                                              bool                 prewarm_system_prompts) {
    const auto& groups = config.groups();
    const auto  loop =
        std::find_if(groups.begin(), groups.end(), [](const auto& group) { return group.isLoopSwaGroup(); });
    if (loop == groups.end() || loop->policy.explicit_block_num > 0
        || config.pool_block_weights.count(loop->tag) != 0) {
        return;
    }
    const auto& group = *loop;
    RTP_LLM_CHECK_WITH_INFO(group.policy.memory_placement == CacheMemoryPlacement::DEVICE
                                && group.spec->type == KVCacheSpecType::MultiHeadLatentAttention,
                            "GLM5.4 loop SWA requires a device MLA pool");
    RTP_LLM_CHECK_WITH_INFO(model_config.max_seq_len > 0 && model_config.max_seq_len <= std::numeric_limits<int>::max()
                                && reserve_step >= 0,
                            "GLM5.4 loop SWA requires an int32 sequence length and nonnegative reserve step");
    const size_t  max_blocks = std::numeric_limits<int32_t>::max() / group.kernelBlocksPerKvBlock();
    const int64_t reserve_ratio =
        group.policy.reservable ? std::max<int64_t>(0, kv_cache_config.reserve_block_ratio) : 0;
    RTP_LLM_CHECK_WITH_INFO(max_blocks >= 2 && reserve_ratio < 100,
                            "GLM5.4 Loop SWA must have room for block zero and a usable block after reservations");
    const size_t usable_percent = 100 - reserve_ratio;
    const size_t usable_limit   = (static_cast<uint64_t>(max_blocks) - 1) * usable_percent / 100;
    const auto   ceil_pages     = [&](size_t tokens) {
        const size_t page_size = group.seqSizePerBlock();
        return tokens / page_size + (tokens % page_size != 0);
    };
    const auto&  fifo            = runtime_config.fifo_scheduler_config;
    const auto   max_prompt      = static_cast<int>(model_config.max_seq_len);
    const size_t active_tail     = std::max<size_t>(1, group.policy.active_tail_blocks);
    const size_t configured_tail = kv_cache_config.reuse_cache ? config.reuseTailBlocksForGroup(group) : active_tail;
    const size_t snapshot_pages  = config.loopSwaPrefixPageCount(group);
    const size_t reuse_tail      = std::min(std::max(active_tail, configured_tail), ceil_pages(max_prompt));
    const auto   chunk           = static_cast<int>(std::clamp<int64_t>(fifo.prefill_chunk_size, 0, max_prompt));
    const auto   prefill_blocks  = [&](int prompt, int chunk_tokens) {
        const auto prompt_pages = ceil_pages(prompt);
        const auto tail         = std::min(reuse_tail, prompt_pages);
        const auto ring         = group.chunkCacheBlockCount(
            prompt, chunk_tokens, kv_cache_config.reuse_cache, reserve_step, config.reuseTailBlocksForGroup(group));
        // Prefix pages loaded before the ring can remain held. Detachment may
        // briefly require private copies while an asynchronous reader owns them.
        const auto loaded_tail =
            kv_cache_config.reuse_cache ? (snapshot_pages == 0 ? tail : std::min(tail, snapshot_pages)) : 0;
        // Local HOST/DISK fallbacks and a compatible remote match can pin
        // distinct checkpoints at once. Their pages remain live while the
        // final checkpoint is loaded or detached for a writable ring.
        const size_t lower_tiers = size_t(kv_cache_config.enable_memory_cache)
                                   + size_t(kv_cache_config.enable_disk_cache)
                                   + size_t(kv_cache_config.enable_remote_cache && snapshot_pages == 1);
        const size_t extra_snapshots = snapshot_pages > 0 && lower_tiers > 1 ? lower_tiers - 1 : 0;
        const size_t chunked_bound =
            std::min(prompt_pages, std::max(tail, ring) + loaded_tail) + loaded_tail * (1 + extra_snapshots);
        if (role == RoleType::PREFILL && snapshot_pages > 0 && lower_tiers > 0) {
            // A failed lower-tier load may fall back to an earlier device
            // checkpoint. Whole-prefill replay has no cyclic ring: detach can
            // clone each later checkpoint before releasing its original pages.
            const size_t whole_fallback =
                std::min(prompt_pages, tail + (lower_tiers + 1) * loaded_tail) + lower_tiers * loaded_tail;
            return std::max(chunked_bound, whole_fallback);
        }
        return chunked_bound;
    };

    // Decode temporarily needs new slots before old-window reclamation, and
    // removeSkippedBlocks retains reserve_step logical slots beyond the window.
    const size_t decode_growth = ceil_pages(static_cast<size_t>(reserve_step) + group.seqSizePerBlock());
    const size_t decode_tail =
        kv_cache_config.reuse_cache ?
            std::max(active_tail, static_cast<size_t>(config.loopSwaCheckpointTailBlocks(group))) :
            active_tail;
    const size_t decode_frontier = decode_tail + reserve_step + decode_growth + 1;
    const size_t stream_prefill  = prefill_blocks(max_prompt, role == RoleType::DECODE ? 0 : chunk);
    const size_t per_stream =
        role == RoleType::PREFILL ? stream_prefill : std::max(stream_prefill + decode_growth + 1, decode_frontier);

    // Direct system prompt execution enables this bounded window even when
    // the regular request scheduler has chunking disabled.
    const auto resident_chunk =
        chunk > 0 ? chunk :
                    static_cast<int>(std::min<int64_t>(
                        max_prompt, std::max<int64_t>(kLoopDefaultPrefillChunkTokens, config.seq_size_per_block)));
    const bool prefix_tree_eligible =
        !config.local_kv_cache_sharded || CPSlotMapper::supportsShardedPrefixReuse(config);
    size_t resident_blocks = 0;
    if (prewarm_system_prompts && prefix_tree_eligible) {
        for (const auto& [task, tokens] : kv_cache_config.multi_task_prompt_tokens) {
            (void)task;
            const auto prompt = static_cast<int>(std::min<size_t>(tokens.size(), max_prompt));
            // Prepared system prompts retain all physical pages, including their
            // chunk banks, while later tasks are built and during normal serving.
            const auto blocks = prefill_blocks(prompt, resident_chunk);
            RTP_LLM_CHECK_WITH_INFO(blocks <= usable_limit - resident_blocks,
                                    "GLM5.4 resident system prompt SWA pool exceeds int32 block capacity");
            resident_blocks += blocks;
        }
    }
    RTP_LLM_CHECK_WITH_INFO(per_stream > 0 && per_stream <= usable_limit - resident_blocks,
                            "GLM5.4 minimum Loop SWA pool exceeds int32 block capacity");
    const auto concurrency    = static_cast<size_t>(std::max<int64_t>({1,
                                                                       configured_rpc_concurrency,
                                                                       configuredDecodeBatchSize(runtime_config),
                                                                       fifo.max_context_batch_size,
                                                                       fifo.max_inited_kv_cache_streams}));
    const auto minimum_usable = resident_blocks + per_stream;
    // Keep an evictable previous prefix when the budget and requested
    // concurrency permit. Admission still backpressures on actual occupancy.
    const auto spare_prefix = kv_cache_config.reuse_cache && prefix_tree_eligible ?
                                  std::min(snapshot_pages == 0 ? reuse_tail : std::min(reuse_tail, snapshot_pages),
                                           usable_limit - minimum_usable) :
                                  0;
    const auto base         = resident_blocks + spare_prefix;
    const auto desired_usable =
        concurrency > (usable_limit - base) / per_stream ? usable_limit : base + concurrency * per_stream;
    // Keep the existing per-pool admission reserve on top of the necessary
    // working set. Block zero does not contribute usable capacity.
    const auto physical_blocks = [usable_percent](size_t usable) {
        return static_cast<uint32_t>(1 + (static_cast<uint64_t>(usable) * 100 + usable_percent - 1) / usable_percent);
    };
    const auto minimum          = physical_blocks(minimum_usable);
    const auto desired          = physical_blocks(desired_usable);
    config.loop_swa_pool_sizing = {minimum, desired};
    RTP_LLM_LOG_INFO("GLM5.4 Loop SWA pool: minimum=%u desired=%u resident=%zu per_stream=%zu concurrency=%zu",
                     minimum,
                     desired,
                     resident_blocks,
                     per_stream,
                     concurrency);
}

MlaHostCachePlan CacheConfigCreator::planMlaHostCache(const CacheConfig&                 config,
                                                      const ModelConfig&                 model_config,
                                                      const RuntimeConfig&               runtime_config,
                                                      const KVCacheConfig&               kv_cache_config,
                                                      const ParallelismConfig&           parallelism_config,
                                                      const std::optional<WarmUpResult>& warm_up_result,
                                                      const std::optional<SpeculativeExecutionConfig>& sp_config,
                                                      bool               prefill_cuda_graph_requested,
                                                      const ModelConfig* draft_model_config) {
    const bool prefill           = parallelism_config.role_type == RoleType::PREFILL;
    const bool explicit_prefill  = prefill && kv_cache_config.dsa_prefill_layout == 1;
    const bool requested_prefill = prefill && kv_cache_config.dsa_prefill_layout != 0
                                   && (explicit_prefill || kv_cache_config.memory_cache_size_mb > 0);
    const bool requested_decode = kv_cache_config.dsa_mla_host_cache_mb > 0;
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.dsa_mla_host_cache_mb >= 0,
                            "GLM5 decode host KV capacity must be nonnegative");
    if (!requested_prefill && !requested_decode) {
        return {};
    }

    const bool  explicit_request = explicit_prefill || requested_decode;
    const auto& groups           = config.groups();
    const auto  mla =
        std::find_if(groups.begin(), groups.end(), [](const GroupBase& group) { return group.tag == "default"; });
    const bool has_indexer =
        std::any_of(groups.begin(), groups.end(), [](const GroupBase& group) { return group.tag == "indexer_kv"; });
#if USING_CUDA && !defined(USE_PPU)
    constexpr bool cuda_host_backing_supported = true;
#else
    constexpr bool cuda_host_backing_supported = false;
#endif
    const bool compatible =
        cuda_host_backing_supported && model_config.model_type == "glm_5" && config.use_mla && config.is_sparse
        && has_indexer && mla != groups.end() && mla->kvScaleStrideBytes() == 0 && mla->seqSizePerBlock() > 0
        && config.blockWeight("default") == 1 && parallelism_config.pp_size == 1 && !kv_cache_config.enable_disk_cache
        && !kv_cache_config.enable_remote_cache
        && (!requested_prefill
            || (!prefill_cuda_graph_requested && kv_cache_config.memory_cache_size_mb > 0 && config.layer_num > 1))
        && (!requested_decode
            || (parallelism_config.role_type == RoleType::DECODE && !kv_cache_config.enable_memory_cache));
    if (!compatible) {
        RTP_LLM_CHECK_WITH_INFO(!explicit_request,
                                "GLM5 host MLA requires tagged CUDA MLA, PP1 and no disk or remote cache; "
                                "use eager prefill or decode without a secondary memory cache");
        return {};
    }

    const auto budget            = blockBudgetForConfig(config);
    const bool resident_loop_swa = std::all_of(groups.begin(), groups.end(), [](const GroupBase& group) {
        return group.policy.group_type != CacheGroupType::SWA
               || (group.tag == "loop_swa_kv" && group.policy.memory_placement == CacheMemoryPlacement::DEVICE
                   && group.spec->type == KVCacheSpecType::MultiHeadLatentAttention);
    });
    if (budget.explicit_pool_reserve_bytes != 0 || (budget.swa_block_bytes != 0 && !resident_loop_swa)) {
        RTP_LLM_CHECK_WITH_INFO(
            !explicit_request,
            "GLM5 host MLA requires no fixed device reservations and only supports resident loop SWA");
        return {};
    }
    const size_t page_tokens = mla->seqSizePerBlock();
    const auto   max_blocks  = static_cast<uint32_t>(
        std::min<size_t>(budget.max_baseline_block_num, std::numeric_limits<int32_t>::max() / page_tokens));
    const auto logical_limit = kv_cache_config.test_block_num > 0 ?
                                   std::min(max_blocks, static_cast<uint32_t>(kv_cache_config.test_block_num)) :
                                   max_blocks;
    size_t     device_bytes  = 0;
    if (kv_cache_config.test_block_num > 0) {
        addBudgetBytes(device_bytes, budget.paged_block_bytes, kv_cache_config.test_block_num);
        addBudgetBytes(device_bytes, budget.swa_block_bytes, kv_cache_config.test_block_num);
        addBudgetBytes(device_bytes,
                       budget.resident_loop_swa.bytes_per_block,
                       budget.resident_loop_swa.sizing.blockCount(kv_cache_config.test_block_num));
    } else {
        device_bytes = MemoryEvaluationHelper::getKVCacheMemorySize(
            runtime_config, kv_cache_config, model_config, parallelism_config, warm_up_result, sp_config, 0);
    }
    MlaHostCachePlan result;
    if (requested_prefill) {
        size_t host_bytes = 0;
        addBudgetBytes(host_bytes, 1024 * 1024, kv_cache_config.memory_cache_size_mb);
        // Token admission can batch several short chunks with long reused
        // prefixes. Staging must fit every distinct live logical page.
        const uint32_t staging_layers =
            kv_cache_config.dsa_prefill_staging_layers ? kv_cache_config.dsa_prefill_staging_layers : 4;
        RTP_LLM_CHECK_WITH_INFO(staging_layers <= 64, "GLM5 prefill staging layers must not exceed 64");
        const auto default_layers = config.layerIdsForGroup("default");
        const auto main_layers =
            static_cast<uint32_t>(std::count_if(default_layers.begin(), default_layers.end(), [&](int layer) {
                return layer >= 0 && static_cast<uint32_t>(layer) < config.layer_num;
            }));
        uint32_t   readback_end_layer = 0;
        const auto loop_swa           = std::find_if(
            groups.begin(), groups.end(), [](const GroupBase& group) { return group.tag == "loop_swa_kv"; });
        if (loop_swa != groups.end()) {
            const auto loop_layers = config.layerIdsForGroup(loop_swa->tag);
            if (!loop_layers.empty()) {
                const int pass2_start = *std::min_element(loop_layers.begin(), loop_layers.end());
                readback_end_layer =
                    static_cast<uint32_t>(std::count_if(default_layers.begin(), default_layers.end(), [&](int layer) {
                        return layer >= 0 && layer < pass2_start;
                    }));
            }
        }
        size_t all_device_bytes_per_block = budget.paged_block_bytes;
        addBudgetBytes(all_device_bytes_per_block, budget.swa_block_bytes);
        result = planLayeredMlaPrefill({device_bytes,
                                        host_bytes,
                                        all_device_bytes_per_block,
                                        mla->kvBlockStrideBytes(),
                                        main_layers,
                                        logical_limit,
                                        logical_limit,
                                        staging_layers,
                                        readback_end_layer,
                                        budget.resident_loop_swa});
    } else {
        const auto hbm_share_denominator = kv_cache_config.dsa_mla_hbm_share_denominator;
        RTP_LLM_CHECK_WITH_INFO(hbm_share_denominator != 1, "GLM5 HBM share denominator must be zero or at least two");
        PinnedMlaDecodeBudget input;
        input.device_bytes = device_bytes;
        addBudgetBytes(input.host_bytes, 1024 * 1024, kv_cache_config.dsa_mla_host_cache_mb);
        input.mla_bytes_per_block = config.blockSizeBytesForGroup("default");
        RTP_LLM_CHECK_WITH_INFO(input.mla_bytes_per_block <= budget.paged_block_bytes,
                                "GLM5 MLA bytes exceed the device block budget");
        input.device_metadata_bytes_per_block = budget.paged_block_bytes - input.mla_bytes_per_block;
        // Only default MLA gets split backing. Explicitly weighted ordinary
        // SWA follows logical capacity, while Loop SWA has a separate budget.
        addBudgetBytes(input.device_metadata_bytes_per_block, budget.swa_block_bytes);
        input.resident_loop_swa     = budget.resident_loop_swa;
        const size_t indexer_states = config.layerIdsForGroup("indexer_kv").size();
        size_t       mapping_bytes  = 0;
        addBudgetBytes(mapping_bytes, 2 * sizeof(int32_t), page_tokens);
        addBudgetBytes(mapping_bytes, sizeof(int64_t));
        addBudgetBytes(input.device_metadata_bytes_per_block, mapping_bytes, indexer_states);

        const bool allows_split_draft =
            !draft_model_config
            || (draft_model_config->model_type == "glm_5_mtp" && draft_model_config->attn_config.is_sparse
                && draft_model_config->attn_config.indexer_topk > 0);
        RTP_LLM_CHECK_WITH_INFO(allows_split_draft,
                                "GLM5 pinned decode requires a sparse glm_5_mtp draft with positive Indexer TopK");
        const auto batch_size = configuredDecodeBatchSize(runtime_config);
        RTP_LLM_CHECK_WITH_INFO(model_config.attn_config.indexer_topk > 0 && batch_size > 0,
                                "GLM5 pinned decode requires positive Indexer TopK and batch size");
        const size_t query_tokens =
            sp_config && sp_config->gen_num_per_cycle > 0 ? static_cast<size_t>(sp_config->gen_num_per_cycle) + 1 : 1;
        const auto draft_topk = draft_model_config ? draft_model_config->attn_config.indexer_topk : 0;
        const auto selected_tokens =
            pinnedMlaRequiredTokenSlots(model_config.attn_config.indexer_topk, draft_topk, query_tokens, batch_size);
        RTP_LLM_CHECK_WITH_INFO(selected_tokens > 0, "GLM5 pinned decode working-set size exceeds size_t range");
        const size_t configured = kv_cache_config.dsa_mla_resident_tokens;
        RTP_LLM_CHECK_WITH_INFO(!configured || (configured >= selected_tokens && configured % page_tokens == 0),
                                "GLM5 resident token override must cover %zu selected tokens and align to %zu",
                                selected_tokens,
                                page_tokens);
        const size_t resident_blocks = configured ?
                                           configured / page_tokens :
                                           selected_tokens / page_tokens + (selected_tokens % page_tokens != 0);
        RTP_LLM_CHECK_WITH_INFO(resident_blocks <= max_blocks, "GLM5 MLA working-set token count exceeds int32");
        input.resident_blocks = static_cast<uint32_t>(resident_blocks);
        addBudgetBytes(input.resident_workspace_bytes, input.mla_bytes_per_block, resident_blocks);
        size_t working_set_bytes = 4096;
        addBudgetBytes(working_set_bytes, 20, resident_blocks * page_tokens);
        addBudgetBytes(input.resident_workspace_bytes, working_set_bytes, indexer_states);
        // Speculative Loop Decode only registers task prompt tokens. Normal
        // Decode prewarms them and needs compact staging for one live MLA layer.
        const bool registers_prompt_tokens_only =
            sp_config && sp_config->type != SP_TYPE_NONE
            && std::any_of(groups.begin(), groups.end(), [](const auto& group) { return group.isLoopSwaGroup(); });
        size_t context_tokens = 0;
        if (!registers_prompt_tokens_only) {
            for (const auto& prompt : kv_cache_config.multi_task_prompt_tokens) {
                context_tokens = std::max(context_tokens, prompt.second.size());
            }
        }
        const size_t context_blocks = context_tokens / page_tokens + (context_tokens % page_tokens != 0);
        if (context_blocks > 0) {
            const auto reserve_context_layer = [&](const GroupBase& group) {
                auto layer_block_bytes = group.kvBlockStrideBytes();
                // Page zero stays reserved, including in the compact CUDA staging tensor.
                addBudgetBytes(input.context_workspace_bytes, layer_block_bytes / group.kernelBlocksPerKvBlock());
                // Remapped page table and dirty host-slot tensor.
                addBudgetBytes(layer_block_bytes, 2 * sizeof(int32_t), page_tokens);
                addBudgetBytes(input.context_workspace_bytes, layer_block_bytes, context_blocks);
            };
            reserve_context_layer(*mla);
            for (const auto& draft : config.mtp_sub_configs) {
                reserve_context_layer(draft->group("default"));
            }
        }
        input.max_logical_blocks    = logical_limit;
        input.max_device_blocks     = max_blocks - input.resident_blocks;
        input.hbm_share_denominator = hbm_share_denominator;
        result                      = planPinnedMlaDecode(input);
        if (result.pinnedDecode()) {
            // Include extra slots from page rounding or an explicit resident-token override.
            const size_t slots_per_row   = selected_tokens / batch_size;
            result.decode_batch_capacity = static_cast<uint32_t>(resident_blocks * page_tokens / slots_per_row);
        }
    }
    RTP_LLM_CHECK_WITH_INFO(result.logical_blocks != 0 || !explicit_request,
                            "insufficient HBM or host backing for requested GLM5 MLA placement");
    return result;
}

uint32_t CacheConfigCreator::computeLocalBlockNum(const CacheConfig&                               config,
                                                  const ModelConfig&                               model_config,
                                                  const RuntimeConfig&                             runtime_config,
                                                  const KVCacheConfig&                             kv_cache_config,
                                                  const ParallelismConfig&                         parallelism_config,
                                                  const std::optional<WarmUpResult>&               warm_up_result,
                                                  const std::optional<SpeculativeExecutionConfig>& sp_config,
                                                  BlockTreeCrcWorkspacePlan*                       crc_plan,
                                                  bool                                             allow_unavailable) {
    if (crc_plan)
        *crc_plan = {};
    uint32_t block_num = 0;
    if (kv_cache_config.test_block_num > 0) {
        RTP_LLM_LOG_INFO("KVCacheConfig explicitly specified baseline kv cache block num %d",
                         kv_cache_config.test_block_num);
        block_num = static_cast<uint32_t>(kv_cache_config.test_block_num);
    } else {
        const auto block_budget       = blockBudgetForConfig(config);
        const bool explicit_kv_budget = kv_cache_config.kv_cache_mem_mb > 0;
        const auto default_crc_bytes =
            explicit_kv_budget && !crc_plan ? 0 : blockTreeTransferDeviceMemory(config, kv_cache_config);
        size_t kv_cache_mem_size;
        if (crc_plan && default_crc_bytes > 0) {
            const auto available_bytes = MemoryEvaluationHelper::availableCacheMemory(
                runtime_config, model_config, parallelism_config, warm_up_result, sp_config, &kv_cache_config);
            auto minimum_kv_bytes = block_budget.explicit_pool_reserve_bytes;
            addBudgetBytes(minimum_kv_bytes, block_budget.paged_block_bytes);
            addBudgetBytes(minimum_kv_bytes, block_budget.swa_block_bytes);
            addBudgetBytes(minimum_kv_bytes,
                           block_budget.resident_loop_swa.bytes_per_block,
                           block_budget.resident_loop_swa.sizing.blockCount(1));
            size_t requested_kv_bytes = 0;
            if (explicit_kv_budget) {
                addBudgetBytes(requested_kv_bytes, 1024 * 1024, kv_cache_config.kv_cache_mem_mb);
            }
            const auto reserved_kv_bytes = std::max(minimum_kv_bytes, requested_kv_bytes);
            if (available_bytes <= reserved_kv_bytes) {
                if (allow_unavailable) {
                    return 0;
                }
                RTP_LLM_FAIL("available cache memory %zu bytes cannot fit KV cache (%zu bytes) and CRC workspaces",
                             available_bytes,
                             reserved_kv_bytes);
            }
            const auto hard_limit = available_bytes - reserved_kv_bytes;
            // Ordinary sizing leaves most of the cache budget to KV pools.
            // An explicit pool budget takes priority over CRC concurrency.
            constexpr size_t kAutomaticCrcBudgetDivisor = 8;
            const auto       preferred_limit =
                explicit_kv_budget ? hard_limit : std::min(hard_limit, available_bytes / kAutomaticCrcBudgetDivisor);
            const auto workspaces = planBlockTreeCrcWorkspaces(config, kv_cache_config, preferred_limit);
            if (workspaces.device_bytes > hard_limit) {
                if (allow_unavailable) {
                    return 0;
                }
                RTP_LLM_FAIL("minimum CRC workspace needs %zu bytes, only %zu bytes remain after KV reservation",
                             workspaces.device_bytes,
                             hard_limit);
            }
            *crc_plan         = workspaces;
            kv_cache_mem_size = explicit_kv_budget ? requested_kv_bytes : available_bytes - crc_plan->device_bytes;
            RTP_LLM_LOG_INFO("CRC transfer plan: batch=%zu slots_per_work_loop=%zu device_bytes=%zu kv_bytes=%zu",
                             crc_plan->batch_size,
                             crc_plan->slots_per_loop,
                             crc_plan->device_bytes,
                             kv_cache_mem_size);
        } else {
            kv_cache_mem_size = MemoryEvaluationHelper::getKVCacheMemorySize(runtime_config,
                                                                             kv_cache_config,
                                                                             model_config,
                                                                             parallelism_config,
                                                                             warm_up_result,
                                                                             sp_config,
                                                                             default_crc_bytes);
        }
        if (block_budget.explicit_pool_reserve_bytes > 0) {
            RTP_LLM_CHECK_WITH_INFO(kv_cache_mem_size >= block_budget.explicit_pool_reserve_bytes,
                                    "kv cache budget %zu MiB is smaller than explicitly-sized pool reservation %zu MiB "
                                    "(reduce explicitly sized pool blocks if needed)",
                                    kv_cache_mem_size / 1024 / 1024,
                                    block_budget.explicit_pool_reserve_bytes / 1024 / 1024);
            RTP_LLM_LOG_INFO("kv cache: total budget %zu MiB, explicitly-sized pool reserve %zu MiB",
                             kv_cache_mem_size / 1024 / 1024,
                             block_budget.explicit_pool_reserve_bytes / 1024 / 1024);
        }
        block_num = maxKVCacheBlockNumForBudget(kv_cache_mem_size, block_budget);
    }
    if (block_num == 0 && allow_unavailable) {
        return 0;
    }
    RTP_LLM_CHECK_WITH_INFO(block_num > 0, "kv cache needs at least one baseline block, got %u", block_num);
    RTP_LLM_CHECK_WITH_INFO(block_num <= config.maxBaselineBlockNum(),
                            "cache baseline=%u exceeds weighted pool int32 block ID bounds",
                            block_num);
    const auto kv_cache_seq_len = static_cast<uint64_t>(block_num) * config.seq_size_per_block;
    RTP_LLM_LOG_INFO("cache layout created: baseline_blocks=%u, baseline_token_span=%lu, draft_modules=%zu",
                     block_num,
                     kv_cache_seq_len,
                     config.mtp_sub_configs.size());
    if (kv_cache_seq_len < static_cast<uint64_t>(model_config.max_seq_len)) {
        RTP_LLM_LOG_WARNING("cache baseline token span %lu is below max_seq_len %ld (before per-pool block weights)",
                            kv_cache_seq_len,
                            model_config.max_seq_len);
    }
    // Only the baseline candidate is available here. Group capacities are
    // applied after runtime cross-rank agreement, before any pool allocation.
    return block_num;
}

uint32_t CacheConfigCreator::synchronizeBlockNum(uint32_t                 candidate_block_num,
                                                 const ParallelismConfig& parallelism_config) {
    const auto layout     = RankLayout::fromParallelismConfig(parallelism_config);
    const auto group_size = static_cast<size_t>(layout.laneStride());
    if (group_size > 1) {
        RTP_LLM_CHECK_WITH_INFO(candidate_block_num <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
                                "candidate cache block count exceeds collective int32 range");
        const auto local_rank     = static_cast<size_t>(layout.stageRank());
        auto       block_num_t    = torch::empty({static_cast<int64_t>(group_size)}, torch::kInt32).pin_memory();
        auto       block_num_ptr  = block_num_t.data_ptr<int>();
        block_num_ptr[local_rank] = static_cast<int>(candidate_block_num);
        execAllGather({{block_num_t}, ParallelMode::STAGE});
        execSyncCommunication(false);
        cudaSyncAndCheck();

        // Main retired the FFN-disaggregation role; the FFN sizing cohort is
        // gone, so the confirmation always runs in the attention role.
        return selectConfirmedBlockNum(block_num_ptr, group_size, /*is_ffn_service=*/false);
    }
    return candidate_block_num;
}

CacheConfigCreator::SizingSignature
CacheConfigCreator::sizingSignature(const CacheConfig& config, uint32_t baseline, bool is_ffn_service) {
    // Stable byte encoding and two independently seeded 64-bit FNV streams.
    // Do not use std::hash or raw structs (padding and enum sizes are not a
    // portable collective contract). This is an agreement checksum, not an ID
    // used for prefix reuse or PD cache-store interoperability.
    uint64_t   first  = 14695981039346656037ull;
    uint64_t   second = 7809847782465536322ull;
    const auto byte   = [&](uint8_t value) {
        first  = (first ^ value) * 1099511628211ull;
        second = (second ^ value) * 1099511628211ull;
    };
    const auto number = [&](uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            byte(static_cast<uint8_t>(value & 0xff));
            value >>= 8;
        }
    };
    number(5);  // Also agree on bounded Loop SWA pool sizing before allocation.
    if (config.loop_swa_prefix_cp_size > 1) {
        number(config.loop_swa_prefix_cp_size);
    }
    number(config.loop_swa_pool_sizing.minimum_blocks);
    number(config.loop_swa_pool_sizing.desired_blocks);
    number(config.mla_host_cache.layeredPrefill());
    number(config.mla_host_cache.pinnedDecode());
    if (config.mla_host_cache.pinnedDecode()) {
        number(config.mla_host_cache.decode_batch_capacity);
    }
    // Main #1574's tail-retention knob replaces the old linear_step sizing
    // input in the cross-rank sizing signature.
    number(static_cast<uint64_t>(config.reuse_cache_tail_blocks));
    number(config.groups().size());
    for (const auto& group : config.groups()) {
        number(group.tag.size());
        for (unsigned char character : group.tag) {
            byte(character);
        }
        const auto& policy = group.policy;
        number(static_cast<uint64_t>(policy.group_type));
        number(policy.explicit_block_num);
        number(policy.charge_to_paged_budget);
        number(static_cast<uint64_t>(policy.memory_placement));
        number(policy.enable_prefix_reuse);
        number(policy.reservable);
        number(policy.active_tail_blocks);
        number(policy.validate_tail_blocks);
        number(static_cast<uint64_t>(policy.cp_mapping));
        number(static_cast<uint64_t>(policy.cp_slice));
        number(policy.sliding_window_size);
        number(config.blockWeight(group.tag));
        if (baseline > 0) {
            number(config.layerIdsForGroup(group.tag).empty() ? 0 : config.blockNumForGroup(group, baseline));
        }
    }
    SizingSignature result{};
    // Legacy FFN disaggregation once shared the collective scope with attention
    // ranks while holding a baseline of one, so the signature still encodes the
    // role slot; attention ranks always fill 0. Keep the slot for signature
    // stability across versions.
    result[0] = is_ffn_service ? 1 : 0;
    // Encode into fixed-width int32 tensor words without signed narrowing.
    const std::array<uint32_t, 4> words{static_cast<uint32_t>(first),
                                        static_cast<uint32_t>(first >> 32),
                                        static_cast<uint32_t>(second),
                                        static_cast<uint32_t>(second >> 32)};
    std::memcpy(result.data() + 1, words.data(), sizeof(words));
    return result;
}

void CacheConfigCreator::validateSizingSignatures(const int32_t* signatures, size_t rank_count) {
    RTP_LLM_CHECK_WITH_INFO(signatures != nullptr && rank_count > 0,
                            "cross-rank cache sizing signatures must not be empty");
    constexpr size_t              width = std::tuple_size<SizingSignature>::value;
    std::array<const int32_t*, 2> first_by_role{};
    for (size_t rank = 0; rank < rank_count; ++rank) {
        const auto*   signature = signatures + rank * width;
        const int32_t role      = signature[0];
        RTP_LLM_CHECK_WITH_INFO(
            role == 0 || role == 1, "invalid cache sizing cohort=%d from TP/DP rank %zu", role, rank);
        const auto* first = first_by_role[role];
        if (first == nullptr) {
            first_by_role[role] = signature;
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(std::equal(first + 1, first + width, signature + 1),
                                "cache pool sizing mismatch within %s cohort at TP/DP rank %zu; "
                                "pool topology, policies, weights and final capacities must agree",
                                role == 1 ? "FFN" : "attention",
                                rank);
    }
}

uint32_t CacheConfigCreator::synchronizeBlockNum(uint32_t                 candidate_block_num,
                                                 const ParallelismConfig& parallelism_config,
                                                 CacheConfig&             config,
                                                 const MlaHostCachePlan&  automatic_prefill) {
    // Main retired the DP_AND_TP collective scope: the sizing agreement runs
    // over the same stage-scoped lane as the block-num confirmation below
    // (all TP/DP ranks of the current PP stage).
    const auto     layout         = RankLayout::fromParallelismConfig(parallelism_config);
    const auto     group_size     = static_cast<size_t>(layout.laneStride());
    const auto     layered_blocks = automatic_prefill.logical_blocks;
    const auto     staging_layers = automatic_prefill.layeredPrefill() ? automatic_prefill.prefill_staging_layers :
                                                                         config.mla_host_cache.prefill_staging_layers;
    constexpr auto max_candidate  = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    RTP_LLM_CHECK_WITH_INFO(candidate_block_num <= max_candidate && layered_blocks <= max_candidate
                                && staging_layers <= max_candidate,
                            "candidate cache capacity exceeds collective int32 range");
    const std::array<int32_t, MlaPrefillCapacities::candidate_width> local_candidates{
        static_cast<int32_t>(candidate_block_num),
        static_cast<int32_t>(layered_blocks),
        static_cast<int32_t>(staging_layers)};
    const auto select = [&](const int32_t* candidates, size_t rank_count) {
        const auto capacities            = minimumMlaPrefillCapacities(candidates, rank_count);
        const bool use_automatic_prefill = capacities.useLayered();
        if (use_automatic_prefill) {
            config.mla_host_cache = automatic_prefill;
        }
        const auto confirmed = use_automatic_prefill ? capacities.layered_blocks : capacities.ordinary_blocks;
        RTP_LLM_CHECK_WITH_INFO(confirmed > 0, "cross-rank cache block count must be positive");
        if (config.mla_host_cache.layeredPrefill()) {
            // CP ranks must use the same depth to issue the same KV collectives.
            RTP_LLM_CHECK_WITH_INFO(capacities.staging_layers > 0, "cross-rank MLA staging depth must be positive");
            config.mla_host_cache.prefill_staging_layers = static_cast<uint32_t>(capacities.staging_layers);
        }
        return static_cast<uint32_t>(confirmed);
    };
    if (group_size <= 1) {
        return select(local_candidates.data(), 1);
    }
    const size_t     local_rank = static_cast<size_t>(layout.stageRank());
    constexpr size_t width      = std::tuple_size<SizingSignature>::value;
    const auto       agree      = [&](uint32_t baseline) {
        // Main retired the FFN-disaggregation role; the sizing agreement
        // always runs in the attention cohort.
        const auto signature = sizingSignature(config, baseline, /*is_ffn_service=*/false);
        // Shape never depends on local pool count or the JSON configuration.
        // Even inconsistent topologies therefore reach the same collective.
        auto  tensor = torch::empty({static_cast<int64_t>(group_size * width)}, torch::kInt32).pin_memory();
        auto* data   = tensor.data_ptr<int32_t>();
        std::copy(signature.begin(), signature.end(), data + local_rank * width);
        execAllGather({{tensor}, ParallelMode::STAGE});
        execSyncCommunication(false);
        cudaSyncAndCheck();
        validateSizingSignatures(data, group_size);
    };
    agree(0);
    // Reduce capacities and staging depth across the stage before choosing
    // a placement so different memory budgets cannot split the CP ranks.
    auto candidates =
        torch::empty({static_cast<int64_t>(group_size * local_candidates.size())}, torch::kInt32).pin_memory();
    auto* data = candidates.data_ptr<int32_t>();
    std::copy(local_candidates.begin(), local_candidates.end(), data + local_rank * local_candidates.size());
    execAllGather({{candidates}, ParallelMode::STAGE});
    execSyncCommunication(false);
    cudaSyncAndCheck();
    const auto confirmed = select(data, group_size);
    agree(confirmed);
    return confirmed;
}

uint32_t CacheConfigCreator::selectConfirmedBlockNum(const int* candidates, size_t count, bool is_ffn_service) {
    RTP_LLM_CHECK_WITH_INFO(candidates != nullptr && count > 0, "cross-rank cache candidates must not be empty");
    if (is_ffn_service) {
        return 1;
    }
    const auto confirmed = *std::min_element(candidates, candidates + count);
    RTP_LLM_CHECK_WITH_INFO(confirmed > 0, "cross-rank cache block count must be positive");
    return static_cast<uint32_t>(confirmed);
}

}  // namespace rtp_llm
