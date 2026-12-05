#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/models_py/bindings/core/torch_utils/TypeConvert.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>

namespace rtp_llm {

bool hasRealPdPrefillRequest(const GptModelInputs& inputs) {
    if (inputs.skip_run || inputs.warmup || inputs.is_fake_stream || inputs.is_target_verify || inputs.is_draft_extend
        || !inputs.input_lengths.defined() || inputs.input_lengths.dim() != 1 || !inputs.sequence_lengths.defined()
        || inputs.sequence_lengths.dim() != 1) {
        return false;
    }

    const auto  context_batch_size = inputs.input_lengths.size(0) - inputs.sequence_lengths.size(0);
    const auto& pd_flags           = inputs.request_pd_separation;
    if (context_batch_size <= 0 || !pd_flags.defined() || !pd_flags.device().is_cpu() || pd_flags.dim() != 1
        || pd_flags.scalar_type() != torch::kBool || !pd_flags.is_contiguous()
        || pd_flags.numel() != context_batch_size) {
        return false;
    }

    // Startup preRuns can reach the Prefill executor with real-shaped inputs and PD disabled per request.
    const auto* flags = pd_flags.data_ptr<bool>();
    return std::any_of(flags, flags + context_batch_size, [](bool pd_enabled) { return pd_enabled; });
}

namespace {

struct KvBlockTableShapeHint {
    int64_t rank      = 0;
    int64_t group_num = 1;
    int64_t width     = 0;
};

KvBlockTableShapeHint inspectKvBlockTable(const torch::Tensor& table, const char* name) {
    if (!table.defined()) {
        return {};
    }
    const auto rank = table.dim();
    RTP_LLM_CHECK_WITH_INFO(rank == 2 || rank == 3,
                            "%s must be [batch, blocks] or [group, batch, blocks], got rank %lld",
                            name,
                            static_cast<long long>(rank));
    return {rank, rank == 3 ? table.size(0) : 1, table.size(rank - 1)};
}

std::vector<int64_t> sortedCacheGroupRows(const std::vector<std::string>& tags) {
    std::vector<int64_t> rows(tags.size());
    std::iota(rows.begin(), rows.end(), 0);
    std::sort(rows.begin(), rows.end(), [&](int64_t left, int64_t right) {
        return std::lexicographical_compare(tags[left].begin(),
                                            tags[left].end(),
                                            tags[right].begin(),
                                            tags[right].end(),
                                            [](unsigned char a, unsigned char b) { return a < b; });
    });
    for (size_t i = 0; i < rows.size(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(!tags[rows[i]].empty(), "cache payload group tag must not be empty");
        RTP_LLM_CHECK_WITH_INFO(i == 0 || tags[rows[i - 1]] != tags[rows[i]],
                                "cache payload group tags must be unique");
    }
    return rows;
}

torch::Tensor reorderCacheRows(const torch::Tensor& tensor, const std::vector<int64_t>& rows, bool block_table) {
    if (!tensor.defined()) {
        return tensor;
    }
    if (block_table && tensor.dim() == 2) {
        RTP_LLM_CHECK_WITH_INFO(rows.size() == 1, "2-D cache table requires exactly one group");
        return tensor;
    }
    RTP_LLM_CHECK_WITH_INFO(tensor.dim() == (block_table ? 3 : 1)
                                && tensor.size(0) == static_cast<int64_t>(rows.size()),
                            "cache payload row count must match its group tags (groups)");
    // rows is a permutation; an already sorted order needs no copy.
    if (std::is_sorted(rows.begin(), rows.end())) {
        return tensor;
    }
    if (tensor.is_cuda()) {
        auto host_idx = torch::empty({static_cast<int64_t>(rows.size())},
                                     torch::TensorOptions(torch::kInt64).pinned_memory(true));
        std::memcpy(host_idx.data_ptr<int64_t>(), rows.data(), rows.size() * sizeof(int64_t));
        auto cuda_idx = host_idx.to(tensor.device(), /*non_blocking=*/true);
        return tensor.index_select(0, cuda_idx);
    }
    if (tensor.is_contiguous() && tensor.size(0) > 0) {
        auto         result = torch::empty(tensor.sizes(), tensor.options().pinned_memory(tensor.is_pinned()));
        const size_t row_bytes =
            static_cast<size_t>(tensor.numel() / tensor.size(0)) * static_cast<size_t>(tensor.element_size());
        const char* src_base = static_cast<const char*>(tensor.data_ptr());
        char*       dst_base = static_cast<char*>(result.data_ptr());
        for (size_t i = 0; i < rows.size(); ++i) {
            std::memcpy(dst_base + i * row_bytes, src_base + static_cast<size_t>(rows[i]) * row_bytes, row_bytes);
        }
        return result;
    }
    auto order = torch::empty({static_cast<int64_t>(rows.size())}, torch::TensorOptions().dtype(torch::kInt64));
    std::copy(rows.begin(), rows.end(), order.data_ptr<int64_t>());
    auto result = torch::empty(tensor.sizes(), tensor.options().pinned_memory(tensor.is_pinned()));
    return torch::index_select_out(result, tensor, 0, order);
}

torch::Tensor reorderCacheCopyRows(const torch::Tensor& mapping, const std::vector<int64_t>& rows) {
    if (!mapping.defined()) {
        return mapping;
    }
    RTP_LLM_CHECK_WITH_INFO(mapping.scalar_type() == torch::kInt32 && mapping.is_contiguous() && mapping.dim() == 2
                                && mapping.size(1) == 3,
                            "cache copy mapping must be contiguous int32 [copy count, 3]");
    for (const auto row : rows) {
        RTP_LLM_CHECK_WITH_INFO(row >= 0 && row <= std::numeric_limits<int32_t>::max(),
                                "cache copy payload row exceeds int32");
    }
    if (mapping.size(0) == 0) {
        return mapping;
    }
    const auto source_rows = mapping.select(1, 0).to(torch::kInt64);
    RTP_LLM_CHECK_WITH_INFO(
        torch::logical_and(source_rows.ge(0), source_rows.lt(static_cast<int64_t>(rows.size()))).all().item<bool>(),
        "cache copy payload row is out of range");
    const auto row_map = torch::tensor(rows, torch::TensorOptions().dtype(torch::kInt64).device(mapping.device()));
    auto       result  = mapping.clone();
    result.select(1, 0).copy_(row_map.index_select(0, source_rows).to(torch::kInt32));
    return result;
}

}  // namespace

PPIntermediateTensors ModelBase::makePPWarmUpInputTensors(const GptModelInputs&, bool) {
    RTP_LLM_FAIL("PP warmup input construction is not implemented by this model");
}

GptModelInputShapeHints getModelInputShapeHints(const GptModelInputs& inputs) {
    GptModelInputShapeHints shape_hints{};
    const auto kernel_block_table = inspectKvBlockTable(inputs.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    const auto block_table        = inspectKvBlockTable(inputs.kv_cache_block_id, "kv_cache_block_id");
    shape_hints[GptModelInputIndex::comboTokens]  = inputs.combo_tokens.defined() ? inputs.combo_tokens.numel() : 0;
    shape_hints[GptModelInputIndex::inputLengths] = inputs.input_lengths.defined() ? inputs.input_lengths.numel() : 0;
    shape_hints[GptModelInputIndex::sequenceLengths] =
        inputs.sequence_lengths.defined() ? inputs.sequence_lengths.numel() : 0;
    shape_hints[GptModelInputIndex::prefixLengths] =
        inputs.prefix_lengths.defined() ? inputs.prefix_lengths.numel() : 0;
    RTP_LLM_CHECK_WITH_INFO(!inputs.cache_store_publish_start_tokens.defined()
                                || inputs.cache_store_publish_start_tokens.device().is_cpu(),
                            "cache_store_publish_start_tokens must be on CPU for TP sync");
    shape_hints[GptModelInputIndex::cacheStorePublishStartTokens] =
        inputs.cache_store_publish_start_tokens.defined() ? inputs.cache_store_publish_start_tokens.numel() : 0;
    shape_hints[GptModelInputIndex::p2pFinalPrefill] =
        inputs.p2p_final_prefill.defined() ? inputs.p2p_final_prefill.numel() : 0;
    shape_hints[GptModelInputIndex::maxKernelBlocksPerBatch] = kernel_block_table.width;
    shape_hints[GptModelInputIndex::maxBlocksPerBatch]       = block_table.width;
    shape_hints[GptModelInputIndex::cacheKeysWidth] =
        inputs.cache_keys.defined() && inputs.cache_keys.dim() >= 2 ? inputs.cache_keys.size(1) : 0;
    shape_hints[GptModelInputIndex::kvCacheGroupNum] =
        kernel_block_table.rank ? kernel_block_table.group_num :
        block_table.rank        ? block_table.group_num :
                                  static_cast<int64_t>(inputs.kv_cache_group_tags.size());
    // Kept as a reserved zero-valued slot for shape-hint wire compatibility.
    // Per-layer group mapping is carried by GroupedCacheLayerLayout now, not by
    // a broadcast tensor.
    shape_hints[GptModelInputIndex::kvCacheLayerToGroupLen] = 0;
    shape_hints[GptModelInputIndex::kvCacheGroupTypesLen] =
        inputs.kv_cache_group_types.defined() ? inputs.kv_cache_group_types.numel() : 0;
    shape_hints[GptModelInputIndex::kvCacheUpdateCopyNum] =
        inputs.kv_cache_update_mapping.defined() ? inputs.kv_cache_update_mapping.size(0) : 0;
    RTP_LLM_CHECK_WITH_INFO(
        !inputs.kv_cache_copy_token_lengths.defined()
            || (inputs.kv_cache_copy_token_lengths.device().is_cpu()
                && inputs.kv_cache_copy_token_lengths.scalar_type() == torch::kInt32
                && inputs.kv_cache_copy_token_lengths.dim() == 1 && inputs.kv_cache_copy_token_lengths.is_contiguous()
                && inputs.kv_cache_update_mapping.defined()
                && inputs.kv_cache_copy_token_lengths.numel() == inputs.kv_cache_update_mapping.size(0)),
        "KV copy live lengths must be CPU int32 [copy count]");
    shape_hints[GptModelInputIndex::kvCacheCopyTokenLengths] =
        inputs.kv_cache_copy_token_lengths.defined() ? inputs.kv_cache_copy_token_lengths.numel() : 0;
    shape_hints[GptModelInputIndex::lmOutputIndexes] =
        inputs.lm_output_indexes.defined() ? inputs.lm_output_indexes.numel() : 0;
    shape_hints[GptModelInputIndex::comboPositionIds] =
        inputs.combo_position_ids.defined() ? inputs.combo_position_ids.numel() : 0;
    shape_hints[GptModelInputIndex::textTokensMask] =
        inputs.text_tokens_mask.defined() ? inputs.text_tokens_mask.numel() : 0;
    shape_hints[GptModelInputIndex::mmFeaturesLocs] =
        inputs.mm_features_locs.defined() ? inputs.mm_features_locs.numel() : 0;
    shape_hints[GptModelInputIndex::mmFeaturesNum] =
        inputs.multimodal_features.has_value() ? static_cast<int64_t>(inputs.multimodal_features.value().size()) : 0;
    shape_hints[GptModelInputIndex::mmFeaturesSize] =
        shape_hints[GptModelInputIndex::mmFeaturesNum] ? inputs.multimodal_features.value()[0].size(1) : 0;
    shape_hints[GptModelInputIndex::mmFeaturesDtype] =
        shape_hints[GptModelInputIndex::mmFeaturesNum] ?
            static_cast<int64_t>(torchDTypeToDataType(inputs.multimodal_features.value()[0].dtype())) :
            0;
    shape_hints[GptModelInputIndex::mmHasExtraInput] =
        inputs.mm_extra_input.has_value() ? static_cast<int64_t>(inputs.mm_extra_input.value().size()) : 0;
    shape_hints[GptModelInputIndex::mmExtraInputDtype] =
        (inputs.mm_extra_input.has_value() && !inputs.mm_extra_input.value().empty()) ?
            static_cast<int64_t>(torchDTypeToDataType(inputs.mm_extra_input.value()[0].dtype())) :
            0;
    shape_hints[GptModelInputIndex::needAllLogits]       = inputs.need_all_logits;
    shape_hints[GptModelInputIndex::needAllHiddenStates] = inputs.need_all_hidden_states;
    shape_hints[GptModelInputIndex::skipLmHead]          = inputs.skip_lm_head;
    shape_hints[GptModelInputIndex::captureHiddenStates] = inputs.capture_hidden_states;
    shape_hints[GptModelInputIndex::mtpHiddenStates] =
        inputs.last_hidden_states.defined() ? inputs.last_hidden_states.numel() : 0;
    shape_hints[GptModelInputIndex::mtpHiddenStatesDtype] =
        inputs.last_hidden_states.defined() ?
            static_cast<int64_t>(torchDTypeToDataType(inputs.last_hidden_states.dtype())) :
            0;
    shape_hints[GptModelInputIndex::skipRun] = inputs.skip_run;
    shape_hints[GptModelInputIndex::gptModelRequestLength] =
        inputs.request_id.defined() ? inputs.request_id.numel() : 0;
    shape_hints[GptModelInputIndex::isFakeStream] = inputs.is_fake_stream;
    shape_hints[GptModelInputIndex::linearReplayBatch] =
        inputs.linear_replay ? inputs.linear_replay->slot_ids.numel() : 0;
    shape_hints[GptModelInputIndex::linearReplayGroups] =
        inputs.linear_replay ? inputs.linear_replay->active_block_ids.size(0) : 0;
    shape_hints[GptModelInputIndex::mtpHiddenStatesRows] =
        inputs.last_hidden_states.defined() ? inputs.last_hidden_states.size(0) : 0;

    shape_hints[GptModelInputIndex::mmFeaturesSpans] =
        inputs.mm_features_spans.defined() ? inputs.mm_features_spans.size(0) : 0;
    shape_hints[GptModelInputIndex::engramTokenWindowRows] =
        inputs.engram_token_windows.defined() ? inputs.engram_token_windows.size(0) : 0;
    shape_hints[GptModelInputIndex::engramTokenWindowWidth] =
        inputs.engram_token_windows.defined() ? inputs.engram_token_windows.size(1) : 0;

    uint32_t control_flags = 0;
    auto     encode_flag   = [&](bool enabled, GptModelInputControlFlag flag) {
        if (enabled) {
            control_flags |= flag;
        }
    };
    encode_flag(inputs.need_all_logits, GptModelInputControlFlag::kControlNeedAllLogits);
    encode_flag(inputs.need_all_hidden_states, GptModelInputControlFlag::kControlNeedAllHiddenStates);
    encode_flag(inputs.need_moe_gating, GptModelInputControlFlag::kControlNeedMoeGating);
    encode_flag(inputs.warmup, GptModelInputControlFlag::kControlWarmup);
    encode_flag(inputs.skip_run, GptModelInputControlFlag::kControlSkipRun);
    encode_flag(inputs.shutdown, GptModelInputControlFlag::kControlShutdown);
    encode_flag(inputs.is_fake_stream, GptModelInputControlFlag::kControlFakeStream);
    encode_flag(inputs.is_middle_chunk_only, GptModelInputControlFlag::kControlMiddleChunkOnly);
    encode_flag(inputs.uniform_verify_lengths && inputs.is_target_verify,
                GptModelInputControlFlag::kControlUniformVerify);
    encode_flag(inputs.is_target_verify, GptModelInputControlFlag::kControlTargetVerify);
    encode_flag(inputs.is_draft_extend, GptModelInputControlFlag::kControlDraftExtend);
    encode_flag(inputs.pd_separation, GptModelInputControlFlag::kControlPdSeparation);
    encode_flag(inputs.use_opaque_kv_cache_store, GptModelInputControlFlag::kControlOpaqueKvCacheStore);
    encode_flag(inputs.lm_head_argmax_only, GptModelInputControlFlag::kControlLmHeadArgmaxOnly);
    shape_hints[GptModelInputIndex::modelControlFlags]     = static_cast<int64_t>(control_flags);
    shape_hints[GptModelInputIndex::kvBlockStrideBytes]    = static_cast<int64_t>(inputs.kv_block_stride_bytes);
    shape_hints[GptModelInputIndex::kvScaleStrideBytes]    = static_cast<int64_t>(inputs.kv_scale_stride_bytes);
    shape_hints[GptModelInputIndex::seqSizePerBlock]       = static_cast<int64_t>(inputs.seq_size_per_block);
    shape_hints[GptModelInputIndex::kernelSeqSizePerBlock] = static_cast<int64_t>(inputs.kernel_seq_size_per_block);

    // Encode the root-side placement of every tensor that may enter the packed
    // broadcast.  Some tensors (notably DSpARK MRoPE position ids) are created
    // directly on CUDA rather than moved by ensureModelInputsOnCuda, so an
    // allow-list of only the common device-input fields is not sufficient.
    uint32_t device_bits   = 0;
    auto     encode_device = [&](const torch::Tensor& tensor, GptModelInputDeviceBit bit) {
        if (tensor.defined() && tensor.is_cuda()) {
            device_bits |= bit;
        }
    };
    encode_device(inputs.combo_tokens, GptModelInputDeviceBit::kDeviceBitComboTokens);
    encode_device(inputs.engram_token_windows, GptModelInputDeviceBit::kDeviceBitEngramWindows);
    encode_device(inputs.mm_features_spans, GptModelInputDeviceBit::kDeviceBitMmFeaturesSpans);
    encode_device(inputs.input_lengths, GptModelInputDeviceBit::kDeviceBitInputLengths);
    encode_device(inputs.sequence_lengths, GptModelInputDeviceBit::kDeviceBitSequenceLengths);
    encode_device(inputs.prefix_lengths, GptModelInputDeviceBit::kDeviceBitPrefixLengths);
    encode_device(inputs.kv_cache_kernel_block_id, GptModelInputDeviceBit::kDeviceBitKernelBlockId);
    encode_device(inputs.kv_cache_block_id, GptModelInputDeviceBit::kDeviceBitBlockId);
    encode_device(inputs.kv_cache_group_types, GptModelInputDeviceBit::kDeviceBitCacheGroupTypes);
    encode_device(inputs.cache_keys, GptModelInputDeviceBit::kDeviceBitCacheKeys);
    encode_device(inputs.kv_cache_update_mapping, GptModelInputDeviceBit::kDeviceBitCacheUpdateMapping);
    encode_device(inputs.request_id, GptModelInputDeviceBit::kDeviceBitRequestId);
    encode_device(inputs.request_deadline_ms, GptModelInputDeviceBit::kDeviceBitRequestDeadlineMs);
    encode_device(inputs.request_pd_separation, GptModelInputDeviceBit::kDeviceBitRequestPdSeparation);
    encode_device(inputs.lm_output_indexes, GptModelInputDeviceBit::kDeviceBitLmOutputIndexes);
    encode_device(inputs.combo_position_ids, GptModelInputDeviceBit::kDeviceBitComboPositionIds);
    encode_device(inputs.text_tokens_mask, GptModelInputDeviceBit::kDeviceBitTextTokensMask);
    encode_device(inputs.mm_features_locs, GptModelInputDeviceBit::kDeviceBitMmFeaturesLocs);
    shape_hints[GptModelInputIndex::tensorDeviceMap]          = static_cast<int64_t>(device_bits);
    shape_hints[GptModelInputIndex::kvCacheKernelBlockIdRank] = kernel_block_table.rank;
    shape_hints[GptModelInputIndex::kvCacheBlockIdRank]       = block_table.rank;
    shape_hints[GptModelInputIndex::requestDeadlineMsLength] =
        inputs.request_deadline_ms.defined() ? inputs.request_deadline_ms.numel() : 0;
    shape_hints[GptModelInputIndex::p2pDeadlineSourceTimeMs] = currentTimeMs();
    return shape_hints;
}

torch::Tensor makeModelInputShapeHintsTensor(const GptModelInputs& inputs) {
    const auto shape_hints = getModelInputShapeHints(inputs);
    auto tensor =
        torch::empty({static_cast<int64_t>(shape_hints.size())}, torch::TensorOptions(torch::kInt64).pinned_memory(true));
    std::copy(shape_hints.begin(), shape_hints.end(), tensor.data_ptr<int64_t>());
    return tensor;
}

std::array<int64_t, 2> decodeMtpHiddenStatesShape(int64_t total_numel, int64_t rows) {
    RTP_LLM_CHECK_WITH_INFO(total_numel >= 0,
                            "last_hidden_states total_numel must be non-negative, got %lld",
                            static_cast<long long>(total_numel));
    RTP_LLM_CHECK_WITH_INFO(
        rows >= 0, "last_hidden_states rows must be non-negative, got %lld", static_cast<long long>(rows));
    if (total_numel == 0) {
        RTP_LLM_CHECK_WITH_INFO(
            rows == 0, "empty last_hidden_states must have zero rows, got %lld", static_cast<long long>(rows));
        return {0, 0};
    }
    RTP_LLM_CHECK_WITH_INFO(rows > 0, "non-empty last_hidden_states must have a positive row count");
    RTP_LLM_CHECK_WITH_INFO(total_numel % rows == 0,
                            "last_hidden_states numel %lld is not divisible by rows %lld",
                            static_cast<long long>(total_numel),
                            static_cast<long long>(rows));
    const int64_t cols = total_numel / rows;
    RTP_LLM_CHECK_WITH_INFO(cols > 0, "non-empty last_hidden_states must have a positive column count");
    return {rows, cols};
}

std::vector<int64_t> decodeKvBlockTableShape(int64_t rank, int64_t group_num, int64_t batch_size, int64_t max_blocks) {
    RTP_LLM_CHECK_WITH_INFO(
        rank == 2 || rank == 3, "KV block-table rank must be 2 or 3, got %lld", static_cast<long long>(rank));
    RTP_LLM_CHECK_WITH_INFO(group_num >= 0 && batch_size >= 0 && max_blocks >= 0,
                            "KV block-table dimensions must be non-negative");
    if (rank == 2) {
        return {batch_size, max_blocks};
    }
    return {group_num, batch_size, max_blocks};
}

void tpSyncModelInputs(GptModelInputs&                                   inputs,
                       const ParallelismConfig&                          parallelism_config,
                       const std::function<void(GptModelInputs&, bool)>& reuse_local_inputs,
                       bool                                              refresh_reused_cache) {
    if (parallelism_config.tp_size <= 1) {
        if (reuse_local_inputs && !inputs.skip_run) {
            const bool lm_head_argmax_only = inputs.lm_head_argmax_only;
            auto physical = inputs.kv_cache_block_id;
            auto kernel   = inputs.kv_cache_kernel_block_id;
            reuse_local_inputs(inputs, !refresh_reused_cache);
            inputs.lm_head_argmax_only = lm_head_argmax_only;
            if (refresh_reused_cache) {
                inputs.kv_cache_block_id        = std::move(physical);
                inputs.kv_cache_kernel_block_id = std::move(kernel);
            }
        }
        return;
    }

    // Tags are rank-local configuration metadata. Every rank validates its local
    // set, while numeric payloads travel in the shared canonical tag order.
    const bool legacy_untagged_cache = inputs.kv_cache_group_tags.empty();
    const auto sorted_rows =
        legacy_untagged_cache ? std::vector<int64_t>{0} : sortedCacheGroupRows(inputs.kv_cache_group_tags);
    std::vector<int64_t> local_rows(sorted_rows.size());
    for (size_t i = 0; i < sorted_rows.size(); ++i) {
        local_rows[sorted_rows[i]] = static_cast<int64_t>(i);
    }
    torch::Tensor wire_blocks, wire_kernel_blocks, wire_group_types, wire_copy_mapping;
    if (parallelism_config.tp_rank == 0 && !inputs.skip_run && (!reuse_local_inputs || refresh_reused_cache)) {
        if (legacy_untagged_cache) {
            RTP_LLM_CHECK_WITH_INFO(
                (!inputs.kv_cache_block_id.defined() || inputs.kv_cache_block_id.dim() == 2)
                    && (!inputs.kv_cache_kernel_block_id.defined() || inputs.kv_cache_kernel_block_id.dim() == 2),
                "untagged cache payload only supports 2-D single-group block tables");
            RTP_LLM_CHECK_WITH_INFO(!inputs.kv_cache_update_mapping.defined()
                                        || inputs.kv_cache_update_mapping.numel() == 0,
                                    "cache update mapping requires cache group tags");
        }
        wire_blocks        = reorderCacheRows(inputs.kv_cache_block_id, sorted_rows, true);
        wire_kernel_blocks = reorderCacheRows(inputs.kv_cache_kernel_block_id, sorted_rows, true);
    }

    // The UDS-backed CPU broadcaster (used by execBroadcastCpu below) is
    // bootstrapped from Python in collective_torch._register_process_groups_to_cpp,
    // which guarantees deterministic timing across TP siblings. Cross-node TP
    // skips the init and falls back to NCCL automatically inside execBroadcastCpu.

    // first sync stage: shape hints
    auto shape_hints_t   = makeModelInputShapeHintsTensor(inputs);
    auto shape_hints_ptr = shape_hints_t.data_ptr<int64_t>();
    shape_hints_ptr[GptModelInputIndex::recordExecutionId] = inputs.record_execution_id;
    if (parallelism_config.tp_rank == 0 && reuse_local_inputs && !inputs.skip_run) {
        shape_hints_ptr[GptModelInputIndex::modelControlFlags] |= kControlReuseLocalInputs;
        if (refresh_reused_cache) {
            shape_hints_ptr[GptModelInputIndex::modelControlFlags] |= kControlRefreshReusedCache;
        }
    }

    // CPU broadcast: routed through CpuTpBroadcaster (UDS) when intra-node;
    // execBroadcastCpu's fallback path keeps the NCCL+cudaSyncAndCheck
    // contract for cross-node TP.
    execBroadcastCpu({{shape_hints_t}, 0});
    const auto source_time_ms = shape_hints_ptr[GptModelInputIndex::p2pDeadlineSourceTimeMs];
    RTP_LLM_CHECK_WITH_INFO(source_time_ms > 0, "invalid P2P deadline source clock");
    // Root request deadlines retain their identity across TP. Only local P2P
    // layer retention uses this offset; later publication cannot renew a stored horizon.
    inputs.p2p_deadline_clock_offset_ms = parallelism_config.tp_rank == 0 ? 0 : currentTimeMs() - source_time_ms;
    if (shape_hints_ptr[GptModelInputIndex::modelControlFlags] & kControlReuseLocalInputs) {
        RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(reuse_local_inputs),
                                "TP input reuse requires a committed continuation on every rank");
        auto       physical      = inputs.kv_cache_block_id;
        auto       kernel        = inputs.kv_cache_kernel_block_id;
        const bool refresh_cache = shape_hints_ptr[GptModelInputIndex::modelControlFlags] & kControlRefreshReusedCache;
        const bool lm_head_argmax_only =
            (shape_hints_ptr[GptModelInputIndex::modelControlFlags] & kControlLmHeadArgmaxOnly) != 0;
        const bool uniform_verify_lengths =
            (shape_hints_ptr[GptModelInputIndex::modelControlFlags] & kControlUniformVerify) != 0;
        reuse_local_inputs(inputs, !refresh_cache);
        inputs.lm_head_argmax_only    = lm_head_argmax_only;
        inputs.uniform_verify_lengths = uniform_verify_lengths;
        if (refresh_cache) {
            RTP_LLM_PROFILE_SCOPE("model_inputs.refresh_reused_cache");
            const auto groups         = shape_hints_ptr[GptModelInputIndex::kvCacheGroupNum];
            const auto batch          = shape_hints_ptr[GptModelInputIndex::inputLengths];
            const auto physical_width = shape_hints_ptr[GptModelInputIndex::maxBlocksPerBatch];
            const auto kernel_width   = shape_hints_ptr[GptModelInputIndex::maxKernelBlocksPerBatch];
            const auto devices        = shape_hints_ptr[GptModelInputIndex::tensorDeviceMap];
            const bool device         = devices & kDeviceBitBlockId;
            RTP_LLM_CHECK_WITH_INFO(!legacy_untagged_cache && groups == static_cast<int64_t>(sorted_rows.size())
                                        && batch > 0 && physical_width > 0 && kernel_width > 0
                                        && shape_hints_ptr[GptModelInputIndex::kvCacheBlockIdRank] == 3
                                        && shape_hints_ptr[GptModelInputIndex::kvCacheKernelBlockIdRank] == 3
                                        && device == static_cast<bool>(devices & kDeviceBitKernelBlockId)
                                        && shape_hints_ptr[GptModelInputIndex::kvCacheUpdateCopyNum] == 0,
                                    "cache-only continuation requires matching grouped tables without copy mappings");
            if (parallelism_config.tp_rank != 0) {
                auto options       = torch::TensorOptions(torch::kInt32);
                options            = device ? options.device(torch::kCUDA) : options.pinned_memory(true);
                wire_blocks        = torch::empty({groups, batch, physical_width}, options);
                wire_kernel_blocks = torch::empty({groups, batch, kernel_width}, options);
            }
            if (device) {
                execBroadcast({{wire_blocks, wire_kernel_blocks}, 0});
            } else {
                execBroadcastCpu({{wire_blocks, wire_kernel_blocks}, 0});
            }
            if (parallelism_config.tp_rank == 0) {
                inputs.kv_cache_block_id        = std::move(physical);
                inputs.kv_cache_kernel_block_id = std::move(kernel);
            } else {
                inputs.kv_cache_block_id        = reorderCacheRows(wire_blocks, local_rows, true);
                inputs.kv_cache_kernel_block_id = reorderCacheRows(wire_kernel_blocks, local_rows, true);
            }
        }
        return;
    }

    if (parallelism_config.tp_rank == 0 && !inputs.skip_run) {
        wire_group_types  = reorderCacheRows(inputs.kv_cache_group_types, sorted_rows, false);
        wire_copy_mapping = legacy_untagged_cache && inputs.kv_cache_update_mapping.defined()
                                    && inputs.kv_cache_update_mapping.numel() == 0 ?
                                inputs.kv_cache_update_mapping :
                                reorderCacheCopyRows(inputs.kv_cache_update_mapping, local_rows);
    }

    // multimodal features shape broadcast
    torch::Tensor mm_features_shape_t;
    int64_t*      mm_features_shape_ptr = nullptr;
    // extra-input (model-specific, treated as opaque flat 1-D tensors) per-tensor element count
    torch::Tensor mm_extra_input_shape_t;
    int64_t*      mm_extra_input_shape_ptr = nullptr;
    auto          checkedHint              = [&](GptModelInputIndex index, const char* name) -> int64_t {
        const auto value = shape_hints_ptr[index];
        RTP_LLM_CHECK_WITH_INFO(
            value >= 0, "tpSyncModelInputs received negative %s shape hint: %lld", name, static_cast<long long>(value));
        return value;
    };
    const auto control_flags         = static_cast<uint32_t>(shape_hints_ptr[GptModelInputIndex::modelControlFlags]);
    auto       has_flag              = [&](GptModelInputControlFlag flag) { return (control_flags & flag) != 0; };
    inputs.need_all_logits           = has_flag(GptModelInputControlFlag::kControlNeedAllLogits);
    inputs.need_all_hidden_states    = has_flag(GptModelInputControlFlag::kControlNeedAllHiddenStates);
    inputs.skip_lm_head              = shape_hints_ptr[GptModelInputIndex::skipLmHead];
    inputs.capture_hidden_states     = shape_hints_ptr[GptModelInputIndex::captureHiddenStates];
    inputs.need_moe_gating           = has_flag(GptModelInputControlFlag::kControlNeedMoeGating);
    inputs.warmup                    = has_flag(GptModelInputControlFlag::kControlWarmup);
    inputs.skip_run                  = has_flag(GptModelInputControlFlag::kControlSkipRun);
    inputs.shutdown                  = has_flag(GptModelInputControlFlag::kControlShutdown);
    inputs.is_fake_stream            = has_flag(GptModelInputControlFlag::kControlFakeStream);
    inputs.is_middle_chunk_only      = has_flag(GptModelInputControlFlag::kControlMiddleChunkOnly);
    inputs.uniform_verify_lengths    = has_flag(GptModelInputControlFlag::kControlUniformVerify);
    inputs.is_target_verify          = has_flag(GptModelInputControlFlag::kControlTargetVerify);
    inputs.is_draft_extend           = has_flag(GptModelInputControlFlag::kControlDraftExtend);
    inputs.pd_separation             = has_flag(GptModelInputControlFlag::kControlPdSeparation);
    inputs.use_opaque_kv_cache_store = has_flag(GptModelInputControlFlag::kControlOpaqueKvCacheStore);
    inputs.lm_head_argmax_only       = has_flag(GptModelInputControlFlag::kControlLmHeadArgmaxOnly);
    inputs.kv_block_stride_bytes =
        static_cast<size_t>(checkedHint(GptModelInputIndex::kvBlockStrideBytes, "kvBlockStrideBytes"));
    inputs.kv_scale_stride_bytes =
        static_cast<size_t>(checkedHint(GptModelInputIndex::kvScaleStrideBytes, "kvScaleStrideBytes"));
    inputs.seq_size_per_block =
        static_cast<size_t>(checkedHint(GptModelInputIndex::seqSizePerBlock, "seqSizePerBlock"));
    inputs.kernel_seq_size_per_block =
        static_cast<size_t>(checkedHint(GptModelInputIndex::kernelSeqSizePerBlock, "kernelSeqSizePerBlock"));
    inputs.record_execution_id = shape_hints_ptr[GptModelInputIndex::recordExecutionId];
    if (inputs.skip_run) {
        inputs.linear_replay.reset();
        inputs.kv_cache_group_tags.clear();
        inputs.kv_cache_block_id           = torch::Tensor();
        inputs.kv_cache_kernel_block_id    = torch::Tensor();
        inputs.kv_cache_group_types        = torch::Tensor();
        inputs.kv_cache_update_mapping     = torch::Tensor();
        inputs.kv_cache_copy_token_lengths = torch::Tensor();
        return;
    }

    const auto mm_spans        = checkedHint(GptModelInputIndex::mmFeaturesSpans, "mmFeaturesSpans");
    const auto engram_rows     = checkedHint(GptModelInputIndex::engramTokenWindowRows, "engramTokenWindowRows");
    const auto engram_width    = checkedHint(GptModelInputIndex::engramTokenWindowWidth, "engramTokenWindowWidth");
    const auto mm_features_num = checkedHint(GptModelInputIndex::mmFeaturesNum, "mmFeaturesNum");
    if (mm_features_num) {
        mm_features_shape_t =
            torch::empty({mm_features_num}, torch::TensorOptions(torch::kInt64).pinned_memory(true));
        mm_features_shape_ptr = mm_features_shape_t.data_ptr<int64_t>();
        for (int64_t i = 0; i < mm_features_num; ++i) {
            mm_features_shape_ptr[i] =
                inputs.multimodal_features.has_value() ? inputs.multimodal_features.value()[i].size(0) : 0;
        }
        // CPU broadcast (UDS path; fallback handles cudaSyncAndCheck).
        execBroadcastCpu({{mm_features_shape_t}, 0});
    }

    // extra-input element counts broadcast: each extra-input is an opaque flat 1-D tensor,
    // so we send its element count first ("先传shape") and allocate a 1-D buffer on non-root.
    const auto mm_extra_input_num = checkedHint(GptModelInputIndex::mmHasExtraInput, "mmHasExtraInput");
    if (mm_extra_input_num) {
        mm_extra_input_shape_t =
            torch::empty({mm_extra_input_num}, torch::TensorOptions(torch::kInt64).pinned_memory(true));
        mm_extra_input_shape_ptr = mm_extra_input_shape_t.data_ptr<int64_t>();
        for (int64_t i = 0; i < mm_extra_input_num; ++i) {
            mm_extra_input_shape_ptr[i] =
                inputs.mm_extra_input.has_value() ? inputs.mm_extra_input.value()[i].numel() : 0;
        }
        execBroadcast({{mm_extra_input_shape_t}, 0});
        execSyncCommunication(false);
        cudaSyncAndCheck();
    }

    const auto max_kernel_blocks  = checkedHint(GptModelInputIndex::maxKernelBlocksPerBatch, "maxKernelBlocksPerBatch");
    const auto max_blocks         = checkedHint(GptModelInputIndex::maxBlocksPerBatch, "maxBlocksPerBatch");
    const auto cache_keys_width   = checkedHint(GptModelInputIndex::cacheKeysWidth, "cacheKeysWidth");
    const auto kv_cache_group_num = checkedHint(GptModelInputIndex::kvCacheGroupNum, "kvCacheGroupNum");
    const auto kernel_block_table_rank =
        checkedHint(GptModelInputIndex::kvCacheKernelBlockIdRank, "kvCacheKernelBlockIdRank");
    const auto block_table_rank        = checkedHint(GptModelInputIndex::kvCacheBlockIdRank, "kvCacheBlockIdRank");
    const auto group_types_len         = checkedHint(GptModelInputIndex::kvCacheGroupTypesLen, "kvCacheGroupTypesLen");
    const auto combo_position_ids_size = checkedHint(GptModelInputIndex::comboPositionIds, "comboPositionIds");
    const auto text_tokens_mask_size   = checkedHint(GptModelInputIndex::textTokensMask, "textTokensMask");
    const auto mm_features_locs_size   = checkedHint(GptModelInputIndex::mmFeaturesLocs, "mmFeaturesLocs");
    const auto hidden_states_size      = checkedHint(GptModelInputIndex::mtpHiddenStates, "mtpHiddenStates");
    const auto request_length = checkedHint(GptModelInputIndex::gptModelRequestLength, "gptModelRequestLength");

    auto allocBuf = [&](rtp_llm::DataType       dtype,
                        std::vector<int64_t>    dims,
                        rtp_llm::AllocationType atype = rtp_llm::AllocationType::HOST) -> torch::Tensor {
        auto    torch_dtype = dataTypeToTorchType(dtype);
        int64_t numel       = 1;
        for (const auto dim : dims) {
            RTP_LLM_CHECK_WITH_INFO(
                dim >= 0, "tpSyncModelInputs cannot allocate a negative dimension: %lld", static_cast<long long>(dim));
            if (dim == 0) {
                numel = 0;
                continue;
            }
            RTP_LLM_CHECK_WITH_INFO(numel <= std::numeric_limits<int64_t>::max() / dim,
                                    "tpSyncModelInputs tensor shape numel overflow");
            numel *= dim;
        }
        const auto element_size = static_cast<int64_t>(torch::elementSize(torch_dtype));
        RTP_LLM_CHECK_WITH_INFO(element_size > 0 && numel <= std::numeric_limits<int64_t>::max() / element_size,
                                "tpSyncModelInputs tensor storage size overflow");
        auto options = torch::TensorOptions(torch_dtype);
        if (atype == rtp_llm::AllocationType::DEVICE) {
            options = options.device(torch::kCUDA);
        } else {
            /** Allocate pinned storage directly to avoid copying uninitialized CPU data. */
            options = options.pinned_memory(true);
        }
        return torch::empty(dims, options);
    };

    bool is_non_root = parallelism_config.tp_rank != 0;
    if (is_non_root) {
        // Optional multimodal fields may disappear on the next batch. Clear
        // old storage before conditional allocation, otherwise a text-only
        // batch can inherit stale MM metadata and enter the MM CP path.
        if (!text_tokens_mask_size) {
            inputs.text_tokens_mask = torch::Tensor();
        }
        if (!mm_features_locs_size) {
            inputs.mm_features_locs = torch::Tensor();
        }
        if (!mm_features_num) {
            inputs.multimodal_features.reset();
        }
        if (!mm_extra_input_num) {
            inputs.mm_extra_input.reset();
        }
        const auto replay_batch  = checkedHint(GptModelInputIndex::linearReplayBatch, "linearReplayBatch");
        const auto replay_groups = checkedHint(GptModelInputIndex::linearReplayGroups, "linearReplayGroups");
        if (replay_batch > 0) {
            inputs.linear_replay = LinearReplayInputs::allocate(replay_batch, replay_groups);
        } else {
            inputs.linear_replay.reset();
        }
        const auto context_batch_size = checkedHint(GptModelInputIndex::prefixLengths, "prefixLengths");

        // Respect the root-side device bitmap so all ranks classify tensors the
        // same way and preserve NCCL broadcast ordering.
        const uint32_t device_bits = static_cast<uint32_t>(shape_hints_ptr[GptModelInputIndex::tensorDeviceMap]);
        auto           pickAlloc   = [&](GptModelInputDeviceBit bit) {
            return (device_bits & bit) ? rtp_llm::AllocationType::DEVICE : rtp_llm::AllocationType::HOST;
        };

        inputs.combo_tokens         = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                               {checkedHint(GptModelInputIndex::comboTokens, "comboTokens")},
                                       pickAlloc(GptModelInputDeviceBit::kDeviceBitComboTokens));
        inputs.mm_features_spans    = mm_spans ? allocBuf(rtp_llm::DataType::TYPE_INT64,
                                                          {mm_spans, 3},
                                                       pickAlloc(GptModelInputDeviceBit::kDeviceBitMmFeaturesSpans)) :
                                                 torch::Tensor();
        inputs.engram_token_windows = engram_rows ?
                                          allocBuf(rtp_llm::DataType::TYPE_INT32,
                                                   {engram_rows, engram_width},
                                                   pickAlloc(GptModelInputDeviceBit::kDeviceBitEngramWindows)) :
                                          torch::Tensor();
        inputs.input_lengths        = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                               {checkedHint(GptModelInputIndex::inputLengths, "inputLengths")},
                                        pickAlloc(GptModelInputDeviceBit::kDeviceBitInputLengths));
        inputs.sequence_lengths     = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                               {checkedHint(GptModelInputIndex::sequenceLengths, "sequenceLengths")},
                                           pickAlloc(GptModelInputDeviceBit::kDeviceBitSequenceLengths));
        inputs.prefix_lengths       = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                               {context_batch_size},
                                         pickAlloc(GptModelInputDeviceBit::kDeviceBitPrefixLengths));
        const auto publish_count = checkedHint(GptModelInputIndex::cacheStorePublishStartTokens,
                                               "cacheStorePublishStartTokens");
        inputs.cache_store_publish_start_tokens = publish_count ?
            allocBuf(rtp_llm::DataType::TYPE_INT32, {publish_count}) :
            torch::Tensor();
        const auto final_count = checkedHint(GptModelInputIndex::p2pFinalPrefill, "p2pFinalPrefill");
        inputs.p2p_final_prefill = final_count ? allocBuf(rtp_llm::DataType::TYPE_BOOL, {final_count}) : torch::Tensor();
        if (max_kernel_blocks != 0) {
            // kv_cache_kernel_block_id residency follows the producer (rank 0): device only when
            // RTP_LLM_DEVICE_INPUT publishes it to CUDA. Follow the root bitmap so the packed-buffer
            // classification below stays identical across ranks (otherwise pack/unpack drifts
            // off-by-tensor and non-root unpacks garbage).
            inputs.kv_cache_kernel_block_id =
                allocBuf(rtp_llm::DataType::TYPE_INT32,
                         decodeKvBlockTableShape(kernel_block_table_rank,
                                                 kv_cache_group_num,
                                                 checkedHint(GptModelInputIndex::inputLengths, "inputLengths"),
                                                 max_kernel_blocks),
                         pickAlloc(GptModelInputDeviceBit::kDeviceBitKernelBlockId));
        } else {
            inputs.kv_cache_kernel_block_id = torch::Tensor();
        }
        const auto live_count = checkedHint(GptModelInputIndex::kvCacheCopyTokenLengths, "kvCacheCopyTokenLengths");
        inputs.kv_cache_copy_token_lengths =
            live_count ? allocBuf(rtp_llm::DataType::TYPE_INT32, {live_count}) : torch::Tensor();
        const auto copy_count          = checkedHint(GptModelInputIndex::kvCacheUpdateCopyNum, "kvCacheUpdateCopyNum");
        inputs.kv_cache_update_mapping = copy_count ?
                                             allocBuf(rtp_llm::DataType::TYPE_INT32,
                                                      {copy_count, 3},
                                                      pickAlloc(GptModelInputDeviceBit::kDeviceBitCacheUpdateMapping)) :
                                             torch::Tensor();
        if (max_blocks != 0) {
            inputs.kv_cache_block_id =
                allocBuf(rtp_llm::DataType::TYPE_INT32,
                         decodeKvBlockTableShape(block_table_rank,
                                                 kv_cache_group_num,
                                                 checkedHint(GptModelInputIndex::inputLengths, "inputLengths"),
                                                 max_blocks),
                         pickAlloc(GptModelInputDeviceBit::kDeviceBitBlockId));
            if (inputs.pd_separation) {
                inputs.cache_keys = allocBuf(rtp_llm::DataType::TYPE_INT64,
                                             {context_batch_size, cache_keys_width ? cache_keys_width : max_blocks},
                                             pickAlloc(GptModelInputDeviceBit::kDeviceBitCacheKeys));
            }
        } else {
            inputs.kv_cache_block_id = torch::Tensor();
            inputs.cache_keys        = torch::Tensor();
        }
        if (group_types_len) {
            inputs.kv_cache_group_types = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                                   {group_types_len},
                                                   pickAlloc(GptModelInputDeviceBit::kDeviceBitCacheGroupTypes));
        } else {
            inputs.kv_cache_group_types = torch::Tensor();
        }
        inputs.request_id = allocBuf(
            rtp_llm::DataType::TYPE_INT64, {request_length}, pickAlloc(GptModelInputDeviceBit::kDeviceBitRequestId));
        inputs.request_pd_separation = allocBuf(rtp_llm::DataType::TYPE_BOOL,
                                                {request_length},
                                                pickAlloc(GptModelInputDeviceBit::kDeviceBitRequestPdSeparation));
        inputs.lm_output_indexes     = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                                {checkedHint(GptModelInputIndex::lmOutputIndexes, "lmOutputIndexes")},
                                            pickAlloc(GptModelInputDeviceBit::kDeviceBitLmOutputIndexes));
        const auto deadline_length = checkedHint(GptModelInputIndex::requestDeadlineMsLength, "requestDeadlineMsLength");
        inputs.request_deadline_ms = deadline_length ?
            allocBuf(rtp_llm::DataType::TYPE_INT64, {deadline_length},
                     pickAlloc(GptModelInputDeviceBit::kDeviceBitRequestDeadlineMs)) : torch::Tensor();
        if (combo_position_ids_size) {
            inputs.combo_position_ids = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                                 {combo_position_ids_size},
                                                 pickAlloc(GptModelInputDeviceBit::kDeviceBitComboPositionIds));
        } else {
            // An in-place CP remap from the previous forward leaves a rank-local
            // vector here; the root publishing none means this pass has no position
            // ids, so the stale one must not survive on non-root ranks.
            inputs.combo_position_ids = torch::Tensor();
        }
        if (hidden_states_size) {
            // DSpARK prefill seeding makes last_hidden_states' row count
            // independent from combo_tokens, so the row count travels as its own
            // shape hint instead of being derived from the token count.
            const auto hidden_shape = decodeMtpHiddenStatesShape(
                hidden_states_size, checkedHint(GptModelInputIndex::mtpHiddenStatesRows, "mtpHiddenStatesRows"));
            inputs.last_hidden_states =
                allocBuf((rtp_llm::DataType)shape_hints_ptr[GptModelInputIndex::mtpHiddenStatesDtype],
                         {hidden_shape[0], hidden_shape[1]},
                         rtp_llm::AllocationType::DEVICE);
        } else {
            inputs.last_hidden_states = torch::Tensor();
        }
        if (text_tokens_mask_size) {
            inputs.text_tokens_mask = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                               {text_tokens_mask_size},
                                               pickAlloc(GptModelInputDeviceBit::kDeviceBitTextTokensMask));
        }
        if (mm_features_locs_size) {
            inputs.mm_features_locs = allocBuf(rtp_llm::DataType::TYPE_INT32,
                                               {mm_features_locs_size},
                                               pickAlloc(GptModelInputDeviceBit::kDeviceBitMmFeaturesLocs));
        }
        if (mm_features_num) {
            std::vector<torch::Tensor> mm_features;
            const auto                 mm_data_type =
                static_cast<rtp_llm::DataType>(shape_hints_ptr[GptModelInputIndex::mmFeaturesDtype]);
            const auto mm_cols = checkedHint(GptModelInputIndex::mmFeaturesSize, "mmFeaturesSize");
            for (int64_t mm_index = 0; mm_index < mm_features_num; ++mm_index) {
                const auto mm_rows = mm_features_shape_ptr[mm_index];
                mm_features.emplace_back(allocBuf(mm_data_type, {mm_rows, mm_cols}, rtp_llm::AllocationType::DEVICE));
            }
            inputs.multimodal_features = std::move(mm_features);
        }
        if (mm_extra_input_num) {
            std::vector<torch::Tensor> mm_extra_input;
            const auto                 extra_data_type =
                static_cast<rtp_llm::DataType>(shape_hints_ptr[GptModelInputIndex::mmExtraInputDtype]);
            for (int64_t i = 0; i < mm_extra_input_num; ++i) {
                mm_extra_input.emplace_back(
                    allocBuf(extra_data_type, {mm_extra_input_shape_ptr[i]}, rtp_llm::AllocationType::DEVICE));
            }
            inputs.mm_extra_input = std::move(mm_extra_input);
        }
    }

    if (is_non_root) {
        wire_blocks        = inputs.kv_cache_block_id;
        wire_kernel_blocks = inputs.kv_cache_kernel_block_id;
        wire_group_types   = inputs.kv_cache_group_types;
        wire_copy_mapping  = inputs.kv_cache_update_mapping;
    }

    // Collect all tensors that participate in broadcast.
    // The collect order must be deterministic and identical across all ranks.
    std::vector<torch::Tensor*> tensor_ptrs;
    auto                        collect = [&](torch::Tensor& t) {
        if (t.defined() && t.numel() > 0) {
            tensor_ptrs.push_back(&t);
        }
    };

    collect(inputs.combo_tokens);
    if (mm_spans) {
        collect(inputs.mm_features_spans);
    }
    if (engram_rows) {
        collect(inputs.engram_token_windows);
    }
    collect(inputs.input_lengths);
    collect(inputs.sequence_lengths);
    if (inputs.linear_replay) {
        for (auto* tensor : inputs.linear_replay->tensors()) {
            collect(*tensor);
        }
    }
    collect(inputs.prefix_lengths);
    collect(inputs.cache_store_publish_start_tokens);
    collect(inputs.p2p_final_prefill);
    if (max_kernel_blocks || max_blocks) {
        collect(wire_kernel_blocks);
        collect(wire_blocks);
        if (inputs.pd_separation) {
            collect(inputs.cache_keys);
        }
    }
    if (group_types_len) {
        collect(wire_group_types);
    }
    collect(wire_copy_mapping);
    collect(inputs.kv_cache_copy_token_lengths);
    collect(inputs.request_id);
    collect(inputs.request_pd_separation);
    collect(inputs.request_deadline_ms);
    collect(inputs.lm_output_indexes);
    if (combo_position_ids_size) {
        collect(inputs.combo_position_ids);
    }
    if (text_tokens_mask_size) {
        collect(inputs.text_tokens_mask);
    }
    if (mm_features_locs_size) {
        collect(inputs.mm_features_locs);
    }
    if (mm_features_num) {
        for (auto& f : inputs.multimodal_features.value()) {
            collect(f);
        }
    }
    if (mm_extra_input_num) {
        for (auto& e : inputs.mm_extra_input.value()) {
            collect(e);
        }
    }
    if (hidden_states_size) {
        collect(inputs.last_hidden_states);
    }

    // Classify tensors by device type (runtime check) and calculate packed sizes.
    // Align each entry to 16 bytes so that typed access at any offset is safe
    // and GPU memory coalescing / NCCL transfers stay on fast paths.
    constexpr int64_t kPackAlignment = 16;
    auto              align_up       = [](int64_t size, int64_t alignment) -> int64_t {
        RTP_LLM_CHECK_WITH_INFO(size >= 0 && alignment > 0, "tpSyncModelInputs invalid packed-buffer alignment input");
        RTP_LLM_CHECK_WITH_INFO(size <= std::numeric_limits<int64_t>::max() - (alignment - 1),
                                "tpSyncModelInputs packed-buffer alignment overflow");
        return (size + alignment - 1) & ~(alignment - 1);
    };

    struct PackEntry {
        torch::Tensor* tensor;
        int64_t        offset;
        int64_t        nbytes;
    };
    std::vector<PackEntry> cpu_entries, gpu_entries;
    int64_t                cpu_total_bytes = 0, gpu_total_bytes = 0;

    for (auto* tp : tensor_ptrs) {
        const auto raw_nbytes = tp->nbytes();
        RTP_LLM_CHECK_WITH_INFO(raw_nbytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                                "tpSyncModelInputs tensor byte size exceeds int64");
        const auto nb      = static_cast<int64_t>(raw_nbytes);
        const auto aligned = align_up(nb, kPackAlignment);
        if (tp->is_cuda()) {
            gpu_entries.push_back({tp, gpu_total_bytes, nb});
            RTP_LLM_CHECK_WITH_INFO(gpu_total_bytes <= std::numeric_limits<int64_t>::max() - aligned,
                                    "tpSyncModelInputs GPU packed-buffer size overflow");
            gpu_total_bytes += aligned;
        } else {
            cpu_entries.push_back({tp, cpu_total_bytes, nb});
            RTP_LLM_CHECK_WITH_INFO(cpu_total_bytes <= std::numeric_limits<int64_t>::max() - aligned,
                                    "tpSyncModelInputs CPU packed-buffer size overflow");
            cpu_total_bytes += aligned;
        }
    }

    bool is_root = parallelism_config.tp_rank == 0;

    // Allocate one packed buffer per device type.
    // CPU buffer uses pinned memory (required by NCCL for host-side broadcast).
    torch::Tensor cpu_packed, gpu_packed;

    if (cpu_total_bytes > 0) {
        cpu_packed = torch::empty({cpu_total_bytes}, torch::TensorOptions(torch::kUInt8).pinned_memory(true));
        if (is_root) {
            auto* base = static_cast<uint8_t*>(cpu_packed.data_ptr());
            for (auto& e : cpu_entries) {
                if (e.tensor->is_contiguous()) {
                    std::memcpy(base + e.offset, e.tensor->data_ptr(), e.nbytes);
                } else {
                    auto contig = e.tensor->contiguous();
                    std::memcpy(base + e.offset, contig.data_ptr(), e.nbytes);
                }
            }
        }
    }

    if (gpu_total_bytes > 0) {
        const auto target_dev = gpu_entries.front().tensor->device();
        gpu_packed            = torch::empty({gpu_total_bytes}, torch::TensorOptions(torch::kUInt8).device(target_dev));
        if (is_root) {
            auto*              packed_base = static_cast<uint8_t*>(gpu_packed.data_ptr());
            FusedD2DCopyParams fused_params;
            auto               flush_fused_copy = [&]() {
                if (fused_params.num_copies > 0) {
                    fusedCopy(fused_params);
                    fused_params.clear();
                }
            };
            for (auto& e : gpu_entries) {
                if (e.tensor->is_contiguous()) {
                    if (fused_params.num_copies == MAX_FUSED_D2D_COPIES) {
                        flush_fused_copy();
                    }
                    fused_params.add(e.tensor->data_ptr(), packed_base + e.offset, static_cast<size_t>(e.nbytes));
                    continue;
                }

                // Preserve the old logical-order copy for rare non-contiguous tensors.
                flush_fused_copy();
                auto contig    = e.tensor->contiguous();
                auto src_bytes = torch::from_blob(
                    contig.data_ptr(), {e.nbytes}, torch::TensorOptions(torch::kUInt8).device(contig.device()));
                gpu_packed.narrow(0, e.offset, e.nbytes).copy_(src_bytes);
            }
            flush_fused_copy();
        }
    }

    // Broadcast at most 2 packed buffers instead of N individual tensors.
    if (cpu_packed.defined()) {
        execBroadcastCpu({{cpu_packed}, 0});
    }

    if (gpu_packed.defined()) {
        // gpu no need to sync communication
        execBroadcast({{gpu_packed}, 0});
    }

    // Unpack from packed buffers back to each tensor's original storage.
    if (!is_root) {
        if (cpu_total_bytes > 0) {
            auto* base = static_cast<const uint8_t*>(cpu_packed.data_ptr());
            for (auto& e : cpu_entries) {
                std::memcpy(e.tensor->data_ptr(), base + e.offset, e.nbytes);
            }
        }
        if (gpu_total_bytes > 0) {
            auto*              packed_base = static_cast<uint8_t*>(gpu_packed.data_ptr());
            FusedD2DCopyParams fused_params;
            auto               flush_fused_copy = [&]() {
                if (fused_params.num_copies > 0) {
                    fusedCopy(fused_params);
                    fused_params.clear();
                }
            };
            for (auto& e : gpu_entries) {
                if (e.tensor->is_contiguous()) {
                    if (fused_params.num_copies == MAX_FUSED_D2D_COPIES) {
                        flush_fused_copy();
                    }
                    fused_params.add(packed_base + e.offset, e.tensor->data_ptr(), static_cast<size_t>(e.nbytes));
                    continue;
                }

                flush_fused_copy();
                auto src_tensor = torch::from_blob(packed_base + e.offset, e.tensor->sizes(), e.tensor->options());
                e.tensor->copy_(src_tensor);
            }
            flush_fused_copy();
        }
    }

    // Receiver checks happen only after all agreed collectives have finished.
    const bool has_cache_payload =
        max_blocks || max_kernel_blocks || group_types_len || shape_hints_ptr[GptModelInputIndex::kvCacheUpdateCopyNum];
    if (!has_cache_payload) {
        inputs.kv_cache_group_tags.clear();
        inputs.kv_cache_block_id           = torch::Tensor();
        inputs.kv_cache_kernel_block_id    = torch::Tensor();
        inputs.kv_cache_group_types        = torch::Tensor();
        inputs.kv_cache_update_mapping     = torch::Tensor();
        inputs.kv_cache_copy_token_lengths = torch::Tensor();
    } else {
        RTP_LLM_CHECK_WITH_INFO(legacy_untagged_cache || kv_cache_group_num == static_cast<int64_t>(sorted_rows.size()),
                                "TP cache payload group count differs from configured identities (groups)");
        if (is_non_root) {
            inputs.kv_cache_block_id        = reorderCacheRows(wire_blocks, local_rows, true);
            inputs.kv_cache_kernel_block_id = reorderCacheRows(wire_kernel_blocks, local_rows, true);
            inputs.kv_cache_group_types     = reorderCacheRows(wire_group_types, local_rows, false);
            inputs.kv_cache_update_mapping  = reorderCacheCopyRows(wire_copy_mapping, sorted_rows);
        }
    }
}

}  // namespace rtp_llm
