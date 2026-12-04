#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalInputUtils.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif

namespace rtp_llm {
namespace mtp {
namespace {
torch::Tensor
shiftedMtpTokenField(const torch::Tensor& field, const torch::Tensor& input_lengths_cpu, int32_t append_value) {
    if (!field.defined() || field.numel() == 0) {
        return field;
    }
    RTP_LLM_CHECK_WITH_INFO(field.scalar_type() == torch::kInt32,
                            "MTP multimodal token field must be int32, got %s",
                            c10::toString(field.scalar_type()));
    RTP_LLM_CHECK_WITH_INFO(input_lengths_cpu.device().is_cpu() && input_lengths_cpu.dim() == 1
                                && input_lengths_cpu.scalar_type() == torch::kInt32,
                            "MTP input_lengths must be a CPU 1-D int32 tensor");
    auto source                = field.is_cuda() ? field.cpu() : field;
    source                     = source.contiguous();
    const int64_t total_tokens = source.numel();
    int64_t       length_sum   = 0;
    const auto*   lengths      = input_lengths_cpu.data_ptr<int32_t>();
    for (int64_t i = 0; i < input_lengths_cpu.numel(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(
            lengths[i] > 0, "MTP input length must be positive, got %d at request %ld", lengths[i], i);
        length_sum += lengths[i];
    }
    RTP_LLM_CHECK_WITH_INFO(length_sum == total_tokens,
                            "MTP token field length mismatch: field=%ld input_lengths=%ld",
                            total_tokens,
                            length_sum);

    auto output =
        torch::empty({total_tokens}, torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    const auto* src    = source.data_ptr<int32_t>();
    auto*       dst    = output.data_ptr<int32_t>();
    int64_t     offset = 0;
    for (int64_t request = 0; request < input_lengths_cpu.numel(); ++request) {
        const int64_t length = lengths[request];
        if (length > 1) {
            std::memcpy(dst + offset, src + offset + 1, static_cast<size_t>(length - 1) * sizeof(int32_t));
        }
        dst[offset + length - 1] = append_value;
        offset += length;
    }
    return field.is_cuda() ? output.to(field.device(), /*non_blocking=*/true) : output;
}

void shiftMtpMultimodalLocations(GptModelInputs&      model_input,
                                 const torch::Tensor& input_lengths_cpu,
                                 TensorHolder&        host_holder) {
    const bool has_features = model_input.multimodal_features.has_value() && !model_input.multimodal_features->empty();
    const bool has_locs     = model_input.mm_features_locs.defined() && model_input.mm_features_locs.numel() > 0;
    if (!has_features && !has_locs) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(has_features && has_locs,
                            "MTP multimodal features and mm_features_locs must be provided together");
    RTP_LLM_CHECK_WITH_INFO(input_lengths_cpu.device().is_cpu() && input_lengths_cpu.scalar_type() == torch::kInt32
                                && input_lengths_cpu.dim() == 1,
                            "MTP input_lengths must be a CPU 1-D int32 tensor");

    auto locs =
        model_input.mm_features_locs.is_cuda() ? model_input.mm_features_locs.cpu() : model_input.mm_features_locs;
    locs = locs.contiguous();
    RTP_LLM_CHECK_WITH_INFO(locs.scalar_type() == torch::kInt32 && locs.dim() == 1,
                            "MTP mm_features_locs must be a 1-D int32 tensor");
    const auto& features = model_input.multimodal_features.value();
    RTP_LLM_CHECK_WITH_INFO(locs.numel() == static_cast<int64_t>(features.size()),
                            "MTP multimodal feature/location count mismatch: features=%zu locs=%ld",
                            features.size(),
                            locs.numel());
    const bool  has_extra_input = model_input.mm_extra_input.has_value() && !model_input.mm_extra_input->empty();
    const auto* extra_input     = has_extra_input ? &model_input.mm_extra_input.value() : nullptr;
    RTP_LLM_CHECK_WITH_INFO(!has_extra_input || extra_input->size() == features.size(),
                            "MTP mm_extra_input count mismatch: extra_input=%zu features=%zu",
                            extra_input ? extra_input->size() : 0,
                            features.size());
    const bool    has_spans = model_input.mm_features_spans.defined();
    torch::Tensor spans_cpu;
    if (has_spans) {
        RTP_LLM_CHECK_WITH_INFO(model_input.mm_features_spans.dim() == 2
                                    && model_input.mm_features_spans.size(1) == 3
                                    && model_input.mm_features_spans.scalar_type() == torch::kInt64
                                    && model_input.mm_features_spans.size(0) == static_cast<int64_t>(features.size()),
                                "MTP mm_features_spans must be [features=%zu, 3] int64",
                                features.size());
        spans_cpu = (model_input.mm_features_spans.is_cuda() ? model_input.mm_features_spans.cpu() :
                                                               model_input.mm_features_spans)
                        .contiguous();
    }

    std::vector<int64_t> request_starts(input_lengths_cpu.numel() + 1, 0);
    const auto*          lengths = input_lengths_cpu.data_ptr<int32_t>();
    for (int64_t request = 0; request < input_lengths_cpu.numel(); ++request) {
        RTP_LLM_CHECK_WITH_INFO(lengths[request] > 0,
                                "MTP input length must be positive, got %d at request %ld",
                                lengths[request],
                                request);
        request_starts[request + 1] = request_starts[request] + lengths[request];
    }

    std::vector<torch::Tensor> shifted_features;
    std::vector<torch::Tensor> shifted_extra_input;
    std::vector<int32_t>       shifted_locs;
    std::vector<int64_t>       shifted_spans;
    shifted_features.reserve(features.size());
    shifted_locs.reserve(features.size());
    if (has_extra_input) {
        shifted_extra_input.reserve(extra_input->size());
    }
    if (has_spans) {
        shifted_spans.reserve(features.size() * 3);
    }

    const auto* src_locs  = locs.data_ptr<int32_t>();
    const auto* src_spans = has_spans ? spans_cpu.data_ptr<int64_t>() : nullptr;
    for (int64_t feature_idx = 0; feature_idx < locs.numel(); ++feature_idx) {
        const auto& feature = features[feature_idx];
        RTP_LLM_CHECK_WITH_INFO(feature.defined() && feature.dim() == 2,
                                "MTP multimodal feature %ld must be a defined 2-D tensor",
                                feature_idx);
        const int64_t feature_start = src_locs[feature_idx];
        const int64_t feature_len   = feature.size(0);
        const int64_t feature_end   = feature_start + feature_len;
        RTP_LLM_CHECK_WITH_INFO(feature_start >= 0 && feature_len > 0,
                                "MTP multimodal feature %ld has invalid range [%ld,%ld)",
                                feature_idx,
                                feature_start,
                                feature_end);
        int64_t owner = -1;
        for (int64_t request = 0; request < input_lengths_cpu.numel(); ++request) {
            if (feature_start >= request_starts[request] && feature_start < request_starts[request + 1]) {
                owner = request;
                break;
            }
        }
        RTP_LLM_CHECK_WITH_INFO(owner >= 0,
                                "MTP multimodal feature %ld [%ld,%ld) does not overlap any request",
                                feature_idx,
                                feature_start,
                                feature_end);
        RTP_LLM_CHECK_WITH_INFO(feature_end <= request_starts[owner + 1],
                                "MTP multimodal feature %ld [%ld,%ld) crosses request %ld boundary [%ld,%ld)",
                                feature_idx,
                                feature_start,
                                feature_end,
                                owner,
                                request_starts[owner],
                                request_starts[owner + 1]);

        /** MTP drops each request's first token. If a feature starts there,
         * drop its corresponding first row to preserve token-feature alignment. */
        const bool    starts_at_request = feature_start == request_starts[owner];
        const int64_t feature_offset    = starts_at_request ? 1 : 0;
        const int64_t shifted_len       = feature_len - feature_offset;
        if (shifted_len <= 0) {
            continue;
        }

        shifted_features.emplace_back(feature.slice(0, feature_offset, feature_len).contiguous());
        shifted_locs.emplace_back(static_cast<int32_t>(starts_at_request ? feature_start : feature_start - 1));
        if (has_spans) {
            const int64_t* row = src_spans + feature_idx * 3;
            shifted_spans.push_back(row[0]);
            shifted_spans.push_back(row[1]);
            shifted_spans.push_back(row[2]);
        }
        if (has_extra_input) {
            shifted_extra_input.emplace_back(
                sliceMultimodalExtraInput((*extra_input)[feature_idx], feature, feature_offset, feature_len));
        }
    }

    auto shifted_locs_cpu = torch::empty({static_cast<int64_t>(shifted_locs.size())},
                                         torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    if (!shifted_locs.empty()) {
        std::memcpy(shifted_locs_cpu.data_ptr<int32_t>(), shifted_locs.data(), shifted_locs.size() * sizeof(int32_t));
    }
    if (!shifted_features.empty()) {
        model_input.multimodal_features = std::move(shifted_features);
    } else {
        model_input.multimodal_features.reset();
    }
    if (!shifted_extra_input.empty()) {
        model_input.mm_extra_input = std::move(shifted_extra_input);
    } else {
        model_input.mm_extra_input.reset();
    }
    if (model_input.mm_features_locs.is_cuda()) {
        host_holder.hold_host(shifted_locs_cpu);
        model_input.mm_features_locs =
            shifted_locs_cpu.to(model_input.mm_features_locs.device(), /*non_blocking=*/true);
    } else {
        host_holder.hold_host(shifted_locs_cpu);
        model_input.mm_features_locs = std::move(shifted_locs_cpu);
    }
    if (has_spans) {
        const int64_t span_rows = static_cast<int64_t>(shifted_locs.size());
        auto          shifted_spans_cpu =
            torch::empty({span_rows, 3}, torch::TensorOptions(torch::kInt64).device(torch::kCPU).pinned_memory(true));
        if (span_rows > 0) {
            std::memcpy(
                shifted_spans_cpu.data_ptr<int64_t>(), shifted_spans.data(), shifted_spans.size() * sizeof(int64_t));
        }
        host_holder.hold_host(shifted_spans_cpu);
        if (model_input.mm_features_spans.is_cuda()) {
            model_input.mm_features_spans =
                shifted_spans_cpu.to(model_input.mm_features_spans.device(), /*non_blocking=*/true);
        } else {
            model_input.mm_features_spans = std::move(shifted_spans_cpu);
        }
    }
}

torch::Tensor toCudaInt32(const torch::Tensor& tensor, TensorHolder& host_holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }
    host_holder.hold_host(tensor);
    return tensor.to(torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA), /*non_blocking=*/true);
}

void applySpecLogitsAcceptLenCap(const SpecLogitsVerifyRunner::LaunchResult& verify_result,
                                 torch::Tensor                               target_token_ids,
                                 speculative::SpeculativeSamplerOutput&      accepted) {
    auto cap_src = verify_result.spec_cap_gpu;
    if (!cap_src.defined()) {
        cap_src = verify_result.spec_cap_cpu;
    }
    if (!cap_src.defined()) {
        return;
    }
    auto&      accept_tokens = accepted.accept_tokens;
    auto&      accept_len    = accepted.accept_len;
    const auto batch_size    = accept_tokens.size(0);
    const auto propose_step  = accept_tokens.size(1) - 1;
    RTP_LLM_CHECK_WITH_INFO(accept_len.defined() && accept_len.is_cuda(), "spec logits cap requires CUDA accept_len");

    if (verify_result.ready_event) {
        verify_result.ready_event->block(cuda_graph::graphGetCurrentStream());
    }
    if (!cap_src.is_cuda()) {
        cap_src = cap_src.to(accept_len.device());
    }
#if USING_CUDA
    c10::cuda::CUDACachingAllocator::recordStream(cap_src.storage().data_ptr(),
                                                  at::cuda::getCurrentCUDAStream(cap_src.device().index()));
#endif
    auto cap_gpu      = cap_src.to(accept_len.options());
    auto cap_plus_one = cap_gpu + 1;
    accept_len        = torch::minimum(accept_len, cap_plus_one);

    RTP_LLM_CHECK_WITH_INFO(accept_tokens.defined() && accept_tokens.is_cuda(),
                            "spec logits cap requires CUDA accept_tokens");
    RTP_LLM_CHECK_WITH_INFO(target_token_ids.defined(), "spec logits cap requires target sampler token_ids");
    if (!target_token_ids.is_cuda()) {
        target_token_ids = target_token_ids.to(accept_tokens.device(), /*non_blocking=*/true);
    }
    const int64_t token_stride  = target_token_ids.size(1);
    auto          target_tokens = target_token_ids.reshape({batch_size, propose_step + 1, token_stride})
                             .select(2, token_stride - 1)
                             .to(accept_tokens.options());
    auto cap_index   = cap_src.to(torch::TensorOptions().device(accept_tokens.device()).dtype(torch::kLong));
    auto replacement = target_tokens.gather(1, cap_index.unsqueeze(1));

    auto cols =
        torch::arange(propose_step + 1, torch::TensorOptions().device(accept_tokens.device()).dtype(torch::kLong))
            .unsqueeze(0)
            .expand({batch_size, propose_step + 1});
    auto replace_mask =
        (cap_gpu < propose_step).unsqueeze(1) & (accept_len > cap_gpu).unsqueeze(1) & (cols == cap_index.unsqueeze(1));
    accept_tokens = torch::where(replace_mask, replacement.expand({batch_size, propose_step + 1}), accept_tokens);
}

torch::Tensor compactAcceptedPositionIds(const torch::Tensor&    combo_position_ids,
                                         const std::vector<int>& accept_lens,
                                         size_t                  total_accept_len,
                                         size_t                  position_id_len_factor,
                                         int64_t                 tokens_per_request) {
    if (!combo_position_ids.defined()) {
        return torch::Tensor();
    }

    auto compact_position_ids =
        torch::empty({(int64_t)(total_accept_len * position_id_len_factor)}, torch::kInt32).pin_memory();
    const int* src_position_ids = combo_position_ids.data_ptr<int>();
    int*       dst_position_ids = compact_position_ids.data_ptr<int>();

    int token_offset = 0;
    for (size_t i = 0; i < accept_lens.size(); ++i) {
        for (int step = 0; step < accept_lens[i]; ++step) {
            memcpy(dst_position_ids + (token_offset + step) * position_id_len_factor,
                   src_position_ids + (i * tokens_per_request + step) * position_id_len_factor,
                   position_id_len_factor * sizeof(int));
        }
        token_offset += accept_lens[i];
    }

    return compact_position_ids;
}

bool reduceDSparkCacheStoreStatus(bool local_ok, int tp_size, const torch::Stream& sync_stream, torch::Tensor& status) {
    if (tp_size <= 1) {
        return local_ok;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dspark_cache_store_tp_sync)");
    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(sync_stream));
    RTP_LLM_CHECK_WITH_INFO(status.defined(), "DSpARK cache-store TP status buffer is not initialized");
    status.fill_(local_ok ? 1 : 0);
    auto global_status = execAllReduce({status, ReduceOp::Min, ParallelMode::TP}).buffer;
    return global_status.item<int32_t>() != 0;
}

}  // namespace

void applyCacheStrideToModelInput(GptModelInputs& model_input, const CacheConfig& cache_config) {
    model_input.kv_block_stride_bytes = 0;
    model_input.kv_scale_stride_bytes = 0;
    if (cache_config.groupNums() == 1) {
        const auto& group                 = cache_config.topology().groups().front();
        model_input.kv_block_stride_bytes = group.kvBlockStrideBytes();
        model_input.kv_scale_stride_bytes = group.kvScaleStrideBytes();
    }
}

torch::Tensor makeEngramVerifyWindows(const torch::Tensor& anchor, const torch::Tensor& tokens) {
    RTP_LLM_CHECK_WITH_INFO(anchor.dim() == 2 && anchor.size(1) == 4 && tokens.dim() == 2
                                && anchor.size(0) == tokens.size(0),
                            "invalid Engram verify history");
    auto chronological = torch::cat({anchor.narrow(1, 1, 3).flip({1}), tokens}, 1);
    return chronological.unfold(1, 4, 1).flip({2}).contiguous().reshape({tokens.numel(), 4});
}

void maybeOverrideLastHiddenWithMtpBuffer(GptModelOutputs& model_output, ModelBase& source, int64_t hidden_rows) {
    if (model_output.mtp_target_hidden_states.defined()) {
        RTP_LLM_CHECK_WITH_INFO(hidden_rows <= 0 || model_output.mtp_target_hidden_states.size(0) == hidden_rows,
                                "MTP target hidden output rows mismatch: got %ld, expected %ld",
                                model_output.mtp_target_hidden_states.size(0),
                                hidden_rows);
        model_output.all_hidden_states = model_output.mtp_target_hidden_states;
        return;
    }
    if (hidden_rows == 0) {
        if (!model_output.all_hidden_states.defined() || model_output.all_hidden_states.size(0) == 0) {
            return;
        }
        hidden_rows = model_output.all_hidden_states.size(0);
    }
    auto hidden_states = source.getMtpTargetHiddenStates(hidden_rows);
    if (hidden_states.defined() && hidden_states.numel() > 0) {
        model_output.all_hidden_states = std::move(hidden_states);
    }
}

void runRejectionSampling(speculative::SpeculativeSampler&              sampler,
                          const speculative::SpeculativeSamplingParams& params,
                          SamplerOutput&                                draft_sampler_output,
                          SamplerOutput&                                target_sampler_output,
                          const SpecLogitsVerifyRunner::LaunchResult&   verify_result,
                          speculative::SpeculativeSamplerOutput&        output) {
    output                  = sampler.forward(params, draft_sampler_output, target_sampler_output);
    output.processor_errors = verify_result.processor_errors;
    applySpecLogitsAcceptLenCap(verify_result, target_sampler_output.token_ids, output);
    output.accept_tokens_cpu = output.accept_tokens.to(torch::kCPU, /*non_blocking=*/true);
    output.accept_len_cpu    = output.accept_len.to(torch::kCPU, /*non_blocking=*/true);
    output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    if (verify_result.consumed_event) {
        verify_result.consumed_event->record(cuda_graph::graphGetCurrentStream());
    }
}

AcceptedTokens getHostAcceptedTokens(const speculative::SpeculativeSamplerOutput& output, bool wait_for_transfer) {
    if (wait_for_transfer) {
        output.transfer_done_event->synchronize();
    }
    return {output.accept_tokens_cpu.defined() ? output.accept_tokens_cpu : output.accept_tokens.cpu(),
            output.accept_len_cpu.defined() ? output.accept_len_cpu : output.accept_len.cpu()};
}

DraftInputLayout selectDraftInputLayout(bool device_state_enabled) {
    return device_state_enabled ? DraftInputLayout::FIXED_WIDTH : DraftInputLayout::COMPACT;
}

ShiftedMultimodalInputs buildShiftedMultimodalInputsForDraftPrefill(const StreamGroups& stream_groups,
                                                                    int64_t             expected_combo_tokens,
                                                                    bool                mask_was_defined,
                                                                    bool                spans_was_defined,
                                                                    TensorHolder&       host_holder,
                                                                    bool                prefer_cuda_features) {
    const auto all_streams  = stream_groups.allStreams();
    int64_t    total_tokens = 0;
    for (const auto& stream : all_streams) {
        const int64_t chunk_len = stream->isContextStream() ?
                                      static_cast<int64_t>(stream->contextLength()) :
                                      static_cast<int64_t>(stream->currentExecuteTokens(0).size());
        total_tokens += static_cast<int64_t>(stream->nextBatchSize()) * chunk_len;
    }
    if (expected_combo_tokens >= 0) {
        RTP_LLM_CHECK_WITH_INFO(expected_combo_tokens == total_tokens,
                                "MTP draft shifted multimodal token count mismatch: combo=%ld streams=%ld",
                                expected_combo_tokens,
                                total_tokens);
    }

    const auto    pinned_i32 = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    const auto    pinned_i64 = torch::TensorOptions(torch::kInt64).pinned_memory(true);
    torch::Tensor shifted_mask_cpu;
    int32_t*      shifted_mask_ptr = nullptr;
    if (mask_was_defined && total_tokens > 0) {
        shifted_mask_cpu = torch::ones({total_tokens}, pinned_i32);
        shifted_mask_ptr = shifted_mask_cpu.data_ptr<int32_t>();
    }

    std::vector<torch::Tensor> shifted_features;
    std::vector<torch::Tensor> shifted_extra_input;
    std::vector<int32_t>       shifted_locs;
    std::vector<int64_t>       shifted_spans;

    int64_t token_offset    = 0;
    int64_t prefill_req_idx = 0;
    for (const auto& stream : all_streams) {
        const bool    is_context  = stream->isContextStream();
        const int64_t chunk_start = stream->prefixLength();
        const int64_t chunk_len   = is_context ? static_cast<int64_t>(stream->contextLength()) :
                                                 static_cast<int64_t>(stream->currentExecuteTokens(0).size());
        const int64_t chunk_end   = chunk_start + chunk_len;
        const bool    middle      = is_context && stream->isMiddleChunk();

        for (int stream_row = 0; stream_row < stream->nextBatchSize(); ++stream_row) {
            if (is_context) {
                const int64_t win_start = chunk_start + 1;
                const int64_t win_end   = middle ? (chunk_end + 1) : chunk_end;
                if (shifted_mask_ptr != nullptr && win_end > win_start) {
                    const auto mask_slice = stream->textTokensMaskRange(win_start, win_end);
                    RTP_LLM_CHECK_WITH_INFO(mask_slice.size() <= static_cast<size_t>(win_end - win_start),
                                            "MTP draft text_tokens_mask slice size %zu exceeds window %ld for stream %ld",
                                            mask_slice.size(),
                                            win_end - win_start,
                                            stream->streamId());
                    if (!mask_slice.empty()) {
                        std::memcpy(
                            shifted_mask_ptr + token_offset, mask_slice.data(), mask_slice.size() * sizeof(int32_t));
                    }
                }

                const auto mm_features    = stream->multimodalFeatures();
                const auto mm_locs        = stream->multimodalLocations();
                const auto mm_extra_input = stream->multimodalExtraInput();
                if (!mm_features.empty() && mm_locs.defined() && win_end > win_start) {
                    RTP_LLM_CHECK_WITH_INFO(mm_locs.numel() == static_cast<int64_t>(mm_features.size()),
                                            "mm_locs count %ld != mm_features count %zu for stream %ld",
                                            mm_locs.numel(),
                                            mm_features.size(),
                                            stream->streamId());
                    RTP_LLM_CHECK_WITH_INFO(mm_extra_input.empty() || mm_extra_input.size() == mm_features.size(),
                                            "mm_extra_input count %zu != mm_features count %zu for stream %ld",
                                            mm_extra_input.size(),
                                            mm_features.size(),
                                            stream->streamId());
                    const auto* mm_locs_data = mm_locs.data_ptr<int32_t>();
                    if (mm_locs.numel() > 1) {
                        RTP_LLM_CHECK_WITH_INFO(std::is_sorted(mm_locs_data, mm_locs_data + mm_locs.numel()),
                                                "mm_locs must be sorted in ascending order for draft chunk shift");
                    }
                    for (int i = 0; i < static_cast<int>(mm_features.size()); ++i) {
                        const auto&   mm_feature    = mm_features[i];
                        const int64_t feature_len   = mm_feature.size(0);
                        const int64_t feature_loc   = mm_locs_data[i];
                        const int64_t feature_end   = feature_loc + feature_len;
                        const int64_t overlap_start = std::max<int64_t>(feature_loc, win_start);
                        const int64_t overlap_end   = std::min<int64_t>(feature_end, win_end);
                        if (overlap_start >= overlap_end) {
                            continue;
                        }
                        const int64_t slice_start     = overlap_start - feature_loc;
                        const int64_t slice_end       = overlap_end - feature_loc;
                        auto          current_feature = mm_feature.slice(0, slice_start, slice_end).contiguous();
                        if (!current_feature.is_cuda() && prefer_cuda_features) {
                            host_holder.hold_host(current_feature);
                            shifted_features.emplace_back(current_feature.to(torch::kCUDA, /*non_blocking=*/true));
                        } else {
                            if (!current_feature.is_cuda()) {
                                host_holder.hold_host(current_feature);
                            }
                            shifted_features.emplace_back(std::move(current_feature));
                        }
                        shifted_locs.push_back(static_cast<int32_t>(token_offset + (overlap_start - win_start)));
                        shifted_spans.push_back(prefill_req_idx);
                        shifted_spans.push_back(feature_loc);
                        shifted_spans.push_back(feature_end);

                        if (!mm_extra_input.empty()) {
                            auto current_extra_input =
                                sliceMultimodalExtraInput(mm_extra_input[i], mm_feature, slice_start, slice_end);
                            if (!current_extra_input.is_cuda() && prefer_cuda_features) {
                                host_holder.hold_host(current_extra_input);
                                shifted_extra_input.emplace_back(
                                    current_extra_input.to(torch::kCUDA, /*non_blocking=*/true));
                            } else {
                                if (!current_extra_input.is_cuda()) {
                                    host_holder.hold_host(current_extra_input);
                                }
                                shifted_extra_input.emplace_back(std::move(current_extra_input));
                            }
                        }
                    }
                }
                ++prefill_req_idx;
            }
            token_offset += chunk_len;
        }
    }

    ShiftedMultimodalInputs result;
    if (shifted_mask_cpu.defined()) {
        host_holder.hold_host(shifted_mask_cpu);
        result.text_tokens_mask = std::move(shifted_mask_cpu);
    }
    result.multimodal_features = std::move(shifted_features);
    result.mm_extra_input      = std::move(shifted_extra_input);

    auto shifted_locs_cpu = torch::empty({static_cast<int64_t>(shifted_locs.size())}, pinned_i32);
    if (!shifted_locs.empty()) {
        std::memcpy(shifted_locs_cpu.data_ptr<int32_t>(), shifted_locs.data(), shifted_locs.size() * sizeof(int32_t));
    }
    host_holder.hold_host(shifted_locs_cpu);
    result.mm_features_locs = std::move(shifted_locs_cpu);

    if (spans_was_defined) {
        const int64_t span_rows         = static_cast<int64_t>(shifted_locs.size());
        auto          shifted_spans_cpu = torch::empty({span_rows, 3}, pinned_i64);
        if (span_rows > 0) {
            std::memcpy(
                shifted_spans_cpu.data_ptr<int64_t>(), shifted_spans.data(), shifted_spans.size() * sizeof(int64_t));
        }
        host_holder.hold_host(shifted_spans_cpu);
        result.mm_features_spans = std::move(shifted_spans_cpu);
    }
    return result;
}

void applyShiftedMultimodalInputsForDraftPrefill(GptModelInputs&                model_input,
                                                 const ShiftedMultimodalInputs& shifted,
                                                 TensorHolder&                  host_holder,
                                                 bool                           prefer_cuda_features) {
    const bool        mask_was_cuda     = model_input.text_tokens_mask.defined() && model_input.text_tokens_mask.is_cuda();
    const bool        locs_was_cuda     = model_input.mm_features_locs.defined() && model_input.mm_features_locs.is_cuda();
    const bool        spans_was_defined = model_input.mm_features_spans.defined();
    const bool        spans_was_cuda    = spans_was_defined && model_input.mm_features_spans.is_cuda();
    const c10::Device mask_device  = mask_was_cuda ? model_input.text_tokens_mask.device() : torch::Device(torch::kCPU);
    const c10::Device locs_device  = locs_was_cuda ? model_input.mm_features_locs.device() : torch::Device(torch::kCPU);
    const c10::Device spans_device = spans_was_cuda ? model_input.mm_features_spans.device() : torch::Device(torch::kCPU);

    if (shifted.text_tokens_mask.defined()) {
        if (mask_was_cuda && !shifted.text_tokens_mask.is_cuda()) {
            host_holder.hold_host(shifted.text_tokens_mask);
            model_input.text_tokens_mask = shifted.text_tokens_mask.to(mask_device, /*non_blocking=*/true);
        } else {
            if (!shifted.text_tokens_mask.is_cuda()) {
                host_holder.hold_host(shifted.text_tokens_mask);
            }
            model_input.text_tokens_mask = shifted.text_tokens_mask;
        }
    }

    if (!shifted.multimodal_features.empty()) {
        std::vector<torch::Tensor> features;
        features.reserve(shifted.multimodal_features.size());
        for (const auto& f : shifted.multimodal_features) {
            if (!f.is_cuda() && prefer_cuda_features) {
                host_holder.hold_host(f);
                features.emplace_back(f.to(torch::kCUDA, /*non_blocking=*/true));
            } else {
                if (!f.is_cuda()) {
                    host_holder.hold_host(f);
                }
                features.emplace_back(f);
            }
        }
        model_input.multimodal_features = std::move(features);
    } else {
        model_input.multimodal_features.reset();
    }

    if (!shifted.mm_extra_input.empty()) {
        std::vector<torch::Tensor> extra_input;
        extra_input.reserve(shifted.mm_extra_input.size());
        for (const auto& e : shifted.mm_extra_input) {
            if (!e.is_cuda() && prefer_cuda_features) {
                host_holder.hold_host(e);
                extra_input.emplace_back(e.to(torch::kCUDA, /*non_blocking=*/true));
            } else {
                if (!e.is_cuda()) {
                    host_holder.hold_host(e);
                }
                extra_input.emplace_back(e);
            }
        }
        model_input.mm_extra_input = std::move(extra_input);
    } else {
        model_input.mm_extra_input.reset();
    }

    if (shifted.mm_features_locs.defined()) {
        if (locs_was_cuda && !shifted.mm_features_locs.is_cuda()) {
            host_holder.hold_host(shifted.mm_features_locs);
            model_input.mm_features_locs = shifted.mm_features_locs.to(locs_device, /*non_blocking=*/true);
        } else {
            if (!shifted.mm_features_locs.is_cuda()) {
                host_holder.hold_host(shifted.mm_features_locs);
            }
            model_input.mm_features_locs = shifted.mm_features_locs;
        }
    } else {
        model_input.mm_features_locs = torch::empty(
            {0}, torch::TensorOptions(torch::kInt32).device(locs_device).pinned_memory(!locs_was_cuda));
    }

    if (spans_was_defined && shifted.mm_features_spans.defined()) {
        if (spans_was_cuda && !shifted.mm_features_spans.is_cuda()) {
            host_holder.hold_host(shifted.mm_features_spans);
            model_input.mm_features_spans = shifted.mm_features_spans.to(spans_device, /*non_blocking=*/true);
        } else {
            if (!shifted.mm_features_spans.is_cuda()) {
                host_holder.hold_host(shifted.mm_features_spans);
            }
            model_input.mm_features_spans = shifted.mm_features_spans;
        }
    }
}

void rebuildShiftedMultimodalInputsForDraftPrefill(const StreamGroups& stream_groups,
                                                   GptModelInputs&     model_input,
                                                   TensorHolder&       host_holder,
                                                   bool                prefer_cuda_features) {
    const int64_t expected_tokens   = model_input.combo_tokens.defined() ? model_input.combo_tokens.numel() : -1;
    const bool    mask_was_defined  = model_input.text_tokens_mask.defined() && model_input.text_tokens_mask.numel() > 0;
    const bool    spans_was_defined = model_input.mm_features_spans.defined();
    const auto    shifted           = buildShiftedMultimodalInputsForDraftPrefill(
        stream_groups, expected_tokens, mask_was_defined, spans_was_defined, host_holder, prefer_cuda_features);
    applyShiftedMultimodalInputsForDraftPrefill(model_input, shifted, host_holder, prefer_cuda_features);
}

void prepareDraftPrefillAfterTargetPrefill(GptModelInputs&      draft_input,
                                           const torch::Tensor& target_hidden_states,
                                           const torch::Tensor& sampled_token_ids,
                                           const torch::Tensor& next_position_ids,
                                           size_t               position_id_len_factor,
                                           TensorHolder&        host_holder,
                                           bool                 skip_multimodal_shift) {
    DraftInputPolicy policy;
    if (skip_multimodal_shift) {
        policy.multimodal_shift_mode = MultimodalShiftMode::SKIP_MIDDLE_CHUNK_SHIFT;
    }
    prepareDraftPrefillAfterTargetPrefill(draft_input,
                                          target_hidden_states,
                                          sampled_token_ids,
                                          next_position_ids,
                                          position_id_len_factor,
                                          host_holder,
                                          policy,
                                          /*has_middle_chunk=*/skip_multimodal_shift);
}

void prepareDraftPrefillAfterTargetPrefill(
    GptModelInputs&                               draft_input,
    const torch::Tensor&                          target_hidden_states,
    const torch::Tensor&                          sampled_token_ids,
    const torch::Tensor&                          next_position_ids,
    size_t                                        position_id_len_factor,
    TensorHolder&                                 host_holder,
    const DraftInputPolicy&                       input_policy,
    bool                                          has_middle_chunk,
    const std::optional<ShiftedMultimodalInputs>& prebuilt_shifted_mm,
    const DraftPrefillInputHook&                  prefill_hook,
    const torch::Tensor&                          middle_chunk_boundary_tokens,
    bool                                          prefer_cuda_features,
    bool                                          is_multimodal) {
    auto to_cuda = [&host_holder](torch::Tensor tensor) {
        if (tensor.is_cuda()) {
            return tensor;
        }
        tensor = tensor.pin_memory();
        host_holder.hold_host(tensor);
        return tensor.to(torch::kCUDA, /*non_blocking=*/true);
    };

    draft_input.last_hidden_states = target_hidden_states;
    const bool has_multimodal =
        draft_input.multimodal_features.has_value() && !draft_input.multimodal_features->empty();

    auto shift_type_ids_only = [&]() {
        if (draft_input.combo_tokens_type_ids.defined() && draft_input.combo_tokens_type_ids.numel() > 0) {
            const auto input_lengths_cpu =
                draft_input.input_lengths.is_cuda() ? draft_input.input_lengths.cpu() : draft_input.input_lengths;
            draft_input.combo_tokens_type_ids =
                shiftedMtpTokenField(draft_input.combo_tokens_type_ids, input_lengths_cpu, 0);
        }
    };
    auto shift_all_mm_fields = [&]() {
        const auto input_lengths_cpu =
            draft_input.input_lengths.is_cuda() ? draft_input.input_lengths.cpu() : draft_input.input_lengths;
        draft_input.text_tokens_mask      = shiftedMtpTokenField(draft_input.text_tokens_mask, input_lengths_cpu, 1);
        draft_input.combo_tokens_type_ids = shiftedMtpTokenField(draft_input.combo_tokens_type_ids, input_lengths_cpu, 0);
        shiftMtpMultimodalLocations(draft_input, input_lengths_cpu, host_holder);
    };

    switch (input_policy.multimodal_shift_mode) {
        case MultimodalShiftMode::SHIFT_AFTER_TARGET:
            if (prebuilt_shifted_mm.has_value()) {
                applyShiftedMultimodalInputsForDraftPrefill(
                    draft_input, *prebuilt_shifted_mm, host_holder, prefer_cuda_features);
                shift_type_ids_only();
            } else if (has_multimodal) {
                shift_all_mm_fields();
            }
            break;
        case MultimodalShiftMode::SKIP_MIDDLE_CHUNK_SHIFT: {
            const bool has_mm_locs =
                draft_input.mm_features_locs.defined() && draft_input.mm_features_locs.numel() > 0;
            RTP_LLM_CHECK_WITH_INFO(
                !is_multimodal && !has_multimodal && !has_mm_locs,
                "MultimodalShiftMode::skip_middle_chunk_shift cannot be used with multimodal inputs; "
                "use shift_after_target, python_hook, or none");
            if (has_middle_chunk) {
                shift_type_ids_only();
            }
            break;
        }
        case MultimodalShiftMode::PYTHON_HOOK:
        case MultimodalShiftMode::NONE:
            break;
    }

    torch::Tensor last_token_indices;
    torch::Tensor last_token_indices_device;
    if (input_policy.shift_prefill_tokens
        || (input_policy.shift_prefill_positions && draft_input.combo_position_ids.defined())) {
        last_token_indices = draft_input.input_lengths.cumsum(0, torch::kInt64) - 1;
    }

    if (input_policy.shift_prefill_tokens) {
        /** Token assembly needs device indices, while host lengths remain available for attention preparation. */
        draft_input.combo_tokens  = to_cuda(draft_input.combo_tokens);
        last_token_indices_device = to_cuda(last_token_indices);
        const auto sampled_tokens =
            to_cuda(sampled_token_ids.select(1, sampled_token_ids.size(1) - 1)).to(torch::kInt32);

        /** Roll creates separate storage; replacing each row's tail removes the cross-request boundary values. */
        draft_input.combo_tokens = torch::roll(draft_input.combo_tokens, {-1}, {0});
        draft_input.combo_tokens.index_copy_(0, last_token_indices_device, sampled_tokens);
    }

    if (input_policy.shift_prefill_positions && draft_input.combo_position_ids.defined()) {
        /** Positions do not depend on sampled token values; keep host inputs on CPU for CP remapping. */
        const auto width            = static_cast<int64_t>(position_id_len_factor);
        auto       positions        = draft_input.combo_position_ids.reshape({-1, width});
        auto       next_positions   = next_position_ids.reshape({-1, width});
        auto       position_indices = last_token_indices;
        if (positions.is_cuda() || next_positions.is_cuda() || position_indices.is_cuda()) {
            positions        = to_cuda(positions);
            next_positions   = to_cuda(next_positions);
            position_indices = last_token_indices_device.defined() ? last_token_indices_device : to_cuda(last_token_indices);
        }
        positions = torch::roll(positions, {-1}, {0});
        positions.index_copy_(0, position_indices, next_positions);
        /** CPU roll allocates pageable storage; the draft model's fused H2D copy requires pinned memory. */
        if (positions.is_cpu()) {
            positions = positions.pin_memory();
        }
        draft_input.combo_position_ids = positions.reshape(draft_input.combo_position_ids.sizes());
    }

    if (input_policy.has_prepare_draft_prefill_hook && prefill_hook) {
        DraftPrefillHookContext hook_ctx;
        hook_ctx.sampled_token_ids            = sampled_token_ids;
        hook_ctx.next_position_ids            = next_position_ids;
        hook_ctx.position_id_len_factor       = position_id_len_factor;
        hook_ctx.has_middle_chunk             = has_middle_chunk;
        hook_ctx.is_multimodal                = is_multimodal || has_multimodal;
        hook_ctx.lm_output_indexes            = draft_input.lm_output_indexes;
        hook_ctx.middle_chunk_boundary_tokens = middle_chunk_boundary_tokens;
        hook_ctx.policy                       = input_policy;
        prefill_hook(draft_input, hook_ctx, host_holder);
    }
}

void prepareDraftPrefillAfterVerify(GptModelInputs&                              model_input,
                                    const torch::Tensor&                         target_hidden_states,
                                    const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                    size_t                                       batch_size,
                                    int64_t                                      propose_step,
                                    DraftInputLayout                             layout,
                                    size_t                                       position_id_len_factor,
                                    torch::Tensor&                               hidden_states_d_t,
                                    TensorHolder&                                host_holder) {
    model_input.is_target_verify = false;
    if (layout == DraftInputLayout::COMPACT) {
        if (speculative_sampler_output.accept_len_cpu.defined()
            && speculative_sampler_output.accept_len_cpu.is_pinned()) {
            speculative_sampler_output.transfer_done_event->synchronize();
        }
        auto accept_lens_cpu   = speculative_sampler_output.accept_len_cpu.defined() ?
                                     speculative_sampler_output.accept_len_cpu.contiguous() :
                                     speculative_sampler_output.accept_len.cpu().contiguous();
        auto accept_tokens_cpu = speculative_sampler_output.accept_tokens_cpu.defined() ?
                                     speculative_sampler_output.accept_tokens_cpu.contiguous() :
                                     speculative_sampler_output.accept_tokens.cpu().contiguous();
        RTP_LLM_CHECK_WITH_INFO(accept_lens_cpu.numel() == static_cast<int64_t>(batch_size),
                                "accept_len batch mismatch: %ld != %zu",
                                accept_lens_cpu.numel(),
                                batch_size);

        const auto*      accept_lens_ptr = accept_lens_cpu.data_ptr<int32_t>();
        std::vector<int> accept_lens(batch_size);
        size_t           total_accept_len = 0;
        for (size_t i = 0; i < batch_size; ++i) {
            accept_lens[i] = accept_lens_ptr[i];
            total_accept_len += accept_lens[i];
        }

        auto combo_tokens = torch::empty({static_cast<int64_t>(total_accept_len)},
                                         torch::TensorOptions(torch::kInt32).pinned_memory(true));
        auto input_lengths =
            torch::empty({static_cast<int64_t>(batch_size)}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
        auto lm_output_indexes =
            torch::empty({static_cast<int64_t>(batch_size)}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
        const auto* accept_tokens_ptr  = accept_tokens_cpu.data_ptr<int32_t>();
        auto*       combo_tokens_ptr   = combo_tokens.data_ptr<int32_t>();
        auto*       input_lengths_ptr  = input_lengths.data_ptr<int32_t>();
        auto*       output_indexes_ptr = lm_output_indexes.data_ptr<int32_t>();

        size_t                     token_offset = 0;
        std::vector<torch::Tensor> hidden_states_list;
        hidden_states_list.reserve(batch_size);
        for (size_t i = 0; i < batch_size; ++i) {
            RTP_LLM_CHECK_WITH_INFO(accept_lens[i] > 0 && accept_lens[i] <= propose_step + 1,
                                    "invalid accept_len[%zu]=%d for propose_step=%ld",
                                    i,
                                    accept_lens[i],
                                    propose_step);
            memcpy(combo_tokens_ptr + token_offset,
                   accept_tokens_ptr + i * (propose_step + 1),
                   accept_lens[i] * sizeof(int32_t));
            hidden_states_list.push_back(
                target_hidden_states.narrow(0, i * (propose_step + 1), accept_lens[i]));
            input_lengths_ptr[i] = accept_lens[i];
            token_offset += accept_lens[i];
            output_indexes_ptr[i] = static_cast<int32_t>(token_offset - 1);
        }

        model_input.combo_tokens       = std::move(combo_tokens);
        model_input.input_lengths      = std::move(input_lengths);
        model_input.lm_output_indexes  = std::move(lm_output_indexes);
        hidden_states_d_t              = torch::cat(hidden_states_list).contiguous();
        model_input.last_hidden_states = hidden_states_d_t;
        auto position_ids = model_input.combo_position_ids.defined() && model_input.combo_position_ids.is_cuda() ?
                                model_input.combo_position_ids.cpu().contiguous() :
                                model_input.combo_position_ids;
        auto compact_position_ids = compactAcceptedPositionIds(
            position_ids, accept_lens, total_accept_len, position_id_len_factor, propose_step + 1);
        if (compact_position_ids.defined()) {
            model_input.combo_position_ids = std::move(compact_position_ids);
        }
        return;
    }

    /** Keep dense accept_tokens for CUDA graph reuse; lm_output_indexes selects
     * only the last accepted position. All outputs stay on CUDA so the next
     * stream-async step can prepare without waiting for worker D2H. */
    model_input.is_target_verify = false;
    const int64_t total_tokens   = (propose_step + 1) * static_cast<int64_t>(batch_size);
    model_input.combo_tokens =
        toCudaInt32(speculative_sampler_output.accept_tokens.reshape({(int64_t)total_tokens}), host_holder);
    auto accept_len_d = toCudaInt32(speculative_sampler_output.accept_len, host_holder);
    model_input.lm_output_indexes =
        torch::arange(
            0, total_tokens, propose_step + 1, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))
        + (accept_len_d - 1);
    model_input.last_hidden_states = target_hidden_states;
    hidden_states_d_t              = model_input.last_hidden_states;
}

void execPackedCudaBroadcast(const std::vector<torch::Tensor*>& tensors, int root, int tp_rank) {
    if (tensors.empty()) {
        return;
    }
    constexpr int64_t kAlignBytes            = 16;
    constexpr int64_t kMaxPackedBroadcastB   = 4 << 20;
    bool              can_pack               = tensors.size() > 1 && tensors.size() <= MAX_FUSED_D2D_COPIES;
    int64_t           total_bytes            = 0;
    c10::Device       first_dev(c10::kCPU);
    std::vector<int64_t> offsets;
    std::vector<int64_t> sizes;
    if (can_pack) {
        offsets.reserve(tensors.size());
        sizes.reserve(tensors.size());
        first_dev = tensors.front()->defined() ? tensors.front()->device() : c10::Device(c10::kCPU);
        for (const auto* tp : tensors) {
            if (!tp || !tp->defined() || tp->numel() <= 0 || !tp->is_cuda() || !tp->is_contiguous()
                || tp->device() != first_dev) {
                can_pack = false;
                break;
            }
            const int64_t nb      = static_cast<int64_t>(tp->nbytes());
            const int64_t aligned = (nb + kAlignBytes - 1) & ~(kAlignBytes - 1);
            if (total_bytes > kMaxPackedBroadcastB - aligned) {
                can_pack = false;
                break;
            }
            offsets.push_back(total_bytes);
            sizes.push_back(nb);
            total_bytes += aligned;
        }
    }
    if (!can_pack || total_bytes <= 0) {
        std::vector<torch::Tensor> flat;
        flat.reserve(tensors.size());
        for (auto* tp : tensors) {
            if (tp && tp->defined()) {
                flat.push_back(*tp);
            }
        }
        if (!flat.empty()) {
            execBroadcast({std::move(flat), root});
        }
        return;
    }

    auto  packed      = torch::empty({total_bytes}, torch::TensorOptions(torch::kUInt8).device(first_dev));
    auto* packed_base = static_cast<uint8_t*>(packed.data_ptr());

    if (tp_rank == root) {
        FusedD2DCopyParams pack_params;
        for (size_t i = 0; i < tensors.size(); ++i) {
            pack_params.add(tensors[i]->data_ptr(), packed_base + offsets[i], static_cast<size_t>(sizes[i]));
        }
        fusedCopy(pack_params);
    }
    execBroadcast({{packed}, root});
    if (tp_rank != root) {
        FusedD2DCopyParams unpack_params;
        for (size_t i = 0; i < tensors.size(); ++i) {
            unpack_params.add(packed_base + offsets[i], tensors[i]->data_ptr(), static_cast<size_t>(sizes[i]));
        }
        fusedCopy(unpack_params);
    }
}

void syncDraftPrefillAfterVerify(GptModelInputs&          draft_input,
                                 DraftInputLayout         layout,
                                 const ParallelismConfig& parallelism_config) {
    if (parallelism_config.tp_size <= 1) {
        return;
    }

    if (layout == DraftInputLayout::FIXED_WIDTH) {
        execPackedCudaBroadcast(
            {&draft_input.combo_tokens, &draft_input.last_hidden_states, &draft_input.lm_output_indexes},
            0,
            parallelism_config.tp_rank);
    } else {
        tpSyncModelInputs(draft_input, parallelism_config);
    }
}

void advanceDraftInput(GptModelInputs&      draft_input,
                       const torch::Tensor& draft_hidden_states,
                       const torch::Tensor& draft_token_ids) {
    int batch_size                 = draft_input.combo_tokens.size(0);
    draft_input.last_hidden_states = draft_hidden_states;
    draft_input.combo_tokens       = draft_token_ids.reshape({batch_size});

    if (draft_input.combo_position_ids.defined()) {
        const auto& position_ids = draft_input.combo_position_ids;
        /** Keep CPU output pinned for the model's asynchronous H2D copy. */
        auto next_position_ids =
            torch::empty(position_ids.sizes(), position_ids.options().pinned_memory(position_ids.device().is_cpu()));
        torch::add_out(next_position_ids, position_ids, 1);
        draft_input.combo_position_ids = std::move(next_position_ids);
    }

    draft_input.sequence_lengths = draft_input.sequence_lengths + 1;
}

void prepareDSparkProposeInput(GptModelInputs&            draft_input,
                               const DSparkRoundState&    round_state,
                               size_t                     propose_step,
                               int32_t                    mask_token_id,
                               bool                       sample_from_anchor,
                               DSparkProposeInputBuffers& buffers,
                               TensorHolder&              host_holder) {
    const auto& anchors        = round_state.anchors;
    const auto& committed_ends = round_state.committed_ends;
    RTP_LLM_CHECK_WITH_INFO(anchors.defined() && anchors.dim() == 1, "dspark propose anchors must be a 1-D tensor");
    RTP_LLM_CHECK_WITH_INFO(committed_ends.defined() && committed_ends.numel() == anchors.numel(),
                            "dspark propose committed ends must contain one value per anchor");
    RTP_LLM_CHECK_WITH_INFO(propose_step > 0, "dspark draft width must be positive");
    RTP_LLM_CHECK_WITH_INFO(mask_token_id >= 0, "dspark requires a non-negative noise token id, got %d", mask_token_id);

    const int64_t batch_size    = anchors.numel();
    const int64_t query_width   = static_cast<int64_t>(propose_step) + static_cast<int64_t>(!sample_from_anchor);
    const int64_t logits_rows   = batch_size * static_cast<int64_t>(propose_step);
    const auto    cuda_i32      = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const bool    width_changed = buffers.query_width != query_width;
    if (round_state.proposal_tokens.defined()) {
        const auto& tokens = round_state.proposal_tokens;
        RTP_LLM_CHECK_WITH_INFO(tokens.is_cuda() && tokens.scalar_type() == torch::kInt32 && tokens.dim() == 1
                                    && tokens.numel() == batch_size * query_width && tokens.is_contiguous(),
                                "dspark fused proposal tokens must be contiguous CUDA int32 [batch * width]");
        draft_input.combo_tokens = tokens;
    } else {
        if (!buffers.combo_tokens.defined() || buffers.combo_tokens.dim() != 2
            || buffers.combo_tokens.size(1) != query_width || buffers.combo_tokens.size(0) < batch_size) {
            buffers.combo_tokens = torch::full({batch_size, query_width}, mask_token_id, cuda_i32);
        }
        auto combo_tokens = buffers.combo_tokens.narrow(0, 0, batch_size);
        combo_tokens.select(1, 0).copy_(toCudaInt32(anchors, host_holder));
        draft_input.combo_tokens = combo_tokens.reshape({-1});
    }
    if (!buffers.input_lengths.defined() || width_changed || buffers.input_lengths.size(0) < batch_size) {
        buffers.input_lengths = torch::full({batch_size}, query_width, cuda_i32);
    }
    if (!buffers.lm_output_indexes.defined() || width_changed || buffers.lm_output_indexes.numel() < logits_rows) {
        if (sample_from_anchor) {
            buffers.lm_output_indexes = torch::arange(logits_rows, cuda_i32);
        } else {
            buffers.lm_output_indexes = torch::arange(batch_size * query_width, cuda_i32)
                                            .view({batch_size, query_width})
                                            .narrow(1, 1, propose_step)
                                            .contiguous()
                                            .view({-1});
        }
    }

    buffers.query_width = query_width;
    draft_input.combo_position_ids =
        expandDSparkPositionIds(toCudaInt32(round_state.position_bases, host_holder), query_width);
    draft_input.engram_token_windows    = torch::Tensor();
    draft_input.last_hidden_states      = torch::Tensor();
    draft_input.prefix_lengths          = toCudaInt32(committed_ends, host_holder).contiguous();
    draft_input.input_lengths           = buffers.input_lengths.narrow(0, 0, batch_size);
    draft_input.sequence_lengths        = torch::empty({0}, cuda_i32);
    draft_input.sequence_lengths_plus_1 = torch::Tensor();
    draft_input.lm_output_indexes       = buffers.lm_output_indexes.narrow(0, 0, logits_rows);
    /** This flag selects multi-token CUDA graph geometry; forward_propose selects the model phase. */
    draft_input.is_target_verify = true;
}

torch::Tensor expandDSparkPositionIds(const torch::Tensor& position_bases, int64_t width) {
    if (!position_bases.defined() || position_bases.numel() == 0) {
        return {};
    }
    RTP_LLM_CHECK_WITH_INFO(width > 0, "DSpARK position width must be positive, got %ld", width);
    RTP_LLM_CHECK_WITH_INFO(
        position_bases.dim() == 2, "DSpARK position bases must be [batch, factor], got dim=%ld", position_bases.dim());
#if USING_CUDA
    if (position_bases.is_cuda() && position_bases.scalar_type() == torch::kInt32 && position_bases.stride(1) == 1
        && position_bases.get_device() == at::cuda::current_device()) {
        auto result = torch::empty({position_bases.numel() * width}, position_bases.options());
        c10::cuda::CUDACachingAllocator::recordStream(position_bases.storage().data_ptr(),
                                                      cuda_graph::graphGetCurrentStream());
        invokeMtpPositionExpand(position_bases, result, width, at::cuda::getCurrentCUDAStream().stream());
        return result;
    }
#endif
    auto bases = position_bases.to(torch::kInt32).unsqueeze(1);
    auto steps =
        torch::arange(width, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA)).reshape({1, width, 1});
    return (bases + steps).reshape({-1}).contiguous();
}

DSparkCacheStoreDrainGuard::~DSparkCacheStoreDrainGuard() {
    if (!armed) {
        return;
    }
    auto drain = [](ModelBase* model, const char* name) {
        if (model == nullptr) {
            return;
        }
        try {
            const auto error = model->waitCacheStorePublication();
            if (!error.empty()) {
                RTP_LLM_LOG_ERROR("DSpARK local %s cache-store drain on prefill exit failed: %s", name, error.c_str());
            }
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("DSpARK local %s cache-store drain threw on prefill exit: %s", name, e.what());
        } catch (...) {
            RTP_LLM_LOG_ERROR("DSpARK local %s cache-store drain threw an unknown exception on prefill exit", name);
        }
    };
    drain(target, "target");
    drain(draft, "draft");
}

std::string finishDSparkCachePublication(ModelBase*                       target,
                                         ModelBase*                       draft,
                                         const ParallelismConfig&         parallelism_config,
                                         const torch::Stream&             sync_stream,
                                         torch::Tensor&                   status,
                                         const std::function<bool(bool)>& reduce_status) {
    const int tp_rank              = parallelism_config.tp_rank;
    auto      wait_for_publication = [tp_rank](ModelBase* model, const char* role) {
        if (model == nullptr) {
            return std::string(role) + " cache-store publication model is unavailable";
        }
        try {
            return model->waitCacheStorePublication();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR(
                "DSpARK %s cache-store publication wait threw on TP rank %d: %s", role, tp_rank, e.what());
            return std::string("wait threw: ") + e.what();
        } catch (...) {
            RTP_LLM_LOG_ERROR(
                "DSpARK %s cache-store publication wait threw on TP rank %d: unknown exception", role, tp_rank);
            return std::string("wait threw an unknown exception");
        }
    };

    /** Both waits must finish before every TP rank enters the status reduction. */
    const std::string target_error = wait_for_publication(target, "target");
    const std::string draft_error  = wait_for_publication(draft, "draft");
    const bool        local_ok     = target_error.empty() && draft_error.empty();
    if (!local_ok) {
        RTP_LLM_LOG_ERROR("DSpARK cache-store publication failed on TP rank %d: target=[%s], draft=[%s]",
                          tp_rank,
                          target_error.c_str(),
                          draft_error.c_str());
    }

    const bool global_ok = reduce_status ?
                               reduce_status(local_ok) :
                               reduceDSparkCacheStoreStatus(local_ok, parallelism_config.tp_size, sync_stream, status);
    if (global_ok) {
        return {};
    }
    std::string error = "DSpARK cache-store publication failed before decode dispatch";
    if (!target_error.empty()) {
        error += "; target: " + target_error;
    }
    if (!draft_error.empty()) {
        error += "; draft: " + draft_error;
    }
    return error;
}

bool aliasSharedTargetKvLayout(const GroupedCacheLayerLayout&                      target_layout,
                               GroupedCacheLayerLayout&                            draft_layout,
                               const std::map<std::string, std::vector<int64_t>>& shared_tag_layers,
                               std::string*                                        reason) {
    auto set_reason = [reason](const std::string& msg) {
        if (reason != nullptr) {
            *reason = msg;
        }
    };
    if (shared_tag_layers.empty()) {
        set_reason("shared_tag_layers is empty");
        return false;
    }

    auto updated_groups = draft_layout.groups();
    for (const auto& [tag, target_layer_ids] : shared_tag_layers) {
        if (target_layout.groups().count(tag) == 0) {
            set_reason("target layout missing group tag=" + tag);
            return false;
        }
        if (draft_layout.groups().count(tag) == 0) {
            set_reason("draft layout missing group tag=" + tag);
            return false;
        }
        const auto& target_group = target_layout.group(tag);
        const auto& draft_group  = draft_layout.group(tag);
        if (target_layer_ids.size() != draft_group.size()) {
            std::ostringstream oss;
            oss << "tag=" << tag << " target layer list size=" << target_layer_ids.size()
                << " != draft layer count=" << draft_group.size();
            set_reason(oss.str());
            return false;
        }
        std::vector<BlockBufferPtrInfo> aliased_layers;
        aliased_layers.reserve(draft_group.size());
        for (size_t i = 0; i < draft_group.size(); ++i) {
            const int64_t target_tid = target_layer_ids[i];
            if (target_tid < 0 || static_cast<size_t>(target_tid) >= target_group.size()) {
                std::ostringstream oss;
                oss << "tag=" << tag << " target layer id=" << target_tid
                    << " out of range [0, " << target_group.size() << ")";
                set_reason(oss.str());
                return false;
            }
            const auto& t_buf = target_group.at(static_cast<size_t>(target_tid));
            const auto& d_buf = draft_group.at(i);
            if (!t_buf.kv_addr.defined() || !d_buf.kv_addr.defined()) {
                std::ostringstream oss;
                oss << "tag=" << tag << " undefined kv buffer at draft=" << i << " target=" << target_tid;
                set_reason(oss.str());
                return false;
            }
            if (t_buf.kv_addr.sizes() != d_buf.kv_addr.sizes()
                || t_buf.kv_addr.scalar_type() != d_buf.kv_addr.scalar_type()
                || t_buf.kv_addr.device() != d_buf.kv_addr.device()) {
                std::ostringstream oss;
                oss << "tag=" << tag << " kv geometry mismatch at draft=" << i << " target=" << target_tid;
                set_reason(oss.str());
                return false;
            }
            if (t_buf.kv_scale_addr.defined() != d_buf.kv_scale_addr.defined()) {
                std::ostringstream oss;
                oss << "tag=" << tag << " kv scale presence mismatch at draft=" << i << " target=" << target_tid;
                set_reason(oss.str());
                return false;
            }
            if (t_buf.kv_scale_addr.defined()
                && (t_buf.kv_scale_addr.sizes() != d_buf.kv_scale_addr.sizes()
                    || t_buf.kv_scale_addr.scalar_type() != d_buf.kv_scale_addr.scalar_type()
                    || t_buf.kv_scale_addr.device() != d_buf.kv_scale_addr.device())) {
                std::ostringstream oss;
                oss << "tag=" << tag << " kv scale geometry mismatch at draft=" << i << " target=" << target_tid;
                set_reason(oss.str());
                return false;
            }
            aliased_layers.push_back(t_buf);
        }
        updated_groups[tag] = CacheLayerLayout(std::move(aliased_layers));
    }

    draft_layout = GroupedCacheLayerLayout(draft_layout.topologyPtr(), std::move(updated_groups));
    return true;
}

bool maybeAliasSharedTargetKvLayout(const GroupedCacheLayerLayout&   target_layout,
                                    GroupedCacheLayerLayout&         draft_layout,
                                    const PySpeculativeCapabilities& draft_caps) {
    if (!draft_caps.supports_shared_target_kv || draft_caps.shared_target_kv_layers.empty()) {
        return false;
    }
    const auto& shared_tag_layers = draft_caps.shared_target_kv_layers;
    std::string reason;
    if (!aliasSharedTargetKvLayout(target_layout, draft_layout, shared_tag_layers, &reason)) {
        RTP_LLM_LOG_WARNING("[dspark] skipped shared target KV aliasing: %s", reason.c_str());
        return false;
    }
    std::ostringstream oss;
    bool               first_tag = true;
    for (const auto& [tag, layer_ids] : shared_tag_layers) {
        if (!first_tag) {
            oss << "; ";
        }
        first_tag = false;
        oss << tag << "->[";
        for (size_t i = 0; i < layer_ids.size(); ++i) {
            if (i > 0) {
                oss << ",";
            }
            oss << layer_ids[i];
        }
        oss << "]";
    }
    RTP_LLM_LOG_INFO("[dspark] aliased draft KV layout to target layers: %s", oss.str().c_str());
    return true;
}

SamplerOutput buildSamplerOutputFromPythonDraft(const GptModelOutputs& propose_output,
                                                int64_t                batch_size,
                                                int64_t                propose_step) {
    RTP_LLM_CHECK_WITH_INFO(propose_output.draft_tokens.defined(),
                            "buildSamplerOutputFromPythonDraft requires defined draft_tokens");
    RTP_LLM_CHECK_WITH_INFO(batch_size >= 0 && propose_step > 0,
                            "buildSamplerOutputFromPythonDraft invalid geometry batch_size=%ld propose_step=%ld",
                            batch_size,
                            propose_step);
    RTP_LLM_CHECK_WITH_INFO(propose_output.draft_tokens.numel() == batch_size * propose_step,
                            "Python draft_tokens numel (%ld) != batch_size * propose_step (%ld * %ld)",
                            propose_output.draft_tokens.numel(),
                            batch_size,
                            propose_step);

    SamplerOutput output;
    auto          tokens = propose_output.draft_tokens.reshape({batch_size, propose_step});
    if (tokens.scalar_type() != torch::kInt32) {
        tokens = tokens.to(torch::kInt32);
    }
    if (!tokens.is_cuda()) {
        tokens = tokens.to(torch::kCUDA, /*non_blocking=*/true);
    }
    output.token_ids = tokens.contiguous();

    const bool has_probs = propose_output.draft_probs.defined() && propose_output.draft_probs.numel() > 0
                           && !propose_output.draft_token_ids_are_point_mass;
    if (has_probs) {
        RTP_LLM_CHECK_WITH_INFO(propose_output.draft_probs.dim() >= 2,
                                "Python draft_probs must have rank >= 2, got %ld",
                                propose_output.draft_probs.dim());
        const int64_t vocab = propose_output.draft_probs.size(-1);
        RTP_LLM_CHECK_WITH_INFO(vocab > 0 && propose_output.draft_probs.numel() == batch_size * propose_step * vocab,
                                "Python draft_probs numel (%ld) != %ld * %ld * %ld",
                                propose_output.draft_probs.numel(),
                                batch_size,
                                propose_step,
                                vocab);
        auto probs = propose_output.draft_probs.reshape({batch_size, propose_step, vocab});
        if (probs.scalar_type() != torch::kFloat32) {
            probs = probs.to(torch::kFloat32);
        }
        if (!probs.is_cuda()) {
            probs = probs.to(torch::kCUDA, /*non_blocking=*/true);
        }
        output.all_probs                = probs.contiguous();
        output.token_ids_are_point_mass = false;
    } else {
        output.token_ids_are_point_mass = true;
    }
    return output;
}

DraftSamplingInputs populateDraftSamplingInputs(const std::vector<float>&   temperatures,
                                                const std::vector<int32_t>& top_k,
                                                const std::vector<float>&   top_p,
                                                const std::vector<bool>&    stochastic,
                                                const torch::Tensor&        anchors,
                                                c10::Device                 device,
                                                TensorHolder&               holder) {
    const int64_t batch_size = static_cast<int64_t>(temperatures.size());
    RTP_LLM_CHECK_WITH_INFO(top_k.size() == temperatures.size() && top_p.size() == temperatures.size()
                                && stochastic.size() == temperatures.size(),
                            "populateDraftSamplingInputs vector length mismatch");

    DraftSamplingInputs out;
    bool                any_stochastic = false;
    for (bool s : stochastic) {
        if (s) {
            any_stochastic = true;
            break;
        }
    }
    out.do_sample = any_stochastic;

    constexpr float kMinDraftTemperature = 1.0e-6f;
    auto            alloc_pinned         = [](int64_t n, c10::ScalarType dtype) -> torch::Tensor {
        return torch::empty({n}, torch::TensorOptions().dtype(dtype).pinned_memory(true));
    };
    auto stage_to_device = [&device, &holder](const torch::Tensor& cpu_t) -> torch::Tensor {
        if (!device.is_cuda()) {
            return cpu_t;
        }
        holder.hold_host(cpu_t);
        return cpu_t.to(device, /*non_blocking=*/true);
    };

    auto temp_cpu = alloc_pinned(batch_size, torch::kFloat32);
    auto topk_cpu = alloc_pinned(batch_size, torch::kInt32);
    auto topp_cpu = alloc_pinned(batch_size, torch::kFloat32);

    auto* temp_ptr = temp_cpu.data_ptr<float>();
    auto* topk_ptr = topk_cpu.data_ptr<int32_t>();
    auto* topp_ptr = topp_cpu.data_ptr<float>();
    for (int64_t i = 0; i < batch_size; ++i) {
        const bool is_stoch = stochastic[static_cast<size_t>(i)];
        float      t        = temperatures[static_cast<size_t>(i)];
        if (!std::isfinite(t) || t < 0.0f) {
            t = 1.0f;
        }
        temp_ptr[i] = is_stoch ? std::max(t, kMinDraftTemperature) : kMinDraftTemperature;
        topk_ptr[i] = is_stoch && top_k[static_cast<size_t>(i)] > 0 ? top_k[static_cast<size_t>(i)] : 0;
        float p     = top_p[static_cast<size_t>(i)];
        topp_ptr[i] = (is_stoch && std::isfinite(p) && p > 0.0f && p <= 1.0f) ? p : 1.0f;
    }

    out.temperatures = stage_to_device(temp_cpu);
    out.top_k        = stage_to_device(topk_cpu);
    out.top_p        = stage_to_device(topp_cpu);
    if (anchors.defined()) {
        auto a = anchors.reshape({batch_size});
        if (a.scalar_type() != torch::kInt32) {
            a = a.to(torch::kInt32);
        }
        if (a.device() != device) {
            if (a.device().is_cpu()) {
                holder.hold_host(a);
            }
            a = a.to(device, /*non_blocking=*/true);
        }
        out.anchors = a.contiguous();
    }
    return out;
}

}  // namespace mtp
}  // namespace rtp_llm
