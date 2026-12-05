#include "rtp_llm/cpp/models/SequenceParallelPadder.h"

#include <utility>

#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/math_utils.h"
#if USING_CUDA
#include <c10/cuda/CUDAStream.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/sequence_parallel_pad.h"
#endif

namespace rtp_llm {

bool SequenceParallelPadder::usesPadding(const GptModelInputs& inputs) const {
    // CP owns Prefill's per-request padding. Decode/verify/draft-extend still
    // need SP alignment even when the same model also serves Query-CP Prefill.
    const bool cp_prefill = enable_prefill_cp_ && inputs.sequence_lengths.numel() == 0 && !inputs.is_target_verify
                            && !inputs.is_draft_extend;
    return enabled_ && !cp_prefill;
}

SequenceParallelPadGeometry SequenceParallelPadder::computeGeometry(const GptModelInputs& source) const {
    const int64_t requests = source.input_lengths.numel();
    const int64_t tokens   = source.combo_tokens.numel();
    RTP_LLM_CHECK_WITH_INFO(tp_size_ > 0 && requests > 0 && tokens > 0, "SP requires nonempty input");
    const bool prefill = source.sequence_lengths.numel() == 0 && !source.is_target_verify && !source.is_draft_extend;
    int64_t    extra_requests, extra_tokens, dummy_width;
    // Packed updates preserve their request boundaries and pad only the token tail.
    if (prefill || (source.is_draft_extend && packed_mtp_draft_update_)) {
        extra_tokens   = pad(tokens, tp_size_) - tokens;
        extra_requests = extra_tokens ? 1 : 0;
        dummy_width    = extra_tokens;
    } else {
        RTP_LLM_CHECK_WITH_INFO(tokens % requests == 0, "SP draft/verify requires complete request rows");
        dummy_width    = tokens / requests;
        extra_requests = padSequenceParallelRequests(requests, dummy_width, tp_size_) - requests;
        extra_tokens   = extra_requests * dummy_width;
    }
    return {prefill, extra_requests, extra_tokens, dummy_width, tokens + extra_tokens};
}

GptModelInputs SequenceParallelPadder::padInputs(const GptModelInputs& source, TensorHolder& buffer_holder) const {
    if (!usesPadding(source)) {
        return source;
    }
    GptModelInputs out            = source;
    const int64_t  requests       = source.input_lengths.numel();
    const int64_t  tokens         = source.combo_tokens.numel();
    const auto     geometry       = computeGeometry(source);
    const bool     prefill        = geometry.prefill;
    const int64_t  extra_requests = geometry.extra_requests;
    const int64_t  extra_tokens   = geometry.extra_tokens;
    const int64_t  dummy_width    = geometry.dummy_width;
    if (!source.pp_intermediates.empty()) {
        // PP stages exchange rank-local SP shards (padded_tokens / tp_size rows)
        // directly, matching the CP+PP boundary contract without extra collectives.
        const int64_t expected_local_rows = geometry.padded_tokens / tp_size_;
        for (const auto& [name, tensor] : source.pp_intermediates) {
            RTP_LLM_CHECK_WITH_INFO(
                tensor.defined() && tensor.dim() >= 1 && tensor.size(0) == expected_local_rows,
                "SP PP intermediate [%s] expected %ld rank-local rows (padded_tokens=%ld, tp_size=%ld), got %ld",
                name.c_str(),
                expected_local_rows,
                geometry.padded_tokens,
                tp_size_,
                tensor.defined() && tensor.dim() >= 1 ? tensor.size(0) : int64_t{-1});
        }
    }
    if (!extra_tokens) {
        return out;
    }
#if USING_CUDA
    SequenceParallelPadParams pad_params;
    const auto                enqueue_pad = [&pad_params,
                              prefill](const torch::Tensor& src, const torch::Tensor& dst, int64_t dim, int64_t value) {
        // Prefill may pass temporary H2D tensors; keep its copies immediate.
        // Nonzero floating fills need typed ATen conversion rather than integer bits.
        if (prefill || !src.is_cuda() || !src.is_contiguous() || (value != 0 && src.is_floating_point())) {
            return false;
        }
        RTP_LLM_CHECK_WITH_INFO(pad_params.region_count < kMaxSequenceParallelPadRegions,
                                "too many SP padding regions");
        auto& region       = pad_params.regions[pad_params.region_count++];
        region.source      = static_cast<const uint8_t*>(src.data_ptr());
        region.destination = static_cast<uint8_t*>(dst.data_ptr());
        region.groups      = 1;
        for (int64_t i = 0; i < dim; ++i)
            region.groups *= src.size(i);
        region.source_group_bytes      = src.nbytes() / region.groups;
        region.destination_group_bytes = dst.nbytes() / region.groups;
        region.element_bytes           = static_cast<int32_t>(src.element_size());
        region.fill_bits               = static_cast<uint64_t>(value);
        return true;
    };
    const auto flush_padding = [&pad_params] {
        if (pad_params.region_count > 0) {
            invokeSequenceParallelPad(pad_params, c10::cuda::getCurrentCUDAStream().stream());
        }
    };
#else
    const auto enqueue_pad   = [](const torch::Tensor&, const torch::Tensor&, int64_t, int64_t) { return false; };
    const auto flush_padding = [] {};
#endif
    const auto append = [&](const torch::Tensor& tensor, int64_t rows, int64_t value, int64_t dim = 0) {
        if (!tensor.defined() || tensor.numel() == 0 || rows == 0)
            return tensor;
        auto       shape         = tensor.sizes().vec();
        const auto original_rows = shape[dim];
        shape[dim] += rows;
        // Allocate the final host buffer pinned from the start. Concatenating
        // and then pinning copied every input twice, including long Prefill
        // token arrays, on every rank before the first GPU kernel could run.
        auto options = tensor.options();
        if (tensor.device().is_cpu() && tensor.is_pinned()) {
            options = options.pinned_memory(true);
        }
        auto padded = torch::empty(shape, options);
        if (enqueue_pad(tensor, padded, dim, value)) {
            return padded;
        }
        padded.narrow(dim, 0, original_rows).copy_(tensor);
        padded.narrow(dim, original_rows, rows).fill_(value);
        return padded;
    };
    if (const auto* target_replay = source.targetLinearReplay()) {
        auto          replay = *target_replay;
        const int64_t batch  = replay.slot_ids.numel();
        RTP_LLM_CHECK_WITH_INFO(batch == requests, "LINEAR replay request count disagrees with SP input");
        for (auto* tensor : replay.tensors()) {
            RTP_LLM_CHECK_WITH_INFO(tensor->defined() && (tensor->dim() == 1 || tensor->dim() == 2)
                                        && tensor->size(tensor->dim() - 1) == requests,
                                    "LINEAR replay request rows disagree");
            const int64_t fill = tensor == &replay.slot_ids || tensor == &replay.active_block_ids
                                         || tensor == &replay.state_read_block_ids ?
                                     -1 :
                                     0;
            *tensor            = append(*tensor, extra_requests, fill, tensor->dim() - 1);
        }
        out.linear_replay = std::move(replay);
    }
    const auto append_prefill_token =
        [&buffer_holder, &append, prefill](const torch::Tensor& tensor, int64_t rows, int64_t value) {
            if (!prefill || !tensor.defined() || tensor.numel() == 0 || rows == 0 || !tensor.device().is_cpu()
                || !tensor.is_pinned()) {
                return append(tensor, rows, value);
            }
            // Keep the original pinned input alive while its H2D copy is queued.
            // Padding on CUDA avoids copying the full token array into a second
            // pinned host allocation before each Prefill forward.
            buffer_holder.hold_host(tensor);
            return append(tensor.to(torch::kCUDA, /*non_blocking=*/true), rows, value);
        };
    out.combo_tokens       = append_prefill_token(source.combo_tokens, extra_tokens, 0);
    if (source.last_hidden_states_is_sp_local && source.last_hidden_states.defined()) {
        const int64_t expected_local_rows = geometry.padded_tokens / tp_size_;
        RTP_LLM_CHECK_WITH_INFO(
            source.last_hidden_states.size(0) == expected_local_rows,
            "SP-local last_hidden_states expected %ld rows (padded_tokens=%ld, tp_size=%ld), got %ld",
            expected_local_rows,
            geometry.padded_tokens,
            tp_size_,
            source.last_hidden_states.size(0));
        out.last_hidden_states = source.last_hidden_states;
    } else {
        out.last_hidden_states = append(source.last_hidden_states, extra_tokens, 0);
    }
    if (source.combo_position_ids.defined() && source.combo_position_ids.numel() > 0) {
        const int64_t pos_factor = (tokens > 0 && source.combo_position_ids.numel() % tokens == 0) ?
                                       (source.combo_position_ids.numel() / tokens) :
                                       1;
        out.combo_position_ids   = append_prefill_token(source.combo_position_ids, extra_tokens * pos_factor, 0);
    }
    if (source.engram_token_windows.defined() && source.engram_token_windows.numel() > 0) {
        out.engram_token_windows = append(source.engram_token_windows, extra_tokens, -1);
    }
    out.combo_tokens_type_ids   = append(source.combo_tokens_type_ids, extra_tokens, 0);
    out.text_tokens_mask        = append(source.text_tokens_mask, extra_tokens, 1);
    out.input_lengths           = append(source.input_lengths, extra_requests, dummy_width);
    out.prefix_lengths          = append(source.prefix_lengths, extra_requests, 0);
    out.sequence_lengths        = append(source.sequence_lengths, extra_requests, 0);
    out.sequence_lengths_plus_1 = append(source.sequence_lengths_plus_1, extra_requests, 1);
    // Block zero is the cache manager's reserved null block, never a request block.
    if (source.kv_cache_block_id.defined())
        out.kv_cache_block_id = append(source.kv_cache_block_id, extra_requests, 0, source.kv_cache_block_id.dim() - 2);
    if (source.kv_cache_kernel_block_id.defined())
        out.kv_cache_kernel_block_id =
            append(source.kv_cache_kernel_block_id, extra_requests, 0, source.kv_cache_kernel_block_id.dim() - 2);
    flush_padding();
    return out;
}

torch::Tensor SequenceParallelPadder::slicePublicationBlockTable(const torch::Tensor&  table,
                                                                 const GptModelInputs& inputs,
                                                                 const GptModelInputs* logical_inputs) const {
    auto          rows = table;
    const int64_t logical_requests =
        logical_inputs && logical_inputs->input_lengths.defined() ? logical_inputs->input_lengths.numel() : 0;
    if (usesPadding(inputs) && logical_requests > 0) {
        RTP_LLM_CHECK_WITH_INFO(logical_requests <= table.size(0),
                                "SP publication requires all logical block-table rows");
        // Compute consumes the padded table, while prepareWriteCacheParams
        // retains the original request metadata. Never publish dummy rows.
        rows = table.narrow(0, 0, logical_requests);
    }
    return rows.is_cuda() ? rows.cpu() : rows;
}

std::optional<int64_t> SequenceParallelPadder::localWarmUpTokenCount(const GptModelInputs& inputs) const {
    if (!usesPadding(inputs) || !inputs.combo_tokens.defined() || inputs.combo_tokens.numel() <= 0
        || !inputs.input_lengths.defined() || inputs.input_lengths.numel() <= 0) {
        return std::nullopt;
    }
    const auto geometry = computeGeometry(inputs);
    RTP_LLM_CHECK_WITH_INFO(geometry.padded_tokens % tp_size_ == 0,
                            "SP padded tokens %ld must be divisible by tp_size %ld",
                            geometry.padded_tokens,
                            tp_size_);
    return geometry.padded_tokens / tp_size_;
}

}  // namespace rtp_llm
