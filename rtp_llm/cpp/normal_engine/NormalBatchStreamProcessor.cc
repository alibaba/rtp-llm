#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"

#include "autil/EnvUtil.h"
#include <cinttypes>
#include <cmath>

namespace rtp_llm {

NormalBatchStreamProcessor::NormalBatchStreamProcessor(
    const ModelConfig&                 model_config,
    const PDSepConfig&                 pd_sep_config,
    const ProfilingDebugLoggingConfig& profiling_debug_logging_config,
    const CacheConfig&                 cache_config,
    bool                               warm_up,
    int                                async_worker_count) {
    model_input_gatherer_config_.num_layers              = model_config.num_layers;
    model_input_gatherer_config_.vocab_size              = model_config.vocab_size;
    model_input_gatherer_config_.input_vocab_size        = model_config.input_vocab_size;
    model_input_gatherer_config_.has_positional_encoding = model_config.has_positional_encoding;
    model_input_gatherer_config_.is_multimodal           = model_config.mm_model_config.is_multimodal;
    model_input_gatherer_config_.has_engram              = !model_config.attn_config.v41_kv_source_layer_ids.empty();
    model_input_gatherer_config_.mm_position_ids_style =
        static_cast<PositionIdsStyle>(model_config.mm_model_config.mm_position_ids_style);
    model_input_gatherer_config_.position_id_len_factor     = model_config.attn_config.rope_config.index_factor;
    model_input_gatherer_config_.role_type                  = pd_sep_config.role_type;
    model_input_gatherer_config_.decode_entrance            = pd_sep_config.decode_entrance;
    model_input_gatherer_config_.seq_size_per_block         = cache_config.seq_size_per_block;
    model_input_gatherer_config_.kernel_seq_size_per_block  = cache_config.seq_size_per_block;
    model_input_gatherer_config_.kernel_blocks_per_kv_block = 1;
    model_input_gatherer_config_.kv_cache_group_nums        = cache_config.groupNums();
    model_input_gatherer_config_.use_opaque_kv_cache_store  = cache_config.use_opaque_kv_cache_store;
    if (model_input_gatherer_config_.kv_cache_group_nums > 0) {
        // Scalar layout metadata is meaningful only for a single group.
        // Multi-group consumers read their tagged specs and block tables.
        model_input_gatherer_config_.kernel_seq_size_per_block = 0;
        if (cache_config.groupNums() == 1) {
            const auto& group                                      = cache_config.topology().groups().front();
            model_input_gatherer_config_.block_stride_bytes        = group.kvBlockStrideBytes();
            model_input_gatherer_config_.scale_stride_bytes        = group.kvScaleStrideBytes();
            model_input_gatherer_config_.kernel_seq_size_per_block = group.kernelSeqSizePerBlock();
        }
        model_input_gatherer_config_.kernel_blocks_per_kv_block = cache_config.topology().maxKernelBlocksPerKvBlock();
        const auto& topology_groups                             = cache_config.topology().groups();
        model_input_gatherer_config_.kv_cache_group_types.reserve(topology_groups.size());
        model_input_gatherer_config_.kv_cache_group_tags = cache_config.groupTags();
        for (const auto& group : topology_groups) {
            model_input_gatherer_config_.kv_cache_group_types.push_back(group.policy.group_type);
        }
    }
    model_input_gatherer_config_.warm_up                 = warm_up;
    model_input_gatherer_config_.enable_detail_log       = profiling_debug_logging_config.enable_detail_log;
    model_input_gatherer_config_.enable_model_inputs_log = profiling_debug_logging_config.enable_model_inputs_log;

    if (!warm_up && pd_sep_config.role_type == RoleType::PREFILL) {
        const auto expression = autil::EnvUtil::getEnv("RTP_LLM_PREFILL_FORMULA");
        if (!expression.empty()) {
            prefill_formula_ = PrefillTimeFormula::parse(expression);
            RTP_LLM_CHECK_WITH_INFO(prefill_formula_.has_value(), "Invalid RTP_LLM_PREFILL_FORMULA");
        }
    }

    model_input_gatherer_   = std::make_unique<NormalModelInputGatherer>(model_input_gatherer_config_);
    sampler_input_gatherer_ = std::make_unique<NormalSamplerInputGatherer>();
    output_dispatcher_ = std::make_unique<NormalOutputDispatcher>(model_config.output_vocab_ids, async_worker_count);
}

void NormalBatchStreamProcessor::recordPrefillBatch(const StreamGroups&             streams,
                                                    RtpLLMExecutorMetricsCollector& metrics) {
    const auto& contexts = streams.contextStreams();
    if (model_input_gatherer_config_.role_type != RoleType::PREFILL || model_input_gatherer_config_.warm_up
        || contexts.empty() || !streams.decodeStreams().empty() || streams.isFakeStream()) {
        return;
    }
    PrefillBatchInfo info;
    info.batch_id   = ++next_prefill_batch_id_;
    info.batch_size = contexts.size();
    info.actual_ms  = metrics.model_forward_us / 1000.0;
    std::vector<PrefillTimeFormula::Item> items;
    if (prefill_formula_)
        items.reserve(contexts.size());
    for (const auto& stream : contexts) {
        const PrefillTimeFormula::Item item{stream->seqLength(), stream->prefixLength()};
        info.input_tokens += item.input_tokens;
        info.hit_tokens += item.hit_tokens;
        if (prefill_formula_)
            items.push_back(item);
    }
    info.compute_tokens = info.input_tokens - info.hit_tokens;
    if (prefill_formula_) {
        const double predicted = prefill_formula_->predictMs(items);
        if (std::isfinite(predicted) && predicted >= 0) {
            info.predicted_ms            = predicted;
            info.gap_ms                  = info.actual_ms - predicted;
            metrics.prefill_predicted_ms = predicted;
        }
    }
    for (const auto& stream : contexts) {
        if (stream->generateConfig()->aux_info)
            stream->setPrefillBatchInfo(info);
    }
    static const bool enabled = autil::EnvUtil::getEnv("RTP_LLM_PREFILL_GAP_LOG", false);
    if (!enabled)
        return;
    if (!info.predicted_ms) {
        RTP_LLM_LOG_INFO("[prefill_forward] batch_id=%" PRId64 " batch_size=%" PRId64 " compute_tokens=%" PRId64
                         " actual_ms=%.4f",
                         info.batch_id,
                         info.batch_size,
                         info.compute_tokens,
                         info.actual_ms);
        return;
    }
    std::string detail;
    for (const auto& item : items) {
        if (!detail.empty())
            detail += ',';
        detail += std::to_string(item.input_tokens) + ':' + std::to_string(item.hit_tokens);
    }
    RTP_LLM_LOG_INFO("[prefill_gap] batch=%zu input_tokens=%" PRId64 " hit_tokens=%" PRId64 " compute_tokens=%" PRId64
                     " predicted_ms=%.4f actual_ms=%.4f gap_ms=%.4f seq=%s batch_id=%" PRId64,
                     items.size(),
                     info.input_tokens,
                     info.hit_tokens,
                     info.compute_tokens,
                     *info.predicted_ms,
                     info.actual_ms,
                     *info.gap_ms,
                     detail.c_str(),
                     info.batch_id);
}

absl::Status NormalBatchStreamProcessor::dispatch(const StreamGroups& stream_groups,
                                                  const MergedOutput& merge_outputs) const {
    return output_dispatcher_->dispatch(stream_groups, merge_outputs);
}

absl::Status NormalBatchStreamProcessor::dispatchPrefillOnly(
    const StreamGroups&                                   stream_groups,
    GenerationPrefillCudaGraphStatus                      generation_prefill_cuda_graph_status) const {
    for (const auto& stream : stream_groups.allStreams()) {
        auto             empty_token_ids = torch::empty({stream->currentBatchSize(), 0}, torch::kInt32);
        StreamUpdateInfo update_info{empty_token_ids,
                                     /*num_new_tokens=*/0,
                                     /*hidden_states=*/torch::Tensor(),
                                     /*logits=*/torch::Tensor(),
                                     /*softmax_probs=*/torch::Tensor(),
                                     /*cum_log_probs=*/torch::Tensor(),
                                     /*all_probs=*/torch::Tensor(),
                                     /*loss=*/torch::Tensor(),
                                     /*src_batch_indices=*/torch::Tensor(),
                                     /*all_hidden_states=*/torch::Tensor(),
                                     /*update_remote_generate=*/false,
                                     /*force_update_info=*/false,
                                     /*prompt_logits=*/std::nullopt,
                                     /*error_info=*/std::nullopt,
                                     generation_prefill_cuda_graph_status};
        stream->update(update_info);
    }
    return absl::OkStatus();
}

absl::StatusOr<GptModelInputs> NormalBatchStreamProcessor::gatherModelInput(const StreamGroups& stream_groups,
                                                                            TensorHolder&       host_holder) const {
    return model_input_gatherer_->gather(stream_groups, host_holder);
}

absl::StatusOr<SamplerInputs> NormalBatchStreamProcessor::gatherSamplerInput(
    const StreamGroups& stream_groups, const GptModelInputs& model_inputs, const GptModelOutputs& model_output) const {
    return sampler_input_gatherer_->gather(stream_groups, model_inputs, model_output);
}

absl::StatusOr<torch::Tensor> NormalBatchStreamProcessor::gatherKvCacheKernelBlockId(
    const StreamGroups& stream_groups, const std::vector<std::string>& group_tags, TensorHolder& host_holder) const {
    return model_input_gatherer_->gatherKvCacheKernelBlockId(stream_groups, group_tags, host_holder);
}

SamplerInputs NormalBatchStreamProcessor::allocateSamplerInputs(const StreamGroups& stream_groups,
                                                                size_t              total_batch_size_in,
                                                                size_t              total_batch_size_out,
                                                                size_t              propose_step,
                                                                bool                materialize_host_token_ids) const {
    return sampler_input_gatherer_->allocateSamplerInputs(
        stream_groups, total_batch_size_in, total_batch_size_out, propose_step, materialize_host_token_ids);
}

void NormalBatchStreamProcessor::fillSamplerCommonInputs(SamplerInputs&                sampler_inputs,
                                                         std::list<GenerateStreamPtr>& all_streams,
                                                         bool                          score_batch,
                                                         size_t                        propose_step) const {
    sampler_input_gatherer_->fillSamplerCommonInputs(sampler_inputs, all_streams, score_batch, propose_step);
}

void NormalBatchStreamProcessor::setLogitsProcessorInputs(SamplerInputs&                sampler_inputs,
                                                          std::list<GenerateStreamPtr>& all_streams,
                                                          bool                          score_batch) const {
    sampler_input_gatherer_->setLogitsProcessorInputs(sampler_inputs, all_streams, score_batch);
}

}  // namespace rtp_llm
