#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"

#include <algorithm>
#include <chrono>
#include <numeric>

namespace rtp_llm {

std::shared_ptr<NormalGenerateStream> makeFakeStream(int                    max_new_tokens,
                                                     size_t                 reserved_blocks,
                                                     const ModelConfig&     model_config,
                                                     const RuntimeConfig&   runtime_config,
                                                     const ResourceContext& resource_context) {
    std::shared_ptr<GenerateInput> fake_input   = std::make_shared<GenerateInput>();
    fake_input->input_ids                       = torch::zeros({1}, torch::kInt32);
    fake_input->generate_config                 = std::make_shared<GenerateConfig>();
    fake_input->generate_config->max_new_tokens = max_new_tokens;
    fake_input->generate_config->top_k          = 1;
    fake_input->begin_time_us                   = autil::TimeUtility::currentTimeInMicroSeconds();
    fake_input->fake_query                      = true;

    auto fake_stream = std::make_shared<NormalGenerateStream>(
        fake_input, model_config, runtime_config, resource_context, nullptr, max_new_tokens);
    fake_stream->setIsFakeStream(true);
    fake_stream->setMetricsReporter(nullptr);
    fake_stream->fakeInitKVBlock(reserved_blocks);

    return fake_stream;
}

ErrorResult<GenerateOutputs> NormalGenerateStream::nextOutput(int64_t wait_timeout_ms) {
    auto result = nextOutputForRpc(wait_timeout_ms);
    if (result.ok() && result.value().batched_output) {
        // nextOutputForRpc has released mutex_. Materialization only reads the
        // owned snapshot, so it cannot delay scheduling or safe KV reclamation.
        return materializeTerminalOutput(std::move(result.value()));
    }
    return result;
}

ErrorResult<GenerateOutputs> NormalGenerateStream::nextOutputForRpc(int64_t wait_timeout_ms) {
    RTP_LLM_CHECK_WITH_INFO(wait_timeout_ms >= 0, "nextOutput wait_timeout_ms must be non-negative");

    const auto stream_timeout_ms = getTimeoutMs();
    auto       stream_deadline   = std::chrono::steady_clock::time_point::max();

    std::unique_lock<std::mutex> lock(*mutex_);

    if (stream_timeout_ms > 0 && !consumerFinishedWithoutLock()) {
        const auto elapsed_us   = autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_;
        const auto remaining_us = std::max<int64_t>(stream_timeout_ms * 1000 - elapsed_us, 0);
        stream_deadline         = std::chrono::steady_clock::now() + std::chrono::microseconds(remaining_us);
    }
    if (!consumerReadyWithoutLock()) {
        if (wait_timeout_ms == 0 && stream_timeout_ms <= 0) {
            consumer_cv_->wait(lock, [this] { return consumerReadyWithoutLock(); });
        } else {
            auto wait_deadline = stream_deadline;
            if (wait_timeout_ms > 0) {
                wait_deadline = std::min(stream_deadline,
                                         std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_timeout_ms));
            }

            if (!consumer_cv_->wait_until(lock, wait_deadline, [this] { return consumerReadyWithoutLock(); })) {
                if (stream_timeout_ms > 0 && std::chrono::steady_clock::now() >= stream_deadline
                    && !consumerFinishedWithoutLock()) {
                    const auto running_time_ms =
                        (autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_) / 1000;
                    reportTimeoutWithoutLock(running_time_ms, stream_timeout_ms);
                } else {
                    return ErrorInfo(ErrorCode::OUTPUT_QUEUE_NO_UPDATE,
                                     "output queue has no update within " + std::to_string(wait_timeout_ms) + " ms");
                }
            }
        }
    }
    // Preserve existing precedence: terminal errors override queued output.
    if (hasErrorWithoutLock()) {
        return statusInfoWithoutLock();
    }

    // Normal completion is reported only after the final output is drained.
    if (!generate_outputs_.empty()) {
        auto output = std::move(generate_outputs_.front());
        generate_outputs_.pop_front();
        if (output.batched_output) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("output.dequeue_terminal(id=%ld)", output.request_id);
        }
        if (output.frontend_metric_only) {
            output = takeLatestFrontendMetricOutput(std::move(output));
        }
        // Take a completed, immutable snapshot here. Serialization never waits
        // on executor state and cannot drain samples from a future iteration.
        fillFrontendTimingCounters(output);
        output.frontend_sp_tpot_samples.swap(frontend_sp_tpot_samples_);
        frontend_timing_dirty_ = false;
        return output;
    }

    if (consumerFinishedWithoutLock()) {
        return ErrorInfo(ErrorCode::FINISHED, "finished");
    }

    RTP_LLM_FAIL("consumer is ready without an error, output, or finished state");
}

bool NormalGenerateStream::hasPendingFrontendMetrics() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return frontend_metrics_pending_steps_ > 0;
}

bool NormalGenerateStream::hasOutput() {
    std::lock_guard<std::mutex> lock(*mutex_);
    return !generate_outputs_.empty()
           && (!generate_outputs_.front().frontend_metrics_terminal || frontend_metrics_pending_steps_ == 0);
}

bool NormalGenerateStream::consumerReadyWithoutLock() const {
    if (hasErrorWithoutLock()) {
        return true;
    }
    if (!generate_outputs_.empty()) {
        return !generate_outputs_.front().frontend_metrics_terminal || frontend_metrics_pending_steps_ == 0;
    }
    return frontend_metrics_pending_steps_ == 0 && consumerFinishedWithoutLock();
}

bool NormalGenerateStream::beginFrontendMetricsStep() {
    std::lock_guard<std::mutex> lock(*mutex_);
    if (!generate_input_->generate_config->frontend_metric_streaming || isFakeStream() || hasErrorWithoutLock()
        || consumerFinishedWithoutLock()) {
        return false;
    }
    ++frontend_metrics_pending_steps_;
    return true;
}

void NormalGenerateStream::endFrontendMetricsStep() {
    std::lock_guard<std::mutex> lock(*mutex_);
    RTP_LLM_CHECK(frontend_metrics_pending_steps_ > 0);
    --frontend_metrics_pending_steps_;
    if (frontend_metrics_pending_steps_ == 0 && pending_prefill_publication_) {
        auto publish                 = std::move(pending_prefill_publication_);
        pending_prefill_publication_ = {};
        if (!hasErrorWithoutLock()) {
            publish();
        }
    }
    if (frontend_timing_dirty_ && !hasErrorWithoutLock() && generate_outputs_.empty()
        && !consumerFinishedWithoutLock()) {
        enqueueLatestFrontendMetricOutput(prepareFrontendMetricOutput());
    }
    consumer_cv_->notify_all();
}

bool NormalGenerateStream::publishFrontendMetrics(const FrontendMetricUpdate& update) {
    std::lock_guard<std::mutex> lock(*mutex_);
    if (hasErrorWithoutLock() || frontend_metrics_pending_steps_ == 0) {
        return false;
    }
    frontend_timing_dirty_ |=
        update.sp_tpot_us.has_value() || update.generate_tokens > 0
        || (update.execute_time_us > 0 && (update.context_tokens > 0 || update.context_tokens_with_cache > 0));
    if (update.execute_time_us > 0) {
        if (update.context_tokens > 0) {
            frontend_context_token_num_ += update.context_tokens;
            frontend_context_execute_time_us_ += update.execute_time_us;
        }
        if (update.context_tokens_with_cache > 0) {
            frontend_context_token_num_with_cache_ += update.context_tokens_with_cache;
            frontend_context_execute_time_with_cache_us_ += update.execute_time_us;
        }
    }
    // The engine's generate TPS numerator is independent of execution timing.
    if (update.generate_tokens > 0) {
        frontend_generate_token_num_ += update.generate_tokens;
        frontend_generate_execute_time_us_ += std::max<int64_t>(update.execute_time_us, 0);
    }
    if (update.sp_tpot_us.has_value()) {
        frontend_sp_tpot_samples_.emplace_back(++frontend_sp_tpot_sequence_, *update.sp_tpot_us);
    }
    return true;
}

void NormalGenerateStream::fillFrontendTimingCounters(GenerateOutputs& generate_results) {
    if (!generate_input_->generate_config->frontend_metric_streaming) {
        return;
    }
    if (frontend_context_token_num_ > 0) {
        generate_results.frontend_context_token_num = frontend_context_token_num_;
    }
    if (frontend_context_token_num_with_cache_ > 0) {
        generate_results.frontend_context_token_num_with_cache = frontend_context_token_num_with_cache_;
    }
    if (frontend_context_execute_time_us_ > 0) {
        generate_results.frontend_context_execute_time_us = frontend_context_execute_time_us_;
    }
    if (frontend_context_execute_time_with_cache_us_ > 0) {
        generate_results.frontend_context_execute_time_with_cache_us = frontend_context_execute_time_with_cache_us_;
    }
    if (frontend_generate_token_num_ > 0) {
        generate_results.frontend_generate_token_num = frontend_generate_token_num_;
    }
    if (frontend_generate_execute_time_us_ > 0) {
        generate_results.frontend_generate_execute_time_us = frontend_generate_execute_time_us_;
    }
}

void NormalGenerateStream::fillFrontendMetricCounters(GenerateOutputs& generate_results) {
    if (!generate_input_->generate_config->frontend_metric_streaming) {
        return;
    }
    generate_results.frontend_input_len = generate_input_->inputLength();
    int64_t frontend_output_len         = 0;
    for (size_t i = 0; i < currentBatchSize(); ++i) {
        frontend_output_len += subGenerateOutputLength(i);
    }
    generate_results.frontend_output_len = frontend_output_len;
    fillFrontendTimingCounters(generate_results);
    generate_results.frontend_speculative_verify_rounds = sp_iter_count_;
    generate_results.frontend_speculative_accepted_token_num =
        sp_iter_count_
        + std::accumulate(
            speculative_accepted_tokens_per_pos_.begin(), speculative_accepted_tokens_per_pos_.end(), int64_t{0});
    generate_results.frontend_speculative_proposed_draft_tokens = speculative_proposed_draft_tokens_;
}

bool NormalGenerateStream::canDeferTerminalOutput(const StreamUpdateInfo& update_info) const {
    const auto& config = *generate_input_->generate_config;
    // First implementation: ordinary non-streaming terminal tokens/scores.
    // PD handoff and optional tensor outputs keep their established behavior.
    // The compact RPC representation requires at least one beam. Preserve the
    // materialized empty result when variable beam counts reach zero.
    return finished_ && currentBatchSize() > 0 && !config.is_streaming && !queryPdSep() && !config.return_logits
           && !config.return_prompt_logits && !config.return_hidden_states && !config.return_all_hidden_states
           && !config.return_softmax_probs && !config.return_logprobs
           && config.return_all_probs == ReturnAllProbsMode::NONE && config.calculate_loss == 0 && !loss_.defined()
           && !custom_output_.defined() && !update_info.prompt_logits.has_value()
           && (!update_info.cum_log_probs.defined()
               || (cumLogProbs().device().is_cpu() && cumLogProbs().scalar_type() == torch::kFloat32
                   && cumLogProbs().dim() >= 1));
}

AuxInfo NormalGenerateStream::prepareAuxInfo(size_t output_end) const {
    AuxInfo aux;
    aux.iter_count = iter_count_;
    if (!generate_input_->generate_config->aux_info) {
        return aux;
    }
    aux.cost_time_us                        = autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_;
    aux.first_token_cost_time_us            = complete_token_ids_->firstTokenLatencyUs();
    aux.wait_time_us                        = wait_time_us_;
    aux.input_len                           = generate_input_->promptLength();
    aux.prefix_len                          = generate_input_->prefix_length;
    aux.output_len                          = output_end - generate_input_->inputLength();
    aux.step_output_len                     = output_end - last_output_pos_;
    aux.writeback_first_use_len             = std::min(initialReuseLength(), writeback_first_use_length_);
    aux.reuse_len                           = initialReuseLength() - aux.writeback_first_use_len;
    aux.pd_sep                              = queryPdSep();
    aux.local_reuse_len                     = local_reuse_length_;
    aux.remote_reuse_len                    = remote_reuse_length_;
    aux.memory_reuse_len                    = host_reuse_length_;
    aux.disk_reuse_len                      = disk_reuse_length_;
    aux.xgrammar_update_timeout             = xgrammarUpdateTimedOut();
    aux.speculative_verified_draft_tokens   = speculative_verified_draft_tokens_;
    aux.speculative_draft_rounds            = sp_iter_count_;
    aux.speculative_accepted_tokens_per_pos = speculative_accepted_tokens_per_pos_;
    aux.generation_prefill_cuda_graph_status =
        generationPrefillCudaGraphStatusString(generation_prefill_cuda_graph_status_);
    aux.multimodal_lengths = generate_input_->multimodalLengths();
    return aux;
}

GenerateOutputs NormalGenerateStream::snapshotTerminalOutput(const StreamUpdateInfo& update_info) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("output.snapshot_terminal(id=%ld,beams=%d)", request_id_, currentBatchSize());
    const int64_t batch_size = currentBatchSize();
    const int64_t output_len = seqLength() - last_output_pos_;
    auto          snapshot   = std::make_shared<BatchedGenerateOutput>();
    // Copy only the returned suffix (e.g. 1024 x 3 ints), not the 500-token
    // prompt/history. Independent storage also protects against forced updates
    // and speculative stream copies retaining aliases of CompleteTokenIds.
    snapshot->output_ids = complete_token_ids_->completeTokenIds()
                               .narrow(0, 0, batch_size)
                               .narrow(1, last_output_pos_, output_len)
                               .clone()
                               .unsqueeze(1);
    snapshot->aux_info = prepareAuxInfo(seqLength());
    if (generate_input_->generate_config->aux_info && update_info.cum_log_probs.defined()) {
        // Dispatcher has completed D2H before entering update(). Clone only
        // this request's final scores to detach from reusable sampler input.
        snapshot->cum_log_probs = cumLogProbs().narrow(0, 0, batch_size).clone(at::MemoryFormat::Contiguous);
    }
    GenerateOutputs result;
    result.request_id                = request_id_;
    result.batched_output            = std::move(snapshot);
    result.frontend_metrics_terminal = consumerFinishedWithoutLock();
    fillFrontendMetricCounters(result);
    return result;
}

GenerateOutputs NormalGenerateStream::materializeTerminalOutput(GenerateOutputs output) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("output.materialize_terminal(id=%ld)", output.request_id);
    const auto    snapshot   = std::move(output.batched_output);
    const int64_t batch_size = snapshot->output_ids.size(0);
    output.generate_outputs.reserve(batch_size);
    for (int64_t i = 0; i < batch_size; ++i) {
        GenerateOutput row;
        row.finished   = true;
        row.output_ids = snapshot->output_ids.select(0, i);
        row.aux_info   = snapshot->aux_info;
        if (snapshot->cum_log_probs.defined()) {
            row.aux_info.cum_log_probs = snapshot->cum_log_probs.narrow(0, i, 1);
        }
        output.generate_outputs.emplace_back(std::move(row));
    }
    return output;
}

torch::Tensor NormalGenerateStream::selectLogits(const torch::Tensor& logits) const {
    const auto& select_tokens_id = generate_input_->generate_config->select_tokens_id;
    if (select_tokens_id.empty()) {
        return logits;
    }
    const auto out_of_bound_token_id =
        std::find_if_not(select_tokens_id.begin(), select_tokens_id.end(), [this](int select_token_id) {
            return select_token_id >= 0 && select_token_id < vocabSize();
        });
    if (out_of_bound_token_id != select_tokens_id.end()) {
        RTP_LLM_LOG_WARNING("select_token_id out of bound, expected >= 0 and < vocab size [%d], found [%d]",
                            vocabSize(),
                            *out_of_bound_token_id);
        return torch::empty({0, 0}, logits.options());
    }
    const auto select_indices =
        torch::tensor(std::vector<int64_t>(select_tokens_id.begin(), select_tokens_id.end()), torch::kLong)
            .to(logits.device());
    return logits.index_select(1, select_indices);
}

GenerateOutputs NormalGenerateStream::prepareGenerateOutput(const StreamUpdateInfo& update_info, size_t output_end) {
    size_t          output_len = output_end - last_output_pos_;
    GenerateOutputs generate_results;
    const auto&     cum_log_probs_             = sampling_state_.cum_log_probs;
    const auto&     all_probs_                 = sampling_state_.all_probs;
    const auto&     softmax_probs_             = sampling_state_.softmax_probs;
    generate_results.request_id                = request_id_;
    generate_results.frontend_metrics_terminal = consumerFinishedWithoutLock();
    fillFrontendMetricCounters(generate_results);

    torch::Tensor logits_result;
    if (returnLogits() && update_info.logits.defined()) {
        logits_result = selectLogits(update_info.logits);
    }

    auto output_all_probs = all_probs_;
    if (output_all_probs.defined() && output_all_probs.dim() == 3 && update_info.speculative_token_begin >= 0) {
        const int64_t row = static_cast<int64_t>(output_end) - update_info.speculative_token_begin - 1;
        RTP_LLM_CHECK_WITH_INFO(row >= 0 && row < output_all_probs.size(1),
                               "MTP probabilities do not cover output position");
        output_all_probs = output_all_probs.select(1, row);
    }

    // CompleteTokenIds has already applied this step, so currentBatchSize is the output row count.
    for (int i = 0; i < currentBatchSize(); i++) {
        GenerateOutput generate_output;
        generate_output.output_ids = torch::empty({1, (int64_t)output_len}, torch::kInt32);

        // TODO(xinfei.sxf) optimize this copy : only copy last token
        if (output_len > 0) {
            complete_token_ids_->copyTokensTo(
                i, generate_output.output_ids.data_ptr<int32_t>(), last_output_pos_, output_len);
        }
        if (logits_result.defined()) {
            if (logits_result.size(0) <= 1) {
                generate_output.logits = logits_result.cpu().clone();
            } else {
                generate_output.logits = logits_result.narrow(0, i, 1).cpu().clone();
            }
        }
        if (generate_input_->generate_config->return_logprobs) {
            RTP_LLM_CHECK(last_output_pos_ >= (size_t)inputLength());
            const int64_t total_output_len   = seqLength() - inputLength();
            const int64_t chunk_output_start = last_output_pos_ - inputLength();
            // Split streaming frames cover [last_output_pos_, output_end) only; narrow the logprobs window to it.
            const int64_t chunk_output_end = static_cast<int64_t>(output_end) - inputLength();
            RTP_LLM_CHECK(chunk_output_end >= chunk_output_start && chunk_output_end <= total_output_len);
            RTP_LLM_CHECK(logprobs_history_size_ <= total_output_len);
            const int64_t content_output_start = total_output_len - logprobs_history_size_;
            const int64_t compact_output_start =
                std::clamp<int64_t>(content_output_start, chunk_output_start, chunk_output_end);
            const int64_t logprobs_offset = compact_output_start - chunk_output_start;
            const int64_t logprobs_count  = chunk_output_end - compact_output_start;
            RTP_LLM_CHECK(logprobs_offset >= 0 && logprobs_offset <= static_cast<int64_t>(output_len));
            RTP_LLM_CHECK(logprobs_count >= 0 && logprobs_offset + logprobs_count == static_cast<int64_t>(output_len));
            generate_output.logprobs_offset = static_cast<int32_t>(logprobs_offset);
            generate_output.logprobs_count  = static_cast<int32_t>(logprobs_count);

            if (logprobs_count > 0) {
                RTP_LLM_CHECK(token_logprobs_.defined());
                RTP_LLM_CHECK(top_logprob_token_ids_.defined());
                RTP_LLM_CHECK(top_logprobs_.defined());
                const int64_t history_start = compact_output_start - content_output_start;
                RTP_LLM_CHECK(history_start + logprobs_count <= logprobs_history_size_);
                RTP_LLM_CHECK(logprobs_history_size_ <= token_logprobs_.size(1));
                // Preserve NaN/+Inf diagnostics while matching the output floor for log(0).
                constexpr float min_output_logprob = -9999.0f;
                generate_output.token_logprobs =
                    token_logprobs_[i].narrow(0, history_start, logprobs_count).clamp_min(min_output_logprob);
                generate_output.top_logprob_token_ids =
                    top_logprob_token_ids_[i].narrow(0, history_start, logprobs_count).clone();
                generate_output.top_logprobs =
                    top_logprobs_[i].narrow(0, history_start, logprobs_count).clamp_min(min_output_logprob);
            }
        }



        if (generate_input_->generate_config->return_hidden_states && update_info.hidden_states.defined()) {
            if (update_info.hidden_states.size(0) == 1) {
                generate_output.hidden_states = update_info.hidden_states.cpu();
            } else {
                generate_output.hidden_states = update_info.hidden_states.narrow(0, i, 1).cpu();
            }
        }
        if (generate_input_->generate_config->return_all_hidden_states && update_info.all_hidden_states.defined()
            && iter_count_ == 1) {
            generate_output.all_hidden_states = update_info.all_hidden_states.cpu();
        }
        if (loss_.defined()) {
            RTP_LLM_CHECK_WITH_INFO(loss_index_ == inputLength() - 1,
                                    "loss index should be input len [%d] - 1 but is [%d]",
                                    inputLength(),
                                    loss_index_);
            if (generate_input_->generate_config->calculate_loss == 1) {
                generate_output.loss = torch::mean(loss_).exp().cpu().unsqueeze(0);
            } else {
                generate_output.loss = loss_;
            }
        }
        if (custom_output_.defined()) {
            generate_output.custom_output =
                custom_output_.size(0) == 1 ? custom_output_ : custom_output_.narrow(0, i, 1);
        }

        if (update_info.prompt_logits.has_value()) {
            generate_output.prompt_logits = update_info.prompt_logits;
        }

        generate_output.finished = output_end == static_cast<size_t>(seqLength()) && isSubGenerateDoneWithoutLock(i);
        generate_output.aux_info = prepareAuxInfo(output_end);
        if (generate_input_->generate_config->aux_info) {
            if (calculateSoftmaxProbs() && softmax_probs_.defined()) {
                generate_output.aux_info.softmax_probs =
                    softmax_probs_[i].narrow(0, last_output_pos_, output_len).clone();
            }
            if (update_info.cum_log_probs.defined()) {
                generate_output.aux_info.cum_log_probs = cum_log_probs_.narrow(0, i, 1).cpu().clone();
            }
        }
        // all_probs is returned as an independent tensor in FlattenOutputPB.
        // Disabling auxiliary metadata must not discard this explicit output.
        if (generate_input_->generate_config->return_all_probs != ReturnAllProbsMode::NONE) {
            if (!update_info.all_probs.defined()) {
                throw std::runtime_error("all_probs is not while generate_config return_all_probs is true");
            }
            generate_output.aux_info.all_probs = output_all_probs.narrow(0, i, 1).clone();
        }
        // hidden_states post process
        if (generate_output.finished && generate_input_->generate_config->return_hidden_states
            && generate_output.hidden_states.has_value()
            && (generate_input_->generate_config->hidden_states_cut_dim > 0
                || generate_input_->generate_config->normalized_hidden_states)) {
            auto hidden_states_tensor = generate_output.hidden_states.value();
            if (generate_input_->generate_config->hidden_states_cut_dim > 0) {
                hidden_states_tensor = hidden_states_tensor.index(
                    {torch::indexing::Slice(),
                     torch::indexing::Slice(0, generate_input_->generate_config->hidden_states_cut_dim)});
            }
            if (generate_input_->generate_config->normalized_hidden_states) {
                hidden_states_tensor = torch::nn::functional::normalize(
                    hidden_states_tensor, torch::nn::functional::NormalizeFuncOptions().p(2).dim(-1));
            }
            generate_output.hidden_states = hidden_states_tensor.cpu().clone();
        }

        generate_results.generate_outputs.emplace_back(std::move(generate_output));
    }
    return generate_results;
}

GenerateOutputs NormalGenerateStream::prepareFrontendMetricOutput() {
    const size_t    step_output_len = seqLength() - last_frontend_metric_output_pos_;
    GenerateOutputs generate_results;
    generate_results.request_id           = request_id_;
    generate_results.frontend_metric_only = true;
    fillFrontendMetricCounters(generate_results);

    for (int i = 0; i < currentBatchSize(); ++i) {
        GenerateOutput generate_output;
        generate_output.finished = false;
        if (generate_input_->generate_config->aux_info) {
            generate_output.aux_info.iter_count   = iter_count_;
            generate_output.aux_info.cost_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - begin_time_us_;
            generate_output.aux_info.first_token_cost_time_us = complete_token_ids_->firstTokenLatencyUs();
            generate_output.aux_info.wait_time_us             = wait_time_us_;
            generate_output.aux_info.input_len                = generate_input_->promptLength();
            generate_output.aux_info.prefix_len               = generate_input_->prefix_length;
            generate_output.aux_info.output_len               = subGenerateOutputLength(i);
            generate_output.aux_info.step_output_len          = step_output_len;
            generate_output.aux_info.reuse_len                = initial_reuse_length_;
            generate_output.aux_info.pd_sep                   = queryPdSep();
        }
        generate_results.generate_outputs.emplace_back(std::move(generate_output));
    }
    return generate_results;
}

void NormalGenerateStream::enqueueGenerateOutput(GenerateOutputs&& generate_results) {
    if (generate_outputs_.size() >= kOutputCapacity) {
        /* No matter if the queue is full for any reason,
           the stream will be set to stop directly to prevent the push to queue from getting stuck. */
        reportErrorWithoutLock(ErrorCode::OUTPUT_QUEUE_FULL, "output queue is full");
    } else {
        generate_outputs_.push_back(std::move(generate_results));
        consumer_cv_->notify_all();
    }
}

void NormalGenerateStream::enqueueLatestFrontendMetricOutput(GenerateOutputs&& generate_results) {
    latest_frontend_metric_output_ = std::move(generate_results);
    if (frontend_metric_marker_pending_) {
        return;
    }

    // The queue carries only one lightweight marker. The cumulative metric
    // payload lives in latest_frontend_metric_output_ and is overwritten on
    // every step, so a slow consumer receives the newest snapshot without
    // metric frames ever exhausting the business output queue.
    GenerateOutputs marker;
    marker.request_id           = request_id_;
    marker.frontend_metric_only = true;
    if (generate_outputs_.size() < kOutputCapacity) {
        generate_outputs_.push_back(std::move(marker));
        frontend_metric_marker_pending_ = true;
        consumer_cv_->notify_all();
    }
}

GenerateOutputs NormalGenerateStream::takeLatestFrontendMetricOutput(GenerateOutputs&& marker) {
    if (latest_frontend_metric_output_.has_value()) {
        marker = std::move(latest_frontend_metric_output_.value());
        latest_frontend_metric_output_.reset();
    }
    frontend_metric_marker_pending_ = false;
    return marker;
}

void NormalGenerateStream::updateOutput(const StreamUpdateInfo& update_info) {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    // TODO(xinfei.sxf) consider the case of pd-sep first token finished.

    // Prefill is followed by one or more decode updates. Decode uses the
    // default NOT_REQUESTED value, so retain the first meaningful prefill
    // result until the request's final/streaming response is serialized.
    if (update_info.generation_prefill_cuda_graph_status != GenerationPrefillCudaGraphStatus::NOT_REQUESTED) {
        generation_prefill_cuda_graph_status_ = update_info.generation_prefill_cuda_graph_status;
    }

    if (update_info.loss.defined()) {
        setLoss(update_info.loss);
    }

    if (update_info.custom_output.defined()) {
        // Dispatcher already staged to CPU; clone to release its shared pinned buffer.
        custom_output_ = update_info.custom_output.clone();
    }

    // TODO(wangyin.yx): check behaviour of update_info.hidden_states under mtp/eagle model
    if (needReturnHiddenStates() && update_info.all_hidden_states.defined()) {
        last_hidden_states_ = update_info.all_hidden_states;
    }

    if (calculateSoftmaxProbs() && update_info.softmax_probs.defined()) {
        RTP_LLM_CHECK(update_info.softmax_probs.dim() == 2);
        RTP_LLM_CHECK(update_info.softmax_probs.size(1) == update_info.num_new_tokens);
        setSoftmaxProbs(
            update_info.softmax_probs, seqLength() - update_info.num_new_tokens, update_info.src_batch_indices);
    }

    // PD handoff must happen before finished_ assignment.
    if (!finished_ && queryPdSep() && update_info.update_remote_generate
        && resourceContext().role_type == RoleType::PREFILL) {
        const auto& config = *generate_input_->generate_config;
        if (config.calculate_loss != 0 && (!loss_.defined() || loss_index_ != inputLength() - 1)) {
            reportErrorWithoutLock(ErrorCode::EXECUTION_EXCEPTION, "Prefill did not produce the requested prompt loss");
            return;
        }
        auto& rc = resourceContext();

        reportEventWithoutLock(StreamEvents::PrefillHandoffReady);

        // Publish local Prefill output for the StartLoad handler to return to Decode.
        if (rc.cache_manager && rc.cache_manager->hasP2PConnector()) {
            PrefillResultStore::SideChannelData side_data;
#if defined(USING_CUDA)
            // All sampling calls have reserved their RNG ranges before output publication.
            // Read the position without reserving any additional random numbers.
            auto generator = getGenerator();
            if (generator.defined()) {
                std::lock_guard<std::mutex> lock(generator.mutex());
                side_data.rng_offset    = generator.get_offset();
                side_data.has_rng_state = true;
            }
#endif
            auto tokens = currentExecuteTokens(0);
            if (!tokens.empty()) {
                side_data.has_first_token = true;
                side_data.first_token_id  = tokens.back();
                side_data.first_token_time_us = complete_token_ids_->firstTokenTimeUs();
            }
            side_data.generation_prefill_cuda_graph_status =
                static_cast<uint32_t>(generation_prefill_cuda_graph_status_);
            // Match the established PD aux contract: top-level reuse follows
            // Prefill for single-group caches; multi-group caches may expose
            // the longer proven Decode reuse phase.
            side_data.prefill_use_independent_block_pools = rc.cache_manager->cacheConfig().groupNums() > 1;
            // Chunk advancement changes the execution cursor, not the cache hit.
            side_data.total_reuse_len          = initialReuseLength();
            side_data.writeback_first_use_len  = writebackFirstUseLength();
            side_data.local_reuse_len          = localReuseLength();
            side_data.remote_reuse_len = remoteReuseLength();
            side_data.memory_reuse_len = hostReuseLength();
            side_data.disk_reuse_len   = diskReuseLength();
            side_data.multimodal_lengths = generate_input_->multimodalLengths();
            // Publish owned CPU snapshots. Decode applies these through its normal output path.
            const auto  save_output = [&](const char* name, const torch::Tensor& tensor, bool requested) {
                if (requested && tensor.defined()) {
                    side_data.first_token_tensors.emplace(name, tensor.to(torch::kCPU, false, true).contiguous());
                }
            };
            save_output("first_token_logits", update_info.logits, config.return_logits);
            save_output("first_token_hidden_states", update_info.hidden_states, config.return_hidden_states);
            save_output(
                "first_token_all_hidden_states", update_info.all_hidden_states, config.return_all_hidden_states);
            save_output("first_token_loss", loss_, config.calculate_loss != 0);
            save_output(
                "first_token_softmax_probs", update_info.softmax_probs, config.aux_info && config.return_softmax_probs);
            save_output("first_token_cum_log_probs", update_info.cum_log_probs, config.aux_info);
            save_output("first_token_all_probs",
                        update_info.all_probs,
                        config.return_all_probs != ReturnAllProbsMode::NONE);
            save_output("first_token_logprobs", update_info.token_logprobs, config.return_logprobs);
            save_output("first_token_top_logprob_token_ids", update_info.top_logprob_token_ids, config.return_logprobs);
            save_output("first_token_top_logprobs", update_info.top_logprobs, config.return_logprobs);
            if (config.return_prompt_logits && update_info.prompt_logits.has_value()) {
                const auto& scores      = *update_info.prompt_logits;
                side_data.prompt_logits = scores;
                auto& snapshot          = *side_data.prompt_logits;
                snapshot.topk_logprobs  = scores.topk_logprobs.to(torch::kCPU, false, true).contiguous();
                snapshot.topk_token_ids = scores.topk_token_ids.to(torch::kCPU, false, true).contiguous();
                if (scores.target_logprobs.defined())
                    snapshot.target_logprobs = scores.target_logprobs.to(torch::kCPU, false, true).contiguous();
            }
            if (!getProposeToken().empty()) {
                side_data.propose_tokens = getProposeToken();
            }
            auto sp_output_buffer = getSPOutputBuffer();
            if (sp_output_buffer) {
                auto propose_probs_cpu =
                    sp_output_buffer->all_probs.defined() ?
                        (sp_output_buffer->all_probs.is_cuda() ? sp_output_buffer->all_probs.cpu() :
                                                                 sp_output_buffer->all_probs) :
                        torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32));
                auto propose_hidden_cpu =
                    sp_output_buffer->hidden_states.defined() ?
                        (sp_output_buffer->hidden_states.is_cuda() ? sp_output_buffer->hidden_states.cpu() :
                                                                     sp_output_buffer->hidden_states) :
                        torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat16));
                // Keep D2H at publication time; the store must not retain GPU storage.
                side_data.propose_probs   = propose_probs_cpu.contiguous();
                side_data.propose_hidden  = propose_hidden_cpu.contiguous();
                const size_t probs_bytes  = side_data.propose_probs.nbytes();
                const size_t hidden_bytes = side_data.propose_hidden.nbytes();
                // Tensor payload only; excludes protobuf metadata and transport framing.
                RTP_LLM_LOG_INFO("[MTP_PD_TENSOR_BYTES] unique_key=%s propose_hidden_bytes=%zu "
                                 "propose_probs_bytes=%zu total_bytes=%zu",
                                 uniqueKey().c_str(),
                                 hidden_bytes,
                                 probs_bytes,
                                 hidden_bytes + probs_bytes);
            }
            auto pos_ids = getContextPositionIds();
            if (pos_ids.defined() && pos_ids.numel() > 0) {
                auto pos_cpu = pos_ids.to(torch::kCPU).contiguous();
                side_data.position_ids.assign(pos_cpu.data_ptr<int32_t>(),
                                              pos_cpu.data_ptr<int32_t>() + pos_cpu.numel());
            }
            // Executor timing is published after updateOutput. Keep the CPU
            // payload until that step settles so StartLoad carries complete
            // Prefill metrics without waiting under the executor's stream lock.
            pending_prefill_publication_ = [this, manager = rc.cache_manager, data = std::move(side_data)]() mutable {
                data.frontend_context_token_num                  = frontend_context_token_num_;
                data.frontend_context_token_num_with_cache       = frontend_context_token_num_with_cache_;
                data.frontend_context_execute_time_us            = frontend_context_execute_time_us_;
                data.frontend_context_execute_time_with_cache_us = frontend_context_execute_time_with_cache_us_;
                manager->publishPrefillPayload(uniqueKey(), deadlineMs(), std::move(data));
            };
            if (frontend_metrics_pending_steps_ == 0) {
                auto publish                 = std::move(pending_prefill_publication_);
                pending_prefill_publication_ = {};
                publish();
            }
        }
        // DP inversion prefill has already produced the only token it is responsible for.
        // Mark it finished here so the state machine can release resources and persist
        // local cache for later prefill-side reuse.
        fillSubGenerateStatus(StreamState::FINISHED);
        finished_ = true;
    }

    const auto untrimmed_seq_length = seqLength();
    finished_                       = finished_ || needFinish();
    // EOS/stop matching can remove an accepted suffix after its logprobs were appended.
    // Preserve the content boundary even when the removed suffix includes thinking tokens.
    logprobs_history_size_ = std::max<int64_t>(0, logprobs_history_size_ - (untrimmed_seq_length - seqLength()));
    if (finished_) {
        reportEventWithoutLock(StreamEvents::GenerateDone);
        fillSubGenerateStatus(StreamState::FINISHED);
    }
    auto& cum_log_probs_ = sampling_state_.cum_log_probs;
    auto& all_probs_     = sampling_state_.all_probs;
    if (update_info.cum_log_probs.defined()) {
        cum_log_probs_ = update_info.cum_log_probs.cpu();
    }
    if (update_info.all_probs.defined()) {
        all_probs_ = update_info.all_probs.cpu();
    }


    // TODO: move it to better position
    RTP_LLM_LOG_DEBUG("stream [%s] finished: %d, pd_sep: %d, is_streaming: %d, need_remote_generate: %d",
                      streamLogTag().c_str(),
                      finished_,
                      queryPdSep(),
                      isStreaming(),
                      update_info.update_remote_generate);

    // Prefill publishes its handoff output immediately. Decode replays that
    // first token once. A requested logits step also needs to reach the RPC
    // collector before it combines the non-streaming response.
    const auto role = resourceContext().role_type;
    const bool pd_sep_first_token = queryPdSep()
        && (role == RoleType::PREFILL
            || (role == RoleType::DECODE && !update_info.update_remote_generate && iter_count_ == 1));
    const auto& config               = *generateConfig();
    const bool  selected_logits_step = role == RoleType::DECODE && queryPdSep() && config.aux_info
                                      && config.return_logits && config.logits_index
                                      && seqLength() - inputLength() == *config.logits_index;
    bool frontend_metric_update = generate_input_->generate_config->frontend_metric_streaming && !isStreaming()
                                  && !finished_ && !pd_sep_first_token;
    if (frontend_metric_update && seqLength() > last_frontend_metric_output_pos_) {
        enqueueLatestFrontendMetricOutput(prepareFrontendMetricOutput());
        last_frontend_metric_output_pos_ = seqLength();
    }

    const bool need_update = pd_sep_first_token || selected_logits_step || isStreaming() || finished_;
    if (!need_update) {
        return;
    }

    // A request at the sequence limit can finish without committing the
    // handoff token. Publish its terminal frame so batch collection can finish.
    const bool empty_terminal_output =
        finished_ && seqLength() == inputLength() && nextStepSeqLengthLimit() <= static_cast<size_t>(inputLength());
    if (seqLength() - last_output_pos_ == 0 && !empty_terminal_output
        && !(update_info.num_new_tokens == 0 && generateConfig()->isPrefillOnly())) {
        return;
    }

    RTP_LLM_LOG_DEBUG("stream [%s] enqueue generate output", streamLogTag().c_str());
    if (canDeferTerminalOutput(update_info)) {
        auto result = snapshotTerminalOutput(update_info);
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("output.publish_terminal(id=%ld)", request_id_);
        // GenerateDone and the result become visible together when update()
        // unlocks the stream mutex. Queue draining precedes FINISHED.
        enqueueGenerateOutput(std::move(result));
        if (!hasErrorWithoutLock()) {
            last_output_pos_ = seqLength();
        }
        return;
    }

    const bool split_output = isStreaming() && update_info.speculative_token_begin >= 0;
    do {
        const size_t output_end = split_output ? last_output_pos_ + 1 : seqLength();
        enqueueGenerateOutput(prepareGenerateOutput(update_info, output_end));
        if (hasErrorWithoutLock()) {
            return;
        }
        last_output_pos_ = output_end;
    } while (last_output_pos_ < static_cast<size_t>(seqLength()));
    last_frontend_metric_output_pos_ = last_output_pos_;
}

GenerationPrefillCudaGraphStatus NormalGenerateStream::generationPrefillCudaGraphStatus() const {
    std::lock_guard<std::mutex> lock(*mutex_);
    return generation_prefill_cuda_graph_status_;
}
};  // namespace rtp_llm
