#pragma once

#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPTypes.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"

namespace rtp_llm {

struct GrammarPrefetchContext;
struct PPSamplingState;

/** Retain sampling products for draft input preparation and final result assembly. */
struct PPSamplingOutput {
    SamplerOutput                         sampler_output;
    speculative::SpeculativeSamplerOutput verify_output;
    std::vector<ErrorInfo>                request_errors;
    int64_t                               sample_input_us = 0;
};

struct PPDraftOutput {
    /** The complete next proposal, including DSpARK Q; result assembly decides which fields to send. */
    SamplerOutput proposals;
    /** Per-request final draft hidden for the MTP/EAGLE P-side handoff; otherwise undefined. */
    torch::Tensor hidden_states;
};

struct PPPendingResult {
    PPExecutionResult                     result;
    torch::Tensor                         success;
    std::vector<std::optional<ErrorInfo>> processor_errors;
};

class PPBatchStreamProcessor: public NormalBatchStreamProcessor {
public:
    PPBatchStreamProcessor(const ModelConfig&                 model_config,
                           const PDSepConfig&                 pd_sep_config,
                           const ProfilingDebugLoggingConfig& profiling_debug_logging_config,
                           const CacheConfig&                 cache_config,
                           const SpeculativeExecutionConfig&  sp_config,
                           bool                               warm_up);

    absl::StatusOr<PPExecutionPlan> gatherExecutionPlan(const StreamGroups&                     stream_groups,
                                                        const std::vector<RequestId>&           finished_request_ids,
                                                        bool                                    shutdown,
                                                        std::unordered_map<RequestId, int32_t>& token_history_lengths,
                                                        TensorHolder&                           host_holder) const;

    GrammarPrefetchContext
    prepareLogitsProcessorsAsync(const PPSamplingPlan&                                 sampling_plan,
                                 const std::unordered_map<RequestId, PPSamplingState>& sampling_states) const;

    void prepareSampling(const PPExecutionPlan&                              plan,
                         std::unordered_map<RequestId, torch::Tensor>&       dspark_q,
                         const torch::Tensor&                                d2t_map,
                         std::unordered_map<RequestId, PPSamplingState>&     sampling_states,
                         std::vector<ErrorInfo>&                              request_errors,
                         SamplerOutput&                                      draft_sampler_output,
                         speculative::SpeculativeSamplingParams&             verify_params,
                         GrammarPrefetchContext*                             grammar_prefetch = nullptr);

    SamplerInputs gatherSamplerInputs(const PPSamplingPlan&                                 sampling_plan,
                                      const PPOutputConfig&                                 output_config,
                                      const torch::Tensor&                                  logits,
                                      const std::unordered_map<RequestId, PPSamplingState>& sampling_states,
                                      bool                                                  score_batch   = false,
                                      size_t                                                propose_step  = 0,
                                      const torch::Tensor&                                  verify_tokens = {}) const;

    /** Enqueue result GPU work and D2H copies; the caller records their completion event after this returns. */
    PPPendingResult submitExecutionResult(const PPExecutionPlan&  plan,
                                          const GptModelOutputs&  model_output,
                                          const PPSamplingOutput& sampling_output,
                                          const PPDraftOutput&    draft_output) const;

    /** Finalize CPU outputs and request errors after the caller waits for the submitted GPU work and copies. */
    void finishExecutionResult(const PPExecutionPlan& plan, PPPendingResult& pending) const;

    void setDraftInputPolicy(mtp::DraftInputPolicy policy) {
        validateDraftInputPolicy(policy);
        draft_input_policy_ = std::move(policy);
    }

    void setDraftPrefillInputHook(mtp::DraftPrefillInputHook hook) {
        draft_prefill_input_hook_ = std::move(hook);
    }

    void prepareDraftPrefillAfterTargetPrefill(
        GptModelInputs&                                    draft_prefill_input,
        const torch::Tensor&                               target_hidden_states,
        const torch::Tensor&                               sampled_token_ids,
        const torch::Tensor&                               next_position_ids,
        TensorHolder&                                      host_holder,
        const torch::Tensor&                               middle_chunk_boundary_tokens = {},
        bool                                               has_middle_chunk             = false,
        const std::optional<mtp::ShiftedMultimodalInputs>& shifted_multimodal_inputs    = std::nullopt) const;

    void prepareDraftPrefillAfterVerify(GptModelInputs&                              draft_prefill_input,
                                        const torch::Tensor&                         target_hidden_states,
                                        const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                        mtp::DraftInputLayout                        layout,
                                        torch::Tensor&                               hidden_states_d_t,
                                        TensorHolder&                                host_holder) const;

    /** Prepare one decode token per request from already-selected draft last hidden states [batch, hidden]. */
    void prepareDraftDecodeAfterPrefill(GptModelInputs&      draft_input,
                                        const torch::Tensor& draft_last_hidden_states,
                                        const torch::Tensor& draft_token_ids) const;

    static torch::Tensor gatherMtpProposalLogits(const torch::Tensor& logits, int64_t proposal_rows);

    static torch::Tensor gatherMtpLastHiddenStates(const GptModelInputs& input,
                                                  const torch::Tensor& hidden_states,
                                                  int64_t              proposal_rows,
                                                  bool                 cp_enabled);

    void
    prepareDSparkCommitInput(GptModelInputs& commit_input, const torch::Tensor& target_features, bool cp_enabled) const;

    mtp::DSparkRoundState prepareDSparkProposeRound(GptModelInputs&       draft_input,
                                                    const PPExecutionPlan& plan,
                                                    const PPSamplingOutput& sampling_output,
                                                    TensorHolder&         host_holder);

    mtp::DSparkRoundState buildDSparkRoundState(const GptModelInputs&   target_input,
                                                const torch::Tensor&    next_position_ids,
                                                const PPSamplingOutput& sampling_output,
                                                int64_t                 proposal_rows,
                                                TensorHolder&           host_holder) const;

    void prepareDSparkProposeModelInput(const mtp::DSparkRoundState& round_state,
                                        GptModelInputs&              draft_input,
                                        TensorHolder&                host_holder);

    torch::Tensor prepareDSparkDraftTemperature(const PPSamplingPlan& sampling_plan,
                                                torch::Device         device,
                                                TensorHolder&         host_holder) const;

    /** Validate received results before metrics or stream updates consume them. */
    void validateExecutionResult(const PPExecutionSnapshot& snapshot, const PPExecutionResult& result) const;

    void dispatchExecutionResult(const PPExecutionSnapshot& snapshot, const PPExecutionResult& result) const;
    static PPExecutionSnapshot captureExecution(const StreamGroups& stream_groups);

private:
    static void collectRequestErrors(const PPSamplingPlan&                        sampling_plan,
                                     const std::vector<std::optional<ErrorInfo>>& processor_errors,
                                     const torch::Tensor&                         success_cpu,
                                     std::vector<ErrorInfo>&                      request_errors);

    void fillTargetVerifyModelInput(const std::list<GenerateStreamPtr>& streams, GptModelInputs& model_input) const;

    std::optional<ErrorInfo> initLogitsProcessors(std::vector<BaseLogitsProcessorPtr>&     processors,
                                                  const PPSamplingPlan&                    sampling_plan,
                                                  const std::vector<std::vector<int32_t>>& token_history,
                                                  int64_t                                  stream_idx,
                                                  int64_t                                  sequence_offset,
                                                  GrammarPrefetchContext*                  grammar_prefetch) const;

    SamplerInputs allocateSamplerInputs(const PPOutputConfig& output_config,
                                        size_t                total_batch_size,
                                        size_t                step) const;

    void fillSamplerInputs(SamplerInputs&                                        sampler_inputs,
                           const PPSamplingPlan&                                 sampling_plan,
                           const std::unordered_map<RequestId, PPSamplingState>& sampling_states,
                           bool                                                  score_batch,
                           size_t                                                propose_step,
                           const torch::Tensor&                                  verify_tokens) const;

    void fillOptionalOutputs(const PPExecutionPlan& plan,
                             const GptModelOutputs& model_output,
                             const SamplerOutput&   sampler_output,
                             PPExecutionResult&     result) const;

    void dispatchPrefillOnlySingleStream(const PPStreamExecution& execution,
                                         const PPExecutionResult& result,
                                         int64_t                  stream_idx) const;

    void dispatchSpeculativeSingleStream(const PPStreamExecution& execution,
                                         const PPExecutionResult& result,
                                         int64_t                  stream_idx) const;

    void dispatchNormalSingleStream(const GenerateStreamPtr& stream,
                                    const PPExecutionResult& result,
                                    int64_t                  stream_idx,
                                    int64_t                  batch_idx,
                                    int64_t                  stream_batch_size) const;

private:
    void validateDraftInputPolicy(const mtp::DraftInputPolicy& policy) const {
        RTP_LLM_CHECK_WITH_INFO(
            !model_input_gatherer_config_.is_multimodal
                || policy.multimodal_shift_mode != mtp::MultimodalShiftMode::SKIP_MIDDLE_CHUNK_SHIFT,
            "MultimodalShiftMode::skip_middle_chunk_shift cannot be combined with is_multimodal");
    }

    const bool                     sp_enabled_;
    const bool                     is_block_draft_;
    const int64_t                  propose_step_;
    const int32_t                  dspark_mask_token_id_;
    const bool                     dspark_sample_from_anchor_;
    mtp::DSparkProposeInputBuffers dspark_propose_input_buffers_;
    torch::Tensor                  dspark_verify_q_buffer_;
    const std::vector<int64_t>     output_vocab_ids_;
    const int64_t                  processor_eos_token_id_;
    mtp::DraftInputPolicy          draft_input_policy_;
    mtp::DraftPrefillInputHook     draft_prefill_input_hook_;
};

}  // namespace rtp_llm
