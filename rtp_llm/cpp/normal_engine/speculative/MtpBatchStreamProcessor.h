#pragma once
#include "rtp_llm/cpp/normal_engine/speculative/MtpTargetLogprobs.h"

#include "rtp_llm/cpp/normal_engine/speculative/MtpTargetVerifyLayout.h"

#include <memory>
#include <optional>

#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#include <vector>

#if USING_CUDA
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#endif

namespace rtp_llm {

int64_t maxMtpActiveContentTopLogprobs(const StreamGroups& stream_groups);

class MtpBatchStreamProcessor: public NormalBatchStreamProcessor {
public:
    static torch::Tensor
    advanceEngramTokenWindows(const torch::Tensor& anchor, const torch::Tensor& tokens, const torch::Tensor& lengths);
    MtpBatchStreamProcessor(const ModelConfig&                 model_config,
                            const PDSepConfig&                 pd_sep_config,
                            const ProfilingDebugLoggingConfig& profiling_debug_logging_config,
                            const CacheConfig&                 cache_config,
                            const SpeculativeExecutionConfig&  sp_config,
                            bool                               warm_up,
                            kmonitor::MetricsReporterPtr       capture_metrics_reporter = nullptr):
        NormalBatchStreamProcessor(model_config,
                                   pd_sep_config,
                                   profiling_debug_logging_config,
                                   cache_config,
                                   warm_up,
                                   /*async_worker_count=*/0,
                                   capture_metrics_reporter),
        propose_step_(sp_config.gen_num_per_cycle),
        vocab_size_(model_config.vocab_size),
        is_dspark_(sp_config.type == SP_TYPE_DSPARK),
        is_block_draft_(isBlockDraftType(sp_config.type)),
        dspark_mask_token_id_(static_cast<int32_t>(sp_config.sp_dspark_mask_token_id)),
        dspark_sample_from_anchor_(sp_config.sp_dspark_sample_from_anchor) {}

    mtp::DraftInputLayout draftInputLayout() const;

    absl::Status dispatchPrefill(const StreamGroups& stream_groups,
                                 const MergedOutput& prefill_output,
                                 const MergedOutput& propose_output) const;

    // CP slices the draft forward output per rank, so the per-request MTP last
    // hidden rows must be handed in explicitly instead of read off
    // propose_output.model_output.all_hidden_states.
    absl::Status dispatchPrefill(const StreamGroups&  stream_groups,
                                 const MergedOutput&  prefill_output,
                                 const MergedOutput&  propose_output,
                                 const torch::Tensor& draft_last_hidden_states) const;

    absl::Status dispatchDecode(const StreamGroups&                          stream_groups,
                                const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                const MergedOutput&                          draft_prefill_output,
                                bool                                         fixed_width_hidden_rows = false,
                                const torch::Tensor& pregathered_last_hidden = torch::Tensor()) const;

    absl::Status dispatchPrefill(const StreamGroups&      stream_groups,
                                 const MergedOutput&      prefill_output,
                                 const MergedOutput&      propose_output,
                                 const torch::Tensor&     draft_last_hidden_states,
                                 const MtpTargetLogprobs& target_logprobs) const;

    absl::Status dispatchDecode(const StreamGroups&                          stream_groups,
                                const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                const MergedOutput&                          draft_prefill_output,
                                MtpTargetLogprobs                            target_logprobs,
                                bool                                         fixed_width_hidden_rows = false,
                                const torch::Tensor& pregathered_last_hidden = torch::Tensor()) const;

    // Wait for accepted lengths/tokens and reduce only accepted target rows.
    // An already-finalized payload is left unchanged.
    void finalizeDecodeTargetLogprobs(const StreamGroups&                          stream_groups,
                                      const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                      MtpTargetLogprobs&                           target_logprobs) const;

    absl::StatusOr<GptModelInputs> gatherDecodeModelInput(const StreamGroups& stream_groups,
                                                          TensorHolder&       host_holder) const;
    absl::Status                   gatherLinearReplayInputs(const StreamGroups&                             stream_groups,
                                                            const CacheConfig&                              cache_config,
                                                            GptModelInputs&                                 model_input,
                                                            TensorHolder&                                   host_holder,
                                                            std::vector<GenerateStream::LinearReplayRound>& rounds) const;

    // Produce the next round's immutable page table by applying the exact
    // state-block permutation used by GenerateStream::specUpdate. Other
    // cache groups are copied unchanged.  Keeping this operation tensor-native lets
    // proposal/verify overlap host bookkeeping without a per-round D2H join.
    static void advanceLinearCacheBlockTableInPlace(torch::Tensor&                   next_table,
                                                    const torch::Tensor&             previous_seq_lengths,
                                                    const torch::Tensor&             accept_lengths,
                                                    const std::vector<bool>&         state_block_groups,
                                                    int64_t                          seq_size_per_block);

    static torch::Tensor advanceLinearCacheBlockTable(const torch::Tensor&               current_table,
                                                      const torch::Tensor&               previous_seq_lengths,
                                                      const torch::Tensor&               accept_lengths,
                                                      const std::vector<bool>&           state_block_groups,
                                                      int64_t                            seq_size_per_block);
    static torch::Tensor advanceLinearCacheBlockTable(const torch::Tensor&               current_table,
                                                      const torch::Tensor&               previous_seq_lengths,
                                                      const torch::Tensor&               accept_lengths,
                                                      const std::vector<bool>&           state_block_groups,
                                                      const std::vector<int64_t>&        group_spans);

    // Build full logical-row history on the current stream when penalties need it.
    // The executor applies precomputed masks before passing these inputs to Sampler.
    absl::StatusOr<SamplerInputs> gatherSpecSamplerInput(const StreamGroups&    stream_groups,
                                                         const GptModelOutputs& model_output,
                                                         const torch::Tensor&   draft_token_ids,
                                                         bool has_draft_to_target_mapping = false) const;

    void prepareDecodeDraftModelInput(const StreamGroups& stream_groups,
                                      GptModelInputs&     model_input,
                                      TensorHolder&       host_holder);

    void prepareOneStepSpecDecodeModelInput(const StreamGroups& stream_groups,
                                            GptModelInputs&     model_input,
                                            TensorHolder&       host_holder);

    // Device-state target-verify gather. Fresh rows may use idle host state;
    // steady rows retain their published device tokens, lengths and positions.
    bool gatherMtpDecodeModelInputFromDeviceState(const StreamGroups& stream_groups,
                                                  GptModelInputs&     model_input,
                                                  TensorHolder&       host_holder) const;

    void expandTargetVerifyPositionIds(const StreamGroups&  stream_groups,
                                       GptModelInputs&      model_input,
                                       const torch::Tensor& authoritative_prefix_lengths = torch::Tensor(),
                                       size_t               query_len                    = 0) const;

    void updateDecodeDraftModelInput(GptModelInputs&        model_input,
                                     const GptModelOutputs& model_output,
                                     const torch::Tensor&   draft_token_ids,
                                     TensorHolder&          host_holder);

    void updatePrefillPostDraftModelInput(const StreamGroups&    stream_groups,
                                          GptModelInputs&        model_input,
                                          const GptModelOutputs& model_output,
                                          const SamplerOutput&   sampler_output,
                                          TensorHolder&          host_holder);

    /** COMMIT populates draft KV from normalized target features while retaining the target's prefill geometry. */
    void validatePrefillDSparkCommitInput(const GptModelInputs& model_input) const;

    // Immutable state shared by the proposal and target-verification phases of
    // one DSpARK round. Position bases contain one MRoPE/default tuple per
    // request; each phase expands them to its own token width, so batching
    // cannot shift one request onto another request's positions.
    DSparkRoundState buildDSparkRoundState(const StreamGroups&   stream_groups,
                                           const GptModelInputs& model_input,
                                           TensorHolder&         host_holder) const;

    void prepareDSparkProposeModelInput(const DSparkRoundState& round_state,
                                        GptModelInputs&         model_input,
                                        TensorHolder&           host_holder);

    void prepareDSparkTargetVerifyModelInput(const DSparkRoundState& round_state,
                                             GptModelInputs&         model_input,
                                             const torch::Tensor&    proposals,
                                             TensorHolder&           host_holder);

    // Async target preparation runs before proposal sampling completes. Build
    // its verify-width positions locally from the TP-synchronized proposal
    // metadata; no second pre-proposal broadcast is needed.
    void expandDSparkTargetVerifyPositionIdsFromProposal(GptModelInputs& model_input) const;

    // Async target preparation for non-DSpARK speculative decode expands
    // single-token [B, factor] anchor positions into [B, propose_step + 1, factor]
    // verify-width positions locally so CudaGraphRunner validation matches.
    void expandDecodeTargetVerifyPositionIds(GptModelInputs& model_input, size_t batch_size) const;

    void updateDecodePostDSparkCommitInput(GptModelInputs&      model_input,
                                           const torch::Tensor& target_features,
                                           size_t               batch_size);

    void updateDecodePostDraftModelInput(GptModelInputs&                              model_input,
                                         const GptModelOutputs&                       model_output,
                                         const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                         const size_t                                 batch_size,
                                         torch::Tensor&                               hidden_states_d_t,
                                         TensorHolder&                                host_holder,
                                         const torch::Tensor&                         precomputed_lm_output_indexes = {});

    void updateOneStepDraftSamplerOutput(const StreamGroups& stream_groups,
                                         SamplerOutput&      draft_sampler_output,
                                         torch::Tensor&      draft_token_probs_d_t,
                                         TensorHolder&       host_holder);

    void updateMultiStepDraftSamplerOutput(const StreamGroups&         stream_groups,
                                           SamplerOutput&              draft_sampler_output,
                                           torch::Tensor&              draft_token_ids_d_t,
                                           torch::Tensor&              spec_token_ids_d_t,
                                           torch::Tensor&              draft_token_probs_d_t,
                                           std::vector<torch::Tensor>& draft_token_probs_list,
                                           bool                        zero_copy_greedy_slice = false);

protected:
    void overlayMtpCacheSnapshots(const StreamGroups& stream_groups,
                                  GptModelInputs&     model_input,
                                  TensorHolder&       host_holder) const;

    torch::Tensor collectDSparkPositionBases(const StreamGroups& stream_groups, TensorHolder& host_holder) const;

    void updateProposeTokens(const StreamGroups&                stream_groups,
                             const MergedOutput&                draft_prefill_output,
                             std::vector<StreamSpecUpdateInfo>& spec_update_infos) const;

    void preparePrefillSpecUpdateInfo(const StreamGroups&                stream_groups,
                                      const MergedOutput&                prefill_output,
                                      const MergedOutput&                propose_output,
                                      const torch::Tensor&               draft_last_hidden_states,
                                      const MtpTargetLogprobs&           target_logprobs,
                                      const torch::Tensor&               new_tokens_all,
                                      std::vector<StreamSpecUpdateInfo>& spec_update_infos) const;

    void prepareDecodeSpecUpdateInfo(const StreamGroups&                          stream_groups,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     const MergedOutput&                          draft_prefill_output,
                                     MtpTargetLogprobs&                           target_logprobs,
                                     std::vector<StreamSpecUpdateInfo>&           spec_update_infos,
                                     bool                                         fixed_width_hidden_rows = false,
                                     const torch::Tensor& pregathered_last_hidden = torch::Tensor()) const;

    void gatherHiddenStates(const StreamGroups& stream_groups, GptModelInputs& model_input) const;

protected:
    int64_t dsparkQueryWidth() const {
        return propose_step_ + static_cast<int64_t>(!dspark_sample_from_anchor_);
    }

    int     propose_step_;
    size_t  vocab_size_                = 0;
    bool    is_dspark_                 = false;
    bool    is_block_draft_            = false;
    int32_t dspark_mask_token_id_      = -1;
    bool    dspark_sample_from_anchor_ = true;

    // gatherSpecSamplerInput runs serially on the executor thread. Keep its
    // history uploads on one stream so allocator reuse stays stream-ordered.

    // Decode-round constants are grow-only device buffers.  Keeping them on
    // device is required by RTP_LLM_STREAM_ASYNC: no accept-length D2H is
    // introduced on the scheduling thread.
    mtp::DSparkProposeInputBuffers dspark_propose_input_buffers_;
#if USING_CUDA
    mutable mtp_device_kernels::MtpPinnedScratchPool pinned_scratch_;
#endif
};
}  // namespace rtp_llm
