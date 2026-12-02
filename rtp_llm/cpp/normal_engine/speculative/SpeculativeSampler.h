#pragma once

#include "absl/status/statusor.h"
#include "c10/core/Event.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateConfig.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/models/ModelTypes.h"

namespace rtp_llm {

namespace speculative {
struct DSparkSamplingGraphs;
struct RejectionSamplingGraphs;

// Shared DSpARK target/draft setting: default 1024; accepts 0, 512, 1024 or 4096.
// Zero disables fixed-width truncation; other values are rejected at this boundary.
int dsparkForceTopK();
// Compare effective sampling controls, not temperature, which is always per row.
bool dsparkHasMixedSamplingParams(const std::list<GenerateStreamPtr>& streams);

struct SpeculativeSamplerOutput {
public:
    torch::Tensor accept_tokens;
    torch::Tensor accept_len;

    torch::Tensor accept_tokens_cpu;
    torch::Tensor accept_len_cpu;
    // Same result payload and completion event as accept tokens/lengths.
    torch::Tensor verified_draft_lengths_cpu;
    // Host-known full width for legacy paths without a per-row payload; -1 is unknown.
    int32_t verified_draft_length = -1;
    // [stream, verify_row, vocab] target probabilities for client output.
    // Draft probabilities remain private to rejection sampling.
    torch::Tensor target_probs_cpu;

    std::shared_ptr<torch::Event> transfer_done_event;
    // Retain graph-owned pinned results until asynchronous bookkeeping ends.
    std::shared_ptr<void> graph_buffers;

    // Per-stream verify errors from SpecLogitsVerifyRunner (main #1006 contract).
    std::vector<std::optional<ErrorInfo>> processor_errors;

    SpeculativeSamplerOutput(): transfer_done_event(std::make_shared<torch::Event>(cuda_graph::makeGraphEvent())) {}
};

struct FastTopKSamplerOutput {
    torch::Tensor all_probs;
    torch::Tensor token_ids;
    bool          token_ids_are_point_mass = false;
};

class FastTopKSampler {
public:
    // Default: no draft-to-target vocab mapping (execMappingDraft2Target
    // no-ops on an undefined map). Keeps main's ctor contract for tests.
    FastTopKSampler() = default;
    explicit FastTopKSampler(torch::Tensor d2t_map, bool materialize_all_probs = true):
        d2t_map_(std::move(d2t_map)), materialize_all_probs_(materialize_all_probs) {}
    virtual ~FastTopKSampler() {}

    virtual FastTopKSamplerOutput forward(const torch::Tensor& logits, int top_k = 1);

private:
    torch::Tensor d2t_map_;
    bool          materialize_all_probs_{true};
};

struct SpeculativeSamplingParams {
    /** CPU bool [B]: stochastic() is do_sample && !top1(), so greedy requests bypass residual sampling. */
    torch::Tensor              do_sample;
    torch::Tensor              force_accept;  // CPU bool [B].
    std::vector<at::Generator> generators;
    std::vector<std::optional<int64_t>> seeds;
    std::vector<int64_t> base_positions;
    std::vector<ReturnAllProbsMode> response_modes;
};

// The exact draft q used both to draw DFlash proposals and in rejection sampling.
// Works on CPU as well as CUDA/ROCm so filtering semantics have a small oracle test.
torch::Tensor dflashDraftProbabilities(const torch::Tensor& logits, const GenerateConfig& config);

class SpeculativeSampler {
public:
    SpeculativeSampler(torch::Tensor d2t_map, size_t propose_step): d2t_map_(d2t_map), propose_step_(propose_step) {}

    virtual SpeculativeSamplerOutput forward(const std::list<GenerateStreamPtr>& streams,
                                             SamplerOutput&                      draft_sampler_output,
                                             SamplerOutput&                      target_sampler_output);

    virtual SpeculativeSamplerOutput forward(const SpeculativeSamplingParams& params,
                                             SamplerOutput& draft_sampler_output,
                                             SamplerOutput& target_sampler_output);
    SamplerOutput sampleDSparkDraft(const torch::Tensor& logits, const torch::Tensor& anchors,
                                    const torch::Tensor& temperature, const torch::Tensor& w1,
                                    const torch::Tensor& w2, size_t vocab, bool greedy) const {
        return sampleDSparkDraft(logits, anchors, temperature, torch::Tensor(), torch::Tensor(), w1, w2, vocab, greedy);
    }

    // Per-position calibration statistics, FP32 [gamma, 6]: valid attempted
    // count, accepted count, prediction sum, absolute-error sum, squared-error
    // sum, invalid-prediction count. Rejection censors later positions; the
    // bonus/cap boundary is not a draft verification. Optional eligible_rows
    // excludes forced/error rows. This performs no device-to-host transfer.
    static torch::Tensor buildConfidenceStats(const torch::Tensor& confidence_rates,
                                              const torch::Tensor& accept_len,
                                              const torch::Tensor& valid_lengths = torch::Tensor(),
                                              const torch::Tensor& eligible_rows = torch::Tensor());

    // Select exactly total_draft_budget prefix positions from FP32 [B, gamma]
    // rates. Invalid rates become zero; equal scores use stable request identity
    // then position. stable_order_indices is an int64 [B] permutation of original
    // rows in ascending unique identity order, validated by the CPU caller before
    // any proposal draw. Budget and identities must not depend on this round's
    // proposals. Returns contiguous int32 [B] in original row order, on the same
    // CPU/CUDA device; no device values are read back to the host.
    static torch::Tensor buildValidDraftLengths(const torch::Tensor& confidence_rates,
                                                const torch::Tensor& stable_order_indices,
                                                int64_t              total_draft_budget);

    // batch_all_greedy: every stream in the batch is non-stochastic, i.e. the
    // caller pinned all draft temperatures to kMinDraftTemperature and greedy
    // rejection accepts on exact token match only. Return first-argmax tokens
    // as a point mass (token_ids_are_point_mass=true, all_probs undefined).
    // This may change proposals at ties and RNG consumption. Any stochastic
    // row keeps the dense-q sampling path.
    // With copy_token_ids=false, graph output is borrowed until the next sample;
    // the caller must take an owned copy before publishing it to other work.
    // confidence_hidden_logits / confidence_head_w / confidence_temperature are optional.
    // When both tensors are defined the sampler also evaluates the DSpARK
    // confidence head for the Markov conditioning tokens and returns per-position
    // acceptance rates in ``SamplerOutput::confidence_rates``; tokens are
    // unaffected. confidence_hidden_logits is the pre-norm hidden projection
    // h*w_hidden, contiguous CUDA FP32 [B*gamma, 1] in request-major order.
    // confidence_head_w retains [1, hidden+markov_rank]; only its last
    // markov_rank columns are consumed here. Both tensors must be present or
    // both absent. Confidence temperature is independent of sampling temperature.
    /** Pure-greedy verification without materializing or scanning target all_probs. */
    virtual SpeculativeSamplerOutput forwardGreedyDirect(const SpeculativeSamplingParams& params,
                                                         const torch::Tensor&             draft_token_ids,
                                                         const torch::Tensor&             target_token_ids);

    SpeculativeSamplerOutput forwardGreedyDirectFused(const SpeculativeSamplingParams& params,
                                                      const torch::Tensor& draft_token_ids,
                                                      const torch::Tensor& target_token_ids,
                                                      bool prepare_fixed_width_lm_idx,
                                                      torch::Tensor* out_lm_output_indexes);

    SamplerOutput sampleDSparkDraft(const torch::Tensor& base_logits,
                                    const torch::Tensor& anchors,
                                    const torch::Tensor& temperature,
                                    const torch::Tensor& top_k,
                                    const torch::Tensor& top_p,
                                    const torch::Tensor& markov_w1,
                                    const torch::Tensor& markov_w2,
                                    size_t               draft_vocab_size,
                                    bool                 batch_all_greedy,
                                    int                  force_topk               = 0,
                                    int                  joint_max_top_k          = 0,
                                    bool                 copy_token_ids           = true,
                                    const torch::Tensor& confidence_hidden_logits = torch::Tensor(),
                                    const torch::Tensor& confidence_head_w        = torch::Tensor(),
                                    double               confidence_temperature   = 1.0) const;

    void prepareDSparkDraftGraphs(const torch::Tensor&    logits_buffer,
                                  const torch::Tensor&    markov_w1,
                                  const torch::Tensor&    markov_w2,
                                  size_t                  draft_vocab_size,
                                  const std::vector<int>& batch_sizes);
    void prepareRejectionGraphs(const torch::Device& device, int vocab_size, const std::vector<int>& batch_sizes);

    SamplerOutput sampleDFlashDraft(const torch::Tensor&                base_logits,
                                    const std::list<GenerateStreamPtr>& streams,
                                    size_t                              draft_vocab_size) const;

    // Return one target distribution per verify row, selected by request mode.
    // Rejection sampling continues to use SamplerOutput::all_probs unchanged.
    static torch::Tensor targetResponseProbabilities(const std::vector<ReturnAllProbsMode>& modes,
                                                     const SamplerOutput&                   target_sampler_output);

private:
    SamplerOutput                            sampleDSparkDraftEager(const torch::Tensor& base_logits,
                                                                    const torch::Tensor& anchors,
                                                                    const torch::Tensor& temperature,
                                                                    const torch::Tensor& top_k,
                                                                    const torch::Tensor& top_p,
                                                                    const torch::Tensor& markov_w1,
                                                                    const torch::Tensor& markov_w2,
                                                                    size_t               draft_vocab_size,
                                                                    bool                 batch_all_greedy,
                                                                    int                  force_topk,
                                                                    int                  joint_max_top_k) const;
    std::shared_ptr<DSparkSamplingGraphs>    dspark_graphs_;
    std::shared_ptr<RejectionSamplingGraphs> rejection_graphs_;
    bool                                     replayRejectionGraph(SpeculativeSamplerOutput& output,
                                                                  const torch::Tensor&      masks,
                                                                  const torch::Tensor&      draft_ids,
                                                                  const torch::Tensor&      target_ids,
                                                                  const torch::Tensor&      uniform,
                                                                  const torch::Tensor&      target_probs,
                                                                  bool                      point_mass,
                                                                  const torch::Tensor&      valid_draft_lengths = torch::Tensor()) const;
    void                                     batchSample(SpeculativeSamplerOutput&           sample_output,
                                                         const SpeculativeSamplingParams& params,
                                                         SamplerOutput&                      draft_sampler_output,
                                                         SamplerOutput&                      target_sampler_output) const;

    void streamSample(SpeculativeSamplerOutput&           sample_output,
                      const std::list<GenerateStreamPtr>& streams,
                      SamplerOutput&                      draft_sampler_output,
                      SamplerOutput&                      target_sampler_output) const;

protected:
    torch::Tensor        d2t_map_;
    size_t               propose_step_;
    mutable TensorHolder buffer_holder_;

    // Reusable buffers to avoid per-forward GPU allocations and uniform H2D
    // transfers in batchSample(). Grow-only along batch dim.
    mutable torch::Tensor draft_probs_padding_buffer_;
    mutable torch::Tensor cached_do_sample_false_;
    mutable torch::Tensor cached_do_sample_true_;
    mutable torch::Tensor cached_dummy_uniforms_;
};

}  // namespace speculative
}  // namespace rtp_llm
