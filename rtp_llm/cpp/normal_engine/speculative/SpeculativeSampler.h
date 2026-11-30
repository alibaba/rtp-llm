#pragma once

#include "absl/status/statusor.h"
#include "c10/core/Event.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/models/ModelTypes.h"

namespace rtp_llm {

namespace speculative {

struct SpeculativeSamplerOutput {
public:
    torch::Tensor accept_tokens;
    torch::Tensor accept_len;

    torch::Tensor accept_tokens_cpu;
    torch::Tensor accept_len_cpu;

    std::shared_ptr<torch::Event> transfer_done_event;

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
};

// The exact draft q used both to draw DFlash proposals and in rejection sampling.
// Works on CPU as well as CUDA/ROCm so filtering semantics have a small oracle test.
torch::Tensor dflashDraftProbabilities(const torch::Tensor& logits, const GenerateConfig& config);

class SpeculativeSampler {
public:
    SpeculativeSampler(torch::Tensor d2t_map, size_t propose_step): d2t_map_(d2t_map), propose_step_(propose_step) {}

    virtual SpeculativeSamplerOutput forward(const SpeculativeSamplingParams& params,
                                             SamplerOutput&                   draft_sampler_output,
                                             SamplerOutput&                   target_sampler_output,
                                             size_t                           effective_propose_step = 0);

    /** Pure-greedy verification without materializing or scanning target all_probs. */
    virtual SpeculativeSamplerOutput forwardGreedyDirect(const SpeculativeSamplingParams& params,
                                                         const torch::Tensor&             draft_token_ids,
                                                         const torch::Tensor&             target_token_ids,
                                                         size_t effective_propose_step = 0);

    /**
     * F6-A zero-copy + fused post-verify greedy verification:
     * accepts row-major CUDA [B, gamma] or [B, gamma+1] `draft_token_ids` without
     * forcing `.contiguous()` and optionally produces FIXED_WIDTH `lm_output_indexes`
     * in the exact same `mtpGreedyAcceptKernel` launch.
     */
    SpeculativeSamplerOutput forwardGreedyDirectFused(const SpeculativeSamplingParams& params,
                                                      const torch::Tensor&             draft_token_ids,
                                                      const torch::Tensor&             target_token_ids,
                                                      size_t                           effective_propose_step,
                                                      bool                             prepare_fixed_width_lm_idx,
                                                      torch::Tensor*                   out_lm_output_indexes);

    SamplerOutput sampleDSparkDraft(const torch::Tensor& base_logits,
                                    const torch::Tensor& anchors,
                                    const torch::Tensor& temperature,
                                    const torch::Tensor& markov_w1,
                                    const torch::Tensor& markov_w2,
                                    size_t               draft_vocab_size) const;

    SamplerOutput sampleDFlashDraft(const torch::Tensor&                base_logits,
                                    const std::list<GenerateStreamPtr>& streams,
                                    size_t                              draft_vocab_size) const;

private:
    void batchSample(SpeculativeSamplerOutput&        sample_output,
                     const SpeculativeSamplingParams& params,
                     SamplerOutput&                   draft_sampler_output,
                     SamplerOutput&                   target_sampler_output,
                     size_t                           effective_propose_step = 0) const;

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
