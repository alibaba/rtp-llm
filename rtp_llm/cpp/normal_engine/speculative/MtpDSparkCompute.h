#pragma once
#include <functional>
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/TensorHolder.h"
namespace rtp_llm {
namespace mtp {
/** Immutable state shared by proposal construction, sampling and target verification in one DSpARK round.
 * anchors [batch]: each request's newest committed token.
 * committed_ends [batch]: prefix length before the anchor (committed sequence length - 1).
 * position_bases [batch, factor], when present: the anchor's default/MRoPE position tuple.
 * Proposal and verification expand these same per-request bases to their own token widths,
 * preserving request boundaries and positions across both phases.
 * engram_windows [batch, 4], when present: target history at the anchor, newest token first. */
struct DSparkRoundState {
    torch::Tensor anchors;
    torch::Tensor committed_ends;
    torch::Tensor position_bases;
    torch::Tensor engram_windows;
    // Optional round-owned tokens from the fused CUDA round-head kernel.
    torch::Tensor proposal_tokens;
};

struct DSparkProposeInputBuffers {
    torch::Tensor combo_tokens;
    torch::Tensor input_lengths;
    torch::Tensor lm_output_indexes;
    int64_t       query_width = 0;
};

void prepareDSparkProposeInput(GptModelInputs&            draft_input,
                               const DSparkRoundState&    round_state,
                               size_t                     propose_step,
                               int32_t                    mask_token_id,
                               bool                       sample_from_anchor,
                               DSparkProposeInputBuffers& buffers,
                               TensorHolder&              host_holder);

torch::Tensor expandDSparkPositionIds(const torch::Tensor& position_bases, int64_t width);

/** A tracked writer retains its finished cycle until consumed. Drain both local writers
 * on an early exit after forward; only the normal completion path performs a collective. */
struct DSparkCacheStoreDrainGuard {
    bool       armed;
    ModelBase* target;
    ModelBase* draft;

    ~DSparkCacheStoreDrainGuard();
    void disarm() {
        armed = false;
    }
};

/** Executors select DSpARK PD prefill batches and call this on every TP rank.
 * Wait for both local writers even if one fails, then reduce status across TP.
 * An empty result means all TP ranks succeeded; executors report request errors.
 * An optional reducer replaces the collective after both waits; otherwise use the built-in TP reduction.
 * Executors own sync_stream and status, used only by the built-in reduction when TP > 1. */
std::string finishDSparkCachePublication(ModelBase*                       target,
                                         ModelBase*                       draft,
                                         const ParallelismConfig&         parallelism_config,
                                         const torch::Stream&             sync_stream,
                                         torch::Tensor&                   status,
                                         const std::function<bool(bool)>& reduce_status = {});

}  // namespace mtp
}  // namespace rtp_llm
