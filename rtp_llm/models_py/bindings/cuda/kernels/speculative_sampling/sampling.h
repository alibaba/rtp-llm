#pragma once

#include <cstdint>

#ifdef USING_ROCM
#include "rtp_llm/models_py/bindings/rocm/cuda_shims.h"
#endif

#if USING_CUDA
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif

namespace rtp_llm {

template<typename DType, typename IdType>
cudaError_t invokeRejectionSampling(DType*       draft_probs,
                                    IdType*      draft_token_ids,
                                    DType*       uniform_samples,
                                    DType*       target_probs,
                                    IdType*      target_token_ids,
                                    int          target_token_stride,
                                    IdType*      output_token_ids,
                                    IdType*      output_accepted_token_num,
                                    bool*        do_sample,
                                    int          batch_size,
                                    int          num_speculative_tokens,
                                    int          target_vocab_size,
                                    cudaStream_t stream,
                                    bool         draft_probs_point_mass  = false,
                                    bool         target_probs_point_mass = false,
                                    // Optional post-rejection finalization folded into the kernel:
                                    // force_mask (nullable, [batch_size] device bool) overrides
                                    // forced rows with all draft tokens + the target bonus token
                                    // and a full accept count; finalize_outputs additionally resets
                                    // every -1 padding slot to 0. With finalize_outputs the kernel
                                    // writes every element of both output buffers on every path, so
                                    // callers may pass uninitialized outputs. Defaults keep the
                                    // legacy kernel contract byte-for-byte.
                                    const bool* force_mask       = nullptr,
                                    bool        finalize_outputs = false,
                                    // Optional [batch_size] CUDA int32 lengths. Physical strides
                                    // stay num_speculative_tokens / num_speculative_tokens+1.
                                    // A row verifies only its prefix L and uses target row L for
                                    // the bonus. Values are clamped to [0, num_speculative_tokens]
                                    // on device. nullptr preserves the full-width behavior.
                                    const int32_t* valid_draft_lengths  = nullptr,
                                    const IdType*  target_candidate_ids = nullptr,
                                    const DType*   accept_target_probs  = nullptr,
                                    const DType*   accept_draft_probs   = nullptr,
                                    // Optional [batch] output in the existing result payload.
                                    // Counts target-verified draft candidates, before rejection,
                                    // output caps or EOS/window clipping; no bonus token.
                                    int32_t* output_verified_draft_lengths = nullptr,
                                    IdType   rejected_pad_token_id         = static_cast<IdType>(-1));

// Compatibility overload for legacy 16-argument callers that pass
// rejected_pad_token_id directly after target_probs_point_mass.
template<typename DType, typename IdType>
inline cudaError_t invokeRejectionSampling(DType*       draft_probs,
                                           IdType*      draft_token_ids,
                                           DType*       uniform_samples,
                                           DType*       target_probs,
                                           IdType*      target_token_ids,
                                           int          target_token_stride,
                                           IdType*      output_token_ids,
                                           IdType*      output_accepted_token_num,
                                           bool*        do_sample,
                                           int          batch_size,
                                           int          num_speculative_tokens,
                                           int          target_vocab_size,
                                           cudaStream_t stream,
                                           bool         draft_probs_point_mass,
                                           bool         target_probs_point_mass,
                                           IdType       rejected_pad_token_id) {
    return invokeRejectionSampling<DType, IdType>(draft_probs,
                                                  draft_token_ids,
                                                  uniform_samples,
                                                  target_probs,
                                                  target_token_ids,
                                                  target_token_stride,
                                                  output_token_ids,
                                                  output_accepted_token_num,
                                                  do_sample,
                                                  batch_size,
                                                  num_speculative_tokens,
                                                  target_vocab_size,
                                                  stream,
                                                  draft_probs_point_mass,
                                                  target_probs_point_mass,
                                                  /*force_mask=*/nullptr,
                                                  /*finalize_outputs=*/false,
                                                  /*valid_draft_lengths=*/nullptr,
                                                  /*target_candidate_ids=*/nullptr,
                                                  /*accept_target_probs=*/nullptr,
                                                  /*accept_draft_probs=*/nullptr,
                                                  /*output_verified_draft_lengths=*/nullptr,
                                                  rejected_pad_token_id);
}

cudaError_t invokeSplitRejectionSampling(const float* draft_probs,
                                         const int*   draft_ids,
                                         const float* uniforms,
                                         const float* target_probs,
                                         const int*   target_ids,
                                         int          target_stride,
                                         int*         output_ids,
                                         int*         accepted,
                                         const bool*  do_sample,
                                         int          batch,
                                         int          steps,
                                         int          vocab,
                                         bool         point_mass,
                                         float*       tile_sums,
                                         int*         rejected_positions,
                                         cudaStream_t stream,
                                         int          rejected_pad_token_id = -1);

cudaError_t invokeRemapDraftTopk(const int32_t* draft_candidate_ids,
                                 const float*   draft_probs,
                                 const int32_t* draft_token_ids,
                                 const int32_t* target_candidate_ids,
                                 const float*   target_probs,
                                 float*         aligned_draft_probs,
                                 float*         accept_target_probs,
                                 float*         accept_draft_probs,
                                 int            batch_size,
                                 int            num_speculative_tokens,
                                 // Target candidate width: the width of
                                 // target_candidate_ids/target_probs and of the
                                 // aligned draft output.
                                 int compact_width,
                                 // Draft candidate width: the width of
                                 // draft_candidate_ids/draft_probs when the draft
                                 // side is compact (0 for a dense draft). Draft and
                                 // target widths may differ: the draft may run a
                                 // narrower cap because truncating q is exact for
                                 // speculative rejection, truncating p is not.
                                 int draft_compact_width,
                                 // Draft probability row stride when the draft side
                                 // is dense (ignored when draft_candidate_ids is set).
                                 int          draft_prob_width,
                                 cudaStream_t stream);
}  // namespace rtp_llm
