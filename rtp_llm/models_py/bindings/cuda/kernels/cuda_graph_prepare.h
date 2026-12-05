#pragma once

#include <cstdint>
#if USING_ROCM
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif

namespace rtp_llm {

struct FusedD2DCopyParams;
struct FusedStridedCopyParams;

// Optional destination for a live preparation plan. The graph owns the node;
// callers update its arguments before replay instead of launching separately.
struct CudaGraphPrepareReplay {
#if USING_CUDA
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t node = nullptr;
    // Target verification can stage the captured Engram history independently.
    cudaGraphNode_t windows_node  = nullptr;
    const void*     windows_dst   = nullptr;
    size_t          windows_bytes = 0;
#endif
};

#if USING_CUDA
cudaGraphNode_t addCudaGraphPrepareNode(cudaGraph_t graph, cudaGraphNode_t independent_root = nullptr);
cudaGraphNode_t addIndependentCudaGraphPrepareNode(cudaGraph_t graph);
void            disableCudaGraphPrepareReplay(const CudaGraphPrepareReplay& replay);
#endif

#if USING_ROCM
using CudaGraphPrepareStream = hipStream_t;
#else
using CudaGraphPrepareStream = cudaStream_t;
#endif

constexpr int kMaxCudaGraphPrepareFillRegions = 32;

struct CudaGraphPrepareFillRegion {
    int32_t*       ptr          = nullptr;
    const int32_t* value_ptr    = nullptr;
    int64_t        count        = 0;
    int32_t        value        = 0;
    int32_t        value_offset = 0;
    int32_t        step         = 0;
};

struct CudaGraphPrepareFillParams {
    int32_t                    region_count = 0;
    CudaGraphPrepareFillRegion regions[kMaxCudaGraphPrepareFillRegions];
    bool*                      valid_token_mask  = nullptr;
    int64_t                    mask_count        = 0;
    int64_t                    valid_token_count = 0;
};

void invokeCudaGraphPrepareFill(CudaGraphPrepareFillParams params, CudaGraphPrepareStream stream);

// Returns false without launching when aliasing or capacity requires the ordered path.
bool tryInvokeCudaGraphPrepare(const CudaGraphPrepareFillParams& fills,
                               const FusedD2DCopyParams&         copies,
                               const FusedStridedCopyParams&     strided_copies,
                               CudaGraphPrepareStream            stream,
                               const CudaGraphPrepareReplay&     replay = {});

void invokePrepareFlashInferDecodeParams(const int32_t*         sequence_lengths_plus_1,
                                         const int32_t*         block_ids,
                                         int32_t*               batch_indice,
                                         int32_t*               page_indice,
                                         int32_t*               decode_page_indptr,
                                         int32_t*               paged_kv_last_page_len,
                                         int32_t*               qo_indptr,
                                         int32_t*               kvlen,
                                         int32_t*               positions,
                                         int32_t                batch_size,
                                         int32_t                max_blocks_per_batch,
                                         int32_t                seq_size_per_block,
                                         CudaGraphPrepareStream stream);

#if !USING_ROCM
void invokePrepareFlashInferDecodeParams(const int32_t* sequence_lengths_plus_1,
                                         const int32_t* block_ids,
                                         int32_t*       batch_indice,
                                         int32_t*       page_indice,
                                         int32_t*       decode_page_indptr,
                                         int32_t*       paged_kv_last_page_len,
                                         int32_t*       qo_indptr,
                                         int32_t*       kvlen,
                                         int32_t*       positions,
                                         int64_t*       slot_mapping,
                                         int32_t        batch_size,
                                         int32_t        max_blocks_per_batch,
                                         int32_t        seq_size_per_block,
                                         int32_t        captured_batch_capacity,
                                         cudaStream_t   stream);

void invokePrepareSparseMlaTargetVerifyParams(const int32_t* input_lengths,
                                              const int32_t* prefix_lengths,
                                              const int32_t* block_ids,
                                              int32_t*       batch_indice,
                                              int32_t*       page_indice,
                                              int32_t*       decode_page_indptr,
                                              int32_t*       paged_kv_last_page_len,
                                              int32_t*       qo_indptr,
                                              int32_t*       prefill_ragged_kv_len_indptr,
                                              int32_t*       kvlen,
                                              int32_t*       positions,
                                              int64_t*       slot_mapping,
                                              int32_t*       expanded_seq_lens,
                                              int32_t*       topk_indices_offset,
                                              int32_t*       ks,
                                              int32_t*       ke,
                                              int32_t        batch_size,
                                              int32_t        max_blocks_per_batch,
                                              int32_t        seq_size_per_block,
                                              int32_t        captured_batch_capacity,
                                              int32_t        captured_total_tokens,
                                              cudaStream_t   stream);

#endif

}  // namespace rtp_llm
