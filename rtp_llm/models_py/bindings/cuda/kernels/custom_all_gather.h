#pragma once

#include <torch/extension.h>

namespace rtp_llm {

// TP2/4/8/16, rank-contiguous row shards. Symmetric storage, multicast mappings and
// zeroed protocol state are prepared collectively before use and retained
// through CUDA Graph replay. Calls sharing state must be serialized in the
// same order on every rank, with identical shapes and launch configurations.
// Input/output/workspace/protocol state must not overlap. Multicast addresses
// must alias the corresponding local tensor on all TP ranks.
//
// Staging uses uint8[2 * TP * slot_bytes] and int32[SM_count] phase counters.
// BF16 staging may change +zero to -zero; all other payload bits are preserved.
// Direct uses uint8[SM_count, 128] semaphores and preserves all payload bits.
// FP8 output scales use int32[ceil(K/512), align(global_rows,4)].
void custom_all_gather_staging(const torch::Tensor& input,
                               torch::Tensor&       output,
                               torch::Tensor&       workspace,
                               torch::Tensor&       counters,
                               int64_t              workspace_mc_ptr,
                               int64_t              rank,
                               int64_t              blocks,
                               int64_t              threads);

void custom_all_gather_direct(const torch::Tensor& input,
                              torch::Tensor&       output,
                              torch::Tensor&       semaphores,
                              int64_t              output_mc_ptr,
                              int64_t              semaphore_mc_ptr,
                              int64_t              rank,
                              int64_t              blocks,
                              int64_t              threads);

// TP4 rowwise K3.1 packets with 4-row alignment. The workspace receives the final
// GEMM layouts in field order, and obeys the same reuse rule as direct AG.
void custom_all_gather_decode_nvfp4(const torch::Tensor& input,
                                    torch::Tensor&       workspace,
                                    torch::Tensor&       semaphores,
                                    int64_t              output_mc_ptr,
                                    int64_t              semaphore_mc_ptr,
                                    int64_t              rank,
                                    int64_t              blocks,
                                    int64_t              local_rows,
                                    bool                 entry_barrier = true);

int64_t cuda_stream_capture_id();

// FP8 payloads are raw uint8[local_rows, K], with packed scale words in
// int32[ceil(K/512), align(local_rows, 4)]. Outputs are uint8[8*local_rows, K]
// and int32[ceil(K/512), 8*local_rows], with input scale padding discarded.
// Staging requires slot_bytes % 80 == 0 and at least 20 bytes per 16-byte
// payload/scale vector. Metadata restores every reserved payload bit.
void custom_all_gather_fp8_staging(const torch::Tensor& values,
                                   const torch::Tensor& scales,
                                   torch::Tensor&       output_values,
                                   torch::Tensor&       output_scales,
                                   torch::Tensor&       workspace,
                                   torch::Tensor&       counters,
                                   int64_t              workspace_mc_ptr,
                                   int64_t              rank,
                                   int64_t              blocks,
                                   int64_t              threads);

void custom_all_gather_fp8_direct(const torch::Tensor& values,
                                  const torch::Tensor& scales,
                                  torch::Tensor&       output_values,
                                  torch::Tensor&       output_scales,
                                  torch::Tensor&       semaphores,
                                  int64_t              output_values_mc_ptr,
                                  int64_t              output_scales_mc_ptr,
                                  int64_t              semaphore_mc_ptr,
                                  int64_t              rank,
                                  int64_t              blocks,
                                  int64_t              threads);


// Generic 2D row-aligned AllGather with fused last-dim transpose:
// input [rows, cols] -> output [rows, TP * cols] (caller-owned).
// Works for any contiguous CUDA dtype with (cols * elem_size) % 16 == 0.
// workspace is symmetric uint8[TP * slot_bytes] with slot_bytes >= input.nbytes()
// and slot_bytes % 16 == 0; semaphores is symmetric uint8[SM_count, 128].
// All calls sharing a workspace must launch with identical (blocks, threads).
void custom_all_gather_transpose(const torch::Tensor& input,
                                 torch::Tensor&       output,
                                 torch::Tensor&       workspace,
                                 torch::Tensor&       semaphores,
                                 int64_t              workspace_mc_ptr,
                                 int64_t              semaphore_mc_ptr,
                                 int64_t              rank,
                                 int64_t              blocks,
                                 int64_t              threads);

}  // namespace rtp_llm
