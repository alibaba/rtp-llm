#pragma once

#include <ATen/ATen.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace rtp_llm {

// Constants describing the per-rank static CUDA IPC slab layout shared between
// C++ kernels and Python NvlinkCommunicator.
inline constexpr int64_t kNvlinkCommMaxWorldSize     = 8;
inline constexpr int64_t kNvlinkCommArNumBuffers     = 3;    // Triple-buffered Lamport slots
inline constexpr int64_t kNvlinkCommAgNumBuffers     = 2;    // Double-buffered barrier AG slots
inline constexpr int64_t kNvlinkCommMaxAgBlocks      = 128;  // Max per-CTA semaphores per rank
inline constexpr int64_t kNvlinkCommSemaphoreBytes   = 128;  // Cache-line-padded Semaphore size
inline constexpr int64_t kNvlinkCommMaxPackedTensors = 8;    // Max tensors fused in one packed AG

// Kernel 1: Barrier-free 1-shot triple-buffered Lamport push AllReduce.
// Supports bf16, fp16, fp32 with 16-byte aligned pointers and byte count,
// world_size in {2, 4, 8}, nbytes <= slot_bytes. Safe for in-place (input == output)
// and CUDA Graph capture/replay via on-device ar_epoch_counter.
void nvlink_allreduce_1shot_push(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ar_ptrs,
                                 const torch::Tensor&        ar_epoch_counter,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     slot_bytes);

// Kernel 2: Barrier-free 2-shot triple-buffered Lamport push AllReduce
// (reduce-scatter + all-gather over pure IPC unicast, zero remote loads).
// Supports bf16, fp16, fp32 with 16-byte aligned pointers and byte count,
// world_size in {2, 4, 8}, 2 * ceil(num_vecs / world_size) * 16 <= slot_bytes.
// Safe for in-place (input == output) and CUDA Graph capture/replay.
void nvlink_allreduce_2shot_push(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ar_ptrs,
                                 const torch::Tensor&        ar_epoch_counter,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     slot_bytes);

// Kernel 3a: Bit-exact multi-dtype double-buffered Push-AllGather with lightweight
// per-CTA cross-GPU release/acquire NVLink semaphore barrier.
// Works for arbitrary dtypes (fp8, uint8, int32, int64, bf16, fp16, fp32, ...).
// If dst_byte_offsets is empty, assumes uniform local_bytes per rank; otherwise
// dst_byte_offsets must have length world_size + 1 with monotonic byte offsets.
void nvlink_push_allgather_bytes(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ag_ptrs,
                                 const std::vector<int64_t>& peer_sem_ptrs,
                                 const torch::Tensor&        ag_epoch_counter,
                                 const std::vector<int64_t>& dst_byte_offsets,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     ag_slot_bytes);

// Kernel 3b: Fused multi-tensor pack + Push-AllGather + unpack in ONE kernel launch.
// Gathers up to kNvlinkCommMaxPackedTensors heterogeneous contiguous CUDA tensors
// (e.g. [fp8, fp32, bf16, int32]) in a single NVLink push + single barrier round-trip,
// writing directly into each contiguous output tensor without intermediate staging.
void nvlink_push_allgather_packed(const std::vector<torch::Tensor>& inputs,
                                  const std::vector<torch::Tensor>& outputs,
                                  const std::vector<int64_t>&       peer_ag_ptrs,
                                  const std::vector<int64_t>&       peer_sem_ptrs,
                                  const torch::Tensor&              ag_epoch_counter,
                                  int64_t                           rank,
                                  int64_t                           world_size,
                                  int64_t                           ag_slot_bytes);

// Kernel 4: Fused 1-shot triple-buffered Lamport Push AllReduce [+ Residual Add] + RMSNorm.
// Supports bf16, fp16, fp32 with 2D [num_tokens, hidden_size] contiguous inputs where
// hidden_size * sizeof(T) is a multiple of 16 bytes and total nbytes <= slot_bytes.
// If residual is provided, computes residual_sum = allreduce(input) + residual, writes
// residual_out (which may alias residual in-place), and outputs RMSNorm(residual_sum, weight, eps).
void nvlink_allreduce_residual_rmsnorm(const torch::Tensor&                input,
                                       const std::optional<torch::Tensor>& residual,
                                       const torch::Tensor&                weight,
                                       torch::Tensor&                      norm_out,
                                       const std::optional<torch::Tensor>& residual_out,
                                       double                              eps,
                                       double                              weight_offset,
                                       const std::vector<int64_t>&         peer_ar_ptrs,
                                       const torch::Tensor&                ar_epoch_counter,
                                       int64_t                             rank,
                                       int64_t                             world_size,
                                       int64_t                             slot_bytes);

}  // namespace rtp_llm
