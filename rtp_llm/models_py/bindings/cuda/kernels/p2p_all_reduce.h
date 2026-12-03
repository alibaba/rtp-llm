#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <tuple>
#include <vector>

namespace rtp_llm {

constexpr int64_t kP2pArMaxBarrierCtas = 1024;

// Computes required device allocation size in bytes for the barrier/sync buffer.
int64_t p2pArBarrierBufferBytes(int64_t world_size, int64_t max_barrier_ctas = kP2pArMaxBarrierCtas);

// Allocates a raw cudaMalloc device buffer of `size_bytes`, zeros it on the current CUDA stream,
// synchronizes the stream, and returns (dev_ptr, 64-byte CPU uint8 cudaIpcMemHandle_t tensor).
// Must not be called during CUDA graph capture.
std::tuple<int64_t, at::Tensor> p2pArAllocIpcBuffer(int64_t size_bytes);

// Opens a peer's 64-byte cudaIpcMemHandle_t CPU uint8 tensor with cudaIpcMemLazyEnablePeerAccess.
int64_t p2pArOpenIpcHandle(const at::Tensor& handle_bytes);

// Closes a peer IPC pointer returned by p2pArOpenIpcHandle.
void p2pArCloseIpcHandle(int64_t dev_ptr);

// Frees a local device pointer returned by p2pArAllocIpcBuffer.
void p2pArFreeBuffer(int64_t dev_ptr);

// Returns max simultaneous resident CTAs across our BF16 kernels on the current device,
// capped at kP2pArMaxBarrierCtas. Must be identical (or min-reduced) across all TP peers.
int64_t p2pArQueryMaxResidentCtas();

// Creates a persistent P2P all-reduce workspace holding exported/imported IPC device pointers.
int64_t p2pArCreateWorkspace(int64_t                     world_size,
                             int64_t                     rank,
                             const std::vector<int64_t>& staging_ptrs,
                             const std::vector<int64_t>& barrier_ptrs,
                             int64_t                     slot_bytes,
                             int64_t                     max_barrier_ctas,
                             int64_t                     resident_ctas);

// Releases host state associated with a workspace handle (does not close/free raw IPC buffers).
void p2pArDestroyWorkspace(int64_t handle);

// Launches direct-P2P BF16 sum all-reduce (`output = sum_ranks(input)`).
// `input` and `output` may alias (in-place) or be disjoint, and must be contiguous CUDA BF16 tensors
// aligned to 16 bytes whose numel is a non-zero multiple of 8.
// `algo`: 0=auto, 1=oneshot_push, 2=twoshot_push.
// `twoshot_half_bytes`: 0=slot_bytes/2, or explicit cap in (0, slot_bytes/2].
// `max_ctas`: 0=auto/resident_ctas, or explicit grid cap in [1, resident_ctas].
void p2pArAllReduceBf16(int64_t           handle,
                        const at::Tensor& input,
                        at::Tensor&       output,
                        int64_t           algo               = 0,
                        int64_t           twoshot_half_bytes = 0,
                        int64_t           max_ctas           = 0);

}  // namespace rtp_llm
