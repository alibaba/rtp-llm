// SPDX-License-Identifier: Apache-2.0
// Multicast-free TP2 CUDA IPC P2P AllGather kernel (2-slot ping-pong).
#include "rtp_llm/models_py/bindings/cuda/kernels/tp2_p2p_all_gather.h"
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace rtp_llm {
namespace tp2_p2p_ag {

constexpr int    kMaxBlocks     = 128;
constexpr int    kMaxSingleRows = 12288;
constexpr size_t kRowU4         = 2560 / 8;  // 320 uint4s (5120 bytes)
constexpr int    kGatherThreads = 256;

struct Tp2P2pSignal {
    alignas(128) uint32_t cta_gen[kMaxBlocks][32];
    alignas(128) uint32_t peer_ready[2][kMaxBlocks][32];
};

#define DINLINE __device__ __forceinline__

static DINLINE void st_flag_release(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(val), "l"(addr) : "memory");
#else
    asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::"r"(val), "l"(addr) : "memory");
#endif
}

static DINLINE uint32_t ld_flag_acquire(uint32_t* addr) {
    uint32_t val;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
#else
    asm volatile("ld.volatile.global.u32 %0, [%1]; membar.gl;" : "=r"(val) : "l"(addr) : "memory");
#endif
    return val;
}

static DINLINE void st_u4_volatile(uint4* addr, uint4 val) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(addr),
                 "r"(val.x),
                 "r"(val.y),
                 "r"(val.z),
                 "r"(val.w)
                 : "memory");
}

static DINLINE uint4 ld_u4_volatile(const uint4* addr) {
    uint4 val;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

template<bool kEnabled>
static DINLINE void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (kEnabled) {
        cudaGridDependencySynchronize();
    }
#endif
}

template<bool kEnabled>
static DINLINE void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (kEnabled) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template<bool kEnablePdl>
__global__ void __launch_bounds__(kGatherThreads, 4)
tp2P2pAllGatherKernel(const uint4* __restrict__  shard,
                      uint4* __restrict__        out,
                      uint4* __restrict__        self_buf,
                      const uint4* __restrict__  peer_buf,
                      Tp2P2pSignal* __restrict__ self_sig,
                      Tp2P2pSignal* __restrict__ peer_sig,
                      int                        rank,
                      size_t                     num_u4,
                      size_t                     cta_cap_u4) {
    __shared__ uint32_t sh_gen;

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
        sh_gen = (self_sig->cta_gen[bid][0] += 1U);
    }
    __syncthreads();

    const uint32_t gen      = sh_gen;
    const int      slot     = static_cast<int>(gen & 1U);
    const size_t   cta_base = (static_cast<size_t>(slot) * kMaxBlocks + bid) * cta_cap_u4;

    const size_t self_out_base = (rank == 0) ? 0 : num_u4;
    const size_t peer_out_base = (rank == 0) ? num_u4 : 0;
    const size_t chunk_u4      = (num_u4 + gridDim.x - 1) / gridDim.x;
    const size_t begin         = static_cast<size_t>(bid) * chunk_u4;
    const size_t end           = (begin + chunk_u4 < num_u4) ? (begin + chunk_u4) : num_u4;
    const size_t count         = (begin < end) ? (end - begin) : 0;

    pdl_wait<kEnablePdl>();

    for (size_t off = tid; off < count; off += kGatherThreads) {
        const uint4 v = shard[begin + off];
        st_u4_volatile(self_buf + cta_base + off, v);
        out[self_out_base + begin + off] = v;
    }

    __syncthreads();
    if (tid == 0) {
        st_flag_release(&peer_sig->peer_ready[slot][bid][0], gen);
        while (ld_flag_acquire(&self_sig->peer_ready[slot][bid][0]) != gen) {}
    }
    __syncthreads();

    for (size_t off = tid; off < count; off += kGatherThreads) {
        out[peer_out_base + begin + off] = ld_u4_volatile(peer_buf + cta_base + off);
    }

    pdl_trigger<kEnablePdl>();
}

template<typename KernelFunc, typename... Args>
static void launch_maybe_pdl(KernelFunc kernel, dim3 grid, dim3 block, cudaStream_t stream, bool pdl, Args... args) {
    if (pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream           = stream;
        cfg.attrs            = attr;
        cfg.numAttrs         = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
    } else {
        kernel<<<grid, block, 0, stream>>>(args...);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

static int get_device_sm_count(int dev) {
    static int cached_dev      = -1;
    static int cached_sm_count = 0;
    if (cached_dev == dev && cached_sm_count > 0) {
        return cached_sm_count;
    }
    int sm_count = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    cached_dev      = dev;
    cached_sm_count = sm_count;
    return sm_count;
}

static size_t resolve_cta_cap_u4(int64_t buffer_bytes, size_t* out_slot_bytes) {
    const int64_t     total_bytes = (buffer_bytes > 0) ? buffer_bytes : tp2P2pGatherBufferSize(kMaxSingleRows);
    constexpr int64_t kUnitBytes  = static_cast<int64_t>(2) * kMaxBlocks * sizeof(uint4);
    TORCH_CHECK(total_bytes >= kUnitBytes && total_bytes % kUnitBytes == 0,
                "TP2 IPC buffer_bytes must be a positive multiple of 2 * 128 * 16");
    const size_t slot_bytes = static_cast<size_t>(total_bytes / 2);
    if (out_slot_bytes) {
        *out_slot_bytes = slot_bytes;
    }
    return (slot_bytes / sizeof(uint4)) / kMaxBlocks;
}

#undef DINLINE
}  // namespace tp2_p2p_ag

int64_t tp2P2pGatherMetaSize() {
    return sizeof(tp2_p2p_ag::Tp2P2pSignal);
}

int64_t tp2P2pGatherBufferSize(int64_t max_single_rows) {
    TORCH_CHECK(max_single_rows >= tp2_p2p_ag::kMaxBlocks && max_single_rows % tp2_p2p_ag::kMaxBlocks == 0,
                "max_single_rows must be a positive multiple of 128");
    return static_cast<int64_t>(2) * max_single_rows * static_cast<int64_t>(tp2_p2p_ag::kRowU4 * sizeof(uint4));
}

torch::Tensor tp2P2pAllGather(const torch::Tensor&        shard,
                              const std::vector<int64_t>& buffers,
                              const std::vector<int64_t>& signals,
                              int64_t                     rank,
                              bool                        enable_pdl,
                              int64_t                     buffer_bytes) {
    TORCH_CHECK(shard.is_cuda() && shard.is_contiguous() && shard.dim() >= 1,
                "tp2P2pAllGather shard must be a contiguous CUDA tensor");
    size_t       slot_bytes  = 0;
    const size_t cta_cap_u4  = tp2_p2p_ag::resolve_cta_cap_u4(buffer_bytes, &slot_bytes);
    const size_t shard_bytes = static_cast<size_t>(shard.numel()) * static_cast<size_t>(shard.element_size());
    TORCH_CHECK(shard_bytes > 0 && shard_bytes <= slot_bytes && shard_bytes % sizeof(uint4) == 0,
                "tp2P2pAllGather shard bytes must be a non-zero multiple of 16 within IPC slot capacity");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(shard.data_ptr()) % sizeof(uint4) == 0,
                "tp2P2pAllGather shard must be 16-byte aligned");
    TORCH_CHECK(rank >= 0 && rank < 2 && buffers.size() == 2 && signals.size() == 2,
                "tp2P2pAllGather requires 2 rank pointers");

    c10::cuda::CUDAGuard guard(shard.device());
    auto                 out_sizes = shard.sizes().vec();
    out_sizes[0] *= 2;
    auto out = torch::empty(out_sizes, shard.options());

    auto*       self_buf = reinterpret_cast<uint4*>(buffers[rank]);
    const auto* peer_buf = reinterpret_cast<const uint4*>(buffers[1 - rank]);
    auto*       self_sig = reinterpret_cast<tp2_p2p_ag::Tp2P2pSignal*>(signals[rank]);
    auto*       peer_sig = reinterpret_cast<tp2_p2p_ag::Tp2P2pSignal*>(signals[1 - rank]);

    const size_t num_u4          = shard_bytes / sizeof(uint4);
    const int    sm_count        = tp2_p2p_ag::get_device_sm_count(shard.get_device());
    const int    sm_ctas         = std::min(sm_count, tp2_p2p_ag::kMaxBlocks);
    const size_t need_blk        = (num_u4 + tp2_p2p_ag::kGatherThreads - 1) / tp2_p2p_ag::kGatherThreads;
    const size_t min_blk_for_cap = (num_u4 + cta_cap_u4 - 1) / cta_cap_u4;
    const size_t want_blk        = std::min<size_t>(need_blk, static_cast<size_t>(sm_ctas));
    const size_t grid_x          = std::max<size_t>(1, std::max(want_blk, min_blk_for_cap));
    const dim3   grid(static_cast<unsigned>(grid_x));
    const dim3   block(tp2_p2p_ag::kGatherThreads);
    auto         stream = c10::cuda::getCurrentCUDAStream(shard.get_device()).stream();

    const auto* s_ptr = reinterpret_cast<const uint4*>(shard.data_ptr());
    auto*       o_ptr = reinterpret_cast<uint4*>(out.data_ptr());
    const int   r_i32 = static_cast<int>(rank);

    if (enable_pdl) {
        tp2_p2p_ag::launch_maybe_pdl(tp2_p2p_ag::tp2P2pAllGatherKernel<true>,
                                     grid,
                                     block,
                                     stream,
                                     true,
                                     s_ptr,
                                     o_ptr,
                                     self_buf,
                                     peer_buf,
                                     self_sig,
                                     peer_sig,
                                     r_i32,
                                     num_u4,
                                     cta_cap_u4);
    } else {
        tp2_p2p_ag::launch_maybe_pdl(tp2_p2p_ag::tp2P2pAllGatherKernel<false>,
                                     grid,
                                     block,
                                     stream,
                                     false,
                                     s_ptr,
                                     o_ptr,
                                     self_buf,
                                     peer_buf,
                                     self_sig,
                                     peer_sig,
                                     r_i32,
                                     num_u4,
                                     cta_cap_u4);
    }

    return out;
}

}  // namespace rtp_llm
