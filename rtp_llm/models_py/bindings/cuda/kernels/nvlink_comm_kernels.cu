#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_comm_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace rtp_llm {

namespace {

constexpr uint32_t kWarpSize             = 32u;
constexpr uint32_t kArNumBuffers         = static_cast<uint32_t>(kNvlinkCommArNumBuffers);
constexpr uint32_t kMaxAgBlocks          = static_cast<uint32_t>(kNvlinkCommMaxAgBlocks);
constexpr uint32_t kMaxPackedTensors     = static_cast<uint32_t>(kNvlinkCommMaxPackedTensors);
// Top 512 KiB of each AG slot is strictly reserved for zero-barrier self-tagged 64-bit
// small AllGather (active when ag_slot_bytes >= 2 * kTaggedAgReserveBytes). Never written
// by Barrier-AG, guaranteeing zero tag aliasing across mixed small/large AG calls.
constexpr int64_t  kTaggedAgReserveBytes = 512 * 1024;

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

__host__ __device__ __forceinline__ int64_t align16_i64(int64_t x) {
    return (x + 15) & ~int64_t{15};
}

// ============================================================================
// Device PTX Primitives (SM80+, PDL guarded by __CUDA_ARCH__ >= 900)
// ============================================================================

namespace ptx {

template<bool kUsePDL>
__device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kUsePDL) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

template<bool kUsePDL>
__device__ __forceinline__ void pdl_trigger_secondary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kUsePDL) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

__device__ __forceinline__ uint4 ld_global_16B(const void* base, uint64_t vec_idx) {
    const uint8_t* addr = static_cast<const uint8_t*>(base) + (vec_idx << 4);
    uint4          val;
    asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void st_global_16B(uint4 val, void* base, uint64_t vec_idx) {
    uint8_t* addr = static_cast<uint8_t*>(base) + (vec_idx << 4);
    asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_relaxed_sys_16B(const void* base, uint64_t vec_idx) {
    const uint8_t* addr = static_cast<const uint8_t*>(base) + (vec_idx << 4);
    uint4          val;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_16B(uint4 val, void* base, uint64_t vec_idx) {
    uint8_t* addr = static_cast<uint8_t*>(base) + (vec_idx << 4);
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void atom_add_acq_rel_gpu_u64(uint64_t* ptr, uint64_t val) {
    uint64_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(val) : "memory");
    (void)old;
}

__device__ __forceinline__ void fence_release_sys() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.release.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

}  // namespace ptx

// ============================================================================
// On-Device EpochCounter & Zero-Atomic Per-Peer Monotonic Barrier Flags
// ============================================================================

// Single 64-bit GPU-local epoch counter shared by all kernels on a plane.
// Low 32 bits track block arrivals within the current grid; high 32 bits store
// the monotonically increasing epoch number.
// Block 0 adds (2^32 - (num_blocks - 1)) and blocks 1..num_blocks-1 each add 1.
// No strict subset can carry into bit 32, so the high 32 bits increment by
// exactly +1 only when the last CTA of the grid commits.
struct EpochCounter {
    union {
        uint64_t word;
        uint32_t half[2];  // little-endian: half[1] is the epoch counter
    };

    __device__ __forceinline__ uint32_t load() const {
        return ptx::ld_acquire_gpu_u32(&half[1]);
    }

    __device__ __forceinline__ void commit(uint32_t block_idx, uint32_t num_blocks) {
        const uint64_t delta =
            (block_idx == 0u) ? ((uint64_t{1} << 32) - static_cast<uint64_t>(num_blocks - 1u)) : uint64_t{1};
        ptx::atom_add_acq_rel_gpu_u64(&word, delta);
    }
};
static_assert(sizeof(EpochCounter) == 8, "EpochCounter must match 1x int64 tensor");

// Cache-line-padded per-block cross-GPU monotonic flag bank (128B per block).
// Zero-atomic release/acquire barrier:
//   - Each sender rank r writes ONLY its own disjoint lane flags[peer][b].arrival[r]
//     using ONE fence.release.sys + pipelined st.relaxed.sys.u32(..., epoch + 1).
//   - Receiver rank r polls all W - 1 peer lanes in parallel with ld.acquire.sys.u32
//     until signed (val - target) >= 0.
// Eliminates cross-GPU RMW atomic contention and supports varying gridDim.x across
// consecutive AG calls without any flag resets.
struct alignas(128) Semaphore {
    uint32_t arrival[kNvlinkCommMaxWorldSize];  // 32B (1 L2 sector), disjoint lane per sender rank
    uint32_t reserved[32 - kNvlinkCommMaxWorldSize];
};
static_assert(sizeof(Semaphore) == kNvlinkCommSemaphoreBytes, "Semaphore must be 128B padded");

template<uint32_t kWorldSize>
__device__ __forceinline__ void ag_barrier_rel_acq(const std::array<Semaphore*, kWorldSize>& sems,
                                                   uint32_t                                  rank,
                                                   uint32_t                                  block_idx,
                                                   uint32_t                                  target_epoch) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        // ONE system-scope release fence publishes all prior CTA payload stores,
        // then pipelines all (W - 1) peer arrival stores back-to-back over NVLink.
        ptx::fence_release_sys();
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t dst = (rank + 1u + step) % kWorldSize;
            ptx::st_relaxed_sys_u32(&sems[dst][block_idx].arrival[rank], target_epoch);
        }
    }
    // Wait in parallel across warp 0 lanes 0..W-2 (one lane per remote peer).
    if (threadIdx.x < kWorldSize - 1u) {
        const uint32_t  src      = (rank + 1u + threadIdx.x) % kWorldSize;
        const uint32_t* flag_ptr = &sems[rank][block_idx].arrival[src];
        while (static_cast<int32_t>(ptx::ld_acquire_sys_u32(flag_ptr) - target_epoch) < 0) {
        }
    }
    __syncthreads();
}

// ============================================================================
// Triple-Buffered Lamport Push Plane (Provably Race-Free, Zero Barriers)
// ============================================================================
//
// PROOF OF RACE-FREEDOM FOR TRIPLE-BUFFERED LAMPORT SLOTS (epoch % 3):
//   Layout per rank dst: 3 phases x kWorldSize source slots x slot_bytes,
//   zero-initialized before first use.
//   In epoch e (phase p = e % 3):
//     1. Rank r remaps any 32-bit all-zero word (+0.0) to -0.0 (non-zero,
//        numerically identical) and pushes its payload into peer[dst][p][src=r].
//     2. Rank r polls its local slots my[p][src != r] until no 32-bit word is 0,
//        computes the reduction, and IMMEDIATELY zeroes the exact vectors it read
//        in my[p][src != r] before exiting epoch e.
//   Invariant:
//     - A rank cannot exit epoch e until it has received epoch e payloads from
//       ALL peers. Therefore, at any instant, active epochs across all ranks lie
//       within {e_min, e_min + 1} (skew <= 1).
//     - While rank r is reading or clearing my[e % 3] in epoch e, every peer is
//       at most in epoch e + 1 (writing phase (e + 1) % 3) and CANNOT start
//       epoch e + 2 (let alone e + 3) until rank r exits epoch e (completing all
//       clears of my[e % 3]) and pushes epoch e + 1.
//     - Thus phase (e % 3) is completely quiescent across epochs e + 1 and e + 2
//       and is not written again until epoch e + 3 (3 full cross-GPU causal
//       rounds later).
//     - Because every byte dirtied in epoch e is zeroed in epoch e itself,
//       arbitrary consecutive message sizes and mixed 1-shot / 2-shot / RMSNorm
//       calls sharing the same triple-buffered plane never leak stale markers.

template<uint32_t kWorldSize>
struct PushWorkSpace {
    std::array<uint8_t*, kWorldSize> workspaces;  // each rank's base pointer (3 * W * slot_bytes)
    EpochCounter*                    counter;     // rank-local on-device epoch counter
    uint64_t                         slot_bytes;  // bytes per (phase, src) slot
};

template<uint32_t kWorldSize>
struct PushEpochTriple {
    const PushWorkSpace<kWorldSize>& ws;
    uint64_t                         phase_byte_offset;

    __device__ __forceinline__ explicit PushEpochTriple(const PushWorkSpace<kWorldSize>& workspace)
        : ws(workspace) {
        const uint32_t epoch = workspace.counter->load();
        const uint32_t phase = epoch % kArNumBuffers;
        phase_byte_offset    = static_cast<uint64_t>(phase) * static_cast<uint64_t>(kWorldSize) * workspace.slot_bytes;
    }

    __device__ __forceinline__ uint8_t* slot_ptr(uint32_t dst, uint32_t src) const {
        return ws.workspaces[dst] + phase_byte_offset + static_cast<uint64_t>(src) * ws.slot_bytes;
    }

    __device__ __forceinline__ uint64_t slot_vecs() const {
        return ws.slot_bytes >> 4;
    }

    __device__ __forceinline__ void commit(uint32_t block_idx = blockIdx.x, uint32_t num_blocks = gridDim.x) const {
        if (threadIdx.x == 0u) {
            ws.counter->commit(block_idx, num_blocks);
        }
    }
};

// ============================================================================
// Type Traits: Lamport Sentinel & FP32-Accumulated Reduction
// ============================================================================

template<typename T>
struct TypeTrait;

template<>
struct TypeTrait<__nv_bfloat16> {
    static constexpr uint32_t kElemsPerVec = 8u;
    // Lower 16-bit lane = -0.0 (0x8000), upper 16-bit lane = +0.0 (0x0000).
    static constexpr uint32_t kNegZeroWord = 0x00008000u;

    __device__ __forceinline__ static uint4 clear_pos_zero(uint4 v) {
        if (v.x == 0u) v.x = kNegZeroWord;
        if (v.y == 0u) v.y = kNegZeroWord;
        if (v.z == 0u) v.z = kNegZeroWord;
        if (v.w == 0u) v.w = kNegZeroWord;
        return v;
    }

    __device__ __forceinline__ static bool has_pos_zero(uint4 v) {
        return (v.x == 0u) | (v.y == 0u) | (v.z == 0u) | (v.w == 0u);
    }

    template<uint32_t kWorldSize>
    __device__ __forceinline__ static uint4 reduce_fp32(const uint4 (&vecs)[kWorldSize]) {
        const __nv_bfloat162* v0 = reinterpret_cast<const __nv_bfloat162*>(&vecs[0]);
        float2                a0 = __bfloat1622float2(v0[0]);
        float2                a1 = __bfloat1622float2(v0[1]);
        float2                a2 = __bfloat1622float2(v0[2]);
        float2                a3 = __bfloat1622float2(v0[3]);
#pragma unroll
        for (uint32_t i = 1u; i < kWorldSize; ++i) {
            const __nv_bfloat162* vi = reinterpret_cast<const __nv_bfloat162*>(&vecs[i]);
            const float2          f0 = __bfloat1622float2(vi[0]);
            const float2          f1 = __bfloat1622float2(vi[1]);
            const float2          f2 = __bfloat1622float2(vi[2]);
            const float2          f3 = __bfloat1622float2(vi[3]);
            a0.x += f0.x;
            a0.y += f0.y;
            a1.x += f1.x;
            a1.y += f1.y;
            a2.x += f2.x;
            a2.y += f2.y;
            a3.x += f3.x;
            a3.y += f3.y;
        }
        uint4           out;
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&out);
        dst[0]              = __float22bfloat162_rn(a0);
        dst[1]              = __float22bfloat162_rn(a1);
        dst[2]              = __float22bfloat162_rn(a2);
        dst[3]              = __float22bfloat162_rn(a3);
        return out;
    }

    __device__ __forceinline__ static uint4 add_vec(uint4 a, uint4 b) {
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
        uint4                 out;
        __nv_bfloat162*       dst = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 fa = __bfloat1622float2(pa[j]);
            const float2 fb = __bfloat1622float2(pb[j]);
            dst[j]          = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        return out;
    }

    __device__ __forceinline__ static void unpack_fp32(uint4 v, float (&f)[8]) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 tmp = __bfloat1622float2(p[j]);
            f[2u * j]        = tmp.x;
            f[2u * j + 1u]   = tmp.y;
        }
    }

    __device__ __forceinline__ static uint4 pack_rmsnorm(const float (&vals)[8],
                                                         uint4 w_vec,
                                                         float inv_rms,
                                                         float w_off) {
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
        uint4                 out;
        __nv_bfloat162*       dst = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 fw = __bfloat1622float2(pw[j]);
            const float  o0 = vals[2u * j] * inv_rms * (fw.x + w_off);
            const float  o1 = vals[2u * j + 1u] * inv_rms * (fw.y + w_off);
            dst[j]          = __float22bfloat162_rn(make_float2(o0, o1));
        }
        return out;
    }
};

template<>
struct TypeTrait<__half> {
    static constexpr uint32_t kElemsPerVec = 8u;
    static constexpr uint32_t kNegZeroWord = 0x00008000u;

    __device__ __forceinline__ static uint4 clear_pos_zero(uint4 v) {
        if (v.x == 0u) v.x = kNegZeroWord;
        if (v.y == 0u) v.y = kNegZeroWord;
        if (v.z == 0u) v.z = kNegZeroWord;
        if (v.w == 0u) v.w = kNegZeroWord;
        return v;
    }

    __device__ __forceinline__ static bool has_pos_zero(uint4 v) {
        return (v.x == 0u) | (v.y == 0u) | (v.z == 0u) | (v.w == 0u);
    }

    template<uint32_t kWorldSize>
    __device__ __forceinline__ static uint4 reduce_fp32(const uint4 (&vecs)[kWorldSize]) {
        const __half2* v0 = reinterpret_cast<const __half2*>(&vecs[0]);
        float2         a0 = __half22float2(v0[0]);
        float2         a1 = __half22float2(v0[1]);
        float2         a2 = __half22float2(v0[2]);
        float2         a3 = __half22float2(v0[3]);
#pragma unroll
        for (uint32_t i = 1u; i < kWorldSize; ++i) {
            const __half2* vi = reinterpret_cast<const __half2*>(&vecs[i]);
            const float2   f0 = __half22float2(vi[0]);
            const float2   f1 = __half22float2(vi[1]);
            const float2   f2 = __half22float2(vi[2]);
            const float2   f3 = __half22float2(vi[3]);
            a0.x += f0.x;
            a0.y += f0.y;
            a1.x += f1.x;
            a1.y += f1.y;
            a2.x += f2.x;
            a2.y += f2.y;
            a3.x += f3.x;
            a3.y += f3.y;
        }
        uint4    out;
        __half2* dst = reinterpret_cast<__half2*>(&out);
        dst[0]       = __float22half2_rn(a0);
        dst[1]       = __float22half2_rn(a1);
        dst[2]       = __float22half2_rn(a2);
        dst[3]       = __float22half2_rn(a3);
        return out;
    }

    __device__ __forceinline__ static uint4 add_vec(uint4 a, uint4 b) {
        const __half2* pa = reinterpret_cast<const __half2*>(&a);
        const __half2* pb = reinterpret_cast<const __half2*>(&b);
        uint4          out;
        __half2*       dst = reinterpret_cast<__half2*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 fa = __half22float2(pa[j]);
            const float2 fb = __half22float2(pb[j]);
            dst[j]          = __float22half2_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        return out;
    }

    __device__ __forceinline__ static void unpack_fp32(uint4 v, float (&f)[8]) {
        const __half2* p = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 tmp = __half22float2(p[j]);
            f[2u * j]        = tmp.x;
            f[2u * j + 1u]   = tmp.y;
        }
    }

    __device__ __forceinline__ static uint4 pack_rmsnorm(const float (&vals)[8],
                                                         uint4 w_vec,
                                                         float inv_rms,
                                                         float w_off) {
        const __half2* pw = reinterpret_cast<const __half2*>(&w_vec);
        uint4          out;
        __half2*       dst = reinterpret_cast<__half2*>(&out);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float2 fw = __half22float2(pw[j]);
            const float  o0 = vals[2u * j] * inv_rms * (fw.x + w_off);
            const float  o1 = vals[2u * j + 1u] * inv_rms * (fw.y + w_off);
            dst[j]          = __float22half2_rn(make_float2(o0, o1));
        }
        return out;
    }
};

template<>
struct TypeTrait<float> {
    static constexpr uint32_t kElemsPerVec = 4u;
    static constexpr uint32_t kNegZeroWord = 0x80000000u;

    __device__ __forceinline__ static uint4 clear_pos_zero(uint4 v) {
        if (v.x == 0u) v.x = kNegZeroWord;
        if (v.y == 0u) v.y = kNegZeroWord;
        if (v.z == 0u) v.z = kNegZeroWord;
        if (v.w == 0u) v.w = kNegZeroWord;
        return v;
    }

    __device__ __forceinline__ static bool has_pos_zero(uint4 v) {
        return (v.x == 0u) | (v.y == 0u) | (v.z == 0u) | (v.w == 0u);
    }

    template<uint32_t kWorldSize>
    __device__ __forceinline__ static uint4 reduce_fp32(const uint4 (&vecs)[kWorldSize]) {
        float4 acc = *reinterpret_cast<const float4*>(&vecs[0]);
#pragma unroll
        for (uint32_t i = 1u; i < kWorldSize; ++i) {
            const float4 fi = *reinterpret_cast<const float4*>(&vecs[i]);
            acc.x += fi.x;
            acc.y += fi.y;
            acc.z += fi.z;
            acc.w += fi.w;
        }
        return *reinterpret_cast<const uint4*>(&acc);
    }

    __device__ __forceinline__ static uint4 add_vec(uint4 a, uint4 b) {
        const float4 fa  = *reinterpret_cast<const float4*>(&a);
        const float4 fb  = *reinterpret_cast<const float4*>(&b);
        const float4 out = make_float4(fa.x + fb.x, fa.y + fb.y, fa.z + fb.z, fa.w + fb.w);
        return *reinterpret_cast<const uint4*>(&out);
    }

    __device__ __forceinline__ static void unpack_fp32(uint4 v, float (&f)[4]) {
        const float4 tmp = *reinterpret_cast<const float4*>(&v);
        f[0]             = tmp.x;
        f[1]             = tmp.y;
        f[2]             = tmp.z;
        f[3]             = tmp.w;
    }

    __device__ __forceinline__ static uint4 pack_rmsnorm(const float (&vals)[4],
                                                         uint4 w_vec,
                                                         float inv_rms,
                                                         float w_off) {
        const float4 fw  = *reinterpret_cast<const float4*>(&w_vec);
        const float4 out = make_float4(vals[0] * inv_rms * (fw.x + w_off),
                                       vals[1] * inv_rms * (fw.y + w_off),
                                       vals[2] * inv_rms * (fw.z + w_off),
                                       vals[3] * inv_rms * (fw.w + w_off));
        return *reinterpret_cast<const uint4*>(&out);
    }
};

// ============================================================================
// Safe 16B Load/Store Helpers for Potentially Unaligned Byte Buffers (AG)
// ============================================================================

__device__ __forceinline__ uint4 load_16B_unaligned_safe(const uint8_t* ptr, bool aligned16) {
    if (aligned16) {
        return ptx::ld_global_16B(ptr, 0u);
    }
    uint8_t buf[16];
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        buf[i] = ptr[i];
    }
    uint4 out;
    memcpy(&out, buf, 16u);
    return out;
}

__device__ __forceinline__ void store_16B_unaligned_safe(uint4 val, uint8_t* ptr, bool aligned16) {
    if (aligned16) {
        ptx::st_global_16B(val, ptr, 0u);
        return;
    }
    uint8_t buf[16];
    memcpy(buf, &val, 16u);
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        ptr[i] = buf[i];
    }
}

// ============================================================================
// Kernel 1: 1-Shot Triple-Buffered Lamport Push AllReduce
// ============================================================================

template<uint32_t kWorldSize>
struct AllReducePushParams {
    const void* __restrict__  input;
    void* __restrict__        output;
    uint32_t                  num_vecs;
    uint32_t                  rank;
    PushWorkSpace<kWorldSize> ws;
};

template<typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_allreduce_1shot_push_kernel(
    const __grid_constant__ AllReducePushParams<kWorldSize> params) {
    using Trait = TypeTrait<T>;

    const uint32_t r           = params.rank;
    const uint32_t num_vecs    = params.num_vecs;
    const uint32_t num_threads = blockDim.x * gridDim.x;
    const uint32_t warp_in_cta = threadIdx.x / kWarpSize;
    const uint32_t lane_id     = threadIdx.x % kWarpSize;
    const uint32_t global_warp = blockIdx.x + gridDim.x * warp_in_cta;
    const uint32_t global_tid  = global_warp * kWarpSize + lane_id;

    ptx::pdl_wait_primary<kUsePDL>();
    const PushEpochTriple<kWorldSize> epoch(params.ws);

    // Precompute rank-rotated remote peer push pointers (skip self: kept locally).
    uint8_t* push_ptrs[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        push_ptrs[step]    = epoch.slot_ptr(dst, r);
    }

    // Single base + stride replaces W per-peer poll pointers (frees 2*(W-1) registers).
    uint8_t*       poll_base = epoch.slot_ptr(r, 0u);
    const uint64_t slot_vecs = epoch.slot_vecs();
    const uint4    zero_vec  = make_uint4(0u, 0u, 0u, 0u);

    if (num_vecs <= num_threads) {
        // Fast single-vector-per-thread path (all decode & small-batch shapes):
        // keeps self vector in registers (saves 1/W push, poll, and clear traffic).
        if (global_tid < num_vecs) {
            const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, global_tid));
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                ptx::st_relaxed_sys_16B(self_vec, push_ptrs[step], global_tid);
            }

            uint4 vecs[kWorldSize];
            do {
                bool has_zero = false;
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        vecs[i] = ptx::ld_relaxed_sys_16B(poll_base, i * slot_vecs + global_tid);
                    }
                }
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        has_zero |= Trait::has_pos_zero(vecs[i]);
                    }
                }
                if (!has_zero) {
                    break;
                }
            } while (true);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i == r) {
                    vecs[i] = self_vec;
                }
            }
            const uint4 out_vec = Trait::reduce_fp32<kWorldSize>(vecs);
            ptx::st_global_16B(out_vec, params.output, global_tid);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i != r) {
                    ptx::st_relaxed_sys_16B(zero_vec, poll_base, i * slot_vecs + global_tid);
                }
            }
        }
    } else {
        // Multi-vector loop: push all vectors first to maximize NVLink pipelining.
        for (uint32_t vid = global_tid; vid < num_vecs; vid += num_threads) {
            const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                ptx::st_relaxed_sys_16B(self_vec, push_ptrs[step], vid);
            }
        }

        for (uint32_t vid = global_tid; vid < num_vecs; vid += num_threads) {
            const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            uint4       vecs[kWorldSize];
            do {
                bool has_zero = false;
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        vecs[i] = ptx::ld_relaxed_sys_16B(poll_base, i * slot_vecs + vid);
                    }
                }
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        has_zero |= Trait::has_pos_zero(vecs[i]);
                    }
                }
                if (!has_zero) {
                    break;
                }
            } while (true);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i == r) {
                    vecs[i] = self_vec;
                }
            }
            const uint4 out_vec = Trait::reduce_fp32<kWorldSize>(vecs);
            ptx::st_global_16B(out_vec, params.output, vid);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i != r) {
                    ptx::st_relaxed_sys_16B(zero_vec, poll_base, i * slot_vecs + vid);
                }
            }
        }
    }

    __syncthreads();
    epoch.commit();
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

// ============================================================================
// Kernel 2: 2-Shot Triple-Buffered Lamport Push AllReduce
// ============================================================================
//
// Each rank c owns chunk c of size chunk_vecs = ceil(num_vecs / W).
// Within slot (dst, src) of the current triple-buffered phase:
//   [0, chunk_vecs)              receives src's partial of dst's chunk (RS)
//   [chunk_vecs, 2 * chunk_vecs) receives src's reduced chunk src (AG)
// Safe for in-place (input == output) because every chunk is read before
// written by the exact same thread.

template<typename T, uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void nvlink_allreduce_2shot_push_kernel(
    const __grid_constant__ AllReducePushParams<kWorldSize> params) {
    using Trait = TypeTrait<T>;

    constexpr uint32_t kFan        = kWorldSize - 1u;
    const uint32_t     r           = params.rank;
    const uint32_t     num_vecs    = params.num_vecs;
    const uint32_t     chunk_vecs  = div_ceil_u32(num_vecs, kWorldSize);
    const auto         get_len     = [&](uint32_t c) -> uint32_t {
        const uint32_t start = c * chunk_vecs;
        return (start < num_vecs) ? min(chunk_vecs, num_vecs - start) : 0u;
    };

    const uint32_t num_threads  = blockDim.x * gridDim.x;
    const uint32_t num_warps    = num_threads / kWarpSize;
    const uint32_t warp_in_cta  = threadIdx.x / kWarpSize;
    const uint32_t lane_id      = threadIdx.x % kWarpSize;
    const uint32_t global_warp  = blockIdx.x + gridDim.x * warp_in_cta;
    const uint32_t global_tid   = global_warp * kWarpSize + lane_id;

    // Assign warps evenly across all kWorldSize - 1 peers in rank-rotated order.
    const uint32_t peer_slot    = global_warp % kFan;
    const uint32_t peer         = (r + 1u + peer_slot) % kWorldSize;
    const uint32_t group_warps  = num_warps / kFan + (peer_slot < (num_warps % kFan) ? 1u : 0u);
    const uint32_t group_tid    = (global_warp / kFan) * kWarpSize + lane_id;
    const uint32_t group_stride = group_warps * kWarpSize;
    const uint32_t peer_len     = get_len(peer);

    ptx::pdl_wait_primary<kUsePDL>();
    const PushEpochTriple<kWorldSize> epoch(params.ws);

    // Stage 1 (Reduce-Scatter Push): push my partial of peer's chunk to peer.
    {
        uint8_t*       push_ptr = epoch.slot_ptr(/*dst=*/peer, /*src=*/r);
        const uint64_t in_base  = static_cast<uint64_t>(peer) * chunk_vecs;
        for (uint32_t j = group_tid; j < peer_len; j += group_stride) {
            const uint4 v = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, in_base + j));
            ptx::st_relaxed_sys_16B(v, push_ptr, j);
        }
    }

    const uint4    zero_vec  = make_uint4(0u, 0u, 0u, 0u);
    uint8_t*       poll_base = epoch.slot_ptr(/*dst=*/r, /*src=*/0u);
    const uint64_t slot_vecs = epoch.slot_vecs();

    // Stage 2 (Owner Poll + Reduce + Broadcast Push + Clear Stage-1 slots).
    const uint32_t my_len  = get_len(r);
    const uint64_t my_base = static_cast<uint64_t>(r) * chunk_vecs;
    for (uint32_t j = global_tid; j < my_len; j += num_threads) {
        const uint4 self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, my_base + j));
        uint4       vecs[kWorldSize];
        do {
            bool has_zero = false;
#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i != r) {
                    vecs[i] = ptx::ld_relaxed_sys_16B(poll_base, i * slot_vecs + j);
                }
            }
#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i != r) {
                    has_zero |= Trait::has_pos_zero(vecs[i]);
                }
            }
            if (!has_zero) {
                break;
            }
        } while (true);

#pragma unroll
        for (uint32_t i = 0u; i < kWorldSize; ++i) {
            if (i == r) {
                vecs[i] = self_vec;
            }
        }
        // Remap +0.0 before both remote broadcast and local store so every rank holds identical bits.
        const uint4 out_vec = Trait::clear_pos_zero(Trait::reduce_fp32<kWorldSize>(vecs));
#pragma unroll
        for (uint32_t step = 0u; step < kFan; ++step) {
            const uint32_t dst = (r + 1u + step) % kWorldSize;
            ptx::st_relaxed_sys_16B(out_vec, epoch.slot_ptr(dst, r), static_cast<uint64_t>(chunk_vecs) + j);
        }
        ptx::st_global_16B(out_vec, params.output, my_base + j);
#pragma unroll
        for (uint32_t i = 0u; i < kWorldSize; ++i) {
            if (i != r) {
                ptx::st_relaxed_sys_16B(zero_vec, poll_base, i * slot_vecs + j);
            }
        }
    }
    __syncthreads();

    // Stage 3 (All-Gather Poll + Store + Clear Stage-2 slots).
    {
        uint8_t*       poll_ptr = epoch.slot_ptr(/*dst=*/r, /*src=*/peer);
        const uint64_t out_base = static_cast<uint64_t>(peer) * chunk_vecs;
        for (uint32_t j = group_tid; j < peer_len; j += group_stride) {
            const uint64_t slot_vid = static_cast<uint64_t>(chunk_vecs) + j;
            uint4          v;
            do {
                v = ptx::ld_relaxed_sys_16B(poll_ptr, slot_vid);
            } while (Trait::has_pos_zero(v));
            ptx::st_global_16B(v, params.output, out_base + j);
            ptx::st_relaxed_sys_16B(zero_vec, poll_ptr, slot_vid);
        }
    }

    __syncthreads();
    epoch.commit();
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

// ============================================================================
// Kernel 3a: Bit-Exact Multi-Dtype Push-AllGather (Uniform or Variable Offsets)
// ============================================================================

template<uint32_t kWorldSize>
struct PushAgBytesParams {
    std::array<uint8_t*, kWorldSize>   ag_bufs;        // each rank's 2 * ag_slot_bytes buffer
    std::array<Semaphore*, kWorldSize> sems;           // each rank's kMaxAgBlocks flag banks
    EpochCounter*                      epoch_counter;  // rank-local AG epoch counter
    const uint8_t*                     input;
    uint8_t*                           output;
    uint64_t                           ag_slot_bytes;
    uint32_t                           rank;
    uint32_t                           dst_offsets[kWorldSize + 1u];  // byte offsets in output
    uint32_t                           slot_offsets[kWorldSize];      // 16B-aligned offsets in ag_buf[slot]
};

// Kernel 3a-fast: Zero-barrier Self-Tagged Atomic-64B 1-Hop Push-AllGather
// (used automatically for small 16B-aligned payloads fitting in kTaggedAgReserveBytes).
// Packs each 32-bit payload word with the monotonic 32-bit tag (epoch + 1) into a
// naturally aligned 64-bit word (single-copy atomic under PTX .relaxed.sys).
// Eliminates fence.release.sys, cross-GPU barrier round-trip, and slot zero-clearing.
template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_push_allgather_bytes_tagged_kernel(
    const __grid_constant__ PushAgBytesParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t num_threads = gridDim.x * blockDim.x;
    const uint32_t warp_in_cta = threadIdx.x / kWarpSize;
    const uint32_t lane_id     = threadIdx.x % kWarpSize;
    const uint32_t global_tid  = (blockIdx.x + gridDim.x * warp_in_cta) * kWarpSize + lane_id;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch          = params.epoch_counter->load();
    const uint32_t tag            = epoch + 1u;
    const uint64_t tag_hi         = static_cast<uint64_t>(tag) << 32;
    const uint64_t slot_byte_off  = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes;
    const uint64_t tagged_reserve = static_cast<uint64_t>(kTaggedAgReserveBytes);
    const uint64_t tagged_off     = slot_byte_off + (params.ag_slot_bytes - tagged_reserve);

    const uint32_t my_dst_off     = params.dst_offsets[r];
    const uint32_t my_vecs        = (params.dst_offsets[r + 1u] - my_dst_off) >> 4;
    const uint32_t my_slot_off    = params.slot_offsets[r];
    const uint8_t* in_ptr         = params.input;
    uint8_t*       self_out       = params.output + my_dst_off;
    const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
    const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;
    const bool     need_self_copy = (self_out != in_ptr);

    uint64_t* peer_dst[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        peer_dst[step]     = reinterpret_cast<uint64_t*>(params.ag_bufs[dst] + tagged_off + my_slot_off);
    }

    // Step 1: Push tagged 64-bit entries to all remote peers + copy directly to self_out.
    for (uint32_t j = global_tid; j < my_vecs; j += num_threads) {
        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (need_self_copy) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
        const uint64_t w0  = tag_hi | static_cast<uint64_t>(v.x);
        const uint64_t w1  = tag_hi | static_cast<uint64_t>(v.y);
        const uint64_t w2  = tag_hi | static_cast<uint64_t>(v.z);
        const uint64_t w3  = tag_hi | static_cast<uint64_t>(v.w);
        const uint64_t idx = static_cast<uint64_t>(j) << 2;
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            uint64_t* dst = peer_dst[step] + idx;
            ptx::st_relaxed_sys_u64(dst + 0u, w0);
            ptx::st_relaxed_sys_u64(dst + 1u, w1);
            ptx::st_relaxed_sys_u64(dst + 2u, w2);
            ptx::st_relaxed_sys_u64(dst + 3u, w3);
        }
    }

    // Step 2: Poll local tagged slots directly (zero barrier, zero fence) and unpack to output.
    const uint8_t* my_tagged_slot = params.ag_bufs[r] + tagged_off;
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t  src         = (r + 1u + step) % kWorldSize;
        const uint32_t  src_dst_off = params.dst_offsets[src];
        const uint32_t  src_vecs    = (params.dst_offsets[src + 1u] - src_dst_off) >> 4;
        const uint64_t* src_slot    = reinterpret_cast<const uint64_t*>(my_tagged_slot + params.slot_offsets[src]);
        uint8_t*        dst_out_ptr = params.output + src_dst_off;
        const bool      dst_aligned = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;

        for (uint32_t j = global_tid; j < src_vecs; j += num_threads) {
            const uint64_t* p = src_slot + (static_cast<uint64_t>(j) << 2);
            uint64_t        w0, w1, w2, w3;
            do {
                w0 = ptx::ld_relaxed_sys_u64(p + 0u);
                w1 = ptx::ld_relaxed_sys_u64(p + 1u);
                w2 = ptx::ld_relaxed_sys_u64(p + 2u);
                w3 = ptx::ld_relaxed_sys_u64(p + 3u);
            } while ((static_cast<uint32_t>(w0 >> 32) != tag) | (static_cast<uint32_t>(w1 >> 32) != tag)
                     | (static_cast<uint32_t>(w2 >> 32) != tag) | (static_cast<uint32_t>(w3 >> 32) != tag));
            const uint4 out_v = make_uint4(static_cast<uint32_t>(w0),
                                           static_cast<uint32_t>(w1),
                                           static_cast<uint32_t>(w2),
                                           static_cast<uint32_t>(w3));
            store_16B_unaligned_safe(out_v, dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        params.epoch_counter->commit(blockIdx.x, gridDim.x);
    }
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void nvlink_push_allgather_bytes_kernel(
    const __grid_constant__ PushAgBytesParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t tid         = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t num_threads = gridDim.x * blockDim.x;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch         = params.epoch_counter->load();
    const uint32_t target_epoch  = epoch + 1u;
    const uint64_t slot_byte_off = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes;

    // Step 1: Push local slice to all remote peers + copy directly to own output slice.
    const uint32_t my_dst_off  = params.dst_offsets[r];
    const uint32_t my_bytes    = params.dst_offsets[r + 1u] - my_dst_off;
    const uint32_t my_vecs     = my_bytes >> 4;
    const uint32_t my_tail     = my_bytes & 15u;
    const uint32_t my_slot_off = params.slot_offsets[r];

    const uint8_t* in_ptr         = params.input;
    uint8_t*       self_out       = params.output + my_dst_off;
    const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
    const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;
    const bool     need_self_copy = (self_out != in_ptr);

    uint8_t* peer_dst[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        peer_dst[step]     = params.ag_bufs[dst] + slot_byte_off + my_slot_off;
    }

    for (uint32_t j = tid; j < my_vecs; j += num_threads) {
        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (need_self_copy) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            ptx::st_relaxed_sys_16B(v, peer_dst[step], j);
        }
    }

    if (my_tail > 0u && blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint64_t tail_off = static_cast<uint64_t>(my_vecs) << 4;
        uint8_t        buf[16]  = {};
        for (uint32_t b = 0u; b < my_tail; ++b) {
            const uint8_t byte_val = in_ptr[tail_off + b];
            buf[b]                 = byte_val;
            if (need_self_copy) {
                self_out[tail_off + b] = byte_val;
            }
        }
        uint4 tv;
        memcpy(&tv, buf, 16u);
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            ptx::st_relaxed_sys_16B(tv, peer_dst[step], my_vecs);
        }
    }

    // Step 2: Zero-atomic per-CTA cross-GPU release/acquire monotonic flag barrier.
    // Exact 1-to-1 CTA ownership: CTA b reads only indices written by CTA b on each peer.
    ag_barrier_rel_acq<kWorldSize>(params.sems, r, blockIdx.x, target_epoch);

    // Step 3: Coalesced local L2-hit read from own AG slot into output for all src != r.
    const uint8_t* my_ag_slot = params.ag_bufs[r] + slot_byte_off;
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t src          = (r + 1u + step) % kWorldSize;
        const uint32_t src_dst_off  = params.dst_offsets[src];
        const uint32_t src_bytes    = params.dst_offsets[src + 1u] - src_dst_off;
        const uint32_t src_vecs     = src_bytes >> 4;
        const uint32_t src_tail     = src_bytes & 15u;
        const uint8_t* src_slot_ptr = my_ag_slot + params.slot_offsets[src];
        uint8_t*       dst_out_ptr  = params.output + src_dst_off;
        const bool     dst_aligned  = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;

        for (uint32_t j = tid; j < src_vecs; j += num_threads) {
            const uint4 v = ptx::ld_relaxed_sys_16B(src_slot_ptr, j);
            store_16B_unaligned_safe(v, dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }

        if (src_tail > 0u && blockIdx.x == 0u && threadIdx.x == 0u) {
            const uint4    tv = ptx::ld_relaxed_sys_16B(src_slot_ptr, src_vecs);
            uint8_t        buf[16];
            memcpy(buf, &tv, 16u);
            const uint64_t tail_off = static_cast<uint64_t>(src_vecs) << 4;
            for (uint32_t b = 0u; b < src_tail; ++b) {
                dst_out_ptr[tail_off + b] = buf[b];
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        params.epoch_counter->commit(blockIdx.x, gridDim.x);
    }
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

// ============================================================================
// Kernel 3b: Fused Multi-Tensor Pack + Push-AllGather + Unpack (1 Launch!)
// ============================================================================
//
// Flattens all K tensors into one unified 16B vector index space [0, total_vecs)
// across all CTAs so small tensors (scales, probs, indices) execute in parallel
// alongside large tensors with zero CTA imbalance and a single monotonic barrier.

template<uint32_t kWorldSize>
struct PackedAgParams {
    std::array<uint8_t*, kWorldSize>   ag_bufs;
    std::array<Semaphore*, kWorldSize> sems;
    EpochCounter*                      epoch_counter;
    uint64_t                           ag_slot_bytes;
    uint32_t                           rank;
    uint32_t                           num_tensors;
    uint32_t                           total_vecs;       // sum_k floor(in_bytes[k] / 16)
    uint32_t                           rank_slot_bytes;  // sum_k align16(in_bytes[k])
    const uint8_t*                     in_ptrs[kMaxPackedTensors];
    uint8_t*                           out_ptrs[kMaxPackedTensors];
    uint32_t                           in_bytes[kMaxPackedTensors];
    uint32_t                           seg_offsets[kMaxPackedTensors];
    uint32_t                           vec_prefix[kMaxPackedTensors + 1u];  // exclusive prefix of full 16B vecs
    uint8_t                            has_any_tail;
};

// Kernel 3b-fast: Zero-barrier Self-Tagged Atomic-64B 1-Hop Fused Multi-Tensor Push-AllGather.
// Flattens all K tensors (16B-aligned, total_vecs * 32 * W <= kTaggedAgReserveBytes) across
// all SMs with zero fence.release.sys, zero barrier round-trip, and zero slot clearing.
template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_push_allgather_packed_tagged_kernel(
    const __grid_constant__ PackedAgParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t num_threads = gridDim.x * blockDim.x;
    const uint32_t warp_in_cta = threadIdx.x / kWarpSize;
    const uint32_t lane_id     = threadIdx.x % kWarpSize;
    const uint32_t global_tid  = (blockIdx.x + gridDim.x * warp_in_cta) * kWarpSize + lane_id;
    const uint32_t num_tensors = params.num_tensors;
    const uint32_t total_vecs  = params.total_vecs;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch            = params.epoch_counter->load();
    const uint32_t tag              = epoch + 1u;
    const uint64_t tag_hi           = static_cast<uint64_t>(tag) << 32;
    const uint64_t slot_byte_off    = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes;
    const uint64_t tagged_reserve   = static_cast<uint64_t>(kTaggedAgReserveBytes);
    const uint64_t tagged_off       = slot_byte_off + (params.ag_slot_bytes - tagged_reserve);
    const uint64_t rank_tagged_u64s = static_cast<uint64_t>(total_vecs) << 2;

    uint64_t* peer_rank_base[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst   = (r + 1u + step) % kWorldSize;
        peer_rank_base[step] =
            reinterpret_cast<uint64_t*>(params.ag_bufs[dst] + tagged_off) + static_cast<uint64_t>(r) * rank_tagged_u64s;
    }

    const uint64_t* my_tagged_base = reinterpret_cast<const uint64_t*>(params.ag_bufs[r] + tagged_off);

    for (uint32_t gv = global_tid; gv < total_vecs; gv += num_threads) {
        uint32_t k = 0u;
        while (k + 1u < num_tensors && gv >= params.vec_prefix[k + 1u]) {
            ++k;
        }
        const uint32_t j              = gv - params.vec_prefix[k];
        const uint8_t* in_ptr         = params.in_ptrs[k];
        const uint32_t bytes_k        = params.in_bytes[k];
        uint8_t*       out_k          = params.out_ptrs[k];
        uint8_t*       self_out       = out_k + static_cast<uint64_t>(r) * bytes_k;
        const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
        const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;

        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (self_out != in_ptr) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
        const uint64_t w0  = tag_hi | static_cast<uint64_t>(v.x);
        const uint64_t w1  = tag_hi | static_cast<uint64_t>(v.y);
        const uint64_t w2  = tag_hi | static_cast<uint64_t>(v.z);
        const uint64_t w3  = tag_hi | static_cast<uint64_t>(v.w);
        const uint64_t idx = static_cast<uint64_t>(gv) << 2;
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            uint64_t* dst = peer_rank_base[step] + idx;
            ptx::st_relaxed_sys_u64(dst + 0u, w0);
            ptx::st_relaxed_sys_u64(dst + 1u, w1);
            ptx::st_relaxed_sys_u64(dst + 2u, w2);
            ptx::st_relaxed_sys_u64(dst + 3u, w3);
        }

        // Poll each peer's tagged entry as it lands in local L2 and write straight to out_k.
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t  src         = (r + 1u + step) % kWorldSize;
            const uint64_t* p           = my_tagged_base + static_cast<uint64_t>(src) * rank_tagged_u64s + idx;
            uint8_t*        dst_out_ptr = out_k + static_cast<uint64_t>(src) * bytes_k;
            const bool      dst_aligned = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;
            uint64_t        r0, r1, r2, r3;
            do {
                r0 = ptx::ld_relaxed_sys_u64(p + 0u);
                r1 = ptx::ld_relaxed_sys_u64(p + 1u);
                r2 = ptx::ld_relaxed_sys_u64(p + 2u);
                r3 = ptx::ld_relaxed_sys_u64(p + 3u);
            } while ((static_cast<uint32_t>(r0 >> 32) != tag) | (static_cast<uint32_t>(r1 >> 32) != tag)
                     | (static_cast<uint32_t>(r2 >> 32) != tag) | (static_cast<uint32_t>(r3 >> 32) != tag));
            const uint4 out_v = make_uint4(static_cast<uint32_t>(r0),
                                           static_cast<uint32_t>(r1),
                                           static_cast<uint32_t>(r2),
                                           static_cast<uint32_t>(r3));
            store_16B_unaligned_safe(out_v, dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        params.epoch_counter->commit(blockIdx.x, gridDim.x);
    }
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

template<uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(512, 1) void nvlink_push_allgather_packed_kernel(
    const __grid_constant__ PackedAgParams<kWorldSize> params) {
    const uint32_t r           = params.rank;
    const uint32_t tid         = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t num_threads = gridDim.x * blockDim.x;
    const uint32_t num_tensors = params.num_tensors;
    const uint32_t total_vecs  = params.total_vecs;

    ptx::pdl_wait_primary<kUsePDL>();
    const uint32_t epoch         = params.epoch_counter->load();
    const uint32_t target_epoch  = epoch + 1u;
    const uint64_t slot_byte_off = static_cast<uint64_t>(epoch & 1u) * params.ag_slot_bytes;
    const uint64_t my_rank_off   = static_cast<uint64_t>(r) * params.rank_slot_bytes;

    uint8_t* peer_rank_base[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst   = (r + 1u + step) % kWorldSize;
        peer_rank_base[step] = params.ag_bufs[dst] + slot_byte_off + my_rank_off;
    }

    // Step 1: Flattened pack + push + direct self-copy across ALL K tensors simultaneously.
    for (uint32_t gv = tid; gv < total_vecs; gv += num_threads) {
        uint32_t k = 0u;
        while (k + 1u < num_tensors && gv >= params.vec_prefix[k + 1u]) {
            ++k;
        }
        const uint32_t j              = gv - params.vec_prefix[k];
        const uint8_t* in_ptr         = params.in_ptrs[k];
        const uint32_t bytes_k        = params.in_bytes[k];
        const uint32_t seg_off        = params.seg_offsets[k];
        uint8_t*       self_out       = params.out_ptrs[k] + static_cast<uint64_t>(r) * bytes_k;
        const bool     in_aligned16   = (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0u;
        const bool     self_aligned16 = (reinterpret_cast<uintptr_t>(self_out) & 15u) == 0u;

        const uint4 v = load_16B_unaligned_safe(in_ptr + (static_cast<uint64_t>(j) << 4), in_aligned16);
        if (self_out != in_ptr) {
            store_16B_unaligned_safe(v, self_out + (static_cast<uint64_t>(j) << 4), self_aligned16);
        }
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            ptx::st_relaxed_sys_16B(v, peer_rank_base[step] + seg_off, j);
        }
    }

    if (params.has_any_tail && blockIdx.x == 0u && threadIdx.x == 0u) {
        for (uint32_t k = 0u; k < num_tensors; ++k) {
            const uint32_t bytes_k = params.in_bytes[k];
            const uint32_t tail_k  = bytes_k & 15u;
            if (tail_k == 0u) {
                continue;
            }
            const uint32_t vecs_k   = bytes_k >> 4;
            const uint64_t tail_off = static_cast<uint64_t>(vecs_k) << 4;
            const uint8_t* in_ptr   = params.in_ptrs[k];
            uint8_t*       self_out = params.out_ptrs[k] + static_cast<uint64_t>(r) * bytes_k;
            const uint32_t seg_off  = params.seg_offsets[k];
            uint8_t        buf[16]  = {};
            for (uint32_t b = 0u; b < tail_k; ++b) {
                const uint8_t byte_val = in_ptr[tail_off + b];
                buf[b]                 = byte_val;
                if (self_out != in_ptr) {
                    self_out[tail_off + b] = byte_val;
                }
            }
            uint4 tv;
            memcpy(&tv, buf, 16u);
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                ptx::st_relaxed_sys_16B(tv, peer_rank_base[step] + seg_off, vecs_k);
            }
        }
    }

    // Step 2: ONE zero-atomic per-CTA monotonic barrier for all K tensors combined.
    ag_barrier_rel_acq<kWorldSize>(params.sems, r, blockIdx.x, target_epoch);

    // Step 3: Flattened unpack directly from local L2-hot AG slot into contiguous out_ptrs[k].
    // Pipeline all (W - 1) loads before stores to hide L2 latency.
    const uint8_t* my_ag_slot = params.ag_bufs[r] + slot_byte_off;
    for (uint32_t gv = tid; gv < total_vecs; gv += num_threads) {
        uint32_t k = 0u;
        while (k + 1u < num_tensors && gv >= params.vec_prefix[k + 1u]) {
            ++k;
        }
        const uint32_t j       = gv - params.vec_prefix[k];
        const uint32_t bytes_k = params.in_bytes[k];
        const uint32_t seg_off = params.seg_offsets[k];
        uint8_t*       out_k   = params.out_ptrs[k];

        uint4 loaded[kWorldSize - 1u];
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t src          = (r + 1u + step) % kWorldSize;
            const uint8_t* src_slot_ptr = my_ag_slot + static_cast<uint64_t>(src) * params.rank_slot_bytes + seg_off;
            loaded[step]                = ptx::ld_relaxed_sys_16B(src_slot_ptr, j);
        }
#pragma unroll
        for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
            const uint32_t src         = (r + 1u + step) % kWorldSize;
            uint8_t*       dst_out_ptr = out_k + static_cast<uint64_t>(src) * bytes_k;
            const bool     dst_aligned = (reinterpret_cast<uintptr_t>(dst_out_ptr) & 15u) == 0u;
            store_16B_unaligned_safe(loaded[step], dst_out_ptr + (static_cast<uint64_t>(j) << 4), dst_aligned);
        }
    }

    if (params.has_any_tail && blockIdx.x == 0u && threadIdx.x == 0u) {
        for (uint32_t k = 0u; k < num_tensors; ++k) {
            const uint32_t bytes_k = params.in_bytes[k];
            const uint32_t tail_k  = bytes_k & 15u;
            if (tail_k == 0u) {
                continue;
            }
            const uint32_t vecs_k   = bytes_k >> 4;
            const uint64_t tail_off = static_cast<uint64_t>(vecs_k) << 4;
            const uint32_t seg_off  = params.seg_offsets[k];
            uint8_t*       out_k    = params.out_ptrs[k];
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                const uint32_t src          = (r + 1u + step) % kWorldSize;
                const uint8_t* src_slot_ptr = my_ag_slot + static_cast<uint64_t>(src) * params.rank_slot_bytes + seg_off;
                uint8_t*       dst_out_ptr  = out_k + static_cast<uint64_t>(src) * bytes_k;
                const uint4    tv           = ptx::ld_relaxed_sys_16B(src_slot_ptr, vecs_k);
                uint8_t        buf[16];
                memcpy(buf, &tv, 16u);
                for (uint32_t b = 0u; b < tail_k; ++b) {
                    dst_out_ptr[tail_off + b] = buf[b];
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        params.epoch_counter->commit(blockIdx.x, gridDim.x);
    }
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

// ============================================================================
// Kernel 4: Fused 1-Shot Lamport Push AllReduce [+ Residual Add] + RMSNorm
// ============================================================================

template<uint32_t kWorldSize>
struct AllReduceRmsNormParams {
    const void* __restrict__  input;
    const void* __restrict__  residual;      // nullable
    const void* __restrict__  weight;
    void* __restrict__        norm_out;
    void* __restrict__        residual_out;  // nullable; may alias residual
    float                     eps;
    float                     weight_offset;
    uint32_t                  num_tokens;
    uint32_t                  hidden_size;
    uint32_t                  row_vecs;
    uint32_t                  rank;
    PushWorkSpace<kWorldSize> ws;
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template<typename T, uint32_t kWorldSize, bool kHasResidual, bool kSingleVecPerThread, bool kUsePDL>
__global__ __launch_bounds__(1024, 1) void nvlink_allreduce_residual_rmsnorm_kernel(
    const __grid_constant__ AllReduceRmsNormParams<kWorldSize> params) {
    using Trait = TypeTrait<T>;
    constexpr uint32_t kElemsPerVec = Trait::kElemsPerVec;

    const uint32_t r        = params.rank;
    const uint32_t row      = blockIdx.x;
    const uint32_t tx       = threadIdx.x;
    const uint32_t row_vecs = params.row_vecs;
    const uint32_t lane     = tx & (kWarpSize - 1u);
    const uint32_t warp     = tx / kWarpSize;
    const uint32_t n_warps  = blockDim.x / kWarpSize;

    ptx::pdl_wait_primary<kUsePDL>();
    const PushEpochTriple<kWorldSize> epoch(params.ws);

    uint8_t* push_ptrs[kWorldSize - 1u];
#pragma unroll
    for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
        const uint32_t dst = (r + 1u + step) % kWorldSize;
        push_ptrs[step]    = epoch.slot_ptr(dst, r);
    }

    uint8_t*       poll_base = epoch.slot_ptr(r, 0u);
    const uint64_t slot_vecs = epoch.slot_vecs();
    const uint4    zero_vec  = make_uint4(0u, 0u, 0u, 0u);
    const uint64_t row_base  = static_cast<uint64_t>(row) * row_vecs;

    __shared__ float smem_sq[32];
    __shared__ float smem_inv_rms;

    float sq_sum = 0.0f;

    if constexpr (kSingleVecPerThread) {
        // Fast single-pass register-resident path (covers all hidden_size <= 8192 bf16/fp16).
        float vals[kElemsPerVec];
        if (tx < row_vecs) {
            const uint64_t vid      = row_base + tx;
            const uint4    self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                ptx::st_relaxed_sys_16B(self_vec, push_ptrs[step], vid);
            }

            uint4 vecs[kWorldSize];
            do {
                bool has_zero = false;
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        vecs[i] = ptx::ld_relaxed_sys_16B(poll_base, i * slot_vecs + vid);
                    }
                }
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        has_zero |= Trait::has_pos_zero(vecs[i]);
                    }
                }
                if (!has_zero) {
                    break;
                }
            } while (true);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i == r) {
                    vecs[i] = self_vec;
                }
            }
            uint4 val_vec = Trait::reduce_fp32<kWorldSize>(vecs);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i != r) {
                    ptx::st_relaxed_sys_16B(zero_vec, poll_base, i * slot_vecs + vid);
                }
            }

            if constexpr (kHasResidual) {
                const uint4 res_vec = ptx::ld_global_16B(params.residual, vid);
                val_vec             = Trait::add_vec(val_vec, res_vec);
                if (params.residual_out != nullptr) {
                    ptx::st_global_16B(val_vec, params.residual_out, vid);
                }
            }

            Trait::unpack_fp32(val_vec, vals);
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerVec; ++j) {
                sq_sum = fmaf(vals[j], vals[j], sq_sum);
            }
        }

        // Unconditional block-wide reduction (zero divergent __syncthreads).
        sq_sum = warp_reduce_sum(sq_sum);
        if (lane == 0u) {
            smem_sq[warp] = sq_sum;
        }
        __syncthreads();
        if (warp == 0u) {
            float block_sq = (lane < n_warps) ? smem_sq[lane] : 0.0f;
            block_sq       = warp_reduce_sum(block_sq);
            if (lane == 0u) {
                smem_inv_rms = rsqrtf(block_sq / static_cast<float>(params.hidden_size) + params.eps);
            }
        }
        __syncthreads();

        const float inv_rms = smem_inv_rms;
        if (tx < row_vecs) {
            const uint64_t vid     = row_base + tx;
            const uint4    w_vec   = ptx::ld_global_16B(params.weight, tx);
            const uint4    out_vec = Trait::pack_rmsnorm(vals, w_vec, inv_rms, params.weight_offset);
            ptx::st_global_16B(out_vec, params.norm_out, vid);
        }
    } else {
        // Generic multi-vector path for arbitrarily wide hidden_size (> 8192 bf16/fp16).
        for (uint32_t hvec = tx; hvec < row_vecs; hvec += blockDim.x) {
            const uint64_t vid      = row_base + hvec;
            const uint4    self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
#pragma unroll
            for (uint32_t step = 0u; step < kWorldSize - 1u; ++step) {
                ptx::st_relaxed_sys_16B(self_vec, push_ptrs[step], vid);
            }
        }

        for (uint32_t hvec = tx; hvec < row_vecs; hvec += blockDim.x) {
            const uint64_t vid      = row_base + hvec;
            const uint4    self_vec = Trait::clear_pos_zero(ptx::ld_global_16B(params.input, vid));
            uint4          vecs[kWorldSize];
            do {
                bool has_zero = false;
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        vecs[i] = ptx::ld_relaxed_sys_16B(poll_base, i * slot_vecs + vid);
                    }
                }
#pragma unroll
                for (uint32_t i = 0u; i < kWorldSize; ++i) {
                    if (i != r) {
                        has_zero |= Trait::has_pos_zero(vecs[i]);
                    }
                }
                if (!has_zero) {
                    break;
                }
            } while (true);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i == r) {
                    vecs[i] = self_vec;
                }
            }
            uint4 val_vec = Trait::reduce_fp32<kWorldSize>(vecs);

#pragma unroll
            for (uint32_t i = 0u; i < kWorldSize; ++i) {
                if (i != r) {
                    ptx::st_relaxed_sys_16B(zero_vec, poll_base, i * slot_vecs + vid);
                }
            }

            if constexpr (kHasResidual) {
                const uint4 res_vec = ptx::ld_global_16B(params.residual, vid);
                val_vec             = Trait::add_vec(val_vec, res_vec);
                if (params.residual_out != nullptr) {
                    ptx::st_global_16B(val_vec, params.residual_out, vid);
                }
            }
            // Stage in norm_out (hits L2 on pass 2).
            ptx::st_global_16B(val_vec, params.norm_out, vid);

            float vals[kElemsPerVec];
            Trait::unpack_fp32(val_vec, vals);
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerVec; ++j) {
                sq_sum = fmaf(vals[j], vals[j], sq_sum);
            }
        }

        sq_sum = warp_reduce_sum(sq_sum);
        if (lane == 0u) {
            smem_sq[warp] = sq_sum;
        }
        __syncthreads();
        if (warp == 0u) {
            float block_sq = (lane < n_warps) ? smem_sq[lane] : 0.0f;
            block_sq       = warp_reduce_sum(block_sq);
            if (lane == 0u) {
                smem_inv_rms = rsqrtf(block_sq / static_cast<float>(params.hidden_size) + params.eps);
            }
        }
        __syncthreads();

        const float inv_rms = smem_inv_rms;
        for (uint32_t hvec = tx; hvec < row_vecs; hvec += blockDim.x) {
            const uint64_t vid     = row_base + hvec;
            const uint4    val_vec = ptx::ld_global_16B(params.norm_out, vid);
            float          vals[kElemsPerVec];
            Trait::unpack_fp32(val_vec, vals);
            const uint4 w_vec   = ptx::ld_global_16B(params.weight, hvec);
            const uint4 out_vec = Trait::pack_rmsnorm(vals, w_vec, inv_rms, params.weight_offset);
            ptx::st_global_16B(out_vec, params.norm_out, vid);
        }
    }

    __syncthreads();
    epoch.commit(blockIdx.x, gridDim.x);
    __syncthreads();
    ptx::pdl_trigger_secondary<kUsePDL>();
}

// ============================================================================
// Host Launch & Device Property Helpers
// ============================================================================

struct DeviceInfo {
    uint32_t sm_count = 0u;
    int      cc_major = 0;
};

DeviceInfo get_device_info(int device_id) {
    static constexpr int kMaxCachedDevices = 32;
    static DeviceInfo    cache[kMaxCachedDevices];
    if (device_id >= 0 && device_id < kMaxCachedDevices && cache[device_id].sm_count > 0u) {
        return cache[device_id];
    }
    int sm_count = 0;
    int cc_major = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id) == cudaSuccess,
                "cudaDeviceGetAttribute(MultiProcessorCount) failed");
    TORCH_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_id) == cudaSuccess,
                "cudaDeviceGetAttribute(ComputeCapabilityMajor) failed");
    const DeviceInfo info{static_cast<uint32_t>(sm_count), cc_major};
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
        cache[device_id] = info;
    }
    return info;
}

template<typename KernelFn, typename ParamsT>
void launch_with_optional_pdl(KernelFn       kernel,
                              dim3           grid,
                              dim3           block,
                              cudaStream_t   stream,
                              bool           use_pdl,
                              const ParamsT& params) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (use_pdl) {
        cudaLaunchConfig_t  cfg  = {};
        cudaLaunchAttribute attr = {};
        cfg.gridDim              = grid;
        cfg.blockDim             = block;
        cfg.dynamicSmemBytes     = 0;
        cfg.stream               = stream;
        attr.id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs                                       = &attr;
        cfg.numAttrs                                    = 1;
        const cudaError_t err                           = cudaLaunchKernelEx(&cfg, kernel, params);
        TORCH_CHECK(err == cudaSuccess, "nvlink_comm cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<grid, block, 0, stream>>>(params);
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "nvlink_comm kernel launch failed: ", cudaGetErrorString(err));
}

void choose_1shot_launch(uint32_t num_vecs, uint32_t sm_count, uint32_t& num_blocks, uint32_t& block_size) {
    // Spread small/medium payloads across many SMs for maximum NV18 injection concurrency.
    for (const uint32_t bs : {32u, 64u, 128u, 256u, 512u}) {
        const uint32_t blocks = div_ceil_u32(num_vecs, bs);
        if (blocks <= sm_count) {
            block_size = bs;
            num_blocks = std::max(1u, blocks);
            return;
        }
    }
    block_size = 1024u;
    num_blocks = std::min(sm_count, std::max(1u, div_ceil_u32(num_vecs, block_size)));
}

void choose_2shot_launch(uint32_t  num_vecs,
                         uint32_t  world_size,
                         uint32_t  sm_count,
                         uint32_t& num_blocks,
                         uint32_t& block_size) {
    // 2-shot push assigns warps round-robin to (world_size - 1) peers; guarantee >= (world_size - 1) warps.
    // Cap at 512 threads/CTA to match __launch_bounds__(512, 1) (zero register spills on SM103).
    const uint32_t chunk_vecs = div_ceil_u32(num_vecs, world_size);
    const uint32_t fan        = world_size - 1u;
    num_blocks                = std::min(sm_count, std::max(fan, div_ceil_u32(num_vecs, 256u)));
    uint32_t bs               = 128u;
    for (const uint32_t cand : {128u, 256u, 512u}) {
        bs = cand;
        if (div_ceil_u32(std::max(chunk_vecs, num_vecs / 2u), cand) <= num_blocks) {
            break;
        }
    }
    const uint32_t min_warps_per_block = div_ceil_u32(fan, num_blocks);
    bs                                 = std::max(bs, min_warps_per_block * kWarpSize);
    block_size                         = std::min(bs, 512u);
}

void choose_ag_launch(uint32_t work_vecs, uint32_t sm_count, uint32_t& num_blocks, uint32_t& block_size) {
    // For Barrier-AG (>256KB total), moderate CTA counts minimize fence.release.sys overhead.
    // Must depend ONLY on world-uniform work_vecs and sm_count (same across all ranks).
    const uint32_t cap_blocks = std::min(sm_count, kMaxAgBlocks);
    if (work_vecs <= 2048u) {
        block_size = 128u;
        num_blocks = std::max(1u, std::min(cap_blocks, div_ceil_u32(work_vecs, block_size)));
    } else if (work_vecs <= 8192u) {
        block_size = 256u;
        num_blocks = std::max(1u, std::min(cap_blocks, div_ceil_u32(work_vecs, block_size)));
    } else {
        block_size = 512u;
        num_blocks = std::max(1u, std::min(cap_blocks, div_ceil_u32(work_vecs, block_size)));
    }
}

template<typename Fn>
void dispatch_world_size(int64_t world_size, Fn&& fn) {
    switch (world_size) {
        case 2:
            fn(std::integral_constant<uint32_t, 2u>{});
            break;
        case 4:
            fn(std::integral_constant<uint32_t, 4u>{});
            break;
        case 8:
            fn(std::integral_constant<uint32_t, 8u>{});
            break;
        default:
            TORCH_CHECK(false, "nvlink_comm only supports world_size in {2, 4, 8}, got ", world_size);
    }
}

template<typename Fn>
void dispatch_ar_dtype(at::ScalarType dtype, Fn&& fn) {
    switch (dtype) {
        case at::kBFloat16:
            fn(static_cast<__nv_bfloat16*>(nullptr));
            break;
        case at::kHalf:
            fn(static_cast<__half*>(nullptr));
            break;
        case at::kFloat:
            fn(static_cast<float*>(nullptr));
            break;
        default:
            TORCH_CHECK(false, "nvlink_comm AllReduce only supports bfloat16, float16, float32, got ", dtype);
    }
}

void validate_common_ar_args(const torch::Tensor&        input,
                             const torch::Tensor&        output,
                             const std::vector<int64_t>& peer_ar_ptrs,
                             const torch::Tensor&        ar_epoch_counter,
                             int64_t                     rank,
                             int64_t                     world_size,
                             int64_t                     slot_bytes) {
    TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8,
                "world_size must be in {2, 4, 8}, got ",
                world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "invalid rank ", rank, " for world_size ", world_size);
    TORCH_CHECK(static_cast<int64_t>(peer_ar_ptrs.size()) == world_size,
                "peer_ar_ptrs size mismatch: ",
                peer_ar_ptrs.size(),
                " vs ",
                world_size);
    TORCH_CHECK(input.is_cuda() && output.is_cuda() && ar_epoch_counter.is_cuda(),
                "input, output, and ar_epoch_counter must be CUDA tensors");
    TORCH_CHECK(input.device() == output.device() && input.device() == ar_epoch_counter.device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous(), "input and output must be contiguous");
    TORCH_CHECK(input.scalar_type() == output.scalar_type(), "input and output dtypes must match");
    TORCH_CHECK(input.numel() == output.numel(), "input and output numel must match");
    TORCH_CHECK(ar_epoch_counter.scalar_type() == at::kLong && ar_epoch_counter.numel() >= 1
                    && ar_epoch_counter.is_contiguous(),
                "ar_epoch_counter must be a contiguous CUDA int64 tensor with >= 1 element");
    TORCH_CHECK(slot_bytes > 0 && (slot_bytes % 16) == 0, "slot_bytes must be positive and 16B aligned");
    const int64_t nbytes = input.numel() * input.element_size();
    TORCH_CHECK((nbytes % 16) == 0, "AllReduce payload nbytes must be a multiple of 16, got ", nbytes);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0
                    && (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16) == 0,
                "AllReduce input and output data_ptr must be 16-byte aligned");
}

}  // namespace

// ============================================================================
// Public C++ Entry Points
// ============================================================================

void nvlink_allreduce_1shot_push(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ar_ptrs,
                                 const torch::Tensor&        ar_epoch_counter,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     slot_bytes) {
    validate_common_ar_args(input, output, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
    const int64_t nbytes = input.numel() * input.element_size();
    if (nbytes == 0) {
        return;
    }
    TORCH_CHECK(nbytes <= slot_bytes,
                "1-shot push AllReduce nbytes (",
                nbytes,
                ") exceeds slot_bytes (",
                slot_bytes,
                ")");
    const int64_t num_vecs_i64 = nbytes / 16;
    TORCH_CHECK(num_vecs_i64 <= std::numeric_limits<uint32_t>::max(), "num_vecs overflow");

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info = get_device_info(input.get_device());
    const bool                 use_pdl  = (dev_info.cc_major >= 9);

    uint32_t num_blocks = 1u;
    uint32_t block_size = 64u;
    choose_1shot_launch(static_cast<uint32_t>(num_vecs_i64), dev_info.sm_count, num_blocks, block_size);

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t kW = decltype(w_tag)::value;
        AllReducePushParams<kW> params{};
        params.input         = input.data_ptr();
        params.output        = output.data_ptr();
        params.num_vecs      = static_cast<uint32_t>(num_vecs_i64);
        params.rank          = static_cast<uint32_t>(rank);
        params.ws.counter    = reinterpret_cast<EpochCounter*>(ar_epoch_counter.data_ptr());
        params.ws.slot_bytes = static_cast<uint64_t>(slot_bytes);
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ws.workspaces[i] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ar_ptrs[i]));
        }

        dispatch_ar_dtype(input.scalar_type(), [&](auto* type_tag) {
            using T = std::remove_pointer_t<decltype(type_tag)>;
            if (use_pdl) {
                launch_with_optional_pdl(nvlink_allreduce_1shot_push_kernel<T, kW, true>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         true,
                                         params);
            } else {
                launch_with_optional_pdl(nvlink_allreduce_1shot_push_kernel<T, kW, false>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         false,
                                         params);
            }
        });
    });
}

void nvlink_allreduce_2shot_push(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ar_ptrs,
                                 const torch::Tensor&        ar_epoch_counter,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     slot_bytes) {
    validate_common_ar_args(input, output, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
    const int64_t nbytes = input.numel() * input.element_size();
    if (nbytes == 0) {
        return;
    }
    const int64_t num_vecs_i64 = nbytes / 16;
    TORCH_CHECK(num_vecs_i64 <= std::numeric_limits<uint32_t>::max(), "num_vecs overflow");
    const int64_t chunk_vecs = (num_vecs_i64 + world_size - 1) / world_size;
    TORCH_CHECK(2 * chunk_vecs * 16 <= slot_bytes,
                "2-shot push AllReduce requires 2 * chunk_bytes (",
                2 * chunk_vecs * 16,
                ") <= slot_bytes (",
                slot_bytes,
                ")");

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info = get_device_info(input.get_device());
    const bool                 use_pdl  = (dev_info.cc_major >= 9);

    uint32_t num_blocks = 1u;
    uint32_t block_size = 128u;
    choose_2shot_launch(static_cast<uint32_t>(num_vecs_i64),
                        static_cast<uint32_t>(world_size),
                        dev_info.sm_count,
                        num_blocks,
                        block_size);

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t kW = decltype(w_tag)::value;
        AllReducePushParams<kW> params{};
        params.input         = input.data_ptr();
        params.output        = output.data_ptr();
        params.num_vecs      = static_cast<uint32_t>(num_vecs_i64);
        params.rank          = static_cast<uint32_t>(rank);
        params.ws.counter    = reinterpret_cast<EpochCounter*>(ar_epoch_counter.data_ptr());
        params.ws.slot_bytes = static_cast<uint64_t>(slot_bytes);
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ws.workspaces[i] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ar_ptrs[i]));
        }

        dispatch_ar_dtype(input.scalar_type(), [&](auto* type_tag) {
            using T = std::remove_pointer_t<decltype(type_tag)>;
            if (use_pdl) {
                launch_with_optional_pdl(nvlink_allreduce_2shot_push_kernel<T, kW, true>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         true,
                                         params);
            } else {
                launch_with_optional_pdl(nvlink_allreduce_2shot_push_kernel<T, kW, false>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         false,
                                         params);
            }
        });
    });
}

void nvlink_push_allgather_bytes(const torch::Tensor&        input,
                                 torch::Tensor&              output,
                                 const std::vector<int64_t>& peer_ag_ptrs,
                                 const std::vector<int64_t>& peer_sem_ptrs,
                                 const torch::Tensor&        ag_epoch_counter,
                                 const std::vector<int64_t>& dst_byte_offsets,
                                 int64_t                     rank,
                                 int64_t                     world_size,
                                 int64_t                     ag_slot_bytes) {
    TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8,
                "world_size must be in {2, 4, 8}, got ",
                world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "invalid rank ", rank);
    TORCH_CHECK(static_cast<int64_t>(peer_ag_ptrs.size()) == world_size
                    && static_cast<int64_t>(peer_sem_ptrs.size()) == world_size,
                "peer pointer count mismatch");
    TORCH_CHECK(input.is_cuda() && output.is_cuda() && ag_epoch_counter.is_cuda(),
                "input, output, and ag_epoch_counter must be CUDA tensors");
    TORCH_CHECK(input.device() == output.device() && input.device() == ag_epoch_counter.device(),
                "all tensors must be on the same CUDA device");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous(), "input and output must be contiguous");
    TORCH_CHECK(ag_epoch_counter.scalar_type() == at::kLong && ag_epoch_counter.numel() >= 1
                    && ag_epoch_counter.is_contiguous(),
                "ag_epoch_counter must be contiguous CUDA int64 [>=1]");

    const int64_t in_nbytes  = input.numel() * input.element_size();
    const int64_t out_nbytes = output.numel() * output.element_size();

    std::array<int64_t, kNvlinkCommMaxWorldSize + 1> offsets{};
    if (dst_byte_offsets.empty()) {
        for (int64_t i = 0; i <= world_size; ++i) {
            offsets[i] = i * in_nbytes;
        }
    } else {
        TORCH_CHECK(static_cast<int64_t>(dst_byte_offsets.size()) == world_size + 1,
                    "dst_byte_offsets must be empty or have length world_size + 1");
        TORCH_CHECK(dst_byte_offsets[0] == 0, "dst_byte_offsets[0] must be 0");
        for (int64_t i = 0; i <= world_size; ++i) {
            offsets[i] = dst_byte_offsets[i];
            if (i > 0) {
                TORCH_CHECK(offsets[i] >= offsets[i - 1], "dst_byte_offsets must be non-decreasing");
            }
        }
    }

    const int64_t total_out_bytes = offsets[world_size];
    if (total_out_bytes == 0) {
        return;
    }
    TORCH_CHECK(offsets[rank + 1] - offsets[rank] == in_nbytes,
                "rank ",
                rank,
                " input nbytes (",
                in_nbytes,
                ") does not match dst_byte_offsets slice (",
                offsets[rank + 1] - offsets[rank],
                ")");
    TORCH_CHECK(out_nbytes >= total_out_bytes,
                "output buffer too small: ",
                out_nbytes,
                " < ",
                total_out_bytes);
    TORCH_CHECK(total_out_bytes <= std::numeric_limits<uint32_t>::max(), "total_out_bytes exceeds uint32");

    std::array<int64_t, kNvlinkCommMaxWorldSize> slot_offs{};
    int64_t                                      slot_cursor   = 0;
    uint32_t                                     max_rank_vecs = 0u;
    bool                                         all_aligned16 = true;
    for (int64_t i = 0; i < world_size; ++i) {
        const int64_t rb = offsets[i + 1] - offsets[i];
        slot_offs[i]     = slot_cursor;
        slot_cursor += align16_i64(rb);
        max_rank_vecs = std::max(max_rank_vecs, static_cast<uint32_t>((rb + 15) / 16));
        if ((rb & 15) != 0) {
            all_aligned16 = false;
        }
    }

    const bool    has_tagged_reserve = (ag_slot_bytes >= 2 * kTaggedAgReserveBytes);
    const int64_t barrier_cap        = has_tagged_reserve ? (ag_slot_bytes - kTaggedAgReserveBytes) : ag_slot_bytes;
    const bool    use_tagged         = has_tagged_reserve && all_aligned16 && (slot_cursor * 2 <= kTaggedAgReserveBytes);

    if (!use_tagged) {
        TORCH_CHECK(slot_cursor <= barrier_cap,
                    "Push-AllGather required aligned slot bytes (",
                    slot_cursor,
                    ") exceeds Barrier-AG capacity (",
                    barrier_cap,
                    ")");
    } else {
        // Tagged layout doubles each 16B vector to 32B (4x tagged uint64).
        for (int64_t i = 0; i < world_size; ++i) {
            slot_offs[i] *= 2;
        }
    }

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info = get_device_info(input.get_device());
    const bool                 use_pdl  = (dev_info.cc_major >= 9);

    uint32_t num_blocks = 1u;
    uint32_t block_size = 64u;
    if (use_tagged) {
        choose_1shot_launch(std::max(1u, max_rank_vecs), dev_info.sm_count, num_blocks, block_size);
    } else {
        choose_ag_launch(max_rank_vecs, dev_info.sm_count, num_blocks, block_size);
    }

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t kW = decltype(w_tag)::value;
        PushAgBytesParams<kW> params{};
        params.epoch_counter = reinterpret_cast<EpochCounter*>(ag_epoch_counter.data_ptr());
        params.input         = reinterpret_cast<const uint8_t*>(input.data_ptr());
        params.output        = reinterpret_cast<uint8_t*>(output.data_ptr());
        params.ag_slot_bytes = static_cast<uint64_t>(ag_slot_bytes);
        params.rank          = static_cast<uint32_t>(rank);
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ag_bufs[i]      = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ag_ptrs[i]));
            params.sems[i]         = reinterpret_cast<Semaphore*>(static_cast<uintptr_t>(peer_sem_ptrs[i]));
            params.dst_offsets[i]  = static_cast<uint32_t>(offsets[i]);
            params.slot_offsets[i] = static_cast<uint32_t>(slot_offs[i]);
        }
        params.dst_offsets[kW] = static_cast<uint32_t>(offsets[kW]);

        if (use_tagged) {
            if (use_pdl) {
                launch_with_optional_pdl(nvlink_push_allgather_bytes_tagged_kernel<kW, true>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         true,
                                         params);
            } else {
                launch_with_optional_pdl(nvlink_push_allgather_bytes_tagged_kernel<kW, false>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         false,
                                         params);
            }
        } else if (use_pdl) {
            launch_with_optional_pdl(nvlink_push_allgather_bytes_kernel<kW, true>,
                                     dim3(num_blocks),
                                     dim3(block_size),
                                     stream,
                                     true,
                                     params);
        } else {
            launch_with_optional_pdl(nvlink_push_allgather_bytes_kernel<kW, false>,
                                     dim3(num_blocks),
                                     dim3(block_size),
                                     stream,
                                     false,
                                     params);
        }
    });
}

void nvlink_push_allgather_packed(const std::vector<torch::Tensor>& inputs,
                                  const std::vector<torch::Tensor>& outputs,
                                  const std::vector<int64_t>&       peer_ag_ptrs,
                                  const std::vector<int64_t>&       peer_sem_ptrs,
                                  const torch::Tensor&              ag_epoch_counter,
                                  int64_t                           rank,
                                  int64_t                           world_size,
                                  int64_t                           ag_slot_bytes) {
    TORCH_CHECK(!inputs.empty() && inputs.size() <= kMaxPackedTensors,
                "inputs must contain 1..",
                kMaxPackedTensors,
                " tensors, got ",
                inputs.size());
    TORCH_CHECK(inputs.size() == outputs.size(), "inputs and outputs length mismatch");
    TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8,
                "world_size must be in {2, 4, 8}, got ",
                world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "invalid rank ", rank);
    TORCH_CHECK(static_cast<int64_t>(peer_ag_ptrs.size()) == world_size
                    && static_cast<int64_t>(peer_sem_ptrs.size()) == world_size,
                "peer pointer count mismatch");
    TORCH_CHECK(ag_epoch_counter.is_cuda() && ag_epoch_counter.scalar_type() == at::kLong
                    && ag_epoch_counter.numel() >= 1 && ag_epoch_counter.is_contiguous(),
                "ag_epoch_counter must be contiguous CUDA int64 [>=1]");

    const auto device          = inputs[0].device();
    int64_t    rank_slot_bytes = 0;
    uint32_t   total_vecs      = 0u;
    uint8_t    has_any_tail    = 0u;
    std::array<uint32_t, kMaxPackedTensors>      bytes_arr{};
    std::array<uint32_t, kMaxPackedTensors>      seg_off_arr{};
    std::array<uint32_t, kMaxPackedTensors + 1u> vec_prefix_arr{};
    vec_prefix_arr[0] = 0u;

    for (size_t k = 0; k < inputs.size(); ++k) {
        const auto& in_t  = inputs[k];
        const auto& out_t = outputs[k];
        TORCH_CHECK(in_t.is_cuda() && out_t.is_cuda() && in_t.device() == device && out_t.device() == device,
                    "all packed tensors must be on the same CUDA device");
        TORCH_CHECK(in_t.is_contiguous() && out_t.is_contiguous(),
                    "all packed input/output tensors must be contiguous");
        const int64_t in_b  = in_t.numel() * in_t.element_size();
        const int64_t out_b = out_t.numel() * out_t.element_size();
        TORCH_CHECK(out_b == in_b * world_size,
                    "output[",
                    k,
                    "] nbytes (",
                    out_b,
                    ") must equal world_size * input[",
                    k,
                    "] nbytes (",
                    in_b * world_size,
                    ")");
        TORCH_CHECK(in_b <= std::numeric_limits<uint32_t>::max(), "tensor nbytes overflow");
        seg_off_arr[k] = static_cast<uint32_t>(rank_slot_bytes);
        bytes_arr[k]   = static_cast<uint32_t>(in_b);
        rank_slot_bytes += align16_i64(in_b);
        total_vecs += static_cast<uint32_t>(in_b >> 4);
        vec_prefix_arr[k + 1] = total_vecs;
        if ((in_b & 15) != 0) {
            has_any_tail = 1u;
        }
    }

    if (rank_slot_bytes == 0) {
        return;
    }
    const bool    has_tagged_reserve = (ag_slot_bytes >= 2 * kTaggedAgReserveBytes);
    const int64_t barrier_cap        = has_tagged_reserve ? (ag_slot_bytes - kTaggedAgReserveBytes) : ag_slot_bytes;
    const int64_t tagged_total_bytes = static_cast<int64_t>(total_vecs) * 32 * world_size;
    const bool    use_tagged =
        has_tagged_reserve && (has_any_tail == 0u) && (total_vecs > 0u) && (tagged_total_bytes <= kTaggedAgReserveBytes);

    if (!use_tagged) {
        TORCH_CHECK(rank_slot_bytes * world_size <= barrier_cap,
                    "Packed Push-AllGather total bytes (",
                    rank_slot_bytes * world_size,
                    ") exceeds Barrier-AG capacity (",
                    barrier_cap,
                    ")");
    }
    TORCH_CHECK(ag_epoch_counter.device() == device, "ag_epoch_counter device mismatch");

    const c10::cuda::CUDAGuard device_guard(device);
    const cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    const DeviceInfo           dev_info = get_device_info(device.index());
    const bool                 use_pdl  = (dev_info.cc_major >= 9);

    uint32_t num_blocks = 1u;
    uint32_t block_size = 64u;
    if (use_tagged) {
        choose_1shot_launch(total_vecs, dev_info.sm_count, num_blocks, block_size);
    } else {
        choose_ag_launch(std::max(1u, total_vecs), dev_info.sm_count, num_blocks, block_size);
    }

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t kW = decltype(w_tag)::value;
        PackedAgParams<kW> params{};
        params.epoch_counter   = reinterpret_cast<EpochCounter*>(ag_epoch_counter.data_ptr());
        params.ag_slot_bytes   = static_cast<uint64_t>(ag_slot_bytes);
        params.rank            = static_cast<uint32_t>(rank);
        params.num_tensors     = static_cast<uint32_t>(inputs.size());
        params.total_vecs      = total_vecs;
        params.rank_slot_bytes = static_cast<uint32_t>(rank_slot_bytes);
        params.has_any_tail    = has_any_tail;
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ag_bufs[i] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ag_ptrs[i]));
            params.sems[i]    = reinterpret_cast<Semaphore*>(static_cast<uintptr_t>(peer_sem_ptrs[i]));
        }
        for (size_t k = 0; k < inputs.size(); ++k) {
            params.in_ptrs[k]     = reinterpret_cast<const uint8_t*>(inputs[k].data_ptr());
            params.out_ptrs[k]    = reinterpret_cast<uint8_t*>(outputs[k].data_ptr());
            params.in_bytes[k]    = bytes_arr[k];
            params.seg_offsets[k] = seg_off_arr[k];
            params.vec_prefix[k]  = vec_prefix_arr[k];
        }
        params.vec_prefix[inputs.size()] = total_vecs;

        if (use_tagged) {
            if (use_pdl) {
                launch_with_optional_pdl(nvlink_push_allgather_packed_tagged_kernel<kW, true>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         true,
                                         params);
            } else {
                launch_with_optional_pdl(nvlink_push_allgather_packed_tagged_kernel<kW, false>,
                                         dim3(num_blocks),
                                         dim3(block_size),
                                         stream,
                                         false,
                                         params);
            }
        } else if (use_pdl) {
            launch_with_optional_pdl(nvlink_push_allgather_packed_kernel<kW, true>,
                                     dim3(num_blocks),
                                     dim3(block_size),
                                     stream,
                                     true,
                                     params);
        } else {
            launch_with_optional_pdl(nvlink_push_allgather_packed_kernel<kW, false>,
                                     dim3(num_blocks),
                                     dim3(block_size),
                                     stream,
                                     false,
                                     params);
        }
    });
}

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
                                       int64_t                             slot_bytes) {
    validate_common_ar_args(input, norm_out, peer_ar_ptrs, ar_epoch_counter, rank, world_size, slot_bytes);
    TORCH_CHECK(input.dim() == 2 && norm_out.dim() == 2, "input and norm_out must be 2D [num_tokens, hidden_size]");
    TORCH_CHECK(input.sizes() == norm_out.sizes(), "input and norm_out shape mismatch");
    TORCH_CHECK(weight.is_cuda() && weight.device() == input.device() && weight.is_contiguous()
                    && weight.scalar_type() == input.scalar_type() && weight.dim() == 1
                    && weight.size(0) == input.size(1),
                "weight must be contiguous 1D [hidden_size] matching input device and dtype");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16) == 0, "weight must be 16B aligned");

    const int64_t num_tokens  = input.size(0);
    const int64_t hidden_size = input.size(1);
    if (num_tokens == 0 || hidden_size == 0) {
        return;
    }
    const int64_t row_bytes = hidden_size * input.element_size();
    TORCH_CHECK((row_bytes % 16) == 0, "hidden_size * sizeof(T) must be a multiple of 16 bytes");
    const int64_t nbytes = num_tokens * row_bytes;
    TORCH_CHECK(nbytes <= slot_bytes,
                "fused AllReduce+RMSNorm nbytes (",
                nbytes,
                ") exceeds slot_bytes (",
                slot_bytes,
                ")");

    const bool  has_residual = residual.has_value();
    const void* res_ptr      = nullptr;
    void*       res_out_ptr  = nullptr;
    if (has_residual) {
        const auto& r_t = residual.value();
        TORCH_CHECK(r_t.is_cuda() && r_t.device() == input.device() && r_t.is_contiguous()
                        && r_t.scalar_type() == input.scalar_type() && r_t.sizes() == input.sizes(),
                    "residual must match input device, dtype, shape, and contiguity");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(r_t.data_ptr()) % 16) == 0, "residual must be 16B aligned");
        res_ptr = r_t.data_ptr();
        if (residual_out.has_value()) {
            const auto& ro_t = residual_out.value();
            TORCH_CHECK(ro_t.is_cuda() && ro_t.device() == input.device() && ro_t.is_contiguous()
                            && ro_t.scalar_type() == input.scalar_type() && ro_t.sizes() == input.sizes(),
                        "residual_out must match input device, dtype, shape, and contiguity");
            TORCH_CHECK((reinterpret_cast<uintptr_t>(ro_t.data_ptr()) % 16) == 0,
                        "residual_out must be 16B aligned");
            res_out_ptr = ro_t.data_ptr();
        }
    }

    const uint32_t row_vecs   = static_cast<uint32_t>(row_bytes / 16);
    const bool     single_vec = (row_vecs <= 1024u);
    const uint32_t block_size =
        single_vec ? std::min(1024u, div_ceil_u32(row_vecs, kWarpSize) * kWarpSize) : 1024u;

    const c10::cuda::CUDAGuard device_guard(input.device());
    const cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    const DeviceInfo           dev_info = get_device_info(input.get_device());
    const bool                 use_pdl  = (dev_info.cc_major >= 9);

    dispatch_world_size(world_size, [&](auto w_tag) {
        constexpr uint32_t kW = decltype(w_tag)::value;
        AllReduceRmsNormParams<kW> params{};
        params.input         = input.data_ptr();
        params.residual      = res_ptr;
        params.weight        = weight.data_ptr();
        params.norm_out      = norm_out.data_ptr();
        params.residual_out  = res_out_ptr;
        params.eps           = static_cast<float>(eps);
        params.weight_offset = static_cast<float>(weight_offset);
        params.num_tokens    = static_cast<uint32_t>(num_tokens);
        params.hidden_size   = static_cast<uint32_t>(hidden_size);
        params.row_vecs      = row_vecs;
        params.rank          = static_cast<uint32_t>(rank);
        params.ws.counter    = reinterpret_cast<EpochCounter*>(ar_epoch_counter.data_ptr());
        params.ws.slot_bytes = static_cast<uint64_t>(slot_bytes);
        for (uint32_t i = 0u; i < kW; ++i) {
            params.ws.workspaces[i] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(peer_ar_ptrs[i]));
        }

        dispatch_ar_dtype(input.scalar_type(), [&](auto* type_tag) {
            using T = std::remove_pointer_t<decltype(type_tag)>;
            auto launch_variant = [&](auto res_tag, auto single_tag) {
                constexpr bool kRes    = decltype(res_tag)::value;
                constexpr bool kSingle = decltype(single_tag)::value;
                if (use_pdl) {
                    launch_with_optional_pdl(
                        nvlink_allreduce_residual_rmsnorm_kernel<T, kW, kRes, kSingle, true>,
                        dim3(static_cast<uint32_t>(num_tokens)),
                        dim3(block_size),
                        stream,
                        true,
                        params);
                } else {
                    launch_with_optional_pdl(
                        nvlink_allreduce_residual_rmsnorm_kernel<T, kW, kRes, kSingle, false>,
                        dim3(static_cast<uint32_t>(num_tokens)),
                        dim3(block_size),
                        stream,
                        false,
                        params);
                }
            };

            if (has_residual && single_vec) {
                launch_variant(std::true_type{}, std::true_type{});
            } else if (has_residual && !single_vec) {
                launch_variant(std::true_type{}, std::false_type{});
            } else if (!has_residual && single_vec) {
                launch_variant(std::false_type{}, std::true_type{});
            } else {
                launch_variant(std::false_type{}, std::false_type{});
            }
        });
    });
}

}  // namespace rtp_llm
