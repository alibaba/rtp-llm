#include "rtp_llm/models_py/bindings/cuda/kernels/p2p_all_reduce.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace rtp_llm {
namespace {

constexpr int kMaxRanks = 8, kBlockSize = 256, kTargetV8Cta = 512;

struct alignas(16) P2pSyncState { int counter, step, tail_counter; uint32_t tail_gen; };
struct P2pPeerTable { void* staging[kMaxRanks]; int* barrier[kMaxRanks]; };
struct P2pWorkspace {
    int64_t world_size = 0, rank = 0, slot_bytes = 0, max_barrier_ctas = 0, resident_ctas = 0;
    int dev_idx = 0;
    P2pPeerTable peers = {};
    P2pSyncState* sync_state = nullptr;
    uint32_t* cta_seq = nullptr;
};

class P2pWorkspaceRegistry {
public:
    static P2pWorkspaceRegistry& instance() { static P2pWorkspaceRegistry reg; return reg; }
    int64_t create(P2pWorkspace ws) { std::lock_guard<std::mutex> lock(mutex_); const int64_t h = next_handle_++; workspaces_.emplace(h, ws); return h; }
    void destroy(int64_t handle) { std::lock_guard<std::mutex> lock(mutex_); workspaces_.erase(handle); }
    P2pWorkspace get(int64_t handle) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = workspaces_.find(handle);
        RTP_LLM_CHECK_WITH_INFO(it != workspaces_.end(), "invalid p2p_all_reduce handle %ld", handle);
        return it->second;
    }
private:
    std::mutex mutex_; std::unordered_map<int64_t, P2pWorkspace> workspaces_; int64_t next_handle_ = 1;
};

__device__ __forceinline__ uint4 ldCgU128(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr)); return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}
__device__ __forceinline__ uint32_t ldAcquireSysU32(const int* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t val; asm volatile("ld.global.acquire.sys.b32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory"); return val;
#else
    __threadfence_system(); return static_cast<uint32_t>(*reinterpret_cast<const volatile int*>(ptr));
#endif
}
__device__ __forceinline__ void stReleaseSysU32(int* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.release.sys.b32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system(); *reinterpret_cast<volatile int*>(ptr) = static_cast<int>(val);
#endif
}
__device__ __forceinline__ float2 u32ToFloat2(uint32_t w) {
    __nv_bfloat162 b; std::memcpy(&b, &w, sizeof(b));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    return make_float2(__bfloat162float(b.x), __bfloat162float(b.y));
#else
    return __bfloat1622float2(b);
#endif
}
__device__ __forceinline__ uint32_t floatsToU32Rn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    __nv_bfloat162 out = make_bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
#else
    __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
#endif
    uint32_t res; std::memcpy(&res, &out, sizeof(res)); return res;
}
__device__ __forceinline__ void bf16x8Accum(const uint4& v, float acc[8], bool init) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = u32ToFloat2(w[i]);
        acc[2 * i] = init ? f.x : (acc[2 * i] + f.x); acc[2 * i + 1] = init ? f.y : (acc[2 * i + 1] + f.y);
    }
}
__device__ __forceinline__ uint4 floatToBf16x8(const float acc[8]) {
    return make_uint4(floatsToU32Rn(acc[0], acc[1]), floatsToU32Rn(acc[2], acc[3]),
                      floatsToU32Rn(acc[4], acc[5]), floatsToU32Rn(acc[6], acc[7]));
}
template<int kNRanks>
__device__ __forceinline__ void p2pBarrierSync(const P2pPeerTable& peers, uint32_t& seq_val, int rank, int cta) {
    const uint32_t target = ++seq_val;
    __syncthreads();
    if (threadIdx.x < kNRanks) {
        const int peer = static_cast<int>(threadIdx.x);
        if (peer != rank) {
            stReleaseSysU32(peers.barrier[peer] + cta * kNRanks + rank, target);
            const int* own_ptr = peers.barrier[rank] + cta * kNRanks + peer;
            while (static_cast<int32_t>(ldAcquireSysU32(own_ptr) - target) < 0) {}
        }
    }
    __syncthreads();
}
template<int kNRanks>
__device__ __forceinline__ void buildRankPtrs(
    const uint4* local_ptr, const uint4* own_slot, int64_t slice_stride_v8, int rank, const uint4* out_ptrs[kNRanks]) {
#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
        out_ptrs[r] = (r == rank) ? local_ptr : (own_slot + static_cast<int64_t>(((r - rank + kNRanks) % kNRanks) - 1) * slice_stride_v8);
    }
}
template<int kNRanks>
__device__ __forceinline__ uint4 reduceRanksV8(const uint4* const src_ptrs[kNRanks], int rank, int64_t idx) {
    float acc[8];
#pragma unroll
    for (int r = 0; r < kNRanks; ++r) bf16x8Accum((r == rank) ? src_ptrs[r][idx] : ldCgU128(src_ptrs[r] + idx), acc, r == 0);
    return floatToBf16x8(acc);
}
__device__ __forceinline__ void finalizeStepCounter(
    P2pSyncState* sync_state, uint32_t* cta_seq, int cta, int tid, int grid, uint32_t seq_val, int next_step) {
    if (tid == 0) cta_seq[cta] = seq_val;
    if (cta == 0) {
        __syncthreads();
        if (tid == 0) {
            while (*reinterpret_cast<const volatile int*>(&sync_state->counter) != grid) {}
            *reinterpret_cast<volatile int*>(&sync_state->step) = next_step & 1;
            __threadfence();
            *reinterpret_cast<volatile int*>(&sync_state->counter) = 0;
        }
    }
}

template<int kBlkSize, int kUnroll>
__device__ __forceinline__ void copyStridedV8(const uint4* src, uint4* dst, int64_t len, int tid, int cta, int grid, bool use_cg) {
    const int64_t b0 = (len * cta) / grid, b1 = (len * (cta + 1)) / grid;
    int64_t       idx = b0 + tid;
    for (; idx + (kUnroll - 1) * kBlkSize < b1; idx += kUnroll * kBlkSize) {
        uint4 regs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) regs[u] = use_cg ? ldCgU128(src + idx + u * kBlkSize) : src[idx + u * kBlkSize];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) dst[idx + u * kBlkSize] = regs[u];
    }
    for (; idx < b1; idx += kBlkSize) dst[idx] = use_cg ? ldCgU128(src + idx) : src[idx];
}

template<int kNRanks, int kBlkSize, int kUnroll>
__device__ __forceinline__ void pushStridedV8(const uint4* src, uint4* const dst_ptrs[kNRanks - 1], int64_t len, int tid, int cta, int grid) {
    const int64_t b0 = (len * cta) / grid, b1 = (len * (cta + 1)) / grid;
    int64_t       idx = b0 + tid;
    for (; idx + (kUnroll - 1) * kBlkSize < b1; idx += kUnroll * kBlkSize) {
        uint4 regs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) regs[u] = src[idx + u * kBlkSize];
#pragma unroll
        for (int off = 0; off < kNRanks - 1; ++off) {
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) dst_ptrs[off][idx + u * kBlkSize] = regs[u];
        }
    }
    for (; idx < b1; idx += kBlkSize) {
        const uint4 v = src[idx];
#pragma unroll
        for (int off = 0; off < kNRanks - 1; ++off) dst_ptrs[off][idx] = v;
    }
}

template<int kNRanks, int kBlkSize, int kUnroll>
__global__ void __launch_bounds__(kBlkSize) oneShotPushKernel(
    P2pPeerTable peers, P2pSyncState* sync_state, uint32_t* cta_seq, const uint4* input_v8, uint4* output_v8,
    int64_t total_v8, int64_t slot_v8, int64_t slice_stride_v8, int rank) {
    __shared__ uint32_t s_seq;
    __shared__ int      s_step;
    const int           tid = static_cast<int>(threadIdx.x), cta = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    if (tid == 0) {
        s_seq = cta_seq[cta]; s_step = *reinterpret_cast<const volatile int*>(&sync_state->step);
        atomicAdd(&sync_state->counter, 1);
    }
    __syncthreads();
    uint32_t      seq_val = s_seq;
    const int     step = s_step;
    const int64_t slot_off = static_cast<int64_t>(step & 1) * slot_v8, b0 = (total_v8 * cta) / grid, b1 = (total_v8 * (cta + 1)) / grid;

    uint4* dst_ptrs[kNRanks - 1];
#pragma unroll
    for (int off = 0; off < kNRanks - 1; ++off) {
        const int p   = (rank + 1 + off) % kNRanks;
        dst_ptrs[off] = reinterpret_cast<uint4*>(peers.staging[p]) + slot_off
                        + static_cast<int64_t>(kNRanks - 2 - off) * slice_stride_v8;
    }
    pushStridedV8<kNRanks, kBlkSize, kUnroll>(input_v8, dst_ptrs, total_v8, tid, cta, grid);
    p2pBarrierSync<kNRanks>(peers, seq_val, rank, cta);

    const uint4* src_ptrs[kNRanks];
    buildRankPtrs<kNRanks>(input_v8, reinterpret_cast<const uint4*>(peers.staging[rank]) + slot_off, slice_stride_v8, rank, src_ptrs);
    int64_t idx = b0 + tid;
    for (; idx + (kUnroll - 1) * kBlkSize < b1; idx += kUnroll * kBlkSize) {
        uint4 out_regs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) out_regs[u] = reduceRanksV8<kNRanks>(src_ptrs, rank, idx + u * kBlkSize);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) output_v8[idx + u * kBlkSize] = out_regs[u];
    }
    for (; idx < b1; idx += kBlkSize) output_v8[idx] = reduceRanksV8<kNRanks>(src_ptrs, rank, idx);
    finalizeStepCounter(sync_state, cta_seq, cta, tid, grid, seq_val, step + 1);
}

template<int kNRanks, int kBlkSize, int kUnroll>
__global__ void __launch_bounds__(kBlkSize) twoShotPushKernel(
    P2pPeerTable peers, P2pSyncState* sync_state, uint32_t* cta_seq, const uint4* input_v8, uint4* output_v8,
    int64_t total_v8, int64_t slot_v8, int64_t ag_offset_v8, int64_t slice_stride_v8, int64_t chunk_cap_v8, int rank) {
    __shared__ uint32_t s_seq, s_tail_gen;
    __shared__ int      s_step;
    const int           tid = static_cast<int>(threadIdx.x), cta = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    if (tid == 0) {
        s_seq = cta_seq[cta]; s_step = *reinterpret_cast<const volatile int*>(&sync_state->step);
        s_tail_gen = *reinterpret_cast<const volatile uint32_t*>(&sync_state->tail_gen);
        atomicAdd(&sync_state->counter, 1);
    }
    __syncthreads();
    uint32_t  seq_val = s_seq, tail_gen = s_tail_gen;
    const int step    = s_step;
    int64_t   chunk_idx = 0;

    for (int64_t chunk_begin = 0; chunk_begin < total_v8; chunk_begin += chunk_cap_v8, ++chunk_idx) {
        const int64_t chunk_len = min(total_v8 - chunk_begin, chunk_cap_v8);
        if (chunk_idx >= 2 && chunk_len < chunk_cap_v8) {
            __syncthreads();
            const uint32_t next_tail = tail_gen + 1U;
            if (cta == 0) {
                if (tid == 0) {
                    atomicAdd(&sync_state->tail_counter, 1);
                    while (*reinterpret_cast<const volatile int*>(&sync_state->tail_counter) != grid) {}
                    *reinterpret_cast<volatile int*>(&sync_state->tail_counter) = 0;
                }
                p2pBarrierSync<kNRanks>(peers, seq_val, rank, cta);
                if (tid == 0) { __threadfence(); *reinterpret_cast<volatile uint32_t*>(&sync_state->tail_gen) = next_tail; }
            } else if (tid == 0) {
                atomicAdd(&sync_state->tail_counter, 1);
                while (*reinterpret_cast<const volatile uint32_t*>(&sync_state->tail_gen) != next_tail) {}
            }
            __syncthreads();
            tail_gen = next_tail;
        }

        const int     slot = (step + static_cast<int>(chunk_idx)) & 1;
        const int64_t rs_off = static_cast<int64_t>(slot) * slot_v8, ag_off = rs_off + ag_offset_v8;
        const int64_t q = chunk_len / kNRanks, rem = chunk_len % kNRanks;
        int64_t       shard_begin[kNRanks], shard_len[kNRanks];
#pragma unroll
        for (int r = 0; r < kNRanks; ++r) {
            shard_len[r] = q + (r < rem ? 1 : 0);
            shard_begin[r] = static_cast<int64_t>(r) * q + (r < rem ? r : rem);
        }
#pragma unroll
        for (int off = 0; off < kNRanks - 1; ++off) {
            const int p = (rank + 1 + off) % kNRanks;
            copyStridedV8<kBlkSize, kUnroll>(
                input_v8 + chunk_begin + shard_begin[p],
                reinterpret_cast<uint4*>(peers.staging[p]) + rs_off + static_cast<int64_t>(kNRanks - 2 - off) * slice_stride_v8,
                shard_len[p], tid, cta, grid, false);
        }
        p2pBarrierSync<kNRanks>(peers, seq_val, rank, cta);

        const int64_t my_len = shard_len[rank], my_begin = chunk_begin + shard_begin[rank];
        const int64_t b0 = (my_len * cta) / grid, b1 = (my_len * (cta + 1)) / grid;
        const uint4*  rs_ptrs[kNRanks];
        buildRankPtrs<kNRanks>(input_v8 + my_begin, reinterpret_cast<const uint4*>(peers.staging[rank]) + rs_off,
                               slice_stride_v8, rank, rs_ptrs);
        uint4* ag_ptrs[kNRanks - 1];
#pragma unroll
        for (int off = 0; off < kNRanks - 1; ++off) {
            const int p  = (rank + 1 + off) % kNRanks;
            ag_ptrs[off] = reinterpret_cast<uint4*>(peers.staging[p]) + ag_off
                           + static_cast<int64_t>(kNRanks - 2 - off) * slice_stride_v8;
        }
        uint4*  my_out = output_v8 + my_begin;
        int64_t idx    = b0 + tid;
        for (; idx + (kUnroll - 1) * kBlkSize < b1; idx += kUnroll * kBlkSize) {
            uint4 out_regs[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) out_regs[u] = reduceRanksV8<kNRanks>(rs_ptrs, rank, idx + u * kBlkSize);
#pragma unroll
            for (int off = 0; off < kNRanks - 1; ++off) {
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) ag_ptrs[off][idx + u * kBlkSize] = out_regs[u];
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) my_out[idx + u * kBlkSize] = out_regs[u];
        }
        for (; idx < b1; idx += kBlkSize) {
            const uint4 out_val = reduceRanksV8<kNRanks>(rs_ptrs, rank, idx);
#pragma unroll
            for (int off = 0; off < kNRanks - 1; ++off) ag_ptrs[off][idx] = out_val;
            my_out[idx] = out_val;
        }
        p2pBarrierSync<kNRanks>(peers, seq_val, rank, cta);

#pragma unroll
        for (int off = 0; off < kNRanks - 1; ++off) {
            const int src_r = (rank + 1 + off) % kNRanks;
            copyStridedV8<kBlkSize, kUnroll>(
                reinterpret_cast<const uint4*>(peers.staging[rank]) + ag_off + static_cast<int64_t>(off) * slice_stride_v8,
                output_v8 + chunk_begin + shard_begin[src_r], shard_len[src_r], tid, cta, grid, true);
        }
    }
    finalizeStepCounter(sync_state, cta_seq, cta, tid, grid, seq_val, step + static_cast<int>(chunk_idx));
}

template<typename KernelFn>
int queryKernelResidentCtas(KernelFn fn, int sm_count) {
    int max_blocks_per_sm = 0;
    AT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fn, kBlockSize, 0));
    return std::max(1, max_blocks_per_sm * sm_count);
}

int computeGridX(int64_t work_v8, int64_t cap_ctas) {
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((work_v8 + kTargetV8Cta - 1) / kTargetV8Cta, cap_ctas)));
}

template<int kNRanks, int kUnroll>
void dispatchBf16ForRanks(const P2pWorkspace& ws, const uint4* input_v8, uint4* output_v8, int64_t total_v8,
                          int64_t algo, int64_t twoshot_half_bytes, int64_t cap_ctas, cudaStream_t stream) {
    const int64_t slot_v8 = ws.slot_bytes / 16, oneshot_slice_v8 = (slot_v8 / (kNRanks - 1)) & ~1LL;
    const bool    fits_oneshot     = (total_v8 <= oneshot_slice_v8);
    constexpr int64_t kOneShotMax  = (kNRanks == 2) ? (24LL * 1024 * 1024) : (2LL * 1024 * 1024);
    int           effective_algo   = static_cast<int>(algo);
    if (effective_algo == 0) effective_algo = (fits_oneshot && total_v8 * 16 <= kOneShotMax) ? 1 : 2;
    if (effective_algo == 1 && !fits_oneshot) effective_algo = 2;

    if (effective_algo == 1) {
        oneShotPushKernel<kNRanks, kBlockSize, kUnroll><<<computeGridX(total_v8, cap_ctas), kBlockSize, 0, stream>>>(
            ws.peers, ws.sync_state, ws.cta_seq, input_v8, output_v8, total_v8, slot_v8, oneshot_slice_v8,
            static_cast<int>(ws.rank));
        AT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t max_half   = ws.slot_bytes / 2;
    const int64_t half_bytes = (twoshot_half_bytes > 0 && twoshot_half_bytes < max_half) ? (twoshot_half_bytes & ~31LL) : max_half;
    RTP_LLM_CHECK_WITH_INFO(half_bytes >= 64 && effective_algo == 2, "invalid twoshot config");
    const int64_t slice_stride_v8 = ((half_bytes / 16) / (kNRanks - 1)) & ~1LL;
    RTP_LLM_CHECK_WITH_INFO(slice_stride_v8 > 0, "slice_stride_v8 must be positive");
    const int64_t chunk_cap_v8 = slice_stride_v8 * kNRanks;
    const int64_t max_shard    = (std::min(total_v8, chunk_cap_v8) + kNRanks - 1) / kNRanks;
    twoShotPushKernel<kNRanks, kBlockSize, kUnroll><<<computeGridX(max_shard, cap_ctas), kBlockSize, 0, stream>>>(
        ws.peers, ws.sync_state, ws.cta_seq, input_v8, output_v8, total_v8, slot_v8, (ws.slot_bytes / 2) / 16,
        slice_stride_v8, chunk_cap_v8, static_cast<int>(ws.rank));
    AT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int64_t p2pArBarrierBufferBytes(int64_t world_size, int64_t max_barrier_ctas) {
    RTP_LLM_CHECK_WITH_INFO((world_size == 2 || world_size == 4 || world_size == 8) && max_barrier_ctas > 0
                                && max_barrier_ctas <= kP2pArMaxBarrierCtas,
                            "invalid p2p_all_reduce barrier config");
    const int64_t flag_bytes = ((max_barrier_ctas * world_size * static_cast<int64_t>(sizeof(int))) + 15LL) & ~15LL;
    const int64_t seq_bytes  = ((max_barrier_ctas * static_cast<int64_t>(sizeof(uint32_t))) + 15LL) & ~15LL;
    return flag_bytes + 64 + seq_bytes;
}

std::tuple<int64_t, at::Tensor> p2pArAllocIpcBuffer(int64_t size_bytes) {
    RTP_LLM_CHECK_WITH_INFO(size_bytes > 0, "size_bytes must be positive");
    const int               dev_idx = at::cuda::current_device();
    c10::cuda::CUDAGuard    device_guard(dev_idx);
    cudaStream_t            stream     = at::cuda::getCurrentCUDAStream(dev_idx).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    AT_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &cap_status, nullptr));
    RTP_LLM_CHECK_WITH_INFO(cap_status == cudaStreamCaptureStatusNone, "cannot alloc during CUDA graph capture");

    void* ptr = nullptr;
    AT_CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(size_bytes)));
    auto check_or_free = [&](cudaError_t err) {
        if (err != cudaSuccess) { cudaFree(ptr); AT_CUDA_CHECK(err); }
    };
    check_or_free(cudaMemsetAsync(ptr, 0, static_cast<size_t>(size_bytes), stream));
    check_or_free(cudaStreamSynchronize(stream));
    auto handle = at::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))},
                            at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    check_or_free(cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t*>(handle.data_ptr()), ptr));
    return {reinterpret_cast<int64_t>(ptr), handle};
}

int64_t p2pArOpenIpcHandle(const at::Tensor& handle_bytes) {
    RTP_LLM_CHECK_WITH_INFO(handle_bytes.defined() && handle_bytes.device().is_cpu() && handle_bytes.scalar_type() == at::kByte
                                && handle_bytes.is_contiguous()
                                && handle_bytes.numel() == static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
                            "invalid handle_bytes");
    cudaIpcMemHandle_t handle;
    std::memcpy(&handle, handle_bytes.data_ptr(), sizeof(handle));
    void* ipc_ptr = nullptr;
    AT_CUDA_CHECK(cudaIpcOpenMemHandle(&ipc_ptr, handle, cudaIpcMemLazyEnablePeerAccess));
    return reinterpret_cast<int64_t>(ipc_ptr);
}

void p2pArCloseIpcHandle(int64_t dev_ptr) { if (dev_ptr) AT_CUDA_CHECK(cudaIpcCloseMemHandle(reinterpret_cast<void*>(dev_ptr))); }
void p2pArFreeBuffer(int64_t dev_ptr) { if (dev_ptr) AT_CUDA_CHECK(cudaFree(reinterpret_cast<void*>(dev_ptr))); }

int64_t p2pArQueryMaxResidentCtas() {
    const int dev_idx = at::cuda::current_device();
    c10::cuda::CUDAGuard device_guard(dev_idx);
    int sm_count = 0;
    AT_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_idx));
    RTP_LLM_CHECK_WITH_INFO(sm_count > 0, "invalid SM count");
    int cap = static_cast<int>(kP2pArMaxBarrierCtas);
    cap = std::min({cap, queryKernelResidentCtas(oneShotPushKernel<2, kBlockSize, 4>, sm_count),
                    queryKernelResidentCtas(twoShotPushKernel<2, kBlockSize, 4>, sm_count),
                    queryKernelResidentCtas(oneShotPushKernel<4, kBlockSize, 4>, sm_count),
                    queryKernelResidentCtas(twoShotPushKernel<4, kBlockSize, 4>, sm_count),
                    queryKernelResidentCtas(oneShotPushKernel<8, kBlockSize, 2>, sm_count),
                    queryKernelResidentCtas(twoShotPushKernel<8, kBlockSize, 2>, sm_count)});
    return static_cast<int64_t>(std::max(1, cap));
}

int64_t p2pArCreateWorkspace(int64_t world_size, int64_t rank, const std::vector<int64_t>& staging_ptrs,
                             const std::vector<int64_t>& barrier_ptrs, int64_t slot_bytes,
                             int64_t max_barrier_ctas, int64_t resident_ctas) {
    RTP_LLM_CHECK_WITH_INFO((world_size == 2 || world_size == 4 || world_size == 8) && rank >= 0 && rank < world_size
                                && static_cast<int64_t>(staging_ptrs.size()) == world_size
                                && static_cast<int64_t>(barrier_ptrs.size()) == world_size && slot_bytes > 0
                                && (slot_bytes % 64) == 0 && max_barrier_ctas > 0
                                && max_barrier_ctas <= kP2pArMaxBarrierCtas && resident_ctas >= 1
                                && resident_ctas <= max_barrier_ctas,
                            "invalid p2pArCreateWorkspace args");
    P2pWorkspace ws{world_size, rank, slot_bytes, max_barrier_ctas, resident_ctas, at::cuda::current_device()};
    for (int64_t i = 0; i < world_size; ++i) {
        RTP_LLM_CHECK_WITH_INFO(staging_ptrs[i] != 0 && barrier_ptrs[i] != 0, "null peer pointer");
        ws.peers.staging[i] = reinterpret_cast<void*>(staging_ptrs[i]);
        ws.peers.barrier[i] = reinterpret_cast<int*>(barrier_ptrs[i]);
    }
    const int64_t flag_bytes = ((max_barrier_ctas * world_size * static_cast<int64_t>(sizeof(int))) + 15LL) & ~15LL;
    uint8_t*      base       = reinterpret_cast<uint8_t*>(ws.peers.barrier[rank]);
    ws.sync_state            = reinterpret_cast<P2pSyncState*>(base + flag_bytes);
    ws.cta_seq               = reinterpret_cast<uint32_t*>(base + flag_bytes + 64);
    return P2pWorkspaceRegistry::instance().create(ws);
}

void p2pArDestroyWorkspace(int64_t handle) { P2pWorkspaceRegistry::instance().destroy(handle); }

void p2pArAllReduceBf16(int64_t handle, const at::Tensor& input, at::Tensor& output, int64_t algo,
                        int64_t twoshot_half_bytes, int64_t max_ctas) {
    const P2pWorkspace ws = P2pWorkspaceRegistry::instance().get(handle);
    RTP_LLM_CHECK_WITH_INFO(input.defined() && output.defined() && input.is_cuda() && output.is_cuda()
                                && input.device().index() == ws.dev_idx && output.device().index() == ws.dev_idx
                                && input.scalar_type() == torch::kBFloat16 && output.scalar_type() == torch::kBFloat16
                                && input.is_contiguous() && output.is_contiguous() && input.sizes() == output.sizes(),
                            "p2pArAllReduceBf16: invalid tensors");
    const int64_t total_elems = input.numel();
    if (total_elems == 0) return;
    RTP_LLM_CHECK_WITH_INFO((total_elems % 8) == 0 && (reinterpret_cast<uintptr_t>(input.data_ptr()) & 15u) == 0u
                                && (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15u) == 0u,
                            "p2pArAllReduceBf16: unaligned or invalid numel");
    c10::cuda::CUDAGuard device_guard(ws.dev_idx);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(ws.dev_idx).stream();
    const int64_t        total_v8 = total_elems / 8;
    const int64_t        cap_ctas = (max_ctas > 0 && max_ctas < ws.resident_ctas) ? max_ctas : ws.resident_ctas;
    const uint4*         in_v8    = reinterpret_cast<const uint4*>(input.data_ptr());
    uint4*               out_v8   = reinterpret_cast<uint4*>(output.data_ptr());
    if (ws.world_size == 2)      dispatchBf16ForRanks<2, 4>(ws, in_v8, out_v8, total_v8, algo, twoshot_half_bytes, cap_ctas, stream);
    else if (ws.world_size == 4) dispatchBf16ForRanks<4, 4>(ws, in_v8, out_v8, total_v8, algo, twoshot_half_bytes, cap_ctas, stream);
    else if (ws.world_size == 8) dispatchBf16ForRanks<8, 2>(ws, in_v8, out_v8, total_v8, algo, twoshot_half_bytes, cap_ctas, stream);
    else                         RTP_LLM_FAIL("unsupported world_size");
}

}  // namespace rtp_llm
