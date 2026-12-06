#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55/cp_row_gather.h"

#include <stdint.h>

namespace rtp_llm {
namespace {

template <typename IndexT, int THREADS>
__global__ void __launch_bounds__(THREADS)
row_gather_small_u4_kernel(
    const uint4* __restrict__ src,
    const IndexT* __restrict__ idx,
    uint4* __restrict__ dst,
    int64_t num_src_rows,
    int64_t num_out_rows,
    int64_t row_u4,
    int64_t idx_stride) {
    const int64_t total = num_out_rows * row_u4;
    const int64_t step = static_cast<int64_t>(gridDim.x) * THREADS;
    for (int64_t linear = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
         linear < total;
         linear += step) {
        const int64_t r = linear / row_u4;
        const int64_t c = linear - r * row_u4;
        const int64_t src_r = static_cast<int64_t>(__ldg(idx + r * idx_stride));
        if (static_cast<uint64_t>(src_r) < static_cast<uint64_t>(num_src_rows)) {
            __stcs(dst + linear, __ldcs(src + src_r * row_u4 + c));
        }
    }
}

template <typename IndexT, int WARPS_PER_CTA, int UNROLL_C>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32)
row_gather_warp_u4_unroll_kernel(
    const uint4* __restrict__ src,
    const IndexT* __restrict__ idx,
    uint4* __restrict__ dst,
    int64_t num_src_rows,
    int64_t num_out_rows,
    int64_t row_u4,
    int64_t idx_stride) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * WARPS_PER_CTA;
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp_id;
         r < num_out_rows;
         r += total_warps) {
        int64_t src_r = 0;
        if (lane == 0) {
            src_r = static_cast<int64_t>(__ldg(idx + r * idx_stride));
        }
        src_r = __shfl_sync(0xffffffffu, src_r, 0);
        if (static_cast<uint64_t>(src_r) >= static_cast<uint64_t>(num_src_rows)) {
            continue;
        }
        const uint4* __restrict__ srow = src + src_r * row_u4;
        uint4* __restrict__ drow = dst + r * row_u4;
        for (int64_t base = lane; base < row_u4; base += 32 * UNROLL_C) {
            uint4 buf[UNROLL_C];
            #pragma unroll
            for (int u = 0; u < UNROLL_C; ++u) {
                const int64_t c = base + u * 32;
                if (c < row_u4) {
                    buf[u] = __ldcs(srow + c);
                }
            }
            #pragma unroll
            for (int u = 0; u < UNROLL_C; ++u) {
                const int64_t c = base + u * 32;
                if (c < row_u4) {
                    __stcs(drow + c, buf[u]);
                }
            }
        }
    }
}

template <typename IndexT, int THREADS, int UNROLL_C>
__global__ void __launch_bounds__(THREADS)
row_gather_cta_u4_kernel(
    const uint4* __restrict__ src,
    const IndexT* __restrict__ idx,
    uint4* __restrict__ dst,
    int64_t num_src_rows,
    int64_t num_out_rows,
    int64_t row_u4,
    int64_t idx_stride) {
    __shared__ int64_t s_src_r;
    const int tid = threadIdx.x;
    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_out_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        if (tid == 0) {
            s_src_r = static_cast<int64_t>(__ldg(idx + r * idx_stride));
        }
        __syncthreads();
        const int64_t src_r = s_src_r;
        if (static_cast<uint64_t>(src_r) < static_cast<uint64_t>(num_src_rows)) {
            const uint4* __restrict__ srow = src + src_r * row_u4;
            uint4* __restrict__ drow = dst + r * row_u4;
            for (int64_t base = tid; base < row_u4; base += THREADS * UNROLL_C) {
                uint4 buf[UNROLL_C];
                #pragma unroll
                for (int u = 0; u < UNROLL_C; ++u) {
                    const int64_t c = base + u * THREADS;
                    if (c < row_u4) {
                        buf[u] = __ldcs(srow + c);
                    }
                }
                #pragma unroll
                for (int u = 0; u < UNROLL_C; ++u) {
                    const int64_t c = base + u * THREADS;
                    if (c < row_u4) {
                        __stcs(drow + c, buf[u]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <typename IndexT>
cudaError_t launch_typed(
    const uint4* src,
    const IndexT* idx,
    uint4* dst,
    int64_t num_src_rows,
    int64_t num_out_rows,
    int64_t row_u4,
    int64_t idx_stride,
    cudaStream_t stream) {
    constexpr int64_t kMaxGrid = 65535LL * 16LL;
    if (row_u4 < 32) {
        constexpr int kThreads = 256;
        const int64_t total = num_out_rows * row_u4;
        int64_t blocks = (total + kThreads - 1) / kThreads;
        if (blocks > kMaxGrid) {
            blocks = kMaxGrid;
        }
        row_gather_small_u4_kernel<IndexT, kThreads>
            <<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
                src, idx, dst, num_src_rows, num_out_rows, row_u4, idx_stride);
    } else if (row_u4 <= 128) {
        constexpr int kWarps = 4;
        int64_t blocks = (num_out_rows + kWarps - 1) / kWarps;
        if (blocks > kMaxGrid) {
            blocks = kMaxGrid;
        }
        row_gather_warp_u4_unroll_kernel<IndexT, kWarps, 4>
            <<<static_cast<unsigned int>(blocks), kWarps * 32, 0, stream>>>(
                src, idx, dst, num_src_rows, num_out_rows, row_u4, idx_stride);
    } else if (row_u4 <= 512 && num_out_rows >= 256) {
        constexpr int kWarps = 8;
        int64_t blocks = (num_out_rows + kWarps - 1) / kWarps;
        if (blocks > kMaxGrid) {
            blocks = kMaxGrid;
        }
        row_gather_warp_u4_unroll_kernel<IndexT, kWarps, 4>
            <<<static_cast<unsigned int>(blocks), kWarps * 32, 0, stream>>>(
                src, idx, dst, num_src_rows, num_out_rows, row_u4, idx_stride);
    } else {
        constexpr int kThreads = 128;
        int64_t blocks = num_out_rows;
        if (blocks > kMaxGrid) {
            blocks = kMaxGrid;
        }
        row_gather_cta_u4_kernel<IndexT, kThreads, 4>
            <<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
                src, idx, dst, num_src_rows, num_out_rows, row_u4, idx_stride);
    }
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_ernie55_cp_row_gather(
    const void* src,
    const void* idx,
    void* dst,
    int64_t num_src_rows,
    int64_t num_out_rows,
    int64_t row_bytes,
    int64_t idx_stride,
    bool idx_is_int64,
    cudaStream_t stream) {
    const int64_t row_u4 = row_bytes >> 4;
    if (num_out_rows <= 0 || row_u4 <= 0) {
        return cudaSuccess;
    }
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
    if (idx_is_int64) {
        return launch_typed<int64_t>(
            src_u4,
            reinterpret_cast<const int64_t*>(idx),
            dst_u4,
            num_src_rows,
            num_out_rows,
            row_u4,
            idx_stride,
            stream);
    }
    return launch_typed<int32_t>(
        src_u4,
        reinterpret_cast<const int32_t*>(idx),
        dst_u4,
        num_src_rows,
        num_out_rows,
        row_u4,
        idx_stride,
        stream);
}

}  // namespace rtp_llm
