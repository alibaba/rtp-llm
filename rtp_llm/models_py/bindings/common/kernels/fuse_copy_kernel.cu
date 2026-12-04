#include <cstdint>
#include <cstddef>

#include "rtp_llm/models_py/bindings/common/kernels/fuse_copy_kernel.h"

namespace rtp_llm {

static constexpr int    FUSED_COPY_BLOCKS_PER_TASK = 8;
static constexpr int    FUSED_COPY_THREADS         = 256;
static constexpr size_t FUSED_COPY_BYTES_PER_BLOCK = 64 * 1024;
static constexpr int    FUSED_COPY_MAX_BLOCKS      = 512;

__host__ __device__ int fusedCopyBlocks(size_t bytes) {
    const size_t blocks = bytes / FUSED_COPY_BYTES_PER_BLOCK + (bytes % FUSED_COPY_BYTES_PER_BLOCK != 0);
    return blocks < FUSED_COPY_BLOCKS_PER_TASK ? FUSED_COPY_BLOCKS_PER_TASK :
           blocks > FUSED_COPY_MAX_BLOCKS      ? FUSED_COPY_MAX_BLOCKS :
                                                 static_cast<int>(blocks);
}

template<bool Bulk>
__global__ void fusedCopyKernel(FusedD2DCopyParams params) {
    const int copy_idx = blockIdx.y;
    if (copy_idx >= params.num_copies)
        return;

    const size_t total_bytes = params.size[copy_idx];
    const int    task_blocks = Bulk ? fusedCopyBlocks(total_bytes) : FUSED_COPY_BLOCKS_PER_TASK;
    if constexpr (Bulk) {
        if (blockIdx.x >= task_blocks)
            return;
    }
    const size_t global_tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t global_stride = static_cast<size_t>(task_blocks) * blockDim.x;

    const auto src_addr = reinterpret_cast<uintptr_t>(params.src[copy_idx]);
    const auto dst_addr = reinterpret_cast<uintptr_t>(params.dst[copy_idx]);

    if ((src_addr % sizeof(int4) == 0) && (dst_addr % sizeof(int4) == 0)) {
        // Fast path: 16-byte vectorized bulk copy
        const int4*  src = reinterpret_cast<const int4*>(src_addr);
        int4*        dst = reinterpret_cast<int4*>(dst_addr);
        const size_t n16 = total_bytes / sizeof(int4);

        for (size_t i = global_tid; i < n16; i += global_stride) {
            dst[i] = src[i];
        }

        if (blockIdx.x == 0) {
            const size_t rem_start = n16 * sizeof(int4);
            const char*  src_byte  = reinterpret_cast<const char*>(src_addr);
            char*        dst_byte  = reinterpret_cast<char*>(dst_addr);
            for (size_t i = rem_start + threadIdx.x; i < total_bytes; i += blockDim.x) {
                dst_byte[i] = src_byte[i];
            }
        }
    } else {
        // Slow path: byte-by-byte copy for unaligned pointers
        const char* src_byte = reinterpret_cast<const char*>(src_addr);
        char*       dst_byte = reinterpret_cast<char*>(dst_addr);
        for (size_t i = global_tid; i < total_bytes; i += global_stride) {
            dst_byte[i] = src_byte[i];
        }
    }
}

void invokeFusedCopy(const FusedD2DCopyParams& params, cudaStream_t stream) {
    if (params.num_copies <= 0)
        return;
    // Preserve the small-copy launch and per-task parallelism. Large MTP hidden
    // tensors otherwise use just eight blocks for hundreds of MiB of payload.
    int blocks = FUSED_COPY_BLOCKS_PER_TASK;
    for (int i = 0; i < params.num_copies; ++i) {
        const int task_blocks = fusedCopyBlocks(params.size[i]);
        blocks                = task_blocks > blocks ? task_blocks : blocks;
    }
    if (blocks > FUSED_COPY_BLOCKS_PER_TASK) {
        fusedCopyKernel<true><<<dim3(blocks, params.num_copies), FUSED_COPY_THREADS, 0, stream>>>(params);
    } else {
        fusedCopyKernel<false><<<dim3(blocks, params.num_copies), FUSED_COPY_THREADS, 0, stream>>>(params);
    }
}

static constexpr size_t STRIDED_COPY_TILE_BYTES = 16 * 1024;
static constexpr int    STRIDED_COPY_MAX_BLOCKS = 256;

template<typename ElemT>
__device__ __forceinline__ void stridedZeroPadLoop(const uint8_t* src,
                                                   uint8_t*       dst,
                                                   size_t         nrows,
                                                   size_t         total_rows,
                                                   size_t         src_stride,
                                                   size_t         dst_stride,
                                                   size_t         copy_elems,
                                                   size_t         total_elems,
                                                   ElemT          zero) {
    for (size_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const size_t n   = (row < nrows && src != nullptr) ? copy_elems : 0;
        const auto*  sr  = (n > 0) ? reinterpret_cast<const ElemT*>(src + row * src_stride) : nullptr;
        auto*        dr  = reinterpret_cast<ElemT*>(dst + row * dst_stride);
        for (size_t col = threadIdx.x; col < total_elems; col += blockDim.x) {
            dr[col] = (col < n) ? sr[col] : zero;
        }
    }
}

__global__ void fusedStridedCopyKernel(FusedStridedCopyParams params) {
    const int copy_idx = blockIdx.y;
    if (copy_idx >= params.num_copies)
        return;

    const bool   zero_pad   = params.dst_num_rows[copy_idx] > 0 || params.dst_row_bytes[copy_idx] > 0;
    const size_t nrows      = params.num_rows[copy_idx];
    const size_t rbytes     = params.row_bytes[copy_idx];
    const size_t src_stride = params.src_row_stride[copy_idx];
    const size_t dst_stride = params.dst_row_stride[copy_idx];
    if (zero_pad) {
        const size_t total_rows   = (params.dst_num_rows[copy_idx] > 0) ? params.dst_num_rows[copy_idx] : nrows;
        const size_t total_rbytes = (params.dst_row_bytes[copy_idx] > 0) ? params.dst_row_bytes[copy_idx] : rbytes;
        if (total_rows == 0 || total_rbytes == 0)
            return;
        const auto*     src       = reinterpret_cast<const uint8_t*>(params.src[copy_idx]);
        auto*           dst       = reinterpret_cast<uint8_t*>(params.dst[copy_idx]);
        const uintptr_t ptr_align = (src != nullptr ? reinterpret_cast<uintptr_t>(src) : 0) | reinterpret_cast<uintptr_t>(dst);
        const size_t    dim_align = rbytes | total_rbytes | src_stride | dst_stride;
        if (((ptr_align | dim_align) & 15) == 0) {
            stridedZeroPadLoop<uint4>(
                src, dst, nrows, total_rows, src_stride, dst_stride, rbytes >> 4, total_rbytes >> 4, make_uint4(0, 0, 0, 0));
        } else if (((ptr_align | dim_align) & 3) == 0) {
            stridedZeroPadLoop<uint32_t>(
                src, dst, nrows, total_rows, src_stride, dst_stride, rbytes >> 2, total_rbytes >> 2, 0u);
        } else {
            stridedZeroPadLoop<uint8_t>(src, dst, nrows, total_rows, src_stride, dst_stride, rbytes, total_rbytes, uint8_t{0});
        }
        return;
    }

    const char* src = reinterpret_cast<const char*>(params.src[copy_idx]);
    char*       dst = reinterpret_cast<char*>(params.dst[copy_idx]);
    if (nrows == 0 || rbytes == 0)
        return;

    const size_t tiles_per_row = (rbytes - 1) / STRIDED_COPY_TILE_BYTES + 1;
    const bool   aligned       = (reinterpret_cast<uintptr_t>(src) % sizeof(int4) == 0)
                         && (reinterpret_cast<uintptr_t>(dst) % sizeof(int4) == 0) && (src_stride % sizeof(int4) == 0)
                         && (dst_stride % sizeof(int4) == 0);
    for (size_t tile = blockIdx.x; tile < nrows * tiles_per_row; tile += gridDim.x) {
        const size_t row        = tile / tiles_per_row;
        const size_t offset     = (tile % tiles_per_row) * STRIDED_COPY_TILE_BYTES;
        const size_t remaining  = rbytes - offset;
        const size_t copy_bytes = remaining < STRIDED_COPY_TILE_BYTES ? remaining : STRIDED_COPY_TILE_BYTES;
        const char*  src_row    = src + row * src_stride + offset;
        char*        dst_row    = dst + row * dst_stride + offset;

        if (aligned) {
            const size_t n16   = copy_bytes / sizeof(int4);
            const int4*  src16 = reinterpret_cast<const int4*>(src_row);
            int4*        dst16 = reinterpret_cast<int4*>(dst_row);
            for (size_t i = threadIdx.x; i < n16; i += blockDim.x)
                dst16[i] = src16[i];
            for (size_t i = n16 * sizeof(int4) + threadIdx.x; i < copy_bytes; i += blockDim.x)
                dst_row[i] = src_row[i];
        } else {
            for (size_t i = threadIdx.x; i < copy_bytes; i += blockDim.x)
                dst_row[i] = src_row[i];
        }
    }
}

void invokeFusedStridedCopy(const FusedStridedCopyParams& params, cudaStream_t stream) {
    if (params.num_copies <= 0)
        return;
    int grid_x = FUSED_COPY_BLOCKS_PER_TASK;
    for (int i = 0; i < params.num_copies; ++i) {
        if (params.dst_num_rows[i] > 0 || params.dst_row_bytes[i] > 0) {
            const size_t rows = (params.dst_num_rows[i] > 0) ? params.dst_num_rows[i] : params.num_rows[i];
            const int    zblk = static_cast<int>(rows < 64 ? rows : 64);
            if (zblk > grid_x)
                grid_x = zblk;
        } else {
            const size_t row_bytes     = params.row_bytes[i];
            const size_t tiles_per_row = row_bytes == 0 ? 0 : (row_bytes - 1) / STRIDED_COPY_TILE_BYTES + 1;
            const size_t blocks        = params.num_rows[i] * tiles_per_row;
            if (blocks > static_cast<size_t>(grid_x))
                grid_x = static_cast<int>(blocks < STRIDED_COPY_MAX_BLOCKS ? blocks : STRIDED_COPY_MAX_BLOCKS);
        }
    }
    dim3 grid(grid_x, params.num_copies);
    fusedStridedCopyKernel<<<grid, FUSED_COPY_THREADS, 0, stream>>>(params);
}

}  // namespace rtp_llm
