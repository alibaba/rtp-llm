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

__global__ void fusedStridedCopyKernel(FusedStridedCopyParams params) {
    const int copy_idx = blockIdx.y;
    if (copy_idx >= params.num_copies)
        return;

    const size_t nrows      = params.num_rows[copy_idx];
    const size_t rbytes     = params.row_bytes[copy_idx];
    const size_t total_rows = (params.dst_num_rows[copy_idx] > 0) ? params.dst_num_rows[copy_idx] : nrows;
    const size_t total_rbytes =
        (params.dst_row_bytes[copy_idx] > 0) ? params.dst_row_bytes[copy_idx] : rbytes;
    if (total_rows == 0 || total_rbytes == 0)
        return;

    const size_t src_stride = params.src_row_stride[copy_idx];
    const size_t dst_stride = params.dst_row_stride[copy_idx];
    const auto*  src        = reinterpret_cast<const uint8_t*>(params.src[copy_idx]);
    auto*        dst        = reinterpret_cast<uint8_t*>(params.dst[copy_idx]);

    const uintptr_t ptr_align =
        (src != nullptr ? reinterpret_cast<uintptr_t>(src) : 0) | reinterpret_cast<uintptr_t>(dst);
    const size_t dim_align = rbytes | total_rbytes | src_stride | dst_stride;

    if (((ptr_align | dim_align) & 15) == 0) {
        const size_t copy_vec  = rbytes >> 4;
        const size_t total_vec = total_rbytes >> 4;
        const uint4  zero4     = make_uint4(0, 0, 0, 0);
        for (size_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
            const size_t row_copy_vec = (row < nrows && src != nullptr) ? copy_vec : 0;
            const auto*  src_row4     = (row_copy_vec > 0) ? reinterpret_cast<const uint4*>(src + row * src_stride) : nullptr;
            auto*        dst_row4     = reinterpret_cast<uint4*>(dst + row * dst_stride);
            for (size_t col = threadIdx.x; col < total_vec; col += blockDim.x) {
                dst_row4[col] = (col < row_copy_vec) ? src_row4[col] : zero4;
            }
        }
        return;
    }

    if (((ptr_align | dim_align) & 3) == 0) {
        const size_t copy_u32  = rbytes >> 2;
        const size_t total_u32 = total_rbytes >> 2;
        for (size_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
            const size_t row_copy_u32 = (row < nrows && src != nullptr) ? copy_u32 : 0;
            const auto*  src_row4     = (row_copy_u32 > 0) ? reinterpret_cast<const uint32_t*>(src + row * src_stride) : nullptr;
            auto*        dst_row4     = reinterpret_cast<uint32_t*>(dst + row * dst_stride);
            for (size_t col = threadIdx.x; col < total_u32; col += blockDim.x) {
                dst_row4[col] = (col < row_copy_u32) ? src_row4[col] : 0u;
            }
        }
        return;
    }

    for (size_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const size_t   row_copy_bytes = (row < nrows && src != nullptr) ? rbytes : 0;
        const uint8_t* src_row        = (row_copy_bytes > 0) ? (src + row * src_stride) : nullptr;
        uint8_t*       dst_row        = dst + row * dst_stride;
        for (size_t col = threadIdx.x; col < total_rbytes; col += blockDim.x) {
            dst_row[col] = (col < row_copy_bytes) ? src_row[col] : 0;
        }
    }
}

void invokeFusedStridedCopy(const FusedStridedCopyParams& params, cudaStream_t stream) {
    if (params.num_copies <= 0)
        return;
    size_t max_rows = FUSED_COPY_BLOCKS_PER_TASK;
    for (int i = 0; i < params.num_copies; ++i) {
        const size_t rows = (params.dst_num_rows[i] > 0) ? params.dst_num_rows[i] : params.num_rows[i];
        if (rows > max_rows) {
            max_rows = rows;
        }
    }
    const int blocks = static_cast<int>(max_rows < 64 ? max_rows : 64);
    dim3      grid(blocks, params.num_copies);
    fusedStridedCopyKernel<<<grid, FUSED_COPY_THREADS, 0, stream>>>(params);
}

}  // namespace rtp_llm
