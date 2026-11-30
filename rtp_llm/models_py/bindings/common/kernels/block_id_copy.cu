#include "rtp_llm/models_py/bindings/common/kernels/block_id_copy.h"

namespace rtp_llm::kernels {
namespace {

__device__ inline void copyVector(uint4* dst, const uint4* src) {
#if USING_ROCM
    *dst = *src;
#else
    const auto value = __ldcs(src);
    __stcs(dst, value);
#endif
}

#if USING_ROCM
__device__ inline void copyAsmBeamTail(uint8_t* dst, const uint8_t* src, uint32_t live_tokens) {
    constexpr uint32_t heads = 8, dim = 128, page = 16, width = 8;
    constexpr uint32_t plane_bytes = heads * dim * page * sizeof(uint16_t);
    // K is [head, dim/8, page, 8]; each live token is one aligned 16-byte vector.
    auto*       dst_k = reinterpret_cast<uint4*>(dst);
    const auto* src_k = reinterpret_cast<const uint4*>(src);
    for (uint32_t i = threadIdx.x; i < heads * (dim / width) * page; i += blockDim.x) {
        if (i % page < live_tokens) {
            dst_k[i] = src_k[i];
        }
    }

    // V is [head, page/8, dim, 8]. Copy complete eight-token vectors, then
    // decompose each final live prefix into aligned four-, two- and one-token writes.
    auto*       dst_v = reinterpret_cast<uint16_t*>(dst + plane_bytes);
    const auto* src_v = reinterpret_cast<const uint16_t*>(src + plane_bytes);
    const uint32_t tail = live_tokens % width;
    for (uint32_t channel = threadIdx.x; channel < heads * dim; channel += blockDim.x) {
        uint32_t offset = (channel / dim) * page * dim + (channel % dim) * width;
        if (live_tokens >= width) {
            *reinterpret_cast<uint4*>(dst_v + offset) = *reinterpret_cast<const uint4*>(src_v + offset);
            offset += dim * width;
        }
        if (tail & 4) {
            *reinterpret_cast<uint2*>(dst_v + offset) = *reinterpret_cast<const uint2*>(src_v + offset);
            offset += 4;
        }
        if (tail & 2) {
            *reinterpret_cast<uint32_t*>(dst_v + offset) = *reinterpret_cast<const uint32_t*>(src_v + offset);
            offset += 2;
        }
        if (tail & 1) {
            dst_v[offset] = src_v[offset];
        }
    }
}
#endif

__global__ void blockIdCopyKernel(const BlockCopyPlane* __restrict__ planes, const int32_t* __restrict__ mappings) {
    const uint64_t row_offset = static_cast<uint64_t>(blockIdx.x) * 4;
    const int      src_id     = mappings[row_offset + 1];
    const int      dst_id     = mappings[row_offset + 2];
    if (src_id == dst_id) {
        return;
    }
    const auto     plane        = planes[blockIdx.y];
    const auto*    src          = plane.base + static_cast<uint64_t>(src_id) * plane.block_stride;
    auto*          dst          = plane.base + static_cast<uint64_t>(dst_id) * plane.block_stride;
    const uint32_t valid_tokens = mappings[row_offset + 3];
#if USING_ROCM
    if (plane.rocm_asm_packed && valid_tokens && valid_tokens < plane.tokens_per_block) {
        copyAsmBeamTail(dst, src, valid_tokens);
        return;
    }
#endif
    if (plane.tokens_per_block && valid_tokens && valid_tokens < plane.tokens_per_block) {
        // HND is [K/V, head, token, dim]. The valid prefix repeats for every
        // K/V head; copying just the first fraction of the page would corrupt V.
        const uint32_t head_stride = plane.tokens_per_block * plane.token_bytes;
        const uint32_t live_bytes  = valid_tokens * plane.token_bytes;
        const uint32_t heads       = plane.copy_bytes / head_stride;
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | head_stride | live_bytes) & 15)
            == 0) {
            const uint32_t live_vectors = live_bytes / sizeof(uint4);
            const uint32_t head_vectors = head_stride / sizeof(uint4);
            for (uint64_t i = threadIdx.x; i < uint64_t(heads) * live_vectors; i += blockDim.x) {
                const uint64_t offset = (i / live_vectors) * head_vectors + i % live_vectors;
                copyVector(reinterpret_cast<uint4*>(dst) + offset, reinterpret_cast<const uint4*>(src) + offset);
            }
        } else {
            // A final CTA-stride increment can exceed UINT32_MAX even when
            // the live prefix and every byte offset fit in a 32-bit plane.
            for (uint64_t i = threadIdx.x; i < uint64_t(heads) * live_bytes; i += blockDim.x) {
                const uint64_t offset = (i / live_bytes) * head_stride + i % live_bytes;
                dst[offset]           = src[offset];
            }
        }
        return;
    }
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
        const uint64_t vectors = plane.copy_bytes / sizeof(uint4);
        for (uint64_t i = threadIdx.x; i < vectors; i += blockDim.x) {
            copyVector(reinterpret_cast<uint4*>(dst) + i, reinterpret_cast<const uint4*>(src) + i);
        }
        for (uint64_t i = vectors * sizeof(uint4) + threadIdx.x; i < plane.copy_bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (uint64_t i = threadIdx.x; i < plane.copy_bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

void invokeBlockIdCopy(const BlockCopyPlane* planes,
                       int                   plane_count,
                       const int32_t*        mappings,
                       int                   count,
#if USING_ROCM
                       hipStream_t stream) {
#else
                       cudaStream_t stream) {
#endif
    if (count != 0 && plane_count != 0) {
        blockIdCopyKernel<<<dim3(count, plane_count), 256, 0, stream>>>(planes, mappings);
    }
}

}  // namespace rtp_llm::kernels
