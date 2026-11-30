#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <mutex>

#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {
namespace mtp_device_kernels {

namespace {

constexpr size_t kMinScratchBytes = 1024;
constexpr size_t kMaxScratchSlots = 64;

size_t roundUpPow2(size_t value) {
    size_t v = kMinScratchBytes;
    while (v < value) {
        v <<= 1;
    }
    return v;
}

__device__ __forceinline__ int32_t readScalarInt(const void* ptr, bool is_i64) {
    return is_i64 ? static_cast<int32_t>(*static_cast<const int64_t*>(ptr)) : *static_cast<const int32_t*>(ptr);
}

__global__ void mtpGatherPreviousTargetTokenSingleKernel(const void* tokens_ptr,
                                                         const void* len_ptr,
                                                         int32_t     cols,
                                                         int32_t     fallback_token,
                                                         uint8_t     tokens_is_i64,
                                                         uint8_t     len_is_i64,
                                                         int32_t*    out_tokens) {
    if (tokens_ptr == nullptr || len_ptr == nullptr || cols <= 0) {
        out_tokens[0] = fallback_token;
        return;
    }
    int64_t len = len_is_i64 ? *static_cast<const int64_t*>(len_ptr) :
                               static_cast<int64_t>(*static_cast<const int32_t*>(len_ptr));
    int64_t col = len - 1;
    if (col < 0) {
        col = 0;
    } else if (col >= cols) {
        col = cols - 1;
    }
    out_tokens[0] = tokens_is_i64 ? static_cast<int32_t>(static_cast<const int64_t*>(tokens_ptr)[col]) :
                                    static_cast<const int32_t*>(tokens_ptr)[col];
}

__global__ void mtpGatherPreviousTargetTokensBatchKernel(const GatherTargetTokenRowDesc* __restrict__ rows,
                                                         int32_t  batch_size,
                                                         int32_t* __restrict__ out_tokens) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) {
        return;
    }
    const GatherTargetTokenRowDesc row = rows[b];
    if (row.tokens_ptr == nullptr || row.len_ptr == nullptr || row.cols <= 0) {
        out_tokens[b] = row.fallback_token;
        return;
    }
    int64_t len = row.len_is_i64 ? *static_cast<const int64_t*>(row.len_ptr) :
                                   static_cast<int64_t>(*static_cast<const int32_t*>(row.len_ptr));
    int64_t col = len - 1;
    if (col < 0) {
        col = 0;
    } else if (col >= row.cols) {
        col = row.cols - 1;
    }
    out_tokens[b] = row.tokens_is_i64 ? static_cast<int32_t>(static_cast<const int64_t*>(row.tokens_ptr)[col]) :
                                        static_cast<const int32_t*>(row.tokens_ptr)[col];
}

__global__ void mtpPrepareDecodeDraftInputSingleKernel(DecodeDraftRowDesc desc,
                                                       int32_t            factor,
                                                       const int32_t* __restrict__ pos_offsets,
                                                       int32_t* __restrict__ out_combo_tokens,
                                                       int32_t* __restrict__ out_sequence_lengths,
                                                       int32_t* __restrict__ out_prefix_lengths,
                                                       int32_t* __restrict__ out_input_lengths,
                                                       int32_t* __restrict__ out_lm_output_indexes,
                                                       int32_t* __restrict__ out_combo_position_ids) {
    const int32_t seq = desc.next_seq_len_ptr != nullptr ?
                            (readScalarInt(desc.next_seq_len_ptr, desc.seq_len_is_i64 != 0) - 1) :
                            desc.host_seq_len;
    if (threadIdx.x == 0) {
        const int32_t tok = desc.propose_ptr != nullptr ?
                                readScalarInt(desc.propose_ptr, desc.propose_is_i64 != 0) :
                                desc.host_token;
        out_combo_tokens[0]      = tok;
        out_sequence_lengths[0]  = seq;
        out_prefix_lengths[0]    = seq;
        out_lm_output_indexes[0] = 0;
        if (out_input_lengths != nullptr) {
            out_input_lengths[0] = desc.host_input_len;
        }
    }
    if (out_combo_position_ids != nullptr && factor > 0) {
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < factor; d += static_cast<int32_t>(blockDim.x)) {
            const int32_t off        = (pos_offsets != nullptr) ? pos_offsets[d] : 0;
            out_combo_position_ids[d] = seq + off;
        }
    }
}

__global__ void mtpPrepareDecodeDraftInputBatchKernel(const DecodeDraftRowDesc* __restrict__ rows,
                                                      const int32_t* __restrict__ pos_offsets,
                                                      int32_t batch_size,
                                                      int32_t factor,
                                                      int32_t eff_factor,
                                                      int32_t* __restrict__ out_combo_tokens,
                                                      int32_t* __restrict__ out_sequence_lengths,
                                                      int32_t* __restrict__ out_prefix_lengths,
                                                      int32_t* __restrict__ out_input_lengths,
                                                      int32_t* __restrict__ out_lm_output_indexes,
                                                      int32_t* __restrict__ out_combo_position_ids) {
    const int32_t total = batch_size * eff_factor;
    const int32_t idx   = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) {
        return;
    }
    const int32_t            b   = (eff_factor == 1) ? idx : (idx / eff_factor);
    const int32_t            d   = idx - b * eff_factor;
    const DecodeDraftRowDesc row = rows[b];
    const int32_t seq = row.next_seq_len_ptr != nullptr ?
                            (readScalarInt(row.next_seq_len_ptr, row.seq_len_is_i64 != 0) - 1) :
                            row.host_seq_len;
    if (d == 0) {
        const int32_t tok = row.propose_ptr != nullptr ?
                                readScalarInt(row.propose_ptr, row.propose_is_i64 != 0) :
                                row.host_token;
        out_combo_tokens[b]      = tok;
        out_sequence_lengths[b]  = seq;
        out_prefix_lengths[b]    = seq;
        out_lm_output_indexes[b] = b;
        if (out_input_lengths != nullptr) {
            out_input_lengths[b] = row.host_input_len;
        }
    }
    if (out_combo_position_ids != nullptr && factor > 0) {
        const int32_t off           = (pos_offsets != nullptr) ? pos_offsets[b * factor + d] : 0;
        out_combo_position_ids[idx] = seq + off;
    }
}

__global__ void mtpAdvanceDraftInputKernel(const int32_t* __restrict__ in_seq_len,
                                           int32_t* __restrict__ out_seq_len,
                                           int64_t seq_numel,
                                           const int32_t* __restrict__ in_pos,
                                           int32_t* __restrict__ out_pos,
                                           int64_t pos_numel) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < seq_numel) {
        out_seq_len[idx] = in_seq_len[idx] + 1;
    }
    if (in_pos != nullptr && out_pos != nullptr && idx < pos_numel) {
        out_pos[idx] = in_pos[idx] + 1;
    }
}

__global__ void mtpExpandPositionIdsFromStep0Kernel(const int32_t* __restrict__ base_pos,
                                                    int32_t* __restrict__ out_pos,
                                                    int32_t batch_size,
                                                    int32_t width,
                                                    int32_t factor,
                                                    int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t d   = idx % factor;
    const int64_t rem = idx / factor;
    const int64_t b   = rem / width;
    const int64_t w   = rem - b * width;
    out_pos[idx]      = base_pos[b * factor + d] + static_cast<int32_t>(w);
}

__global__ void mtpExpandPositionIdsFromPrefixKernel(const void* __restrict__ prefix_lengths,
                                                     bool prefix_is_i64,
                                                     const int32_t* __restrict__ offsets,
                                                     int32_t* __restrict__ out_pos,
                                                     int32_t width,
                                                     int32_t factor,
                                                     int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t d      = idx % factor;
    const int64_t rem    = idx / factor;
    const int64_t b      = rem / width;
    const int64_t w      = rem - b * width;
    const int32_t prefix = prefix_is_i64 ?
                               static_cast<int32_t>(static_cast<const int64_t*>(prefix_lengths)[b]) :
                               static_cast<const int32_t*>(prefix_lengths)[b];
    const int32_t off    = (offsets != nullptr) ? offsets[b * factor + d] : 0;
    out_pos[idx]         = prefix + off + static_cast<int32_t>(w);
}

__global__ void mtpBuildFixedWidthDraftOutputIndexesKernel(const void* __restrict__ accept_len,
                                                           bool    len_is_i64,
                                                           int32_t batch_size,
                                                           int32_t stride,
                                                           int32_t* __restrict__ out_indexes) {
    const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) {
        return;
    }
    int64_t len = len_is_i64 ? static_cast<const int64_t*>(accept_len)[b] :
                               static_cast<int64_t>(static_cast<const int32_t*>(accept_len)[b]);
    int64_t col = len - 1;
    if (col < 0) {
        col = 0;
    } else if (col >= stride) {
        col = stride - 1;
    }
    out_indexes[b] = static_cast<int32_t>(static_cast<int64_t>(b) * stride + col);
}

__global__ void mtpOverlayCacheSnapshotsSingleKernel(CacheSnapshotOverlayDesc desc,
                                                     int32_t* __restrict__ dst_phys,
                                                     int32_t num_groups,
                                                     int32_t batch_size,
                                                     int32_t dst_w,
                                                     int32_t* __restrict__ dst_kern,
                                                     int32_t num_kern_groups,
                                                     int32_t dst_kw) {
    const int64_t phys_elems = static_cast<int64_t>(num_groups) * dst_w;
    const int64_t kern_elems = (dst_kern != nullptr) ? (static_cast<int64_t>(num_kern_groups) * dst_kw) : 0;
    const int64_t total      = phys_elems + kern_elems;
    const int64_t tid        = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }
    if (tid < phys_elems) {
        const int64_t g             = tid / dst_w;
        const int64_t col           = tid - g * dst_w;
        const int64_t phys_g_stride = (desc.src_group_stride > 0) ? desc.src_group_stride : desc.src_w;
        const int32_t val =
            (col < desc.src_w && desc.src_blocks != nullptr) ? desc.src_blocks[g * phys_g_stride + col] : 0;
        dst_phys[(g * batch_size + desc.row_b) * dst_w + col] = val;
    } else {
        const int64_t krem          = tid - phys_elems;
        const int64_t g             = krem / dst_kw;
        const int64_t col           = krem - g * dst_kw;
        const int64_t kern_g_stride = (desc.src_kernel_group_stride > 0) ? desc.src_kernel_group_stride : desc.src_kw;
        const int32_t val           = (col < desc.src_kw && desc.src_kernel_blocks != nullptr) ?
                                          desc.src_kernel_blocks[g * kern_g_stride + col] :
                                          0;
        dst_kern[(g * batch_size + desc.row_b) * dst_kw + col] = val;
    }
}

__global__ void mtpOverlayCacheSnapshotsBatchKernel(const CacheSnapshotOverlayDesc* __restrict__ rows,
                                                    int32_t num_rows,
                                                    int32_t* __restrict__ dst_phys,
                                                    int32_t num_groups,
                                                    int32_t batch_size,
                                                    int32_t dst_w,
                                                    int32_t* __restrict__ dst_kern,
                                                    int32_t num_kern_groups,
                                                    int32_t dst_kw) {
    const int64_t phys_elems = static_cast<int64_t>(num_groups) * dst_w;
    const int64_t kern_elems = (dst_kern != nullptr) ? (static_cast<int64_t>(num_kern_groups) * dst_kw) : 0;
    const int64_t row_elems  = phys_elems + kern_elems;
    const int64_t total      = static_cast<int64_t>(num_rows) * row_elems;
    const int64_t tid        = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }
    const int64_t                    r    = tid / row_elems;
    const int64_t                    rem  = tid - r * row_elems;
    const CacheSnapshotOverlayDesc desc = rows[r];
    if (rem < phys_elems) {
        const int64_t g             = rem / dst_w;
        const int64_t col           = rem - g * dst_w;
        const int64_t phys_g_stride = (desc.src_group_stride > 0) ? desc.src_group_stride : desc.src_w;
        const int32_t val =
            (col < desc.src_w && desc.src_blocks != nullptr) ? desc.src_blocks[g * phys_g_stride + col] : 0;
        dst_phys[(g * batch_size + desc.row_b) * dst_w + col] = val;
    } else {
        const int64_t krem          = rem - phys_elems;
        const int64_t g             = krem / dst_kw;
        const int64_t col           = krem - g * dst_kw;
        const int64_t kern_g_stride = (desc.src_kernel_group_stride > 0) ? desc.src_kernel_group_stride : desc.src_kw;
        const int32_t val           = (col < desc.src_kw && desc.src_kernel_blocks != nullptr) ?
                                          desc.src_kernel_blocks[g * kern_g_stride + col] :
                                          0;
        dst_kern[(g * batch_size + desc.row_b) * dst_kw + col] = val;
    }
}

template<typename CopyVecT>
__global__ void mtpDispatchStateAndGatherHiddenKernel(const DispatchStateRowDesc* __restrict__ rows,
                                                      const int32_t* __restrict__ single_prev_ptr,
                                                      int32_t scalar_prev_fallback,
                                                      const void* __restrict__ accept_len,
                                                      bool    accept_is_i64,
                                                      const uint8_t* __restrict__ src_hidden,
                                                      uint8_t* __restrict__ dst_hidden,
                                                      int32_t* __restrict__ out_next_seq_len,
                                                      int32_t* __restrict__ out_prev_seq_len,
                                                      int32_t stride,
                                                      int64_t row_bytes) {
    const int32_t b        = static_cast<int32_t>(blockIdx.y);
    int32_t       prev_len = scalar_prev_fallback;
    if (rows != nullptr) {
        const DispatchStateRowDesc row = rows[b];
        prev_len = (row.prev_seq_len_ptr != nullptr) ? *row.prev_seq_len_ptr : row.host_prev_seq_len;
    } else if (single_prev_ptr != nullptr) {
        prev_len = *single_prev_ptr;
    }
    int64_t acc = accept_is_i64 ? static_cast<const int64_t*>(accept_len)[b] :
                                  static_cast<int64_t>(static_cast<const int32_t*>(accept_len)[b]);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (out_prev_seq_len != nullptr) {
            out_prev_seq_len[b] = prev_len;
        }
        out_next_seq_len[b] = prev_len + static_cast<int32_t>(acc);
    }
    int64_t col = acc - 1;
    if (col < 0) {
        col = 0;
    } else if (col >= stride) {
        col = stride - 1;
    }
    const int64_t vec_count = row_bytes / static_cast<int64_t>(sizeof(CopyVecT));
    const auto*   src_vec   = reinterpret_cast<const CopyVecT*>(
        src_hidden + (static_cast<int64_t>(b) * stride + col) * row_bytes);
    auto*       dst_vec    = reinterpret_cast<CopyVecT*>(dst_hidden + static_cast<int64_t>(b) * row_bytes);
    const int64_t step       = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < vec_count; idx += step) {
        dst_vec[idx] = src_vec[idx];
    }
}

__global__ void mtpCopyKvCacheSnapshotsKernel(const int32_t* __restrict__ src_phys,
                                              int32_t* __restrict__ dst_phys,
                                              int32_t num_phys_groups,
                                              int32_t batch_size,
                                              int32_t src_w,
                                              int32_t dst_w,
                                              const int32_t* __restrict__ src_kern,
                                              int32_t* __restrict__ dst_kern,
                                              int32_t num_kern_groups,
                                              int32_t src_kw,
                                              int32_t dst_kw) {
    const int64_t phys_total = static_cast<int64_t>(num_phys_groups) * batch_size * dst_w;
    const int64_t kern_total =
        (dst_kern != nullptr) ? (static_cast<int64_t>(num_kern_groups) * batch_size * dst_kw) : 0;
    const int64_t total      = phys_total + kern_total;
    const int64_t tid        = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }
    if (tid < phys_total) {
        const int64_t gb  = tid / dst_w;
        const int64_t col = tid - gb * dst_w;
        dst_phys[tid]     = (col < src_w && src_phys != nullptr) ? src_phys[gb * src_w + col] : 0;
    } else {
        const int64_t ktid = tid - phys_total;
        const int64_t gb   = ktid / dst_kw;
        const int64_t col  = ktid - gb * dst_kw;
        dst_kern[ktid]     = (col < src_kw && src_kern != nullptr) ? src_kern[gb * src_kw + col] : 0;
    }
}

__global__ void mtpApplyKvSnapshotPatchesKernel(const KvSnapshotPatchDesc* __restrict__ patches,
                                                int32_t num_patches,
                                                int32_t* __restrict__ dst_phys,
                                                int32_t batch_size,
                                                int32_t dst_w,
                                                int32_t* __restrict__ dst_kern,
                                                int32_t dst_kw) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_patches) {
        return;
    }
    const KvSnapshotPatchDesc p = patches[idx];
    if (p.is_kernel != 0) {
        if (dst_kern != nullptr) {
            dst_kern[(static_cast<int64_t>(p.g) * batch_size + p.b) * dst_kw + p.col] = p.val;
        }
    } else {
        if (dst_phys != nullptr) {
            dst_phys[(static_cast<int64_t>(p.g) * batch_size + p.b) * dst_w + p.col] = p.val;
        }
    }
}

__global__ void mtpGreedyAcceptKernel(const int32_t* __restrict__ draft_tokens,
                                      const int32_t* __restrict__ target_tokens,
                                      const bool* __restrict__ force_mask,
                                      bool    all_force,
                                      int32_t batch_size,
                                      int32_t gamma,
                                      int32_t draft_col_offset,
                                      int32_t draft_row_stride,
                                      int32_t target_col_stride,
                                      int32_t* __restrict__ out_accept_tokens,
                                      int32_t* __restrict__ out_accept_len,
                                      int32_t* __restrict__ out_lm_output_indexes,
                                      int32_t cap_lm_output_indexes,
                                      int32_t* __restrict__ out_draft_prefill_input_ids,
                                      int32_t cap_draft_input_ids) {
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t width  = gamma + 1;
    const int64_t live_tokens = static_cast<int64_t>(batch_size) * width;

    for (int64_t b64 = tid; b64 < batch_size; b64 += stride) {
        const int32_t  b = static_cast<int32_t>(b64);
        const int32_t* draft_row =
            draft_tokens + b64 * draft_row_stride + draft_col_offset;
        const int32_t* target_row = target_tokens + (b64 * width) * target_col_stride
                                    + (target_col_stride - 1);
        int32_t* out_row = out_accept_tokens + b64 * width;
        int32_t* draft_in_row =
            (out_draft_prefill_input_ids != nullptr) ? (out_draft_prefill_input_ids + b64 * width) : nullptr;

        int32_t accept_len = 1;
        const bool forced  = all_force || (force_mask != nullptr && force_mask[b]);
        if (forced) {
            for (int32_t c = 0; c < gamma; ++c) {
                const int32_t raw_tok = draft_row[c];
                const int32_t tok     = raw_tok < 0 ? 0 : raw_tok;
                out_row[c]            = tok;
                if (draft_in_row != nullptr) {
                    draft_in_row[c] = tok;
                }
            }
            const int32_t raw_bonus = target_row[static_cast<int64_t>(gamma) * target_col_stride];
            const int32_t bonus     = raw_bonus < 0 ? 0 : raw_bonus;
            out_row[gamma]          = bonus;
            if (draft_in_row != nullptr) {
                draft_in_row[gamma] = bonus;
            }
            accept_len = width;
        } else {
            bool matched = true;
            for (int32_t c = 0; c < width; ++c) {
                int32_t tok = 0;
                if (matched) {
                    const int32_t t = target_row[static_cast<int64_t>(c) * target_col_stride];
                    tok             = t < 0 ? 0 : t;
                    if (c < gamma) {
                        if (t == draft_row[c]) {
                            ++accept_len;
                        } else {
                            matched = false;
                        }
                    }
                }
                out_row[c] = tok;
                if (draft_in_row != nullptr) {
                    draft_in_row[c] = tok;
                }
            }
        }
        out_accept_len[b] = accept_len;
        if (out_lm_output_indexes != nullptr) {
            out_lm_output_indexes[b] = b * width + accept_len - 1;
        }
    }

    if (out_lm_output_indexes != nullptr && cap_lm_output_indexes > batch_size) {
        for (int64_t i = tid + batch_size; i < cap_lm_output_indexes; i += stride) {
            out_lm_output_indexes[i] = 0;
        }
    }
    if (out_draft_prefill_input_ids != nullptr && cap_draft_input_ids > live_tokens) {
        for (int64_t i = tid + live_tokens; i < cap_draft_input_ids; i += stride) {
            out_draft_prefill_input_ids[i] = 0;
        }
    }
}

const void* stageHostBuffer(const void*                 host_ptr,
                            size_t                      bytes,
                            const at::Device&           device,
                            MtpPinnedScratchPool*       scratch,
                            std::vector<torch::Tensor>* sync_hold) {
    if (bytes == 0) {
        return nullptr;
    }
    if (scratch != nullptr) {
        return scratch->stageAndCopyAsync(host_ptr, bytes, device, sync_hold);
    }
    // Fallback when no pool is supplied: stage synchronously via pinned host + device pair
    // held in sync_hold until copy finishes.
    auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    auto pinned =
        torch::empty({static_cast<int64_t>(bytes)}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
    std::memcpy(pinned.data_ptr(), host_ptr, bytes);
    auto dev = torch::empty({static_cast<int64_t>(bytes)}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    const cudaError_t copy_err =
        cudaMemcpyAsync(dev.data_ptr(), pinned.data_ptr(), bytes, cudaMemcpyHostToDevice, stream);
    RTP_LLM_CHECK_WITH_INFO(copy_err == cudaSuccess,
                            "fallback cudaMemcpyAsync failed: %s",
                            cudaGetErrorString(copy_err));
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    RTP_LLM_CHECK_WITH_INFO(sync_err == cudaSuccess,
                            "fallback cudaStreamSynchronize failed: %s",
                            cudaGetErrorString(sync_err));
    if (sync_hold != nullptr) {
        sync_hold->push_back(dev);
    }
    return dev.data_ptr();
}

}  // namespace

struct MtpPinnedScratchPool::Impl {
    struct Slot {
        torch::Tensor pinned_host;
        torch::Tensor dev_buf;
        cudaEvent_t   done_event     = nullptr;
        int           device_index   = -1;
        bool          event_recorded = false;

        ~Slot() {
            if (done_event != nullptr) {
                (void)cudaEventDestroy(done_event);
                done_event = nullptr;
            }
        }
    };

    std::mutex                        mu;
    std::vector<std::unique_ptr<Slot>> slots;
    size_t                            cursor = 0;

    const void* stageAndCopyAsync(const void*                 src_host,
                                  size_t                      bytes,
                                  const at::Device&           device,
                                  std::vector<torch::Tensor>* capture_hold) {
        if (bytes == 0) {
            return nullptr;
        }
        c10::cuda::CUDAGuard device_guard(device);
        const int            dev_idx        = device.index();
        cudaStream_t         stream         = at::cuda::getCurrentCUDAStream(dev_idx).stream();
        cudaStreamCaptureStatus cap_status  = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            auto pinned = torch::empty(
                {static_cast<int64_t>(bytes)}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
            std::memcpy(pinned.data_ptr(), src_host, bytes);
            auto dev =
                torch::empty({static_cast<int64_t>(bytes)}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
            const cudaError_t err =
                cudaMemcpyAsync(dev.data_ptr(), pinned.data_ptr(), bytes, cudaMemcpyHostToDevice, stream);
            RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess,
                                    "capture stageAndCopyAsync cudaMemcpyAsync failed: %s",
                                    cudaGetErrorString(err));
            if (capture_hold != nullptr) {
                capture_hold->push_back(pinned);
                capture_hold->push_back(dev);
            }
            return dev.data_ptr();
        }

        std::lock_guard<std::mutex> lock(mu);
        Slot*                       chosen = nullptr;
        if (!slots.empty()) {
            const size_t n = slots.size();
            for (size_t i = 0; i < n; ++i) {
                const size_t idx  = (cursor + i) % n;
                Slot*        cand = slots[idx].get();
                if (cand->device_index != dev_idx) {
                    continue;
                }
                if (!cand->event_recorded || cudaEventQuery(cand->done_event) == cudaSuccess) {
                    cand->event_recorded = false;
                    chosen               = cand;
                    cursor               = (idx + 1) % n;
                    break;
                }
            }
        }
        if (chosen == nullptr) {
            if (slots.size() < kMaxScratchSlots) {
                auto new_slot          = std::make_unique<Slot>();
                new_slot->device_index = dev_idx;
                const cudaError_t ev_err =
                    cudaEventCreateWithFlags(&new_slot->done_event, cudaEventDisableTiming);
                RTP_LLM_CHECK_WITH_INFO(ev_err == cudaSuccess,
                                        "cudaEventCreateWithFlags failed: %s",
                                        cudaGetErrorString(ev_err));
                chosen = new_slot.get();
                slots.push_back(std::move(new_slot));
                cursor = 0;
            } else {
                for (size_t i = 0; i < slots.size(); ++i) {
                    const size_t idx  = (cursor + i) % slots.size();
                    Slot*        cand = slots[idx].get();
                    if (cand->device_index == dev_idx) {
                        if (cand->event_recorded) {
                            const cudaError_t sync_err = cudaEventSynchronize(cand->done_event);
                            RTP_LLM_CHECK_WITH_INFO(sync_err == cudaSuccess,
                                                    "cudaEventSynchronize failed: %s",
                                                    cudaGetErrorString(sync_err));
                            cand->event_recorded = false;
                        }
                        chosen = cand;
                        cursor = (idx + 1) % slots.size();
                        break;
                    }
                }
                if (chosen == nullptr) {
                    auto new_slot          = std::make_unique<Slot>();
                    new_slot->device_index = dev_idx;
                    const cudaError_t ev_err =
                        cudaEventCreateWithFlags(&new_slot->done_event, cudaEventDisableTiming);
                    RTP_LLM_CHECK_WITH_INFO(ev_err == cudaSuccess,
                                            "cudaEventCreateWithFlags failed: %s",
                                            cudaGetErrorString(ev_err));
                    chosen = new_slot.get();
                    slots.push_back(std::move(new_slot));
                }
            }
        }

        const size_t alloc_bytes = roundUpPow2(bytes);
        if (!chosen->pinned_host.defined() || static_cast<size_t>(chosen->pinned_host.numel()) < bytes) {
            chosen->pinned_host = torch::empty(
                {static_cast<int64_t>(alloc_bytes)}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
        }
        if (!chosen->dev_buf.defined() || static_cast<size_t>(chosen->dev_buf.numel()) < bytes) {
            chosen->dev_buf = torch::empty(
                {static_cast<int64_t>(alloc_bytes)}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
        }
        std::memcpy(chosen->pinned_host.data_ptr(), src_host, bytes);
        const cudaError_t copy_err = cudaMemcpyAsync(
            chosen->dev_buf.data_ptr(), chosen->pinned_host.data_ptr(), bytes, cudaMemcpyHostToDevice, stream);
        RTP_LLM_CHECK_WITH_INFO(copy_err == cudaSuccess,
                                "stageAndCopyAsync cudaMemcpyAsync failed: %s",
                                cudaGetErrorString(copy_err));
        const cudaError_t rec_err = cudaEventRecord(chosen->done_event, stream);
        RTP_LLM_CHECK_WITH_INFO(rec_err == cudaSuccess,
                                "cudaEventRecord failed: %s",
                                cudaGetErrorString(rec_err));
        chosen->event_recorded = true;
        return chosen->dev_buf.data_ptr();
    }

    void prewarm(const at::Device& device, size_t min_bytes, size_t slot_count) {
        if (!device.is_cuda() || min_bytes == 0 || slot_count == 0) {
            return;
        }
        c10::cuda::CUDAGuard device_guard(device);
        const int            dev_idx     = device.index();
        const size_t         alloc_bytes = roundUpPow2(min_bytes);
        const size_t         target_cap  = std::min(slot_count, kMaxScratchSlots);
        std::lock_guard<std::mutex> lock(mu);
        size_t existing = 0;
        for (const auto& slot : slots) {
            if (slot->device_index == dev_idx) {
                ++existing;
            }
        }
        while (existing < target_cap && slots.size() < kMaxScratchSlots) {
            auto new_slot          = std::make_unique<Slot>();
            new_slot->device_index = dev_idx;
            const cudaError_t ev_err =
                cudaEventCreateWithFlags(&new_slot->done_event, cudaEventDisableTiming);
            RTP_LLM_CHECK_WITH_INFO(ev_err == cudaSuccess,
                                    "cudaEventCreateWithFlags failed: %s",
                                    cudaGetErrorString(ev_err));
            new_slot->pinned_host = torch::empty(
                {static_cast<int64_t>(alloc_bytes)}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
            new_slot->dev_buf = torch::empty(
                {static_cast<int64_t>(alloc_bytes)}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
            slots.push_back(std::move(new_slot));
            ++existing;
        }
    }
};

MtpPinnedScratchPool::MtpPinnedScratchPool() : impl_(std::make_unique<Impl>()) {}
MtpPinnedScratchPool::~MtpPinnedScratchPool() = default;

const void* MtpPinnedScratchPool::stageAndCopyAsync(const void*                 src_host,
                                                    size_t                      bytes,
                                                    const at::Device&           device,
                                                    std::vector<torch::Tensor>* capture_hold) {
    return impl_->stageAndCopyAsync(src_host, bytes, device, capture_hold);
}

void MtpPinnedScratchPool::prewarm(const at::Device& device, size_t min_bytes, size_t slot_count) {
    impl_->prewarm(device, min_bytes, slot_count);
}

void invokeMtpGatherPreviousTargetTokens(const std::vector<GatherTargetTokenRowDesc>& rows,
                                         torch::Tensor&                             out_tokens,
                                         MtpPinnedScratchPool*                      scratch) {
    const int32_t batch_size = static_cast<int32_t>(rows.size());
    if (batch_size == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(out_tokens.defined() && out_tokens.is_cuda() && out_tokens.scalar_type() == torch::kInt32
                                && out_tokens.is_contiguous() && out_tokens.numel() >= batch_size,
                            "out_tokens must be contiguous CUDA int32 of size >= batch_size");
    const auto           device = out_tokens.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    if (batch_size == 1) {
        const auto& r = rows[0];
        mtpGatherPreviousTargetTokenSingleKernel<<<1, 1, 0, stream>>>(r.tokens_ptr,
                                                                        r.len_ptr,
                                                                        r.cols,
                                                                        r.fallback_token,
                                                                        r.tokens_is_i64,
                                                                        r.len_is_i64,
                                                                        out_tokens.data_ptr<int32_t>());
        return;
    }
    std::vector<torch::Tensor> hold;
    const auto* dev_rows = static_cast<const GatherTargetTokenRowDesc*>(
        stageHostBuffer(rows.data(), rows.size() * sizeof(GatherTargetTokenRowDesc), device, scratch, &hold));
    constexpr int32_t kThreads = 128;
    const int32_t     blocks   = (batch_size + kThreads - 1) / kThreads;
    mtpGatherPreviousTargetTokensBatchKernel<<<blocks, kThreads, 0, stream>>>(
        dev_rows, batch_size, out_tokens.data_ptr<int32_t>());
}

void invokeMtpPrepareDecodeDraftInput(const std::vector<DecodeDraftRowDesc>& rows,
                                      int                                    factor,
                                      const std::vector<int32_t>*            pos_offsets,
                                      torch::Tensor&                         out_combo_tokens,
                                      torch::Tensor&                         out_sequence_lengths,
                                      torch::Tensor&                         out_prefix_lengths,
                                      torch::Tensor*                         out_input_lengths,
                                      torch::Tensor&                         out_lm_output_indexes,
                                      torch::Tensor*                         out_combo_position_ids,
                                      MtpPinnedScratchPool*                  scratch) {
    const int32_t batch_size = static_cast<int32_t>(rows.size());
    if (batch_size == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(out_combo_tokens.is_cuda() && out_sequence_lengths.is_cuda()
                                && out_prefix_lengths.is_cuda() && out_lm_output_indexes.is_cuda(),
                            "invokeMtpPrepareDecodeDraftInput outputs must reside on CUDA");
    const auto           device   = out_combo_tokens.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    int32_t*             in_len_p = (out_input_lengths != nullptr && out_input_lengths->defined()) ?
                                        out_input_lengths->data_ptr<int32_t>() :
                                        nullptr;
    int32_t*             pos_p    = (out_combo_position_ids != nullptr && out_combo_position_ids->defined()) ?
                                        out_combo_position_ids->data_ptr<int32_t>() :
                                        nullptr;
    const bool has_offsets = (pos_p != nullptr && pos_offsets != nullptr && !pos_offsets->empty() && factor > 0);
    if (has_offsets) {
        RTP_LLM_CHECK_WITH_INFO(static_cast<int32_t>(pos_offsets->size()) == batch_size * factor,
                                "pos_offsets size mismatch in invokeMtpPrepareDecodeDraftInput");
    }

    std::vector<torch::Tensor> hold;
    if (batch_size == 1) {
        const int32_t* dev_offsets = nullptr;
        if (has_offsets) {
            dev_offsets = static_cast<const int32_t*>(stageHostBuffer(
                pos_offsets->data(), pos_offsets->size() * sizeof(int32_t), device, scratch, &hold));
        }
        const int32_t threads = (pos_p != nullptr && factor > 1) ? std::min<int32_t>(factor, 256) : 1;
        mtpPrepareDecodeDraftInputSingleKernel<<<1, threads, 0, stream>>>(
            rows[0],
            factor,
            dev_offsets,
            out_combo_tokens.data_ptr<int32_t>(),
            out_sequence_lengths.data_ptr<int32_t>(),
            out_prefix_lengths.data_ptr<int32_t>(),
            in_len_p,
            out_lm_output_indexes.data_ptr<int32_t>(),
            pos_p);
        return;
    }

    const DecodeDraftRowDesc* dev_rows    = nullptr;
    const int32_t*            dev_offsets = nullptr;
    const size_t              rows_bytes  = rows.size() * sizeof(DecodeDraftRowDesc);
    if (!has_offsets) {
        dev_rows = static_cast<const DecodeDraftRowDesc*>(
            stageHostBuffer(rows.data(), rows_bytes, device, scratch, &hold));
    } else {
        const size_t off_bytes = pos_offsets->size() * sizeof(int32_t);
        std::vector<uint8_t> packed(rows_bytes + off_bytes);
        std::memcpy(packed.data(), rows.data(), rows_bytes);
        std::memcpy(packed.data() + rows_bytes, pos_offsets->data(), off_bytes);
        const auto* base = static_cast<const uint8_t*>(
            stageHostBuffer(packed.data(), packed.size(), device, scratch, &hold));
        dev_rows    = reinterpret_cast<const DecodeDraftRowDesc*>(base);
        dev_offsets = reinterpret_cast<const int32_t*>(base + rows_bytes);
    }

    const int32_t     eff_factor = (pos_p != nullptr && factor > 0) ? factor : 1;
    const int32_t     total      = batch_size * eff_factor;
    constexpr int32_t kThreads   = 256;
    const int32_t     blocks     = (total + kThreads - 1) / kThreads;
    mtpPrepareDecodeDraftInputBatchKernel<<<blocks, kThreads, 0, stream>>>(
        dev_rows,
        dev_offsets,
        batch_size,
        factor,
        eff_factor,
        out_combo_tokens.data_ptr<int32_t>(),
        out_sequence_lengths.data_ptr<int32_t>(),
        out_prefix_lengths.data_ptr<int32_t>(),
        in_len_p,
        out_lm_output_indexes.data_ptr<int32_t>(),
        pos_p);
}

void invokeMtpAdvanceDraftInput(const torch::Tensor& in_seq_len,
                                const torch::Tensor& in_pos,
                                torch::Tensor&       out_seq_len,
                                torch::Tensor&       out_pos) {
    RTP_LLM_CHECK_WITH_INFO(in_seq_len.defined() && in_seq_len.is_cuda()
                                && in_seq_len.scalar_type() == torch::kInt32 && in_seq_len.is_contiguous(),
                            "in_seq_len must be contiguous CUDA int32");
    const int64_t seq_numel = in_seq_len.numel();
    const bool    has_pos   = in_pos.defined() && in_pos.numel() > 0;
    const int64_t pos_numel = has_pos ? in_pos.numel() : 0;
    const int64_t total     = std::max(seq_numel, pos_numel);
    if (total == 0) {
        return;
    }
    const auto           device = in_seq_len.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    constexpr int64_t    kThreads = 256;
    const int32_t        blocks   = static_cast<int32_t>((total + kThreads - 1) / kThreads);
    mtpAdvanceDraftInputKernel<<<blocks, kThreads, 0, stream>>>(
        in_seq_len.data_ptr<int32_t>(),
        out_seq_len.data_ptr<int32_t>(),
        seq_numel,
        has_pos ? in_pos.data_ptr<int32_t>() : nullptr,
        has_pos ? out_pos.data_ptr<int32_t>() : nullptr,
        pos_numel);
}

void invokeMtpExpandPositionIdsFromStep0(const torch::Tensor& base_pos,
                                         int                  batch_size,
                                         int                  width,
                                         int                  factor,
                                         torch::Tensor&       out_pos) {
    const int64_t total = static_cast<int64_t>(batch_size) * width * factor;
    if (total <= 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(base_pos.defined() && base_pos.is_cuda() && base_pos.scalar_type() == torch::kInt32
                                && base_pos.is_contiguous()
                                && base_pos.numel() >= static_cast<int64_t>(batch_size) * factor,
                            "base_pos must be contiguous CUDA int32 of size >= batch_size * factor");
    RTP_LLM_CHECK_WITH_INFO(out_pos.defined() && out_pos.is_cuda() && out_pos.scalar_type() == torch::kInt32
                                && out_pos.is_contiguous() && out_pos.numel() >= total,
                            "out_pos must be contiguous CUDA int32 of size >= batch_size * width * factor");
    const auto           device = out_pos.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    constexpr int64_t    kThreads = 256;
    const int32_t        blocks   = static_cast<int32_t>((total + kThreads - 1) / kThreads);
    mtpExpandPositionIdsFromStep0Kernel<<<blocks, kThreads, 0, stream>>>(
        base_pos.data_ptr<int32_t>(), out_pos.data_ptr<int32_t>(), batch_size, width, factor, total);
}

void invokeMtpExpandPositionIdsFromPrefix(const torch::Tensor&        prefix_lengths,
                                          const std::vector<int32_t>* pos_offsets,
                                          int                         width,
                                          int                         factor,
                                          torch::Tensor&              out_pos,
                                          MtpPinnedScratchPool*       scratch) {
    const int32_t batch_size = static_cast<int32_t>(prefix_lengths.numel());
    const int64_t total      = static_cast<int64_t>(batch_size) * width * factor;
    if (total <= 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(prefix_lengths.is_cuda() && prefix_lengths.is_contiguous()
                                && (prefix_lengths.scalar_type() == torch::kInt32
                                    || prefix_lengths.scalar_type() == torch::kInt64),
                            "prefix_lengths must be contiguous CUDA int32/int64");
    RTP_LLM_CHECK_WITH_INFO(out_pos.defined() && out_pos.is_cuda() && out_pos.scalar_type() == torch::kInt32
                                && out_pos.is_contiguous() && out_pos.numel() >= total,
                            "out_pos must be contiguous CUDA int32");
    const auto                 device = out_pos.device();
    c10::cuda::CUDAGuard       guard(device);
    cudaStream_t               stream       = at::cuda::getCurrentCUDAStream(device.index()).stream();
    const bool                 is_i64       = (prefix_lengths.scalar_type() == torch::kInt64);
    const int32_t*             dev_offsets = nullptr;
    std::vector<torch::Tensor> hold;
    if (pos_offsets != nullptr && !pos_offsets->empty()) {
        RTP_LLM_CHECK_WITH_INFO(static_cast<int32_t>(pos_offsets->size()) == batch_size * factor,
                                "pos_offsets size must match batch_size * factor");
        dev_offsets = static_cast<const int32_t*>(
            stageHostBuffer(pos_offsets->data(), pos_offsets->size() * sizeof(int32_t), device, scratch, &hold));
    }
    constexpr int64_t kThreads = 256;
    const int32_t     blocks   = static_cast<int32_t>((total + kThreads - 1) / kThreads);
    mtpExpandPositionIdsFromPrefixKernel<<<blocks, kThreads, 0, stream>>>(
        prefix_lengths.data_ptr(), is_i64, dev_offsets, out_pos.data_ptr<int32_t>(), width, factor, total);
}

void invokeMtpBuildFixedWidthDraftOutputIndexes(const torch::Tensor& accept_len,
                                                int                  stride,
                                                torch::Tensor&       out_indexes) {
    const int32_t batch_size = static_cast<int32_t>(accept_len.numel());
    if (batch_size <= 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(accept_len.is_cuda() && accept_len.is_contiguous()
                                && (accept_len.scalar_type() == torch::kInt32
                                    || accept_len.scalar_type() == torch::kInt64),
                            "accept_len must be contiguous CUDA int32/int64");
    RTP_LLM_CHECK_WITH_INFO(out_indexes.is_cuda() && out_indexes.is_contiguous()
                                && out_indexes.scalar_type() == torch::kInt32
                                && out_indexes.numel() >= batch_size,
                            "out_indexes must be contiguous CUDA int32");
    const auto           device = out_indexes.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    constexpr int32_t    kThreads = 128;
    const int32_t        blocks   = (batch_size + kThreads - 1) / kThreads;
    mtpBuildFixedWidthDraftOutputIndexesKernel<<<blocks, kThreads, 0, stream>>>(
        accept_len.data_ptr(),
        accept_len.scalar_type() == torch::kInt64,
        batch_size,
        stride,
        out_indexes.data_ptr<int32_t>());
}

void invokeMtpOverlayCacheSnapshots(const std::vector<CacheSnapshotOverlayDesc>& rows,
                                    torch::Tensor&                             dst_blocks,
                                    torch::Tensor*                             dst_kernel_blocks,
                                    MtpPinnedScratchPool*                      scratch) {
    const int32_t num_rows = static_cast<int32_t>(rows.size());
    if (num_rows == 0 || !dst_blocks.defined() || dst_blocks.numel() == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(dst_blocks.is_cuda() && dst_blocks.is_contiguous() && dst_blocks.dim() == 3
                                && dst_blocks.scalar_type() == torch::kInt32,
                            "dst_blocks must be contiguous 3D CUDA int32");
    const int32_t num_groups = static_cast<int32_t>(dst_blocks.size(0));
    const int32_t batch_size = static_cast<int32_t>(dst_blocks.size(1));
    const int32_t dst_w      = static_cast<int32_t>(dst_blocks.size(2));

    const bool has_kern = (dst_kernel_blocks != nullptr && dst_kernel_blocks->defined()
                           && dst_kernel_blocks->numel() > 0);
    int32_t    num_kg   = 0;
    int32_t    dst_kw   = 0;
    int32_t*   kern_ptr = nullptr;
    if (has_kern) {
        RTP_LLM_CHECK_WITH_INFO(dst_kernel_blocks->is_cuda() && dst_kernel_blocks->is_contiguous()
                                    && dst_kernel_blocks->dim() == 3
                                    && dst_kernel_blocks->scalar_type() == torch::kInt32,
                                "dst_kernel_blocks must be contiguous 3D CUDA int32");
        num_kg   = static_cast<int32_t>(dst_kernel_blocks->size(0));
        dst_kw   = static_cast<int32_t>(dst_kernel_blocks->size(2));
        kern_ptr = dst_kernel_blocks->data_ptr<int32_t>();
    }

    const auto           device = dst_blocks.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    constexpr int64_t    kThreads = 256;
    if (num_rows == 1) {
        const int64_t total  = static_cast<int64_t>(num_groups) * dst_w + static_cast<int64_t>(num_kg) * dst_kw;
        const int32_t blocks = static_cast<int32_t>((total + kThreads - 1) / kThreads);
        if (blocks > 0) {
            mtpOverlayCacheSnapshotsSingleKernel<<<blocks, kThreads, 0, stream>>>(
                rows[0],
                dst_blocks.data_ptr<int32_t>(),
                num_groups,
                batch_size,
                dst_w,
                kern_ptr,
                num_kg,
                dst_kw);
        }
        return;
    }

    std::vector<torch::Tensor> hold;
    const auto* dev_rows = static_cast<const CacheSnapshotOverlayDesc*>(
        stageHostBuffer(rows.data(), rows.size() * sizeof(CacheSnapshotOverlayDesc), device, scratch, &hold));
    const int64_t row_elems = static_cast<int64_t>(num_groups) * dst_w + static_cast<int64_t>(num_kg) * dst_kw;
    const int64_t total     = static_cast<int64_t>(num_rows) * row_elems;
    const int32_t blocks    = static_cast<int32_t>((total + kThreads - 1) / kThreads);
    if (blocks > 0) {
        mtpOverlayCacheSnapshotsBatchKernel<<<blocks, kThreads, 0, stream>>>(
            dev_rows,
            num_rows,
            dst_blocks.data_ptr<int32_t>(),
            num_groups,
            batch_size,
            dst_w,
            kern_ptr,
            num_kg,
            dst_kw);
    }
}

void invokeMtpDispatchStateAndGatherHidden(const std::vector<DispatchStateRowDesc>& rows,
                                           const torch::Tensor&                     accept_len,
                                           const torch::Tensor&                     draft_all_hidden,
                                           int                                      stride,
                                           torch::Tensor&                           out_next_seq_len,
                                           torch::Tensor&                           out_last_hidden,
                                           torch::Tensor*                           out_prev_seq_len,
                                           MtpPinnedScratchPool*                    scratch) {
    const int32_t batch_size = static_cast<int32_t>(rows.size());
    if (batch_size == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(accept_len.is_cuda() && accept_len.is_contiguous()
                                && (accept_len.scalar_type() == torch::kInt32
                                    || accept_len.scalar_type() == torch::kInt64)
                                && accept_len.numel() >= batch_size,
                            "accept_len must be contiguous CUDA int32/int64");
    RTP_LLM_CHECK_WITH_INFO(out_next_seq_len.is_cuda() && out_next_seq_len.is_contiguous()
                                && out_next_seq_len.numel() >= batch_size,
                            "out_next_seq_len must be contiguous CUDA int32");
    int32_t* out_prev_ptr = nullptr;
    if (out_prev_seq_len != nullptr && out_prev_seq_len->defined()) {
        RTP_LLM_CHECK_WITH_INFO(out_prev_seq_len->is_cuda() && out_prev_seq_len->is_contiguous()
                                    && out_prev_seq_len->scalar_type() == torch::kInt32
                                    && out_prev_seq_len->numel() >= batch_size,
                                "out_prev_seq_len must be contiguous CUDA int32");
        out_prev_ptr = out_prev_seq_len->data_ptr<int32_t>();
    }

    const bool has_hidden = draft_all_hidden.defined() && draft_all_hidden.numel() > 0 && out_last_hidden.defined()
                            && out_last_hidden.numel() > 0;
    int64_t row_bytes = 0;
    const uint8_t* src_u8 = nullptr;
    uint8_t*       dst_u8 = nullptr;
    if (has_hidden) {
        RTP_LLM_CHECK_WITH_INFO(draft_all_hidden.is_cuda() && draft_all_hidden.is_contiguous()
                                    && out_last_hidden.is_cuda() && out_last_hidden.is_contiguous(),
                                "hidden tensors must be contiguous CUDA");
        const int64_t elem_size = static_cast<int64_t>(draft_all_hidden.element_size());
        const int64_t hidden_dim =
            out_last_hidden.dim() >= 2 ? out_last_hidden.size(-1) : out_last_hidden.numel() / batch_size;
        row_bytes = hidden_dim * elem_size;
        RTP_LLM_CHECK_WITH_INFO(
            draft_all_hidden.numel() * elem_size >= static_cast<int64_t>(batch_size) * stride * row_bytes
                && out_last_hidden.numel() * elem_size >= static_cast<int64_t>(batch_size) * row_bytes,
            "hidden buffer shape mismatch in invokeMtpDispatchStateAndGatherHidden");
        src_u8 = static_cast<const uint8_t*>(draft_all_hidden.data_ptr());
        dst_u8 = static_cast<uint8_t*>(out_last_hidden.data_ptr());
    }

    const auto           device = out_next_seq_len.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(device.index()).stream();

    const DispatchStateRowDesc* dev_rows        = nullptr;
    const int32_t*              single_prev_ptr = nullptr;
    int32_t                     scalar_prev0    = 0;
    std::vector<torch::Tensor>  hold;
    if (batch_size == 1) {
        single_prev_ptr = rows[0].prev_seq_len_ptr;
        scalar_prev0    = rows[0].host_prev_seq_len;
    } else {
        dev_rows = static_cast<const DispatchStateRowDesc*>(
            stageHostBuffer(rows.data(), rows.size() * sizeof(DispatchStateRowDesc), device, scratch, &hold));
    }

    const bool acc_i64 = (accept_len.scalar_type() == torch::kInt64);
    if (!has_hidden || row_bytes == 0) {
        const dim3 grid(1, static_cast<unsigned int>(batch_size));
        mtpDispatchStateAndGatherHiddenKernel<uint8_t><<<grid, 1, 0, stream>>>(
            dev_rows,
            single_prev_ptr,
            scalar_prev0,
            accept_len.data_ptr(),
            acc_i64,
            nullptr,
            nullptr,
            out_next_seq_len.data_ptr<int32_t>(),
            out_prev_ptr,
            stride,
            0);
        return;
    }

    const bool    align16 = ((reinterpret_cast<uintptr_t>(src_u8) & 15) == 0)
                            && ((reinterpret_cast<uintptr_t>(dst_u8) & 15) == 0) && ((row_bytes & 15) == 0);
    const bool    align4 = !align16 && ((reinterpret_cast<uintptr_t>(src_u8) & 3) == 0)
                           && ((reinterpret_cast<uintptr_t>(dst_u8) & 3) == 0) && ((row_bytes & 3) == 0);
    const int64_t vec_bytes      = align16 ? 16 : (align4 ? 4 : 1);
    const int64_t vec_count      = std::max<int64_t>(1, row_bytes / vec_bytes);
    constexpr int kThreads       = 256;
    const int     blocks_per_row = static_cast<int>(std::min<int64_t>(64, (vec_count + kThreads - 1) / kThreads));
    const dim3    grid(blocks_per_row, static_cast<unsigned int>(batch_size));

    if (align16) {
        mtpDispatchStateAndGatherHiddenKernel<uint4><<<grid, kThreads, 0, stream>>>(
            dev_rows,
            single_prev_ptr,
            scalar_prev0,
            accept_len.data_ptr(),
            acc_i64,
            src_u8,
            dst_u8,
            out_next_seq_len.data_ptr<int32_t>(),
            out_prev_ptr,
            stride,
            row_bytes);
    } else if (align4) {
        mtpDispatchStateAndGatherHiddenKernel<uint32_t><<<grid, kThreads, 0, stream>>>(
            dev_rows,
            single_prev_ptr,
            scalar_prev0,
            accept_len.data_ptr(),
            acc_i64,
            src_u8,
            dst_u8,
            out_next_seq_len.data_ptr<int32_t>(),
            out_prev_ptr,
            stride,
            row_bytes);
    } else {
        mtpDispatchStateAndGatherHiddenKernel<uint8_t><<<grid, kThreads, 0, stream>>>(
            dev_rows,
            single_prev_ptr,
            scalar_prev0,
            accept_len.data_ptr(),
            acc_i64,
            src_u8,
            dst_u8,
            out_next_seq_len.data_ptr<int32_t>(),
            out_prev_ptr,
            stride,
            row_bytes);
    }
}

void invokeMtpCopyPatchKvCacheSnapshots(const torch::Tensor&                    src_phys,
                                        torch::Tensor&                          dst_phys,
                                        const torch::Tensor&                    src_kern,
                                        torch::Tensor*                          dst_kern,
                                        const std::vector<KvSnapshotPatchDesc>& patches,
                                        MtpPinnedScratchPool*                   scratch) {
    if (!dst_phys.defined() || dst_phys.numel() == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(dst_phys.is_cuda() && dst_phys.is_contiguous() && dst_phys.dim() == 3
                                && dst_phys.scalar_type() == torch::kInt32,
                            "dst_phys must be contiguous 3D CUDA int32");
    const int32_t num_phys_groups = static_cast<int32_t>(dst_phys.size(0));
    const int32_t batch_size      = static_cast<int32_t>(dst_phys.size(1));
    const int32_t dst_w           = static_cast<int32_t>(dst_phys.size(2));
    const bool    has_src_phys    = src_phys.defined() && src_phys.numel() > 0;
    const int32_t src_w           = has_src_phys ? static_cast<int32_t>(src_phys.size(2)) : 0;

    const bool     has_dst_kern = (dst_kern != nullptr && dst_kern->defined() && dst_kern->numel() > 0);
    const bool     has_src_kern = src_kern.defined() && src_kern.numel() > 0;
    int32_t        num_kg       = 0;
    int32_t        src_kw       = 0;
    int32_t        dst_kw       = 0;
    const int32_t* src_kern_ptr = nullptr;
    int32_t*       dst_kern_ptr = nullptr;
    if (has_dst_kern) {
        RTP_LLM_CHECK_WITH_INFO(dst_kern->is_cuda() && dst_kern->is_contiguous() && dst_kern->dim() == 3
                                    && dst_kern->scalar_type() == torch::kInt32,
                                "dst_kern must be contiguous 3D CUDA int32");
        num_kg       = static_cast<int32_t>(dst_kern->size(0));
        dst_kw       = static_cast<int32_t>(dst_kern->size(2));
        dst_kern_ptr = dst_kern->data_ptr<int32_t>();
        if (has_src_kern) {
            src_kw       = static_cast<int32_t>(src_kern.size(2));
            src_kern_ptr = src_kern.data_ptr<int32_t>();
        }
    }

    const auto           device = dst_phys.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream   = at::cuda::getCurrentCUDAStream(device.index()).stream();
    constexpr int64_t    kThreads = 256;
    const int64_t        total =
        static_cast<int64_t>(num_phys_groups) * batch_size * dst_w + static_cast<int64_t>(num_kg) * batch_size * dst_kw;
    const int32_t blocks = static_cast<int32_t>((total + kThreads - 1) / kThreads);
    if (blocks > 0) {
        mtpCopyKvCacheSnapshotsKernel<<<blocks, kThreads, 0, stream>>>(
            has_src_phys ? src_phys.data_ptr<int32_t>() : nullptr,
            dst_phys.data_ptr<int32_t>(),
            num_phys_groups,
            batch_size,
            src_w,
            dst_w,
            src_kern_ptr,
            dst_kern_ptr,
            num_kg,
            src_kw,
            dst_kw);
    }

    if (!patches.empty()) {
        std::vector<torch::Tensor> hold;
        const auto*                dev_patches = static_cast<const KvSnapshotPatchDesc*>(
            stageHostBuffer(patches.data(), patches.size() * sizeof(KvSnapshotPatchDesc), device, scratch, &hold));
        const int32_t num_patches = static_cast<int32_t>(patches.size());
        const int32_t patch_blocks =
            (num_patches + static_cast<int32_t>(kThreads) - 1) / static_cast<int32_t>(kThreads);
        mtpApplyKvSnapshotPatchesKernel<<<patch_blocks, kThreads, 0, stream>>>(
            dev_patches,
            num_patches,
            dst_phys.data_ptr<int32_t>(),
            batch_size,
            dst_w,
            dst_kern_ptr,
            dst_kw);
    }
}

void invokeMtpGreedyAcceptAndPrepareDraftPrefill(const torch::Tensor& draft_token_ids,
                                                  const torch::Tensor& target_token_ids,
                                                  const torch::Tensor* force_accept,
                                                  bool                 all_force,
                                                  torch::Tensor&       out_accept_tokens,
                                                  torch::Tensor&       out_accept_len,
                                                  int32_t*             out_lm_output_indexes,
                                                  int32_t              cap_lm_output_indexes,
                                                  int32_t*             out_draft_prefill_input_ids,
                                                  int32_t              cap_draft_input_ids,
                                                  cudaStream_t         stream) {
    RTP_LLM_CHECK_WITH_INFO(out_accept_tokens.defined() && out_accept_tokens.is_cuda()
                                && out_accept_tokens.is_contiguous()
                                && out_accept_tokens.scalar_type() == torch::kInt32 && out_accept_tokens.dim() == 2
                                && out_accept_tokens.size(1) >= 2,
                            "out_accept_tokens must be contiguous CUDA int32 [B, gamma+1]");
    const auto    device     = out_accept_tokens.device();
    const int32_t batch_size = static_cast<int32_t>(out_accept_tokens.size(0));
    const int32_t width      = static_cast<int32_t>(out_accept_tokens.size(1));
    const int32_t gamma      = width - 1;
    if (batch_size == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(draft_token_ids.defined() && draft_token_ids.is_cuda()
                                && draft_token_ids.scalar_type() == torch::kInt32 && draft_token_ids.dim() == 2
                                && draft_token_ids.device() == device && draft_token_ids.size(0) == batch_size
                                && (draft_token_ids.size(1) == gamma || draft_token_ids.size(1) == width)
                                && draft_token_ids.stride(1) == 1
                                && draft_token_ids.stride(0) >= draft_token_ids.size(1),
                            "draft_token_ids must be row-major CUDA int32 [B, gamma] or [B, gamma+1]");
    const int32_t draft_col_offset = (draft_token_ids.size(1) == width) ? 1 : 0;
    const int32_t draft_row_stride = static_cast<int32_t>(draft_token_ids.stride(0));

    RTP_LLM_CHECK_WITH_INFO(target_token_ids.defined() && target_token_ids.is_cuda()
                                && target_token_ids.is_contiguous()
                                && target_token_ids.scalar_type() == torch::kInt32 && target_token_ids.dim() == 2
                                && target_token_ids.device() == device
                                && target_token_ids.size(0) == static_cast<int64_t>(batch_size) * width
                                && target_token_ids.size(1) >= 1,
                            "target_token_ids must be contiguous 2D CUDA int32 [B*(gamma+1), stride>=1]");
    const int32_t target_col_stride = static_cast<int32_t>(target_token_ids.size(1));

    RTP_LLM_CHECK_WITH_INFO(out_accept_len.defined() && out_accept_len.is_cuda() && out_accept_len.is_contiguous()
                                && out_accept_len.scalar_type() == torch::kInt32 && out_accept_len.device() == device
                                && out_accept_len.dim() == 1 && out_accept_len.size(0) == batch_size,
                            "out_accept_len must be contiguous CUDA int32 [B]");

    const bool* force_ptr = nullptr;
    if (force_accept != nullptr && force_accept->defined()) {
        RTP_LLM_CHECK_WITH_INFO(force_accept->is_cuda() && force_accept->is_contiguous()
                                    && force_accept->scalar_type() == torch::kBool
                                    && force_accept->device() == device
                                    && force_accept->numel() == batch_size,
                                "force_accept must be contiguous CUDA bool [B]");
        force_ptr = force_accept->data_ptr<bool>();
    }

    c10::cuda::CUDAGuard guard(device);
    const int32_t max_work = std::max<int32_t>(
        batch_size,
        std::max<int32_t>(cap_lm_output_indexes > batch_size ? cap_lm_output_indexes - batch_size : 0,
                          cap_draft_input_ids > static_cast<int32_t>(batch_size * width) ?
                              cap_draft_input_ids - static_cast<int32_t>(batch_size * width) :
                              0));
    constexpr int32_t kThreads = 128;
    const int32_t     blocks   = std::max<int32_t>(1, (max_work + kThreads - 1) / kThreads);
    mtpGreedyAcceptKernel<<<blocks, kThreads, 0, stream>>>(draft_token_ids.data_ptr<int32_t>(),
                                                           target_token_ids.data_ptr<int32_t>(),
                                                           force_ptr,
                                                           all_force,
                                                           batch_size,
                                                           gamma,
                                                           draft_col_offset,
                                                           draft_row_stride,
                                                           target_col_stride,
                                                           out_accept_tokens.data_ptr<int32_t>(),
                                                           out_accept_len.data_ptr<int32_t>(),
                                                           out_lm_output_indexes,
                                                           cap_lm_output_indexes,
                                                           out_draft_prefill_input_ids,
                                                           cap_draft_input_ids);
}

void invokeMtpGreedyAccept(const torch::Tensor& draft_token_ids,
                           const torch::Tensor& target_token_ids,
                           const torch::Tensor* force_accept,
                           bool                 all_force,
                           torch::Tensor&       out_accept_tokens,
                           torch::Tensor&       out_accept_len) {
    RTP_LLM_CHECK_WITH_INFO(out_accept_tokens.defined(), "out_accept_tokens must be defined");
    const auto   device = out_accept_tokens.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    invokeMtpGreedyAcceptAndPrepareDraftPrefill(draft_token_ids,
                                                target_token_ids,
                                                force_accept,
                                                all_force,
                                                out_accept_tokens,
                                                out_accept_len,
                                                /*out_lm_output_indexes=*/nullptr,
                                                /*cap_lm_output_indexes=*/0,
                                                /*out_draft_prefill_input_ids=*/nullptr,
                                                /*cap_draft_input_ids=*/0,
                                                stream);
}

namespace {

__device__ __forceinline__ void copyZeroPaddedBytesDevice(int64_t     tid,
                                                        int64_t     stride,
                                                        const void* src,
                                                        void*       dst,
                                                        int64_t     live_bytes,
                                                        int64_t     cap_bytes) {
    if (dst == nullptr || cap_bytes <= 0) {
        return;
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)
                                 | static_cast<uintptr_t>(live_bytes) | static_cast<uintptr_t>(cap_bytes);
    if ((align_mask & 15) == 0) {
        const int64_t total_vecs = cap_bytes >> 4;
        const int64_t live_vecs  = live_bytes >> 4;
        const uint4*  src_u4     = static_cast<const uint4*>(src);
        uint4*        dst_u4     = static_cast<uint4*>(dst);
        const uint4   zero_vec   = make_uint4(0U, 0U, 0U, 0U);
        for (int64_t i = tid; i < total_vecs; i += stride) {
            dst_u4[i] = (i < live_vecs && src_u4 != nullptr) ? src_u4[i] : zero_vec;
        }
    } else if ((align_mask & 3) == 0) {
        const int64_t   total_words = cap_bytes >> 2;
        const int64_t   live_words  = live_bytes >> 2;
        const uint32_t* src_u32     = static_cast<const uint32_t*>(src);
        uint32_t*       dst_u32     = static_cast<uint32_t*>(dst);
        for (int64_t i = tid; i < total_words; i += stride) {
            dst_u32[i] = (i < live_words && src_u32 != nullptr) ? src_u32[i] : 0U;
        }
    } else {
        const uint8_t* src_u8 = static_cast<const uint8_t*>(src);
        uint8_t*       dst_u8 = static_cast<uint8_t*>(dst);
        for (int64_t i = tid; i < cap_bytes; i += stride) {
            dst_u8[i] = (i < live_bytes && src_u8 != nullptr) ? src_u8[i] : 0;
        }
    }
}

__device__ __forceinline__ void copyZeroPaddedBlockTablesDevice(
    int64_t tid, int64_t stride, int32_t bs, int32_t num_block_tables, const DirectDecodeStep0BlockTableDesc* tables) {
    for (int32_t k = 0; k < num_block_tables; ++k) {
        const auto&   bt    = tables[k];
        const int64_t total = static_cast<int64_t>(bt.dst_rows) * bt.dst_cols;
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int32_t r = static_cast<int32_t>(idx / bt.dst_cols);
            const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * bt.dst_cols);
            bt.dst_ptr[idx] =
                (r < bs && c < bt.src_cols && bt.src_ptr != nullptr) ?
                    bt.src_ptr[static_cast<int64_t>(r) * bt.src_row_stride + c] :
                    0;
        }
    }
}

__device__ __forceinline__ void copyKvOffsetTargetsDevice(int64_t                              tid,
                                                          int64_t                              stride,
                                                          int32_t                              bs,
                                                          int32_t                              num_kv_offset_targets,
                                                          const DirectStep0KvOffsetTargetDesc* kv_offset_targets,
                                                          const DirectDecodeStep0BlockTableDesc* block_tables) {
    for (int32_t j = 0; j < num_kv_offset_targets; ++j) {
        const auto&   kt    = kv_offset_targets[j];
        const auto&   bt    = block_tables[kt.block_table_idx];
        const int64_t total = static_cast<int64_t>(kt.dst_rows) * kt.dst_cols;
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int32_t r        = static_cast<int32_t>(idx / kt.dst_cols);
            const int32_t c        = static_cast<int32_t>(idx - static_cast<int64_t>(r) * kt.dst_cols);
            const int32_t bid      = (r < bs && c < bt.src_cols && bt.src_ptr != nullptr) ?
                                         bt.src_ptr[static_cast<int64_t>(r) * bt.src_row_stride + c] :
                                         0;
            const int64_t row_base = static_cast<int64_t>(r) * 2 * kt.dst_cols + c;
            kt.dst_ptr[row_base]               = bid * 2;
            kt.dst_ptr[row_base + kt.dst_cols] = bid * 2 + 1;
        }
    }
}

__global__ void mtpPrepareDecodeStep0GraphInputsKernel(DirectDecodeStep0GraphInputsParams params) {
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t bs     = params.batch_size;

    for (int64_t i = tid; i < params.cap_input_ids; i += stride) {
        params.dst_input_ids[i] = (i < bs) ? params.src_tokens[i] : 0;
    }

    if (params.dst_pos_ids != nullptr && params.cap_pos_ids > 0) {
        for (int64_t i = tid; i < params.cap_pos_ids; i += stride) {
            params.dst_pos_ids[i] = (i < params.live_pos_ids && params.src_pos_ids != nullptr) ? params.src_pos_ids[i] : 0;
        }
    }

    for (int64_t i = tid; i < params.cap_seq_plus_1; i += stride) {
        params.dst_seq_plus_1[i] = (i < bs) ? (params.src_seq_lens[i] + 1) : 1;
    }

    for (int32_t t = 0; t < params.num_seq_targets; ++t) {
        const auto& target = params.seq_targets[t];
        if (target.is_rope_buf != 0) {
            for (int64_t i = tid; i < target.cg_n; i += stride) {
                const int32_t s = (i < bs) ? params.src_seq_lens[i] : 0;
                target.ptr[i]   = s > 0 ? s : 0;
            }
        } else {
            for (int64_t i = tid; i < target.cg_n; i += stride) {
                target.ptr[i] = (i < bs) ? (params.src_seq_lens[i] + 1) : 1;
            }
        }
    }

    copyZeroPaddedBytesDevice(
        tid, stride, params.src_hiddens, params.dst_hiddens, params.live_hiddens_bytes, params.cap_hiddens_bytes);
    copyZeroPaddedBlockTablesDevice(tid, stride, bs, params.num_block_tables, params.block_tables);
    copyKvOffsetTargetsDevice(
        tid, stride, bs, params.num_kv_offset_targets, params.kv_offset_targets, params.block_tables);
}

__global__ void mtpPrepareMultiTokenGraphInputsKernel(DirectMultiTokenGraphInputsParams params) {
    const int64_t tid         = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride      = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t bs          = params.batch_size;
    const int32_t t_per_bs    = params.tokens_per_bs;
    const int64_t live_tokens = static_cast<int64_t>(bs) * t_per_bs;

    if (params.defer_dynamic_inputs == 0 && params.dst_input_ids != nullptr && params.cap_input_ids > 0) {
        for (int64_t i = tid; i < params.cap_input_ids; i += stride) {
            params.dst_input_ids[i] = (i < live_tokens) ? params.src_tokens[i] : 0;
        }
    }

    if (params.dst_pos_ids != nullptr && params.cap_pos_ids > 0) {
        for (int64_t i = tid; i < params.cap_pos_ids; i += stride) {
            params.dst_pos_ids[i] =
                (i < params.live_pos_ids && params.src_pos_ids != nullptr) ? params.src_pos_ids[i] : 0;
        }
    }

    for (int64_t i = tid; i < params.cap_bs; i += stride) {
        params.dst_prefix_lengths[i] = (i < bs) ? params.src_prefix_lengths[i] : 0;
        params.dst_input_lengths[i]  = (params.is_draft_extend != 0) ? ((i < bs) ? t_per_bs : 0) : t_per_bs;
    }

    for (int64_t i = tid; i < static_cast<int64_t>(params.cap_bs) + 1; i += stride) {
        params.dst_cu_seqlens[i] = (params.is_draft_extend != 0 && i > bs) ? static_cast<int32_t>(live_tokens) :
                                                                            static_cast<int32_t>(i * t_per_bs);
    }

    if (params.dst_seq_plus_1 != nullptr) {
        for (int64_t i = tid; i < params.cap_bs; i += stride) {
            const int32_t live_seq_p1 = params.src_seq_plus_1 != nullptr ? params.src_seq_plus_1[i] :
                                                                           (params.src_prefix_lengths[i] + 1);
            params.dst_seq_plus_1[i]  = (i < bs) ? live_seq_p1 : t_per_bs;
        }
    }

    if (params.defer_dynamic_inputs == 0 && params.dst_lm_output_indexes != nullptr
        && params.cap_lm_output_indexes > 0) {
        for (int64_t i = tid; i < params.cap_lm_output_indexes; i += stride) {
            params.dst_lm_output_indexes[i] =
                (i < bs && params.src_lm_output_indexes != nullptr) ? params.src_lm_output_indexes[i] : 0;
        }
    }

    const int32_t pad_seq_target = (params.is_draft_extend != 0) ? 0 : t_per_bs;
    for (int32_t t = 0; t < params.num_seq_targets; ++t) {
        const auto& target = params.seq_targets[t];
        for (int64_t i = tid; i < target.cg_n; i += stride) {
            target.ptr[i] = (i < bs) ? (params.src_prefix_lengths[i] + t_per_bs) : pad_seq_target;
        }
    }

    if (params.defer_dynamic_inputs == 0) {
        copyZeroPaddedBytesDevice(
            tid, stride, params.src_hiddens, params.dst_hiddens, params.live_hiddens_bytes, params.cap_hiddens_bytes);
    }
    copyZeroPaddedBlockTablesDevice(tid, stride, bs, params.num_block_tables, params.block_tables);
    copyKvOffsetTargetsDevice(
        tid, stride, bs, params.num_kv_offset_targets, params.kv_offset_targets, params.block_tables);

    if (blockIdx.x == 0 && params.dst_cu_kv_seqlens != nullptr && params.cap_bs > 0) {
        __shared__ int32_t warp_sums[8];
        __shared__ int32_t chunk_carry;
        if (threadIdx.x == 0) {
            chunk_carry                 = 0;
            params.dst_cu_kv_seqlens[0] = 0;
        }
        __syncthreads();
        const int32_t lane    = threadIdx.x & 31;
        const int32_t warp_id = threadIdx.x >> 5;
        for (int32_t base = 0; base < bs; base += static_cast<int32_t>(blockDim.x)) {
            const int32_t idx = base + static_cast<int32_t>(threadIdx.x);
            int32_t       val = (idx < bs) ? (params.src_prefix_lengths[idx] + t_per_bs) : 0;
#pragma unroll
            for (int32_t offset = 1; offset < 32; offset <<= 1) {
                const int32_t n = __shfl_up_sync(0xffffffffu, val, offset);
                if (lane >= offset) {
                    val += n;
                }
            }
            if (lane == 31) {
                warp_sums[warp_id] = val;
            }
            __syncthreads();
            if (warp_id == 0) {
                int32_t wsum = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
                for (int32_t offset = 1; offset < 8; offset <<= 1) {
                    const int32_t n = __shfl_up_sync(0xffffffffu, wsum, offset);
                    if (lane >= offset) {
                        wsum += n;
                    }
                }
                if (lane < 8) {
                    warp_sums[lane] = wsum;
                }
            }
            __syncthreads();
            const int32_t prior_warps = (warp_id > 0) ? warp_sums[warp_id - 1] : 0;
            const int32_t inclusive   = chunk_carry + prior_warps + val;
            if (idx < bs) {
                params.dst_cu_kv_seqlens[idx + 1] = inclusive;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                chunk_carry += warp_sums[7];
            }
            __syncthreads();
        }
        const int32_t total_kv = chunk_carry;
        for (int32_t i = bs + static_cast<int32_t>(threadIdx.x); i < params.cap_bs;
             i += static_cast<int32_t>(blockDim.x)) {
            const int32_t tail_idx          = i + 1;
            params.dst_cu_kv_seqlens[tail_idx] =
                (params.is_draft_extend != 0) ? total_kv : (total_kv + (tail_idx - bs) * t_per_bs);
        }
    }
}

int64_t computeHiddensWorkAndValidate(const void* src_hiddens,
                                      void*       dst_hiddens,
                                      int64_t     live_bytes,
                                      int64_t     cap_bytes) {
    if (dst_hiddens == nullptr || cap_bytes <= 0) {
        return 0;
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src_hiddens) | reinterpret_cast<uintptr_t>(dst_hiddens)
                                 | static_cast<uintptr_t>(live_bytes) | static_cast<uintptr_t>(cap_bytes);
    return (align_mask & 15) == 0 ? (cap_bytes >> 4) : (align_mask & 3) == 0 ? (cap_bytes >> 2) : cap_bytes;
}

int64_t validateBlockTablesAndComputeWork(int32_t                              min_rows,
                                          int32_t                              num_block_tables,
                                          const DirectDecodeStep0BlockTableDesc* block_tables,
                                          const char*                          op_name) {
    int64_t max_work = 0;
    for (int32_t k = 0; k < num_block_tables; ++k) {
        const auto& bt = block_tables[k];
        RTP_LLM_CHECK_WITH_INFO(
            bt.dst_ptr != nullptr && bt.dst_rows >= min_rows && bt.dst_cols > 0 && bt.src_cols >= 0,
            "%s invalid block table descriptor at index %d",
            op_name,
            k);
        max_work = std::max<int64_t>(max_work, static_cast<int64_t>(bt.dst_rows) * bt.dst_cols);
    }
    return max_work;
}

int64_t validateKvOffsetTargetsAndComputeWork(int32_t                                min_rows,
                                              int32_t                                num_block_tables,
                                              const DirectDecodeStep0BlockTableDesc* block_tables,
                                              int32_t                                num_kv_offset_targets,
                                              const DirectStep0KvOffsetTargetDesc*   kv_offset_targets,
                                              const char*                            op_name) {
    int64_t max_work = 0;
    for (int32_t j = 0; j < num_kv_offset_targets; ++j) {
        const auto& kt = kv_offset_targets[j];
        RTP_LLM_CHECK_WITH_INFO(kt.dst_ptr != nullptr && kt.block_table_idx >= 0
                                    && kt.block_table_idx < num_block_tables && kt.dst_rows >= min_rows
                                    && kt.dst_cols == block_tables[kt.block_table_idx].dst_cols && kt.dst_cols > 0,
                                "%s invalid kv_offset target at index %d",
                                op_name,
                                j);
        max_work = std::max<int64_t>(max_work, static_cast<int64_t>(kt.dst_rows) * kt.dst_cols);
    }
    return max_work;
}

}  // namespace

void invokeMtpPrepareDecodeStep0GraphInputs(const DirectDecodeStep0GraphInputsParams& params,
                                            const at::Device&                        device) {
    RTP_LLM_CHECK_WITH_INFO(params.batch_size > 0, "step0 batch_size must be positive, got %d", params.batch_size);
    RTP_LLM_CHECK_WITH_INFO(params.src_tokens != nullptr && params.dst_input_ids != nullptr
                                && params.cap_input_ids >= params.batch_size,
                            "step0 invalid input_ids buffers");
    RTP_LLM_CHECK_WITH_INFO(params.src_seq_lens != nullptr && params.dst_seq_plus_1 != nullptr
                                && params.cap_seq_plus_1 >= params.batch_size,
                            "step0 invalid sequence_lengths buffers");
    RTP_LLM_CHECK_WITH_INFO(params.num_seq_targets >= 0 && params.num_seq_targets <= kMaxDirectDecodeStep0SeqTargets,
                            "step0 invalid seq target count %d",
                            params.num_seq_targets);
    RTP_LLM_CHECK_WITH_INFO(params.num_block_tables >= 0 && params.num_block_tables <= kMaxDirectDecodeStep0BlockTables,
                            "step0 invalid block table count %d",
                            params.num_block_tables);
    RTP_LLM_CHECK_WITH_INFO(
        params.num_kv_offset_targets >= 0 && params.num_kv_offset_targets <= kMaxDirectDecodeStep0SeqTargets,
        "step0 invalid kv_offset target count %d",
        params.num_kv_offset_targets);

    int64_t max_work = std::max<int64_t>(params.cap_input_ids, params.cap_seq_plus_1);
    if (params.dst_pos_ids != nullptr && params.cap_pos_ids > 0) {
        max_work = std::max<int64_t>(max_work, params.cap_pos_ids);
    }
    for (int32_t t = 0; t < params.num_seq_targets; ++t) {
        RTP_LLM_CHECK_WITH_INFO(params.seq_targets[t].ptr != nullptr && params.seq_targets[t].cg_n >= params.batch_size,
                                "step0 invalid seq target at index %d",
                                t);
        max_work = std::max<int64_t>(max_work, params.seq_targets[t].cg_n);
    }
    max_work = std::max(
        max_work,
        computeHiddensWorkAndValidate(
            params.src_hiddens, params.dst_hiddens, params.live_hiddens_bytes, params.cap_hiddens_bytes));
    max_work = std::max(
        max_work,
        validateBlockTablesAndComputeWork(params.batch_size, params.num_block_tables, params.block_tables, "step0"));
    max_work = std::max(max_work,
                        validateKvOffsetTargetsAndComputeWork(params.batch_size,
                                                              params.num_block_tables,
                                                              params.block_tables,
                                                              params.num_kv_offset_targets,
                                                              params.kv_offset_targets,
                                                              "step0"));

    constexpr int64_t kThreads = 256;
    const int32_t     blocks =
        static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((max_work + kThreads - 1) / kThreads, 512)));
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    mtpPrepareDecodeStep0GraphInputsKernel<<<blocks, kThreads, 0, stream>>>(params);
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mtpPrepareDecodeStep0GraphInputsKernel failed: ", cudaGetErrorString(err));
}

void invokeMtpPrepareMultiTokenGraphInputs(const DirectMultiTokenGraphInputsParams& params,
                                           const at::Device&                        device) {
    RTP_LLM_CHECK_WITH_INFO(params.batch_size > 0 && params.tokens_per_bs > 0 && params.cap_bs >= params.batch_size,
                            "multi_token invalid geometry: bs=%d tokens_per_bs=%d cap_bs=%d",
                            params.batch_size,
                            params.tokens_per_bs,
                            params.cap_bs);
    const int64_t live_tokens = static_cast<int64_t>(params.batch_size) * params.tokens_per_bs;
    if (params.defer_dynamic_inputs == 0) {
        RTP_LLM_CHECK_WITH_INFO(
            params.src_tokens != nullptr && params.dst_input_ids != nullptr && params.cap_input_ids >= live_tokens,
            "multi_token invalid input_ids buffers");
        if (params.dst_lm_output_indexes != nullptr && params.cap_lm_output_indexes > 0) {
            RTP_LLM_CHECK_WITH_INFO(
                params.src_lm_output_indexes != nullptr && params.cap_lm_output_indexes >= params.batch_size,
                "multi_token invalid lm_output_indexes buffers");
        }
    }
    RTP_LLM_CHECK_WITH_INFO(params.src_prefix_lengths != nullptr && params.dst_prefix_lengths != nullptr
                                && params.dst_input_lengths != nullptr && params.dst_cu_seqlens != nullptr
                                && params.dst_cu_kv_seqlens != nullptr,
                            "multi_token invalid attention metadata buffers");
    RTP_LLM_CHECK_WITH_INFO(params.num_seq_targets >= 0 && params.num_seq_targets <= kMaxDirectDecodeStep0SeqTargets,
                            "multi_token invalid seq target count %d",
                            params.num_seq_targets);
    RTP_LLM_CHECK_WITH_INFO(params.num_block_tables >= 0 && params.num_block_tables <= kMaxDirectDecodeStep0BlockTables,
                            "multi_token invalid block table count %d",
                            params.num_block_tables);
    RTP_LLM_CHECK_WITH_INFO(
        params.num_kv_offset_targets >= 0 && params.num_kv_offset_targets <= kMaxDirectDecodeStep0SeqTargets,
        "multi_token invalid kv_offset target count %d",
        params.num_kv_offset_targets);

    int64_t max_work = std::max<int64_t>(params.cap_input_ids, static_cast<int64_t>(params.cap_bs) + 1);
    if (params.dst_pos_ids != nullptr && params.cap_pos_ids > 0) {
        max_work = std::max<int64_t>(max_work, params.cap_pos_ids);
    }
    if (params.defer_dynamic_inputs == 0 && params.dst_lm_output_indexes != nullptr
        && params.cap_lm_output_indexes > 0) {
        max_work = std::max<int64_t>(max_work, params.cap_lm_output_indexes);
    }
    for (int32_t t = 0; t < params.num_seq_targets; ++t) {
        RTP_LLM_CHECK_WITH_INFO(params.seq_targets[t].ptr != nullptr && params.seq_targets[t].cg_n >= params.cap_bs,
                                "multi_token invalid seq target at index %d",
                                t);
        max_work = std::max<int64_t>(max_work, params.seq_targets[t].cg_n);
    }
    if (params.defer_dynamic_inputs == 0) {
        max_work = std::max(
            max_work,
            computeHiddensWorkAndValidate(
                params.src_hiddens, params.dst_hiddens, params.live_hiddens_bytes, params.cap_hiddens_bytes));
    }
    max_work = std::max(max_work,
                        validateBlockTablesAndComputeWork(
                            params.batch_size, params.num_block_tables, params.block_tables, "multi_token"));
    max_work = std::max(max_work,
                        validateKvOffsetTargetsAndComputeWork(params.cap_bs,
                                                              params.num_block_tables,
                                                              params.block_tables,
                                                              params.num_kv_offset_targets,
                                                              params.kv_offset_targets,
                                                              "multi_token"));

    constexpr int64_t kThreads = 256;
    const int32_t     blocks =
        static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((max_work + kThreads - 1) / kThreads, 512)));
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    mtpPrepareMultiTokenGraphInputsKernel<<<blocks, kThreads, 0, stream>>>(params);
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mtpPrepareMultiTokenGraphInputsKernel failed: ", cudaGetErrorString(err));
}

namespace {

template<typename CopyVecT>
__global__ void mtpDispatchDecodePrepareKernel(const DispatchStateRowDesc* __restrict__ rows,
                                               const int32_t* __restrict__ single_prev_ptr,
                                               int32_t scalar_prev_fallback,
                                               const void* __restrict__ accept_len,
                                               bool    accept_is_i64,
                                               const uint8_t* __restrict__ src_hidden,
                                               uint8_t* __restrict__ dst_hidden,
                                               int32_t* __restrict__ out_next_seq_len,
                                               int32_t* __restrict__ out_prev_seq_len,
                                               int32_t  stride,
                                               int64_t  row_bytes,
                                               int32_t  batch_size,
                                               int32_t  hidden_blocks_per_row,
                                               const int32_t* __restrict__ src_phys,
                                               int32_t* __restrict__ dst_phys,
                                               int32_t num_phys_groups,
                                               int32_t src_w,
                                               int32_t dst_w,
                                               const int32_t* __restrict__ src_kern,
                                               int32_t* __restrict__ dst_kern,
                                               int32_t num_kern_groups,
                                               int32_t src_kw,
                                               int32_t dst_kw,
                                               const KvSnapshotPatchDesc* __restrict__ patches,
                                               int32_t  num_patches,
                                               uint64_t linear_group_mask,
                                               int64_t  seq_size_per_block) {
    const int32_t bid          = static_cast<int32_t>(blockIdx.x);
    const int32_t state_blocks = batch_size * hidden_blocks_per_row;

    auto resolve_prev_len = [&](int32_t b) -> int32_t {
        if (rows != nullptr) {
            const DispatchStateRowDesc row = rows[b];
            return (row.prev_seq_len_ptr != nullptr) ? *row.prev_seq_len_ptr : row.host_prev_seq_len;
        }
        if (single_prev_ptr != nullptr) {
            return *single_prev_ptr;
        }
        return scalar_prev_fallback;
    };
    auto read_accept = [&](int32_t b) -> int64_t {
        return accept_is_i64 ? static_cast<const int64_t*>(accept_len)[b] :
                               static_cast<int64_t>(static_cast<const int32_t*>(accept_len)[b]);
    };

    if (bid < state_blocks) {
        const int32_t b        = bid / hidden_blocks_per_row;
        const int32_t hb       = bid - b * hidden_blocks_per_row;
        const int32_t prev_len = resolve_prev_len(b);
        const int64_t acc      = read_accept(b);
        if (hb == 0 && threadIdx.x == 0) {
            if (out_prev_seq_len != nullptr) {
                out_prev_seq_len[b] = prev_len;
            }
            out_next_seq_len[b] = prev_len + static_cast<int32_t>(acc);
        }
        if (src_hidden != nullptr && dst_hidden != nullptr && row_bytes > 0) {
            int64_t col = acc - 1;
            if (col < 0) {
                col = 0;
            } else if (col >= stride) {
                col = stride - 1;
            }
            const int64_t vec_count = row_bytes / static_cast<int64_t>(sizeof(CopyVecT));
            const auto*   src_vec   = reinterpret_cast<const CopyVecT*>(
                src_hidden + (static_cast<int64_t>(b) * stride + col) * row_bytes);
            auto*         dst_vec   = reinterpret_cast<CopyVecT*>(dst_hidden + static_cast<int64_t>(b) * row_bytes);
            const int64_t step      = static_cast<int64_t>(hidden_blocks_per_row) * blockDim.x;
            for (int64_t i = static_cast<int64_t>(hb) * blockDim.x + threadIdx.x; i < vec_count; i += step) {
                dst_vec[i] = src_vec[i];
            }
        }
        return;
    }

    const int32_t kv_idx    = bid - state_blocks;
    const int32_t phys_rows = num_phys_groups * batch_size;
    const uint8_t is_kern   = (kv_idx >= phys_rows) ? 1 : 0;
    const int32_t gb        = is_kern ? (kv_idx - phys_rows) : kv_idx;
    const int32_t g         = gb / batch_size;
    const int32_t b         = gb - g * batch_size;

    const int32_t  s_w     = is_kern ? src_kw : src_w;
    const int32_t  d_w     = is_kern ? dst_kw : dst_w;
    const int32_t* s_ptr   = is_kern ? src_kern : src_phys;
    int32_t*       d_ptr   = is_kern ? dst_kern : dst_phys;
    if (d_ptr == nullptr || d_w <= 0) {
        return;
    }
    const int32_t* src_row = (s_ptr != nullptr) ? (s_ptr + static_cast<int64_t>(gb) * s_w) : nullptr;
    int32_t*       dst_row = d_ptr + static_cast<int64_t>(gb) * d_w;

    for (int32_t col = static_cast<int32_t>(threadIdx.x); col < d_w; col += static_cast<int32_t>(blockDim.x)) {
        dst_row[col] = (col < s_w && src_row != nullptr) ? src_row[col] : 0;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int32_t i = 0; i < num_patches; ++i) {
            const KvSnapshotPatchDesc p = patches[i];
            if (p.is_kernel == is_kern && p.g == g && p.b == b && p.col >= 0 && p.col < d_w) {
                dst_row[p.col] = p.val;
            }
        }
        if (linear_group_mask != 0ULL && g < 64 && ((linear_group_mask >> g) & 1ULL) != 0ULL && seq_size_per_block > 0) {
            const int64_t accept   = read_accept(b);
            const int32_t prev_seq = resolve_prev_len(b);
            if (accept > 1 && prev_seq >= 1) {
                const int64_t current_cached = static_cast<int64_t>(prev_seq) - 1;
                const int64_t next_cached    = current_cached + accept;
                const bool    cached_swap_needed =
                    ((current_cached + 1) % seq_size_per_block)
                    > ((next_cached + seq_size_per_block - 1) % seq_size_per_block);
                if (cached_swap_needed) {
                    const int64_t src = (current_cached / seq_size_per_block)
                                        + (seq_size_per_block - (current_cached % seq_size_per_block) - 1);
                    const int64_t dst = (next_cached / seq_size_per_block) - 1;
                    const int32_t tmp = dst_row[src];
                    dst_row[src]      = dst_row[dst];
                    dst_row[dst]      = tmp;
                }
                {
                    const int64_t src = (current_cached / seq_size_per_block) + accept - 1;
                    const int64_t dst = (next_cached - 1) / seq_size_per_block;
                    const int32_t tmp = dst_row[src];
                    dst_row[src]      = dst_row[dst];
                    dst_row[dst]      = tmp;
                }
            }
        }
    }
}

}  // namespace

void invokeMtpDispatchDecodePrepare(const std::vector<DispatchStateRowDesc>& rows,
                                    const torch::Tensor&                     accept_len,
                                    const torch::Tensor&                     draft_all_hidden,
                                    int                                      stride,
                                    torch::Tensor&                           out_next_seq_len,
                                    torch::Tensor&                           out_last_hidden,
                                    torch::Tensor*                           out_prev_seq_len,
                                    const torch::Tensor&                     src_phys,
                                    torch::Tensor&                           dst_phys,
                                    const torch::Tensor&                     src_kern,
                                    torch::Tensor*                           dst_kern,
                                    const std::vector<KvSnapshotPatchDesc>&  patches,
                                    uint64_t                                 linear_group_mask,
                                    int64_t                                  seq_size_per_block,
                                    MtpPinnedScratchPool*                    scratch) {
    const int32_t batch_size = static_cast<int32_t>(rows.size());
    if (batch_size == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(accept_len.is_cuda() && accept_len.is_contiguous()
                                && (accept_len.scalar_type() == torch::kInt32
                                    || accept_len.scalar_type() == torch::kInt64)
                                && accept_len.numel() >= batch_size,
                            "accept_len must be contiguous CUDA int32/int64");
    RTP_LLM_CHECK_WITH_INFO(out_next_seq_len.is_cuda() && out_next_seq_len.is_contiguous()
                                && out_next_seq_len.scalar_type() == torch::kInt32
                                && out_next_seq_len.numel() >= batch_size,
                            "out_next_seq_len must be contiguous CUDA int32");
    int32_t* out_prev_ptr = nullptr;
    if (out_prev_seq_len != nullptr && out_prev_seq_len->defined()) {
        RTP_LLM_CHECK_WITH_INFO(out_prev_seq_len->is_cuda() && out_prev_seq_len->is_contiguous()
                                    && out_prev_seq_len->scalar_type() == torch::kInt32
                                    && out_prev_seq_len->numel() >= batch_size,
                                "out_prev_seq_len must be contiguous CUDA int32");
        out_prev_ptr = out_prev_seq_len->data_ptr<int32_t>();
    }

    const bool has_hidden = draft_all_hidden.defined() && draft_all_hidden.numel() > 0 && out_last_hidden.defined()
                            && out_last_hidden.numel() > 0;
    int64_t        row_bytes = 0;
    const uint8_t* src_u8    = nullptr;
    uint8_t*       dst_u8    = nullptr;
    if (has_hidden) {
        RTP_LLM_CHECK_WITH_INFO(draft_all_hidden.is_cuda() && draft_all_hidden.is_contiguous()
                                    && out_last_hidden.is_cuda() && out_last_hidden.is_contiguous(),
                                "hidden tensors must be contiguous CUDA");
        const int64_t elem_size = static_cast<int64_t>(draft_all_hidden.element_size());
        const int64_t hidden_dim =
            out_last_hidden.dim() >= 2 ? out_last_hidden.size(-1) : out_last_hidden.numel() / batch_size;
        row_bytes = hidden_dim * elem_size;
        RTP_LLM_CHECK_WITH_INFO(
            draft_all_hidden.numel() * elem_size >= static_cast<int64_t>(batch_size) * stride * row_bytes
                && out_last_hidden.numel() * elem_size >= static_cast<int64_t>(batch_size) * row_bytes,
            "hidden buffer shape mismatch in invokeMtpDispatchDecodePrepare");
        src_u8 = static_cast<const uint8_t*>(draft_all_hidden.data_ptr());
        dst_u8 = static_cast<uint8_t*>(out_last_hidden.data_ptr());
    }

    const bool     has_dst_phys    = dst_phys.defined() && dst_phys.numel() > 0;
    int32_t        num_phys_groups = 0;
    int32_t        src_w           = 0;
    int32_t        dst_w           = 0;
    const int32_t* src_phys_ptr    = nullptr;
    int32_t*       dst_phys_ptr    = nullptr;
    if (has_dst_phys) {
        RTP_LLM_CHECK_WITH_INFO(dst_phys.is_cuda() && dst_phys.is_contiguous() && dst_phys.dim() == 3
                                    && dst_phys.scalar_type() == torch::kInt32 && dst_phys.size(1) == batch_size,
                                "dst_phys must be contiguous 3D CUDA int32 matching batch_size");
        num_phys_groups = static_cast<int32_t>(dst_phys.size(0));
        dst_w           = static_cast<int32_t>(dst_phys.size(2));
        dst_phys_ptr    = dst_phys.data_ptr<int32_t>();
        if (src_phys.defined() && src_phys.numel() > 0) {
            RTP_LLM_CHECK_WITH_INFO(src_phys.is_cuda() && src_phys.is_contiguous() && src_phys.dim() == 3
                                        && src_phys.scalar_type() == torch::kInt32
                                        && src_phys.size(0) == num_phys_groups && src_phys.size(1) == batch_size,
                                    "src_phys must match dst_phys [G, B, *]");
            src_w        = static_cast<int32_t>(src_phys.size(2));
            src_phys_ptr = src_phys.data_ptr<int32_t>();
        }
    }

    const bool     has_dst_kern = (dst_kern != nullptr && dst_kern->defined() && dst_kern->numel() > 0);
    int32_t        num_kg       = 0;
    int32_t        src_kw       = 0;
    int32_t        dst_kw       = 0;
    const int32_t* src_kern_ptr = nullptr;
    int32_t*       dst_kern_ptr = nullptr;
    if (has_dst_kern) {
        RTP_LLM_CHECK_WITH_INFO(dst_kern->is_cuda() && dst_kern->is_contiguous() && dst_kern->dim() == 3
                                    && dst_kern->scalar_type() == torch::kInt32 && dst_kern->size(1) == batch_size,
                                "dst_kern must be contiguous 3D CUDA int32 matching batch_size");
        num_kg       = static_cast<int32_t>(dst_kern->size(0));
        dst_kw       = static_cast<int32_t>(dst_kern->size(2));
        dst_kern_ptr = dst_kern->data_ptr<int32_t>();
        if (src_kern.defined() && src_kern.numel() > 0) {
            RTP_LLM_CHECK_WITH_INFO(src_kern.is_cuda() && src_kern.is_contiguous() && src_kern.dim() == 3
                                        && src_kern.scalar_type() == torch::kInt32 && src_kern.size(0) == num_kg
                                        && src_kern.size(1) == batch_size,
                                    "src_kern must match dst_kern [G, B, *]");
            src_kw       = static_cast<int32_t>(src_kern.size(2));
            src_kern_ptr = src_kern.data_ptr<int32_t>();
        }
    }

    const auto           device = out_next_seq_len.device();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t         stream = at::cuda::getCurrentCUDAStream(device.index()).stream();

    // Pack up to both host descriptor arrays (rows when B>1 and non-empty KV patches)
    // into a single pinned H2D slab so D0->D1 preparation issues at most 1 H2D memcpy.
    const DispatchStateRowDesc* dev_rows        = nullptr;
    const KvSnapshotPatchDesc*  dev_patches     = nullptr;
    const int32_t*              single_prev_ptr = nullptr;
    int32_t                     scalar_prev0    = 0;
    std::vector<torch::Tensor>  hold;
    const bool                  need_rows_h2d = (batch_size > 1);
    const bool                  need_patch_h2d = (has_dst_phys || has_dst_kern) && !patches.empty();
    const int32_t               num_patches    = need_patch_h2d ? static_cast<int32_t>(patches.size()) : 0;

    if (!need_rows_h2d) {
        single_prev_ptr = rows[0].prev_seq_len_ptr;
        scalar_prev0    = rows[0].host_prev_seq_len;
    }
    if (need_rows_h2d && need_patch_h2d) {
        const size_t         rows_bytes  = rows.size() * sizeof(DispatchStateRowDesc);
        const size_t         patch_bytes = patches.size() * sizeof(KvSnapshotPatchDesc);
        std::vector<uint8_t> packed(rows_bytes + patch_bytes);
        std::memcpy(packed.data(), rows.data(), rows_bytes);
        std::memcpy(packed.data() + rows_bytes, patches.data(), patch_bytes);
        const auto* base = static_cast<const uint8_t*>(
            stageHostBuffer(packed.data(), packed.size(), device, scratch, &hold));
        dev_rows    = reinterpret_cast<const DispatchStateRowDesc*>(base);
        dev_patches = reinterpret_cast<const KvSnapshotPatchDesc*>(base + rows_bytes);
    } else if (need_rows_h2d) {
        dev_rows = static_cast<const DispatchStateRowDesc*>(
            stageHostBuffer(rows.data(), rows.size() * sizeof(DispatchStateRowDesc), device, scratch, &hold));
    } else if (need_patch_h2d) {
        dev_patches = static_cast<const KvSnapshotPatchDesc*>(
            stageHostBuffer(patches.data(), patches.size() * sizeof(KvSnapshotPatchDesc), device, scratch, &hold));
    }

    const bool acc_i64 = (accept_len.scalar_type() == torch::kInt64);
    const bool has_kv  = (num_phys_groups > 0 || num_kg > 0);
    const bool align16 = has_hidden && ((reinterpret_cast<uintptr_t>(src_u8) & 15) == 0)
                         && ((reinterpret_cast<uintptr_t>(dst_u8) & 15) == 0) && ((row_bytes & 15) == 0);
    const bool align4 = has_hidden && !align16 && ((reinterpret_cast<uintptr_t>(src_u8) & 3) == 0)
                        && ((reinterpret_cast<uintptr_t>(dst_u8) & 3) == 0) && ((row_bytes & 3) == 0);
    const int64_t vec_bytes = align16 ? 16 : (align4 ? 4 : 1);
    const int64_t vec_count = (has_hidden && row_bytes > 0) ? std::max<int64_t>(1, row_bytes / vec_bytes) : 0;

    constexpr int kDefaultThreads = 256;
    const int     threads         = (has_hidden && row_bytes > 0) || has_kv ? kDefaultThreads : 1;
    const int32_t hidden_blocks_per_row =
        (has_hidden && row_bytes > 0) ?
            static_cast<int32_t>(std::min<int64_t>(64, (vec_count + threads - 1) / threads)) :
            1;
    const int32_t total_blocks = batch_size * hidden_blocks_per_row + (num_phys_groups + num_kg) * batch_size;

    auto launch = [&](auto vec_tag) {
        using CopyVecT = decltype(vec_tag);
        mtpDispatchDecodePrepareKernel<CopyVecT><<<total_blocks, threads, 0, stream>>>(
            dev_rows,
            single_prev_ptr,
            scalar_prev0,
            accept_len.data_ptr(),
            acc_i64,
            src_u8,
            dst_u8,
            out_next_seq_len.data_ptr<int32_t>(),
            out_prev_ptr,
            stride,
            row_bytes,
            batch_size,
            hidden_blocks_per_row,
            src_phys_ptr,
            dst_phys_ptr,
            num_phys_groups,
            src_w,
            dst_w,
            src_kern_ptr,
            dst_kern_ptr,
            num_kg,
            src_kw,
            dst_kw,
            dev_patches,
            num_patches,
            linear_group_mask,
            seq_size_per_block);
    };

    if (align16) {
        launch(uint4{});
    } else if (align4) {
        launch(uint32_t{});
    } else {
        launch(uint8_t{});
    }
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mtpDispatchDecodePrepareKernel failed: ", cudaGetErrorString(err));
}

namespace {

__global__ void mtpCopyZeroPaddedBytesKernel(const void* src, void* dst, int64_t live_bytes, int64_t cap_bytes) {
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    copyZeroPaddedBytesDevice(tid, stride, src, dst, live_bytes, cap_bytes);
}

}  // namespace

void invokeMtpCopyZeroPaddedBytes(const void*       src,
                                  void*             dst,
                                  int64_t           live_bytes,
                                  int64_t           cap_bytes,
                                  const at::Device& device,
                                  cudaStream_t      stream) {
    if (dst == nullptr || cap_bytes <= 0) {
        return;
    }
    const int64_t     work = computeHiddensWorkAndValidate(src, dst, live_bytes, cap_bytes);
    constexpr int64_t kThreads = 256;
    const int32_t     blocks =
        static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((work + kThreads - 1) / kThreads, 512)));
    c10::cuda::CUDAGuard guard(device);
    mtpCopyZeroPaddedBytesKernel<<<blocks, kThreads, 0, stream>>>(src, dst, live_bytes, cap_bytes);
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "mtpCopyZeroPaddedBytesKernel failed: ", cudaGetErrorString(err));
}

}  // namespace mtp_device_kernels
}  // namespace rtp_llm
