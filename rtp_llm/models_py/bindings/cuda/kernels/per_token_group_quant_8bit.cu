// Adapt from https://github.com/sgl-project/sglang/blob/main/sgl-kernel/csrc/gemm/per_token_group_quant_8bit.cu
// Licensed under the Apache License, Version 2.0
#include "per_token_group_quant_8bit.h"
#include "vec_dtypes.cuh"
#include "util.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Float8_e4m3fn.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace rtp_llm {

__device__ __forceinline__ float GroupReduceMax(float val, const unsigned mask) {
    val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
    val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
    val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
    val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
    return val;
}

template<typename T,
         typename DST_DTYPE,
         bool IS_COLUMN_MAJOR    = false,
         bool SCALE_UE8M0        = false,
         typename scale_packed_t = std::conditional_t<SCALE_UE8M0, uint32_t, float>>
__global__ void per_token_group_quant_8bit_kernel(const T* __restrict__ input,
                                                  void* __restrict__ output_q,
                                                  scale_packed_t* __restrict__ output_s,
                                                  const int   group_size,
                                                  const int   num_groups,
                                                  const int   groups_per_block,
                                                  const float eps,
                                                  const float min_8bit,
                                                  const float max_8bit,
                                                  const int   num_groups_per_row = 0,
                                                  const int   scale_stride       = 0) {
    const int     threads_per_group = 16;
    const int64_t local_group_id    = threadIdx.x / threads_per_group;
    const int     lane_id           = threadIdx.x % threads_per_group;

    const int64_t block_group_id  = static_cast<int64_t>(blockIdx.x) * groups_per_block;
    const int64_t global_group_id = block_group_id + local_group_id;
    if (global_group_id >= num_groups) {
        return;
    }
    const unsigned active_mask       = __activemask();
    const int64_t  block_group_offset = global_group_id * group_size;

    float local_absmax = eps;

    using scale_element_t = std::conditional_t<SCALE_UE8M0, uint8_t, float>;
    static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);
    const T*         group_input  = input + block_group_offset;
    DST_DTYPE*       group_output = static_cast<DST_DTYPE*>(output_q) + block_group_offset;
    scale_element_t* scale_output;

    if constexpr (IS_COLUMN_MAJOR) {
        const int num_elems_per_pack = static_cast<int>(sizeof(scale_packed_t) / sizeof(scale_element_t));
        const int row_idx            = global_group_id / num_groups_per_row;
        const int col_idx_unpacked   = global_group_id % num_groups_per_row;
        const int col_idx            = col_idx_unpacked / num_elems_per_pack;
        const int pack_idx           = col_idx_unpacked % num_elems_per_pack;
        scale_output                 = reinterpret_cast<scale_element_t*>(output_s)
                       + (col_idx * scale_stride * num_elems_per_pack + row_idx * num_elems_per_pack + pack_idx);
    } else {
        static_assert(!SCALE_UE8M0);
        scale_output = output_s + global_group_id;
    }

    constexpr uint32_t vec_size = 16 / sizeof(T);

    const int32_t num_vec_elems = group_size / vec_size;

    // Each of the 16 lanes strides by 16 over num_vec_elems. When num_vec_elems
    // <= 16 (the common case: bf16 + group_size=128 -> 16 vecs, 1 per lane), the
    // single loaded vector can be cached in registers and reused in the quantize
    // pass, eliminating a second HBM read of the activations. For larger groups
    // we fall back to re-loading.
    const bool                  can_cache = (num_vec_elems <= 16);
    rtp_llm::vec_t<T, vec_size> cached_vec;

    for (int32_t i = lane_id; i < num_vec_elems; i += 16) {
        rtp_llm::vec_t<T, vec_size> input_vec;
        input_vec.cast_load(group_input + i * vec_size);
        if (can_cache) {
            cached_vec = input_vec;
        }

#pragma unroll
        for (uint32_t j = 0; j < vec_size; ++j) {
            float val     = static_cast<float>(input_vec[j]);
            float abs_val = fabsf(val);
            local_absmax  = fmaxf(local_absmax, abs_val);
        }
    }

    local_absmax = GroupReduceMax(local_absmax, active_mask);

    float y_s = local_absmax / max_8bit;
    if constexpr (SCALE_UE8M0) {
        y_s = exp2f(ceilf(log2f(fmaxf(y_s, 1e-10f))));
    }

    // TODO can optimize
    scale_element_t y_s_quant;
    if constexpr (SCALE_UE8M0) {
        y_s_quant = (uint8_t)(((int)log2f(y_s)) + 127);
    } else {
        y_s_quant = y_s;
    }

    if (lane_id == 0) {
        *scale_output = y_s_quant;
    }

    for (int32_t i = lane_id; i < num_vec_elems; i += 16) {
        rtp_llm::vec_t<T, vec_size> input_vec;
        if (can_cache) {
            input_vec = cached_vec;
        } else {
            input_vec.cast_load(group_input + i * vec_size);
        }

        if constexpr (std::is_same_v<DST_DTYPE, __nv_fp8_e4m3>) {
            // Build the 8 fp8 outputs into a vector and emit a single packed store.
            rtp_llm::vec_t<DST_DTYPE, vec_size> out_vec;
#pragma unroll
            for (uint32_t j = 0; j < vec_size; ++j) {
                float val   = static_cast<float>(input_vec[j]);
                float q_val = fminf(fmaxf(val / y_s, min_8bit), max_8bit);
                out_vec[j]  = DST_DTYPE(q_val);
            }
            out_vec.store(group_output + i * vec_size);
        } else {
#pragma unroll
            for (uint32_t j = 0; j < vec_size; ++j) {
                float val                      = static_cast<float>(input_vec[j]);
                float q_val                    = fminf(fmaxf(val / y_s, min_8bit), max_8bit);
                group_output[i * vec_size + j] = DST_DTYPE(q_val);
            }
        }
    }
}

void per_token_group_quant_8bit(torch::Tensor input,
                                torch::Tensor output_q,
                                torch::Tensor output_s,
                                int64_t       group_size,
                                double        eps,
                                double        min_8bit,
                                double        max_8bit,
                                bool          scale_ue8m0 = false) {
    CHECK_INPUT(input);
    CHECK_INPUT(output_q);
    TORCH_CHECK(output_q.numel() == input.numel(), "legacy group quantization requires matching input/output sizes");
    TORCH_CHECK(group_size > 0, "group_size must be positive");
    CHECK_EQ(input.numel() % group_size, 0);
    CHECK_EQ(output_s.dim(), 2);

    const int64_t num_groups_64 = input.numel() / group_size;
    TORCH_CHECK(num_groups_64 <= std::numeric_limits<int>::max(), "num_groups exceeds int32 range");
    const int num_groups = static_cast<int>(num_groups_64);

    if (num_groups == 0) {
        return;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int THREADS_PER_GROUP = 16;

    const int groups_per_block = static_cast<int>(std::min<int64_t>(16, std::max<int64_t>(1, num_groups)));

    auto      dst_type    = output_q.scalar_type();
    const int num_blocks  = static_cast<int>((static_cast<int64_t>(num_groups) + groups_per_block - 1) / groups_per_block);
    const int num_threads = groups_per_block * THREADS_PER_GROUP;

    const bool is_column_major    = output_s.stride(0) < output_s.stride(1);
    const int  hidden_dim         = input.size(input.dim() - 1);
    const int  num_groups_per_row = hidden_dim / group_size;
    const int  scale_stride       = output_s.stride(1);

#define LAUNCH_KERNEL(T, DST_DTYPE)                                                                                    \
    do {                                                                                                               \
        dim3 grid(num_blocks);                                                                                         \
        dim3 block(num_threads);                                                                                       \
        if (is_column_major) {                                                                                         \
            if (scale_ue8m0) {                                                                                         \
                per_token_group_quant_8bit_kernel<T, DST_DTYPE, true, true>                                            \
                    <<<grid, block, 0, stream>>>(static_cast<T*>(input.data_ptr()),                                    \
                                                 output_q.data_ptr(),                                                  \
                                                 static_cast<uint32_t*>(output_s.data_ptr()),                          \
                                                 group_size,                                                           \
                                                 num_groups,                                                           \
                                                 groups_per_block,                                                     \
                                                 (float)eps,                                                           \
                                                 (float)min_8bit,                                                      \
                                                 (float)max_8bit,                                                      \
                                                 num_groups_per_row,                                                   \
                                                 scale_stride);                                                        \
            } else {                                                                                                   \
                per_token_group_quant_8bit_kernel<T, DST_DTYPE, true, false>                                           \
                    <<<grid, block, 0, stream>>>(static_cast<T*>(input.data_ptr()),                                    \
                                                 output_q.data_ptr(),                                                  \
                                                 static_cast<float*>(output_s.data_ptr()),                             \
                                                 group_size,                                                           \
                                                 num_groups,                                                           \
                                                 groups_per_block,                                                     \
                                                 (float)eps,                                                           \
                                                 (float)min_8bit,                                                      \
                                                 (float)max_8bit,                                                      \
                                                 num_groups_per_row,                                                   \
                                                 scale_stride);                                                        \
            }                                                                                                          \
        } else {                                                                                                       \
            assert(!scale_ue8m0);                                                                                      \
            per_token_group_quant_8bit_kernel<T, DST_DTYPE, false>                                                     \
                <<<grid, block, 0, stream>>>(static_cast<T*>(input.data_ptr()),                                        \
                                             output_q.data_ptr(),                                                      \
                                             static_cast<float*>(output_s.data_ptr()),                                 \
                                             group_size,                                                               \
                                             num_groups,                                                               \
                                             groups_per_block,                                                         \
                                             (float)eps,                                                               \
                                             (float)min_8bit,                                                          \
                                             (float)max_8bit);                                                         \
        }                                                                                                              \
    } while (0)

    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(input.scalar_type(), scalar_t, [&] {
        if (dst_type == at::ScalarType::Char) {
            LAUNCH_KERNEL(scalar_t, int8_t);
            return true;
        } else if (dst_type == at::ScalarType::Float8_e4m3fn) {
            LAUNCH_KERNEL(scalar_t, __nv_fp8_e4m3);
            return true;
        }
        return false;
    });

#undef LAUNCH_KERNEL
}

}  // namespace rtp_llm