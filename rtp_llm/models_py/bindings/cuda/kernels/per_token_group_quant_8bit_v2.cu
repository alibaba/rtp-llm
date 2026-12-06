// Adapt from https://github.com/sgl-project/sglang/blob/main/sgl-kernel/csrc/gemm/per_token_group_quant_8bit_v2.cu
#include "per_token_group_quant_8bit_v2.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>

#include <cmath>
#include <cstdint>
#include <limits>
// #include <flashinfer/vec_dtypes.cuh>
// #include "utils.h"
#include "vec_dtypes.cuh"
#include "util.h"
namespace rtp_llm {

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceMax(float val, const int tid) {
    static_assert((THREADS_PER_SUBWARP & (THREADS_PER_SUBWARP - 1)) == 0 && THREADS_PER_SUBWARP <= 16
                      && THREADS_PER_SUBWARP >= 1,
                  "THREADS_PER_SUBWARP must be 1, 2, 4, 8, or 16");
    (void)tid;
    const unsigned subwarp_shift =
        (static_cast<unsigned>(threadIdx.x) & 31u) & ~static_cast<unsigned>(THREADS_PER_SUBWARP - 1);
    const unsigned mask = ((1u << THREADS_PER_SUBWARP) - 1u) << subwarp_shift;

    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 8, THREADS_PER_SUBWARP));
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 4, THREADS_PER_SUBWARP));
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 2, THREADS_PER_SUBWARP));
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 1, THREADS_PER_SUBWARP));
    }
    return val;
}

__device__ __forceinline__ float silu(const float& val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float half = 0.5f * val;
    float t    = __tanhf(half);
    return half * (1.0f + t);
#else
    return val / (1.0f + __expf(-val));
#endif
}

__device__ float2 fmul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#else
    float2 result;
    result.x = a.x * b.x;
    result.y = a.y * b.y;
    return result;
#endif
}

// Copied and modified from DeepEP
__forceinline__ __device__ float fast_pow2(int x) {
    // We can ensure `-126 <= x and x <= 127`
    uint32_t bits_x = (x + 127) << 23;
    return *reinterpret_cast<float*>(&bits_x);
}

// Copied and modified from DeepEP
__forceinline__ __device__ int fast_log2_ceil(float x) {
    auto bits_x   = *reinterpret_cast<uint32_t*>(&x);
    auto exp_x    = (bits_x >> 23) & 0xff;
    auto man_bits = bits_x & ((1 << 23) - 1);
    return exp_x - 127 + (man_bits != 0);
}

// Copied and modified from DeepEP
template<bool ROUND_SCALE, typename dtype_info>
__forceinline__ __device__ void calculate_fp8_scales(float amax, float& scale, float& scale_inv) {
    constexpr float MAX_8BIT_INV = 1.0f / dtype_info::MAX;
    if constexpr (ROUND_SCALE) {
        auto exp_scale_inv = fast_log2_ceil(amax * MAX_8BIT_INV);
        scale              = fast_pow2(-exp_scale_inv);
        scale_inv          = fast_pow2(exp_scale_inv);
    } else {
        scale_inv = amax * MAX_8BIT_INV;
        scale     = dtype_info::MAX / amax;
    }
}

// Copied and modified from DeepEP
template<bool SCALE_UE8M0, typename OUT_DTYPE_T = std::conditional_t<SCALE_UE8M0, uint8_t, float>>
__forceinline__ __device__ OUT_DTYPE_T extract_required_scale_format(float value) {
    if constexpr (SCALE_UE8M0) {
        return static_cast<uint8_t>((*reinterpret_cast<uint32_t*>(&value)) >> 23);
    } else {
        return value;
    }
}

__device__ __forceinline__ void st_global(const int4* ptr, const int4& value) {
    asm volatile(
        "st.global.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

template<typename T>
struct DtypeInfo;

template<>
struct DtypeInfo<int8_t> {
    static constexpr float MIN = -128;
    static constexpr float MAX = 127;
};

template<>
struct DtypeInfo<c10::Float8_e4m3fn> {
    static constexpr float MIN = -448;
    static constexpr float MAX = 448;
};

template<bool FUSE_SILU_AND_MUL>
__device__ __forceinline__ int64_t compute_input_group_start_offset(int     expert_idx,
                                                                    int     token_idx,
                                                                    int64_t hidden_dim_group_idx,
                                                                    int     hidden_size,
                                                                    int     num_tokens_per_expert,
                                                                    int     group_size) {
    constexpr int input_multiplier = FUSE_SILU_AND_MUL ? 2 : 1;
    return static_cast<int64_t>(expert_idx) * num_tokens_per_expert * hidden_size * input_multiplier
           + static_cast<int64_t>(token_idx) * hidden_size * input_multiplier + hidden_dim_group_idx * group_size;
}

constexpr uint32_t INPUT_PRIMARY_VEC_NUM_BYTES = 32;

struct NaiveScheduler {
    static void compute_exec_config(int   threads_per_subwarp,
                                    int   num_local_experts,
                                    int   hidden_dim_num_groups,
                                    int   num_groups,
                                    int&  subwarps_per_block,
                                    dim3& grid,
                                    dim3& block) {
        subwarps_per_block = ([=]() -> int {
            if (num_groups % 16 == 0) {
                return 16;
            } else if (num_groups % 8 == 0) {
                return 8;
            } else if (num_groups % 4 == 0) {
                return 4;
            } else if (num_groups % 2 == 0) {
                return 2;
            }
            return 1;
        })();
        grid               = dim3(num_groups / subwarps_per_block);
        block              = dim3(subwarps_per_block * threads_per_subwarp);
    }

    template<bool FUSE_SILU_AND_MUL, int GROUP_SIZE, int THREADS_PER_SUBWARP, typename FUNC>
    __device__ __forceinline__ static void execute(const int      subwarps_per_block,
                                                   const int      hidden_dim_num_groups,
                                                   const int32_t* masked_m,
                                                   const int      num_tokens_per_expert,
                                                   FUNC           fn) {
        constexpr int expert_idx = 0;

        const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
        const int     lane_id    = threadIdx.x % THREADS_PER_SUBWARP;

        const int64_t block_group_id = blockIdx.x * subwarps_per_block;
        const int64_t group_id       = block_group_id + subwarp_id;

        int64_t input_group_start_offset;
        if constexpr (!FUSE_SILU_AND_MUL) {
            input_group_start_offset = group_id * GROUP_SIZE;
        }

        const int token_idx = group_id / hidden_dim_num_groups;
        // At the hidden_size dimension, we are handling idx-th group
        const int hidden_dim_group_idx = group_id % hidden_dim_num_groups;

        if constexpr (FUSE_SILU_AND_MUL) {
            const int hidden_size    = hidden_dim_num_groups * GROUP_SIZE;
            input_group_start_offset = compute_input_group_start_offset<FUSE_SILU_AND_MUL>(
                expert_idx, token_idx, hidden_dim_group_idx, hidden_size, num_tokens_per_expert, GROUP_SIZE);
        }

        fn(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_group_start_offset);
    }
};

struct MaskedLayoutScheduler {
    // TODO can be dynamically determined (which may be good when num rank is small)
    static constexpr int TOKEN_DIM_BLOCK_NUM_PER_EXPERT = 1024;
    static constexpr int SUBWARPS_PER_BLOCK             = 16;

    static void compute_exec_config(int   threads_per_subwarp,
                                    int   num_local_experts,
                                    int   hidden_dim_num_groups,
                                    int   num_groups,
                                    int&  subwarps_per_block,
                                    dim3& grid,
                                    dim3& block) {
        subwarps_per_block = SUBWARPS_PER_BLOCK;
        TORCH_CHECK(hidden_dim_num_groups % subwarps_per_block == 0,
                    "per_token_group_quant_8bit_v2 masked hidden_dim_num_groups must be divisible by 16");
        grid  = dim3(hidden_dim_num_groups / subwarps_per_block, TOKEN_DIM_BLOCK_NUM_PER_EXPERT, num_local_experts);
        block = dim3(subwarps_per_block * threads_per_subwarp);
    }

    template<bool FUSE_SILU_AND_MUL, int GROUP_SIZE, int THREADS_PER_SUBWARP, typename FUNC>
    __device__ __forceinline__ static void execute(const int      subwarps_per_block,
                                                   const int      hidden_dim_num_groups,
                                                   const int32_t* masked_m,
                                                   const int      num_tokens_per_expert,
                                                   FUNC           fn) {
        const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
        const int     lane_id    = threadIdx.x % THREADS_PER_SUBWARP;

        const int expert_idx      = blockIdx.z;
        const int token_idx_start = blockIdx.y;

        const int64_t hidden_dim_group_idx = blockIdx.x * SUBWARPS_PER_BLOCK + subwarp_id;

        const int raw_expert_token_num = masked_m[expert_idx];
        const int curr_expert_token_num =
            raw_expert_token_num < 0 ?
                0 :
                (raw_expert_token_num > num_tokens_per_expert ? num_tokens_per_expert : raw_expert_token_num);

        for (int token_idx = token_idx_start; token_idx < curr_expert_token_num;
             token_idx += TOKEN_DIM_BLOCK_NUM_PER_EXPERT) {
            const int     hidden_size              = hidden_dim_num_groups * GROUP_SIZE;
            const int64_t input_group_start_offset = compute_input_group_start_offset<FUSE_SILU_AND_MUL>(
                expert_idx, token_idx, hidden_dim_group_idx, hidden_size, num_tokens_per_expert, GROUP_SIZE);
            fn(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_group_start_offset);
        }
    }
};

template<typename SCHEDULER,
         int GROUP_SIZE,
         int THREADS_PER_SUBWARP,
         typename T,
         typename DST_DTYPE,
         bool IS_COLUMN_MAJOR            = false,
         bool SCALE_UE8M0                = false,
         bool FUSE_SILU_AND_MUL          = false,
         bool PRESERVE_SILU_MUL_ROUNDING = false,
         typename scale_packed_t         = std::conditional_t<SCALE_UE8M0, uint32_t, float>>
__global__ void per_token_group_quant_8bit_kernel(const T* __restrict__ input,
                                                  DST_DTYPE* __restrict__ output_q,
                                                  scale_packed_t* __restrict__ output_s,
                                                  const int32_t* __restrict__ masked_m,
                                                  const int   subwarps_per_block,
                                                  const int   hidden_dim_num_groups,
                                                  const float eps,
                                                  // TODO can this be removed?
                                                  const int64_t scale_expert_stride,
                                                  const int64_t scale_hidden_stride,
                                                  const int     num_tokens_per_expert) {
    using dst_dtype_info  = DtypeInfo<DST_DTYPE>;
    using scale_element_t = std::conditional_t<SCALE_UE8M0, uint8_t, float>;
    static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);

    SCHEDULER::execute<FUSE_SILU_AND_MUL, GROUP_SIZE, THREADS_PER_SUBWARP>(
        subwarps_per_block,
        hidden_dim_num_groups,
        masked_m,
        num_tokens_per_expert,
        [&](const int     expert_idx,
            const int     token_idx,
            const int     hidden_dim_group_idx,
            const int     lane_id,
            const int64_t input_group_start_offset) {
            constexpr uint32_t INPUT_PRIMARY_VEC_SIZE  = INPUT_PRIMARY_VEC_NUM_BYTES / sizeof(T);
            constexpr uint32_t INPUT_PRIMARY_INT4_SIZE = INPUT_PRIMARY_VEC_NUM_BYTES / sizeof(int4);

            // Use ``int64_t`` so the byte offset ``offset_num_groups *
            // GROUP_SIZE`` (used at the global ``st_global`` below) cannot
            // wrap when ``M * hidden_dim_num_groups * GROUP_SIZE >= 2^31``.
            // Concrete failure: long-context CP4 prefill wo_b feeds
            // ``[M=274092, K=8192]`` -> ``offset_num_groups`` in [0, 17.5M),
            // ``offset_num_groups * GROUP_SIZE=128`` peaks at 2.245B which
            // overflows int32 and produces a negative pointer offset. The
            // ``st_global`` then writes off ``output_q``'s allocation and
            // surfaces a sticky ``CUDA_ERROR_ILLEGAL_ADDRESS`` (700) at the
            // next sync (typically inside DeepGEMM's TMA encode /
            // ``cuLaunchKernel``), which makes it look like a DeepGEMM bug.
            const int64_t offset_num_groups =
                static_cast<int64_t>(expert_idx) * num_tokens_per_expert * hidden_dim_num_groups
                + static_cast<int64_t>(token_idx) * hidden_dim_num_groups + hidden_dim_group_idx;

            int4 input_primary_int4[INPUT_PRIMARY_INT4_SIZE];
            T*   input_primary_vec = reinterpret_cast<T*>(input_primary_int4);
            static_assert(sizeof(input_primary_vec[0]) * INPUT_PRIMARY_VEC_SIZE == sizeof(input_primary_int4));

            int4 input_secondary_int4[INPUT_PRIMARY_INT4_SIZE];
            T*   input_secondary_vec = reinterpret_cast<T*>(input_secondary_int4);
            static_assert(sizeof(input_secondary_vec[0]) * INPUT_PRIMARY_VEC_SIZE == sizeof(input_secondary_int4));

#pragma unroll
            for (uint32_t j = 0; j < INPUT_PRIMARY_INT4_SIZE; ++j) {
                input_primary_int4[j] = ld_global_nc(
                    reinterpret_cast<const int4*>(input + input_group_start_offset + lane_id * INPUT_PRIMARY_VEC_SIZE)
                    + j);
            }
            if constexpr (FUSE_SILU_AND_MUL) {
                const int64_t secondary_offset = static_cast<int64_t>(hidden_dim_num_groups) * GROUP_SIZE;
#pragma unroll
                for (uint32_t j = 0; j < INPUT_PRIMARY_INT4_SIZE; ++j) {
                    input_secondary_int4[j] = ld_global_nc(
                        reinterpret_cast<const int4*>(input + input_group_start_offset
                                                      + lane_id * INPUT_PRIMARY_VEC_SIZE + secondary_offset)
                        + j);
                }
            }

            constexpr int    num_elems_per_pack = static_cast<int>(sizeof(scale_packed_t) / sizeof(scale_element_t));
            scale_element_t* scale_output;
            if constexpr (IS_COLUMN_MAJOR) {
                constexpr int64_t scale_token_stride = 1;

                const int64_t hidden_idx_packed = hidden_dim_group_idx / num_elems_per_pack;
                const int64_t pack_idx          = hidden_dim_group_idx % num_elems_per_pack;
                const int64_t scale_offset =
                    static_cast<int64_t>(expert_idx) * scale_expert_stride * num_elems_per_pack
                    + hidden_idx_packed * scale_hidden_stride * num_elems_per_pack
                    + static_cast<int64_t>(token_idx) * scale_token_stride * num_elems_per_pack + pack_idx;
                scale_output = reinterpret_cast<scale_element_t*>(output_s) + scale_offset;
            } else {
                static_assert(!SCALE_UE8M0);
                scale_output = output_s + offset_num_groups;
            }

            if constexpr (IS_COLUMN_MAJOR and SCALE_UE8M0) {
                const int remainder_num_groups = hidden_dim_num_groups % num_elems_per_pack;
                if ((remainder_num_groups != 0) and (hidden_dim_group_idx == hidden_dim_num_groups - 1)) {
                    const int pad_bytes = num_elems_per_pack - remainder_num_groups;
                    for (int shift = 1 + static_cast<int>(lane_id); shift <= pad_bytes; shift += THREADS_PER_SUBWARP) {
                        *(scale_output + shift) = 0;
                    }
                }
            }

            float local_absmax = eps;

#pragma unroll
            for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; ++j) {
                float val;
                if constexpr (FUSE_SILU_AND_MUL) {
                    T val_lowprec;
                    if constexpr (PRESERVE_SILU_MUL_ROUNDING) {
                        // DenseMLP uses FlashInfer's FP32 SiLU * up, followed by
                        // one BF16 rounding. Keep its exp-based activation and
                        // rounding boundary, rather than the legacy MoE path's
                        // BF16 SiLU intermediate and SM100+ tanh approximation.
                        const float gate      = static_cast<float>(input_primary_vec[j]);
                        const float up        = static_cast<float>(input_secondary_vec[j]);
                        const float activated = gate / (1.0f + __expf(-gate));
                        val_lowprec           = static_cast<T>(activated * up);
                    } else {
                        val_lowprec =
                            static_cast<T>(silu(static_cast<float>(input_primary_vec[j]))) * input_secondary_vec[j];
                    }
                    val                  = static_cast<float>(val_lowprec);
                    input_primary_vec[j] = val_lowprec;
                } else {
                    val = static_cast<float>(input_primary_vec[j]);
                }

                float abs_val = fabsf(val);
                local_absmax  = fmaxf(local_absmax, abs_val);
            }

            local_absmax = GroupReduceMax<THREADS_PER_SUBWARP>(local_absmax, lane_id);

            float y_scale, y_scale_inv;
            if constexpr (PRESERVE_SILU_MUL_ROUNDING) {
                // Match the dense v1 quantizer, including its scale threshold
                // behavior. The legacy v2 integer log2 approximation is not
                // substituted for the existing floating-point expression.
                y_scale_inv = local_absmax / dst_dtype_info::MAX;
                y_scale_inv = exp2f(ceilf(log2f(fmaxf(y_scale_inv, 1e-10f))));
                y_scale     = 1.0f / y_scale_inv;
            } else {
                calculate_fp8_scales<SCALE_UE8M0, dst_dtype_info>(local_absmax, y_scale, y_scale_inv);
            }
            float2 y_scale_repeated = {y_scale, y_scale};

            if (lane_id == 0) {
                if constexpr (PRESERVE_SILU_MUL_ROUNDING) {
                    *scale_output = static_cast<uint8_t>(static_cast<int>(log2f(y_scale_inv)) + 127);
                } else {
                    *scale_output = extract_required_scale_format<SCALE_UE8M0>(y_scale_inv);
                }
            }

            int4 output_buf;
            static_assert(sizeof(output_buf) == INPUT_PRIMARY_VEC_SIZE * sizeof(DST_DTYPE));

            if constexpr (std::is_same_v<DST_DTYPE, c10::Float8_e4m3fn>) {
                const auto output_buf_ptr = reinterpret_cast<__nv_fp8x2_storage_t*>(&output_buf);
                static_assert(sizeof(output_buf) == INPUT_PRIMARY_VEC_SIZE / 2 * sizeof(__nv_fp8x2_storage_t));
                static_assert(INPUT_PRIMARY_VEC_SIZE % 2 == 0);

#pragma unroll
                for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; j += 2) {
                    float2 inputx2 = {static_cast<float>(input_primary_vec[j]),
                                      static_cast<float>(input_primary_vec[j + 1])};
                    float2 outputx2;
                    if constexpr (PRESERVE_SILU_MUL_ROUNDING) {
                        outputx2 = {inputx2.x / y_scale_inv, inputx2.y / y_scale_inv};
                    } else {
                        outputx2 = fmul2_rn(inputx2, y_scale_repeated);
                    }

                    outputx2.x = fminf(fmaxf(outputx2.x, dst_dtype_info::MIN), dst_dtype_info::MAX);
                    outputx2.y = fminf(fmaxf(outputx2.y, dst_dtype_info::MIN), dst_dtype_info::MAX);

                    output_buf_ptr[j / 2] = __nv_cvt_float2_to_fp8x2(outputx2, __NV_SATFINITE, __NV_E4M3);
                }
            } else {
                const auto output_buf_ptr = reinterpret_cast<DST_DTYPE*>(&output_buf);

#pragma unroll
                for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; ++j) {
                    float val         = static_cast<float>(input_primary_vec[j]);
                    float q_val       = fminf(fmaxf(val * y_scale, dst_dtype_info::MIN), dst_dtype_info::MAX);
                    output_buf_ptr[j] = DST_DTYPE(q_val);
                }
            }

            st_global(
                reinterpret_cast<int4*>(output_q + offset_num_groups * GROUP_SIZE + lane_id * INPUT_PRIMARY_VEC_SIZE),
                output_buf);
        });
}

void sgl_per_token_group_quant_8bit_v2(
    // vanilla: (num_tokens, hidden_size)
    // fuse_silu_and_mul: (num_tokens, hidden_size * 2)
    // fuse_silu_and_mul + masked_layout: (num_experts, num_tokens-with-padding, hidden_size * 2)
    torch::Tensor                       input,
    torch::Tensor                       output_q,
    torch::Tensor                       output_s,
    int64_t                             group_size,
    double                              eps,
    double                              min_8bit,
    double                              max_8bit,
    bool                                scale_ue8m0,
    bool                                fuse_silu_and_mul,
    const std::optional<torch::Tensor>& masked_m,
    bool                                preserve_silu_mul_rounding) {
    CHECK_INPUT(input);
    CHECK_INPUT(output_q);
    TORCH_CHECK(group_size > 0, "per_token_group_quant_8bit_v2 group_size must be positive");
    TORCH_CHECK(input.numel() > 0, "per_token_group_quant_8bit_v2 requires non-empty input");
    TORCH_CHECK(output_q.device() == input.device() && output_s.device() == input.device(),
                "input, output_q, and output_s must be on the same CUDA device");
    if (masked_m.has_value()) {
        TORCH_CHECK(masked_m->is_cuda() && masked_m->device() == input.device(),
                    "masked_m must be on the same CUDA device as input");
        TORCH_CHECK(masked_m->scalar_type() == torch::kInt32 && masked_m->is_contiguous(),
                    "masked_m must be a contiguous int32 tensor");
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0,
                "per_token_group_quant_8bit_v2 input must be 16-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(output_q.data_ptr()) % 16 == 0,
                "per_token_group_quant_8bit_v2 output_q must be 16-byte aligned");

    CHECK_EQ(input.numel() % group_size, 0);
    const int64_t num_groups_64 = input.numel() / group_size / (fuse_silu_and_mul ? 2 : 1);
    TORCH_CHECK(num_groups_64 <= std::numeric_limits<int>::max(), "num_groups exceeds int32 range");
    const int num_groups = static_cast<int>(num_groups_64);

    const bool masked_layout = masked_m.has_value();
    TORCH_CHECK(input.dim() >= 2 && output_q.dim() == input.dim(),
                "per_token_group_quant_8bit_v2 input and output_q ranks must match and be >= 2");
    for (int i = 0; i < input.dim() - 1; ++i) {
        TORCH_CHECK(output_q.size(i) == input.size(i),
                    "per_token_group_quant_8bit_v2 output_q leading dimensions must match input");
    }
    TORCH_CHECK(output_q.size(-1) * (fuse_silu_and_mul ? 2 : 1) == input.size(-1),
                "per_token_group_quant_8bit_v2 output_q last dimension mismatch");
    TORCH_CHECK(output_s.dim() == (masked_layout ? 3 : 2));
    TORCH_CHECK(output_s.scalar_type() == (scale_ue8m0 ? torch::kInt32 : torch::kFloat32),
                "per_token_group_quant_8bit_v2 output_s dtype mismatch");

    const int num_local_experts = masked_layout ? input.size(0) : 1;

    const c10::cuda::CUDAGuard device_guard(input.device());
    cudaStream_t               stream = at::cuda::getCurrentCUDAStream(input.device().index());

    auto dst_type = output_q.scalar_type();

    const bool is_column_major = output_s.stride(-2) < output_s.stride(-1);
    TORCH_CHECK(!fuse_silu_and_mul || (is_column_major && scale_ue8m0),
                "per_token_group_quant_8bit_v2 fuse_silu_and_mul requires column-major UE8M0 scales");
    if (masked_layout) {
        TORCH_CHECK(is_column_major && scale_ue8m0 && fuse_silu_and_mul && input.dim() == 3 && masked_m->dim() == 1
                        && masked_m->size(0) == input.size(0),
                    "per_token_group_quant_8bit_v2 masked_m requires 3D input, 1D masked_m, fused SiLU+mul, "
                    "and column-major UE8M0 scales");
    }
    const int     hidden_dim_num_groups = static_cast<int>(output_q.size(-1)) / group_size;
    const int     num_tokens_per_expert = static_cast<int>(output_q.size(-2));
    const int64_t scale_expert_stride   = masked_layout ? output_s.stride(0) : 0;
    const int64_t scale_hidden_stride   = output_s.stride(-1);

    if (preserve_silu_mul_rounding) {
        TORCH_CHECK(fuse_silu_and_mul && !masked_layout && scale_ue8m0 && is_column_major,
                    "Dense SiLU quant requires unmasked fused activation and column-major UE8M0 scales");
        TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16 && input.dim() == 2 && group_size == 128,
                    "Dense SiLU quant requires BF16 [tokens, 2 * hidden] and group_size=128");
        TORCH_CHECK(dst_type == at::ScalarType::Float8_e4m3fn && output_q.dim() == 2
                        && output_q.size(0) == input.size(0) && output_q.size(1) * 2 == input.size(1)
                        && output_q.size(1) % 512 == 0,
                    "Dense SiLU quant requires FP8 [tokens, hidden] and hidden divisible by 512");
        TORCH_CHECK(output_s.scalar_type() == at::ScalarType::Int && output_s.size(0) == input.size(0)
                        && output_s.size(1) == hidden_dim_num_groups / 4 && output_s.stride(0) == 1
                        && output_s.stride(1) == (input.size(0) + 3) / 4 * 4 && output_s.device() == input.device()
                        && output_q.device() == input.device(),
                    "Dense SiLU quant requires TMA-aligned packed UE8M0 scales on the input device");
    } else {
        TORCH_CHECK(output_q.size(-1) % group_size == 0,
                    "per_token_group_quant_8bit_v2 output_q last dim must be divisible by group_size");
        const int elems_per_pack = scale_ue8m0 ? 4 : 1;
        const int needed_cols    = (hidden_dim_num_groups + elems_per_pack - 1) / elems_per_pack;
        if (is_column_major) {
            const int64_t expected_rows = masked_layout ? output_q.size(1) : (output_q.numel() / output_q.size(-1));
            TORCH_CHECK(
                output_s.stride(-2) == 1 && output_s.size(-2) >= expected_rows
                    && output_s.stride(-1) >= expected_rows && output_s.size(-1) >= needed_cols
                    && (!masked_layout
                        || (output_s.size(0) == num_local_experts
                            && (num_local_experts <= 1 || output_s.stride(0) >= output_s.stride(-1) * needed_cols))),
                "per_token_group_quant_8bit_v2 output_s invalid for column-major scales");
        } else {
            TORCH_CHECK(!scale_ue8m0 && output_s.is_contiguous() && output_s.numel() >= num_groups_64,
                        "per_token_group_quant_8bit_v2 output_s invalid for row-major scales");
        }
    }

#define LAUNCH_KERNEL_INNER(SCHEDULER, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, output_s_dtype, ...)             \
    do {                                                                                                               \
        int  subwarps_per_block;                                                                                       \
        dim3 grid, block;                                                                                              \
        SCHEDULER::compute_exec_config(THREADS_PER_SUBWARP,                                                            \
                                       num_local_experts,                                                              \
                                       hidden_dim_num_groups,                                                          \
                                       num_groups,                                                                     \
                                       subwarps_per_block,                                                             \
                                       grid,                                                                           \
                                       block);                                                                         \
                                                                                                                       \
        per_token_group_quant_8bit_kernel<SCHEDULER, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, __VA_ARGS__>       \
            <<<grid, block, 0, stream>>>(static_cast<T*>(input.data_ptr()),                                            \
                                         static_cast<DST_DTYPE*>(output_q.data_ptr()),                                 \
                                         static_cast<output_s_dtype*>(output_s.data_ptr()),                            \
                                         static_cast<int32_t*>(masked_m.has_value() ? masked_m->data_ptr() : 0),       \
                                         subwarps_per_block,                                                           \
                                         hidden_dim_num_groups,                                                        \
                                         static_cast<float>(eps),                                                      \
                                         scale_expert_stride,                                                          \
                                         scale_hidden_stride,                                                          \
                                         num_tokens_per_expert);                                                       \
    } while (0)

#define LAUNCH_KERNEL(GROUP_SIZE, T, DST_DTYPE)                                                                        \
    do {                                                                                                               \
        constexpr int THREADS_PER_SUBWARP = GROUP_SIZE / 16;                                                           \
        TORCH_CHECK(THREADS_PER_SUBWARP* INPUT_PRIMARY_VEC_NUM_BYTES == group_size * sizeof(T));                       \
                                                                                                                       \
        using dst_dtype_info = DtypeInfo<DST_DTYPE>;                                                                   \
        CHECK_EQ(dst_dtype_info::MIN, min_8bit);                                                                       \
        CHECK_EQ(dst_dtype_info::MAX, max_8bit);                                                                       \
                                                                                                                       \
        if (preserve_silu_mul_rounding) {                                                                              \
            LAUNCH_KERNEL_INNER(                                                                                       \
                NaiveScheduler, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, uint32_t, true, true, true, true);      \
        } else if (is_column_major) {                                                                                  \
            if (scale_ue8m0) {                                                                                         \
                if (fuse_silu_and_mul) {                                                                               \
                    if (masked_layout) {                                                                               \
                        LAUNCH_KERNEL_INNER(MaskedLayoutScheduler,                                                     \
                                            GROUP_SIZE,                                                                \
                                            THREADS_PER_SUBWARP,                                                       \
                                            T,                                                                         \
                                            DST_DTYPE,                                                                 \
                                            uint32_t,                                                                  \
                                            true,                                                                      \
                                            true,                                                                      \
                                            true);                                                                     \
                    } else {                                                                                           \
                        LAUNCH_KERNEL_INNER(NaiveScheduler,                                                            \
                                            GROUP_SIZE,                                                                \
                                            THREADS_PER_SUBWARP,                                                       \
                                            T,                                                                         \
                                            DST_DTYPE,                                                                 \
                                            uint32_t,                                                                  \
                                            true,                                                                      \
                                            true,                                                                      \
                                            true);                                                                     \
                    }                                                                                                  \
                } else {                                                                                               \
                    LAUNCH_KERNEL_INNER(                                                                               \
                        NaiveScheduler, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, uint32_t, true, true);          \
                }                                                                                                      \
            } else {                                                                                                   \
                LAUNCH_KERNEL_INNER(NaiveScheduler, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, float, true);       \
            }                                                                                                          \
        } else {                                                                                                       \
            LAUNCH_KERNEL_INNER(NaiveScheduler, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, float, false);          \
        }                                                                                                              \
    } while (0)

#define LAUNCH_KERNEL_OUTER(...)                                                                                       \
    switch (group_size) {                                                                                              \
        case 16:                                                                                                       \
            LAUNCH_KERNEL(16, __VA_ARGS__);                                                                            \
            break;                                                                                                     \
        case 32:                                                                                                       \
            LAUNCH_KERNEL(32, __VA_ARGS__);                                                                            \
            break;                                                                                                     \
        case 64:                                                                                                       \
            LAUNCH_KERNEL(64, __VA_ARGS__);                                                                            \
            break;                                                                                                     \
        case 128:                                                                                                      \
            LAUNCH_KERNEL(128, __VA_ARGS__);                                                                           \
            break;                                                                                                     \
        default:                                                                                                       \
            TORCH_CHECK(false, "Unsupported group_size");                                                              \
    }                                                                                                                  \
    while (0)

    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16(input.scalar_type(), scalar_t, [&] {
        if (dst_type == at::ScalarType::Char) {
            LAUNCH_KERNEL_OUTER(scalar_t, int8_t);
            return true;
        } else if (dst_type == at::ScalarType::Float8_e4m3fn) {
            LAUNCH_KERNEL_OUTER(scalar_t, c10::Float8_e4m3fn);
            return true;
        }
        return false;
    });

#undef LAUNCH_KERNEL
#undef LAUNCH_KERNEL_INNER
}
}  // namespace rtp_llm
