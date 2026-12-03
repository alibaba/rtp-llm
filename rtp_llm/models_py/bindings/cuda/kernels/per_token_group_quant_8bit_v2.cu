// Adapt from https://github.com/sgl-project/sglang/blob/main/sgl-kernel/csrc/gemm/per_token_group_quant_8bit_v2.cu
#include "per_token_group_quant_8bit_v2.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Float8_e4m3fn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
// #include <flashinfer/vec_dtypes.cuh>
// #include "utils.h"
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"
#include "vec_dtypes.cuh"
#include "util.h"
namespace rtp_llm {

namespace {

__device__ __forceinline__ void pdl_grid_dependency_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace

template<int THREADS_PER_SUBWARP>
__device__ __forceinline__ float GroupReduceMax(float val, const unsigned mask) {
    static_assert((THREADS_PER_SUBWARP & (THREADS_PER_SUBWARP - 1)) == 0 && THREADS_PER_SUBWARP <= 16
                      && THREADS_PER_SUBWARP >= 1,
                  "THREADS_PER_SUBWARP must be 1, 2, 4, 8, or 16");

    if constexpr (THREADS_PER_SUBWARP >= 16) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
    }
    if constexpr (THREADS_PER_SUBWARP >= 8) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
    }
    if constexpr (THREADS_PER_SUBWARP >= 4) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
    }
    if constexpr (THREADS_PER_SUBWARP >= 2) {
        val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
    }
    return val;
}

__device__ __forceinline__ float fast_silu_exp(float val) {
    return (val <= -80.0f) ? 0.0f : ((val >= 80.0f) ? val : __fdividef(val, 1.0f + __expf(-val)));
}

__device__ __forceinline__ float fast_silu_exp_branchless(float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const float clamped = fminf(fmaxf(val, -80.0f), 80.0f);
    float       exp_neg;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp_neg) : "f"(clamped * __uint_as_float(0xbfb8aa3bu)));
    return (val <= -80.0f) ? 0.0f : ((val >= 80.0f) ? val : __fdividef(val, 1.0f + exp_neg));
#else
    return fast_silu_exp(val);
#endif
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

__device__ __forceinline__ float2 fmul2_rn_noftz(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t a64;
    uint64_t b64;
    uint64_t r64;
    std::memcpy(&a64, &a, sizeof(a64));
    std::memcpy(&b64, &b, sizeof(b64));
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(r64) : "l"(a64), "l"(b64));
    float2 r;
    std::memcpy(&r, &r64, sizeof(r));
    return r;
#else
    return fmul2_rn(a, b);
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

__device__ __forceinline__ void st_global_cs(const int4* ptr, const int4& value) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.cs.v4.s32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
                 "r"(value.x),
                 "r"(value.y),
                 "r"(value.z),
                 "r"(value.w));
#else
    st_global(ptr, value);
#endif
}

__device__ __forceinline__ int4 ld_global_nc(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_global_nc_ef_128(const int4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    int4 ret;
    asm volatile("ld.global.nc.L1::evict_first.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
#else
    return ld_global_nc(ptr);
#endif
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
        (void)num_local_experts;
        (void)hidden_dim_num_groups;
        subwarps_per_block = static_cast<int>(std::min<int64_t>(16, std::max<int64_t>(1, num_groups)));
        grid = dim3(
            static_cast<unsigned int>((static_cast<int64_t>(num_groups) + subwarps_per_block - 1) / subwarps_per_block));
        block = dim3(static_cast<unsigned int>(subwarps_per_block * threads_per_subwarp));
    }

    template<bool FUSE_SILU_AND_MUL, int GROUP_SIZE, int THREADS_PER_SUBWARP, typename FUNC>
    __device__ __forceinline__ static void execute(const int      subwarps_per_block,
                                                   const int      hidden_dim_num_groups,
                                                   const int      num_groups,
                                                   const int32_t* masked_m,
                                                   const int      num_tokens_per_expert,
                                                   FUNC           fn) {
        (void)masked_m;
        constexpr int expert_idx = 0;

        const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
        const int     lane_id    = threadIdx.x % THREADS_PER_SUBWARP;

        const int64_t block_group_id = static_cast<int64_t>(blockIdx.x) * subwarps_per_block;
        const int64_t group_id       = block_group_id + subwarp_id;
        if (group_id >= num_groups) {
            return;
        }
        const unsigned active_mask = __activemask();

        int64_t input_group_start_offset;
        if constexpr (!FUSE_SILU_AND_MUL) {
            input_group_start_offset = group_id * GROUP_SIZE;
        }

        const int token_idx = static_cast<int>(group_id / hidden_dim_num_groups);
        // At the hidden_size dimension, we are handling idx-th group
        const int hidden_dim_group_idx = static_cast<int>(group_id % hidden_dim_num_groups);

        if constexpr (FUSE_SILU_AND_MUL) {
            const int hidden_size    = hidden_dim_num_groups * GROUP_SIZE;
            input_group_start_offset = compute_input_group_start_offset<FUSE_SILU_AND_MUL>(
                expert_idx, token_idx, hidden_dim_group_idx, hidden_size, num_tokens_per_expert, GROUP_SIZE);
        }

        pdl_grid_dependency_sync();
        fn(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_group_start_offset, active_mask);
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
        (void)num_groups;
        subwarps_per_block = SUBWARPS_PER_BLOCK;
        TORCH_CHECK(hidden_dim_num_groups % subwarps_per_block == 0);
        grid  = dim3(hidden_dim_num_groups / subwarps_per_block, TOKEN_DIM_BLOCK_NUM_PER_EXPERT, num_local_experts);
        block = dim3(subwarps_per_block * threads_per_subwarp);
    }

    template<bool FUSE_SILU_AND_MUL, int GROUP_SIZE, int THREADS_PER_SUBWARP, typename FUNC>
    __device__ __forceinline__ static void execute(const int      subwarps_per_block,
                                                   const int      hidden_dim_num_groups,
                                                   const int      num_groups,
                                                   const int32_t* masked_m,
                                                   const int      num_tokens_per_expert,
                                                   FUNC           fn) {
        (void)subwarps_per_block;
        (void)num_groups;
        const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
        const int     lane_id    = threadIdx.x % THREADS_PER_SUBWARP;

        const int expert_idx      = blockIdx.z;
        const int token_idx_start = blockIdx.y;

        const int64_t hidden_dim_group_idx = blockIdx.x * SUBWARPS_PER_BLOCK + subwarp_id;

        pdl_grid_dependency_sync();
        const int curr_expert_token_num = masked_m[expert_idx];

        for (int token_idx = token_idx_start; token_idx < curr_expert_token_num;
             token_idx += TOKEN_DIM_BLOCK_NUM_PER_EXPERT) {
            const int     hidden_size              = hidden_dim_num_groups * GROUP_SIZE;
            const int64_t input_group_start_offset = compute_input_group_start_offset<FUSE_SILU_AND_MUL>(
                expert_idx, token_idx, hidden_dim_group_idx, hidden_size, num_tokens_per_expert, GROUP_SIZE);
            fn(expert_idx, token_idx, hidden_dim_group_idx, lane_id, input_group_start_offset, 0xffffffffu);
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
                                                  const int   num_groups,
                                                  const float eps,
                                                  // TODO can this be removed?
                                                  const int scale_expert_stride,
                                                  const int scale_hidden_stride,
                                                  const int num_tokens_per_expert) {
    using dst_dtype_info  = DtypeInfo<DST_DTYPE>;
    using scale_element_t = std::conditional_t<SCALE_UE8M0, uint8_t, float>;
    static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);

    SCHEDULER::execute<FUSE_SILU_AND_MUL, GROUP_SIZE, THREADS_PER_SUBWARP>(
        subwarps_per_block,
        hidden_dim_num_groups,
        num_groups,
        masked_m,
        num_tokens_per_expert,
        [&](const int      expert_idx,
            const int      token_idx,
            const int      hidden_dim_group_idx,
            const int      lane_id,
            const int64_t  input_group_start_offset,
            const unsigned active_mask) {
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
                constexpr int scale_token_stride = 1;

                const int hidden_idx_packed = hidden_dim_group_idx / num_elems_per_pack;
                const int pack_idx          = hidden_dim_group_idx % num_elems_per_pack;
                scale_output                = reinterpret_cast<scale_element_t*>(output_s)
                               + (expert_idx * scale_expert_stride * num_elems_per_pack
                                  + hidden_idx_packed * scale_hidden_stride * num_elems_per_pack
                                  + token_idx * scale_token_stride * num_elems_per_pack + pack_idx);
            } else {
                static_assert(!SCALE_UE8M0);
                scale_output = output_s + offset_num_groups;
            }

            // can speed up if too slow
            if constexpr (IS_COLUMN_MAJOR and SCALE_UE8M0) {
                const int remainder_num_groups = hidden_dim_num_groups % num_elems_per_pack;
                if ((remainder_num_groups != 0) and (hidden_dim_group_idx == hidden_dim_num_groups - 1)
                    and (lane_id < num_elems_per_pack - remainder_num_groups)) {
                    const int shift         = 1 + lane_id;
                    *(scale_output + shift) = 0;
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
                        const float activated = fast_silu_exp(gate);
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

            local_absmax = GroupReduceMax<THREADS_PER_SUBWARP>(local_absmax, active_mask);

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
    pdl_trigger_launch_completion();
}

template<int WARPS_PER_BLOCK, bool GATE_SECOND, bool SCALE_UE8M0>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
    fused_silu_mul_quant_fp8_ue8m0_kernel(const __nv_bfloat16* __restrict__ input,
                                          c10::Float8_e4m3fn* __restrict__ output_q,
                                          void* __restrict__ output_s,
                                          const int64_t num_warps,
                                          const int     K,
                                          const int     scale_cols,
                                          const int64_t aligned_M,
                                          const float   eps) {
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (warp_id >= num_warps) {
        return;
    }
    const int     lane_in_warp = threadIdx.x & 31;
    const int     lane_id      = lane_in_warp & 7;
    const int64_t token_idx    = warp_id / scale_cols;
    const int     flat_col     = static_cast<int>(warp_id - token_idx * scale_cols);
    const int     group_col    = flat_col * 4 + (lane_in_warp >> 3);
    const bool    valid_group  = (group_col < (K / 128));

    uint32_t       exp_biased = 0u;
    int64_t        out_offset = 0;
    __nv_bfloat162 act_bf2[8];
    float          y_scale = 0.0f, s_inv = 1.0f, local_absmax = eps;

    pdl_grid_dependency_sync();
    if (valid_group) {
        const int64_t col_off     = static_cast<int64_t>(group_col) * 128 + lane_id * 16;
        const int64_t gate_offset = token_idx * (static_cast<int64_t>(K) * 2) + col_off + (GATE_SECOND ? K : 0);
        const int64_t up_offset   = token_idx * (static_cast<int64_t>(K) * 2) + col_off + (GATE_SECOND ? 0 : K);
        out_offset                = token_idx * static_cast<int64_t>(K) + col_off;

        const int4* g_ptr = reinterpret_cast<const int4*>(input + gate_offset);
        const int4* u_ptr = reinterpret_cast<const int4*>(input + up_offset);
        const int4  g_i4[2] = {ld_global_nc_ef_128(g_ptr), ld_global_nc_ef_128(g_ptr + 1)};
        const int4  u_i4[2] = {ld_global_nc_ef_128(u_ptr), ld_global_nc_ef_128(u_ptr + 1)};
        __nv_bfloat162 gate_bf2[8], up_bf2[8];
        std::memcpy(gate_bf2, g_i4, sizeof(gate_bf2));
        std::memcpy(up_bf2, u_i4, sizeof(up_bf2));

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2         g2  = __bfloat1622float2(gate_bf2[p]);
            const float2         u2  = __bfloat1622float2(up_bf2[p]);
            const __nv_bfloat162 abf = __float22bfloat162_rn(
                make_float2(fast_silu_exp_branchless(g2.x) * u2.x, fast_silu_exp_branchless(g2.y) * u2.y));
            act_bf2[p]      = abf;
            const float2 f2 = __bfloat1622float2(abf);
            local_absmax    = fmaxf(local_absmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        }
    }

    local_absmax = GroupReduceMax<8>(local_absmax, 0xffffffffu);
    if (valid_group) {
        if constexpr (SCALE_UE8M0) {
            const uint32_t abs_bits = __float_as_uint(fmaxf(local_absmax, 4.48e-8f));
            exp_biased              = (abs_bits >= 0x7f800000u) ? 254u : min(254u, ((abs_bits + 0x1FFFFFu) >> 23) - 8u);
            y_scale                 = __uint_as_float((exp_biased < 254u) ? ((254u - exp_biased) << 23) : 0x00400000u);
        } else {
            s_inv = fmaxf(local_absmax, fmaxf(eps, 1e-30f)) / 448.0f;
            if (lane_id == 0) {
                static_cast<float*>(output_s)[static_cast<int64_t>(group_col) * aligned_M + token_idx] = s_inv;
            }
        }
    }
    if constexpr (SCALE_UE8M0) {
        const uint32_t pair   = exp_biased | (__shfl_xor_sync(0xffffffff, exp_biased, 8) << 8);
        const uint32_t packed = pair | (__shfl_xor_sync(0xffffffff, pair, 16) << 16);
        if (lane_in_warp == 0) {
            static_cast<uint32_t*>(output_s)[static_cast<int64_t>(flat_col) * aligned_M + token_idx] = packed;
        }
    }
    if (valid_group) {
        __nv_fp8x2_storage_t out_fp8x2[8];
        const float2         y_scale_2 = {y_scale, y_scale};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f2 = __bfloat1622float2(act_bf2[p]);
            float2       q2 = SCALE_UE8M0 ? fmul2_rn_noftz(f2, y_scale_2) : make_float2(f2.x / s_inv, f2.y / s_inv);
            q2.x            = fminf(fmaxf(q2.x, -448.0f), 448.0f);
            q2.y            = fminf(fmaxf(q2.y, -448.0f), 448.0f);
            out_fp8x2[p]    = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
        }
        int4 out_i4;
        std::memcpy(&out_i4, out_fp8x2, sizeof(out_i4));
        st_global_cs(reinterpret_cast<int4*>(output_q + out_offset), out_i4);
    }
    pdl_trigger_launch_completion();
}

inline void launch_fused_silu_mul_quant_fp8(const __nv_bfloat16* input,
                                            c10::Float8_e4m3fn*  output_q,
                                            void*                output_s,
                                            int64_t              M,
                                            int                  K,
                                            int64_t              aligned_M,
                                            float                eps,
                                            cudaStream_t         stream,
                                            bool                 gate_second = false,
                                            bool                 scale_ue8m0 = true) {
    if (M <= 0) {
        return;
    }
    const int     scale_cols = (K / 128 + 3) / 4;
    const int64_t num_warps  = M * scale_cols;
    auto          launch     = [&](auto warps_t, auto gate_t, auto ue8m_t) {
        constexpr int WB = decltype(warps_t)::value;
        const int64_t blocks = (num_warps + WB - 1) / WB;
        TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "grid blocks exceed int32 range");
        LAUNCH_KERNEL_WITH_PDL(
            (fused_silu_mul_quant_fp8_ue8m0_kernel<WB, decltype(gate_t)::value, decltype(ue8m_t)::value>),
            static_cast<unsigned int>(blocks), WB * 32, 0, stream, input, output_q, output_s, num_warps, K,
            scale_cols, aligned_M, eps);
    };
    auto dispatch_cfg = [&](auto warps_t) {
        gate_second ? (scale_ue8m0 ? launch(warps_t, std::true_type{}, std::true_type{})
                                   : launch(warps_t, std::true_type{}, std::false_type{}))
                    : (scale_ue8m0 ? launch(warps_t, std::false_type{}, std::true_type{})
                                   : launch(warps_t, std::false_type{}, std::false_type{}));
    };
    if (num_warps <= 512) {
        dispatch_cfg(std::integral_constant<int, 1>{});
    } else if (num_warps <= 2048) {
        dispatch_cfg(std::integral_constant<int, 2>{});
    } else if (num_warps <= 8192) {
        dispatch_cfg(std::integral_constant<int, 4>{});
    } else {
        dispatch_cfg(std::integral_constant<int, 8>{});
    }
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
    TORCH_CHECK(input.numel() > 0);

    CHECK_EQ(input.numel() % group_size, 0);
    const int64_t num_groups_64 = input.numel() / group_size / (fuse_silu_and_mul ? 2 : 1);
    TORCH_CHECK(num_groups_64 <= std::numeric_limits<int>::max(), "num_groups exceeds int32 range");
    const int num_groups = static_cast<int>(num_groups_64);

    const bool masked_layout = masked_m.has_value();
    TORCH_CHECK(output_s.dim() == (masked_layout ? 3 : 2));

    const int num_local_experts = masked_layout ? input.size(0) : 1;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto dst_type = output_q.scalar_type();

    const bool is_column_major       = output_s.stride(-2) < output_s.stride(-1);
    const int  hidden_dim_num_groups = static_cast<int>(output_q.size(-1)) / group_size;
    const int  num_tokens_per_expert = static_cast<int>(output_q.size(-2));
    const int  scale_expert_stride   = masked_layout ? static_cast<int>(output_s.stride(0)) : 0;
    const int  scale_hidden_stride   = static_cast<int>(output_s.stride(-1));

    if (preserve_silu_mul_rounding) {
        TORCH_CHECK(fuse_silu_and_mul && !masked_layout && is_column_major,
                    "Dense SiLU quant requires unmasked fused activation and column-major scales");
        TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16 && input.dim() == 2 && group_size == 128,
                    "Dense SiLU quant requires BF16 [tokens, 2 * hidden] and group_size=128");
        TORCH_CHECK(dst_type == at::ScalarType::Float8_e4m3fn && output_q.dim() == 2
                        && output_q.size(0) == input.size(0) && output_q.size(1) * 2 == input.size(1)
                        && output_q.size(1) % 128 == 0,
                    "Dense SiLU quant requires FP8 [tokens, hidden] and hidden divisible by 128");
        const int64_t expected_scale_cols  = scale_ue8m0 ? ((hidden_dim_num_groups + 3) / 4) : hidden_dim_num_groups;
        const auto    expected_scale_dtype = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;
        TORCH_CHECK(output_s.scalar_type() == expected_scale_dtype && output_s.size(0) == input.size(0)
                        && output_s.size(1) == expected_scale_cols && output_s.stride(0) == 1
                        && output_s.stride(1) == (input.size(0) + 3) / 4 * 4 && output_s.device() == input.device()
                        && output_q.device() == input.device(),
                    "Dense SiLU quant requires TMA-aligned column-major scales on the input device");
        CHECK_EQ(DtypeInfo<c10::Float8_e4m3fn>::MIN, min_8bit);
        CHECK_EQ(DtypeInfo<c10::Float8_e4m3fn>::MAX, max_8bit);
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 16 == 0,
                    "Dense SiLU quant requires 16-byte aligned input");

        const int64_t M         = input.size(0);
        const int     K         = static_cast<int>(output_q.size(1));
        const int64_t aligned_M = (M + 3) / 4 * 4;
        launch_fused_silu_mul_quant_fp8(static_cast<const __nv_bfloat16*>(input.data_ptr()),
                                        static_cast<c10::Float8_e4m3fn*>(output_q.data_ptr()),
                                        output_s.data_ptr(),
                                        M,
                                        K,
                                        aligned_M,
                                        static_cast<float>(eps),
                                        stream,
                                        false,
                                        scale_ue8m0);
        return;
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
        LAUNCH_KERNEL_WITH_PDL((per_token_group_quant_8bit_kernel<SCHEDULER, GROUP_SIZE, THREADS_PER_SUBWARP, T, DST_DTYPE, __VA_ARGS__>), \
                               grid,                                                                                   \
                               block,                                                                                  \
                               0,                                                                                      \
                               stream,                                                                                 \
                               static_cast<T*>(input.data_ptr()),                                                      \
                               static_cast<DST_DTYPE*>(output_q.data_ptr()),                                           \
                               static_cast<output_s_dtype*>(output_s.data_ptr()),                                      \
                               static_cast<int32_t*>(masked_m.has_value() ? masked_m->data_ptr() : 0),                 \
                               subwarps_per_block,                                                                     \
                               hidden_dim_num_groups,                                                                  \
                               num_groups,                                                                             \
                               static_cast<float>(eps),                                                                \
                               scale_expert_stride,                                                                    \
                               scale_hidden_stride,                                                                    \
                               num_tokens_per_expert);                                                                 \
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
        if (is_column_major) {                                                                                         \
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

namespace {

inline std::pair<int64_t, int> validate_dense_silu_quant_input(const at::Tensor& gate_up) {
    CHECK_INPUT(gate_up);
    TORCH_CHECK(gate_up.scalar_type() == at::ScalarType::BFloat16 && gate_up.dim() == 2 && gate_up.size(1) > 0
                    && gate_up.size(1) % 256 == 0,
                "Dense SiLU quant requires contiguous CUDA BF16 [tokens, 2 * hidden] with hidden divisible by 128");

    const int64_t M   = gate_up.size(0);
    const int64_t K64 = gate_up.size(1) / 2;
    TORCH_CHECK(K64 <= std::numeric_limits<int>::max(), "hidden size exceeds int32 range");
    TORCH_CHECK(M == 0 || reinterpret_cast<std::uintptr_t>(gate_up.data_ptr()) % 16 == 0,
                "Dense SiLU quant requires 16-byte aligned input");
    return {M, static_cast<int>(K64)};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> fused_silu_mul_per_token_group_quant_fp8_cuda(const at::Tensor& gate_up,
                                                                                 double            eps,
                                                                                 bool              scale_ue8m0,
                                                                                 bool              gate_second = false) {
    const auto [M, K]                   = validate_dense_silu_quant_input(gate_up);
    const int     hidden_dim_num_groups = K / 128;
    const int     scale_cols            = scale_ue8m0 ? ((hidden_dim_num_groups + 3) / 4) : hidden_dim_num_groups;
    const int64_t aligned_M             = (M + 3) / 4 * 4;
    const auto    scale_dtype           = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;

    at::Tensor x_q     = at::empty({M, K}, gate_up.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor x_s_buf = at::empty({scale_cols, aligned_M}, gate_up.options().dtype(scale_dtype));
    at::Tensor x_s     = x_s_buf.as_strided({M, scale_cols}, {1, M > 0 ? aligned_M : 1});

    if (M > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        launch_fused_silu_mul_quant_fp8(static_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
                                        static_cast<c10::Float8_e4m3fn*>(x_q.data_ptr()),
                                        x_s_buf.data_ptr(),
                                        M,
                                        K,
                                        aligned_M,
                                        static_cast<float>(eps),
                                        stream,
                                        gate_second,
                                        scale_ue8m0);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return std::make_tuple(std::move(x_q), std::move(x_s));
}

std::tuple<at::Tensor, at::Tensor> fused_silu_mul_per_token_group_quant_fp8_ue8m0_cuda(const at::Tensor& gate_up,
                                                                                       double            eps,
                                                                                       bool              gate_second) {
    return fused_silu_mul_per_token_group_quant_fp8_cuda(gate_up, eps, true, gate_second);
}
}  // namespace rtp_llm
