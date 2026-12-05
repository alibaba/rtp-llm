#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/vec_dtypes.cuh"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"
#include "rtp_llm/models_py/bindings/cuda/cuda_fp8_utils.h"
#include "rtp_llm/models_py/bindings/cuda/cuda_type_utils.cuh"
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cub/block/block_reduce.cuh>

#include <cmath>

#ifdef ENABLE_FP8
using namespace tensorrt_llm::common;
#endif

namespace rtp_llm {

#ifdef ENABLE_FP8
// Helper functions and kernels extracted from cuda_fp8_utils
constexpr int        CTA_SIZE  = 256;
static constexpr int kWarpSize = 32;

// Helper functions for invokeComputeFP8Quantize128
inline __device__ __nv_bfloat16 max_abs_op(bf16_4_t v) {
    return cuda_max(cuda_max<__nv_bfloat16>(cuda_abs(v.x)), cuda_max<__nv_bfloat16>(cuda_abs(v.y)));
}

inline __device__ __nv_bfloat16 max_abs_op(bf16_8_t v) {
    return cuda_max<__nv_bfloat16>(max_abs_op(bf16_4_t{v.x, v.y}), max_abs_op(bf16_4_t{v.z, v.w}));
}

inline __device__ __nv_bfloat162 mul(__nv_bfloat162 v, __nv_bfloat16 scale) {
    return bf16hmul2(v, bf162bf162(scale));
}

inline __device__ bf16_4_t mul(bf16_4_t v, __nv_bfloat16 scale) {
    bf16_4_t n;
    n.x = mul(v.x, scale);
    n.y = mul(v.y, scale);
    return n;
}

inline __device__ bf16_8_t mul(bf16_8_t v, __nv_bfloat16 scale) {
    bf16_8_t n;
    n.x = mul(v.x, scale);
    n.y = mul(v.y, scale);
    n.z = mul(v.z, scale);
    n.w = mul(v.w, scale);
    return n;
}

inline __device__ void convert_to_fp8(fp8_4_t* v, const bf16_4_t u) {
    v[0] = fp8_4_t(u.x, u.y);
}

inline __device__ void convert_to_fp8(fp8_8_t* v, const bf16_8_t u) {
    v[0].x = fp8_2_t(u.x);
    v[0].y = fp8_2_t(u.y);
    v[0].z = fp8_2_t(u.z);
    v[0].w = fp8_2_t(u.w);
}

template<typename T_S, bool COL_MAJOR_SCALE, int ELEM_PER_THREAD>
__global__ void computeFP8Quantize128Kernel(__nv_fp8_e4m3*       fp8_output,
                                            T_S*                 quant_ptr,
                                            const __nv_bfloat16* weights,
                                            const int64_t        dim0,
                                            const int64_t        dim1,
                                            const int64_t        size) {
    const int64_t global_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    using InputElem          = typename packed_type<__nv_bfloat16, ELEM_PER_THREAD>::type;
    using OutputElem         = typename packed_type<__nv_fp8_e4m3, ELEM_PER_THREAD>::type;
    auto weights_vec         = reinterpret_cast<InputElem const*>(weights);
    auto output_vec          = reinterpret_cast<OutputElem*>(fp8_output);

    if (global_idx * ELEM_PER_THREAD >= size) {
        return;
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;");
#endif
    auto                 w8              = weights_vec[global_idx];
    float                scale           = cuda_max((float)1e-4, (float)max_abs_op(w8));
    static constexpr int THREADS_PER_ROW = 128 / ELEM_PER_THREAD;
#pragma unroll
    for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
        scale = max(scale, __shfl_xor_sync(0xFFFFFFFF, scale, mask, THREADS_PER_ROW));
    }
    scale = scale / tensorrt_llm::common::FP8_E4M3_MAX;
    w8    = mul(w8, (__nv_bfloat16)(1 / scale));
    convert_to_fp8(output_vec + global_idx, w8);
    if (threadIdx.x % THREADS_PER_ROW == 0) {
        if constexpr (COL_MAJOR_SCALE) {
            const int64_t now_idx               = global_idx / THREADS_PER_ROW;
            const int64_t row_idx               = now_idx / dim1;
            const int64_t col_idx               = now_idx % dim1;
            quant_ptr[col_idx * dim0 + row_idx] = scale;
        } else {
            quant_ptr[global_idx / THREADS_PER_ROW] = scale;
        }
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

void invokeComputeFP8Quantize128(__nv_fp8_e4m3*       fp8_output,
                                 float*               quant_ptr,
                                 const __nv_bfloat16* weights,
                                 const int64_t        dim0,
                                 const int64_t        dim1,
                                 const int64_t        size,
                                 bool                 col_major_scale,
                                 cudaStream_t         stream) {
    RTP_LLM_CHECK(dim1 % 128 == 0);
    static constexpr int ELEM_PER_THREAD = 8;
    const int            num_per_grid    = CTA_SIZE / (128 / ELEM_PER_THREAD);
    dim3                 grid((size / 128 + num_per_grid - 1) / num_per_grid);
    dim3                 block(CTA_SIZE);
    if (col_major_scale) {
        LAUNCH_KERNEL_WITH_PDL((computeFP8Quantize128Kernel<float, true, ELEM_PER_THREAD>),
                               grid,
                               block,
                               0,
                               stream,
                               fp8_output,
                               quant_ptr,
                               weights,
                               dim0,
                               dim1 / 128,
                               size);
    } else {
        LAUNCH_KERNEL_WITH_PDL((computeFP8Quantize128Kernel<float, false, ELEM_PER_THREAD>),
                               grid,
                               block,
                               0,
                               stream,
                               fp8_output,
                               quant_ptr,
                               weights,
                               dim0,
                               dim1,
                               size);
    }
}

template<typename T>
__global__ void
per_tensor_absmax_kernel(const T* __restrict__ input, float* __restrict__ output_s, const int64_t num_elements) {
    float        max_value = 0.0f;
    unsigned int tid       = threadIdx.x;
    unsigned int gid       = blockIdx.x * blockDim.x + threadIdx.x;
    const int    grid_size = blockDim.x * gridDim.x;

    constexpr uint64_t vec_size = 16 / sizeof(T);
    using vec_t                 = rtp_llm::vec_t<T, vec_size>;

    const int64_t num_vec_elems = num_elements / vec_size;

    for (int64_t i = gid; i < num_vec_elems; i += grid_size) {
        vec_t input_vec;
        input_vec.cast_load(input + i * vec_size);

#pragma unroll
        for (uint64_t j = 0; j < vec_size; ++j) {
            float val = static_cast<float>(input_vec[j]);
            max_value = fmaxf(max_value, fabsf(val));
        }
    }

    const int64_t remaining_start = num_vec_elems * vec_size;
    for (int64_t idx = remaining_start + gid; idx < num_elements; idx += grid_size) {
        float val = static_cast<float>(input[idx]);
        max_value = fmaxf(max_value, fabsf(val));
    }

    max_value = blockReduceMax(max_value);

    if (tid == 0) {
        atomicMaxFloat(output_s, max_value / tensorrt_llm::common::FP8_E4M3_MAX);
    }
}

template<typename T, typename DST_DTYPE>
__global__ void per_tensor_quant_fp8_kernel(const T* __restrict__ input,
                                            DST_DTYPE* __restrict__ output,
                                            const float* __restrict__ scale,
                                            const int64_t num_elements,
                                            const int64_t output_elements) {
    const int   gid        = blockIdx.x * blockDim.x + threadIdx.x;
    const int   grid_size  = blockDim.x * gridDim.x;
    float       safe_scale = fmax(1e-9, *scale);
    const float scale_val  = 1.0f / safe_scale;

    // We want to store 128 bits of data at a time. 16 = 128 / 8 bits
    // Load is already vectorized, so 16 elements work for T.
    const uint64_t VEC_SIZE = 16;
    using vec_t             = rtp_llm::vec_t<T, VEC_SIZE>;

    const int64_t num_vec_elems = num_elements / VEC_SIZE;

    for (int64_t i = gid; i < num_vec_elems; i += grid_size) {
        vec_t input_vec;
        input_vec.cast_load(input + i * VEC_SIZE);

        DST_DTYPE output_arr[VEC_SIZE];
#pragma unroll
        for (uint64_t j = 0; j < VEC_SIZE; ++j) {
            float val     = fmax(fmin(static_cast<float>(input_vec[j]) * scale_val, tensorrt_llm::common::FP8_E4M3_MAX),
                             -tensorrt_llm::common::FP8_E4M3_MAX);
            output_arr[j] = static_cast<DST_DTYPE>(val);
        }
        *(uint4*)(output + i * VEC_SIZE) = *(uint4*)output_arr;
    }

    const int64_t remaining_start = num_vec_elems * VEC_SIZE;
    for (int64_t idx = remaining_start + gid; idx < num_elements; idx += grid_size) {
        float val   = fmax(-tensorrt_llm::common::FP8_E4M3_MAX,
                         fmin(static_cast<float>(input[idx]) * scale_val, tensorrt_llm::common::FP8_E4M3_MAX));
        output[idx] = static_cast<DST_DTYPE>(val);
    }
    // Padded GEMM rows share this launch; the amax above still uses only the
    // real input. Default-sized outputs do not enter the loop.
    for (int64_t idx = num_elements + gid; idx < output_elements; idx += grid_size) {
        output[idx] = static_cast<DST_DTYPE>(0.0f);
    }
}

// adapted from sglang
// ---------------------------------------------------------------------------
// 1. Warp‑local, no shared memory
//    • One warp handles one token.
//    • Eight tokens per 256‑thread CTA.
// ---------------------------------------------------------------------------
template<typename T, typename DST_DTYPE, int kTokensPerCTA = 8, int kVecSize = 16>
__global__ void per_token_quant_fp8_kernel(const T* __restrict__ input,
                                           DST_DTYPE* __restrict__ output_q,
                                           float* __restrict__ output_s,
                                           const int64_t hidden_dim,
                                           const int64_t num_tokens) {
    const int warp_id  = threadIdx.x / kWarpSize;        // 0‑7  (8 warps)
    const int lane_id  = threadIdx.x & (kWarpSize - 1);  // 0‑31
    const int token_id = blockIdx.x * kTokensPerCTA + warp_id;
    if (token_id >= num_tokens)
        return;

    // Global tensors for this token
    const T*   token_input  = input + token_id * hidden_dim;
    DST_DTYPE* token_output = output_q + token_id * hidden_dim;
    float*     token_scale  = output_s + token_id;

    //
    // Pass-1: Perform a warp reduce to find the max_value of a token's hidden_dim
    //
    float max_value             = 0.f;
    using vec_t                 = rtp_llm::vec_t<T, kVecSize>;
    const int32_t num_vec_elems = hidden_dim / kVecSize;

    for (int32_t i = lane_id; i < num_vec_elems; i += kWarpSize) {
        vec_t input_vec;
        input_vec.cast_load(token_input + i * kVecSize);

#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
            max_value = fmaxf(max_value, fabsf(static_cast<float>(input_vec[j])));
        }
    }

    float warp_max = warpReduceMax(max_value);

    __shared__ float scale;
    scale = warp_max / tensorrt_llm::common::FP8_E4M3_MAX;
    // Broadcast scale
    if (lane_id == 0) {
        token_scale[0] = scale;
    }
    float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

    //
    // Pass-2: quantize and write back
    //
    for (int i = lane_id; i < num_vec_elems; i += kWarpSize) {
        vec_t input_vec;
        input_vec.cast_load(token_input + i * kVecSize);
        DST_DTYPE output_arr[kVecSize];
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
            float val     = static_cast<float>(input_vec[j]) * scale_inv;
            val           = fmaxf(fminf(val, tensorrt_llm::common::FP8_E4M3_MAX), -tensorrt_llm::common::FP8_E4M3_MAX);
            output_arr[j] = static_cast<DST_DTYPE>(val);
        }
        if constexpr (kVecSize == 16) {
            *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
        } else {
            // Use element-wise copy for vector size 8 to ensure correctness
            for (int k = 0; k < kVecSize; ++k) {
                token_output[i * kVecSize + k] = output_arr[k];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2.  Baseline kernel (1 token / CTA, CUB block reduce)
// ---------------------------------------------------------------------------
template<typename T, typename DST_DTYPE, int kVecSize = 16>
__global__ void per_token_quant_fp8_small_batch_kernel(const T* __restrict__ input,
                                                       DST_DTYPE* __restrict__ output_q,
                                                       float* __restrict__ output_s,
                                                       const int64_t hidden_dim,
                                                       const int64_t num_tokens) {
    const int token_idx = blockIdx.x;
    if (token_idx >= num_tokens)
        return;

    const int tid       = threadIdx.x;
    const int block_dim = blockDim.x;

    const T*   token_input  = input + token_idx * hidden_dim;
    DST_DTYPE* token_output = output_q + token_idx * hidden_dim;

    float max_value = 0.0f;

    // Use template parameter for vector size
    using vec_t                 = rtp_llm::vec_t<T, kVecSize>;
    const int32_t num_vec_elems = hidden_dim / kVecSize;

    // Find max using vectorized loads
    for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
        vec_t input_vec;
        input_vec.cast_load(token_input + i * kVecSize);

#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
            float val = static_cast<float>(input_vec[j]);
            max_value = fmaxf(max_value, fabsf(val));
        }
    }

    max_value = blockReduceMax(max_value);

    __shared__ float scale;
    if (tid == 0) {
        scale               = max_value / tensorrt_llm::common::FP8_E4M3_MAX;
        output_s[token_idx] = scale;
    }
    __syncthreads();

    const float scale_inv = 1.0f / scale;

    // Quantize using vectorized loads
    for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
        vec_t input_vec;
        input_vec.cast_load(token_input + i * kVecSize);

        DST_DTYPE output_arr[kVecSize];
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
            float val = fmaxf(fminf(static_cast<float>(input_vec[j]) * scale_inv, tensorrt_llm::common::FP8_E4M3_MAX),
                              -tensorrt_llm::common::FP8_E4M3_MAX);
            output_arr[j] = static_cast<DST_DTYPE>(val);
        }

        if constexpr (kVecSize == 16) {
            *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
        } else {
            // Use element-wise copy for vector size 8 to ensure correctness
            for (int k = 0; k < kVecSize; ++k) {
                token_output[i * kVecSize + k] = output_arr[k];
            }
        }
    }
}

void per_tensor_quant_fp8(torch::Tensor input, torch::Tensor output_q, torch::Tensor output_s, bool is_static) {
    CHECK_INPUT(input);
    CHECK_INPUT(output_q);
    CHECK_INPUT(output_s);
    RTP_LLM_CHECK_WITH_INFO(output_q.numel() >= input.numel(), "FP8 quantized output must cover the input");
    if (is_static) {
        CHECK_EQ(output_s.numel(), 1);
    }

    const int     block_size   = 256;
    const int64_t num_elements = input.numel();
    RTP_LLM_CHECK_WITH_INFO(num_elements > 0, "FP8 per-tensor quantization requires nonempty input");
    assert(num_elements % (16 / input.element_size()) == 0);
    const int num_blocks = std::min<int64_t>((num_elements + block_size - 1) / block_size, 1024);

    dim3 grid(num_blocks);
    dim3 block(block_size);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(input.scalar_type(), scalar_t, [&] {
        if (is_static == false) {
            per_tensor_absmax_kernel<scalar_t><<<grid, block, 0, stream>>>(
                static_cast<scalar_t*>(input.data_ptr()), static_cast<float*>(output_s.data_ptr()), num_elements);
        }
        per_tensor_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3>
            <<<grid, block, 0, stream>>>(static_cast<scalar_t*>(input.data_ptr()),
                                         static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
                                         static_cast<float*>(output_s.data_ptr()),
                                         num_elements,
                                         output_q.numel());
        return true;
    });
}

void per_token_quant_fp8(at::Tensor input, at::Tensor output_q, at::Tensor output_s) {
    CHECK_INPUT(input);
    CHECK_INPUT(output_q);
    CHECK_INPUT(output_s);
    const auto    input_sizes = input.sizes();
    const int64_t num_tokens  = input_sizes[0];
    const int64_t hidden_dim  = input_sizes[1];
    TORCH_CHECK(hidden_dim % 8 == 0, "Hidden dimension must be divisible by 8, but got ", hidden_dim);
    cudaStream_t stream          = at::cuda::getCurrentCUDAStream();
    const int    sm_count        = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int    TOKENS_PER_CTA  = 8;
    const bool   use_warp_kernel = (num_tokens >= sm_count * 2 * TOKENS_PER_CTA);
    const bool   use_vec16       = (hidden_dim % 16 == 0);

    DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FLOAT_FP16(input.scalar_type(), scalar_t, [&] {
        if (use_warp_kernel) {
            // -------- warp‑local ---------------------------------------------------
            constexpr int THREADS = TOKENS_PER_CTA * kWarpSize;  // 256
            dim3          grid((num_tokens + TOKENS_PER_CTA - 1) / TOKENS_PER_CTA);
            dim3          block(THREADS);

            if (use_vec16) {
                per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 16>
                    <<<grid, block, 0, stream>>>(static_cast<const scalar_t*>(input.data_ptr()),
                                                 static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
                                                 static_cast<float*>(output_s.data_ptr()),
                                                 hidden_dim,
                                                 num_tokens);
            } else {
                per_token_quant_fp8_kernel<scalar_t, __nv_fp8_e4m3, TOKENS_PER_CTA, 8>
                    <<<grid, block, 0, stream>>>(static_cast<const scalar_t*>(input.data_ptr()),
                                                 static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
                                                 static_cast<float*>(output_s.data_ptr()),
                                                 hidden_dim,
                                                 num_tokens);
            }
        } else {
            constexpr int THREADS = 256;
            dim3          grid(num_tokens);
            dim3          block(THREADS);

            if (use_vec16) {
                per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 16>
                    <<<grid, block, 0, stream>>>(static_cast<const scalar_t*>(input.data_ptr()),
                                                 static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
                                                 static_cast<float*>(output_s.data_ptr()),
                                                 hidden_dim,
                                                 num_tokens);
            } else {
                per_token_quant_fp8_small_batch_kernel<scalar_t, __nv_fp8_e4m3, 8>
                    <<<grid, block, 0, stream>>>(static_cast<const scalar_t*>(input.data_ptr()),
                                                 static_cast<__nv_fp8_e4m3*>(output_q.data_ptr()),
                                                 static_cast<float*>(output_s.data_ptr()),
                                                 hidden_dim,
                                                 num_tokens);
            }
        }
        return true;
    });
}

namespace {

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

template<bool kAligned>
__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float (&dst)[4]) {
    if constexpr (kAligned) {
        const uint2          v  = *reinterpret_cast<const uint2*>(ptr);
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const float2         f0 = __bfloat1622float2(p0);
        const float2         f1 = __bfloat1622float2(p1);
        dst[0]                  = f0.x;
        dst[1]                  = f0.y;
        dst[2]                  = f1.x;
        dst[3]                  = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i] = __bfloat162float(ptr[i]);
        }
    }
}

template<bool kAligned, bool kStream = false>
__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float (&dst)[8]) {
    if constexpr (kAligned) {
        const uint4          v  = kStream ? __ldcs(reinterpret_cast<const uint4*>(ptr))
                                          : __ldg(reinterpret_cast<const uint4*>(ptr));
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
        const float2         f0 = __bfloat1622float2(p0);
        const float2         f1 = __bfloat1622float2(p1);
        const float2         f2 = __bfloat1622float2(p2);
        const float2         f3 = __bfloat1622float2(p3);
        dst[0]                  = f0.x;
        dst[1]                  = f0.y;
        dst[2]                  = f1.x;
        dst[3]                  = f1.y;
        dst[4]                  = f2.x;
        dst[5]                  = f2.y;
        dst[6]                  = f3.x;
        dst[7]                  = f3.y;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = __bfloat162float(ptr[i]);
        }
    }
}

// Match IEEE754 signed zero for masked-out rows: (+0.0f) * weight[d] * 0.5f preserves weight sign bit.
template<bool kAligned>
__device__ __forceinline__ uint32_t signed_zero_fp8x4_from_weight(const __nv_bfloat16* w_ptr) {
    if constexpr (kAligned) {
        const uint2    w  = *reinterpret_cast<const uint2*>(w_ptr);
        const uint32_t w0 = w.x;
        const uint32_t w1 = w.y;
        return ((w0 >> 8) & 0x80u) | ((w0 >> 16) & 0x8000u) | ((w1 << 8) & 0x800000u) | (w1 & 0x80000000u);
    } else {
        uint32_t z = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t sign = (static_cast<uint32_t>(__bfloat16_as_ushort(w_ptr[i])) >> 8) & 0x80u;
            z |= (sign << (i * 8));
        }
        return z;
    }
}

__device__ __forceinline__ void compute_ue8m0_exp_and_inv_scale(float amax, uint32_t& exp_u, float& inv_scale) {
    // Exact division by 448.0f (1 op per head) preserves exact power-of-2 boundaries such as 1.75 * 2^k.
    const float    scale_raw = fmaxf(amax / 448.0f, 1.0e-10f);
    const uint32_t bits      = __float_as_uint(scale_raw);
    const uint32_t raw_exp   = (bits >> 23) & 0xFFu;
    const uint32_t raw_mant  = bits & 0x7FFFFFu;
    if (raw_exp == 0xFFu) {
        exp_u     = 0xFFu;
        inv_scale = 0.0f;
    } else {
        exp_u = raw_exp + (raw_mant != 0u ? 1u : 0u);
        if (exp_u <= 253u) {
            inv_scale = __uint_as_float((254u - exp_u) << 23);
        } else if (exp_u == 254u) {
            inv_scale = __uint_as_float(0x00400000u);
        } else {
            exp_u     = 0xFFu;
            inv_scale = 0.0f;
        }
    }
}

__device__ __forceinline__ uint32_t pack_fp8x4_from_ptr(const float* v, float inv_scale) {
    const float    q0 = fminf(fmaxf(v[0] * inv_scale, -448.0f), 448.0f);
    const float    q1 = fminf(fmaxf(v[1] * inv_scale, -448.0f), 448.0f);
    const float    q2 = fminf(fmaxf(v[2] * inv_scale, -448.0f), 448.0f);
    const float    q3 = fminf(fmaxf(v[3] * inv_scale, -448.0f), 448.0f);
    const uint32_t lo =
        static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3));
    const uint32_t hi =
        static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(q2, q3), __NV_SATFINITE, __NV_E4M3));
    return lo | (hi << 16);
}

template<bool kAligned>
__device__ __forceinline__ void store_u32_fp8(uint8_t* ptr, uint32_t v) {
    if constexpr (kAligned) {
        *reinterpret_cast<uint32_t*>(ptr) = v;
    } else {
        ptr[0] = static_cast<uint8_t>(v & 0xFFu);
        ptr[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        ptr[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        ptr[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }
}

template<bool kAligned, bool kStream = false>
__device__ __forceinline__ void store_u64_fp8(uint8_t* ptr, uint2 v) {
    if constexpr (kAligned) {
        if constexpr (kStream) {
            __stcs(reinterpret_cast<uint2*>(ptr), v);
        } else {
            *reinterpret_cast<uint2*>(ptr) = v;
        }
    } else {
        store_u32_fp8<false>(ptr, v.x);
        store_u32_fp8<false>(ptr + 4, v.y);
    }
}

// Decode / small-M kernel: 128 threads = 4 warps = 1 pack (4 heads) x 1 row.
// Row-contiguous CTA scheduling: grid = (total_packs, rows), blockIdx.x = pg, blockIdx.y = row.
template<bool kAligned, bool kMasked>
__global__ __launch_bounds__(128) void rmsnorm_sigmoid_gate_group128_fp8_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const bool* __restrict__ valid_rows,
    uint8_t* __restrict__ out,
    int32_t* __restrict__ scale_wire,
    int64_t rows,
    int64_t heads,
    int64_t x_row_stride,
    int64_t x_head_stride,
    int64_t gate_row_stride,
    int64_t gate_head_stride,
    float   eps) {
    const int64_t  pg        = static_cast<int64_t>(blockIdx.x);
    const int64_t  row       = static_cast<int64_t>(blockIdx.y);
    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const int64_t  head      = pg * 4 + static_cast<int64_t>(warp_id);
    const int64_t  dim_base  = static_cast<int64_t>(lane) * 4;
    const int64_t  width     = heads * 128;
    const int64_t  aligned_m = (rows + 3) & ~3LL;
    const uint32_t pad_exp   = (rows * width >= 4LL * 1024 * 1024) ? 0u : 0x3Fu;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const bool row_valid = kMasked ? valid_rows[row] : true;
    uint32_t   exp_u     = pad_exp;

    if (head < heads) {
        uint8_t* out_ptr = out + row * width + head * 128 + dim_base;
        if constexpr (kMasked) {
            if (!row_valid) {
                store_u32_fp8<kAligned>(out_ptr, signed_zero_fp8x4_from_weight<kAligned>(weight + dim_base));
                exp_u = 105u;
            }
        }
        if (row_valid) {
            float w[4], a[4], b[4];
            load_bf16x4<kAligned>(weight + dim_base, w);
            load_bf16x4<kAligned>(x + row * x_row_stride + head * x_head_stride + dim_base, a);
            load_bf16x4<kAligned>(gate + row * gate_row_stride + head * gate_head_stride + dim_base, b);

            float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                ss += __shfl_xor_sync(0xffffffffu, ss, offset);
            }
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = __bfloat162float(__float2bfloat16((a[i] * inv) * w[i] * fast_sigmoid_f32(b[i])));
            }
            float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
            }
            amax = fmaxf(amax, 1.0e-4f);

            float inv_scale;
            compute_ue8m0_exp_and_inv_scale(amax, exp_u, inv_scale);
            store_u32_fp8<kAligned>(out_ptr, pack_fp8x4_from_ptr(v, inv_scale));
        }
    }

    __shared__ uint8_t s_exp[4];
    if (lane == 0u) {
        s_exp[warp_id] = static_cast<uint8_t>(exp_u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t packed_scale = static_cast<uint32_t>(s_exp[0]) | (static_cast<uint32_t>(s_exp[1]) << 8)
                                      | (static_cast<uint32_t>(s_exp[2]) << 16)
                                      | (static_cast<uint32_t>(s_exp[3]) << 24);
        scale_wire[pg * aligned_m + row] = static_cast<int32_t>(packed_scale);
        if (row == 0) {
            for (int64_t r = rows; r < aligned_m; ++r) {
                scale_wire[pg * aligned_m + r] = 0x7F7F7F7F;
            }
        }
    }
}

// Prefill / large-M kernel: 256 threads = 4 rows x 4 heads (1 pack) simultaneously,
// 16 threads/head (8 BF16/lane = LDG.E.128, 8 FP8/lane = STG.E.64),
// 32 regs/thread (100% SM103 occupancy = 8 CTAs/SM), 1 __syncthreads(), coalesced int4 scale_wire store.
// Supports both row-contiguous 2D grid (pg=blockIdx.x, quad=blockIdx.y when total_row_quads <= 65535)
// and transposed grid when total_row_quads > 65535 via kSwapGrid.
template<bool kAligned, bool kMasked, bool kSwapGrid>
__global__ __launch_bounds__(256) void rmsnorm_sigmoid_gate_group128_fp8_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const bool* __restrict__ valid_rows,
    uint8_t* __restrict__ out,
    int32_t* __restrict__ scale_wire,
    int64_t rows,
    int64_t heads,
    int64_t x_row_stride,
    int64_t x_head_stride,
    int64_t gate_row_stride,
    int64_t gate_head_stride,
    float   eps) {
    const int64_t  pg         = static_cast<int64_t>(kSwapGrid ? blockIdx.y : blockIdx.x);
    const int64_t  quad_idx   = static_cast<int64_t>(kSwapGrid ? blockIdx.x : blockIdx.y);
    const uint32_t row_local  = threadIdx.x >> 6;         // 0..3
    const uint32_t head_local = (threadIdx.x >> 4) & 3u;  // 0..3
    const uint32_t lane16     = threadIdx.x & 15u;        // 0..15
    const int64_t  dim_base   = static_cast<int64_t>(lane16) * 8;
    const int64_t  head       = pg * 4 + static_cast<int64_t>(head_local);
    const int64_t  row        = (quad_idx << 2) + static_cast<int64_t>(row_local);
    const int64_t  width      = heads * 128;
    const int64_t  aligned_m  = (rows + 3) & ~3LL;
    const uint32_t pad_exp    = (rows * width >= 4LL * 1024 * 1024) ? 0u : 0x3Fu;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    uint32_t exp_u;
    if (row >= rows) {
        exp_u = 0x7Fu;
    } else if (head >= heads) {
        exp_u = pad_exp;
    } else {
        const bool row_valid = kMasked ? valid_rows[row] : true;
        uint8_t*   out_ptr   = out + row * width + head * 128 + dim_base;
        if constexpr (kMasked) {
            if (!row_valid) {
                uint2 z;
                z.x = signed_zero_fp8x4_from_weight<kAligned>(weight + dim_base);
                z.y = signed_zero_fp8x4_from_weight<kAligned>(weight + dim_base + 4);
                store_u64_fp8<kAligned>(out_ptr, z);
                exp_u = 105u;
            }
        }
        if (row_valid) {
            float a[8], b[8], w[8];
            load_bf16x8<kAligned, true>(x + row * x_row_stride + head * x_head_stride + dim_base, a);
            load_bf16x8<kAligned, true>(gate + row * gate_row_stride + head * gate_head_stride + dim_base, b);
            load_bf16x8<kAligned, false>(weight + dim_base, w);

            float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3] + a[4] * a[4] + a[5] * a[5] + a[6] * a[6]
                       + a[7] * a[7];
            const uint32_t half_mask = (head_local & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                ss += __shfl_xor_sync(half_mask, ss, offset, 16);
            }
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

            float v[8];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = __bfloat162float(__float2bfloat16((a[i] * inv) * w[i] * fast_sigmoid_f32(b[i])));
                amax = fmaxf(amax, fabsf(v[i]));
            }
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, offset, 16));
            }
            amax = fmaxf(amax, 1.0e-4f);

            float inv_scale;
            compute_ue8m0_exp_and_inv_scale(amax, exp_u, inv_scale);
            uint2 fp8_8;
            fp8_8.x = pack_fp8x4_from_ptr(&v[0], inv_scale);
            fp8_8.y = pack_fp8x4_from_ptr(&v[4], inv_scale);
            store_u64_fp8<kAligned, true>(out_ptr, fp8_8);
        }
    }

    __shared__ alignas(16) uint8_t s_exp[4][4];
    if (lane16 == 0u) {
        s_exp[row_local][head_local] = static_cast<uint8_t>(exp_u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t* sw_ptr = scale_wire + pg * aligned_m + (quad_idx << 2);
        if constexpr (kAligned) {
            *reinterpret_cast<int4*>(sw_ptr) = *reinterpret_cast<const int4*>(&s_exp[0][0]);
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t p = static_cast<uint32_t>(s_exp[r][0]) | (static_cast<uint32_t>(s_exp[r][1]) << 8)
                                   | (static_cast<uint32_t>(s_exp[r][2]) << 16)
                                   | (static_cast<uint32_t>(s_exp[r][3]) << 24);
                sw_ptr[r] = static_cast<int32_t>(p);
            }
        }
    }
}


// Decode / small-M kernel for sigmoid_mul_group128_fp8:
// 128 threads = 4 warps = 1 pack (4 groups of 128) x 1 row.
template<bool kAligned, bool kMasked>
__global__ __launch_bounds__(128) void sigmoid_mul_group128_fp8_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const bool* __restrict__ valid_rows,
    uint8_t* __restrict__ out,
    int32_t* __restrict__ scale_wire,
    int64_t rows,
    int64_t groups,
    int64_t x_row_stride,
    int64_t gate_row_stride) {
    const int64_t  pg        = static_cast<int64_t>(blockIdx.x);
    const int64_t  row       = static_cast<int64_t>(blockIdx.y);
    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const int64_t  group     = pg * 4 + static_cast<int64_t>(warp_id);
    const int64_t  dim_base  = static_cast<int64_t>(lane) * 4;
    const int64_t  width     = groups * 128;
    const int64_t  aligned_m = (rows + 3) & ~3LL;
    const uint32_t pad_exp   = (rows * width >= 4LL * 1024 * 1024) ? 0u : 0x3Fu;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const bool row_valid = kMasked ? valid_rows[row] : true;
    uint32_t   exp_u     = pad_exp;

    if (group < groups) {
        uint8_t* out_ptr = out + row * width + group * 128 + dim_base;
        if constexpr (kMasked) {
            if (!row_valid) {
                store_u32_fp8<kAligned>(out_ptr, 0u);
                exp_u = 105u;
            }
        }
        if (row_valid) {
            float a[4], b[4];
            load_bf16x4<kAligned>(x + row * x_row_stride + group * 128 + dim_base, a);
            load_bf16x4<kAligned>(gate + row * gate_row_stride + group * 128 + dim_base, b);

            float v[4];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sig_bf16 = __bfloat162float(__float2bfloat16(fast_sigmoid_f32(b[i])));
                v[i]                 = __bfloat162float(__float2bfloat16(a[i] * sig_bf16));
                amax                 = fmaxf(amax, fabsf(v[i]));
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
            }
            amax = fmaxf(amax, 1.0e-4f);

            float inv_scale;
            compute_ue8m0_exp_and_inv_scale(amax, exp_u, inv_scale);
            store_u32_fp8<kAligned>(out_ptr, pack_fp8x4_from_ptr(v, inv_scale));
        }
    }

    __shared__ uint8_t s_exp[4];
    if (lane == 0u) {
        s_exp[warp_id] = static_cast<uint8_t>(exp_u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t packed_scale = static_cast<uint32_t>(s_exp[0]) | (static_cast<uint32_t>(s_exp[1]) << 8)
                                      | (static_cast<uint32_t>(s_exp[2]) << 16)
                                      | (static_cast<uint32_t>(s_exp[3]) << 24);
        scale_wire[pg * aligned_m + row] = static_cast<int32_t>(packed_scale);
        if (row == 0) {
            for (int64_t r = rows; r < aligned_m; ++r) {
                scale_wire[pg * aligned_m + r] = 0x7F7F7F7F;
            }
        }
    }
}

// Prefill / large-M kernel for sigmoid_mul_group128_fp8:
// 256 threads = 4 rows x 4 groups (1 pack) simultaneously, looping over
// quads_per_cta consecutive row-quads per CTA to eliminate multi-hundred-wave
// CTA overhead on ultra-wide CP8 shapes (e.g. [8960, 12288] = 24 packs).
// Uses normal coalesced LDG.E.128 / STG.E.64 (preserving L2 write-combining on
// SM103), coalesced int4 scale_wire stores, and SM90+ PDL once per CTA.
template<bool kAligned, bool kMasked, bool kSwapGrid>
__global__ __launch_bounds__(256) void sigmoid_mul_group128_fp8_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const bool* __restrict__ valid_rows,
    uint8_t* __restrict__ out,
    int32_t* __restrict__ scale_wire,
    int64_t rows,
    int64_t groups,
    int64_t x_row_stride,
    int64_t gate_row_stride,
    int64_t total_row_quads,
    int     quads_per_cta) {
    const int64_t  pg          = static_cast<int64_t>(kSwapGrid ? blockIdx.y : blockIdx.x);
    const int64_t  quad_base   = static_cast<int64_t>(kSwapGrid ? blockIdx.x : blockIdx.y) * quads_per_cta;
    const int64_t  quad_end    = min(quad_base + quads_per_cta, total_row_quads);
    const uint32_t row_local   = threadIdx.x >> 6;         // 0..3
    const uint32_t group_local = (threadIdx.x >> 4) & 3u;  // 0..3
    const uint32_t lane16      = threadIdx.x & 15u;        // 0..15
    const int64_t  dim_base    = static_cast<int64_t>(lane16) * 8;
    const int64_t  group       = pg * 4 + static_cast<int64_t>(group_local);
    const int64_t  width       = groups * 128;
    const int64_t  aligned_m   = (rows + 3) & ~3LL;
    const uint32_t pad_exp     = (rows * width >= 4LL * 1024 * 1024) ? 0u : 0x3Fu;
    const uint32_t half_mask   = (group_local & 1u) ? 0xFFFF0000u : 0x0000FFFFu;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    __shared__ alignas(16) uint8_t s_exp[4][4];

    for (int64_t quad_idx = quad_base; quad_idx < quad_end; ++quad_idx) {
        const int64_t row = (quad_idx << 2) + static_cast<int64_t>(row_local);
        uint32_t      exp_u;
        if (row >= rows) {
            exp_u = 0x7Fu;
        } else if (group >= groups) {
            exp_u = pad_exp;
        } else {
            const bool row_valid = kMasked ? valid_rows[row] : true;
            uint8_t*   out_ptr   = out + row * width + group * 128 + dim_base;
            if constexpr (kMasked) {
                if (!row_valid) {
                    store_u64_fp8<kAligned, false>(out_ptr, make_uint2(0u, 0u));
                    exp_u = 105u;
                }
            }
            if (row_valid) {
                float a[8], b[8];
                load_bf16x8<kAligned, false>(x + row * x_row_stride + group * 128 + dim_base, a);
                load_bf16x8<kAligned, false>(gate + row * gate_row_stride + group * 128 + dim_base, b);

                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sig_bf16 = __bfloat162float(__float2bfloat16(fast_sigmoid_f32(b[i])));
                    v[i]                 = __bfloat162float(__float2bfloat16(a[i] * sig_bf16));
                    amax                 = fmaxf(amax, fabsf(v[i]));
                }
#pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, offset, 16));
                }
                amax = fmaxf(amax, 1.0e-4f);

                float inv_scale;
                compute_ue8m0_exp_and_inv_scale(amax, exp_u, inv_scale);
                uint2 fp8_8;
                fp8_8.x = pack_fp8x4_from_ptr(&v[0], inv_scale);
                fp8_8.y = pack_fp8x4_from_ptr(&v[4], inv_scale);
                store_u64_fp8<kAligned, false>(out_ptr, fp8_8);
            }
        }

        if (lane16 == 0u) {
            s_exp[row_local][group_local] = static_cast<uint8_t>(exp_u);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int32_t* sw_ptr = scale_wire + pg * aligned_m + (quad_idx << 2);
            if constexpr (kAligned) {
                *reinterpret_cast<int4*>(sw_ptr) = *reinterpret_cast<const int4*>(&s_exp[0][0]);
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t p = static_cast<uint32_t>(s_exp[r][0]) | (static_cast<uint32_t>(s_exp[r][1]) << 8)
                                       | (static_cast<uint32_t>(s_exp[r][2]) << 16)
                                       | (static_cast<uint32_t>(s_exp[r][3]) << 24);
                    sw_ptr[r] = static_cast<int32_t>(p);
                }
            }
        }
        if (quad_idx + 1 < quad_end) {
            __syncthreads();
        }
    }
}

}  // namespace

void rmsnorm_sigmoid_gate_group128_fp8(at::Tensor                x,
                                       at::Tensor                gate,
                                       at::Tensor                weight,
                                       at::Tensor                out,
                                       at::Tensor                scale_wire,
                                       double                    eps,
                                       c10::optional<at::Tensor> valid_rows) {
    TORCH_CHECK(x.dim() == 3 && gate.dim() == 3 && weight.dim() == 1,
                "rmsnorm_sigmoid_gate_group128_fp8 requires 3D x/gate and 1D weight");
    TORCH_CHECK(x.sizes() == gate.sizes() && x.size(2) == 128 && weight.size(0) == 128,
                "rmsnorm_sigmoid_gate_group128_fp8 requires matching [rows, heads, 128] inputs and [128] weight");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16
                    && weight.scalar_type() == at::kBFloat16,
                "rmsnorm_sigmoid_gate_group128_fp8 requires BF16 inputs and weight");
    TORCH_CHECK(x.is_cuda() && gate.device() == x.device() && weight.device() == x.device(),
                "rmsnorm_sigmoid_gate_group128_fp8 tensors must share a CUDA device");
    TORCH_CHECK(x.stride(2) == 1 && gate.stride(2) == 1 && weight.stride(0) == 1,
                "rmsnorm_sigmoid_gate_group128_fp8 requires unit inner stride");

    const int64_t rows        = x.size(0);
    const int64_t heads       = x.size(1);
    const int64_t width       = heads * 128;
    const int64_t total_packs = (heads + 3) / 4;
    const int64_t aligned_m   = ((rows + 3) / 4) * 4;
    TORCH_CHECK(heads > 0 && total_packs <= 65535,
                "rmsnorm_sigmoid_gate_group128_fp8 requires 1 <= heads <= 262140");
    TORCH_CHECK(out.is_cuda() && out.device() == x.device() && out.is_contiguous()
                    && out.scalar_type() == at::kFloat8_e4m3fn && out.dim() == 2 && out.size(0) == rows
                    && out.size(1) == width,
                "rmsnorm_sigmoid_gate_group128_fp8 invalid out tensor");
    TORCH_CHECK(scale_wire.is_cuda() && scale_wire.device() == x.device() && scale_wire.is_contiguous()
                    && scale_wire.scalar_type() == at::kInt && scale_wire.dim() == 2
                    && scale_wire.size(0) == total_packs && scale_wire.size(1) == aligned_m,
                "rmsnorm_sigmoid_gate_group128_fp8 invalid scale_wire tensor");

    const bool* valid_rows_ptr = nullptr;
    if (valid_rows.has_value()) {
        TORCH_CHECK(valid_rows->is_cuda() && valid_rows->device() == x.device() && valid_rows->is_contiguous()
                        && valid_rows->scalar_type() == at::kBool && valid_rows->dim() == 1
                        && valid_rows->size(0) == rows,
                    "rmsnorm_sigmoid_gate_group128_fp8 requires contiguous CUDA bool [rows] valid_rows");
        valid_rows_ptr = valid_rows->data_ptr<bool>();
    }

    if (rows == 0) {
        return;
    }

    at::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t        stream = at::cuda::getCurrentCUDAStream(x.device().index());

    const auto*   x_ptr            = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto*   gate_ptr         = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr<at::BFloat16>());
    const auto*   w_ptr            = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
    auto*         out_ptr          = reinterpret_cast<uint8_t*>(out.data_ptr<at::Float8_e4m3fn>());
    auto*         sw_ptr           = scale_wire.data_ptr<int32_t>();
    const int64_t x_row_stride     = x.stride(0);
    const int64_t x_head_stride    = x.stride(1);
    const int64_t gate_row_stride  = gate.stride(0);
    const int64_t gate_head_stride = gate.stride(1);
    const float   eps_f            = static_cast<float>(eps);
    const bool    masked           = (valid_rows_ptr != nullptr);

    const auto ptr_mask = reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(gate_ptr)
                          | reinterpret_cast<uintptr_t>(w_ptr) | reinterpret_cast<uintptr_t>(out_ptr)
                          | reinterpret_cast<uintptr_t>(sw_ptr);
    const auto stride_bytes_mask = (static_cast<uintptr_t>(x_row_stride) | static_cast<uintptr_t>(x_head_stride)
                                    | static_cast<uintptr_t>(gate_row_stride)
                                    | static_cast<uintptr_t>(gate_head_stride))
                                   << 1;
    const bool aligned8  = ((ptr_mask | stride_bytes_mask) & 7u) == 0u;
    const bool aligned16 = ((ptr_mask | stride_bytes_mask) & 15u) == 0u;

    if (rows <= 256) {
        const dim3 grid(static_cast<unsigned int>(total_packs), static_cast<unsigned int>(rows));
        const dim3 block(128);
        auto       launch_decode = [&](auto kAlignedTag, auto kMaskedTag) {
            LAUNCH_KERNEL_WITH_PDL((rmsnorm_sigmoid_gate_group128_fp8_decode_kernel<decltype(kAlignedTag)::value,
                                                                                    decltype(kMaskedTag)::value>),
                                   grid,
                                   block,
                                   0,
                                   stream,
                                   x_ptr,
                                   gate_ptr,
                                   w_ptr,
                                   valid_rows_ptr,
                                   out_ptr,
                                   sw_ptr,
                                   rows,
                                   heads,
                                   x_row_stride,
                                   x_head_stride,
                                   gate_row_stride,
                                   gate_head_stride,
                                   eps_f);
        };
        if (aligned8) {
            if (masked) {
                launch_decode(std::true_type{}, std::true_type{});
            } else {
                launch_decode(std::true_type{}, std::false_type{});
            }
        } else {
            if (masked) {
                launch_decode(std::false_type{}, std::true_type{});
            } else {
                launch_decode(std::false_type{}, std::false_type{});
            }
        }
    } else {
        const int64_t total_row_quads = aligned_m >> 2;
        const bool    swap_grid       = (total_row_quads > 65535);
        const dim3    grid =
            swap_grid ? dim3(static_cast<unsigned int>(total_row_quads), static_cast<unsigned int>(total_packs))
                      : dim3(static_cast<unsigned int>(total_packs), static_cast<unsigned int>(total_row_quads));
        const dim3 block(256);
        auto       launch_prefill = [&](auto kAlignedTag, auto kMaskedTag, auto kSwapTag) {
            LAUNCH_KERNEL_WITH_PDL((rmsnorm_sigmoid_gate_group128_fp8_prefill_kernel<decltype(kAlignedTag)::value,
                                                                                     decltype(kMaskedTag)::value,
                                                                                     decltype(kSwapTag)::value>),
                                   grid,
                                   block,
                                   0,
                                   stream,
                                   x_ptr,
                                   gate_ptr,
                                   w_ptr,
                                   valid_rows_ptr,
                                   out_ptr,
                                   sw_ptr,
                                   rows,
                                   heads,
                                   x_row_stride,
                                   x_head_stride,
                                   gate_row_stride,
                                   gate_head_stride,
                                   eps_f);
        };
        if (aligned16 && !swap_grid) {
            if (masked) {
                launch_prefill(std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                launch_prefill(std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else if (aligned16 && swap_grid) {
            if (masked) {
                launch_prefill(std::true_type{}, std::true_type{}, std::true_type{});
            } else {
                launch_prefill(std::true_type{}, std::false_type{}, std::true_type{});
            }
        } else if (!swap_grid) {
            if (masked) {
                launch_prefill(std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                launch_prefill(std::false_type{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (masked) {
                launch_prefill(std::false_type{}, std::true_type{}, std::true_type{});
            } else {
                launch_prefill(std::false_type{}, std::false_type{}, std::true_type{});
            }
        }
    }
}


void sigmoid_mul_group128_fp8(at::Tensor                x,
                              at::Tensor                gate,
                              at::Tensor                out,
                              at::Tensor                scale_wire,
                              c10::optional<at::Tensor> valid_rows) {
    TORCH_CHECK(x.dim() == 2 && gate.dim() == 2 && x.sizes() == gate.sizes(),
                "sigmoid_mul_group128_fp8 requires matching 2D x and gate");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16,
                "sigmoid_mul_group128_fp8 requires BF16 inputs");
    TORCH_CHECK(x.is_cuda() && gate.device() == x.device(),
                "sigmoid_mul_group128_fp8 inputs must share a CUDA device");
    TORCH_CHECK(x.stride(1) == 1 && gate.stride(1) == 1,
                "sigmoid_mul_group128_fp8 requires unit inner stride");

    const int64_t rows  = x.size(0);
    const int64_t width = x.size(1);
    TORCH_CHECK(width > 0 && (width % 128 == 0),
                "sigmoid_mul_group128_fp8 requires width > 0 divisible by 128");
    const int64_t groups      = width / 128;
    const int64_t total_packs = (groups + 3) / 4;
    const int64_t aligned_m   = ((rows + 3) / 4) * 4;
    TORCH_CHECK(total_packs <= 65535,
                "sigmoid_mul_group128_fp8 requires total_packs <= 65535");
    TORCH_CHECK(out.is_cuda() && out.device() == x.device() && out.is_contiguous()
                    && out.scalar_type() == at::kFloat8_e4m3fn && out.dim() == 2 && out.size(0) == rows
                    && out.size(1) == width,
                "sigmoid_mul_group128_fp8 invalid out tensor");
    TORCH_CHECK(scale_wire.is_cuda() && scale_wire.device() == x.device() && scale_wire.is_contiguous()
                    && scale_wire.scalar_type() == at::kInt && scale_wire.dim() == 2
                    && scale_wire.size(0) == total_packs && scale_wire.size(1) == aligned_m,
                "sigmoid_mul_group128_fp8 invalid scale_wire tensor");

    const bool* valid_rows_ptr = nullptr;
    bool        masked         = false;
    if (valid_rows.has_value() && valid_rows->defined()) {
        const auto& vr = *valid_rows;
        TORCH_CHECK(vr.is_cuda() && vr.device() == x.device() && vr.is_contiguous() && vr.scalar_type() == at::kBool
                        && vr.dim() == 1 && vr.size(0) == rows,
                    "sigmoid_mul_group128_fp8 invalid valid_rows mask");
        valid_rows_ptr = vr.data_ptr<bool>();
        masked         = true;
    }

    if (rows == 0) {
        return;
    }

    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    const cudaStream_t                stream          = at::cuda::getCurrentCUDAStream(x.get_device());
    const __nv_bfloat16*              x_ptr           = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16*              gate_ptr        = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
    uint8_t*                          out_ptr         = reinterpret_cast<uint8_t*>(out.data_ptr());
    int32_t*                          sw_ptr          = scale_wire.data_ptr<int32_t>();
    const int64_t                     x_row_stride    = x.stride(0);
    const int64_t                     gate_row_stride = gate.stride(0);

    const bool aligned8 = ((reinterpret_cast<uintptr_t>(x_ptr) & 7u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(gate_ptr) & 7u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(out_ptr) & 3u) == 0u) && ((x_row_stride & 3LL) == 0LL)
                          && ((gate_row_stride & 3LL) == 0LL);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(gate_ptr) & 15u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(sw_ptr) & 15u) == 0u) && ((x_row_stride & 7LL) == 0LL)
                           && ((gate_row_stride & 7LL) == 0LL);

    if (rows <= 128) {
        const dim3 grid(static_cast<unsigned int>(total_packs), static_cast<unsigned int>(rows));
        const dim3 block(128);
        auto       launch_decode = [&](auto kAlignedTag, auto kMaskedTag) {
            LAUNCH_KERNEL_WITH_PDL((sigmoid_mul_group128_fp8_decode_kernel<decltype(kAlignedTag)::value,
                                                                           decltype(kMaskedTag)::value>),
                                   grid,
                                   block,
                                   0,
                                   stream,
                                   x_ptr,
                                   gate_ptr,
                                   valid_rows_ptr,
                                   out_ptr,
                                   sw_ptr,
                                   rows,
                                   groups,
                                   x_row_stride,
                                   gate_row_stride);
        };
        if (aligned8) {
            if (masked) {
                launch_decode(std::true_type{}, std::true_type{});
            } else {
                launch_decode(std::true_type{}, std::false_type{});
            }
        } else {
            if (masked) {
                launch_decode(std::false_type{}, std::true_type{});
            } else {
                launch_decode(std::false_type{}, std::false_type{});
            }
        }
    } else {
        const int64_t total_row_quads = aligned_m >> 2;
        const int64_t base_ctas       = total_packs * total_row_quads;
        int           quads_per_cta   = 1;
        if (base_ctas >= 16384 && total_row_quads >= 32) {
            quads_per_cta = 4;
        } else if (base_ctas >= 4096 && total_row_quads >= 16) {
            quads_per_cta = 2;
        }
        const int64_t grid_quads = (total_row_quads + quads_per_cta - 1) / quads_per_cta;
        const bool    swap_grid  = (grid_quads > 65535);
        const dim3    grid =
            swap_grid ? dim3(static_cast<unsigned int>(grid_quads), static_cast<unsigned int>(total_packs))
                      : dim3(static_cast<unsigned int>(total_packs), static_cast<unsigned int>(grid_quads));
        const dim3 block(256);
        auto       launch_prefill = [&](auto kAlignedTag, auto kMaskedTag, auto kSwapTag) {
            LAUNCH_KERNEL_WITH_PDL((sigmoid_mul_group128_fp8_prefill_kernel<decltype(kAlignedTag)::value,
                                                                            decltype(kMaskedTag)::value,
                                                                            decltype(kSwapTag)::value>),
                                   grid,
                                   block,
                                   0,
                                   stream,
                                   x_ptr,
                                   gate_ptr,
                                   valid_rows_ptr,
                                   out_ptr,
                                   sw_ptr,
                                   rows,
                                   groups,
                                   x_row_stride,
                                   gate_row_stride,
                                   total_row_quads,
                                   quads_per_cta);
        };
        if (aligned16 && !swap_grid) {
            if (masked) {
                launch_prefill(std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                launch_prefill(std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else if (aligned16 && swap_grid) {
            if (masked) {
                launch_prefill(std::true_type{}, std::true_type{}, std::true_type{});
            } else {
                launch_prefill(std::true_type{}, std::false_type{}, std::true_type{});
            }
        } else if (!swap_grid) {
            if (masked) {
                launch_prefill(std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                launch_prefill(std::false_type{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (masked) {
                launch_prefill(std::false_type{}, std::true_type{}, std::true_type{});
            } else {
                launch_prefill(std::false_type{}, std::false_type{}, std::true_type{});
            }
        }
    }
}

#endif  // ENABLE_FP8

}  // namespace rtp_llm
