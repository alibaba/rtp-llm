#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_reduce.cuh>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <torch/all.h>

#include <limits>
#include <type_traits>

#ifdef ENABLE_FP4
#include "rtp_llm/models_py/bindings/cuda/kernels/nvfp4_quant.cuh"
#endif
#include "rtp_llm/models_py/bindings/cuda/kernels/util.h"
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"

namespace rtp_llm {

// Get SM version (compute capability major * 10 + minor)
inline int getSMVersion() {
    int major = getComputeCapabilityMajor();
    int minor = getComputeCapabilityMinor();
    return major * 10 + minor;
}

#if defined(USING_CUDA13) && USING_CUDA13
namespace {

constexpr int kNvfp4QuantThreads    = 128;
constexpr int kNvfp4ThreadsPerScale = CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD;

struct Nvfp4Max {
    __device__ float operator()(float lhs, float rhs) const {
        return fmaxf(lhs, rhs);
    }
};

using Nvfp4InputVec = PackedVec<__nv_bfloat16>;

template<class T, int FixedWidth = 0, bool WarpRows = false>
__global__ void nvfp4_quantize_external_scale_kernel(const T*     input,
                                                     int64_t      row_stride,
                                                     int          rows,
                                                     int          padded_rows,
                                                     int          runtime_width,
                                                     const float* inverse_scale,
                                                     bool         rowwise,
                                                     uint32_t*    output,
                                                     uint8_t*     output_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const int width = FixedWidth ? FixedWidth : runtime_width;
    // Padding K to 64 preserves the two-lane group16 contract even for K=16
    // or K=32, and initializes all padding in the 128x4 scale tiles.
    const int vectors_per_row = ((width + 63) / 64 * 64) / CVT_FP4_ELTS_PER_THREAD;
    // A row per warp removes row/column division and exposes enough independent
    // CTAs for wide prefill tensors. All lanes still enter the shuffle, even
    // when K has fewer than 32 vectors; out-of-range lanes have no SF pointer.
    using Index                = std::conditional_t<WarpRows, int, int64_t>;
    const Index start          = WarpRows ? threadIdx.x % 32 : int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index step           = WarpRows ? 32 : int64_t(gridDim.x) * blockDim.x;
    const Index total          = WarpRows ? ((vectors_per_row + 31) / 32 * 32) : int64_t(padded_rows) * vectors_per_row;
    const float tensor_inverse = rowwise ? 1.0f : inverse_scale[0];
    for (Index index = start; index < total; index += step) {
        const int  row = WarpRows ? blockIdx.x * (kNvfp4QuantThreads / 32) + threadIdx.x / 32 : index / vectors_per_row;
        const int  col = WarpRows ? index : index % vectors_per_row;
        const bool valid = row < rows && col * CVT_FP4_ELTS_PER_THREAD < width;
        PackedVec<T> values{};
        if (valid) {
            const T* src = input + int64_t(row) * row_stride + col * CVT_FP4_ELTS_PER_THREAD;
            if (reinterpret_cast<uintptr_t>(src) % 16 == 0) {
                struct alignas(16) AlignedVec {
                    PackedVec<T> value;
                };
                values = reinterpret_cast<const AlignedVec*>(src)->value;
            } else {
                // A head/component slice can have unit inner stride without
                // a 16-byte aligned row address. Preserve the original dtype.
#pragma unroll
                for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
                    if constexpr (std::is_same_v<T, half>) {
                        values.elts[i] = __halves2half2(src[2 * i], src[2 * i + 1]);
                    } else {
                        values.elts[i] = __halves2bfloat162(src[2 * i], src[2 * i + 1]);
                    }
                }
            }
        }
        auto* sf =
            col < vectors_per_row ?
                cvt_quant_to_fp4_get_sf_out_offset<uint8_t, kNvfp4ThreadsPerScale>(row, col, width, output_scale) :
                nullptr;
        const float inv    = row < rows ? (rowwise ? inverse_scale[row] : tensor_inverse) : 1.0f;
        const auto  packed = cvt_warp_fp16_to_fp4<T, false, true>(values, inv, sf);
        if (valid) {
            output[int64_t(row) * (width / CVT_FP4_ELTS_PER_THREAD) + col] = packed;
        }
    }
#endif
}

__device__ __forceinline__ Nvfp4InputVec load_nvfp4_input_vec(const __nv_bfloat16* src) {
    struct alignas(16) AlignedInputVec {
        Nvfp4InputVec value;
    };
    static_assert(sizeof(Nvfp4InputVec) == 16);
    if (reinterpret_cast<uintptr_t>(src) % alignof(AlignedInputVec) == 0) {
        return reinterpret_cast<const AlignedInputVec*>(src)->value;
    }
    if (reinterpret_cast<uintptr_t>(src) % alignof(Nvfp4InputVec) == 0) {
        return *reinterpret_cast<const Nvfp4InputVec*>(src);
    }
    Nvfp4InputVec values;
#pragma unroll
    for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
        values.elts[i] = __halves2bfloat162(src[2 * i], src[2 * i + 1]);
    }
    return values;
}

template<int kPaddedRows>
__global__ __launch_bounds__(1024, 1) void nvfp4_quantize_strided_single_cta_128_kernel(
    const __nv_bfloat16* input,
    int64_t              row_stride,
    int                  rows,
    uint32_t*            output,
    uint8_t*             output_scale,
    float*               global_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kThreads       = 1024;
    constexpr int kWarps         = kThreads / 32;  // 32
    constexpr int kWidth         = 128;
    constexpr int kVectorsPerRow = kWidth / CVT_FP4_ELTS_PER_THREAD;  // 16
    constexpr int kIters         = (kPaddedRows * kVectorsPerRow) / kThreads;
    __shared__ float s_warp_max[kWarps];

    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release downstream PDL GEMM immediately so its static weight TMA loads
    // overlap with this quantization pass; its activation warp still waits on
    // griddepcontrol.wait until this kernel retires.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    Nvfp4InputVec cached[kIters];
    uint32_t      local_bits = 0;
#pragma unroll
    for (int j = 0; j < kIters; ++j) {
        const int index      = threadIdx.x + j * kThreads;
        const int row        = index >> 4;
        const int vector_col = index & 15;
        if (row < rows) {
            const auto* src = input + int64_t(row) * row_stride + vector_col * CVT_FP4_ELTS_PER_THREAD;
            cached[j]       = load_nvfp4_input_vec(src);
#pragma unroll
            for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
                local_bits = __vmaxu2(local_bits, reinterpret_cast<const uint32_t&>(cached[j].elts[i]) & 0x7fff7fff);
            }
        } else {
            cached[j] = Nvfp4InputVec{};
        }
    }
    float val = __uint_as_float(max(local_bits & 0xffffu, local_bits >> 16) << 16);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    if (lane_id == 0) {
        s_warp_max[warp_id] = val;
    }
    // Single CTA barrier: every warp independently reduces the 32 warp maxima
    // in registers so inverse_scale is ready across all 1024 threads with no
    // second __syncthreads().
    __syncthreads();
    float amax = s_warp_max[lane_id];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale         = fmaxf(amax, 1.0e-8f) * (1.0f / (6.0f * 448.0f));
    const float inverse_scale = __frcp_rn(scale);
    if (threadIdx.x == 0) {
        *global_scale = scale;
    }

#pragma unroll
    for (int j = 0; j < kIters; ++j) {
        const int index      = threadIdx.x + j * kThreads;
        const int row        = index >> 4;
        const int vector_col = index & 15;
        auto*     sf =
            cvt_quant_to_fp4_get_sf_out_offset<uint8_t, kNvfp4ThreadsPerScale>(row, vector_col, kWidth, output_scale);
        const auto packed = cvt_warp_fp16_to_fp4<__nv_bfloat16, false, true>(cached[j], inverse_scale, sf);
        if (row < rows) {
            output[index] = packed;
        }
    }
#endif
}

template<int FixedWidth = 0>
__global__ void nvfp4_quantize_strided_kernel(const __nv_bfloat16* input,
                                              int64_t              row_stride,
                                              int                  rows,
                                              int                  padded_rows,
                                              int                  runtime_width,
                                              float*               amax_partials,
                                              int64_t              num_partials,
                                              bool                 compute_amax,
                                              uint32_t*            output,
                                              uint8_t*             output_scale,
                                              float*               global_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    using BlockReduce = cub::BlockReduce<float, kNvfp4QuantThreads>;
    __shared__ BlockReduce::TempStorage reduce_storage;
    __shared__ float                    inverse_scale;
    const int                           width           = FixedWidth ? FixedWidth : runtime_width;
    const int                           vectors_per_row = width / CVT_FP4_ELTS_PER_THREAD;
    const int64_t                       start           = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int                           step            = gridDim.x * blockDim.x;
    if (compute_amax) {
        uint32_t      local_bits    = 0;
        const int64_t valid_vectors = int64_t(rows) * vectors_per_row;
        for (int64_t index = start; index < valid_vectors; index += step) {
            const auto* src =
                input + index / vectors_per_row * row_stride + index % vectors_per_row * CVT_FP4_ELTS_PER_THREAD;
            const auto values = load_nvfp4_input_vec(src);
#pragma unroll
            for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; ++i) {
                local_bits = __vmaxu2(local_bits, reinterpret_cast<const uint32_t&>(values.elts[i]) & 0x7fff7fff);
            }
        }
        const float local_max = __uint_as_float(max(local_bits & 0xffffu, local_bits >> 16) << 16);
        const float partial   = BlockReduce(reduce_storage).Reduce(local_max, Nvfp4Max{});
        if (threadIdx.x == 0) {
            amax_partials[blockIdx.x] = partial;
        }
        cooperative_groups::this_grid().sync();
        num_partials = gridDim.x;
    }
    float local_max = 0.0f;
    for (int64_t i = threadIdx.x; i < num_partials; i += blockDim.x) {
        local_max = fmaxf(local_max, amax_partials[i]);
    }
    const float amax = BlockReduce(reduce_storage).Reduce(local_max, Nvfp4Max{});
    if (threadIdx.x == 0) {
        // Match the online per-tensor scale and FlashInfer's input convention.
        const float scale = fmaxf(amax, 1.0e-8f) * (1.0f / (6.0f * 448.0f));
        inverse_scale     = __frcp_rn(scale);
        if (blockIdx.x == 0) {
            *global_scale = scale;
        }
    }
    __syncthreads();

    // K is a multiple of 64, so neither row tails nor the grid stride
    // split the pairs of lanes that share a group16 scale.
    const int64_t padded_vectors = int64_t(padded_rows) * vectors_per_row;
    for (int64_t index = start; index < padded_vectors; index += step) {
        const int row        = index / vectors_per_row;
        const int vector_col = index % vectors_per_row;
        auto*     sf =
            cvt_quant_to_fp4_get_sf_out_offset<uint8_t, kNvfp4ThreadsPerScale>(row, vector_col, width, output_scale);
        const bool    valid_row = row < rows;
        Nvfp4InputVec values{};
        if (valid_row) {
            const auto* src = input + int64_t(row) * row_stride + vector_col * CVT_FP4_ELTS_PER_THREAD;
            values          = load_nvfp4_input_vec(src);
        }
        const auto packed = cvt_warp_fp16_to_fp4<__nv_bfloat16, false, true>(values, inverse_scale, sf);
        if (valid_row) {
            output[index] = packed;
        }
    }
#endif
}

}  // namespace

void nvfp4_quantize(const torch::Tensor& input,
                    const torch::Tensor& inverse_global_scale,
                    torch::Tensor&       output,
                    torch::Tensor&       output_scale) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2
                    && (input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kHalf) && input.size(1) > 0
                    && input.size(1) % 16 == 0 && input.stride(1) == 1
                    && (input.size(0) <= 1 || input.stride(0) >= input.size(1)),
                "Expected non-overlapping CUDA BF16/FP16 rows with unit inner stride and K aligned to 16");
    const int64_t rows = input.size(0), width = input.size(1);
    const int64_t padded_rows   = (rows + 127) / 128 * 128;
    const int64_t padded_groups = (width / 16 + 3) / 4 * 4;
    TORCH_CHECK(padded_rows <= std::numeric_limits<int>::max() && width <= std::numeric_limits<int>::max() - 63,
                "NVFP4 dimensions exceed kernel indexing limits");
    auto check = [&](const torch::Tensor& t, at::ScalarType dtype) {
        TORCH_CHECK(t.device() == input.device() && t.is_contiguous() && t.scalar_type() == dtype,
                    "NVFP4 buffers must be contiguous, have the expected dtype and share the input device");
    };
    check(inverse_global_scale, at::kFloat);
    check(output, at::kByte);
    check(output_scale, at::kByte);
    TORCH_CHECK(inverse_global_scale.dim() <= 1
                    && (inverse_global_scale.numel() == 1 || inverse_global_scale.numel() == rows),
                "Expected one FP32 inverse global scale per tensor or per row");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == rows && output.size(1) == width / 2
                    && reinterpret_cast<uintptr_t>(output.data_ptr()) % alignof(uint32_t) == 0,
                "Expected aligned packed FP4 output [M,K/2]");
    TORCH_CHECK(output_scale.dim() == 2 && output_scale.size(0) == padded_rows && output_scale.size(1) == padded_groups,
                "Expected swizzled E4M3 scales [round_up(M,128),round_up(K/16,4)]");
    const c10::cuda::CUDAGuard guard(input.device());
    const auto*                props = at::cuda::getDeviceProperties(input.get_device());
    TORCH_CHECK(props->major == 10 && (props->minor == 0 || props->minor == 3),
                "NVFP4 quantization requires SM100 or SM103");
    if (rows == 0)
        return;
    const bool warp_rows = rows >= 4096 && (width == 1536 || width == 7168) && inverse_global_scale.numel() == 1;
    const int  blocks =
        warp_rows ?
             static_cast<int>(padded_rows / (kNvfp4QuantThreads / 32)) :
             static_cast<int>(std::min<int64_t>(
                (padded_rows * padded_groups * kNvfp4ThreadsPerScale + kNvfp4QuantThreads - 1) / kNvfp4QuantThreads,
                props->multiProcessorCount * 16));
    auto launch = [&](auto* typed_input) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typed_input)>>;
        // Keep arbitrary aligned K supported; specialize the actual K3.1
        // widths to remove integer division from every eight-value pack.
        const auto         kernel = warp_rows ? (width == 1536 ? nvfp4_quantize_external_scale_kernel<T, 1536, true> :
                                                                 nvfp4_quantize_external_scale_kernel<T, 7168, true>) :
                                    width == 128  ? nvfp4_quantize_external_scale_kernel<T, 128> :
                                    width == 1536 ? nvfp4_quantize_external_scale_kernel<T, 1536> :
                                    width == 7168 ? nvfp4_quantize_external_scale_kernel<T, 7168> :
                                                    nvfp4_quantize_external_scale_kernel<T>;
        cudaLaunchConfig_t config{};
        config.gridDim  = blocks;
        config.blockDim = kNvfp4QuantThreads;
        config.stream   = at::cuda::getCurrentCUDAStream(input.get_device());
        C10_CUDA_CHECK(cudaLaunchKernelEx(&config,
                                          kernel,
                                          typed_input,
                                          input.stride(0),
                                          static_cast<int>(rows),
                                          static_cast<int>(padded_rows),
                                          static_cast<int>(width),
                                          inverse_global_scale.data_ptr<float>(),
                                          inverse_global_scale.numel() != 1,
                                          reinterpret_cast<uint32_t*>(output.data_ptr()),
                                          output_scale.data_ptr<uint8_t>()));
    };
    if (input.scalar_type() == at::kHalf)
        launch(reinterpret_cast<const half*>(input.data_ptr()));
    else
        launch(reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nvfp4_quantize_strided_from_amax(const torch::Tensor& input,
                                      const torch::Tensor& amax_partials,
                                      torch::Tensor&       output,
                                      torch::Tensor&       output_scale,
                                      torch::Tensor&       global_scale,
                                      bool                 compute_amax) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 && input.dim() == 2 && input.size(1) > 0
                    && input.size(1) % 64 == 0 && input.size(1) <= std::numeric_limits<int>::max() && input.size(0) > 0
                    && input.stride(1) == 1 && (input.size(0) == 1 || input.stride(0) >= input.size(1)),
                "Expected CUDA BF16 rows with unit inner stride and K aligned to 64");
    const int64_t rows        = input.size(0);
    const int     width       = static_cast<int>(input.size(1));
    const int64_t padded_rows = (rows + 127) / 128 * 128;
    TORCH_CHECK(padded_rows <= std::numeric_limits<int>::max(), "Too many rows for NVFP4 quantization");
    const auto check_buffer = [&](const torch::Tensor& tensor, at::ScalarType dtype) {
        TORCH_CHECK(tensor.device() == input.device() && tensor.is_contiguous() && tensor.scalar_type() == dtype,
                    "NVFP4 quantization buffers must be contiguous and on the input device");
    };
    check_buffer(amax_partials, at::kFloat);
    check_buffer(output, at::kByte);
    check_buffer(output_scale, at::kByte);
    check_buffer(global_scale, at::kFloat);
    TORCH_CHECK(amax_partials.dim() == 1 && amax_partials.numel() > 0, "Expected nonempty amax partials");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == rows && output.size(1) == width / 2
                    && reinterpret_cast<uintptr_t>(output.data_ptr()) % alignof(uint32_t) == 0,
                "Expected aligned packed FP4 output [M,K/2]");
    TORCH_CHECK(output_scale.dim() == 2 && output_scale.size(0) == padded_rows
                    && output_scale.size(1) == width / CVT_FP4_SF_VEC_SIZE,
                "Expected swizzled E4M3 scales [round_up(M,128),K/16]");
    TORCH_CHECK(global_scale.dim() == 1 && global_scale.numel() == 1, "Expected one FP32 global scale");

    const c10::cuda::CUDAGuard guard(input.device());
    const auto*                props = at::cuda::getDeviceProperties(input.get_device());
    TORCH_CHECK(props->major == 10 && (props->minor == 0 || props->minor == 3),
                "Strided NVFP4 quantization requires SM100 or SM103");
    // Keep F_b's narrow width specialized and avoid runtime division in the
    // wide projections used by K3.1. Other aligned widths share the generic path.
    if (compute_amax && width == 128 && (padded_rows == 128 || padded_rows == 256)) {
        cudaLaunchAttribute pdl_attr{};
        pdl_attr.id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
        pdl_attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t fast_cfg{};
        fast_cfg.gridDim  = 1;
        fast_cfg.blockDim = 1024;
        fast_cfg.stream   = at::cuda::getCurrentCUDAStream(input.get_device());
        fast_cfg.attrs    = &pdl_attr;
        fast_cfg.numAttrs = 1;
        auto* fast_kernel = padded_rows == 128 ? nvfp4_quantize_strided_single_cta_128_kernel<128>
                                               : nvfp4_quantize_strided_single_cta_128_kernel<256>;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&fast_cfg,
                                          fast_kernel,
                                          reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
                                          input.stride(0),
                                          static_cast<int>(rows),
                                          reinterpret_cast<uint32_t*>(output.data_ptr()),
                                          output_scale.data_ptr<uint8_t>(),
                                          global_scale.data_ptr<float>()));
        return;
    }
    const auto    kernel         = width == 128  ? nvfp4_quantize_strided_kernel<128> :
                                   width == 1536 ? nvfp4_quantize_strided_kernel<1536> :
                                   width == 7168 ? nvfp4_quantize_strided_kernel<7168> :
                                                   nvfp4_quantize_strided_kernel<>;
    const int64_t padded_vectors = padded_rows * (width / CVT_FP4_ELTS_PER_THREAD);
    int blocks = static_cast<int>(std::min<int64_t>((padded_vectors + kNvfp4QuantThreads - 1) / kNvfp4QuantThreads,
                                                    props->multiProcessorCount * 4));
    cudaLaunchConfig_t  config{};
    cudaLaunchAttribute attr{};
    if (compute_amax) {
        int active_blocks;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, kernel, kNvfp4QuantThreads, 0));
        blocks = std::min(blocks, active_blocks * props->multiProcessorCount);
        TORCH_CHECK(props->cooperativeLaunch && blocks > 0 && amax_partials.numel() >= blocks,
                    "Strided NVFP4 needs a cooperative grid and one partial per block");
        attr.id              = cudaLaunchAttributeCooperative;
        attr.val.cooperative = 1;
        config.attrs         = &attr;
        config.numAttrs      = 1;
    }
    config.gridDim  = blocks;
    config.blockDim = kNvfp4QuantThreads;
    config.stream   = at::cuda::getCurrentCUDAStream(input.get_device());
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config,
                                      kernel,
                                      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
                                      input.stride(0),
                                      static_cast<int>(rows),
                                      static_cast<int>(padded_rows),
                                      width,
                                      amax_partials.data_ptr<float>(),
                                      amax_partials.numel(),
                                      compute_amax,
                                      reinterpret_cast<uint32_t*>(output.data_ptr()),
                                      output_scale.data_ptr<uint8_t>(),
                                      global_scale.data_ptr<float>()));
}
#endif

__device__ __forceinline__ float silu(const float& val) {
    return val / (1.0f + __expf(-val));
}

template<class Type>
inline __device__ void silu_and_mul(PackedVec<Type>& x_vec, const PackedVec<Type>& y_vec) {
    float2 x[CVT_FP4_ELTS_PER_THREAD / 2];
    float2 y[CVT_FP4_ELTS_PER_THREAD / 2];

#pragma unroll
    for (int i = 0; i < CVT_FP4_ELTS_PER_THREAD / 2; i++) {
        if constexpr (std::is_same_v<Type, half>) {
            x[i]          = __half22float2(x_vec.elts[i]);
            y[i]          = __half22float2(y_vec.elts[i]);
            x[i].x        = silu(x[i].x) * y[i].x;
            x[i].y        = silu(x[i].y) * y[i].y;
            x_vec.elts[i] = __float22half2_rn(x[i]);
        } else {
            x[i]          = __bfloat1622float2(x_vec.elts[i]);
            y[i]          = __bfloat1622float2(y_vec.elts[i]);
            x[i].x        = silu(x[i].x) * y[i].x;
            x[i].y        = silu(x[i].y) * y[i].y;
            x_vec.elts[i] = __float22bfloat162_rn(x[i]);
        }
    }
}

// Use UE4M3 by default.
template<class Type, bool UE8M0_SF = false, bool SMALL_NUM_EXPERTS = false>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__launch_bounds__(512, 4) cvt_fp16_to_fp4(
#else
cvt_fp16_to_fp4(
#endif
    int32_t      numRows,
    int32_t      numCols,
    Type const*  in,
    float const* SFScale,
    uint32_t*    out,
    uint32_t*    SFout,
    uint32_t*    input_offset_by_experts,
    uint32_t*    output_scale_offset_by_experts,
    int32_t*     mask,
    int          n_experts,
    bool         low_latency) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    using PackedVec                                 = PackedVec<Type>;
    static constexpr int CVT_FP4_NUM_THREADS_PER_SF = (CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD);
    static_assert(sizeof(PackedVec) == sizeof(Type) * CVT_FP4_ELTS_PER_THREAD, "Vec size is not matched.");

    // Input tensor row/col loops.
    int tid        = blockIdx.x * blockDim.x + threadIdx.x;
    int colsPerRow = numCols / CVT_FP4_ELTS_PER_THREAD;
    // TODO(kaixih@nvidia): For now, we assume mask is used together with
    // silu_and_mal. Maybe we want a more general behavior of mask later. In the
    // silu case, the input last dim doubles.
    bool use_mask         = mask != nullptr;
    int  actualColsPerRow = use_mask ? colsPerRow * 2 : colsPerRow;

    // Each global thread processes one element
    for (int globalIdx = tid; globalIdx < numRows * colsPerRow; globalIdx += gridDim.x * blockDim.x) {
        // Calculate which row and column this global thread should process
        int rowIdx = globalIdx / colsPerRow;
        int colIdx = globalIdx % colsPerRow;

        // Find index within the experts using different strategies based on expert
        // count
        int rowIdx_in_expert = 0;
        int expert_idx       = 0;

        if constexpr (SMALL_NUM_EXPERTS) {
            for (int i = 0; i < n_experts; i++) {
                uint32_t current_offset = __ldca(&input_offset_by_experts[i]);
                uint32_t next_offset    = __ldca(&input_offset_by_experts[i + 1]);
                if (rowIdx >= current_offset && rowIdx < next_offset) {
                    rowIdx_in_expert = rowIdx - current_offset;
                    expert_idx       = i;
                    break;
                }
            }
        } else {
            // Load input offsets into registers first, then do the computation.
            // Local array size set to 17 because of register limit.
            uint32_t local_offsets[17];
            for (int chunk_start = 0; chunk_start < n_experts; chunk_start += 16) {
                *reinterpret_cast<int4*>(local_offsets) =
                    __ldca(reinterpret_cast<const int4*>(&input_offset_by_experts[chunk_start]));
                *reinterpret_cast<int4*>(local_offsets + 4) =
                    __ldca(reinterpret_cast<const int4*>(&input_offset_by_experts[chunk_start + 4]));
                *reinterpret_cast<int4*>(local_offsets + 8) =
                    __ldca(reinterpret_cast<const int4*>(&input_offset_by_experts[chunk_start + 8]));
                *reinterpret_cast<int4*>(local_offsets + 12) =
                    __ldca(reinterpret_cast<const int4*>(&input_offset_by_experts[chunk_start + 12]));
                local_offsets[16] = __ldca(&input_offset_by_experts[chunk_start + 16]);

// Check against the 16 loaded offsets
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    if (rowIdx >= local_offsets[i] && rowIdx < local_offsets[i + 1]) {
                        rowIdx_in_expert = rowIdx - local_offsets[i];
                        expert_idx       = chunk_start + i;
                        break;
                    }
                }
            }
        }

        // Early exit when using masks.
        if (use_mask && rowIdx_in_expert >= mask[expert_idx]) {
            continue;
        }

        int64_t   inOffset = rowIdx * actualColsPerRow + colIdx;
        PackedVec in_vec   = reinterpret_cast<PackedVec const*>(in)[inOffset];
        if (use_mask) {
            PackedVec in_vec_mul = reinterpret_cast<PackedVec const*>(in)[inOffset + colsPerRow];
            silu_and_mul(in_vec, in_vec_mul);
        }

        // Get the output tensor offset.
        // Same as inOffset because 8 elements are packed into one uint32_t.
        int64_t outOffset = rowIdx * colsPerRow + colIdx;
        auto&   out_pos   = out[outOffset];

        // Get the global scaling factor, which will be applied to the SF.
        // Note SFScale is the same as next GEMM's alpha, which is
        // (448.f / (Alpha_A / 6.f)).
        float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[expert_idx];

        int factor = CVT_FP4_SF_VEC_SIZE * 4;
        // The actual output_scales dim is computed from the padded numCols.
        int32_t   numCols_padded  = (numCols + factor - 1) / factor * factor;
        int       numCols_SFout   = numCols_padded / CVT_FP4_SF_VEC_SIZE / 4;
        uint32_t* SFout_in_expert = SFout + output_scale_offset_by_experts[expert_idx] * numCols_SFout;

        auto sf_out = cvt_quant_to_fp4_get_sf_out_offset<uint32_t, CVT_FP4_NUM_THREADS_PER_SF>(
            rowIdx_in_expert, colIdx, numCols, SFout_in_expert);

        out_pos = cvt_warp_fp16_to_fp4<Type, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
    }
#endif
}

// Use UE4M3 by default.
template<class Type, bool UE8M0_SF = false>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__launch_bounds__(512, 4) cvt_fp16_to_fp4_expert(
#else
cvt_fp16_to_fp4_expert(
#endif
    int32_t      numRows,
    int32_t      numCols,
    Type const*  in,
    float const* SFScale,
    uint32_t*    out,
    uint32_t*    SFout,
    int32_t*     mask,
    bool         use_silu_and_mul,
    int          n_experts) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    using PackedVec                                 = PackedVec<Type>;
    static constexpr int CVT_FP4_NUM_THREADS_PER_SF = (CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD);
    static_assert(sizeof(PackedVec) == sizeof(Type) * CVT_FP4_ELTS_PER_THREAD, "Vec size is not matched.");

    // Input tensor row/col loops.
    int tid       = blockIdx.x * blockDim.x + threadIdx.x;
    int stride    = (gridDim.x * blockDim.x) / n_experts;
    int remainder = (gridDim.x * blockDim.x) % n_experts;
    int expert_idx;
    int tid_in_expert;
    int actual_stride;
    if (remainder > 0) {
        int bound = remainder * (stride + 1);
        if (tid < bound) {
            expert_idx    = tid / (stride + 1);
            tid_in_expert = tid % (stride + 1);
            actual_stride = stride + 1;
        } else {
            expert_idx    = remainder + (tid - bound) / stride;
            tid_in_expert = (tid - bound) % stride;
            actual_stride = stride;
        }
    } else {
        expert_idx    = tid / stride;
        tid_in_expert = tid % stride;
        actual_stride = stride;
    }
    int m        = numRows / n_experts;
    int padded_m = (m + (128 - 1)) / 128 * 128;

    int colsPerRow = numCols / CVT_FP4_ELTS_PER_THREAD;
    // TODO(kaixih@nvidia): For now, we assume mask is used together with
    // silu_and_mal. Maybe we want a more general behavior of mask later. In the
    // silu case, the input last dim doubles.
    bool use_mask         = mask != nullptr;
    int  actualColsPerRow = use_silu_and_mul ? colsPerRow * 2 : colsPerRow;

    // Each global thread processes one element
    for (int globalIdx = tid_in_expert + expert_idx * m * colsPerRow; globalIdx < (expert_idx + 1) * m * colsPerRow;
         globalIdx += actual_stride) {
        // Calculate which row and column this global thread should process
        int rowIdx = globalIdx / colsPerRow;
        int colIdx = globalIdx % colsPerRow;

        // Find index within the experts
        int rowIdx_in_expert = rowIdx - expert_idx * m;

        // Early exit when using masks.
        if (use_mask && rowIdx_in_expert >= mask[expert_idx]) {
            break;
        }

        int64_t   inOffset = rowIdx * actualColsPerRow + colIdx;
        PackedVec in_vec   = reinterpret_cast<PackedVec const*>(in)[inOffset];
        if (use_silu_and_mul) {
            PackedVec in_vec_mul = reinterpret_cast<PackedVec const*>(in)[inOffset + colsPerRow];
            silu_and_mul(in_vec, in_vec_mul);
        }

        // Get the output tensor offset.
        // Same as inOffset because 8 elements are packed into one uint32_t.
        int64_t outOffset = rowIdx * colsPerRow + colIdx;
        auto&   out_pos   = out[outOffset];

        // Get the global scaling factor, which will be applied to the SF.
        // Note SFScale is the same as next GEMM's alpha, which is
        // (448.f / (Alpha_A / 6.f)).
        float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[expert_idx];

        int factor = CVT_FP4_SF_VEC_SIZE * 4;
        // The actual output_scales dim is computed from the padded numCols.
        int32_t   numCols_padded  = (numCols + factor - 1) / factor * factor;
        int       numCols_SFout   = numCols_padded / CVT_FP4_SF_VEC_SIZE / 4;
        uint32_t* SFout_in_expert = SFout + expert_idx * padded_m * numCols_SFout;

        auto sf_out = cvt_quant_to_fp4_get_sf_out_offset<uint32_t, CVT_FP4_NUM_THREADS_PER_SF>(
            rowIdx_in_expert, colIdx, numCols, SFout_in_expert);

        out_pos = cvt_warp_fp16_to_fp4<Type, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
    }
#endif
}

// Kernel for LARGE_M_TOPK = true (large m_topk optimized version)
template<class Type, bool UE8M0_SF = false, bool SMALL_NUM_EXPERTS = false>
__global__ void
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__launch_bounds__(1024, 4) cvt_fp16_to_fp4(
#else
cvt_fp16_to_fp4(
#endif
    int32_t      numRows,
    int32_t      numCols,
    Type const*  in,
    float const* SFScale,
    uint32_t*    out,
    uint32_t*    SFout,
    uint32_t*    input_offset_by_experts,
    uint32_t*    output_scale_offset_by_experts,
    int32_t*     mask,
    int          n_experts) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    using PackedVec                                 = PackedVec<Type>;
    static constexpr int CVT_FP4_NUM_THREADS_PER_SF = (CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD);
    static_assert(sizeof(PackedVec) == sizeof(Type) * CVT_FP4_ELTS_PER_THREAD, "Vec size is not matched.");
    extern __shared__ uint32_t shared_input_offsets[];

    // Load input offsets into shared memory.
    // If n_experts is larger than 4, use vectorized int4 to save instructions.
    // If n_experts is smaller than 4, read directly.
    if constexpr (SMALL_NUM_EXPERTS) {
        for (int i = threadIdx.x; i < n_experts + 1; i += blockDim.x) {
            shared_input_offsets[i] = input_offset_by_experts[i];
        }
    } else {
        for (int i = threadIdx.x * 4; i < n_experts; i += blockDim.x * 4) {
            *reinterpret_cast<int4*>(&shared_input_offsets[i]) =
                *reinterpret_cast<const int4*>(&input_offset_by_experts[i]);
        }
        if (threadIdx.x == 0) {
            shared_input_offsets[n_experts] = input_offset_by_experts[n_experts];
        }
    }

    __syncthreads();

    int  tid              = blockIdx.x * blockDim.x + threadIdx.x;
    int  colsPerRow       = numCols / CVT_FP4_ELTS_PER_THREAD;
    bool use_mask         = mask != nullptr;
    int  actualColsPerRow = use_mask ? colsPerRow * 2 : colsPerRow;

    // Each global thread processes one element
    for (int globalIdx = tid; globalIdx < numRows * colsPerRow; globalIdx += gridDim.x * blockDim.x) {
        // Calculate which row and column this global thread should process
        int rowIdx = globalIdx / colsPerRow;
        int colIdx = globalIdx % colsPerRow;

        // Find expert using binary search for better performance with large m_topk
        int rowIdx_in_expert = 0;
        int expert_idx       = 0;

        // Binary search through experts using shared memory
        int left = 0, right = n_experts - 1;
        while (left <= right) {
            int mid = (left + right) / 2;
            // Get offsets: shared_input_offsets[i] corresponds to
            // input_offset_by_experts[i]
            uint32_t mid_offset  = shared_input_offsets[mid];
            uint32_t next_offset = shared_input_offsets[mid + 1];

            if (rowIdx >= mid_offset && rowIdx < next_offset) {
                rowIdx_in_expert = rowIdx - mid_offset;
                expert_idx       = mid;
                break;
            } else if (rowIdx < mid_offset) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }

        if (use_mask && rowIdx_in_expert >= mask[expert_idx]) {
            continue;
        }

        int64_t inOffset = rowIdx * actualColsPerRow + colIdx;

        PackedVec in_vec = reinterpret_cast<PackedVec const*>(in)[inOffset];
        if (use_mask) {
            PackedVec in_vec_mul = reinterpret_cast<PackedVec const*>(in)[inOffset + colsPerRow];
            silu_and_mul(in_vec, in_vec_mul);
        }

        int64_t outOffset = rowIdx * colsPerRow + colIdx;
        auto&   out_pos   = out[outOffset];

        float const SFScaleVal = SFScale == nullptr ? 1.0f : SFScale[expert_idx];

        int       factor          = CVT_FP4_SF_VEC_SIZE * 4;
        int32_t   numCols_padded  = (numCols + factor - 1) / factor * factor;
        int       numCols_SFout   = numCols_padded / CVT_FP4_SF_VEC_SIZE / 4;
        uint32_t* SFout_in_expert = SFout + output_scale_offset_by_experts[expert_idx] * numCols_SFout;

        auto sf_out = cvt_quant_to_fp4_get_sf_out_offset<uint32_t, CVT_FP4_NUM_THREADS_PER_SF>(
            rowIdx_in_expert, colIdx, numCols, SFout_in_expert);

        out_pos = cvt_warp_fp16_to_fp4<Type, UE8M0_SF>(in_vec, SFScaleVal, sf_out);
    }
#endif
}

template<typename T>
void quant_impl(void*        output,
                void*        output_scale,
                void*        input,
                void*        input_global_scale,
                void*        input_offset_by_experts,
                void*        output_scale_offset_by_experts,
                void*        mask,
                bool         use_silu_and_mul,
                int          m_topk,
                int          k,
                int          n_experts,
                cudaStream_t stream) {
    // TODO: this multiProcessorCount should be cached.
    int device;
    cudaGetDevice(&device);
    int multiProcessorCount;
    cudaDeviceGetAttribute(&multiProcessorCount, cudaDevAttrMultiProcessorCount, device);

    // Grid, Block size.
    // Each thread converts 8 values.
    int const workSizePerRow = k / ELTS_PER_THREAD;
    int const totalWorkSize  = m_topk * workSizePerRow;
    dim3      block(std::min(workSizePerRow, 512));
    // Get number of blocks per SM (assume we can fully utilize the SM).
    int const numBlocksPerSM = 2048 / block.x;
    dim3      grid(
        std::min(static_cast<int>((totalWorkSize + block.x - 1) / block.x), multiProcessorCount * numBlocksPerSM));
    while (grid.x <= multiProcessorCount && block.x > 64) {
        grid.x *= 2;
        block.x = (block.x + 1) / 2;
    }

    // TODO(kaixih@nvidia): Should relax this to allow any grid size.
    if (mask != nullptr) {
        grid.x = (grid.x + n_experts - 1) / n_experts * n_experts;
        cvt_fp16_to_fp4_expert<T, false><<<grid, block, 0, stream>>>(m_topk,
                                                                     k,
                                                                     reinterpret_cast<T*>(input),
                                                                     reinterpret_cast<float*>(input_global_scale),
                                                                     reinterpret_cast<uint32_t*>(output),
                                                                     reinterpret_cast<uint32_t*>(output_scale),
                                                                     reinterpret_cast<int32_t*>(mask),
                                                                     use_silu_and_mul,
                                                                     n_experts);
        return;
    }

    int const blockRepeat = (totalWorkSize + block.x * grid.x - 1) / (block.x * grid.x);
    if (blockRepeat > 1) {
        size_t shared_mem_size = (n_experts + 1) * sizeof(uint32_t);
        if (n_experts >= 4) {
            cvt_fp16_to_fp4<T, false, false>
                <<<grid, block, shared_mem_size, stream>>>(m_topk,
                                                           k,
                                                           reinterpret_cast<T*>(input),
                                                           reinterpret_cast<float*>(input_global_scale),
                                                           reinterpret_cast<uint32_t*>(output),
                                                           reinterpret_cast<uint32_t*>(output_scale),
                                                           reinterpret_cast<uint32_t*>(input_offset_by_experts),
                                                           reinterpret_cast<uint32_t*>(output_scale_offset_by_experts),
                                                           reinterpret_cast<int32_t*>(mask),
                                                           n_experts);
        } else {
            cvt_fp16_to_fp4<T, false, true>
                <<<grid, block, shared_mem_size, stream>>>(m_topk,
                                                           k,
                                                           reinterpret_cast<T*>(input),
                                                           reinterpret_cast<float*>(input_global_scale),
                                                           reinterpret_cast<uint32_t*>(output),
                                                           reinterpret_cast<uint32_t*>(output_scale),
                                                           reinterpret_cast<uint32_t*>(input_offset_by_experts),
                                                           reinterpret_cast<uint32_t*>(output_scale_offset_by_experts),
                                                           reinterpret_cast<int32_t*>(mask),
                                                           n_experts);
        }
    } else {
        if (n_experts >= 16) {
            cvt_fp16_to_fp4<T, false, false>
                <<<grid, block, 0, stream>>>(m_topk,
                                             k,
                                             reinterpret_cast<T*>(input),
                                             reinterpret_cast<float*>(input_global_scale),
                                             reinterpret_cast<uint32_t*>(output),
                                             reinterpret_cast<uint32_t*>(output_scale),
                                             reinterpret_cast<uint32_t*>(input_offset_by_experts),
                                             reinterpret_cast<uint32_t*>(output_scale_offset_by_experts),
                                             reinterpret_cast<int32_t*>(mask),
                                             n_experts,
                                             /* bool low_latency */ true);
        } else {
            cvt_fp16_to_fp4<T, false, true>
                <<<grid, block, 0, stream>>>(m_topk,
                                             k,
                                             reinterpret_cast<T*>(input),
                                             reinterpret_cast<float*>(input_global_scale),
                                             reinterpret_cast<uint32_t*>(output),
                                             reinterpret_cast<uint32_t*>(output_scale),
                                             reinterpret_cast<uint32_t*>(input_offset_by_experts),
                                             reinterpret_cast<uint32_t*>(output_scale_offset_by_experts),
                                             reinterpret_cast<int32_t*>(mask),
                                             n_experts,
                                             /* bool low_latency */ true);
        }
    }
}

// Avoid redefinition warnings
#undef CHECK_CONTIGUOUS
#undef CHECK_TH_CUDA
#undef CHECK_INPUT

/*Quantization entry for fp4 experts quantization*/
#define CHECK_TH_CUDA(x, m) TORCH_CHECK(x.is_cuda(), m, "must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x, m) TORCH_CHECK(x.is_contiguous(), m, "must be contiguous")
#define CHECK_INPUT(x, m)                                                                                              \
    CHECK_TH_CUDA(x, m);                                                                                               \
    CHECK_CONTIGUOUS(x, m);

// constexpr auto FP8 = at::ScalarType::Float8_e4m3fn;
constexpr auto HALF  = at::ScalarType::Half;
constexpr auto BF16  = at::ScalarType::BFloat16;
constexpr auto FLOAT = at::ScalarType::Float;
constexpr auto INT   = at::ScalarType::Int;
constexpr auto UINT8 = at::ScalarType::Byte;

void scaled_fp4_experts_quant_sm100a(torch::Tensor&       output,
                                     torch::Tensor&       output_scale,
                                     torch::Tensor const& input,
                                     torch::Tensor const& input_global_scale,
                                     torch::Tensor const& input_offset_by_experts,
                                     torch::Tensor const& output_scale_offset_by_experts) {
    auto sm_version = getSMVersion();
    TORCH_CHECK(sm_version >= 100, "fp4_quant is only supported on sm100+");

    CHECK_INPUT(output, "output must be a CUDA tensor");
    CHECK_INPUT(output_scale, "output_scale must be a CUDA tensor");
    CHECK_INPUT(input, "input must be a CUDA tensor");
    CHECK_INPUT(input_global_scale, "input_global_scale must be a CUDA tensor");
    CHECK_INPUT(input_offset_by_experts, "input_offset_by_experts must be a CUDA tensor");
    CHECK_INPUT(output_scale_offset_by_experts, "output_scale_offset_by_experts must be a CUDA tensor");

    TORCH_CHECK(output.dim() == 2);
    TORCH_CHECK(output_scale.dim() == 2);
    TORCH_CHECK(input.dim() == 2);
    TORCH_CHECK(input_global_scale.dim() == 1);
    TORCH_CHECK(input_offset_by_experts.dim() == 1);
    TORCH_CHECK(output_scale_offset_by_experts.dim() == 1);

    TORCH_CHECK(input.scalar_type() == HALF || input.scalar_type() == BF16);
    TORCH_CHECK(input_global_scale.scalar_type() == FLOAT);
    TORCH_CHECK(input_offset_by_experts.scalar_type() == INT);
    TORCH_CHECK(output_scale_offset_by_experts.scalar_type() == INT);
    // output is uint8 (two nvfp4 values are packed into one uint8)
    // output_scale is int32 (four fp8 values are packed into one int32)
    TORCH_CHECK(output.scalar_type() == UINT8);
    TORCH_CHECK(output_scale.scalar_type() == INT);

    const int BLOCK_SIZE = 16;
    auto      m_topk     = input.size(0);
    auto      k          = input.size(1);
    TORCH_CHECK(k % BLOCK_SIZE == 0, "k must be a multiple of 16");
    auto n_experts = input_global_scale.size(0);
    TORCH_CHECK(input_offset_by_experts.size(0) == n_experts + 1);
    TORCH_CHECK(output_scale_offset_by_experts.size(0) == n_experts + 1);
    TORCH_CHECK(output.size(0) == m_topk);
    TORCH_CHECK(output.size(1) == k / 2);
    int scales_k = k / BLOCK_SIZE;
    // 4 means the swizzle requirement by nvidia nvfp4.
    int padded_k = (scales_k + (4 - 1)) / 4 * 4;
    // 4 means 4 fp8 values are packed into one int32
    TORCH_CHECK(output_scale.size(1) * 4 == padded_k);

    auto                in_dtype = input.dtype();
    at::cuda::CUDAGuard device_guard{(char)input.get_device()};
    const cudaStream_t  stream = at::cuda::getCurrentCUDAStream(input.get_device());
    if (in_dtype == at::ScalarType::Half) {
        quant_impl<half>(output.data_ptr(),
                         output_scale.data_ptr(),
                         input.data_ptr(),
                         input_global_scale.data_ptr(),
                         input_offset_by_experts.data_ptr(),
                         output_scale_offset_by_experts.data_ptr(),
                         nullptr,  // mask
                         false,    // use_silu_and_mul
                         m_topk,
                         k,
                         n_experts,
                         stream);
    } else if (in_dtype == at::ScalarType::BFloat16) {
        quant_impl<__nv_bfloat16>(output.data_ptr(),
                                  output_scale.data_ptr(),
                                  input.data_ptr(),
                                  input_global_scale.data_ptr(),
                                  input_offset_by_experts.data_ptr(),
                                  output_scale_offset_by_experts.data_ptr(),
                                  nullptr,  // mask
                                  false,    // use_silu_and_mul
                                  m_topk,
                                  k,
                                  n_experts,
                                  stream);
    } else {
        TORCH_CHECK(false, "Expected input data type to be half or bfloat16");
    }
}

void silu_and_mul_scaled_fp4_experts_quant_sm100a(torch::Tensor&       output,
                                                  torch::Tensor&       output_scale,
                                                  torch::Tensor const& input,
                                                  torch::Tensor const& input_global_scale,
                                                  torch::Tensor const& mask,
                                                  bool                 use_silu_and_mul) {
    auto sm_version = getSMVersion();
    TORCH_CHECK(sm_version >= 100, "fp4_quant is only supported on sm100+");

    CHECK_INPUT(output, "output must be a CUDA tensor");
    CHECK_INPUT(output_scale, "output_scale must be a CUDA tensor");
    CHECK_INPUT(input, "input must be a CUDA tensor");
    CHECK_INPUT(input_global_scale, "input_global_scale must be a CUDA tensor");
    CHECK_INPUT(mask, "mask must be a CUDA tensor");

    TORCH_CHECK(output.dim() == 2);
    TORCH_CHECK(output_scale.dim() == 2);
    TORCH_CHECK(input.dim() == 2);
    TORCH_CHECK(input_global_scale.dim() == 1);

    TORCH_CHECK(input.scalar_type() == HALF || input.scalar_type() == BF16);
    TORCH_CHECK(input_global_scale.scalar_type() == FLOAT);
    TORCH_CHECK(mask.scalar_type() == INT);
    // output is uint8 (two nvfp4 values are packed into one uint8)
    // output_scale is int32 (four fp8 values are packed into one int32)
    TORCH_CHECK(output.scalar_type() == UINT8);
    TORCH_CHECK(output_scale.scalar_type() == INT);

    const int BLOCK_SIZE = 16;
    auto      m_topk     = input.size(0);
    auto      k_by_2     = input.size(1);
    auto      k          = k_by_2;
    if (use_silu_and_mul) {
        TORCH_CHECK(k_by_2 % 2 == 0, "k must be a multiple of 2");
        k = k_by_2 / 2;
    }
    auto n_experts = input_global_scale.size(0);
    TORCH_CHECK(mask.size(0) == n_experts);
    TORCH_CHECK(output.size(0) == m_topk);
    TORCH_CHECK(output.size(1) == k / 2);
    int scales_k = k / BLOCK_SIZE;
    // 4 means the swizzle requirement by nvidia nvfp4.
    int padded_k = (scales_k + (4 - 1)) / 4 * 4;
    // 4 means 4 fp8 values are packed into one int32
    TORCH_CHECK(output_scale.size(1) * 4 == padded_k);

    auto                in_dtype = input.dtype();
    at::cuda::CUDAGuard device_guard{(char)input.get_device()};
    const cudaStream_t  stream = at::cuda::getCurrentCUDAStream(input.get_device());
    if (in_dtype == at::ScalarType::Half) {
        quant_impl<half>(output.data_ptr(),
                         output_scale.data_ptr(),
                         input.data_ptr(),
                         input_global_scale.data_ptr(),
                         nullptr,  // input_offset_by_experts
                         nullptr,  // output_scale_offset_by_experts
                         mask.data_ptr(),
                         use_silu_and_mul,
                         m_topk,
                         k,
                         n_experts,
                         stream);
    } else if (in_dtype == at::ScalarType::BFloat16) {
        quant_impl<__nv_bfloat16>(output.data_ptr(),
                                  output_scale.data_ptr(),
                                  input.data_ptr(),
                                  input_global_scale.data_ptr(),
                                  nullptr,  // input_offset_by_experts
                                  nullptr,  // output_scale_offset_by_experts
                                  mask.data_ptr(),
                                  use_silu_and_mul,
                                  m_topk,
                                  k,
                                  n_experts,
                                  stream);
    } else {
        TORCH_CHECK(false, "Expected input data type to be half or bfloat16");
    }
}

}  // namespace rtp_llm
