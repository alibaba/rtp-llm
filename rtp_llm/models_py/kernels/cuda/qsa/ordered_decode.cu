// SPDX-License-Identifier: Apache-2.0
// Coarse/refined radix selection adapted from SGLang's fast_topk.cuh.
// The CTA also sorts the selected IDs and checks the exact cutoff before
// committing. The CUB body preserves Torch ordering on exceptional rows.
#include <cuda_fp16.h>

namespace qwen4_qsa_ordered {
constexpr uint32_t kThreadsPerBlock = 512;
// The ordinary radix path stages at most 4K threshold-bin candidates per pass.
// A k=512 coarse-bin overflow uses exact selection instead of truncating data.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB

__device__ __forceinline__ auto convert_to_uint8(float x) -> uint8_t {
    const __half   h    = __float2half_rn(x);
    const uint16_t bits = __half_as_ushort(h);
    const uint16_t key  = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
    return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ auto convert_to_uint32(float x) -> uint32_t {
    const uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template<int kTopK>
__device__ __forceinline__ void
radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
    int            topk            = kTopK;
    constexpr auto BLOCK_SIZE      = kThreadsPerBlock;
    constexpr auto RADIX           = 256;
    constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));

    alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
    alignas(128) __shared__ int s_counter;
    alignas(128) __shared__ int s_threshold_bin_id;
    alignas(128) __shared__ int s_num_input[2];

    auto& s_histogram = s_histogram_buf[0];
    // allocate for two rounds
    extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

    const int tx = threadIdx.x;

    // stage 1: 8bit coarse histogram
    if (tx < RADIX + 1)
        s_histogram[tx] = 0;
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
        const auto bin = convert_to_uint8(input[idx + row_start]);
        ::atomicAdd(&s_histogram[bin], 1);
    }
    __syncthreads();

    const auto run_cumsum = [&] {
#pragma unroll 8
        for (int i = 0; i < 8; ++i) {
            static_assert(1 << 8 == RADIX);
            if (tx < RADIX) {
                const auto j     = 1 << i;
                const auto k     = i & 1;
                auto       value = s_histogram_buf[k][tx];
                if (tx < RADIX - j) {
                    value += s_histogram_buf[k][tx + j];
                }
                s_histogram_buf[k ^ 1][tx] = value;
            }
            __syncthreads();
        }
    };

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
        s_threshold_bin_id = tx;
        s_num_input[0]     = 0;
        s_counter          = 0;
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    // The caller bounds the score width to the full staging capacity.
    if (topk == 0) {
        for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
            const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
            if (bin > threshold_bin) {
                const auto pos = ::atomicAdd(&s_counter, 1);
                index[pos]     = idx;
            }
        }
        __syncthreads();
        return;
    } else {
        __syncthreads();
        if (tx < RADIX + 1) {
            s_histogram[tx] = 0;
        }
        __syncthreads();

        for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
            const auto raw_input = input[idx + row_start];
            const auto bin       = static_cast<int>(convert_to_uint8(raw_input));
            if (bin > threshold_bin) {
                const auto pos = ::atomicAdd(&s_counter, 1);
                index[pos]     = idx;
            } else if (bin == threshold_bin) {
                const auto pos = ::atomicAdd(&s_num_input[0], 1);
                // fuse the histogram computation here
                if (pos < int(SMEM_INPUT_SIZE)) {
                    s_input_idx[0][pos] = idx;
                    const auto bin      = convert_to_uint32(raw_input);
                    const auto sub_bin  = (bin >> 24) & 0xFF;
                    ::atomicAdd(&s_histogram[sub_bin], 1);
                }
            }
        }
        __syncthreads();
    }

    // stage 2: refine with 8bit radix passes
#pragma unroll 4
    for (int round = 0; round < 4; ++round) {
        __shared__ int s_last_remain;
        const auto     r_idx = round % 2;

        // clip here to prevent overflow
        const auto _raw_num_input = s_num_input[r_idx];
        const auto num_input      = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

        run_cumsum();
        if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
            s_threshold_bin_id     = tx;
            s_num_input[r_idx ^ 1] = 0;
            s_last_remain          = topk - s_histogram[tx + 1];
        }
        __syncthreads();

        const auto threshold_bin = s_threshold_bin_id;
        topk -= s_histogram[threshold_bin + 1];

        if (topk == 0) {
            for (int i = tx; i < num_input; i += BLOCK_SIZE) {
                const auto idx    = s_input_idx[r_idx][i];
                const auto offset = 24 - round * 8;
                const auto bin    = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
                if (bin > threshold_bin) {
                    const auto pos = ::atomicAdd(&s_counter, 1);
                    index[pos]     = idx;
                }
            }
            __syncthreads();
            break;
        } else {
            __syncthreads();
            if (tx < RADIX + 1) {
                s_histogram[tx] = 0;
            }
            __syncthreads();
            for (int i = tx; i < num_input; i += BLOCK_SIZE) {
                const auto idx       = s_input_idx[r_idx][i];
                const auto raw_input = input[idx + row_start];
                const auto offset    = 24 - round * 8;
                const auto bin       = (convert_to_uint32(raw_input) >> offset) & 0xFF;
                if (bin > threshold_bin) {
                    const auto pos = ::atomicAdd(&s_counter, 1);
                    index[pos]     = idx;
                } else if (bin == threshold_bin) {
                    if (round == 3) {
                        const auto pos = ::atomicAdd(&s_last_remain, -1);
                        if (pos > 0) {
                            index[kTopK - pos] = idx;
                        }
                    } else {
                        const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
                        if (pos < int(SMEM_INPUT_SIZE)) {
                            // fuse the histogram computation here
                            s_input_idx[r_idx ^ 1][pos] = idx;
                            const auto bin              = convert_to_uint32(raw_input);
                            const auto sub_bin          = (bin >> (offset - 8)) & 0xFF;
                            ::atomicAdd(&s_histogram[sub_bin], 1);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

using Key = unsigned long long;
__device__ __forceinline__ Key key(unsigned bits, unsigned col) {
    return (Key(bits & 0x80000000U ? ~bits : bits ^ 0x80000000U) << 32) | (~col);
}
__device__ __forceinline__ bool special(unsigned bits) {
    return bits == 0x80000000u || (bits & 0x7fffffffU) > 0x7f800000U;
}
template<int T>
__device__ __forceinline__ Key bitonic(Key k, Key* scratch) {
    int t = threadIdx.x;
#pragma unroll
    for (int level = 2; level <= T; level *= 2) {
#pragma unroll
        for (int d = level / 2; d; d /= 2) {
            Key v;
            if (d < 32)
                v = __shfl_xor_sync(0xffffffff, k, d);
            else {
                scratch[t] = k;
                __syncthreads();
                v = scratch[t ^ d];
                __syncthreads();
            }
            bool high = ((t & level) == 0) == ((t & d) == 0);
            k         = high ? max(k, v) : min(k, v);
        }
    }
    return k;
}
__device__ __forceinline__ void emit(int* out, int pos, int id, bool valid) {
    int a = id * 4;
    for (int j = 0; j < 4; ++j)
        out[4 * pos + j] = valid ? a + j : -1;
}
__device__ __forceinline__ void tail(int* out, int len) {
    if (threadIdx.x < 3)
        out[2048 + threadIdx.x] = int(threadIdx.x) < (len & 3) ? (len / 4) * 4 + threadIdx.x : -1;
}
// Retain SGLang's coarse/refined radix selection. Keep the chosen IDs in CTA-local memory.
__global__ __launch_bounds__(512) void fused_sgl_order(const float* s, const int* l, int* out, int cols) {
    int            t = threadIdx.x, row = blockIdx.x, len = l[row], n = min(cols, len / 4);
    const float*   src = s + row * cols;
    int*           dst = out + row * 2051;
    __shared__ int sel[512];
    __shared__ Key scratch[512];
    __shared__ Key cutoff;
    bool           sp = n <= 512;
    for (int i = t; i < n; i += 512) {
        auto u = __float_as_uint(src[i]);
        sp |= special(u) || ((u & 0x7fffffffU) == 0x7f800000U);
    }
    if (!__syncthreads_or(sp)) {
        radix_select_topk<512>(src, sel, 0, n);
        __syncthreads();
        unsigned id = sel[t];
        Key      k  = bitonic<512>(key(__float_as_uint(src[id]), id), scratch);
        if (t == 511)
            cutoff = k;
        __syncthreads();
        int count = 0;
        for (int i = t; i < n; i += 512)
            count += key(__float_as_uint(src[i]), i) > cutoff;
        __shared__ int total;
        if (t == 0)
            total = 0;
        __syncthreads();
        for (int d = 16; d; d /= 2)
            count += __shfl_down_sync(0xffffffff, count, d);
        if (!(t & 31))
            atomicAdd(&total, count);
        __syncthreads();
        if (total == 511) {
            emit(dst, t, int(~unsigned(k)), true);
            tail(dst, len);
            return;
        }
    }
    rtp_llm::qsaCubStableTopKBody<4096, 512>(s, l, out, cols, true);
}

}  // namespace qwen4_qsa_ordered

void qsa_ordered_init() {
    C10_CUDA_CHECK(cudaFuncSetAttribute(qwen4_qsa_ordered::fused_sgl_order,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        qwen4_qsa_ordered::kSmemBytes));
}

void qsa_ordered_topk(torch::Tensor scores, torch::Tensor lengths, torch::Tensor output) {
    TORCH_CHECK(scores.is_cuda() && lengths.is_cuda() && output.is_cuda());
    TORCH_CHECK(scores.scalar_type() == at::kFloat && lengths.scalar_type() == at::kInt
                && output.scalar_type() == at::kInt);
    TORCH_CHECK(scores.is_contiguous() && lengths.is_contiguous() && output.is_contiguous());
    TORCH_CHECK(scores.device() == lengths.device() && scores.device() == output.device());
    TORCH_CHECK(scores.dim() == 2 && lengths.dim() == 1 && output.dim() == 2);
    const int rows = scores.size(0), columns = scores.size(1);
    TORCH_CHECK(rows == 2 || rows == 4 || rows == 8 || rows == 16);
    TORCH_CHECK(columns >= 512 && columns <= 4096 && lengths.numel() == rows && output.size(0) == rows
                && output.size(1) == 2051);
    c10::cuda::CUDAGuard guard(scores.device());
    auto                 stream = at::cuda::getCurrentCUDAStream().stream();
    qwen4_qsa_ordered::fused_sgl_order<<<rows, 512, qwen4_qsa_ordered::kSmemBytes, stream>>>(
        scores.data_ptr<float>(), lengths.data_ptr<int32_t>(), output.data_ptr<int32_t>(), columns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
