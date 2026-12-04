// Vendored from meituan-longcat/flashinfer (feature/longcat_main)
// include/flashinfer/routing_flash.cuh: single-warp fused softmax+bias+topk
// router, with the +zero_scale output added for RTP-LLM's identity
// zero-expert semantics (weight 0 + id -1 + bf16-rounded k-ordered
// accumulation). See routing_flash.h for the contract.
#include "rtp_llm/models_py/bindings/cuda/kernels/routing_flash.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <math.h>

// Minimal stand-in for flashinfer's vec_t<float, VEC_SIZE> (the real header
// pulls fp8/fp4 helpers that clash with torch's -D__CUDA_NO_*_CONVERSIONS__
// default flags; only the float specialization is needed here).
template <typename T, int VEC_SIZE>
struct vec_t {
  static_assert(VEC_SIZE % 4 == 0, "Invalid vector size");
  float4 data[VEC_SIZE / 4];
  __device__ float& operator[](size_t i) { return reinterpret_cast<float*>(data)[i]; }
  __device__ const float& operator[](size_t i) const {
    return reinterpret_cast<const float*>(data)[i];
  }
  __device__ float* ptr() { return reinterpret_cast<float*>(&data); }
  __device__ void load(const T* ptr) {
#pragma unroll
    for (int i = 0; i < VEC_SIZE / 4; ++i) {
      data[i] = reinterpret_cast<const float4*>(ptr)[i];
    }
  }
  __device__ void store(T* ptr) const {
#pragma unroll
    for (int i = 0; i < VEC_SIZE / 4; ++i) {
      reinterpret_cast<float4*>(ptr)[i] = data[i];
    }
  }
};


namespace flashinfer {
namespace routing_flash {


// ------------------- verbatim from routing_flash.cuh -------------------


// --------------- port candidate: single-warp kernel + zero_scale out ---------------

template <int VEC_SIZE, int WARPS_PER_BLOCK, typename T>
__global__ void softmax_topk_correction_bias_zero_experts_zscale_kernel(
    const float* __restrict__ input, const float* __restrict__ correction_bias,
    T* __restrict__ topk_indices, float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ zero_scale, int topk, int total_num_tokens, int num_experts,
    int num_experts_real, float scale) {
  static_assert(VEC_SIZE % 4 == 0);
  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int64_t warp_global_id = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_in_block;
  const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * WARPS_PER_BLOCK;

  if (warp_global_id >= total_num_tokens) {
    return;
  }

  const int row_access_offset = lane * VEC_SIZE;
  vec_t<float, VEC_SIZE> bias_vec;
  bias_vec.load(correction_bias + row_access_offset);

  for (int64_t t_idx = warp_global_id; t_idx < total_num_tokens; t_idx += warp_stride) {
    vec_t<float, VEC_SIZE> scores_vec;
    const float* logits_ptr = input + t_idx * num_experts;
    scores_vec.load(logits_ptr + row_access_offset);

    float thread_max_score = scores_vec[0];
#pragma unroll
    for (int i = 1; i < VEC_SIZE; i++) {
      thread_max_score = fmaxf(thread_max_score, scores_vec[i]);
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      thread_max_score =
          fmaxf(thread_max_score, __shfl_xor_sync(0xffffffffu, thread_max_score, stride));
    }

    float row_sum = 0.f;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      scores_vec[i] = expf(scores_vec[i] - thread_max_score);
      row_sum += scores_vec[i];
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      row_sum += __shfl_xor_sync(0xffffffffu, row_sum, stride);
    }
    const float reciprocal_row_sum = 1.f / row_sum;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      scores_vec[i] = scores_vec[i] * reciprocal_row_sum + bias_vec[i];
    }

    // Accumulate zero-expert residual scale in k-order in registers (zero SMEM).
    float zero_acc = 0.f;
    for (int k = 0; k < topk; k++) {
      float max_score = scores_vec[0];
      int expert_id = row_access_offset;
#pragma unroll
      for (int i = 1; i < VEC_SIZE; i++) {
        if (scores_vec[i] > max_score) {
          max_score = scores_vec[i];
          expert_id = row_access_offset + i;
        }
      }
#pragma unroll
      for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_max = __shfl_xor_sync(0xffffffffu, max_score, stride);
        const int other_expert = __shfl_xor_sync(0xffffffffu, expert_id, stride);
        if (other_max > max_score || (other_max == max_score && other_expert < expert_id)) {
          max_score = other_max;
          expert_id = other_expert;
        }
      }
      const int owner_lane = expert_id / VEC_SIZE;
      float z_k = 0.f;
      if (lane == owner_lane) {
        const int local_idx = expert_id - owner_lane * VEC_SIZE;
        if (k + 1 < topk) {
          scores_vec[local_idx] = -100000.0f;
        }
        const float w = (max_score - bias_vec[local_idx]) * scale;
        const bool is_zero = expert_id >= num_experts_real;
        // Mirror RTP-LLM semantics: bf16-round each addend, accumulate fp32 in k order.
        z_k = is_zero ? __bfloat162float(__float2bfloat16(w)) : 0.f;
        topk_weights[t_idx * topk + k] = is_zero ? 0.f : w;
        topk_indices[t_idx * topk + k] = is_zero ? static_cast<T>(-1) : static_cast<T>(expert_id);
      }
      const float z_k_bcast = __shfl_sync(0xffffffffu, z_k, owner_lane);
      if (lane == 0) {
        zero_acc += z_k_bcast;
      }
    }
    if (lane == 0) {
      zero_scale[t_idx] = __float2bfloat16(zero_acc);
    }
  }
}

}  // namespace routing_flash
}  // namespace flashinfer

namespace torch_ext {

namespace {

using flashinfer::routing_flash::softmax_topk_correction_bias_zero_experts_zscale_kernel;

template <typename T>
void launch_zscale(const at::Tensor& input, const at::Tensor& bias,
                   at::Tensor& topk_indices, at::Tensor& topk_weights,
                   at::Tensor& zero_scale, int64_t num_experts_real,
                   double scaling_factor, cudaStream_t stream) {
  const int num_experts = static_cast<int>(input.size(1));
  const int total_num_tokens = static_cast<int>(input.size(0));
  const int topk = static_cast<int>(topk_weights.size(1));
  constexpr int kVecSize = 896 / 32;  // 28
  if (total_num_tokens <= 0) {
    return;
  }
  if (total_num_tokens <= 256) {
    constexpr int kWarps = 1;
    softmax_topk_correction_bias_zero_experts_zscale_kernel<kVecSize, kWarps, T>
        <<<total_num_tokens, kWarps * 32, 0, stream>>>(
            static_cast<const float*>(input.data_ptr()),
            static_cast<const float*>(bias.data_ptr()),
            static_cast<T*>(topk_indices.data_ptr()),
            static_cast<float*>(topk_weights.data_ptr()),
            static_cast<__nv_bfloat16*>(zero_scale.data_ptr()),
            topk, total_num_tokens, num_experts,
            static_cast<int>(num_experts_real), static_cast<float>(scaling_factor));
  } else {
    constexpr int kWarps = 8;
    const int grid = std::min((total_num_tokens + kWarps - 1) / kWarps, 2048);
    softmax_topk_correction_bias_zero_experts_zscale_kernel<kVecSize, kWarps, T>
        <<<grid, kWarps * 32, 0, stream>>>(
            static_cast<const float*>(input.data_ptr()),
            static_cast<const float*>(bias.data_ptr()),
            static_cast<T*>(topk_indices.data_ptr()),
            static_cast<float*>(topk_weights.data_ptr()),
            static_cast<__nv_bfloat16*>(zero_scale.data_ptr()),
            topk, total_num_tokens, num_experts,
            static_cast<int>(num_experts_real), static_cast<float>(scaling_factor));
  }
}

}  // namespace

bool longcat_routing_flash(const torch::Tensor& input, const torch::Tensor& correction_bias,
                           torch::Tensor& topk_indices, torch::Tensor& topk_weights,
                           torch::Tensor& zero_scale, int64_t num_experts_real,
                           double routed_scaling_factor) {
  if (!input.is_cuda() || input.dtype() != torch::kFloat32 || input.dim() != 2 ||
      input.size(1) != 896 || !input.is_contiguous() ||
      !correction_bias.is_contiguous() || !topk_indices.is_contiguous() ||
      !topk_weights.is_contiguous() || !zero_scale.is_contiguous() ||
      zero_scale.dtype() != torch::kBFloat16 || zero_scale.dim() != 2 ||
      zero_scale.size(0) != input.size(0) || zero_scale.size(1) != 1) {
    return false;
  }
  const c10::cuda::CUDAGuard guard(input.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (topk_indices.dtype() == torch::kInt32) {
    launch_zscale<int32_t>(input, correction_bias, topk_indices, topk_weights, zero_scale,
                           num_experts_real, routed_scaling_factor, stream);
  } else if (topk_indices.dtype() == torch::kInt64) {
    launch_zscale<int64_t>(input, correction_bias, topk_indices, topk_weights, zero_scale,
                           num_experts_real, routed_scaling_factor, stream);
  } else {
    return false;
  }
  return true;
}

}  // namespace torch_ext
