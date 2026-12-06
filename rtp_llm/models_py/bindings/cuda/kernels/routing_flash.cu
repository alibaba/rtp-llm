// Vendored from meituan-longcat/flashinfer (feature/longcat_main)
// include/flashinfer/routing_flash.cuh: single-warp fused softmax+bias+topk
// router, with the +zero_scale output added for RTP-LLM's identity
// zero-expert semantics (weight 0 + id -1 + bf16-rounded k-ordered
// accumulation). See routing_flash.h for the contract.
#include "rtp_llm/models_py/bindings/cuda/kernels/routing_flash.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <math.h>
#include <cstdint>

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
    __nv_bfloat16* __restrict__ zero_scale, int topk, int64_t total_num_tokens, int num_experts,
    int num_experts_real, float scale) {
  static_assert(VEC_SIZE % 4 == 0);
  static_assert(VEC_SIZE <= 32);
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
    // Track picked lanes in a per-lane bitmask so extreme negative / -inf
    // biases cannot cause already-selected experts to be re-picked.
    float zero_acc = 0.f;
    uint32_t picked_mask = 0u;
    for (int k = 0; k < topk; k++) {
      float max_score = -INFINITY;
      int expert_id = num_experts;
#pragma unroll
      for (int i = 0; i < VEC_SIZE; i++) {
        if ((picked_mask & (1u << i)) == 0u) {
          const float cand = scores_vec[i];
          if (expert_id == num_experts || cand > max_score) {
            max_score = cand;
            expert_id = row_access_offset + i;
          }
        }
      }
#pragma unroll
      for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_max = __shfl_xor_sync(0xffffffffu, max_score, stride);
        const int other_expert = __shfl_xor_sync(0xffffffffu, expert_id, stride);
        if (other_expert < num_experts &&
            (expert_id == num_experts || other_max > max_score ||
             (other_max == max_score && other_expert < expert_id))) {
          max_score = other_max;
          expert_id = other_expert;
        }
      }
      const int owner_lane = expert_id / VEC_SIZE;
      float z_k = 0.f;
      if (lane == owner_lane) {
        const int local_idx = expert_id - owner_lane * VEC_SIZE;
        picked_mask |= (1u << local_idx);
        const float raw_diff = max_score - bias_vec[local_idx];
        // Recompute unbiased softmax score from logits when extreme bias
        // would cancel precision or produce inf - inf = NaN.
        const float unbiased_score =
            (isfinite(raw_diff) && fabsf(bias_vec[local_idx]) <= 1.0f)
                ? raw_diff
                : expf(logits_ptr[expert_id] - thread_max_score) * reciprocal_row_sum;
        const float w = unbiased_score * scale;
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
  const int64_t total_num_tokens = input.size(0);
  const int topk = static_cast<int>(topk_weights.size(1));
  constexpr int kVecSize = 896 / 32;  // 28
  if (total_num_tokens <= 0) {
    return;
  }
  if (total_num_tokens <= 256) {
    constexpr int kWarps = 1;
    softmax_topk_correction_bias_zero_experts_zscale_kernel<kVecSize, kWarps, T>
        <<<static_cast<unsigned int>(total_num_tokens), kWarps * 32, 0, stream>>>(
            static_cast<const float*>(input.data_ptr()),
            static_cast<const float*>(bias.data_ptr()),
            static_cast<T*>(topk_indices.data_ptr()),
            static_cast<float*>(topk_weights.data_ptr()),
            static_cast<__nv_bfloat16*>(zero_scale.data_ptr()),
            topk, total_num_tokens, num_experts,
            static_cast<int>(num_experts_real), static_cast<float>(scaling_factor));
  } else {
    constexpr int kWarps = 8;
    const int64_t grid = std::min<int64_t>((total_num_tokens + kWarps - 1) / kWarps, 2048);
    softmax_topk_correction_bias_zero_experts_zscale_kernel<kVecSize, kWarps, T>
        <<<static_cast<unsigned int>(grid), kWarps * 32, 0, stream>>>(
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
  constexpr int64_t kNumExperts = 896;
  if (!input.is_cuda() || !correction_bias.is_cuda() || !topk_indices.is_cuda() ||
      !topk_weights.is_cuda() || !zero_scale.is_cuda()) {
    return false;
  }
  const auto dev = input.device();
  if (correction_bias.device() != dev || topk_indices.device() != dev ||
      topk_weights.device() != dev || zero_scale.device() != dev) {
    return false;
  }
  if (input.dtype() != torch::kFloat32 || correction_bias.dtype() != torch::kFloat32 ||
      topk_weights.dtype() != torch::kFloat32 || zero_scale.dtype() != torch::kBFloat16 ||
      (topk_indices.dtype() != torch::kInt32 && topk_indices.dtype() != torch::kInt64)) {
    return false;
  }
  if (input.dim() != 2 || input.size(1) != kNumExperts ||
      correction_bias.dim() != 1 || correction_bias.size(0) != kNumExperts ||
      topk_indices.dim() != 2 || topk_indices.size(0) != input.size(0) ||
      topk_weights.dim() != 2 || topk_weights.size(0) != input.size(0) ||
      topk_weights.size(1) != topk_indices.size(1) ||
      zero_scale.dim() != 2 || zero_scale.size(0) != input.size(0) ||
      zero_scale.size(1) != 1) {
    return false;
  }
  const int64_t topk = topk_weights.size(1);
  if (topk <= 0 || topk > kNumExperts || num_experts_real < 0 ||
      num_experts_real > kNumExperts) {
    return false;
  }
  if (!input.is_contiguous() || !correction_bias.is_contiguous() ||
      !topk_indices.is_contiguous() || !topk_weights.is_contiguous() ||
      !zero_scale.is_contiguous()) {
    return false;
  }
  if (input.size(0) == 0) {
    return true;
  }
  // Kernel loads rows and bias using vectorized float4 (16-byte aligned).
  if ((reinterpret_cast<std::uintptr_t>(input.data_ptr()) & 0xFu) != 0u ||
      (reinterpret_cast<std::uintptr_t>(correction_bias.data_ptr()) & 0xFu) != 0u) {
    return false;
  }
  const c10::cuda::CUDAGuard guard(dev);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (topk_indices.dtype() == torch::kInt32) {
    launch_zscale<int32_t>(input, correction_bias, topk_indices, topk_weights, zero_scale,
                           num_experts_real, routed_scaling_factor, stream);
  } else {
    launch_zscale<int64_t>(input, correction_bias, topk_indices, topk_weights, zero_scale,
                           num_experts_real, routed_scaling_factor, stream);
  }
  return true;
}

}  // namespace torch_ext
