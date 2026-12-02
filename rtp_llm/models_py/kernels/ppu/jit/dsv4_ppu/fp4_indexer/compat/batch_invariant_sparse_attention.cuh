#pragma once

#include "batch_invariant_attention.cuh"

namespace {
namespace invariant_sparse_attention {

__device__ __forceinline__ float sparse_key_at(Pool pool, int64_t slot, int column) {
  if (!pool.page_size || column >= kNope) return key_at(pool, slot, column);
  const int64_t offset = slot % pool.page_size;
  const uint8_t* page = pool.bytes + (slot / pool.page_size) * pool.page_stride;
  const uint8_t byte = page[offset * kPayloadBytes + column];
  const uint8_t* scales = page + pool.page_size * kPayloadBytes + offset * kScaleBytes;
  const uint8_t exponent = scales[column / kGroup];
  const float decoded = decode_fp8(byte);
  // In this range every finite E4M3 product fits in normal BF16, apart from signed zero.
  if (exponent >= 10 && exponent <= 245 && (byte & 0x7f) != 0x7f) {
    const uint32_t delta = (static_cast<uint32_t>(exponent) - 127u) << 23;
    return __uint_as_float(__float_as_uint(decoded) + ((byte & 0x7f) ? delta : 0));
  }
  return __bfloat162float(__float2bfloat16_rn(ldexpf(decoded, static_cast<int>(exponent) - 127)));
}

struct Tile {
  // The score and value products consume the same decoded key.
  float keys[kCandidates][kDim];
  int slots[kCandidates];
  float scores[kCandidates];
  float weights[kCandidates];
  float rescale;
};

__device__ __forceinline__ void scan(AttentionParams args, Candidates source, Tile& tile,
                                     const float (&query)[kDim / kWarp], int row,
                                     float& maximum, float& total,
                                     float (&output)[kDim / kThreads]) {
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  const int length = min(source.lengths[row], source.width);
  for (int start = 0; start < length; start += kCandidates) {
    const int index = start + warp;
    const int slot = index < length ? source.slots[row * static_cast<int64_t>(source.width) + index] : -1;
    float score = 0.0f;
    if (slot >= 0) {
#pragma unroll
      for (int i = 0; i < kDim / kWarp; ++i) {
        const int d = lane + i * kWarp;
        const float key = sparse_key_at(source.pool, slot, d);
        tile.keys[warp][d] = key;
        score += query[i] * key;
      }
      for (int delta = kWarp / 2; delta; delta /= 2) {
        score += __shfl_xor_sync(0xffffffffu, score, delta);
      }
    }
    if (lane == 0) {
      tile.slots[warp] = slot;
      tile.scores[warp] = slot >= 0 ? score * args.scale : -INFINITY;
    }
    __syncthreads();
    if (threadIdx.x <= kCandidates) {
      float next = maximum;
      for (int i = 0; i < kCandidates; ++i) next = fmaxf(next, tile.scores[i]);
      const int i = threadIdx.x;
      const float previous = i == kCandidates ? maximum : tile.scores[i];
      const float weight = expf(previous - next);
      if (i == kCandidates) tile.rescale = weight;
      else tile.weights[i] = weight;
      maximum = next;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      total *= tile.rescale;
      for (int i = 0; i < kCandidates; ++i) total += tile.weights[i];
    }
#pragma unroll
    for (int i = 0; i < kDim / kThreads; ++i) {
      const int d = threadIdx.x + i * kThreads;
      output[i] *= tile.rescale;
      for (int candidate = 0; candidate < kCandidates; ++candidate) {
        if (tile.slots[candidate] >= 0) {
          output[i] += tile.weights[candidate] * tile.keys[candidate][d];
        }
      }
    }
    __syncthreads();
  }
}

__global__ void attention(AttentionParams args) {
  __shared__ Tile tile;
  const int row = blockIdx.x / args.heads;
  const int head = blockIdx.x % args.heads;
  const auto offset = static_cast<int64_t>(blockIdx.x) * kDim;
  float query[kDim / kWarp];
#pragma unroll
  for (int i = 0; i < kDim / kWarp; ++i) {
    query[i] = __bfloat162float(args.queries[offset + threadIdx.x % kWarp + i * kWarp]);
  }
  float accumulator[kDim / kThreads] = {};
  float maximum = args.sink[head], total = 1.0f;
  scan(args, args.primary, tile, query, row, maximum, total, accumulator);
  if (args.extra.lengths) scan(args, args.extra, tile, query, row, maximum, total, accumulator);
  if (threadIdx.x == 0) tile.rescale = 1.0f / total;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kDim / kThreads; ++i) {
    const int d = threadIdx.x + i * kThreads;
    args.output[offset + d] = __float2bfloat16_rn(accumulator[i] * tile.rescale);
  }
}

void forward(Tensor q, Tensor sink, Tensor cache, Tensor indices, Tensor lengths, Tensor output,
             OptionalTensor extra_cache, OptionalTensor extra_indices, OptionalTensor extra_lengths,
             int64_t heads, double scale, int64_t page_size, int64_t page_stride,
             int64_t extra_page_size, int64_t extra_page_stride) {
  const Candidates main{{data<uint8_t>(cache), page_stride, static_cast<int>(page_size)},
                        data<int32_t>(indices), data<int32_t>(lengths), static_cast<int>(indices.size(1))};
  const Candidates extra{{optional_data<uint8_t>(extra_cache), extra_page_stride, static_cast<int>(extra_page_size)},
                         optional_data<int32_t>(extra_indices), optional_data<int32_t>(extra_lengths),
                         extra_indices.has_value() ? static_cast<int>(extra_indices.value().size(1)) : 0};
  const AttentionParams params{data<BFloat16>(q), data<float>(sink), main, extra,
                               data<BFloat16>(output), static_cast<int>(heads), static_cast<float>(scale)};
  host::LaunchKernel(lengths.size(0) * heads, kThreads, q.device())(attention, params);
}

}  // namespace invariant_sparse_attention
}  // namespace
