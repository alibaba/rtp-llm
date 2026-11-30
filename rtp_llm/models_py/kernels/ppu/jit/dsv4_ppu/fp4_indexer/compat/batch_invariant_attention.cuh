#pragma once

#include <cuda_bf16.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace {

using BFloat16 = __nv_bfloat16;
using Tensor = tvm::ffi::TensorView;
using OptionalTensor = tvm::ffi::Optional<Tensor>;

constexpr int kDim = 512;
constexpr int kNope = 448;
constexpr int kGroup = 64;
constexpr int kPayloadBytes = 576;
constexpr int kScaleBytes = 8;
constexpr int kThreads = 128;
constexpr int kWarp = 32;
constexpr int kCandidates = kThreads / kWarp;

template <class T>
T* data(Tensor view) {
  return static_cast<T*>(view.data_ptr());
}

template <class T>
const T* optional_data(const OptionalTensor& view) {
  return view.has_value() ? data<T>(view.value()) : nullptr;
}

__device__ __forceinline__ uint8_t encode_fp8(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t magnitude = bits & 0x7fffffff;
  const uint32_t sign = (bits >> 24) & 0x80;
  if (magnitude > 0x7f800000) return sign | 0x7f;
  if (magnitude < 0x3c800000) {
    return sign | __float2int_rn(fabsf(value) * 512.0f);
  }
  const uint32_t rebased = magnitude - 0x3c000000;
  const uint32_t rounded = (rebased + 0x7ffff + ((rebased >> 20) & 1)) >> 20;
  return sign | min(rounded, 0x7eu);
}

__device__ __forceinline__ float decode_fp8(uint8_t byte) {
  const uint32_t magnitude = byte & 0x7f;
  const uint32_t sign = static_cast<uint32_t>(byte & 0x80) << 24;
  if (magnitude == 0x7f) return __uint_as_float(sign | 0x7fc00000);
  if (magnitude >= 8) return __uint_as_float(sign | (0x3c000000 + (magnitude << 20)));
  return __uint_as_float(sign | __float_as_uint(static_cast<float>(magnitude) / 512.0f));
}

struct Pool {
  const uint8_t* bytes;
  int64_t page_stride;
  int page_size;
};

__device__ __forceinline__ float key_at(Pool pool, int64_t slot, int column) {
  if (!pool.page_size) {
    return __bfloat162float(reinterpret_cast<const BFloat16*>(pool.bytes)[slot * kDim + column]);
  }
  const int64_t offset = slot % pool.page_size;
  const uint8_t* page = pool.bytes + (slot / pool.page_size) * pool.page_stride;
  const uint8_t* token = page + offset * kPayloadBytes;
  if (column >= kNope) {
    return __bfloat162float(reinterpret_cast<const BFloat16*>(token + kNope)[column - kNope]);
  }
  const uint8_t* scale = page + pool.page_size * kPayloadBytes + offset * kScaleBytes;
  const float decoded = ldexpf(decode_fp8(token[column]), static_cast<int>(scale[column / kGroup]) - 127);
  return __bfloat162float(__float2bfloat16_rn(decoded));
}

template <bool kStore>
__global__ void quantize_swa(const BFloat16* keys, BFloat16* round_trip, uint8_t* cache,
                             const int64_t* slots, int64_t page_stride,
                             int64_t page_count, int page_size) {
  const int group = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const auto row = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = kStore ? slots[row] : 0;
  if (kStore && (slot < 0 || slot / page_size >= page_count)) return;
  uint8_t* token = nullptr;
  uint8_t* scales = nullptr;
  if (kStore) {
    const int64_t offset = slot % page_size;
    uint8_t* page = cache + (slot / page_size) * page_stride;
    token = page + offset * kPayloadBytes;
    scales = page + page_size * kPayloadBytes + offset * kScaleBytes;
  }
  const int base = group * kGroup + lane;
  const auto x = keys[row * kDim + base];
  const auto y = keys[row * kDim + base + kWarp];
  if (group == kNope / kGroup) {
    if constexpr (kStore) {
      auto* dest = reinterpret_cast<BFloat16*>(token + kNope);
      dest[lane] = x;
      dest[lane + kWarp] = y;
      if (lane == 0) scales[group] = 0;
    } else {
      round_trip[row * kDim + base] = x;
      round_trip[row * kDim + base + kWarp] = y;
    }
    return;
  }
  const float a = __bfloat162float(x), b = __bfloat162float(y);
  float peak = fmaxf(fabsf(a), fabsf(b));
  for (int delta = kWarp / 2; delta; delta /= 2) {
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, delta));
  }
  const int exponent = static_cast<int>(ceilf(log2f(fmaxf(peak, 1e-4f) / 448.0f)));
  const uint8_t encoded = max(0, min(255, exponent + 127));
  const uint8_t qa = encode_fp8(ldexpf(a, -exponent));
  const uint8_t qb = encode_fp8(ldexpf(b, -exponent));
  if (kStore) {
    token[base] = qa;
    token[base + kWarp] = qb;
    if (lane == 0) scales[group] = encoded;
  } else {
    round_trip[row * kDim + base] = __float2bfloat16_rn(ldexpf(decode_fp8(qa), encoded - 127));
    round_trip[row * kDim + base + kWarp] = __float2bfloat16_rn(ldexpf(decode_fp8(qb), encoded - 127));
  }
}

__global__ void gather_swa(BFloat16* output, Pool pool, const int64_t* slots,
                           const int32_t* lengths, int width, int offset,
                           int64_t stride0, int64_t stride1) {
  const int column = blockIdx.x % width;
  const int request = blockIdx.x / width;
  if (lengths && column >= lengths[request]) return;
  const int64_t slot = slots[blockIdx.x];
  auto* dest = output + request * stride0 + (offset + column) * stride1;
  for (int d = threadIdx.x; d < kDim; d += kThreads) {
    dest[d] = __float2bfloat16_rn(slot >= 0 ? key_at(pool, slot, d) : 0.0f);
  }
}

struct Candidates {
  Pool pool;
  const int32_t* slots;
  const int32_t* lengths;
  int width;
};

struct AttentionParams {
  const BFloat16* queries;
  const float* sink;
  Candidates primary;
  Candidates extra;
  BFloat16* output;
  int heads;
  float scale;
};

struct Tile {
  int slots[kCandidates];
  float scores[kCandidates];
  float weights[kCandidates];
  float rescale;
};

__device__ __forceinline__ void scan(AttentionParams args, Candidates source, Tile& tile,
                                     const BFloat16* query, int row,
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
      for (int d = lane; d < kDim; d += kWarp) {
        score += __bfloat162float(query[d]) * key_at(source.pool, slot, d);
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
    if (threadIdx.x == 0) {
      float next = maximum;
      for (int i = 0; i < kCandidates; ++i) next = fmaxf(next, tile.scores[i]);
      tile.rescale = expf(maximum - next);
      total *= tile.rescale;
      maximum = next;
      for (int i = 0; i < kCandidates; ++i) {
        tile.weights[i] = expf(tile.scores[i] - next);
        total += tile.weights[i];
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kDim / kThreads; ++i) {
      const int d = threadIdx.x + i * kThreads;
      output[i] *= tile.rescale;
      for (int candidate = 0; candidate < kCandidates; ++candidate) {
        if (tile.slots[candidate] >= 0) {
          output[i] += tile.weights[candidate] * key_at(source.pool, tile.slots[candidate], d);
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
  const BFloat16* query = args.queries + offset;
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

struct InvariantAttentionKernels {
  static void round_trip(Tensor keys, Tensor output) {
    host::LaunchKernel(keys.size(0), 256, keys.device())(
        quantize_swa<false>, data<BFloat16>(keys), data<BFloat16>(output),
        static_cast<uint8_t*>(nullptr), static_cast<int64_t*>(nullptr), 0, 0, 0);
  }

  static void store(Tensor keys, Tensor pool, Tensor slots, int64_t page_stride) {
    host::LaunchKernel(slots.size(0), 256, keys.device())(
        quantize_swa<true>, data<BFloat16>(keys), static_cast<BFloat16*>(nullptr),
        data<uint8_t>(pool), data<int64_t>(slots), page_stride, pool.size(0), static_cast<int>(pool.size(1)));
  }

  static void gather(Tensor out, Tensor cache, Tensor slots, OptionalTensor lengths,
                     int64_t offset, int64_t page_stride, int64_t stride0, int64_t stride1) {
    const auto width = static_cast<int>(slots.size(1));
    const Pool pool{data<uint8_t>(cache), page_stride, static_cast<int>(cache.size(1))};
    host::LaunchKernel(slots.size(0) * width, kThreads, out.device())(
        gather_swa, data<BFloat16>(out), pool, data<int64_t>(slots), optional_data<int32_t>(lengths),
        width, static_cast<int>(offset), stride0, stride1);
  }

  static void forward(Tensor q, Tensor sink, Tensor cache, Tensor indices, Tensor lengths, Tensor output,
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
};

}  // namespace
