// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../csrc/deepseek_v4/block_amax.cuh"

#include <array>
#include <cstddef>
#include <limits>

namespace sglang {
namespace rtp_l20_candidate_pool {

using Config = BlockAmaxConfig<bf16_t, float>;
using ScoreVector = device::AlignedVector<uint32_t, Config::kBlockBytes / sizeof(uint32_t)>;
static_assert(Config::kBlockTokens == 8 && Config::kBlockBytes == 16);

// Preserve Torch TopK's NaN > +inf ordering with finite FP32 keys for V1.
inline constexpr uint32_t kNegInfKey = 0xff7fffffu;
inline constexpr uint32_t kPosInfKey = 0x7f7f8000u;
inline constexpr uint32_t kNanKey = 0x7f7fffffu;
inline constexpr uint32_t kBf16Inf = 0x7f80u;

struct Params {
  bf16_t* __restrict__ scores;
  const int32_t* __restrict__ visible;
  float* __restrict__ keys;
  int32_t* __restrict__ metadata;
  int64_t stride;
  uint32_t rows;
  int32_t width;
};

SGL_DEVICE uint32_t ordered_bf16(uint32_t bits) {
  return bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
}

SGL_DEVICE uint32_t finite_key(const ScoreVector& vec) {
  const auto* pairs = reinterpret_cast<const bf16x2_t*>(vec.data());
  auto maximum = pairs[0];
#pragma unroll
  for (uint32_t pair = 1; pair < Config::kBlockTokens / 2; ++pair) {
    maximum = __hmax2(maximum, pairs[pair]);
  }
  uint32_t bits = __bfloat16_as_ushort(__hmax(maximum.x, maximum.y));
  if ((bits & 0x7fffu) < 0x80u) {
    // Keep signed subnormals exact even on packed-max implementations
    // that flush them to signed zero.
    uint32_t best = 0;
#pragma unroll
    for (uint32_t pair = 0; pair < Config::kBlockTokens / 2; ++pair) {
      const uint32_t low = ordered_bf16(vec[pair] & 0xffffu);
      const uint32_t high = ordered_bf16(vec[pair] >> 16);
      best = max(best, max(low, high));
    }
    bits = best ^ ((best & 0x8000u) ? 0x8000u : 0xffffu);
  }
  if ((bits & 0x7fffu) == 0) {
    return 0;  // Both signs of zero have the same rank.
  }
  return bits == 0xff80u ? kNegInfKey : bits == kBf16Inf ? kPosInfKey : bits << 16;
}

SGL_DEVICE bool contains_nan(const ScoreVector& vec) {
  uint32_t lane_flags = 0;
#pragma unroll
  for (uint32_t pair = 0; pair < Config::kBlockTokens / 2; ++pair) {
    // No carry crosses a halfword. Its high bit marks abs(bits) > 0x7f80.
    lane_flags |= (vec[pair] & 0x7fff7fffu) + 0x007f007fu;
  }
  return (lane_flags & 0x80008000u) != 0;
}

SGL_DEVICE void sanitize_visible_nans(bf16_t* scores, const ScoreVector& vec, uint32_t live) {
  const auto inf = device::cast<bf16_t>(__uint_as_float(0x7f800000u));
#pragma unroll
  for (uint32_t pair = 0; pair < Config::kBlockTokens / 2; ++pair) {
    const uint32_t bits = vec[pair];
    const uint32_t lane = pair * 2;
    if (lane < live && (bits & 0x7fffu) > kBf16Inf) {
      scores[lane] = inf;
    }
    if (lane + 1 < live && ((bits >> 16) & 0x7fffu) > kBf16Inf) {
      scores[lane + 1] = inf;
    }
  }
}

__global__ __launch_bounds__(Config::kBlockSize, Config::kOccupancy)
    void rtp_l20_candidate_pool_kernel(const __grid_constant__ Params params) {
  const auto row = blockIdx.x;
  const auto first_key = blockIdx.y * Config::kKeysPerCTA;
  const auto tx = threadIdx.x;
  const auto length = params.visible[row];
  const auto end = static_cast<uint32_t>(length < 0 ? 0 : min(length, params.width));
  const auto num_keys = (end + Config::kBlockTokens - 1) / Config::kBlockTokens;
  const auto padded_keys = (num_keys + 3u) & ~3u;
  if (first_key == 0 && tx == 0) {
    // Logical keys for filtering, tokens for DeepSelect, padded keys for V1.
    params.metadata[row] = num_keys;
    params.metadata[params.rows + row] = end;
    params.metadata[2 * params.rows + row] = padded_keys;
  }
  // V1 reads only through padded_keys, including up to three -inf keys.
  if (first_key >= padded_keys) {
    return;
  }
  auto* scores = params.scores + row * params.stride;
  auto* keys = params.keys + static_cast<int64_t>(row) * (params.width / Config::kBlockTokens);
  ScoreVector vectors[Config::kNumItems];
#pragma unroll
  for (uint32_t item = 0; item < Config::kNumItems; ++item) {
    const auto key = first_key + tx + item * Config::kBlockSize;
    if (key < num_keys) {
      // Row width is a multiple of 32. The newest, even partial, block has
      // all eight lanes allocated and never crosses the physical row width.
      vectors[item].load(scores, key);
    }
  }
#pragma unroll
  for (uint32_t item = 0; item < Config::kNumItems; ++item) {
    const auto key = first_key + tx + item * Config::kBlockSize;
    if (key >= padded_keys) {
      continue;
    }
    uint32_t key_bits = kNegInfKey;
    if (key < num_keys) {
      const auto& vec = vectors[item];
      const auto has_nan = contains_nan(vec);
      const auto newest = key + 1 == num_keys;
      if (has_nan) {
        const uint32_t begin = key * Config::kBlockTokens;
        sanitize_visible_nans(scores + begin, vec, min(end - begin, Config::kBlockTokens));
      }
      key_bits = newest ? kPosInfKey : has_nan ? kNanKey : finite_key(vec);
    }
    keys[key] = __uint_as_float(key_bits);
  }
}

struct Range {
  uintptr_t begin;
  uintptr_t end;
};

inline Range byte_range(const void* ptr, uint64_t elements, uint64_t element_size) {
  const auto begin = reinterpret_cast<uintptr_t>(ptr);
  host::RuntimeCheck(
      elements <= (std::numeric_limits<uintptr_t>::max() - begin) / element_size,
      "L20 pooling byte range overflow");
  return {begin, begin + static_cast<uintptr_t>(elements * element_size)};
}

}  // namespace rtp_l20_candidate_pool

struct RtpL20CandidatePool {
  static void forward(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView visible,
      const tvm::ffi::TensorView keys,
      const tvm::ffi::TensorView metadata) {
    using namespace host;
    using namespace rtp_l20_candidate_pool;
    auto rows = SymbolicSize{"rows"};
    auto width = SymbolicSize{"width"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({rows, width})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(Config::kBlockBytes)
        .verify(scores);
    RuntimeCheck(rows.unwrap() > 0 && rows.unwrap() <= 4096, "Unsupported L20 pooling row count");
    const auto length = width.unwrap();
    RuntimeCheck(length > 0 && length <= 131072 && length % 32 == 0, "Unsupported L20 pooling width");
    const auto blocks = length / Config::kBlockTokens;
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(visible);
    TensorMatcher({rows, blocks}).with_dtype<float>().with_device(device).verify(keys);
    TensorMatcher({3, rows}).with_dtype<int32_t>().with_device(device).verify(metadata);

    const auto stride = scores.stride(0);
    const auto count = rows.unwrap();
    RuntimeCheck(stride >= length && stride % Config::kBlockTokens == 0
                     && stride <= (std::numeric_limits<int64_t>::max() - length) / count,
                 "Unsupported L20 pooling score stride");
    const std::array ranges{
        byte_range(scores.data_ptr(), (count - 1) * stride + length, sizeof(bf16_t)),
        byte_range(visible.data_ptr(), count, sizeof(int32_t)),
        byte_range(keys.data_ptr(), count * blocks, sizeof(float)),
        byte_range(metadata.data_ptr(), 3 * count, sizeof(int32_t)),
    };
    for (std::size_t first = 0; first < ranges.size(); ++first) {
      for (std::size_t next = first + 1; next < ranges.size(); ++next) {
        RuntimeCheck(ranges[first].end <= ranges[next].begin || ranges[next].end <= ranges[first].begin,
                     "L20 pooling tensors must not overlap");
      }
    }
    const Params params{
        .scores = static_cast<bf16_t*>(scores.data_ptr()),
        .visible = static_cast<const int32_t*>(visible.data_ptr()),
        .keys = static_cast<float*>(keys.data_ptr()),
        .metadata = static_cast<int32_t*>(metadata.data_ptr()),
        .stride = stride,
        .rows = static_cast<uint32_t>(count),
        .width = static_cast<int32_t>(length),
    };
    const auto grid = dim3(params.rows, static_cast<uint32_t>(div_ceil(blocks, int64_t{Config::kKeysPerCTA})));
    LaunchKernel(grid, Config::kBlockSize, device.unwrap()).launch(rtp_l20_candidate_pool_kernel, params);
  }
};

}  // namespace sglang
