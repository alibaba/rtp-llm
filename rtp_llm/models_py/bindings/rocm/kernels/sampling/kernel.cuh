// based on flashinfer 0.4.1 https://github.com/flashinfer-ai/flashinfer/tree/a88349f9f43df74d31d1d52ad5aa20c28824a790
/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "hip/hip_runtime.h"

#include <hiprand/hiprand.h>
#include <hiprand/hiprand_kernel.h>

#include <hipcub/block/block_adjacent_difference.hpp>
#include <hipcub/block/block_reduce.hpp>
#include <hipcub/block/block_scan.hpp>
#include <limits>
#include <numeric>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <tuple>

#include "rtp_llm/models_py/bindings/rocm/kernels/rocm_utils/vec_dtypes_hip.h"
#include "utils.h"

using MaxReduceOp = hipcub::Max;
using MinReduceOp = hipcub::Min;

namespace rtp_llm {

namespace sampling {

using namespace hipcub;

#define DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, ...)                                                      \
    if (deterministic) {                                                                                               \
        constexpr bool DETERMINISTIC = true;                                                                           \
        __VA_ARGS__                                                                                                    \
    } else {                                                                                                           \
        constexpr bool DETERMINISTIC = false;                                                                          \
        __VA_ARGS__                                                                                                    \
    }

#define DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, ...)                                         \
    if (1) {                                                                                                           \
        constexpr uint32_t BLOCK_THREADS = 1024;                                                                       \
        __VA_ARGS__                                                                                                    \
    } else {                                                                                                           \
        constexpr uint32_t BLOCK_THREADS = 512;                                                                        \
        __VA_ARGS__                                                                                                    \
    }

#define VEC_BYTES 64
#define WARP_SIZE 64

constexpr BlockScanAlgorithm   SCAN_ALGO   = BLOCK_SCAN_WARP_SCANS;
constexpr BlockReduceAlgorithm REDUCE_ALGO = BLOCK_REDUCE_WARP_REDUCTIONS;

template<typename T>
struct ValueCount {
    T   value;
    int count;

    __device__ ValueCount operator+(const ValueCount& other) const {
        return {value + other.value, count + other.count};
    }
    __device__ ValueCount& operator+=(const ValueCount& other) {
        value += other.value;
        count += other.count;
        return *this;
    }
};

struct BoolDiffOp {
    __device__ __forceinline__ bool operator()(const bool& lhs, const bool& rhs) const {
        return lhs != rhs;
    }
};

template<uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM, BlockReduceAlgorithm REDUCE_ALGORITHM>
struct SamplingTempStorage {
    union {
        float deterministic_scan[BLOCK_THREADS / WARP_SIZE];
        typename BlockScan<float, BLOCK_THREADS, SCAN_ALGORITHM>::TempStorage                 scan;
        typename BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage             reduce;
        typename BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage               reduce_int;
        typename BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage reduce_value_count;
        typename BlockAdjacentDifference<bool, BLOCK_THREADS>::TempStorage                    adj_diff;
    } block_prim;
    struct {
        int32_t sampled_id;
        int32_t last_valid_id;
        float   max_val;
        union {
            float             value;
            ValueCount<float> pair;
        } block_aggregate;
    };
};

/*!
 * \brief Deterministic inclusive scan implementation, use Belloch scan algorithm.
 * \note This implementation is slower than the cub::BlockScan, but it is deterministic.
 */
template<uint32_t             VEC_SIZE,
         uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM>
__device__ __forceinline__ void
DeterministicInclusiveSum(const float*                                                          in_data,
                          float*                                                                out_data,
                          SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>* temp_storage) {
    float* smem_prefix_sum = temp_storage->block_prim.deterministic_scan;
    float  thread_data[VEC_SIZE];
    float  thread_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
        thread_sum += in_data[i];
        thread_data[i] = thread_sum;
    }

    float thread_exclusive_prefix_sum = thread_sum;

#pragma unroll
    for (uint32_t offset = 1; offset < WARP_SIZE; offset *= 2) {
        float tmp = __shfl_up(thread_exclusive_prefix_sum, offset);
        if ((threadIdx.x + 1) % (offset * 2) == 0) {
            thread_exclusive_prefix_sum += tmp;
        }
    }

    float warp_sum = __shfl(thread_exclusive_prefix_sum, threadIdx.x | 0xffffffff);
    if (threadIdx.x % WARP_SIZE == WARP_SIZE - 1) {
        thread_exclusive_prefix_sum = 0;
    }

#pragma unroll
    for (uint32_t offset = WARP_SIZE / 2; offset >= 1; offset /= 2) {
        float tmp = __shfl_xor(thread_exclusive_prefix_sum, offset);
        if ((threadIdx.x + 1) % (offset * 2) == 0) {
            thread_exclusive_prefix_sum = tmp + thread_exclusive_prefix_sum;
        }
        if ((threadIdx.x + 1) % (offset * 2) == offset) {
            thread_exclusive_prefix_sum = tmp;
        }
    }

    smem_prefix_sum[threadIdx.x / WARP_SIZE] = warp_sum;
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        float warp_exclusive_prefix_sum = (threadIdx.x < BLOCK_THREADS / WARP_SIZE) ? smem_prefix_sum[threadIdx.x] : 0;

#pragma unroll
        for (uint32_t offset = 1; offset < WARP_SIZE; offset *= 2) {
            float tmp = __shfl_up(warp_exclusive_prefix_sum, offset);
            if ((threadIdx.x + 1) % (offset * 2) == 0) {
                warp_exclusive_prefix_sum += tmp;
            }
        }

        if (threadIdx.x % WARP_SIZE == WARP_SIZE - 1) {
            warp_exclusive_prefix_sum = 0;
        }

#pragma unroll
        for (uint32_t offset = WARP_SIZE / 2; offset >= 1; offset /= 2) {
            float tmp = __shfl_xor(warp_exclusive_prefix_sum, offset);
            if ((threadIdx.x + 1) % (offset * 2) == 0) {
                warp_exclusive_prefix_sum = tmp + warp_exclusive_prefix_sum;
            }
            if ((threadIdx.x + 1) % (offset * 2) == offset) {
                warp_exclusive_prefix_sum = tmp;
            }
        }
        if (threadIdx.x < BLOCK_THREADS / WARP_SIZE) {
            smem_prefix_sum[threadIdx.x] = warp_exclusive_prefix_sum;
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
        out_data[i] = smem_prefix_sum[threadIdx.x / WARP_SIZE] + thread_exclusive_prefix_sum + thread_data[i];
    }
}

template<uint32_t VEC_SIZE, uint32_t BLOCK_THREADS, BlockReduceAlgorithm REDUCE_ALGORITHM, typename TempStorage>
__device__ __forceinline__ float GetMaxValue(float* in_data, uint32_t row_idx, uint32_t d, TempStorage& temp_storage) {
    const uint32_t         tx = threadIdx.x;
    vec_t<float, VEC_SIZE> in_data_vec;

    float max_val = 0;
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
        in_data_vec.fill(0);
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
            in_data_vec.cast_load(in_data + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
        }
        float in_data_[VEC_SIZE];
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            in_data_[j] = in_data_vec[j];
        }
        max_val = max(max_val,
                      BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                          .template Reduce<VEC_SIZE>(in_data_, MaxReduceOp{}));
        __syncthreads();
    }
    if (tx == 0) {
        temp_storage.max_val = max_val;
    }
    __syncthreads();
    return temp_storage.max_val;
}

template<uint32_t             VEC_SIZE,
         uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         bool                 DETERMINISTIC,
         typename Predicate>
__device__ __forceinline__ void
DeviceSamplingFromProb(uint32_t                                                              i,
                       uint32_t                                                              d,
                       Predicate                                                             pred,
                       float                                                                 u,
                       vec_t<float, VEC_SIZE>                                                prob_vec,
                       float&                                                                aggregate,
                       SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>* temp_storage) {
    const uint32_t tx = threadIdx.x;
    float          prob_greater_than_threshold[VEC_SIZE];
    float          inclusive_cdf[VEC_SIZE];
    bool           greater_than_u[VEC_SIZE], valid[VEC_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        prob_greater_than_threshold[j] = pred(prob_vec[j]) ? prob_vec[j] : 0;
        valid[j]                       = pred(prob_vec[j]) && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d;
    }
    float aggregate_local = BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage->block_prim.reduce)
                                .template Sum<VEC_SIZE>(prob_greater_than_threshold);
    if (tx == 0) {
        temp_storage->block_aggregate.value = aggregate_local;
    }
    __syncthreads();
    aggregate_local = temp_storage->block_aggregate.value;

    if (aggregate + aggregate_local > u) {
        if constexpr (DETERMINISTIC) {
            DeterministicInclusiveSum<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>(
                prob_greater_than_threshold, inclusive_cdf, temp_storage);
            // Finish all warp-prefix reads before adjacent difference reuses block_prim.
            __syncthreads();
        } else {
            BlockScan<float, BLOCK_THREADS, SCAN_ALGORITHM>(temp_storage->block_prim.scan)
                .template InclusiveSum<VEC_SIZE>(prob_greater_than_threshold, inclusive_cdf);

            __syncthreads();
        }

#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            greater_than_u[j] = (inclusive_cdf[j] + aggregate > u) && valid[j];
        }

        bool greater_than_u_diff[VEC_SIZE];
#if defined(FLASHINFER_CUB_SUBTRACTLEFT_DEFINED)
        // ROCm 7.x hipCUB/rocPRIM uses SubtractLeft instead of FlagHeads
        BlockAdjacentDifference<bool, BLOCK_THREADS>(temp_storage->block_prim.adj_diff)
            .template SubtractLeft<VEC_SIZE>(greater_than_u, greater_than_u_diff, BoolDiffOp());
#else
        BlockAdjacentDifference<bool, BLOCK_THREADS>(temp_storage->block_prim.adj_diff)
            .template FlagHeads<VEC_SIZE>(greater_than_u_diff, greater_than_u, BoolDiffOp(), 0);
#endif
        __syncthreads();

#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            if (greater_than_u_diff[j] && greater_than_u[j]) {
                atomicMin(&(temp_storage->sampled_id), (i * BLOCK_THREADS + tx) * VEC_SIZE + j);
            }
        }
        __syncthreads();
    }

    // update the last valid index
    int valid_index[VEC_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        if (valid[j]) {
            valid_index[j] = (i * BLOCK_THREADS + tx) * VEC_SIZE + j;
        } else {
            valid_index[j] = -1;
        }
    }
    int max_valid_index = BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage->block_prim.reduce_int)
                              .Reduce(valid_index, MaxReduceOp{});
    if (tx == 0 && max_valid_index != -1) {
        temp_storage->last_valid_id = max_valid_index;
    }
    __syncthreads();
    aggregate += aggregate_local;
}

// The first round validates every probability while reusing the sampling
// loads. After finding a candidate, only validation continues through the tail.
// Later rounds can stop at the first CDF tile containing the sample.
template<bool                 VALIDATE,
         uint32_t             VEC_SIZE,
         uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         bool                 DETERMINISTIC>
__device__ __forceinline__ bool
SampleProbabilityRound(const float*                                                          probs,
                       uint32_t                                                              row_idx,
                       uint32_t                                                              d,
                       double                                                                low,
                       float                                                                 u,
                       SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>& temp_storage) {
    ValueCount<float> local{0, 0};
    float             aggregate = 0;
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
        vec_t<float, VEC_SIZE> probs_vec;
        probs_vec.fill(0);
        if ((i * BLOCK_THREADS + threadIdx.x) * VEC_SIZE < d) {
            probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + threadIdx.x) * VEC_SIZE);
        }
        if constexpr (VALIDATE) {
#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                const float value = probs_vec[j];
                local.count += !isfinite(value) || value < 0;
                local.value += value;
            }
        }
        if (!VALIDATE || aggregate <= u) {
            DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                i, d, [&](float x) { return x > low; }, u, probs_vec, aggregate, &temp_storage);
        }
        if constexpr (!VALIDATE) {
            if (aggregate > u) {
                break;
            }
        }
    }
    if constexpr (VALIDATE) {
        auto row_aggregate =
            BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce_value_count)
                .Sum(local);
        if (threadIdx.x == 0) {
            temp_storage.block_aggregate.pair = row_aggregate;
        }
        __syncthreads();
        row_aggregate    = temp_storage.block_aggregate.pair;
        const bool valid = row_aggregate.count == 0 && isfinite(row_aggregate.value) && row_aggregate.value > 0;
        // All threads must finish reading before subsequent rounds reuse storage.
        __syncthreads();
        return valid;
    }
    return true;
}

template<uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         uint32_t             VEC_SIZE,
         bool                 DETERMINISTIC,
         typename DType,
         typename IdType>
__global__ void TopKSamplingFromProbKernel(DType*    probs,
                                           IdType*   output,
                                           IdType*   indices,
                                           IdType*   top_k_arr,
                                           uint32_t  top_k_val,
                                           uint32_t  d,
                                           uint64_t* philox_seed,
                                           uint64_t* philox_offset,
                                           bool*     success) {
    const uint32_t              batch_size = gridDim.x;
    const uint32_t              bx = blockIdx.x, tx = threadIdx.x;
    hiprandStatePhilox4_32_10_t state;
    // Each row already owns an independent generator state. Mixing the current
    // batch row into the Philox subsequence makes a request's stream change when
    // continuous batching reorders it or changes its co-batch size.
    hiprand_init(philox_seed[bx], 0, philox_offset[bx], &state);
    const uint32_t k       = top_k_arr == nullptr ? top_k_val : top_k_arr[bx];
    const uint32_t row_idx = indices == nullptr ? bx : indices[bx];

    extern __shared__ __align__(alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t       smem_sampling[];
    auto&             temp_storage =
        reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

    // Keep a failure sentinel until a validated row produces a legal sample.
    if (tx == 0) {
        output[bx] = -1;
        if (success != nullptr) {
            success[bx] = false;
        }
    }
    vec_t<float, VEC_SIZE> probs_vec;
    bool                   first_round = true;
    float                  q           = 1;
    double                 low = 0, high = 1.f;
    int                    sampled_id = -1;
    int                    round      = 0;
    do {
        round += 1;
        if (tx == 0) {
            temp_storage.sampled_id    = d;
            temp_storage.last_valid_id = -1;
        }
        __syncthreads();
        const float u = hiprand_uniform(&state) * q;
        if (first_round) {
            if (!SampleProbabilityRound<true, VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                    probs, row_idx, d, low, u, temp_storage)) {
                return;
            }
            first_round = false;
        } else {
            SampleProbabilityRound<false, VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                probs, row_idx, d, low, u, temp_storage);
        }
        __syncthreads();
        sampled_id = temp_storage.sampled_id;
        if (sampled_id == d) {
            // NOTE(Zihao): this would happen when u is very close to 1
            // and the sum of probabilities is smaller than u
            // In this case, we use the last valid index as the sampled id
            sampled_id = temp_storage.last_valid_id;
        }
        // No finite, positive candidate survived this round. All threads observe
        // the same shared indices, so return before using the failure sentinel.
        if (sampled_id < 0 || sampled_id >= d) {
            if (tx == 0) {
                output[bx] = -1;
            }
            return;
        }
        double pivot_0 = probs[row_idx * d + sampled_id];
        double pivot_1 = (pivot_0 + high) / 2;

        ValueCount<float> thread_gt_pivot_0{0, 0}, thread_gt_pivot_1{0, 0};
#pragma unroll 2
        for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
            probs_vec.fill(0);
            const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
            if (base_idx < d) {
                probs_vec.cast_load(probs + row_idx * d + base_idx);
            }

#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                if (base_idx + j < d) {
                    if (probs_vec[j] > pivot_0) {
                        thread_gt_pivot_0.value += probs_vec[j];
                        thread_gt_pivot_0.count += 1;
                    }
                    if (probs_vec[j] > pivot_1) {
                        thread_gt_pivot_1.value += probs_vec[j];
                        thread_gt_pivot_1.count += 1;
                    }
                }
            }
        }
        ValueCount<float> aggregate_gt_pivot_0 =
            BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>(
                temp_storage.block_prim.reduce_value_count)
                .Sum(thread_gt_pivot_0);
        if (tx == 0) {
            temp_storage.block_aggregate.pair = aggregate_gt_pivot_0;
        }
        __syncthreads();
        aggregate_gt_pivot_0 = temp_storage.block_aggregate.pair;

        ValueCount<float> aggregate_gt_pivot_1 =
            BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>(
                temp_storage.block_prim.reduce_value_count)
                .Sum(thread_gt_pivot_1);
        if (tx == 0) {
            temp_storage.block_aggregate.pair = aggregate_gt_pivot_1;
        }
        __syncthreads();
        aggregate_gt_pivot_1 = temp_storage.block_aggregate.pair;
        if (aggregate_gt_pivot_0.count < k) {
            // case 1: pivot_0 accepted
            break;
        }
        if (aggregate_gt_pivot_1.count < k) {
            // case 2: pivot_0 rejected, pivot_1 accepted
            low  = pivot_0;
            high = pivot_1;
            q    = aggregate_gt_pivot_0.value;
        } else {
            // case 3: pivot_0 rejected, pivot_1 rejected
            low = pivot_1;
            q   = aggregate_gt_pivot_1.value;
        }
    } while (low < high);
    __syncthreads();
    if (tx == 0) {
        output[bx] = sampled_id;
        if (success != nullptr) {
            success[bx] = true;
        }
    }
}

template<uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         uint32_t             VEC_SIZE,
         bool                 DETERMINISTIC,
         typename DType,
         typename IdType>
__global__ void TopPSamplingFromProbKernel(DType*    probs,
                                           IdType*   output,
                                           IdType*   indices,
                                           float*    top_p_arr,
                                           float     top_p_val,
                                           uint32_t  d,
                                           uint64_t* philox_seed,
                                           uint64_t* philox_offset,
                                           bool*     success) {
    const uint32_t              batch_size = gridDim.x;
    const uint32_t              bx = blockIdx.x, tx = threadIdx.x;
    hiprandStatePhilox4_32_10_t state;
    hiprand_init(philox_seed[bx], 0, philox_offset[bx], &state);
    const uint32_t row_idx = indices == nullptr ? bx : indices[bx];
    float          top_p   = (top_p_arr == nullptr) ? top_p_val : top_p_arr[row_idx];

    extern __shared__ __align__(alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t       smem_sampling[];
    auto&             temp_storage =
        reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

    // Keep a failure sentinel until a validated row produces a legal sample.
    if (tx == 0) {
        output[bx] = -1;
        if (success != nullptr) {
            success[bx] = false;
        }
    }
    vec_t<float, VEC_SIZE> probs_vec;
    bool                   first_round = true;
    float                  q           = 1;
    double                 low = 0, high = 1.f;
    int                    sampled_id = -1;
    do {
        if (tx == 0) {
            temp_storage.sampled_id    = d;
            temp_storage.last_valid_id = -1;
        }
        __syncthreads();
        const float u = hiprand_uniform(&state) * q;
        if (first_round) {
            if (!SampleProbabilityRound<true, VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                    probs, row_idx, d, low, u, temp_storage)) {
                return;
            }
            first_round = false;
        } else {
            SampleProbabilityRound<false, VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                probs, row_idx, d, low, u, temp_storage);
        }
        __syncthreads();
        sampled_id = temp_storage.sampled_id;
        if (sampled_id == d) {
            // NOTE(Zihao): this would happen when u is very close to 1
            // and the sum of probabilities is smaller than u
            // In this case, we use the last valid index as the sampled id
            sampled_id = temp_storage.last_valid_id;
        }
        // No finite, positive candidate survived this round. All threads observe
        // the same shared indices, so return before using the failure sentinel.
        if (sampled_id < 0 || sampled_id >= d) {
            if (tx == 0) {
                output[bx] = -1;
            }
            return;
        }
        double pivot_0 = probs[row_idx * d + sampled_id];
        double pivot_1 = (pivot_0 + high) / 2;

        float thread_gt_pivot_0 = 0, thread_gt_pivot_1 = 0;
#pragma unroll 2
        for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
            probs_vec.fill(0);
            const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
            if (base_idx < d) {
                probs_vec.cast_load(probs + row_idx * d + base_idx);
            }

#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                if (base_idx + j < d) {
                    thread_gt_pivot_0 += (probs_vec[j] > pivot_0) ? probs_vec[j] : 0;
                    thread_gt_pivot_1 += (probs_vec[j] > pivot_1) ? probs_vec[j] : 0;
                }
            }
        }
        float aggregate_gt_pivot_0 =
            BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce).Sum(thread_gt_pivot_0);
        if (tx == 0) {
            temp_storage.block_aggregate.value = aggregate_gt_pivot_0;
        }
        __syncthreads();
        aggregate_gt_pivot_0 = temp_storage.block_aggregate.value;

        float aggregate_gt_pivot_1 =
            BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce).Sum(thread_gt_pivot_1);
        if (tx == 0) {
            temp_storage.block_aggregate.value = aggregate_gt_pivot_1;
        }
        __syncthreads();
        aggregate_gt_pivot_1 = temp_storage.block_aggregate.value;
        if (aggregate_gt_pivot_0 < top_p) {
            // case 1: pivot_0 accepted
            break;
        }
        if (aggregate_gt_pivot_1 < top_p) {
            // case 2: pivot_0 rejected, pivot_1 accepted
            low  = pivot_0;
            high = pivot_1;
            q    = aggregate_gt_pivot_0;
        } else {
            // case 3: pivot_0 rejected, pivot_1 rejected
            low = pivot_1;
            q   = aggregate_gt_pivot_1;
        }
    } while (low < high);
    __syncthreads();
    if (tx == 0) {
        output[bx] = sampled_id;
        if (success != nullptr) {
            success[bx] = true;
        }
    }
}

template<uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         uint32_t             VEC_SIZE,
         bool                 DETERMINISTIC,
         typename DType,
         typename IdType>
__global__ void TopKTopPSamplingFromProbKernel(DType*    probs,
                                               IdType*   top_k_arr,
                                               float*    top_p_arr,
                                               IdType*   output,
                                               IdType*   indices,
                                               IdType    top_k_val,
                                               float     top_p_val,
                                               uint32_t  d,
                                               uint64_t* philox_seed,
                                               uint64_t* philox_offset,
                                               bool*     success) {
    const uint32_t              batch_size = gridDim.x;
    const uint32_t              bx = blockIdx.x, tx = threadIdx.x;
    hiprandStatePhilox4_32_10_t state;
    hiprand_init(philox_seed[bx], 0, philox_offset[bx], &state);
    const uint32_t row_idx = indices == nullptr ? bx : indices[bx];
    const uint32_t k       = top_k_arr == nullptr ? top_k_val : top_k_arr[row_idx];
    const float    p       = top_p_arr == nullptr ? top_p_val : top_p_arr[row_idx];

    extern __shared__ __align__(alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t       smem_sampling[];
    auto&             temp_storage =
        reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

    // Keep a failure sentinel until a validated row produces a legal sample.
    if (tx == 0) {
        output[bx] = -1;
        if (success != nullptr) {
            success[bx] = false;
        }
    }
    vec_t<float, VEC_SIZE> probs_vec;
    bool                   first_round = true;
    float                  q           = 1;
    double                 low = 0, high = 1.f;
    int                    sampled_id = -1;
    do {
        if (tx == 0) {
            temp_storage.sampled_id    = d;
            temp_storage.last_valid_id = -1;
        }
        __syncthreads();
        const float u = hiprand_uniform(&state) * q;
        if (first_round) {
            if (!SampleProbabilityRound<true, VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                    probs, row_idx, d, low, u, temp_storage)) {
                return;
            }
            first_round = false;
        } else {
            SampleProbabilityRound<false, VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
                probs, row_idx, d, low, u, temp_storage);
        }
        __syncthreads();
        sampled_id = temp_storage.sampled_id;
        if (sampled_id == d) {
            // NOTE(Zihao): this would happen when u is very close to 1
            // and the sum of probabilities is smaller than u
            // In this case, we use the last valid index as the sampled id
            sampled_id = temp_storage.last_valid_id;
        }
        // No finite, positive candidate survived this round. All threads observe
        // the same shared indices, so return before using the failure sentinel.
        if (sampled_id < 0 || sampled_id >= d) {
            if (tx == 0) {
                output[bx] = -1;
            }
            return;
        }
        double pivot_0 = probs[row_idx * d + sampled_id];
        double pivot_1 = (pivot_0 + high) / 2;

        ValueCount<float> thread_gt_pivot_0{0, 0}, thread_gt_pivot_1{0, 0};
#pragma unroll 2
        for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
            probs_vec.fill(0);
            const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
            if (base_idx < d) {
                probs_vec.cast_load(probs + row_idx * d + base_idx);
            }

#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                if (base_idx + j < d) {
                    if (probs_vec[j] > pivot_0) {
                        thread_gt_pivot_0.value += probs_vec[j];
                        thread_gt_pivot_0.count += 1;
                    }
                    if (probs_vec[j] > pivot_1) {
                        thread_gt_pivot_1.value += probs_vec[j];
                        thread_gt_pivot_1.count += 1;
                    }
                }
            }
        }
        ValueCount<float> aggregate_gt_pivot_0 =
            BlockReduce<ValueCount<float>, BLOCK_THREADS>(temp_storage.block_prim.reduce_value_count)
                .Sum(thread_gt_pivot_0);
        if (tx == 0) {
            temp_storage.block_aggregate.pair = aggregate_gt_pivot_0;
        }
        __syncthreads();
        aggregate_gt_pivot_0 = temp_storage.block_aggregate.pair;

        ValueCount<float> aggregate_gt_pivot_1 =
            BlockReduce<ValueCount<float>, BLOCK_THREADS>(temp_storage.block_prim.reduce_value_count)
                .Sum(thread_gt_pivot_1);
        if (tx == 0) {
            temp_storage.block_aggregate.pair = aggregate_gt_pivot_1;
        }
        __syncthreads();
        aggregate_gt_pivot_1 = temp_storage.block_aggregate.pair;
        if (aggregate_gt_pivot_0.count < k && aggregate_gt_pivot_0.value < p) {
            // case 1: pivot_0 accepted
            break;
        }
        if (aggregate_gt_pivot_1.count < k && aggregate_gt_pivot_1.value < p) {
            // case 2: pivot_0 rejected, pivot_1 accepted
            low  = pivot_0;
            high = pivot_1;
            q    = aggregate_gt_pivot_0.value;
        } else {
            // case 3: pivot_0 rejected, pivot_1 rejected
            low = pivot_1;
            q   = aggregate_gt_pivot_1.value;
        }
    } while (low < high);
    __syncthreads();
    if (tx == 0) {
        output[bx] = sampled_id;
        if (success != nullptr) {
            success[bx] = true;
        }
    }
}

// Healthy rows only read a status bit (and optionally their selected probability).
// Clear the full probability row only on failure; never gather with the -1 sentinel.
__global__ void
FinalizeSamplingProbKernel(float* probs, const int* samples, const bool* success, float* log_probs, uint32_t d) {
    const uint32_t row = blockIdx.x;
    if (!success[row]) {
        for (uint32_t col = threadIdx.x; col < d; col += blockDim.x) {
            probs[static_cast<size_t>(row) * d + col] = 0.0f;
        }
        if (threadIdx.x == 0 && log_probs != nullptr) {
            log_probs[row] = -INFINITY;
        }
    } else if (threadIdx.x == 0 && log_probs != nullptr) {
        log_probs[row] = logf(probs[static_cast<size_t>(row) * d + samples[row]]);
    }
}

template<typename T, typename IdType>
hipError_t TopKSamplingFromProb(T*          probs,
                                IdType*     output,
                                IdType*     indices,
                                IdType*     top_k_arr,
                                uint32_t    batch_size,
                                uint32_t    top_k_val,
                                uint32_t    d,
                                bool        deterministic,
                                uint64_t*   philox_seed,
                                uint64_t*   philox_offset,
                                hipStream_t stream  = 0,
                                bool*       success = nullptr) {
    const uint32_t vec_size = std::gcd(VEC_BYTES / sizeof(T), d);

    auto compute_capacity = GetCudaComputeCapability();
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
        const uint32_t smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
        dim3           nblks(batch_size);
        dim3           nthrs(BLOCK_THREADS);
        void* args[] = {&probs, &output, &indices, &top_k_arr, &top_k_val, &d, &philox_seed, &philox_offset, &success};

        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
                                      auto kernel = TopKSamplingFromProbKernel<BLOCK_THREADS,
                                                                               SCAN_ALGO,
                                                                               REDUCE_ALGO,
                                                                               VEC_SIZE,
                                                                               DETERMINISTIC,
                                                                               T,
                                                                               IdType>;
                                      CUDA_CALL(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                                                    hipFuncAttributeMaxDynamicSharedMemorySize,
                                                                    smem_size));
                                      CUDA_CALL(hipLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
                                  })});
        return hipSuccess;
    });
}

template<typename T, typename IdType>
hipError_t TopPSamplingFromProb(T*          probs,
                                IdType*     output,
                                IdType*     indices,
                                T*          top_p_arr,
                                uint32_t    batch_size,
                                T           top_p_val,
                                uint32_t    d,
                                bool        deterministic,
                                uint64_t*   philox_seed,
                                uint64_t*   philox_offset,
                                hipStream_t stream  = 0,
                                bool*       success = nullptr) {
    const uint32_t vec_size = std::gcd(VEC_BYTES / sizeof(T), d);

    auto compute_capacity = GetCudaComputeCapability();
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
        const uint32_t smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
        dim3           nblks(batch_size);
        dim3           nthrs(BLOCK_THREADS);
        void* args[] = {&probs, &output, &indices, &top_p_arr, &top_p_val, &d, &philox_seed, &philox_offset, &success};

        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
                                      auto kernel = TopPSamplingFromProbKernel<BLOCK_THREADS,
                                                                               SCAN_ALGO,
                                                                               REDUCE_ALGO,
                                                                               VEC_SIZE,
                                                                               DETERMINISTIC,
                                                                               T,
                                                                               IdType>;
                                      CUDA_CALL(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                                                    hipFuncAttributeMaxDynamicSharedMemorySize,
                                                                    smem_size));
                                      CUDA_CALL(hipLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
                                  })});
        return hipSuccess;
    });
}

template<typename T, typename IdType>
hipError_t TopKTopPSamplingFromProb(T*          probs,
                                    IdType*     top_k_arr,
                                    T*          top_p_arr,
                                    IdType*     output,
                                    IdType*     indices,
                                    uint32_t    batch_size,
                                    IdType      top_k_val,
                                    T           top_p_val,
                                    uint32_t    d,
                                    bool        deterministic,
                                    uint64_t*   philox_seed,
                                    uint64_t*   philox_offset,
                                    hipStream_t stream  = 0,
                                    bool*       success = nullptr) {
    const uint32_t vec_size = std::gcd(VEC_BYTES / sizeof(T), d);

    auto compute_capacity = GetCudaComputeCapability();
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
        const uint32_t smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
        dim3           nblks(batch_size);
        dim3           nthrs(BLOCK_THREADS);
        void*          args[] = {&probs,
                                 &top_k_arr,
                                 &top_p_arr,
                                 &output,
                                 &indices,
                                 &top_k_val,
                                 &top_p_val,
                                 &d,
                                 &philox_seed,
                                 &philox_offset,
                                 &success};

        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
                                      auto kernel = TopKTopPSamplingFromProbKernel<BLOCK_THREADS,
                                                                                   SCAN_ALGO,
                                                                                   REDUCE_ALGO,
                                                                                   VEC_SIZE,
                                                                                   DETERMINISTIC,
                                                                                   T,
                                                                                   IdType>;
                                      CUDA_CALL(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                                                    hipFuncAttributeMaxDynamicSharedMemorySize,
                                                                    smem_size));
                                      CUDA_CALL(hipLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
                                  })});
        return hipSuccess;
    });
}

template<uint32_t BLOCK_THREADS, BlockReduceAlgorithm REDUCE_ALGORITHM>
struct RenormTempStorage {
    union {
        typename BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage             reduce;
        typename BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage               reduce_int;
        typename BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage reduce_value_count;
    } block_prim;
    struct {
        float max_val;
        float min_val;
        float row_sum;
        union {
            struct {
                float values[2];
            };
            struct {
                int counts[2];
            };
            struct {
                ValueCount<float> pairs[2];
            };
        } block_aggregate;
    };
};

template<uint32_t BLOCK_THREADS, BlockReduceAlgorithm REDUCE_ALGORITHM, uint32_t VEC_SIZE, typename DType>
__global__ void
TopPRenormProbKernel(DType* probs, DType* renormed_prob, float* top_p_arr, float top_p_val, uint32_t d) {
    const uint32_t bx = blockIdx.x, tx = threadIdx.x;
    const uint32_t row_idx = bx;
    float          p       = top_p_arr == nullptr ? top_p_val : top_p_arr[bx];

    extern __shared__ __align__(alignof(RenormTempStorage<BLOCK_THREADS, REDUCE_ALGO>)) uint8_t smem_renorm[];
    auto&                  temp_storage = reinterpret_cast<RenormTempStorage<BLOCK_THREADS, REDUCE_ALGO>&>(smem_renorm);
    vec_t<float, VEC_SIZE> probs_vec;

    // Fast-path: when p >= 1.0 (e.g., p == 1.0), perform simple sum and normalization
    if (p >= 1.0f) {
        // Stage A: per-thread float accumulation over assigned lanes (vectorized)
        float          thread_sum = 0.0f;
        const uint32_t num_iters  = ceil_div(d, BLOCK_THREADS * VEC_SIZE);
        for (uint32_t i = 0; i < num_iters; ++i) {
            probs_vec.fill(0.0f);
            const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
            if (base_idx < d) {
                probs_vec.cast_load(probs + row_idx * d + base_idx);
            }
#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                const uint32_t idx = base_idx + j;
                if (idx < d)
                    thread_sum += probs_vec[j];
            }
        }

        // Block reduce (float)
        float row_sum =
            BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce).Sum(thread_sum);
        // Broadcast via shared
        if (tx == 0)
            temp_storage.row_sum = row_sum;
        __syncthreads();
        row_sum = temp_storage.row_sum;

        // Guard against zero sum
        const float denom      = (row_sum <= 1e-8f) ? 1.0f : row_sum;
        const float normalizer = __frcp_rn(denom);  // math::ptx_rcp(denom);

        // Stage B: normalize and store
        for (uint32_t i = 0; i < num_iters; ++i) {
            probs_vec.fill(0.0f);
            const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
            if (base_idx < d) {
                probs_vec.cast_load(probs + row_idx * d + base_idx);
            }
#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                const uint32_t idx = base_idx + j;
                float          v   = probs_vec[j];
                probs_vec[j]       = (idx < d) ? (v * normalizer) : 0.0f;
            }
            if (base_idx < d) {
                probs_vec.cast_store(renormed_prob + row_idx * d + base_idx);
            }
        }
        return;  // Exit after fast-path processing
    }

    // Original Top-P renormalization logic
    temp_storage.max_val = 0;
    float max_val =
        GetMaxValue<VEC_SIZE, BLOCK_THREADS, REDUCE_ALGORITHM, RenormTempStorage<BLOCK_THREADS, REDUCE_ALGORITHM>>(
            probs, row_idx, d, temp_storage);

    double low = 0, high = max_val;
    float  min_gt_low, max_le_high;
    float  sum_low = 1;
    // f(x) = sum(probs[probs > x]), f(x) is non-increasing
    // min_gt_low = min{p \in probs | p > low}, max_le_high = max{p \in probs | p <= high}
    // loop invariant:
    // - f(low) >= p, f(high) < p
    // - f(low) > f(min_gt_low) >= f(max_le_high) == f(high)
    // stopping condition
    // - f(low) >= p, f(min_gt_low) == f(max_le_high) == f(high) < p
    do {
        double pivot_0 = (high + 2 * low) / 3;
        double pivot_1 = (2 * high + low) / 3;

        float thread_gt_pivot_0 = 0, thread_gt_pivot_1 = 0;
        min_gt_low  = high;
        max_le_high = low;
#pragma unroll 2
        for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
            probs_vec.fill(0);
            const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
            if (base_idx < d) {
                probs_vec.cast_load(probs + row_idx * d + base_idx);
            }

#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                if (base_idx + j < d) {
                    thread_gt_pivot_0 += (probs_vec[j] > pivot_0) ? probs_vec[j] : 0;
                    thread_gt_pivot_1 += (probs_vec[j] > pivot_1) ? probs_vec[j] : 0;
                    if (probs_vec[j] > low) {
                        min_gt_low = min(min_gt_low, probs_vec[j]);
                    }
                    if (probs_vec[j] <= high) {
                        max_le_high = max(max_le_high, probs_vec[j]);
                    }
                }
            }
        }
        float aggregate_gt_pivot_0 =
            BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce).Sum(thread_gt_pivot_0);
        __syncthreads();
        float aggregate_gt_pivot_1 =
            BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce).Sum(thread_gt_pivot_1);
        __syncthreads();
        min_gt_low = BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                         .Reduce(min_gt_low, MinReduceOp{});
        __syncthreads();
        max_le_high = BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                          .Reduce(max_le_high, MaxReduceOp{});
        if (tx == 0) {
            temp_storage.block_aggregate.values[0] = aggregate_gt_pivot_0;
            temp_storage.block_aggregate.values[1] = aggregate_gt_pivot_1;
            temp_storage.min_val                   = min_gt_low;
            temp_storage.max_val                   = max_le_high;
        }
        __syncthreads();
        aggregate_gt_pivot_0 = temp_storage.block_aggregate.values[0];
        aggregate_gt_pivot_1 = temp_storage.block_aggregate.values[1];
        min_gt_low           = temp_storage.min_val;
        max_le_high          = temp_storage.max_val;

        if (aggregate_gt_pivot_1 >= p) {
            low     = pivot_1;
            sum_low = aggregate_gt_pivot_1;
        } else if (aggregate_gt_pivot_0 >= p) {
            low     = pivot_0;
            high    = min(pivot_1, max_le_high);
            sum_low = aggregate_gt_pivot_0;
        } else {
            high = min(pivot_0, max_le_high);
        }
    } while (min_gt_low != max_le_high);

    float normalizer = __frcp_rn(max(sum_low, 1e-8));  // math::ptx_rcp(max(sum_low, 1e-8));

    // normalize
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
        probs_vec.fill(0);
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
            probs_vec.cast_load(probs + row_idx * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
        }
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            probs_vec[j] = (probs_vec[j] > low) ? probs_vec[j] * normalizer : 0;
        }
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
            probs_vec.cast_store(renormed_prob + row_idx * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
        }
    }
}

template<uint32_t             BLOCK_THREADS,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         uint32_t             VEC_SIZE,
         typename DType,
         typename IdType>
__global__ void
TopKRenormProbKernel(DType* probs, DType* renormed_prob, IdType* top_k_arr, uint32_t top_k_val, uint32_t d) {
    const uint32_t         bx = blockIdx.x, tx = threadIdx.x;
    const uint32_t         row_idx = bx;
    uint32_t               k       = top_k_arr == nullptr ? top_k_val : top_k_arr[bx];
    double                 pivot = -std::numeric_limits<float>::infinity(), normalizer = 1;
    vec_t<float, VEC_SIZE> probs_vec;
    if (k < d) {
        extern __shared__ __align__(alignof(RenormTempStorage<BLOCK_THREADS, REDUCE_ALGO>)) uint8_t smem_renorm[];
        auto& temp_storage   = reinterpret_cast<RenormTempStorage<BLOCK_THREADS, REDUCE_ALGO>&>(smem_renorm);
        temp_storage.max_val = 0;

        float max_val =
            GetMaxValue<VEC_SIZE, BLOCK_THREADS, REDUCE_ALGORITHM, RenormTempStorage<BLOCK_THREADS, REDUCE_ALGORITHM>>(
                probs, row_idx, d, temp_storage);

        double low = 0, high = max_val;
        float  min_gt_low, max_le_high;
        float  sum_low = 1;
        // f(x) = len(nonzero(probs > x)), f(x) is non-increasing
        // min_gt_low = min{p \in probs | p > low}, max_le_high = max{p \in probs | p <= high}
        // loop invariant:
        // - f(low) >= k, f(high) < k
        // - f(low) > f(min_gt_low) >= f(max_le_high) == f(high)
        // stopping condition: min_gt_low == max_le_high
        // - f(low) >= k, f(min_gt_low) == f(max_le_high) == f(high) < k
        do {
            double pivot_0 = (high + 2 * low) / 3;
            double pivot_1 = (2 * high + low) / 3;

            ValueCount<float> thread_gt_pivot_0{0, 0}, thread_gt_pivot_1{0, 0};
            min_gt_low  = high;
            max_le_high = low;
#pragma unroll 2
            for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
                probs_vec.fill(0);
                const uint32_t base_idx = (i * BLOCK_THREADS + tx) * VEC_SIZE;
                if (base_idx < d) {
                    probs_vec.cast_load(probs + row_idx * d + base_idx);
                }

#pragma unroll
                for (uint32_t j = 0; j < VEC_SIZE; ++j) {
                    if (base_idx + j < d) {
                        if (probs_vec[j] > pivot_0) {
                            thread_gt_pivot_0.value += probs_vec[j];
                            thread_gt_pivot_0.count += 1;
                        }
                        if (probs_vec[j] > pivot_1) {
                            thread_gt_pivot_1.value += probs_vec[j];
                            thread_gt_pivot_1.count += 1;
                        }
                        if (probs_vec[j] > low) {
                            min_gt_low = min(min_gt_low, probs_vec[j]);
                        }
                        if (probs_vec[j] <= high) {
                            max_le_high = max(max_le_high, probs_vec[j]);
                        }
                    }
                }
            }
            ValueCount<float> aggregate_gt_pivot_0 =
                BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>(
                    temp_storage.block_prim.reduce_value_count)
                    .Sum(thread_gt_pivot_0);
            __syncthreads();
            ValueCount<float> aggregate_gt_pivot_1 =
                BlockReduce<ValueCount<float>, BLOCK_THREADS, REDUCE_ALGORITHM>(
                    temp_storage.block_prim.reduce_value_count)
                    .Sum(thread_gt_pivot_1);
            __syncthreads();
            min_gt_low = BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                             .Reduce(min_gt_low, MinReduceOp{});
            __syncthreads();
            max_le_high = BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                              .Reduce(max_le_high, MaxReduceOp{});
            if (tx == 0) {
                temp_storage.block_aggregate.pairs[0] = aggregate_gt_pivot_0;
                temp_storage.block_aggregate.pairs[1] = aggregate_gt_pivot_1;
                temp_storage.min_val                  = min_gt_low;
                temp_storage.max_val                  = max_le_high;
            }
            __syncthreads();
            aggregate_gt_pivot_0 = temp_storage.block_aggregate.pairs[0];
            aggregate_gt_pivot_1 = temp_storage.block_aggregate.pairs[1];
            min_gt_low           = temp_storage.min_val;
            max_le_high          = temp_storage.max_val;

            if (aggregate_gt_pivot_1.count >= k) {
                low     = pivot_1;
                sum_low = float(aggregate_gt_pivot_1.value);
            } else if (aggregate_gt_pivot_0.count >= k) {
                low     = pivot_0;
                high    = min(pivot_1, max_le_high);
                sum_low = float(aggregate_gt_pivot_0.value);
            } else {
                high = min(pivot_0, max_le_high);
            }
        } while (min_gt_low != max_le_high);

        normalizer = __frcp_rn(max(sum_low, 1e-8));  // math::ptx_rcp(max(sum_low, 1e-8));
        pivot      = low;
    }

    // normalize
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
        probs_vec.fill(0);
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
            probs_vec.cast_load(probs + row_idx * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
        }
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            probs_vec[j] = (probs_vec[j] > pivot) ? probs_vec[j] * normalizer : 0;
        }
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
            probs_vec.store(renormed_prob + row_idx * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
        }
    }
}


namespace detail {

constexpr uint32_t kRadixTopPBins     = 1024;
constexpr uint32_t kRadixTopPMaxBatch = 32;
constexpr uint32_t kRadixTopPSplit    = 16;

struct RadixTopPWorkspace {
    float    hist_sum[kRadixTopPMaxBatch][kRadixTopPBins];
    uint32_t hist_cnt[kRadixTopPMaxBatch][kRadixTopPBins];
    uint32_t hist_minb[kRadixTopPMaxBatch][kRadixTopPBins];
    uint32_t lo_bits[kRadixTopPMaxBatch];
    uint32_t hi_bits[kRadixTopPMaxBatch];
    float    sum_above[kRadixTopPMaxBatch];
    uint32_t done[kRadixTopPMaxBatch];
    uint32_t thresh_bits[kRadixTopPMaxBatch];
    float    sum_keep[kRadixTopPMaxBatch];
};

inline bool isMi308xDevice(int dev) {
    if (dev < 0 || dev >= 64) {
        return false;
    }
    static std::array<int8_t, 64> cache{};
    int8_t                        cached = cache[dev];
    if (cached != 0) {
        return cached > 0;
    }
    hipDeviceProp_t prop{};
    bool            ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        ok = (prop.warpSize == 64) && (std::strstr(prop.name, "MI308X") != nullptr);
    }
    cache[dev] = ok ? 1 : -1;
    return ok;
}

inline RadixTopPWorkspace* getRadixTopPWorkspace(hipStream_t stream) {
    static std::mutex                         mu;
    static std::array<RadixTopPWorkspace*, 64> workspaces{};
    int                                        dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || !isMi308xDevice(dev)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (workspaces[dev] != nullptr) {
        return workspaces[dev];
    }
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess && cap_status != hipStreamCaptureStatusNone) {
        return nullptr;
    }
    RadixTopPWorkspace* ws = nullptr;
    if (hipMalloc(&ws, sizeof(RadixTopPWorkspace)) != hipSuccess) {
        return nullptr;
    }
    workspaces[dev] = ws;
    return ws;
}

__global__ void RadixTopPResetKernel(RadixTopPWorkspace* __restrict__ ws, uint32_t batch_size) {
    const uint32_t bx = blockIdx.x, tx = threadIdx.x;
    if (bx < batch_size) {
        if (tx < kRadixTopPBins) {
            ws->hist_sum[bx][tx]  = 0.f;
            ws->hist_cnt[bx][tx]  = 0u;
            ws->hist_minb[bx][tx] = 0xFFFFFFFFu;
        }
        if (tx == 0) {
            ws->lo_bits[bx]     = 0u;
            ws->hi_bits[bx]     = 0x40000000u;
            ws->sum_above[bx]   = 0.f;
            ws->done[bx]        = 0u;
            ws->thresh_bits[bx] = 0u;
            ws->sum_keep[bx]    = 0.f;
        }
    }
}

template<int PASS, uint32_t BLOCK_THREADS>
__global__ void RadixTopPHistKernel(const float* __restrict__ probs,
                                    RadixTopPWorkspace* __restrict__ ws,
                                    const float* __restrict__ top_p_arr,
                                    float    top_p_val,
                                    uint32_t d) {
    const uint32_t split_id   = blockIdx.x;
    const uint32_t num_splits = gridDim.x;
    const uint32_t row_idx    = blockIdx.y;
    const uint32_t tx         = threadIdx.x;

    const float p = (top_p_arr == nullptr) ? top_p_val : top_p_arr[row_idx];
    if constexpr (PASS > 0) {
        if (p >= 1.0f || ws->done[row_idx]) {
            return;
        }
    }

    const float*   row_in    = probs + static_cast<size_t>(row_idx) * d;
    const uint32_t total_vec = ceil_div(d, 4u);
    const uint32_t chunk     = ceil_div(total_vec, num_splits);
    const uint32_t start_v   = split_id * chunk;
    const uint32_t end_v     = min(start_v + chunk, total_vec);

    if constexpr (PASS == 0) {
        if (p >= 1.0f) {
            float thread_sum = 0.f;
            for (uint32_t v_idx = start_v + tx; v_idx < end_v; v_idx += BLOCK_THREADS) {
                const uint32_t base = v_idx * 4u;
                if (base + 4u <= d) {
                    const float4 v = *reinterpret_cast<const float4*>(row_in + base);
                    thread_sum += v.x + v.y + v.z + v.w;
                } else {
                    for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                        thread_sum += row_in[base + k];
                    }
                }
            }
            using BR = BlockReduce<float, BLOCK_THREADS, BLOCK_REDUCE_WARP_REDUCTIONS>;
            __shared__ typename BR::TempStorage sum_smem;
            const float block_sum = BR(sum_smem).Sum(thread_sum);
            if (tx == 0) {
                atomicAdd(&ws->sum_keep[row_idx], block_sum);
            }
            return;
        }
    }

    const uint32_t     lo_b  = (PASS == 0) ? 1u : ws->lo_bits[row_idx];
    const uint32_t     hi_b  = (PASS == 0) ? 0x40000000u : ws->hi_bits[row_idx];
    constexpr uint32_t SHIFT = (PASS == 0) ? 20u : ((PASS == 1) ? 10u : 0u);

    __shared__ float    s_sum[kRadixTopPBins];
    __shared__ uint32_t s_cnt[kRadixTopPBins];
    __shared__ uint32_t s_minb[kRadixTopPBins];

    for (uint32_t i = tx; i < kRadixTopPBins; i += BLOCK_THREADS) {
        s_sum[i]  = 0.f;
        s_cnt[i]  = 0u;
        s_minb[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (uint32_t v_idx = start_v + tx; v_idx < end_v; v_idx += BLOCK_THREADS) {
        const uint32_t base = v_idx * 4u;
        float4         v;
        if (base + 4u <= d) {
            v = *reinterpret_cast<const float4*>(row_in + base);
        } else {
            v.x = (base + 0u < d) ? row_in[base + 0u] : 0.f;
            v.y = (base + 1u < d) ? row_in[base + 1u] : 0.f;
            v.z = (base + 2u < d) ? row_in[base + 2u] : 0.f;
            v.w = (base + 3u < d) ? row_in[base + 3u] : 0.f;
        }
        const float arr[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float val = arr[j];
            if (val > 0.f) {
                const uint32_t bits = __float_as_uint(val);
                if (bits >= lo_b && bits < hi_b) {
                    const uint32_t bin = (PASS == 0) ? min(bits >> 20u, kRadixTopPBins - 1u)
                                                     : ((bits - lo_b) >> SHIFT);
                    atomicAdd(&s_sum[bin], val);
                    const uint32_t prev = atomicAdd(&s_cnt[bin], 1u);
                    if constexpr (PASS < 2) {
                        if (prev == 0u) {
                            s_minb[bin] = bits;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    for (uint32_t i = tx; i < kRadixTopPBins; i += BLOCK_THREADS) {
        const uint32_t c = s_cnt[i];
        if (c > 0u) {
            atomicAdd(&ws->hist_sum[row_idx][i], s_sum[i]);
            atomicAdd(&ws->hist_cnt[row_idx][i], c);
            if constexpr (PASS < 2) {
                if (c == 1u) {
                    ws->hist_minb[row_idx][i] = s_minb[i];
                }
            }
        }
    }
}

template<int PASS>
__global__ void RadixTopPSelectKernel(RadixTopPWorkspace* __restrict__ ws,
                                      const float* __restrict__ top_p_arr,
                                      float top_p_val) {
    const uint32_t row_idx = blockIdx.x;
    const uint32_t tx      = threadIdx.x;
    const float    p       = (top_p_arr == nullptr) ? top_p_val : top_p_arr[row_idx];
    if (p >= 1.0f) {
        if constexpr (PASS == 0) {
            if (tx == 0) {
                ws->done[row_idx]        = 1u;
                ws->thresh_bits[row_idx] = 0u;
            }
        }
        return;
    }
    if constexpr (PASS > 0) {
        if (ws->done[row_idx]) {
            return;
        }
    }

    const uint32_t bin  = (kRadixTopPBins - 1u) - tx;
    const float    val  = ws->hist_sum[row_idx][bin];
    const uint32_t cnt  = ws->hist_cnt[row_idx][bin];
    const uint32_t minb = ws->hist_minb[row_idx][bin];

    if constexpr (PASS < 2) {
        ws->hist_sum[row_idx][bin]  = 0.f;
        ws->hist_cnt[row_idx][bin]  = 0u;
        ws->hist_minb[row_idx][bin] = 0xFFFFFFFFu;
    }

    using BS = hipcub::BlockScan<float, kRadixTopPBins>;
    __shared__ typename BS::TempStorage scan_smem;
    __shared__ uint32_t                 s_first_tx;
    if (tx == 0) {
        s_first_tx = kRadixTopPBins;
    }
    __syncthreads();

    const float base_sum = ws->sum_above[row_idx];
    float       inc_sum  = 0.f;
    BS(scan_smem).InclusiveSum(val, inc_sum);
    const float total_here = base_sum + inc_sum;

    if (cnt > 0u && total_here >= p) {
        atomicMin(&s_first_tx, tx);
    }
    __syncthreads();

    const uint32_t win_tx = s_first_tx;
    if (win_tx == kRadixTopPBins) {
        if (tx == kRadixTopPBins - 1u) {
            ws->done[row_idx]        = 1u;
            ws->thresh_bits[row_idx] = 1u;
            ws->sum_keep[row_idx]    = fmaxf(total_here, 1e-8f);
        }
        return;
    }

    if (tx == win_tx) {
        constexpr uint32_t SHIFT  = (PASS == 0) ? 20u : ((PASS == 1) ? 10u : 0u);
        const uint32_t     cur_lo = (PASS == 0) ? 0u : ws->lo_bits[row_idx];
        const uint32_t     new_lo = cur_lo + (bin << SHIFT);
        const uint32_t     new_hi = new_lo + (1u << SHIFT);
        if (PASS == 2 || cnt == 1u) {
            ws->done[row_idx]        = 1u;
            ws->thresh_bits[row_idx] = (PASS == 2) ? new_lo : minb;
            ws->sum_keep[row_idx]    = total_here;
        } else {
            ws->lo_bits[row_idx]   = new_lo;
            ws->hi_bits[row_idx]   = new_hi;
            ws->sum_above[row_idx] = total_here - val;
        }
    }
}

template<uint32_t BLOCK_THREADS>
__global__ void RadixTopPNormKernel(const float* __restrict__ probs,
                                    float* __restrict__ out,
                                    const RadixTopPWorkspace* __restrict__ ws,
                                    const float* __restrict__ top_p_arr,
                                    float    top_p_val,
                                    uint32_t d) {
    const uint32_t split_id   = blockIdx.x;
    const uint32_t num_splits = gridDim.x;
    const uint32_t row_idx    = blockIdx.y;
    const uint32_t tx         = threadIdx.x;

    const float p      = (top_p_arr == nullptr) ? top_p_val : top_p_arr[row_idx];
    const float sk     = ws->sum_keep[row_idx];
    const float denom  = (sk <= 1e-8f) ? 1.0f : sk;
    const float norm   = __frcp_rn(denom);
    const float thresh = __uint_as_float(ws->thresh_bits[row_idx]);
    const bool  keep_all = (p >= 1.0f);

    const float*   row_in    = probs + static_cast<size_t>(row_idx) * d;
    float*         row_out   = out + static_cast<size_t>(row_idx) * d;
    const uint32_t total_vec = ceil_div(d, 4u);
    const uint32_t chunk     = ceil_div(total_vec, num_splits);
    const uint32_t start_v   = split_id * chunk;
    const uint32_t end_v     = min(start_v + chunk, total_vec);

    for (uint32_t v_idx = start_v + tx; v_idx < end_v; v_idx += BLOCK_THREADS) {
        const uint32_t base = v_idx * 4u;
        if (base + 4u <= d) {
            float4 v = *reinterpret_cast<const float4*>(row_in + base);
            if (keep_all) {
                v.x *= norm;
                v.y *= norm;
                v.z *= norm;
                v.w *= norm;
            } else {
                v.x = (v.x >= thresh && v.x > 0.f) ? v.x * norm : 0.f;
                v.y = (v.y >= thresh && v.y > 0.f) ? v.y * norm : 0.f;
                v.z = (v.z >= thresh && v.z > 0.f) ? v.z * norm : 0.f;
                v.w = (v.w >= thresh && v.w > 0.f) ? v.w * norm : 0.f;
            }
            *reinterpret_cast<float4*>(row_out + base) = v;
        } else {
            for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                const float val = row_in[base + k];
                row_out[base + k] = keep_all ? (val * norm) : ((val >= thresh && val > 0.f) ? val * norm : 0.f);
            }
        }
    }
}

inline bool useRadixTopPRenorm() {
    static const bool enabled = []() {
        const char* env = std::getenv("RTP_LLM_ROCM_RADIX_TOPP_RENORM");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

}  // namespace detail

template<typename DType>
hipError_t TopPRenormProb(DType*      probs,
                          DType*      renormed_prob,
                          float*      top_p_arr,
                          uint32_t    batch_size,
                          float       top_p_val,
                          uint32_t    d,
                          hipStream_t stream = 0) {
    if constexpr (std::is_same_v<DType, float>) {
        if (detail::useRadixTopPRenorm() && batch_size > 0 && batch_size <= detail::kRadixTopPMaxBatch && d >= 4096) {
            if (auto* ws = detail::getRadixTopPWorkspace(stream)) {
                constexpr uint32_t kSplit   = detail::kRadixTopPSplit;
                constexpr uint32_t kThreads = 256;
                dim3               split_grid(kSplit, batch_size);
                detail::RadixTopPResetKernel<<<batch_size, detail::kRadixTopPBins, 0, stream>>>(ws, batch_size);
                detail::RadixTopPHistKernel<0, kThreads>
                    <<<split_grid, kThreads, 0, stream>>>(probs, ws, top_p_arr, top_p_val, d);
                detail::RadixTopPSelectKernel<0>
                    <<<batch_size, detail::kRadixTopPBins, 0, stream>>>(ws, top_p_arr, top_p_val);
                detail::RadixTopPHistKernel<1, kThreads>
                    <<<split_grid, kThreads, 0, stream>>>(probs, ws, top_p_arr, top_p_val, d);
                detail::RadixTopPSelectKernel<1>
                    <<<batch_size, detail::kRadixTopPBins, 0, stream>>>(ws, top_p_arr, top_p_val);
                detail::RadixTopPHistKernel<2, kThreads>
                    <<<split_grid, kThreads, 0, stream>>>(probs, ws, top_p_arr, top_p_val, d);
                detail::RadixTopPSelectKernel<2>
                    <<<batch_size, detail::kRadixTopPBins, 0, stream>>>(ws, top_p_arr, top_p_val);
                detail::RadixTopPNormKernel<kThreads>
                    <<<split_grid, kThreads, 0, stream>>>(probs, renormed_prob, ws, top_p_arr, top_p_val, d);
                return hipGetLastError();
            }
        }
    }

    const uint32_t vec_size = std::gcd(VEC_BYTES / sizeof(DType), d);

    auto compute_capacity = GetCudaComputeCapability();
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
        const uint32_t smem_size = sizeof(RenormTempStorage<BLOCK_THREADS, REDUCE_ALGO>);
        dim3           nblks(batch_size);
        dim3           nthrs(BLOCK_THREADS);
        void*          args[] = {&probs, &renormed_prob, &top_p_arr, &top_p_val, &d};
        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
            auto kernel = TopPRenormProbKernel<BLOCK_THREADS, REDUCE_ALGO, VEC_SIZE, DType>;
            CUDA_CALL(hipFuncSetAttribute(
                reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
            CUDA_CALL(hipLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
        });
        return hipSuccess;
    });
}

template<typename DType, typename IdType>
hipError_t TopKRenormProb(DType*      probs,
                          DType*      renormed_prob,
                          IdType*     top_k_arr,
                          uint32_t    batch_size,
                          uint32_t    top_k_val,
                          uint32_t    d,
                          hipStream_t stream = 0) {
    const uint32_t vec_size = std::gcd(VEC_BYTES / sizeof(DType), d);

    auto compute_capacity = GetCudaComputeCapability();
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
        const uint32_t smem_size = sizeof(RenormTempStorage<BLOCK_THREADS, REDUCE_ALGO>);
        dim3           nblks(batch_size);
        dim3           nthrs(BLOCK_THREADS);
        void*          args[] = {&probs, &renormed_prob, &top_k_arr, &top_k_val, &d};
        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
            auto kernel = TopKRenormProbKernel<BLOCK_THREADS, REDUCE_ALGO, VEC_SIZE, DType, IdType>;
            CUDA_CALL(hipFuncSetAttribute(
                reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, smem_size));
            CUDA_CALL(hipLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
        });
        return hipSuccess;
    });
}


namespace detail {

constexpr uint32_t kMultiCtaMaxBatch = 32;
constexpr uint32_t kMultiCtaSplit    = 16;

struct MultiCtaSamplingWorkspace {
    float    chunk_max[kMultiCtaMaxBatch][kMultiCtaSplit];
    float    chunk_sum[kMultiCtaMaxBatch][kMultiCtaSplit];
    uint32_t chunk_bad[kMultiCtaMaxBatch][kMultiCtaSplit];
};

inline MultiCtaSamplingWorkspace* getMultiCtaSamplingWorkspace(hipStream_t stream) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || !isMi308xDevice(dev)) {
        return nullptr;
    }
    static std::mutex                                     mu;
    static std::array<MultiCtaSamplingWorkspace*, 64>     ws_per_dev{};
    MultiCtaSamplingWorkspace*                            ws = ws_per_dev[dev];
    if (ws != nullptr) {
        return ws;
    }
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess
        && cap_status != hipStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    ws = ws_per_dev[dev];
    if (ws == nullptr) {
        if (hipMalloc(reinterpret_cast<void**>(&ws), sizeof(MultiCtaSamplingWorkspace)) != hipSuccess) {
            return nullptr;
        }
        ws_per_dev[dev] = ws;
    }
    return ws;
}

struct MaxSumPair {
    float m;
    float s;
};

__device__ __forceinline__ MaxSumPair combineMaxSum(MaxSumPair a, MaxSumPair b) {
    if (isnan(a.m)) return a;
    if (isnan(b.m)) return b;
    if (a.m == -INFINITY) return b;
    if (b.m == -INFINITY) return a;
    if (a.m >= b.m) {
        return {a.m, a.s + b.s * expf(b.m - a.m)};
    }
    return {b.m, b.s + a.s * expf(a.m - b.m)};
}

__device__ __forceinline__ void onlineUpdateMaxSum(MaxSumPair& acc, float v) {
    if (isnan(v)) {
        acc.m = v;
        acc.s = v;
    } else if (!isnan(acc.m)) {
        if (v > acc.m) {
            acc.s = (acc.m == -INFINITY ? 0.0f : acc.s * expf(acc.m - v)) + 1.0f;
            acc.m = v;
        } else if (v > -INFINITY) {
            acc.s += expf(v - acc.m);
        }
    }
}

template<uint32_t BLOCK_THREADS>
__global__ void MultiCtaSoftmaxReduceKernel(const float* __restrict__ logits,
                                            const float* __restrict__ temperatures,
                                            MultiCtaSamplingWorkspace* ws,
                                            uint32_t                   d) {
    const uint32_t split = blockIdx.x;
    const uint32_t bx    = blockIdx.y;
    const uint32_t tx    = threadIdx.x;
    const float*   row   = logits + static_cast<size_t>(bx) * d;
    const float    inv_t = (temperatures != nullptr) ? (1.0f / (temperatures[bx] + 1e-6f)) : 1.0f;

    const uint32_t vec_d = (d + 3u) >> 2;
    const uint32_t v0    = (vec_d * split) / kMultiCtaSplit;
    const uint32_t v1    = (vec_d * (split + 1u)) / kMultiCtaSplit;
    const bool     aligned = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    MaxSumPair acc{-INFINITY, 0.0f};
    for (uint32_t vi = v0 + tx; vi < v1; vi += BLOCK_THREADS) {
        const uint32_t base = vi << 2;
        if (aligned && base + 3u < d) {
            float4 v = *reinterpret_cast<const float4*>(row + base);
            onlineUpdateMaxSum(acc, v.x * inv_t);
            onlineUpdateMaxSum(acc, v.y * inv_t);
            onlineUpdateMaxSum(acc, v.z * inv_t);
            onlineUpdateMaxSum(acc, v.w * inv_t);
        } else {
            for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                onlineUpdateMaxSum(acc, row[base + k] * inv_t);
            }
        }
    }

    // Wave-level reduction (64 lanes on CDNA)
    for (int off = 32; off > 0; off >>= 1) {
        MaxSumPair other;
        other.m = __shfl_down(acc.m, off, 64);
        other.s = __shfl_down(acc.s, off, 64);
        acc     = combineMaxSum(acc, other);
    }

    constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
    __shared__ float   s_m[kNumWarps];
    __shared__ float   s_s[kNumWarps];
    if ((tx & 63u) == 0u) {
        s_m[tx >> 6] = acc.m;
        s_s[tx >> 6] = acc.s;
    }
    __syncthreads();

    if (tx == 0) {
        MaxSumPair res{s_m[0], s_s[0]};
        #pragma unroll
        for (uint32_t w = 1; w < kNumWarps; ++w) {
            res = combineMaxSum(res, {s_m[w], s_s[w]});
        }
        ws->chunk_max[bx][split] = res.m;
        ws->chunk_sum[bx][split] = res.s;
    }
}

template<uint32_t BLOCK_THREADS>
__global__ void MultiCtaSoftmaxApplyKernel(float* __restrict__ logits,
                                           const float* __restrict__ temperatures,
                                           const MultiCtaSamplingWorkspace* ws,
                                           uint32_t                         d) {
    const uint32_t split = blockIdx.x;
    const uint32_t bx    = blockIdx.y;
    const uint32_t tx    = threadIdx.x;
    float*         row   = logits + static_cast<size_t>(bx) * d;
    const float    inv_t = (temperatures != nullptr) ? (1.0f / (temperatures[bx] + 1e-6f)) : 1.0f;

    __shared__ float s_row_max;
    __shared__ float s_inv_sum;
    __shared__ int   s_bad;
    if (tx == 0) {
        MaxSumPair res{ws->chunk_max[bx][0], ws->chunk_sum[bx][0]};
        #pragma unroll
        for (uint32_t s = 1; s < kMultiCtaSplit; ++s) {
            res = combineMaxSum(res, {ws->chunk_max[bx][s], ws->chunk_sum[bx][s]});
        }
        s_row_max = res.m;
        const bool bad = isnan(res.m) || isnan(res.s) || !(res.s > 0.0f) || !isfinite(res.s);
        s_bad          = bad ? 1 : 0;
        s_inv_sum      = bad ? 0.0f : (1.0f / res.s);
    }
    __syncthreads();

    const float row_max = s_row_max;
    const float inv_sum = s_inv_sum;
    const bool  bad     = (s_bad != 0);

    const uint32_t vec_d   = (d + 3u) >> 2;
    const uint32_t v0      = (vec_d * split) / kMultiCtaSplit;
    const uint32_t v1      = (vec_d * (split + 1u)) / kMultiCtaSplit;
    const bool     aligned = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    for (uint32_t vi = v0 + tx; vi < v1; vi += BLOCK_THREADS) {
        const uint32_t base = vi << 2;
        if (aligned && base + 3u < d) {
            float4 v = *reinterpret_cast<const float4*>(row + base);
            float4 o;
            if (bad) {
                const float nan_v = nanf("");
                o = make_float4(nan_v, nan_v, nan_v, nan_v);
            } else {
                const float x0 = v.x * inv_t;
                const float x1 = v.y * inv_t;
                const float x2 = v.z * inv_t;
                const float x3 = v.w * inv_t;
                o.x = (x0 == -INFINITY) ? 0.0f : expf(x0 - row_max) * inv_sum;
                o.y = (x1 == -INFINITY) ? 0.0f : expf(x1 - row_max) * inv_sum;
                o.z = (x2 == -INFINITY) ? 0.0f : expf(x2 - row_max) * inv_sum;
                o.w = (x3 == -INFINITY) ? 0.0f : expf(x3 - row_max) * inv_sum;
            }
            *reinterpret_cast<float4*>(row + base) = o;
        } else {
            for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                if (bad) {
                    row[base + k] = nanf("");
                } else {
                    const float x = row[base + k] * inv_t;
                    row[base + k] = (x == -INFINITY) ? 0.0f : expf(x - row_max) * inv_sum;
                }
            }
        }
    }
}

template<uint32_t BLOCK_THREADS>
__global__ void MultiCtaCategoricalSumKernel(const float* __restrict__ probs,
                                             MultiCtaSamplingWorkspace* ws,
                                             uint32_t                   d) {
    const uint32_t split   = blockIdx.x;
    const uint32_t bx      = blockIdx.y;
    const uint32_t tx      = threadIdx.x;
    const float*   row     = probs + static_cast<size_t>(bx) * d;
    const uint32_t vec_d   = (d + 3u) >> 2;
    const uint32_t v0      = (vec_d * split) / kMultiCtaSplit;
    const uint32_t v1      = (vec_d * (split + 1u)) / kMultiCtaSplit;
    const bool     aligned = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    float    sum = 0.0f;
    uint32_t bad = 0u;
    for (uint32_t vi = v0 + tx; vi < v1; vi += BLOCK_THREADS) {
        const uint32_t base = vi << 2;
        if (aligned && base + 3u < d) {
            float4 v = *reinterpret_cast<const float4*>(row + base);
            if (!isfinite(v.x) || v.x < 0.0f || !isfinite(v.y) || v.y < 0.0f || !isfinite(v.z) || v.z < 0.0f
                || !isfinite(v.w) || v.w < 0.0f) {
                bad = 1u;
            }
            sum += (v.x + v.y) + (v.z + v.w);
        } else {
            for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                const float v = row[base + k];
                if (!isfinite(v) || v < 0.0f) {
                    bad = 1u;
                }
                sum += v;
            }
        }
    }

    for (int off = 32; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 64);
        bad |= __shfl_down(bad, off, 64);
    }
    constexpr uint32_t kNumWarps = BLOCK_THREADS / 64;
    __shared__ float    s_sum[kNumWarps];
    __shared__ uint32_t s_bad[kNumWarps];
    if ((tx & 63u) == 0u) {
        s_sum[tx >> 6] = sum;
        s_bad[tx >> 6] = bad;
    }
    __syncthreads();
    if (tx == 0) {
        float    tot = 0.0f;
        uint32_t b   = 0u;
        #pragma unroll
        for (uint32_t w = 0; w < kNumWarps; ++w) {
            tot += s_sum[w];
            b |= s_bad[w];
        }
        ws->chunk_sum[bx][split] = tot;
        ws->chunk_bad[bx][split] = b;
    }
}

template<uint32_t BLOCK_THREADS>
__global__ void MultiCtaCategoricalPickKernel(const float* __restrict__ probs,
                                              int* __restrict__ output,
                                              bool* __restrict__ success,
                                              const MultiCtaSamplingWorkspace* ws,
                                              const uint64_t* __restrict__ philox_seed,
                                              const uint64_t* __restrict__ philox_offset,
                                              uint32_t d) {
    const uint32_t bx  = blockIdx.x;
    const uint32_t tx  = threadIdx.x;
    const float*   row = probs + static_cast<size_t>(bx) * d;

    __shared__ int      s_win_split;
    __shared__ float    s_rem;
    __shared__ int      s_invalid;
    __shared__ float    s_block_prefix;
    __shared__ int      s_found_idx;
    __shared__ int      s_last_pos_idx;

    if (tx == 0) {
        float    total     = 0.0f;
        uint32_t bad       = 0u;
        int      last_pos  = -1;
        float    csums[kMultiCtaSplit];
        #pragma unroll
        for (uint32_t s = 0; s < kMultiCtaSplit; ++s) {
            const float c = ws->chunk_sum[bx][s];
            csums[s]      = c;
            total += c;
            bad |= ws->chunk_bad[bx][s];
            if (c > 0.0f) {
                last_pos = static_cast<int>(s);
            }
        }
        if (bad != 0u || !isfinite(total) || !(total > 0.0f) || last_pos < 0) {
            s_invalid   = 1;
            output[bx]  = -1;
            if (success != nullptr) {
                success[bx] = false;
            }
        } else {
            s_invalid = 0;
            hiprandStatePhilox4_32_10_t state;
            hiprand_init(philox_seed[bx], 0, philox_offset[bx], &state);
            float u = hiprand_uniform(&state) * total;
            if (u >= total) {
                u = nextafterf(total, 0.0f);
            }
            float pref = 0.0f;
            int   win  = last_pos;
            float rem  = csums[last_pos];
            #pragma unroll
            for (uint32_t s = 0; s < kMultiCtaSplit; ++s) {
                if (csums[s] > 0.0f && u < pref + csums[s]) {
                    win = static_cast<int>(s);
                    rem = u - pref;
                    break;
                }
                pref += csums[s];
            }
            s_win_split    = win;
            s_rem          = rem;
            s_block_prefix = 0.0f;
            s_found_idx    = -1;
            s_last_pos_idx = -1;
        }
    }
    __syncthreads();
    if (s_invalid != 0) {
        return;
    }

    const uint32_t split   = static_cast<uint32_t>(s_win_split);
    const float    rem     = s_rem;
    const uint32_t vec_d   = (d + 3u) >> 2;
    const uint32_t v0      = (vec_d * split) / kMultiCtaSplit;
    const uint32_t v1      = (vec_d * (split + 1u)) / kMultiCtaSplit;
    const bool     aligned = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    using BlockScanT = hipcub::BlockScan<float, BLOCK_THREADS>;
    __shared__ typename BlockScanT::TempStorage scan_storage;
    using BlockReduceIntT = hipcub::BlockReduce<int, BLOCK_THREADS>;
    __shared__ typename BlockReduceIntT::TempStorage reduce_storage;
    __shared__ float s_tile_total;

    int thread_last_pos = -1;
    for (uint32_t tile = v0; tile < v1; tile += BLOCK_THREADS) {
        const uint32_t vi   = tile + tx;
        const uint32_t base = vi << 2;
        float          vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (vi < v1) {
            if (aligned && base + 3u < d) {
                float4 v = *reinterpret_cast<const float4*>(row + base);
                vals[0]  = v.x;
                vals[1]  = v.y;
                vals[2]  = v.z;
                vals[3]  = v.w;
            } else {
                for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                    vals[k] = row[base + k];
                }
            }
            for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                if (vals[k] > 0.0f) {
                    thread_last_pos = static_cast<int>(base + k);
                }
            }
        }
        const float thread_sum = (vals[0] + vals[1]) + (vals[2] + vals[3]);
        float       excl_sum   = 0.0f;
        float       tile_total = 0.0f;
        BlockScanT(scan_storage).ExclusiveSum(thread_sum, excl_sum, tile_total);
        if (tx == 0) {
            s_tile_total = tile_total;
        }
        __syncthreads();

        const float cur_pref   = s_block_prefix;
        const float tile_sum_b = s_tile_total;
        if (cur_pref + tile_sum_b > rem) {
            int cand = static_cast<int>(d);
            if (cur_pref + excl_sum <= rem && cur_pref + excl_sum + thread_sum > rem) {
                float p = cur_pref + excl_sum;
                for (uint32_t k = 0; k < 4u && base + k < d; ++k) {
                    if (vals[k] > 0.0f && p + vals[k] > rem) {
                        cand = static_cast<int>(base + k);
                        break;
                    }
                    p += vals[k];
                }
            }
            int min_cand = BlockReduceIntT(reduce_storage).Reduce(cand, MinReduceOp());
            if (tx == 0 && min_cand < static_cast<int>(d)) {
                s_found_idx = min_cand;
            }
            __syncthreads();
        }
        if (tx == 0) {
            s_block_prefix = cur_pref + tile_sum_b;
        }
        __syncthreads();
        if (s_found_idx >= 0) {
            break;
        }
    }

    if (s_found_idx < 0) {
        int max_pos = BlockReduceIntT(reduce_storage).Reduce(thread_last_pos, MaxReduceOp());
        if (tx == 0) {
            s_last_pos_idx = max_pos;
        }
        __syncthreads();
    }

    if (tx == 0) {
        const int picked = (s_found_idx >= 0) ? s_found_idx : s_last_pos_idx;
        output[bx]       = picked;
        if (success != nullptr) {
            success[bx] = (picked >= 0);
        }
    }
}

}  // namespace detail

inline hipError_t SoftmaxInplace(float*       logits,
                                 const float* temperatures,
                                 uint32_t     batch_size,
                                 uint32_t     d,
                                 bool&        ran,
                                 hipStream_t  stream = 0) {
    ran = false;
    if (batch_size == 0 || batch_size > detail::kMultiCtaMaxBatch || d < 16384) {
        return hipSuccess;
    }
    auto* ws = detail::getMultiCtaSamplingWorkspace(stream);
    if (ws == nullptr) {
        return hipSuccess;
    }
    constexpr uint32_t kThreads = 256;
    dim3               grid(detail::kMultiCtaSplit, batch_size);
    detail::MultiCtaSoftmaxReduceKernel<kThreads><<<grid, kThreads, 0, stream>>>(logits, temperatures, ws, d);
    detail::MultiCtaSoftmaxApplyKernel<kThreads><<<grid, kThreads, 0, stream>>>(logits, temperatures, ws, d);
    ran = true;
    return hipGetLastError();
}

inline hipError_t CategoricalSampleFromProbs(const float*    probs,
                                             int*            output,
                                             bool*           success,
                                             uint32_t        batch_size,
                                             uint32_t        d,
                                             const uint64_t* philox_seed,
                                             const uint64_t* philox_offset,
                                             bool&           ran,
                                             hipStream_t     stream = 0) {
    ran = false;
    if (batch_size == 0 || batch_size > detail::kMultiCtaMaxBatch || d < 16384) {
        return hipSuccess;
    }
    auto* ws = detail::getMultiCtaSamplingWorkspace(stream);
    if (ws == nullptr) {
        return hipSuccess;
    }
    constexpr uint32_t kThreads = 256;
    dim3               sum_grid(detail::kMultiCtaSplit, batch_size);
    detail::MultiCtaCategoricalSumKernel<kThreads><<<sum_grid, kThreads, 0, stream>>>(probs, ws, d);
    detail::MultiCtaCategoricalPickKernel<kThreads>
        <<<batch_size, kThreads, 0, stream>>>(probs, output, success, ws, philox_seed, philox_offset, d);
    ran = true;
    return hipGetLastError();
}

}  // namespace sampling

}  // namespace rtp_llm
