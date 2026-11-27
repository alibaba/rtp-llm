#include "rtp_llm/models_py/bindings/cuda/kernels/speculative_sampling/sampling.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/speculative_sampling/vec_dtypes.cuh"
#include "rtp_llm/models_py/bindings/cuda/kernels/speculative_sampling/util.cuh"

#include <cstdint>
#include <numeric>
#include <cuda/std/limits>
#include <cub/block/block_adjacent_difference.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace rtp_llm {
using namespace cub;

constexpr BlockScanAlgorithm   SCAN_ALGO   = BLOCK_SCAN_WARP_SCANS;
constexpr BlockReduceAlgorithm REDUCE_ALGO = BLOCK_REDUCE_WARP_REDUCTIONS;

#if (__CUDACC_VER_MAJOR__ * 10000 + __CUDACC_VER_MINOR__ * 100 >= 120100)
#define FLASHINFER_CUB_SUBTRACTLEFT_DEFINED
#endif

template<typename T>
struct Pair {
    T   value;
    int count;

    __device__ Pair operator+(const Pair& other) const {
        return {value + other.value, count + other.count};
    }
    __device__ Pair& operator+=(const Pair& other) {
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

template<typename T, uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM, BlockReduceAlgorithm REDUCE_ALGORITHM>
struct SamplingTempStorage {
    union {
        T                                                                     deterministic_scan[BLOCK_THREADS / 32];
        typename BlockScan<T, BLOCK_THREADS, SCAN_ALGORITHM>::TempStorage     scan;
        typename BlockReduce<T, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage reduce;
        typename BlockReduce<Pair<T>, BLOCK_THREADS, REDUCE_ALGORITHM>::TempStorage reduce_pair;
        typename BlockAdjacentDifference<bool, BLOCK_THREADS>::TempStorage          adj_diff;
    } block_prim;
    struct {
        int32_t sampled_id;
        union {
            T       value;
            Pair<T> pair;
            T       max_p;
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
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         typename T>
__device__ __forceinline__ void
DeterministicInclusiveSum(const T*                                                                 in_data,
                          T*                                                                       out_data,
                          SamplingTempStorage<T, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>* temp_storage) {
    T* smem_prefix_sum = temp_storage->block_prim.deterministic_scan;
    T  thread_data[VEC_SIZE];
    T  thread_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
        thread_sum += in_data[i];
        thread_data[i] = thread_sum;
    }

    T thread_exclusive_prefix_sum = thread_sum;

#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
        T tmp = __shfl_up_sync(0xffffffff, thread_exclusive_prefix_sum, offset);
        if ((threadIdx.x + 1) % (offset * 2) == 0) {
            thread_exclusive_prefix_sum += tmp;
        }
    }

    T warp_sum = __shfl_sync(0xffffffff, thread_exclusive_prefix_sum, threadIdx.x | 0xffffffff);
    if (threadIdx.x % 32 == 31) {
        thread_exclusive_prefix_sum = 0;
    }

#pragma unroll
    for (uint32_t offset = 16; offset >= 1; offset /= 2) {
        T tmp = __shfl_xor_sync(0xffffffff, thread_exclusive_prefix_sum, offset);
        if ((threadIdx.x + 1) % (offset * 2) == 0) {
            thread_exclusive_prefix_sum = tmp + thread_exclusive_prefix_sum;
        }
        if ((threadIdx.x + 1) % (offset * 2) == offset) {
            thread_exclusive_prefix_sum = tmp;
        }
    }

    smem_prefix_sum[threadIdx.x / 32] = warp_sum;
    __syncthreads();

    if (threadIdx.x < 32) {
        T warp_exclusive_prefix_sum = (threadIdx.x < BLOCK_THREADS / 32) ? smem_prefix_sum[threadIdx.x] : 0;

#pragma unroll
        for (uint32_t offset = 1; offset < 32; offset *= 2) {
            T tmp = __shfl_up_sync(0xffffffff, warp_exclusive_prefix_sum, offset);
            if ((threadIdx.x + 1) % (offset * 2) == 0) {
                warp_exclusive_prefix_sum += tmp;
            }
        }

        if (threadIdx.x % 32 == 31) {
            warp_exclusive_prefix_sum = 0;
        }

#pragma unroll
        for (uint32_t offset = 16; offset >= 1; offset /= 2) {
            T tmp = __shfl_xor_sync(0xffffffff, warp_exclusive_prefix_sum, offset);
            if ((threadIdx.x + 1) % (offset * 2) == 0) {
                warp_exclusive_prefix_sum = tmp + warp_exclusive_prefix_sum;
            }
            if ((threadIdx.x + 1) % (offset * 2) == offset) {
                warp_exclusive_prefix_sum = tmp;
            }
        }
        if (threadIdx.x < BLOCK_THREADS / 32) {
            smem_prefix_sum[threadIdx.x] = warp_exclusive_prefix_sum;
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
        out_data[i] = smem_prefix_sum[threadIdx.x / 32] + thread_exclusive_prefix_sum + thread_data[i];
    }
}

template<uint32_t             VEC_SIZE,
         uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         bool                 DETERMINISTIC,
         typename T,
         typename Predicate>
__device__ __forceinline__ void
DeviceSamplingFromProb(uint32_t                                                                 i,
                       uint32_t                                                                 d,
                       Predicate                                                                pred,
                       T                                                                        u,
                       flashinfer::vec_t<T, VEC_SIZE>                                           prob_vec,
                       T&                                                                       aggregate,
                       SamplingTempStorage<T, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>* temp_storage) {
    const uint32_t tx = threadIdx.x;
    T              prob_greater_than_threshold[VEC_SIZE];
    T              inclusive_cdf[VEC_SIZE];
    bool           greater_than_u[VEC_SIZE], valid[VEC_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        prob_greater_than_threshold[j] = pred(prob_vec[j]) ? prob_vec[j] : T(0);
        valid[j]                       = pred(prob_vec[j]) && (i * BLOCK_THREADS + tx) * VEC_SIZE < d;
    }
    T aggregate_local = BlockReduce<T, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage->block_prim.reduce)
                            .template Sum<VEC_SIZE>(prob_greater_than_threshold);
    if (tx == 0) {
        temp_storage->block_aggregate.value = aggregate_local;
    }
    __syncthreads();
    aggregate_local = temp_storage->block_aggregate.value;

    if (aggregate + aggregate_local > u) {
        if constexpr (DETERMINISTIC) {
            DeterministicInclusiveSum<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, T>(
                prob_greater_than_threshold, inclusive_cdf, temp_storage);
        } else {
            BlockScan<T, BLOCK_THREADS, SCAN_ALGORITHM>(temp_storage->block_prim.scan)
                .template InclusiveSum<VEC_SIZE>(prob_greater_than_threshold, inclusive_cdf);

            __syncthreads();
        }

#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            greater_than_u[j] = (inclusive_cdf[j] + aggregate > u) && valid[j];
        }

        bool greater_than_u_diff[VEC_SIZE];
#ifdef FLASHINFER_CUB_SUBTRACTLEFT_DEFINED
        BlockAdjacentDifference<bool, BLOCK_THREADS>(temp_storage->block_prim.adj_diff)
            .template SubtractLeft<VEC_SIZE>(greater_than_u, greater_than_u_diff, BoolDiffOp());
#else
        BlockAdjacentDifference<bool, BLOCK_THREADS>(temp_storage->block_prim.adj_diff)
            .template FlagHeads<VEC_SIZE>(greater_than_u_diff, greater_than_u, BoolDiffOp(), 0);
#endif
        __syncthreads();

#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            if (greater_than_u_diff[j]) {
                atomicMin(&(temp_storage->sampled_id), (i * BLOCK_THREADS + tx) * VEC_SIZE + j);
            }
        }
        __syncthreads();
    }
    aggregate += aggregate_local;
}

// Fill p_vec with the draft distribution slice starting at base_token_id:
// a one-hot at the proposed token. Point-mass proposals (dspark) carry no
// materialized draft_probs, so the row is synthesized instead of loaded.
template<uint32_t VEC_SIZE, typename VecT, typename IdType>
__device__ __forceinline__ void synthesizePointMassProbVec(VecT& p_vec, IdType draft_id, uint32_t base_token_id) {
    using ElemT = std::remove_reference_t<decltype(p_vec[0])>;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        p_vec[j] = base_token_id + j == static_cast<uint32_t>(draft_id) ? ElemT(1) : ElemT(0);
    }
}

template<uint32_t             BLOCK_THREADS,
         BlockScanAlgorithm   SCAN_ALGORITHM,
         BlockReduceAlgorithm REDUCE_ALGORITHM,
         uint32_t             VEC_SIZE,
         bool                 DETERMINISTIC,
         typename DType,
         typename IdType>
__global__ void rejection_sampling_kernel(DType*  draft_probs,
                                          IdType* draft_token_ids,
                                          DType*  uniform_samples,
                                          DType*  target_probs,
                                          IdType* target_token_ids,
                                          int     target_token_stride,
                                          IdType* output_token_ids,
                                          IdType* output_accepted_token_num,
                                          bool*   do_sample,
                                          int     batch_size,
                                          int     num_speculative_tokens,
                                          int     target_vocab_size,
                                          bool    draft_probs_point_mass,
                                          bool    target_probs_point_mass,
                                          IdType  rejected_pad_token_id) {
    const uint32_t bx = blockIdx.x, tx = threadIdx.x;
    const uint32_t row_idx = bx;

    extern __shared__ __align__(alignof(SamplingTempStorage<DType, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t       smem_sampling[];
    auto&             temp_storage =
        reinterpret_cast<SamplingTempStorage<DType, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

    if (row_idx >= batch_size) {
        return;
    }

    // Accept loop is serial — only thread 0 performs it and broadcasts results via shared memory.
    __shared__ int  s_pos;
    __shared__ bool s_skip_residual_sampling;

    if (tx == 0) {
        bool direct_target_fallback = false;
        int  pos                    = num_speculative_tokens;
        const bool stochastic       = do_sample[row_idx];
        for (int i = 0; i < num_speculative_tokens; ++i) {
            IdType draft_id  = draft_token_ids[row_idx * num_speculative_tokens + i];
            IdType target_id = target_token_ids[(row_idx * (num_speculative_tokens + 1) + i) * target_token_stride
                                                + target_token_stride - 1];

            bool same_token = target_id == draft_id;
            bool accept     = false;
            if (target_probs_point_mass || !stochastic) {
                accept = same_token;
            } else {
                float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * target_vocab_size + draft_id];
                float p = draft_probs_point_mass ?
                              1.0f :
                              draft_probs[(row_idx * num_speculative_tokens + i) * target_vocab_size + draft_id];
                DType u = uniform_samples[row_idx * (num_speculative_tokens + 1) + i];
                accept  = (u * p < q);
            }
            if (accept) {
                output_token_ids[row_idx * (num_speculative_tokens + 1) + i] = draft_id;
            } else {
                pos = i;
                // Greedy verification and point-mass target distributions already
                // identify the exact target token without residual vocabulary scans.
                if (!stochastic || target_probs_point_mass) {
                    output_token_ids[row_idx * (num_speculative_tokens + 1) + i] = target_id;
                    for (int p = i + 1; p < num_speculative_tokens + 1; ++p) {
                        output_token_ids[row_idx * (num_speculative_tokens + 1) + p] = rejected_pad_token_id;
                    }
                    direct_target_fallback = true;
                }
                break;
            }
        }

        output_accepted_token_num[row_idx] = pos + 1;

        if (pos == num_speculative_tokens) {
            IdType bonus_token_id =
                target_token_ids[(row_idx * (num_speculative_tokens + 1) + pos) * target_token_stride
                                 + target_token_stride - 1];
            output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = bonus_token_id;
        }

        s_pos                    = pos;
        s_skip_residual_sampling = direct_target_fallback || pos == num_speculative_tokens;
    }
    __syncthreads();

    if (s_skip_residual_sampling) {
        return;
    }
    int pos = s_pos;

    // sample from relu(target_probs - draft_probs)
    DType                              sum_relu_q_minus_p(0);
    flashinfer::vec_t<DType, VEC_SIZE> q_vec, p_vec;
    DType                              relu_q_minus_p[VEC_SIZE];
    for (uint32_t i = 0; i < flashinfer::ceil_div(target_vocab_size, BLOCK_THREADS * VEC_SIZE); ++i) {
        q_vec.fill(DType(0));
        p_vec.fill(DType(0));
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < target_vocab_size) {
            q_vec.load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * target_vocab_size
                       + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            if (pos != num_speculative_tokens) {
                // there is no draft_probs for the bonus token
                if (draft_probs_point_mass) {
                    synthesizePointMassProbVec<VEC_SIZE>(p_vec,
                                                         draft_token_ids[row_idx * num_speculative_tokens + pos],
                                                         (i * BLOCK_THREADS + tx) * VEC_SIZE);
                } else {
                    p_vec.load(draft_probs + (row_idx * num_speculative_tokens + pos) * target_vocab_size
                               + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], DType(0));
        }
        sum_relu_q_minus_p += BlockReduce<DType, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                                  .template Sum<VEC_SIZE>(relu_q_minus_p);
        __syncthreads();
    }
    if (tx == 0) {
        temp_storage.block_aggregate.value = sum_relu_q_minus_p;
    }
    // init the first rejected token to (d - 1)
    temp_storage.sampled_id = target_vocab_size - 1;
    __syncthreads();
    sum_relu_q_minus_p = temp_storage.block_aggregate.value;
    DType u            = uniform_samples[row_idx * (num_speculative_tokens + 1) + min(pos + 1, num_speculative_tokens)]
                         * sum_relu_q_minus_p;

    DType aggregate_relu_q_minus_p(0);
    for (uint32_t i = 0; i < flashinfer::ceil_div(target_vocab_size, BLOCK_THREADS * VEC_SIZE); ++i) {
        q_vec.fill(DType(0));
        p_vec.fill(DType(0));
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < target_vocab_size) {
            q_vec.load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * target_vocab_size
                       + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            if (pos != num_speculative_tokens) {
                // there is no draft_probs for the bonus token
                if (draft_probs_point_mass) {
                    synthesizePointMassProbVec<VEC_SIZE>(p_vec,
                                                         draft_token_ids[row_idx * num_speculative_tokens + pos],
                                                         (i * BLOCK_THREADS + tx) * VEC_SIZE);
                } else {
                    p_vec.load(draft_probs + (row_idx * num_speculative_tokens + pos) * target_vocab_size
                               + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
                }
            }
        }

        flashinfer::vec_t<DType, VEC_SIZE> relu_q_minus_p_vec;
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
            relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], DType(0));
        }

        DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC, DType>(
            i,
            target_vocab_size,
            [&](DType x) { return x > 0; },
            u,
            relu_q_minus_p_vec,
            aggregate_relu_q_minus_p,
            &temp_storage);
        if (aggregate_relu_q_minus_p > u) {
            break;
        }
    }
    __syncthreads();
    if (tx == 0) {
        // set the first rejected token
        output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = temp_storage.sampled_id;
        // pad remaining tokens with rejected_pad_token_id
        for (int p = pos + 1; p < num_speculative_tokens + 1; ++p) {
            output_token_ids[row_idx * (num_speculative_tokens + 1) + p] = rejected_pad_token_id;
        }
    }
}

// Parallelize vocabulary tiles as in vLLM's rejection-sampling statistics.
// Accept both the actual full draft distribution and the point-mass contract.
// Keep RTP's original 1024-thread / vec4 CUB reductions and serial tile-sum
// order, then reuse its original inverse-CDF selection (and random draws).
__global__ void rejectionResidualTileSums(const float* draft_probs,
                                          const int*   draft_ids,
                                          const float* uniforms,
                                          const float* target_probs,
                                          const int*   target_ids,
                                          int          target_stride,
                                          int*         output_ids,
                                          int*         accepted,
                                          const bool*  do_sample,
                                          int          steps,
                                          int          vocab,
                                          bool         point_mass,
                                          float*       tile_sums,
                                          int*         rejected_positions,
                                          int          rejected_pad_token_id) {
    constexpr int     Threads = 1024;
    constexpr int     Vec     = 4;
    extern __shared__ __align__(alignof(SamplingTempStorage<float, Threads, SCAN_ALGO, REDUCE_ALGO>)) uint8_t bytes[];
    auto&          temp = reinterpret_cast<SamplingTempStorage<float, Threads, SCAN_ALGO, REDUCE_ALGO>&>(bytes);
    __shared__ int rejected;
    const int      row = blockIdx.x, tile = blockIdx.y, tx = threadIdx.x;
    if (tx == 0) {
        int        pos        = steps;
        const bool stochastic = do_sample[row];
        for (int i = 0; i < steps; ++i) {
            const int   draft  = draft_ids[row * steps + i];
            const int   target = target_ids[(row * (steps + 1) + i) * target_stride + target_stride - 1];
            const float q      = target_probs[(row * (steps + 1) + i) * vocab + draft];
            const float u      = uniforms[row * (steps + 1) + i];
            const float p      = point_mass ? 1.0f : draft_probs[(row * steps + i) * vocab + draft];
            const bool  accept = (stochastic && u * p < q) || (!stochastic && target == draft);
            if (accept) {
                if (tile == 0)
                    output_ids[row * (steps + 1) + i] = draft;
            } else {
                pos = i;
                if (!stochastic && tile == 0) {
                    output_ids[row * (steps + 1) + i] = target;
                    for (int j = i + 1; j <= steps; ++j)
                        output_ids[row * (steps + 1) + j] = rejected_pad_token_id;
                }
                break;
            }
        }
        if (tile == 0) {
            accepted[row] = pos + 1;
            if (pos == steps) {
                output_ids[row * (steps + 1) + pos] =
                    target_ids[(row * (steps + 1) + pos) * target_stride + target_stride - 1];
            }
        }
        rejected = stochastic && pos < steps ? pos : -1;
        if (tile == 0)
            rejected_positions[row] = rejected;
    }
    __syncthreads();
    if (rejected < 0)
        return;
    const int                     col = (tile * Threads + tx) * Vec;
    flashinfer::vec_t<float, Vec> q, p;
    q.fill(0.0f);
    p.fill(0.0f);
    if (col < vocab) {
        q.load(target_probs + (row * (steps + 1) + rejected) * vocab + col);
        if (point_mass) {
            synthesizePointMassProbVec<Vec>(p, draft_ids[row * steps + rejected], col);
        } else {
            p.load(draft_probs + (row * steps + rejected) * vocab + col);
        }
    }
    float residual[Vec];
#pragma unroll
    for (int j = 0; j < Vec; ++j)
        residual[j] = max(q[j] - p[j], 0.0f);
    const float sum = BlockReduce<float, Threads, REDUCE_ALGO>(temp.block_prim.reduce).template Sum<Vec>(residual);
    if (tx == 0)
        tile_sums[row * gridDim.y + tile] = sum;
}

__global__ void rejectionSelectResidualTile(const float* draft_probs,
                                            const int*   draft_ids,
                                            const float* uniforms,
                                            const float* target_probs,
                                            int*         output_ids,
                                            int          steps,
                                            int          vocab,
                                            bool         point_mass,
                                            const float* tile_sums,
                                            const int*   rejected_positions,
                                            int          tiles,
                                            int          rejected_pad_token_id) {
    constexpr int     Threads = 1024;
    constexpr int     Vec     = 4;
    extern __shared__ __align__(alignof(SamplingTempStorage<float, Threads, SCAN_ALGO, REDUCE_ALGO>)) uint8_t bytes[];
    auto&            temp = reinterpret_cast<SamplingTempStorage<float, Threads, SCAN_ALGO, REDUCE_ALGO>&>(bytes);
    __shared__ int   selected_tile;
    __shared__ float selected_prefix, draw;
    const int        row = blockIdx.x, tx = threadIdx.x;
    const int        pos = rejected_positions[row];
    if (pos < 0)
        return;
    if (tx == 0) {
        float sum = 0.0f;
        // Preserve the exact original increasing-tile FP32 addition order.
        for (int i = 0; i < tiles; ++i)
            sum += tile_sums[row * tiles + i];
        draw          = uniforms[row * (steps + 1) + min(pos + 1, steps)] * sum;
        float prefix  = 0.0f;
        selected_tile = -1;
        for (int i = 0; i < tiles; ++i) {
            const float local = tile_sums[row * tiles + i];
            if (prefix + local > draw) {
                selected_tile = i;
                break;
            }
            prefix += local;
        }
        selected_prefix = prefix;
        temp.sampled_id = vocab - 1;
    }
    __syncthreads();
    const int tile = selected_tile;
    if (tile >= 0) {
        const int                     col = (tile * Threads + tx) * Vec;
        flashinfer::vec_t<float, Vec> q, p, residual;
        q.fill(0.0f);
        p.fill(0.0f);
        if (col < vocab) {
            q.load(target_probs + (row * (steps + 1) + pos) * vocab + col);
            if (point_mass) {
                synthesizePointMassProbVec<Vec>(p, draft_ids[row * steps + pos], col);
            } else {
                p.load(draft_probs + (row * steps + pos) * vocab + col);
            }
        }
#pragma unroll
        for (int j = 0; j < Vec; ++j)
            residual[j] = max(q[j] - p[j], 0.0f);
        float prefix = selected_prefix;
        // Original invokeRejectionSampling instantiates DETERMINISTIC=false.
        DeviceSamplingFromProb<Vec, Threads, SCAN_ALGO, REDUCE_ALGO, false, float>(
            tile, vocab, [](float x) { return x > 0; }, draw, residual, prefix, &temp);
    }
    __syncthreads();
    if (tx == 0) {
        output_ids[row * (steps + 1) + pos] = temp.sampled_id;
        for (int i = pos + 1; i <= steps; ++i)
            output_ids[row * (steps + 1) + i] = rejected_pad_token_id;
    }
}

cudaError_t invokeSplitRejectionSampling(const float* draft_probs,
                                         const int*   draft_ids,
                                         const float* uniforms,
                                         const float* target_probs,
                                         const int*   target_ids,
                                         int          target_stride,
                                         int*         output_ids,
                                         int*         accepted,
                                         const bool*  do_sample,
                                         int          batch,
                                         int          steps,
                                         int          vocab,
                                         bool         point_mass,
                                         float*       tile_sums,
                                         int*         rejected_positions,
                                         cudaStream_t stream,
                                         int          rejected_pad_token_id) {
    if (batch == 0)
        return cudaSuccess;
    if (batch < 0 || steps != 3 || vocab != 248320 || target_stride <= 0 || (!point_mass && draft_probs == nullptr))
        return cudaErrorInvalidValue;
    constexpr int Threads = 1024;
    const int     tiles   = (vocab + Threads * 4 - 1) / (Threads * 4);
    const int     bytes   = sizeof(SamplingTempStorage<float, Threads, SCAN_ALGO, REDUCE_ALGO>);
    // The dynamic shared-memory opt-in is a per-function constant; applying it
    // once avoids repeating the driver call on every sampling step.
    static bool attributes_applied = false;
    if (!attributes_applied) {
        FLASHINFER_CUDA_CALL(
            cudaFuncSetAttribute(rejectionResidualTileSums, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        FLASHINFER_CUDA_CALL(
            cudaFuncSetAttribute(rejectionSelectResidualTile, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        attributes_applied = true;
    }
    rejectionResidualTileSums<<<dim3(batch, tiles), Threads, bytes, stream>>>(draft_probs,
                                                                              draft_ids,
                                                                              uniforms,
                                                                              target_probs,
                                                                              target_ids,
                                                                              target_stride,
                                                                              output_ids,
                                                                              accepted,
                                                                              do_sample,
                                                                              steps,
                                                                              vocab,
                                                                              point_mass,
                                                                              tile_sums,
                                                                              rejected_positions,
                                                                              rejected_pad_token_id);
    FLASHINFER_CUDA_CALL(cudaGetLastError());
    rejectionSelectResidualTile<<<batch, Threads, bytes, stream>>>(draft_probs,
                                                                   draft_ids,
                                                                   uniforms,
                                                                   target_probs,
                                                                   output_ids,
                                                                   steps,
                                                                   vocab,
                                                                   point_mass,
                                                                   tile_sums,
                                                                   rejected_positions,
                                                                   tiles,
                                                                   rejected_pad_token_id);
    return cudaGetLastError();
}

template<typename IdType>
__global__ void rejection_sampling_point_mass_kernel(const IdType* __restrict__ draft_token_ids,
                                                     const IdType* __restrict__ target_token_ids,
                                                     int                        target_token_stride,
                                                     IdType* __restrict__       output_token_ids,
                                                     IdType* __restrict__       output_accepted_token_num,
                                                     int                        batch_size,
                                                     int                        num_speculative_tokens,
                                                     IdType                     rejected_pad_token_id) {
    const int row_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row_idx >= batch_size) {
        return;
    }
    const int row_out_base = row_idx * (num_speculative_tokens + 1);
    int       pos          = num_speculative_tokens;
    for (int i = 0; i < num_speculative_tokens; ++i) {
        const IdType draft_id  = draft_token_ids[row_idx * num_speculative_tokens + i];
        const IdType target_id = target_token_ids[(row_out_base + i) * target_token_stride + target_token_stride - 1];
        if (target_id == draft_id) {
            output_token_ids[row_out_base + i] = draft_id;
        } else {
            pos                                = i;
            output_token_ids[row_out_base + i] = target_id;
            for (int p = i + 1; p < num_speculative_tokens + 1; ++p) {
                output_token_ids[row_out_base + p] = rejected_pad_token_id;
            }
            break;
        }
    }
    output_accepted_token_num[row_idx] = pos + 1;
    if (pos == num_speculative_tokens) {
        output_token_ids[row_out_base + pos] =
            target_token_ids[(row_out_base + pos) * target_token_stride + target_token_stride - 1];
    }
}

template<typename DType, typename IdType>
cudaError_t invokeRejectionSampling(DType*       draft_probs,
                                    IdType*      draft_token_ids,
                                    DType*       uniform_samples,
                                    DType*       target_probs,
                                    IdType*      target_token_ids,
                                    int          target_token_stride,
                                    IdType*      output_token_ids,
                                    IdType*      output_accepted_token_num,
                                    bool*        do_sample,
                                    int          batch_size,
                                    int          num_speculative_tokens,
                                    int          target_vocab_size,
                                    cudaStream_t stream,
                                    bool         draft_probs_point_mass,
                                    bool         target_probs_point_mass,
                                    IdType       rejected_pad_token_id) {
    if (batch_size == 0) {
        return cudaSuccess;
    }

    if (target_probs_point_mass) {
        constexpr int kPointMassThreads = 256;
        const int     num_blocks        = (batch_size + kPointMassThreads - 1) / kPointMassThreads;
        rejection_sampling_point_mass_kernel<IdType><<<num_blocks, kPointMassThreads, 0, stream>>>(
            draft_token_ids,
            target_token_ids,
            target_token_stride,
            output_token_ids,
            output_accepted_token_num,
            batch_size,
            num_speculative_tokens,
            rejected_pad_token_id);
        return cudaGetLastError();
    }

    constexpr uint32_t BLOCK_THREADS = 1024;
    const uint32_t     vec_size      = target_vocab_size > 0 ?
                                           std::gcd(16 / sizeof(DType), static_cast<size_t>(target_vocab_size)) :
                                           static_cast<uint32_t>(16 / sizeof(DType));

    const uint32_t smem_size = sizeof(SamplingTempStorage<DType, BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
    dim3           nblks(batch_size);
    dim3           nthrs(BLOCK_THREADS);

    void* args[] = {&draft_probs,
                    &draft_token_ids,
                    &uniform_samples,
                    &target_probs,
                    &target_token_ids,
                    &target_token_stride,
                    &output_token_ids,
                    &output_accepted_token_num,
                    &do_sample,
                    &batch_size,
                    &num_speculative_tokens,
                    &target_vocab_size,
                    &draft_probs_point_mass,
                    &target_probs_point_mass,
                    &rejected_pad_token_id};

    DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
        auto kernel = rejection_sampling_kernel<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO, VEC_SIZE, false, DType, IdType>;
        FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
    });

    return cudaSuccess;
}

#define INSTANTIATE_REJECTION_SAMPLING(DType, IdType)                                                                  \
    template cudaError_t invokeRejectionSampling(DType*       draft_probs,                                             \
                                                 IdType*      draft_token_ids,                                         \
                                                 DType*       uniform_samples,                                         \
                                                 DType*       target_probs,                                            \
                                                 IdType*      target_token_ids,                                        \
                                                 int          target_token_stride,                                     \
                                                 IdType*      output_token_ids,                                        \
                                                 IdType*      output_accepted_token_num,                               \
                                                 bool*        do_sample,                                               \
                                                 int          batch_size,                                              \
                                                 int          num_speculative_tokens,                                  \
                                                 int          target_vocab_size,                                       \
                                                 cudaStream_t stream,                                                  \
                                                 bool         draft_probs_point_mass,                                  \
                                                 bool         target_probs_point_mass,                                 \
                                                 IdType       rejected_pad_token_id);

INSTANTIATE_REJECTION_SAMPLING(float, int);
}  // namespace rtp_llm
