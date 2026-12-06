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

// Fill a probability vector slice starting at base_token_id: a one-hot at
// point_token_id. Point-mass rows carry no materialized distribution — draft
// proposals (dspark) and greedy top_k==1 target verify rows alike — so the
// slice is synthesized instead of loaded, bit-identical to the one-hot matrix.
template<uint32_t VEC_SIZE, typename VecT, typename IdType>
__device__ __forceinline__ void synthesizePointMassProbVec(VecT& p_vec, IdType draft_id, uint32_t base_token_id) {
    using ElemT = std::remove_reference_t<decltype(p_vec[0])>;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        p_vec[j] = base_token_id + j == static_cast<uint32_t>(draft_id) ? ElemT(1) : ElemT(0);
    }
}

// Post-rejection finalization folded into the kernel (the SpeculativeSampler
// force-accept override + the -1 -> 0 padding reset). A forced row receives
// every valid draft token plus its target bonus token. With full valid lengths
// these are exactly the values the legacy eager torch::where chain wrote; every row then
// has its -1 padding reset to 0, matching the legacy
// index_put_(output == -1, 0). The override runs before the reset so the final
// bytes are identical to the legacy op order even under a hypothetical -1
// draft token. Called by thread 0 of a row block only after that row's
// rejection outputs are complete (on both kernel exit paths).
template<typename IdType>
__device__ __forceinline__ void finalizeSpecAcceptRow(IdType*       output_token_ids,
                                                      IdType*       output_accepted_token_num,
                                                      const IdType* draft_token_ids,
                                                      const IdType* target_token_ids,
                                                      int           target_token_stride,
                                                      const bool*   force_mask,
                                                      int           row_idx,
                                                      int           num_speculative_tokens,
                                                      int           valid_length) {
    const int row_width = num_speculative_tokens + 1;
    if (force_mask != nullptr && force_mask[row_idx]) {
        for (int i = 0; i < valid_length; ++i) {
            output_token_ids[row_idx * row_width + i] = draft_token_ids[row_idx * num_speculative_tokens + i];
        }
        // Bonus token: last column of the target slot after the valid prefix.
        output_token_ids[row_idx * row_width + valid_length] =
            target_token_ids[(row_idx * row_width + valid_length) * target_token_stride + target_token_stride - 1];
        output_accepted_token_num[row_idx] = valid_length + 1;
        for (int i = valid_length + 1; i < row_width; ++i) {
            output_token_ids[row_idx * row_width + i] = IdType(-1);
        }
    }
    for (int i = 0; i < row_width; ++i) {
        if (output_token_ids[row_idx * row_width + i] == static_cast<IdType>(-1)) {
            output_token_ids[row_idx * row_width + i] = IdType(0);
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
__global__ void rejection_sampling_kernel(DType*         draft_probs,
                                          IdType*        draft_token_ids,
                                          DType*         uniform_samples,
                                          DType*         target_probs,
                                          IdType*        target_token_ids,
                                          int            target_token_stride,
                                          IdType*        output_token_ids,
                                          IdType*        output_accepted_token_num,
                                          bool*          do_sample,
                                          int            batch_size,
                                          int            num_speculative_tokens,
                                          int            target_vocab_size,
                                          bool           draft_probs_point_mass,
                                          bool           target_probs_point_mass,
                                          const bool*    force_mask,
                                          bool           finalize_outputs,
                                          const int32_t* valid_draft_lengths,
                                          const IdType*  target_candidate_ids,
                                          const DType*   accept_target_probs,
                                          const DType*   accept_draft_probs,
                                          int32_t*       output_verified_draft_lengths) {
    const uint32_t bx = blockIdx.x, tx = threadIdx.x;
    const uint32_t row_idx = bx;

    extern __shared__ __align__(alignof(SamplingTempStorage<DType, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t       smem_sampling[];
    auto&             temp_storage =
        reinterpret_cast<SamplingTempStorage<DType, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

    if (row_idx >= batch_size) {
        return;
    }
    // The planner emits valid lengths; clamp at the device boundary so a bad
    // caller cannot turn a length into an out-of-bounds probability/token read.
    const int valid_length = valid_draft_lengths == nullptr ?
                                 num_speculative_tokens :
                                 max(0, min(valid_draft_lengths[row_idx], num_speculative_tokens));

    // Accept loop is serial — only thread 0 performs it and broadcasts results via shared memory.
    __shared__ int  s_pos;
    __shared__ bool s_skip_residual_sampling;

    if (tx == 0) {
        if (output_verified_draft_lengths) {
            output_verified_draft_lengths[row_idx] = valid_length;
        }
        bool direct_target_fallback = false;
        int        pos        = valid_length;
        const bool stochastic = do_sample[row_idx];
        for (int i = 0; i < valid_length; ++i) {
            IdType draft_id  = draft_token_ids[row_idx * num_speculative_tokens + i];
            IdType target_id = target_token_ids[(row_idx * (num_speculative_tokens + 1) + i) * target_token_stride
                                                + target_token_stride - 1];

            bool same_token = target_id == draft_id;
            bool accept     = false;
            if (target_probs_point_mass || !stochastic) {
                accept = same_token;
            } else {
                float q = target_candidate_ids ?
                              accept_target_probs[row_idx * num_speculative_tokens + i] :
                              target_probs[(row_idx * (num_speculative_tokens + 1) + i) * target_vocab_size + draft_id];
                float p = target_candidate_ids ?
                              accept_draft_probs[row_idx * num_speculative_tokens + i] :
                          draft_probs_point_mass ?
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
                        output_token_ids[row_idx * (num_speculative_tokens + 1) + p] = -1;
                    }
                    direct_target_fallback = true;
                }
                break;
            }
        }

        output_accepted_token_num[row_idx] = pos + 1;

        if (pos == valid_length) {
            IdType bonus_token_id =
                target_token_ids[(row_idx * (num_speculative_tokens + 1) + pos) * target_token_stride
                                 + target_token_stride - 1];
            output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = bonus_token_id;
            for (int p = pos + 1; p < num_speculative_tokens + 1; ++p) {
                output_token_ids[row_idx * (num_speculative_tokens + 1) + p] = -1;
            }
        }

        s_pos                    = pos;
        s_skip_residual_sampling = direct_target_fallback || pos == valid_length;
        if (finalize_outputs && s_skip_residual_sampling) {
            // This row's rejection outputs are final; fold the caller's
            // post-rejection finalization (force override + -1 -> 0 reset).
            finalizeSpecAcceptRow(output_token_ids,
                                  output_accepted_token_num,
                                  draft_token_ids,
                                  target_token_ids,
                                  target_token_stride,
                                  force_mask,
                                  static_cast<int>(row_idx),
                                  num_speculative_tokens,
                                  valid_length);
        }
    }
    __syncthreads();

    if (s_skip_residual_sampling) {
        return;
    }
    int pos = s_pos;

    // Residual target token at the rejected position: the greedy verify row's
    // chosen token (last column of target_token_ids). A point-mass target
    // distribution is the one-hot here, so the residual relu(q - p) is
    // synthesized from this id instead of loading target_probs.
    const IdType residual_target_id =
        target_probs_point_mass ? target_token_ids[(row_idx * (num_speculative_tokens + 1) + pos) * target_token_stride
                                                   + target_token_stride - 1] :
                                  IdType(0);

    // sample from relu(target_probs - draft_probs)
    DType                              sum_relu_q_minus_p(0);
    flashinfer::vec_t<DType, VEC_SIZE> q_vec, p_vec;
    DType                              relu_q_minus_p[VEC_SIZE];
    for (uint32_t i = 0; i < flashinfer::ceil_div(target_vocab_size, BLOCK_THREADS * VEC_SIZE); ++i) {
        q_vec.fill(DType(0));
        p_vec.fill(DType(0));
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < target_vocab_size) {
            if (target_probs_point_mass) {
                synthesizePointMassProbVec<VEC_SIZE>(q_vec, residual_target_id, (i * BLOCK_THREADS + tx) * VEC_SIZE);
            } else {
                q_vec.load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * target_vocab_size
                           + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            }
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
    // Bounded seeded sampling addresses acceptance by absolute position. Using
    // pos+1 here would reuse this residual draw for the next round's first
    // acceptance test, after the residual token has entered its history.
    // The last column is never an acceptance slot and owns a separate domain.
    // Preserve the historical uniform layout for unbounded callers.
    const int residual_uniform_index =
        valid_draft_lengths ? num_speculative_tokens : min(pos + 1, num_speculative_tokens);
    DType u = uniform_samples[row_idx * (num_speculative_tokens + 1) + residual_uniform_index] * sum_relu_q_minus_p;

    DType aggregate_relu_q_minus_p(0);
    for (uint32_t i = 0; i < flashinfer::ceil_div(target_vocab_size, BLOCK_THREADS * VEC_SIZE); ++i) {
        q_vec.fill(DType(0));
        p_vec.fill(DType(0));
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < target_vocab_size) {
            if (target_probs_point_mass) {
                synthesizePointMassProbVec<VEC_SIZE>(q_vec, residual_target_id, (i * BLOCK_THREADS + tx) * VEC_SIZE);
            } else {
                q_vec.load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * target_vocab_size
                           + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            }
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
        const int sampled_id = temp_storage.sampled_id;
        output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] =
            target_candidate_ids ?
                target_candidate_ids[(row_idx * (num_speculative_tokens + 1) + pos) * target_vocab_size + sampled_id] :
                sampled_id;
        // pad remaining tokens with -1
        for (int p = pos + 1; p < num_speculative_tokens + 1; ++p) {
            output_token_ids[row_idx * (num_speculative_tokens + 1) + p] = -1;
        }
        if (finalize_outputs) {
            // This row's rejection outputs are final; fold the caller's
            // post-rejection finalization (force override + -1 -> 0 reset).
            finalizeSpecAcceptRow(output_token_ids,
                                  output_accepted_token_num,
                                  draft_token_ids,
                                  target_token_ids,
                                  target_token_stride,
                                  force_mask,
                                  static_cast<int>(row_idx),
                                  num_speculative_tokens,
                                  valid_length);
        }
    }
}

// Align draft probabilities to target candidates without a full-vocabulary
// scatter. Each block owns one draft/verify row and builds a shared hash table
// for the draft candidate IDs. Missing IDs have probability zero.
//
// Every table entry packs a 16-bit fingerprint of the draft candidate ID with
// the candidate's position inside the compact row:
//     entry = (fingerprint << 16) | index        (empty slot = -1)
// The probe loops therefore compare fingerprints in shared memory only. The
// candidate ID array is read once per fingerprint match, only to confirm the
// match exactly and to fetch the probability; a miss - the common case, because
// draft and target candidates only partially overlap - never reads it. Indices
// stay below compact_width <= 4096 < 2^16, so a live entry can never spell the
// all-ones empty marker.
//
// The hash function and the probe rule are unchanged, so which slot an ID lands
// in and which duplicate wins are identical to the index-only table this
// replaces. The launcher may grow the table capacity (quarter-load instead of
// half-load), which shortens probe runs but cannot change any result.
__global__ void remap_draft_topk_kernel(const int32_t* __restrict__ draft_candidate_ids,
                                        const float* __restrict__ draft_probs,
                                        const int32_t* __restrict__ draft_token_ids,
                                        const int32_t* __restrict__ target_candidate_ids,
                                        const float* __restrict__ target_probs,
                                        float* __restrict__ aligned_draft_probs,
                                        float* __restrict__ accept_target_probs,
                                        float* __restrict__ accept_draft_probs,
                                        int num_speculative_tokens,
                                        int compact_width,
                                        int draft_compact_width,
                                        int draft_prob_width,
                                        int table_size) {
    constexpr unsigned kFingerprintShift = 16;
    constexpr unsigned kIndexMask        = (1u << kFingerprintShift) - 1u;
    constexpr int      kEmpty            = -1;

    const int             row        = blockIdx.x;
    const int             target_row = row + row / num_speculative_tokens;
    const int             sampled_id = draft_token_ids[row];
    const unsigned        table_mask = static_cast<unsigned>(table_size - 1);
    const int32_t*        target_ids = target_candidate_ids + target_row * compact_width;
    const float*          target_q   = target_probs + target_row * compact_width;
    float*                aligned_p  = aligned_draft_probs + row * compact_width;
    // The draft may run a narrower candidate cap than the target: every draft
    // lookup/stride below uses the draft width, while the aligned output keeps the
    // target width (a target candidate outside the draft cap simply gets 0, i.e.
    // q = 0 there, which is exactly what the residual expects).
    const bool            compact    = draft_candidate_ids != nullptr;
    const int32_t*        draft_ids  = compact ? draft_candidate_ids + row * draft_compact_width : nullptr;
    const float*          draft_p    = compact ? draft_probs + row * draft_compact_width : nullptr;
    extern __shared__ int table[];
    if (threadIdx.x == 0) {
        accept_target_probs[row] = 0.0f;
        accept_draft_probs[row]  = draft_candidate_ids || sampled_id < 0 || sampled_id >= draft_prob_width ?
                                       0.0f :
                                       draft_probs[row * draft_prob_width + sampled_id];
    }
    if (compact) {
        for (int i = threadIdx.x; i < table_size; i += blockDim.x) {
            table[i] = kEmpty;
        }
    }
    // Also orders the accept_* initialisation above before the lookups below, so
    // the sampled-token write in the lookup loop cannot be overwritten by it.
    __syncthreads();
    if (compact) {
        for (int i = threadIdx.x; i < draft_compact_width; i += blockDim.x) {
            const int      id    = draft_ids[i];
            const unsigned hash  = static_cast<unsigned>(id) * 2654435761u;
            const unsigned fp    = hash >> kFingerprintShift;
            const unsigned entry = (fp << kFingerprintShift) | static_cast<unsigned>(i);
            if (id == sampled_id) {
                accept_draft_probs[row] = draft_p[i];
            }
            unsigned slot = hash & table_mask;
            while (true) {
                const int old = atomicCAS(&table[slot], kEmpty, static_cast<int>(entry));
                if (old == kEmpty) {
                    break;
                }
                if ((static_cast<unsigned>(old) >> kFingerprintShift) == fp
                    && draft_ids[static_cast<unsigned>(old) & kIndexMask] == id) {
                    // Duplicate ID already present: keep the first insertion, as before.
                    break;
                }
                slot = (slot + 1) & table_mask;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < compact_width; i += blockDim.x) {
        const int id    = target_ids[i];
        float     value = 0.0f;
        if (compact) {
            const unsigned hash = static_cast<unsigned>(id) * 2654435761u;
            const unsigned fp   = hash >> kFingerprintShift;
            unsigned       slot = hash & table_mask;
            while (true) {
                const unsigned cur = static_cast<unsigned>(table[slot]);
                if (cur == static_cast<unsigned>(kEmpty)) {
                    break;
                }
                if ((cur >> kFingerprintShift) == fp) {
                    const unsigned j = cur & kIndexMask;
                    if (draft_ids[j] == id) {
                        value = draft_p[j];
                        break;
                    }
                }
                slot = (slot + 1) & table_mask;
            }
        } else if (id >= 0 && id < draft_prob_width) {
            value = draft_probs[row * draft_prob_width + id];
        }
        aligned_p[i] = value;
        if (id == sampled_id) {
            accept_target_probs[row] = target_q[i];
        }
    }
}

namespace {

// Largest dynamic shared memory the remap table may request. The half-load
// table (2 slots per candidate) is the historical size; the quarter-load table
// (4 slots per candidate) halves the unsuccessful probe length, which is what
// production ID distributions - candidates spread over the whole vocabulary, so
// misses walk the table - actually pay for. On the widest compact row
// (4096 candidates -> 16384 slots = 64 KiB) the quarter-load table exceeds the
// 48 KiB default, so raise the attribute once per device and cache the answer;
// every failure path keeps the half-load table.
size_t remapTableSharedMemoryLimit() {
    constexpr size_t kDefaultLimit = 48 * 1024;
    constexpr size_t kWantedLimit  = 64 * 1024;
    constexpr int    kMaxDevices   = 16;

    static thread_local size_t cached[kMaxDevices];  // zero == not probed yet

    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
        (void)cudaGetLastError();
        return kDefaultLimit;
    }
    if (cached[device] != 0) {
        return cached[device];
    }
    size_t limit     = kDefaultLimit;
    int    optin_kib = 0;
    if (cudaDeviceGetAttribute(&optin_kib, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess
        && optin_kib >= static_cast<int>(kWantedLimit)
        && cudaFuncSetAttribute(
               remap_draft_topk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kWantedLimit))
               == cudaSuccess) {
        limit = kWantedLimit;
    } else {
        (void)cudaGetLastError();  // drop the sticky error, keep the default limit
    }
    cached[device] = limit;
    return limit;
}

}  // namespace

cudaError_t invokeRemapDraftTopk(const int32_t* draft_candidate_ids,
                                 const float*   draft_probs,
                                 const int32_t* draft_token_ids,
                                 const int32_t* target_candidate_ids,
                                 const float*   target_probs,
                                 float*         aligned_draft_probs,
                                 float*         accept_target_probs,
                                 float*         accept_draft_probs,
                                 int            batch_size,
                                 int            num_speculative_tokens,
                                 int            compact_width,
                                 int            draft_compact_width,
                                 int            draft_prob_width,
                                 cudaStream_t   stream) {
    if (batch_size == 0 || num_speculative_tokens == 0) {
        return cudaSuccess;
    }
    // The hash table holds the *draft* candidates (the target ids are only looked
    // up in it), so it is sized from the draft width. With a mixed-width batch the
    // draft width is the smaller one, which keeps the shared-memory footprint proportional to draft support.
    const int table_width = draft_candidate_ids ? draft_compact_width : compact_width;
    int       half_table  = 1;
    while (half_table < 2 * table_width) {
        half_table *= 2;
    }
    if (half_table > 8192) {
        return cudaErrorInvalidValue;
    }
    // half_table <= 8192 <=> table_width <= 4096 < 2^16: the kernel packs the
    // candidate index into the low 16 bits of every hash-table slot.
    int table_size = half_table;
    if (draft_candidate_ids) {
        const int quarter_table = half_table * 2;
        const size_t bytes         = static_cast<size_t>(quarter_table) * sizeof(int);
        // K<=2048 needs no opt-in or device query; only K4096 may exceed 48 KiB.
        if (bytes <= 48 * 1024 || bytes <= remapTableSharedMemoryLimit()) {
            table_size = quarter_table;
        }
    }
    // One block per draft row means a single wave on the served topology, so the
    // per-block latency is the kernel time: more warps per block is what hides it.
    const int threads = compact_width >= 1024 ? 1024 : 256;
    remap_draft_topk_kernel<<<batch_size * num_speculative_tokens,
                              threads,
                              draft_candidate_ids ? table_size * sizeof(int) : 0,
                              stream>>>(draft_candidate_ids,
                                        draft_probs,
                                        draft_token_ids,
                                        target_candidate_ids,
                                        target_probs,
                                        aligned_draft_probs,
                                        accept_target_probs,
                                        accept_draft_probs,
                                        num_speculative_tokens,
                                        compact_width,
                                        draft_compact_width,
                                        draft_prob_width,
                                        table_size);
    return cudaGetLastError();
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

template<typename IdType>
__global__ void replace_rejected_pad_kernel(IdType* __restrict__ output_token_ids,
                                            int                  total_elements,
                                            IdType               rejected_pad_token_id) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < total_elements && output_token_ids[idx] == static_cast<IdType>(-1)) {
        output_token_ids[idx] = rejected_pad_token_id;
    }
}

template<typename DType, typename IdType>
cudaError_t invokeRejectionSampling(DType*         draft_probs,
                                    IdType*        draft_token_ids,
                                    DType*         uniform_samples,
                                    DType*         target_probs,
                                    IdType*        target_token_ids,
                                    int            target_token_stride,
                                    IdType*        output_token_ids,
                                    IdType*        output_accepted_token_num,
                                    bool*          do_sample,
                                    int            batch_size,
                                    int            num_speculative_tokens,
                                    int            target_vocab_size,
                                    cudaStream_t   stream,
                                    bool           draft_probs_point_mass,
                                    bool           target_probs_point_mass,
                                    const bool*    force_mask,
                                    bool           finalize_outputs,
                                    const int32_t* valid_draft_lengths,
                                    const IdType*  target_candidate_ids,
                                    const DType*   accept_target_probs,
                                    const DType*   accept_draft_probs,
                                    int32_t*       output_verified_draft_lengths,
                                    IdType         rejected_pad_token_id) {
    if (batch_size == 0) {
        return cudaSuccess;
    }

    // Use the lightweight 1-thread-per-row point-mass kernel only when none of
    // the extended rejection_sampling_kernel features (force mask, bounded
    // lengths, compact candidates, verified lengths — including CUDA graph
    // capture in SpeculativeSampler::prepareRejectionGraphs) are requested.
    if (target_probs_point_mass && force_mask == nullptr && valid_draft_lengths == nullptr
        && target_candidate_ids == nullptr && output_verified_draft_lengths == nullptr) {
        constexpr int kPointMassThreads = 256;
        const int     num_blocks        = (batch_size + kPointMassThreads - 1) / kPointMassThreads;
        const IdType  pad_token_id      = finalize_outputs ? static_cast<IdType>(0) : rejected_pad_token_id;
        rejection_sampling_point_mass_kernel<IdType><<<num_blocks, kPointMassThreads, 0, stream>>>(
            draft_token_ids,
            target_token_ids,
            target_token_stride,
            output_token_ids,
            output_accepted_token_num,
            batch_size,
            num_speculative_tokens,
            pad_token_id);
        return cudaGetLastError();
    }

    constexpr uint32_t BLOCK_THREADS = 1024;
    const uint32_t     vec_size      = target_vocab_size > 0 ?
                                           std::gcd(16 / sizeof(DType), static_cast<size_t>(target_vocab_size)) :
                                           static_cast<uint32_t>(16 / sizeof(DType));

    const uint32_t smem_size = sizeof(SamplingTempStorage<DType, BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
    dim3           nblks(batch_size);
    dim3           nthrs(BLOCK_THREADS);

    bool effective_finalize =
        finalize_outputs || (force_mask == nullptr && rejected_pad_token_id == static_cast<IdType>(0));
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
                    &force_mask,
                    &effective_finalize,
                    &valid_draft_lengths,
                    &target_candidate_ids,
                    &accept_target_probs,
                    &accept_draft_probs,
                    &output_verified_draft_lengths};

    DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
        auto kernel = rejection_sampling_kernel<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO, VEC_SIZE, false, DType, IdType>;
        FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
    });

    if (!effective_finalize && rejected_pad_token_id != static_cast<IdType>(-1)) {
        const int     total_elements = batch_size * (num_speculative_tokens + 1);
        constexpr int kPadThreads    = 256;
        const int     num_blocks     = (total_elements + kPadThreads - 1) / kPadThreads;
        replace_rejected_pad_kernel<IdType><<<num_blocks, kPadThreads, 0, stream>>>(
            output_token_ids, total_elements, rejected_pad_token_id);
        return cudaGetLastError();
    }

    return cudaSuccess;
}

#define INSTANTIATE_REJECTION_SAMPLING(DType, IdType)                                                                  \
    template cudaError_t invokeRejectionSampling(DType*         draft_probs,                                           \
                                                 IdType*        draft_token_ids,                                       \
                                                 DType*         uniform_samples,                                       \
                                                 DType*         target_probs,                                          \
                                                 IdType*        target_token_ids,                                      \
                                                 int            target_token_stride,                                   \
                                                 IdType*        output_token_ids,                                      \
                                                 IdType*        output_accepted_token_num,                             \
                                                 bool*          do_sample,                                             \
                                                 int            batch_size,                                            \
                                                 int            num_speculative_tokens,                                \
                                                 int            target_vocab_size,                                     \
                                                 cudaStream_t   stream,                                                \
                                                 bool           draft_probs_point_mass,                                \
                                                 bool           target_probs_point_mass,                               \
                                                 const bool*    force_mask,                                            \
                                                 bool           finalize_outputs,                                      \
                                                 const int32_t* valid_draft_lengths,                                   \
                                                 const IdType*  target_candidate_ids,                                  \
                                                 const DType*   accept_target_probs,                                   \
                                                 const DType*   accept_draft_probs,                                    \
                                                 int32_t*       output_verified_draft_lengths,                         \
                                                 IdType         rejected_pad_token_id);

INSTANTIATE_REJECTION_SAMPLING(float, int);
}  // namespace rtp_llm
