/*
 * Copyright (c) 2019-2024, NVIDIA CORPORATION.  All rights reserved.
 * Copyright (c) 2021, NAVER Corp.  Authored by CLOVA.
 * Copyright contributors to the vLLM project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "rtp_llm/models_py/bindings/cuda/cuda_type_utils.cuh"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "no_aux_tc_kernels.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace cg = cooperative_groups;

namespace rtp_llm {
constexpr unsigned FULL_WARP_MASK      = 0xffffffff;
constexpr int32_t  WARP_SIZE           = 32;
constexpr int32_t  BLOCK_SIZE          = 512;
constexpr int32_t  NUM_WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;

namespace warp_topk {

template<int size, typename T>
__host__ __device__ constexpr T round_up_to_multiple_of(T len) {
    if (len == 0) {
        return 0;
    }
    return ((len - 1) / size + 1) * size;
}

template<typename T>
constexpr __host__ __device__ bool isPowerOf2(T v) {
    return (v && !(v & (v - 1)));
}

template<bool greater, typename T>
__forceinline__ __device__ bool is_better_than(T val, T baseline) {
    return (val > baseline && greater) || (val < baseline && !greater);
}

template<bool greater, typename T, typename idxT>
__forceinline__ __device__ bool is_better_than(T val, T baseline, idxT index, idxT baseline_index) {
    bool res = (val > baseline && greater) || (val < baseline && !greater);
    if (val == baseline) {
        res = (index < baseline_index && greater) || (index < baseline_index && !greater);
    }
    return res;
}

template<typename T, typename idxT>
int calc_smem_size_for_block_wide(int num_of_warp, int64_t k) {
    int64_t cache_topk = (sizeof(T) + sizeof(idxT)) * num_of_warp * k;
    int64_t n          = std::max<int>(num_of_warp / 2 * k, num_of_warp * WARP_SIZE);
    return max(cache_topk, round_up_to_multiple_of<256>(n * sizeof(T)) + n * sizeof(idxT));
}

template<int size, bool ascending, bool reverse, typename T, typename idxT, bool is_stable>
struct BitonicMerge {
    // input should be a bitonic sequence, and sort it to be a monotonic sequence
    __device__ static void merge(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
        static_assert(isPowerOf2(size));
        static_assert(size >= 2 * WARP_SIZE);
        constexpr int arr_len = size / WARP_SIZE;

        constexpr int stride = arr_len / 2;
        for (int i = 0; i < stride; ++i) {
            int const other_i   = i + stride;
            T&        val       = val_arr[i];
            T&        other_val = val_arr[other_i];
            bool      is_better;
            if constexpr (is_stable) {
                is_better = is_better_than<ascending>(val, other_val, idx_arr[i], idx_arr[other_i]);
            } else {
                is_better = is_better_than<ascending>(val, other_val);
            }

            if (is_better) {
                T tmp     = val;
                val       = other_val;
                other_val = tmp;

                idxT tmp2        = idx_arr[i];
                idx_arr[i]       = idx_arr[other_i];
                idx_arr[other_i] = tmp2;
            }
        }

        BitonicMerge<size / 2, ascending, reverse, T, idxT, is_stable>::merge(val_arr, idx_arr);
        BitonicMerge<size / 2, ascending, reverse, T, idxT, is_stable>::merge(val_arr + arr_len / 2,
                                                                              idx_arr + arr_len / 2);
    }
};

template<int size, bool ascending, typename T, typename idxT, bool is_stable>
struct BitonicSort {
    __device__ static void sort(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
        static_assert(isPowerOf2(size));
        static_assert(size >= 2 * WARP_SIZE);
        constexpr int arr_len = size / WARP_SIZE;

        BitonicSort<size / 2, true, T, idxT, is_stable>::sort(val_arr, idx_arr);
        BitonicSort<size / 2, false, T, idxT, is_stable>::sort(val_arr + arr_len / 2, idx_arr + arr_len / 2);
        BitonicMerge<size, ascending, ascending, T, idxT, is_stable>::merge(val_arr, idx_arr);
    }
};

template<bool ascending, typename T, typename idxT, bool is_stable>
struct BitonicSort<32, ascending, T, idxT, is_stable> {
    __device__ static void sort(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
        int const lane = threadIdx.x % WARP_SIZE;

        // ascending doesn't matter before merging since all we need is a bitonic sequence
        for (int stage = 0; stage < 4; ++stage) {
            for (int stride = (1 << stage); stride > 0; stride /= 2) {
                bool reverse   = (lane >> stage) & 2;
                bool is_second = lane & stride;

                T    other     = __shfl_xor_sync(FULL_WARP_MASK, *val_arr, stride);
                idxT other_idx = __shfl_xor_sync(FULL_WARP_MASK, *idx_arr, stride);

                bool is_better;
                if constexpr (is_stable) {
                    if constexpr (ascending) {
                        is_better = ((*val_arr > other) || ((*val_arr == other) && (*idx_arr < other_idx)))
                                    != (reverse != is_second);
                    } else {
                        is_better = ((*val_arr > other) || ((*val_arr == other) && (*idx_arr > other_idx)))
                                    != (reverse != is_second);
                    }
                } else {
                    // is_better = (*val_arr != other) && is_better_than(*val_arr, other, (reverse == is_second));
                    is_better = (*val_arr != other && (*val_arr > other) != (reverse != is_second));
                }
                if (is_better) {
                    *val_arr = other;
                    *idx_arr = other_idx;
                }
            }
        }

        BitonicMerge<32, ascending, ascending, T, idxT, is_stable>::merge(val_arr, idx_arr);
    }
};

template<bool ascending, bool reverse, typename T, typename idxT, bool is_stable>
struct BitonicMerge<32, ascending, reverse, T, idxT, is_stable> {
    __device__ static void merge(T* __restrict__ val_arr, idxT* __restrict__ idx_arr) {
        int const lane = threadIdx.x % WARP_SIZE;
        for (int stride = WARP_SIZE / 2; stride > 0; stride /= 2) {
            bool  is_second = lane & stride;
            T&    val       = *val_arr;
            T     other     = __shfl_xor_sync(FULL_WARP_MASK, val, stride);
            idxT& idx       = *idx_arr;
            idxT  other_idx = __shfl_xor_sync(FULL_WARP_MASK, idx, stride);

            bool is_better;
            if constexpr (is_stable) {
                if constexpr (ascending) {
                    is_better = ((*val_arr > other) || ((*val_arr == other) && (*idx_arr < other_idx)))
                                == (reverse != is_second);  // for min
                } else {
                    is_better = ((*val_arr > other) || ((*val_arr == other) && (*idx_arr > other_idx)))
                                == (reverse != is_second);  // for max
                }
            } else {
                // is_better = (val != other) && (is_better_than(val, other, (reverse != is_second)));
                is_better = (val != other && ((val > other) == (ascending != is_second)));
            }

            if (is_better) {
                val = other;
                idx = other_idx;
            }
        }
    }
};

template<int capacity, bool greater, typename T, typename idxT, bool is_stable>
class WarpSort {
public:
    __device__ WarpSort(idxT k, T dummy): lane_(threadIdx.x % WARP_SIZE), k_(k), dummy_(dummy) {
        static_assert(capacity >= WARP_SIZE && isPowerOf2(capacity));

        for (int i = 0; i < max_arr_len_; ++i) {
            val_arr_[i] = dummy_;
            idx_arr_[i] = 0;
        }
    }

    // load and merge k sorted values
    __device__ void load_sorted(T const* __restrict__ in, idxT const* __restrict__ in_idx, idxT start) {
        idxT idx = start + WARP_SIZE - 1 - lane_;
        for (int i = max_arr_len_ - 1; i >= 0; --i, idx += WARP_SIZE) {
            if (idx < start + k_) {
                T    t = in[idx];
                bool is_better;
                if constexpr (is_stable) {
                    is_better = is_better_than<greater>(t, val_arr_[i], in_idx[idx], idx_arr_[i]);
                } else {
                    is_better = is_better_than<greater>(t, val_arr_[i]);
                }
                if (is_better) {
                    val_arr_[i] = t;
                    idx_arr_[i] = in_idx[idx];
                }
            }
        }

        BitonicMerge<capacity, greater, !greater, T, idxT, is_stable>::merge(val_arr_, idx_arr_);
    }

    __device__ void dump(T* __restrict__ out, idxT* __restrict__ out_idx) const {
        for (int i = 0; i < max_arr_len_; ++i) {
            idxT out_i = i * WARP_SIZE + lane_;
            if (out_i < k_) {
                out[out_i]     = val_arr_[i];
                out_idx[out_i] = idx_arr_[i];
            }
        }
    }

    __device__ void dumpIdx(idxT* __restrict__ out_idx) const {
        for (int i = 0; i < max_arr_len_; ++i) {
            idxT out_i = i * WARP_SIZE + lane_;
            if (out_i < k_) {
                out_idx[out_i] = idx_arr_[i];
            }
        }
    }

protected:
    static constexpr int max_arr_len_ = capacity / WARP_SIZE;

    T    val_arr_[max_arr_len_];
    idxT idx_arr_[max_arr_len_];

    int const  lane_;
    idxT const k_;
    T const    dummy_;

};  // end class WarpSort

template<int capacity, bool greater, typename T, typename idxT, bool is_stable>
class WarpSelect: public WarpSort<capacity, greater, T, idxT, is_stable> {
public:
    __device__ WarpSelect(idxT k, T dummy):
        WarpSort<capacity, greater, T, idxT, is_stable>(k, dummy), k_th_(dummy), k_th_lane_((k - 1) % WARP_SIZE) {

        extern __shared__ char smem_buf[];  // extern __shared__ T smem_buf[];

        int const num_of_warp = blockDim.x / WARP_SIZE;
        int const warp_id     = threadIdx.x / WARP_SIZE;
        val_smem_             = reinterpret_cast<T*>(smem_buf);
        val_smem_ += warp_id * WARP_SIZE;
        idx_smem_ =
            reinterpret_cast<idxT*>(smem_buf + round_up_to_multiple_of<256>(num_of_warp * sizeof(T) * WARP_SIZE));
        idx_smem_ += warp_id * WARP_SIZE;
    }

    __device__ void add(T const* in, idxT start, idxT end) {
        idxT const end_for_fullwarp = round_up_to_multiple_of<WARP_SIZE>(end - start) + start;
        for (idxT i = start + lane_; i < end_for_fullwarp; i += WARP_SIZE) {
            T val = (i < end) ? in[i] : dummy_;
            add(val, i);
        }
    }

    __device__ void add(T val, idxT idx) {
        bool do_add;
        if constexpr (is_stable) {
            do_add = is_better_than<greater>(val, k_th_, idx, k_th_idx_);
        } else {
            do_add = is_better_than<greater>(val, k_th_);
        }

        uint32_t mask = __ballot_sync(FULL_WARP_MASK, do_add);
        if (mask == 0) {
            return;
        }

        int pos = smem_buf_len_ + __popc(mask & ((0x1u << lane_) - 1));
        if (do_add && pos < WARP_SIZE) {
            val_smem_[pos] = val;
            idx_smem_[pos] = idx;
            do_add         = false;
        }
        smem_buf_len_ += __popc(mask);
        if (smem_buf_len_ >= WARP_SIZE) {
            __syncwarp();
            merge_buf_(val_smem_[lane_], idx_smem_[lane_]);
            smem_buf_len_ -= WARP_SIZE;
        }
        if (do_add) {
            pos -= WARP_SIZE;
            val_smem_[pos] = val;
            idx_smem_[pos] = idx;
        }
        __syncwarp();
    }

    __device__ void done() {
        if (smem_buf_len_) {
            T    val = (lane_ < smem_buf_len_) ? val_smem_[lane_] : dummy_;
            idxT idx = (lane_ < smem_buf_len_) ? idx_smem_[lane_] : 0;
            merge_buf_(val, idx);
        }

        // after done(), smem is used for merging results among warps
        __syncthreads();
    }

private:
    __device__ void set_k_th_() {
        k_th_ = __shfl_sync(FULL_WARP_MASK, val_arr_[max_arr_len_ - 1], k_th_lane_);
        if constexpr (is_stable) {
            k_th_idx_ = __shfl_sync(FULL_WARP_MASK, idx_arr_[max_arr_len_ - 1], k_th_lane_);
        }
    }

    __device__ void merge_buf_(T val, idxT idx) {
        BitonicSort<WARP_SIZE, greater, T, idxT, is_stable>::sort(&val, &idx);

        T& old = val_arr_[max_arr_len_ - 1];

        bool is_better;
        if constexpr (is_stable) {
            is_better = is_better_than<greater>(val, old, idx, idx_arr_[max_arr_len_ - 1]);
        } else {
            is_better = is_better_than<greater>(val, old);
        }

        if (is_better) {
            old                        = val;
            idx_arr_[max_arr_len_ - 1] = idx;
        }

        BitonicMerge<capacity, greater, !greater, T, idxT, is_stable>::merge(val_arr_, idx_arr_);

        set_k_th_();
    }

    using WarpSort<capacity, greater, T, idxT, is_stable>::max_arr_len_;
    using WarpSort<capacity, greater, T, idxT, is_stable>::val_arr_;
    using WarpSort<capacity, greater, T, idxT, is_stable>::idx_arr_;
    using WarpSort<capacity, greater, T, idxT, is_stable>::lane_;
    using WarpSort<capacity, greater, T, idxT, is_stable>::k_;
    using WarpSort<capacity, greater, T, idxT, is_stable>::dummy_;

    T*    val_smem_;
    idxT* idx_smem_;
    int   smem_buf_len_ = 0;

    T         k_th_;
    idxT      k_th_idx_;
    int const k_th_lane_;
};  // end class WarpSelect
}  // namespace warp_topk

template<typename T>
__device__ void topk_with_k2(T*                               output,
                             T const*                         input,
                             cg::thread_block_tile<32> const& tile,
                             int32_t const                    lane_id,
                             int const                        num_experts_per_group) {
    // Get the top2 per thread
    T largest        = -INFINITY;
    T second_largest = -INFINITY;

    if (num_experts_per_group > WARP_SIZE) {
        for (int i = lane_id; i < num_experts_per_group; i += WARP_SIZE) {
            // Ignore invalid inputs so they cannot poison the group score reduction.
            if (!isfinite(cuda_cast<float, T>(input[i]))) {
                continue;
            }
            T value = input[i];
            if (value > largest) {
                second_largest = largest;
                largest        = value;
            } else if (value > second_largest) {
                second_largest = value;
            }
        }
    } else {
        for (int i = lane_id; i < num_experts_per_group; i += WARP_SIZE) {
            if (!isfinite(cuda_cast<float, T>(input[i]))) {
                continue;
            }
            largest = input[i];
        }
    }

    __syncwarp();  // Ensure all threads have valid data before reduction
    // Get the top2 warpwise
    T max1 = cg::reduce(tile, largest, cg::greater<T>());

    T    max2          = max1;
    bool equal_to_max1 = (max1 == largest);

    int count_max1 = __popc(__ballot_sync(FULL_WARP_MASK, equal_to_max1));

    if (count_max1 == 1) {
        largest = (largest == max1) ? second_largest : largest;
        max2    = cg::reduce(tile, largest, cg::greater<T>());
    }

    if (lane_id == 0) {
        *output = max1 + max2;
    }
}

template<typename T>
__global__ void topk_with_k2_kernel(T*            output,
                                    T*            input,
                                    int64_t const num_tokens,
                                    int64_t const num_cases,
                                    int64_t const n_group,
                                    int64_t const num_experts_per_group) {

    int32_t warp_id = threadIdx.x / WARP_SIZE;
    int32_t lane_id = threadIdx.x % WARP_SIZE;

    int32_t case_id = blockIdx.x * NUM_WARPS_PER_BLOCK + warp_id;
    if (case_id < num_cases) {
        input += case_id * num_experts_per_group;
        output += case_id;

        cg::thread_block          block = cg::this_thread_block();
        cg::thread_block_tile<32> tile  = cg::tiled_partition<32>(block);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
        asm volatile("griddepcontrol.wait;");
#endif
        topk_with_k2(output, input, tile, lane_id, num_experts_per_group);
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template<typename T, typename IdxT>
__global__ void group_idx_and_topk_idx_kernel(T*            scores,
                                              T const*      group_scores,
                                              T*            topk_values,
                                              IdxT*         topk_indices,
                                              T*            scores_with_bias,
                                              int64_t const num_tokens,
                                              int64_t const n_group,
                                              int64_t const topk_group,
                                              int64_t const topk,
                                              int64_t const num_experts,
                                              int64_t const num_experts_per_group,
                                              int           norm_node,
                                              double        routed_scaling_factor) {
    // TODO: norm_node

    int32_t warp_id = threadIdx.x / WARP_SIZE;
    int32_t lane_id = threadIdx.x % WARP_SIZE;
    int32_t case_id = blockIdx.x * NUM_WARPS_PER_BLOCK + warp_id;  // one per token
    scores_with_bias += case_id * num_experts;
    scores += case_id * num_experts;
    group_scores += case_id * n_group;
    topk_values += case_id * topk;
    topk_indices += case_id * topk;

    int32_t align_num_experts_per_group = warp_topk::round_up_to_multiple_of<WARP_SIZE>(num_experts_per_group);

    cg::thread_block          block = cg::this_thread_block();
    cg::thread_block_tile<32> tile  = cg::tiled_partition<32>(block);

    extern __shared__ char smem_buf[];  // NOTE: reuse the shared memory here to store the target topk idx
    int32_t*               s_topk_idx = reinterpret_cast<int32_t*>(smem_buf);
    T* s_topk_value                   = reinterpret_cast<T*>(s_topk_idx + NUM_WARPS_PER_BLOCK * topk) + warp_id * topk;
    s_topk_idx += warp_id * topk;

    T       value            = cuda::std::numeric_limits<T>::lowest();
    T       topk_group_value = cuda::std::numeric_limits<T>::lowest();
    int32_t num_equalto_topkth_group;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;");  // I think all prolog can be put before acqbulk because it's ptr arithmetic
#endif

    if (case_id < num_tokens) {
        // calculate group_idx
        int32_t target_num_min = WARP_SIZE - n_group + topk_group;
        if (lane_id < n_group
            && (isfinite(
                cuda_cast<float, T>(group_scores[lane_id]))))  // The check is necessary to avoid abnormal input
        {
            value = group_scores[lane_id];
        }

        int count_equal_to_top_value     = WARP_SIZE - n_group;
        int pre_count_equal_to_top_value = 0;
        // Use loop to find the largset top_group
        while (count_equal_to_top_value < target_num_min) {
            __syncwarp();  // Ensure all threads have valid data before reduction
            topk_group_value = cg::reduce(tile, value, cg::greater<T>());
            if (value == topk_group_value) {
                value = cuda::std::numeric_limits<T>::lowest();
            }
            pre_count_equal_to_top_value = count_equal_to_top_value;
            count_equal_to_top_value =
                __popc(__ballot_sync(FULL_WARP_MASK, (value == cuda::std::numeric_limits<T>::lowest())));
        }
        num_equalto_topkth_group = target_num_min - pre_count_equal_to_top_value;
    }
    __syncthreads();

    warp_topk::WarpSelect</*capability*/ WARP_SIZE, /*greater*/ true, T, int32_t, /* is_stable */ true> queue(
        (int32_t)topk, -INFINITY);

    int  count_equalto_topkth_group = 0;
    bool if_proceed_next_topk       = (topk_group_value != cuda::std::numeric_limits<T>::lowest());
    if (case_id < num_tokens && if_proceed_next_topk) {
        for (int i_group = 0; i_group < n_group; i_group++) {
            if ((group_scores[i_group] > topk_group_value)
                || ((group_scores[i_group] == topk_group_value)
                    && (count_equalto_topkth_group < num_equalto_topkth_group))) {
                int32_t offset = i_group * num_experts_per_group;
                for (int32_t i = lane_id; i < align_num_experts_per_group; i += WARP_SIZE) {
                    T candidates =
                        (i < num_experts_per_group) && isfinite(cuda_cast<float, T>(scores_with_bias[offset + i])) ?
                            scores_with_bias[offset + i] :
                            cuda::std::numeric_limits<T>::lowest();
                    queue.add(candidates, offset + i);
                }
                if (group_scores[i_group] == topk_group_value) {
                    count_equalto_topkth_group++;
                }
            }
        }
        queue.done();
        __syncwarp();
        // Get the topk_idx
        queue.dumpIdx(s_topk_idx);
        __syncwarp();
    }

    // Load the valid score value
    // Calculate the summation
    float topk_sum       = norm_node == 0 ? 1.0 : 1e-20;
    bool  has_non_finite = false;
    if (case_id < num_tokens && if_proceed_next_topk) {
        for (int i = lane_id; i < warp_topk::round_up_to_multiple_of<WARP_SIZE>(topk); i += WARP_SIZE) {
            T value = cuda_cast<T, float>(0.0f);
            if (i < topk) {
                value = scores[s_topk_idx[i]];
                if (!isfinite(cuda_cast<float, T>(value))) {
                    has_non_finite = true;
                    value          = cuda_cast<T, float>(0.0f);
                }
                s_topk_value[i] = value;
            }
            if (norm_node == 1) {
                topk_sum += reduce(tile, cuda_cast<float, T>(value), cg::plus<float>());
            }
        }
    }
    has_non_finite = __any_sync(FULL_WARP_MASK, has_non_finite ? 1 : 0) != 0;
    __syncthreads();

    if (case_id < num_tokens) {
        if (if_proceed_next_topk && !has_non_finite) {
            for (int i = lane_id; i < topk; i += WARP_SIZE) {
                float value     = cuda_cast<float, T>(s_topk_value[i]) / topk_sum * routed_scaling_factor;
                topk_indices[i] = s_topk_idx[i];
                topk_values[i]  = cuda_cast<T, float>(value);
            }
        } else {
            for (int i = lane_id; i < topk; i += WARP_SIZE) {
                topk_indices[i] = i;
                topk_values[i]  = cuda_cast<T, float>(1.0f / topk);
            }
        }
        // Use the first `topk` experts as a safe result when routing cannot proceed.
        //@TODO: check if this default strategy is acceptable. Might need to leave it as nan array.
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Single-group sigmoid router (<=896 experts, <=16 top-k).
// Fast path for the 896-expert / top-16 K3.1 tier: 1 warp per token (4 tokens
// per 128-thread CTA, 0 __syncthreads(), 40 regs/thread, 0 spills).
// Uses an exact pigeonhole threshold from a 32-element warp bitonic sort of
// per-lane maximums: any expert worse than the 16th lane-max cannot be in the
// top-16. Compacting the surviving candidates (typically 16..24 <= 32) takes
// one second 32-element warp bitonic sort (30 shuffles total); tokens with >32
// survivors (e.g. heavy ties) fall back to exact 16-iter warp argmax.
__device__ __forceinline__ void warp_bitonic_sort_32_desc(float& val, int32_t& idx, int32_t lane) {
#pragma unroll
    for (int32_t k = 2; k <= 32; k <<= 1) {
        bool const dir = ((lane & k) == 0);
#pragma unroll
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            float const   ov           = __shfl_xor_sync(FULL_WARP_MASK, val, j);
            int32_t const oi           = __shfl_xor_sync(FULL_WARP_MASK, idx, j);
            bool const    is_hi        = (lane & j) != 0;
            bool const    other_better = (ov > val) || (ov == val && oi < idx);
            bool const    self_better  = (val > ov) || (val == ov && idx < oi);
            bool const    swap         = (dir != is_hi) ? other_better : self_better;
            if (swap) {
                val = ov;
                idx = oi;
            }
        }
    }
}

template<typename IdxT>
__global__ __launch_bounds__(128) void fused_sigmoid_topk_896_16_kernel(
    float const* __restrict__ router_logits,
    float const* __restrict__ correction_bias,
    float* __restrict__       topk_values,
    IdxT* __restrict__        topk_indices,
    int64_t                   num_tokens,
    bool                      renormalize,
    float                     routed_scaling_factor) {
    constexpr int32_t kWarpsPerBlock = 4;
    constexpr int32_t kNumExperts    = 896;
    constexpr int32_t kSlots         = kNumExperts / WARP_SIZE;  // 28
    constexpr int32_t kTopK          = 16;

    int32_t const warp_id = threadIdx.x / WARP_SIZE;
    int32_t const lane_id = threadIdx.x % WARP_SIZE;
    int64_t const token   = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (token >= num_tokens) {
        return;
    }

    __shared__ float   s_sel[kWarpsPerBlock][kNumExperts];
    __shared__ float   s_cval[kWarpsPerBlock][WARP_SIZE];
    __shared__ int32_t s_cidx[kWarpsPerBlock][WARP_SIZE];

    float*       w_sel        = s_sel[warp_id];
    float const* token_logits = router_logits + token * kNumExperts;

    uint32_t valid_mask = 0u;
    float    lane_max   = -INFINITY;
    int32_t  lane_midx  = INT_MAX;

    // 7 batches of 4 coalesced 128B warp loads -> high memory ILP, 40 regs/thread.
#pragma unroll 1
    for (int32_t g = 0; g < kSlots; g += 4) {
        float const ls[4] = {token_logits[(g + 0) * WARP_SIZE + lane_id],
                             token_logits[(g + 1) * WARP_SIZE + lane_id],
                             token_logits[(g + 2) * WARP_SIZE + lane_id],
                             token_logits[(g + 3) * WARP_SIZE + lane_id]};
        float const bs[4] = {__ldg(correction_bias + (g + 0) * WARP_SIZE + lane_id),
                             __ldg(correction_bias + (g + 1) * WARP_SIZE + lane_id),
                             __ldg(correction_bias + (g + 2) * WARP_SIZE + lane_id),
                             __ldg(correction_bias + (g + 3) * WARP_SIZE + lane_id)};
#pragma unroll
        for (int32_t u_i = 0; u_i < 4; ++u_i) {
            int32_t const s  = g + u_i;
            int32_t const e  = s * WARP_SIZE + lane_id;
            bool const    ok = isfinite(ls[u_i]) && isfinite(bs[u_i]);
            float const   sf = ok ? ls[u_i] : 0.0f;
            // Match torch.sigmoid bit-for-bit to preserve top-k boundary ordering.
            float v  = ok ? (1.0f / (1.0f + expf(-sf)) + bs[u_i]) : -INFINITY;
            v        = (v == 0.0f) ? 0.0f : v;
            w_sel[e] = v;
            if (ok) {
                valid_mask |= (1u << s);
                if (v > lane_max || (v == lane_max && e < lane_midx)) {
                    lane_max  = v;
                    lane_midx = e;
                }
            }
        }
    }

    // Sort 32 lane-maximums descending; lane 15 is the exact pigeonhole lower bound.
    float   smax = lane_max;
    int32_t sidx = lane_midx;
    warp_bitonic_sort_32_desc(smax, sidx, lane_id);
    float const   thresh_val = __shfl_sync(FULL_WARP_MASK, smax, kTopK - 1);
    int32_t const thresh_idx = __shfl_sync(FULL_WARP_MASK, sidx, kTopK - 1);

    // Compact all valid experts >= (thresh_val, thresh_idx) in total order.
    int32_t total_cand = 0;
#pragma unroll 1
    for (int32_t s = 0; s < kSlots; ++s) {
        int32_t const  e    = s * WARP_SIZE + lane_id;
        float const    v    = w_sel[e];
        bool const     pass = ((valid_mask & (1u << s)) != 0u)
                              && (v > thresh_val || (v == thresh_val && e <= thresh_idx));
        uint32_t const mask = __ballot_sync(FULL_WARP_MASK, pass);
        if (mask != 0u) {
            int32_t const pos = total_cand + __popc(mask & ((1u << lane_id) - 1u));
            total_cand += __popc(mask);
            if (pass && pos < WARP_SIZE) {
                s_cval[warp_id][pos] = v;
                s_cidx[warp_id][pos] = e;
            }
            if (total_cand > WARP_SIZE) {
                break;
            }
        }
    }

    // Vacant slots (when <16 experts are finite) fall back to expert 0 to match
    // the legacy WarpSelect and Triton sigmoid_topk contract.
    int32_t my_win = 0;
    if (total_cand <= WARP_SIZE) {
        float   cv = (lane_id < total_cand) ? s_cval[warp_id][lane_id] : -INFINITY;
        int32_t ci = (lane_id < total_cand) ? s_cidx[warp_id][lane_id] : INT_MAX;
        warp_bitonic_sort_32_desc(cv, ci, lane_id);
        if (lane_id < kTopK) {
            my_win = (ci < kNumExperts) ? ci : 0;
        }
    } else {
        uint32_t active = valid_mask;
        float    lv     = lane_max;
        int32_t  li     = lane_midx;
#pragma unroll 1
        for (int32_t k = 0; k < kTopK; ++k) {
            float   wv = lv;
            int32_t wi = li;
#pragma unroll
            for (int32_t offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                float const   ov = __shfl_xor_sync(FULL_WARP_MASK, wv, offset);
                int32_t const oi = __shfl_xor_sync(FULL_WARP_MASK, wi, offset);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane_id == k) {
                my_win = (wi < kNumExperts) ? wi : 0;
            }
            if (k + 1 < kTopK && wi == li && wi < kNumExperts) {
                active &= ~(1u << (wi / WARP_SIZE));
                float   nv = -INFINITY;
                int32_t ni = INT_MAX;
#pragma unroll 1
                for (int32_t s = 0; s < kSlots; ++s) {
                    if (active & (1u << s)) {
                        int32_t const e = s * WARP_SIZE + lane_id;
                        float const   v = w_sel[e];
                        if (v > nv || (v == nv && e < ni)) {
                            nv = v;
                            ni = e;
                        }
                    }
                }
                lv = nv;
                li = ni;
            }
        }
    }

    float my_unbiased = 0.0f;
    if (lane_id < kTopK) {
        float const logit = token_logits[my_win];
        float const bias  = __ldg(correction_bias + my_win);
        if (isfinite(logit) && isfinite(bias)) {
            my_unbiased = 1.0f / (1.0f + expf(-logit));
        }
    }
    float sum = my_unbiased;
#pragma unroll
    for (int32_t offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(FULL_WARP_MASK, sum, offset);
    }
    if (lane_id < kTopK) {
        float scale = routed_scaling_factor;
        if (renormalize) {
            scale /= sum + 1e-20f;
        }
        topk_values[token * kTopK + lane_id]  = my_unbiased * scale;
        topk_indices[token * kTopK + lane_id] = static_cast<IdxT>(my_win);
    }
}

// Generic fallback for any other (num_experts <= 896, topk <= 16) shape.
template<typename IdxT>
__global__ void fused_sigmoid_topk_kernel(float const* router_logits,
                                          float const* correction_bias,
                                          float*       topk_values,
                                          IdxT*        topk_indices,
                                          int64_t      num_experts,
                                          int64_t      topk,
                                          bool         renormalize,
                                          float        routed_scaling_factor) {
    constexpr int32_t kBlockSize         = 256;
    constexpr int32_t kNumWarps          = kBlockSize / WARP_SIZE;
    constexpr int32_t kMaxTopK           = 16;
    constexpr int32_t kMaxExperts        = 896;
    constexpr int32_t kExpertsPerWarp    = (kMaxExperts + kNumWarps - 1) / kNumWarps;
    constexpr int32_t kIntermediateCount = kNumWarps * kMaxTopK;

    int32_t const token        = blockIdx.x;
    int32_t const warp_id      = threadIdx.x / WARP_SIZE;
    int32_t const lane_id      = threadIdx.x % WARP_SIZE;
    float const*  token_logits = router_logits + static_cast<int64_t>(token) * num_experts;

    __shared__ float   unbiased_scores[kMaxExperts];
    __shared__ float   intermediate_scores[kIntermediateCount];
    __shared__ int32_t intermediate_indices[kIntermediateCount];

    warp_topk::WarpSelect<WARP_SIZE, true, float, int32_t, true> worker_queue(topk, -INFINITY);
    int32_t const                                                worker_begin = warp_id * kExpertsPerWarp;
    int32_t const worker_end  = min(worker_begin + kExpertsPerWarp, static_cast<int32_t>(num_experts));
    int32_t const aligned_end = warp_topk::round_up_to_multiple_of<WARP_SIZE>(worker_end - worker_begin) + worker_begin;
    for (int32_t expert = worker_begin + lane_id; expert < aligned_end; expert += WARP_SIZE) {
        float unbiased  = 0.0f;
        float selection = -INFINITY;
        if (expert < worker_end) {
            float const logit = token_logits[expert];
            float const bias  = correction_bias[expert];
            if (isfinite(logit) && isfinite(bias)) {
                unbiased  = 1.0f / (1.0f + expf(-logit));
                selection = unbiased + bias;
                selection = selection == 0.0f ? 0.0f : selection;
            }
            unbiased_scores[expert] = unbiased;
        }
        worker_queue.add(selection, expert);
    }
    worker_queue.done();
    worker_queue.dump(intermediate_scores + warp_id * kMaxTopK, intermediate_indices + warp_id * kMaxTopK);
    __syncthreads();

    warp_topk::WarpSelect<WARP_SIZE, true, float, int32_t, true> merge_queue(topk, -INFINITY);
    if (warp_id == 0) {
        for (int32_t candidate = lane_id; candidate < kIntermediateCount; candidate += WARP_SIZE) {
            merge_queue.add(intermediate_scores[candidate], intermediate_indices[candidate]);
        }
    }
    merge_queue.done();
    if (warp_id == 0) {
        merge_queue.dump(intermediate_scores, intermediate_indices);
    }
    __syncthreads();

    if (warp_id == 0) {
        int32_t const expert   = lane_id < topk ? intermediate_indices[lane_id] : -1;
        float const   unbiased = lane_id < topk && expert >= 0 && expert < num_experts ? unbiased_scores[expert] : 0.0f;
        cg::thread_block                 block = cg::this_thread_block();
        cg::thread_block_tile<WARP_SIZE> tile  = cg::tiled_partition<WARP_SIZE>(block);
        float const                      sum   = cg::reduce(tile, unbiased, cg::plus<float>());
        if (lane_id < topk) {
            float scale = routed_scaling_factor;
            if (renormalize) {
                scale /= sum + 1e-20f;
            }
            topk_values[static_cast<int64_t>(token) * topk + lane_id]  = unbiased * scale;
            topk_indices[static_cast<int64_t>(token) * topk + lane_id] = static_cast<IdxT>(expert);
        }
    }
}

template<typename IdxT>
void invokeFusedSigmoidTopk(float const*       router_logits,
                            float const*       correction_bias,
                            float*             topk_values,
                            IdxT*              topk_indices,
                            int64_t const      num_tokens,
                            int64_t const      num_experts,
                            int64_t const      topk,
                            bool               renormalize,
                            double const       routed_scaling_factor,
                            cudaStream_t const stream) {
    if (num_tokens <= 0 || topk <= 0) {
        return;
    }
    if (num_experts == 896 && topk == 16) {
        constexpr int64_t kWarpsPerBlock = 4;
        int64_t const     num_blocks     = (num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock;
        fused_sigmoid_topk_896_16_kernel<IdxT><<<num_blocks, kWarpsPerBlock * WARP_SIZE, 0, stream>>>(
            router_logits,
            correction_bias,
            topk_values,
            topk_indices,
            num_tokens,
            renormalize,
            static_cast<float>(routed_scaling_factor));
        check_cuda_error();
        return;
    }
    fused_sigmoid_topk_kernel<IdxT><<<num_tokens, 256, 2048, stream>>>(router_logits,
                                                                       correction_bias,
                                                                       topk_values,
                                                                       topk_indices,
                                                                       num_experts,
                                                                       topk,
                                                                       renormalize,
                                                                       static_cast<float>(routed_scaling_factor));
    check_cuda_error();
}

// Precondition when EnablePDL=true: shared_in, correction_bias, and valid_mask
// must already be complete before the immediately preceding kernel on this stream.
template<typename T, typename IdxT>
void invokeNoAuxTc(T*                 scores,
                   T*                 group_scores,
                   T*                 topk_values,
                   IdxT*              topk_indices,
                   T*                 scores_with_bias,
                   int64_t const      num_tokens,
                   int64_t const      num_experts,
                   int64_t const      n_group,
                   int64_t const      topk_group,
                   int64_t const      topk,
                   int                norm_node,
                   double const       routed_scaling_factor,
                   cudaStream_t const stream) {
    int64_t num_cases               = num_tokens * n_group;
    int64_t topk_with_k2_num_blocks = (num_cases - 1) / NUM_WARPS_PER_BLOCK + 1;
    LAUNCH_KERNEL_WITH_PDL((topk_with_k2_kernel<T>),
                           topk_with_k2_num_blocks,
                           BLOCK_SIZE,
                           0,
                           stream,
                           group_scores,
                           scores_with_bias,
                           num_tokens,
                           num_cases,
                           n_group,
                           num_experts / n_group);
    check_cuda_error();

    int64_t topk_with_k_group_num_blocks = (num_tokens - 1) / NUM_WARPS_PER_BLOCK + 1;
    size_t  dynamic_smem_in_bytes = warp_topk::calc_smem_size_for_block_wide<T, int32_t>(NUM_WARPS_PER_BLOCK, topk);
    LAUNCH_KERNEL_WITH_PDL((group_idx_and_topk_idx_kernel<T, IdxT>),
                           topk_with_k_group_num_blocks,
                           BLOCK_SIZE,
                           dynamic_smem_in_bytes,
                           stream,
                           scores,
                           group_scores,
                           topk_values,
                           topk_indices,
                           scores_with_bias,
                           num_tokens,
                           n_group,
                           topk_group,
                           topk,
                           num_experts,
                           num_experts / n_group,
                           norm_node,
                           routed_scaling_factor);
    check_cuda_error();

#undef LAUNCH_KERNEL
}

#define INSTANTIATE_NOAUX_TC(T, IdxT)                                                                                  \
    template void invokeNoAuxTc<T, IdxT>(T * scores,                                                                   \
                                         T * group_scores,                                                             \
                                         T * topk_values,                                                              \
                                         IdxT * topk_indices,                                                          \
                                         T * scores_with_bias,                                                         \
                                         int64_t const      num_tokens,                                                \
                                         int64_t const      num_experts,                                               \
                                         int64_t const      n_group,                                                   \
                                         int64_t const      topk_group,                                                \
                                         int64_t const      topk,                                                      \
                                         int                norm_node,                                                 \
                                         double const       routed_scaling_factor,                                     \
                                         cudaStream_t const stream);

INSTANTIATE_NOAUX_TC(float, int32_t);
INSTANTIATE_NOAUX_TC(float, int64_t);

__device__ __forceinline__ void router_pack_pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void router_pack_pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint64_t make_router_topk_key(float score, int32_t expert, bool ok) {
    score                   = (score == 0.0f) ? 0.0f : score;
    uint32_t const bits     = __float_as_uint(score);
    uint32_t const sortable = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    uint64_t const key      = (static_cast<uint64_t>(sortable) << 32) | static_cast<uint64_t>(896 - expert);
    return ok ? key : 0ull;
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int32_t mask) {
    uint32_t const lo = __shfl_xor_sync(FULL_WARP_MASK, static_cast<uint32_t>(v), mask);
    uint32_t const hi = __shfl_xor_sync(FULL_WARP_MASK, static_cast<uint32_t>(v >> 32), mask);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ uint64_t warp_bitonic_sort_32_u64(uint64_t k, int32_t lane) {
#pragma unroll
    for (int32_t step = 2; step <= 32; step <<= 1) {
        bool const dir = ((lane & step) == 0);
#pragma unroll
        for (int32_t j = step >> 1; j > 0; j >>= 1) {
            uint64_t const o        = shfl_xor_u64(k, j);
            bool const     want_max = (dir != ((lane & j) != 0));
            uint64_t const mx       = (k > o) ? k : o;
            uint64_t const mn       = (k > o) ? o : k;
            k                       = want_max ? mx : mn;
        }
    }
    return k;
}

// Merge two descending 16-element sorted sequences packed as a 32-element bitonic sequence
// (lanes 0..15 descending, lanes 16..31 ascending) into exact sorted Top-16 in lanes 0..15.
__device__ __forceinline__ uint64_t warp_bitonic_merge_32_to_16_u64(uint64_t k, int32_t lane) {
    {
        uint64_t const o = shfl_xor_u64(k, 16);
        k                = (k > o) ? k : o;
    }
#pragma unroll
    for (int32_t j = 8; j > 0; j >>= 1) {
        uint64_t const o        = shfl_xor_u64(k, j);
        bool const     want_max = ((lane & j) == 0);
        uint64_t const mx       = (k > o) ? k : o;
        uint64_t const mn       = (k > o) ? o : k;
        k                       = want_max ? mx : mn;
    }
    return k;
}

// Cold-path exact fallback for heavy ties (>32 survivors above pigeonhole threshold).
// Kept __noinline__ so it adds zero I-cache footprint or register pressure to the hot path.
__device__ __noinline__ void router_topk_896_16_heavy_ties_fallback(float const* __restrict__ token_logits,
                                                                    float const* __restrict__ correction_bias,
                                                                    float* __restrict__ out_weights_row,
                                                                    int64_t* __restrict__ out_indices_row,
                                                                    bool    renormalize,
                                                                    float   scaling_factor,
                                                                    int32_t tid,
                                                                    int32_t warp_id,
                                                                    int32_t lane_id) {
    constexpr int32_t kBlockThreads  = 128;
    constexpr int32_t kTopK          = 16;
    constexpr int32_t kWarpsPerBlock = 4;
    constexpr int32_t kPerThread     = 7;

    __shared__ uint64_t s_bmax[kWarpsPerBlock];
    __shared__ int32_t  s_wins[kTopK];
    __shared__ uint64_t s_chosen;

    uint64_t local_keys[kPerThread];
    uint64_t cur_max = 0ull;
#pragma unroll
    for (int32_t i = 0; i < kPerThread; ++i) {
        int32_t const  e  = tid + i * kBlockThreads;
        float const    l  = token_logits[e];
        float const    b  = __ldg(correction_bias + e);
        bool const     ok = isfinite(l) && isfinite(b);
        float const    s  = 1.0f / (1.0f + expf(-l)) + b;
        uint64_t const ky = make_router_topk_key(s, e, ok);
        local_keys[i]     = ky;
        cur_max           = (ky > cur_max) ? ky : cur_max;
    }

#pragma unroll 1
    for (int32_t k = 0; k < kTopK; ++k) {
        uint64_t wv = cur_max;
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            uint64_t const ov = shfl_xor_u64(wv, off);
            wv                = (ov > wv) ? ov : wv;
        }
        if (lane_id == 0) {
            s_bmax[warp_id] = wv;
        }
        __syncthreads();
        if (warp_id == 0) {
            uint64_t bv = (lane_id < kWarpsPerBlock) ? s_bmax[lane_id] : 0ull;
#pragma unroll
            for (int32_t off = kWarpsPerBlock / 2; off > 0; off >>= 1) {
                uint64_t const ov = shfl_xor_u64(bv, off);
                bv                = (ov > bv) ? ov : bv;
            }
            if (lane_id == 0) {
                s_wins[k] = (bv != 0ull) ? (896 - static_cast<int32_t>(static_cast<uint32_t>(bv))) : 0;
                s_chosen  = bv;
            }
        }
        __syncthreads();
        uint64_t const chosen = s_chosen;
        if (k + 1 < kTopK && chosen != 0ull && cur_max == chosen) {
            cur_max = 0ull;
#pragma unroll
            for (int32_t i = 0; i < kPerThread; ++i) {
                if (local_keys[i] == chosen) {
                    local_keys[i] = 0ull;
                }
                cur_max = (local_keys[i] > cur_max) ? local_keys[i] : cur_max;
            }
        }
    }

    if (warp_id == 0) {
        int32_t const my_win      = (lane_id < kTopK) ? s_wins[lane_id] : 0;
        float         my_unbiased = 0.0f;
        if (lane_id < kTopK) {
            float const logit = token_logits[my_win];
            float const bias  = __ldg(correction_bias + my_win);
            if (isfinite(logit) && isfinite(bias)) {
                my_unbiased = 1.0f / (1.0f + expf(-logit));
            }
        }
        float sum = my_unbiased;
#pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(FULL_WARP_MASK, sum, off);
        }
        if (lane_id < kTopK) {
            float scale = scaling_factor;
            if (renormalize) {
                scale /= sum + 1e-20f;
            }
            out_weights_row[lane_id] = my_unbiased * scale;
            out_indices_row[lane_id] = static_cast<int64_t>(my_win);
        }
    }
}

__device__ __forceinline__ float round_bf16_sanitize(float val) {
    val = __bfloat162float(__float2bfloat16(val));
    return isfinite(val) ? val : 0.0f;
}

// Single-grid PDL-enabled 128-thread (4-warp) CUDA kernel fusing:
//   1. Branchless uint64 register-pigeonhole + bitonic-merge top-k (896 -> 16)
//      on combined[:, :896] (exact 7 experts/thread, compact SASS).
//   2. Zero-SMEM, zero-syncthreads float4/uint32 vectorized BF16->UE8M0 FP8 pack
//      on combined[:, 896:896+n_lat] (sub-warp 3-step reduce per 32-elem group).
//   3. Vectorized uint4 BF16 shared_in -> shared_out staging BEFORE PDL wait.
__global__ __launch_bounds__(128) void fused_router_topk_and_pack_896_16_kernel(
    float const* __restrict__         combined,
    float const* __restrict__         correction_bias,
    __nv_bfloat16 const* __restrict__ shared_in,
    uint8_t* __restrict__             out_fp8,
    int32_t* __restrict__             out_sf,
    float* __restrict__               out_weights,
    int64_t* __restrict__             out_indices,
    __nv_bfloat16* __restrict__       shared_out,
    bool const* __restrict__          valid_mask,
    int64_t                           num_tokens,
    int64_t                           n_lat,
    int64_t                           stride_comb_m,
    int64_t                           stride_sh_in_m,
    int64_t                           stride_fp8_m,
    int64_t                           stride_sf_m,
    int64_t                           stride_out_w_m,
    int64_t                           stride_out_i_m,
    int64_t                           stride_sh_out_m,
    int32_t                           topk_blocks,
    int32_t                           row_iters,
    bool                              renormalize,
    float                             scaling_factor) {
    constexpr int32_t kBlockThreads   = 128;
    constexpr int32_t kWarpsPerBlock  = kBlockThreads / WARP_SIZE;  // 4
    constexpr int32_t kRowsPerPackBlk = 4;
    constexpr int32_t kNumExperts     = 896;
    constexpr int32_t kTopK           = 16;
    constexpr int32_t kPerThread      = kNumExperts / kBlockThreads;  // 7 exact

    int32_t const bid     = static_cast<int32_t>(blockIdx.x);
    int32_t const tid     = static_cast<int32_t>(threadIdx.x);
    int32_t const warp_id = tid >> 5;
    int32_t const lane_id = tid & 31;

    if (bid < topk_blocks) {
        int64_t const token = static_cast<int64_t>(bid);
        bool const    row_valid =
            (token < num_tokens) ? ((valid_mask == nullptr) ? true : valid_mask[token]) : false;

        // Pre-load correction_bias into registers BEFORE PDL wait (overlaps with upstream GEMM!).
        float bias_reg[kPerThread];
        if (row_valid) {
#pragma unroll
            for (int32_t i = 0; i < kPerThread; ++i) {
                bias_reg[i] = __ldg(correction_bias + tid + i * kBlockThreads);
            }
        }

        router_pack_pdl_wait();

        if (token < num_tokens) {
            if (!row_valid) {
                if (tid < kTopK) {
                    out_weights[token * stride_out_w_m + tid] = 0.0f;
                    out_indices[token * stride_out_i_m + tid] = -1;
                }
            } else {
                __shared__ uint64_t s_w1[kWarpsPerBlock][kTopK];  // 512B
                __shared__ uint64_t s_w2[2][kTopK];               // 256B
                __shared__ uint64_t s_cand[WARP_SIZE];            // 256B
                __shared__ uint64_t s_thresh;
                __shared__ int32_t  s_count;

                float const* token_logits = combined + token * stride_comb_m;
                uint64_t     keys[kPerThread];
                uint64_t     t_max = 0ull;

#pragma unroll
                for (int32_t i = 0; i < kPerThread; ++i) {
                    int32_t const  e  = tid + i * kBlockThreads;
                    float const    l  = token_logits[e];
                    float const    b  = bias_reg[i];
                    bool const     ok = isfinite(l) && isfinite(b);
                    float const    s  = 1.0f / (1.0f + expf(-l)) + b;
                    uint64_t const ky = make_router_topk_key(s, e, ok);
                    keys[i]           = ky;
                    t_max             = (ky > t_max) ? ky : t_max;
                }

                // Step 1: 4 warps sort 32 thread-maximums -> 4x16 descending sequences.
                uint64_t w_sorted = warp_bitonic_sort_32_u64(t_max, lane_id);
                if (lane_id < kTopK) {
                    s_w1[warp_id][lane_id] = w_sorted;
                }
                if (tid == 0) {
                    s_count = 0;
                }
                __syncthreads();

                // Step 2: 2 warps bitonic-merge (4x16 -> 2x16) in 5 shfl steps.
                if (warp_id < 2) {
                    uint64_t k = (lane_id < kTopK) ? s_w1[warp_id * 2][lane_id]
                                                   : s_w1[warp_id * 2 + 1][31 - lane_id];
                    k          = warp_bitonic_merge_32_to_16_u64(k, lane_id);
                    if (lane_id < kTopK) {
                        s_w2[warp_id][lane_id] = k;
                    }
                }
                __syncthreads();

                // Step 3: Warp 0 bitonic-merges (2x16 -> 16th-largest thread-max) in 5 shfl steps.
                if (warp_id == 0) {
                    uint64_t k = (lane_id < kTopK) ? s_w2[0][lane_id] : s_w2[1][31 - lane_id];
                    k          = warp_bitonic_merge_32_to_16_u64(k, lane_id);
                    if (lane_id == kTopK - 1) {
                        s_thresh = k;
                    }
                }
                __syncthreads();

                // Step 4: Filter all 896 keys in registers (1 warp scan + 1 atomicAdd per warp).
                uint64_t const thresh    = s_thresh;
                uint32_t       pass_bits = 0u;
                int32_t        my_cnt    = 0;
#pragma unroll
                for (int32_t i = 0; i < kPerThread; ++i) {
                    if (keys[i] != 0ull && keys[i] >= thresh) {
                        pass_bits |= (1u << i);
                        ++my_cnt;
                    }
                }
                int32_t scan = my_cnt;
#pragma unroll
                for (int32_t off = 1; off < WARP_SIZE; off <<= 1) {
                    int32_t const n = __shfl_up_sync(FULL_WARP_MASK, scan, off);
                    if (lane_id >= off) {
                        scan += n;
                    }
                }
                int32_t const warp_total = __shfl_sync(FULL_WARP_MASK, scan, WARP_SIZE - 1);
                if (warp_total > 0) {
                    int32_t base = 0;
                    if (lane_id == 0) {
                        base = atomicAdd(&s_count, warp_total);
                    }
                    base = __shfl_sync(FULL_WARP_MASK, base, 0);
                    if (pass_bits != 0u) {
                        int32_t pos = base + scan - my_cnt;
#pragma unroll
                        for (int32_t i = 0; i < kPerThread; ++i) {
                            if ((pass_bits & (1u << i)) != 0u) {
                                if (pos < WARP_SIZE) {
                                    s_cand[pos] = keys[i];
                                }
                                ++pos;
                            }
                        }
                    }
                }
                __syncthreads();

                int32_t const total_cand = s_count;
                if (total_cand <= WARP_SIZE) {
                    if (warp_id == 0) {
                        uint64_t ck = (lane_id < total_cand) ? s_cand[lane_id] : 0ull;
                        ck          = warp_bitonic_sort_32_u64(ck, lane_id);
                        int32_t const my_win =
                            (lane_id < kTopK && ck != 0ull)
                                ? (kNumExperts - static_cast<int32_t>(static_cast<uint32_t>(ck)))
                                : 0;
                        float my_unbiased = 0.0f;
                        if (lane_id < kTopK) {
                            float const logit = token_logits[my_win];
                            float const bias  = __ldg(correction_bias + my_win);
                            if (isfinite(logit) && isfinite(bias)) {
                                my_unbiased = 1.0f / (1.0f + expf(-logit));
                            }
                        }
                        float sum = my_unbiased;
#pragma unroll
                        for (int32_t off = 8; off > 0; off >>= 1) {
                            sum += __shfl_xor_sync(FULL_WARP_MASK, sum, off);
                        }
                        if (lane_id < kTopK) {
                            float scale = scaling_factor;
                            if (renormalize) {
                                scale /= sum + 1e-20f;
                            }
                            out_weights[token * stride_out_w_m + lane_id] = my_unbiased * scale;
                            out_indices[token * stride_out_i_m + lane_id] = static_cast<int64_t>(my_win);
                        }
                    }
                } else {
                    router_topk_896_16_heavy_ties_fallback(token_logits,
                                                           correction_bias,
                                                           out_weights + token * stride_out_w_m,
                                                           out_indices + token * stride_out_i_m,
                                                           renormalize,
                                                           scaling_factor,
                                                           tid,
                                                           warp_id,
                                                           lane_id);
                }
            }
        }
        router_pack_pdl_trigger();
        return;
    }

    // Pack blocks (128 threads = 4 warps = (4 * row_iters) rows x 128 FP8 cols
    // + 256 BF16 shared cols). ZERO __syncthreads() and ZERO SMEM!
    int32_t const p             = bid - topk_blocks;
    int32_t const num_n_blks    = static_cast<int32_t>(n_lat >> 7);
    int32_t const pid_m_blk     = p / num_n_blks;
    int32_t const pid_blk       = p - pid_m_blk * num_n_blks;
    int64_t const base_row      = static_cast<int64_t>(pid_m_blk) * (kRowsPerPackBlk * row_iters) + warp_id;

    // Stage 1 (BEFORE PDL wait!): Each warp copies row_iters x 256 BF16 = 32 uint4/row.
    for (int32_t ri = 0; ri < row_iters; ++ri) {
        int64_t const row = base_row + static_cast<int64_t>(ri) * kRowsPerPackBlk;
        if (row < num_tokens) {
            bool const           row_valid = (valid_mask == nullptr) ? true : valid_mask[row];
            __nv_bfloat16 const* src_row   = shared_in + row * stride_sh_in_m + static_cast<int64_t>(pid_blk) * 256;
            __nv_bfloat16*       dst_row   = shared_out + row * stride_sh_out_m + static_cast<int64_t>(pid_blk) * 256;
            if (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0u) {
                uint4 val = row_valid ? reinterpret_cast<uint4 const*>(src_row)[lane_id] : make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(dst_row)[lane_id] = val;
            } else {
                uint16_t const* s16 = reinterpret_cast<uint16_t const*>(src_row);
                uint16_t*       d16 = reinterpret_cast<uint16_t*>(dst_row);
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    int32_t const idx = lane_id * 8 + i;
                    d16[idx]          = row_valid ? s16[idx] : static_cast<uint16_t>(0);
                }
            }
        }
    }

    // Wait for upstream GEMM to finish writing combined[:, 896:].
    router_pack_pdl_wait();

    // Stage 2: Each warp processes row_iters rows x 128 cols (float4/lane, 8 lanes = 1 UE8M0 group of 32).
    for (int32_t ri = 0; ri < row_iters; ++ri) {
        int64_t const row = base_row + static_cast<int64_t>(ri) * kRowsPerPackBlk;
        if (row < num_tokens) {
            float const* src_row = combined + row * stride_comb_m + kNumExperts + static_cast<int64_t>(pid_blk) * 128;
            uint8_t*     fp8_row = out_fp8 + row * stride_fp8_m + static_cast<int64_t>(pid_blk) * 128;

            float4 v4;
            if ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) {
                v4 = reinterpret_cast<float4 const*>(src_row)[lane_id];
            } else {
                int32_t const c = lane_id * 4;
                v4              = make_float4(src_row[c], src_row[c + 1], src_row[c + 2], src_row[c + 3]);
            }

            float const v0 = round_bf16_sanitize(v4.x);
            float const v1 = round_bf16_sanitize(v4.y);
            float const v2 = round_bf16_sanitize(v4.z);
            float const v3 = round_bf16_sanitize(v4.w);

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            // 3-step sub-warp reduction across 8 lanes = 32-element UE8M0 group!
            amax = fmaxf(amax, __shfl_xor_sync(FULL_WARP_MASK, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(FULL_WARP_MASK, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(FULL_WARP_MASK, amax, 1));

            float const    scale_raw = fmaxf(amax, 1e-12f) / 448.0f;
            uint32_t const bits      = __float_as_uint(scale_raw);
            uint32_t       exp_u     = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u);
            exp_u                    = exp_u < 1u ? 1u : (exp_u > 254u ? 254u : exp_u);
            float const    inv_scale = __frcp_rn(__uint_as_float(exp_u << 23));

            uint32_t const q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0 * inv_scale, __NV_SATFINITE, __NV_E4M3));
            uint32_t const q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1 * inv_scale, __NV_SATFINITE, __NV_E4M3));
            uint32_t const q2 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2 * inv_scale, __NV_SATFINITE, __NV_E4M3));
            uint32_t const q3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v3 * inv_scale, __NV_SATFINITE, __NV_E4M3));

            if ((reinterpret_cast<uintptr_t>(fp8_row) & 3u) == 0u) {
                reinterpret_cast<uint32_t*>(fp8_row)[lane_id] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            } else {
                int32_t const c = lane_id * 4;
                fp8_row[c]      = static_cast<uint8_t>(q0);
                fp8_row[c + 1]  = static_cast<uint8_t>(q1);
                fp8_row[c + 2]  = static_cast<uint8_t>(q2);
                fp8_row[c + 3]  = static_cast<uint8_t>(q3);
            }

            uint32_t const e0 = __shfl_sync(FULL_WARP_MASK, exp_u, 0);
            uint32_t const e1 = __shfl_sync(FULL_WARP_MASK, exp_u, 8);
            uint32_t const e2 = __shfl_sync(FULL_WARP_MASK, exp_u, 16);
            uint32_t const e3 = __shfl_sync(FULL_WARP_MASK, exp_u, 24);
            if (lane_id == 0) {
                out_sf[row * stride_sf_m + pid_blk] =
                    static_cast<int32_t>(e0 | (e1 << 8) | (e2 << 16) | (e3 << 24));
            }
        }
    }
    router_pack_pdl_trigger();
}

void invokeFusedRouterTopkAndPack896_16(float const*       combined,
                                        float const*       correction_bias,
                                        void const*        shared_in,
                                        uint8_t*           out_fp8,
                                        int32_t*           out_sf,
                                        float*             out_weights,
                                        int64_t*           out_indices,
                                        void*              shared_out,
                                        bool const*        valid_mask,
                                        int64_t            num_tokens,
                                        int64_t            n_lat,
                                        int64_t            stride_comb_m,
                                        int64_t            stride_sh_in_m,
                                        int64_t            stride_fp8_m,
                                        int64_t            stride_sf_m,
                                        int64_t            stride_out_w_m,
                                        int64_t            stride_out_i_m,
                                        int64_t            stride_sh_out_m,
                                        bool               renormalize,
                                        float              scaling_factor,
                                        bool               enable_pdl,
                                        cudaStream_t const stream) {
    if (num_tokens <= 0) {
        return;
    }
    // Keep 1 token/CTA for topk (zero-spill fast path) and scale rows per pack
    // CTA so topk + pack fits in 1 wave (<=148 CTAs on SM103) for TP4 M_local=32/48/64.
    int32_t const topk_blocks = static_cast<int32_t>(num_tokens);
    int32_t const num_n_blks  = static_cast<int32_t>(n_lat / 128);
    int32_t       row_iters   = 1;
    if (num_tokens > 16) {
        int32_t const target_m_blks = (num_tokens <= 32) ? 4 : ((num_tokens <= 64) ? 3 : 4);
        int32_t const denom         = 4 * target_m_blks;
        row_iters                   = static_cast<int32_t>((num_tokens + denom - 1) / denom);
    }
    int32_t const rows_per_pack = 4 * row_iters;
    int32_t const m_blks        = static_cast<int32_t>((num_tokens + rows_per_pack - 1) / rows_per_pack);
    int32_t const total_blocks  = topk_blocks + m_blks * num_n_blks;

    auto const* sh_in_ptr  = static_cast<__nv_bfloat16 const*>(shared_in);
    auto*       sh_out_ptr = static_cast<__nv_bfloat16*>(shared_out);

    if (enable_pdl) {
        cudaLaunchAttribute attribute{};
        attribute.id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim  = dim3(total_blocks);
        config.blockDim = dim3(128);
        config.stream   = stream;
        config.attrs    = &attribute;
        config.numAttrs = 1;
        cudaLaunchKernelEx(&config,
                           fused_router_topk_and_pack_896_16_kernel,
                           combined,
                           correction_bias,
                           sh_in_ptr,
                           out_fp8,
                           out_sf,
                           out_weights,
                           out_indices,
                           sh_out_ptr,
                           valid_mask,
                           num_tokens,
                           n_lat,
                           stride_comb_m,
                           stride_sh_in_m,
                           stride_fp8_m,
                           stride_sf_m,
                           stride_out_w_m,
                           stride_out_i_m,
                           stride_sh_out_m,
                           topk_blocks,
                           row_iters,
                           renormalize,
                           scaling_factor);
    } else {
        fused_router_topk_and_pack_896_16_kernel<<<total_blocks, 128, 0, stream>>>(combined,
                                                                                   correction_bias,
                                                                                   sh_in_ptr,
                                                                                   out_fp8,
                                                                                   out_sf,
                                                                                   out_weights,
                                                                                   out_indices,
                                                                                   sh_out_ptr,
                                                                                   valid_mask,
                                                                                   num_tokens,
                                                                                   n_lat,
                                                                                   stride_comb_m,
                                                                                   stride_sh_in_m,
                                                                                   stride_fp8_m,
                                                                                   stride_sf_m,
                                                                                   stride_out_w_m,
                                                                                   stride_out_i_m,
                                                                                   stride_sh_out_m,
                                                                                   topk_blocks,
                                                                                   row_iters,
                                                                                   renormalize,
                                                                                   scaling_factor);
    }
    check_cuda_error();
}

template void invokeFusedSigmoidTopk<int32_t>(
    float const*, float const*, float*, int32_t*, int64_t, int64_t, int64_t, bool, double, cudaStream_t);
template void invokeFusedSigmoidTopk<int64_t>(
    float const*, float const*, float*, int64_t*, int64_t, int64_t, int64_t, bool, double, cudaStream_t);
// INSTANTIATE_NOAUX_TC(half, int32_t);
// #ifdef ENABLE_BF16
// INSTANTIATE_NOAUX_TC(__nv_bfloat16, int32_t);
// #endif

}  // namespace rtp_llm
