#pragma once

#include "rtp_llm/models_py/bindings/cuda/kernels/topk_v3.cuh"

#include <cfloat>
#include <cstdint>
#include <limits>

namespace device::topk_tie_break {

namespace base = device::topk;

using base::TopKProblem;
using base::TieValue;

inline constexpr uint32_t kBlockSize = base::TopKConfig::kBlockSize;
inline constexpr uint32_t kMaxNumTie = base::TopKConfig::kMaxNumTie;
inline constexpr uint32_t kRadixSize = base::TopKConfig::kRadixSize;
inline constexpr uint32_t kWarpSize  = base::kWarpSize;

// Stable boundary refinement frequently sees many identical score/index
// radix digits. Combine equal-address increments within each active warp;
// preserve unique returned offsets for candidate/output reservation.
SGL_DEVICE uint32_t warp_aggregated_atomic_add(uint32_t* counter, uint32_t increment) {
    const uint32_t active = __activemask();
    const uint32_t peers = __match_any_sync(active, reinterpret_cast<unsigned long long>(counter));
    const uint32_t lane = threadIdx.x % kWarpSize;
    const int leader = __ffs(peers) - 1;
    uint32_t base = 0;
    if (lane == static_cast<uint32_t>(leader)) {
        base = atomicAdd(counter, __popc(peers) * increment);
    }
    base = __shfl_sync(peers, base, leader);
    const uint32_t earlier = peers & ((1u << lane) - 1u);
    return base + __popc(earlier) * increment;
}

// Keep the exact score ordering identical to
// dsv4_top_k_per_row_prefill::make_deterministic_sort_key(). In particular,
// +0 (0x80000000) ranks above -0 (0x7fffffff); only bitwise-equal scores reach
// the index tie-break.
SGL_DEVICE uint32_t stable_score_key(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

template<typename Predicate, typename KeyFn>
SGL_DEVICE uint32_t radix_select_problem(const TopKProblem&                        problem,
                                         uint32_t                                  rank,
                                         typename base::TopKConfig::TieHandleSmem* smem,
                                         Predicate                                 predicate,
                                         KeyFn                                     key_fn) {
    const uint32_t tx        = threadIdx.x;
    uint32_t       prefix    = 0;
    uint32_t       remaining = rank;

#pragma unroll
    for (uint32_t round = 0; round < 4; ++round) {
        if (tx < kRadixSize) {
            smem->histogram[0][tx] = 0;
        }
        __syncthreads();

        const uint32_t shift = 24u - round * 8u;
        const uint32_t mask  = round == 0 ? 0u : (~0u << (32u - round * 8u));
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float    value = problem.in[idx];
            const uint32_t key   = key_fn(value, idx);
            if (predicate(value, idx) && (key & mask) == prefix) {
                warp_aggregated_atomic_add(&smem->histogram[0][(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t step = 0; step < 8; ++step) {
            if (tx < kRadixSize) {
                const uint32_t distance = 1u << step;
                const uint32_t src      = step & 1u;
                const uint32_t dst      = src ^ 1u;
                uint32_t       value    = smem->histogram[src][tx];
                if (tx + distance < kRadixSize) {
                    value += smem->histogram[src][tx + distance];
                }
                smem->histogram[dst][tx] = value;
            }
            __syncthreads();
        }

        if (tx < kRadixSize) {
            const uint32_t count_ge = smem->histogram[0][tx];
            const uint32_t count_gt = tx + 1u < kRadixSize ? smem->histogram[0][tx + 1u] : 0u;
            if (count_ge >= remaining && count_gt < remaining) {
                smem->match.bin = tx;
            }
        }
        __syncthreads();
        if (tx == 0) {
            const uint32_t threshold = smem->match.bin;
            const uint32_t count_gt  = threshold + 1u < kRadixSize ? smem->histogram[0][threshold + 1u] : 0u;
            prefix |= threshold << shift;
            smem->match.above_count = prefix;
            smem->match.equal_count = remaining - count_gt;
        }
        __syncthreads();
        prefix    = smem->match.above_count;
        remaining = smem->match.equal_count;
    }
    return prefix;
}

template<uint32_t kItems>
SGL_DEVICE void stable_handle_tie_impl(const TieValue*                           tie_buffer,
                                       const TopKProblem&                        problem,
                                       uint32_t                                  base_out,
                                       uint32_t                                  num_ties,
                                       uint32_t                                  remaining_topk,
                                       typename base::TopKConfig::TieHandleSmem* smem) {
    const uint32_t tx      = threadIdx.x;
    const uint32_t lane_id = tx % kWarpSize;
    const uint32_t warp_id = tx / kWarpSize;

    bool     active[kItems];
    uint32_t score_key[kItems];
    uint32_t idx[kItems];
    uint32_t write_pos[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
        const uint32_t t   = tx + i * kBlockSize;
        active[i]          = t < num_ties;
        const TieValue tie = active[i] ? tie_buffer[t] : TieValue::invalid();
        score_key[i]       = stable_score_key(tie.value);
        idx[i]             = tie.idx;
        write_pos[i]       = remaining_topk;
    }

    if (tx < kRadixSize) {
        smem->histogram[0][tx] = 0;
    }
    if (tx == kRadixSize) {
        smem->counter       = 0;
        smem->counter_final = 0;
    }
    __syncthreads();

    uint32_t score_rank   = remaining_topk;
    uint32_t total_active = num_ties;
#pragma unroll
    for (uint32_t round = 0; round < 4; ++round) {
        const uint32_t shift     = 24u - round * 8u;
        const uint32_t hist_idx  = round & 1u;
        uint32_t*      histogram = smem->histogram[hist_idx];
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            if (active[i]) {
                atomicAdd(&histogram[(score_key[i] >> shift) & 0xffu], 1u);
            }
        }
        if (round < 3 && tx < kRadixSize) {
            smem->histogram[hist_idx ^ 1u][tx] = 0;
        }
        __syncthreads();

        uint32_t hist_value  = 0;
        uint32_t warp_prefix = 0;
        if (tx < kRadixSize) {
            hist_value  = histogram[tx];
            warp_prefix = base::warp_inclusive_sum(lane_id, hist_value);
            if (lane_id == kWarpSize - 1u) {
                smem->warp_sum[warp_id] = warp_prefix;
            }
        }
        __syncthreads();
        if (tx < kRadixSize) {
            const uint32_t inter_warp = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0u);
            const uint32_t prefix     = inter_warp + warp_prefix;
            const uint32_t above      = total_active - prefix;
            if (above < score_rank && above + hist_value >= score_rank) {
                smem->match = {tx, above, hist_value};
            }
        }
        __syncthreads();

        const uint32_t threshold_bin = smem->match.bin;
        const uint32_t above_count   = smem->match.above_count;
        const uint32_t equal_count   = smem->match.equal_count;
        score_rank -= above_count;
        if (round < 3) {
            total_active = equal_count;
        }
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            if (!active[i]) {
                continue;
            }
            const uint32_t bin = (score_key[i] >> shift) & 0xffu;
            if (bin > threshold_bin) {
                write_pos[i] = atomicAdd(&smem->counter, 1u);
                active[i]    = false;
            } else if (bin < threshold_bin) {
                active[i] = false;
            }
        }
        if (score_rank == 0) {
            break;
        }
    }
    __syncthreads();

    const uint32_t exact_above = smem->counter;
    const uint32_t exact_equal = smem->match.equal_count;
    const uint32_t need_equal  = remaining_topk - exact_above;
    if (need_equal > 0 && exact_equal <= need_equal) {
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            if (active[i]) {
                write_pos[i] = exact_above + atomicAdd(&smem->counter_final, 1u);
            }
        }
    } else if (need_equal > 0) {
        if (tx < kRadixSize) {
            smem->histogram[0][tx] = 0;
        }
        if (tx == kRadixSize) {
            smem->counter_final = 0;
        }
        __syncthreads();

        uint32_t index_rank = need_equal;
        total_active        = exact_equal;
#pragma unroll
        for (uint32_t round = 0; round < 4; ++round) {
            const uint32_t shift     = 24u - round * 8u;
            const uint32_t hist_idx  = round & 1u;
            uint32_t*      histogram = smem->histogram[hist_idx];
#pragma unroll
            for (uint32_t i = 0; i < kItems; ++i) {
                if (active[i]) {
                    const uint32_t index_key = 0xffffffffu - idx[i];
                    atomicAdd(&histogram[(index_key >> shift) & 0xffu], 1u);
                }
            }
            if (round < 3 && tx < kRadixSize) {
                smem->histogram[hist_idx ^ 1u][tx] = 0;
            }
            __syncthreads();

            uint32_t hist_value  = 0;
            uint32_t warp_prefix = 0;
            if (tx < kRadixSize) {
                hist_value  = histogram[tx];
                warp_prefix = base::warp_inclusive_sum(lane_id, hist_value);
                if (lane_id == kWarpSize - 1u) {
                    smem->warp_sum[warp_id] = warp_prefix;
                }
            }
            __syncthreads();
            if (tx < kRadixSize) {
                const uint32_t inter_warp = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0u);
                const uint32_t prefix     = inter_warp + warp_prefix;
                const uint32_t above      = total_active - prefix;
                if (above < index_rank && above + hist_value >= index_rank) {
                    smem->match = {tx, above, hist_value};
                }
            }
            __syncthreads();

            const uint32_t threshold_bin = smem->match.bin;
            const uint32_t above_count   = smem->match.above_count;
            const uint32_t equal_count   = smem->match.equal_count;
            index_rank -= above_count;
            if (round < 3) {
                total_active = equal_count;
            }
#pragma unroll
            for (uint32_t i = 0; i < kItems; ++i) {
                if (!active[i]) {
                    continue;
                }
                const uint32_t index_key = 0xffffffffu - idx[i];
                const uint32_t bin       = (index_key >> shift) & 0xffu;
                if (bin > threshold_bin) {
                    write_pos[i] = exact_above + atomicAdd(&smem->counter_final, 1u);
                    active[i]    = false;
                } else if (bin < threshold_bin) {
                    active[i] = false;
                } else if (round == 3) {
                    write_pos[i] = exact_above + atomicAdd(&smem->counter_final, 1u);
                    active[i]    = false;
                }
            }
            if (index_rank == 0) {
                break;
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
        if (write_pos[i] < remaining_topk) {
            problem.emit(base_out + write_pos[i], idx[i]);
        }
    }
}

// Resolve the candidates in the coarse threshold bin. Scores above the exact
// threshold are all selected. If only part of the exact-threshold group fits,
// select its smallest relative indices using a second four-round radix pass on
// index_key = UINT32_MAX - idx.
SGL_DEVICE void stable_handle_tie(const TieValue*                           tie_buffer,
                                  const TopKProblem&                        problem,
                                  uint32_t                                  base_out,
                                  uint32_t                                  num_ties,
                                  uint32_t                                  remaining_topk,
                                  typename base::TopKConfig::TieHandleSmem* smem) {
    const uint32_t tx = threadIdx.x;
    if (remaining_topk == 0) {
        return;
    }

    // If the whole coarse threshold interval is needed, selecting every
    // candidate is already stable: no equal-score group is cut. This is the
    // common continuous-score path and avoids an unnecessary exact radix pass.
    // A correctly classified interval has num_ties == remaining_topk here;
    // retain defensive -1 padding if malformed metadata ever makes it smaller.
    if (num_ties <= remaining_topk) {
        for (uint32_t i = tx; i < num_ties; i += kBlockSize) {
            problem.emit(base_out + i, tie_buffer[i].idx);
        }
        for (uint32_t i = num_ties + tx; i < remaining_topk; i += kBlockSize) {
            problem.out[base_out + i] = -1;
        }
        return;
    }
    if (num_ties <= kBlockSize) {
        stable_handle_tie_impl<1>(tie_buffer, problem, base_out, num_ties, remaining_topk, smem);
    } else {
        stable_handle_tie_impl<base::TopKConfig::kTieItems>(
            tie_buffer, problem, base_out, num_ties, remaining_topk, smem);
    }
}

template<uint32_t kHistBits>
SGL_DEVICE bool in_threshold_bin(float value, uint32_t threshold_bin) {
    // The first pass builds the histogram with extract_coarse_bin(). Reuse the
    // exact same classification here instead of reconstructing it with FP32
    // comparisons. IEEE comparisons consider +0 and -0 equal, whereas their
    // ordered coarse keys are adjacent; using >= here can therefore turn the
    // -0 threshold bin into "above" and bypass stable_handle_tie().
    return base::extract_coarse_bin<kHistBits>(value) == threshold_bin;
}

template<uint32_t kHistBits>
SGL_DEVICE bool is_signed_zero_threshold_bin(uint32_t threshold_bin) {
    constexpr uint32_t kShift           = 16u - kHistBits;
    constexpr uint32_t kNegativeZeroBin = 0x7fffu >> kShift;
    constexpr uint32_t kPositiveZeroBin = 0x8000u >> kShift;
    return threshold_bin - kNegativeZeroBin <= kPositiveZeroBin - kNegativeZeroBin;
}

template<uint32_t kHistBits>
SGL_DEVICE bool needs_exact_coarse_classification(uint32_t threshold_bin) {
    constexpr uint32_t kShift = 16u - kHistBits;
    // The edge bins touch +/-inf or the canonical NaN bin. Numeric comparisons
    // cannot reproduce their coarse-key classification.
    constexpr uint32_t kNegativeInfBin      = 0x03ffu >> kShift;
    constexpr uint32_t kPositiveInfBin      = 0xfc00u >> kShift;
    constexpr uint32_t kFiniteInteriorBegin = kNegativeInfBin + 1u;
    constexpr uint32_t kFiniteInteriorSize  = kPositiveInfBin - kFiniteInteriorBegin;
    // Unsigned wrap makes bins <= kNegativeInfBin land above the interior
    // size, combining the two edge comparisons into one.
    return is_signed_zero_threshold_bin<kHistBits>(threshold_bin)
           || threshold_bin - kFiniteInteriorBegin >= kFiniteInteriorSize;
}

// Exact fallback for candidate-buffer overflow or canonical NaN bins. Select
// by score then index while rescanning the threshold interval, or the whole row
// when FP16 NaN canonicalization loses the ordering of the exact score keys.
template<uint32_t kHistBits>
SGL_DEVICE void stable_exact_boundary_scan_topk(const TopKProblem&                        problem,
                                                typename base::TopKConfig::TieHandleSmem* smem,
                                                uint32_t                                  threshold_bin,
                                                uint32_t                                  output_base) {
    const uint32_t tx = threadIdx.x;
    if (output_base >= problem.topk) {
        return;
    }
    const uint32_t remaining_topk = problem.topk - output_base;
    const auto     in_interval    = [threshold_bin](float value, uint32_t) {
        // FP32->FP16 canonicalizes every NaN sign/payload into the highest
        // coarse bin. Rescan the whole row so finite values can outrank
        // negative NaNs according to their exact score key.
        if (threshold_bin == (1u << kHistBits) - 1u) {
            return true;
        }
        return in_threshold_bin<kHistBits>(value, threshold_bin);
    };
    // Repeated scores dominate the overflow path (including test-only KV).
    // Probe an exact key, then prove its rank over the entire valid interval;
    // sampling alone never decides membership. Mixed rows retain radix select.
    uint32_t threshold_score_key = 0;
    bool pivot_ready = false;
    for (uint32_t sample = 0; sample < 4; ++sample) {
        const uint32_t idx = (uint64_t(problem.seq_len) * sample) / 4;
        const float value = problem.in[idx];
        if (!pivot_ready && in_interval(value, idx)) {
            threshold_score_key = stable_score_key(value);
            pivot_ready = true;
        }
    }
    if (pivot_ready) {
        if (tx == 0) { smem->counter = 0; smem->counter_final = 0; smem->match._pad = 0xffffffffu; }
        __syncthreads();
        uint32_t above = 0, equal = 0, first_equal = 0xffffffffu;
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.in[idx];
            if (in_interval(value, idx)) {
                const uint32_t key = stable_score_key(value);
                above += key > threshold_score_key;
                equal += key == threshold_score_key;
                if (key == threshold_score_key) first_equal = min(first_equal, idx);
            }
        }
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            above += __shfl_down_sync(0xffffffffu, above, offset);
            equal += __shfl_down_sync(0xffffffffu, equal, offset);
            first_equal = min(first_equal, __shfl_down_sync(0xffffffffu, first_equal, offset));
        }
        if (tx % kWarpSize == 0) {
            atomicAdd(&smem->counter, above);
            atomicAdd(&smem->counter_final, equal);
            atomicMin(&smem->match._pad, first_equal);
        }
        __syncthreads();
        pivot_ready = smem->counter < remaining_topk
                      && smem->counter + smem->counter_final >= remaining_topk;
        __syncthreads();
    }
    if (!pivot_ready) {
        threshold_score_key = radix_select_problem(
            problem, remaining_topk, smem, in_interval,
            [](float value, uint32_t) { return stable_score_key(value); });
    }

    if (!pivot_ready) {
        if (tx == 0) {
            smem->counter       = 0;
            smem->counter_final = 0;
            smem->match._pad = 0xffffffffu;
        }
        __syncthreads();
        uint32_t first_equal = 0xffffffffu;
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.in[idx];
            if (!in_interval(value, idx)) {
                continue;
            }
            const uint32_t key = stable_score_key(value);
            if (key > threshold_score_key) {
                warp_aggregated_atomic_add(&smem->counter, 1u);
            } else if (key == threshold_score_key) {
                warp_aggregated_atomic_add(&smem->counter_final, 1u);
                first_equal = min(first_equal, idx);
            }
        }
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            first_equal = min(first_equal, __shfl_down_sync(0xffffffffu, first_equal, offset));
        }
        if (tx % kWarpSize == 0) atomicMin(&smem->match._pad, first_equal);
        __syncthreads();
    }
    const uint32_t first_equal = smem->match._pad;
    const uint32_t exact_above = smem->counter;
    const uint32_t exact_equal = smem->counter_final;
    const uint32_t need_equal  = remaining_topk - exact_above;
    // All warps must snapshot the count before thread 0 reuses it for
    // emission. Otherwise later warps can observe zero and overwrite the
    // strictly-greater outputs when they emit the threshold-score ties.
    __syncthreads();

    if (tx == 0) {
        smem->counter = 0;
    }
    __syncthreads();
    for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
        const float value = problem.in[idx];
        if (in_interval(value, idx) && stable_score_key(value) > threshold_score_key) {
            const uint32_t pos = warp_aggregated_atomic_add(&smem->counter, 1u);
            problem.emit(output_base + pos, idx);
        }
    }
    __syncthreads();

    if (exact_equal <= need_equal) {
        if (tx == 0) {
            smem->counter_final = 0;
        }
        __syncthreads();
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.in[idx];
            if (in_interval(value, idx) && stable_score_key(value) == threshold_score_key) {
                const uint32_t pos = warp_aggregated_atomic_add(&smem->counter_final, 1u);
                problem.emit(output_base + exact_above + pos, idx);
            }
        }
        return;
    }

    // Equal keys are selected by increasing relative index. A deterministic
    // block prefix can stop once K are emitted, avoiding four full index-radix
    // scans when a long row contains a large repeated-score boundary.
    // Sparse boundaries retain radix selection: walking many nearly empty
    // tiles would add block barriers without improving the selection work.
    if (exact_equal < problem.seq_len / 8) {
        const uint32_t threshold_index_key = radix_select_problem(
            problem, need_equal, smem,
            [=](float value, uint32_t idx) {
                return in_interval(value, idx) && stable_score_key(value) == threshold_score_key;
            }, [](float, uint32_t idx) { return 0xffffffffu - idx; });
        if (tx == 0) smem->counter_final = 0;
        __syncthreads();
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.in[idx];
            if (in_interval(value, idx) && stable_score_key(value) == threshold_score_key
                && 0xffffffffu - idx >= threshold_index_key) {
                const uint32_t pos = warp_aggregated_atomic_add(&smem->counter_final, 1u);
                problem.emit(output_base + exact_above + pos, idx);
            }
        }
        return;
    }
    uint32_t selected = 0;
    for (uint32_t begin = first_equal / kBlockSize * kBlockSize;
         begin < problem.seq_len && selected < need_equal; begin += kBlockSize) {
        const uint32_t idx = begin + tx;
        bool match = false;
        if (idx < problem.seq_len) {
            const float value = problem.in[idx];
            match = in_interval(value, idx) && stable_score_key(value) == threshold_score_key;
        }
        const uint32_t prefix = base::TopKConfig::block_exclusive_prefix(
            uint32_t(match), smem->warp_sum, &smem->total_scratch[0]);
        const uint32_t count = smem->total_scratch[0];
        if (match && selected + prefix < need_equal) {
            problem.emit(output_base + exact_above + selected + prefix, idx);
        }
        selected += count;
        __syncthreads();
    }
}

// Reuse the GLM5.3 cooperative histogram/collection path while retaining
// GLM5.4's exact score-bit ordering and smallest-index tie selection.
struct StableClusterTiePolicy {
    template<uint32_t Bits>
    SGL_DEVICE static bool needs_exact(uint32_t threshold) {
        return needs_exact_coarse_classification<Bits>(threshold);
    }
    template<uint32_t Bits>
    SGL_DEVICE static void exact(const TopKProblem& problem,
                                 base::TopKConfig::TieHandleSmem* smem,
                                 uint32_t threshold, uint32_t output_base, bool full_row) {
        stable_exact_boundary_scan_topk<Bits>(
            problem, smem, full_row ? (1u << Bits) - 1u : threshold, output_base);
    }
    SGL_DEVICE static void handle(const TieValue* ties, const TopKProblem& problem,
                                  uint32_t output_base, uint32_t count, uint32_t remaining,
                                  base::TopKConfig::TieHandleSmem* smem) {
        stable_handle_tie(ties, problem, output_base, count, remaining, smem);
    }
};

template<uint32_t kLocalVecs_>
struct TopKRegister: base::TopKRadixBase<12> {
    static constexpr uint32_t kLocalVecs = kLocalVecs_;
    static constexpr uint32_t kMaxSeqLen = kBlockSize * base::TopKRadixBase<12>::kVecSize * kLocalVecs;
    using Base                           = base::TopKRadixBase<12>;
    using Smem                           = Base::Smem;
    using vec_t                          = typename Base::vec_t;

    template<bool kAlignedInput>
    SGL_DEVICE static void forward(const TopKProblem problem, void* raw_smem) {
        const uint32_t          tx   = threadIdx.x;
        auto*                   smem = static_cast<Smem*>(raw_smem);
        typename Smem::kHistVec hist_vec;
        hist_vec.fill(0);
        smem->hist_vecs[tx] = hist_vec;
        if (tx == 0) {
            smem->count_eq = 0;
            smem->count_gt = 0;
        }
        __syncthreads();

        constexpr uint32_t kVecSize   = Base::kVecSize;
        const uint32_t     num_full   = problem.seq_len / kVecSize;
        const uint32_t     tail_start = num_full * kVecSize;
        const uint32_t     tail       = problem.seq_len - tail_start;
        const bool         owns_tail  = tx >= kBlockSize - tail;
        float              tail_value = 0.0f;

        vec_t local_vecs[kLocalVecs];
#pragma unroll
        for (uint32_t i = 0; i < kLocalVecs; ++i) {
            const uint32_t vi = tx + kBlockSize * i;
            if (vi >= num_full) {
                break;
            }
            if constexpr (kAlignedInput) {
                local_vecs[i].load(problem.in, vi);
            } else {
                local_vecs[i].load_unaligned(problem.in, vi);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < kLocalVecs; ++i) {
            const uint32_t vi = tx + kBlockSize * i;
            if (vi >= num_full) {
                break;
            }
#pragma unroll
            for (uint32_t j = 0; j < kVecSize; ++j) {
                atomicAdd(&smem->histogram[base::extract_coarse_bin<Base::kHistBits>(local_vecs[i][j])], 1u);
            }
        }
        if (owns_tail) {
            const uint32_t idx = tail_start + tx - (kBlockSize - tail);
            tail_value         = problem.in[idx];
            atomicAdd(&smem->histogram[base::extract_coarse_bin<Base::kHistBits>(tail_value)], 1u);
        }
        __syncthreads();

        // Snapshot before find_threshold's barriers: tie scratch aliases the
        // histogram, so every warp must read this before exact selection starts.
        constexpr uint32_t kNaNBin  = (1u << Base::kHistBits) - 1u;
        const bool         has_nans = smem->histogram[kNaNBin] != 0;
        Base::find_threshold(problem.topk, problem.seq_len, smem);
        if (__builtin_expect(has_nans, false)) {
            stable_exact_boundary_scan_topk<Base::kHistBits>(problem, &smem->tie.handle, kNaNBin, 0u);
            return;
        }
        const uint32_t threshold_bin               = smem->threshold_bin;
        const float    v_hi                        = base::coarse_bin_lower_bound<Base::kHistBits>(threshold_bin + 1u);
        const float    v_lo                        = base::coarse_bin_lower_bound<Base::kHistBits>(threshold_bin);
        const bool     exact_coarse_classification = needs_exact_coarse_classification<Base::kHistBits>(threshold_bin);
        const uint32_t topk                        = problem.topk;
        const auto     collect_above               = [&](uint32_t idx) {
            const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
            if (pos < topk) {
                problem.emit(pos, idx);
            }
        };
        const auto collect_equal = [&](float value, uint32_t idx) {
            const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
            if (pos < kMaxNumTie) {
                smem->tie.values[pos] = {value, idx};
            }
        };
        const auto collect_by_bin = [&](float value, uint32_t idx) {
            const uint32_t bin = base::extract_coarse_bin<Base::kHistBits>(value);
            if (bin > threshold_bin) {
                collect_above(idx);
            } else if (bin == threshold_bin) {
                collect_equal(value, idx);
            }
        };
        const auto collect_by_boundary = [&](float value, uint32_t idx) {
            if (value >= v_hi) {
                collect_above(idx);
            } else if (value >= v_lo) {
                collect_equal(value, idx);
            } else if (base::is_nan(value)) {
                const uint32_t bin = base::extract_coarse_bin<Base::kHistBits>(value);
                if (bin > threshold_bin) {
                    collect_above(idx);
                } else if (bin == threshold_bin) {
                    collect_equal(value, idx);
                }
            }
        };
        const auto collect_inputs = [&](const auto& collect) {
#pragma unroll
            for (uint32_t i = 0; i < kLocalVecs; ++i) {
                const uint32_t vi = tx + kBlockSize * i;
                if (vi >= num_full) {
                    break;
                }
                const uint32_t base_idx = vi * kVecSize;
#pragma unroll
                for (uint32_t j = 0; j < kVecSize; ++j) {
                    collect(local_vecs[i][j], base_idx + j);
                }
            }
            if (owns_tail) {
                collect(tail_value, tail_start + tx - (kBlockSize - tail));
            }
        };
        if (__builtin_expect(exact_coarse_classification, false)) {
            collect_inputs(collect_by_bin);
        } else {
            collect_inputs(collect_by_boundary);
        }
        __syncthreads();

        const uint32_t above_count = smem->count_gt;
        const uint32_t equal_count = smem->count_eq;
        if (equal_count > kMaxNumTie) {
            if (above_count < topk) {
                stable_exact_boundary_scan_topk<Base::kHistBits>(
                    problem, &smem->tie.handle, threshold_bin, above_count);
            }
            return;
        }
        stable_handle_tie(smem->tie.values,
                          problem,
                          above_count,
                          equal_count,
                          above_count < topk ? topk - above_count : 0u,
                          &smem->tie.handle);
    }
};

struct TopKStreaming: TopKRegister<2> {
    static constexpr uint32_t kMaxSeqLen = std::numeric_limits<uint32_t>::max();

    template<bool kAlignedInput>
    SGL_DEVICE static void forward(const TopKProblem problem, void* raw_smem) {
        const uint32_t          tx   = threadIdx.x;
        auto*                   smem = static_cast<Smem*>(raw_smem);
        typename Smem::kHistVec hist_vec;
        hist_vec.fill(0);
        smem->hist_vecs[tx] = hist_vec;
        if (tx == 0) {
            smem->count_eq = 0;
            smem->count_gt = 0;
        }
        __syncthreads();

        Base::template for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float value, uint32_t) {
            atomicAdd(&smem->histogram[base::extract_coarse_bin<Base::kHistBits>(value)], 1u);
        });
        __syncthreads();
        // Snapshot before find_threshold's barriers: tie scratch aliases the
        // histogram, so every warp must read this before exact selection starts.
        constexpr uint32_t kNaNBin  = (1u << Base::kHistBits) - 1u;
        const bool         has_nans = smem->histogram[kNaNBin] != 0;
        const float first = problem.in[0];
        const bool one_coarse_bin =
            smem->histogram[base::extract_coarse_bin<Base::kHistBits>(first)] == problem.seq_len;
        Base::find_threshold(problem.topk, problem.seq_len, smem);
        // A uniform-score row has an exact answer: the first K relative
        // indices. Only probe rows already known to occupy one coarse bin;
        // ordinary mixed-score rows do not incur another input scan.
        if (__builtin_expect(one_coarse_bin, false)) {
            bool different = false;
            Base::template for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float value, uint32_t) {
                different |= __float_as_uint(value) != __float_as_uint(first);
            });
            if (!__syncthreads_or(different)) {
                for (uint32_t i = tx; i < problem.topk; i += kBlockSize) {
                    problem.emit(i, i);
                }
                return;
            }
        }
        if (__builtin_expect(has_nans, false)) {
            stable_exact_boundary_scan_topk<Base::kHistBits>(problem, &smem->tie.handle, kNaNBin, 0u);
            return;
        }

        const uint32_t threshold_bin               = smem->threshold_bin;
        const float    v_hi                        = base::coarse_bin_lower_bound<Base::kHistBits>(threshold_bin + 1u);
        const float    v_lo                        = base::coarse_bin_lower_bound<Base::kHistBits>(threshold_bin);
        const bool     exact_coarse_classification = needs_exact_coarse_classification<Base::kHistBits>(threshold_bin);
        const uint32_t topk                        = problem.topk;
        const auto     collect_above               = [&](uint32_t idx) {
            const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
            if (pos < topk) {
                problem.emit(pos, idx);
            }
        };
        const auto collect_equal = [&](float value, uint32_t idx) {
            const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
            if (pos < kMaxNumTie) {
                smem->tie.values[pos] = {value, idx};
            }
        };
        if (__builtin_expect(exact_coarse_classification, false)) {
            Base::template for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float value, uint32_t idx) {
                const uint32_t bin = base::extract_coarse_bin<Base::kHistBits>(value);
                if (bin > threshold_bin) {
                    collect_above(idx);
                } else if (bin == threshold_bin) {
                    collect_equal(value, idx);
                }
            });
        } else {
            Base::template for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float value, uint32_t idx) {
                if (value >= v_hi) {
                    collect_above(idx);
                } else if (value >= v_lo) {
                    collect_equal(value, idx);
                } else if (base::is_nan(value)) {
                    const uint32_t bin = base::extract_coarse_bin<Base::kHistBits>(value);
                    if (bin > threshold_bin) {
                        collect_above(idx);
                    } else if (bin == threshold_bin) {
                        collect_equal(value, idx);
                    }
                }
            });
        }
        __syncthreads();

        const uint32_t above_count = smem->count_gt;
        const uint32_t equal_count = smem->count_eq;
        if (equal_count > kMaxNumTie) {
            if (above_count < topk) {
                stable_exact_boundary_scan_topk<Base::kHistBits>(
                    problem, &smem->tie.handle, threshold_bin, above_count);
            }
            return;
        }
        stable_handle_tie(smem->tie.values,
                          problem,
                          above_count,
                          equal_count,
                          above_count < topk ? topk - above_count : 0u,
                          &smem->tie.handle);
    }
};

}  // namespace device::topk_tie_break
