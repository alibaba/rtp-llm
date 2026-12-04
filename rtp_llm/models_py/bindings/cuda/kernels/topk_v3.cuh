/// \file topk_impl.cuh
/// \brief GLM5 (DSA indexer) top-k implementation classes.
///
/// This header holds ONLY the device-side implementation classes + helpers; the
/// `__global__` kernels and the host dispatcher live in csrc/deepseek_v4/topk_v2.cuh.
///
/// Design notes:
///  - top-k (`topk`) is a *runtime* value (<= kMaxTopK = 2048), never a
///    compile-time constant.
///  - the output is the page-table transform of the selected raw indices
///    (`TopKProblem::emit` then `transform_output`).
///  - each block reads its own `seq_len` (per-batch ragged lengths) -- the host
///    launches one universal kernel and dispatches per block.
///  - the standalone launcher instantiates 2/4/8-CTA cluster variants.
///
/// Algorithm: fp16 coarse histogram -> threshold bin -> fp32-boundary collect ->
/// exact radix tie-break.

#pragma once

#include "topk_v3_compat.cuh"

#include <cfloat>
#include <cooperative_groups.h>
#include <cstdint>
#include <limits>

namespace device::topk {

namespace cg = cooperative_groups;

/// sgl_kernel names the warp size `kWarpThreads`; alias it locally as `kWarpSize`.
inline constexpr uint32_t kWarpSize = kWarpThreads;

// ---------------------------------------------------------------------------
// Shared-memory storage sized/aligned for several impl `Smem` types
// ---------------------------------------------------------------------------

/// Compile-time max over a non-empty pack (avoids an <algorithm> dependency).
template<typename T>
constexpr T ct_max(T a) {
    return a;
}
template<typename T, typename... Ts>
constexpr T ct_max(T a, Ts... rest) {
    const T m = ct_max(rest...);
    return a > m ? a : m;
}

/// Static shared-memory buffer sized + aligned to hold any one of the given
/// impl `Smem` types. A kernel that dispatches across several paths (e.g. the
/// main kernel runs Register or Streaming implementations) declares one
/// `__shared__ MaxSmem<...> smem` and hands `&smem` to whichever forward() it
/// calls -- instead of hand-picking "the largest" type and relying on it
/// staying the largest. `&smem` converts to the `void*` the forwards expect;
/// the buffer is aligned to the strictest member, so the cast is well-aligned.
template<typename... Smems>
struct MaxSmem {
    static constexpr size_t kSize  = ct_max(sizeof(Smems)...);
    static constexpr size_t kAlign = ct_max(alignof(Smems)...);
    alignas(kAlign) uint8_t storage[kSize];
};

// ---------------------------------------------------------------------------
// Order-preserving float -> integer key extraction
// ---------------------------------------------------------------------------

SGL_DEVICE uint32_t extract_exact_bin(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

SGL_DEVICE bool is_nan(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u;
}

SGL_DEVICE bool above_coarse_threshold(float x, float upper) {
    // The boundary above +inf (and every NaN bin) saturates at FLT_MAX
    // or overflows to +inf. Only NaNs rank above either boundary.
    return is_nan(x) || (upper < FLT_MAX && x >= upper);
}

SGL_DEVICE bool in_coarse_threshold(float x, float lower, float upper) {
    // A saturated upper boundary includes +inf in the final numeric bin.
    return x >= lower && (upper >= FLT_MAX || x < upper);
}

template<uint32_t kBits>
SGL_DEVICE uint32_t extract_coarse_bin(float x) {
    static_assert(0 < kBits && kBits < 15);
    const auto     hx   = cast<fp16_t>(x);
    // Collection uses numeric comparisons, where +0 and -0 are equal.
    // Keep their coarse histogram bin identical to avoid over-emitting zeros.
    const uint16_t bits = x == 0.0f ? 0u : *reinterpret_cast<const uint16_t*>(&hx);
    if ((bits & 0x7fffu) > 0x7c00u)
        return (1u << kBits) - 1u;
    const uint16_t key = (bits & 0x8000) ? ~bits : bits | 0x8000;
    return key >> (16 - kBits);
}

// Smallest fp32 value `v` for which `extract_coarse_bin<kBits>(v) >= bin`, i.e. the
// lower fp32 boundary of coarse bin `bin`. Because `extract_coarse_bin` is monotonic
// non-decreasing in its argument, the collect pass can classify an element with two
// fp32 comparisons against these boundaries instead of recomputing the fp16 bin --
// removing the F2F conversion and bit-twiddle from the (compute-bound) second pass.
// Returns -inf for bin 0 (everything qualifies) and +inf for bins past the top.
template<uint32_t kBits>
SGL_DEVICE float coarse_bin_lower_bound(uint32_t bin) {
    constexpr uint32_t kShift = 16 - kBits;
    const uint32_t     key    = bin << kShift;  // ordered16 key at the low edge of `bin`
    // ordered16 -> fp16 value (inverse of the transform in extract_coarse_bin);
    // finite keys only.
    const auto to_finite_val = [](uint32_t okey) -> float {
        const uint16_t ob = static_cast<uint16_t>(okey);
        const uint16_t hb = (ob & 0x8000) ? static_cast<uint16_t>(ob ^ 0x8000) : static_cast<uint16_t>(~ob);
        return cast<float>(*reinterpret_cast<const fp16_t*>(&hb));
    };
    // Fast path, hoisted above the per-key special cases so both keys are
    // range-checked at once: `key` and `key - 1` both land in the finite band
    // [0x0401, 0xFBFF] -- every boundary a finite-score threshold produces.
    // fp16 rounds to nearest, so the fp32 boundary is the midpoint between the
    // fp16 values at `key` and `key - 1`, adjusted for ties-to-even below.
    // The two conversions are independent and can issue in parallel.
    if (key - 0x0401u <= 0xFBFFu - 0x0401u && bin < (1u << kBits)) {
        const float midpoint = 0.5f * (to_finite_val(key) + to_finite_val(key - 1));
        // On the negative side the lower ordered key has the even FP16
        // significand. An exact midpoint rounds to that preceding bin, so the
        // inclusive FP32 lower bound is the next representable value above it.
        // This midpoint is finite and is strictly negative for negative keys.
        // Decrementing its IEEE-754 bits advances it toward zero without the
        // general nextafterf special-case checks on this hot path.
        return __uint_as_float(__float_as_uint(midpoint) - static_cast<uint32_t>(key < 0x8000u));
    }
    // Slow path: an edge of `bin` touches the +/-inf keys or NaN key space.
    // The ordered-key line is: [0, 0x03FF) negative-NaN space, 0x03FF = -inf,
    // [0x0400, 0xFC00) finite, 0xFC00 = +inf, (0xFC00, 0xFFFF] positive-NaN
    // space. Treat the +/-inf keys as +/-65536 (one ideal step past fp16 max,
    // so the midpoint lands exactly on +/-65520 -- the fp32->fp16
    // round-to-nearest overflow threshold) and saturate NaN-space keys, keeping
    // the returned boundaries finite-or-inf and monotone. Otherwise a threshold
    // bin at/next to the inf bin gets NaN boundaries, the collect pass matches
    // nothing, and rows whose scores contain >= topk (+/-)inf or >65504 values
    // come back short -- the padded slots then illegal-address downstream.
    if (bin == 0)
        return -FLT_MAX;
    if (bin >= (1u << kBits))
        return FLT_MAX;
    const auto to_val = [&](uint32_t okey) -> float {
        constexpr float k_Inf = std::numeric_limits<float>::infinity();
        if (okey < 0x03FFu)
            return -k_Inf;
        if (okey == 0x03FFu)
            return -65536.0f;
        if (okey == 0xFC00u)
            return 65536.0f;
        if (okey > 0xFC00u)
            return FLT_MAX;
        return to_finite_val(okey);
    };
    const float midpoint = 0.5f * (to_val(key) + to_val(key - 1));
    return midpoint < 0.0f && midpoint > -std::numeric_limits<float>::infinity() ? nextafterf(midpoint, FLT_MAX) :
                                                                                   midpoint;
}

// Numeric comparisons cannot distinguish signed-zero bins or reproduce
// the canonical NaN bin. Scan exact FP32 keys when the threshold touches
// these bins (including finite scores that round to FP16 infinity).
template<uint32_t kHistBits>
SGL_DEVICE bool coarse_bin_needs_exact_scan(uint32_t bin) {
    constexpr uint32_t shift         = 16u - kHistBits;
    constexpr uint32_t negative_zero = 0x7fffu >> shift;
    constexpr uint32_t positive_zero = 0x8000u >> shift;
    constexpr uint32_t finite_begin  = (0x03ffu >> shift) + 1u;
    constexpr uint32_t finite_size   = (0xfc00u >> shift) - finite_begin;
    return bin - negative_zero <= positive_zero - negative_zero || bin - finite_begin >= finite_size;
}

SGL_DEVICE uint32_t warp_inclusive_sum(uint32_t lane_id, uint32_t val) {
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFF, val, offset);
        if (lane_id >= offset)
            val += n;
    }
    return val;
}

SGL_DEVICE uint32_t warp_sum_bool(bool pred, uint32_t mask = 0xFFFFFFFF) {
    return __popc(__ballot_sync(mask, pred));
}

struct alignas(8) TieValue {
    float                            value;
    uint32_t                         idx;
    inline static constexpr TieValue invalid() {
        // A padding element must sort below every legal FP32 value.  -FLT_MAX is
        // greater than -inf and therefore corrupts ranks when -inf is selected.
        return TieValue{-std::numeric_limits<float>::infinity(), 0xFFFFFFFFu};
    }
};

// ---------------------------------------------------------------------------
// Per-batch problem description + page-table transform sink
// ---------------------------------------------------------------------------

SGL_DEVICE int32_t page_to_indices(const int32_t* __restrict__ page_table, uint32_t i, uint32_t page_bits) {
    const uint32_t mask = (1u << page_bits) - 1u;
    return (page_table[i >> page_bits] << page_bits) | (i & mask);
}

/// One batch element's worth of work. `emit(pos, raw_idx)` writes the selected raw
/// index to output slot `pos`; `transform_output` then applies the page-table
/// transform in a separate pass (and records the raw index in `raw_out` if set).
template<typename Score>
struct TopKProblemT {
    const Score* __restrict__ in;
    int32_t* __restrict__ out;      // page_indices [topk]
    int32_t* __restrict__ raw_out;  // optional raw (pre-transform) indices [topk]; nullptr if unused
    const int32_t* __restrict__ page_table;
    uint32_t topk;
    uint32_t seq_len;
    uint32_t page_bits;

    SGL_DEVICE float load(uint32_t idx) const {
        return cast<float>(in[idx]);
    }

    // Write the raw selected index; the page-table transform is applied afterwards
    // by transform_output() in a separate, pipelined pass. Keeping the per-element
    // page_table gather off the atomic-serialized scatter loop is measurably faster
    // for both short and long context.
    SGL_DEVICE void emit(uint32_t pos, uint32_t raw_idx) const {
        out[pos] = static_cast<int32_t>(raw_idx);
    }
    SGL_DEVICE void transform_output(uint32_t t, int32_t raw) const {
        if (raw_out != nullptr)
            raw_out[t] = raw;
        out[t] = raw < 0 ? -1 : page_to_indices(page_table, raw, page_bits);
    }
};

// Preserve the FP32 interface used by candidate-only JIT kernels.
using TopKProblem = TopKProblemT<float>;

// ---------------------------------------------------------------------------
// Shared configuration + tie handling (exact radix select on the threshold bin)
// ---------------------------------------------------------------------------

struct TopKConfig {
    static constexpr uint32_t kMaxTopK   = 2048;
    static constexpr uint32_t kBlockSize = 1024;
    static constexpr uint32_t kOccupancy = 2;
    static constexpr uint32_t kNumWarps  = kBlockSize / kWarpSize;
    // kMaxNumTie must be >= kMaxTopK: the collect pass keeps at most kMaxNumTie
    // threshold-bin candidates, and up to `topk` output slots may have to be
    // filled from them (above_count can be 0, e.g. heavily tied or all-inf
    // scores). A smaller cap leaves slots that handle_tie can only pad, and
    // padded slots inside the first min(seq_len, topk) entries are dereferenced
    // by downstream sparse attention.
    static constexpr uint32_t kMaxNumTie = 2048;
    static constexpr uint32_t kRadixSize = 1 << 8;
    static constexpr uint32_t kTopKItems = (kMaxTopK + kBlockSize - 1) / kBlockSize;
    // tie candidates owned per thread in the strided handle_tie loops
    static constexpr uint32_t kTieItems = kMaxNumTie / kBlockSize;
    static_assert(kMaxNumTie >= kMaxTopK && kMaxNumTie % kBlockSize == 0 && kBlockSize % kNumWarps == 0);

    struct TieHandleSmem {
        struct alignas(16) MatchBin {
            uint32_t bin;
            uint32_t above_count;
            uint32_t equal_count;
            uint32_t _pad = 0;
        };
        alignas(128) uint32_t counter;
        alignas(128) uint32_t counter_final;
        // Deterministic-scatter scratch: block totals land here (shared) because
        // radix_tie_select consumes them from thread 0, not from the thread that
        // the prefix helper designates as the total writer.
        uint32_t total_scratch[2];
        MatchBin match;
        uint32_t warp_sum[kNumWarps];
        uint32_t histogram[2][kRadixSize];
    };

    /// Deterministic block-wide exclusive prefix over one uint32 per thread,
    /// in thread order. Replaces atomicAdd-assigned scatter positions: those
    /// followed SM arrival order, so the emitted output order (and, at the
    /// top-k boundary, tie membership) differed run to run for identical
    /// inputs. The op contract only promises an unspecified order, so pinning
    /// it is a tightening, not a break. ``warp_sum`` needs kNumWarps entries
    /// of scratch; the block total is stored through ``total``. Every thread
    /// must reach the call (it barriers).
    SGL_DEVICE static uint32_t block_exclusive_prefix(uint32_t val, uint32_t* warp_sum, uint32_t* total) {
        static_assert(kNumWarps == kWarpSize, "prefix assumes warp count == warp size");
        const uint32_t tx       = threadIdx.x;
        const uint32_t lane_id  = tx % kWarpSize;
        const uint32_t warp_id  = tx / kWarpSize;
        const uint32_t warp_inc = warp_inclusive_sum(lane_id, val);
        if (lane_id == kWarpSize - 1)
            warp_sum[warp_id] = warp_inc;
        __syncthreads();
        if (tx < kWarpSize) {
            warp_sum[lane_id] = warp_inclusive_sum(lane_id, warp_sum[lane_id]);
        }
        __syncthreads();
        const uint32_t prefix = (warp_id == 0 ? 0u : warp_sum[warp_id - 1]) + (warp_inc - val);
        if (tx == kBlockSize - 1)
            *total = prefix + val;
        __syncthreads();
        return prefix;
    }

    /// Exact fallback when the coarse threshold bin contains more candidates
    /// than the fixed shared-memory tie buffer can hold. Re-scan only that
    /// coarse value interval and skip any FP32 key bytes shared by both interval
    /// endpoints. Values above the interval have already been emitted.
    /// kFullRow also handles zero and non-finite coarse thresholds.
    template<bool kFullRow = false, typename Score>
    SGL_DEVICE static void exact_boundary_scan_topk(
        const TopKProblemT<Score>& problem, TieHandleSmem* smem, float v_lo, float v_hi, uint32_t output_base) {
        const uint32_t tx = threadIdx.x;
        if (tx == 0) {
            const uint32_t lo_key      = extract_exact_bin(v_lo);
            const uint32_t hi_key      = extract_exact_bin(v_hi >= FLT_MAX ? std::numeric_limits<float>::infinity() :
                                                                        nextafterf(v_hi, -FLT_MAX));
            uint32_t       prefix      = 0;
            uint32_t       first_round = 0;
#pragma unroll
            for (uint32_t round = 0; !kFullRow && round < 4; ++round) {
                const uint32_t shift   = 24u - round * 8u;
                const uint32_t lo_byte = (lo_key >> shift) & 0xffu;
                const uint32_t hi_byte = (hi_key >> shift) & 0xffu;
                if (lo_byte != hi_byte)
                    break;
                prefix |= lo_byte << shift;
                first_round = round + 1;
            }
            smem->match.bin         = prefix;
            smem->match.above_count = problem.topk - output_base;
            smem->match.equal_count = first_round;
        }
        __syncthreads();

#pragma unroll 1
        for (uint32_t round = smem->match.equal_count; round < 4; ++round) {
            if (tx < kRadixSize)
                smem->histogram[0][tx] = 0;
            __syncthreads();

            const uint32_t prefix = smem->match.bin;
            const uint32_t mask   = round == 0 ? 0u : (~0u << (32u - round * 8u));
            const uint32_t shift  = 24u - round * 8u;
            for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
                const float    value = problem.load(idx);
                const uint32_t key   = extract_exact_bin(value);
                if ((kFullRow || in_coarse_threshold(value, v_lo, v_hi)) && (key & mask) == prefix) {
                    atomicAdd(&smem->histogram[0][(key >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();

#pragma unroll 1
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

            const uint32_t remaining = smem->match.above_count;
            if (tx < kRadixSize) {
                const uint32_t count_ge = smem->histogram[0][tx];
                const uint32_t count_gt = tx + 1u < kRadixSize ? smem->histogram[0][tx + 1u] : 0u;
                if (count_ge >= remaining && count_gt < remaining) {
                    smem->match.equal_count = tx;
                }
            }
            __syncthreads();
            if (tx == 0) {
                const uint32_t threshold = smem->match.equal_count;
                const uint32_t count_gt  = threshold + 1u < kRadixSize ? smem->histogram[0][threshold + 1u] : 0u;
                smem->match.bin |= threshold << shift;
                smem->match.above_count -= count_gt;
            }
            __syncthreads();
        }

        const uint32_t pivot = smem->match.bin;
        // Deterministic emission: count per thread, take a thread-order block
        // prefix, then emit. The atomicAdd version ordered above-pivot elements
        // by SM arrival, which made run-to-run output order vary.
        uint32_t my_above = 0;
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.load(idx);
            if ((kFullRow || in_coarse_threshold(value, v_lo, v_hi)) && extract_exact_bin(value) > pivot) {
                ++my_above;
            }
        }
        __syncthreads();
        const uint32_t base_above = block_exclusive_prefix(my_above, smem->warp_sum, &smem->total_scratch[0]);
        uint32_t       run_above  = 0;
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.load(idx);
            if ((kFullRow || in_coarse_threshold(value, v_lo, v_hi)) && extract_exact_bin(value) > pivot) {
                problem.emit(output_base + base_above + run_above++, idx);
            }
        }
        __syncthreads();
        // Threshold-bin ties fill the remaining slots in the same deterministic
        // thread order instead of SM arrival order, so tie membership is
        // reproducible run to run.
        uint32_t my_eq = 0;
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.load(idx);
            if ((kFullRow || in_coarse_threshold(value, v_lo, v_hi)) && extract_exact_bin(value) == pivot) {
                ++my_eq;
            }
        }
        __syncthreads();
        const uint32_t base_eq = block_exclusive_prefix(my_eq, smem->warp_sum, &smem->total_scratch[1]);
        uint32_t       run_eq  = 0;
        for (uint32_t idx = tx; idx < problem.seq_len; idx += kBlockSize) {
            const float value = problem.load(idx);
            if ((kFullRow || in_coarse_threshold(value, v_lo, v_hi)) && extract_exact_bin(value) == pivot) {
                const uint32_t pos = output_base + smem->total_scratch[0] + base_eq + run_eq++;
                if (pos < problem.topk) {
                    problem.emit(pos, idx);
                }
            }
        }
        __syncthreads();
    }

    /// Resolve the threshold bin's ties exactly. `base` is the number of strictly
    /// "above" elements already emitted (final output starts at slot `base`);
    /// `topk` here is the number of remaining slots to fill (== global_topk - base).
    template<typename Score>
    SGL_DEVICE static void handle_tie(  //
        const TieValue*            tie_buffer,
        const TopKProblemT<Score>& problem,
        const uint32_t             base,
        const uint32_t             num_ties,
        const uint32_t             topk,
        TieHandleSmem*             smem) {
        constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {
            return (a.value > b.value) || (a.value == b.value && a.idx < b.idx);
        };
        const auto tx      = threadIdx.x;
        const auto lane_id = tx % kWarpSize;
        const auto warp_id = tx / kWarpSize;
        static_assert(kNumWarps == kWarpSize);

        if (num_ties <= topk) {
            for (uint32_t t = tx; t < num_ties; t += kBlockSize) {
                problem.emit(base + t, tie_buffer[t].idx);
            }
            for (uint32_t t = num_ties + tx; t < topk; t += kBlockSize) {
                problem.emit(base + t, base + t);
            }
        } else if (num_ties <= kWarpSize) {
            if (lane_id >= num_ties || warp_id >= num_ties)
                return;  // some threads are idle
            /// NOTE: use long long to avoid mask overflow when num_tie == 32
            const uint32_t mask   = (1ull << num_ties) - 1u;
            const auto     tie    = tie_buffer[lane_id];
            const auto     target = tie_buffer[warp_id];
            const auto     rank   = warp_sum_bool(is_greater(tie, target), mask);
            if (lane_id == 0 && rank < topk)
                problem.emit(base + rank, target.idx);
        } else if (num_ties <= kWarpSize * 2) {
            // 64 x 64 topk implementation: each thread takes 2 elements
            const auto warp_id_0 = warp_id;
            const auto warp_id_1 = warp_id + kWarpSize;
            const auto lane_id_1 = lane_id + kWarpSize;
            const auto invalid   = TieValue::invalid();
            const auto tie_0     = tie_buffer[lane_id];
            const auto tie_1     = lane_id_1 < num_ties ? tie_buffer[lane_id_1] : invalid;
            const auto target_0  = tie_buffer[warp_id_0];
            const auto target_1  = tie_buffer[warp_id_1];
            if (true) {  // NOTE: warp_id_0 <= kNumWarps < num_ties
                const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_0));
                const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_0));
                const auto rank   = rank_0 + rank_1;
                if (lane_id == 0 && rank < topk)
                    problem.emit(base + rank, target_0.idx);
            }
            if (warp_id_1 < num_ties) {
                const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_1));
                const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_1));
                const auto rank   = rank_0 + rank_1;
                if (lane_id == 0 && rank < topk)
                    problem.emit(base + rank, target_1.idx);
            }
        } else if (num_ties <= kWarpSize * 4) {
            // 128 x 128 topk implementation: each thread takes 4 elements and does local sort + merge
            const auto     invalid = TieValue::invalid();
            const TieValue tie[]   = {
                tie_buffer[lane_id + 0 * kWarpSize],
                tie_buffer[lane_id + 1 * kWarpSize],
                lane_id + 2 * kWarpSize < num_ties ? tie_buffer[lane_id + 2 * kWarpSize] : invalid,
                lane_id + 3 * kWarpSize < num_ties ? tie_buffer[lane_id + 3 * kWarpSize] : invalid,
            };
            const TieValue target[] = {
                tie_buffer[warp_id + 0 * kWarpSize],
                tie_buffer[warp_id + 1 * kWarpSize],
                tie_buffer[warp_id + 2 * kWarpSize],
                tie_buffer[warp_id + 3 * kWarpSize],
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= 2 && warp_id + i * kWarpSize >= num_ties)
                    break;
                uint32_t rank = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rank += warp_sum_bool(is_greater(tie[j], target[i]));
                }
                if (lane_id == 0 && rank < topk)
                    problem.emit(base + rank, target[i].idx);
            }
        } else if (num_ties <= kBlockSize) {
            // Common case: one candidate per thread.
            radix_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem);
        } else {
            // Rare overflow case (kBlockSize < num_ties <= kMaxNumTie), kept out of
            // the common path so it alone pays the multi-item register cost.
            radix_tie_select<kTieItems>(tie_buffer, problem, base, num_ties, topk, smem);
        }
    }

    /// Exact radix select over the tie candidates: each thread owns kItems
    /// strided elements (inactive beyond num_ties). Requires
    /// num_ties <= kItems * kBlockSize.
    template<uint32_t kItems, typename Score>
    SGL_DEVICE static void radix_tie_select(  //
        const TieValue*            tie_buffer,
        const TopKProblemT<Score>& problem,
        const uint32_t             base,
        const uint32_t             num_ties,
        const uint32_t             topk,
        TieHandleSmem*             smem) {
        const auto tx      = threadIdx.x;
        const auto lane_id = tx % kWarpSize;
        const auto warp_id = tx / kWarpSize;

        bool     active[kItems];
        uint32_t key[kItems];
        uint32_t idx[kItems];
        uint32_t write_pos[kItems];
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            const auto t   = tx + i * kBlockSize;
            active[i]      = t < num_ties;
            const auto tie = active[i] ? tie_buffer[t] : TieValue::invalid();
            key[i]         = extract_exact_bin(tie.value);
            idx[i]         = tie.idx;
            write_pos[i]   = topk;
        }
        uint32_t topk_remain = topk;
        if (tx < kRadixSize)
            smem->histogram[0][tx] = 0;
        if (tx == kRadixSize)
            smem->counter = smem->counter_final = 0;
        __syncthreads();
        uint32_t total_active = num_ties;

#pragma unroll
        for (int round = 0; round < 4; round++) {
            const uint32_t shift     = 24 - round * 8;
            const auto     hist_idx  = round % 2;
            const auto     histogram = smem->histogram[hist_idx];

#pragma unroll
            for (uint32_t i = 0; i < kItems; ++i) {
                if (active[i])
                    atomicAdd(&histogram[(key[i] >> shift) & 0xFFu], 1);
            }
            if (round < 3 && tx < kRadixSize) {
                smem->histogram[hist_idx ^ 1][tx] = 0;
            }
            __syncthreads();

            uint32_t hist_val = 0;
            uint32_t warp_inc = 0;
            if (tx < kRadixSize) {
                hist_val = histogram[tx];
                warp_inc = warp_inclusive_sum(lane_id, hist_val);
                if (lane_id == kWarpSize - 1)
                    smem->warp_sum[warp_id] = warp_inc;
            }
            __syncthreads();
            if (tx < kRadixSize) {
                const auto inter  = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
                const auto prefix = inter + warp_inc;       // inclusive prefix through this bin
                const auto above  = total_active - prefix;  // elements in bins ABOVE this one
                // 3. Find threshold bin
                if (above < topk_remain && above + hist_val >= topk_remain) {
                    smem->match = {tx, above, hist_val};
                }
            }
            __syncthreads();

            const auto [threshold_bin, above_count, equal_count, __] = smem->match;
            if (round < 3)
                total_active = equal_count;
            topk_remain -= above_count;

            // 4. Deterministic scatter: count this round's leavers per thread,
            // take a thread-order block prefix, then assign positions after the
            // running bases. The atomicAdd version ordered both the above-bin
            // leavers and the final-round ties by SM arrival, so the output order
            // and tie membership varied run to run for identical inputs.
            uint32_t n_leave = 0;
            uint32_t n_final = 0;
            uint32_t leave_slot[kItems];
            uint32_t final_slot[kItems];
#pragma unroll
            for (uint32_t i = 0; i < kItems; ++i) {
                leave_slot[i] = 0xFFFFFFFFu;
                final_slot[i] = 0xFFFFFFFFu;
                if (!active[i])
                    continue;
                const uint32_t bin = (key[i] >> shift) & 0xFFu;
                if (bin > threshold_bin) {
                    leave_slot[i] = n_leave++;
                    active[i]     = false;
                } else if (bin < threshold_bin) {
                    active[i] = false;
                } else if (round == 3) {
                    final_slot[i] = n_final++;
                }
            }
            __syncthreads();
            const uint32_t base_leave = block_exclusive_prefix(n_leave, smem->warp_sum, &smem->total_scratch[0]);
            const uint32_t base_final = block_exclusive_prefix(n_final, smem->warp_sum, &smem->total_scratch[1]);
#pragma unroll
            for (uint32_t i = 0; i < kItems; ++i) {
                if (leave_slot[i] != 0xFFFFFFFFu) {
                    write_pos[i] = smem->counter + base_leave + leave_slot[i];
                } else if (final_slot[i] != 0xFFFFFFFFu) {
                    write_pos[i] = topk - topk_remain + smem->counter_final + base_final + final_slot[i];
                }
                // bin == threshold && round < 3: stay active for next round
            }
            // Barrier before the running-base update: every thread must be done
            // reading smem->counter / smem->counter_final for this round.
            __syncthreads();
            if (tx == 0) {
                smem->counter += smem->total_scratch[0];
                smem->counter_final += smem->total_scratch[1];
            }
            __syncthreads();

            if (round == 3 || topk_remain == 0)
                break;
        }

#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            if (write_pos[i] < topk)
                problem.emit(base + write_pos[i], idx[i]);
        }
    }
};

// ---------------------------------------------------------------------------
// Radix base: histogram storage + input iteration + threshold-bin search
// ---------------------------------------------------------------------------

template<uint32_t kHistBits_>
struct TopKRadixBase: TopKConfig {
    static constexpr uint32_t kVecSize  = 4;
    static constexpr uint32_t kHistBits = kHistBits_;
    static constexpr uint32_t kHistSize = 1 << kHistBits;
    using vec_t                         = AlignedVector<float, kVecSize>;

    struct Smem {
        using kHistVec = AlignedVector<uint32_t, kHistSize / kBlockSize>;
        alignas(128) uint32_t count_eq;
        alignas(128) uint32_t count_gt;
        uint32_t threshold_bin;
        uint32_t warp_sum[kNumWarps];
        // The coarse histogram is dead once find_threshold() has published
        // threshold_bin, and the tie machinery only comes alive after that: the
        // collect pass fills tie.values, then handle_tie works over them with
        // tie.handle as scratch. Overlaying the two phases keeps the
        // kMaxNumTie-candidate buffer from growing the block's shared-memory
        // footprint. tie.handle and tie.values are live TOGETHER, so they sit
        // side by side inside the overlay, not in a union with each other.
        union {
            uint32_t histogram[kHistSize];
            kHistVec hist_vecs[kBlockSize];
            struct {
                TieHandleSmem handle;
                TieValue      values[kMaxNumTie];
            } tie;
        };
    };

protected:
    // Keep four elements per lane for both input dtypes, so dispatch, traversal,
    // ties and output order match FP32 TopK on an exact BF16-to-FP32 cast.
    // The FP32 specialization retains its original 16-byte vector load.
    template<bool kAlignedInput, typename Score>
    SGL_DEVICE static vec_t load_vector(const Score* in, uint32_t vi) {
        AlignedVector<Score, kVecSize> input;
        if constexpr (kAlignedInput) {
            input.load(in, vi);
        } else {
            input.load_unaligned(in, vi);
        }
        if constexpr (std::is_same_v<Score, float>) {
            return input;
        } else {
            vec_t result;
#pragma unroll
            for (uint32_t j = 0; j < kVecSize; ++j) {
                result[j] = cast<float>(input[j]);
            }
            return result;
        }
    }

    template<bool kAlignedInput, typename Score, typename F>
    SGL_DEVICE static void for_each_input(const Score* __restrict__ in, uint32_t seq_len, F&& fn) {
        const auto     tx       = threadIdx.x;
        const uint32_t num_full = seq_len / kVecSize;  // fully-in-bounds vectors

        vec_t    next_vec;
        uint32_t vi = tx;
        if (vi < num_full) {
            next_vec = load_vector<kAlignedInput>(in, vi);
        }
        while (vi < num_full) {
            const auto cur  = next_vec;
            const auto base = vi * kVecSize;
            vi += kBlockSize;
            if (vi < num_full) {
                next_vec = load_vector<kAlignedInput>(in, vi);
            }
#pragma unroll
            for (uint32_t j = 0; j < kVecSize; ++j) {
                fn(cur[j], base + j);
            }
        }

        // Tail: at most one partial vector, `rem` in [0, kVecSize).
        static_assert(kVecSize <= kBlockSize);  // ensure tail correctness
        const uint32_t tail_start = num_full * kVecSize;
        if (tx < seq_len - tail_start) {
            const auto idx = tail_start + tx;
            fn(cast<float>(in[idx]), idx);
        }
    }

    SGL_DEVICE static void find_threshold(const uint32_t topk, const uint32_t seq_len, Smem* smem) {
        const auto         tx     = threadIdx.x;
        constexpr uint32_t kItems = kHistSize / kBlockSize;
        uint32_t           orig[kItems];
        const auto         hist_vec      = smem->hist_vecs[tx];
        uint32_t           tmp_local_sum = 0;

#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            orig[i] = hist_vec[i];
            tmp_local_sum += orig[i];
        }

        const auto lane_id  = tx % kWarpSize;
        const auto warp_id  = tx / kWarpSize;
        const auto warp_inc = warp_inclusive_sum(lane_id, tmp_local_sum);
        const auto warp_exc = warp_inc - tmp_local_sum;
        if (lane_id == kWarpSize - 1)
            smem->warp_sum[warp_id] = warp_inc;

        __syncthreads();

        const auto tmp = smem->warp_sum[lane_id];
        // Exactly one bin satisfies: above < K && above + count >= K
        uint32_t prefix_sum = warp::reduce_sum(lane_id < warp_id ? tmp : 0);
        prefix_sum += warp_exc;
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            prefix_sum += orig[i];
            const auto above = seq_len - prefix_sum;
            if (above < topk && above + orig[i] >= topk) {
                smem->threshold_bin = tx * kItems + i;
            }
        }
        __syncthreads();
    }
};

// ---------------------------------------------------------------------------
// Register path: scores stay resident in registers across both passes (read
// once). Templated on kLocalVecs so the caller picks the smallest covering
// kernel -- a larger kLocalVecs raises kMaxSeqLen but its fixed-unrolled loop
// wastes work on shorter sequences.
// ---------------------------------------------------------------------------

template<uint32_t kLocalVecs_>
struct TopKRegister: TopKRadixBase<12> {
    static constexpr uint32_t kLocalVecs = kLocalVecs_;
    static constexpr uint32_t kMaxSeqLen = kBlockSize * kVecSize * kLocalVecs;
    using Smem                           = typename TopKRadixBase<12>::Smem;

    template<bool kUsePDL, bool kAlignedInput, typename Score>
    SGL_DEVICE static void forward(const TopKProblemT<Score> problem, void* _smem) {
        const auto tx   = threadIdx.x;
        const auto smem = static_cast<Smem*>(_smem);

        {
            Smem::kHistVec hist_vec;
            hist_vec.fill(0);
            smem->hist_vecs[tx] = hist_vec;
        }
        if (tx == 0) {
            smem->count_eq = 0;
            smem->count_gt = 0;
        }

        __syncthreads();
        PDLWaitPrimary<kUsePDL>();

        // A vector `vi` is fully in bounds iff vi < num_full; only full vectors are
        // vector-loaded (16B aligned, never straddling seq_len). The <kVecSize tail is
        // a scalar remainder on the LAST lanes (which own the fewest full vectors, so
        // it overlaps the busy lanes' extra vector). The full path has no per-element
        // bounds check, keeping register pressure low enough to hold all vectors.
        const uint32_t num_full   = problem.seq_len / kVecSize;
        const uint32_t tail_start = num_full * kVecSize;
        const uint32_t tail       = problem.seq_len - tail_start;

        // Phase 1: load full vectors + build histogram
        vec_t local_vecs[kLocalVecs];
#pragma unroll
        for (uint32_t i = 0; i < kLocalVecs; ++i) {
            const auto vi = tx + kBlockSize * i;
            if (vi >= num_full)
                break;
            local_vecs[i] = load_vector<kAlignedInput>(problem.in, vi);
        }
#pragma unroll
        for (uint32_t i = 0; i < kLocalVecs; ++i) {
            const auto vi = tx + kBlockSize * i;
            if (vi >= num_full)
                break;
#pragma unroll
            for (uint32_t j = 0; j < kVecSize; ++j)
                atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(local_vecs[i][j])], 1);
        }
        if (tx >= kBlockSize - tail) {
            const uint32_t idx = tail_start + tx - (kBlockSize - tail);
            atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(problem.load(idx))], 1);
        }
        __syncthreads();

        // Phase 2: Find the threshold bin
        find_threshold(problem.topk, problem.seq_len, smem);

        // Phase 3: collect by two fp32 boundaries (raw indices; transform applied later)
        const auto topk          = problem.topk;
        const auto threshold_bin = smem->threshold_bin;
        if (__builtin_expect(coarse_bin_needs_exact_scan<kHistBits>(threshold_bin), false)) {
            exact_boundary_scan_topk<true>(problem, &smem->tie.handle, 0.0f, 0.0f, 0);
            return;
        }
        const auto v_hi     = coarse_bin_lower_bound<kHistBits>(threshold_bin + 1);
        const auto v_lo     = coarse_bin_lower_bound<kHistBits>(threshold_bin);
        const auto is_above = [&](float val) { return above_coarse_threshold(val, v_hi); };
        // Deterministic positions: count per thread, take a thread-order block
        // prefix, then emit/append in the same iteration order. The atomicAdd
        // version ordered both the above-threshold emissions and the tie-buffer
        // fill by SM arrival, so run-to-run outputs differed for identical
        // inputs (matters for the V4.1 decode sparse-attention consumer, whose
        // accumulation order follows these slots).
        uint32_t my_gt = 0;
        uint32_t my_eq = 0;
#pragma unroll
        for (uint32_t i = 0; i < kLocalVecs; ++i) {
            const auto vi = tx + kBlockSize * i;
            if (vi >= num_full)
                break;
#pragma unroll
            for (uint32_t j = 0; j < kVecSize; ++j) {
                const auto val = local_vecs[i][j];
                if (is_above(val))
                    ++my_gt;
                else if (val >= v_lo)
                    ++my_eq;
            }
        }
        if (tx >= kBlockSize - tail) {
            const auto val = problem.load(tail_start + tx - (kBlockSize - tail));
            if (is_above(val))
                ++my_gt;
            else if (val >= v_lo)
                ++my_eq;
        }
        __syncthreads();  // warp_sum scratch is dead past find_threshold
        const auto base_gt = block_exclusive_prefix(my_gt, smem->warp_sum, &smem->count_gt);
        const auto base_eq = block_exclusive_prefix(my_eq, smem->warp_sum, &smem->count_eq);
        uint32_t   run_gt  = 0;
        uint32_t   run_eq  = 0;
        const auto collect = [&](float val, uint32_t idx) {
            if (is_above(val)) {
                const auto pos = base_gt + run_gt++;
                if (pos < topk) [[likely]]
                    problem.emit(pos, idx);
            } else if (val >= v_lo) {
                const auto pos = base_eq + run_eq++;
                if (pos < kMaxNumTie) [[likely]]
                    smem->tie.values[pos] = {val, idx};
            }
        };
#pragma unroll
        for (uint32_t i = 0; i < kLocalVecs; ++i) {
            const auto vi   = tx + kBlockSize * i;
            const auto base = vi * kVecSize;
            if (vi >= num_full)
                break;
#pragma unroll
            for (uint32_t j = 0; j < kVecSize; ++j)
                collect(local_vecs[i][j], base + j);
        }
        if (tx >= kBlockSize - tail) {
            const uint32_t idx = tail_start + tx - (kBlockSize - tail);
            collect(problem.load(idx), idx);
        }

        // Phase 4: Handle ties.
        __syncthreads();
        const auto above_count = smem->count_gt;
        const auto equal_count = smem->count_eq;
        if (__builtin_expect(equal_count > kMaxNumTie, 0)) {
            // A negative FP16 midpoint can make the FP32 collect count reach topk.
            // In that case the output is already complete; do not underflow the
            // exact scan's topk - output_base calculation.
            if (above_count < topk) {
                exact_boundary_scan_topk(problem, &smem->tie.handle, v_lo, v_hi, above_count);
            }
            return;
        }
        const auto remain_topk = above_count < topk ? topk - above_count : 0;
        const auto tie_count   = min(equal_count, kMaxNumTie);
        handle_tie(smem->tie.values, problem, above_count, tie_count, remain_topk, &smem->tie.handle);
    }
};

// ---------------------------------------------------------------------------
// Streaming path: seq_len > 8192 -- two vectorized passes over global memory
// ---------------------------------------------------------------------------

struct TopKStreaming: TopKRegister<2> {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
private:
    template<bool Aligned, typename Callback>
    SGL_DEVICE static void visit_pairs(const __nv_bfloat16* in, uint32_t seq_len, Callback&& callback) {
        using Vector             = AlignedVector<__nv_bfloat16, kVecSize>;
        const uint32_t threads_x = threadIdx.x;
        const uint32_t full      = seq_len / kVecSize;
        uint32_t       vec       = threads_x;
        Vector         prefetched;
        const auto     read = [&](Vector& value, uint32_t i) {
            if constexpr (Aligned)
                value.load(in, i);
            else
                value.load_unaligned(in, i);
        };
        if (vec < full)
            read(prefetched, vec);
        while (vec < full) {
            const Vector   current = prefetched;
            const uint32_t base    = vec * kVecSize;
            vec += kBlockSize;
            if (vec < full)
                read(prefetched, vec);
            callback(__halves2bfloat162(current[0], current[1]), base);
            callback(__halves2bfloat162(current[2], current[3]), base + 2);
        }
    }

    template<bool Aligned>
    SGL_DEVICE static void
    collect_from_masks(const TopKProblemT<__nv_bfloat16>& problem, Smem* smem, float v_lo, float v_hi) {
        const auto high    = __bfloat162bfloat162(__float2bfloat16_ru(v_hi));
        const auto low     = __bfloat162bfloat162(__float2bfloat16_ru(v_lo));
        const auto pack    = [](uint32_t mask) { return (mask & 1u) | ((mask >> 15) & 2u); };
        uint32_t   greater = 0;
        uint32_t   equal   = 0;
        uint32_t   shift   = 0;
        visit_pairs<Aligned>(problem.in, problem.seq_len, [&](const __nv_bfloat162 x, uint32_t) {
            const uint32_t gt = v_hi < FLT_MAX ? __hgeu2_mask(x, high) : __hneu2_mask(x, x);
            const uint32_t eq = __hge2_mask(x, low) & ~gt;
            greater |= pack(gt) << shift;
            equal |= pack(eq) << shift;
            shift += 2;
        });

        const uint32_t tail       = problem.seq_len / kVecSize * kVecSize;
        const uint32_t lane       = threadIdx.x;
        const bool     has_tail   = lane < problem.seq_len - tail;
        const float    tail_score = has_tail ? problem.load(tail + lane) : 0.0f;
        const bool     tail_gt    = has_tail && above_coarse_threshold(tail_score, v_hi);
        const bool     tail_eq    = has_tail && !tail_gt && tail_score >= v_lo;

        // At most 32768 entries. The two counts never carry across 16-bit fields.
        __syncthreads();
        const uint32_t count  = (__popc(greater) + tail_gt) | ((__popc(equal) + tail_eq) << 16);
        const uint32_t prefix = block_exclusive_prefix(count, smem->warp_sum, &smem->threshold_bin);
        if (lane == 0) {
            smem->count_gt = smem->threshold_bin & 0xffffu;
            smem->count_eq = smem->threshold_bin >> 16;
        }

        // Preserve thread-major and then vector-major order, including the tail.
        const auto input_index = [&](uint32_t bit) {
            return (bit / kVecSize * kBlockSize + lane) * kVecSize + bit % kVecSize;
        };
        uint32_t pos_gt = prefix & 0xffffu;
        uint32_t pos_eq = prefix >> 16;
        while (greater != 0 && pos_gt < problem.topk) {
            const uint32_t bit = __ffs(greater) - 1;
            greater &= greater - 1;
            problem.emit(pos_gt++, input_index(bit));
        }
        while (equal != 0 && pos_eq < kMaxNumTie) {
            const uint32_t bit = __ffs(equal) - 1;
            equal &= equal - 1;
            const uint32_t idx         = input_index(bit);
            smem->tie.values[pos_eq++] = {problem.load(idx), idx};
        }
        if (tail_gt && pos_gt < problem.topk) {
            problem.emit(pos_gt, tail + lane);
        }
        if (tail_eq && pos_eq < kMaxNumTie) {
            smem->tie.values[pos_eq] = {tail_score, tail + lane};
        }
    }

    template<bool Aligned, unsigned kLongMaskWords>
    SGL_DEVICE static void
    collect_from_long_masks(const TopKProblemT<__nv_bfloat16>& problem, Smem* smem, float v_lo, float v_hi) {
        const auto high = __bfloat162bfloat162(__float2bfloat16_ru(v_hi));
        const auto low  = __bfloat162bfloat162(__float2bfloat16_ru(v_lo));
        const auto pack = [](uint32_t mask) { return (mask & 1u) | ((mask >> 15) & 2u); };
        // Cache classifications so only boundary ties reload their score.
        uint32_t    greater[kLongMaskWords]{};
        uint32_t    equal[kLongMaskWords]{};
        const auto* in         = problem.in;
        using Vector           = AlignedVector<__nv_bfloat16, kVecSize>;
        const uint32_t vectors = problem.seq_len / kVecSize;
#pragma unroll
        for (unsigned word = 0; word < kLongMaskWords; ++word) {
#pragma unroll
            for (unsigned index = 0; index < 8; ++index) {
                const uint32_t vec = threadIdx.x + (word * 8 + index) * kBlockSize;
                if (vec < vectors) {
                    Vector values;
                    if constexpr (Aligned)
                        values.load(in, vec);
                    else
                        values.load_unaligned(in, vec);
                    const auto     first  = __halves2bfloat162(values[0], values[1]);
                    const auto     second = __halves2bfloat162(values[2], values[3]);
                    const uint32_t hi_a   = v_hi < FLT_MAX ? __hgeu2_mask(first, high) : __hneu2_mask(first, first);
                    const uint32_t hi_b   = v_hi < FLT_MAX ? __hgeu2_mask(second, high) : __hneu2_mask(second, second);
                    const uint32_t lo_a   = __hge2_mask(first, low) & ~hi_a;
                    const uint32_t lo_b   = __hge2_mask(second, low) & ~hi_b;
                    greater[word] |= (pack(hi_a) | (pack(hi_b) << 2)) << (4 * index);
                    equal[word] |= (pack(lo_a) | (pack(lo_b) << 2)) << (4 * index);
                }
            }
        }

        const uint32_t tail       = problem.seq_len / kVecSize * kVecSize;
        const uint32_t lane       = threadIdx.x;
        const bool     has_tail   = lane < problem.seq_len - tail;
        const float    tail_score = has_tail ? problem.load(tail + lane) : 0.0f;
        const bool     tail_gt    = has_tail && above_coarse_threshold(tail_score, v_hi);
        const bool     tail_eq    = has_tail && !tail_gt && tail_score >= v_lo;

        uint32_t n_gt = tail_gt;
        uint32_t n_eq = tail_eq;
#pragma unroll
        for (unsigned word = 0; word < kLongMaskWords; ++word) {
            n_gt += __popc(greater[word]);
            n_eq += __popc(equal[word]);
        }
        __syncthreads();
        uint32_t   pos_gt      = block_exclusive_prefix(n_gt, smem->warp_sum, &smem->count_gt);
        uint32_t   pos_eq      = block_exclusive_prefix(n_eq, smem->warp_sum, &smem->count_eq);
        const auto input_index = [&](uint32_t bit) {
            return (bit / kVecSize * kBlockSize + lane) * kVecSize + bit % kVecSize;
        };
#pragma unroll
        for (unsigned word = 0; word < kLongMaskWords; ++word) {
            uint32_t gt = greater[word];
            uint32_t eq = equal[word];
            while (gt && pos_gt < problem.topk) {
                const uint32_t bit = __ffs(gt) - 1;
                gt &= gt - 1;
                problem.emit(pos_gt++, input_index(32 * word + bit));
            }
            while (eq && pos_eq < kMaxNumTie) {
                const uint32_t bit = __ffs(eq) - 1;
                eq &= eq - 1;
                const uint32_t idx         = input_index(32 * word + bit);
                smem->tie.values[pos_eq++] = {problem.load(idx), idx};
            }
        }
        if (tail_gt && pos_gt < problem.topk) {
            problem.emit(pos_gt, tail + lane);
        }
        if (tail_eq && pos_eq < kMaxNumTie) {
            smem->tie.values[pos_eq] = {tail_score, tail + lane};
        }
    }
#endif
public:
    static constexpr uint32_t kMaxSeqLen = std::numeric_limits<uint32_t>::max();
    template<unsigned Words>
    static constexpr uint32_t kLongMaskMaxSeqLen = kBlockSize * 32 * Words;

    template<bool kUsePDL, bool kAlignedInput, unsigned kLongMaskWords = 0, typename Score>
    SGL_DEVICE static void forward(const TopKProblemT<Score> problem, void* _smem) {
        const auto tx   = threadIdx.x;
        const auto smem = static_cast<Smem*>(_smem);

        {
            Smem::kHistVec hist_vec;
            hist_vec.fill(0);
            smem->hist_vecs[tx] = hist_vec;
        }
        if (tx == 0) {
            smem->count_eq = 0;
            smem->count_gt = 0;
        }
        __syncthreads();
        PDLWaitPrimary<kUsePDL>();

        // Phase 1: Load and build histogram
        for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float val, uint32_t) {
            const auto bin = extract_coarse_bin<kHistBits>(val);
            atomicAdd(&smem->histogram[bin], 1);
        });
        __syncthreads();

        // Phase 2: Find the threshold bin
        find_threshold(problem.topk, problem.seq_len, smem);

        // Phase 3: Collect candidates and sort. Classify by two fp32 boundaries derived
        // from the threshold bin instead of recomputing the fp16 bin per element: an
        // element is "above" iff val >= v_hi (bin > threshold) and a "tie" iff
        // v_lo <= val < v_hi (bin == threshold). This drops the F2F + bit-twiddle from
        // the second full pass over the input.
        const auto  threshold_bin = smem->threshold_bin;
        if (__builtin_expect(coarse_bin_needs_exact_scan<kHistBits>(threshold_bin), false)) {
            exact_boundary_scan_topk<true>(problem, &smem->tie.handle, 0.0f, 0.0f, 0);
            return;
        }
        const float v_hi          = coarse_bin_lower_bound<kHistBits>(threshold_bin + 1);
        const float v_lo          = coarse_bin_lower_bound<kHistBits>(threshold_bin);
        const auto  topk          = problem.topk;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
        if constexpr (std::is_same_v<Score, __nv_bfloat16>) {
            // Each thread keeps at most 32 classifications in its two masks.
            if (topk == 512 && problem.seq_len <= kBlockSize * 32) {
                collect_from_masks<kAlignedInput>(problem, smem, v_lo, v_hi);
            } else if constexpr (kLongMaskWords != 0) {
                collect_from_long_masks<kAlignedInput, kLongMaskWords>(problem, smem, v_lo, v_hi);
            } else {
                collect<kAlignedInput>(problem, smem, v_lo, v_hi);
            }
        } else
#endif
        {
            collect<kAlignedInput>(problem, smem, v_lo, v_hi);
        }

        // Phase 4: Handle ties. Drive the output layout from the *collect* counts so it
        // is self-consistent with the fp32 classification above (rather than the fp16
        // histogram counts), even if rounding moves a boundary element between the
        // "above" and "tie" sets. An exact negative FP16 midpoint can make
        // above_count reach topk; the overflow branch treats that as an
        // already-complete output.
        __syncthreads();
        const auto above_count = smem->count_gt;
        const auto equal_count = smem->count_eq;
        if (__builtin_expect(equal_count > kMaxNumTie, 0)) {
            if (above_count < topk) {
                exact_boundary_scan_topk(problem, &smem->tie.handle, v_lo, v_hi, above_count);
            }
            return;
        }
        const auto remain_topk = above_count < topk ? topk - above_count : 0;
        const auto tie_count   = min(equal_count, kMaxNumTie);
        handle_tie(smem->tie.values, problem, above_count, tie_count, remain_topk, &smem->tie.handle);
    }

private:
    template<bool kAlignedInput, typename Score>
    SGL_DEVICE static void collect(const TopKProblemT<Score>& problem, Smem* smem, float v_lo, float v_hi) {
        const auto tx   = threadIdx.x;
        const auto topk = problem.topk;
        // Deterministic positions: one extra counting sweep, a thread-order
        // block prefix, then emit/append in the same iteration order. The
        // atomicAdd version ordered emissions and tie-buffer fill by SM arrival
        // (run-to-run output order and tie membership varied).
        uint32_t my_gt = 0;
        uint32_t my_eq = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
        // A BF16 score is >= the FP32 boundary iff it is >= its BF16 ceiling.
        const auto high         = __bfloat162bfloat162(__float2bfloat16_ru(v_hi));
        const auto low          = __bfloat162bfloat162(__float2bfloat16_ru(v_lo));
        const auto greater_mask = [&](const __nv_bfloat162 x) {
            return v_hi < FLT_MAX ? __hgeu2_mask(x, high) : __hneu2_mask(x, x);
        };
        const uint32_t tail = problem.seq_len / kVecSize * kVecSize;
        if constexpr (std::is_same_v<Score, __nv_bfloat16>) {
            visit_pairs<kAlignedInput>(problem.in, problem.seq_len, [&](const __nv_bfloat162 x, uint32_t) {
                const uint32_t gt = greater_mask(x);
                const uint32_t eq = __hge2_mask(x, low) & ~gt;
                my_gt += __popc(gt & 0x10001u);
                my_eq += __popc(eq & 0x10001u);
            });
            if (tx < problem.seq_len - tail) {
                const float x  = problem.load(tail + tx);
                const bool  gt = above_coarse_threshold(x, v_hi);
                my_gt += gt;
                my_eq += !gt && x >= v_lo;
            }
        } else
#endif
        {
            for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float val, uint32_t) {
                if (above_coarse_threshold(val, v_hi))
                    ++my_gt;
                else if (val >= v_lo)
                    ++my_eq;
            });
        }
        __syncthreads();  // warp_sum scratch is dead past find_threshold
        const auto base_gt = block_exclusive_prefix(my_gt, smem->warp_sum, &smem->count_gt);
        const auto base_eq = block_exclusive_prefix(my_eq, smem->warp_sum, &smem->count_eq);
        uint32_t   run_gt  = 0;
        uint32_t   run_eq  = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
        if constexpr (std::is_same_v<Score, __nv_bfloat16>) {
            const auto emit_gt = [&](uint32_t idx) {
                const uint32_t pos = base_gt + run_gt++;
                if (pos < topk)
                    problem.emit(pos, idx);
            };
            const auto emit_eq = [&](const __nv_bfloat16 x, uint32_t idx) {
                const uint32_t pos = base_eq + run_eq++;
                if (pos < kMaxNumTie)
                    smem->tie.values[pos] = {cast<float>(x), idx};
            };
            visit_pairs<kAlignedInput>(problem.in, problem.seq_len, [&](const __nv_bfloat162 x, uint32_t base) {
                const uint32_t gt = greater_mask(x);
                const uint32_t eq = __hge2_mask(x, low) & ~gt;
                if (gt & 1u)
                    emit_gt(base);
                else if (eq & 1u)
                    emit_eq(__low2bfloat16(x), base);
                if (gt & 0x10000u)
                    emit_gt(base + 1);
                else if (eq & 0x10000u)
                    emit_eq(__high2bfloat16(x), base + 1);
            });
            if (tx < problem.seq_len - tail) {
                const auto  x     = problem.in[tail + tx];
                const float value = cast<float>(x);
                if (above_coarse_threshold(value, v_hi))
                    emit_gt(tail + tx);
                else if (value >= v_lo)
                    emit_eq(x, tail + tx);
            }
        } else
#endif
        {
            for_each_input<kAlignedInput>(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
                if (above_coarse_threshold(val, v_hi)) {
                    const auto pos = base_gt + run_gt++;
                    if (pos < topk) [[likely]] {
                        problem.emit(pos, idx);
                    }
                } else if (val >= v_lo) {
                    const auto pos = base_eq + run_eq++;
                    if (pos < kMaxNumTie) [[likely]] {
                        smem->tie.values[pos] = {val, idx};
                    }
                }
            });
        }
    }
};

// ---------------------------------------------------------------------------
// Cluster path: very long seq_len, small batch. `kClusterSize` blocks cooperate
// on one batch element via distributed shared memory (one cluster per element).
// ---------------------------------------------------------------------------

template<uint32_t kClusterSize_>
struct TopKCluster: TopKRadixBase<10> {
public:
    static constexpr uint32_t kClusterSize = kClusterSize_;
    static constexpr uint32_t kMaxSeqLen   = std::numeric_limits<uint32_t>::max();
    using Base                             = TopKRadixBase<10>;
    struct Smem: Base::Smem {
        using kHistVec = Base::Smem::kHistVec;
        uint32_t start_eq_local, start_gt_local;
        // Fixed per-rank count slots (rank r writes [r]) so cross-rank staging
        // offsets are rank-order prefix sums instead of atomicAdd arrival order.
        uint32_t peer_counts[8][2];
        int32_t  tmp_out[kMaxTopK];
        static_assert(kClusterSize <= 8, "peer count slots sized for cluster 8");
    };

    // Process one batch element per cluster. There is no trailing barrier, so
    // the kernel performs cluster.sync() after each forward(). Writes raw indices
    // to out; the kernel's transform pass applies the page-table transform.
    template<bool kUsePDL, bool kAlignedInput, typename Score>
    SGL_DEVICE static void forward(TopKProblemT<Score> problem, void* _smem) {
        forward_impl<kUsePDL, kAlignedInput>(problem, _smem);
    }

private:
    template<bool kUsePDL, bool kAlignedInput, typename Score>
    SGL_DEVICE static void forward_impl(TopKProblemT<Score> problem, void* _smem) {
        const auto tx         = threadIdx.x;
        const auto smem       = static_cast<Smem*>(_smem);
        const auto cluster    = cg::this_cluster();
        const auto this_rank  = blockIdx.y;
        const bool is_primary = (this_rank == 0);

        constexpr uint32_t kAlignElems   = kWarpSize * kVecSize;
        const uint32_t     chunk_size    = div_ceil(problem.seq_len, kClusterSize * kAlignElems) * kAlignElems;
        const uint32_t     chunk_start   = min(this_rank * chunk_size, problem.seq_len);
        const uint32_t     chunk_finish  = min(chunk_start + chunk_size, problem.seq_len);
        const uint32_t     local_seq_len = chunk_finish - chunk_start;
        problem.in += chunk_start;

        PDLWaitPrimary<kUsePDL>();
        typename Smem::kHistVec hist_vec;
        hist_vec.fill(0);
        smem->hist_vecs[tx] = hist_vec;
        if (tx == 0) {
            smem->count_eq = 0;
            smem->count_gt = 0;
        }
        __syncthreads();

        // Phase 1: Load and build histogram over this rank's contiguous chunk.
        for_each_input<kAlignedInput>(problem.in, local_seq_len, [&](float val, uint32_t) {
            const auto bin = extract_coarse_bin<kHistBits>(val);
            atomicAdd(&smem->histogram[bin], 1);
        });
        __syncthreads();

        // Phase 1.5: reduce the histogram across the cluster.
        {
            // Each rank owns kPartition bins, gathers one value from every peer,
            // then scatters the sum back through distributed shared memory.
            cluster.sync();
            static_assert(kHistSize == kBlockSize);
            constexpr uint32_t kPartition = kHistSize / kClusterSize;
            const auto         start      = this_rank * kPartition;
            const auto         which      = start + tx / kClusterSize;
            const auto         peer_rank  = tx % kClusterSize;
            const auto         addr       = cluster.map_shared_rank(&smem->histogram[which], peer_rank);
            const auto         value      = *addr;
            *addr                         = warp::reduce_sum<kClusterSize>(value);
            cluster.sync();
        }

        // Phase 2: Find the threshold bin (uses global seq_len)
        find_threshold(problem.topk, problem.seq_len, smem);
        // The candidate buffer overlays the histogram. Every rank must finish
        // reading its histogram before a peer can write candidates into rank 0's
        // buffer; find_threshold() only synchronizes threads within one block.
        cluster.sync();

        // Phase 3: Collect candidates over this rank's chunk; convert local indices
        // back to global by adding chunk_start. Classify by two fp32 boundaries derived
        // from the (global) threshold bin instead of recomputing the fp16 bin per
        // element -- see TopKStreaming for the rationale. threshold_bin is identical
        // across ranks, so v_hi/v_lo are too.
        const auto topk          = problem.topk;
        const auto threshold_bin = smem->threshold_bin;
        if (__builtin_expect(coarse_bin_needs_exact_scan<kHistBits>(threshold_bin), false)) {
            if (is_primary) {
                exact_boundary_scan_topk<true>(problem, &smem->tie.handle, 0.0f, 0.0f, 0);
            }
            // The caller's cluster barrier keeps every peer's shared memory alive
            // while the primary block finishes the full-row scan and output writes.
            return;
        }
        const float v_hi    = coarse_bin_lower_bound<kHistBits>(threshold_bin + 1);
        const float v_lo    = coarse_bin_lower_bound<kHistBits>(threshold_bin);
        const auto  cur_out = is_primary ? problem.out : smem->tmp_out;
        // Deterministic per-rank positions: counting sweep, thread-order block
        // prefix, then emit/append in the same iteration order. Replaces the
        // atomicAdd arrival order so outputs are reproducible run to run.
        uint32_t my_gt = 0;
        uint32_t my_eq = 0;
        for_each_input<kAlignedInput>(problem.in, local_seq_len, [&](float val, uint32_t) {
            if (above_coarse_threshold(val, v_hi))
                ++my_gt;
            else if (val >= v_lo)
                ++my_eq;
        });
        __syncthreads();  // warp_sum scratch is dead past find_threshold
        const auto base_gt = block_exclusive_prefix(my_gt, smem->warp_sum, &smem->count_gt);
        const auto base_eq = block_exclusive_prefix(my_eq, smem->warp_sum, &smem->count_eq);
        uint32_t   run_gt  = 0;
        uint32_t   run_eq  = 0;
        for_each_input<kAlignedInput>(problem.in, local_seq_len, [&](float val, uint32_t local_idx) {
            const auto idx = chunk_start + local_idx;
            if (above_coarse_threshold(val, v_hi)) {
                const auto pos = base_gt + run_gt++;
                if (pos < topk) [[likely]] {
                    // rank 0's slots [0, a0) are final; other ranks stage raw indices and
                    // page-translate them after the cross-rank prefix sum is known.
                    cur_out[pos] = idx;
                }
            } else if (val >= v_lo) {
                const auto pos = base_eq + run_eq++;
                if (pos < kMaxNumTie) [[likely]] {
                    smem->tie.values[pos] = {val, idx};
                }
            }
        });

        // Phase 3.5: deterministic cross-rank staging for non-primary blocks.
        // Fixed per-rank count slots plus rank-order prefix sums replace the
        // previous atomicAdd offsets, whose arrival order varied run to run.
        uint32_t   start_write       = 0;
        uint32_t   num_write         = 0;
        uint32_t   local_above_count = 0;
        uint32_t   local_equal_count = 0;
        const auto smem_0            = cluster.map_shared_rank(smem, 0);
        if (!is_primary) {
            __syncthreads();
            local_above_count = smem->count_gt;
            local_equal_count = smem->count_eq;
            // Report the exact count while keeping the fixed-size DSMEM copy. The
            // previous min(count_eq, kMaxNumTie) hid a local overflow when all
            // candidates lived in one non-primary rank, so rank 0 selected from the
            // truncated buffer instead of rescanning the full row exactly.
            if (tx == 0) {
                smem_0->peer_counts[this_rank][0] = local_above_count;
                smem_0->peer_counts[this_rank][1] = local_equal_count;
            }
        }
        cluster.sync();
        if (!is_primary) {
            // Rank 0's own local totals are still in smem_0->count_gt/count_eq
            // here (untouched until the fold below), so offsets are pure
            // functions of the per-rank counts.
            if (tx == 0) {
                uint32_t s_gt = smem_0->count_gt;
                uint32_t s_eq = smem_0->count_eq;
                for (uint32_t q = 1; q < this_rank; ++q) {
                    s_gt += smem_0->peer_counts[q][0];
                    s_eq += smem_0->peer_counts[q][1];
                }
                smem->start_gt_local = s_gt;
                smem->start_eq_local = s_eq;
            }
            __syncthreads();
            const auto start_eq_local = smem->start_eq_local;
#pragma unroll
            for (uint32_t i = 0; i < kTieItems; ++i) {
                const auto t = tx + i * kBlockSize;
                if (t < local_equal_count && start_eq_local + t < kMaxNumTie) {
                    smem_0->tie.values[start_eq_local + t] = smem->tie.values[t];
                }
            }
            start_write = smem->start_gt_local;
            num_write   = local_above_count;
        }

        cluster.sync();
        if (!is_primary) {
#pragma unroll
            for (uint32_t i = 0; i < kTopKItems; ++i) {
                if (const auto t = tx + i * kBlockSize; t < num_write && start_write + t < topk) {
                    problem.emit(start_write + t, smem->tmp_out[t]);
                }
            }
        } else {
            // Fold the stable per-rank slots into the global totals for phase 4.
            if (tx == 0) {
                for (uint32_t q = 1; q < kClusterSize; ++q) {
                    smem->count_gt += smem->peer_counts[q][0];
                    smem->count_eq += smem->peer_counts[q][1];
                }
            }
            __syncthreads();
            // Phase 4: Handle ties.
            const auto above_count = smem->count_gt;
            const auto equal_count = smem->count_eq;
            if (__builtin_expect(equal_count > kMaxNumTie, 0)) {
                if (above_count < topk) {
                    exact_boundary_scan_topk(problem, &smem->tie.handle, v_lo, v_hi, above_count);
                }
            } else {
                const auto remain_topk = above_count < topk ? topk - above_count : 0;
                handle_tie(smem->tie.values, problem, above_count, equal_count, remain_topk, &smem->tie.handle);
            }
        }
    }
};

}  // namespace device::topk
