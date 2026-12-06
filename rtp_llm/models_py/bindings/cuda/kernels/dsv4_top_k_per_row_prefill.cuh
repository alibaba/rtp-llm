/*
 * Per-row TopK (prefill) — vendored & optimized from vLLM csrc/sampler.cu.
 *
 * Self-contained: pulls in only cub + cuda runtime.
 *
 * Optimizations vs upstream vLLM:
 *  - Step-0 float4 vectorized loads with single-VOTE warp-uniform shortcut
 *    (128->1 atomic for uniform zero/-inf warps) and quad-equal collapse (4->1),
 *    with zero slow __match_any_sync overhead on random inputs.
 *  - 2-round blocked BlockScan (4 bins/thread, 1024 bins/round), so positive
 *    and +0.0 thresholds terminate in a single BlockScan.
 *  - Step < 3 register-tracked min/max key + speculative fill for constant-tie
 *    buckets (e.g. dense ReLU 0.0f / -inf), exiting in 1 pass instead of 4.
 *  - Union-fit 1024-item SMEM rank-count (9.2 KB total static SMEM, zero
 *    cub::BlockRadixSort register/SMEM bloat).
 */

#ifndef DSV4_TOP_K_PER_ROW_PREFILL_CUH_
#define DSV4_TOP_K_PER_ROW_PREFILL_CUH_

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>

namespace vllm {
namespace dsv4_prefill {

#ifndef DSV4_PREFILL_WARP_SIZE
#define DSV4_PREFILL_WARP_SIZE 32
#endif

// Canonical descending uint32 order key normalizing -0.0f to +0.0f for exact
// threshold tie-equality checks without collapsing genuine tiny nonzero diffs.
__device__ __forceinline__ uint32_t convert_to_uint32_canon(float x) {
    uint32_t bits = __float_as_uint(x);
    if (bits == 0x80000000u) {
        return 0x7fffffffu;
    }
    return (bits & 0x80000000u) ? bits : (~bits & 0x7fffffffu);
}

template<int step>
static inline __device__ uint32_t extractBinIdx(float x) {
    if constexpr (step == 0) {
        __half   hx   = __float2half(x);
        uint16_t bits = __half_as_ushort(hx);
        bits          = (bits & 0x8000) ? bits : ~bits & 0x7fff;
        return bits >> 5;
    } else {
        uint32_t bits = __float_as_uint(x);
        bits          = (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
        if constexpr (step == 1) {
            return bits >> 21;
        } else if constexpr (step == 2) {
            return (bits >> 10) & 0x7ff;
        } else if constexpr (step == 3) {
            return bits & 0x3ff;
        }
    }
    return 0;
}

template<int shift>
static inline __device__ bool isPartialMatch(float x, uint32_t pattern) {
    if constexpr (shift == 0) {
        return true;
    }
    uint32_t bits = __float_as_uint(x);
    bits          = (bits & 0x80000000) ? bits : ~bits & 0x7fffffff;
    return (bits ^ pattern) >> shift == 0;
}

template<typename T, typename idxT, typename Func>
__device__ void vectorized_process(size_t thread_rank, size_t num_threads, const T* in, idxT len, Func f) {
    constexpr int kWarpSize = DSV4_PREFILL_WARP_SIZE;
    using WideT             = float4;
    if constexpr (sizeof(T) >= sizeof(WideT)) {
        for (idxT i = thread_rank; i < len; i += num_threads) {
            f(in[i], i);
        }
    } else {
        static_assert(sizeof(WideT) % sizeof(T) == 0);
        constexpr int items_per_scalar = sizeof(WideT) / sizeof(T);
        union {
            WideT scalar;
            T     array[items_per_scalar];
        } wide;

        int skip_cnt = (reinterpret_cast<size_t>(in) % sizeof(WideT)) ?
                           ((sizeof(WideT) - reinterpret_cast<size_t>(in) % sizeof(WideT)) / sizeof(T)) :
                           0;
        if (skip_cnt > len) {
            skip_cnt = len;
        }
        const WideT* in_cast  = reinterpret_cast<decltype(in_cast)>(in + skip_cnt);
        const idxT   len_cast = (len - skip_cnt) / items_per_scalar;

        for (idxT i = thread_rank; i < len_cast; i += num_threads) {
            wide.scalar       = in_cast[i];
            const idxT real_i = skip_cnt + i * items_per_scalar;
#pragma unroll
            for (int j = 0; j < items_per_scalar; ++j) {
                f(wide.array[j], real_i + j);
            }
        }

        static_assert(kWarpSize >= items_per_scalar);
        if (thread_rank < (size_t)skip_cnt) {
            f(in[thread_rank], thread_rank);
        }
        const idxT remain_i = skip_cnt + len_cast * items_per_scalar + thread_rank;
        if (remain_i < len) {
            f(in[remain_i], remain_i);
        }
    }
}

template<int kNumThreadsPerBlock>
__device__ void step0VectorizedHisto(const float* in, int len, int* histo) {
    using WideT                    = float4;
    constexpr int items_per_scalar = 4;

    int skip_cnt =
        (reinterpret_cast<size_t>(in) % sizeof(WideT)) ?
            static_cast<int>((sizeof(WideT) - reinterpret_cast<size_t>(in) % sizeof(WideT)) / sizeof(float)) :
            0;
    if (skip_cnt > len) {
        skip_cnt = len;
    }
    const WideT* in_cast  = reinterpret_cast<const WideT*>(in + skip_cnt);
    const int    len_cast = (len - skip_cnt) / items_per_scalar;
    const int    full_end = (len_cast / kNumThreadsPerBlock) * kNumThreadsPerBlock;

    int i = static_cast<int>(threadIdx.x);
    for (; i < full_end; i += kNumThreadsPerBlock) {
        const WideT    v     = in_cast[i];
        const uint32_t b0    = extractBinIdx<0>(v.x);
        const uint32_t b1    = extractBinIdx<0>(v.y);
        const uint32_t b2    = extractBinIdx<0>(v.z);
        const uint32_t b3    = extractBinIdx<0>(v.w);
        const bool     allEq = (b0 == b1) && (b2 == b3) && (b0 == b2);
        const uint32_t ref   = __shfl_sync(0xFFFFFFFFu, b0, 0);
        if (__all_sync(0xFFFFFFFFu, allEq && (b0 == ref))) {
            if ((threadIdx.x & 31) == 0) {
                atomicAdd(&histo[ref], 128);
            }
        } else if (allEq) {
            atomicAdd(&histo[b0], 4);
        } else {
            atomicAdd(&histo[b0], 1);
            atomicAdd(&histo[b1], 1);
            atomicAdd(&histo[b2], 1);
            atomicAdd(&histo[b3], 1);
        }
    }

    for (; i < len_cast; i += kNumThreadsPerBlock) {
        const WideT    v  = in_cast[i];
        const uint32_t b0 = extractBinIdx<0>(v.x);
        const uint32_t b1 = extractBinIdx<0>(v.y);
        const uint32_t b2 = extractBinIdx<0>(v.z);
        const uint32_t b3 = extractBinIdx<0>(v.w);
        if ((b0 == b1) && (b2 == b3) && (b0 == b2)) {
            atomicAdd(&histo[b0], 4);
        } else {
            atomicAdd(&histo[b0], 1);
            atomicAdd(&histo[b1], 1);
            atomicAdd(&histo[b2], 1);
            atomicAdd(&histo[b3], 1);
        }
    }

    if (static_cast<int>(threadIdx.x) < skip_cnt) {
        atomicAdd(&histo[extractBinIdx<0>(in[threadIdx.x])], 1);
    }
    const int remain_i = skip_cnt + len_cast * items_per_scalar + static_cast<int>(threadIdx.x);
    if (remain_i < len) {
        atomicAdd(&histo[extractBinIdx<0>(in[remain_i])], 1);
    }
}

struct StepScalars {
    int      thresholdBinIdx;
    int      finalDstIdx;
    int      finalBinSize;
    int      foundTopKValues;
    int      threshOutIdx;
    uint32_t threshMinKey;
    uint32_t threshMaxKey;
};

template<int step, int kNumThreadsPerBlock, int kNumBins, int kNumFinalItems, typename SmemFinalType>
__device__ bool processHistogramStep(const float*   logits,
                                     int            rowStart,
                                     int            rowEnd,
                                     int            stride1,
                                     int            topK,
                                     uint32_t&      logitPattern,
                                     bool           hasStep0Filter,
                                     int            step0ThreshBin,
                                     int&           thresholdBinIdx,
                                     int32_t*       smemOutput,
                                     StepScalars&   sc,
                                     SmemFinalType& smemFinal) {
#pragma unroll
    for (int idx = threadIdx.x; idx < kNumBins; idx += kNumThreadsPerBlock) {
        smemFinal.histo.data[idx] = 0;
    }
    __syncthreads();

    constexpr auto patternShift = step < 2 ? 0 : step == 2 ? 21 : 10;
    if constexpr (step == 2) {
        logitPattern = static_cast<uint32_t>(thresholdBinIdx & 0x7ff) << patternShift;
    } else if constexpr (step == 3) {
        logitPattern |= static_cast<uint32_t>(thresholdBinIdx & 0x7ff) << patternShift;
    }

    if constexpr (step == 0) {
        if (stride1 == 1) {
            step0VectorizedHisto<kNumThreadsPerBlock>(logits + rowStart, rowEnd - rowStart, smemFinal.histo.data);
        } else {
            for (int idx = rowStart + static_cast<int>(threadIdx.x); idx < rowEnd; idx += kNumThreadsPerBlock) {
                const float logit = logits[static_cast<int64_t>(idx) * stride1];
                atomicAdd(&smemFinal.histo.data[extractBinIdx<0>(logit)], 1);
            }
        }
    } else {
        auto distributeToBins = [&](float logit, int /* idx */ = 0) {
            const bool stepMatch = (!hasStep0Filter || static_cast<int>(extractBinIdx<0>(logit)) == step0ThreshBin)
                                   && isPartialMatch<patternShift>(logit, logitPattern);
            if (stepMatch) {
                atomicAdd(&smemFinal.histo.data[extractBinIdx<step>(logit)], 1);
            }
        };

        if (stride1 == 1) {
            vectorized_process(
                threadIdx.x, kNumThreadsPerBlock, logits + rowStart, rowEnd - rowStart, distributeToBins);
        } else {
            for (int idx = rowStart + static_cast<int>(threadIdx.x); idx < rowEnd; idx += kNumThreadsPerBlock) {
                const float logit = logits[static_cast<int64_t>(idx) * stride1];
                distributeToBins(logit, idx);
            }
        }
    }
    __syncthreads();

    // 2-round blocked BlockScan: kBinsPerScan = 1024 bins per round (4 bins/thread).
    // Positive values and +0.0f always live in [0..1023], exiting in 1 BlockScan.
    constexpr int kBinsPerScan = kNumThreadsPerBlock * 4;
    static_assert(kNumBins % kBinsPerScan == 0);
    constexpr int kNumRounds = kNumBins / kBinsPerScan;
    int           lastValue  = sc.foundTopKValues;

    for (int round = 0; round < kNumRounds; ++round) {
        const int binBase = round * kBinsPerScan + static_cast<int>(threadIdx.x) * 4;
        int       threadBins[4];
        int       threadSum = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            threadBins[b] = smemFinal.histo.data[binBase + b];
            threadSum += threadBins[b];
        }

        int prefixSum = 0;
        int totalSum  = 0;
        using Scan    = cub::BlockScan<int, kNumThreadsPerBlock>;
        Scan(smemFinal.histo.scan).ExclusiveSum(threadSum, prefixSum, totalSum);
        prefixSum += lastValue;
        totalSum += lastValue;

        bool foundThreshold = false;
        if (prefixSum < topK && prefixSum + threadSum >= topK) {
            int running = prefixSum;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int cnt  = threadBins[b];
                const int next = running + cnt;
                if (next >= topK) {
                    sc.thresholdBinIdx = binBase + b;
                    sc.finalBinSize    = cnt;
                    sc.threshOutIdx    = running;
                    sc.finalDstIdx     = 0;
                    sc.threshMinKey    = 0xFFFFFFFFu;
                    sc.threshMaxKey    = 0u;
                    foundThreshold     = true;
                    break;
                }
                running = next;
            }
        }
        if (__syncthreads_or(foundThreshold)) {
            break;
        }
        lastValue = totalSum;
    }

    thresholdBinIdx       = sc.thresholdBinIdx;
    const int  binSize    = sc.finalBinSize;
    const bool smallFinal = (binSize <= kNumFinalItems);

    uint32_t localMinKey   = 0xFFFFFFFFu;
    uint32_t localMaxKey   = 0u;
    bool     hasThreshItem = false;

    auto processBins = [&](float logit, int idx) {
        const bool stepMatch = (step == 0)
                               || ((!hasStep0Filter || static_cast<int>(extractBinIdx<0>(logit)) == step0ThreshBin)
                                   && isPartialMatch<patternShift>(logit, logitPattern));
        if (!stepMatch) {
            return;
        }
        const uint32_t binIdx = extractBinIdx<step>(logit);
        if (binIdx < static_cast<uint32_t>(thresholdBinIdx)) {
            const int dstIdx   = atomicAdd(&sc.foundTopKValues, 1);
            smemOutput[dstIdx] = idx;
        } else if (binIdx == static_cast<uint32_t>(thresholdBinIdx)) {
            if constexpr (step < 3) {
                const uint32_t kCanon = convert_to_uint32_canon(logit);
                localMinKey           = kCanon < localMinKey ? kCanon : localMinKey;
                localMaxKey           = kCanon > localMaxKey ? kCanon : localMaxKey;
                hasThreshItem         = true;
                if (smallFinal) {
                    const int dstIdx                = atomicAdd(&sc.finalDstIdx, 1);
                    smemFinal.items.logits[dstIdx]  = logit;
                    smemFinal.items.indices[dstIdx] = idx;
                    return;
                }
            }
            // Speculative write for equal-tie fast exit (step < 3) or final tie fill (step == 3).
            if (*reinterpret_cast<const volatile int*>(&sc.threshOutIdx) < topK) {
                const int dstIdx = atomicAdd(&sc.threshOutIdx, 1);
                if (dstIdx < topK) {
                    smemOutput[dstIdx] = idx;
                }
            }
        }
    };

    if (stride1 == 1) {
        vectorized_process(threadIdx.x, kNumThreadsPerBlock, logits + rowStart, rowEnd - rowStart, processBins);
    } else {
        for (int idx = rowStart + static_cast<int>(threadIdx.x); idx < rowEnd; idx += kNumThreadsPerBlock) {
            const float logit = logits[static_cast<int64_t>(idx) * stride1];
            processBins(logit, idx);
        }
    }

    if constexpr (step < 3) {
        if (hasThreshItem) {
            atomicMin(&sc.threshMinKey, localMinKey);
            atomicMax(&sc.threshMaxKey, localMaxKey);
        }
    }
    __syncthreads();

    if constexpr (step == 3) {
        return false;
    } else {
        return !smallFinal && (sc.threshMinKey != sc.threshMaxKey);
    }
}

template<int kNumThreadsPerBlock, int kNumBins>
static __device__ void
topKPerRowJob(const float* logits, int rowStart, int rowEnd, int* outIndices, int stride1, int topK) {
    // kNumFinalItems = 1024 matches Histogram::data[2048] size (8192 bytes)
    // for zero extra SMEM and high CTA occupancy.
    static constexpr int kNumFinalItems = 1024;
    using Scan                          = cub::BlockScan<int, kNumThreadsPerBlock>;

    struct FinalItems {
        int   indices[kNumFinalItems];
        float logits[kNumFinalItems];
    };
    struct Histogram {
        typename Scan::TempStorage scan;
        int                        data[kNumBins];
    };

    __shared__ union {
        FinalItems items;
        Histogram  histo;
    } smemFinal;

    extern __shared__ int32_t smemOutput[];
    __shared__ StepScalars    sc;

    const int rowLen     = rowEnd - rowStart;
    const int safeRowLen = rowLen > 0 ? rowLen : 0;

    if (rowLen <= topK) {
        for (int rowIt = threadIdx.x; rowIt < topK; rowIt += kNumThreadsPerBlock) {
            outIndices[rowIt] = (rowIt < safeRowLen) ? rowIt : -1;
        }
        return;
    }

    if (threadIdx.x == 0) {
        sc.finalDstIdx     = 0;
        sc.foundTopKValues = 0;
    }
    __syncthreads();
    int      thresholdBinIdx = -1;
    uint32_t logitPattern    = 0;
    bool     hasStep0Filter  = false;
    int      step0ThreshBin  = -1;

    bool continueToNextStep = processHistogramStep<0, kNumThreadsPerBlock, kNumBins, kNumFinalItems>(
        logits, rowStart, rowEnd, stride1, topK, logitPattern, false, -1, thresholdBinIdx, smemOutput, sc, smemFinal);
    bool needFinalSelect = (sc.finalBinSize <= kNumFinalItems);

    if (continueToNextStep) {
        step0ThreshBin     = thresholdBinIdx;
        hasStep0Filter     = true;
        continueToNextStep = processHistogramStep<1, kNumThreadsPerBlock, kNumBins, kNumFinalItems>(logits,
                                                                                                    rowStart,
                                                                                                    rowEnd,
                                                                                                    stride1,
                                                                                                    topK,
                                                                                                    logitPattern,
                                                                                                    hasStep0Filter,
                                                                                                    step0ThreshBin,
                                                                                                    thresholdBinIdx,
                                                                                                    smemOutput,
                                                                                                    sc,
                                                                                                    smemFinal);
        needFinalSelect    = (sc.finalBinSize <= kNumFinalItems);
    }
    if (continueToNextStep) {
        continueToNextStep = processHistogramStep<2, kNumThreadsPerBlock, kNumBins, kNumFinalItems>(logits,
                                                                                                    rowStart,
                                                                                                    rowEnd,
                                                                                                    stride1,
                                                                                                    topK,
                                                                                                    logitPattern,
                                                                                                    hasStep0Filter,
                                                                                                    step0ThreshBin,
                                                                                                    thresholdBinIdx,
                                                                                                    smemOutput,
                                                                                                    sc,
                                                                                                    smemFinal);
        needFinalSelect    = (sc.finalBinSize <= kNumFinalItems);
    }
    if (continueToNextStep) {
        processHistogramStep<3, kNumThreadsPerBlock, kNumBins, kNumFinalItems>(logits,
                                                                               rowStart,
                                                                               rowEnd,
                                                                               stride1,
                                                                               topK,
                                                                               logitPattern,
                                                                               hasStep0Filter,
                                                                               step0ThreshBin,
                                                                               thresholdBinIdx,
                                                                               smemOutput,
                                                                               sc,
                                                                               smemFinal);
        needFinalSelect = false;
    }

    if (needFinalSelect) {
        const int baseIdx = sc.foundTopKValues;
        const int nFinal  = sc.finalDstIdx;
        if (sc.threshMinKey == sc.threshMaxKey) {
            const int need = topK - baseIdx;
            const int take = nFinal < need ? nFinal : need;
            for (int i = static_cast<int>(threadIdx.x); i < take; i += kNumThreadsPerBlock) {
                smemOutput[baseIdx + i] = smemFinal.items.indices[i];
            }
        } else {
            for (int i = static_cast<int>(threadIdx.x); i < nFinal; i += kNumThreadsPerBlock) {
                int            outIndex = 0;
                const uint32_t key      = convert_to_uint32_canon(smemFinal.items.logits[i]);
                for (int j = 0; j < nFinal; ++j) {
                    const uint32_t otherKey = convert_to_uint32_canon(smemFinal.items.logits[j]);
                    if (otherKey < key || (otherKey == key && i < j)) {
                        outIndex++;
                    }
                }
                if (outIndex + baseIdx < topK) {
                    smemOutput[outIndex + baseIdx] = smemFinal.items.indices[i];
                }
            }
        }
        __syncthreads();
    }

    for (int i = threadIdx.x; i < topK; i += kNumThreadsPerBlock) {
        outIndices[i] = (stride1 == 1) ? smemOutput[i] : (smemOutput[i] - rowStart);
    }
}

template<int kNumThreadsPerBlock>
static __global__ __launch_bounds__(kNumThreadsPerBlock) void topKPerRowPrefill(const float* logits,
                                                                                const int*   rowStarts,
                                                                                const int*   rowEnds,
                                                                                const int*   rowIndices,
                                                                                int*         outIndices,
                                                                                int          stride0,
                                                                                int          stride1,
                                                                                const int    topK) {
    static constexpr int kNumBins = 2048;
    const int            rowIdx   = (rowIndices == nullptr) ? static_cast<int>(blockIdx.x) : rowIndices[blockIdx.x];

    outIndices += static_cast<int64_t>(rowIdx) * topK;
    logits += static_cast<int64_t>(rowIdx) * stride0;

    topKPerRowJob<kNumThreadsPerBlock, kNumBins>(logits, rowStarts[rowIdx], rowEnds[rowIdx], outIndices, stride1, topK);
}

}  // namespace dsv4_prefill
}  // namespace vllm

#endif  // DSV4_TOP_K_PER_ROW_PREFILL_CUH_
