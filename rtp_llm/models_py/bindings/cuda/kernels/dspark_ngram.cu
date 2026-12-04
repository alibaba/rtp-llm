#include "rtp_llm/models_py/bindings/cuda/kernels/dspark_ngram.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace rtp_llm {
namespace {

constexpr int      kOrders = 4, kWays = 8, kWidth = 5;
constexpr int      kRing = kDSparkNgramRingTokens, kMask = kRing - 1, kSets = kRing / kWays;
constexpr int      kAllSets = kOrders * kSets, kSeed = kDSparkNgramSeedTokens;
constexpr int      kRowWords     = 3 + kRing + kOrders * kSets * kWays;
constexpr int      kScratchWords = 2 * kAllSets + kOrders * kSeed;
constexpr unsigned kPosition = (1u << 30) - 1, kRepeated = 1u << 30, kBranched = 1u << 31;

struct Row {
    int*            words;
    __device__ int& length() const {
        return words[0];
    }
    __device__ int& first() const {
        return words[1];
    }
    __device__ int& limit() const {
        return words[2];
    }
    __device__ int& token(int pos) const {
        return words[3 + (pos & kMask)];
    }
    __device__ unsigned* ways(int set) const {
        return reinterpret_cast<unsigned*>(words + 3 + kRing) + set * kWays;
    }
};

__device__ int orderLength(int order) {
    constexpr int lengths[kOrders] = {12, 8, 6, 5};
    return lengths[order];
}

__device__ unsigned mix(unsigned hash, int token) {
    return (hash ^ static_cast<unsigned>(token)) * 16777619u;
}
__device__ int keySet(unsigned hash, int order) {
    return order * kSets + ((hash ^ (hash >> 16)) & (kSets - 1));
}
__device__ int historySet(Row h, int pos, int order) {
    unsigned hash = 2166136261u;
    for (int p = pos - orderLength(order); p < pos; ++p) {
        hash = mix(hash, h.token(p));
    }
    return keySet(hash, order);
}

__device__ bool sameKey(Row h, int a, int b, int n) {
    for (int i = 1; i <= n; ++i) {
        if (h.token(a - i) != h.token(b - i)) {
            return false;
        }
    }
    return true;
}

// Use 30 bits for positions and two bits for occurrence/branch flags. At the very rare
// 2^30 crossing append clears the index before admitting entries from the new epoch.
__device__ int epochBase(int last) {
    return static_cast<unsigned>(last) & ~kPosition;
}
__device__ int storedPosition(unsigned entry, int last) {
    return epochBase(last) + static_cast<int>(entry & kPosition);
}
__device__ unsigned positionBits(int pos) {
    return static_cast<unsigned>(pos) & kPosition;
}
__device__ int earliestSuccessor(Row h, int length) {
    return max(h.first(), length - kRing + 32);
}

__device__ unsigned mergeEntry(Row h, unsigned old, int prev, int pos) {
    const unsigned latest = positionBits(max(prev, pos));
    if ((old & ~kPosition) == kBranched && h.token(prev) == h.token(pos)) {
        return latest | kBranched;
    }
    return (old & ~kPosition) | latest | kRepeated | (h.token(prev) != h.token(pos) ? kBranched : 0u);
}

// A seed without set overflow is a commutative reduction: equal keys retain the greatest
// successor position, all successor disagreements, and the multiple-occurrence bit.
__device__ void seedInsert(Row h, unsigned* ways, int pos, int n, int* overflow) {
    for (int way = 0; way < kWays; ++way) {
        auto&    cell = ways[way];
        unsigned seen = atomicCAS(&cell, 0u, positionBits(pos));
        if (!seen) {
            return;
        }
        if (sameKey(h, storedPosition(seen, pos), pos, n)) {
            for (;;) {
                const int prev = storedPosition(seen, pos);
                if (prev == pos) {
                    return;
                }
                unsigned desired = mergeEntry(h, seen, prev, pos);
                if (seen == desired) {
                    return;
                }
                const unsigned observed = atomicCAS(&cell, seen, desired);
                if (seen == observed) {
                    return;
                }
                seen = observed;
            }
        }
    }
    atomicExch(overflow, 1);
}

__global__ void seedIndex(Row h, int start, int length, int limit, int* scratch) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        h.length() = length;
        h.first()  = start;
        h.limit()  = limit;
    }
    int* overflow = scratch + kAllSets;
    int* links    = overflow + kAllSets;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (length - start) * kOrders; i += gridDim.x * blockDim.x) {
        const int rel = i / kOrders, order = i % kOrders, pos = start + rel, n = orderLength(order);
        // No suffix may cross the left edge of the seeded range or the position packing epoch.
        if (rel < n || pos <= epochBase(length - 1) || pos - n < epochBase(length - 1)) {
            continue;
        }
        const int set              = historySet(h, pos, order);
        links[order * kSeed + rel] = atomicExch(scratch + set, rel + 1);
        seedInsert(h, h.ways(set), pos, n, overflow + set);
    }
}

// Contended sets retain the eight distinct keys with the largest absolute positions,
// independent of CTA insertion order. The second pass recovers the complete branch evidence
// of those retained keys. Other sets use the parallel reduction already in the arena.
__global__ void repairSeedSets(Row h, int start, const int* scratch) {
    const int set = blockIdx.x * blockDim.x + threadIdx.x;
    if (set >= kAllSets || !scratch[kAllSets + set]) {
        return;
    }
    const int  order = set / kSets, n = orderLength(order);
    const int* links         = scratch + 2 * kAllSets + order * kSeed;
    int        recent[kWays] = {};
    for (int node = scratch[set]; node; node = links[node - 1]) {
        int pos = start + node - 1, oldest = 0;
        for (int i = 0; i < kWays; ++i) {
            if (recent[i] && sameKey(h, recent[i], pos, n)) {
                oldest = i;
                break;
            }
            if (recent[i] < recent[oldest]) {
                oldest = i;
            }
        }
        recent[oldest] = max(recent[oldest], pos);
    }
    unsigned flags[kWays] = {};
    for (int node = scratch[set]; node; node = links[node - 1]) {
        int pos = start + node - 1;
        for (int i = 0; i < kWays; ++i) {
            if (pos != recent[i] && sameKey(h, recent[i], pos, n)) {
                flags[i] |= kRepeated;
                if (h.token(pos) != h.token(recent[i])) {
                    flags[i] |= kBranched;
                }
                break;
            }
        }
    }
    for (int i = 0; i < kWays; ++i) {
        h.ways(set)[i] = flags[i] | positionBits(recent[i]);
    }
}

__device__ void appendIndex(Row h, int pos, int order, int length) {
    const int n = orderLength(order), base = epochBase(length - 1);
    if (pos - n < max(h.first(), base) || !positionBits(pos)) {
        return;
    }
    const int      lane  = threadIdx.x % kWays;
    const unsigned group = 0xffu << (order * kWays);
    unsigned*      way   = h.ways(historySet(h, pos, order)) + lane;
    const unsigned entry = *way;
    const int      prev  = storedPosition(entry, length - 1);
    const bool     free  = !entry || prev < earliestSuccessor(h, length);
    const unsigned equal = __ballot_sync(group, !free && sameKey(h, prev, pos, n));
    if (equal) {
        if (threadIdx.x == __ffs(equal) - 1) {
            *way = mergeEntry(h, entry, prev, pos);
        }
        return;
    }
    const unsigned empty = __ballot_sync(group, free);
    if (empty) {
        if (threadIdx.x == __ffs(empty) - 1) {
            *way = positionBits(pos);
        }
        return;
    }
    // A full live set may have forgotten other successors for this key. The first
    // subsequent lookup verifies the affected key before returning it.
    int oldest = prev;
    for (int delta = kWays / 2; delta > 0; delta /= 2) {
        oldest = min(oldest, __shfl_xor_sync(group, oldest, delta, kWays));
    }
    if (oldest == prev) {
        *way = positionBits(pos) | kBranched;
    }
}

__global__ void appendBatch(int*       pool,
                            int        slots,
                            const int* ids,
                            const int* tokens,
                            const int* lengths,
                            int64_t    rstride,
                            int64_t    cstride,
                            int64_t    lstride,
                            int        width,
                            int        known_slot = -1,
                            int        anchor     = 0) {
    const int row = blockIdx.x, slot = ids ? ids[row] : known_slot;
    if (slot < 0 || slot >= slots) {
        return;
    }
    Row            h{pool + int64_t(slot) * kRowWords};
    __shared__ int start, end;
    if (threadIdx.x == 0) {
        start       = h.length();
        const int n = lengths ? lengths[row * lstride] : 1;
        end         = start >= 0 && start <= h.limit() && n >= 0 && n <= width ? start + min(n, h.limit() - start) : -1;
        h.length()  = end;
    }
    __syncthreads();
    if (end <= start || start < 0) {
        return;
    }
    if (start && epochBase(start - 1) != epochBase(end - 1)) {
        for (int i = threadIdx.x; i < kOrders * kRing; i += blockDim.x) {
            h.ways(0)[i] = 0;
        }
    }
    for (int i = threadIdx.x; i < end - start; i += blockDim.x) {
        h.token(start + i) = tokens ? tokens[row * rstride + i * cstride] : anchor;
    }
    __syncthreads();
    // The four orders own disjoint sets. Within each order process accepted tokens in
    // chronological order, so reuse and oldest-way eviction have a deterministic result.
    for (int pos = start; pos < end; ++pos) {
        appendIndex(h, pos, threadIdx.x / kWays, end);
        __syncwarp();
    }
}

struct Hit {
    int       token;
    float     rate;
    unsigned* pending;
    int       position;
    int       match;
};
__device__ float rateFor(int match, bool repeated) {
    if (match >= 8 || (match >= 6 && !repeated)) {
        return 0.9125f;
    }
    if (match == 7 || (match == 5 && !repeated)) {
        return 0.7908f;
    }
    return 0;
}

__device__ Hit lookup(Row h, int length, const int* window, int available, int order, int way) {
    const int n = orderLength(order);
    if (available < n) {
        return {};
    }
    unsigned hash = 2166136261u;
    for (int i = available - n; i < available; ++i) {
        hash = mix(hash, window[i]);
    }
    unsigned*      ways  = h.ways(keySet(hash, order));
    const int      floor = earliestSuccessor(h, length);
    const unsigned entry = ways[way], flags = entry & ~kPosition;
    const int      pos = storedPosition(entry, length - 1);
    if (!entry || flags == (kBranched | kRepeated) || pos < floor) {
        return {};
    }
    int match = 0;
    while (match < available && match < 32 && pos - match - 1 >= max(h.first(), length - kRing)
           && h.token(pos - match - 1) == window[available - match - 1]) {
        ++match;
    }
    if (match < n) {
        return {};
    }
    if (flags == kBranched) {
        return {h.token(pos), 0.0f, ways + way, pos, match};
    }
    return {h.token(pos), rateFor(match, flags & kRepeated), nullptr, pos, match};
}

// An entry inserted by live eviction may have a forgotten conflicting successor. On its first
// actual lookup, coalesce a block over the still-observable token window before offering it.
// Remember the result; ordinary misses, retained keys and subsequent lookups need no scan.
__device__ void resolvePending(Row h, int length, int order, Hit& shared_hit) {
    const Hit hit = shared_hit;
    const int n = orderLength(order), tid = threadIdx.x;
    const int first      = max(max(h.first(), length - kRing), epochBase(length - 1));
    const int last_token = h.token(hit.position - 1);
    bool      matches = false, branch = false;
    // Issue eight independent coalesced probes before verifying the sparse token matches.
    constexpr int unroll = 8;
    for (int64_t begin = int64_t(first) + n + tid; begin < length; begin += blockDim.x * unroll) {
        int candidates = 0;
#pragma unroll
        for (int i = 0; i < unroll; ++i) {
            const int64_t p = begin + i * blockDim.x;
            if (p < length && p != hit.position && h.token(static_cast<int>(p) - 1) == last_token) {
                candidates |= 1 << i;
            }
        }
        while (candidates) {
            const int i   = __ffs(candidates) - 1;
            const int pos = static_cast<int>(begin + i * blockDim.x);
            if (sameKey(h, pos, hit.position, n)) {
                matches = true;
                branch |= h.token(pos) != hit.token;
            }
            candidates &= candidates - 1;
        }
    }
    const bool repeated = __syncthreads_or(matches);
    const bool branched = __syncthreads_or(branch);
    if (tid == 0) {
        const unsigned abs   = positionBits(hit.position);
        const unsigned flags = (repeated ? kRepeated : 0u) | (branched ? kBranched : 0u);
        atomicCAS(hit.pending, abs | kBranched, abs | flags);
        shared_hit.rate = branched ? 0.0f : rateFor(hit.match, repeated);
    }
    __syncthreads();
}

template<class Token>
__global__ void lookupBatch(int*         pool,
                            int          slots,
                            const int*   ids,
                            const Token* neural,
                            int64_t      rs,
                            int64_t      cs,
                            int*         output_ids,
                            int*         lengths,
                            float*       output_rates,
                            int          width,
                            const float* neural_rates,
                            int64_t      rate_row_stride,
                            int64_t      rate_col_stride) {
    const int      row = blockIdx.x, lane = threadIdx.x, slot = ids[row];
    const int      prefix_width = neural_rates ? kWidth : 0;
    const int      output_base  = row * (width + prefix_width);
    Row            h{slot >= 0 && slot < slots ? pool + int64_t(slot) * kRowWords : nullptr};
    const int      length = h.words ? h.length() : -1;
    const int      keep   = length > 0 ? min(length - h.first(), 32) : 0;
    __shared__ int window[32 + kWidth + 3], emitted;
    __shared__ Hit hits[kOrders];
    if (lane < keep) {
        window[lane] = h.token(length - keep + lane);
    }
    if (lane < kWidth) {
        const int token     = static_cast<int>(neural[row * rs + lane * cs]);
        window[keep + lane] = token;
        if (neural_rates) {
            output_ids[output_base + lane]   = token;
            output_rates[output_base + lane] = neural_rates[row * rate_row_stride + lane * rate_col_stride];
        }
    }
    if (lane < width) {
        output_ids[output_base + prefix_width + lane]   = 0;
        output_rates[output_base + prefix_width + lane] = 0;
    }
    if (lane == 0) {
        emitted = 0;
    }
    __syncthreads();
    for (int step = 0; step < width && length > 0; ++step) {
        const int order = lane / kWays;
        Hit       hit{};
        if (lane < 32) {
            hit = lookup(h, length, window, keep + kWidth + step, order, lane % kWays);
        }
        if (lane < kOrders) {
            hits[lane] = {};
        }
        __syncthreads();
        if (hit.match) {
            hits[order] = hit;
        }
        __syncthreads();
        for (int order = 0; order < kOrders; ++order) {
            if (hits[order].pending) {
                resolvePending(h, length, order, hits[order]);
            }
            if (hits[order].rate > 0.0f) {
                break;
            }
        }
        if (lane == 0) {
            for (int i = 0; i < kOrders; ++i) {
                if (hits[i].rate > 0) {
                    output_ids[output_base + prefix_width + step]   = hits[i].token;
                    output_rates[output_base + prefix_width + step] = hits[i].rate;
                    window[keep + kWidth + step]                    = hits[i].token;
                    ++emitted;
                    break;
                }
            }
        }
        __syncthreads();
        if (emitted == step) {
            break;
        }
    }
    if (lane == 0) {
        lengths[row] = prefix_width + emitted;
    }
}

void recordUse(const at::Tensor& t, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), stream);
}
struct SlotList {
    int32_t values[256];
};
__global__ void writeSlots(SlotList slots, int* destination, int size) {
    if (threadIdx.x < size) {
        destination[threadIdx.x] = slots.values[threadIdx.x];
    }
}
void checkPool(const at::Tensor& pool) {
    TORCH_CHECK(pool.is_cuda() && pool.scalar_type() == at::kInt && pool.dim() == 2 && pool.size(1) == kRowWords
                    && pool.is_contiguous() && pool.size(0) <= INT_MAX,
                "Invalid DSpARK ngram pool");
}
void checkSlots(const at::Tensor& ids, const at::Tensor& pool) {
    TORCH_CHECK(ids.device() == pool.device() && ids.scalar_type() == at::kInt && ids.dim() == 1 && ids.is_contiguous()
                    && ids.numel() <= INT_MAX,
                "DSpARK ngram slot IDs must be a contiguous CUDA int32 vector");
}
}  // namespace

at::Tensor makeDSparkNgramPool(int slots, const at::TensorOptions& options) {
    TORCH_CHECK(slots > 0 && options.device().is_cuda(), "DSpARK ngram requires positive CUDA slot capacity");
    auto                       pool = at::empty({slots, kRowWords}, options.dtype(at::kInt));
    const c10::cuda::CUDAGuard guard(pool.device());
    // CUDA lazy module loading can synchronize on the first launch. Resolve every kernel
    // entry point for this device while the arena is created, before decode starts.
    cudaFuncAttributes attributes{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, seedIndex));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, repairSeedSets));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, writeSlots));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, appendBatch));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, lookupBatch<int>));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, lookupBatch<int64_t>));
    return pool;
}
at::Tensor makeDSparkNgramSeedScratch(const at::TensorOptions& options) {
    TORCH_CHECK(options.device().is_cuda(), "DSpARK ngram seed scratch requires CUDA");
    return at::empty({kScratchWords}, options.dtype(at::kInt));
}
void seedDSparkNgramSlot(const at::Tensor& pool,
                         int               slot,
                         const at::Tensor& input,
                         int               length,
                         const at::Tensor& scratch,
                         int               absolute_output_limit) {
    checkPool(pool);
    const c10::cuda::CUDAGuard guard(pool.device());
    const int                  count = std::min(length, kSeed), start = length - count;
    TORCH_CHECK(slot >= 0 && slot < pool.size(0) && length >= 0 && absolute_output_limit >= length
                    && input.scalar_type() == at::kInt && input.dim() == 1
                    && (input.numel() == length || input.numel() == count)
                    && (input.device() == pool.device()
                        || (input.device().is_cpu() && input.is_contiguous() && (count == 0 || input.is_pinned())))
                    && scratch.device() == pool.device() && scratch.scalar_type() == at::kInt && scratch.dim() == 1
                    && scratch.numel() == kScratchWords && scratch.is_contiguous(),
                "Invalid DSpARK ngram seed slot, token vector or scratch");
    const auto stream = c10::cuda::getCurrentCUDAStream();
    recordUse(pool, stream);
    recordUse(scratch, stream);
    if (input.is_cuda()) {
        recordUse(input, stream);
    }
    const auto row    = pool.select(0, slot);
    const auto suffix = input.narrow(0, input.numel() - count, count);
    const int  offset = start & kMask, first = std::min(count, kRing - offset);
    if (first) {
        row.narrow(0, 3 + offset, first).copy_(suffix.narrow(0, 0, first), true);
    }
    if (count > first) {
        row.narrow(0, 3, count - first).copy_(suffix.narrow(0, first, count - first), true);
    }
    row.narrow(0, 3 + kRing, kOrders * kRing).zero_();
    scratch.narrow(0, 0, 2 * kAllSets).zero_();
    const int blocks = std::max(1, (count * kOrders + 127) / 128);
    seedIndex<<<blocks, 128, 0, stream>>>(
        {row.data_ptr<int>()}, start, length, absolute_output_limit, scratch.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    repairSeedSets<<<(kAllSets + 127) / 128, 128, 0, stream>>>({row.data_ptr<int>()}, start, scratch.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void uploadDSparkNgramSlotIds(const std::vector<int32_t>& slots, at::Tensor& output) {
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kInt && output.dim() == 1 && output.is_contiguous()
                    && slots.size() <= 256 && static_cast<int64_t>(slots.size()) <= output.numel(),
                "Invalid DSpARK slot upload");
    if (slots.empty()) {
        return;
    }
    const c10::cuda::CUDAGuard guard(output.device());
    const auto                 stream = c10::cuda::getCurrentCUDAStream();
    recordUse(output, stream);
    SlotList list{};
    std::copy(slots.begin(), slots.end(), list.values);
    writeSlots<<<1, 256, 0, stream>>>(list, output.data_ptr<int>(), slots.size());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void appendDSparkNgramAnchor(const at::Tensor& pool, int slot, int32_t anchor) {
    checkPool(pool);
    TORCH_CHECK(slot >= 0 && slot < pool.size(0), "Invalid DSpARK anchor slot");
    const c10::cuda::CUDAGuard guard(pool.device());
    const auto                 stream = c10::cuda::getCurrentCUDAStream();
    recordUse(pool, stream);
    appendBatch<<<1, 32, 0, stream>>>(
        pool.data_ptr<int>(), pool.size(0), nullptr, nullptr, nullptr, 0, 0, 0, 1, slot, anchor);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void appendDSparkNgramHistory(const at::Tensor& pool,
                              const at::Tensor& ids,
                              const at::Tensor& tokens,
                              const at::Tensor& lengths) {
    checkPool(pool);
    checkSlots(ids, pool);
    TORCH_CHECK(tokens.device() == pool.device() && tokens.scalar_type() == at::kInt && tokens.dim() == 2
                    && tokens.size(0) == ids.numel() && tokens.size(1) <= 9 && lengths.device() == pool.device()
                    && lengths.scalar_type() == at::kInt && lengths.dim() == 1 && lengths.numel() == ids.numel(),
                "DSpARK ngram append expects CUDA int32 [B,A<=9] and [B]");
    if (ids.numel() == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(pool.device());
    const auto                 stream = c10::cuda::getCurrentCUDAStream();
    recordUse(pool, stream);
    recordUse(ids, stream);
    recordUse(tokens, stream);
    recordUse(lengths, stream);
    appendBatch<<<ids.numel(), 32, 0, stream>>>(pool.data_ptr<int>(),
                                                pool.size(0),
                                                ids.data_ptr<int>(),
                                                tokens.data_ptr<int>(),
                                                lengths.data_ptr<int>(),
                                                tokens.stride(0),
                                                tokens.stride(1),
                                                lengths.stride(0),
                                                tokens.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void extendDSparkNgramTail(const at::Tensor& pool,
                           const at::Tensor& slots,
                           const at::Tensor& ids,
                           at::Tensor&       tail,
                           at::Tensor&       lengths,
                           at::Tensor&       rates,
                           const at::Tensor& neural_rates) {
    checkPool(pool);
    checkSlots(slots, pool);
    const bool write_neural_prefix = neural_rates.defined();
    const int  prefix_width        = write_neural_prefix ? kWidth : 0;
    TORCH_CHECK(!write_neural_prefix
                    || (neural_rates.device() == pool.device() && neural_rates.scalar_type() == at::kFloat
                        && neural_rates.sizes() == ids.sizes()),
                "Invalid DSpARK neural confidence rates");
    TORCH_CHECK(
        ids.device() == pool.device() && (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong)
            && ids.dim() == 2 && ids.size(0) == slots.numel() && ids.size(1) == kWidth && tail.device() == ids.device()
            && tail.scalar_type() == at::kInt && tail.dim() == 2 && tail.size(0) == ids.size(0)
            && (tail.size(1) == prefix_width + 2 || tail.size(1) == prefix_width + 3) && tail.is_contiguous()
            && rates.device() == ids.device() && rates.scalar_type() == at::kFloat && rates.sizes() == tail.sizes()
            && rates.is_contiguous() && lengths.device() == ids.device() && lengths.scalar_type() == at::kInt
            && lengths.dim() == 1 && lengths.numel() == slots.numel() && lengths.is_contiguous(),
        "Invalid DSpARK ngram tail arguments");
    if (ids.size(0) == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(pool.device());
    const auto                 stream = c10::cuda::getCurrentCUDAStream();
    recordUse(pool, stream);
    recordUse(slots, stream);
    recordUse(ids, stream);
    if (write_neural_prefix) {
        recordUse(neural_rates, stream);
    }
    recordUse(tail, stream);
    recordUse(lengths, stream);
    recordUse(rates, stream);
    auto launch = [&](auto* input) {
        lookupBatch<<<ids.size(0), 256, 0, stream>>>(pool.data_ptr<int>(),
                                                     pool.size(0),
                                                     slots.data_ptr<int>(),
                                                     input,
                                                     ids.stride(0),
                                                     ids.stride(1),
                                                     tail.data_ptr<int>(),
                                                     lengths.data_ptr<int>(),
                                                     rates.data_ptr<float>(),
                                                     tail.size(1) - prefix_width,
                                                     write_neural_prefix ? neural_rates.data_ptr<float>() : nullptr,
                                                     write_neural_prefix ? neural_rates.stride(0) : 0,
                                                     write_neural_prefix ? neural_rates.stride(1) : 0);
    };
    if (ids.scalar_type() == at::kInt) {
        launch(ids.data_ptr<int>());
    } else {
        launch(ids.data_ptr<int64_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace rtp_llm
