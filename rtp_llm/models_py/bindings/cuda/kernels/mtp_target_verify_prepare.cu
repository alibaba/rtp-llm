#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/macros/Macros.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>
#include <math_constants.h>
#include <type_traits>

namespace rtp_llm {

namespace {

constexpr int kRowsPerLaunch    = 64;
constexpr int kPrepareBlockSize = 256;

// Keep the four-item radix sort specialization for the common 128-row batches.
constexpr int kBudgetSmallBatch = 128;
constexpr int kBudgetMaxBatch   = 256;
constexpr int kBudgetMaxGamma   = 8;

struct DSparkBudgetedVerifyPrepare {
    const float*   rates;
    const int32_t *anchors, *proposals, *history, *bases, *prefixes;
    int32_t *      valid_lengths, *tokens, *query_lengths, *lm_indexes, *output_history, *positions;
    int32_t *      owned_proposals, *dense_tokens, *dense_positions, *sequence_lengths_plus_1;
    int64_t*       packed_to_dense;
    int32_t*       dense_to_packed;
    int32_t        batch, gamma, factor, budget;
    int64_t        anchor_stride, proposal_row_stride, proposal_col_stride;
    int64_t        history_row_stride, history_col_stride, base_row_stride, base_col_stride, prefix_stride;
};

template<int BatchCapacity>
struct DSparkBudgetOrder {
    int32_t rows[BatchCapacity];
};

// RTP's default nvcc flags flush subnormals. The planner must retain the
// original Torch FP32 products and their ordering, including underflow ties.
__device__ __forceinline__ float budgetMultiply(float left, float right) {
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(left), "f"(right));
    return result;
}

__device__ __forceinline__ float budgetCleanRate(float value) {
    const uint32_t bits      = __float_as_uint(value);
    const uint32_t magnitude = bits & 0x7fffffffu;
    // Bit comparisons avoid the TU's ftz=true affecting subnormal validity.
    return magnitude <= 0x3f800000u && ((bits & 0x80000000u) == 0 || magnitude == 0) ? value : 0.0f;
}

__device__ __forceinline__ int32_t budgetVerifyToken(const DSparkBudgetedVerifyPrepare& p, int32_t row, int32_t step) {
    return step == 0 ? p.anchors[row * p.anchor_stride] :
                       p.proposals[row * p.proposal_row_stride + (step - 1) * p.proposal_col_stride];
}

using BudgetScan = cub::BlockScan<int32_t, kPrepareBlockSize>;

template<int BatchCapacity>
__global__ void mtpDSparkBudgetedVerifyPrepareKernel(DSparkBudgetedVerifyPrepare      p,
                                                     DSparkBudgetOrder<BatchCapacity> order) {
    constexpr int kCapacity  = BatchCapacity * kBudgetMaxGamma;
    constexpr int kSortItems = kCapacity / kPrepareBlockSize;
    static_assert(BatchCapacity <= kPrepareBlockSize && kCapacity % kPrepareBlockSize == 0);
    using BudgetSort = cub::BlockRadixSort<uint64_t, kPrepareBlockSize, kSortItems, uint32_t>;
    union BudgetScratch {
        typename BudgetSort::TempStorage sort;
        BudgetScan::TempStorage          scan;
    };

    __shared__ BudgetScratch scratch;
    __shared__ uint32_t      scores[kCapacity];
    __shared__ int32_t       lengths[BatchCapacity];
    const int32_t            row = threadIdx.x;
    if (row < p.batch) {
        lengths[row] = 0;
        if (p.budget > 0) {
            float products[kBudgetMaxGamma];
#pragma unroll
            for (int pos = 0; pos < kBudgetMaxGamma; ++pos) {
                products[pos] = pos < p.gamma ? budgetCleanRate(p.rates[row * p.gamma + pos]) : 1.0f;
            }
            // This is Torch2.11 ScanUtils.cuh's innermost Sklansky association,
            // restricted to the first eight positions. In particular p3 is
            // (r3*r2)*(r1*r0), rather than sequential multiplication.
#pragma unroll
            for (int span = 1; span < kBudgetMaxGamma; span <<= 1) {
#pragma unroll
                for (int pos = 0; pos < kBudgetMaxGamma; ++pos) {
                    if (pos & span) {
                        const int source = (pos & ~(span * 2 - 1)) + span - 1;
                        products[pos]    = budgetMultiply(products[pos], products[source]);
                    }
                }
            }
            uint32_t prefix_min = 0x3f800000u;
#pragma unroll
            for (int pos = 0; pos < kBudgetMaxGamma; ++pos) {
                if (pos < p.gamma) {
                    const uint32_t product = __float_as_uint(products[pos]);
                    if ((product & 0x7fffffffu) < (prefix_min & 0x7fffffffu)) {
                        prefix_min = product;
                    }
                    scores[row * p.gamma + pos] = prefix_min;
                }
            }
        }
    }
    __syncthreads();
    if (p.budget > 0) {
        uint64_t keys[kSortItems];
        uint32_t candidates[kSortItems];
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int32_t  stable_index = threadIdx.x * kSortItems + item;
            const bool     live         = stable_index < p.batch * p.gamma;
            const int32_t  source = live ? order.rows[stable_index / p.gamma] * p.gamma + stable_index % p.gamma : 0;
            const uint32_t score  = live && (scores[source] & 0x7fffffffu) != 0 ? scores[source] : 0;
            keys[item] =
                live ? (static_cast<uint64_t>(score) << 32) | (0xffffffffu - static_cast<uint32_t>(stable_index)) : 0;
            candidates[item] = source;
        }
        BudgetSort(scratch.sort).SortDescending(keys, candidates);
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            if (threadIdx.x * kSortItems + item < p.budget) {
                atomicAdd(lengths + candidates[item] / p.gamma, 1);
            }
        }
    }
    __syncthreads();
    const int32_t query_length = row < p.batch ? lengths[row] + 1 : 0;
    int32_t       query_start;
    BudgetScan(scratch.scan).ExclusiveSum(query_length, query_start);
    __syncthreads();
    if (row >= p.batch) {
        return;
    }
    p.valid_lengths[row] = lengths[row];
    p.query_lengths[row] = query_length;
    p.sequence_lengths_plus_1[row] =
        static_cast<int32_t>(static_cast<uint32_t>(p.prefixes[row * p.prefix_stride]) + 1u);
    const int32_t width = p.gamma + 1;
    for (int32_t pos = 0; pos < width; ++pos) {
        const int32_t token               = budgetVerifyToken(p, row, pos);
        p.dense_tokens[row * width + pos] = token;
        if (p.owned_proposals && pos != 0) {
            p.owned_proposals[row * p.gamma + pos - 1] = token;
        }
        for (int32_t factor = 0; factor < p.factor; ++factor) {
            const auto base = static_cast<uint32_t>(p.bases[row * p.base_row_stride + factor * p.base_col_stride]);
            p.dense_positions[(row * width + pos) * p.factor + factor] = static_cast<int32_t>(base + pos);
        }
        p.dense_to_packed[row * width + pos] = pos < query_length ? query_start + pos : -1;
        if (pos >= query_length) {
            continue;
        }
        const int32_t packed      = query_start + pos;
        p.tokens[packed]          = token;
        p.lm_indexes[packed]      = packed;
        p.packed_to_dense[packed] = static_cast<int64_t>(row) * width + pos;
        for (int32_t factor = 0; factor < p.factor; ++factor) {
            p.positions[packed * p.factor + factor] = p.dense_positions[(row * width + pos) * p.factor + factor];
        }
        if (p.output_history) {
            for (int32_t col = 0; col < 4; ++col) {
                p.output_history[packed * 4 + col] =
                    col <= pos ? budgetVerifyToken(p, row, pos - col) :
                                 p.history[row * p.history_row_stride + (col - pos) * p.history_col_stride];
            }
        }
    }
}

template<int BatchCapacity>
void launchDSparkBudgetedVerifyPrepare(const DSparkBudgetedVerifyPrepare& params,
                                       const std::vector<int64_t>&        stable_order,
                                       cudaStream_t                       stream) {
    static_assert(sizeof(params) + sizeof(DSparkBudgetOrder<BatchCapacity>) < 4096,
                  "DSpARK budget launch arguments must fit legacy CUDA limit");
    DSparkBudgetOrder<BatchCapacity> order{};
    std::copy(stable_order.begin(), stable_order.end(), order.rows);
    mtpDSparkBudgetedVerifyPrepareKernel<BatchCapacity><<<1, kPrepareBlockSize, 0, stream>>>(params, order);
}

struct DSparkVerifyPrepare {
    const int32_t *anchors, *proposals, *history, *bases;
    int32_t *      tokens, *lengths, *lm_indexes, *output_history, *positions;
    int64_t        batch, width, factor, anchor_stride, proposal_row_stride, proposal_col_stride;
    int64_t        history_row_stride, history_col_stride, base_row_stride, base_col_stride;
    int32_t*       owned_proposals = nullptr;
};

__device__ int32_t dsparkVerifyToken(const DSparkVerifyPrepare& p, int64_t row, int64_t step) {
    return step == 0 ? p.anchors[row * p.anchor_stride] :
                       p.proposals[row * p.proposal_row_stride + (step - 1) * p.proposal_col_stride];
}

__global__ void mtpDSparkVerifyPrepareKernel(DSparkVerifyPrepare p, int64_t work_items) {
    const int64_t tokens = p.batch * p.width;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < work_items;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (i < p.batch) {
            p.lengths[i] = p.width;
        }
        if (i < tokens) {
            const auto step  = i % p.width;
            const auto token = dsparkVerifyToken(p, i / p.width, step);
            p.tokens[i]      = token;
            p.lm_indexes[i]  = i;
            if (p.owned_proposals && step != 0) {
                p.owned_proposals[(i / p.width) * (p.width - 1) + step - 1] = token;
            }
        }
        if (p.output_history && i < tokens * 4) {
            const int64_t token = i / 4, col = i % 4, row = token / p.width, step = token % p.width;
            p.output_history[i] = col <= step ?
                                      dsparkVerifyToken(p, row, step - col) :
                                      p.history[row * p.history_row_stride + (col - step) * p.history_col_stride];
        }
        if (p.positions && i < tokens * p.factor) {
            const int64_t token = i / p.factor, col = i % p.factor;
            p.positions[i] = p.bases[(token / p.width) * p.base_row_stride + col * p.base_col_stride] + token % p.width;
        }
    }
}

template<typename Token, typename Length>
__global__ void mtpAdvanceEngramTokenWindowsKernel(const Token*  anchor,
                                                   const Token*  tokens,
                                                   const Length* lengths,
                                                   Token*        output,
                                                   int64_t       count,
                                                   int64_t       width,
                                                   int64_t       anchor_row_stride,
                                                   int64_t       anchor_col_stride,
                                                   int64_t       token_row_stride,
                                                   int64_t       token_col_stride,
                                                   int64_t       length_stride) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t row = idx / 4, col = idx % 4;
        const int64_t accepted = lengths[row * length_stride];
        CUDA_KERNEL_ASSERT(accepted >= 0 && accepted <= width);
        output[idx] = col < accepted ? tokens[row * token_row_stride + (accepted - 1 - col) * token_col_stride] :
                                       anchor[row * anchor_row_stride + (col - accepted) * anchor_col_stride];
    }
}

template<typename Row>
struct PrepareRows {
    Row rows[kRowsPerLaunch];
};

struct PageSnapshotRow {
    const int32_t* source[2] = {};
    int64_t        stride[2] = {};
    int64_t        width[2]  = {};
};

struct PageSnapshotGather {
    PrepareRows<PageSnapshotRow> rows;
    const int32_t*               host[2];
    int32_t*                     output[2];
    int64_t                      groups[2], width[2], host_group_stride[2], host_row_stride[2];
    int64_t                      batch, offset;
};

struct EngramUpdate {
    const int32_t* anchor            = nullptr;
    const int32_t* tokens            = nullptr;
    int32_t*       output            = nullptr;
    int64_t        anchor_row_stride = 0, anchor_col_stride = 0;
    int64_t        token_row_stride = 0, token_col_stride = 0, width = 0;
};
static_assert(sizeof(PageSnapshotGather) < 4096, "Keep snapshot launch parameters below the CUDA 4 KiB limit");

__global__ void mtpGatherPageSnapshotsKernel(PageSnapshotGather params) {
    const int     table = blockIdx.z;
    const int64_t group = blockIdx.x;
    if (group >= params.groups[table]) {
        return;
    }
    const auto  row    = params.rows.rows[blockIdx.y];
    const auto  index  = params.offset + blockIdx.y;
    const auto* source = row.source[table];
    const auto* host =
        params.host[table] + group * params.host_group_stride[table] + index * params.host_row_stride[table];
    auto* output = params.output[table] + (group * params.batch + index) * params.width[table];
    for (int64_t col = threadIdx.x; col < params.width[table]; col += blockDim.x) {
        output[col] = source && col < row.width[table] ? source[group * row.stride[table] + col] : host[col];
    }
}

static_assert(std::is_trivially_copyable<MtpRoundHeadRow>::value, "CUDA launch rows must be trivially copyable");
static_assert(sizeof(PrepareRows<MtpRoundHeadRow>) + 64 <= 4096, "Keep launch parameters below the CUDA 4 KiB limit");

int prepareGridSize(int64_t work_items) {
    return static_cast<int>(std::min<int64_t>((work_items + kPrepareBlockSize - 1) / kPrepareBlockSize, 65535));
}

__global__ void mtpDSparkRoundHeadPrepareKernel(PrepareRows<MtpRoundHeadRow> rows,
                                                int32_t* __restrict__ anchors,
                                                int32_t* __restrict__ committed_ends,
                                                int32_t* __restrict__ combo_tokens,
                                                int32_t batch_size,
                                                int32_t width,
                                                int32_t mask_token) {
    const int64_t count = static_cast<int64_t>(batch_size) * width;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t row_idx = static_cast<int32_t>(idx / width);
        if (idx % width != 0) {
            combo_tokens[idx] = mask_token;
            continue;
        }
        const auto row    = rows.rows[row_idx];
        int32_t    anchor = row.anchor;
        if (row.tokens != nullptr) {
            const int64_t token_idx = static_cast<int64_t>(*row.accept_len) - 1;
            CUDA_KERNEL_ASSERT(token_idx >= 0 && token_idx < row.token_count);
            anchor = row.tokens[token_idx * row.token_stride];
        }
        const int32_t end       = row.sequence != nullptr ? *row.sequence + row.sequence_bias : row.sequence_value;
        anchors[row_idx]        = anchor;
        committed_ends[row_idx] = end;
        combo_tokens[idx]       = anchor;
    }
}

__global__ void mtpDispatchStatePrepareRowsKernel(PrepareRows<MtpSequenceRow> rows,
                                                  const int32_t* __restrict__ accept_len,
                                                  int32_t* __restrict__ prev_seq_len,
                                                  int32_t* __restrict__ next_seq_len,
                                                  int64_t* __restrict__ hidden_idx,
                                                  int32_t      batch_size,
                                                  EngramUpdate history) {
    const int32_t idx = threadIdx.x;
    if (idx < batch_size) {
        const auto    row      = rows.rows[idx];
        const int32_t previous = row.sequence_length != nullptr ? *row.sequence_length : row.host_sequence_length;
        const int32_t accepted = accept_len[idx];
        prev_seq_len[idx]      = previous;
        next_seq_len[idx]      = previous + accepted;
        hidden_idx[idx]        = static_cast<int64_t>(accepted) - 1;
        if (history.output) {
            CUDA_KERNEL_ASSERT(accepted >= 0 && accepted <= history.width);
            for (int col = 0; col < 4; ++col) {
                history.output[idx * 4 + col] =
                    col < accepted ?
                        history
                            .tokens[idx * history.token_row_stride + (accepted - 1 - col) * history.token_col_stride] :
                        history.anchor[idx * history.anchor_row_stride + (col - accepted) * history.anchor_col_stride];
            }
        }
    }
}

__global__ void mtpPositionGatherKernel(PrepareRows<const int32_t*> rows,
                                        int32_t* __restrict__ bases,
                                        int32_t batch_size,
                                        int64_t factor) {
    const int64_t count = batch_size * factor;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        bases[idx] = rows.rows[idx / factor][idx % factor];
    }
}

__global__ void mtpPositionExpandKernel(const int32_t* __restrict__ bases,
                                        int32_t* __restrict__ output,
                                        int64_t count,
                                        int64_t factor,
                                        int64_t width,
                                        int64_t row_stride) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t row_step = idx / factor;
        output[idx] = bases[(row_step / width) * row_stride + idx % factor] + static_cast<int32_t>(row_step % width);
    }
}

__global__ void mtpTargetVerifyPrepareKernel(const int32_t* __restrict__ sequence_lengths,
                                             int32_t* __restrict__ input_lengths,
                                             int32_t* __restrict__ prefix_lengths,
                                             int32_t* __restrict__ sequence_lengths_plus_1,
                                             int32_t* __restrict__ lm_output_indexes,
                                             int32_t tokens_per_batch,
                                             int32_t batch_size) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= batch_size) {
        return;
    }
    input_lengths[idx]           = tokens_per_batch;
    prefix_lengths[idx]          = sequence_lengths[idx];
    sequence_lengths_plus_1[idx] = sequence_lengths[idx] + 1;
    lm_output_indexes[idx]       = idx * tokens_per_batch;
}

__global__ void mtpSpecDecodeMetadataPrepareKernel(int32_t* __restrict__ input_lengths,
                                                   int32_t* __restrict__ lm_output_indexes,
                                                   int32_t tokens_per_batch,
                                                   int32_t batch_size) {
    const int32_t total_tokens = batch_size * tokens_per_batch;
    const int32_t idx          = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < batch_size) {
        input_lengths[idx] = tokens_per_batch;
    }
    if (idx < total_tokens) {
        lm_output_indexes[idx] = idx;
    }
}

struct SpecDecodeTokenColumns {
    const int32_t* ptr[kMaxSpecDecodeTokenColumns];
};

__global__ void mtpSpecDecodeTokensMetadataPrepareKernel(SpecDecodeTokenColumns columns,
                                                         int32_t* __restrict__ spec_tokens,
                                                         int32_t* __restrict__ input_lengths,
                                                         int32_t* __restrict__ lm_output_indexes,
                                                         int32_t tokens_per_batch,
                                                         int32_t batch_size) {
    const int32_t total_tokens = batch_size * tokens_per_batch;
    const int32_t idx          = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_tokens) {
        return;
    }

    const int32_t batch_idx = idx / tokens_per_batch;
    const int32_t token_idx = idx - batch_idx * tokens_per_batch;

    spec_tokens[idx]       = columns.ptr[token_idx][batch_idx];
    lm_output_indexes[idx] = idx;
    if (token_idx == 0) {
        input_lengths[batch_idx] = tokens_per_batch;
    }
}

void checkCudaI32Vector(const torch::Tensor& tensor, const char* name, int64_t batch_size) {
    RTP_LLM_CHECK_WITH_INFO(tensor.defined(), "%s must be defined", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.is_cuda(), "%s must be CUDA", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32, "%s must be int32", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "%s must be contiguous", name);
    RTP_LLM_CHECK_WITH_INFO(
        tensor.numel() >= batch_size, "%s numel %ld is smaller than batch_size %ld", name, tensor.numel(), batch_size);
}

void checkCudaVector(const torch::Tensor& tensor, const char* name, int64_t batch_size, torch::ScalarType dtype) {
    RTP_LLM_CHECK_WITH_INFO(tensor.defined() && tensor.is_cuda(), "%s must be a CUDA tensor", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == dtype, "%s has an unexpected dtype", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.dim() == 1 && tensor.numel() == batch_size && tensor.is_contiguous(),
                            "%s must be a contiguous vector of length %ld",
                            name,
                            batch_size);
}

}  // namespace

MtpDSparkVerifyInputs tryMtpDSparkVerifyPrepare(const torch::Tensor& anchors,
                                                const torch::Tensor& proposals,
                                                const torch::Tensor& history,
                                                const torch::Tensor& position_bases,
                                                cudaStream_t         stream,
                                                bool                 copy_proposals) {
    auto eligible = [&](const torch::Tensor& t) {
        return t.defined() && t.is_cuda() && t.scalar_type() == torch::kInt32
               && t.get_device() == at::cuda::current_device();
    };
    if (!eligible(anchors) || anchors.dim() != 1 || !eligible(proposals) || proposals.dim() != 2
        || proposals.size(0) != anchors.numel() || proposals.size(1) >= std::numeric_limits<int32_t>::max()) {
        return {};
    }
    const int64_t batch = anchors.numel(), width = proposals.size(1) + 1;
    if (batch > std::numeric_limits<int32_t>::max() / width) {
        return {};
    }
    if (history.defined()
        && (!eligible(history) || history.dim() != 2 || history.size(0) != batch || history.size(1) != 4)) {
        return {};
    }
    const bool has_positions = position_bases.defined() && position_bases.numel() > 0;
    if (has_positions && (!eligible(position_bases) || position_bases.dim() != 2 || position_bases.size(0) != batch)) {
        return {};
    }
    const int64_t factor = has_positions ? position_bases.size(1) : 0;
    const int64_t count  = batch * width;
    if (factor > std::numeric_limits<int64_t>::max() / std::max<int64_t>(1, count)) {
        return {};
    }
    MtpDSparkVerifyInputs out;
    out.tokens        = torch::empty({count}, anchors.options());
    out.input_lengths = torch::empty({batch}, anchors.options());
    out.lm_indexes    = torch::empty({count}, anchors.options());
    if (copy_proposals) {
        out.proposals = torch::empty({batch, width - 1}, anchors.options());
    }
    if (history.defined()) {
        out.history = torch::empty({count, 4}, anchors.options());
    }
    if (has_positions) {
        out.positions = torch::empty({count * factor}, anchors.options());
    }
    if (batch == 0) {
        return out;
    }
    DSparkVerifyPrepare params{anchors.data_ptr<int32_t>(),
                               proposals.data_ptr<int32_t>(),
                               history.defined() ? history.data_ptr<int32_t>() : nullptr,
                               has_positions ? position_bases.data_ptr<int32_t>() : nullptr,
                               out.tokens.data_ptr<int32_t>(),
                               out.input_lengths.data_ptr<int32_t>(),
                               out.lm_indexes.data_ptr<int32_t>(),
                               out.history.defined() ? out.history.data_ptr<int32_t>() : nullptr,
                               out.positions.defined() ? out.positions.data_ptr<int32_t>() : nullptr,
                               batch,
                               width,
                               factor,
                               anchors.stride(0),
                               proposals.stride(0),
                               proposals.stride(1),
                               history.defined() ? history.stride(0) : 0,
                               history.defined() ? history.stride(1) : 0,
                               has_positions ? position_bases.stride(0) : 0,
                               has_positions ? position_bases.stride(1) : 0};
    params.owned_proposals   = out.proposals.defined() ? out.proposals.data_ptr<int32_t>() : nullptr;
    const int64_t work_items = count * std::max<int64_t>(history.defined() ? 4 : 1, factor);
    mtpDSparkVerifyPrepareKernel<<<prepareGridSize(work_items), kPrepareBlockSize, 0, stream>>>(params, work_items);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto cuda_stream = c10::cuda::getStreamFromExternal(stream, anchors.get_device());
    for (const auto& t : {anchors, proposals, history, position_bases}) {
        if (t.defined() && t.is_cuda()) {
            c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), cuda_stream);
        }
    }
    return out;
}

MtpDSparkBudgetedVerifyInputs tryMtpDSparkBudgetedVerifyPrepare(const torch::Tensor&        rates,
                                                                const std::vector<int64_t>& stable_order_host,
                                                                const torch::Tensor&        anchors,
                                                                const torch::Tensor&        proposals,
                                                                const torch::Tensor&        history,
                                                                const torch::Tensor&        position_bases,
                                                                const torch::Tensor&        prefix_lengths,
                                                                int64_t                     total_draft_budget,
                                                                cudaStream_t                stream,
                                                                bool                        copy_proposals,
                                                                bool                        allow_full_budget) {
    if (!rates.defined() || !rates.is_cuda() || rates.scalar_type() != torch::kFloat32 || rates.dim() != 2
        || !rates.is_contiguous()) {
        return {};
    }
    const int64_t batch = rates.size(0), gamma = rates.size(1);
    if (batch < 2 || batch > kBudgetMaxBatch || gamma < 1 || gamma > kBudgetMaxGamma || total_draft_budget < 0
        || total_draft_budget > batch * gamma || (total_draft_budget == batch * gamma && !allow_full_budget)) {
        return {};
    }
    auto eligible = [&](const torch::Tensor& tensor) {
        return tensor.defined() && tensor.is_cuda() && tensor.scalar_type() == torch::kInt32
               && tensor.device() == rates.device();
    };
    if (!eligible(anchors) || anchors.dim() != 1 || anchors.numel() != batch || !eligible(proposals)
        || proposals.dim() != 2 || proposals.size(0) != batch || proposals.size(1) != gamma || !eligible(prefix_lengths)
        || prefix_lengths.dim() != 1 || prefix_lengths.numel() != batch) {
        return {};
    }
    if (history.defined()
        && (!eligible(history) || history.dim() != 2 || history.size(0) != batch || history.size(1) != 4)) {
        return {};
    }
    const bool has_positions = position_bases.defined() && position_bases.numel() > 0;
    if (has_positions
        && (!eligible(position_bases) || position_bases.dim() != 2 || position_bases.size(0) != batch
            || position_bases.size(1) > 16)) {
        return {};
    }
    TORCH_CHECK(stable_order_host.size() == static_cast<size_t>(batch),
                "DSpARK budgeted verify requires one stable identity index per batch row");
    bool seen[kBudgetMaxBatch] = {};
    for (auto row : stable_order_host) {
        TORCH_CHECK(row >= 0 && row < batch && !seen[row],
                    "DSpARK budgeted verify stable identity indices must be a permutation");
        seen[row] = true;
    }
    c10::cuda::CUDAGuard          guard(rates.device());
    const int64_t                 factor = has_positions ? position_bases.size(1) : 0;
    const int64_t                 width = gamma + 1, packed_rows = batch + total_draft_budget;
    const auto                    options = anchors.options();
    MtpDSparkBudgetedVerifyInputs out;
    out.valid_draft_lengths     = torch::empty({batch}, options);
    out.packed_to_dense         = torch::empty({packed_rows}, options.dtype(torch::kInt64));
    out.dense_to_packed         = torch::empty({batch * width}, options);
    out.dense_tokens            = torch::empty({batch, width}, options);
    out.sequence_lengths_plus_1 = torch::empty({batch}, options);
    out.packed.tokens           = torch::empty({packed_rows}, options);
    out.packed.input_lengths    = torch::empty({batch}, options);
    out.packed.lm_indexes       = torch::empty({packed_rows}, options);
    if (copy_proposals) {
        out.packed.proposals = torch::empty({batch, gamma}, options);
    }
    if (history.defined()) {
        out.packed.history = torch::empty({packed_rows, 4}, options);
    }
    if (has_positions) {
        out.packed.positions = torch::empty({packed_rows * factor}, options);
        out.dense_positions  = torch::empty({batch * width * factor}, options);
    }
    DSparkBudgetedVerifyPrepare params{};
    params.rates           = rates.data_ptr<float>();
    params.anchors         = anchors.data_ptr<int32_t>();
    params.proposals       = proposals.data_ptr<int32_t>();
    params.history         = history.defined() ? history.data_ptr<int32_t>() : nullptr;
    params.bases           = has_positions ? position_bases.data_ptr<int32_t>() : nullptr;
    params.prefixes        = prefix_lengths.data_ptr<int32_t>();
    params.valid_lengths   = out.valid_draft_lengths.data_ptr<int32_t>();
    params.tokens          = out.packed.tokens.data_ptr<int32_t>();
    params.query_lengths   = out.packed.input_lengths.data_ptr<int32_t>();
    params.lm_indexes      = out.packed.lm_indexes.data_ptr<int32_t>();
    params.output_history  = out.packed.history.defined() ? out.packed.history.data_ptr<int32_t>() : nullptr;
    params.positions       = out.packed.positions.defined() ? out.packed.positions.data_ptr<int32_t>() : nullptr;
    params.owned_proposals = out.packed.proposals.defined() ? out.packed.proposals.data_ptr<int32_t>() : nullptr;
    params.dense_tokens    = out.dense_tokens.data_ptr<int32_t>();
    params.dense_positions = out.dense_positions.defined() ? out.dense_positions.data_ptr<int32_t>() : nullptr;
    params.sequence_lengths_plus_1 = out.sequence_lengths_plus_1.data_ptr<int32_t>();
    params.packed_to_dense         = out.packed_to_dense.data_ptr<int64_t>();
    params.dense_to_packed         = out.dense_to_packed.data_ptr<int32_t>();
    params.batch                   = static_cast<int32_t>(batch);
    params.gamma                   = static_cast<int32_t>(gamma);
    params.factor                  = static_cast<int32_t>(factor);
    params.budget                  = static_cast<int32_t>(total_draft_budget);
    params.anchor_stride           = anchors.stride(0);
    params.proposal_row_stride     = proposals.stride(0);
    params.proposal_col_stride     = proposals.stride(1);
    params.history_row_stride      = history.defined() ? history.stride(0) : 0;
    params.history_col_stride      = history.defined() ? history.stride(1) : 0;
    params.base_row_stride         = has_positions ? position_bases.stride(0) : 0;
    params.base_col_stride         = has_positions ? position_bases.stride(1) : 0;
    params.prefix_stride           = prefix_lengths.stride(0);
    if (batch <= kBudgetSmallBatch) {
        launchDSparkBudgetedVerifyPrepare<kBudgetSmallBatch>(params, stable_order_host, stream);
    } else {
        launchDSparkBudgetedVerifyPrepare<kBudgetMaxBatch>(params, stable_order_host, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto cuda_stream = c10::cuda::getStreamFromExternal(stream, anchors.get_device());
    for (const auto& source : {rates, anchors, proposals, history, position_bases, prefix_lengths}) {
        if (source.defined() && source.is_cuda()) {
            c10::cuda::CUDACachingAllocator::recordStream(source.storage().data_ptr(), cuda_stream);
        }
    }
    return out;
}

bool tryMtpGatherPageSnapshots(const torch::Tensor&              physical_host,
                               const torch::Tensor&              kernel_host,
                               const std::vector<torch::Tensor>& physical_snapshots,
                               const std::vector<torch::Tensor>& kernel_snapshots,
                               torch::Tensor&                    physical_output,
                               torch::Tensor&                    kernel_output,
                               cudaStream_t                      stream) {
    const torch::Tensor               hosts[2]     = {physical_host, kernel_host};
    const std::vector<torch::Tensor>* snapshots[2] = {&physical_snapshots, &kernel_snapshots};
    for (int table = 0; table < 2; ++table) {
        const auto& host = hosts[table];
        if (!host.defined() || !host.device().is_cpu() || (host.numel() > 0 && !host.is_pinned())
            || host.scalar_type() != torch::kInt32 || host.dim() != 3 || host.stride(2) != 1
            || snapshots[table]->size() != static_cast<size_t>(host.size(1))) {
            return false;
        }
    }
    if (physical_host.size(1) != kernel_host.size(1)) {
        return false;
    }
    const auto device = c10::cuda::current_device();
    for (int table = 0; table < 2; ++table) {
        for (const auto& snapshot : *snapshots[table]) {
            if (snapshot.defined()
                && (!snapshot.is_cuda() || snapshot.get_device() != device || snapshot.scalar_type() != torch::kInt32
                    || snapshot.dim() != 3 || snapshot.size(0) != hosts[table].size(0) || snapshot.size(1) != 1
                    || snapshot.size(2) > hosts[table].size(2) || snapshot.stride(2) != 1)) {
                return false;
            }
        }
    }
    torch::Tensor outputs[2];
    auto          storage = torch::empty({physical_host.numel() + kernel_host.numel()},
                                physical_host.options().device(torch::kCUDA).pinned_memory(false));
    outputs[0]            = storage.narrow(0, 0, physical_host.numel()).view(physical_host.sizes());
    outputs[1]            = storage.narrow(0, physical_host.numel(), kernel_host.numel()).view(kernel_host.sizes());
    PageSnapshotGather params{};
    params.batch = physical_host.size(1);
    for (int table = 0; table < 2; ++table) {
        const auto& host                = hosts[table];
        params.host[table]              = host.data_ptr<int32_t>();
        params.output[table]            = outputs[table].data_ptr<int32_t>();
        params.groups[table]            = host.size(0);
        params.width[table]             = host.size(2);
        params.host_group_stride[table] = host.stride(0);
        params.host_row_stride[table]   = host.stride(1);
        for (const auto& snapshot : *snapshots[table]) {
            if (snapshot.defined()) {
                c10::cuda::CUDACachingAllocator::recordStream(snapshot.storage().data_ptr(),
                                                              at::cuda::getCurrentCUDAStream());
            }
        }
    }
    const auto groups = std::max(params.groups[0], params.groups[1]);
    if (groups > 0 && (params.width[0] > 0 || params.width[1] > 0)) {
        for (int64_t offset = 0; offset < params.batch; offset += kRowsPerLaunch) {
            const auto count = std::min<int64_t>(kRowsPerLaunch, params.batch - offset);
            params.offset    = offset;
            for (int64_t row = 0; row < count; ++row) {
                for (int table = 0; table < 2; ++table) {
                    const auto& snapshot                = (*snapshots[table])[offset + row];
                    params.rows.rows[row].source[table] = snapshot.defined() ? snapshot.data_ptr<int32_t>() : nullptr;
                    params.rows.rows[row].width[table]  = snapshot.defined() ? snapshot.size(2) : 0;
                    params.rows.rows[row].stride[table] = snapshot.defined() ? snapshot.stride(0) : 0;
                }
            }
            mtpGatherPageSnapshotsKernel<<<dim3(groups, count, 2), kPrepareBlockSize, 0, stream>>>(params);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        for (const auto& host : hosts) {
            if (host.numel()) {
                at::cuda::CachingHostAllocator_recordEvent(
                    host.data_ptr(), host.storage().data_ptr().get_context(), at::cuda::getCurrentCUDAStream());
            }
        }
    }
    physical_output = std::move(outputs[0]);
    kernel_output   = std::move(outputs[1]);
    return true;
}

void invokeMtpDSparkRoundHeadPrepare(const std::vector<MtpRoundHeadRow>& rows,
                                     torch::Tensor&                      anchors,
                                     torch::Tensor&                      committed_ends,
                                     torch::Tensor&                      combo_tokens,
                                     int32_t                             tokens_per_batch,
                                     int32_t                             mask_token,
                                     cudaStream_t                        stream) {
    const int64_t batch_size = static_cast<int64_t>(rows.size());
    RTP_LLM_CHECK_WITH_INFO(tokens_per_batch > 0, "tokens_per_batch must be positive");
    RTP_LLM_CHECK_WITH_INFO(batch_size <= std::numeric_limits<int64_t>::max() / tokens_per_batch,
                            "DSpARK combo size overflows int64");
    checkCudaVector(anchors, "anchors", batch_size, torch::kInt32);
    checkCudaVector(committed_ends, "committed_ends", batch_size, torch::kInt32);
    checkCudaI32Vector(combo_tokens, "combo_tokens", batch_size * tokens_per_batch);
    RTP_LLM_CHECK_WITH_INFO(combo_tokens.numel() == batch_size * tokens_per_batch
                                && (combo_tokens.dim() == 1
                                    || (combo_tokens.dim() == 2 && combo_tokens.size(0) == batch_size
                                        && combo_tokens.size(1) == tokens_per_batch)),
                            "combo_tokens must be [B * W] or [B, W]");
    RTP_LLM_CHECK_WITH_INFO(anchors.device() == committed_ends.device() && anchors.device() == combo_tokens.device(),
                            "DSpARK outputs must be on the same CUDA device");
    for (const auto& row : rows) {
        RTP_LLM_CHECK_WITH_INFO((row.tokens == nullptr) == (row.accept_len == nullptr),
                                "tokens and accept_len must both be present or both absent");
        RTP_LLM_CHECK_WITH_INFO(row.tokens == nullptr || (row.token_stride >= 0 && row.token_count > 0),
                                "device token row requires a nonnegative stride and positive token_count");
    }
    if (batch_size == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(anchors.device());
    for (int64_t offset = 0; offset < batch_size; offset += kRowsPerLaunch) {
        const int32_t count = static_cast<int32_t>(std::min<int64_t>(kRowsPerLaunch, batch_size - offset));
        PrepareRows<MtpRoundHeadRow> params{};
        std::copy_n(rows.data() + offset, count, params.rows);
        mtpDSparkRoundHeadPrepareKernel<<<prepareGridSize(static_cast<int64_t>(count) * tokens_per_batch),
                                          kPrepareBlockSize,
                                          0,
                                          stream>>>(params,
                                                    anchors.data_ptr<int32_t>() + offset,
                                                    committed_ends.data_ptr<int32_t>() + offset,
                                                    combo_tokens.data_ptr<int32_t>() + offset * tokens_per_batch,
                                                    count,
                                                    tokens_per_batch,
                                                    mask_token);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void invokeMtpDispatchStatePrepareRows(const std::vector<MtpSequenceRow>& rows,
                                       const torch::Tensor&               accept_len,
                                       torch::Tensor&                     prev_seq_len,
                                       torch::Tensor&                     next_seq_len,
                                       torch::Tensor&                     hidden_idx,
                                       cudaStream_t                       stream,
                                       const torch::Tensor&               engram_anchor,
                                       const torch::Tensor&               accepted_tokens,
                                       const torch::Tensor&               engram_output) {
    const int64_t batch_size = static_cast<int64_t>(rows.size());
    checkCudaVector(accept_len, "accept_len", batch_size, torch::kInt32);
    checkCudaVector(prev_seq_len, "prev_seq_len", batch_size, torch::kInt32);
    checkCudaVector(next_seq_len, "next_seq_len", batch_size, torch::kInt32);
    checkCudaVector(hidden_idx, "hidden_idx", batch_size, torch::kInt64);
    RTP_LLM_CHECK_WITH_INFO(accept_len.device() == prev_seq_len.device() && accept_len.device() == next_seq_len.device()
                                && accept_len.device() == hidden_idx.device(),
                            "dispatch tensors must be on the same CUDA device");
    if (batch_size == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(accept_len.device());
    EngramUpdate               history;
    if (engram_output.defined()) {
        RTP_LLM_CHECK_WITH_INFO(
            engram_anchor.defined() && accepted_tokens.defined() && engram_anchor.device() == accept_len.device()
                && accepted_tokens.device() == accept_len.device() && engram_output.device() == accept_len.device()
                && engram_anchor.scalar_type() == torch::kInt32 && accepted_tokens.scalar_type() == torch::kInt32
                && engram_output.scalar_type() == torch::kInt32 && engram_anchor.dim() == 2
                && engram_anchor.size(0) == batch_size && engram_anchor.size(1) == 4 && accepted_tokens.dim() == 2
                && accepted_tokens.size(0) == batch_size && engram_output.dim() == 2
                && engram_output.size(0) == batch_size && engram_output.size(1) == 4 && engram_output.is_contiguous(),
            "dispatch Engram tensors must be CUDA int32 [B,4]/[B,W]/[B,4]");
        history = {engram_anchor.data_ptr<int32_t>(),
                   accepted_tokens.data_ptr<int32_t>(),
                   engram_output.data_ptr<int32_t>(),
                   engram_anchor.stride(0),
                   engram_anchor.stride(1),
                   accepted_tokens.stride(0),
                   accepted_tokens.stride(1),
                   accepted_tokens.size(1)};
    }
    for (int64_t offset = 0; offset < batch_size; offset += kRowsPerLaunch) {
        const int32_t count = static_cast<int32_t>(std::min<int64_t>(kRowsPerLaunch, batch_size - offset));
        PrepareRows<MtpSequenceRow> params{};
        std::copy_n(rows.data() + offset, count, params.rows);
        mtpDispatchStatePrepareRowsKernel<<<1, kRowsPerLaunch, 0, stream>>>(params,
                                                                            accept_len.data_ptr<int32_t>() + offset,
                                                                            prev_seq_len.data_ptr<int32_t>() + offset,
                                                                            next_seq_len.data_ptr<int32_t>() + offset,
                                                                            hidden_idx.data_ptr<int64_t>() + offset,
                                                                            count,
                                                                            history);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (history.output) {
            history.anchor += count * history.anchor_row_stride;
            history.tokens += count * history.token_row_stride;
            history.output += count * 4;
        }
    }
}

void invokeMtpPositionGather(const std::vector<const int32_t*>& rows, torch::Tensor& bases, cudaStream_t stream) {
    const int64_t batch_size = static_cast<int64_t>(rows.size());
    checkCudaI32Vector(bases, "position bases", 0);
    RTP_LLM_CHECK_WITH_INFO(bases.dim() == 2 && bases.size(0) == batch_size && bases.size(1) > 0,
                            "position bases must be [B, F] with F > 0");
    for (const auto* row : rows) {
        RTP_LLM_CHECK_WITH_INFO(row != nullptr, "position source row must be present");
    }
    if (batch_size == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(bases.device());
    const int64_t              factor = bases.size(1);
    for (int64_t offset = 0; offset < batch_size; offset += kRowsPerLaunch) {
        const int32_t count = static_cast<int32_t>(std::min<int64_t>(kRowsPerLaunch, batch_size - offset));
        PrepareRows<const int32_t*> params{};
        std::copy_n(rows.data() + offset, count, params.rows);
        mtpPositionGatherKernel<<<prepareGridSize(count * factor), kPrepareBlockSize, 0, stream>>>(
            params, bases.data_ptr<int32_t>() + offset * factor, count, factor);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void invokeMtpPositionExpand(const torch::Tensor& bases, torch::Tensor& output, int64_t width, cudaStream_t stream) {
    RTP_LLM_CHECK_WITH_INFO(bases.defined() && bases.is_cuda() && bases.scalar_type() == torch::kInt32,
                            "position bases must be CUDA int32");
    RTP_LLM_CHECK_WITH_INFO(bases.dim() == 2 && bases.size(1) > 0 && bases.stride(1) == 1 && bases.stride(0) >= 0,
                            "position bases must be [B, F] with contiguous factors");
    RTP_LLM_CHECK_WITH_INFO(width > 0 && width <= std::numeric_limits<int32_t>::max(),
                            "position width must be positive and fit int32");
    RTP_LLM_CHECK_WITH_INFO(bases.numel() <= std::numeric_limits<int64_t>::max() / width,
                            "expanded position size overflows int64");
    checkCudaVector(output, "expanded positions", bases.numel() * width, torch::kInt32);
    RTP_LLM_CHECK_WITH_INFO(output.device() == bases.device(), "position tensors must be on the same CUDA device");
    if (output.numel() == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(bases.device());
    mtpPositionExpandKernel<<<prepareGridSize(output.numel()), kPrepareBlockSize, 0, stream>>>(
        bases.data_ptr<int32_t>(), output.data_ptr<int32_t>(), output.numel(), bases.size(1), width, bases.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void mtpSpecSamplerTokenMatrixKernel(const int32_t* __restrict__ history,
                                                const int32_t* __restrict__ draft,
                                                const int64_t* __restrict__ base_lengths,
                                                int32_t* __restrict__ output,
                                                int64_t work_items,
                                                int64_t width,
                                                int64_t rows,
                                                int64_t gamma) {
    const int64_t row_stride = width * rows;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < work_items;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t column = i % width;
        const int64_t batch  = i / row_stride;
        const int64_t base   = base_lengths[batch];
        int32_t       value  = 0;
        if (column < base) {
            value = history[batch * width + column];
        } else if (column < base + gamma) {
            value = draft[batch * gamma + (column - base)];
        }
        output[i] = value;
    }
}

void invokeMtpSpecSamplerTokenMatrix(const torch::Tensor& history,
                                     const torch::Tensor& draft,
                                     const torch::Tensor& base_lengths,
                                     torch::Tensor&       output,
                                     int64_t              gamma) {
    RTP_LLM_CHECK_WITH_INFO(history.defined() && history.is_cuda() && history.scalar_type() == torch::kInt32
                                && history.dim() == 2 && history.is_contiguous(),
                            "sampler history must be contiguous CUDA int32 [B, width]");
    RTP_LLM_CHECK_WITH_INFO(draft.defined() && draft.is_cuda() && draft.scalar_type() == torch::kInt32
                                && draft.dim() == 2 && draft.is_contiguous() && draft.size(1) == gamma,
                            "sampler draft tokens must be contiguous CUDA int32 [B, gamma]");
    RTP_LLM_CHECK_WITH_INFO(base_lengths.defined() && base_lengths.is_cuda()
                                && base_lengths.scalar_type() == torch::kInt64 && base_lengths.dim() == 1
                                && base_lengths.is_contiguous() && base_lengths.numel() == history.size(0),
                            "sampler base lengths must be contiguous CUDA int64 [B]");
    RTP_LLM_CHECK_WITH_INFO(output.defined() && output.is_cuda() && output.scalar_type() == torch::kInt32
                                && output.dim() == 3 && output.is_contiguous() && output.size(0) == history.size(0)
                                && output.size(2) == history.size(1) && output.size(1) > 0,
                            "sampler token matrix must be contiguous CUDA int32 [B, rows, width]");
    RTP_LLM_CHECK_WITH_INFO(history.device() == output.device() && draft.device() == output.device()
                                && base_lengths.device() == output.device(),
                            "sampler token matrix tensors must share one CUDA device");
    if (output.numel() == 0) {
        return;
    }
    const auto                 stream = c10::cuda::getCurrentCUDAStream().stream();
    const c10::cuda::CUDAGuard guard(output.device());
    mtpSpecSamplerTokenMatrixKernel<<<prepareGridSize(output.numel()), kPrepareBlockSize, 0, stream>>>(
        history.data_ptr<int32_t>(),
        draft.data_ptr<int32_t>(),
        base_lengths.data_ptr<int64_t>(),
        output.data_ptr<int32_t>(),
        output.numel(),
        history.size(1),
        output.size(1),
        gamma);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void invokeMtpTargetVerifyPrepare(const torch::Tensor& sequence_lengths,
                                  torch::Tensor&       input_lengths,
                                  torch::Tensor&       prefix_lengths,
                                  torch::Tensor&       sequence_lengths_plus_1,
                                  torch::Tensor&       lm_output_indexes,
                                  int32_t              tokens_per_batch,
                                  cudaStream_t         stream) {
    const int64_t batch_size = input_lengths.numel();
    if (batch_size <= 0) {
        return;
    }
    checkCudaI32Vector(sequence_lengths, "sequence_lengths", batch_size);
    checkCudaI32Vector(input_lengths, "input_lengths", batch_size);
    checkCudaI32Vector(prefix_lengths, "prefix_lengths", batch_size);
    checkCudaI32Vector(sequence_lengths_plus_1, "sequence_lengths_plus_1", batch_size);
    checkCudaI32Vector(lm_output_indexes, "lm_output_indexes", batch_size);

    constexpr int block_size = 256;
    const int     grid_size  = static_cast<int>((batch_size + block_size - 1) / block_size);
    mtpTargetVerifyPrepareKernel<<<grid_size, block_size, 0, stream>>>(sequence_lengths.data_ptr<int32_t>(),
                                                                       input_lengths.data_ptr<int32_t>(),
                                                                       prefix_lengths.data_ptr<int32_t>(),
                                                                       sequence_lengths_plus_1.data_ptr<int32_t>(),
                                                                       lm_output_indexes.data_ptr<int32_t>(),
                                                                       tokens_per_batch,
                                                                       static_cast<int32_t>(batch_size));
}

void invokeMtpSpecDecodeMetadataPrepare(torch::Tensor& input_lengths,
                                        torch::Tensor& lm_output_indexes,
                                        int32_t        tokens_per_batch,
                                        cudaStream_t   stream) {
    const int64_t batch_size = input_lengths.numel();
    if (batch_size <= 0) {
        return;
    }
    checkCudaI32Vector(input_lengths, "input_lengths", batch_size);
    const int64_t total_tokens = batch_size * tokens_per_batch;
    checkCudaI32Vector(lm_output_indexes, "lm_output_indexes", total_tokens);

    constexpr int block_size = 256;
    const int64_t work_items = std::max<int64_t>(batch_size, total_tokens);
    const int     grid_size  = static_cast<int>((work_items + block_size - 1) / block_size);
    mtpSpecDecodeMetadataPrepareKernel<<<grid_size, block_size, 0, stream>>>(input_lengths.data_ptr<int32_t>(),
                                                                             lm_output_indexes.data_ptr<int32_t>(),
                                                                             tokens_per_batch,
                                                                             static_cast<int32_t>(batch_size));
}

void invokeMtpSpecDecodeTokensMetadataPrepare(const std::vector<torch::Tensor>& token_columns,
                                              torch::Tensor&                    spec_tokens,
                                              torch::Tensor&                    input_lengths,
                                              torch::Tensor&                    lm_output_indexes,
                                              int32_t                           tokens_per_batch,
                                              cudaStream_t                      stream) {
    RTP_LLM_CHECK_WITH_INFO(tokens_per_batch > 0, "tokens_per_batch must be positive");
    RTP_LLM_CHECK_WITH_INFO(tokens_per_batch <= kMaxSpecDecodeTokenColumns,
                            "tokens_per_batch %d exceeds fused kernel max %d",
                            tokens_per_batch,
                            kMaxSpecDecodeTokenColumns);
    RTP_LLM_CHECK_WITH_INFO(static_cast<int32_t>(token_columns.size()) == tokens_per_batch,
                            "token_columns size %ld must equal tokens_per_batch %d",
                            token_columns.size(),
                            tokens_per_batch);

    const int64_t batch_size = input_lengths.numel();
    if (batch_size <= 0) {
        return;
    }
    const int64_t total_tokens = batch_size * tokens_per_batch;
    RTP_LLM_CHECK_WITH_INFO(total_tokens <= INT32_MAX, "total_tokens %ld exceeds int32 range", total_tokens);
    checkCudaI32Vector(spec_tokens, "spec_tokens", total_tokens);
    checkCudaI32Vector(input_lengths, "input_lengths", batch_size);
    checkCudaI32Vector(lm_output_indexes, "lm_output_indexes", total_tokens);
    for (size_t i = 0; i < token_columns.size(); ++i) {
        checkCudaI32Vector(token_columns[i], "token_columns", batch_size);
    }

    SpecDecodeTokenColumns columns{};
    for (size_t i = 0; i < token_columns.size(); ++i) {
        columns.ptr[i] = token_columns[i].data_ptr<int32_t>();
    }

    constexpr int block_size = 256;
    const int     grid_size  = static_cast<int>((total_tokens + block_size - 1) / block_size);
    mtpSpecDecodeTokensMetadataPrepareKernel<<<grid_size, block_size, 0, stream>>>(
        columns,
        spec_tokens.data_ptr<int32_t>(),
        input_lengths.data_ptr<int32_t>(),
        lm_output_indexes.data_ptr<int32_t>(),
        tokens_per_batch,
        static_cast<int32_t>(batch_size));
}

// Fused kernel: next_seq_len[i] = prev_seq_len[i] + accept_len[i]
//               hidden_idx[i]  = (int64_t)(accept_len[i] - 1)
__global__ void mtpDispatchStatePrepareKernel(const int32_t* __restrict__ accept_len,
                                              const int32_t* __restrict__ prev_seq_len,
                                              int32_t* __restrict__ next_seq_len,
                                              int64_t* __restrict__ hidden_idx,
                                              int32_t batch_size) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= batch_size) {
        return;
    }
    const int32_t al  = accept_len[idx];
    next_seq_len[idx] = prev_seq_len[idx] + al;
    hidden_idx[idx]   = static_cast<int64_t>(al - 1);
}

torch::Tensor tryMtpAdvanceEngramTokenWindows(const torch::Tensor& anchor,
                                              const torch::Tensor& tokens,
                                              const torch::Tensor& lengths) {
    if (!anchor.is_cuda() || tokens.device() != anchor.device() || lengths.device() != anchor.device()
        || anchor.dim() != 2 || anchor.size(1) != 4 || tokens.dim() != 2 || tokens.size(0) != anchor.size(0)
        || lengths.dim() != 1 || lengths.numel() != anchor.size(0) || tokens.scalar_type() != anchor.scalar_type()
        || (anchor.scalar_type() != torch::kInt32 && anchor.scalar_type() != torch::kInt64)
        || (lengths.scalar_type() != torch::kInt32 && lengths.scalar_type() != torch::kInt64)) {
        return {};
    }
    const c10::cuda::CUDAGuard device_guard(anchor.device());
    auto                       output = torch::empty({anchor.size(0), 4}, anchor.options());
    if (output.numel() == 0) {
        return output;
    }
    AT_DISPATCH_INDEX_TYPES(anchor.scalar_type(), "mtp_advance_engram", [&] {
        using Token = index_t;
        AT_DISPATCH_INDEX_TYPES(lengths.scalar_type(), "mtp_advance_engram_lengths", [&] {
            mtpAdvanceEngramTokenWindowsKernel<Token, index_t>
                <<<prepareGridSize(output.numel()), kPrepareBlockSize, 0, c10::cuda::getCurrentCUDAStream()>>>(
                    anchor.data_ptr<Token>(),
                    tokens.data_ptr<Token>(),
                    lengths.data_ptr<index_t>(),
                    output.data_ptr<Token>(),
                    output.numel(),
                    tokens.size(1),
                    anchor.stride(0),
                    anchor.stride(1),
                    tokens.stride(0),
                    tokens.stride(1),
                    lengths.stride(0));
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

void invokeMtpDispatchStatePrepare(const torch::Tensor& accept_len,
                                   const torch::Tensor& prev_seq_len,
                                   torch::Tensor&       next_seq_len,
                                   torch::Tensor&       hidden_idx,
                                   int64_t              batch_size,
                                   cudaStream_t         stream) {
    if (batch_size <= 0) {
        return;
    }
    checkCudaI32Vector(accept_len, "accept_len", batch_size);
    checkCudaI32Vector(prev_seq_len, "prev_seq_len", batch_size);
    checkCudaI32Vector(next_seq_len, "next_seq_len", batch_size);
    RTP_LLM_CHECK_WITH_INFO(hidden_idx.defined() && hidden_idx.is_cuda(), "hidden_idx must be CUDA");
    RTP_LLM_CHECK_WITH_INFO(hidden_idx.scalar_type() == torch::kInt64, "hidden_idx must be int64");
    RTP_LLM_CHECK_WITH_INFO(hidden_idx.is_contiguous(), "hidden_idx must be contiguous");
    RTP_LLM_CHECK_WITH_INFO(
        hidden_idx.numel() >= batch_size, "hidden_idx numel %ld < batch_size %ld", hidden_idx.numel(), batch_size);

    constexpr int block_size = 256;
    const int     grid_size  = static_cast<int>((batch_size + block_size - 1) / block_size);
    mtpDispatchStatePrepareKernel<<<grid_size, block_size, 0, stream>>>(accept_len.data_ptr<int32_t>(),
                                                                        prev_seq_len.data_ptr<int32_t>(),
                                                                        next_seq_len.data_ptr<int32_t>(),
                                                                        hidden_idx.data_ptr<int64_t>(),
                                                                        static_cast<int32_t>(batch_size));
}

template<typename scalar_t>
__global__ void mtpRowLogSoftmaxStatsKernel(const scalar_t* __restrict__ logits,
                                            float* __restrict__ row_max_output,
                                            float* __restrict__ row_shifted_logsumexp,
                                            int64_t row_stride,
                                            int64_t real_vocab_size) {
    const int64_t row        = static_cast<int64_t>(blockIdx.x);
    const auto*   row_logits = logits + row * row_stride;

    float thread_max = -CUDART_INF_F;
    for (int64_t col = threadIdx.x; col < real_vocab_size; col += blockDim.x) {
        thread_max = fmaxf(thread_max, static_cast<float>(row_logits[col]));
    }

    __shared__ float reduction[256];
    reduction[threadIdx.x] = thread_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    const float row_max = reduction[0];
    // All warps must consume the maximum before the sum reuses this storage.
    __syncthreads();
    if (row_max == CUDART_INF_F || row_max == -CUDART_INF_F) {
        if (threadIdx.x == 0) {
            row_max_output[row]        = row_max;
            row_shifted_logsumexp[row] = 0.0f;
        }
        return;
    }

    float thread_sum = 0.0f;
    for (int64_t col = threadIdx.x; col < real_vocab_size; col += blockDim.x) {
        thread_sum += expf(static_cast<float>(row_logits[col]) - row_max);
    }
    reduction[threadIdx.x] = thread_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        row_max_output[row]        = row_max;
        row_shifted_logsumexp[row] = logf(reduction[0]);
    }
}

template<typename scalar_t>
void launchMtpRowLogSoftmaxStats(const torch::Tensor& logits,
                                 torch::Tensor&       row_max,
                                 torch::Tensor&       row_shifted_logsumexp,
                                 int64_t              real_vocab_size,
                                 cudaStream_t         stream) {
    constexpr int block_size = 256;
    mtpRowLogSoftmaxStatsKernel<scalar_t>
        <<<static_cast<unsigned int>(logits.size(0)), block_size, 0, stream>>>(logits.data_ptr<scalar_t>(),
                                                                               row_max.data_ptr<float>(),
                                                                               row_shifted_logsumexp.data_ptr<float>(),
                                                                               logits.stride(0),
                                                                               real_vocab_size);
}

void invokeMtpRowLogSoftmaxStats(const torch::Tensor& logits,
                                 torch::Tensor&       row_max,
                                 torch::Tensor&       row_shifted_logsumexp,
                                 int64_t              real_vocab_size,
                                 cudaStream_t         stream) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda(), "MTP logits must be a CUDA tensor");
    RTP_LLM_CHECK_WITH_INFO(logits.dim() == 2, "MTP logits must be 2-D, got dim=%ld", logits.dim());
    RTP_LLM_CHECK_WITH_INFO(logits.stride(1) == 1, "MTP logits innermost stride must be 1, got %ld", logits.stride(1));
    RTP_LLM_CHECK_WITH_INFO(real_vocab_size > 0 && real_vocab_size <= logits.size(1),
                            "real_vocab_size %ld must be in [1, logits width %ld]",
                            real_vocab_size,
                            logits.size(1));
    auto check_output = [&logits](const torch::Tensor& output, const char* name) {
        RTP_LLM_CHECK_WITH_INFO(output.defined() && output.is_cuda(), "MTP %s must be a CUDA tensor", name);
        RTP_LLM_CHECK_WITH_INFO(output.scalar_type() == torch::kFloat32, "MTP %s must be float32", name);
        RTP_LLM_CHECK_WITH_INFO(output.is_contiguous() && output.numel() == logits.size(0),
                                "MTP %s must be contiguous with one value per logits row",
                                name);
    };
    check_output(row_max, "row_max");
    check_output(row_shifted_logsumexp, "row_shifted_logsumexp");
    if (logits.size(0) == 0) {
        return;
    }

    switch (logits.scalar_type()) {
        case torch::kFloat32:
            launchMtpRowLogSoftmaxStats<float>(logits, row_max, row_shifted_logsumexp, real_vocab_size, stream);
            break;
        case torch::kFloat16:
            launchMtpRowLogSoftmaxStats<at::Half>(logits, row_max, row_shifted_logsumexp, real_vocab_size, stream);
            break;
        case torch::kBFloat16:
            launchMtpRowLogSoftmaxStats<at::BFloat16>(logits, row_max, row_shifted_logsumexp, real_vocab_size, stream);
            break;
        default:
            RTP_LLM_CHECK_WITH_INFO(false, "unsupported MTP logits dtype %s", c10::toString(logits.scalar_type()));
    }
}

namespace {

constexpr int kMtpSelectedLogprobsBlockSize = 256;
constexpr int kMtpSelectedLogprobsMaxTopK   = 20;

struct MtpTopCandidate {
    float   value;
    int32_t token_id;
};

__device__ __forceinline__ bool mtpTopCandidateBetter(const MtpTopCandidate& lhs, const MtpTopCandidate& rhs) {
    const bool lhs_nan = isnan(lhs.value);
    const bool rhs_nan = isnan(rhs.value);
    if (lhs_nan != rhs_nan) {
        // Keep NaNs visible and deterministic instead of silently dropping
        // them from Top-K. The row normalizer is also NaN in this case.
        return lhs_nan;
    }
    if (lhs.value > rhs.value) {
        return true;
    }
    if (lhs.value < rhs.value) {
        return false;
    }
    if (lhs.token_id >= 0 && rhs.token_id < 0) {
        return true;
    }
    if (lhs.token_id < 0 && rhs.token_id >= 0) {
        return false;
    }
    return lhs.token_id < rhs.token_id;
}

template<int LOCAL_TOP_K>
__device__ __forceinline__ void
insertMtpLocalTopK(float value, int32_t token_id, float (&values)[LOCAL_TOP_K], int32_t (&token_ids)[LOCAL_TOP_K]) {
    const MtpTopCandidate candidate{value, token_id};
    const MtpTopCandidate tail{values[LOCAL_TOP_K - 1], token_ids[LOCAL_TOP_K - 1]};
    if (!mtpTopCandidateBetter(candidate, tail)) {
        return;
    }

    int  insertion_pos = LOCAL_TOP_K - 1;
    bool keep_moving   = true;
#pragma unroll
    for (int pos = LOCAL_TOP_K - 1; pos > 0; --pos) {
        const MtpTopCandidate previous{values[pos - 1], token_ids[pos - 1]};
        const bool            move_previous = keep_moving && mtpTopCandidateBetter(candidate, previous);
        if (move_previous) {
            values[pos]    = previous.value;
            token_ids[pos] = previous.token_id;
            insertion_pos  = pos - 1;
        } else {
            keep_moving = false;
        }
    }
    values[insertion_pos]    = value;
    token_ids[insertion_pos] = token_id;
}

template<typename scalar_t, int LOCAL_TOP_K>
__global__ void mtpSelectedRowLogProbsKernel(const scalar_t* __restrict__ logits,
                                             const int64_t* __restrict__ source_row_indices,
                                             const int32_t* __restrict__ emitted_token_ids_i32,
                                             const int64_t* __restrict__ emitted_token_ids_i64,
                                             float* __restrict__ token_logprobs,
                                             int32_t* __restrict__ top_logprob_token_ids,
                                             float* __restrict__ top_logprobs,
                                             int64_t logits_rows,
                                             int64_t row_stride,
                                             int64_t vocab_size,
                                             int32_t top_k) {
    const int64_t selected_row = static_cast<int64_t>(blockIdx.x);
    const int64_t source_row   = source_row_indices[selected_row];
    const int     tid          = static_cast<int>(threadIdx.x);

    if (source_row < 0 || source_row >= logits_rows) {
        if (tid == 0) {
            token_logprobs[selected_row] = -CUDART_INF_F;
        }
        for (int rank = tid; rank < top_k; rank += blockDim.x) {
            const int64_t output_offset          = selected_row * top_k + rank;
            top_logprob_token_ids[output_offset] = -1;
            top_logprobs[output_offset]          = -CUDART_INF_F;
        }
        return;
    }

    const scalar_t* row_logits = logits + source_row * row_stride;

    float   thread_max = -CUDART_INF_F;
    int     has_nan    = 0;
    float   local_top_values[LOCAL_TOP_K > 0 ? LOCAL_TOP_K : 1];
    int32_t local_top_token_ids[LOCAL_TOP_K > 0 ? LOCAL_TOP_K : 1];
    if constexpr (LOCAL_TOP_K > 0) {
#pragma unroll
        for (int rank = 0; rank < LOCAL_TOP_K; ++rank) {
            local_top_values[rank]    = -CUDART_INF_F;
            local_top_token_ids[rank] = -1;
        }
    }

    for (int64_t token_id = tid; token_id < vocab_size; token_id += blockDim.x) {
        const float value = static_cast<float>(row_logits[token_id]);
        has_nan |= isnan(value);
        thread_max = fmaxf(thread_max, value);
        if constexpr (LOCAL_TOP_K > 0) {
            insertMtpLocalTopK<LOCAL_TOP_K>(
                value, static_cast<int32_t>(token_id), local_top_values, local_top_token_ids);
        }
    }

    __shared__ float   reduction_values[kMtpSelectedLogprobsBlockSize];
    __shared__ int32_t reduction_token_ids[kMtpSelectedLogprobsBlockSize];
    __shared__ int32_t reduction_owners[kMtpSelectedLogprobsBlockSize];
    __shared__ int32_t nan_flags[kMtpSelectedLogprobsBlockSize];
    __shared__ int32_t winning_owner;

    reduction_values[tid] = thread_max;
    nan_flags[tid]        = has_nan;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduction_values[tid] = fmaxf(reduction_values[tid], reduction_values[tid + stride]);
            nan_flags[tid] |= nan_flags[tid + stride];
        }
        __syncthreads();
    }

    const float row_max     = reduction_values[0];
    const bool  row_has_nan = nan_flags[0] != 0;
    // The next reduction overwrites the maximum read by every warp.
    __syncthreads();
    float row_shifted_logsumexp;
    if (row_has_nan) {
        row_shifted_logsumexp = CUDART_NAN_F;
    } else if (row_max == CUDART_INF_F || row_max == -CUDART_INF_F) {
        row_shifted_logsumexp = 0.0f;
    } else {
        float thread_sum = 0.0f;
        for (int64_t token_id = tid; token_id < vocab_size; token_id += blockDim.x) {
            thread_sum += expf(static_cast<float>(row_logits[token_id]) - row_max);
        }
        reduction_values[tid] = thread_sum;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                reduction_values[tid] += reduction_values[tid + stride];
            }
            __syncthreads();
        }
        row_shifted_logsumexp = logf(reduction_values[0]);
    }

    if (tid == 0) {
        int64_t emitted_token_id =
            emitted_token_ids_i64 != nullptr ? emitted_token_ids_i64[source_row] : emitted_token_ids_i32[source_row];
        emitted_token_id = emitted_token_id < 0 ? 0 : emitted_token_id;
        emitted_token_id = emitted_token_id >= vocab_size ? vocab_size - 1 : emitted_token_id;
        token_logprobs[selected_row] =
            (static_cast<float>(row_logits[emitted_token_id]) - row_max) - row_shifted_logsumexp;
    }

    // Top-k reuses reduction_values after all warps consume the normalizer.
    __syncthreads();
    if constexpr (LOCAL_TOP_K > 0) {
        int local_cursor = 0;
        for (int rank = 0; rank < top_k; ++rank) {
            reduction_values[tid]    = local_top_values[local_cursor];
            reduction_token_ids[tid] = local_top_token_ids[local_cursor];
            reduction_owners[tid]    = tid;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const MtpTopCandidate current{reduction_values[tid], reduction_token_ids[tid]};
                    const MtpTopCandidate other{reduction_values[tid + stride], reduction_token_ids[tid + stride]};
                    if (mtpTopCandidateBetter(other, current)) {
                        reduction_values[tid]    = other.value;
                        reduction_token_ids[tid] = other.token_id;
                        reduction_owners[tid]    = reduction_owners[tid + stride];
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                const int64_t output_offset          = selected_row * top_k + rank;
                top_logprob_token_ids[output_offset] = reduction_token_ids[0];
                top_logprobs[output_offset]          = (reduction_values[0] - row_max) - row_shifted_logsumexp;
                winning_owner                        = reduction_owners[0];
            }
            __syncthreads();
            if (tid == winning_owner) {
                ++local_cursor;
            }
            __syncthreads();
        }
    }
}

template<typename scalar_t, int LOCAL_TOP_K>
void launchMtpSelectedRowLogProbs(const torch::Tensor& logits,
                                  const torch::Tensor& source_row_indices,
                                  const torch::Tensor& emitted_token_ids,
                                  torch::Tensor&       token_logprobs,
                                  torch::Tensor&       top_logprob_token_ids,
                                  torch::Tensor&       top_logprobs,
                                  int32_t              top_k,
                                  cudaStream_t         stream) {
    const int32_t* emitted_token_ids_i32 =
        emitted_token_ids.scalar_type() == torch::kInt32 ? emitted_token_ids.data_ptr<int32_t>() : nullptr;
    const int64_t* emitted_token_ids_i64 =
        emitted_token_ids.scalar_type() == torch::kInt64 ? emitted_token_ids.data_ptr<int64_t>() : nullptr;
    int32_t* top_ids_ptr   = top_k > 0 ? top_logprob_token_ids.data_ptr<int32_t>() : nullptr;
    float*   top_probs_ptr = top_k > 0 ? top_logprobs.data_ptr<float>() : nullptr;
    mtpSelectedRowLogProbsKernel<scalar_t, LOCAL_TOP_K>
        <<<static_cast<unsigned int>(source_row_indices.numel()), kMtpSelectedLogprobsBlockSize, 0, stream>>>(
            logits.data_ptr<scalar_t>(),
            source_row_indices.data_ptr<int64_t>(),
            emitted_token_ids_i32,
            emitted_token_ids_i64,
            token_logprobs.data_ptr<float>(),
            top_ids_ptr,
            top_probs_ptr,
            logits.size(0),
            logits.stride(0),
            logits.size(1),
            top_k);
}

template<typename scalar_t>
void dispatchMtpSelectedRowLogProbsTopK(const torch::Tensor& logits,
                                        const torch::Tensor& source_row_indices,
                                        const torch::Tensor& emitted_token_ids,
                                        torch::Tensor&       token_logprobs,
                                        torch::Tensor&       top_logprob_token_ids,
                                        torch::Tensor&       top_logprobs,
                                        int32_t              top_k,
                                        cudaStream_t         stream) {
#define LAUNCH_MTP_SELECTED_LOGPROBS(LOCAL_TOP_K)                                                                      \
    launchMtpSelectedRowLogProbs<scalar_t, LOCAL_TOP_K>(logits,                                                        \
                                                        source_row_indices,                                            \
                                                        emitted_token_ids,                                             \
                                                        token_logprobs,                                                \
                                                        top_logprob_token_ids,                                         \
                                                        top_logprobs,                                                  \
                                                        top_k,                                                         \
                                                        stream)
    if (top_k == 0) {
        LAUNCH_MTP_SELECTED_LOGPROBS(0);
    } else if (top_k == 1) {
        LAUNCH_MTP_SELECTED_LOGPROBS(1);
    } else if (top_k == 2) {
        LAUNCH_MTP_SELECTED_LOGPROBS(2);
    } else if (top_k <= 4) {
        LAUNCH_MTP_SELECTED_LOGPROBS(4);
    } else if (top_k <= 8) {
        LAUNCH_MTP_SELECTED_LOGPROBS(8);
    } else if (top_k <= 16) {
        LAUNCH_MTP_SELECTED_LOGPROBS(16);
    } else {
        LAUNCH_MTP_SELECTED_LOGPROBS(20);
    }
#undef LAUNCH_MTP_SELECTED_LOGPROBS
}

void checkMtpSelectedLogprobsCudaTensor(const torch::Tensor& tensor, const torch::Device& device, const char* name) {
    RTP_LLM_CHECK_WITH_INFO(tensor.defined(), "%s must be defined", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.is_cuda(), "%s must be CUDA", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.device() == device, "%s must be on the logits device", name);
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "%s must be contiguous", name);
}

}  // namespace

void invokeMtpSelectedRowLogProbs(const torch::Tensor& logits,
                                  const torch::Tensor& source_row_indices,
                                  const torch::Tensor& emitted_token_ids,
                                  torch::Tensor&       token_logprobs,
                                  torch::Tensor&       top_logprob_token_ids,
                                  torch::Tensor&       top_logprobs,
                                  int64_t              top_k,
                                  cudaStream_t         stream) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda(), "MTP logits must be a CUDA tensor");
    RTP_LLM_CHECK_WITH_INFO(logits.dim() == 2, "MTP logits must be 2-D, got dim=%ld", logits.dim());
    RTP_LLM_CHECK_WITH_INFO(logits.stride(1) == 1, "MTP logits innermost stride must be 1, got %ld", logits.stride(1));
    RTP_LLM_CHECK_WITH_INFO(logits.stride(0) >= logits.size(1),
                            "MTP logits row stride %ld must cover width %ld",
                            logits.stride(0),
                            logits.size(1));
    RTP_LLM_CHECK_WITH_INFO(logits.size(1) > 0, "MTP logits vocabulary must be non-empty");
    RTP_LLM_CHECK_WITH_INFO(logits.size(1) <= std::numeric_limits<int32_t>::max(),
                            "MTP logits vocabulary %ld exceeds int32 token IDs",
                            logits.size(1));
    RTP_LLM_CHECK_WITH_INFO(logits.scalar_type() == torch::kFloat32 || logits.scalar_type() == torch::kFloat16
                                || logits.scalar_type() == torch::kBFloat16,
                            "unsupported MTP logits dtype %s",
                            c10::toString(logits.scalar_type()));
    RTP_LLM_CHECK_WITH_INFO(top_k >= 0 && top_k <= kMtpSelectedLogprobsMaxTopK,
                            "MTP selected-row top_k %ld must be in [0, %d]",
                            top_k,
                            kMtpSelectedLogprobsMaxTopK);
    RTP_LLM_CHECK_WITH_INFO(
        top_k <= logits.size(1), "MTP selected-row top_k %ld exceeds vocabulary %ld", top_k, logits.size(1));

    const auto device = logits.device();
    checkMtpSelectedLogprobsCudaTensor(source_row_indices, device, "source_row_indices");
    RTP_LLM_CHECK_WITH_INFO(source_row_indices.scalar_type() == torch::kInt64, "source_row_indices must be int64");
    RTP_LLM_CHECK_WITH_INFO(
        source_row_indices.dim() == 1, "source_row_indices must be 1-D, got dim=%ld", source_row_indices.dim());
    const int64_t selected_rows = source_row_indices.numel();
    RTP_LLM_CHECK_WITH_INFO(selected_rows <= std::numeric_limits<unsigned int>::max(),
                            "selected MTP rows %ld exceed CUDA grid capacity",
                            selected_rows);

    checkMtpSelectedLogprobsCudaTensor(emitted_token_ids, device, "emitted_token_ids");
    RTP_LLM_CHECK_WITH_INFO(emitted_token_ids.scalar_type() == torch::kInt32
                                || emitted_token_ids.scalar_type() == torch::kInt64,
                            "emitted_token_ids must be int32 or int64");
    RTP_LLM_CHECK_WITH_INFO(emitted_token_ids.numel() >= logits.size(0),
                            "emitted_token_ids numel %ld must cover all %ld dense logits rows",
                            emitted_token_ids.numel(),
                            logits.size(0));

    checkMtpSelectedLogprobsCudaTensor(token_logprobs, device, "token_logprobs");
    RTP_LLM_CHECK_WITH_INFO(token_logprobs.scalar_type() == torch::kFloat32, "token_logprobs must be float32");
    RTP_LLM_CHECK_WITH_INFO(token_logprobs.dim() == 1 && token_logprobs.size(0) == selected_rows,
                            "token_logprobs must have shape [%ld]",
                            selected_rows);

    checkMtpSelectedLogprobsCudaTensor(top_logprob_token_ids, device, "top_logprob_token_ids");
    RTP_LLM_CHECK_WITH_INFO(top_logprob_token_ids.scalar_type() == torch::kInt32,
                            "top_logprob_token_ids must be int32");
    RTP_LLM_CHECK_WITH_INFO(top_logprob_token_ids.dim() == 2 && top_logprob_token_ids.size(0) == selected_rows
                                && top_logprob_token_ids.size(1) == top_k,
                            "top_logprob_token_ids must have shape [%ld, %ld]",
                            selected_rows,
                            top_k);

    checkMtpSelectedLogprobsCudaTensor(top_logprobs, device, "top_logprobs");
    RTP_LLM_CHECK_WITH_INFO(top_logprobs.scalar_type() == torch::kFloat32, "top_logprobs must be float32");
    RTP_LLM_CHECK_WITH_INFO(top_logprobs.dim() == 2 && top_logprobs.size(0) == selected_rows
                                && top_logprobs.size(1) == top_k,
                            "top_logprobs must have shape [%ld, %ld]",
                            selected_rows,
                            top_k);

    if (selected_rows == 0) {
        return;
    }

    switch (logits.scalar_type()) {
        case torch::kFloat32:
            dispatchMtpSelectedRowLogProbsTopK<float>(logits,
                                                      source_row_indices,
                                                      emitted_token_ids,
                                                      token_logprobs,
                                                      top_logprob_token_ids,
                                                      top_logprobs,
                                                      static_cast<int32_t>(top_k),
                                                      stream);
            break;
        case torch::kFloat16:
            dispatchMtpSelectedRowLogProbsTopK<at::Half>(logits,
                                                         source_row_indices,
                                                         emitted_token_ids,
                                                         token_logprobs,
                                                         top_logprob_token_ids,
                                                         top_logprobs,
                                                         static_cast<int32_t>(top_k),
                                                         stream);
            break;
        case torch::kBFloat16:
            dispatchMtpSelectedRowLogProbsTopK<at::BFloat16>(logits,
                                                             source_row_indices,
                                                             emitted_token_ids,
                                                             token_logprobs,
                                                             top_logprob_token_ids,
                                                             top_logprobs,
                                                             static_cast<int32_t>(top_k),
                                                             stream);
            break;
        default:
            RTP_LLM_CHECK_WITH_INFO(false, "unsupported MTP logits dtype %s", c10::toString(logits.scalar_type()));
    }
}

__global__ void advanceLinearCacheBlockTableKernel(int32_t* __restrict__ next_table,
                                                   const int32_t* __restrict__ previous_seq_lengths,
                                                   const int32_t* __restrict__ accept_lengths,
                                                   uint64_t linear_group_mask,
                                                   int64_t  group_count,
                                                   int64_t  batch_size,
                                                   int64_t  block_count,
                                                   int64_t  seq_size_per_block) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= group_count * batch_size) {
        return;
    }
    const int64_t group_id  = idx / batch_size;
    const int64_t batch_idx = idx - group_id * batch_size;
    if (((linear_group_mask >> group_id) & 1ULL) == 0ULL) {
        return;
    }
    const int32_t accept   = accept_lengths[batch_idx];
    const int32_t prev_seq = previous_seq_lengths[batch_idx];
    if (accept <= 1 || prev_seq < 1) {
        return;
    }
    const int64_t cur = static_cast<int64_t>(prev_seq) - 1;
    const int64_t nxt = cur + accept;
    int32_t*      row = next_table + idx * block_count;
    if (((cur + 1) % seq_size_per_block) > ((nxt + seq_size_per_block - 1) % seq_size_per_block)) {
        const int64_t s = (cur / seq_size_per_block) + (seq_size_per_block - (cur % seq_size_per_block) - 1);
        const int64_t d = (nxt / seq_size_per_block) - 1;
        if (s >= 0 && s < block_count && d >= 0 && d < block_count) {
            const int32_t t = row[s];
            row[s]          = row[d];
            row[d]          = t;
        }
    }
    const int64_t s = (cur / seq_size_per_block) + accept - 1;
    const int64_t d = (nxt - 1) / seq_size_per_block;
    if (s >= 0 && s < block_count && d >= 0 && d < block_count) {
        const int32_t t = row[s];
        row[s]          = row[d];
        row[d]          = t;
    }
}

void invokeAdvanceLinearCacheBlockTable(const torch::Tensor& current_table,
                                        torch::Tensor&       next_table,
                                        const torch::Tensor& previous_seq_lengths,
                                        const torch::Tensor& accept_lengths,
                                        int64_t              seq_size_per_block,
                                        uint64_t             linear_group_mask,
                                        cudaStream_t         stream) {
    RTP_LLM_CHECK_WITH_INFO(current_table.defined() && current_table.is_cuda()
                                && current_table.scalar_type() == torch::kInt32 && current_table.dim() == 3
                                && current_table.is_contiguous() && current_table.size(0) <= 64
                                && seq_size_per_block > 0,
                            "invalid current_table or seq_size_per_block");
    RTP_LLM_CHECK_WITH_INFO(next_table.defined() && next_table.is_cuda()
                                && next_table.scalar_type() == torch::kInt32 && next_table.dim() == 3
                                && next_table.is_contiguous() && next_table.sizes() == current_table.sizes(),
                            "invalid next_table");
    const int64_t group_count = current_table.size(0);
    const int64_t batch_size  = current_table.size(1);
    const int64_t block_count = current_table.size(2);
    if (group_count == 0 || batch_size == 0 || block_count == 0) {
        return;
    }
    c10::cuda::CUDAGuard guard(next_table.device());
    if (current_table.data_ptr() != next_table.data_ptr()) {
        RTP_LLM_CHECK_WITH_INFO(
            cudaMemcpyAsync(next_table.data_ptr(),
                            current_table.data_ptr(),
                            static_cast<size_t>(current_table.numel()) * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice,
                            stream)
                == cudaSuccess,
            "cudaMemcpyAsync failed in invokeAdvanceLinearCacheBlockTable");
    }
    if (linear_group_mask == 0ULL) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.dim() == 1 && previous_seq_lengths.numel() == batch_size
                                && accept_lengths.dim() == 1 && accept_lengths.numel() == batch_size,
                            "length shape mismatch");
    checkCudaI32Vector(previous_seq_lengths, "previous_seq_lengths", batch_size);
    checkCudaI32Vector(accept_lengths, "accept_lengths", batch_size);
    const int64_t work_items = group_count * batch_size;
    constexpr int block_size = 256;
    const int     grid_size  = static_cast<int>((work_items + block_size - 1) / block_size);
    advanceLinearCacheBlockTableKernel<<<grid_size, block_size, 0, stream>>>(
        next_table.data_ptr<int32_t>(),
        previous_seq_lengths.data_ptr<int32_t>(),
        accept_lengths.data_ptr<int32_t>(),
        linear_group_mask,
        group_count,
        batch_size,
        block_count,
        seq_size_per_block);
}

__global__ void expandTargetVerifyPositionIdsKernel(const int32_t* __restrict__ prefix_lengths,
                                                    int32_t* __restrict__ out_position_ids,
                                                    int64_t batch_size,
                                                    int64_t target_width,
                                                    int64_t position_id_len_factor) {
    const int64_t total = batch_size * target_width * position_id_len_factor;
    const int64_t tid   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }
    const int64_t row_idx = tid / position_id_len_factor;
    const int64_t b       = row_idx / target_width;
    const int64_t step    = row_idx - b * target_width;
    out_position_ids[tid] = prefix_lengths[b] + static_cast<int32_t>(step);
}

void invokeExpandTargetVerifyPositionIds(const torch::Tensor& prefix_lengths,
                                         torch::Tensor&       out_position_ids,
                                         int64_t              batch_size,
                                         int64_t              target_width,
                                         int64_t              position_id_len_factor,
                                         cudaStream_t         stream) {
    const int64_t total = batch_size * target_width * position_id_len_factor;
    if (total <= 0) {
        return;
    }
    constexpr int block_size = 256;
    const int     grid_size  = static_cast<int>((total + block_size - 1) / block_size);
    expandTargetVerifyPositionIdsKernel<<<grid_size, block_size, 0, stream>>>(
        prefix_lengths.data_ptr<int32_t>(),
        out_position_ids.data_ptr<int32_t>(),
        batch_size,
        target_width,
        position_id_len_factor);
}

namespace {

template<typename T>
__device__ __forceinline__ float toFloatVal(T val) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(val);
    else if constexpr (std::is_same_v<T, __half>) return __half2float(val);
    else return val;
}

__device__ __forceinline__ bool isBetterArgmaxCandidate(float cv, int32_t ci, float bv, int32_t bi) {
    if (ci == INT32_MAX || bi == INT32_MAX) return ci != INT32_MAX;
    const bool cn = isnan(cv), bn = isnan(bv);
    return (cn != bn) ? cn : (cn ? (ci < bi) : ((cv > bv) || (cv == bv && ci < bi)));
}

template<int BLOCK_THREADS>
__device__ __forceinline__ void blockReduceArgmax(float val, int32_t idx, float& out_val, int32_t& out_idx) {
    constexpr int kWarps = BLOCK_THREADS / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    auto step = [&](int off) {
        const float ov = __shfl_down_sync(0xffffffff, val, off);
        const int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
        if (isBetterArgmaxCandidate(ov, oi, val, idx)) { val = ov; idx = oi; }
    };
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) step(off);
    __shared__ float sv[kWarps]; __shared__ int32_t si[kWarps];
    if (lane == 0) { sv[warp] = val; si[warp] = idx; }
    __syncthreads();
    if (warp == 0) {
        val = (lane < kWarps) ? sv[lane] : 0.0f; idx = (lane < kWarps) ? si[lane] : INT32_MAX;
        for (int off = kWarps >> 1; off > 0; off >>= 1) step(off);
        if (lane == 0) { out_val = val; out_idx = idx; }
    }
}

template<bool WITH_VAL>
__device__ __forceinline__ void writeArgmaxFinal(int32_t row, float val, int32_t idx, int32_t vo,
                                                 int32_t* ov, int32_t* oi, const int64_t* d2t, int32_t d2t_sz) {
    if constexpr (WITH_VAL) { ov[row] = __float_as_int(val); oi[row] = (idx != INT32_MAX) ? (idx + vo) : INT32_MAX; }
    else { if (d2t && idx >= 0 && idx < d2t_sz) idx = static_cast<int32_t>(d2t[idx]); oi[row] = idx; }
}

template<typename T, bool WITH_VAL>
__global__ void fastArgmaxStage1Kernel(const T* __restrict__ logits, int64_t row_stride, int32_t vocab_size, int32_t vo,
                                       int32_t cpr, float* __restrict__ cvals, int32_t* __restrict__ cidxs,
                                       int32_t* __restrict__ ov, int32_t* __restrict__ oi, const int64_t* __restrict__ d2t, int32_t d2t_sz) {
    constexpr int kVec = static_cast<int>(sizeof(uint4) / sizeof(T));
    const int32_t row = blockIdx.y, chunk = blockIdx.x;
    const T* rptr = logits + static_cast<int64_t>(row) * row_stride;
    float bval = 0.0f; int32_t bidx = INT32_MAX;
    auto scan = [&](float v, int32_t i) __attribute__((always_inline)) { if (isBetterArgmaxCandidate(v, i, bval, bidx)) { bval = v; bidx = i; } };
    if ((reinterpret_cast<uintptr_t>(rptr) & 15) == 0) {
        const int32_t vc = vocab_size / kVec, cv = (vc + cpr - 1) / cpr, v0 = chunk * cv, v1 = min(vc, v0 + cv);
        const uint4* vptr = reinterpret_cast<const uint4*>(rptr);
        auto scan_vec = [&](const uint4& raw, int32_t base) __attribute__((always_inline)) {
            const T* e = reinterpret_cast<const T*>(&raw);
#pragma unroll
            for (int j = 0; j < kVec; ++j) scan(toFloatVal<T>(e[j]), base + j);
        };
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            int32_t v = v0 + static_cast<int32_t>(threadIdx.x);
            if (v < v1) { scan_vec(__ldcs(vptr + v), v * kVec); v += static_cast<int32_t>(blockDim.x); }
            if (bidx != INT32_MAX && !isnan(bval)) {
                __nv_bfloat162 b2 = __bfloat162bfloat162(__float2bfloat16_rn(bval));
                auto vm2 = [](const uint4& r) __attribute__((always_inline)) {
                    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&r);
                    return __hmax2_nan(__hmax2_nan(b[0], b[1]), __hmax2_nan(b[2], b[3]));
                };
                for (; v + static_cast<int32_t>(blockDim.x) < v1; v += 2 * static_cast<int32_t>(blockDim.x)) {
                    const uint4 r0 = __ldcs(vptr + v), r1 = __ldcs(vptr + v + static_cast<int32_t>(blockDim.x));
                    if (__builtin_expect(!__hble2(__hmax2_nan(vm2(r0), vm2(r1)), b2), 0)) {
                        scan_vec(r0, v * kVec); if (isnan(bval)) break;
                        scan_vec(r1, (v + static_cast<int32_t>(blockDim.x)) * kVec); if (isnan(bval)) break;
                        b2 = __bfloat162bfloat162(__float2bfloat16_rn(bval));
                    }
                }
                if (!isnan(bval) && v < v1) { const uint4 r0 = __ldcs(vptr + v); if (!__hble2(vm2(r0), b2)) scan_vec(r0, v * kVec); }
            }
        } else
#endif
        { for (int32_t v = v0 + static_cast<int32_t>(threadIdx.x); v < v1; v += blockDim.x) scan_vec(vptr[v], v * kVec); }
        if (chunk == 0 && !isnan(bval)) { int32_t tail = vc * kVec + threadIdx.x; if (tail < vocab_size) scan(toFloatVal<T>(rptr[tail]), tail); }
    } else {
        const int32_t ce = (vocab_size + cpr - 1) / cpr, s = chunk * ce, e = min(vocab_size, s + ce);
        for (int32_t i = s + threadIdx.x; i < e; i += blockDim.x) scan(toFloatVal<T>(rptr[i]), i);
    }
    float rv = 0.0f; int32_t ri = INT32_MAX; blockReduceArgmax<256>(bval, bidx, rv, ri);
    if (threadIdx.x == 0) {
        if (cpr == 1) writeArgmaxFinal<WITH_VAL>(row, rv, ri, vo, ov, oi, d2t, d2t_sz);
        else { int64_t off = static_cast<int64_t>(row) * cpr + chunk; cvals[off] = rv; cidxs[off] = ri; }
    }
}

template<bool WITH_VAL>
__global__ void fastArgmaxStage2Kernel(const float* __restrict__ cvals, const int32_t* __restrict__ cidxs, int32_t cpr, int32_t vo,
                                       int32_t* __restrict__ ov, int32_t* __restrict__ oi, const int64_t* __restrict__ d2t, int32_t d2t_sz) {
    const int32_t row = blockIdx.x;
    float v = 0.0f; int32_t i = INT32_MAX;
    if (static_cast<int32_t>(threadIdx.x) < cpr) { int64_t off = static_cast<int64_t>(row) * cpr + threadIdx.x; v = cvals[off]; i = cidxs[off]; }
    float fv = 0.0f; int32_t fi = INT32_MAX; blockReduceArgmax<64>(v, i, fv, fi);
    if (threadIdx.x == 0) writeArgmaxFinal<WITH_VAL>(row, fv, fi, vo, ov, oi, d2t, d2t_sz);
}

__global__ void fillEmptyArgmaxPackedKernel(int32_t* __restrict__ vals, int32_t* __restrict__ idxs, int32_t n) {
    const int32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) { vals[r] = static_cast<int32_t>(0xff800000u); idxs[r] = INT32_MAX; }
}

__global__ void reducePackedArgmaxInt32Kernel(const int32_t* __restrict__ packed, int32_t tp, int32_t bs,
                                              int32_t* __restrict__ out, const int64_t* __restrict__ d2t, int32_t d2t_sz) {
    const int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= bs) return;
    float bv = 0.0f; int32_t bi = INT32_MAX;
    for (int32_t r = 0; r < tp; ++r) {
        const int64_t b = static_cast<int64_t>(r) * 2 * bs;
        const float cv = __int_as_float(packed[b + row]); const int32_t ci = packed[b + bs + row];
        if (isBetterArgmaxCandidate(cv, ci, bv, bi)) { bv = cv; bi = ci; }
    }
    if (d2t && bi >= 0 && bi < d2t_sz) bi = static_cast<int32_t>(d2t[bi]);
    out[row] = bi;
}

void checkMtpTensor(const torch::Tensor& t, const torch::Device& dev, torch::ScalarType dtype, int64_t min_n, const char* nm) {
    RTP_LLM_CHECK_WITH_INFO(t.defined() && t.is_cuda() && t.device() == dev && t.is_contiguous() && t.scalar_type() == dtype && t.numel() >= min_n,
                            "%s invalid CUDA tensor", nm);
}

template<bool WITH_VAL>
void dispatchFastArgmaxKernel(const torch::Tensor& logits, int64_t ev, int32_t vo, int32_t cpr, torch::Tensor& ws,
                              int32_t* ov, int32_t* oi, const int64_t* d2t, int32_t d2t_sz, cudaStream_t stream) {
    const int32_t bs = static_cast<int32_t>(logits.size(0)), vs = static_cast<int32_t>(ev);
    torch::Tensor src = (logits.stride(1) == 1 && logits.stride(0) >= ev) ? logits : logits.narrow(1, 0, ev).contiguous();
    float* cv = nullptr; int32_t* ci = nullptr;
    if (cpr > 1) {
        const int64_t h = static_cast<int64_t>(bs) * cpr;
        if (!ws.defined() || !ws.is_cuda() || !ws.is_contiguous() || ws.scalar_type() != torch::kInt32 || ws.numel() < 2 * h)
            ws = torch::empty({2, bs, cpr}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
        cv = reinterpret_cast<float*>(ws.data_ptr<int32_t>()); ci = ws.data_ptr<int32_t>() + h;
    }
    auto run = [&](auto* ptr) {
        using E = std::remove_const_t<std::remove_pointer_t<decltype(ptr)>>;
        fastArgmaxStage1Kernel<E, WITH_VAL><<<dim3(cpr, bs), 256, 0, stream>>>(ptr, src.stride(0), vs, vo, cpr, cv, ci, ov, oi, d2t, d2t_sz);
        if (cpr > 1) fastArgmaxStage2Kernel<WITH_VAL><<<bs, 64, 0, stream>>>(cv, ci, cpr, vo, ov, oi, d2t, d2t_sz);
    };
    if (src.scalar_type() == torch::kBFloat16) run(reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()));
    else if (src.scalar_type() == torch::kHalf) run(reinterpret_cast<const __half*>(src.data_ptr<at::Half>()));
    else { RTP_LLM_CHECK_WITH_INFO(src.scalar_type() == torch::kFloat32, "fastArgmax supports BF16/FP16/FP32"); run(src.data_ptr<float>()); }
}

}  // namespace

void invokeFastArgmaxInt32Into(const torch::Tensor& logits, int64_t vocab_limit, torch::Tensor& out_token_ids,
                                torch::Tensor& workspace, cudaStream_t stream, const int64_t* d2t_map_ptr, int64_t d2t_map_size) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda() && logits.dim() == 2 && logits.size(1) > 0 && logits.size(0) <= INT32_MAX, "invalid logits");
    const int64_t eff_vocab = (vocab_limit > 0 && vocab_limit < logits.size(1)) ? vocab_limit : logits.size(1);
    RTP_LLM_CHECK_WITH_INFO(eff_vocab <= INT32_MAX, "vocab exceeds int32");
    const int32_t bs = static_cast<int32_t>(logits.size(0)), vs = static_cast<int32_t>(eff_vocab);
    checkMtpTensor(out_token_ids, logits.device(), torch::kInt32, bs, "out_token_ids");
    if (bs == 0) return;
    c10::cuda::CUDAGuard guard(logits.device());
    const int32_t max_c = std::min<int32_t>(64, std::max<int32_t>(2, (vs + 2047) / 2048));
    const int32_t chunks = vs <= 4096 ? 1 : std::min(max_c, std::max<int32_t>(2, ((bs >= 256 ? 2560 : 1024) + bs - 1) / bs));
    dispatchFastArgmaxKernel<false>(logits, eff_vocab, 0, chunks, workspace, nullptr, out_token_ids.data_ptr<int32_t>(),
                                    d2t_map_ptr, static_cast<int32_t>(std::min<int64_t>(d2t_map_size, INT32_MAX)), stream);
}

void invokeFastArgmaxWithValInto(const torch::Tensor& logits, int64_t vocab_limit, int64_t vocab_offset,
                                 torch::Tensor& out_packed_local, torch::Tensor& workspace, cudaStream_t stream) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda() && logits.dim() == 2 && logits.size(1) > 0 && logits.size(0) <= INT32_MAX
                                && logits.size(1) <= INT32_MAX && vocab_offset >= 0 && vocab_offset <= INT32_MAX, "invalid logits/offset");
    const int32_t bs = static_cast<int32_t>(logits.size(0));
    const int64_t eff_vocab = vocab_limit <= 0 ? 0 : std::min<int64_t>(vocab_limit, logits.size(1));
    checkMtpTensor(out_packed_local, logits.device(), torch::kInt32, 2 * static_cast<int64_t>(bs), "out_packed_local");
    if (bs == 0) return;
    c10::cuda::CUDAGuard guard(logits.device());
    int32_t* pvals = out_packed_local.data_ptr<int32_t>(), *pidxs = pvals + bs;
    if (eff_vocab <= 0) { fillEmptyArgmaxPackedKernel<<<(bs + 255) / 256, 256, 0, stream>>>(pvals, pidxs, bs); return; }
    RTP_LLM_CHECK_WITH_INFO(vocab_offset + eff_vocab <= INT32_MAX, "vocab_offset + eff_vocab exceeds int32");
    const int32_t vs = static_cast<int32_t>(eff_vocab);
    const int32_t chunks = vs <= 4096 ? 1 : std::min<int32_t>(64, std::max<int32_t>(2, (vs + 2047) / 2048));
    dispatchFastArgmaxKernel<true>(logits, eff_vocab, static_cast<int32_t>(vocab_offset), chunks, workspace, pvals, pidxs, nullptr, 0, stream);
}

void invokeReducePackedArgmaxInt32Into(const torch::Tensor& packed_gathered, int64_t tp_size, int64_t batch_size,
                                       torch::Tensor& out_token_ids, cudaStream_t stream, const int64_t* d2t_map_ptr, int64_t d2t_map_size) {
    RTP_LLM_CHECK_WITH_INFO(tp_size > 0 && tp_size <= INT32_MAX && batch_size >= 0 && batch_size <= INT32_MAX, "invalid tp/batch");
    if (batch_size == 0) return;
    RTP_LLM_CHECK_WITH_INFO(packed_gathered.defined() && packed_gathered.is_cuda(), "packed_gathered must be CUDA");
    checkMtpTensor(packed_gathered, packed_gathered.device(), torch::kInt32, tp_size * 2 * batch_size, "packed_gathered");
    checkMtpTensor(out_token_ids, packed_gathered.device(), torch::kInt32, batch_size, "out_token_ids");
    c10::cuda::CUDAGuard guard(packed_gathered.device());
    const int32_t bs = static_cast<int32_t>(batch_size);
    reducePackedArgmaxInt32Kernel<<<(bs + 127) / 128, 128, 0, stream>>>(
        packed_gathered.data_ptr<int32_t>(), static_cast<int32_t>(tp_size), bs, out_token_ids.data_ptr<int32_t>(),
        d2t_map_ptr, static_cast<int32_t>(std::min<int64_t>(d2t_map_size, INT32_MAX)));
}

}  // namespace rtp_llm
