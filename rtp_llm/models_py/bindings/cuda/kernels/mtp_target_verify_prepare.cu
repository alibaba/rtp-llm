#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>
#include <math_constants.h>

namespace rtp_llm {

namespace {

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

}  // namespace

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

__global__ void mtpAdvanceLinearCacheBlockTableKernel(int32_t* __restrict__ next_table,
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
    const int64_t current_cached = static_cast<int64_t>(prev_seq) - 1;
    const int64_t next_cached    = current_cached + static_cast<int64_t>(accept);
    int32_t*      row            = next_table + idx * block_count;
    const bool    cached_swap_needed =
        ((current_cached + 1) % seq_size_per_block) > ((next_cached + seq_size_per_block - 1) % seq_size_per_block);
    if (cached_swap_needed) {
        const int64_t src =
            (current_cached / seq_size_per_block) + (seq_size_per_block - (current_cached % seq_size_per_block) - 1);
        const int64_t dst = (next_cached / seq_size_per_block) - 1;
        const int32_t tmp = row[src];
        row[src]          = row[dst];
        row[dst]          = tmp;
    }
    {
        const int64_t src = (current_cached / seq_size_per_block) + static_cast<int64_t>(accept) - 1;
        const int64_t dst = (next_cached - 1) / seq_size_per_block;
        const int32_t tmp = row[src];
        row[src]          = row[dst];
        row[dst]          = tmp;
    }
}

void invokeMtpAdvanceLinearCacheBlockTable(torch::Tensor&       next_table,
                                           const torch::Tensor& previous_seq_lengths,
                                           const torch::Tensor& accept_lengths,
                                           uint64_t             linear_group_mask,
                                           int64_t              seq_size_per_block,
                                           cudaStream_t         stream) {
    RTP_LLM_CHECK_WITH_INFO(next_table.defined() && next_table.is_cuda() && next_table.scalar_type() == torch::kInt32
                                && next_table.dim() == 3 && next_table.is_contiguous(),
                            "next_table must be contiguous CUDA int32 [group,batch,blocks]");
    const int64_t group_count = next_table.size(0);
    const int64_t batch_size  = next_table.size(1);
    const int64_t block_count = next_table.size(2);
    RTP_LLM_CHECK_WITH_INFO(group_count <= 64, "linear_group_mask supports at most 64 groups, got %ld", group_count);
    RTP_LLM_CHECK_WITH_INFO(seq_size_per_block > 0, "seq_size_per_block must be positive");
    if (group_count == 0 || batch_size == 0 || block_count == 0 || linear_group_mask == 0ULL) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(previous_seq_lengths.dim() == 1 && previous_seq_lengths.numel() == batch_size,
                            "previous_seq_lengths shape mismatch");
    RTP_LLM_CHECK_WITH_INFO(
        accept_lengths.dim() == 1 && accept_lengths.numel() == batch_size, "accept_lengths shape mismatch");
    checkCudaI32Vector(previous_seq_lengths, "previous_seq_lengths", batch_size);
    checkCudaI32Vector(accept_lengths, "accept_lengths", batch_size);

    constexpr int block_size = 256;
    const int64_t total      = group_count * batch_size;
    const int     grid_size  = static_cast<int>((total + block_size - 1) / block_size);
    mtpAdvanceLinearCacheBlockTableKernel<<<grid_size, block_size, 0, stream>>>(
        next_table.data_ptr<int32_t>(),
        previous_seq_lengths.data_ptr<int32_t>(),
        accept_lengths.data_ptr<int32_t>(),
        linear_group_mask,
        group_count,
        batch_size,
        block_count,
        seq_size_per_block);
}

namespace {

template<typename T>
__device__ __forceinline__ float toFloatVal(T val);

template<>
__device__ __forceinline__ float toFloatVal<__nv_bfloat16>(__nv_bfloat16 val) {
    return __bfloat162float(val);
}

template<>
__device__ __forceinline__ float toFloatVal<__half>(__half val) {
    return __half2float(val);
}

template<>
__device__ __forceinline__ float toFloatVal<float>(float val) {
    return val;
}

__device__ __forceinline__ bool isBetterArgmaxCandidate(float cand_val, int32_t cand_idx, float best_val, int32_t best_idx) {
    if (cand_idx == INT32_MAX) {
        return false;
    }
    if (best_idx == INT32_MAX) {
        return true;
    }
    const bool cand_nan = isnan(cand_val);
    const bool best_nan = isnan(best_val);
    if (cand_nan != best_nan) {
        return cand_nan;
    }
    if (cand_nan && best_nan) {
        return cand_idx < best_idx;
    }
    return (cand_val > best_val) || (cand_val == best_val && cand_idx < best_idx);
}

template<int BLOCK_THREADS>
__device__ __forceinline__ void blockReduceArgmax(float val, int32_t idx, float& out_val, int32_t& out_idx) {
    constexpr int kWarps = BLOCK_THREADS / 32;
    const int     lane   = static_cast<int>(threadIdx.x & 31);
    const int     warp   = static_cast<int>(threadIdx.x >> 5);

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float   other_val = __shfl_down_sync(0xffffffff, val, offset);
        const int32_t other_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (isBetterArgmaxCandidate(other_val, other_idx, val, idx)) {
            val = other_val;
            idx = other_idx;
        }
    }

    __shared__ float   smem_val[kWarps];
    __shared__ int32_t smem_idx[kWarps];
    if (lane == 0) {
        smem_val[warp] = val;
        smem_idx[warp] = idx;
    }
    __syncthreads();

    if (warp == 0) {
        val = (lane < kWarps) ? smem_val[lane] : 0.0f;
        idx = (lane < kWarps) ? smem_idx[lane] : INT32_MAX;
        for (int offset = kWarps >> 1; offset > 0; offset >>= 1) {
            const float   other_val = __shfl_down_sync(0xffffffff, val, offset);
            const int32_t other_idx = __shfl_down_sync(0xffffffff, idx, offset);
            if (isBetterArgmaxCandidate(other_val, other_idx, val, idx)) {
                val = other_val;
                idx = other_idx;
            }
        }
        if (lane == 0) {
            out_val = val;
            out_idx = idx;
        }
    }
}

template<typename T>
__global__ void fastArgmaxStage1Kernel(const T* __restrict__ logits,
                                       int64_t row_stride,
                                       int32_t vocab_size,
                                       int32_t chunks_per_row,
                                       float* __restrict__ chunk_vals,
                                       int32_t* __restrict__ chunk_idxs,
                                       int32_t* __restrict__ final_idxs,
                                       const int64_t* __restrict__ d2t_map,
                                       int32_t d2t_size) {
    constexpr int kVecElems = static_cast<int>(sizeof(uint4) / sizeof(T));
    const int32_t row       = static_cast<int32_t>(blockIdx.y);
    const int32_t chunk     = static_cast<int32_t>(blockIdx.x);
    const T*      row_ptr   = logits + static_cast<int64_t>(row) * row_stride;

    float   best_val = 0.0f;
    int32_t best_idx = INT32_MAX;

    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
        const int32_t vec_count  = vocab_size / kVecElems;
        const int32_t chunk_vecs = (vec_count + chunks_per_row - 1) / chunks_per_row;
        const int32_t vec_start  = chunk * chunk_vecs;
        const int32_t vec_end    = min(vec_count, vec_start + chunk_vecs);
        const uint4*  vec_ptr    = reinterpret_cast<const uint4*>(row_ptr);

        for (int32_t v = vec_start + static_cast<int32_t>(threadIdx.x); v < vec_end; v += blockDim.x) {
            const uint4   raw   = vec_ptr[v];
            const T*      elems = reinterpret_cast<const T*>(&raw);
            const int32_t base  = v * kVecElems;
#pragma unroll
            for (int j = 0; j < kVecElems; ++j) {
                const float val = toFloatVal<T>(elems[j]);
                if (isBetterArgmaxCandidate(val, base + j, best_val, best_idx)) {
                    best_val = val;
                    best_idx = base + j;
                }
            }
        }
        if (chunk == 0) {
            const int32_t tail_idx = vec_count * kVecElems + static_cast<int32_t>(threadIdx.x);
            if (tail_idx < vocab_size) {
                const float val = toFloatVal<T>(row_ptr[tail_idx]);
                if (isBetterArgmaxCandidate(val, tail_idx, best_val, best_idx)) {
                    best_val = val;
                    best_idx = tail_idx;
                }
            }
        }
    } else {
        const int32_t chunk_elems = (vocab_size + chunks_per_row - 1) / chunks_per_row;
        const int32_t start       = chunk * chunk_elems;
        const int32_t end         = min(vocab_size, start + chunk_elems);
        for (int32_t idx = start + static_cast<int32_t>(threadIdx.x); idx < end; idx += blockDim.x) {
            const float val = toFloatVal<T>(row_ptr[idx]);
            if (isBetterArgmaxCandidate(val, idx, best_val, best_idx)) {
                best_val = val;
                best_idx = idx;
            }
        }
    }

    float   block_val = 0.0f;
    int32_t block_idx = INT32_MAX;
    blockReduceArgmax<256>(best_val, best_idx, block_val, block_idx);

    if (threadIdx.x == 0) {
        if (chunks_per_row == 1) {
            if (d2t_map != nullptr && block_idx >= 0 && block_idx < d2t_size) {
                block_idx = static_cast<int32_t>(d2t_map[block_idx]);
            }
            final_idxs[row] = block_idx;
        } else {
            const int64_t out_off = static_cast<int64_t>(row) * chunks_per_row + chunk;
            chunk_vals[out_off]   = block_val;
            chunk_idxs[out_off]   = block_idx;
        }
    }
}

__global__ void fastArgmaxStage2Kernel(const float* __restrict__ chunk_vals,
                                       const int32_t* __restrict__ chunk_idxs,
                                       int32_t chunks_per_row,
                                       int32_t* __restrict__ final_idxs,
                                       const int64_t* __restrict__ d2t_map,
                                       int32_t d2t_size) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    float         val = 0.0f;
    int32_t       idx = INT32_MAX;
    if (static_cast<int32_t>(threadIdx.x) < chunks_per_row) {
        const int64_t off = static_cast<int64_t>(row) * chunks_per_row + static_cast<int32_t>(threadIdx.x);
        val               = chunk_vals[off];
        idx               = chunk_idxs[off];
    }
    float   final_val = 0.0f;
    int32_t final_idx = INT32_MAX;
    blockReduceArgmax<64>(val, idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        if (d2t_map != nullptr && final_idx >= 0 && final_idx < d2t_size) {
            final_idx = static_cast<int32_t>(d2t_map[final_idx]);
        }
        final_idxs[row] = final_idx;
    }
}

template<typename T>
void launchFastArgmax(const T*     logits_ptr,
                      int64_t      row_stride,
                      int32_t      batch_size,
                      int32_t      vocab_size,
                      int32_t      chunks_per_row,
                      float*       chunk_vals,
                      int32_t*     chunk_idxs,
                      int32_t*     final_idxs,
                      const int64_t* d2t_map,
                      int32_t      d2t_size,
                      cudaStream_t stream) {
    const dim3 grid(chunks_per_row, batch_size);
    fastArgmaxStage1Kernel<T><<<grid, 256, 0, stream>>>(
        logits_ptr, row_stride, vocab_size, chunks_per_row, chunk_vals, chunk_idxs, final_idxs, d2t_map, d2t_size);
    if (chunks_per_row > 1) {
        fastArgmaxStage2Kernel<<<batch_size, 64, 0, stream>>>(
            chunk_vals, chunk_idxs, chunks_per_row, final_idxs, d2t_map, d2t_size);
    }
}

__global__ void fillEmptyArgmaxPackedKernel(int32_t* __restrict__ packed_vals,
                                            int32_t* __restrict__ packed_idxs,
                                            int32_t batch_size) {
    const int32_t row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= batch_size) {
        return;
    }
    packed_vals[row] = static_cast<int32_t>(0xff800000u);  // -inf
    packed_idxs[row] = INT32_MAX;
}

template<typename T>
__global__ void fastArgmaxWithValStage1Kernel(const T* __restrict__ logits,
                                              int64_t row_stride,
                                              int32_t vocab_size,
                                              int32_t vocab_offset,
                                              int32_t chunks_per_row,
                                              float* __restrict__ chunk_vals,
                                              int32_t* __restrict__ chunk_idxs,
                                              int32_t* __restrict__ packed_vals,
                                              int32_t* __restrict__ packed_idxs) {
    constexpr int kVecElems = static_cast<int>(sizeof(uint4) / sizeof(T));
    const int32_t row       = static_cast<int32_t>(blockIdx.y);
    const int32_t chunk     = static_cast<int32_t>(blockIdx.x);
    const T*      row_ptr   = logits + static_cast<int64_t>(row) * row_stride;

    float   best_val = 0.0f;
    int32_t best_idx = INT32_MAX;

    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
        const int32_t vec_count  = vocab_size / kVecElems;
        const int32_t chunk_vecs = (vec_count + chunks_per_row - 1) / chunks_per_row;
        const int32_t vec_start  = chunk * chunk_vecs;
        const int32_t vec_end    = min(vec_count, vec_start + chunk_vecs);
        const uint4*  vec_ptr    = reinterpret_cast<const uint4*>(row_ptr);

        for (int32_t v = vec_start + static_cast<int32_t>(threadIdx.x); v < vec_end; v += blockDim.x) {
            const uint4   raw   = vec_ptr[v];
            const T*      elems = reinterpret_cast<const T*>(&raw);
            const int32_t base  = v * kVecElems;
#pragma unroll
            for (int j = 0; j < kVecElems; ++j) {
                const float val = toFloatVal<T>(elems[j]);
                if (isBetterArgmaxCandidate(val, base + j, best_val, best_idx)) {
                    best_val = val;
                    best_idx = base + j;
                }
            }
        }
        if (chunk == 0) {
            const int32_t tail_idx = vec_count * kVecElems + static_cast<int32_t>(threadIdx.x);
            if (tail_idx < vocab_size) {
                const float val = toFloatVal<T>(row_ptr[tail_idx]);
                if (isBetterArgmaxCandidate(val, tail_idx, best_val, best_idx)) {
                    best_val = val;
                    best_idx = tail_idx;
                }
            }
        }
    } else {
        const int32_t chunk_elems = (vocab_size + chunks_per_row - 1) / chunks_per_row;
        const int32_t start       = chunk * chunk_elems;
        const int32_t end         = min(vocab_size, start + chunk_elems);
        for (int32_t idx = start + static_cast<int32_t>(threadIdx.x); idx < end; idx += blockDim.x) {
            const float val = toFloatVal<T>(row_ptr[idx]);
            if (isBetterArgmaxCandidate(val, idx, best_val, best_idx)) {
                best_val = val;
                best_idx = idx;
            }
        }
    }

    float   block_val = 0.0f;
    int32_t block_idx = INT32_MAX;
    blockReduceArgmax<256>(best_val, best_idx, block_val, block_idx);

    if (threadIdx.x == 0) {
        if (chunks_per_row == 1) {
            packed_vals[row] = __float_as_int(block_val);
            packed_idxs[row] = (block_idx != INT32_MAX) ? (block_idx + vocab_offset) : INT32_MAX;
        } else {
            const int64_t out_off = static_cast<int64_t>(row) * chunks_per_row + chunk;
            chunk_vals[out_off]   = block_val;
            chunk_idxs[out_off]   = block_idx;
        }
    }
}

__global__ void fastArgmaxWithValStage2Kernel(const float* __restrict__ chunk_vals,
                                              const int32_t* __restrict__ chunk_idxs,
                                              int32_t chunks_per_row,
                                              int32_t vocab_offset,
                                              int32_t* __restrict__ packed_vals,
                                              int32_t* __restrict__ packed_idxs) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    float         val = 0.0f;
    int32_t       idx = INT32_MAX;
    if (static_cast<int32_t>(threadIdx.x) < chunks_per_row) {
        const int64_t off = static_cast<int64_t>(row) * chunks_per_row + static_cast<int32_t>(threadIdx.x);
        val               = chunk_vals[off];
        idx               = chunk_idxs[off];
    }
    float   final_val = 0.0f;
    int32_t final_idx = INT32_MAX;
    blockReduceArgmax<64>(val, idx, final_val, final_idx);
    if (threadIdx.x == 0) {
        packed_vals[row] = __float_as_int(final_val);
        packed_idxs[row] = (final_idx != INT32_MAX) ? (final_idx + vocab_offset) : INT32_MAX;
    }
}

template<typename T>
void launchFastArgmaxWithVal(const T*     logits_ptr,
                             int64_t      row_stride,
                             int32_t      batch_size,
                             int32_t      vocab_size,
                             int32_t      vocab_offset,
                             int32_t      chunks_per_row,
                             float*       chunk_vals,
                             int32_t*     chunk_idxs,
                             int32_t*     packed_vals,
                             int32_t*     packed_idxs,
                             cudaStream_t stream) {
    const dim3 grid(chunks_per_row, batch_size);
    fastArgmaxWithValStage1Kernel<T><<<grid, 256, 0, stream>>>(
        logits_ptr, row_stride, vocab_size, vocab_offset, chunks_per_row, chunk_vals, chunk_idxs, packed_vals, packed_idxs);
    if (chunks_per_row > 1) {
        fastArgmaxWithValStage2Kernel<<<batch_size, 64, 0, stream>>>(
            chunk_vals, chunk_idxs, chunks_per_row, vocab_offset, packed_vals, packed_idxs);
    }
}

__global__ void reducePackedArgmaxInt32Kernel(const int32_t* __restrict__ packed_gathered,
                                              int32_t tp_size,
                                              int32_t batch_size,
                                              int32_t* __restrict__ out_token_ids,
                                              const int64_t* __restrict__ d2t_map,
                                              int32_t d2t_size) {
    const int32_t row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= batch_size) {
        return;
    }
    float   best_val = 0.0f;
    int32_t best_idx = INT32_MAX;
    for (int32_t r = 0; r < tp_size; ++r) {
        const int64_t rank_base = static_cast<int64_t>(r) * 2 * batch_size;
        const float   cand_val  = __int_as_float(packed_gathered[rank_base + row]);
        const int32_t cand_idx  = packed_gathered[rank_base + batch_size + row];
        if (isBetterArgmaxCandidate(cand_val, cand_idx, best_val, best_idx)) {
            best_val = cand_val;
            best_idx = cand_idx;
        }
    }
    if (d2t_map != nullptr && best_idx >= 0 && best_idx < d2t_size) {
        best_idx = static_cast<int32_t>(d2t_map[best_idx]);
    }
    out_token_ids[row] = best_idx;
}

}  // namespace

void invokeFastArgmaxInt32Into(const torch::Tensor& logits,
                                int64_t              vocab_limit,
                                torch::Tensor&       out_token_ids,
                                torch::Tensor&       workspace,
                                cudaStream_t         stream,
                                const int64_t*       d2t_map_ptr,
                                int64_t              d2t_map_size) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda() && logits.dim() == 2 && logits.size(1) > 0,
                            "invokeFastArgmaxInt32Into expects a non-empty 2D CUDA logits tensor");
    const int64_t eff_vocab = (vocab_limit > 0 && vocab_limit < logits.size(1)) ? vocab_limit : logits.size(1);
    RTP_LLM_CHECK_WITH_INFO(logits.size(0) <= INT32_MAX && eff_vocab <= INT32_MAX,
                            "invokeFastArgmaxInt32Into shape exceeds int32 range: [%ld, %ld]",
                            logits.size(0),
                            eff_vocab);
    const auto batch_size = static_cast<int32_t>(logits.size(0));
    const auto vocab_size = static_cast<int32_t>(eff_vocab);
    RTP_LLM_CHECK_WITH_INFO(out_token_ids.defined() && out_token_ids.is_cuda() && out_token_ids.is_contiguous()
                                && out_token_ids.scalar_type() == torch::kInt32 && out_token_ids.numel() >= batch_size,
                            "invokeFastArgmaxInt32Into expects contiguous CUDA int32 output >= batch_size");
    if (batch_size == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(logits.device());
    // Avoid copying when narrowed over columns (stride(1) == 1); only materialize if inner stride != 1.
    const bool    can_read_strided = (logits.stride(1) == 1 && logits.stride(0) >= eff_vocab);
    torch::Tensor src              = can_read_strided ? logits : logits.narrow(1, 0, eff_vocab).contiguous();
    const int64_t row_stride       = src.stride(0);

    constexpr int32_t kElemsPerChunk = 2048;
    constexpr int32_t kMaxChunks     = 64;
    const int32_t     chunks_per_row =
        vocab_size <= 4096 ?
            1 :
            std::min(kMaxChunks, std::max<int32_t>(2, (vocab_size + kElemsPerChunk - 1) / kElemsPerChunk));

    float*   chunk_vals = nullptr;
    int32_t* chunk_idxs = nullptr;
    if (chunks_per_row > 1) {
        const int64_t needed_per_half = static_cast<int64_t>(batch_size) * chunks_per_row;
        if (!workspace.defined() || !workspace.is_cuda() || !workspace.is_contiguous()
            || workspace.scalar_type() != torch::kInt32 || workspace.numel() < 2 * needed_per_half) {
            workspace = torch::empty({2, batch_size, chunks_per_row},
                                     torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
        }
        chunk_vals = reinterpret_cast<float*>(workspace.data_ptr<int32_t>());
        chunk_idxs = workspace.data_ptr<int32_t>() + needed_per_half;
    }

    auto*         out_ptr      = out_token_ids.data_ptr<int32_t>();
    const int32_t d2t_size_i32 = static_cast<int32_t>(std::min<int64_t>(d2t_map_size, INT32_MAX));
    switch (src.scalar_type()) {
        case torch::kBFloat16:
            launchFastArgmax(reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
                             row_stride,
                             batch_size,
                             vocab_size,
                             chunks_per_row,
                             chunk_vals,
                             chunk_idxs,
                             out_ptr,
                             d2t_map_ptr,
                             d2t_size_i32,
                             stream);
            break;
        case torch::kHalf:
            launchFastArgmax(reinterpret_cast<const __half*>(src.data_ptr<at::Half>()),
                             row_stride,
                             batch_size,
                             vocab_size,
                             chunks_per_row,
                             chunk_vals,
                             chunk_idxs,
                             out_ptr,
                             d2t_map_ptr,
                             d2t_size_i32,
                             stream);
            break;
        case torch::kFloat32:
            launchFastArgmax(src.data_ptr<float>(),
                             row_stride,
                             batch_size,
                             vocab_size,
                             chunks_per_row,
                             chunk_vals,
                             chunk_idxs,
                             out_ptr,
                             d2t_map_ptr,
                             d2t_size_i32,
                             stream);
            break;
        default:
            RTP_LLM_CHECK_WITH_INFO(false, "invokeFastArgmaxInt32 supports only BF16, FP16, or FP32 logits");
    }
}

torch::Tensor invokeFastArgmaxInt32(const torch::Tensor& logits, cudaStream_t stream) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda() && logits.dim() == 2 && logits.size(1) > 0,
                            "invokeFastArgmaxInt32 expects a non-empty 2D CUDA logits tensor");
    auto out_opts = torch::TensorOptions().dtype(torch::kInt32).device(logits.device());
    auto out      = torch::empty({logits.size(0), 1}, out_opts);
    torch::Tensor workspace;
    invokeFastArgmaxInt32Into(logits, logits.size(1), out, workspace, stream);
    return out;
}

void invokeFastArgmaxWithValInto(const torch::Tensor& logits,
                                 int64_t              vocab_limit,
                                 int64_t              vocab_offset,
                                 torch::Tensor&       out_packed_local,
                                 torch::Tensor&       workspace,
                                 cudaStream_t         stream) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && logits.is_cuda() && logits.dim() == 2 && logits.size(1) > 0,
                            "invokeFastArgmaxWithValInto expects a non-empty 2D CUDA logits tensor");
    RTP_LLM_CHECK_WITH_INFO(logits.size(0) <= INT32_MAX && logits.size(1) <= INT32_MAX
                                && vocab_offset >= 0 && vocab_offset <= INT32_MAX,
                            "invokeFastArgmaxWithValInto shape/offset out of int32 range");
    const auto    batch_size = static_cast<int32_t>(logits.size(0));
    const int64_t eff_vocab64 =
        vocab_limit <= 0 ? 0 : std::min<int64_t>(vocab_limit, logits.size(1));
    RTP_LLM_CHECK_WITH_INFO(out_packed_local.defined() && out_packed_local.is_cuda() && out_packed_local.is_contiguous()
                                && out_packed_local.scalar_type() == torch::kInt32
                                && out_packed_local.numel() >= 2 * static_cast<int64_t>(batch_size),
                            "invokeFastArgmaxWithValInto expects contiguous CUDA int32 out_packed_local >= 2 * B");
    if (batch_size == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(logits.device());
    int32_t*             packed_vals = out_packed_local.data_ptr<int32_t>();
    int32_t*             packed_idxs = packed_vals + batch_size;
    if (eff_vocab64 <= 0) {
        const int32_t grid_x = (batch_size + 255) / 256;
        fillEmptyArgmaxPackedKernel<<<grid_x, 256, 0, stream>>>(packed_vals, packed_idxs, batch_size);
        return;
    }

    RTP_LLM_CHECK_WITH_INFO(vocab_offset + eff_vocab64 <= INT32_MAX,
                            "invokeFastArgmaxWithValInto vocab_offset + eff_vocab exceeds int32 range");
    const auto vocab_size      = static_cast<int32_t>(eff_vocab64);
    const auto vocab_offset_i32 = static_cast<int32_t>(vocab_offset);

    const bool    can_read_strided = (logits.stride(1) == 1 && logits.stride(0) >= eff_vocab64);
    torch::Tensor src              = can_read_strided ? logits : logits.narrow(1, 0, eff_vocab64).contiguous();
    const int64_t row_stride       = src.stride(0);

    constexpr int32_t kElemsPerChunk = 2048;
    constexpr int32_t kMaxChunks     = 64;
    const int32_t     chunks_per_row =
        vocab_size <= 4096 ?
            1 :
            std::min(kMaxChunks, std::max<int32_t>(2, (vocab_size + kElemsPerChunk - 1) / kElemsPerChunk));

    float*   chunk_vals = nullptr;
    int32_t* chunk_idxs = nullptr;
    if (chunks_per_row > 1) {
        const int64_t needed_per_half = static_cast<int64_t>(batch_size) * chunks_per_row;
        if (!workspace.defined() || !workspace.is_cuda() || !workspace.is_contiguous()
            || workspace.scalar_type() != torch::kInt32 || workspace.numel() < 2 * needed_per_half) {
            workspace = torch::empty({2, batch_size, chunks_per_row},
                                     torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
        }
        chunk_vals = reinterpret_cast<float*>(workspace.data_ptr<int32_t>());
        chunk_idxs = workspace.data_ptr<int32_t>() + needed_per_half;
    }

    switch (src.scalar_type()) {
        case torch::kBFloat16:
            launchFastArgmaxWithVal(reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
                                    row_stride,
                                    batch_size,
                                    vocab_size,
                                    vocab_offset_i32,
                                    chunks_per_row,
                                    chunk_vals,
                                    chunk_idxs,
                                    packed_vals,
                                    packed_idxs,
                                    stream);
            break;
        case torch::kHalf:
            launchFastArgmaxWithVal(reinterpret_cast<const __half*>(src.data_ptr<at::Half>()),
                                    row_stride,
                                    batch_size,
                                    vocab_size,
                                    vocab_offset_i32,
                                    chunks_per_row,
                                    chunk_vals,
                                    chunk_idxs,
                                    packed_vals,
                                    packed_idxs,
                                    stream);
            break;
        case torch::kFloat32:
            launchFastArgmaxWithVal(src.data_ptr<float>(),
                                    row_stride,
                                    batch_size,
                                    vocab_size,
                                    vocab_offset_i32,
                                    chunks_per_row,
                                    chunk_vals,
                                    chunk_idxs,
                                    packed_vals,
                                    packed_idxs,
                                    stream);
            break;
        default:
            RTP_LLM_CHECK_WITH_INFO(false, "invokeFastArgmaxWithValInto supports only BF16, FP16, or FP32 logits");
    }
}

void invokeReducePackedArgmaxInt32Into(const torch::Tensor& packed_gathered,
                                       int64_t              tp_size,
                                       int64_t              batch_size,
                                       torch::Tensor&       out_token_ids,
                                       cudaStream_t         stream,
                                       const int64_t*       d2t_map_ptr,
                                       int64_t              d2t_map_size) {
    RTP_LLM_CHECK_WITH_INFO(tp_size > 0 && tp_size <= INT32_MAX && batch_size >= 0 && batch_size <= INT32_MAX,
                            "invokeReducePackedArgmaxInt32Into invalid tp_size=%ld batch_size=%ld",
                            tp_size,
                            batch_size);
    if (batch_size == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(packed_gathered.defined() && packed_gathered.is_cuda() && packed_gathered.is_contiguous()
                                && packed_gathered.scalar_type() == torch::kInt32
                                && packed_gathered.numel() >= tp_size * 2 * batch_size,
                            "invokeReducePackedArgmaxInt32Into expects contiguous CUDA int32 [tp*2, B]");
    RTP_LLM_CHECK_WITH_INFO(out_token_ids.defined() && out_token_ids.is_cuda() && out_token_ids.is_contiguous()
                                && out_token_ids.scalar_type() == torch::kInt32 && out_token_ids.numel() >= batch_size,
                            "invokeReducePackedArgmaxInt32Into expects contiguous CUDA int32 output >= B");

    c10::cuda::CUDAGuard device_guard(packed_gathered.device());
    const int32_t        bs_i32       = static_cast<int32_t>(batch_size);
    const int32_t        tp_i32       = static_cast<int32_t>(tp_size);
    const int32_t        d2t_size_i32 = static_cast<int32_t>(std::min<int64_t>(d2t_map_size, INT32_MAX));
    const int32_t        grid_x       = (bs_i32 + 127) / 128;
    reducePackedArgmaxInt32Kernel<<<grid_x, 128, 0, stream>>>(packed_gathered.data_ptr<int32_t>(),
                                                              tp_i32,
                                                              bs_i32,
                                                              out_token_ids.data_ptr<int32_t>(),
                                                              d2t_map_ptr,
                                                              d2t_size_i32);
}

}  // namespace rtp_llm
