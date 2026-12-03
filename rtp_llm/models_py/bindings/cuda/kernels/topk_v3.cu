#include "topk_v3.h"
#include "topk_v3.cuh"

#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace torch_ext {
namespace {

namespace impl = device::topk;
using impl::TopKProblem;
using Register1 = impl::TopKRegister<1>;
using Register2 = impl::TopKRegister<2>;
using Register4 = impl::TopKRegister<4>;
using Streaming = impl::TopKStreaming;
using Cluster2 = impl::TopKCluster<2>;
using Cluster4 = impl::TopKCluster<4>;
using Cluster8 = impl::TopKCluster<8>;

constexpr uint32_t kBlockSize = impl::TopKConfig::kBlockSize;
constexpr uint32_t kOccupancy = impl::TopKConfig::kOccupancy;
constexpr uint32_t kMaxTopK = impl::TopKConfig::kMaxTopK;
constexpr uint32_t kReg1MaxSeqLen = Register1::kMaxSeqLen;
constexpr uint32_t kReg2MaxSeqLen = Register2::kMaxSeqLen;
constexpr uint32_t kReg4MaxSeqLen = Register4::kMaxSeqLen;
constexpr uint32_t kCluster32KMaxSeqLen = 32768;
constexpr uint32_t kCluster64KMaxSeqLen = 65536;
constexpr uint32_t kCluster4MaxSeqLen = 524288;
constexpr uint32_t kCluster2MaxSeqLen = 262144;
constexpr uint32_t kPersistentClusters = 15 * kOccupancy;
constexpr uint32_t kCluster8SmallBatchLimit = 8;
constexpr uint32_t kCluster8LongBatchLimit = 16;
constexpr uint32_t kCluster4SmallBatchLimit = 16;
constexpr uint32_t kCluster4BatchLimit = 36;
constexpr uint32_t kCluster2BatchLimit = 72;
constexpr uint32_t kCluster2LongBatchLimit = 144;
constexpr uint32_t kM3ProTopK = 128;
constexpr uint32_t kM3ProBlockTokens = 16;
constexpr uint32_t kM3ProSmallDecodeRows = 8;
constexpr uint32_t kM3ProSingleCtaMaxVisibleBlocks = 16384;

bool uniform_plan_uses_cluster(uint32_t batch, uint32_t seq_len) {
    struct Candidate {
        uint32_t threshold;
        uint32_t capacity;
    };
    constexpr Candidate candidates[] = {
        {65536, 30},
        {98304, 48},
        {131072, 60},
        {196608, 80},
        {262144, 112},
        {393216, 128},
    };
    for (const auto candidate : candidates) {
        const uint32_t routed = seq_len > candidate.threshold ? batch : 0;
        if (routed <= candidate.capacity) {
            return seq_len > candidate.threshold;
        }
    }
    return false;
}

struct Params {
    const float* __restrict__ scores;
    const int32_t* __restrict__ lengths;
    int32_t* __restrict__ output;
    int64_t stride;
    uint32_t batch;
    uint32_t topk;
    uint32_t max_seq_len;

    __device__ __forceinline__ TopKProblem problem(uint32_t row) const {
        const int32_t requested_seq_len =
            lengths == nullptr ? static_cast<int32_t>(max_seq_len) : lengths[row];
        const uint32_t seq_len = requested_seq_len <= 0
                                     ? 0u
                                     : min(static_cast<uint32_t>(requested_seq_len),
                                           max_seq_len);
        return TopKProblem{
            .in = scores + static_cast<int64_t>(row) * stride,
            .out = output + static_cast<int64_t>(row) * topk,
            .raw_out = nullptr,
            .page_table = nullptr,
            .topk = topk,
            .seq_len = seq_len,
            .page_bits = 0,
        };
    }
};

__device__ __forceinline__ void trivial(const TopKProblem& problem) {
    for (uint32_t i = threadIdx.x; i < problem.topk; i += blockDim.x) {
        problem.out[i] = i < problem.seq_len ? static_cast<int32_t>(i) : -1;
    }
}

__device__ __forceinline__ void copy_output(
    const TopKProblem& problem, int32_t* destination) {
    for (uint32_t i = threadIdx.x; i < problem.topk; i += blockDim.x) {
        destination[i] = problem.out[i];
    }
}

template <int Level, bool kAlignedInput>
__global__ __launch_bounds__(kBlockSize, kOccupancy)
void main_kernel(const __grid_constant__ Params params) {
    auto problem = params.problem(blockIdx.x);
    if (problem.seq_len <= problem.topk) {
        trivial(problem);
        return;
    }
    __shared__ impl::MaxSmem<
        Register1::Smem, Register2::Smem, Register4::Smem, Streaming::Smem> smem;
    if constexpr (Level == -1) {
        Register1::forward<false, kAlignedInput>(problem, &smem);
    } else if constexpr (Level == 0) {
        Register2::forward<false, kAlignedInput>(problem, &smem);
    } else if constexpr (Level == 1) {
        Register4::forward<false, kAlignedInput>(problem, &smem);
    } else {
        if (problem.seq_len <= kReg4MaxSeqLen) {
            Register4::forward<false, kAlignedInput>(problem, &smem);
        } else {
            Streaming::forward<false, kAlignedInput>(problem, &smem);
        }
    }
}

template <typename ClusterImpl, bool kAlignedInput>
__global__ __launch_bounds__(kBlockSize, kOccupancy)
void direct_cluster_kernel(const __grid_constant__ Params params) {
    auto problem = params.problem(blockIdx.x);
    constexpr uint32_t cluster_size = ClusterImpl::kClusterSize;
    const uint32_t worker_rank = blockIdx.x % cluster_size;
    if (problem.seq_len <= problem.topk) {
        if (blockIdx.y == worker_rank) trivial(problem);
        return;
    }
    __shared__ impl::MaxSmem<typename ClusterImpl::Smem> smem;
    __shared__ int32_t indices[kMaxTopK];
    auto* destination = problem.out;
    const auto cluster = cooperative_groups::this_cluster();
    problem.out = cluster.map_shared_rank(indices, worker_rank);
    ClusterImpl::template forward<false, kAlignedInput>(problem, &smem);
    cluster.sync();
    if (blockIdx.y == worker_rank) copy_output(problem, destination);
}

template <typename ClusterImpl, bool kAlignedInput>
__global__ __launch_bounds__(kBlockSize, kOccupancy)
void persistent_cluster_kernel(const __grid_constant__ Params params) {
    constexpr uint32_t cluster_size = ClusterImpl::kClusterSize;
    __shared__ impl::MaxSmem<typename ClusterImpl::Smem> smem;
    __shared__ int32_t indices[kMaxTopK];
    const auto cluster = cooperative_groups::this_cluster();
    const uint32_t worker_rank = blockIdx.x % cluster_size;
    for (uint32_t row = blockIdx.x; row < params.batch; row += kPersistentClusters) {
        auto problem = params.problem(row);
        auto* destination = problem.out;
        if (problem.seq_len <= problem.topk) {
            if (blockIdx.y == worker_rank) trivial(problem);
        } else {
            problem.out = cluster.map_shared_rank(indices, worker_rank);
            ClusterImpl::template forward<false, kAlignedInput>(problem, &smem);
            cluster.sync();
            if (blockIdx.y == worker_rank) copy_output(problem, destination);
        }
        cluster.sync();
    }
}

template <typename Kernel, typename KernelParams>
cudaError_t launch_cluster(Kernel kernel,
                           const KernelParams& params,
                           uint32_t clusters,
                           uint32_t cluster_size,
                           cudaStream_t stream) {
    cudaLaunchAttribute attrs[1]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = cluster_size;
    attrs[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(clusters, cluster_size, 1);
    config.blockDim = dim3(kBlockSize, 1, 1);
    config.stream = stream;
    config.attrs = attrs;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, params);
}

template <bool kAlignedInput>
cudaError_t launch_topk(const Params& params,
                        int64_t k,
                        int64_t max_seq_len,
                        cudaStream_t stream) {
    const uint32_t batch = params.batch;
    cudaError_t error = cudaSuccess;
    if (max_seq_len <= kReg1MaxSeqLen && (batch <= 32 || k <= 1024)) {
        main_kernel<-1, kAlignedInput>
            <<<batch, kBlockSize, 0, stream>>>(params);
    } else if (max_seq_len <= kReg2MaxSeqLen) {
        main_kernel<0, kAlignedInput>
            <<<batch, kBlockSize, 0, stream>>>(params);
    } else if (max_seq_len <= kReg4MaxSeqLen) {
        main_kernel<1, kAlignedInput>
            <<<batch, kBlockSize, 0, stream>>>(params);
    } else if (max_seq_len <= kCluster32KMaxSeqLen &&
               batch <= kCluster8SmallBatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster8, kAlignedInput>,
            params,
            batch,
            Cluster8::kClusterSize,
            stream);
    } else if (max_seq_len <= kCluster32KMaxSeqLen &&
               batch <= kCluster4SmallBatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster4, kAlignedInput>,
            params,
            batch,
            Cluster4::kClusterSize,
            stream);
    } else if (max_seq_len <= kCluster32KMaxSeqLen) {
        main_kernel<2, kAlignedInput>
            <<<batch, kBlockSize, 0, stream>>>(params);
    } else if (max_seq_len <= kCluster64KMaxSeqLen &&
               batch <= kCluster8SmallBatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster8, kAlignedInput>,
            params,
            batch,
            Cluster8::kClusterSize,
            stream);
    } else if (max_seq_len <= kCluster64KMaxSeqLen &&
               batch <= kCluster4BatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster4, kAlignedInput>,
            params,
            batch,
            Cluster4::kClusterSize,
            stream);
    } else if (max_seq_len <= kCluster64KMaxSeqLen &&
               batch <= kCluster2BatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster2, kAlignedInput>,
            params,
            batch,
            Cluster2::kClusterSize,
            stream);
    } else if (max_seq_len <= kCluster64KMaxSeqLen) {
        main_kernel<2, kAlignedInput>
            <<<batch, kBlockSize, 0, stream>>>(params);
    } else if (batch <= kCluster8LongBatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster8, kAlignedInput>,
            params,
            batch,
            Cluster8::kClusterSize,
            stream);
    } else if (batch <= kCluster4BatchLimit &&
               max_seq_len <= kCluster4MaxSeqLen) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster4, kAlignedInput>,
            params,
            batch,
            Cluster4::kClusterSize,
            stream);
    } else if (batch <= kCluster4BatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster8, kAlignedInput>,
            params,
            batch,
            Cluster8::kClusterSize,
            stream);
    } else if (batch <= kCluster2BatchLimit &&
               max_seq_len <= kCluster2MaxSeqLen) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster2, kAlignedInput>,
            params,
            batch,
            Cluster2::kClusterSize,
            stream);
    } else if (batch <= kCluster2BatchLimit) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster4, kAlignedInput>,
            params,
            batch,
            Cluster4::kClusterSize,
            stream);
    } else if (batch <= kCluster2LongBatchLimit && max_seq_len > 131072) {
        error = launch_cluster(
            direct_cluster_kernel<Cluster2, kAlignedInput>,
            params,
            batch,
            Cluster2::kClusterSize,
            stream);
    } else if (!uniform_plan_uses_cluster(
                   batch, static_cast<uint32_t>(max_seq_len))) {
        main_kernel<2, kAlignedInput>
            <<<batch, kBlockSize, 0, stream>>>(params);
    } else {
        error = launch_cluster(
            persistent_cluster_kernel<Cluster8, kAlignedInput>,
            params,
            kPersistentClusters,
            Cluster8::kClusterSize,
            stream);
    }
    return error == cudaSuccess ? cudaGetLastError() : error;
}

__global__ void gather_topk128_values(const float* __restrict__ scores,
                                      int32_t* __restrict__ indices,
                                      float* __restrict__ values,
                                      int64_t score_stride,
                                      int64_t max_seq_len) {
    const int64_t row = blockIdx.x;
    const int64_t column = threadIdx.x;
    if (column >= 128) {
        return;
    }
    const int64_t offset = row * 128 + column;
    const int32_t index = indices[offset];
    const float value = index >= 0 && index < max_seq_len
                            ? scores[row * score_stride + index]
                            : -CUDART_INF_F;
    const bool finite = value > -CUDART_INF_F && value < CUDART_INF_F;
    indices[offset] = finite ? index : -1;
    values[offset] = finite ? value : -CUDART_INF_F;
}

struct SmallDecodeTopKParams {
    const float* __restrict__ scores;
    const int32_t* __restrict__ batch_ids;
    const int32_t* __restrict__ positions;
    const int32_t* __restrict__ sequence_lengths;
    int32_t* __restrict__ indices;
    float* __restrict__ values;
    int64_t stride;
    int64_t num_requests;
    uint32_t score_width;
};

template <bool kAlignedInput, bool kAdaptive = false>
__global__ __launch_bounds__(kBlockSize, kOccupancy)
void small_decode_topk128(const __grid_constant__ SmallDecodeTopKParams params) {
    const uint32_t row = blockIdx.x;
    const int32_t request = params.batch_ids[row];
    // Match the index scorer: scores past the causal limit are masked, and
    // the full visible prefix includes the mandatory init/local pages.
    const int64_t query_end = static_cast<int64_t>(params.positions[row]) + 1;
    const int64_t sequence_length = request >= 0 && request < params.num_requests
                                        ? params.sequence_lengths[request]
                                        : 0;
    const int64_t causal_end = query_end < sequence_length ? query_end : sequence_length;
    const int64_t visible_tokens = causal_end > 0 ? causal_end : 0;
    const uint32_t blocks = min(params.score_width,
                                static_cast<uint32_t>((visible_tokens + kM3ProBlockTokens - 1)
                                                      / kM3ProBlockTokens));
    const bool use_cluster = kAdaptive && blocks > kM3ProSingleCtaMaxVisibleBlocks;
    // Every CTA in the row's cluster reads the same replay-time causal bound.
    if (!use_cluster && blockIdx.y != 0) {
        return;
    }
    const float* scores = params.scores + static_cast<int64_t>(row) * params.stride;
    using ClusterSmem = std::conditional_t<kAdaptive, Cluster8::Smem, Register1::Smem>;
    __shared__ impl::MaxSmem<
        Register1::Smem, Register2::Smem, Register4::Smem, Streaming::Smem, ClusterSmem> smem;
    __shared__ int32_t raw_indices[kM3ProTopK];
    int32_t index = -1;
    if (blocks <= kM3ProTopK) {
        if (threadIdx.x < blocks) {
            index = static_cast<int32_t>(threadIdx.x);
        }
    } else {
        if (blockIdx.y == 0 && threadIdx.x < kM3ProTopK) {
            raw_indices[threadIdx.x] = -1;
        }
        TopKProblem problem{
            .in = scores,
            .out = raw_indices,
            .raw_out = nullptr,
            .page_table = nullptr,
            .topk = kM3ProTopK,
            .seq_len = blocks,
            .page_bits = 0,
        };
        if (use_cluster) {
            const auto cluster = cooperative_groups::this_cluster();
            problem.out = cluster.map_shared_rank(raw_indices, 0);
            Cluster8::forward<false, kAlignedInput>(problem, &smem);
            cluster.sync();
            if (blockIdx.y != 0) {
                return;
            }
        } else {
            __syncthreads();
            if (blocks <= kReg1MaxSeqLen) {
                Register1::forward<false, kAlignedInput>(problem, &smem);
            } else if (blocks <= kReg2MaxSeqLen) {
                Register2::forward<false, kAlignedInput>(problem, &smem);
            } else if (blocks <= kReg4MaxSeqLen) {
                Register4::forward<false, kAlignedInput>(problem, &smem);
            } else {
                Streaming::forward<false, kAlignedInput>(problem, &smem);
            }
            __syncthreads();
        }
        if (threadIdx.x < kM3ProTopK) {
            index = raw_indices[threadIdx.x];
        }
    }
    if (threadIdx.x < kM3ProTopK) {
        const float value = index >= 0 && static_cast<uint32_t>(index) < blocks
                                ? scores[index]
                                : -CUDART_INF_F;
        const bool finite = value > -CUDART_INF_F && value < CUDART_INF_F;
        const uint32_t offset = row * kM3ProTopK + threadIdx.x;
        params.indices[offset] = finite ? index : -1;
        params.values[offset] = finite ? value : -CUDART_INF_F;
    }
}

void validate_topk128(const torch::Tensor& scores,
                      const torch::Tensor& output_indices,
                      const torch::Tensor& output_values,
                      int64_t max_seq_len) {
    TORCH_CHECK(scores.is_cuda() && output_indices.is_cuda() &&
                    output_values.is_cuda(),
                "scores and outputs must be CUDA tensors");
    TORCH_CHECK(output_indices.device() == scores.device() &&
                    output_values.device() == scores.device(),
                "scores and outputs must share one CUDA device");
    TORCH_CHECK(scores.dtype() == torch::kFloat32 &&
                    output_indices.dtype() == torch::kInt32 &&
                    output_values.dtype() == torch::kFloat32,
                "expected FP32 scores/values and INT32 indices");
    TORCH_CHECK(scores.dim() == 2 && scores.stride(1) == 1,
                "scores must be a dense-last-dimension 2D tensor");
    TORCH_CHECK(output_indices.dim() == 2 && output_indices.is_contiguous() &&
                    output_indices.size(0) == scores.size(0) &&
                    output_indices.size(1) == kM3ProTopK,
                "output_indices must have shape [rows,128]");
    TORCH_CHECK(output_values.dim() == 2 && output_values.is_contiguous() &&
                    output_values.sizes() == output_indices.sizes(),
                "output_values must have shape [rows,128]");
    at::assert_no_overlap(output_indices, scores);
    at::assert_no_overlap(output_values, scores);
    at::assert_no_overlap(output_values, output_indices);
    TORCH_CHECK(max_seq_len >= kM3ProTopK && max_seq_len <= scores.size(1),
                "max_seq_len must be in [128,scores.size(1)]");
    TORCH_CHECK(max_seq_len <= std::numeric_limits<int32_t>::max(),
                "max_seq_len exceeds INT32 output-index range");
    TORCH_CHECK(scores.size(0) <= std::numeric_limits<uint32_t>::max(),
                "too many score rows for the CUDA dispatcher");
}

}  // namespace

void topk_v3(const torch::Tensor& scores,
                          const torch::Tensor& lengths,
                          torch::Tensor& output,
                          torch::Tensor& workspace,
                          int64_t k,
                          int64_t max_seq_len) {
    TORCH_CHECK(scores.is_cuda() && lengths.is_cuda() && output.is_cuda() &&
                    workspace.is_cuda(),
                "scores, lengths, output, and workspace must be CUDA tensors");
    TORCH_CHECK(lengths.device() == scores.device() &&
                    output.device() == scores.device() &&
                    workspace.device() == scores.device(),
                "scores, lengths, output, and workspace must be on the same CUDA device");
    TORCH_CHECK(scores.dtype() == torch::kFloat32 &&
                    lengths.dtype() == torch::kInt32 &&
                    output.dtype() == torch::kInt32,
                "expected float32 scores and int32 lengths/output");
    TORCH_CHECK(scores.dim() == 2 && scores.stride(1) == 1,
                "scores must be a dense-last-dimension 2D tensor");
    TORCH_CHECK(lengths.is_contiguous() && lengths.numel() == scores.size(0),
                "lengths shape mismatch");
    TORCH_CHECK(output.dim() == 2 && output.is_contiguous() &&
                    output.size(0) == scores.size(0) && output.size(1) == k,
                "output shape mismatch");
    TORCH_CHECK(k == 512 || k == 1024 || k == 2048,
                "topk_v3 supports K=512, 1024, or 2048");
    TORCH_CHECK(max_seq_len > 0 && max_seq_len <= scores.size(1),
                "invalid max_seq_len");
    TORCH_CHECK(max_seq_len <= std::numeric_limits<int32_t>::max(),
                "max_seq_len exceeds int32 output-index range");
    TORCH_CHECK(scores.size(0) <= std::numeric_limits<uint32_t>::max(),
                "too many score rows for the CUDA dispatcher");
    TORCH_CHECK(workspace.dtype() == torch::kUInt8 &&
                    workspace.is_contiguous(),
                "workspace must be a contiguous CUDA uint8 tensor");

    if (scores.size(0) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(scores.device());

    const Params params{
        .scores = scores.data_ptr<float>(),
        .lengths = lengths.data_ptr<int32_t>(),
        .output = output.data_ptr<int32_t>(),
        .stride = scores.stride(0),
        .batch = static_cast<uint32_t>(scores.size(0)),
        .topk = static_cast<uint32_t>(k),
        .max_seq_len = static_cast<uint32_t>(max_seq_len),
    };
    const auto stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    constexpr uintptr_t kVectorAlignment = 16;
    const bool aligned_input =
        (reinterpret_cast<uintptr_t>(params.scores) % kVectorAlignment == 0) &&
        ((params.stride * sizeof(float)) % kVectorAlignment == 0);
    const cudaError_t error = aligned_input
                                  ? launch_topk<true>(
                                        params, k, max_seq_len, stream)
                                  : launch_topk<false>(
                                        params, k, max_seq_len, stream);
    TORCH_CHECK(error == cudaSuccess,
                "DeepSeek V4 TopK launch failed: ", cudaGetErrorString(error));
}

void topk_v3_k128(const torch::Tensor& scores,
                  torch::Tensor& output_indices,
                  torch::Tensor& output_values,
                  int64_t max_seq_len) {
    constexpr auto k = kM3ProTopK;
    validate_topk128(scores, output_indices, output_values, max_seq_len);
    if (scores.size(0) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(scores.device());
    const Params params{
        .scores = scores.data_ptr<float>(),
        .lengths = nullptr,
        .output = output_indices.data_ptr<int32_t>(),
        .stride = scores.stride(0),
        .batch = static_cast<uint32_t>(scores.size(0)),
        .topk = static_cast<uint32_t>(k),
        .max_seq_len = static_cast<uint32_t>(max_seq_len),
    };
    const auto stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    constexpr uintptr_t kVectorAlignment = 16;
    const bool aligned_input =
        (reinterpret_cast<uintptr_t>(params.scores) % kVectorAlignment == 0) &&
        ((params.stride * sizeof(float)) % kVectorAlignment == 0);
    cudaError_t error = aligned_input
                            ? launch_topk<true>(params, k, max_seq_len, stream)
                            : launch_topk<false>(params, k, max_seq_len, stream);
    if (error == cudaSuccess) {
        gather_topk128_values<<<params.batch, k, 0, stream>>>(
            params.scores,
            params.output,
            output_values.data_ptr<float>(),
            params.stride,
            max_seq_len);
        error = cudaGetLastError();
    }
    TORCH_CHECK(error == cudaSuccess,
                "M3Pro TopK128 launch failed: ", cudaGetErrorString(error));
}

template <bool kAdaptive>
static void launch_small_decode_topk128(const torch::Tensor& scores,
                               const torch::Tensor& batch_ids,
                               const torch::Tensor& positions,
                               const torch::Tensor& sequence_lengths,
                               torch::Tensor& output_indices,
                               torch::Tensor& output_values) {
    TORCH_CHECK(scores.dim() == 2, "scores must be 2D");
    validate_topk128(scores, output_indices, output_values, scores.size(1));
    TORCH_CHECK(scores.size(0) <= kM3ProSmallDecodeRows, "small Decode Top128 expects at most 8 rows");
    const auto is_metadata = [&](const torch::Tensor& t) {
        return t.device() == scores.device() && t.dtype() == torch::kInt32
            && t.dim() == 1 && t.is_contiguous();
    };
    TORCH_CHECK(is_metadata(batch_ids) && batch_ids.numel() == scores.size(0)
                    && is_metadata(positions) && positions.numel() == scores.size(0)
                    && is_metadata(sequence_lengths),
                "expected contiguous CUDA INT32 batch IDs, positions and sequence lengths");
    for (const auto* input : {&batch_ids, &positions, &sequence_lengths}) {
        at::assert_no_overlap(output_indices, *input);
        at::assert_no_overlap(output_values, *input);
    }
    if (scores.size(0) == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(scores.device());
    const auto stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    const SmallDecodeTopKParams params{
        .scores = scores.data_ptr<float>(),
        .batch_ids = batch_ids.data_ptr<int32_t>(),
        .positions = positions.data_ptr<int32_t>(),
        .sequence_lengths = sequence_lengths.data_ptr<int32_t>(),
        .indices = output_indices.data_ptr<int32_t>(),
        .values = output_values.data_ptr<float>(),
        .stride = scores.stride(0),
        .num_requests = sequence_lengths.numel(),
        .score_width = static_cast<uint32_t>(scores.size(1)),
    };
    constexpr uintptr_t kVectorAlignment = 16;
    const bool aligned_input =
        (reinterpret_cast<uintptr_t>(params.scores) % kVectorAlignment == 0) &&
        ((params.stride * sizeof(float)) % kVectorAlignment == 0);
    cudaError_t error;
    if constexpr (kAdaptive) {
        error = aligned_input
                    ? launch_cluster(small_decode_topk128<true, true>, params,
                                     scores.size(0), Cluster8::kClusterSize, stream)
                    : launch_cluster(small_decode_topk128<false, true>, params,
                                     scores.size(0), Cluster8::kClusterSize, stream);
    } else {
        if (aligned_input) {
            small_decode_topk128<true><<<scores.size(0), kBlockSize, 0, stream>>>(params);
        } else {
            small_decode_topk128<false><<<scores.size(0), kBlockSize, 0, stream>>>(params);
        }
        error = cudaGetLastError();
    }
    TORCH_CHECK(error == cudaSuccess,
                "M3Pro small Decode TopK128 launch failed: ", cudaGetErrorString(error));
}

void topk_v3_k128_small_decode(const torch::Tensor& scores,
                               const torch::Tensor& batch_ids,
                               const torch::Tensor& positions,
                               const torch::Tensor& sequence_lengths,
                               torch::Tensor& output_indices,
                               torch::Tensor& output_values) {
    launch_small_decode_topk128<false>(scores, batch_ids, positions, sequence_lengths,
                                       output_indices, output_values);
}

void topk_v3_k128_adaptive_decode(const torch::Tensor& scores,
                                  const torch::Tensor& batch_ids,
                                  const torch::Tensor& positions,
                                  const torch::Tensor& sequence_lengths,
                                  torch::Tensor& output_indices,
                                  torch::Tensor& output_values) {
    launch_small_decode_topk128<true>(scores, batch_ids, positions, sequence_lengths,
                                      output_indices, output_values);
}

}  // namespace torch_ext
