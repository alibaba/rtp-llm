#include "topk_v3.h"
#include "topk_v3.cuh"
#include "dsa_range_topk.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <climits>
#include <limits>

namespace torch_ext {
namespace {

namespace impl = device::topk;
using impl::TopKProblemT;
using Register1 = impl::TopKRegister<1>;
using Register2 = impl::TopKRegister<2>;
using Register4 = impl::TopKRegister<4>;
using Streaming = impl::TopKStreaming;
using Cluster2  = impl::TopKCluster<2>;
using Cluster4  = impl::TopKCluster<4>;
using Cluster8  = impl::TopKCluster<8>;

constexpr uint32_t kBlockSize               = impl::TopKConfig::kBlockSize;
constexpr uint32_t kOccupancy               = impl::TopKConfig::kOccupancy;
constexpr uint32_t kMaxTopK                 = impl::TopKConfig::kMaxTopK;
constexpr uint32_t kReg1MaxSeqLen           = Register1::kMaxSeqLen;
constexpr uint32_t kReg2MaxSeqLen           = Register2::kMaxSeqLen;
constexpr uint32_t kReg4MaxSeqLen           = Register4::kMaxSeqLen;
constexpr uint32_t kCluster32KMaxSeqLen     = 32768;
constexpr uint32_t kCluster64KMaxSeqLen     = 65536;
constexpr uint32_t kCluster4MaxSeqLen       = 524288;
constexpr uint32_t kCluster2MaxSeqLen       = 262144;
constexpr uint32_t kPersistentClusters      = 15 * kOccupancy;
constexpr uint32_t kCluster8SmallBatchLimit = 8;
constexpr uint32_t kCluster8LongBatchLimit  = 16;
constexpr uint32_t kCluster4SmallBatchLimit = 16;
constexpr uint32_t kCluster4BatchLimit      = 36;
constexpr uint32_t kCluster2BatchLimit      = 72;
constexpr uint32_t kCluster2LongBatchLimit  = 144;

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

template<typename Score>
struct Params {
    const Score* __restrict__ scores;
    const int32_t* __restrict__ lengths;
    int32_t* __restrict__ output;
    int64_t  stride;
    uint32_t batch;
    uint32_t topk;
    uint32_t max_seq_len;

    __device__ __forceinline__ TopKProblemT<Score> problem(uint32_t row) const {
        const int32_t  requested_seq_len = lengths[row];
        const uint32_t seq_len =
            requested_seq_len <= 0 ? 0u : min(static_cast<uint32_t>(requested_seq_len), max_seq_len);
        return TopKProblemT<Score>{
            .in         = scores + static_cast<int64_t>(row) * stride,
            .out        = output + static_cast<int64_t>(row) * topk,
            .raw_out    = nullptr,
            .page_table = nullptr,
            .topk       = topk,
            .seq_len    = seq_len,
            .page_bits  = 0,
        };
    }
};

template<typename Score>
__device__ __forceinline__ void trivial(const TopKProblemT<Score>& problem) {
    for (uint32_t i = threadIdx.x; i < problem.topk; i += blockDim.x) {
        problem.out[i] = i < problem.seq_len ? static_cast<int32_t>(i) : -1;
    }
}

template<typename Score>
__device__ __forceinline__ void copy_output(const TopKProblemT<Score>& problem, int32_t* destination) {
    for (uint32_t i = threadIdx.x; i < problem.topk; i += blockDim.x) {
        destination[i] = problem.out[i];
    }
}

// Match torch.topk(...).values.isfinite(): select first, then invalidate
// selected nonfinite values without refilling their slots. The raw entry point
// instantiates this away, including the barrier, preserving its FP32 hot path.
template<bool kFilterFinite, typename Score>
__device__ __forceinline__ void finish_output(const TopKProblemT<Score>& problem) {
    if constexpr (kFilterFinite) {
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < problem.topk; i += blockDim.x) {
            const int32_t index = problem.out[i];
            if (index < 0 || static_cast<uint32_t>(index) >= problem.seq_len
                || !isfinite(problem.load(static_cast<uint32_t>(index)))) {
                problem.out[i] = -1;
            }
        }
    }
}

template<int Level, bool kAlignedInput, bool kFilterFinite, typename Score, unsigned kLongMaskWords = 0>
__global__ __launch_bounds__(kBlockSize, kOccupancy) void main_kernel(const __grid_constant__ Params<Score> params) {
    auto problem = params.problem(blockIdx.x);
    if (problem.seq_len <= problem.topk) {
        trivial(problem);
        finish_output<kFilterFinite>(problem);
        return;
    }
    __shared__ impl::MaxSmem<Register1::Smem, Register2::Smem, Register4::Smem, Streaming::Smem> smem;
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
            Streaming::forward<false, kAlignedInput, kLongMaskWords>(problem, &smem);
        }
    }
    finish_output<kFilterFinite>(problem);
}

template<typename ClusterImpl, bool kAlignedInput, bool kFilterFinite, typename Score>
__global__ __launch_bounds__(kBlockSize,
                             kOccupancy) void direct_cluster_kernel(const __grid_constant__ Params<Score> params) {
    auto               problem      = params.problem(blockIdx.x);
    constexpr uint32_t cluster_size = ClusterImpl::kClusterSize;
    const uint32_t     worker_rank  = blockIdx.x % cluster_size;
    if (problem.seq_len <= problem.topk) {
        if (blockIdx.y == worker_rank) {
            trivial(problem);
            finish_output<kFilterFinite>(problem);
        }
        return;
    }
    __shared__ impl::MaxSmem<typename ClusterImpl::Smem> smem;
    __shared__ int32_t                                   indices[kMaxTopK];
    auto*                                                destination = problem.out;
    const auto                                           cluster     = cooperative_groups::this_cluster();
    problem.out                                                      = cluster.map_shared_rank(indices, worker_rank);
    ClusterImpl::template forward<false, kAlignedInput>(problem, &smem);
    cluster.sync();
    if (blockIdx.y == worker_rank) {
        finish_output<kFilterFinite>(problem);
        copy_output(problem, destination);
    }
}

template<typename ClusterImpl, bool kAlignedInput, bool kFilterFinite, typename Score>
__global__ __launch_bounds__(kBlockSize,
                             kOccupancy) void persistent_cluster_kernel(const __grid_constant__ Params<Score> params) {
    constexpr uint32_t cluster_size = ClusterImpl::kClusterSize;
    __shared__ impl::MaxSmem<typename ClusterImpl::Smem> smem;
    __shared__ int32_t                                   indices[kMaxTopK];
    const auto                                           cluster     = cooperative_groups::this_cluster();
    const uint32_t                                       worker_rank = blockIdx.x % cluster_size;
    for (uint32_t row = blockIdx.x; row < params.batch; row += kPersistentClusters) {
        auto  problem     = params.problem(row);
        auto* destination = problem.out;
        if (problem.seq_len <= problem.topk) {
            if (blockIdx.y == worker_rank) {
                trivial(problem);
                finish_output<kFilterFinite>(problem);
            }
        } else {
            problem.out = cluster.map_shared_rank(indices, worker_rank);
            ClusterImpl::template forward<false, kAlignedInput>(problem, &smem);
            cluster.sync();
            if (blockIdx.y == worker_rank) {
                finish_output<kFilterFinite>(problem);
                copy_output(problem, destination);
            }
        }
        cluster.sync();
    }
}

template<typename Kernel, typename KernelParams>
cudaError_t launch_cluster(
    Kernel kernel, const KernelParams& params, uint32_t clusters, uint32_t cluster_size, cudaStream_t stream) {
    cudaLaunchAttribute attrs[1]{};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = cluster_size;
    attrs[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim  = dim3(clusters, cluster_size, 1);
    config.blockDim = dim3(kBlockSize, 1, 1);
    config.stream   = stream;
    config.attrs    = attrs;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, params);
}

template<bool kAlignedInput, bool kFilterFinite, typename Score>
cudaError_t launch_topk(
    const Params<Score>& params, int64_t k, uint32_t reference_rows, int64_t reference_width, cudaStream_t stream) {
    const uint32_t batch = params.batch;
    cudaError_t    error = cudaSuccess;
    if constexpr (kFilterFinite && std::is_same_v<Score, __nv_bfloat16>) {
        // These reference dimensions already select ordinary streaming.
        // Size the classification masks per width to limit register pressure.
        if (k == 512 && reference_rows > kCluster2LongBatchLimit && reference_width > kCluster32KMaxSeqLen
            && reference_width <= Streaming::kLongMaskMaxSeqLen<13>) {
            const auto* properties = at::cuda::getCurrentDeviceProperties();
            if (properties->major == 10 && properties->minor == 3) {
                if (reference_width <= Streaming::kLongMaskMaxSeqLen<5>) {
                    main_kernel<2, kAlignedInput, kFilterFinite, Score, 5><<<batch, kBlockSize, 0, stream>>>(params);
                } else if (reference_width <= Streaming::kLongMaskMaxSeqLen<8>) {
                    main_kernel<2, kAlignedInput, kFilterFinite, Score, 8><<<batch, kBlockSize, 0, stream>>>(params);
                } else {
                    main_kernel<2, kAlignedInput, kFilterFinite, Score, 13><<<batch, kBlockSize, 0, stream>>>(params);
                }
                return cudaGetLastError();
            }
        }
    }
    if (reference_width <= kReg1MaxSeqLen && (reference_rows <= 32 || k <= 1024)) {
        main_kernel<-1, kAlignedInput, kFilterFinite, Score><<<batch, kBlockSize, 0, stream>>>(params);
    } else if (reference_width <= kReg2MaxSeqLen) {
        main_kernel<0, kAlignedInput, kFilterFinite, Score><<<batch, kBlockSize, 0, stream>>>(params);
    } else if (reference_width <= kReg4MaxSeqLen) {
        main_kernel<1, kAlignedInput, kFilterFinite, Score><<<batch, kBlockSize, 0, stream>>>(params);
    } else if (reference_width <= kCluster32KMaxSeqLen && reference_rows <= kCluster8SmallBatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster8, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster8::kClusterSize,
                               stream);
    } else if (reference_width <= kCluster32KMaxSeqLen && reference_rows <= kCluster4SmallBatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster4, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster4::kClusterSize,
                               stream);
    } else if (reference_width <= kCluster32KMaxSeqLen) {
        main_kernel<2, kAlignedInput, kFilterFinite, Score><<<batch, kBlockSize, 0, stream>>>(params);
    } else if (reference_width <= kCluster64KMaxSeqLen && reference_rows <= kCluster8SmallBatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster8, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster8::kClusterSize,
                               stream);
    } else if (reference_width <= kCluster64KMaxSeqLen && reference_rows <= kCluster4BatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster4, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster4::kClusterSize,
                               stream);
    } else if (reference_width <= kCluster64KMaxSeqLen && reference_rows <= kCluster2BatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster2, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster2::kClusterSize,
                               stream);
    } else if (reference_width <= kCluster64KMaxSeqLen) {
        main_kernel<2, kAlignedInput, kFilterFinite, Score><<<batch, kBlockSize, 0, stream>>>(params);
    } else if (reference_rows <= kCluster8LongBatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster8, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster8::kClusterSize,
                               stream);
    } else if (reference_rows <= kCluster4BatchLimit && reference_width <= kCluster4MaxSeqLen) {
        error = launch_cluster(direct_cluster_kernel<Cluster4, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster4::kClusterSize,
                               stream);
    } else if (reference_rows <= kCluster4BatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster8, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster8::kClusterSize,
                               stream);
    } else if (reference_rows <= kCluster2BatchLimit && reference_width <= kCluster2MaxSeqLen) {
        error = launch_cluster(direct_cluster_kernel<Cluster2, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster2::kClusterSize,
                               stream);
    } else if (reference_rows <= kCluster2BatchLimit) {
        error = launch_cluster(direct_cluster_kernel<Cluster4, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster4::kClusterSize,
                               stream);
    } else if (reference_rows <= kCluster2LongBatchLimit && reference_width > 131072) {
        error = launch_cluster(direct_cluster_kernel<Cluster2, kAlignedInput, kFilterFinite, Score>,
                               params,
                               batch,
                               Cluster2::kClusterSize,
                               stream);
    } else if (!uniform_plan_uses_cluster(reference_rows, static_cast<uint32_t>(reference_width))) {
        main_kernel<2, kAlignedInput, kFilterFinite, Score><<<batch, kBlockSize, 0, stream>>>(params);
    } else {
        error = launch_cluster(persistent_cluster_kernel<Cluster8, kAlignedInput, kFilterFinite, Score>,
                               params,
                               kPersistentClusters,
                               Cluster8::kClusterSize,
                               stream);
    }
    return error == cudaSuccess ? cudaGetLastError() : error;
}

template<typename Score, bool kFilterFinite>
cudaError_t launch_scores(const torch::Tensor& scores,
                          const torch::Tensor& lengths,
                          torch::Tensor&       output,
                          int64_t              k,
                          int64_t              max_seq_len,
                          uint32_t             reference_rows,
                          int64_t              reference_width,
                          cudaStream_t         stream) {
    const Params<Score> params{
        .scores      = static_cast<const Score*>(scores.data_ptr()),
        .lengths     = lengths.data_ptr<int32_t>(),
        .output      = output.data_ptr<int32_t>(),
        .stride      = scores.stride(0),
        .batch       = static_cast<uint32_t>(scores.size(0)),
        .topk        = static_cast<uint32_t>(k),
        .max_seq_len = static_cast<uint32_t>(max_seq_len),
    };
    constexpr uintptr_t kVectorAlignment = 4 * sizeof(Score);
    const bool          aligned_input    = (reinterpret_cast<uintptr_t>(params.scores) % kVectorAlignment == 0)
                               && ((params.stride * sizeof(Score)) % kVectorAlignment == 0);
    return aligned_input ? launch_topk<true, kFilterFinite>(params, k, reference_rows, reference_width, stream) :
                           launch_topk<false, kFilterFinite>(params, k, reference_rows, reference_width, stream);
}

}  // namespace

template<bool kFilterFinite>
void topk_v3_impl(const torch::Tensor& scores,
                  const torch::Tensor& lengths,
                  torch::Tensor&       output,
                  torch::Tensor&       workspace,
                  int64_t              k,
                  int64_t              max_seq_len,
                  int64_t              reference_rows  = 0,
                  int64_t              reference_width = 0) {
    TORCH_CHECK(scores.is_cuda() && lengths.is_cuda() && output.is_cuda() && workspace.is_cuda(),
                "scores, lengths, output, and workspace must be CUDA tensors");
    TORCH_CHECK(lengths.device() == scores.device() && output.device() == scores.device()
                    && workspace.device() == scores.device(),
                "scores, lengths, output, and workspace must be on the same CUDA device");
    TORCH_CHECK((scores.dtype() == torch::kFloat32 || scores.dtype() == torch::kBFloat16)
                    && lengths.dtype() == torch::kInt32 && output.dtype() == torch::kInt32,
                "expected float32/bfloat16 scores and int32 lengths/output");
    TORCH_CHECK(scores.dim() == 2 && scores.stride(1) == 1, "scores must be a dense-last-dimension 2D tensor");
    TORCH_CHECK(lengths.is_contiguous() && lengths.numel() == scores.size(0), "lengths shape mismatch");
    TORCH_CHECK(output.dim() == 2 && output.is_contiguous() && output.size(0) == scores.size(0) && output.size(1) == k,
                "output shape mismatch");
    TORCH_CHECK(k == 512 || k == 1024 || k == 2048, "topk_v3 supports K=512, 1024, or 2048");
    TORCH_CHECK(max_seq_len > 0 && max_seq_len <= scores.size(1), "invalid max_seq_len");
    TORCH_CHECK(max_seq_len <= std::numeric_limits<int32_t>::max(), "max_seq_len exceeds int32 output-index range");
    TORCH_CHECK(scores.size(0) <= std::numeric_limits<uint32_t>::max(), "too many score rows for the CUDA dispatcher");
    TORCH_CHECK(workspace.dtype() == torch::kUInt8 && workspace.is_contiguous(),
                "workspace must be a contiguous CUDA uint8 tensor");

    if (scores.size(0) == 0) {
        return;
    }

    if (reference_rows == 0 && reference_width == 0) {
        reference_rows  = scores.size(0);
        reference_width = max_seq_len;
    }
    TORCH_CHECK(reference_rows > 0 && reference_rows <= std::numeric_limits<uint32_t>::max(),
                "invalid reference row count");
    TORCH_CHECK(reference_width >= max_seq_len && reference_width <= std::numeric_limits<int32_t>::max(),
                "reference width must cover the maximum visible score");
    const c10::cuda::CUDAGuard device_guard(scores.device());

    const auto        stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    const cudaError_t error  = scores.dtype() == torch::kFloat32 ?
                                   launch_scores<float, kFilterFinite>(scores,
                                                                      lengths,
                                                                      output,
                                                                      k,
                                                                      max_seq_len,
                                                                      static_cast<uint32_t>(reference_rows),
                                                                      reference_width,
                                                                      stream) :
                                   launch_scores<__nv_bfloat16, kFilterFinite>(scores,
                                                                              lengths,
                                                                              output,
                                                                              k,
                                                                              max_seq_len,
                                                                              static_cast<uint32_t>(reference_rows),
                                                                              reference_width,
                                                                              stream);
    TORCH_CHECK(error == cudaSuccess, "DeepSeek V4 TopK launch failed: ", cudaGetErrorString(error));
}

void topk_v3(const torch::Tensor& scores,
             const torch::Tensor& lengths,
             torch::Tensor&       output,
             torch::Tensor&       workspace,
             int64_t              k,
             int64_t              max_seq_len) {
    topk_v3_impl<false>(scores, lengths, output, workspace, k, max_seq_len);
}

void dsv41_topk_v3_finite(const torch::Tensor& scores,
                          const torch::Tensor& lengths,
                          torch::Tensor&       output,
                          torch::Tensor&       workspace,
                          int64_t              k,
                          int64_t              max_seq_len) {
    topk_v3_impl<true>(scores, lengths, output, workspace, k, max_seq_len);
}

void dsv41_topk_v3_with_reference(const torch::Tensor& scores,
                                  const torch::Tensor& lengths,
                                  torch::Tensor&       output,
                                  torch::Tensor&       workspace,
                                  int64_t              k,
                                  int64_t              max_seq_len,
                                  int64_t              reference_rows,
                                  int64_t              reference_width,
                                  bool                 filter_finite) {
    TORCH_CHECK(reference_rows > 0 && reference_width > 0, "dispatch reference must be positive");
    if (filter_finite) {
        topk_v3_impl<true>(scores, lengths, output, workspace, k, max_seq_len, reference_rows, reference_width);
    } else {
        topk_v3_impl<false>(scores, lengths, output, workspace, k, max_seq_len, reference_rows, reference_width);
    }
}

struct BoundedDsaTopKParams {
    const float*   scores;
    const int32_t* positions;
    const int32_t* starts;
    const int32_t* ends;
    float*         selected_scores;
    int32_t*       selected_positions;
    int64_t        score_stride, position_stride;
    uint32_t       width, topk;
    __device__ device::k31_range_topk::TopKProblem problem(uint32_t row) const {
        const uint32_t start = min(static_cast<uint32_t>(max(starts ? starts[row] : 0, 0)), width);
        const uint32_t end =
            max(start, min(static_cast<uint32_t>(max(ends ? ends[row] : static_cast<int32_t>(width), 0)), width));
        return device::k31_range_topk::TopKProblem{{scores + row * score_stride + start},
                                                   positions + row * position_stride + start,
                                                   selected_scores + static_cast<uint64_t>(row) * topk,
                                                   selected_positions + static_cast<uint64_t>(row) * topk,
                                                   topk,
                                                   end - start};
    }
};
template<class Implementation, class Params>
__global__
__launch_bounds__(device::topk::TopKConfig::kBlockSize,
                  device::topk::TopKConfig::kOccupancy) void select_bounded(const __grid_constant__ Params params) {
    device::enable_smem_spilling();
    const auto problem = params.problem(blockIdx.x);
    if (problem.seq_len <= problem.topk) {
        for (uint32_t i = threadIdx.x; i < problem.seq_len; i += blockDim.x)
            problem.emit(i, i);
        for (uint32_t i = problem.seq_len + threadIdx.x; i < problem.topk; i += blockDim.x) {
            problem.out[i]           = -1;
            problem.output_scores[i] = -CUDART_INF_F;
        }
        return;
    }
    __shared__ device::topk::MaxSmem<typename Implementation::Smem> smem;
    if ((reinterpret_cast<uintptr_t>(problem.score_ptr(0)) & 15u) == 0)
        Implementation::template forward<true>(problem, &smem);
    else
        Implementation::template forward<false>(problem, &smem);
}
template<typename Params>
void launch_bounded_dsa_topk(Params params, int64_t rows, int64_t width, cudaStream_t stream) {
    if (width <= device::k31_range_topk::TopKRegister<1>::kMaxSeqLen)
        select_bounded<device::k31_range_topk::TopKRegister<1>>
            <<<rows, device::topk::TopKConfig::kBlockSize, 0, stream>>>(params);
    else if (width <= device::k31_range_topk::TopKRegister<2>::kMaxSeqLen)
        select_bounded<device::k31_range_topk::TopKRegister<2>>
            <<<rows, device::topk::TopKConfig::kBlockSize, 0, stream>>>(params);
    else if (width <= device::k31_range_topk::TopKRegister<4>::kMaxSeqLen)
        select_bounded<device::k31_range_topk::TopKRegister<4>>
            <<<rows, device::topk::TopKConfig::kBlockSize, 0, stream>>>(params);
    else
        select_bounded<device::k31_range_topk::TopKStreaming>
            <<<rows, device::topk::TopKConfig::kBlockSize, 0, stream>>>(params);
}

struct MonotonicDsaTopKParams {
    const float*   scores;
    const int32_t* starts;
    const int32_t* ends;
    float*         selected_scores;
    int32_t*       selected_positions;
    int64_t        score_stride;
    uint32_t       width, topk;
    int32_t        first_position;
    __device__ device::k31_range_topk::MonotonicTopKProblem problem(uint32_t row) const {
        const uint32_t start = min(static_cast<uint32_t>(max(starts ? starts[row] : 0, 0)), width);
        const uint32_t end =
            max(start, min(static_cast<uint32_t>(max(ends ? ends[row] : static_cast<int32_t>(width), 0)), width));
        return device::k31_range_topk::MonotonicTopKProblem{
            {scores + row * score_stride + start, first_position + static_cast<int32_t>(start)},
            nullptr,
            selected_scores + static_cast<uint64_t>(row) * topk,
            selected_positions + static_cast<uint64_t>(row) * topk,
            topk,
            end - start};
    }
};

void dsa_select_topk_candidates(torch::Tensor                scores,
                                torch::Tensor                positions,
                                c10::optional<torch::Tensor> starts,
                                c10::optional<torch::Tensor> ends,
                                torch::Tensor                out_scores,
                                torch::Tensor                out_positions,
                                int64_t                      topk,
                                c10::optional<int64_t>       first_position) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == torch::kFloat32 && scores.dim() == 2
                    && scores.stride(1) == 1,
                "FP32 CUDA score rows required");
    const int64_t rows = scores.size(0), width = scores.size(1);
    TORCH_CHECK(width <= INT32_MAX && (topk == 512 || topk == 1024 || topk == 2048), "Unsupported selector geometry");
    for (auto v : {positions, out_positions})
        TORCH_CHECK(v.is_cuda() && v.device() == scores.device() && v.scalar_type() == torch::kInt32,
                    "INT32 metadata on the score device required");
    TORCH_CHECK((positions.dim() == 1 && positions.size(0) == width)
                    || (positions.dim() == 2 && positions.sizes() == scores.sizes()),
                "Position shape mismatch");
    TORCH_CHECK(positions.stride(-1) == 1, "Range/position layout mismatch");
    TORCH_CHECK(out_scores.is_cuda() && out_scores.device() == scores.device()
                    && out_scores.scalar_type() == torch::kFloat32 && out_scores.is_contiguous()
                    && out_scores.size(0) == rows && out_scores.size(1) == topk,
                "FP32 output shape mismatch");
    TORCH_CHECK(out_positions.is_contiguous() && out_positions.size(0) == rows && out_positions.size(1) == topk,
                "Index output shape mismatch");
    for (const auto& bound : {starts, ends})
        if (bound.has_value())
            TORCH_CHECK(bound->is_cuda() && bound->device() == scores.device() && bound->scalar_type() == torch::kInt32
                            && bound->dim() == 1 && bound->is_contiguous() && bound->numel() == rows,
                        "INT32 range metadata required");
    TORCH_CHECK(rows <= UINT32_MAX, "Too many selector rows");
    if (!rows)
        return;
    TORCH_CHECK(out_scores.storage().data_ptr().get() != scores.storage().data_ptr().get()
                    && out_positions.storage().data_ptr().get() != positions.storage().data_ptr().get(),
                "Selector outputs must not alias input storage");
    const c10::cuda::CUDAGuard guard(scores.device());
    BoundedDsaTopKParams       p{scores.data_ptr<float>(),
                           positions.data_ptr<int32_t>(),
                           starts ? starts->data_ptr<int32_t>() : nullptr,
                           ends ? ends->data_ptr<int32_t>() : nullptr,
                           out_scores.data_ptr<float>(),
                           out_positions.data_ptr<int32_t>(),
                           scores.stride(0),
                           positions.dim() == 2 ? positions.stride(0) : 0,
                           static_cast<uint32_t>(width),
                           static_cast<uint32_t>(topk)};
    const auto                 stream = at::cuda::getCurrentCUDAStream(scores.get_device());
    if (first_position.has_value() && positions.dim() == 1 && *first_position >= 0 && *first_position <= static_cast<int64_t>(INT32_MAX) - width) {
        MonotonicDsaTopKParams mp{scores.data_ptr<float>(),
                                  starts ? starts->data_ptr<int32_t>() : nullptr,
                                  ends ? ends->data_ptr<int32_t>() : nullptr,
                                  out_scores.data_ptr<float>(),
                                  out_positions.data_ptr<int32_t>(),
                                  scores.stride(0),
                                  static_cast<uint32_t>(width),
                                  static_cast<uint32_t>(topk),
                                  static_cast<int32_t>(*first_position)};
        launch_bounded_dsa_topk(mp, rows, width, stream);
    } else {
        launch_bounded_dsa_topk(p, rows, width, stream);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "Bounded selector launch failed");
}

struct PageRRDsaTopKParams {
    const float*   scores;
    const int32_t* query_positions;
    float*         selected_scores;
    int32_t*       selected_positions;
    uint64_t       owner_stride;
    uint32_t       owner_width, query_offset, query_rows, width, topk;
    uint32_t       page_shift, owner_shift, page_mask, owner_mask;
    int32_t        first_position;

    __device__ device::k31_range_topk::PageRRTopKProblem problem(uint32_t row) const {
        const uint32_t query    = query_offset + row;
        const int32_t  position = query < query_rows ? query_positions[query] : -1;
        const uint32_t length =
            position < first_position ? 0u : min(static_cast<uint32_t>(position - first_position) + 1u, width);
        const device::k31_range_topk::PageRRScoreInput input{
            scores + static_cast<uint64_t>(row) * owner_width,
            owner_stride,
            page_shift,
            owner_shift,
            page_mask,
            owner_mask,
            first_position,
        };
        return {input,
                nullptr,
                selected_scores + static_cast<uint64_t>(row) * topk,
                selected_positions + static_cast<uint64_t>(row) * topk,
                topk,
                length};
    }
};

void dsa_select_page_rr_candidates(torch::Tensor received,
                                   torch::Tensor query_positions,
                                   torch::Tensor out_scores,
                                   torch::Tensor out_positions,
                                   int64_t       topk,
                                   int64_t       shards,
                                   int64_t       shard_rank,
                                   int64_t       page,
                                   int64_t       start) {
    TORCH_CHECK(received.is_cuda() && received.scalar_type() == torch::kFloat32 && received.dim() == 2
                    && received.is_contiguous(),
                "FP32 CUDA owner-major score rows required");
    TORCH_CHECK(shards > 0 && shards <= 256 && (shards & (shards - 1)) == 0 && shard_rank >= 0 && shard_rank < shards,
                "Power-of-two PageRR shard geometry required");
    TORCH_CHECK(page >= 4 && page <= INT32_MAX && (page & (page - 1)) == 0 && start >= 0 && start % page == 0,
                "Whole, vector-aligned PageRR pages required");
    const int64_t owner_width = received.size(1);
    TORCH_CHECK(owner_width > 0 && owner_width % page == 0 && received.size(0) % shards == 0
                    && owner_width <= INT32_MAX / shards && start <= INT32_MAX / shards - owner_width,
                "Owner-major score width or position range does not fit PageRR");
    const int64_t rows = received.size(0) / shards;
    TORCH_CHECK(received.size(0) <= UINT32_MAX && (topk == 512 || topk == 1024 || topk == 2048),
                "Unsupported PageRR selector geometry");
    TORCH_CHECK(query_positions.dim() == 1 && query_positions.numel() <= received.size(0)
                    && query_positions.is_contiguous() && query_positions.device() == received.device()
                    && query_positions.scalar_type() == torch::kInt32,
                "Contiguous INT32 PageRR query positions required");
    TORCH_CHECK(out_scores.dim() == 2 && out_scores.size(0) == rows && out_scores.size(1) == topk
                    && out_scores.device() == received.device() && out_scores.is_contiguous()
                    && out_scores.scalar_type() == torch::kFloat32,
                "FP32 PageRR score output mismatch");
    TORCH_CHECK(out_positions.sizes() == out_scores.sizes() && out_positions.is_contiguous()
                    && out_positions.device() == received.device() && out_positions.scalar_type() == torch::kInt32,
                "INT32 PageRR position output mismatch");
    TORCH_CHECK(out_scores.storage().data_ptr().get() != received.storage().data_ptr().get()
                    && out_positions.storage().data_ptr().get() != query_positions.storage().data_ptr().get(),
                "PageRR outputs must not alias inputs");
    if (rows == 0)
        return;
    const c10::cuda::CUDAGuard guard(received.device());
    const PageRRDsaTopKParams  params{
        received.data_ptr<float>(),
        query_positions.data_ptr<int32_t>(),
        out_scores.data_ptr<float>(),
        out_positions.data_ptr<int32_t>(),
        static_cast<uint64_t>(rows * owner_width),
        static_cast<uint32_t>(owner_width),
        static_cast<uint32_t>(rows * shard_rank),
        static_cast<uint32_t>(query_positions.numel()),
        static_cast<uint32_t>(owner_width * shards),
        static_cast<uint32_t>(topk),
        static_cast<uint32_t>(__builtin_ctzll(page)),
        static_cast<uint32_t>(__builtin_ctzll(shards)),
        static_cast<uint32_t>(page - 1),
        static_cast<uint32_t>(shards - 1),
        static_cast<int32_t>(start * shards),
    };
    const auto stream = at::cuda::getCurrentCUDAStream(received.get_device());
    launch_bounded_dsa_topk(params, rows, owner_width * shards, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace torch_ext
