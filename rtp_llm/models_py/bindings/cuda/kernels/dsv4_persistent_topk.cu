// Persistent TopK kernel for the DeepSeek-V4 sparse-attention indexer.
// Vendored from vLLM (csrc/topk.cu + csrc/persistent_topk.cuh).
// See dsv4_persistent_topk.h for contract.

#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_persistent_topk.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#ifndef USE_ROCM
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_persistent_topk.cuh"
#endif

namespace torch_ext {

namespace {

#ifndef USE_ROCM
class CaptureRelaxedGuard {
public:
    explicit CaptureRelaxedGuard(bool enabled): active_(enabled) {
        if (active_) {
            mode_ = cudaStreamCaptureModeRelaxed;
            cudaThreadExchangeStreamCaptureMode(&mode_);
        }
    }
    ~CaptureRelaxedGuard() {
        if (active_) {
            cudaThreadExchangeStreamCaptureMode(&mode_);
        }
    }

private:
    bool                  active_ = false;
    cudaStreamCaptureMode mode_   = cudaStreamCaptureModeGlobal;
};

int prepare_kernel_and_get_occupancy(int device, const void* kernel, size_t smem_size) {
    namespace P = vllm::persistent;
    static std::mutex                                          mu;
    static std::map<std::pair<int, const void*>, size_t>       max_smem_cache;
    static std::map<std::tuple<int, const void*, size_t>, int> occ_cache;
    std::lock_guard<std::mutex>                                lock(mu);

    const std::pair<int, const void*> dev_key{device, kernel};
    auto                              smem_it = max_smem_cache.find(dev_key);
    if (smem_it == max_smem_cache.end() || smem_it->second < smem_size) {
        cudaError_t err =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_size));
        TORCH_CHECK(err == cudaSuccess, "Failed to set smem: ", cudaGetErrorString(err));
        max_smem_cache[dev_key] = smem_size;
    }

    const std::tuple<int, const void*, size_t> occ_key{device, kernel, smem_size};
    auto                                       occ_it = occ_cache.find(occ_key);
    if (occ_it != occ_cache.end()) {
        return occ_it->second;
    }

    int         occupancy = 1;
    cudaError_t occ_err =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, P::kThreadsPerBlock, smem_size);
    TORCH_CHECK(occ_err == cudaSuccess, "persistent_topk occupancy query failed: ", cudaGetErrorString(occ_err));
    occupancy = std::max(occupancy, 1);
    occ_cache.emplace(occ_key, occupancy);
    return occupancy;
}

struct DeviceRadixState {
    std::mutex                                    mu;
    std::atomic<vllm::persistent::RadixRowState*> ptr{nullptr};
    std::atomic<size_t>                           capacity_groups{0};
    // Never cudaFree buffers that may have been captured into a live CUDA Graph;
    // preallocating to the device's max resident persistent groups keeps this
    // grow-only list empty in normal operation.
    std::vector<void*> retired_ptrs;
};

DeviceRadixState& get_device_radix_state(int device) {
    constexpr int                                     kFastDevices = 64;
    static std::array<DeviceRadixState, kFastDevices> fast_states;
    if (device >= 0 && device < kFastDevices) {
        return fast_states[static_cast<size_t>(device)];
    }
    static std::mutex                                       map_mu;
    static std::map<int, std::unique_ptr<DeviceRadixState>> overflow_states;
    std::lock_guard<std::mutex>                             lock(map_mu);
    auto&                                                   slot = overflow_states[device];
    if (!slot) {
        slot = std::make_unique<DeviceRadixState>();
    }
    return *slot;
}

vllm::persistent::RadixRowState*
get_radix_row_states(int device, size_t needed_groups, size_t min_prealloc_groups, cudaStream_t stream) {
    namespace P   = vllm::persistent;
    needed_groups = std::max<size_t>(needed_groups, 1);

    DeviceRadixState& st = get_device_radix_state(device);

    // Lock-free hot path: zero sync, zero CUDA API calls once initialized.
    if (st.capacity_groups.load(std::memory_order_acquire) >= needed_groups) {
        if (P::RadixRowState* existing = st.ptr.load(std::memory_order_acquire); existing != nullptr) {
            return existing;
        }
    }

    std::lock_guard<std::mutex> lock(st.mu);
    P::RadixRowState*           cur_ptr = st.ptr.load(std::memory_order_relaxed);
    if (cur_ptr != nullptr && st.capacity_groups.load(std::memory_order_relaxed) >= needed_groups) {
        return cur_ptr;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t             cap_err    = cudaStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(cap_err == cudaSuccess, "cudaStreamIsCapturing failed: ", cudaGetErrorString(cap_err));
    CaptureRelaxedGuard guard(cap_status != cudaStreamCaptureStatusNone);

    const size_t target_groups = std::max(needed_groups, min_prealloc_groups);
    const size_t target_bytes  = target_groups * sizeof(P::RadixRowState);

    void*       new_raw_ptr = nullptr;
    cudaError_t alloc_err   = cudaMalloc(&new_raw_ptr, target_bytes);
    TORCH_CHECK(alloc_err == cudaSuccess, "radix state allocation failed: ", cudaGetErrorString(alloc_err));

    struct InitResources {
        void*        mem    = nullptr;
        cudaStream_t stream = nullptr;
        bool         keep   = false;
        ~InitResources() {
            if (stream != nullptr) {
                cudaStreamDestroy(stream);
            }
            if (!keep && mem != nullptr) {
                cudaFree(mem);
            }
        }
    } init_res{new_raw_ptr, nullptr, false};

    cudaError_t s_err = cudaStreamCreateWithFlags(&init_res.stream, cudaStreamNonBlocking);
    TORCH_CHECK(s_err == cudaSuccess, "radix init stream creation failed: ", cudaGetErrorString(s_err));
    cudaError_t mz_err = cudaMemsetAsync(new_raw_ptr, 0, target_bytes, init_res.stream);
    TORCH_CHECK(mz_err == cudaSuccess, "radix state pre-zero failed: ", cudaGetErrorString(mz_err));
    cudaError_t sync_err = cudaStreamSynchronize(init_res.stream);
    TORCH_CHECK(sync_err == cudaSuccess, "radix state sync failed: ", cudaGetErrorString(sync_err));

    init_res.keep = true;
    if (cur_ptr != nullptr) {
        // Retain superseded buffer for process lifetime so previously captured
        // CUDA Graphs referencing it never experience GPU Use-After-Free.
        st.retired_ptrs.push_back(cur_ptr);
    }

    auto* new_ptr = reinterpret_cast<P::RadixRowState*>(new_raw_ptr);
    st.ptr.store(new_ptr, std::memory_order_release);
    st.capacity_groups.store(target_groups, std::memory_order_release);
    return new_ptr;
}

template<int TopK>
void launch_persistent_topk(const torch::Tensor& logits,
                            const torch::Tensor& lengths,
                            torch::Tensor&       output,
                            torch::Tensor&       workspace,
                            int64_t              max_seq_len) {
    namespace P = vllm::persistent;

    const int64_t  num_rows = logits.size(0);
    const int64_t  stride   = logits.stride(0);
    const uint32_t chunk_bound =
        static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>(max_seq_len, 1), std::max<int64_t>(stride, 1)));

    const int             device             = logits.get_device();
    cudaStream_t          stream             = at::cuda::getCurrentCUDAStream(device);
    const cudaDeviceProp* prop               = at::cuda::getDeviceProperties(device);
    const int             num_sms            = prop->multiProcessorCount;
    const int             max_smem_per_block = static_cast<int>(prop->sharedMemPerBlockOptin);

    auto run_filtered_topk = [&](const char* err_prefix) {
        cudaError_t status = vllm::FilteredTopKRaggedTransform<float, int32_t, TopK>(logits.data_ptr<float>(),
                                                                                     output.data_ptr<int32_t>(),
                                                                                     lengths.data_ptr<int32_t>(),
                                                                                     static_cast<uint32_t>(num_rows),
                                                                                     static_cast<uint32_t>(TopK),
                                                                                     static_cast<uint32_t>(stride),
                                                                                     stream);
        TORCH_CHECK(status == cudaSuccess, err_prefix, cudaGetErrorString(status));
    };

    auto make_params = [&](uint32_t chunk_size, P::RadixRowState* row_states, uint32_t ctas_per_group) {
        return P::PersistentTopKParams{
            logits.data_ptr<float>(),
            output.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(),
            row_states,
            static_cast<uint32_t>(num_rows),
            static_cast<uint32_t>(stride),
            static_cast<uint32_t>(TopK),
            chunk_size,
            ctas_per_group,
            chunk_bound,
        };
    };

    if (num_rows > 32 && max_smem_per_block >= 128 * 1024) {
        run_filtered_topk("FilteredTopK failed: ");
    } else if (chunk_bound > P::RADIX_THRESHOLD) {
        const int effective_max_smem = (num_rows <= 4) ?
                                           std::min(max_smem_per_block, static_cast<int>(P::kSmemMedium)) :
                                       (num_rows <= 8) ? std::min(max_smem_per_block, 48 * 1024) :
                                                         max_smem_per_block;

        const size_t    available_for_ordered = static_cast<size_t>(effective_max_smem) - P::kFixedSmemLarge;
        const uintptr_t logits_addr           = reinterpret_cast<uintptr_t>(logits.data_ptr<float>());
        const uint32_t  vec_size              = ((stride % 4 == 0) && ((logits_addr & 15) == 0)) ? 4u :
                                                ((stride % 2 == 0) && ((logits_addr & 7) == 0))  ? 2u :
                                                                                                   1u;

        uint32_t max_chunk_elements =
            (static_cast<uint32_t>(available_for_ordered / sizeof(uint32_t)) / vec_size) * vec_size;
        max_chunk_elements = std::max(max_chunk_elements, vec_size * static_cast<uint32_t>(P::kThreadsPerBlock));

        const uint32_t ctas_per_group = (chunk_bound + max_chunk_elements - 1) / max_chunk_elements;
        uint32_t       chunk_size     = (chunk_bound + ctas_per_group - 1) / ctas_per_group;
        chunk_size             = std::min(((chunk_size + vec_size - 1) / vec_size) * vec_size, max_chunk_elements);
        const size_t smem_size = std::max(P::kFixedSmemLarge + chunk_size * sizeof(uint32_t), P::kSmemMedium);

        const void* kernel_ptr = (vec_size == 4u) ? reinterpret_cast<const void*>(&P::persistent_topk_kernel<TopK, 4>) :
                                 (vec_size == 2u) ? reinterpret_cast<const void*>(&P::persistent_topk_kernel<TopK, 2>) :
                                                    reinterpret_cast<const void*>(&P::persistent_topk_kernel<TopK, 1>);
        const int   occupancy  = prepare_kernel_and_get_occupancy(device, kernel_ptr, smem_size);
        const uint32_t hw_resident_cap = static_cast<uint32_t>(num_sms) * static_cast<uint32_t>(occupancy);
        uint32_t       max_resident    = hw_resident_cap;
        const uint32_t headroom        = (occupancy > 1) ? static_cast<uint32_t>(num_sms) : 1u;
        if (max_resident >= headroom + ctas_per_group) {
            max_resident -= headroom;
        }
        const uint32_t num_groups =
            std::max(1u, std::min(max_resident / ctas_per_group, static_cast<uint32_t>(num_rows)));
        const uint32_t total_ctas = num_groups * ctas_per_group;

        if (total_ctas > hw_resident_cap) {
            TORCH_CHECK(max_smem_per_block >= 128 * 1024,
                        "persistent_topk would oversubscribe and FilteredTopK fallback requires >=128KB smem (have ",
                        max_smem_per_block,
                        ", total_ctas=",
                        total_ctas,
                        " > ",
                        hw_resident_cap,
                        ", TopK=",
                        TopK,
                        ", vec_size=",
                        vec_size,
                        ", ctas_per_group=",
                        ctas_per_group,
                        ", smem=",
                        smem_size,
                        ").");
            run_filtered_topk("FilteredTopK fallback failed: ");
            return;
        }

        const size_t state_bytes = num_groups * sizeof(P::RadixRowState);
        const size_t workspace_bytes =
            static_cast<size_t>(workspace.numel()) * static_cast<size_t>(workspace.element_size());
        TORCH_CHECK(
            workspace_bytes >= state_bytes, "workspace too small, need ", state_bytes, " bytes, got ", workspace_bytes);

        const size_t max_blocks_per_sm =
            static_cast<size_t>(std::max(1, prop->maxThreadsPerMultiProcessor / P::kThreadsPerBlock));
        const size_t min_prealloc_groups =
            std::max<size_t>(hw_resident_cap, static_cast<size_t>(std::max(1, num_sms)) * max_blocks_per_sm);

        P::PersistentTopKParams params = make_params(
            chunk_size, get_radix_row_states(device, num_groups, min_prealloc_groups, stream), ctas_per_group);
        void*       kargs[] = {&params};
        cudaError_t lerr =
            cudaLaunchKernel(kernel_ptr, dim3(total_ctas), dim3(P::kThreadsPerBlock), kargs, smem_size, stream);
        TORCH_CHECK(lerr == cudaSuccess, "persistent_topk failed: ", cudaGetErrorString(lerr));
        return;
    } else {
        // Non-cooperative path: every row fits within RADIX_THRESHOLD, so only
        // histogram_2048_topk runs (1 CTA/group, kSmemMedium) and row_states is unused.
        TORCH_CHECK(max_smem_per_block >= static_cast<int>(P::kSmemMedium),
                    "persistent_topk requires >= ",
                    P::kSmemMedium,
                    " bytes smem per block (have ",
                    max_smem_per_block,
                    ")");
        auto      kernel = &P::persistent_topk_kernel<TopK, 1>;
        const int occupancy =
            prepare_kernel_and_get_occupancy(device, reinterpret_cast<const void*>(kernel), P::kSmemMedium);
        const uint32_t hw_resident_cap = static_cast<uint32_t>(num_sms) * static_cast<uint32_t>(occupancy);
        const uint32_t num_groups      = std::max(1u, std::min(hw_resident_cap, static_cast<uint32_t>(num_rows)));

        kernel<<<num_groups, P::kThreadsPerBlock, P::kSmemMedium, stream>>>(make_params(chunk_bound, nullptr, 1));
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "persistent_topk failed: ", cudaGetErrorString(err));
}
#endif

}  // namespace

void dsv4_persistent_topk(const torch::Tensor& logits,
                          const torch::Tensor& lengths,
                          torch::Tensor&       output,
                          torch::Tensor&       workspace,
                          int64_t              k,
                          int64_t              max_seq_len) {
#ifndef USE_ROCM
    const auto dev = logits.device();
    TORCH_CHECK(logits.is_cuda() && lengths.is_cuda() && output.is_cuda() && workspace.is_cuda()
                    && lengths.device() == dev && output.device() == dev && workspace.device() == dev,
                "logits, lengths, output, and workspace must be on the same CUDA device");
    at::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(
        logits.dtype() == torch::kFloat32 && lengths.dtype() == torch::kInt32 && output.dtype() == torch::kInt32
            && workspace.dtype() == torch::kUInt8,
        "invalid dtypes for dsv4_persistent_topk (expected float32 logits, int32 lengths/output, uint8 workspace)");
    TORCH_CHECK(workspace.dim() >= 1, "workspace must have at least 1 dimension");
    TORCH_CHECK(logits.dim() == 2 && (lengths.dim() == 1 || lengths.dim() == 2) && lengths.is_contiguous()
                    && logits.stride(1) == 1 && logits.size(1) >= 0 && logits.stride(0) >= logits.size(1)
                    && output.dim() == 2 && output.is_contiguous(),
                "invalid tensor shapes or strides for dsv4_persistent_topk");

    const int64_t num_rows = logits.size(0);
    TORCH_CHECK(num_rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())
                    && logits.stride(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "logits dimensions exceed uint32_t limits");
    TORCH_CHECK(lengths.numel() == num_rows && output.size(0) == num_rows && output.size(1) == k,
                "lengths/output size mismatch");
    TORCH_CHECK(
        k == 512 || k == 1024 || k == 2048, "dsv4_persistent_topk supports k=512, k=1024, or k=2048, got k=", k);
    if (num_rows == 0) {
        return;
    }

    if (k == 512) {
        launch_persistent_topk<512>(logits, lengths, output, workspace, max_seq_len);
    } else if (k == 1024) {
        launch_persistent_topk<1024>(logits, lengths, output, workspace, max_seq_len);
    } else {
        launch_persistent_topk<2048>(logits, lengths, output, workspace, max_seq_len);
    }
#else
    TORCH_CHECK(false, "dsv4_persistent_topk is not supported on ROCm");
#endif
}

}  // namespace torch_ext
