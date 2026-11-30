#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "rtp_llm/models_py/bindings/common/kernels/CopyTileKernel.h"
#include "rtp_llm/models_py/bindings/cuda/SplitKvCacheCopy.h"
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace rtp_llm {

namespace {

enum class HostCoverage {
    Invalid,
    Partial,
    Full,
};

struct CopyStreamRegistry {
    std::mutex                                                    mutex;
    std::unordered_map<int, std::weak_ptr<DeviceHostCopyStreams>> entries;
};

CopyStreamRegistry& copyStreamRegistry() {
    static CopyStreamRegistry registry;
    return registry;
}

cudaError_t copyCudaResult(const char* phase, cudaError_t result) {
    if (auto probe = no_block_copy_detail::cuda_result_for_test) {
        return static_cast<cudaError_t>(probe(phase, static_cast<int>(result)));
    }
    return result;
}

[[noreturn]] void failCopyStreams(int          device,
                                  const char*  direction,
                                  cudaStream_t stream,
                                  const char*  phase,
                                  size_t       tile_num,
                                  cudaError_t  error) noexcept {
    // This must not become a catchable ordinary copy error when core dumps are
    // disabled: unwinding could release buffers still accessed by the GPU.
    constexpr const char* message =
        "device-host copy completion unconfirmed phase=%s device=%d direction=%s stream=%p tiles=%zu "
        "error_code=%d error=%s\n";
    std::fprintf(stderr,
                 message,
                 phase,
                 device,
                 direction,
                 static_cast<void*>(stream),
                 tile_num,
                 static_cast<int>(error),
                 cudaGetErrorString(error));
    try {
        RTP_LLM_LOG_ERROR(message,
                          phase,
                          device,
                          direction,
                          static_cast<void*>(stream),
                          tile_num,
                          static_cast<int>(error),
                          cudaGetErrorString(error));
    } catch (...) {}
    std::fflush(stdout);
    std::fflush(stderr);
    std::abort();
}

#if CUDART_VERSION >= 12080
[[noreturn]] void failCopyStreams(const DeviceHostCopyExecutionContext& context,
                                  const char*                           phase,
                                  size_t                                tile_num,
                                  cudaError_t                           error) noexcept {
    failCopyStreams(context.deviceIndex(),
                    context.direction == DeviceHostCopyDirection::H2D ? "H2D" : "D2H",
                    reinterpret_cast<cudaStream_t>(context.stream()),
                    phase,
                    tile_num,
                    error);
}
#endif

class CudaDeviceHostCopyStreams final: public DeviceHostCopyStreams {
public:
    CudaDeviceHostCopyStreams(int device, cudaStream_t h2d, cudaStream_t d2h):
        DeviceHostCopyStreams(device, reinterpret_cast<uintptr_t>(h2d), reinterpret_cast<uintptr_t>(d2h)) {}

    uintptr_t recordStreamEvent(DeviceHostCopyDirection direction, int* error_code = nullptr) override {
        if (error_code != nullptr) {
            *error_code = 0;
        }
        const uintptr_t stream_handle = direction == DeviceHostCopyDirection::H2D ? h2d_stream : d2h_stream;
        if (stream_handle == 0) {
            return 0;
        }
        c10::cuda::CUDAGuard guard(device_index);
        cudaEvent_t          event = nullptr;
        {
            std::lock_guard<std::mutex> lock(event_mutex_);
            if (!free_events_.empty()) {
                event = free_events_.back();
                free_events_.pop_back();
            } else {
                const cudaError_t create_err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
                if (create_err != cudaSuccess) {
                    if (error_code != nullptr) {
                        *error_code = static_cast<int>(create_err);
                    }
                    return 0;
                }
                all_events_.push_back(event);
            }
        }
        const cudaError_t record_err = cudaEventRecord(event, reinterpret_cast<cudaStream_t>(stream_handle));
        if (record_err != cudaSuccess) {
            std::lock_guard<std::mutex> lock(event_mutex_);
            free_events_.push_back(event);
            if (error_code != nullptr) {
                *error_code = static_cast<int>(record_err);
            }
            return 0;
        }
        return reinterpret_cast<uintptr_t>(event);
    }

    int waitAndReleaseStreamEvent(uintptr_t event_handle) override {
        if (event_handle == 0) {
            return 0;
        }
        c10::cuda::CUDAGuard guard(device_index);
        auto                 event    = reinterpret_cast<cudaEvent_t>(event_handle);
        const cudaError_t    sync_err = cudaEventSynchronize(event);
        if (sync_err == cudaSuccess) {
            std::lock_guard<std::mutex> lock(event_mutex_);
            free_events_.push_back(event);
        }
        return static_cast<int>(sync_err);
    }

    ~CudaDeviceHostCopyStreams() override {
        try {
            c10::cuda::CUDAGuard     guard(device_index);
            std::vector<cudaEvent_t> events;
            {
                std::lock_guard<std::mutex> lock(event_mutex_);
                events.swap(all_events_);
                free_events_.clear();
            }
            for (auto event : events) {
                const auto error = cudaEventDestroy(event);
                if (error != cudaSuccess) {
                    RTP_LLM_LOG_WARNING("copy event destroy failed device=%d event=%p: %s",
                                        device_index,
                                        static_cast<void*>(event),
                                        cudaGetErrorString(error));
                }
            }
            for (auto handle : {h2d_stream, d2h_stream}) {
                const auto error = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(handle));
                if (error != cudaSuccess) {
                    RTP_LLM_LOG_WARNING("copy stream destroy failed device=%d stream=%p: %s",
                                        device_index,
                                        reinterpret_cast<void*>(handle),
                                        cudaGetErrorString(error));
                }
            }
        } catch (const std::exception& error) {
            RTP_LLM_LOG_WARNING("copy stream teardown failed device=%d: %s", device_index, error.what());
        }
    }

private:
    std::mutex               event_mutex_;
    std::vector<cudaEvent_t> free_events_;
    std::vector<cudaEvent_t> all_events_;
};

bool validCopyContext(const DeviceHostCopyExecutionContext& context,
                      int                                   device_index,
                      DeviceHostCopyDirection               direction) {
    return context.owner && context.deviceIndex() == device_index && context.direction == direction
           && context.stream() != 0;
}

HostCoverage checkHostCoverage(const StagedMemoryCopyParams& params) {
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(params.tiles.size());
    for (const auto& tile : params.tiles) {
        if (tile.bytes == 0) {
            continue;
        }
        if (tile.host_offset > params.host_bytes || tile.bytes > params.host_bytes - tile.host_offset) {
            return HostCoverage::Invalid;
        }
        ranges.emplace_back(tile.host_offset, tile.bytes);
    }
    std::sort(ranges.begin(), ranges.end());

    size_t covered = 0;
    bool   has_gap = false;
    for (const auto& [offset, bytes] : ranges) {
        if (bytes == 0 || offset < covered) {
            return HostCoverage::Invalid;
        }
        if (offset > covered) {
            has_gap = true;
        }
        covered = offset + bytes;
    }
    if (covered > params.host_bytes) {
        return HostCoverage::Invalid;
    }
    return (!has_gap && covered == params.host_bytes) ? HostCoverage::Full : HostCoverage::Partial;
}

bool checkHostSegments(const StagedMemoryCopyParams& params) {
    if (params.host_segments.empty()) {
        return params.host_base != nullptr && params.host_bytes > 0;
    }

    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(params.host_segments.size());
    for (const auto& segment : params.host_segments) {
        if (segment.host == nullptr || segment.bytes == 0) {
            return false;
        }
        if (segment.host_offset > params.host_bytes || segment.bytes > params.host_bytes - segment.host_offset) {
            return false;
        }
        ranges.emplace_back(segment.host_offset, segment.bytes);
    }
    std::sort(ranges.begin(), ranges.end());

    size_t covered = 0;
    for (const auto& [offset, bytes] : ranges) {
        if (offset < covered) {
            return false;
        }
        covered = offset + bytes;
    }
    return covered <= params.host_bytes;
}

cudaError_t copyHostSegments(const StagedMemoryCopyParams& params, void* device_staging, cudaStream_t stream) {
    const bool to_device = params.direction == StagedMemoryCopyDirection::H2D;
    const auto kind      = to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    if (params.host_segments.empty()) {
        return cudaMemcpyAsync(to_device ? device_staging : params.host_base,
                               to_device ? params.host_base : device_staging,
                               params.host_bytes,
                               kind,
                               stream);
    }
    for (const auto& segment : params.host_segments) {
        auto*      device = static_cast<char*>(device_staging) + segment.host_offset;
        const auto err    = cudaMemcpyAsync(
            to_device ? device : segment.host, to_device ? segment.host : device, segment.bytes, kind, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
}

void releaseDevicePointer(void*& ptr) {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

void releaseMetadataScratch(StagedMemoryCopyScratch& scratch) {
    releaseDevicePointer(scratch.device_tiles);
    scratch.meta_capacity = 0;
}

bool ensureStagedMemoryCopyScratch(StagedMemoryCopyScratch& scratch,
                                   int                      device_index,
                                   size_t                   host_bytes,
                                   size_t                   tile_num) {
    if (scratch.device_index >= 0 && scratch.device_index != device_index) {
        releaseStagedMemoryCopyScratch(scratch);
    }
    check_cuda_value(cudaSetDevice(device_index));
    scratch.device_index = device_index;

    if (scratch.device_capacity < host_bytes) {
        releaseDevicePointer(scratch.device_staging);
        auto err = cudaMalloc(&scratch.device_staging, host_bytes);
        if (err != cudaSuccess) {
            scratch.device_capacity = 0;
            RTP_LLM_LOG_WARNING("execStagedMemoryCopy failed to allocate device staging: %s", cudaGetErrorString(err));
            return false;
        }
        scratch.device_capacity = host_bytes;
    }

    if (scratch.meta_capacity < tile_num) {
        releaseMetadataScratch(scratch);
        auto err = cudaMalloc(&scratch.device_tiles, tile_num * sizeof(CopyTile));
        if (err != cudaSuccess) {
            releaseMetadataScratch(scratch);
            RTP_LLM_LOG_WARNING("execStagedMemoryCopy failed to allocate device metadata: %s", cudaGetErrorString(err));
            return false;
        }
        scratch.meta_capacity = tile_num;
    }
    return true;
}

}  // namespace

std::shared_ptr<DeviceHostCopyStreams> acquireDeviceHostCopyStreams(int device_index) {
    if (device_index < 0) {
        throw std::invalid_argument("invalid copy stream device");
    }
    auto&                       registry = copyStreamRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto&                       entry = registry.entries[device_index];
    if (auto existing = entry.lock()) {
        return existing;
    }
    c10::cuda::CUDAGuard guard(device_index);
    cudaStream_t         h2d = nullptr;
    cudaStream_t         d2h = nullptr;
    check_cuda_value(cudaStreamCreateWithFlags(&h2d, cudaStreamNonBlocking));
    try {
        check_cuda_value(cudaStreamCreateWithFlags(&d2h, cudaStreamNonBlocking));
        if (h2d == d2h || h2d == nullptr || d2h == nullptr) {
            throw std::runtime_error("copy direction streams are not distinct non-default streams");
        }
        auto pair = std::make_shared<CudaDeviceHostCopyStreams>(device_index, h2d, d2h);
        h2d       = nullptr;
        d2h       = nullptr;
        entry     = pair;
        RTP_LLM_LOG_INFO("copy streams initialized device=%d owner=%p h2d=%p d2h=%p",
                         device_index,
                         pair.get(),
                         reinterpret_cast<void*>(pair->h2d_stream),
                         reinterpret_cast<void*>(pair->d2h_stream));
        return pair;
    } catch (...) {
        if (d2h != nullptr) {
            cudaStreamDestroy(d2h);
        }
        if (h2d != nullptr) {
            cudaStreamDestroy(h2d);
        }
        throw;
    }
}

std::mutex& cudaBatchSubmitMutex(int device_index) {
    static std::mutex                                           registry_mutex;
    static std::unordered_map<int, std::unique_ptr<std::mutex>> mutexes;

    std::lock_guard<std::mutex> registry_lock(registry_mutex);
    auto&                       mutex = mutexes[device_index];
    if (!mutex) {
        mutex = std::make_unique<std::mutex>();
    }
    return *mutex;
}

void releaseStagedMemoryCopyScratch(StagedMemoryCopyScratch& scratch) {
    if (scratch.device_index >= 0) {
        (void)cudaSetDevice(scratch.device_index);
    }
    releaseDevicePointer(scratch.device_staging);
    releaseMetadataScratch(scratch);
    scratch.device_capacity = 0;
    scratch.device_index    = -1;
}

static void execNoBlockCopyImpl(const MultiCopyParams& params, const DeviceHostCopyExecutionContext* context) {
    RTP_LLM_CHECK_WITH_INFO(params.multi_src.size() == params.multi_dst.size(),
                            "multi_src.size(%zu) != multi_dst.size(%zu)",
                            params.multi_src.size(),
                            params.multi_dst.size());

    const bool has_cuda_tensor =
        !params.multi_dst.empty() && (params.multi_dst[0].is_cuda() || params.multi_src[0].is_cuda());
    const int copy_device =
        params.multi_dst.empty() ? getCopyDevice(-1, -1) : getCopyDevice(params.multi_dst[0], params.multi_src[0]);
    c10::cuda::CUDAGuard device_guard(copy_device);

    if (context != nullptr) {
        const auto direction = !params.multi_dst.empty() && params.multi_dst[0].is_cuda() ?
                                   DeviceHostCopyDirection::H2D :
                                   DeviceHostCopyDirection::D2H;
        if (!validCopyContext(*context, copy_device, direction) || params.split_kv_layer_num > 0) {
            throw std::invalid_argument("invalid explicit generic copy context");
        }
    }
    auto stream =
        context ? reinterpret_cast<cudaStream_t>(context->stream()) : getNoBlockCopyStream(copy_device).stream();

    bool      submitted    = false;
    bool      split_copy   = false;
    uintptr_t event_handle = 0;
    try {
        if (params.split_kv_layer_num > 0 && has_cuda_tensor) {
            // The split primitive can enqueue payload/metadata copies and stream-
            // ordered frees before it returns or throws; it does not drain itself.
            submitted = split_copy = true;
            if (splitKvMultiCopy(params.multi_src,
                                 params.multi_dst,
                                 params.split_kv_layer_num,
                                 static_cast<int64_t>(params.split_kv_cache_stride_bytes),
                                 static_cast<int64_t>(params.split_kv_scale_stride_bytes),
                                 stream)) {
                check_cuda_value(copyCudaResult("split_kv_submit", cudaSuccess));
                const auto completion = copyCudaResult("split_kv_completion", cudaStreamSynchronize(stream));
                if (completion != cudaSuccess) {
                    failCopyStreams(copy_device,
                                    params.multi_dst[0].is_cuda() ? "H2D" : "D2H",
                                    stream,
                                    "split_kv_completion",
                                    params.multi_src.size(),
                                    completion);
                }
                check_cuda_error();
                return;
            }
            // False only rejects shape/layout before any CUDA access.
            submitted = split_copy = false;
        }
        if (context != nullptr) {
            int record_error = 0;
            {
                std::unique_lock<std::mutex> submit_lock(cudaBatchSubmitMutex(copy_device));
                for (size_t i = 0; i < params.multi_src.size(); ++i) {
                    submitted = true;
                    check_cuda_value(copyCudaResult("generic_submit",
                                                    cudaMemcpyAsync(params.multi_dst[i].data_ptr(),
                                                                    params.multi_src[i].data_ptr(),
                                                                    params.multi_src[i].nbytes(),
                                                                    cudaMemcpyDefault,
                                                                    stream)));
                }
                if (submitted && context->owner) {
                    event_handle = context->owner->recordStreamEvent(context->direction, &record_error);
                }
            }
            if (event_handle != 0) {
                check_cuda_value(static_cast<cudaError_t>(context->owner->waitAndReleaseStreamEvent(event_handle)));
                event_handle = 0;
            } else {
                check_cuda_value(cudaStreamSynchronize(stream));
                if (record_error != 0) {
                    check_cuda_value(static_cast<cudaError_t>(record_error));
                }
            }
            if (Logger::getEngineLogger().isDebugMode()) {
                check_cuda_value(cudaGetLastError());
            }
        } else {
            for (size_t i = 0; i < params.multi_src.size(); ++i) {
                submitted = true;
                check_cuda_value(copyCudaResult("generic_submit",
                                                cudaMemcpyAsync(params.multi_dst[i].data_ptr(),
                                                                params.multi_src[i].data_ptr(),
                                                                params.multi_src[i].nbytes(),
                                                                cudaMemcpyDefault,
                                                                stream)));
            }
            check_cuda_value(cudaStreamSynchronize(stream));
            check_cuda_error();
        }
    } catch (...) {
        if (event_handle != 0 && context != nullptr && context->owner) {
            const auto sync_err = static_cast<cudaError_t>(context->owner->waitAndReleaseStreamEvent(event_handle));
            if (sync_err != cudaSuccess) {
                failCopyStreams(*context, "generic_exception_drain", params.multi_src.size(), sync_err);
            }
        } else if (submitted) {
            const char* phase       = split_copy ? "split_kv_exception_drain" : "generic_exception_drain";
            const auto  drain_error = copyCudaResult(phase, cudaStreamSynchronize(stream));
            if (drain_error != cudaSuccess) {
                if (context != nullptr) {
                    failCopyStreams(*context, phase, params.multi_src.size(), drain_error);
                } else {
                    failCopyStreams(copy_device,
                                    params.multi_dst[0].is_cuda() ? "H2D" : "D2H",
                                    stream,
                                    phase,
                                    params.multi_src.size(),
                                    drain_error);
                }
            }
        }
        throw;
    }
}

void execNoBlockCopy(const MultiCopyParams& params) {
    execNoBlockCopyImpl(params, nullptr);
}

void execNoBlockCopy(const MultiCopyParams& params, const DeviceHostCopyExecutionContext& context) {
    execNoBlockCopyImpl(params, &context);
}

BatchedMemoryCopyStatus execBatchedMemoryCopy(const BatchedMemoryCopyParams&        params,
                                              const DeviceHostCopyExecutionContext& context) {
    if (!validCopyContext(context, params.device_index, params.direction)) {
        return BatchedMemoryCopyStatus::EXECUTION_FAILED;
    }
    if (params.tiles.empty()) {
        return BatchedMemoryCopyStatus::SUCCESS;
    }
    if (params.device_index < 0) {
        RTP_LLM_LOG_WARNING("execBatchedMemoryCopy failed: invalid device_index=%d", params.device_index);
        return BatchedMemoryCopyStatus::EXECUTION_FAILED;
    }

#if CUDART_VERSION >= 12080
    constexpr int min_batch_driver_version = CUDART_VERSION >= 13000 ? 13000 : 12080;
    const int     driver_version           = getCudaVersion();
    if (driver_version < min_batch_driver_version) {
        static std::once_flag driver_warning_once;
        std::call_once(driver_warning_once, [driver_version, min_batch_driver_version] {
            RTP_LLM_LOG_WARNING(
                "execBatchedMemoryCopy unavailable: compile-time CUDART_VERSION=%d requires driver API version "
                ">=%d for its cudaMemcpyBatchAsync ABI, installed driver API version=%d; falling back to generic "
                "copy",
                CUDART_VERSION,
                min_batch_driver_version,
                driver_version);
        });
        return BatchedMemoryCopyStatus::NOT_SUPPORTED;
    }

    int        runtime_version       = 0;
    const auto runtime_version_error = cudaRuntimeGetVersion(&runtime_version);
    if (runtime_version_error != cudaSuccess) {
        RTP_LLM_LOG_WARNING("execBatchedMemoryCopy unavailable: compile-time CUDART_VERSION=%d, failed to query "
                            "runtime version (%s); cannot prove cudaMemcpyBatchAsync ABI compatibility",
                            CUDART_VERSION,
                            cudaGetErrorString(runtime_version_error));
        return BatchedMemoryCopyStatus::NOT_SUPPORTED;
    }
    if (runtime_version < 12080) {
        RTP_LLM_LOG_WARNING("execBatchedMemoryCopy unavailable: compile-time CUDART_VERSION=%d, runtime version=%d "
                            "predates cudaMemcpyBatchAsync; falling back to generic copy",
                            CUDART_VERSION,
                            runtime_version);
        return BatchedMemoryCopyStatus::NOT_SUPPORTED;
    }
    const bool compiled_with_cuda13_batch_abi = CUDART_VERSION >= 13000;
    const bool runtime_uses_cuda13_batch_abi  = runtime_version >= 13000;
    if (compiled_with_cuda13_batch_abi != runtime_uses_cuda13_batch_abi) {
        RTP_LLM_LOG_WARNING("execBatchedMemoryCopy unavailable: compile-time CUDART_VERSION=%d and runtime version=%d "
                            "use incompatible cudaMemcpyBatchAsync signatures; falling back to generic copy",
                            CUDART_VERSION,
                            runtime_version);
        return BatchedMemoryCopyStatus::NOT_SUPPORTED;
    }

    c10::cuda::CUDAGuard device_guard(params.device_index);
    auto                 stream = reinterpret_cast<cudaStream_t>(context.stream());

    const size_t             tile_num = params.tiles.size();
    std::vector<void*>       dsts;
    std::vector<const void*> srcs;
    std::vector<size_t>      sizes;
    dsts.reserve(tile_num);
    srcs.reserve(tile_num);
    sizes.reserve(tile_num);
    for (const auto& tile : params.tiles) {
        if (tile.dst == nullptr || tile.src == nullptr || tile.bytes == 0) {
            continue;
        }
        dsts.push_back(tile.dst);
        srcs.push_back(tile.src);
        sizes.push_back(tile.bytes);
    }
    if (dsts.empty()) {
        return BatchedMemoryCopyStatus::SUCCESS;
    }

    RTP_LLM_LOG_DEBUG("execBatchedMemoryCopy phase=submit device=%d stream=%p tiles=%zu",
                      params.device_index,
                      static_cast<void*>(stream),
                      dsts.size());

    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attr_idx     = 0;
    bool   buffer_safe  = true;
    uintptr_t event_handle = 0;
    try {
#if CUDART_VERSION < 13000
        std::vector<void*> mutable_srcs;
        mutable_srcs.reserve(srcs.size());
        for (auto* src : srcs) {
            mutable_srcs.push_back(const_cast<void*>(src));
        }
        size_t fail_idx = 0;
#endif
        // Share main's API-entry lock with 3D copies, releasing it before
        // diagnostics or waiting on the direction-specific copy stream.
        std::unique_lock<std::mutex> submit_lock(cudaBatchSubmitMutex(params.device_index));
        buffer_safe = false;
#if CUDART_VERSION >= 13000
        auto submit_error =
            cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attr_idx, 1, stream);
#else
        auto submit_error = cudaMemcpyBatchAsync(
            dsts.data(), mutable_srcs.data(), sizes.data(), dsts.size(), &attr, &attr_idx, 1, &fail_idx, stream);
#endif
        int record_error = 0;
        if (submit_error == cudaSuccess && context.owner) {
            event_handle = context.owner->recordStreamEvent(context.direction, &record_error);
        }
        submit_lock.unlock();
        submit_error = copyCudaResult("batch_submit", submit_error);
        if (submit_error != cudaSuccess) {
            RTP_LLM_LOG_WARNING("execBatchedMemoryCopy failed phase=submit device=%d stream=%p tiles=%zu error_code=%d "
                                "error=%s",
                                params.device_index,
                                static_cast<void*>(stream),
                                dsts.size(),
                                static_cast<int>(submit_error),
                                cudaGetErrorString(submit_error));
            const auto drain_error = copyCudaResult("batch_submit_drain", cudaStreamSynchronize(stream));
            if (drain_error != cudaSuccess) {
                failCopyStreams(context, "batch_submit_drain", dsts.size(), drain_error);
            }
            buffer_safe = true;
            return BatchedMemoryCopyStatus::EXECUTION_FAILED;
        }

        RTP_LLM_LOG_DEBUG("execBatchedMemoryCopy phase=submitted device=%d stream=%p tiles=%zu",
                          params.device_index,
                          static_cast<void*>(stream),
                          dsts.size());

        cudaError_t completion_error = cudaSuccess;
        if (event_handle != 0) {
            const uintptr_t handle = event_handle;
            event_handle           = 0;
            completion_error       = copyCudaResult(
                "batch_completion", static_cast<cudaError_t>(context.owner->waitAndReleaseStreamEvent(handle)));
        } else {
            completion_error = copyCudaResult("batch_completion", cudaStreamSynchronize(stream));
            if (completion_error == cudaSuccess && record_error != 0) {
                completion_error = copyCudaResult("batch_completion", static_cast<cudaError_t>(record_error));
            }
        }
        if (completion_error != cudaSuccess) {
            failCopyStreams(context, "batch_completion", dsts.size(), completion_error);
        }
        buffer_safe = true;
        RTP_LLM_LOG_DEBUG("execBatchedMemoryCopy phase=completed device=%d stream=%p tiles=%zu",
                          params.device_index,
                          static_cast<void*>(stream),
                          dsts.size());
        // cudaStreamSynchronize/event wait already reports deferred errors from
        // this batch. Do not call check_cuda_error() here: in DEBUG mode it performs
        // a device-wide synchronize and can wait on unrelated TP/NCCL work.
        if (Logger::getEngineLogger().isDebugMode()) {
            check_cuda_value(cudaGetLastError());
        }
        return BatchedMemoryCopyStatus::SUCCESS;
    } catch (...) {
        if (event_handle != 0 && context.owner) {
            const auto error = copyCudaResult(
                "batch_exception_drain",
                static_cast<cudaError_t>(context.owner->waitAndReleaseStreamEvent(event_handle)));
            if (error != cudaSuccess) {
                failCopyStreams(context, "batch_exception_drain", dsts.size(), error);
            }
        } else if (!buffer_safe) {
            const auto error = copyCudaResult("batch_exception_drain", cudaStreamSynchronize(stream));
            if (error != cudaSuccess)
                failCopyStreams(context, "batch_exception_drain", dsts.size(), error);
        }
        throw;
    }
#else
    RTP_LLM_LOG_DEBUG("execBatchedMemoryCopy unavailable: CUDART_VERSION=%d", CUDART_VERSION);
    return BatchedMemoryCopyStatus::NOT_SUPPORTED;
#endif
}

bool execStagedMemoryCopy(const StagedMemoryCopyParams& params, StagedMemoryCopyScratch* scratch) {
    if (params.tiles.empty()) {
        return true;
    }
    if (params.device_index < 0 || params.host_bytes == 0
        || (params.host_segments.empty() && params.host_base == nullptr)) {
        throw std::invalid_argument("invalid staged copy device, host pointer or byte count");
    }
    for (const auto& segment : params.host_segments) {
        if (segment.host == nullptr || segment.bytes == 0) {
            throw std::invalid_argument("invalid staged copy host segment pointer or byte count");
        }
    }
    for (const auto& tile : params.tiles) {
        if (tile.gpu == nullptr || tile.bytes == 0) {
            throw std::invalid_argument("invalid staged copy GPU pointer or byte count");
        }
    }
    if (!checkHostSegments(params)) {
        RTP_LLM_LOG_WARNING("execStagedMemoryCopy failed: device=%d host_base=%p host_bytes=%zu host_segments=%zu",
                            params.device_index,
                            params.host_base,
                            params.host_bytes,
                            params.host_segments.size());
        return false;
    }
    const auto host_coverage = checkHostCoverage(params);
    if (host_coverage == HostCoverage::Invalid) {
        RTP_LLM_LOG_WARNING("execStagedMemoryCopy failed: invalid/overlapping host coverage, tiles=%zu bytes=%zu",
                            params.tiles.size(),
                            params.host_bytes);
        return false;
    }

    std::vector<CopyTile> h_tiles;
    h_tiles.reserve(params.tiles.size());
    for (const auto& tile : params.tiles) {
        if (tile.host_offset > params.host_bytes || tile.bytes > params.host_bytes - tile.host_offset) {
            RTP_LLM_LOG_WARNING("execStagedMemoryCopy failed: tile out of host span, off=%zu bytes=%zu host=%zu",
                                tile.host_offset,
                                tile.bytes,
                                params.host_bytes);
            return false;
        }
        h_tiles.push_back({tile.gpu, tile.host_offset, tile.bytes});
    }
    if (h_tiles.empty()) {
        return true;
    }

    check_cuda_value(cudaSetDevice(params.device_index));
    auto stream = getNoBlockCopyStream(params.device_index).stream();

    StagedMemoryCopyScratch local_scratch;
    auto*                   work_scratch          = scratch != nullptr ? scratch : &local_scratch;
    auto                    cleanup_local_scratch = [&]() {
        if (scratch == nullptr) {
            releaseStagedMemoryCopyScratch(local_scratch);
        }
    };

    const size_t tile_num = h_tiles.size();
    if (!ensureStagedMemoryCopyScratch(*work_scratch, params.device_index, params.host_bytes, tile_num)) {
        cleanup_local_scratch();
        return false;
    }

    const auto drain = [&](const char* phase) noexcept {
        const auto completion_error = copyCudaResult(phase, cudaStreamSynchronize(stream));
        if (completion_error != cudaSuccess) {
            failCopyStreams(params.device_index,
                            params.direction == StagedMemoryCopyDirection::H2D ? "H2D" : "D2H",
                            stream,
                            phase,
                            tile_num,
                            completion_error);
        }
    };
    cudaError_t err = cudaSuccess;
    // From the first attempt onward, a failed API call may have submitted work.
    // Keep metadata and scratch alive until the same stream proves it drained.
    try {
        err = copyCudaResult("staged_metadata_submit",
                             cudaMemcpyAsync(work_scratch->device_tiles,
                                             h_tiles.data(),
                                             tile_num * sizeof(CopyTile),
                                             cudaMemcpyHostToDevice,
                                             stream));

        if (err == cudaSuccess && params.direction == StagedMemoryCopyDirection::H2D) {
            err = copyHostSegments(params, work_scratch->device_staging, stream);
            if (err == cudaSuccess) {
                err = launchCopyTiles(static_cast<const CopyTile*>(work_scratch->device_tiles),
                                      tile_num,
                                      work_scratch->device_staging,
                                      true,
                                      stream);
            }
        } else if (err == cudaSuccess) {
            err = launchCopyTiles(static_cast<const CopyTile*>(work_scratch->device_tiles),
                                  tile_num,
                                  work_scratch->device_staging,
                                  false,
                                  stream);
            if (err == cudaSuccess) {
                err = copyHostSegments(params, work_scratch->device_staging, stream);
            }
        }
        err = copyCudaResult("staged_payload_submit", err);
    } catch (...) {
        drain("staged_exception_drain");
        cleanup_local_scratch();
        throw;
    }
    drain("staged_completion");
    if (err != cudaSuccess) {
        RTP_LLM_LOG_WARNING("execStagedMemoryCopy failed: tiles=%zu bytes=%zu direction=%s error=%s",
                            tile_num,
                            params.host_bytes,
                            params.direction == StagedMemoryCopyDirection::H2D ? "H2D" : "D2H",
                            cudaGetErrorString(err));
        cleanup_local_scratch();
        return false;
    }
    cleanup_local_scratch();
    check_cuda_error();
    return true;
}

void warmupNoBlockCopy() {
    if (!warmupSplitKvCopyKernels(at::cuda::getCurrentCUDAStream().stream())) {
        RTP_LLM_LOG_WARNING("warmupSplitKvCopyKernels failed; split-KV copy may JIT on first use");
    }
}

}  // namespace rtp_llm
