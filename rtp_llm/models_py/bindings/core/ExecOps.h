#pragma once

#include "rtp_llm/models_py/bindings/core/OpData.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/StageLayerRange.h"
#include "rtp_llm/models_py/bindings/common/kernels/fuse_copy_util.h"

#include <memory>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <vector>

#if USING_ROCM
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#endif

namespace torch_ext {
struct LayerKVCache;
struct PyCacheStoreInputs;
}  // namespace torch_ext

namespace rtp_llm {

class CacheConfig;
struct CacheTopology;
class CacheStore;

using CacheStoreCompletionCallback  = std::function<void(std::exception_ptr)>;
using CacheStoreCompletionRegistrar = std::function<CacheStoreCompletionCallback(
    const std::vector<int64_t>&, const std::vector<int32_t>&, const std::string&)>;

// ===================================================================
// Runtime lifecycle
// ===================================================================

// Perform one-time runtime init: cudaSetDevice, global flags, etc.
void initRuntime(size_t device_id);

bool isRuntimeInitialized();

int64_t getDeviceId();

// ===================================================================
// Sync / error-check
// ===================================================================

void runtimeSyncAndCheck();
void cudaSyncAndCheck();
void cudaCheckLastError();

// ===================================================================
// CUDA graph forward phase flags
// ===================================================================

void pushCudaGraphWarmupForwardFlag();
void popCudaGraphWarmupForwardFlag();
bool cudaGraphWarmupForwardEnabled();

// ===================================================================
// Profiling
// ===================================================================

void cudaProfilerBegin();
void cudaProfilerEnd();

// ===================================================================
// Status queries
// ===================================================================

torch::Device getTorchCudaDevice();
ExecStatus    getGpuExecStatus();

// ===================================================================
// Copy ops
// ===================================================================

void runtimeCopy(const CopyParams& params);
void runtimeBatchCopy(const BatchCopyParams& params);
void runtimeMaskLogits(torch::Tensor& logits, const torch::Tensor& mask);
// Internal processor contract: logits are [columns] or [rows, columns], with
// unit vocabulary stride and non-overlapping rows; 0 < vocab_size <= columns.
// packed_allow_mask is int32 [mask_rows, words], with mask_rows > 0,
// words >= ceil(vocab_size / 32), and non-overlapping, word-contiguous rows.
// Optional row_indices is contiguous int32 [mask_rows]; absent means identity.
// CUDA metadata shares logits' device, and dimensions/strides fit int32.
// Optional CUDA-only dense_to_packed is contiguous int32 [dense_rows]: row_indices
// addresses dense rows, then this map selects logits rows; -1 means omitted.
// Without dense_to_packed, row_indices directly addresses logits rows.
void runtimeApplyPackedMaskLogits(const torch::Tensor& logits,
                                  const torch::Tensor& packed_allow_mask,
                                  const torch::Tensor& row_indices,
                                  size_t               vocab_size,
                                  const torch::Tensor& dense_to_packed = {});
void runtimeApplyPackedMaskLogits(const torch::Tensor& logits,
                                  const torch::Tensor& packed_allow_mask,
                                  size_t               vocab_size);

void execNoBlockCopy(const CopyParams& params);
void execBatchCopy(const BatchCopyParams& params);
void execMultiMergeCopy(const MultiMergeCopyParams& params);

void fusedCopy(const FusedD2DCopyParams& params);
void fusedStridedCopy(const FusedStridedCopyParams& params);

// ===================================================================
// Sample ops
// ===================================================================

GreedyOutput     execSampleGreedy(const GreedyParams& params);
torch::Tensor    execSampleFromProbs(const torch::Tensor& probabilities);
BeamSearchOutput execSampleBeamSearch(BeamSearchParams params);
void             execRejectionSampling(const RejectionSamplingParams& params);
// CUDA finalizes every output element, including forced rows and zero padding.
// Other backends retain the caller's eager finalization.
bool execRejectionSamplingSupportsFinalize();
// Expand each request's history and draft tokens to all of its verify rows.
// history: int32 [B, width]; draft: int32 [B, gamma]; base_lengths: int64 [B].
// output: int32 [B, rows, width]. All tensors are contiguous on the same device,
// and each base length plus gamma fits in width. Uses the current device stream.
// CUDA zeroes columns after the draft; the Torch fallback retains history padding.
void invokeMtpSpecSamplerTokenMatrix(const torch::Tensor& history,
                                     const torch::Tensor& draft,
                                     const torch::Tensor& base_lengths,
                                     torch::Tensor&       output,
                                     int64_t              gamma);

void execMarkovSoftmaxStep(const MarkovSoftmaxStepParams& params);
// Softmax-free DSpARK draft step for all-greedy batches: returns int32 [B]
// first-argmax tokens of (logits + markov_bias) / temperature. The caller
// publishes them as a point mass (token_ids_are_point_mass).
torch::Tensor execMarkovArgmaxStep(const MarkovArgmaxStepParams& params);
void          execMappingDraft2Target(const MappingDraft2TargetParams& params);

// ===================================================================
// Communication ops (backed by c10d ProcessGroup)
// ===================================================================

void execBroadcast(const BroadcastParams& params);
// CPU-only UDS broadcast for small per-step tensors, avoiding NCCL cuda sync
// when intra-node TP is initialized. Otherwise falls back to execBroadcast.
// All ranks must call with identical tensor counts and byte sizes.
void            execBroadcastCpu(const BroadcastParams& params);
bool            isCpuTpBroadcasterInitialized();
AllReduceOutput execAllReduce(const AllReduceParams& params);
void            execAllGather(const AllGatherParams& params);
void            execSyncCommunication(bool timeout = true);
void            execSyncCommunication(ParallelMode mode, bool timeout = true);

class P2PWork {
public:
    virtual ~P2PWork() = default;

    /**
     * 1. CPU blocks until the local transfer completes.
     * 2. CUDA enqueues a completion wait on the tensor device's current stream and may return before the GPU transfer
     * completes.
     */
    virtual void wait() = 0;

    /** Query the reported completion state without blocking; completion does not guarantee success.
     * Depending on the backend, completion may only become observable after wait(). */
    virtual bool isCompleted() = 0;
};

/** The group name identifies one ProcessGroup in the registered Python callbacks. */
std::unique_ptr<P2PWork> execISend(const torch::Tensor& tensor, int64_t global_peer, const std::string& group_name);
std::unique_ptr<P2PWork> execIRecv(torch::Tensor& tensor, int64_t global_peer, const std::string& group_name);

// ===================================================================
// Events
// ===================================================================

std::shared_ptr<torch::Event> runtimeCreateEvent();
// Null only on host wrapper allocation failure; stream lookup and record still throw.
std::shared_ptr<torch::Event> runtimeTryCreateEvent();

namespace detail {
template<typename Allocate, typename Record>
std::shared_ptr<torch::Event> tryCreateRecordedEvent(Allocate allocate, Record record) {
    std::shared_ptr<torch::Event> event;
    try {
        event = allocate();
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
    record(*event);
    return event;
}
}  // namespace detail

// ===================================================================
// CacheStore
// ===================================================================

void runtimeWriteCacheStore(const torch_ext::PyCacheStoreInputs& cache_store_inputs,
                            const torch_ext::LayerKVCache&       layer_kv,
                            const CacheTopology&                 cache_topology,
                            size_t                               base_seq_size_per_block,
                            std::shared_ptr<CacheStore>          cache_store,
                            size_t                               cache_model_id,
                            int                                  cp_rank,
                            int                                  cp_size,
                            std::shared_ptr<torch::Event>        pre_created_event,
                            CacheStoreCompletionRegistrar        register_store_completion = nullptr,
                            std::optional<uint32_t>              cache_key_layer_id        = std::nullopt,
                            std::optional<bool>                  group_transfer_policy     = std::nullopt,
                            std::optional<LayerRange>            backed_module_layers      = std::nullopt);

// ===================================================================
// Static ops (weight preprocessing)
// ===================================================================

torch::Tensor preprocessWeightScale(torch::Tensor weight, torch::Tensor scale);

}  // namespace rtp_llm
