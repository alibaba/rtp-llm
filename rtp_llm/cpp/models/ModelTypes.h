#pragma once

#include "rtp_llm/models_py/bindings/core/OpData.h"
#include "rtp_llm/cpp/models/models_weight/Weights.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/cpp/cache/BufferTypes.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/utils/ServingDeviceHealth.h"
#include "rtp_llm/cpp/cuda_graph/dspark_cuda_graph_budget.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/models_py/bindings/core/TensorHolder.h"
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace kmonitor {
class MetricsReporter;
}

namespace rtp_llm {

class KVCacheManager;  // Forward declaration

/** Model-level container for stage-boundary tensors, independent of PP transport. */
struct PPIntermediateTensors {
    std::map<std::string, torch::Tensor> tensors;
};

struct GptModelDescription {
    rtp_llm::AttentionConfigs attention_conf;
    rtp_llm::FfnConfigs       ffn_conf;
    rtp_llm::NormType         norm_type;
    DataType                  data_type;
    rtp_llm::QScheme          act_qscheme              = rtp_llm::QScheme::NoQuantize;
    const DataType            compute_type             = rtp_llm::DataType::TYPE_INVALID;
    double                    layernorm_eps            = 1e-5;
    size_t                    vocab_size               = 0;
    size_t                    output_vocab_size        = 0;
    size_t                    output_vocab_padded_size = 0;
    bool                      post_layernorm           = false;
    double                    input_embedding_scalar   = 1;
    double                    residual_scalar          = 1;
    bool                      reverse_e_h_norm         = false;
    // Runtime MoE strategy selected by server configuration. Keep it with the
    // description produced by Executor::genModelDescription so every model
    // construction path receives the same fail-closed eligibility inputs.
    MoeConfig moe_runtime_config;
    bool      uses_glm5_buckets = false;
};

enum class MtpIndexerRole : int32_t {
    NORMAL = 0,
    SEED   = 1,
    REUSE  = 2,
};

struct GptModelInitParams {
    const rtp_llm::Weights                       weights;
    const GptModelDescription                    description;
    const std::optional<GroupedCacheLayerLayout> kv_cache_layer_layout;
    size_t                                       model_id = 0;
    ParallelismConfig                            parallelism_config;
    HWKernelConfig                               hw_kernel_config;
    ProfilingDebugLoggingConfig                  profile_debug_logging_config;
    RuntimeConfig                                runtime_config;
    ConcurrencyConfig                            concurrency_config;
    SpeculativeExecutionConfig                   sp_config;
    int64_t                                      max_seq_len = 0;
    int64_t                                      hidden_size = 0;
    std::shared_ptr<KVCacheManager>              cache_manager;
    // nullopt selects the main-model cache config; otherwise selects this MTP module config.
    std::optional<int> mtp_cache_config_index;
    // Hyper-connection residual multiplier for the MTP input hidden width.
    int64_t                                    hc_mult = 1;
    std::shared_ptr<kmonitor::MetricsReporter> metrics_reporter;
    // Final CUDA-graph kernel block-table width. Executors compute it from
    // the published model topology, actual reserve, and fake caller bounds.
    int64_t kernel_block_table_width = 0;

    std::vector<int64_t>    hidden_state_capture_layer_ids;
    HiddenStateCaptureDtype hidden_state_capture_dtype = HiddenStateCaptureDtype::BF16;
    int64_t                 hidden_state_capture_max_inflight_samples = 64;
    int64_t                 hidden_state_capture_max_inflight_bytes   = 1073741824;
    int64_t                 hidden_state_capture_max_inflight_tokens  = 131072;
    int64_t                 hidden_state_capture_max_pending_batches  = 8;
    int64_t                 hidden_state_capture_poll_interval_ms     = 1000;

    // Warmup wrappers borrow the Python model later used by the real executor.
    bool owns_py_model = true;
    // Set uniformly on all ranks constructing the temporary accuracy-check executor.
    bool accuracy_check_mode = false;
    EPLBConfig              eplb_config;
    QuantAlgo               quant_algo;
};

enum GptModelInputIndex : size_t {
    comboTokens,
    inputLengths,
    sequenceLengths,
    prefixLengths,
    cacheStorePublishStartTokens,
    p2pFinalPrefill,
    maxKernelBlocksPerBatch,
    maxBlocksPerBatch,
    cacheKeysWidth,
    kvCacheGroupNum,
    kvCacheLayerToGroupLen,
    kvCacheGroupTypesLen,
    kvCacheUpdateCopyNum,
    lmOutputIndexes,
    comboPositionIds,
    textTokensMask,
    mmFeaturesLocs,
    mmFeaturesNum,   // number of mm features
    mmFeaturesSize,  // hidden_size of mm features
    mmFeaturesDtype,
    mmHasExtraInput,    // number of extra-input tensors (model-specific, e.g. deepstack)
    mmExtraInputDtype,  // dtype of extra-input elements
    needAllLogits,
    needAllHiddenStates,
    mtpHiddenStates,
    mtpHiddenStatesDtype,
    skipRun,
    gptModelRequestLength,  // length of request id & pd_separation
    isFakeStream,
    linearReplayBatch,
    linearReplayGroups,
    // last_hidden_states can have a different row count from combo_tokens for
    // DSpARK prefill seeding, so transmit its leading dimension explicitly.
    mtpHiddenStatesRows,
    // Root-owned scalar execution contract. Tensor shapes alone are not
    // enough to choose the same model path on every TP rank (for example,
    // target-verify selects a different CUDA graph/linear-attention mode).
    modelControlFlags,
    kvBlockStrideBytes,
    kvScaleStrideBytes,
    seqSizePerBlock,
    kernelSeqSizePerBlock,
    // Exact per-tensor placement bitmap from root.  Every tensor collected by
    // tpSyncModelInputs has a bit so non-root ranks choose the same CPU/UDS or
    // CUDA/NCCL lane as rank 0.
    tensorDeviceMap,
    // Preserve the root-side KV block-table layout across TP sync. Legacy
    // models use [batch, blocks], while grouped-cache models use
    // [group, batch, blocks].
    kvCacheKernelBlockIdRank,
    kvCacheBlockIdRank,
    requestDeadlineMsLength,
    // Root-owned execution flags used by target-prefill and hidden-state capture.
    // Keep these at the end so existing shape-hint indices remain unchanged.
    skipLmHead,
    captureHiddenStates,
    mmFeaturesSpans,
    engramTokenWindowRows,
    engramTokenWindowWidth,
    kvCacheCopyTokenLengths,
    recordExecutionId,
    p2pDeadlineSourceTimeMs,
    gptModelInputLength,
};

// Wire format of the first tpSync stage. int64, because a DSpARK long-prefill
// last_hidden_states easily exceeds what int32 can carry (256K tokens *
// 12288 = 3.2G elements).
using GptModelInputShapeHints = std::array<int64_t, GptModelInputIndex::gptModelInputLength>;

// CPU/CUDA placement bits for tensors whose device may vary during TP broadcast.
// Missing bits can make ranks choose different transports and deadlock TP.
enum GptModelInputDeviceBit : uint32_t {
    kDeviceBitComboTokens         = 1u << 0,
    kDeviceBitInputLengths        = 1u << 1,
    kDeviceBitSequenceLengths     = 1u << 2,
    kDeviceBitPrefixLengths       = 1u << 3,
    kDeviceBitKernelBlockId       = 1u << 4,
    kDeviceBitBlockId             = 1u << 5,
    kDeviceBitCacheGroupTypes     = 1u << 6,
    kDeviceBitCacheKeys           = 1u << 7,
    kDeviceBitCacheUpdateMapping  = 1u << 8,
    kDeviceBitRequestId           = 1u << 9,
    kDeviceBitRequestPdSeparation = 1u << 10,
    kDeviceBitLmOutputIndexes     = 1u << 11,
    kDeviceBitComboPositionIds    = 1u << 12,
    kDeviceBitTextTokensMask      = 1u << 13,
    kDeviceBitMmFeaturesLocs      = 1u << 14,
    kDeviceBitRequestDeadlineMs   = 1u << 17,
    kDeviceBitEngramWindows       = 1u << 15,
    kDeviceBitMmFeaturesSpans     = 1u << 16,
};

enum GptModelInputControlFlag : uint32_t {
    kControlNeedAllLogits       = 1u << 0,
    kControlNeedAllHiddenStates = 1u << 1,
    kControlNeedMoeGating       = 1u << 2,
    kControlWarmup              = 1u << 3,
    kControlSkipRun             = 1u << 4,
    kControlFakeStream          = 1u << 5,
    kControlTargetVerify        = 1u << 6,
    kControlPdSeparation        = 1u << 7,
    kControlOpaqueKvCacheStore  = 1u << 9,
    kControlShutdown            = 1u << 10,
    kControlMiddleChunkOnly     = 1u << 11,
    kControlDraftExtend         = 1u << 12,
    kControlUniformVerify      = 1u << 13,
    // Transport-only decision: every rank continues from its committed local state.
    kControlReuseLocalInputs   = 1u << 14,
    kControlRefreshReusedCache = 1u << 15,
    kControlLmHeadArgmaxOnly   = 1u << 16,
};

GptModelInputShapeHints getModelInputShapeHints(const GptModelInputs& inputs);
torch::Tensor           makeModelInputShapeHintsTensor(const GptModelInputs& inputs);
std::array<int64_t, 2>  decodeMtpHiddenStatesShape(int64_t total_numel, int64_t rows);
std::vector<int64_t> decodeKvBlockTableShape(int64_t rank, int64_t group_num, int64_t batch_size, int64_t max_blocks);

bool hasRealPdPrefillRequest(const GptModelInputs& inputs);
// Rank 0 selects reuse by supplying a callback. Peers may supply a candidate,
// but invoke it only after the root-owned header confirms unchanged scheduling.
// A normal/empty round still uses the same header and full synchronization path.
void tpSyncModelInputs(GptModelInputs&                                                      inputs,
                       const ParallelismConfig&                                             parallelism_config,
                       const std::function<void(GptModelInputs&, bool reuse_cache_tables)>& reuse_local_inputs = {},
                       bool refresh_reused_cache                                                               = false);

struct HiddenStateCaptureFatalState {
    bool        failed{false};
    std::string message;
};

// Shared by stream copies, but never owns an Executor/model. The cancellation
// callback must be noexcept and may only release an unsubmitted reservation.
class HiddenStateCaptureReservation final {
public:
    explicit HiddenStateCaptureReservation(std::function<void()> cancel_callback):
        cancel_callback_(std::move(cancel_callback)) {}

    ~HiddenStateCaptureReservation() {
        cancel();
    }

    bool active() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<bool>(cancel_callback_);
    }

    void cancel() noexcept {
        std::function<void()> callback;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            callback.swap(cancel_callback_);
        }
        if (callback) {
            callback();
        }
    }

private:
    mutable std::mutex    mutex_;
    std::function<void()> cancel_callback_;
};

using HiddenStateCaptureReservationPtr = std::shared_ptr<HiddenStateCaptureReservation>;
// Success must carry an active reservation; failures never represent an admitted request.
using HiddenStateCaptureAdmissionResult = ErrorResult<HiddenStateCaptureReservationPtr>;

class ModelBase {
public:
    virtual ~ModelBase() = default;
    virtual ServingDeviceHealthPtr servingDeviceHealth() const {
        return nullptr;
    }
    /** Runs this model instance; a partitioned target executes only its local stage. */
    virtual GptModelOutputs forward(const GptModelInputs& inputs) = 0;
    /** Builds rank-local PP warmup activations from full model inputs, applying CP padding when enabled. */
    virtual PPIntermediateTensors      makePPWarmUpInputTensors(const GptModelInputs& inputs, bool enable_cp);
    virtual void                       releaseBuffers() {}
    virtual void releaseBuffers(std::optional<torch::Stream> consumer_stream) {
        releaseBuffers();
    }
    virtual std::optional<DSparkCapturedCapacity> capturedDSparkCapacity(int64_t /*batch*/) const {
        return std::nullopt;
    }
    virtual void prepareAttentionInputs(const GptModelInputs& inputs) {}
    // Cancel speculative preparation when scheduling selects a different batch.
    virtual void discardPreparedAttentionInputs() noexcept {}
    virtual HiddenStateCaptureAdmissionResult tryReserveHiddenStateCapture(int64_t /*request_id*/,
                                                                           int64_t /*valid_tokens*/) {
        return {ErrorCode::EXECUTION_EXCEPTION, "model does not support hidden-state capture"};
    }

    // Refresh only kv_cache_kernel_block_id-dependent state on a previously-
    // prepared attention_inputs_ (e.g., after an MTP propose+verify re-gather).
    // No-op when no attention inputs have been prepared yet.
    virtual void updateKVCacheKernelBlockId(const GptModelInputs& inputs) {}

    // Optional DSpark PD-prefill barrier. Implementations return an error string
    // after draining actual CacheStore publication; models without deferred
    // publication have nothing to wait for.
    virtual std::string waitCacheStorePublication() {
        return {};
    }

    // Optional target-verify side-state transaction. Models that stage
    // recurrent/side-cache candidates during speculative target verification
    // opt in here. The prepare phase must validate and select the accepted
    // candidates without mutating persistent cache pools. Once every TP rank
    // has prepared successfully, finish(true) tentatively applies that
    // prevalidated plan while retaining enough original state for rollback.
    // finish(false) discards an uncommitted plan or rolls back a tentative
    // commit and must be idempotent. Both finish paths report errors instead
    // of throwing so every TP rank can reach the same status rendezvous.
    virtual bool hasSpeculativeTargetCommitHooks() const {
        return false;
    }

    // Dense extend consumes GPU acceptance state without compacting on CPU.
    // Its attention geometry is independent of acceptance and its cache pools
    // are separate from the target transaction. This permits preparation and
    // commit to overlap model execution. TP agreement needs a host transport.
    virtual bool supportsDeviceSpeculativeHandoff() const {
        return false;
    }

    // Stream-ordered predicated target commit with an independent off-path
    // verdict settlement channel. When true, prepareSpeculativeTargetCommit(
    // accept_len, /*defer_verdict=*/true) + finish(true) + finalize() enqueue
    // all GPU work without blocking the CPU, and settleSpeculativeTargetVerdict()
    // settles the deferred GPU verdict asynchronously.
    virtual bool supportsAsyncSpeculativeTargetVerdict() const {
        return false;
    }

    // Opt-in fast greedy target argmax and point-mass rejection sampling.
    // Non-opting models keep the full-vocab target sampling path unchanged.
    virtual bool supportsFastGreedyMtpSampling() const {
        return false;
    }

    // Optional host consensus, selected collectively at model startup. nullopt
    // means the original device collective. A transport/protocol exception is
    // fail-stop and must propagate; asymmetric fallback is forbidden.
    virtual std::optional<bool> reduceSpeculativeTargetPrepareStatus(bool /*local_ok*/) {
        return std::nullopt;
    }

    // Dedicated host consensus channel for asynchronous target verdict
    // settlement so it never interleaves with the main commit status channel.
    virtual std::optional<bool> reduceSpeculativeTargetVerdictStatus(bool /*local_ok*/) {
        return std::nullopt;
    }

    virtual std::string prepareSpeculativeTargetCommit(const torch::Tensor& /*accept_len*/) {
        return {};
    }

    virtual std::string prepareSpeculativeTargetCommit(const torch::Tensor& accept_len, bool /*defer_verdict*/) {
        return prepareSpeculativeTargetCommit(accept_len);
    }

    virtual std::string finishSpeculativeTargetCommit(bool /*commit*/) {
        return {};
    }

    // Called only after every TP rank has tentatively committed. This releases
    // the retained originals/undo log without changing the committed state.
    // A finalize error is fail-stop because rollback is no longer legal.
    virtual std::string finalizeSpeculativeTargetCommit() {
        return {};
    }

    // Waits for and validates the oldest deferred speculative target verdict.
    virtual std::string settleSpeculativeTargetVerdict() {
        return {};
    }
    // Optional spec-decode hand-off: target model exposes the pre-output-projection
    // residual buffer (DSv4: pre-``hc_head`` ``[T, hc*D]``) so MtpExecutor can
    // normalize it into ``GptModelOutputs::all_hidden_states`` instead of the
    // post-reduce ``[T, D]``. Default returns an empty Tensor (model has no such
    // buffer); ``PyWrappedModel`` overrides to call the Python accessor.
    //
    // The producer writes the buffer in verify (req-major) layout
    // ``[r0_v0, r0_v1, …, r0_v_ps, r1_v0, …]``: each request occupies
    // ``propose_step + 1`` consecutive rows. ``num_tokens >= 0`` returns that
    // many leading rows; ``num_tokens < 0`` asks the producer for its last
    // written row count (CP prefill keeps rank-local rows in the buffer, so
    // the count cannot be derived from the global token count).
    virtual torch::Tensor getMtpTargetHiddenStates(int64_t /*num_tokens*/) {
        return torch::Tensor();
    }

    // Capability query used while initializing a speculative target model.
    // Prefill CP cannot recover the full target hidden sequence from its
    // last-hidden output, so initialization must know whether this rank-local
    // hand-off exists before admitting CPRR execution.
    virtual void          loadMtpIndexerTopk(const torch::Tensor&) {}
    virtual torch::Tensor snapshotMtpIndexerTopk(int64_t) {
        return {};
    }
    virtual bool hasMtpTargetHiddenBuffer() const {
        return false;
    }

    // Optional CP-prefill companion: expose one final pre-hc row per request
    // (DSv4: [B, hc*D]) so MTP stream update does not require a full sequence
    // hidden buffer. Passing num_tokens < 0 asks the producer for its last
    // written row count.
    virtual torch::Tensor getMtpLastHiddenStates(int64_t /*num_tokens*/) {
        return torch::Tensor();
    }

    rtp_llm::Weights weights_;
    size_t           model_id_ = 0;
};

}  // namespace rtp_llm
