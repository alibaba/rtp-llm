#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/utils/RemoteCacheConfig.h"
#include "rtp_llm/cpp/cuda_graph/prepared_attention_inputs_guard.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/utils/DebugUtils.h"
#include "rtp_llm/cpp/utils/utils.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include <algorithm>
#include <pybind11/functional.h>
#include <cstdint>
#include <stdexcept>
#include <mutex>
#include <utility>
#include <vector>
#include <unordered_set>
#include <c10/core/InferenceMode.h>
#include "rtp_llm/cpp/pybind/PyUtils.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include "rtp_llm/cpp/utils/DevicePerfWrapper.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include <c10/cuda/CUDAStream.h>
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/attention_input_metadata.h"
#include <c10/cuda/CUDACachingAllocator.h>
#endif

using namespace std;

namespace rtp_llm {

namespace {

#if USE_PPU
std::optional<bool> prefillFlagOverride(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return std::nullopt;
    }
    return std::strcmp(value, "1") == 0;
}
#endif

// Pairs init() with a full drain on exceptional exits. DSpark's normal path
// seals writer submissions here. Both GPU-ready workers and publication are
// drained at the executor's pre-dispatch barrier, overlapping draft computation.
class CacheStoreWriteCycleGuard {
public:
    CacheStoreWriteCycleGuard(const std::shared_ptr<CacheStoreAsyncWriter>& writer,
                              bool                                          has_work,
                              bool                                          track_store_completions):
        writer_(writer), active_(has_work), track_store_completions_(track_store_completions) {
        if (active_) {
            writer_->init(track_store_completions_);
        }
    }

    ~CacheStoreWriteCycleGuard() {
        if (!active_) {
            return;
        }
        active_ = false;
        // Swallowed on purpose: this runs while another exception may be unwinding.
        try {
            writer_->waitAllDone();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("failed to drain CacheStore writer while unwinding forward: %s", e.what());
        } catch (...) {
            RTP_LLM_LOG_ERROR("failed to drain CacheStore writer while unwinding forward: unknown exception");
        }
    }

    // Tracked workers may still wait on GPU events. Only seal the queue here;
    // MtpExecutor drains workers and propagates failures after draft forward.
    // Legacy cycles retain the existing full-drain behavior.
    void finish() {
        if (!active_) {
            return;
        }
        if (track_store_completions_) {
            writer_->sealSubmissions();
            active_ = false;
        } else {
            drain();
        }
    }

    void drain() {
        if (active_) {
            active_ = false;
            writer_->waitAllDone();
        }
    }

    CacheStoreWriteCycleGuard(const CacheStoreWriteCycleGuard&)            = delete;
    CacheStoreWriteCycleGuard& operator=(const CacheStoreWriteCycleGuard&) = delete;

    CacheStoreWriteCycleGuard(CacheStoreWriteCycleGuard&& other) noexcept:
        writer_(std::move(other.writer_)),
        active_(std::exchange(other.active_, false)),
        track_store_completions_(other.track_store_completions_) {}

private:
    std::shared_ptr<CacheStoreAsyncWriter> writer_;
    bool                                   active_{false};
    bool                                   track_store_completions_{false};
};

}  // namespace

torch::Tensor PyWrappedModel::tensorHoldHostAndToCuda(const torch::Tensor& tensor) {
    if (tensor.device().is_cuda()) {
        return tensor;
    }

    buffer_holder_.hold_host(tensor);

    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
    }

    // NOTE: since is_pinned() operation costs a lot cpu time, we only check it when pinned_check_remaining_ > 0.
    if (pinned_check_remaining_ > 0) {
        RTP_LLM_CHECK_WITH_INFO(tensor.is_pinned(), "tensor is not pinned, fused copy requires pinned memory");
    }

    // create tensor on cuda
    auto cuda_tensor = torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));

    d2d_copies_.add(tensor.data_ptr(), cuda_tensor.data_ptr(), tensor.nbytes());

    return cuda_tensor;
}

std::optional<size_t>
PyWrappedModel::selectDSparkGraphIndex(const torch_ext::PyAttentionInputs& attention_inputs) const {
    if (dspark_graph_budgets_.empty() || !attention_inputs.is_target_verify || !attention_inputs.input_lengths.defined()
        || attention_inputs.input_lengths.dim() != 1) {
        return std::nullopt;
    }
    int64_t tokens = attention_inputs.total_tokens;
    if (tokens <= 0 && !attention_inputs.input_lengths.is_cuda()
        && attention_inputs.input_lengths.scalar_type() == torch::kInt32
        && attention_inputs.input_lengths.is_contiguous()) {
        const auto* lengths = attention_inputs.input_lengths.data_ptr<int32_t>();
        tokens              = std::accumulate(lengths, lengths + attention_inputs.input_lengths.numel(), int64_t{0});
    }
    return selectDSparkCudaGraphBudget(dspark_graph_budgets_,
                                       attention_inputs.is_packed_target_verify,
                                       attention_inputs.input_lengths.size(0),
                                       tokens);
}

GraphBase* PyWrappedModel::selectGraphRunner(const torch_ext::PyAttentionInputs& attention_inputs) const {
    if (const auto index = selectDSparkGraphIndex(attention_inputs)) {
        return dspark_budget_graphs_.at(*index).runner.get();
    }
    if (!is_prefill_cuda_graph_mode_ && attention_inputs.is_prefill && generation_prefill_graph_runner_) {
        return generation_prefill_graph_runner_.get();
    }
    return graph_runner_.get();
}

CudaGraphState& PyWrappedModel::selectGraphState(const torch_ext::PyAttentionInputs& attention_inputs) {
    if (const auto index = selectDSparkGraphIndex(attention_inputs)) {
        return dspark_budget_graphs_.at(*index).state;
    }
    if (!is_prefill_cuda_graph_mode_ && attention_inputs.is_prefill && generation_prefill_graph_runner_) {
        return generation_prefill_cuda_graph_state_;
    }
    return graph_state_;
}

void PyWrappedModel::cleanupAfterConstructionFailure() noexcept {
    try {
        dspark_budget_graphs_.clear();
        generation_prefill_graph_runner_.reset();
        graph_runner_.reset();
        // The constructor's GIL guard is still alive here; member destruction
        // happens after it unwinds, so leave no Python references for that step.
        held_attn_pyobj_   = py::object();
        py_forward_method_ = py::object();
        py_model_          = py::object();
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("PyWrappedModel construction cleanup failed: %s", e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("PyWrappedModel construction cleanup failed with unknown exception");
    }
}

void PyWrappedModel::releaseBuffers() {
    if (held_attn_pyobj_.ptr()) {
        py::gil_scoped_acquire gil;
        held_attn_pyobj_ = py::object();
    }
    // TensorHolder release point (PyWrappedModel): advances model-internal
    // host staging buffers from tensorHoldHostAndToCuda()/holdInputsHostBuffers().
    buffer_holder_.release();
}

torch::Tensor PyWrappedModel::getMtpTargetHiddenStates(int64_t num_tokens) {
    if (!py_model_) {
        return torch::Tensor();
    }
    py::gil_scoped_acquire gil;
    if (!py::hasattr(py_model_, "get_mtp_target_hidden_states")) {
        return torch::Tensor();
    }
    py::object result = py_model_.attr("get_mtp_target_hidden_states")(num_tokens);
    return result.is_none() ? torch::Tensor() : result.cast<torch::Tensor>();
}

void PyWrappedModel::prepareSpeculativeForwardCompletion() {
    py::gil_scoped_acquire gil;
    if (py_model_ && py::hasattr(py_model_, "prepare_speculative_forward_completion")) {
        py_model_.attr("prepare_speculative_forward_completion")();
    }
}

#if USE_PPU
void PyWrappedModel::startDSparkVerifyHostVote(int64_t local_proposal_rows) {
    if (!enable_cuda_graph_ || (int(device_props_.enable_layer_micro_batch) && supports_micro_batch_)) {
        return;
    }
    py::gil_scoped_acquire gil;
    if (py_model_ && py::hasattr(py_model_, "start_dspark_verify_host_vote")) {
        py_model_.attr("start_dspark_verify_host_vote")(local_proposal_rows);
    }
}

bool PyWrappedModel::tryStagePrivateDraftCommit(const GptModelInputs& inputs) {
    {
        py::gil_scoped_acquire gil;
        if (dspark_model_role_ != DSparkModelRole::COMMIT || !py_model_
            || !py::hasattr(py_model_, "arm_private_draft_commit")
            || !py_model_.attr("arm_private_draft_commit")(inputs.request_id).cast<bool>()) {
            return false;
        }
    }
    forwardImpl(inputs, /*private_draft_stage=*/true);
    py::gil_scoped_acquire gil;
    return py_model_.attr("finish_private_draft_stage")().cast<bool>();
}

bool PyWrappedModel::directDraftKVCommit(const GptModelInputs& inputs,
                                        int                   verify_width,
                                        const torch::Tensor&  accepted_rows) {
    RTP_LLM_PROFILE_SCOPE("py_model.direct_draft_kv_commit");
    RTP_LLM_CHECK(dspark_model_role_ == DSparkModelRole::COMMIT);
    d2d_copies_.clear();
    torch_ext::PyAttentionInputs attention_inputs;
    auto tagged         = setupKVCacheForAttentionInputs(attention_inputs, inputs);
    const auto lengths  = tensorHoldHostAndToCuda(inputs.input_lengths).contiguous();
    const auto prefixes = tensorHoldHostAndToCuda(inputs.prefix_lengths).contiguous();
    fusedCopy(d2d_copies_);
    py::gil_scoped_acquire gil;
    const auto tables = tagged.empty() ? py::cast(attention_inputs) : py::cast(tagged);
    if (!accepted_rows.defined()) {
        return py_model_.attr("stage_direct_draft_kv")(
            tables, inputs.last_hidden_states, lengths, prefixes, inputs.request_id, verify_width).cast<bool>();
    }
    RTP_LLM_CHECK(accepted_rows.is_cuda());
    py_model_.attr("commit_accepted_draft_kv")(
        tables, inputs.last_hidden_states, lengths, prefixes, accepted_rows,
        verify_width, inputs.is_packed_target_verify);
    return true;
}

bool PyWrappedModel::prepareSpeculativeForwardCompletionWithPrivateDraft(PyWrappedModel& draft,
                                                                         const torch::Tensor& prefixes) {
    py::gil_scoped_acquire gil;
    if (!py_model_ || !draft.py_model_
        || !py::hasattr(py_model_, "prepare_speculative_forward_completion_with_private_draft")) {
        return false;
    }
    py_model_.attr("prepare_speculative_forward_completion_with_private_draft")(draft.py_model_, prefixes);
    return true;
}

bool PyWrappedModel::tryFinishSpeculativeForwardWithPrivateDraft(PyWrappedModel& draft,
                                                                  const torch::Tensor& request_ids,
                                                                  const torch::Tensor& prefixes,
                                                                  const torch::Tensor& accepted_rows,
                                                                  const torch::Tensor& accepted_tokens,
                                                                  int64_t vocab_size,
                                                                  const std::function<void(const torch::Tensor&)>&
                                                                      on_publication_enqueued,
                                                                  int64_t lookahead_eos,
                                                                  const ValidatedPublicationHook& on_validated) {
    py::gil_scoped_acquire gil;
    if (!py_model_ || !draft.py_model_ || !py::hasattr(py_model_, "try_finish_speculative_forward_with_private_draft")) {
        return false;
    }
    auto publish = py_model_.attr("try_finish_speculative_forward_with_private_draft");
    if (accepted_tokens.defined()) {
        if (on_validated) {
            return publish(draft.py_model_, request_ids, prefixes, accepted_rows, accepted_tokens, vocab_size,
                           py::arg("on_publication_validated") = py::cpp_function(on_validated),
                           py::arg("lookahead_eos") = lookahead_eos).cast<bool>();
        }
        if (lookahead_eos >= 0) {
            py::object enqueue = on_publication_enqueued ? py::object(py::cpp_function(on_publication_enqueued)) : py::none();
            return publish(draft.py_model_, request_ids, prefixes, accepted_rows, accepted_tokens, vocab_size,
                           enqueue, py::arg("lookahead_eos") = lookahead_eos).cast<bool>();
        }
        if (on_publication_enqueued) {
            return publish(draft.py_model_,
                           request_ids,
                           prefixes,
                           accepted_rows,
                           accepted_tokens,
                           vocab_size,
                           py::cpp_function(on_publication_enqueued))
                .cast<bool>();
        }
        return publish(draft.py_model_, request_ids, prefixes, accepted_rows, accepted_tokens, vocab_size).cast<bool>();
    }
    return publish(draft.py_model_, request_ids, prefixes, accepted_rows).cast<bool>();
}

void PyWrappedModel::publishPrivateDraftCommit(const torch::Tensor& request_ids,
                                                const torch::Tensor& prefixes,
                                                const torch::Tensor& accepted_rows) {
    py::gil_scoped_acquire gil;
    py_model_.attr("publish_private_draft_commit")(request_ids, prefixes, accepted_rows);
}

void PyWrappedModel::abortPrivateDraftCommit() {
    py::gil_scoped_acquire gil;
    if (py_model_ && py::hasattr(py_model_, "abort_private_draft_commit")) {
        py_model_.attr("abort_private_draft_commit")();
    }
}
#endif

void PyWrappedModel::finishSpeculativeForward(const torch::Tensor& request_ids,
                                              const torch::Tensor& prefixes,
                                              const torch::Tensor& accepted_rows) {
    py::gil_scoped_acquire gil;
    if (py_model_ && py::hasattr(py_model_, "finish_speculative_forward")) {
        py_model_.attr("finish_speculative_forward")(request_ids, prefixes, accepted_rows);
    }
}

void PyWrappedModel::abortSpeculativeForward() {
    py::gil_scoped_acquire gil;
    if (py_model_ && py::hasattr(py_model_, "abort_speculative_forward")) {
        py_model_.attr("abort_speculative_forward")();
    }
}

torch::Tensor PyWrappedModel::getMtpLastHiddenStates(int64_t num_tokens) {
    if (!py_model_) {
        return torch::Tensor();
    }
    py::gil_scoped_acquire gil;
    if (!py::hasattr(py_model_, "get_mtp_last_hidden_states")) {
        return torch::Tensor();
    }
    py::object result = py_model_.attr("get_mtp_last_hidden_states")(num_tokens);
    return result.is_none() ? torch::Tensor() : result.cast<torch::Tensor>();
}

bool PyWrappedModel::hasMtpTargetHiddenBuffer() const {
    return has_mtp_hidden_buffer_;
}

PyWrappedModel::~PyWrappedModel() {
    try {
        // Attention metadata retained by the Python model can outlive this
        // wrapper. Drain and detach its writer before the metrics factory stops,
        // even when those Python aliases still own the writer itself.
        if (cache_store_async_writer_) {
            cache_store_async_writer_->shutdown();
        }
        if (prefill_overlap_cache_store_writer_) {
            prefill_overlap_cache_store_writer_->shutdown();
        }
        py::gil_scoped_acquire gil;
        held_attn_pyobj_   = py::object();
        py_forward_method_ = py::object();
        if (hidden_state_capture_publisher_) {
            hidden_state_capture_publisher_->flushAndClose();
            hidden_state_capture_publisher_.reset();
        }
        dspark_budget_graphs_.clear();
        generation_prefill_graph_runner_.reset();
        graph_runner_.reset();
        // Runners retain Python methods and graph-owned tensors. Drain and
        // destroy them before releasing the model object they reference.
        py_model_.release();
        RTP_LLM_LOG_INFO("PyWrappedModel destroyed, Python object instance released.");
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("Python error during PyWrappedModel destruction: %s", e.what());
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("C++ error during PyWrappedModel destruction: %s", e.what());
    }
}

bool PyWrappedModel::shouldCaptureHiddenStates(const GptModelInputs& inputs) {
    const bool capture_requested = inputs.capture_hidden_states && !inputs.warmup && !inputs.is_fake_stream
                                   && hidden_state_capture_publisher_ != nullptr;
    if (capture_requested) {
        // The explicit capture request and capture configuration are identical on
        // all TP ranks after the executor's existing input sync. Keep the
        // Python/FFN packed-hidden shape stable even when TP0 has disabled store
        // publishing.
        (void)hidden_state_capture_publisher_->shouldPublish();
    }
    return capture_requested;
}

HiddenStateCaptureStats PyWrappedModel::hiddenStateCaptureStats() const {
    return hidden_state_capture_publisher_ ? hidden_state_capture_publisher_->stats() : HiddenStateCaptureStats{};
}

std::optional<std::string> PyWrappedModel::takeDeferredHiddenStateCaptureError() {
    return hidden_state_capture_publisher_ ? hidden_state_capture_publisher_->takeDeferredError() : std::nullopt;
}

// Helper function to build PyAttentionInputs from GptModelInputs
torch_ext::PyAttentionInputs PyWrappedModel::buildPyAttentionInputs(const GptModelInputs& inputs,
                                                                    bool                  defer_device_metadata) {
    RTP_LLM_PROFILE_SCOPE("py_model.buildPyAttentionInputs");
    DevicePerfWrapper            wrapper(enable_device_perf_, "py model buildPyAttentionInputs");
    torch_ext::PyAttentionInputs py_attn_inputs;

    auto normalize_i32 = [this](const torch::Tensor& tensor) -> torch::Tensor {
        if (!tensor.defined()) {
            return tensor;
        }
        if (tensor.is_cuda()) {
            auto result = tensor.scalar_type() == torch::kInt32 ? tensor : tensor.to(torch::kInt32);
            return result.is_contiguous() ? result : result.contiguous();
        }
        auto result =
            tensor.scalar_type() == torch::kInt32 ? tensor.contiguous() : tensor.to(torch::kInt32).contiguous();
        if (!result.is_pinned()) {
            result = result.pin_memory();
        }
        buffer_holder_.hold_host(result);
        return result;
    };
    auto to_device_i32 = [this, &normalize_i32](const torch::Tensor& tensor) -> torch::Tensor {
        auto normalized = normalize_i32(tensor);
        if (!normalized.defined() || normalized.is_cuda()) {
            return normalized;
        }
        return tensorHoldHostAndToCuda(normalized);
    };

    py_attn_inputs.prefix_lengths   = normalize_i32(inputs.prefix_lengths);
    py_attn_inputs.sequence_lengths = normalize_i32(inputs.sequence_lengths);
    py_attn_inputs.input_lengths    = normalize_i32(inputs.input_lengths);
#if !USING_CUDA
    // Non-CUDA platforms only support the host metadata pipeline (the device
    // branch below needs the CUDA-only metadata kernel), so lift any
    // CUDA-resident lengths (e.g. from the MTP device-state fast path) back
    // to host before branching.
    for (auto* t : {&py_attn_inputs.prefix_lengths, &py_attn_inputs.sequence_lengths, &py_attn_inputs.input_lengths}) {
        if (t->defined() && t->is_cuda()) {
            *t = normalize_i32(t->cpu());
        }
    }
#endif
    // MTP draft-prefill hands in a CUDA prefix_lengths (device-state fast path)
    // while the rest of the host pipeline stays CPU-resident. Normalize it to
    // host here so downstream host helpers (padding offset, cu_seqlens) keep
    // their host-tensor contract; prefix_lengths_device below restores the
    // CUDA copy for device consumers.
    if (py_attn_inputs.input_lengths.defined() && !py_attn_inputs.input_lengths.is_cuda()
        && py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.is_cuda()) {
        py_attn_inputs.prefix_lengths = normalize_i32(py_attn_inputs.prefix_lengths.cpu());
    }
    // The device metadata kernel below runs before the deferred fused H2D
    // flush. A host prefix paired with device input lengths must be enqueued
    // on this stream now, so the kernel cannot read an unfilled staging tensor.
    // normalize_i32() has already pinned and retained the host source.
    if (py_attn_inputs.input_lengths.defined() && py_attn_inputs.input_lengths.is_cuda()
        && py_attn_inputs.prefix_lengths.defined() && !py_attn_inputs.prefix_lengths.is_cuda()) {
        py_attn_inputs.prefix_lengths_device = py_attn_inputs.prefix_lengths.to(torch::kCUDA, /*non_blocking=*/true);
    } else {
        py_attn_inputs.prefix_lengths_device = to_device_i32(py_attn_inputs.prefix_lengths);
    }
    py_attn_inputs.input_lengths_device = to_device_i32(py_attn_inputs.input_lengths);

    if (inputs.combo_position_ids.defined()) {
        py_attn_inputs.combo_position_ids = tensorHoldHostAndToCuda(inputs.combo_position_ids);
    }

#if !USING_CUDA
    (void)defer_device_metadata;
#endif
    // Calculate cu_seqlens
    int    batch_size                      = py_attn_inputs.input_lengths.size(0);
    size_t context_batch_size              = py_attn_inputs.prefix_lengths.size(0);
    size_t decode_batch_size               = py_attn_inputs.sequence_lengths.size(0);
    py_attn_inputs.dtype                   = dataTypeToTorchType(description_.data_type);
    py_attn_inputs.is_prefill              = !decode_batch_size;
    py_attn_inputs.is_target_verify        = inputs.is_target_verify;
    py_attn_inputs.is_packed_target_verify = inputs.is_packed_target_verify;
    RTP_LLM_CHECK_WITH_INFO(
        context_batch_size + decode_batch_size == batch_size,
        "batch size check failed context_batch_size[%ld] decode_batch_size[%ld] total_batch_size[%ld]",
        context_batch_size,
        decode_batch_size,
        batch_size);

    // Defensive guard: PyWrappedModel currently does not support a mixed prefill+decode batch.
    // The cu_seqlens slice assignment below assumes input_lengths.cumsum spans only context streams,
    // but input_lengths actually has shape [decode + context]. When both are non-zero the sizes
    // mismatch (slice=[context_batch_size] vs cumsum=[batch_size]) and copy_ throws an opaque
    // PyTorch broadcast error. Failing here gives an actionable message and also catches any
    // future scheduler regression that lets a mixed batch reach the python model path. Schedulers
    // that talk to py_model are expected to drain decode before adding context (see
    // FIFOScheduler::evaluateRunningMemory).
    RTP_LLM_CHECK_WITH_INFO(context_batch_size == 0 || decode_batch_size == 0,
                            "PyWrappedModel received a mixed prefill+decode batch which is not supported: "
                            "context_batch_size[%ld] decode_batch_size[%ld]. The scheduler must keep prefill and "
                            "decode batches separate when load_python_model is enabled.",
                            context_batch_size,
                            decode_batch_size);

    const auto cuda_i32 = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    const auto host_i32 = torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true);

    if (context_batch_size > 0 && py_attn_inputs.input_lengths.is_cuda()) {
        py_attn_inputs.total_tokens = inputs.combo_tokens.defined() ? static_cast<int>(inputs.combo_tokens.numel()) : 0;
        if (supports_device_only_attention_metadata_ && py_attn_inputs.prefix_lengths.is_cuda()) {
            // The CUDA graph fused padding kernel reads the live cumulative
            // KV tail directly from cu_kv_seqlens_device. V4.1 FP8 consumers
            // also use device lengths, so do not synchronize the whole stream
            // just to materialize an unused host scalar.
            py_attn_inputs.context_total_kv_length = -1;
        } else {
            // Preserve the host scalar contract for generic attention backends.
            // CPU prefixes need no dispatcher reduction or scalar extraction.
            int64_t prefix_sum = 0;
            if (py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.numel() > 0) {
                prefix_sum = py_attn_inputs.prefix_lengths.is_cuda() ?
                                 py_attn_inputs.prefix_lengths.sum().item<int64_t>() :
                                 std::accumulate(py_attn_inputs.prefix_lengths.data_ptr<int32_t>(),
                                                 py_attn_inputs.prefix_lengths.data_ptr<int32_t>()
                                                     + py_attn_inputs.prefix_lengths.numel(),
                                                 int64_t{0});
            }
            py_attn_inputs.context_total_kv_length = py_attn_inputs.total_tokens + static_cast<int>(prefix_sum);
        }
        py_attn_inputs.cu_seqlens    = torch::empty({0}, host_i32);
        const bool generate_plus_one = py_attn_inputs.is_target_verify && !inputs.sequence_lengths_plus_1.defined()
                                       && inputs.prefix_lengths.defined() && inputs.prefix_lengths.is_cuda();
        const int64_t scan_size = batch_size + 1;
        // One allocation keeps metadata ownership and cross-stream retirement
        // together; each public field remains a contiguous, disjoint view.
        auto storage = torch::empty(
            {2 * scan_size + py_attn_inputs.total_tokens + (generate_plus_one ? batch_size : 0)}, cuda_i32);
        py_attn_inputs.cu_seqlens_device    = storage.narrow(0, 0, scan_size);
        py_attn_inputs.cu_kv_seqlens_device = storage.narrow(0, scan_size, scan_size);
        py_attn_inputs.padding_offset       = storage.narrow(0, 2 * scan_size, py_attn_inputs.total_tokens);
#if USING_CUDA
        // Device prefixes are ready on this stream. Generate +1 alongside the
        // scans, preserving the caller's explicit sequence-length override.
        if (generate_plus_one) {
            py_attn_inputs.sequence_lengths_plus_1_device =
                storage.narrow(0, 2 * scan_size + py_attn_inputs.total_tokens, batch_size);
        }
        auto metadata = prepareAttentionInputMetadata(py_attn_inputs.input_lengths_device,
                                                      py_attn_inputs.prefix_lengths_device,
                                                      py_attn_inputs.cu_seqlens_device,
                                                      py_attn_inputs.cu_kv_seqlens_device,
                                                      py_attn_inputs.padding_offset,
                                                      py_attn_inputs.sequence_lengths_plus_1_device);
        if (defer_device_metadata && supports_device_only_attention_metadata_) {
            pending_attention_metadata_ = metadata;
        } else {
            invokeBuildAttentionInputMetadata(metadata, c10::cuda::getCurrentCUDAStream().stream());
        }
#else
        RTP_LLM_FAIL("device attention input metadata requires CUDA");
#endif
    } else if (context_batch_size > 0) {
        torch::Tensor cu_seqlens    = torch::zeros({batch_size + 1}, host_i32);
        torch::Tensor cu_kv_seqlens = torch::zeros({batch_size + 1}, host_i32);

        cu_seqlens.slice(0, 1, context_batch_size + 1) = py_attn_inputs.input_lengths.cumsum(0);
        cu_kv_seqlens.slice(0, 1, context_batch_size + 1) =
            py_attn_inputs.input_lengths.add(py_attn_inputs.prefix_lengths).cumsum(0);

        py_attn_inputs.context_total_kv_length = cu_kv_seqlens.data_ptr<int32_t>()[context_batch_size];
        py_attn_inputs.total_tokens            = cu_seqlens.data_ptr<int32_t>()[batch_size];
        py_attn_inputs.cu_seqlens              = cu_seqlens;
        py_attn_inputs.cu_seqlens_device       = tensorHoldHostAndToCuda(cu_seqlens);
        py_attn_inputs.cu_kv_seqlens_device    = tensorHoldHostAndToCuda(cu_kv_seqlens);
    } else {
        py_attn_inputs.total_tokens         = 0;
        py_attn_inputs.cu_seqlens_device    = torch::zeros({batch_size + 1}, cuda_i32);
        py_attn_inputs.cu_kv_seqlens_device = torch::zeros({batch_size + 1}, cuda_i32);
        if (py_attn_inputs.sequence_lengths.is_cuda()) {
            py_attn_inputs.cu_seqlens        = torch::empty({0}, host_i32);
            py_attn_inputs.decode_cu_seqlens = torch::empty({0}, host_i32);
            py_attn_inputs.decode_cu_seqlens_device =
                torch::arange(0, py_attn_inputs.sequence_lengths.size(0) + 1, 1, cuda_i32);
        } else {
            py_attn_inputs.cu_seqlens = torch::zeros({batch_size + 1}, host_i32);
            auto decode_cu_seqlens    = torch::arange(0, py_attn_inputs.sequence_lengths.size(0) + 1, 1, host_i32);
            py_attn_inputs.decode_cu_seqlens        = decode_cu_seqlens;
            py_attn_inputs.decode_cu_seqlens_device = tensorHoldHostAndToCuda(decode_cu_seqlens);
        }
    }

    // NOTE: to_device_i32/tensorHoldHostAndToCuda return *deferred-copy* tensors:
    // their storage is only filled by the fusedCopy() flush right before forward.
    // CUDA arithmetic on them here would read uninitialized memory, so "+1" must
    // happen on the host side for host-resident inputs.
    auto plus_1_to_device = [&](const torch::Tensor& t) -> torch::Tensor {
        if (t.defined() && t.is_cuda()) {
            return t.to(torch::kInt32) + 1;
        }
        auto host_plus_1 = normalize_i32(t) + 1;
        return to_device_i32(host_plus_1);
    };
    if (!py_attn_inputs.sequence_lengths_plus_1_device.defined()) {
        if (py_attn_inputs.is_target_verify && inputs.sequence_lengths_plus_1.defined()) {
            py_attn_inputs.sequence_lengths_plus_1_device = to_device_i32(inputs.sequence_lengths_plus_1);
        } else if (py_attn_inputs.is_target_verify) {
            py_attn_inputs.sequence_lengths_plus_1_device = plus_1_to_device(inputs.prefix_lengths);
        } else {
            py_attn_inputs.sequence_lengths_plus_1_device = plus_1_to_device(inputs.sequence_lengths);
        }
    }

    return py_attn_inputs;
}

static void calculatePaddingOffsetDeviceAware(torch_ext::PyAttentionInputs& py_attn_inputs) {
    if (!py_attn_inputs.input_lengths.defined() || !py_attn_inputs.input_lengths.is_cuda()) {
        calculatePaddingOffset(py_attn_inputs);
        return;
    }
    if (py_attn_inputs.padding_offset.defined() && py_attn_inputs.padding_offset.is_cuda()) {
        return;
    }

    const auto cuda_i32           = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    py_attn_inputs.padding_offset = torch::empty({py_attn_inputs.total_tokens}, cuda_i32);
    if (py_attn_inputs.total_tokens == 0) {
        return;
    }
#if USING_CUDA
    invokeBuildAttentionInputMetadata(py_attn_inputs.input_lengths_device,
                                      py_attn_inputs.prefix_lengths_device,
                                      py_attn_inputs.cu_seqlens_device,
                                      py_attn_inputs.cu_kv_seqlens_device,
                                      py_attn_inputs.padding_offset,
                                      c10::cuda::getCurrentCUDAStream().stream());
#else
    RTP_LLM_FAIL("device padding_offset requires CUDA");
#endif
}

// Helper function to setup KV cache for attention inputs
torch_ext::AttentionInputsByTag
PyWrappedModel::setupKVCacheForAttentionInputs(torch_ext::PyAttentionInputs& py_attn_inputs,
                                               const GptModelInputs&         inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.setupKVCacheForAttentionInputs");
    DevicePerfWrapper wrapper(enable_device_perf_, "py model setupKVCacheForAttentionInputs");
    py_attn_inputs.kernel_block_table_copy.reset();
    py_attn_inputs.physical_block_table_copy.reset();
    if (!inputs.kv_cache_kernel_block_id.defined()) {
        return {};
    }
    RTP_LLM_CHECK_WITH_INFO(inputs.kv_cache_kernel_block_id.dim() == 2 || inputs.kv_cache_kernel_block_id.dim() == 3,
                            "kv_cache_kernel_block_id must be [batch, blocks] or [group, batch, blocks]");

    if (inputs.kv_cache_kernel_block_id.dim() == 2) {
        RTP_LLM_CHECK_WITH_INFO(!kv_cache_layer_layout_.has_value()
                                    || kv_cache_layer_layout_->topology().hasSingleGlobalGroup(),
                                "2-D KV block tables require a single global cache group");
        if (!inputs.kv_cache_group_tags.empty()) {
            RTP_LLM_CHECK_WITH_INFO(inputs.kv_cache_group_tags.size() == 1
                                        && !inputs.kv_cache_group_tags.front().empty()
                                        && kv_cache_layer_layout_.has_value(),
                                    "tagged 2-D KV block tables require one known cache group");
            kv_cache_layer_layout_->topology().group(inputs.kv_cache_group_tags.front());
        }
        py_attn_inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id;
        py_attn_inputs.kv_cache_kernel_block_id_device =
            tensorHoldHostAndToCuda(py_attn_inputs.kv_cache_kernel_block_id);
        if (inputs.kv_cache_block_id.defined()) {
            RTP_LLM_CHECK_WITH_INFO(inputs.kv_cache_block_id.dim() == 2,
                                    "kv_cache_block_id must be 2-D when kernel block table is 2-D");
            py_attn_inputs.kv_cache_block_id        = inputs.kv_cache_block_id;
            py_attn_inputs.kv_cache_block_id_device = tensorHoldHostAndToCuda(py_attn_inputs.kv_cache_block_id);
            if (py_attn_inputs.cache_store_inputs.has_value()) {
                // prepareWriteCacheParams already owns the host snapshot of
                // this table. Reuse it instead of reading the device copy back.
                const auto& host_table = py_attn_inputs.cache_store_inputs->host_kv_cache_offset;
                RTP_LLM_CHECK_WITH_INFO(host_table.device().is_cpu()
                                            && host_table.sizes() == py_attn_inputs.kv_cache_block_id.sizes(),
                                        "cache-store host block table must match its device table");
            }
        }
        return {};
    }

    const size_t group_count = static_cast<size_t>(inputs.kv_cache_kernel_block_id.size(0));
    RTP_LLM_CHECK_WITH_INFO(kv_cache_layer_layout_.has_value(),
                            "tagged attention inputs require the current model cache layout");
    const auto& group_tags   = inputs.kv_cache_group_tags;
    const auto& model_groups = kv_cache_layer_layout_->topology().groups();
    RTP_LLM_CHECK_WITH_INFO(group_count > 0 && group_tags.size() == group_count && !model_groups.empty(),
                            "KV block table group count=%zu must match payload tags; model groups must not be empty",
                            group_count);
    std::unordered_set<std::string> seen_tags;
    for (const auto& tag : group_tags) {
        RTP_LLM_CHECK_WITH_INFO(
            !tag.empty() && seen_tags.insert(tag).second, "empty or duplicate KV payload group tag=%s", tag.c_str());
    }
    for (const auto& group : model_groups) {
        RTP_LLM_CHECK_WITH_INFO(
            seen_tags.count(group.tag) != 0, "KV payload is missing model cache group tag=%s", group.tag.c_str());
    }
    RTP_LLM_CHECK_WITH_INFO(!inputs.kv_cache_group_types.defined()
                                || (inputs.kv_cache_group_types.dim() == 1
                                    && inputs.kv_cache_group_types.size(0) == static_cast<int64_t>(group_count)),
                            "KV group types must have one entry per payload group (groups=%zu)",
                            group_count);
    RTP_LLM_CHECK_WITH_INFO(!inputs.kv_cache_block_id.defined()
                                || (inputs.kv_cache_block_id.dim() == 3
                                    && inputs.kv_cache_block_id.size(0) == static_cast<int64_t>(group_count)
                                    && inputs.kv_cache_block_id.size(1) == inputs.kv_cache_kernel_block_id.size(1)),
                            "physical KV block table must match kernel table group and batch dimensions");

    bool certify_tables = false;
#if USE_PPU
    static const auto native_tables = prefillFlagOverride("RTP_V41_PPU_PREFILL_TRUST_NATIVE_TABLES");
    const bool v41 = !description_.attention_conf.v41_kv_source_layer_ids.empty();
    certify_tables = native_tables.value_or(v41) && py_attn_inputs.is_prefill && !enable_cuda_graph_ && !inputs.warmup
                     && !inputs.is_fake_stream && !inputs.is_target_verify
                     && !py_attn_inputs.context_parallel_info.has_value();
#endif
    const auto upload = [&](torch::Tensor& host,
                            torch::Tensor& device,
                            std::optional<torch_ext::NativeBlockTableCopy>& copy) {
        if (!certify_tables || !host.device().is_cpu() || !host.is_contiguous() || host.numel() == 0
            || (host.scalar_type() != torch::kInt32 && host.scalar_type() != torch::kInt64)) {
            device = tensorHoldHostAndToCuda(host);
            return;
        }
        // The engine uses InferenceMode. Own ordinary tensors for this pair
        // so writes via PyTorch invalidate the proof on either side.
        c10::InferenceMode track_versions(false);
        auto snapshot = torch::empty(host.sizes(), host.options().pinned_memory(true));
        snapshot.copy_(host);
        host   = std::move(snapshot);
        device = tensorHoldHostAndToCuda(host);
        copy.emplace(torch_ext::NativeBlockTableCopy{
            host, device, host.unsafeGetTensorImpl()->version_counter().current_version(),
            device.unsafeGetTensorImpl()->version_counter().current_version()});
    };

    torch_ext::AttentionInputsByTag by_tag;
    for (const auto& group : model_groups) {
        const auto payload_row  = std::find(group_tags.begin(), group_tags.end(), group.tag) - group_tags.begin();
        auto       group_inputs = py_attn_inputs;
        group_inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id[payload_row];
        upload(group_inputs.kv_cache_kernel_block_id,
               group_inputs.kv_cache_kernel_block_id_device,
               group_inputs.kernel_block_table_copy);
        if (inputs.kv_cache_block_id.defined()) {
            group_inputs.kv_cache_block_id = inputs.kv_cache_block_id[payload_row];
            upload(group_inputs.kv_cache_block_id,
                   group_inputs.kv_cache_block_id_device,
                   group_inputs.physical_block_table_copy);
            if (group_inputs.cache_store_inputs.has_value()) {
                const auto& host_table = py_attn_inputs.cache_store_inputs->host_kv_cache_offset;
                RTP_LLM_CHECK_WITH_INFO(host_table.device().is_cpu()
                                            && host_table.sizes() == inputs.kv_cache_block_id.sizes(),
                                        "cache-store host block table must match the grouped device table");
                group_inputs.cache_store_inputs->host_kv_cache_offset = host_table[payload_row];
            }
        }
        by_tag.emplace(group.tag, std::move(group_inputs));
    }

    // The model topology, including placeholders, determines the input shape;
    // extra rows in a shared target payload do not make a single-group model tagged.
    py_attn_inputs = by_tag.at(model_groups.front().tag);
    if (model_groups.size() == 1) {
        return {};
    }
    return by_tag;
}

// Helper function to build BertEmbeddingInputs from GptModelInputs
torch_ext::BertEmbeddingInputs PyWrappedModel::buildBertEmbeddingInputs(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.buildBertEmbeddingInputs");
    DevicePerfWrapper              wrapper(enable_device_perf_, "py model buildBertEmbeddingInputs");
    torch_ext::BertEmbeddingInputs bert_embedding_inputs;

    // Convert combo_position_ids from Buffer to torch::Tensor
    if (inputs.combo_position_ids.defined()) {
        buffer_holder_.hold_host(inputs.combo_position_ids);
        bert_embedding_inputs.combo_position_ids = inputs.combo_position_ids.to(torch::kCUDA, /*non_blocking=*/true);
    }

    // Convert combo_tokens_type_ids from Buffer to torch::Tensor
    if (inputs.combo_tokens_type_ids.defined()) {
        {
            DevicePerfWrapper wrapper(enable_device_perf_, "py model combo_tokens.cuda()");
            buffer_holder_.hold_host(inputs.combo_tokens_type_ids);
            bert_embedding_inputs.combo_tokens_type_ids =
                inputs.combo_tokens_type_ids.to(torch::kCUDA, /*non_blocking=*/true);
        }
    }

    // Get position_encoding from model weights (no clone needed for weights)
    if (weights_.position_encoding) {
        DevicePerfWrapper wrapper(enable_device_perf_, "py model weights_.position_encoding->kernel");
        bert_embedding_inputs.position_encoding = weights_.position_encoding->kernel;
    }

    // Get token_type_embedding from model weights (no clone needed for weights)
    if (weights_.token_type_embedding) {
        DevicePerfWrapper wrapper(enable_device_perf_, "py model weights_.token_type_embedding->kernel");
        bert_embedding_inputs.token_type_embedding = weights_.token_type_embedding->kernel;
    }

    // Set input_embedding_scalar
    bert_embedding_inputs.input_embedding_scalar = description_.input_embedding_scalar;
    return bert_embedding_inputs;
}

// Helper function to call forwardPostLayers with common parameters
GptModelOutputs PyWrappedModel::callForwardPostLayers(torch::Tensor         hidden_states,
                                                      const GptModelInputs& inputs,
                                                      bool                  skip_final_layernorm,
                                                      size_t                num_valid_tokens,
                                                      torch::Tensor         graph_logits,
                                                      bool                  identity_lm_rows) {
    RTP_LLM_PROFILE_SCOPE("py_model.callForwardPostLayers");
    size_t num_input_tokens = num_valid_tokens != -1 ? num_valid_tokens : inputs.combo_tokens.size(0);
    return forwardPostLayers(hidden_states,
                             inputs.input_lengths.size(0) != inputs.sequence_lengths.size(0),
                             inputs.need_all_logits,
                             inputs.lm_output_indexes,
                             false,
                             num_input_tokens,
                             inputs,
                             torch::Tensor(),
                             skip_final_layernorm,
                             graph_logits,
                             identity_lm_rows);
}

torch::Tensor PyWrappedModel::customOutputIndexes(const GptModelInputs& inputs) {
    const auto  decode_batch_size  = inputs.sequence_lengths.size(0);
    const auto  context_batch_size = inputs.input_lengths.size(0) - decode_batch_size;
    const auto& indexes            = inputs.custom_output_indexes;
    TORCH_CHECK(indexes.defined() && indexes.dim() == 1 && indexes.size(0) <= context_batch_size,
                "custom output indexes must contain at most one row per context sequence");
    // Device-input staging is optional. Retain CPU indexes for async H2D;
    // already-staged CUDA indexes require no host retention or additional copy.
    buffer_holder_.hold_host(indexes);
    return indexes.to(torch::kCUDA, /*non_blocking=*/true);
}

void PyWrappedModel::initializeCustomOutput() {
    const auto handler = py_model_.attr("custom_output_handler");
    TORCH_CHECK(py::cast<std::vector<std::string>>(handler.attr("extend_forward_args")())
                    == std::vector<std::string>{"selected_hidden_states"},
                "custom output handler must request selected_hidden_states");
    TORCH_CHECK(weights_.lm_head, "custom output requires a model with lm_head");
    // CP does not retain arbitrary token rows for postprocessing.
    TORCH_CHECK(!device_props_.enable_prefill_cp, "custom output does not support context parallel yet");
    custom_output_enabled_ = true;
    RTP_LLM_LOG_INFO("custom output initialized");
}

torch::Tensor PyWrappedModel::runCustomOutput(const torch::Tensor& rows) {
    py::gil_scoped_acquire gil;
    auto                   output = py_model_.attr("custom_output_handler")
                      .attr("extend_forward")(py::arg("selected_hidden_states") = rows)
                      .cast<torch::Tensor>();
    TORCH_CHECK(output.defined() && (output.dim() == 1 || output.dim() == 2) && output.numel() > 0,
                "custom output must be a nonempty [batch] or [batch, width] tensor");
    TORCH_CHECK(output.size(0) == rows.size(0), "custom output must return one row per selected context sequence");
    TORCH_CHECK(output.device() == rows.device(), "custom output must remain on the input CUDA device");
    const auto dtype = output.scalar_type();
    TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kFloat16 || dtype == torch::kBFloat16
                    || dtype == torch::kInt32,
                "custom output dtype must be float32, float16, bfloat16 or int32 for RPC serialization");
    return output;
}

bool PyWrappedModel::hasCacheStoreWork(const GptModelInputs& inputs) const {
    if (inputs.warmup || inputs.skip_lm_head || !inputs.pd_separation) {
        return false;
    }
#if USE_PPU
    static const auto overlap = prefillFlagOverride("RTP_V41_PPU_PREFILL_OVERLAP");
    const bool v41_prefill = (!description_.attention_conf.v41_kv_source_layer_ids.empty()
                              || inputs.defer_prefill_cache_store)
                             && inputs.sequence_lengths.defined() && inputs.sequence_lengths.numel() == 0
                             && !device_props_.enable_prefill_cp;
    const auto& requests = inputs.request_pd_separation;
    if (overlap.value_or(v41_prefill) && !inputs.is_target_verify && inputs.request_id.defined()
        && requests.defined() && requests.device().is_cpu() && requests.dim() == 1
        && requests.scalar_type() == torch::kBool && requests.numel() == inputs.request_id.numel()) {
        if (inputs.defer_prefill_cache_store && inputs.cache_keys.defined() && inputs.cache_keys.dim() == 2
            && inputs.cache_keys.size(0) == requests.numel() && inputs.cache_keys.size(1) == 0) {
            return false;
        }
        // The writer already skips these rows. Avoid creating events whose
        // wait would still serialize the full forward for local-only Prefill.
        const auto active = requests.accessor<bool, 1>();
        for (int64_t index = 0; index < requests.numel(); ++index) {
            if (active[index]) {
                return true;
            }
        }
        return false;
    }
#endif
    return true;
}

std::optional<PyCacheStoreInputs> PyWrappedModel::prepareWriteCacheParams(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.prepareWriteCacheParams");
    if (!hasCacheStoreWork(inputs) || !inputs.request_id.defined() || inputs.request_id.numel() == 0) {
        return std::nullopt;
    }

    PyCacheStoreInputs cache_store_inputs;
    // runtimeWriteCacheStore reads these via raw host pointers on the async
    // writer thread; MTP device-state paths hand in CUDA tensors, so lift them
    // to host here (sync copy, prefill-frequency only).
    const auto to_host = [](const torch::Tensor& t) { return (t.defined() && t.is_cuda()) ? t.cpu() : t; };
    cache_store_inputs.input_lengths_host    = to_host(inputs.input_lengths);
    cache_store_inputs.prefix_lengths_host   = to_host(inputs.prefix_lengths);
    cache_store_inputs.host_kv_cache_offset  = to_host(inputs.kv_cache_block_id);
    cache_store_inputs.request_id            = inputs.request_id;
    cache_store_inputs.request_pd_separation = inputs.request_pd_separation;
    cache_store_inputs.cache_keys            = inputs.cache_keys;
    return cache_store_inputs;
}

std::string PyWrappedModel::waitCacheStorePublication() {
    RTP_LLM_PROFILE_SCOPE("py_model.waitCacheStorePublication");
    if (!track_cache_store_completion_) {
        return {};
    }
    try {
        cache_store_async_writer_->waitStoreCompletions();
        return {};
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("DSpARK cache-store publication failed: %s", e.what());
        return e.what();
    } catch (...) {
        RTP_LLM_LOG_ERROR("DSpARK cache-store publication failed with an unknown exception");
        return "unknown cache-store publication failure";
    }
}

bool PyWrappedModel::supportsDeferredPrefillCacheStore() const {
    return device_props_.tp_size == 1 && !device_props_.enable_prefill_cp && !enable_cuda_graph_
           && !generation_prefill_graph_runner_ && !(int(device_props_.enable_layer_micro_batch) && supports_micro_batch_)
           && (dspark_model_role_ == DSparkModelRole::NONE
               || (dspark_model_role_ == DSparkModelRole::COMMIT && track_cache_store_completion_));
}

GptModelOutputs PyWrappedModel::forwardMicroBatched(const GptModelInputs& inputs, bool capture_hidden_states) {
    RTP_LLM_PROFILE_SCOPE("py_model.forwardMicroBatched");

    // Per-launch capacity contract: see fuse_copy_util.h sizing rationale.
    // d2d_copies_ accumulates across ALL micro-batches before the single
    // fusedCopy() flush below. Per micro-batch this adds ~6 copies from
    // buildPyAttentionInputs + padding_offset, plus group_count from
    // setupKVCacheForAttentionInputs. With the planMicroBatches cap of 2
    // micro-batches and hybrid group_count of 4 the worst case is ~20.
    // If new tensorHoldHostAndToCuda call sites land below — or if
    // planMicroBatches starts producing >2 micro-batches — re-check
    // MAX_FUSED_D2D_COPIES.
    d2d_copies_.clear();
    if (pinned_check_remaining_ > 0) {
        --pinned_check_remaining_;
    }

    {
        py::gil_scoped_acquire gil;
        if (device_props_.ffn_as_service) {
            RTP_LLM_CHECK_WITH_INFO(py::hasattr(py_model_, "micro_batch_final_norm")
                                        && py_model_.attr("micro_batch_final_norm").cast<bool>(),
                                    "Python forward_micro_batch must declare micro_batch_final_norm=true");
            py::object py_forward_method = py_model_.attr("forward_micro_batch");
            py::object py_outputs_obj    = py_forward_method(std::vector<PyModelInputs>{});
            return GptModelOutputs();
        }
    }

    auto micro_batch_plan  = planMicroBatches(inputs);
    auto [split_inputs, _] = splitInputsIntoMicroBatches(inputs, micro_batch_plan);
    std::vector<PyModelInputs> input_list;
    input_list.reserve(split_inputs.size());

    for (size_t i = 0; i < split_inputs.size(); ++i) {
        const bool  is_real_micro_input   = split_inputs[i].kv_cache_kernel_block_id.defined();
        const auto& micro_inputs          = is_real_micro_input ? split_inputs[i] : split_inputs[0];
        auto        py_attn_inputs        = buildPyAttentionInputs(micro_inputs);
        auto        embedding_inputs      = buildPyEmbeddingInputs(micro_inputs);
        auto        multimodal_inputs     = buildPyMultimodalInputs(micro_inputs);
        auto        bert_embedding_inputs = buildBertEmbeddingInputs(micro_inputs);
        if (is_real_micro_input && py_attn_inputs.is_prefill) {
            py_attn_inputs.cache_store_inputs = prepareWriteCacheParams(micro_inputs);
            if (py_attn_inputs.cache_store_inputs.has_value()) {
                py_attn_inputs.cache_store_writer = cache_store_async_writer_;
            }
        }
        torch::Tensor combo_position_ids = micro_inputs.combo_position_ids.defined() ?
                                               tensorHoldHostAndToCuda(micro_inputs.combo_position_ids) :
                                               torch::empty({0});
        calculatePaddingOffsetDeviceAware(py_attn_inputs);
        py_attn_inputs.padding_offset = tensorHoldHostAndToCuda(py_attn_inputs.padding_offset);
        auto attention_inputs_by_tag  = setupKVCacheForAttentionInputs(py_attn_inputs, micro_inputs);

        torch::Tensor token_ids = micro_inputs.combo_tokens.clone().cuda();
        torch::Tensor input_hiddens =
            inputs.last_hidden_states.defined() ? inputs.last_hidden_states : torch::empty({0});
        input_list.emplace_back(PyModelInputs{token_ids,
                                              input_hiddens,
                                              combo_position_ids,
                                              embedding_inputs,
                                              multimodal_inputs,
                                              py_attn_inputs,
                                              attention_inputs_by_tag,
                                              bert_embedding_inputs});
        input_list.back().capture_hidden_states  = capture_hidden_states;
        input_list.back().need_all_logits        = micro_inputs.need_all_logits;
        input_list.back().need_all_hidden_states = micro_inputs.need_all_hidden_states;
        if (micro_inputs.engram_token_windows.defined()) {
            input_list.back().engram_token_windows = tensorHoldHostAndToCuda(micro_inputs.engram_token_windows);
        }
    }

    const bool                has_cache_store_work = !inputs.warmup && !inputs.skip_lm_head && inputs.pd_separation;
    CacheStoreWriteCycleGuard cache_store_write_cycle(
        cache_store_async_writer_, has_cache_store_work, track_cache_store_completion_);

    fusedCopy(d2d_copies_);

    std::vector<PyModelOutputs> py_model_outputs;
    {
        py::gil_scoped_acquire gil;
        RTP_LLM_CHECK_WITH_INFO(py::hasattr(py_model_, "micro_batch_final_norm")
                                    && py_model_.attr("micro_batch_final_norm").cast<bool>(),
                                "Python forward_micro_batch must declare micro_batch_final_norm=true");
        RTP_LLM_PROFILE_SCOPE("py_model.forwardMicroBatched(python_forward)");
        py::object py_forward_method = py_model_.attr("forward_micro_batch");
        py::object py_outputs_obj    = py_forward_method(input_list);
        py_model_outputs             = py_outputs_obj.cast<std::vector<PyModelOutputs>>();
    }

    if (capture_hidden_states) {
        RTP_LLM_PROFILE_SCOPE("py_model.capture_microbatch_layout");
        std::string capture_layout_error;
        if (py_model_outputs.size() != input_list.size()) {
            capture_layout_error = "capture output count " + std::to_string(py_model_outputs.size())
                                   + " must match micro-batch input count " + std::to_string(input_list.size());
        } else {
            int64_t total_rows = 0;
            for (size_t i = 0; i < py_model_outputs.size(); ++i) {
                // A disabled plan still appends one canonical fake lane so the
                // Python micro-batch entry point keeps its fixed two-lane shape.
                // It aliases lane 0 and must not participate in capture layout
                // validation or row accounting.
                if (!split_inputs[i].kv_cache_kernel_block_id.defined()) {
                    continue;
                }
                const auto& output   = py_model_outputs[i].hidden_states;
                capture_layout_error = hidden_state_capture_publisher_->validatePackedLayout(
                    output,
                    input_list[i].input_ids.numel(),
                    input_list[i].input_ids.device(),
                    "capture micro-batch output " + std::to_string(i));
                if (!capture_layout_error.empty()) {
                    break;
                }
                total_rows += output.size(0);
            }
            if (capture_layout_error.empty() && total_rows != inputs.combo_tokens.size(0)) {
                capture_layout_error = "capture micro-batch outputs contain " + std::to_string(total_rows)
                                       + " rows, expected " + std::to_string(inputs.combo_tokens.size(0));
            }
        }
        if (!capture_layout_error.empty()) {
            hidden_state_capture_publisher_->rejectLayout(std::move(capture_layout_error));
            cache_store_write_cycle.finish();
            const auto fallback_device =
                input_list.empty() ? c10::Device(c10::DeviceType::CUDA) : input_list.front().input_ids.device();
            auto fallback_last_hidden = hidden_state_capture_publisher_->makeFallback(
                torch::Tensor(), inputs.combo_tokens.numel(), fallback_device);
            return callForwardPostLayers(fallback_last_hidden, inputs, true, fallback_last_hidden.size(0));
        }
    }

    RTP_LLM_CHECK_WITH_INFO(py_model_outputs.size() == input_list.size(),
                            "py_model_outputs.size:%d != micro_batch_inputs.size:%d",
                            py_model_outputs.size(),
                            input_list.size());

    cache_store_write_cycle.finish();

    // TODO: merge hidden states in one tensor
    torch::Tensor hidden_states;
    if (!micro_batch_plan.enable) {
        RTP_LLM_CHECK_WITH_INFO(py_model_outputs[0].hidden_states.size(0) == inputs.combo_tokens.size(0),
                                "py_model_outputs[0].hidden_states.size(0):%d != inputs.combo_tokens.size(0):%d",
                                py_model_outputs[0].hidden_states.size(0),
                                inputs.combo_tokens.size(0));
        hidden_states = py_model_outputs[0].hidden_states;
    } else {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardMicroBatched(merge)");
        size_t total_tokens = inputs.combo_tokens.size(0);
        size_t hidden_size  = description_.attention_conf.head_num * description_.attention_conf.size_per_head;
        if (capture_hidden_states) {
            hidden_size = static_cast<size_t>(py_model_outputs[0].hidden_states.size(1));
        }
        hidden_states =
            torch::empty({(int64_t)total_tokens, (int64_t)hidden_size},
                         torch::TensorOptions(dataTypeToTorchType(description_.data_type)).device(torch::kCUDA));
        int offset = 0;
        for (int i = 0; i < py_model_outputs.size(); i++) {
            RTP_LLM_CHECK_WITH_INFO(
                offset + py_model_outputs[i].hidden_states.size(0) <= (int)total_tokens,
                "offset + py_model_outputs[i].hidden_states.size(0):%d > inputs.combo_tokens->shape()[0]:%d",
                offset + py_model_outputs[i].hidden_states.size(0),
                total_tokens);
            RTP_LLM_CHECK_WITH_INFO(py_model_outputs[i].hidden_states.size(1) == static_cast<int64_t>(hidden_size),
                                    "micro-batch hidden width %ld does not match expected width %zu",
                                    py_model_outputs[i].hidden_states.size(1),
                                    hidden_size);
            auto slice_size = py_model_outputs[i].hidden_states.size(0);
            hidden_states.slice(0, offset, offset + slice_size).copy_(py_model_outputs[i].hidden_states);
            offset += slice_size;
        }
        RTP_LLM_CHECK_WITH_INFO(offset == (int)total_tokens,
                                "total out hidden size:%d != inputs.combo_tokens->shape()[0]:%d",
                                offset,
                                total_tokens);
    }

    RTP_LLM_LOG_DEBUG("Python object instance forward method called successfully.");

    if (capture_hidden_states) {
        auto last_hidden_states = hidden_state_capture_publisher_->publish(hidden_states,
                                                                           inputs.combo_tokens,
                                                                           inputs.input_lengths,
                                                                           inputs.request_id,
                                                                           inputs.combo_tokens.numel(),
                                                                           "captured hidden-state",
                                                                           input_list.front().input_ids.device());
        return callForwardPostLayers(last_hidden_states, inputs, true, last_hidden_states.size(0));
    }
    // Python forward_micro_batch already applies the final normalization.
    // Skip the C++ final layernorm so non-capture hidden states are not normalized twice.
    return callForwardPostLayers(hidden_states, inputs, true);
}

torch_ext::PyEmbeddingInputs PyWrappedModel::buildPyEmbeddingInputs(const GptModelInputs& inputs) {
    DevicePerfWrapper            wrapper(enable_device_perf_, "py model buildPyEmbeddingInputs");
    torch_ext::PyEmbeddingInputs embedding_inputs;
    if (inputs.combo_tokens_type_ids.defined()) {
        embedding_inputs.combo_tokens_type_ids = inputs.combo_tokens_type_ids.cuda();
    }
    if (inputs.text_tokens_mask.defined()) {
        embedding_inputs.text_tokens_mask = inputs.text_tokens_mask.cuda();
    }
    return embedding_inputs;
}

torch_ext::PyMultimodalInputs PyWrappedModel::buildPyMultimodalInputs(const GptModelInputs& inputs) {
    DevicePerfWrapper             wrapper(enable_device_perf_, "py model buildPyMultimodalInputs");
    torch_ext::PyMultimodalInputs multimodal_input;
    if (inputs.multimodal_features && !inputs.multimodal_features.value().empty()) {
        std::vector<torch::Tensor> multimodal_features;
        for (const auto& feature : inputs.multimodal_features.value()) {
            multimodal_features.emplace_back(feature.cuda());
        }
        multimodal_input.multimodal_features = multimodal_features;
    }
    if (inputs.mm_extra_input && !inputs.mm_extra_input.value().empty()) {
        std::vector<torch::Tensor> mm_extra_input;
        for (const auto& embed : inputs.mm_extra_input.value()) {
            mm_extra_input.emplace_back(embed.cuda());
        }
        multimodal_input.mm_extra_input = mm_extra_input;
    }
    if (inputs.mm_features_locs.defined()) {
        multimodal_input.mm_features_locs = inputs.mm_features_locs.cuda();
    }
    if (inputs.mm_features_spans.defined()) {
        buffer_holder_.hold_host(inputs.mm_features_spans);
        multimodal_input.mm_features_spans = inputs.mm_features_spans.to(torch::kCUDA, /*non_blocking=*/true);
    }
    return multimodal_input;
}

void PyWrappedModel::prepareAttentionInputs(const GptModelInputs& inputs) {
    prepareAttentionInputs(inputs, false);
}

void PyWrappedModel::prepareAttentionInputs(const GptModelInputs& inputs,
                                            bool                  skip_forward_event_sync,
                                            const GptModelInputs* cache_store_host_inputs,
                                            bool                  defer_graph_prepare) {
    RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs");
    PreparedAttentionInputsGuard prepared_guard(prepared_attention_inputs_);
#if USE_PPU
    staged_verify_graph_.reset();
#endif
    d2d_copies_.clear();
    if (pinned_check_remaining_ > 0) {
        --pinned_check_remaining_;
    }

    DevicePerfWrapper            wrapper(enable_device_perf_, "py model prepareAttentionInputs");
    torch_ext::PyAttentionInputs attention_inputs;
    {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(build)");
#if USING_CUDA
        pending_attention_metadata_ = {};
#endif
        attention_inputs = buildPyAttentionInputs(
            inputs, enable_cuda_graph_ && (inputs.is_target_verify || dspark_model_role_ != DSparkModelRole::NONE));
    }
    if (!inputs.warmup && inputs.pd_separation) {
        attention_inputs.cache_store_inputs =
            prepareWriteCacheParams(cache_store_host_inputs != nullptr ? *cache_store_host_inputs : inputs);
        if (attention_inputs.cache_store_inputs.has_value()) {
            attention_inputs.cache_store_writer = cache_store_async_writer_;
        }
    }
    {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(padding_offset)");
        calculatePaddingOffsetDeviceAware(attention_inputs);
        attention_inputs.padding_offset = tensorHoldHostAndToCuda(attention_inputs.padding_offset);
    }
    {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(setup_kv_cache)");
        attention_inputs_by_tag_ = setupKVCacheForAttentionInputs(attention_inputs, inputs);
    }
    attention_inputs_ = std::move(attention_inputs);

    // CRITICAL ORDERING: flush queued H2D copies BEFORE graph_runner_->prepareAttentionInputs.
    // The graph runner internally launches strided D2D copies that READ from these freshly
    // allocated CUDA tensors (e.g. the per-tag kv_cache_kernel_block_id_device); without
    // flushing first, the D2D copies see uninitialized device memory and pollute the capture
    // buffer, which the QKV+RoPE+KVCache kernel then dereferences as block-id pointers →
    // WARP_ILLEGAL_ADDRESS. (Pre-d318b63ea forward() did fusedCopy before
    // graph_runner->forward; the async-prepare extraction split those steps and broke the
    // implicit ordering.)
    {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(fused_h2d)");
        fusedCopy(d2d_copies_);
    }

    graph_state_                         = CudaGraphState();
    generation_prefill_cuda_graph_state_ = CudaGraphState();
    auto empty                           = torch::Tensor();
    // buildPyAttentionInputs() has already copied combo_position_ids to the
    // device.  Keep the top-level PyModelInputs field consistent with the
    // nested attention field: CudaGraphRunner validates and copies the
    // top-level tensor during replay preparation.
    auto  py_model_inputs = PyModelInputs({empty,
                                           empty,
                                           attention_inputs_.combo_position_ids,
                                           torch_ext::PyEmbeddingInputs(),
                                           torch_ext::PyMultimodalInputs(),
                                           attention_inputs_,
                                           attention_inputs_by_tag_,
                                           torch_ext::BertEmbeddingInputs()});
    py_model_inputs.is_fake_stream = inputs.is_fake_stream;
    auto* runner          = selectGraphRunner(attention_inputs_);
    auto& state           = selectGraphState(attention_inputs_);
    state                 = CudaGraphState();
    // Device-only metadata is now produced by forward's graph input nodes.
    // Keep async CPU gathering/H2D staging, and bind the complete copy plan
    // once token/hidden tensors are available at forward.
#if USING_CUDA
    const bool metadata_deferred = pending_attention_metadata_.cu_seqlens != nullptr;
#else
    const bool metadata_deferred = false;
#endif
    if (enable_cuda_graph_ && runner != nullptr && !metadata_deferred
        && (!defer_graph_prepare || runner == generation_prefill_graph_runner_.get())
        && runner->canRun(py_model_inputs, state, CudaGraphCheckMode::PREPARE)) {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(cuda_graph_prepare)");
        runner->prepareAttentionInputs(py_model_inputs, state, skip_forward_event_sync);
    }
    prepared_guard.commit();
}

void PyWrappedModel::updateKVCacheKernelBlockId(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.updateKVCacheKernelBlockId");
    if (!inputs.kv_cache_kernel_block_id.defined() || !prepared_attention_inputs_.load(std::memory_order_acquire)) {
        return;
    }

    d2d_copies_.clear();
    if (attention_inputs_.cache_store_inputs.has_value()) {
        // The prepared attention object contains the first model group's
        // sliced table. Refresh from this update's payload before slicing the
        // new table, rather than reusing a same-shaped but stale snapshot.
        attention_inputs_.cache_store_inputs = prepareWriteCacheParams(inputs);
    }
    attention_inputs_by_tag_ = setupKVCacheForAttentionInputs(attention_inputs_, inputs);
    fusedCopy(d2d_copies_);

    if (enable_cuda_graph_) {
        auto  empty           = torch::Tensor();
        auto  py_model_inputs = PyModelInputs({empty,
                                               empty,
                                               attention_inputs_.combo_position_ids,
                                               torch_ext::PyEmbeddingInputs(),
                                               torch_ext::PyMultimodalInputs(),
                                               attention_inputs_,
                                               attention_inputs_by_tag_,
                                               torch_ext::BertEmbeddingInputs()});
        py_model_inputs.is_fake_stream = inputs.is_fake_stream;
        auto* runner          = selectGraphRunner(attention_inputs_);
        auto& state           = selectGraphState(attention_inputs_);
        if (runner != nullptr && runner->canRun(py_model_inputs, state, CudaGraphCheckMode::PREPARE)) {
            runner->updateKVCacheKernelBlockId(py_model_inputs, state);
        }
    }
}

GptModelOutputs PyWrappedModel::forward(const GptModelInputs& inputs) {
    return forwardImpl(inputs, /*private_draft_stage=*/false);
}

#if USE_PPU
GptModelOutputs PyWrappedModel::forwardProposalAfterInputPreparation(const GptModelInputs&        inputs,
                                                                    const std::function<void()>& wait_for_kv,
                                                                    bool                        identity_lm_rows,
                                                                    bool                        use_captured_sampler) {
    RTP_LLM_CHECK(dspark_model_role_ == DSparkModelRole::PROPOSE);
    return forwardImpl(inputs, /*private_draft_stage=*/false, wait_for_kv, identity_lm_rows, use_captured_sampler);
}

GptModelOutputs PyWrappedModel::tryForwardGuardedProposal(const GptModelInputs&                  inputs,
                                                         const std::function<torch::Tensor()>& queue_vote,
                                                         bool                                  use_captured_sampler,
                                                         const std::function<void()>&           publish_kv) {
    RTP_LLM_CHECK(dspark_model_role_ == DSparkModelRole::PROPOSE);
    return forwardImpl(inputs, false, publish_kv, false, use_captured_sampler, queue_vote);
}

GptModelOutputs PyWrappedModel::forwardVerifyAfterProposal(const GptModelInputs& inputs, const std::function<void()>& join) {
    RTP_LLM_CHECK(inputs.is_target_verify);
    return forwardImpl(inputs, false, join);
}

std::function<void()> PyWrappedModel::stageGuardedVerifyAttention(const GptModelInputs& inputs) {
    RTP_LLM_CHECK(inputs.is_target_verify && !inputs.is_packed_target_verify && !inputs.pd_separation);
    prepareAttentionInputs(inputs, /*skip_forward_event_sync=*/true, nullptr, /*defer_graph_prepare=*/true);
    std::optional<StagedVerifyGraph> staged_graph;
    if (dspark_model_role_ == DSparkModelRole::NONE
        && !inputs.is_fake_stream && !inputs.warmup && inputs.combo_tokens.defined() && inputs.combo_tokens.is_cuda()
        && (!inputs.engram_token_windows.defined() || inputs.engram_token_windows.is_cuda())) {
        auto* runner = dynamic_cast<CudaGraphRunner*>(selectGraphRunner(attention_inputs_));
        CudaGraphState state;
        auto attention = attention_inputs_;
        attention.is_s_padded = true;
        PyModelInputs graph_inputs({inputs.combo_tokens,
                                    inputs.last_hidden_states,
                                    attention.combo_position_ids,
                                    torch_ext::PyEmbeddingInputs(),
                                    torch_ext::PyMultimodalInputs(),
                                    attention,
                                    attention_inputs_by_tag_,
                                    torch_ext::BertEmbeddingInputs()});
        graph_inputs.engram_token_windows = inputs.engram_token_windows;
        if (runner && runner->canRun(graph_inputs, state, CudaGraphCheckMode::PREPARE)
            && state.current_batch_size == state.current_real_graph_bs) {
            py::gil_scoped_acquire gil;
            runner->stageVerifyGraphInputs(
                graph_inputs, state, pending_attention_metadata_.cu_seqlens ? &pending_attention_metadata_ : nullptr);
            staged_graph = StagedVerifyGraph{runner, state.current_real_graph_bs, inputs.combo_tokens};
        }
    }
    // Keep the staged metadata out of the wrapper's active slot until the next
    // selected batch and its EP vote are known. No target graph is launched here.
    discardPreparedAttentionInputs();
    return [this, attention = std::move(attention_inputs_), tags = std::move(attention_inputs_by_tag_),
            metadata = std::exchange(pending_attention_metadata_, {}), staged_graph = std::move(staged_graph)]() mutable {
        attention_inputs_ = std::move(attention);
        attention_inputs_by_tag_ = std::move(tags);
        pending_attention_metadata_ = metadata;
        graph_state_ = CudaGraphState();
        staged_verify_graph_ = std::move(staged_graph);
        prepared_attention_inputs_.store(true, std::memory_order_release);
    };
}

void PyWrappedModel::joinGuardedProposalSubmission(bool require_replay) {
    if (auto* runner = dynamic_cast<CudaGraphRunner*>(graph_runner_.get())) {
        runner->joinGuardedProposalSubmission(require_replay);
    }
    for (auto& budget : dspark_budget_graphs_) {
        if (auto* runner = dynamic_cast<CudaGraphRunner*>(budget.runner.get())) {
            runner->joinGuardedProposalSubmission(require_replay);
        }
    }
}

torch::Tensor PyWrappedModel::queueGuardedProposalVote(const torch::Tensor& local_status) {
    py::gil_scoped_acquire gil;
    auto status = local_status.defined() ? py::cast(local_status) : py::object(py::none());
    return py_model_.attr("queue_guarded_proposal_vote")(status).cast<torch::Tensor>();
}

std::pair<bool, bool> PyWrappedModel::agreeLookaheadSchedule(bool reuse, int64_t batch) {
    py::gil_scoped_acquire gil;
    return py_model_.attr("agree_lookahead_schedule")(reuse, batch).cast<std::pair<bool, bool>>();
}

bool PyWrappedModel::tryPublishLookaheadSchedule(bool reuse, int64_t batch) {
    py::gil_scoped_acquire gil;
    return py_model_.attr("try_publish_lookahead_schedule")(reuse, batch).cast<bool>();
}

std::pair<bool, bool> PyWrappedModel::collectLookaheadSchedule() {
    py::gil_scoped_acquire gil;
    return py_model_.attr("collect_lookahead_schedule")().cast<std::pair<bool, bool>>();
}
#endif

GptModelOutputs PyWrappedModel::forwardImpl(const GptModelInputs&        inputs,
                                            bool                         private_draft_stage,
                                            const std::function<void()>& wait_for_kv,
                                            bool                         identity_lm_rows,
                                            bool                         use_captured_sampler,
                                            const std::function<torch::Tensor()>& guarded_proposal_vote) {
    RTP_LLM_PROFILE_SCOPE("py_model.forward");
#if USE_PPU
    auto staged_verify_graph = std::exchange(staged_verify_graph_, std::nullopt);
#endif

    // Establish the cleanup guard before touching inputs: both the performance
    // wrapper and host-buffer retention can throw. A failed async prepare must
    // never leave the next forward observing stale prepared inputs.
    struct PreparedFlagGuard {
        std::atomic<bool>& flag;
        ~PreparedFlagGuard() {
            flag.store(false, std::memory_order_release);
        }
    } flag_guard{prepared_attention_inputs_};

    if (hidden_state_capture_publisher_) {
        hidden_state_capture_publisher_->beginForward();
    }
    DevicePerfWrapper wrapper(enable_device_perf_, "py model forward");
    holdInputsHostBuffers(inputs);
    const bool capture_hidden_states = shouldCaptureHiddenStates(inputs);
    const auto capture_input_ids     = capture_hidden_states ? inputs.combo_tokens : torch::Tensor();

    const bool has_context_request = inputs.input_lengths.size(0) != inputs.sequence_lengths.size(0);
    // Packed hidden-state collection is eager, not a generation-prefill graph attempt.
    GenerationPrefillCudaGraphStatus generation_prefill_cuda_graph_status =
        !capture_hidden_states && owns_generation_prefill_cuda_graph_ && !is_prefill_cuda_graph_mode_
                && has_context_request ?
            generation_prefill_cuda_graph_init_status_ :
            GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
    std::function<void()> finish_prefill_cache_store;
    const auto finalize_outputs = [&](GptModelOutputs outputs) {
        outputs.generation_prefill_cuda_graph_status = generation_prefill_cuda_graph_status;
        outputs.finish_prefill_cache_store = std::move(finish_prefill_cache_store);
        // Multi-token target verify uses prefill-shaped attention inputs but is a decode step.
        expert_balancer_.step(inputs.warmup, has_context_request && !inputs.is_target_verify);
        return outputs;
    };
    const auto with_context_kv_dependency = [&](GptModelOutputs outputs) {
        // The synchronous consumer must finish this stream before reporting
        // readiness. Microbatch/speculative exits deliberately do not acquire
        // this proof from merely returning a Python forward. Captured hidden
        // states acquire it only after their explicit CP restoration below.
        outputs.context_kv_has_rank_completion_dependency =
            remoteCacheDecodePublicationEnabled() && has_context_request && !inputs.warmup && !inputs.is_target_verify;
        return outputs;
    };

    try {
        RTP_LLM_LOG_DEBUG("Calling forward method on Python object instance.");

        // Models without an interleaved micro-batch entry point use the same
        // regular forward for every topology. The generic splitter currently
        // does not rebase image locations/spans, so image batches also take
        // the regular path rather than passing full-batch metadata to a slice.
        const bool has_multimodal_features =
            inputs.multimodal_features.has_value() && !inputs.multimodal_features->empty();
        if (int(device_props_.enable_layer_micro_batch) && supports_micro_batch_ && !has_multimodal_features) {
            if (guarded_proposal_vote) {
                return {};
            }
            if (wait_for_kv) {
                wait_for_kv();
            }
            return finalize_outputs(forwardMicroBatched(inputs, capture_hidden_states));
        }
        PyContextParallelParams cp_params;
        // CP rewrites rank-local tokens/lengths and publishes device buffers.
        // Cache-store publication describes the original request geometry;
        // retain its existing CPU tensors before that rewrite. Tensor aliases
        // are owned by PyCacheStoreInputs until the async writer finishes.
        GptModelInputs        cache_store_host_inputs;
        const GptModelInputs* cache_store_host_inputs_ptr = nullptr;
        if (device_props_.enable_prefill_cp && has_context_request && !inputs.warmup && inputs.pd_separation) {
            cache_store_host_inputs     = inputs;
            cache_store_host_inputs_ptr = &cache_store_host_inputs;
        }
        if (device_props_.enable_prefill_cp && has_context_request) {
            // CP accepts pure-prefill batches without MTP/speculative hidden states;
            // handleInputs enforces both constraints before mutating the batch.
            context_parallel_processor_->handleInputs(const_cast<GptModelInputs&>(inputs), cp_params);
        }

        torch::Tensor token_ids;
        if (inputs.combo_tokens.device().is_cuda()) {
            token_ids = inputs.combo_tokens;
        } else {
            buffer_holder_.hold_host(inputs.combo_tokens);
            token_ids = inputs.combo_tokens.to(torch::kCUDA, /*non_blocking=*/true);
        }

        torch::Tensor input_hiddens =
            inputs.last_hidden_states.defined() ? inputs.last_hidden_states : torch::empty({0});

        torch::Tensor combo_position_ids = torch::empty({0});
        if (inputs.combo_position_ids.defined()) {
            if (inputs.combo_position_ids.device().is_cuda()) {
                combo_position_ids = inputs.combo_position_ids;
            } else {
                buffer_holder_.hold_host(inputs.combo_position_ids);
                combo_position_ids = inputs.combo_position_ids.to(torch::kCUDA, /*non_blocking=*/true);
            }
        }

        auto embedding_inputs      = buildPyEmbeddingInputs(inputs);
        auto multimodal_inputs     = buildPyMultimodalInputs(inputs);
        auto bert_embedding_inputs = buildBertEmbeddingInputs(inputs);
        if (!prepared_attention_inputs_.load(std::memory_order_acquire)) {
            prepareAttentionInputs(inputs,
                                   /*skip_forward_event_sync=*/true,
                                   cache_store_host_inputs_ptr,
                                   /*defer_graph_prepare=*/true);
        }
        if (device_props_.enable_prefill_cp && has_context_request) {
            attention_inputs_.context_parallel_info = cp_params;
            if (attention_inputs_.cache_store_inputs.has_value()) {
                attention_inputs_.cache_store_inputs->input_lengths_host = cp_params.prefill_actual_input_lengths_cpu;
            }
            for (auto& [tag, tagged_inputs] : attention_inputs_by_tag_) {
                tagged_inputs.context_parallel_info = cp_params;
                if (tagged_inputs.cache_store_inputs.has_value()) {
                    tagged_inputs.cache_store_inputs->input_lengths_host = cp_params.prefill_actual_input_lengths_cpu;
                }
            }
        }
        const bool has_cache_store_work = hasCacheStoreWork(inputs);
        const bool defer_cache_store   = inputs.defer_prefill_cache_store && supportsDeferredPrefillCacheStore()
                                         && !capture_hidden_states && !private_draft_stage && !inputs.is_target_verify;
        auto cache_store_writer = cache_store_async_writer_;
        if (defer_cache_store && has_cache_store_work) {
            if (!prefill_overlap_cache_store_writer_) {
                prefill_overlap_cache_store_writer_ = cache_store_async_writer_->makeSibling();
            }
            // The executor permits only one older output in flight. Its
            // publication can continue on the other independently owned cycle.
            if (use_alternate_prefill_writer_) {
                cache_store_writer = prefill_overlap_cache_store_writer_;
            }
            use_alternate_prefill_writer_ = !use_alternate_prefill_writer_;
            const auto bind_writer = [&](torch_ext::PyAttentionInputs& attn) {
                if (attn.cache_store_inputs) {
                    attn.cache_store_writer = cache_store_writer;
                    attn.cache_store_inputs->host_metadata_ready = true;
                }
            };
            bind_writer(attention_inputs_);
            for (auto& [tag, attn] : attention_inputs_by_tag_) {
                bind_writer(attn);
            }
        }
        CacheStoreWriteCycleGuard cache_store_write_cycle(
            cache_store_writer, has_cache_store_work, track_cache_store_completion_);

        auto py_model_inputs = PyModelInputs({token_ids,
                                              input_hiddens,
                                              combo_position_ids,
                                              embedding_inputs,
                                              multimodal_inputs,
                                              attention_inputs_,
                                              attention_inputs_by_tag_,
                                              bert_embedding_inputs});

        py_model_inputs.capture_hidden_states  = capture_hidden_states;
        py_model_inputs.request_id            = inputs.request_id;
        py_model_inputs.is_fake_stream         = inputs.is_fake_stream;
        py_model_inputs.warmup                 = inputs.warmup;
        py_model_inputs.need_all_logits        = inputs.need_all_logits;
        py_model_inputs.need_all_hidden_states = inputs.need_all_hidden_states;
        py_model_inputs.expert_token_counts    = expert_balancer_.stable_expert_token_counts();
        if (inputs.prefill_replay_token_ids.defined()) {
            buffer_holder_.hold_host(inputs.prefill_replay_token_ids);
            py_model_inputs.prefill_replay_token_ids = inputs.prefill_replay_token_ids;
        }
        if (inputs.engram_token_windows.defined()) {
            buffer_holder_.hold_host(inputs.engram_token_windows);
            py_model_inputs.engram_token_windows = inputs.engram_token_windows.to(torch::kCUDA, /*non_blocking=*/true);
        }
#if USING_CUDA
        if (pending_attention_metadata_.cu_seqlens) {
            // Async preparation can allocate on another stream. These live
            // buffers are now consumed (and metadata outputs written) by the
            // main graph, so their allocations must outlive that use.
            const auto stream = c10::cuda::getCurrentCUDAStream();
            auto       retain = [&stream](const torch::Tensor& tensor) {
                if (tensor.defined() && tensor.is_cuda()) {
                    c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
                }
            };
            const auto& attn = py_model_inputs.attention_inputs;
            for (const auto& tensor : {attn.input_lengths_device,
                                       attn.prefix_lengths_device,
                                       attn.cu_seqlens_device,
                                       attn.cu_kv_seqlens_device,
                                       attn.padding_offset,
                                       attn.sequence_lengths_plus_1_device,
                                       attn.kv_cache_kernel_block_id_device,
                                       attn.kv_cache_block_id_device,
                                       py_model_inputs.input_ids,
                                       py_model_inputs.input_hiddens,
                                       py_model_inputs.combo_position_ids,
                                       py_model_inputs.engram_token_windows}) {
                retain(tensor);
            }
            for (const auto& [tag, tagged] : py_model_inputs.attention_inputs_by_tag) {
                (void)tag;
                retain(tagged.kv_cache_kernel_block_id_device);
                retain(tagged.kv_cache_block_id_device);
            }
        }
#endif
        PyModelOutputs py_model_outputs;
        torch::Tensor  hidden_states;

        // Cast the Python object to PyModelOutputs and extract hidden states
        auto*      graph_runner = selectGraphRunner(py_model_inputs.attention_inputs);
        auto&      graph_state  = selectGraphState(py_model_inputs.attention_inputs);
        bool native_graph_work_available = true;
        if (enable_cuda_graph_ && !guarded_proposal_vote) {
            py::gil_scoped_acquire gil;
            if (py::hasattr(py_model_, "prepare_native_graph_step")) {
                native_graph_work_available =
                    py_model_.attr("prepare_native_graph_step")(py_model_inputs).cast<bool>();
            }
        }
        const bool is_generation_prefill_runner =
            graph_runner != nullptr && graph_runner == generation_prefill_graph_runner_.get();
        if (!capture_hidden_states && owns_generation_prefill_cuda_graph_ && has_context_request
            && generation_prefill_graph_runner_ != nullptr && !is_generation_prefill_runner) {
            generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::MIXED_PREFILL_DECODE_NOT_SUPPORTED;
        }
        const bool can_run_graph = !capture_hidden_states && enable_cuda_graph_ && graph_runner != nullptr
                                   && graph_runner->canRun(py_model_inputs, graph_state);
        torch::Tensor proposal_guard;
        if (guarded_proposal_vote) {
#if USING_CUDA
            auto* cuda_runner = dynamic_cast<CudaGraphRunner*>(graph_runner);
            if (!can_run_graph || !cuda_runner || !cuda_runner->supportsGuardedProposal(graph_state)) {
                pending_attention_metadata_ = {};
                return {};
            }
            proposal_guard = guarded_proposal_vote();
#else
            return {};
#endif
        }
        if (private_draft_stage && (!can_run_graph || !native_graph_work_available)) {
            // The early path may only write into a captured private journal.
            // Leave eager and idle fallback to the normal post-accept caller.
            return {};
        }
        if (!capture_hidden_states && !inputs.warmup && !dspark_graph_budgets_.empty()
            && py_model_inputs.attention_inputs.is_target_verify) {
            RTP_LLM_CHECK_WITH_INFO(
                can_run_graph,
                "DSpARK %s CUDA graph miss: packed=%d batch=%ld query_rows=%ld. "
                "Normal decode requires a captured budget and batch bucket; eager fallback is disabled. "
                "A seeded stream uses the same bounded geometry as the rest of its batch, so a miss here means "
                "the round's width did not match any captured budget.",
                dspark_model_role_ == DSparkModelRole::COMMIT ? "commit" : "target",
                py_model_inputs.attention_inputs.is_packed_target_verify,
                py_model_inputs.attention_inputs.input_lengths.size(0),
                py_model_inputs.input_ids.numel());
        }
        if (!capture_hidden_states && is_generation_prefill_runner && !can_run_graph) {
            generation_prefill_cuda_graph_status =
                graph_state.generation_prefill_status == GenerationPrefillCudaGraphStatus::NOT_REQUESTED ?
                    GenerationPrefillCudaGraphStatus::GRAPH_INPUT_SHAPE_MISMATCH :
                    graph_state.generation_prefill_status;
        }
        if (!native_graph_work_available) {
            if (wait_for_kv) {
                wait_for_kv();
            }
            if (auto* cuda_runner = dynamic_cast<CudaGraphRunner*>(graph_runner)) {
                cuda_runner->discardPreparedAttentionInputs();
            }
#if USING_CUDA
            pending_attention_metadata_ = {};
#endif
            py::gil_scoped_acquire gil;
            py_model_outputs = py_model_.attr("native_graph_idle_output")(py_model_inputs).cast<PyModelOutputs>();
        } else if (can_run_graph) {
            py::gil_scoped_acquire gil;
            RTP_LLM_PROFILE_SCOPE("py_model.forward(cuda_graph)");
            DevicePerfWrapper wrapper(enable_device_perf_, "cuda graph python forward");
            RTP_LLM_LOG_DEBUG(
                "[PyWrappedModel] using CUDA graph forward, is_target_verify=%d, is_prefill=%d, graph_bs=%d",
                py_model_inputs.attention_inputs.is_target_verify,
                py_model_inputs.attention_inputs.is_prefill,
                graph_state.current_real_graph_bs);
            py_model_inputs.attention_inputs.is_s_padded = true;
            std::function<void()> before_replay;
            if (wait_for_kv) {
                before_replay = [&wait_for_kv] {
                    // Publication runs on a worker that also enters Python.
                    py::gil_scoped_release release;
                    wait_for_kv();
                };
            }
            auto forward_graph                           = [&]() {
#if USING_CUDA
                if (auto* cuda_runner = dynamic_cast<CudaGraphRunner*>(graph_runner)) {
                    bool inputs_staged = false;
#if USE_PPU
                    inputs_staged = staged_verify_graph && staged_verify_graph->runner == cuda_runner
                                    && staged_verify_graph->bucket == graph_state.current_real_graph_bs
                                    && staged_verify_graph->input_ids.is_same(py_model_inputs.input_ids);
                    if (inputs_staged) {
                        RTP_LLM_PROFILE_SCOPE("py_model.use_staged_verify_graph_inputs");
                    }
#endif
                    return cuda_runner->forward(py_model_inputs,
                                                graph_state,
                                                pending_attention_metadata_.cu_seqlens ? &pending_attention_metadata_ :
                                                                                         nullptr,
                                                before_replay,
                                                proposal_guard,
                                                inputs_staged);
                }
                invokeBuildAttentionInputMetadata(pending_attention_metadata_,
                                                  cuda_graph::graphGetCurrentStream().stream());
#endif
                if (before_replay) {
                    before_replay();
                }
                return graph_runner->forward(py_model_inputs, graph_state);
            };
            if (const auto index = selectDSparkGraphIndex(py_model_inputs.attention_inputs)) {
                const auto& budget = dspark_graph_budgets_[*index];
                RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                    "py_model.dspark_graph(role=%s,budget=%d,batch=%d,logical_rows=%d,graph_rows=%d)",
                    dspark_model_role_ == DSparkModelRole::COMMIT ? "commit" : "target",
                    budget.budget,
                    graph_state.current_batch_size,
                    graph_state.seq_len_sum,
                    graph_state.current_real_graph_bs * budget.tokensPerBatch());
                py_model_outputs = forward_graph();
            } else {
                py_model_outputs = forward_graph();
            }
#if USE_PPU
            if (guarded_proposal_vote && !py_model_outputs.hidden_states.defined()) {
                pending_attention_metadata_ = {};
                return {};
            }
#endif
            if (py::hasattr(py_model_, "note_native_graph_replay")) {
                py_model_.attr("note_native_graph_replay")();
            }
#if USING_CUDA
            pending_attention_metadata_ = {};
#endif
            if (is_generation_prefill_runner) {
                generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::REPLAYED;
            }
            RTP_LLM_LOG_DEBUG("[PyWrappedModel] CUDA graph forward completed");
        } else {
            if (wait_for_kv) {
                wait_for_kv();
            }
#if USING_CUDA
            // Shape/backend eligibility is decided after building the inputs.
            // An eager fallback must materialize the same metadata first.
            invokeBuildAttentionInputMetadata(pending_attention_metadata_,
                                              cuda_graph::graphGetCurrentStream().stream());
            pending_attention_metadata_ = {};
#endif
            // Preserve the already gathered/CP-shuffled CPU storage for an
            // optional CPU lookup, without a CUDA-to-host round trip. This
            // fresh PyModelInputs is request-local; graph, decode and target
            // verify paths leave the sidecar undefined. Keep the CUDA history
            // above unchanged for the normal GPU path and graph contract.
            if (py_model_inputs.attention_inputs.is_prefill && !py_model_inputs.attention_inputs.is_target_verify
                && !py_model_inputs.attention_inputs.is_cuda_graph && inputs.engram_token_windows.defined()
                && inputs.engram_token_windows.device().is_cpu()) {
                py_model_inputs.engram_token_windows_host = inputs.engram_token_windows;
#if USE_PPU
                static const auto host_metadata = prefillFlagOverride("RTP_V41_PPU_LOCAL_PREFILL_HOST_METADATA");
                static const bool host_control =
                    prefillFlagOverride("RTP_V41_PPU_PREFILL_HOST_CONTROL").value_or(false);
                const bool v41 = !description_.attention_conf.v41_kv_source_layer_ids.empty();
                const bool check_host_tokens = host_control || (v41 && host_metadata.value_or(true));
                const auto& windows = inputs.engram_token_windows;
                if (check_host_tokens && !inputs.is_fake_stream && inputs.combo_tokens.device().is_cpu()
                    && !py_model_inputs.attention_inputs.context_parallel_info.has_value()
                    && windows.dim() == 2 && windows.size(1) > 0 && windows.size(0) == inputs.combo_tokens.numel()) {
                    py_model_inputs.engram_current_tokens_checked =
                        torch::equal(windows.select(1, 0), inputs.combo_tokens.flatten());
                }
#endif
            }
            py::gil_scoped_acquire gil;
            RTP_LLM_PROFILE_SCOPE("py_model.forward(normal)");
            DevicePerfWrapper wrapper(enable_device_perf_, "normal forward");
            RTP_LLM_LOG_DEBUG("[PyWrappedModel] using normal forward, is_target_verify=%d, is_prefill=%d",
                              py_model_inputs.attention_inputs.is_target_verify,
                              py_model_inputs.attention_inputs.is_prefill);
            held_attn_pyobj_ = py_model_.attr("prepare_fmha_impl")(py_model_inputs, false);
            auto outputs     = py_forward_method_(py_model_inputs, held_attn_pyobj_);
            py_model_outputs = outputs.cast<PyModelOutputs>();
        }

        if (private_draft_stage) {
            cache_store_write_cycle.finish();
            return {};
        }
        if (capture_hidden_states || dspark_model_role_ == DSparkModelRole::PROPOSE) {
            // Capture owns its explicit output buffer. The proposal head reads
            // its graph output on the replay stream before the next replay, so
            // it also needs no intermediate hidden-state clone.
            hidden_states = py_model_outputs.hidden_states;
        } else {
            hidden_states = py_model_outputs.hidden_states.clone();
        }

        if (defer_cache_store) {
            const auto publication =
                std::make_shared<CacheStoreWriteCycleGuard>(std::move(cache_store_write_cycle));
            finish_prefill_cache_store = [publication] { publication->drain(); };
        } else {
            cache_store_write_cycle.finish();
        }

        RTP_LLM_LOG_DEBUG("Python object instance forward method called successfully.");
        auto attach_mtp_target_hidden_states = [&py_model_outputs](GptModelOutputs outputs) {
            if (py_model_outputs.mtp_target_hidden_states.defined()) {
                outputs.mtp_target_hidden_states = py_model_outputs.mtp_target_hidden_states;
            }
            // Own this round's scalar output: graph buckets share capture storage
            // that a later replay can overwrite after this forward returns.
            if (py_model_outputs.dspark_confidence_hidden_logits.defined()) {
                outputs.dspark_confidence_hidden_logits = py_model_outputs.dspark_confidence_hidden_logits.clone();
            }
            return outputs;
        };
        if (dspark_model_role_ != DSparkModelRole::NONE) {
            if (dspark_model_role_ == DSparkModelRole::PROPOSE) {
                if (use_captured_sampler && py_model_outputs.dspark_draft_tokens.defined()) {
                    RTP_LLM_PROFILE_SCOPE("py_model.forward(captured_dspark_proposal_sampler)");
                    GptModelOutputs outputs;
                    // Verify input assembly takes ownership before the next
                    // Proposal can overwrite this capture-owned result.
                    outputs.dspark_draft_tokens = py_model_outputs.dspark_draft_tokens;
                    outputs.logits = py_model_outputs.logits;
                    return finalize_outputs(std::move(outputs));
                }
                // Python returns normalized [B*gamma, hidden_dim]. Reuse the
                // regular C++ lm_head and TP logits gather for every proposal
                // row; the speculative executor owns only Markov sampling.
                return finalize_outputs(
                    attach_mtp_target_hidden_states(
                        callForwardPostLayers(
                            hidden_states, inputs, true, -1, py_model_outputs.logits, identity_lm_rows)));
            }
            // Commit only updates the draft KV cache and has no logits
            // consumer. Preserve its row-aligned hidden output for the common
            // CUDA graph contract without running lm_head.
            GptModelOutputs outputs;
            outputs.hidden_states     = hidden_states;
            outputs.all_hidden_states = hidden_states;
            return finalize_outputs(attach_mtp_target_hidden_states(std::move(outputs)));
        }
        if (capture_hidden_states) {
            auto        capture_input_lengths  = inputs.input_lengths;
            int64_t     capture_expected_rows  = capture_input_ids.numel();
            std::string capture_layout_context = "captured hidden-state";

            // Every TP rank must agree before any rank publishes or consumes a
            // fallback. This is intentionally the single capture-layout
            // collective for this forward: CP validates its rank-local output
            // here and restores it only after the status has been reduced;
            // non-CP uses the same mechanism instead of letting a non-owner
            // silently return a zero fallback while TP0 publishes.
            {
                RTP_LLM_PROFILE_SCOPE("py_model.capture_layout_status");
                auto local_layout_error = hidden_state_capture_publisher_->validatePackedLayout(
                    hidden_states, token_ids.numel(), token_ids.device(), "captured hidden-state");
                auto layout_status =
                    torch::tensor({local_layout_error.empty() ? int32_t{1} : int32_t{0}},
                                  torch::TensorOptions().dtype(torch::kInt32).device(token_ids.device()));
                if (device_props_.tp_size > 1) {
                    layout_status = execAllReduce({layout_status, ReduceOp::Min, false, ParallelMode::TP}).buffer;
                }
                if (!local_layout_error.empty() || layout_status.item<int32_t>() == 0) {
                    if (local_layout_error.empty()) {
                        local_layout_error = "captured hidden-state layout contract violation on another TP rank";
                    }
                    hidden_state_capture_publisher_->rejectLayout(std::move(local_layout_error));
                    auto fallback_last_hidden = hidden_state_capture_publisher_->makeFallback(
                        hidden_states, capture_input_ids.numel(), token_ids.device());
                    return finalize_outputs(attach_mtp_target_hidden_states(
                        callForwardPostLayers(fallback_last_hidden, inputs, true, fallback_last_hidden.size(0))));
                }
            }

            if (device_props_.enable_prefill_cp && has_context_request) {
                RTP_LLM_PROFILE_SCOPE("py_model.capture_cp_restore");
                capture_expected_rows =
                    static_cast<int64_t>(context_parallel_processor_->handleOutputs(hidden_states, inputs, cp_params));
                capture_layout_context = "context parallel restored captured hidden-state";
                capture_input_lengths  = cp_params.prefill_actual_input_lengths_cpu;
            }
            auto last_hidden_states = hidden_state_capture_publisher_->publish(hidden_states,
                                                                               capture_input_ids,
                                                                               capture_input_lengths,
                                                                               inputs.request_id,
                                                                               capture_expected_rows,
                                                                               capture_layout_context,
                                                                               token_ids.device());
            auto outputs            = attach_mtp_target_hidden_states(
                callForwardPostLayers(last_hidden_states, inputs, true, last_hidden_states.size(0)));
            if (device_props_.enable_prefill_cp || device_props_.tp_size == 1) {
                outputs = with_context_kv_dependency(std::move(outputs));
            }
            return finalize_outputs(std::move(outputs));
        }
        if (device_props_.enable_prefill_cp && has_context_request) {
            if (!inputs.need_all_logits && !inputs.need_all_hidden_states) {
                context_parallel_processor_->handleOutputsLastHidden(hidden_states, inputs, cp_params);
                return finalize_outputs(with_context_kv_dependency(
                    attach_mtp_target_hidden_states(forwardPostLayersLastHidden(hidden_states, inputs))));
            }
            size_t num_valid_tokens = context_parallel_processor_->handleOutputs(hidden_states, inputs, cp_params);
            // Dense Q=4 Verify is tagged as context input. At TP=1 its even
            // per-request rows need neither CP padding nor reordering, so the
            // graph's local logits already follow the restored hidden rows.
            const auto graph_logits =
                device_props_.tp_size == 1 && inputs.is_target_verify && !inputs.is_packed_target_verify
                        && py_model_outputs.logits.defined()
                        && static_cast<int64_t>(num_valid_tokens) == py_model_outputs.logits.size(0) ?
                    py_model_outputs.logits :
                    torch::Tensor();
            return finalize_outputs(with_context_kv_dependency(
                attach_mtp_target_hidden_states(
                    callForwardPostLayers(hidden_states, inputs, true, num_valid_tokens, graph_logits))));
        }
        auto outputs = attach_mtp_target_hidden_states(
            callForwardPostLayers(hidden_states, inputs, true, -1, py_model_outputs.logits));
        if (device_props_.tp_size == 1) {
            outputs = with_context_kv_dependency(std::move(outputs));
        }
        return finalize_outputs(std::move(outputs));

    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("Python error during forward call on Python instance: %s", e.what());
        throw std::runtime_error(std::string("pybind11 error during forward call on Python instance: ") + e.what());
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("C++ error during forward call on Python instance: %s", e.what());
        throw std::runtime_error(std::string("C++ error during forward call on Python instance: ") + e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("An unknown error occurred during forward call on Python instance.");
        throw std::runtime_error("An unknown error occurred during forward call on Python instance.");
    }
}

// --- Methods absorbed from GptModel ---

static torch::Tensor
sliceKvCacheBlockIdByBatch(const torch::Tensor& kv_cache_block_id, size_t batch_offset, size_t batch_size) {
    if (!kv_cache_block_id.defined()) {
        return torch::Tensor();
    }
    if (kv_cache_block_id.dim() == 2) {
        return kv_cache_block_id.narrow(0, batch_offset, batch_size);
    }
    if (kv_cache_block_id.dim() == 3) {
        // [group, batch, max_blocks] → narrow on dim 1
        auto sliced = kv_cache_block_id.narrow(1, batch_offset, batch_size);
        if (sliced.is_contiguous()) {
            return sliced;
        }
        if (sliced.device().is_cpu() && kv_cache_block_id.is_pinned()) {
            // Materialization must preserve the fused host-to-device copy contract.
            auto result = torch::empty(sliced.sizes(), sliced.options().pinned_memory(true));
            result.copy_(sliced);
            return result;
        }
        return sliced.contiguous();
    }
    return kv_cache_block_id;
}

torch::Tensor PyWrappedModel::tpSyncEmbeddingOrLogits(const torch::Tensor& input) {
    RTP_LLM_PROFILE_SCOPE("py_model.tpSyncEmbeddingOrLogits");
    const auto tp_size     = device_props_.tp_size;
    const auto tp_rank     = device_props_.tp_rank;
    const auto rows        = input.size(0);
    const auto cols        = input.size(1);
    const auto local_numel = input.numel();
    auto       all_data    = torch::empty({rows, cols * (int64_t)tp_size}, input.options());
    // Copy local data into the correct rank position
    auto all_data_flat = all_data.reshape({rows * cols * (int64_t)tp_size});
    auto input_flat    = input.reshape({local_numel});
    all_data_flat.slice(0, local_numel * tp_rank, local_numel * (tp_rank + 1)).copy_(input_flat);
    execAllGather({{all_data}});
    cudaCheckLastError();
    // Transpose [tp_size, batch, hidden] -> [batch, tp_size, hidden] -> [batch, hidden * tp_size]
    auto transposed = all_data.reshape({(int64_t)tp_size, rows, cols})
                          .permute({1, 0, 2})
                          .contiguous()
                          .reshape({rows, cols * (int64_t)tp_size});
    cudaCheckLastError();
    return transposed;
}

GptModelOutputs PyWrappedModel::forwardPostLayers(torch::Tensor         hidden,
                                                  const bool            has_context_request,
                                                  const bool            need_all_logits,
                                                  const torch::Tensor&  lm_output_indexes,
                                                  bool                  enable_sp,
                                                  size_t                token_num,
                                                  const GptModelInputs& inputs,
                                                  torch::Tensor         merged_eagle3_hidden,
                                                  bool                  skip_final_layernorm,
                                                  torch::Tensor         graph_logits,
                                                  bool                  identity_lm_rows) {
    DevicePerfWrapper wrapper(enable_device_perf_, "forwardPostLayers");
    if (enable_sp && device_props_.tp_size > 1) {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(sp_all_gather)");
        auto ag_tensor =
            torch::empty({(int64_t)(hidden.size(0) * device_props_.tp_size), hidden.size(1)}, hidden.options());
        size_t m                 = ag_tensor.size(0);
        int    m_split           = device_props_.m_split;
        size_t overlap_comm_type = device_props_.overlap_comm_type;
        if (overlap_comm_type == 1 && m_split > 0) {
            size_t token_idx    = 0;
            size_t ag_token_idx = 0;
            size_t m_chunk      = m / m_split;
            if (m > 128) {
                m_chunk = (m / m_split + 127) & ~127;
            }
            while (token_idx < m) {
                const auto micro_batch_tokens    = std::min(m - token_idx, m_chunk);
                const auto ag_micro_batch_tokens = micro_batch_tokens / device_props_.tp_size;
                auto       micro_batch_recv_t    = ag_tensor.narrow(0, token_idx, micro_batch_tokens);
                auto       micro_ag_send_t       = hidden.narrow(0, ag_token_idx, ag_micro_batch_tokens);
                execAllGather({{micro_batch_recv_t}, ParallelMode::TP, {micro_ag_send_t}, false});
                token_idx += micro_batch_tokens;
                ag_token_idx += ag_micro_batch_tokens;
            }
        } else {
            execAllGather({{ag_tensor}, ParallelMode::TP, {hidden}, false});
        }

        size_t pad_mod_num = device_props_.tp_size * max((size_t)1, device_props_.m_split);
        if (token_num % pad_mod_num != 0) {
            hidden = ag_tensor.slice(0, 0, token_num).contiguous();
        } else {
            hidden = ag_tensor;
        }
    }

    if (weights_.final_layernorm && !skip_final_layernorm) {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(final_layernorm)");
        const auto& norm_w = *weights_.final_layernorm;
        const auto  eps    = description_.layernorm_eps;
        if (description_.norm_type == NormType::rmsnorm) {
            auto variance = hidden.to(torch::kFloat32).pow(2).mean(-1, /*keepdim=*/true);
            hidden        = hidden * torch::rsqrt(variance + eps);
            if (norm_w.gamma.defined()) {
                hidden = hidden * norm_w.gamma;
            }
        } else {
            auto normalized_shape = std::vector<int64_t>{hidden.size(-1)};
            auto beta             = norm_w.beta.defined() ? norm_w.beta : torch::Tensor();
            hidden                = torch::layer_norm(hidden, normalized_shape, norm_w.gamma, beta, eps);
        }
    }
    printTorchTensorData(hidden, "final_hidden");

    if (inputs.skip_lm_head) {
        return {torch::Tensor(), torch::Tensor(), hidden};
    }

    const auto& lm_head = weights_.lm_head;

    if (lm_head) {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(lm_head)");
        if (description_.output_vocab_size > 0) {
            const auto gather_world_size = static_cast<size_t>(device_props_.tp_size);
            RTP_LLM_CHECK_WITH_INFO(description_.output_vocab_padded_size >= description_.output_vocab_size,
                                    "invalid output vocabulary layout: K=%zu, P=%zu",
                                    description_.output_vocab_size,
                                    description_.output_vocab_padded_size);
            RTP_LLM_CHECK_WITH_INFO(description_.output_vocab_padded_size % gather_world_size == 0,
                                    "output vocabulary padded size %zu is not divisible by gather world size %zu",
                                    description_.output_vocab_padded_size,
                                    gather_world_size);
            const auto expected_local_rows = description_.output_vocab_padded_size / gather_world_size;
            RTP_LLM_CHECK_WITH_INFO(lm_head->kernel.dim() == 2
                                        && static_cast<size_t>(lm_head->kernel.size(0)) == expected_local_rows,
                                    "output vocabulary LM head rows mismatch: expected %zu, got %ld",
                                    expected_local_rows,
                                    lm_head->kernel.dim() > 0 ? lm_head->kernel.size(0) : -1);
        }
        printTorchTensorData(lm_output_indexes, "lm_output_indexes");

        const bool select_rows = has_context_request && !need_all_logits;
        const bool full_graph_rows = identity_lm_rows && graph_logits.defined() && select_rows
                                     && hidden.is_contiguous() && lm_output_indexes.numel() == hidden.size(0);
        torch::Tensor lm_indices;
        torch::Tensor last_hidden;
        if ((select_rows || need_all_logits) && !full_graph_rows) {
            buffer_holder_.hold_host(lm_output_indexes);
            lm_indices = lm_output_indexes.to(torch::kCUDA, /*non_blocking=*/true).to(torch::kLong);
        }
        if (full_graph_rows) {
            // Keep round ownership while the capture reuses its hidden buffer.
            last_hidden = hidden.clone();
        } else if (select_rows) {
            RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(index_select_last_hidden)");
            last_hidden = torch::index_select(hidden, 0, lm_indices);
        } else {
            last_hidden = hidden;
        }

        printTorchTensorData(last_hidden, "last_hidden");

        torch::Tensor logits;
        if (graph_logits.defined()) {
            // DSpark proposal/verify use context-style lengths. The head
            // scores every graph row; apply the same row selection as above.
            RTP_LLM_CHECK_WITH_INFO(!enable_sp && skip_final_layernorm
                                        && graph_logits.is_cuda() && graph_logits.dim() == 2
                                        && graph_logits.size(0) == hidden.size(0)
                                        && graph_logits.size(1) == lm_head->kernel.size(0)
                                        && graph_logits.device() == last_hidden.device()
                                        && (graph_logits.scalar_type() == torch::kFloat32
                                            || (dspark_model_role_ == DSparkModelRole::PROPOSE
                                                && graph_logits.scalar_type() == torch::kBFloat16)),
                                    "invalid precomputed decode graph logits: context=%d all=%d sp=%d normalized=%d "
                                    "rows=%ld/%ld vocab=%ld/%ld dtype=%d role=%d",
                                    has_context_request,
                                    need_all_logits,
                                    enable_sp,
                                    skip_final_layernorm,
                                    graph_logits.dim() == 2 ? graph_logits.size(0) : -1,
                                    hidden.size(0),
                                    graph_logits.dim() == 2 ? graph_logits.size(1) : -1,
                                    lm_head->kernel.size(0),
                                    static_cast<int>(graph_logits.scalar_type()),
                                    static_cast<int>(dspark_model_role_));
            // Preserve the sampler's FP32 API and ownership across replays.
            if (select_rows) {
#if USE_PPU && USING_CUDA
                static const bool use_proposal_sampler_graph = [] {
                    const auto* value = std::getenv("RTP_V41_PPU_DSPARK_PROPOSAL_SAMPLER_GRAPH_LOGITS");
                    return value != nullptr && std::strcmp(value, "1") == 0;
                }();
                if (use_proposal_sampler_graph && dspark_model_role_ == DSparkModelRole::PROPOSE
                    && device_props_.tp_size == 1 && !inputs.warmup && !inputs.is_fake_stream
                    && graph_logits.scalar_type() == torch::kFloat32 && proposal_logits_buffer_.defined()
                    && graph_logits.device() == proposal_logits_buffer_.device()
                    && graph_logits.size(1) == proposal_logits_buffer_.size(1)
                    && lm_output_indexes.numel() <= proposal_logits_buffer_.size(0)
                    && (description_.output_vocab_size == 0
                        || description_.output_vocab_size == static_cast<size_t>(graph_logits.size(1)))) {
                    RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(proposal_sampler_graph_logits)");
                    // Match the eager Proposal output address used by the
                    // existing greedy sampler graph. Keep FP32 row selection.
                    logits = proposal_logits_buffer_.narrow(0, 0, lm_output_indexes.numel());
                    if (full_graph_rows) {
                        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(proposal_identity_logits)");
                        logits.copy_(graph_logits, /*non_blocking=*/true);
                    } else {
                        at::index_select_out(logits, graph_logits, 0, lm_indices);
                    }
                } else
#endif
                {
                    logits = full_graph_rows ? graph_logits.to(torch::kFloat32, false, true) :
                                               torch::index_select(graph_logits, 0, lm_indices).to(torch::kFloat32);
                }
            } else {
                logits = graph_logits.to(torch::kFloat32, /*non_blocking=*/false, /*copy=*/true);
            }
        } else {
            RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(lm_head_mm)");
#if USING_CUDA
            if (lm_head->kernel.dtype() == torch::kBFloat16) {
                const auto output = !need_all_logits && proposal_logits_buffer_.defined()
                                            && last_hidden.size(0) <= proposal_logits_buffer_.size(0) ?
                                        proposal_logits_buffer_.narrow(0, 0, last_hidden.size(0)) :
                                        torch::Tensor();
                logits            = torch_ext::cublas_gemm_bf16_bf16_fp32_out(
                    last_hidden.to(torch::kBFloat16), lm_head->kernel, output);
            } else
#endif
            {
                logits = torch::mm(last_hidden.to(lm_head->kernel.dtype()), lm_head->kernel.t()).to(torch::kFloat32);
            }
        }

        GptModelOutputs outputs;
        // Internal warmup/system-prefix requests have no selected token and do not score.
        if (custom_output_enabled_ && has_context_request && inputs.custom_output_indexes.defined()
            && inputs.custom_output_indexes.numel() > 0) {
            try {
                auto context_rows = torch::index_select(hidden, 0, customOutputIndexes(inputs));
                // C++ RMSNorm may promote hidden to FP32; heads use the model
                // activation dtype. Cast only selected rows, leaving LM logits unchanged.
                outputs.custom_output = runCustomOutput(context_rows.to(dataTypeToTorchType(description_.data_type)));
            } catch (const std::exception& error) {
                outputs.custom_output_error = error.what();
                RTP_LLM_LOG_ERROR("custom output processor failed: %s", outputs.custom_output_error.c_str());
            }
        }
        printTorchTensorData(logits, "logits");
        if (device_props_.tp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(tp_sync_logits)");
            logits = tpSyncEmbeddingOrLogits(logits);
        }
        if (description_.output_vocab_size > 0) {
            RTP_LLM_CHECK_WITH_INFO(logits.dim() == 2
                                        && static_cast<size_t>(logits.size(1)) == description_.output_vocab_padded_size,
                                    "output vocabulary gathered width mismatch: expected %zu, got %ld",
                                    description_.output_vocab_padded_size,
                                    logits.dim() > 1 ? logits.size(1) : -1);
            logits = logits.narrow(1, 0, description_.output_vocab_size).contiguous();
        }
        if (check_nan_) {
            RTP_LLM_CHECK_WITH_INFO(!torch::isnan(last_hidden).any().item<bool>(), "NAN detected in last_hidden");
            RTP_LLM_CHECK_WITH_INFO(!torch::isnan(logits).any().item<bool>(), "NAN detected in logits");
        }
        outputs.logits            = logits;
        outputs.hidden_states     = last_hidden;
        outputs.all_hidden_states = hidden;
        if (need_all_logits) {
            RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(need_all_logits_index)");
            outputs.all_logits = logits;
            outputs.logits     = torch::index_select(logits, 0, lm_indices);
        } else if (merged_eagle3_hidden.defined()) {
            outputs.all_hidden_states = merged_eagle3_hidden;
        }
        return outputs;
    } else {
        return {torch::Tensor(), torch::Tensor(), hidden};
    }
}

GptModelOutputs PyWrappedModel::forwardPostLayersLastHidden(torch::Tensor hidden, const GptModelInputs& inputs) {
    // `hidden` is already the lm_output_indexes-selected, post-final-layernorm rows
    // ([num_lm, hidden_size]) gathered by handleOutputsLastHidden. Mirror the CP
    // exit's existing tail: skip the final layernorm (the CP path passes
    // skip_final_layernorm=true) and the lm_output_indexes index_select (already
    // applied during the gather), then run lm_head and TP-sync the logits.
    DevicePerfWrapper wrapper(enable_device_perf_, "forwardPostLayersLastHidden");
    if (inputs.skip_lm_head) {
        return {torch::Tensor(), torch::Tensor(), hidden};
    }

    const auto& lm_head = weights_.lm_head;
    if (!lm_head) {
        return {torch::Tensor(), torch::Tensor(), hidden};
    }
    printTorchTensorData(hidden, "last_hidden");

    torch::Tensor last_hidden = hidden;
    torch::Tensor logits;
    {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayersLastHidden(lm_head_mm)");
#if USING_CUDA
        if (lm_head->kernel.dtype() == torch::kBFloat16) {
            logits = torch_ext::cublas_gemm_bf16_bf16_fp32(last_hidden.to(torch::kBFloat16), lm_head->kernel);
        } else
#endif
        {
            logits = torch::mm(last_hidden.to(lm_head->kernel.dtype()), lm_head->kernel.t()).to(torch::kFloat32);
        }
    }
    printTorchTensorData(logits, "logits");
    if (device_props_.tp_size > 1) {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayersLastHidden(tp_sync_logits)");
        logits = tpSyncEmbeddingOrLogits(logits);
    }
    if (check_nan_) {
        RTP_LLM_CHECK_WITH_INFO(!torch::isnan(last_hidden).any().item<bool>(), "NAN detected in last_hidden");
        RTP_LLM_CHECK_WITH_INFO(!torch::isnan(logits).any().item<bool>(), "NAN detected in logits");
    }
    // 3rd field (all_hidden_states) is the small [num_lm, hidden_size] — the whole
    // point of this path is to never materialize the full [seq, hidden] sequence.
    return {logits, last_hidden, last_hidden, torch::Tensor(), torch::Tensor()};
}

MicroBatchPlan PyWrappedModel::planMicroBatches(const GptModelInputs& inputs) {
    if (!int(device_props_.enable_layer_micro_batch)) {
        RTP_LLM_LOG_DEBUG("micro batch disable when enable_layer_micro_batch is false");
        return {false, {}};
    }

    const auto&  input_lengths      = inputs.input_lengths;
    const auto&  sequence_lengths   = inputs.sequence_lengths;
    const size_t decoder_batch_size = sequence_lengths.size(0);
    const size_t context_batch_size = input_lengths.size(0) - decoder_batch_size;
    // TODO(async): layer micro-batch planning still needs host lengths for
    // split arithmetic. Keep the CPU mirror explicit while model inputs stay CUDA.
    const auto input_lengths_host = input_lengths.is_cuda() ? input_lengths.cpu().pin_memory() : input_lengths;
    const auto input_lengths_ptr  = input_lengths_host.data_ptr<int32_t>();

    if (decoder_batch_size + context_batch_size < 2) {
        RTP_LLM_LOG_DEBUG("micro batch disable when batch size %ld is less than 2",
                          decoder_batch_size + context_batch_size);
        return {false, {}};
    }

    if (context_batch_size && decoder_batch_size) {
        if (layer_num_ == 1) {
            size_t total_token_num = decoder_batch_size;
            for (size_t i = 0; i < context_batch_size; i++) {
                total_token_num += input_lengths_ptr[i + decoder_batch_size];
            }
            RTP_LLM_LOG_DEBUG("total_token_num %ld, decode_batch_size %ld, context_batch_size %ld",
                              total_token_num,
                              decoder_batch_size,
                              context_batch_size);
            size_t context_batch_0_size = 0;
            size_t context_batch_1_size = 0;
            size_t decode_batch_0_size  = 0;
            size_t decode_batch_1_size  = 0;
            if (total_token_num > decoder_batch_size * 2) {
                decode_batch_0_size        = decoder_batch_size;
                decode_batch_1_size        = 0;
                size_t acc_token_num       = decoder_batch_size;
                size_t context_split_point = 0;
                for (context_split_point = 0; context_split_point < context_batch_size; context_split_point++) {
                    acc_token_num += input_lengths_ptr[context_split_point + decoder_batch_size];
                    if (acc_token_num * 2 >= total_token_num) {
                        break;
                    }
                }
                context_batch_0_size = context_split_point;
                context_batch_1_size = context_batch_size - context_split_point;
            } else {
                decode_batch_0_size  = total_token_num / 2;
                decode_batch_1_size  = decoder_batch_size - total_token_num / 2;
                context_batch_0_size = 0;
                context_batch_1_size = context_batch_size;
            }
            RTP_LLM_LOG_DEBUG("split [c]%d:[d]%d in micro batch 0 and [c]%d:[d]%d in micro batch 1",
                              context_batch_0_size,
                              decode_batch_0_size,
                              context_batch_1_size,
                              decode_batch_1_size);
            return MicroBatchPlan{
                true, {{context_batch_0_size, decode_batch_0_size}, {context_batch_1_size, decode_batch_1_size}}};
        } else {
            RTP_LLM_LOG_DEBUG("split context in micro batch 0, decode in micro batch 1 disabled!");
            return {false, {}};
        }
    }

    const size_t batch_size_to_split = context_batch_size ? context_batch_size : decoder_batch_size;
    const size_t micro_batch_0_size  = (batch_size_to_split + 1) / 2;
    const size_t micro_batch_1_size  = batch_size_to_split - micro_batch_0_size;

    RTP_LLM_LOG_DEBUG("split micro batch size %ld, %ld", micro_batch_0_size, micro_batch_1_size);
    return context_batch_size ? MicroBatchPlan{true, {{micro_batch_0_size, 0}, {micro_batch_1_size, 0}}} :
                                MicroBatchPlan{true, {{0, micro_batch_0_size}, {0, micro_batch_1_size}}};
}

std::pair<std::vector<GptModelInputs>, std::vector<TokenSliceInfo>>
PyWrappedModel::splitInputsIntoMicroBatches(const GptModelInputs& inputs, const MicroBatchPlan& micro_batch_plan) {
    std::vector<GptModelInputs> micro_batch_inputs;
    std::vector<TokenSliceInfo> token_slice_recipes;
    size_t                      sliced_token_idx       = 0;
    size_t                      sliced_lm_output_index = 0;
    size_t                      sliced_batch_idx       = 0;
    size_t                      decode_batch_idx       = 0;
    size_t                      prefill_batch_idx      = 0;
    // TODO(async): micro-batch token slicing still computes CPU scalar sums.
    // Convert explicitly and keep all sliced GptModelInputs device-resident.
    const auto  input_lengths_host = inputs.input_lengths.defined() && inputs.input_lengths.is_cuda() ?
                                         inputs.input_lengths.cpu().pin_memory() :
                                         inputs.input_lengths;
    const auto* input_lengths_ptr  = input_lengths_host.defined() ? input_lengths_host.data_ptr<int32_t>() : nullptr;

    if (!micro_batch_plan.enable) {
        RTP_LLM_LOG_DEBUG("micro batch disable when enable is false, use fake");
        micro_batch_inputs.push_back(inputs);

        GptModelInputs fake_inputs;
        fake_inputs.kv_cache_block_id = torch::Tensor();
        fake_inputs.combo_tokens =
            inputs.combo_tokens.numel() == 0 ? inputs.combo_tokens : inputs.combo_tokens.narrow(0, 0, 1);
        if (inputs.engram_token_windows.defined()) {
            fake_inputs.engram_token_windows = inputs.engram_token_windows.numel() == 0 ?
                                                   inputs.engram_token_windows :
                                                   inputs.engram_token_windows.narrow(0, 0, 1);
        }
        fake_inputs.input_lengths    = torch::ones({1}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
        fake_inputs.sequence_lengths = torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
        fake_inputs.prefix_lengths   = torch::zeros({1}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
        micro_batch_inputs.push_back(fake_inputs);
    } else {
        for (size_t i = 0; i < micro_batch_plan.batch_infos.size(); ++i) {
            const auto& p_micro_batch_size = micro_batch_plan.batch_infos[i].prefill_num;
            const auto& d_micro_batch_size = micro_batch_plan.batch_infos[i].decoder_num;
            RTP_LLM_LOG_DEBUG(
                "micro batch index %ld, prefill size %ld, decode size %ld", i, p_micro_batch_size, d_micro_batch_size);

            if (d_micro_batch_size && p_micro_batch_size) {
                GptModelInputs micro_model_inputs = inputs;
                size_t         total_batch_size   = d_micro_batch_size + p_micro_batch_size;
                RTP_LLM_LOG_DEBUG("d and p slice from %ld %ld %ld %ld",
                                  sliced_token_idx,
                                  sliced_batch_idx,
                                  decode_batch_idx,
                                  prefill_batch_idx);
                micro_model_inputs.input_lengths = inputs.input_lengths.narrow(0, sliced_batch_idx, total_batch_size);
                micro_model_inputs.sequence_lengths =
                    inputs.sequence_lengths.narrow(0, decode_batch_idx, d_micro_batch_size);
                micro_model_inputs.kv_cache_block_id =
                    sliceKvCacheBlockIdByBatch(inputs.kv_cache_block_id, sliced_batch_idx, total_batch_size);
                micro_model_inputs.kv_cache_kernel_block_id =
                    sliceKvCacheBlockIdByBatch(inputs.kv_cache_kernel_block_id, sliced_batch_idx, total_batch_size);
                micro_model_inputs.prefix_lengths =
                    inputs.prefix_lengths.narrow(0, prefill_batch_idx, p_micro_batch_size);
                micro_model_inputs.attention_mask =
                    inputs.attention_mask.defined() ?
                        inputs.attention_mask.narrow(0, sliced_batch_idx, total_batch_size) :
                        torch::Tensor();
                int32_t slice_token_num = std::accumulate(input_lengths_ptr + sliced_batch_idx + d_micro_batch_size,
                                                          input_lengths_ptr + sliced_batch_idx + total_batch_size,
                                                          0)
                                          + d_micro_batch_size;
                int32_t slice_lm_output_num = total_batch_size;
                micro_model_inputs.lm_output_indexes =
                    inputs.lm_output_indexes.narrow(0, sliced_lm_output_index, slice_lm_output_num);
                micro_model_inputs.combo_tokens = inputs.combo_tokens.narrow(0, sliced_token_idx, slice_token_num);
                if (inputs.engram_token_windows.defined()) {
                    micro_model_inputs.engram_token_windows =
                        inputs.engram_token_windows.narrow(0, sliced_token_idx, slice_token_num);
                }
                micro_model_inputs.request_id = inputs.request_id.defined() ?
                                                    inputs.request_id.narrow(0, prefill_batch_idx, p_micro_batch_size) :
                                                    torch::Tensor();
                micro_model_inputs.request_pd_separation =
                    inputs.request_pd_separation.defined() ?
                        inputs.request_pd_separation.narrow(0, prefill_batch_idx, p_micro_batch_size) :
                        torch::Tensor();
                micro_model_inputs.cache_keys = inputs.cache_keys.defined() ?
                                                    inputs.cache_keys.narrow(0, prefill_batch_idx, p_micro_batch_size) :
                                                    torch::Tensor();

                token_slice_recipes.emplace_back(TokenSliceInfo{sliced_token_idx, (size_t)slice_token_num});

                micro_batch_inputs.push_back(micro_model_inputs);

                sliced_lm_output_index += slice_lm_output_num;
                sliced_token_idx += slice_token_num;
                sliced_batch_idx += total_batch_size;
                prefill_batch_idx += p_micro_batch_size;
                decode_batch_idx += d_micro_batch_size;
                RTP_LLM_LOG_DEBUG(
                    "micro batch %ld sliced context and decode, batch idx %ld, token idx %ld, prefill batch idx %d, decode batch idx %d",
                    i,
                    sliced_batch_idx,
                    sliced_token_idx,
                    prefill_batch_idx,
                    decode_batch_idx);
            } else if (d_micro_batch_size) {
                GptModelInputs micro_model_inputs = inputs;
                RTP_LLM_LOG_DEBUG("d slice from %ld %ld %ld", sliced_token_idx, sliced_batch_idx, decode_batch_idx);
                micro_model_inputs.combo_tokens = inputs.combo_tokens.narrow(0, sliced_token_idx, d_micro_batch_size);
                if (inputs.engram_token_windows.defined()) {
                    micro_model_inputs.engram_token_windows =
                        inputs.engram_token_windows.narrow(0, sliced_token_idx, d_micro_batch_size);
                }
                micro_model_inputs.input_lengths = inputs.input_lengths.narrow(0, sliced_batch_idx, d_micro_batch_size);
                micro_model_inputs.sequence_lengths =
                    inputs.sequence_lengths.narrow(0, decode_batch_idx, d_micro_batch_size);
                micro_model_inputs.attention_mask =
                    inputs.attention_mask.defined() ?
                        inputs.attention_mask.narrow(0, sliced_batch_idx, d_micro_batch_size) :
                        torch::Tensor();
                micro_model_inputs.kv_cache_block_id =
                    sliceKvCacheBlockIdByBatch(inputs.kv_cache_block_id, sliced_batch_idx, d_micro_batch_size);
                micro_model_inputs.kv_cache_kernel_block_id =
                    sliceKvCacheBlockIdByBatch(inputs.kv_cache_kernel_block_id, sliced_batch_idx, d_micro_batch_size);
                micro_model_inputs.prefix_lengths =
                    torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
                micro_model_inputs.lm_output_indexes =
                    inputs.lm_output_indexes.narrow(0, sliced_batch_idx, d_micro_batch_size);

                token_slice_recipes.emplace_back(TokenSliceInfo{sliced_token_idx, d_micro_batch_size});

                micro_batch_inputs.push_back(micro_model_inputs);

                sliced_token_idx += d_micro_batch_size;
                sliced_batch_idx += d_micro_batch_size;
                decode_batch_idx += d_micro_batch_size;
                sliced_lm_output_index += d_micro_batch_size;
                RTP_LLM_LOG_DEBUG("micro batch %ld sliced decode, batch idx %ld, token idx %ld",
                                  i,
                                  sliced_batch_idx,
                                  sliced_token_idx);
            } else {
                GptModelInputs micro_model_inputs = inputs;
                RTP_LLM_LOG_DEBUG("p slice from %ld %ld %ld", sliced_token_idx, sliced_batch_idx, prefill_batch_idx);
                micro_model_inputs.input_lengths = inputs.input_lengths.narrow(0, sliced_batch_idx, p_micro_batch_size);
                micro_model_inputs.kv_cache_block_id =
                    sliceKvCacheBlockIdByBatch(inputs.kv_cache_block_id, sliced_batch_idx, p_micro_batch_size);
                micro_model_inputs.kv_cache_kernel_block_id =
                    sliceKvCacheBlockIdByBatch(inputs.kv_cache_kernel_block_id, sliced_batch_idx, p_micro_batch_size);
                micro_model_inputs.prefix_lengths =
                    inputs.prefix_lengths.narrow(0, prefill_batch_idx, p_micro_batch_size);
                micro_model_inputs.attention_mask =
                    inputs.attention_mask.defined() ?
                        inputs.attention_mask.narrow(0, sliced_batch_idx, p_micro_batch_size) :
                        torch::Tensor();
                micro_model_inputs.sequence_lengths =
                    torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
                int32_t slice_token_num = std::accumulate(
                    input_lengths_ptr + sliced_batch_idx, input_lengths_ptr + sliced_batch_idx + p_micro_batch_size, 0);
                int32_t slice_lm_output_num = p_micro_batch_size;
                micro_model_inputs.lm_output_indexes =
                    inputs.lm_output_indexes.narrow(0, sliced_lm_output_index, slice_lm_output_num);
                micro_model_inputs.combo_tokens = inputs.combo_tokens.narrow(0, sliced_token_idx, slice_token_num);
                if (inputs.engram_token_windows.defined()) {
                    micro_model_inputs.engram_token_windows =
                        inputs.engram_token_windows.narrow(0, sliced_token_idx, slice_token_num);
                }
                micro_model_inputs.request_id = inputs.request_id.defined() ?
                                                    inputs.request_id.narrow(0, prefill_batch_idx, p_micro_batch_size) :
                                                    torch::Tensor();
                micro_model_inputs.request_pd_separation =
                    inputs.request_pd_separation.defined() ?
                        inputs.request_pd_separation.narrow(0, prefill_batch_idx, p_micro_batch_size) :
                        torch::Tensor();
                micro_model_inputs.cache_keys = inputs.cache_keys.defined() ?
                                                    inputs.cache_keys.narrow(0, prefill_batch_idx, p_micro_batch_size) :
                                                    torch::Tensor();

                token_slice_recipes.emplace_back(TokenSliceInfo{sliced_token_idx, (size_t)slice_token_num});

                micro_batch_inputs.push_back(micro_model_inputs);
                sliced_lm_output_index += slice_lm_output_num;
                sliced_token_idx += slice_token_num;
                sliced_batch_idx += p_micro_batch_size;
                prefill_batch_idx += p_micro_batch_size;
                RTP_LLM_LOG_DEBUG("micro batch %ld sliced context, batch idx %ld, token idx %ld",
                                  i,
                                  sliced_batch_idx,
                                  sliced_token_idx);
            }
        }
    }
    return {micro_batch_inputs, token_slice_recipes};
}

void PyWrappedModel::holdInputsHostBuffers(const GptModelInputs& inputs) {
    buffer_holder_.hold_host(inputs.combo_tokens);
    buffer_holder_.hold_host(inputs.input_lengths);
    buffer_holder_.hold_host(inputs.sequence_lengths);
    buffer_holder_.hold_host(inputs.lm_output_indexes);
    buffer_holder_.hold_host(inputs.prefix_lengths);

    buffer_holder_.hold_host(inputs.combo_position_ids);
    buffer_holder_.hold_host(inputs.combo_tokens_type_ids);

    buffer_holder_.hold_host(inputs.last_hidden_states);

    buffer_holder_.hold_host(inputs.attention_mask);
    buffer_holder_.hold_host(inputs.kv_cache_block_id);
    buffer_holder_.hold_host(inputs.kv_cache_group_types);
    buffer_holder_.hold_host(inputs.kv_cache_update_mapping);
    if (inputs.multimodal_features.has_value()) {
        for (auto& mm_feature : inputs.multimodal_features.value()) {
            buffer_holder_.hold_host(mm_feature);
        }
    }

    buffer_holder_.hold_host(inputs.text_tokens_mask);
    buffer_holder_.hold_host(inputs.mm_features_locs);
    buffer_holder_.hold_host(inputs.engram_token_windows);
    buffer_holder_.hold_host(inputs.mm_features_spans);

    if (inputs.input_embeddings.has_value()) {
        for (auto& input_embedding : inputs.input_embeddings.value()) {
            buffer_holder_.hold_host(input_embedding);
        }
    }
    buffer_holder_.hold_host(inputs.input_embeddings_locs);

    buffer_holder_.hold_host(inputs.request_id);
    buffer_holder_.hold_host(inputs.request_pd_separation);
    buffer_holder_.hold_host(inputs.cache_keys);
}

}  // namespace rtp_llm
