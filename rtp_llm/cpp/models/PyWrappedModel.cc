#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/cuda_graph/prepared_attention_inputs_guard.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagTokenLayout.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/utils/DebugUtils.h"
#include "rtp_llm/cpp/utils/utils.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <mutex>
#include <utility>
#include <vector>
#include <unordered_set>
#include "rtp_llm/cpp/pybind/PyUtils.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#if USING_CUDA
#include <c10/cuda/CUDAStream.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/attention_input_metadata.h"
#include <c10/cuda/CUDACachingAllocator.h>
#endif

using namespace std;

namespace rtp_llm {

namespace {

/** Record metadata readiness after these copies, independently of the per-layer KV events. */
torch::Tensor toHostAsync(const torch::Tensor& tensor, bool& has_d2h) {
    if (!tensor.defined() || !tensor.is_cuda()) {
        return tensor;
    }
    auto host = torch::empty(tensor.sizes(), tensor.options().device(torch::kCPU).pinned_memory(true));
    host.copy_(tensor, /*non_blocking=*/true);
    has_d2h = true;
    return host;
}

// Snapshot caller-owned lengths. Only a private allocation failure is recoverable;
// a failed device copy must reach the owner-fatal broadcast.
torch::Tensor captureHostLengths(const torch::Tensor& lengths) {
    torch::Tensor host;
    try {
        host = torch::empty(lengths.sizes(), lengths.options().device(torch::kCPU).pinned_memory(true));
    } catch (const c10::OutOfMemoryError&) {
        return {};
    } catch (const std::bad_alloc&) {
        return {};
    }
    // trySubmit can refuse before recording any event. Complete the D2H
    // before handing over ownership, including on stale/queue-full drops.
    host.copy_(lengths, /*non_blocking=*/false);
    return host;
}

/** Pair init() with a full drain on exceptional exits. On the normal tracked
 * path, finish submissions here and leave publication completion and error
 * handling to the caller. */
class CacheStoreWriteCycleGuard {
public:
    CacheStoreWriteCycleGuard(const std::shared_ptr<CacheStoreAsyncWriter>& writer,
                              bool                                          has_work,
                              bool                                          track_store_completions):
        writer_(writer), active_(has_work && writer != nullptr), track_store_completions_(track_store_completions) {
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

    /** Tracked cycles leave publication completion and error handling to the
     * caller; untracked cycles finish here. */
    void finish() {
        if (!active_) {
            return;
        }
        if (track_store_completions_) {
            writer_->sealSubmissions();
            active_ = false;
        } else {
            active_ = false;
            writer_->waitAllDone();
        }
    }

    CacheStoreWriteCycleGuard(const CacheStoreWriteCycleGuard&)            = delete;
    CacheStoreWriteCycleGuard& operator=(const CacheStoreWriteCycleGuard&) = delete;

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

std::optional<DSparkCapturedCapacity> PyWrappedModel::capturedDSparkCapacity(int64_t batch) const {
    if (!dspark_capacity_query_width_ || dspark_budget_graphs_.size() != 1 || !dspark_budget_graphs_[0].runner) {
        return std::nullopt;
    }
    return dspark_budget_graphs_[0].runner->capturedDSparkCapacity(batch);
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
    if (dspark_capacity_query_width_ && attention_inputs.is_packed_target_verify) {
        const auto geometry = capturedDSparkCapacity(attention_inputs.input_lengths.size(0));
        const auto plan     = geometry ? makeDSparkCapacityPlan(*geometry,
                                                            attention_inputs.input_lengths.size(0),
                                                            dspark_capacity_query_width_ - 1) :
                                         std::nullopt;
        return plan && isDSparkCapacityShape(*plan, tokens) ? std::optional<size_t>{0} : std::nullopt;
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
        py::gil_scoped_acquire gil;
        held_attn_pyobj_   = py::object();
        py_forward_method_ = py::object();
        dspark_budget_graphs_.clear();
        py_lm_head_module_ = py::object();
        generation_prefill_graph_runner_.reset();
        if (graph_runner_ && graph_runner_->captureSessionMayBeDirty()) (void)graph_runner_.release();
        else graph_runner_.reset();
        if (py_model_ && py::hasattr(py_model_, "close")) {
            if (owns_py_model_) {
                py_model_.attr("close")();
            }
            py_model_ = py::object();
        } else {
            // Construction never completed; drop our reference while the GIL is held.
            py_model_ = py::object();
        }
    } catch (const std::exception& e) {
        // A failed drain must keep its storage owner alive. Never let member
        // destruction decrement this handle after the GIL guard has unwound.
        py_lm_head_module_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("PyWrappedModel construction cleanup failed: %s", e.what());
    } catch (...) {
        py_lm_head_module_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("PyWrappedModel construction cleanup failed with unknown exception");
    }
}

void PyWrappedModel::releaseBuffers() {
    if (graph_runner_) {
        graph_runner_->invalidateDecodeContinuation();
    }
    if (held_attn_pyobj_.ptr()) {
        py::gil_scoped_acquire gil;
        held_attn_pyobj_ = py::object();
    }
    // TensorHolder release point (PyWrappedModel): advances model-internal
    // host staging buffers from tensorHoldHostAndToCuda()/holdInputsHostBuffers().
    buffer_holder_.release();
}

torch::Tensor PyWrappedModel::getMtpTargetHiddenStates(int64_t num_tokens) {
    if (!py_model_ || !has_py_mtp_target_hidden_getter_) {
        return torch::Tensor();
    }
    py::gil_scoped_acquire gil;
    py::object             result = py_model_.attr("get_mtp_target_hidden_states")(num_tokens);
    return result.is_none() ? torch::Tensor() : result.cast<torch::Tensor>();
}

torch::Tensor PyWrappedModel::getMtpLastHiddenStates(int64_t num_tokens) {
    if (!py_model_) {
        return torch::Tensor();
    }
    if (!has_py_mtp_last_hidden_getter_) {
        if (!cp_mtp_last_hidden_states_.defined()) {
            return torch::Tensor();
        }
        const auto rows = num_tokens < 0 ? cp_mtp_last_hidden_states_.size(0) : num_tokens;
        RTP_LLM_CHECK_WITH_INFO(rows <= cp_mtp_last_hidden_states_.size(0),
                                "requested %ld CP MTP last-hidden rows from %ld retained rows",
                                rows,
                                cp_mtp_last_hidden_states_.size(0));
        return cp_mtp_last_hidden_states_.narrow(0, 0, rows);
    }
    py::gil_scoped_acquire gil;
    py::object             result = py_model_.attr("get_mtp_last_hidden_states")(num_tokens);
    return result.is_none() ? torch::Tensor() : result.cast<torch::Tensor>();
}

bool PyWrappedModel::hasMtpTargetHiddenBuffer() const {
    return has_mtp_hidden_buffer_;
}

void PyWrappedModel::loadMtpIndexerTopk(const torch::Tensor& topk) {
    py::gil_scoped_acquire gil;
    py_model_.attr("load_mtp_indexer_topk")(topk);
}

torch::Tensor PyWrappedModel::snapshotMtpIndexerTopk(int64_t batch_size) {
    py::gil_scoped_acquire gil;
    return py_model_.attr("snapshot_mtp_indexer_topk")(batch_size).cast<torch::Tensor>();
}

PyWrappedModel::~PyWrappedModel() {
    auto release_raw = [this]() noexcept {
        held_attn_pyobj_.release(); py_forward_method_.release(); py_lm_head_module_.release(); py_model_.release();
    };
    try {
        py::gil_scoped_acquire gil;
        held_attn_pyobj_   = py::object();
        py_forward_method_ = py::object();
        py_lm_head_module_ = py::object();
        if (hidden_state_capture_publisher_) {
            hidden_state_capture_publisher_->flushAndClose();
            hidden_state_capture_publisher_.reset();
        }
        dspark_budget_graphs_.clear();
        generation_prefill_graph_runner_.reset();
        if (graph_runner_ && graph_runner_->captureSessionMayBeDirty()) (void)graph_runner_.release();
        else graph_runner_.reset();
        // Runners retain Python methods and graph-owned tensors. Drain and
        // destroy them before releasing the model object they reference.
        if (py_model_ && py::hasattr(py_model_, "close")) {
            if (owns_py_model_) {
                py_model_.attr("close")();
            }
            py_model_ = py::object();
        } else {
            py_model_.release();
        }
        RTP_LLM_LOG_INFO("PyWrappedModel destroyed, Python object instance released.");
    } catch (const py::error_already_set& e) {
        release_raw();
        RTP_LLM_LOG_ERROR("Python error during PyWrappedModel destruction: %s", e.what());
    } catch (const std::exception& e) {
        release_raw();
        RTP_LLM_LOG_ERROR("C++ error during PyWrappedModel destruction: %s", e.what());
    } catch (...) {
        release_raw();
        RTP_LLM_LOG_ERROR("Unknown error during PyWrappedModel destruction");
    }
}

bool PyWrappedModel::initializeHiddenStateCapturePlan(const GptModelInitParams& params) {
    // Called once by every corresponding TP wrapper, including locally disabled ranks.
    // The constructor holds the GIL; Python validation must finish before releasing it.
    const auto& layers = params.hidden_state_capture_layer_ids;
    const bool enabled = !layers.empty();
    auto& error = hidden_state_capture_initialization_error_;
    bool capable = false;
    if (enabled) {
        try {
            // hasattr may clear descriptor exceptions, including fatal failures.
            capable = py_model_.attr("supports_hidden_state_capture").cast<bool>();
        } catch (const py::error_already_set& e) {
            // Reuse the capture policy, including typed OOM/device/communication failures.
            // Failure to classify is itself fatal; never continue a collective after it.
            if (e.matches(PyExc_MemoryError) || !e.matches(PyExc_Exception)) {
                throw;
            }
            auto policy = py::module_::import("rtp_llm.models_py.model_desc.hidden_state_capture");
            if (policy.attr("is_fatal_capture_error")(e.value()).cast<bool>()) {
                throw;
            }
            error = e.what();
        } catch (const py::cast_error& e) {
            error = e.what();
        }
        if (error.empty() && !capable) {
            error = "configured Python model does not support hidden-state capture";
        }
        if (params.hidden_size <= 0) {
            error = "hidden-state capture requires a positive hidden size";
        }
        if (params.hidden_state_capture_dtype != HiddenStateCaptureDtype::BF16
            && params.hidden_state_capture_dtype != HiddenStateCaptureDtype::FP8_E4M3) {
            error = "unsupported hidden-state capture dtype: "
                    + std::to_string(static_cast<int>(params.hidden_state_capture_dtype));
        }
#if USING_ROCM
        if (params.hidden_state_capture_dtype == HiddenStateCaptureDtype::FP8_E4M3) {
            error = "TorchSpec hidden-state capture does not support FP8 on ROCm because TorchSpec stores "
                    "float8_e4m3fn, while ROCm requires float8_e4m3fnuz";
        }
#endif
        std::unordered_set<int64_t> unique_layers;
        for (const auto layer : layers) {
            if (layer < 0 || static_cast<size_t>(layer) >= layer_num_) {
                error = "hidden-state capture layer id is outside the model";
            } else if (!unique_layers.insert(layer).second) {
                error = "hidden-state capture layer ids must be unique; duplicate id " + std::to_string(layer);
            }
        }
    }

    if (device_props_.tp_size > 1) {
        py::gil_scoped_release release;
        // exec* acquires the GIL for its Python callbacks. CPU results are ready to
        // inspect on return; no Python objects are accessed in this scope.
        const auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
        auto summary = torch::tensor({int64_t(enabled), int64_t(!error.empty())}, options);
        summary = execAllReduce({summary, ReduceOp::Max, ParallelMode::TP}).buffer;
        if (summary.data_ptr<int64_t>()[0] == 0) {
            return false;
        }
        if (summary.data_ptr<int64_t>()[1] != 0) {
            if (error.empty()) {
                error = "hidden-state capture plan is invalid on another TP rank";
            }
        } else {
            auto local_header = torch::tensor({int64_t(enabled),
                                               static_cast<int64_t>(layers.size()),
                                               static_cast<int64_t>(params.hidden_state_capture_dtype),
                                               params.hidden_size,
                                               static_cast<int64_t>(description_.data_type),
                                               int64_t(capable)}, options);
            auto root_header = local_header.clone();
            execBroadcast({{root_header}, 0, ParallelMode::TP});
            const int64_t root_count = root_header.data_ptr<int64_t>()[1];
            // Only the shared header determines payload shape and collective order.
            auto root_layers = torch::empty({root_count}, options);
            if (root_count > 0 && static_cast<int64_t>(layers.size()) == root_count) {
                std::copy(layers.begin(), layers.end(), root_layers.data_ptr<int64_t>());
            }
            if (root_count > 0) {
                execBroadcast({{root_layers}, 0, ParallelMode::TP});
            }
            const bool matches = torch::equal(local_header, root_header)
                                 && static_cast<int64_t>(layers.size()) == root_count
                                 && (root_count == 0
                                     || std::equal(layers.begin(), layers.end(), root_layers.data_ptr<int64_t>()));
            auto agreement = torch::tensor({int32_t(matches)}, torch::TensorOptions().dtype(torch::kInt32));
            agreement = execAllReduce({agreement, ReduceOp::Min, ParallelMode::TP}).buffer;
            if (agreement.item<int32_t>() == 0) {
                error = "hidden-state capture TP plan mismatch (enabled, ordered layers, dtype, hidden size, "
                        "model dtype or capability)";
            }
        }
    }
    if (!error.empty()) {
        RTP_LLM_LOG_ERROR("Disabling hidden-state capture without changing serving: %s", error.c_str());
        return false;
    }
    return enabled;
}

bool PyWrappedModel::shouldCaptureHiddenStates(const GptModelInputs& inputs) {
    if (!inputs.capture_hidden_states || inputs.warmup || inputs.is_fake_stream || !hidden_state_capture_publisher_) {
        return false;
    }

    // Gather admits every candidate/reservation and tpSyncModelInputs broadcasts
    // the root capture bit. Only that decision controls Python capture geometry.
    // An owner failure or cancellation after admission may drop submission, but
    // must not make TP ranks diverge or add another device-side consensus.
    (void)hidden_state_capture_publisher_->shouldPublish();
    return true;
}

HiddenStateCaptureAdmissionResult PyWrappedModel::tryReserveHiddenStateCapture(int64_t request_id,
                                                                               int64_t valid_tokens) {
    if (!hidden_state_capture_publisher_) {
        if (hidden_state_capture_metrics_reporter_) {
            RtpLLMHiddenStateCaptureMetricsCollector collector;
            collector.admission_rejected_qps = true;
            collector.skip_reason = RtpLLMHiddenStateCaptureMetricsCollector::SkipReason::UNAVAILABLE;
            hidden_state_capture_metrics_reporter_
                ->report<RtpLLMHiddenStateCaptureMetrics, RtpLLMHiddenStateCaptureMetricsCollector>(nullptr, &collector);
        }
        return {ErrorCode::EXECUTION_EXCEPTION,
                hidden_state_capture_initialization_error_.empty() ? "hidden-state capture publisher is unavailable" :
                                                                     hidden_state_capture_initialization_error_};
    }
    try {
        return hidden_state_capture_publisher_->tryReserve(request_id, valid_tokens);
    } catch (const std::bad_alloc&) {
        // tryReserve's generation-bound token rolls back its own insertion. An
        // ID-only discard here could cancel another generation's reservation.
        return {ErrorCode::EXECUTION_EXCEPTION, "capture OOM"};
    }
}

ServingDeviceHealthPtr PyWrappedModel::servingDeviceHealth() const {
    return hidden_state_capture_publisher_ ? hidden_state_capture_publisher_->servingDeviceHealth() : nullptr;
}

ErrorInfo PyWrappedModel::discardHiddenStateCapture(const GptModelInputs& inputs, const std::string& reason) {
    // This cancellation is intentionally over the model-input request IDs. The
    // normal gather gate admits capture only when every participating context
    // stream is a candidate with a reservation; direct test callers must model
    // the same reservation contract before setting capture_hidden_states.
    RTP_LLM_LOG_WARNING("[PyWrappedModel] dropping hidden-state capture side path: %s", reason.c_str());
    if (device_props_.tp_rank != 0 || !hidden_state_capture_publisher_ || !inputs.request_id.defined()
        || !inputs.request_id.device().is_cpu() || inputs.request_id.scalar_type() != torch::kInt64
        || inputs.request_id.layout() != torch::kStrided) {
        return {ErrorCode::EXECUTION_EXCEPTION, reason};
    }
    const auto request_ids = inputs.request_id.contiguous();
    for (int64_t i = 0; i < request_ids.numel(); ++i) {
        hidden_state_capture_publisher_->discardReserved(request_ids.data_ptr<int64_t>()[i]);
    }
    return {ErrorCode::EXECUTION_EXCEPTION, reason};
}

// Helper function to build PyAttentionInputs from GptModelInputs
torch_ext::PyAttentionInputs PyWrappedModel::buildPyAttentionInputs(const GptModelInputs& inputs,
                                                                    bool                  defer_device_metadata) {
    RTP_LLM_PROFILE_SCOPE("py_model.buildPyAttentionInputs");
    deferred_context_total_kv_length_ = false;
    torch_ext::PyAttentionInputs py_attn_inputs;
    if (const auto* replay = inputs.targetLinearReplay()) {
        py_attn_inputs.linear_replay = *replay;
    }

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
    auto resolve_host_shadow = [](const torch::Tensor& h, const torch::Tensor& src) {
        if (h.defined() && h.is_cpu() && (!src.defined() || h.numel() == src.numel()))
            return h.scalar_type() == torch::kInt32 && h.is_contiguous() ? h : h.to(torch::kInt32).contiguous();
        return (src.defined() && !src.is_cuda()) ? src : torch::Tensor();
    };
    torch::Tensor prefix_lengths_host_shadow   = resolve_host_shadow(inputs.prefix_lengths_host, py_attn_inputs.prefix_lengths);
    torch::Tensor input_lengths_host_shadow    = resolve_host_shadow(inputs.input_lengths_host, py_attn_inputs.input_lengths);
    torch::Tensor sequence_lengths_host_shadow = resolve_host_shadow(inputs.sequence_lengths_host, py_attn_inputs.sequence_lengths);
#if !USING_CUDA
    auto lift_host = [&](torch::Tensor& t, const torch::Tensor& shadow) {
        if (t.defined() && t.is_cuda()) t = shadow.defined() ? shadow : normalize_i32(t.cpu());
    };
    lift_host(py_attn_inputs.prefix_lengths, prefix_lengths_host_shadow);
    lift_host(py_attn_inputs.sequence_lengths, sequence_lengths_host_shadow);
    lift_host(py_attn_inputs.input_lengths, input_lengths_host_shadow);
#endif
    if (py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.is_cuda()) {
        py_attn_inputs.prefix_lengths_device = py_attn_inputs.prefix_lengths;
    } else if (prefix_lengths_host_shadow.defined()) {
        py_attn_inputs.prefix_lengths_device = tensorHoldHostAndToCuda(prefix_lengths_host_shadow);
    } else {
        py_attn_inputs.prefix_lengths_device = to_device_i32(py_attn_inputs.prefix_lengths);
    }
    if (py_attn_inputs.input_lengths.defined() && !py_attn_inputs.input_lengths.is_cuda()
        && py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.is_cuda()) {
        py_attn_inputs.prefix_lengths =
            prefix_lengths_host_shadow.defined() ? prefix_lengths_host_shadow : normalize_i32(py_attn_inputs.prefix_lengths.cpu());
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
    py_attn_inputs.input_lengths_device  = to_device_i32(py_attn_inputs.input_lengths);
    py_attn_inputs.prefix_lengths_host   = prefix_lengths_host_shadow;
    py_attn_inputs.input_lengths_host    = input_lengths_host_shadow;
    py_attn_inputs.sequence_lengths_host = sequence_lengths_host_shadow;
    py_attn_inputs.mtp_indexer_seed_rows = to_device_i32(inputs.lm_output_indexes);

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
    py_attn_inputs.is_draft_extend = inputs.is_draft_extend;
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
        }
#if USING_CUDA
        else if (enable_cuda_graph_ && !inputs.warmup && py_attn_inputs.is_target_verify
                 && py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.numel() > 0
                 && py_attn_inputs.prefix_lengths.is_cuda()) {
            py_attn_inputs.context_total_kv_length = py_attn_inputs.total_tokens;
            deferred_context_total_kv_length_      = true;
        }
#endif
        else {
            // Preserve the host scalar contract for generic attention backends.
            // Precomputed sums, CPU prefixes, and host shadows need no GPU reduction.
            int64_t prefix_sum = 0;
            if (py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.numel() > 0) {
                if (inputs.prefix_lengths_sum >= 0) {
                    prefix_sum = inputs.prefix_lengths_sum;
                } else if (!py_attn_inputs.prefix_lengths.is_cuda() || prefix_lengths_host_shadow.defined()) {
                    auto hp = prefix_lengths_host_shadow.defined() ?
                                  prefix_lengths_host_shadow :
                                  (py_attn_inputs.prefix_lengths.scalar_type() == torch::kInt32 ?
                                       py_attn_inputs.prefix_lengths.contiguous() :
                                       py_attn_inputs.prefix_lengths.to(torch::kCPU, torch::kInt32).contiguous());
                    const auto* p = hp.data_ptr<int32_t>();
                    for (int64_t i = 0; i < hp.numel(); ++i) {
                        prefix_sum += p[i];
                    }
                } else {
                    prefix_sum = py_attn_inputs.prefix_lengths.sum().item<int64_t>();
                }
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
        if (!py_attn_inputs.prefix_lengths.is_cuda()) {
            // A CUDA input length can accompany a host prefix on MTP prefix
            // hits. Its device mirror is a deferred H2D destination: fill it
            // on this stream before the metadata kernel reads it.
            fusedCopy(d2d_copies_);
            d2d_copies_.clear();
        }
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
        py_attn_inputs.total_tokens = 0;
        const int64_t need_len      = batch_size + 1;
        if (!cached_decode_zeros_device_.defined() || cached_decode_zeros_device_.numel() < need_len) {
            cached_decode_zeros_device_ = torch::zeros({std::max<int64_t>(need_len, 64)}, cuda_i32);
        }
        auto cached_zeros                   = cached_decode_zeros_device_.narrow(0, 0, need_len);
        py_attn_inputs.cu_seqlens_device    = cached_zeros;
        py_attn_inputs.cu_kv_seqlens_device = cached_zeros;
        if (py_attn_inputs.sequence_lengths.is_cuda()) {
            const int64_t decode_need = py_attn_inputs.sequence_lengths.size(0) + 1;
            if (!cached_decode_arange_device_.defined() || cached_decode_arange_device_.numel() < decode_need) {
                cached_decode_arange_device_ = torch::arange(0, std::max<int64_t>(decode_need, 64), 1, cuda_i32);
            }
            const auto empty_host_i32 = cached_zeros.numel() >= 0 ? torch::empty({0}, host_i32) : torch::Tensor();
            py_attn_inputs.cu_seqlens               = empty_host_i32;
            py_attn_inputs.decode_cu_seqlens        = empty_host_i32;
            py_attn_inputs.decode_cu_seqlens_device = cached_decode_arange_device_.narrow(0, 0, decode_need);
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
            return (t.scalar_type() == torch::kInt32 ? t : t.to(torch::kInt32)) + 1;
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
    if (py_attn_inputs.padding_offset.defined() && py_attn_inputs.padding_offset.is_cuda()) {
        return;
    }
    if (!py_attn_inputs.input_lengths.defined() || !py_attn_inputs.input_lengths.is_cuda()) {
        calculatePaddingOffset(py_attn_inputs);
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

    if (cached_kv_cache_payload_rows_.size() != model_groups.size() || cached_kv_cache_group_tags_ != group_tags) {
        std::unordered_set<std::string> seen_tags;
        for (const auto& tag : group_tags) {
            RTP_LLM_CHECK_WITH_INFO(
                !tag.empty() && seen_tags.insert(tag).second, "empty or duplicate KV payload group tag=%s", tag.c_str());
        }
        for (const auto& group : model_groups) {
            RTP_LLM_CHECK_WITH_INFO(
                seen_tags.count(group.tag) != 0, "KV payload is missing model cache group tag=%s", group.tag.c_str());
        }
        std::vector<int64_t> rows;
        rows.reserve(model_groups.size());
        for (const auto& group : model_groups) {
            rows.push_back(
                static_cast<int64_t>(std::find(group_tags.begin(), group_tags.end(), group.tag) - group_tags.begin()));
        }
        cached_kv_cache_group_tags_   = group_tags;
        cached_kv_cache_payload_rows_ = std::move(rows);
    }

    /** Match payload rows by tag: a PP stage's local group order can differ from the incoming plan. */
    torch_ext::AttentionInputsByTag by_tag;
    for (size_t group_idx = 0; group_idx < model_groups.size(); ++group_idx) {
        const auto& group        = model_groups[group_idx];
        const auto  payload_row  = cached_kv_cache_payload_rows_[group_idx];
        auto        group_inputs = py_attn_inputs;
        group_inputs.kv_cache_kernel_block_id        = inputs.kv_cache_kernel_block_id[payload_row];
        group_inputs.kv_cache_kernel_block_id_device = tensorHoldHostAndToCuda(group_inputs.kv_cache_kernel_block_id);
        if (inputs.kv_cache_block_id.defined()) {
            group_inputs.kv_cache_block_id = inputs.kv_cache_block_id[payload_row];
            if (group_inputs.cache_store_inputs.has_value()) {
                const auto& host_table = py_attn_inputs.cache_store_inputs->host_kv_cache_offset;
                RTP_LLM_CHECK_WITH_INFO(host_table.device().is_cpu()
                                            && host_table.sizes() == inputs.kv_cache_block_id.sizes(),
                                        "cache-store host block table must match the grouped device table");
                group_inputs.cache_store_inputs->host_kv_cache_offset = host_table[payload_row];
            }
            if (group.kernelBlocksPerKvBlock() == 1) {
                // Attention needs the cyclic execution IDs; CacheStore keeps the publication table above.
                group_inputs.kv_cache_block_id        = group_inputs.kv_cache_kernel_block_id;
                group_inputs.kv_cache_block_id_device = group_inputs.kv_cache_kernel_block_id_device;
            } else {
                group_inputs.kv_cache_block_id_device = tensorHoldHostAndToCuda(group_inputs.kv_cache_block_id);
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
torch_ext::BertEmbeddingInputs PyWrappedModel::buildBertEmbeddingInputs(const GptModelInputs& inputs,
                                                                        const torch::Tensor&  prepared_position_ids,
                                                                        const torch::Tensor&  prepared_type_ids) {
    RTP_LLM_PROFILE_SCOPE("py_model.buildBertEmbeddingInputs");
    torch_ext::BertEmbeddingInputs bert_embedding_inputs;

    // Convert combo_position_ids from Buffer to torch::Tensor
    if (inputs.combo_position_ids.defined()) {
        // forward() already submits this transfer on the current stream. Reuse
        // that tensor instead of issuing a second blocking .cuda() transfer.
        // Other callers retain the host owner until asynchronous use completes.
        bert_embedding_inputs.combo_position_ids = prepared_position_ids.defined() ?
                                                       prepared_position_ids :
                                                       tensorHoldHostAndToCuda(inputs.combo_position_ids);
    }

    // Convert combo_tokens_type_ids from Buffer to torch::Tensor
    if (inputs.combo_tokens_type_ids.defined()) {
        bert_embedding_inputs.combo_tokens_type_ids = prepared_type_ids;
    }

    // Get position_encoding from model weights (no clone needed for weights)
    if (weights_.position_encoding) {
        bert_embedding_inputs.position_encoding = weights_.position_encoding->kernel;
    }

    // Get token_type_embedding from model weights (no clone needed for weights)
    if (weights_.token_type_embedding) {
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
                                                      size_t                num_valid_tokens) {
    RTP_LLM_PROFILE_SCOPE("py_model.callForwardPostLayers");
    size_t num_input_tokens = num_valid_tokens != -1 ? num_valid_tokens : inputs.combo_tokens.size(0);
    return forwardPostLayers(hidden_states,
                             inputs.input_lengths.size(0) != inputs.sequence_lengths.size(0),
                             inputs.need_all_logits,
                             inputs.lm_output_indexes,
                             num_input_tokens,
                             inputs,
                             torch::Tensor(),
                             skip_final_layernorm);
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

std::optional<PyCacheStoreInputs> PyWrappedModel::prepareWriteCacheParams(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.prepareWriteCacheParams");
    if (inputs.warmup || inputs.skip_lm_head) {
        return std::nullopt;
    }
    if (!cache_store_async_writer_) {
        return std::nullopt;
    }
    if (!inputs.pd_separation || !inputs.request_id.defined() || inputs.request_id.numel() == 0) {
        return std::nullopt;
    }

    PyCacheStoreInputs cache_store_inputs; bool has_d2h = false; const auto& block_ids = inputs.kv_cache_block_id;
    auto use_shadow_or_d2h = [&has_d2h](const torch::Tensor& dev, const torch::Tensor& hs) -> torch::Tensor {
        if (hs.defined() && hs.is_cpu() && (!dev.defined() || hs.numel() == dev.numel()))
            return (hs.scalar_type() == torch::kInt32 ? hs : hs.to(torch::kInt32)).contiguous();
        return toHostAsync(dev, has_d2h);
    };
    cache_store_inputs.host_kv_cache_offset = block_ids.defined() && block_ids.is_cuda() ? block_ids.cpu() : block_ids;
    cache_store_inputs.input_lengths_host   = use_shadow_or_d2h(inputs.input_lengths, inputs.input_lengths_host);
    cache_store_inputs.prefix_lengths_host  = use_shadow_or_d2h(inputs.prefix_lengths, inputs.prefix_lengths_host);
    cache_store_inputs.publish_start_tokens  = toHostAsync(inputs.cache_store_publish_start_tokens, has_d2h);
    cache_store_inputs.request_id            = inputs.request_id;
    cache_store_inputs.request_pd_separation = inputs.request_pd_separation;
    cache_store_inputs.request_deadline_ms   = toHostAsync(inputs.request_deadline_ms, has_d2h);
    if (has_d2h) {
        cache_store_inputs.metadata_ready_event = runtimeCreateEvent();
    }
    if (cache_manager_->hasP2PConnector()) {
        // Chunk lookup consumes host metadata before the layer writer's event wait.
        if (cache_store_inputs.metadata_ready_event) {
            cache_store_inputs.metadata_ready_event->synchronize();
        }
        // Capture the per-request chunk for this forward (or microbatch). The writer
        // can call back asynchronously with just the request ID and source deadline.
        using ChunkIds = std::map<std::pair<int64_t, int64_t>, int32_t>;
        ChunkIds    chunk_ids;
        const auto& publish_starts = cache_store_inputs.publish_start_tokens;
        if (publish_starts.defined() && publish_starts.numel() == cache_store_inputs.request_id.numel()
            && (!cache_store_inputs.request_deadline_ms.defined()
                || cache_store_inputs.request_deadline_ms.numel() == publish_starts.numel())) {
            const auto  request_ids   = cache_store_inputs.request_id.accessor<int64_t, 1>();
            const auto  starts        = publish_starts.accessor<int32_t, 1>();
            const auto& deadlines     = cache_store_inputs.request_deadline_ms;
            const auto* deadline_data = deadlines.defined() ? deadlines.data_ptr<int64_t>() : nullptr;
            for (int64_t row = 0; row < starts.size(0); ++row) {
                const int64_t deadline = deadline_data ? deadline_data[row] : std::numeric_limits<int64_t>::max();
                chunk_ids.emplace(std::make_pair(request_ids[row], deadline), starts[row]);
            }
        }
        cache_store_inputs.p2p_layer_write = [manager         = cache_manager_,
                                              clock_offset_ms = inputs.p2p_deadline_clock_offset_ms,
                                              chunk_ids       = std::make_shared<const ChunkIds>(std::move(chunk_ids))](
                                                 size_t                               model_id,
                                                 int                                  layer_id,
                                                 const std::string&                   tag,
                                                 const std::vector<int64_t>&          keys,
                                                 const std::vector<int32_t>&          blocks,
                                                 int64_t                              request_id,
                                                 const std::shared_ptr<torch::Event>& event,
                                                 int64_t                              deadline_ms) {
            const auto chunk    = chunk_ids->find({request_id, deadline_ms});
            const int  chunk_id = chunk == chunk_ids->end() ? -1 : chunk->second;
            return manager->writeP2PLayer(
                model_id, layer_id, tag, keys, blocks, request_id, event, deadline_ms, clock_offset_ms, chunk_id);
        };
    }
    cache_store_inputs.cache_keys = inputs.cache_keys;

    return cache_store_inputs;
}

std::string PyWrappedModel::waitCacheStorePublication() {
    RTP_LLM_PROFILE_SCOPE("py_model.waitCacheStorePublication");
    if (!track_cache_store_completion_) {
        return {};
    }
    if (!cache_store_async_writer_) {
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

torch_ext::PyEmbeddingInputs PyWrappedModel::buildPyEmbeddingInputs(const GptModelInputs& inputs) {
    torch_ext::PyEmbeddingInputs embedding_inputs;
    if (inputs.combo_tokens_type_ids.defined()) {
        buffer_holder_.hold_host(inputs.combo_tokens_type_ids);
        embedding_inputs.combo_tokens_type_ids = inputs.combo_tokens_type_ids.to(torch::kCUDA, /*non_blocking=*/true);
    }
    if (inputs.text_tokens_mask.defined()) {
        buffer_holder_.hold_host(inputs.text_tokens_mask);
        embedding_inputs.text_tokens_mask = inputs.text_tokens_mask.to(torch::kCUDA, /*non_blocking=*/true);
    }
    return embedding_inputs;
}

torch_ext::PyMultimodalInputs PyWrappedModel::buildPyMultimodalInputs(const GptModelInputs& inputs) {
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
        multimodal_input.mm_features_locs =
            use_host_multimodal_locs_ ? inputs.mm_features_locs : inputs.mm_features_locs.cuda();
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
    if (graph_runner_) {
        graph_runner_->invalidateDecodeContinuation();
    }
    PreparedAttentionInputsGuard prepared_guard(prepared_attention_inputs_);
    d2d_copies_.clear();
    if (pinned_check_remaining_ > 0) {
        --pinned_check_remaining_;
    }

    // Resolve the EP-wide phase before choosing graph replay. A decode rank
    // must join prefill chunking eagerly when another rank has a context batch.
    moe_forward_allows_graph_ = true;
    if (synchronize_moe_forward_) {
        py::gil_scoped_acquire acquire;
        const bool             has_context = inputs.input_lengths.size(0) > inputs.sequence_lengths.size(0);
        moe_forward_allows_graph_ =
            py_model_.attr("prepare_moe_forward")(inputs.combo_tokens.numel(), has_context).cast<bool>();
    }

    // The selected pooled forward owns the encoder's ragged plan. No decoder,
    // paged KV or CUDA graph consumes device mirrors on this eager path.
    if (pooled_host_attention_lengths_ && !device_props_.enable_prefill_cp && !inputs.pd_separation
        && !inputs.kv_cache_kernel_block_id.defined() && !inputs.is_target_verify && !inputs.is_draft_extend
        && inputs.input_lengths.device().is_cpu() && inputs.sequence_lengths.numel() == 0
        && inputs.prefix_lengths.numel() == inputs.input_lengths.numel()) {
        attention_inputs_               = torch_ext::PyAttentionInputs();
        attention_inputs_.is_prefill    = true;
        attention_inputs_.is_s_padded   = inputs.warmup || inputs.is_fake_stream;
        attention_inputs_.input_lengths = inputs.input_lengths;
        attention_inputs_.dtype         = dataTypeToTorchType(description_.data_type);
        attention_inputs_by_tag_.clear();
        prepared_guard.commit();
        return;
    }

    torch_ext::PyAttentionInputs attention_inputs;
    {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(build)");
#if USING_CUDA
        pending_attention_metadata_ = {};
#endif
        attention_inputs = buildPyAttentionInputs(
            inputs, enable_cuda_graph_ && (inputs.is_target_verify || dspark_model_role_ != DSparkModelRole::NONE));
        attention_inputs.is_s_padded = inputs.warmup || inputs.is_fake_stream;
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
    auto  py_model_inputs = PyModelInputs{empty,
                                          empty,
                                          attention_inputs_.combo_position_ids,
                                          empty,
                                          torch_ext::PyEmbeddingInputs(),
                                          torch_ext::PyMultimodalInputs(),
                                          attention_inputs_,
                                          attention_inputs_by_tag_,
                                          torch_ext::BertEmbeddingInputs()};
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
    if (moe_forward_allows_graph_ && !inputs.capture_hidden_states && enable_cuda_graph_ && runner != nullptr && !metadata_deferred
        && (!defer_graph_prepare || runner == generation_prefill_graph_runner_.get())
        && runner->canRun(py_model_inputs, state, CudaGraphCheckMode::PREPARE)) {
        if (deferred_context_total_kv_length_ && !runner->skipsHostBlockTableMirrorD2H(state)) {
            if (attention_inputs_.prefix_lengths.defined() && attention_inputs_.prefix_lengths.numel() > 0) {
                const int full_kv =
                    attention_inputs_.total_tokens
                    + static_cast<int>(attention_inputs_.prefix_lengths.sum().item<int64_t>());
                attention_inputs_.context_total_kv_length                = full_kv;
                py_model_inputs.attention_inputs.context_total_kv_length = full_kv;
                for (auto& [tag, tagged_inputs] : attention_inputs_by_tag_) {
                    (void)tag;
                    tagged_inputs.context_total_kv_length = full_kv;
                }
                for (auto& [tag, tagged_inputs] : py_model_inputs.attention_inputs_by_tag) {
                    (void)tag;
                    tagged_inputs.context_total_kv_length = full_kv;
                }
            }
            deferred_context_total_kv_length_ = false;
        }
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(cuda_graph_prepare)");
        runner->prepareAttentionInputs(py_model_inputs, state, skip_forward_event_sync);
    }
    prepared_guard.commit();
}

void PyWrappedModel::updateKVCacheKernelBlockId(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.updateKVCacheKernelBlockId");
    if (graph_runner_) {
        graph_runner_->invalidateDecodeContinuation();
    }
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
    if (moe_forward_allows_graph_ && !inputs.capture_hidden_states && enable_cuda_graph_) {
        auto  empty           = torch::Tensor();
        auto  py_model_inputs = PyModelInputs{empty,
                                              empty,
                                              attention_inputs_.combo_position_ids,
                                              empty,
                                              torch_ext::PyEmbeddingInputs(),
                                              torch_ext::PyMultimodalInputs(),
                                              attention_inputs_,
                                              attention_inputs_by_tag_,
                                              torch_ext::BertEmbeddingInputs()};
        auto* runner          = selectGraphRunner(attention_inputs_);
        auto& state           = selectGraphState(attention_inputs_);
        if (runner != nullptr && runner->canRun(py_model_inputs, state, CudaGraphCheckMode::PREPARE)) {
            runner->updateKVCacheKernelBlockId(py_model_inputs, state);
        }
    }
}

// Accept adjacent fields only after proving they are views of the same
// allocation. Other callers can continue to supply each tensor independently.
static torch::Tensor copyPackedEmbeddingIds(const GptModelInputs& inputs) {
    const auto& ids = inputs.combo_tokens;
    if (!ids.device().is_cpu() || ids.dim() != 1 || ids.numel() == 0 || !ids.is_contiguous()
        || ids.scalar_type() != torch::kInt32) {
        return {};
    }
    const auto follows = [&](const torch::Tensor& field, int row) {
        return field.defined() && field.sizes() == ids.sizes() && field.is_contiguous()
               && field.scalar_type() == ids.scalar_type() && field.is_alias_of(ids)
               && field.storage_offset() == ids.storage_offset() + row * ids.numel();
    };
    if (!follows(inputs.combo_position_ids, 1) || !follows(inputs.combo_tokens_type_ids, 2)
        || (inputs.text_tokens_mask.defined() && !follows(inputs.text_tokens_mask, 3))) {
        return {};
    }
    const int rows = inputs.text_tokens_mask.defined() ? 4 : 3;
    return ids.as_strided({rows, ids.numel()}, {ids.numel(), 1}).to(torch::kCUDA, /*non_blocking=*/true);
}

GptModelOutputs PyWrappedModel::forward(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.forward");

    // Establish the cleanup guard before touching inputs: both the performance
    // wrapper and host-buffer retention can throw. A failed async prepare must
    // never leave the next forward observing stale prepared inputs.
    struct PreparedFlagGuard {
        std::atomic<bool>& flag;
        ~PreparedFlagGuard() {
            flag.store(false, std::memory_order_release);
        }
    } flag_guard{prepared_attention_inputs_};

    cp_mtp_last_hidden_states_ = torch::Tensor();
    holdInputsHostBuffers(inputs);
    ErrorInfo capture_outcome;
    const bool capture_hidden_states = shouldCaptureHiddenStates(inputs);
    const auto capture_input_ids     = capture_hidden_states ? inputs.combo_tokens : torch::Tensor();

    const bool has_context_request = inputs.input_lengths.size(0) != inputs.sequence_lengths.size(0);
    // Packed hidden-state collection is eager, not a generation-prefill graph attempt.
    GenerationPrefillCudaGraphStatus  generation_prefill_cuda_graph_status =
        !capture_hidden_states && owns_generation_prefill_cuda_graph_ && !is_prefill_cuda_graph_mode_
                && has_context_request ?
            generation_prefill_cuda_graph_init_status_ :
            GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
    const auto finalize_outputs = [&](GptModelOutputs outputs) {
        outputs.generation_prefill_cuda_graph_status = generation_prefill_cuda_graph_status;
        // Multi-token target verify uses prefill-shaped attention inputs but is a decode step.
        expert_balancer_.step(inputs.warmup, has_context_request && !inputs.is_target_verify);
        return outputs;
    };

    if (graph_runner_ != nullptr && !capture_hidden_states) {
        auto contig = [](const torch::Tensor& t) { return t.is_contiguous() ? t : t.contiguous(); };
        auto return_direct = [&](PyModelOutputs& po, bool dec, bool dp, const char* scope, bool gp) {
            RTP_LLM_PROFILE_SCOPE(scope); auto out = finalizeGraphModelOutputs(po, inputs, dec, dp);
            out.generation_prefill_cuda_graph_status = gp ? generation_prefill_cuda_graph_status : GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
            expert_balancer_.step(inputs.warmup, has_context_request && !inputs.is_target_verify);
            return out;
        };
        const bool common_no_replay = checkCommonDirectGraphReplay(inputs, false);
        const bool is_dec_base = !has_context_request && !inputs.is_target_verify && !inputs.is_draft_extend && !is_prefill_cuda_graph_mode_;
        if (inputs.draft_decode_steps > 0 && is_dec_base && common_no_replay) {
            DirectGraphForwardRequest req; GptModelOutputs ms_out;
            if (buildDirectDecodeRequest(inputs, position_id_len_factor_, req) && req.input_hiddens.defined() && req.input_hiddens.numel() > 0
                && graph_runner_->tryForwardMultiStepDraft(req, inputs.draft_decode_steps, ms_out.multi_step_token_ids)) {
                RTP_LLM_PROFILE_SCOPE("py_model.forward(direct_multi_step_draft)");
                ms_out.generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
                expert_balancer_.step(inputs.warmup, false);
                return ms_out;
            }
        }
        if (inputs.allow_decode_continuation && inputs.draft_decode_steps <= 0 && is_dec_base && common_no_replay
            && inputs.sequence_lengths.defined() && inputs.sequence_lengths.dim() == 1) {
            DirectGraphForwardRequest req; PyModelOutputs py_out;
            req.batch_size = (int)inputs.sequence_lengths.size(0); req.tokens_per_bs = 1;
            req.token_ids = inputs.combo_tokens.defined() ? contig(inputs.combo_tokens) : inputs.combo_tokens;
            req.input_hiddens = (inputs.last_hidden_states.defined() && inputs.last_hidden_states.numel() > 0) ? contig(inputs.last_hidden_states) : inputs.last_hidden_states;
            req.combo_position_ids = (position_id_len_factor_ > 0 && inputs.combo_position_ids.defined()) ? contig(inputs.combo_position_ids) : inputs.combo_position_ids;
            req.sequence_lengths = contig(inputs.sequence_lengths); req.raw_block_table_tensor = inputs.kv_cache_kernel_block_id;
            if (graph_runner_->tryForwardDirectContinuation(req, py_out))
                return return_direct(py_out, true, false, "py_model.forward(direct_decode_continuation)", false);
        }
        if (checkCommonDirectGraphReplay(inputs, true)) {
            auto try_multi = [&](bool dp) -> std::optional<GptModelOutputs> {
                const auto &il = inputs.input_lengths, &ct = inputs.combo_tokens, &pl = inputs.prefix_lengths,
                           &lmi = inputs.lm_output_indexes, &lh = inputs.last_hidden_states;
                const bool has_hid = lh.defined() && lh.numel() > 0;
                if (!has_context_request || (inputs.sequence_lengths.defined() && inputs.sequence_lengths.numel() > 0)
                    || (dp ? (inputs.is_target_verify || !inputs.is_draft_extend || !is_prefill_cuda_graph_mode_ || !has_in_graph_draft_prefill_lm_head_ || inputs.linear_replay.has_value())
                           : (!inputs.is_target_verify || inputs.is_draft_extend || is_prefill_cuda_graph_mode_ || has_hid))
                    || !il.defined() || il.dim() != 1 || il.numel() <= 0 || il.numel() > std::numeric_limits<int>::max()
                    || (dp && (!il.is_cuda() || il.scalar_type() != torch::kInt32))
                    || !ct.defined() || !ct.is_cuda() || ct.scalar_type() != torch::kInt32 || ct.dim() != 1 || ct.numel() <= 0) return std::nullopt;
                const int bs = (int)il.size(0); const int64_t live_tok = ct.numel();
                if (live_tok % bs != 0 || !pl.defined() || !pl.is_cuda() || pl.scalar_type() != torch::kInt32 || pl.dim() != 1 || pl.numel() != bs
                    || !lmi.defined() || lmi.numel() != (dp ? bs : live_tok)) return std::nullopt;
                if (dp && (!lmi.is_cuda() || lmi.scalar_type() != torch::kInt32 || lmi.dim() != 1)) return std::nullopt;
                if (dp && has_hid && (!lh.is_cuda() || lh.dim() != 2 || lh.size(0) != live_tok)) return std::nullopt;
                DirectGraphForwardRequest req; req.batch_size = bs; req.tokens_per_bs = (int)(live_tok / bs); req.is_draft_extend = dp;
                if (!buildDirectDecodeRequest(inputs, position_id_len_factor_, req)) return std::nullopt;
                req.token_ids = contig(ct); req.prefix_lengths = contig(pl);
                if (dp) { req.lm_output_indexes = contig(lmi); if (has_hid) req.input_hiddens = contig(lh); }
                else { if (inputs.sequence_lengths_plus_1.defined() && inputs.sequence_lengths_plus_1.numel() > 0) req.sequence_lengths_plus_1 = contig(inputs.sequence_lengths_plus_1); req.linear_replay = inputs.linear_replay; }
                PyModelOutputs py_out;
                return graph_runner_->tryForwardDirect(req, py_out)
                    ? std::optional<GptModelOutputs>(return_direct(py_out, false, dp, dp ? "py_model.forward(direct_draft_prefill)" : "py_model.forward(direct_target_verify)", !dp))
                    : std::nullopt;
            };
            if (is_dec_base && !inputs.linear_replay.has_value()) {
                DirectGraphForwardRequest req; PyModelOutputs py_out;
                if (buildDirectDecodeRequest(inputs, position_id_len_factor_, req)) {
                    req.allow_arm_continuation = !inputs.warmup && !inputs.is_fake_stream && !hidden_state_capture_publisher_;
                    if (graph_runner_->tryForwardDirect(req, py_out))
                        return return_direct(py_out, true, false, "py_model.forward(direct_decode_step0)", false);
                }
            } else if (auto out = try_multi(false)) return std::move(*out);
            else if (auto out = try_multi(true)) return std::move(*out);
        }
        graph_runner_->invalidateDecodeContinuation();
    }

    try {
        RTP_LLM_LOG_DEBUG("Calling forward method on Python object instance.");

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
            /** Build rank-local inputs and CP metadata, including configured MTP hidden-state layout. */
            context_parallel_processor_->handleInputs(const_cast<GptModelInputs&>(inputs), cp_params);
            // CP replaces the per-token tensors after holdInputsHostBuffers().
            const_cast<GptModelInputs&>(inputs).input_lengths_host.reset();
            buffer_holder_.hold_host(inputs.combo_tokens);
            buffer_holder_.hold_host(inputs.combo_position_ids);
            buffer_holder_.hold_host(inputs.combo_tokens_type_ids);
            buffer_holder_.hold_host(inputs.text_tokens_mask);
        }

        const auto                   packed_ids = pooled_host_attention_lengths_ && !device_props_.enable_prefill_cp ?
                                                      copyPackedEmbeddingIds(inputs) :
                                                      torch::Tensor{};
        torch::Tensor                token_ids;
        torch::Tensor                combo_position_ids;
        torch_ext::PyEmbeddingInputs embedding_inputs;
        if (packed_ids.defined()) {
            token_ids                              = packed_ids[0];
            combo_position_ids                     = packed_ids[1];
            embedding_inputs.combo_tokens_type_ids = packed_ids[2];
            if (inputs.text_tokens_mask.defined()) {
                embedding_inputs.text_tokens_mask = packed_ids[3];
            }
        } else {
            token_ids = inputs.combo_tokens.is_cuda() ? inputs.combo_tokens :
                                                        inputs.combo_tokens.to(torch::kCUDA, /*non_blocking=*/true);
            if (inputs.combo_position_ids.defined()) {
                combo_position_ids = inputs.combo_position_ids.is_cuda() ?
                                         inputs.combo_position_ids :
                                         inputs.combo_position_ids.to(torch::kCUDA, /*non_blocking=*/true);
            } else {
                combo_position_ids = torch::empty({0});
            }
            embedding_inputs = buildPyEmbeddingInputs(inputs);
        }
        torch::Tensor input_hiddens =
            inputs.last_hidden_states.defined() ? inputs.last_hidden_states : torch::empty({0});

        auto multimodal_inputs = buildPyMultimodalInputs(inputs);
        auto bert_embedding_inputs =
            buildBertEmbeddingInputs(inputs, combo_position_ids, embedding_inputs.combo_tokens_type_ids);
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
        const bool                has_cache_store_work = !inputs.warmup && !inputs.skip_lm_head && inputs.pd_separation;
        CacheStoreWriteCycleGuard cache_store_write_cycle(
            cache_store_async_writer_, has_cache_store_work, track_cache_store_completion_);

        auto py_model_inputs = PyModelInputs{token_ids,
                                             input_hiddens,
                                             combo_position_ids,
                                             torch::Tensor(),
                                             embedding_inputs,
                                             multimodal_inputs,
                                             attention_inputs_,
                                             attention_inputs_by_tag_,
                                             bert_embedding_inputs};

        if (inputs.combo_tokens.device().is_cpu()) {
            py_model_inputs.input_ids_host = inputs.combo_tokens;
        }
        if (inputs.text_tokens_mask.defined() && inputs.text_tokens_mask.device().is_cpu()) {
            py_model_inputs.text_tokens_mask_host = inputs.text_tokens_mask;
        }
        py_model_inputs.capture_hidden_states  = capture_hidden_states;
        py_model_inputs.need_all_logits        = inputs.need_all_logits;
        py_model_inputs.need_all_hidden_states = inputs.need_all_hidden_states;
        py_model_inputs.expert_token_counts    = expert_balancer_.stable_expert_token_counts();
        if (inputs.engram_token_windows.defined()) {
            buffer_holder_.hold_host(inputs.engram_token_windows);
            py_model_inputs.engram_token_windows = inputs.engram_token_windows.to(torch::kCUDA, /*non_blocking=*/true);
        }
        if (has_in_graph_draft_prefill_lm_head_ && inputs.lm_output_indexes.defined()) {
            const auto& lmi = inputs.lm_output_indexes;
            auto idx = lmi.scalar_type() == torch::kInt32 ? (lmi.is_contiguous() ? lmi : lmi.contiguous()) : lmi.to(torch::kInt32).contiguous();
            if (!idx.is_cuda()) {
                if (!idx.is_pinned()) idx = idx.pin_memory();
                buffer_holder_.hold_host(idx); idx = idx.to(torch::kCUDA, true);
            }
            py_model_inputs.lm_output_indexes = idx;
        }
        py_model_inputs.pp_intermediates = inputs.pp_intermediates;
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
                                       py_model_inputs.input_ids,
                                       py_model_inputs.input_hiddens,
                                       py_model_inputs.combo_position_ids,
                                       py_model_inputs.engram_token_windows}) {
                retain(tensor);
            }
            for (const auto& [tag, tagged] : py_model_inputs.attention_inputs_by_tag) {
                (void)tag;
                retain(tagged.kv_cache_kernel_block_id_device);
            }
        }
#endif
        PyModelOutputs py_model_outputs;

        // Cast the Python object to PyModelOutputs and extract hidden states
        auto*      graph_runner = selectGraphRunner(py_model_inputs.attention_inputs);
        auto&      graph_state  = selectGraphState(py_model_inputs.attention_inputs);
        const bool is_generation_prefill_runner =
            graph_runner != nullptr && graph_runner == generation_prefill_graph_runner_.get();
        if (!capture_hidden_states && owns_generation_prefill_cuda_graph_ && has_context_request
            && generation_prefill_graph_runner_ != nullptr && !is_generation_prefill_runner) {
            generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::MIXED_PREFILL_DECODE_NOT_SUPPORTED;
        }
        const bool can_run_graph = moe_forward_allows_graph_ && !capture_hidden_states && enable_cuda_graph_ && graph_runner != nullptr
                                   && graph_runner->canRun(py_model_inputs, graph_state);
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
        if (can_run_graph) {
            py::gil_scoped_acquire gil;
            RTP_LLM_PROFILE_SCOPE("py_model.forward(cuda_graph)");
            RTP_LLM_LOG_DEBUG(
                "[PyWrappedModel] using CUDA graph forward, is_target_verify=%d, is_prefill=%d, graph_bs=%d",
                py_model_inputs.attention_inputs.is_target_verify,
                py_model_inputs.attention_inputs.is_prefill,
                graph_state.current_real_graph_bs);
            py_model_inputs.attention_inputs.is_s_padded = true;
            if (deferred_context_total_kv_length_) {
                if (!graph_runner->skipsHostBlockTableMirrorD2H(graph_state)
                    && py_model_inputs.attention_inputs.prefix_lengths.defined()
                    && py_model_inputs.attention_inputs.prefix_lengths.numel() > 0) {
                    const int full_kv =
                        py_model_inputs.attention_inputs.total_tokens
                        + static_cast<int>(py_model_inputs.attention_inputs.prefix_lengths.sum().item<int64_t>());
                    py_model_inputs.attention_inputs.context_total_kv_length = full_kv;
                    for (auto& [tag, tagged_inputs] : py_model_inputs.attention_inputs_by_tag) {
                        (void)tag;
                        tagged_inputs.context_total_kv_length = full_kv;
                    }
                }
                deferred_context_total_kv_length_ = false;
            }
            auto forward_graph                           = [&]() {
#if USING_CUDA
                if (auto* cuda_runner = dynamic_cast<CudaGraphRunner*>(graph_runner)) {
                    return cuda_runner->forward(py_model_inputs,
                                                graph_state,
                                                pending_attention_metadata_.cu_seqlens ? &pending_attention_metadata_ :
                                                                                         nullptr);
                }
                invokeBuildAttentionInputMetadata(pending_attention_metadata_,
                                                  cuda_graph::graphGetCurrentStream().stream());
#endif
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
#if USING_CUDA
            pending_attention_metadata_ = {};
#endif
            if (is_generation_prefill_runner) {
                generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::REPLAYED;
            }
            RTP_LLM_LOG_DEBUG("[PyWrappedModel] CUDA graph forward completed");
        } else {
            if (deferred_context_total_kv_length_) {
                if (py_model_inputs.attention_inputs.prefix_lengths.defined()
                    && py_model_inputs.attention_inputs.prefix_lengths.numel() > 0) {
                    const int full_kv =
                        py_model_inputs.attention_inputs.total_tokens
                        + static_cast<int>(py_model_inputs.attention_inputs.prefix_lengths.sum().item<int64_t>());
                    py_model_inputs.attention_inputs.context_total_kv_length = full_kv;
                    for (auto& [tag, tagged_inputs] : py_model_inputs.attention_inputs_by_tag) {
                        (void)tag;
                        tagged_inputs.context_total_kv_length = full_kv;
                    }
                }
                deferred_context_total_kv_length_ = false;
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
            }
            py::gil_scoped_acquire gil;
            RTP_LLM_PROFILE_SCOPE("py_model.forward(normal)");
            RTP_LLM_LOG_DEBUG("[PyWrappedModel] using normal forward, is_target_verify=%d, is_prefill=%d",
                              py_model_inputs.attention_inputs.is_target_verify,
                              py_model_inputs.attention_inputs.is_prefill);
            // Eager encoders can enqueue their embedding work before planning attention on the host.
            held_attn_pyobj_ = prepare_attention_in_forward_ ?
                                   py::none() :
                                   py_model_.attr("prepare_fmha_impl")(py_model_inputs, false);
            auto outputs     = py_forward_method_(py_model_inputs, held_attn_pyobj_);
            py_model_outputs = outputs.cast<PyModelOutputs>();
        }

        cache_store_write_cycle.finish();

        RTP_LLM_LOG_DEBUG("Python object instance forward method called successfully.");
        auto attach_model_outputs = [&py_model_outputs, &capture_outcome](GptModelOutputs outputs) {
            outputs.hidden_state_capture_error = capture_outcome;
            if (py_model_outputs.mtp_target_hidden_states.defined()) {
                outputs.mtp_target_hidden_states = py_model_outputs.mtp_target_hidden_states;
            }
            outputs.pp_intermediates = py_model_outputs.pp_intermediates;
            // Own this round's scalar output: graph buckets share capture storage
            // that a later replay can overwrite after this forward returns.
            if (py_model_outputs.dspark_confidence_hidden_logits.defined()) {
                outputs.dspark_confidence_hidden_logits = py_model_outputs.dspark_confidence_hidden_logits.clone();
            }
            return outputs;
        };
        if (!py_model_outputs.pp_intermediates.empty()) {
            /** Non-tail stages may return only boundary tensors; leave their layout intact for the next stage. */
            return finalize_outputs(attach_model_outputs(GptModelOutputs{}));
        }
        const bool has_active_custom_output =
            custom_output_enabled_ && has_context_request && inputs.custom_output_indexes.defined() && inputs.custom_output_indexes.numel() > 0;
        const bool is_tv_fast = has_context_request && inputs.is_target_verify && inputs.lm_output_indexes.defined()
                                && inputs.lm_output_indexes.numel() == py_model_outputs.hidden_states.size(0);
        const bool is_dp_fast = py_model_outputs.logits.defined() && has_context_request && has_in_graph_draft_prefill_lm_head_
                                && !inputs.is_target_verify && inputs.lm_output_indexes.defined()
                                && inputs.lm_output_indexes.numel() == py_model_outputs.logits.size(0);
        if (can_run_graph && py_model_outputs.logits.defined() && !inputs.skip_lm_head && !inputs.need_all_logits
            && !inputs.need_all_hidden_states && !capture_hidden_states && dspark_model_role_ == DSparkModelRole::NONE
            && !(device_props_.enable_prefill_cp && has_context_request) && !has_active_custom_output
            && (!has_context_request || is_tv_fast || is_dp_fast)) {
            const bool is_single_decode = !is_generation_prefill_runner && !is_prefill_cuda_graph_mode_ && !has_context_request
                                          && !inputs.is_target_verify && !inputs.is_draft_extend;
            auto outputs = finalizeGraphModelOutputs(py_model_outputs, inputs, is_single_decode, is_dp_fast);
            auto has_elems = [](const torch::Tensor& t) { return t.defined() && t.numel() > 0; };
            if (is_single_decode && !inputs.warmup && !inputs.is_fake_stream && !hidden_state_capture_publisher_
                && !synchronize_moe_forward_ && !has_cache_store_work && !attention_inputs_.cache_store_inputs.has_value()
                && mtp_indexer_role_ == MtpIndexerRole::NORMAL && !inputs.multimodal_features.has_value()
                && !inputs.mm_extra_input.has_value() && !has_elems(inputs.mm_features_locs) && !has_elems(inputs.mm_features_spans)
                && !has_elems(inputs.engram_token_windows) && !inputs.input_embeddings.has_value() && !has_elems(inputs.input_embeddings_locs)
                && !has_elems(inputs.combo_tokens_type_ids) && !has_elems(inputs.text_tokens_mask) && !inputs.need_moe_gating
                && !inputs.skip_run && !inputs.shutdown && !has_elems(inputs.custom_output_indexes)
                && inputs.pp_intermediates.empty() && py_model_outputs.pp_intermediates.empty() && graph_state.current_batch_size > 0)
                graph_runner->armDecodeContinuation(graph_state, has_elems(inputs.last_hidden_states), inputs.kv_cache_kernel_block_id);
            return finalize_outputs(attach_model_outputs(std::move(outputs)));
        }

        // The Python output is always canonical final hidden state. Capture is
        // an optional packed side payload and must never replace this tensor.
        torch::Tensor hidden_states;
        if (!capture_hidden_states || dspark_model_role_ != DSparkModelRole::NONE) {
            hidden_states = dspark_model_role_ == DSparkModelRole::PROPOSE ?
                                py_model_outputs.hidden_states : py_model_outputs.hidden_states.clone();
        }
        if (dspark_model_role_ != DSparkModelRole::NONE) {
            if (dspark_model_role_ == DSparkModelRole::PROPOSE) {
                // Python returns normalized [B*gamma, hidden_dim]. Reuse the
                // regular C++ lm_head and TP logits gather for every proposal
                // row; the speculative executor owns only Markov sampling.
                return finalize_outputs(
                    attach_model_outputs(callForwardPostLayers(hidden_states, inputs, true)));
            }
            // Commit only updates the draft KV cache and has no logits
            // consumer. Preserve its row-aligned hidden output for the common
            // CUDA graph contract without running lm_head.
            GptModelOutputs outputs;
            outputs.hidden_states     = hidden_states;
            outputs.all_hidden_states = hidden_states;
            return finalize_outputs(attach_model_outputs(std::move(outputs)));
        }
        if (capture_hidden_states) {
            enum class CaptureStatus : int32_t { FATAL = -1, HARD_ERROR = 0, RECOVERABLE_ERROR = 1, SUCCESS = 2 };
            std::exception_ptr local_error;
            const auto agree = [&](CaptureStatus status, const char* peer_fatal) {
                if (local_error) {
                    status = CaptureStatus::FATAL;
                }
                if (device_props_.tp_size > 1) {
                    try {
                        capture_layout_status_.fill_(static_cast<int32_t>(status));
                        auto reduced = execAllReduce({capture_layout_status_, ReduceOp::Min, ParallelMode::TP}).buffer;
                        status = static_cast<CaptureStatus>(reduced.item<int32_t>());
                    } catch (...) {
                        // Even a preallocated frame needs a working device and communicator.
                        if (local_error) {
                            std::rethrow_exception(local_error);
                        }
                        throw;
                    }
                }
                if (local_error) {
                    std::rethrow_exception(local_error);
                }
                if (status == CaptureStatus::FATAL) {
                    throw std::runtime_error(peer_fatal);
                }
                return status;
            };

            int64_t     capture_expected_rows = 0;
            std::string capture_layout_context;
            auto captured_hidden_states = std::move(py_model_outputs.captured_hidden_states).value_or(torch::Tensor());
            auto local_status = CaptureStatus::SUCCESS;
            std::string reason;
            const auto run_local_work = [&](c10::function_ref<void()> work) {
                try {
                    work();
                } catch (const c10::OutOfMemoryError&) {
                    local_status = CaptureStatus::RECOVERABLE_ERROR;
                } catch (const std::bad_alloc&) {
                    local_status = CaptureStatus::RECOVERABLE_ERROR;
                } catch (...) {
                    local_error = std::current_exception();
                }
            };
            run_local_work([&] {
                hidden_states = py_model_outputs.hidden_states.clone();
                capture_expected_rows = capture_input_ids.numel();
                if (py_model_outputs.capture_error && !py_model_outputs.capture_error->empty()) {
                    reason = std::move(*py_model_outputs.capture_error);
                    local_status = CaptureStatus::RECOVERABLE_ERROR;
                } else {
                    capture_layout_context = "captured hidden-state";
                    reason = hidden_state_capture_publisher_->validatePackedLayout(
                        captured_hidden_states, token_ids.numel(), token_ids.device(), capture_layout_context);
                    if (!reason.empty()) {
                        local_status = CaptureStatus::HARD_ERROR;
                    } else if (device_props_.enable_prefill_cp && has_context_request) {
                        capture_layout_context = "context parallel restored captured hidden-state";
                    }
                }
            });
            CaptureStatus capture_status;
            {
                RTP_LLM_PROFILE_SCOPE("py_model.capture_layout_status");
                capture_status = agree(local_status, "fatal hidden-state capture preparation failure on another TP rank");
            }
            if (capture_status == CaptureStatus::SUCCESS && device_props_.enable_prefill_cp && has_context_request) {
                RTP_LLM_PROFILE_SCOPE("py_model.capture_cp_restore");
                const auto run_local_stage = [&](c10::function_ref<void()> work) {
                    run_local_work(work);
                    capture_status =
                        agree(local_status, "fatal hidden-state capture CP restore failure on another TP rank");
                    return capture_status == CaptureStatus::SUCCESS;
                };
                capture_expected_rows = static_cast<int64_t>(context_parallel_processor_->handleOutputs(
                    captured_hidden_states, inputs, cp_params, run_local_stage));
            }
            if (capture_status != CaptureStatus::SUCCESS) {
                try {
                    captured_hidden_states = torch::Tensor();
                    if (!hidden_states.defined()) {
                        // Drop the optional payload before retrying a required
                        // snapshot. Never return an alias of model-owned scratch.
                        hidden_states = py_model_outputs.hidden_states.clone();
                    }
                    if (capture_status == CaptureStatus::HARD_ERROR) {
                        if (local_status != capture_status) {
                            reason = "captured hidden-state layout contract violation on another TP rank";
                        }
                        hidden_state_capture_publisher_->rejectLayout(reason);
                    } else {
                        if (local_status != capture_status) {
                            reason = "recoverable hidden-state capture failure on another TP rank";
                        } else if (reason.empty()) {
                            reason = "capture OOM";
                        }
                        hidden_state_capture_publisher_->rejectRequest(reason, /*operational=*/true);
                    }
                    capture_outcome = discardHiddenStateCapture(inputs, reason);
                } catch (...) {
                    local_error = std::current_exception();
                }
                // Unlike submission, reject/discard runs on every rank. Fence only this branch.
                agree(CaptureStatus::SUCCESS, "fatal hidden-state capture rejection failure on another TP rank");
            } else {
                std::exception_ptr owner_error;
                if (device_props_.tp_rank == 0) {
                    try {
                        auto host_lengths = device_props_.enable_prefill_cp && has_context_request ?
                            cp_params.prefill_actual_input_lengths_cpu : captureHostLengths(inputs.input_lengths);
                        if (!host_lengths.defined()) {
                            reason = "capture OOM";
                            hidden_state_capture_publisher_->rejectRequest(reason, /*operational=*/true);
                            capture_outcome = discardHiddenStateCapture(inputs, reason);
                        } else if (!hidden_state_capture_publisher_->trySubmit(captured_hidden_states,
                                                                               capture_input_ids,
                                                                               host_lengths,
                                                                               inputs.request_id,
                                                                               capture_expected_rows,
                                                                               capture_layout_context)) {
                            // A queue-full drop is already submitted. discardReserved only
                            // releases unsubmitted entries; never reclaim worker-owned storage.
                            capture_outcome = discardHiddenStateCapture(inputs, "capture publication was not admitted");
                        }
                    } catch (...) {
                        owner_error = std::current_exception();
                    }
                }
                // Reuse the owner frame: drops continue to logits, fatal errors stop every rank.
                if (device_props_.tp_size > 1) {
                    enum SubmitStatus : int32_t { SUBMITTED = 0, FATAL = 1, DROPPED = 2 };
                    auto* status = capture_submit_status_.front().data_ptr<int32_t>();
                    *status = owner_error ? FATAL : (capture_outcome.ok() ? SUBMITTED : DROPPED);
                    try {
                        execBroadcastCpu({capture_submit_status_, 0});
                    } catch (...) {
                        // Without UDS the fallback needs a working device. Preserve the cause on root.
                        if (owner_error) {
                            std::rethrow_exception(owner_error);
                        }
                        throw;
                    }
                    if (*status == FATAL && !owner_error) {
                        throw std::runtime_error("fatal hidden-state capture submission failure on TP rank 0");
                    }
                    if (*status == DROPPED && device_props_.tp_rank != 0) {
                        capture_outcome = {ErrorCode::EXECUTION_EXCEPTION, "capture dropped"};
                    }
                }
                if (owner_error) {
                    std::rethrow_exception(owner_error);
                }
            }
        }
        if (device_props_.enable_prefill_cp && has_context_request) {
            if (!inputs.need_all_logits && !inputs.need_all_hidden_states) {
                context_parallel_processor_->handleOutputsLastHidden(hidden_states, inputs, cp_params);
                if (has_mtp_hidden_buffer_ && !has_py_mtp_last_hidden_getter_) {
                    cp_mtp_last_hidden_states_ = hidden_states;
                }
                return finalize_outputs(
                    attach_model_outputs(forwardPostLayersLastHidden(hidden_states, inputs)));
            }
            size_t num_valid_tokens = context_parallel_processor_->handleOutputs(hidden_states, inputs, cp_params);
            if (has_mtp_hidden_buffer_ && !has_py_mtp_last_hidden_getter_) {
                // Prompt-logit requests restore all rows, but the following
                // MTP step still needs this batch's per-request last rows.
                buffer_holder_.hold_host(inputs.lm_output_indexes);
                auto indexes =
                    inputs.lm_output_indexes.to(hidden_states.options().dtype(torch::kLong), /*non_blocking=*/true);
                cp_mtp_last_hidden_states_ = hidden_states.index_select(0, indexes);
            }
            return finalize_outputs(
                attach_model_outputs(callForwardPostLayers(hidden_states, inputs, true, num_valid_tokens)));
        }
        return finalize_outputs(
            attach_model_outputs(callForwardPostLayers(hidden_states, inputs, true)));

    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("Python error during forward call on Python instance: %s", e.what());
        throw;
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("C++ error during forward call on Python instance: %s", e.what());
        throw;
    } catch (...) {
        RTP_LLM_LOG_ERROR("An unknown error occurred during forward call on Python instance.");
        throw;
    }
}

// --- Direct replay, post-layer head, and distributed argmax helpers ---

bool PyWrappedModel::canSkipAsyncPrepare(size_t batch_size, size_t tokens_per_bs) const {
    if (!enable_cuda_graph_ || !moe_forward_allows_graph_ || dynamic_decode_enabled_
        || device_props_.enable_prefill_cp || dspark_model_role_ != DSparkModelRole::NONE
        || mtp_indexer_role_ != MtpIndexerRole::NORMAL || hidden_state_capture_publisher_ != nullptr
        || synchronize_moe_forward_ || custom_output_enabled_ || graph_runner_ == nullptr)
        return false;
    return graph_runner_->supportsDirectReplay(batch_size, tokens_per_bs);
}

bool PyWrappedModel::checkCommonDirectGraphReplay(const GptModelInputs& inputs, bool allow_linear_replay) const {
    auto nz = [](const torch::Tensor& t) { return t.defined() && t.numel() > 0; };
    if (dynamic_decode_enabled_ || prepared_attention_inputs_.load(std::memory_order_acquire) || !enable_cuda_graph_
        || !moe_forward_allows_graph_ || device_props_.enable_prefill_cp || dspark_model_role_ != DSparkModelRole::NONE
        || mtp_indexer_role_ != MtpIndexerRole::NORMAL || hidden_state_capture_publisher_ != nullptr
        || synchronize_moe_forward_ || custom_output_enabled_ || const_cast<PyWrappedModel*>(this)->shouldCaptureHiddenStates(inputs))
        return false;
    return !(inputs.warmup || inputs.is_fake_stream || inputs.skip_lm_head || inputs.need_all_logits
             || inputs.need_all_hidden_states || inputs.capture_hidden_states || inputs.need_moe_gating || inputs.skip_run
             || inputs.shutdown || inputs.pd_separation || (!allow_linear_replay && inputs.linear_replay) || !inputs.pp_intermediates.empty()
             || (inputs.multimodal_features && !inputs.multimodal_features->empty()) || (inputs.mm_extra_input && !inputs.mm_extra_input->empty())
             || nz(inputs.mm_features_locs) || nz(inputs.mm_features_spans) || nz(inputs.engram_token_windows)
             || (inputs.input_embeddings && !inputs.input_embeddings->empty()) || nz(inputs.input_embeddings_locs)
             || nz(inputs.combo_tokens_type_ids) || nz(inputs.text_tokens_mask) || nz(inputs.custom_output_indexes));
}

bool PyWrappedModel::buildDirectBlockTablesByTag(
    const GptModelInputs& inputs, int bs, std::vector<std::pair<std::string, torch::Tensor>>& out_tables) const {
    out_tables.clear();
    const auto& kbt = inputs.kv_cache_kernel_block_id;
    if (!kbt.defined() || !kbt.is_cuda() || kbt.scalar_type() != torch::kInt32) return false;
    if (kbt.dim() == 2) {
        if (kv_cache_layer_layout_ && !kv_cache_layer_layout_->topology().hasSingleGlobalGroup()) return false;
        if (!inputs.kv_cache_group_tags.empty()) {
            if (inputs.kv_cache_group_tags.size() != 1 || inputs.kv_cache_group_tags[0].empty() || !kv_cache_layer_layout_) return false;
            const auto& mgs = kv_cache_layer_layout_->topology().groups();
            if (std::none_of(mgs.begin(), mgs.end(), [&](const auto& g) { return g.tag == inputs.kv_cache_group_tags[0]; })) return false;
        }
        out_tables.emplace_back("", kbt); return true;
    }
    if (kbt.dim() != 3 || !kv_cache_layer_layout_) return false;
    const int64_t gc = kbt.size(0);
    const auto& gtags = inputs.kv_cache_group_tags;
    const auto& mgs   = kv_cache_layer_layout_->topology().groups();
    if (gc <= 0 || kbt.size(1) != bs || gtags.size() != static_cast<size_t>(gc) || mgs.empty()) return false;
    if (inputs.kv_cache_group_types.defined() && (inputs.kv_cache_group_types.dim() != 1 || inputs.kv_cache_group_types.size(0) != gc)) return false;
    std::unordered_set<std::string> seen;
    for (const auto& t : gtags) if (t.empty() || !seen.insert(t).second) return false;
    out_tables.reserve(mgs.size());
    for (const auto& grp : mgs) {
        auto it = std::find(gtags.begin(), gtags.end(), grp.tag);
        if (it == gtags.end()) return false;
        out_tables.emplace_back(mgs.size() == 1 ? std::string() : grp.tag, kbt[it - gtags.begin()]);
    }
    return true;
}

bool PyWrappedModel::buildDirectDecodeRequest(const GptModelInputs& inputs, int pos_factor, DirectGraphForwardRequest& r) const {
    auto contig = [](const torch::Tensor& t) { return t.is_contiguous() ? t : t.contiguous(); };
    const auto &sq = inputs.sequence_lengths, &il = inputs.input_lengths, &ct = inputs.combo_tokens,
               &lh = inputs.last_hidden_states, &cp = inputs.combo_position_ids;
    const bool multi_tok = r.batch_size > 0;
    const int bs = multi_tok ? r.batch_size : ((sq.defined() && sq.is_cuda() && sq.scalar_type() == torch::kInt32 && sq.dim() == 1 && sq.numel() > 0 && sq.numel() <= std::numeric_limits<int>::max()) ? (int)sq.size(0) : 0);
    const int tpr = multi_tok ? r.tokens_per_bs : 1;
    if (bs <= 0 || !il.defined() || il.dim() != 1 || il.size(0) != bs) return false;
    if (!multi_tok && inputs.prefix_lengths.defined() && (inputs.prefix_lengths.dim() != 1 || inputs.prefix_lengths.size(0) != 0)) return false;
    if (!il.is_cuda()) {
        auto hl = contig(il);
        if (hl.scalar_type() == torch::kInt32) { for (int i = 0; i < bs; ++i) if (hl.data_ptr<int32_t>()[i] != tpr) return false; }
        else if (hl.scalar_type() == torch::kInt64) { for (int i = 0; i < bs; ++i) if (hl.data_ptr<int64_t>()[i] != tpr) return false; }
        else return false;
    }
    const int64_t live_tok = static_cast<int64_t>(bs) * tpr;
    if (!ct.defined() || !ct.is_cuda() || ct.scalar_type() != torch::kInt32 || ct.dim() != 1 || ct.numel() != live_tok) return false;
    const bool has_hid = lh.defined() && lh.numel() > 0;
    if (!multi_tok && has_hid && (!lh.is_cuda() || lh.dim() != 2 || lh.size(0) != bs)) return false;
    if (pos_factor > 0 && (!cp.defined() || !cp.is_cuda() || cp.scalar_type() != torch::kInt32 || cp.numel() != live_tok * pos_factor)) return false;
    if (pos_factor <= 0 && cp.defined() && !cp.is_cuda()) return false;
    if (!buildDirectBlockTablesByTag(inputs, bs, r.block_tables_by_tag)) return false;
    r.batch_size = bs; r.tokens_per_bs = tpr;
    if (pos_factor > 0) r.combo_position_ids = contig(cp);
    if (!multi_tok) {
        r.token_ids = contig(ct); r.sequence_lengths = contig(sq); r.input_hiddens = has_hid ? contig(lh) : torch::empty({0});
        if (pos_factor <= 0) r.combo_position_ids = torch::empty({0});
        r.raw_block_table_tensor = inputs.kv_cache_kernel_block_id;
    }
    return true;
}

GptModelOutputs PyWrappedModel::finalizeGraphModelOutputs(
    const PyModelOutputs& po, const GptModelInputs& inputs, bool is_dec, bool is_dp) {
    RTP_LLM_CHECK_WITH_INFO(po.logits.defined(), "CUDA graph replay returned undefined logits");
    const bool bl = inputs.allow_borrowed_graph_outputs && !inputs.need_all_logits && !check_nan_;
    const bool bh = is_dec && !inputs.is_fake_stream && inputs.allow_borrowed_graph_outputs && !inputs.need_all_hidden_states && !check_nan_;
    auto mb = [](const torch::Tensor& t, bool b) { return b ? t : t.clone(); };
    auto all_h = mb(po.hidden_states, bh);
    const int64_t exp_rows = is_dp ? inputs.input_lengths.size(0) : all_h.size(0);
    RTP_LLM_CHECK_WITH_INFO(po.logits.size(0) == exp_rows, "CUDA graph logits rows (%ld) != expected rows (%ld)", po.logits.size(0), exp_rows);
    GptModelOutputs out;
    if (po.logits_are_sharded) {
        if (shouldUseDistributedArgmax(inputs) && po.token_ids.defined()) { out.logits = mb(po.logits, bl); out.token_ids = mb(po.token_ids, bl); }
        else out.logits = gatherLocalLogitsToFullVocab(po.logits);
    } else out.logits = mb(po.logits, bl);
    out.all_hidden_states = all_h;
    out.hidden_states = (is_dp && po.selected_hidden_states.defined()) ? mb(po.selected_hidden_states, bh) : all_h;
    if (po.mtp_target_hidden_states.defined()) out.mtp_target_hidden_states = mb(po.mtp_target_hidden_states, bh);
    out.pp_intermediates = po.pp_intermediates;
    if (check_nan_) {
        RTP_LLM_CHECK_WITH_INFO(!torch::isnan(out.hidden_states).any().item<bool>() && !torch::isnan(out.logits).any().item<bool>(), "NAN in graph outputs");
        if (out.all_hidden_states.unsafeGetTensorImpl() != out.hidden_states.unsafeGetTensorImpl())
            RTP_LLM_CHECK_WITH_INFO(!torch::isnan(out.all_hidden_states).any().item<bool>(), "NAN detected in all_hidden_states");
    }
    return out;
}

bool PyWrappedModel::supportsDistributedArgmax() const {
#if USING_CUDA
    if (!distributed_argmax_enabled_ || device_props_.tp_size <= 1 || dspark_model_role_ != DSparkModelRole::NONE
        || !weights_.lm_head || !weights_.lm_head->kernel.defined() || !weights_.lm_head->kernel.is_cuda()
        || weights_.lm_head->kernel.dim() != 2 || weights_.lm_head->kernel.size(0) <= 0) return false;
    const int64_t tp = (int64_t)device_props_.tp_size, lr = weights_.lm_head->kernel.size(0);
    return description_.output_vocab_size == 0 || (description_.output_vocab_padded_size >= description_.output_vocab_size
        && description_.output_vocab_padded_size % tp == 0 && (int64_t)(description_.output_vocab_padded_size / tp) == lr);
#else
    return false;
#endif
}

bool PyWrappedModel::shouldUseDistributedArgmax(const GptModelInputs& inputs) const {
    return inputs.prefer_distributed_argmax && !inputs.need_all_logits && !inputs.skip_lm_head && supportsDistributedArgmax();
}

torch::Tensor PyWrappedModel::gatherLocalLogitsToFullVocab(const torch::Tensor& local_logits) {
    torch::Tensor l = device_props_.tp_size > 1 ? tpSyncEmbeddingOrLogits(local_logits) : local_logits;
    if (description_.output_vocab_size > 0) {
        RTP_LLM_CHECK_WITH_INFO(l.dim() == 2 && (size_t)l.size(1) == description_.output_vocab_padded_size,
                                "output vocab width mismatch: expected %zu, got %ld", description_.output_vocab_padded_size, l.dim() > 1 ? l.size(1) : -1);
        if (description_.output_vocab_padded_size > description_.output_vocab_size) l = l.narrow(1, 0, description_.output_vocab_size).contiguous();
    }
    return l;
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
                                                  size_t                token_num,
                                                  const GptModelInputs& inputs,
                                                  torch::Tensor         merged_eagle3_hidden,
                                                  bool                  skip_final_layernorm) {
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
        GptModelOutputs outputs;
        outputs.all_hidden_states = hidden;
        return outputs;
    }

    const auto& lm_head = weights_.lm_head;

    if (lm_head && py_lm_head_module_ && !py_lm_head_module_.is_none()) {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(lm_head)");
        if (description_.output_vocab_size > 0) {
            const auto gws = (size_t)device_props_.tp_size;
            RTP_LLM_CHECK_WITH_INFO(description_.output_vocab_padded_size >= description_.output_vocab_size && description_.output_vocab_padded_size % gws == 0
                                        && lm_head->kernel.dim() == 2 && (size_t)lm_head->kernel.size(0) == description_.output_vocab_padded_size / gws, "invalid LM head layout");
        }
        printTorchTensorData(lm_output_indexes, "lm_output_indexes");
        torch::Tensor lmi_d;
        if (lm_output_indexes.defined()) { buffer_holder_.hold_host(lm_output_indexes); lmi_d = lm_output_indexes.to(torch::kCUDA, true); }
        torch::Tensor last_hidden = (has_context_request && !need_all_logits) ? torch::index_select(hidden, 0, lmi_d.to(torch::kLong)) : hidden;
        printTorchTensorData(last_hidden, "last_hidden");
        // Captured draft sampling reads from the same address on every proposal step.
        torch::Tensor proposal_output;
        if (!need_all_logits && proposal_logits_buffer_.defined()
            && last_hidden.size(0) <= proposal_logits_buffer_.size(0)) {
            proposal_output = proposal_logits_buffer_.narrow(0, 0, last_hidden.size(0));
        }
        GptModelOutputs outputs;
        if (custom_output_enabled_ && has_context_request && inputs.custom_output_indexes.defined() && inputs.custom_output_indexes.numel() > 0) {
            try { outputs.custom_output = runCustomOutput(torch::index_select(hidden, 0, customOutputIndexes(inputs)).to(dataTypeToTorchType(description_.data_type))); }
            catch (const std::exception& err) { outputs.custom_output_error = err.what(); RTP_LLM_LOG_ERROR("custom output processor failed: %s", err.what()); }
        }
        const bool use_dist = shouldUseDistributedArgmax(inputs), emit_bf16 = emit_bf16_logits_ || (emit_bf16_target_verify_logits_ && inputs.is_target_verify);
        torch::Tensor logits, dist_token_ids; bool sharded = false;
        {
            py::gil_scoped_acquire gil;
            auto tup = py_lm_head_module_.attr("forward")(
                last_hidden,
                py::arg("out_logits") = proposal_output.defined() ? py::cast(proposal_output) : py::none(),
                py::arg("emit_bf16") = emit_bf16,
                py::arg("use_distributed_argmax") = use_dist, py::arg("compute_top1_token") = use_dist,
                py::arg("apply_d2t") = false, py::arg("gather_full_vocab") = false).cast<py::tuple>();
            logits = tup[0].cast<torch::Tensor>(); dist_token_ids = tup[1].is_none() ? torch::Tensor() : tup[1].cast<torch::Tensor>(); sharded = tup[2].cast<bool>();
        }
        printTorchTensorData(logits, "logits");
        if (sharded) { if (use_dist && dist_token_ids.defined()) outputs.token_ids = dist_token_ids; else logits = gatherLocalLogitsToFullVocab(logits); }
        if (check_nan_) RTP_LLM_CHECK_WITH_INFO(!torch::isnan(last_hidden).any().item<bool>() && !torch::isnan(logits).any().item<bool>(), "NAN in logits/hidden");
        outputs.logits = logits; outputs.hidden_states = last_hidden; outputs.all_hidden_states = hidden;
        if (need_all_logits) {
            const auto oi = lmi_d.to(torch::kLong);
            outputs.all_logits = logits; outputs.logits = torch::index_select(logits, 0, oi); outputs.hidden_states = torch::index_select(hidden, 0, oi);
        } else if (merged_eagle3_hidden.defined()) outputs.all_hidden_states = merged_eagle3_hidden;
        return outputs;
    }
    GptModelOutputs outputs; outputs.all_hidden_states = hidden; return outputs;
}

GptModelOutputs PyWrappedModel::forwardPostLayersLastHidden(torch::Tensor hidden, const GptModelInputs& inputs) {
    if (inputs.skip_lm_head || !weights_.lm_head || !py_lm_head_module_ || py_lm_head_module_.is_none()) {
        GptModelOutputs outputs; outputs.all_hidden_states = hidden; return outputs;
    }
    return forwardPostLayers(hidden, false, false, torch::Tensor(), hidden.size(0), inputs, torch::Tensor(), true);
}

PPIntermediateTensors PyWrappedModel::makePPWarmUpInputTensors(const GptModelInputs& inputs, bool enable_cp) {
    /** Keep request inputs global; only fabricated upstream activations use the local token count. */
    int64_t    local_token_num   = inputs.combo_tokens.numel();
    const auto decode_batch_size = inputs.sequence_lengths.size(0);
    const auto batch_size        = inputs.input_lengths.size(0);
    if (enable_cp && batch_size != decode_batch_size) {
        /** Match CP handleInputs by padding each prefill sequence before splitting. */
        const auto* input_lengths = inputs.input_lengths.data_ptr<int32_t>();
        local_token_num           = decode_batch_size;
        for (int64_t i = decode_batch_size; i < batch_size; ++i) {
            local_token_num += makeZigzagTokenLayout(input_lengths[i], device_props_.tp_size).token_count_per_rank;
        }
    }

    auto hidden_template =
        torch::zeros({local_token_num, hidden_size_},
                     torch::TensorOptions().dtype(dataTypeToTorchType(description_.data_type)).device(torch::kCUDA));

    py::gil_scoped_acquire gil;
    try {
        auto tensors = py_model_.attr("make_empty_intermediate_tensors")(hidden_template)
                           .cast<std::map<std::string, torch::Tensor>>();
        RTP_LLM_CHECK_WITH_INFO(!tensors.empty(), "Python model returned no PP warmup intermediate tensors");
        for (const auto& [name, tensor] : tensors) {
            RTP_LLM_CHECK_WITH_INFO(tensor.defined(), "PP warmup intermediate tensor [%s] is undefined", name.c_str());
            RTP_LLM_CHECK_WITH_INFO(
                tensor.is_cuda(), "PP warmup intermediate tensor [%s] must be on CUDA", name.c_str());
        }
        return PPIntermediateTensors{std::move(tensors)};
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("Python model failed to construct PP warmup intermediate tensors:\n%s", e.what());
        throw;
    }
}

void PyWrappedModel::holdInputsHostBuffers(const GptModelInputs& inputs) {
    buffer_holder_.hold_host(inputs.combo_tokens);
    buffer_holder_.hold_host(inputs.input_lengths);
    buffer_holder_.hold_host(inputs.input_lengths_host);
    buffer_holder_.hold_host(inputs.sequence_lengths);
    buffer_holder_.hold_host(inputs.sequence_lengths_host);
    buffer_holder_.hold_host(inputs.lm_output_indexes);
    buffer_holder_.hold_host(inputs.prefix_lengths);
    buffer_holder_.hold_host(inputs.prefix_lengths_host);
    buffer_holder_.hold_host(inputs.cache_store_publish_start_tokens);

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
    buffer_holder_.hold_host(inputs.request_deadline_ms);
    buffer_holder_.hold_host(inputs.cache_keys);
}

}  // namespace rtp_llm
