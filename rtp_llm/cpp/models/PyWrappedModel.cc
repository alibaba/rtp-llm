#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/cuda_graph/prepared_attention_inputs_guard.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagTokenLayout.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/utils/DebugUtils.h"
#include "rtp_llm/cpp/utils/utils.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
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
#include <cuda_runtime_api.h>
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/attention_input_metadata.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#include <ATen/ops/_scaled_mm.h>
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
            writer_->finishSubmissions();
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

GraphBase* PyWrappedModel::selectDirectGraphRunner(
    size_t batch_size, bool is_prefill, bool is_target_verify, bool is_draft_extend, size_t tokens_per_bs) const {
    if (!is_prefill_cuda_graph_mode_ && is_prefill && generation_prefill_graph_runner_) {
        return generation_prefill_graph_runner_.get();
    }
    if (!variant_graph_runners_.empty() && (is_target_verify || is_draft_extend)) {
        if (batch_size > 0) {
            const int desired_tokens = tokens_per_bs > 0 ?
                                           static_cast<int>(tokens_per_bs) :
                                           static_cast<int>(sp_config_.resolveProposeStepForBatchSize(batch_size) + 1);
            if (batch_size >= primary_min_bs_ && batch_size <= primary_max_bs_
                && desired_tokens == primary_num_tokens_per_bs_) {
                return graph_runner_.get();
            }
            for (const auto& variant : variant_graph_runners_) {
                if (batch_size >= variant.min_bs && batch_size <= variant.max_bs
                    && variant.num_tokens_per_bs == desired_tokens) {
                    return variant.runner.get();
                }
            }
            if (desired_tokens == primary_num_tokens_per_bs_) {
                return graph_runner_.get();
            }
            for (const auto& variant : variant_graph_runners_) {
                if (variant.num_tokens_per_bs == desired_tokens) {
                    return variant.runner.get();
                }
            }
        }
    }
    return graph_runner_.get();
}

GraphBase* PyWrappedModel::selectGraphRunner(const torch_ext::PyAttentionInputs& attention_inputs) const {
    const size_t bs = attention_inputs.input_lengths.defined() ?
                          static_cast<size_t>(attention_inputs.input_lengths.size(0)) :
                          0;
    size_t       tokens_per_bs = 0;
    if ((attention_inputs.is_target_verify || attention_inputs.is_draft_extend) && bs > 0
        && attention_inputs.total_tokens > 0 && attention_inputs.total_tokens % static_cast<int>(bs) == 0) {
        tokens_per_bs = static_cast<size_t>(attention_inputs.total_tokens) / bs;
    }
    return selectDirectGraphRunner(bs,
                                   attention_inputs.is_prefill,
                                   attention_inputs.is_target_verify,
                                   attention_inputs.is_draft_extend,
                                   tokens_per_bs);
}

CudaGraphState& PyWrappedModel::selectGraphState(const torch_ext::PyAttentionInputs& attention_inputs) {
    if (!is_prefill_cuda_graph_mode_ && attention_inputs.is_prefill && generation_prefill_graph_runner_) {
        return generation_prefill_cuda_graph_state_;
    }
    GraphBase* selected = selectGraphRunner(attention_inputs);
    for (auto& variant : variant_graph_runners_) {
        if (variant.runner.get() == selected) {
            return variant.state;
        }
    }
    return graph_state_;
}

void PyWrappedModel::cleanupAfterConstructionFailure() noexcept {
    try {
        py::gil_scoped_acquire gil;
        held_attn_pyobj_      = py::object();
        py_forward_method_    = py::object();
        draft_w4a8_forward_   = py::object();
        draft_w4a8_linear_    = py::object();
        fp8_deepgemm_forward_ = py::object();
        fp8_deepgemm_linear_  = py::object();
        generation_prefill_graph_runner_.reset();
        variant_graph_runners_.clear();
        if (graph_runner_ && graph_runner_->captureSessionMayBeDirty()) {
            (void)graph_runner_.release();
        } else {
            graph_runner_.reset();
        }
        if (py_model_ && py::hasattr(py_model_, "close")) {
            if (owns_py_model_) {
                py_model_.attr("close")();
            }
            py_model_ = py::object();
        } else {
            py_model_.release();
        }
    } catch (const std::exception& e) {
        // A failed drain must keep its storage owner alive. Never let member
        // destruction decrement this handle after the GIL guard has unwound.
        draft_w4a8_forward_.release();
        draft_w4a8_linear_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("PyWrappedModel construction cleanup failed: %s", e.what());
    } catch (...) {
        draft_w4a8_forward_.release();
        draft_w4a8_linear_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("PyWrappedModel construction cleanup failed with unknown exception");
    }
}

void PyWrappedModel::releaseBuffers() {
    decode_continuation_ = {};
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

bool PyWrappedModel::hasSpeculativeTargetCommitHooks() const {
    return has_speculative_target_commit_hooks_;
}

std::optional<bool> PyWrappedModel::reduceSpeculativeTargetPrepareStatus(bool local_ok) {
    if (!has_speculative_target_status_reducer_) {
        return std::nullopt;
    }
    py::gil_scoped_acquire gil;
    // Native waiting releases the GIL. Do not catch errors and switch transports:
    // the published generation may already have been consumed by the peer.
    return py_model_.attr("reduce_speculative_target_prepare_status")(local_ok).cast<bool>();
}

std::string PyWrappedModel::prepareSpeculativeTargetCommit(const torch::Tensor& accept_len) {
    if (!has_speculative_target_commit_hooks_) {
        return {};
    }
    py::gil_scoped_acquire gil;
    try {
        py_model_.attr("prepare_speculative_target_commit")(accept_len);
        return {};
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("Speculative target commit prepare failed: %s", e.what());
        return e.what();
    } catch (...) {
        RTP_LLM_LOG_ERROR("Speculative target commit prepare failed with an unknown exception");
        return "unknown speculative target commit prepare failure";
    }
}

std::string PyWrappedModel::finishSpeculativeTargetCommit(bool commit) {
    if (!has_speculative_target_commit_hooks_) {
        return {};
    }
    py::gil_scoped_acquire gil;
    try {
        py_model_.attr("finish_speculative_target_commit")(commit);
        return {};
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("Speculative target commit finish failed (commit=%d): %s", commit, e.what());
        return e.what();
    } catch (...) {
        RTP_LLM_LOG_ERROR("Speculative target commit finish failed with an unknown exception (commit=%d)", commit);
        return "unknown speculative target commit finish failure";
    }
}

std::string PyWrappedModel::finalizeSpeculativeTargetCommit() {
    if (!has_speculative_target_commit_hooks_) {
        return {};
    }
    py::gil_scoped_acquire gil;
    try {
        py_model_.attr("finalize_speculative_target_commit")();
        return {};
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("Speculative target commit finalize failed: %s", e.what());
        return e.what();
    } catch (...) {
        RTP_LLM_LOG_ERROR("Speculative target commit finalize failed with an unknown exception");
        return "unknown speculative target commit finalize failure";
    }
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
    try {
        py::gil_scoped_acquire gil;
        held_attn_pyobj_      = py::object();
        py_forward_method_    = py::object();
        draft_w4a8_forward_   = py::object();
        draft_w4a8_linear_    = py::object();
        fp8_deepgemm_forward_ = py::object();
        fp8_deepgemm_linear_  = py::object();
        if (hidden_state_capture_publisher_) {
            hidden_state_capture_publisher_->flushAndClose();
            hidden_state_capture_publisher_.reset();
        }
        generation_prefill_graph_runner_.reset();
        variant_graph_runners_.clear();
        if (graph_runner_ && graph_runner_->captureSessionMayBeDirty()) {
            (void)graph_runner_.release();
        } else {
            graph_runner_.reset();
        }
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
        draft_w4a8_forward_.release();
        draft_w4a8_linear_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("Python error during PyWrappedModel destruction: %s", e.what());
    } catch (const std::exception& e) {
        draft_w4a8_forward_.release();
        draft_w4a8_linear_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("C++ error during PyWrappedModel destruction: %s", e.what());
    } catch (...) {
        draft_w4a8_forward_.release();
        draft_w4a8_linear_.release();
        py_model_.release();
        RTP_LLM_LOG_ERROR("Unknown error during PyWrappedModel destruction");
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
torch_ext::PyAttentionInputs PyWrappedModel::buildPyAttentionInputs(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.buildPyAttentionInputs");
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
    torch::Tensor prefix_lengths_host_shadow;
    if (inputs.prefix_lengths_host.defined() && inputs.prefix_lengths_host.is_cpu()
        && (!py_attn_inputs.prefix_lengths.defined()
            || inputs.prefix_lengths_host.numel() == py_attn_inputs.prefix_lengths.numel())) {
        prefix_lengths_host_shadow = normalize_i32(inputs.prefix_lengths_host);
    }
    torch::Tensor input_lengths_host_shadow;
    if (inputs.input_lengths_host.defined() && inputs.input_lengths_host.is_cpu()
        && (!py_attn_inputs.input_lengths.defined()
            || inputs.input_lengths_host.numel() == py_attn_inputs.input_lengths.numel())) {
        input_lengths_host_shadow = normalize_i32(inputs.input_lengths_host);
    }
#if !USING_CUDA
    // Non-CUDA platforms only support the host metadata pipeline (the device
    // branch below needs the CUDA-only metadata kernel), so lift any
    // CUDA-resident lengths (e.g. from the MTP device-state fast path) back
    // to host before branching.
    for (auto* t : {&py_attn_inputs.prefix_lengths, &py_attn_inputs.sequence_lengths, &py_attn_inputs.input_lengths}) {
        if (t->defined() && t->is_cuda()) {
            if (t == &py_attn_inputs.prefix_lengths && prefix_lengths_host_shadow.defined()) {
                *t = prefix_lengths_host_shadow;
            } else if (t == &py_attn_inputs.input_lengths && input_lengths_host_shadow.defined()) {
                *t = input_lengths_host_shadow;
            } else {
                *t = normalize_i32(t->cpu());
            }
        }
    }
#endif
    const bool prefix_lengths_on_cuda =
        py_attn_inputs.prefix_lengths.defined() && py_attn_inputs.prefix_lengths.is_cuda();
    const bool input_lengths_on_cuda =
        py_attn_inputs.input_lengths.defined() && py_attn_inputs.input_lengths.is_cuda();
    // Preserve CUDA prefix_lengths / input_lengths on device before updating host
    // fields on prefill so we avoid both a D2H copy and a redundant H2D round-trip.
    if (prefix_lengths_on_cuda) {
        py_attn_inputs.prefix_lengths_device = py_attn_inputs.prefix_lengths;
    } else if (prefix_lengths_host_shadow.defined()) {
        py_attn_inputs.prefix_lengths_device = tensorHoldHostAndToCuda(prefix_lengths_host_shadow);
    } else {
        py_attn_inputs.prefix_lengths_device = to_device_i32(py_attn_inputs.prefix_lengths);
    }
    if (input_lengths_on_cuda) {
        py_attn_inputs.input_lengths_device = py_attn_inputs.input_lengths;
    } else if (input_lengths_host_shadow.defined()) {
        py_attn_inputs.input_lengths_device = tensorHoldHostAndToCuda(input_lengths_host_shadow);
    } else {
        py_attn_inputs.input_lengths_device = to_device_i32(py_attn_inputs.input_lengths);
    }
    py_attn_inputs.mtp_indexer_seed_rows = to_device_i32(inputs.lm_output_indexes);

    if (inputs.combo_position_ids.defined()) {
        py_attn_inputs.combo_position_ids = tensorHoldHostAndToCuda(inputs.combo_position_ids);
    }

    // Calculate cu_seqlens
    int    batch_size               = py_attn_inputs.input_lengths.size(0);
    size_t context_batch_size       = py_attn_inputs.prefix_lengths.size(0);
    size_t decode_batch_size        = py_attn_inputs.sequence_lengths.size(0);
    py_attn_inputs.dtype            = dataTypeToTorchType(description_.data_type);
    py_attn_inputs.is_prefill       = !decode_batch_size;
    py_attn_inputs.is_target_verify = inputs.is_target_verify;
    py_attn_inputs.is_draft_extend  = inputs.is_draft_extend;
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

    // On prefill (context_batch_size > 0), expose host shadows via prefix_lengths
    // and input_lengths even when device_input keeps the original tensors on CUDA
    // (keep decode input_lengths on CUDA so zero-sync decode paths and graphs are
    // unaffected).
    if (context_batch_size > 0) {
        if (prefix_lengths_host_shadow.defined()) {
            py_attn_inputs.prefix_lengths = prefix_lengths_host_shadow;
        } else if (!input_lengths_on_cuda && prefix_lengths_on_cuda) {
            py_attn_inputs.prefix_lengths = normalize_i32(py_attn_inputs.prefix_lengths.cpu());
        }
        if (input_lengths_host_shadow.defined()) {
            py_attn_inputs.input_lengths = input_lengths_host_shadow;
        }
    } else if (!input_lengths_on_cuda && prefix_lengths_on_cuda) {
        // Decode batches have context_batch_size == 0 (empty prefix_lengths).
        // Keep prefix_lengths on CPU when input_lengths is on CPU so the host
        // calculatePaddingOffset path does not reject an empty CUDA tensor
        // (e.g. from MtpExecutor::draftModelDecode when CUDA graph is disabled).
        py_attn_inputs.prefix_lengths = torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCPU));
    }

    const auto cuda_i32 = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    const auto host_i32 = torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true);

    if (context_batch_size > 0 && input_lengths_on_cuda) {
        if (input_lengths_host_shadow.defined()) {
            auto        cu_seqlens = torch::empty({batch_size + 1}, host_i32);
            auto*       cu_ptr     = cu_seqlens.data_ptr<int32_t>();
            const auto* len_ptr    = input_lengths_host_shadow.data_ptr<int32_t>();
            cu_ptr[0]              = 0;
            for (int i = 0; i < batch_size; ++i) {
                cu_ptr[i + 1] = cu_ptr[i] + len_ptr[i];
            }
            py_attn_inputs.cu_seqlens = std::move(cu_seqlens);
            buffer_holder_.hold_host(py_attn_inputs.cu_seqlens);
            py_attn_inputs.total_tokens = cu_ptr[batch_size];
        } else {
            py_attn_inputs.total_tokens =
                inputs.combo_tokens.defined() ? static_cast<int>(inputs.combo_tokens.numel()) : 0;
            py_attn_inputs.cu_seqlens = torch::empty({0}, host_i32);
        }
        // Must match cu_kv_seqlens_device's definition (input_lengths +
        // prefix_lengths): the CUDA graph padding fill copies this scalar into
        // the cu_kv_seqlens tail, and a prefix-less value makes the array
        // non-monotonic whenever prefix reuse / target verify is active.
        // prefix_lengths here is a source tensor (never a deferred H2D copy),
        // so summing it is safe; item() adds one stream sync only if host shadow
        // is unavailable on a non-verify sparse prefill.
        int64_t    prefix_sum = 0;
        const bool has_host_prefix =
            prefix_lengths_host_shadow.defined()
            || (py_attn_inputs.prefix_lengths.defined() && !py_attn_inputs.prefix_lengths.is_cuda());
        const bool needs_exact_prefix_sum =
            has_host_prefix
            || (!py_attn_inputs.is_target_verify && !py_attn_inputs.is_draft_extend
                && description_.attention_conf.is_sparse);
        if (needs_exact_prefix_sum && py_attn_inputs.prefix_lengths.defined()
            && py_attn_inputs.prefix_lengths.numel() > 0) {
            if (has_host_prefix) {
                auto host_prefix = prefix_lengths_host_shadow.defined() ?
                                       prefix_lengths_host_shadow :
                                       (py_attn_inputs.prefix_lengths.scalar_type() == torch::kInt32 ?
                                            py_attn_inputs.prefix_lengths.contiguous() :
                                            py_attn_inputs.prefix_lengths.to(torch::kCPU, torch::kInt32).contiguous());
                const auto* ptr  = host_prefix.data_ptr<int32_t>();
                for (int64_t i = 0; i < host_prefix.numel(); ++i) {
                    prefix_sum += ptr[i];
                }
            } else {
                prefix_sum = py_attn_inputs.prefix_lengths.sum().item<int64_t>();
            }
        }
        py_attn_inputs.context_total_kv_length = py_attn_inputs.total_tokens + static_cast<int>(prefix_sum);
        py_attn_inputs.cu_seqlens_device       = torch::empty({batch_size + 1}, cuda_i32);
        py_attn_inputs.cu_kv_seqlens_device    = torch::empty({batch_size + 1}, cuda_i32);
        py_attn_inputs.padding_offset          = torch::empty({py_attn_inputs.total_tokens}, cuda_i32);
#if USING_CUDA
        if (!prefix_lengths_on_cuda) {
            // A CUDA input length can accompany a host prefix on MTP prefix
            // hits or fallback paths. Its device mirror is a deferred H2D
            // destination: fill it on this stream before the metadata kernel reads it.
            fusedCopy(d2d_copies_);
            d2d_copies_.clear();
        }
        invokeBuildAttentionInputMetadata(py_attn_inputs.input_lengths_device,
                                          py_attn_inputs.prefix_lengths_device,
                                          py_attn_inputs.cu_seqlens_device,
                                          py_attn_inputs.cu_kv_seqlens_device,
                                          py_attn_inputs.padding_offset,
                                          c10::cuda::getCurrentCUDAStream().stream());
#else
        RTP_LLM_FAIL("device attention input metadata requires CUDA");
#endif
    } else if (context_batch_size > 0) {
        torch::Tensor cu_seqlens    = torch::zeros({batch_size + 1}, host_i32);
        torch::Tensor cu_kv_seqlens = torch::zeros({batch_size + 1}, host_i32);

        cu_seqlens.slice(0, 1, context_batch_size + 1) = py_attn_inputs.input_lengths.cumsum(0);
        cu_kv_seqlens.slice(0, 1, context_batch_size + 1) =
            py_attn_inputs.input_lengths.add(py_attn_inputs.prefix_lengths).cumsum(0);

        py_attn_inputs.context_total_kv_length = cu_kv_seqlens[context_batch_size].item<int>();
        py_attn_inputs.total_tokens            = cu_seqlens[batch_size].item<int>();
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
    if (py_attn_inputs.is_target_verify && inputs.sequence_lengths_plus_1.defined()) {
        py_attn_inputs.sequence_lengths_plus_1_device = to_device_i32(inputs.sequence_lengths_plus_1);
    } else if (py_attn_inputs.is_target_verify) {
        py_attn_inputs.sequence_lengths_plus_1_device = plus_1_to_device(inputs.prefix_lengths);
    } else {
        py_attn_inputs.sequence_lengths_plus_1_device = plus_1_to_device(inputs.sequence_lengths);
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
                // Async writer reads via raw host pointers; MTP device-state
                // paths may carry CUDA block tables here.
                py_attn_inputs.cache_store_inputs->host_kv_cache_offset = py_attn_inputs.kv_cache_block_id.is_cuda() ?
                                                                              py_attn_inputs.kv_cache_block_id.cpu() :
                                                                              py_attn_inputs.kv_cache_block_id;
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

    /** Match payload rows by tag: a PP stage's local group order can differ from the incoming plan. */
    torch_ext::AttentionInputsByTag by_tag;
    for (const auto& group : model_groups) {
        const auto payload_row  = std::find(group_tags.begin(), group_tags.end(), group.tag) - group_tags.begin();
        auto       group_inputs = py_attn_inputs;
        group_inputs.kv_cache_kernel_block_id        = inputs.kv_cache_kernel_block_id[payload_row];
        group_inputs.kv_cache_kernel_block_id_device = tensorHoldHostAndToCuda(group_inputs.kv_cache_kernel_block_id);
        if (inputs.kv_cache_block_id.defined()) {
            group_inputs.kv_cache_block_id = inputs.kv_cache_block_id[payload_row];
            if (group_inputs.cache_store_inputs.has_value()) {
                group_inputs.cache_store_inputs->host_kv_cache_offset = group_inputs.kv_cache_block_id.is_cuda() ?
                                                                            group_inputs.kv_cache_block_id.cpu() :
                                                                            group_inputs.kv_cache_block_id;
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
                                                                        const torch::Tensor&  prepared_position_ids) {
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
        bert_embedding_inputs.combo_tokens_type_ids = inputs.combo_tokens_type_ids.cuda();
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

    PyCacheStoreInputs cache_store_inputs;
    bool        has_d2h               = false;
    const auto& block_ids             = inputs.kv_cache_block_id;
    auto        use_host_shadow_or_d2h = [&has_d2h](const torch::Tensor& dev,
                                             const torch::Tensor& host_shadow) -> torch::Tensor {
        if (host_shadow.defined() && host_shadow.is_cpu() && (!dev.defined() || host_shadow.numel() == dev.numel())) {
            if (host_shadow.scalar_type() == torch::kInt32 && host_shadow.is_contiguous()) {
                return host_shadow;
            }
            return host_shadow.scalar_type() == torch::kInt32 ? host_shadow.contiguous() :
                                                                host_shadow.to(torch::kInt32).contiguous();
        }
        return toHostAsync(dev, has_d2h);
    };
    cache_store_inputs.host_kv_cache_offset  = block_ids.defined() && block_ids.is_cuda() ? block_ids.cpu() : block_ids;
    cache_store_inputs.input_lengths_host  = use_host_shadow_or_d2h(inputs.input_lengths, inputs.input_lengths_host);
    cache_store_inputs.prefix_lengths_host = use_host_shadow_or_d2h(inputs.prefix_lengths, inputs.prefix_lengths_host);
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
        embedding_inputs.combo_tokens_type_ids = inputs.combo_tokens_type_ids.cuda();
    }
    if (inputs.text_tokens_mask.defined()) {
        embedding_inputs.text_tokens_mask = inputs.text_tokens_mask.cuda();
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

void PyWrappedModel::prepareAttentionInputs(const GptModelInputs& inputs, bool skip_forward_event_sync) {
    RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs");
    decode_continuation_ = {};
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

    torch_ext::PyAttentionInputs attention_inputs;
    {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(build)");
        attention_inputs = buildPyAttentionInputs(inputs);
        // Fake/warmup streams alias reserved block zero and have no live cache rows.
        attention_inputs.is_s_padded = inputs.warmup || inputs.is_fake_stream;
    }
    if (!inputs.warmup && inputs.pd_separation) {
        attention_inputs.cache_store_inputs = prepareWriteCacheParams(inputs);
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
    for (auto& variant : variant_graph_runners_) {
        variant.state = CudaGraphState();
    }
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
    auto* runner          = selectGraphRunner(attention_inputs_);
    auto& state           = selectGraphState(attention_inputs_);
    if (moe_forward_allows_graph_ && enable_cuda_graph_ && runner != nullptr
        && runner->canRun(py_model_inputs, state, CudaGraphCheckMode::PREPARE)) {
        RTP_LLM_PROFILE_SCOPE("py_model.prepareAttentionInputs(cuda_graph_prepare)");
        runner->prepareAttentionInputs(py_model_inputs, state, skip_forward_event_sync);
    }
    prepared_guard.commit();
}

void PyWrappedModel::updateKVCacheKernelBlockId(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.updateKVCacheKernelBlockId");
    decode_continuation_ = {};
    if (!inputs.kv_cache_kernel_block_id.defined() || !prepared_attention_inputs_.load(std::memory_order_acquire)) {
        return;
    }

    d2d_copies_.clear();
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
        auto* runner          = selectGraphRunner(attention_inputs_);
        auto& state           = selectGraphState(attention_inputs_);
        if (runner != nullptr && runner->canRun(py_model_inputs, state, CudaGraphCheckMode::PREPARE)) {
            runner->updateKVCacheKernelBlockId(py_model_inputs, state);
        }
    }
}

GptModelOutputs PyWrappedModel::forward(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.forward");
    decode_continuation_ = {};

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
    cp_mtp_last_hidden_states_ = torch::Tensor();
    {
        GptModelOutputs direct_outputs;
        if (tryForwardDirectDecodeStep0(inputs, direct_outputs)) {
            RTP_LLM_PROFILE_SCOPE("py_model.forward(direct_decode_step0)");
            return direct_outputs;
        }
        if (tryForwardDirectTargetVerify(inputs, direct_outputs)) {
            RTP_LLM_PROFILE_SCOPE("py_model.forward(direct_target_verify)");
            return direct_outputs;
        }
        if (tryForwardDirectDraftPrefill(inputs, direct_outputs)) {
            RTP_LLM_PROFILE_SCOPE("py_model.forward(direct_draft_prefill)");
            return direct_outputs;
        }
    }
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
    const auto with_generation_prefill_cuda_graph_status = [&](GptModelOutputs outputs) {
        outputs.generation_prefill_cuda_graph_status = generation_prefill_cuda_graph_status;
        return outputs;
    };

    try {
        RTP_LLM_LOG_DEBUG("Calling forward method on Python object instance.");

        PyContextParallelParams cp_params;
        if (device_props_.enable_prefill_cp && has_context_request) {
            /** Build rank-local inputs and CP metadata, including configured MTP hidden-state layout. */
            context_parallel_processor_->handleInputs(const_cast<GptModelInputs&>(inputs), cp_params);
            // handleInputs rewrites inputs.input_lengths to rank-local CUDA chunk
            // lengths; clear any stale global host shadow so buildPyAttentionInputs
            // does not substitute global lengths.
            const_cast<GptModelInputs&>(inputs).input_lengths_host.reset();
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
        auto bert_embedding_inputs = buildBertEmbeddingInputs(inputs, combo_position_ids);
        if (!prepared_attention_inputs_.load(std::memory_order_acquire)) {
            prepareAttentionInputs(inputs, /*skip_forward_event_sync=*/true);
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

        auto py_model_inputs = PyModelInputs({token_ids,
                                              input_hiddens,
                                              combo_position_ids,
                                              embedding_inputs,
                                              multimodal_inputs,
                                              attention_inputs_,
                                              attention_inputs_by_tag_,
                                              bert_embedding_inputs});

        py_model_inputs.capture_hidden_states  = capture_hidden_states;
        py_model_inputs.need_all_logits        = inputs.need_all_logits;
        py_model_inputs.need_all_hidden_states = inputs.need_all_hidden_states;
        if (inputs.engram_token_windows.defined()) {
            buffer_holder_.hold_host(inputs.engram_token_windows);
            py_model_inputs.engram_token_windows = inputs.engram_token_windows.to(torch::kCUDA, /*non_blocking=*/true);
        }
        if (has_in_graph_draft_prefill_lm_head_ && inputs.lm_output_indexes.defined()) {
            if (inputs.lm_output_indexes.is_cuda()) {
                auto indexes = inputs.lm_output_indexes.scalar_type() == torch::kInt32 ?
                                   inputs.lm_output_indexes :
                                   inputs.lm_output_indexes.to(torch::kInt32);
                py_model_inputs.lm_output_indexes = indexes.is_contiguous() ? indexes : indexes.contiguous();
            } else {
                auto host_indexes = inputs.lm_output_indexes.scalar_type() == torch::kInt32 ?
                                        inputs.lm_output_indexes.contiguous() :
                                        inputs.lm_output_indexes.to(torch::kInt32).contiguous();
                if (!host_indexes.is_pinned()) {
                    host_indexes = host_indexes.pin_memory();
                }
                buffer_holder_.hold_host(host_indexes);
                py_model_inputs.lm_output_indexes = host_indexes.to(torch::kCUDA, /*non_blocking=*/true);
            }
        }
        py_model_inputs.pp_intermediates = inputs.pp_intermediates;
        PyModelOutputs py_model_outputs;
        torch::Tensor  graph_logits;
        torch::Tensor  graph_token_ids;
        torch::Tensor  graph_selected_hidden;

        // Cast the Python object to PyModelOutputs and extract hidden states
        auto*      graph_runner = selectGraphRunner(py_model_inputs.attention_inputs);
        auto&      graph_state  = selectGraphState(py_model_inputs.attention_inputs);
        const bool is_generation_prefill_runner =
            graph_runner != nullptr && graph_runner == generation_prefill_graph_runner_.get();
        if (!capture_hidden_states && owns_generation_prefill_cuda_graph_ && has_context_request
            && generation_prefill_graph_runner_ != nullptr && !is_generation_prefill_runner) {
            generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::MIXED_PREFILL_DECODE_NOT_SUPPORTED;
        }
        const bool can_run_graph = moe_forward_allows_graph_ && !capture_hidden_states && enable_cuda_graph_
                                   && graph_runner != nullptr && graph_runner->canRun(py_model_inputs, graph_state);
        // The eager Python instance retains this wrapper's SEED/REUSE role and
        // shares its request-local TopK buffer with the graph clones. Batches
        // outside the captured buckets must use that same role eagerly.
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
            py_model_outputs                             = graph_runner->forward(py_model_inputs, graph_state);
            graph_logits                                 = graph_runner->lastReplayedLogits();
            graph_token_ids                              = graph_runner->lastReplayedTokenIds();
            if (auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(graph_runner)) {
                graph_selected_hidden = cuda_graph_runner->lastReplayedSelectedHidden();
            }
            if (is_generation_prefill_runner) {
                generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::REPLAYED;
            }
            RTP_LLM_LOG_DEBUG("[PyWrappedModel] CUDA graph forward completed");
        } else {
            py::gil_scoped_acquire gil;
            RTP_LLM_PROFILE_SCOPE("py_model.forward(normal)");
            RTP_LLM_LOG_DEBUG("[PyWrappedModel] using normal forward, is_target_verify=%d, is_prefill=%d",
                              py_model_inputs.attention_inputs.is_target_verify,
                              py_model_inputs.attention_inputs.is_prefill);
            held_attn_pyobj_ = py_model_.attr("prepare_fmha_impl")(py_model_inputs, false);
            auto outputs     = py_forward_method_(py_model_inputs, held_attn_pyobj_);
            py_model_outputs = outputs.cast<PyModelOutputs>();
        }

        cache_store_write_cycle.finish();

        RTP_LLM_LOG_DEBUG("Python object instance forward method called successfully.");
        auto attach_model_outputs = [&py_model_outputs](GptModelOutputs outputs) {
            if (py_model_outputs.mtp_target_hidden_states.defined()) {
                outputs.mtp_target_hidden_states = py_model_outputs.mtp_target_hidden_states;
            }
            outputs.pp_intermediates = py_model_outputs.pp_intermediates;
            return outputs;
        };
        if (!py_model_outputs.pp_intermediates.empty()) {
            /** Non-tail stages may return only boundary tensors; leave their layout intact for the next stage. */
            return with_generation_prefill_cuda_graph_status(attach_model_outputs(GptModelOutputs{}));
        }
        /** Capture consumes the packed Python output directly; ordinary outputs retain their owned clone unless borrowed. */
        const bool borrow_hidden =
            borrow_direct_decode_hidden_outputs_ && !inputs.need_all_hidden_states && !check_nan_;
        auto hidden_states =
            (capture_hidden_states || borrow_hidden) ? py_model_outputs.hidden_states : py_model_outputs.hidden_states.clone();
        const bool has_active_custom_output =
            custom_output_enabled_ && has_context_request && inputs.custom_output_indexes.defined()
            && inputs.custom_output_indexes.numel() > 0;
        const bool is_target_verify_fast_path =
            has_context_request && inputs.is_target_verify && inputs.lm_output_indexes.defined()
            && inputs.lm_output_indexes.numel() == hidden_states.size(0);
        const bool is_draft_prefill_fast_path =
            graph_logits.defined() && has_context_request && has_in_graph_draft_prefill_lm_head_
            && !inputs.is_target_verify && inputs.lm_output_indexes.defined()
            && inputs.lm_output_indexes.numel() == graph_logits.size(0);
        if (graph_logits.defined() && !inputs.skip_lm_head && !inputs.need_all_logits && !inputs.need_all_hidden_states
            && !capture_hidden_states && dspark_model_role_ == DSparkModelRole::NONE
            && !(device_props_.enable_prefill_cp && has_context_request) && !has_active_custom_output
            && (!has_context_request || is_target_verify_fast_path || is_draft_prefill_fast_path)) {
            GptModelOutputs outputs;
            const bool      borrow_logits = inputs.allow_borrowed_graph_logits && !inputs.need_all_logits && !check_nan_;
            if (graph_token_ids.defined()) {
                if (shouldUseDistributedArgmax(inputs)) {
                    outputs.logits    = borrow_logits ? graph_logits : graph_logits.clone();
                    outputs.token_ids = borrow_logits ? graph_token_ids : graph_token_ids.clone();
                } else {
                    outputs.logits = gatherLocalLogitsToFullVocab(graph_logits);
                }
            } else {
                outputs.logits = borrow_logits ? graph_logits : graph_logits.clone();
            }
            outputs.all_hidden_states     = hidden_states;
            if (is_draft_prefill_fast_path) {
                RTP_LLM_CHECK_WITH_INFO(graph_logits.size(0) == inputs.input_lengths.size(0),
                                        "draft prefill CUDA graph logits rows (%ld) != batch_size (%ld)",
                                        graph_logits.size(0),
                                        inputs.input_lengths.size(0));
                outputs.hidden_states = graph_selected_hidden.defined() ?
                                            (borrow_hidden ? graph_selected_hidden : graph_selected_hidden.clone()) :
                                            hidden_states;
            } else {
                RTP_LLM_CHECK_WITH_INFO(graph_logits.size(0) == hidden_states.size(0),
                                        "CUDA graph logits rows (%ld) != hidden_states rows (%ld)",
                                        graph_logits.size(0),
                                        hidden_states.size(0));
                outputs.hidden_states = hidden_states;
            }
            if (check_nan_) {
                RTP_LLM_CHECK_WITH_INFO(!torch::isnan(outputs.hidden_states).any().item<bool>(),
                                        "NAN detected in last_hidden");
                if (outputs.all_hidden_states.unsafeGetTensorImpl() != outputs.hidden_states.unsafeGetTensorImpl()) {
                    RTP_LLM_CHECK_WITH_INFO(!torch::isnan(outputs.all_hidden_states).any().item<bool>(),
                                            "NAN detected in all_hidden_states");
                }
                RTP_LLM_CHECK_WITH_INFO(!torch::isnan(outputs.logits).any().item<bool>(), "NAN detected in logits");
            }
#if USING_CUDA || USING_ROCM
            auto tensor_has_elems = [](const torch::Tensor& tensor) {
                return tensor.defined() && tensor.numel() > 0;
            };
            auto* cuda_graph_runner = can_run_graph ? dynamic_cast<CudaGraphRunner*>(graph_runner) : nullptr;
            if (cuda_graph_runner != nullptr && !is_generation_prefill_runner && !is_prefill_cuda_graph_mode_
                && !has_context_request && !inputs.is_target_verify && !inputs.is_draft_extend && !inputs.warmup
                && !inputs.is_fake_stream && !hidden_state_capture_publisher_ && !synchronize_moe_forward_
                && !has_cache_store_work && !attention_inputs_.cache_store_inputs.has_value()
                && mtp_indexer_role_ == MtpIndexerRole::NORMAL && !inputs.multimodal_features.has_value()
                && !inputs.mm_extra_input.has_value() && !tensor_has_elems(inputs.mm_features_locs)
                && !tensor_has_elems(inputs.mm_features_spans) && !tensor_has_elems(inputs.engram_token_windows)
                && !inputs.input_embeddings.has_value() && !tensor_has_elems(inputs.input_embeddings_locs)
                && !tensor_has_elems(inputs.combo_tokens_type_ids) && !tensor_has_elems(inputs.text_tokens_mask)
                && !inputs.need_moe_gating && !inputs.skip_run && !inputs.shutdown
                && !tensor_has_elems(inputs.custom_output_indexes) && inputs.pp_intermediates.empty()
                && py_model_outputs.pp_intermediates.empty() && graph_state.current_batch_size > 0) {
                const int64_t graph_key = cuda_graph_runner->getGraphKey(graph_state);
                if (!cuda_graph_runner->needsHostMirrorsForKey(graph_key)) {
                    const int headroom =
                        cuda_graph_runner->continuationSeqLenHeadroom(py_model_inputs, graph_state);
                    decode_continuation_.valid                    = true;
                    decode_continuation_.graph_key                = graph_key;
                    decode_continuation_.batch_size               = graph_state.current_batch_size;
                    decode_continuation_.seq_len_headroom         = headroom;
                    decode_continuation_.has_input_hiddens        = tensor_has_elems(inputs.last_hidden_states);
                    decode_continuation_.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id;
                }
            }
#endif
            return with_generation_prefill_cuda_graph_status(attach_model_outputs(std::move(outputs)));
        }
        if (dspark_model_role_ != DSparkModelRole::NONE) {
            if (dspark_model_role_ == DSparkModelRole::PROPOSE) {
                // Python returns normalized [B*gamma, hidden_dim]. Reuse the
                // regular C++ lm_head and TP logits gather for every proposal
                // row; the speculative executor owns only Markov sampling.
                return with_generation_prefill_cuda_graph_status(
                    attach_model_outputs(callForwardPostLayers(hidden_states, inputs, true)));
            }
            // Commit only updates the draft KV cache and has no logits
            // consumer. Preserve its row-aligned hidden output for the common
            // CUDA graph contract without running lm_head.
            GptModelOutputs outputs;
            outputs.hidden_states     = hidden_states;
            outputs.all_hidden_states = hidden_states;
            return with_generation_prefill_cuda_graph_status(attach_model_outputs(std::move(outputs)));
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
                    layout_status = execAllReduce({layout_status, ReduceOp::Min, ParallelMode::TP}).buffer;
                }
                if (!local_layout_error.empty() || layout_status.item<int32_t>() == 0) {
                    if (local_layout_error.empty()) {
                        local_layout_error = "captured hidden-state layout contract violation on another TP rank";
                    }
                    hidden_state_capture_publisher_->rejectLayout(std::move(local_layout_error));
                    auto fallback_last_hidden = hidden_state_capture_publisher_->makeFallback(
                        hidden_states, capture_input_ids.numel(), token_ids.device());
                    return with_generation_prefill_cuda_graph_status(attach_model_outputs(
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
            return with_generation_prefill_cuda_graph_status(attach_model_outputs(
                callForwardPostLayers(last_hidden_states, inputs, true, last_hidden_states.size(0))));
        }
        if (device_props_.enable_prefill_cp && has_context_request) {
            if (!inputs.need_all_logits && !inputs.need_all_hidden_states) {
                context_parallel_processor_->handleOutputsLastHidden(hidden_states, inputs, cp_params);
                if (has_mtp_hidden_buffer_ && !has_py_mtp_last_hidden_getter_) {
                    cp_mtp_last_hidden_states_ = hidden_states;
                }
                return with_generation_prefill_cuda_graph_status(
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
            return with_generation_prefill_cuda_graph_status(
                attach_model_outputs(callForwardPostLayers(hidden_states, inputs, true, num_valid_tokens)));
        }
        return with_generation_prefill_cuda_graph_status(
            attach_model_outputs(callForwardPostLayers(hidden_states, inputs, true)));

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

GptModelOutputs PyWrappedModel::finalizeDirectDecodeOutputs(const GptModelInputs& inputs,
                                                            PyModelOutputs&       py_model_outputs,
                                                            const torch::Tensor&  out_logits,
                                                            const char*           caller_name,
                                                            const torch::Tensor&  selected_hidden,
                                                            bool                  is_draft_prefill,
                                                            const torch::Tensor&  out_token_ids) {
    RTP_LLM_CHECK_WITH_INFO(out_logits.defined(), "%s returned undefined logits", caller_name);
    const bool    borrow_logits = inputs.allow_borrowed_graph_logits && !inputs.need_all_logits && !check_nan_;
    const bool    borrow_hidden = borrow_direct_decode_hidden_outputs_ && !inputs.need_all_hidden_states && !check_nan_;
    auto          all_hidden_states =
        borrow_hidden ? py_model_outputs.hidden_states : py_model_outputs.hidden_states.clone();
    const int64_t expected_logits_rows = is_draft_prefill ? inputs.input_lengths.size(0) : all_hidden_states.size(0);
    RTP_LLM_CHECK_WITH_INFO(out_logits.size(0) == expected_logits_rows,
                            "%s logits rows (%ld) != expected rows (%ld)",
                            caller_name,
                            out_logits.size(0),
                            expected_logits_rows);
    GptModelOutputs outputs;
    if (out_token_ids.defined()) {
        if (shouldUseDistributedArgmax(inputs)) {
            outputs.logits    = borrow_logits ? out_logits : out_logits.clone();
            outputs.token_ids = borrow_logits ? out_token_ids : out_token_ids.clone();
        } else {
            outputs.logits = gatherLocalLogitsToFullVocab(out_logits);
        }
    } else {
        outputs.logits = borrow_logits ? out_logits : out_logits.clone();
    }
    outputs.all_hidden_states     = all_hidden_states;
    outputs.hidden_states =
        (is_draft_prefill && selected_hidden.defined()) ?
            (borrow_hidden ? selected_hidden : selected_hidden.clone()) :
            all_hidden_states;
    if (py_model_outputs.mtp_target_hidden_states.defined()) {
        outputs.mtp_target_hidden_states = borrow_hidden ? py_model_outputs.mtp_target_hidden_states :
                                                           py_model_outputs.mtp_target_hidden_states.clone();
    }
    outputs.pp_intermediates = std::move(py_model_outputs.pp_intermediates);
    if (check_nan_) {
        RTP_LLM_CHECK_WITH_INFO(!torch::isnan(outputs.hidden_states).any().item<bool>(),
                                "NAN detected in last_hidden");
        if (outputs.all_hidden_states.unsafeGetTensorImpl() != outputs.hidden_states.unsafeGetTensorImpl()) {
            RTP_LLM_CHECK_WITH_INFO(!torch::isnan(outputs.all_hidden_states).any().item<bool>(),
                                    "NAN detected in all_hidden_states");
        }
        RTP_LLM_CHECK_WITH_INFO(!torch::isnan(outputs.logits).any().item<bool>(), "NAN detected in logits");
    }
    return outputs;
}

bool PyWrappedModel::checkCommonDirectGraphReplay(const GptModelInputs& inputs) const {
    auto tensor_has_elems = [](const torch::Tensor& tensor) {
        return tensor.defined() && tensor.numel() > 0;
    };
    if (dynamic_decode_enabled_ || prepared_attention_inputs_.load(std::memory_order_acquire) || !enable_cuda_graph_
        || !moe_forward_allows_graph_ || device_props_.enable_prefill_cp
        || dspark_model_role_ != DSparkModelRole::NONE || mtp_indexer_role_ != MtpIndexerRole::NORMAL
        || hidden_state_capture_publisher_ != nullptr || synchronize_moe_forward_ || custom_output_enabled_
        || const_cast<PyWrappedModel*>(this)->shouldCaptureHiddenStates(inputs)) {
        return false;
    }
    if (inputs.warmup || inputs.is_fake_stream || inputs.skip_lm_head || inputs.need_all_logits
        || inputs.need_all_hidden_states || inputs.capture_hidden_states || inputs.need_moe_gating || inputs.skip_run
        || inputs.shutdown || inputs.pd_separation || !inputs.pp_intermediates.empty()
        || (inputs.multimodal_features.has_value() && !inputs.multimodal_features->empty())
        || (inputs.mm_extra_input.has_value() && !inputs.mm_extra_input->empty())
        || tensor_has_elems(inputs.mm_features_locs) || tensor_has_elems(inputs.mm_features_spans)
        || tensor_has_elems(inputs.engram_token_windows)
        || (inputs.input_embeddings.has_value() && !inputs.input_embeddings->empty())
        || tensor_has_elems(inputs.input_embeddings_locs) || tensor_has_elems(inputs.combo_tokens_type_ids)
        || tensor_has_elems(inputs.text_tokens_mask) || tensor_has_elems(inputs.custom_output_indexes)) {
        return false;
    }
    return true;
}

bool PyWrappedModel::buildDirectBlockTablesByTag(
    const GptModelInputs&                               inputs,
    int                                                 batch_size,
    std::vector<std::pair<std::string, torch::Tensor>>& out_tables) const {
    out_tables.clear();
    if (!inputs.kv_cache_kernel_block_id.defined() || !inputs.kv_cache_kernel_block_id.is_cuda()
        || inputs.kv_cache_kernel_block_id.scalar_type() != torch::kInt32) {
        return false;
    }
    if (inputs.kv_cache_kernel_block_id.dim() == 2) {
        if (kv_cache_layer_layout_.has_value() && !kv_cache_layer_layout_->topology().hasSingleGlobalGroup()) {
            return false;
        }
        if (!inputs.kv_cache_group_tags.empty()) {
            if (inputs.kv_cache_group_tags.size() != 1 || inputs.kv_cache_group_tags.front().empty()
                || !kv_cache_layer_layout_.has_value()) {
                return false;
            }
            const auto& target_tag   = inputs.kv_cache_group_tags.front();
            const auto& model_groups = kv_cache_layer_layout_->topology().groups();
            const bool  known        = std::any_of(
                model_groups.begin(), model_groups.end(), [&](const auto& g) { return g.tag == target_tag; });
            if (!known) {
                return false;
            }
        }
        out_tables.emplace_back("", inputs.kv_cache_kernel_block_id);
        return true;
    }
    if (inputs.kv_cache_kernel_block_id.dim() == 3) {
        if (!kv_cache_layer_layout_.has_value()) {
            return false;
        }
        const int64_t group_count  = inputs.kv_cache_kernel_block_id.size(0);
        const auto&   group_tags   = inputs.kv_cache_group_tags;
        const auto&   model_groups = kv_cache_layer_layout_->topology().groups();
        if (group_count <= 0 || inputs.kv_cache_kernel_block_id.size(1) != batch_size
            || group_tags.size() != static_cast<size_t>(group_count) || model_groups.empty()) {
            return false;
        }
        if (inputs.kv_cache_group_types.defined()
            && (inputs.kv_cache_group_types.dim() != 1 || inputs.kv_cache_group_types.size(0) != group_count)) {
            return false;
        }
        std::unordered_set<std::string> seen_tags;
        for (const auto& tag : group_tags) {
            if (tag.empty() || !seen_tags.insert(tag).second) {
                return false;
            }
        }
        if (model_groups.size() == 1) {
            const auto it = std::find(group_tags.begin(), group_tags.end(), model_groups.front().tag);
            if (it == group_tags.end()) {
                return false;
            }
            out_tables.emplace_back("", inputs.kv_cache_kernel_block_id[it - group_tags.begin()]);
        } else {
            out_tables.reserve(model_groups.size());
            for (const auto& group : model_groups) {
                const auto it = std::find(group_tags.begin(), group_tags.end(), group.tag);
                if (it == group_tags.end()) {
                    return false;
                }
                out_tables.emplace_back(group.tag, inputs.kv_cache_kernel_block_id[it - group_tags.begin()]);
            }
        }
        return true;
    }
    return false;
}

bool PyWrappedModel::supportsDirectTargetVerifyReplay(size_t batch_size, size_t tokens_per_bs) const {
#if !USING_CUDA
    (void)batch_size;
    (void)tokens_per_bs;
    return false;
#else
    if (batch_size == 0 || tokens_per_bs == 0 || !enable_cuda_graph_ || !moe_forward_allows_graph_
        || dynamic_decode_enabled_ || is_prefill_cuda_graph_mode_ || device_props_.enable_prefill_cp
        || dspark_model_role_ != DSparkModelRole::NONE || mtp_indexer_role_ != MtpIndexerRole::NORMAL
        || hidden_state_capture_publisher_ != nullptr || synchronize_moe_forward_ || custom_output_enabled_) {
        return false;
    }
    const auto* runner = dynamic_cast<const CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/true, false, tokens_per_bs));
    return runner != nullptr
           && runner->hasDirectTargetVerifyReady(static_cast<int>(batch_size), static_cast<int>(tokens_per_bs));
#endif
}

bool PyWrappedModel::supportsDirectDraftPrefillReplay(size_t batch_size, size_t tokens_per_bs) const {
#if !USING_CUDA
    (void)batch_size;
    (void)tokens_per_bs;
    return false;
#else
    if (batch_size == 0 || tokens_per_bs == 0 || !enable_cuda_graph_ || !moe_forward_allows_graph_
        || dynamic_decode_enabled_ || !is_prefill_cuda_graph_mode_ || !has_in_graph_draft_prefill_lm_head_
        || device_props_.enable_prefill_cp || dspark_model_role_ != DSparkModelRole::NONE
        || mtp_indexer_role_ != MtpIndexerRole::NORMAL || hidden_state_capture_publisher_ != nullptr
        || synchronize_moe_forward_ || custom_output_enabled_) {
        return false;
    }
    const auto* runner = dynamic_cast<const CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/false, true, tokens_per_bs));
    return runner != nullptr
           && runner->hasDirectDraftPrefillReady(static_cast<int>(batch_size), static_cast<int>(tokens_per_bs));
#endif
}

bool PyWrappedModel::supportsTargetVerifyCudaGraph(size_t batch_size, size_t tokens_per_bs) const {
#if !USING_CUDA && !USING_ROCM
    (void)batch_size;
    (void)tokens_per_bs;
    return false;
#else
    if (batch_size == 0 || tokens_per_bs == 0 || !enable_cuda_graph_ || !moe_forward_allows_graph_
        || dynamic_decode_enabled_ || is_prefill_cuda_graph_mode_ || device_props_.enable_prefill_cp
        || dspark_model_role_ != DSparkModelRole::NONE || mtp_indexer_role_ != MtpIndexerRole::NORMAL
        || hidden_state_capture_publisher_ != nullptr || synchronize_moe_forward_ || custom_output_enabled_) {
        return false;
    }
    const auto* runner = dynamic_cast<const CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/true, false, tokens_per_bs));
    return runner != nullptr
           && runner->hasTargetVerifyGraphCaptured(static_cast<int>(batch_size), static_cast<int>(tokens_per_bs));
#endif
}

bool PyWrappedModel::supportsDraftPrefillCudaGraph(size_t batch_size, size_t tokens_per_bs) const {
#if !USING_CUDA && !USING_ROCM
    (void)batch_size;
    (void)tokens_per_bs;
    return false;
#else
    if (batch_size == 0 || tokens_per_bs == 0 || !enable_cuda_graph_ || !moe_forward_allows_graph_
        || dynamic_decode_enabled_ || !is_prefill_cuda_graph_mode_ || device_props_.enable_prefill_cp
        || dspark_model_role_ != DSparkModelRole::NONE || mtp_indexer_role_ != MtpIndexerRole::NORMAL
        || hidden_state_capture_publisher_ != nullptr || synchronize_moe_forward_ || custom_output_enabled_) {
        return false;
    }
    const auto* runner = dynamic_cast<const CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/false, true, tokens_per_bs));
    return runner != nullptr
           && runner->hasDraftPrefillGraphCaptured(static_cast<int>(batch_size), static_cast<int>(tokens_per_bs));
#endif
}

bool PyWrappedModel::prepareDirectDecodeInputsForRunner(const GptModelInputs&                               inputs,
                                                          int                                                 pos_factor,
                                                          int&                                                out_batch_size,
                                                          bool&                                               out_has_hiddens,
                                                          torch::Tensor&                                      out_token_ids,
                                                          torch::Tensor&                                      out_seq_lens,
                                                          torch::Tensor&                                      out_input_hiddens,
                                                          torch::Tensor&                                      out_combo_pos_ids,
                                                          std::vector<std::pair<std::string, torch::Tensor>>& out_block_tables) const {
    auto tensor_has_elems = [](const torch::Tensor& tensor) {
        return tensor.defined() && tensor.numel() > 0;
    };
    if (!inputs.sequence_lengths.defined() || !inputs.sequence_lengths.is_cuda()
        || inputs.sequence_lengths.scalar_type() != torch::kInt32 || inputs.sequence_lengths.dim() != 1
        || inputs.sequence_lengths.numel() <= 0
        || inputs.sequence_lengths.numel() > std::numeric_limits<int>::max()) {
        return false;
    }
    const int batch_size = static_cast<int>(inputs.sequence_lengths.size(0));
    if (!inputs.input_lengths.defined() || inputs.input_lengths.dim() != 1
        || inputs.input_lengths.size(0) != batch_size
        || (inputs.prefix_lengths.defined()
            && (inputs.prefix_lengths.dim() != 1 || inputs.prefix_lengths.size(0) != 0))) {
        return false;
    }
    if (!inputs.input_lengths.is_cuda()) {
        auto host_len = inputs.input_lengths.contiguous();
        if (host_len.scalar_type() == torch::kInt32) {
            const int32_t* ptr = host_len.data_ptr<int32_t>();
            for (int i = 0; i < batch_size; ++i) {
                if (ptr[i] != 1) {
                    return false;
                }
            }
        } else if (host_len.scalar_type() == torch::kInt64) {
            const int64_t* ptr = host_len.data_ptr<int64_t>();
            for (int i = 0; i < batch_size; ++i) {
                if (ptr[i] != 1) {
                    return false;
                }
            }
        } else {
            return false;
        }
    }
    if (!inputs.combo_tokens.defined() || !inputs.combo_tokens.is_cuda()
        || inputs.combo_tokens.scalar_type() != torch::kInt32 || inputs.combo_tokens.dim() != 1
        || inputs.combo_tokens.numel() != batch_size) {
        return false;
    }

    const bool has_input_hiddens = tensor_has_elems(inputs.last_hidden_states);
    if (has_input_hiddens
        && (!inputs.last_hidden_states.is_cuda() || inputs.last_hidden_states.dim() != 2
            || inputs.last_hidden_states.size(0) != batch_size)) {
        return false;
    }

    if (pos_factor > 0) {
        if (!inputs.combo_position_ids.defined() || !inputs.combo_position_ids.is_cuda()
            || inputs.combo_position_ids.scalar_type() != torch::kInt32
            || inputs.combo_position_ids.numel() != static_cast<int64_t>(batch_size) * pos_factor) {
            return false;
        }
    } else if (inputs.combo_position_ids.defined() && !inputs.combo_position_ids.is_cuda()) {
        return false;
    }

    out_block_tables.clear();
    if (!buildDirectBlockTablesByTag(inputs, batch_size, out_block_tables)) {
        return false;
    }

    out_batch_size    = batch_size;
    out_has_hiddens   = has_input_hiddens;
    out_token_ids     = inputs.combo_tokens.is_contiguous() ? inputs.combo_tokens : inputs.combo_tokens.contiguous();
    out_seq_lens      = inputs.sequence_lengths.is_contiguous() ? inputs.sequence_lengths : inputs.sequence_lengths.contiguous();
    out_input_hiddens = has_input_hiddens ?
                            (inputs.last_hidden_states.is_contiguous() ? inputs.last_hidden_states :
                                                                         inputs.last_hidden_states.contiguous()) :
                            torch::empty({0});
    out_combo_pos_ids = (pos_factor > 0) ?
                            (inputs.combo_position_ids.is_contiguous() ? inputs.combo_position_ids :
                                                                         inputs.combo_position_ids.contiguous()) :
                            torch::empty({0});
    return true;
}

#if USING_CUDA || USING_ROCM
void PyWrappedModel::initMultiStepDraftDecodeGraphs(
    const std::function<std::vector<int>(int /*prev_graph_bs*/, int /*real_graph_bs*/)>& select_k_steps_fn,
    const torch::Tensor&                                                               d2t_map,
    CudaGraphRunner::MultiStepSampleFn                                                 sample_fn) {
    if (!enable_cuda_graph_ || is_prefill_cuda_graph_mode_ || !moe_forward_allows_graph_ || dynamic_decode_enabled_
        || device_props_.enable_prefill_cp || dspark_model_role_ != DSparkModelRole::NONE
        || mtp_indexer_role_ != MtpIndexerRole::NORMAL || hidden_state_capture_publisher_ != nullptr
        || synchronize_moe_forward_ || custom_output_enabled_) {
        return;
    }
    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(graph_runner_.get());
    if (cuda_graph_runner == nullptr) {
        return;
    }
    try {
        cuda_graph_runner->captureMultiStepDraftGraphs(select_k_steps_fn, d2t_map, std::move(sample_fn));
        syncCudaGraphCaptureRanks(world_size_, "multi_step_draft_graph_capture");
    } catch (...) {
        if (cuda_graph_runner->captureSessionMayBeDirty()) {
            (void)graph_runner_.release();
        }
        throw;
    }
}

void PyWrappedModel::initMultiStepDraftDecodeGraphs(const std::vector<int>&            k_steps_list,
                                                    const torch::Tensor&               d2t_map,
                                                    CudaGraphRunner::MultiStepSampleFn sample_fn) {
    initMultiStepDraftDecodeGraphs(
        [k_steps_list](int /*prev_graph_bs*/, int /*real_graph_bs*/) { return k_steps_list; },
        d2t_map,
        std::move(sample_fn));
}
#endif

bool PyWrappedModel::supportsDirectMultiStepDraftDecode(int batch_size, int k_steps) const {
#if !USING_CUDA
    (void)batch_size;
    (void)k_steps;
    return false;
#else
    if (batch_size <= 0 || k_steps < 1 || !enable_cuda_graph_ || !moe_forward_allows_graph_ || dynamic_decode_enabled_
        || is_prefill_cuda_graph_mode_ || device_props_.enable_prefill_cp || dspark_model_role_ != DSparkModelRole::NONE
        || mtp_indexer_role_ != MtpIndexerRole::NORMAL || hidden_state_capture_publisher_ != nullptr
        || synchronize_moe_forward_ || custom_output_enabled_) {
        return false;
    }
    const auto* cuda_graph_runner = dynamic_cast<const CudaGraphRunner*>(graph_runner_.get());
    return cuda_graph_runner != nullptr && cuda_graph_runner->hasDirectMultiStepDraftReady(batch_size, k_steps);
#endif
}

bool PyWrappedModel::tryForwardMultiStepDraftDecode(const GptModelInputs& inputs,
                                                    int                   k_steps,
                                                    torch::Tensor&        out_tokens) {
#if !USING_CUDA
    (void)inputs;
    (void)k_steps;
    (void)out_tokens;
    return false;
#else
    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(graph_runner_.get());
    if (cuda_graph_runner == nullptr || is_prefill_cuda_graph_mode_ || inputs.is_target_verify
        || inputs.is_draft_extend || k_steps < 1 || !checkCommonDirectGraphReplay(inputs)) {
        return false;
    }
    if (!cuda_graph_runner->hasDirectMultiStepDraftReady(static_cast<int>(inputs.sequence_lengths.defined() ?
                                                                              inputs.sequence_lengths.numel() :
                                                                              0),
                                                         k_steps)) {
        return false;
    }

    int                                                batch_size        = 0;
    bool                                               has_input_hiddens = false;
    torch::Tensor                                      token_ids;
    torch::Tensor                                      seq_lens;
    torch::Tensor                                      input_hiddens;
    torch::Tensor                                      combo_position_ids;
    std::vector<std::pair<std::string, torch::Tensor>> block_tables_by_tag;
    if (!prepareDirectDecodeInputsForRunner(inputs,
                                            cuda_graph_runner->positionIdLenFactor(),
                                            batch_size,
                                            has_input_hiddens,
                                            token_ids,
                                            seq_lens,
                                            input_hiddens,
                                            combo_position_ids,
                                            block_tables_by_tag)
        || !has_input_hiddens) {
        return false;
    }

    if (!cuda_graph_runner->tryRunDirectMultiStepDraftDecode(batch_size,
                                                             k_steps,
                                                             token_ids,
                                                             input_hiddens,
                                                             combo_position_ids,
                                                             seq_lens,
                                                             block_tables_by_tag,
                                                             out_tokens)) {
        return false;
    }
    decode_continuation_ = {};
    return true;
#endif
}

bool PyWrappedModel::tryForwardDirectDecodeStep0(const GptModelInputs& inputs, GptModelOutputs& out_outputs) {
#if !USING_CUDA
    (void)inputs;
    (void)out_outputs;
    return false;
#else
    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(graph_runner_.get());
    if (cuda_graph_runner == nullptr || is_prefill_cuda_graph_mode_ || inputs.is_target_verify || inputs.is_draft_extend
        || !checkCommonDirectGraphReplay(inputs)) {
        return false;
    }

    int                                                batch_size        = 0;
    bool                                               has_input_hiddens = false;
    torch::Tensor                                      token_ids;
    torch::Tensor                                      seq_lens;
    torch::Tensor                                      input_hiddens;
    torch::Tensor                                      combo_position_ids;
    std::vector<std::pair<std::string, torch::Tensor>> block_tables_by_tag;
    if (!prepareDirectDecodeInputsForRunner(inputs,
                                            cuda_graph_runner->positionIdLenFactor(),
                                            batch_size,
                                            has_input_hiddens,
                                            token_ids,
                                            seq_lens,
                                            input_hiddens,
                                            combo_position_ids,
                                            block_tables_by_tag)) {
        return false;
    }

    int64_t        graph_key        = -1;
    int            seq_len_headroom = 0;
    PyModelOutputs py_model_outputs;
    torch::Tensor  out_logits;
    if (!cuda_graph_runner->tryRunDirectDecodeStep0(batch_size,
                                                    token_ids,
                                                    input_hiddens,
                                                    combo_position_ids,
                                                    seq_lens,
                                                    block_tables_by_tag,
                                                    graph_key,
                                                    seq_len_headroom,
                                                    py_model_outputs,
                                                    out_logits)) {
        return false;
    }

    out_outputs = finalizeDirectDecodeOutputs(inputs,
                                              py_model_outputs,
                                              out_logits,
                                              "tryRunDirectDecodeStep0",
                                              torch::Tensor(),
                                              /*is_draft_prefill=*/false,
                                              cuda_graph_runner->lastReplayedTokenIds());
    out_outputs.generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
    decode_continuation_.valid                       = true;
    decode_continuation_.graph_key                   = graph_key;
    decode_continuation_.batch_size                  = batch_size;
    decode_continuation_.seq_len_headroom            = seq_len_headroom;
    decode_continuation_.has_input_hiddens           = has_input_hiddens;
    decode_continuation_.kv_cache_kernel_block_id    = inputs.kv_cache_kernel_block_id;
    return true;
#endif
}

#if USING_CUDA
bool PyWrappedModel::tryPrepareDirectTargetVerifyMerged(
    const GptModelInputs&                                  inputs,
    mtp_device_kernels::DirectMultiTokenGraphInputsParams& out_kernel_params,
    CudaGraphRunner::DirectMultiTokenGraphDescriptor&      out_desc,
    at::Device&                                            out_device) {
    if (!inputs.is_target_verify || inputs.is_draft_extend || is_prefill_cuda_graph_mode_
        || !checkCommonDirectGraphReplay(inputs)) {
        return false;
    }
    if (inputs.last_hidden_states.defined() && inputs.last_hidden_states.numel() > 0) {
        return false;
    }
    if (inputs.sequence_lengths.defined() && inputs.sequence_lengths.numel() != 0) {
        return false;
    }
    if (!inputs.input_lengths.defined() || inputs.input_lengths.dim() != 1 || inputs.input_lengths.numel() <= 0
        || inputs.input_lengths.numel() > std::numeric_limits<int>::max()) {
        return false;
    }
    const int batch_size = static_cast<int>(inputs.input_lengths.size(0));
    if (!inputs.prefix_lengths.defined() || !inputs.prefix_lengths.is_cuda()
        || inputs.prefix_lengths.scalar_type() != torch::kInt32 || inputs.prefix_lengths.dim() != 1
        || inputs.prefix_lengths.numel() != batch_size) {
        return false;
    }
    if (!inputs.combo_tokens.defined() || !inputs.combo_tokens.is_cuda()
        || inputs.combo_tokens.scalar_type() != torch::kInt32 || inputs.combo_tokens.dim() != 1
        || inputs.combo_tokens.numel() <= 0 || inputs.combo_tokens.numel() % batch_size != 0) {
        return false;
    }
    const int64_t live_tokens   = inputs.combo_tokens.numel();
    const int     tokens_per_bs = static_cast<int>(live_tokens / batch_size);
    if (!inputs.lm_output_indexes.defined() || inputs.lm_output_indexes.numel() != live_tokens) {
        return false;
    }
    if (!inputs.input_lengths.is_cuda()) {
        auto host_len = inputs.input_lengths.contiguous();
        if (host_len.scalar_type() == torch::kInt32) {
            const int32_t* ptr = host_len.data_ptr<int32_t>();
            for (int i = 0; i < batch_size; ++i) {
                if (ptr[i] != tokens_per_bs) {
                    return false;
                }
            }
        } else if (host_len.scalar_type() == torch::kInt64) {
            const int64_t* ptr = host_len.data_ptr<int64_t>();
            for (int i = 0; i < batch_size; ++i) {
                if (ptr[i] != tokens_per_bs) {
                    return false;
                }
            }
        } else {
            return false;
        }
    }
    if (inputs.sequence_lengths_plus_1.defined() && inputs.sequence_lengths_plus_1.numel() > 0
        && (!inputs.sequence_lengths_plus_1.is_cuda() || inputs.sequence_lengths_plus_1.scalar_type() != torch::kInt32
            || inputs.sequence_lengths_plus_1.dim() != 1 || inputs.sequence_lengths_plus_1.numel() != batch_size)) {
        return false;
    }

    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/true, false, tokens_per_bs));
    if (cuda_graph_runner == nullptr) {
        return false;
    }

    const int pos_factor = cuda_graph_runner->positionIdLenFactor();
    if (pos_factor > 0) {
        if (!inputs.combo_position_ids.defined() || !inputs.combo_position_ids.is_cuda()
            || inputs.combo_position_ids.scalar_type() != torch::kInt32
            || inputs.combo_position_ids.numel() != live_tokens * pos_factor) {
            return false;
        }
    } else if (inputs.combo_position_ids.defined() && !inputs.combo_position_ids.is_cuda()) {
        return false;
    }

    std::vector<std::pair<std::string, torch::Tensor>> block_tables_by_tag;
    if (!buildDirectBlockTablesByTag(inputs, batch_size, block_tables_by_tag)) {
        return false;
    }

    const torch::Tensor token_ids =
        inputs.combo_tokens.is_contiguous() ? inputs.combo_tokens : inputs.combo_tokens.contiguous();
    const torch::Tensor pfx_cuda =
        inputs.prefix_lengths.is_contiguous() ? inputs.prefix_lengths : inputs.prefix_lengths.contiguous();
    const torch::Tensor seq_plus_1_cuda =
        (inputs.sequence_lengths_plus_1.defined() && inputs.sequence_lengths_plus_1.numel() > 0) ?
            (inputs.sequence_lengths_plus_1.is_contiguous() ? inputs.sequence_lengths_plus_1 :
                                                              inputs.sequence_lengths_plus_1.contiguous()) :
            torch::Tensor();
    const torch::Tensor combo_position_ids = (pos_factor > 0) ?
                                                 (inputs.combo_position_ids.is_contiguous() ?
                                                      inputs.combo_position_ids :
                                                      inputs.combo_position_ids.contiguous()) :
                                                 torch::empty({0});

    if (!cuda_graph_runner->tryPrepareDirectTargetVerifyMerged(batch_size,
                                                               tokens_per_bs,
                                                               token_ids,
                                                               combo_position_ids,
                                                               pfx_cuda,
                                                               seq_plus_1_cuda,
                                                               block_tables_by_tag,
                                                               out_kernel_params,
                                                               out_desc)
        || out_desc.raw_graph == nullptr) {
        return false;
    }
    out_device = inputs.combo_tokens.device();
    return true;
}

bool PyWrappedModel::tryPrepareDirectDraftPrefillMerged(
    const GptModelInputs&                                  inputs,
    int                                                    tokens_per_bs,
    mtp_device_kernels::DirectMultiTokenGraphInputsParams& out_kernel_params,
    CudaGraphRunner::DirectMultiTokenGraphDescriptor&      out_desc,
    at::Device&                                            out_device) {
    if (inputs.is_target_verify || !inputs.is_draft_extend || !is_prefill_cuda_graph_mode_
        || !has_in_graph_draft_prefill_lm_head_ || !checkCommonDirectGraphReplay(inputs)) {
        return false;
    }
    if (inputs.sequence_lengths.defined() && inputs.sequence_lengths.numel() != 0) {
        return false;
    }
    if (!inputs.input_lengths.defined() || !inputs.input_lengths.is_cuda()
        || inputs.input_lengths.scalar_type() != torch::kInt32 || inputs.input_lengths.dim() != 1
        || inputs.input_lengths.numel() <= 0 || inputs.input_lengths.numel() > std::numeric_limits<int>::max()) {
        return false;
    }
    const int batch_size = static_cast<int>(inputs.input_lengths.size(0));
    if (tokens_per_bs <= 0 || !inputs.prefix_lengths.defined() || !inputs.prefix_lengths.is_cuda()
        || inputs.prefix_lengths.scalar_type() != torch::kInt32 || inputs.prefix_lengths.dim() != 1
        || inputs.prefix_lengths.numel() != batch_size) {
        return false;
    }

    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/false, true, tokens_per_bs));
    if (cuda_graph_runner == nullptr) {
        return false;
    }

    const int64_t live_tokens = static_cast<int64_t>(batch_size) * tokens_per_bs;
    const int     pos_factor  = cuda_graph_runner->positionIdLenFactor();
    if (pos_factor > 0) {
        if (!inputs.combo_position_ids.defined() || !inputs.combo_position_ids.is_cuda()
            || inputs.combo_position_ids.scalar_type() != torch::kInt32
            || inputs.combo_position_ids.numel() != live_tokens * pos_factor) {
            return false;
        }
    } else if (inputs.combo_position_ids.defined() && !inputs.combo_position_ids.is_cuda()) {
        return false;
    }

    std::vector<std::pair<std::string, torch::Tensor>> block_tables_by_tag;
    if (!buildDirectBlockTablesByTag(inputs, batch_size, block_tables_by_tag)) {
        return false;
    }

    const torch::Tensor pfx_cuda =
        inputs.prefix_lengths.is_contiguous() ? inputs.prefix_lengths : inputs.prefix_lengths.contiguous();
    const torch::Tensor combo_position_ids = (pos_factor > 0) ?
                                                 (inputs.combo_position_ids.is_contiguous() ?
                                                      inputs.combo_position_ids :
                                                      inputs.combo_position_ids.contiguous()) :
                                                 torch::empty({0});

    if (!cuda_graph_runner->tryPrepareDirectDraftPrefillMerged(batch_size,
                                                               tokens_per_bs,
                                                               combo_position_ids,
                                                               pfx_cuda,
                                                               block_tables_by_tag,
                                                               out_kernel_params,
                                                               out_desc)
        || out_desc.raw_graph == nullptr) {
        return false;
    }
    out_device = inputs.prefix_lengths.device();
    return true;
}
#endif

bool PyWrappedModel::tryForwardDirectTargetVerify(const GptModelInputs& inputs, GptModelOutputs& out_outputs) {
#if !USING_CUDA
    (void)inputs;
    (void)out_outputs;
    return false;
#else
    if (!inputs.is_target_verify || inputs.is_draft_extend || is_prefill_cuda_graph_mode_
        || !checkCommonDirectGraphReplay(inputs)) {
        return false;
    }
    if (inputs.last_hidden_states.defined() && inputs.last_hidden_states.numel() > 0) {
        return false;
    }
    if (inputs.sequence_lengths.defined() && inputs.sequence_lengths.numel() != 0) {
        return false;
    }
    if (!inputs.input_lengths.defined() || inputs.input_lengths.dim() != 1 || inputs.input_lengths.numel() <= 0
        || inputs.input_lengths.numel() > std::numeric_limits<int>::max()) {
        return false;
    }
    const int batch_size = static_cast<int>(inputs.input_lengths.size(0));
    if (!inputs.prefix_lengths.defined() || !inputs.prefix_lengths.is_cuda()
        || inputs.prefix_lengths.scalar_type() != torch::kInt32 || inputs.prefix_lengths.dim() != 1
        || inputs.prefix_lengths.numel() != batch_size) {
        return false;
    }
    if (!inputs.combo_tokens.defined() || !inputs.combo_tokens.is_cuda()
        || inputs.combo_tokens.scalar_type() != torch::kInt32 || inputs.combo_tokens.dim() != 1
        || inputs.combo_tokens.numel() <= 0 || inputs.combo_tokens.numel() % batch_size != 0) {
        return false;
    }
    const int64_t live_tokens   = inputs.combo_tokens.numel();
    const int     tokens_per_bs = static_cast<int>(live_tokens / batch_size);
    if (!inputs.lm_output_indexes.defined() || inputs.lm_output_indexes.numel() != live_tokens) {
        return false;
    }
    if (!inputs.input_lengths.is_cuda()) {
        auto host_len = inputs.input_lengths.contiguous();
        if (host_len.scalar_type() == torch::kInt32) {
            const int32_t* ptr = host_len.data_ptr<int32_t>();
            for (int i = 0; i < batch_size; ++i) {
                if (ptr[i] != tokens_per_bs) {
                    return false;
                }
            }
        } else if (host_len.scalar_type() == torch::kInt64) {
            const int64_t* ptr = host_len.data_ptr<int64_t>();
            for (int i = 0; i < batch_size; ++i) {
                if (ptr[i] != tokens_per_bs) {
                    return false;
                }
            }
        } else {
            return false;
        }
    }
    if (inputs.sequence_lengths_plus_1.defined() && inputs.sequence_lengths_plus_1.numel() > 0
        && (!inputs.sequence_lengths_plus_1.is_cuda() || inputs.sequence_lengths_plus_1.scalar_type() != torch::kInt32
            || inputs.sequence_lengths_plus_1.dim() != 1 || inputs.sequence_lengths_plus_1.numel() != batch_size)) {
        return false;
    }

    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/true, false, tokens_per_bs));
    if (cuda_graph_runner == nullptr) {
        return false;
    }

    const int pos_factor = cuda_graph_runner->positionIdLenFactor();
    if (pos_factor > 0) {
        if (!inputs.combo_position_ids.defined() || !inputs.combo_position_ids.is_cuda()
            || inputs.combo_position_ids.scalar_type() != torch::kInt32
            || inputs.combo_position_ids.numel() != live_tokens * pos_factor) {
            return false;
        }
    } else if (inputs.combo_position_ids.defined() && !inputs.combo_position_ids.is_cuda()) {
        return false;
    }

    std::vector<std::pair<std::string, torch::Tensor>> block_tables_by_tag;
    if (!buildDirectBlockTablesByTag(inputs, batch_size, block_tables_by_tag)) {
        return false;
    }

    const torch::Tensor token_ids =
        inputs.combo_tokens.is_contiguous() ? inputs.combo_tokens : inputs.combo_tokens.contiguous();
    const torch::Tensor pfx_cuda =
        inputs.prefix_lengths.is_contiguous() ? inputs.prefix_lengths : inputs.prefix_lengths.contiguous();
    const torch::Tensor seq_plus_1_cuda =
        (inputs.sequence_lengths_plus_1.defined() && inputs.sequence_lengths_plus_1.numel() > 0) ?
            (inputs.sequence_lengths_plus_1.is_contiguous() ? inputs.sequence_lengths_plus_1 :
                                                              inputs.sequence_lengths_plus_1.contiguous()) :
            torch::Tensor();
    const torch::Tensor combo_position_ids = (pos_factor > 0) ?
                                                 (inputs.combo_position_ids.is_contiguous() ?
                                                      inputs.combo_position_ids :
                                                      inputs.combo_position_ids.contiguous()) :
                                                 torch::empty({0});

    PyModelOutputs py_model_outputs;
    torch::Tensor  out_logits;
    if (!cuda_graph_runner->tryRunDirectTargetVerify(batch_size,
                                                     tokens_per_bs,
                                                     token_ids,
                                                     combo_position_ids,
                                                     pfx_cuda,
                                                     seq_plus_1_cuda,
                                                     block_tables_by_tag,
                                                     py_model_outputs,
                                                     out_logits)) {
        return false;
    }

    out_outputs = finalizeDirectDecodeOutputs(inputs,
                                              py_model_outputs,
                                              out_logits,
                                              "tryRunDirectTargetVerify",
                                              torch::Tensor(),
                                              /*is_draft_prefill=*/false,
                                              cuda_graph_runner->lastReplayedTokenIds());
    out_outputs.generation_prefill_cuda_graph_status =
        owns_generation_prefill_cuda_graph_ && !is_prefill_cuda_graph_mode_ ?
            generation_prefill_cuda_graph_init_status_ :
            GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
    return true;
#endif
}

bool PyWrappedModel::tryForwardDirectDraftPrefill(const GptModelInputs& inputs, GptModelOutputs& out_outputs) {
#if !USING_CUDA
    (void)inputs;
    (void)out_outputs;
    return false;
#else
    if (inputs.is_target_verify || !inputs.is_draft_extend || !is_prefill_cuda_graph_mode_
        || !has_in_graph_draft_prefill_lm_head_ || !checkCommonDirectGraphReplay(inputs)) {
        return false;
    }
    if (inputs.sequence_lengths.defined() && inputs.sequence_lengths.numel() != 0) {
        return false;
    }
    // COMPACT builds input_lengths on CPU; requiring CUDA input_lengths ensures only FIXED_WIDTH enters direct replay.
    if (!inputs.input_lengths.defined() || !inputs.input_lengths.is_cuda()
        || inputs.input_lengths.scalar_type() != torch::kInt32 || inputs.input_lengths.dim() != 1
        || inputs.input_lengths.numel() <= 0 || inputs.input_lengths.numel() > std::numeric_limits<int>::max()) {
        return false;
    }
    const int batch_size = static_cast<int>(inputs.input_lengths.size(0));
    if (!inputs.prefix_lengths.defined() || !inputs.prefix_lengths.is_cuda()
        || inputs.prefix_lengths.scalar_type() != torch::kInt32 || inputs.prefix_lengths.dim() != 1
        || inputs.prefix_lengths.numel() != batch_size) {
        return false;
    }
    if (!inputs.combo_tokens.defined() || !inputs.combo_tokens.is_cuda()
        || inputs.combo_tokens.scalar_type() != torch::kInt32 || inputs.combo_tokens.dim() != 1
        || inputs.combo_tokens.numel() <= 0 || inputs.combo_tokens.numel() % batch_size != 0) {
        return false;
    }
    const int64_t live_tokens   = inputs.combo_tokens.numel();
    const int     tokens_per_bs = static_cast<int>(live_tokens / batch_size);
    if (!inputs.lm_output_indexes.defined() || !inputs.lm_output_indexes.is_cuda()
        || inputs.lm_output_indexes.scalar_type() != torch::kInt32 || inputs.lm_output_indexes.dim() != 1
        || inputs.lm_output_indexes.numel() != batch_size) {
        return false;
    }
    const bool has_input_hiddens = inputs.last_hidden_states.defined() && inputs.last_hidden_states.numel() > 0;
    if (has_input_hiddens
        && (!inputs.last_hidden_states.is_cuda() || inputs.last_hidden_states.dim() != 2
            || inputs.last_hidden_states.size(0) != live_tokens)) {
        return false;
    }

    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(
        selectDirectGraphRunner(batch_size, /*is_prefill=*/false, /*is_target_verify=*/false, true, tokens_per_bs));
    if (cuda_graph_runner == nullptr) {
        return false;
    }

    const int pos_factor = cuda_graph_runner->positionIdLenFactor();
    if (pos_factor > 0) {
        if (!inputs.combo_position_ids.defined() || !inputs.combo_position_ids.is_cuda()
            || inputs.combo_position_ids.scalar_type() != torch::kInt32
            || inputs.combo_position_ids.numel() != live_tokens * pos_factor) {
            return false;
        }
    } else if (inputs.combo_position_ids.defined() && !inputs.combo_position_ids.is_cuda()) {
        return false;
    }

    std::vector<std::pair<std::string, torch::Tensor>> block_tables_by_tag;
    if (!buildDirectBlockTablesByTag(inputs, batch_size, block_tables_by_tag)) {
        return false;
    }

    const torch::Tensor token_ids =
        inputs.combo_tokens.is_contiguous() ? inputs.combo_tokens : inputs.combo_tokens.contiguous();
    const torch::Tensor pfx_cuda =
        inputs.prefix_lengths.is_contiguous() ? inputs.prefix_lengths : inputs.prefix_lengths.contiguous();
    const torch::Tensor lm_indexes_cuda =
        inputs.lm_output_indexes.is_contiguous() ? inputs.lm_output_indexes : inputs.lm_output_indexes.contiguous();
    const torch::Tensor input_hiddens = has_input_hiddens ?
                                            (inputs.last_hidden_states.is_contiguous() ?
                                                 inputs.last_hidden_states :
                                                 inputs.last_hidden_states.contiguous()) :
                                            torch::empty({0});
    const torch::Tensor combo_position_ids = (pos_factor > 0) ?
                                                 (inputs.combo_position_ids.is_contiguous() ?
                                                      inputs.combo_position_ids :
                                                      inputs.combo_position_ids.contiguous()) :
                                                 torch::empty({0});

    PyModelOutputs py_model_outputs;
    torch::Tensor  out_logits;
    torch::Tensor  out_selected_hidden;
    if (!cuda_graph_runner->tryRunDirectDraftPrefill(batch_size,
                                                     tokens_per_bs,
                                                     token_ids,
                                                     input_hiddens,
                                                     combo_position_ids,
                                                     pfx_cuda,
                                                     lm_indexes_cuda,
                                                     block_tables_by_tag,
                                                     py_model_outputs,
                                                     out_logits,
                                                     out_selected_hidden)) {
        return false;
    }

    out_outputs = finalizeDirectDecodeOutputs(inputs,
                                              py_model_outputs,
                                              out_logits,
                                              "tryRunDirectDraftPrefill",
                                              out_selected_hidden,
                                              /*is_draft_prefill=*/true,
                                              cuda_graph_runner->lastReplayedTokenIds());
    out_outputs.generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
    return true;
#endif
}

GptModelOutputs PyWrappedModel::forwardDecodeContinuation(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("py_model.forwardDecodeContinuation");
    auto fallback_to_forward = [this, &inputs]() {
        decode_continuation_ = {};
        return forward(inputs);
    };

#if !USING_CUDA && !USING_ROCM
    return fallback_to_forward();
#else
    auto tensor_has_elems = [](const torch::Tensor& tensor) {
        return tensor.defined() && tensor.numel() > 0;
    };
    auto* cuda_graph_runner = dynamic_cast<CudaGraphRunner*>(graph_runner_.get());
    if (!decode_continuation_.valid || decode_continuation_.seq_len_headroom <= 0
        || decode_continuation_.batch_size <= 0 || prepared_attention_inputs_.load(std::memory_order_acquire)
        || !enable_cuda_graph_ || !moe_forward_allows_graph_ || is_prefill_cuda_graph_mode_
        || mtp_indexer_role_ != MtpIndexerRole::NORMAL || hidden_state_capture_publisher_ != nullptr
        || synchronize_moe_forward_ || dspark_model_role_ != DSparkModelRole::NONE
        || cuda_graph_runner == nullptr || cuda_graph_runner->needsHostMirrorsForKey(decode_continuation_.graph_key)) {
        return fallback_to_forward();
    }
    if (inputs.warmup || inputs.is_fake_stream || inputs.is_target_verify || inputs.is_draft_extend
        || inputs.skip_lm_head || inputs.need_all_logits || inputs.need_all_hidden_states
        || inputs.capture_hidden_states || inputs.need_moe_gating || inputs.skip_run || inputs.shutdown
        || inputs.pd_separation || !inputs.pp_intermediates.empty() || inputs.multimodal_features.has_value()
        || inputs.mm_extra_input.has_value() || tensor_has_elems(inputs.mm_features_locs)
        || tensor_has_elems(inputs.mm_features_spans) || tensor_has_elems(inputs.engram_token_windows)
        || inputs.input_embeddings.has_value() || tensor_has_elems(inputs.input_embeddings_locs)
        || tensor_has_elems(inputs.combo_tokens_type_ids) || tensor_has_elems(inputs.text_tokens_mask)
        || tensor_has_elems(inputs.custom_output_indexes)) {
        return fallback_to_forward();
    }

    const int batch_size = decode_continuation_.batch_size;
    if (!inputs.input_lengths.defined() || inputs.input_lengths.dim() != 1
        || inputs.input_lengths.size(0) != batch_size
        || (inputs.prefix_lengths.defined()
            && (inputs.prefix_lengths.dim() != 1 || inputs.prefix_lengths.size(0) != 0))) {
        return fallback_to_forward();
    }
    if (!inputs.combo_tokens.defined() || !inputs.combo_tokens.is_cuda()
        || inputs.combo_tokens.scalar_type() != torch::kInt32 || inputs.combo_tokens.dim() != 1
        || inputs.combo_tokens.numel() != batch_size) {
        return fallback_to_forward();
    }
    if (!inputs.sequence_lengths.defined() || !inputs.sequence_lengths.is_cuda()
        || inputs.sequence_lengths.scalar_type() != torch::kInt32 || inputs.sequence_lengths.dim() != 1
        || inputs.sequence_lengths.numel() != batch_size) {
        return fallback_to_forward();
    }
    const bool has_block_table      = inputs.kv_cache_kernel_block_id.defined();
    const bool expected_block_table = decode_continuation_.kv_cache_kernel_block_id.defined();
    if (has_block_table != expected_block_table
        || (has_block_table
            && (inputs.kv_cache_kernel_block_id.unsafeGetTensorImpl()
                    != decode_continuation_.kv_cache_kernel_block_id.unsafeGetTensorImpl()
                || inputs.kv_cache_kernel_block_id.data_ptr()
                       != decode_continuation_.kv_cache_kernel_block_id.data_ptr()))) {
        return fallback_to_forward();
    }

    const bool has_input_hiddens = tensor_has_elems(inputs.last_hidden_states);
    if (has_input_hiddens != decode_continuation_.has_input_hiddens
        || (has_input_hiddens
            && (!inputs.last_hidden_states.is_cuda() || inputs.last_hidden_states.dim() != 2
                || inputs.last_hidden_states.size(0) != batch_size))) {
        return fallback_to_forward();
    }

    const int pos_factor = cuda_graph_runner->positionIdLenFactor();
    if (pos_factor > 0) {
        if (!inputs.combo_position_ids.defined() || !inputs.combo_position_ids.is_cuda()
            || inputs.combo_position_ids.scalar_type() != torch::kInt32
            || inputs.combo_position_ids.numel() != static_cast<int64_t>(batch_size) * pos_factor) {
            return fallback_to_forward();
        }
    } else if (inputs.combo_position_ids.defined() && !inputs.combo_position_ids.is_cuda()) {
        return fallback_to_forward();
    }

    const torch::Tensor token_ids =
        inputs.combo_tokens.is_contiguous() ? inputs.combo_tokens : inputs.combo_tokens.contiguous();
    const torch::Tensor seq_lens =
        inputs.sequence_lengths.is_contiguous() ? inputs.sequence_lengths : inputs.sequence_lengths.contiguous();
    const torch::Tensor input_hiddens = has_input_hiddens ?
                                            (inputs.last_hidden_states.is_contiguous() ?
                                                 inputs.last_hidden_states :
                                                 inputs.last_hidden_states.contiguous()) :
                                            torch::empty({0});
    const torch::Tensor combo_position_ids = (pos_factor > 0) ?
                                                 (inputs.combo_position_ids.is_contiguous() ?
                                                      inputs.combo_position_ids :
                                                      inputs.combo_position_ids.contiguous()) :
                                                 torch::empty({0});

    try {
        cp_mtp_last_hidden_states_ = torch::Tensor();
        torch::Tensor out_logits;
        auto          py_model_outputs = cuda_graph_runner->continueDecodeStep(decode_continuation_.graph_key,
                                                                      batch_size,
                                                                      token_ids,
                                                                      input_hiddens,
                                                                      combo_position_ids,
                                                                      seq_lens,
                                                                      out_logits);
        GptModelOutputs outputs = finalizeDirectDecodeOutputs(inputs,
                                                              py_model_outputs,
                                                              out_logits,
                                                              "continueDecodeStep",
                                                              torch::Tensor(),
                                                              /*is_draft_prefill=*/false,
                                                              cuda_graph_runner->lastReplayedTokenIds());
        if (decode_continuation_.seq_len_headroom < std::numeric_limits<int>::max()) {
            --decode_continuation_.seq_len_headroom;
        }
        return outputs;
    } catch (const py::error_already_set& e) {
        decode_continuation_ = {};
        RTP_LLM_LOG_ERROR("Python error during forwardDecodeContinuation: %s", e.what());
        throw std::runtime_error(std::string("pybind11 error during forwardDecodeContinuation: ") + e.what());
    } catch (const std::exception& e) {
        decode_continuation_ = {};
        RTP_LLM_LOG_ERROR("C++ error during forwardDecodeContinuation: %s", e.what());
        throw std::runtime_error(std::string("C++ error during forwardDecodeContinuation: ") + e.what());
    } catch (...) {
        decode_continuation_ = {};
        RTP_LLM_LOG_ERROR("An unknown error occurred during forwardDecodeContinuation.");
        throw std::runtime_error("An unknown error occurred during forwardDecodeContinuation.");
    }
#endif
}

// --- Methods absorbed from GptModel ---

torch::Tensor PyWrappedModel::computeLogits(const torch::Tensor& hidden) {
    RTP_LLM_PROFILE_SCOPE("py_model.computeLogits");
    const auto&   head      = *weights_.lm_head;
    const auto&   kernel    = head.kernel;
    const auto    out_dtype = emit_bf16_logits_ ? torch::kBFloat16 : torch::kFloat32;
    torch::Tensor logits;
    {
        RTP_LLM_PROFILE_SCOPE("py_model.computeLogits(lm_head_mm)");
        if (kernel.scalar_type() == torch::kInt8) {
#if USING_CUDA
            TORCH_CHECK(draft_w4a8_forward_.ptr() != nullptr && !draft_w4a8_forward_.is_none(),
                        "W4A8_MXFP4 LM head requires initialized CudaW4A8Fp4DeepGEMMLinear");
            auto rows = hidden.to(torch::kBFloat16).contiguous();
            if (rows.size(0) == 0) {
                logits = torch::empty({0, kernel.size(0)}, rows.options().dtype(out_dtype));
            } else {
                py::gil_scoped_acquire gil;
                logits = draft_w4a8_forward_(rows).cast<torch::Tensor>();
                if (!emit_bf16_logits_) {
                    logits = logits.to(torch::kFloat32);
                }
            }
#else
            TORCH_CHECK(false, "W4A8_MXFP4 LM head requires a CUDA build");
#endif
        } else if (kernel.scalar_type() == torch::kFloat8_e4m3fn) {
#if USING_CUDA && defined(ENABLE_FP8)
            const bool is_block_ue8m0 = kernel.dim() == 2 && kernel.size(0) > 0 && kernel.size(1) > 0
                                        && head.scales.defined() && head.scales.dim() == 2
                                        && head.scales.scalar_type() == torch::kInt32
                                        && head.scales.size(0) == kernel.size(0)
                                        && head.scales.size(1) == (kernel.size(1) + 511) / 512;
            const bool is_block_fp32 = kernel.dim() == 2 && kernel.size(0) > 0 && kernel.size(1) > 0
                                       && kernel.size(0) % 128 == 0 && kernel.size(1) % 128 == 0
                                       && head.scales.defined() && head.scales.dim() == 2
                                       && head.scales.scalar_type() == torch::kFloat32
                                       && head.scales.size(0) == kernel.size(0) / 128
                                       && head.scales.size(1) == kernel.size(1) / 128;
            if (is_block_ue8m0 || is_block_fp32) {
                TORCH_CHECK(head.scales.device() == hidden.device() && kernel.device() == hidden.device(),
                            "128x128 blockwise FP8 LM head requires weight and scales on the hidden device");
                TORCH_CHECK(fp8_deepgemm_forward_.ptr() != nullptr && !fp8_deepgemm_forward_.is_none(),
                            "128x128 blockwise FP8 LM head requires initialized FP8 GEMM linear");
                auto rows = hidden.to(torch::kBFloat16).contiguous();
                if (rows.size(0) == 0) {
                    logits = torch::empty({0, kernel.size(0)}, rows.options().dtype(out_dtype));
                } else {
                    {
                        py::gil_scoped_acquire gil;
                        logits = fp8_deepgemm_forward_(rows).cast<torch::Tensor>();
                    }
                    if (!emit_bf16_logits_) {
                        logits = logits.to(torch::kFloat32);
                    }
                }
            } else {
                const bool is_per_tensor = head.scales.defined() && head.scales.numel() == 1;
                const bool is_rowwise    = head.scales.defined() && head.scales.dim() == 2 && head.scales.size(0) == 1
                                        && head.scales.size(1) == kernel.size(0);
                TORCH_CHECK(
                    (is_per_tensor || is_rowwise) && head.scales.scalar_type() == torch::kFloat32
                        && head.scales.device() == hidden.device() && kernel.device() == hidden.device(),
                    "FP8 LM head requires a scalar or [1, N] FP32 weight scale on the hidden device");
                auto rows = hidden.to(torch::kBFloat16).contiguous();
                if (rows.size(0) == 0) {
                    logits = torch::empty({0, kernel.size(0)}, rows.options().dtype(out_dtype));
                } else if (kernel.size(0) % 16 != 0 || kernel.size(1) % 16 != 0) {
                    auto scale_expand = is_rowwise ? head.scales.t() : head.scales;
                    auto weight       = (kernel.to(torch::kFloat32) * scale_expand).to(torch::kBFloat16);
                    logits            = torch::mm(rows, weight.t());
                    if (!emit_bf16_logits_) {
                        logits = logits.to(torch::kFloat32);
                    }
                } else {
                    // Quantize only live rows; zero padding must not change their amax domain.
                    const auto live_rows   = rows.size(0);
                    const auto padded_rows = ((live_rows + 15) / 16) * 16;
                    if (is_rowwise) {
                        if (!fp8_quant_scratch_.defined() || fp8_quant_scratch_.size(0) < padded_rows
                            || fp8_quant_scratch_.size(1) != rows.size(1)
                            || fp8_quant_scratch_.device() != kernel.device()) {
                            fp8_quant_scratch_ = torch::empty({padded_rows, rows.size(1)}, kernel.options());
                        }
                        if (!fp8_scale_scratch_.defined() || fp8_scale_scratch_.size(0) < padded_rows
                            || fp8_scale_scratch_.device() != kernel.device()) {
                            fp8_scale_scratch_ =
                                torch::empty({padded_rows, 1}, rows.options().dtype(torch::kFloat32));
                        }
                        auto quantized = fp8_quant_scratch_.narrow(0, 0, padded_rows);
                        auto scale     = fp8_scale_scratch_.narrow(0, 0, padded_rows);
                        per_token_quant_fp8(rows, quantized.narrow(0, 0, live_rows), scale.narrow(0, 0, live_rows));
                        if (padded_rows > live_rows) {
                            quantized.narrow(0, live_rows, padded_rows - live_rows).zero_();
                            scale.narrow(0, live_rows, padded_rows - live_rows).fill_(1.0f);
                        }
                        logits = at::_scaled_mm(quantized, kernel.t(), scale, head.scales, {}, {}, torch::kBFloat16)
                                     .narrow(0, 0, live_rows);
                        if (!emit_bf16_logits_) {
                            logits = logits.to(torch::kFloat32);
                        }
                    } else {
                        auto quantized = torch::empty({padded_rows, rows.size(1)}, kernel.options());
                        auto scale     = torch::zeros({1}, rows.options().dtype(torch::kFloat32));
                        per_tensor_quant_fp8(rows, quantized, scale, false);
                        logits = at::_scaled_mm(quantized, kernel.t(), scale, head.scales, {}, {}, torch::kBFloat16)
                                     .narrow(0, 0, live_rows);
                        if (!emit_bf16_logits_) {
                            logits = logits.to(torch::kFloat32);
                        }
                    }
                }
            }
#else
            TORCH_CHECK(false, "FP8 LM head requires a CUDA build with FP8 support");
#endif
        } else {
            TORCH_CHECK(kernel.scalar_type() == torch::kBFloat16 || kernel.scalar_type() == torch::kHalf
                            || kernel.scalar_type() == torch::kFloat32 || kernel.scalar_type() == torch::kFloat64,
                        "native LM head requires floating-point weights");
#if USING_CUDA
            if (kernel.scalar_type() == torch::kBFloat16) {
                auto rows = hidden.to(torch::kBFloat16);
                if (rows.size(0) == 0) {
                    logits = torch::empty({0, kernel.size(0)}, rows.options().dtype(out_dtype));
                } else if (emit_bf16_logits_) {
                    logits = torch::mm(rows, kernel.t());
                } else {
                    logits = torch_ext::cublas_gemm_bf16_bf16_fp32(rows, kernel);
                }
            } else
#endif
            {
                auto rows = hidden.to(kernel.dtype());
                if (rows.size(0) == 0) {
                    logits = torch::empty({0, kernel.size(0)}, rows.options().dtype(out_dtype));
                } else {
                    logits = torch::mm(rows, kernel.t()).to(out_dtype);
                }
            }
        }
    }
    return logits;
}

bool PyWrappedModel::supportsDistributedArgmax() const {
#if USING_CUDA
    if (!distributed_argmax_enabled_ || device_props_.tp_size <= 1 || description_.lm_head_replicated
        || dspark_model_role_ != DSparkModelRole::NONE || weights_.lm_head == nullptr
        || !weights_.lm_head->kernel.defined() || !weights_.lm_head->kernel.is_cuda()
        || weights_.lm_head->kernel.dim() != 2 || weights_.lm_head->kernel.size(0) <= 0) {
        return false;
    }
    const int64_t tp_size    = static_cast<int64_t>(device_props_.tp_size);
    const int64_t local_rows = weights_.lm_head->kernel.size(0);
    if (description_.output_vocab_size > 0) {
        if (description_.output_vocab_padded_size < description_.output_vocab_size
            || description_.output_vocab_padded_size % tp_size != 0
            || static_cast<int64_t>(description_.output_vocab_padded_size / tp_size) != local_rows) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

bool PyWrappedModel::shouldUseDistributedArgmax(const GptModelInputs& inputs) const {
    return inputs.prefer_distributed_argmax && !inputs.need_all_logits && !inputs.skip_lm_head
           && supportsDistributedArgmax();
}

torch::Tensor PyWrappedModel::computeDistributedArgmaxFromLogits(const torch::Tensor& local_logits) const {
#if !USING_CUDA
    (void)local_logits;
    TORCH_CHECK(false, "computeDistributedArgmaxFromLogits requires CUDA");
    return torch::Tensor();
#else
    RTP_LLM_PROFILE_SCOPE("py_model.computeDistributedArgmaxFromLogits");
    TORCH_CHECK(local_logits.defined() && local_logits.is_cuda() && local_logits.dim() == 2,
                "distributed argmax requires a 2D CUDA logits tensor");
    const auto          device     = local_logits.device();
    const int64_t       rows       = local_logits.size(0);
    const int64_t       local_cols = local_logits.size(1);
    const int64_t       tp_size    = static_cast<int64_t>(device_props_.tp_size);
    const int64_t       tp_rank    = static_cast<int64_t>(device_props_.tp_rank);
    const torch::Tensor logits_c   = local_logits.is_contiguous() ? local_logits : local_logits.contiguous();

    if (rows == 0) {
        return torch::empty({0, 1}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    }

    const int64_t vocab_offset = tp_rank * local_cols;
    const int64_t global_vocab = description_.output_vocab_size > 0 ?
                                     static_cast<int64_t>(description_.output_vocab_size) :
                                     tp_size * local_cols;
    const int64_t remaining  = global_vocab - vocab_offset;
    const int64_t valid_cols = std::max<int64_t>(0, std::min<int64_t>(local_cols, remaining));

    cudaStream_t            cur_stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(cur_stream, &cap_status));

    const auto    i32_opts        = torch::TensorOptions().dtype(torch::kInt32).device(device);
    const int64_t local_needed    = 2 * rows;
    const int64_t gathered_needed = tp_size * 2 * rows;
    const int64_t ws_needed       = 2 * rows * 64;

    const bool need_alloc = !dist_argmax_local_buf_.defined() || dist_argmax_local_buf_.device() != device
                            || dist_argmax_local_buf_.numel() < local_needed || !dist_argmax_gathered_buf_.defined()
                            || dist_argmax_gathered_buf_.device() != device
                            || dist_argmax_gathered_buf_.numel() < gathered_needed || !dist_argmax_ws_buf_.defined()
                            || dist_argmax_ws_buf_.device() != device || dist_argmax_ws_buf_.numel() < ws_needed
                            || !dist_argmax_out_buf_.defined() || dist_argmax_out_buf_.device() != device
                            || dist_argmax_out_buf_.numel() < rows;

    torch::Tensor local_buf    = dist_argmax_local_buf_;
    torch::Tensor gathered_buf = dist_argmax_gathered_buf_;
    torch::Tensor ws_buf       = dist_argmax_ws_buf_;
    torch::Tensor out_buf      = dist_argmax_out_buf_;

    if (need_alloc) {
        TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                    "dist_argmax_*_buf_ cannot reallocate during CUDA graph capture; preallocate for max rows");
        const bool has_captured_graphs =
            graph_runner_ != nullptr || generation_prefill_graph_runner_ != nullptr || !variant_graph_runners_.empty();
        if (has_captured_graphs) {
            local_buf    = torch::empty({local_needed}, i32_opts);
            gathered_buf = torch::empty({gathered_needed}, i32_opts);
            ws_buf       = torch::empty({ws_needed}, i32_opts);
            out_buf      = torch::empty({rows}, i32_opts);
        } else {
            if (!dist_argmax_local_buf_.defined() || dist_argmax_local_buf_.device() != device
                || dist_argmax_local_buf_.numel() < local_needed) {
                dist_argmax_local_buf_ = torch::empty({local_needed}, i32_opts);
            }
            if (!dist_argmax_gathered_buf_.defined() || dist_argmax_gathered_buf_.device() != device
                || dist_argmax_gathered_buf_.numel() < gathered_needed) {
                dist_argmax_gathered_buf_ = torch::empty({gathered_needed}, i32_opts);
            }
            if (!dist_argmax_ws_buf_.defined() || dist_argmax_ws_buf_.device() != device
                || dist_argmax_ws_buf_.numel() < ws_needed) {
                dist_argmax_ws_buf_ = torch::empty({ws_needed}, i32_opts);
            }
            if (!dist_argmax_out_buf_.defined() || dist_argmax_out_buf_.device() != device
                || dist_argmax_out_buf_.numel() < rows) {
                dist_argmax_out_buf_ = torch::empty({rows}, i32_opts);
            }
            local_buf    = dist_argmax_local_buf_;
            gathered_buf = dist_argmax_gathered_buf_;
            ws_buf       = dist_argmax_ws_buf_;
            out_buf      = dist_argmax_out_buf_;
        }
    }

    auto packed_local    = local_buf.narrow(0, 0, local_needed).view({2, rows});
    auto packed_gathered = gathered_buf.narrow(0, 0, gathered_needed).view({tp_size * 2, rows});
    auto ws_view         = ws_buf.narrow(0, 0, ws_needed).view({2, rows, 64});
    auto out_tokens      = out_buf.narrow(0, 0, rows).view({rows, 1});

    invokeFastArgmaxWithValInto(logits_c, valid_cols, vocab_offset, packed_local, ws_view, cur_stream);

    if (!tryNvlinkArgmaxAllGather(packed_local, packed_gathered, tp_size, cur_stream)) {
        execAllGather({{packed_gathered}, ParallelMode::TP, {packed_local}, /*inplace=*/false});
    }

    invokeReducePackedArgmaxInt32Into(packed_gathered, tp_size, rows, out_tokens, cur_stream);
    return out_tokens;
#endif
}

torch::Tensor PyWrappedModel::gatherLocalLogitsToFullVocab(const torch::Tensor& local_logits) {
    torch::Tensor logits = local_logits;
    if (device_props_.tp_size > 1 && !description_.lm_head_replicated) {
        RTP_LLM_PROFILE_SCOPE("py_model.gatherLocalLogitsToFullVocab(tp_sync_logits)");
        logits = tpSyncEmbeddingOrLogits(logits);
    }
    if (description_.output_vocab_size > 0) {
        RTP_LLM_CHECK_WITH_INFO(logits.dim() == 2
                                    && static_cast<size_t>(logits.size(1)) == description_.output_vocab_padded_size,
                                "output vocabulary gathered width mismatch: expected %zu, got %ld",
                                description_.output_vocab_padded_size,
                                logits.dim() > 1 ? logits.size(1) : -1);
        if (description_.output_vocab_padded_size > description_.output_vocab_size) {
            logits = logits.narrow(1, 0, description_.output_vocab_size).contiguous();
        }
    }
    return logits;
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
        return {torch::Tensor(), torch::Tensor(), hidden};
    }

    const auto& lm_head = weights_.lm_head;

    if (lm_head) {
        RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(lm_head)");
        if (description_.output_vocab_size > 0) {
            const auto gather_world_size = description_.lm_head_replicated ?
                                               size_t{1} :
                                               std::max<size_t>(1, static_cast<size_t>(device_props_.tp_size));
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

        torch::Tensor lm_output_indexes_device;
        if (has_context_request || need_all_logits) {
            buffer_holder_.hold_host(lm_output_indexes);
            lm_output_indexes_device = lm_output_indexes.to(torch::kCUDA, /*non_blocking=*/true);
        }

        torch::Tensor last_hidden;
        if (has_context_request && !need_all_logits) {
            RTP_LLM_PROFILE_SCOPE("py_model.forwardPostLayers(index_select_last_hidden)");
            last_hidden = torch::index_select(hidden, 0, lm_output_indexes_device.to(torch::kLong));
        } else {
            last_hidden = hidden;
        }

        printTorchTensorData(last_hidden, "last_hidden");

        auto logits = computeLogits(last_hidden);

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
        if (shouldUseDistributedArgmax(inputs)) {
            outputs.token_ids = computeDistributedArgmaxFromLogits(logits);
            if (check_nan_) {
                RTP_LLM_CHECK_WITH_INFO(!torch::isnan(last_hidden).any().item<bool>(), "NAN detected in last_hidden");
                RTP_LLM_CHECK_WITH_INFO(!torch::isnan(logits).any().item<bool>(), "NAN detected in logits");
            }
            outputs.logits            = logits;
            outputs.hidden_states     = last_hidden;
            outputs.all_hidden_states = merged_eagle3_hidden.defined() ? merged_eagle3_hidden : hidden;
            return outputs;
        }
        if (device_props_.tp_size > 1 && !description_.lm_head_replicated) {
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
            const auto output_indexes = lm_output_indexes_device.to(torch::kLong);
            outputs.all_logits        = logits;
            outputs.logits            = torch::index_select(logits, 0, output_indexes);
            /** Prompt scoring expands LM-head rows, but hidden_states must retain the same selected rows as logits. */
            outputs.hidden_states = torch::index_select(hidden, 0, output_indexes);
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
    if (inputs.skip_lm_head) {
        return {torch::Tensor(), torch::Tensor(), hidden};
    }

    const auto& lm_head = weights_.lm_head;
    if (!lm_head) {
        return {torch::Tensor(), torch::Tensor(), hidden};
    }
    printTorchTensorData(hidden, "last_hidden");

    torch::Tensor last_hidden = hidden;
    auto          logits      = computeLogits(last_hidden);
    printTorchTensorData(logits, "logits");
    if (shouldUseDistributedArgmax(inputs)) {
        auto token_ids = computeDistributedArgmaxFromLogits(logits);
        if (check_nan_) {
            RTP_LLM_CHECK_WITH_INFO(!torch::isnan(last_hidden).any().item<bool>(), "NAN detected in last_hidden");
            RTP_LLM_CHECK_WITH_INFO(!torch::isnan(logits).any().item<bool>(), "NAN detected in logits");
        }
        GptModelOutputs outputs{logits, last_hidden, last_hidden, torch::Tensor(), torch::Tensor()};
        outputs.token_ids = std::move(token_ids);
        return outputs;
    }
    if (device_props_.tp_size > 1 && !description_.lm_head_replicated) {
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

PPIntermediateTensors PyWrappedModel::makePPWarmUpInputTensors(const GptModelInputs& inputs, bool enable_cp) {
    /** Keep request inputs global; only fabricated upstream activations use the local token count. */
    int64_t    local_token_num   = inputs.combo_tokens.numel();
    const auto decode_batch_size = inputs.sequence_lengths.size(0);
    const auto batch_size        = inputs.input_lengths.size(0);
    if (enable_cp && batch_size != decode_batch_size) {
        /** Match CP handleInputs by padding each prefill sequence before splitting. */
        torch::Tensor host_input_lengths;
        if (inputs.input_lengths_host.defined() && inputs.input_lengths_host.is_cpu()
            && inputs.input_lengths_host.numel() == batch_size) {
            host_input_lengths = inputs.input_lengths_host.to(torch::kInt32).contiguous();
        } else {
            host_input_lengths = (inputs.input_lengths.is_cuda() ? inputs.input_lengths.cpu() : inputs.input_lengths)
                                     .to(torch::kInt32)
                                     .contiguous();
        }
        const auto* input_lengths = host_input_lengths.data_ptr<int32_t>();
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
