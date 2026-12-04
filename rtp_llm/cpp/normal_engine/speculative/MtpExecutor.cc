#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/models/prefill_progress/PrefillProgress.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/normal_engine/HiddenStateCapturePolicy.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/models/ModelInputsLogger.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/TreeLogitsProcessor.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <sstream>
#include <utility>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#endif
#include "autil/TimeUtility.h"
#include "autil/EnvUtil.h"
#include <cmath>
#include <limits>
#include <cstdlib>
#include <memory>
#include <thread>
#include <string>
#include <vector>

namespace rtp_llm {

bool pythonDraftSupportsMtpIndexerShare(const py::object& py_model) {
    if (py_model.is_none()) {
        return false;
    }
    py::gil_scoped_acquire gil;
    try {
        const auto has_callable = [&py_model](const char* name) {
            return py::hasattr(py_model, name) && PyCallable_Check(py_model.attr(name).ptr()) != 0;
        };
        return has_callable("clone_for_cuda_graph") && has_callable("set_mtp_indexer_role")
               && has_callable("load_mtp_indexer_topk") && has_callable("snapshot_mtp_indexer_topk");
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_WARNING("failed to inspect Python draft MTP indexer sharing APIs: %s", e.what());
        return false;
    }
}

HiddenStateCaptureAdmissionResult MtpExecutor::tryReserveHiddenStateCapture(int64_t request_id, int64_t valid_tokens) {
    if (!model_) {
        return {ErrorCode::EXECUTION_EXCEPTION, "hidden-state capture target model is unavailable"};
    }
    return model_->tryReserveHiddenStateCapture(request_id, valid_tokens);
}

ServingDeviceHealthPtr MtpExecutor::servingDeviceHealth() const {
    return model_ ? model_->servingDeviceHealth() : nullptr;
}

bool MtpExecutor::speculativePrefillCPRoleIsValid(const PrefillCPConfig& prefill_cp_config, RoleType role_type) {
    return !prefill_cp_config.is_enabled() || role_type == RoleType::PREFILL;
}

bool MtpExecutor::dsparkDraftGraphAllowed(bool is_dspark, RoleType role_type) {
    // A DSpARK PREFILL worker never runs the fixed-width decode proposal or
    // tail commit, so capturing their graphs would only waste graph-pool
    // memory (and can OOM CP-RR startup). Every other configuration keeps
    // graph capture available.
    return !(is_dspark && role_type == RoleType::PREFILL);
}

int MtpExecutor::selectMtpPreviousSeqLenUpperBound(bool pending, int previous_next_bound, int host_seq_len) {
    return pending && previous_next_bound > 0 ? previous_next_bound : host_seq_len;
}

bool MtpExecutor::hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams,
                                                 const CacheConfig&                  cache_config,
                                                 int64_t                             physical_width,
                                                 int64_t                             kernel_width,
                                                 int64_t                             max_accept_length) {
    const auto& groups = cache_config.topology().groups();
    if (physical_width <= 0 || kernel_width <= 0 || max_accept_length <= 0) {
        return false;
    }
    for (const auto& stream : streams) {
        const bool    pending         = stream->hasPendingAsyncBookkeeping();
        const auto    state           = stream->getMtpAsyncDeviceState();
        const int64_t previous_length = selectMtpPreviousSeqLenUpperBound(
            pending, state.next_seq_len_upper_bound, pending ? -1 : stream->seqLength());
        if (previous_length <= 0 || stream->kvCache().batchSize() == 0) {
            return false;
        }
        for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
            if (!cache_config.isLegacyLinearGroup(static_cast<int>(group_id))) {
                continue;
            }
            const auto& group = groups[group_id];
            // The rectangle includes padding from other groups/requests. Only
            // this request's logical row is usable. Sparse checkpoint slots
            // still count: the worker only swaps existing elements and the
            // scheduler is the sole owner of vector-size changes.
            const auto physical_size = stream->kvCache().blocks(0, group.tag).size();
            const auto kernel_size   = stream->kvCache().kernelBlocks(0, group.tag).size();
            const auto fits = [previous_length, max_accept_length](size_t span, size_t row_size, int64_t width) {
                if (span == 0 || row_size > static_cast<uint64_t>(width)) {
                    return false;
                }
                const uint64_t base = static_cast<uint64_t>(previous_length - 1) / span;
                // For every actual length <= the published upper bound and
                // accepted length <= max_accept_length, both swaps touch at
                // most base + max_accept_length - 1. Subtraction avoids overflow.
                return base < row_size && static_cast<uint64_t>(max_accept_length) <= row_size - base;
            };
            if (!fits(group.seqSizePerBlock(), physical_size, physical_width)
                || !fits(group.kernelSeqSizePerBlock(), kernel_size, kernel_width)) {
                return false;
            }
        }
    }
    return true;
}

GptModelOutputs MtpExecutor::forwardModel(ModelBase* model, const GptModelInputs& inputs, ModelInputsModelRole role) {
    RTP_LLM_CHECK_WITH_INFO(model != nullptr, "model is null before forward");
    if (model_inputs_logger_) {
        model_inputs_logger_->log(inputs, role, model->model_id_);
    }
    if (role != ModelInputsModelRole::TARGET && inputs.engram_token_windows.defined()) {
        auto draft_inputs                 = inputs;
        draft_inputs.engram_token_windows = torch::Tensor();
        return model->forward(draft_inputs);
    }
    return model->forward(inputs);
}

namespace {

std::vector<int64_t>
collectMtpPrefillLogprobRows(const StreamGroups& stream_groups, int64_t positions_per_batch, int64_t logits_rows) {
    RTP_LLM_CHECK(positions_per_batch > 0);
    std::vector<int64_t> requested_rows;
    requested_rows.reserve(logits_rows);

    int64_t row_offset = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        const int64_t row_count = static_cast<int64_t>(stream->nextBatchSize()) * positions_per_batch;
        if (stream->shouldComputeLogprobs()) {
            for (int64_t row = 0; row < row_count; ++row) {
                requested_rows.push_back(row_offset + row);
            }
        }
        row_offset += row_count;
    }
    RTP_LLM_CHECK_WITH_INFO(row_offset == logits_rows,
                            "MTP logprob row layout mismatch: streams describe %ld rows, logits have %ld",
                            row_offset,
                            logits_rows);

    // Unlike captureMtpTargetLogprobs's empty identity sentinel, this helper's
    // empty result means that no prefill row belongs to content.  The caller
    // skips target-logprob capture entirely in that case.
    return requested_rows;
}

bool readEnvFlag(const char* env_name, const char* log_tag, const char* label, bool default_enabled = false) {
    const char* env = std::getenv(env_name);
    const bool  on =
        default_enabled ? !(env != nullptr && std::string(env) == "0") : (env != nullptr && std::string(env) == "1");
    RTP_LLM_LOG_INFO("[%s] %s=%s -> %s=%d", log_tag, env_name, env ? env : "(unset)", label, static_cast<int>(on));
    return on;
}

bool debugTargetVerifyInputEnabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("RTP_LLM_DEBUG_TARGET_VERIFY_INPUT");
        const bool  on  = env != nullptr && std::string(env) != "0";
        if (on) {
            RTP_LLM_LOG_WARNING("[debug-target-verify] enabled; this performs D2H copies and serializes the hot path");
        }
        return on;
    }();
    return enabled;
}

void holdSamplerInputHostBuffers(TensorHolder& holder, const SamplerInputs& inputs) {
    holder.hold_host(inputs.token_ids);
    holder.hold_host(inputs.input_lengths);
    holder.hold_host(inputs.sequence_lengths);
    holder.hold_host(inputs.num_beams_in);
    holder.hold_host(inputs.num_beams_out);
    holder.hold_host(inputs.top_k);
    holder.hold_host(inputs.top_p);
    holder.hold_host(inputs.temperature);
    holder.hold_host(inputs.repetition_penalty);
    holder.hold_host(inputs.presence_penalty);
    holder.hold_host(inputs.frequency_penalty);
    holder.hold_host(inputs.no_repeat_ngram_size);
    holder.hold_host(inputs.do_sample);
    holder.hold_host(inputs.finished_mask);
    holder.hold_host(inputs.cum_log_probs);
}

bool hasSpecLogitsProcessor(const std::list<GenerateStreamPtr>& streams) {
    for (const auto& stream : streams) {
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor && processor->mtpCapability().mode == MtpProcessorMode::SPEC_VERIFY) {
                return true;
            }
        }
    }
    return false;
}

void recordSpecTensorUseOnCurrentStream(const torch::Tensor& tensor) {
#if USING_CUDA
    if (tensor.defined() && tensor.is_cuda()) {
        c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(),
                                                      at::cuda::getCurrentCUDAStream(tensor.device().index()));
    }
#else
    (void)tensor;
#endif
}

torch::Tensor toCudaWithHostHold(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
    }
    holder.hold_host(tensor);
    return tensor.to(torch::kCUDA, /*non_blocking=*/true);
}

torch::Tensor toCudaInt32WithHostHold(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), cuda_i32);
    }
    holder.hold_host(tensor);
    return tensor.to(cuda_i32, /*non_blocking=*/true);
}

void applySpecLogitsAcceptLenCap(const SpecLogitsVerifyRunner::LaunchResult& verify_result,
                                 const SamplerOutput&                        target_sampler_output,
                                 speculative::SpeculativeSamplerOutput&      output,
                                 int64_t                                     batch_size,
                                 int64_t                                     propose_step) {
    output.processor_errors = verify_result.processor_errors;
    torch::Tensor cap_src   = verify_result.spec_cap_gpu;
    if (!cap_src.defined() && verify_result.spec_cap_cpu.defined()) {
        // Non-CUDA builds get no device mirror from the runner; upload the CPU
        // cap so accept-len capping still applies (main parity).
        cap_src = verify_result.spec_cap_cpu.to(output.accept_len.device());
    }
    if (!cap_src.defined()) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(output.accept_len.defined() && output.accept_len.is_cuda(),
                            "spec logits cap requires CUDA accept_len");

    if (verify_result.ready_event) {
        verify_result.ready_event->block(cuda_graph::graphGetCurrentStream());
    }
    recordSpecTensorUseOnCurrentStream(cap_src);
    auto cap_gpu      = cap_src.to(output.accept_len.options());
    auto cap_plus_one = cap_gpu + 1;
    output.accept_len = torch::minimum(output.accept_len, cap_plus_one);

    RTP_LLM_CHECK_WITH_INFO(output.accept_tokens.defined() && output.accept_tokens.is_cuda(),
                            "spec logits cap requires CUDA accept_tokens");
    RTP_LLM_CHECK_WITH_INFO(target_sampler_output.token_ids.defined(),
                            "spec logits cap requires target sampler token_ids");
    auto target_token_ids = target_sampler_output.token_ids;
    if (!target_token_ids.is_cuda()) {
        target_token_ids = target_token_ids.to(output.accept_tokens.device(), /*non_blocking=*/true);
    }
    const int64_t token_stride  = target_token_ids.size(1);
    auto          target_tokens = target_token_ids.reshape({batch_size, propose_step + 1, token_stride})
                             .select(2, token_stride - 1)
                             .to(output.accept_tokens.options());
    auto cap_index   = cap_src.to(torch::TensorOptions().device(output.accept_tokens.device()).dtype(torch::kLong));
    auto replacement = target_tokens.gather(1, cap_index.unsqueeze(1));

    auto cols = torch::arange(propose_step + 1,
                              torch::TensorOptions().device(output.accept_tokens.device()).dtype(torch::kLong))
                    .unsqueeze(0)
                    .expand({batch_size, propose_step + 1});
    auto replace_mask = (cap_gpu < propose_step).unsqueeze(1) & (output.accept_len > cap_gpu).unsqueeze(1)
                        & (cols == cap_index.unsqueeze(1));
    output.accept_tokens =
        torch::where(replace_mask, replacement.expand({batch_size, propose_step + 1}), output.accept_tokens);

    output.accept_tokens_cpu = output.accept_tokens.to(torch::kCPU, /*non_blocking=*/true);
    output.accept_len_cpu    = output.accept_len.to(torch::kCPU, /*non_blocking=*/true);
    if (output.graph_buffers) {
        // Graph results originally transfer on their copy stream. This legacy
        // cap path re-records the public event on the sampling stream; it does
        // not prove completion of that original verified-length host view.
        // Preserve known dense gamma, otherwise report unknown without a new
        // transfer or synchronization. The cap never reduces target-verified L.
        output.verified_draft_lengths_cpu = torch::Tensor();
    }
    output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    // The spec artifact is read by logits masking before sampling and by cap
    // application here. Recording after cap keeps future artifact pools from
    // reusing mask/cap storage before the sampler stream has consumed both.
    if (verify_result.consumed_event) {
        verify_result.consumed_event->record(cuda_graph::graphGetCurrentStream());
    }
}

class SpeculativeRoundGuard {
public:
    SpeculativeRoundGuard(ModelBase*   model,
                          AsyncRunner& target_prepare,
                          bool&        target_prepare_pending,
                          AsyncRunner& draft_prepare,
                          bool&        draft_prepare_pending):
        model_(model),
        target_prepare_(target_prepare),
        target_prepare_pending_(target_prepare_pending),
        draft_prepare_(draft_prepare),
        draft_prepare_pending_(draft_prepare_pending) {}

    ~SpeculativeRoundGuard() {
        // Every exit owns its metadata worker until it has stopped touching
        // model buffers. The successful forward consumes this flag itself.
        if (std::exchange(target_prepare_pending_, false)) {
            try {
                target_prepare_.sync(cuda_graph::graphGetCurrentStream());
            } catch (...) {
                RTP_LLM_LOG_ERROR("failed to drain speculative target preparation during unwind");
                std::terminate();
            }
        }
        if (std::exchange(draft_prepare_pending_, false)) {
            try {
                draft_prepare_.sync(cuda_graph::graphGetCurrentStream());
            } catch (...) {
                RTP_LLM_LOG_ERROR("failed to drain speculative draft preparation during unwind");
                std::terminate();
            }
        }
        // An exception in draft preparation/forward must not let cache release
        // or executor teardown race a commit still using the target pools.
        if (pending_runner_ || pending_verdict_runner_) {
            try {
                wait();
            } catch (...) {
                RTP_LLM_LOG_ERROR("failed to drain speculative target commit during unwind");
                std::terminate();
            }
        }
        if (!armed_) {
            return;
        }
        try {
            const std::string error = model_->finishSpeculativeTargetCommit(false);
            if (!error.empty()) {
                RTP_LLM_LOG_ERROR("failed to abort speculative target side-state transaction: %s", error.c_str());
                std::terminate();
            }
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("failed to abort speculative target side-state transaction: %s", e.what());
            std::terminate();
        } catch (...) {
            RTP_LLM_LOG_ERROR("failed to abort speculative target side-state transaction: unknown exception");
            std::terminate();
        }
    }

    void dismiss() {
        armed_ = false;
    }

    void arm() {
        armed_ = model_ != nullptr && model_->hasSpeculativeTargetCommitHooks();
    }

    void deferTo(AsyncRunner& runner, AsyncRunner* verdict_runner = nullptr) {
        armed_                  = false;
        pending_runner_         = &runner;
        pending_verdict_runner_ = verdict_runner;
    }

    void handoffCommit() {
        pending_runner_         = nullptr;
        pending_verdict_runner_ = nullptr;
    }

    void wait() {
        if (pending_runner_) {
            auto* runner = std::exchange(pending_runner_, nullptr);
            runner->sync(cuda_graph::graphGetCurrentStream());
        }
        if (pending_verdict_runner_) {
            auto* verdict_runner = std::exchange(pending_verdict_runner_, nullptr);
            verdict_runner->sync(cuda_graph::graphGetCurrentStream());
        }
    }

private:
    ModelBase*   model_                  = nullptr;
    bool         armed_                  = false;
    AsyncRunner* pending_runner_         = nullptr;
    AsyncRunner* pending_verdict_runner_ = nullptr;
    AsyncRunner& target_prepare_;
    bool&        target_prepare_pending_;
    AsyncRunner& draft_prepare_;
    bool&        draft_prepare_pending_;
};

// `Tensor::narrow` is a composite: it dispatches through narrow -> slice ->
// as_strided, so each per-stream view costs three dispatcher hops. The
// dispatch-output loop builds one view per stream per device tensor, and at
// bs32 the profile shows 162 views per step taking 474 us across those three
// ops. Building the same view with a single as_strided dispatch preserves
// sizes, strides, storage offset and aliasing exactly (checked against narrow
// for 1-D, 2-D, 3-D, variable-length and non-contiguous bases) at a third of
// the cost.
torch::Tensor narrowView(const torch::Tensor& tensor, int64_t dim, int64_t start, int64_t length) {
    auto sizes = tensor.sizes().vec();
    sizes[dim] = length;
    return tensor.as_strided(sizes, tensor.strides(), tensor.storage_offset() + start * tensor.stride(dim));
}

}  // namespace

torch::Tensor MtpExecutor::snapshotMutableHostInput(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    auto snapshot = tensor.clone().pin_memory();
    holder.hold_host(snapshot);
    return snapshot;
}

bool MtpExecutor::isTpRank0() const {
    return tp_rank_ == 0;
}

bool MtpExecutor::finishDSparkPrefillCachePublication(const GptModelInputs&               model_input,
                                                      const std::list<GenerateStreamPtr>& streams) {
    if (!is_block_draft_ || model_input.warmup || !model_input.pd_separation) {
        return true;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dspark_cache_store_publication)");
    const auto error = mtp::finishDSparkCachePublication(model_.get(),
                                                         sp_prefill_draft_model_.get(),
                                                         parallelism_config_,
                                                         dspark_cache_store_sync_stream_,
                                                         dspark_cache_store_status_,
                                                         dspark_cache_store_status_reducer_for_test_);
    if (!error.empty() && isTpRank0()) {
        for (const auto& stream : streams) {
            if (stream->isActive()) {
                stream->reportError(ErrorCode::CACHE_STORE_STORE_FAILED, error);
            }
        }
    }
    return error.empty();
}

bool MtpExecutor::useDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_DEVICE_INPUT", "mtp-device-input", "enabled");
    }();
    return deviceSpeculativeHandoffEnabled() || enabled;
}

bool MtpExecutor::checkDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_DEVICE_INPUT_CHECK", "mtp-device-input", "enabled");
    }();
    return enabled;
}

void MtpExecutor::ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag) {
    if (!useDeviceInput()) {
        return;
    }

    auto to_cuda = [this, tag](torch::Tensor& tensor, const char* name) {
        if (!tensor.defined() || tensor.is_cuda()) {
            return;
        }
        if (tensor.numel() == 0) {
            tensor = torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
            return;
        }
        if (!tensor.is_pinned()) {
            RTP_LLM_LOG_WARNING(
                "[mtp-device-input] %s.%s is CPU but not pinned; H2D falls back to blocking copy", tag, name);
            tensor = tensor.to(torch::kCUDA);
            return;
        }
        buffer_holder_.hold_host(tensor);
        tensor = tensor.to(torch::kCUDA, /*non_blocking=*/true);
    };

    to_cuda(model_input.combo_tokens, "combo_tokens");
    to_cuda(model_input.combo_position_ids, "combo_position_ids");
    to_cuda(model_input.input_lengths, "input_lengths");
    to_cuda(model_input.sequence_lengths, "sequence_lengths");
    to_cuda(model_input.prefix_lengths, "prefix_lengths");
    to_cuda(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    to_cuda(model_input.lm_output_indexes, "lm_output_indexes");
    // Keep the physical and kernel-granularity page tables on the same
    // device.  Hybrid models consume them as one cache-mapping snapshot, and
    // async MTP derives the next immutable snapshot from this pair after the
    // round.  Publishing both here also lets TP synchronization preserve one
    // residency contract on every rank from the first decode round onward.
    to_cuda(model_input.kv_cache_block_id, "kv_cache_block_id");
    to_cuda(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    to_cuda(model_input.engram_token_windows, "engram_token_windows");
    checkModelInputsOnCuda(model_input, tag);
}

void MtpExecutor::checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const {
    if (!checkDeviceInput()) {
        return;
    }
    auto check = [tag](const torch::Tensor& tensor, const char* name) {
        if (!tensor.defined()) {
            return;
        }
        RTP_LLM_CHECK_WITH_INFO(tensor.is_cuda(),
                                "[mtp-device-input] %s.%s expected CUDA tensor, got device=%s numel=%ld",
                                tag,
                                name,
                                tensor.device().str().c_str(),
                                tensor.numel());
    };
    check(model_input.combo_tokens, "combo_tokens");
    check(model_input.combo_position_ids, "combo_position_ids");
    check(model_input.input_lengths, "input_lengths");
    check(model_input.sequence_lengths, "sequence_lengths");
    check(model_input.prefix_lengths, "prefix_lengths");
    check(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    check(model_input.kv_cache_block_id, "kv_cache_block_id");
    check(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    check(model_input.lm_output_indexes, "lm_output_indexes");
    check(model_input.engram_token_windows, "engram_token_windows");
    RTP_LLM_LOG_DEBUG("[mtp-device-input] %s metadata tensors are CUDA", tag);
}

MtpExecutor::AcceptLenMetricsSnapshot MtpExecutor::consumePendingAcceptLenMetrics() {
    AcceptLenMetricsSnapshot snapshot;
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(consume_accept_len_metrics)");
    while (!pending_accept_len_metrics_.empty()) {
        auto& pending = pending_accept_len_metrics_.front();
        // Never wait on metrics from the host. Retain the entire round until
        // its pinned payload is ready, including the budget frozen before proposal.
        if (pending.ready_event && !pending.ready_event->query()) {
            break;
        }
        snapshot.total_accept_len += pending.accept_len_sum_cpu.item<int64_t>();
        snapshot.total_stream_num += pending.total_stream_num;
        snapshot.total_propose_token_num += pending.total_propose_token_num;
        snapshot.total_verify_draft_token_num += pending.total_verify_draft_token_num;
        if (pending.confidence_cpu.defined() && Logger::getEngineLogger().isLevelEnabled(alog::LOG_LEVEL_DEBUG)) {
            const auto stats     = pending.confidence_cpu.accessor<float, 2>();
            double     attempted = 0.0;
            double     accepted  = 0.0;
            for (int64_t step = 0; step < pending.confidence_cpu.size(0); ++step) {
                const double count = stats[step][0];
                attempted += count + stats[step][5];
                accepted += stats[step][1];
                RTP_LLM_LOG_DEBUG("[dspark-confidence] position=%ld attempted=%g accepted=%g mean_prediction=%g "
                                  "mae=%g brier=%g invalid=%g",
                                  step,
                                  count,
                                  static_cast<double>(stats[step][1]),
                                  count ? stats[step][2] / count : 0.0,
                                  count ? stats[step][3] / count : 0.0,
                                  count ? stats[step][4] / count : 0.0,
                                  static_cast<double>(stats[step][5]));
            }
            if (pending.confidence_lengths_cpu.defined()) {
                const auto*          lengths = pending.confidence_lengths_cpu.data_ptr<int32_t>();
                std::vector<int64_t> histogram(propose_step_ + 1, 0);
                int64_t              capped_budget = 0;
                for (int64_t row = 0; row < pending.confidence_lengths_cpu.numel(); ++row) {
                    const auto length = std::clamp<int64_t>(lengths[row], 0, propose_step_);
                    ++histogram[length];
                    capped_budget += length;
                }
                std::ostringstream counts;
                for (size_t length = 0; length < histogram.size(); ++length) {
                    counts << (length ? "," : "") << length << ":" << histogram[length];
                }
                RTP_LLM_LOG_DEBUG("[dspark-confidence] generated=%ld capped_draft_budget=%ld attempted=%g "
                                  "accepted_with_valid_prediction=%g valid_length_counts=%s",
                                  pending.total_propose_token_num,
                                  capped_budget,
                                  attempted,
                                  accepted,
                                  counts.str().c_str());
            }
        }
        if (pending.accept_len_rows_cpu.defined() && pending.accept_len_rows_cpu.numel() > 0) {
            // Rebuild priority buckets from the staged per-stream rows. Every row is
            // attributed to a bucket, so the bucket sums always equal the scalar
            // total_accept_len computed from the same tensor.
            const auto*   rows     = pending.accept_len_rows_cpu.data_ptr<int64_t>();
            const int64_t num_rows = pending.accept_len_rows_cpu.numel();
            for (int64_t i = 0; i < num_rows; ++i) {
                int32_t priority = 0;
                if (i < static_cast<int64_t>(pending.row_priorities.size())) {
                    priority = pending.row_priorities[i];
                } else if (!pending.row_priorities.empty()) {
                    priority = pending.row_priorities.back();
                }
                snapshot.accept_len_by_priority[priority] += rows[i];
            }
        }
        snapshot.valid = true;
        pending_accept_len_metrics_.pop_front();
    }
    return snapshot;
}

void MtpExecutor::collectPendingDecodeMetrics(MtpMetricsCollector& metrics_collector) {
    const auto snapshot = consumePendingAcceptLenMetrics();
    if (!snapshot.valid) {
        return;
    }
    auto& sp = metrics_collector.sp_engine_collector;
    sp.total_accepted_token_num += snapshot.total_accept_len;
    sp.total_stream_num += snapshot.total_stream_num;
    sp.total_propose_token_num += snapshot.total_propose_token_num;
    sp.total_verify_draft_token_num =
        std::max<int64_t>(sp.total_verify_draft_token_num, 0) + snapshot.total_verify_draft_token_num;
    sp.spec_steps = propose_step_;
    metrics_collector.executor_collector.execute_token_size += snapshot.total_accept_len;
    for (const auto& [priority, count] : snapshot.accept_len_by_priority) {
        metrics_collector.accepted_token_num_by_priority[priority] += count;
    }
}

bool MtpExecutor::stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                        torch::Event&        accept_len_ready_event,
                                        size_t               stream_count,
                                        std::vector<int32_t> row_priorities,
                                        int64_t              verify_draft_token_num) {
    if (!accept_len.defined() || stream_count == 0
        || pending_accept_len_metrics_.size() >= kMaxPendingAcceptLenMetrics) {
        return false;
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_accept_len_metrics)");
    auto& pending                   = pending_accept_len_metrics_.emplace_back();
    pending.total_stream_num        = static_cast<int64_t>(stream_count);
    pending.total_propose_token_num = static_cast<int64_t>(stream_count * propose_step_);
    pending.total_verify_draft_token_num =
        verify_draft_token_num >= 0 ? verify_draft_token_num : pending.total_propose_token_num;
    pending.row_priorities = std::move(row_priorities);

    if (!accept_len.is_cuda()) {
        const auto accept_len_i64   = accept_len.to(torch::kInt64);
        pending.accept_len_sum_cpu  = accept_len_i64.sum().reshape({1});
        pending.accept_len_rows_cpu = accept_len_i64.flatten().clone();
        return true;
    }

    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
    accept_len_ready_event.block(collect_metrics_stream_);
    recordSpecTensorUseOnCurrentStream(accept_len);
    const auto accept_len_i64  = accept_len.to(torch::kInt64);
    pending.accept_len_sum_gpu = accept_len_i64.sum().reshape({1});
    pending.accept_len_sum_cpu =
        torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    pending.accept_len_sum_cpu.copy_(pending.accept_len_sum_gpu, /*non_blocking=*/true);
    // Per-stream rows use the same completion event as the sum and budget.
    pending.accept_len_rows_gpu = accept_len_i64.flatten().contiguous();
    pending.accept_len_rows_cpu =
        torch::empty({pending.accept_len_rows_gpu.numel()},
                     torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    pending.accept_len_rows_cpu.copy_(pending.accept_len_rows_gpu, /*non_blocking=*/true);
    pending.ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    pending.ready_event->record(collect_metrics_stream_);
    return true;
}
void MtpExecutor::maybePrintModelInput(const GptModelInputs& model_input, const std::string& prefix) const {
    bool force = tp_rank_ == 0 && enable_detail_log_;
    if (force) {
        RTP_LLM_LOG_INFO("%s model_input: %s", prefix.c_str(), model_input.debugString(force).c_str());
    } else {
        RTP_LLM_LOG_DEBUG("%s model_input: %s", prefix.c_str(), model_input.debugString(force).c_str());
    }
}

bool MtpExecutor::canEarlyReturnTargetOnlyPrefill(int64_t dp_size) {
    return dp_size == 1;
}

bool MtpExecutor::shouldSkipEmptyDecode(bool streams_empty) {
    return streams_empty;
}

static SpeculativeExecutorStreamOutputPtr
makeFakeSPOutputBuffer(DataType data_type, size_t mtp_input_hidden_size, size_t propose_step, bool is_dspark) {
    auto sp_buffer = std::make_shared<SpeculativeExecutorStreamOutput>();

    sp_buffer->propose_step = propose_step;
    if (is_dspark) {
        // A DSpARK decode round starts without a persisted proposal. The fake
        // stream mirrors that contract: only the current target-token slot is
        // present; proposal/probability/hidden tensors are produced (or bound)
        // inside the round itself.
        sp_buffer->tokens = torch::zeros({1, 1}, torch::kInt32);
        return sp_buffer;
    }

    auto fake_hidden_states =
        torch::zeros({1, static_cast<int64_t>(mtp_input_hidden_size)},
                     torch::TensorOptions().dtype(dataTypeToTorchType(data_type)).device(torch::kCUDA));
    sp_buffer->tokens        = torch::zeros({1, 2}, torch::kInt32);
    sp_buffer->hidden_states = fake_hidden_states;

    return sp_buffer;
}

GenerateStreamPtr MtpExecutor::createMinFakePrefillStream(int                    max_new_tokens,
                                                          const ModelConfig&     model_config,
                                                          const RuntimeConfig&   runtime_config,
                                                          const ResourceContext& resource_context) {
    return makeFakeStream(max_new_tokens, 1, model_config, runtime_config, resource_context);
}

GenerateStreamPtr MtpExecutor::createMinFakeDecodeStream(int                    max_new_tokens,
                                                         const ModelConfig&     model_config,
                                                         const RuntimeConfig&   runtime_config,
                                                         const ResourceContext& resource_context,
                                                         int                    vocab_size,
                                                         bool                   is_dspark) {
    (void)vocab_size;
    auto fake_stream =
        makeFakeStream(max_new_tokens, 1 + max_new_tokens, model_config, runtime_config, resource_context);

    // Non-dspark: the fake SP buffer's hidden_states stands in for the target
    // hidden state consumed by the draft. The explicit ABI defaults to the
    // legacy hc_mult * hidden_size width. DSpARK gets only the single
    // target-token slot; the hidden argument is unused on that branch.
    auto sp_buffer = makeFakeSPOutputBuffer(
        model_config.data_type, static_cast<size_t>(model_config.getMtpInputHiddenSize()), max_new_tokens, is_dspark);

    auto new_tokens = torch::zeros({1, 1}, torch::kInt32);

    StreamUpdateInfo update_info{new_tokens,
                                 1,
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 false};

    fake_stream->update(update_info);
    fake_stream->setSPOutputBuffer(sp_buffer);
    auto seq_len = fake_stream->seqLength();

    // set device state
    auto int32_gpu          = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto accept_len_gpu     = torch::ones({1}, int32_gpu);
    auto accept_tokens_gpu  = torch::zeros({1, max_new_tokens + 1}, int32_gpu);
    auto next_seq_len_gpu   = torch::ones({1}, int32_gpu) + 1;
    auto propose_tokens_gpu = is_dspark ? torch::Tensor() : torch::zeros({1, 1}, int32_gpu);

    fake_stream->setMtpAsyncDeviceState(GenerateStream::MtpAsyncDeviceState{
        .epoch                        = 0,
        .accept_len_gpu               = std::move(accept_len_gpu),
        .accept_tokens_gpu            = std::move(accept_tokens_gpu),
        .next_seq_len_gpu             = std::move(next_seq_len_gpu),
        .propose_tokens_gpu           = std::move(propose_tokens_gpu),
        .last_hidden_states_gpu       = is_dspark ? torch::Tensor() : sp_buffer->hidden_states,
        .previous_seq_len_upper_bound = seq_len,
        .next_seq_len_upper_bound     = seq_len,
    });

    return fake_stream;
}

MtpExecutor::MtpExecutor(const EngineInitParams&                        params,
                         std::unique_ptr<ProposeModelEngineInitParams>& propose_params,
                         const std::shared_ptr<KVCacheManager>&         cache_manager,
                         int32_t                                        kv_cache_group_num,
                         bool                                           warm_up):
    Executor(),
    cache_manager_(cache_manager),
    metrics_reporter_(params.metrics_reporter),
    tps_reporter_(MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr)),
    warm_up_(warm_up),
    role_type_(params.pd_sep_config.role_type),
    collect_metrics_stream_(cuda_graph::graphGetStreamFromPool(true)),
    target_verify_prepare_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    draft_prefill_prepare_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    spec_logits_verify_runner_(std::make_unique<SpecLogitsVerifyRunner>()),
    spec_logits_verify_async_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    spec_bookkeeping_runner_(cuda_graph::graphGetStreamFromPool(true), false),
    dspark_cache_store_sync_stream_(cuda_graph::graphGetStreamFromPool(true)) {
    /** Non-PP requires a local proposer; PPExecutor allows non-tail stages to run without one. */
    RTP_LLM_CHECK_WITH_INFO(propose_params != nullptr, "MtpExecutor requires local proposal parameters");
    data_type_             = params.model_config_.data_type;
    mtp_input_hidden_size_ = static_cast<size_t>(params.model_config_.getMtpInputHiddenSize());
    propose_step_          = propose_params->gen_num_per_circle;
    RTP_LLM_CHECK_WITH_INFO(
        propose_step_ > 0, "speculative proposal width/gen_num_per_cycle must be positive, got %zu", propose_step_);
    vocab_size_                = params.model_config_.vocab_size;
    draft_vocab_size_          = propose_params->getEngineInitParams().model_config_.vocab_size;
    is_block_draft_            = isBlockDraftType(propose_params->sp_type);
    is_dflash_                 = propose_params->sp_type == SP_TYPE_DFLASH;
    const auto& draft_config   = propose_params->getEngineInitParams().model_config_;
    const auto& draft_parallel = propose_params->getEngineInitParams().parallelism_config;
    // Block drafts (DSpark/DFlash) run their own propose/commit blocks and do
    // not share the target MTP indexer.
    mtp_indexer_share_enabled_ =
        !is_block_draft_ && !params.py_sp_model.is_none() && pythonDraftSupportsMtpIndexerShare(params.py_sp_model)
        && params.hw_kernel_config.enable_cuda_graph && !params.parallelism_config.prefill_cp_config.is_enabled()
        && !draft_parallel.prefill_cp_config.is_enabled() && draft_config.model_type == "glm_5_mtp"
        && draft_config.attn_config.is_sparse && draft_config.num_layers == 1
        && draft_config.attn_config.indexer_topk > 0 && propose_step_ >= 3;
    mtp_indexer_topk_ = draft_config.attn_config.indexer_topk;
    RTP_LLM_LOG_INFO("MTP index sharing enabled=%d topk=%ld", mtp_indexer_share_enabled_, mtp_indexer_topk_);

    dspark_prefill_commit_only_    = is_block_draft_ && role_type_ == RoleType::PREFILL;
    is_dspark_                     = propose_params->sp_type == SP_TYPE_DSPARK;
    dspark_confidence_mode_        = params.sp_config.sp_dspark_confidence_mode;
    dspark_confidence_temperature_ = params.sp_config.sp_dspark_confidence_temperature;
    dspark_verify_budget_          = params.sp_config.sp_dspark_verify_budget;
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_verify_mode == "dense"
                                || params.sp_config.sp_dspark_verify_mode == "packed",
                            "DSpARK verify mode must be dense or packed");
    dspark_packed_verify_ = params.sp_config.sp_dspark_verify_mode == "packed";
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || dspark_confidence_mode_ == "observe"
                                || dspark_confidence_mode_ == "bounded",
                            "Invalid DSpARK confidence mode");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off"
                                || (is_dspark_ && params.model_config_.model_type == "deepseek_v41"),
                            "DSpARK confidence requires the DeepSeek V4.1 target model");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || params.sp_config.sp_dspark_sample_from_anchor,
                            "DeepSeek V4.1 confidence requires sampling from anchor");
    RTP_LLM_CHECK_WITH_INFO(std::isfinite(dspark_confidence_temperature_) && dspark_confidence_temperature_ > 0,
                            "DSpARK confidence temperature must be positive and finite");
    RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ >= -1 && dspark_verify_budget_ <= static_cast<int64_t>(propose_step_),
                            "DSpARK verify budget must be -1 or between 0 and gamma");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "bounded" || dspark_verify_budget_ == -1,
                            "DSpARK verify budget requires bounded confidence mode");
    RTP_LLM_CHECK_WITH_INFO(!dspark_packed_verify_
                                || (is_dspark_ && params.model_config_.model_type == "deepseek_v41"
                                    && role_type_ == RoleType::DECODE && params.parallelism_config.tp_size == 1
                                    && dspark_confidence_mode_ == "bounded" && dspark_verify_budget_ >= 0),
                            "Packed DSpARK verification requires DeepSeek V4.1 bounded decode, TP=1, "
                            "and an explicit nonnegative verification budget");
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_verify_budget_mode == "fixed"
                                || params.sp_config.sp_dspark_verify_budget_mode == "adaptive",
                            "DSpARK verification budget mode must be fixed or adaptive");
    if (params.sp_config.sp_dspark_verify_budget_mode == "adaptive") {
        RTP_LLM_CHECK_WITH_INFO(dspark_packed_verify_ && dspark_confidence_mode_ == "bounded"
                                    && dspark_verify_budget_ >= 0,
                                "Adaptive DSpARK budgets require bounded packed verification and a nonnegative "
                                "cold-start budget");
        dspark_adaptive_budget_ =
            std::make_unique<speculative::DSparkAdaptiveBudget>(static_cast<int>(propose_step_), dspark_verify_budget_);
    }

    RTP_LLM_LOG_INFO("[speculative decoding] vocab_size_ = %d, draft_vocab_size_ = %d", vocab_size_, draft_vocab_size_);

    if (is_dflash_) {
        RTP_LLM_CHECK_WITH_INFO(role_type_ == RoleType::PDFUSION && params.parallelism_config.pp_size == 1
                                    && params.parallelism_config.prefill_cp_config.method == CPRotateMethod::DISABLED,
                                "DFlash currently requires a colocated engine, PP=1 and no prefill CP");
        RTP_LLM_CHECK_WITH_INFO(draft_vocab_size_ == vocab_size_ && !params.sp_config.sp_dspark_sample_from_anchor,
                                "DFlash requires the full target vocabulary and samples only mask positions");
    }
    if (is_block_draft_) {
        RTP_LLM_CHECK_WITH_INFO(propose_step_ > 0, "block draft fixed proposal width must be positive");
        RTP_LLM_CHECK_WITH_INFO(
            params.parallelism_config.role_type == role_type_,
            "block draft role mismatch between parallelism config (%d) and PD separation config (%d)",
            static_cast<int>(params.parallelism_config.role_type),
            static_cast<int>(role_type_));
        // DSpARK commit handles both replicated and byte-sharded prefill-CP
        // cache layouts after gathering the rank-local target features.
        // (A fixed-gamma block draft cannot layer-micro-batch; main retired
        // that switch surface entirely, so no guard is needed here.)
        RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_mask_token_id >= 0,
                                "block draft requires sp_dspark_mask_token_id, got %ld",
                                params.sp_config.sp_dspark_mask_token_id);
    }

    // Main renamed dsparkPrefillCPRoleIsValid to speculativePrefillCPRoleIsValid and
    // extended the guard to GLM5; block drafts (DSpark/DFlash) keep the same
    // prefill-only requirement for an enabled prefill-CP split.
    if (is_block_draft_ || params.model_config_.model_type == "glm_5") {
        // Decode/verify blocks are not CP prefill inputs. Reject a split-enabled
        // colocated role before constructing graphs or accepting requests.
        RTP_LLM_CHECK_WITH_INFO(
            speculativePrefillCPRoleIsValid(params.parallelism_config.prefill_cp_config, role_type_),
            "GLM5 MTP/block-draft with an enabled prefill-CP split requires the PREFILL role; "
            "decode workers must use the PREFILL_CP layout-only method");
    }

    enable_detail_log_  = params.profiling_debug_logging_config.enable_detail_log;
    tp_rank_            = params.parallelism_config.tp_rank;
    parallelism_config_ = params.parallelism_config;
    if (is_block_draft_ && parallelism_config_.tp_size > 1) {
        dspark_cache_store_status_ =
            torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }
    RTP_LLM_LOG_INFO("enable_detail_log_ = %d, tp_rank_ = %d", enable_detail_log_, tp_rank_);
    // First instance() call may carry the arg+env resolved engine config; warmup
    // engines and DSpARK commit-only PREFILL workers skip publishing metadata.
    auto& recorder = ExecutionRecorder::instance(&params.profiling_debug_logging_config);
    // Defensively clamp values arriving outside the arg parser (direct C++
    // construction or older pickles use the config default).
    record_decode_sample_rate_ = std::clamp(params.profiling_debug_logging_config.record_decode_sample_rate, 0.0, 1.0);
    if (!warm_up_ && !dspark_prefill_commit_only_ && recorder.needsConfiguration()) {
        ExecutionRecorder::Json metadata{{"tp_size", parallelism_config_.tp_size},
                                         {"dp_size", parallelism_config_.dp_size},
                                         {"world_size", parallelism_config_.world_size},
                                         {"num_layers", params.model_config_.num_layers},
                                         {"vocab_size", params.model_config_.vocab_size},
                                         {"max_seq_len", params.model_config_.max_seq_len},
                                         {"model_config", params.model_config_.to_string()},
                                         {"record_decode_sample_rate", record_decode_sample_rate_},
                                         {"decode_filter_policy", std::string("sp_verify_step_sampling")},
                                         {"scope", std::string("mtp_executor")},
                                         {"sp_type", SpeculativeExecutionConfig::to_string(propose_params->sp_type)},
                                         {"propose_step", propose_step_},
                                         {"is_dspark", is_block_draft_},
                                         {"draft_vocab_size", draft_vocab_size_},
                                         {"model_fingerprint", ExecutionRecorder::JsonValue()}};
        // Cache details are optional metadata; recording also supports executors without a cache manager.
        if (cache_manager_) {
            const auto& cache_config       = cache_manager_->cacheConfig();
            metadata["cache_block_tokens"] = cache_config.seq_size_per_block;
            metadata["cache_groups"]       = cache_config.groupNums();
            metadata["cache_config"]       = cache_config.debugString();
        }
        const bool configured =
            recorder.configure(parallelism_config_.world_rank, parallelism_config_.dp_rank, std::move(metadata));
        if (!configured) {
            RTP_LLM_LOG_WARNING("batch recorder initialization failed; configuration was not published");
        }
    }
    if (params.profiling_debug_logging_config.enable_model_inputs_log) {
        model_inputs_logger_ =
            std::make_shared<ModelInputsLogger>(params.parallelism_config.world_rank,
                                                params.profiling_debug_logging_config.log_file_backup_count,
                                                metrics_reporter_);
    }

    const auto initial_sampler_batch_size =
        (propose_params->gen_num_per_circle + 1)
        * static_cast<size_t>(std::max(1, params.concurrency_config.concurrency_limit));
    // Speculative decoding preallocates the expected fanout, but request-level return sequences or
    // variable beams may still increase sampler rows. Keep the safe dynamic growth path enabled.
    sampler_.reset(new Sampler(SamplerInitParams{initial_sampler_batch_size, false}));

    // Optional per-layer cache buffers from KVCacheManager::allLayerCacheBase().
    std::optional<GroupedCacheLayerLayout> kv_cache_layer_layout = std::nullopt;
    if (cache_manager && cache_manager->cacheConfig().groupNums() > 1) {
        kv_cache_layer_layout = cache_manager->allLayerCacheBase();
    }

    // Cache-backed target and draft geometry comes from their own resolved configs.
    GroupedCacheLayerLayout target_cache_layer_layout;
    GroupedCacheLayerLayout draft_cache_layer_layout;
    if (cache_manager) {
        target_cache_layer_layout = cache_manager->getMainModelGroupedCacheLayerLayout();
        draft_cache_layer_layout  = cache_manager->getMTPModuleGroupedCacheLayerLayout(0);
    }

    GptModelInitParams model_init_params(
        {params.gpt_weights,
         genModelDescription(params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
         cache_manager ? std::make_optional(target_cache_layer_layout) : std::nullopt,
         params.model_id,
         params.parallelism_config,
         params.hw_kernel_config,
         params.profiling_debug_logging_config,
         params.runtime_config,
         params.concurrency_config,
         params.sp_config,
         params.model_config_.max_seq_len,
         params.model_config_.hidden_size,
         cache_manager,
         std::nullopt,
         params.model_config_.hc_mult});
    model_init_params.metrics_reporter               = metrics_reporter_;
    model_init_params.quant_algo                     = params.model_config_.quant_algo;
    model_init_params.eplb_config                    = params.eplb_config;
    target_eplb_enabled_                             = params.eplb_config.enable_eplb();
    model_init_params.hidden_state_capture_layer_ids = selectHiddenStateCaptureLayerIds(
        HiddenStateCaptureModelRole::TARGET, role_type_, warm_up_, params.model_config_.hidden_state_capture_layer_ids);
    model_init_params.hidden_state_capture_dtype = params.model_config_.hidden_state_capture_dtype;
    model_init_params.hidden_state_capture_max_inflight_samples =
        params.model_config_.hidden_state_capture_max_inflight_samples;
    model_init_params.hidden_state_capture_max_inflight_bytes =
        params.model_config_.hidden_state_capture_max_inflight_bytes;
    model_init_params.hidden_state_capture_max_inflight_tokens =
        params.model_config_.hidden_state_capture_max_inflight_tokens;
    model_init_params.hidden_state_capture_max_pending_batches =
        params.model_config_.hidden_state_capture_max_pending_batches;
    model_init_params.hidden_state_capture_poll_interval_ms =
        params.model_config_.hidden_state_capture_poll_interval_ms;
#if USING_CUDA || USING_ROCM
    const size_t max_reserved_step = params.sp_config.speculativeReserveStep();
    if (params.hw_kernel_config.enable_cuda_graph && model_init_params.kv_cache_layer_layout.has_value()) {
        const auto& topology = model_init_params.kv_cache_layer_layout->topology();
        RTP_LLM_CHECK_WITH_INFO(params.model_config_.max_seq_len > 0,
                                "CUDA graph max sequence length must be positive");
        const size_t max_seq_len = static_cast<size_t>(params.model_config_.max_seq_len);
        const size_t real_width =
            CudaGraphRunner::captureKernelBlockTableWidth(topology, max_seq_len, max_reserved_step);
        // MTP prefill uses one fake physical block; idle decode uses
        // 1 + max_new_tokens. Keep the conservative decode bound for target
        // verify because both roles can execute in an MTP round.
        RTP_LLM_CHECK_WITH_INFO(params.sp_config.gen_num_per_cycle >= 0,
                                "CUDA graph speculative cycle count must be non-negative");
        const size_t fake_count = std::max<size_t>(1, size_t{1} + params.sp_config.gen_num_per_cycle);
        const size_t fake_width = CudaGraphRunner::captureKernelBlockTableWidth(topology, fake_count);
        model_init_params.kernel_block_table_width = std::max(real_width, fake_width);
    }
#endif

    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(
            model_init_params, params.py_model, false, true, DSparkModelRole::NONE, true, dspark_prefill_commit_only_));
    }
    if (!warm_up_ && !is_block_draft_ && role_type_ != RoleType::PREFILL && model_
        && model_->supportsDeviceSpeculativeHandoff()) {
        device_speculative_handoff_enabled_ = true;
        if (model_->hasSpeculativeTargetCommitHooks()) {
            if (model_->supportsAsyncSpeculativeTargetVerdict()) {
                target_verdict_runner_.emplace(cuda_graph::graphGetStreamFromPool(false));
            }
            target_commit_runner_.emplace(cuda_graph::graphGetStreamFromPool(true));
        }
        RTP_LLM_LOG_INFO(
            "device speculative handoff enabled: GPU round state, overlapped prepare and async output "
            "(target_commit=%d, async_verdict=%d)",
            static_cast<int>(target_commit_runner_.has_value()),
            static_cast<int>(target_verdict_runner_.has_value()));
    }
    const auto target_execution_status =
        validateSpeculativeTargetExecutionPolicy(speculativeTargetTransactionsEnabled(), target_eplb_enabled_);
    if (!target_execution_status.ok()) {
        RTP_LLM_FAIL("%s", target_execution_status.ToString().c_str());
    }

    // when warmup, cache manager maybe nullptr
    const auto& cache_config = cache_manager ? cache_manager->cacheConfig() : CacheConfig();
    is_linear_attention_model_ =
        cache_config.groupNums() > 0
        && std::any_of(cache_config.topology().groups().begin(),
                       cache_config.topology().groups().end(),
                       [](const GroupBase& group) { return group.policy.group_type == CacheGroupType::LINEAR; });
    v41_async_cache_reservation_ = v41AsyncCacheReservationAllowed(
        params.model_config_.model_type, role_type_, params.parallelism_config.tp_size, is_linear_attention_model_);
    batch_stream_processor_.reset(new MtpBatchStreamProcessor(params.model_config_,
                                                              params.pd_sep_config,
                                                              params.profiling_debug_logging_config,
                                                              cache_config,
                                                              params.sp_config,
                                                              warm_up_,
                                                              isTpRank0() && !warm_up_ ? metrics_reporter_ : nullptr,
                                                              deviceSpeculativeHandoffEnabled()));

    LogitsProcessorFactory::init(params.model_config_,
                                 params.grammar_config,
                                 params.sp_config.tree_decode_config,
                                 params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr);
    cudaProfilerBegin();

    for (auto& mtp_params : *propose_params->mtp_model_params_) {
        auto model_params =
            GptModelInitParams({mtp_params->gpt_weights,
                                Executor::genModelDescription(mtp_params->model_config_,
                                                              mtp_params->parallelism_config,
                                                              mtp_params->eplb_config,
                                                              mtp_params->moe_config),
                                cache_manager ? std::make_optional(draft_cache_layer_layout) : std::nullopt,
                                mtp_params->model_id,
                                mtp_params->parallelism_config,
                                params.hw_kernel_config,
                                params.profiling_debug_logging_config,
                                params.runtime_config,
                                params.concurrency_config,
                                params.sp_config,
                                mtp_params->model_config_.max_seq_len,
                                mtp_params->model_config_.hidden_size,
                                cache_manager,
                                std::make_optional(0),
                                mtp_params->model_config_.hc_mult});
        model_params.metrics_reporter = metrics_reporter_;
        model_params.quant_algo       = mtp_params->model_config_.quant_algo;
        model_params.hidden_state_capture_layer_ids =
            selectHiddenStateCaptureLayerIds(HiddenStateCaptureModelRole::DRAFT,
                                             role_type_,
                                             false,
                                             mtp_params->model_config_.hidden_state_capture_layer_ids);
        model_params.hidden_state_capture_dtype = mtp_params->model_config_.hidden_state_capture_dtype;
#if USING_CUDA || USING_ROCM
        if (params.hw_kernel_config.enable_cuda_graph && model_params.kv_cache_layer_layout.has_value()) {
            const auto& topology = model_params.kv_cache_layer_layout->topology();
            RTP_LLM_CHECK_WITH_INFO(mtp_params->model_config_.max_seq_len > 0,
                                    "draft CUDA graph max sequence length must be positive");
            const size_t max_seq_len = static_cast<size_t>(mtp_params->model_config_.max_seq_len);
            const size_t real_width =
                CudaGraphRunner::captureKernelBlockTableWidth(topology, max_seq_len, max_reserved_step);
            // Draft prefill uses one block; draft decode uses 1 + gamma.
            RTP_LLM_CHECK_WITH_INFO(params.sp_config.gen_num_per_cycle >= 0,
                                    "draft CUDA graph speculative cycle count must be non-negative");
            const size_t fake_count               = std::max<size_t>(1, size_t{1} + params.sp_config.gen_num_per_cycle);
            const size_t fake_width               = CudaGraphRunner::captureKernelBlockTableWidth(topology, fake_count);
            model_params.kernel_block_table_width = std::max(real_width, fake_width);
        }
#endif

        if (!params.py_sp_model.is_none()) {
            RTP_LLM_LOG_INFO("[speculative decoding] using py model");
            const bool enable_cuda_graph = params.hw_kernel_config.enable_cuda_graph;
            // A DSpARK PREFILL worker only seeds the draft feature KV through
            // the ordinary CP-capable prefill path and never runs the
            // fixed-width decode proposal or tail commit. Capturing those
            // graphs there only consumes graph-pool memory and can turn CP-RR
            // startup into an avoidable OOM.
            const bool draft_graph_allowed = dsparkDraftGraphAllowed(is_block_draft_, role_type_);
            // PREFILL descriptors omit every proposal-only tensor, so do not
            // instantiate a PROPOSE wrapper for that graph.
            if (!dspark_prefill_commit_only_) {
                if (is_dspark_) {
                    model_params.eplb_config = mtp_params->eplb_config;
                }
                draft_model_.reset(
                    new PyWrappedModel(model_params,
                                       params.py_sp_model,
                                       false,
                                       false,
                                       is_block_draft_ ? DSparkModelRole::PROPOSE : DSparkModelRole::NONE,
                                       draft_graph_allowed,
                                       false,
                                       /*enable_cache_store=*/true,
                                       mtp_indexer_share_enabled_ ? MtpIndexerRole::REUSE : MtpIndexerRole::NORMAL));
            }
            /** MTP separates prefill/decode graph shapes; DSpARK/DFlash block drafts separate fixed PROPOSE/COMMIT
             * entry points. */
            if (enable_cuda_graph || is_block_draft_) {
                model_params.eplb_config = EPLBConfig{};
                RTP_LLM_LOG_INFO("[speculative decoding] creating draft prefill model");
                // Ordinary MTP captures a prefill graph. DSpARK keeps the same
                // runtime slot but constructs a gamma+1 decode-graph commit wrapper.
                py::object prefill_py_model = params.py_sp_model;
                {
                    py::gil_scoped_acquire gil;
                    if (py::hasattr(prefill_py_model, "clone_for_cuda_graph")) {
                        prefill_py_model = prefill_py_model.attr("clone_for_cuda_graph")();
                    }
                }
                sp_prefill_draft_model_.reset(
                    new PyWrappedModel(model_params,
                                       prefill_py_model,
                                       !is_block_draft_,
                                       false,
                                       is_block_draft_ ? DSparkModelRole::COMMIT : DSparkModelRole::NONE,
                                       draft_graph_allowed,
                                       dspark_prefill_commit_only_,
                                       /*enable_cache_store=*/true,
                                       mtp_indexer_share_enabled_ ? MtpIndexerRole::SEED : MtpIndexerRole::NORMAL));
            }
        }
        if (mtp_indexer_share_enabled_) {
            py::gil_scoped_acquire gil;
            const bool             share_mega = params.moe_config.moe_strategy.rfind("mega_moe", 0) == 0
                                    && params.parallelism_config.ep_size > 1
                                    && params.parallelism_config.world_size > 1;
            py::object seed_py_model =
                share_mega ? params.py_sp_model.attr("clone_for_cuda_graph")(py::arg("share_mega_buf") = true) :
                             params.py_sp_model.attr("clone_for_cuda_graph")();
            seed_decode_draft_model_.reset(new PyWrappedModel(model_params,
                                                              seed_py_model,
                                                              false,
                                                              false,
                                                              DSparkModelRole::NONE,
                                                              true,
                                                              false,
                                                              true,
                                                              MtpIndexerRole::SEED));
        }
        break;  // NOTE: only support one mtp model now
    }
    const auto& draft_weights = propose_params->getEngineInitParams().gpt_weights;
    d2t_map_                  = draft_model_ ? draft_model_->weights_.d2t_map : draft_weights.d2t_map;
    RTP_LLM_CHECK_WITH_INFO(!is_dflash_ || !d2t_map_.defined(), "DFlash does not use a draft-to-target vocabulary map");
    if (is_block_draft_ && !is_dflash_ && !dspark_prefill_commit_only_) {
        dspark_markov_w1_ = draft_weights.dspark_markov_w1;
        dspark_markov_w2_ = draft_weights.dspark_markov_w2;
        RTP_LLM_CHECK_WITH_INFO(dspark_markov_w1_.defined() && dspark_markov_w2_.defined(),
                                "DSpARK requires markov_w1 and markov_w2 weights");
        const int64_t padded_draft_vocab_size = (static_cast<int64_t>(draft_vocab_size_) + 127) / 128 * 128;
        RTP_LLM_CHECK_WITH_INFO(dspark_markov_w1_.is_cuda() && dspark_markov_w2_.is_cuda()
                                    && dspark_markov_w1_.dim() == 2 && dspark_markov_w2_.dim() == 2
                                    && dspark_markov_w1_.size(1) == dspark_markov_w2_.size(1)
                                    && dspark_markov_w1_.size(0) >= static_cast<int64_t>(vocab_size_)
                                    && dspark_markov_w2_.size(0) >= static_cast<int64_t>(draft_vocab_size_)
                                    && dspark_markov_w2_.size(0) <= padded_draft_vocab_size
                                    && dspark_markov_w1_.scalar_type() == dspark_markov_w2_.scalar_type(),
                                "DSpARK Markov weights must be CUDA [target_vocab,rank] and "
                                "[draft_vocab,rank] tensors with matching rank and dtype");
        dspark_markov_w2_ = dspark_markov_w2_.narrow(0, 0, static_cast<int64_t>(draft_vocab_size_));
        if (draft_vocab_size_ != vocab_size_) {
            RTP_LLM_CHECK_WITH_INFO(d2t_map_.defined() && d2t_map_.is_cuda() && d2t_map_.dim() == 1
                                        && d2t_map_.scalar_type() == torch::kInt64
                                        && d2t_map_.numel() == static_cast<int64_t>(draft_vocab_size_),
                                    "reduced-vocabulary DSpARK requires a CUDA int64 d2t map with one entry per "
                                    "draft token");
            const auto d2t_min = d2t_map_.min().item<int64_t>();
            const auto d2t_max = d2t_map_.max().item<int64_t>();
            RTP_LLM_CHECK_WITH_INFO(d2t_min >= 0 && d2t_max < static_cast<int64_t>(vocab_size_),
                                    "DSpARK d2t target ids must be in [0,%zu), got range [%ld,%ld]",
                                    vocab_size_,
                                    d2t_min,
                                    d2t_max);
        }
        if (dspark_confidence_mode_ != "off") {
            dspark_confidence_head_ = draft_weights.dspark_confidence_head;
            const int64_t expected_dim =
                static_cast<int64_t>(params.model_config_.hidden_size) + dspark_markov_w1_.size(1);
            RTP_LLM_CHECK_WITH_INFO(dspark_confidence_head_.defined() && dspark_confidence_head_.is_cuda()
                                        && dspark_confidence_head_.dim() == 2 && dspark_confidence_head_.size(0) == 1
                                        && dspark_confidence_head_.size(1) == expected_dim,
                                    "DeepSeek V4.1 confidence requires weight [1, hidden+markov_rank=%ld]",
                                    expected_dim);
            RTP_LLM_CHECK_WITH_INFO(dspark_confidence_head_.scalar_type() == torch::kBFloat16
                                        || dspark_confidence_head_.scalar_type() == torch::kFloat32,
                                    "DSpARK confidence head weight must be BF16 or FP32");
            dspark_confidence_head_ = dspark_confidence_head_.to(torch::kFloat32).contiguous();
        }
    } else if (dspark_prefill_commit_only_) {
        RTP_LLM_LOG_INFO("[speculative decoding] DSpARK PREFILL commit-only worker: skipping proposal/Markov weights");
    }
    speculative_sampler_.reset(new speculative::SpeculativeSampler(d2t_map_, propose_step_));
#if USING_CUDA
    if (is_dspark_ && draft_model_) {
        if (auto* model = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
            speculative_sampler_->prepareDSparkDraftGraphs(model->proposalLogitsBuffer(),
                                                           dspark_markov_w1_,
                                                           dspark_markov_w2_,
                                                           draft_vocab_size_,
                                                           params.hw_kernel_config.decode_capture_batch_sizes);
            if (model->proposalLogitsBuffer().defined()) {
                auto sizes = params.hw_kernel_config.decode_capture_batch_sizes;
                if (sizes.empty())
                    sizes.push_back(model->proposalLogitsBuffer().size(0) / propose_step_);
                speculative_sampler_->prepareRejectionGraphs(
                    model->proposalLogitsBuffer().device(), vocab_size_, sizes);
            }
        }
    }
#endif
    if (!is_block_draft_) {
        fast_topk_sampler_.reset(new speculative::FastTopKSampler(d2t_map_));
    }

    RTP_LLM_LOG_INFO("[speculative decoding] d2t_map size: %ld", d2t_map_.defined() ? d2t_map_.numel() : 0);
}

void MtpExecutor::collectPrefillMetrics(const StreamGroups&  stream_groups,
                                        MtpMetricsCollector& metrics_collector,
                                        int64_t              schedule_time_us,
                                        int64_t              model_forward_us) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(collect_metrics)");
    auto& executor_collector = metrics_collector.executor_collector;
    auto& tps_collector      = metrics_collector.tps_collector;

    executor_collector.context_batch_size = stream_groups.totalContextBatchSize();
    executor_collector.execute_token_size = stream_groups.modelExecuteTokenSize();
    executor_collector.max_seq_len        = stream_groups.maxSeqLen();

    executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
    executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
    executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;
    executor_collector.model_forward_us += model_forward_us;

    int64_t tps_execute_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
    if (tps_execute_time_us <= 0) {
        tps_execute_time_us = model_forward_us;
    }

    if (metrics_collector.frontend_prefill_step) {
        metrics_collector.frontend_prefill_step->publish(
            {static_cast<int64_t>(stream_groups.contextExecuteTokenSize()),
             static_cast<int64_t>(stream_groups.contextExecuteTokenSizeWithCache()),
             0,
             tps_execute_time_us,
             std::nullopt});
    }
    tps_collector.addTokenSize(stream_groups.contextExecuteTokenSize(),
                               stream_groups.contextExecuteTokenSizeWithCache(),
                               0,
                               stream_groups.modelExecuteTokenSize(),
                               tps_execute_time_us);
    tps_collector.addTokenSizeByPriority(stream_groups.tokenCountsByPriority(), tps_execute_time_us);
}

/*
 * @brief mtp prefill step:
 *
 * +-----------------------------+
 * |     gather model input      |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |    target model forward     |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     target model sample     |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     update model input      |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     draft model forward     |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     draft model sample      |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |  dispatch output to streams |
 * +-----------------------------+
 *
 * @param streams
 * @return absl::Status
 */
absl::Status MtpExecutor::prefillStep(const std::list<GenerateStreamPtr>& streams,
                                      MtpMetricsCollector&                metrics_collector,
                                      int64_t                             schedule_time_us) {
    const int64_t step_start_us        = autil::TimeUtility::currentTimeInMicroSeconds();
    size_t        total_prefix_length  = 0;
    size_t        total_execute_length = 0;
    size_t        total_length         = 0;
    if (at::hasCallbacks()) {
        for (const auto& stream : streams) {
            total_prefix_length += static_cast<size_t>(stream->prefixLength());
            total_execute_length += static_cast<size_t>(stream->contextLength());
            total_length += static_cast<size_t>(stream->seqLength());
        }
    }
    RTP_LLM_PROFILE_SCOPE_DYNAMIC(
        "executor.mtp.prefill_step(prefill_stream_size=%zu,total_prefix_length=%zu,total_execute_length=%zu,"
        "total_length=%zu)",
        streams.size(),
        total_prefix_length,
        total_execute_length,
        total_length);

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    StreamGroups      stream_groups(streams);
    GptModelInputs    model_input;
    GptModelOutputs   model_output;
    SamplerOutput     sampler_output;
    GptModelOutputs   draft_model_output;
    SamplerOutput     draft_sampler_output;
    torch::Tensor     draft_last_hidden_states;
    const bool        cp_enabled = parallelism_config_.prefill_cp_config.is_enabled();
    MtpTargetLogprobs target_logprobs;

    // placeholder for some tensors
    torch::Tensor                      draft_probs;
    torch::Tensor                      draft_token_ids;
    speculative::FastTopKSamplerOutput fast_topk_sampler_output;
    int64_t                            model_forward_us = 0;
    bool                               target_only      = false;
    std::shared_ptr<RecordedBatch>     batch_record;

    // Phase-1 speculative recording: prefill batches only. decodeStep is not
    // wired, so decode steps never allocate a record id regardless of the
    // engine-wide decode sampling ratio.
    auto&      execution_recorder = ExecutionRecorder::instance();
    const bool record_owner = execution_recorder.enabled() && !warm_up_ && !dspark_prefill_commit_only_ && isTpRank0();
    const bool has_request_stream =
        std::any_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) { return !s->isFakeStream(); });
    const int64_t record_id = shouldRecordBatch(record_owner, has_request_stream, stream_groups.totalModelBatchSize()) ?
                                  execution_recorder.nextId() :
                                  0;

    // Root can announce an empty prefill with just the existing TP header.
    // Peers still gather their local cache topology for a possible real root batch.
    if (!streams.empty() || !isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(gather_model_input)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status =
            batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_, record_id != 0);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input                              = std::move(model_input_status.value());
        model_input.record_execution_id          = record_id;
        executor_collector.gather_model_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    // Early exits (skip_run, target-only alignment) leave null TTFT rows: the
    // RecordedBatch destructor still submits, matching NormalExecutor. A
    // snapshot anomaly must degrade recording only, never the serving step.
    try {
        batch_record = record_id ? recordBatchInputs(model_input, stream_groups) : nullptr;
    } catch (const std::exception& e) {
        execution_recorder.reportSnapshotError(e.what());
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(tp_sync_input)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run  = streams.empty();
        tpSyncModelInputs(model_input, parallelism_config_);
        target_only = model_input.skip_lm_head;
        if (model_input.skip_run) {
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    RETURN_IF_STATUS_ERROR(waitPendingTargetCommitAndVerdict());
    PrefillProgressScope prefill_progress(role_type_ == RoleType::PREFILL && !warm_up_
                                          && PrefillProgressScope::enabled() && hasRealPdPrefillRequest(model_input));
    beginProfiledWork();
    metrics_collector.not_skip = true;

    // A real prefill can replace the speculative decode preparation. Empty
    // prefill polling above deliberately leaves it available for decode.
    if (draft_model_) {
        draft_model_->discardPreparedAttentionInputs();
    }

    // Every successful prefill exit, including target-only requests, must
    // reserve its final frame before publishing the completed engine sample.
    auto collect_prefill_metrics = [&] {
        metrics_collector.frontend_prefill_step = std::make_unique<FrontendMetricsStep<GenerateStreamPtr>>(
            stream_groups.allStreams(),
            isKmonMetricReportingEnabled() && isTpRank0() && !warm_up_ && !model_input.is_fake_stream);
        if (isKmonMetricReportingEnabled()
            && (metrics_reporter_ || !metrics_collector.frontend_prefill_step->empty())) {
            collectPrefillMetrics(stream_groups, metrics_collector, schedule_time_us, model_forward_us);
        }
    };
    auto dispatch_prefill_only = [&] {
        auto result = absl::OkStatus();
        if (isTpRank0()) {
            if (batch_record) {
                batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
            }
            reportHiddenStateCaptureError(streams, model_output.hidden_state_capture_error);
            result = batch_stream_processor_->dispatchPrefillOnly(stream_groups);
        }
        metrics_collector.frontend_prefill_step.reset();
        return result;
    };

    mtp::DSparkCacheStoreDrainGuard cache_store_drain_guard{is_block_draft_ && !model_input.warmup
                                                                && model_input.pd_separation,
                                                            model_.get(),
                                                            sp_prefill_draft_model_.get()};

    // release model input before forward
    releaseAllModelBuffers();

    // CP mutates the target input to a rank-local layout. Preserve the full
    // input so rank-local optional fields do not survive into the draft pass.
    GptModelInputs global_model_input{};
    if (cp_enabled) {
        global_model_input = model_input;
    }
    if (cp_enabled && isTpRank0()) {
        global_model_input.combo_tokens  = snapshotMutableHostInput(model_input.combo_tokens, buffer_holder_);
        global_model_input.input_lengths = snapshotMutableHostInput(model_input.input_lengths, buffer_holder_);
    }

    // target model prefill
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_forward)");
        maybePrintModelInput(model_input, "prefill target model");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        if (telemetry::TelemetryRuntime::isActive()) {
            const auto forward_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
            for (const auto& stream : streams) {
                if (stream->isContextStream()) {
                    stream->recordPrefillForwardTime(forward_time_us);
                }
            }
        }
        model_output = std::move(forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET));
        mtp::maybeOverrideLastHiddenWithMtpBuffer(
            model_output, *model_, cp_enabled ? -1 : model_input.combo_tokens.numel());
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (target_only && !is_block_draft_ && canEarlyReturnTargetOnlyPrefill(parallelism_config_.dp_size)) {
        collect_prefill_metrics();
        PrefillProgressScope::mark(PrefillPhase::GPU_WAIT);
        cudaSyncAndCheck();
        PrefillProgressScope::mark(PrefillPhase::GPU_DONE);
        releaseAllModelBuffers();
        return dispatch_prefill_only();
    }

    // Prepare the draft prefill input on each TP root. Target-only MTP uses a
    // dummy sampled token solely to preserve the ordinary shifted draft shape;
    // DSpARK keeps its commit-only prompt geometry and never consumes it.
    if (isTpRank0()) {
        bool update_draft_input = target_only && !is_block_draft_;
        if (target_only) {
            if (!is_block_draft_) {
                const auto batch_size = model_input.input_lengths.size(0);
                sampler_output.token_ids =
                    torch::zeros({batch_size, 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
            }
        } else {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_sample)");
            if (!model_input.is_fake_stream) {
                if (stream_groups.needReturnLogProbs()) {
                    auto rows = collectMtpPrefillLogprobRows(stream_groups, 1, model_output.logits.size(0));
                    if (!rows.empty()) {
                        target_logprobs = computeMtpTargetLogprobs(model_output.logits,
                                                                   maxMtpActiveContentTopLogprobs(stream_groups),
                                                                   static_cast<int64_t>(vocab_size_),
                                                                   rows);
                    }
                }
                CHECK_AND_RETURN_REF(
                    sampler_input,
                    batch_stream_processor_->gatherSamplerInput(stream_groups, model_input, model_output));
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output = std::move(sampler_->forward(sampler_input));
                if (target_logprobs.defined()) {
                    finalizeMtpTargetLogprobs(target_logprobs,
                                              sampler_output.token_ids.select(1, sampler_output.token_ids.size(1) - 1));
                }
                update_draft_input = !is_block_draft_;
            }
        }

        // Restore all fields, including optional CP buffers, before shifting
        // the draft input and republishing the global view to every TP rank.
        if (cp_enabled) {
            model_input = std::move(global_model_input);
        }
        if (!is_block_draft_ && model_input.is_fake_stream && !target_only) {
            model_input.last_hidden_states = model_output.all_hidden_states;
        }
        if (update_draft_input) {
            batch_stream_processor_->updatePrefillPostDraftModelInput(
                stream_groups, model_input, model_output, sampler_output, buffer_holder_);
        }
    }

    if (cp_enabled && !isTpRank0()) {
        model_input = std::move(global_model_input);
    }

    // draft model prefill
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_forward)");
        // CP and DSpARK target hidden states are rank-local. Do not broadcast
        // rank 0's copy; after syncing the remaining inputs, every rank binds
        // the normalized output produced by its own target forward.
        if (cp_enabled || is_block_draft_) {
            model_input.last_hidden_states = torch::Tensor();
        }
        // Hidden-state capture belongs to the target prefill only. Clear it
        // before the existing sync republishes the draft input to all TP ranks.
        model_input.capture_hidden_states = false;
        tpSyncModelInputs(model_input, parallelism_config_);
        maybePrintModelInput(model_input, "prefill post draft model");
        int64_t     start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
        mtp::applyCacheStrideToModelInput(model_input, mtp_cache_cfg);
        if (cp_enabled || is_block_draft_) {
            model_input.last_hidden_states = model_output.all_hidden_states;
        }
        if (is_block_draft_) {
            batch_stream_processor_->validatePrefillDSparkCommitInput(model_input);
            // Seeding = commit only: prompt-suffix feature rows into the
            // draft feature KV (the call keeps the target's own
            // incremental-prefill geometry; output intentionally unused).
            // Proposals are produced exclusively at the decode round head and
            // are not persisted in stream or PD state.
            RTP_LLM_CHECK_WITH_INFO(sp_prefill_draft_model_ != nullptr,
                                    "DSpARK prefill requires a draft prefill model");
            (void)forwardModel(sp_prefill_draft_model_.get(), model_input, ModelInputsModelRole::DRAFT_PREFILL);
            draft_model_output = GptModelOutputs();
        } else {
            draft_model_output = std::move(forwardModel(draft_model_.get(), model_input, ModelInputsModelRole::DRAFT));
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    const bool dspark_cache_store_ok = finishDSparkPrefillCachePublication(model_input, streams);
    cache_store_drain_guard.disarm();
    if (!dspark_cache_store_ok) {
        PrefillProgressScope::mark(PrefillPhase::GPU_WAIT);
        cudaSyncAndCheck();
        PrefillProgressScope::mark(PrefillPhase::GPU_DONE);
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    if (cache_manager_ && model_input.pd_separation && !model_input.warmup && !model_input.is_fake_stream
        && !model_input.skip_lm_head) {
        cache_manager_->finishP2PPublication(model_input.p2p_final_prefill,
                                             model_input.request_pd_separation,
                                             model_input.request_id,
                                             model_input.request_deadline_ms,
                                             model_input.p2p_deadline_clock_offset_ms);
    }

    if (target_only) {
        collect_prefill_metrics();
        PrefillProgressScope::mark(PrefillPhase::GPU_WAIT);
        cudaSyncAndCheck();
        PrefillProgressScope::mark(PrefillPhase::GPU_DONE);
        releaseAllModelBuffers();
        return dispatch_prefill_only();
    }

    if (warm_up_ || !isTpRank0() || streams.size() == 0 || model_input.is_fake_stream) {
        PrefillProgressScope::mark(PrefillPhase::GPU_WAIT);
        if (warm_up_) {
            cudaSyncAndCheck();
            PrefillProgressScope::mark(PrefillPhase::GPU_DONE);
        } else {
            fenceModelBufferRelease();
            PrefillProgressScope::mark(PrefillPhase::TAIL);
        }
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    if (cp_enabled && !is_block_draft_) {
        draft_last_hidden_states = draft_model_->getMtpLastHiddenStates(stream_groups.totalSamplerBatchSizeOut());
        RTP_LLM_CHECK_WITH_INFO(draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0,
                                "CP MTP draft last-hidden buffer must contain per-request rows");
    } else if (!is_block_draft_) {
        mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_model_output, *draft_model_);
    }

    // draft model sample
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_sample)");
        if (is_block_draft_) {
            // Seeding is commit-only: there is no proposal to sample. The
            // decode worker produces the first proposal at its round head.
        } else {
            fast_topk_sampler_output       = fast_topk_sampler_->forward(draft_model_output.logits);
            draft_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
            draft_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
        }
    }

    // Use the exact timing sample recorded by the engine TPS collector.
    collect_prefill_metrics();

    // dispatch
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dispatch_output)");
        if (batch_record) {
            batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
        }
        auto result = batch_stream_processor_->dispatchPrefill(
            stream_groups,
            {std::move(model_output), std::move(sampler_output), std::move(batch_record)},
            {std::move(draft_model_output), std::move(draft_sampler_output)},
            draft_last_hidden_states,
            target_logprobs);
        RTP_LLM_LOG_DEBUG("dispatch done");
        metrics_collector.frontend_prefill_step.reset();

        releaseAllModelBuffers();

        return result;
    }
}

/*
+-------------------------------+
|       gather model input      |
+-------------------------------+
        |
        v
+-------------------------------+
|     draft model forward       |<------------------+
+-------------------------------+                   |
        |                                           |
        v                              +------------------------+
+-------------------------------+      |    update model input  |
|     draft model sample        |      +------------------------+
+-------------------------------+                   |
        |                                           |
        |                                           |
        +---[if steps < propose_step-1] ------------+
        |
        |
        v
+-------------------------------+
|     update model input        |
+-------------------------------+
        |
        v
+-------------------------------+
|    target model forward       |
+-------------------------------+
        |
        v
+-------------------------------+
|     target model sample       |
+-------------------------------+
        |
        v
+-------------------------------+
|      rejection sample         |
+-------------------------------+
        |
        v
+-------------------------------+
|     update model input        |
+-------------------------------+
        |
        v
+-------------------------------+
|     draft model forward       |
+-------------------------------+
        |
        v
+-------------------------------+
|      draft model sample       |
+-------------------------------+
        |
        v
+-------------------------------+
|   dispatch output to streams  |
+-------------------------------+
*/

std::shared_ptr<RecordedBatch> MtpExecutor::buildSpVerifyRecord(int64_t record_id, const StreamGroups& groups) const {
    auto& recorder = ExecutionRecorder::instance();
    using Json     = ExecutionRecorder::Json;
    // One row per request slot in updateStreams slice order (decode streams
    // first, then context streams) so dispatch-side timing slices stay in
    // bounds. Verify rows carry the engine-level verify width as q_len: the
    // draft proposal loop stays invisible to replay, which only needs
    // (kv_len, q_len, accept_len) to rebuild sequence advancement. Context
    // streams riding a decode step (PD fusion) record immutable fields only;
    // their slot lengths are unknown (omitted, not zero).
    std::vector<Json> rows;
    auto              append = [&](const auto& streams, const char* phase, bool sp_verify) {
        for (const auto& stream : streams) {
            const auto request = stream->recordedRequest();
            // StreamGroups already validates one non-beam sequence for an active
            // MTP cache snapshot. Avoid reading worker-owned token history via
            // currentBatchSize() while the previous bookkeeping may still run.
            const auto batch_size = stream->hasMtpCacheSnapshot() ? 1 : stream->currentBatchSize();
            for (int i = 0; i < batch_size; ++i) {
                Json row{{"phase", std::string(phase)}};
                if (sp_verify)
                    row["q_len"] = propose_step_ + 1;
                else {
                    row["input_len"] = stream->inputLength();
                    row["reuse_len"] = stream->initialReuseLength();
                }
                if (request)
                    row["request_id"] = "r" + std::to_string(request->id());
                if (i != 0)
                    row["sequence_id"] = i;
                if (stream->isFakeStream())
                    row["is_fake"] = true;
                rows.push_back(std::move(row));
            }
        }
    };
    append(groups.decodeStreams(), "sp_verify", true);
    append(groups.contextStreams(), "prefill", false);
    // JSON numbers lose int64 precision in JavaScript and other double-based consumers.
    Json record{{"schema_version", 1}, {"owner_id", recorder.owner()}, {"exec_id", std::to_string(record_id)}};
    return std::make_shared<RecordedBatch>(recorder, std::move(record), std::move(rows));
}

absl::Status MtpExecutor::decodeStep(const std::list<GenerateStreamPtr>& streams,
                                     MtpMetricsCollector&                metrics_collector) {
    std::shared_ptr<MtpTargetLogprobs> early_target_logprobs_finalize_state;
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.decode_step(decode_stream_size=%zu)", streams.size());
    auto reuse_local_inputs       = std::exchange(next_decode_inputs_, {});
    auto previous_published_batch = std::exchange(published_decode_batch_, {});
    struct DraftPreparationGuard {
        ModelBase* model;
        bool       keep = false;
        ~DraftPreparationGuard() {
            if (model && !keep) {
                model->discardPreparedAttentionInputs();
            }
        }
    } draft_preparation_guard{draft_model_.get()};

    const int64_t                   step_start_us      = autil::TimeUtility::currentTimeInMicroSeconds();
    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    GptModelOutputs draft_prefill_model_output;

    SamplerOutput                         draft_sampler_output;
    speculative::SpeculativeSamplerOutput speculative_sampler_output;
    MtpTargetLogprobs                     target_logprobs;

    torch::Tensor draft_token_ids_t;
    std::vector<GenerateStream::LinearReplayRound> replay_rounds;
    torch::Event                                   accept_len_ready_event = cuda_graph::makeGraphEvent();
    auto    spec_logits_result = std::make_shared<SpecLogitsVerifyRunner::LaunchResult>();
    int64_t model_forward_us   = 0;

    // Stream-async events are recorded on the main stream as soon as tensors
    // become valid. The sampler owns its host-transfer event; draft_event also
    // covers the immutable continuation hidden rows and block-draft/writeback KV writes.
    std::shared_ptr<torch::Event> draft_event;
    std::shared_ptr<torch::Event> rejection_event;
    bool                          prev_bookkeeping_synced_for_spec_logits = false;
    bool                          spec_logits_async_launched              = false;
    bool                          spec_logits_processor_present           = false;

    // StreamGroups snapshots scheduling metadata. Wait for any mutable
    // bookkeeping/KV-swap state that has not yet reached a safe snapshot.
    waitPreviousBookkeepingBeforeStreamPreparation(streams);
    if (useStreamAsync() && deviceSpeculativeHandoffEnabled() && useDeviceInput() && is_linear_attention_model_) {
        const auto snapshot_count = std::count_if(
            streams.begin(), streams.end(), [](const auto& stream) { return stream->hasMtpCacheSnapshot(); });
        if (snapshot_count > 0 && static_cast<size_t>(snapshot_count) != streams.size()) {
            // Admission and allocation can invalidate only part of a batch.
            // Re-gather the whole batch from committed host state at that
            // boundary; never combine shape-only sentinel rows with real rows.
            spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
            for (const auto& stream : streams) {
                stream->clearMtpCacheSnapshot(/*retain_batch=*/true);
            }
        }
    }
    StreamGroups stream_groups(streams);
    // Phase-2 speculative recording: one record per decode step. The row
    // builder runs on this thread before the gather. The bookkeeping wait is
    // conditional: with a usable snapshot, the previous host update may still
    // be running, so the builder follows StreamGroups' snapshot batch-size rule.
    // decodeStep is always a decode batch, so the
    // Bresenham sampling gate applies to every structurally recordable step;
    // sampleDecodeStep() sits last in the short-circuit chain so warmup,
    // commit-only or non-tp0 executors never spend credit. Early-exit paths
    // below still submit: batch_record destructs at scope exit with null
    // timing fields (omitted means unknown).
    auto&      execution_recorder = ExecutionRecorder::instance();
    const bool record_owner = execution_recorder.enabled() && !warm_up_ && !dspark_prefill_commit_only_ && isTpRank0();
    const bool has_request_stream =
        std::any_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) { return !s->isFakeStream(); });
    const int64_t record_id =
        shouldRecordBatch(record_owner, has_request_stream, stream_groups.totalModelBatchSize()) && sampleDecodeStep() ?
            execution_recorder.nextId() :
            0;
    std::shared_ptr<RecordedBatch> batch_record;
    try {
        batch_record = record_id ? buildSpVerifyRecord(record_id, stream_groups) : nullptr;
    } catch (const std::exception& e) {
        execution_recorder.reportSnapshotError(e.what());
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(gather_model_input)");
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status = batch_stream_processor_->gatherDecodeModelInput(stream_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input = std::move(model_input_status.value());
        executor_collector.gather_model_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    torch::Tensor                 engram_anchor_windows = model_input.engram_token_windows;
    std::optional<GptModelInputs> draft_input_template;
    const auto                    continuation         = MtpBatchStreamProcessor::inspectPublishedDecodeBatch(stream_groups);
    const auto&                   continuation_batch   = continuation.batch;
    const bool                    refresh_reused_cache =
        continuation_batch && (!continuation.has_cache_snapshot || continuation_batch->peer_cache_table_refresh_needed);
    if (isTpRank0() && (!previous_published_batch || continuation_batch != previous_published_batch)) {
        // Admission, completion and reordered requests take the full input
        // path. Cache-only changes refresh the tables of the same continuation.
        reuse_local_inputs = {};
    }

    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_input_rank0)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // Only rank 0 owns real streams. Publish the empty-step decision through
        // tpSyncModelInputs so every TP rank enters and leaves the same collective.
        model_input.skip_run = shouldSkipEmptyDecode(streams.empty());
        if (model_input.skip_run) {
            tpSyncModelInputs(model_input, parallelism_config_);
            return waitPendingTargetCommitAndVerdict();
        }
        executor_collector.tp_sync_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    metrics_collector.not_skip = true;

    // TODO(yinzhi): consider beam search & lora

    // Transactional target side state cannot share the decode path with EPLB;
    // validate before any rank starts forward work.
    const auto target_execution_status =
        validateSpeculativeTargetExecutionPolicy(speculativeTargetTransactionsEnabled(), target_eplb_enabled_);
    if (!target_execution_status.ok()) {
        (void)waitPendingTargetCommitAndVerdict();
        return target_execution_status;
    }

    DSparkRoundState         dspark_round_state;
    DSparkPackedTargetLayout packed_target_layout;
    DSparkVerifyPlan         dspark_verify_plan;
    size_t                   batch_size = 0;
    SpeculativeRoundGuard    target_commit_guard(model_.get(),
                                              target_verify_prepare_runner_,
                                              target_verify_prepare_forked_,
                                              draft_prefill_prepare_runner_,
                                              draft_prefill_prepare_forked_);

    if (is_block_draft_) {
        // Proposal and target verification are two model phases with different
        // token widths and cache roles. Keep the target gather output intact;
        // both inputs are derived from one immutable round state on rank 0.
        // TP broadcasts numeric cache payloads, while group identities stay
        // rank-local. Preserve each rank's gathered tags for the proposal too.
        GptModelInputs proposal_input = model_input;
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_proposal_and_tp_sync)");
            if (isTpRank0()) {
                dspark_round_state =
                    batch_stream_processor_->buildDSparkRoundState(stream_groups, model_input, buffer_holder_);
                batch_stream_processor_->prepareDSparkProposeModelInput(
                    dspark_round_state, proposal_input, buffer_holder_);
                ensureModelInputsOnCuda(proposal_input, "decode.prepare_dspark_proposal");
            }
            tpSyncModelInputs(proposal_input, parallelism_config_);
            if (proposal_input.skip_run) {
                return waitPendingTargetCommitAndVerdict();
            }
            beginProfiledWork();
            ensureModelInputsOnCuda(proposal_input, "decode.dspark_proposal_after_tp_sync");
        }
        batch_size = proposal_input.input_lengths.size(0);

        // Release previous-round staging, then overlap target metadata
        // preparation with the proposal graph. The prepare path expands the
        // synchronized proposal position bases to target-verify width locally.
        releaseAllModelBuffers();
        // Packed lengths are produced by this round's proposal. Preparing
        // fixed-width metadata before they exist would bind the wrong request
        // boundaries into both eager attention and graph replay.
        if (!dspark_packed_verify_) {
            launchTargetVerifyPrepareAsync(proposal_input, batch_size);
        }
        dspark_verify_plan = runDSparkProposal(
            proposal_input, stream_groups, dspark_round_state, draft_sampler_output, model_forward_us);

        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_target_and_tp_sync)");
            if (isTpRank0()) {
                if (dspark_packed_verify_ && dspark_verify_plan.draft_budget >= 0
                    && !draft_sampler_output.valid_draft_lengths.defined()) {
                    packed_target_layout =
                        prepareDSparkBoundedTargetVerifyModelInput(propose_step_,
                                                                   dspark_round_state,
                                                                   model_input,
                                                                   draft_sampler_output.token_ids,
                                                                   draft_sampler_output.confidence_rates,
                                                                   dspark_verify_plan.stable_order,
                                                                   dspark_verify_plan.draft_budget,
                                                                   buffer_holder_,
                                                                   draft_sampler_output.valid_draft_lengths,
                                                                   &draft_sampler_output.token_ids,
                                                                   dspark_verify_plan.capacity.has_value());
                } else if (dspark_packed_verify_ && draft_sampler_output.valid_draft_lengths.defined()) {
                    packed_target_layout =
                        prepareDSparkPackedTargetVerifyModelInput(propose_step_,
                                                                  dspark_round_state,
                                                                  model_input,
                                                                  draft_sampler_output.token_ids,
                                                                  draft_sampler_output.valid_draft_lengths,
                                                                  dspark_verify_plan.draft_budget,
                                                                  buffer_holder_,
                                                                  &draft_sampler_output.token_ids,
                                                                  dspark_verify_plan.capacity.has_value());
                } else {
                    prepareDSparkTargetVerifyModelInput(propose_step_,
                                                        dspark_round_state,
                                                        model_input,
                                                        draft_sampler_output.token_ids,
                                                        buffer_holder_,
                                                        &draft_sampler_output.token_ids);
                }
                model_input.is_packed_target_verify = packed_target_layout.packed_to_dense.defined();
                if (dspark_verify_plan.capacity) {
                    RTP_LLM_CHECK_WITH_INFO(
                        model_input.is_packed_target_verify
                            && model_input.input_lengths.numel() == dspark_verify_plan.capacity->real_batch
                            && model_input.combo_tokens.numel() == dspark_verify_plan.capacity->query_rows,
                        "DSpARK real target rows must match the plan frozen before proposal");
                }
                // Logits processors and rejection sampling retain the physical
                // gamma stride. Only the model/feature-commit rows are packed.
                draft_token_ids_t = packed_target_layout.dense_tokens.defined() ?
                                        packed_target_layout.dense_tokens :
                                        model_input.combo_tokens.reshape({static_cast<int64_t>(batch_size),
                                                                          static_cast<int64_t>(propose_step_ + 1)});
                ensureModelInputsOnCuda(model_input, "decode.prepare_dspark_target_verify");
            }
            mtp::applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
            tpSyncModelInputs(model_input, parallelism_config_);
            ensureModelInputsOnCuda(model_input, "decode.dspark_target_verify_after_tp_sync");
        }
        if (dspark_packed_verify_) {
            // The proposal has now fixed the live request lengths. Preserve
            // that immutable geometry while preparing on the auxiliary stream.
            launchTargetVerifyPrepareAsync(model_input, batch_size, /*geometry_ready=*/true);
        }
    } else {
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_decode_input_and_tp_sync)");
            model_input.is_target_verify    = false;
            model_input.lm_head_argmax_only = false;
            if (isTpRank0()) {
                if (propose_step_ == 1) {
                    batch_stream_processor_->prepareOneStepSpecDecodeModelInput(
                        stream_groups, model_input, buffer_holder_);
                    if (model_input.engram_token_windows.defined() && stream_groups.size() > 0) {
                        engram_anchor_windows =
                            toCudaInt32WithHostHold(model_input.engram_token_windows, buffer_holder_);
                        auto verify_tokens =
                            toCudaInt32WithHostHold(model_input.combo_tokens, buffer_holder_)
                                .reshape({static_cast<int64_t>(stream_groups.size()), 2});
                        model_input.engram_token_windows =
                            mtp::makeEngramVerifyWindows(engram_anchor_windows, verify_tokens);
                    }
                } else {
                    batch_stream_processor_->prepareDecodeDraftModelInput(stream_groups, model_input, buffer_holder_);
                }
                if (cache_manager_ && cache_manager_->cacheConfig().linear_replay.enabled()) {
                    if (!reuse_local_inputs
                        || !prepareContinuedLinearReplayRounds(
                            stream_groups, continuation_batch, model_input, replay_rounds)) {
                        reuse_local_inputs = {};
                        replay_rounds.clear();
                        RETURN_IF_STATUS_ERROR(batch_stream_processor_->gatherLinearReplayInputs(
                            stream_groups, cache_manager_->cacheConfig(), model_input, buffer_holder_, replay_rounds));
                    }
                }
                if (!refresh_reused_cache) {
                    ensureModelInputsOnCuda(model_input, "decode.prepare_decode_input");
                }
#if USING_CUDA
                model_input.lm_head_argmax_only =
                    model_ && model_->supportsFastGreedyMtpSampling() && !warm_up_ && !model_input.is_fake_stream
                    && !streams.empty() && !hasSpecLogitsProcessor(streams)
                    && !stream_groups.needReturnLogProbs()
                    && std::all_of(streams.begin(), streams.end(), [](const auto& s) {
                           const auto& cfg         = *s->generateConfig();
                           const bool  greedy_top1 = !cfg.do_sample || (cfg.top_k == 1 && cfg.temperature > 0.0f);
                           return greedy_top1 && cfg.repetition_penalty == 1.0f && cfg.presence_penalty == 0.0f
                                  && cfg.frequency_penalty == 0.0f && cfg.no_repeat_ngram_size.value_or(0) == 0
                                  && cfg.return_all_probs == ReturnAllProbsMode::NONE && !cfg.return_logprobs
                                  && s->getReturnAllProbs() != ReturnAllProbsMode::ORIGINAL && !s->returnLogits()
                                  && !s->calculateLoss() && !s->calculateSoftmaxProbs() && !s->returnCumLogProbs()
                                  && !s->hasNumBeams() && s->maxBatchSize() == 1;
                       });
#endif
            }
            bool                                       resumed = false;
            std::function<void(GptModelInputs&, bool)> resume;
            if (reuse_local_inputs) {
                resume = [&](GptModelInputs& inputs, bool reuse_cache_tables) {
                    reuse_local_inputs(inputs, reuse_cache_tables);
                    resumed = true;
                };
            }
            tpSyncModelInputs(model_input, parallelism_config_, resume, refresh_reused_cache);
            if (!resumed) {
                draft_model_->discardPreparedAttentionInputs();
            }
            if (model_input.skip_run) {
                return waitPendingTargetCommitAndVerdict();
            }
            beginProfiledWork();
            ensureModelInputsOnCuda(model_input, "decode.after_tp_sync");
            if (resumed && model_input.linear_replay && cache_manager_
                && cache_manager_->cacheConfig().linear_replay.enabled()) {
                refreshLinearReplayActiveBlocks(*model_input.linear_replay, model_input.kv_cache_kernel_block_id);
            }
            if (resumed && sp_prefill_draft_model_ && (refresh_reused_cache || !isTpRank0())) {
                mtp::applyCacheStrideToModelInput(model_input, cache_manager_->getMTPModuleCacheConfig(0));
                draft_model_->updateKVCacheKernelBlockId(model_input);
            }
            if (propose_step_ > 1) {
                engram_anchor_windows = model_input.engram_token_windows;
                draft_input_template  = model_input;
            }
        }
        batch_size = model_input.input_lengths.size(0);

        releaseAllModelBuffers();
        auto verify_geometry = launchTargetVerifyPrepareAsync(model_input, batch_size);
        if (propose_step_ > 1) {
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode start");
            draftModelDecode(model_input,
                             stream_groups,
                             draft_token_ids_t,
                             model_forward_us,
                             verify_geometry ? &*verify_geometry : nullptr);
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode end");
            if (engram_anchor_windows.defined() && batch_size > 0) {
                auto anchor_cuda = toCudaInt32WithHostHold(engram_anchor_windows, buffer_holder_);
                auto verify_tokens =
                    toCudaInt32WithHostHold(model_input.combo_tokens, buffer_holder_)
                        .reshape({static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)});
                model_input.engram_token_windows = mtp::makeEngramVerifyWindows(anchor_cuda, verify_tokens);
            }
        }
    }

    // Draft reads its own pools. The next target phase (including its CPU
    // status collectives) must wait for the previous target transaction.
    RETURN_IF_STATUS_ERROR(waitPendingTargetCommit());

    const uint64_t writeback_step = cache_manager_ ? cache_manager_->beginWritebackStep() : 0;
    spec_logits_processor_present =
        isTpRank0() && !warm_up_ && !model_input.is_fake_stream && hasSpecLogitsProcessor(streams);

    auto&      sp_metrics        = metrics_collector.sp_engine_collector;
    const bool measure_main_wait = useStreamAsync() && isTpRank0() && !model_input.is_fake_stream;
    if (measure_main_wait) {
        sp_metrics.main_thread_wait_bookkeeping_us = 0;
        sp_metrics.main_thread_wait_spec_verify_us = 0;
    }
    // These joins run on normal_engine_loop. Measure only its remaining host
    // wait, not the worker's full task duration or CUDA stream completion.
    auto sync_previous_bookkeeping = [&] {
        const auto start = std::chrono::steady_clock::now();
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        if (measure_main_wait) {
            sp_metrics.main_thread_wait_bookkeeping_us +=
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
        }
    };

    auto draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());

    auto launch_spec_logits_verify_async = [&](torch::Tensor                 draft_tokens,
                                               std::shared_ptr<torch::Event> tokens_ready_event) {
        if (useStreamAsync() && useDropBroadSync()) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
            sync_previous_bookkeeping();
            stream_groups                           = StreamGroups(streams);
            prev_bookkeeping_synced_for_spec_logits = true;
        }

        auto spec_streams = streams;
        spec_logits_verify_async_runner_.launch([this,
                                                 spec_streams       = std::move(spec_streams),
                                                 draft_tokens       = std::move(draft_tokens),
                                                 tokens_ready_event = std::move(tokens_ready_event),
                                                 spec_logits_result]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_async_worker)");
            try {
                *spec_logits_result =
                    buildSpecLogitsVerifyInline(spec_streams, draft_tokens, std::move(tokens_ready_event));
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("spec logits async worker failed: %s", e.what());
                throw;
            } catch (...) {
                RTP_LLM_LOG_ERROR("spec logits async worker failed with unknown exception");
                throw;
            }
        });
        spec_logits_async_launched = true;
    };

    // Record readiness of the verify geometry BEFORE target verify forward, then
    // launch draft-prefill prepare right AFTER target verify submission. This
    // avoids CUDA driver lock contention between the background prepare worker
    // and target verify's cudaGraphLaunch while still overlapping draft-prefill
    // preparation with target verify GPU execution (and without waiting for
    // target verify kernels to finish).
    std::shared_ptr<torch::Event> pre_target_draft_prepare_event;
    if (useAsyncPrepare() || (deviceSpeculativeHandoffEnabled() && (useStreamAsync() || useAsyncDeviceState()))) {
        pre_target_draft_prepare_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        pre_target_draft_prepare_event->record(cuda_graph::graphGetCurrentStream());
    }
    target_commit_guard.arm();

    {
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    run_target_forward = [&]() -> absl::Status {
            if (speculativeTargetTransactionsEnabled()) {
                std::string target_forward_error;
                try {
                    model_output = runTargetVerifyForward(model_input, stream_groups);
                } catch (const std::exception& e) {
                    target_forward_error = std::string("target verify forward threw: ") + e.what();
                } catch (...) {
                    target_forward_error = "target verify forward threw an unknown exception";
                }
                if (!target_forward_error.empty()) {
                    // A rank-local exception may have escaped while another TP
                    // rank is still inside a model collective. Do not attempt a
                    // second collective here: abort local tentative state and
                    // fail-stop TP jobs so a partial forward cannot continue.
                    recordLinearReplayLastUse(replay_rounds);
                    target_commit_guard.dismiss();
                    rollbackSpeculativeTargetStateBestEffort("target verify forward");
                    if (parallelism_config_.tp_size > 1) {
                        RTP_LLM_LOG_ERROR("%s on TP rank %d; terminating to avoid a collective deadlock",
                                          target_forward_error.c_str(),
                                          tp_rank_);
                        std::terminate();
                    }
                    (void)waitPendingTargetVerdict();
                    return absl::InternalError(target_forward_error);
                }
            } else {
                // Preserve legacy native-exception behavior for ordinary targets.
                try {
                    model_output = runTargetVerifyForward(model_input, stream_groups);
                } catch (...) {
                    recordLinearReplayLastUse(replay_rounds);
                    throw;
                }
            }
            recordLinearReplayLastUse(replay_rounds);

            if (!model_input.is_fake_stream && isTpRank0() && stream_groups.needReturnLogProbs()) {
                target_logprobs = captureMtpDecodeTargetLogprobs(
                    model_output.logits, stream_groups.maxTopLogProbs(), static_cast<int64_t>(vocab_size_));
                if (packed_target_layout.packed_to_dense.defined()) {
                    target_logprobs.packed_to_dense = packed_target_layout.packed_to_dense;
                    target_logprobs.dense_row_count = static_cast<int64_t>(batch_size * (propose_step_ + 1));
                }
            }
            return absl::OkStatus();
        };
        if (is_dspark_ && isTpRank0()) {
            // The owner freezes this round's total before proposal. A full-width
            // fallback still verifies gamma drafts per request; tensor sizes are
            // host metadata, so tracing never reads device lengths or waits on GPU.
            const int64_t total_draft_budget = dspark_verify_plan.draft_budget >= 0 ?
                                                   dspark_verify_plan.draft_budget :
                                                   static_cast<int64_t>(batch_size * propose_step_);
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.dspark_target_verify_budget(confidence_mode=%s,budget_mode=%s,"
                "avg_draft_budget_per_request=%ld,total_draft_budget=%ld,batch=%zu,query_rows=%ld,packed=%d,fake=%d)",
                dspark_confidence_mode_.c_str(),
                dspark_adaptive_budget_ ? "adaptive" : "fixed",
                batch_size ? total_draft_budget / static_cast<int64_t>(batch_size) : 0,
                total_draft_budget,
                batch_size,
                model_input.combo_tokens.numel(),
                model_input.is_packed_target_verify,
                model_input.is_fake_stream);
            RETURN_IF_STATUS_ERROR(run_target_forward());
        } else {
            RETURN_IF_STATUS_ERROR(run_target_forward());
        }

        if (speculativeTargetTransactionsEnabled()) {
            absl::Status local_hidden_override_status;
            try {
                mtp::maybeOverrideLastHiddenWithMtpBuffer(model_output, *model_, model_input.combo_tokens.numel());
            } catch (const std::exception& e) {
                local_hidden_override_status =
                    absl::InternalError(std::string("post-target hidden override threw: ") + e.what());
            } catch (...) {
                local_hidden_override_status =
                    absl::InternalError("post-target hidden override threw an unknown exception");
            }
            auto global_hidden_override_status =
                rendezvousSpeculativeTargetPhaseStatus(local_hidden_override_status, "post-target hidden override");
            if (!global_hidden_override_status.ok()) {
                target_commit_guard.dismiss();
                (void)waitPendingTargetVerdict();
                return global_hidden_override_status;
            }
        } else {
            mtp::maybeOverrideLastHiddenWithMtpBuffer(model_output, *model_, model_input.combo_tokens.numel());
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    // Target verify kernels are now queued on GPU. Fork draft-prefill attention
    // preparation immediately so it overlaps target verify GPU execution without
    // contending on CUDA context locks during target verify cudaGraphLaunch.
    // DSpARK commit reuses the verify token/length geometry verbatim, so it
    // overlaps target verification just like ordinary MTP.
    launchDraftPrefillPrepareAsync(model_input, /*post_rejection=*/false, std::move(pre_target_draft_prepare_event));

    SamplerOutput sampler_output;
    auto          run_sampling_and_cap = [&]() -> absl::Status {
        // Submit target verify before waiting for previous bookkeeping in the launch
        // helper. The earlier token-ready event lets spec-logits D2H/CPU work still
        // overlap target GPU work that remains in flight.
        if (spec_logits_processor_present && propose_step_ > 1 && draft_token_ids_t.defined()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(launch_spec_logits_verify_async)");
            const int64_t expected_verify_tokens =
                static_cast<int64_t>(batch_size) * static_cast<int64_t>(propose_step_ + 1);
            const int64_t actual_verify_tokens = draft_token_ids_t.numel();
            RTP_LLM_CHECK_WITH_INFO(actual_verify_tokens == expected_verify_tokens,
                                    "spec logits verify tokens mismatch: got %ld, expected %ld",
                                    actual_verify_tokens,
                                    expected_verify_tokens);
            launch_spec_logits_verify_async(draft_token_ids_t, draft_tokens_ready_event);
        }
        // trick: update draft sampler output after spec decode to avoid kernel launch overhead
        if (isTpRank0()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_draft_sampler_output)");
            if (!model_input.is_fake_stream) {
                if (is_block_draft_) {
                    // Round-head propose already populated draft_sampler_output, post process is not needed.
                } else if (propose_step_ == 1) {
                    batch_stream_processor_->updateOneStepDraftSamplerOutput(
                        stream_groups, draft_sampler_output, buffer_holder_);
                } else {
                    // Ordinary MTP proposes argmax tokens; DSpARK retains its
                    // sampled dense proposal distribution in the branch above.
                    draft_sampler_output.token_ids                = draft_token_ids_t.slice(1, 1).contiguous();
                    draft_sampler_output.token_ids_are_point_mass = true;
                }
            }
        }

        if (spec_logits_processor_present && !spec_logits_async_launched) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_inline)");
            if (useStreamAsync() && useDropBroadSync()) {
                RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                    "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
                sync_previous_bookkeeping();
                stream_groups                           = StreamGroups(streams);
                prev_bookkeeping_synced_for_spec_logits = true;
            }
            std::shared_ptr<torch::Event> draft_tokens_ready_event;
            if (draft_sampler_output.token_ids.defined() && draft_sampler_output.token_ids.is_cuda()) {
                draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());
            }
            *spec_logits_result = buildSpecLogitsVerifyInline(
                streams, draft_sampler_output.token_ids, std::move(draft_tokens_ready_event));
        }

        if (spec_logits_async_launched) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_spec_logits_verify_async)");
            const auto start = std::chrono::steady_clock::now();
            spec_logits_verify_async_runner_.sync(cuda_graph::graphGetCurrentStream());
            if (measure_main_wait) {
                sp_metrics.main_thread_wait_spec_verify_us =
                    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
                        .count();
            }
        }
        if (spec_logits_processor_present && !spec_logits_result->has_active_processor) {
            return absl::InternalError(
                "MTP async spec logits processor is present but no verify artifact was produced; "
                         "disable MTP/async or implement spec verify for this processor");
        }

        if (isTpRank0()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(rejection_sampling)");

            if (model_input.is_fake_stream) {
                speculative_sampler_output.accept_len =
                    draft_sampler_output.valid_draft_lengths.defined() ?
                                 draft_sampler_output.valid_draft_lengths + 1 :
                                 torch::full({static_cast<int64_t>(batch_size)},
                                    static_cast<int64_t>(propose_step_ + 1),
                                    torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
                speculative_sampler_output.accept_tokens =
                    torch::zeros({static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)},
                                 torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            } else {
                // gatherSpecSamplerInput reads host stream state updated by the previous
                // bookkeeping worker. DROP_BROAD_SYNC therefore needs this narrow sync
                // unless an earlier spec-logits narrow sync already waited.
                if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
                    RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                        "executor.mtp.decode_step(wait_prev_bookkeeping_pre_sampler,stream_count=%zu)", streams.size());
                    sync_previous_bookkeeping();
                    // Rebuild after waiting so cached maxSeqLen/batch sizes reflect
                    // the host stream state that sampler input is about to read.
                    stream_groups = StreamGroups(streams);
                }

                // target model sample
#if USING_CUDA
                const bool allow_point_mass_target_probs = model_ && model_->supportsFastGreedyMtpSampling();
#else
                constexpr bool allow_point_mass_target_probs = false;
#endif
                CHECK_AND_RETURN_REF(sampler_input,
                                     batch_stream_processor_->gatherSpecSamplerInput(stream_groups,
                                                                                     model_output,
                                                                                     draft_sampler_output.token_ids,
                                                                                     d2t_map_.defined(),
                                                                                     allow_point_mass_target_probs));
                if (packed_target_layout.packed_to_dense.defined()) {
                    sampler_input.row_mapping =
                        SamplingRowMapping{packed_target_layout.packed_to_dense, packed_target_layout.dense_to_packed};
                }
                SpecLogitsVerifyRunner::applyMaskToLogits(sampler_input.logits,
                                                          *spec_logits_result,
                                                          sampler_input.vocab_size,
                                                          packed_target_layout.dense_to_packed);
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output = sampler_->forward(sampler_input);
                if (sampler_output.all_probs.defined()) {
                    sampler_output.all_probs = reshapeMtpTargetAllProbs(sampler_output.all_probs,
                                                                        static_cast<int64_t>(batch_size),
                                                                        static_cast<int64_t>(propose_step_ + 1),
                                                                        sampler_output.all_probs.size(1));
                }
                if (sampler_output.all_probs_indices.defined()) {
                    sampler_output.all_probs_indices =
                        sampler_output.all_probs_indices.reshape(sampler_output.all_probs.sizes());
                    if (d2t_map_.defined()) {
                        // The legacy draft-to-target map may be non-injective.
                        // Keep its existing dense probability contract.
                        auto dense = torch::zeros({static_cast<int64_t>(batch_size),
                                                   static_cast<int64_t>(propose_step_ + 1),
                                                   sampler_input.logits.size(1)},
                                                  sampler_output.all_probs.options());
                        dense.scatter_(2, sampler_output.all_probs_indices.to(torch::kLong), sampler_output.all_probs);
                        sampler_output.all_probs         = std::move(dense);
                        sampler_output.all_probs_indices = torch::Tensor();
                    }
                }

                // rejection sampling
                speculative_sampler_output =
                    speculative_sampler_->forward(streams, draft_sampler_output, sampler_output);
                applySpecLogitsAcceptLenCap(
                    *spec_logits_result, sampler_output, speculative_sampler_output, batch_size, propose_step_);
            }
        }
        return absl::OkStatus();
    };
    absl::Status local_sampling_status;
    if (model_ != nullptr && model_->hasSpeculativeTargetCommitHooks()) {
        try {
            local_sampling_status = run_sampling_and_cap();
        } catch (const std::exception& e) {
            local_sampling_status = absl::InternalError(std::string("sampling/cap threw: ") + e.what());
        } catch (...) {
            local_sampling_status = absl::InternalError("sampling/cap threw an unknown exception");
        }
    } else {
        // Preserve the legacy no-hook behavior: StatusOr failures are returned,
        // while native exceptions still propagate to the executor boundary.
        local_sampling_status = run_sampling_and_cap();
    }
    // Target Verify t is already queued on GPU. Settle the deferred verdict of
    // round t-1 before entering round t's sampling consensus / commit so any
    // previous-round verdict error symmetrically rolls back round t's staged
    // (uncommitted) transaction without blocking Target Verify launch.
    if (pending_target_verdict_.valid()) {
        auto prev_verdict_status = waitPendingTargetVerdict();
        if (!prev_verdict_status.ok()) {
            if (speculativeTargetTransactionsEnabled()) {
                rollbackSpeculativeTargetStateOrFailStop("previous target verdict");
            }
            target_commit_guard.dismiss();
            return prev_verdict_status;
        }
    }
    auto global_sampling_status = rendezvousSpeculativeTargetSamplingStatus(local_sampling_status);
    if (!global_sampling_status.ok()) {
        target_commit_guard.dismiss();
        return global_sampling_status;
    }

    std::shared_future<absl::Status> pending_target_commit;
    std::shared_future<absl::Status> pending_target_verdict;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(commit_target_side_state)");
        auto status = prepareAndCommitSpeculativeTargetState(
            speculative_sampler_output.accept_len, batch_size, model_input.is_fake_stream,
            &pending_target_commit, &pending_target_verdict);
        if (!status.ok()) {
            // The helper has already issued the rank-symmetric abort.
            target_commit_guard.dismiss();
            return status;
        }
        if (pending_target_commit.valid()) {
            target_commit_guard.deferTo(*target_commit_runner_,
                                        target_verdict_runner_ ? &*target_verdict_runner_ : nullptr);
        } else {
            target_commit_guard.dismiss();
        }
    }

    if (isTpRank0()) {
        if (is_block_draft_) {
            // Target verify wrote its aux features into the shared MTP hidden
            // buffer inside the (possibly graphed) forward; replay does not
            // advance the Python-side row count, so pass the explicit verify
            // geometry.
            batch_stream_processor_->updateDecodePostDSparkCommitInput(
                model_input, model_output.all_hidden_states, batch_size);
        } else {
            batch_stream_processor_->updateDecodePostDraftModelInput(
                model_input, model_output, speculative_sampler_output, batch_size, buffer_holder_);
        }
        if (metrics_reporter_ || dspark_confidence_mode_ != "off") {
            accept_len_ready_event.record(cuda_graph::graphGetCurrentStream());
        }
    } else {
        if (is_block_draft_) {
            RTP_LLM_CHECK_WITH_INFO(model_output.all_hidden_states.defined(),
                                    "dspark target TP rank did not bind the MTP hidden buffer");
            batch_stream_processor_->updateDecodePostDSparkCommitInput(
                model_input, model_output.all_hidden_states, batch_size);
        } else {
            model_input.is_target_verify   = false;
            const auto cuda_i32            = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
            model_input.lm_output_indexes  = torch::empty({(int64_t)batch_size}, cuda_i32);
            model_input.last_hidden_states = model_output.all_hidden_states;
        }
    }

    // Record before broadcast/draft work so the worker waits only for
    // accept_len/accept_tokens, not the queue tail.
    if (useStreamAsync()) {
        rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        rejection_event->record(cuda_graph::graphGetCurrentStream());
    }

    // When the broadcast changes only value tensors, the optional prepare
    // can overlap it and join before the draft forward consumes the metadata.
    launchDraftPrefillPrepareAsync(model_input, /*post_rejection=*/true);
    broadcastPostRejectionInputs(model_input);

    draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    {
        // Sampling is complete; early finalization releases the raw target logits before the next round.
        model_output.logits   = torch::Tensor();
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // DSpARK tail = commit only: dense verify rows into the draft
        // feature KV (incremental-prefill shape; output unused). The next
        // round's proposal is produced at the next round head, from this
        // freshly committed ring.
        if (!warm_up_ && useStreamAsync() && target_logprobs.retainsFullLmHeadStorage()) {
            early_target_logprobs_finalize_state = launchEarlyMtpTargetLogprobsFinalize(
                stream_groups, speculative_sampler_output, std::move(target_logprobs), rejection_event);
            model_output.logits = torch::Tensor();
        }
        try {
            draft_prefill_model_output = runDraftPrefillForward(model_input);
        } catch (...) {
            finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
            throw;
        }
        finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    const auto& verify_position_ids = packed_target_layout.packed_to_dense.defined() ?
                                          packed_target_layout.dense_position_ids :
                                          model_input.combo_position_ids;
    const bool  publish_output      = isTpRank0() && !warm_up_ && !streams.empty() && !model_input.is_fake_stream;
    // Every rank already receives the accepted tokens/lengths and computes
    // identical TP-gathered extend logits. Retain these until scheduling decides
    // whether this committed batch can continue without another payload transfer.
    const bool local_continuation = !is_block_draft_ && deviceSpeculativeHandoffEnabled() && !mtp_indexer_share_enabled_
                                    && useStreamAsync() && useDeviceInput() && is_linear_attention_model_
                                    && draft_input_template
                                    && !warm_up_ && !model_input.is_fake_stream;
    SamplerOutput                                    draft_prefill_sampler_output;
    torch::Tensor                                    next_history;
    MtpDecodeDispatchSnapshot                        dispatch_snapshot;
    std::shared_ptr<torch::Event>                    snapshot_ready;
    std::vector<GenerateStream::MtpAsyncDeviceState> next_device_states;
    std::shared_ptr<MtpDecodeBatchState>             peer_continuation;
    torch::Tensor                                    peer_previous_lengths;
    if (publish_output || local_continuation) {
        // Prepare device continuation while target commit runs. The output
        // worker fences host publication and cache ownership on its verdict;
        // the next draft only consumes immutable GPU tensors.
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_sample)");
            if (is_block_draft_) {
                // Tail is commit-only; the proposal lives and dies inside one
                // round, so no bookkeeping/PD channel carries it anymore.
            } else {
                auto fast_topk_sampler_output          = fast_topk_sampler_->forward(draft_prefill_model_output.logits);
                draft_prefill_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
                draft_prefill_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
            }
        }
    }
    std::shared_ptr<torch::Event> dspark_budget_finish;
    if (dspark_verify_plan.start_event) {
        // Device elapsed time includes proposal, packed target, sampling and
        // feature commit, including their stream dependencies and launch gaps.
        // Do not optimize using host enqueue time or target-only timings.
        dspark_budget_finish = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
        dspark_budget_finish->record(cuda_graph::graphGetCurrentStream());
    }
    struct ProactiveKvSnapshotGuard {
        const std::list<GenerateStreamPtr>& streams;
        bool                                armed = false;
        ~ProactiveKvSnapshotGuard() {
            if (!armed) {
                return;
            }
            for (const auto& stream : streams) {
                stream->clearMtpCacheSnapshot(/*retain_batch=*/false);
            }
        }
    } proactive_kv_snapshot_guard{streams};
    if (publish_output) {
        if (useStreamAsync()) {
            torch::Tensor next_state_kv_block_id        = model_input.kv_cache_block_id;
            torch::Tensor next_state_kv_kernel_block_id = model_input.kv_cache_kernel_block_id;
            const bool    proactive_kv_grew =
                proactivelyGrowMtpKvCacheForNextRound(stream_groups,
                                                      model_input.kv_cache_group_tags,
                                                      next_state_kv_block_id,
                                                      next_state_kv_kernel_block_id);
            if (proactive_kv_grew) {
                proactive_kv_snapshot_guard.armed = true;
            }
            next_device_states = prepareDecodeDeviceStates(stream_groups,
                                                           speculative_sampler_output,
                                                           verify_position_ids,
                                                           next_state_kv_block_id,
                                                           next_state_kv_kernel_block_id,
                                                           {draft_prefill_model_output, draft_prefill_sampler_output},
                                                           draft_input_template ? &*draft_input_template : nullptr,
                                                           proactive_kv_grew,
                                                           &replay_rounds,
                                                           engram_anchor_windows,
                                                           &next_history,
                                                           &dispatch_snapshot,
                                                           &snapshot_ready);
            // Include the selected continuation hidden rows in the worker's
            // readiness contract; they were produced after draft sampling.
            draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            if (speculative_sampler_output.graph_buffers) {
                speculative_sampler_output.transfer_done_event->block(cuda_graph::graphGetCurrentStream());
            }
            draft_event->record(cuda_graph::graphGetCurrentStream());
        } else if (engram_anchor_windows.defined()) {
            const auto anchor_cuda = toCudaInt32WithHostHold(engram_anchor_windows, buffer_holder_);
            const auto accept_tokens_cuda =
                toCudaInt32WithHostHold(speculative_sampler_output.accept_tokens, buffer_holder_);
            const auto accept_len_cuda =
                toCudaInt32WithHostHold(speculative_sampler_output.accept_len, buffer_holder_);
            next_history = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                anchor_cuda,
                accept_tokens_cuda,
                accept_len_cuda.clamp(1, static_cast<int64_t>(propose_step_ + 1)));
            if (draft_input_template) {
                draft_input_template->engram_token_windows = next_history;
            }
        }
    }

    if (local_continuation && !isTpRank0()) {
        // Values may still be produced by queued rejection/extend kernels;
        // stream ordering makes this preparation independent of host readback.
        auto          accepted = speculative_sampler_output;
        const int64_t stride   = static_cast<int64_t>(propose_step_ + 1);
        accepted.accept_tokens = model_input.combo_tokens.reshape({static_cast<int64_t>(batch_size), stride});
        if (!accepted.accept_len.defined()) {
            // In FIXED_WIDTH post-rejection layout, rank 0 broadcasts
            // lm_output_indexes[b] = b * stride + accept_len[b] - 1.
            auto base = torch::arange(
                0, static_cast<int64_t>(batch_size) * stride, stride, model_input.lm_output_indexes.options());
            accepted.accept_len = (model_input.lm_output_indexes - base + 1).to(torch::kInt32);
        }
        if (engram_anchor_windows.defined()) {
            draft_input_template->engram_token_windows = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                toCudaInt32WithHostHold(engram_anchor_windows, buffer_holder_),
                accepted.accept_tokens,
                accepted.accept_len.clamp(1, stride));
        }
        peer_previous_lengths = draft_input_template->sequence_lengths + 1;
        peer_continuation     = prepareDecodeBatchState(peer_previous_lengths,
                                                    accepted,
                                                    verify_position_ids,
                                                    model_input.kv_cache_block_id,
                                                    model_input.kv_cache_kernel_block_id,
                                                    {draft_prefill_model_output, draft_prefill_sampler_output},
                                                    &*draft_input_template,
                                                    /*cache_snapshot=*/false);
        // Preserve the current table shape for attention preparation. No model
        // kernel consumes these tables until the next header permits advancement.
        peer_continuation->draft_inputs.kv_cache_block_id        = model_input.kv_cache_block_id;
        peer_continuation->draft_inputs.kv_cache_kernel_block_id = model_input.kv_cache_kernel_block_id;
    }
    const bool can_prepare_next_draft = local_continuation && sp_prefill_draft_model_;
    if (can_prepare_next_draft) {
        if (peer_continuation) {
            prepareNextDraftAttentionInputs(peer_continuation->draft_inputs);
        } else if (!next_device_states.empty() && next_device_states.front().batch) {
            prepareNextDraftAttentionInputs(next_device_states.front().batch->draft_inputs);
        }
    }

    const bool defer_target_commit = pending_target_commit.valid() && local_continuation;
    if (pending_target_commit.valid() && !defer_target_commit) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_target_commit)");
        target_commit_guard.wait();
        pending_target_commit_event_.reset();
        auto commit_status  = pending_target_commit.get();
        auto verdict_status = pending_target_verdict.valid() ? pending_target_verdict.get() : absl::OkStatus();
        RETURN_IF_STATUS_ERROR(commit_status);
        RETURN_IF_STATUS_ERROR(verdict_status);
    }
    if (defer_target_commit) {
        RTP_LLM_CHECK_WITH_INFO(!pending_target_commit_.valid(), "previous target commit was not consumed");
        RTP_LLM_CHECK_WITH_INFO(!pending_target_verdict_.valid(), "previous target verdict was not consumed");
        pending_target_commit_  = pending_target_commit;
        pending_target_verdict_ = pending_target_verdict;
    } else {
        pending_target_commit_event_.reset();
    }

    if (peer_continuation) {
        // Defer page-table advancement until the next root header proves that
        // its snapshot has capacity. Speculatively indexing an exhausted table
        // here would be unsafe even if the scheduler later discards the batch.
        next_decode_inputs_ = [this,
                               batch         = std::move(peer_continuation),
                               previous      = std::move(peer_previous_lengths),
                               blocks        = model_input.kv_cache_block_id,
                               kernel_blocks = model_input.kv_cache_kernel_block_id](GptModelInputs& inputs,
                                                                                     bool reuse_cache_tables) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(resume_local_inputs)");
            inputs = batch->draft_inputs;
            // A cache refresh replaces both tables with the committed
            // root payload; advancing the old snapshots would be discarded.
            if (reuse_cache_tables) {
                advanceDecodeCacheTables(inputs, previous, batch->accept_lengths, blocks, kernel_blocks);
            }
        };
    }

    if (!publish_output) {
        if (warm_up_) {
            cudaSyncAndCheck();
        } else {
            fenceModelBufferRelease();
        }
        if (writeback_step != 0) {
            // Buffer release fences the previous round, not this round's KV writes.
            auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            ready->record(cuda_graph::graphGetCurrentStream());
            cache_manager_->publishWritebackStep(writeback_step, ready);
        }
        releaseAllModelBuffers();
        draft_preparation_guard.keep = can_prepare_next_draft;
        if (defer_target_commit) {
            target_commit_guard.handoffCommit();
        }
        return absl::OkStatus();
    }
    // Record after the draft forward and sampling, before output dispatch can finish the request.
    if (!draft_event && (useStreamAsync() || is_block_draft_ || writeback_step != 0)) {
        draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        // Include asynchronous sampling results in the worker's final KV-use fence.
        if (speculative_sampler_output.graph_buffers) {
            speculative_sampler_output.transfer_done_event->block(cuda_graph::graphGetCurrentStream());
        }
        draft_event->record(cuda_graph::graphGetCurrentStream());
    }
    if (is_block_draft_ || writeback_step != 0) {
        for (const auto& stream : streams) {
            stream->setKVCacheWriteProgress(writeback_step, draft_event);
        }
    }

    metrics_collector.frontend_decode_step = std::make_unique<FrontendMetricsStep<GenerateStreamPtr>>(
        stream_groups.allStreams(), isKmonMetricReportingEnabled() && isTpRank0() && !warm_up_);
    if ((isKmonMetricReportingEnabled() && (metrics_reporter_ || !metrics_collector.frontend_decode_step->empty()))
        || dspark_confidence_mode_ != "off") {
        torch::Tensor confidence_valid_lengths = draft_sampler_output.valid_draft_lengths;
        if (draft_sampler_output.confidence_rates.defined() && spec_logits_result) {
            confidence_valid_lengths = snapshotConfidenceValidLengths(confidence_valid_lengths,
                                                                      *spec_logits_result,
                                                                      draft_sampler_output.confidence_rates.device(),
                                                                      accept_len_ready_event);
        }
        collectDecodeMetrics(stream_groups,
                             accept_len_ready_event,
                             speculative_sampler_output,
                             metrics_collector,
                             model_forward_us,
                             draft_sampler_output.confidence_rates,
                             confidence_valid_lengths,
                             dspark_verify_plan.draft_budget);
    }

    if (batch_record) {
        batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
    }
    if (local_continuation && !next_device_states.empty() && next_device_states.front().batch) {
        published_decode_batch_ = next_device_states.front().batch;
        next_decode_inputs_     = [batch = published_decode_batch_](GptModelInputs& inputs, bool) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(resume_local_inputs)");
            inputs = batch->draft_inputs;
        };
    }
    auto dispatch_result =
        dispatchDecodeOutput(stream_groups,
                             streams,
                             speculative_sampler_output,
                             verify_position_ids,
                             std::move(draft_prefill_model_output),
                             std::move(draft_prefill_sampler_output),
                             model_input.linear_replay,
                             replay_rounds,
                             std::move(draft_event),
                             std::move(next_device_states),
                             std::move(batch_record),
                             std::move(target_logprobs),
                             defer_target_commit ? (pending_target_verdict.valid() ? pending_target_verdict :
                                                                                     pending_target_commit) :
                                                   std::shared_future<absl::Status>{},
                             std::move(rejection_event),
                             std::move(dispatch_snapshot),
                             std::move(snapshot_ready));
    if (dispatch_result.ok()) {
        proactive_kv_snapshot_guard.armed = false;
    }
    if (dispatch_result.ok() && dspark_budget_finish
        && std::none_of(speculative_sampler_output.processor_errors.begin(),
                        speculative_sampler_output.processor_errors.end(),
                        [](const auto& error) { return error.has_value(); })) {
        stageDSparkBudgetObservation(
            dspark_verify_plan, draft_sampler_output.confidence_rates, std::move(dspark_budget_finish));
    }
    if (dispatch_result.ok() && engram_anchor_windows.defined()) {
        if (!next_history.defined()) {
            const auto anchor_cuda = toCudaInt32WithHostHold(engram_anchor_windows, buffer_holder_);
            const auto accept_tokens_cuda =
                toCudaInt32WithHostHold(speculative_sampler_output.accept_tokens, buffer_holder_);
            const auto accept_len_cuda =
                toCudaInt32WithHostHold(speculative_sampler_output.accept_len, buffer_holder_);
            next_history = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                anchor_cuda,
                accept_tokens_cuda,
                accept_len_cuda.clamp(1, static_cast<int64_t>(propose_step_ + 1)));
        }
        int64_t row = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            stream->setEngramTokenWindowGpu(next_history.narrow(0, row++, 1));
        }
    }
    if (dispatch_result.ok() && defer_target_commit) {
        target_commit_guard.handoffCommit();
    }
    draft_preparation_guard.keep = dispatch_result.ok() && can_prepare_next_draft && published_decode_batch_;
    return dispatch_result;
}

void MtpExecutor::waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams) {
    bool cache_snapshot_ready = true;
    for (const auto& stream : streams) {
        if (stream->hasPendingAsyncBookkeeping() && (!useDeviceInput() || !stream->hasMtpCacheSnapshot())) {
            cache_snapshot_ready = false;
            break;
        }
    }
    if (!mustWaitBeforeStreamPreparation(
            useStreamAsync(), useDropBroadSync(), is_linear_attention_model_, cache_snapshot_ready)) {
        return;
    }

    // Async bookkeeping mutates GenerateStream host state. Linear-attention
    // models additionally swap the logical-to-kernel cache mapping every
    // round. Both are inputs to prepareStreams/StreamGroups, so a CUDA event
    // observed later in decodeStep cannot make an earlier host snapshot safe.
    // Join the existing runner at the ownership boundary instead. Non-linear
    // DROP_BROAD_SYNC keeps its device-state overlap unchanged.
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.wait_prev_bookkeeping(stream_count=%zu)", streams.size());
    spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
}

bool MtpExecutor::v41AsyncCacheReservationAllowed(const std::string& model_type,
                                                  RoleType           role_type,
                                                  int                tp_size,
                                                  bool               linear_attention) {
    return model_type == "deepseek_v41" && role_type == RoleType::DECODE && tp_size == 1 && !linear_attention;
}

std::shared_ptr<torch::Event> MtpExecutor::bookkeepingReadyEvent(bool v41_async_reservation,
                                                                 const std::shared_ptr<torch::Event>& transfer_event,
                                                                 const std::shared_ptr<torch::Event>& draft_event) {
    // The existing draft event is recorded on the same engine stream after
    // accept D2H and the last KV-consuming commit. Reuse that later fence for
    // the worker's existing single wait: publishing completion can then release
    // a finished/cancelled stream without racing its final draft KV accesses.
    RTP_LLM_CHECK_WITH_INFO(!v41_async_reservation || draft_event != nullptr,
                            "V4.1 async cache reservation requires the final draft KV-use event");
    return v41_async_reservation ? draft_event : transfer_event;
}

bool MtpExecutor::mustWaitBeforeStreamPreparation(bool stream_async,
                                                  bool drop_broad_sync,
                                                  bool linear_attention,
                                                  bool cache_snapshot_ready) {
    return stream_async && (!drop_broad_sync || (linear_attention && !cache_snapshot_ready));
}

std::optional<GptModelInputs> MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& model_input,
                                                                          size_t                batch_size,
                                                                          bool                  geometry_ready) {
    // One-step MTP already has the complete verify input and no intervening
    // draft forward to overlap. Keep its preparation at the consumption site.
    if ((!is_block_draft_ && propose_step_ == 1) || (!useAsyncPrepare() && !deviceSpeculativeHandoffEnabled())) {
        return std::nullopt;
    }
    const auto& cache_cfg = cache_manager_->cacheConfig();
    // NOTE: combo_tokens never used in prepare stage, so it is safe to use shallow copy
    auto model_input_copy                = model_input;
    model_input_copy.engram_token_windows = torch::Tensor();
    mtp::applyCacheStrideToModelInput(model_input_copy, cache_cfg);
    if (is_block_draft_ && !geometry_ready) {
        batch_stream_processor_->expandDSparkTargetVerifyPositionIdsFromProposal(model_input_copy);
    }
    if (!geometry_ready) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
        model_input_copy.uniform_verify_lengths = true;
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        // Draft input positions already carry this round's accepted MRoPE
        // tuple on every TP rank. Expand that tuple locally; rebuilding it
        // from host stream history and broadcasting it again is unnecessary.
        torch::Tensor position_bases;
        torch::Tensor position_ids;
        if (!is_block_draft_ && model_input.combo_position_ids.defined()) {
            position_bases = toCudaInt32WithHostHold(model_input.combo_position_ids, buffer_holder_).contiguous();
            RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && position_bases.numel() % batch_size == 0,
                                    "draft position bases must contain complete per-request tuples");
            position_ids = torch::empty({position_bases.numel() * static_cast<int64_t>(propose_step_ + 1)}, cuda_i32);
        }
        // Async prepare only needs the token count for metadata/cudagraph sizing.
        // The actual target-verify token ids are produced by the draft decode
        // path below.
        model_input_copy.combo_tokens =
            torch::empty({static_cast<int64_t>(batch_size * (propose_step_ + 1))}, cuda_i32);
        // Shifted draft KV and target verification resume at the same cache
        // position. Prefer the explicit target prefix; callers without one
        // supply that position in sequence_lengths.
        torch::Tensor target_prefix_lengths_for_prepare = model_input.prefix_lengths;
        if ((!target_prefix_lengths_for_prepare.defined()
             || target_prefix_lengths_for_prepare.numel() < static_cast<int64_t>(batch_size))
            && model_input.sequence_lengths.defined()) {
            target_prefix_lengths_for_prepare = model_input.sequence_lengths;
        }
#if USING_CUDA
        const bool can_fuse_target_prepare =
            target_prefix_lengths_for_prepare.defined() && target_prefix_lengths_for_prepare.is_cuda()
            && target_prefix_lengths_for_prepare.scalar_type() == torch::kInt32
            && target_prefix_lengths_for_prepare.is_contiguous()
            && target_prefix_lengths_for_prepare.numel() >= static_cast<int64_t>(batch_size);
        if (can_fuse_target_prepare) {
            model_input_copy.input_lengths           = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input_copy.prefix_lengths          = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input_copy.sequence_lengths_plus_1 = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input_copy.lm_output_indexes =
                torch::empty({static_cast<int64_t>(batch_size * (propose_step_ + 1))}, cuda_i32);
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fused)");
            invokeMtpTargetVerifyPrepare(target_prefix_lengths_for_prepare,
                                         position_bases,
                                         model_input_copy.input_lengths,
                                         model_input_copy.prefix_lengths,
                                         model_input_copy.sequence_lengths_plus_1,
                                         model_input_copy.lm_output_indexes,
                                         position_ids,
                                         static_cast<int32_t>(propose_step_ + 1),
                                         cuda_graph::graphGetCurrentStream().stream());
        } else
#endif
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fallback)");
            model_input_copy.input_lengths =
                torch::full({static_cast<int64_t>(batch_size)}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
            model_input_copy.lm_output_indexes =
                torch::arange(0, static_cast<int64_t>(batch_size * (propose_step_ + 1)), cuda_i32);
            const auto& target_prefix_lengths  = target_prefix_lengths_for_prepare.defined() ?
                                                     target_prefix_lengths_for_prepare :
                                                     model_input.prefix_lengths;
            model_input_copy.prefix_lengths    = toCudaInt32WithHostHold(target_prefix_lengths, buffer_holder_);
            model_input_copy.sequence_lengths_plus_1 = model_input_copy.prefix_lengths + 1;
            if (position_bases.defined()) {
                auto steps = torch::arange(static_cast<int64_t>(propose_step_ + 1), cuda_i32).reshape({1, -1, 1});
                position_ids =
                    (position_bases.reshape({static_cast<int64_t>(batch_size), 1, -1}) + steps).reshape({-1});
            }
        }
        if (position_ids.defined()) {
            model_input_copy.combo_position_ids = std::move(position_ids);
        }
    }
    model_input_copy.last_hidden_states = torch::Tensor();
    model_input_copy.sequence_lengths =
        torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    model_input_copy.is_target_verify = true;
    ensureModelInputsOnCuda(model_input_copy, "decode.target_prepare");

    // Device-first inputs are produced on the main stream; the async prepare
    // stream must wait before it materializes CPU mirrors. When a previous
    // transactional target commit is still reading the captured target-verify
    // block tables/prefixes on target_commit_runner_, wait for it on this
    // background worker before prepareAttentionInputs zeroes/refills them.
    auto prior_target_commit       = pending_target_commit_;
    auto prior_target_commit_event = pending_target_commit_event_;
    auto input_ready_event         = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    input_ready_event->record(cuda_graph::graphGetCurrentStream());
    target_verify_prepare_runner_.launch(
        [this, input_ready_event, prior_target_commit, prior_target_commit_event, model_input_copy]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_attention_inputs)");
            if (prior_target_commit.valid()) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_wait_prev_commit)");
                const auto commit_status = prior_target_commit.get();
                if (!commit_status.ok()) {
                    return;
                }
                if (prior_target_commit_event) {
                    prior_target_commit_event->block(cuda_graph::graphGetCurrentStream());
                }
            }
            {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_wait_input)");
            input_ready_event->block(cuda_graph::graphGetCurrentStream());
        }
        checkModelInputsOnCuda(model_input_copy, "decode.target_prepare.forwarded");
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_model_inputs)");
            model_->prepareAttentionInputs(model_input_copy);
        }
    });
    target_verify_prepare_forked_ = true;
    return model_input_copy;
}

void MtpExecutor::launchDraftPrefillPrepareAsync(const GptModelInputs&         model_input,
                                                 bool                          post_rejection,
                                                 std::shared_ptr<torch::Event> input_ready_event) {
    if (mtp_indexer_share_enabled_ || draft_prefill_prepare_forked_) {
        return;
    }
    // COMPACT draft lengths are finalized by rejection sampling and TP input
    // sync. Draft forward prepares from the final inputs after both.
    if (!is_block_draft_ && batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::COMPACT) {
        return;
    }
    if (post_rejection) {
        // With async prepare enabled, the pre-rejection fork prepared this step.
        // AsyncRunner is single-slot, so a second launch would serialize on it.
        if (!useAsyncDraftPreparePostRejection()) {
            return;
        }
        // The host pipeline's tpSyncModelInputs rewrites non-root input
        // metadata (lengths, tables) inside the broadcast step, so only the
        // device-state pipeline, which broadcasts value tensors only, may
        // fork the prepare before it.
        if (!(useStreamAsync() || useAsyncDeviceState())) {
            return;
        }
    } else if (!useAsyncPrepare() && !(deviceSpeculativeHandoffEnabled() && (useStreamAsync() || useAsyncDeviceState()))) {
        return;
    }
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // AsyncRunner value-captures model_input on its own stream/thread, so later
    // main-stream mutations cannot affect draft prefill prepare.
    auto* draft_prefill_model            = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    auto  model_input_copy               = model_input;
    model_input_copy.engram_token_windows = torch::Tensor();
    model_input_copy.is_target_verify = is_block_draft_;
    model_input_copy.is_draft_extend  = !is_block_draft_;
    mtp::applyCacheStrideToModelInput(model_input_copy, mtp_cache_cfg);
    ensureModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare");
    if (!input_ready_event) {
        input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        input_ready_event->record(cuda_graph::graphGetCurrentStream());
    }
    draft_prefill_prepare_runner_.launch(
        [this, draft_prefill_model, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_draft_prefill_input)");
            input_ready_event->block(cuda_graph::graphGetCurrentStream());
            checkModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare.forwarded");
            draft_prefill_model->prepareAttentionInputs(model_input_copy);
        });
    draft_prefill_prepare_forked_ = true;
}

GptModelOutputs MtpExecutor::runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_model_verify)");
    // Verify rows contain generated text, while the gathered decode mask still
    // has only one entry per request rather than gamma+1 entries.
    model_input.text_tokens_mask = torch::Tensor();
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.target_geometry(packed=%d,batch=%ld,query_rows=%ld,fake=%d)",
                                  model_input.is_packed_target_verify,
                                  model_input.input_lengths.numel(),
                                  model_input.combo_tokens.numel(),
                                  model_input.is_fake_stream);
    maybePrintModelInput(model_input, "decode target model");
    model_input.is_target_verify = true;
    RTP_LLM_LOG_DEBUG(
        "[MTP decode] target model verify forward start, input_lengths_size=%ld, prefix_lengths_size=%ld, seq_lengths_size=%ld",
        model_input.input_lengths.size(0),
        model_input.prefix_lengths.size(0),
        model_input.sequence_lengths.size(0));
    const bool target_transactions_enabled = speculativeTargetTransactionsEnabled();
    const bool prepare_forked              = std::exchange(target_verify_prepare_forked_, false);
    if (prepare_forked) {
        target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    }

    // Linear-attention page tables are gathered once at the round boundary.
    // Pending host swaps are represented by an immutable device snapshot, so
    // proposal and verify share one coherent table without joining the worker.
    if (is_linear_attention_model_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_kv_cache_kernel_block_id)");
        model_->updateKVCacheKernelBlockId(model_input);

        // Optional pre-kernel safety check. It performs D2H and can hide the
        // async race being diagnosed, so keep it out of the default hot path.
        if (debugTargetVerifyInputEnabled()) {
            debugCheckLinearBlockMapAtKernelRead(model_input, stream_groups);
        }
    }

    ensureModelInputsOnCuda(model_input, "decode.target_verify_forward");
    if (target_transactions_enabled && !prepare_forked) {
        // Transactional target side state must observe the final verify
        // geometry. Preparing here avoids stale metadata predicted before the
        // draft forward and makes prepare failures part of the target-forward
        // fail-stop boundary.
        model_->prepareAttentionInputs(model_input);
    }
    GptModelOutputs model_output = forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET);
    RTP_LLM_LOG_DEBUG("[MTP decode] target model verify forward end");
    model_input.is_target_verify     = false;
    model_input.lm_head_argmax_only  = false;
    model_input.engram_token_windows = torch::Tensor();
    return model_output;
}

bool MtpExecutor::asyncPrepareAllowed(bool requested, bool target_commit_hooks) {
    return requested && !target_commit_hooks;
}

absl::Status MtpExecutor::validateSpeculativeTargetExecutionPolicy(bool target_commit_hooks, bool eplb_enabled) {
    if (target_commit_hooks && eplb_enabled) {
        return absl::Status(absl::StatusCode::kFailedPrecondition,
                            "speculative target commit hooks do not yet support EPLB");
    }
    return absl::OkStatus();
}

bool MtpExecutor::deviceSpeculativeHandoffEnabled() const {
    return device_speculative_handoff_enabled_ || target_commit_runner_.has_value();
}

bool MtpExecutor::speculativeTargetTransactionsEnabled() const {
    return model_ != nullptr && model_->hasSpeculativeTargetCommitHooks();
}

bool MtpExecutor::reduceSpeculativeTargetPrepareStatus(bool local_ok) {
    if (speculative_target_status_reducer_for_test_) {
        return speculative_target_status_reducer_for_test_(local_ok);
    }
    if (parallelism_config_.tp_size <= 1) {
        return local_ok;
    }
    if (model_) {
        const auto host_status = model_->reduceSpeculativeTargetPrepareStatus(local_ok);
        if (host_status.has_value()) {
            return *host_status;
        }
    }
    // The status originates on the host. A model enabling transactions must
    // provide a host control transport rather than draining the CUDA stream.
    throw std::runtime_error("speculative target transactions require a CPU TP status reducer");
}

bool MtpExecutor::reduceSpeculativeTargetVerdictStatus(bool local_ok) {
    if (speculative_target_verdict_status_reducer_for_test_) {
        return speculative_target_verdict_status_reducer_for_test_(local_ok);
    }
    if (speculative_target_status_reducer_for_test_) {
        return speculative_target_status_reducer_for_test_(local_ok);
    }
    if (parallelism_config_.tp_size <= 1) {
        return local_ok;
    }
    if (model_) {
        const auto host_status = model_->reduceSpeculativeTargetVerdictStatus(local_ok);
        if (host_status.has_value()) {
            return *host_status;
        }
    }
    return reduceSpeculativeTargetPrepareStatus(local_ok);
}

void MtpExecutor::rollbackSpeculativeTargetStateOrFailStop(const char* phase) {
    std::string local_rollback_error;
    try {
        local_rollback_error = model_->finishSpeculativeTargetCommit(false);
    } catch (const std::exception& e) {
        local_rollback_error = std::string("rollback threw: ") + e.what();
    } catch (...) {
        local_rollback_error = "rollback threw an unknown exception";
    }
    const bool global_rollback_ok = reduceSpeculativeTargetPrepareStatus(local_rollback_error.empty());
    if (!global_rollback_ok) {
        RTP_LLM_LOG_ERROR("speculative target rollback after %s failed on at least one TP rank; local error: %s",
                          phase,
                          local_rollback_error.c_str());
        // Persistent side state may now differ across ranks. Continuing would
        // expose a partial commit to later decode cycles.
        std::terminate();
    }
}

void MtpExecutor::rollbackSpeculativeTargetStateBestEffort(const char* phase) noexcept {
    try {
        const auto error = model_->finishSpeculativeTargetCommit(false);
        if (!error.empty()) {
            RTP_LLM_LOG_ERROR("speculative target best-effort rollback after %s failed: %s", phase, error.c_str());
        }
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("speculative target best-effort rollback after %s threw: %s", phase, e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("speculative target best-effort rollback after %s threw an unknown exception", phase);
    }
}

absl::Status MtpExecutor::rendezvousSpeculativeTargetPhaseStatus(const absl::Status& local_status, const char* phase) {
    if (!speculativeTargetTransactionsEnabled()) {
        return local_status;
    }
    const bool global_phase_ok = reduceSpeculativeTargetPrepareStatus(local_status.ok());
    if (global_phase_ok) {
        return absl::OkStatus();
    }
    if (!local_status.ok()) {
        RTP_LLM_LOG_ERROR(
            "speculative target %s failed on TP rank %d: %s", phase, tp_rank_, local_status.ToString().c_str());
    }
    rollbackSpeculativeTargetStateOrFailStop(phase);
    // Keep the externally visible status rank-symmetric; the failing rank's
    // detailed cause is logged above.
    return absl::InternalError(std::string("speculative target ") + phase + " failed on at least one TP rank");
}

absl::Status MtpExecutor::rendezvousSpeculativeTargetSamplingStatus(const absl::Status& local_status) {
    return rendezvousSpeculativeTargetPhaseStatus(local_status, "sampling/cap");
}

absl::Status MtpExecutor::prepareAndCommitSpeculativeTargetState(
    torch::Tensor& accept_len, size_t batch_size, bool is_fake_stream,
    std::shared_future<absl::Status>* pending_commit,
    std::shared_future<absl::Status>* pending_verdict) {
    if (model_ == nullptr || !model_->hasSpeculativeTargetCommitHooks()) {
        return absl::OkStatus();
    }
    if (is_fake_stream) {
        // DP idle batches must run forward collectives, but their zero block
        // tables name no persistent state. Release even graph-owned stages on
        // every TP rank without preparing destination writes.
        rollbackSpeculativeTargetStateOrFailStop("fake stream");
        return absl::OkStatus();
    }

    const auto  cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    std::string local_validation_error;
    try {
        if (isTpRank0()) {
            const bool valid = accept_len.defined() && accept_len.is_cuda() && accept_len.scalar_type() == torch::kInt32
                               && accept_len.dim() == 1 && accept_len.numel() == static_cast<int64_t>(batch_size);
            if (!valid) {
                std::ostringstream message;
                message << "requires CUDA int32 accept_len [B], got defined=" << accept_len.defined()
                        << " cuda=" << (accept_len.defined() && accept_len.is_cuda())
                        << " dtype=" << (accept_len.defined() ? static_cast<int>(accept_len.scalar_type()) : -1)
                        << " dim=" << (accept_len.defined() ? accept_len.dim() : -1)
                        << " numel=" << (accept_len.defined() ? accept_len.numel() : -1) << " batch=" << batch_size;
                local_validation_error = message.str();
            } else {
                accept_len = accept_len.contiguous();
            }
        } else {
            accept_len = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
        }
    } catch (const std::exception& e) {
        local_validation_error = std::string("accept_len validation/allocation threw: ") + e.what();
    } catch (...) {
        local_validation_error = "accept_len validation/allocation threw an unknown exception";
    }

    // Rank 0 validates the sampler result while peers allocate receive
    // storage. Every rank rendezvous here before any rank can enter broadcast.
    const bool globally_valid = reduceSpeculativeTargetPrepareStatus(local_validation_error.empty());
    if (!globally_valid) {
        if (!local_validation_error.empty()) {
            RTP_LLM_LOG_ERROR("speculative target accept_len validation failed on TP rank %d: %s",
                              tp_rank_,
                              local_validation_error.c_str());
        }
        rollbackSpeculativeTargetStateOrFailStop("accept_len validation");
        return absl::InvalidArgumentError("speculative target accept_len validation failed on at least one TP rank");
    }

    // Rejection sampling and every logits-processor cap run only on TP rank 0.
    // Publish that final device tensor before any rank chooses side-state
    // candidates. The collective is ordered on the current CUDA stream after
    // the cap kernels.
    if (parallelism_config_.tp_size > 1) {
        execBroadcast({{accept_len}, 0});
    }

    // Keep the accepted-length broadcast on the engine stream so the target
    // commit worker and draft extend cannot reorder TP device collectives.
    if (pending_commit && target_commit_runner_) {
        auto accept_ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        auto commit_done  = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        accept_ready->record(cuda_graph::graphGetCurrentStream());
        pending_target_commit_event_ = commit_done;
        const bool use_async_verdict = (pending_verdict != nullptr) && target_verdict_runner_.has_value()
                                       && model_->supportsAsyncSpeculativeTargetVerdict();
        auto verdict_promise = use_async_verdict ? std::make_shared<std::promise<absl::Status>>() : nullptr;
        if (use_async_verdict) {
            *pending_verdict = verdict_promise->get_future().share();
        }
        auto task = std::make_shared<std::packaged_task<absl::Status()>>(
            [this, accept_len, accept_ready, commit_done, use_async_verdict, verdict_promise]() {
                accept_ready->block(cuda_graph::graphGetCurrentStream());
                auto status = commitSpeculativeTargetState(accept_len, use_async_verdict);
                commit_done->record(cuda_graph::graphGetCurrentStream());
                if (use_async_verdict) {
                    if (!status.ok()) {
                        verdict_promise->set_value(status);
                    } else {
                        target_verdict_runner_->launch([this, verdict_promise]() mutable {
                            try {
                                verdict_promise->set_value(settleSpeculativeTargetVerdict());
                            } catch (const std::exception& e) {
                                verdict_promise->set_value(
                                    absl::InternalError(std::string("speculative target verdict task threw: ") + e.what()));
                            } catch (...) {
                                verdict_promise->set_value(
                                    absl::InternalError("speculative target verdict task threw unknown exception"));
                            }
                        });
                    }
                }
                return status;
            });
        *pending_commit = task->get_future().share();
        if (!use_async_verdict && pending_verdict) {
            *pending_verdict = *pending_commit;
        }
        target_commit_runner_->launch([task]() { (*task)(); });
        return absl::OkStatus();
    }
    pending_target_commit_event_.reset();
    return commitSpeculativeTargetState(accept_len, false);
}

absl::Status MtpExecutor::waitPendingTargetCommit() {
    if (!pending_target_commit_.valid()) {
        pending_target_commit_event_.reset();
        return absl::OkStatus();
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_previous_target_commit)");
    auto completion = std::exchange(pending_target_commit_, {});
    pending_target_commit_event_.reset();
    // Both consumers see the same exception/status; neither consumes the
    // other thread's error. Commit completes its GPU writes (or stream-ordered
    // predicated enqueue) before readiness.
    auto status = completion.get();
    target_commit_runner_->sync(cuda_graph::graphGetCurrentStream());
    return status;
}

absl::Status MtpExecutor::waitPendingTargetVerdict() {
    if (!pending_target_verdict_.valid()) {
        return absl::OkStatus();
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_previous_target_verdict)");
    auto completion = std::exchange(pending_target_verdict_, {});
    auto status     = completion.get();
    if (target_verdict_runner_) {
        target_verdict_runner_->sync(cuda_graph::graphGetCurrentStream());
    }
    return status;
}

absl::Status MtpExecutor::waitPendingTargetCommitAndVerdict() {
    auto commit_status  = waitPendingTargetCommit();
    auto verdict_status = waitPendingTargetVerdict();
    if (!commit_status.ok()) {
        return commit_status;
    }
    return verdict_status;
}

absl::Status MtpExecutor::settleSpeculativeTargetVerdict() {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(settle_target_verdict)");
    std::string local_error;
    try {
        local_error = model_->settleSpeculativeTargetVerdict();
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("speculative target verdict threw on TP rank %d: %s", tp_rank_, e.what());
        local_error = std::string("verdict threw: ") + e.what();
    } catch (...) {
        RTP_LLM_LOG_ERROR("speculative target verdict threw on TP rank %d: unknown exception", tp_rank_);
        local_error = "verdict threw an unknown exception";
    }
    const bool global_ok = reduceSpeculativeTargetVerdictStatus(local_error.empty());
    if (!global_ok) {
        std::string message = "speculative target side-state verdict failed on at least one TP rank";
        if (!local_error.empty()) {
            message += "; local error: " + local_error;
        }
        return absl::InternalError(message);
    }
    return absl::OkStatus();
}

absl::Status MtpExecutor::commitSpeculativeTargetState(const torch::Tensor& accept_len, bool defer_verdict) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(apply_target_side_state)");
    std::string local_error;
    try {
        local_error = model_->prepareSpeculativeTargetCommit(accept_len, defer_verdict);
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("speculative target commit prepare threw on TP rank %d: %s", tp_rank_, e.what());
        local_error = std::string("prepare threw: ") + e.what();
    } catch (...) {
        RTP_LLM_LOG_ERROR("speculative target commit prepare threw on TP rank %d: unknown exception", tp_rank_);
        local_error = "prepare threw an unknown exception";
    }
    // A local native-model exception must not skip the one status reduction
    // that every TP rank enters for this verification step.
    const bool global_ok = reduceSpeculativeTargetPrepareStatus(local_error.empty());
    if (!global_ok) {
        rollbackSpeculativeTargetStateOrFailStop("prepare");
        std::string message = "speculative target side-state commit prepare failed on at least one TP rank";
        if (!local_error.empty()) {
            message += "; local error: " + local_error;
        }
        return absl::InternalError(message);
    }

    // Commit is tentative until every rank reports success. Implementations
    // retain their originals so a peer failure can roll this rank back.
    std::string local_commit_error;
    try {
        local_commit_error = model_->finishSpeculativeTargetCommit(true);
    } catch (const std::exception& e) {
        local_commit_error = std::string("commit threw: ") + e.what();
    } catch (...) {
        local_commit_error = "commit threw an unknown exception";
    }
    const bool global_commit_ok = reduceSpeculativeTargetPrepareStatus(local_commit_error.empty());
    if (!global_commit_ok) {
        rollbackSpeculativeTargetStateOrFailStop("commit");
        std::string message = "speculative target side-state commit failed on at least one TP rank";
        if (!local_commit_error.empty()) {
            message += "; local error: " + local_commit_error;
        }
        return absl::InternalError(message);
    }

    std::string local_finalize_error;
    try {
        local_finalize_error = model_->finalizeSpeculativeTargetCommit();
    } catch (const std::exception& e) {
        local_finalize_error = std::string("finalize threw: ") + e.what();
    } catch (...) {
        local_finalize_error = "finalize threw an unknown exception";
    }
    const bool global_finalize_ok = reduceSpeculativeTargetPrepareStatus(local_finalize_error.empty());
    if (!global_finalize_ok) {
        RTP_LLM_LOG_ERROR("speculative target finalize failed on at least one TP rank; local error: %s",
                          local_finalize_error.c_str());
        // Commit was globally successful, so rollback is no longer legal;
        // fail-stop all ranks after consensus instead of entering another
        // transaction with an ambiguous retained undo log.
        std::terminate();
    }
    return absl::OkStatus();
}

SpecLogitsVerifyRunner::LaunchResult
MtpExecutor::buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                         const torch::Tensor&                draft_tokens,
                                         std::shared_ptr<torch::Event>       draft_tokens_ready_event) {
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams            = streams.size();
    task.propose_step             = static_cast<int>(propose_step_);
    task.vocab_size               = vocab_size_;
    task.draft_tokens             = draft_tokens;
    task.draft_tokens_ready_event = std::move(draft_tokens_ready_event);

    size_t stream_idx = 0;
    for (const auto& stream : streams) {
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor && processor->mtpCapability().mode == MtpProcessorMode::SPEC_VERIFY) {
                task.active.push_back({processor, stream_idx});
            }
        }
        ++stream_idx;
    }

    if (task.active.empty()) {
        return {};
    }
    return spec_logits_verify_runner_->run(task);
}

void MtpExecutor::debugCheckLinearBlockMapAtKernelRead(const GptModelInputs& model_input,
                                                       const StreamGroups&   stream_groups) const {
    // Diagnose causal_conv1d_update IMA: it reads block_map[(seq_len - 2) / SBP].
    // Host-check before forward captures NULL slots without GPU coredumps.
    static const bool always_print = debugTargetVerifyInputEnabled();

    if (!model_input.kv_cache_kernel_block_id.defined() || !model_input.sequence_lengths.defined()) {
        return;
    }
    if (cache_manager_ == nullptr) {
        return;
    }
    const int sbp = static_cast<int>(cache_manager_->cacheConfig().seq_size_per_block);
    if (sbp <= 0) {
        return;
    }

    auto seq_len_cpu  = model_input.sequence_lengths.to(torch::kCPU);
    auto block_id_cpu = model_input.kv_cache_kernel_block_id.to(torch::kCPU);
    if (seq_len_cpu.scalar_type() != torch::kInt32 || block_id_cpu.scalar_type() != torch::kInt32) {
        return;
    }
    if (block_id_cpu.dim() != 3) {
        return;
    }

    const auto    all_streams = stream_groups.allStreams();
    const int64_t group_dim   = block_id_cpu.size(0);
    const int64_t batch_dim   = block_id_cpu.size(1);
    const int64_t max_blocks  = block_id_cpu.size(2);
    const int     batch       = static_cast<int>(seq_len_cpu.numel());

    auto dump_row = [&](int64_t g, int64_t b) {
        std::ostringstream oss;
        oss << "[";
        auto row = block_id_cpu.select(0, g).select(0, b);
        for (int64_t i = 0; i < row.size(0); ++i) {
            oss << row[i].item<int32_t>();
            if (i + 1 < row.size(0))
                oss << ",";
        }
        oss << "]";
        return oss.str();
    };

    const auto*        sl         = seq_len_cpu.data_ptr<int32_t>();
    bool               found_null = false;
    std::ostringstream summary;
    summary << "[debug-target-verify] batch=" << batch << " sbp=" << sbp << " group_dim=" << group_dim
            << " batch_dim=" << batch_dim << " max_blocks=" << max_blocks;
    auto stream_it = all_streams.begin();
    for (int b = 0; b < batch && b < batch_dim; ++b) {
        const int seq_len   = sl[b];
        const int read_off  = (seq_len - 2) / sbp;
        int64_t   stream_id = -1;
        if (stream_it != all_streams.end()) {
            if (*stream_it) {
                stream_id = (*stream_it)->streamId();
            }
            ++stream_it;
        }
        for (int64_t g = 0; g < group_dim; ++g) {
            std::string row_dump;
            if (always_print || (read_off >= 0 && read_off < max_blocks)) {
                row_dump = dump_row(g, b);
            }
            if (read_off < 0 || read_off >= max_blocks) {
                RTP_LLM_LOG_ERROR(
                    "[debug-target-verify] OOB read_off batch=%d stream=%ld group=%ld seq_len=%d read_off=%d max_blocks=%ld row=%s",
                    b,
                    stream_id,
                    g,
                    seq_len,
                    read_off,
                    max_blocks,
                    dump_row(g, b).c_str());
                found_null = true;
                continue;
            }
            const int32_t bid = block_id_cpu.select(0, g).select(0, b).index({read_off}).item<int32_t>();
            if (always_print) {
                summary << "\n  batch=" << b << " stream=" << stream_id << " group=" << g << " seq_len=" << seq_len
                        << " read_off=" << read_off << " bid=" << bid << " row=" << row_dump;
            }
            if (bid == -1) {
                RTP_LLM_LOG_ERROR(
                    "[debug-target-verify] NULL block_id at kernel read batch=%d stream=%ld group=%ld seq_len=%d read_off=%d row=%s",
                    b,
                    stream_id,
                    g,
                    seq_len,
                    read_off,
                    row_dump.c_str());
                found_null = true;
            }
        }
    }
    if (always_print) {
        RTP_LLM_LOG_INFO("%s", summary.str().c_str());
    }
    RTP_LLM_CHECK_WITH_INFO(!found_null,
                            "linear cache NULL at kernel read position — see [debug-target-verify] log lines above");
}

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_post_rejection)");
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    /** DSpARK COMMIT reuses verify inputs and rank-local features. */
    if (!is_block_draft_) {
        const auto layout = batch_stream_processor_->draftInputLayout();
        mtp::syncDraftPrefillAfterVerify(model_input, layout, parallelism_config_);
    }
    mtp::applyCacheStrideToModelInput(model_input, mtp_cache_cfg);
}

GptModelOutputs MtpExecutor::runDSparkProposeForward(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_propose_forward)");
    maybePrintModelInput(model_input, "decode dspark propose model");
    model_input.is_target_verify = true;
    ensureModelInputsOnCuda(model_input, "decode.dspark_propose_forward");
    return draft_model_->forward(model_input);
}

SamplerOutput MtpExecutor::sampleDSparkDraft(const StreamGroups&  stream_groups,
                                             const torch::Tensor& base_logits,
                                             const torch::Tensor& anchors,
                                             const torch::Tensor& confidence_hidden_logits) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_draft_sample)");
    const auto batch_size = static_cast<int64_t>(stream_groups.size());
    auto       temperature_cpu =
        torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true));
    auto    top_k_cpu = torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    auto    top_p_cpu = torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true));
    auto*   temperatures                 = temperature_cpu.data_ptr<float>();
    auto*   top_ks                       = top_k_cpu.data_ptr<int32_t>();
    auto*   top_ps                       = top_p_cpu.data_ptr<float>();
    int64_t row                          = 0;
    bool    batch_all_greedy             = true;
    bool    has_top_k                    = false;
    bool    has_top_p                    = false;
    int     joint_max_top_k              = 0;
    bool    all_small_explicit_top_k     = true;
    constexpr float kMinDraftTemperature = 1.0e-6f;
    for (const auto& stream : stream_groups.allStreams()) {
        // DSpARK admission is configuration-defined. needTilingForSampling()
        // consults mutable output-token history and must not be called while
        // the prior asynchronous commit owns that history.
        RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                "DSpARK does not support tiled or beam sampling");
        const auto config = stream->generateConfig();
        if (!std::isfinite(config->temperature) || config->temperature < 0.0f) {
            RTP_LLM_LOG_WARNING("DSpARK received invalid sampling temperature=%g for stream=%ld; using 1.0",
                                config->temperature,
                                stream->streamId());
            config->temperature = 1.0f;
        }
        // Greedy requests (do_sample=false or top_k=1) take the target's argmax
        // and the rejection rule accepts a draft token only on exact match, so
        // concentrate draft q near its maxima to improve acceptance. Tiny
        // temperature can retain ties; all-greedy batches use first argmax.
        // Only stochastic requests use the request temperature.
        const bool stochastic = config->stochastic();
        temperatures[row]     = stochastic ? std::max(config->temperature, kMinDraftTemperature) : kMinDraftTemperature;
        top_ks[row]           = config->top_k > 0 ? config->top_k : 1 << 30;
        top_ps[row]           = std::abs(config->top_p) < 1e-7f ? 1.0f : config->top_p;
        has_top_k             = has_top_k || config->top_k > 0;
        has_top_p             = has_top_p || std::abs(top_ps[row] - 1.0f) >= 1e-7f;
        all_small_explicit_top_k = all_small_explicit_top_k && config->top_k >= 2 && config->top_k <= 512;
        joint_max_top_k          = std::max(joint_max_top_k, config->top_k);
        ++row;
        batch_all_greedy = batch_all_greedy && !stochastic;
    }
    buffer_holder_.hold_host(temperature_cpu);
    buffer_holder_.hold_host(top_k_cpu);
    buffer_holder_.hold_host(top_p_cpu);
    int        force_topk     = speculative::dsparkForceTopK();
    const bool mixed_sampling = speculative::dsparkHasMixedSamplingParams(stream_groups.allStreams());
    // Mixed requests use the fixed candidate cap, including explicit top-k
    // above that cap. Pure explicit top-k keeps the full-vocabulary path.
    const bool compact_pure_path  = !has_top_k;
    const bool compact_mixed_path = mixed_sampling;
    if (force_topk >= static_cast<int>(draft_vocab_size_) || d2t_map_.defined()
        || (!compact_mixed_path && !compact_pure_path)) {
        force_topk = 0;
    }
    if (force_topk > 0 && compact_mixed_path) {
        for (int64_t i = 0; i < batch_size; ++i) {
            top_ks[i] = std::min(top_ks[i], force_topk);
        }
    }
    bool exact_joint_device = false;
#if USING_CUDA
    if (force_topk == 0 && has_top_k && has_top_p && all_small_explicit_top_k) {
        const auto* properties = at::cuda::getDeviceProperties(base_logits.get_device());
        exact_joint_device     = properties->major == 10 && (properties->minor == 0 || properties->minor == 3);
    }
#endif
    auto temperature = temperature_cpu.to(base_logits.device(), /*non_blocking=*/true);
    auto top_k       = has_top_k ? top_k_cpu.to(base_logits.device(), /*non_blocking=*/true) : torch::Tensor();
    auto top_p       = top_p_cpu.to(base_logits.device(), /*non_blocking=*/true);
    return speculative_sampler_->sampleDSparkDraft(
        base_logits,
        anchors,
        temperature,
        top_k,
        top_p,
        dspark_markov_w1_,
        dspark_markov_w2_,
        draft_vocab_size_,
        batch_all_greedy,
        force_topk,
        force_topk == 0 && exact_joint_device && draft_vocab_size_ >= 512 && draft_vocab_size_ % 256 == 0 ?
            joint_max_top_k :
            0,
        /*copy_token_ids=*/false,
        confidence_hidden_logits,
        confidence_hidden_logits.defined() ? dspark_confidence_head_ : torch::Tensor(),
        dspark_confidence_temperature_);
}

MtpExecutor::DSparkVerifyPlan MtpExecutor::prepareDSparkVerifyPlan(const StreamGroups& stream_groups) {
    DSparkVerifyPlan plan;
    if (dspark_confidence_mode_ != "bounded" || dspark_verify_budget_ < 0
        || (!dspark_adaptive_budget_ && dspark_verify_budget_ == static_cast<int64_t>(propose_step_))
        || stream_groups.size() == 0) {
        return plan;
    }
    consumeDSparkBudgetObservations();
    // Freeze the budget and identity order before any proposal draw.
    //
    // A seeded stream takes the same bounded budget as every other stream. The
    // seed pins sampling, not the verification width: acceptance draws are
    // keyed by (seed, absolute position) in SpeculativeSampler, so the budget
    // cannot move a draw to a different position. Forcing such a batch to full
    // width used to be the only way to keep a seed stable, and it also meant a
    // single seeded request aborted the whole batch whenever the fixed budget
    // bank had no full-width graph to replay.
    std::vector<std::pair<int64_t, int64_t>> identities;
    identities.reserve(stream_groups.size());
    for (const auto& stream : stream_groups.allStreams()) {
        identities.emplace_back(stream->streamId(), static_cast<int64_t>(identities.size()));
        plan.request_ids.push_back(stream->streamId());
    }
    std::sort(identities.begin(), identities.end());
    for (size_t i = 0; i < identities.size(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(i == 0 || identities[i - 1].first != identities[i].first,
                                "bounded DSpARK requires unique active request identities");
        plan.stable_order.push_back(identities[i].second);
    }
    RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ <= static_cast<int64_t>(propose_step_),
                            "DSpARK draft budget exceeds proposal width");
    RTP_LLM_CHECK_WITH_INFO(static_cast<size_t>(stream_groups.size())
                                <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) / propose_step_,
                            "DSpARK batch draft budget overflow");
    plan.budget_per_request = static_cast<int>(dspark_verify_budget_);
    if (dspark_adaptive_budget_) {
        const auto decision     = dspark_adaptive_budget_->choose(plan.request_ids);
        plan.budget_per_request = decision.budget_per_request;
        if (dspark_last_budget_batch_ != static_cast<int64_t>(stream_groups.size())
            || dspark_last_budget_ != plan.budget_per_request) {
            RTP_LLM_LOG_INFO("[dspark-budget] batch=%zu gamma=%zu budget=%d draft_rows=%ld query_rows=%ld "
                             "exploring=%d expected_tokens=%.4f estimated_round_ms=%.4f capture_budget=%ld",
                             stream_groups.size(),
                             propose_step_,
                             plan.budget_per_request,
                             decision.total_draft_budget,
                             static_cast<int64_t>(stream_groups.size()) + decision.total_draft_budget,
                             decision.exploring,
                             decision.expected_tokens,
                             decision.estimated_ms,
                             dspark_verify_budget_);
            dspark_last_budget_batch_ = stream_groups.size();
            dspark_last_budget_       = plan.budget_per_request;
        }
    }
    // Full-width decisions retain the original dense sampler/model path.
    plan.draft_budget = plan.budget_per_request == static_cast<int64_t>(propose_step_) ?
                            -1 :
                            static_cast<int64_t>(stream_groups.size()) * plan.budget_per_request;
    if (dspark_packed_verify_ && !dspark_adaptive_budget_) {
        const auto target = model_->capturedDSparkCapacity(stream_groups.size());
        const auto commit = sp_prefill_draft_model_ ?
                                sp_prefill_draft_model_->capturedDSparkCapacity(stream_groups.size()) :
                                std::nullopt;
        if (target || commit) {
            RTP_LLM_CHECK_WITH_INFO(target && commit && *target == *commit,
                                    "DSpARK target/commit captured capacity must agree before proposal");
            plan.capacity = makeDSparkCapacityPlan(*target, stream_groups.size(), propose_step_);
            RTP_LLM_CHECK_WITH_INFO(plan.capacity.has_value(), "DSpARK captured capacity is invalid");
            plan.draft_budget = plan.capacity->draftBudget();
        }
    }
    return plan;
}

MtpExecutor::DSparkVerifyPlan MtpExecutor::runDSparkProposal(GptModelInputs&         proposal_input,
                                                             const StreamGroups&     stream_groups,
                                                             const DSparkRoundState& round_state,
                                                             SamplerOutput&          draft_sampler_output,
                                                             int64_t&                model_forward_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.dspark_model_decode(batch_size=%zu)",
                                  proposal_input.input_lengths.size(0));

    auto verify_plan =
        isTpRank0() && !proposal_input.is_fake_stream ? prepareDSparkVerifyPlan(stream_groups) : DSparkVerifyPlan{};
    // An idle DP rank still participates in proposal/target/commit collectives.
    // Give only a purely fake decode batch the captured packed geometry. Its
    // lengths are fixed before proposal and do not depend on fake confidence;
    // real requests keep their planner, including seeded ones.
    const int64_t fake_draft_budget = [&]() -> int64_t {
        if (!isTpRank0() || !dspark_packed_verify_ || dspark_confidence_mode_ != "bounded"
            || role_type_ != RoleType::DECODE || !proposal_input.is_fake_stream || dspark_verify_budget_ < 0
            || dspark_verify_budget_ >= static_cast<int64_t>(propose_step_)) {
            return -1;
        }
        const auto streams = stream_groups.allStreams();
        return !streams.empty()
                       && std::all_of(
                           streams.begin(), streams.end(), [](const auto& stream) { return stream->isFakeStream(); }) ?
                   dspark_verify_budget_ :
                   -1;
    }();

    const auto& draft_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    mtp::applyCacheStrideToModelInput(proposal_input, draft_cache_cfg);
    // Only real, unseeded adaptive rounds produce observations. Bound pending
    // pinned buffers and use query() later instead of synchronizing this path.
    if (dspark_adaptive_budget_ && verify_plan.budget_per_request >= 0 && dspark_budget_observations_.size() < 8) {
        verify_plan.start_event = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
        verify_plan.start_event->record(cuda_graph::graphGetCurrentStream());
    }
    int64_t start_time_us  = autil::TimeUtility::currentTimeInMicroSeconds();
    auto    propose_output = runDSparkProposeForward(proposal_input);
    model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;

    if (isTpRank0()) {
        RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off"
                                    || propose_output.dspark_confidence_hidden_logits.defined(),
                                "enabled DSpark confidence requires proposal hidden logits");
        draft_sampler_output = is_dflash_ ? speculative_sampler_->sampleDFlashDraft(
                                                propose_output.logits, stream_groups.allStreams(), draft_vocab_size_) :
                                            sampleDSparkDraft(stream_groups,
                                                              propose_output.logits,
                                                              round_state.anchors,
                                                              dspark_confidence_mode_ != "off" ?
                                                                  propose_output.dspark_confidence_hidden_logits :
                                                                  torch::Tensor());
        if (fake_draft_budget >= 0) {
            verify_plan.draft_budget                 = proposal_input.input_lengths.size(0) * fake_draft_budget;
            draft_sampler_output.valid_draft_lengths = torch::full({proposal_input.input_lengths.size(0)},
                                                                   fake_draft_budget,
                                                                   round_state.anchors.options().dtype(torch::kInt32));
        } else if (verify_plan.draft_budget >= 0 && !dspark_packed_verify_) {
            // Packed verification plans prefixes together with its final
            // inputs in prepareDSparkBoundedTargetVerifyModelInput. The host
            // budget and identity order were already frozen before sampling.
            auto order_cpu = torch::tensor(verify_plan.stable_order, torch::kInt64).pin_memory();
            buffer_holder_.hold_host(order_cpu);
            auto order = order_cpu.to(draft_sampler_output.confidence_rates.device(), /*non_blocking=*/true);
            draft_sampler_output.valid_draft_lengths = speculative::SpeculativeSampler::buildValidDraftLengths(
                draft_sampler_output.confidence_rates, order, verify_plan.draft_budget);
        }
    }
    return verify_plan;
}

void MtpExecutor::consumeDSparkBudgetObservations() {
    if (!dspark_adaptive_budget_) {
        return;
    }
    while (!dspark_budget_observations_.empty()) {
        auto& observation = dspark_budget_observations_.front();
        if (!observation.ready_event->query()) {
            break;
        }
        const double elapsed_ms = observation.start_event->elapsedTime(*observation.finish_event);
        dspark_adaptive_budget_->observeCost(
            observation.request_ids.size(), observation.budget_per_request, elapsed_ms);
        std::vector<std::vector<float>> rates(observation.request_ids.size(), std::vector<float>(propose_step_));
        const auto*                     values = observation.confidence_cpu.data_ptr<float>();
        for (size_t row = 0; row < rates.size(); ++row) {
            std::copy_n(values + row * propose_step_, propose_step_, rates[row].begin());
        }
        dspark_adaptive_budget_->observeConfidence(observation.request_ids, rates);
        RTP_LLM_LOG_DEBUG("[dspark-budget] observed batch=%zu budget=%d round_ms=%.4f",
                          observation.request_ids.size(),
                          observation.budget_per_request,
                          elapsed_ms);
        dspark_budget_observations_.pop_front();
    }
}

void MtpExecutor::stageDSparkBudgetObservation(const DSparkVerifyPlan&       plan,
                                               const torch::Tensor&          confidence_rates,
                                               std::shared_ptr<torch::Event> finish_event) {
    RTP_LLM_CHECK_WITH_INFO(confidence_rates.defined() && confidence_rates.dim() == 2
                                && confidence_rates.size(0) == static_cast<int64_t>(plan.request_ids.size())
                                && confidence_rates.size(1) == static_cast<int64_t>(propose_step_)
                                && confidence_rates.scalar_type() == torch::kFloat32,
                            "Adaptive DSpARK observation requires per-request FP32 confidence rates");
    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
    finish_event->block(collect_metrics_stream_);
    recordSpecTensorUseOnCurrentStream(confidence_rates);
    auto cpu =
        torch::empty(confidence_rates.sizes(), confidence_rates.options().device(torch::kCPU).pinned_memory(true));
    cpu.copy_(confidence_rates, /*non_blocking=*/true);
    auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(collect_metrics_stream_);
    dspark_budget_observations_.push_back({plan.request_ids,
                                           plan.budget_per_request,
                                           std::move(cpu),
                                           plan.start_event,
                                           std::move(finish_event),
                                           std::move(ready)});
}

GptModelOutputs MtpExecutor::runDraftPrefillForward(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_forward)");
    maybePrintModelInput(model_input, "decode post draft model");
    model_input.is_target_verify = is_block_draft_;
    // Tensor-only post-rejection broadcasts do not carry control flags. Set
    // the phase on every TP rank, matching asynchronous preparation above.
    model_input.is_draft_extend = !is_block_draft_;
    ensureModelInputsOnCuda(model_input, "decode.draft_prefill_forward");
    // Use sp_prefill_draft_model_ if CUDA graph is enabled, otherwise use draft_model_.
    auto* draft_prefill_model = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    RTP_LLM_CHECK_WITH_INFO(draft_prefill_model != nullptr, "commit model is null before forward");
    const bool prepare_forked = std::exchange(draft_prefill_prepare_forked_, false);
    if (speculativeTargetTransactionsEnabled() && !prepare_forked) {
        // The compact host path depends on the accepted lengths. The device
        // path already joined preparation of the immutable dense geometry.
        draft_prefill_model->prepareAttentionInputs(model_input);
    }
    auto draft_prefill_model_output = draft_prefill_model->forward(model_input);
    // Ordinary MTP chains this output into the next autoregressive draft step.
    if (!is_block_draft_) {
        mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_prefill_model_output, *draft_prefill_model);
    }
    if (mtp_indexer_share_enabled_) {
        draft_prefill_model_output.mtp_indexer_topk =
            draft_prefill_model->snapshotMtpIndexerTopk(model_input.input_lengths.size(0)).clone();
    }
    return draft_prefill_model_output;
}

torch::Tensor MtpExecutor::snapshotConfidenceValidLengths(const torch::Tensor&                        draft_lengths,
                                                          const SpecLogitsVerifyRunner::LaunchResult& verify_result,
                                                          const c10::Device&                          device,
                                                          torch::Event&                               ready_event) {
    auto cap = verify_result.spec_cap_gpu.defined() ? verify_result.spec_cap_gpu : verify_result.spec_cap_cpu;
    if (!cap.defined()) {
        return draft_lengths;
    }
    if (verify_result.ready_event) {
        verify_result.ready_event->block(cuda_graph::graphGetCurrentStream());
    }
    // The verifier reuses cap storage next round. Metrics run on a separate
    // stream, so allocator recordStream alone cannot protect this pooled data.
    // Own a round-local snapshot and extend the verifier's consumption event
    // through the copy before allowing its scratch buffers to be overwritten.
    if (cap.is_cuda()) {
        recordSpecTensorUseOnCurrentStream(cap);
        cap = cap.clone();
    } else {
        cap = snapshotMutableHostInput(cap, buffer_holder_).to(device, /*non_blocking=*/true);
    }
    if (verify_result.consumed_event) {
        verify_result.consumed_event->record(cuda_graph::graphGetCurrentStream());
    }
    auto lengths = draft_lengths.defined() ? torch::minimum(draft_lengths, cap) : cap;
    ready_event.record(cuda_graph::graphGetCurrentStream());
    return lengths;
}

void MtpExecutor::collectDecodeMetrics(const StreamGroups&                          stream_groups,
                                       torch::Event&                                accept_len_ready_event,
                                       const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                       MtpMetricsCollector&                         metrics_collector,
                                       int64_t                                      model_forward_us,
                                       const torch::Tensor&                         confidence_rates,
                                       const torch::Tensor&                         confidence_valid_lengths,
                                       int64_t                                      verify_draft_token_num) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(collect_metrics)");
    auto& executor_collector  = metrics_collector.executor_collector;
    auto& sp_engine_collector = metrics_collector.sp_engine_collector;

    collectPendingDecodeMetrics(metrics_collector);
    // Capture per-stream priorities in batch order so the staged accept_len
    // rows can be bucketed by priority when they are consumed next step.
    std::vector<int32_t> accept_len_row_priorities;
    accept_len_row_priorities.reserve(stream_groups.size());
    for (const auto& stream : stream_groups.allStreams()) {
        accept_len_row_priorities.push_back(stream->priority());
    }
    const bool staged = stageAcceptLenMetrics(speculative_sampler_output.accept_len,
                                              accept_len_ready_event,
                                              stream_groups.size(),
                                              std::move(accept_len_row_priorities),
                                              verify_draft_token_num);
    if (stream_groups.size() > 0) {
        const int64_t budget                           = verify_draft_token_num >= 0 ? verify_draft_token_num :
                                                                                       static_cast<int64_t>(stream_groups.size() * propose_step_);
        sp_engine_collector.verify_budget              = budget / static_cast<int64_t>(stream_groups.size());
        sp_engine_collector.decided_draft_token_num    = budget;
        sp_engine_collector.acceptance_metrics_dropped = !staged && speculative_sampler_output.accept_len.defined();
    }
    if (staged && confidence_rates.defined() && pending_accept_len_metrics_.back().ready_event) {
        auto& pending = pending_accept_len_metrics_.back();
        // Aggregate on the existing metrics stream. The next iteration reads
        // this small pinned buffer after the same accept-length event; no
        // blocking copy or .item() is added to the current decode path.
        cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
        auto                         eligible_cpu = torch::empty({static_cast<int64_t>(stream_groups.size())},
                                         torch::TensorOptions().dtype(torch::kBool).pinned_memory(true));
        size_t                       row          = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            const bool error = row < speculative_sampler_output.processor_errors.size()
                               && speculative_sampler_output.processor_errors[row].has_value();
            eligible_cpu.data_ptr<bool>()[row++] = !stream->forceSpAccept() && !error;
        }
        pending.host_inputs.push_back(eligible_cpu);
        auto eligible      = eligible_cpu.to(confidence_rates.device(), /*non_blocking=*/true);
        auto valid_lengths = confidence_valid_lengths;
        if (valid_lengths.defined() && !valid_lengths.is_cuda()) {
            auto lengths_cpu =
                torch::empty(valid_lengths.sizes(), valid_lengths.options().dtype(torch::kInt32).pinned_memory(true));
            lengths_cpu.copy_(valid_lengths);
            pending.host_inputs.push_back(lengths_cpu);
            valid_lengths = lengths_cpu.to(confidence_rates.device(), /*non_blocking=*/true);
        }
        if (!valid_lengths.defined()) {
            valid_lengths = torch::full(
                {confidence_rates.size(0)}, confidence_rates.size(1), confidence_rates.options().dtype(torch::kInt32));
        }
        recordSpecTensorUseOnCurrentStream(valid_lengths);
        valid_lengths = valid_lengths.to(torch::kInt32);
        recordSpecTensorUseOnCurrentStream(confidence_rates);
        recordSpecTensorUseOnCurrentStream(speculative_sampler_output.accept_len);
        recordSpecTensorUseOnCurrentStream(valid_lengths);
        pending.confidence_gpu = speculative::SpeculativeSampler::buildConfidenceStats(
            confidence_rates, speculative_sampler_output.accept_len, valid_lengths, eligible);
        pending.confidence_cpu = torch::empty(pending.confidence_gpu.sizes(),
                                              pending.confidence_gpu.options().device(torch::kCPU).pinned_memory(true));
        pending.confidence_cpu.copy_(pending.confidence_gpu, /*non_blocking=*/true);
        pending.confidence_lengths_cpu =
            torch::empty(valid_lengths.sizes(), valid_lengths.options().device(torch::kCPU).pinned_memory(true));
        pending.confidence_lengths_cpu.copy_(valid_lengths, /*non_blocking=*/true);
        pending.ready_event->record(collect_metrics_stream_);
    }
    executor_collector.generate_batch_size = stream_groups.totalModelBatchSize();
    executor_collector.max_seq_len         = stream_groups.maxSeqLen();
    executor_collector.model_forward_us += model_forward_us;

    executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
    executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
    executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;
}

std::shared_ptr<MtpTargetLogprobs> MtpExecutor::launchEarlyMtpTargetLogprobsFinalize(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    MtpTargetLogprobs                            target_logprobs,
    std::shared_ptr<torch::Event>                rejection_event) {
    RTP_LLM_CHECK(target_logprobs.retainsFullLmHeadStorage());

    auto  state              = std::make_shared<MtpTargetLogprobs>(std::move(target_logprobs));
    auto* processor          = batch_stream_processor_.get();
    auto  stream_groups_copy = stream_groups;
    auto  spec_decode_copy   = speculative_sampler_output;

    spec_bookkeeping_runner_.launch([processor,
                                     state,
                                     stream_groups_copy = std::move(stream_groups_copy),
                                     spec_decode_copy   = std::move(spec_decode_copy),
                                     rejection_event    = std::move(rejection_event)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(early_target_logprobs_finalize_worker)");
        if (rejection_event) {
            rejection_event->block(cuda_graph::graphGetCurrentStream());
        }
        processor->finalizeDecodeTargetLogprobs(stream_groups_copy, spec_decode_copy, *state);

        // Clearing raw_logits after enqueue is storage-safe via recordStream,
        // but the caching allocator cannot reuse that full block until the
        // recorded worker-stream use completes. Make completion part of this
        // front task while the main thread executes draft-prefill forward.
        cuda_graph::graphGetCurrentStream().synchronize();
        RTP_LLM_CHECK(state->finalized());
        RTP_LLM_CHECK(!state->retainsFullLmHeadStorage());
    });
    return state;
}

void MtpExecutor::finishEarlyMtpTargetLogprobsFinalize(std::shared_ptr<MtpTargetLogprobs>& early_finalize_state,
                                                       MtpTargetLogprobs&                  target_logprobs) {
    if (!early_finalize_state) {
        return;
    }

    try {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_early_target_logprobs_finalize)");
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        RTP_LLM_CHECK(early_finalize_state->finalized());
        RTP_LLM_CHECK(!early_finalize_state->retainsFullLmHeadStorage());
        target_logprobs = std::move(*early_finalize_state);
        early_finalize_state.reset();
    } catch (...) {
        // Do not let an exception leave the complete LM-head owner attached to
        // a state object that outlives this decode step.
        early_finalize_state.reset();
        throw;
    }
}

absl::Status MtpExecutor::dispatchDecodeOutput(const StreamGroups&                                   stream_groups,
                                               const std::list<GenerateStreamPtr>&                   streams,
                                               const speculative::SpeculativeSamplerOutput&          speculative_sampler_output,
                                               const torch::Tensor&                                  verify_position_ids,
                                               GptModelOutputs                                       draft_prefill_model_output,
                                               SamplerOutput                                         draft_prefill_sampler_output,
                                               const std::optional<LinearReplayInputs>&              linear_replay,
                                               const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                               std::shared_ptr<torch::Event>                         draft_event,
                                               std::vector<GenerateStream::MtpAsyncDeviceState>      next_device_states,
                                               std::shared_ptr<RecordedBatch>                        recorded_batch,
                                               MtpTargetLogprobs                                     target_logprobs,
                                               std::shared_future<absl::Status>                      target_commit,
                                               std::shared_ptr<torch::Event>                         rejection_event,
                                               MtpDecodeDispatchSnapshot                             dispatch_snapshot,
                                               std::shared_ptr<torch::Event>                         snapshot_ready) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output)");
    absl::Status result;
    if (useStreamAsync()) {
        // The worker consumes the staged host result and immutable draft rows;
        // the main thread does not wait for CPU stream bookkeeping.
        result = dispatchDecodeAsync(stream_groups,
                                     speculative_sampler_output,
                                     {std::move(draft_prefill_model_output),
                                      std::move(draft_prefill_sampler_output),
                                      std::move(recorded_batch)},
                                     linear_replay,
                                     replay_rounds,
                                     std::move(draft_event),
                                     std::move(next_device_states),
                                     std::move(target_logprobs),
                                     std::move(target_commit),
                                     std::move(rejection_event),
                                     std::move(dispatch_snapshot),
                                     std::move(snapshot_ready));
    } else {
        MergedOutput draft_prefill_output{
            std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output), std::move(recorded_batch)};
        result = batch_stream_processor_->dispatchDecode(
            stream_groups, speculative_sampler_output, draft_prefill_output, std::move(target_logprobs));
        if (result.ok() && linear_replay) {
            publishLinearReplayWindows(
                stream_groups, *linear_replay, replay_rounds, speculative_sampler_output.accept_len.clone());
        }
        if (result.ok() && useAsyncDeviceState()) {
            publishSyncMtpDeviceState(
                stream_groups, speculative_sampler_output, verify_position_ids, draft_prefill_output);
        } else if (result.ok() && mtp_indexer_share_enabled_) {
            // Indexer reuse is independent of asynchronous device bookkeeping.
            const auto& topk = draft_prefill_output.model_output.mtp_indexer_topk;
            int64_t     row  = 0;
            for (const auto& stream : stream_groups.allStreams()) {
                auto state                 = stream->getMtpAsyncDeviceState();
                state.mtp_indexer_topk_gpu = topk.defined() ? topk.narrow(0, row, 1) : torch::Tensor();
                stream->setMtpAsyncDeviceState(std::move(state));
                ++row;
            }
        }
    }
    return result;
}

void MtpExecutor::releaseAllModelBuffers() {
    // TensorHolder release point (MtpExecutor phase boundary): after the current
    // TP sync/model-input preparation has consumed staged H2D sources, advance
    // the hold window for executor-owned model/sampler staging tensors.
    std::optional<torch::Stream> consumer_stream;
#if USING_CUDA
    if (useStreamAsync() && useDropBroadSync()) {
        consumer_stream = cuda_graph::graphGetCurrentStream();
    }
#endif
    if (consumer_stream) {
        buffer_holder_.release(*consumer_stream);
    } else {
        buffer_holder_.release();
    }
    // PyWrappedModel TensorHolder release points for target/draft model-internal
    // staging buffers.
    model_->releaseBuffers(consumer_stream);
    if (draft_model_) {
        draft_model_->releaseBuffers(consumer_stream);
    }
    if (seed_decode_draft_model_) {
        seed_decode_draft_model_->releaseBuffers(consumer_stream);
    }
    if (sp_prefill_draft_model_) {
        sp_prefill_draft_model_->releaseBuffers(consumer_stream);
    }
}

void MtpExecutor::fenceModelBufferRelease() {
    // Serving: only the previous forward can still be reading the staging
    // buffers that releaseAllModelBuffers() is about to advance. Wait on its
    // event instead of the whole device, then record this step's forward so the
    // next early-return step has something to wait on.
    if (last_forward_event_) {
        last_forward_event_->synchronize();
    }
    last_forward_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    last_forward_event_->record(cuda_graph::graphGetCurrentStream());
}

void MtpExecutor::prepareStreams(const std::list<GenerateStreamPtr>& streams,
                                 std::list<GenerateStreamPtr>&       prefill_streams,
                                 std::list<GenerateStreamPtr>&       decode_streams) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.prepare_streams(stream_size=%zu)", streams.size());

    for (auto& stream : streams) {
        if (isPrefillOnly(stream)) {
            if (role_type_ == RoleType::DECODE) {
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::INVALID_PARAMS, kDecodeRolePrefillOnlyError);
                }
            } else {
                prefill_streams.push_back(stream);
            }
            // Prefill-only performs no sampling, so logits-processor compatibility
            // does not apply to this execution mode.
            continue;
        }

        // Capability compatibility is a stream admission property: reject the
        // single stream instead of failing the whole engine step (main #1006).
        if (auto error = LogitsProcessorFactory::validateMtpCompatibility(stream->getAllLogitsProcessorPtr());
            error.has_value()) {
            stream->reportError(error->code(), error->ToString());
            continue;
        }

        // A steady decode stream may overlap this main-thread preparation
        // with the previous bookkeeping worker. Its score/probability mode and
        // speculative buffer were initialized before the first async round;
        // repeated writes here would race the worker's specUpdate reads/writes.
        const bool use_mtp_snapshot = stream->hasMtpCacheSnapshot();
        const bool is_context       = use_mtp_snapshot ? false : stream->isContextStream();
        if (useStreamAsync() && !stream->hasPendingAsyncBookkeeping()) {
            stream->enableAsyncSpeculativeReserve();
        }

        // split streams into prefill and decode
        if (is_context) {
            prefill_streams.push_back(stream);
        } else {
            if (!use_mtp_snapshot) {
                stream->setScoreLen(propose_step_ + 1);
            }
            if (!use_mtp_snapshot && stream->getSPOutputBuffer() == nullptr && stream->isPerfTest()) {
                auto sp_output_buffer =
                    makeFakeSPOutputBuffer(data_type_, mtp_input_hidden_size_, propose_step_, is_block_draft_);
                stream->setSPOutputBuffer(sp_output_buffer);
            }
            decode_streams.push_back(stream);
        }

        if (!use_mtp_snapshot && stream->getSPOutputBuffer() == nullptr) {
            auto sp_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_output_buffer->tokens = torch::zeros({1, static_cast<int64_t>(is_block_draft_ ? 1 : 2)}, torch::kInt32);

            stream->setSPOutputBuffer(sp_output_buffer);
        }

        // set propose_step
        if (!use_mtp_snapshot) {
            auto sp_output_buffer          = stream->getSPOutputBuffer();
            sp_output_buffer->propose_step = propose_step_;
        }
    }

    const auto reject_mixed_execution_modes = [](std::list<GenerateStreamPtr>& execution_batch) {
        if (!hasMixedExecutionModes(execution_batch)) {
            return;
        }
        for (const auto& stream : execution_batch) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::INVALID_PARAMS, kMixedExecutionModeBatchError);
            }
        }
        // process() still enters the role-required empty prefill/decode steps, which
        // preserves TP collective alignment instead of returning before a collective.
        execution_batch.clear();
    };
    reject_mixed_execution_modes(prefill_streams);
    reject_mixed_execution_modes(decode_streams);
}

void MtpExecutor::beginProfiledWork() {
    if (!profile_work_started_ && before_model_forward_) {
        before_model_forward_();
        profile_work_started_ = true;
    }
}

absl::Status MtpExecutor::process(const ScheduleOutput& schedule_output, int64_t schedule_time_us) {
    const auto& streams = schedule_output.streams;
    // Start only after TP has agreed that this step has model work. Rank 1 may
    // already be waiting in an idle broadcast when the profile RPC arrives.
    // Counting that wait as a step shifts its window relative to rank 0.
    profile_work_started_ = false;
    struct ProfileFinishGuard {
        MtpExecutor* executor;
        ~ProfileFinishGuard() {
            if (executor->profile_work_started_ && executor->after_model_forward_) {
                executor->profile_work_started_ = false;
                try {
                    executor->after_model_forward_();
                } catch (const std::exception& e) {
                    RTP_LLM_LOG_WARNING("MTP profiler finish failed: %s", e.what());
                } catch (...) {
                    RTP_LLM_LOG_WARNING("MTP profiler finish failed with unknown exception");
                }
            }
        }
    } profile_finish_guard{this};
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.process(stream_size=%zu,mtp_step=%zu)", streams.size(), propose_step_);

    const int64_t process_start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    if (schedule_time_us <= 0) {
        schedule_time_us = process_start_time_us;
    }
    MtpMetricsCollector metrics_collector;
    auto tps_active_guard      = tps_reporter_.makeActiveGuard(isKmonMetricReportingEnabled() && metrics_reporter_
                                                          && isTpRank0() && !warm_up_ && !streams.empty());
    auto wall_tps_active_guard = wall_tps_reporter_.makeActiveGuard(isKmonMetricReportingEnabled() && metrics_reporter_
                                                                    && isTpRank0() && !warm_up_ && !streams.empty());

    std::list<GenerateStreamPtr> prefill_streams;
    std::list<GenerateStreamPtr> decode_streams;

    waitPreviousBookkeepingBeforeStreamPreparation(streams);

    // prepare streams
    // The previous prepare task is joined before commit. Its existing stream
    // can upload the next snapshot while the main stream finishes that round.
    auto upload_stream = draft_prefill_prepare_runner_.stream();
    if (upload_stream == static_cast<torch::Stream>(cuda_graph::graphGetCurrentStream())) {
        upload_stream = target_verify_prepare_runner_.stream();
    }
    GenerateStream::flushMtpCacheSnapshotUploads(streams, upload_stream);
    prepareStreams(streams, prefill_streams, decode_streams);

    // step forward
    int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();

    if (role_type_ == RoleType::PREFILL || role_type_ == RoleType::PDFUSION) {
        THROW_IF_STATUS_ERROR(prefillStep(prefill_streams, metrics_collector, schedule_time_us));
    }

    if (role_type_ == RoleType::DECODE || role_type_ == RoleType::PDFUSION) {
        THROW_IF_STATUS_ERROR(decodeStep(decode_streams, metrics_collector));
    }

    metrics_collector.sp_engine_collector.step_latency_us =
        autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;

    // report metrics
    if (isKmonMetricReportingEnabled() && isTpRank0() && !warm_up_ && metrics_collector.not_skip
        && (metrics_reporter_ || metrics_collector.frontend_decode_step)) {
        // decode metrics
        auto& tps_collector       = metrics_collector.tps_collector;
        auto& sp_engine_collector = metrics_collector.sp_engine_collector;
        auto  decode_time         = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
        if (metrics_collector.frontend_decode_step) {
            FrontendMetricUpdate update;
            update.generate_tokens = sp_engine_collector.total_accepted_token_num;
            update.execute_time_us = decode_time;
            if (sp_engine_collector.total_propose_token_num > 0 && sp_engine_collector.total_stream_num > 0
                && sp_engine_collector.total_accepted_token_num > 0) {
                update.sp_tpot_us = sp_engine_collector.estimateTpotUs();
            }
            metrics_collector.frontend_decode_step->publish(update);
        }
        if (sp_engine_collector.total_accepted_token_num) {
            tps_collector.addTokenSize(0,
                                       0,
                                       sp_engine_collector.total_accepted_token_num,
                                       sp_engine_collector.total_accepted_token_num,
                                       decode_time);
            // Bucket the same accepted tokens by priority; bucket sums equal
            // total_accepted_token_num since both come from the staged rows.
            StreamGroups::TokenCountsByPriority accepted_counts_by_priority;
            for (const auto& [priority, accepted_token_num] : metrics_collector.accepted_token_num_by_priority) {
                if (accepted_token_num <= 0) {
                    continue;
                }
                auto& counts    = accepted_counts_by_priority[priority];
                counts.generate = accepted_token_num;
                counts.total    = accepted_token_num;
            }
            tps_collector.addTokenSizeByPriority(accepted_counts_by_priority, decode_time);
        }

        if (metrics_reporter_) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.process(report_metrics)");
            metrics_reporter_->report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(
                nullptr, &metrics_collector.executor_collector);
            tps_reporter_.report(&metrics_collector.tps_collector);
            wall_tps_reporter_.report(&metrics_collector.tps_collector);
            metrics_reporter_->report<RtpLLMSpeculativeEngineMetrics, RtpLLMSpeculativeEngineMetricsCollector>(
                nullptr, &metrics_collector.sp_engine_collector);
        }
    }

    metrics_collector.frontend_decode_step.reset();
    return absl::OkStatus();
}

torch::Tensor MtpExecutor::gatherPreviousTargetTokens(const StreamGroups& stream_groups,
                                                      int64_t             batch_size,
                                                      bool                use_device_state,
                                                      bool&               from_device_state) {
    if (const auto batch = MtpBatchStreamProcessor::publishedDecodeBatch(stream_groups, false)) {
        from_device_state = true;
        return batch->target_tokens;
    }
    const auto all_streams = stream_groups.allStreams();
    const auto cuda_i32    = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    from_device_state      = false;
    if (all_streams.empty()) {
        return torch::empty({batch_size}, cuda_i32);
    }
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(all_streams.size()) == batch_size, "MTP token batch mismatch");
    std::vector<GenerateStream::MtpAsyncDeviceState> states;
    std::vector<torch::Tensor>                       accept_tokens, accept_lengths, selected_tokens;
    states.reserve(batch_size);
    for (const auto& stream : all_streams) {
        auto state = use_device_state ? stream->getMtpAsyncDeviceState() : GenerateStream::MtpAsyncDeviceState{};
        if (state.selected_target_token_gpu.defined()) {
            selected_tokens.push_back(state.selected_target_token_gpu);
        }
        if (state.accept_tokens_gpu.defined() && state.accept_tokens_gpu.is_cuda() && state.accept_len_gpu.defined()
            && state.accept_len_gpu.is_cuda()) {
            accept_tokens.push_back(state.accept_tokens_gpu.reshape({1, -1}));
            accept_lengths.push_back(state.accept_len_gpu.reshape({1}));
        }
        states.push_back(std::move(state));
    }
    if (static_cast<int64_t>(selected_tokens.size()) == batch_size) {
        from_device_state = true;
        return torch::cat(selected_tokens);
    }
    if (static_cast<int64_t>(accept_tokens.size()) == batch_size) {
        // The usual steady batch keeps its single batched GPU gather.
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_device_gather)");
        auto indices      = (torch::cat(accept_lengths).to(torch::kInt64) - 1).reshape({batch_size, 1});
        from_device_state = true;
        return torch::cat(accept_tokens).gather(1, indices).reshape({batch_size}).to(torch::kInt32);
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_host_fallback)");
    auto host_tokens = torch::zeros({batch_size}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    std::vector<torch::Tensor> rows(batch_size);
    int64_t                    row = 0;
    for (const auto& stream : all_streams) {
        const auto& state = states[row];
        if (state.selected_target_token_gpu.defined()) {
            rows[row]         = state.selected_target_token_gpu;
            from_device_state = true;
        } else if (state.accept_tokens_gpu.defined() && state.accept_tokens_gpu.is_cuda()
                   && state.accept_len_gpu.defined() && state.accept_len_gpu.is_cuda()) {
            // A fresh/PD stream must not force other rows to read host buffers
            // still owned by bookkeeping. Their published GPU state is ready.
            auto index        = state.accept_len_gpu.to(torch::kInt64).reshape({1}) - 1;
            rows[row]         = state.accept_tokens_gpu.reshape({-1}).gather(0, index).to(torch::kInt32);
            from_device_state = true;
        } else {
            // Device state is published before the worker starts. Missing both
            // states is an ownership violation, never a reason to add a wait.
            RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping(),
                                    "pending MTP bookkeeping requires published device tokens");
            host_tokens.data_ptr<int32_t>()[row] = stream->getSPOutputBuffer()->tokens.data_ptr<int32_t>()[0];
        }
        ++row;
    }
    auto uploaded = toCudaWithHostHold(host_tokens, buffer_holder_);
    if (!from_device_state) {
        return uploaded;
    }
    for (int64_t i = 0; i < batch_size; ++i) {
        if (!rows[i].defined()) {
            rows[i] = uploaded.narrow(0, i, 1);
        }
    }
    return torch::cat(rows);
}

void MtpExecutor::draftModelDecode(GptModelInputs&       model_input,
                                   const StreamGroups&   stream_groups,
                                   torch::Tensor&        draft_token_ids_t,
                                   int64_t&              model_forward_us,
                                   const GptModelInputs* verify_geometry) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(batch_size=%zu)", model_input.combo_tokens.size(0));

    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    mtp::applyCacheStrideToModelInput(model_input, mtp_cache_cfg);

    std::vector<torch::Tensor> draft_token_columns;
    torch::Tensor              spec_prefix_lengths;

    // update TP > 0 batch_size
    size_t     batch_size       = model_input.combo_tokens.size(0);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       to_cuda_i32_flat = [this, batch_size](const torch::Tensor& tensor) -> torch::Tensor {
        auto tensor_d = toCudaInt32WithHostHold(tensor, buffer_holder_);
        tensor_d      = tensor_d.reshape({static_cast<int64_t>(batch_size)});
        return tensor_d.is_contiguous() ? tensor_d : tensor_d.contiguous();
    };
    spec_prefix_lengths = model_input.prefix_lengths.defined() && model_input.prefix_lengths.numel() > 0 ?
                              toCudaInt32WithHostHold(model_input.prefix_lengths, buffer_holder_) :
                              (model_input.sequence_lengths.defined() ?
                                   toCudaInt32WithHostHold(model_input.sequence_lengths, buffer_holder_) :
                                   torch::Tensor());
    // prefix_lengths belongs to the eventual target verify input. Draft decode
    // attention metadata must be driven only by sequence_lengths.
    model_input.prefix_lengths = torch::empty({0}, cuda_i32);

    torch::Tensor pre_propose_token_t_raw;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_propose_token)");
        // Keep the original propose token tensor alive without cloning; later
        // model_input.combo_tokens assignments do not mutate this storage.
        pre_propose_token_t_raw = to_cuda_i32_flat(model_input.combo_tokens);
    }
    const auto all_streams = stream_groups.allStreams();

    // Seeds remain request-scoped and TP-local. Seed/reuse decode models share
    // MegaMoE communication buffers, so DP peers can independently choose their
    // indexer path while entering the same EP collective. TP peers still agree.
    bool use_seed_graph = false;
    if (mtp_indexer_share_enabled_) {
        std::vector<torch::Tensor> seed_rows;
        bool                       all_seeded = isTpRank0() && all_streams.size() == batch_size;
        if (all_seeded) {
            seed_rows.reserve(batch_size);
            for (const auto& stream : all_streams) {
                const auto& seed = stream->getMtpAsyncDeviceState().mtp_indexer_topk_gpu;
                if (!seed.defined() || !seed.is_cuda() || seed.numel() != mtp_indexer_topk_) {
                    all_seeded = false;
                    break;
                }
                seed_rows.push_back(seed.reshape({1, mtp_indexer_topk_}));
            }
        }
        // Keep graph selection on the host; TP=1 needs no tensor or collective.
        use_seed_graph = !all_seeded;
        if (parallelism_config_.tp_size > 1) {
            auto seed_flag = torch::tensor({isTpRank0() && !all_seeded ? 1 : 0}, torch::kInt32);
            execBroadcastCpu({{seed_flag}, 0});
            use_seed_graph = seed_flag.item<int32_t>() != 0;
        }

        if (!use_seed_graph) {
            torch::Tensor ordered_seed;
            if (isTpRank0()) {
                ordered_seed = torch::cat(seed_rows, 0).contiguous();
            } else {
                ordered_seed = torch::empty({static_cast<int64_t>(batch_size), mtp_indexer_topk_},
                                            torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            }
            if (parallelism_config_.tp_size > 1) {
                execBroadcast({{ordered_seed}, 0});
            }
            draft_model_->loadMtpIndexerTopk(ordered_seed);
        }
    }

    bool pre_target_from_device_state = false;
    auto pre_target_token_t           = gatherPreviousTargetTokens(
        stream_groups, batch_size, useStreamAsync() || useAsyncDeviceState(), pre_target_from_device_state);
    draft_token_columns.push_back(to_cuda_i32_flat(pre_target_token_t));
    draft_token_columns.push_back(pre_propose_token_t_raw);

    // n-1 steps draft model decode
    const size_t decode_steps = propose_step_ - 1;
    for (size_t i = 0; i < decode_steps; ++i) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(loop_iter=%zu)", i);
        RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %zu/%zu start, batch_size %zu", i, decode_steps, batch_size);
        ensureModelInputsOnCuda(model_input, "draft_decode.loop_forward");
        int64_t    start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        ModelBase* active_draft  = i == 0 && use_seed_graph ? seed_decode_draft_model_.get() : draft_model_.get();
        RTP_LLM_CHECK(active_draft != nullptr);
        auto draft_decode_model_output = forwardModel(active_draft, model_input, ModelInputsModelRole::DRAFT);
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        if (draft_decode_model_output.draft_token_ids.defined()) {
            auto tokens = draft_decode_model_output.draft_token_ids;
            RTP_LLM_CHECK_WITH_INFO(i == 0 && tokens.dim() == 2 && tokens.size(0) == batch_size
                                        && tokens.size(1) == propose_step_ - 1,
                                    "captured MTP draft loop returned an invalid proposal shape");
            if (model_input.is_fake_stream) {
                tokens.zero_();
            }
            for (int64_t step = 0; step < tokens.size(1); ++step) {
                draft_token_columns.push_back(tokens.select(1, step).contiguous());
            }
            break;
        }
        mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_decode_model_output, *active_draft);
        RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %zu forward done", i);

        // sample
        auto fast_topk_sampler_output = fast_topk_sampler_->forward(draft_decode_model_output.logits, 1);
        auto draft_token_ids          = fast_topk_sampler_output.token_ids;

        if (model_input.is_fake_stream) {
            draft_token_ids.zero_();
            draft_decode_model_output.all_hidden_states.zero_();
        }

        draft_token_ids = to_cuda_i32_flat(draft_token_ids);
        draft_token_columns.push_back(draft_token_ids);

        // update model input
        if (i + 1 < decode_steps) {
            batch_stream_processor_->updateDecodeDraftModelInput(
                model_input, draft_decode_model_output, draft_token_ids, buffer_holder_);
        }
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_decode_input)");
        // prepare spec decode input
        const auto tokens_per_batch = static_cast<int32_t>(propose_step_ + 1);
        (void)tokens_per_batch;  // consumed only by the USING_CUDA fused path
        torch::Tensor input_lengths;
        torch::Tensor lm_output_indexes;
#if USING_CUDA
        if (tokens_per_batch <= 8) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tokens_metadata_fused)");
            draft_token_ids_t =
                torch::empty({static_cast<int64_t>(batch_size), static_cast<int64_t>(tokens_per_batch)}, cuda_i32);
            if (!verify_geometry) {
                input_lengths     = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
                lm_output_indexes = torch::empty({static_cast<int64_t>(batch_size * tokens_per_batch)}, cuda_i32);
            }
            invokeMtpSpecDecodeTokensMetadataPrepare(draft_token_columns,
                                                     draft_token_ids_t,
                                                     input_lengths,
                                                     lm_output_indexes,
                                                     tokens_per_batch,
                                                     at::cuda::getCurrentCUDAStream().stream());
        } else {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_cat_tokens)");
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            if (!verify_geometry) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_metadata_fused)");
                input_lengths = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
                lm_output_indexes = torch::empty({static_cast<int64_t>(batch_size * tokens_per_batch)}, cuda_i32);
                invokeMtpSpecDecodeMetadataPrepare(
                    input_lengths, lm_output_indexes, tokens_per_batch, at::cuda::getCurrentCUDAStream().stream());
            }
        }
#else
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_lengths_indexes)");
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            if (!verify_geometry) {
                input_lengths = torch::full({(int64_t)batch_size}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
                lm_output_indexes = torch::arange(0, static_cast<int64_t>(batch_size * (propose_step_ + 1)), cuda_i32);
            }
        }
#endif

        model_input.uniform_verify_lengths = true;
        model_input.input_lengths          = verify_geometry ? verify_geometry->input_lengths : std::move(input_lengths);
        model_input.lm_output_indexes =
            verify_geometry ? verify_geometry->lm_output_indexes : std::move(lm_output_indexes);
        model_input.prefix_lengths = verify_geometry ? verify_geometry->prefix_lengths : spec_prefix_lengths;
        model_input.combo_tokens   = draft_token_ids_t.reshape({(int64_t)(batch_size * (propose_step_ + 1))});
        // Non-driver ranks have no stream-local device state, but their TP
        // prefix tensor still supplies the target position receiver's shape
        // and device. Keep that receiver on CUDA before the mixed-rank broadcast.
        const bool device_position_receiver =
            stream_groups.empty() && model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cuda();
        if (verify_geometry) {
            model_input.combo_position_ids      = verify_geometry->combo_position_ids;
            model_input.sequence_lengths_plus_1 = verify_geometry->sequence_lengths_plus_1;
        } else {
            batch_stream_processor_->expandTargetVerifyPositionIds(
                stream_groups,
                model_input,
                (pre_target_from_device_state || device_position_receiver) ? model_input.prefix_lengths :
                                                                             torch::Tensor());
        }
        model_input.sequence_lengths =
            torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true));
        model_input.last_hidden_states = torch::Tensor();
        ensureModelInputsOnCuda(model_input, "draft_decode.build_spec_decode_input");

        // Since other tp ranks don't have streams, its combo_tokens' first token is not correct.
        // Thus, we need to broadcast the combo_tokens to other tp ranks.
        if (parallelism_config_.tp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tp_broadcast)");
            std::vector<torch::Tensor> broadcast_tensors{model_input.combo_tokens};
            if (!verify_geometry && model_input.combo_position_ids.defined()) {
                broadcast_tensors.push_back(model_input.combo_position_ids);
            }
            execBroadcast({broadcast_tensors, 0});
        }

        mtp::applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
    }
}

bool MtpExecutor::useStreamAsync() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_STREAM_ASYNC", "stream-async", "useStreamAsync");
    }();
    return deviceSpeculativeHandoffEnabled() || enabled;
}

bool MtpExecutor::useAsyncDeviceState() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "async-device-state", "enabled");
    }();
    return deviceSpeculativeHandoffEnabled() || enabled;
}

bool MtpExecutor::useDropBroadSync() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_DROP_BROAD_SYNC", "drop-broad-sync", "enabled");
    }();
    return deviceSpeculativeHandoffEnabled() || enabled;
}

bool MtpExecutor::useAsyncPrepare() const {
    static const bool enabled = []() { return readEnvFlag("RTP_LLM_MTP_ASYNC_PREPARE", "async-prepare", "enabled"); }();
    return enabled;
}

bool MtpExecutor::useAsyncDraftPreparePostRejection() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_MTP_ASYNC_DRAFT_PREPARE_POST_REJECTION",
                           "async-prepare",
                           "post_rejection_draft_prepare",
                           /*default_enabled=*/false);
    }();
    return enabled;
}

torch::Tensor MtpExecutor::advanceVerifyPositionIds(const torch::Tensor& verify_position_ids,
                                                    const torch::Tensor& accept_len,
                                                    int64_t              batch_size,
                                                    int64_t              verify_width) {
    if (!verify_position_ids.defined()) {
        return torch::Tensor();
    }
    RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && verify_width > 0,
                            "MTP position advance requires positive batch and verify width");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.is_cuda() && accept_len.is_cuda(),
                            "MTP position advance requires CUDA tensors");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.scalar_type() == torch::kInt32, "MTP verify positions must be int32");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.numel() % (batch_size * verify_width) == 0,
                            "MTP verify position rows mismatch: numel=%ld batch=%ld width=%ld",
                            verify_position_ids.numel(),
                            batch_size,
                            verify_width);
    const int64_t position_factor = verify_position_ids.numel() / (batch_size * verify_width);
    RTP_LLM_CHECK_WITH_INFO(position_factor > 0, "MTP verify position factor must be positive");
    auto verify_positions = verify_position_ids.reshape({batch_size, verify_width, position_factor});
    auto accept_offsets   = accept_len.to(torch::kInt32).reshape({batch_size, 1});
    return (verify_positions.select(1, 0) + accept_offsets).to(torch::kInt32).contiguous();
}

void MtpExecutor::recordLinearReplayLastUse(const std::vector<GenerateStream::LinearReplayRound>& rounds) {
    if (rounds.empty()) {
        return;
    }
    auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(cuda_graph::graphGetCurrentStream());
    for (const auto& round : rounds) {
        if (round.lease)
            round.lease->recordLastUse(ready);
        if (round.state_block_hold)
            round.state_block_hold->recordLastUse(ready);
        if (round.initial_state_hold)
            round.initial_state_hold->recordLastUse(ready);
        if (round.previous_window && round.previous_window->state_block_hold) {
            round.previous_window->state_block_hold->recordLastUse(ready);
        }
    }
}

void MtpExecutor::publishLinearReplayWindows(const StreamGroups&                                   stream_groups,
                                             const LinearReplayInputs&                             replay,
                                             const std::vector<GenerateStream::LinearReplayRound>& rounds,
                                             const torch::Tensor&                                  accept_lengths) {
    const auto streams = stream_groups.allStreams();
    RTP_LLM_CHECK_WITH_INFO(rounds.size() == streams.size(), "LINEAR replay round batch mismatch");
    auto anchors           = replay.active_block_ids.clone();
    auto processed_lengths = replay.anchor_processed_lengths.clone();
    auto ready             = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(cuda_graph::graphGetCurrentStream());
    int64_t row = 0;
    for (const auto& stream : streams) {
        const auto& round = rounds[static_cast<size_t>(row)];
        if (round.lease) {
            auto window                      = std::make_shared<GenerateStream::LinearReplayWindow>();
            window->produced_steps           = static_cast<int32_t>(propose_step_ + 1);
            window->produced_log_bank        = 1 - round.historyLogBank();
            window->accept_len_gpu           = accept_lengths.narrow(0, row, 1);
            window->anchor_block_ids_gpu     = anchors.narrow(1, row, 1);
            window->anchor_processed_len_gpu = processed_lengths.narrow(0, row, 1);
            window->lease                    = round.lease;
            window->state_block_hold         = round.state_block_hold;
            window->device_ready             = ready;
            stream->publishLinearReplayWindow(std::move(window));
        }
        ++row;
    }
}

void MtpExecutor::refreshLinearReplayActiveBlocks(LinearReplayInputs&  replay,
                                                  const torch::Tensor& kv_cache_kernel_block_id) const {
    RTP_LLM_CHECK_WITH_INFO(cache_manager_ != nullptr && cache_manager_->cacheConfig().linear_replay.enabled(),
                            "LINEAR replay active block refresh requires enabled linear_replay cache config");
    const auto& cache_config = cache_manager_->cacheConfig();
    auto        block_ids    = kv_cache_kernel_block_id.dim() == 2 ? kv_cache_kernel_block_id.unsqueeze(0) :
                                                                     kv_cache_kernel_block_id;
    const int64_t batch      = replay.slot_ids.size(0);
    const int64_t groups     = cache_config.groupNums();
    RTP_LLM_CHECK_WITH_INFO(block_ids.defined() && block_ids.is_cuda() && block_ids.dim() == 3
                                && block_ids.size(0) == groups && block_ids.size(1) == batch,
                            "LINEAR replay active block refresh requires a grouped CUDA [group,batch,block] table");
    replay.active_block_ids = torch::full({groups, batch}, -1, replay.slot_ids.options());
    const auto active_rows  = replay.slot_ids >= 0;
    for (const int group_id : cache_config.linear_replay.group_ids) {
        const auto& group = cache_config.groups().at(static_cast<size_t>(group_id));
        RTP_LLM_CHECK_WITH_INFO(group.policy.group_type == CacheGroupType::LINEAR && group.seqSizePerBlock() > 0,
                                "LINEAR replay tag=%s has invalid geometry",
                                group.tag.c_str());
        const auto tail =
            torch::floor_divide(replay.anchor_processed_lengths, static_cast<int64_t>(group.seqSizePerBlock()))
                .to(torch::kInt64);
        const auto destination = block_ids.select(0, group_id).gather(1, tail.reshape({batch, 1})).squeeze(1);
        replay.active_block_ids.select(0, group_id)
            .copy_(torch::where(active_rows, destination, torch::full_like(destination, -1)));
    }
}

bool MtpExecutor::prepareContinuedLinearReplayRounds(const StreamGroups&                               stream_groups,
                                                     const std::shared_ptr<const MtpDecodeBatchState>& batch,
                                                     const GptModelInputs&                             model_input,
                                                     std::vector<GenerateStream::LinearReplayRound>&   rounds) const {
    if (!batch || !batch->draft_inputs.linear_replay || !model_input.linear_replay) {
        return false;
    }
    const auto streams = stream_groups.allStreams();
    if (streams.empty() || batch->linear_replay_slot_ids.size() != streams.size()
        || batch->linear_replay_log_banks.size() != streams.size()) {
        return false;
    }
    rounds.clear();
    rounds.reserve(streams.size());
    size_t row = 0;
    for (const auto& stream : streams) {
        if (stream->isFakeStream() || stream->nextBatchSize() != 1) {
            rounds.clear();
            return false;
        }
        auto round_status = stream->prepareLinearReplayRound();
        if (!round_status.ok()) {
            rounds.clear();
            return false;
        }
        auto round = std::move(round_status.value());
        if (!round.lease || !round.previous_window
            || round.lease->slot_id != batch->linear_replay_slot_ids[row]
            || round.historyLogBank() != batch->linear_replay_log_banks[row]
            || round.previous_window->produced_steps != static_cast<int32_t>(propose_step_ + 1)) {
            rounds.clear();
            return false;
        }
        if (round.previous_window->device_ready) {
            round.previous_window->device_ready->block(cuda_graph::graphGetCurrentStream());
        }
        rounds.push_back(std::move(round));
        ++row;
    }
    return true;
}

void MtpExecutor::publishSyncMtpDeviceState(const StreamGroups&                          stream_groups,
                                            const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                            const torch::Tensor&                         verify_position_ids,
                                            const MergedOutput&                          draft_prefill_output) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_sync_mtp_device_state)");

    auto all_streams = stream_groups.allStreams();
    if (all_streams.empty()) {
        return;
    }

    const auto batch_size  = static_cast<int64_t>(all_streams.size());
    auto       to_cuda_i32 = [this](const torch::Tensor& tensor) -> torch::Tensor {
        return toCudaInt32WithHostHold(tensor, buffer_holder_);
    };

    torch::Tensor accept_len_all     = to_cuda_i32(spec_decode_output.accept_len);
    torch::Tensor accept_tokens_all  = to_cuda_i32(spec_decode_output.accept_tokens);
    torch::Tensor propose_tokens_all = draft_prefill_output.sampler_output.token_ids.defined() ?
                                           to_cuda_i32(draft_prefill_output.sampler_output.token_ids) :
                                           torch::Tensor();
    torch::Tensor draft_all_hidden_full =
        draft_prefill_output.model_output.all_hidden_states.defined() ?
            toCudaWithHostHold(draft_prefill_output.model_output.all_hidden_states, buffer_holder_) :
            torch::Tensor();

    if (!accept_len_all.defined() || !accept_tokens_all.defined()) {
        RTP_LLM_LOG_WARNING(
            "[mtp-device-state] skip sync publish: accept_len/accept_tokens undefined, stream_count=%zu",
            all_streams.size());
        return;
    }

    // Batch compute next_seq_len from host seqLength (sync path: host is authoritative)
    const auto pin_i32          = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       next_seq_len_cpu = torch::empty({batch_size}, pin_i32);
    {
        int64_t i = 0;
        for (const auto& stream : all_streams) {
            next_seq_len_cpu.data_ptr<int32_t>()[i] = static_cast<int32_t>(stream->seqLength());
            ++i;
        }
    }
    buffer_holder_.hold_host(next_seq_len_cpu);
    auto next_seq_len_owned = torch::empty({batch_size}, cuda_i32);
    next_seq_len_owned.copy_(next_seq_len_cpu, /*non_blocking=*/true);

    // Batch gather hidden states
    torch::Tensor last_hidden_all;
    const auto    stream_hidden_len = static_cast<int64_t>(propose_step_ + 1);
    if (propose_step_ > 1 && !is_block_draft_ && draft_all_hidden_full.defined()) {
        const auto hidden_size = draft_all_hidden_full.size(1);
        auto       hidden_3d   = draft_all_hidden_full.reshape({batch_size, stream_hidden_len, hidden_size});
        auto       accept_i32  = accept_len_all.to(torch::kInt32);
        auto       idx_long =
            (accept_i32.to(torch::kInt64) - 1).reshape({batch_size, 1, 1}).expand({batch_size, 1, hidden_size});
        last_hidden_all = hidden_3d.gather(1, idx_long).squeeze(1);
    }

    auto next_position_ids_all =
        is_block_draft_ ?
            advanceVerifyPositionIds(toCudaWithHostHold(verify_position_ids, buffer_holder_),
                                     accept_len_all,
                                     batch_size,
                                     static_cast<int64_t>(propose_step_ + 1)) :
            torch::Tensor();

    // Assign per-stream views
    int64_t idx = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.accept_len_gpu    = accept_len_all.narrow(0, idx, 1);
        state.accept_tokens_gpu = accept_tokens_all.narrow(0, idx, 1);
        state.propose_tokens_gpu =
            propose_tokens_all.defined() ? propose_tokens_all.narrow(0, idx, 1) : torch::Tensor();
        state.next_seq_len_gpu = next_seq_len_owned.narrow(0, idx, 1);
        state.next_position_ids_gpu =
            next_position_ids_all.defined() ? next_position_ids_all.narrow(0, idx, 1) : torch::Tensor();
        state.last_hidden_states_gpu = last_hidden_all.defined() ? last_hidden_all.narrow(0, idx, 1) : torch::Tensor();
        const auto& topk             = draft_prefill_output.model_output.mtp_indexer_topk;
        state.mtp_indexer_topk_gpu   = topk.defined() ? topk.narrow(0, idx, 1) : torch::Tensor();

        state.previous_seq_len_upper_bound = stream->seqLength();
        state.next_seq_len_upper_bound     = state.previous_seq_len_upper_bound;
        stream->setMtpAsyncDeviceState(std::move(state));

        ++idx;
    }
}

void MtpExecutor::prepareNextDraftAttentionInputs(const GptModelInputs& inputs) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_next_draft_attention)");
    auto decode                 = inputs;
    decode.engram_token_windows = torch::Tensor();
    decode.linear_replay.reset();
    decode.prefix_lengths = torch::empty({0}, inputs.sequence_lengths.options());
    mtp::applyCacheStrideToModelInput(decode, cache_manager_->getMTPModuleCacheConfig(0));
    draft_model_->prepareAttentionInputs(decode);
}

void MtpExecutor::advanceDecodeCacheTables(GptModelInputs&      next,
                                           const torch::Tensor& previous_seq_lengths,
                                           const torch::Tensor& accept_lengths,
                                           const torch::Tensor& blocks,
                                           const torch::Tensor& kernel_blocks) {
    const auto&          config = cache_manager_->cacheConfig();
    const auto&          groups = config.groups();
    std::vector<bool>    state_block_groups;
    std::vector<int64_t> physical_spans;
    std::vector<int64_t> kernel_spans;
    state_block_groups.reserve(groups.size());
    physical_spans.reserve(groups.size());
    kernel_spans.reserve(groups.size());
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        const auto& group        = groups[group_id];
        const bool  state_blocks = config.isLegacyLinearGroup(static_cast<int>(group_id));
        state_block_groups.push_back(state_blocks);
        physical_spans.push_back(static_cast<int64_t>(group.seqSizePerBlock()));
        kernel_spans.push_back(static_cast<int64_t>(group.kernelSeqSizePerBlock()));
    }
    next.kv_cache_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
        blocks, previous_seq_lengths, accept_lengths, state_block_groups, physical_spans);
    next.kv_cache_kernel_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
        kernel_blocks, previous_seq_lengths, accept_lengths, state_block_groups, kernel_spans);
}

std::shared_ptr<MtpDecodeBatchState>
MtpExecutor::prepareDecodeBatchState(const torch::Tensor&                         prev_seq_len_all,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     const torch::Tensor&                         verify_position_ids,
                                     const torch::Tensor&                         kv_cache_block_id,
                                     const torch::Tensor&                         kv_cache_kernel_block_id,
                                     const MergedOutput&                          draft_prefill_output,
                                     const GptModelInputs*                        draft_input_template,
                                     bool                                         cache_snapshot,
                                     const torch::Tensor&                         precomputed_next_seq_lengths,
                                     const torch::Tensor&                         precomputed_hidden_idx) {
    // Rejection lengths are validated by the target commit. Speculative GPU
    // work stays bounded until that verdict, and is published only on success.
    auto          batch      = std::make_shared<MtpDecodeBatchState>();
    const auto    batch_size = prev_seq_len_all.numel();
    const auto    width      = static_cast<int64_t>(propose_step_ + 1);
    batch->accept_lengths    = spec_decode_output.accept_len.clamp(1, width);
    batch->accept_tokens     = spec_decode_output.accept_tokens;
    const auto    accept_i32 = batch->accept_lengths.to(torch::kInt32);
    const auto    cuda_i32   = accept_i32.options();
    torch::Tensor hidden_idx;
    if (precomputed_next_seq_lengths.defined() && precomputed_hidden_idx.defined()) {
        batch->next_seq_lengths = precomputed_next_seq_lengths;
        hidden_idx              = precomputed_hidden_idx;
    } else {
        hidden_idx              = torch::empty({batch_size}, cuda_i32.dtype(torch::kInt64));
        batch->next_seq_lengths = torch::empty({batch_size}, cuda_i32);
#if USING_CUDA
        invokeMtpDispatchStatePrepare(accept_i32,
                                      prev_seq_len_all,
                                      batch->next_seq_lengths,
                                      hidden_idx,
                                      batch_size,
                                      at::cuda::getCurrentCUDAStream().stream());
#else
        batch->next_seq_lengths = prev_seq_len_all + accept_i32;
        hidden_idx              = accept_i32.to(torch::kInt64) - 1;
#endif
    }
    auto& next = batch->draft_inputs;
    if (draft_input_template) {
        next = *draft_input_template;
    }
    next.combo_tokens = draft_prefill_output.sampler_output.token_ids;
    if (draft_input_template && next.combo_tokens.defined()) {
        next.combo_tokens = next.combo_tokens.reshape({batch_size}).to(torch::kInt32);
    }
    if (draft_input_template) {
        next.sequence_lengths        = batch->next_seq_lengths - 1;
        next.prefix_lengths          = next.sequence_lengths;
        next.sequence_lengths_plus_1 = torch::Tensor();
        if (draft_input_template->linear_replay) {
            const auto&        prev        = *draft_input_template->linear_replay;
            const auto         active_rows = prev.slot_ids >= 0;
            LinearReplayInputs next_replay;
            next_replay.slot_ids                 = prev.slot_ids.clone();
            // Keep a valid [groups, batch] placeholder shape for shape-hint serialization;
            // active_block_ids is recomputed from the authoritative kv_cache_kernel_block_id
            // after tpSyncModelInputs (once any page-boundary table growth has landed).
            next_replay.active_block_ids         = prev.active_block_ids.clone();
            next_replay.prev_accept_lengths      = torch::where(active_rows, accept_i32, prev.prev_accept_lengths);
            next_replay.history_valid_lengths    = torch::where(
                active_rows,
                torch::full_like(prev.history_valid_lengths, static_cast<int32_t>(width)),
                prev.history_valid_lengths);
            next_replay.history_log_banks        =
                torch::where(active_rows, 1 - prev.history_log_banks, prev.history_log_banks);
            next_replay.init_kinds               = torch::zeros_like(prev.init_kinds);
            next_replay.state_read_block_ids     = prev.active_block_ids.clone();
            next_replay.anchor_processed_lengths =
                torch::where(active_rows, prev.anchor_processed_lengths + accept_i32, prev.anchor_processed_lengths);
            next.linear_replay = std::move(next_replay);
        }
    }
    next.last_hidden_states = torch::Tensor();
    const auto& hidden      = draft_prefill_output.model_output.all_hidden_states;
    if (propose_step_ > 1 && !is_block_draft_ && hidden.defined()) {
        const auto hidden_size = hidden.size(1);
        next.last_hidden_states =
            hidden.reshape({batch_size, width, hidden_size})
                .gather(1, hidden_idx.reshape({batch_size, 1, 1}).expand({batch_size, 1, hidden_size}))
                .squeeze(1);
    }
    next.kv_cache_block_id        = torch::Tensor();
    next.kv_cache_kernel_block_id = torch::Tensor();
    if (cache_snapshot) {
        advanceDecodeCacheTables(next, prev_seq_len_all, accept_i32, kv_cache_block_id, kv_cache_kernel_block_id);
    }
    const bool linear_replay_enabled = cache_manager_ && cache_manager_->cacheConfig().linear_replay.enabled();
    const auto positions =
        (is_block_draft_ || draft_input_template || (is_linear_attention_model_ && cache_snapshot && !linear_replay_enabled)) ?
            advanceVerifyPositionIds(
                toCudaWithHostHold(verify_position_ids, buffer_holder_),
                batch->accept_lengths,
                batch_size,
                width) :
            torch::Tensor();
    next.combo_position_ids = positions.defined() ? positions.reshape({-1}) : torch::Tensor();
    // A new allocator copy invalidates batch reuse at the scheduler boundary.
    next.kv_cache_update_mapping = torch::Tensor();
    if (!is_block_draft_ && batch_size > 0 && batch->accept_tokens.defined() && batch->accept_tokens.is_cuda()
        && batch->accept_tokens.dim() == 2 && batch->accept_tokens.size(0) == batch_size) {
        batch->target_tokens =
            batch->accept_tokens.gather(1, hidden_idx.reshape({batch_size, 1})).reshape({batch_size}).to(torch::kInt32);
    }
    return batch;
}

bool MtpExecutor::proactivelyGrowMtpKvCacheForNextRound(const StreamGroups&             stream_groups,
                                                        const std::vector<std::string>& group_tags,
                                                        torch::Tensor&                  kv_cache_block_id,
                                                        torch::Tensor&                  kv_cache_kernel_block_id) {
    if (!deviceSpeculativeHandoffEnabled() || !is_linear_attention_model_ || !useDeviceInput() || is_block_draft_
        || group_tags.empty() || !batch_stream_processor_
        || (cache_manager_ && cache_manager_->cacheConfig().linear_replay.enabled())
        || !kv_cache_block_id.defined() || !kv_cache_block_id.is_cuda() || !kv_cache_kernel_block_id.defined()
        || !kv_cache_kernel_block_id.is_cuda()) {
        return false;
    }

    const auto all_streams = stream_groups.allStreams();
    if (all_streams.empty()) {
        return false;
    }

    bool any_needs_growth = false;
    for (const auto& stream : all_streams) {
        if (stream->hasPendingAsyncBookkeeping()) {
            return false;
        }
        if (stream->needsProactiveMtpKvGrowth()) {
            any_needs_growth = true;
        }
    }
    if (!any_needs_growth) {
        return false;
    }

    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.decode_step(proactive_kv_growth,stream_count=%zu)", all_streams.size());
    bool grew_any = false;
    for (const auto& stream : all_streams) {
        if (stream->proactiveGrowMtpKvBlock(/*coalesce_one_page=*/true)) {
            grew_any = true;
        }
    }
    if (!grew_any) {
        return false;
    }

    auto gathered = batch_stream_processor_->gatherCommittedHostKvCacheBlockTables(
        stream_groups, group_tags, buffer_holder_);
    if (!gathered.ok()) {
        RTP_LLM_LOG_WARNING("proactive MTP KV table gather failed (%s); falling back to scheduler refresh",
                            gathered.status().ToString().c_str());
        for (const auto& stream : all_streams) {
            stream->clearMtpCacheSnapshot(/*retain_batch=*/false);
        }
        kv_cache_block_id        = torch::Tensor();
        kv_cache_kernel_block_id = torch::Tensor();
        return false;
    }
    auto& [physical, kernel] = gathered.value();
    if (!physical.defined() || !physical.is_cuda() || !kernel.defined() || !kernel.is_cuda()) {
        for (const auto& stream : all_streams) {
            stream->clearMtpCacheSnapshot(/*retain_batch=*/false);
        }
        kv_cache_block_id        = torch::Tensor();
        kv_cache_kernel_block_id = torch::Tensor();
        return false;
    }
    kv_cache_block_id        = std::move(physical);
    kv_cache_kernel_block_id = std::move(kernel);
    return true;
}

std::vector<GenerateStream::MtpAsyncDeviceState>
MtpExecutor::prepareDecodeDeviceStates(const StreamGroups&                                   stream_groups,
                                       const speculative::SpeculativeSamplerOutput&          spec_decode_output,
                                       const torch::Tensor&                                  verify_position_ids,
                                       const torch::Tensor&                                  kv_cache_block_id,
                                       const torch::Tensor&                                  kv_cache_kernel_block_id,
                                       const MergedOutput&                                   draft_prefill_output,
                                       const GptModelInputs*                                 draft_input_template,
                                       bool                                                  peer_cache_table_refresh_needed,
                                       const std::vector<GenerateStream::LinearReplayRound>* replay_rounds,
                                       const torch::Tensor&                                  engram_anchor,
                                       torch::Tensor*                                        engram_output,
                                       MtpDecodeDispatchSnapshot*                            dispatch_snapshot,
                                       std::shared_ptr<torch::Event>*                        snapshot_ready) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_device_continuation)");

    const auto all_streams = stream_groups.allStreams();
    const auto batch_size  = static_cast<int64_t>(all_streams.size());
    if (batch_size == 0 || !spec_decode_output.accept_len.defined()) {
        return {};
    }
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto width    = static_cast<int64_t>(propose_step_ + 1);
    const auto previous_batch =
        MtpBatchStreamProcessor::publishedDecodeBatch(stream_groups, /*require_cache_snapshot=*/false);
    const auto    accept_i32 = spec_decode_output.accept_len.clamp(1, width).to(torch::kInt32);
    torch::Tensor prev_seq_len_all;
    torch::Tensor precomputed_next_seq_len;
    torch::Tensor precomputed_hidden_idx;
    if (previous_batch) {
        prev_seq_len_all = previous_batch->next_seq_lengths;
    } else {
        bool fused = false;
#if USING_CUDA
        // Pass scalar sources in the launch arguments. This also batches fresh
        // host rows without a separate blocking H2D for every new stream.
        std::vector<MtpSequenceRow> sequence_rows;
        sequence_rows.reserve(batch_size);
        bool can_fuse_rows = accept_i32.is_cuda() && accept_i32.dim() == 1 && accept_i32.numel() == batch_size
                             && accept_i32.is_contiguous();
        for (const auto& stream : all_streams) {
            if (!can_fuse_rows) {
                break;
            }
            const auto gpu_val = stream->getNextSeqLenGpu();
            if (gpu_val.defined() && gpu_val.is_cuda()) {
                if (gpu_val.scalar_type() != torch::kInt32 || gpu_val.numel() != 1
                    || gpu_val.device() != accept_i32.device()) {
                    can_fuse_rows = false;
                    break;
                }
                buffer_holder_.hold(gpu_val);
                recordSpecTensorUseOnCurrentStream(gpu_val);
                sequence_rows.push_back({gpu_val.data_ptr<int32_t>(), 0});
            } else {
                sequence_rows.push_back({nullptr, static_cast<int32_t>(stream->seqLength())});
            }
        }
        if (can_fuse_rows) {
            prev_seq_len_all         = torch::empty({batch_size}, cuda_i32);
            precomputed_next_seq_len = torch::empty({batch_size}, cuda_i32);
            precomputed_hidden_idx   = torch::empty({batch_size}, cuda_i64);
            recordSpecTensorUseOnCurrentStream(accept_i32);
            torch::Tensor fused_engram_output;
            const auto&   accept_tokens_gpu = spec_decode_output.accept_tokens;
            if (engram_output && engram_anchor.defined() && engram_anchor.device() == accept_i32.device()
                && engram_anchor.scalar_type() == torch::kInt32 && engram_anchor.dim() == 2
                && engram_anchor.size(0) == batch_size && engram_anchor.size(1) == 4 && accept_tokens_gpu.defined()
                && accept_tokens_gpu.device() == accept_i32.device()
                && accept_tokens_gpu.scalar_type() == torch::kInt32 && accept_tokens_gpu.dim() == 2
                && accept_tokens_gpu.size(0) == batch_size) {
                fused_engram_output = torch::empty({batch_size, 4}, engram_anchor.options());
                recordSpecTensorUseOnCurrentStream(engram_anchor);
                recordSpecTensorUseOnCurrentStream(accept_tokens_gpu);
            }
            invokeMtpDispatchStatePrepareRows(sequence_rows,
                                              accept_i32,
                                              prev_seq_len_all,
                                              precomputed_next_seq_len,
                                              precomputed_hidden_idx,
                                              at::cuda::getCurrentCUDAStream().stream(),
                                              engram_anchor,
                                              accept_tokens_gpu,
                                              fused_engram_output);
            if (engram_output && fused_engram_output.defined()) {
                *engram_output = std::move(fused_engram_output);
            }
            fused = true;
        }
#endif
        if (!fused) {
            std::vector<torch::Tensor> prev_slices;
            prev_slices.reserve(batch_size);
            for (const auto& stream : all_streams) {
                const auto& gpu_val = stream->getNextSeqLenGpu();
                if (gpu_val.defined() && gpu_val.is_cuda()) {
                    prev_slices.push_back(gpu_val.reshape({1}));
                } else {
                    prev_slices.push_back(torch::tensor({static_cast<int32_t>(stream->seqLength())}, cuda_i32));
                }
            }
            prev_seq_len_all = torch::cat(prev_slices, 0);
        }
    }

    if (engram_output && engram_anchor.defined() && !engram_output->defined()) {
        *engram_output = MtpBatchStreamProcessor::advanceEngramTokenWindows(
            toCudaInt32WithHostHold(engram_anchor, buffer_holder_),
            toCudaInt32WithHostHold(spec_decode_output.accept_tokens, buffer_holder_),
            accept_i32);
    }

    bool cache_snapshot = false;
    if ((is_linear_attention_model_ || v41_async_cache_reservation_ || useDropBroadSync()) && cache_manager_
        && useDeviceInput() && kv_cache_block_id.defined() && kv_cache_block_id.is_cuda()
        && kv_cache_kernel_block_id.defined() && kv_cache_kernel_block_id.is_cuda()) {
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.dim() == 3 && kv_cache_block_id.size(1) == batch_size,
                                "MTP physical cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        RTP_LLM_CHECK_WITH_INFO(kv_cache_kernel_block_id.dim() == 3 && kv_cache_kernel_block_id.size(1) == batch_size,
                                "MTP kernel cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        const auto& cache_config     = cache_manager_->cacheConfig();
        const auto& groups           = cache_config.groups();
        bool        has_state_blocks = false;
        for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
            has_state_blocks |= cache_config.isLegacyLinearGroup(static_cast<int>(group_id));
        }
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.size(0) == static_cast<int64_t>(groups.size())
                                    && kv_cache_kernel_block_id.size(0) == static_cast<int64_t>(groups.size()),
                                "MTP cache snapshot group count must match cache topology");
        if (!is_linear_attention_model_ && !v41_async_cache_reservation_) {
            // The scheduler invalidates these snapshots when blocks grow or are remapped.
            cache_snapshot =
                !groups.empty() && !has_state_blocks
                && std::all_of(all_streams.begin(), all_streams.end(), [](const auto& stream) {
                       return stream->maxBatchSize() == 1 && !stream->hasNumBeams() && !stream->isFakeStream();
                   });
        } else {
            cache_snapshot = !has_state_blocks
                             || hasLinearCacheSnapshotCapacity(all_streams,
                                                               cache_config,
                                                               kv_cache_block_id.size(2),
                                                               kv_cache_kernel_block_id.size(2),
                                                               static_cast<int64_t>(propose_step_) + 1);
            if (!cache_snapshot) {
                RTP_LLM_LOG_DEBUG("MTP cache snapshot capacity exhausted: physical_width=%ld kernel_width=%ld "
                                  "batch=%ld; next round will synchronize and regather",
                                  kv_cache_block_id.size(2),
                                  kv_cache_kernel_block_id.size(2),
                                  batch_size);
            }
        }
    }
    auto next_batch = prepareDecodeBatchState(prev_seq_len_all,
                                              spec_decode_output,
                                              verify_position_ids,
                                              kv_cache_block_id,
                                              kv_cache_kernel_block_id,
                                              draft_prefill_output,
                                              draft_input_template,
                                              cache_snapshot,
                                              precomputed_next_seq_len,
                                              precomputed_hidden_idx);
    if (engram_output && engram_output->defined() && draft_input_template) {
        next_batch->draft_inputs.engram_token_windows = *engram_output;
    }
    const auto& next                   = next_batch->draft_inputs;
    const auto& accept_len_gpu_all     = next_batch->accept_lengths;
    const auto& accept_tokens_gpu_all  = next_batch->accept_tokens;
    const auto& selected_target_tokens = next_batch->target_tokens;
    const auto& propose_tokens_gpu_all = draft_prefill_output.sampler_output.token_ids;
    const auto& next_seq_len_all       = next_batch->next_seq_lengths;
    const auto  next_position_ids_all =
        next.combo_position_ids.defined() ? next.combo_position_ids.reshape({batch_size, -1}) : torch::Tensor();
    const auto& next_kv_cache_block_id        = next.kv_cache_block_id;
    const auto& next_kv_cache_kernel_block_id = next.kv_cache_kernel_block_id;
    const auto& last_hidden_all               = next.last_hidden_states;
    const bool  reusable_batch = draft_input_template && next_kv_cache_block_id.defined() && last_hidden_all.defined()
                                && propose_tokens_gpu_all.defined() && propose_tokens_gpu_all.numel() == batch_size;
    if (reusable_batch) {
        next_batch->peer_cache_table_refresh_needed = peer_cache_table_refresh_needed;
        for (const auto& stream : all_streams) {
            next_batch->stream_ids.push_back(stream->streamId());
        }
        if (next_batch->draft_inputs.linear_replay && replay_rounds
            && replay_rounds->size() == next_batch->stream_ids.size()) {
            next_batch->linear_replay_slot_ids.reserve(replay_rounds->size());
            next_batch->linear_replay_log_banks.reserve(replay_rounds->size());
            for (const auto& round : *replay_rounds) {
                next_batch->linear_replay_slot_ids.push_back(round.lease ? round.lease->slot_id : -1);
                next_batch->linear_replay_log_banks.push_back(round.lease ? (1 - round.historyLogBank()) : 0);
            }
        }
    }

    const auto&   draft_all_probs_full = draft_prefill_output.sampler_output.all_probs;
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    if (dispatch_snapshot && snapshot_ready && !is_block_draft_ && batch_size > 0 && accept_tokens_gpu_all.defined()
        && accept_tokens_gpu_all.is_cuda() && accept_tokens_gpu_all.dim() == 2
        && accept_tokens_gpu_all.size(0) == batch_size
        && (!draft_probs_all.defined()
            || (draft_probs_all.is_cuda() && draft_probs_all.dim() > 0 && draft_probs_all.size(0) == batch_size))
        && (propose_step_ <= 1 || last_hidden_all.defined())
        && std::all_of(all_streams.begin(), all_streams.end(), [](const auto& s) { return s->nextBatchSize() == 1; })) {
        *dispatch_snapshot = {draft_probs_all, last_hidden_all};
        *snapshot_ready    = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        (*snapshot_ready)->record(cuda_graph::graphGetCurrentStream());
    }

    // Immutable views can feed the next draft. Host publication remains
    // fenced by the target commit completion passed to the output worker.
    std::vector<GenerateStream::MtpAsyncDeviceState> next_states;
    next_states.reserve(batch_size);
    const auto& topk = draft_prefill_output.model_output.mtp_indexer_topk;
    int64_t     idx  = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.batch             = reusable_batch ? next_batch : nullptr;
        state.batch_row         = reusable_batch ? idx : -1;
        state.accept_len_gpu    = narrowView(accept_len_gpu_all, 0, idx, 1);
        state.accept_tokens_gpu = narrowView(accept_tokens_gpu_all, 0, idx, 1);
        if (selected_target_tokens.defined()) {
            state.selected_target_token_gpu = narrowView(selected_target_tokens, 0, idx, 1);
        }
        state.propose_tokens_gpu =
            propose_tokens_gpu_all.defined() ? narrowView(propose_tokens_gpu_all, 0, idx, 1) : torch::Tensor();
        state.next_seq_len_gpu = narrowView(next_seq_len_all, 0, idx, 1);
        state.next_position_ids_gpu =
            next_position_ids_all.defined() ? narrowView(next_position_ids_all, 0, idx, 1) : torch::Tensor();
        if (engram_output && engram_output->defined()) {
            state.engram_token_window_gpu = narrowView(*engram_output, 0, idx, 1);
        }
        state.next_kv_cache_block_id_gpu =
            next_kv_cache_block_id.defined() ? narrowView(next_kv_cache_block_id, 1, idx, 1) : torch::Tensor();
        state.next_kv_cache_kernel_block_id_gpu =
            next_kv_cache_kernel_block_id.defined() ? narrowView(next_kv_cache_kernel_block_id, 1, idx, 1) :
                                                      torch::Tensor();
        state.last_hidden_states_gpu =
            last_hidden_all.defined() ? narrowView(last_hidden_all, 0, idx, 1) : torch::Tensor();
        state.mtp_indexer_topk_gpu = topk.defined() ? narrowView(topk, 0, idx, 1) : torch::Tensor();

        const auto previous_state = stream->getMtpAsyncDeviceState();
        const bool pending        = stream->hasPendingAsyncBookkeeping();
        const int  host_seq_len   = pending ? -1 : stream->seqLength();
        state.previous_seq_len_upper_bound =
            selectMtpPreviousSeqLenUpperBound(pending, previous_state.next_seq_len_upper_bound, host_seq_len);
        RTP_LLM_CHECK_WITH_INFO(state.previous_seq_len_upper_bound > 0,
                                "pending MTP bookkeeping requires a published sequence-length upper bound");
        state.next_seq_len_upper_bound      = state.previous_seq_len_upper_bound + static_cast<int>(propose_step_ + 1);
        state.allow_async_cache_reservation = v41_async_cache_reservation_ && useDeviceInput();
        state.batch_cache_snapshot_upload   = state.allow_async_cache_reservation;
        state.max_mtp_advance               = static_cast<int>(propose_step_ + 1);
        next_states.push_back(std::move(state));

        ++idx;
    }
    return next_states;
}

absl::Status MtpExecutor::dispatchDecodeAsync(const StreamGroups&                                   stream_groups,
                                              const speculative::SpeculativeSamplerOutput&          spec_decode_output,
                                              MergedOutput                                          draft_prefill_output,
                                              const std::optional<LinearReplayInputs>&              linear_replay,
                                              const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                              std::shared_ptr<torch::Event>                         draft_event,
                                              std::vector<GenerateStream::MtpAsyncDeviceState>      next_device_states,
                                              MtpTargetLogprobs                                     target_logprobs,
                                              std::shared_future<absl::Status>                      target_commit,
                                              std::shared_ptr<torch::Event>                         rejection_event,
                                              MtpDecodeDispatchSnapshot                             dispatch_snapshot,
                                              std::shared_ptr<torch::Event>                         snapshot_ready) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output_async)");
    const auto all_streams = stream_groups.allStreams();
    RTP_LLM_CHECK_WITH_INFO(next_device_states.size() == all_streams.size(),
                            "MTP continuation must match the committed batch");
    RTP_LLM_CHECK_WITH_INFO(spec_decode_output.accept_tokens_cpu.defined()
                                && spec_decode_output.accept_len_cpu.defined(),
                            "async bookkeeping requires the staged sampler host result");
    if (linear_replay) {
        // Publish before launching host bookkeeping: the next round consumes
        // this GPU state even when specUpdate has not advanced seqLength yet.
        // The next verify may reuse the sampler's output storage, so clone accept_len.
        publishLinearReplayWindows(
            stream_groups, *linear_replay, replay_rounds, spec_decode_output.accept_len.clone());
    }
    std::vector<torch::Tensor> prepared_draft_hiddens;
    prepared_draft_hiddens.reserve(next_device_states.size());
    size_t row = 0;
    for (const auto& stream : all_streams) {
        // Capture this round's owners before publishing. Looking them up from
        // the stream inside the worker could observe the following round.
        prepared_draft_hiddens.push_back(next_device_states[row].last_hidden_states_gpu);
        stream->setMtpAsyncDeviceState(std::move(next_device_states[row++]));
    }

    auto* processor                      = batch_stream_processor_.get();
    auto  spec_decode_copy               = spec_decode_output;
    spec_decode_copy.transfer_done_event = bookkeepingReadyEvent(
        v41_async_cache_reservation_ && useDeviceInput(), spec_decode_output.transfer_done_event, draft_event);
    auto target_logprobs_copy = std::move(target_logprobs);
    auto draft_prefill_copy   = std::move(draft_prefill_output);
    auto stream_groups_copy   = stream_groups;

    auto streams_for_inc = stream_groups_copy.allStreams();
    for (auto& s : streams_for_inc) {
        s->incPendingAsyncBookkeeping();
    }

    spec_bookkeeping_runner_.launch([processor,
                                     stream_groups_copy     = std::move(stream_groups_copy),
                                     spec_decode_copy       = std::move(spec_decode_copy),
                                     target_logprobs_copy   = std::move(target_logprobs_copy),
                                     draft_prefill_copy     = std::move(draft_prefill_copy),
                                     prepared_draft_hiddens = std::move(prepared_draft_hiddens),
                                     target_commit          = std::move(target_commit),
                                     snapshot               = std::move(dispatch_snapshot),
                                     snapshot_ready         = std::move(snapshot_ready),
                                     rejection_event        = std::move(rejection_event),
                                     draft_event            = std::move(draft_event)]() mutable {
        c10::InferenceMode inference_guard(true);
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_bookkeeping_worker)");

        auto worker_streams = stream_groups_copy.allStreams();

        auto dec_guard = std::shared_ptr<void>(nullptr, [worker_streams](void*) {
            for (auto& s : worker_streams) {
                s->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        });

        // Keep the existing pending-bookkeeping ownership until commit has
        // succeeded. Allocation boundaries and request cancellation already
        // join this worker before changing or releasing its cache blocks.
        if (target_commit.valid()) {
            const auto status = target_commit.get();
            if (!status.ok()) {
                for (const auto& stream : worker_streams) {
                    stream->reportError(ErrorCode::UNKNOWN_ERROR, status.ToString());
                }
                return;
            }
        }
        if (rejection_event) {
            rejection_event->block(cuda_graph::graphGetCurrentStream());
        }
        if (draft_event) {
            draft_event->block(cuda_graph::graphGetCurrentStream());
        }

        if (snapshot_ready) {
            const auto stream = cuda_graph::graphGetCurrentStream();
            snapshot_ready->block(stream);
            if (snapshot.all_probs.defined()) {
                snapshot.all_probs.record_stream(stream);
            }
            if (snapshot.last_hidden.defined()) {
                snapshot.last_hidden.record_stream(stream);
            }
        }
        auto status = processor->dispatchDecode(stream_groups_copy,
                                                spec_decode_copy,
                                                draft_prefill_copy,
                                                std::move(target_logprobs_copy),
                                                snapshot_ready ? &snapshot : nullptr,
                                                prepared_draft_hiddens);
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", status.ToString().c_str());
        }
    });

    return absl::OkStatus();
}

}  // namespace rtp_llm
