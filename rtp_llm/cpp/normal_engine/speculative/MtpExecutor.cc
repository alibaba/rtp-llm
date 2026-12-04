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
#include <cstring>
#include <exception>
#include <sstream>
#include <utility>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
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
                                                 const std::vector<CacheGroupType>&  group_types,
                                                 int64_t                             physical_width,
                                                 int64_t                             kernel_width,
                                                 int64_t                             max_accept_length) {
    const auto& groups = cache_config.topology().groups();
    if (physical_width <= 0 || kernel_width <= 0 || max_accept_length <= 0 || group_types.size() != groups.size()) {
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
            if (group_types[group_id] != CacheGroupType::LINEAR) {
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
int64_t maxMtpActiveContentTopLogprobs(const StreamGroups& stream_groups) {
    int64_t max_top_logprobs = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        if (stream->shouldComputeLogprobs()) {
            max_top_logprobs =
                std::max<int64_t>(max_top_logprobs, std::max<int64_t>(stream->generateConfig()->top_logprobs, 0));
        }
    }
    return max_top_logprobs;
}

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

speculative::SpeculativeSamplingParams gatherSpeculativeSamplingParams(const std::list<GenerateStreamPtr>& streams) {
    speculative::SpeculativeSamplingParams params;
    params.do_sample =
        torch::empty({(int64_t)streams.size()}, torch::TensorOptions().dtype(torch::kBool).pinned_memory(true));
    params.force_accept = torch::empty({(int64_t)streams.size()}, torch::kBool);
    for (const auto& stream : streams) {
        const auto row                            = params.generators.size();
        params.do_sample.data_ptr<bool>()[row]    = stream->generateConfig()->stochastic();
        params.force_accept.data_ptr<bool>()[row] = stream->forceSpAccept();
        params.generators.push_back(stream->getGenerator());
    }
    return params;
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

}  // namespace

torch::Tensor MtpExecutor::snapshotMutableHostInputToCuda(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    return toCudaWithHostHold(tensor.clone().pin_memory(), holder);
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
    if (!metrics_accept_len_sum_cpu_.defined()) {
        return snapshot;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(consume_accept_len_metrics)");
    if (metrics_accept_len_ready_event_) {
        // This waits for the previous decode step's tiny D2H only; the current
        // step's accept_len is staged below and reported on the next iteration.
        metrics_accept_len_ready_event_->synchronize();
    }

    snapshot.total_accept_len        = metrics_accept_len_sum_cpu_.item<int64_t>();
    snapshot.total_stream_num        = metrics_accept_len_stream_num_;
    snapshot.total_propose_token_num = metrics_accept_len_propose_token_num_;
    if (metrics_accept_len_rows_cpu_.defined() && metrics_accept_len_rows_cpu_.numel() > 0) {
        // Rebuild priority buckets from the staged per-stream rows. Every row is
        // attributed to a bucket, so the bucket sums always equal the scalar
        // total_accept_len computed from the same tensor.
        const auto*   rows     = metrics_accept_len_rows_cpu_.data_ptr<int64_t>();
        const int64_t num_rows = metrics_accept_len_rows_cpu_.numel();
        for (int64_t i = 0; i < num_rows; ++i) {
            int32_t priority = 0;
            if (i < static_cast<int64_t>(metrics_accept_len_row_priorities_.size())) {
                priority = metrics_accept_len_row_priorities_[i];
            } else if (!metrics_accept_len_row_priorities_.empty()) {
                priority = metrics_accept_len_row_priorities_.back();
            }
            snapshot.accept_len_by_priority[priority] += rows[i];
        }
    }
    snapshot.valid = true;

    metrics_accept_len_sum_gpu_  = torch::Tensor();
    metrics_accept_len_sum_cpu_  = torch::Tensor();
    metrics_accept_len_rows_gpu_ = torch::Tensor();
    metrics_accept_len_rows_cpu_ = torch::Tensor();
    metrics_accept_len_row_priorities_.clear();
    metrics_accept_len_ready_event_.reset();
    metrics_accept_len_stream_num_        = 0;
    metrics_accept_len_propose_token_num_ = 0;
    return snapshot;
}

void MtpExecutor::stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                        torch::Event&        accept_len_ready_event,
                                        size_t               stream_count,
                                        std::vector<int32_t> row_priorities) {
    if (!accept_len.defined()) {
        return;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_accept_len_metrics)");
    metrics_accept_len_stream_num_        = static_cast<int64_t>(stream_count);
    metrics_accept_len_propose_token_num_ = static_cast<int64_t>(stream_count * propose_step_);
    metrics_accept_len_row_priorities_    = std::move(row_priorities);

    if (!accept_len.is_cuda()) {
        metrics_accept_len_sum_gpu_  = torch::Tensor();
        metrics_accept_len_sum_cpu_  = accept_len.to(torch::kInt64).sum().reshape({1}).pin_memory();
        metrics_accept_len_rows_gpu_ = torch::Tensor();
        metrics_accept_len_rows_cpu_ = accept_len.to(torch::kInt64).flatten().contiguous();
        metrics_accept_len_ready_event_.reset();
        return;
    }

    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
    accept_len_ready_event.block(collect_metrics_stream_);
    metrics_accept_len_sum_gpu_ = accept_len.to(torch::kInt64).sum().reshape({1});
    metrics_accept_len_sum_cpu_ =
        torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    metrics_accept_len_sum_cpu_.copy_(metrics_accept_len_sum_gpu_, /*non_blocking=*/true);
    // Stage the per-stream rows in the same tiny D2H window; consume-side
    // priority bucketing keeps tagged TPS sums equal to the untagged total.
    metrics_accept_len_rows_gpu_ = accept_len.to(torch::kInt64).flatten().contiguous();
    metrics_accept_len_rows_cpu_ =
        torch::empty({metrics_accept_len_rows_gpu_.numel()},
                     torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    metrics_accept_len_rows_cpu_.copy_(metrics_accept_len_rows_gpu_, /*non_blocking=*/true);
    metrics_accept_len_ready_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    metrics_accept_len_ready_event_->record(collect_metrics_stream_);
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
        params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr)),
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
    vocab_size_                 = params.model_config_.vocab_size;
    draft_vocab_size_           = propose_params->getEngineInitParams().model_config_.vocab_size;
    is_block_draft_             = isBlockDraftType(propose_params->sp_type);
    is_dflash_                  = propose_params->sp_type == SP_TYPE_DFLASH;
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

    dspark_prefill_commit_only_ = is_block_draft_ && role_type_ == RoleType::PREFILL;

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
        RTP_LLM_CHECK_WITH_INFO(params.parallelism_config.role_type == role_type_,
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

    if (params.eplb_config.enable_eplb() && params.model_config_.moe_style != 0) {
        // use first moe layer weight as moe weight type
        int         first_moe_layer = params.model_config_.moe_layer_index.front();
        const auto& moe_kernel      = params.gpt_weights.layers[first_moe_layer].ffn_weights.moe_gate_weight->kernel;
        auto        moe_weight_type = torchDTypeToDataType(moe_kernel.dtype());
        bool        is_gated_activation = params.model_config_.isGatedActivation();
        auto        moe_inter_size      = is_gated_activation ? moe_kernel.size(1) / 2 : moe_kernel.size(1);

        expert_balancer_ =
            std::make_shared<ExpertBalancer>(params.model_config_.expert_num,
                                             params.eplb_config.phy_exp_num(params.model_config_.expert_num),
                                             params.model_config_.num_layers,
                                             moe_inter_size,
                                             params.model_config_.hidden_size,
                                             params.parallelism_config,
                                             std::pair<int64_t, int64_t>{0, params.model_config_.num_layers},
                                             params.py_eplb,
                                             moe_weight_type,
                                             params.model_config_.quant_algo,
                                             metrics_reporter_,
                                             params.eplb_config);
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
    // Warmup has no CacheManager and retains the model configuration fallback.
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
    model_init_params.hidden_state_capture_layer_ids = selectHiddenStateCaptureLayerIds(
        HiddenStateCaptureModelRole::TARGET, role_type_, warm_up_, params.model_config_.hidden_state_capture_layer_ids);
    model_init_params.hidden_state_capture_dtype = params.model_config_.hidden_state_capture_dtype;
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

    // Reject the EPLB + speculative-target-hooks combination at startup
    // instead of the first decode step: discovering it after weight loading
    // wastes the whole bring-up.
    const auto target_execution_status =
        validateSpeculativeTargetExecutionPolicy(speculativeTargetTransactionsEnabled(), expert_balancer_ != nullptr);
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
    batch_stream_processor_.reset(new MtpBatchStreamProcessor(params.model_config_,
                                                              params.pd_sep_config,
                                                              params.profiling_debug_logging_config,
                                                              cache_config,
                                                              params.sp_config,
                                                              warm_up_,
                                                              deviceSpeculativeHandoffEnabled()));

    LogitsProcessorFactory::init(params.model_config_,
                                 params.grammar_config,
                                 params.sp_config.tree_decode_config,
                                 params.parallelism_config.tp_rank == 0 && !warm_up_ ? metrics_reporter_ : nullptr);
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
        model_params.hidden_state_capture_layer_ids =
            selectHiddenStateCaptureLayerIds(HiddenStateCaptureModelRole::DRAFT,
                                             role_type_,
                                             warm_up_,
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
            /** MTP separates prefill/decode graph shapes; DSpARK/DFlash block drafts separate fixed PROPOSE/COMMIT entry points. */
            if (enable_cuda_graph || is_block_draft_) {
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
    } else if (dspark_prefill_commit_only_) {
        RTP_LLM_LOG_INFO("[speculative decoding] DSpARK PREFILL commit-only worker: skipping proposal/Markov weights");
    }
    speculative_sampler_.reset(new speculative::SpeculativeSampler(d2t_map_, propose_step_));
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
    MtpTargetLogprobs target_logprobs;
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

    StreamGroups    stream_groups(streams);
    GptModelInputs  model_input;
    GptModelOutputs model_output;
    SamplerOutput   sampler_output;
    GptModelOutputs draft_model_output;
    SamplerOutput   draft_sampler_output;
    torch::Tensor   draft_last_hidden_states;
    const bool      cp_enabled = parallelism_config_.prefill_cp_config.is_enabled();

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
        auto result = isTpRank0() ? batch_stream_processor_->dispatchPrefillOnly(stream_groups) : absl::OkStatus();
        metrics_collector.frontend_prefill_step.reset();
        return result;
    };

    mtp::DSparkCacheStoreDrainGuard cache_store_drain_guard{
        is_block_draft_ && !model_input.warmup && model_input.pd_separation, model_.get(), sp_prefill_draft_model_.get()};

    // release model input before forward
    releaseAllModelBuffers();

    // CP mutates the target input to a rank-local layout. Preserve the full
    // input so rank-local optional fields do not survive into the draft pass.
    GptModelInputs global_model_input{};
    if (cp_enabled) {
        global_model_input = model_input;
    }
    if (cp_enabled && isTpRank0()) {
        global_model_input.combo_tokens  = snapshotMutableHostInputToCuda(model_input.combo_tokens, buffer_holder_);
        global_model_input.input_lengths = snapshotMutableHostInputToCuda(model_input.input_lengths, buffer_holder_);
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
        model_output          = std::move(forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET));
        mtp::maybeOverrideLastHiddenWithMtpBuffer(
            model_output, *model_, cp_enabled ? -1 : model_input.combo_tokens.numel());
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    // eplb
    if (expert_balancer_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(eplb_step_forward)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        expert_balancer_->stepForward(*model_, executor_collector);
        executor_collector.eplb_step_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (target_only && !is_block_draft_ && canEarlyReturnTargetOnlyPrefill(parallelism_config_.dp_size)) {
        collect_prefill_metrics();
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        if (auto deferred_capture_error = model_->takeDeferredHiddenStateCaptureError();
            deferred_capture_error.has_value()) {
            for (const auto& stream : streams) {
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::EXECUTION_EXCEPTION, *deferred_capture_error);
                }
            }
            return absl::OkStatus();
        }
        if (isTpRank0() && batch_record) {
            batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
        }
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
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    // Do not consume the target publisher error until every required draft/FFN/DP
    // alignment forward has completed. If alignment itself fails, the publisher's
    // sticky fail-closed state preserves the capture error for the next request.
    if (auto deferred_capture_error = model_->takeDeferredHiddenStateCaptureError();
        deferred_capture_error.has_value()) {
        if (metrics_reporter_) {
            collectPrefillMetrics(stream_groups, metrics_collector, schedule_time_us, model_forward_us);
        }
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, *deferred_capture_error);
            }
        }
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
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        if (isTpRank0() && batch_record) {
            batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
        }
        return dispatch_prefill_only();
    }

    if (!isTpRank0() || warm_up_ || streams.size() == 0 || model_input.is_fake_stream) {
        cudaSyncAndCheck();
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

absl::Status MtpExecutor::decodeStep(const std::list<GenerateStreamPtr>& streams,
                                     MtpMetricsCollector&                metrics_collector) {
    MtpTargetLogprobs                  target_logprobs;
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

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    GptModelOutputs draft_prefill_model_output;

    SamplerOutput                         draft_sampler_output;
    speculative::SpeculativeSamplerOutput speculative_sampler_output;

    torch::Tensor                                 draft_token_ids_t;
    std::vector<GenerateStream::LinearReplayRound> replay_rounds;
    torch::Event               accept_len_ready_event = cuda_graph::makeGraphEvent();
    auto                       spec_logits_result     = std::make_shared<SpecLogitsVerifyRunner::LaunchResult>();
    int64_t                    model_forward_us       = 0;

    // Stream-async events are recorded on the main stream as soon as tensors
    // become valid. The sampler owns its host-transfer event; draft_event also
    // covers the immutable continuation hidden rows and block-draft/writeback KV writes.
    std::shared_ptr<torch::Event> draft_event;
    std::shared_ptr<torch::Event> rejection_event;
    bool                          prev_bookkeeping_synced_for_spec_logits = false;
    bool                          spec_logits_async_launched              = false;
    bool                          spec_logits_processor_present           = false;
    const int64_t                 step_start_us = autil::TimeUtility::currentTimeInMicroSeconds();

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
        validateSpeculativeTargetExecutionPolicy(speculativeTargetTransactionsEnabled(), expert_balancer_ != nullptr);
    if (!target_execution_status.ok()) {
        (void)waitPendingTargetCommitAndVerdict();
        return target_execution_status;
    }

    mtp::DSparkRoundState dspark_round_state;
    size_t                batch_size = 0;
    SpeculativeRoundGuard                     target_commit_guard(model_.get(),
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
        launchTargetVerifyPrepareAsync(proposal_input, batch_size);
        runDSparkProposal(proposal_input, stream_groups, dspark_round_state, draft_sampler_output, model_forward_us);

        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_target_and_tp_sync)");
            if (isTpRank0()) {
                batch_stream_processor_->prepareDSparkTargetVerifyModelInput(
                    dspark_round_state, model_input, draft_sampler_output.token_ids, buffer_holder_);
                draft_token_ids_t = model_input.combo_tokens.reshape(
                    {static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)});
                ensureModelInputsOnCuda(model_input, "decode.prepare_dspark_target_verify");
            }
            mtp::applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
            tpSyncModelInputs(model_input, parallelism_config_);
            ensureModelInputsOnCuda(model_input, "decode.dspark_target_verify_after_tp_sync");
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

    auto launch_spec_logits_verify_async = [&](torch::Tensor                 draft_tokens,
                                               std::shared_ptr<torch::Event> tokens_ready_event) {
        if (useStreamAsync() && useDropBroadSync()) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
            spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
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

    // Both proposal implementations have now produced the same target-verify
    // rows. Launch once here so spec-logits D2H/CPU work overlaps target verify.
    auto launch_spec_logits_phase = [&]() {
        if (spec_logits_processor_present && propose_step_ > 1 && draft_token_ids_t.defined()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(launch_spec_logits_verify_async)");
            const int64_t expected_verify_tokens =
                static_cast<int64_t>(batch_size) * static_cast<int64_t>(propose_step_ + 1);
            const int64_t actual_verify_tokens = draft_token_ids_t.numel();
            RTP_LLM_CHECK_WITH_INFO(actual_verify_tokens == expected_verify_tokens,
                                    "spec logits verify tokens mismatch: got %ld, expected %ld",
                                    actual_verify_tokens,
                                    expected_verify_tokens);
            auto draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());
            launch_spec_logits_verify_async(draft_token_ids_t, std::move(draft_tokens_ready_event));
        }
    };
    if (speculativeTargetTransactionsEnabled()) {
        absl::Status local_spec_logits_launch_status;
        try {
            launch_spec_logits_phase();
        } catch (const std::exception& e) {
            local_spec_logits_launch_status = absl::InternalError(std::string("spec-logits launch threw: ") + e.what());
        } catch (...) {
            local_spec_logits_launch_status = absl::InternalError("spec-logits launch threw an unknown exception");
        }
        auto global_spec_logits_launch_status =
            rendezvousSpeculativeTargetPhaseStatus(local_spec_logits_launch_status, "spec-logits launch");
        if (!global_spec_logits_launch_status.ok()) {
            (void)waitPendingTargetVerdict();
            return global_spec_logits_launch_status;
        }
    } else {
        // Preserve legacy exception/check behavior when the target has no
        // transactional side state requiring a TP rendezvous.
        launch_spec_logits_phase();
    }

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
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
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
                spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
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
            spec_logits_verify_async_runner_.sync(cuda_graph::graphGetCurrentStream());
        }
        if (spec_logits_processor_present && !spec_logits_result->has_active_processor) {
            return absl::InternalError(
                "MTP async spec logits processor is present but no verify artifact was produced; "
                         "disable MTP/async or implement spec verify for this processor");
        }

        // Keep legacy EPLB ordering after draft/spec-logits preparation.
        if (expert_balancer_) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(eplb_step_forward)");
            int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
            expert_balancer_->stepForward(*model_, executor_collector);
            executor_collector.eplb_step_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        }

        if (isTpRank0()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(rejection_sampling)");

            if (model_input.is_fake_stream) {
                speculative_sampler_output.accept_len =
                    torch::full({1},
                                (int64_t)(propose_step_ + 1),
                                torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
                speculative_sampler_output.accept_tokens =
                    torch::zeros({1, (int64_t)(propose_step_ + 1)},
                                 torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            } else {
                // gatherSpecSamplerInput reads host stream state updated by the previous
                // bookkeeping worker. DROP_BROAD_SYNC therefore needs this narrow sync
                // unless an earlier spec-logits narrow sync already waited.
                if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
                    RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                        "executor.mtp.decode_step(wait_prev_bookkeeping_pre_sampler,stream_count=%zu)", streams.size());
                    spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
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
                auto sampler_input_status = batch_stream_processor_->gatherSpecSamplerInput(
                    stream_groups,
                    model_output,
                    *spec_logits_result,
                    draft_sampler_output.token_ids,
                    allow_point_mass_target_probs);
                if (!sampler_input_status.ok()) {
                    return sampler_input_status.status();
                }
                auto& sampler_input = sampler_input_status.value();
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output = std::move(sampler_->forward(sampler_input));
                if (sampler_output.all_probs.defined()) {
                    sampler_output.all_probs = sampler_output.all_probs.reshape(
                        {(int64_t)batch_size, (int64_t)(propose_step_ + 1), (int64_t)vocab_size_});
                }

                // rejection sampling
                auto params = gatherSpeculativeSamplingParams(streams);
                mtp::runRejectionSampling(*speculative_sampler_,
                                          params,
                                          draft_sampler_output,
                                          sampler_output,
                                          *spec_logits_result,
                                          speculative_sampler_output);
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
        if (metrics_reporter_) {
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

    // The post-rejection input is final here: fork the draft-prefill prepare so
    // its host work and mirror D2H waits overlap the post-rejection broadcast
    // and the commit's GPU tail instead of serializing the step boundary. The
    // runner joins below before runDraftPrefillForward; a worker failure
    // surfaces at that sync, before the forward consumes the prepared state.
    // The prepare reads only lengths/tables/metadata, all final at this point;
    // the tensors the broadcast overwrites in place on non-root ranks are
    // consumed inside the forward, after the join.
    launchDraftPrefillPrepareAsync(model_input, /*post_rejection=*/true);
    broadcastPostRejectionInputs(model_input);

    draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    {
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

    const bool publish_output = isTpRank0() && !warm_up_ && !streams.empty() && !model_input.is_fake_stream;
    // Every rank already receives the accepted tokens/lengths and computes
    // identical TP-gathered extend logits. Retain these until scheduling decides
    // whether this committed batch can continue without another payload transfer.
    const bool local_continuation = !is_block_draft_ && deviceSpeculativeHandoffEnabled() && !mtp_indexer_share_enabled_
                                    && useStreamAsync() && useDeviceInput() && is_linear_attention_model_
                                    && draft_input_template
                                    && !warm_up_ && !model_input.is_fake_stream;
    SamplerOutput draft_prefill_sampler_output;
    torch::Tensor                                    next_history;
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
        if (engram_anchor_windows.defined()) {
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
                                                           model_input.combo_position_ids,
                                                           next_state_kv_block_id,
                                                           next_state_kv_kernel_block_id,
                                                           {draft_prefill_model_output, draft_prefill_sampler_output},
                                                           draft_input_template ? &*draft_input_template : nullptr,
                                                           proactive_kv_grew,
                                                           &replay_rounds);
            if (next_history.defined()) {
                for (size_t row = 0; row < next_device_states.size(); ++row) {
                    next_device_states[row].engram_token_window_gpu =
                        next_history.narrow(0, static_cast<int64_t>(row), 1);
                }
            }
            // Include the selected continuation hidden rows in the worker's
            // readiness contract; they were produced after draft sampling.
            draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            draft_event->record(cuda_graph::graphGetCurrentStream());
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
                                                    model_input.combo_position_ids,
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
#if USING_CUDA
        // Device-state decode has stream-owned staging and graph replay
        // ordering. Peers can prepare the next round while this one executes.
        if (warm_up_ || model_input.is_fake_stream || !useStreamAsync() || !useDropBroadSync() || writeback_step != 0) {
            cudaSyncAndCheck();
        }
#else
        cudaSyncAndCheck();
#endif
        if (writeback_step != 0) {
            cache_manager_->publishWritebackStep(writeback_step);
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
        draft_event->record(cuda_graph::graphGetCurrentStream());
    }
    if (is_block_draft_ || writeback_step != 0) {
        for (const auto& stream : streams) {
            stream->setKVCacheWriteProgress(writeback_step, draft_event);
        }
    }

    metrics_collector.frontend_decode_step = std::make_unique<FrontendMetricsStep<GenerateStreamPtr>>(
        stream_groups.allStreams(), isKmonMetricReportingEnabled() && isTpRank0() && !warm_up_);
    if (isKmonMetricReportingEnabled() && (metrics_reporter_ || !metrics_collector.frontend_decode_step->empty())) {
        collectDecodeMetrics(
            stream_groups, accept_len_ready_event, speculative_sampler_output, metrics_collector, model_forward_us);
    } else {
        // Discard a delayed previous-batch numerator when collection is disabled.
        // A later request must not inherit a non-adjacent speculative sample.
        consumePendingAcceptLenMetrics();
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
                             model_input.combo_position_ids,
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
                                                   std::shared_future<absl::Status>{});
    if (dispatch_result.ok()) {
        proactive_kv_snapshot_guard.armed = false;
    }
    if (dispatch_result.ok() && next_history.defined()) {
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

bool MtpExecutor::mustWaitBeforeStreamPreparation(bool stream_async,
                                                  bool drop_broad_sync,
                                                  bool linear_attention,
                                                  bool cache_snapshot_ready) {
    return stream_async && (!drop_broad_sync || (linear_attention && !cache_snapshot_ready));
}

std::optional<GptModelInputs> MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& model_input,
                                                                          size_t                batch_size) {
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
    if (is_block_draft_) {
        batch_stream_processor_->expandDSparkTargetVerifyPositionIdsFromProposal(model_input_copy);
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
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
    if (post_rejection) {
        // The pre-rejection fork (non-hooks mode) already prepared this step;
        // AsyncRunner is single-slot, so a second launch would serialize on it.
        if (!useAsyncDraftPreparePostRejection()) {
            return;
        }
        // The host pipeline's tpSyncModelInputs rewrites non-root input
        // metadata (lengths, tables) inside the broadcast step, so only the
        // device-state pipeline — which broadcasts value tensors only — may
        // fork the prepare before it. The host pipeline keeps the sync
        // rebuild inside runDraftPrefillForward.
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
        if (!target_transactions_enabled) {
            // Focused refresh of device block tables and graph-held buffers,
            // skipping unrelated prepareAttentionInputs work.
            model_->updateKVCacheKernelBlockId(model_input);
        }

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
    for (int b = 0; b < batch && b < batch_dim; ++b) {
        const int seq_len   = sl[b];
        const int read_off  = (seq_len - 2) / sbp;
        int64_t   stream_id = -1;
        if (b < static_cast<int>(all_streams.size())) {
            auto it = all_streams.begin();
            std::advance(it, b);
            if (*it) {
                stream_id = (*it)->streamId();
            }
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
                                             const torch::Tensor& anchors) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_draft_sample)");
    const auto batch_size = static_cast<int64_t>(stream_groups.size());
    auto       temperature_cpu =
        torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true));
    auto*           temperatures         = temperature_cpu.data_ptr<float>();
    int64_t         row                  = 0;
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
        // the draft q must collapse to the argmax one-hot as well; a stochastic
        // q there tanks the acceptance rate. Only stochastic requests use the
        // request temperature.
        temperatures[row++] =
            config->stochastic() ? std::max(config->temperature, kMinDraftTemperature) : kMinDraftTemperature;
    }
    buffer_holder_.hold_host(temperature_cpu);
    auto temperature = temperature_cpu.to(base_logits.device(), /*non_blocking=*/true);
    return speculative_sampler_->sampleDSparkDraft(
        base_logits, anchors, temperature, dspark_markov_w1_, dspark_markov_w2_, draft_vocab_size_);
}

void MtpExecutor::runDSparkProposal(GptModelInputs&              proposal_input,
                                    const StreamGroups&          stream_groups,
                                    const mtp::DSparkRoundState& round_state,
                                    SamplerOutput&               draft_sampler_output,
                                    int64_t&                     model_forward_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.dspark_model_decode(batch_size=%zu)",
                                  proposal_input.input_lengths.size(0));

    const auto& draft_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    mtp::applyCacheStrideToModelInput(proposal_input, draft_cache_cfg);
    int64_t start_time_us  = autil::TimeUtility::currentTimeInMicroSeconds();
    auto    propose_output = runDSparkProposeForward(proposal_input);
    model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;

    if (isTpRank0()) {
        draft_sampler_output = is_dflash_ ?
                                   speculative_sampler_->sampleDFlashDraft(
                                       propose_output.logits, stream_groups.allStreams(), draft_vocab_size_) :
                                   sampleDSparkDraft(stream_groups, propose_output.logits, round_state.anchors);
    }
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

void MtpExecutor::collectDecodeMetrics(const StreamGroups&                          stream_groups,
                                       torch::Event&                                accept_len_ready_event,
                                       const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                       MtpMetricsCollector&                         metrics_collector,
                                       int64_t                                      model_forward_us) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(collect_metrics)");
    auto& executor_collector  = metrics_collector.executor_collector;
    auto& sp_engine_collector = metrics_collector.sp_engine_collector;

    const auto accept_len_metrics = consumePendingAcceptLenMetrics();
    // Capture per-stream priorities in batch order so the staged accept_len
    // rows can be bucketed by priority when they are consumed next step.
    std::vector<int32_t> accept_len_row_priorities;
    accept_len_row_priorities.reserve(stream_groups.size());
    for (const auto& stream : stream_groups.allStreams()) {
        accept_len_row_priorities.push_back(stream->priority());
    }
    stageAcceptLenMetrics(speculative_sampler_output.accept_len,
                          accept_len_ready_event,
                          stream_groups.size(),
                          std::move(accept_len_row_priorities));
    const int64_t total_accept_len         = accept_len_metrics.total_accept_len;
    executor_collector.generate_batch_size = stream_groups.totalModelBatchSize();
    executor_collector.execute_token_size += total_accept_len;
    executor_collector.max_seq_len = stream_groups.maxSeqLen();
    executor_collector.model_forward_us += model_forward_us;

    executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
    executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
    executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;

    sp_engine_collector.total_accepted_token_num     = total_accept_len;
    sp_engine_collector.total_stream_num             = accept_len_metrics.total_stream_num;
    sp_engine_collector.total_propose_token_num      = accept_len_metrics.total_propose_token_num;
    sp_engine_collector.spec_steps                   = propose_step_;
    metrics_collector.accepted_token_num_by_priority = accept_len_metrics.accept_len_by_priority;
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

absl::Status MtpExecutor::dispatchDecodeOutput(const StreamGroups&                          stream_groups,
                                               const std::list<GenerateStreamPtr>&          streams,
                                               const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                               const torch::Tensor&                         verify_position_ids,
                                               GptModelOutputs                              draft_prefill_model_output,
                                               SamplerOutput                                         draft_prefill_sampler_output,
                                               const std::optional<LinearReplayInputs>&              linear_replay,
                                               const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                               std::shared_ptr<torch::Event>                         draft_event,
                                               std::vector<GenerateStream::MtpAsyncDeviceState>      next_device_states,
                                               std::shared_ptr<RecordedBatch>                        recorded_batch,
                                               MtpTargetLogprobs                                     target_logprobs,
                                               std::shared_future<absl::Status>                      target_commit) {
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
                                     std::move(target_commit));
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

        // set base properties
        if (!use_mtp_snapshot) {
            stream->setReturnAllProbs(ReturnAllProbsMode::DEFAULT);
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

bool MtpExecutor::updateEplbConfig(const EPLBConfig& config) {
    if (expert_balancer_) {
        return expert_balancer_->updateEplbConfig(config);
    }
    return true;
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
    std::vector<torch::Tensor>                       accept_tokens, accept_lengths;
    states.reserve(batch_size);
    for (const auto& stream : all_streams) {
        auto state = use_device_state ? stream->getMtpAsyncDeviceState() : GenerateStream::MtpAsyncDeviceState{};
        if (state.accept_tokens_gpu.defined() && state.accept_tokens_gpu.is_cuda() && state.accept_len_gpu.defined()
            && state.accept_len_gpu.is_cuda()) {
            accept_tokens.push_back(state.accept_tokens_gpu.reshape({1, -1}));
            accept_lengths.push_back(state.accept_len_gpu.reshape({1}));
        }
        states.push_back(std::move(state));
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
        if (state.accept_tokens_gpu.defined() && state.accept_tokens_gpu.is_cuda() && state.accept_len_gpu.defined()
            && state.accept_len_gpu.is_cuda()) {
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

        model_input.input_lengths = verify_geometry ? verify_geometry->input_lengths : std::move(input_lengths);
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
    return asyncPrepareAllowed(enabled, speculativeTargetTransactionsEnabled());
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
        is_block_draft_ ? advanceVerifyPositionIds(
                              verify_position_ids, accept_len_all, batch_size, static_cast<int64_t>(propose_step_ + 1)) :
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
    decode.prefix_lengths       = torch::empty({0}, inputs.sequence_lengths.options());
    mtp::applyCacheStrideToModelInput(decode, cache_manager_->getMTPModuleCacheConfig(0));
    draft_model_->prepareAttentionInputs(decode);
}

void MtpExecutor::advanceDecodeCacheTables(GptModelInputs&      next,
                                           const torch::Tensor& previous_seq_lengths,
                                           const torch::Tensor& accept_lengths,
                                           const torch::Tensor& blocks,
                                           const torch::Tensor& kernel_blocks) {
    const auto&                 config = cache_manager_->cacheConfig();
    const auto&                 groups = config.topology().groups();
    std::vector<CacheGroupType> group_types;
    std::vector<int64_t>        physical_spans;
    std::vector<int64_t>        kernel_spans;
    group_types.reserve(groups.size());
    physical_spans.reserve(groups.size());
    kernel_spans.reserve(groups.size());
    for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
        const auto& group         = groups[group_id];
        const bool  legacy_linear = config.isLegacyLinearGroup(static_cast<int>(group_id));
        group_types.push_back(legacy_linear ? CacheGroupType::LINEAR : CacheGroupType::FULL);
        physical_spans.push_back(static_cast<int64_t>(group.seqSizePerBlock()));
        kernel_spans.push_back(static_cast<int64_t>(group.kernelSeqSizePerBlock()));
    }
    next.kv_cache_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
        blocks, previous_seq_lengths, accept_lengths, group_types, physical_spans);
    next.kv_cache_kernel_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
        kernel_blocks, previous_seq_lengths, accept_lengths, group_types, kernel_spans);
}

std::shared_ptr<MtpDecodeBatchState>
MtpExecutor::prepareDecodeBatchState(const torch::Tensor&                         prev_seq_len_all,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     const torch::Tensor&                         verify_position_ids,
                                     const torch::Tensor&                         kv_cache_block_id,
                                     const torch::Tensor&                         kv_cache_kernel_block_id,
                                     const MergedOutput&                          draft_prefill_output,
                                     const GptModelInputs*                        draft_input_template,
                                     bool                                         cache_snapshot) {
    // Rejection lengths are validated by the target commit. Speculative GPU
    // work stays bounded until that verdict, and is published only on success.
    auto       batch        = std::make_shared<MtpDecodeBatchState>();
    const auto batch_size   = prev_seq_len_all.numel();
    const auto width        = static_cast<int64_t>(propose_step_ + 1);
    batch->accept_lengths   = spec_decode_output.accept_len.clamp(1, width);
    batch->accept_tokens    = spec_decode_output.accept_tokens;
    const auto accept_i32   = batch->accept_lengths.to(torch::kInt32);
    const auto cuda_i32     = accept_i32.options();
    auto       hidden_idx   = torch::empty({batch_size}, cuda_i32.dtype(torch::kInt64));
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
    const auto positions             = (is_block_draft_ || draft_input_template || (cache_snapshot && !linear_replay_enabled)) ?
                                           advanceVerifyPositionIds(
                                               toCudaWithHostHold(verify_position_ids, buffer_holder_),
                                               batch->accept_lengths,
                                               batch_size,
                                               width) :
                                           torch::Tensor();
    next.combo_position_ids = positions.defined() ? positions.reshape({-1}) : torch::Tensor();
    // A new allocator copy invalidates batch reuse at the scheduler boundary.
    next.kv_cache_update_mapping = torch::Tensor();
    if (draft_input_template) {
        batch->target_tokens =
            batch->accept_tokens.gather(1, hidden_idx.reshape({batch_size, 1})).reshape({batch_size});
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
                                       const std::vector<GenerateStream::LinearReplayRound>* replay_rounds) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_device_continuation)");

    const auto all_streams = stream_groups.allStreams();
    const auto batch_size  = static_cast<int64_t>(all_streams.size());
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto previous_batch =
        MtpBatchStreamProcessor::publishedDecodeBatch(stream_groups, /*require_cache_snapshot=*/false);
    torch::Tensor prev_seq_len_all;
    if (batch_size > 0) {
        // Build prev_seq_len per-stream: use device state when available,
        // fall back to host seqLength for new streams without device state.
        if (previous_batch) {
            prev_seq_len_all = previous_batch->next_seq_lengths;
        } else {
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

    bool cache_snapshot = false;
    if (is_linear_attention_model_ && useDeviceInput() && kv_cache_block_id.defined() && kv_cache_block_id.is_cuda()
        && kv_cache_kernel_block_id.defined() && kv_cache_kernel_block_id.is_cuda()) {
        const auto&                 cache_config = cache_manager_->cacheConfig();
        const auto&                 groups       = cache_config.topology().groups();
        std::vector<CacheGroupType> group_types;
        bool                        has_legacy_linear = false;
        group_types.reserve(groups.size());
        for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
            const bool legacy_linear = cache_config.isLegacyLinearGroup(static_cast<int>(group_id));
            group_types.push_back(legacy_linear ? CacheGroupType::LINEAR : CacheGroupType::FULL);
            has_legacy_linear |= legacy_linear;
        }
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.size(0) == static_cast<int64_t>(group_types.size())
                                    && kv_cache_kernel_block_id.size(0) == static_cast<int64_t>(group_types.size()),
                                "MTP cache snapshot group count must match cache topology");
        cache_snapshot = !has_legacy_linear
                         || hasLinearCacheSnapshotCapacity(all_streams,
                                                           cache_config,
                                                           group_types,
                                                           kv_cache_block_id.size(2),
                                                           kv_cache_kernel_block_id.size(2),
                                                           static_cast<int64_t>(propose_step_) + 1);
    }
    auto        next_batch             = prepareDecodeBatchState(prev_seq_len_all,
                                              spec_decode_output,
                                              verify_position_ids,
                                              kv_cache_block_id,
                                              kv_cache_kernel_block_id,
                                              draft_prefill_output,
                                              draft_input_template,
                                              cache_snapshot);
    const auto& next                   = next_batch->draft_inputs;
    const auto& accept_len_gpu_all     = next_batch->accept_lengths;
    const auto& accept_tokens_gpu_all  = next_batch->accept_tokens;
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
                next_batch->linear_replay_log_banks.push_back(
                    round.lease ? (1 - round.historyLogBank()) : 0);
            }
        }
    }

    // Immutable views can feed the next draft. Host publication remains
    // fenced by the target commit completion passed to the output worker.
    // Batch-split once per tensor instead of dispatching 8 * batch_size
    // per-row narrow() ops on the main decode thread.
    auto split_rows = [batch_size](const torch::Tensor& t, int64_t dim) -> std::vector<torch::Tensor> {
        return (t.defined() && batch_size > 0) ? t.split(1, dim) : std::vector<torch::Tensor>{};
    };
    auto accept_len_rows          = split_rows(accept_len_gpu_all, 0);
    auto accept_tokens_rows       = split_rows(accept_tokens_gpu_all, 0);
    auto propose_tokens_rows      = split_rows(propose_tokens_gpu_all, 0);
    auto next_seq_len_rows        = split_rows(next_seq_len_all, 0);
    auto next_position_ids_rows   = split_rows(next_position_ids_all, 0);
    auto next_kv_block_rows       = split_rows(next_kv_cache_block_id, 1);
    auto next_kv_kblock_rows      = split_rows(next_kv_cache_kernel_block_id, 1);
    auto last_hidden_rows         = split_rows(last_hidden_all, 0);

    std::vector<GenerateStream::MtpAsyncDeviceState> next_states;
    next_states.reserve(batch_size);
    size_t idx = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.batch             = reusable_batch ? next_batch : nullptr;
        state.batch_row         = reusable_batch ? static_cast<int64_t>(idx) : -1;
        state.accept_len_gpu    = std::move(accept_len_rows[idx]);
        state.accept_tokens_gpu = std::move(accept_tokens_rows[idx]);
        state.propose_tokens_gpu =
            !propose_tokens_rows.empty() ? std::move(propose_tokens_rows[idx]) : torch::Tensor();
        state.next_seq_len_gpu = std::move(next_seq_len_rows[idx]);
        state.next_position_ids_gpu =
            !next_position_ids_rows.empty() ? std::move(next_position_ids_rows[idx]) : torch::Tensor();
        state.next_kv_cache_block_id_gpu =
            !next_kv_block_rows.empty() ? std::move(next_kv_block_rows[idx]) : torch::Tensor();
        state.next_kv_cache_kernel_block_id_gpu =
            !next_kv_kblock_rows.empty() ? std::move(next_kv_kblock_rows[idx]) : torch::Tensor();
        state.last_hidden_states_gpu = !last_hidden_rows.empty() ? std::move(last_hidden_rows[idx]) : torch::Tensor();
        const auto& topk             = draft_prefill_output.model_output.mtp_indexer_topk;
        state.mtp_indexer_topk_gpu   = topk.defined() ? topk.narrow(0, idx, 1) : torch::Tensor();

        const auto previous_state = stream->getMtpAsyncDeviceState();
        const bool pending        = stream->hasPendingAsyncBookkeeping();
        const int  host_seq_len   = pending ? -1 : stream->seqLength();
        state.previous_seq_len_upper_bound =
            selectMtpPreviousSeqLenUpperBound(pending, previous_state.next_seq_len_upper_bound, host_seq_len);
        RTP_LLM_CHECK_WITH_INFO(state.previous_seq_len_upper_bound > 0,
                                "pending MTP bookkeeping requires a published sequence-length upper bound");
        state.next_seq_len_upper_bound = state.previous_seq_len_upper_bound + static_cast<int>(propose_step_ + 1);
        next_states.push_back(std::move(state));

        ++idx;
    }
    return next_states;
}

absl::Status MtpExecutor::dispatchDecodeAsync(const StreamGroups&                                    stream_groups,
                                              const speculative::SpeculativeSamplerOutput&           spec_decode_output,
                                              MergedOutput                                           draft_prefill_output,
                                              const std::optional<LinearReplayInputs>&               linear_replay,
                                              const std::vector<GenerateStream::LinearReplayRound>&  replay_rounds,
                                              std::shared_ptr<torch::Event>                          draft_event,
                                              std::vector<GenerateStream::MtpAsyncDeviceState>       next_device_states,
                                              MtpTargetLogprobs                                      target_logprobs,
                                              std::shared_future<absl::Status>                       target_commit) {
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

    auto* processor          = batch_stream_processor_.get();
    auto  spec_decode_copy   = spec_decode_output;
    auto  draft_prefill_copy = std::move(draft_prefill_output);
    auto  stream_groups_copy = stream_groups;

    auto streams_for_inc = stream_groups_copy.allStreams();
    for (auto& s : streams_for_inc) {
        s->incPendingAsyncBookkeeping();
    }

    spec_bookkeeping_runner_.launch([processor,
                                     stream_groups_copy     = std::move(stream_groups_copy),
                                     spec_decode_copy       = std::move(spec_decode_copy),
                                     draft_prefill_copy     = std::move(draft_prefill_copy),
                                     prepared_draft_hiddens = std::move(prepared_draft_hiddens),
                                     target_commit          = std::move(target_commit),
                                     draft_event,
                                     target_logprobs = std::move(target_logprobs)]() mutable {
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
        if (draft_event) {
            draft_event->block(cuda_graph::graphGetCurrentStream());
        }

        auto status =
            processor->dispatchDecode(stream_groups_copy, spec_decode_copy, draft_prefill_copy, std::move(target_logprobs), prepared_draft_hiddens);
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", status.ToString().c_str());
        }
    });

    return absl::OkStatus();
}

}  // namespace rtp_llm
