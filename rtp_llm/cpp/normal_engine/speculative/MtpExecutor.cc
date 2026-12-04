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
#include "rtp_llm/cpp/utils/LinearBlocksUtil.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/models/ModelInputsLogger.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/TreeLogitsProcessor.h"
#include "rtp_llm/cpp/utils/DeviceTensorUtils.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cstring>
#include <exception>
#include <sstream>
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

namespace {

torch::Tensor toCpuInt32(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return tensor;
    }
    auto host = tensor.is_cuda() ? tensor.cpu() : tensor;
    return (host.scalar_type() == torch::kInt32 ? host : host.to(torch::kInt32)).contiguous();
}

bool allSingleStreamFusedEligible(const std::list<GenerateStreamPtr>& streams,
                                  const GptModelInputs&               model_input,
                                  bool                                is_block_draft,
                                  bool                                warm_up,
                                  bool                                is_tp_rank0,
                                  int                                 tp_size,
                                  size_t                              propose_step) {
    return !is_block_draft && !warm_up && !model_input.is_fake_stream && is_tp_rank0 && tp_size == 1
           && propose_step >= 1 && !streams.empty()
           && std::all_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) {
                  return s && !s->isFakeStream() && s->maxBatchSize() == 1 && !s->hasNumBeams();
              });
}

}  // namespace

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
    if (is_block_draft_ && role != ModelInputsModelRole::TARGET && inputs.engram_token_windows.defined()) {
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
    if (!kHasDeviceBackend || !tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), preferredDeviceOptions(tensor.dtype()));
    }
    holder.hold_host(tensor);
    return toPreferredDevice(tensor, /*non_blocking=*/true);
}

torch::Tensor toCudaInt32WithHostHold(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    if (!kHasDeviceBackend) {
        (void)holder;
        return toPreferredInt32(tensor);
    }
    auto cuda_i32 = preferredDeviceOptions(torch::kInt32);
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
    params.do_sample    = torch::empty({(int64_t)streams.size()}, maybePinnedHostOptions(torch::kBool));
    params.force_accept = torch::empty({(int64_t)streams.size()}, torch::kBool);
    for (const auto& stream : streams) {
        const auto row                            = params.generators.size();
        params.do_sample.data_ptr<bool>()[row]    = stream->generateConfig()->stochastic();
        params.force_accept.data_ptr<bool>()[row] = stream->forceSpAccept();
        params.generators.push_back(stream->getGenerator());
    }
    return params;
}

class SpeculativeTargetCommitGuard {
public:
    explicit SpeculativeTargetCommitGuard(ModelBase* model):
        model_(model), armed_(model_ != nullptr && model_->hasSpeculativeTargetCommitHooks()) {}

    ~SpeculativeTargetCommitGuard() {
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

private:
    ModelBase* model_ = nullptr;
    bool       armed_ = false;
};

}  // namespace

torch::Tensor MtpExecutor::snapshotMutableHostInputToCuda(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    return toCudaWithHostHold(maybePinHost(tensor.clone()), holder);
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
    static const bool enabled = []() { return readEnvFlag("RTP_LLM_DEVICE_INPUT", "mtp-device-input", "enabled"); }();
    return enabled;
}

bool MtpExecutor::checkDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_DEVICE_INPUT_CHECK", "mtp-device-input", "enabled");
    }();
    return enabled;
}

void MtpExecutor::ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag) {
    if (!kHasDeviceBackend || !useDeviceInput()) {
        return;
    }

    auto to_cuda = [this, tag](torch::Tensor& tensor, const char* name) {
        if (!tensor.defined() || tensor.is_cuda()) {
            return;
        }
        if (tensor.numel() == 0) {
            tensor = torch::empty(tensor.sizes(), preferredDeviceOptions(tensor.dtype()));
            return;
        }
        if (!tensor.is_pinned()) {
            RTP_LLM_LOG_WARNING(
                "[mtp-device-input] %s.%s is CPU but not pinned; H2D falls back to blocking copy", tag, name);
            tensor = toPreferredDevice(tensor, /*non_blocking=*/false);
            return;
        }
        buffer_holder_.hold_host(tensor);
        tensor = toPreferredDevice(tensor, /*non_blocking=*/true);
    };

    to_cuda(model_input.combo_tokens, "combo_tokens");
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
    checkModelInputsOnCuda(model_input, tag);
}

void MtpExecutor::checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const {
    if (!kHasDeviceBackend || !checkDeviceInput()) {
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
    check(model_input.input_lengths, "input_lengths");
    check(model_input.sequence_lengths, "sequence_lengths");
    check(model_input.prefix_lengths, "prefix_lengths");
    check(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    check(model_input.kv_cache_block_id, "kv_cache_block_id");
    check(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    check(model_input.lm_output_indexes, "lm_output_indexes");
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
        synchronizeTorchEvent(*metrics_accept_len_ready_event_);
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
        metrics_accept_len_sum_gpu_ = torch::Tensor();
        metrics_accept_len_sum_cpu_ = maybePinHost(accept_len.to(torch::kInt64).sum().reshape({1}));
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

static SpeculativeExecutorStreamOutputPtr makeFakeSPOutputBuffer(
    DataType data_type, size_t mtp_input_hidden_size, size_t vocab_size, size_t propose_step, bool is_dspark) {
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
                     preferredDeviceOptions(dataTypeToTorchType(data_type)));
    auto fake_probs = torch::zeros({1, (int64_t)vocab_size}, preferredDeviceOptions(torch::kFloat));
    sp_buffer->all_probs     = fake_probs;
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
    auto fake_stream =
        makeFakeStream(max_new_tokens, 1 + max_new_tokens, model_config, runtime_config, resource_context);

    // Non-dspark: the fake SP buffer's hidden_states stands in for the target
    // hidden state consumed by the draft, with hc_mult * hidden_size width.
    // DSpARK gets only the single
    // target-token slot; the hidden/vocab arguments are unused on that branch.
    auto sp_buffer = makeFakeSPOutputBuffer(model_config.data_type,
                                            static_cast<size_t>(model_config.getMtpInputHiddenSize()),
                                            vocab_size,
                                            max_new_tokens,
                                            is_dspark);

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
    auto int32_gpu          = preferredDeviceOptions(torch::kInt32);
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
        .draft_all_probs_gpu          = is_dspark ? torch::Tensor() : sp_buffer->all_probs,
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
    draft_prefill_prepare_runner_(cuda_graph::graphGetStreamFromPool(false), false),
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
        dspark_cache_store_status_ = torch::empty({1}, preferredDeviceOptions(torch::kInt32));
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
                                                              warm_up_));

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
        const bool    markov_on_device =
            tensorOnPreferredDevice(dspark_markov_w1_) && tensorOnPreferredDevice(dspark_markov_w2_);
        RTP_LLM_CHECK_WITH_INFO(markov_on_device && dspark_markov_w1_.dim() == 2 && dspark_markov_w2_.dim() == 2
                                    && dspark_markov_w1_.size(1) == dspark_markov_w2_.size(1)
                                    && dspark_markov_w1_.size(0) >= static_cast<int64_t>(vocab_size_)
                                    && dspark_markov_w2_.size(0) >= static_cast<int64_t>(draft_vocab_size_)
                                    && dspark_markov_w2_.size(0) <= padded_draft_vocab_size
                                    && dspark_markov_w1_.scalar_type() == dspark_markov_w2_.scalar_type(),
                                "DSpARK Markov weights must be preferred-device [target_vocab,rank] and "
                                "[draft_vocab,rank] tensors with matching rank and dtype");
        dspark_markov_w2_ = dspark_markov_w2_.narrow(0, 0, static_cast<int64_t>(draft_vocab_size_));
        if (draft_vocab_size_ != vocab_size_) {
            RTP_LLM_CHECK_WITH_INFO(tensorOnPreferredDevice(d2t_map_) && d2t_map_.dim() == 1
                                        && d2t_map_.scalar_type() == torch::kInt64
                                        && d2t_map_.numel() == static_cast<int64_t>(draft_vocab_size_),
                                    "reduced-vocabulary DSpARK requires a preferred-device int64 d2t map with one "
                                    "entry per draft token");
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
bool MtpExecutor::isAllGreedySpeculativeBatch(const std::list<GenerateStreamPtr>& streams,
                                              const GptModelInputs&               model_input,
                                              bool                                warm_up,
                                              bool                                spec_logits_processor_present,
                                              bool                                is_tp_rank0) {
    if (warm_up || model_input.is_fake_stream || spec_logits_processor_present || !is_tp_rank0 || streams.empty()) {
        return false;
    }
    for (const auto& stream : streams) {
        if (!stream || stream->isFakeStream() || stream->maxBatchSize() != 1 || stream->hasNumBeams()) {
            return false;
        }
        const auto cfg = stream->generateConfig();
        if (!cfg) {
            return false;
        }
        const bool is_greedy = (cfg->top_k == 1 || cfg->temperature == 0.0f || !cfg->do_sample);
        if (!is_greedy) {
            return false;
        }
        if (cfg->repetition_penalty != 1.0f || cfg->presence_penalty != 0.0f || cfg->frequency_penalty != 0.0f
            || cfg->no_repeat_ngram_size.has_value() || cfg->min_new_tokens > 0 || !cfg->select_tokens_id.empty()) {
            return false;
        }
        if (cfg->return_logprobs || cfg->return_logits || cfg->return_cum_log_probs || cfg->return_hidden_states
            || cfg->return_all_hidden_states || cfg->calculate_loss != 0 || cfg->force_disable_sp_run
            || cfg->force_sp_accept || cfg->return_all_probs != ReturnAllProbsMode::NONE
            || stream->getReturnAllProbs() == ReturnAllProbsMode::ORIGINAL) {
            return false;
        }
    }
    return true;
}

speculative::SpeculativeSamplerOutput MtpExecutor::verifyGreedySpeculativeTokens(
    const std::list<GenerateStreamPtr>& streams,
    const torch::Tensor&                draft_tokens_2d,
    const torch::Tensor&                target_tokens_1d,
    size_t                              propose_step) {
    const int64_t batch_size = static_cast<int64_t>(streams.size());
    const int64_t steps      = static_cast<int64_t>(propose_step);
    const int64_t width      = steps + 1;
    RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && steps >= 1,
                            "verifyGreedySpeculativeTokens requires positive batch (%ld) and steps (%ld)",
                            batch_size,
                            steps);
    RTP_LLM_CHECK_WITH_INFO(draft_tokens_2d.defined() && draft_tokens_2d.dim() == 2
                                && draft_tokens_2d.size(0) == batch_size && draft_tokens_2d.size(1) == steps,
                            "draft_tokens_2d must be [%ld, %ld]",
                            batch_size,
                            steps);
    RTP_LLM_CHECK_WITH_INFO(target_tokens_1d.defined() && target_tokens_1d.numel() == batch_size * width,
                            "target_tokens_1d must have numel %ld, got %ld",
                            batch_size * width,
                            target_tokens_1d.defined() ? target_tokens_1d.numel() : -1);

    auto draft_cpu  = toCpuInt32(draft_tokens_2d);
    auto target_cpu = toCpuInt32(target_tokens_1d).reshape({batch_size, width}).contiguous();

    auto accept_tokens_cpu = torch::zeros({batch_size, width}, torch::TensorOptions().dtype(torch::kInt32));
    auto accept_len_cpu    = torch::zeros({batch_size}, torch::TensorOptions().dtype(torch::kInt32));

    const auto* draft_ptr  = draft_cpu.data_ptr<int32_t>();
    const auto* target_ptr = target_cpu.data_ptr<int32_t>();
    auto*       out_tok    = accept_tokens_cpu.data_ptr<int32_t>();
    auto*       out_len    = accept_len_cpu.data_ptr<int32_t>();

    for (int64_t b = 0; b < batch_size; ++b) {
        const auto* d_row = draft_ptr + b * steps;
        const auto* t_row = target_ptr + b * width;
        auto*       a_row = out_tok + b * width;
        int32_t     acc   = 0;
        for (int64_t k = 0; k < steps; ++k) {
            const int32_t t = t_row[k];
            const int32_t d = d_row[k];
            a_row[k]        = t;
            ++acc;
            if (t != d) {
                break;
            }
        }
        if (acc == steps && t_row[steps - 1] == d_row[steps - 1]) {
            a_row[steps] = t_row[steps];
            ++acc;
        }
        out_len[b] = acc;
    }

    speculative::SpeculativeSamplerOutput output;
    output.accept_tokens_cpu = accept_tokens_cpu;
    output.accept_len_cpu    = accept_len_cpu;
    output.accept_tokens     = toPreferredDevice(accept_tokens_cpu, /*non_blocking=*/false);
    output.accept_len        = toPreferredDevice(accept_len_cpu, /*non_blocking=*/false);
    return output;
}

torch::Tensor MtpExecutor::resolveFusedHeadProposals(
    std::unordered_map<int64_t, PendingProposalEntry>& pending_proposals,
    const std::list<GenerateStreamPtr>&                streams,
    const torch::Tensor&                               d0_cpu,
    const torch::Tensor&                               last_hidden_states,
    const torch::Tensor&                               kv_cache_kernel_block_id,
    const std::vector<std::string>&                    kv_cache_group_tags,
    const torch::Tensor&                               pre_verify_draft_kv_lens,
    size_t                                             propose_step,
    PyWrappedModel*                                    py_draft_head) {
    const int64_t batch_size = static_cast<int64_t>(streams.size());
    const int64_t steps      = static_cast<int64_t>(propose_step);
    RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && steps >= 1,
                            "resolveFusedHeadProposals requires positive batch (%ld) and steps (%ld)",
                            batch_size,
                            steps);
    auto proposals_2d_cpu = torch::empty({batch_size, steps}, torch::kInt32);

    std::vector<int64_t>           missing_indices;
    std::vector<GenerateStreamPtr> missing_streams;
    int64_t                        row = 0;
    for (const auto& stream : streams) {
        auto it = stream ? pending_proposals.find(stream->streamId()) : pending_proposals.end();
        if (it != pending_proposals.end() && it->second.stream.lock() == stream && it->second.tokens.defined()
            && it->second.tokens.dim() == 2 && it->second.tokens.size(0) == 1 && it->second.tokens.size(1) == steps) {
            proposals_2d_cpu[row].copy_(toCpuInt32(it->second.tokens).squeeze(0));
            pending_proposals.erase(it);
        } else {
            missing_indices.push_back(row);
            missing_streams.push_back(stream);
        }
        ++row;
    }
    if (missing_indices.empty()) {
        return proposals_2d_cpu;
    }

    RTP_LLM_CHECK_WITH_INFO(py_draft_head != nullptr && steps > 1,
                            "missing cached proposals require fused mtpPropose head");
    RTP_LLM_CHECK_WITH_INFO(d0_cpu.defined() && d0_cpu.numel() == batch_size,
                            "resolveFusedHeadProposals d0_cpu size mismatch");

    auto slice_kv_blocks = [&](const std::vector<int64_t>& indices) -> torch::Tensor {
        if (!kv_cache_kernel_block_id.defined() || kv_cache_kernel_block_id.numel() == 0
            || indices.size() == static_cast<size_t>(batch_size)) {
            return kv_cache_kernel_block_id;
        }
        auto idx = torch::tensor(indices,
                                 torch::TensorOptions().dtype(torch::kLong).device(kv_cache_kernel_block_id.device()));
        if (kv_cache_kernel_block_id.dim() == 2 && kv_cache_kernel_block_id.size(0) == batch_size) {
            return kv_cache_kernel_block_id.index_select(0, idx).contiguous();
        }
        if (kv_cache_kernel_block_id.dim() == 3 && kv_cache_kernel_block_id.size(1) == batch_size) {
            return kv_cache_kernel_block_id.index_select(1, idx).contiguous();
        }
        return kv_cache_kernel_block_id;
    };

    auto run_propose_subset = [&](const std::vector<int64_t>& indices, const torch::Tensor& seed_hiddens) {
        const int64_t sub_b = static_cast<int64_t>(indices.size());
        torch::Tensor sub_d0;
        torch::Tensor sub_kvl;
        if (sub_b == batch_size) {
            sub_d0  = d0_cpu;
            sub_kvl = pre_verify_draft_kv_lens;
        } else {
            auto idx_cpu = torch::tensor(indices, torch::kLong);
            sub_d0       = d0_cpu.index_select(0, idx_cpu).contiguous();
            sub_kvl      = (pre_verify_draft_kv_lens.defined() && pre_verify_draft_kv_lens.numel() == batch_size)
                               ? pre_verify_draft_kv_lens.index_select(0, idx_cpu).contiguous()
                               : pre_verify_draft_kv_lens;
        }
        auto rest_2d_cpu = toCpuInt32(py_draft_head->mtpPropose(sub_d0,
                                                                seed_hiddens,
                                                                slice_kv_blocks(indices),
                                                                kv_cache_group_tags,
                                                                sub_kvl,
                                                                steps - 1));
        RTP_LLM_CHECK_WITH_INFO(rest_2d_cpu.defined() && rest_2d_cpu.dim() == 2 && rest_2d_cpu.size(0) == sub_b
                                    && rest_2d_cpu.size(1) == steps - 1,
                                "fused mtpPropose shape mismatch");
        const auto* d0_ptr   = d0_cpu.data_ptr<int32_t>();
        const auto* rest_ptr = rest_2d_cpu.data_ptr<int32_t>();
        auto*       dst_ptr  = proposals_2d_cpu.data_ptr<int32_t>();
        for (int64_t j = 0; j < sub_b; ++j) {
            const int64_t b      = indices[j];
            dst_ptr[b * steps]   = d0_ptr[b];
            std::memcpy(dst_ptr + b * steps + 1, rest_ptr + j * (steps - 1), static_cast<size_t>(steps - 1) * sizeof(int32_t));
        }
    };

    if (last_hidden_states.defined() && last_hidden_states.size(0) == batch_size) {
        if (missing_indices.size() == static_cast<size_t>(batch_size)) {
            run_propose_subset(missing_indices, last_hidden_states);
        } else {
            auto idx_h = torch::tensor(
                missing_indices, torch::TensorOptions().dtype(torch::kLong).device(last_hidden_states.device()));
            run_propose_subset(missing_indices, last_hidden_states.index_select(0, idx_h).contiguous());
        }
        return proposals_2d_cpu;
    }

    std::vector<int64_t>       with_hidden_indices;
    std::vector<torch::Tensor> with_hidden_tensors;
    std::vector<int64_t>       without_hidden_indices;
    for (size_t j = 0; j < missing_indices.size(); ++j) {
        const auto&   stream = missing_streams[j];
        torch::Tensor h;
        if (stream) {
            h = stream->getLastHiddenStatesGpu();
            if (!h.defined()) {
                if (auto buf = stream->getSPOutputBuffer()) {
                    h = buf->hidden_states;
                }
            }
        }
        if (h.defined() && h.numel() > 0) {
            with_hidden_indices.push_back(missing_indices[j]);
            with_hidden_tensors.push_back(h.dim() == 1 ? h.reshape({1, -1}) : h);
        } else {
            without_hidden_indices.push_back(missing_indices[j]);
        }
    }
    if (!with_hidden_indices.empty()) {
        auto sub_hidden =
            with_hidden_tensors.size() == 1 ? with_hidden_tensors.front() : torch::cat(with_hidden_tensors, 0);
        run_propose_subset(with_hidden_indices, sub_hidden);
    }
    if (!without_hidden_indices.empty()) {
        run_propose_subset(without_hidden_indices, torch::Tensor());
    }
    return proposals_2d_cpu;
}

MtpExecutor::TargetVerifySamplingHint MtpExecutor::computeTargetVerifySamplingHint(bool supports_device_lm_head,
                                                                               bool supports_device_sampling,
                                                                               bool all_greedy_spec_batch,
                                                                               bool will_use_fused_draft_tail) {
    TargetVerifySamplingHint hint;
    hint.compute_lm_head           = supports_device_lm_head;
    hint.return_sampled_tokens     = hint.compute_lm_head && all_greedy_spec_batch && supports_device_sampling;
    hint.require_all_hidden_states = hint.compute_lm_head && !will_use_fused_draft_tail;
    return hint;
}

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

    {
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

    beginProfiledWork();
    metrics_collector.not_skip = true;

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

    auto handle_model_request_error = [&](const ModelRequestError& error) -> absl::Status {
        if (warm_up_) {
            throw;
        }
        releaseAllModelBuffers();
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, error.what());
            }
        }
        return absl::OkStatus();
    };

    auto*      py_target     = dynamic_cast<PyWrappedModel*>(model_.get());
    auto*      py_draft_tail = dynamic_cast<PyWrappedModel*>(draft_model_.get());
    const bool has_middle_chunk =
        std::any_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) { return s && s->isMiddleChunk(); });
    const bool has_mm_features = model_input.multimodal_features.has_value() && !model_input.multimodal_features->empty();
    const bool will_use_fused_draft_prefill =
        !target_only && !cp_enabled && !has_middle_chunk && !has_mm_features && py_draft_tail != nullptr
        && py_draft_tail->supportsFusedMtpCommitAndPropose()
        && allSingleStreamFusedEligible(
            streams, model_input, is_block_draft_, warm_up_, isTpRank0(), parallelism_config_.tp_size, propose_step_);
    const bool use_target_device_lm_head =
        py_target != nullptr && py_target->supportsDeviceLmHead() && !target_only;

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
        if (use_target_device_lm_head) {
            py_target->setNextForwardSamplingHint(/*compute_lm_head=*/true,
                                                  /*return_sampled_tokens=*/false,
                                                  /*require_all_hidden_states=*/!will_use_fused_draft_prefill);
        }
        try {
            model_output = std::move(forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET));
        } catch (const ModelRequestError& error) {
            return handle_model_request_error(error);
        }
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
        try {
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
            } else if (will_use_fused_draft_prefill) {
                auto input_lengths_cpu  = toCpuInt32(model_input.input_lengths);
                auto prefix_lengths_cpu = model_input.prefix_lengths.defined()
                                              ? toCpuInt32(model_input.prefix_lengths)
                                              : torch::zeros_like(input_lengths_cpu);
                auto combo_cpu          = toCpuInt32(model_input.combo_tokens);

                const int64_t batch_size = input_lengths_cpu.size(0);
                const auto*   len_ptr    = input_lengths_cpu.data_ptr<int32_t>();
                int32_t       max_len    = 1;
                for (int64_t b = 0; b < batch_size; ++b) {
                    max_len = std::max(max_len, len_ptr[b]);
                }
                auto        accept_2d = torch::zeros({batch_size, max_len}, torch::kInt32);
                const auto* src_ptr   = combo_cpu.data_ptr<int32_t>();
                auto*       dst_ptr   = accept_2d.data_ptr<int32_t>();
                int64_t     offset    = 0;
                for (int64_t b = 0; b < batch_size; ++b) {
                    const int32_t len = len_ptr[b];
                    RTP_LLM_CHECK_WITH_INFO(len > 0 && offset + len <= combo_cpu.numel(),
                                            "fused prefill token length out of bounds: b=%ld len=%d total=%ld",
                                            b,
                                            len,
                                            combo_cpu.numel());
                    std::memcpy(dst_ptr + b * max_len, src_ptr + offset, static_cast<size_t>(len) * sizeof(int32_t));
                    offset += len;
                }
                auto mtp_res = py_draft_tail->mtpCommitAndPropose(accept_2d,
                                                                  input_lengths_cpu,
                                                                  model_input.last_hidden_states,
                                                                  model_input.kv_cache_kernel_block_id,
                                                                  model_input.kv_cache_group_tags,
                                                                  prefix_lengths_cpu,
                                                                  static_cast<int64_t>(propose_step_));
                if (!mtp_res.kv_fallback_needed) {
                    RTP_LLM_CHECK_WITH_INFO(mtp_res.draft_tokens.defined() && mtp_res.draft_tokens.dim() == 2
                                                && mtp_res.draft_tokens.size(0) == batch_size
                                                && mtp_res.draft_tokens.size(1) == static_cast<int64_t>(propose_step_),
                                            "fused prefill mtpCommitAndPropose shape mismatch");
                    int64_t row = 0;
                    for (const auto& stream : stream_groups.allStreams()) {
                        pending_proposals_by_stream_id_[stream->streamId()] = PendingProposalEntry{
                            stream, mtp_res.draft_tokens.narrow(0, row, 1).contiguous()};
                        ++row;
                    }
                } else {
                    RTP_LLM_CHECK_WITH_INFO(mtp_res.draft_tokens.defined() && mtp_res.draft_tokens.dim() == 2
                                                && mtp_res.draft_tokens.size(0) == batch_size
                                                && mtp_res.draft_tokens.size(1) >= 1,
                                            "fused prefill mtpCommitAndPropose fallback missing d_0");
                    for (const auto& stream : stream_groups.allStreams()) {
                        pending_proposals_by_stream_id_.erase(stream->streamId());
                    }
                }
                auto d0_cpu = mtp_res.draft_tokens.narrow(1, 0, 1).contiguous();
                draft_sampler_output.token_ids                = toPreferredDevice(d0_cpu, /*non_blocking=*/false);
                draft_sampler_output.token_ids_are_point_mass = true;
                draft_model_output                            = GptModelOutputs();
            } else {
                draft_model_output = std::move(forwardModel(draft_model_.get(), model_input, ModelInputsModelRole::DRAFT));
            }
        } catch (const ModelRequestError& error) {
            return handle_model_request_error(error);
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

    if (cp_enabled && !is_block_draft_ && !will_use_fused_draft_prefill) {
        draft_last_hidden_states = draft_model_->getMtpLastHiddenStates(stream_groups.totalSamplerBatchSizeOut());
        RTP_LLM_CHECK_WITH_INFO(draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0,
                                "CP MTP draft last-hidden buffer must contain per-request rows");
    } else if (!is_block_draft_ && !will_use_fused_draft_prefill) {
        mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_model_output, *draft_model_);
    }

    // draft model sample
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_sample)");
        if (is_block_draft_ || will_use_fused_draft_prefill) {
            // Seeding is commit-only, or fused mtpCommitAndPropose already sampled.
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

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    GptModelOutputs draft_prefill_model_output;

    SamplerOutput                         draft_sampler_output;
    speculative::SpeculativeSamplerOutput speculative_sampler_output;

    // Placeholders shared across draftModelDecode and the post-rejection update.
    torch::Tensor              draft_token_probs_d_t;
    torch::Tensor              hidden_states_d_t;
    torch::Tensor              draft_token_ids_t;
    torch::Tensor              spec_token_ids_t;
    std::vector<torch::Tensor> draft_probs_list;
    std::vector<GenerateStream::LinearReplayRound> replay_rounds;
    torch::Event               accept_len_ready_event = cuda_graph::makeGraphEvent();
    auto                       spec_logits_result     = std::make_shared<SpecLogitsVerifyRunner::LaunchResult>();
    int64_t                    model_forward_us       = 0;

    // rejection_event guards accept_len/tokens D2H. draft_event guards the worker's
    // sampler reads and also covers block-draft KV writes on the compute stream.
    std::shared_ptr<torch::Event> rejection_event;
    std::shared_ptr<torch::Event> draft_event;
    bool                          prev_bookkeeping_synced_for_spec_logits = false;
    bool                          spec_logits_async_launched              = false;
    bool                          spec_logits_processor_present           = false;
    const int64_t                 step_start_us = autil::TimeUtility::currentTimeInMicroSeconds();

    // StreamGroups snapshots scheduling metadata. Wait for any mutable
    // bookkeeping/KV-swap state that has not yet reached a safe snapshot.
    waitPreviousBookkeepingBeforeStreamPreparation(streams);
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

    for (auto it = pending_proposals_by_stream_id_.begin(); it != pending_proposals_by_stream_id_.end();) {
        if (it->second.stream.expired()) {
            it = pending_proposals_by_stream_id_.erase(it);
        } else {
            ++it;
        }
    }
    auto*      py_draft_head = dynamic_cast<PyWrappedModel*>(draft_model_.get());
    const bool valid_fused_streams =
        !is_block_draft_ && !warm_up_ && isTpRank0() && parallelism_config_.tp_size == 1 && !streams.empty()
        && std::all_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) {
               return s && !s->isFakeStream() && s->maxBatchSize() == 1 && !s->hasNumBeams();
           });
    const bool all_streams_have_full_proposals =
        valid_fused_streams && propose_step_ >= 1
        && std::all_of(streams.begin(), streams.end(), [&](const GenerateStreamPtr& s) {
               auto it = pending_proposals_by_stream_id_.find(s->streamId());
               if (it == pending_proposals_by_stream_id_.end() || it->second.stream.lock() != s) {
                   return false;
               }
               const auto& t = it->second.tokens;
               return t.defined() && t.dim() == 2 && t.size(0) == 1
                      && t.size(1) == static_cast<int64_t>(propose_step_);
           });
    const bool can_use_fused_head_propose = valid_fused_streams && propose_step_ > 1 && py_draft_head != nullptr
                                            && py_draft_head->supportsFusedMtpPropose();
    const bool all_streams_have_hidden =
        !streams.empty()
        && std::all_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) {
               if (!s) {
                   return false;
               }
               if (s->getLastHiddenStatesGpu().defined()) {
                   return true;
               }
               auto buf = s->getSPOutputBuffer();
               return buf != nullptr && buf->hidden_states.defined();
           });
    const bool can_skip_head_hidden_gather =
        all_streams_have_full_proposals || (can_use_fused_head_propose && !all_streams_have_hidden);

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(gather_model_input)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status =
            batch_stream_processor_->gatherDecodeModelInput(stream_groups, buffer_holder_, !can_skip_head_hidden_gather);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input = std::move(model_input_status.value());
        executor_collector.gather_model_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    const auto engram_anchor_windows = model_input.engram_token_windows;

    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_input_rank0)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // Only rank 0 owns real streams. Publish the empty-step decision through
        // tpSyncModelInputs so every TP rank enters and leaves the same collective.
        model_input.skip_run = shouldSkipEmptyDecode(streams.empty());
        if (model_input.skip_run) {
            tpSyncModelInputs(model_input, parallelism_config_);
            return absl::OkStatus();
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
        return target_execution_status;
    }

    mtp::DSparkRoundState dspark_round_state;
    size_t                batch_size                 = 0;
    bool                  used_fused_head_proposals  = false;
    torch::Tensor         pre_verify_draft_kv_lens;

    auto handle_decode_model_request_error = [&](const ModelRequestError& error,
                                                 bool                     sync_target_prepare,
                                                 bool                     sync_draft_prepare,
                                                 bool                     sync_spec_logits) -> absl::Status {
        if (warm_up_) {
            throw;
        }
        const auto current_stream = cuda_graph::graphGetCurrentStream();
        if (sync_target_prepare) {
            try {
                target_verify_prepare_runner_.sync(current_stream);
            } catch (const std::exception& e) {
                RTP_LLM_LOG_WARNING("target verify prepare drain failed after ModelRequestError: %s", e.what());
            }
        }
        if (sync_draft_prepare) {
            try {
                draft_prefill_prepare_runner_.sync(current_stream);
            } catch (const std::exception& e) {
                RTP_LLM_LOG_WARNING("draft prefill prepare drain failed after ModelRequestError: %s", e.what());
            }
        }
        if (sync_spec_logits) {
            try {
                spec_logits_verify_async_runner_.sync(current_stream);
            } catch (const std::exception& e) {
                RTP_LLM_LOG_WARNING("spec logits async drain failed after ModelRequestError: %s", e.what());
            }
        }
        releaseAllModelBuffers();
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, error.what());
            }
        }
        return absl::OkStatus();
    };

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
                return absl::OkStatus();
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
        try {
            runDSparkProposal(proposal_input, stream_groups, dspark_round_state, draft_sampler_output, model_forward_us);
        } catch (const ModelRequestError& error) {
            return handle_decode_model_request_error(
                error, /*sync_target_prepare=*/true, /*sync_draft_prepare=*/false, /*sync_spec_logits=*/false);
        }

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
            model_input.is_target_verify = false;
            if (isTpRank0()) {
                if (propose_step_ == 1) {
                    batch_stream_processor_->prepareOneStepSpecDecodeModelInput(
                        stream_groups, model_input, buffer_holder_);
                } else {
                    batch_stream_processor_->prepareDecodeDraftModelInput(stream_groups, model_input, buffer_holder_);
                }
                if (cache_manager_) {
                    RETURN_IF_STATUS_ERROR(batch_stream_processor_->gatherLinearReplayInputs(
                        stream_groups, cache_manager_->cacheConfig(), model_input, buffer_holder_, replay_rounds));
                }
                ensureModelInputsOnCuda(model_input, "decode.prepare_decode_input");
            }
            tpSyncModelInputs(model_input, parallelism_config_);
            if (model_input.skip_run) {
                return absl::OkStatus();
            }
            beginProfiledWork();
            ensureModelInputsOnCuda(model_input, "decode.after_tp_sync");
        }
        batch_size = model_input.input_lengths.size(0);
        if (model_input.prefix_lengths.defined() && model_input.prefix_lengths.numel() > 0) {
            pre_verify_draft_kv_lens = model_input.prefix_lengths.is_cuda() ? model_input.prefix_lengths.cpu()
                                                                            : model_input.prefix_lengths.clone();
        } else if (model_input.sequence_lengths.defined() && model_input.sequence_lengths.numel() > 0) {
            pre_verify_draft_kv_lens = model_input.sequence_lengths.is_cuda() ? model_input.sequence_lengths.cpu()
                                                                              : model_input.sequence_lengths.clone();
        }

        releaseAllModelBuffers();
        launchTargetVerifyPrepareAsync(model_input, batch_size);

        auto assemble_verify_from_proposals = [&](const torch::Tensor& proposals_2d_cpu) {
            const auto cuda_i32 = preferredDeviceOptions(torch::kInt32);
            if (propose_step_ == 1) {
                draft_token_ids_t = model_input.combo_tokens.reshape(
                    {static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)});
                spec_token_ids_t                              = toPreferredDevice(proposals_2d_cpu, /*non_blocking=*/false);
                draft_sampler_output.token_ids                = spec_token_ids_t;
                draft_sampler_output.all_probs                = torch::Tensor();
                draft_sampler_output.token_ids_are_point_mass = true;
                return;
            }
            bool pre_target_from_device_state = false;
            auto pre_target_token_t           = gatherPreviousTargetTokens(
                stream_groups, batch_size, useStreamAsync() || useAsyncDeviceState(), pre_target_from_device_state);
            auto pre_target_cpu =
                toCpuInt32(pre_target_token_t).reshape({static_cast<int64_t>(batch_size), 1}).contiguous();
            auto verify_2d_cpu = torch::cat({pre_target_cpu, proposals_2d_cpu}, 1).contiguous();
            draft_token_ids_t  = toPreferredDevice(verify_2d_cpu, /*non_blocking=*/false);
            spec_token_ids_t   = toPreferredDevice(proposals_2d_cpu, /*non_blocking=*/false);
            draft_sampler_output.token_ids                = spec_token_ids_t;
            draft_sampler_output.all_probs                = torch::Tensor();
            draft_sampler_output.token_ids_are_point_mass = true;
            model_input.input_lengths =
                torch::full({static_cast<int64_t>(batch_size)}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
            model_input.lm_output_indexes =
                torch::arange(0, static_cast<int64_t>(batch_size * (propose_step_ + 1)), cuda_i32);
            if (!model_input.prefix_lengths.defined() || model_input.prefix_lengths.numel() == 0) {
                model_input.prefix_lengths = model_input.sequence_lengths;
            }
            model_input.combo_tokens =
                draft_token_ids_t.reshape({static_cast<int64_t>(batch_size * (propose_step_ + 1))});
            batch_stream_processor_->expandTargetVerifyPositionIds(
                stream_groups,
                model_input,
                pre_target_from_device_state ? model_input.prefix_lengths : torch::Tensor());
            model_input.sequence_lengths   = torch::empty({0}, maybePinnedHostOptions(torch::kInt32));
            model_input.last_hidden_states = torch::Tensor();
            ensureModelInputsOnCuda(model_input, "decode.fused_propose_target_verify");
        };

        if ((all_streams_have_full_proposals || can_use_fused_head_propose) && !model_input.is_fake_stream) {
            try {
                auto d0_cpu =
                    (!all_streams_have_full_proposals && propose_step_ > 1)
                        ? toCpuInt32(model_input.combo_tokens).reshape({static_cast<int64_t>(batch_size)}).contiguous()
                        : torch::Tensor();
                auto proposals_2d_cpu = resolveFusedHeadProposals(pending_proposals_by_stream_id_,
                                                                  stream_groups.allStreams(),
                                                                  d0_cpu,
                                                                  model_input.last_hidden_states,
                                                                  model_input.kv_cache_kernel_block_id,
                                                                  model_input.kv_cache_group_tags,
                                                                  pre_verify_draft_kv_lens,
                                                                  propose_step_,
                                                                  py_draft_head);
                assemble_verify_from_proposals(proposals_2d_cpu);
                used_fused_head_proposals = true;
            } catch (const ModelRequestError& error) {
                return handle_decode_model_request_error(
                    error, /*sync_target_prepare=*/true, /*sync_draft_prepare=*/false, /*sync_spec_logits=*/false);
            }
        } else if (propose_step_ > 1) {
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode start");
            try {
                draftModelDecode(model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);
            } catch (const ModelRequestError& error) {
                return handle_decode_model_request_error(
                    error, /*sync_target_prepare=*/true, /*sync_draft_prepare=*/false, /*sync_spec_logits=*/false);
            }
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode end");
        }
    }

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
            std::shared_ptr<torch::Event> draft_tokens_ready_event;
            if (kHasDeviceBackend) {
                draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());
            }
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
            return global_spec_logits_launch_status;
        }
    } else {
        // Preserve legacy exception/check behavior when the target has no
        // transactional side state requiring a TP rendezvous.
        launch_spec_logits_phase();
    }

    // Launch draft-prefill prepare BEFORE target verify forward so it overlaps
    // with target verify GPU work instead of running serially after it. Sync
    // on this prepare happens just before draft_model_forward below.
    // DSpARK commit reuses the verify token/length geometry verbatim. Only its
    // rank-local feature tensor is bound after target forward, so attention
    // preparation can overlap target verification just like ordinary MTP.
    auto* py_target     = dynamic_cast<PyWrappedModel*>(model_.get());
    auto* py_draft_tail = dynamic_cast<PyWrappedModel*>(
        sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get());
    const bool will_use_fused_draft_tail =
        py_draft_tail != nullptr && py_draft_tail->supportsFusedMtpCommitAndPropose()
        && allSingleStreamFusedEligible(
            streams, model_input, is_block_draft_, warm_up_, isTpRank0(), parallelism_config_.tp_size, propose_step_);
    const bool all_greedy_spec_batch =
        py_target != nullptr && py_target->supportsDeviceSampling()
        && isAllGreedySpeculativeBatch(
            streams, model_input, warm_up_, spec_logits_processor_present, isTpRank0());
    if (py_target != nullptr) {
        const auto hint = computeTargetVerifySamplingHint(py_target->supportsDeviceLmHead(),
                                                          py_target->supportsDeviceSampling(),
                                                          all_greedy_spec_batch,
                                                          will_use_fused_draft_tail);
        py_target->setNextForwardSamplingHint(
            hint.compute_lm_head, hint.return_sampled_tokens, hint.require_all_hidden_states);
    }
    bool pre_rejection_draft_prepare_launched = false;
    if (!will_use_fused_draft_tail) {
        launchDraftPrefillPrepareAsync(model_input);
        pre_rejection_draft_prepare_launched = true;
    }

    SpeculativeTargetCommitGuard target_commit_guard(model_.get());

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
                return absl::InternalError(target_forward_error);
            }
        } else {
            // Preserve legacy native-exception behavior for ordinary targets,
            // while degrading recoverable ModelRequestError to per-stream errors.
            try {
                model_output = runTargetVerifyForward(model_input, stream_groups);
            } catch (const ModelRequestError& error) {
                recordLinearReplayLastUse(replay_rounds);
                target_commit_guard.dismiss();
                return handle_decode_model_request_error(error,
                                                         /*sync_target_prepare=*/false,
                                                         /*sync_draft_prepare=*/pre_rejection_draft_prepare_launched,
                                                         /*sync_spec_logits=*/spec_logits_async_launched);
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
                return global_hidden_override_status;
            }
        } else {
            mtp::maybeOverrideLastHiddenWithMtpBuffer(model_output, *model_, model_input.combo_tokens.numel());
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    SamplerOutput sampler_output;
    auto          run_sampling_and_cap = [&]() -> absl::Status {
        // trick: update draft sampler output after spec decode to avoid kernel launch overhead
        if (isTpRank0()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_draft_sampler_output)");
            if (!model_input.is_fake_stream) {
                if (is_block_draft_ || used_fused_head_proposals) {
                    // Round-head propose or fused Case A/B already populated draft_sampler_output.
                } else if (propose_step_ == 1) {
                    const bool missing_one_step_probs = std::any_of(
                        streams.begin(), streams.end(), [&](const GenerateStreamPtr& s) {
                            const auto& dev_probs = s->getDraftAllProbsGpu();
                            if ((useStreamAsync() || useAsyncDeviceState()) && dev_probs.defined()) {
                                return false;
                            }
                            auto buf = s->getSPOutputBuffer();
                            return !(buf && buf->all_probs.defined());
                        });
                    if (missing_one_step_probs && py_draft_head != nullptr && py_draft_head->supportsFusedMtpPropose()) {
                        draft_sampler_output.token_ids =
                            model_input.combo_tokens
                                .reshape({static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)})
                                .select(1, 1)
                                .reshape({static_cast<int64_t>(batch_size), 1})
                                .contiguous();
                        draft_sampler_output.all_probs                = torch::Tensor();
                        draft_sampler_output.token_ids_are_point_mass = true;
                    } else {
                        batch_stream_processor_->updateOneStepDraftSamplerOutput(
                            stream_groups, draft_sampler_output, draft_token_probs_d_t, buffer_holder_);
                    }
                } else {
                    batch_stream_processor_->updateMultiStepDraftSamplerOutput(stream_groups,
                                                                               draft_sampler_output,
                                                                               draft_token_ids_t,
                                                                               spec_token_ids_t,
                                                                               draft_token_probs_d_t,
                                                                               draft_probs_list);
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
                speculative_sampler_output.accept_len = torch::full(
                    {1}, (int64_t)(propose_step_ + 1), preferredDeviceOptions(torch::kInt32));
                speculative_sampler_output.accept_tokens = torch::zeros(
                    {1, (int64_t)(propose_step_ + 1)}, preferredDeviceOptions(torch::kInt32));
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

                auto device_sampling =
                    py_target != nullptr ? py_target->consumeDeviceSamplingResult() : PyWrappedModel::DeviceSamplingResult{};
                const bool can_use_device_sampled =
                    device_sampling.sampled_tokens.defined() && all_greedy_spec_batch
                    && !spec_logits_processor_present && draft_sampler_output.token_ids.defined()
                    && device_sampling.sampled_tokens.numel() == static_cast<int64_t>(batch_size * (propose_step_ + 1));
                if (can_use_device_sampled) {
                    speculative_sampler_output = verifyGreedySpeculativeTokens(
                        streams, draft_sampler_output.token_ids, device_sampling.sampled_tokens, propose_step_);
                } else {
                    // target model sample
                    auto sampler_input_status = batch_stream_processor_->gatherSpecSamplerInput(
                        stream_groups, model_output, *spec_logits_result, draft_sampler_output.token_ids);
                    if (!sampler_input_status.ok()) {
                        return sampler_input_status.status();
                    }
                    auto& sampler_input = sampler_input_status.value();
                    holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                    sampler_output           = std::move(sampler_->forward(sampler_input));
                    sampler_output.all_probs = sampler_output.all_probs.reshape(
                        {(int64_t)batch_size, (int64_t)(propose_step_ + 1), (int64_t)vocab_size_});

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
    auto global_sampling_status = rendezvousSpeculativeTargetSamplingStatus(local_sampling_status);
    if (!global_sampling_status.ok()) {
        target_commit_guard.dismiss();
        return global_sampling_status;
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(commit_target_side_state)");
        auto status = prepareAndCommitSpeculativeTargetState(
            speculative_sampler_output.accept_len, batch_size, model_input.is_fake_stream);
        if (!status.ok()) {
            // The helper has already issued the rank-symmetric abort.
            target_commit_guard.dismiss();
            return status;
        }
        target_commit_guard.dismiss();
    }

    SamplerOutput draft_prefill_sampler_output;
    if (will_use_fused_draft_tail) {
        if (isTpRank0()) {
#if USING_CUDA || USING_ROCM
            if (metrics_reporter_) {
                accept_len_ready_event.record(cuda_graph::graphGetCurrentStream());
            }
#endif
        }
        if (kHasDeviceBackend && useStreamAsync()) {
            rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            rejection_event->record(cuda_graph::graphGetCurrentStream());
        }
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        if (!warm_up_ && useStreamAsync() && target_logprobs.retainsFullLmHeadStorage()) {
            early_target_logprobs_finalize_state = launchEarlyMtpTargetLogprobsFinalize(
                stream_groups, speculative_sampler_output, std::move(target_logprobs), rejection_event);
            model_output.logits = torch::Tensor();
        }
        try {
            const auto accepted =
                mtp::getHostAcceptedTokens(speculative_sampler_output, /*wait_for_transfer=*/true);
            auto mtp_res = py_draft_tail->mtpCommitAndPropose(accepted.token_ids,
                                                              accepted.lengths,
                                                              model_output.all_hidden_states,
                                                              model_input.kv_cache_kernel_block_id,
                                                              model_input.kv_cache_group_tags,
                                                              pre_verify_draft_kv_lens,
                                                              static_cast<int64_t>(propose_step_));
            if (!mtp_res.kv_fallback_needed) {
                RTP_LLM_CHECK_WITH_INFO(mtp_res.draft_tokens.defined() && mtp_res.draft_tokens.dim() == 2
                                            && mtp_res.draft_tokens.size(0) == static_cast<int64_t>(batch_size)
                                            && mtp_res.draft_tokens.size(1) == static_cast<int64_t>(propose_step_),
                                        "fused decode mtpCommitAndPropose shape mismatch");
                int64_t row = 0;
                for (const auto& stream : stream_groups.allStreams()) {
                    pending_proposals_by_stream_id_[stream->streamId()] = PendingProposalEntry{
                        stream, mtp_res.draft_tokens.narrow(0, row, 1).contiguous()};
                    ++row;
                }
            } else {
                RTP_LLM_CHECK_WITH_INFO(mtp_res.draft_tokens.defined() && mtp_res.draft_tokens.dim() == 2
                                            && mtp_res.draft_tokens.size(0) == static_cast<int64_t>(batch_size)
                                            && mtp_res.draft_tokens.size(1) >= 1,
                                        "fused decode mtpCommitAndPropose fallback missing d_0");
                for (const auto& stream : stream_groups.allStreams()) {
                    pending_proposals_by_stream_id_.erase(stream->streamId());
                }
            }
            auto d0_cpu = mtp_res.draft_tokens.narrow(1, 0, 1).contiguous();
            draft_prefill_sampler_output.token_ids                = toPreferredDevice(d0_cpu, /*non_blocking=*/false);
            draft_prefill_sampler_output.token_ids_are_point_mass = true;
            draft_prefill_model_output                            = GptModelOutputs{};
        } catch (const ModelRequestError& error) {
            finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
            return handle_decode_model_request_error(error,
                                                     /*sync_target_prepare=*/false,
                                                     /*sync_draft_prepare=*/false,
                                                     /*sync_spec_logits=*/false);
        } catch (...) {
            finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
            throw;
        }
        finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        if (!isTpRank0() || warm_up_ || streams.size() == 0 || model_input.is_fake_stream) {
            cudaSyncAndCheck();
            if (writeback_step != 0) {
                cache_manager_->publishWritebackStep(writeback_step);
            }
            releaseAllModelBuffers();
            return absl::OkStatus();
        }
    } else {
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
                    model_input, model_output, speculative_sampler_output, batch_size, hidden_states_d_t, buffer_holder_);
            }
#if USING_CUDA || USING_ROCM
            if (metrics_reporter_) {
                accept_len_ready_event.record(cuda_graph::graphGetCurrentStream());
            }
#endif
        } else {
            if (is_block_draft_) {
                RTP_LLM_CHECK_WITH_INFO(model_output.all_hidden_states.defined(),
                                        "dspark target TP rank did not bind the MTP hidden buffer");
                batch_stream_processor_->updateDecodePostDSparkCommitInput(
                    model_input, model_output.all_hidden_states, batch_size);
            } else {
                model_input.is_target_verify   = false;
                const auto cuda_i32            = preferredDeviceOptions(torch::kInt32);
                model_input.lm_output_indexes  = torch::empty({(int64_t)batch_size}, cuda_i32);
                model_input.last_hidden_states = model_output.all_hidden_states;
            }
        }

        // Record before broadcast/draft work so the worker waits only for
        // accept_len/accept_tokens, not the queue tail.
        if (kHasDeviceBackend && useStreamAsync()) {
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
            } catch (const ModelRequestError& error) {
                finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
                return handle_decode_model_request_error(error,
                                                         /*sync_target_prepare=*/false,
                                                         /*sync_draft_prepare=*/false,
                                                         /*sync_spec_logits=*/false);
            } catch (...) {
                finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
                throw;
            }
            finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
            model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        }

        if (!isTpRank0() || warm_up_ || streams.size() == 0 || model_input.is_fake_stream) {
            cudaSyncAndCheck();
            if (writeback_step != 0) {
                cache_manager_->publishWritebackStep(writeback_step);
            }
            releaseAllModelBuffers();
            return absl::OkStatus();
        }

        // draft model sample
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

    // Record after the draft forward and sampling, before output dispatch can finish the request.
    if (kHasDeviceBackend && (useStreamAsync() || is_block_draft_ || writeback_step != 0)) {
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
    auto dispatch_result = dispatchDecodeOutput(stream_groups,
                                                streams,
                                                speculative_sampler_output,
                                                model_input.combo_position_ids,
                                                model_input.kv_cache_block_id,
                                                model_input.kv_cache_kernel_block_id,
                                                std::move(draft_prefill_model_output),
                                                std::move(draft_prefill_sampler_output),
                                                model_input.linear_replay,
                                                replay_rounds,
                                                std::move(rejection_event),
                                                std::move(draft_event),
                                                std::move(batch_record),
                                                std::move(target_logprobs));
    if (dispatch_result.ok() && engram_anchor_windows.defined()) {
        auto next_history = MtpBatchStreamProcessor::advanceEngramTokenWindows(
            engram_anchor_windows, speculative_sampler_output.accept_tokens, speculative_sampler_output.accept_len);
        int64_t row = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            stream->setEngramTokenWindowGpu(next_history.narrow(0, row++, 1));
        }
    }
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

GptModelInputs MtpExecutor::prepareTargetVerifyInputForAsyncPrepare(const GptModelInputs& model_input,
                                                                    size_t                batch_size) {
    const auto& cache_cfg = cache_manager_->cacheConfig();
    // NOTE: combo_tokens never used in prepare stage, so it is safe to use shallow copy
    auto model_input_copy = model_input;
    mtp::applyCacheStrideToModelInput(model_input_copy, cache_cfg);
    if (is_block_draft_) {
        batch_stream_processor_->expandDSparkTargetVerifyPositionIdsFromProposal(model_input_copy);
    } else {
        batch_stream_processor_->expandTargetVerifyPositionIdsFromBase(model_input_copy);
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
        const auto cuda_i32 = preferredDeviceOptions(torch::kInt32);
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
            model_input_copy.lm_output_indexes       = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fused)");
            invokeMtpTargetVerifyPrepare(target_prefix_lengths_for_prepare,
                                         model_input_copy.input_lengths,
                                         model_input_copy.prefix_lengths,
                                         model_input_copy.sequence_lengths_plus_1,
                                         model_input_copy.lm_output_indexes,
                                         static_cast<int32_t>(propose_step_ + 1),
                                         cuda_graph::graphGetCurrentStream().stream());
        } else
#endif
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fallback)");
            model_input_copy.input_lengths =
                torch::full({static_cast<int64_t>(batch_size)}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
            model_input_copy.lm_output_indexes       = torch::arange(0,
                                                               static_cast<int64_t>(batch_size * (propose_step_ + 1)),
                                                               static_cast<int64_t>(propose_step_ + 1),
                                                               cuda_i32);
            const auto& target_prefix_lengths        = target_prefix_lengths_for_prepare.defined() ?
                                                           target_prefix_lengths_for_prepare :
                                                           model_input.prefix_lengths;
            model_input_copy.prefix_lengths          = toCudaInt32WithHostHold(target_prefix_lengths, buffer_holder_);
            model_input_copy.sequence_lengths_plus_1 = model_input_copy.prefix_lengths + 1;
        }
    }
    model_input_copy.last_hidden_states = torch::Tensor();
    model_input_copy.sequence_lengths   = torch::empty({0}, preferredDeviceOptions(torch::kInt32));
    model_input_copy.is_target_verify   = true;
    return model_input_copy;
}

void MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& model_input, size_t batch_size) {
    if (!useAsyncPrepare()) {
        return;
    }
    auto model_input_copy = prepareTargetVerifyInputForAsyncPrepare(model_input, batch_size);
    ensureModelInputsOnCuda(model_input_copy, "decode.target_prepare");

    // Device-first inputs are produced on the main stream; the async prepare
    // stream must wait before it materializes CPU mirrors.
    std::shared_ptr<torch::Event> input_ready_event;
    if (kHasDeviceBackend) {
        input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        input_ready_event->record(cuda_graph::graphGetCurrentStream());
    }
    target_verify_prepare_runner_.launch(
        [this, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_attention_inputs)");
            if (input_ready_event) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_wait_input)");
                input_ready_event->block(cuda_graph::graphGetCurrentStream());
            }
            checkModelInputsOnCuda(model_input_copy, "decode.target_prepare.forwarded");
            {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_model_inputs)");
                model_->prepareAttentionInputs(model_input_copy);
            }
        });
}

void MtpExecutor::launchDraftPrefillPrepareAsync(const GptModelInputs& model_input, bool post_rejection) {
    if (mtp_indexer_share_enabled_) {
        return;
    }
    if (post_rejection) {
        // The pre-rejection fork (non-hooks mode) already prepared this step;
        // AsyncRunner is single-slot, so a second launch would serialize on it.
        if (!useAsyncDraftPreparePostRejection() || useAsyncPrepare()) {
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
    } else if (!useAsyncPrepare()) {
        return;
    }
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // AsyncRunner value-captures model_input on its own stream/thread, so later
    // main-stream mutations cannot affect draft prefill prepare.
    auto* draft_prefill_model         = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    auto  model_input_copy            = model_input;
    model_input_copy.is_target_verify = is_block_draft_;
    model_input_copy.is_draft_extend  = !is_block_draft_;
    mtp::applyCacheStrideToModelInput(model_input_copy, mtp_cache_cfg);
    ensureModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare");
    std::shared_ptr<torch::Event> input_ready_event;
    if (kHasDeviceBackend) {
        input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        input_ready_event->record(cuda_graph::graphGetCurrentStream());
    }
    draft_prefill_prepare_runner_.launch(
        [this, draft_prefill_model, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_draft_prefill_input)");
            if (input_ready_event) {
                input_ready_event->block(cuda_graph::graphGetCurrentStream());
            }
            checkModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare.forwarded");
            draft_prefill_model->prepareAttentionInputs(model_input_copy);
        });
    if (post_rejection) {
        draft_prefill_prepare_forked_ = true;
    }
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
    if (!target_transactions_enabled) {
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
    if (target_transactions_enabled) {
        // Transactional target side state must observe the final verify
        // geometry. Preparing here avoids stale metadata predicted before the
        // draft forward and makes prepare failures part of the target-forward
        // fail-stop boundary.
        model_->prepareAttentionInputs(model_input);
    }
    GptModelOutputs model_output = forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET);
    RTP_LLM_LOG_DEBUG("[MTP decode] target model verify forward end");
    model_input.is_target_verify = false;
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

absl::Status
MtpExecutor::prepareAndCommitSpeculativeTargetState(torch::Tensor& accept_len, size_t batch_size, bool is_fake_stream) {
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

    const auto  cuda_i32 = preferredDeviceOptions(torch::kInt32);
    std::string local_validation_error;
    try {
        if (isTpRank0()) {
            const bool valid = tensorOnPreferredDevice(accept_len) && accept_len.scalar_type() == torch::kInt32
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

    std::string local_error;
    try {
        local_error = model_->prepareSpeculativeTargetCommit(accept_len);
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
    if (auto* py_draft = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
        if (py_draft->supportsDeviceLmHead()) {
            py_draft->setNextForwardSamplingHint(/*compute_lm_head=*/true, /*return_sampled_tokens=*/false);
        }
    }
    return draft_model_->forward(model_input);
}

SamplerOutput MtpExecutor::sampleDSparkDraft(const StreamGroups&  stream_groups,
                                             const torch::Tensor& base_logits,
                                             const torch::Tensor& anchors) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_draft_sample)");
    const auto batch_size = static_cast<int64_t>(stream_groups.size());
    auto       temperature_cpu = torch::empty({batch_size}, maybePinnedHostOptions(torch::kFloat32));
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
    auto temperature = temperature_cpu.to(base_logits.device(), /*non_blocking=*/kHasDeviceBackend);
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
    if (speculativeTargetTransactionsEnabled()) {
        // Hooks mode disables the speculative early prepare. Rebuild draft
        // prefill metadata from the post-rejection input immediately before
        // the forward so no predicted lengths or late worker errors leak
        // across the target transaction boundary. When the post-rejection
        // fork already prepared this exact input on the runner, the rebuild
        // would duplicate that work; the forked flag is consumed here so a
        // throw between fork and forward falls back to the sync rebuild.
        const bool prepare_forked = std::exchange(draft_prefill_prepare_forked_, false);
        if (!prepare_forked) {
            draft_prefill_model->prepareAttentionInputs(model_input);
        }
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
                                               const torch::Tensor&                         kv_cache_block_id,
                                               const torch::Tensor&                         kv_cache_kernel_block_id,
                                               GptModelOutputs                              draft_prefill_model_output,
                                               SamplerOutput                  draft_prefill_sampler_output,
                                               const std::optional<LinearReplayInputs>& linear_replay,
                                               const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                               std::shared_ptr<torch::Event>  rejection_event,
                                               std::shared_ptr<torch::Event>  draft_event,
                                               std::shared_ptr<RecordedBatch> recorded_batch,
                                               MtpTargetLogprobs              target_logprobs) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output)");
    absl::Status result;
    if (useStreamAsync()) {
        // Hand off to a worker that waits on main-stream rejection/draft events
        // via cudaStreamWaitEvent; the main thread returns immediately. The
        // recorded_batch shared_ptr travels with the merged output; the worker
        // fills the timing fields in specUpdate and the destructor submits
        // from whichever thread drops the last reference.
        result = dispatchDecodeAsync(
            stream_groups,
            speculative_sampler_output,
            verify_position_ids,
            kv_cache_block_id,
            kv_cache_kernel_block_id,
            {std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output), std::move(recorded_batch)},
            linear_replay,
            replay_rounds,
            std::move(rejection_event),
            std::move(draft_event),
            std::move(target_logprobs));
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
    buffer_holder_.release();
    // PyWrappedModel TensorHolder release points for target/draft model-internal
    // staging buffers.
    model_->releaseBuffers();
    if (draft_model_) {
        draft_model_->releaseBuffers();
    }
    if (seed_decode_draft_model_)
        seed_decode_draft_model_->releaseBuffers();
    if (sp_prefill_draft_model_) {
        sp_prefill_draft_model_->releaseBuffers();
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

        // split streams into prefill and decode
        if (is_context) {
            prefill_streams.push_back(stream);
        } else {
            if (!use_mtp_snapshot) {
                stream->setScoreLen(propose_step_ + 1);
            }
            if (!use_mtp_snapshot && stream->getSPOutputBuffer() == nullptr && stream->isPerfTest()) {
                auto sp_output_buffer = makeFakeSPOutputBuffer(
                    data_type_, mtp_input_hidden_size_, draft_vocab_size_, propose_step_, is_block_draft_);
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
    const auto all_streams = stream_groups.allStreams();
    const auto cuda_i32    = preferredDeviceOptions(torch::kInt32);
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
        if (tensorOnPreferredDevice(state.accept_tokens_gpu) && tensorOnPreferredDevice(state.accept_len_gpu)) {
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
    auto host_tokens = torch::zeros({batch_size}, maybePinnedHostOptions(torch::kInt32));
    std::vector<torch::Tensor> rows(batch_size);
    int64_t                    row = 0;
    for (const auto& stream : all_streams) {
        const auto& state = states[row];
        if (tensorOnPreferredDevice(state.accept_tokens_gpu) && tensorOnPreferredDevice(state.accept_len_gpu)) {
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

void MtpExecutor::draftModelDecode(GptModelInputs&             model_input,
                                   const StreamGroups&         stream_groups,
                                   std::vector<torch::Tensor>& draft_probs_list,
                                   torch::Tensor&              draft_token_ids_t,
                                   int64_t&                    model_forward_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(batch_size=%zu)", model_input.combo_tokens.size(0));

    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    mtp::applyCacheStrideToModelInput(model_input, mtp_cache_cfg);

    std::vector<torch::Tensor> draft_token_columns;
    torch::Tensor              spec_prefix_lengths;

    // update TP > 0 batch_size
    size_t     batch_size       = model_input.combo_tokens.size(0);
    const auto cuda_i32         = preferredDeviceOptions(torch::kInt32);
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
                if (!tensorOnPreferredDevice(seed) || seed.numel() != mtp_indexer_topk_) {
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
                                            preferredDeviceOptions(torch::kInt32));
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
        mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_decode_model_output, *active_draft);
        RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %zu forward done", i);

        // sample
        auto fast_topk_sampler_output = fast_topk_sampler_->forward(draft_decode_model_output.logits, 1);
        auto draft_probs              = fast_topk_sampler_output.all_probs;
        auto draft_probs_reshape      = draft_probs.reshape({(int)batch_size, 1, -1});
        auto draft_token_ids          = fast_topk_sampler_output.token_ids;

        if (model_input.is_fake_stream) {
            draft_token_ids.zero_();
            draft_decode_model_output.all_hidden_states.zero_();
        }

        draft_token_ids = to_cuda_i32_flat(draft_token_ids);
        draft_token_columns.push_back(draft_token_ids);
        draft_probs_list.push_back(draft_probs_reshape);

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
#if USING_CUDA
        if (tokens_per_batch <= 8) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tokens_metadata_fused)");
            draft_token_ids_t =
                torch::empty({static_cast<int64_t>(batch_size), static_cast<int64_t>(tokens_per_batch)}, cuda_i32);
            input_lengths = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input.lm_output_indexes =
                torch::empty({static_cast<int64_t>(batch_size * tokens_per_batch)}, cuda_i32);
            invokeMtpSpecDecodeTokensMetadataPrepare(draft_token_columns,
                                                     draft_token_ids_t,
                                                     input_lengths,
                                                     model_input.lm_output_indexes,
                                                     tokens_per_batch,
                                                     at::cuda::getCurrentCUDAStream().stream());
        } else {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_cat_tokens)");
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_metadata_fused)");
                input_lengths = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
                model_input.lm_output_indexes =
                    torch::empty({static_cast<int64_t>(batch_size * tokens_per_batch)}, cuda_i32);
                invokeMtpSpecDecodeMetadataPrepare(input_lengths,
                                                   model_input.lm_output_indexes,
                                                   tokens_per_batch,
                                                   at::cuda::getCurrentCUDAStream().stream());
            }
        }
#else
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_lengths_indexes)");
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            input_lengths     = torch::full({(int64_t)batch_size}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
            model_input.lm_output_indexes =
                torch::arange(0, static_cast<int64_t>(batch_size * (propose_step_ + 1)), cuda_i32);
        }
#endif

        model_input.input_lengths  = std::move(input_lengths);
        model_input.prefix_lengths = spec_prefix_lengths;
        model_input.combo_tokens   = draft_token_ids_t.reshape({(int64_t)(batch_size * (propose_step_ + 1))});
        // Non-driver ranks have no stream-local device state, but their TP
        // prefix tensor still supplies the target position receiver's shape
        // and device. Keep that receiver on CUDA before the mixed-rank broadcast.
        const bool device_position_receiver =
            stream_groups.empty() && tensorOnPreferredDevice(model_input.prefix_lengths);
        batch_stream_processor_->expandTargetVerifyPositionIds(
            stream_groups,
            model_input,
            (pre_target_from_device_state || device_position_receiver) ? model_input.prefix_lengths : torch::Tensor());
        model_input.sequence_lengths   = torch::empty({0}, maybePinnedHostOptions(torch::kInt32));
        model_input.last_hidden_states = torch::Tensor();
        ensureModelInputsOnCuda(model_input, "draft_decode.build_spec_decode_input");

        // Since other tp ranks don't have streams, its combo_tokens' first token is not correct.
        // Thus, we need to broadcast the combo_tokens to other tp ranks.
        if (parallelism_config_.tp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tp_broadcast)");
            std::vector<torch::Tensor> broadcast_tensors{model_input.combo_tokens};
            if (model_input.combo_position_ids.defined()) {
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
    return enabled;
}

bool MtpExecutor::useAsyncDeviceState() const {
    static const bool enabled = []() {
        return readEnvFlag("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "async-device-state", "enabled");
    }();
    return enabled;
}

bool MtpExecutor::useDropBroadSync() const {
    static const bool enabled = []() { return readEnvFlag("RTP_LLM_DROP_BROAD_SYNC", "drop-broad-sync", "enabled"); }();
    return enabled;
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

torch::Tensor MtpExecutor::advanceDSparkPositionIds(const torch::Tensor& verify_position_ids,
                                                    const torch::Tensor& accept_len,
                                                    int64_t              batch_size,
                                                    int64_t              verify_width) {
    if (!verify_position_ids.defined()) {
        return torch::Tensor();
    }
    RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && verify_width > 0,
                            "DSpARK position advance requires positive batch and verify width");
    RTP_LLM_CHECK_WITH_INFO(tensorOnPreferredDevice(verify_position_ids) && tensorOnPreferredDevice(accept_len),
                            "DSpARK position advance requires preferred-device tensors");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.scalar_type() == torch::kInt32,
                            "DSpARK verify positions must be int32");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.numel() % (batch_size * verify_width) == 0,
                            "DSpARK verify position rows mismatch: numel=%ld batch=%ld width=%ld",
                            verify_position_ids.numel(),
                            batch_size,
                            verify_width);
    const int64_t position_factor = verify_position_ids.numel() / (batch_size * verify_width);
    RTP_LLM_CHECK_WITH_INFO(position_factor > 0, "DSpARK verify position factor must be positive");
    auto verify_positions = verify_position_ids.reshape({batch_size, verify_width, position_factor});
    auto accept_offsets   = accept_len.to(torch::kInt32).reshape({batch_size, 1});
    return (verify_positions.select(1, 0) + accept_offsets).to(torch::kInt32).contiguous();
}

void MtpExecutor::recordLinearReplayLastUse(const std::vector<GenerateStream::LinearReplayRound>& rounds) {
    if (rounds.empty() || !kHasDeviceBackend) {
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
    auto                          anchors           = replay.active_block_ids.clone();
    auto                          processed_lengths = replay.anchor_processed_lengths.clone();
    std::shared_ptr<torch::Event> ready;
    if (kHasDeviceBackend) {
        ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        ready->record(cuda_graph::graphGetCurrentStream());
    }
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
    torch::Tensor draft_all_probs_full =
        draft_prefill_output.sampler_output.all_probs.defined() ?
            toCudaWithHostHold(draft_prefill_output.sampler_output.all_probs, buffer_holder_) :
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
    const auto pin_i32          = maybePinnedHostOptions(torch::kInt32);
    const auto cuda_i32         = preferredDeviceOptions(torch::kInt32);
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

    // One clone for all probs
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    auto next_position_ids_all =
        is_block_draft_ ? advanceDSparkPositionIds(
                              verify_position_ids, accept_len_all, batch_size, static_cast<int64_t>(propose_step_ + 1)) :
                          torch::Tensor();

    // Assign per-stream views
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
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

        const auto next_batch_size = stream->nextBatchSize();
        if (draft_probs_all.defined() && next_batch_size > 0) {
            state.draft_all_probs_gpu = draft_probs_all.narrow(0, probs_batch_off, next_batch_size);
        }

        state.previous_seq_len_upper_bound = stream->seqLength();
        state.next_seq_len_upper_bound     = state.previous_seq_len_upper_bound;
        stream->setMtpAsyncDeviceState(std::move(state));

        probs_batch_off += next_batch_size;
        ++idx;
    }
}

absl::Status MtpExecutor::dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                              const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                              const torch::Tensor&                         verify_position_ids,
                                              const torch::Tensor&                         kv_cache_block_id,
                                              const torch::Tensor&                         kv_cache_kernel_block_id,
                                              MergedOutput                                 draft_prefill_output,
                                              const std::optional<LinearReplayInputs>&     linear_replay,
                                              const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                              std::shared_ptr<torch::Event>                rejection_event,
                                              std::shared_ptr<torch::Event>                draft_event,
                                              MtpTargetLogprobs                            target_logprobs) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output_async)");

    // The next verify may reuse the sampler's output storage. Replay windows
    // must own this round's accepted length until their log is rebuilt.
    auto accept_len_gpu_all = linear_replay ? spec_decode_output.accept_len.clone() : spec_decode_output.accept_len;
    const auto& accept_tokens_gpu_all  = spec_decode_output.accept_tokens;
    const auto& propose_tokens_gpu_all = draft_prefill_output.sampler_output.token_ids;
    const auto& draft_all_hidden_full  = draft_prefill_output.model_output.all_hidden_states;
    const auto& draft_all_probs_full   = draft_prefill_output.sampler_output.all_probs;

    auto       all_streams = stream_groups.allStreams();
    const auto batch_size  = static_cast<int64_t>(all_streams.size());
    if (linear_replay) {
        // Publish before launching host bookkeeping: the next round consumes
        // this GPU state even when specUpdate has not advanced seqLength yet.
        publishLinearReplayWindows(stream_groups, *linear_replay, replay_rounds, accept_len_gpu_all);
    }

    // --- Batch-level ops ---

    const auto cuda_i32 = preferredDeviceOptions(torch::kInt32);
    const auto cuda_i64 = preferredDeviceOptions(torch::kInt64);

    torch::Tensor prev_seq_len_all;
    torch::Tensor next_seq_len_all;
    torch::Tensor hidden_idx_all;
    if (accept_len_gpu_all.defined() && batch_size > 0) {
        // Build prev_seq_len per-stream: use device state when available,
        // fall back to host seqLength for new streams without device state.
        std::vector<torch::Tensor> prev_slices;
        prev_slices.reserve(batch_size);
        for (const auto& stream : all_streams) {
            const auto& gpu_val = stream->getNextSeqLenGpu();
            if (tensorOnPreferredDevice(gpu_val)) {
                prev_slices.push_back(gpu_val.reshape({1}));
            } else {
                prev_slices.push_back(torch::tensor({static_cast<int32_t>(stream->seqLength())}, cuda_i32));
            }
        }
        prev_seq_len_all = torch::cat(prev_slices, 0);

        next_seq_len_all = torch::empty({batch_size}, cuda_i32);
        hidden_idx_all   = torch::empty({batch_size}, cuda_i64);

        auto accept_len_i32 = accept_len_gpu_all.to(torch::kInt32);
#if USING_CUDA
        invokeMtpDispatchStatePrepare(accept_len_i32,
                                      prev_seq_len_all,
                                      next_seq_len_all,
                                      hidden_idx_all,
                                      batch_size,
                                      at::cuda::getCurrentCUDAStream().stream());
#else
        next_seq_len_all = prev_seq_len_all + accept_len_i32;
        hidden_idx_all   = (accept_len_i32.to(torch::kInt64) - 1);
#endif
    }

    // 2. Batch gather hidden states (1 gather op instead of N index_selects)
    torch::Tensor last_hidden_all;
    const auto    stream_hidden_len = static_cast<int64_t>(propose_step_ + 1);
    if (propose_step_ > 1 && !is_block_draft_ && draft_all_hidden_full.defined()) {
        const auto hidden_size  = draft_all_hidden_full.size(1);
        auto       hidden_3d    = draft_all_hidden_full.reshape({batch_size, stream_hidden_len, hidden_size});
        auto       idx_expanded = hidden_idx_all.reshape({batch_size, 1, 1}).expand({batch_size, 1, hidden_size});
        last_hidden_all         = hidden_3d.gather(1, idx_expanded).squeeze(1);
    }

    // 3. One clone for all probs
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    auto next_position_ids_all =
        is_block_draft_ ?
            advanceDSparkPositionIds(
                verify_position_ids, accept_len_gpu_all, batch_size, static_cast<int64_t>(propose_step_ + 1)) :
            torch::Tensor();

    torch::Tensor next_kv_cache_block_id;
    torch::Tensor next_kv_cache_kernel_block_id;
    if (is_linear_attention_model_ && useDeviceInput() && tensorOnPreferredDevice(kv_cache_block_id)
        && tensorOnPreferredDevice(kv_cache_kernel_block_id)) {
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.dim() == 3 && kv_cache_block_id.size(1) == batch_size,
                                "MTP physical cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        RTP_LLM_CHECK_WITH_INFO(kv_cache_kernel_block_id.dim() == 3 && kv_cache_kernel_block_id.size(1) == batch_size,
                                "MTP kernel cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        std::vector<CacheGroupType> group_types;
        const auto&                 cache_config = cache_manager_->cacheConfig();
        const auto&                 groups       = cache_config.topology().groups();
        std::vector<int64_t>        physical_spans;
        std::vector<int64_t>        kernel_spans;
        bool                        has_legacy_linear = false;
        group_types.reserve(groups.size());
        physical_spans.reserve(groups.size());
        kernel_spans.reserve(groups.size());
        for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
            const auto& group = groups[group_id];
            // Payload rows and topology IDs share canonical tag order.
            // Only legacy LINEAR rows need swaps.
            const bool legacy_linear = cache_config.isLegacyLinearGroup(static_cast<int>(group_id));
            group_types.push_back(legacy_linear ? CacheGroupType::LINEAR : CacheGroupType::FULL);
            has_legacy_linear |= legacy_linear;
            physical_spans.push_back(static_cast<int64_t>(group.seqSizePerBlock()));
            kernel_spans.push_back(static_cast<int64_t>(group.kernelSeqSizePerBlock()));
        }
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.size(0) == static_cast<int64_t>(group_types.size())
                                    && kv_cache_kernel_block_id.size(0) == static_cast<int64_t>(group_types.size()),
                                "MTP cache snapshot group count must match cache topology");
        if (!has_legacy_linear
            || hasLinearCacheSnapshotCapacity(all_streams,
                                              cache_config,
                                              group_types,
                                              kv_cache_block_id.size(2),
                                              kv_cache_kernel_block_id.size(2),
                                              static_cast<int64_t>(propose_step_) + 1)) {
            auto accept_i32        = accept_len_gpu_all.to(torch::kInt32);
            next_kv_cache_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                kv_cache_block_id, prev_seq_len_all, accept_i32, group_types, physical_spans);
            next_kv_cache_kernel_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                kv_cache_kernel_block_id, prev_seq_len_all, accept_i32, group_types, kernel_spans);
        } else {
            // This should coincide with an allocator boundary. Publishing no
            // snapshot makes the next scheduler iteration join bookkeeping and
            // rebuild both tables from authoritative host state instead of
            // risking an out-of-range CUDA gather.
            RTP_LLM_LOG_DEBUG("MTP cache snapshot capacity exhausted: physical_width=%ld kernel_width=%ld "
                              "batch=%ld; next round will synchronize and regather",
                              kv_cache_block_id.size(2),
                              kv_cache_kernel_block_id.size(2),
                              batch_size);
        }
    }

    // 4. Assign per-stream views (narrow is metadata-only, no kernel launch)
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.accept_len_gpu    = accept_len_gpu_all.narrow(0, idx, 1);
        state.accept_tokens_gpu = accept_tokens_gpu_all.narrow(0, idx, 1);
        state.propose_tokens_gpu =
            propose_tokens_gpu_all.defined() ? propose_tokens_gpu_all.narrow(0, idx, 1) : torch::Tensor();
        state.next_seq_len_gpu = next_seq_len_all.narrow(0, idx, 1);
        state.next_position_ids_gpu =
            next_position_ids_all.defined() ? next_position_ids_all.narrow(0, idx, 1) : torch::Tensor();
        state.next_kv_cache_block_id_gpu =
            next_kv_cache_block_id.defined() ? next_kv_cache_block_id.narrow(1, idx, 1) : torch::Tensor();
        state.next_kv_cache_kernel_block_id_gpu =
            next_kv_cache_kernel_block_id.defined() ? next_kv_cache_kernel_block_id.narrow(1, idx, 1) : torch::Tensor();
        state.last_hidden_states_gpu = last_hidden_all.defined() ? last_hidden_all.narrow(0, idx, 1) : torch::Tensor();
        const auto& topk             = draft_prefill_output.model_output.mtp_indexer_topk;
        state.mtp_indexer_topk_gpu   = topk.defined() ? topk.narrow(0, idx, 1) : torch::Tensor();

        const auto next_batch_size = stream->nextBatchSize();
        if (draft_probs_all.defined() && next_batch_size > 0) {
            state.draft_all_probs_gpu = draft_probs_all.narrow(0, probs_batch_off, next_batch_size);
        }

        const auto previous_state = stream->getMtpAsyncDeviceState();
        const bool pending        = stream->hasPendingAsyncBookkeeping();
        const int  host_seq_len   = pending ? -1 : stream->seqLength();
        state.previous_seq_len_upper_bound =
            selectMtpPreviousSeqLenUpperBound(pending, previous_state.next_seq_len_upper_bound, host_seq_len);
        RTP_LLM_CHECK_WITH_INFO(state.previous_seq_len_upper_bound > 0,
                                "pending MTP bookkeeping requires a published sequence-length upper bound");
        state.next_seq_len_upper_bound = state.previous_seq_len_upper_bound + static_cast<int>(propose_step_ + 1);
        stream->setMtpAsyncDeviceState(std::move(state));

        probs_batch_off += next_batch_size;
        ++idx;
    }

    // --- Launch async worker (unchanged) ---
    auto* processor          = batch_stream_processor_.get();
    auto  spec_decode_copy   = spec_decode_output;
    auto  draft_prefill_copy = std::move(draft_prefill_output);
    auto  stream_groups_copy = stream_groups;

    auto streams_for_inc = stream_groups_copy.allStreams();
    for (auto& s : streams_for_inc) {
        s->incPendingAsyncBookkeeping();
    }

    spec_bookkeeping_runner_.launch([processor,
                                     stream_groups_copy = std::move(stream_groups_copy),
                                     spec_decode_copy   = std::move(spec_decode_copy),
                                     draft_prefill_copy = std::move(draft_prefill_copy),
                                     rejection_event,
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

        if (rejection_event) {
            rejection_event->block(cuda_graph::graphGetCurrentStream());
        }
        if (draft_event) {
            draft_event->block(cuda_graph::graphGetCurrentStream());
        }

        auto status = processor->dispatchDecode(
            stream_groups_copy, spec_decode_copy, draft_prefill_copy, std::move(target_logprobs));
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", status.ToString().c_str());
        }
    });

    return absl::OkStatus();
}

}  // namespace rtp_llm
