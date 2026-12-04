#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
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
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <sstream>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#endif
#include "autil/TimeUtility.h"
#include "autil/EnvUtil.h"
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <string>
#include <type_traits>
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
            const auto& group         = groups[group_id];
            const auto  physical_size = stream->kvCache().blocks(0, group.tag).size();
            const auto  kernel_size   = stream->kvCache().kernelBlocks(0, group.tag).size();
            const auto  fits          = [previous_length, max_accept_length](size_t span, size_t row_size, int64_t width) {
                if (span == 0 || row_size > static_cast<uint64_t>(width)) {
                    return false;
                }
                const uint64_t base = static_cast<uint64_t>(previous_length - 1) / span;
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

template <typename T, typename = void>
struct EnableFp32LmHeadHelper { static bool get(const T&) { return false; } };
template <typename T>
struct EnableFp32LmHeadHelper<T, std::void_t<decltype(std::declval<const T&>().enable_fp32_lm_head)>> {
    static bool get(const T& cfg) { return cfg.enable_fp32_lm_head; }
};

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
    return requested_rows;
}

bool readEnvFlag(const char* env_name, const char* log_tag, const char* label, bool default_enabled = false) {
    const char* env = std::getenv(env_name);
    const bool  on =
        default_enabled ? !(env != nullptr && std::string(env) == "0") : (env != nullptr && std::string(env) == "1");
    RTP_LLM_LOG_INFO("[%s] %s=%s -> %s=%d", log_tag, env_name, env ? env : "(unset)", label, static_cast<int>(on));
    return on;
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

bool areStreamsGreedyVerifyEligible(const std::list<GenerateStreamPtr>& streams, const GptModelInputs& mi,
                                    bool is_dspark, bool has_custom, size_t propose_step, size_t vocab_size) {
    if (is_dspark || has_custom || mi.is_fake_stream || streams.empty() || !propose_step || !vocab_size) return false;
    for (const auto& s : streams) {
        if (!s || s->maxBatchSize() != 1 || s->hasNumBeams()) return false;
        if (!s->hasMtpCacheSnapshot() && (s->hasPendingAsyncBookkeeping() ? s->isContextStream() : s->isMiddleChunk())) return false;
        const auto& c = s->generateConfig();
        if (!c || c->stochastic() || s->returnLogits() || s->calculateSoftmaxProbs() || s->returnCumLogProbs()
            || c->return_logprobs || c->calculate_loss != 0 || c->return_all_probs != ReturnAllProbsMode::NONE) return false;
        if (c->do_sample && (c->temperature != 1.f || c->repetition_penalty != 1.f || c->presence_penalty != 0.f
                             || c->frequency_penalty != 0.f || c->no_repeat_ngram_size.value_or(0) > 0)) return false;
        for (const auto& p : s->getAllLogitsProcessorPtr()) if (p && p->mtpCapability().mode != MtpProcessorMode::SPEC_VERIFY) return false;
    }
    return true;
}

bool canUseGreedyTargetVerifyFastPath(const std::list<GenerateStreamPtr>& streams, const GptModelInputs& mi,
                                      const GptModelOutputs& mo, const SamplerOutput& dso,
                                      bool is_dspark, bool has_custom, size_t propose_step, size_t vocab_size) {
    if (!areStreamsGreedyVerifyEligible(streams, mi, is_dspark, has_custom, propose_step, vocab_size)) return false;
    const int64_t rows = (int64_t)(streams.size() * (propose_step + 1));
    const bool has_ids = mo.token_ids.defined() && mo.token_ids.is_cuda() && mo.token_ids.dim() == 2
                         && mo.token_ids.scalar_type() == torch::kInt32 && mo.token_ids.size(0) == rows && mo.token_ids.size(1) == 1;
    if (!has_ids) {
        if (!mo.logits.defined() || !mo.logits.is_cuda() || mo.logits.dim() != 2 || mo.logits.size(0) != rows
            || mo.logits.size(1) < (int64_t)vocab_size) return false;
        const auto dt = mo.logits.scalar_type();
        if (dt != torch::kBFloat16 && dt != torch::kHalf && dt != torch::kFloat32) return false;
    }
    return dso.token_ids.defined() && dso.token_ids.dim() == 2 && dso.token_ids.scalar_type() == torch::kInt32
           && dso.token_ids.size(0) == (int64_t)streams.size() && dso.token_ids.size(1) == (int64_t)propose_step;
}

struct ScopedBoolFlag {
    bool &t_, p_;
    ScopedBoolFlag(bool& t, bool v): t_(t), p_(t) { t_ = v; }
    ~ScopedBoolFlag() { t_ = p_; }
    ScopedBoolFlag(const ScopedBoolFlag&) = delete; ScopedBoolFlag& operator=(const ScopedBoolFlag&) = delete;
};

void broadcastSpecTokensAndPositions(GptModelInputs& mi, bool rank0, TensorHolder& holder) {
    if (!mi.combo_tokens.defined()) return;
    if (!mi.combo_position_ids.defined()) { execBroadcast({{mi.combo_tokens}, 0}); return; }
    const auto ts = mi.combo_tokens.sizes().vec(), ps = mi.combo_position_ids.sizes().vec();
    const int64_t tn = mi.combo_tokens.numel(), pn = mi.combo_position_ids.numel();
    if (tn + pn == 0) return;
    const auto dev = mi.combo_tokens.device(); const auto opts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto tc = [&](const torch::Tensor& t) {
        auto d = (t.device() == dev && t.scalar_type() == torch::kInt32) ? t : (dev.is_cuda() ? (holder.hold_host(t), t.to(opts, true)) : t.to(opts));
        return d.is_contiguous() ? d : d.contiguous();
    };
    torch::Tensor pk = rank0 ? (pn == 0 ? tc(mi.combo_tokens).reshape({-1})
                                        : (tn == 0 ? tc(mi.combo_position_ids).reshape({-1})
                                                   : torch::cat({tc(mi.combo_tokens).reshape({-1}), tc(mi.combo_position_ids).reshape({-1})}, 0)))
                             : torch::empty({tn + pn}, opts);
    execBroadcast({{pk}, 0});
    mi.combo_tokens = pk.narrow(0, 0, tn).reshape(ts);
    mi.combo_position_ids = pn > 0 ? pk.narrow(0, tn, pn).reshape(ps) : torch::empty(ps, opts);
}

struct ScopedSuspendLinearReplay {
    GptModelInputs& in_; std::optional<LinearReplayInputs> saved_;
    explicit ScopedSuspendLinearReplay(GptModelInputs& in): in_(in), saved_(std::move(in.linear_replay)) { in_.linear_replay.reset(); }
    ~ScopedSuspendLinearReplay() { in_.linear_replay = std::move(saved_); }
    ScopedSuspendLinearReplay(const ScopedSuspendLinearReplay&) = delete; ScopedSuspendLinearReplay& operator=(const ScopedSuspendLinearReplay&) = delete;
};

torch::Tensor slicePinnedStaging1D(torch::Tensor& buf, c10::ScalarType dtype, int64_t needed) {
    if (!buf.defined() || !buf.is_pinned() || buf.scalar_type() != dtype || buf.numel() < needed)
        buf = torch::empty({std::max<int64_t>(needed, (buf.defined() && buf.scalar_type() == dtype) ? buf.numel() : 0)},
                           torch::TensorOptions().dtype(dtype).device(torch::kCPU).pinned_memory(true));
    return buf.narrow(0, 0, needed);
}
}  // namespace

bool MtpExecutor::hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams, int64_t table_width,
                                                 int max_accept_length, int seq_size_per_block) {
    if (table_width <= 0 || max_accept_length <= 0 || seq_size_per_block <= 0) return false;
    const auto ok = [table_width](int i) { return i >= 0 && i < table_width; };
    for (const auto& s : streams) {
        if (s->hasPendingAsyncBookkeeping()) return false;
        const int plen = s->seqLength();
        if (plen <= 0) return false;
        const int c = plen - 1, n = c + max_accept_length;
        const auto cs = getCachedTokenBlockSwapIdx(c, n, seq_size_per_block), fs = getFinalTokenBlockSwapIdx(c, n, seq_size_per_block);
        if (!ok(cs.first) || !ok(cs.second) || !ok(fs.first) || !ok(fs.second)) return false;
    }
    return true;
}

namespace {

void populateSpeculativeSamplingParams(const std::list<GenerateStreamPtr>& streams, speculative::SpeculativeSamplingParams& params) {
    bool *ds = params.do_sample.data_ptr<bool>(), *fa = params.force_accept.data_ptr<bool>();
    params.generators.reserve(streams.size()); params.response_modes.reserve(streams.size());
    for (const auto& s : streams) {
        const auto row = params.generators.size();
        ds[row] = s->generateConfig()->stochastic(); fa[row] = s->forceSpAccept();
        params.generators.push_back(s->getGenerator());
        params.seeds.push_back(s->generateConfig()->random_seed);
        params.base_positions.push_back(s->seqLength());
        params.response_modes.push_back(s->generateConfig()->return_all_probs);
    }
}
}  // namespace

speculative::SpeculativeSamplingParams MtpExecutor::gatherSpeculativeSamplingParamsPinned(const std::list<GenerateStreamPtr>& streams) {
    speculative::SpeculativeSamplingParams params;
    constexpr size_t kSlots = 8;
    if (spec_do_sample_pinned_slots_.size() != kSlots) { spec_do_sample_pinned_slots_.resize(kSlots); spec_force_accept_pinned_slots_.resize(kSlots); }
    const size_t slot = spec_sampling_pinned_cursor_++ % kSlots; const int64_t bs = streams.size();
    params.do_sample = slicePinnedStaging1D(spec_do_sample_pinned_slots_[slot], torch::kBool, bs);
    params.force_accept = slicePinnedStaging1D(spec_force_accept_pinned_slots_[slot], torch::kBool, bs);
    populateSpeculativeSamplingParams(streams, params); return params;
}

speculative::SpeculativeSamplingParams MtpExecutor::gatherGreedyForceAcceptParamsPinned(const std::list<GenerateStreamPtr>& streams) {
    if (std::none_of(streams.begin(), streams.end(), [](const auto& s) { return s && s->forceSpAccept(); })) return {};
    speculative::SpeculativeSamplingParams params; constexpr size_t kSlots = 8;
    if (spec_force_accept_pinned_slots_.size() != kSlots) spec_force_accept_pinned_slots_.resize(kSlots);
    params.force_accept = slicePinnedStaging1D(spec_force_accept_pinned_slots_[spec_sampling_pinned_cursor_++ % kSlots], torch::kBool, streams.size());
    bool* p = params.force_accept.data_ptr<bool>(); size_t row = 0;
    for (const auto& s : streams) p[row++] = s && s->forceSpAccept();
    return params;
}

speculative::SpeculativeSamplingParams MtpExecutor::gatherSpeculativeSamplingParams(const std::list<GenerateStreamPtr>& streams) {
    speculative::SpeculativeSamplingParams params; const auto opts = torch::TensorOptions().dtype(torch::kBool).pinned_memory(true);
    params.do_sample = torch::empty({(int64_t)streams.size()}, opts); params.force_accept = torch::empty({(int64_t)streams.size()}, opts);
    populateSpeculativeSamplingParams(streams, params); return params;
}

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
    if (force_device_input_for_test_.has_value()) return *force_device_input_for_test_;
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

    auto keep_host = [](const torch::Tensor& s, torch::Tensor& d) { if (s.defined() && !s.is_cuda() && s.numel() > 0 && !d.defined()) d = s; };
    keep_host(model_input.input_lengths, model_input.input_lengths_host);
    keep_host(model_input.sequence_lengths, model_input.sequence_lengths_host);
    keep_host(model_input.prefix_lengths, model_input.prefix_lengths_host);
    to_cuda(model_input.combo_tokens, "combo_tokens");
    to_cuda(model_input.input_lengths, "input_lengths");
    to_cuda(model_input.sequence_lengths, "sequence_lengths");
    to_cuda(model_input.prefix_lengths, "prefix_lengths");
    to_cuda(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    to_cuda(model_input.lm_output_indexes, "lm_output_indexes");
    to_cuda(model_input.combo_position_ids, "combo_position_ids");
    to_cuda(model_input.kv_cache_block_id, "kv_cache_block_id");
    to_cuda(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    if (model_input.linear_replay.has_value()) for (auto* t : model_input.linear_replay->tensors()) to_cuda(*t, "linear_replay");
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
    check(model_input.input_lengths, "input_lengths");
    check(model_input.sequence_lengths, "sequence_lengths");
    check(model_input.prefix_lengths, "prefix_lengths");
    check(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    check(model_input.kv_cache_block_id, "kv_cache_block_id");
    check(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    check(model_input.lm_output_indexes, "lm_output_indexes");
    check(model_input.combo_position_ids, "combo_position_ids");
    if (model_input.linear_replay.has_value()) for (const auto* t : model_input.linear_replay->tensors()) check(*t, "linear_replay");
    RTP_LLM_LOG_DEBUG("[mtp-device-input] %s metadata tensors are CUDA", tag);
}

MtpExecutor::AcceptLenMetricsSnapshot MtpExecutor::consumePendingAcceptLenMetrics(bool wait_for_ready) {
    AcceptLenMetricsSnapshot snapshot;
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(consume_accept_len_metrics)");
    while (!pending_accept_len_metrics_.empty()) {
        auto& pending = pending_accept_len_metrics_.front();
        // Never wait on metrics from the host when wait_for_ready is false.
        // Retain the entire round until its pinned payload is ready, including
        // the budget frozen before proposal.
        if (pending.ready_event) {
            if (!wait_for_ready && !pending.ready_event->query()) {
                break;
            }
            if (wait_for_ready) {
                pending.ready_event->synchronize();
            }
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
                     torch::TensorOptions().dtype(dataTypeToTorchType(data_type)).device(torch::kCUDA));
    auto fake_probs =
        torch::zeros({1, (int64_t)vocab_size}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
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
        params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr)),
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
    const bool fp32_lm_head =
        EnableFp32LmHeadHelper<ModelConfig>::get(params.model_config_)
        || (params.gpt_weights.lm_head && params.gpt_weights.lm_head->kernel.defined()
            && params.gpt_weights.lm_head->kernel.scalar_type() == torch::kFloat32);
    model_init_params.emit_bf16_target_verify_logits = !fp32_lm_head && !is_block_draft_ && role_type_ != RoleType::PREFILL;
    model_init_params.stream_async_replay_prep = useStreamAsync() || useAsyncPrepare();
#if USING_CUDA || USING_ROCM
    const size_t max_reserved_step = params.sp_config.speculativeReserveStep();
    if (params.hw_kernel_config.enable_cuda_graph && model_init_params.kv_cache_layer_layout.has_value()) {
        const auto& topo = model_init_params.kv_cache_layer_layout->topology();
        RTP_LLM_CHECK_WITH_INFO(params.model_config_.max_seq_len > 0 && params.sp_config.gen_num_per_cycle >= 0, "invalid CUDA graph config");
        model_init_params.kernel_block_table_width = std::max(
            CudaGraphRunner::captureKernelBlockTableWidth(topo, static_cast<size_t>(params.model_config_.max_seq_len), max_reserved_step),
            CudaGraphRunner::captureKernelBlockTableWidth(topo, std::max<size_t>(1, size_t{1} + params.sp_config.gen_num_per_cycle)));
    }
#endif
    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(model_init_params, params.py_model, false, true, DSparkModelRole::NONE, true, dspark_prefill_commit_only_));
    }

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
                                                              false,
                                                              isTpRank0() && !warm_up_ ? metrics_reporter_ : nullptr));

    LogitsProcessorFactory::init(params.model_config_,
                                 params.grammar_config,
                                 params.sp_config.tree_decode_config,
                                 params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr);
    cudaProfilerBegin();

    for (auto& mtp_params : *propose_params->mtp_model_params_) {
        Weights draft_weights = mtp_params->gpt_weights;
        auto model_params =
            GptModelInitParams({std::move(draft_weights),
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
        model_params.quant_algo               = mtp_params->model_config_.quant_algo;
        model_params.emit_bf16_logits         = !is_block_draft_ && !dspark_prefill_commit_only_ && role_type_ != RoleType::PREFILL;
        model_params.stream_async_replay_prep = useStreamAsync() || useAsyncPrepare();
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
#if USING_CUDA
                if (!is_block_draft_ && !dspark_prefill_commit_only_ && role_type_ != RoleType::PREFILL
                    && params.hw_kernel_config.enable_cuda_graph && !mtp_indexer_share_enabled_ && propose_step_ > 1) {
                    model_params.multi_step_draft_k_steps = {static_cast<int>(propose_step_ - 1)};
                }
#endif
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
                model_params.multi_step_draft_k_steps.clear();
            }
            /** MTP separates prefill/decode graph shapes; DSpARK/DFlash block drafts separate fixed PROPOSE/COMMIT
             * entry points. */
            if (enable_cuda_graph || is_block_draft_) {
                model_params.eplb_config = EPLBConfig{};
                RTP_LLM_LOG_INFO("[speculative decoding] creating draft prefill model");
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
        break;
    }
    const auto& draft_weights = propose_params->getEngineInitParams().gpt_weights;
    d2t_map_                  = draft_model_ ? draft_model_->weights_.d2t_map : draft_weights.d2t_map;
    RTP_LLM_CHECK_WITH_INFO(!is_dflash_ || !d2t_map_.defined(), "DFlash does not use a draft-to-target vocabulary map");
    auto check_d2t = [&](const char* label) {
        RTP_LLM_CHECK_WITH_INFO(d2t_map_.defined() && d2t_map_.is_cuda() && d2t_map_.dim() == 1
                                    && d2t_map_.scalar_type() == torch::kInt64 && d2t_map_.numel() == static_cast<int64_t>(draft_vocab_size_),
                                "%s requires CUDA int64 d2t_map", label);
        const auto d2t_min = d2t_map_.min().item<int64_t>(), d2t_max = d2t_map_.max().item<int64_t>();
        RTP_LLM_CHECK_WITH_INFO(d2t_min >= 0 && d2t_max < static_cast<int64_t>(vocab_size_),
                                "%s d2t out of range [%ld,%ld] for vocab %zu", label, d2t_min, d2t_max, vocab_size_);
    };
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
        if (draft_vocab_size_ != vocab_size_) check_d2t("DSpARK");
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
    } else if (draft_vocab_size_ != vocab_size_ || (d2t_map_.defined() && d2t_map_.numel() > 0)) {
        check_d2t("MTP");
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
        fast_topk_sampler_.reset(new speculative::FastTopKSampler(d2t_map_, role_type_ == RoleType::PREFILL));
    }

    RTP_LLM_LOG_INFO("[speculative decoding] d2t_map size: %ld", d2t_map_.defined() ? d2t_map_.numel() : 0);
#if USING_CUDA
    pinned_scratch_.prewarm(cuda_graph::graphGetCurrentStream().device(), 4096, 4);
#endif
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
    bool                               skip_draft       = false;
    std::shared_ptr<RecordedBatch>     batch_record;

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
        populatePrefillPrefixLengthsHost(stream_groups, model_input);
        populatePrefillInputLengthsHost(stream_groups, model_input);
        executor_collector.gather_model_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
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
        skip_draft = isTpRank0() && canSkipPrefillDraft(stream_groups, model_input);
        broadcastPrefillHostInputsAndSkipDraft(model_input, skip_draft);
        target_only = model_input.skip_lm_head;
        if (model_input.skip_run) {
            flushPendingTpFollowerExit(true);
            return absl::OkStatus();
        }
        flushPendingTpFollowerExit(false);
        executor_collector.tp_sync_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    beginProfiledWork();
    metrics_collector.not_skip = true;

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
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        return dispatch_prefill_only();
    }

    torch::Tensor staged_tokens_cpu, staged_success_cpu;
    struct PrefillTargetD2HGuard {
        torch::Tensor last_gpu, success_gpu; std::shared_ptr<torch::Event> done_event; bool armed = false;
        void syncAndDisarm() { if (armed && done_event) done_event->synchronize(); armed = false; last_gpu.reset(); success_gpu.reset(); }
        ~PrefillTargetD2HGuard() { if (armed && done_event) try { done_event->synchronize(); } catch (...) {} }
    } prefill_d2h_guard;
    if (isTpRank0()) {
        bool update_draft_input = target_only && !is_block_draft_ && !skip_draft;
        if (target_only) {
            if (!is_block_draft_) {
                if (!useDeviceInput()) cudaSyncAndCheck();
                sampler_output.token_ids = torch::zeros({model_input.input_lengths.size(0), 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
            }
        } else {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_sample)");
            if (!model_input.is_fake_stream) {
                if (stream_groups.needReturnLogProbs())
                    if (auto rows = collectMtpPrefillLogprobRows(stream_groups, 1, model_output.logits.size(0)); !rows.empty())
                        target_logprobs = computeMtpTargetLogprobs(model_output.logits, maxMtpActiveContentTopLogprobs(stream_groups), static_cast<int64_t>(vocab_size_), rows);
                CHECK_AND_RETURN_REF(sampler_input, batch_stream_processor_->gatherSamplerInput(stream_groups, model_input, model_output));
                const auto pstreams = stream_groups.allStreams();
                sampler_input.capture_original_probs = std::any_of(pstreams.begin(), pstreams.end(), [](const auto& s) {
                    return s->generateConfig()->return_all_probs == ReturnAllProbsMode::ORIGINAL;
                });
                if (sampler_input.capture_original_probs) {
                    sampler_input.return_original_all_probs = false;
                }
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output = std::move(sampler_->forward(sampler_input));
                if (target_logprobs.defined())
                    finalizeMtpTargetLogprobs(target_logprobs, sampler_output.token_ids.select(1, sampler_output.token_ids.size(1) - 1));
                update_draft_input = !is_block_draft_ && !skip_draft;
                const bool st = sampler_output.token_ids.defined() && sampler_output.token_ids.is_cuda() && sampler_output.token_ids.dim() == 2 && sampler_output.token_ids.numel() > 0;
                const bool so = sampler_output.success.defined() && sampler_output.success.is_cuda() && sampler_output.success.numel() > 0;
                if (st || so) {
                    if (st) {
                        const int64_t bo = sampler_output.token_ids.size(0);
                        auto lg = sampler_output.token_ids.narrow(1, sampler_output.token_ids.size(1) - 1, 1);
                        prefill_d2h_guard.last_gpu = (lg.scalar_type() == torch::kInt32 ? lg : lg.to(torch::kInt32)).contiguous();
                        staged_tokens_cpu = slicePinnedStaging1D(prefill_token_ids_pinned_buf_, torch::kInt32, bo).view({bo, 1});
                    }
                    if (so) {
                        auto sg = sampler_output.success;
                        prefill_d2h_guard.success_gpu = (sg.scalar_type() == torch::kBool ? sg : sg.to(torch::kBool)).contiguous();
                        staged_success_cpu = slicePinnedStaging1D(prefill_success_pinned_buf_, torch::kBool, prefill_d2h_guard.success_gpu.numel()).view(sg.sizes());
                    }
                    if (!prefill_target_sample_ready_event_) prefill_target_sample_ready_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                    if (!prefill_target_d2h_ready_event_) prefill_target_d2h_ready_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                    prefill_target_sample_ready_event_->record(cuda_graph::graphGetCurrentStream());
                    { cuda_graph::GraphStreamGuard g(cuda_graph::toGraphStream(collect_metrics_stream_)); prefill_target_sample_ready_event_->block(collect_metrics_stream_);
                      if (st) staged_tokens_cpu.copy_(prefill_d2h_guard.last_gpu, true);
                      if (so) staged_success_cpu.copy_(prefill_d2h_guard.success_gpu, true);
                      prefill_target_d2h_ready_event_->record(collect_metrics_stream_); }
                    prefill_d2h_guard.done_event = prefill_target_d2h_ready_event_; prefill_d2h_guard.armed = true;
                }
            }
        }
        if (cp_enabled) model_input = std::move(global_model_input);
        if (!is_block_draft_ && model_input.is_fake_stream && !target_only) model_input.last_hidden_states = model_output.all_hidden_states;
        if (update_draft_input) batch_stream_processor_->updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, buffer_holder_);
    }

    if (cp_enabled && !skip_draft && !isTpRank0()) model_input = std::move(global_model_input);
    if (!skip_draft) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_forward)");
        if (cp_enabled || is_block_draft_) model_input.last_hidden_states = torch::Tensor();
        model_input.capture_hidden_states = false;
        model_input.prefer_distributed_argmax = allowDraftDistributedArgmax(model_input);
        tpSyncModelInputs(model_input, parallelism_config_);
        maybePrintModelInput(model_input, "prefill post draft model");
        int64_t t0 = autil::TimeUtility::currentTimeInMicroSeconds();
        mtp::applyCacheStrideToModelInput(model_input, cache_manager_->getMTPModuleCacheConfig(0));
        if (cp_enabled || is_block_draft_) model_input.last_hidden_states = model_output.all_hidden_states;
        if (is_block_draft_) {
            batch_stream_processor_->validatePrefillDSparkCommitInput(model_input);
            RTP_LLM_CHECK_WITH_INFO(sp_prefill_draft_model_ != nullptr, "DSpARK prefill requires a draft prefill model");
            (void)forwardModel(sp_prefill_draft_model_.get(), model_input, ModelInputsModelRole::DRAFT_PREFILL);
            draft_model_output = GptModelOutputs();
        } else {
            draft_model_output = std::move(forwardModel(draft_model_.get(), model_input, ModelInputsModelRole::DRAFT));
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - t0;
    }

    const bool dspark_cache_store_ok = finishDSparkPrefillCachePublication(model_input, streams);
    cache_store_drain_guard.disarm();
    if (!dspark_cache_store_ok) { cudaSyncAndCheck(); releaseAllModelBuffers(); return absl::OkStatus(); }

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
        return dispatch_prefill_only();
    }

    if (warm_up_ || !isTpRank0() || streams.size() == 0 || model_input.is_fake_stream) {
        if (warm_up_) {
            cudaSyncAndCheck();
        } else {
            fenceModelBufferRelease();
        }
        releaseAllModelBuffers();
        return absl::OkStatus();
    }
    if (!skip_draft) {
        if (cp_enabled && !is_block_draft_) {
            draft_last_hidden_states = draft_model_->getMtpLastHiddenStates(stream_groups.totalSamplerBatchSizeOut());
            RTP_LLM_CHECK_WITH_INFO(draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0,
                                    "CP MTP draft last-hidden buffer must contain per-request rows");
        } else if (!is_block_draft_) mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_model_output, *draft_model_);
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_sample)");
        if (!is_block_draft_) {
            fast_topk_sampler_output = mtp::resolveDraftTop1SamplerOutput(
                draft_model_output, d2t_map_, *fast_topk_sampler_, model_input.prefer_distributed_argmax,
                static_cast<int64_t>(stream_groups.totalSamplerBatchSizeOut()));
            draft_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
            draft_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
            draft_sampler_output.token_ids_are_point_mass = fast_topk_sampler_output.token_ids_are_point_mass;
        }
    }
    collect_prefill_metrics();
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dispatch_output)");
        if (batch_record) batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
        const auto prefill_streams = stream_groups.allStreams();
        const bool any_pd_sep = std::any_of(prefill_streams.begin(), prefill_streams.end(), [](const auto& s) { return s->queryPdSep(); });
        if (prefill_d2h_guard.armed) {
            if (any_pd_sep) cuda_graph::graphGetCurrentStream().synchronize();
            prefill_d2h_guard.syncAndDisarm();
            if (staged_tokens_cpu.defined()) sampler_output.token_ids = std::move(staged_tokens_cpu);
            if (staged_success_cpu.defined()) sampler_output.success = std::move(staged_success_cpu);
        } else if (any_pd_sep) cuda_graph::graphGetCurrentStream().synchronize();
        auto result = batch_stream_processor_->dispatchPrefill(
            stream_groups, {std::move(model_output), std::move(sampler_output), std::move(batch_record)},
            {std::move(draft_model_output), std::move(draft_sampler_output)}, draft_last_hidden_states, target_logprobs);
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

    const int64_t                   step_start_us      = autil::TimeUtility::currentTimeInMicroSeconds();
    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    GptModelOutputs draft_prefill_model_output;

    SamplerOutput                         draft_sampler_output, draft_prefill_sampler_output;
    speculative::SpeculativeSamplerOutput speculative_sampler_output;
    MtpTargetLogprobs                     target_logprobs;

    // Placeholders shared across draftModelDecode and the post-rejection update.
    torch::Tensor                                  draft_token_probs_d_t;
    torch::Tensor                                  hidden_states_d_t;
    torch::Tensor                                  draft_token_ids_t;
    torch::Tensor                                  spec_token_ids_t;
    std::vector<torch::Tensor>                     draft_probs_list;
    std::vector<GenerateStream::LinearReplayRound> replay_rounds;
    torch::Event                                   accept_len_ready_event = cuda_graph::makeGraphEvent();
    auto    spec_logits_result = std::make_shared<SpecLogitsVerifyRunner::LaunchResult>();
    int64_t model_forward_us   = 0;

    // rejection_event guards accept_len/tokens D2H. draft_event guards the worker's
    // sampler reads and also covers block-draft KV writes on the compute stream.
    std::shared_ptr<torch::Event> rejection_event;
    std::shared_ptr<torch::Event> draft_event;
    bool                          prev_bookkeeping_synced_for_spec_logits = false;
    bool                          spec_logits_async_launched              = false;
    bool                          spec_logits_processor_present           = false;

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
    const bool has_req = std::any_of(streams.begin(), streams.end(), [](const auto& s) { return !s->isFakeStream(); });
    const int64_t record_id = shouldRecordBatch(record_owner, has_req, stream_groups.totalModelBatchSize()) && sampleDecodeStep()
                                  ? execution_recorder.nextId() : 0;
    std::shared_ptr<RecordedBatch> batch_record;
    try { batch_record = record_id ? buildSpVerifyRecord(record_id, stream_groups) : nullptr; }
    catch (const std::exception& e) { execution_recorder.reportSnapshotError(e.what()); }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(gather_model_input)");
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status = batch_stream_processor_->gatherDecodeModelInput(stream_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input = std::move(model_input_status.value());
        executor_collector.gather_model_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    const auto engram_anchor_windows = model_input.engram_token_windows;

    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_input_rank0)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run = shouldSkipEmptyDecode(streams.empty());
        if (model_input.skip_run) {
            tpSyncModelInputs(model_input, parallelism_config_);
            flushPendingTpFollowerExit(true);
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    metrics_collector.not_skip = true;

    // TODO(yinzhi): consider beam search & lora

    struct DecodePrepareRunnersGuard {
        AsyncRunner &tv, &dp;
        bool         committed = false;
        void         dismiss() noexcept { committed = true; }
        ~DecodePrepareRunnersGuard() noexcept {
            if (committed) return;
            try {
                auto s = cuda_graph::graphGetCurrentStream();
                for (auto* r : {&tv, &dp}) {
                    try { r->sync(s); } catch (...) {}
                }
            } catch (...) {}
        }
    } prepare_runners_guard{target_verify_prepare_runner_, draft_prefill_prepare_runner_};

    DSparkRoundState         dspark_round_state;
    DSparkPackedTargetLayout packed_target_layout;
    DSparkVerifyPlan         dspark_verify_plan;
    size_t                   batch_size = 0;

    if (is_block_draft_) {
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
                flushPendingTpFollowerExit(true); prepare_runners_guard.dismiss();
                return absl::OkStatus();
            }
            flushPendingTpFollowerExit(false);
            beginProfiledWork();
            ensureModelInputsOnCuda(proposal_input, "decode.dspark_proposal_after_tp_sync");
        }
        batch_size = proposal_input.input_lengths.size(0);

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
                model_input.prefer_distributed_argmax = false;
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
            model_input.is_target_verify = false;
            if (isTpRank0()) {
                if (propose_step_ == 1) {
                    batch_stream_processor_->prepareOneStepSpecDecodeModelInput(
                        stream_groups, model_input, buffer_holder_);
                } else {
                    batch_stream_processor_->prepareDecodeDraftModelInput(stream_groups, model_input, buffer_holder_);
                    if (!useStreamAsync() && !useAsyncDeviceState() && batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::COMPACT
                        && !model_input.prefix_lengths_host.defined() && !streams.empty()) {
                        if (model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cpu()) model_input.prefix_lengths_host = model_input.prefix_lengths.contiguous();
                        else if (model_input.sequence_lengths.defined() && model_input.sequence_lengths.is_cpu()) model_input.prefix_lengths_host = model_input.sequence_lengths.contiguous();
                        else {
                            auto ht = torch::empty({(int64_t)streams.size()}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
                            int32_t* p = ht.data_ptr<int32_t>(); int64_t idx = 0;
                            for (const auto& s : stream_groups.allStreams()) p[idx++] = (int32_t)std::max(0, s->seqLength() - 1);
                            buffer_holder_.hold_host(ht); model_input.prefix_lengths_host = std::move(ht);
                        }
                    }
                }
                if (cache_manager_) {
                    RETURN_IF_STATUS_ERROR(batch_stream_processor_->gatherLinearReplayInputs(
                        stream_groups, cache_manager_->cacheConfig(), model_input, buffer_holder_, replay_rounds));
                }
                model_input.prefer_distributed_argmax = areStreamsGreedyVerifyEligible(
                    streams, model_input, is_block_draft_, has_custom_samplers_for_test_, propose_step_, vocab_size_) && !hasSpecLogitsProcessor(streams);
                ensureModelInputsOnCuda(model_input, "decode.prepare_decode_input");
            }
            tpSyncModelInputs(model_input, parallelism_config_);
            if (model_input.skip_run) {
                flushPendingTpFollowerExit(true); prepare_runners_guard.dismiss();
                return absl::OkStatus();
            }
            flushPendingTpFollowerExit(false);
            beginProfiledWork();
            ensureModelInputsOnCuda(model_input, "decode.after_tp_sync");
        }
        batch_size = model_input.input_lengths.size(0);

        releaseAllModelBuffers();
        launchTargetVerifyPrepareAsync(model_input, batch_size);
        if (propose_step_ > 1) {
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode start");
            draftModelDecode(model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode end");
        }
    }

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

    auto sync_prev_bookkeeping_for_spec = [&]() {
        if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
            sync_previous_bookkeeping();
            stream_groups                           = StreamGroups(streams);
            prev_bookkeeping_synced_for_spec_logits = true;
        }
    };
    auto launch_spec_logits_verify_async = [&](torch::Tensor                 draft_tokens,
                                               std::shared_ptr<torch::Event> tokens_ready_event) {
        sync_prev_bookkeeping_for_spec();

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
    launch_spec_logits_phase();

    bool draft_sampler_prepared = false; torch::Tensor precomputed_lm_output_indexes;
    auto prepare_draft_sampler_output_once = [&](bool zero_copy) {
        if (draft_sampler_prepared) return;
        if (isTpRank0() && !model_input.is_fake_stream && !is_block_draft_) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_draft_sampler_output)");
            if (propose_step_ == 1) batch_stream_processor_->updateOneStepDraftSamplerOutput(stream_groups, draft_sampler_output, draft_token_probs_d_t, buffer_holder_);
            else batch_stream_processor_->updateMultiStepDraftSamplerOutput(stream_groups, draft_sampler_output, draft_token_ids_t, spec_token_ids_t, draft_token_probs_d_t, draft_probs_list, zero_copy);
        }
        draft_sampler_prepared = true;
    };

    auto staged_draft_prefill_prepare = stageDraftPrefillPrepareAsync(model_input);

    {
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    run_target_forward = [&]() -> absl::Status {
            try {
                model_output = runTargetVerifyForward(model_input, stream_groups);
            } catch (...) {
                recordLinearReplayLastUse(replay_rounds);
                throw;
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
        absl::Status target_status;
        if (is_dspark_ && isTpRank0()) {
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
            target_status = run_target_forward();
        } else {
            target_status = run_target_forward();
        }
        if (!target_status.ok()) {
            return target_status;
        }

        dispatchStagedDraftPrefillPrepareAsync(std::move(staged_draft_prefill_prepare));
        mtp::maybeOverrideLastHiddenWithMtpBuffer(model_output, *model_, model_input.combo_tokens.numel());
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    SamplerOutput sampler_output;
    auto run_sampling_and_cap = [&]() -> absl::Status {
        const bool zero_copy = !spec_logits_processor_present
            && areStreamsGreedyVerifyEligible(streams, model_input, is_block_draft_, has_custom_samplers_for_test_, propose_step_, vocab_size_);
        prepare_draft_sampler_output_once(zero_copy);
        if (spec_logits_processor_present && !spec_logits_async_launched) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_inline)");
            sync_prev_bookkeeping_for_spec();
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
            } else if (canUseGreedyTargetVerifyFastPath(streams, model_input, model_output, draft_sampler_output,
                                                        is_block_draft_, has_custom_samplers_for_test_, propose_step_, vocab_size_)) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(greedy_verify_fast_path)");
                torch::Tensor tids;
                auto mask_logits = [&](torch::Tensor src) {
                    if (spec_logits_result->has_active_processor) {
                        src = src.narrow(1, 0, (int64_t)vocab_size_).contiguous();
                        if (spec_logits_result->ready_event) spec_logits_result->ready_event->block(cuda_graph::graphGetCurrentStream());
                        SpecLogitsVerifyRunner::applyMaskToLogits(src, *spec_logits_result, vocab_size_);
                    }
                    return src;
                };
#if USING_CUDA
                if (!spec_logits_result->has_active_processor && model_output.token_ids.defined() && model_output.token_ids.is_cuda()
                    && model_output.token_ids.dim() == 2 && model_output.token_ids.scalar_type() == torch::kInt32
                    && model_output.token_ids.size(0) == (int64_t)(streams.size() * (propose_step_ + 1)) && model_output.token_ids.size(1) == 1)
                    tids = model_output.token_ids;
                else {
                    auto src = mask_logits(model_output.logits);
                    tids = torch::empty({src.size(0), 1}, torch::TensorOptions().dtype(torch::kInt32).device(src.device()));
                    invokeFastArgmaxInt32Into(src, (int64_t)vocab_size_, tids, greedy_argmax_ws_buf_, at::cuda::getCurrentCUDAStream(src.device().index()).stream());
                }
#else
                tids = torch::argmax(mask_logits(model_output.logits.narrow(1, 0, (int64_t)vocab_size_).contiguous()), -1, true).to(torch::kInt32);
#endif
                const bool fuse_idx = !is_block_draft_ && batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::FIXED_WIDTH && !spec_logits_result->has_active_processor;
                speculative_sampler_output = speculative_sampler_->forwardGreedyDirectFused(gatherGreedyForceAcceptParamsPinned(streams), draft_sampler_output.token_ids, tids, fuse_idx, &precomputed_lm_output_indexes);
                speculative_sampler_output.processor_errors = spec_logits_result->processor_errors;
                mtp::applySpecLogitsAcceptLenCap(*spec_logits_result, tids, speculative_sampler_output);
                speculative_sampler_output.accept_tokens_cpu = speculative_sampler_output.accept_tokens.to(torch::kCPU, true);
                speculative_sampler_output.accept_len_cpu = speculative_sampler_output.accept_len.to(torch::kCPU, true);
                speculative_sampler_output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
                if (spec_logits_result->consumed_event) spec_logits_result->consumed_event->record(cuda_graph::graphGetCurrentStream());
            } else {
                sync_prev_bookkeeping_for_spec();

                // target model sample
                auto sampler_input_status = batch_stream_processor_->gatherSpecSamplerInput(
                    stream_groups, model_output, draft_sampler_output.token_ids, d2t_map_.defined());
                if (!sampler_input_status.ok()) {
                    return sampler_input_status.status();
                }
                auto& sampler_input = sampler_input_status.value();
                if (packed_target_layout.packed_to_dense.defined()) {
                    sampler_input.row_mapping =
                        SamplingRowMapping{packed_target_layout.packed_to_dense, packed_target_layout.dense_to_packed};
                }
                if (sampler_input.logits.defined() && sampler_input.logits.scalar_type() != torch::kFloat32) {
                    sampler_input.logits = sampler_input.logits.to(torch::kFloat32);
                }
                if (spec_logits_result->has_active_processor) {
                    if (spec_logits_result->ready_event) {
                        spec_logits_result->ready_event->block(cuda_graph::graphGetCurrentStream());
                    }
                    SpecLogitsVerifyRunner::applyMaskToLogits(sampler_input.logits,
                                                              *spec_logits_result,
                                                              sampler_input.vocab_size,
                                                              packed_target_layout.dense_to_packed);
                }
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output           = sampler_->forward(sampler_input);
                sampler_output.all_probs = reshapeMtpTargetAllProbs(sampler_output.all_probs,
                                                                    static_cast<int64_t>(batch_size),
                                                                    static_cast<int64_t>(propose_step_ + 1),
                                                                    sampler_output.all_probs.size(1));
                if (sampler_output.original_all_probs.defined()) {
                    sampler_output.original_all_probs = sampler_output.original_all_probs.reshape(
                        {static_cast<int64_t>(batch_size),
                         static_cast<int64_t>(propose_step_ + 1),
                         static_cast<int64_t>(vocab_size_)});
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
                auto params = gatherSpeculativeSamplingParamsPinned(streams);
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
    RETURN_IF_STATUS_ERROR(run_sampling_and_cap());

    if (isTpRank0()) {
        if (is_block_draft_) {
            batch_stream_processor_->updateDecodePostDSparkCommitInput(
                model_input, model_output.all_hidden_states, batch_size);
        } else {
            batch_stream_processor_->updateDecodePostDraftModelInput(
                model_input, model_output, speculative_sampler_output, batch_size, hidden_states_d_t, buffer_holder_, precomputed_lm_output_indexes);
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
            model_input.input_lengths_host = model_input.sequence_lengths_host = model_input.prefix_lengths_host = torch::Tensor();
        }
    }

    if (useStreamAsync()) {
        rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        rejection_event->record(cuda_graph::graphGetCurrentStream());
    }

    // When the broadcast changes only value tensors, the optional prepare
    // can overlap it and join before the draft forward consumes the metadata.
    launchDraftPrefillPrepareAsync(model_input, /*post_rejection=*/true);

    broadcastPostRejectionInputs(model_input, {true, static_cast<int64_t>(propose_step_ + 1), speculative_sampler_output.accept_len, false, model_input.is_fake_stream});
    draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    {
        // Sampling is complete; early finalization releases the raw target logits before the next round.
        model_output.logits   = torch::Tensor();
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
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
        prepare_runners_guard.dismiss();
    }
    std::shared_ptr<torch::Event> dspark_budget_finish;
    if (dspark_verify_plan.start_event) {
        // Device elapsed time includes proposal, packed target, sampling and
        // feature commit, including their stream dependencies and launch gaps.
        // Do not optimize using host enqueue time or target-only timings.
        dspark_budget_finish = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
        dspark_budget_finish->record(cuda_graph::graphGetCurrentStream());
    }

    if (!isTpRank0() || warm_up_ || streams.empty() || model_input.is_fake_stream) {
        if ((!isTpRank0() || model_input.is_fake_stream) && !warm_up_ && writeback_step == 0) {
            deferTpFollowerExitSync(cuda_graph::graphGetCurrentStream());
        } else {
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
        }
        return absl::OkStatus();
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_sample)");
        if (!is_block_draft_) {
            auto ftk = mtp::resolveDraftTop1SamplerOutput(
                draft_prefill_model_output, d2t_map_, *fast_topk_sampler_, model_input.prefer_distributed_argmax, static_cast<int64_t>(batch_size));
            draft_prefill_sampler_output.all_probs = ftk.all_probs;
            draft_prefill_sampler_output.token_ids = ftk.token_ids;
            draft_prefill_sampler_output.token_ids_are_point_mass = ftk.token_ids_are_point_mass;
        }
    }
    if (useStreamAsync() || is_block_draft_ || writeback_step != 0) {
        draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        // Include asynchronous sampling results in the worker's final KV-use fence.
        if (speculative_sampler_output.graph_buffers) {
            speculative_sampler_output.transfer_done_event->block(cuda_graph::graphGetCurrentStream());
        }
        draft_event->record(cuda_graph::graphGetCurrentStream());
    }
    if (is_block_draft_ || writeback_step != 0) for (const auto& s : streams) s->setKVCacheWriteProgress(writeback_step, draft_event);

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
    } else {
        consumePendingAcceptLenMetrics(/*wait_for_ready=*/false);
    }

    if (batch_record) {
        batch_record->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - step_start_us);
    }
    torch::Tensor next_history;
    auto          dispatch_result =
        dispatchDecodeOutput(stream_groups,
                             streams,
                             speculative_sampler_output,
                             std::move(target_logprobs),
                             packed_target_layout.packed_to_dense.defined() ? packed_target_layout.dense_position_ids :
                                                                              model_input.combo_position_ids,
                             model_input.kv_cache_block_id,
                             model_input.kv_cache_kernel_block_id,
                             std::move(draft_prefill_model_output),
                             std::move(draft_prefill_sampler_output),
                             model_input.linear_replay,
                             replay_rounds,
                             std::move(rejection_event),
                             std::move(draft_event),
                             engram_anchor_windows,
                             next_history,
                             std::move(batch_record),
                             /*fixed_width_hidden_rows=*/false);
    if (dispatch_result.ok() && dspark_budget_finish
        && std::none_of(speculative_sampler_output.processor_errors.begin(),
                        speculative_sampler_output.processor_errors.end(),
                        [](const auto& error) { return error.has_value(); })) {
        stageDSparkBudgetObservation(
            dspark_verify_plan, draft_sampler_output.confidence_rates, std::move(dspark_budget_finish));
    }
    if (dispatch_result.ok() && engram_anchor_windows.defined()) {
        if (!next_history.defined()) {
            next_history = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                engram_anchor_windows, speculative_sampler_output.accept_tokens, speculative_sampler_output.accept_len);
        }
        int64_t row = 0;
        for (const auto& s : stream_groups.allStreams()) s->setEngramTokenWindowGpu(next_history.narrow(0, row++, 1));
    }
    return dispatch_result;
}

void MtpExecutor::waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams) {
    bool cache_snapshot_ready = true;
    for (const auto& s : streams) {
        if (s->hasPendingAsyncBookkeeping() && (!useDeviceInput() || !s->hasMtpCacheSnapshot())) { cache_snapshot_ready = false; break; }
    }
    if (!mustWaitBeforeStreamPreparation(useStreamAsync(), useDropBroadSync(), is_linear_attention_model_, cache_snapshot_ready)) return;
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

namespace {

bool hasDirectAsyncPrepareEligibility(const GptModelInputs& m, size_t batch_size) {
    if (batch_size == 0 || m.warmup || m.is_fake_stream || m.pd_separation || m.skip_lm_head || m.need_all_logits
        || m.need_all_hidden_states || m.capture_hidden_states || !m.kv_cache_kernel_block_id.defined()
        || !m.kv_cache_kernel_block_id.is_cuda()) return false;
    if (m.prefix_lengths.defined() && m.prefix_lengths.numel() >= static_cast<int64_t>(batch_size)) return m.prefix_lengths.is_cuda();
    return m.sequence_lengths.defined() && m.sequence_lengths.numel() >= static_cast<int64_t>(batch_size) && m.sequence_lengths.is_cuda();
}

}  // namespace

void MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& mi,
                                                 size_t                bs,
                                                 bool                  geometry_ready) {
    // Ordinary multi-step draft decode expands and broadcasts explicit target
    // positions later. Let target forward prepare from those final inputs.
    if (!useAsyncPrepare() || (!is_block_draft_ && propose_step_ > 1 && mi.combo_position_ids.defined())) {
        return;
    }
    if (!warm_up_ && !is_block_draft_ && hasDirectAsyncPrepareEligibility(mi, bs) && model_
        && model_->canSkipAsyncPrepare(bs, propose_step_ + 1)) {
        return;
    }
    auto mc = mi;
    mtp::applyCacheStrideToModelInput(mc, cache_manager_->cacheConfig());
    if (!geometry_ready) {
        if (is_block_draft_) batch_stream_processor_->expandDSparkTargetVerifyPositionIdsFromProposal(mc);
        else batch_stream_processor_->expandDecodeTargetVerifyPositionIds(mc, bs);
    }
    if (!geometry_ready) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        mc.combo_tokens = torch::empty({(int64_t)(bs * (propose_step_ + 1))}, cuda_i32);
        const auto& tpl = (mi.prefix_lengths.defined() && mi.prefix_lengths.numel() >= (int64_t)bs) || !mi.sequence_lengths.defined()
                              ? mi.prefix_lengths : mi.sequence_lengths;
#if USING_CUDA
        if (tpl.defined() && tpl.is_cuda() && tpl.scalar_type() == torch::kInt32 && tpl.is_contiguous() && tpl.numel() >= (int64_t)bs) {
            mc.input_lengths = torch::empty({(int64_t)bs}, cuda_i32); mc.prefix_lengths = torch::empty({(int64_t)bs}, cuda_i32);
            mc.sequence_lengths_plus_1 = torch::empty({(int64_t)bs}, cuda_i32); mc.lm_output_indexes = torch::empty({(int64_t)bs}, cuda_i32);
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fused)");
            invokeMtpTargetVerifyPrepare(tpl, mc.input_lengths, mc.prefix_lengths, mc.sequence_lengths_plus_1, mc.lm_output_indexes,
                                         (int32_t)(propose_step_ + 1), cuda_graph::graphGetCurrentStream().stream());
        } else
#endif
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fallback)");
            mc.input_lengths = torch::full({(int64_t)bs}, (int64_t)(propose_step_ + 1), cuda_i32);
            mc.lm_output_indexes = torch::arange(0, (int64_t)(bs * (propose_step_ + 1)), (int64_t)(propose_step_ + 1), cuda_i32);
            mc.prefix_lengths = toCudaInt32WithHostHold(tpl.defined() ? tpl : mi.prefix_lengths, buffer_holder_);
            mc.sequence_lengths_plus_1 = mc.prefix_lengths + 1;
        }
    }
    mc.last_hidden_states = torch::Tensor(); mc.sequence_lengths = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    mc.is_target_verify = true; ensureModelInputsOnCuda(mc, "decode.target_prepare");
    if (useDeviceInput() && mc.combo_position_ids.defined() && !mc.combo_position_ids.is_cuda())
        mc.combo_position_ids = toCudaInt32WithHostHold(mc.combo_position_ids, buffer_holder_);
    auto ev = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent()); ev->record(cuda_graph::graphGetCurrentStream());
    target_verify_prepare_runner_.launch([this, ev, mc = std::move(mc)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_attention_inputs)");
        { RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_wait_input)"); ev->block(cuda_graph::graphGetCurrentStream()); }
        checkModelInputsOnCuda(mc, "decode.target_prepare.forwarded");
        model_->prepareAttentionInputs(mc);
    });
}

MtpExecutor::StagedDraftPrefillPrepare MtpExecutor::stageDraftPrefillPrepareAsync(const GptModelInputs& mi,
                                                                                  bool                  post_rejection) {
    if (mtp_indexer_share_enabled_) return {};
    // COMPACT draft lengths are finalized by rejection sampling and TP input
    // sync. Draft forward prepares from the final inputs after both.
    if (!is_block_draft_ && batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::COMPACT) return {};
    if (post_rejection) {
        // With async prepare enabled, the pre-rejection fork prepared this step.
        // AsyncRunner is single-slot, so a second launch would serialize on it.
        if (!useAsyncDraftPreparePostRejection() || useAsyncPrepare()) return {};
        // The host pipeline's tpSyncModelInputs rewrites non-root input
        // metadata (lengths, tables) inside the broadcast step, so only the
        // device-state pipeline, which broadcasts value tensors only, may
        // fork the prepare before it.
        if (!(useStreamAsync() || useAsyncDeviceState())) return {};
    } else if (!useAsyncPrepare()) {
        return {};
    }
    auto* model = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    const size_t bs = (mi.input_lengths.defined() && mi.input_lengths.dim() == 1) ? (size_t)mi.input_lengths.size(0) : 0;
    if (!warm_up_ && !is_block_draft_ && hasDirectAsyncPrepareEligibility(mi, bs) && model && model->canSkipAsyncPrepare(bs, propose_step_ + 1)) return {};
    auto mc = mi; mc.is_target_verify = is_block_draft_; mc.is_draft_extend = !is_block_draft_; mc.linear_replay.reset();
    mtp::applyCacheStrideToModelInput(mc, cache_manager_->getMTPModuleCacheConfig(0)); ensureModelInputsOnCuda(mc, "decode.draft_prefill_prepare");
    auto ev = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent()); ev->record(cuda_graph::graphGetCurrentStream());
    return {std::move(mc), std::move(ev), model, true};
}

void MtpExecutor::dispatchStagedDraftPrefillPrepareAsync(StagedDraftPrefillPrepare&& s) {
    if (!s.valid) return;
    draft_prefill_prepare_runner_.launch([this, m = s.draft_prefill_model, ev = std::move(s.input_ready_event), mi = std::move(s.model_input_copy)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_draft_prefill_input)");
        ev->block(cuda_graph::graphGetCurrentStream());
        checkModelInputsOnCuda(mi, "decode.draft_prefill_prepare.forwarded");
        m->prepareAttentionInputs(mi);
    });
}

void MtpExecutor::launchDraftPrefillPrepareAsync(const GptModelInputs& model_input, bool post_rejection) {
    auto staged = stageDraftPrefillPrepareAsync(model_input, post_rejection);
    if (staged.valid) dispatchStagedDraftPrefillPrepareAsync(std::move(staged));
}

GptModelOutputs MtpExecutor::runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_model_verify)");
    model_input.text_tokens_mask = torch::Tensor();
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.target_geometry(packed=%d,batch=%ld,query_rows=%ld,fake=%d)",
                                  model_input.is_packed_target_verify,
                                  model_input.input_lengths.numel(),
                                  model_input.combo_tokens.numel(),
                                  model_input.is_fake_stream);
    bool borrow = !is_block_draft_;
    for (const auto& s : stream_groups.allStreams()) {
        if (s && (s->returnLogits() || s->calculateSoftmaxProbs() || (s->generateConfig() && s->generateConfig()->return_logprobs))) { borrow = false; break; }
    }
    ScopedBoolFlag tv(model_input.is_target_verify, true), bo(model_input.allow_borrowed_graph_outputs, borrow);
    maybePrintModelInput(model_input, "decode target model");
    RTP_LLM_LOG_DEBUG(
        "[MTP decode] target model verify forward start, input_lengths_size=%ld, prefix_lengths_size=%ld, seq_lengths_size=%ld",
        model_input.input_lengths.size(0),
        model_input.prefix_lengths.size(0),
        model_input.sequence_lengths.size(0));
    target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    // Linear-attention page tables are gathered once at the round boundary.
    // Pending host swaps are represented by an immutable device snapshot, so
    // proposal and verify share one coherent table without joining the worker.
    if (is_linear_attention_model_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_kv_cache_kernel_block_id)");
        model_->updateKVCacheKernelBlockId(model_input);
    }
    ensureModelInputsOnCuda(model_input, "decode.target_verify_forward");
    GptModelOutputs model_output = forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET);
    RTP_LLM_LOG_DEBUG("[MTP decode] target model verify forward end");
    return model_output;
}

MtpExecutor::~MtpExecutor() {
    try {
        flushPendingTpFollowerExit(/*release_buffers=*/true);
    } catch (...) {
    }
    pending_tp_follower_exit_event_.reset();
}

absl::Status MtpExecutor::finish() {
    flushPendingTpFollowerExit(/*release_buffers=*/true);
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

bool MtpExecutor::allowDraftDistributedArgmax(const GptModelInputs& model_input) const {
    return draft_distributed_argmax_enabled_ && !is_block_draft_ && !dspark_prefill_commit_only_
           && !has_custom_samplers_for_test_ && !has_custom_fast_topk_sampler_for_test_
           && role_type_ != RoleType::PREFILL && !warm_up_ && !model_input.warmup && !model_input.is_fake_stream
           && !model_input.need_all_logits && !model_input.skip_lm_head;
}

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs& model_input) {
    broadcastPostRejectionInputs(
        model_input, mtp::PostRejectionSyncOptions{true, -1, torch::Tensor(), false, model_input.is_fake_stream});
}

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs&                      model_input,
                                               const mtp::PostRejectionSyncOptions& options) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_post_rejection)");
    if (!is_block_draft_) {
        mtp::syncDraftPrefillAfterVerify(
            model_input, batch_stream_processor_->draftInputLayout(), parallelism_config_, options);
    }
    mtp::applyCacheStrideToModelInput(model_input, cache_manager_->getMTPModuleCacheConfig(0));
}

GptModelOutputs MtpExecutor::runDSparkProposeForward(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_propose_forward)");
    ScopedSuspendLinearReplay suspend_linear_replay(model_input);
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
    ScopedSuspendLinearReplay suspend_linear_replay(model_input);
    maybePrintModelInput(model_input, "decode post draft model");
    model_input.is_target_verify = is_block_draft_;
    // Tensor-only post-rejection broadcasts do not carry control flags. Set
    // the phase on every TP rank, matching asynchronous preparation above.
    model_input.is_draft_extend           = !is_block_draft_;
    model_input.prefer_distributed_argmax = allowDraftDistributedArgmax(model_input);
    ensureModelInputsOnCuda(model_input, "decode.draft_prefill_forward");
    // Use sp_prefill_draft_model_ if CUDA graph is enabled, otherwise use draft_model_.
    auto* draft_prefill_model = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    RTP_LLM_CHECK_WITH_INFO(draft_prefill_model != nullptr, "commit model is null before forward");
    ScopedBoolFlag borrowed_outputs_guard(model_input.allow_borrowed_graph_outputs, !is_block_draft_);
    auto           draft_prefill_model_output = draft_prefill_model->forward(model_input);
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
    const StreamGroups& stream_groups, const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    MtpTargetLogprobs target_logprobs, std::shared_ptr<torch::Event> rejection_event) {
    RTP_LLM_CHECK(target_logprobs.retainsFullLmHeadStorage());
    auto state = std::make_shared<MtpTargetLogprobs>(std::move(target_logprobs));
    auto* processor = batch_stream_processor_.get();
    spec_bookkeeping_runner_.launch([processor, state, sg = stream_groups, sd = speculative_sampler_output,
                                     rejection_event = std::move(rejection_event)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(early_target_logprobs_finalize_worker)");
        if (rejection_event) rejection_event->block(cuda_graph::graphGetCurrentStream());
        processor->finalizeDecodeTargetLogprobs(sg, sd, *state);
        cuda_graph::graphGetCurrentStream().synchronize();
        RTP_LLM_CHECK(state->finalized() && !state->retainsFullLmHeadStorage());
    });
    return state;
}

void MtpExecutor::finishEarlyMtpTargetLogprobsFinalize(
    std::shared_ptr<MtpTargetLogprobs>& early_finalize_state, MtpTargetLogprobs& target_logprobs) {
    if (!early_finalize_state) return;
    try {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_early_target_logprobs_finalize)");
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        RTP_LLM_CHECK(early_finalize_state->finalized() && !early_finalize_state->retainsFullLmHeadStorage());
        target_logprobs = std::move(*early_finalize_state);
        early_finalize_state.reset();
    } catch (...) { early_finalize_state.reset(); throw; }
}

absl::Status MtpExecutor::dispatchDecodeOutput(const StreamGroups&                          stream_groups,
                                               const std::list<GenerateStreamPtr>&          streams,
                                               const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                               MtpTargetLogprobs                            target_logprobs,
                                               const torch::Tensor&                         verify_position_ids,
                                               const torch::Tensor&                         kv_cache_block_id,
                                               const torch::Tensor&                         kv_cache_kernel_block_id,
                                               GptModelOutputs                              draft_prefill_model_output,
                                               SamplerOutput                                draft_prefill_sampler_output,
                                               const std::optional<LinearReplayInputs>&     linear_replay,
                                               const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                               std::shared_ptr<torch::Event>                         rejection_event,
                                               std::shared_ptr<torch::Event>                         draft_event,
                                               const torch::Tensor&                                  engram_anchor,
                                               torch::Tensor&                                        engram_output,
                                               std::shared_ptr<RecordedBatch>                        recorded_batch,
                                               bool                                                  fixed_width_hidden_rows) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output)");
    absl::Status res;
    if (useStreamAsync()) {
        // Hand off to a worker that waits on main-stream rejection/draft events
        // via cudaStreamWaitEvent; the main thread returns immediately.
        res = dispatchDecodeAsync(
            stream_groups,
            speculative_sampler_output,
            std::move(target_logprobs),
            verify_position_ids,
            kv_cache_block_id,
            kv_cache_kernel_block_id,
            {std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output), std::move(recorded_batch)},
            linear_replay,
            replay_rounds,
            std::move(rejection_event),
            std::move(draft_event),
            engram_anchor,
            engram_output,
            fixed_width_hidden_rows);
    } else {
        MergedOutput draft_prefill_output{
            std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output), std::move(recorded_batch)};
        res = batch_stream_processor_->dispatchDecode(
            stream_groups, speculative_sampler_output, draft_prefill_output, std::move(target_logprobs), fixed_width_hidden_rows);
        if (res.ok() && linear_replay) {
            publishLinearReplayWindows(
                stream_groups, *linear_replay, replay_rounds, speculative_sampler_output.accept_len.clone());
        }
        if (res.ok() && useAsyncDeviceState()) {
            publishSyncMtpDeviceState(
                stream_groups, speculative_sampler_output, verify_position_ids, draft_prefill_output);
        } else if (res.ok() && mtp_indexer_share_enabled_) {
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
    return res;
}

absl::Status MtpExecutor::dispatchDecodeOutput(
    const StreamGroups& sg, const std::list<GenerateStreamPtr>& streams,
    const speculative::SpeculativeSamplerOutput& ss, const torch::Tensor& vp,
    const torch::Tensor& kb, const torch::Tensor& kkb, GptModelOutputs dmo, SamplerOutput dso,
    std::shared_ptr<torch::Event> re, std::shared_ptr<torch::Event> de, std::shared_ptr<RecordedBatch> rb, bool fw) {
    torch::Tensor engram_out;
    return dispatchDecodeOutput(sg, streams, ss, MtpTargetLogprobs{}, vp, kb, kkb, std::move(dmo), std::move(dso), std::nullopt, {}, std::move(re), std::move(de), torch::Tensor(), engram_out, std::move(rb), fw);
}

void MtpExecutor::synchronizeTpFollowerDraftExitStream(const c10::Stream& stream) { stream.synchronize(); cudaCheckLastError(); }

void MtpExecutor::deferTpFollowerExitSync(const c10::Stream& stream) {
    if (has_pending_tp_follower_exit_) flushPendingTpFollowerExit(true);
#if USING_CUDA
    if (!pending_tp_follower_exit_event_) pending_tp_follower_exit_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    pending_tp_follower_exit_event_->record(stream); pending_tp_follower_exit_device_ = stream.device(); has_pending_tp_follower_exit_ = true;
#else
    synchronizeTpFollowerDraftExitStream(stream); releaseAllModelBuffers();
#endif
}

void MtpExecutor::flushPendingTpFollowerExit(bool release_buffers) {
    if (!has_pending_tp_follower_exit_) return;
    has_pending_tp_follower_exit_ = false;
    const auto dev = pending_tp_follower_exit_device_; pending_tp_follower_exit_device_.reset();
#if USING_CUDA
    if (pending_tp_follower_exit_event_) {
        std::optional<c10::cuda::CUDAGuard> guard; if (dev && dev->is_cuda()) guard.emplace(*dev);
        pending_tp_follower_exit_event_->synchronize(); cudaCheckLastError();
    }
#else
    (void)dev;
#endif
    if (release_buffers) releaseAllModelBuffers();
}

void MtpExecutor::releaseAllModelBuffers() {
    buffer_holder_.release();
    if (model_) model_->releaseBuffers();
    if (draft_model_) draft_model_->releaseBuffers();
    if (seed_decode_draft_model_) seed_decode_draft_model_->releaseBuffers();
    if (sp_prefill_draft_model_) sp_prefill_draft_model_->releaseBuffers();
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

    if ((role_type_ == RoleType::PREFILL || role_type_ == RoleType::PDFUSION)
        && (!prefill_streams.empty() || parallelism_config_.tp_size > 1)) {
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

torch::Tensor MtpExecutor::gatherPreviousTargetTokens(const StreamGroups& sg, int64_t bs, bool use_dev, bool& from_dev) {
    const auto all_streams = sg.allStreams(); const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    from_dev = false;
    if (all_streams.empty()) return torch::empty({bs}, cuda_i32);
    RTP_LLM_CHECK_WITH_INFO((int64_t)all_streams.size() == bs, "MTP token batch mismatch");
#if USING_CUDA
    std::vector<mtp_device_kernels::GatherTargetTokenRowDesc> rows; rows.reserve(bs); std::optional<at::Device> dev;
    for (const auto& s : all_streams) {
        auto st = use_dev ? s->getMtpAsyncDeviceState() : GenerateStream::MtpAsyncDeviceState{};
        mtp_device_kernels::GatherTargetTokenRowDesc d{};
        if (st.accept_tokens_gpu.defined() && st.accept_tokens_gpu.is_cuda() && st.accept_len_gpu.defined() && st.accept_len_gpu.is_cuda()) {
            auto tok = st.accept_tokens_gpu.contiguous(), len = st.accept_len_gpu.contiguous();
            buffer_holder_.hold(tok); buffer_holder_.hold(len);
            RTP_LLM_CHECK_WITH_INFO((tok.scalar_type() == torch::kInt32 || tok.scalar_type() == torch::kInt64) && (len.scalar_type() == torch::kInt32 || len.scalar_type() == torch::kInt64) && len.numel() >= 1, "invalid accept dtypes");
            d.tokens_ptr    = tok.data_ptr();
            d.len_ptr       = len.data_ptr();
            d.cols          = static_cast<int32_t>(tok.numel());
            d.tokens_is_i64 = (tok.scalar_type() == torch::kInt64) ? 1 : 0;
            d.len_is_i64    = (len.scalar_type() == torch::kInt64) ? 1 : 0;
            from_dev = true; if (!dev) dev = tok.device();
        } else { RTP_LLM_CHECK_WITH_INFO(!s->hasPendingAsyncBookkeeping(), "pending MTP bookkeeping requires device tokens"); d.fallback_token = s->getSPOutputBuffer()->tokens.data_ptr<int32_t>()[0]; }
        rows.push_back(d);
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_fused_gather)");
    auto out = torch::empty({bs}, dev ? torch::TensorOptions().dtype(torch::kInt32).device(*dev) : cuda_i32);
    mtp_device_kernels::invokeMtpGatherPreviousTargetTokens(rows, out, &pinned_scratch_);
    return out;
#else
    auto htok = torch::zeros({bs}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    std::vector<torch::Tensor> drows(bs); int64_t row = 0;
    for (const auto& s : all_streams) {
        auto st = use_dev ? s->getMtpAsyncDeviceState() : GenerateStream::MtpAsyncDeviceState{};
        if (st.accept_tokens_gpu.defined() && st.accept_tokens_gpu.is_cuda() && st.accept_len_gpu.defined() && st.accept_len_gpu.is_cuda()) {
            drows[row] = st.accept_tokens_gpu.reshape({-1}).gather(0, st.accept_len_gpu.to(torch::kInt64).reshape({1}) - 1).to(torch::kInt32);
            from_dev = true;
        } else { RTP_LLM_CHECK_WITH_INFO(!s->hasPendingAsyncBookkeeping(), "pending MTP bookkeeping requires device tokens"); htok.data_ptr<int32_t>()[row] = s->getSPOutputBuffer()->tokens.data_ptr<int32_t>()[0]; }
        ++row;
    }
    auto up = toCudaWithHostHold(htok, buffer_holder_);
    if (!from_dev) return up;
    for (int64_t i = 0; i < bs; ++i) if (!drows[i].defined()) drows[i] = up.narrow(0, i, 1);
    return torch::cat(drows);
#endif
}

void MtpExecutor::draftModelDecode(GptModelInputs& model_input, const StreamGroups& stream_groups,
                                   std::vector<torch::Tensor>& draft_probs_list, torch::Tensor& draft_token_ids_t,
                                   int64_t& model_forward_us) {
    ScopedSuspendLinearReplay suspend_linear_replay(model_input);
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(batch_size=%zu)", model_input.combo_tokens.size(0));
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    mtp::applyCacheStrideToModelInput(model_input, mtp_cache_cfg);

    std::vector<torch::Tensor> draft_token_columns;
    torch::Tensor              spec_prefix_lengths;

    size_t     batch_size       = model_input.combo_tokens.size(0);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       to_cuda_i32_flat = [this, batch_size](const torch::Tensor& tensor) -> torch::Tensor {
        auto tensor_d = toCudaInt32WithHostHold(tensor, buffer_holder_);
        tensor_d      = tensor_d.reshape({static_cast<int64_t>(batch_size)});
        return tensor_d.is_contiguous() ? tensor_d : tensor_d.contiguous();
    };
    const bool has_explicit_prefix = model_input.prefix_lengths.defined() && model_input.prefix_lengths.numel() > 0;
    torch::Tensor saved_prefix_host;
    if (has_explicit_prefix && model_input.prefix_lengths_host.defined() && model_input.prefix_lengths_host.is_cpu()
        && model_input.prefix_lengths_host.numel() == model_input.prefix_lengths.numel()) saved_prefix_host = model_input.prefix_lengths_host;
    spec_prefix_lengths = has_explicit_prefix ?
                              toCudaInt32WithHostHold(model_input.prefix_lengths, buffer_holder_) :
                              (model_input.sequence_lengths.defined() ?
                                   toCudaInt32WithHostHold(model_input.sequence_lengths, buffer_holder_) :
                                   torch::Tensor());
    model_input.prefix_lengths = torch::empty({0}, cuda_i32); model_input.prefix_lengths_host = torch::Tensor();

    torch::Tensor pre_propose_token_t_raw;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_propose_token)");
        pre_propose_token_t_raw = to_cuda_i32_flat(model_input.combo_tokens);
    }
    const auto all_streams = stream_groups.allStreams();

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

#if USING_CUDA
    const torch::Tensor step0_position_ids = model_input.combo_position_ids;
#endif
    const size_t decode_steps = propose_step_ - 1;
    const bool can_fused = !use_seed_graph && !mtp_indexer_share_enabled_ && !model_input.is_fake_stream && role_type_ != RoleType::PREFILL && !model_inputs_logger_ && decode_steps >= 1;
    ScopedBoolFlag bo_guard(model_input.allow_borrowed_graph_outputs, true);
    ScopedBoolFlag da_guard(model_input.prefer_distributed_argmax, allowDraftDistributedArgmax(model_input));
    ModelBase* prev_active = nullptr;
    for (size_t i = 0; i < decode_steps; ++i) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(loop_iter=%zu)", i);
        ensureModelInputsOnCuda(model_input, "draft_decode.loop_forward");
        int64_t t0 = autil::TimeUtility::currentTimeInMicroSeconds();
        ModelBase* active = i == 0 && use_seed_graph ? seed_decode_draft_model_.get() : draft_model_.get();
        RTP_LLM_CHECK(active != nullptr);
        model_input.draft_decode_steps = (i == 0 && can_fused) ? (int)decode_steps : 0;
        model_input.allow_decode_continuation = (i > 0 && active == prev_active);
        auto out = forwardModel(active, model_input, ModelInputsModelRole::DRAFT);
        model_input.draft_decode_steps = 0; model_input.allow_decode_continuation = false; prev_active = active;
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - t0;
        if (out.multi_step_token_ids.defined()) {
            for (size_t s = 0; s < decode_steps; ++s) draft_token_columns.push_back(out.multi_step_token_ids[(int64_t)s].reshape({(int64_t)batch_size}));
            break;
        }
        mtp::maybeOverrideLastHiddenWithMtpBuffer(out, *active);
        auto ftk = mtp::resolveDraftTop1SamplerOutput(out, d2t_map_, *fast_topk_sampler_, model_input.prefer_distributed_argmax, (int64_t)batch_size);
        auto dt = ftk.token_ids;
        if (model_input.is_fake_stream) { dt.zero_(); out.all_hidden_states.zero_(); }
        dt = to_cuda_i32_flat(dt); draft_token_columns.push_back(dt);
        if (!ftk.token_ids_are_point_mass && ftk.all_probs.defined()) draft_probs_list.push_back(ftk.all_probs.reshape({(int)batch_size, 1, -1}));
        if (i + 1 < decode_steps) batch_stream_processor_->updateDecodeDraftModelInput(model_input, out, dt, buffer_holder_);
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_decode_input)");
        const auto tpb = (int32_t)(propose_step_ + 1);
        torch::Tensor in_len;
#if USING_CUDA
        in_len = torch::empty({(int64_t)batch_size}, cuda_i32);
        model_input.lm_output_indexes = torch::empty({(int64_t)(batch_size * tpb)}, cuda_i32);
        if (tpb <= kMaxSpecDecodeTokenColumns) {
            draft_token_ids_t = torch::empty({(int64_t)batch_size, (int64_t)tpb}, cuda_i32);
            invokeMtpSpecDecodeTokensMetadataPrepare(draft_token_columns, draft_token_ids_t, in_len, model_input.lm_output_indexes, tpb, at::cuda::getCurrentCUDAStream().stream());
        } else {
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            invokeMtpSpecDecodeMetadataPrepare(in_len, model_input.lm_output_indexes, tpb, at::cuda::getCurrentCUDAStream().stream());
        }
#else
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_lengths_indexes)");
        draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
        in_len = torch::full({(int64_t)batch_size}, (int64_t)tpb, cuda_i32);
        model_input.lm_output_indexes = torch::arange(0, (int64_t)(batch_size * tpb), cuda_i32);
#endif
        model_input.input_lengths = std::move(in_len);
        model_input.input_lengths_host = torch::full({(int64_t)batch_size}, (int64_t)tpb, torch::TensorOptions(torch::kInt32));
        model_input.prefix_lengths = spec_prefix_lengths;
        model_input.prefix_lengths_host = (saved_prefix_host.defined() && spec_prefix_lengths.defined() && saved_prefix_host.numel() == spec_prefix_lengths.numel()) ? std::move(saved_prefix_host) : torch::Tensor();
        model_input.prefix_lengths_sum = -1; model_input.sequence_lengths_host = torch::Tensor();
        model_input.combo_tokens = draft_token_ids_t.reshape({(int64_t)(batch_size * tpb)});
        const bool dev_recv = stream_groups.empty() && model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cuda();
        bool expanded = false;
#if USING_CUDA
        if (!is_block_draft_ && pre_target_from_device_state && !stream_groups.empty() && step0_position_ids.defined()
            && step0_position_ids.is_cuda() && step0_position_ids.scalar_type() == torch::kInt32 && model_input.prefix_lengths.defined()
            && model_input.prefix_lengths.is_cuda() && batch_size > 0 && step0_position_ids.numel() > 0 && step0_position_ids.numel() % (int64_t)batch_size == 0) {
            const int64_t f = step0_position_ids.numel() / (int64_t)batch_size;
            model_input.combo_position_ids = torch::empty({(int64_t)batch_size * tpb * f}, cuda_i32);
            mtp_device_kernels::invokeMtpExpandPositionIdsFromStep0(step0_position_ids.contiguous(), (int)batch_size, tpb, (int)f, model_input.combo_position_ids);
            expanded = true;
        }
#endif
        if (!expanded)
            batch_stream_processor_->expandTargetVerifyPositionIds(stream_groups, model_input, (pre_target_from_device_state || dev_recv) ? model_input.prefix_lengths : torch::Tensor(), tpb);
        model_input.sequence_lengths = torch::empty({0}, cuda_i32); model_input.last_hidden_states = torch::Tensor();
        ensureModelInputsOnCuda(model_input, "draft_decode.build_spec_decode_input");
        if (parallelism_config_.tp_size > 1) broadcastSpecTokensAndPositions(model_input, isTpRank0(), buffer_holder_);
        mtp::applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
    }
}

bool MtpExecutor::useStreamAsync() const {
    static const bool on = readEnvFlag("RTP_LLM_STREAM_ASYNC", "stream-async", "useStreamAsync");
    return force_stream_async_for_test_.has_value() ? *force_stream_async_for_test_ : on;
}
bool MtpExecutor::useAsyncDeviceState() const {
    static const bool on = readEnvFlag("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "async-device-state", "enabled");
    return force_async_device_state_for_test_.has_value() ? *force_async_device_state_for_test_ : on;
}
bool MtpExecutor::useDropBroadSync() const {
    static const bool on = readEnvFlag("RTP_LLM_DROP_BROAD_SYNC", "drop-broad-sync", "enabled");
    return force_drop_broad_sync_for_test_.has_value() ? *force_drop_broad_sync_for_test_ : on;
}
bool MtpExecutor::useAsyncPrepare() const {
    static const bool on = readEnvFlag("RTP_LLM_MTP_ASYNC_PREPARE", "async-prepare", "enabled");
    return force_async_prepare_for_test_.has_value() ? *force_async_prepare_for_test_ : on;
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
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.is_cuda() && accept_len.is_cuda(),
                            "DSpARK position advance requires CUDA tensors");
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

    // One clone for all probs
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    auto next_position_ids_all =
        is_block_draft_ ?
            advanceDSparkPositionIds(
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
                                              MtpTargetLogprobs                            target_logprobs,
                                              const torch::Tensor&                         verify_position_ids,
                                              const torch::Tensor&                         kv_cache_block_id,
                                              const torch::Tensor&                         kv_cache_kernel_block_id,
                                              MergedOutput                                 draft_prefill_output,
                                              const std::optional<LinearReplayInputs>&     linear_replay,
                                              const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                              std::shared_ptr<torch::Event>                         rejection_event,
                                              std::shared_ptr<torch::Event>                         draft_event,
                                              const torch::Tensor&                                  engram_anchor,
                                              torch::Tensor&                                        engram_output,
                                              bool                                                  fixed_width_hidden_rows) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output_async)");
    auto accept_len_gpu_all = linear_replay ? spec_decode_output.accept_len.clone() : spec_decode_output.accept_len;
    const auto &accept_tokens_gpu_all = spec_decode_output.accept_tokens,
               &propose_tokens_gpu_all = draft_prefill_output.sampler_output.token_ids,
               &draft_all_hidden_full = draft_prefill_output.model_output.all_hidden_states,
               &draft_all_probs_full = draft_prefill_output.sampler_output.all_probs;
    auto all_streams = stream_groups.allStreams();
    const auto bs = static_cast<int64_t>(all_streams.size());
    if (linear_replay) publishLinearReplayWindows(stream_groups, *linear_replay, replay_rounds, accept_len_gpu_all);

    std::vector<GenerateStreamPtr> svec(all_streams.begin(), all_streams.end());
    std::vector<bool> pending(bs); std::vector<int> bounds(bs);
#if USING_CUDA
    std::vector<mtp_device_kernels::DispatchStateRowDesc> drows(bs);
#else
    std::vector<torch::Tensor> prev_slices(bs);
#endif
    for (int64_t b = 0; b < bs; ++b) {
        const auto& s = svec[b]; auto st = s->getMtpAsyncDeviceState();
        pending[b] = s->hasPendingAsyncBookkeeping();
        bounds[b] = selectMtpPreviousSeqLenUpperBound(pending[b], st.next_seq_len_upper_bound, pending[b] ? -1 : s->seqLength());
        RTP_LLM_CHECK_WITH_INFO(bounds[b] > 0, "pending MTP bookkeeping requires upper bound");
        const auto& gv = st.next_seq_len_gpu;
        const bool vg = gv.defined() && gv.is_cuda() && gv.scalar_type() == torch::kInt32 && gv.numel() == 1;
        if (vg) buffer_holder_.hold(gv);
#if USING_CUDA
        if (vg) drows[b].prev_seq_len_ptr = gv.data_ptr<int32_t>(); else drows[b].host_prev_seq_len = (int32_t)s->seqLength();
#else
        prev_slices[b] = vg ? gv.reshape({1}) : torch::full({1}, (int32_t)s->seqLength(), torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
#endif
    }
    const bool need_snap = (is_linear_attention_model_ || v41_async_cache_reservation_) && useDeviceInput() && kv_cache_block_id.defined()
                           && kv_cache_block_id.is_cuda() && kv_cache_kernel_block_id.defined() && kv_cache_kernel_block_id.is_cuda();
    torch::Tensor next_kb, next_kkb; std::vector<bool> state_block_groups; std::vector<int64_t> pspans, kspans;
    bool has_legacy_linear = false, snap_has_cap = false;
#if USING_CUDA
    int block_size = 0;
    std::vector<mtp_device_kernels::KvSnapshotPatchDesc> patches; uint64_t linear_mask = 0;
#endif
    if (need_snap) {
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.dim() == 3 && kv_cache_block_id.size(1) == bs && kv_cache_kernel_block_id.dim() == 3 && kv_cache_kernel_block_id.size(1) == bs, "MTP cache snapshot dim mismatch");
        const auto& cc = cache_manager_->cacheConfig(); const auto& groups = cc.topology().groups();
        for (size_t g = 0; g < groups.size(); ++g) {
            const bool ll = cc.isLegacyLinearGroup((int)g); state_block_groups.push_back(ll); has_legacy_linear |= ll;
            pspans.push_back(groups[g].seqSizePerBlock()); kspans.push_back(groups[g].kernelSeqSizePerBlock());
        }
        const int stok = (int)(propose_step_ + 1);
#if USING_CUDA
        block_size = (int)cc.seq_size_per_block;
        const bool mg = (int64_t)groups.size() == kv_cache_block_id.size(0) && (int64_t)groups.size() == kv_cache_kernel_block_id.size(0);
        struct Backup { bool saved = false; std::vector<BlockIndicesType> phys, kern; };
        std::vector<Backup> backups(bs); int64_t pw = kv_cache_block_id.size(2), kw = kv_cache_kernel_block_id.size(2);
        auto try_reserve = [&](int extra) {
            if (!cc.linear_replay.enabled() && mg && block_size > 0 && 2 * block_size >= stok + extra)
                for (int64_t b = 0; b < bs; ++b) {
                    auto& s = svec[b]; int tseq = bounds[b] + stok + extra;
                    if (pending[b] || s->getStatus() != StreamState::RUNNING || s->isFakeStream() || s->isContextStream()
                        || s->maxBatchSize() != 1 || s->hasNumBeams() || s->curBlocksNum() == 0
                        || s->streamCacheResource().singleBatchNeedBlocks(tseq, (int)s->reserveStep()) <= 0) continue;
                    if (!backups[b].saved) { backups[b].saved = true; for (const auto& grp : groups) { backups[b].phys.push_back(s->kvCache().blocks(0, grp.tag)); backups[b].kern.push_back(s->kvCache().kernelBlocks(0, grp.tag)); } }
                    (void)s->preReserveMtpKvBlocks(tseq);
                    for (const auto& grp : groups) { pw = std::max<int64_t>(pw, s->kvCache().blocks(0, grp.tag).size()); kw = std::max<int64_t>(kw, s->kvCache().kernelBlocks(0, grp.tag).size()); }
                }
            return !has_legacy_linear ? (pw > 0 && kw > 0) : hasLinearCacheSnapshotCapacity(all_streams, cc, pw, kw, stok);
        };
        if ((snap_has_cap = try_reserve(0) || try_reserve(stok))) {
            for (int64_t b = 0; b < bs; ++b) if (mg && backups[b].saved) for (size_t g = 0; g < groups.size(); ++g) {
                const auto &v0 = svec[b]->kvCache().blocks(0, groups[g].tag), &v1 = svec[b]->kvCache().kernelBlocks(0, groups[g].tag);
                for (size_t c = 0; c < v0.size(); ++c) if (c >= backups[b].phys[g].size() || v0[c] != backups[b].phys[g][c]) patches.push_back({(int32_t)g, (int32_t)b, (int32_t)c, v0[c], 0, {0, 0, 0}});
                for (size_t c = 0; c < v1.size(); ++c) if (c >= backups[b].kern[g].size() || v1[c] != backups[b].kern[g][c]) patches.push_back({(int32_t)g, (int32_t)b, (int32_t)c, v1[c], 1, {0, 0, 0}});
            }
            if (accept_len_gpu_all.defined() && bs > 0) {
                const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(kv_cache_block_id.device());
                next_kb = torch::empty({kv_cache_block_id.size(0), bs, pw}, i32); next_kkb = torch::empty({kv_cache_kernel_block_id.size(0), bs, kw}, i32);
                if (has_legacy_linear && mg) {
                    RTP_LLM_CHECK_WITH_INFO(groups.size() <= 64, "MTP snapshot <= 64 groups");
                    for (size_t g = 0; g < groups.size(); ++g) if (state_block_groups[g]) {
                        RTP_LLM_CHECK_WITH_INFO(block_size > 0 && pspans[g] == block_size && kspans[g] == block_size, "LINEAR snapshot span mismatch");
                        linear_mask |= (uint64_t{1} << g);
                    }
                }
            }
        } else RTP_LLM_LOG_DEBUG("MTP cache snapshot exhausted: phys=%ld kern=%ld batch=%ld", pw, kw, bs);
#else
        const int64_t pw = kv_cache_block_id.size(2), kw = kv_cache_kernel_block_id.size(2);
        snap_has_cap = !has_legacy_linear
                           ? (pw > 0 && kw > 0)
                           : hasLinearCacheSnapshotCapacity(all_streams, cc, pw, kw, stok);
        if (!snap_has_cap) {
            RTP_LLM_LOG_DEBUG("MTP cache snapshot exhausted: phys=%ld kern=%ld batch=%ld", pw, kw, bs);
        }
#endif
    }
    torch::Tensor next_seq_len_all, last_hidden_all; const auto slen = (int64_t)(propose_step_ + 1);
    if (accept_len_gpu_all.defined() && bs > 0) {
        const auto alc = accept_len_gpu_all.is_contiguous() ? accept_len_gpu_all : accept_len_gpu_all.contiguous();
        next_seq_len_all = torch::empty({bs}, torch::TensorOptions().dtype(torch::kInt32).device(alc.device()));
        torch::Tensor dhc;
        if (propose_step_ > 1 && !is_block_draft_ && draft_all_hidden_full.defined() && draft_all_hidden_full.dim() >= 2 && draft_all_hidden_full.numel() > 0) {
            dhc = draft_all_hidden_full.is_contiguous() ? draft_all_hidden_full : draft_all_hidden_full.contiguous();
            last_hidden_all = torch::empty({bs, dhc.size(-1)}, dhc.options());
        }
#if USING_CUDA
        const torch::Tensor emp; auto ce = [&](const torch::Tensor& t) { return t.defined() ? (t.is_contiguous() ? t : t.contiguous()) : emp; };
        mtp_device_kernels::invokeMtpDispatchDecodePrepare(drows, alc, dhc, (int)slen, next_seq_len_all, last_hidden_all, nullptr, ce(kv_cache_block_id), next_kb, ce(kv_cache_kernel_block_id), next_kkb.defined() ? &next_kkb : nullptr, patches, linear_mask, block_size, &pinned_scratch_);
#else
        const auto ali = alc.scalar_type() == torch::kInt32 ? alc : alc.to(torch::kInt32);
        auto pall = bs == 1 ? prev_slices[0] : torch::cat(prev_slices, 0); next_seq_len_all = pall + ali;
        if (last_hidden_all.defined())
            last_hidden_all = dhc.reshape({bs, slen, -1}).gather(1, (ali.to(torch::kInt64) - 1).reshape({bs, 1, 1}).expand({bs, 1, last_hidden_all.size(-1)})).squeeze(1);
        if (need_snap && snap_has_cap && has_legacy_linear) {
            next_kb = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(kv_cache_block_id, pall, ali, state_block_groups, pspans);
            next_kkb = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(kv_cache_kernel_block_id, pall, ali, state_block_groups, kspans);
        }
#endif
        if (engram_anchor.defined()) {
            engram_output = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                engram_anchor, accept_tokens_gpu_all, accept_len_gpu_all);
        }
        if (last_hidden_all.defined() && draft_event) draft_event->record(cuda_graph::graphGetCurrentStream());
    }
    torch::Tensor dp_all = draft_all_probs_full.defined() ? draft_all_probs_full.clone() : torch::Tensor();
    auto np_all = is_block_draft_ ? advanceDSparkPositionIds(verify_position_ids, accept_len_gpu_all, bs, slen) : torch::Tensor();
    int64_t poff = 0, idx = 0; const auto& topk = draft_prefill_output.model_output.mtp_indexer_topk;
    for (auto& s : all_streams) {
        GenerateStream::MtpAsyncDeviceState st;
        auto nw0 = [&](const torch::Tensor& t) { return t.defined() ? narrowView(t, 0, idx, 1) : torch::Tensor(); };
        st.accept_len_gpu = nw0(accept_len_gpu_all); st.accept_tokens_gpu = nw0(accept_tokens_gpu_all);
        st.propose_tokens_gpu = nw0(propose_tokens_gpu_all); st.next_seq_len_gpu = nw0(next_seq_len_all);
        st.next_position_ids_gpu = nw0(np_all); st.last_hidden_states_gpu = nw0(last_hidden_all); st.mtp_indexer_topk_gpu = nw0(topk);
        st.next_kv_cache_block_id_gpu = next_kb.defined() ? narrowView(next_kb, 1, idx, 1) : torch::Tensor();
        st.next_kv_cache_kernel_block_id_gpu = next_kkb.defined() ? narrowView(next_kkb, 1, idx, 1) : torch::Tensor();
        const auto nbs = s->nextBatchSize(); if (dp_all.defined() && nbs > 0) st.draft_all_probs_gpu = narrowView(dp_all, 0, poff, nbs);
        st.previous_seq_len_upper_bound = bounds[idx]; st.next_seq_len_upper_bound = bounds[idx] + (int)slen;
        st.allow_async_cache_reservation = v41_async_cache_reservation_ && useDeviceInput();
        st.batch_cache_snapshot_upload   = st.allow_async_cache_reservation;
        st.max_mtp_advance               = static_cast<int>(propose_step_ + 1);
        s->setMtpAsyncDeviceState(std::move(st)); poff += nbs; ++idx;
    }
    auto sd_copy = spec_decode_output;
    sd_copy.transfer_done_event = bookkeepingReadyEvent(
        v41_async_cache_reservation_ && useDeviceInput(), spec_decode_output.transfer_done_event, draft_event);
    auto* proc = batch_stream_processor_.get(); auto sg_copy = stream_groups;
    for (auto& s : sg_copy.allStreams()) s->incPendingAsyncBookkeeping();
    spec_bookkeeping_runner_.launch([proc, fixed_width_hidden_rows, sg_copy = std::move(sg_copy), sd_copy = std::move(sd_copy),
                                     dp_copy = std::move(draft_prefill_output), last_hidden_all, rejection_event, draft_event,
                                     target_logprobs = std::move(target_logprobs)]() mutable {
        c10::InferenceMode ig(true); RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_bookkeeping_worker)");
        auto ws = sg_copy.allStreams();
        auto g = std::shared_ptr<void>(nullptr, [ws](void*) { for (auto& s : ws) s->decPendingAsyncBookkeepingAndMaybeRelease(); });
        if (rejection_event) rejection_event->block(cuda_graph::graphGetCurrentStream());
        if (draft_event) draft_event->block(cuda_graph::graphGetCurrentStream());
        if (auto st = proc->dispatchDecode(sg_copy, sd_copy, dp_copy, std::move(target_logprobs), fixed_width_hidden_rows, last_hidden_all); !st.ok())
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", st.ToString().c_str());
    });
    return absl::OkStatus();
}

absl::Status MtpExecutor::dispatchDecodeAsync(const StreamGroups& sg, const speculative::SpeculativeSamplerOutput& sd,
                                              const torch::Tensor& vp, const torch::Tensor& kb, const torch::Tensor& kkb,
                                              MergedOutput dp, std::shared_ptr<torch::Event> re, std::shared_ptr<torch::Event> de, bool fw) {
    torch::Tensor engram_out;
    return dispatchDecodeAsync(sg, sd, MtpTargetLogprobs{}, vp, kb, kkb, std::move(dp), std::nullopt, {}, std::move(re), std::move(de), torch::Tensor(), engram_out, fw);
}

void MtpExecutor::populatePrefillPrefixLengthsHost(const StreamGroups& sg, GptModelInputs& mi) {
    if (mi.prefix_lengths_host.defined() || !mi.prefix_lengths.defined() || !mi.prefix_lengths.numel()) return;
    if (mi.prefix_lengths.is_cpu()) {
        auto ht = (mi.prefix_lengths.scalar_type() == torch::kInt32 ? mi.prefix_lengths : mi.prefix_lengths.to(torch::kInt32)).contiguous();
        int64_t sum = 0; const auto* p = ht.data_ptr<int32_t>(); for (int64_t i = 0; i < ht.numel(); ++i) sum += p[i];
        mi.prefix_lengths_sum = sum; mi.prefix_lengths_host = std::move(ht); return;
    }
    const auto& ctx = sg.contextStreams(); if ((int64_t)ctx.size() != mi.prefix_lengths.numel()) return;
    auto ht = torch::empty(mi.prefix_lengths.sizes(), torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    int32_t* p = ht.data_ptr<int32_t>(); int64_t idx = 0, sum = 0;
    for (const auto& s : ctx) { const auto pl = (int32_t)s->prefixLength(); p[idx++] = pl; sum += pl; }
    buffer_holder_.hold_host(ht); mi.prefix_lengths_sum = sum; mi.prefix_lengths_host = std::move(ht);
}

void MtpExecutor::populatePrefillInputLengthsHost(const StreamGroups& sg, GptModelInputs& mi) {
    if (mi.input_lengths_host.defined() || !mi.input_lengths.defined() || !mi.input_lengths.numel()) return;
    if (mi.input_lengths.is_cpu()) { mi.input_lengths_host = (mi.input_lengths.scalar_type() == torch::kInt32 ? mi.input_lengths : mi.input_lengths.to(torch::kInt32)).contiguous(); return; }
    if (!sg.decodeStreams().empty() || (int64_t)sg.totalContextBatchSize() != mi.input_lengths.numel()) return;
    auto ht = torch::empty(mi.input_lengths.sizes(), torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    int32_t* p = ht.data_ptr<int32_t>(); int64_t idx = 0;
    for (const auto& s : sg.contextStreams()) for (int i = 0; i < s->currentBatchSize(); ++i) p[idx++] = (int32_t)s->currentExecuteTokens(i).size();
    buffer_holder_.hold_host(ht); mi.input_lengths_host = std::move(ht);
}

void MtpExecutor::broadcastPrefillHostInputsAndSkipDraft(GptModelInputs& mi, bool& skip_draft) {
    if (mi.skip_run || parallelism_config_.tp_size <= 1) return;
    auto hlen = [](const torch::Tensor& t) { return (t.defined() && t.is_cuda() && t.numel() > 0) ? t.numel() : 0; };
    auto cp_i32 = [](const torch::Tensor& src, int64_t n, int32_t* dst) {
        if (n <= 0 || !src.defined() || !src.is_cpu() || src.numel() != n) return false;
        auto c = (src.scalar_type() == torch::kInt32 ? src : src.to(torch::kInt32)).contiguous();
        std::memcpy(dst, c.data_ptr<int32_t>(), (size_t)n * sizeof(int32_t)); return true;
    };
    const int64_t in_n = hlen(mi.input_lengths), pfx_n = hlen(mi.prefix_lengths);
    auto packed = torch::empty({3 + in_n + pfx_n}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    buffer_holder_.hold_host(packed);
    int32_t* p = packed.data_ptr<int32_t>();
    if (isTpRank0()) { p[0] = skip_draft ? 1 : 0; p[1] = cp_i32(mi.input_lengths_host, in_n, p + 3) ? 1 : 0; p[2] = cp_i32(mi.prefix_lengths_host, pfx_n, p + 3 + in_n) ? 1 : 0; }
    else p[0] = p[1] = p[2] = 0;
    execBroadcastCpu({{packed}, 0}); skip_draft = (p[0] != 0);
    if (!isTpRank0()) {
        if (p[1] != 0 && in_n > 0) mi.input_lengths_host = packed.narrow(0, 3, in_n);
        if (p[2] != 0 && pfx_n > 0) mi.prefix_lengths_host = packed.narrow(0, 3 + in_n, pfx_n);
    }
}

bool MtpExecutor::canSkipPrefillDraft(const StreamGroups& sg, const GptModelInputs& mi) const {
    if (is_block_draft_ || !canEarlyReturnTargetOnlyPrefill(parallelism_config_.dp_size) || warm_up_ || mi.skip_run || mi.is_fake_stream || mi.skip_lm_head) return false;
    const auto ps = sg.allStreams();
    return !ps.empty() && std::all_of(ps.begin(), ps.end(), [](const auto& s) {
        return s && !s->hasError() && !s->isMiddleChunk() && !s->queryPdSep() && !s->hasNumBeams()
               && s->maxBatchSize() == 1 && (size_t)std::max(0, s->seqLength()) + 1 >= s->nextStepSeqLengthLimit();
    });
}

}  // namespace rtp_llm
