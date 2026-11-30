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
#include "rtp_llm/cpp/cache/LinearCacheManager.h"
#include "rtp_llm/cpp/cache/block_tree_cache/store/BlockTreeStorer.h"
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
#include <cstring>
#include <exception>
#include <sstream>
#if USING_CUDA
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_deferred_commit.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#endif
#include "autil/TimeUtility.h"
#include "autil/EnvUtil.h"
#include <atomic>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>
#include <string>
#include <vector>

namespace rtp_llm {

MtpExecutor::ModelFactory MtpExecutor::test_target_model_factory = nullptr;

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
                                                 int64_t                             max_accept_length,
                                                 bool                                deferred_linear_scratch) {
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
            const auto fits = [previous_length, max_accept_length, deferred_linear_scratch](
                                  size_t span, size_t row_size, int64_t width) {
                if (span == 0 || row_size > static_cast<uint64_t>(width)) {
                    return false;
                }
                if (deferred_linear_scratch) {
                    const uint64_t next_cached =
                        static_cast<uint64_t>(previous_length - 1) + static_cast<uint64_t>(max_accept_length);
                    const uint64_t target_slot = (next_cached - 1) / span;
                    return target_slot < row_size;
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

std::shared_ptr<const DenseWeights>
MtpExecutor::maybeQuantizeDraftLmHeadW4a8Mxfp4(const std::shared_ptr<const DenseWeights>& lm_head) {
#if USING_CUDA
    if (lm_head == nullptr || !lm_head->kernel.defined() || !lm_head->kernel.is_cuda()
        || lm_head->kernel.dim() != 2 || lm_head->kernel.scalar_type() != torch::kBFloat16
        || lm_head->scales.defined() || lm_head->kernel.size(0) <= 0 || lm_head->kernel.size(1) <= 0
        || lm_head->kernel.size(0) % 16 != 0 || lm_head->kernel.size(1) % 512 != 0 || !Py_IsInitialized()) {
        return lm_head;
    }

    try {
        c10::NoGradGuard             no_grad;
        pybind11::gil_scoped_acquire gil;
        auto                         w4a8_mod = pybind11::module_::import(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear");
        auto res = w4a8_mod.attr("maybe_quantize_draft_lm_head_w4a8_mxfp4")(lm_head->kernel);
        if (res.is_none()) {
            return lm_head;
        }
        auto pair         = res.cast<pybind11::tuple>();
        auto quantized    = std::make_shared<DenseWeights>();
        quantized->kernel = pair[0].cast<torch::Tensor>();
        quantized->bias   = lm_head->bias;
        quantized->scales = pair[1].cast<torch::Tensor>();
        quantized->zeros  = lm_head->zeros;
        return quantized;
    } catch (const std::exception& e) {
        RTP_LLM_LOG_WARNING("[speculative decoding] W4A8_MXFP4 draft lm_head quantization skipped: %s", e.what());
        return lm_head;
    }
#else
    return lm_head;
#endif
}

std::shared_ptr<const DenseWeights>
MtpExecutor::maybeQuantizeDraftLmHeadRowwiseFp8(const std::shared_ptr<const DenseWeights>& lm_head) {
    return maybeQuantizeLmHeadRowwiseFp8(lm_head);
}

GptModelOutputs MtpExecutor::forwardModel(ModelBase*            model,
                                          const GptModelInputs& inputs,
                                          ModelInputsModelRole  role,
                                          bool                  allow_decode_continuation) {
    RTP_LLM_CHECK_WITH_INFO(model != nullptr, "model is null before forward");
    if (model_inputs_logger_) {
        model_inputs_logger_->log(inputs, role, model->model_id_);
    }
    if (is_block_draft_ && role != ModelInputsModelRole::TARGET && inputs.engram_token_windows.defined()) {
        auto draft_inputs                 = inputs;
        draft_inputs.engram_token_windows = torch::Tensor();
        return allow_decode_continuation ? model->forwardDecodeContinuation(draft_inputs) :
                                           model->forward(draft_inputs);
    }
    return allow_decode_continuation ? model->forwardDecodeContinuation(inputs) : model->forward(inputs);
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

bool areStreamsGreedyVerifyEligible(const std::list<GenerateStreamPtr>& streams,
                                    const GptModelInputs&               model_input,
                                    bool                                is_dspark,
                                    bool                                has_custom_samplers_for_test,
                                    size_t                              propose_step,
                                    size_t                              vocab_size) {
    if (is_dspark || has_custom_samplers_for_test || model_input.is_fake_stream || streams.empty()
        || propose_step == 0 || vocab_size == 0) {
        return false;
    }
    for (const auto& stream : streams) {
        if (stream == nullptr || stream->maxBatchSize() != 1 || stream->hasNumBeams()) {
            return false;
        }
        // Only reject context mid-chunks without relying on mutable output-token counts
        // while async bookkeeping owns the stream. Once an MTP cache snapshot exists
        // for a decode stream, it is guaranteed not to be a context mid-chunk.
        if (!stream->hasMtpCacheSnapshot()
            && (stream->hasPendingAsyncBookkeeping() ? stream->isContextStream() : stream->isMiddleChunk())) {
            return false;
        }
        const auto& config = stream->generateConfig();
        if (config == nullptr || config->stochastic() || stream->returnLogits() || stream->calculateSoftmaxProbs()
            || stream->returnCumLogProbs() || config->return_logprobs || config->calculate_loss != 0
            || config->return_all_probs != ReturnAllProbsMode::NONE) {
            return false;
        }
        // When do_sample=false, Sampler skips processLogits; when do_sample=true and top_k==1,
        // processLogits runs, so require identity temperature and penalties for pure argmax parity.
        if (config->do_sample
            && (config->temperature != 1.0f || config->repetition_penalty != 1.0f || config->presence_penalty != 0.0f
                || config->frequency_penalty != 0.0f || config->no_repeat_ngram_size.value_or(0) > 0)) {
            return false;
        }
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor && processor->mtpCapability().mode != MtpProcessorMode::SPEC_VERIFY) {
                return false;
            }
        }
    }
    return true;
}

bool canUseGreedyTargetVerifyFastPath(const std::list<GenerateStreamPtr>& streams,
                                      const GptModelInputs&               model_input,
                                      const GptModelOutputs&              model_output,
                                      const SamplerOutput&                draft_sampler_output,
                                      bool                                is_dspark,
                                      bool                                has_custom_samplers_for_test,
                                      size_t                              propose_step,
                                      size_t                              vocab_size) {
    if (!areStreamsGreedyVerifyEligible(
            streams, model_input, is_dspark, has_custom_samplers_for_test, propose_step, vocab_size)) {
        return false;
    }
    const bool has_dist_token_ids =
        model_output.token_ids.defined() && model_output.token_ids.is_cuda() && model_output.token_ids.dim() == 2
        && model_output.token_ids.scalar_type() == torch::kInt32
        && model_output.token_ids.size(0) == static_cast<int64_t>(streams.size() * (propose_step + 1))
        && model_output.token_ids.size(1) == 1;
    if (!has_dist_token_ids) {
        if (!model_output.logits.defined() || !model_output.logits.is_cuda() || model_output.logits.dim() != 2
            || model_output.logits.size(0) != static_cast<int64_t>(streams.size() * (propose_step + 1))
            || model_output.logits.size(1) < static_cast<int64_t>(vocab_size)) {
            return false;
        }
        const auto logits_dtype = model_output.logits.scalar_type();
        if (logits_dtype != torch::kBFloat16 && logits_dtype != torch::kHalf && logits_dtype != torch::kFloat32) {
            return false;
        }
    }
    if (!draft_sampler_output.token_ids.defined() || draft_sampler_output.token_ids.dim() != 2
        || draft_sampler_output.token_ids.scalar_type() != torch::kInt32
        || draft_sampler_output.token_ids.size(0) != static_cast<int64_t>(streams.size())
        || draft_sampler_output.token_ids.size(1) != static_cast<int64_t>(propose_step)) {
        return false;
    }
    return true;
}

class ScopedBoolFlag {
public:
    ScopedBoolFlag(bool& target, bool value): target_(target), prev_(target) {
        target_ = value;
    }
    ~ScopedBoolFlag() {
        target_ = prev_;
    }

    ScopedBoolFlag(const ScopedBoolFlag&)            = delete;
    ScopedBoolFlag& operator=(const ScopedBoolFlag&) = delete;

private:
    bool& target_;
    bool  prev_;
};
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

// Pack verify tokens and position IDs into one contiguous buffer so TP ranks synchronize with a single broadcast.
void broadcastSpecTokensAndPositions(GptModelInputs& model_input, bool is_rank0, TensorHolder& holder) {
    if (!model_input.combo_tokens.defined()) {
        return;
    }
    if (!model_input.combo_position_ids.defined()) {
        execBroadcast({{model_input.combo_tokens}, 0});
        return;
    }

    const auto    token_sizes = model_input.combo_tokens.sizes().vec();
    const auto    pos_sizes   = model_input.combo_position_ids.sizes().vec();
    const int64_t token_numel = model_input.combo_tokens.numel();
    const int64_t pos_numel   = model_input.combo_position_ids.numel();
    if (token_numel + pos_numel == 0) {
        return;
    }

    const auto target_device = model_input.combo_tokens.device();
    const auto packed_opts   = torch::TensorOptions().dtype(torch::kInt32).device(target_device);
    auto       to_contig_i32 = [&](const torch::Tensor& tensor) -> torch::Tensor {
        torch::Tensor dev_t;
        if (tensor.device() == target_device && tensor.scalar_type() == torch::kInt32) {
            dev_t = tensor;
        } else if (target_device.is_cuda()) {
            holder.hold_host(tensor);
            dev_t = tensor.to(packed_opts, /*non_blocking=*/true);
        } else {
            dev_t = tensor.to(packed_opts);
        }
        return dev_t.is_contiguous() ? dev_t : dev_t.contiguous();
    };

    torch::Tensor packed;
    if (is_rank0) {
        torch::Tensor tokens_flat = to_contig_i32(model_input.combo_tokens).reshape({-1});
        torch::Tensor pos_flat    = to_contig_i32(model_input.combo_position_ids).reshape({-1});
        if (pos_numel == 0) {
            packed = tokens_flat;
        } else if (token_numel == 0) {
            packed = pos_flat;
        } else {
            packed = torch::cat({tokens_flat, pos_flat}, /*dim=*/0);
        }
    } else {
        packed = torch::empty({token_numel + pos_numel}, packed_opts);
    }

    execBroadcast({{packed}, 0});

    model_input.combo_tokens = packed.narrow(0, 0, token_numel).reshape(token_sizes);
    model_input.combo_position_ids =
        pos_numel > 0 ? packed.narrow(0, token_numel, pos_numel).reshape(pos_sizes) :
                        torch::empty(pos_sizes, packed_opts);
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

torch::Tensor slicePinnedStaging1D(torch::Tensor& buf, c10::ScalarType dtype, int64_t needed) {
    if (!buf.defined() || !buf.is_pinned() || buf.scalar_type() != dtype || buf.numel() < needed) {
        const int64_t cap = std::max<int64_t>(needed, (buf.defined() && buf.scalar_type() == dtype) ? buf.numel() : 0);
        buf = torch::empty({cap}, torch::TensorOptions().dtype(dtype).device(torch::kCPU).pinned_memory(true));
    }
    return buf.narrow(0, 0, needed);
}

#if USING_CUDA
template<typename T, typename = void>
struct HasDeferStateCommitMethod : std::false_type {};
template<typename T>
struct HasDeferStateCommitMethod<T, std::void_t<decltype(std::declval<const T&>().deferStateCommit())>>
    : std::true_type {};

template<typename T, typename = void>
struct HasDeferStateCommitField : std::false_type {};
template<typename T>
struct HasDeferStateCommitField<T, std::void_t<decltype(std::declval<const T&>().defer_state_commit)>>
    : std::true_type {};

template<typename T, typename = void>
struct HasDeferLinearStateCommitField : std::false_type {};
template<typename T>
struct HasDeferLinearStateCommitField<T, std::void_t<decltype(std::declval<const T&>().defer_linear_state_commit)>>
    : std::true_type {};

template<typename T, typename = void>
struct HasCacheGroupsMethod : std::false_type {};
template<typename T>
struct HasCacheGroupsMethod<T, std::void_t<decltype(std::declval<const T&>().cacheGroups())>>
    : std::true_type {};

template<typename T, typename = void>
struct HasDeferLinearStateCommitMethod : std::false_type {};
template<typename T>
struct HasDeferLinearStateCommitMethod<T, std::void_t<decltype(std::declval<const T&>().deferLinearStateCommit())>>
    : std::true_type {};

template<typename T, typename = void>
struct HasCoordinatorManagerMethod : std::false_type {};
template<typename T>
struct HasCoordinatorManagerMethod<T, std::void_t<decltype(std::declval<const T&>().coordinatorManager())>>
    : std::true_type {};

template<typename T, typename = void>
struct HasCoordinatorCacheManagerMethod : std::false_type {};
template<typename T>
struct HasCoordinatorCacheManagerMethod<T, std::void_t<decltype(std::declval<const T&>().coordinatorCacheManager())>>
    : std::true_type {};

[[maybe_unused]] bool hasDeferredLinearCacheGroup(const std::vector<SingleTypeCacheManagerPtr>& groups) {
    for (const auto& group : groups) {
        if (const auto* linear = dynamic_cast<const LinearCacheManager*>(group.get())) {
            if (linear->deferStateCommit()) {
                return true;
            }
        }
    }
    return false;
}

template<typename CoordT>
[[maybe_unused]] bool resolveCoordinatorDeferredLinear(const CoordT* coord) {
    if (coord == nullptr) {
        return false;
    }
    if constexpr (HasDeferStateCommitMethod<CoordT>::value) {
        return static_cast<bool>(coord->deferStateCommit());
    } else if constexpr (HasDeferLinearStateCommitMethod<CoordT>::value) {
        return static_cast<bool>(coord->deferLinearStateCommit());
    } else if constexpr (HasCacheGroupsMethod<CoordT>::value) {
        return hasDeferredLinearCacheGroup(coord->cacheGroups());
    }
    return false;
}

template<typename CacheMgrT, typename CacheCfgT>
bool resolveDeferredLinearScratchEnabledImpl(const CacheMgrT* cache_manager,
                                             const CacheCfgT& cache_config,
                                             bool             is_linear_attention_model) {
    if (!is_linear_attention_model || cache_manager == nullptr) {
        return false;
    }
    if constexpr (HasDeferStateCommitMethod<CacheMgrT>::value) {
        return static_cast<bool>(cache_manager->deferStateCommit());
    } else if constexpr (HasDeferLinearStateCommitMethod<CacheMgrT>::value) {
        return static_cast<bool>(cache_manager->deferLinearStateCommit());
    } else if constexpr (HasCacheGroupsMethod<CacheMgrT>::value) {
        return hasDeferredLinearCacheGroup(cache_manager->cacheGroups());
    } else if constexpr (HasCoordinatorManagerMethod<CacheMgrT>::value) {
        const auto coord = cache_manager->coordinatorManager();
        return resolveCoordinatorDeferredLinear(coord.get());
    } else if constexpr (HasCoordinatorCacheManagerMethod<CacheMgrT>::value) {
        const auto coord = cache_manager->coordinatorCacheManager();
        return resolveCoordinatorDeferredLinear(coord.get());
    } else if constexpr (HasDeferStateCommitMethod<CacheCfgT>::value) {
        return static_cast<bool>(cache_config.deferStateCommit());
    } else if constexpr (HasDeferStateCommitField<CacheCfgT>::value) {
        return static_cast<bool>(cache_config.defer_state_commit);
    } else if constexpr (HasDeferLinearStateCommitField<CacheCfgT>::value) {
        return static_cast<bool>(cache_config.defer_linear_state_commit);
    }
    return false;
}
#endif

bool resolveDeferredLinearScratchEnabled(const KVCacheManager* cache_manager,
                                         const CacheConfig&    cache_config,
                                         bool                  is_linear_attention_model) {
#if USING_CUDA
    return resolveDeferredLinearScratchEnabledImpl(cache_manager, cache_config, is_linear_attention_model);
#else
    (void)cache_manager;
    (void)cache_config;
    (void)is_linear_attention_model;
    return false;
#endif
}

}  // namespace

struct MtpExecutor::GdnCommitSyncState {
#if USING_CUDA
    int                                  device_idx = 0;
    cudaStream_t                         raw_stream = nullptr;
    std::optional<c10::cuda::CUDAStream> stream;
    torch::Event                         sampler_done_event{c10::DeviceType::CUDA};
    torch::Event                         commit_done_event{c10::DeviceType::CUDA};
    std::mutex                           mutex;
    std::atomic<bool>                    pending_on_host{false};
    bool                                 pending_on_stream = false;
    uint64_t                             commit_seq        = 0;
    uint64_t                             synced_host_seq   = 0;
    std::vector<torch::Tensor>           pending_tensors;
    std::vector<torch::Tensor>           pending_host_tensors;

    explicit GdnCommitSyncState(int dev_idx): device_idx(dev_idx) {
        c10::cuda::CUDAGuard device_guard(dev_idx);
        int                  least_priority    = 0;
        int                  greatest_priority = 0;
        const cudaError_t    prio_err = cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
        cudaError_t          err      = cudaErrorNotSupported;
        if (prio_err == cudaSuccess) {
            err = cudaStreamCreateWithPriority(&raw_stream, cudaStreamNonBlocking, least_priority);
        }
        if (err == cudaSuccess && raw_stream != nullptr) {
            stream.emplace(c10::cuda::getStreamFromExternal(raw_stream, static_cast<c10::DeviceIndex>(dev_idx)));
        } else {
            raw_stream = nullptr;
            stream.emplace(
                c10::cuda::getStreamFromPool(/*isHighPriority=*/false, static_cast<c10::DeviceIndex>(dev_idx)));
        }
    }

    ~GdnCommitSyncState() noexcept {
        try {
            synchronizeHost();
        } catch (...) {
        }
        if (raw_stream != nullptr) {
            const cudaError_t sync_err = cudaStreamSynchronize(raw_stream);
            if (sync_err != cudaErrorCudartUnloading) {
                (void)cudaStreamDestroy(raw_stream);
            }
            raw_stream = nullptr;
        }
    }

    void waitOnCurrentStream() {
        if (!pending_on_host.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (!stream.has_value()) {
            return;
        }
        if (pending_on_stream) {
            c10::cuda::CUDAGuard device_guard(device_idx);
            const auto cur_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_idx));
            commit_done_event.block(cur_stream);
            pending_on_stream = false;
            pending_tensors.clear();
        }
        if (synced_host_seq < commit_seq && commit_done_event.query()) {
            synced_host_seq = commit_seq;
            pending_host_tensors.clear();
            pending_on_host.store(false, std::memory_order_release);
        }
    }

    void synchronizeHost() {
        if (!pending_on_host.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (synced_host_seq < commit_seq) {
            c10::cuda::CUDAGuard device_guard(device_idx);
            commit_done_event.synchronize();
            synced_host_seq = commit_seq;
        }
        pending_on_stream = false;
        pending_tensors.clear();
        pending_host_tensors.clear();
        pending_on_host.store(false, std::memory_order_release);
    }
#endif
};

namespace {

void populateSpeculativeSamplingParams(const std::list<GenerateStreamPtr>&     streams,
                                       speculative::SpeculativeSamplingParams& params) {
    bool* do_sample_ptr    = params.do_sample.data_ptr<bool>();
    bool* force_accept_ptr = params.force_accept.data_ptr<bool>();
    params.generators.reserve(streams.size());
    for (const auto& stream : streams) {
        const auto row        = params.generators.size();
        do_sample_ptr[row]    = stream->generateConfig()->stochastic();
        force_accept_ptr[row] = stream->forceSpAccept();
        params.generators.push_back(stream->getGenerator());
    }
}

}  // namespace

speculative::SpeculativeSamplingParams
MtpExecutor::gatherSpeculativeSamplingParamsPinned(const std::list<GenerateStreamPtr>& streams) {
    speculative::SpeculativeSamplingParams params;
    constexpr size_t                       kNumPinnedSlots = 8;
    if (spec_do_sample_pinned_slots_.size() != kNumPinnedSlots) {
        spec_do_sample_pinned_slots_.resize(kNumPinnedSlots);
        spec_force_accept_pinned_slots_.resize(kNumPinnedSlots);
    }
    const size_t slot = spec_sampling_pinned_cursor_ % kNumPinnedSlots;
    ++spec_sampling_pinned_cursor_;
    const int64_t batch_dim = static_cast<int64_t>(streams.size());
    params.do_sample        = slicePinnedStaging1D(spec_do_sample_pinned_slots_[slot], torch::kBool, batch_dim);
    params.force_accept     = slicePinnedStaging1D(spec_force_accept_pinned_slots_[slot], torch::kBool, batch_dim);
    populateSpeculativeSamplingParams(streams, params);
    return params;
}

speculative::SpeculativeSamplingParams
MtpExecutor::gatherSpeculativeSamplingParams(const std::list<GenerateStreamPtr>& streams) {
    speculative::SpeculativeSamplingParams params;
    const auto                             pin_bool = torch::TensorOptions().dtype(torch::kBool).pinned_memory(true);
    params.do_sample                                = torch::empty({(int64_t)streams.size()}, pin_bool);
    params.force_accept                             = torch::empty({(int64_t)streams.size()}, pin_bool);
    populateSpeculativeSamplingParams(streams, params);
    return params;
}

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
    if (force_device_input_for_test_.has_value()) {
        return *force_device_input_for_test_;
    }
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

    to_cuda(model_input.combo_tokens, "combo_tokens");
    to_cuda(model_input.input_lengths, "input_lengths");
    to_cuda(model_input.sequence_lengths, "sequence_lengths");
    to_cuda(model_input.prefix_lengths, "prefix_lengths");
    to_cuda(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    to_cuda(model_input.lm_output_indexes, "lm_output_indexes");
    to_cuda(model_input.combo_position_ids, "combo_position_ids");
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
    RTP_LLM_LOG_DEBUG("[mtp-device-input] %s metadata tensors are CUDA", tag);
}

MtpExecutor::AcceptLenMetricsSnapshot MtpExecutor::consumePendingAcceptLenMetrics() {
    AcceptLenMetricsSnapshot snapshot;
    if (!metrics_accept_len_has_pending_) {
        return snapshot;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(consume_accept_len_metrics)");
    if (metrics_accept_len_event_recorded_ && metrics_accept_len_ready_event_) {
        // This waits for the previous decode step's tiny D2H only; the current
        // step's accept_len is staged below and reported on the next iteration.
        metrics_accept_len_ready_event_->synchronize();
        metrics_accept_len_event_recorded_ = false;
    }

    int64_t total_accept_len         = 0;
    snapshot.total_stream_num        = metrics_accept_len_stream_num_;
    snapshot.total_propose_token_num = metrics_accept_len_propose_token_num_;
    if (metrics_accept_len_rows_cpu_.defined() && metrics_accept_len_rows_cpu_.numel() > 0) {
        const int64_t num_rows       = metrics_accept_len_rows_cpu_.numel();
        const auto    accumulate_row = [&](int64_t i, int64_t val) {
            total_accept_len += val;
            int32_t priority = 0;
            if (i < static_cast<int64_t>(metrics_accept_len_row_priorities_.size())) {
                priority = metrics_accept_len_row_priorities_[i];
            } else if (!metrics_accept_len_row_priorities_.empty()) {
                priority = metrics_accept_len_row_priorities_.back();
            }
            snapshot.accept_len_by_priority[priority] += val;
        };
        if (metrics_accept_len_rows_cpu_.scalar_type() == torch::kInt32) {
            const auto* rows = metrics_accept_len_rows_cpu_.data_ptr<int32_t>();
            for (int64_t i = 0; i < num_rows; ++i) {
                accumulate_row(i, static_cast<int64_t>(rows[i]));
            }
        } else {
            const auto* rows = metrics_accept_len_rows_cpu_.data_ptr<int64_t>();
            for (int64_t i = 0; i < num_rows; ++i) {
                accumulate_row(i, rows[i]);
            }
        }
    }
    snapshot.total_accept_len = total_accept_len;
    snapshot.valid            = true;

    metrics_accept_len_rows_cpu_ = torch::Tensor();
    metrics_accept_len_row_priorities_.clear();
    metrics_accept_len_has_pending_       = false;
    metrics_accept_len_stream_num_        = 0;
    metrics_accept_len_propose_token_num_ = 0;
    return snapshot;
}

void MtpExecutor::stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                        torch::Event&        accept_len_ready_event,
                                        size_t               stream_count,
                                        std::vector<int32_t> row_priorities,
                                        size_t               effective_propose_step) {
    if (!accept_len.defined()) {
        return;
    }

    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_accept_len_metrics)");
    if (metrics_accept_len_event_recorded_ && metrics_accept_len_ready_event_) {
        // Defensive guard if two stages happen back-to-back without consume.
        metrics_accept_len_ready_event_->synchronize();
        metrics_accept_len_event_recorded_ = false;
    }
    metrics_accept_len_stream_num_        = static_cast<int64_t>(stream_count);
    metrics_accept_len_propose_token_num_ = static_cast<int64_t>(stream_count * active_propose_step);
    metrics_accept_len_row_priorities_    = std::move(row_priorities);

    if (!accept_len.is_cuda()) {
        metrics_accept_len_rows_cpu_       = accept_len.to(torch::kInt64).flatten().contiguous();
        metrics_accept_len_has_pending_    = true;
        metrics_accept_len_event_recorded_ = false;
        return;
    }

    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
    accept_len_ready_event.block(collect_metrics_stream_);
    auto rows_gpu = accept_len.flatten();
    if (rows_gpu.scalar_type() != torch::kInt32 && rows_gpu.scalar_type() != torch::kInt64) {
        rows_gpu = rows_gpu.to(torch::kInt64);
    }
    if (!rows_gpu.is_contiguous()) {
        rows_gpu = rows_gpu.contiguous();
    }
    if (rows_gpu.numel() > 0) {
        metrics_accept_len_rows_cpu_ =
            slicePinnedStaging1D(metrics_accept_len_pinned_buf_, rows_gpu.scalar_type(), rows_gpu.numel());
        metrics_accept_len_rows_cpu_.copy_(rows_gpu, /*non_blocking=*/true);
    } else {
        metrics_accept_len_rows_cpu_ = torch::Tensor();
    }
    if (!metrics_accept_len_ready_event_) {
        metrics_accept_len_ready_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    }
    metrics_accept_len_ready_event_->record(collect_metrics_stream_);
    metrics_accept_len_event_recorded_ = true;
    metrics_accept_len_has_pending_    = true;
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
    sp_config_             = params.sp_config;
    (void)sp_config_.parseDynamicKSchedule();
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
        {maybeQuantizeTargetLmHeadWeightsRowwiseFp8(params.gpt_weights, params.model_config_, role_type_),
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
        model_init_params.decode_capture_buckets =
            CudaGraphRunner::computeDecodeCaptureBuckets(topology,
                                                         params.hw_kernel_config.decode_capture_seq_len_buckets,
                                                         max_seq_len,
                                                         max_reserved_step,
                                                         fake_count);
    }
#endif

    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(
            model_init_params, params.py_model, false, true, DSparkModelRole::NONE, true, dspark_prefill_commit_only_));
    } else if (test_target_model_factory) {
        RTP_LLM_LOG_INFO("init target executor with test model factory");
        model_ = test_target_model_factory(model_init_params);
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
    deferred_linear_scratch_enabled_ =
        resolveDeferredLinearScratchEnabled(cache_manager_.get(), cache_config, is_linear_attention_model_);
#if USING_CUDA
    if (is_linear_attention_model_ && c10::cuda::device_count() > 0) {
        ensureGdnCommitSyncState(static_cast<int>(c10::cuda::current_device()));
    }
#endif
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
        Weights draft_weights = mtp_params->gpt_weights;
        if (!params.py_sp_model.is_none() && !is_block_draft_ && !dspark_prefill_commit_only_
            && role_type_ != RoleType::PREFILL
            && (params.model_config_.quant_algo.isFp8() || params.model_config_.quant_algo.isFp8PTPC()
                || params.model_config_.quant_algo.isW4a8Int4PTPC()
                || params.model_config_.quant_algo.isModelOptFP4()
                || params.model_config_.quant_algo.isQuarkMXFP4())) {
            const auto orig_lm_head = draft_weights.lm_head;
            draft_weights.lm_head   = maybeQuantizeDraftLmHeadW4a8Mxfp4(orig_lm_head);
            if (draft_weights.lm_head != orig_lm_head) {
                RTP_LLM_LOG_INFO("[speculative decoding] quantized draft lm_head to W4A8_MXFP4");
            } else {
                draft_weights.lm_head = maybeQuantizeLmHeadBlockwiseFp32Fp8(orig_lm_head);
                if (draft_weights.lm_head != orig_lm_head) {
                    RTP_LLM_LOG_INFO("[speculative decoding] quantized draft lm_head to 128x128 FP32-scale FP8");
                } else {
                    draft_weights.lm_head = maybeQuantizeDraftLmHeadRowwiseFp8(orig_lm_head);
                    if (draft_weights.lm_head != orig_lm_head) {
                        RTP_LLM_LOG_INFO("[speculative decoding] quantized draft lm_head to rowwise FP8");
                    }
                }
            }
        }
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
        model_params.emit_bf16_logits =
            !is_block_draft_ && !dspark_prefill_commit_only_ && role_type_ != RoleType::PREFILL;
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
            model_params.decode_capture_buckets =
                CudaGraphRunner::computeDecodeCaptureBuckets(topology,
                                                             params.hw_kernel_config.decode_capture_seq_len_buckets,
                                                             max_seq_len,
                                                             max_reserved_step,
                                                             fake_count);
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
    } else if (draft_vocab_size_ != vocab_size_ || (d2t_map_.defined() && d2t_map_.numel() > 0)) {
        RTP_LLM_CHECK_WITH_INFO(
            d2t_map_.defined() && d2t_map_.is_cuda() && d2t_map_.dim() == 1
                && d2t_map_.scalar_type() == torch::kInt64
                && d2t_map_.numel() == static_cast<int64_t>(draft_vocab_size_),
            "reduced-vocabulary MTP requires a CUDA int64 d2t map with one entry per draft token");
        const auto d2t_min = d2t_map_.min().item<int64_t>();
        const auto d2t_max = d2t_map_.max().item<int64_t>();
        RTP_LLM_CHECK_WITH_INFO(d2t_min >= 0 && d2t_max < static_cast<int64_t>(vocab_size_),
                                "MTP d2t target ids must be in [0,%zu), got range [%ld,%ld]",
                                vocab_size_,
                                d2t_min,
                                d2t_max);
    }
    speculative_sampler_.reset(new speculative::SpeculativeSampler(d2t_map_, propose_step_));
    if (!is_block_draft_) {
        fast_topk_sampler_.reset(
            new speculative::FastTopKSampler(d2t_map_, /*materialize_all_probs=*/role_type_ == RoleType::PREFILL));
    }

    RTP_LLM_LOG_INFO("[speculative decoding] d2t_map size: %ld", d2t_map_.defined() ? d2t_map_.numel() : 0);
#if USING_CUDA
    pinned_scratch_.prewarm(cuda_graph::graphGetCurrentStream().device(), 4096, 4);
    if (!is_block_draft_ && !dspark_prefill_commit_only_ && role_type_ != RoleType::PREFILL
        && params.hw_kernel_config.enable_cuda_graph && !mtp_indexer_share_enabled_ && propose_step_ > 1) {
        if (auto* py_draft = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
            const auto dynamic_tiers     = sp_config_.parseDynamicKSchedule();
            auto       d2t_map_copy      = d2t_map_;
            auto       select_k_steps_fn = [this, dynamic_tiers](int prev_graph_bs, int real_graph_bs) -> std::vector<int> {
                std::vector<int> out;
                if (dynamic_tiers.empty()) {
                    out.push_back(static_cast<int>(propose_step_ - 1));
                    for (const size_t k_preset : {size_t{4}, size_t{8}, size_t{12}}) {
                        if (k_preset > 1 && k_preset <= propose_step_) {
                            out.push_back(static_cast<int>(k_preset - 1));
                        }
                    }
                    return out;
                }
                const int lo = std::max(1, prev_graph_bs + 1);
                for (int b = lo; b <= real_graph_bs; ++b) {
                    const size_t eff_k = resolveEffectiveProposeStep(static_cast<size_t>(b));
                    if (eff_k > 1) {
                        out.push_back(static_cast<int>(eff_k - 1));
                    }
                }
                return out;
            };
            CudaGraphRunner::MultiStepSampleFn sample_fn =
                [d2t_map_copy](const at::Tensor& logits, int bs) -> at::Tensor {
                auto tok =
                    invokeFastArgmaxInt32(logits, c10::cuda::getCurrentCUDAStream(logits.device().index()).stream());
                if (d2t_map_copy.defined() && d2t_map_copy.numel() > 0) {
                    execMappingDraft2Target({tok, d2t_map_copy, bs, 0, 1});
                }
                return tok;
            };
            py_draft->initMultiStepDraftDecodeGraphs(select_k_steps_fn, d2t_map_copy, std::move(sample_fn));
        }
    }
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
    bool                               skip_draft       = false;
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
        populatePrefillPrefixLengthsHost(stream_groups, model_input);
        populatePrefillInputLengthsHost(stream_groups, model_input);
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
        skip_draft = isTpRank0() && canSkipPrefillDraft(stream_groups, model_input);
        broadcastPrefillHostInputsAndSkipDraft(model_input, skip_draft);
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
    waitGdnCommitOnCurrentStream();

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

    torch::Tensor staged_tokens_cpu;
    torch::Tensor staged_success_cpu;
    struct PrefillTargetD2HGuard {
        torch::Tensor                 last_gpu;
        torch::Tensor                 success_gpu;
        std::shared_ptr<torch::Event> done_event;
        bool                          armed = false;

        void syncAndDisarm() {
            if (armed && done_event) {
                done_event->synchronize();
            }
            armed = false;
            last_gpu.reset();
            success_gpu.reset();
        }

        ~PrefillTargetD2HGuard() {
            if (armed && done_event) {
                try {
                    done_event->synchronize();
                } catch (...) {
                }
            }
        }
    } prefill_d2h_guard;

    // Prepare the draft prefill input on each TP root. Target-only MTP uses a
    // dummy sampled token solely to preserve the ordinary shifted draft shape;
    // DSpARK keeps its commit-only prompt geometry and never consumes it.
    if (isTpRank0()) {
        bool update_draft_input = target_only && !is_block_draft_ && !skip_draft;
        if (target_only) {
            if (!is_block_draft_) {
                if (!useDeviceInput()) {
                    cudaSyncAndCheck();
                }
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
                update_draft_input = !is_block_draft_ && !skip_draft;

                // Launch target-sampler pinned D2H on collect_metrics_stream_ right after
                // target_model_sample so PCIe D2H overlaps draft_model_forward instead of
                // serializing dispatch_output behind both target and draft forward.
                const bool stage_tokens = sampler_output.token_ids.defined() && sampler_output.token_ids.is_cuda()
                                          && sampler_output.token_ids.dim() == 2 && sampler_output.token_ids.size(0) > 0
                                          && sampler_output.token_ids.size(1) > 0;
                const bool stage_success = sampler_output.success.defined() && sampler_output.success.is_cuda()
                                           && sampler_output.success.numel() > 0;
                if (stage_tokens || stage_success) {
                    if (stage_tokens) {
                        const int64_t batch_out = sampler_output.token_ids.size(0);
                        const int64_t last_col  = sampler_output.token_ids.size(1) - 1;
                        auto          last_gpu  = sampler_output.token_ids.narrow(1, last_col, 1);
                        if (last_gpu.scalar_type() != torch::kInt32) {
                            last_gpu = last_gpu.to(torch::kInt32);
                        }
                        prefill_d2h_guard.last_gpu = last_gpu.contiguous();
                        staged_tokens_cpu =
                            slicePinnedStaging1D(prefill_token_ids_pinned_buf_, torch::kInt32, batch_out)
                                .view({batch_out, 1});
                    }
                    if (stage_success) {
                        auto success_gpu = sampler_output.success.scalar_type() == torch::kBool ?
                                               sampler_output.success.contiguous() :
                                               sampler_output.success.to(torch::kBool).contiguous();
                        prefill_d2h_guard.success_gpu = std::move(success_gpu);
                        staged_success_cpu =
                            slicePinnedStaging1D(
                                prefill_success_pinned_buf_, torch::kBool, prefill_d2h_guard.success_gpu.numel())
                                .view(sampler_output.success.sizes());
                    }
                    if (!prefill_target_sample_ready_event_) {
                        prefill_target_sample_ready_event_ =
                            std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                    }
                    if (!prefill_target_d2h_ready_event_) {
                        prefill_target_d2h_ready_event_ =
                            std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                    }
                    prefill_target_sample_ready_event_->record(cuda_graph::graphGetCurrentStream());
                    {
                        cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
                        prefill_target_sample_ready_event_->block(collect_metrics_stream_);
                        if (stage_tokens) {
                            staged_tokens_cpu.copy_(prefill_d2h_guard.last_gpu, /*non_blocking=*/true);
                        }
                        if (stage_success) {
                            staged_success_cpu.copy_(prefill_d2h_guard.success_gpu, /*non_blocking=*/true);
                        }
                        prefill_target_d2h_ready_event_->record(collect_metrics_stream_);
                    }
                    prefill_d2h_guard.done_event = prefill_target_d2h_ready_event_;
                    prefill_d2h_guard.armed      = true;
                }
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

    if (cp_enabled && !skip_draft && !isTpRank0()) {
        model_input = std::move(global_model_input);
    }

    // Phase 2a: skip draft prefill + draft sampling whenever every stream finishes
    // after target token #0 (no decode step follows). Early first-token emit before
    // draft prefill remains gated off pending a two-phase GenerateStream token-emit /
    // draft-commit API (single-call specUpdate() would flip is_context_stream_,
    // trigger EOS/stop-word resource release, or fire PD-sep hooks before draft
    // completes).
    if (!skip_draft) {
        // draft model prefill
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_forward)");
        // CP and DSpARK target hidden states are rank-local. Do not broadcast
        // rank 0's copy; after syncing the remaining inputs, every rank binds
        // the normalized output produced by its own target forward.
        if (cp_enabled || is_block_draft_) {
            model_input.last_hidden_states = torch::Tensor();
        }
        // Hidden-state capture belongs to the target prefill only. Clear it
        // before the existing sync republishes the draft input to all TP ranks.
        model_input.capture_hidden_states     = false;
        model_input.prefer_distributed_argmax = allowDraftDistributedArgmax(model_input);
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
        const bool skip_non_root_sync =
            !isTpRank0() && useStreamAsync() && !warm_up_ && !model_input.is_fake_stream;
        if (skip_non_root_sync) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                RTP_LLM_LOG_INFO("[MtpExecutor] skip non-rank-0 end-of-decode cudaSyncAndCheck under stream-async");
            }
        } else {
            cudaSyncAndCheck();
        }
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    if (!skip_draft) {
        if (cp_enabled && !is_block_draft_) {
            draft_last_hidden_states = draft_model_->getMtpLastHiddenStates(stream_groups.totalSamplerBatchSizeOut());
            RTP_LLM_CHECK_WITH_INFO(draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0,
                                    "CP MTP draft last-hidden buffer must contain per-request rows");
        } else if (!is_block_draft_) {
            mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_model_output, *draft_model_);
        }

        // draft model sample
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_sample)");
        if (is_block_draft_) {
            // Seeding is commit-only: there is no proposal to sample. The
            // decode worker produces the first proposal at its round head.
        } else {
            fast_topk_sampler_output = mtp::resolveDraftTop1SamplerOutput(
                draft_model_output,
                d2t_map_,
                *fast_topk_sampler_,
                model_input.prefer_distributed_argmax,
                static_cast<int64_t>(stream_groups.totalSamplerBatchSizeOut()));
            draft_sampler_output.all_probs                = fast_topk_sampler_output.all_probs;
            draft_sampler_output.token_ids                = fast_topk_sampler_output.token_ids;
            draft_sampler_output.token_ids_are_point_mass = fast_topk_sampler_output.token_ids_are_point_mass;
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
        // Stage only the final sampled column + success flags to pre-allocated
        // pinned CPU staging before dispatchPrefill so preparePrefillSpecUpdateInfo
        // never triggers a synchronous pageable full-sequence .cpu() D2H on Stream 7.
        const auto prefill_streams = stream_groups.allStreams();
        const bool any_pd_sep      = std::any_of(prefill_streams.begin(),
                                            prefill_streams.end(),
                                            [](const auto& stream) { return stream->queryPdSep(); });
        if (prefill_d2h_guard.armed) {
            if (any_pd_sep) {
                cuda_graph::graphGetCurrentStream().synchronize();
            }
            prefill_d2h_guard.syncAndDisarm();
            if (staged_tokens_cpu.defined()) {
                sampler_output.token_ids = std::move(staged_tokens_cpu);
            }
            if (staged_success_cpu.defined()) {
                sampler_output.success = std::move(staged_success_cpu);
            }
        } else if (any_pd_sep) {
            cuda_graph::graphGetCurrentStream().synchronize();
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
    SamplerOutput                         draft_prefill_sampler_output;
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

    // Stream-async events are recorded on the main stream as soon as tensors
    // become valid. rejection_event guards accept_len/tokens D2H; draft_event
    // guards all_probs cloning. They stay null when stream-async is off.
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
        batch_record = record_id ? buildSpVerifyRecord(
                                       record_id, stream_groups, resolveEffectiveProposeStep(stream_groups.totalModelBatchSize())) :
                                   nullptr;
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

    struct DecodePrepareRunnersGuard {
        AsyncRunner& target_verify_prepare_runner;
        AsyncRunner& draft_prefill_prepare_runner;
        bool&        draft_prefill_prepare_forked;
        bool         committed = false;

        void dismiss() noexcept {
            committed = true;
        }

        ~DecodePrepareRunnersGuard() noexcept {
            if (committed) {
                return;
            }
            draft_prefill_prepare_forked = false;
            try {
                auto current_stream = cuda_graph::graphGetCurrentStream();
                for (auto* runner : {&target_verify_prepare_runner, &draft_prefill_prepare_runner}) {
                    try {
                        runner->sync(current_stream);
                    } catch (const std::exception& e) {
                        RTP_LLM_LOG_ERROR("decode prepare async runner sync failed during unwind: %s", e.what());
                    } catch (...) {
                        RTP_LLM_LOG_ERROR(
                            "decode prepare async runner sync failed during unwind with unknown exception");
                    }
                }
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("decode prepare guard failed to obtain current CUDA stream: %s", e.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR("decode prepare guard failed to obtain current CUDA stream with unknown exception");
            }
        }
    } prepare_runners_guard{
        target_verify_prepare_runner_, draft_prefill_prepare_runner_, draft_prefill_prepare_forked_};

    mtp::DSparkRoundState dspark_round_state;
    size_t                batch_size             = 0;
    size_t                effective_propose_step = propose_step_;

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
                prepare_runners_guard.dismiss();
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
        runDSparkProposal(proposal_input, stream_groups, dspark_round_state, draft_sampler_output, model_forward_us);

        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_target_and_tp_sync)");
            if (isTpRank0()) {
                batch_stream_processor_->prepareDSparkTargetVerifyModelInput(
                    dspark_round_state, model_input, draft_sampler_output.token_ids, buffer_holder_);
                draft_token_ids_t = model_input.combo_tokens.reshape(
                    {static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)});
                model_input.prefer_distributed_argmax = false;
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
                    if (!is_block_draft_ && !useStreamAsync() && !useAsyncDeviceState()
                        && batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::COMPACT
                        && !model_input.prefix_lengths_host.defined() && !streams.empty()) {
                        if (model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cpu()) {
                            model_input.prefix_lengths_host = model_input.prefix_lengths.contiguous();
                        } else if (model_input.sequence_lengths.defined() && model_input.sequence_lengths.is_cpu()) {
                            model_input.prefix_lengths_host = model_input.sequence_lengths.contiguous();
                        } else {
                            auto host_t = torch::empty(
                                {static_cast<int64_t>(streams.size())},
                                torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
                            int32_t* ptr = host_t.data_ptr<int32_t>();
                            int64_t  idx = 0;
                            for (const auto& s : stream_groups.allStreams()) {
                                ptr[idx++] = static_cast<int32_t>(std::max(0, s->seqLength() - 1));
                            }
                            buffer_holder_.hold_host(host_t);
                            model_input.prefix_lengths_host = std::move(host_t);
                        }
                    }
                }
                if (cache_manager_) {
                    RETURN_IF_STATUS_ERROR(batch_stream_processor_->gatherLinearReplayInputs(
                        stream_groups, cache_manager_->cacheConfig(), model_input, buffer_holder_, replay_rounds));
                }
                const size_t init_propose_step = resolveEffectiveProposeStep(streams.size());
                model_input.prefer_distributed_argmax =
                    areStreamsGreedyVerifyEligible(streams,
                                                   model_input,
                                                   is_block_draft_,
                                                   has_custom_samplers_for_test_,
                                                   init_propose_step,
                                                   vocab_size_)
                    && !hasSpecLogitsProcessor(streams);
                ensureModelInputsOnCuda(model_input, "decode.prepare_decode_input");
            }
            tpSyncModelInputs(model_input, parallelism_config_);
            if (model_input.skip_run) {
                prepare_runners_guard.dismiss();
                return absl::OkStatus();
            }
            beginProfiledWork();
            ensureModelInputsOnCuda(model_input, "decode.after_tp_sync");
        }
        batch_size             = model_input.input_lengths.size(0);
        effective_propose_step = resolveEffectiveProposeStep(batch_size);

        releaseAllModelBuffers();
        launchTargetVerifyPrepareAsync(model_input, batch_size, effective_propose_step);
        if (effective_propose_step > 1) {
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode start");
            draftModelDecode(model_input,
                             stream_groups,
                             draft_probs_list,
                             draft_token_ids_t,
                             model_forward_us,
                             effective_propose_step);
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode end");
        }
    }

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
                                                 spec_logits_result,
                                                 effective_propose_step]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_async_worker)");
            try {
                *spec_logits_result = buildSpecLogitsVerifyInline(
                    spec_streams, draft_tokens, std::move(tokens_ready_event), effective_propose_step);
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
        if (spec_logits_processor_present && effective_propose_step > 1 && draft_token_ids_t.defined()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(launch_spec_logits_verify_async)");
            const int64_t expected_verify_tokens =
                static_cast<int64_t>(batch_size) * static_cast<int64_t>(effective_propose_step + 1);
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
            return global_spec_logits_launch_status;
        }
    } else {
        // Preserve legacy exception/check behavior when the target has no
        // transactional side state requiring a TP rendezvous.
        launch_spec_logits_phase();
    }

    bool          draft_sampler_prepared = false;
    torch::Tensor precomputed_lm_output_indexes;
    auto prepare_draft_sampler_output_once = [&](bool zero_copy_greedy_slice) {
        if (draft_sampler_prepared) {
            return;
        }
        if (isTpRank0()) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_draft_sampler_output)");
            if (!model_input.is_fake_stream) {
                if (is_block_draft_) {
                    // Round-head propose already populated draft_sampler_output, post process is not needed.
                } else if (propose_step_ == 1) {
                    batch_stream_processor_->updateOneStepDraftSamplerOutput(
                        stream_groups, draft_sampler_output, draft_token_probs_d_t, buffer_holder_);
                } else {
                    batch_stream_processor_->updateMultiStepDraftSamplerOutput(stream_groups,
                                                                               draft_sampler_output,
                                                                               draft_token_ids_t,
                                                                               spec_token_ids_t,
                                                                               draft_token_probs_d_t,
                                                                               draft_probs_list,
                                                                               zero_copy_greedy_slice);
                }
            }
        }
        draft_sampler_prepared = true;
    };

    bool executed_merged_graph = false;
    if (sp_config_.enable_merged_verify_draft_graph && !spec_logits_processor_present
        && role_type_ != RoleType::PREFILL
        && areStreamsGreedyVerifyEligible(
            streams, model_input, is_block_draft_, has_custom_samplers_for_test_, effective_propose_step, vocab_size_)) {
        prepare_draft_sampler_output_once(/*zero_copy_greedy_slice=*/true);
        absl::Status merged_status;
        if (tryExecuteMergedVerifyAndDraftPrefillGraph(streams,
                                                       stream_groups,
                                                       model_input,
                                                       draft_sampler_output,
                                                       draft_token_ids_t,
                                                       batch_size,
                                                       effective_propose_step,
                                                       spec_logits_processor_present,
                                                       prev_bookkeeping_synced_for_spec_logits,
                                                       speculative_sampler_output,
                                                       draft_prefill_model_output,
                                                       draft_prefill_sampler_output,
                                                       hidden_states_d_t,
                                                       accept_len_ready_event,
                                                       model_forward_us,
                                                       merged_status)) {
            if (!merged_status.ok()) {
                return merged_status;
            }
            prepare_runners_guard.dismiss();
            executed_merged_graph = true;
        }
    }

    if (!executed_merged_graph) {
    // Stage draft-prefill prepare BEFORE target verify forward so the input
    // snapshot and main-stream readiness event precede target verification,
    // then dispatch the worker immediately AFTER target verify enqueue so it
    // overlaps with target GPU kernels without contending on the CUDA context
    // lock during target cudaGraphLaunch.
    auto staged_draft_prefill_prepare =
        stageDraftPrefillPrepareAsync(model_input, /*post_rejection=*/false, effective_propose_step);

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

        dispatchStagedDraftPrefillPrepareAsync(std::move(staged_draft_prefill_prepare));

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
        const bool zero_copy_slice =
            sp_config_.enable_merged_verify_draft_graph && !spec_logits_processor_present
            && areStreamsGreedyVerifyEligible(streams,
                                              model_input,
                                              is_block_draft_,
                                              has_custom_samplers_for_test_,
                                              effective_propose_step,
                                              vocab_size_);
        prepare_draft_sampler_output_once(zero_copy_slice);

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
                streams, draft_sampler_output.token_ids, std::move(draft_tokens_ready_event), effective_propose_step);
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
                                (int64_t)(effective_propose_step + 1),
                                torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
                speculative_sampler_output.accept_tokens =
                    torch::zeros({1, (int64_t)(effective_propose_step + 1)},
                                 torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            } else {
                // O11-O2: Greedy verification inspects only immutable GenerateConfig
                // flags and stream->maxBatchSize()/hasNumBeams()/atomic snapshot flags,
                // so skip joining spec_bookkeeping_runner_ when taking the fast path.
                // Slow-path sampling still waits narrowly here unless spec-logits synced.
                if (canUseGreedyTargetVerifyFastPath(streams,
                                                     model_input,
                                                     model_output,
                                                     draft_sampler_output,
                                                     is_block_draft_,
                                                     has_custom_samplers_for_test_,
                                                     effective_propose_step,
                                                     vocab_size_)) {
                    if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
                        ++greedy_fast_path_bookkeeping_skip_count_for_test_;
                    }
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(greedy_verify_fast_path)");
                    torch::Tensor target_token_ids;
#if USING_CUDA
                    const bool has_spec_logits_mask = spec_logits_result->has_active_processor;
                    if (!has_spec_logits_mask && model_output.token_ids.defined() && model_output.token_ids.is_cuda()
                        && model_output.token_ids.dim() == 2 && model_output.token_ids.scalar_type() == torch::kInt32
                        && model_output.token_ids.size(0)
                               == static_cast<int64_t>(streams.size() * (effective_propose_step + 1))
                        && model_output.token_ids.size(1) == 1) {
                        target_token_ids = model_output.token_ids;
                    } else {
                        cudaStream_t cur_stream =
                            at::cuda::getCurrentCUDAStream(model_output.logits.device().index()).stream();
                        if (has_spec_logits_mask) {
                            auto narrowed_logits =
                                model_output.logits.narrow(1, 0, static_cast<int64_t>(vocab_size_)).contiguous();
                            if (spec_logits_result->ready_event) {
                                spec_logits_result->ready_event->block(cuda_graph::graphGetCurrentStream());
                            }
                            SpecLogitsVerifyRunner::applyMaskToLogits(
                                narrowed_logits, *spec_logits_result, vocab_size_);
                            target_token_ids = invokeFastArgmaxInt32(narrowed_logits, cur_stream);
                        } else if (sp_config_.enable_merged_verify_draft_graph) {
                            target_token_ids = torch::empty(
                                {model_output.logits.size(0), 1},
                                torch::TensorOptions().dtype(torch::kInt32).device(model_output.logits.device()));
                            invokeFastArgmaxInt32Into(model_output.logits,
                                                       static_cast<int64_t>(vocab_size_),
                                                       target_token_ids,
                                                       greedy_argmax_ws_buf_,
                                                       cur_stream);
                        } else {
                            auto narrowed_logits =
                                model_output.logits.narrow(1, 0, static_cast<int64_t>(vocab_size_)).contiguous();
                            target_token_ids = invokeFastArgmaxInt32(narrowed_logits, cur_stream);
                        }
                    }
#else
                    auto narrowed_logits =
                        model_output.logits.narrow(1, 0, static_cast<int64_t>(vocab_size_)).contiguous();
                    if (spec_logits_result->has_active_processor) {
                        if (spec_logits_result->ready_event) {
                            spec_logits_result->ready_event->block(cuda_graph::graphGetCurrentStream());
                        }
                        SpecLogitsVerifyRunner::applyMaskToLogits(
                            narrowed_logits, *spec_logits_result, vocab_size_);
                    }
                    target_token_ids = torch::argmax(narrowed_logits, -1, true).to(torch::kInt32);
#endif
                    auto       params = gatherSpeculativeSamplingParamsPinned(streams);
                    const bool fuse_fixed_width_lm_idx =
                        sp_config_.enable_merged_verify_draft_graph && !is_block_draft_
                        && batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::FIXED_WIDTH
                        && !spec_logits_result->has_active_processor;
                    speculative_sampler_output = speculative_sampler_->forwardGreedyDirectFused(
                        params,
                        draft_sampler_output.token_ids,
                        target_token_ids,
                        effective_propose_step,
                        fuse_fixed_width_lm_idx,
                        &precomputed_lm_output_indexes);
                    speculative_sampler_output.processor_errors = spec_logits_result->processor_errors;
                    mtp::applySpecLogitsAcceptLenCap(
                        *spec_logits_result, target_token_ids, speculative_sampler_output);
                    speculative_sampler_output.accept_tokens_cpu =
                        speculative_sampler_output.accept_tokens.to(torch::kCPU, /*non_blocking=*/true);
                    speculative_sampler_output.accept_len_cpu =
                        speculative_sampler_output.accept_len.to(torch::kCPU, /*non_blocking=*/true);
                    speculative_sampler_output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
                    if (spec_logits_result->consumed_event) {
                        spec_logits_result->consumed_event->record(cuda_graph::graphGetCurrentStream());
                    }
                } else {
                    if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
                        RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                            "executor.mtp.decode_step(wait_prev_bookkeeping_pre_sampler,stream_count=%zu)",
                            streams.size());
                        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
                        // Rebuild after waiting so cached maxSeqLen/batch sizes reflect
                        // the host stream state that sampler input is about to read.
                        stream_groups = StreamGroups(streams);
                    }
                    auto sampler_input_status = batch_stream_processor_->gatherSpecSamplerInput(
                        stream_groups,
                        model_output,
                        *spec_logits_result,
                        draft_sampler_output.token_ids,
                        /*allow_compact_token_ids=*/true,
                        effective_propose_step);
                    if (!sampler_input_status.ok()) {
                        return sampler_input_status.status();
                    }
                    auto& sampler_input = sampler_input_status.value();
                    holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                    sampler_output           = std::move(sampler_->forward(sampler_input));
                    sampler_output.all_probs = sampler_output.all_probs.reshape(
                        {(int64_t)batch_size, (int64_t)(effective_propose_step + 1), (int64_t)vocab_size_});

                    // rejection sampling
                    auto params = gatherSpeculativeSamplingParamsPinned(streams);
                    mtp::runRejectionSampling(*speculative_sampler_,
                                              params,
                                              draft_sampler_output,
                                              sampler_output,
                                              *spec_logits_result,
                                              speculative_sampler_output,
                                              effective_propose_step);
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

    bool accept_len_synced = false;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(commit_target_side_state)");
        auto status = prepareAndCommitSpeculativeTargetState(
            speculative_sampler_output.accept_len, batch_size, model_input.is_fake_stream, &accept_len_synced);
        if (!status.ok()) {
            // The helper has already issued the rank-symmetric abort.
            target_commit_guard.dismiss();
            return status;
        }
        target_commit_guard.dismiss();
    }

    if (is_linear_attention_model_ || deferred_gdn_commit_hook_for_test_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(commit_deferred_gdn_state)");
        auto gdn_status = commitDeferredGdnState(
            speculative_sampler_output.accept_len, model_input, batch_size, &accept_len_synced);
        if (!gdn_status.ok()) {
            return gdn_status;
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
            batch_stream_processor_->updateDecodePostDraftModelInput(model_input,
                                                                     model_output,
                                                                     speculative_sampler_output,
                                                                     batch_size,
                                                                     hidden_states_d_t,
                                                                     buffer_holder_,
                                                                     effective_propose_step,
                                                                     precomputed_lm_output_indexes);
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
    launchDraftPrefillPrepareAsync(model_input, /*post_rejection=*/true, effective_propose_step);
    mtp::PostRejectionSyncOptions post_reject_sync_options{
        opt_post_reject_broadcast_enabled_,
        static_cast<int64_t>(effective_propose_step + 1),
        speculative_sampler_output.accept_len,
        accept_len_synced,
        model_input.is_fake_stream,
    };
    broadcastPostRejectionInputs(model_input, post_reject_sync_options);

    draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    {
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // DSpARK tail = commit only: dense verify rows into the draft
        // feature KV (incremental-prefill shape; output unused). The next
        // round's proposal is produced at the next round head, from this
        // freshly committed ring.
        if (!warm_up_ && useStreamAsync() && target_logprobs.retainsFullLmHeadStorage()) {
            early_target_logprobs_finalize_state = launchEarlyMtpTargetLogprobsFinalize(stream_groups,
                                                                                        speculative_sampler_output,
                                                                                        std::move(target_logprobs),
                                                                                        rejection_event,
                                                                                        effective_propose_step);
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
    prepare_runners_guard.dismiss();

    if (!isTpRank0() || warm_up_ || streams.size() == 0 || model_input.is_fake_stream) {
        const bool skip_non_root_sync =
            !isTpRank0() && useStreamAsync() && !warm_up_ && !model_input.is_fake_stream;
        if (skip_non_root_sync) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                RTP_LLM_LOG_INFO("[MtpExecutor] skip non-rank-0 end-of-decode cudaSyncAndCheck under stream-async");
            }
        } else {
            cudaSyncAndCheck();
        }
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    // draft model sample
    if (!executed_merged_graph) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_sample)");
        if (is_block_draft_) {
            // Tail is commit-only; the proposal lives and dies inside one
            // round, so no bookkeeping/PD channel carries it anymore.
        } else {
            auto fast_topk_sampler_output =
                mtp::resolveDraftTop1SamplerOutput(draft_prefill_model_output,
                                                   d2t_map_,
                                                   *fast_topk_sampler_,
                                                   model_input.prefer_distributed_argmax,
                                                   static_cast<int64_t>(batch_size));
            draft_prefill_sampler_output.all_probs                = fast_topk_sampler_output.all_probs;
            draft_prefill_sampler_output.token_ids                = fast_topk_sampler_output.token_ids;
            draft_prefill_sampler_output.token_ids_are_point_mass = fast_topk_sampler_output.token_ids_are_point_mass;
        }
    }
    }  // if (!executed_merged_graph)

    if (executed_merged_graph && useStreamAsync()) {
        rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        rejection_event->record(cuda_graph::graphGetCurrentStream());
    }

    // Record after draft_model_sample so worker all_probs/token_ids reads wait
    // on the earliest valid point, not metrics or dispatch slicing.
    if (useStreamAsync()) {
        draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        draft_event->record(cuda_graph::graphGetCurrentStream());
    }

    metrics_collector.frontend_decode_step = std::make_unique<FrontendMetricsStep<GenerateStreamPtr>>(
        stream_groups.allStreams(), isKmonMetricReportingEnabled() && isTpRank0() && !warm_up_);
    if (isKmonMetricReportingEnabled() && (metrics_reporter_ || !metrics_collector.frontend_decode_step->empty())) {
        collectDecodeMetrics(stream_groups,
                             accept_len_ready_event,
                             speculative_sampler_output,
                             metrics_collector,
                             model_forward_us,
                             effective_propose_step);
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
                                                std::move(target_logprobs),
                                                effective_propose_step,
                                                executed_merged_graph);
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

std::shared_ptr<RecordedBatch> MtpExecutor::buildSpVerifyRecord(int64_t             record_id,
                                                                const StreamGroups& groups,
                                                                size_t              effective_propose_step) const {
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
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
                    row["q_len"] = active_propose_step + 1;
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

namespace {

bool hasDirectAsyncPrepareEligibility(const GptModelInputs& model_input, size_t batch_size) {
    if (batch_size == 0 || model_input.warmup || model_input.is_fake_stream || model_input.pd_separation
        || model_input.skip_lm_head || model_input.need_all_logits || model_input.need_all_hidden_states
        || model_input.capture_hidden_states || model_input.linear_replay.has_value()
        || !model_input.kv_cache_kernel_block_id.defined() || !model_input.kv_cache_kernel_block_id.is_cuda()) {
        return false;
    }
    if (model_input.prefix_lengths.defined()
        && model_input.prefix_lengths.numel() >= static_cast<int64_t>(batch_size)) {
        return model_input.prefix_lengths.is_cuda();
    }
    return model_input.sequence_lengths.defined()
           && model_input.sequence_lengths.numel() >= static_cast<int64_t>(batch_size)
           && model_input.sequence_lengths.is_cuda();
}

}  // namespace

void MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& model_input,
                                                 size_t                batch_size,
                                                 size_t                effective_propose_step) {
    if (!useAsyncPrepare()) {
        return;
    }
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    if (!warm_up_ && !is_block_draft_ && !speculativeTargetTransactionsEnabled() && !debugTargetVerifyInputEnabled()
        && hasDirectAsyncPrepareEligibility(model_input, batch_size) && model_ != nullptr
        && model_->supportsDirectTargetVerifyReplay(batch_size, active_propose_step + 1)) {
        return;
    }
    const auto&  cache_cfg           = cache_manager_->cacheConfig();
    // NOTE: combo_tokens never used in prepare stage, so it is safe to use shallow copy
    auto model_input_copy = model_input;
    mtp::applyCacheStrideToModelInput(model_input_copy, cache_cfg);
    if (is_block_draft_) {
        batch_stream_processor_->expandDSparkTargetVerifyPositionIdsFromProposal(model_input_copy);
    } else {
        batch_stream_processor_->expandDecodeTargetVerifyPositionIds(
            model_input_copy, batch_size, active_propose_step);
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        // Async prepare only needs the token count for metadata/cudagraph sizing.
        // The actual target-verify token ids are produced by the draft decode
        // path below.
        model_input_copy.combo_tokens =
            torch::empty({static_cast<int64_t>(batch_size * (active_propose_step + 1))}, cuda_i32);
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
                                         static_cast<int32_t>(active_propose_step + 1),
                                         cuda_graph::graphGetCurrentStream().stream());
        } else
#endif
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fallback)");
            model_input_copy.input_lengths = torch::full(
                {static_cast<int64_t>(batch_size)}, static_cast<int64_t>(active_propose_step + 1), cuda_i32);
            model_input_copy.lm_output_indexes = torch::arange(0,
                                                               static_cast<int64_t>(batch_size * (active_propose_step + 1)),
                                                               static_cast<int64_t>(active_propose_step + 1),
                                                               cuda_i32);
            const auto& target_prefix_lengths        = target_prefix_lengths_for_prepare.defined() ?
                                                           target_prefix_lengths_for_prepare :
                                                           model_input.prefix_lengths;
            model_input_copy.prefix_lengths          = toCudaInt32WithHostHold(target_prefix_lengths, buffer_holder_);
            model_input_copy.sequence_lengths_plus_1 = model_input_copy.prefix_lengths + 1;
        }
    }
    model_input_copy.last_hidden_states = torch::Tensor();
    model_input_copy.sequence_lengths =
        torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    model_input_copy.is_target_verify = true;
    ensureModelInputsOnCuda(model_input_copy, "decode.target_prepare");
    if (useDeviceInput() && model_input_copy.combo_position_ids.defined()
        && !model_input_copy.combo_position_ids.is_cuda()) {
        model_input_copy.combo_position_ids =
            toCudaInt32WithHostHold(model_input_copy.combo_position_ids, buffer_holder_);
    }

    // Device-first inputs are produced on the main stream; the async prepare
    // stream must wait before it materializes CPU mirrors.
    auto input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    input_ready_event->record(cuda_graph::graphGetCurrentStream());
    target_verify_prepare_runner_.launch(
        [this, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_attention_inputs)");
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
}

MtpExecutor::StagedDraftPrefillPrepare MtpExecutor::stageDraftPrefillPrepareAsync(const GptModelInputs& model_input,
                                                                                  bool                  post_rejection,
                                                                                  size_t effective_propose_step) {
    if (mtp_indexer_share_enabled_ || batch_stream_processor_->draftInputLayout() == mtp::DraftInputLayout::COMPACT) {
        return {};
    }
    if (post_rejection) {
        // The pre-rejection fork (non-hooks mode) already prepared this step;
        // AsyncRunner is single-slot, so a second launch would serialize on it.
        if (!useAsyncDraftPreparePostRejection() || useAsyncPrepare()) {
            return {};
        }
        // The host pipeline's tpSyncModelInputs rewrites non-root input
        // metadata (lengths, tables) inside the broadcast step, so only the
        // device-state pipeline — which broadcasts value tensors only — may
        // fork the prepare before it. The host pipeline keeps the sync
        // rebuild inside runDraftPrefillForward.
        if (!(useStreamAsync() || useAsyncDeviceState())) {
            return {};
        }
    } else if (!useAsyncPrepare()) {
        return {};
    }
    auto*        draft_prefill_model = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    const size_t batch_size =
        (model_input.input_lengths.defined() && model_input.input_lengths.dim() == 1) ?
            static_cast<size_t>(model_input.input_lengths.size(0)) :
            0;
    const size_t active_propose_step =
        effective_propose_step > 0 ? effective_propose_step :
                                     (batch_size > 0 ? resolveEffectiveProposeStep(batch_size) : propose_step_);
    if (!warm_up_ && !is_block_draft_ && hasDirectAsyncPrepareEligibility(model_input, batch_size)
        && draft_prefill_model != nullptr
        && draft_prefill_model->supportsDirectDraftPrefillReplay(batch_size, active_propose_step + 1)) {
        return {};
    }
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // AsyncRunner value-captures model_input on its own stream/thread, so later
    // main-stream mutations cannot affect draft prefill prepare.
    auto model_input_copy             = model_input;
    model_input_copy.is_target_verify = is_block_draft_;
    model_input_copy.is_draft_extend  = !is_block_draft_;
    mtp::applyCacheStrideToModelInput(model_input_copy, mtp_cache_cfg);
    ensureModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare");
    auto input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    input_ready_event->record(cuda_graph::graphGetCurrentStream());
    return {std::move(model_input_copy), std::move(input_ready_event), draft_prefill_model, true};
}

void MtpExecutor::dispatchStagedDraftPrefillPrepareAsync(StagedDraftPrefillPrepare&& staged) {
    if (!staged.valid) {
        return;
    }
    auto* draft_prefill_model = staged.draft_prefill_model;
    auto  input_ready_event   = std::move(staged.input_ready_event);
    auto  model_input_copy    = std::move(staged.model_input_copy);
    draft_prefill_prepare_runner_.launch(
        [this, draft_prefill_model, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_draft_prefill_input)");
            input_ready_event->block(cuda_graph::graphGetCurrentStream());
            checkModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare.forwarded");
            draft_prefill_model->prepareAttentionInputs(model_input_copy);
        });
}

void MtpExecutor::launchDraftPrefillPrepareAsync(const GptModelInputs& model_input,
                                                 bool                  post_rejection,
                                                 size_t                effective_propose_step) {
    auto staged = stageDraftPrefillPrepareAsync(model_input, post_rejection, effective_propose_step);
    if (!staged.valid) {
        return;
    }
    dispatchStagedDraftPrefillPrepareAsync(std::move(staged));
    if (post_rejection) {
        draft_prefill_prepare_forked_ = true;
    }
}

GptModelOutputs MtpExecutor::runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_model_verify)");
    waitGdnCommitOnCurrentStream();
    // Verify rows contain generated text, while the gathered decode mask still
    // has only one entry per request rather than gamma+1 entries.
    // Load-bearing for BOTH the target and the MTP draft: the draft's
    // embedding now consumes text_tokens_mask (see qwen3_next_mtp.py); this
    // clearing before prepareDraftPrefillAfterVerify rebuilds token counts
    // is what routes the draft through the unmasked (real token id) path.
    // Do not remove as dead code.
    model_input.text_tokens_mask = torch::Tensor();
    bool should_borrow_logits    = !is_block_draft_;
    if (should_borrow_logits) {
        for (const auto& stream : stream_groups.allStreams()) {
            if (stream != nullptr && (stream->returnLogits() || stream->calculateSoftmaxProbs())) {
                should_borrow_logits = false;
                break;
            }
        }
    }
    ScopedBoolFlag target_verify_guard(model_input.is_target_verify, true);
    ScopedBoolFlag borrowed_logits_guard(model_input.allow_borrowed_graph_logits, should_borrow_logits);
    maybePrintModelInput(model_input, "decode target model");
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

absl::Status MtpExecutor::prepareAndCommitSpeculativeTargetState(torch::Tensor& accept_len,
                                                                   size_t         batch_size,
                                                                   bool           is_fake_stream,
                                                                   bool*          accept_len_synced_out) {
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
        if (accept_len_synced_out != nullptr) {
            *accept_len_synced_out = true;
        }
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

MtpExecutor::~MtpExecutor() {
    try {
        synchronizeGdnCommitHost();
    } catch (...) {
    }
#if USING_CUDA
    merged_verify_draft_graphs_.clear();
#endif
    if (gdn_pre_offload_hook_id_ != 0) {
        BlockTreeStorer::unregisterPreOffloadHook(gdn_pre_offload_hook_id_);
        gdn_pre_offload_hook_id_ = 0;
    }
    gdn_commit_sync_state_.reset();
}

absl::Status MtpExecutor::finish() {
    synchronizeGdnCommitHost();
    return absl::OkStatus();
}

void MtpExecutor::ensureGdnCommitSyncState(int device_idx) {
#if USING_CUDA
    if (gdn_commit_sync_state_ != nullptr && gdn_commit_sync_state_->device_idx == device_idx) {
        return;
    }
    if (gdn_commit_sync_state_ != nullptr) {
        synchronizeGdnCommitHost();
    }
    if (gdn_pre_offload_hook_id_ != 0) {
        BlockTreeStorer::unregisterPreOffloadHook(gdn_pre_offload_hook_id_);
        gdn_pre_offload_hook_id_ = 0;
    }
    gdn_commit_sync_state_                   = std::make_shared<GdnCommitSyncState>(device_idx);
    std::weak_ptr<GdnCommitSyncState> weak   = gdn_commit_sync_state_;
    gdn_pre_offload_hook_id_                 = BlockTreeStorer::registerPreOffloadHook([weak]() {
        if (auto state = weak.lock()) {
            state->synchronizeHost();
        }
    });
#else
    (void)device_idx;
#endif
}

void MtpExecutor::waitGdnCommitOnCurrentStream() {
#if USING_CUDA
    if (gdn_commit_sync_state_ != nullptr) {
        gdn_commit_sync_state_->waitOnCurrentStream();
    }
#endif
}

void MtpExecutor::synchronizeGdnCommitHost() {
#if USING_CUDA
    if (gdn_commit_sync_state_ != nullptr) {
        gdn_commit_sync_state_->synchronizeHost();
    }
#endif
}

absl::Status MtpExecutor::commitDeferredGdnState(torch::Tensor&        accept_len,
                                                 const GptModelInputs& model_input,
                                                 size_t                batch_size,
                                                 bool*                 accept_len_synced_out) {
    if ((!is_linear_attention_model_ && !deferred_gdn_commit_hook_for_test_) || model_input.is_fake_stream
        || model_input.linear_replay.has_value() || batch_size == 0 || cache_manager_ == nullptr) {
        return absl::OkStatus();
    }

#if !USING_CUDA
    if (!deferred_gdn_commit_hook_for_test_) {
        return absl::OkStatus();
    }
#else
    std::optional<c10::OperatorHandle> commit_op;
    if (!deferred_gdn_commit_hook_for_test_) {
        auto&      dispatcher = c10::Dispatcher::singleton();
        const auto num_act_op = dispatcher.findSchema({"rtp_gdn_deferred::num_active_layers", ""});
        commit_op             = dispatcher.findSchema({"rtp_gdn_deferred::commit_active", ""});
        if (!num_act_op.has_value() || !commit_op.has_value()) {
            if (deferred_linear_scratch_enabled_) {
                return absl::InternalError(
                    "commitDeferredGdnState: rtp_gdn_deferred ops not registered while "
                    "deferred_linear_scratch_enabled_ is true");
            }
            return absl::OkStatus();
        }
        int64_t dev_idx = static_cast<int64_t>(c10::cuda::current_device());
        if (model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cuda()) {
            dev_idx = model_input.prefix_lengths.device().index();
        } else if (accept_len.defined() && accept_len.is_cuda()) {
            dev_idx = accept_len.device().index();
        }
        const int64_t active_layers = num_act_op->typed<GdnNumActiveLayersOpFn>().call(dev_idx);
        if (active_layers <= 0) {
            return absl::OkStatus();
        }
    }
#endif

    const auto target_device =
        (model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cuda()) ?
            model_input.prefix_lengths.device() :
            ((accept_len.defined() && accept_len.is_cuda()) ? accept_len.device() :
                                                              torch::Device(torch::kCUDA, 0));
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(target_device);

    const bool already_broadcast =
        (model_ != nullptr && model_->hasSpeculativeTargetCommitHooks()) || parallelism_config_.tp_size <= 1;
    if (!already_broadcast) {
        if (isTpRank0()) {
            if (!accept_len.defined() || !accept_len.is_cuda() || accept_len.scalar_type() != torch::kInt32
                || accept_len.numel() < static_cast<int64_t>(batch_size)) {
                return absl::InvalidArgumentError("commitDeferredGdnState: invalid accept_len tensor on TP rank 0");
            }
            accept_len =
                accept_len.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size)).contiguous();
        } else {
            accept_len = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
        }
        execBroadcast({{accept_len}, 0});
        if (accept_len_synced_out != nullptr) {
            *accept_len_synced_out = true;
        }
    } else if (!accept_len.defined()) {
        return absl::InvalidArgumentError("commitDeferredGdnState: accept_len is undefined");
    }

    const bool has_seq_p1 = model_input.sequence_lengths_plus_1.defined()
                            && model_input.sequence_lengths_plus_1.numel() >= static_cast<int64_t>(batch_size);
    const bool has_pfx =
        model_input.prefix_lengths.defined() && model_input.prefix_lengths.numel() >= static_cast<int64_t>(batch_size);
    if (!has_seq_p1 && !has_pfx) {
        return absl::InvalidArgumentError("commitDeferredGdnState: missing sequence_lengths_plus_1 / prefix_lengths");
    }

    if (!model_input.kv_cache_kernel_block_id.defined()) {
        return absl::InvalidArgumentError("commitDeferredGdnState: kv_cache_kernel_block_id is undefined");
    }
    const auto&   cache_config = cache_manager_->cacheConfig();
    const auto&   groups       = cache_config.topology().groups();
    const int64_t sbp          = static_cast<int64_t>(cache_config.seq_size_per_block);
    if (sbp <= 0) {
        return absl::InvalidArgumentError("commitDeferredGdnState: seq_size_per_block must be positive");
    }

    torch::Tensor linear_block_map_raw;
    if (model_input.kv_cache_kernel_block_id.dim() == 2) {
        linear_block_map_raw = model_input.kv_cache_kernel_block_id;
    } else if (model_input.kv_cache_kernel_block_id.dim() == 3) {
        int64_t linear_group_row = -1;
        for (size_t g = 0; g < groups.size(); ++g) {
            if (groups[g].policy.group_type != CacheGroupType::LINEAR) {
                continue;
            }
            if (!model_input.kv_cache_group_tags.empty()) {
                for (size_t i = 0; i < model_input.kv_cache_group_tags.size(); ++i) {
                    if (model_input.kv_cache_group_tags[i] == groups[g].tag) {
                        linear_group_row = static_cast<int64_t>(i);
                        break;
                    }
                }
            } else if (static_cast<int64_t>(g) < model_input.kv_cache_kernel_block_id.size(0)) {
                linear_group_row = static_cast<int64_t>(g);
            }
            if (linear_group_row >= 0) {
                break;
            }
        }
        if (linear_group_row < 0 || linear_group_row >= model_input.kv_cache_kernel_block_id.size(0)) {
            return absl::OkStatus();
        }
        linear_block_map_raw = model_input.kv_cache_kernel_block_id.select(0, linear_group_row);
    } else {
        return absl::InvalidArgumentError("commitDeferredGdnState: unexpected kv_cache_kernel_block_id rank");
    }

    if (linear_block_map_raw.size(0) < static_cast<int64_t>(batch_size)) {
        return absl::InvalidArgumentError("commitDeferredGdnState: linear_block_map batch mismatch");
    }
    const bool write_to_spec_slot = !deferred_linear_scratch_enabled_;

#if USING_CUDA
    const int dev_idx = static_cast<int>(target_device.index());
    ensureGdnCommitSyncState(dev_idx);
    c10::cuda::CUDAGuard        device_guard(target_device);
    const auto                  main_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    auto&                       sync_state  = *gdn_commit_sync_state_;
    std::lock_guard<std::mutex> sync_lock(sync_state.mutex);

    // Order the side-stream GDN commit strictly after SpeculativeSampler / TP broadcast
    // and target verify stash writes on the main compute stream.
    sync_state.sampler_done_event.record(main_stream);
    c10::cuda::CUDAStreamGuard gdn_stream_guard(*sync_state.stream);
    sync_state.sampler_done_event.block(*sync_state.stream);

    std::vector<torch::Tensor> batch_device_tensors;
    std::vector<torch::Tensor> batch_host_tensors;
    batch_device_tensors.reserve(8);
    auto track_tensor = [&](const torch::Tensor& t) {
        if (!t.defined()) {
            return;
        }
        if (t.is_cuda()) {
            c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), *sync_state.stream);
            batch_device_tensors.push_back(t);
        } else {
            batch_host_tensors.push_back(t);
        }
    };

    auto accept_len_view =
        accept_len.dim() == 1 ? accept_len.narrow(0, 0, static_cast<int64_t>(batch_size)) :
                                accept_len.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size));
    track_tensor(accept_len_view);
    if (!accept_len_view.is_cuda()) {
        accept_len_view = accept_len_view.to(target_device, /*non_blocking=*/true);
    }
    if (accept_len_view.scalar_type() != torch::kInt32) {
        accept_len_view = accept_len_view.to(torch::kInt32);
    }
    if (!accept_len_view.is_contiguous()) {
        accept_len_view = accept_len_view.contiguous();
    }
    track_tensor(accept_len_view);

    torch::Tensor seq_len_plus_1;
    if (has_seq_p1) {
        seq_len_plus_1 =
            model_input.sequence_lengths_plus_1.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size));
        track_tensor(seq_len_plus_1);
        if (!seq_len_plus_1.is_cuda()) {
            seq_len_plus_1 = seq_len_plus_1.to(target_device, /*non_blocking=*/true);
        }
        if (seq_len_plus_1.scalar_type() != torch::kInt32) {
            seq_len_plus_1 = seq_len_plus_1.to(torch::kInt32);
        }
        if (!seq_len_plus_1.is_contiguous()) {
            seq_len_plus_1 = seq_len_plus_1.contiguous();
        }
    } else {
        auto pfx = model_input.prefix_lengths.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size));
        track_tensor(pfx);
        if (!pfx.is_cuda()) {
            pfx = pfx.to(target_device, /*non_blocking=*/true);
        }
        seq_len_plus_1 = (pfx.to(torch::kInt32) + 1).contiguous();
    }
    track_tensor(seq_len_plus_1);

    torch::Tensor linear_block_map = linear_block_map_raw.narrow(0, 0, static_cast<int64_t>(batch_size));
    track_tensor(linear_block_map);
    if (!linear_block_map.is_cuda()) {
        linear_block_map = linear_block_map.to(target_device, /*non_blocking=*/true);
    }
    if (linear_block_map.scalar_type() != torch::kInt32) {
        linear_block_map = linear_block_map.to(torch::kInt32);
    }
    if (linear_block_map.stride(1) != 1) {
        linear_block_map = linear_block_map.contiguous();
    }
    track_tensor(linear_block_map);

    if (deferred_gdn_commit_hook_for_test_) {
        deferred_gdn_commit_hook_for_test_(
            accept_len_view, seq_len_plus_1, linear_block_map, sbp, write_to_spec_slot);
    } else if (commit_op.has_value()) {
        commit_op->typed<GdnCommitActiveOpFn>().call(
            accept_len_view, seq_len_plus_1, linear_block_map, sbp, /*min_valid_block_id=*/1, write_to_spec_slot);
    }

    sync_state.commit_done_event.record(*sync_state.stream);
    if (!sync_state.pending_on_stream) {
        sync_state.pending_tensors = std::move(batch_device_tensors);
    } else {
        sync_state.pending_tensors.insert(sync_state.pending_tensors.end(),
                                          std::make_move_iterator(batch_device_tensors.begin()),
                                          std::make_move_iterator(batch_device_tensors.end()));
    }
    if (!batch_host_tensors.empty()) {
        sync_state.pending_host_tensors.insert(sync_state.pending_host_tensors.end(),
                                               std::make_move_iterator(batch_host_tensors.begin()),
                                               std::make_move_iterator(batch_host_tensors.end()));
    }
    ++sync_state.commit_seq;
    sync_state.pending_on_stream = true;
    sync_state.pending_on_host.store(true, std::memory_order_release);
    return absl::OkStatus();
#else
    auto accept_len_view =
        accept_len.dim() == 1 ? accept_len.narrow(0, 0, static_cast<int64_t>(batch_size)) :
                                accept_len.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size));
    if (accept_len_view.scalar_type() != torch::kInt32) {
        accept_len_view = accept_len_view.to(torch::kInt32);
    }
    if (!accept_len_view.is_contiguous()) {
        accept_len_view = accept_len_view.contiguous();
    }

    torch::Tensor seq_len_plus_1;
    if (has_seq_p1) {
        seq_len_plus_1 =
            model_input.sequence_lengths_plus_1.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size));
        if (seq_len_plus_1.scalar_type() != torch::kInt32) {
            seq_len_plus_1 = seq_len_plus_1.to(torch::kInt32);
        }
        if (!seq_len_plus_1.is_contiguous()) {
            seq_len_plus_1 = seq_len_plus_1.contiguous();
        }
    } else {
        auto pfx       = model_input.prefix_lengths.reshape({-1}).narrow(0, 0, static_cast<int64_t>(batch_size));
        seq_len_plus_1 = (pfx.to(torch::kInt32) + 1).contiguous();
    }

    torch::Tensor linear_block_map = linear_block_map_raw.narrow(0, 0, static_cast<int64_t>(batch_size));
    if (linear_block_map.scalar_type() != torch::kInt32) {
        linear_block_map = linear_block_map.to(torch::kInt32);
    }
    if (linear_block_map.stride(1) != 1) {
        linear_block_map = linear_block_map.contiguous();
    }

    if (deferred_gdn_commit_hook_for_test_) {
        deferred_gdn_commit_hook_for_test_(
            accept_len_view, seq_len_plus_1, linear_block_map, sbp, write_to_spec_slot);
    }
    return absl::OkStatus();
#endif
}

SpecLogitsVerifyRunner::LaunchResult
MtpExecutor::buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                         const torch::Tensor&                draft_tokens,
                                         std::shared_ptr<torch::Event>       draft_tokens_ready_event,
                                         size_t                              effective_propose_step) {
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams            = streams.size();
    task.propose_step             = static_cast<int>(active_propose_step);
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

bool MtpExecutor::allowDraftDistributedArgmax(const GptModelInputs& model_input) const {
    return draft_distributed_argmax_enabled_ && !is_block_draft_ && !dspark_prefill_commit_only_
           && !has_custom_samplers_for_test_ && !has_custom_fast_topk_sampler_for_test_
           && role_type_ != RoleType::PREFILL && !warm_up_ && !model_input.warmup && !model_input.is_fake_stream
           && !model_input.need_all_logits && !model_input.skip_lm_head;
}

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs& model_input) {
    mtp::PostRejectionSyncOptions options;
    options.optimize_broadcasts = opt_post_reject_broadcast_enabled_;
    options.is_fake_stream      = model_input.is_fake_stream;
    broadcastPostRejectionInputs(model_input, options);
}

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs&                      model_input,
                                               const mtp::PostRejectionSyncOptions& options) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_post_rejection)");
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    /** DSpARK COMMIT reuses verify inputs and rank-local features. */
    if (!is_block_draft_) {
        const auto layout = batch_stream_processor_->draftInputLayout();
        mtp::syncDraftPrefillAfterVerify(model_input, layout, parallelism_config_, options);
        if (layout == mtp::DraftInputLayout::COMPACT && !useStreamAsync() && !useAsyncDeviceState()) {
            broadcastPrefillPrefixLengthsHostIfNeeded(model_input);
        }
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
    model_input.is_target_verify          = is_block_draft_;
    // Tensor-only post-rejection broadcasts do not carry control flags. Set
    // the phase on every TP rank, matching asynchronous preparation above.
    model_input.is_draft_extend           = !is_block_draft_;
    model_input.prefer_distributed_argmax = allowDraftDistributedArgmax(model_input);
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

bool MtpExecutor::tryExecuteMergedVerifyAndDraftPrefillGraph(
    const std::list<GenerateStreamPtr>&    streams,
    const StreamGroups&                    stream_groups,
    GptModelInputs&                        model_input,
    const SamplerOutput&                   draft_sampler_output,
    const torch::Tensor&                   draft_token_ids_t,
    size_t                                 batch_size,
    size_t                                 effective_propose_step,
    bool                                   spec_logits_processor_present,
    bool                                   prev_bookkeeping_synced_for_spec_logits,
    speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    GptModelOutputs&                       draft_prefill_model_output,
    SamplerOutput&                         draft_prefill_sampler_output,
    torch::Tensor&                         hidden_states_d_t,
    torch::Event&                          accept_len_ready_event,
    int64_t&                               model_forward_us,
    absl::Status&                          out_status) {
#if !USING_CUDA
    (void)streams;
    (void)stream_groups;
    (void)model_input;
    (void)draft_sampler_output;
    (void)draft_token_ids_t;
    (void)batch_size;
    (void)effective_propose_step;
    (void)spec_logits_processor_present;
    (void)prev_bookkeeping_synced_for_spec_logits;
    (void)speculative_sampler_output;
    (void)draft_prefill_model_output;
    (void)draft_prefill_sampler_output;
    (void)hidden_states_d_t;
    (void)accept_len_ready_event;
    (void)model_forward_us;
    (void)out_status;
    return false;
#else
    (void)draft_token_ids_t;
    if (!sp_config_.enable_merged_verify_draft_graph || !isTpRank0() || parallelism_config_.tp_size != 1 || warm_up_
        || is_block_draft_ || model_input.is_fake_stream || model_input.linear_replay.has_value()
        || mtp_indexer_share_enabled_ || has_custom_samplers_for_test_
        || speculativeTargetTransactionsEnabled() || spec_logits_processor_present || expert_balancer_ != nullptr
        || role_type_ == RoleType::PREFILL || fast_topk_sampler_ == nullptr || batch_size == 0
        || effective_propose_step == 0 || model_ == nullptr) {
        return false;
    }
    if (!draft_sampler_output.token_ids.defined() || draft_sampler_output.token_ids.dim() != 2
        || draft_sampler_output.token_ids.scalar_type() != torch::kInt32
        || draft_sampler_output.token_ids.size(0) != static_cast<int64_t>(batch_size)
        || draft_sampler_output.token_ids.size(1) != static_cast<int64_t>(effective_propose_step)) {
        return false;
    }
    auto* target_py = dynamic_cast<PyWrappedModel*>(model_.get());
    auto* draft_py =
        dynamic_cast<PyWrappedModel*>(sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get());
    if (target_py == nullptr || draft_py == nullptr || target_py->checkNanEnabled() || draft_py->checkNanEnabled()) {
        return false;
    }

    const int64_t verify_width = static_cast<int64_t>(effective_propose_step + 1);
    const int64_t live_tokens  = static_cast<int64_t>(batch_size) * verify_width;
    if (!model_input.combo_tokens.defined() || model_input.combo_tokens.numel() != live_tokens
        || !target_py->supportsDirectTargetVerifyReplay(batch_size, static_cast<size_t>(verify_width))
        || !draft_py->supportsDirectDraftPrefillReplay(batch_size, static_cast<size_t>(verify_width))) {
        return false;
    }
    if (model_input.input_lengths.defined() && !model_input.input_lengths.is_cuda()) {
        auto host_len = model_input.input_lengths.contiguous();
        if (host_len.numel() != static_cast<int64_t>(batch_size)) {
            return false;
        }
        if (host_len.scalar_type() == torch::kInt32) {
            const int32_t* ptr = host_len.data_ptr<int32_t>();
            for (size_t i = 0; i < batch_size; ++i) {
                if (ptr[i] != verify_width) {
                    return false;
                }
            }
        } else if (host_len.scalar_type() == torch::kInt64) {
            const int64_t* ptr = host_len.data_ptr<int64_t>();
            for (size_t i = 0; i < batch_size; ++i) {
                if (ptr[i] != verify_width) {
                    return false;
                }
            }
        } else {
            return false;
        }
    }

    // Ensure pending GDN commit / async target prepare are settled and update linear block table before graph prep.
    waitGdnCommitOnCurrentStream();
    target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    if (is_linear_attention_model_) {
        model_->updateKVCacheKernelBlockId(model_input);
        if (debugTargetVerifyInputEnabled()) {
            debugCheckLinearBlockMapAtKernelRead(model_input, stream_groups);
        }
    }
    ensureModelInputsOnCuda(model_input, "decode.merged_verify_draft_prepare");

    // Ensure GPU copies even when RTP_LLM_DEVICE_INPUT is disabled (without mutating model_input on fallback).
    const c10::Device active_cuda_dev(c10::DeviceType::CUDA, c10::cuda::current_device());
    GptModelInputs    gpu_input     = model_input;
    auto              to_cuda_local = [this, &active_cuda_dev](torch::Tensor& t) {
        if (!t.defined() || t.is_cuda()) {
            return;
        }
        if (t.numel() == 0) {
            t = torch::empty(t.sizes(), torch::TensorOptions(t.dtype()).device(active_cuda_dev));
            return;
        }
        if (!t.is_pinned()) {
            t = t.to(active_cuda_dev);
            return;
        }
        buffer_holder_.hold_host(t);
        t = t.to(active_cuda_dev, /*non_blocking=*/true);
    };
    to_cuda_local(gpu_input.combo_tokens);
    to_cuda_local(gpu_input.input_lengths);
    to_cuda_local(gpu_input.sequence_lengths);
    to_cuda_local(gpu_input.prefix_lengths);
    to_cuda_local(gpu_input.sequence_lengths_plus_1);
    to_cuda_local(gpu_input.lm_output_indexes);
    to_cuda_local(gpu_input.combo_position_ids);
    to_cuda_local(gpu_input.kv_cache_block_id);
    to_cuda_local(gpu_input.kv_cache_kernel_block_id);

    GptModelInputs target_probe_input            = gpu_input;
    target_probe_input.text_tokens_mask          = torch::Tensor();
    target_probe_input.is_target_verify          = true;
    target_probe_input.is_draft_extend           = false;
    target_probe_input.allow_borrowed_graph_logits = true;

    mtp_device_kernels::DirectMultiTokenGraphInputsParams target_kparams;
    CudaGraphRunner::DirectMultiTokenGraphDescriptor      target_desc;
    at::Device                                            target_dev = active_cuda_dev;
    if (!target_py->tryPrepareDirectTargetVerifyMerged(target_probe_input, target_kparams, target_desc, target_dev)) {
        return false;
    }
    const bool use_target_dist_tok_ids =
        target_desc.out_lm_head_token_ids.defined() && target_desc.out_lm_head_token_ids.is_cuda()
        && target_desc.out_lm_head_token_ids.dim() == 2
        && target_desc.out_lm_head_token_ids.scalar_type() == torch::kInt32
        && target_desc.out_lm_head_token_ids.size(0) == live_tokens && target_desc.out_lm_head_token_ids.size(1) == 1;
    if (!use_target_dist_tok_ids) {
        if (!target_desc.out_lm_head_logits.defined() || target_desc.out_lm_head_logits.size(0) != live_tokens
            || target_desc.out_lm_head_logits.size(1) < static_cast<int64_t>(vocab_size_)) {
            return false;
        }
        const auto target_logits_dtype = target_desc.out_lm_head_logits.scalar_type();
        if (target_logits_dtype != torch::kBFloat16 && target_logits_dtype != torch::kHalf
            && target_logits_dtype != torch::kFloat32) {
            return false;
        }
    }

    const bool    use_mtp_hidden = target_desc.out_mtp_target_hiddens.defined();
    torch::Tensor src_target_hidden;
    if (use_mtp_hidden) {
        src_target_hidden = target_desc.out_mtp_target_hiddens;
    } else if (!target_py->hasMtpTargetHiddenBuffer()) {
        src_target_hidden = target_desc.out_hidden_states;
    } else {
        return false;
    }
    if (!src_target_hidden.defined() || !src_target_hidden.is_cuda() || !src_target_hidden.is_contiguous()
        || src_target_hidden.size(0) != live_tokens) {
        return false;
    }

    GptModelInputs draft_prepare_input           = gpu_input;
    draft_prepare_input.text_tokens_mask         = torch::Tensor();
    draft_prepare_input.is_target_verify         = false;
    draft_prepare_input.is_draft_extend          = true;
    const auto& mtp_cache_cfg                    = cache_manager_->getMTPModuleCacheConfig(0);
    mtp::applyCacheStrideToModelInput(draft_prepare_input, mtp_cache_cfg);

    mtp_device_kernels::DirectMultiTokenGraphInputsParams draft_kparams;
    CudaGraphRunner::DirectMultiTokenGraphDescriptor      draft_desc;
    at::Device                                            draft_dev = active_cuda_dev;
    if (!draft_py->tryPrepareDirectDraftPrefillMerged(
            draft_prepare_input, static_cast<int>(verify_width), draft_kparams, draft_desc, draft_dev)
        || draft_dev != target_dev) {
        return false;
    }
    if (draft_py->hasMtpTargetHiddenBuffer() && !draft_desc.out_mtp_target_hiddens.defined()) {
        return false;
    }
    const bool use_draft_dist_tok_ids =
        draft_desc.out_lm_head_token_ids.defined() && draft_desc.out_lm_head_token_ids.is_cuda()
        && draft_desc.out_lm_head_token_ids.dim() == 2
        && draft_desc.out_lm_head_token_ids.scalar_type() == torch::kInt32
        && draft_desc.out_lm_head_token_ids.size(0) == static_cast<int64_t>(batch_size)
        && draft_desc.out_lm_head_token_ids.size(1) == 1;
    if (draft_desc.hiddens_ptr == nullptr
        || static_cast<int64_t>(src_target_hidden.nbytes()) > draft_desc.cap_hiddens_bytes) {
        return false;
    }
    if (!use_draft_dist_tok_ids) {
        if (!draft_desc.out_lm_head_logits.defined()
            || draft_desc.out_lm_head_logits.size(0) != static_cast<int64_t>(batch_size)
            || draft_desc.out_lm_head_logits.size(1) <= 0) {
            return false;
        }
        const auto draft_logits_dtype = draft_desc.out_lm_head_logits.scalar_type();
        if (draft_logits_dtype != torch::kBFloat16 && draft_logits_dtype != torch::kHalf
            && draft_logits_dtype != torch::kFloat32) {
            return false;
        }
    }

    const bool has_d2t = (d2t_map_.defined() && d2t_map_.numel() > 0);
    if (has_d2t && (!d2t_map_.is_cuda() || !d2t_map_.is_contiguous() || d2t_map_.scalar_type() != torch::kInt64)) {
        return false;
    }

    MergedVerifyDraftGraphKey key{
        target_desc.graph_key,
        draft_desc.graph_key,
        static_cast<int32_t>(batch_size),
        static_cast<int32_t>(verify_width),
        vocab_size_,
        use_mtp_hidden,
        has_d2t,
    };

    auto& inst = merged_verify_draft_graphs_[key];
    const bool cache_hit =
        (inst.graph_exec != nullptr && inst.cached_target_raw_graph == target_desc.raw_graph
         && inst.cached_draft_raw_graph == draft_desc.raw_graph
         && inst.cached_target_hidden_ptr == src_target_hidden.data_ptr()
         && inst.cached_draft_hidden_ptr == draft_desc.hiddens_ptr
         && inst.cached_draft_input_ids_ptr == draft_desc.input_ids_ptr
         && inst.cached_draft_lm_idx_ptr == draft_desc.lm_output_indexes_ptr);

    c10::cuda::CUDAGuard device_guard(target_dev);
    cudaStream_t         main_stream = at::cuda::getCurrentCUDAStream(target_dev.index()).stream();

    if (!cache_hit) {
        inst.destroy();
        const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(target_dev);
        const auto cuda_bool = torch::TensorOptions().dtype(torch::kBool).device(target_dev);
        inst.draft_tokens_buf =
            torch::empty({static_cast<int64_t>(batch_size), static_cast<int64_t>(effective_propose_step)}, cuda_i32);
        inst.force_mask_buf       = torch::zeros({static_cast<int64_t>(batch_size)}, cuda_bool);
        inst.target_token_ids_buf = torch::empty({live_tokens, 1}, cuda_i32);
        inst.target_argmax_ws_buf = torch::empty({2, live_tokens, 64}, cuda_i32);
        inst.accept_tokens_buf    = torch::empty({static_cast<int64_t>(batch_size), verify_width}, cuda_i32);
        inst.accept_len_buf       = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
        inst.draft_sample_tok_buf = torch::empty({static_cast<int64_t>(batch_size), 1}, cuda_i32);
        inst.draft_sample_ws_buf  = torch::empty({2, static_cast<int64_t>(batch_size), 64}, cuda_i32);
        inst.d2t_keepalive        = has_d2t ? d2t_map_ : torch::Tensor();
        inst.force_state          = MergedVerifyDraftGraphInstance::ForceState::ALL_ZERO;

        struct ScopedRawGraph {
            cudaGraph_t g{nullptr};
            ~ScopedRawGraph() {
                if (g != nullptr) {
                    (void)cudaGraphDestroy(g);
                }
            }
        } sub_post_verify, sub_post_draft, merged_graph;

        auto         cap_stream_guard_obj = cuda_graph::graphGetStreamFromPool(false);
        cudaStream_t cap_stream           = cap_stream_guard_obj.stream();
        RTP_LLM_CHECK_WITH_INFO(
            cudaStreamSynchronize(cap_stream) == cudaSuccess, "failed to sync idle capture stream for F6-A");
        cuda_graph::GraphStreamGuard stream_guard(cap_stream_guard_obj);

        // 1. Capture post-target verify argmax + greedy accept + draft prefill prep.
        cudaError_t err = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal);
        RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess, "F6-A post_verify begin capture failed: %s", cudaGetErrorString(err));
        try {
            if (use_target_dist_tok_ids) {
                inst.target_token_ids_buf.copy_(target_desc.out_lm_head_token_ids);
            } else {
                invokeFastArgmaxInt32Into(target_desc.out_lm_head_logits,
                                           static_cast<int64_t>(vocab_size_),
                                           inst.target_token_ids_buf,
                                           inst.target_argmax_ws_buf,
                                           cap_stream);
            }
            mtp_device_kernels::invokeMtpGreedyAcceptAndPrepareDraftPrefill(inst.draft_tokens_buf,
                                                                             inst.target_token_ids_buf,
                                                                             &inst.force_mask_buf,
                                                                             /*all_force=*/false,
                                                                             inst.accept_tokens_buf,
                                                                             inst.accept_len_buf,
                                                                             draft_desc.lm_output_indexes_ptr,
                                                                             draft_desc.cap_lm_output_indexes,
                                                                             draft_desc.input_ids_ptr,
                                                                             draft_desc.cap_input_ids,
                                                                             cap_stream);
            mtp_device_kernels::invokeMtpCopyZeroPaddedBytes(src_target_hidden.data_ptr(),
                                                             draft_desc.hiddens_ptr,
                                                             static_cast<int64_t>(src_target_hidden.nbytes()),
                                                             draft_desc.cap_hiddens_bytes,
                                                             target_dev,
                                                             cap_stream);
        } catch (...) {
            cudaGraph_t aborted = nullptr;
            (void)cudaStreamEndCapture(cap_stream, &aborted);
            if (aborted != nullptr) {
                (void)cudaGraphDestroy(aborted);
            }
            throw;
        }
        err = cudaStreamEndCapture(cap_stream, &sub_post_verify.g);
        RTP_LLM_CHECK_WITH_INFO(
            err == cudaSuccess && sub_post_verify.g != nullptr,
            "F6-A post_verify end capture failed: %s",
            cudaGetErrorString(err));

        // 2. Capture post-draft prefill fast greedy argmax + d2t lookup.
        err = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal);
        RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess, "F6-A post_draft begin capture failed: %s", cudaGetErrorString(err));
        try {
            if (use_draft_dist_tok_ids) {
                inst.draft_sample_tok_buf.copy_(draft_desc.out_lm_head_token_ids);
                if (has_d2t) {
                    execMappingDraft2Target(
                        {inst.draft_sample_tok_buf, d2t_map_, static_cast<int>(batch_size), 0, 1});
                }
            } else {
                const int64_t* d2t_ptr  = has_d2t ? d2t_map_.data_ptr<int64_t>() : nullptr;
                const int64_t  d2t_size = has_d2t ? d2t_map_.numel() : 0;
                invokeFastArgmaxInt32Into(draft_desc.out_lm_head_logits,
                                           draft_desc.out_lm_head_logits.size(1),
                                           inst.draft_sample_tok_buf,
                                           inst.draft_sample_ws_buf,
                                           cap_stream,
                                           d2t_ptr,
                                           d2t_size);
            }
        } catch (...) {
            cudaGraph_t aborted = nullptr;
            (void)cudaStreamEndCapture(cap_stream, &aborted);
            if (aborted != nullptr) {
                (void)cudaGraphDestroy(aborted);
            }
            throw;
        }
        err = cudaStreamEndCapture(cap_stream, &sub_post_draft.g);
        RTP_LLM_CHECK_WITH_INFO(
            err == cudaSuccess && sub_post_draft.g != nullptr,
            "F6-A post_draft end capture failed: %s",
            cudaGetErrorString(err));

        // 3. Compose sequential single graph: target -> post_verify -> draft_prefill -> post_draft.
        err = cudaGraphCreate(&merged_graph.g, 0);
        RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess, "F6-A cudaGraphCreate failed: %s", cudaGetErrorString(err));
        cudaGraphNode_t n_target = nullptr, n_post_verify = nullptr, n_draft = nullptr, n_post_draft = nullptr;
        err = cudaGraphAddChildGraphNode(&n_target, merged_graph.g, nullptr, 0, target_desc.raw_graph);
        RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess, "F6-A add target node failed: %s", cudaGetErrorString(err));
        err = cudaGraphAddChildGraphNode(&n_post_verify, merged_graph.g, &n_target, 1, sub_post_verify.g);
        RTP_LLM_CHECK_WITH_INFO(
            err == cudaSuccess, "F6-A add post_verify node failed: %s", cudaGetErrorString(err));
        err = cudaGraphAddChildGraphNode(&n_draft, merged_graph.g, &n_post_verify, 1, draft_desc.raw_graph);
        RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess, "F6-A add draft node failed: %s", cudaGetErrorString(err));
        err = cudaGraphAddChildGraphNode(&n_post_draft, merged_graph.g, &n_draft, 1, sub_post_draft.g);
        RTP_LLM_CHECK_WITH_INFO(
            err == cudaSuccess, "F6-A add post_draft node failed: %s", cudaGetErrorString(err));

        err = cudaGraphInstantiate(&inst.graph_exec, merged_graph.g, 0);
        RTP_LLM_CHECK_WITH_INFO(
            err == cudaSuccess && inst.graph_exec != nullptr,
            "F6-A cudaGraphInstantiate failed: %s",
            cudaGetErrorString(err));
        (void)cudaGraphUpload(inst.graph_exec, main_stream);

        inst.cached_target_raw_graph    = target_desc.raw_graph;
        inst.cached_draft_raw_graph     = draft_desc.raw_graph;
        inst.cached_target_hidden_ptr   = src_target_hidden.data_ptr();
        inst.cached_draft_hidden_ptr    = draft_desc.hiddens_ptr;
        inst.cached_draft_input_ids_ptr = draft_desc.input_ids_ptr;
        inst.cached_draft_lm_idx_ptr    = draft_desc.lm_output_indexes_ptr;
        RTP_LLM_LOG_INFO("[F6-A MergedGraph] built Verify+Accept+DraftPrefill CUDA graph bs=%zu verify_width=%ld "
                         "target_key=%lld draft_key=%lld vocab=%zu mtp_hidden=%d",
                         batch_size,
                         verify_width,
                         static_cast<long long>(target_desc.graph_key),
                         static_cast<long long>(draft_desc.graph_key),
                         vocab_size_,
                         static_cast<int>(use_mtp_hidden));
    }

    if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
        ++greedy_fast_path_bookkeeping_skip_count_for_test_;
    }

    auto sampling_params = gatherSpeculativeSamplingParamsPinned(streams);
    bool has_force       = false;
    bool all_force       = false;
    if (sampling_params.force_accept.defined()
        && sampling_params.force_accept.numel() == static_cast<int64_t>(batch_size)) {
        auto        force_cpu = sampling_params.force_accept.is_cuda() ? sampling_params.force_accept.cpu() :
                                                                         sampling_params.force_accept;
        const bool* fptr      = force_cpu.data_ptr<bool>();
        all_force             = true;
        for (size_t b = 0; b < batch_size; ++b) {
            has_force = has_force || fptr[b];
            all_force = all_force && fptr[b];
        }
    }
    if (all_force) {
        if (inst.force_state != MergedVerifyDraftGraphInstance::ForceState::ALL_ONE) {
            inst.force_mask_buf.fill_(true);
            inst.force_state = MergedVerifyDraftGraphInstance::ForceState::ALL_ONE;
        }
    } else if (!has_force) {
        if (inst.force_state != MergedVerifyDraftGraphInstance::ForceState::ALL_ZERO) {
            inst.force_mask_buf.zero_();
            inst.force_state = MergedVerifyDraftGraphInstance::ForceState::ALL_ZERO;
        }
    } else {
        auto force_src = sampling_params.force_accept;
        if (force_src.scalar_type() != torch::kBool) {
            force_src = force_src.to(torch::kBool);
        }
        if (!force_src.is_cuda()) {
            buffer_holder_.hold_host(force_src);
        }
        inst.force_mask_buf.copy_(force_src, /*non_blocking=*/true);
        inst.force_state = MergedVerifyDraftGraphInstance::ForceState::MIXED;
    }

    if (!draft_sampler_output.token_ids.is_cuda()) {
        buffer_holder_.hold_host(draft_sampler_output.token_ids);
    }
    inst.draft_tokens_buf.copy_(draft_sampler_output.token_ids, /*non_blocking=*/true);

    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(merged_verify_draft_graph)");
    const int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    if (before_model_forward_) {
        before_model_forward_();
    }
    mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(target_kparams, target_dev);
    mtp_device_kernels::invokeMtpPrepareMultiTokenGraphInputs(draft_kparams, target_dev);
    cudaError_t launch_err = cudaGraphLaunch(inst.graph_exec, main_stream);
    RTP_LLM_CHECK_WITH_INFO(
        launch_err == cudaSuccess, "F6-A merged graph launch failed: %s", cudaGetErrorString(launch_err));
    if (after_model_forward_) {
        after_model_forward_();
    }
    model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    ++merged_verify_draft_graph_count_for_test_;

    speculative_sampler_output.accept_tokens     = inst.accept_tokens_buf.clone();
    speculative_sampler_output.accept_len        = inst.accept_len_buf.clone();
    speculative_sampler_output.accept_tokens_cpu = speculative_sampler_output.accept_tokens.to(torch::kCPU, true);
    speculative_sampler_output.accept_len_cpu    = speculative_sampler_output.accept_len.to(torch::kCPU, true);
    speculative_sampler_output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());

    model_input.input_lengths            = std::move(gpu_input.input_lengths);
    model_input.prefix_lengths           = std::move(gpu_input.prefix_lengths);
    model_input.input_lengths_host.reset();
    model_input.prefix_lengths_host.reset();
    model_input.combo_position_ids       = std::move(gpu_input.combo_position_ids);
    model_input.kv_cache_block_id        = std::move(gpu_input.kv_cache_block_id);
    model_input.kv_cache_kernel_block_id = std::move(gpu_input.kv_cache_kernel_block_id);

    if (is_linear_attention_model_ || deferred_gdn_commit_hook_for_test_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(commit_deferred_gdn_state)");
        auto gdn_status = commitDeferredGdnState(speculative_sampler_output.accept_len, model_input, batch_size);
        if (!gdn_status.ok()) {
            out_status = gdn_status;
            return true;
        }
    }

    if (metrics_reporter_) {
        accept_len_ready_event.record(cuda_graph::graphGetCurrentStream());
    }

    const bool borrow_hidden = draft_py->borrowDirectDecodeHiddenOutputs() && !model_input.need_all_hidden_states;
    draft_prefill_model_output = {};
    draft_prefill_model_output.all_hidden_states =
        draft_desc.out_mtp_target_hiddens.defined() ?
            (borrow_hidden ? draft_desc.out_mtp_target_hiddens : draft_desc.out_mtp_target_hiddens.clone()) :
            (borrow_hidden ? draft_desc.out_hidden_states : draft_desc.out_hidden_states.clone());
    draft_prefill_model_output.hidden_states =
        draft_desc.out_selected_hidden.defined() ?
            (borrow_hidden ? draft_desc.out_selected_hidden : draft_desc.out_selected_hidden.clone()) :
            draft_prefill_model_output.all_hidden_states;
    draft_prefill_model_output.logits =
        target_probe_input.allow_borrowed_graph_logits ?
            draft_desc.out_lm_head_logits :
            draft_desc.out_lm_head_logits.clone();

    draft_prefill_sampler_output.all_probs                = torch::Tensor();
    draft_prefill_sampler_output.token_ids                = inst.draft_sample_tok_buf.clone();
    draft_prefill_sampler_output.token_ids_are_point_mass = true;

    hidden_states_d_t              = src_target_hidden;
    model_input.combo_tokens       = speculative_sampler_output.accept_tokens.reshape({-1});
    model_input.last_hidden_states = src_target_hidden;
    model_input.is_target_verify   = false;
    model_input.is_draft_extend    = true;
    mtp::applyCacheStrideToModelInput(model_input, mtp_cache_cfg);

    out_status = absl::OkStatus();
    return true;
#endif
}

void MtpExecutor::collectDecodeMetrics(const StreamGroups&                          stream_groups,
                                       torch::Event&                                accept_len_ready_event,
                                       const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                       MtpMetricsCollector&                         metrics_collector,
                                       int64_t                                      model_forward_us,
                                       size_t                                       effective_propose_step) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(collect_metrics)");
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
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
                          std::move(accept_len_row_priorities),
                          active_propose_step);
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
    sp_engine_collector.spec_steps                   = active_propose_step;
    metrics_collector.accepted_token_num_by_priority = accept_len_metrics.accept_len_by_priority;
}

std::shared_ptr<MtpTargetLogprobs> MtpExecutor::launchEarlyMtpTargetLogprobsFinalize(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    MtpTargetLogprobs                            target_logprobs,
    std::shared_ptr<torch::Event>                rejection_event,
    size_t                                       effective_propose_step) {
    RTP_LLM_CHECK(target_logprobs.retainsFullLmHeadStorage());

    auto  state              = std::make_shared<MtpTargetLogprobs>(std::move(target_logprobs));
    auto* processor          = batch_stream_processor_.get();
    auto  stream_groups_copy = stream_groups;
    auto  spec_decode_copy   = speculative_sampler_output;

    spec_bookkeeping_runner_.launch([processor,
                                     state,
                                     effective_propose_step,
                                     stream_groups_copy = std::move(stream_groups_copy),
                                     spec_decode_copy   = std::move(spec_decode_copy),
                                     rejection_event    = std::move(rejection_event)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(early_target_logprobs_finalize_worker)");
        if (rejection_event) {
            rejection_event->block(cuda_graph::graphGetCurrentStream());
        }
        processor->finalizeDecodeTargetLogprobs(stream_groups_copy, spec_decode_copy, *state, effective_propose_step);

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
                                               const std::optional<LinearReplayInputs>&              linear_replay,
                                               const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                               std::shared_ptr<torch::Event>  rejection_event,
                                               std::shared_ptr<torch::Event>  draft_event,
                                               std::shared_ptr<RecordedBatch> recorded_batch,
                                               MtpTargetLogprobs              target_logprobs,
                                               size_t                         effective_propose_step,
                                               bool                           fixed_width_hidden_rows) {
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
            std::move(target_logprobs),
            effective_propose_step,
            fixed_width_hidden_rows);
    } else {
        MergedOutput draft_prefill_output{
            std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output), std::move(recorded_batch)};
        result = batch_stream_processor_->dispatchDecode(stream_groups,
                                                         speculative_sampler_output,
                                                         draft_prefill_output,
                                                         std::move(target_logprobs),
                                                         effective_propose_step,
                                                         fixed_width_hidden_rows);
        if (result.ok() && linear_replay) {
            publishLinearReplayWindows(stream_groups,
                                       *linear_replay,
                                       replay_rounds,
                                       speculative_sampler_output.accept_len.clone(),
                                       effective_propose_step);
        }
        if (result.ok() && useAsyncDeviceState()) {
            publishSyncMtpDeviceState(stream_groups,
                                      speculative_sampler_output,
                                      verify_position_ids,
                                      draft_prefill_output,
                                      effective_propose_step);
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
    const auto cuda_i32    = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    from_device_state      = false;
    if (all_streams.empty()) {
        return torch::empty({batch_size}, cuda_i32);
    }
    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(all_streams.size()) == batch_size, "MTP token batch mismatch");
#if USING_CUDA
    std::vector<mtp_device_kernels::GatherTargetTokenRowDesc> rows;
    std::vector<torch::Tensor>                                 keep_alive;
    rows.reserve(static_cast<size_t>(batch_size));
    std::optional<at::Device> cuda_device;
    for (const auto& stream : all_streams) {
        auto state = use_device_state ? stream->getMtpAsyncDeviceState() : GenerateStream::MtpAsyncDeviceState{};
        mtp_device_kernels::GatherTargetTokenRowDesc desc{};
        if (state.accept_tokens_gpu.defined() && state.accept_tokens_gpu.is_cuda() && state.accept_len_gpu.defined()
            && state.accept_len_gpu.is_cuda()) {
            auto tokens = state.accept_tokens_gpu.is_contiguous() ? state.accept_tokens_gpu :
                                                                    state.accept_tokens_gpu.contiguous();
            auto len = state.accept_len_gpu.is_contiguous() ? state.accept_len_gpu : state.accept_len_gpu.contiguous();
            buffer_holder_.hold(tokens);
            buffer_holder_.hold(len);
            keep_alive.push_back(tokens);
            keep_alive.push_back(len);
            RTP_LLM_CHECK_WITH_INFO(
                (tokens.scalar_type() == torch::kInt32 || tokens.scalar_type() == torch::kInt64)
                    && (len.scalar_type() == torch::kInt32 || len.scalar_type() == torch::kInt64) && len.numel() >= 1,
                "invalid accept state dtypes in gatherPreviousTargetTokens");
            desc.tokens_ptr    = tokens.data_ptr();
            desc.len_ptr       = len.data_ptr();
            desc.cols          = static_cast<int32_t>(tokens.numel());
            desc.tokens_is_i64 = (tokens.scalar_type() == torch::kInt64) ? 1 : 0;
            desc.len_is_i64    = (len.scalar_type() == torch::kInt64) ? 1 : 0;
            from_device_state  = true;
            if (!cuda_device.has_value()) {
                cuda_device = tokens.device();
            }
        } else {
            // Device state is published before the worker starts. Missing both
            // states is an ownership violation, never a reason to add a wait.
            RTP_LLM_CHECK_WITH_INFO(!stream->hasPendingAsyncBookkeeping(),
                                    "pending MTP bookkeeping requires published device tokens");
            desc.fallback_token = stream->getSPOutputBuffer()->tokens.data_ptr<int32_t>()[0];
        }
        rows.push_back(desc);
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_fused_gather)");
    auto out_opts =
        cuda_device.has_value() ? torch::TensorOptions().dtype(torch::kInt32).device(*cuda_device) : cuda_i32;
    auto out_tokens = torch::empty({batch_size}, out_opts);
    mtp_device_kernels::invokeMtpGatherPreviousTargetTokens(rows, out_tokens, &pinned_scratch_);
    return out_tokens;
#else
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
            auto index        = state.accept_len_gpu.to(torch::kInt64).reshape({1}) - 1;
            rows[row]         = state.accept_tokens_gpu.reshape({-1}).gather(0, index).to(torch::kInt32);
            from_device_state = true;
        } else {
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
#endif
}

void MtpExecutor::draftModelDecode(GptModelInputs&             model_input,
                                   const StreamGroups&         stream_groups,
                                   std::vector<torch::Tensor>& draft_probs_list,
                                   torch::Tensor&              draft_token_ids_t,
                                   int64_t&                    model_forward_us,
                                   size_t                      effective_propose_step) {
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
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
    model_input.prefix_lengths_host.reset();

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
    const torch::Tensor step0_position_ids = model_input.combo_position_ids;

    // n-1 steps draft model decode
    const size_t decode_steps         = active_propose_step - 1;
    bool         used_fused_multi_step = false;
    if (!use_seed_graph && !mtp_indexer_share_enabled_ && !model_input.is_fake_stream
        && role_type_ != RoleType::PREFILL && !model_inputs_logger_ && decode_steps >= 1) {
        if (auto* py_draft = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
            ensureModelInputsOnCuda(model_input, "draft_decode.multi_step_graph");
            torch::Tensor multi_step_tokens;
            const int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
            if (py_draft->tryForwardMultiStepDraftDecode(
                    model_input, static_cast<int>(decode_steps), multi_step_tokens)) {
                model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
                for (size_t i = 0; i < decode_steps; ++i) {
                    draft_token_columns.push_back(
                        multi_step_tokens[static_cast<int64_t>(i)].reshape({static_cast<int64_t>(batch_size)}));
                }
                used_fused_multi_step = true;
            }
        }
    }

    if (!used_fused_multi_step) {
        class ScopedBorrowDirectHiddenGuard {
        public:
            ScopedBorrowDirectHiddenGuard(ModelBase* model, bool enable):
                py_model_(enable ? dynamic_cast<PyWrappedModel*>(model) : nullptr),
                prev_(py_model_ ? py_model_->borrowDirectDecodeHiddenOutputs() : false) {
                if (py_model_) {
                    py_model_->setBorrowDirectDecodeHiddenOutputs(true);
                }
            }
            ~ScopedBorrowDirectHiddenGuard() {
                if (py_model_) {
                    py_model_->setBorrowDirectDecodeHiddenOutputs(prev_);
                }
            }
            ScopedBorrowDirectHiddenGuard(const ScopedBorrowDirectHiddenGuard&)            = delete;
            ScopedBorrowDirectHiddenGuard& operator=(const ScopedBorrowDirectHiddenGuard&) = delete;

        private:
            PyWrappedModel* py_model_;
            bool            prev_;
        };

        const bool                    allow_borrow_hidden = !model_input.need_all_hidden_states && !model_input.is_fake_stream;
        ScopedBorrowDirectHiddenGuard borrow_draft_hidden(draft_model_.get(), allow_borrow_hidden);
        ScopedBorrowDirectHiddenGuard borrow_seed_hidden(seed_decode_draft_model_.get(), allow_borrow_hidden);
        ScopedBoolFlag                borrowed_logits_guard(model_input.allow_borrowed_graph_logits, true);
        ScopedBoolFlag draft_dist_argmax_guard(model_input.prefer_distributed_argmax,
                                               allowDraftDistributedArgmax(model_input));
        ModelBase*                    prev_active_draft = nullptr;
        for (size_t i = 0; i < decode_steps; ++i) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(loop_iter=%zu)", i);
            RTP_LLM_LOG_DEBUG(
                "[MTP draftDecode] loop step %zu/%zu start, batch_size %zu", i, decode_steps, batch_size);
            ensureModelInputsOnCuda(model_input, "draft_decode.loop_forward");
            int64_t    start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
            ModelBase* active_draft  = i == 0 && use_seed_graph ? seed_decode_draft_model_.get() : draft_model_.get();
            RTP_LLM_CHECK(active_draft != nullptr);
            const bool allow_continuation = (i > 0 && active_draft == prev_active_draft);
            auto       draft_decode_model_output =
                forwardModel(active_draft, model_input, ModelInputsModelRole::DRAFT, allow_continuation);
            prev_active_draft = active_draft;
            model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
            mtp::maybeOverrideLastHiddenWithMtpBuffer(draft_decode_model_output, *active_draft);
            RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %zu forward done", i);

            // sample
            auto fast_topk_sampler_output = mtp::resolveDraftTop1SamplerOutput(
                draft_decode_model_output,
                d2t_map_,
                *fast_topk_sampler_,
                model_input.prefer_distributed_argmax,
                static_cast<int64_t>(batch_size));
            auto draft_probs              = fast_topk_sampler_output.all_probs;
            auto draft_token_ids          = fast_topk_sampler_output.token_ids;

            if (model_input.is_fake_stream) {
                draft_token_ids.zero_();
                draft_decode_model_output.all_hidden_states.zero_();
            }

            draft_token_ids = to_cuda_i32_flat(draft_token_ids);
            draft_token_columns.push_back(draft_token_ids);
            if (!fast_topk_sampler_output.token_ids_are_point_mass && draft_probs.defined()) {
                draft_probs_list.push_back(draft_probs.reshape({(int)batch_size, 1, -1}));
            }

            // update model input
            if (i + 1 < decode_steps) {
                batch_stream_processor_->updateDecodeDraftModelInput(
                    model_input, draft_decode_model_output, draft_token_ids, buffer_holder_);
            }
        }
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_decode_input)");
        // prepare spec decode input
        const auto tokens_per_batch = static_cast<int32_t>(active_propose_step + 1);
        (void)tokens_per_batch;  // consumed only by the USING_CUDA fused path
        torch::Tensor input_lengths;
#if USING_CUDA
        if (tokens_per_batch <= kMaxSpecDecodeTokenColumns) {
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
            input_lengths     = torch::full({(int64_t)batch_size}, static_cast<int64_t>(active_propose_step + 1), cuda_i32);
            model_input.lm_output_indexes =
                torch::arange(0, static_cast<int64_t>(batch_size * (active_propose_step + 1)), cuda_i32);
        }
#endif

        model_input.input_lengths  = std::move(input_lengths);
        model_input.prefix_lengths = spec_prefix_lengths;
        model_input.input_lengths_host.reset();
        model_input.prefix_lengths_host.reset();
        model_input.combo_tokens   = draft_token_ids_t.reshape({(int64_t)(batch_size * (active_propose_step + 1))});
        // Non-driver ranks have no stream-local device state, but their TP
        // prefix tensor still supplies the target position receiver's shape
        // and device. Keep that receiver on CUDA before the mixed-rank broadcast.
        const bool device_position_receiver =
            stream_groups.empty() && model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cuda();
        bool expanded_step0_on_device = false;
#if USING_CUDA
        const int64_t verify_width = static_cast<int64_t>(active_propose_step + 1);
        if (!is_block_draft_ && pre_target_from_device_state && !stream_groups.empty()
            && step0_position_ids.defined() && step0_position_ids.is_cuda()
            && step0_position_ids.scalar_type() == torch::kInt32 && model_input.prefix_lengths.defined()
            && model_input.prefix_lengths.is_cuda() && batch_size > 0 && step0_position_ids.numel() > 0
            && step0_position_ids.numel() % static_cast<int64_t>(batch_size) == 0) {
            const int64_t factor = step0_position_ids.numel() / static_cast<int64_t>(batch_size);
            model_input.combo_position_ids =
                torch::empty({static_cast<int64_t>(batch_size) * verify_width * factor}, cuda_i32);
            mtp_device_kernels::invokeMtpExpandPositionIdsFromStep0(step0_position_ids.contiguous(),
                                                                     static_cast<int>(batch_size),
                                                                     static_cast<int>(verify_width),
                                                                     static_cast<int>(factor),
                                                                     model_input.combo_position_ids);
            expanded_step0_on_device = true;
        }
#endif
        if (!expanded_step0_on_device) {
            batch_stream_processor_->expandTargetVerifyPositionIds(
                stream_groups,
                model_input,
                (pre_target_from_device_state || device_position_receiver) ? model_input.prefix_lengths :
                                                                             torch::Tensor(),
                active_propose_step + 1);
        }
        model_input.sequence_lengths   = torch::empty({0}, cuda_i32);
        model_input.last_hidden_states = torch::Tensor();
        ensureModelInputsOnCuda(model_input, "draft_decode.build_spec_decode_input");

        // Since other tp ranks don't have streams, its combo_tokens' first token is not correct.
        // Thus, we need to broadcast the combo_tokens to other tp ranks.
        if (parallelism_config_.tp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tp_broadcast)");
            broadcastSpecTokensAndPositions(model_input, isTpRank0(), buffer_holder_);
        }

        mtp::applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
    }
}

bool MtpExecutor::useStreamAsync() const {
    static const bool env_enabled = []() {
        return readEnvFlag("RTP_LLM_STREAM_ASYNC", "stream-async", "useStreamAsync");
    }();
    return force_stream_async_for_test_.has_value() ? *force_stream_async_for_test_ : env_enabled;
}

bool MtpExecutor::useAsyncDeviceState() const {
    static const bool env_enabled = []() {
        return readEnvFlag("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "async-device-state", "enabled");
    }();
    return force_async_device_state_for_test_.has_value() ? *force_async_device_state_for_test_ : env_enabled;
}

bool MtpExecutor::useDropBroadSync() const {
    static const bool env_enabled = []() {
        return readEnvFlag("RTP_LLM_DROP_BROAD_SYNC", "drop-broad-sync", "enabled");
    }();
    return force_drop_broad_sync_for_test_.has_value() ? *force_drop_broad_sync_for_test_ : env_enabled;
}

bool MtpExecutor::useAsyncPrepare() const {
    static const bool env_enabled = []() {
        return readEnvFlag("RTP_LLM_MTP_ASYNC_PREPARE", "async-prepare", "enabled");
    }();
    const bool enabled = force_async_prepare_for_test_.has_value() ? *force_async_prepare_for_test_ : env_enabled;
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
                                             const torch::Tensor&                                  accept_lengths,
                                             size_t                                                effective_propose_step) {
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;
    const auto   streams             = stream_groups.allStreams();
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
            window->produced_steps           = static_cast<int32_t>(active_propose_step + 1);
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
                                            const MergedOutput&                          draft_prefill_output,
                                            size_t                                       effective_propose_step) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_sync_mtp_device_state)");
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;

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
    const auto    stream_hidden_len = static_cast<int64_t>(active_propose_step + 1);
    if (active_propose_step > 1 && !is_block_draft_ && draft_all_hidden_full.defined()) {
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
                              verify_position_ids, accept_len_all, batch_size, static_cast<int64_t>(active_propose_step + 1)) :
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
                                              MtpTargetLogprobs                            target_logprobs,
                                              size_t                                       effective_propose_step,
                                              bool                                         fixed_width_hidden_rows) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output_async)");
    const size_t active_propose_step = effective_propose_step > 0 ? effective_propose_step : propose_step_;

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
        publishLinearReplayWindows(
            stream_groups, *linear_replay, replay_rounds, accept_len_gpu_all, active_propose_step);
    }

    // --- Batch-level ops ---

    std::vector<GenerateStreamPtr> stream_vec(all_streams.begin(), all_streams.end());
    std::vector<GenerateStream::MtpAsyncDeviceState> prev_states;
    std::vector<bool>                                pending_flags;
    std::vector<int>                                 prev_upper_bounds;
    std::vector<int>                                 next_upper_bounds;
    prev_states.reserve(static_cast<size_t>(batch_size));
    pending_flags.reserve(static_cast<size_t>(batch_size));
    prev_upper_bounds.reserve(static_cast<size_t>(batch_size));
    next_upper_bounds.reserve(static_cast<size_t>(batch_size));

#if USING_CUDA
    using DispatchRowDesc = mtp_device_kernels::DispatchStateRowDesc;
#else
    struct DispatchRowDesc {
        const int32_t* prev_seq_len_ptr  = nullptr;
        int32_t        host_prev_seq_len = 0;
    };
#endif
    std::vector<DispatchRowDesc> dispatch_rows;
    dispatch_rows.reserve(static_cast<size_t>(batch_size));
    torch::Tensor single_prev_dev;
    bool          all_have_prev_dev = true;
    for (const auto& stream : stream_vec) {
        auto       previous_state = stream->getMtpAsyncDeviceState();
        const bool pending        = stream->hasPendingAsyncBookkeeping();
        const int  host_seq_len   = pending ? -1 : stream->seqLength();
        const int  prev_upper =
            selectMtpPreviousSeqLenUpperBound(pending, previous_state.next_seq_len_upper_bound, host_seq_len);
        RTP_LLM_CHECK_WITH_INFO(prev_upper > 0,
                                "pending MTP bookkeeping requires a published sequence-length upper bound");
        prev_upper_bounds.push_back(prev_upper);
        next_upper_bounds.push_back(prev_upper + static_cast<int>(active_propose_step + 1));

        DispatchRowDesc desc{};
        const auto&                              gpu_val = previous_state.next_seq_len_gpu;
        if (gpu_val.defined() && gpu_val.is_cuda() && gpu_val.scalar_type() == torch::kInt32 && gpu_val.numel() == 1) {
            buffer_holder_.hold(gpu_val);
            desc.prev_seq_len_ptr = gpu_val.data_ptr<int32_t>();
            if (batch_size == 1) {
                single_prev_dev = gpu_val;
            }
        } else {
            all_have_prev_dev      = false;
            desc.prev_seq_len_ptr  = nullptr;
            desc.host_prev_seq_len = static_cast<int32_t>(stream->seqLength());
        }
        dispatch_rows.push_back(desc);
        pending_flags.push_back(pending);
        prev_states.push_back(std::move(previous_state));
    }

    const bool need_linear_snapshot = is_linear_attention_model_ && useDeviceInput() && kv_cache_block_id.defined()
                                      && kv_cache_block_id.is_cuda() && kv_cache_kernel_block_id.defined()
                                      && kv_cache_kernel_block_id.is_cuda();

    // 1. Pre-reserve hybrid/linear KV snapshot capacity and collect host patches BEFORE the
    // fused CUDA prepare so D0->D1 issues at most 1 pinned H2D memcpy + 1 fused kernel launch.
    torch::Tensor                                        next_kv_cache_block_id;
    torch::Tensor                                        next_kv_cache_kernel_block_id;
    std::vector<CacheGroupType>                          group_types;
    std::vector<int64_t>                                 physical_spans;
    std::vector<int64_t>                                 kernel_spans;
    bool                                                 has_legacy_linear             = false;
    int                                                  block_size                    = 0;
    bool                                                 linear_snapshot_has_capacity  = false;
#if USING_CUDA
    std::vector<mtp_device_kernels::KvSnapshotPatchDesc> patches;
    uint64_t                                             linear_group_mask      = 0;
    bool                                                 linear_groups_overflow = false;
#endif
    if (need_linear_snapshot) {
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.dim() == 3 && kv_cache_block_id.size(1) == batch_size,
                                "MTP physical cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        RTP_LLM_CHECK_WITH_INFO(kv_cache_kernel_block_id.dim() == 3 && kv_cache_kernel_block_id.size(1) == batch_size,
                                "MTP kernel cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        const auto& cache_config = cache_manager_->cacheConfig();
        const auto& groups       = cache_config.topology().groups();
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
        block_size                     = static_cast<int>(cache_config.seq_size_per_block);
        const int  step_tokens         = static_cast<int>(active_propose_step + 1);
        const bool has_matching_groups = static_cast<int64_t>(groups.size()) == kv_cache_block_id.size(0)
                                         && static_cast<int64_t>(groups.size()) == kv_cache_kernel_block_id.size(0);

        struct PreReserveBackup {
            bool                          saved = false;
            std::vector<BlockIndicesType> phys;
            std::vector<BlockIndicesType> kern;
        };
        std::vector<PreReserveBackup> backups(static_cast<size_t>(batch_size));

        auto pre_reserve_for_lookahead = [&](int extra_lookahead) {
            if (!has_matching_groups || block_size <= 0 || 2 * block_size < step_tokens + extra_lookahead) {
                return;
            }
            for (int64_t b = 0; b < batch_size; ++b) {
                auto&     stream     = stream_vec[static_cast<size_t>(b)];
                const int target_seq = next_upper_bounds[static_cast<size_t>(b)] + extra_lookahead;
                if (pending_flags[static_cast<size_t>(b)] || stream->getStatus() != StreamState::RUNNING
                    || stream->isFakeStream() || stream->isContextStream() || stream->maxBatchSize() != 1
                    || stream->hasNumBeams() || stream->curBlocksNum() == 0) {
                    continue;
                }
                if (stream->streamCacheResource().singleBatchNeedBlocks(
                        target_seq, static_cast<int>(stream->reserveStep()))
                    <= 0) {
                    continue;
                }
                auto& backup = backups[static_cast<size_t>(b)];
                if (!backup.saved) {
                    backup.phys.reserve(groups.size());
                    backup.kern.reserve(groups.size());
                    const auto& kv_cache = stream->kvCache();
                    for (const auto& group : groups) {
                        backup.phys.push_back(kv_cache.blocks(0, group.tag));
                        backup.kern.push_back(kv_cache.kernelBlocks(0, group.tag));
                    }
                    backup.saved = true;
                }
                (void)stream->preReserveMtpKvBlocks(target_seq, /*allow_remove_skipped_blocks=*/true);
            }
        };

        auto compute_widened_widths = [&](int64_t& phys_w, int64_t& kern_w) {
            phys_w = kv_cache_block_id.size(2);
            kern_w = kv_cache_kernel_block_id.size(2);
            if (!has_matching_groups) {
                return;
            }
            for (int64_t b = 0; b < batch_size; ++b) {
                if (!backups[static_cast<size_t>(b)].saved) {
                    continue;
                }
                const auto& kv_cache = stream_vec[static_cast<size_t>(b)]->kvCache();
                for (const auto& group : groups) {
                    phys_w = std::max<int64_t>(phys_w, kv_cache.blocks(0, group.tag).size());
                    kern_w = std::max<int64_t>(kern_w, kv_cache.kernelBlocks(0, group.tag).size());
                }
            }
        };

        // Pre-reserve boundary blocks proactively while bookkeeping worker is idle
        // so the next FIFOScheduler::moveToNext() does not stall in
        // waitPendingAsyncBookkeeping() across FULL/LINEAR block boundaries.
        pre_reserve_for_lookahead(0);
        int64_t target_phys_w = 0;
        int64_t target_kern_w = 0;
        compute_widened_widths(target_phys_w, target_kern_w);
        const auto check_capacity = [&](int64_t phys_w, int64_t kern_w) -> bool {
            if (!has_legacy_linear) {
                return true;
            }
            if (!has_matching_groups) {
                return false;
            }
            return MtpExecutor::hasLinearCacheSnapshotCapacity(all_streams,
                                                               cache_config,
                                                               group_types,
                                                               phys_w,
                                                               kern_w,
                                                               static_cast<int64_t>(step_tokens),
                                                               deferred_linear_scratch_enabled_);
        };
        if (!check_capacity(target_phys_w, target_kern_w)) {
            pre_reserve_for_lookahead(step_tokens);
            compute_widened_widths(target_phys_w, target_kern_w);
        }

        linear_snapshot_has_capacity = check_capacity(target_phys_w, target_kern_w);
        if (linear_snapshot_has_capacity) {
#if USING_CUDA
            if (has_matching_groups) {
                for (int64_t b = 0; b < batch_size; ++b) {
                    const auto& backup = backups[static_cast<size_t>(b)];
                    if (!backup.saved) {
                        continue;
                    }
                    const auto& kv_cache = stream_vec[static_cast<size_t>(b)]->kvCache();
                    for (size_t g = 0; g < groups.size(); ++g) {
                        const auto& old_p = backup.phys[g];
                        const auto& new_p = kv_cache.blocks(0, groups[g].tag);
                        for (size_t col = 0; col < new_p.size(); ++col) {
                            if (col >= old_p.size() || new_p[col] != old_p[col]) {
                                patches.push_back(mtp_device_kernels::KvSnapshotPatchDesc{
                                    static_cast<int32_t>(g),
                                    static_cast<int32_t>(b),
                                    static_cast<int32_t>(col),
                                    new_p[col],
                                    0,
                                    {0, 0, 0}});
                            }
                        }
                        const auto& old_k = backup.kern[g];
                        const auto& new_k = kv_cache.kernelBlocks(0, groups[g].tag);
                        for (size_t col = 0; col < new_k.size(); ++col) {
                            if (col >= old_k.size() || new_k[col] != old_k[col]) {
                                patches.push_back(mtp_device_kernels::KvSnapshotPatchDesc{
                                    static_cast<int32_t>(g),
                                    static_cast<int32_t>(b),
                                    static_cast<int32_t>(col),
                                    new_k[col],
                                    1,
                                    {0, 0, 0}});
                            }
                        }
                    }
                }
            }
            if (accept_len_gpu_all.defined() && batch_size > 0) {
                const auto dev_i32_opts =
                    torch::TensorOptions().dtype(torch::kInt32).device(kv_cache_block_id.device());
                next_kv_cache_block_id =
                    torch::empty({kv_cache_block_id.size(0), batch_size, target_phys_w}, dev_i32_opts);
                next_kv_cache_kernel_block_id =
                    torch::empty({kv_cache_kernel_block_id.size(0), batch_size, target_kern_w}, dev_i32_opts);
                if (!deferred_linear_scratch_enabled_ && has_legacy_linear) {
                    bool spans_match_block_size = has_matching_groups && block_size > 0 && groups.size() <= 64;
                    if (spans_match_block_size) {
                        for (size_t g = 0; g < groups.size(); ++g) {
                            if (group_types[g] == CacheGroupType::LINEAR) {
                                linear_group_mask |= (uint64_t{1} << g);
                                if (physical_spans[g] != block_size || kernel_spans[g] != block_size) {
                                    spans_match_block_size = false;
                                }
                            }
                        }
                    }
                    if (!spans_match_block_size) {
                        linear_group_mask      = 0;
                        linear_groups_overflow = true;
                    }
                }
            }
#endif
        } else {
            RTP_LLM_LOG_DEBUG("MTP cache snapshot capacity exhausted: physical_width=%ld kernel_width=%ld "
                              "batch=%ld; next round will synchronize and regather",
                              target_phys_w,
                              target_kern_w,
                              batch_size);
        }
    }

    // 2. Fused D0->D1 dispatch prepare (<= 1 pinned H2D + 1 CUDA kernel on CUDA builds)
    torch::Tensor prev_seq_len_all;
    torch::Tensor next_seq_len_all;
    torch::Tensor last_hidden_all;
    const auto    stream_hidden_len = static_cast<int64_t>(active_propose_step + 1);
    if (accept_len_gpu_all.defined() && batch_size > 0) {
        const auto accept_len_c =
            accept_len_gpu_all.is_contiguous() ? accept_len_gpu_all : accept_len_gpu_all.contiguous();
        const auto out_dev_opts = torch::TensorOptions().dtype(torch::kInt32).device(accept_len_c.device());
        next_seq_len_all        = torch::empty({batch_size}, out_dev_opts);

#if USING_CUDA
        torch::Tensor* prev_out_ptr      = nullptr;
        const bool     need_prev_seq_out = linear_groups_overflow && next_kv_cache_block_id.defined();
        if (need_prev_seq_out) {
            if (batch_size == 1 && all_have_prev_dev) {
                prev_seq_len_all = single_prev_dev.reshape({1});
            } else {
                prev_seq_len_all = torch::empty({batch_size}, out_dev_opts);
                prev_out_ptr     = &prev_seq_len_all;
            }
        }
#else
        const bool need_prev_seq_out =
            need_linear_snapshot && linear_snapshot_has_capacity && !deferred_linear_scratch_enabled_ && has_legacy_linear;
        if (need_prev_seq_out && batch_size == 1 && all_have_prev_dev) {
            prev_seq_len_all = single_prev_dev.reshape({1});
        }
#endif

        torch::Tensor draft_hidden_c;
        if (active_propose_step > 1 && !is_block_draft_ && draft_all_hidden_full.defined()
            && draft_all_hidden_full.dim() >= 2 && draft_all_hidden_full.numel() > 0) {
            draft_hidden_c = draft_all_hidden_full.is_contiguous() ? draft_all_hidden_full :
                                                                     draft_all_hidden_full.contiguous();
            const int64_t hidden_size = draft_hidden_c.size(-1);
            last_hidden_all           = torch::empty({batch_size, hidden_size}, draft_hidden_c.options());
        }

#if USING_CUDA
        const torch::Tensor empty_t;
        const auto src_phys_c = kv_cache_block_id.defined() ?
                                    (kv_cache_block_id.is_contiguous() ? kv_cache_block_id : kv_cache_block_id.contiguous()) :
                                    empty_t;
        const auto src_kern_c = kv_cache_kernel_block_id.defined() ?
                                    (kv_cache_kernel_block_id.is_contiguous() ? kv_cache_kernel_block_id :
                                                                                kv_cache_kernel_block_id.contiguous()) :
                                    empty_t;
        torch::Tensor* dst_kern_ptr =
            next_kv_cache_kernel_block_id.defined() ? &next_kv_cache_kernel_block_id : nullptr;
        mtp_device_kernels::invokeMtpDispatchDecodePrepare(dispatch_rows,
                                                           accept_len_c,
                                                           draft_hidden_c,
                                                           static_cast<int>(stream_hidden_len),
                                                           next_seq_len_all,
                                                           last_hidden_all,
                                                           prev_out_ptr,
                                                           src_phys_c,
                                                           next_kv_cache_block_id,
                                                           src_kern_c,
                                                           dst_kern_ptr,
                                                           patches,
                                                           linear_group_mask,
                                                           block_size,
                                                           &pinned_scratch_);
        if (linear_groups_overflow && next_kv_cache_block_id.defined() && next_kv_cache_kernel_block_id.defined()) {
            const auto accept_len_i32 =
                accept_len_c.scalar_type() == torch::kInt32 ? accept_len_c : accept_len_c.to(torch::kInt32);
            MtpBatchStreamProcessor::advanceLinearCacheBlockTableInPlace(
                next_kv_cache_block_id, prev_seq_len_all, accept_len_i32, group_types, physical_spans);
            MtpBatchStreamProcessor::advanceLinearCacheBlockTableInPlace(
                next_kv_cache_kernel_block_id, prev_seq_len_all, accept_len_i32, group_types, kernel_spans);
        }
#else
        const auto accept_len_i32 =
            accept_len_c.scalar_type() == torch::kInt32 ? accept_len_c : accept_len_c.to(torch::kInt32);
        std::vector<torch::Tensor> prev_slices(static_cast<size_t>(batch_size));
        for (int64_t r = 0; r < batch_size; ++r) {
            if (dispatch_rows[r].prev_seq_len_ptr != nullptr) {
                prev_slices[r] = prev_states[r].next_seq_len_gpu.reshape({1});
            } else {
                prev_slices[r] = torch::full({1}, dispatch_rows[r].host_prev_seq_len, out_dev_opts);
            }
        }
        auto prev_all = batch_size == 1 ? prev_slices[0] : torch::cat(prev_slices, 0);
        if (need_prev_seq_out && !prev_seq_len_all.defined()) {
            prev_seq_len_all = prev_all;
        }
        next_seq_len_all = prev_all + accept_len_i32;
        if (last_hidden_all.defined()) {
            auto hidden_idx = (accept_len_i32.to(torch::kInt64) - 1)
                                  .reshape({batch_size, 1, 1})
                                  .expand({batch_size, 1, last_hidden_all.size(-1)});
            last_hidden_all =
                draft_hidden_c.reshape({batch_size, stream_hidden_len, -1}).gather(1, hidden_idx).squeeze(1);
        }
        if (need_linear_snapshot && linear_snapshot_has_capacity && !deferred_linear_scratch_enabled_ && has_legacy_linear) {
            next_kv_cache_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                kv_cache_block_id, prev_seq_len_all, accept_len_i32, group_types, physical_spans);
            next_kv_cache_kernel_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                kv_cache_kernel_block_id, prev_seq_len_all, accept_len_i32, group_types, kernel_spans);
        }
#endif
    }

    // 3. One clone for all probs
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    auto next_position_ids_all =
        is_block_draft_ ? advanceDSparkPositionIds(verify_position_ids,
                                                   accept_len_gpu_all,
                                                   batch_size,
                                                   static_cast<int64_t>(active_propose_step + 1)) :
                          torch::Tensor();

    // 4. Assign per-stream views (narrow is metadata-only, no kernel launch)
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
    for (auto& stream : stream_vec) {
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

        state.previous_seq_len_upper_bound = prev_upper_bounds[static_cast<size_t>(idx)];
        state.next_seq_len_upper_bound     = next_upper_bounds[static_cast<size_t>(idx)];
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
                                     fixed_width_hidden_rows,
                                     stream_groups_copy = std::move(stream_groups_copy),
                                     spec_decode_copy   = std::move(spec_decode_copy),
                                     draft_prefill_copy = std::move(draft_prefill_copy),
                                     rejection_event,
                                     draft_event,
                                     target_logprobs = std::move(target_logprobs),
                                     active_propose_step]() mutable {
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

        auto status = processor->dispatchDecode(stream_groups_copy,
                                                spec_decode_copy,
                                                draft_prefill_copy,
                                                std::move(target_logprobs),
                                                active_propose_step,
                                                fixed_width_hidden_rows);
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", status.ToString().c_str());
        }
    });

    return absl::OkStatus();
}

namespace {

bool copyValidHostInt32(const torch::Tensor& src, int64_t expected_numel, int32_t* dst) {
    if (expected_numel <= 0 || !src.defined() || !src.is_cpu() || src.numel() != expected_numel) {
        return false;
    }
    auto src_cpu = src.scalar_type() == torch::kInt32 ? src.contiguous() : src.to(torch::kInt32).contiguous();
    std::memcpy(dst, src_cpu.data_ptr<int32_t>(), static_cast<size_t>(expected_numel) * sizeof(int32_t));
    return true;
}

}  // namespace

void MtpExecutor::populatePrefillPrefixLengthsHost(const StreamGroups& stream_groups, GptModelInputs& model_input) {
    if (model_input.prefix_lengths_host.defined() || !model_input.prefix_lengths.defined()
        || model_input.prefix_lengths.numel() == 0) {
        return;
    }
    if (model_input.prefix_lengths.is_cpu()) {
        model_input.prefix_lengths_host = model_input.prefix_lengths.scalar_type() == torch::kInt32 ?
                                              model_input.prefix_lengths.contiguous() :
                                              model_input.prefix_lengths.to(torch::kInt32).contiguous();
        return;
    }
    const auto& ctx_streams = stream_groups.contextStreams();
    if (static_cast<int64_t>(ctx_streams.size()) != model_input.prefix_lengths.numel()) {
        return;
    }
    auto host_t = torch::empty(
        model_input.prefix_lengths.sizes(),
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    int32_t* ptr = host_t.data_ptr<int32_t>();
    int64_t  idx = 0;
    for (const auto& s : ctx_streams) {
        ptr[idx++] = static_cast<int32_t>(s->prefixLength());
    }
    buffer_holder_.hold_host(host_t);
    model_input.prefix_lengths_host = std::move(host_t);
}

void MtpExecutor::populatePrefillInputLengthsHost(const StreamGroups& stream_groups, GptModelInputs& model_input) {
    if (model_input.input_lengths_host.defined() || !model_input.input_lengths.defined()
        || model_input.input_lengths.numel() == 0) {
        return;
    }
    if (model_input.input_lengths.is_cpu()) {
        model_input.input_lengths_host = model_input.input_lengths.scalar_type() == torch::kInt32 ?
                                             model_input.input_lengths.contiguous() :
                                             model_input.input_lengths.to(torch::kInt32).contiguous();
        return;
    }
    if (!stream_groups.decodeStreams().empty()) {
        return;
    }
    const int64_t total_ctx_rows = static_cast<int64_t>(stream_groups.totalContextBatchSize());
    if (total_ctx_rows != model_input.input_lengths.numel()) {
        return;
    }
    auto host_t = torch::empty(
        model_input.input_lengths.sizes(),
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    int32_t* ptr = host_t.data_ptr<int32_t>();
    int64_t  idx = 0;
    for (const auto& s : stream_groups.contextStreams()) {
        const int cur_batch = s->currentBatchSize();
        for (int i = 0; i < cur_batch; ++i) {
            ptr[idx++] = static_cast<int32_t>(s->currentExecuteTokens(i).size());
        }
    }
    buffer_holder_.hold_host(host_t);
    model_input.input_lengths_host = std::move(host_t);
}

void MtpExecutor::broadcastPrefillPrefixLengthsHostIfNeeded(GptModelInputs& model_input) {
    if (model_input.skip_run || parallelism_config_.tp_size <= 1 || !model_input.prefix_lengths.defined()
        || !model_input.prefix_lengths.is_cuda() || model_input.prefix_lengths.numel() <= 0) {
        return;
    }
    const int64_t pfx_n  = model_input.prefix_lengths.numel();
    auto          packed = torch::empty(
        {1 + pfx_n}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    buffer_holder_.hold_host(packed);
    int32_t* ptr = packed.data_ptr<int32_t>();
    if (isTpRank0()) {
        ptr[0] = copyValidHostInt32(model_input.prefix_lengths_host, pfx_n, ptr + 1) ? 1 : 0;
    } else {
        ptr[0] = 0;
    }
    execBroadcastCpu({{packed}, 0});
    if (!isTpRank0() && ptr[0] != 0) {
        model_input.prefix_lengths_host = packed.narrow(0, 1, pfx_n);
    }
}

void MtpExecutor::broadcastPrefillHostInputsAndSkipDraft(GptModelInputs& model_input, bool& skip_draft) {
    if (model_input.skip_run || parallelism_config_.tp_size <= 1) {
        return;
    }
    const int64_t in_n = (model_input.input_lengths.defined() && model_input.input_lengths.is_cuda()
                          && model_input.input_lengths.numel() > 0) ?
                             model_input.input_lengths.numel() :
                             0;
    const int64_t pfx_n = (model_input.prefix_lengths.defined() && model_input.prefix_lengths.is_cuda()
                           && model_input.prefix_lengths.numel() > 0) ?
                              model_input.prefix_lengths.numel() :
                              0;
    auto          packed = torch::empty(
        {3 + in_n + pfx_n}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    buffer_holder_.hold_host(packed);
    int32_t* ptr = packed.data_ptr<int32_t>();
    if (isTpRank0()) {
        ptr[0] = skip_draft ? 1 : 0;
        ptr[1] = copyValidHostInt32(model_input.input_lengths_host, in_n, ptr + 3) ? 1 : 0;
        ptr[2] = copyValidHostInt32(model_input.prefix_lengths_host, pfx_n, ptr + 3 + in_n) ? 1 : 0;
    } else {
        ptr[0] = 0;
        ptr[1] = 0;
        ptr[2] = 0;
    }
    execBroadcastCpu({{packed}, 0});
    skip_draft = (ptr[0] != 0);
    if (!isTpRank0()) {
        if (ptr[1] != 0 && in_n > 0) {
            model_input.input_lengths_host = packed.narrow(0, 3, in_n);
        }
        if (ptr[2] != 0 && pfx_n > 0) {
            model_input.prefix_lengths_host = packed.narrow(0, 3 + in_n, pfx_n);
        }
    }
}

bool MtpExecutor::canSkipPrefillDraft(const StreamGroups& stream_groups, const GptModelInputs& model_input) const {
    if (is_block_draft_ || !canEarlyReturnTargetOnlyPrefill(parallelism_config_.dp_size) || warm_up_ || model_input.skip_run
        || model_input.is_fake_stream || model_input.skip_lm_head) {
        return false;
    }
    const auto prefill_streams = stream_groups.allStreams();
    if (prefill_streams.empty()) {
        return false;
    }
    for (const auto& stream : prefill_streams) {
        if (!stream || stream->hasError() || stream->isMiddleChunk() || stream->queryPdSep() || stream->hasNumBeams()
            || stream->maxBatchSize() != 1) {
            return false;
        }
        const size_t cur_seq_len = static_cast<size_t>(std::max(0, stream->seqLength()));
        if (cur_seq_len + 1 < stream->nextStepSeqLengthLimit()) {
            return false;
        }
    }
    return true;
}

}  // namespace rtp_llm
